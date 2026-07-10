"""
CodeReviewEnv: Gymnasium environment for RL code review RL training.

State: CodeBERT embedding of (code + context + previous feedback history)
Action: Discrete choice of feedback type and detail level
Reward: Code improvement score from reward model

Usage Example:
    >>> from env.code_review_env import CodeReviewEnv, MockEncoder
    >>> import numpy as np
    >>>
    >>> # Sample code snippets
    >>> snippets = [
    ...     {
    ...         "code": "def foo(): pass",
    ...         "bug_type": "security",
    ...         "severity": 0.8,
    ...         "num_lines": 5,
    ...         "has_tests": 1,
    ...         "is_function_level": 1,
    ...         "language": "python",
    ...         "complexity_score": 0.3,
    ...         "revision_number": 0,
    ...     }
    ... ]
    >>>
    >>> # Create env with mock encoder (for testing)
    >>> env = CodeReviewEnv(
    ...     code_snippets=snippets,
    ...     reward_fn=lambda s, a, f: 1.0,
    ...     encoder=MockEncoder()
    ... )
    >>>
    >>> # Run episode
    >>> obs, info = env.reset(seed=42)
    >>> print(f"State shape: {obs.shape}")  # (784,)
    >>>
    >>> action = 3  # logic_detailed
    >>> obs, reward, terminated, truncated, info = env.step(action)
    >>> print(f"Action: {info['action_name']}, Reward: {reward}")
    >>> print(f"Terminated: {terminated}")  # True (single-step)
"""

from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class MockEncoder:
    """
    Mock encoder for unit testing that returns random 768-dim vectors.

    Avoids requiring GPU/Transformers for testing environment logic.
    """

    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.default_rng(seed)

    def encode(self, code: str) -> np.ndarray:
        """Return random 768-dim embedding."""
        return self.rng.standard_normal(768).astype(np.float32)


class CodeBERTEncoder:
    """
    Lazy-loaded CodeBERT encoder for code embeddings.

    Model is loaded on first call to encode(), not on instantiation.
    """

    def __init__(self, model_name: str = "microsoft/codebert-base"):
        self.model_name = model_name
        self._tokenizer = None
        self._model = None

    def _load_model(self) -> None:
        """Lazy load the model and tokenizer."""
        if self._model is None:
            import os

            from transformers import AutoModel, AutoTokenizer
            import torch

            # NOTE: measured empirically, this does NOT reduce resident memory
            # on CPU -- PyTorch's CPU kernels upcast fp16 internally for most
            # ops, so this ended up ~1.16GB RSS vs ~0.93GB at fp32 in testing.
            # Left here (off by default) rather than removed so the finding
            # is visible in code, not just a commit message. If you need to
            # actually cut CodeBERT's footprint, a distilled/smaller encoder
            # or GPU inference are the real levers, not dtype on CPU.
            use_fp16 = os.getenv("CODEBERT_FP16", "false").lower() == "true"
            dtype = torch.float16 if use_fp16 else torch.float32

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(
                self.model_name, torch_dtype=dtype, low_cpu_mem_usage=True
            )
            self._model.eval()

            # Always CPU: torch.cuda.is_available() reports True under
            # ZeroGPU even outside a @spaces.GPU-decorated call, but actual
            # CUDA init is only allowed inside that context -- and this path
            # (serving/api.py's /review, called directly, not through
            # Gradio's decorated fn) isn't one. Nothing here needs a GPU
            # anyway; PPOAgent is CPU-only too.
            self._device = torch.device("cpu")
            self._model.to(self._device)

    def encode(self, code: str) -> np.ndarray:
        """
        Encode code snippet to 768-dim vector.

        Returns mean-pooled token embeddings.
        """
        import torch

        self._load_model()

        inputs = self._tokenizer(
            code,
            return_tensors="pt",
            max_length=512,
            truncation=True,
            padding=True
        ).to(self._device)

        with torch.no_grad():
            outputs = self._model(**inputs)
            # Mean pool over sequence dimension
            embeddings = outputs.last_hidden_state.mean(dim=1)

        return embeddings.cpu().numpy().flatten().astype(np.float32)


BUG_TYPES = ["security", "logic", "style", "performance"]
LANGUAGES = ["python", "js", "java", "other"]


def encode_bug_context(
    snippet: Dict[str, Any],
    max_lines: float = 1000.0,
    max_revision: float = 10.0,
) -> np.ndarray:
    """
    Encode bug metadata into the 16-dim context vector appended to the
    768-dim CodeBERT embedding to form the full 784-dim policy state.

    Standalone (not a CodeReviewEnv method) so inference code -- which has
    no CodeReviewEnv instance, just a code_review dict from either curated
    training data or env.context_features.infer_context_features() -- can
    build the exact same feature layout the policy was trained on.

    Args:
        snippet: Dict with bug_type, severity, num_lines, has_tests,
            is_function_level, language, complexity_score, revision_number.
        max_lines: Normalization factor for num_lines.
        max_revision: Normalization factor for revision_number.

    Returns:
        16-dim float32 numpy array.
    """
    context = np.zeros(16, dtype=np.float32)
    idx = 0

    bug_type = snippet.get("bug_type", "logic")
    for i, bt in enumerate(BUG_TYPES):
        context[idx + i] = 1.0 if bug_type == bt else 0.0
    idx += 4

    context[idx] = float(snippet.get("severity", 0.5))
    idx += 1

    context[idx] = min(float(snippet.get("num_lines", 1)) / max_lines, 1.0)
    idx += 1

    context[idx] = float(snippet.get("has_tests", 0))
    idx += 1

    context[idx] = float(snippet.get("is_function_level", 1))
    idx += 1

    language = snippet.get("language", "other")
    for i, lang in enumerate(LANGUAGES):
        context[idx + i] = 1.0 if language == lang else 0.0
    idx += 4

    context[idx] = float(snippet.get("complexity_score", 0.5))
    idx += 1

    context[idx] = min(float(snippet.get("revision_number", 0)) / max(max_revision, 1.0), 1.0)
    idx += 1

    # 2 dims padding (already zeros)

    return context


class CodeReviewEnv(gym.Env):
    """
    Gymnasium environment for training RL code review agent.

    State Space (784-dim):
        - CodeBERT embedding: 768-dim
        - Bug context vector: 16-dim
            - bug_type (one-hot: security/logic/style/performance): 4-dim
            - severity (0-1 normalized): 1-dim
            - num_lines (normalized): 1-dim
            - has_tests (binary): 1-dim
            - is_function_level (binary): 1-dim
            - language_id (one-hot: python/js/java/other): 4-dim
            - complexity_score (0-1): 1-dim
            - revision_number (normalized 0-1): 1-dim
            - padding: 2-dim (to reach 16)

    Action Space (Discrete(8)):
        0: security_brief
        1: security_detailed
        2: logic_brief
        3: logic_detailed
        4: style_brief
        5: style_detailed
        6: performance_brief
        7: performance_detailed

    Episode Structure:
        - Single-step MDP: agent takes one action per code snippet
        - Episode terminates after one step
        - Reward computed by reward_fn callback
    """

    # Mapping of actions to (feedback_type, detail_level)
    ACTION_MAP: Dict[int, Tuple[str, str]] = {
        0: ("security", "brief"),
        1: ("security", "detailed"),
        2: ("logic", "brief"),
        3: ("logic", "detailed"),
        4: ("style", "brief"),
        5: ("style", "detailed"),
        6: ("performance", "brief"),
        7: ("performance", "detailed"),
    }

    ACTION_NAMES: Dict[int, str] = {
        0: "security_brief",
        1: "security_detailed",
        2: "logic_brief",
        3: "logic_detailed",
        4: "style_brief",
        5: "style_detailed",
        6: "performance_brief",
        7: "performance_detailed",
    }

    # Bug types for one-hot encoding
    BUG_TYPES = ["security", "logic", "style", "performance"]

    # Languages for one-hot encoding
    LANGUAGES = ["python", "js", "java", "other"]

    def __init__(
        self,
        code_snippets: List[Dict[str, Any]],
        reward_fn: Callable[[np.ndarray, int, str], float],
        encoder: Optional[Any] = None,
        max_lines: float = 1000.0,
    ):
        """
        Initialize the CodeReview environment.

        Args:
            code_snippets: List of dicts with keys:
                - code: str (source code)
                - bug_type: str (security/logic/style/performance)
                - severity: float (0-1)
                - num_lines: int
                - has_tests: int (0/1)
                - is_function_level: int (0/1)
                - language: str (python/js/java/other)
                - complexity_score: float (0-1)
                - revision_number: int
            reward_fn: Callable(state, action, feedback) -> float
                Function to compute reward given state, action, and generated feedback.
            encoder: Optional encoder with `encode(code: str) -> np.ndarray` method.
                If None, CodeBERTEncoder is lazy-loaded on first reset().
            max_lines: Normalization factor for num_lines.
        """
        super().__init__()

        self.code_snippets = code_snippets
        self.reward_fn = reward_fn
        self._user_encoder = encoder  # May be None for lazy loading
        self._encoder = encoder  # Will be set in reset() if None
        self.max_lines = max_lines

        # Determine max revision number for normalization
        max_rev = max(
            (s.get("revision_number", 0) for s in code_snippets),
            default=10
        )
        self.max_revision = max(max_rev, 1)  # Avoid division by zero

        # Gymnasium spaces
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(784,),
            dtype=np.float32
        )
        self.action_space = spaces.Discrete(8)

        # Episode state
        self._current_idx: int = 0
        self._episode_count: int = 0
        self._rng: Optional[np.random.Generator] = None

    def _lazy_load_encoder(self) -> None:
        """Lazy load CodeBERT encoder if not provided."""
        if self._encoder is None:
            self._encoder = CodeBERTEncoder()

    def _encode_bug_context(self, snippet: Dict[str, Any]) -> np.ndarray:
        """Encode bug context features into 16-dim vector. See encode_bug_context()."""
        return encode_bug_context(snippet, max_lines=self.max_lines, max_revision=self.max_revision)

    def _get_observation(self, snippet: Dict[str, Any]) -> np.ndarray:
        """
        Construct full observation from code snippet.

        Args:
            snippet: Code snippet dict.

        Returns:
            784-dim observation vector.
        """
        # Encode code with CodeBERT (768-dim)
        code = snippet.get("code", "")
        code_embedding = self._encoder.encode(code)

        # Ensure correct shape
        if code_embedding.shape != (768,):
            code_embedding = code_embedding[:768]  # Truncate if needed

        # Encode bug context (16-dim)
        bug_context = self._encode_bug_context(snippet)

        # Concatenate
        observation = np.concatenate([code_embedding, bug_context])

        return observation.astype(np.float32)

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset environment and sample new code snippet.

        Args:
            seed: Random seed for reproducibility.
            options: Additional options (unused).

        Returns:
            observation: 784-dim state vector.
            info: Dict with episode metadata.
        """
        super().reset(seed=seed)
        self._rng = np.random.default_rng(seed)

        # Lazy load encoder on first reset
        if self._encoder is None:
            self._lazy_load_encoder()

        # Sample random code snippet
        self._current_idx = self._rng.integers(0, len(self.code_snippets))
        snippet = self.code_snippets[self._current_idx]
        self._episode_count += 1

        # Build observation
        observation = self._get_observation(snippet)

        # Store snippet for step()
        self._current_snippet = snippet

        info = {
            "episode_id": self._episode_count - 1,
            "snippet_idx": int(self._current_idx),
            "code_snippet": snippet.get("code", "")[:200],
            "bug_type": snippet.get("bug_type", "unknown"),
            "language": snippet.get("language", "unknown"),
        }

        return observation, info

    def step(
        self,
        action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one step in the environment.

        Args:
            action: Integer in [0, 7] selecting feedback type and detail.

        Returns:
            observation: 784-dim state (same as reset, for compatibility).
            reward: Scalar reward from reward_fn.
            terminated: True (episode ends after one step).
            truncated: False (no truncation in single-step).
            info: Dict with action_name, truncated code, episode_id.

        Raises:
            ValueError: If action not in [0, 7].
        """
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action}. Must be in [0, 7].")

        # Get feedback type and detail from action
        feedback_type, detail_level = self.ACTION_MAP[action]
        action_name = self.ACTION_NAMES[action]

        # Build feedback template (placeholder - actual feedback from LLM)
        generated_feedback = f"[{feedback_type.upper()}:{detail_level}] Feedback for code"

        # Get current state for reward computation
        observation = self._get_observation(self._current_snippet)

        # Compute reward via callback
        reward = self.reward_fn(observation, action, generated_feedback)

        # Single-step MDP: always terminate after one action
        terminated = True
        truncated = False

        info = {
            "action_name": action_name,
            "feedback_type": feedback_type,
            "detail_level": detail_level,
            "code_snippet": self._current_snippet.get("code", "")[:200],
            "episode_id": self._episode_count - 1,
            "generated_feedback": generated_feedback,
        }

        return observation, reward, terminated, truncated, info

    def render(self, mode: str = "human") -> Optional[str]:
        """
        Render current state (optional).

        Args:
            mode: Rendering mode.

        Returns:
            String representation of current snippet.
        """
        if hasattr(self, '_current_snippet'):
            code = self._current_snippet.get("code", "")
            return f"Code:\n{code[:100]}..."
        return None
