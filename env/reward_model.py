"""
RewardModel: Bradley-Terry preference learning for feedback quality scoring.

Trained on human preference pairs to score which feedback leads to better code.

Architecture:
    - CodeBERT (768-dim) for code encoding
    - sentence-transformers all-MiniLM-L6-v2 (384-dim) for feedback encoding
    - MLP: 1152 → 512 → 128 → 1 with Sigmoid output

Usage Example:
    >>> from env.reward_model import RewardModel, MockRewardModel
    >>>
    >>> # Mock for testing
    >>> model = MockRewardModel(seed=42)
    >>> score = model.score("def foo(): pass", "Use list comprehension")
    >>> print(f"Score: {score:.3f}")  # Random 0-1
    >>>
    >>> # Real model (requires GPU)
    >>> model = RewardModel(device='cuda')
    >>> score = model.score("def foo(): pass", "Use list comprehension")
    >>> print(f"Score: {score:.3f}")
    >>>
    >>> # Train on preferences
    >>> model.train_on_preferences("preferences.json", epochs=5)
    >>> model.save("models/reward_model.pt")
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import json
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer


class RewardModelNet(nn.Module):
    """
    Neural network for scoring code feedback quality.

    Input: Concatenation of code embedding (768-dim from CodeBERT) and
           feedback embedding (384-dim from all-MiniLM-L6-v2) = 1152-dim
    Output: Unbounded scalar reward score

    Architecture:
        Linear(1152, 512) → ReLU → Dropout(0.2)
        → Linear(512, 128) → ReLU → Dropout(0.2)
        → Linear(128, 1)

    No sigmoid on the output. A sigmoid here previously bounded every score
    to [0,1] *before* the Bradley-Terry loss's own sigmoid(score_a - score_b)
    -- with two bounded scores, the difference the loss depends on can only
    ever be small, so the loss floors near ln(2) (chance) regardless of how
    long you train, even once the model has learned real ranking signal
    (confirmed: held-out pairwise accuracy reached 0.77 while loss stayed
    pinned at ~0.693 -- see scripts/diagnose_reward_model.py). RLHF reward
    models emit a raw scalar for exactly this reason.
    """

    def __init__(
        self,
        code_embed_dim: int = 768,
        feedback_embed_dim: int = 384,
        hidden_dim: int = 512,
        dropout_rate: float = 0.2,
    ):
        """
        Initialize the reward model network.

        Args:
            code_embed_dim: Dimension of code embeddings from CodeBERT.
            feedback_embed_dim: Dimension of feedback embeddings from MiniLM.
            hidden_dim: Hidden layer size for first MLP layer.
            dropout_rate: Dropout probability.
        """
        super().__init__()

        input_dim = code_embed_dim + feedback_embed_dim

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 4)  # 128
        self.dropout2 = nn.Dropout(dropout_rate)
        self.fc3 = nn.Linear(hidden_dim // 4, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights with Xavier uniform."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, code_embed: torch.Tensor, feedback_embed: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.

        Args:
            code_embed: Code embeddings of shape (batch, 768).
            feedback_embed: Feedback embeddings of shape (batch, 384).

        Returns:
            Unbounded reward scores of shape (batch, 1).
        """
        # Concatenate embeddings: (batch, 1152)
        x = torch.cat([code_embed, feedback_embed], dim=-1)

        # MLP with dropout
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)

        return x


class PreferenceDataset(Dataset):
    """Dataset for preference pairs."""

    def __init__(self, data: List[Dict[str, Any]]):
        self.data = data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.data[idx]


class RewardModel:
    """
    Wrapper class for training and inference with the reward model.

    Handles encoding of code and feedback, training on preference data,
    and scoring single or batch inputs.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = 'cpu',
        code_model_name: str = 'microsoft/codebert-base',
        feedback_model_name: str = 'all-MiniLM-L6-v2',
    ):
        """
        Initialize the reward model.

        Args:
            model_path: Path to saved model weights. If None, initializes
                with random weights.
            device: Device to run model on ('cpu' or 'cuda').
            code_model_name: HuggingFace model name for code encoding.
            feedback_model_name: Sentence-transformers model for feedback encoding.
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.code_model_name = code_model_name
        self.feedback_model_name = feedback_model_name

        # Neural network (lazy load on first use for encoders)
        self.net = RewardModelNet().to(self.device)

        # Encoders (lazy loaded)
        self._code_tokenizer: Optional[Any] = None
        self._code_encoder: Optional[Any] = None
        self._feedback_encoder: Optional[Any] = None

        # Load weights if provided
        if model_path is not None and os.path.exists(model_path):
            self.load(model_path)

    def _load_code_encoder(self) -> None:
        """Lazy load CodeBERT encoder."""
        if self._code_encoder is None:
            self._code_tokenizer = AutoTokenizer.from_pretrained(self.code_model_name)
            self._code_encoder = AutoModel.from_pretrained(self.code_model_name)
            self._code_encoder.to(self.device)
            self._code_encoder.eval()

    def _load_feedback_encoder(self) -> None:
        """Lazy load sentence-transformers encoder."""
        if self._feedback_encoder is None:
            self._feedback_encoder = SentenceTransformer(self.feedback_model_name)
            self._feedback_encoder.to(self.device)

    def _encode_code(self, code: str) -> torch.Tensor:
        """Encode code snippet to 768-dim vector using CodeBERT."""
        self._load_code_encoder()

        inputs = self._code_tokenizer(
            code,
            return_tensors='pt',
            max_length=512,
            truncation=True,
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self._code_encoder(**inputs)
            # Mean pool over sequence dimension
            embeddings = outputs.last_hidden_state.mean(dim=1)

        return embeddings.squeeze(0)  # (768,)

    def _encode_feedback(self, feedback: str) -> torch.Tensor:
        """Encode feedback text to 384-dim vector using MiniLM."""
        self._load_feedback_encoder()

        embedding = self._feedback_encoder.encode(
            feedback,
            convert_to_tensor=True,
            show_progress_bar=False,
        )
        return embedding.squeeze()  # (384,)

    def _encode_batch_code(self, codes: List[str]) -> torch.Tensor:
        """Encode batch of code snippets."""
        self._load_code_encoder()

        inputs = self._code_tokenizer(
            codes,
            return_tensors='pt',
            max_length=512,
            truncation=True,
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self._code_encoder(**inputs)
            embeddings = outputs.last_hidden_state.mean(dim=1)

        return embeddings  # (batch, 768)

    def _encode_batch_feedback(self, feedbacks: List[str]) -> torch.Tensor:
        """Encode batch of feedback texts."""
        self._load_feedback_encoder()

        embeddings = self._feedback_encoder.encode(
            feedbacks,
            convert_to_tensor=True,
            show_progress_bar=False,
            batch_size=32,
        )
        return embeddings  # (batch, 384)

    def score(self, code: str, feedback: str) -> float:
        """
        Score a single code-feedback pair.

        Args:
            code: Source code snippet.
            feedback: Generated feedback text.

        Returns:
            Unbounded reward score (higher = better; not a [0,1] probability).
        """
        self.net.eval()

        with torch.no_grad():
            code_embed = self._encode_code(code).unsqueeze(0)  # (1, 768)
            feedback_embed = self._encode_feedback(feedback).unsqueeze(0)  # (1, 384)

            score = self.net(code_embed, feedback_embed)
            return score.item()

    def score_batch(self, codes: List[str], feedbacks: List[str]) -> List[float]:
        """
        Score multiple code-feedback pairs.

        Args:
            codes: List of source code snippets.
            feedbacks: List of generated feedback texts.

        Returns:
            List of unbounded reward scores.
        """
        assert len(codes) == len(feedbacks), "Codes and feedbacks must have same length"

        self.net.eval()

        with torch.no_grad():
            code_embeds = self._encode_batch_code(codes)  # (batch, 768)
            feedback_embeds = self._encode_batch_feedback(feedbacks)  # (batch, 384)

            scores = self.net(code_embeds, feedback_embeds)
            return scores.squeeze().cpu().tolist()

    def train_on_preferences(
        self,
        dataset_path: str,
        epochs: int = 5,
        lr: float = 1e-4,
        batch_size: int = 32,
        save_best: bool = True,
        output_path: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, List[float]]:
        """
        Train the reward model on preference pairs using Bradley-Terry loss.

        The Bradley-Terry loss encourages: score(preferred) > score(rejected)
        Loss = -log(sigmoid(score_a - score_b)) when preferred="a"

        Args:
            dataset_path: Path to JSON file with preference pairs.
            epochs: Number of training epochs.
            lr: Learning rate.
            batch_size: Batch size for training.
            save_best: Whether to save the best model based on validation loss.
            output_path: Path to save the best model.
            seed: Seed for the train/val shuffle, for reproducible splits.

        Returns:
            Dictionary containing training history (losses per epoch).
        """
        # Load preference data
        with open(dataset_path, 'r') as f:
            data = json.load(f)

        # Split into train/val
        random.Random(seed).shuffle(data)
        split_idx = int(0.9 * len(data))
        train_data = data[:split_idx]
        val_data = data[split_idx:]

        train_loader = DataLoader(
            PreferenceDataset(train_data),
            batch_size=batch_size,
            shuffle=True,
            collate_fn=lambda x: x,
        )

        # Optimizer
        optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        best_val_loss = float('inf')
        history = {'train_loss': [], 'val_loss': []}

        print(f"Training on {len(train_data)} preference pairs for {epochs} epochs...")

        for epoch in range(epochs):
            # Training
            self.net.train()
            train_losses = []

            for batch in train_loader:
                optimizer.zero_grad()

                batch_loss = 0.0
                for item in batch:
                    code = item['code']
                    feedback_a = item['feedback_a']
                    feedback_b = item['feedback_b']
                    preferred = item['preferred']  # 'a' or 'b'

                    # Encode
                    code_embed = self._encode_code(code).unsqueeze(0)
                    feedback_a_embed = self._encode_feedback(feedback_a).unsqueeze(0)
                    feedback_b_embed = self._encode_feedback(feedback_b).unsqueeze(0)

                    # Score both
                    score_a = self.net(code_embed, feedback_a_embed)
                    score_b = self.net(code_embed, feedback_b_embed)

                    # Bradley-Terry loss: encourage score(preferred) > score(other)
                    if preferred == 'a':
                        diff = score_a - score_b
                    else:
                        diff = score_b - score_a

                    # Loss = -log(sigmoid(diff))
                    loss = -torch.log(torch.sigmoid(diff) + 1e-8)
                    batch_loss += loss

                # Backward pass
                batch_loss = batch_loss / len(batch)
                batch_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                optimizer.step()

                train_losses.append(batch_loss.item())

            avg_train_loss = np.mean(train_losses)
            history['train_loss'].append(avg_train_loss)

            # Validation
            val_loss = self._evaluate(val_data)
            history['val_loss'].append(val_loss)

            print(f"Epoch {epoch + 1}/{epochs} - Train Loss: {avg_train_loss:.4f}, Val Loss: {val_loss:.4f}")

            # Save best model
            if save_best and val_loss < best_val_loss:
                best_val_loss = val_loss
                if output_path:
                    self.save(output_path)

        return history

    def evaluate_accuracy(self, data: List[Dict[str, Any]]) -> float:
        """
        Fraction of preference pairs where the model scores the preferred
        feedback higher than the rejected one -- the headline metric for
        "did the reward model learn a real signal", independent of the
        Bradley-Terry loss value.

        Args:
            data: List of preference pair dicts (code, feedback_a, feedback_b, preferred).

        Returns:
            Accuracy in [0.0, 1.0]. 0.5 is chance.
        """
        self.net.eval()
        correct = 0

        with torch.no_grad():
            for item in data:
                code_embed = self._encode_code(item['code']).unsqueeze(0)
                a_embed = self._encode_feedback(item['feedback_a']).unsqueeze(0)
                b_embed = self._encode_feedback(item['feedback_b']).unsqueeze(0)

                score_a = self.net(code_embed, a_embed).item()
                score_b = self.net(code_embed, b_embed).item()

                predicted = 'a' if score_a > score_b else 'b'
                if predicted == item['preferred']:
                    correct += 1

        return correct / len(data) if data else 0.0

    def _evaluate(self, data: List[Dict[str, Any]]) -> float:
        """Evaluate on validation data."""
        self.net.eval()
        losses = []

        with torch.no_grad():
            for item in data:
                code = item['code']
                feedback_a = item['feedback_a']
                feedback_b = item['feedback_b']
                preferred = item['preferred']

                code_embed = self._encode_code(code).unsqueeze(0)
                feedback_a_embed = self._encode_feedback(feedback_a).unsqueeze(0)
                feedback_b_embed = self._encode_feedback(feedback_b).unsqueeze(0)

                score_a = self.net(code_embed, feedback_a_embed)
                score_b = self.net(code_embed, feedback_b_embed)

                if preferred == 'a':
                    diff = score_a - score_b
                else:
                    diff = score_b - score_a

                loss = -torch.log(torch.sigmoid(diff) + 1e-8)
                losses.append(loss.item())

        return np.mean(losses) if losses else 0.0

    def save(self, path: str) -> None:
        """Save model weights to file."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        torch.save({
            'net_state_dict': self.net.state_dict(),
            'code_model_name': self.code_model_name,
            'feedback_model_name': self.feedback_model_name,
        }, path)
        print(f"Model saved to {path}")

    def load(self, path: str) -> None:
        """Load model weights from file."""
        checkpoint = torch.load(path, map_location=self.device)
        self.net.load_state_dict(checkpoint['net_state_dict'])
        self.code_model_name = checkpoint.get('code_model_name', self.code_model_name)
        self.feedback_model_name = checkpoint.get('feedback_model_name', self.feedback_model_name)
        print(f"Model loaded from {path}")


class MockRewardModel:
    """
    Mock reward model that returns random scores for testing.

    Useful for testing environment logic without requiring GPU or
    downloading large models.
    """

    def __init__(self, seed: Optional[int] = None):
        """
        Initialize mock reward model.

        Args:
            seed: Random seed for reproducibility.
        """
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

    def score(self, code: str, feedback: str) -> float:
        """Return random score in [0, 1]."""
        return self.rng.random()

    def score_batch(self, codes: List[str], feedbacks: List[str]) -> List[float]:
        """Return random scores for batch."""
        return [self.rng.random() for _ in range(len(codes))]

    def train_on_preferences(
        self,
        dataset_path: str,
        epochs: int = 5,
        lr: float = 1e-4,
        batch_size: int = 32,
        **kwargs: Any,
    ) -> Dict[str, List[float]]:
        """No-op training that returns dummy history."""
        print(f"MockRewardModel: Simulating training for {epochs} epochs...")
        return {
            'train_loss': [self.rng.random() for _ in range(epochs)],
            'val_loss': [self.rng.random() for _ in range(epochs)],
        }

    def save(self, path: str) -> None:
        """No-op save."""
        print(f"MockRewardModel: Pretending to save to {path}")

    def load(self, path: str) -> None:
        """No-op load."""
        print(f"MockRewardModel: Pretending to load from {path}")


if __name__ == "__main__":
    # Demonstration: Train on 10 synthetic preference pairs
    import tempfile

    print("=" * 60)
    print("Reward Model Demonstration")
    print("=" * 60)

    # Create synthetic preference data
    preference_data = [
        {
            "code": "def factorial(n):\n    if n == 0:\n        return 1\n    return n * factorial(n-1)",
            "feedback_a": "Consider adding input validation for negative numbers.",
            "feedback_b": "Looks good.",
            "preferred": "a",
        },
        {
            "code": "for i in range(len(items)):\n    print(items[i])",
            "feedback_a": "Use `for item in items:` instead of iterating over indices.",
            "feedback_b": "This works.",
            "preferred": "a",
        },
        {
            "code": "def read_file(filename):\n    return open(filename).read()",
            "feedback_a": "Good.",
            "feedback_b": "Use a context manager: `with open(filename) as f:` to ensure the file is closed.",
            "preferred": "b",
        },
        {
            "code": "x = []\nfor i in range(10):\n    x.append(i * 2)",
            "feedback_a": "Use list comprehension: `x = [i * 2 for i in range(10)]`",
            "feedback_b": "Fine.",
            "preferred": "a",
        },
        {
            "code": "import os\nprint(os.getenv('SECRET_KEY'))",
            "feedback_a": "Good.",
            "feedback_b": "Security issue: Don't log secrets. Use a secure secrets manager.",
            "preferred": "b",
        },
        {
            "code": "result = []\nfor num in numbers:\n    if num % 2 == 0:\n        result.append(num)\n    else:\n        result.append(num * 2)",
            "feedback_a": "This logic is confusing. Consider simplifying with a list comprehension.",
            "feedback_b": "OK.",
            "preferred": "a",
        },
        {
            "code": "def slow_function(n):\n    if n <= 1:\n        return n\n    return slow_function(n-1) + slow_function(n-2)",
            "feedback_a": "Performance: This recursive fibonacci is exponential time. Use memoization or iteration.",
            "feedback_b": "Works.",
            "preferred": "a",
        },
        {
            "code": "user_input = input('Enter command: ')\neval(user_input)",
            "feedback_a": "Security: Never use eval() on user input. Use ast.literal_eval() or a proper parser.",
            "feedback_b": "Looks fine.",
            "preferred": "a",
        },
        {
            "code": "def greet(name):\n    print('Hello, ' + name + '!')",
            "feedback_a": "Consider using f-strings: `f'Hello, {name}!'`",
            "feedback_b": "This is fine.",
            "preferred": "a",
        },
        {
            "code": "data = []\nfor _ in range(1000000):\n    data.append(compute())",
            "feedback_a": "Good.",
            "feedback_b": "Performance: Consider using a generator to avoid storing all results in memory.",
            "preferred": "b",
        },
    ]

    # Save to temp file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(preference_data, f)
        temp_path = f.name

    print(f"\nCreated {len(preference_data)} synthetic preference pairs")
    print(f"Saved to: {temp_path}")

    # Test MockRewardModel
    print("\n" + "-" * 60)
    print("Testing MockRewardModel (random scores)")
    print("-" * 60)

    mock_model = MockRewardModel(seed=42)

    code = "def hello(): pass"
    feedback = "Consider adding docstring"
    score = mock_model.score(code, feedback)
    print(f"Score for code-feedback pair: {score:.3f}")

    # Test batch scoring
    codes = ["def a(): pass", "def b(): pass"]
    feedbacks = ["Good.", "Add docstring."]
    scores = mock_model.score_batch(codes, feedbacks)
    print(f"Batch scores: {[f'{s:.3f}' for s in scores]}")

    # Test mock training
    history = mock_model.train_on_preferences(temp_path, epochs=3)
    print(f"Mock training completed: {len(history['train_loss'])} epochs")

    # Test RewardModel (with mock training since no GPU)
    print("\n" + "-" * 60)
    print("Testing RewardModel (with random weights - no GPU)")
    print("-" * 60)

    model = RewardModel(device='cpu')

    # Score with random weights
    code = preference_data[0]['code']
    feedback_a = preference_data[0]['feedback_a']
    feedback_b = preference_data[0]['feedback_b']

    score_a = model.score(code, feedback_a)
    score_b = model.score(code, feedback_b)

    print(f"\nCode: {code[:50]}...")
    print(f"Feedback A score: {score_a:.3f}")
    print(f"Feedback B score: {score_b:.3f}")
    print(f"Preferred: A (expected A > B, got {score_a > score_b})")

    # Test save/load
    print("\n" + "-" * 60)
    print("Testing save/load")
    print("-" * 60)

    model_path = "/tmp/test_reward_model.pt"
    model.save(model_path)

    # Load into new model
    model2 = RewardModel(device='cpu')
    model2.load(model_path)

    # Verify same scores
    score_a2 = model2.score(code, feedback_a)
    print(f"Original score: {score_a:.6f}, Loaded score: {score_a2:.6f}")
    assert abs(score_a - score_a2) < 1e-6, "Scores don't match after loading!"
    print("✓ Save/load verification passed")

    # Cleanup
    os.unlink(temp_path)
    if os.path.exists(model_path):
        os.unlink(model_path)

    print("\n" + "=" * 60)
    print("Demonstration complete!")
    print("=" * 60)
