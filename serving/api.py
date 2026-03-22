"""
FastAPI server for serving the trained RL policy.

Endpoints for inference and health checks.
"""

import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from agent.ppo import PPOAgent
from llm.generator import FeedbackGenerator, MockGenerator
from llm.prompt_templates import ACTION_PROMPTS

# Global state
agent: Optional[PPOAgent] = None
generator: Optional[FeedbackGenerator] = None
encoder: Optional["MockEncoder"] = None

# Rate limiting: IP -> (count, reset_time)
rate_limit_store: Dict[str, tuple] = {}
RATE_LIMIT_REQUESTS = 10
RATE_LIMIT_WINDOW = 60  # seconds


class MockEncoder:
    """
    Simple mock encoder that creates a fixed-size state vector.

    Used for inference when CodeBERT is not available.
    Creates a deterministic encoding based on code content.
    """

    def __init__(self, state_dim: int = 784):
        self.state_dim = state_dim
        self._codebert = None
        self._use_codebert = False

    def load_codebert(self) -> None:
        """Load actual CodeBERT model for encoding."""
        from transformers import AutoTokenizer, AutoModel

        self._tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base")
        self._codebert = AutoModel.from_pretrained("microsoft/codebert-base")
        self._codebert.eval()
        self._use_codebert = True

    def encode(self, code: str, language: str = "python") -> np.ndarray:
        """
        Encode code into state vector.

        If CodeBERT is loaded, use it; otherwise use simple hashing.
        """
        if self._use_codebert and self._codebert is not None:
            return self._encode_with_codebert(code)
        return self._encode_mock(code)

    def _encode_with_codebert(self, code: str) -> np.ndarray:
        """Encode using CodeBERT."""
        import torch

        inputs = self._tokenizer(
            code,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )

        with torch.no_grad():
            outputs = self._codebert(**inputs)
            # Use CLS token embedding
            cls_embedding = outputs.last_hidden_state[:, 0, :].numpy()

        # Pad or truncate to state_dim
        if cls_embedding.shape[1] < self.state_dim:
            padded = np.zeros((1, self.state_dim))
            padded[:, : cls_embedding.shape[1]] = cls_embedding
        else:
            padded = cls_embedding[:, : self.state_dim]

        return padded[0]

    def _encode_mock(self, code: str) -> np.ndarray:
        """
        Create deterministic mock encoding from code.

        Uses hash-based features to ensure same code produces same encoding.
        """
        # Simple feature extraction
        features = np.zeros(self.state_dim)

        # Character-level statistics
        code_bytes = code.encode("utf-8")

        # Hash-based features
        for i, byte in enumerate(code_bytes[: self.state_dim]):
            features[i] = byte / 255.0

        # Add structural features
        features[256] = len(code) / 1000.0  # normalized length
        features[257] = code.count("\n") / 50.0  # normalized line count
        features[258] = code.count("def ") / 10.0  # function count
        features[259] = code.count("class ") / 10.0  # class count
        features[260] = code.count("import") / 10.0  # import count
        features[261] = code.count("if ") / 10.0  # conditionals
        features[262] = code.count("for ") / 10.0  # loops
        features[263] = code.count("while ") / 10.0  # while loops

        # Security keyword indicators
        security_keywords = ["exec", "eval", "input", "pickle", "yaml.load", "shell"]
        for i, keyword in enumerate(security_keywords):
            if i + 264 < self.state_dim:
                features[264 + i] = 1.0 if keyword in code else 0.0

        # Normalize
        features = np.clip(features, 0, 1)

        return features


# Action mapping for inference
# Maps (bug_type, detail_level) -> action int
ACTION_MAP = {
    # General/security focus
    ("security", "brief"): 0,
    ("security", "detailed"): 1,
    # Logic focus
    ("logic", "brief"): 2,
    ("logic", "detailed"): 3,
    # Style focus
    ("style", "brief"): 4,
    ("style", "detailed"): 5,
    # Performance focus
    ("performance", "brief"): 6,
    ("performance", "detailed"): 7,
    # Default mappings for auto
    ("auto", "brief"): 0,
    ("auto", "detailed"): 3,
}


# Request/Response models
class ReviewRequest(BaseModel):
    code: str
    language: str = "python"
    bug_type: str = "auto"
    detail_level: str = "auto"


class ReviewResponse(BaseModel):
    feedback: str
    action_taken: str
    confidence: float
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class ActionInfo(BaseModel):
    id: int
    name: str
    description: str


class ActionsResponse(BaseModel):
    actions: List[ActionInfo]


def infer_bug_type(code: str) -> str:
    """
    Infer bug type from code using simple keyword matching.

    Returns one of: security, performance, logic, style
    """
    code_lower = code.lower()

    # Security keywords
    security_keywords = [
        "exec", "eval", "input(", "pickle", "yaml.load",
        "shell", "subprocess", "sql", "password", "secret",
        "auth", "token", "hashlib", "crypto"
    ]
    security_score = sum(1 for kw in security_keywords if kw in code_lower)

    # Performance keywords
    perf_keywords = [
        "for ", "while ", "loop", "recursive", "fibonacci",
        "sort", "search", "optimize", "slow", "fast"
    ]
    perf_score = sum(1 for kw in perf_keywords if kw in code_lower)

    # Logic keywords
    logic_keywords = [
        "if ", "else", "elif", "try:", "except", "raise",
        "assert", "return", "yield", "lambda"
    ]
    logic_score = sum(1 for kw in logic_keywords if kw in code_lower)

    # Determine primary type
    scores = [
        ("security", security_score * 2),  # Weight security higher
        ("performance", perf_score),
        ("logic", logic_score),
    ]
    scores.sort(key=lambda x: x[1], reverse=True)

    if scores[0][1] > 0:
        return scores[0][0]
    return "logic"  # Default


def get_action_from_request(bug_type: str, detail_level: str) -> int:
    """
    Map bug_type and detail_level to action integer.

    Auto-values are resolved before this function.
    """
    key = (bug_type, detail_level)
    if key in ACTION_MAP:
        return ACTION_MAP[key]
    # Fallback to detailed logic review
    return 3


def check_rate_limit(client_ip: str) -> bool:
    """
    Check if request is within rate limit.

    Returns True if allowed, False if exceeded.
    """
    now = time.time()

    if client_ip in rate_limit_store:
        count, reset_time = rate_limit_store[client_ip]
        if now > reset_time:
            # Reset window
            rate_limit_store[client_ip] = (1, now + RATE_LIMIT_WINDOW)
            return True
        elif count < RATE_LIMIT_REQUESTS:
            # Increment count
            rate_limit_store[client_ip] = (count + 1, reset_time)
            return True
        else:
            # Rate limit exceeded
            return False
    else:
        # New client
        rate_limit_store[client_ip] = (1, now + RATE_LIMIT_WINDOW)
        return True


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for startup and shutdown.

    Loads models on startup, cleans up on shutdown.
    """
    global agent, generator, encoder

    print("=" * 60)
    print("Starting RL Code Reviewer API")
    print("=" * 60)

    # Initialize encoder
    load_codebert = os.getenv("LOAD_CODEBERT", "false").lower() == "true"
    encoder = MockEncoder(state_dim=784)

    if load_codebert:
        try:
            print("Loading CodeBERT encoder...")
            encoder.load_codebert()
            print("CodeBERT loaded successfully")
        except Exception as e:
            print(f"Failed to load CodeBERT: {e}")
            print("Falling back to mock encoder")
    else:
        print("Using mock encoder (set LOAD_CODEBERT=true to use CodeBERT)")

    # Initialize agent
    agent = PPOAgent(state_dim=784, action_dim=8, device="cpu")

    model_path = os.getenv("MODEL_PATH", "models/final_model.pt")
    if os.path.exists(model_path):
        try:
            agent.load(model_path)
            print(f"Loaded model from {model_path}")
        except Exception as e:
            print(f"Failed to load model from {model_path}: {e}")
            print("Using randomly initialized model")
    else:
        print(f"Model file not found: {model_path}")
        print("Using randomly initialized model (for testing)")

    # Initialize generator
    use_mock = os.getenv("USE_MOCK_GENERATOR", "true").lower() == "true"
    if use_mock:
        print("Using MockGenerator (set USE_MOCK_GENERATOR=false for real LLM)")
        generator = MockGenerator()
    else:
        try:
            print("Loading FeedbackGenerator (Mistral 7B)...")
            generator = FeedbackGenerator(
                model_name="mistralai/Mistral-7B-Instruct-v0.2",
                device="cuda" if torch.cuda.is_available() else "cpu",
                load_in_4bit=True,
            )
            print("FeedbackGenerator loaded successfully")
        except Exception as e:
            print(f"Failed to load FeedbackGenerator: {e}")
            print("Falling back to MockGenerator")
            generator = MockGenerator()

    print("=" * 60)
    print("API ready")
    print("=" * 60)

    yield

    # Shutdown
    print("Shutting down API...")
    agent = None
    generator = None
    encoder = None
    rate_limit_store.clear()


# Create FastAPI app
app = FastAPI(
    title="RL Code Reviewer API",
    description="Reinforcement Learning based adaptive code review",
    version="1.0.0",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def logging_middleware(request: Request, call_next):
    """
    Log all requests with timing and client info.
    """
    start_time = time.time()
    client_ip = request.client.host if request.client else "unknown"

    # Log request
    print(f"[{datetime.now().isoformat()}] {client_ip} - {request.method} {request.url.path}")

    # Check rate limit
    if not check_rate_limit(client_ip):
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={"detail": "Rate limit exceeded. Max 10 requests per minute."},
        )

    # Process request
    response = await call_next(request)

    # Log response
    duration = (time.time() - start_time) * 1000
    print(f"[{datetime.now().isoformat()}] {client_ip} - {response.status_code} - {duration:.2f}ms")

    return response


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.

    Returns API status and whether models are loaded.
    """
    return HealthResponse(
        status="ok",
        model_loaded=agent is not None and generator is not None,
    )


@app.get("/actions", response_model=ActionsResponse)
async def get_actions():
    """
    Get all available actions with descriptions.

    Returns the 8 discrete actions the RL policy can select.
    """
    actions = []
    for action_id in range(8):
        if action_id in ACTION_PROMPTS:
            config = ACTION_PROMPTS[action_id]
            actions.append(
                ActionInfo(
                    id=action_id,
                    name=config["name"],
                    description=config["instruction"][:100] + "...",
                )
            )

    return ActionsResponse(actions=actions)


@app.post("/review", response_model=ReviewResponse)
async def review_code(request: ReviewRequest):
    """
    Generate code review feedback.

    Uses the RL policy to select the optimal action and generates
    feedback using the selected prompt template.
    """
    start_time = time.time()

    if agent is None or generator is None or encoder is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models not loaded. Please wait for startup to complete.",
        )

    # Resolve auto values
    bug_type = request.bug_type
    detail_level = request.detail_level

    if bug_type == "auto":
        bug_type = infer_bug_type(request.code)
        print(f"  Inferred bug_type: {bug_type}")

    if detail_level == "auto":
        detail_level = "detailed"

    # Map to action
    action = get_action_from_request(bug_type, detail_level)
    print(f"  Selected action: {action} ({ACTION_PROMPTS[action]['name']})")

    # Encode state
    state = encoder.encode(request.code, request.language)

    # Get action from policy (greedy/argmax for inference)
    selected_action, log_prob, value = agent.select_action(state, deterministic=True)

    # Override with user preference if specified (not auto)
    if request.bug_type != "auto" or request.detail_level != "auto":
        final_action = action
    else:
        final_action = selected_action

    # Generate feedback
    feedback = generator.generate(request.code, final_action)

    # Calculate confidence from log_prob
    confidence = np.exp(log_prob)

    latency_ms = (time.time() - start_time) * 1000

    action_name = ACTION_PROMPTS[final_action]["name"]

    return ReviewResponse(
        feedback=feedback,
        action_taken=action_name,
        confidence=float(confidence),
        latency_ms=float(latency_ms),
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
