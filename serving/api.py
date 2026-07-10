"""
FastAPI server for the trained RL policy.

Builds the exact same 784-dim state the policy was trained on (CodeBERT
embedding + 16-dim bug-context vector, see env/code_review_env.py) and
generates the actual review text via Groq. Exposes the policy's full
action-probability distribution, not just its top pick -- that's the
demo's whole point: showing *why* it chose a strategy, not just the result.

The previous version of this file built state from an unrelated hash-based
MockEncoder that had nothing to do with the CodeBERT+context format the
policy was actually trained on -- a real policy loaded here would have been
given inputs it had never seen anything like during training.
"""

import json
import os
import time
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from agent.ppo import PPOAgent
from env.code_review_env import CodeBERTEncoder, encode_bug_context
from env.context_features import infer_context_features
from llm.generator import GroqGenerator, MockGenerator
from llm.prompt_templates import ACTION_PROMPTS

ACTION_NAMES = [ACTION_PROMPTS[i]["name"] for i in range(8)]

# Global state, populated in lifespan()
agent: Optional[PPOAgent] = None
generator = None
encoder: Optional[CodeBERTEncoder] = None
mask_bug_type: bool = False

rate_limit_store: Dict[str, tuple] = {}
RATE_LIMIT_REQUESTS = 20
RATE_LIMIT_WINDOW = 60  # seconds


class ReviewRequest(BaseModel):
    code: str
    language: str = "python"


class ActionProbability(BaseModel):
    action: str
    probability: float


class ReviewResponse(BaseModel):
    feedback: str
    action_taken: str
    action_probabilities: List[ActionProbability]
    inferred_context: Dict[str, object]
    used_context: bool
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    mask_bug_type: bool


def check_rate_limit(client_ip: str) -> bool:
    now = time.time()
    if client_ip in rate_limit_store:
        count, reset_time = rate_limit_store[client_ip]
        if now > reset_time:
            rate_limit_store[client_ip] = (1, now + RATE_LIMIT_WINDOW)
            return True
        elif count < RATE_LIMIT_REQUESTS:
            rate_limit_store[client_ip] = (count + 1, reset_time)
            return True
        return False
    rate_limit_store[client_ip] = (1, now + RATE_LIMIT_WINDOW)
    return True


def load_models():
    """Populate the agent/generator/encoder globals. Called from the FastAPI
    lifespan for standalone (Docker/Cloud Run) deployment, and directly from
    app.py for the HF Space, which mounts this app onto Gradio's after
    Gradio's own ASGI lifespan has already fired -- too late for Starlette's
    normal lifespan-forwarding-to-mounted-apps to reach it."""
    global agent, generator, encoder, mask_bug_type

    print("=" * 60)
    print("Starting RL Code Reviewer API")
    print("=" * 60)

    model_dir = os.getenv("MODEL_DIR", "models")
    model_path = os.path.join(model_dir, "final_model.pt")
    config_path = os.path.join(model_dir, "training_config.json")

    if os.path.exists(config_path):
        with open(config_path) as f:
            training_config = json.load(f)
        mask_bug_type = bool(training_config.get("mask_bug_type", False))
    print(f"mask_bug_type (state excludes bug-type hint): {mask_bug_type}")

    encoder = CodeBERTEncoder()

    agent = PPOAgent(state_dim=784, action_dim=8, device="cpu")
    if os.path.exists(model_path):
        agent.load(model_path)
        print(f"Loaded policy from {model_path}")
    else:
        print(f"WARNING: no checkpoint at {model_path}, serving a randomly-initialized policy")

    use_mock = os.getenv("USE_MOCK_GENERATOR", "false").lower() == "true"
    if use_mock:
        print("Using MockGenerator (set USE_MOCK_GENERATOR=false for real Groq output)")
        generator = MockGenerator()
    else:
        try:
            generator = GroqGenerator()
            print(f"Using Groq model: {generator.model_name}")
        except Exception as e:
            print(f"Failed to init GroqGenerator ({e}), falling back to MockGenerator")
            generator = MockGenerator()

    print("API ready")
    print("=" * 60)


def unload_models():
    global agent, generator, encoder
    agent = None
    generator = None
    encoder = None
    rate_limit_store.clear()


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_models()
    yield
    unload_models()


app = FastAPI(
    title="RL Code Reviewer API",
    description="Adaptive code review feedback via a PPO policy over a frozen LLM",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    client_ip = request.client.host if request.client else "unknown"
    if not check_rate_limit(client_ip):
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={"detail": f"Rate limit exceeded. Max {RATE_LIMIT_REQUESTS} requests per minute."},
        )
    return await call_next(request)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="ok",
        model_loaded=agent is not None and generator is not None,
        mask_bug_type=mask_bug_type,
    )


@app.get("/actions")
async def get_actions():
    return {
        "actions": [
            {"id": i, "name": ACTION_PROMPTS[i]["name"], "instruction": ACTION_PROMPTS[i]["instruction"]}
            for i in range(8)
        ]
    }


@app.post("/review", response_model=ReviewResponse)
async def review_code(request: ReviewRequest):
    start_time = time.time()

    if agent is None or generator is None or encoder is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models not loaded. Please wait for startup to complete.",
        )
    if not request.code.strip():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="code must not be empty")

    # Build the exact 784-dim state the policy was trained on
    code_embedding = encoder.encode(request.code)
    inferred_context = infer_context_features(request.code, request.language)

    if mask_bug_type:
        context_vec = np.zeros(16, dtype=np.float32)
    else:
        context_vec = encode_bug_context(inferred_context)

    state = np.concatenate([code_embedding, context_vec]).astype(np.float32)

    action, _, _ = agent.select_action(state, deterministic=True)
    probs = agent.action_probs(state)

    feedback = generator.generate(request.code, action)

    latency_ms = (time.time() - start_time) * 1000

    return ReviewResponse(
        feedback=feedback,
        action_taken=ACTION_NAMES[action],
        action_probabilities=[
            ActionProbability(action=ACTION_NAMES[i], probability=float(probs[i])) for i in range(8)
        ],
        inferred_context=inferred_context,
        used_context=not mask_bug_type,
        latency_ms=float(latency_ms),
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))
