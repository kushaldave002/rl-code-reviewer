"""
Entrypoint for the Hugging Face Space (Gradio SDK, ZeroGPU hardware --
free CPU-basic Spaces are no longer offered to new accounts).

Mounts a small Gradio UI onto the existing FastAPI app (serving/api.py) so the
`/health`, `/actions`, `/review` routes the frontend (web/) already calls keep
working unchanged, while the Space also gets a visual demo at "/".
"""

import os

import gradio as gr
import numpy as np
import spaces

import serving.api as api
from env.code_review_env import encode_bug_context
from env.context_features import infer_context_features

ACTION_NAMES = api.ACTION_NAMES


# ZeroGPU refuses to start a Space with no @spaces.GPU function at all. The
# model itself runs on CPU (device="cpu" in PPOAgent, no CUDA needed) -- this
# decorator only satisfies that startup check.
@spaces.GPU
def run_review(code: str, language: str):
    if api.agent is None or api.generator is None or api.encoder is None:
        return "Models still loading -- try again in a few seconds.", {}
    if not code.strip():
        return "Enter some code first.", {}

    code_embedding = api.encoder.encode(code)
    inferred_context = infer_context_features(code, language)

    if api.mask_bug_type:
        context_vec = np.zeros(16, dtype=np.float32)
    else:
        context_vec = encode_bug_context(inferred_context)

    state = np.concatenate([code_embedding, context_vec]).astype(np.float32)

    action, _, _ = api.agent.select_action(state, deterministic=True)
    probs = api.agent.action_probs(state)
    feedback = api.generator.generate(code, action)

    action_probs = {ACTION_NAMES[i]: float(probs[i]) for i in range(8)}
    return feedback, action_probs


demo = gr.Interface(
    fn=run_review,
    inputs=[
        gr.Code(label="Code", language="python"),
        gr.Dropdown(["python", "javascript", "java", "go"], value="python", label="Language"),
    ],
    outputs=[
        gr.Textbox(label="Review feedback", lines=8),
        gr.Label(label="Action probabilities"),
    ],
    title="RL Code Reviewer",
    description="A PPO policy picks a review strategy (which of 8 prompts to use) based on the code, then an LLM generates feedback with it.",
)

# Custom FastAPI routes (/health, /actions, /review) are registered on
# api.app before this mount, so they still take priority over Gradio's own
# routes at the same paths.
app = gr.mount_gradio_app(api.app, demo, path="/")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 7860)))
