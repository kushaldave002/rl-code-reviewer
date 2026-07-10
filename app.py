"""
Entrypoint for the Hugging Face Space (Gradio SDK, ZeroGPU hardware --
free CPU-basic Spaces are no longer offered to new accounts).

ZeroGPU's startup check only registers a Space's @spaces.GPU function when
Gradio's own demo.launch() runs the server -- a manually-run uvicorn server
never triggers that registration. So this mounts the existing FastAPI app
(serving/api.py) onto Gradio's app at /api instead of the other way around,
and lets demo.launch() own the server. Models are loaded directly via
api.load_models() rather than through api.app's own lifespan, since Gradio's
ASGI lifespan already runs before the mount exists -- Starlette never
forwards lifespan events to a sub-app mounted afterward.

SSR is disabled: Gradio's SSR mode puts a Node proxy in front of the Python
server and only forwards Gradio's own known routes through it, so our
mounted /api/* never reached the Python process behind it.
The frontend (web/config.js) points at <space-url>/api/review accordingly.
"""

import os

os.environ.setdefault("GRADIO_SSR_MODE", "False")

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

if __name__ == "__main__":
    api.load_models()
    # demo.launch() rebuilds demo.app internally (needed so ZeroGPU's
    # registration, which hooks launch() itself, actually sees the
    # @spaces.GPU function) -- so the app must exist before it can be
    # mounted onto. prevent_thread_lock lets launch() return once the real
    # server is up, instead of blocking here.
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", 7860)),
        prevent_thread_lock=True,
        ssr_mode=False,
    )
    demo.app.mount("/api", api.app)
    demo.block_thread()
