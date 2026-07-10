# RL Code Reviewer

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests: 24 passing](https://img.shields.io/badge/tests-24%20passing-brightgreen.svg)](tests/)

**[Live demo →](https://rl-code-reviewer.vercel.app)** &nbsp;·&nbsp; by [Kushal Dave](https://github.com/kushaldave002)

Most "AI code review" tools run one fixed prompt on every diff. This project trains a small
PPO policy to pick a review *strategy* — which of 8 (category × detail-level) prompts to use —
based on the code itself, then hands that prompt to an LLM. The interesting part isn't the
generated text; it's that a real reinforcement-learning loop, not a prompt template, is making
the decision, and the demo shows you that decision, not just the output.

This README is deliberately specific about what's real and what's small-scale. See
[Scope & honesty](#scope--honesty) before you read the numbers.

---

## What it actually does

```
code  ──▶  CodeBERT embedding  ──▶  PPO policy  ──▶  one of 8 review strategies
                                          │
                                          ▼
                              prompt template + code
                                          │
                                          ▼
                                Groq-hosted LLM  ──▶  review text
```

The policy is trained against a **reward model**, not human raters directly. The reward model
is a small network trained with Bradley-Terry preference loss on real LLM-generated feedback
for 43 hand-written code snippets, where "the review matching the snippet's actual issue,
written in detail" is preferred over "an unrelated brief review." That reward model then scores
whatever the policy's chosen action produces, and PPO optimizes against that score.

### The 8 actions

| # | Category | Detail |
|---|----------|--------|
| 0 | security | brief |
| 1 | security | detailed |
| 2 | logic | brief |
| 3 | logic | detailed |
| 4 | style | brief |
| 5 | style | detailed |
| 6 | performance | brief |
| 7 | performance | detailed |

---

## Scope & honesty

An earlier version of this README claimed results (0.78 mean reward, 59% human preference)
that were never produced by any actual run — `models/eval_results.json` at the time was
literally the output of `random.seed(42); random.random()`, unconnected to any model. It also
claimed training on the 150k-sample Microsoft CodeReviewer dataset, which the code never
actually downloaded (the loader call always failed and silently fell back to synthetic data).

What's real now:

- **43 hand-written code snippets** (`data/curated_snippets.py`), not 150k. Small on purpose —
  this is a demonstration of the mechanism, not a production-scale review tool.
- **Real reward-model training data**: every snippet × every action (344 total) was sent to
  Groq's `llama-4-scout-17b-16e-instruct` and the actual response saved
  (`data/generate_feedback_cache.py`). Preference labels are constructed by category match
  (detailed review of the *correct* category preferred over a brief review of a *wrong*
  category), but the text itself is genuine LLM output, not a template string.
- **A real bug got fixed along the way**: the RL environment's reward function used to call
  `reward_model.score("", feedback)` — a hardcoded empty string for the code, and a fixed
  placeholder string for the feedback (`agent/train.py`, `env/code_review_env.py` before this
  pass). Reward depended only on which action was picked, never on the actual code, which means
  the "adaptive" policy the original README described was structurally impossible to train.
  Fixed by threading the real snippet + the real cached Groq feedback through to the reward
  model (see `make_reward_fn` in `agent/train.py`).
- **An ablation, not just a headline number.** The 16-dim context vector fed to the policy
  includes a one-hot bug-type flag — if the reward is mostly a function of that flag matching
  the chosen action's category, a policy can "solve" this task by reading a label, not by
  understanding code. We trained a second policy with that flag zeroed out
  (`--mask-bug-type`), so it can only condition on the CodeBERT embedding, and compared it
  against the full-state version. See [Results](#results) for which one actually shipped.

What's still small-scale / not done:

- 43 snippets, hand-written by one person, is a demonstration corpus, not a benchmark. Real
  variance across a larger, independently-sourced dataset would likely be lower.
- The reward model's "preference" is a heuristic proxy (category + detail match), not human
  judgment. It's a reasonable proxy, not ground truth.
- No production-scale Microsoft CodeReviewer training happened. The loader for it
  (`data/preprocess.py::load_codereviewer_dataset`) still works if you point it at a real
  HuggingFace dataset id — it just isn't what produced the numbers below.

---

## Results

<!-- RESULTS_TABLE -->

![PPO training reward](docs/training_reward.png)
![Action distribution](docs/action_distribution.png)
![Policy vs baselines](docs/policy_vs_baselines.png)
![Reward model training](docs/reward_model_loss.png)
![Ablation: does the policy need the bug-type hint?](docs/ablation.png)

All four charts are generated directly from the JSON artifacts in `models/` by
`scripts/generate_charts.py` — regenerate them yourself with `./scripts/run_pipeline.sh`.

---

## Try it

**[rl-code-reviewer.vercel.app](https://rl-code-reviewer.vercel.app)** — paste code, see the
policy's full probability distribution over all 8 strategies (not just its top pick), the
context it inferred from your code, and the generated review.

---

## Architecture

| Component | What it is | Where |
|-----------|-----------|-------|
| State encoder | CodeBERT (`microsoft/codebert-base`), 768-dim, + 16-dim bug-context vector | `env/code_review_env.py` |
| Policy network | MLP (784 → 256 → 128 → 8 logits + value head), PPO | `agent/policy_net.py`, `agent/ppo.py` |
| Reward model | CodeBERT + MiniLM embeddings → MLP → [0,1], Bradley-Terry trained | `env/reward_model.py` |
| LLM generator | Groq-hosted `llama-4-scout-17b-16e-instruct` (was: local 4-bit Mistral 7B, GPU-only — swapped so this could actually be deployed) | `llm/generator.py` |
| Serving | FastAPI, builds the exact training-time state format, exposes the full action distribution | `serving/api.py` |
| Demo | Static HTML/CSS/JS, deployed to Vercel | `web/` |

---

## Running it yourself

```bash
git clone https://github.com/kushaldave002/rl-code-reviewer.git
cd rl-code-reviewer
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Set `GROQ_API_KEY` (free at [console.groq.com](https://console.groq.com)) in a `.env` file or
your shell environment. Then reproduce the full pipeline end to end, on CPU, no GPU required:

```bash
./scripts/run_pipeline.sh
```

Or step through it manually — see [CONTRIBUTING.md](CONTRIBUTING.md) for what each stage does.

Run tests:

```bash
pytest tests/ -v
```

Run the API locally:

```bash
USE_MOCK_GENERATOR=false GROQ_API_KEY=... uvicorn serving.api:app --reload
```

---

## Deployment

- **Frontend** (`web/`): static site on Vercel.
- **Backend** (`serving/`): Docker container on Render — CPU-only image (`serving/Dockerfile`
  installs the CPU torch wheel, not the ~2GB CUDA default), loads the trained policy checkpoint
  and CodeBERT encoder at startup, calls Groq for generation.

---

## Citing this work

```bibtex
@software{rl_code_reviewer,
  title={RL Code Reviewer: A PPO Policy for Adaptive Code Review Strategy Selection},
  author={Kushal Dave},
  year={2026},
  url={https://github.com/kushaldave002/rl-code-reviewer}
}
```

### Related work

- **PPO**: [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) (Schulman et al., 2017)
- **CodeBERT**: [CodeBERT: A Pre-Trained Model for Programming and Natural Languages](https://arxiv.org/abs/2002.08155) (Feng et al., 2020)
- **RLHF**: [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (Ouyang et al., 2022)

---

## License

MIT License — see [LICENSE](LICENSE).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for how the reward signal works, how to add a new
action type, and how to swap in a different LLM.
