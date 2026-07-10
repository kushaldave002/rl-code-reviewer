---
title: RL Code Reviewer API
emoji: 🔍
colorFrom: blue
colorTo: purple
sdk: gradio
app_file: app.py
pinned: false
license: mit
---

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

The policy is trained with PPO against a reward of **1.0 if its chosen action's category matches
the snippet's actual issue, 0.0 otherwise**. That sounds almost too simple to call "reinforcement
learning" — see [Scope & honesty](#scope--honesty) for why it ended up this way, and what a
fancier learned reward model actually got us on 43 snippets (short answer: not enough signal to
train against). The policy has to recover "what's actually wrong with this code" from a 768-dim
CodeBERT embedding alone; nothing in its input tells it the category directly.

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
- **A real bug got fixed first**: the RL environment's reward function used to call
  `reward_model.score("", feedback)` — a hardcoded empty string for the code, and a fixed
  placeholder string for the feedback. Reward depended only on which action was picked, never
  on the actual code, which means the "adaptive" policy the original README described was
  structurally impossible to train.
- **We tried a learned reward model first, and it didn't work — here's exactly why.** Every
  snippet × action (344 total) was sent to Groq for real feedback text
  (`data/generate_feedback_cache.py`), and a Bradley-Terry reward model was trained on it
  (`env/reward_model.py`). Two real bugs surfaced along the way, each caught with a diagnostic
  script rather than assumed away:
  1. The first preference-pair construction confounded category with detail-level (every pair
     was *correct-category-detailed* vs. *wrong-category-brief*), so the model could satisfy
     every pair by learning "longer text wins" and completely ignoring category — confirmed at
     0.256 category-selection accuracy, chance level for 4 classes
     (`scripts/diagnose_reward_model.py`).
  2. After rebuilding pairs to hold detail level constant, `RewardModelNet` still floored its
     Bradley-Terry loss near ln(2) — a sigmoid on *each* individual score bounded both scores to
     [0,1] before a second sigmoid was applied to their *difference* in the loss, capping how
     large that difference could ever get. Removed the per-score sigmoid.
  3. Even fixed, the gap between the reward model's oracle (best action per snippet) and its
     single best fixed action asymptoted around 0.02 — inside the noise band of the reward
     itself. A policy trained against that signal has nothing worth exploiting and reliably
     mode-collapsed to a single constant action (confirmed twice, with different collapsed
     actions each time).
- **So the shipped policy uses a direct category-match reward instead** — simple, but with real
  headroom (oracle = 1.0, single-best-guess baseline ≈ 0.28–0.5 depending on eval split). A
  quick linear probe (`LogisticRegression` on CodeBERT embeddings, 5-fold CV) confirmed
  category *is* linearly recoverable from the embedding (0.53 mean accuracy vs. 0.25 chance)
  before spending a training run on it.
- **An ablation, not just a headline number.** The 16-dim context vector the policy can optionally
  see includes a one-hot bug-type flag — a policy fed that flag can "solve" this task by reading
  a label instead of understanding code. We trained both: the flag zeroed out (`--mask-bug-type`,
  content-only, CodeBERT embedding alone) and the flag included (full-state). See
  [Results](#results) for both numbers — only the content-only policy is deployed.

What's still small-scale / not done:

- 43 snippets, hand-written by one person, is a demonstration corpus, not a benchmark. Real
  variance across a larger, independently-sourced dataset would likely be different.
- Category-match is a coarse reward. It rewards picking the right *category* of review, not the
  quality of the generated text — a real quality signal (human preference, or a reward model
  trained on more than 43 examples) is the natural next step, not a solved problem here.
- No production-scale Microsoft CodeReviewer training happened. The loader for it
  (`data/preprocess.py::load_codereviewer_dataset`) still works if you point it at a real
  HuggingFace dataset id — it just isn't what produced the numbers below.

---

## Results

All numbers are held-out (never seen during training), 100 greedy-eval episodes,
`scripts/compare_ablation.py` / `models/eval_results.json`, from an actual run — regenerate
yourself with `./scripts/run_pipeline.sh`.

| | Category accuracy (held-out) |
|---|---|
| Random | 30% |
| Best single fixed guess | 50% |
| **Shipped policy** (CodeBERT embedding only, no category hint) | **66%** |
| Full-state ablation (embedding + handed-in category flag, *not deployed*) | 89% |

The full-state number is expected and not the achievement — with the true category sitting
directly in its input, a policy that just reads that flag gets close to the 100% oracle. The
shipped policy never sees that flag. Recovering category from the code embedding alone, at 66%
against a 50% best-fixed-guess baseline, is the real result.

![PPO training reward](docs/training_reward.png)
![Action distribution](docs/action_distribution.png)
![Policy vs baselines](docs/policy_vs_baselines.png)
![Ablation: does the policy need the bug-type hint?](docs/ablation.png)

The chart below is from the abandoned learned-reward-model approach (see
[Scope & honesty](#scope--honesty)) — included because a flat loss curve stuck near chance is
itself the evidence for why that path was dropped, not because it's a good result.

![Reward model training (abandoned approach, included for the diagnostic value)](docs/reward_model_loss.png)

All charts are generated directly from the JSON artifacts in `models/` by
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
| State encoder | CodeBERT (`microsoft/codebert-base`), 768-dim (shipped policy uses this alone; the 16-dim bug-context vector exists for the full-state ablation) | `env/code_review_env.py` |
| Policy network | MLP (784 → 256 → 128 → 8 logits + value head), PPO | `agent/policy_net.py`, `agent/ppo.py` |
| Training reward | Category-match: 1.0 if the chosen action's category matches the snippet's true issue, else 0.0 | `agent/train.py::make_category_match_reward_fn` |
| Reward model (explored, not shipped) | CodeBERT + MiniLM embeddings → MLP → raw scalar, Bradley-Terry trained — see [Scope & honesty](#scope--honesty) for why this didn't make it into training | `env/reward_model.py` |
| LLM generator | Groq-hosted `llama-4-scout-17b-16e-instruct`, used at inference time to write the actual review text (was: local 4-bit Mistral 7B, GPU-only — swapped so this could actually be deployed) | `llm/generator.py` |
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
- **Backend** (`serving/`): Docker container on **Google Cloud Run** — the API process measured
  ~0.9GB RSS with CodeBERT loaded (`serving/Dockerfile` installs the CPU torch wheel, not the
  ~2GB CUDA default, but a 125M-param transformer plus the PyTorch/FastAPI runtime still adds
  up). That ruled out Render's free *and* Starter tier caps (512MB on both; Standard, the next
  tier that fits, is $25/mo), and Hugging Face Spaces' Docker/Gradio SDKs turned out to require a
  PRO subscription even on the free cpu-basic tier despite the static tier being free — a real
  correction from an earlier assumption in this repo's history. Cloud Run fits: 2GB memory,
  scale-to-zero, and free at this traffic (`cloudbuild.yaml` builds the image, `gcloud run
  deploy --allow-unauthenticated` ships it). Cold start after idle is ~20s; warm requests run
  ~3-5s. `render.yaml` is kept as a working blueprint (`plan: standard`) if you'd rather pay for
  Render instead.
- Tried fp16 for CodeBERT to fit under 512MB anyway — made memory *worse* (~1.16GB vs ~0.93GB at
  fp32), because PyTorch's CPU kernels upcast fp16 internally for most ops. Not a viable lever
  on CPU; noted in `env/code_review_env.py`.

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
