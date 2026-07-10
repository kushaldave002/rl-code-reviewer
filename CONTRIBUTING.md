# Contributing to RL Code Reviewer

Thank you for your interest in contributing! This guide explains how the system works and how to extend it.

## Table of Contents

1. [How the Reward Signal Works](#how-the-reward-signal-works)
2. [How to Add a New Action Type](#how-to-add-a-new-action-type)
3. [How to Swap in a Different LLM](#how-to-swap-in-a-different-llm)
4. [Development Setup](#development-setup)
5. [Testing](#testing)
6. [Code Style](#code-style)

---

## How the Reward Signal Works

The shipped policy trains against `agent/train.py::make_category_match_reward_fn` — a plain
function, not a learned model:

```python
reward = 1.0 if ACTION_TO_CATEGORY[action] == snippet_bug_type else 0.0
```

That's it. It got there via a learned Bradley-Terry reward model that turned out not to work
for this dataset size — the full story, including two real bugs found along the way, is in the
README's [Scope & honesty](README.md#scope--honesty) section. The short version: the learned
reward model's oracle-vs-best-fixed-action gap asymptoted at ~0.02, inside the reward's own
noise band, so PPO had nothing worth exploiting and mode-collapsed. Category-match has real
headroom (oracle 1.0 vs. a ~0.3-0.5 fixed baseline) and trains a genuinely adaptive policy.

The learned-reward path is still in the codebase and still runnable
(`--reward-mode learned` on `agent/train.py`, or `python -m agent.train_reward`) if you want to
pick it back up with more data or a different architecture — see below for where the bugs were
and what to check before trusting a new attempt.

### If you want to try the learned reward model again

1. **`env/reward_model.py::RewardModel` / `RewardModelNet`** — CodeBERT (768-dim) + MiniLM
   (384-dim) → MLP → a *raw scalar* (no sigmoid on the individual score; that was bug #2, see
   README). Bradley-Terry loss on top: `-log(σ(score_a - score_b))`.
2. **Before training on new preference pairs, run `scripts/diagnose_reward_model.py`** against
   the trained checkpoint. It checks two things a low loss number alone won't tell you: does the
   reward model's argmax action actually vary by snippet category (not stuck on one action), and
   is there a real gap between its oracle (best action per snippet) and its single best fixed
   action. If that gap is near zero, no amount of PPO tuning will produce an adaptive policy —
   fix the reward data or model first (this is bug #3 from the README).
3. **Preference pair construction matters more than it looks.** Hold every dimension you're not
   trying to teach constant across a pair. The original bug here was pairing
   *(correct-category, detailed)* against *(wrong-category, brief)* — two things varying at
   once let the model learn the easier one (text length) and ignore the one that mattered
   (category). See `data/build_preference_pairs_from_cache.py`.

Preference pairs are JSON objects:

```json
{
  "code": "def example(): pass",
  "feedback_a": "Add docstring.",
  "feedback_b": "Good function.",
  "preferred": "a"
}
```

---

## How to Add a New Action Type

The action space is currently Discrete(8) with these mappings:

| Action | Type | Detail |
|--------|------|--------|
| 0 | Security | Brief |
| 1 | Security | Detailed |
| 2 | Logic | Brief |
| 3 | Logic | Detailed |
| 4 | Style | Brief |
| 5 | Style | Detailed |
| 6 | Performance | Brief |
| 7 | Performance | Detailed |

To add new actions (e.g., Documentation focus):

### Step 1: Update Prompt Templates

Edit `llm/prompt_templates.py`:

```python
ACTION_PROMPTS[8] = {
    "name": "documentation_brief",
    "system": "You are a documentation-focused code reviewer.",
    "instruction": "Identify missing docstrings in 1-2 sentences.",
    "max_tokens": 150,
}

ACTION_PROMPTS[9] = {
    "name": "documentation_detailed",
    "system": "You are a senior engineer reviewing documentation.",
    "instruction": "Provide detailed documentation review covering...",
    "max_tokens": 400,
}
```

### Step 2: Update Action Maps

Edit `env/code_review_env.py`:

```python
ACTION_MAP = {
    # ... existing mappings ...
    8: ("documentation", "brief"),
    9: ("documentation", "detailed"),
}

ACTION_NAMES = {
    # ... existing names ...
    8: "documentation_brief",
    9: "documentation_detailed",
}
```

### Step 3: Update Policy Network

Edit `agent/policy_net.py`:

```python
# Change action_dim from 8 to 10
policy = PolicyNetwork(state_dim=784, action_dim=10)
```

### Step 4: Update Agent

Edit `agent/ppo.py`:

```python
agent = PPOAgent(state_dim=784, action_dim=10, ...)
```

### Step 5: Update API

`serving/api.py` reads action names/instructions straight from `ACTION_PROMPTS` in
`llm/prompt_templates.py`, so step 1 alone covers it -- no separate action map to edit there.

### Step 6: Re-train

The policy must be re-trained from scratch with the new action space.

---

## How to Swap in a Different LLM

The default is Mistral 7B Instruct, but you can use any HuggingFace model.

### Option 1: Use a Different Model (Same API)

Edit `llm/generator.py`:

```python
generator = FeedbackGenerator(
    model_name="meta-llama/Llama-2-7b-chat-hf",  # Change this
    device="cuda",
    load_in_4bit=True,
)
```

### Option 2: Custom Model Wrapper

Create a new generator class:

```python
# llm/custom_generator.py
from llm.generator import FeedbackGenerator

class CustomGenerator:
    def __init__(self, model_name, device):
        # Your custom initialization
        pass

    def generate(self, code: str, action: int) -> str:
        # Your custom generation logic
        return feedback
```

### Option 3: API-based Generation

This is what the repo actually ships: `llm/generator.py::GroqGenerator` calls a hosted API
instead of loading local weights, which is what makes deployment possible at all (a 4-bit
Mistral 7B needs a CUDA device; Render/Vercel don't have one). Same pattern applies for
OpenAI, Anthropic, etc.:

```python
import openai

class APIGenerator:
    def __init__(self, api_key):
        self.client = openai.OpenAI(api_key=api_key)

    def generate(self, code: str, action: int) -> str:
        from llm.prompt_templates import build_prompt

        prompt_data = build_prompt(code, action)

        response = self.client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": prompt_data["system_prompt"]},
                {"role": "user", "content": prompt_data["user_prompt"]},
            ],
        )

        return response.choices[0].message.content
```

### Configuration

Set via environment variable:

```bash
export LLM_MODEL_NAME="meta-llama/Llama-2-7b-chat-hf"
export USE_4BIT=true
python run.py train
```

---

## Development Setup

### 1. Clone and Install

```bash
git clone https://github.com/kushaldave002/rl-code-reviewer.git
cd rl-code-reviewer
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Pre-commit Hooks

```bash
pip install pre-commit
pre-commit install
```

### 3. Environment Variables

Create `.env` file:

```bash
HUGGINGFACE_TOKEN=your_token_here
LOAD_CODEBERT=false
USE_MOCK_GENERATOR=true
```

---

## Testing

Run all tests:

```bash
python run.py test
```

Run with coverage:

```bash
python run.py test --coverage
```

Run specific test:

```bash
python run.py test --match test_select_action
```

Write new tests in `tests/` following the existing patterns.

---

## Code Style

- **Formatter**: Black (`black .`)
- **Linter**: flake8 (`flake8 agent/ env/ llm/`)
- **Type Checker**: mypy (`mypy agent/ env/ llm/`)

### Guidelines

1. Use type hints for function signatures
2. Add docstrings for all public functions
3. Keep functions under 50 lines
4. Use descriptive variable names
5. Comment complex logic

---

## Questions?

Open an issue or reach out to the maintainers.

Happy contributing! 🚀
