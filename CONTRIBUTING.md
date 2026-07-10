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

The reward signal is the key feedback mechanism that trains the RL agent. Understanding it is essential for modifying or extending the system.

### Architecture

```
Code + Action (feedback type) → FeedbackGenerator → RewardModel → Scalar Reward
```

### Components

1. **FeedbackGenerator** (`llm/generator.py`)
   - Takes code and an action (0-7)
   - Uses prompt templates to generate review text
   - Returns a string feedback

2. **RewardModel** (`env/reward_model.py`)
   - Encodes code using CodeBERT (768-dim)
   - Encodes feedback using MiniLM (384-dim)
   - Neural network outputs scalar in [0, 1]
   - Trained on human preference pairs

3. **Reward Calculation** (in `env/code_review_env.py`)
   ```python
   reward = reward_model.score(code, generated_feedback)
   ```

### Preference Learning

The reward model is trained with Bradley-Terry loss:

```
Loss = -E[log σ(r(preferred) - r(rejected))]
```

Where:
- `r(code, feedback)` is the reward model output
- `preferred` is the better feedback (human-labeled)
- `rejected` is the worse feedback
- `σ` is the sigmoid function

### Training Data Format

Preference pairs are JSON objects:

```json
{
  "code": "def example(): pass",
  "feedback_a": "Add docstring.",
  "feedback_b": "Good function.",
  "preferred": "a"
}
```

### Tips for Reward Engineering

- **Higher is better**: Rewards should correlate with code improvement
- **Normalization**: Keep rewards in [0, 1] for stability
- **Sparse rewards**: The current system uses dense rewards (one per action)
- **Reward hacking**: Watch for the agent exploiting the reward function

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
git clone https://github.com/yourusername/rl-code-reviewer.git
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
