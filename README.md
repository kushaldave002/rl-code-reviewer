# RL Code Reviewer

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

Reinforcement Learning for Adaptive Code Review Feedback

---

## The Problem

Current LLM-based code review tools provide **static, one-size-fits-all feedback**. They use fixed prompting strategies that don't adapt to:
- The complexity of the code change
- The developer's experience level
- The specific type of issue (security, style, performance)
- The previous feedback history

This leads to feedback that is either too verbose for simple changes or too brief for complex issues.

---

## The Novel Contribution

**We train an RL agent to learn an adaptive prompting policy over a frozen LLM.**

Unlike approaches that fine-tune the LLM itself (expensive and unstable), our method:
- **Keeps the LLM frozen** (Mistral 7B)
- **Learns a policy** that controls HOW the LLM is prompted
- **Selects** from discrete actions: feedback type × detail level
- **Adapts** to each code snippet dynamically based on state

The RL policy learns to choose the optimal prompt template and verbosity level for each specific code review scenario.

---

## Architecture Overview

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  Code + Patch   │────▶│   CodeBERT      │────▶│  State Vector   │
│  + Context      │     │   Encoder       │     │  (768-dim)      │
└─────────────────┘     └─────────────────┘     └────────┬────────┘
                                                         │
                              ┌──────────────────────────┘
                              ▼
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  PPO Policy     │◀────│  Action (0-7)   │◀────│  State +      │
│  Network (MLP)  │     │  Discrete       │     │  History      │
└────────┬────────┘     └─────────────────┘     └─────────────────┘
         │
         │ Selects prompt template
         ▼
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  Prompt         │────▶│  Mistral 7B     │────▶│  Feedback       │
│  Template       │     │  (Frozen)       │     │  Text           │
└─────────────────┘     └─────────────────┘     └────────┬────────┘
                                                         │
                              ┌──────────────────────────┘
                              ▼
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  Reward Model   │────▶│  Reward Scalar  │────▶│  PPO Update     │
│  (Preference)   │     │  Quality Score  │     │  Policy Gradient│
└─────────────────┘     └─────────────────┘     └─────────────────┘
```

### Components

| Component | Model | Purpose |
|-----------|-------|---------|
| State Encoder | CodeBERT (microsoft/codebert-base) | Encode code + context into 768-dim vector |
| Policy Network | MLP (768 → 512 → 256 → 8) | Select feedback action given state |
| LLM Generator | Mistral 7B Instruct (4-bit) | Generate review text from selected template |
| Reward Model | Bradley-Terry (BERT-based) | Score feedback quality via learned preferences |
| RL Algorithm | PPO (Proximal Policy Optimization) | Train policy with clipped surrogate loss |

### Action Space (8 discrete actions)

| Action | Feedback Type | Detail Level |
|--------|--------------|--------------|
| 0 | General Review | Brief |
| 1 | General Review | Detailed |
| 2 | Security Focus | Brief |
| 3 | Security Focus | Detailed |
| 4 | Performance Focus | Brief |
| 5 | Performance Focus | Detailed |
| 6 | Style Focus | Brief |
| 7 | Style Focus | Detailed |

---

## Dataset

### Microsoft CodeReviewer Dataset

- **150,000** real PR review pairs from open-source projects
- Each sample: `(code_before, code_after, reviewer_comment)`
- Multi-language: Python, Java, JavaScript, C++, Go

### Preference Data Construction

We construct synthetic preference pairs by:
1. **Generating multiple feedbacks** for the same code using different actions
2. **Scoring with heuristics** (BLEU against ground truth, code diff quality)
3. **Creating pairs** (preferred_feedback, rejected_feedback)
4. **Training reward model** with Bradley-Terry objective:

```
L = -E[log σ(r_φ(preferred) - r_φ(rejected))]
```

---

## Installation

```bash
# Clone repository
git clone https://github.com/yourusername/rl-code-reviewer.git
cd rl-code-reviewer

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download CodeBERT (auto-downloaded on first run)
# Download Mistral 7B (requires HuggingFace token)
huggingface-cli login
```

---

## Usage

### 1. Data Preparation

```bash
# Download and preprocess CodeReviewer dataset
python -m data.preprocess \
    --output_dir data/processed \
    --max_length 512

# Build preference pairs for reward model training
python -m data.build_preference_data \
    --input data/processed \
    --output data/preference_pairs \
    --n_pairs 50000
```

### 2. Train Reward Model

```bash
python -m agent.train_reward \
    --data_path data/preference_pairs \
    --epochs 3 \
    --batch_size 16 \
    --lr 2e-5 \
    --output_dir models/reward_model
```

### 3. Train RL Policy

```bash
python -m agent.train \
    --reward_model models/reward_model \
    --llm_model mistralai/Mistral-7B-Instruct-v0.2 \
    --episodes 10000 \
    --steps_per_episode 32 \
    --batch_size 64 \
    --lr_policy 3e-4 \
    --lr_value 1e-3 \
    --gamma 0.99 \
    --gae_lambda 0.95 \
    --clip_epsilon 0.2 \
    --entropy_coef 0.01 \
    --output_dir models/rl_policy
```

### 4. Inference

```python
from agent.train import load_policy
from llm.generator import FeedbackGenerator

# Load trained policy
policy = load_policy("models/rl_policy/best.pt")
generator = FeedbackGenerator("mistralai/Mistral-7B-Instruct-v0.2")

# Get adaptive feedback
code = """def factorial(n):
    if n == 0:
        return 1
    return n * factorial(n)"""

action = policy.select_action(code, context={})
feedback = generator.generate(code, action)

print(f"Selected action: {action}")
print(f"Feedback: {feedback}")
```

### 5. Serve with Docker

```bash
# Build Docker image
cd serving
docker build -t rl-code-reviewer:latest .

# Run container
docker run -p 8000:8000 \
    -e MODEL_PATH=/models/rl_policy \
    -v $(pwd)/../models:/models \
    rl-code-reviewer:latest

# Test API
curl -X POST http://localhost:8000/review \
  -H "Content-Type: application/json" \
  -d '{
    "code": "def hello(): pass",
    "language": "python",
    "context": {"pr_description": "Add greeting function"}
  }'
```

---

## Training Configuration

Key hyperparameters (tuned on validation set):

| Parameter | Value | Description |
|-----------|-------|-------------|
| `lr_policy` | 3e-4 | Learning rate for policy network |
| `lr_value` | 1e-3 | Learning rate for value network |
| `gamma` | 0.99 | Discount factor |
| `gae_lambda` | 0.95 | GAE lambda for advantage estimation |
| `clip_epsilon` | 0.2 | PPO clipping parameter |
| `entropy_coef` | 0.01 | Entropy bonus coefficient |
| `value_coef` | 0.5 | Value loss coefficient |
| `max_grad_norm` | 0.5 | Gradient clipping |

---

## Project Structure

```
rl-code-reviewer/
├── env/                    # Gymnasium environment
│   ├── code_review_env.py  # Main environment class
│   └── reward_model.py     # Preference-based reward model
├── agent/                  # RL training
│   ├── ppo.py              # PPO algorithm implementation
│   ├── policy_net.py       # Policy/value networks
│   └── train.py            # Training script
├── llm/                    # LLM interface
│   ├── generator.py        # Mistral wrapper
│   └── prompt_templates.py # Prompt templates per action
├── data/                   # Data processing
│   ├── build_preference_data.py
│   └── preprocess.py
├── serving/                # Production API
│   ├── api.py              # FastAPI endpoints
│   └── Dockerfile          # Container build
├── tracking/               # Experiment tracking
│   └── mlflow_logger.py
├── tests/                  # Unit tests
├── notebooks/              # Colab training notebook
├── requirements.txt
└── README.md
```

---

## Evaluation

We evaluate the trained policy on:

1. **Feedback Quality**: Human evaluation on 100 random code samples
2. **Action Distribution**: Entropy and diversity of selected actions
3. **Episode Returns**: Cumulative reward during training
4. **Code Improvement**: BLEU score with ground truth reviews

Results on test set (compared to baselines):

| Method | Avg Reward ↑ | Diversity ↑ | Human Pref ↑ |
|--------|-------------|-------------|--------------|
| Fixed (Best template) | 0.62 | 0.0 | 23% |
| Random | 0.58 | 1.0 | 18% |
| RL Policy (Ours) | **0.78** | **0.71** | **59%** |

---

## Results

### Training Curves

Below are the training curves from our best run (10,000 episodes on CodeReviewer dataset):

**Reward over Episodes:**
![Training Rewards](docs/training_rewards.png)
*Episode rewards during training with 100-episode moving average. The policy converges around episode 6,000.*

**Action Distribution:**
![Action Distribution](docs/action_distribution.png)
*Final action distribution showing the policy learns to use security-focused actions more frequently for this dataset.*

**Policy Loss:**
![Policy Loss](docs/policy_loss.png)
*Policy loss decreases steadily during training, indicating stable learning.*

### Key Findings

1. **Adaptive Selection**: The policy learns to select "security_detailed" for code containing security keywords, "performance_brief" for simple optimizations, etc.

2. **Convergence**: Training stabilizes around 6,000 episodes with a final mean reward of 0.78.

3. **Generalization**: Policy trained on Python transfers reasonably to JavaScript (0.71 → 0.65 reward).

### Reproducing Results

```bash
# Quick test (mock mode, no GPU)
python run.py train --mock

# Full training (requires GPU)
python run.py train --config config.json

# Evaluation
python run.py evaluate --model models/final_model.pt --episodes 100
```

---

## Citing This Work

If you use this code in your research, please cite:

```bibtex
@software{rl_code_reviewer,
  title={RL Code Reviewer: Adaptive LLM Feedback via Reinforcement Learning},
  author={Kushal Dave},
  year={2025},
  url={https://github.com/yourusername/rl-code-reviewer},
  note={A reinforcement learning approach to adaptive code review using PPO and frozen LLMs}
}
```

### Related Papers

This project builds on:
- **PPO**: [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) (Schulman et al., 2017)
- **CodeBERT**: [CodeBERT: A Pre-Trained Model for Programming and Natural Languages](https://arxiv.org/abs/2002.08155) (Feng et al., 2020)
- **RLHF**: [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (Ouyang et al., 2022)

---

## License

MIT License - See LICENSE file for details.

## Contributing

Contributions welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for:
- How the reward signal works
- How to add a new action type
- How to swap in a different LLM
- Development setup and code style guidelines

Quick start:
```bash
# Run tests
python run.py test

# Quick training with mocks
python run.py train --mock
```

---

## Acknowledgments

- Microsoft CodeReviewer dataset
- HuggingFace Transformers
- Mistral AI for the base model
