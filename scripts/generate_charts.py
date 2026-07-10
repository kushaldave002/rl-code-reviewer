"""
Generate the charts the README embeds, from real training-run artifacts
in models/ (not fabricated numbers -- see models/reward_history.json,
models/eval_results.json, models/reward_model_metrics.json).

    python -m scripts.generate_charts
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OUT_DIR = "docs"
CATEGORY_COLORS = {
    "security": "#c4432b",
    "logic": "#2b5fc4",
    "style": "#7a4fc4",
    "performance": "#1f8f5f",
}


def moving_average(x, window=20):
    if len(x) < window:
        return x
    return np.convolve(x, np.ones(window) / window, mode="valid")


def plot_reward_curve():
    with open("models/reward_history.json") as f:
        history = json.load(f)

    rewards = history["episode_rewards"]
    smoothed = moving_average(rewards, window=min(20, max(1, len(rewards) // 10)))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(rewards, color="#ddd8cd", linewidth=0.8, label="per-episode reward")
    ax.plot(range(len(smoothed)), smoothed, color="#1c1b19", linewidth=2, label="moving average")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward (1 = correct category, 0 = wrong)")
    ax.set_title("PPO training reward — actual run")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "training_reward.png"), dpi=150)
    plt.close(fig)


def plot_action_distribution():
    with open("models/eval_results.json") as f:
        eval_results = json.load(f)

    dist = eval_results["action_distribution"]
    names = list(dist.keys())
    counts = list(dist.values())
    colors = [CATEGORY_COLORS.get(name.split("_")[0], "#999") for name in names]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(names, counts, color=colors)
    ax.set_ylabel("Times selected (held-out eval)")
    ax.set_title("Action distribution — actual run")
    plt.xticks(rotation=40, ha="right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "action_distribution.png"), dpi=150)
    plt.close(fig)


def plot_comparison():
    with open("models/eval_results.json") as f:
        eval_results = json.load(f)

    labels = ["Random", "Best fixed\ntemplate", "RL policy\n(held-out)"]
    values = [
        eval_results["random_baseline_mean_reward"],
        eval_results["fixed_best_baseline_mean_reward"],
        eval_results["mean_reward"],
    ]
    colors = ["#ddd8cd", "#a8a297", "#1c1b19"]

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.bar(labels, values, color=colors)
    ax.set_ylabel("Mean reward (fraction correct category)")
    ax.set_title("RL policy vs. baselines — same held-out snippets")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "policy_vs_baselines.png"), dpi=150)
    plt.close(fig)


def plot_reward_model_loss():
    with open("models/reward_model_metrics.json") as f:
        m = json.load(f)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(m["train_loss"], marker="o", label="train loss", color="#1c1b19")
    ax.plot(m["val_loss"], marker="o", label="val loss", color="#c4432b")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Bradley-Terry loss")
    ax.set_title(f"Reward model training (held-out accuracy: {m['held_out_accuracy']:.2f})")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "reward_model_loss.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    plot_reward_curve()
    plot_action_distribution()
    plot_comparison()
    plot_reward_model_loss()
    print(f"Charts written to {OUT_DIR}/")
