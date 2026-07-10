"""
Compare the full-state policy against the mask-bug-type ablation --
the discriminating test for whether the policy is doing something real
(reading the CodeBERT embedding) or taking a shortcut (reading an explicit
bug-type flag that happens to sit in the state).

Run after both:
    python -m agent.train --episodes 3000 --model-save-dir models/full
    python -m agent.train --episodes 3000 --mask-bug-type --model-save-dir models/content_only

    python -m scripts.compare_ablation
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    with open("models/full/eval_results.json") as f:
        full = json.load(f)
    with open("models/content_only/eval_results.json") as f:
        content_only = json.load(f)

    print("Full state (CodeBERT + bug-type one-hot):", full["mean_reward"])
    print("Content-only (CodeBERT embedding alone): ", content_only["mean_reward"])
    print("Random baseline:                         ", full["random_baseline_mean_reward"])
    print("Best fixed template:                     ", full["fixed_best_baseline_mean_reward"])

    gap = full["mean_reward"] - content_only["mean_reward"]
    baseline = full["random_baseline_mean_reward"]
    content_lift = content_only["mean_reward"] - baseline

    verdict = (
        "content-only holds up close to full-state -- the policy is reading the code, "
        "not a category shortcut"
        if content_lift > 0.5 * (full["mean_reward"] - baseline)
        else "content-only collapses toward baseline -- the bug-type flag was doing "
        "most of the work in the full-state run"
    )
    print(f"\nVerdict: {verdict}")

    labels = ["Random", "Content-only\n(CodeBERT alone)", "Full state\n(+ bug-type hint)"]
    values = [full["random_baseline_mean_reward"], content_only["mean_reward"], full["mean_reward"]]
    colors = ["#ddd8cd", "#2b5fc4", "#1c1b19"]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, values, color=colors)
    ax.set_ylabel("Mean reward (fraction correct category)")
    ax.set_title("Ablation: does the policy need the bug-type hint?")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    os.makedirs("docs", exist_ok=True)
    fig.savefig("docs/ablation.png", dpi=150)
    plt.close(fig)

    with open("models/ablation_summary.json", "w") as f:
        json.dump({
            "full_state_mean_reward": full["mean_reward"],
            "content_only_mean_reward": content_only["mean_reward"],
            "random_baseline_mean_reward": full["random_baseline_mean_reward"],
            "fixed_best_baseline_mean_reward": full["fixed_best_baseline_mean_reward"],
            "verdict": verdict,
        }, f, indent=2)
    print("\nSaved docs/ablation.png and models/ablation_summary.json")


if __name__ == "__main__":
    main()
