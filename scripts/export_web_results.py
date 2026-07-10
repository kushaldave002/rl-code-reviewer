"""
Turn the real training-run artifacts in models/ into web/results.json,
the small static file the demo page's "honest numbers" section fetches.

Run after agent/train.py and agent/train_reward.py have both produced
their outputs.

    python -m scripts.export_web_results
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    with open("models/eval_results.json") as f:
        eval_results = json.load(f)
    with open("models/reward_model_metrics.json") as f:
        reward_metrics = json.load(f)

    out = {
        "mean_reward": eval_results["mean_reward"],
        "std_reward": eval_results["std_reward"],
        "fixed_best_baseline_mean_reward": eval_results["fixed_best_baseline_mean_reward"],
        "fixed_best_baseline_action": eval_results["fixed_best_baseline_action"],
        "random_baseline_mean_reward": eval_results["random_baseline_mean_reward"],
        "reward_model_held_out_accuracy": reward_metrics["held_out_accuracy"],
        "action_distribution": eval_results["action_distribution"],
    }

    os.makedirs("web", exist_ok=True)
    with open("web/results.json", "w") as f:
        json.dump(out, f, indent=2)

    print("Wrote web/results.json:")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
