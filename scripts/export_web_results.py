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
    # models/ holds the shipped content-only policy (see models/ablation_summary.json
    # for why: it recovers review category from the CodeBERT embedding alone,
    # rather than trivially reading a handed-in bug-type flag).
    with open("models/eval_results.json") as f:
        eval_results = json.load(f)
    with open("models/ablation_summary.json") as f:
        ablation = json.load(f)

    # Under the category-match reward, mean_reward *is* the fraction of
    # held-out snippets where the policy picked the correct review category
    # -- that's a more legible framing than "reward" for a demo audience.
    out = {
        "category_accuracy": eval_results["mean_reward"],
        "fixed_best_baseline_accuracy": eval_results["fixed_best_baseline_mean_reward"],
        "fixed_best_baseline_action": eval_results["fixed_best_baseline_action"],
        "random_baseline_accuracy": eval_results["random_baseline_mean_reward"],
        "full_state_accuracy": ablation["full_state_mean_reward"],
        "action_distribution": eval_results["action_distribution"],
    }

    os.makedirs("web", exist_ok=True)
    with open("web/results.json", "w") as f:
        json.dump(out, f, indent=2)

    print("Wrote web/results.json:")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
