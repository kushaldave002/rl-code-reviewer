"""
Check whether the reward model actually discriminates by category, or
whether it's only picking up a detail-level (length) shortcut.

For each snippet, scores all 8 cached (real Groq) feedbacks and checks:
  1. category-selection accuracy: does argmax_action land in the
     snippet's true bug_type?
  2. oracle ceiling: mean of the best action's score per snippet, vs.
     the best-fixed-action baseline. A near-zero gap means there's
     nothing for an adaptive policy to learn.

    python -m scripts.diagnose_reward_model
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.curated_snippets import load_curated_snippets
from env.reward_model import RewardModel

ACTION_TO_CATEGORY = {
    0: "security", 1: "security",
    2: "logic", 3: "logic",
    4: "style", 5: "style",
    6: "performance", 7: "performance",
}
ACTION_NAMES = [
    "security_brief", "security_detailed", "logic_brief", "logic_detailed",
    "style_brief", "style_detailed", "performance_brief", "performance_detailed",
]


def main():
    with open("data/feedback_cache.json", encoding="utf-8") as f:
        cache = json.load(f)

    snippets = load_curated_snippets()
    model = RewardModel(model_path="models/reward_model.pt", device="cpu")

    correct_category = 0
    argmax_counts = {name: 0 for name in ACTION_NAMES}
    fixed_action_scores = {a: [] for a in range(8)}
    oracle_scores = []

    for idx, snippet in enumerate(snippets):
        scores = []
        for action in range(8):
            feedback = cache[f"{idx}_{action}"]
            score = model.score(snippet["code"], feedback)
            scores.append(score)
            fixed_action_scores[action].append(score)

        best_action = max(range(8), key=lambda a: scores[a])
        argmax_counts[ACTION_NAMES[best_action]] += 1
        oracle_scores.append(scores[best_action])

        if ACTION_TO_CATEGORY[best_action] == snippet["bug_type"]:
            correct_category += 1

    n = len(snippets)
    category_accuracy = correct_category / n

    mean_fixed = {ACTION_NAMES[a]: sum(v) / n for a, v in fixed_action_scores.items()}
    best_fixed_action = max(mean_fixed, key=mean_fixed.get)
    best_fixed_mean = mean_fixed[best_fixed_action]
    oracle_mean = sum(oracle_scores) / n

    print(f"Snippets: {n}")
    print(f"\nArgmax action distribution (should be varied if category-sensitive):")
    for name, count in argmax_counts.items():
        if count:
            print(f"  {name}: {count}")

    print(f"\nCategory-selection accuracy (argmax action's category == true bug_type): {category_accuracy:.3f}")
    print(f"  (0.25 = chance across 4 categories)")

    print(f"\nBest fixed action (mean across all snippets): {best_fixed_action} = {best_fixed_mean:.4f}")
    print(f"Oracle mean (best action PER snippet):          {oracle_mean:.4f}")
    print(f"Oracle - fixed-best gap: {oracle_mean - best_fixed_mean:.4f}  <- max possible adaptive advantage")

    if oracle_mean - best_fixed_mean < 0.02:
        print("\nDIAGNOSIS: gap is ~0, reward model gives an adaptive policy nothing to learn.")
    else:
        print("\nDIAGNOSIS: real gap exists -- an adaptive policy could beat fixed-best.")


if __name__ == "__main__":
    main()
