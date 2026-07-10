"""
Train the reward model on real preference pairs (data/preference_pairs.json,
built by data/build_preference_pairs_from_cache.py from real Groq-generated
feedback).

This script existed only as a README code block before -- there was no
agent/train_reward.py in the repo to run it.

Usage:
    python -m agent.train_reward --epochs 8
"""

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.reward_model import RewardModel

DEFAULT_DATA_PATH = "data/preference_pairs.json"
DEFAULT_OUTPUT_DIR = "models"


def main():
    parser = argparse.ArgumentParser(description="Train the Bradley-Terry reward model")
    parser.add_argument("--data_path", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.data_path, "r", encoding="utf-8") as f:
        all_pairs = json.load(f)

    # Held-out test set: never touched during training or the internal
    # train_on_preferences val split. This is what evaluate_accuracy() below
    # actually reports.
    rng = random.Random(args.seed)
    shuffled = all_pairs.copy()
    rng.shuffle(shuffled)
    split = int(0.8 * len(shuffled))
    trainval_pairs = shuffled[:split]
    held_out_pairs = shuffled[split:]

    trainval_path = os.path.join(args.output_dir, "_reward_trainval.json")
    with open(trainval_path, "w", encoding="utf-8") as f:
        json.dump(trainval_pairs, f)

    print(f"Total pairs: {len(all_pairs)} | train+val: {len(trainval_pairs)} | held-out: {len(held_out_pairs)}")

    model = RewardModel(device="cpu")

    output_path = os.path.join(args.output_dir, "reward_model.pt")
    history = model.train_on_preferences(
        trainval_path,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        save_best=True,
        output_path=output_path,
        seed=args.seed,
    )

    os.remove(trainval_path)

    held_out_accuracy = model.evaluate_accuracy(held_out_pairs) if held_out_pairs else None

    print(f"\nFinal train loss: {history['train_loss'][-1]:.4f}")
    print(f"Final val loss:   {history['val_loss'][-1]:.4f}")
    if held_out_accuracy is not None:
        print(f"Held-out preference accuracy: {held_out_accuracy:.3f} (0.5 = chance)")

    metrics = {
        "train_loss": history["train_loss"],
        "val_loss": history["val_loss"],
        "held_out_accuracy": held_out_accuracy,
        "n_train_val_pairs": len(trainval_pairs),
        "n_held_out_pairs": len(held_out_pairs),
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "seed": args.seed,
    }
    metrics_path = os.path.join(args.output_dir, "reward_model_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to {metrics_path}")
    print(f"Saved reward model to {output_path}")


if __name__ == "__main__":
    main()
