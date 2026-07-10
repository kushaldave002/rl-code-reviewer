#!/usr/bin/env bash
# Full reproduction pipeline, start to finish, CPU only. Requires
# GROQ_API_KEY in the environment (or a .env file).
#
#   ./scripts/run_pipeline.sh
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== 1/7: generating real feedback via Groq (one-time, 43 snippets x 8 actions) =="
python -m data.generate_feedback_cache

echo "== 2/7: building preference pairs from the real feedback cache =="
python -m data.build_preference_pairs_from_cache

echo "== 3/7: training the reward model (Bradley-Terry) -- exploratory, see README Scope & honesty =="
python -m agent.train_reward --epochs 15 --lr 3e-4 --batch_size 8

echo "== 4/7: diagnosing whether the reward model actually discriminates by category =="
python -m scripts.diagnose_reward_model
echo "(expected: near-chance oracle gap -- this is why the shipped policy uses a category-match"
echo " reward instead of the learned reward model above; see README Scope & honesty)"

echo "== 5/7: training the shipped policy (CodeBERT embedding only, category-match reward) =="
python -m agent.train --episodes 3000 --mask-bug-type --model-save-dir models/content_only

echo "== 6/7: training the full-state ablation (embedding + handed-in category flag) =="
python -m agent.train --episodes 3000 --model-save-dir models/full

echo "== 7/7: ablation comparison, deploy artifacts, charts, web export =="
python -m scripts.compare_ablation
cp models/content_only/final_model.pt models/content_only/training_config.json \
   models/content_only/eval_results.json models/content_only/final_metrics.json \
   models/content_only/reward_history.json models/
python -m scripts.generate_charts
python -m scripts.export_web_results

echo "Done. See docs/*.png, models/eval_results.json, web/results.json"
