#!/usr/bin/env bash
# Full reproduction pipeline, start to finish, CPU only. Requires
# GROQ_API_KEY in the environment (or a .env file).
#
#   ./scripts/run_pipeline.sh
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== 1/6: generating real feedback via Groq (one-time, ~40 snippets x 8 actions) =="
python -m data.generate_feedback_cache

echo "== 2/6: building preference pairs from the real feedback cache =="
python -m data.build_preference_pairs_from_cache

echo "== 3/6: training the reward model (Bradley-Terry) =="
python -m agent.train_reward --epochs 8

echo "== 4/6: training the full-state policy (CodeBERT + bug-type hint) =="
python -m agent.train --episodes 3000 --reward-model-path models/reward_model.pt --model-save-dir models/full

echo "== 5/6: training the content-only policy (ablation: CodeBERT alone) =="
python -m agent.train --episodes 3000 --mask-bug-type --reward-model-path models/reward_model.pt --model-save-dir models/content_only

echo "== 6/6: comparing ablation =="
python -m scripts.compare_ablation

echo ""
echo "Ablation verdict is in models/ablation_summary.json -- read it, then copy"
echo "whichever of models/full/ or models/content_only/ should actually be served"
echo "into models/ (final_model.pt + training_config.json), e.g.:"
echo "  cp models/full/final_model.pt models/full/training_config.json models/"
echo "Then run: python -m scripts.generate_charts && python -m scripts.export_web_results"
