#!/usr/bin/env bash
# Reproduce every number and figure in the report.
#   bash scripts/run_all.sh            # full run (GPU recommended: ~30-45 min on a Colab T4)
#   QUICK=1 bash scripts/run_all.sh    # quick CPU check: 10k training images, 2 epochs per model
set -euo pipefail
cd "$(dirname "$0")/.."
EXTRA=()
if [ "${QUICK:-0}" = "1" ]; then EXTRA=(--train-subset 10000 --epochs 2); fi

[ -f data/cache/cifake.npz ] || python src/prepare_data.py

python src/train.py --model simplecnn --aug basic  --out runs/simplecnn        "${EXTRA[@]}"
python src/train.py --model resnet18  --aug basic  --out runs/resnet18         "${EXTRA[@]}"
python src/train.py --model simplecnn --aug robust --out runs/simplecnn_robust "${EXTRA[@]}"

for r in simplecnn resnet18 simplecnn_robust; do python src/evaluate.py --run runs/$r; done
python src/compare.py --runs runs/simplecnn runs/resnet18 runs/simplecnn_robust --out results
