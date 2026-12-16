#!/usr/bin/env bash
# End-to-end pipeline check on a tiny synthetic stand-in dataset (no download, CPU, ~2 min).
# The numbers it prints are meaningless; it only proves every script runs.
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/make_dummy_data.py smoke/cifake
python src/prepare_data.py --root smoke/cifake --out smoke/cache/cifake.npz
for m in simplecnn resnet18; do
  python src/train.py --model $m --epochs 2 --batch-size 64 --no-pretrained --num-workers 0 \
    --cache smoke/cache/cifake.npz --out smoke/runs/$m
  python src/evaluate.py --run smoke/runs/$m --cache smoke/cache/cifake.npz
done
python src/compare.py --runs smoke/runs/simplecnn smoke/runs/resnet18 --cache smoke/cache/cifake.npz --out smoke/results
echo "SMOKE TEST PASSED"
