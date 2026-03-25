#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

MODELS=(unet unetpp nnunet)
DEEPLAB_LOSSES=(
  ce_dice
  focal
  focal_dice
  tversky_a03_b07
  tversky_a05_b05
  tversky_a07_b03
  ce_tversky_a03_b07
  ce_tversky_a07_b03
)

for model in "${MODELS[@]}"; do
  echo "============================================================"
  echo "Starting training for model: ${model}"
  echo "============================================================"
  uv run scripts/train/segment_baselines.py --model "${model}" "$@"
  echo "Completed training for model: ${model}"
  echo

done

for loss in "${DEEPLAB_LOSSES[@]}"; do
  echo "============================================================"
  echo "Starting training for model: deeplab (loss: ${loss})"
  echo "============================================================"
  uv run scripts/train/segment_baselines.py --model deeplab --loss "${loss}" "$@"
  echo "Completed training for model: deeplab (loss: ${loss})"
  echo
done

echo "All trainings completed successfully."
