#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

MODELS=(unet unetpp nnunet)
DEEPLAB_LOSSES=(ce_dice focal tversky)

for model in "${MODELS[@]}"; do
  echo "============================================================"
  echo "Starting training for model: ${model}"
  echo "============================================================"
  python scripts/train/segment_baselines.py --model "${model}" "$@"
  echo "Completed training for model: ${model}"
  echo

done

for loss in "${DEEPLAB_LOSSES[@]}"; do
  echo "============================================================"
  echo "Starting training for model: deeplab (loss: ${loss})"
  echo "============================================================"
  python scripts/train/segment_baselines.py --model deeplab --loss "${loss}" "$@"
  echo "Completed training for model: deeplab (loss: ${loss})"
  echo
done

echo "All trainings completed successfully."
