#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

MODELS=(unet unetpp nnunet)

for model in "${MODELS[@]}"; do
  echo "============================================================"
  echo "Starting training for model: ${model}"
  echo "============================================================"
  python scripts/train/segment_baselines.py --model "${model}" "$@"
  echo "Completed training for model: ${model}"
  echo

done

echo "All trainings completed successfully."
