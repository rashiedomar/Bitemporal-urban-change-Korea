#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATASET_ROOT="${1:-datasets_cd/AIHub_urban_building_change_processed_baseline5k_v1}"
cd "$REPO_ROOT"

mkdir -p results/runs/siamese_baseline_runs results/logs

timestamp="$(date +%Y%m%d_%H%M%S)"
run_name="siamese_baseline_5k_fullval_${timestamp}"
output_dir="results/runs/siamese_baseline_runs"
log_path="results/logs/${run_name}.nohup.log"

setsid nohup "$PYTHON_BIN" -u scripts/train_siamese_baseline.py \
  --dataset-root "$DATASET_ROOT" \
  --output-dir "$output_dir" \
  --run-name "$run_name" \
  --epochs 100 \
  --batch-size 8 \
  --eval-batch-size 1 \
  --crop-size 512 \
  --base-channels 64 \
  --eval-mode full \
  --amp \
  < /dev/null > "$log_path" 2>&1 &

pid="$!"

echo "pid=${pid}"
echo "run_name=${run_name}"
echo "log_path=${REPO_ROOT}/${log_path}"
echo "output_dir=${REPO_ROOT}/${output_dir}/${run_name}"
