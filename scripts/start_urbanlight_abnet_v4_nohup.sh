#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATASET_ROOT="${1:-datasets_cd/AIHub_urban_building_change_processed_baseline5k_v1}"
INIT_CHECKPOINT="${2:-}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RUN_NAME="urbanlight_abnet_v4_5k_${TIMESTAMP}"
RUN_DIR="${REPO_ROOT}/results/runs/urbanlight_abnet_runs"
LOG_PATH="${REPO_ROOT}/results/logs/${RUN_NAME}.nohup.log"

mkdir -p "${RUN_DIR}" "${REPO_ROOT}/results/logs"

cd "${REPO_ROOT}"
CMD=(
  "${PYTHON_BIN}" scripts/train_siamese_baseline.py
  --model urbanlight_abnet_v4 \
  --dataset-root "${DATASET_ROOT}" \
  --output-dir results/runs/urbanlight_abnet_runs \
  --run-name "${RUN_NAME}" \
  --epochs 40 \
  --batch-size 8 \
  --eval-batch-size 1 \
  --crop-size 512 \
  --base-channels 32 \
  --lr 5e-5 \
  --weight-decay 1e-5 \
  --threshold 0.5 \
  --boundary-loss-weight 0.05 \
  --dice-loss-weight 0.5 \
  --eval-mode full \
  --num-workers 4 \
  --amp \
  --hardcase-sampler \
  --small-change-threshold 0.05 \
  --small-change-weight 2.5 \
  --medium-change-threshold 0.10 \
  --medium-change-weight 1.5 \
)

if [[ -n "${INIT_CHECKPOINT}" ]]; then
  CMD+=(--init-checkpoint "${INIT_CHECKPOINT}")
fi

setsid "${CMD[@]}" > "${LOG_PATH}" 2>&1 < /dev/null &

PID=$!
echo "Started ${RUN_NAME}"
echo "PID=${PID}"
echo "LOG=${LOG_PATH}"
echo "RUN_DIR=${RUN_DIR}/${RUN_NAME}"
