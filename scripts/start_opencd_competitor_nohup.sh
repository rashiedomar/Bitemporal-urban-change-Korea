#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 {stanet|bit|changeformer}"
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OPENCD_ROOT="${OPENCD_ROOT:-$REPO_ROOT/external/open-cd}"
MODEL_KEY="$1"
OPENCD_ENV="${OPENCD_CONDA_ENV:-opencd310}"
EXPORT_SUMMARY="$REPO_ROOT/datasets_cd/AIHub_urban_building_change_processed_baseline5k_opencd_v1/export_summary.json"

if [[ ! -f "$EXPORT_SUMMARY" ]]; then
  echo "Dataset export not ready: $EXPORT_SUMMARY"
  exit 1
fi

if [[ ! -d "$OPENCD_ROOT" ]]; then
  echo "Open-CD checkout not found: $OPENCD_ROOT"
  echo "Run scripts/setup_opencd_env.sh first or set OPENCD_ROOT."
  exit 1
fi

case "$MODEL_KEY" in
  stanet)
    CONFIG="$REPO_ROOT/configs/opencd/stanet/stanet_pam_256x256_40k_aihub5k.py"
    RUN_NAME="stanet_pam_256x256_40k_aihub5k_$(date +%Y%m%d_%H%M%S)"
    ;;
  bit)
    CONFIG="$REPO_ROOT/configs/opencd/bit/bit_r18_512x512_40k_aihub5k.py"
    RUN_NAME="bit_r18_512x512_40k_aihub5k_$(date +%Y%m%d_%H%M%S)"
    ;;
  changeformer)
    CONFIG="$REPO_ROOT/configs/opencd/changeformer/changeformer_mit-b0_512x512_40k_aihub5k.py"
    RUN_NAME="changeformer_mit-b0_512x512_40k_aihub5k_$(date +%Y%m%d_%H%M%S)"
    ;;
  *)
    echo "Unknown model key: $MODEL_KEY"
    exit 1
    ;;
esac

WORK_DIR="$REPO_ROOT/results/runs/opencd/$RUN_NAME"
LOG_PATH="$REPO_ROOT/results/logs/${RUN_NAME}.nohup.log"

mkdir -p "$WORK_DIR" "$REPO_ROOT/results/logs"

cd "$REPO_ROOT"
nohup conda run -n "$OPENCD_ENV" python "$OPENCD_ROOT/tools/train.py" "$CONFIG" --work-dir "$WORK_DIR" > "$LOG_PATH" 2>&1 &
PID=$!

echo "run_name=$RUN_NAME"
echo "pid=$PID"
echo "work_dir=$WORK_DIR"
echo "log_path=$LOG_PATH"
echo "conda_env=$OPENCD_ENV"
echo "opencd_root=$OPENCD_ROOT"
