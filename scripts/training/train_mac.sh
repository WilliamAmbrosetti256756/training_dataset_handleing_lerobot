#!/usr/bin/env bash
# Train SmolVLA on a Mac with Apple Silicon (MPS backend). Set up the environment first (README, "Setup").
#
#   bash scripts/training/train_mac.sh
#   DATASET=BUasY3Phospo/quality RUN_NAME=smolvla_quality_mac bash scripts/training/train_mac.sh
#
# Resume a Mac run with:
#   PYTORCH_ENABLE_MPS_FALLBACK=1 bash scripts/training/resume.sh <run_name> --policy.device=mps
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

# ---- settings (override from the command line: NAME=value bash train_mac.sh) --------------------------
DATASET="${DATASET:-BUasY3Phospo/all_real_merged}"
RUN_NAME="${RUN_NAME:-smolvla__all_real_merged_mac}"
POLICY_REPO="${POLICY_REPO:-BUasY3Phospo/$RUN_NAME}"
BASE_MODEL="${BASE_MODEL:-lerobot/smolvla_base}"
STEPS="${STEPS:-35000}"
BATCH_SIZE="${BATCH_SIZE:-8}"       # 24 GB unified memory; try 12-16 if memory stays well below the limit
NUM_WORKERS="${NUM_WORKERS:-4}"
SAVE_FREQ="${SAVE_FREQ:-5000}"
WANDB="${WANDB:-true}"
RENAME_MAP="${RENAME_MAP:-{\"observation.images.top\": \"observation.images.camera1\", \"observation.images.wrist\": \"observation.images.camera2\"}}"
# ------------------------------------------------------------------------------------------------------

OUTPUT_DIR="outputs/train/$RUN_NAME"
if [ -e "$OUTPUT_DIR" ]; then
  echo "error: $OUTPUT_DIR already exists. Resume it (see top of this file) or pick another RUN_NAME."
  exit 1
fi

source "$ROOT/.venv/bin/activate"
[ -f "$ROOT/.env" ] && source "$ROOT/.env"   # optional: WANDB_API_KEY=...
export HF_HOME="${HF_HOME:-$ROOT/.hf}"
export PYTORCH_ENABLE_MPS_FALLBACK=1         # run ops MPS doesn't support on the CPU instead of crashing

# caffeinate keeps the Mac awake while training (lid closed only works on power + external display).
caffeinate -i lerobot-train \
  --dataset.repo_id="$DATASET" \
  --policy.path="$BASE_MODEL" \
  --policy.device=mps \
  --policy.push_to_hub=true \
  --policy.repo_id="$POLICY_REPO" \
  --policy.private=true \
  --output_dir="$OUTPUT_DIR" \
  --job_name="$RUN_NAME" \
  --steps="$STEPS" \
  --batch_size="$BATCH_SIZE" \
  --num_workers="$NUM_WORKERS" \
  --save_freq="$SAVE_FREQ" \
  --wandb.enable="$WANDB" \
  --rename_map="$RENAME_MAP" \
  "$@"
