#!/usr/bin/env bash
# Train a SmolVLA policy with lerobot-train (NVIDIA GPU).
#
#   bash scripts/training/train.sh                                   # uses the settings below
#   DATASET=BUasY3Phospo/quality RUN_NAME=smolvla__quality bash scripts/training/train.sh
#   bash scripts/training/train.sh --policy.use_amp=true             # extra flags go to lerobot-train
#   DRY_RUN=1 bash scripts/training/train.sh                         # only print the command
#
# On the workspace (which has the `gpu` command) training runs on a GPU kernel of size $KERNEL.
# On any other machine with an NVIDIA GPU it runs directly.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

# ---- settings (override any of them from the command line: NAME=value bash train.sh) ----------------
DATASET="${DATASET:-BUasY3Phospo/all_real_merged}"     # Hub id of the training dataset
RUN_NAME="${RUN_NAME:-smolvla__all_real_merged}"       # local folder outputs/train/$RUN_NAME + W&B name
POLICY_REPO="${POLICY_REPO:-BUasY3Phospo/$RUN_NAME}"   # Hub repo the final model is pushed to
BASE_MODEL="${BASE_MODEL:-lerobot/smolvla_base}"       # pretrained model to fine-tune
STEPS="${STEPS:-35000}"
BATCH_SIZE="${BATCH_SIZE:-32}"                         # lower (16, 8) on "CUDA out of memory"
NUM_WORKERS="${NUM_WORKERS:-8}"
SAVE_FREQ="${SAVE_FREQ:-5000}"                         # checkpoint every N steps
KERNEL="${KERNEL:-20g}"                                # GPU kernel size: 4g, 8g, 12g, 20g, full
WANDB="${WANDB:-true}"                                 # W&B logging (needs WANDB_API_KEY in .env)
VENV="${VENV:-.venv}"                                  # Python env to run in (.venv-pi for pi0 / pi05)
# Dataset camera names -> names SmolVLA expects. Check yours with: python scripts/dataset/dataset_info.py <dataset>
SMOLVLA_RENAME_MAP='{"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}'
RENAME_MAP="${RENAME_MAP:-$SMOLVLA_RENAME_MAP}"        # (separate variable: a literal { } inside ${..:-..} breaks overrides)
# ------------------------------------------------------------------------------------------------------

OUTPUT_DIR="outputs/train/$RUN_NAME"
if [ -e "$OUTPUT_DIR" ]; then
  echo "error: $OUTPUT_DIR already exists."
  echo "  continue it : bash scripts/training/resume.sh $RUN_NAME"
  echo "  start over  : pick another RUN_NAME, or delete $OUTPUT_DIR"
  exit 1
fi

[ -f "$ROOT/.env" ] && source "$ROOT/.env"   # WANDB_API_KEY=...
ENV=(HF_HOME="${HF_HOME:-$ROOT/.hf}" WANDB_API_KEY="${WANDB_API_KEY:-}")
if [ -d "$ROOT/ffmpeg/lib" ]; then   # FFmpeg for video decoding (GPU-kernel setup)
  if command -v gpu >/dev/null 2>&1; then ENV+=(LD_LIBRARY_PATH="$ROOT/ffmpeg/lib")
  else ENV+=(LD_LIBRARY_PATH="$ROOT/ffmpeg/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"); fi
fi

CMD=("$ROOT/$VENV/bin/lerobot-train"
  --dataset.repo_id="$DATASET"
  --policy.path="$BASE_MODEL"
  --policy.device=cuda
  --policy.push_to_hub=true
  --policy.repo_id="$POLICY_REPO"
  --policy.private=true
  --output_dir="$OUTPUT_DIR"
  --job_name="$RUN_NAME"
  --steps="$STEPS"
  --batch_size="$BATCH_SIZE"
  --num_workers="$NUM_WORKERS"
  --save_freq="$SAVE_FREQ"
  --wandb.enable="$WANDB"
  --rename_map="$RENAME_MAP"
  "$@")

echo "Training $BASE_MODEL on $DATASET -> $OUTPUT_DIR (push: $POLICY_REPO)"
if [ -n "${DRY_RUN:-}" ]; then
  printf '%q ' env "${ENV[@]/WANDB_API_KEY=*/WANDB_API_KEY=***}" "${CMD[@]}"; echo; exit 0
fi
if command -v gpu >/dev/null 2>&1; then
  exec gpu run -k "$KERNEL" env "${ENV[@]}" "${CMD[@]}"
else
  exec env "${ENV[@]}" "${CMD[@]}"
fi
