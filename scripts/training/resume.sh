#!/usr/bin/env bash
# Resume a training run from a checkpoint. All settings come from the checkpoint's train_config.json.
#
#   bash scripts/training/resume.sh smolvla__all_real                  # latest checkpoint
#   bash scripts/training/resume.sh smolvla__all_real 010000           # a specific checkpoint
#   bash scripts/training/resume.sh smolvla__all_real --steps=50000    # train longer than planned
#   bash scripts/training/resume.sh smolvla__all_real --batch_size=16  # override any saved setting
#
# Works on the GPU kernel (`gpu` command) and on any machine with an NVIDIA GPU.
# On a Mac add:  --policy.device=mps   (and run it with: PYTORCH_ENABLE_MPS_FALLBACK=1)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
KERNEL="${KERNEL:-20g}"

if [ $# -lt 1 ] || [[ "$1" == -* ]]; then
  echo "usage: bash scripts/training/resume.sh <run_name> [checkpoint] [--overrides ...]"
  echo "runs:"; ls outputs/train 2>/dev/null | sed 's/^/  /'
  exit 1
fi
RUN="${1#outputs/train/}"; RUN="${RUN%/}"; shift
CKPT=last
if [ $# -gt 0 ] && [[ "$1" != -* ]]; then CKPT="$1"; shift; fi

RUN_DIR="outputs/train/$RUN"
CONFIG="$RUN_DIR/checkpoints/$CKPT/pretrained_model/train_config.json"
if [ ! -f "$CONFIG" ]; then
  echo "error: $CONFIG not found."
  echo "checkpoints in $RUN_DIR:"; ls "$RUN_DIR/checkpoints" 2>/dev/null | sed 's/^/  /' || echo "  (none)"
  exit 1
fi
STEP=$(python3 -c "import json;print(json.load(open('$RUN_DIR/checkpoints/$CKPT/training_state/training_step.json'))['step'])")
TOTAL=$(python3 -c "import json;print(json.load(open('$CONFIG'))['steps'])")
echo "Resuming $RUN from checkpoint $CKPT (step $STEP of $TOTAL) $*"

[ -f "$ROOT/.env" ] && source "$ROOT/.env"
ENV=(HF_HOME="${HF_HOME:-$ROOT/.hf}" WANDB_API_KEY="${WANDB_API_KEY:-}")
if [ -d "$ROOT/ffmpeg/lib" ]; then   # FFmpeg for video decoding (GPU-kernel setup)
  if command -v gpu >/dev/null 2>&1; then ENV+=(LD_LIBRARY_PATH="$ROOT/ffmpeg/lib")
  else ENV+=(LD_LIBRARY_PATH="$ROOT/ffmpeg/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"); fi
fi
VENV="${VENV:-.venv}"   # Python env to run in (.venv-pi for pi0 / pi05)
CMD=("$ROOT/$VENV/bin/lerobot-train" --config_path="$CONFIG" --resume=true "$@")

if [ -n "${DRY_RUN:-}" ]; then
  printf '%q ' env "${ENV[@]/WANDB_API_KEY=*/WANDB_API_KEY=***}" "${CMD[@]}"; echo; exit 0
fi
if command -v gpu >/dev/null 2>&1; then
  exec gpu run -k "$KERNEL" env "${ENV[@]}" "${CMD[@]}"
else
  exec env "${ENV[@]}" "${CMD[@]}"
fi
