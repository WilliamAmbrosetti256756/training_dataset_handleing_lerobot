#!/usr/bin/env bash
# Recreate this project's Python environment on a new machine from the lock files.
#
#   bash setup.sh             # create .venv (if missing) and install the pinned packages
#   bash setup.sh --recreate  # delete .venv and build it again from scratch
#
# Linux (NVIDIA GPU) uses requirements.lock, macOS (Apple Silicon) uses requirements-mac.lock.
# Needs Python 3.11 (python3.11 on PATH, or `uv`, which can download it).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

case "$(uname -s)" in
  Linux)  LOCK=requirements.lock ;;
  Darwin) LOCK=requirements-mac.lock ;;
  *) echo "error: unsupported OS $(uname -s) (use Linux or macOS)"; exit 1 ;;
esac

if [ "${1:-}" = "--recreate" ] && [ -d .venv ]; then
  echo "Removing existing .venv"; rm -rf .venv
fi

# 1. Virtual environment with Python 3.11 ---------------------------------------------------------
if [ ! -x .venv/bin/python ]; then
  if command -v python3.11 >/dev/null 2>&1; then
    echo "Creating .venv with $(command -v python3.11)"
    python3.11 -m venv .venv
  elif command -v uv >/dev/null 2>&1; then
    echo "Creating .venv with uv (Python 3.11)"
    uv venv --python 3.11 --seed .venv
  else
    echo "error: Python 3.11 not found. Install it first:"
    echo "  Linux : sudo apt install python3.11 python3.11-venv   (or: curl -LsSf https://astral.sh/uv/install.sh | sh)"
    echo "  macOS : brew install python@3.11                      (or: brew install uv)"
    exit 1
  fi
fi
PYV=$(.venv/bin/python -c 'import sys;print("%d.%d"%sys.version_info[:2])')
[ "$PYV" = "3.11" ] || echo "warning: .venv uses Python $PYV; the lock files were made with 3.11 (use --recreate)"

# 2. Pinned packages --------------------------------------------------------------------------------
echo "Installing packages from $LOCK"
if command -v uv >/dev/null 2>&1; then
  uv pip install --python .venv/bin/python -r "$LOCK"
else
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r "$LOCK"
fi

# 3. Project settings, loaded on `source .venv/bin/activate` -------------------------------------
MARK="# >>> lerobot project settings >>>"
if ! grep -qF "$MARK" .venv/bin/activate; then
  cat >> .venv/bin/activate <<EOF

$MARK
export HF_HOME="$ROOT/.hf"                         # HF token + dataset cache live in the project
if [ -d "$ROOT/ffmpeg/lib" ]; then export LD_LIBRARY_PATH="$ROOT/ffmpeg/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"; fi
if [ -f "$ROOT/.env" ]; then source "$ROOT/.env"; fi   # WANDB_API_KEY=...
# <<< lerobot project settings <<<
EOF
fi
mkdir -p .hf outputs/train

# 4. Checks -----------------------------------------------------------------------------------------
echo; echo "Checking the installation"
.venv/bin/python - <<'EOF'
import torch, lerobot
from importlib.metadata import version
print(f"  lerobot {version('lerobot')}, torch {torch.__version__}")
if torch.cuda.is_available():
    print(f"  CUDA OK: {torch.cuda.device_count()} GPU(s), {torch.cuda.get_device_name(0)}")
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    print("  Apple MPS OK")
else:
    print("  WARNING: no GPU visible to PyTorch (fine on the workspace itself: training runs on `gpu run`)")
EOF
if command -v ffmpeg >/dev/null 2>&1 || [ -d "$ROOT/ffmpeg/lib" ]; then
  echo "  FFmpeg OK"
else
  echo "  WARNING: FFmpeg not found (needed to decode dataset videos)."
  echo "    Linux: sudo apt install ffmpeg      macOS: brew install ffmpeg"
fi

cat <<EOF

Done. Next steps:
  source .venv/bin/activate
  hf auth login                                     # token with WRITE access (stored in .hf/)
  echo 'export WANDB_API_KEY=<key>' > .env && chmod 600 .env   # optional, https://wandb.ai/authorize
  python scripts/dataset/dataset_info.py            # list cached datasets
EOF
