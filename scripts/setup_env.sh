#!/usr/bin/env bash
# --------------------------------------------------------
# PrimateID — CC BY-NC 4.0 (see LICENSE).
# Derived from ExPLoRA (Apache-2.0) / DINOv2 (CC-BY-NC 4.0); see ATTRIBUTION.md.
# --------------------------------------------------------
# One-click environment setup for PrimateID:
#   create venv → install torch (GPU auto-detect) → pip install -e . → run tests
#
# The test suite (V1 unit + V2 smoke pipeline) doubles as the "it runs" check:
# a green run means the full pipeline (data prep → LoRA training → KNN eval)
# works in the freshly built environment.
#
# Usage:
#   bash scripts/setup_env.sh                 # auto-detect GPU vs CPU torch
#   bash scripts/setup_env.sh --cpu           # force CPU-only torch build
#   bash scripts/setup_env.sh --cuda          # force CUDA 12.x torch build
#   bash scripts/setup_env.sh --venv PATH     # venv location (default: repo/.venv)
#   bash scripts/setup_env.sh --python PY     # base interpreter for the venv
#   bash scripts/setup_env.sh --no-test       # skip the test suite
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$REPO/.venv"
PYTHON=""
MODE="auto"
RUN_TEST=1

while [ $# -gt 0 ]; do
  case "$1" in
    --cpu)     MODE="cpu"; shift ;;
    --cuda)    MODE="cuda"; shift ;;
    --venv)    VENV="$2"; shift 2 ;;
    --python)  PYTHON="$2"; shift 2 ;;
    --no-test) RUN_TEST=0; shift ;;
    -h|--help)
      sed -n '8,21p' "${BASH_SOURCE[0]}" | sed 's/^#\s\{0,1\}//'
      exit 0 ;;
    *) echo "Unknown option: $1 (see --help)" >&2; exit 1 ;;
  esac
done

# ── torch build selection ────────────────────────────────────────────────────
if [ "$MODE" = "auto" ]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    MODE="cuda"
  else
    MODE="cpu"
  fi
fi
if [ "$MODE" = "cuda" ]; then
  TORCH_INDEX="https://download.pytorch.org/whl/cu128"
  echo "[setup] CUDA detected → installing CUDA 12.x torch (cu128 index)"
else
  TORCH_INDEX="https://download.pytorch.org/whl/cpu"
  echo "[setup] CPU mode → installing CPU-only torch"
fi

# ── virtualenv ───────────────────────────────────────────────────────────────
BASE_PY="${PYTHON:-python3}"
if [ ! -x "$VENV/bin/python" ]; then
  echo "[setup] creating venv at $VENV (base interpreter: $BASE_PY)"
  "$BASE_PY" -m venv "$VENV"
else
  echo "[setup] reusing existing venv at $VENV"
fi
"$VENV/bin/pip" install -q --upgrade pip

echo "[setup] installing torch (large download on first run; be patient) ..."
"$VENV/bin/pip" install -q torch torchvision --index-url "$TORCH_INDEX"
echo "[setup] torch: $("$VENV/bin/python" -c 'import torch; print(torch.__version__)')"

echo "[setup] installing PrimateID (editable) and remaining deps ..."
"$VENV/bin/pip" install -q -e "$REPO"
"$VENV/bin/pip" install -q pytest

if [ "$RUN_TEST" = "1" ]; then
  echo "[setup] running test suite (V1 unit + V2 smoke pipeline) ..."
  cd "$REPO"
  env -u PYTHONPATH "$VENV/bin/python" -m pytest tests/ -x -q
fi

echo "[setup] done. Activate with:  source $VENV/bin/activate"
echo "[setup] quickstart: python scripts/make_sample_data.py (see README.md)"