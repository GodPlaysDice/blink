#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${1:-cpu}"
if [[ "$MODE" != 'cpu' && "$MODE" != 'gpu' ]]; then
  echo "Usage: bash scripts/setup.sh [cpu|gpu]" >&2; exit 2
fi
PYTHON="${PYTHON:-python3}"
"$PYTHON" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
if [[ "$MODE" == 'cpu' ]]; then
  # Tiny QA environment: TorchVision not needed for synthetic pipeline tests.
  .venv/bin/python -m pip install -e '.[test]'
else
  # PyPI torch supports modern NVIDIA CUDA wheels on compatible Linux hosts.
  # For driver/CUDA mismatch, follow https://pytorch.org/get-started/locally/.
  .venv/bin/python -m pip install -e '.[research,test]'
fi
.venv/bin/blink doctor
if [[ "$MODE" == 'gpu' ]]; then
  .venv/bin/python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit('CUDA not available. Install supported NVIDIA drivers and '
                     'matching PyTorch binaries using https://pytorch.org/get-started/locally/')
print('CUDA validation passed:', torch.cuda.get_device_name())
PY
fi
.venv/bin/python -m pytest -q
printf '\nReady. Try: .venv/bin/blink synthetic --out runs/synthetic\n'
