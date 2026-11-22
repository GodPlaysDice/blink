#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-cpu}"
case "$mode" in
  cpu) ;;
  gpu)
    if [[ "$(uname -s)/$(uname -m)" != Linux/x86_64 ]]; then
      echo 'The pinned GPU environment requires Linux x86_64 and an NVIDIA CUDA 12.6-compatible driver.' >&2
      exit 2
    fi ;;
  *) echo 'Usage: bash scripts/setup.sh [cpu|gpu]' >&2; exit 2 ;;
esac

interpreter="${PYTHON:-}"
if [[ -z "$interpreter" ]]; then
  for candidate in python3.11 python3.12 python3; do
    if command -v "$candidate" >/dev/null && "$candidate" -c 'import sys; sys.exit(sys.version_info[:2] not in ((3,11),(3,12)))'; then
      interpreter="$candidate"; break
    fi
  done
fi
if [[ -z "$interpreter" ]] || ! "$interpreter" -c 'import sys; sys.exit(sys.version_info[:2] not in ((3,11),(3,12)))'; then
  echo 'Set PYTHON to a CPython 3.11 or 3.12 executable for the pinned environment.' >&2
  exit 2
fi

"$interpreter" -m venv .venv
py=.venv/bin/python
"$py" -m pip install --only-binary=:all: -r "requirements/$mode.txt"
"$py" -m pip install --no-deps --no-build-isolation -e .
"$py" -m pip check
if [[ "$mode" == gpu ]]; then
  "$py" - <<'PY'
import torch
from torchvision.ops import nms

if not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable. Verify the NVIDIA driver and CUDA 12.6 compatibility.')
boxes = torch.tensor([[1., 1., 4., 4.]], device='cuda')
assert nms(boxes, torch.ones(1, device='cuda'), 0.5).tolist() == [0]
print('CUDA/TorchVision operator passed on', torch.cuda.get_device_name())
PY
fi
.venv/bin/blink doctor
"$py" -m pytest -q
