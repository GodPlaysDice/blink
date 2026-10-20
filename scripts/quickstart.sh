#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/blink ]]; then
  bash scripts/setup.sh cpu
fi
.venv/bin/blink synthetic --out runs/synthetic --frames 24 --size 200
printf '\nCorrectness output: runs/synthetic/summary.json\n'
printf 'NEXT ON NVIDIA GPU: bash scripts/setup.sh gpu\n'
