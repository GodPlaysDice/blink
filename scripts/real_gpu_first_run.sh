#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/blink ]]; then
  echo 'Set up first: bash scripts/setup.sh gpu' >&2; exit 2
fi
.venv/bin/blink doctor
if [[ "${1:-}" == '--download' ]]; then
  .venv/bin/blink download --split val
fi
.venv/bin/blink inspect --data data/visdrone/val --limit-sequences 1 --preview-count 3
.venv/bin/blink run --data data/visdrone/val --out runs/first_gpu \
  --device cuda --arch mobile320 --policy full --limit-sequences 1 \
  --limit-frames 30 --warmup 3
printf '\nResults: runs/first_gpu/full/metrics.json\n'
