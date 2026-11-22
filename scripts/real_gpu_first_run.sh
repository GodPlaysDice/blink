#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/blink ]]; then
  echo 'Install the GPU environment with bash scripts/setup.sh gpu' >&2
  exit 2
fi
if [[ "${1:-}" == '--download' ]]; then
  .venv/bin/blink download --split val
  shift
fi
exec .venv/bin/blink qualify "$@"
