#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/blink ]]; then
  bash scripts/setup.sh cpu
fi
exec .venv/bin/blink verify "$@"
