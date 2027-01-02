#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec /Users/iskander/code/shared-virtual-env/bin/python \
  "${SCRIPT_DIR}/source/run_modal_v9_tier2_3k.py" "$@"
