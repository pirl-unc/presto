#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/Users/iskander/code/shared-virtual-env/bin/python}"
exec "${PYTHON}" "${SCRIPT_DIR}/launch_gcp.py" "$@"
