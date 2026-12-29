#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)"
cd "${REPO_ROOT}"
PYTHON="${PYTHON:-/Users/iskander/code/shared-virtual-env/bin/python}"
"${PYTHON}" experiments/2026-12-29_1745_antigravity_pos-enc-core-rel-250step/reproduce/launch_gcp.py --arms P0,P1,P2,P3,P4 --launch
