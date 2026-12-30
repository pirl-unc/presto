#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
/Users/iskander/code/shared-virtual-env/bin/python \
  experiments/2026-12-30_1800_antigravity_v9-wave-f-v19-frontrunners-gcp/reproduce/launch_gcp.py \
  "$@"
