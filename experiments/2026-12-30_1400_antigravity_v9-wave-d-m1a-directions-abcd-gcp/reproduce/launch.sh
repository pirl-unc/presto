#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
/Users/iskander/code/shared-virtual-env/bin/python \
  experiments/2026-12-30_1400_antigravity_v9-wave-d-m1a-directions-abcd-gcp/reproduce/launch_gcp.py "$@"
