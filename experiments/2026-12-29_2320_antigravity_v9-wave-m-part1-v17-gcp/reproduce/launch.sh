#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
/Users/iskander/code/shared-virtual-env/bin/python \
  experiments/2026-12-29_2320_antigravity_v9-wave-m-part1-v17-gcp/reproduce/launch_gcp.py "$@"
