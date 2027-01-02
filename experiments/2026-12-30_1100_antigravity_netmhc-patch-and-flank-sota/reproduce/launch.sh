#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
/Users/iskander/code/shared-virtual-env/bin/python \
  experiments/2026-12-30_1100_antigravity_netmhc-patch-and-flank-sota/reproduce/launch_gcp.py "$@"
