#!/usr/bin/env bash
set -euo pipefail

# 1. Local Apple Silicon MPS / CPU collation & fast-MS throughput + parity benchmark
PYTHONPATH=/Users/iskander/code \
  /Users/iskander/code/shared-virtual-env/bin/python \
  scripts/bench_collation_and_fast_ms_local.py

# 2. Live Modal H100! standalone Hitlist v15 Option B + Option C step profiler
#    (requires active Modal spend budget on workspace ac-jIp1WeMGmxkiXzdiWB5ltd)
# MODAL_IMAGE_BUILDER_VERSION=2025.06 PRESTO_MODAL_GPU=H100! \
#   modal run scripts/modal_profile_v15_step.py --include-collated
