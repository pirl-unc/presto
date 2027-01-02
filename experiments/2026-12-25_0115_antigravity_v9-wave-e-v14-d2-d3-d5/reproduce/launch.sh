#!/usr/bin/env bash
set -euo pipefail
export MODAL_IMAGE_BUILDER_VERSION="2025.06"
export PRESTO_MODAL_GPU="H100!"
export PRESTO_GPU="H100!"
/Users/iskander/code/shared-virtual-env/bin/python \
  experiments/2026-12-25_0115_antigravity_v9-wave-e-v14-d2-d3-d5/reproduce/source/run_modal_v9_wave_e.py "$@"
