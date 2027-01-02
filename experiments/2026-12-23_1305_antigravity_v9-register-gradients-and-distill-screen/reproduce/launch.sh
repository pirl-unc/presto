#!/usr/bin/env bash
set -euo pipefail
export MODAL_IMAGE_BUILDER_VERSION="2025.06"
export PRESTO_MODAL_GPU="H100!"
export PRESTO_GPU="H100!"
/Users/iskander/code/shared-virtual-env/bin/python \
  experiments/2026-12-23_1305_antigravity_v9-register-gradients-and-distill-screen/reproduce/source/run_modal_v9_register_screen.py "$@"
