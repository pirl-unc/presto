#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export MODAL_IMAGE_BUILDER_VERSION=2025.06
export PRESTO_MODAL_GPU=H100!
export PRESTO_GPU=H100!
/Users/iskander/code/shared-virtual-env/bin/python \
  experiments/2026-12-25_0820_antigravity_v9-wave-f-v14-hero-fulldata/reproduce/source/run_modal_v9_wave_f.py "$@"
