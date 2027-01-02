#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export MODAL_IMAGE_BUILDER_VERSION=2025.06
export PRESTO_MODAL_GPU=H100!
export PRESTO_GPU=H100!
/Users/iskander/code/shared-virtual-env/bin/python \
  scripts/launch_wave_g_binding_screen.py \
  --exp-dir experiments/2026-12-25_1415_antigravity_v9-wave-g-binding-interfaces \
  --execute "$@"
