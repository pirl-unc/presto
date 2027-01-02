#!/usr/bin/env bash
set -euo pipefail
# Reproducibility launcher for 2026-12-21_1815_antigravity_v9-unified-synthesis-bakeoff
# Runs one controlled V9 arm on a GCP Spot a2-highgpu-1g (A100-40GB) VM with mhcseqs==2.61.0.
ARM="${1:?Usage: launch.sh <V9_A_surface98_L18M|V9_B_core61_L18M|V9_C_surface98_L18M_direct_bilinear|V9_D_surface98_L18M_dense_scan>}"
python -u \
  experiments/2026-12-21_1815_antigravity_v9-unified-synthesis-bakeoff/code/run_gcp_v9_synthesis.py \
  --arm "${ARM}" \
  --poweroff-when-done
