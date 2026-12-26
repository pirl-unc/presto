#!/usr/bin/env bash
set -euo pipefail
# Reproducibility launcher for 2026-12-21_1110_antigravity_mhcseqs258-groove-repr-bakeoff
# Runs one arm on a GCP Spot a2-highgpu-1g (A100-40GB) VM with mhcseqs >= 2.58.0.
ARM="${1:?Usage: launch.sh <A8_v9_mhcseqs_groove97|A9_v9_mhcseqs_full193|A10_v9_mhcseqs_pocket46|B4_a1plus_groove91_alleleswap>}"
python -u \
  experiments/2026-12-21_1110_antigravity_mhcseqs258-groove-repr-bakeoff/code/run_gcp_mhcseqs258.py \
  --arm "${ARM}" \
  --poweroff-when-done
