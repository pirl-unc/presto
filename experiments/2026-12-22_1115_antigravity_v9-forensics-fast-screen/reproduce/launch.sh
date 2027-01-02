#!/usr/bin/env bash
set -euo pipefail
# Reproducibility launcher for 2026-12-22_1115_antigravity_v9-forensics-fast-screen
# Runs one strict 1-factor Tier-1 Fast Screen arm on a GCP Spot a2-highgpu-1g (A100-40GB) VM
# with mhcseqs==2.63.0 and idempotent --auto-resume.
ARM="${1:?Usage: launch.sh <F0_anchor_surface100|F1_core72|F2_topopres|F3_cleanfluor>}"
python -u \
  experiments/2026-12-22_1115_antigravity_v9-forensics-fast-screen/code/run_gcp_v9_fast_screen.py \
  --arm "${ARM}" \
  --poweroff-when-done
