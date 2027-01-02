#!/usr/bin/env bash
set -euo pipefail
# Reproducible GCP Spot A100 launch contract for F4_diverse_batch, F5_muon_opt, F6_diverse_muon
# (paired with shared anchor F0_anchor_surface100 from 2026-12-22_1115_antigravity_v9-forensics-fast-screen).
ARM="${1:?Usage: launch.sh <F4_diverse_batch|F5_muon_opt|F6_diverse_muon>}"
python3 -u experiments/2026-12-22_1315_antigravity_v9-diversity-optimizer-2x2/code/run_gcp_v9_div_opt_2x2.py \
  --arm "${ARM}" \
  --poweroff-when-done
