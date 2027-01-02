#!/usr/bin/env bash
set -euo pipefail
# Reproducible GCP Spot A100 launch contract for D1_exo_div_p070, D2_exo_div_p050, D3_exo_p070_cleanfluor.
ARM="${1:?Usage: launch.sh <D1_exo_div_p070|D2_exo_div_p050|D3_exo_p070_cleanfluor>}"
python3 -u experiments/2026-12-22_2325_antigravity_v9-exogenous-diversity-screen/code/run_gcp_v9_exo_div.py \
  --arm "${ARM}" \
  --poweroff-when-done
