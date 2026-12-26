#!/usr/bin/env bash
set -euo pipefail
# Reproducible launcher for 2026-12-20_1905_antigravity_v9-anchor-bulge-physim-and-a1plus
# Run on a GCP a2-highgpu-1g (NVIDIA A100-SXM4-40GB) VM after bootstrapping Python 3.12 + Presto + mhcseqs catalog:
#   ./launch.sh A5_v9_anchor_bulge_softpocket_physIM
#   ./launch.sh A6_v9_anchor_bulge_L18M_physIM
#   ./launch.sh A7_v9_unified_prior_96grid
#   ./launch.sh B1_a1plus_trackreg_cls2_khard
#   ./launch.sh B2_a1plus_trackreg_cls2_khard_alleleswap
#   ./launch.sh B3_a1plus_union58_allelediff
ARM="${1:?Usage: ./launch.sh <ARM_NAME>}"
exec .venv/bin/python -u \
  experiments/2026-12-20_1905_antigravity_v9-anchor-bulge-physim-and-a1plus/code/run_gcp_followup.py \
  --arm "${ARM}" \
  --poweroff-when-done
