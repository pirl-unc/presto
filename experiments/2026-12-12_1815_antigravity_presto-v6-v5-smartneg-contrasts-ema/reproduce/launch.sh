#!/usr/bin/env bash
set -euo pipefail

# Primary 15.1M scaled zero-sidecar PrestoV6 v5 run on Colab A100 (100% real Hitlist, zero HumanThymicIndex)
PRESTO_GPU=A100 /Users/iskander/code/shared-virtual-env/bin/runplz colab \
  scripts/runplz_presto_v6.py \
  --outputs-dir modal_runs/2026-12-12_presto-v6_colab_A100_v5_smartneg_L15M \
  --run-name V6_v5_smartneg_L15M \
  --size-preset L_15M \
  --steps 10000 \
  --batch-size 256 \
  --lr 3.5e-4 \
  --warmup-steps 400 \
  --eval-every-steps 1000 \
  --seed 42

# Matched 5.4M comparator on Colab L4 (exact same objective via #204 microbatch parity)
# PRESTO_GPU=L4 /Users/iskander/code/shared-virtual-env/bin/runplz colab \
#   scripts/runplz_presto_v6.py \
#   --outputs-dir modal_runs/2026-12-12_presto-v6_colab_L4_v5_smartneg_M5M \
#   --run-name V6_v5_smartneg_M5M \
#   --size-preset M_5.3M \
#   --steps 8000 \
#   --batch-size 256 \
#   --lr 4e-4 \
#   --warmup-steps 300 \
#   --eval-every-steps 1000 \
#   --seed 42
