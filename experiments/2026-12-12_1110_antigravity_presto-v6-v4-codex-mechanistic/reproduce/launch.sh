#!/usr/bin/env bash
set -euo pipefail

PRESTO_GPU=L4 /Users/iskander/code/shared-virtual-env/bin/runplz colab \
  scripts/runplz_presto_v6.py \
  --outputs-dir modal_runs/2026-12-12_presto-v6_colab_L4_v4b_smooth_thymic_M \
  --run-name V6_v4b_codex_smooth_thymic \
  --size-preset M_5.3M \
  --steps 6000 \
  --batch-size 256 \
  --lr 4e-4 \
  --warmup-steps 300 \
  --eval-every-steps 1000 \
  --seed 42 \
  --use-thymic-tolerance
