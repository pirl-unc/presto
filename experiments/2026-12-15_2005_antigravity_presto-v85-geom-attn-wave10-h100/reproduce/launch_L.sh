#!/usr/bin/env bash
set -euo pipefail
export PRESTO_MOUNT_VOLUME=1
export MODAL_IMAGE_BUILDER_VERSION="2025.06"
export PRESTO_MODAL_GPU="H100!"
export PRESTO_GPU="H100!"
/Users/iskander/code/shared-virtual-env/bin/runplz modal \
  scripts/runplz_presto_v6.py \
  --detach \
  --outputs-dir modal_runs/2026-12-15_v85_geom_attn_wave10_L_6k_h100 \
  --run-name V85_geom_attn_wave10_L \
  --size-preset L_15M \
  --arch-variant v8_poly_grid_geom_attn__add_proj \
  --pool-cap-mode full_corpus \
  --steps 6000 \
  --batch-size 256 \
  --lr 2.5e-4 \
  --warmup-steps 300 \
  --eval-every-steps 1000 \
  --seed 42 \
  --use-wave10-shards \
  --unified-famo \
  --parent-length-fraction 0.85 \
  --hard-pool-size 40 \
  --k-hard-final 4 \
  --apc-batch-size 64 \
  --apc-stratify-by-target \
  --allele-swap-weight 0.12 \
  --use-class2-short-curriculum \
  --use-crystal-registers \
  --core-align-weight 0.12
