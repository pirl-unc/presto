#!/usr/bin/env bash
set -euo pipefail
export MODAL_IMAGE_BUILDER_VERSION="2025.06"
export PRESTO_MODAL_GPU="H100!"
export PRESTO_GPU="H100!"
/Users/iskander/code/shared-virtual-env/bin/runplz modal \
  scripts/runplz_presto_v6.py \
  --detach \
  --outputs-dir modal_runs/2026-12-15_v85_geom_attn_wave10_M_h100 \
  --run-name V85_geom_attn_wave10_M \
  --size-preset M_5.3M \
  --arch-variant v8_poly_grid_geom_attn__add_proj \
  --pool-cap-mode uniform_450k \
  --steps 4000 \
  --batch-size 256 \
  --lr 3.5e-4 \
  --warmup-steps 250 \
  --eval-every-steps 1000 \
  --seed 42 \
  --use-wave10-shards \
  --unified-famo \
  --apc-stratify-by-target \
  --allele-swap-weight 0.12 \
  --use-class2-short-curriculum \
  --use-crystal-registers \
  --core-align-weight 0.12
