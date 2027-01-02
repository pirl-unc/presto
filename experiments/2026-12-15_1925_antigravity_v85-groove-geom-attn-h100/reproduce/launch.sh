#!/usr/bin/env bash
set -euo pipefail
export MODAL_IMAGE_BUILDER_VERSION="2025.06"
export PRESTO_MODAL_GPU="H100!"
export PRESTO_GPU="H100!"
/Users/iskander/code/shared-virtual-env/bin/runplz modal \
  scripts/runplz_v84_class2_ablation.py \
  --detach \
  --outputs-dir modal_runs/2026-12-15_v85_groove_geom_attn_2arm_v2_h100 \
  --steps 500 \
  --eval-every 250 \
  --d-model 192 \
  --n-layers 3 \
  --n-heads 6 \
  --d-ff 768 \
  --lr 3.5e-4 \
  --warmup-steps 50 \
  --seed 42 \
  --max-elut-cls2 200000 \
  --arm-filter "G_geom_attn_base,H_geom_attn_bootstrap"
