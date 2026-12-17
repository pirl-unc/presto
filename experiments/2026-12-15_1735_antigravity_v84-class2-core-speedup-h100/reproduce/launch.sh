#!/usr/bin/env bash
set -euo pipefail

GPU="${PRESTO_GPU:-H100!}"
RUNPLZ="/Users/iskander/code/shared-virtual-env/bin/runplz"

export PRESTO_MOUNT_VOLUME=1
export MODAL_IMAGE_BUILDER_VERSION=2025.06

PRESTO_GPU="${GPU}" PRESTO_MODAL_GPU="${GPU}" "${RUNPLZ}" modal --detach \
  scripts/runplz_v84_class2_ablation.py \
  --outputs-dir modal_runs/2026-12-15_v84_class2_core_speedup_7arm_v2_h100 \
  --steps 500 \
  --eval-every 250 \
  --d-model 192 \
  --n-layers 3 \
  --n-heads 6 \
  --d-ff 768 \
  --lr 3.5e-4 \
  --warmup-steps 50 \
  --seed 42 \
  --max-elut-cls2 200000
