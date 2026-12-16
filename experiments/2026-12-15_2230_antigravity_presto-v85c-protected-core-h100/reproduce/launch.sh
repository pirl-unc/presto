#!/usr/bin/env bash
set -euo pipefail

ARM="${1:-M}"
export PRESTO_MOUNT_VOLUME=1
export MODAL_IMAGE_BUILDER_VERSION="2025.06"
export PRESTO_MODAL_GPU="H100!"
export PRESTO_GPU="H100!"

COMMON_ARGS=(
  --arch-variant v8_poly_grid_geom_attn__add_proj
  --pool-cap-mode full_corpus
  --batch-size 512
  --eval-every-steps 500
  --seed 42
  --use-wave10-shards
  --unified-famo
  --protected-core-famo
  --parent-length-fraction 0.85
  --hard-pool-size 40
  --k-hard-final 4
  --apc-batch-size 48
  --apc-stratify-by-target
  --allele-swap-weight 0.12
  --use-class2-short-curriculum
  --use-crystal-registers
  --core-align-weight 0.12
)

case "${ARM}" in
  M)
    /Users/iskander/code/shared-virtual-env/bin/runplz modal \
      scripts/runplz_presto_v6.py \
      --detach \
      --outputs-dir modal_runs/2026-12-15_v85c_protected_core_M_bs512_6k_h100 \
      --run-name V85c_protected_core_M \
      --size-preset M_5.3M \
      --steps 6000 \
      --lr 4.5e-4 \
      --warmup-steps 200 \
      "${COMMON_ARGS[@]}"
    ;;
  L)
    /Users/iskander/code/shared-virtual-env/bin/runplz modal \
      scripts/runplz_presto_v6.py \
      --detach \
      --outputs-dir modal_runs/2026-12-15_v85c_protected_core_L_bs512_6k_h100 \
      --run-name V85c_protected_core_L \
      --size-preset L_15M \
      --steps 6000 \
      --lr 3.5e-4 \
      --warmup-steps 250 \
      "${COMMON_ARGS[@]}"
    ;;
  *)
    echo "Unknown ARM=${ARM}; expected M or L" >&2
    exit 1
    ;;
esac
