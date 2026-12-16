#!/usr/bin/env bash
set -euo pipefail

ARM="${1:-M}"
SEED="${2:-42}"
RESUME_FROM="${3:-}"

export PRESTO_MOUNT_VOLUME=1
export MODAL_IMAGE_BUILDER_VERSION="2025.06"
export PRESTO_MODAL_GPU="H100!"
export PRESTO_GPU="H100!"

COMMON_ARGS=(
  --arch-variant v8_poly_grid_geom_attn__add_proj
  --pool-cap-mode full_corpus
  --batch-size 512
  --eval-every-steps 500
  --seed "${SEED}"
  --use-wave10-shards
  --unified-famo
  --protected-core-famo
  --parent-length-fraction 0.85
  --hard-pool-size 64
  --k-hard-final 8
  --apc-batch-size 48
  --apc-stratify-by-target
  --allele-swap-weight 0.12
  --use-class2-short-curriculum
  --use-crystal-registers
  --core-align-weight 0.12
)

if [[ -n "${RESUME_FROM}" ]]; then
  COMMON_ARGS+=(--resume-from "${RESUME_FROM}")
fi

case "${ARM}" in
  M)
    /Users/iskander/code/shared-virtual-env/bin/runplz modal \
      scripts/runplz_presto_v6.py \
      --detach \
      --outputs-dir "modal_runs/2026-12-15_v85c_protected_core_M_bs512_s${SEED}_h100" \
      --run-name "V85c_protected_core_M_s${SEED}" \
      --size-preset M_5.3M \
      --steps 15000 \
      --lr 4.5e-4 \
      --warmup-steps 250 \
      "${COMMON_ARGS[@]}"
    ;;
  L)
    /Users/iskander/code/shared-virtual-env/bin/runplz modal \
      scripts/runplz_presto_v6.py \
      --detach \
      --outputs-dir "modal_runs/2026-12-15_v85c_protected_core_L_bs512_s${SEED}_h100" \
      --run-name "V85c_protected_core_L_s${SEED}" \
      --size-preset L_15M \
      --steps 15000 \
      --lr 3.5e-4 \
      --warmup-steps 300 \
      "${COMMON_ARGS[@]}"
    ;;
  *)
    echo "Unknown ARM=${ARM}; expected M or L" >&2
    exit 1
    ;;
esac
