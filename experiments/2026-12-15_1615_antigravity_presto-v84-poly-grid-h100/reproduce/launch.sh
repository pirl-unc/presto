#!/usr/bin/env bash
set -euo pipefail

ARM="${1:-v84_poly_grid_M}"
BACKEND="${PRESTO_BACKEND:-modal}"
GPU="${PRESTO_GPU:-H100!}"
RUNPLZ="/Users/iskander/code/shared-virtual-env/bin/runplz"

BACKEND_FLAGS=()
if [[ "${BACKEND}" == "modal" ]]; then
  BACKEND_FLAGS+=(--detach)
  export PRESTO_MOUNT_VOLUME=1
  export MODAL_IMAGE_BUILDER_VERSION=2025.06
fi

COMMON_ARGS=(
  --use-wave10-shards
  --unified-famo
  --parent-length-fraction 0.85
  --hard-pool-size 40
  --k-hard-final 4
  --apc-batch-size 64
  --apc-stratify-by-target
  --allele-swap-weight 0.08
  --allele-swap-margin 1.5
  --allele-swap-temperature 0.50
  --batch-size 256
  --seed 42
)

case "${ARM}" in
  v84_poly_grid_M)
    PRESTO_GPU="${GPU}" PRESTO_MODAL_GPU="${GPU}" "${RUNPLZ}" "${BACKEND}" "${BACKEND_FLAGS[@]}" \
      scripts/runplz_presto_v6.py \
      --outputs-dir modal_runs/2026-12-15_presto-v84_poly_grid_M_4k_h100 \
      --run-name V84_poly_grid_wave10_M \
      --arch-variant v8_poly_grid__add_proj \
      --size-preset M_5.3M \
      --pool-cap-mode uniform_450k \
      --steps 4000 \
      --eval-every-steps 1000 \
      --lr 3.5e-4 \
      --warmup-steps 200 \
      "${COMMON_ARGS[@]}"
    ;;
  v84_poly_grid_L)
    PRESTO_GPU="${GPU}" PRESTO_MODAL_GPU="${GPU}" "${RUNPLZ}" "${BACKEND}" "${BACKEND_FLAGS[@]}" \
      scripts/runplz_presto_v6.py \
      --outputs-dir modal_runs/2026-12-15_presto-v84_poly_grid_L_6k_h100 \
      --run-name V84_poly_grid_wave10_L \
      --arch-variant v8_poly_grid__add_proj \
      --size-preset L_15M \
      --pool-cap-mode full_corpus \
      --steps 6000 \
      --eval-every-steps 1000 \
      --lr 2.5e-4 \
      --warmup-steps 300 \
      "${COMMON_ARGS[@]}"
    ;;
  falsify_local)
    PYTHONPATH=/tmp/ty_root_v6 /Users/iskander/code/shared-virtual-env/bin/python \
      scripts/bench_v83_q0_falsification.py \
      --steps 100 \
      --d-model 128 \
      --n-layers 2 \
      --lr 3.0e-4 \
      --warmup 15 \
      --seed 42 \
      --part-b-ratio 99 \
      --candidates G_poly_grid_v84,REF_v6_pocket \
      --out-json experiments/2026-12-15_1615_antigravity_presto-v84-poly-grid-h100/falsify_rerun.json
    ;;
  *)
    echo "Unknown arm: ${ARM} (expected v84_poly_grid_M, v84_poly_grid_L, or falsify_local)" >&2
    exit 1
    ;;
esac
