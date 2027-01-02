#!/usr/bin/env bash
set -euo pipefail

ARM="${1:-v8_add_proj}"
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
  --allele-swap-weight 0.05
  --allele-swap-margin 1.5
  --allele-swap-temperature 0.50
  --batch-size 256
  --seed 42
)

case "${ARM}" in
  v8_add_proj)
    PRESTO_GPU="${GPU}" PRESTO_MODAL_GPU="${GPU}" "${RUNPLZ}" "${BACKEND}" "${BACKEND_FLAGS[@]}" \
      scripts/runplz_presto_v6.py \
      --outputs-dir modal_runs/2026-12-14_presto-v8_add_proj_M_3k_h100 \
      --run-name V8_add_proj_wave10_M \
      --arch-variant v8_add_proj \
      --size-preset M_5.3M \
      --pool-cap-mode uniform_450k \
      --steps 3000 \
      --eval-every-steps 1000 \
      --lr 3.5e-4 \
      --warmup-steps 200 \
      "${COMMON_ARGS[@]}"
    ;;
  v8_hadamard_proj)
    PRESTO_GPU="${GPU}" PRESTO_MODAL_GPU="${GPU}" "${RUNPLZ}" "${BACKEND}" "${BACKEND_FLAGS[@]}" \
      scripts/runplz_presto_v6.py \
      --outputs-dir modal_runs/2026-12-14_presto-v8_hadamard_proj_M_3k_h100 \
      --run-name V8_hadamard_proj_wave10_M \
      --arch-variant v8_hadamard_proj \
      --size-preset M_5.3M \
      --pool-cap-mode uniform_450k \
      --steps 3000 \
      --eval-every-steps 1000 \
      --lr 3.5e-4 \
      --warmup-steps 200 \
      "${COMMON_ARGS[@]}"
    ;;
  v82_add_proj_M)
    PRESTO_GPU="${GPU}" PRESTO_MODAL_GPU="${GPU}" "${RUNPLZ}" "${BACKEND}" "${BACKEND_FLAGS[@]}" \
      scripts/runplz_presto_v6.py \
      --outputs-dir modal_runs/2026-12-15_presto-v82_add_proj_M_4k_h100 \
      --run-name V82_add_proj_wave10_M \
      --arch-variant v8_add_proj \
      --size-preset M_5.3M \
      --pool-cap-mode uniform_450k \
      --steps 4000 \
      --eval-every-steps 1000 \
      --lr 3.5e-4 \
      --warmup-steps 200 \
      "${COMMON_ARGS[@]}"
    ;;
  v82_add_proj_L)
    PRESTO_GPU="${GPU}" PRESTO_MODAL_GPU="${GPU}" "${RUNPLZ}" "${BACKEND}" "${BACKEND_FLAGS[@]}" \
      scripts/runplz_presto_v6.py \
      --outputs-dir modal_runs/2026-12-15_presto-v82_add_proj_L_6k_h100 \
      --run-name V82_add_proj_wave10_L \
      --arch-variant v8_add_proj \
      --size-preset L_15M \
      --pool-cap-mode full_corpus \
      --steps 6000 \
      --eval-every-steps 1000 \
      --lr 2.5e-4 \
      --warmup-steps 300 \
      "${COMMON_ARGS[@]}"
    ;;
  *)
    echo "Unknown arm: ${ARM} (expected v8_add_proj, v8_hadamard_proj, v82_add_proj_M, or v82_add_proj_L)" >&2
    exit 1
    ;;
esac
