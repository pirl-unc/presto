#!/usr/bin/env bash
set -euo pipefail

ARM="${1:-M}"
SEED="${2:-42}"
RESUME_FROM="${3:-}"
BACKEND="${PRESTO_BACKEND:-colab}"
GPU="${PRESTO_GPU:-A100}"

export PRESTO_GPU="${GPU}"
export PRESTO_COLAB_GPU="${GPU}"
export PRESTO_MODAL_GPU="${GPU}"
export PRESTO_COLAB_HIGH_MEM="1"

BACKEND_FLAGS=()
if [[ "${BACKEND}" == "modal" ]]; then
  export PRESTO_MOUNT_VOLUME=1
  export MODAL_IMAGE_BUILDER_VERSION="2025.06"
  BACKEND_FLAGS+=(--detach)
fi

POOL_CAP="${PRESTO_POOL_CAP:-full_corpus}"
BATCH_SIZE="${PRESTO_BATCH_SIZE:-512}"
if [[ "${GPU}" == "T4" ]]; then
  POOL_CAP="${PRESTO_POOL_CAP:-uniform_450k}"
  BATCH_SIZE="${PRESTO_BATCH_SIZE:-256}"
fi

if [[ "${BATCH_SIZE}" -le 256 ]]; then
  M_LR="${PRESTO_LR:-3.0e-4}"
  L_LR="${PRESTO_LR:-2.5e-4}"
else
  M_LR="${PRESTO_LR:-4.5e-4}"
  L_LR="${PRESTO_LR:-3.5e-4}"
fi

COMMON_ARGS=(
  --arch-variant v8_poly_grid_geom_attn__add_proj
  --pool-cap-mode "${POOL_CAP}"
  --batch-size "${BATCH_SIZE}"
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
    /Users/iskander/code/shared-virtual-env/bin/runplz "${BACKEND}" ${BACKEND_FLAGS[@]+"${BACKEND_FLAGS[@]}"} \
      scripts/runplz_presto_v6.py \
      --outputs-dir "modal_runs/2026-12-15_v85c_protected_core_M_bs512_s${SEED}_${BACKEND}_${GPU}" \
      --run-name "V85c_protected_core_M_s${SEED}" \
      --size-preset M_5.3M \
      --steps 15000 \
      --lr "${M_LR}" \
      --warmup-steps 250 \
      "${COMMON_ARGS[@]}"
    ;;
  L)
    /Users/iskander/code/shared-virtual-env/bin/runplz "${BACKEND}" ${BACKEND_FLAGS[@]+"${BACKEND_FLAGS[@]}"} \
      scripts/runplz_presto_v6.py \
      --outputs-dir "modal_runs/2026-12-15_v85c_protected_core_L_bs512_s${SEED}_${BACKEND}_${GPU}" \
      --run-name "V85c_protected_core_L_s${SEED}" \
      --size-preset L_15M \
      --steps 15000 \
      --lr "${L_LR}" \
      --warmup-steps 300 \
      "${COMMON_ARGS[@]}"
    ;;
  *)
    echo "Unknown ARM=${ARM}; expected M or L" >&2
    exit 1
    ;;
esac
