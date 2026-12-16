#!/usr/bin/env bash
set -euo pipefail

ARM="${1:-progressive}"
SEED="${2:-42}"
STEPS="${3:-3000}"
BACKEND="${PRESTO_BACKEND:-colab}"
GPU="${PRESTO_GPU:-T4}"
SIZE="${PRESTO_SIZE:-M_5.3M}"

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
elif [[ "${GPU}" == "L4" ]]; then
  POOL_CAP="${PRESTO_POOL_CAP:-uniform_450k}"
  BATCH_SIZE="${PRESTO_BATCH_SIZE:-256}"
fi

if [[ "${BATCH_SIZE}" -le 256 ]]; then
  LR="${PRESTO_LR:-3.0e-4}"
else
  LR="${PRESTO_LR:-4.5e-4}"
fi

COMMON_ARGS=(
  --arch-variant v8_poly_grid_geom_attn__add_proj
  --size-preset "${SIZE}"
  --steps "${STEPS}"
  --pool-cap-mode "${POOL_CAP}"
  --batch-size "${BATCH_SIZE}"
  --lr "${LR}"
  --warmup-steps 200
  --eval-every-steps 500
  --seed "${SEED}"
  --use-wave10-shards
  --use-wave11-shards
  --use-fp16-amp
  --unified-famo
  --protected-core-famo
  --parent-length-fraction 0.85
  --hard-pool-size 64
  --k-hard-final 8
  --apc-batch-size 48
  --apc-stratify-by-target
  --allele-swap-weight 0.12
  --coreceptor-swap-weight 0.08
  --tcr-infonce-weight 0.15
  --use-class2-short-curriculum
  --use-crystal-registers
  --core-align-weight 0.12
)

case "${ARM}" in
  progressive)
    /Users/iskander/code/shared-virtual-env/bin/runplz "${BACKEND}" ${BACKEND_FLAGS[@]+"${BACKEND_FLAGS[@]}"} \
      scripts/runplz_presto_v6.py \
      --outputs-dir "modal_runs/2026-12-16_v85e_progressive_wave11_${SIZE}_s${SEED}_${BACKEND}_${GPU}" \
      --run-name "V85e_progressive_wave11_s${SEED}" \
      --progressive-curriculum \
      --stage1b-mhc-weight 0.0 \
      "${COMMON_ARGS[@]}"
    ;;
  joint)
    /Users/iskander/code/shared-virtual-env/bin/runplz "${BACKEND}" ${BACKEND_FLAGS[@]+"${BACKEND_FLAGS[@]}"} \
      scripts/runplz_presto_v6.py \
      --outputs-dir "modal_runs/2026-12-16_v85d_joint_wave11_${SIZE}_s${SEED}_${BACKEND}_${GPU}" \
      --run-name "V85d_joint_wave11_s${SEED}" \
      "${COMMON_ARGS[@]}"
    ;;
  v85f)
    /Users/iskander/code/shared-virtual-env/bin/runplz "${BACKEND}" ${BACKEND_FLAGS[@]+"${BACKEND_FLAGS[@]}"} \
      scripts/runplz_presto_v6.py \
      --outputs-dir "modal_runs/2026-12-16_v85f_progressive_diadda10lr_fp16_${SIZE}_s${SEED}_${BACKEND}_${GPU}" \
      --run-name "V85f_progressive_diadda10lr_fp16_s${SEED}" \
      --progressive-curriculum \
      --stage1b-mhc-weight 0.0 \
      "${COMMON_ARGS[@]}"
    ;;
  *)
    echo "Unknown ARM=${ARM}; expected progressive, joint, or v85f" >&2
    exit 1
    ;;
esac
