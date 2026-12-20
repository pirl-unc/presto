#!/usr/bin/env bash
set -euo pipefail

SEED="${1:-42}"
STEPS="${2:-3000}"
BACKEND="${PRESTO_BACKEND:-colab}"
GPU="${PRESTO_GPU:-A100}"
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
EVAL_EVERY="${PRESTO_EVAL_EVERY:-250}"
BATCH_SIZE="${PRESTO_BATCH_SIZE:-512}"
LR="${PRESTO_LR:-4.5e-4}"
if [[ "${GPU}" == "L4" ]]; then
  BATCH_SIZE="${PRESTO_BATCH_SIZE:-256}"
  LR="${PRESTO_LR:-3.5e-4}"
elif [[ "${GPU}" == "T4" ]]; then
  POOL_CAP="${PRESTO_POOL_CAP:-uniform_450k}"
  BATCH_SIZE="${PRESTO_BATCH_SIZE:-256}"
  LR="${PRESTO_LR:-3.0e-4}"
fi

/Users/iskander/code/shared-virtual-env/bin/runplz "${BACKEND}" ${BACKEND_FLAGS[@]+"${BACKEND_FLAGS[@]}"} \
  scripts/runplz_presto_v6.py \
  --outputs-dir "modal_runs/2026-12-17_v86_unified_v12_${SIZE}_s${SEED}_${BACKEND}_${GPU}" \
  --run-name "V86_unified_v12_s${SEED}" \
  --arch-variant v8_poly_grid_geom_attn__add_proj \
  --size-preset "${SIZE}" \
  --steps "${STEPS}" \
  --pool-cap-mode "${POOL_CAP}" \
  --batch-size "${BATCH_SIZE}" \
  --lr "${LR}" \
  --warmup-steps 200 \
  --eval-every-steps "${EVAL_EVERY}" \
  --seed "${SEED}" \
  --unified-corpus-dir 2026-12-17_presto-v12-unified \
  --use-wave10-shards \
  --use-wave11-shards \
  --use-fp16-amp \
  --unified-famo \
  --protected-core-famo \
  --dedicated-ms-encoder \
  --detach-q5-upstream \
  --distinct-binding-assay-heads \
  --use-core-groove-contact \
  --init-structural-priors \
  --stage-anchor-weight 0.0 \
  --parent-length-fraction 0.85 \
  --hard-pool-size 64 \
  --k-hard-final 8 \
  --apc-batch-size 48 \
  --apc-stratify-by-target \
  --allele-swap-weight 0.12 \
  --coreceptor-swap-weight 0.08 \
  --tcr-infonce-weight 0.15 \
  --use-class2-short-curriculum \
  --use-crystal-registers \
  --core-align-weight 0.12
