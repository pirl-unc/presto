#!/usr/bin/env bash
set -euo pipefail

BACKEND="${PRESTO_BACKEND:-colab}"
GPU="${PRESTO_GPU:-T4}"
STEPS="${1:-300}"
SEED="${2:-42}"

export PRESTO_GPU="${GPU}"
export PRESTO_COLAB_GPU="${GPU}"
export PRESTO_MODAL_GPU="${GPU}"

/Users/iskander/code/shared-virtual-env/bin/runplz "${BACKEND}" \
  scripts/runplz_v85g_causal_ablation.py \
  --outputs-dir "modal_runs/2026-12-16_v85g_causal_ablation_s${SEED}_${BACKEND}_${GPU}" \
  --steps "${STEPS}" \
  --d-model 192 \
  --n-layers 3 \
  --n-heads 6 \
  --batch-size 96 \
  --lr 4.5e-4 \
  --seed "${SEED}" \
  --ewc-weight 5.0
