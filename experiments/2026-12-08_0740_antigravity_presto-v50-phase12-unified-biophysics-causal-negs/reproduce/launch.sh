#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

export PRESTO_COLAB_GPU="${PRESTO_COLAB_GPU:-A100}"
SCRIPT="experiments/2026-12-08_0740_antigravity_presto-v50-phase12-unified-biophysics-causal-negs/reproduce/source/runplz_colab_presto_v50_phase12.py"

/Users/iskander/code/shared-virtual-env/bin/runplz colab "$SCRIPT" \
  --outputs-dir "modal_runs/2026-12-08_presto-v50-p12_colab_A100" \
  --arms "V0_ctrl_monotone_legacy,V1_uni_biophys_hard,V2_uni_biophys_soft,V3_uni_biophys_cneg,V4_uni_biophys_qapc" \
  --steps 2000 \
  --batch-size 128 \
  --lr 1.5e-4 \
  --warmup-steps 150 \
  --eval-every-steps 500 \
  "$@"
