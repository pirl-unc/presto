#!/usr/bin/env bash
set -euo pipefail

export PRESTO_MODAL_GPU="${PRESTO_MODAL_GPU:-H100!}"
SCRIPT="experiments/2026-12-07_0855_antigravity_presto-v410-online-hnm-bio-prior-hardening/reproduce/source/runplz_modal_presto_v410.py"

for ARM in \
  C1_ctrl_bioanchor_fromB4 \
  C2_hnm40_k4_fromB4 \
  C3_hnm48_k6_fromB2 \
  C4_hnm40_k4_mono186_fromB3
do
  /Users/iskander/code/shared-virtual-env/bin/runplz modal "$SCRIPT" \
    --detach \
    --outputs-dir "modal_runs/2026-12-07_presto-v410_${ARM}" \
    --arm-name "$ARM" \
    --steps 3500 \
    --batch-size 192 \
    --lr 1.0e-4 \
    --warmup-steps 200 \
    --eval-every-steps 500
done
