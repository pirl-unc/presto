#!/usr/bin/env bash
set -euo pipefail

export PRESTO_MODAL_GPU="${PRESTO_MODAL_GPU:-H100!}"
SCRIPT="experiments/2026-12-06_0945_antigravity_presto-v48-deep-tail-polish-censoring/reproduce/source/runplz_modal_presto_v48_tail_polish.py"
RUNPLZ="/Users/iskander/code/shared-virtual-env/bin/runplz"

for ARM in A1_k8_f125_msl2 A2_k8_f150_proc065 A3_k10_f125_untyped2; do
  "${RUNPLZ}" modal "${SCRIPT}" --detach \
    --outputs-dir "modal_runs/2026-12-06_presto-v48_${ARM}" \
    --arm-name "${ARM}" --steps 3000 --batch-size 256 --lr 1.5e-4 --warmup-steps 200 --eval-every-steps 500
done
