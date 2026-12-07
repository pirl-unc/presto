#!/usr/bin/env bash
set -euo pipefail

# Presto v4.9 — Max-Data Hitlist 2.81.0 + NetMHCstabpan + mhcseqs 2.49.0,
# Deep 1:12 Class-II-Core OTF, Bio-Prior Fixes, grooves_on_same_chain Topology & #186 Monotone Ablation
export PRESTO_MODAL_GPU="${PRESTO_MODAL_GPU:-H100!}"

SCRIPT="experiments/2026-12-06_1435_antigravity_presto-v49-maxdata-bio-priors-topology/reproduce/source/runplz_modal_presto_v49.py"
RUNPLZ="${RUNPLZ:-/Users/iskander/code/shared-virtual-env/bin/runplz}"

for ARM in B1_base_k12_c2core B2_topo_k12_c2core B3_topo_monotone186 B4_topo_fromA3_u2; do
  "${RUNPLZ}" modal "${SCRIPT}" --detach \
    --outputs-dir "modal_runs/2026-12-06_presto-v49_r4_${ARM}" \
    --arm-name "${ARM}" \
    --steps 3500 \
    --batch-size 192 \
    --lr 1.3e-4 \
    --warmup-steps 200 \
    --eval-every-steps 500
done
