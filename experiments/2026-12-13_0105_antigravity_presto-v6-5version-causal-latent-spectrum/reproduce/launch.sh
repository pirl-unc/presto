#!/usr/bin/env bash
set -euo pipefail

# Controlled 5-version PrestoV6 causal latent architecture spectrum sweep.
# All 5 variants share identical pool_cap_mode=uniform_450k, steps=3000, bs=256,
# lr=3.5e-4, warmup=300, seed=42, use_thymic_tolerance=False, and bounded
# length-matched allele_swap (weight=0.06, margin=1.5, temperature=0.50).

BACKEND="${PRESTO_BACKEND:-colab}"
GPU="${PRESTO_GPU:-A100}"
RUNPLZ="${RUNPLZ_BIN:-/Users/iskander/code/shared-virtual-env/bin/runplz}"

VARIANTS=(
  "v1_minimal_latent"
  "v2_imgt_latent"
  "v3_pocket_latent"
  "v4_dual_proc_latent"
  "v5_biophys_fixed"
)

if [[ $# -gt 0 ]]; then
  VARIANTS=("$@")
fi

for V in "${VARIANTS[@]}"; do
  echo "=== Launching ${V} on ${BACKEND} (${GPU}) ==="
  PRESTO_GPU="${GPU}" "${RUNPLZ}" "${BACKEND}" scripts/runplz_presto_v6.py \
    --outputs-dir "modal_runs/2026-12-13_presto-v6_5ver_${V}" \
    --run-name "V6_5ver_${V}" \
    --arch-variant "${V}" \
    --size-preset M_5.3M \
    --pool-cap-mode uniform_450k \
    --steps 3000 \
    --batch-size 256 \
    --lr 3.5e-4 \
    --warmup-steps 300 \
    --eval-every-steps 1000 \
    --allele-swap-weight 0.06 \
    --allele-swap-temperature 0.50 \
    --allele-swap-margin 1.5 \
    --seed 42
done
