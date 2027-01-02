#!/usr/bin/env bash
set -euo pipefail

ARM="${1:-v7_m_3k}"
GPU="${PRESTO_GPU:-L4}"
RUNPLZ="/Users/iskander/code/shared-virtual-env/bin/runplz"

COMMON_ARGS=(
  --arch-variant v7_holistic_learned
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
  v7_m_3k)
    PRESTO_GPU="${GPU}" "${RUNPLZ}" colab scripts/runplz_presto_v6.py \
      --outputs-dir modal_runs/2026-12-13_presto-v7_holistic_M_3k \
      --run-name V7_holistic_wave10_M \
      --size-preset M_5.3M \
      --pool-cap-mode uniform_450k \
      --steps 3000 \
      --eval-every-steps 1000 \
      --lr 3.5e-4 \
      --warmup-steps 200 \
      "${COMMON_ARGS[@]}"
    ;;
  v7_l_full)
    PRESTO_GPU="${GPU}" "${RUNPLZ}" colab scripts/runplz_presto_v6.py \
      --outputs-dir modal_runs/2026-12-13_presto-v7_holistic_L_6k \
      --run-name V7_holistic_wave10_L_full \
      --size-preset L_15M \
      --pool-cap-mode full \
      --steps 6000 \
      --eval-every-steps 1000 \
      --lr 3.0e-4 \
      --warmup-steps 300 \
      "${COMMON_ARGS[@]}"
    ;;
  *)
    echo "Unknown arm: ${ARM} (expected v7_m_3k or v7_l_full)" >&2
    exit 1
    ;;
esac
