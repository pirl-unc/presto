#!/usr/bin/env bash
set -euo pipefail

# PrestoV6.5 Synthesis (`v4_dual_geom_latent`):
# Combines v4_dual_proc_latent (dual z_cyto/z_endo + learned 2-way MHC+z_ctx gate + FiLM z_pres)
# with v5's detached GrooveGeometryModule (beta>=1.0, closed-end overhang penalty inside Q0 only),
# regularized pocket_basis (lr_mult=1.25, wd=0.01), full-batch gene-KO stratification (apc_batch=64),
# and Wave 9C Q1 direct cleavage (33,597 rows incl. 21,834 MEROPS endolysosomal cathepsin rows).
#
# Usage:
#   ./reproduce/launch.sh m_ctrl     # Controlled M_5.3M, 3k steps, uniform_450k (apples-to-apples vs v1..v5)
#   ./reproduce/launch.sh l_scale    # Full-corpus L_15M, 10k steps (SoTA push >100% across all metrics)

MODE="${1:-m_ctrl}"
BACKEND="${PRESTO_BACKEND:-colab}"
GPU="${PRESTO_GPU:-G4}"
RUNPLZ="${RUNPLZ_BIN:-/Users/iskander/code/shared-virtual-env/bin/runplz}"

if [[ "${MODE}" == "m_ctrl" ]]; then
  PRESTO_GPU="${GPU}" "${RUNPLZ}" "${BACKEND}" scripts/runplz_presto_v6.py \
    --outputs-dir modal_runs/2026-12-13_presto-v65_v4_dual_geom_latent_M_3k \
    --run-name V65_v4_dual_geom_latent \
    --arch-variant v4_dual_geom_latent \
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
    --q1-parquet-name wave9c_q1_direct_cleavage_v2.parquet \
    --apc-batch-size 64 \
    --apc-stratify-by-target \
    --pocket-lr-mult 1.25 \
    --pocket-weight-decay 0.01 \
    --seed 42
elif [[ "${MODE}" == "l_scale" ]]; then
  PRESTO_GPU="${GPU}" "${RUNPLZ}" "${BACKEND}" scripts/runplz_presto_v6.py \
    --outputs-dir modal_runs/2026-12-13_presto-v65_v4_dual_geom_latent_L_10k \
    --run-name V65_v4_dual_geom_latent_full \
    --arch-variant v4_dual_geom_latent \
    --size-preset L_15M \
    --pool-cap-mode auto \
    --steps 10000 \
    --batch-size 256 \
    --lr 3.0e-4 \
    --warmup-steps 500 \
    --eval-every-steps 1000 \
    --allele-swap-weight 0.06 \
    --allele-swap-temperature 0.50 \
    --allele-swap-margin 1.5 \
    --q1-parquet-name wave9c_q1_direct_cleavage_v2.parquet \
    --apc-batch-size 64 \
    --apc-stratify-by-target \
    --pocket-lr-mult 1.25 \
    --pocket-weight-decay 0.01 \
    --seed 42
elif [[ "${MODE}" == "v0_pure" ]]; then
  PRESTO_GPU="${GPU}" "${RUNPLZ}" "${BACKEND}" scripts/runplz_presto_v6.py \
    --outputs-dir modal_runs/2026-12-13_presto-v65_v0_pure_learned_M_3k \
    --run-name V65_v0_pure_learned \
    --arch-variant v0_pure_learned \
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
    --q1-parquet-name wave9c_q1_direct_cleavage_v2.parquet \
    --apc-batch-size 64 \
    --apc-stratify-by-target \
    --seed 42
else
  echo "Unknown mode: ${MODE} (expected m_ctrl, v0_pure, or l_scale)" >&2
  exit 1
fi
