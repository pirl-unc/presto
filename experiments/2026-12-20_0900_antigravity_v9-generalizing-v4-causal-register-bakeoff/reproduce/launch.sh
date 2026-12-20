#!/usr/bin/env bash
set -euo pipefail

# Canonical Modal H100! 4-arm full-model bakeoff on Hitlist v13 (2026-12-20_presto-v13-unified)
# Usage:
#   ./launch.sh all
#   ./launch.sh A1_v4_adapted_v13
#   ./launch.sh A2_v9_dense_scan_dualproc
#   ./launch.sh A3_v9_sliding_xattn_dualproc
#   ./launch.sh A4_v9_sliding_softpocket_dualproc

ARM="${1:-all}"
SEED="${PRESTO_SEED:-42}"
V4_STEPS="${PRESTO_V4_STEPS:-3500}"
V9_STEPS="${PRESTO_V9_STEPS:-3000}"
GPU="${PRESTO_MODAL_GPU:-H100!}"
SIZE="${PRESTO_SIZE:-M_5.3M}"

export PRESTO_GPU="${GPU}"
export PRESTO_MODAL_GPU="${GPU}"
export PRESTO_MOUNT_VOLUME="1"
export MODAL_IMAGE_BUILDER_VERSION="2025.06"

EXP_DIR="experiments/2026-12-20_0900_antigravity_v9-generalizing-v4-causal-register-bakeoff"
RUNPLZ="/Users/iskander/code/shared-virtual-env/bin/runplz"

launch_a1() {
  echo "[launch] A1_v4_adapted_v13 (V4.9 B2 warm-start, zero thymic sidecar, Hitlist v13, ${GPU})"
  "${RUNPLZ}" modal --detach \
    "${EXP_DIR}/code/runplz_modal_v4_adapted_v13.py" \
    --outputs-dir "modal_runs/2026-12-20_v9_bakeoff_A1_v4_adapted_v13_s${SEED}" \
    --arm-name A1_v4_adapted_v13 \
    --steps "${V4_STEPS}" \
    --batch-size 192 \
    --lr 1.0e-4 \
    --warmup-steps 200 \
    --eval-every-steps 500
}

launch_v9_common() {
  local run_name="$1"
  local arch_variant="$2"
  shift 2
  echo "[launch] ${run_name} (${arch_variant}, Hitlist v13, ${GPU}, ${SIZE})"
  "${RUNPLZ}" modal --detach \
    scripts/runplz_presto_v6.py \
    --outputs-dir "modal_runs/2026-12-20_v9_bakeoff_${run_name}_s${SEED}" \
    --run-name "${run_name}_s${SEED}" \
    --arch-variant "${arch_variant}" \
    --size-preset "${SIZE}" \
    --steps "${V9_STEPS}" \
    --pool-cap-mode full_corpus \
    --batch-size 512 \
    --lr 4.5e-4 \
    --warmup-steps 200 \
    --eval-every-steps 250 \
    --seed "${SEED}" \
    --unified-corpus-dir 2026-12-20_presto-v13-unified \
    --use-wave10-shards \
    --use-wave11-shards \
    --use-fp16-amp \
    --unified-famo \
    --protected-core-famo \
    --dedicated-ms-encoder \
    --detach-q5-upstream \
    --distinct-binding-assay-heads \
    --use-dual-processing \
    --groove-topology-dropout-p 0.15 \
    --init-structural-priors \
    --pres-wt-delta-bound 2.0 \
    --pres-residual-l2-weight 0.02 \
    --enzyme-contrast-weight 0.15 \
    --stage-anchor-weight 0.0 \
    --parent-length-fraction 0.85 \
    --class2-parent-length-fraction 1.0 \
    --hard-pool-size 64 \
    --k-hard-final 8 \
    --k-hard-cls2-max 2 \
    --monoallelic-cls2-warmup-frac 0.35 \
    --apc-batch-size 48 \
    --apc-stratify-by-target \
    --allele-swap-weight 0.12 \
    --coreceptor-swap-weight 0.08 \
    --tcr-infonce-weight 0.15 \
    --tcr-paired-batch-size 48 \
    --use-class2-short-curriculum \
    --use-crystal-registers \
    --core-align-weight 0.12 \
    "$@"
}

launch_a2() {
  launch_v9_common \
    "A2_v9_dense_scan_dualproc" \
    "v8_poly_grid_geom_attn__add_proj" \
    --use-core-groove-contact \
    --use-dense-shift-scan \
    --groove-conditioned-contact \
    --max-scan-shifts 24
}

launch_a3() {
  launch_v9_common \
    "A3_v9_sliding_xattn_dualproc" \
    "v8_sliding_xattn__add_proj"
}

launch_a4() {
  launch_v9_common \
    "A4_v9_sliding_softpocket_dualproc" \
    "v8_sliding_softpocket__add_proj"
}

case "${ARM}" in
  all)
    launch_a1
    launch_a2
    launch_a3
    launch_a4
    ;;
  A1_v4_adapted_v13) launch_a1 ;;
  A2_v9_dense_scan_dualproc) launch_a2 ;;
  A3_v9_sliding_xattn_dualproc) launch_a3 ;;
  A4_v9_sliding_softpocket_dualproc) launch_a4 ;;
  *)
    echo "Unknown arm: ${ARM}" >&2
    exit 1
    ;;
esac
