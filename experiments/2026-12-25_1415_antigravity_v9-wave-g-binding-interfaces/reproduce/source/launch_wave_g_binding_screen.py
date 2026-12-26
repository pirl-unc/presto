"""Prepared (NOT auto-launched) Tier-1 Fast Screen launcher for Wave G (`G0`-`G4`) (#232-#234).

Compares the clean Wave 1-3 streamlined full-H100 engine across five single-factor binding
interfaces on Hitlist v14 (100% pure wet-lab, `test_accessed=False`):
  - `G0`: Unmodified current sliding-register baseline (`sliding_softpocket`)
  - `G1`: Fixed current baseline (`sliding_softpocket_fixed`: dual-term + RoPE + AdaLN + PFR attn)
  - `G2`: Design B (`sliding_bidirectional`: multi-round bidirectional induced-fit sliding register)
  - `G3`: Design A (`pairformer_monotone_dp`: iterative Pairformer + differentiable monotone DP)
  - `G4`: Design C (`pairformer_sinkhorn`: unconstrained contact-map Pairformer + Sinkhorn)

Includes Wave F forensic fixes: `thermodynamic_half_life_anchor=True` (`bound=0.45`) and
`openness_gated_pres_ctx=True` (sparing Class II under Class I `B2M` KO).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

RUNPLZ = "/Users/iskander/code/shared-virtual-env/bin/runplz"

COMMON_WAVE_G_ARGS: list[str] = [
    "--size-preset",
    "M_5.3M",
    "--steps",
    "1500",
    "--batch-size",
    "1024",
    "--warmup-steps",
    "100",
    "--lr",
    "4.0e-4",
    "--eval-every-steps",
    "500",
    "--seed",
    "42",
    "--unified-corpus-dir",
    "2026-12-25_presto-v14-unified",
    "--pool-cap-mode",
    "uncapped",
    "--cyclic-epoch-sampling",
    "--stratified-primary-sampling",
    "--primary-stratify-mode",
    "exogenous",
    "--primary-stratify-power",
    "0.70",
    "--scale-aux-with-batch-size",
    "--use-untyped-elution-ms",
    "--use-multipass-recipe",
    "--k-uniform-decoys",
    "4",
    "--k-uniform-final-decoys",
    "4",
    "--groove-grid-mode",
    "binding_groove",
    "--q5-tcr-kir-rim",
    "--direct-pocket-bilinear",
    "--direct-bilinear-rank",
    "16",
    "--anchor-pinned-bulge",
    "--unified-register-priors",
    "--use-dual-processing",
    "--distinct-binding-assay-heads",
    "--topology-gated-aff-offset",
    "--aff-fluor-open-bound",
    "0.5",
    "--aff-offset-l2-weight",
    "0.02",
    "--dedicated-ms-encoder",
    "--detach-q5-upstream",
    "--physical-mz-im",
    "--balanced-wave11-phys",
    "--ms-physics-direct-weight",
    "0.25",
    "--register-free-energy-mode",
    "occupancy_weighted_pocket_energy",
    "--boltzmann-kd-residual-bound",
    "0.0",
    "--flank-dropout-p",
    "0.25",
    "--nested-consistency-weight",
    "0.15",
    "--nested-kd-weight",
    "1.0",
    "--nested-register-kl-weight",
    "1.0",
    "--nested-batch-pairs",
    "24",
    "--use-crystal-registers",
    "--core-align-weight",
    "0.10",
    "--binder-reg-entropy-weight",
    "0.020",
    "--binder-reg-entropy-start-frac",
    "0.35",
    "--binder-reg-entropy-open-only",
    "--quant-allele-diff-weight",
    "0.20",
    "--quant-allele-diff-pairs-i",
    "12",
    "--quant-allele-diff-pairs-ii",
    "24",
    "--quant-allele-diff-hard-frac",
    "0.65",
    "--thermodynamic-half-life-anchor",
    "--half-life-kinetic-residual-bound",
    "0.45",
    "--openness-gated-pres-ctx",
    "--recog-supply-anchor",
    "--optimizer-type",
    "muon_adamw",
    "--adam-beta2",
    "0.95",
    "--bilinear-lr-mult",
    "2.5",
    "--bilinear-weight-decay",
    "0.0",
    "--muon-momentum",
    "0.95",
    "--muon-lr-mult",
    "1.0",
    "--lr-schedule",
    "wsd",
    "--wsd-decay-frac",
    "0.35",
    "--tcell-mod-l2-weight",
    "0.03",
    "--use-wave10-shards",
    "--use-wave11-shards",
    "--unified-famo",
    "--protected-core-famo",
    "--apc-stratify-by-target",
    "--use-class2-short-curriculum",
    "--monoallelic-cls2-warmup-frac",
    "0.30",
    "--class2-parent-length-fraction",
    "0.65",
    "--allele-swap-weight",
    "0.08",
    "--pres-residual-l2-weight",
    "0.02",
    "--pres-wt-delta-bound",
    "1.5",
    "--groove-topology-dropout-p",
    "0.15",
    "--init-structural-priors",
    "--auto-resume",
]

WAVE_G_ARMS: dict[str, tuple[str, list[str]]] = {
    "G0": (
        "G0_anchor_sliding_softpocket_1500_bs1024_s42",
        ["--arch-variant", "v8_sliding_softpocket__add_proj"],
    ),
    "G1": (
        "G1_fixed_sliding_rep_pfr_1500_bs1024_s42",
        ["--arch-variant", "v8_sliding_softpocket_fixed__add_proj"],
    ),
    "G2": (
        "G2_designB_sliding_bidirectional_1500_bs1024_s42",
        [
            "--arch-variant",
            "v8_sliding_bidirectional__add_proj",
            "--bidirectional-rounds",
            "2",
        ],
    ),
    "G3": (
        "G3_designA_pairformer_monotone_dp_1500_bs1024_s42",
        [
            "--arch-variant",
            "v8_pairformer_monotone_dp__add_proj",
            "--pairformer-d-pair",
            "32",
            "--pairformer-n-layers",
            "3",
        ],
    ),
    "G4": (
        "G4_designC_pairformer_sinkhorn_1500_bs1024_s42",
        [
            "--arch-variant",
            "v8_pairformer_sinkhorn__add_proj",
            "--pairformer-d-pair",
            "32",
            "--pairformer-n-layers",
            "3",
            "--sinkhorn-iters",
            "5",
        ],
    ),
}


def build_arm_command(
    arm_key: str,
    *,
    exp_dir: Path | None = None,
) -> list[str]:
    run_name, arm_args = WAVE_G_ARMS[arm_key]
    cmd = [
        RUNPLZ,
        "modal",
        "scripts/runplz_presto_v6.py",
        "--detach",
        "--gpu",
        "H100!",
    ]
    if exp_dir is not None:
        cmd.extend(
            [
                "--outputs-dir",
                str(exp_dir / "results" / run_name),
                "--log-file",
                str(exp_dir / "logs" / f"{arm_key}_{run_name}.log"),
            ]
        )
    cmd.extend(
        [
            "--run-name",
            run_name,
            *COMMON_WAVE_G_ARGS,
            *arm_args,
        ]
    )
    return cmd


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--arms",
        nargs="+",
        choices=sorted(WAVE_G_ARMS.keys()),
        default=sorted(WAVE_G_ARMS.keys()),
    )
    ap.add_argument(
        "--exp-dir",
        type=Path,
        default=None,
        help="Optional registered experiments/ directory for logs/ and results/.",
    )
    ap.add_argument(
        "--execute",
        action="store_true",
        help="Actually launch on Modal (default is dry-run printing exact commands).",
    )
    args = ap.parse_args(argv)
    if args.exp_dir is not None:
        (args.exp_dir / "logs").mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        MODAL_IMAGE_BUILDER_VERSION="2025.06",
        PRESTO_MODAL_GPU="H100!",
        PRESTO_GPU="H100!",
    )
    for arm in args.arms:
        cmd = build_arm_command(arm, exp_dir=args.exp_dir)
        print(f"[{arm}] {' '.join(cmd)}")
        if args.execute:
            subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main(sys.argv[1:])
