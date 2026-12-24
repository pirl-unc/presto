"""Launch 5-arm Wave D (4,000-step Diversified Champions Batch) on Modal H100! (#223)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

EXP_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = EXP_DIR.parents[1]
RUNPLZ = "/Users/iskander/code/shared-virtual-env/bin/runplz"

# Frozen 100% Pure Wet-Lab Wave D Contract (#223, 4,000 steps per arm):
# Each arm starts from the exact Wave C champion for one of 5 criteria
# (Mean % SoTA (6), IC50 I, IC50 II, Half-Life I, CD8+ Immunogenicity)
# and applies ONE distinct single-factor forensic tweak.
COMMON_ARGS: list[str] = [
    "--size-preset",
    "M_5.3M",
    "--arch-variant",
    "v8_sliding_softpocket__add_proj",
    "--groove-grid-mode",
    "binding_groove",
    "--q5-tcr-kir-rim",
    "--direct-pocket-bilinear",
    "--anchor-pinned-bulge",
    "--unified-register-priors",
    "--use-dual-processing",
    "--distinct-binding-assay-heads",
    "--topology-gated-aff-offset",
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
    "--steps",
    "4000",
    "--batch-size",
    "512",
    "--warmup-steps",
    "100",
    "--eval-every-steps",
    "500",
    "--seed",
    "42",
    "--pool-cap-mode",
    "v8_max_1200k",
    "--unified-corpus-dir",
    "2026-12-20_presto-v13-unified",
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

BINDING_SYNTH_NO_SPLIT: list[str] = [
    "--tobit-beta-nll",
    "0.85",
    "--quant-allele-diff-weight",
    "0.25",
    "--quant-allele-diff-pairs-i",
    "12",
    "--quant-allele-diff-pairs-ii",
    "24",
    "--quant-allele-diff-hard-frac",
    "0.65",
    "--aff-qii-block-size",
    "4",
    "--primary-stratify-power",
    "0.70",
    "--direct-bilinear-rank",
    "32",
    "--openness-gated-direct-bilinear",
]

BINDING_SYNTH_FULL: list[str] = [
    "--split-affinity-by-class",
    *BINDING_SYNTH_NO_SPLIT,
]

DEFAULT_SCHED_ARGS: list[str] = [
    "--lr",
    "4.5e-4",
    "--wsd-decay-frac",
    "0.25",
    "--tcell-mod-l2-weight",
    "0.02",
    "--aff-fluor-open-bound",
    "0.5",
]

STABILIZED_SCHED_ARGS: list[str] = [
    "--lr",
    "3.5e-4",
    "--wsd-decay-frac",
    "0.35",
    "--tcell-mod-l2-weight",
    "0.03",
    "--aff-fluor-open-bound",
    "0.5",
]

ARMS: dict[str, tuple[str, list[str]]] = {
    # 1. Top Mean % SoTA (6) Champion (C1, 93.3%) + enzyme_contrast=0.15
    "D1": (
        "D1_mean6_c1_enzyme_4k_s42",
        [*DEFAULT_SCHED_ARGS, "--enzyme-contrast-weight", "0.15"],
    ),
    # 2. Top IC50 I Champion (C3, 100.7%) + restore unified FAMO (drop split_affinity_by_class)
    "D2": (
        "D2_ic50i_c3_unified_famo_4k_s42",
        [*STABILIZED_SCHED_ARGS, *BINDING_SYNTH_NO_SPLIT],
    ),
    # 3. Top IC50 II Champion (C1, 71.1% / 72.4% q0) + targeted cross-allele diff & tight Class II fluor bound
    "D3": (
        "D3_ic50ii_c1_qdiff_fluor_4k_s42",
        [
            "--lr",
            "4.5e-4",
            "--wsd-decay-frac",
            "0.25",
            "--tcell-mod-l2-weight",
            "0.02",
            "--aff-fluor-open-bound",
            "0.15",
            "--quant-allele-diff-weight",
            "0.20",
            "--quant-allele-diff-pairs-i",
            "12",
            "--quant-allele-diff-pairs-ii",
            "24",
            "--quant-allele-diff-hard-frac",
            "0.65",
        ],
    ),
    # 4. Top MHC-I Stability Champion (C2, 124.4%) + thermodynamic Kd->t1/2 half-life anchor
    "D4": (
        "D4_stab_c2_thermo_hl_4k_s42",
        [*DEFAULT_SCHED_ARGS, *BINDING_SYNTH_FULL, "--thermodynamic-half-life-anchor"],
    ),
    # 5. Top CD8+ Immunogenicity Champion (C4, 85.6%) + unified supply anchor & TCR-facing peptide core
    "D5": (
        "D5_cd8_c4_recog_anchor_4k_s42",
        [
            *STABILIZED_SCHED_ARGS,
            *BINDING_SYNTH_FULL,
            "--enzyme-contrast-weight",
            "0.15",
            "--recog-supply-anchor",
            "--recog-peptide-tcr-surface",
        ],
    ),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", type=str, default="D1,D2,D3,D4,D5")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    selected = [a.strip() for a in args.arms.split(",") if a.strip()]
    logs_dir = EXP_DIR / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        MODAL_IMAGE_BUILDER_VERSION="2025.06",
        PRESTO_MODAL_GPU="H100!",
        PRESTO_GPU="H100!",
    )

    for key in selected:
        if key not in ARMS:
            raise SystemExit(f"Unknown arm {key!r}; choose from {list(ARMS)}")
        run_name, extra = ARMS[key]
        log_file = logs_dir / f"{key}_{run_name}.log"
        cmd = [
            RUNPLZ,
            "modal",
            "scripts/runplz_presto_v6.py",
            "--detach",
            "--gpu",
            "H100!",
            "--outputs-dir",
            str(EXP_DIR / "results" / run_name),
            "--log-file",
            str(log_file),
            "--run-name",
            run_name,
            *COMMON_ARGS,
            *extra,
        ]
        print(f"[launch] {key} ({run_name}) -> log={log_file}", flush=True)
        if args.dry_run:
            print("  CMD:", " ".join(cmd), flush=True)
            continue
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=False)
        if proc.returncode != 0:
            print(f"[ERROR] {key} failed with rc={proc.returncode}", file=sys.stderr, flush=True)
            sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
