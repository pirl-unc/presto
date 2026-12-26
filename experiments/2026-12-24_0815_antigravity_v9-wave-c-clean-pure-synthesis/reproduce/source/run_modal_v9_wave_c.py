"""Launch 5-arm Wave C (3,000-step Tier-2) Clean Pure-Track Presto V9 + Streamlined C5 on Modal H100! (#223)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

EXP_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = EXP_DIR.parents[1]
RUNPLZ = "/Users/iskander/code/shared-virtual-env/bin/runplz"

# Frozen 100% Pure Wet-Lab Wave C Contract (#223, 3,000 steps):
# - Wave A zero-leakage decoys (mirrored parent missingness + matched flank_dropout_p=0.25)
# - Wave B occupancy_weighted_pocket_energy (NO retired frozen_steric_free_energy!)
# - binding_groove (87aa) + disjoint 13-slot TCR/KIR recognition rim
# - NO topology_gated_stab_offset, NO topology_split_presentation, NO lean encoder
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
    "3000",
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

# Proven T3 + T4 pure binding winners ONLY (zero retired steric or stability-inversion flags)
BINDING_SYNTH_ARGS: list[str] = [
    "--split-affinity-by-class",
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

DEFAULT_SCHED_ARGS: list[str] = [
    "--lr",
    "4.5e-4",
    "--wsd-decay-frac",
    "0.25",
    "--tcell-mod-l2-weight",
    "0.02",
]

STABILIZED_SCHED_ARGS: list[str] = [
    "--lr",
    "3.5e-4",
    "--wsd-decay-frac",
    "0.35",
    "--tcell-mod-l2-weight",
    "0.03",
]

ARMS: dict[str, tuple[str, list[str]]] = {
    "C1": (
        "C1_clean_anchor_3k_s42",
        DEFAULT_SCHED_ARGS,
    ),
    "C2": (
        "C2_ic50ii_open_bilinear_3k_s42",
        [*DEFAULT_SCHED_ARGS, *BINDING_SYNTH_ARGS],
    ),
    "C3": (
        "C3_gentle_lr_tcell_3k_s42",
        [*STABILIZED_SCHED_ARGS, *BINDING_SYNTH_ARGS],
    ),
    "C4": (
        "C4_enzyme_contrast_3k_s42",
        [*STABILIZED_SCHED_ARGS, *BINDING_SYNTH_ARGS, "--enzyme-contrast-weight", "0.15"],
    ),
    "C5": (
        "C5_streamlined_surface_3k_s42",
        [*STABILIZED_SCHED_ARGS, *BINDING_SYNTH_ARGS, "--use-streamlined-groove-surface"],
    ),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", type=str, default="C1,C2,C3,C4,C5")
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
        p = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, text=True)
        if p.returncode != 0:
            print(f"[launch] ERROR launching {key} (rc={p.returncode})", file=sys.stderr)
            raise SystemExit(p.returncode)


if __name__ == "__main__":
    main()
