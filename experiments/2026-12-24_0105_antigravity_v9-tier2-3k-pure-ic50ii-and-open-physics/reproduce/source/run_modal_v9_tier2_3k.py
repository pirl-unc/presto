"""Launch 4-arm Tier-2 Detailed (3,000 steps) Presto V9 Pure-Track Synthesis on Modal H100!."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

EXP_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = EXP_DIR.parents[1]
RUNPLZ = "/Users/iskander/code/shared-virtual-env/bin/runplz"

# Frozen 100% Pure Wet-Lab Tier-2 Contract (3,000 steps, accelerated H100! engine 192d541f+)
COMMON_ARGS: list[str] = [
    "--size-preset",
    "M_5.3M",
    "--arch-variant",
    "v8_sliding_softpocket__add_proj",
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
    "--coupled-boltzmann-kd",
    "--boltzmann-kd-residual-bound",
    "0.0",
    "--boltzmann-detached-geom",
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
    "--lr",
    "4.5e-4",
    "--lr-schedule",
    "wsd",
    "--wsd-decay-frac",
    "0.25",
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
    "--tcell-mod-l2-weight",
    "0.02",
    "--pres-residual-l2-weight",
    "0.02",
    "--pres-wt-delta-bound",
    "1.5",
    "--groove-topology-dropout-p",
    "0.15",
    "--init-structural-priors",
    "--auto-resume",
]

T3_GRADFLOW_ARGS: list[str] = [
    "--groove-grid-mode",
    "binding_groove",
    "--q5-tcr-kir-rim",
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
]

ARMS: dict[str, tuple[str, list[str]]] = {
    "T1": (
        "T1_pure_core72_detgeom_3k_s42",
        ["--groove-grid-mode", "groove_core"],
    ),
    "T2": (
        "T2_pure_bg87_rim13_detgeom_3k_s42",
        ["--groove-grid-mode", "binding_groove", "--q5-tcr-kir-rim"],
    ),
    "T3": (
        "T3_ic50ii_gradflow_allelediff_3k_s42",
        T3_GRADFLOW_ARGS,
    ),
    "T4": (
        "T4_full_synth_open_physics_3k_s42",
        [
            *T3_GRADFLOW_ARGS,
            "--direct-bilinear-rank",
            "32",
            "--openness-gated-direct-bilinear",
            "--topology-split-presentation",
            "--topology-gated-stab-offset",
        ],
    ),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", type=str, default="T1,T2,T3,T4")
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
