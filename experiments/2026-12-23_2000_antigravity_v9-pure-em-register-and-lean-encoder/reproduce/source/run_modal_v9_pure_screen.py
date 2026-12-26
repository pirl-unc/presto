"""Launch strict single-factor Presto V9 Pure-Track EM-Boltzmann & Lean-Encoder Screen on Modal H100!."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

EXP_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = EXP_DIR.parents[1]
RUNPLZ = "/Users/iskander/code/shared-virtual-env/bin/runplz"

# Frozen 100% identical to R0-R7 COMMON_ARGS + R2 wet-lab register anchoring + fixed EM Boltzmann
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
    "--boltzmann-em-energy",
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
    "1500",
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

ARMS: dict[str, tuple[str, list[str]]] = {
    "P1": (
        "P1_em_boltz_core72_s42",
        ["--groove-grid-mode", "groove_core"],
    ),
    "P2": (
        "P2_em_boltz_pinned_ent_s42",
        [
            "--groove-grid-mode",
            "groove_core",
            "--binder-reg-entropy-weight",
            "0.025",
            "--binder-reg-entropy-start-frac",
            "0.35",
        ],
    ),
    "P3": (
        "P3_em_boltz_bg87_rim13_s42",
        [
            "--groove-grid-mode",
            "binding_groove",
            "--q5-tcr-kir-rim",
        ],
    ),
    "P4": (
        "P4_lean_encoder_bg87_s42",
        [
            "--groove-grid-mode",
            "binding_groove",
            "--q5-tcr-kir-rim",
            "--use-lean-aligned-encoder",
        ],
    ),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", type=str, default="P1,P2,P3,P4")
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
