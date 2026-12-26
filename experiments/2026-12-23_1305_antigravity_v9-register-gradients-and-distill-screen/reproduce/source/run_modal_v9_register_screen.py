"""Launch strict single-factor Presto V9 Register, Tier & Q5-Rim Screen on Modal H100!."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

EXP_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = EXP_DIR.parents[1]
RUNPLZ = "/Users/iskander/code/shared-virtual-env/bin/runplz"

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
    "R0": ("R0_reg_anchor_s42", ["--groove-grid-mode", "imgt_core72"]),
    "R1": (
        "R1_boltz_unbounded_s42",
        [
            "--groove-grid-mode",
            "imgt_core72",
            "--coupled-boltzmann-kd",
            "--boltzmann-kd-residual-bound",
            "0.0",
        ],
    ),
    "R2": (
        "R2_nested_reg_kl_s42",
        [
            "--groove-grid-mode",
            "imgt_core72",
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
        ],
    ),
    "R3": (
        "R3_boltz_binder_ent_s42",
        [
            "--groove-grid-mode",
            "imgt_core72",
            "--coupled-boltzmann-kd",
            "--boltzmann-kd-residual-bound",
            "0.0",
            "--binder-reg-entropy-weight",
            "0.03",
        ],
    ),
    "R4": (
        "R4_distill_netmhc_s42",
        [
            "--groove-grid-mode",
            "imgt_core72",
            "--coupled-boltzmann-kd",
            "--boltzmann-kd-residual-bound",
            "0.0",
            "--enable-teacher-heads",
            "--teacher-distill-shard",
            "2026-12-20_presto-v13-unified/teacher_distill_netmhc_v13.parquet",
            "--teacher-distill-weight",
            "0.25",
            "--teacher-distill-schedule",
            "cosine_decay",
            "--teacher-distill-batch-size",
            "64",
            "--teacher-ba-weight",
            "1.0",
            "--teacher-el-weight",
            "1.0",
            "--teacher-core-weight",
            "1.0",
            "--teacher-names-csv",
            "netmhcpan_4_2,netmhciipan_4_3",
        ],
    ),
    "R5": (
        "R5_synth_R1_R2_s42",
        [
            "--groove-grid-mode",
            "imgt_core72",
            "--coupled-boltzmann-kd",
            "--boltzmann-kd-residual-bound",
            "0.0",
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
        ],
    ),
    "R6": (
        "R6_binding_groove87_s42",
        [
            "--groove-grid-mode",
            "binding_groove",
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
        ],
    ),
    "R7": (
        "R7_bg87_q5rim13_s42",
        [
            "--groove-grid-mode",
            "binding_groove",
            "--q5-tcr-kir-rim",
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
        ],
    ),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", type=str, default="R0,R1,R2,R3,R4")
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
