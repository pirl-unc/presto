"""Launch 6-arm Wave E (3,000-step v14 D2/D3/D5 Trait Decomposition & Synthesis) on Modal H100! (#223)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

EXP_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = EXP_DIR.parents[1]
RUNPLZ = "/Users/iskander/code/shared-virtual-env/bin/runplz"

# Frozen 100% Pure Wet-Lab Wave E Contract (#223, 3,000 steps per arm on Hitlist v14):
# Drops Wave D losers (D1, D4) and runs a clean 2x2 + 2 factorial decomposition & synthesis
# across our three Pareto champions (D2, D3, D5) on the upgraded v14 unified corpus.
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
    "--lr",
    "3.5e-4",
    "--wsd-decay-frac",
    "0.35",
    "--tcell-mod-l2-weight",
    "0.03",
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
    "2026-12-25_presto-v14-unified",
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

D2_BINDING: list[str] = [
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

D3_BINDING: list[str] = [
    "--quant-allele-diff-weight",
    "0.20",
    "--quant-allele-diff-pairs-i",
    "12",
    "--quant-allele-diff-pairs-ii",
    "24",
    "--quant-allele-diff-hard-frac",
    "0.65",
    "--aff-fluor-open-bound",
    "0.15",
]

D5_FIXED_RECOG: list[str] = [
    "--recog-supply-anchor",
    "--recog-peptide-tcr-surface",
    "--recog-pep-surface-bound",
    "0.5",
    "--enzyme-contrast-weight",
    "0.15",
]

ARMS: dict[str, tuple[str, list[str]]] = {
    # 1. Exact D2 anchor on v14 (measures pure v14 vs v13 data gain)
    "E1": (
        "E1_v14_d2_anchor_3k_s42",
        [*D2_BINDING, "--aff-fluor-open-bound", "0.5"],
    ),
    # 2. Exact D3 simpler binding at matched gentle WSD (disentangles D3 vs D2 binding)
    "E2": (
        "E2_v14_d3_binding_3k_s42",
        [*D3_BINDING],
    ),
    # 3. E1 + tight open fluor bound (D3) + recog_supply_anchor ONLY (isolates supply anchor)
    "E3": (
        "E3_v14_d2_supply_only_3k_s42",
        [*D2_BINDING, "--aff-fluor-open-bound", "0.15", "--recog-supply-anchor"],
    ),
    # 4. E3 + bounded TCR core (0.5 + L2) + enzyme=0.15 (D2 + D3_fluor + D5_fixed synthesis)
    "E4": (
        "E4_v14_d2_d5_fixed_synth_3k_s42",
        [*D2_BINDING, "--aff-fluor-open-bound", "0.15", *D5_FIXED_RECOG],
    ),
    # 5. E4 + split_affinity_by_class (tests D5 split FAMO vs D2 unified FAMO on v14)
    "E5": (
        "E5_v14_d5_split_famo_3k_s42",
        [
            *D2_BINDING,
            "--aff-fluor-open-bound",
            "0.15",
            "--split-affinity-by-class",
            *D5_FIXED_RECOG,
        ],
    ),
    # 6. D3 simpler binding + D5 fixed recog (full D3 + D5 synthesis; completes 2x2)
    "E6": (
        "E6_v14_d3_d5_synth_3k_s42",
        [*D3_BINDING, *D5_FIXED_RECOG],
    ),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", type=str, default="E1,E2,E3,E4,E5,E6")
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
