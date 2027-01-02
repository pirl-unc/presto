"""Launch 4-arm Wave F (v14 4-Winner Hero Synthesis, Uncapped Cyclic Full-Data Engine & L_15M Scaling) on Modal H100! (#223)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

EXP_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = EXP_DIR.parents[1]
RUNPLZ = "/Users/iskander/code/shared-virtual-env/bin/runplz"

# Frozen 100% Pure Wet-Lab Wave F 4-Winner Hero Contract (#223, Hitlist v14 / 2.205.0):
# Synthesizes all 4 statistically proven Wave E winners for the first time:
#   1. D3 simpler binding (tobit=0.50, direct_bilinear_rank=16, qdiff=0.20, NO open-gate bilinear)
#   2. aff_fluor_open_bound=0.50 (restoring E1's 76.3% IC50 II, +3.6 to +5.4 pp* over 0.15)
#   3. recog_supply_anchor ONLY (NO TCR-core MLP -> locking E3's 97.3% CD8+ & 101.5% CD4+)
#   4. Unified FAMO + Gentle WSD (decay=0.35, tcell_mod_l2=0.03)
COMMON_HERO_ARGS: list[str] = [
    "--arch-variant",
    "v8_sliding_softpocket__add_proj",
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
    "--eval-every-steps",
    "500",
    "--seed",
    "42",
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

ARMS: dict[str, tuple[str, list[str]]] = {
    # 1. Pure 4-winner synthesis at exact Wave E compute (3k x bs=512, v8_max_1200k)
    "F1": (
        "F1_v14_hero_synth_3k_s42",
        [
            "--size-preset",
            "M_5.3M",
            "--steps",
            "3000",
            "--batch-size",
            "512",
            "--warmup-steps",
            "100",
            "--lr",
            "3.5e-4",
            "--pool-cap-mode",
            "v8_max_1200k",
        ],
    ),
    # 2. Exact 1-factor data-engine upgrade: uncapped 100% v14 corpus + cyclic without-replacement decks
    "F2": (
        "F2_v14_hero_uncapped_cyclic_3k_s42",
        [
            "--size-preset",
            "M_5.3M",
            "--steps",
            "3000",
            "--batch-size",
            "512",
            "--warmup-steps",
            "100",
            "--lr",
            "3.5e-4",
            "--pool-cap-mode",
            "uncapped",
            "--cyclic-epoch-sampling",
        ],
    ),
    # 3. Tier-3 Full-Data Hero (M_5.3M): 6k x bs=1024 (2x aux scale) -> 4x total examples, 100% unique peptides
    "F3": (
        "F3_v14_hero_fulldata_6k_bs1024_s42",
        [
            "--size-preset",
            "M_5.3M",
            "--steps",
            "6000",
            "--batch-size",
            "1024",
            "--warmup-steps",
            "150",
            "--lr",
            "4.2e-4",
            "--pool-cap-mode",
            "uncapped",
            "--cyclic-epoch-sampling",
            "--scale-aux-with-batch-size",
        ],
    ),
    # 4. Tier-3 Full-Data Capacity Hero (L_15M ~30.5M params): 6k x bs=1024 (2x aux scale)
    "F4": (
        "F4_v14_hero_L15M_fulldata_6k_bs1024_s42",
        [
            "--size-preset",
            "L_15M",
            "--steps",
            "6000",
            "--batch-size",
            "1024",
            "--warmup-steps",
            "150",
            "--lr",
            "3.5e-4",
            "--pool-cap-mode",
            "uncapped",
            "--cyclic-epoch-sampling",
            "--scale-aux-with-batch-size",
        ],
    ),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", type=str, default="F1,F2,F3,F4")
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
            *COMMON_HERO_ARGS,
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
