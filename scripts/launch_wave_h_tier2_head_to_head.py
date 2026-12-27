"""Prepared (NOT auto-launched) Tier-2 Head-to-Head launcher for Wave H (`H0`-`H2`) (#235, #236).

Compares the two Wave G finalists (`G1` vs `G3`) at Tier-2 scale (`5,000` steps x `bs=2048` on
Modal `H100!`, `test_accessed=False`) on Hitlist `2.210.0` native 4-table `training_export`
(with optional `--supplement-corpus-dir` overlay for qualitative binding / paired TCR / 4-enzyme
bulk digests until `pirl-unc/hitlist#1733` lands):

  - `H0_parity`: 1-factor fast-HNM accuracy-parity check (`G3` @ `1,500 x bs=1024`,
    `--hard-decoy-shared-bank-size 32 --hard-decoy-every-k-steps 4 --use-torch-compile`).
  - `H1_G1_tier2`: `G1` (`sliding_softpocket_fixed`, `5,000 x bs=2048`,
    `--class1-quant-stratify-power 0.80`, `--use-torch-compile`).
  - `H2_G3_tier2`: `G3` (`pairformer_monotone_dp`, `5,000 x bs=2048`, exact single-factor
    match to `H1_G1_tier2`).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


def _resolve_runplz() -> str:
    found = shutil.which("runplz")
    if found:
        return found
    candidate = Path(sys.executable).resolve().parent / "runplz"
    return str(candidate) if candidate.is_file() else "runplz"


def _set_flag(cmd: list[str], flag: str, value: str) -> None:
    if flag in cmd:
        idx = cmd.index(flag)
        if idx + 1 < len(cmd):
            cmd[idx + 1] = value
            return
    cmd.extend([flag, value])


COMMON_WAVE_H_ARGS: list[str] = [
    "--size-preset",
    "M_5.3M",
    "--warmup-steps",
    "150",
    "--lr",
    "4.0e-4",
    "--eval-every-steps",
    "500",
    "--seed",
    "42",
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
    "--use-torch-compile",
    "--auto-resume",
]

WAVE_H_ARMS: dict[str, tuple[str, list[str]]] = {
    "H0": (
        "H0b_parity_G3_lenbucket_pf24_1500_bs1024_s42",
        [
            "--steps",
            "1500",
            "--batch-size",
            "1024",
            "--class1-quant-stratify-power",
            "0.70",
            "--arch-variant",
            "v8_pairformer_monotone_dp__add_proj",
            "--pairformer-d-pair",
            "32",
            "--pairformer-n-layers",
            "3",
            "--hard-decoy-shared-bank-size",
            "128",
            "--hard-decoy-prefilter-topk",
            "24",
            "--hard-decoy-every-k-steps",
            "1",
        ],
    ),
    "H1": (
        "H1_tier2_G1_sliding_fixed_5000_bs2048_s42",
        [
            "--steps",
            "5000",
            "--batch-size",
            "2048",
            "--class1-quant-stratify-power",
            "0.80",
            "--arch-variant",
            "v8_sliding_softpocket_fixed__add_proj",
        ],
    ),
    "H2": (
        "H2_tier2_G3_pairformer_dp_5000_bs2048_s42",
        [
            "--steps",
            "5000",
            "--batch-size",
            "2048",
            "--class1-quant-stratify-power",
            "0.80",
            "--arch-variant",
            "v8_pairformer_monotone_dp__add_proj",
            "--pairformer-d-pair",
            "32",
            "--pairformer-n-layers",
            "3",
        ],
    ),
    "H3": (
        "H3_tier2_G3_L15M_pairformer_dp_5000_bs2048_s42",
        [
            "--size-preset",
            "L_15M",
            "--steps",
            "5000",
            "--batch-size",
            "2048",
            "--class1-quant-stratify-power",
            "0.80",
            "--arch-variant",
            "v8_pairformer_monotone_dp__add_proj",
            "--pairformer-d-pair",
            "32",
            "--pairformer-n-layers",
            "3",
        ],
    ),
}


def build_wave_h_arm_command(
    arm: str,
    *,
    hitlist_export_dir: str = "",
    supplement_corpus_dir: str = "",
    unified_corpus_dir: str = "",
    protected_embargo_file: str = "",
    enable_fast_hnm: bool = True,
    steps_override: int = 0,
    batch_size_override: int = 0,
    exp_dir: str | Path | None = None,
    requested_gpu: str = "H100!",
) -> list[str]:
    if arm not in WAVE_H_ARMS:
        raise KeyError(f"Unknown Wave H arm {arm!r}; choose from {sorted(WAVE_H_ARMS)}")
    run_name, arm_args = WAVE_H_ARMS[arm]
    out_dir = (
        Path(exp_dir) / "results" / run_name
        if exp_dir is not None and str(exp_dir).strip()
        else Path("modal_runs/wave_h") / run_name
    )
    cmd = [
        _resolve_runplz(),
        "modal",
        "--detach",
        "--gpu",
        str(requested_gpu),
        "--outputs-dir",
        str(out_dir),
    ]
    if exp_dir is not None and str(exp_dir).strip():
        cmd.extend(["--log-file", str(Path(exp_dir) / "logs" / f"{arm}_{run_name}.log")])
    cmd.extend(["scripts/runplz_presto_v6.py", "--run-name", run_name, *COMMON_WAVE_H_ARGS])
    i = 0
    while i < len(arm_args):
        tok = arm_args[i]
        if tok.startswith("--") and i + 1 < len(arm_args) and not arm_args[i + 1].startswith("--"):
            _set_flag(cmd, tok, arm_args[i + 1])
            i += 2
        else:
            cmd.append(tok)
            i += 1
    if hitlist_export_dir:
        cmd.extend(["--hitlist-export-dir", hitlist_export_dir])
        if supplement_corpus_dir:
            cmd.extend(["--supplement-corpus-dir", supplement_corpus_dir])
        if protected_embargo_file:
            cmd.extend(["--protected-embargo-file", protected_embargo_file])
    elif unified_corpus_dir:
        cmd.extend(["--unified-corpus-dir", unified_corpus_dir])
    if enable_fast_hnm and arm in ("H1", "H2", "H3"):
        _set_flag(cmd, "--hard-decoy-shared-bank-size", "128")
        _set_flag(cmd, "--hard-decoy-prefilter-topk", "24")
        _set_flag(cmd, "--hard-decoy-every-k-steps", "1")
    if int(steps_override) > 0:
        _set_flag(cmd, "--steps", str(int(steps_override)))
    if int(batch_size_override) > 0:
        _set_flag(cmd, "--batch-size", str(int(batch_size_override)))
    return cmd


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--arms",
        default="H0,H1,H2,H3",
        help="Comma-separated Wave H arms to print or launch (H0,H1,H2,H3).",
    )
    ap.add_argument(
        "--hitlist-export-dir",
        default="2026-12-26_hitlist-2211-training-export",
        help="Hitlist 2.211+ 4-table export path (Modal Volume prefix or local dir).",
    )
    ap.add_argument(
        "--supplement-corpus-dir",
        default="2026-12-25_presto-v14b-uncapped",
        help="Optional supplement corpus dir for qualitative binding / paired TCR / 4-enzyme bulk.",
    )
    ap.add_argument(
        "--unified-corpus-dir",
        default="",
        help="Alternative unified shard directory (used only when --hitlist-export-dir is empty).",
    )
    ap.add_argument("--protected-embargo-file", default="")
    ap.add_argument("--no-fast-hnm", action="store_true")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--exp-dir", default="")
    ap.add_argument("--launch", action="store_true", help="Actually invoke Modal detached runs.")
    args = ap.parse_args(argv)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    env = dict(os.environ)
    env.setdefault("PRESTO_MODAL_GPU", "H100!")
    env.setdefault("PRESTO_GPU", "H100!")
    env.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

    commands: dict[str, list[str]] = {}
    for arm in arms:
        cmd = build_wave_h_arm_command(
            arm,
            hitlist_export_dir=args.hitlist_export_dir,
            supplement_corpus_dir=args.supplement_corpus_dir,
            unified_corpus_dir=args.unified_corpus_dir,
            protected_embargo_file=args.protected_embargo_file,
            enable_fast_hnm=not args.no_fast_hnm,
            steps_override=args.steps,
            batch_size_override=args.batch_size,
            exp_dir=args.exp_dir or None,
            requested_gpu=env["PRESTO_MODAL_GPU"],
        )
        commands[arm] = cmd
        print(f"[{arm}] PRESTO_MODAL_GPU={env['PRESTO_MODAL_GPU']} {shlex.join(cmd)}")

    if args.exp_dir:
        exp_p = Path(args.exp_dir)
        rep = exp_p / "reproduce"
        (rep / "source").mkdir(parents=True, exist_ok=True)
        (exp_p / "logs").mkdir(parents=True, exist_ok=True)
        (exp_p / "results").mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(__file__), rep / "source" / Path(__file__).name)
        lines = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f"export PRESTO_MODAL_GPU={shlex.quote(env['PRESTO_MODAL_GPU'])}",
            f"export PRESTO_GPU={shlex.quote(env['PRESTO_GPU'])}",
            f"export MODAL_IMAGE_BUILDER_VERSION={shlex.quote(env['MODAL_IMAGE_BUILDER_VERSION'])}",
            "",
        ]
        for arm, cmd in commands.items():
            lines.append(f"# {arm}")
            lines.append(shlex.join(cmd))
        (rep / "launch.sh").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (rep / "launch.json").write_text(
            json.dumps(
                {
                    "requested_gpu": env["PRESTO_MODAL_GPU"],
                    "arms": {a: shlex.join(c) for a, c in commands.items()},
                    "hitlist_export_dir": args.hitlist_export_dir,
                    "supplement_corpus_dir": args.supplement_corpus_dir,
                    "unified_corpus_dir": args.unified_corpus_dir,
                    "enable_fast_hnm": not args.no_fast_hnm,
                    "test_accessed": False,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    if not args.launch:
        print("\nDry run complete (pass --launch to submit detached Modal H100! runs).")
        return 0

    for arm, cmd in commands.items():
        print(f"\n>>> Launching {arm} on Modal ({env['PRESTO_MODAL_GPU']})...", flush=True)
        subprocess.run(cmd, env=env, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
