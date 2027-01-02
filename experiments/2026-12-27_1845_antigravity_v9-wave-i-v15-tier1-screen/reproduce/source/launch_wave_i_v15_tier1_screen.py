"""Tier-1 Single-Factor Screen Launcher for Wave I (`I0`-`I12`) on Standalone Hitlist v15.

Launches 13 strictly single-factor arms (`I0` frozen Anchor + 12 single-factor ablations)
on rebuilt `SCHEMA_VERSION = 6` Hitlist `v15` (`2026-12-27_hitlist-v15-open-release`,
zero legacy `v14b` supplement, sealed canonical `TEST` with `test_accessed=False`) for
`1,000` steps x `bs=1024` (`eval_every=250`, full WSD cooldown `decay=0.30`) on Modal `H100!`:

  - `I0`  Anchor: `G1` (`sliding_softpocket_fixed`, `13.85M`), standalone `v15`, fast-HNM (`pf=24`)
  - `I1`  `G3` (`pairformer_monotone_dp`, `18.2M`)
  - `I2`  `G0` (`sliding_softpocket`, `12.2M`)
  - `I3`  `L_15M` (`~30M` scale-up on `G1`)
  - `I4`  Shared peptide `SequenceEncoder` (`dedicated_ms_encoder=False`, Axis-A preview)
  - `I5`  Mechanistic Class-I ERAP1/ERAP2 module (`--use-mechanistic-erap-module`, `#280`)
  - `I6`  Source RNA expression (`--use-source-expression`, `v15/expression.parquet`)
  - `I7`  `#243` Indirect Elution & Bulk MS Intensity objectives
  - `I8`  `#278` Indirect In-Vitro Processing objectives (c20S/i20S/ERAP/IRAP)
  - `I9`  `#278` Indirect Yeast Display Binding objectives (780k rows, cross-allele 2x2 DD)
  - `I10` `#278` Indirect NK Library objectives (NKG2A vs. NKG2C 2x2 DD)
  - `I11` `2x` TCR InfoNCE weight (`0.30` vs. `0.15` on `198k` full V-domain TCRs)
  - `I12` Wide multi-scale dilated flank conv (`--wide-flank-conv`, full `±12 aa` flanks)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

DEFAULT_EXP_DIR = "experiments/2026-12-27_1845_antigravity_v9-wave-i-v15-tier1-screen"
DEFAULT_V15_VOL_DIR = "2026-12-27_hitlist-v15-open-release"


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


def _remove_flag(cmd: list[str], flag: str) -> None:
    while flag in cmd:
        idx = cmd.index(flag)
        del cmd[idx]


COMMON_WAVE_I_ARGS: list[str] = [
    "--size-preset",
    "M_5.3M",
    "--arch-variant",
    "v8_sliding_softpocket_fixed__add_proj",
    "--steps",
    "1000",
    "--batch-size",
    "1024",
    "--warmup-steps",
    "100",
    "--lr",
    "4.0e-4",
    "--eval-every-steps",
    "250",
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
    "--class1-quant-stratify-power",
    "0.80",
    "--scale-aux-with-batch-size",
    "--use-untyped-elution-ms",
    "--use-multipass-recipe",
    "--k-uniform-decoys",
    "4",
    "--k-uniform-final-decoys",
    "4",
    "--hard-decoy-shared-bank-size",
    "128",
    "--hard-decoy-prefilter-topk",
    "24",
    "--hard-decoy-every-k-steps",
    "1",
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
    "--enzyme-contrast-weight",
    "0.10",
    "--tcr-infonce-weight",
    "0.15",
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
    "0.30",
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

# Each arm: (run_name, add_or_override_args, remove_flags)
WAVE_I_ARMS: dict[str, tuple[str, list[str], list[str]]] = {
    "I0": ("I0_anchor_G1_v15_1k_bs1024_s42", [], []),
    "I1": (
        "I1_arch_G3_pairformer_v15_1k_bs1024_s42",
        [
            "--arch-variant",
            "v8_pairformer_monotone_dp__add_proj",
            "--pairformer-d-pair",
            "32",
            "--pairformer-n-layers",
            "3",
        ],
        [],
    ),
    "I2": (
        "I2_arch_G0_sliding_v15_1k_bs1024_s42",
        ["--arch-variant", "v8_sliding_softpocket__add_proj"],
        [],
    ),
    "I3": (
        "I3_scale_L15M_G1_v15_1k_bs1024_s42",
        ["--size-preset", "L_15M"],
        [],
    ),
    "I4": (
        "I4_shared_enc_G1_v15_1k_bs1024_s42",
        [],
        ["--dedicated-ms-encoder"],
    ),
    "I5": (
        "I5_mech_erap_G1_v15_1k_bs1024_s42",
        ["--use-mechanistic-erap-module"],
        [],
    ),
    "I6": (
        "I6_src_expr_G1_v15_1k_bs1024_s42",
        ["--use-source-expression"],
        [],
    ),
    "I7": (
        "I7_ind_ms_243_G1_v15_1k_bs1024_s42",
        [
            "--indirect-ms-offset-tobit-weight",
            "0.10",
            "--indirect-ms-bulk-same-protein-weight",
            "0.10",
            "--indirect-ms-mhc-same-protein-weight",
            "0.10",
            "--indirect-ms-double-diff-weight",
            "0.15",
            "--indirect-ms-asymmetric-lod-weight",
            "0.10",
        ],
        [],
    ),
    "I8": (
        "I8_ind_proc_278_G1_v15_1k_bs1024_s42",
        [
            "--indirect-proc-same-substrate-weight",
            "0.12",
            "--indirect-proc-rank-gauss-weight",
            "0.08",
            "--indirect-proc-double-diff-weight",
            "0.15",
        ],
        [],
    ),
    "I9": (
        "I9_ind_yeast_278_G1_v15_1k_bs1024_s42",
        [
            "--indirect-yeast-offset-weight",
            "0.08",
            "--indirect-yeast-rank-weight",
            "0.08",
            "--indirect-yeast-rank-gauss-weight",
            "0.08",
            "--indirect-yeast-double-diff-weight",
            "0.12",
        ],
        [],
    ),
    "I10": (
        "I10_ind_nk_278_G1_v15_1k_bs1024_s42",
        [
            "--indirect-nk-rank-weight",
            "0.10",
            "--indirect-nk-rank-gauss-weight",
            "0.08",
            "--indirect-nk-double-diff-weight",
            "0.15",
        ],
        [],
    ),
    "I11": (
        "I11_tcr_2x_G1_v15_1k_bs1024_s42",
        ["--tcr-infonce-weight", "0.30"],
        [],
    ),
    "I12": (
        "I12_wide_flank_G1_v15_1k_bs1024_s42",
        ["--wide-flank-conv"],
        [],
    ),
}


def build_wave_i_arm_command(
    arm: str,
    *,
    hitlist_export_dir: str = DEFAULT_V15_VOL_DIR,
    steps_override: int = 0,
    batch_size_override: int = 0,
    exp_dir: str | Path | None = DEFAULT_EXP_DIR,
    requested_gpu: str = "H100!",
) -> list[str]:
    if arm not in WAVE_I_ARMS:
        raise KeyError(f"Unknown Wave I arm {arm!r}; choose from {list(WAVE_I_ARMS)}")
    run_name, arm_args, rm_flags = WAVE_I_ARMS[arm]
    out_dir = (
        Path(exp_dir) / "results" / run_name
        if exp_dir is not None and str(exp_dir).strip()
        else Path("modal_runs/wave_i") / run_name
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
    cmd.extend(["scripts/runplz_presto_v6.py", "--run-name", run_name, *COMMON_WAVE_I_ARGS])
    for rf in rm_flags:
        _remove_flag(cmd, rf)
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
    if int(steps_override) > 0:
        _set_flag(cmd, "--steps", str(int(steps_override)))
    if int(batch_size_override) > 0:
        _set_flag(cmd, "--batch-size", str(int(batch_size_override)))
    return cmd


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--arms",
        default=",".join(WAVE_I_ARMS.keys()),
        help="Comma-separated Wave I arms to print or launch (default: all I0..I12).",
    )
    ap.add_argument(
        "--hitlist-export-dir",
        default=DEFAULT_V15_VOL_DIR,
        help="Standalone Hitlist v2 release directory on Modal Volume.",
    )
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--exp-dir", default=DEFAULT_EXP_DIR)
    ap.add_argument("--max-workers", type=int, default=4, help="Parallel submissions after arm 0.")
    ap.add_argument("--launch", action="store_true", help="Actually invoke Modal detached runs.")
    args = ap.parse_args(argv)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    env = dict(os.environ)
    env.setdefault("PRESTO_MODAL_GPU", "H100!")
    env.setdefault("PRESTO_GPU", "H100!")
    env.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

    commands: dict[str, list[str]] = {}
    for arm in arms:
        cmd = build_wave_i_arm_command(
            arm,
            hitlist_export_dir=args.hitlist_export_dir,
            steps_override=args.steps,
            batch_size_override=args.batch_size,
            exp_dir=args.exp_dir or None,
            requested_gpu=env["PRESTO_MODAL_GPU"],
        )
        commands[arm] = cmd
        print(f"[{arm}] PRESTO_MODAL_GPU={env['PRESTO_MODAL_GPU']} {shlex.join(cmd)}")

    git_sha = ""
    git_dirty = False
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        git_dirty = bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        )
    except Exception:
        pass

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
                    "git_commit": git_sha,
                    "git_dirty": git_dirty,
                    "hitlist_export_dir": args.hitlist_export_dir,
                    "supplement_corpus_dir": "",
                    "schema_version": 6,
                    "steps": int(args.steps) if int(args.steps) > 0 else 1000,
                    "batch_size": int(args.batch_size) if int(args.batch_size) > 0 else 1024,
                    "eval_every_steps": 250,
                    "test_accessed": False,
                    "arms": {a: shlex.join(c) for a, c in commands.items()},
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    if not args.launch:
        print("\nDry run complete (pass --launch to submit detached Modal H100! runs).")
        return 0

    def _submit_one(arm_k: str, cmd_k: list[str]) -> tuple[str, dict[str, str]]:
        print(f"\n>>> Launching {arm_k} on Modal ({env['PRESTO_MODAL_GPU']})...", flush=True)
        proc = subprocess.run(cmd_k, env=env, check=True, text=True, capture_output=True)
        if proc.stdout:
            print(f"[{arm_k}] {proc.stdout.strip().splitlines()[-1]}", flush=True)
        app_id = ""
        for line in (proc.stdout + "\n" + proc.stderr).splitlines():
            for tok in line.split():
                if tok.startswith("ap-") and len(tok) >= 12:
                    app_id = tok.rstrip(".,;:)")
                    break
            if app_id:
                break
        return arm_k, {"run_name": WAVE_I_ARMS[arm_k][0], "app_id": app_id}

    launched_records: dict[str, dict[str, str]] = {}
    arm_items = list(commands.items())
    if arm_items:
        # Submit first arm sequentially to prime the Modal image cache, then parallelize rest.
        first_arm, first_cmd = arm_items[0]
        k0, rec0 = _submit_one(first_arm, first_cmd)
        launched_records[k0] = rec0
        rest = arm_items[1:]
        if rest:
            workers = max(1, min(int(args.max_workers), len(rest)))
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_submit_one, ak, ck) for ak, ck in rest]
                for fut in futs:
                    ak, rec = fut.result()
                    launched_records[ak] = rec
    if args.exp_dir:
        lj_path = Path(args.exp_dir) / "reproduce" / "launch.json"
        if lj_path.is_file():
            lj = json.loads(lj_path.read_text(encoding="utf-8"))
            existing = dict(lj.get("launched_apps") or {})
            existing.update(launched_records)
            lj["launched_apps"] = existing
            lj_path.write_text(json.dumps(lj, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
