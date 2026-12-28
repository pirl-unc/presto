"""Wave J Tier-1 Single-Factor Comparative Screen Launcher (`J0`-`J7`) on Hitlist v16.

Launches 8 strictly controlled arms on standalone `SCHEMA_VERSION = 8` Hitlist `v16`
(`2026-12-28_hitlist-v16-open-release`, zero legacy supplement, sealed canonical `TEST` with
`test_accessed = False`) on Modal `H100!`:

  - `J0`  Control (`10:1` legacy OTF + `hnm_every=4`, `bs=2048 x 2,000`) — direct `10:1` vs `50:1`
  - `J1`  Anchor (`50:1` Async Shared-Bank + Zero-Pass Replay, `42` fresh + `8` hard, `500` sets)
  - `J2`  `64:1` Shared-Bank depth (`54` fresh + `10` hard, `bank=70`) — single factor vs `J1`
  - `J3`  Conformer depthwise conv `k=3` (`--conformer-kernel-size 3`) — single factor vs `J1`
  - `J4`  Conformer depthwise conv `k=5` (`--conformer-kernel-size 5`) — single factor vs `J1`
  - `J5`  `L_15M` (`~33.5M` shared trunk scaling) — single factor vs `J1`
  - `J6`  Proven Wave-I bio winners (`I5` ERAP `#280` + `I6` RNA expr + `I10` `#278` NK) on `J1`
  - `J7`  Full `1.00` Class I epoch (`bs=4096 x 2,548`, `lr=8.0e-4`, `pms=2048`) on `J1`
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import inspect
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

DEFAULT_EXP_DIR = "experiments/2026-12-28_0520_antigravity_v9-wave-j-v16-tier1-screen"
DEFAULT_V16_VOL_DIR = "2026-12-28_hitlist-v16-open-release"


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
        # Also drop following value token if flag is a key-value flag
        if idx + 1 < len(cmd) and not cmd[idx + 1].startswith("--"):
            del cmd[idx : idx + 2]
        else:
            del cmd[idx]


COMMON_WAVE_J_ARGS: list[str] = [
    "--size-preset",
    "M_5.3M",
    "--arch-variant",
    "v8_sliding_softpocket_fixed__add_proj",
    "--steps",
    "2000",
    "--batch-size",
    "2048",
    "--warmup-steps",
    "150",
    "--lr",
    "5.6e-4",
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
    "--class1-quant-stratify-power",
    "0.80",
    "--scale-aux-with-batch-size",
    "--use-untyped-elution-ms",
    "--use-multipass-recipe",
    "--k-uniform-decoys",
    "6",
    "--k-uniform-final-decoys",
    "6",
    "--hard-decoy-shared-bank-size",
    "128",
    "--hard-decoy-prefilter-topk",
    "24",
    "--hard-decoy-every-k-steps",
    "4",
    "--use-tensor-collation",
    "--separate-lab-digestion",
    "--aux-every-k-steps",
    "4",
    "--fast-peptide-ms-batch-size",
    "1024",
    "--fast-peptide-ms-weight",
    "0.35",
    "--use-shared-bank-negatives",
    "--shared-bank-k-neg",
    "50",
    "--shared-bank-hard-k",
    "8",
    "--shared-bank-size",
    "56",
    "--shared-bank-disjoint-sets",
    "500",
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
WAVE_J_ARMS: dict[str, tuple[str, list[str], list[str]]] = {
    "J0": (
        "J0_ctrl_10x_G1_v16_2k_bs2048_s42",
        [],
        [
            "--use-shared-bank-negatives",
            "--shared-bank-k-neg",
            "--shared-bank-hard-k",
            "--shared-bank-size",
            "--shared-bank-disjoint-sets",
        ],
    ),
    "J1": (
        "J1_anchor_sb50x_G1_v16_2k_bs2048_s42",
        [],
        [],
    ),
    "J2": (
        "J2_sb64x_G1_v16_2k_bs2048_s42",
        [
            "--shared-bank-k-neg",
            "64",
            "--shared-bank-hard-k",
            "10",
            "--shared-bank-size",
            "70",
        ],
        [],
    ),
    "J3": (
        "J3_conf_k3_sb50x_G1_v16_2k_bs2048_s42",
        ["--conformer-kernel-size", "3"],
        [],
    ),
    "J4": (
        "J4_conf_k5_sb50x_G1_v16_2k_bs2048_s42",
        ["--conformer-kernel-size", "5"],
        [],
    ),
    "J5": (
        "J5_scale_L15M_sb50x_G1_v16_2k_bs2048_s42",
        ["--size-preset", "L_15M", "--lr", "3.5e-4", "--warmup-steps", "200"],
        [],
    ),
    "J6": (
        "J6_waveI_bio_synth_sb50x_G1_v16_2k_bs2048_s42",
        [
            "--use-mechanistic-erap-module",
            "--use-source-expression",
            "--indirect-nk-rank-weight",
            "0.10",
            "--indirect-nk-rank-gauss-weight",
            "0.08",
            "--indirect-nk-double-diff-weight",
            "0.15",
        ],
        [],
    ),
    "J7": (
        "J7_full1ep_bs4096_sb50x_G1_v16_2548_s42",
        [
            "--batch-size",
            "4096",
            "--steps",
            "2548",
            "--eval-every-steps",
            "637",
            "--warmup-steps",
            "200",
            "--lr",
            "8.0e-4",
            "--fast-peptide-ms-batch-size",
            "2048",
        ],
        [],
    ),
}


def _resolve_arm_run_name(arm: str, *, run_tag: str = "") -> str:
    base_name = WAVE_J_ARMS[arm][0]
    tag = str(run_tag or "").strip()
    if not tag:
        return base_name
    for old_tok in ("_2k_", "_2548_"):
        if old_tok in base_name:
            return base_name.replace(old_tok, f"_{tag}_", 1)
    return f"{base_name}_{tag}"


def build_wave_j_arm_command(
    arm: str,
    *,
    hitlist_export_dir: str = DEFAULT_V16_VOL_DIR,
    steps_override: int = 0,
    eval_every_override: int = 0,
    warmup_override: int = 0,
    batch_size_override: int = 0,
    run_tag: str = "",
    exp_dir: str | Path | None = DEFAULT_EXP_DIR,
    requested_gpu: str = "H100!",
) -> list[str]:
    if arm not in WAVE_J_ARMS:
        raise KeyError(f"Unknown Wave J arm {arm!r}; choose from {list(WAVE_J_ARMS)}")
    _base_run_name, arm_args, rm_flags = WAVE_J_ARMS[arm]
    run_name = _resolve_arm_run_name(arm, run_tag=run_tag)
    out_dir = (
        Path(exp_dir) / "results" / run_name
        if exp_dir is not None and str(exp_dir).strip()
        else Path("modal_runs/wave_j") / run_name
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
    cmd.extend(["scripts/runplz_presto_v6.py", "--run-name", run_name, *COMMON_WAVE_J_ARGS])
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
    if int(eval_every_override) > 0:
        _set_flag(cmd, "--eval-every-steps", str(int(eval_every_override)))
    if int(warmup_override) > 0:
        _set_flag(cmd, "--warmup-steps", str(int(warmup_override)))
    if int(batch_size_override) > 0:
        _set_flag(cmd, "--batch-size", str(int(batch_size_override)))
    return cmd


def validate_all_arm_flags(commands: dict[str, list[str]]) -> None:
    """Fail-closed preflight check verifying every CLI flag matches ``runplz_presto_v6.main``."""
    import importlib

    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    runner = importlib.import_module("scripts.runplz_presto_v6")

    valid_params = set(inspect.signature(runner.main).parameters.keys())
    for arm, cmd in commands.items():
        script_idx = cmd.index("scripts/runplz_presto_v6.py")
        tokens = cmd[script_idx + 1 :]
        for tok in tokens:
            if not tok.startswith("--"):
                continue
            pname = tok[2:].replace("-", "_")
            if pname not in valid_params and pname.removeprefix("no_") not in valid_params:
                raise ValueError(
                    f"Wave J preflight failed: arm {arm} uses unknown flag {tok!r} "
                    f"(not in runplz_presto_v6.main)"
                )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--arms",
        default=",".join(WAVE_J_ARMS.keys()),
        help="Comma-separated Wave J arms to print or launch (default: all J0..J7).",
    )
    ap.add_argument(
        "--hitlist-export-dir",
        default=DEFAULT_V16_VOL_DIR,
        help="Standalone Hitlist v16 release directory on Modal Volume.",
    )
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--eval-every-steps", type=int, default=0)
    ap.add_argument("--warmup-steps", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument(
        "--run-tag",
        default="",
        help="Optional run-name step/campaign tag replacing _2k_/_2548_ (e.g. '500').",
    )
    ap.add_argument("--exp-dir", default=DEFAULT_EXP_DIR)
    ap.add_argument("--max-workers", type=int, default=6, help="Parallel submissions after arm 0.")
    ap.add_argument("--launch", action="store_true", help="Actually invoke Modal detached runs.")
    args = ap.parse_args(argv)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    env = dict(os.environ)
    env.setdefault("PRESTO_MODAL_GPU", "H100!")
    env.setdefault("PRESTO_GPU", "H100!")
    env.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

    all_commands: dict[str, list[str]] = {
        arm: build_wave_j_arm_command(
            arm,
            hitlist_export_dir=args.hitlist_export_dir,
            steps_override=args.steps,
            eval_every_override=args.eval_every_steps,
            warmup_override=args.warmup_steps,
            batch_size_override=args.batch_size,
            run_tag=args.run_tag,
            exp_dir=args.exp_dir or None,
            requested_gpu=env["PRESTO_MODAL_GPU"],
        )
        for arm in WAVE_J_ARMS
    }
    commands: dict[str, list[str]] = {arm: all_commands[arm] for arm in arms}

    validate_all_arm_flags(all_commands)
    print(
        f"[preflight] Verified all CLI flags across {len(all_commands)} Wave J arms "
        f"(selected {len(commands)}: {','.join(arms)}) against runner."
    )
    for arm, cmd in commands.items():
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
        for arm, cmd in all_commands.items():
            lines.append(f"# {arm}")
            lines.append(shlex.join(cmd))
        (rep / "launch.sh").write_text("\n".join(lines) + "\n", encoding="utf-8")
        lj_path = rep / "launch.json"
        existing_launched: dict[str, dict[str, str]] = {}
        if lj_path.is_file():
            try:
                prev_lj = json.loads(lj_path.read_text(encoding="utf-8"))
                existing_launched = dict(prev_lj.get("launched_apps") or {})
            except Exception:
                existing_launched = {}
        lj_payload: dict[str, object] = {
            "requested_gpu": env["PRESTO_MODAL_GPU"],
            "git_commit": git_sha,
            "git_dirty": git_dirty,
            "hitlist_export_dir": args.hitlist_export_dir,
            "supplement_corpus_dir": "",
            "schema_version": 8,
            "steps": int(args.steps) if int(args.steps) > 0 else 2000,
            "batch_size": int(args.batch_size) if int(args.batch_size) > 0 else 2048,
            "eval_every_steps": (
                int(args.eval_every_steps) if int(args.eval_every_steps) > 0 else 500
            ),
            "run_tag": str(args.run_tag or ""),
            "test_accessed": False,
            "arms": {a: shlex.join(c) for a, c in all_commands.items()},
        }
        if existing_launched:
            lj_payload["launched_apps"] = existing_launched
        lj_path.write_text(json.dumps(lj_payload, indent=2) + "\n", encoding="utf-8")

    if not args.launch:
        print("\nDry run complete (pass --launch to submit detached Modal H100! runs).")
        return 0

    def _submit_one(arm_k: str, cmd_k: list[str]) -> tuple[str, dict[str, str]]:
        print(f"\n>>> Launching {arm_k} on Modal ({env['PRESTO_MODAL_GPU']})...", flush=True)
        proc = subprocess.run(cmd_k, env=env, check=False, text=True, capture_output=True)
        if proc.returncode != 0:
            if proc.stdout:
                print(f"[{arm_k} stdout]\n{proc.stdout.strip()}", flush=True)
            if proc.stderr:
                print(f"[{arm_k} stderr]\n{proc.stderr.strip()}", flush=True)
            raise subprocess.CalledProcessError(
                proc.returncode, cmd_k, output=proc.stdout, stderr=proc.stderr
            )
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
        return arm_k, {
            "run_name": _resolve_arm_run_name(arm_k, run_tag=args.run_tag),
            "app_id": app_id,
        }

    launched_records: dict[str, dict[str, str]] = {}
    arm_items = list(commands.items())
    if arm_items:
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
