"""Wave K Tier-2 Validation & Synthesis Launcher on Hitlist v16 (`SCHEMA_VERSION = 8`).

Launches a strict 5-arm Tier-2 validation & synthesis ladder (`K0`-`K4`) at
`1,500` steps x `bs=4096` (`eval_every=500`, `warmup=150`, WSD decay `0.30`) on
Modal `H100!` (or GCP Spot/on-demand via `--backend gcp` if Modal budget is exhausted).

Includes:
  - Hitlist v16 binding/stability assay-descriptor routing fix (`data/arrow_pool.py` +
    `data/assay_measurement.py` + `models/presto_v8.py`)
  - Zero-oscillation AIMD `sb_skip_ckpt` / `micro_cap` VRAM controller (`71f0e1ea`)
  - Persistent Hitlist v16 LZ4 Arrow IPC & TorchInductor/Triton volume caches
  - Automatic dry-run preflight verifying every CLI flag against `scripts/runplz_presto_v6.py`
  - Frozen reproducibility bundle (`reproduce/launch.sh`, `reproduce/launch.json`,
    `reproduce/source/launch_wave_k_v16_tier2_synthesis.py`)

Usage:
    # Dry-run preflight
    python scripts/launch_wave_k_v16_tier2_synthesis.py

    # Launch all 5 Tier-2 arms on Modal H100!
    PRESTO_MODAL_GPU='H100!' python scripts/launch_wave_k_v16_tier2_synthesis.py --launch

    # Launch specific arms or use GCP fallback
    python scripts/launch_wave_k_v16_tier2_synthesis.py --backend gcp --gpu H100 --arms K0,K1 \
        --launch
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib
import inspect
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT.parent))

DEFAULT_V16_VOL_DIR = "2026-12-28_hitlist-v16-open-release"
DEFAULT_EXP_DIR = (
    REPO_ROOT / "experiments" / "2026-12-29_0115_antigravity_v9-wave-k-v16-tier2-synthesis"
)

# Frozen K0 Tier-2 anchor (proven Wave J #1 winner J7 + v16 assay routing & AIMD fixes)
WAVE_K_BASE_ARGS: list[str] = [
    "--size-preset",
    "M_5.3M",
    "--arch-variant",
    "v8_sliding_softpocket_fixed__add_proj",
    "--steps",
    "1500",
    "--batch-size",
    "4096",
    "--warmup-steps",
    "150",
    "--lr",
    "8.0e-4",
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
    "2048",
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

# Each arm: (run_name, add_or_override_args, remove_flags, description)
WAVE_K_ARMS: dict[str, tuple[str, list[str], list[str], str]] = {
    "K0": (
        "K0_anchor_bs4096_G1_v16_1500_s42",
        [],
        [],
        "Tier-2 Anchor (J7 + v16 detector routing fix + AIMD fix)",
    ),
    "K1": (
        "K1_conf_k3_bs4096_G1_v16_1500_s42",
        ["--conformer-kernel-size", "3"],
        [],
        "K0 + Conformer depthwise conv k=3",
    ),
    "K2": (
        "K2_erap_rna_conf_k3_bs4096_v16_1500_s42",
        [
            "--conformer-kernel-size",
            "3",
            "--use-mechanistic-erap-module",
            "--use-source-expression",
        ],
        [],
        "K1 + Mechanistic ERAP (#280) + Source RNA expression",
    ),
    "K3": (
        "K3_scale_L15M_conf_k3_bs4096_v16_1500_s42",
        [
            "--conformer-kernel-size",
            "3",
            "--size-preset",
            "L_15M",
            "--lr",
            "5.0e-4",
            "--warmup-steps",
            "200",
        ],
        [],
        "K1 + L_15M (~34.7M trunk, lr=5.0e-4)",
    ),
    "K4": (
        "K4_bio_nk_conf_k3_bs4096_v16_1500_s42",
        [
            "--conformer-kernel-size",
            "3",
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
        "K2 + #278 Indirect NK libraries (isolates NK effect at Tier-2 scale)",
    ),
}


def _apply_flag_overrides(
    base_args: list[str],
    overrides: list[str],
    remove_flags: list[str],
) -> list[str]:
    out = list(base_args)
    rm = set(remove_flags)
    if rm:
        filtered: list[str] = []
        i = 0
        while i < len(out):
            tok = out[i]
            if tok in rm:
                if i + 1 < len(out) and not out[i + 1].startswith("--"):
                    i += 2
                else:
                    i += 1
                continue
            filtered.append(tok)
            i += 1
        out = filtered
    i = 0
    while i < len(overrides):
        flag = overrides[i]
        has_val = i + 1 < len(overrides) and not overrides[i + 1].startswith("--")
        val = overrides[i + 1] if has_val else None
        if flag in out:
            idx = out.index(flag)
            if has_val and val is not None:
                if idx + 1 < len(out) and not out[idx + 1].startswith("--"):
                    out[idx + 1] = val
                else:
                    out.insert(idx + 1, val)
        else:
            out.append(flag)
            if has_val and val is not None:
                out.append(val)
        i += 2 if has_val else 1
    return out


def _resolve_runplz_bin() -> str:
    cand = Path(sys.executable).parent / "runplz"
    if cand.is_file():
        return str(cand)
    found = shutil.which("runplz")
    return found or "runplz"


def build_wave_k_arm_command(
    arm: str,
    *,
    backend: str = "modal",
    gpu: str = "H100!",
    hitlist_export_dir: str = DEFAULT_V16_VOL_DIR,
    steps_override: int = 0,
    eval_every_override: int = 0,
    warmup_override: int = 0,
    batch_size_override: int = 0,
    exp_dir: str | Path | None = DEFAULT_EXP_DIR,
) -> list[str]:
    if arm not in WAVE_K_ARMS:
        raise KeyError(f"Unknown Wave K arm {arm!r}; expected one of {sorted(WAVE_K_ARMS)}")
    run_name, overrides, remove_flags, _ = WAVE_K_ARMS[arm]
    eff_overrides = list(overrides)
    if steps_override > 0:
        eff_overrides.extend(["--steps", str(int(steps_override))])
        run_name = run_name.replace("_1500_", f"_{int(steps_override)}_")
    if eval_every_override > 0:
        eff_overrides.extend(["--eval-every-steps", str(int(eval_every_override))])
    if warmup_override > 0:
        eff_overrides.extend(["--warmup-steps", str(int(warmup_override))])
    if batch_size_override > 0:
        eff_overrides.extend(["--batch-size", str(int(batch_size_override))])

    train_args = _apply_flag_overrides(WAVE_K_BASE_ARGS, eff_overrides, remove_flags)
    train_args = ["--run-name", run_name, *train_args, "--hitlist-export-dir", hitlist_export_dir]

    exp_p = Path(exp_dir) if exp_dir else DEFAULT_EXP_DIR
    try:
        exp_rel = exp_p.resolve().relative_to(REPO_ROOT.resolve())
    except Exception:
        exp_rel = exp_p

    cmd = [
        _resolve_runplz_bin(),
        str(backend),
        "--detach",
        "--gpu",
        str(gpu),
        "--outputs-dir",
        str(exp_rel / "results" / run_name),
        "--log-file",
        str(exp_rel / "logs" / f"{arm}_{run_name}.log"),
        "scripts/runplz_presto_v6.py",
        *train_args,
    ]
    return cmd


def _verify_flags_against_runner(commands: dict[str, list[str]]) -> None:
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
                raise SystemExit(
                    f"[preflight] Wave K arm {arm} uses unknown flag {tok!r} "
                    f"(not in runplz_presto_v6.main)"
                )
        if "--use-shared-bank-negatives" not in tokens or "--separate-lab-digestion" not in tokens:
            raise SystemExit(f"[preflight] Wave K arm {arm} missing shared-bank or lab digestion!")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave K Tier-2 Validation & Synthesis Launcher (v16)")
    ap.add_argument("--arms", type=str, default="K0,K1,K2,K3,K4")
    ap.add_argument("--backend", type=str, default="modal", choices=("modal", "gcp"))
    ap.add_argument("--gpu", type=str, default="")
    ap.add_argument("--hitlist-export-dir", type=str, default=DEFAULT_V16_VOL_DIR)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--eval-every-steps", type=int, default=0)
    ap.add_argument("--warmup-steps", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--exp-dir", type=str, default=str(DEFAULT_EXP_DIR))
    ap.add_argument("--max-workers", type=int, default=5)
    ap.add_argument("--launch", action="store_true")
    args = ap.parse_args(argv)

    arms = [a.strip().upper() for a in args.arms.split(",") if a.strip()]
    gpu = (
        args.gpu.strip()
        if args.gpu.strip()
        else (os.environ.get("PRESTO_MODAL_GPU", "H100!") if args.backend == "modal" else "H100")
    )
    env = dict(os.environ)
    env["PRESTO_MODAL_GPU"] = gpu
    env["PRESTO_GPU"] = gpu
    env.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

    all_commands = {
        arm: build_wave_k_arm_command(
            arm,
            backend=args.backend,
            gpu=gpu,
            hitlist_export_dir=args.hitlist_export_dir,
            steps_override=args.steps,
            eval_every_override=args.eval_every_steps,
            warmup_override=args.warmup_steps,
            batch_size_override=args.batch_size,
            exp_dir=args.exp_dir,
        )
        for arm in WAVE_K_ARMS
    }
    _verify_flags_against_runner(all_commands)
    commands = {arm: all_commands[arm] for arm in arms}
    print(
        f"[preflight] Verified all CLI flags across {len(all_commands)} Wave K arms "
        f"(selected {len(commands)}: {','.join(arms)}) on backend={args.backend} gpu={gpu}."
    )
    for arm, cmd in commands.items():
        print(f"[{arm}] {shlex.join(cmd)}")

    git_sha = ""
    git_dirty = False
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        git_dirty = bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        )
    except Exception:
        pass

    exp_p = Path(args.exp_dir)
    rep = exp_p / "reproduce"
    (rep / "source").mkdir(parents=True, exist_ok=True)
    (exp_p / "logs").mkdir(parents=True, exist_ok=True)
    (exp_p / "results").mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__), rep / "source" / Path(__file__).name)
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"export PRESTO_MODAL_GPU={shlex.quote(gpu)}",
        f"export PRESTO_GPU={shlex.quote(gpu)}",
        f"export MODAL_IMAGE_BUILDER_VERSION={shlex.quote(env['MODAL_IMAGE_BUILDER_VERSION'])}",
        "",
    ]
    for arm, cmd in all_commands.items():
        lines.append(f"# {arm}: {WAVE_K_ARMS[arm][3]}")
        lines.append(shlex.join(cmd))
    (rep / "launch.sh").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lj_path = rep / "launch.json"
    existing_launched: dict[str, dict[str, str]] = {}
    if lj_path.is_file():
        try:
            existing_launched = dict(
                json.loads(lj_path.read_text(encoding="utf-8")).get("launched_apps") or {}
            )
        except Exception:
            existing_launched = {}
    lj_payload: dict[str, object] = {
        "requested_gpu": gpu,
        "backend": args.backend,
        "git_commit": git_sha,
        "git_dirty": git_dirty,
        "hitlist_export_dir": args.hitlist_export_dir,
        "schema_version": 8,
        "steps": int(args.steps) if int(args.steps) > 0 else 1500,
        "batch_size": int(args.batch_size) if int(args.batch_size) > 0 else 4096,
        "eval_every_steps": int(args.eval_every_steps) if int(args.eval_every_steps) > 0 else 500,
        "test_accessed": False,
        "arms": {a: shlex.join(c) for a, c in all_commands.items()},
    }
    if existing_launched:
        lj_payload["launched_apps"] = existing_launched
    lj_path.write_text(json.dumps(lj_payload, indent=2) + "\n", encoding="utf-8")

    if not args.launch:
        print("\nDry run complete (pass --launch to submit detached runs).")
        return 0

    def _submit_one(arm_k: str, cmd_k: list[str]) -> tuple[str, dict[str, str]]:
        print(f"\n>>> Launching {arm_k} on {args.backend} ({gpu})...", flush=True)
        proc = subprocess.run(cmd_k, env=env, check=False, text=True, capture_output=True)
        if proc.returncode != 0:
            if proc.stdout:
                print(f"[{arm_k} stdout]\n{proc.stdout.strip()}", flush=True)
            if proc.stderr:
                print(f"[{arm_k} stderr]\n{proc.stderr.strip()}", flush=True)
            raise subprocess.CalledProcessError(
                proc.returncode, cmd_k, output=proc.stdout, stderr=proc.stderr
            )
        app_id = ""
        for line in (proc.stdout + "\n" + proc.stderr).splitlines():
            for tok in line.split():
                if tok.startswith("ap-") and len(tok) >= 12:
                    app_id = tok.rstrip(".,;:)")
                    break
            if app_id:
                break
        run_name = WAVE_K_ARMS[arm_k][0]
        if args.steps > 0:
            run_name = run_name.replace("_1500_", f"_{int(args.steps)}_")
        print(f"[{arm_k}] submitted app_id={app_id or 'gcp/unknown'} run={run_name}", flush=True)
        return arm_k, {"run_name": run_name, "app_id": app_id, "backend": args.backend}

    launched_records: dict[str, dict[str, str]] = {}
    items = list(commands.items())
    if items:
        workers = max(1, min(int(args.max_workers), len(items)))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for ak, rec in ex.map(lambda kv: _submit_one(kv[0], kv[1]), items):
                launched_records[ak] = rec
    if lj_path.is_file():
        lj = json.loads(lj_path.read_text(encoding="utf-8"))
        existing = dict(lj.get("launched_apps") or {})
        existing.update(launched_records)
        lj["launched_apps"] = existing
        lj_path.write_text(json.dumps(lj, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
