"""Wave L — Unified Register-Finding & Quantitative Affinity + Large-N v16 Screen.

Launches a strict 5-arm screen (`L0`-`L4`) at `1,000` steps x `bs=4096` (`eval_every=500`,
`warmup=100`, WSD decay `0.30`) on Modal `H100!` against standalone Hitlist `v16`
(`SCHEMA_VERSION = 8`, `test_accessed = False`).

Includes all 5 Wave K forensic fixes + upgraded Large-N `v16` validation benchmarks:
  - CPU-precollated deduplicated ERAP kinetics (`-3.5 s/step`) + zero-shortcut missing-flank
    marginalization (`models/erap_kinetics.py`, `training/shared_bank_negatives.py`)
  - Direct biophysical `MSAssayLayer` protocol head (`--use-ms-biophys-protocol`) breaking the
    zero-init triple-product Cysteine protocol saddle point (`Pres` remains exact 0.0 invariant)
  - `--disable-cudnn-sdpa` (avoids PyTorch 2.9 H100 cuDNN SDPA plan compilation churn)
  - `--aux-every-k-steps 2` (eliminates late high-LR `ifng` drift)
  - Large-N `v16` online validation: Class I BA (`2,452`), Class II BA (`2,566`) + zero-overlap
    Class II BA (`~993`, `0%` `NetMHCIIpan 4.3` overlap), Expanded Class I Half-Life (`1,214`) +
    Jappe `Td50` (`400`) + native `v16` stability (`239`), native `v16` Class I/II `receptor_assays`
    (`3,000` + `3,000` within-family macro AUROC), Large-N `v16` unseen-study `1:99` elution suites,
    `PDB-102`, unseen-study RT/IM, `8,866` DIA-vs-DDA, and `#282` Cysteine gate.

Arms (`L0`-`L4`, strict single-factor register/affinity ablations + Hero synthesis preview):
  - `L0`: Clean `G1` anchor (`M_5.3M`, `occupancy_weighted_pocket_energy`, `split_linear`, + fixes)
  - `L1`: `L0` + Unified Exact Equilibrium Partition-Function `G1` (`E_cand_mlp` + cooperative
          `E_pocket_coop` `rank=32` + pinned `beta=ln(10)` `logsumexp` + zero-floor bounded
          steric wall, zero competing linear `readout_mu`, zero class splitting!)
  - `L2`: `L0` + Diagnostic Control (`--readout-mode binding_mlp` only; isolates readout linearity)
  - `L3`: `L0` + Unified Exact Partition-Function `G3` (`pairformer_monotone_dp`, pinned
          `beta=ln(10)` length-invariant `-log_Z / ln(10)` + fixed `(P1, P9)` span decoder)
  - `L4`: `L1` + Wave K Hero synthesis (`L_15M` 34.7M + Conformer `k=3` + pre-collated ERAP `#280`
          + Source RNA, `lr=5.0e-4`)

Usage:
    # Dry-run preflight (verifies every CLI flag against runplz_presto_v6.py)
    python scripts/launch_wave_l_v16_unified_register_affinity.py

    # Launch all 5 arms in parallel on Modal H100!
    PRESTO_MODAL_GPU='H100!' python scripts/launch_wave_l_v16_unified_register_affinity.py --launch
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
    REPO_ROOT
    / "experiments"
    / "2026-12-29_0145_antigravity_v9-wave-l-v16-unified-register-affinity"
)

WAVE_L_BASE_ARGS: list[str] = [
    "--size-preset",
    "M_5.3M",
    "--arch-variant",
    "v8_sliding_softpocket_fixed__add_proj",
    "--steps",
    "1000",
    "--batch-size",
    "4096",
    "--warmup-steps",
    "100",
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
    "--use-ms-biophys-protocol",
    "--presentation-binding-model",
    "langmuir_occupancy",
    "--separate-nk-head",
    "--disable-cudnn-sdpa",
    "--aux-every-k-steps",
    "2",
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
    "--readout-mode",
    "split_linear",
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
WAVE_L_ARMS: dict[str, tuple[str, list[str], list[str], str]] = {
    "L0": (
        "L0_anchor_G1_msbio_v16_1000_s42",
        [],
        [],
        "Anchor (G1 + MSAssayLayer + disable_cudnn_sdpa + aux_every=2 + Large-N v16 eval)",
    ),
    "L1": (
        "L1_exact_eq_part_G1_v16_1000_s42",
        [
            "--register-free-energy-mode",
            "exact_equilibrium_partition",
            "--direct-bilinear-rank",
            "32",
            "--binder-reg-entropy-weight",
            "0.0",
        ],
        ["--binder-reg-entropy-open-only"],
        "L0 + Unified Exact Equilibrium Partition-Function G1 (zero class split, rank=32 coop)",
    ),
    "L2": (
        "L2_binding_mlp_ctrl_G1_v16_1000_s42",
        ["--readout-mode", "binding_mlp"],
        [],
        "L0 + Diagnostic Readout-Only Control (unified binding_mlp, keeps EM pocket energy)",
    ),
    "L3": (
        "L3_exact_eq_part_G3_dp_v16_1000_s42",
        [
            "--arch-variant",
            "v8_pairformer_monotone_dp__add_proj",
            "--register-free-energy-mode",
            "exact_equilibrium_partition",
            "--binder-reg-entropy-weight",
            "0.0",
            "--lr",
            "6.0e-4",
        ],
        ["--binder-reg-entropy-open-only"],
        "L0 + Unified Exact Partition-Function G3 (Pairformer + Monotone DP, -log_Z/ln10)",
    ),
    "L4": (
        "L4_multiallele_lse_G1_v16_1000_s42",
        [
            "--bag-agg-mode",
            "logsumexp",
        ],
        [],
        "L0 + Physical Additive Multi-Allele (logsumexp + round-robin MA hard decoys)",
    ),
    "L5": (
        "L5_hero_L15M_eq_lse_conf_erap_rna_v16_1000_s42",
        [
            "--register-free-energy-mode",
            "exact_equilibrium_partition",
            "--direct-bilinear-rank",
            "32",
            "--binder-reg-entropy-weight",
            "0.0",
            "--bag-agg-mode",
            "logsumexp",
            "--size-preset",
            "L_15M",
            "--lr",
            "5.0e-4",
            "--warmup-steps",
            "150",
            "--conformer-kernel-size",
            "3",
            "--use-mechanistic-erap-module",
            "--use-source-expression",
        ],
        ["--binder-reg-entropy-open-only"],
        "Hero Synthesis: L1 exact-eq G1 + L4 logsumexp MA + L_15M + Conf k=3 + fast ERAP + RNA",
    ),
}


def _apply_overrides(base: list[str], overrides: list[str], remove_flags: list[str]) -> list[str]:
    out = list(base)
    rem_set = set(remove_flags)
    cleaned: list[str] = []
    i = 0
    while i < len(out):
        tok = out[i]
        if tok in rem_set:
            if i + 1 < len(out) and not out[i + 1].startswith("--"):
                i += 2
            else:
                i += 1
            continue
        cleaned.append(tok)
        i += 1
    out = cleaned
    j = 0
    while j < len(overrides):
        flag = overrides[j]
        has_val = j + 1 < len(overrides) and not overrides[j + 1].startswith("--")
        val = overrides[j + 1] if has_val else None
        j += 2 if has_val else 1
        found = False
        for k in range(len(out)):
            if out[k] == flag:
                if has_val and val is not None:
                    if k + 1 < len(out) and not out[k + 1].startswith("--"):
                        out[k + 1] = val
                    else:
                        out.insert(k + 1, val)
                found = True
                break
        if not found:
            out.append(flag)
            if has_val and val is not None:
                out.append(val)
    return out


def _preflight_validate_flags(args_list: list[str]) -> None:
    mod = importlib.import_module("scripts.runplz_presto_v6")
    main_fn = mod.main
    valid_flags = {f"--{name.replace('_', '-')}" for name in inspect.signature(main_fn).parameters}
    unknown = [tok for tok in args_list if tok.startswith("--") and tok not in valid_flags]
    if unknown:
        raise ValueError(f"Unknown CLI flags for scripts/runplz_presto_v6.py: {unknown}")


def _git_info() -> tuple[str, bool]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    dirty = bool(
        subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip()
    )
    return commit, dirty


def main() -> None:
    ap = argparse.ArgumentParser(description="Wave L Unified Register-Affinity Launcher")
    ap.add_argument("--arms", default="L0,L1,L2,L3,L4,L5", help="Comma-separated arms to run")
    ap.add_argument("--backend", default="modal", choices=("modal", "gcp"))
    ap.add_argument("--gpu", default="")
    ap.add_argument("--hitlist-export-dir", default=DEFAULT_V16_VOL_DIR)
    ap.add_argument("--exp-dir", type=Path, default=DEFAULT_EXP_DIR)
    ap.add_argument("--max-workers", type=int, default=6)
    ap.add_argument("--launch", action="store_true", help="Actually submit detached jobs")
    args = ap.parse_args()
    gpu = (
        args.gpu.strip()
        if args.gpu.strip()
        else (os.environ.get("PRESTO_MODAL_GPU", "H100!") if args.backend == "modal" else "H100")
    )

    selected = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in selected:
        if a not in WAVE_L_ARMS:
            raise ValueError(f"Unknown Wave L arm {a!r}; choose from {sorted(WAVE_L_ARMS)}")

    runplz_bin = shutil.which("runplz") or "/Users/iskander/code/shared-virtual-env/bin/runplz"
    exp_dir: Path = args.exp_dir
    repro_dir = exp_dir / "reproduce"
    src_dir = repro_dir / "source"
    logs_dir = exp_dir / "logs"
    results_dir = exp_dir / "results"
    for d in (repro_dir, src_dir, logs_dir, results_dir):
        d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(__file__, src_dir / Path(__file__).name)

    commit, dirty = _git_info()
    cmds: dict[str, tuple[str, list[str], str]] = {}
    for arm in selected:
        run_name, ov, rem, desc = WAVE_L_ARMS[arm]
        train_args = _apply_overrides(WAVE_L_BASE_ARGS, ov, rem) + [
            "--run-name",
            run_name,
            "--hitlist-export-dir",
            args.hitlist_export_dir,
        ]
        _preflight_validate_flags(train_args)
        out_dir_rel = str((results_dir / run_name).relative_to(REPO_ROOT))
        log_file_rel = str((logs_dir / f"{arm}_{run_name}.log").relative_to(REPO_ROOT))
        cmd = [
            runplz_bin,
            args.backend,
            "--detach",
            "--gpu",
            gpu,
            "--outputs-dir",
            out_dir_rel,
            "--log-file",
            log_file_rel,
            "scripts/runplz_presto_v6.py",
            *train_args,
        ]
        cmds[arm] = (run_name, cmd, desc)

    launch_sh = repro_dir / "launch.sh"
    sh_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"# Commit: {commit}",
        'export MODAL_IMAGE_BUILDER_VERSION="${MODAL_IMAGE_BUILDER_VERSION:-2025.06}"',
        f'export PRESTO_MODAL_GPU="${{PRESTO_MODAL_GPU:-{gpu}}}"',
        f'export PRESTO_GPU="${{PRESTO_GPU:-{gpu}}}"',
        "",
    ]
    for arm in selected:
        run_name, cmd, desc = cmds[arm]
        sh_lines.append(f"# {arm}: {desc}")
        sh_lines.append(" ".join(shlex.quote(c) for c in cmd))
        sh_lines.append("")
    launch_sh.write_text("\n".join(sh_lines), encoding="utf-8")
    launch_sh.chmod(0o755)

    launch_meta: dict[str, object] = {
        "requested_gpu": gpu,
        "backend": args.backend,
        "git_commit": commit,
        "git_dirty": dirty,
        "hitlist_export_dir": args.hitlist_export_dir,
        "schema_version": 8,
        "steps": 1000,
        "batch_size": 4096,
        "eval_every_steps": 500,
        "test_accessed": False,
        "arms": {arm: " ".join(shlex.quote(c) for c in cmds[arm][1]) for arm in selected},
        "launched_apps": {},
    }

    print(f"[Wave L] Preflight PASSED for {len(selected)} arms ({', '.join(selected)})")
    for arm in selected:
        run_name, _cmd, desc = cmds[arm]
        print(f"  {arm} | {run_name} | {desc}")

    if not args.launch:
        (repro_dir / "launch.json").write_text(json.dumps(launch_meta, indent=2), encoding="utf-8")
        print(f"[Wave L] Dry-run complete. Repro bundle written to {repro_dir}")
        return

    env = dict(os.environ)
    env["PRESTO_MODAL_GPU"] = gpu
    env["PRESTO_GPU"] = gpu
    env.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

    def _submit(arm_key: str) -> tuple[str, str, str, int]:
        run_name, cmd, _desc = cmds[arm_key]
        res = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True)
        app_id = ""
        for tok in (res.stdout + "\n" + res.stderr).split():
            if tok.startswith("ap-") and len(tok) >= 10:
                app_id = tok.strip(".,;()[]'\"")
        rc_path = results_dir / run_name / ".runplz" / "run.json"
        if not app_id and rc_path.is_file():
            try:
                app_id = str(json.loads(rc_path.read_text()).get("app_id") or "")
            except Exception:  # noqa: BLE001
                pass
        if res.returncode != 0:
            print(
                f"[Wave L] ERROR submitting {arm_key} (rc={res.returncode}):\n"
                f"--- STDOUT ---\n{res.stdout[-1500:]}\n"
                f"--- STDERR ---\n{res.stderr[-1500:]}",
                flush=True,
            )
        return arm_key, run_name, app_id, res.returncode

    launched: dict[str, dict[str, str]] = {}
    with ThreadPoolExecutor(max_workers=max(1, int(args.max_workers))) as pool:
        for arm_key, run_name, app_id, rc in pool.map(_submit, selected):
            print(f"[Wave L] Submitted {arm_key} ({run_name}): app_id={app_id} rc={rc}", flush=True)
            launched[arm_key] = {
                "run_name": run_name,
                "app_id": app_id,
                "backend": args.backend,
            }
    launch_meta["launched_apps"] = launched
    (repro_dir / "launch.json").write_text(json.dumps(launch_meta, indent=2), encoding="utf-8")

    readme = exp_dir / "README.md"
    if not readme.exists():
        rows_md = "\n".join(
            f"| `{a}` | `{cmds[a][0]}` | {cmds[a][2]} | `{launched.get(a, {}).get('app_id', '')}` |"
            for a in selected
        )
        spec_link = (
            "[2026-12-29_unified-register-affinity-and-largen-eval.md]"
            "(../agents/antigravity/plans/"
            "2026-12-29_unified-register-affinity-and-largen-eval.md)"
        )
        readme.write_text(
            "# Wave L — Unified Register-Finding, Affinity & Large-N `v16` Screen\n\n"
            f"- **Experiment ID:** `{exp_dir.name}`\n"
            "- **Date:** 2026-12-29\n"
            "- **Agent:** Antigravity\n"
            f"- **Git Commit:** `{commit}`\n"
            f"- **Hardware:** `{args.backend}` (`PRESTO_GPU={gpu}`)\n"
            f"- **Dataset:** Standalone Hitlist `v16` (`SCHEMA_VERSION = 8`, "
            f"`{args.hitlist_export_dir}`, `test_accessed = False`)\n"
            f"- **Design Spec:** {spec_link}\n\n"
            "## Tested Arms (`1,000` Steps × `bs=4096`, `eval_every=500`, WSD `0.30`)\n\n"
            "| Arm | Run Name | Condition | Modal App ID |\n"
            "|---|---|---|---|\n"
            f"{rows_md}\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
