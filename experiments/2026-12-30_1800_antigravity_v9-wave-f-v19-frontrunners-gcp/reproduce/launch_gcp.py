"""Package & launch Wave F (8 unified-harness frontrunner & synthesis arms × 1k steps on Hitlist v19) on GCP H100s."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import tomllib
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = Path(__file__).resolve().parents[1]
REPRO_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT.parent))

from presto.scripts import runplz_presto_v6 as runner  # noqa: E402
from presto.training.wave_base_args import (  # noqa: E402
    WAVE_L_BASE_ARGS,
    _apply_overrides,
)

PROJECT = "lccc-rubinsteyn-vincent-labs"
BUCKET = "gs://pirl-presto"
RUN_PREFIX = f"{BUCKET}/runs/{EXP_DIR.name}"
SERVICE_ACCOUNT = f"presto-wave-l-20261229@{PROJECT}.iam.gserviceaccount.com"
SUBNET = "parakeet-bench-us-central1"
IMAGE = "pytorch-2-9-cu129-ubuntu-2404-nvidia-580-v20261215"
PRIMARY_ZONES = ("us-central1-c", "us-central1-a")
FALLBACK_ZONES = ("us-central1-b",)
V19_REL_DIR = "2026-12-30_hitlist-v19-schema12"
EVAL_ASSETS_URI = f"{BUCKET}/shared/eval_assets/2026-12-30_disjoint-eval-assets.tar.gz"
EVAL_ASSETS_SHA256 = "eb316a4b2769ad64cec61ba07e62125892cbf16504997a69dd31a4ad4a256d84"
WORKLOAD_LABEL = "presto-wave-f-v19-20261230"

# Clean M1a Anchor on unified harness + Hitlist v19 (schema=12), NO M0b band-interval drag:
WAVE_F_ANCHOR_OVERRIDES: list[str] = [
    "--steps",
    "1000",
    "--warmup-steps",
    "100",
    "--eval-every-steps",
    "500",
    "--lr",
    "5.5e-4",
    "--wsd-decay-frac",
    "0.35",
    "--aux-every-k-steps",
    "1",
    "--register-preserving-presentation",
    "--core-relative-recognition",
    "--sequence-pos-encoding",
    "rope",
]

WAVE_F_ARMS: dict[str, tuple[str, list[str], list[str], str]] = {
    "F0": (
        "F0_M1a_anchor_v19_1k_s42",
        [],
        [],
        "Unified-harness regression anchor: pure M1a (G1 + RoPE + P3 + P4) on Hitlist v19 (no M0b)",
    ),
    "F1": (
        "F1_M3b_exp_hbond_v19_1k_s42",
        ["--pfr-pos-mode", "exp_decay_hbond"],
        [],
        "Frontrunner #1: M1a + M3b (continuous 3-scale exp-decay + P-1/P10 H-bond PFR) on v19",
    ),
    "F2": (
        "F2_M2b_bag_locus_v19_1k_s42",
        ["--bag-agg-mode", "bag_locus_logsumexp"],
        [],
        "Frontrunner #2: M1a + M2b_bag (bag-level Langmuir + locus-centered logsumexp) on v19",
    ),
    "F3": (
        "F3_synth_M3b_M2b_v19_1k_s42",
        ["--pfr-pos-mode", "exp_decay_hbond", "--bag-agg-mode", "bag_locus_logsumexp"],
        [],
        "Core Synthesis: M1a + M3b + M2b_bag on v19 (both orthogonal Wave M2 winners, no M0b)",
    ),
    "F4": (
        "F4_F3_thermal_anchor_v19_1k_s42",
        [
            "--pfr-pos-mode",
            "exp_decay_hbond",
            "--bag-agg-mode",
            "bag_locus_logsumexp",
            "--thermodynamic-thermal-anchor",
        ],
        [],
        "F3 + thermodynamic Td50<->half_life<->Kd anchor & learnable tau_m Boltzmann thermal melt",
    ),
    "F5": (
        "F5_F3_qknorm_confk3_v19_1k_s42",
        [
            "--pfr-pos-mode",
            "exp_decay_hbond",
            "--bag-agg-mode",
            "bag_locus_logsumexp",
            "--use-qk-norm",
            "--use-rmsnorm",
            "--dropout",
            "0.02",
            "--conformer-kernel-size",
            "3",
        ],
        [],
        "F3 + Wave D #1 M_5.3M breakout D_C2b (QK-Norm + RMSNorm + dropout=0.02 + Conformer k=3)",
    ),
    "F6": (
        "F6_F3_L15M_shared_ms_v19_1k_s42",
        [
            "--pfr-pos-mode",
            "exp_decay_hbond",
            "--bag-agg-mode",
            "bag_locus_logsumexp",
            "--size-preset",
            "L_15M",
            "--lr",
            "4.5e-4",
            "--ms-encoder-mode",
            "shared_rope_adapter_detach_fly",
        ],
        [],
        "F3 + Wave D #1 L_15M breakout D_B3 (d=384 shared RoPE stem -> MS adapter, fly detached)",
    ),
    "F7": (
        "F7_grand_synth_11of11_v19_1k_s42",
        [
            "--pfr-pos-mode",
            "exp_decay_hbond",
            "--bag-agg-mode",
            "bag_locus_logsumexp",
            "--size-preset",
            "L_15M",
            "--lr",
            "4.5e-4",
            "--ms-encoder-mode",
            "shared_rope_adapter_detach_fly",
            "--use-qk-norm",
            "--use-rmsnorm",
            "--dropout",
            "0.02",
            "--conformer-kernel-size",
            "3",
            "--tcr-pep-surface-mode",
            "core_rel_surface_physchem",
            "--thermodynamic-thermal-anchor",
        ],
        [],
        "Grand 11/11-Causality Synthesis: F3 + D_B3 + D_C2b + D_D2 + thermal anchor on v19",
    ),
}


def _unwrap_runner_fn() -> Any:
    fn = runner.run_presto_v6
    for attr in ("fn", "func", "__wrapped__"):
        if hasattr(fn, attr):
            fn = getattr(fn, attr)
    return fn


def _cli_tokens_to_kwargs(tokens: list[str]) -> dict[str, Any]:
    sig = inspect.signature(_unwrap_runner_fn())
    params = sig.parameters
    out: dict[str, Any] = {}
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if not tok.startswith("--"):
            raise ValueError(f"Unexpected positional token {tok!r}")
        name = tok[2:].replace("-", "_")
        if name not in params:
            raise ValueError(f"Unknown run_presto_v6 parameter {name!r} (flag {tok!r})")
        default = params[name].default
        has_val = i + 1 < len(tokens) and not tokens[i + 1].startswith("--")
        if isinstance(default, bool):
            if has_val and tokens[i + 1].lower() in ("true", "false", "1", "0"):
                out[name] = tokens[i + 1].lower() in ("true", "1")
                i += 2
            else:
                out[name] = True
                i += 1
        else:
            if not has_val:
                raise ValueError(f"Flag {tok!r} requires a value")
            raw = tokens[i + 1]
            if isinstance(default, int):
                out[name] = int(raw)
            elif isinstance(default, float):
                out[name] = float(raw)
            else:
                out[name] = str(raw)
            i += 2
    return out


def _git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=REPO_ROOT)


def _package_code(work_dir: Path, launch_meta: dict[str, Any]) -> tuple[Path, str]:
    pin = _git("rev-parse", "HEAD").decode().strip()
    meta = tomllib.loads(_git("show", f"{pin}:pyproject.toml").decode())
    assets = meta["tool"]["setuptools"]["package-data"]["presto.data"]
    if "imgt_groove_3d_template.json" not in assets:
        raise RuntimeError(
            "imgt_groove_3d_template.json missing from HEAD pyproject.toml package-data!"
        )
    files = _git(
        "ls-tree",
        "-r",
        "--name-only",
        pin,
        "--",
        "__init__.py",
        "data",
        "models",
        "training",
        "inference",
        "scripts/runplz_presto_v6.py",
        "scripts/eval_v16_disjoint_checkpoints.py",
    )
    paths = [f for f in files.decode().splitlines() if f.endswith(".py")] + [
        f"data/{a}" for a in assets
    ]
    pkg_dir = work_dir / "package"
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir)
    pkg_dir.mkdir(parents=True, exist_ok=True)
    archive = _git("archive", "--format=tar.gz", "--prefix=presto/", pin, "--", *paths)
    with tarfile.open(fileobj=io.BytesIO(archive)) as src:
        src.extractall(pkg_dir, filter="data")
    shutil.copy2(REPRO_DIR / "worker.py", pkg_dir / "worker.py")
    shutil.copy2(EXP_DIR / "results" / "input-sha256.json", pkg_dir / "input-sha256.json")
    (pkg_dir / "launch.json").write_text(json.dumps(launch_meta, indent=2) + "\n", encoding="utf-8")

    tar_path = work_dir / "package.tar.gz"
    subprocess.run(
        [
            "tar",
            "-C",
            str(pkg_dir),
            "--exclude=__pycache__",
            "--exclude=*.pyc",
            "-czf",
            str(tar_path),
            "presto",
            "worker.py",
            "launch.json",
            "input-sha256.json",
        ],
        check=True,
        env={"COPYFILE_DISABLE": "1", "PATH": "/usr/bin:/bin"},
    )
    with tar_path.open("rb") as fh:
        digest = hashlib.file_digest(fh, "sha256").hexdigest()
    return tar_path, digest


def main() -> None:
    ap = argparse.ArgumentParser(description="Wave F (Unified-Harness v19 Frontrunners) GCP Launcher")
    ap.add_argument("--arms", default=",".join(WAVE_F_ARMS.keys()), help="Comma-separated arms")
    ap.add_argument("--max-run-seconds", type=int, default=25200, help="Hard VM lifetime cap (7h)")
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/presto-wave-f-v19-20261230-stage"))
    ap.add_argument("--launch", action="store_true", help="Upload package & create GCP H100 VMs")
    ap.add_argument(
        "--reuse-package",
        action="store_true",
        help="Reuse already-uploaded package.tar.gz digest from launch.json without re-uploading",
    )
    args = ap.parse_args()

    selected = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in selected:
        if a not in WAVE_F_ARMS:
            raise ValueError(f"Unknown arm {a!r}; choose from {sorted(WAVE_F_ARMS)}")

    inputs_meta = json.loads((EXP_DIR / "results" / "inputs-tar.json").read_text(encoding="utf-8"))
    commit = _git("rev-parse", "HEAD").decode().strip()

    sig = inspect.signature(_unwrap_runner_fn())
    base_f = _apply_overrides(WAVE_L_BASE_ARGS, WAVE_F_ANCHOR_OVERRIDES, [])
    arms_spec: dict[str, dict[str, Any]] = {}
    for arm_key, (run_name, ov, rem, desc) in WAVE_F_ARMS.items():
        tokens = _apply_overrides(base_f, ov, rem) + [
            "--run-name",
            run_name,
            "--hitlist-export-dir",
            V19_REL_DIR,
            "--local-data-dir",
            "/opt/presto-run/inputs",
        ]
        kw = _cli_tokens_to_kwargs(tokens)
        kw["sync_volume"] = False
        kw["auto_resume"] = True
        sig.bind(**kw)
        arms_spec[arm_key] = {
            "run_name": run_name,
            "description": desc,
            "training_args": kw,
        }

    anchor_kw = arms_spec["F0"]["training_args"]
    print("[wave-f-gcp] Diff check vs. F0 (M1a on v19):", flush=True)
    for arm_key, spec in arms_spec.items():
        diffs = {
            k: (anchor_kw.get(k), v)
            for k, v in spec["training_args"].items()
            if k != "run_name" and anchor_kw.get(k) != v
        }
        print(f"  {arm_key:4s}: {diffs}", flush=True)

    launch_meta: dict[str, Any] = {
        "experiment_id": EXP_DIR.name,
        "agent": "Antigravity",
        "project": PROJECT,
        "bucket_uri": BUCKET,
        "run_prefix_uri": RUN_PREFIX,
        "git_commit": commit,
        "hitlist_release": V19_REL_DIR,
        "hitlist_schema_version": int(inputs_meta["hitlist_schema_version"]),
        "requested_gpu": "H100",
        "machine_type": "a3-highgpu-1g",
        "provisioning_model": "FLEX_START",
        "max_run_seconds": int(args.max_run_seconds),
        "inputs_gcs_uri": str(inputs_meta["gcs_uri"]),
        "inputs_tar_sha256": str(inputs_meta["sha256"]),
        "eval_assets_gcs_uri": EVAL_ASSETS_URI,
        "eval_assets_sha256": EVAL_ASSETS_SHA256,
        "remote_14panel_eval_enabled": True,
        "test_accessed": False,
        "arms": arms_spec,
    }
    args.work_dir.mkdir(parents=True, exist_ok=True)
    if args.reuse_package and (REPRO_DIR / "launch.json").is_file():
        prev_meta = json.loads((REPRO_DIR / "launch.json").read_text(encoding="utf-8"))
        pkg_sha = str(prev_meta["package_sha256"])
        pkg_tar = args.work_dir / "package.tar.gz"
        print(
            f"[wave-f-gcp] Reusing uploaded package.tar.gz (package_sha={pkg_sha[:12]}...)",
            flush=True,
        )
    else:
        pkg_tar, pkg_sha = _package_code(args.work_dir, launch_meta)
        launch_meta["package_sha256"] = pkg_sha
        (REPRO_DIR / "launch.json").write_text(
            json.dumps(launch_meta, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"[wave-f-gcp] Preflight PASSED for all {len(WAVE_F_ARMS)} arms "
            f"(commit={commit[:8]}, v19 schema={inputs_meta['hitlist_schema_version']}, "
            f"package_sha={pkg_sha[:12]}...)",
            flush=True,
        )

    if not args.launch:
        print("[wave-f-gcp] Dry-run complete (pass --launch to upload package & start VMs).")
        return

    if not args.reuse_package:
        subprocess.run(
            ["gcloud", "storage", "cp", str(pkg_tar), f"{RUN_PREFIX}/shared/package.tar.gz"],
            check=True,
            env={
                **os.environ,
                "CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED": "False",
                "CLOUDSDK_STORAGE_PROCESS_COUNT": "1",
                "CLOUDSDK_STORAGE_THREAD_COUNT": "1",
            },
        )
        print(f"[wave-f-gcp] Uploaded {RUN_PREFIX}/shared/package.tar.gz", flush=True)

    startup_tpl = (REPRO_DIR / "startup.sh").read_text(encoding="utf-8")
    receipts_dir = EXP_DIR / "results" / "instances"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    existing_all = set(
        subprocess.check_output(
            [
                "gcloud",
                "compute",
                "instances",
                "list",
                f"--project={PROJECT}",
                "--format=value(name)",
            ],
            text=True,
        )
        .strip()
        .splitlines()
    )

    def _launch_one(idx_arm: tuple[int, str]) -> None:
        arm_idx, arm = idx_arm
        vm_slug = arm.lower().replace("_", "-")
        vm_name = f"presto-wf-{vm_slug}-20261230"
        if vm_name in existing_all:
            print(f"[wave-f-gcp] Skipping {arm}: instance {vm_name} already exists.", flush=True)
            return
        if arm_idx > 0:
            time.sleep(0.75 * arm_idx)

        start_sh = args.work_dir / f"start_{arm}.sh"
        start_sh.write_text(
            startup_tpl.replace("__ARM__", arm)
            .replace("__BUCKET__", BUCKET)
            .replace("__RUN_PREFIX__", RUN_PREFIX)
            .replace("__INPUTS_URI__", str(inputs_meta["gcs_uri"]))
            .replace("__EVAL_ASSETS_URI__", EVAL_ASSETS_URI)
            .replace("__BUNDLE_DIGEST__", pkg_sha)
            .replace("__INPUTS_DIGEST__", str(inputs_meta["sha256"]))
            .replace("__EVAL_ASSETS_DIGEST__", EVAL_ASSETS_SHA256),
            encoding="utf-8",
        )
        rot_primary = (
            PRIMARY_ZONES[arm_idx % len(PRIMARY_ZONES) :]
            + PRIMARY_ZONES[: arm_idx % len(PRIMARY_ZONES)]
        )
        rot_zones = rot_primary + FALLBACK_ZONES
        created = False
        for zone in rot_zones:
            cmd = [
                "gcloud",
                "compute",
                "instances",
                "create",
                vm_name,
                f"--project={PROJECT}",
                f"--zone={zone}",
                "--machine-type=a3-highgpu-1g",
                "--provisioning-model=FLEX_START",
                "--request-valid-for-duration=20m",
                f"--max-run-duration={int(args.max_run_seconds)}s",
                "--instance-termination-action=DELETE",
                "--maintenance-policy=TERMINATE",
                "--no-restart-on-failure",
                "--reservation-affinity=none",
                "--no-address",
                f"--subnet={SUBNET}",
                "--image-project=deeplearning-platform-release",
                f"--image={IMAGE}",
                "--boot-disk-size=180GB",
                "--boot-disk-type=pd-balanced",
                "--boot-disk-auto-delete",
                f"--service-account={SERVICE_ACCOUNT}",
                "--scopes=storage-rw",
                "--metadata=install-nvidia-driver=True,block-project-ssh-keys=TRUE",
                f"--metadata-from-file=startup-script={start_sh}",
                f"--labels=workload={WORKLOAD_LABEL},arm={vm_slug}",
                "--format=json(name,zone,status,creationTimestamp,machineType,scheduling)",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0:
                (receipts_dir / f"{arm}.json").write_text(res.stdout, encoding="utf-8")
                print(f"[wave-f-gcp] Created {vm_name} in {zone}", flush=True)
                created = True
                break
            err_tail = (res.stderr or "").strip().splitlines()[-3:]
            print(
                f"[wave-f-gcp] {arm} zone {zone} unavailable: {' | '.join(err_tail)}",
                flush=True,
            )
        if not created:
            raise RuntimeError(f"Failed to allocate Flex-Start H100 for {arm} across {rot_zones}")

    with ThreadPoolExecutor(max_workers=min(4, len(selected))) as ex:
        list(ex.map(_launch_one, enumerate(selected)))
    print(f"[wave-f-gcp] Launched {len(selected)} arms cleanly.", flush=True)


if __name__ == "__main__":
    main()
