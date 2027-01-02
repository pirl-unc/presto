"""Package & launch Wave G2 (4 clean full-epoch Hitlist v20 variants × 2,400 steps on GCP H100s)."""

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
from presto.training.train_config import TrainConfig  # noqa: E402

PROJECT = "lccc-rubinsteyn-vincent-labs"
BUCKET = "gs://pirl-presto"
RUN_PREFIX = f"{BUCKET}/runs/{EXP_DIR.name}"
SERVICE_ACCOUNT = f"presto-wave-l-20261229@{PROJECT}.iam.gserviceaccount.com"
SUBNET = "parakeet-bench-us-central1"
IMAGE = "pytorch-2-9-cu129-ubuntu-2404-nvidia-580-v20261215"
PRIMARY_ZONES = ("us-central1-a",)
FALLBACK_ZONES = ("us-central1-c", "us-central1-b")
V20_REL_DIR = "2026-12-31_hitlist-v20-schema12"
EVAL_ASSETS_URI = f"{BUCKET}/shared/eval_assets/2026-12-30_disjoint-eval-assets.tar.gz"
EVAL_ASSETS_SHA256 = "eb316a4b2769ad64cec61ba07e62125892cbf16504997a69dd31a4ad4a256d84"
WORKLOAD_LABEL = "presto-wave-g2-v20-20261231"

# Shared full-epoch Hitlist v20 contract across all 4 variants (post-P0/P1 audit fixes, 5552eeee):
# - 2,400 steps @ bs=4096 (aux_every_k_steps=2 -> 1,200 aux steps) delivers:
#     * 2,829,600 Class I elution draws (1.09x full v20 epoch over 2.58M study-deduped rows)
#     * 2,140,800 Class II elution draws (2.01x full v20 epoch over 1.07M study-deduped rows)
#     *   393,600 untyped elution draws (~1.00x full v20 epoch over 400k rows)
#     * ~140M 50:1 shared-bank negatives
# - NO thermodynamic_thermal_anchor (proved -5.5 pp drag on F4 and F7 in Wave F).
# - Built directly via authoritative TrainConfig.preset() (#300/#305/#306).
SHARED_FULL_EPOCH_OVERRIDES: dict[str, Any] = {
    "steps": 2400,
    "batch_size": 4096,
    "warmup_steps": 150,
    "eval_every_steps": 800,
    "wsd_decay_frac": 0.30,
    "aux_every_k_steps": 2,
    "seed": 42,
    "hitlist_export_dir": V20_REL_DIR,
    "local_data_dir": "/opt/presto-run/inputs",
    "comparison_panels": "historical",
    "sync_volume": False,
    "auto_resume": True,
    # Locked-in Wave M/D/F winners (orthogonal binding + bag aggregation):
    "pos_encoding": "rope",
    "register_preserving": True,
    "core_relative": True,
    "pfr_pos_mode": "exp_decay_hbond",
    "bag_agg_mode": "bag_locus_logsumexp",
    "thermal_anchor": False,
}

# 4 Pareto-optimal full-epoch variants derived from Wave F % SoTA + s/step + VRAM:
#   (run_name, size_preset, arm_overrides, description)
WAVE_G_ARMS: dict[str, tuple[str, str, dict[str, Any], str]] = {
    "G0": (
        "G0_F3_M_anchor_v20_ep1_clean_s42",
        "M",
        {
            "lr": 5.5e-4,
            "ms_encoder_mode": "dedicated",
        },
        "Compact M champion (exact Wave F F3: M + RoPE + P3 + P4 + M3b + M2b_bag, dedicated MS)",
    ),
    "G1": (
        "G1_M_shared_qkn_confk3_v20_ep1_clean_s42",
        "M",
        {
            "lr": 5.5e-4,
            "ms_encoder_mode": "shared_rope_adapter_detach_fly",
            "use_qk_norm": True,
            "use_rmsnorm": True,
            "dropout": 0.02,
            "conformer_kernel_size": 3,
        },
        "Ultra-low-VRAM M synthesis (G0 + D_B3 shared_dfly + D_C2b QK-Norm/RMSNorm/drop0.02/Conv3)",
    ),
    "G2": (
        "G2_F6_L_shared_ms_v20_ep1_clean_s42",
        "L",
        {
            "lr": 4.5e-4,
            "ms_encoder_mode": "shared_rope_adapter_detach_fly",
        },
        "Wave F #1 overall champion (exact F6: L d=384 + F3 + D_B3 shared_dfly)",
    ),
    "G3": (
        "G3_L_grand_synth_clean_v20_ep1_clean_s42",
        "L",
        {
            "lr": 4.5e-4,
            "ms_encoder_mode": "shared_rope_adapter_detach_fly",
            "use_qk_norm": True,
            "use_rmsnorm": True,
            "dropout": 0.02,
            "conformer_kernel_size": 3,
            "tcr_pep_surface_mode": "core_rel_surface_physchem",
        },
        "Clean Grand Synthesis (G2 + D_C2b QK-Norm/RMSNorm/drop0.02/Conv3 + D_D2 T-cell surface, NO thermal anchor)",
    ),
}


def _unwrap_runner_fn() -> Any:
    fn = runner.run_presto_v6
    for attr in ("fn", "func", "__wrapped__"):
        if hasattr(fn, attr):
            fn = getattr(fn, attr)
    return fn


def _git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=REPO_ROOT)


def _package_code(work_dir: Path, launch_meta: dict[str, Any]) -> tuple[Path, str]:
    pin = _git("rev-parse", "HEAD").decode().strip()
    meta = tomllib.loads(_git("show", f"{pin}:pyproject.toml").decode())
    assets = meta["tool"]["setuptools"]["package-data"]["presto.data"]
    for req_asset in ("imgt_groove_3d_template.json", "biology_sequences.json"):
        if req_asset not in assets:
            raise RuntimeError(f"{req_asset} missing from HEAD pyproject.toml package-data!")
    files = _git(
        "ls-tree",
        "-r",
        "--name-only",
        pin,
        "--",
        "__init__.py",
        "cli",
        "data",
        "models",
        "training",
        "inference",
        "scripts/train_presto.py",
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
    (pkg_dir / "launch.json").write_text(
        json.dumps(launch_meta, indent=2) + "\n", encoding="utf-8"
    )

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
    ap = argparse.ArgumentParser(description="Wave G2 (Clean Full-Epoch Hitlist v20) GCP Launcher")
    ap.add_argument("--arms", default=",".join(WAVE_G_ARMS.keys()), help="Comma-separated arms")
    ap.add_argument(
        "--max-run-seconds", type=int, default=57600, help="Hard VM lifetime cap (16h)"
    )
    ap.add_argument(
        "--work-dir", type=Path, default=Path("/tmp/presto-wave-g2-v20-20261231-stage")
    )
    ap.add_argument("--launch", action="store_true", help="Upload package & create GCP H100 VMs")
    ap.add_argument(
        "--reuse-package",
        action="store_true",
        help="Reuse already-uploaded package.tar.gz digest from launch.json without re-uploading",
    )
    args = ap.parse_args()

    selected = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in selected:
        if a not in WAVE_G_ARMS:
            raise ValueError(f"Unknown arm {a!r}; choose from {sorted(WAVE_G_ARMS)}")

    inputs_meta = json.loads((EXP_DIR / "results" / "inputs-tar.json").read_text(encoding="utf-8"))
    commit = _git("rev-parse", "HEAD").decode().strip()

    sig = inspect.signature(_unwrap_runner_fn())
    arms_spec: dict[str, dict[str, Any]] = {}
    for arm_key, (run_name, size_preset, arm_ov, desc) in WAVE_G_ARMS.items():
        tcfg = TrainConfig.preset(
            size_preset,
            run_name=run_name,
            **SHARED_FULL_EPOCH_OVERRIDES,
            **arm_ov,
        )
        kw = tcfg.to_runner_kwargs()
        sig.bind(**kw)
        rt_cfg = TrainConfig.from_runner_kwargs(kw)
        assert rt_cfg.to_runner_kwargs() == kw, f"TrainConfig round-trip mismatch on {arm_key}"
        arms_spec[arm_key] = {
            "run_name": run_name,
            "description": desc,
            "train_config": tcfg.to_dict(),
            "training_args": kw,
        }

    anchor_kw = arms_spec["G0"]["training_args"]
    print("[wave-g2-gcp] Diff check vs. G0 (M F3 anchor on Hitlist v20, 2,400 steps):", flush=True)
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
        "hitlist_release": V20_REL_DIR,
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
            f"[wave-g2-gcp] Reusing uploaded package.tar.gz (package_sha={pkg_sha[:12]}...)",
            flush=True,
        )
    else:
        pkg_tar, pkg_sha = _package_code(args.work_dir, launch_meta)
        launch_meta["package_sha256"] = pkg_sha
        (REPRO_DIR / "launch.json").write_text(
            json.dumps(launch_meta, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"[wave-g2-gcp] Preflight PASSED for all {len(WAVE_G_ARMS)} arms "
            f"(commit={commit[:8]}, v20 schema={inputs_meta['hitlist_schema_version']}, "
            f"package_sha={pkg_sha[:12]}...)",
            flush=True,
        )

    if not args.launch:
        print("[wave-g2-gcp] Dry-run complete (pass --launch to upload package & start VMs).")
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
        print(f"[wave-g2-gcp] Uploaded {RUN_PREFIX}/shared/package.tar.gz", flush=True)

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
        vm_name = f"presto-wg2-{vm_slug}-20261231"
        if vm_name in existing_all:
            print(f"[wave-g2-gcp] Skipping {arm}: instance {vm_name} already exists.", flush=True)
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
                print(f"[wave-g2-gcp] Created {vm_name} in {zone}", flush=True)
                created = True
                break
            err_tail = (res.stderr or "").strip().splitlines()[-3:]
            print(
                f"[wave-g2-gcp] {arm} zone {zone} unavailable: {' | '.join(err_tail)}",
                flush=True,
            )
        if not created:
            raise RuntimeError(f"Failed to allocate Flex-Start H100 for {arm} across {rot_zones}")

    with ThreadPoolExecutor(max_workers=min(4, len(selected))) as ex:
        list(ex.map(_launch_one, enumerate(selected)))
    print(f"[wave-g2-gcp] Launched {len(selected)} arms cleanly.", flush=True)


if __name__ == "__main__":
    main()
