"""Package & launch Wave M-Part 1 (`7` arms × `1,000` steps on Hitlist `v17`) on GCP H100s."""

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
import tomllib
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = Path(__file__).resolve().parents[1]
REPRO_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT.parent))

from presto.scripts import runplz_presto_v6 as runner  # noqa: E402
from presto.scripts.launch_wave_l_v16_unified_register_affinity import (  # noqa: E402
    WAVE_L_BASE_ARGS,
    _apply_overrides,
)

PROJECT = "lccc-rubinsteyn-vincent-labs"
BUCKET = "gs://pirl-presto"
RUN_PREFIX = f"{BUCKET}/runs/{EXP_DIR.name}"
SERVICE_ACCOUNT = f"presto-wave-l-20261229@{PROJECT}.iam.gserviceaccount.com"
SUBNET = "parakeet-bench-us-central1"
IMAGE = "pytorch-2-9-cu129-ubuntu-2404-nvidia-580-v20261215"
ZONES = ("us-central1-c", "us-central1-a", "us-central1-b")
V17_REL_DIR = "2026-12-30_hitlist-v17-schema10"
WORKLOAD_LABEL = "presto-wave-m1-20261229"

# Wave M Anchor overrides vs. WAVE_L_BASE_ARGS:
#   - Locks proven 250-step winners P3 (--register-preserving-presentation) & P4 (--core-relative-recognition)
#   - Lowers peak LR 8e-4 -> 5.5e-4 (wsd_decay_frac=0.35) + aux_every_k_steps=1 (2x APC = 256/step)
#     to eliminate L0@1000's late causality drift while running on Hitlist v17 (schema=10).
WAVE_M_ANCHOR_OVERRIDES: list[str] = [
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
]

WAVE_M1_ARMS: dict[str, tuple[str, list[str], list[str], str]] = {
    "M0": (
        "M0_anchor_G1_P3P4_v17_1k_s42",
        [],
        [],
        "Anchor (v17 compatible control): G1 + P3 + P4, bs=4096, 50:1 SB, Langmuir/Hill, "
        "MSAssayLayer, separate NK head, lr=5.5e-4, aux_every=1, sinusoidal, logmeanexp",
    ),
    "M0a": (
        "M0a_mixed_aff_disp_v17_1k_s42",
        ["--mixed-affinity-dispersion"],
        [],
        "Idea 0A: single-factor regularized nuisance log-variance on v17 affinity_mixed "
        "(shared canonical affinity mean, zero detector claim)",
    ),
    "M0b": (
        "M0b_band_intervals_v17_1k_s42",
        ["--apply-curated-band-intervals"],
        [],
        "Idea 0B: single-factor exact Gaussian/Tobit interval-censored likelihood on 377 "
        "primary-source-verified Class II fluorescence band rows (PMID 30828331 & 26090577)",
    ),
    "M1a": (
        "M1a_rope_closed_only_v17_1k_s42",
        ["--sequence-pos-encoding", "rope"],
        [],
        "Idea 1A: single-factor pure shift-equivariant 1D RoPE SequenceEncoder + closed-only/MS "
        "DualTerminusEncoder (P1 at 1,000 steps)",
    ),
    "M1b": (
        "M1b_rope_closed_early_term_v17_1k_s42",
        ["--sequence-pos-encoding", "rope_closed_early_term"],
        [],
        "Idea 1B: single-factor pure shift-equivariant 1D RoPE on Class II (exact 0.0 terminus) "
        "+ discrete closed-groove (d_N, d_C, L) slots & extra closed-only RoPE SA on Class I",
    ),
    "M2a": (
        "M2a_logsumexp_bag_v17_1k_s42",
        ["--bag-agg-mode", "logsumexp"],
        [],
        "Idea 2A: single-factor exact additive multi-allele logsumexp bag aggregation (L4)",
    ),
    "M2b": (
        "M2b_locus_weighted_lse_v17_1k_s42",
        ["--bag-agg-mode", "locus_weighted_logsumexp"],
        [],
        "Idea 2B: single-factor sequence-grounded bag-centered relative MHC locus expression "
        "prior inside logsumexp (exact 0.0 on monoallelic & single-locus IP bags)",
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
    ap = argparse.ArgumentParser(description="Wave M-Part 1 (v17, 1k steps) GCP H100 Launcher")
    ap.add_argument("--arms", default="M0,M0a,M0b,M1a,M1b,M2a,M2b", help="Comma-separated arms")
    ap.add_argument("--max-run-seconds", type=int, default=21600, help="Hard VM lifetime cap (6h)")
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/presto-wave-m1-20261229-stage"))
    ap.add_argument("--launch", action="store_true", help="Upload package & create GCP H100 VMs")
    ap.add_argument(
        "--reuse-package",
        action="store_true",
        help="Reuse already-uploaded package.tar.gz digest from launch.json without re-uploading",
    )
    args = ap.parse_args()

    selected = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in selected:
        if a not in WAVE_M1_ARMS:
            raise ValueError(f"Unknown arm {a!r}; choose from {sorted(WAVE_M1_ARMS)}")

    inputs_meta = json.loads((EXP_DIR / "results" / "inputs-tar.json").read_text(encoding="utf-8"))
    commit = _git("rev-parse", "HEAD").decode().strip()

    sig = inspect.signature(_unwrap_runner_fn())
    base_m = _apply_overrides(WAVE_L_BASE_ARGS, WAVE_M_ANCHOR_OVERRIDES, [])
    arms_spec: dict[str, dict[str, Any]] = {}
    for arm_key, (run_name, ov, rem, desc) in WAVE_M1_ARMS.items():
        tokens = _apply_overrides(base_m, ov, rem) + [
            "--run-name",
            run_name,
            "--hitlist-export-dir",
            V17_REL_DIR,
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

    launch_meta: dict[str, Any] = {
        "experiment_id": EXP_DIR.name,
        "agent": "Antigravity",
        "project": PROJECT,
        "bucket_uri": BUCKET,
        "run_prefix_uri": RUN_PREFIX,
        "git_commit": commit,
        "hitlist_release": V17_REL_DIR,
        "hitlist_schema_version": int(inputs_meta["hitlist_schema_version"]),
        "requested_gpu": "H100",
        "machine_type": "a3-highgpu-1g",
        "provisioning_model": "FLEX_START",
        "max_run_seconds": int(args.max_run_seconds),
        "inputs_gcs_uri": str(inputs_meta["gcs_uri"]),
        "inputs_tar_sha256": str(inputs_meta["sha256"]),
        "test_accessed": False,
        "arms": arms_spec,
    }
    args.work_dir.mkdir(parents=True, exist_ok=True)
    if args.reuse_package and (REPRO_DIR / "launch.json").is_file():
        prev_meta = json.loads((REPRO_DIR / "launch.json").read_text(encoding="utf-8"))
        pkg_sha = str(prev_meta["package_sha256"])
        pkg_tar = args.work_dir / "package.tar.gz"
        print(
            f"[wave-m1-gcp] Reusing uploaded package.tar.gz (package_sha={pkg_sha[:12]}...)",
            flush=True,
        )
    else:
        pkg_tar, pkg_sha = _package_code(args.work_dir, launch_meta)
        launch_meta["package_sha256"] = pkg_sha
        (REPRO_DIR / "launch.json").write_text(
            json.dumps(launch_meta, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"[wave-m1-gcp] Preflight PASSED for all {len(WAVE_M1_ARMS)} arms "
            f"(commit={commit[:8]}, v17 schema={inputs_meta['hitlist_schema_version']}, "
            f"package_sha={pkg_sha[:12]}...)",
            flush=True,
        )

    if not args.launch:
        print("[wave-m1-gcp] Dry-run complete (pass --launch to upload package & start VMs).")
        return

    if not args.reuse_package:
        subprocess.run(
            ["gcloud", "storage", "cp", str(pkg_tar), f"{RUN_PREFIX}/shared/package.tar.gz"],
            check=True,
            env={**os.environ, "CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED": "False"},
        )
        print(f"[wave-m1-gcp] Uploaded {RUN_PREFIX}/shared/package.tar.gz", flush=True)

    startup_tpl = (REPRO_DIR / "startup.sh").read_text(encoding="utf-8")
    receipts_dir = EXP_DIR / "results" / "instances"
    receipts_dir.mkdir(parents=True, exist_ok=True)

    def _launch_one(idx_arm: tuple[int, str]) -> None:
        arm_idx, arm = idx_arm
        vm_name = f"presto-wm1-{arm.lower()}-20261229"
        existing = subprocess.check_output(
            [
                "gcloud",
                "compute",
                "instances",
                "list",
                f"--project={PROJECT}",
                f"--filter=name={vm_name}",
                "--format=value(name)",
            ],
            text=True,
        ).strip()
        if existing:
            print(f"[wave-m1-gcp] Skipping {arm}: instance {vm_name} already exists.", flush=True)
            return

        start_sh = args.work_dir / f"start_{arm}.sh"
        start_sh.write_text(
            startup_tpl.replace("__ARM__", arm)
            .replace("__BUCKET__", BUCKET)
            .replace("__RUN_PREFIX__", RUN_PREFIX)
            .replace("__INPUTS_URI__", str(inputs_meta["gcs_uri"]))
            .replace("__BUNDLE_DIGEST__", pkg_sha)
            .replace("__INPUTS_DIGEST__", str(inputs_meta["sha256"])),
            encoding="utf-8",
        )
        rot_zones = ZONES[arm_idx % len(ZONES) :] + ZONES[: arm_idx % len(ZONES)]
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
                f"--labels=workload={WORKLOAD_LABEL},arm={arm.lower()}",
                "--format=json(name,zone,status,creationTimestamp,machineType,scheduling)",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0:
                (receipts_dir / f"{arm}.json").write_text(res.stdout, encoding="utf-8")
                print(f"[wave-m1-gcp] CREATED {vm_name} in {zone}!", flush=True)
                created = True
                break
            check_now = subprocess.check_output(
                [
                    "gcloud",
                    "compute",
                    "instances",
                    "list",
                    f"--project={PROJECT}",
                    f"--filter=name={vm_name}",
                    "--format=value(zone)",
                ],
                text=True,
            ).strip()
            if check_now:
                print(
                    f"[wave-m1-gcp] {vm_name} exists in {check_now} despite CLI error; skipping fallback.",
                    flush=True,
                )
                created = True
                break
            print(
                f"[wave-m1-gcp] {arm} in {zone} failed (rc={res.returncode}): "
                f"{res.stderr.strip()[-300:]}",
                flush=True,
            )
        if not created:
            print(
                f"[wave-m1-gcp] WARNING: Could not allocate {vm_name} in any zone {rot_zones}",
                flush=True,
            )

    with ThreadPoolExecutor(max_workers=len(selected)) as pool:
        list(pool.map(_launch_one, enumerate(selected)))


if __name__ == "__main__":
    main()
