"""Package & launch 250-step Positional Encoding & Core-Relative Ablations on GCP H100s."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import io
import json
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
WAVE_L_DIR = REPO_ROOT / "experiments" / "2026-12-29_1700_antigravity_v9-wave-l-attempt2-gcp"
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
V16_REL_DIR = "2026-12-29_hitlist-v16-rebuilt"
WORKLOAD_LABEL = "presto-pos-enc-20261229"

POS_ENC_ARMS: dict[str, tuple[str, list[str], list[str], str]] = {
    "P0": (
        "P0_anchor_G1_v16_250_s42",
        ["--steps", "250", "--warmup-steps", "50", "--eval-every-steps", "250"],
        [],
        "Anchor G1 (bs=4096, 50:1 SB, Langmuir/Hill loading, separate NK head, MSAssayLayer, 250 steps)",
    ),
    "P1": (
        "P1_rope_terminus_gated_G1_v16_250_s42",
        [
            "--steps",
            "250",
            "--warmup-steps",
            "50",
            "--eval-every-steps",
            "250",
            "--sequence-pos-encoding",
            "rope",
        ],
        [],
        "Single-factor: shift-equivariant 1D RoPE SequenceEncoder + closed-only/MS DualTerminusEncoder",
    ),
    "P2": (
        "P2_core_rel_pfr_G1_v16_250_s42",
        [
            "--steps",
            "250",
            "--warmup-steps",
            "50",
            "--eval-every-steps",
            "250",
            "--core-relative-pfr-pos",
        ],
        [],
        "Single-factor: explicit P-1/P-2/P-3+ & P10/P11/P12+ core-relative PFRGrooveRimAttention",
    ),
    "P3": (
        "P3_reg_preserving_pres_G1_v16_250_s42",
        [
            "--steps",
            "250",
            "--warmup-steps",
            "50",
            "--eval-every-steps",
            "250",
            "--register-preserving-presentation",
        ],
        [],
        "Single-factor: register-preserving Stage 3 presentation & HLA-DM editing (grand-canonical Langmuir)",
    ),
    "P4": (
        "P4_core_rel_recog_G1_v16_250_s42",
        [
            "--steps",
            "250",
            "--warmup-steps",
            "50",
            "--eval-every-steps",
            "250",
            "--core-relative-recognition",
        ],
        [],
        "Single-factor: 20-slot core-relative coordinates into detached NK & TCR peptide cross-attention",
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
    shutil.copy2(WAVE_L_DIR / "results" / "input-sha256.json", pkg_dir / "input-sha256.json")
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
    ap = argparse.ArgumentParser(description="250-step Positional Encoding & Core-Relative Launcher")
    ap.add_argument("--arms", default="P0,P1,P2,P3,P4", help="Comma-separated arms")
    ap.add_argument("--max-run-seconds", type=int, default=7200, help="Hard VM lifetime cap (2h)")
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/presto-pos-enc-20261229-stage"))
    ap.add_argument("--launch", action="store_true", help="Upload package & create GCP H100 VMs")
    args = ap.parse_args()

    selected = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in selected:
        if a not in POS_ENC_ARMS:
            raise ValueError(f"Unknown arm {a!r}; choose from {sorted(POS_ENC_ARMS)}")

    inputs_meta = json.loads((WAVE_L_DIR / "results" / "inputs-tar.json").read_text(encoding="utf-8"))
    commit = _git("rev-parse", "HEAD").decode().strip()

    sig = inspect.signature(_unwrap_runner_fn())
    arms_spec: dict[str, dict[str, Any]] = {}
    for arm_key, (run_name, ov, rem, desc) in POS_ENC_ARMS.items():
        tokens = _apply_overrides(WAVE_L_BASE_ARGS, ov, rem) + [
            "--run-name",
            run_name,
            "--hitlist-export-dir",
            V16_REL_DIR,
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
        "requested_gpu": "H100",
        "machine_type": "a3-highgpu-1g",
        "provisioning_model": "FLEX_START",
        "max_run_seconds": int(args.max_run_seconds),
        "inputs_tar_sha256": inputs_meta["sha256"],
        "test_accessed": False,
        "arms": arms_spec,
    }
    args.work_dir.mkdir(parents=True, exist_ok=True)
    pkg_tar, pkg_sha = _package_code(args.work_dir, launch_meta)
    launch_meta["package_sha256"] = pkg_sha
    (REPRO_DIR / "launch.json").write_text(json.dumps(launch_meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[pos-enc-gcp] Preflight PASSED for all 5 arms (commit={commit[:8]}, "
        f"package_sha={pkg_sha[:12]}...)",
        flush=True,
    )

    if not args.launch:
        print("[pos-enc-gcp] Dry-run complete (pass --launch to upload package & start VMs).")
        return

    subprocess.run(
        ["gcloud", "storage", "cp", str(pkg_tar), f"{RUN_PREFIX}/shared/package.tar.gz"],
        check=True,
    )
    print(f"[pos-enc-gcp] Uploaded {RUN_PREFIX}/shared/package.tar.gz", flush=True)

    startup_tpl = (REPRO_DIR / "startup.sh").read_text(encoding="utf-8")
    receipts_dir = EXP_DIR / "results" / "instances"
    receipts_dir.mkdir(parents=True, exist_ok=True)

    for arm in selected:
        vm_name = f"presto-pos-enc-{arm.lower()}-20261229"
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
            print(f"[pos-enc-gcp] Skipping {arm}: instance {vm_name} already exists.", flush=True)
            continue

        start_sh = args.work_dir / f"start_{arm}.sh"
        start_sh.write_text(
            startup_tpl.replace("__ARM__", arm)
            .replace("__BUCKET__", BUCKET)
            .replace("__RUN_PREFIX__", RUN_PREFIX)
            .replace("__BUNDLE_DIGEST__", pkg_sha)
            .replace("__INPUTS_DIGEST__", str(inputs_meta["sha256"])),
            encoding="utf-8",
        )
        created = False
        for zone in ZONES:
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
                print(f"[pos-enc-gcp] CREATED {vm_name} in {zone}!", flush=True)
                created = True
                break
            # Guard against client read-timeout after GCP already created the instance!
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
                    f"[pos-enc-gcp] {vm_name} exists in {check_now} despite CLI error; skipping fallback.",
                    flush=True,
                )
                created = True
                break
            print(
                f"[pos-enc-gcp] {arm} in {zone} failed (rc={res.returncode}): "
                f"{res.stderr.strip()[-300:]}",
                flush=True,
            )
        if not created:
            print(f"[pos-enc-gcp] WARNING: Could not allocate {vm_name} in any zone {ZONES}", flush=True)


if __name__ == "__main__":
    main()
