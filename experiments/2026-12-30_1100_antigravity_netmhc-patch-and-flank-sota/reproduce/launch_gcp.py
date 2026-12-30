"""Package & launch the 60-vCPU GCP Spot worker for NetMHCpan 4.2 & NetMHCIIpan 4.3 rescoring."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tomllib
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = Path(__file__).resolve().parents[1]
REPRO_DIR = Path(__file__).resolve().parent

PROJECT = "lccc-rubinsteyn-vincent-labs"
BUCKET = "gs://pirl-presto"
RUN_PREFIX = f"{BUCKET}/runs/{EXP_DIR.name}"
SERVICE_ACCOUNT = f"presto-wave-l-20261229@{PROJECT}.iam.gserviceaccount.com"
SUBNET = "parakeet-bench-us-central1"
IMAGE = "pytorch-2-9-cu129-ubuntu-2404-nvidia-580-v20261215"
ZONES = ("us-central1-c", "us-central1-a", "us-central1-b")
V17_REL_DIR = "2026-12-30_hitlist-v17-schema10"
EVAL_ASSETS_URI = f"{BUCKET}/shared/eval_assets/2026-12-30_disjoint-eval-assets.tar.gz"
EVAL_ASSETS_SHA256 = "eb316a4b2769ad64cec61ba07e62125892cbf16504997a69dd31a4ad4a256d84"
NETMHC_URI = f"{BUCKET}/shared/netmhc-bundle/2026-12-30_netmhc-4.2cef-4.3bhk-linux-x86_64.tar.gz"
NETMHC_SHA256 = "9697f83e1384735d02fc97462a33413b3a9012ceaa82450eeb0cc7db67efe0d9"
WORKLOAD_LABEL = "presto-netmhc-sota-20261230"

SITE_PKGS = Path("/Users/iskander/code/shared-virtual-env/lib/python3.12/site-packages")
MHCTOOLS_SRC = Path("/Users/iskander/code/mhctools/mhctools")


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

    # Vendor pure-Python mhctools (v4.52.36) + its 3 tiny pure-Python deps (serializable,
    # platformdirs, datacache) so the remote offline VM has 100% exact mhctools context/versioning!
    vendor_dir = pkg_dir / "vendor"
    vendor_dir.mkdir(parents=True, exist_ok=True)
    ign = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".DS_Store")
    shutil.copytree(MHCTOOLS_SRC, vendor_dir / "mhctools", ignore=ign)
    for dep_name in ("serializable", "platformdirs", "datacache"):
        shutil.copytree(SITE_PKGS / dep_name, vendor_dir / dep_name, ignore=ign)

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
            "vendor",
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
    ap = argparse.ArgumentParser(description="Remote 60-vCPU GCP NetMHC patch & flank benchmark")
    ap.add_argument("--machine-type", default="c2-standard-60")
    ap.add_argument("--max-run-seconds", type=int, default=3600)
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/presto-netmhc-sota-20261230-stage"))
    ap.add_argument("--launch", action="store_true")
    args = ap.parse_args()

    inputs_meta = json.loads((EXP_DIR / "results" / "inputs-tar.json").read_text(encoding="utf-8"))
    commit = _git("rev-parse", "HEAD").decode().strip()
    mhctools_commit = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=MHCTOOLS_SRC.parent)
        .decode()
        .strip()
    )
    launch_meta: dict[str, Any] = {
        "experiment_id": EXP_DIR.name,
        "agent": "Antigravity",
        "project": PROJECT,
        "bucket_uri": BUCKET,
        "run_prefix_uri": RUN_PREFIX,
        "git_commit": commit,
        "mhctools_commit": mhctools_commit,
        "hitlist_release": V17_REL_DIR,
        "hitlist_schema_version": int(inputs_meta["hitlist_schema_version"]),
        "machine_type": str(args.machine_type),
        "provisioning_model": "SPOT",
        "max_run_seconds": int(args.max_run_seconds),
        "inputs_gcs_uri": str(inputs_meta["gcs_uri"]),
        "inputs_tar_sha256": str(inputs_meta["sha256"]),
        "eval_assets_gcs_uri": EVAL_ASSETS_URI,
        "eval_assets_sha256": EVAL_ASSETS_SHA256,
        "netmhc_gcs_uri": NETMHC_URI,
        "netmhc_sha256": NETMHC_SHA256,
        "test_accessed": False,
    }
    args.work_dir.mkdir(parents=True, exist_ok=True)
    pkg_tar, pkg_sha = _package_code(args.work_dir, launch_meta)
    launch_meta["package_sha256"] = pkg_sha
    (REPRO_DIR / "launch.json").write_text(
        json.dumps(launch_meta, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[netmhc-sota] Preflight PASSED (presto={commit[:8]}, mhctools={mhctools_commit[:8]}, "
        f"pkg={pkg_tar.stat().st_size / 1e6:.2f} MB sha={pkg_sha[:12]}...)",
        flush=True,
    )
    if not args.launch:
        print("[netmhc-sota] Dry-run complete (pass --launch to start GCP Spot VM).")
        return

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
    print(f"[netmhc-sota] Uploaded {RUN_PREFIX}/shared/package.tar.gz", flush=True)

    startup_tpl = (REPRO_DIR / "startup.sh").read_text(encoding="utf-8")
    receipts_dir = EXP_DIR / "results" / "instances"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    for only_cls, z_pref in (("I", ("us-central1-c", "us-central1-a", "us-central1-b")), ("II", ("us-central1-a", "us-central1-c", "us-central1-b"))):
        start_sh = args.work_dir / f"startup_netmhc_class{only_cls}.sh"
        start_sh.write_text(
            startup_tpl.replace("__BUCKET__", BUCKET)
            .replace("__RUN_PREFIX__", RUN_PREFIX)
            .replace("__ONLY_CLASS__", only_cls)
            .replace("__INPUTS_URI__", str(inputs_meta["gcs_uri"]))
            .replace("__EVAL_ASSETS_URI__", EVAL_ASSETS_URI)
            .replace("__NETMHC_URI__", NETMHC_URI)
            .replace("__BUNDLE_DIGEST__", pkg_sha)
            .replace("__INPUTS_DIGEST__", str(inputs_meta["sha256"]))
            .replace("__EVAL_ASSETS_DIGEST__", EVAL_ASSETS_SHA256)
            .replace("__NETMHC_DIGEST__", NETMHC_SHA256),
            encoding="utf-8",
        )
        vm_name = f"presto-netmhc-c{only_cls.lower()}-20261230"
        created = False
        for zone in z_pref:
            cmd = [
                "gcloud",
                "compute",
                "instances",
                "create",
                vm_name,
                f"--project={PROJECT}",
                f"--zone={zone}",
                f"--machine-type={args.machine_type}",
                "--provisioning-model=SPOT",
                f"--max-run-duration={int(args.max_run_seconds)}s",
                "--instance-termination-action=DELETE",
                "--maintenance-policy=TERMINATE",
                "--no-restart-on-failure",
                "--no-address",
                f"--subnet={SUBNET}",
                "--image-project=deeplearning-platform-release",
                f"--image={IMAGE}",
                "--boot-disk-size=120GB",
                "--boot-disk-type=pd-balanced",
                "--boot-disk-auto-delete",
                f"--service-account={SERVICE_ACCOUNT}",
                "--scopes=storage-rw",
                "--metadata=block-project-ssh-keys=TRUE",
                f"--metadata-from-file=startup-script={start_sh}",
                f"--labels=workload={WORKLOAD_LABEL},mhc_class={only_cls.lower()}",
                "--format=json(name,zone,status,creationTimestamp,machineType,scheduling)",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0:
                (receipts_dir / f"class{only_cls}.json").write_text(res.stdout, encoding="utf-8")
                print(
                    f"[netmhc-sota] CREATED {vm_name} ({args.machine_type}) in {zone}!",
                    flush=True,
                )
                created = True
                break
            print(f"[netmhc-sota] Failed {vm_name} in {zone}: {res.stderr.strip()[:240]}", flush=True)
        if not created:
            raise RuntimeError(f"Failed to create {vm_name} in {z_pref}")


if __name__ == "__main__":
    main()
