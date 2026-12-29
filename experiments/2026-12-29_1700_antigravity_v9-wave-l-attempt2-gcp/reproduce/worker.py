"""Run one Wave L Attempt 2 arm on a GCP H100 VM with atomic 100-step GCS snapshots."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import time

import torch

from presto.scripts import runplz_presto_v6 as runner


def cp(src: Path, dst: str) -> None:
    for pause in (0, 5, 20):
        if pause:
            time.sleep(pause)
        if (
            subprocess.run(["gcloud", "storage", "cp", "--quiet", str(src), str(dst)]).returncode
            == 0
        ):
            return
    raise RuntimeError(f"Unable to transfer {src} -> {dst}")


def main() -> None:
    root = Path(__file__).resolve().parent
    arm = os.environ["PRESTO_WAVE_L_ARM"].strip()
    output = root / "output"
    output.mkdir(exist_ok=True)
    os.environ["RUNPLZ_OUT"] = str(output)

    cfg = json.loads((root / "launch.json").read_text(encoding="utf-8"))
    arm_cfg = cfg["arms"][arm]
    run_prefix = str(cfg.get("run_prefix_uri") or cfg["bucket_uri"]).rstrip("/")
    arm_prefix = f"{run_prefix}/arms/{arm}"
    args = dict(arm_cfg["training_args"])

    gpu = torch.cuda.get_device_name()
    mem = torch.cuda.get_device_properties(0).total_memory / 2**30
    if (
        torch.cuda.device_count() != 1
        or "H100" not in gpu
        or mem < 75
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError(f"Unexpected GPU {gpu} ({mem:.1f} GiB)")
    print(
        f"[wave-l:{arm}] Runtime: {gpu} ({mem:.1f} GiB), "
        f"torch={torch.__version__} cuda={torch.version.cuda}",
        flush=True,
    )

    input_root = Path(args["local_data_dir"])
    for rel_path, expected in json.loads((root / "input-sha256.json").read_text()).items():
        with (input_root / rel_path).open("rb") as fh:
            if hashlib.file_digest(fh, "sha256").hexdigest() != expected:
                raise RuntimeError(f"Input SHA-256 mismatch: {rel_path}")
    print(f"[wave-l:{arm}] Verified all input SHA-256 digests cleanly.", flush=True)

    runner.EXP_NAME = "wave-l-attempt2-gcp"
    orig_save = runner.save_v6_checkpoint

    recovery = root / "resume.tar"
    if recovery.is_file():
        with tarfile.open(recovery) as archive:
            archive.extractall(output, filter="data")
        print(f"[wave-l:{arm}] Extracted recovery snapshot from {recovery}", flush=True)

    def atomic_snapshot(path: Path, **kwargs: object) -> None:
        if not path.is_relative_to(output):
            raise ValueError(f"Unexpected checkpoint path: {path}")
        orig_save(path, **kwargs)
        step = int(kwargs["step"])  # type: ignore[arg-type]
        tmp = root / f"checkpoint_{step:05d}.tar"
        with tarfile.open(tmp, "w") as tf:
            for item in path.parent.iterdir():
                if item == path or item.suffix in (".json", ".jsonl", ".npz"):
                    tf.add(item, arcname=item.relative_to(output))
        cp(tmp, f"{arm_prefix}/snapshots/step-{step:05d}.tar")
        tmp.unlink(missing_ok=True)
        print(f"[wave-l:{arm}] Published atomic GCS snapshot step={step}", flush=True)

    runner.save_v6_checkpoint = atomic_snapshot
    run_fn = runner.run_presto_v6
    for attr in ("fn", "func", "__wrapped__"):
        if hasattr(run_fn, attr):
            run_fn = getattr(run_fn, attr)
    run_fn(**args)

    summaries = list(output.glob("*/summary.json"))
    if not summaries:
        raise RuntimeError("Training exited without writing summary.json")
    summary_dir = summaries[0].parent
    for item in sorted(summary_dir.iterdir()):
        if item.is_file() and item.suffix in (".json", ".jsonl", ".npz", ".parquet"):
            cp(item, f"{arm_prefix}/result/{item.name}")
    print(f"[wave-l:{arm}] TRAINING_COMPLETE uploaded to {arm_prefix}/result/", flush=True)


if __name__ == "__main__":
    main()
