"""Run a pinned pair serially. The default path is a local dry run."""

import argparse
import hashlib
import json
from pathlib import Path
import uuid

from prepare import HERE, PIN, V16, VARIANTS, package, recipe, save

TIMEOUT = 27_000
STARTUP = 900
# Allow eight full CPU cores in the cost estimate even if billed at half that count.
RATE = 0.001192 + 8 * 0.0000131 + 96 * 0.00000222


def worker(cfg, arm, archive, namespace):
    import hashlib
    import io
    import json
    import os
    import shutil
    import sys
    import tarfile
    import tempfile

    import modal
    import torch

    if hashlib.sha256(archive).hexdigest() != cfg["source_sha256"]:
        raise ValueError("Source archive hash mismatch")
    gpu = torch.cuda.get_device_name(0)
    gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    if torch.cuda.device_count() != 1 or "H100" not in gpu or gb < 75:
        raise RuntimeError(f"Expected one H100, got {gpu} with {gb:.2f} GiB")
    options = cfg["training_args"]
    data = Path("/volume") / options["hitlist_export_dir"]
    for needed in (
        "manifest.json",
        "structural_registers.parquet",
        "protected_embargo_peptides.json.gz",
    ):
        if not (data / needed).is_file():
            raise FileNotFoundError(data / needed)
    root = Path("/volume") / namespace / arm
    root.mkdir(exist_ok=True, parents=True)
    os.environ["RUNPLZ_OUT"] = str(root)
    volume = modal.Volume.from_name(cfg["volume"], create_if_missing=False)
    receipt = dict(
        arm=arm,
        gpu=gpu,
        memory_gib=gb,
        torch=str(torch.__version__),
        revision=cfg["revision"],
        test_accessed=False,
        state="starting",
    )
    print("Starting", receipt, root, flush=True)

    def record(**details):
        receipt.update(details)
        (root / "progress.json").write_text(json.dumps(receipt, indent=2) + "\n")
        volume.commit()

    with tempfile.TemporaryDirectory() as temp:
        with tarfile.open(fileobj=io.BytesIO(archive)) as source:
            source.extractall(temp, filter="data")
        sys.path.insert(0, temp)
        # No runplz package in this image. Use the runner's undecorated function
        # and built-in fallback, with output going directly to the mounted volume.
        from presto.scripts import runplz_presto_v6 as runner

        runner.EXP_NAME = f"{namespace}/{arm}"
        save_original = runner.save_v6_checkpoint

        def checkpoint(path, **kwargs):
            if not path.is_relative_to(root):
                raise RuntimeError("Checkpoint outside experiment root")
            save_original(path, **kwargs)
            step = int(kwargs["step"])
            snapshot = path.with_name(f"step-{step:05d}.pt")
            shutil.copyfile(path, snapshot.with_suffix(".partial"))
            snapshot.with_suffix(".partial").replace(snapshot)
            record(state="checkpoint", step=step, run_id=kwargs["run_id"])

        runner.save_v6_checkpoint = checkpoint
        record(state="loading")
        try:
            runner.run_presto_v6(
                **options,
                run_name=f"register_{arm}_{namespace.split('/')[-1]}",
                arch_variant=cfg["architectures"][arm],
            )
            if receipt.get("step") != options["steps"]:
                raise RuntimeError("Missing final checkpoint")
        except Exception as exc:
            record(state="failed", error=type(exc).__name__)
            raise
        record(state="complete")
        return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--launch-pair", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((HERE / "launch.json").read_text())
    archive, paths = package()
    if not all(
        (
            cfg["revision"] == PIN,
            cfg["architectures"] == VARIANTS,
            cfg["training_args"] == recipe(),
            cfg["volume"] == "presto-checkpoints",
            cfg["training_args"]["hitlist_export_dir"] == V16,
            cfg["test_accessed"] is False,
            hashlib.sha256(archive).hexdigest() == cfg["source_sha256"],
            cfg["requested_gpu"] == "H100!",
            len(paths) == cfg["python_files"],
        )
    ):
        raise RuntimeError("Manifest differs from the pinned pair")
    estimate = 2 * RATE * (TIMEOUT + STARTUP)
    if estimate >= 90:
        raise RuntimeError("Insufficient headroom for setup and storage")
    print(
        "Pinned",
        PIN,
        "heads",
        list(VARIANTS),
        "steps",
        cfg["training_args"]["steps"],
        "per arm, estimated time-limit compute USD",
        round(estimate, 2),
    )
    import modal

    receipt = HERE.parent / "results" / "submission.json"
    namespace = f"{HERE.parent.name}/{uuid.uuid4().hex[:12]}"
    details = dict(
        namespace=namespace,
        calls={},
        timeout=TIMEOUT,
        startup_timeout=STARTUP,
        rate=RATE,
        gpu="H100!",
        max_containers=1,
        estimated_compute_usd=estimate,
    )
    image = (
        modal.Image.from_registry("pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime")
        .apt_install("g++")
        .pip_install(
            "numpy",
            "pyarrow",
            "orjson",
            "pyyaml",
            "mhcgnomes>=3.107.2",
            "mhcseqs>=2.63.0",
            "scipy",
            "scikit-learn",
            "tqdm",
            "psutil",
            "pandas",
        )
        .run_commands("mhcseqs data install catalog")
    )
    volume = modal.Volume.from_name(cfg["volume"], create_if_missing=False)
    app = modal.App("presto-codex-register-duration")
    run = app.function(
        image=image,
        gpu="H100!",
        cpu=(8.0, 8.0),
        memory=(98304, 98304),
        timeout=TIMEOUT,
        startup_timeout=STARTUP,
        retries=0,
        max_containers=1,
        scaledown_window=2,
        single_use_containers=True,
        serialized=True,
        include_source=False,
        volumes={"/volume": volume},
        env={
            "PRESTO_GPU": "H100!",
            "PRESTO_MODAL_GPU": "H100!",
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        },
    )(worker)
    if not args.launch_pair:
        print("Dry run only. No upload or cloud tasks.")
        return

    # Claim before starting to avoid duplicate detached submissions.
    receipt.touch(exist_ok=False)
    save(receipt, details)
    with modal.enable_output(), app.run(detach=True):
        details["app_id"] = app.app_id
        save(receipt, details)
        for arm in VARIANTS:
            call = run.spawn(cfg, arm, archive, namespace)
            details["calls"][arm] = call.object_id
            save(receipt, details)
            print(arm, call.object_id, flush=True)


if __name__ == "__main__":
    main()
