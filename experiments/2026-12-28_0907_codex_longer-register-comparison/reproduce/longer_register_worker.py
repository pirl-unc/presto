"""Modal worker for one arm of the bounded register comparison."""

from pathlib import Path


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
