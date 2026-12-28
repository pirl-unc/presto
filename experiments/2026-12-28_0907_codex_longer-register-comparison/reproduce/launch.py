"""Run a pinned pair serially. The default path is a local dry run."""

import argparse
import hashlib
import json
import uuid

from longer_register_worker import worker
from prepare import HERE, PIN, V16, VARIANTS, package, recipe, save

TIMEOUT = 27_000
STARTUP = 900
# Allow eight full CPU cores in the cost estimate even if billed at half that count.
RATE = 0.001192 + 8 * 0.0000131 + 96 * 0.00000222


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
            hashlib.sha256((HERE / "longer_register_worker.py").read_bytes()).hexdigest()
            == cfg["worker_sha256"],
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
    calls: dict[str, str] = {}
    details: dict[str, object] = dict(
        namespace=namespace,
        calls=calls,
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
        include_source=True,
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
            calls[arm] = call.object_id
            save(receipt, details)
            print(arm, call.object_id, flush=True)


if __name__ == "__main__":
    main()
