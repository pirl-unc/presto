"""Run the bundled G1 job and publish self-contained atomic recovery snapshots."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import time

import torch

from presto.scripts import runplz_presto_v6 as runner


def cp(src, dst):
    for pause in (0, 5, 20):
        time.sleep(pause)
        if (
            subprocess.run(["gcloud", "storage", "cp", "--quiet", str(src), str(dst)]).returncode
            == 0
        ):
            return
    raise RuntimeError(f"Unable to transfer {src}")


root = Path(__file__).resolve().parent
output = root / "output"
output.mkdir(exist_ok=True)
os.environ["RUNPLZ_OUT"] = str(output)
cfg = json.loads((root / "launch.json").read_text())
bucket = "gs://" + cfg["bucket"]
args = cfg["training_args"]
gpu = torch.cuda.get_device_name()
mem = torch.cuda.get_device_properties(0).total_memory / 2**30
if (
    torch.cuda.device_count() != 1
    or cfg["requested_gpu"] not in gpu
    or mem < 75
    or not torch.cuda.is_bf16_supported()
):
    raise RuntimeError(f"Invalid GPU {gpu}, {mem} GiB")
print("Runtime", gpu, mem, torch.__version__, torch.version.cuda, flush=True)
for path, expected in json.loads((root / "input-sha256.json").read_text()).items():
    with (Path(args["local_data_dir"]) / path).open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected:
            raise RuntimeError(f"Input mismatch {path}")

runner.EXP_NAME = "g1-epoch-ce8f"
save = runner.save_v6_checkpoint
recovery = root / "resume.tar"
if recovery.exists():
    with tarfile.open(recovery) as archive:
        archive.extractall(output, filter="data")


def snapshot(path, **kwargs):
    if not path.is_relative_to(output):
        raise ValueError("Unexpected output destination")
    save(path, **kwargs)
    step = kwargs["step"]
    # Publish the cursor, optimizer and logs as one GCS object. Pre-eval and
    # post-eval versions of the same step replace each other atomically.
    tmp = root / "checkpoint.tar"
    with tarfile.open(tmp, "w") as tf:
        for file in path.parent.iterdir():
            if file == path or file.suffix in (".json", ".jsonl"):
                tf.add(file, arcname=file.relative_to(output))
    cp(tmp, f"{bucket}/snapshots/step-{step:05d}.tar")
    tmp.unlink()
    print(f"Saved atomic checkpoint at {step}", flush=True)


runner.save_v6_checkpoint = snapshot
runner.run_presto_v6(**args)
(summary_path,) = output.glob("*/summary.json")
summary = json.loads(summary_path.read_text())
stats = summary["ligand_epoch"]
if not (
    stats["complete"]
    and stats["unique"] == cfg["eligible"]
    and stats["plan"] == json.loads((root / "preflight.json").read_text())["plan"]
):
    raise RuntimeError("Ligand coverage is incomplete")
for file in summary_path.parent.iterdir():
    if file.suffix in (".json", ".jsonl", ".npz", ".parquet"):
        cp(file, f"{bucket}/result/{file.name}")
print("TRAINING_COMPLETE", stats, flush=True)
