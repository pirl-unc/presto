"""One isolated arm per fresh process, with the unmodified G1 schedule and validation-only replay."""

import functools
import hashlib
import json
import operator
import os
import pickle
import subprocess
import tarfile
import time
from pathlib import Path

import joint
import numpy as np
import torch
from presto.scripts import runplz_presto_v6 as runner

root = Path(__file__).resolve().parent
arm = joint.ARM
run = root / arm
output = run / "output"
cfg = json.loads((root / "launch.json").read_text())
prefix = f"gs://{cfg['bucket']}/{os.environ.get('ATTEMPT')}/{arm}"


def cp(file, key):
    for pause in (0, 5, 15):
        time.sleep(pause)
        if (
            subprocess.run(
                ["gcloud", "storage", "cp", "--quiet", str(file), prefix + "/" + key], check=False
            ).returncode
            == 0
        ):
            return
    raise RuntimeError(f"Could not transfer {key}")


def predict(model, rows):
    mode = model.training
    out = []
    model.eval()
    try:
        with torch.no_grad():
            for offset in range(0, len(rows), 64):
                chunk = model.forward_batch(rows[offset : offset + 64], compute_receptors=False)
                assert min(chunk["row_best_q0"]) >= 0
                index = [chunk["cand_pair_ids"][i] for i in chunk["row_best_q0"]]
                kd = chunk["q0"]["log10_kd"][index]
                out.append(
                    torch.stack(
                        [
                            x.float().flatten()
                            for x in (chunk["primary_values"], chunk["primary_log_var"], kd)
                        ],
                        dim=1,
                    )
                    .cpu()
                    .numpy()
                )
    finally:
        model.train(mode)
    result = np.concatenate(out)
    assert result.shape == (len(rows), 3) and np.isfinite(result).all()
    return result


def publish(path, step, final=False):
    with tarfile.open("metrics.tgz", "w:gz") as f:
        for folder in [run, path.parent]:
            for item in folder.iterdir():
                if item.is_file() and item.suffix in (".json", ".jsonl", ".npz"):
                    f.add(item, arcname=item.name)
    cp("metrics.tgz", "metrics.tgz")
    if not final:
        with tarfile.open("snapshot.tar", "w") as f:
            for file in path.parent.iterdir():
                if file == path or file.suffix in (".json", ".jsonl"):
                    f.add(file, arcname=file.relative_to(output))
        cp("snapshot.tar", f"snapshots/step-{step:05d}.tar")
    print("PUBLISHED", arm, step, flush=True)


def main():
    start = time.time()
    output.mkdir(parents=True, exist_ok=False)
    os.chdir(run)
    os.environ["RUNPLZ_OUT"] = str(output)
    args = cfg["training_args"]
    args["run_name"] += "_" + arm.lower()
    gpu = torch.cuda.get_device_name()
    mem = torch.cuda.get_device_properties(0).total_memory / 2**30
    assert (
        torch.cuda.device_count() == 1
        and "H100" in gpu
        and mem > 75
        and torch.cuda.is_bf16_supported()
    )
    print("RUNTIME", arm, gpu, mem, torch.__version__, torch.version.cuda, flush=True)
    torch.backends.cuda.enable_cudnn_sdp(False)
    if arm == "C0":
        for path, expected in json.loads((root / "input-sha256.json").read_text()).items():
            with (Path(args["local_data_dir"]) / path).open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == expected, path
    rows = pickle.loads((root / "val.pickle").read_bytes())
    save = runner.save_v6_checkpoint
    evaluate = runner.evaluate_v6_suites

    def validation(model, **kwargs):
        result = evaluate(model, **kwargs)
        step = kwargs["step_num"]
        with torch.random.fork_rng():
            assay, lv, kd = predict(model, rows).T
        np.savez_compressed(f"ic50-{step}.npz", assay=assay, lv=lv, kd=kd)
        return result

    def snapshot(path, **kwargs):
        save(path, **kwargs)
        step = kwargs["step"]
        if len(kwargs["val_history"]) == step // 100:
            with Path("clock.jsonl").open("a") as fh:
                fh.write(
                    json.dumps({"step": step, "wall": time.time() - start, "start": start}) + "\n"
                )
            publish(path, step)

    runner.save_v6_checkpoint = snapshot
    runner.evaluate_v6_suites = validation
    joint.install()
    runner.run_presto_v6(**args)
    (summary,) = output.glob("*/summary.json")
    stats = json.loads(summary.read_text())["ligand_epoch"]
    assert stats["steps"] == 500 and sum(stats["unique"]) == 512000 and not stats["complete"]
    assert len(Path("exposure.jsonl").read_text().splitlines()) == 500
    assert functools.reduce(
        operator.iadd, [json.loads(Path(f"deck-{i}.json").read_text()) for i in (1, 2)], []
    ) == json.loads((root / "decks.json").read_text())
    publish(summary, 500, True)
    print("ARM_COMPLETE", arm, stats, time.time() - start, flush=True)


if __name__ == "__main__":
    main()
