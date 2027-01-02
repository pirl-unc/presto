"""Read the submitted pair's progress and committed artifacts. No training calls."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import median

import modal

from prepare import HERE, PIN, VARIANTS, save

RESULTS = HERE.parent / "results"


def collect(receipt, volume, arm, pull_step):
    call = modal.FunctionCall.from_id(receipt["calls"][arm])
    graph = call.get_call_graph()
    state = {node.status.name for node in graph}
    tasks = sorted({node.task_id for node in graph if node.task_id})
    prefix = f'{receipt["namespace"]}/{arm}'
    result = dict(tasks=tasks, calls=sorted(state))
    try:
        current = json.loads(b"".join(volume.read_file(prefix + "/progress.json")))
    except FileNotFoundError:
        return result
    if current.get("arm") != arm or current["revision"] != PIN or current["test_accessed"]:
        raise RuntimeError("Progress outside pinned experiment")
    result.update(current)
    if not current.get("run_id"):
        return result
    rid = current["run_id"]
    if not rid.startswith(f"register_{arm}_") or Path(rid).name != rid:
        raise ValueError("Invalid run ID")
    dest = RESULTS / "runs" / arm
    dest.mkdir(parents=True, exist_ok=True)
    for file in ("telemetry.jsonl", "val_trajectory.jsonl", "summary.json"):
        if file == "summary.json" and current["state"] != "complete":
            continue
        blob = b"".join(volume.read_file(f"{prefix}/{rid}/{file}"))
        rows = (
            [json.loads(blob)]
            if file.endswith(".json")
            else list(map(json.loads, blob.splitlines()))
        )
        if not rows or any(r["run_id"] != rid for r in rows):
            raise ValueError(f"Mismatched {file}")
        if file == "telemetry.jsonl":
            result["latest_step"] = rows[-1]["step"]
            result["latest_loss"] = rows[-1]["loss_total"]
            result["median_seconds_per_step"] = median(r["s_per_step"] for r in rows[-20:])
            result["max_sampled_vram_gb"] = max(r["vram_gb"] for r in rows)
            if not all(math.isfinite(r["loss_total"]) for r in rows):
                raise ArithmeticError("Nonfinite loss on telemetry")
        if file == "val_trajectory.jsonl":
            if any(r["seed"] != 42 or r["arch_variant"] != VARIANTS[arm] for r in rows):
                raise ValueError("Wrong validation arm")
            result["validated"] = sorted({r["step"] for r in rows})
        (dest / file).write_bytes(blob)
    if pull_step:
        if pull_step not in result["validated"] or pull_step > current["step"]:
            raise ValueError(f"{arm} has no committed checkpoint for {pull_step}")
        target = dest / f"step-{pull_step:05d}.pt"
        if not target.exists():
            partial = target.with_suffix(".partial")
            with partial.open("wb") as stream:
                for data in volume.read_file(f"{prefix}/{rid}/{target.name}"):
                    stream.write(data)
            partial.replace(target)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=int, default=0)
    args = parser.parse_args()
    receipt = json.loads((RESULTS / "submission.json").read_text())
    if Path(receipt["namespace"]).parent != Path(HERE.parent.name):
        raise ValueError("Unexpected namespace")
    volume = modal.Volume.from_name("presto-checkpoints", create_if_missing=False)
    arms = {}
    status = dict(
        checked_at=datetime.now(timezone.utc).isoformat(), app=receipt["app_id"], arms=arms
    )
    for arm in VARIANTS:
        value = collect(receipt, volume, arm, args.checkpoint)
        arms[arm] = value
        print(arm, value, flush=True)
    save(RESULTS / "progress.json", status)


if __name__ == "__main__":
    main()
