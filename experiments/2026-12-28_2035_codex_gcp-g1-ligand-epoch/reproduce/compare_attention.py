"""Compare registered GCP attempts using private profiler and row journals."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import mean, median
import subprocess

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
CFG = json.loads((HERE / "launch.json").read_text())
ARGS = CFG["training_args"]
PLAN = json.loads((RESULTS / "preflight.json").read_text())["plan"]


def read(key, cache):
    if cache:
        return (cache / key).read_text()
    return subprocess.check_output(
        ["gcloud", "storage", "cat", f"gs://{CFG['bucket']}/diagnostics/{key}"], text=True
    )


def check(records):
    """Check primary coverage and method totals after every completed step."""
    n_i, n_ii = CFG["eligible"]
    totals = Counter()
    for step, r in enumerate(records, 1):
        stop = min(n_i + n_ii, step * ARGS["exact_ligand_batch_size"])
        i = stop * n_i // (n_i + n_ii)
        c = Counter(r["counts"])
        pos = c["primary_positive"]
        if (
            r["step"] != step
            or step > ARGS["steps"]
            or r["plan"] != PLAN
            or r["unique"] != [i, stop - i]
            or pos + c["primary_other"]
            != stop - totals["primary_positive"] - totals["primary_other"]
            or not {"primary_positive", "primary_other", "same_protein_fallback"} <= c.keys()
            or min(c.values()) < 0
            or c["hard_mined_proteome"] != pos * 2
            or c["whole_protein_disjoint"] + c["same_protein_fallback"] != pos * 2
            or c["unified_length_proteome"] + c["parent_length_proteome"]
            != pos * 6 + c["same_protein_fallback"]
            or not (r["seconds"] > 0 and math.isfinite(r["seconds"]))
        ):
            raise ValueError(f"Invalid journal at step {step}")
        totals.update(c)
    return dict(totals)


def profile(raw):
    counts = Counter()
    for line in raw.splitlines():
        if not line.strip():
            continue
        stack, count = line.rsplit(" ", 1)
        samples = int(count)
        counts["samples"] += samples
        if "nvrtcCompileProgram" not in stack:
            continue
        counts["compiling"] += samples
        if "cudnnBackendFinalize" in stack:
            for path in ("forward", "backward"):
                if "_cudnn_attention_" + path in stack:
                    counts["cudnn_attention_" + path] += samples
                    break
    return dict(counts)


def describe(records):
    s = [r["seconds"] for r in records]
    return dict(
        steps=[records[0]["step"], records[-1]["step"]],
        mean_seconds=mean(s),
        median_seconds=median(s),
        total_seconds=sum(s),
        extrapolated_trainer_hours=mean(s) * ARGS["steps"] / 3600,
    )


def compare(cache):
    (receipt,) = json.loads((RESULTS / "instance-r5.json").read_text())
    journals = {}
    for name, key in [("r4", "r4"), ("r5", receipt["name"])]:
        rows = read(f"{key}/ligand_epoch.jsonl", cache)
        journals[name] = [json.loads(line) for line in rows.splitlines()]
    totals = {k: check(j) for k, j in journals.items()}
    n = len(journals["r4"])
    if len(journals["r5"]) < n:
        raise ValueError(f"Wait for {n} updates before comparing")
    paired = {k: describe(j[1:n]) for k, j in journals.items()}
    metrics = dict(
        plan=PLAN,
        r4_native_stack_counts=profile(read("native18.txt", cache)),
        observed_counts=totals,
        latest_cursors={k: j[-1]["unique"] for k, j in journals.items()},
        first_step_seconds={k: j[0]["seconds"] for k, j in journals.items()},
        matched_excluding_compilation=paired,
        matched_speedup=paired["r4"]["total_seconds"] / paired["r5"]["total_seconds"],
        test_accessed=False,
    )
    if len(journals["r5"]) >= 50:
        metrics["r5_since_step_26"] = describe(journals["r5"][25:])
    with (RESULTS / "attention.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["step", "class_i", "class_ii", "r4_s", "r5_s"])
        for a, b in zip(journals["r4"], journals["r5"]):
            out.writerow([a["step"], *a["unique"], a["seconds"], b["seconds"]])
    (RESULTS / "attention.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, help="Local copy of the diagnostics prefix")
    compare(parser.parse_args().cache)
