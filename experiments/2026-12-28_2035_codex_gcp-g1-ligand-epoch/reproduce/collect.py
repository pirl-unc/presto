"""Read only this run's GCS receipts. No VM or trainer calls."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from statistics import median
import subprocess

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
CFG = json.loads((HERE / "launch.json").read_text())
BUCKET = "gs://" + CFG["bucket"]
ARGS = CFG["training_args"]


def read(path):
    return subprocess.check_output(["gcloud", "storage", "cat", f"{BUCKET}/{path}"], text=True)


def write(filename, data):
    (RESULTS / filename).write_text(json.dumps(data, indent=2) + "\n")


def log_status():
    text = read("latest.log")
    receipt = max(RESULTS.glob("instance*.json"), key=lambda p: p.stat().st_mtime)
    (current,) = json.loads(receipt.read_text())
    if "Starting " in text and f"Starting {current['name']} at " not in text:
        raise ValueError("No current worker log")
    runtime = re.findall(r"^Runtime .*", text, re.M)
    status = dict(
        observed_at=datetime.now(timezone.utc).isoformat(),
        name=current["name"],
        started=current["lastStartTimestamp"],
        runtime=runtime[-1] if runtime else None,
        test_accessed=False,
    )
    status["training_rows"] = []
    for line in text.splitlines():
        m = re.search(r"\[v6\] step=\s*(\d+)/(\d+) ", line)
        if not m:
            continue
        step, total = map(int, m.groups())
        if total != ARGS["steps"]:
            raise ValueError("Unexpected training length")
        row = dict(step=step)
        for k, v in re.findall(r"(\S+?)=([\d.-]+)", line[m.end() :]):
            if k in {"loss", "elut", "aff", "stab", "tc", "s/step", "wait", "rows", "vram"}:
                row[k] = float(v)
        status["training_rows"].append(row)
    status["exit"] = next(iter(re.findall(r"^Worker exit (\d+)", text, re.M)), None)
    print(text.splitlines()[-1][:300])
    print(status["training_rows"][-1:])
    write("progress.json", status)


def final():
    data = json.loads(read("result/summary.json"))
    preflight = json.loads(read("preflight.json"))
    local = json.loads((RESULTS / "preflight.json").read_text())
    if preflight != local:
        raise ValueError("Packaged and worker checks disagree")
    records = [json.loads(s) for s in read("result/ligand_epoch.jsonl").splitlines()]
    n_i, n_ii = CFG["eligible"]
    counts = Counter()
    for step, r in enumerate(records, 1):
        stop = min(n_i + n_ii, step * ARGS["exact_ligand_batch_size"])
        i = stop * n_i // (n_i + n_ii)
        if r["step"] != step or r["unique"] != [i, stop - i] or r["plan"] != local["plan"]:
            raise ValueError(f"Broken cursor at step {step}")
        counts.update(r["counts"])
    pos = counts["primary_positive"]
    if (
        len(records) != ARGS["steps"]
        or pos + counts["primary_other"] != n_i + n_ii
        or counts["hard_mined_proteome"] != 2 * pos
        or sum(
            counts[k]
            for k in ("unified_length_proteome", "parent_length_proteome", "whole_protein_disjoint")
        )
        != 8 * pos
        or counts["whole_protein_disjoint"] + counts["same_protein_fallback"] != 2 * pos
        or data["ligand_epoch"]["counts"] != counts
        or not data["ligand_epoch"]["complete"]
    ):
        raise ValueError("Epoch or comparison counts do not reconcile")
    fields = [
        "step",
        "ic50_i",
        "ic50_ii",
        "hl_rho",
        "cd4_macro_auc",
        "cd8_macro_auc",
        "ppv_1to99_I_pres",
        "ppv_1to99_II_pres",
        "ppv_1to999_I_pres",
        "ppv_1to999_II_pres",
    ]
    hist = data["val_history"]
    if hist[-1]["step"] != ARGS["steps"] or not all(row["eval_ema"] for row in hist):
        raise ValueError("Final EMA validation missing")
    with (RESULTS / "trajectory.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(hist)
    summary = {
        key: data[key]
        for key in (
            "run_id",
            "arch_variant",
            "params",
            "steps",
            "elapsed_sec",
            "observed_gpu",
            "vram_gb",
            "ligand_epoch",
        )
    }
    summary["median_seconds_after_warmup"] = median(r["seconds"] for r in records[25:])
    summary["last_three_medians"] = {
        key: median(r[key] for r in hist[-3:])
        for key in fields[1:]
        if all(r.get(key) is not None for r in hist[-3:])
    }
    summary["test_accessed"] = False
    print(summary)
    write("epoch.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    if parser.parse_args().final:
        final()
    else:
        log_status()
