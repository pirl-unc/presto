"""Read only this run's GCS receipts. No VM or trainer calls."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from statistics import median
import subprocess

from compare_attention import check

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
    current = max(
        (json.loads(p.read_text())[0] for p in RESULTS.glob("instance*.json") if p.stat().st_size),
        key=lambda instance: datetime.fromisoformat(instance["lastStartTimestamp"]),
    )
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
    if text.splitlines()[-1].startswith('{"step":'):
        latest = json.loads(text.splitlines()[-1])
        if latest["plan"] != json.loads((RESULTS / "preflight.json").read_text())["plan"]:
            raise ValueError("Unexpected coverage plan")
        status["latest_commit"] = latest
    status["training_rows"] = []
    for line in text.splitlines():
        m = re.search(r"\[v6\] step=\s*(\d+)/(\d+) ", line)
        if not m:
            continue
        step, total = map(int, m.groups())
        if total != ARGS["steps"]:
            raise ValueError("Unexpected training length")
        row: dict[str, int | float] = dict(step=step)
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
    counts = check(records)
    resumed = int(data["auto_resumed_from_step"])
    archive = json.loads((RESULTS / f"external-{resumed:05d}.json").read_text())
    if data["run_id"] != archive["run_id"] or archive["step"] != resumed:
        raise ValueError("Unexpected continuation checkpoint")
    if (
        len(records) != ARGS["steps"]
        or records[-1]["unique"] != CFG["eligible"]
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
    expected = [
        *range(ARGS["eval_every_steps"], ARGS["steps"], ARGS["eval_every_steps"]),
        ARGS["steps"],
    ]
    if [r["step"] for r in hist] != expected or not all(row["eval_ema"] for row in hist):
        raise ValueError("Final EMA validation missing")
    with (RESULTS / "trajectory.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(hist)
    summary = {
        key: data[key]
        for key in (
            "run_id",
            "arch_variant",
            "params",
            "steps",
            "auto_resumed_from_step",
            "observed_gpu",
            "vram_gb",
            "ligand_epoch",
        )
    }
    summary["latest_segment_elapsed_sec"] = data["elapsed_sec"]
    summary["retained_update_seconds"] = sum(r["seconds"] for r in records)
    steady = [r["seconds"] for r in records[25:] if not resumed < r["step"] <= resumed + 25]
    summary["median_seconds_after_warmup"] = median(steady)
    summary["mean_seconds_after_warmup"] = sum(steady) / len(steady)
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
