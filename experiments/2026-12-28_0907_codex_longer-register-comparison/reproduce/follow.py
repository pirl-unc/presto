"""Follow only the two recorded calls, persist metrics and run matched CPU scoring."""

import argparse
import csv
from datetime import datetime
import json
import os
import re
from statistics import median
import subprocess
import sys
import time

from prepare import HERE, ROOT, VARIANTS
from trajectory import compact

RESULTS = HERE.parent / "results"


def invoke(script, *args):
    env = dict(os.environ, OMP_NUM_THREADS="1", MPLBACKEND="Agg")
    subprocess.run(
        [sys.executable, str(HERE / script), *map(str, args)], env=env, cwd=ROOT, check=True
    )


def write_table():
    rows = []
    panel = set()
    for arm in VARIANTS:
        folder = RESULTS / "runs" / arm
        path = folder / "val_trajectory.jsonl"
        if not path.exists():
            continue
        vals = {r["step"]: r for r in map(json.loads, path.read_text().splitlines())}
        for step, rec in sorted(vals.items()):
            if rec["arch_variant"] != VARIANTS[arm] or rec["seed"] != 42:
                raise ValueError("Mismatched trajectory")
            panel.add(rec["ppv_mhc_sha256"])
            if len(panel) != 1:
                raise ValueError("Non-matching PPV reference panels")
            rows.append(dict(arm=arm, step=step, **compact(rec)))
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with (RESULTS / "trajectory.csv").open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=keys, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    return rows


def cadence(path, first=26, last=None):
    """Summarize logged optimizer steps separately from wall clock and validation."""
    samples = [json.loads(row) for row in path.read_text().splitlines()]
    if len({s["run_id"] for s in samples}) != 1:
        raise ValueError("Mixed run telemetry")
    summary = {"run_id": samples[0]["run_id"]}
    for name, aux in (("ordinary", False), ("auxiliary", True)):
        selected = [
            s
            for s in samples
            if first <= s["step"]
            and (last is None or s["step"] <= last)
            and ((s["step"] - 1) % 4 == 0) == aux
        ]
        if selected:
            summary[name] = dict(
                samples=len(selected),
                median_s=median(s["s_per_step"] for s in selected),
                median_wait_ms=median(s["prefetch_wait_ms"] for s in selected),
                with_allele_pairs=sum(bool(s.get("quant_allele_diff_pairs")) for s in selected),
            )
    return summary


def elapsed_records(receipt, previous, lines):
    """Use per-call wall time. Printed single steps can oversample costly cadence steps."""
    pattern = re.compile(
        r"^(\S+ \S+) (fc-\w+) \[v6\] step=\s*(\d+)/3000 .*?"
        r"loss=(\S+).*?s/step=(\S+) wait=(\S+)ms rows=(\d+) vram=(\S+)GB"
    )
    ids = {v: k for k, v in receipt["calls"].items()}
    data = {(r["arm"], r["step"]): r for r in previous}
    for line in lines:
        match = pattern.search(line)
        if match is None or match[2] not in ids:
            continue
        stamp, call, step, loss, single, wait, count, mem = match.groups()
        arm = ids[call]
        data[arm, int(step)] = dict(
            arm=arm,
            step=int(step),
            time=stamp,
            loss=float(loss),
            single_step_s=float(single),
            wait_ms=float(wait),
            batch_rows=int(count),
            peak_gib=float(mem),
        )
    records = []
    last = {}
    for (arm, step), row in sorted(data.items()):
        if arm in last:
            p = last[arm]
            seconds = datetime.fromisoformat(row["time"]) - datetime.fromisoformat(p["time"])
            row["wall_s_per_update"] = seconds.total_seconds() / (step - p["step"])
            # The log line at 500 comes immediately BEFORE validation.
            row["steady"] = p["step"] >= 25 and (p["step"] - 1) // 500 == (step - 1) // 500
        records.append(row)
        last[arm] = row
    return records


def timing():
    receipt = json.loads((RESULTS / "submission.json").read_text())
    path = RESULTS / "timing.json"
    previous = json.loads(path.read_text()) if path.exists() else []
    try:
        result = subprocess.run(
            [
                "modal",
                "app",
                "logs",
                receipt["app_id"],
                "--tail",
                "250",
                "--timestamps",
                "--show-function-call-id",
            ],
            text=True,
            capture_output=True,
            check=True,
            timeout=45,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        print("Log tail unavailable. Keeping prior measurements.", exc)
        return previous
    rows = elapsed_records(receipt, previous, result.stdout.splitlines())
    path.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    return rows


def report(status, records, vals):
    lines = [
        "# G1 and G3 on Hitlist v16",
        "",
        f"Collected {status['checked_at']}. Internal validation only. "
        "TEST and blind cohorts remain sealed.",
        "",
        "| Arm | Last logged step | Saved validation | Median wall s/update | Sampled peak GiB |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in VARIANTS:
        logs = [r for r in records if r["arm"] == arm]
        vals_seen = status["arms"][arm].get("validated", [])
        steady = [r["wall_s_per_update"] for r in logs if r.get("steady")]
        speed = f"{median(steady):.3f}" if steady else "—"
        peak = max((r["peak_gib"] for r in logs), default="—")
        latest = logs[-1]["step"] if logs else "—"
        lines.append(f"| {arm} | {latest} | {max(vals_seen, default='—')} | {speed} | {peak} |")
    lines += [
        "",
        "Timing uses [optimizer log timestamps](timing.json) after step 25. Intervals crossing "
        "validation are excluded. End-to-end runtime also includes setup and evaluation.",
    ]
    phases = json.loads((HERE.parent / "results/curriculum.json").read_text())
    for arm in VARIANTS:
        telem = RESULTS / "runs" / arm / "telemetry.jsonl"
        if not telem.exists():
            continue
        for phase in phases:
            summary = cadence(telem, first=max(26, phase["first"]), last=phase["last"])
            if summary["run_id"] != status["arms"][arm]["run_id"]:
                raise ValueError("Mismatched cadence sample")
            if "ordinary" in summary and "auxiliary" in summary:
                a, b = summary["ordinary"], summary["auxiliary"]
                lines += [
                    "",
                    f"{arm} with {phase['hard']} scheduled hard negatives per positive "
                    f"had median sampled times of {a['median_s']:.2f} s "
                    f"on ordinary steps (n={a['samples']}) and {b['median_s']:.2f} s "
                    f"on auxiliary steps (n={b['samples']}).",
                ]
    if vals:
        lines += [
            "",
            "## Matched validation",
            "",
            "| Arm | Step | IC50 I ρ | IC50 II ρ | PPV 1:99 I | PPV 1:99 II |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for item in sorted(vals, key=lambda r: (r["step"], r["arm"])):
            keys = ("ic50_i", "ic50_ii", "ppv_1to99_I_pres", "ppv_1to99_II_pres")
            cells = [f"{item[k]:.4f}" if k in item else "—" for k in keys]
            lines.append(f"| {item['arm']} | {item['step']} | " + " | ".join(cells) + " |")
        lines += [
            "",
            "See the [full trajectory](trajectory.csv) for other endpoints. "
            "Compare only equal step counts.",
        ]
    for path in sorted(RESULTS.glob("registers-?????.json")):
        paired = json.loads(path.read_text())
        lines += [
            "",
            f"## Matched structural spans at step {paired['step']}",
            "",
            "| Panel | Rows | Cores | G1 | G3 product | G3 joint | G1 minus joint, 95% CI |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name, section in paired["sections"].items():
            gap = section.get("G1_minus_joint")
            ci = f"{gap['gap']:.1%} [{gap['lo']:.1%}, {gap['hi']:.1%}]" if gap else "—"
            counts = [str(section[k]["counts"]["span"]) for k in ("G1", "G3", "joint")]
            lines.append(
                f"| {name} | {section['n']} | {section['cores']} | "
                + " | ".join(counts)
                + f" | {ci} |"
            )
        lines += [
            "",
            "Cells show exact span counts. Intervals weight cores equally "
            "across 4,000 paired resamples. "
            "Five-residue extensions measure retention under synthetic perturbations. "
            f"[Full metrics]({path.name}) · [Paired predictions]({path.name}l.gz)",
        ]
    (RESULTS / "comparison.md").write_text("\n".join(lines) + "\n")


def terminal(arm):
    if arm.get("state") in ("complete", "failed"):
        return True
    return bool(arm["calls"]) and all(
        k in ("SUCCESS", "FAILURE", "INIT_FAILURE", "TERMINATED", "TIMEOUT", "CANCELLED")
        for k in arm["calls"]
    )


def monitor(once):
    stop = time.monotonic() + 20 * 3600
    failures = 0
    while time.monotonic() < stop:
        try:
            invoke("collect.py")
            status = json.loads((RESULTS / "progress.json").read_text())
            records = timing()
            vals = write_table()
            arms = status["arms"]
            ended = all(terminal(arm) for arm in arms.values())
            common = set.intersection(*(set(x.get("validated", [])) for x in arms.values()))
            targets = common & {1500, 3000}
            if ended and common:
                targets.add(max(common))
            for step in sorted(targets):
                if not (RESULTS / f"registers-{step:05d}.jsonl.gz").exists():
                    invoke("collect.py", "--checkpoint", step)
                    invoke("paired.py", step)
            for arm in VARIANTS:
                summary = RESULTS / "runs" / arm / "summary.json"
                if (
                    summary.exists()
                    and not (
                        RESULTS / (json.loads(summary.read_text())["run_name"] + "_trajectory.json")
                    ).exists()
                ):
                    invoke("trajectory.py", summary)
            report(status, records, vals)
            if ended or once:
                return
            failures = 0
        except subprocess.CalledProcessError:
            failures += 1
            if failures >= 12 or once:
                raise
        time.sleep(300)
    raise TimeoutError("Collection window ended, check the original app before continuing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    monitor(parser.parse_args().once)
