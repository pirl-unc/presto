"""Read artifacts under this experiment only. No model or training dataset required."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import json
import subprocess
import tarfile
import io
import gzip

HERE = Path(__file__).resolve().parent
RESULT = HERE.parent / "results"
CONFIG = json.loads((HERE / "launch.json").read_text())
ARMS = CONFIG["arms"]


def write(name, rows):
    with (RESULT / name).open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(arm, name):
    path = RESULT / arm / name
    stream = path.open() if path.is_file() else gzip.open(str(path) + ".gz", "rt")
    with stream:
        return [json.loads(line) for line in stream]


def fetch(arm, attempt):
    url = f"gs://{CONFIG['bucket']}/{attempt}/{arm}/metrics.tgz"
    raw = subprocess.check_output(["gcloud", "storage", "cat", url])
    folder = RESULT / arm
    folder.mkdir(exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        for item in archive:
            if (
                not item.isfile()
                or Path(item.name).name != item.name
                or Path(item.name).suffix not in (".json", ".jsonl", ".npz")
            ):
                raise RuntimeError(item.name)
            if item.name in {"exposure.jsonl", "summary.json", "ligand_epoch.jsonl"}:
                content = archive.extractfile(item).read()
                (folder / (item.name + ".gz")).write_bytes(gzip.compress(content, mtime=0))
            else:
                archive.extract(item, folder, filter="data")
    print(arm, read(arm, "clock.jsonl")[-1])


def verify(arms):
    exposures = {}
    expected = json.loads((RESULT / "decks.json").read_text())
    epoch = json.loads((HERE.parents[1] / CONFIG["recipe"] / "results/epoch.json").read_text())
    run = {}
    for arm in arms:
        folder = RESULT / arm
        assert [
            row for cls in (1, 2) for row in json.loads((folder / f"deck-{cls}.json").read_text())
        ] == expected
        steps = read(arm, "exposure.jsonl")
        hist = read(arm, "val_trajectory.jsonl")
        clock = read(arm, "clock.jsonl")
        journal = read(arm, "ligand_epoch.jsonl")
        n = len(steps)
        assert n == len(journal) and n <= 500 and n % 100 == 0
        assert (
            [r["step"] for r in hist] == [r["step"] for r in clock] == list(range(100, n + 1, 100))
        )
        assert all(r["eval_ema"] for r in hist)
        exposures[arm] = steps
        counts = Counter()
        for t, (r, e) in enumerate(zip(steps, journal, strict=True), 1):
            assert r["step"] == e["step"] == t and e["plan"] == epoch["ligand_epoch"]["plan"]
            assert sum(e["unique"]) == t * 1024
            assert r["hard_count"] == e["counts"]["hard_mined_proteome"] == 2048
            assert (
                sum(
                    e["counts"][k]
                    for k in (
                        "whole_protein_disjoint",
                        "parent_length_proteome",
                        "unified_length_proteome",
                    )
                )
                == 8192
            )
            assert r["n_banks"] > 0
            assert sum(r["qad_counts"].values()) == (144 if t % 4 == 1 else 0)
            counts.update(e["counts"])
        treatments = sum(r["applied_panels"] for r in steps)
        panels = sum(sum(r["panels"].values()) for r in steps)
        panel_kind = "natural_panels" if arm == "C0" else "assigned_panels"
        assert panels == sum(e[panel_kind] for e in expected if e["through"] <= n)
        assert treatments == (
            sum(e["assigned_panels"] for e in expected if e["through"] <= n) if arm == "C3" else 0
        )
        run[arm] = dict(
            steps=n,
            ligand=journal[-1]["unique"],
            counts=counts,
            main_rows=sum(r["rows"] for r in steps),
            fast_rows=sum(r["fast_rows"] for r in steps),
            panels_present=panels,
            panels_applied=treatments,
            main_counts=sum((Counter(r["counts"]) for r in steps), Counter()),
            fast_counts=sum((Counter(r["fast_counts"]) for r in steps), Counter()),
            qtd=sum((Counter(r["qad_counts"]) for r in steps), Counter()),
        )
        if (folder / "summary.json.gz").exists():
            summary = json.loads(gzip.decompress((folder / "summary.json.gz").read_bytes()))
            assert summary["params"] == epoch["params"] and summary["ligand_epoch"]["steps"] == 500
            run[arm].update(
                params=summary["params"],
                gpu=summary["observed_gpu"],
                memory=summary["vram_gb"],
                trainer_seconds=summary["elapsed_sec"],
            )
    for arm in arms[1:]:
        fields = [
            "main",
            "rows",
            "fast",
            "fast_rows",
            "counts",
            "fast_counts",
            "qad_counts",
            "candidate",
            "n_banks",
            "apc",
            "paired_ms",
            "nested",
            "hard_count",
            "hard",
            "qad",
        ]
        for other in arms[: arms.index(arm)]:
            common = list(zip(exposures[arm], exposures[other], strict=False))
            mismatches = {k: sum(a[k] != b[k] for a, b in common) for k in fields}
            allowed = {"hard"} if other == "C1" else {"hard", "qad"}
            assert not any(v for k, v in mismatches.items() if k not in allowed), mismatches
            run[arm]["versus_" + other] = dict(steps=len(common), different_steps=mismatches)
    (RESULT / "verification.json").write_text(json.dumps(run, indent=2) + "\n")
    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arms", nargs="+", choices=ARMS)
    parser.add_argument("--attempt", default="r2")
    opts = parser.parse_args()
    for name in opts.arms:
        fetch(name, opts.attempt)
    verify(opts.arms)
