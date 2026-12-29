"""Pair common node IDs and retain added/removed counts for concurrent changes."""

import csv
import json
import statistics
from pathlib import Path

base = Path(__file__).resolve().parents[1] / "results"


def read(stage):
    with (base / f"{stage}.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    items = {r["node"]: float(r["seconds"]) for r in rows}
    assert len(items) == len(rows)
    peak = max(float(r["max_rss_mib"]) for r in rows)
    host = statistics.median(float(r["load1"]) for r in rows)
    return items, {
        "tests": len(items),
        "seconds": round(sum(items.values()), 2),
        "rss_mib": peak,
        "median_load": host,
    }


def main():
    before, old = read("baseline")
    _, projected = read("after")
    after, new = read("partitioned")
    common = set(before) & set(after)
    delta = {
        "before": old,
        "projected": projected,
        "partitioned": new,
        "new": sorted(set(after) - common),
        "removed": sorted(set(before) - common),
        "common": len(common),
        "timings": {},
    }
    for name, match in [
        ("All repeated tests", ""),
        ("MS v15", "::test_live_v15_bulk_ms_three_way_protocol_split"),
        ("MS v16", "::test_live_hitlist_v16_structural_registers_and_chemistry"),
        ("Resume", "test_modular_resume.py::"),
        ("Affinity controls", "test_modular_affinity_controls.py::"),
        ("Study selection", "test_modular_study_selection.py::"),
        ("Allele selection", "test_assay_allele_selection.py::"),
        ("Other tests", "!"),
    ]:
        cases = (
            [k for k in common if match in k]
            if match != "!"
            else [
                k
                for k in common
                if not any(
                    t in k
                    for t in (
                        "::test_live_",
                        "test_modular_resume.py::",
                        "test_modular_affinity_controls.py::",
                        "test_modular_study_selection.py::",
                        "test_assay_allele_selection.py::",
                    )
                )
            ]
        )
        left, right = [sum(clock[k] for k in cases) for clock in (before, after)]
        delta["timings"][name] = {
            "n": len(cases),
            "baseline": round(left, 3),
            "after": round(right, 3),
            "speedup": round(left / right, 3),
        }
    (base / "summary.json").write_text(json.dumps(delta, indent=2) + "\n")
    print(delta["before"], delta["partitioned"], delta["timings"])


if __name__ == "__main__":
    main()
