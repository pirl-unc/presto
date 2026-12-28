"""Verify the complete H100 profile and regenerate the timing table from raw samples."""

from pathlib import Path
import json
import statistics


def timing_table(result):
    assert "H100" in result["gpu"]
    cfg = result["config"]
    cells = result["cells"]
    assert len(cells) == 2 + len(cfg["elution_rows"]) * 12
    assert all(len(c["times_ms"]) == cfg["repeats"] for c in cells)
    assert all(c["median_ms"] == statistics.median(c["times_ms"]) for c in cells)
    assert len({c["ms_params"] for c in cells}) == 1
    for row in result["parity"]:
        assert row["scores_max_abs"] < 1e-5 and row["gradients_max_abs"] < 1e-5
    measurements = {
        (c["mode"], c["rows"], c["registers"], c["package"], c["large"]): c for c in cells
    }
    assert len(measurements) == len(cells)
    table = [
        "| Workload | Rows | Registers | Old ms | New ms | Gain | J5 ms | New / J5 GiB |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, label in [
        ("ms_encoder", "MS encoder"),
        ("elution", "Elution"),
        ("surface", "Surface"),
    ]:
        ms = mode == "ms_encoder"
        for n in [cfg["ms_rows"]] if ms else cfg["elution_rows"]:
            for reg in (False,) if ms else (False, True):
                key = (mode, n, reg)
                base = measurements[(*key, "reference", False)]["median_ms"]
                new = measurements[(*key, "presto", False)]
                time = new["median_ms"]
                peak = f"{new['peak_alloc_bytes'] / 2**30:.2f}"
                j5 = "—"
                kind = "—" if ms else ("per register" if reg else "pooled")
                if not ms:
                    large = measurements[(*key, "presto", True)]
                    j5 = f"{large['median_ms']:,.1f}"
                    peak += f" / {large['peak_alloc_bytes'] / 2**30:.2f}"
                table.append(
                    f"| {label} | {n:,} | {kind} | {base:,.1f} | {time:,.1f} | "
                    f"{base / time:.2f}× | {j5} | {peak} |"
                )
    return "\n".join(table)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    result = json.loads((root / "results" / "summary.json").read_text())
    table = timing_table(result)
    page = root / "README.md"
    before, rest = page.read_text().split("<!-- H100 timings -->")
    _, after = rest.split("<!-- end H100 timings -->")
    page.write_text(
        before + "<!-- H100 timings -->\n" + table + "\n<!-- end H100 timings -->" + after
    )
