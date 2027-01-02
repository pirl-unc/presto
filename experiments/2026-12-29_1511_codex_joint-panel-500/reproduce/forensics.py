"""Score frozen control predictions at the intended exposure, by assay and support."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / "2026-12-29_1408_codex_panel-500/reproduce"))
import metrics


def run():
    a = metrics.data()
    report = {}
    for name in np.unique(a["group"]):
        group = a["group"] == name
        report[name] = {}
        for field in ["method", "length", "allele", "overall"]:
            values = a[field] if field != "overall" else np.zeros(len(group), dtype=int)
            for val in np.unique(values[group]):
                sel = group & (values == val)
                y = a["target"][sel]
                x = a["g1_at_500"][sel]
                rho = (
                    float(spearmanr(y, x).statistic)
                    if len(y) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0
                    else None
                )
                report[name][f"{field}/{val}"] = {
                    "n": len(y),
                    "rho": rho,
                    "bias": float((x - y).mean()),
                    "rmse": float(np.mean((x - y) ** 2) ** 0.5),
                }
        print(name, report[name]["overall/0"])
    (here.parent / "results/control-forensics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
