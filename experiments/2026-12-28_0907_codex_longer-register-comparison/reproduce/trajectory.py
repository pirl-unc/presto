"""Summarize an existing internal validation trajectory without any cloud calls."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from prepare import HERE, J, ROOT, save

FIELDS = (
    "ic50_i",
    "ic50_ii",
    "ic50_i_fluor",
    "ic50_i_radio",
    "ic50_ii_fluor",
    "ic50_ii_radio",
    "ppv_1to99_I_pres",
    "ppv_1to99_II_pres",
    "ppv_1to999_I_pres",
    "ppv_1to999_II_pres",
    "cd4_macro_auc",
    "cd8_macro_auc",
    "hl_rho",
)


def compact(item):
    row = {k: item[k] for k in FIELDS if item.get(k) is not None}
    row["mean_6_pct_sota"] = item["sota_scoreboard"]["mean_6_pct_sota"]
    reg = item["v16_structural_registers_val"]
    assert (reg["class1_n"], reg["class2_n"]) == (70, 32)
    for key in ("class1_exact_acc", "class2_exact_acc", "class2_nontethered_exact_acc"):
        row[key] = reg[key]
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "summary",
        type=Path,
        nargs="?",
        default=ROOT / J / "results" / "J0_ctrl_10x_G1_v16_2k_bs2048_s42" / "summary.json",
    )
    args = parser.parse_args()
    data = args.summary.read_bytes()
    original = json.loads(data)
    history = original["val_history"]
    assert history[-1]["step"] == original["steps"]
    assert len({r["ppv_mhc_sha256"] for r in history}) == 1
    rows = [compact(r) for r in history]
    last3 = rows[-3:]
    medians = {
        key: median(x[key] for x in last3)
        for key in rows[-1]
        if len(last3) == 3 and all(key in x for x in last3)
    }
    summary = {
        "source": str(args.summary.resolve().relative_to(ROOT)),
        "source_sha256": sha256(data).hexdigest(),
        **{
            k: original[k]
            for k in (
                "run_id",
                "arch_variant",
                "batch_size",
                "seed",
                "params",
                "observed_gpu",
                "vram_gb",
                "steps",
                "elapsed_sec",
            )
        },
        "history": {r["step"]: row for r, row in zip(history, rows, strict=True)},
        "last_three_medians": medians,
    }
    save(HERE.parent / "results" / (original["run_name"] + "_trajectory.json"), summary)
    print(original["run_name"], original["steps"], "last three", medians)


if __name__ == "__main__":
    main()
