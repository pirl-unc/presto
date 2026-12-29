"""Recompute real observation draws for the archived launch recipes."""

import csv
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results"
META = json.loads((HERE / "launch.json").read_text())
DATA = json.loads((HERE / "receipts.json").read_text())
HIST = {int(k): v for k, v in META["intensity_rows_per_run"].items()}
RUN_SIZE = mean(k for k, n in HIST.items() for _ in range(n))
REFS = DATA["references"]
# data/batch_recipe.py, protected multipass, untyped on, Class II boost off.
FRACTIONS = {
    "typed_I": 0.28,
    "typed_II": 0.21,
    "untyped": 0.04,
    "quant_I": 0.11,
    "binary_I": 0.02,
    "quant_II": 0.13,
    "binary_II": 0.05,
    "stability": 0.04,
    "tcell_I": 0.035,
    "tcell_II": 0.025,
    "processing": 0.03,
    "bulk": 0.03,
}


def exposure(arm, step):
    big = arm.startswith(("K", "L")) or arm == "J7"
    bs = 4096 if big else 2048
    scale = bs // 512
    cadence = 2 if arm == "L0" else 4
    aux = (step + cadence - 1) // cadence
    indirect = arm in ("J6", "K4")
    obs = DATA["runs"][arm]["telemetry"]

    per = {name: round(bs * f) for name, f in FRACTIONS.items()}
    surplus = bs - sum(per.values())
    assert surplus in (0, 2)
    per["typed_I"] += surplus // 2
    per["typed_II"] += surplus - surplus // 2
    per.update(
        mapp=per["processing"] // 2,
        tcr=16 * scale,
        yeast=72 * scale,
        nk=0 if indirect else 24 * scale,
        ms1=32 * scale,
        rt=32 * scale,
        im=32 * scale,
        structure=16,
    )
    main = {k: v * step for k, v in per.items()}
    if arm == "G1":
        main["typed_I"], main["typed_II"] = DATA["gcp_unique"][str(step)]
    # Variable intensity rows. Use the capped train-run mean in lieu of missing per-step IDs.
    main["intensity"] = round(step * 2 * scale * RUN_SIZE)
    fast_size = bs // 2
    fast = {
        "fast_bulk": round(0.14 * fast_size),
        "fast_rt": round(0.24 * fast_size),
        "fast_im": round(0.24 * fast_size),
        "fast_ms1": 2 * round(0.05 * fast_size),
    }
    assert obs["fast"] == [sum(fast.values()) + 2 * fast["fast_bulk"]]
    assert obs["qad"] == [36 * scale] and obs["apc"] == [32 * scale]
    assert max(obs["nested"]) == 24 * scale
    if obs["k"]:
        assert obs["assigned"] == [obs["k"][0] * (per["typed_I"] + per["typed_II"])]
    # APC stores one measured fold change per record. Its generated control is not a second draw.
    pairs = {
        "nested_members": 2 * 24 * scale * aux,
        "affinity_pair_members": 2 * 36 * scale * aux,
        "apc_deltas": 32 * scale * aux,
        "indirect_nk_max": (2 * 12 + 2 * 16 + 4 * 8) * aux if indirect else 0,
    }
    direct = sum(main.values()) + sum(fast.values()) * step
    all_rows = direct + sum(pairs.values())
    return {
        "arm": arm,
        "step": step,
        "all_est": all_rows,
        "direct_est": direct,
        "main_est": sum(main.values()),
        "fast": sum(fast.values()) * step,
        "aux_batches": aux,
        **main,
        **{k: v * step for k, v in fast.items()},
        **pairs,
    }


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def metrics(s):
    normalized = {k: 100 * s[k] / v for k, (_, v) in REFS.items()}
    assert abs(s["six"] - mean(normalized.values())) < 0.08
    del normalized["hl_clean74_rho"]
    return {
        "matched_6_pct": s["six"],
        "excl_hl_pct": round(mean(normalized.values()), 3),
        **{k: s[k] for k in REFS},
        "cd4_macro_auc": s["cd4_macro_auc"],
        "registers_of_102": s["exact"],
    }


def main():
    OUT.mkdir(exist_ok=True)
    ledger = []
    scores = []
    for arm, r in DATA["runs"].items():
        for s in r["scores"]:
            a = exposure(arm, s["step"])
            ledger.append(a)
            scores.append(
                {
                    k: a[k]
                    for k in (
                        "arm",
                        "step",
                        "all_est",
                        "direct_est",
                        "typed_I",
                        "typed_II",
                        "quant_I",
                        "quant_II",
                    )
                }
                | metrics(s)
            )
    assert len(scores) == 29
    write_csv("exposure.csv", ledger)
    scores.sort(key=lambda x: (x["all_est"], x["arm"]))
    write_csv("checkpoints.csv", scores)
    curves = [r for r in scores if r["arm"] == "G1"]
    # Descriptive linear interpolation within the stored G1 trajectory only.
    align = []
    for a in scores:
        if a["arm"] == "G1":
            continue
        for basis in ("all_est", "direct_est"):
            x = a[basis]
            if x < curves[0][basis] or x > curves[-1][basis]:
                continue
            left, right = next(
                (lo, hi)
                for lo, hi in zip(curves, curves[1:], strict=False)
                if lo[basis] <= x <= hi[basis]
            )
            weight = (x - left[basis]) / (right[basis] - left[basis])

            def interpolate(key, lo=left, hi=right, w=weight):
                return lo[key] + w * (hi[key] - lo[key])

            row = {
                "arm": a["arm"],
                "step": a["step"],
                "counting": basis,
                "target_est": x,
                "G1_from": left["step"],
                "G1_to": right["step"],
                "G1_step_est": round(interpolate("step"), 1),
            }
            for key in ("matched_6_pct", "excl_hl_pct", *REFS, "cd4_macro_auc"):
                row[key] = a[key]
                row["G1_est_" + key] = round(interpolate(key), 5)
            align.append(row)
    write_csv("aligned.csv", align)
    lines = [
        "# Observed validation checkpoints",
        "",
        "M counts estimated millions of measured draws including resampled contrast members. "
        "Direct M omits those contrasts. PPV uses the 1-to-99 presentation benchmark. "
        "The five-metric sensitivity column drops the 74-row half-life panel from the stored "
        "six-metric comparison. Both scores use the same pinned references. "
        "All validation metrics below are observed.",
        "",
        "| Run | Step | M | Direct M | Six % | Five % | PPV I | PPV II | IC50 I | IC50 II "
        "| HL I | CD8 | CD4 | Reg /102 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in scores:
        values = [
            s["arm"],
            f"{s['step']:,}",
            f"{s['all_est'] / 1e6:.3f}",
            f"{s['direct_est'] / 1e6:.3f}",
            f"{s['matched_6_pct']:.1f}",
            f"{s['excl_hl_pct']:.1f}",
            *(f"{s[key]:.3f}" for key in (*REFS, "cd4_macro_auc")),
            str(s["registers_of_102"]),
        ]
        lines.append("| " + " | ".join(values) + " |")
    (OUT / "checkpoints.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
