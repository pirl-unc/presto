"""Make matched structural validation and extension summaries from the per-row file."""

import csv
import gzip
import json
from math import comb
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results"
METHODS = ("G1", "G3", "product", "joint", "restricted")


def metric(r, key):
    a = r[key]
    ok = a["start"] == r["start"]
    return dict(
        start=int(ok),
        span=int(ok and a["width"] == r["width"]),
        within1=int(abs(a["start"] - r["start"]) <= 1),
        top3=int(a["top3"]),
        marginal=int(a["marginal"] == r["start"]),
        median=int(a["median"] == r["start"]),
        mass=a["target"],
        start_mass=a["start_mass"],
        nll=-np.log(max(a["target"], 1e-30)),
        start_nll=-np.log(max(a["start_mass"], 1e-30)),
        confidence=a["peak"],
    )


def average(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def grouped(rows, key):
    return {
        c: average([metric(r, key) for r in rows if r["cluster"] == c])
        for c in sorted({r["cluster"] for r in rows})
    }


def save_csv(name, items):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=items[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)


def paired(g1, joint):
    assert list(g1) == list(joint)
    diff = np.array([g1[c]["span"] - joint[c]["span"] for c in g1])
    n = len(diff)
    resamples = np.random.default_rng(42).integers(0, n, (4000, n))
    low, high = np.percentile(diff[resamples].mean(axis=1), [2.5, 97.5])
    loo = (diff.sum() - diff) / (n - 1)
    wins, losses = int((diff > 0).sum()), int((diff < 0).sum())
    # Exact two-sided sign test over non-tied cores. Draws are repeated
    # measurements of a single structure and do not add degrees of freedom.
    m = wins + losses
    tail = sum(comb(m, k) for k in range(min(wins, losses) + 1))
    return dict(
        gap=diff.mean(),
        lo=low,
        hi=high,
        loo_min=loo.min(),
        loo_max=loo.max(),
        g1_wins=wins,
        ties=int((diff == 0).sum()),
        g3_wins=losses,
        sign_p=min(1.0, 2 * tail / 2**m),
    )


def controls(rows):
    """Post-hoc checks using the same predictions, including the full-span null."""
    results = []
    for size in (0, 1, 3, 5, 10):
        batch = [r for r in rows if r["added"] == size]
        ii = [r for r in batch if r["mhc"] == "II" and r["filtered"]]
        subsets = {
            "II filtered": ii,
            "II without 4GBX": [r for r in ii if r["pdb"] != "4GBX"],
            "II untethered": [r for r in ii if not r["tether"]],
            "II untethered without 4GBX": [r for r in ii if not r["tether"] and r["pdb"] != "4GBX"],
        }
        if size == 0:
            subsets["I"] = [r for r in batch if r["mhc"] == "I"]
        for label, subset in subsets.items():
            g1, joint = (grouped(subset, k) for k in ("G1", "joint"))
            counts = {c: sum(r["cluster"] == c for r in subset) for c in g1}
            weights = [1 / counts[r["cluster"]] for r in subset]
            whole = [r["width"] == r["length"] for r in subset]
            centered = [
                r["start"] == max(0, (r["length"] - 9) // 2) and r["width"] == min(9, r["length"])
                for r in subset
            ]
            vals = dict()
            for method, group in (("G1", g1), ("joint", joint)):
                vals[method + "_exact"] = sum(metric(r, method)["span"] for r in subset)
                for key in ("span", "top3", "mass"):
                    vals[method + "_" + key] = np.mean([x[key] for x in group.values()])
            for left, right in (
                ("joint", "product"),
                ("restricted", "product"),
                ("joint", "restricted"),
            ):
                vals[f"{left}_vs_{right}_disagree"] = sum(
                    any(r[left][k] != r[right][k] for k in ("start", "width")) for r in subset
                )
            results.append(
                dict(
                    scope=label,
                    added=size,
                    n=len(subset),
                    cores=len(counts),
                    whole_exact=sum(whole),
                    centered_exact=sum(centered),
                    whole_span=np.average(whole, weights=weights),
                    centered_span=np.average(centered, weights=weights),
                    **vals,
                    **paired(g1, joint),
                )
            )
    save_csv("controls.csv", results)


def figure(data, by_core):
    fig, axes = plt.subplots(
        1, 3, figsize=(12.4, 4.45), gridspec_kw=dict(width_ratios=[1, 1, 1.06])
    )
    fig.subplots_adjust(left=0.06, right=0.978, bottom=0.23, top=0.75, wspace=0.32)
    fig.text(
        0.055,
        0.91,
        "Register retention with extra flanking residues",
        fontsize=18,
        weight="bold",
        color="#172942",
    )
    fig.text(
        0.055,
        0.83,
        "Seven equally weighted cores    /    32 paired draws per end and length    /    Wave G",
        fontsize=10,
        color="#46566c",
    )
    colors = {"G1": "#087d73", "joint": "#a34b28"}
    for ax, side in zip(axes[:2], ("N", "C"), strict=True):
        for key, label in (("G1", "G1 sliding"), ("joint", "G3 joint")):
            points = [x for x in data if x["side"] == side and x["method"] == key]
            ax.plot(
                [x["added"] for x in points],
                [100 * x["core_span"] for x in points],
                marker="o" if key == "G1" else "s",
                label=label,
                color=colors[key],
                lw=2.2,
                ms=5,
            )
        ax.set_ylim(0, 105)
        ax.set_xticks([1, 3, 5, 10])
        ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
        ax.set_xlabel("Residues added", fontsize=9)
        ax.set_title(side + "-terminal extension", loc="left", fontsize=11, weight="bold")
        ax.grid(axis="y", color="#dbe5ea")
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    ax = axes[2]
    ax.set_title("Five added at either end", loc="left", fontsize=11, weight="bold")
    selected = [x for x in by_core if x["side"] == "both" and x["added"] == 5]
    for j, x in enumerate(selected):
        a = 100 * x["G1"]
        b = 100 * x["joint"]
        ax.plot([a, b], [j, j], color="#a6b5bf", lw=1.5)
        ax.plot(a, j, "o", color=colors["G1"], zorder=3, ms=6)
        ax.plot(b, j, "s", color=colors["joint"], ms=5)
    ax.set_ylim(len(selected) - 0.5, -0.5)
    ax.set_yticks(range(len(selected)), [f"Core {j + 1}" for j in range(len(selected))])
    ax.set_xlim(-2, 104)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.set_xlabel("Original span retained", fontsize=9)
    ax.grid(axis="x", color="#dbe5ea")
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9, colors="#46566c")
        ax.set_axisbelow(True)
    fig.text(
        0.055,
        0.045,
        "The extensions have no measured registers. Retention counts matches to the original span.",
        fontsize=9,
        color="#46566c",
    )
    fig.savefig(OUT / "retention.png", dpi=170)
    plt.close(fig)


def main():
    with gzip.open(OUT / "paired.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f]
    native = [r for r in rows if not r["added"]]
    aug = [r for r in rows if r["added"]]
    assert len(native) == 102 and len(aug) == 3072
    assert len({(r["id"], r["draw"], r["added"], r["side"]) for r in aug}) == len(aug)
    a = [r for r in native if r["mhc"] == "I"]
    b = [r for r in native if r["mhc"] == "II"]
    c = [r for r in b if r["filtered"]]
    samples = {
        "I": a,
        "II": b,
        "II filtered": c,
        "II untethered filtered": [r for r in c if not r["tether"]],
    }
    samples.update({f"I width {k}": [r for r in a if r["width"] == k] for k in (8, 9, 10, 11)})
    samples.update(
        {
            f"II length {k}": [r for r in c if r["length"] == k]
            for k in sorted({r["length"] for r in c})
        }
    )
    nat = []
    table = []
    ci = []
    by_core = []
    for label, subset in samples.items():
        for key in METHODS:
            scored = [metric(r, key) for r in subset]
            gr = grouped(subset, key)
            nat.append(
                dict(
                    scope=label,
                    n=len(subset),
                    cores=len(gr),
                    method=key,
                    **{
                        k: sum(x[k] for x in scored)
                        for k in ("span", "start", "within1", "top3", "marginal", "median")
                    },
                    **{
                        k: v
                        for k, v in average(scored).items()
                        if k in ("mass", "start_mass", "start_nll", "nll")
                    },
                    core_span=average(list(gr.values()))["span"],
                )
            )
        if len(gr) > 1:
            ci.append(
                dict(
                    scope=label, added=0, **paired(grouped(subset, "G1"), grouped(subset, "joint"))
                )
            )
    for side in ("N", "C", "both"):
        for k in (1, 3, 5, 10):
            subset = [r for r in aug if r["added"] == k and (side == "both" or r["side"] == side)]
            assert len(subset) == (768 if side == "both" else 384)
            groups = {key: grouped(subset, key) for key in METHODS}
            for key, grp in groups.items():
                scores = [metric(r, key) for r in subset]
                table.append(
                    dict(
                        side=side,
                        added=k,
                        method=key,
                        n=len(subset),
                        count=sum(x["span"] for x in scores),
                        **average(scores),
                        **{
                            "core_" + name: val for name, val in average(list(grp.values())).items()
                        },
                    )
                )
            ci.append(dict(scope=side, added=k, **paired(groups["G1"], groups["joint"])))
            for j, cluster in enumerate(groups["G1"], 1):
                core_rows = [r for r in c if r["cluster"] == cluster]
                by_core.append(
                    dict(
                        side=side,
                        added=k,
                        core=j,
                        cluster=cluster,
                        records=len(core_rows),
                        tethered=sum(r["tether"] for r in core_rows),
                        **{key: g[cluster]["span"] for key, g in groups.items()},
                    )
                )
    save_csv("native.csv", nat)
    save_csv("extensions.csv", table)
    save_csv("paired_intervals.csv", ci)
    save_csv("core_sensitivity.csv", by_core)
    controls(rows)
    figure(table, by_core)


if __name__ == "__main__":
    main()
