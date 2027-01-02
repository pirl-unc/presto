"""Plot validation diagnostics on the single largest Class II assay panel."""

import csv
from pathlib import Path
import json

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
cfg = json.loads((here / "launch.json").read_text())
out = here.parent / "results"
with (out / "panels.csv").open() as f:
    data = [r for r in csv.DictReader(f) if r["study"] == "pmid:15749848"]
with (here.parents[1] / cfg["gcp"] / "results" / "class2-trajectory.csv").open() as f:
    trajectory = list(csv.DictReader(f))
assert data[-1]["source"] == "reference"
x = np.array([int(r["source"]) for r in data[:-1]])
np.testing.assert_array_equal(x, [int(r['step']) for r in trajectory])


def series(key):
    return np.array([float(r[key]) for r in data[:-1]])


ink, muted = "#142c43", "#4e6273"
teal, blue, amber = "#00786d", "#3f55ba", "#a54913"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": muted,
        "xtick.color": muted,
        "ytick.color": muted,
        "font.family": "DejaVu Sans",
    }
)
fig, axs = plt.subplots(1, 2, figsize=(11.8, 4.95))
fig.subplots_adjust(left=0.064, right=0.973, top=0.72, bottom=0.245, wspace=0.22)
fig.text(0.042, 0.91, "The model learns which MHC prefers which peptide", size=18, weight="bold")
fig.text(
    0.043,
    0.843,
    "G1  /  Class II validation     •     IC50 panel from one HLA-DR study     •     "
    "124 peptides, 14 alleles",
    color=muted,
    fontsize=11,
)
for ax in axs:
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.grid(axis="y", color="#dce5ea", lw=0.9)
    ax.set_axisbelow(True)
    ax.set_xticks(x, ["500", "1,000", "1,500", "2,000", "2,500", "2,972"])
    ax.set_xlim(350, 3110)
    ax.set_xlabel("Optimizer step", labelpad=8)
    ax.tick_params(axis='x', labelsize=9)
ax = axs[0]
ax.set_title("Rank correlation with measured IC50", loc="left", pad=14, weight="bold", size=12)
for key, name, color in [
    ("peptide_mean_spearman", "Peptide mean", blue),
    ("mean_allele_spearman", "Within allele", teal),
]:
    vals = series(key)
    ax.plot(x, vals, color=color, marker='o', lw=2.6, ms=5)
    ax.text(515, vals[0] + (0.056 if color == blue else -0.079), name, color=color, weight="bold")
    ax.text(2972, vals[-1] + 0.042, f"{vals[-1]:.3f}", color=color, ha='right', weight='bold')
ax.set_ylim(0.14, 0.89)
ax.set_yticks([0.2, 0.4, 0.6, 0.8])
ax = axs[1]
ax.set_title(
    "Agreement on changes in allele preference", loc="left", pad=14, weight="bold", size=12
)
ax.set_ylim(0.14, 0.89)
ax.set_yticks([0.2, 0.4, 0.6, 0.8])
ax.fill_between(x, series("lo"), series("hi"), alpha=0.15, color=teal, lw=0)
ax.plot(x, series("interaction_r"), color=teal, marker="o", lw=2.6, ms=5)
baseline = float(data[-1]["interaction_r"])
ax.axhline(baseline, color=amber, lw=1.4, ls="--")
ax.text(460, baseline + 0.026, f"NetMHCIIpan 4.3 BA    {baseline:.3f}", color=amber, weight="bold")
ax.text(500, 0.162, "G1    0.287", color=teal, weight='bold')
ax.text(2972, 0.670, "0.595", color=teal, ha="right", weight='bold')
fig.text(
    0.044,
    0.088,
    "Left   Spearman correlations across peptide means and averaged across alleles. "
    "Right   Correlation of measured and predicted",
    color=muted,
    fontsize=9.5,
)
fig.text(
    0.044,
    0.044,
    "four-cell contrasts with a 95% peptide bootstrap interval. "
    "The reference may share training examples with this historical panel.",
    color=muted,
    fontsize=9.5,
)
fig.savefig(out / "learning.png", dpi=150)
