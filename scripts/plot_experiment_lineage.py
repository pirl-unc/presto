"""Generate clean lineage & diagnostic figures for docs/experiment_lineage.md."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "docs" / "figures" / "lineage"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#fafafa",
            "axes.edgecolor": "#cccccc",
            "axes.grid": True,
            "grid.color": "#e5e7eb",
            "grid.linewidth": 0.7,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#d1d5db",
        }
    )


def plot_01_era_sota_trajectory() -> None:
    """Normalized % of Best External Specialist SoTA across Presto architectural eras."""
    eras = [
        "v4.10 C2/C4\n(Dec 7, 13k H100)\nIMGT+KO anchors",
        "v5.0 W5B/W5C\n(Dec 10, 3k H100)\nIMGT+Biophys",
        "V6_v3 / V6.5 L\n(Dec 12-13, 4-6k A100)\nScratch IMGT",
        "V6_v4 @ 1k\n(Dec 12, 1k L4)\n1k speed ref",
        "V8.5h joint_causal\n(Dec 17, 1k L4)\nZero-IMGT 10/10",
        "V8.5h compact_prog\n(Dec 17, 1.5k T4)\nCollapsed (stopped)",
    ]
    # All normalized to canonical sota_scoreboard.py denominators:
    # 1:99 I = 0.5550 (BigMHC_EL), 1:99 II = 0.4333 (NMPII4.3 EL),
    # IC50 I = 0.7794 (MHCf BA), IC50 II = 0.7779 (NMPII4.3 BA),
    # HL74 = 0.2903 (NMPstab 1.0), CD8+ = 0.7013 (BigMHC_IM), CD4+ = 0.6524 (NMPII4.3 EL)
    metrics = {
        "1:99 I (BigMHC_EL)": [95.4, 92.6, 89.4, 67.0, 40.0, 12.3],
        "1:99 II (NMPII EL)": [94.2, 86.5, 96.2, 55.8, 34.6, 17.3],
        "IC50 I (MHCf BA)": [104.1, 100.4, 95.9, 87.1, 38.3, 15.0],
        "IC50 II (NMPII BA)": [79.5, 71.9, 60.9, 52.8, 32.1, -21.9],
        "HL74 (NMPstab 1.0)": [np.nan, 129.8, 81.8, 63.2, 73.3, 21.7],
        "CD8+ (BigMHC_IM)": [94.2, 92.9, 92.5, 86.5, 73.6, 59.5],
        "CD4+ (NMPII EL)": [91.3, 92.7, 94.9, 92.7, 76.8, 76.7],
    }
    colors = {
        "1:99 I (BigMHC_EL)": "#2563eb",
        "1:99 II (NMPII EL)": "#0891b2",
        "IC50 I (MHCf BA)": "#16a34a",
        "IC50 II (NMPII BA)": "#65a30d",
        "HL74 (NMPstab 1.0)": "#d97706",
        "CD8+ (BigMHC_IM)": "#9333ea",
        "CD4+ (NMPII EL)": "#db2777",
    }
    markers = {
        "1:99 I (BigMHC_EL)": "o",
        "1:99 II (NMPII EL)": "s",
        "IC50 I (MHCf BA)": "^",
        "IC50 II (NMPII BA)": "v",
        "HL74 (NMPstab 1.0)": "D",
        "CD8+ (BigMHC_IM)": "P",
        "CD4+ (NMPII EL)": "X",
    }

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [2.2, 1.0]}
    )
    x = np.arange(len(eras))
    for label, vals in metrics.items():
        y = np.array(vals, dtype=float)
        mask = np.isfinite(y)
        ax1.plot(
            x[mask],
            y[mask],
            marker=markers[label],
            linewidth=2.0,
            markersize=6.5,
            label=label,
            color=colors[label],
        )

    ax1.axhline(100.0, color="#111827", linestyle="--", linewidth=1.2, alpha=0.75)
    ax1.text(1.35, 103.5, "100% Best External Specialist SoTA", fontsize=8.8, color="#111827")
    ax1.axhline(0.0, color="#9ca3af", linestyle=":", linewidth=1.0)
    ax1.axvline(3.5, color="#dc2626", linestyle=":", linewidth=1.3, alpha=0.65)
    ax1.text(
        3.58,
        134.0,
        "Zero-IMGT / Zero-Sidecar\n+ Wave 10/11 Era (V8.x)\n(1k steps vs 3-13k; HL74 103% @ 500)",
        fontsize=8.1,
        color="#991b1b",
        va="top",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(eras, fontsize=8.3)
    ax1.set_ylabel("% of Best External Specialist SoTA (Held-Out VAL)")
    ax1.set_ylim(-30, 140)
    ax1.set_title("A. Normalized Predictive Trajectory Across Presto Eras")
    ax1.legend(loc="lower left", ncol=2, fontsize=8.0)

    # Panel B: Architectural Purity & Biological Causality Capability Score
    caps = [
        "v4.10\n(Dec 7)",
        "v5.0\n(Dec 10)",
        "V6 / V6.5\n(Dec 12-13)",
        "V8.5c\n(Dec 15)",
        "V8.5h\njoint_causal",
    ]
    y_pos = np.arange(len(caps))
    # Count of architectural milestones achieved (out of 6):
    # 1. Scratch (no warm-start) 2. Zero IMGT / 9-mer sidecars 3. Seq-only class invariance
    # 4. Native seq-only CRISPR KO + TEIPP 5. Decoupled MS RT/IM/DIA-DDA 6. 10/10 Causality
    scores = [1, 2, 3, 5, 6]
    bar_colors = ["#94a3b8", "#64748b", "#3b82f6", "#f59e0b", "#10b981"]
    bars = ax2.barh(
        y_pos, scores, color=bar_colors, height=0.58, edgecolor="#1f2937", linewidth=0.6
    )
    notes = [
        "Warm-start + IMGT + KO anchors",
        "Unified biophys + IMGT",
        "From scratch + Seq-only PASS",
        "Zero sidecars + HL74=143.8%",
        "10/10 Causality + RT 0.94 + IM 0.71",
    ]
    for bar, note in zip(bars, notes, strict=True):
        ax2.text(
            0.12,
            bar.get_y() + bar.get_height() / 2.0,
            note,
            va="center",
            ha="left",
            fontsize=8.2,
            color="#111827",
            fontweight="normal",
        )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(caps, fontsize=8.8)
    ax2.set_xlim(0, 6.4)
    ax2.set_xlabel("Causal & Zero-Sidecar Milestones (out of 6)")
    ax2.set_title("B. Mechanistic Causality Progression")
    ax2.invert_yaxis()

    fig.suptitle(
        "Presto Lineage (Dec 2026): High-Water Predictive Accuracy vs. Zero-Sidecar Causal Realism",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT_DIR / "01_presto_era_sota_trajectory.png", dpi=170)
    plt.close(fig)


def plot_02_v85g_ablation() -> None:
    """Plot V8.5g 4-arm controlled ablation directly from summary.json."""
    summary_path = (
        REPO
        / "experiments"
        / "2026-12-16_1625_antigravity_presto-v85g-causal-noninterference-ablation"
        / "summary.json"
    )
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    arms_order = [
        ("joint_control", "Joint Control (6.71M)", "#64748b", "--"),
        ("progressive_soft", "Progressive Soft (6.71M)", "#ef4444", ":"),
        ("progressive_causal_guarded", "Prog + Causal Guards (7.31M, WINNER)", "#10b981", "-"),
        ("progressive_causal_ewc", "Prog + Causal + EWC (7.31M)", "#f59e0b", "-."),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.8, 4.9), gridspec_kw={"width_ratios": [1.1, 1.35]}
    )

    for key, label, col, ls in arms_order:
        traj = data["arms"][key]["trajectory"]
        steps = [r["step"] for r in traj]
        avgs = [r["sota_scoreboard"]["overall_7metric_avg_pct"] for r in traj]
        ax1.plot(steps, avgs, label=label, color=col, linestyle=ls, marker="o", linewidth=2.2)

    for boundary, name in [(45, "S1→S2"), (120, "S2→S3"), (225, "S3→S4")]:
        ax1.axvline(boundary, color="#9ca3af", linestyle=":", linewidth=1.0)
        ax1.text(boundary + 3, 20.0, name, fontsize=8.0, color="#6b7280")
    ax1.set_xlabel("Optimizer Step (S_2.6M, bs=96, Colab High-RAM T4 fp16)")
    ax1.set_ylabel("All-7 Avg % of Best External SoTA")
    ax1.set_title("A. V8.5g Stage-by-Stage Trajectory (Steps 45 → 300)")
    ax1.set_ylim(19, 44)
    ax1.legend(loc="upper left", fontsize=8.2)

    # Panel B: Step 300 breakdown
    metric_keys = [
        ("ppv_1to99_I_pres", "1:99 I"),
        ("ppv_1to99_II_pres", "1:99 II"),
        ("ic50_i", "IC50 I"),
        ("ic50_ii", "IC50 II"),
        ("hl_clean74_rho", "HL74"),
        ("cd8_macro_auc", "CD8+"),
        ("cd4_macro_auc", "CD4+"),
        ("__all7__", "All-7 Avg"),
    ]
    x = np.arange(len(metric_keys))
    w = 0.2
    for idx, (key, label, col, _) in enumerate(arms_order):
        sb = data["arms"][key]["final"]["sota_scoreboard"]
        vals = [
            sb["overall_7metric_avg_pct"] if mk == "__all7__" else sb["metrics"][mk]["pct_of_sota"]
            for mk, _ in metric_keys
        ]
        ax2.bar(x + (idx - 1.5) * w, vals, width=w, label=label, color=col, alpha=0.9)

    ax2.axhline(0.0, color="#374151", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([m[1] for m in metric_keys], fontsize=8.8)
    ax2.set_ylabel("% of Best External Specialist SoTA (Step 300)")
    ax2.set_title("B. Step-300 Per-Task Breakdown (Causal Guards Rescue HL74 & IC50 II)")
    ax2.legend(loc="upper left", fontsize=7.8)

    fig.suptitle(
        "Presto V8.5g Controlled 4-Arm Causal Non-Interference Ablation (Exact Same Seed & Data)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT_DIR / "02_v85g_causal_noninterference_ablation.png", dpi=170)
    plt.close(fig)


def plot_03_ic50_audit_and_v85h() -> None:
    """Plot Cheng-Prusoff I_fluor vs I_radio audit + V8.5h L4 joint_causal vs T4 compact_prog."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.9))

    # Panel A: Exact matched (peptide, groove1, groove2) fluor - radio shifts (MHC-I vs MHC-II)
    groups = [
        "VAL I_radio\nPMID:16172378\n(100% binder)",
        "VAL I_fluor\nPMID:22943201\n(7% binder)",
        "Δ MHC-I pur\nfluor - radio\n(n=27, 96%>0)",
        "Δ MHC-I cell\nfluor - radio\n(n=31, 97%>0)",
        "Δ MHC-II pur\nfluor - radio\n(n=24, 54%>0)",
    ]
    means = [0.94, 3.91, 1.537, 1.467, 0.122]
    bar_cols = ["#2563eb", "#f97316", "#dc2626", "#b91c1c", "#64748b"]
    x = np.arange(len(groups))
    bars = ax1.bar(x, means, color=bar_cols, width=0.58, edgecolor="#1f2937", linewidth=0.7)
    ax1.errorbar(
        [2, 3, 4],
        [1.496, 1.443, 0.056],
        yerr=[
            [1.496 - 0.932, 1.443 - 1.022, 0.056 - (-0.928)],
            [2.055 - 1.496, 1.874 - 1.443, 1.173 - 0.056],
        ],
        fmt="ko",
        capsize=4,
        linewidth=1.5,
        label="Matched median + IQR (exact g1+g2)",
    )
    y_tops = [1.06, 4.03, 2.16, 1.98, 1.28]
    for i, (bar, m, yt) in enumerate(zip(bars, means, y_tops, strict=True)):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            yt,
            f"{m:+.2f}" if i >= 2 else f"{m:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
        )
    ax1.axhline(0.0, color="#374151", linewidth=0.8)
    ax1.axhline(2.699, color="#16a34a", linestyle="--", linewidth=1.1, label="500 nM cutoff (2.70)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=7.8)
    ax1.set_ylabel("log10(IC50 nM)  [or Δ log10(nM)]")
    ax1.set_ylim(-1.15, 4.85)
    ax1.set_title("A. Forensic Audit: MHC-I (+1.5) vs MHC-II (+0.1) + VAL Paper Skew")
    ax1.legend(loc="upper right", fontsize=7.8)

    # Panel B: V8.5h L4 joint_causal vs T4 compact_prog at Step 1,000
    m_labels = [
        "1:99 I",
        "1:99 II\n(MS)",
        "IC50 I",
        "IC50 II",
        "HL74",
        "CD8+",
        "CD4+",
        "Causality\n(×10%)",
    ]
    joint_1k = [40.0, 34.6, 38.3, 32.1, 73.3, 73.6, 76.8, 100.0]
    prog_1k = [3.9, 15.4, 25.6, 10.5, 28.1, 60.6, 80.3, 90.0]
    prog_15k = [12.3, 17.3, 15.0, -21.9, 21.7, 59.5, 76.7, 90.0]

    xb = np.arange(len(m_labels))
    bw = 0.26
    ax2.bar(
        xb - bw,
        joint_1k,
        width=bw,
        color="#10b981",
        label="V85h joint_causal @ 1k (L4 bf16, LIVE, 10/10)",
    )
    ax2.bar(
        xb,
        prog_1k,
        width=bw,
        color="#f59e0b",
        label="V85h compact_prog @ 1k (T4 fp16, collapsed)",
    )
    ax2.bar(
        xb + bw,
        prog_15k,
        width=bw,
        color="#ef4444",
        label="V85h compact_prog @ 1.5k (T4 fp16, stopped)",
    )
    ax2.axhline(0.0, color="#374151", linewidth=0.8)
    ax2.axhline(100.0, color="#111827", linestyle="--", linewidth=1.0, alpha=0.7)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(m_labels, fontsize=8.2)
    ax2.set_ylabel("% of Best External Specialist SoTA")
    ax2.set_ylim(-28, 115)
    ax2.set_title("B. V8.5h Full-Scale (M_5.3M): Joint Causal Wins Decisively")
    ax2.legend(loc="upper left", fontsize=7.8)

    fig.suptitle(
        "Dec 17 Diagnostics: Assay-Shift Ground Truth & Why We Keep Causal Guards "
        "While Dropping Progressive Staging",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT_DIR / "03_ic50_cheng_prusoff_and_v85h_comparison.png", dpi=170)
    plt.close(fig)


def main() -> None:
    _style()
    plot_01_era_sota_trajectory()
    plot_02_v85g_ablation()
    plot_03_ic50_audit_and_v85h()
    print("Wrote 3 lineage figures to", OUT_DIR)


if __name__ == "__main__":
    main()
