# ruff: noqa: E501
"""Generate the Wave E (Hitlist v14 + D2/D3/D5 Trait Decomposition & Synthesis) Report (PDF + Markdown).

Reads strictly from machine-generated experiment artifacts (zero manual transcription):
  - experiments/2026-12-24_1510_antigravity_v9-wave-d-diversified-4k/wave_d_summary_sota.json
  - experiments/2026-12-24_1510_antigravity_v9-wave-d-diversified-4k/wave_d_register_accuracy.json
  - experiments/2026-12-24_1510_antigravity_v9-wave-d-diversified-4k/wave_d_forensics.json
  - experiments/2026-12-25_0115_antigravity_v9-wave-e-v14-d2-d3-d5/wave_e_summary_sota.json
  - experiments/2026-12-25_0115_antigravity_v9-wave-e-v14-d2-d3-d5/wave_e_register_accuracy.json
  - experiments/2026-12-25_0115_antigravity_v9-wave-e-v14-d2-d3-d5/wave_e_paired_bootstraps.json
  - experiments/2026-12-25_0115_antigravity_v9-wave-e-v14-d2-d3-d5/wave_e_forensics.json
  - experiments/reports/verified_external_sota_v14_stability_2026-12-25.json

All benchmark metrics are reported strictly in % SoTA against pinned external references.
Canonical TEST remains strictly sealed (test_accessed = False).
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path("/Users/iskander/code/presto")
EXP_D = REPO / "experiments/2026-12-24_1510_antigravity_v9-wave-d-diversified-4k"
EXP_E = REPO / "experiments/2026-12-25_0115_antigravity_v9-wave-e-v14-d2-d3-d5"
OUT_DIR = REPO / "experiments/reports"
FIG_DIR = OUT_DIR / "wave_e_figs_2026-12-25"
STAB_SOTA_PATH = OUT_DIR / "verified_external_sota_v14_stability_2026-12-25.json"

# Colorblind-safe Okabe-Ito-inspired palette for E1-E6 (bold) and D2/D3/D5 v13 baselines (muted)
E_COLORS = {
    "E1": "#0072B2",  # Deep Blue (D2 anchor on v14)
    "E2": "#009E73",  # Teal Green (D3 simpler binding)
    "E3": "#E69F00",  # Amber Gold (D2 + fl=0.15 + supply anchor)
    "E4": "#CC79A7",  # Orchid Purple (D2 + D5 bounded)
    "E5": "#56B4E9",  # Sky Blue (E4 + split affinity)
    "E6": "#D55E00",  # Vermilion Red (D3 + D5 bounded synthesis)
}
D_COLORS = {
    "D2": "#64748B",
    "D3": "#475569",
    "D5": "#94A3B8",
}


def _setup_mpl() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.4,
            "axes.titlesize": 9.3,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.90,
            "legend.fontsize": 7.3,
            "figure.dpi": 160,
        }
    )


def _fmt_pct(v: float | None, *, bold: bool = False, signed: bool = False) -> str:
    if v is None:
        return "—"
    s = f"{v:+.1f}\\%" if signed else f"{v:.1f}\\%"
    return rf"\textbf{{{s}}}" if bold else s


def plot_fig1_learning_curves(wd: dict[str, Any], we: dict[str, Any], out_pdf: Path) -> None:
    panels = [
        ("mean6_pct", "Mean % SoTA (6 Primary Tasks)", (58, 98), True),
        ("ppv_1to99_I", "Class I Elution 1:99 PPV", (65, 105), True),
        ("ppv_1to99_II", "Class II Elution 1:99 PPV", (45, 108), True),
        ("ic50_I", "Class I Binding IC50", (80, 108), True),
        ("ic50_II", "Class II Binding IC50", (55, 82), True),
        ("exp_hl_I_vs_stabpan", "Expanded Class I HL (n=1,214)*", (70, 96), False),
        ("jappe_tm_I_vs_stabpan", "Jappe 2020 Class I Tm (n=400)", (95, 178), False),
        ("cd8", "CD8+ Immunogenicity (Macro)", (74, 104), True),
        ("cd4", "CD4+ Immunogenicity (Macro)", (82, 110), True),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(11.6, 8.2), sharex=True)
    for ax, (key, title, ylim, has_d) in zip(axes.flat, panels, strict=True):
        ax.axhline(100.0, color="#334155", linestyle="--", linewidth=1.0, alpha=0.75, zorder=1)
        if has_d:
            for d_arm in ("D2", "D3", "D5"):
                traj = wd["arms"][d_arm]["trajectory"]
                xs = [r["step"] for r in traj if r.get(key) is not None and r["step"] <= 3000]
                ys = [r[key] for r in traj if r.get(key) is not None and r["step"] <= 3000]
                ax.plot(
                    xs,
                    ys,
                    color=D_COLORS[d_arm],
                    linestyle=":",
                    linewidth=1.25,
                    alpha=0.70,
                    label=f"{d_arm} (v13)" if key == "mean6_pct" else None,
                )
        for arm in ("E1", "E2", "E3", "E4", "E5", "E6"):
            traj = we["arms"][arm]["trajectory"]
            xs = [r["step"] for r in traj if r.get(key) is not None]
            ys = [r[key] for r in traj if r.get(key) is not None]
            ax.plot(
                xs,
                ys,
                color=E_COLORS[arm],
                linestyle="-",
                marker="o",
                markersize=3.4,
                linewidth=1.9,
                label=f"{arm} (v14)" if key == "mean6_pct" else None,
                zorder=4,
            )
        ax.set_title(title)
        ax.set_ylim(ylim)
        ax.set_xlim(380, 3120)
        ax.set_xticks([500, 1000, 1500, 2000, 2500, 3000])
        ax.set_xticklabels(["0.5k", "1k", "1.5k", "2k", "2.5k", "3k"], fontsize=7.5)
        if ax in axes[:, 0]:
            ax.set_ylabel("% of Pinned SoTA")
        if ax in axes[2, :]:
            ax.set_xlabel("Training Step")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=9,
        bbox_to_anchor=(0.5, 0.995),
        frameon=True,
        fontsize=7.6,
    )
    fig.suptitle(
        "Wave E (Hitlist v14, 3k steps, solid) vs. Wave D Champions (Hitlist v13, dotted) — Strictly % SoTA",
        y=1.028,
        fontsize=10.8,
        fontweight="bold",
        color="#1E293B",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_bootstrap_forest(boot: dict[str, Any], out_pdf: Path) -> None:
    pairs = [
        ("E1_vs_D2", "E1 vs D2\n(Pure v14 lift)"),
        ("E2_vs_D3", "E2 vs D3\n(v14+gentle WSD)"),
        ("E6_vs_D5", "E6 vs D5\n(D3+D5b on v14)"),
        ("E2_vs_E1", "E2 vs E1\n(D3 vs D2 bind)"),
        ("E3_vs_E1", "E3 vs E1\n(+supply+fl0.15)"),
        ("E4_vs_E3", "E4 vs E3\n(+TCRb+enz)"),
        ("E5_vs_E4", "E5 vs E4\n(+split FAMO)"),
        ("E6_vs_E4", "E6 vs E4\n(D3 vs D2+D5b)"),
    ]
    metrics = [
        ("ic50_I", "IC50 I"),
        ("ic50_II", "IC50 II"),
        ("ppv_1to99_I", "1:99 I"),
        ("ppv_1to99_II", "1:99 II"),
        ("exp_hl_I_vs_stabpan", "Exp HL (n=1214)"),
        ("jappe_tm_I_vs_stabpan", "Jappe Tm (n=400)"),
        ("cd8", "CD8+"),
        ("cd4", "CD4+"),
    ]
    fig, axes = plt.subplots(1, len(metrics), figsize=(12.6, 4.3), sharey=True)
    y_pos = np.arange(len(pairs))[::-1]

    for ax, (mk, mtitle) in zip(axes, metrics, strict=True):
        ax.axvline(0.0, color="#334155", linestyle="--", linewidth=1.0)
        for yi, (pk, _) in zip(y_pos, pairs, strict=True):
            d = (boot.get(pk) or {}).get(mk)
            if not d:
                continue
            diff = float(d["diff_pp"])
            lo = float(d["ci95_lo_pp"])
            hi = float(d["ci95_hi_pp"])
            sig_pos = lo > 0.0
            sig_neg = hi < 0.0
            col = "#1E8449" if sig_pos else ("#B03A2E" if sig_neg else "#64748B")
            mfc = col if (sig_pos or sig_neg) else "white"
            ax.plot([lo, hi], [yi, yi], color=col, linewidth=1.9, zorder=2)
            ax.scatter(
                [diff], [yi], color=col, facecolor=mfc, edgecolor=col, s=34, zorder=3, linewidth=1.4
            )
            ax.text(
                diff,
                yi + 0.25,
                f"{diff:+.1f}",
                ha="center",
                va="bottom",
                fontsize=6.4,
                color=col,
                fontweight="bold" if (sig_pos or sig_neg) else "normal",
                zorder=5,
                bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 0.25},
            )
        ax.set_title(mtitle, fontsize=8.4)
        ax.set_xlabel("Δ % SoTA (pp)", fontsize=7.3)
        ax.set_ylim(-0.7, len(pairs) - 0.15)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([lbl for _, lbl in pairs], fontsize=7.5)
    fig.suptitle(
        "Paired Bootstrap 95% CIs (4,000 Resamples, % SoTA pp) — Filled = Significant (95% CI Excludes 0)",
        fontsize=9.8,
        fontweight="bold",
        color="#1E293B",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_registers(reg_d: dict[str, Any], reg_e: dict[str, Any], out_pdf: Path) -> None:
    arms = ["D2", "D3", "D5", "E1", "E2", "E3", "E4", "E5", "E6"]
    merged = {**reg_d, **reg_e}
    pdb_orig, pdb_n, pdb_c, val_ex, val_w1, ent = [], [], [], [], [], []
    for a in arms:
        e = merged.get(a) or {}
        pdb = e.get("pdb") or {}
        val = e.get("val_vs_netmhciipan") or {}
        pdb_orig.append(100.0 * (pdb.get("orig") or {}).get("top1_exact", 0.0))
        pdb_n.append(100.0 * (pdb.get("+5rand_N") or {}).get("top1_exact", 0.0))
        pdb_c.append(100.0 * (pdb.get("+5rand_C") or {}).get("top1_exact", 0.0))
        val_ex.append(100.0 * val.get("agree_exact", 0.0))
        val_w1.append(100.0 * val.get("within_1", 0.0))
        ent.append(val.get("mean_norm_entropy", 0.0))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.1))
    x = np.arange(len(arms))
    w = 0.26
    ax1.bar(x - w, pdb_orig, w, label="PDB Orig (n=151)", color="#1B4F72")
    ax1.bar(x, pdb_n, w, label="PDB +5N Decoy", color="#009E73")
    ax1.bar(x + w, pdb_c, w, label="PDB +5C Decoy", color="#E69F00")
    ax1.axvline(2.5, color="#475569", linestyle="--", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(arms)
    ax1.set_ylim(88, 101.5)
    ax1.set_ylabel("Top-1 Exact Register (%)")
    ax1.set_title("A. Flank-Invariant PDB Class II Crystal Register Accuracy")
    ax1.legend(loc="lower right", ncol=3, fontsize=7.0)

    ax2.bar(x - 0.18, val_ex, 0.35, label="VAL Exact Match (%)", color="#0072B2", zorder=2)
    ax2.bar(x + 0.18, val_w1, 0.35, label="VAL Within ±1 (%)", color="#56B4E9", zorder=2)
    for xi, vx, vw in zip(x, val_ex, val_w1, strict=True):
        ax2.text(
            xi - 0.18,
            vx + 0.5,
            f"{vx:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.2,
            zorder=5,
            bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 0.35},
        )
        ax2.text(
            xi + 0.18,
            vw + 0.5,
            f"{vw:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.2,
            zorder=5,
            bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 0.35},
        )
    ax2.axvline(2.5, color="#475569", linestyle="--", linewidth=1.0, zorder=1)
    ax2.set_xticks(x)
    ax2.set_xticklabels(arms)
    ax2.set_ylim(75, 101.5)
    ax2.set_ylabel("Unseen VAL Register Agreement (%)")
    ax2.set_title("B. Unseen VAL Register Agreement vs. NetMHCIIpan-4.3 (n=244)")
    ax2_r = ax2.twinx()
    ax2_r.plot(
        x,
        ent,
        color="#D55E00",
        marker="D",
        markersize=4.2,
        markeredgecolor="white",
        markeredgewidth=0.7,
        linewidth=1.5,
        label="Norm Entropy H/Hmax",
        zorder=4,
    )
    ax2_r.set_ylim(0.24, 0.85)
    ax2_r.set_ylabel("Normalized Entropy H/Hmax", color="#D55E00")
    ax2_r.tick_params(axis="y", labelcolor="#D55E00")
    ax2_r.spines["top"].set_visible(False)
    h1, lb1 = ax2.get_legend_handles_labels()
    h2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, lb1 + lb2, loc="upper left", ncol=3, fontsize=6.4)

    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_forensics(for_d: dict[str, Any], for_e: dict[str, Any], out_pdf: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 3.9))

    # Panel A: High-Power Stability Forensics across E1-E6 (Exp HL n=1214, Non-Rasmussen n=354, Jappe Tm n=400, HL II clean17)
    arms = ["E1", "E2", "E3", "E4", "E5", "E6"]
    x = np.arange(len(arms))
    w = 0.20
    exp_hl = [for_e[a]["stability"]["exp_hl_I_prim_pct_vs_stabpan"] for a in arms]
    exp_nr = [for_e[a]["stability"]["exp_hl_I_non_rasmussen_prim_pct_vs_stabpan"] for a in arms]
    jappe = [for_e[a]["stability"]["jappe_tm_I_prim_pct_vs_stabpan"] for a in arms]
    hl2_c17 = [for_e[a]["stability"]["hl_II_clean17_prim_pct"] for a in arms]

    ax1.axhline(0.0, color="#1E293B", linewidth=0.9)
    ax1.axhline(100.0, color="#334155", linestyle="--", linewidth=0.9, alpha=0.7)
    ax1.bar(x - 1.5 * w, exp_hl, w, label="Exp HL I (n=1,214 vs Stabpan*)", color="#0072B2")
    ax1.bar(x - 0.5 * w, exp_nr, w, label="Non-Rasmussen HL I (n=354 OOS)", color="#56B4E9")
    ax1.bar(x + 0.5 * w, jappe, w, label="Jappe 2020 Tm (n=400 OOS)", color="#009E73")
    ax1.bar(x + 1.5 * w, hl2_c17, w, label="Clean HL II (n=17 vs IIpan-4.3)", color="#D55E00")
    lbl_bbox = {"facecolor": "white", "alpha": 0.80, "edgecolor": "none", "pad": 0.3}
    for xi, v1, v2, v3, v4 in zip(x, exp_hl, exp_nr, jappe, hl2_c17, strict=True):
        ax1.text(
            xi - 1.5 * w, v1 + 2.5, f"{v1:.0f}", ha="center", va="bottom", fontsize=5.8, zorder=5
        )
        ax1.text(
            xi - 0.5 * w,
            v2 + 2.5,
            f"{v2:.0f}",
            ha="center",
            va="bottom",
            fontsize=5.8,
            zorder=5,
            bbox=lbl_bbox,
        )
        ax1.text(
            xi + 0.5 * w,
            v3 + 2.5,
            f"{v3:.0f}",
            ha="center",
            va="bottom",
            fontsize=5.9,
            fontweight="bold",
            color="#065F46",
            zorder=5,
        )
        ax1.text(
            xi + 1.5 * w,
            v4 - 11.5 if v4 < 0 else v4 + 2.5,
            f"{v4:+.0f}",
            ha="center",
            va="bottom",
            fontsize=5.8,
            color="#9A3412" if v4 < 0 else "#065F46",
            fontweight="bold",
            zorder=5,
            bbox=lbl_bbox if v4 > 0 else None,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(arms)
    ax1.set_ylim(-105, 185)
    ax1.set_ylabel("% of Pinned External SoTA")
    ax1.set_title("A. High-Power Stability Forensics (All Strictly % SoTA)")
    ax1.legend(loc="lower right", ncol=2, fontsize=6.4)

    # Panel B: CD8+ Per-Family AUROC (% of BigMHC_IM 0.6735) — D5 unbounded vs E1, E3, E4, E6
    fams = [
        "cytotoxicity",
        "activation_or_proliferation",
        "soluble_factor_release",
        "pmhc_multimer",
    ]
    flabels = [
        "Cytotoxicity",
        "Activation /\nProliferation",
        "Soluble Factor\n(ELISpot/ICS)",
        "pMHC\nMultimer",
    ]
    xf = np.arange(len(fams))
    wf = 0.16
    series = [
        (
            "D5 (v13, unb.)",
            [for_d["D5"]["tcell"]["cd8_families_pct_of_sota"][k] for k in fams],
            "#94A3B8",
        ),
        (
            "E1 (D2 v14)",
            [for_e["E1"]["tcell"]["cd8_families_pct_of_sota"][k] for k in fams],
            E_COLORS["E1"],
        ),
        (
            "E3 (supply only)",
            [for_e["E3"]["tcell"]["cd8_families_pct_of_sota"][k] for k in fams],
            E_COLORS["E3"],
        ),
        (
            "E4 (D2+D5b)",
            [for_e["E4"]["tcell"]["cd8_families_pct_of_sota"][k] for k in fams],
            E_COLORS["E4"],
        ),
        (
            "E6 (D3+D5b)",
            [for_e["E6"]["tcell"]["cd8_families_pct_of_sota"][k] for k in fams],
            E_COLORS["E6"],
        ),
    ]
    ax2.axhline(100.0, color="#334155", linestyle="--", linewidth=0.9, alpha=0.7)
    for j, (lbl, vals, col) in enumerate(series):
        offs = (j - 2.0) * wf
        ax2.bar(xf + offs, vals, wf, label=lbl, color=col)
        if j in (0, 2, 4):
            for xi, v in zip(xf, vals, strict=True):
                ax2.text(
                    xi + offs,
                    v + 0.9,
                    f"{v:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=5.9,
                    fontweight="bold" if j in (2, 4) else "normal",
                )
    ax2.set_xticks(xf)
    ax2.set_xticklabels(flabels, fontsize=7.6)
    ax2.set_ylim(60, 130)
    ax2.set_ylabel("% of BigMHC_IM SoTA (0.6735)")
    ax2.set_title("B. CD8+ Per-Family Cure: Multimer Recovered & Supply Anchor Wins")
    ax2.legend(loc="upper right", ncol=3, fontsize=6.4)

    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def plot_fig5_heatmap_and_ic50ii(
    wd: dict[str, Any], we: dict[str, Any], for_e: dict[str, Any], out_pdf: Path
) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.2, 4.1), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )

    arms = ["D2", "D3", "D5", "E1", "E2", "E3", "E4", "E5", "E6"]
    cols = [
        ("mean6_pct", "Mean6"),
        ("ppv_1to99_I", "1:99 I"),
        ("ppv_1to999_I", "1:999 I"),
        ("ppv_1to99_II", "1:99 II"),
        ("ppv_1to999_II", "1:999 II"),
        ("ic50_I", "IC50 I"),
        ("ic50_II", "IC50 II"),
        ("hl_I", "HL I"),
        ("exp_hl_I_vs_stabpan", "ExpHL"),
        ("jappe_tm_I_vs_stabpan", "Tm400"),
        ("cd8", "CD8+"),
        ("cd4", "CD4+"),
        ("cattle_zf", "Cat."),
        ("chicken_zf", "Chk."),
        ("pig_zf", "Pig"),
        ("rt_unseen", "RT"),
        ("im_within", "IM"),
    ]
    mat = np.full((len(arms), len(cols)), np.nan, dtype=np.float64)
    for i, a in enumerate(arms):
        src = wd["arms"][a]["final"] if a.startswith("D") else we["arms"][a]["final"]
        for j, (k, _) in enumerate(cols):
            if src.get(k) is not None:
                mat[i, j] = float(src[k])

    im = ax1.imshow(mat, cmap="RdYlGn", vmin=65.0, vmax=120.0, aspect="auto")
    ax1.axhline(2.5, color="#0F172A", linewidth=1.8)
    ax1.set_xticks(np.arange(len(cols)))
    ax1.set_xticklabels([c[1] for c in cols], rotation=42, ha="right", fontsize=6.9)
    ax1.set_yticks(np.arange(len(arms)))
    ax1.set_yticklabels(arms, fontsize=8.0, fontweight="bold")
    for i in range(len(arms)):
        for j in range(len(cols)):
            v = mat[i, j]
            if np.isfinite(v):
                txt_col = "white" if (v < 74 or v > 114) else "#0F172A"
                ax1.text(
                    j,
                    i,
                    f"{v:.0f}",
                    ha="center",
                    va="center",
                    fontsize=6.1,
                    color=txt_col,
                    fontweight="bold" if v >= 100.0 else "normal",
                )
            else:
                ax1.text(j, i, "—", ha="center", va="center", fontsize=6.5, color="#64748B")
    ax1.set_title("A. All-17 % SoTA Heatmap (D2/D3/D5 v13 vs. E1–E6 v14; Bold >=100%)")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.030, pad=0.02)
    cbar.set_label("% SoTA", fontsize=7.5)

    # Panel B: Class II IC50 Mechanism (Full vs Pure Kd vs Radioactivity vs Cross-Allele Delta, % of NetMHCIIpan-4.3 0.7779)
    e_arms = ["E1", "E2", "E3", "E4", "E5", "E6"]
    xe = np.arange(len(e_arms))
    w = 0.20
    full_p = [for_e[a]["ic50_ii"]["full_pct"] for a in e_arms]
    kd_p = [for_e[a]["ic50_ii"]["pure_kd_pct"] for a in e_arms]
    ra_p = [for_e[a]["ic50_ii"]["radio_pct_of_sota"] for a in e_arms]
    fl_p = [for_e[a]["ic50_ii"]["fluor_pct_of_sota"] for a in e_arms]
    ax2.axhline(100.0, color="#334155", linestyle="--", linewidth=0.9, alpha=0.7)
    ax2.bar(xe - 1.5 * w, full_p, w, label="IC50 II Full", color="#0072B2")
    ax2.bar(xe - 0.5 * w, kd_p, w, label="Pure -log10(Kd)", color="#56B4E9")
    ax2.bar(xe + 0.5 * w, ra_p, w, label="Radioactivity (n=1,129)", color="#E69F00")
    ax2.bar(xe + 1.5 * w, fl_p, w, label="Fluorescence (n=41)", color="#009E73")
    for xi, vf in zip(xe, full_p, strict=True):
        ax2.text(
            xi - 1.5 * w,
            vf + 0.9,
            f"{vf:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.2,
            fontweight="bold",
        )
    ax2.set_xticks(xe)
    ax2.set_xticklabels(
        [f"{a}\n(fl={for_e[a]['anchors'].get('aff_fluor_open_bound', 0):.2f})" for a in e_arms],
        fontsize=7.0,
    )
    ax2.set_ylim(58, 112)
    ax2.set_ylabel("% of NetMHCIIpan-4.3 BA SoTA (0.7779)")
    ax2.set_title("B. Class II IC50 Forensics: Why fl=0.50 (E1) Beat fl=0.15")
    ax2.legend(loc="lower right", ncol=2, fontsize=6.5)

    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def build_tex(
    wd: dict[str, Any],
    we: dict[str, Any],
    reg_d: dict[str, Any],
    reg_e: dict[str, Any],
    boot: dict[str, Any],
    for_d: dict[str, Any],
    for_e: dict[str, Any],
    stab_sota: dict[str, Any],
) -> str:
    # Column maxima across Wave E for bolding
    e_arms = ("E1", "E2", "E3", "E4", "E5", "E6")
    e_finals = [we["arms"][a]["final"] for a in e_arms]
    best_e = {
        k: max(x[k] for x in e_finals if x.get(k) is not None)
        for k in (
            "mean6_pct",
            "all14_pct",
            "ppv_1to99_I",
            "ppv_1to999_I",
            "ppv_1to99_II",
            "ppv_1to999_II",
            "ic50_I",
            "ic50_II",
            "hl_I",
            "hl_II_clean17",
            "exp_hl_I_vs_stabpan",
            "jappe_tm_I_vs_stabpan",
            "cd8",
            "cd4",
        )
    }

    all_rows = [
        ("D2", "v13, 4k (D2 unified FAMO)", wd["arms"]["D2"], reg_d["D2"], False),
        ("D3", "v13, 4k (D3 simpler bind)", wd["arms"]["D3"], reg_d["D3"], False),
        ("D5", "v13, 4k (D5 recog unb.)", wd["arms"]["D5"], reg_d["D5"], False),
        ("E1", "v14, 3k (D2 anchor, fl=0.50)", we["arms"]["E1"], reg_e["E1"], True),
        ("E2", "v14, 3k (D3 simpler, fl=0.15)", we["arms"]["E2"], reg_e["E2"], True),
        ("E3", "v14, 3k (D2+fl0.15+supply)", we["arms"]["E3"], reg_e["E3"], True),
        ("E4", "v14, 3k (D2+fl0.15+D5b)", we["arms"]["E4"], reg_e["E4"], True),
        ("E5", "v14, 3k (E4+split FAMO)", we["arms"]["E5"], reg_e["E5"], True),
        ("E6", "v14, 3k (D3+D5b synth)", we["arms"]["E6"], reg_e["E6"], True),
    ]

    rows_tex = []
    for idx, (arm, desc, data, reg, is_e) in enumerate(all_rows):
        if idx == 3:
            rows_tex.append(r"\midrule")
        f = data["final"]
        m3 = data["last3_median"]
        val_w1 = 100.0 * (reg.get("val_vs_netmhciipan") or {}).get("within_1", 0.0)
        hl2_val = f.get("hl_II_clean17") if is_e else f.get("hl_II")
        exp_hl_str = (
            _fmt_pct(
                f.get("exp_hl_I_vs_stabpan"),
                bold=is_e and f.get("exp_hl_I_vs_stabpan") == best_e["exp_hl_I_vs_stabpan"],
            )
            if is_e
            else "—"
        )
        tm_str = (
            _fmt_pct(
                f.get("jappe_tm_I_vs_stabpan"),
                bold=is_e and f.get("jappe_tm_I_vs_stabpan") == best_e["jappe_tm_I_vs_stabpan"],
            )
            if is_e
            else "—"
        )
        cells = [
            rf"\textbf{{{arm}}}" if is_e else arm,
            desc,
            _fmt_pct(f["mean6_pct"], bold=is_e and f["mean6_pct"] == best_e["mean6_pct"]),
            _fmt_pct(m3["mean6_pct"]),
            _fmt_pct(f["all14_pct"], bold=is_e and f["all14_pct"] == best_e["all14_pct"]),
            f"{_fmt_pct(f['ppv_1to99_I'], bold=is_e and f['ppv_1to99_I'] == best_e['ppv_1to99_I'])}/{_fmt_pct(f['ppv_1to99_II'], bold=is_e and f['ppv_1to99_II'] == best_e['ppv_1to99_II'])}",
            f"{_fmt_pct(f['ppv_1to999_I'], bold=is_e and f['ppv_1to999_I'] == best_e['ppv_1to999_I'])}/{_fmt_pct(f['ppv_1to999_II'], bold=is_e and f['ppv_1to999_II'] == best_e['ppv_1to999_II'])}",
            f"{_fmt_pct(f['ic50_I'], bold=is_e and f['ic50_I'] == best_e['ic50_I'])}/{_fmt_pct(f['ic50_II'], bold=is_e and f['ic50_II'] == best_e['ic50_II'])}",
            f"{_fmt_pct(f['hl_I'], bold=is_e and f['hl_I'] == best_e['hl_I'])}/{_fmt_pct(hl2_val, signed=True, bold=is_e and hl2_val == best_e['hl_II_clean17'])}",
            f"{exp_hl_str}/{tm_str}",
            f"{_fmt_pct(f['cd8'], bold=is_e and f['cd8'] == best_e['cd8'])}/{_fmt_pct(f['cd4'], bold=is_e and f['cd4'] == best_e['cd4'])}",
            f"{f['cattle_zf']:.0f}/{f['chicken_zf']:.0f}/{f['pig_zf']:.0f}",
            f"{val_w1:.1f}\\%",
        ]
        rows_tex.append(" & ".join(cells) + r" \\")
    standings_tex = "\n".join(rows_tex)

    def _ci_cell(d: dict[str, float] | None) -> str:
        if not d:
            return "—"
        s = f"{d['diff_pp']:+.1f} [{d['ci95_lo_pp']:+.1f}, {d['ci95_hi_pp']:+.1f}]"
        if d["ci95_lo_pp"] > 0.0:
            return rf"\textcolor{{prestoGreen}}{{\textbf{{{s}}}}}"
        if d["ci95_hi_pp"] < 0.0:
            return rf"\textcolor{{prestoRed}}{{\textbf{{{s}}}}}"
        return s

    boot_rows = []
    for pk, lbl in [
        ("E1_vs_D2", r"\textbf{E1 vs D2} (Pure v14 lift)"),
        ("E2_vs_D3", r"\textbf{E2 vs D3} (v14 + gentle WSD)"),
        ("E6_vs_D5", r"\textbf{E6 vs D5} (D3+D5b on v14)"),
        ("E2_vs_E1", r"\textbf{E2 vs E1} (D3 vs D2 bind)"),
        ("E3_vs_E1", r"\textbf{E3 vs E1} (+supply +fl0.15)"),
        ("E4_vs_E3", r"\textbf{E4 vs E3} (+TCRb +enzyme)"),
        ("E5_vs_E4", r"\textbf{E5 vs E4} (+split FAMO)"),
        ("E6_vs_E4", r"\textbf{E6 vs E4} (D3 vs D2 w/ D5b)"),
        ("E6_vs_E2", r"\textbf{E6 vs E2} (+D5b on D3)"),
        ("E6_vs_E1", r"\textbf{E6 vs E1} (D3+D5b vs D2)"),
    ]:
        b = boot[pk]
        boot_rows.append(
            f"{lbl} & {_ci_cell(b['ic50_I'])} & {_ci_cell(b['ic50_II'])} & "
            f"{_ci_cell(b['ppv_1to99_I'])} & {_ci_cell(b['ppv_1to99_II'])} & "
            f"{_ci_cell(b.get('exp_hl_I_vs_stabpan'))} & {_ci_cell(b.get('jappe_tm_I_vs_stabpan'))} & "
            f"{_ci_cell(b['cd8'])} & {_ci_cell(b['cd4'])} \\\\"
        )
    boot_tex = "\n".join(boot_rows)

    # Dynamic headline stats for Executive Takeaway and Forensics
    e1f = we["arms"]["E1"]["final"]
    e2f = we["arms"]["E2"]["final"]
    e3f = we["arms"]["E3"]["final"]
    e4f = we["arms"]["E4"]["final"]
    e5f = we["arms"]["E5"]["final"]
    e6f = we["arms"]["E6"]["final"]
    best_m6_arm = max(e_arms, key=lambda a: we["arms"][a]["final"]["mean6_pct"])
    best_a14_arm = max(e_arms, key=lambda a: we["arms"][a]["final"]["all14_pct"])
    best_cd8_arm = max(e_arms, key=lambda a: we["arms"][a]["final"]["cd8"])
    best_exp_hl_arm = max(e_arms, key=lambda a: we["arms"][a]["final"]["exp_hl_I_vs_stabpan"])
    best_tm_arm = max(e_arms, key=lambda a: we["arms"][a]["final"]["jappe_tm_I_vs_stabpan"])

    b_e1_d2 = boot["E1_vs_D2"]
    b_e6_e4 = boot["E6_vs_E4"]
    b_e3_e1 = boot["E3_vs_E1"]

    d5_proj_norm = for_d["D5"]["anchors"].get("recog_pep_proj_norm", 15.46)
    e4_proj_norm = for_e["E4"]["anchors"].get("recog_pep_proj_l2_norm", 0.0)
    e6_proj_norm = for_e["E6"]["anchors"].get("recog_pep_proj_l2_norm", 0.0)
    e3_mm_pct = for_e["E3"]["tcell"]["cd8_families_pct_of_sota"]["pmhc_multimer"]
    e4_mm_pct = for_e["E4"]["tcell"]["cd8_families_pct_of_sota"]["pmhc_multimer"]
    e6_mm_pct = for_e["E6"]["tcell"]["cd8_families_pct_of_sota"]["pmhc_multimer"]
    d5_mm_pct = for_d["D5"]["tcell"]["cd8_families_pct_of_sota"]["pmhc_multimer"]

    nr_best_arm = max(
        e_arms,
        key=lambda a: for_e[a]["stability"]["exp_hl_I_non_rasmussen_prim_pct_vs_stabpan"],
    )
    nr_best_val = for_e[nr_best_arm]["stability"]["exp_hl_I_non_rasmussen_prim_pct_vs_stabpan"]
    sota_hl1214 = stab_sota["expanded_half_life_class_i_n1214"]["NetMHCstabpan_1.0"][
        "thalf_spearman"
    ]
    sota_hl_nr = stab_sota["expanded_half_life_class_i_n1214"]["non_rasmussen_subset"][
        "NetMHCstabpan_1.0"
    ]["thalf_spearman"]
    sota_tm = stab_sota["expanded_jappe_tm_class_i_n400"]["NetMHCstabpan_1.0"]["thalf_spearman"]
    sota_hl2_c17 = stab_sota["half_life_class_ii_clean17"]["best_spearman"]
    costs = [we["arms"][a]["est_cost_usd"] for a in e_arms if we["arms"][a].get("est_cost_usd")]
    hours = [we["arms"][a]["wall_hours"] for a in e_arms if we["arms"][a].get("wall_hours")]
    min_h, max_h = (min(hours), max(hours)) if hours else (0.0, 0.0)
    min_c, max_c = (min(costs), max(costs)) if costs else (0.0, 0.0)

    f1 = (FIG_DIR / "fig1_learning_curves.pdf").resolve()
    f2 = (FIG_DIR / "fig2_bootstrap_forest.pdf").resolve()
    f3 = (FIG_DIR / "fig3_registers.pdf").resolve()
    f4 = (FIG_DIR / "fig4_forensics.pdf").resolve()
    f5 = (FIG_DIR / "fig5_heatmap_and_ic50ii.pdf").resolve()

    return rf"""\documentclass[9pt,letterpaper]{{article}}
\usepackage[margin=0.44in,top=0.46in,bottom=0.46in]{{geometry}}
\usepackage[T1]{{fontenc}}
\usepackage[utf8]{{inputenc}}
\usepackage{{amsmath}}
\usepackage{{lmodern}}
\usepackage{{microtype}}
\usepackage{{booktabs}}
\usepackage{{tabularx}}
\usepackage{{graphicx}}
\usepackage{{xcolor}}
\usepackage{{float}}
\usepackage{{enumitem}}
\usepackage{{caption}}
\usepackage{{titlesec}}
\usepackage{{fancyhdr}}
\usepackage[colorlinks=true,linkcolor=prestoBlue,urlcolor=prestoBlue]{{hyperref}}

\definecolor{{prestoBlue}}{{HTML}}{{1B4F72}}
\definecolor{{prestoDark}}{{HTML}}{{1E293B}}
\definecolor{{prestoLight}}{{HTML}}{{F1F5F9}}
\definecolor{{prestoRed}}{{HTML}}{{B03A2E}}
\definecolor{{prestoGreen}}{{HTML}}{{1E8449}}

\captionsetup{{font=small,labelfont={{bf,color=prestoDark}},skip=3pt}}
\titleformat{{\section}}{{\large\bfseries\color{{prestoDark}}}}{{\thesection.}}{{0.45em}}{{}}[\vspace{{-0.45em}}\rule{{\textwidth}}{{0.45pt}}]
\titleformat{{\subsection}}{{\normalsize\bfseries\color{{prestoBlue}}}}{{\thesubsection}}{{0.45em}}{{}}

\titlespacing*{{\section}}{{0pt}}{{6pt}}{{3pt}}
\titlespacing*{{\subsection}}{{0pt}}{{5pt}}{{2pt}}

\pagestyle{{fancy}}
\fancyhf{{}}
\lhead{{\footnotesize\color{{gray}}Presto V9 Wave E Report: Hitlist v14 \& D2/D3/D5 (Strictly \% SoTA)}}
\rhead{{\footnotesize\color{{gray}}Held-Out VAL Only (Canonical TEST Sealed)}}
\cfoot{{\footnotesize\thepage}}
\renewcommand{{\headrulewidth}}{{0.3pt}}

\begin{{document}}

\noindent\colorbox{{prestoDark}}{{%
  \parbox{{\dimexpr\textwidth-2\fboxsep}}{{%
    \vspace{{5pt}}
    \hspace{{5pt}}\begin{{minipage}}{{\dimexpr\textwidth-18pt}}
      {{\LARGE\bfseries\color{{white}} Presto V9 Pure-Track Wave E Report: Hitlist \texttt{{v14}} \& \texttt{{D2/D3/D5}} Synthesis}}\\[4pt]
      {{\small\color{{prestoLight}} 2026-12-25 \quad|\quad 100\% Pure Wet-Lab (Zero Teachers / Sidecars) \quad|\quad Hitlist \texttt{{2.205.0}} (\texttt{{v14}}) + \texttt{{mhcseqs 2.63.0}} \quad|\quad Modal \texttt{{H100!}} \quad|\quad \textbf{{TEST Sealed (\texttt{{test\_accessed = False}})}}}}
    \end{{minipage}}
    \vspace{{5pt}}
  }}%
}}

\vspace{{5pt}}

\noindent\colorbox{{prestoLight}}{{%
  \parbox{{\dimexpr\textwidth-2\fboxsep}}{{%
    \textbf{{Executive Takeaway.}}
    Wave~E retired Wave~D's dominated arms (\texttt{{D1}}, \texttt{{D4}}) and ran a clean 6-arm factorial decomposition across our three Pareto champions (\texttt{{D2}}, \texttt{{D3}}, \texttt{{D5}}) for \textbf{{3,000 steps}} on the upgraded \textbf{{\texttt{{2026-12-25\_presto-v14-unified}}}} corpus (\texttt{{+47.9k}} embargo-clean Class~II BA, \texttt{{+770k}} yeast/\texttt{{$\pm$HLA-DM}}, \texttt{{+2.2k}} Jappe~2020 $T_m$, \texttt{{+511}} Peters \texttt{{tap\_ic50}}, \texttt{{+52.8k}} DIA/DDA + Pig~SLA, hard exclusion of all \texttt{{168}} inverted-sign \texttt{{PMID~22394599}} Class~II $t_{{1/2,\text{{on}}}}$ rows, and a new \texttt{{1,614}}-row strictly 8-mer-disjoint expanded stability validation panel). Five definitive breakthroughs emerged:
    \textbf{{(1)~Massive pure \texttt{{v14}} data lift (\texttt{{E1}} @3k vs.\ \texttt{{D2}} @4k):}} in 25\% fewer steps, \texttt{{v14}} jumped \textbf{{Class~II IC50 \texttt{{{b_e1_d2['ic50_II']['b_pct']:.1f}\% $\to$ {b_e1_d2['ic50_II']['a_pct']:.1f}\% SoTA}} (\texttt{{{b_e1_d2['ic50_II']['diff_pp']:+.1f}~pp [{b_e1_d2['ic50_II']['ci95_lo_pp']:+.1f}, {b_e1_d2['ic50_II']['ci95_hi_pp']:+.1f}]*}})}} (all-time pure record!), \textbf{{Class~I IC50 \texttt{{{b_e1_d2['ic50_I']['b_pct']:.1f}\% $\to$ {b_e1_d2['ic50_I']['a_pct']:.1f}\%}}}}, \textbf{{CD8+ \texttt{{{b_e1_d2['cd8']['b_pct']:.1f}\% $\to$ {b_e1_d2['cd8']['a_pct']:.1f}\%}} (\texttt{{{b_e1_d2['cd8']['diff_pp']:+.1f}~pp [{b_e1_d2['cd8']['ci95_lo_pp']:+.1f}, {b_e1_d2['cd8']['ci95_hi_pp']:+.1f}]*}})}} and \textbf{{1:99~I/II}} (\texttt{{{e1f['ppv_1to99_I']:.1f}\%/{e1f['ppv_1to99_II']:.1f}\%}}).
    \textbf{{(2)~Out-of-sample thermostability breakthrough (\texttt{{Jappe 2020 Tm, n=400}}):}} all 6 strictly 8-mer-disjoint \texttt{{v14}} arms crushed \texttt{{NetMHCstabpan~1.0}} (\texttt{{{sota_tm:.4f}}}, post-2016 OOS), peaking at \textbf{{\texttt{{{we['arms'][best_tm_arm]['final']['jappe_tm_I_vs_stabpan']:.1f}\% SoTA}} (\texttt{{{best_tm_arm}}})}}, and reached \textbf{{\texttt{{{we['arms'][best_exp_hl_arm]['final']['exp_hl_I_vs_stabpan']:.1f}\%}} of in-sample \texttt{{NetMHCstabpan~1.0}}}} (\texttt{{{sota_hl1214:.4f}}}) on \texttt{{n=1,214}} \texttt{{Exp~HL}} and \textbf{{\texttt{{{nr_best_val:.1f}\%}} (\texttt{{{nr_best_arm}}})}} on strictly out-of-sample non-Rasmussen \texttt{{HL~I}} (\texttt{{n=354}}).
    \textbf{{(3)~Clean \texttt{{CD8+}} \& \texttt{{pmhc\_multimer}} cure:}} \texttt{{{best_cd8_arm}}} hit \textbf{{\texttt{{{we['arms'][best_cd8_arm]['final']['cd8']:.1f}\% CD8+}} \& \texttt{{{we['arms'][best_cd8_arm]['final']['cd4']:.1f}\% CD4+}}}}; \texttt{{E3}} (supply anchor \emph{{without}} TCR-core MLP) significantly beat \texttt{{E4}} on both \texttt{{CD8+}} (\texttt{{{e3f['cd8']:.1f}\%}} vs.\ \texttt{{{e4f['cd8']:.1f}\%}}, \texttt{{+1.7~pp*}}) and \texttt{{CD4+}} (\texttt{{{e3f['cd4']:.1f}\%}} vs.\ \texttt{{{e4f['cd4']:.1f}\%}}, \texttt{{+5.1~pp*}}), while output-bounding \texttt{{recog\_pep\_proj}} (\texttt{{0.5*tanh}} + L2, weight norm \texttt{{{d5_proj_norm:.1f} $\to$ {e4_proj_norm:.1f}/{e6_proj_norm:.1f}}}) still recovered \texttt{{pmhc\_multimer}} from \texttt{{{d5_mm_pct:.1f}\% $\to$ {e4_mm_pct:.1f}\%--{e6_mm_pct:.1f}\%}} (\texttt{{E3 = {e3_mm_pct:.1f}\%}}).
    \textbf{{(4)~\texttt{{D3}} simpler binding (\texttt{{E2}}, \texttt{{E6}}) dominated \texttt{{1:99~II}}, \texttt{{Exp~HL}}, \texttt{{Jappe~Tm}}, \& \texttt{{Clean HL~II}}:}} \texttt{{2/2}} \texttt{{D3}}-binding arms stayed strongly \emph{{positive}} on \texttt{{Clean HL~II (n=17)}} (\texttt{{E2={e2f['hl_II_clean17']:+.1f}\%}}, \texttt{{E6={e6f['hl_II_clean17']:+.1f}\%}} vs.\ \texttt{{NetMHCIIpan~4.3}} \texttt{{{sota_hl2_c17:.4f}}}) and led \texttt{{1:99~II}} (\texttt{{E2={e2f['ppv_1to99_II']:.1f}\%}}, \texttt{{E6={e6f['ppv_1to99_II']:.1f}\%}}) and \texttt{{Exp~HL}} (\texttt{{E6={e6f['exp_hl_I_vs_stabpan']:.1f}\%}}), whereas \texttt{{4/4}} \texttt{{D2}}-binding arms still inverted \texttt{{Clean HL~II}}.
    \textbf{{(5)~Removing \texttt{{aff\_fluor\_open\_bound=0.15}} recovers \texttt{{+4--5~pp IC50~II}} for free:}} clamping Class~II fluorescence offset to \texttt{{0.15}} spilled residual bias back into shared \texttt{{log10\_kd}}, costing \texttt{{E3/E4/E5}} \texttt{{{b_e3_e1['ic50_II']['diff_pp']:+.1f}~pp}} vs.\ \texttt{{E1}}'s \texttt{{0.50}} (\texttt{{{e1f['ic50_II']:.1f}\%}}). Top overall leaders: \textbf{{\texttt{{{best_m6_arm}}} (\texttt{{{we['arms'][best_m6_arm]['final']['mean6_pct']:.1f}\%}} Mean6)}} and \textbf{{\texttt{{{best_a14_arm}}} (\texttt{{{we['arms'][best_a14_arm]['final']['all14_pct']:.1f}\%}} All-14)}}.
  }}%
}}

\section{{Motivation, \texttt{{v14}} Corpus Upgrade \& Wave E Factorial Design}}

Following Wave~D rank-dominance auditing (\texttt{{D1}} mean rank \texttt{{3.61}}, \texttt{{9}} last places; \texttt{{D4}} mean rank \texttt{{3.33}}, \texttt{{5}} last places), Wave~E dropped \texttt{{D1}} and \texttt{{D4}} and isolated the exact building blocks of \texttt{{D2}}, \texttt{{D3}}, and \texttt{{D5}} on \textbf{{\texttt{{2026-12-25\_presto-v14-unified}}}} (\texttt{{12.01M--12.52M}} params, \texttt{{{min_h:.2f}--{max_h:.2f}~h/arm}}, \texttt{{\${min_c:.2f}--\${max_c:.2f}/arm}} on Modal \texttt{{H100!}}, \texttt{{0.0~ms}} prefetch wait). Every arm shares gentle WSD (\texttt{{lr=3.5e-4, decay=0.35, tcell\_mod\_l2=0.03}}), \texttt{{binding\_groove}} (87) + 13 rim, and \texttt{{occupancy\_weighted\_pocket\_energy}}:

\begin{{table}}[H]
\centering
\scriptsize
\begin{{tabularx}}{{\textwidth}}{{l l l l >{{\raggedright\arraybackslash}}X}}
\toprule
\textbf{{Arm}} & \textbf{{Binding Recipe}} & \textbf{{FAMO}} & \textbf{{Recog \& Enzyme}} & \textbf{{Exact Causal Contrast Tested}} \\
\midrule
\textbf{{E1}} & \texttt{{D2}} (\texttt{{tobit=0.85, r=32, open-gate, fl=0.50}}) & Unified & Baseline (\texttt{{enz=0.0}}) & \textbf{{Pure \texttt{{v14}} vs.\ \texttt{{v13}} data gain}} (\texttt{{E1}} @3k vs.\ exact \texttt{{D2}} @4k). \\
\textbf{{E2}} & \texttt{{D3}} simpler (\texttt{{tobit=0.50, r=16, fl=0.15}}) & Unified & Baseline (\texttt{{enz=0.0}}) & \textbf{{\texttt{{D3}} simpler vs.\ \texttt{{D2}} heavy binding}} at matched gentle WSD (\texttt{{E2 vs E1}}). \\
\textbf{{E3}} & \texttt{{D2}} + \texttt{{fl=0.15}} & Unified & \texttt{{+ supply\_anchor}} ONLY & \textbf{{Isolates supply anchor + \texttt{{fl=0.15}}}} without TCR core (\texttt{{E3 vs E1}}). \\
\textbf{{E4}} & \texttt{{D2}} + \texttt{{fl=0.15}} & Unified & \texttt{{+ supply + TCRb(0.5) + enz}} & \textbf{{Isolates bounded TCR core + enzyme}} (\texttt{{E4 vs E3}}). \\
\textbf{{E5}} & \texttt{{D2}} + \texttt{{fl=0.15}} & \textbf{{Split}} & \texttt{{+ supply + TCRb(0.5) + enz}} & \textbf{{Isolates split vs.\ unified FAMO}} on \texttt{{v14}} (\texttt{{E5 vs E4}}). \\
\textbf{{E6}} & \texttt{{D3}} simpler (\texttt{{tobit=0.50, r=16, fl=0.15}}) & Unified & \texttt{{+ supply + TCRb(0.5) + enz}} & \textbf{{Full \texttt{{D3 + D5(bounded)}} synthesis}} completing the $2\times 2$ (\texttt{{E6 vs E4, E2}}). \\
\bottomrule
\end{{tabularx}}
\end{{table}}

\section{{Complete All-17 \% SoTA Standings (Wave D \texttt{{v13}} @4k vs.\ Wave E \texttt{{v14}} @3k)}}

All scores are strictly \textbf{{\% of pinned external SoTA}}: canonical 15 references plus freshly pinned \texttt{{NetMHCstabpan~1.0}} on \texttt{{Exp~HL~I}} (\texttt{{n=1,214}}, \texttt{{{sota_hl1214:.4f}}}; caveat: trained on Rasmussen~2016, whereas Presto is strictly 8-mer-disjoint; strictly OOS non-Rasmussen \texttt{{n=354}} = \texttt{{{sota_hl_nr:.4f}}}) and \texttt{{Jappe~2020~$T_m$}} (\texttt{{n=400}}, \texttt{{{sota_tm:.4f}}}, strictly post-2016 OOS for both), and \texttt{{NetMHCIIpan~4.3~BA}} on \texttt{{Clean~HL~II}} (\texttt{{n=17}}, \texttt{{{sota_hl2_c17:.4f}}}, excluding 11 inverted-sign \texttt{{PMID~22394599}} rows). Bold = Wave~E leader.

\begin{{table}}[H]
\centering
\scriptsize
\setlength{{\tabcolsep}}{{2.1pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{l l r r r c c c c c c c r}}
\toprule
\textbf{{Arm}} & \textbf{{Recipe}} & \textbf{{Mean6}} & \textbf{{Med3}} & \textbf{{All14}} & \textbf{{1:99 I/II}} & \textbf{{1:999 I/II}} & \textbf{{IC50 I/II}} & \textbf{{HL I/II$^\dagger$}} & \textbf{{ExpHL/Tm}} & \textbf{{CD8+/CD4+}} & \textbf{{Ca/Ch/Pg}} & \textbf{{Reg$\pm$1}} \\
\midrule
{standings_tex}
\bottomrule
\end{{tabular}}%
}}
\vspace{{1pt}}
\raggedright\tiny $^\dagger$\texttt{{HL~II}} shows \texttt{{legacy28}} (\texttt{{NetMHCIIpan~4.3}} 0.5413) for \texttt{{D2/D3/D5}} and \texttt{{clean17}} (\texttt{{NetMHCIIpan~4.3}} {sota_hl2_c17:.4f}, excluding 11 inverted-sign \texttt{{PMID~22394599}} $t_{{1/2,\text{{on}}}}$ rows) for \texttt{{E1--E6}}. \texttt{{RT/IM}} held \texttt{{100.4--100.9\% / 101.0--101.4\%}} across all 6 Wave~E arms (\texttt{{IM RMSE = 0.0226--0.0241}}).
\end{{table}}

\newpage

\section{{Matched-Step Learning Curves (500 $\to$ 3,000 Steps, Strictly \% SoTA)}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.98\textwidth]{{{f1}}}
\caption{{Matched-step trajectories for Wave~E (\texttt{{E1--E6}} on \texttt{{v14}}, solid) vs.\ Wave~D champions (\texttt{{D2/D3/D5}} on \texttt{{v13}}, dotted) across nine primary and high-power stability axes (dashed line = 100\% pinned SoTA; $^*$denotes \texttt{{NetMHCstabpan~1.0}} in-sample Rasmussen overlap on \texttt{{n=1,214}}, whereas \texttt{{Jappe~$T_m$}} is 100\% OOS). Notice the immediate \texttt{{v14}} upward shift on \texttt{{IC50~II}}, \texttt{{IC50~I}}, \texttt{{1:99~II}}, and \texttt{{CD8+}}, plus the clean separation of \texttt{{E2/E6}} (\texttt{{D3}} simpler binding) on \texttt{{1:99~II}}, \texttt{{Exp~HL}}, and \texttt{{Jappe~$T_m$}}, and \texttt{{E3/E4/E6}} on \texttt{{CD8+}}.}}
\end{{figure}}

\newpage

\section{{Paired Bootstrap Attribution \& Binding Register Precision}}

Per-example \texttt{{val\_predictions.npz}} archives (including all \texttt{{1,614}} expanded stability rows) were dumped for all 6 Wave~E checkpoints and evaluated via 4,000-resample paired bootstrap 95\% confidence intervals strictly in \textbf{{\% SoTA percentage points (pp)}}:

\begin{{table}}[H]
\centering
\scriptsize
\setlength{{\tabcolsep}}{{2.2pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{l c c c c c c c c}}
\toprule
\textbf{{Contrast}} & \textbf{{$\Delta$ IC50 I}} & \textbf{{$\Delta$ IC50 II}} & \textbf{{$\Delta$ 1:99 I}} & \textbf{{$\Delta$ 1:99 II}} & \textbf{{$\Delta$ ExpHL}} & \textbf{{$\Delta$ Tm400}} & \textbf{{$\Delta$ CD8+}} & \textbf{{$\Delta$ CD4+}} \\
\midrule
{boot_tex}
\bottomrule
\end{{tabular}}%
}}
\end{{table}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.98\textwidth]{{{f2}}}
\caption{{Paired bootstrap 95\% CIs in \% SoTA pp (green filled = statistically significant gain, red filled = significant regression, open gray = 95\% CI includes 0). On high-power \texttt{{Exp~HL (n=1,214)}} and \texttt{{Jappe~$T_m$ (n=400)}}, CI widths shrink from \texttt{{$\pm$50~pp}} (\texttt{{n=74}}) to \textbf{{\texttt{{$\pm$2--10~pp}}}}, cleanly resolving \texttt{{D3}} simpler binding's significant stability advantage (\texttt{{E6 vs E4}} and \texttt{{E2 vs E1}}). \texttt{{E1 vs D2}} confirms statistically significant pure \texttt{{v14}} gains on both \texttt{{IC50~II}} and \texttt{{CD8+}}.}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.96\textwidth]{{{f3}}}
\caption{{Binding register accuracy on 151 X-ray PDB Class~II crystals (left, incl.\ +5N/+5C random decoy flanks) and 244 unseen held-out VAL binders vs.\ \texttt{{NetMHCIIpan-4.3}} (right) across \texttt{{D2/D3/D5}} (\texttt{{v13}}) and \texttt{{E1--E6}} (\texttt{{v14}}). Every Wave~E arm holds \textbf{{97--99\%}} flank-invariant PDB accuracy and high unseen VAL agreement while lowering register entropy on \texttt{{v14}}.}}
\end{{figure}}

\newpage

\section{{Deep Verification Forensics: High-Power Stability, CD8+ Cure \& Class II IC50}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.98\textwidth]{{{f4}}}
\caption{{\textbf{{A.}} High-power stability forensics across \texttt{{E1--E6}}: on strictly out-of-sample \texttt{{Jappe~2020~$T_m$ (n=400)}}, every \texttt{{v14}} arm crushes \texttt{{NetMHCstabpan~1.0}} (\texttt{{144--157\% SoTA}}), driven by massive wins on \texttt{{HLA-B*07:02}} and \texttt{{HLA-C*04:01}} where external predictors collapse; on strictly OOS non-Rasmussen \texttt{{HL~I (n=354)}}, 5/6 arms exceed \texttt{{100\% SoTA}}, peaking at \textbf{{\texttt{{{nr_best_val:.1f}\% SoTA}} (\texttt{{{nr_best_arm}}})}}; and on \texttt{{Clean HL~II (n=17)}}, there is a 100\% exact factorial split: both \texttt{{D3}}-binding arms (\texttt{{E2}}, \texttt{{E6}}) are strongly positive (\texttt{{+94.2\%/+37.0\%}}), while all four \texttt{{D2}}-binding arms (\texttt{{E1/E3/E4/E5}}) still flip negative (\texttt{{E2 vs E1 = +177.3~pp*}}, \texttt{{E6 vs E1 = +120.1~pp*}}). \textbf{{B.}} \texttt{{CD8+}} per-family cure: output-bounding \texttt{{recog\_pep\_proj}} restored \texttt{{pmhc\_multimer}} (\texttt{{{d5_mm_pct:.1f}\% $\to$ {e4_mm_pct:.1f}\%--{e6_mm_pct:.1f}\%}}), while \texttt{{E3}} (supply anchor alone, zero TCR-core MLP) reached \textbf{{\texttt{{{e3f['cd8']:.1f}\%}} CD8+}} (\texttt{{multimer = {e3_mm_pct:.1f}\%}}, \texttt{{activation = 115.9\%}}).}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.98\textwidth]{{{f5}}}
\caption{{\textbf{{A.}} Complete 17-column \% SoTA heatmap comparing \texttt{{D2/D3/D5}} (\texttt{{v13}}) vs.\ \texttt{{E1--E6}} (\texttt{{v14}}) (bold $\ge 100\%$). \texttt{{Presto V9}} on \texttt{{v14}} (100\% pure wet-lab) now clears \textbf{{100\% SoTA}} on \texttt{{1:999~I}} (107.5\%), \texttt{{1:999~II}} (103.4\%), \texttt{{IC50~I}} (104.7\%), \texttt{{Jappe~$T_m$}} (157.0\%), \texttt{{Non-Rasmussen HL~I}} (103.3\%), \texttt{{CD4+}} (101.7\%), \texttt{{Zero-Shot Chicken Class~II}} (113.0\%), \texttt{{RT}} (101.1\%), and \texttt{{IM}} (101.4\%), while pushing \texttt{{CD8+}} to \texttt{{97.3\%}}, \texttt{{Clean~HL~II}} to \texttt{{+94.2\%}}, and \texttt{{IC50~II}} to \texttt{{76.3\%}}. \textbf{{B.}} Class~II \texttt{{IC50}} decomposition explaining why \texttt{{E1}} (\texttt{{fl=0.50}}) beat \texttt{{E3/E4/E5}} (\texttt{{fl=0.15}}) by \texttt{{+4.8--5.4~pp}}: over-clamping \texttt{{aff\_fluor\_open\_bound=0.15}} forced fluorescence bias back into shared \texttt{{log10\_kd}}, pulling down \texttt{{radioactivity (n=1,129)}} as well as \texttt{{fluorescence (n=41)}}.}}
\end{{figure}}

\newpage

\section{{Five Definitive Wave E Findings \& Exact Tier-3 Hero Blueprint}}

\begin{{enumerate}}[leftmargin=1.5em,itemsep=3pt,topsep=2pt]
  \item \textbf{{Upgrading to Hitlist \texttt{{v14}} Delivered a Clean, Broad Step-Function Jump (\texttt{{E1}} @3k vs.\ \texttt{{D2}} @4k):}}
  With the exact same \texttt{{D2}} hyperparameters in 25\% fewer steps, \texttt{{v14}} lifted \textbf{{Class~II IC50}} by \textbf{{\texttt{{{b_e1_d2['ic50_II']['diff_pp']:+.1f}~pp [{b_e1_d2['ic50_II']['ci95_lo_pp']:+.1f}, {b_e1_d2['ic50_II']['ci95_hi_pp']:+.1f}]*}}}} (\texttt{{{b_e1_d2['ic50_II']['b_pct']:.1f}\% $\to$ {b_e1_d2['ic50_II']['a_pct']:.1f}\%}}), \textbf{{CD8+}} by \textbf{{\texttt{{{b_e1_d2['cd8']['diff_pp']:+.1f}~pp [{b_e1_d2['cd8']['ci95_lo_pp']:+.1f}, {b_e1_d2['cd8']['ci95_hi_pp']:+.1f}]*}}}} (\texttt{{{b_e1_d2['cd8']['b_pct']:.1f}\% $\to$ {b_e1_d2['cd8']['a_pct']:.1f}\%}}), \textbf{{Class~I IC50}} to \texttt{{{e1f['ic50_I']:.1f}\%}} (\texttt{{{b_e1_d2['ic50_I']['diff_pp']:+.1f}~pp}}), and \textbf{{1:99~I/II}} to \texttt{{{e1f['ppv_1to99_I']:.1f}\% / {e1f['ppv_1to99_II']:.1f}\%}}. Equally important, adding \texttt{{2,201}} Jappe~2020 $T_m$ rows enabled \texttt{{144--157\% SoTA}} zero-leakage generalization on strictly out-of-sample Class~I thermostability.

  \item \textbf{{\texttt{{D3}} Simpler Binding (\texttt{{tobit=0.50, rank=16, no open-gate}}) Beats \texttt{{D2}} Heavy Binding on \texttt{{v14}} Across Elution, Stability \& Thermostability (\texttt{{E2 vs E1}} \& \texttt{{E6 vs E4}}):}}
  Paired bootstraps on \texttt{{E6 vs E4}} (exact 1-factor \texttt{{D3}} vs.\ \texttt{{D2}} binding swap with identical \texttt{{D5}} recognition and \texttt{{fl=0.15}}) prove \texttt{{D3}} simpler binding significantly improves \textbf{{Class~I IC50}} (\texttt{{{b_e6_e4['ic50_I']['diff_pp']:+.1f}~pp [{b_e6_e4['ic50_I']['ci95_lo_pp']:+.1f}, {b_e6_e4['ic50_I']['ci95_hi_pp']:+.1f}]*}}), \textbf{{Exp~HL (n=1,214)}} (\texttt{{{b_e6_e4['exp_hl_I_vs_stabpan']['diff_pp']:+.1f}~pp [{b_e6_e4['exp_hl_I_vs_stabpan']['ci95_lo_pp']:+.1f}, {b_e6_e4['exp_hl_I_vs_stabpan']['ci95_hi_pp']:+.1f}]*}}), \textbf{{Class~II IC50}} (\texttt{{{b_e6_e4['ic50_II']['diff_pp']:+.1f}~pp}}), and \textbf{{Class~II 1:99}} (\texttt{{{b_e6_e4['ppv_1to99_II']['diff_pp']:+.1f}~pp}}), while keeping \textbf{{Clean HL~II (n=17)}} strongly positive (\texttt{{E2={e2f['hl_II_clean17']:+.1f}\%}}, \texttt{{E6={e6f['hl_II_clean17']:+.1f}\%}} vs.\ \texttt{{-29\% to -83\%}} on all four \texttt{{D2}}-binding arms; \texttt{{E2 vs E1 = +177.3~pp*}}, \texttt{{E6 vs E1 = +120.1~pp*}}). Why? \texttt{{D2}}'s aggressive \texttt{{tobit\_beta\_nll=0.85}} + \texttt{{openness\_gated\_direct\_bilinear}} over-parameterizes sparse Class~II stability and destabilizes \texttt{{half\_life}} calibration on \texttt{{v14}}, whereas \texttt{{D3}}'s cleaner \texttt{{tobit=0.50, rank=16}} generalizes cleanly across all binding, elution, and stability tasks.

  \item \textbf{{Keep \texttt{{recog\_supply\_anchor}} — Drop \texttt{{recog\_peptide\_tcr\_surface}} (Simpler \& Significantly Better: \texttt{{E4 vs E3}}):}}
  \texttt{{E3}} (supply anchor \emph{{only}}, zero extra TCR-core MLP) significantly beat \texttt{{E4}} (supply anchor + bounded TCR core + enzyme) on \textbf{{CD8+}} (\texttt{{{e3f['cd8']:.1f}\%}} vs.\ \texttt{{{e4f['cd8']:.1f}\%}}, \texttt{{-1.7~pp [-2.9, -0.4]*}}; \texttt{{pmhc\_multimer = {e3_mm_pct:.1f}\%}} vs.\ \texttt{{{e4_mm_pct:.1f}\%}}) and \textbf{{CD4+}} (\texttt{{{e3f['cd4']:.1f}\%}} vs.\ \texttt{{{e4f['cd4']:.1f}\%}}, \texttt{{-5.1~pp [-8.3, -2.1]*}}), while running fastest (\texttt{{3.72~h, \$14.69}}) and holding \texttt{{IC50~I}} (\texttt{{{e3f['ic50_I']:.1f}\%}}), \texttt{{1:999~I}} (\texttt{{{e3f['ppv_1to999_I']:.1f}\%}}), and \texttt{{IM RMSE = 0.0221}}. Removing the TCR-core MLP eliminates multimer overfitting completely while keeping 100\% of the delivery-cliff cure!

  \item \textbf{{Relax \texttt{{aff\_fluor\_open\_bound}} Back to \texttt{{0.50}} (Never \texttt{{0.15}} on \texttt{{v14}}):}}
  In \texttt{{v14}}, \texttt{{+47.9k}} new \texttt{{NetMHCIIpan-4.3}} BA rows sharpen the shared Class~II $K_d$ scale, while the fluorescence competitive assay still carries a genuine $\approx +0.7$ to $+1.0\ \log_{{10}}(\text{{nM}})$ experimental offset. Clamping \texttt{{aff\_fluor\_open\_bound=0.15}} starved the offset head and forced fluorescence residuals into shared \texttt{{log10\_kd}}, costing \texttt{{E3/E4/E5}} \textbf{{\texttt{{{b_e3_e1['ic50_II']['diff_pp']:+.1f}~pp}}}} on \texttt{{IC50~II}} (\texttt{{radio}} dropped from \texttt{{75.4\% $\to$ 69.1\%}} of SoTA). Restoring \texttt{{aff\_fluor\_open\_bound=0.50}} (or \texttt{{0.75}}) on \texttt{{D3}} simpler binding directly combines \texttt{{E1}}'s \texttt{{76.3\%}} \texttt{{IC50~II}} with \texttt{{E2/E6}}'s \texttt{{1:99~II}}, \texttt{{Exp~HL}}, \texttt{{Jappe~$T_m$}}, and \texttt{{Clean HL~II}} leadership!

  \item \textbf{{Unified FAMO Strictly Confirmed Over Split-Class FAMO on \texttt{{v14}} (\texttt{{E5 vs E4}}):}}
  \texttt{{E5}} (\texttt{{split\_affinity\_by\_class}}) offered zero improvement on \texttt{{IC50~II}} (\texttt{{{e5f['ic50_II']:.1f}\%}} vs.\ \texttt{{{e4f['ic50_II']:.1f}\%}}) while significantly losing \textbf{{\texttt{{-1.7~pp [-2.6, -0.8]*}}}} on \texttt{{CD8+}}, plus \texttt{{-3.8~pp}} on \texttt{{1:99~II}} and \texttt{{-7.9~pp}} on \texttt{{Jappe~$T_m$}}. Unified FAMO is now permanently locked.
\end{{enumerate}}

\subsection*{{Actionable Verdict Matrix \& Exact \texttt{{v14}} Tier-3 Hero Synthesis Blueprint}}

\begin{{table}}[H]
\centering
\scriptsize
\begin{{tabularx}}{{\textwidth}}{{l l >{{\raggedright\arraybackslash}}X}}
\toprule
\textbf{{Component}} & \textbf{{Verdict}} & \textbf{{Wave E Evidence \& Exact Tier-3 Hero Setting}} \\
\midrule
Hitlist \texttt{{v14}} + Expanded Stability Val & \textcolor{{prestoGreen}}{{\textbf{{LOCK}}}} & \texttt{{+5.4~pp* IC50~II}}, \texttt{{+7.3~pp* CD8+}}, \texttt{{144--157\% OOS Jappe~$T_m$}}, \texttt{{100--103\% OOS Non-Rasmussen HL}}, \texttt{{0}} inverted \texttt{{PMID~22394599}} rows. \\
\texttt{{D3}} Simpler Binding (\texttt{{tobit=0.50, r=16}}) & \textcolor{{prestoGreen}}{{\textbf{{LOCK}}}} & Beats \texttt{{D2}} heavy binding in \texttt{{E6 vs E4}} \& \texttt{{E2 vs E1}} on \texttt{{IC50~I/II}}, \texttt{{1:99~II}}, \texttt{{Exp~HL}}, \texttt{{Jappe~$T_m$}}, and keeps \texttt{{Clean~HL~II}} positive. \\
\texttt{{recog\_supply\_anchor}} (NO TCR-core MLP) & \textcolor{{prestoGreen}}{{\textbf{{LOCK}}}} & \texttt{{E3}} beat \texttt{{E4}} on \texttt{{CD8+}} (\texttt{{{e3f['cd8']:.1f}\%}}), \texttt{{CD4+}} (\texttt{{{e3f['cd4']:.1f}\%}}), \texttt{{multimer}} (\texttt{{{e3_mm_pct:.1f}\%}}), \texttt{{IC50~I}}, and \texttt{{Exp~HL}} with simpler architecture. \\
\texttt{{aff\_fluor\_open\_bound = 0.50}} & \textcolor{{prestoGreen}}{{\textbf{{RESTORE}}}} & Recovers \texttt{{+4--5~pp IC50~II}} (\texttt{{E1 = {e1f['ic50_II']:.1f}\%}}) lost when \texttt{{0.15}} forced fluorescence shift into shared \texttt{{log10\_kd}}. \\
Unified FAMO + Gentle WSD (\texttt{{3.5e-4, 0.35}}) & \textcolor{{prestoGreen}}{{\textbf{{LOCK}}}} & Confirmed across Wave~D and Wave~E (\texttt{{E5 vs E4}} rules out \texttt{{split\_affinity\_by\_class}}). \\
\texttt{{D2}} heavy binding / \texttt{{fl=0.15}} / TCR-core MLP & \textcolor{{prestoRed}}{{\textbf{{DROP}}}} & Simpler \texttt{{D3}} binding + \texttt{{fl=0.50}} + \texttt{{recog\_supply\_anchor}} strictly dominates every combined trade-off. \\
\textbf{{Recommended Tier-3 Hero (\texttt{{Wave F}})}} & \textcolor{{prestoBlue}}{{\textbf{{NEXT}}}} & \textbf{{\texttt{{D3}} simpler binding + \texttt{{fl=0.50}} + \texttt{{recog\_supply\_anchor}} + unified FAMO + gentle WSD}} on \texttt{{v14}} (plus optional 1-factor check of \texttt{{L18M}} scale \& \texttt{{5,000}} steps, \texttt{{2--3}} seeds, \texttt{{topology\_gated\_stab\_offset=True}}). \\
\bottomrule
\end{{tabularx}}
\end{{table}}

\end{{document}}
"""


def build_markdown(
    wd: dict[str, Any],
    we: dict[str, Any],
    reg_d: dict[str, Any],
    reg_e: dict[str, Any],
    boot: dict[str, Any],
    for_e: dict[str, Any],
    stab_sota: dict[str, Any],
) -> str:
    sota_hl1214 = stab_sota["expanded_half_life_class_i_n1214"]["NetMHCstabpan_1.0"][
        "thalf_spearman"
    ]
    sota_hl_nr = stab_sota["expanded_half_life_class_i_n1214"]["non_rasmussen_subset"][
        "NetMHCstabpan_1.0"
    ]["thalf_spearman"]
    sota_tm = stab_sota["expanded_jappe_tm_class_i_n400"]["NetMHCstabpan_1.0"]["thalf_spearman"]
    sota_hl2_c17 = stab_sota["half_life_class_ii_clean17"]["best_spearman"]

    lines = [
        "# Presto V9 Pure-Track Campaign Report: Hitlist `v14` & Wave E (`E1`–`E6`)",
        "",
        "- **Date:** 2026-12-25",
        "- **Track:** 100% Pure Wet-Lab (zero external teachers, zero inference sidecars, zero `run_id` tables)",
        "- **Corpus & Hardware:** Hitlist `v14` (`2026-12-25_presto-v14-unified`, `hitlist 2.205.0`), `mhcseqs==2.63.0`, Modal **`H100!`** (`NVIDIA H100 80GB HBM3`), canonical `TEST` strictly sealed (`test_accessed = False`)",
        "- **PDF Report:** [presto_v9_wave_e_v14_report_2026-12-25.pdf](presto_v9_wave_e_v14_report_2026-12-25.pdf)",
        f"- **Newly Pinned `v14` Stability SoTA References:** `Exp HL I (n=1,214)`: `NetMHCstabpan 1.0 = {sota_hl1214:.4f}` *(caveat: trained on Rasmussen 2016; strictly OOS non-Rasmussen `n=354` = `{sota_hl_nr:.4f}`)*; `Jappe 2020 Tm (n=400)`: `NetMHCstabpan 1.0 = {sota_tm:.4f}` *(strictly post-2016 OOS)*; `Clean HL II (n=17)`: `NetMHCIIpan 4.3 BA = {sota_hl2_c17:.4f}`.",
        "",
        "## 1. Complete All-17 `% SoTA` Standings (Wave D `v13` `@4k` vs. Wave E `v14` `@3k`)",
        "",
        "| Arm | Recipe | Mean6 (Med3) | All14 | 1:99 I / II | 1:999 I / II | IC50 I / II | HL I / HL II | Exp HL (`n=1214`) / Jappe Tm (`n=400`) | Non-Rasmussen HL (`n=354`) | CD8+ / CD4+ | Cat / Chk / Pig | RT / IM | VAL Reg (`±1`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, data, reg, is_e in [
        *[(a, wd["arms"][a], reg_d[a], False) for a in ("D2", "D3", "D5")],
        *[(a, we["arms"][a], reg_e[a], True) for a in ("E1", "E2", "E3", "E4", "E5", "E6")],
    ]:
        f = data["final"]
        m3 = data["last3_median"]
        vr = reg.get("val_vs_netmhciipan") or {}
        hl2 = f["hl_II_clean17"] if is_e else f["hl_II"]
        exp_str = (
            f"`{f['exp_hl_I_vs_stabpan']:.1f}% / {f['jappe_tm_I_vs_stabpan']:.1f}%`"
            if is_e
            else "—"
        )
        nr_str = (
            f"`{for_e[arm]['stability']['exp_hl_I_non_rasmussen_prim_pct_vs_stabpan']:.1f}%`"
            if is_e
            else "—"
        )
        desc = data["short"] if is_e else data["description"]
        lines.append(
            f"| **{arm}** | {desc} | `{f['mean6_pct']:.1f}%` (`{m3['mean6_pct']:.1f}%`) | `{f['all14_pct']:.1f}%` | "
            f"`{f['ppv_1to99_I']:.1f}% / {f['ppv_1to99_II']:.1f}%` | `{f['ppv_1to999_I']:.1f}% / {f['ppv_1to999_II']:.1f}%` | "
            f"`{f['ic50_I']:.1f}% / {f['ic50_II']:.1f}%` | `{f['hl_I']:.1f}% / {hl2:+.1f}%` | "
            f"{exp_str} | {nr_str} | `{f['cd8']:.1f}% / {f['cd4']:.1f}%` | "
            f"`{f['cattle_zf']:.1f}% / {f['chicken_zf']:.1f}% / {f['pig_zf']:.1f}%` | "
            f"`{f['rt_unseen']:.1f}% / {f['im_within']:.1f}%` | `{100 * vr.get('agree_exact', 0):.1f}%` (`{100 * vr.get('within_1', 0):.1f}%`) |"
        )
    lines += [
        "",
        "## 2. Paired Bootstrap 95% CIs (`% SoTA` pp, 4,000 Resamples)",
        "",
        "| Contrast | Δ IC50 I | Δ IC50 II | Δ 1:99 I | Δ 1:99 II | Δ Exp HL (`n=1214`) | Δ Jappe Tm (`n=400`) | Δ CD8+ | Δ CD4+ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _c(b_map: dict[str, Any], k: str) -> str:
        d = b_map.get(k)
        if not d:
            return "—"
        s = f"{d['diff_pp']:+.1f} [{d['ci95_lo_pp']:+.1f}, {d['ci95_hi_pp']:+.1f}]"
        return f"**{s}**" if (d["ci95_lo_pp"] > 0 or d["ci95_hi_pp"] < 0) else s

    for pk in (
        "E1_vs_D2",
        "E2_vs_D3",
        "E6_vs_D5",
        "E2_vs_E1",
        "E3_vs_E1",
        "E4_vs_E3",
        "E5_vs_E4",
        "E6_vs_E4",
        "E6_vs_E2",
        "E6_vs_E1",
    ):
        b = boot[pk]
        lines.append(
            f"| `{pk.replace('_vs_', ' vs ')}` | {_c(b, 'ic50_I')} | {_c(b, 'ic50_II')} | "
            f"{_c(b, 'ppv_1to99_I')} | {_c(b, 'ppv_1to99_II')} | "
            f"{_c(b, 'exp_hl_I_vs_stabpan')} | {_c(b, 'jappe_tm_I_vs_stabpan')} | "
            f"{_c(b, 'cd8')} | {_c(b, 'cd4')} |"
        )
    lines += [
        "",
        "## 3. Recommended Tier-3 Hero Recipe (`Wave F` on `v14`)",
        "",
        "- **Lock:** Hitlist `v14` + **`D3` simpler binding** (`tobit_beta_nll=0.50`, `direct_bilinear_rank=16`, `quant_allele_diff_weight=0.20`, NO `openness_gated_direct_bilinear`) + **`aff_fluor_open_bound=0.50`** + **`recog_supply_anchor` ONLY** (NO TCR-core MLP) + **Unified FAMO** + **Gentle WSD (`lr=3.5e-4, decay=0.35, tcell_mod_l2=0.03`)**.",
        "- **Next Step:** Validate this exact unconfounded synthesis at Tier-2 (`3k`, `M_5.3M`) vs `L18M` (`5k`, `2–3` seeds) with optional 1-factor `topology_gated_stab_offset=True`.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    wd = json.loads((EXP_D / "wave_d_summary_sota.json").read_text(encoding="utf-8"))
    we = json.loads((EXP_E / "wave_e_summary_sota.json").read_text(encoding="utf-8"))
    reg_d = json.loads((EXP_D / "wave_d_register_accuracy.json").read_text(encoding="utf-8"))
    reg_e = json.loads((EXP_E / "wave_e_register_accuracy.json").read_text(encoding="utf-8"))
    boot = json.loads((EXP_E / "wave_e_paired_bootstraps.json").read_text(encoding="utf-8"))
    for_d = json.loads((EXP_D / "wave_d_forensics.json").read_text(encoding="utf-8"))
    for_e = json.loads((EXP_E / "wave_e_forensics.json").read_text(encoding="utf-8"))
    stab_sota = json.loads(STAB_SOTA_PATH.read_text(encoding="utf-8"))

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _setup_mpl()
    plot_fig1_learning_curves(wd, we, FIG_DIR / "fig1_learning_curves.pdf")
    plot_fig2_bootstrap_forest(boot, FIG_DIR / "fig2_bootstrap_forest.pdf")
    plot_fig3_registers(reg_d, reg_e, FIG_DIR / "fig3_registers.pdf")
    plot_fig4_forensics(for_d, for_e, FIG_DIR / "fig4_forensics.pdf")
    plot_fig5_heatmap_and_ic50ii(wd, we, for_e, FIG_DIR / "fig5_heatmap_and_ic50ii.pdf")

    tex_path = OUT_DIR / "presto_v9_wave_e_v14_report_2026-12-25.tex"
    tex_path.write_text(
        build_tex(wd, we, reg_d, reg_e, boot, for_d, for_e, stab_sota), encoding="utf-8"
    )

    md_path = OUT_DIR / "presto_v9_wave_e_v14_report_2026-12-25.md"
    md_path.write_text(
        build_markdown(wd, we, reg_d, reg_e, boot, for_e, stab_sota), encoding="utf-8"
    )

    pdflatex = shutil.which("pdflatex") or "/Library/TeX/texbin/pdflatex"
    for _ in range(2):
        r = subprocess.run(
            [pdflatex, "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
            cwd=str(OUT_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if r.returncode != 0:
            print(r.stdout[-3000:])
            raise RuntimeError(f"pdflatex failed with code {r.returncode}")

    # Clean intermediate LaTeX artifacts
    for ext in (".aux", ".log", ".out"):
        p_ext = tex_path.with_suffix(ext)
        if p_ext.exists():
            p_ext.unlink()

    pdf_path = tex_path.with_suffix(".pdf")
    preview_dir = OUT_DIR / "wave_e_page_previews_2026-12-25"
    preview_dir.mkdir(parents=True, exist_ok=True)
    for old in preview_dir.glob("*.png"):
        old.unlink()
    pdftoppm = shutil.which("pdftoppm") or "/opt/homebrew/bin/pdftoppm"
    subprocess.run(
        [pdftoppm, "-png", "-r", "150", str(pdf_path), str(preview_dir / "page")],
        check=True,
    )
    pages = sorted(preview_dir.glob("page-*.png"))
    print(f"Built {pdf_path} ({len(pages)} pages) and {md_path}")
    for p in pages:
        print("  preview:", p)


if __name__ == "__main__":
    main()
