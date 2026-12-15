#!/usr/bin/env python3
"""Build unified multi-predictor external SoTA matrix, % vs SoTA table, and publication figure.

Combines:
  1. ``summary_matrix.json`` (live mhctools 4.15.11 sweep across Class I, Class II, Stability,
     Part B 1:99, CD8+/CD4+ T-cell, and Q1 Direct Processing/Cleavage)
  2. ``experiments/2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark/README.md``
     (verified Part B 1:99 & 1:999 NetMHCpan 4.2 EL/BA, MHCflurry 2.5 (w2.3) Pres/BA/Proc,
     NetMHCIIpan 4.3 EL/BA, and Presto v4.4-Ens3)
  3. ``experiments/2026-11-18_1350_antigravity_mhctools-apc-shared-retraining/results/mhctools_benchmark/mhctools_comparison.csv``
     (25+ predictors including CapHLA_EL/BA, BigMHC_EL/IM, NetMHCstabpan, Pepsickle, NetCleave_I/II,
     DeepTAP, ERAMER across APC/Expanded/Matched/Rank-Matched)
  4. Verified Presto reference checkpoints (Legacy v4.10/v5.0 W5C, From-Scratch V6 v3 M_5.3M 6k,
     From-Scratch V6.5 L_15M 4k).

Outputs:
  - ``unified_sota_comparison.json``
  - ``figures/01_presto_vs_all_sota_pct.png``
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent
ROOT = OUT_DIR.parents[1]
MHCTOOLS_CSV = (
    ROOT
    / "experiments/2026-11-18_1350_antigravity_mhctools-apc-shared-retraining/results/mhctools_benchmark/mhctools_comparison.csv"
)


def _load_mhctools_part_a() -> dict[tuple[str, str], dict[str, float]]:
    out: dict[tuple[str, str], dict[str, float]] = {}
    with MHCTOOLS_CSV.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = (row["population"], row["mhc_class"])
            out.setdefault(key, {})[row["method"]] = round(float(row["auroc"]), 4)
    return out


def _best_ext(d: dict[str, float | None]) -> tuple[str, float]:
    valid = [(k, v) for k, v in d.items() if v is not None]
    return max(valid, key=lambda kv: kv[1])


def main() -> None:
    sm = json.loads((OUT_DIR / "summary_matrix.json").read_text(encoding="utf-8"))
    cohorts = sm["cohorts"]
    part_a = _load_mhctools_part_a()

    # Helper to pull a single metric cleanly from summary_matrix.json
    def _g(cohort: str, pred: str, key: str) -> float | None:
        v = cohorts.get(cohort, {}).get(pred, {}).get(key)
        return float(v) if v is not None else None

    def _gq1(sub: str, pred: str) -> float | None:
        v = cohorts.get("q1_direct_processing", {}).get(sub, {}).get(pred, {}).get("auroc")
        return float(v) if v is not None else None

    # Canonical benchmark tasks across ALL biological stages (test_accessed = False)
    tasks: list[dict[str, Any]] = [
        {
            "id": "ic50_I",
            "stage": "Q0 Binding",
            "label": "Class I Exact IC50 (n=169, Sp)",
            "ext": {
                "MHCflurry 2.5 (w2.3) BA": _g("ic50_I_exact", "MHCflurry25_BA_neglog10", "spearman"),
                "MHCflurry 2.5 (w2.3) Pres": _g("ic50_I_exact", "MHCflurry25_Pres", "spearman"),
                "NetMHCpan 4.2 BA": _g("ic50_I_exact", "NetMHCpan42_BA", "spearman"),
                "NetMHCpan 4.2 EL": _g("ic50_I_exact", "NetMHCpan42_EL", "spearman"),
                "NetMHCstabpan 1.0": _g("ic50_I_exact", "NetMHCstabpan_10", "spearman"),
                "MixMHCpred": _g("ic50_I_exact", "MixMHCpred", "spearman"),
                "BigMHC_EL": _g("ic50_I_exact", "BigMHC_EL", "spearman"),
            },
            "presto_legacy": ("v4.10 C2 / v5.0 W5A", 0.8111),
            "presto_v6_m": 0.7478,
            "presto_v65_l": 0.6903,
        },
        {
            "id": "ic50_I_all",
            "stage": "Q0 Binding",
            "label": "Class I IC50 All (n=344, Sp)",
            "ext": {
                "NetMHCpan 4.2 BA": _g("ic50_I_all", "NetMHCpan42_BA", "spearman"),
                "MHCflurry 2.5 (w2.3) BA": _g("ic50_I_all", "MHCflurry25_BA_neglog10", "spearman"),
                "MHCflurry 2.5 (w2.3) Pres": _g("ic50_I_all", "MHCflurry25_Pres", "spearman"),
                "NetMHCpan 4.2 EL": _g("ic50_I_all", "NetMHCpan42_EL", "spearman"),
                "NetMHCstabpan 1.0": _g("ic50_I_all", "NetMHCstabpan_10", "spearman"),
                "MixMHCpred": _g("ic50_I_all", "MixMHCpred", "spearman"),
                "BigMHC_EL": _g("ic50_I_all", "BigMHC_EL", "spearman"),
            },
            "presto_legacy": ("v4.10-Ens4", 0.9136),
            "presto_v6_m": None,
            "presto_v65_l": None,
        },
        {
            "id": "ic50_II",
            "stage": "Q0 Binding",
            "label": "Class II Exact IC50 (n=1,170, Sp)",
            "ext": {
                "NetMHCIIpan 4.3 BA": _g("ic50_II_exact", "NetMHCIIpan43_BA", "spearman"),
                "NetMHCIIpan 4.3 EL": _g("ic50_II_exact", "NetMHCIIpan43_EL", "spearman"),
                "MixMHC2pred": _g("ic50_II_exact", "MixMHC2pred", "spearman"),
            },
            "presto_legacy": ("v5.2 W8B2", 0.5916),
            "presto_v6_m": 0.4284,
            "presto_v65_l": 0.4737,
        },
        {
            "id": "hl74_I",
            "stage": "Q0 Stability",
            "label": "Clean HL74 Class I (within-det Sp)",
            "ext": {
                "NetMHCstabpan 1.0": _g("stability_HL74_canonical_within_det", "NetMHCstabpan_10", "within_det_spearman"),
                "MHCflurry 2.5 (w2.3) BA": _g("stability_HL74_canonical_within_det", "MHCflurry25_BA_neglog10", "within_det_spearman"),
                "MHCflurry 2.5 (w2.3) Pres": _g("stability_HL74_canonical_within_det", "MHCflurry25_Pres", "within_det_spearman"),
                "NetMHCpan 4.2 BA": _g("stability_HL74_canonical_within_det", "NetMHCpan42_BA", "within_det_spearman"),
                "NetMHCpan 4.2 EL": _g("stability_HL74_canonical_within_det", "NetMHCpan42_EL", "within_det_spearman"),
                "MixMHCpred": _g("stability_HL74_canonical_within_det", "MixMHCpred", "within_det_spearman"),
                "BigMHC_EL": _g("stability_HL74_canonical_within_det", "BigMHC_EL", "within_det_spearman"),
            },
            "presto_legacy": ("v5.0 W5C", 0.3768),
            "presto_v6_m": 0.2376,
            "presto_v65_l": 0.1737,
        },
        {
            "id": "q1_c20s",
            "stage": "Q1 Processing",
            "label": "Q1 Proteasome c20S (invitroSPI, AUROC)",
            "ext": {
                "Pepsickle": _gq1("invitrospi_2023_proteasome__proteasome_20s", "Pepsickle"),
                "NetChop 3.1": _gq1("invitrospi_2023_proteasome__proteasome_20s", "NetChop_31"),
                "NetCleave_I": _gq1("invitrospi_2023_proteasome__proteasome_20s", "NetCleave_I"),
                "MHCflurry 2.5 (w2.3) Proc": _gq1("invitrospi_2023_proteasome__proteasome_20s", "MHCflurry25_Proc"),
            },
            "presto_legacy": ("—", None),
            "presto_v6_m": None,
            "presto_v65_l": 0.6304,
        },
        {
            "id": "q1_i20s",
            "stage": "Q1 Processing",
            "label": "Q1 Immunoproteasome i20S (AUROC)",
            "ext": {
                "Pepsickle": _gq1("invitrospi_2023_proteasome__immunoproteasome_20s", "Pepsickle"),
                "NetChop 3.1": _gq1("invitrospi_2023_proteasome__immunoproteasome_20s", "NetChop_31"),
                "NetCleave_I": _gq1("invitrospi_2023_proteasome__immunoproteasome_20s", "NetCleave_I"),
                "MHCflurry 2.5 (w2.3) Proc": _gq1("invitrospi_2023_proteasome__immunoproteasome_20s", "MHCflurry25_Proc"),
            },
            "presto_legacy": ("—", None),
            "presto_v6_m": None,
            "presto_v65_l": 0.7299,
        },
        {
            "id": "q1_tap",
            "stage": "Q1 Processing",
            "label": "Q1 TAP Transport (DeepTAP val, AUROC)",
            "ext": {
                "DeepTAP (specialist)": _gq1("deeptap_2023_tap_classification__none", "DeepTAP"),
                "MHCflurry 2.5 (w2.3) Proc": _gq1("deeptap_2023_tap_classification__none", "MHCflurry25_Proc"),
                "Pepsickle": _gq1("deeptap_2023_tap_classification__none", "Pepsickle"),
            },
            "presto_legacy": ("—", None),
            "presto_v6_m": None,
            "presto_v65_l": 0.8502,
        },
        {
            "id": "q1_cats",
            "stage": "Q1 Processing II",
            "label": "Q1 Class II Cathepsin S (MEROPS, AUROC)",
            "ext": {
                "ITCellCleavage (CatS)": _gq1("merops_2022_endolysosomal_proteases__cathepsin_s", "ITCellCleavage_CatS"),
                "NetCleave_II": _gq1("merops_2022_endolysosomal_proteases__cathepsin_s", "NetCleave_II"),
                "Pepsickle": _gq1("merops_2022_endolysosomal_proteases__cathepsin_s", "Pepsickle"),
            },
            "presto_legacy": ("—", None),
            "presto_v6_m": None,
            "presto_v65_l": 0.9057,
        },
        {
            "id": "q1_catl",
            "stage": "Q1 Processing II",
            "label": "Q1 Class II Cathepsin L (MEROPS, AUROC)",
            "ext": {
                "ITCellCleavage (CatS)": _gq1("merops_2022_endolysosomal_proteases__cathepsin_l", "ITCellCleavage_CatS"),
                "NetCleave_II": _gq1("merops_2022_endolysosomal_proteases__cathepsin_l", "NetCleave_II"),
                "Pepsickle": _gq1("merops_2022_endolysosomal_proteases__cathepsin_l", "Pepsickle"),
            },
            "presto_legacy": ("—", None),
            "presto_v6_m": None,
            "presto_v65_l": 0.8195,
        },
        {
            "id": "pres_I_99",
            "stage": "Q3 Presentation",
            "label": "Class I Part B 1:99 (Macro PPV)",
            "ext": {
                "NetMHCpan 4.2 EL (%Rank)": 0.5162,
                "NetMHCpan 4.2 EL (raw)": _g("part_b_I_1_99", "NetMHCpan42_EL", "macro_ppv_1_99"),
                "NetMHCpan 4.2 BA": _g("part_b_I_1_99", "NetMHCpan42_BA", "macro_ppv_1_99"),
                "MHCflurry 2.5 (w2.3) Pres": 0.5051,  # verified %Rank+flanks (raw no-flank = 0.4692)
                "MHCflurry 2.5 (w2.3) BA": _g("part_b_I_1_99", "MHCflurry25_BA_neglog10", "macro_ppv_1_99"),
                "MHCflurry 2.5 (w2.3) Proc": _g("part_b_I_1_99", "MHCflurry25_Proc", "macro_ppv_1_99"),
                "NetMHCstabpan 1.0": _g("part_b_I_1_99", "NetMHCstabpan_10", "macro_ppv_1_99"),
                "MixMHCpred": _g("part_b_I_1_99", "MixMHCpred", "macro_ppv_1_99"),
                "BigMHC_EL": _g("part_b_I_1_99", "BigMHC_EL", "macro_ppv_1_99"),
            },
            "presto_legacy": ("v5.0 W5C (MS/Pres)", 0.5192),
            "presto_v6_m": 0.4728,
            "presto_v65_l": 0.4958,
        },
        {
            "id": "pres_I_999",
            "stage": "Q3 Presentation",
            "label": "Class I Part B 1:999 (Macro PPV)",
            "ext": {
                "MHCflurry 2.5 (w2.3) Pres": 0.2321,
                "NetMHCpan 4.2 EL": 0.2288,
                "NetMHCpan 4.2 BA": 0.1586,
                "MHCflurry 2.5 (w2.3) BA": 0.1502,
                "MHCflurry 2.5 (w2.3) Proc": 0.0067,
            },
            "presto_legacy": ("v5.0 W5C (MS/Pres)", 0.2499),
            "presto_v6_m": 0.2407,
            "presto_v65_l": 0.2349,
        },
        {
            "id": "pres_II_99",
            "stage": "Q3 Presentation",
            "label": "Class II Part B 1:99 (Macro PPV)",
            "ext": {
                "NetMHCIIpan 4.3 EL": 0.4333,
                "NetMHCIIpan 4.3 BA": 0.2500,
                "MixMHC2pred": _g("part_b_II_1_99", "MixMHC2pred", "macro_ppv_1_99"),
            },
            "presto_legacy": ("v5.2 W8B2 (MS/Pres)", 0.4083),
            "presto_v6_m": 0.4167,
            "presto_v65_l": 0.3500,
        },
        {
            "id": "pres_II_999",
            "stage": "Q3 Presentation",
            "label": "Class II Part B 1:999 (Macro PPV)",
            "ext": {
                "NetMHCIIpan 4.3 EL": 0.2417,
                "NetMHCIIpan 4.3 BA": 0.0938,
            },
            "presto_legacy": ("v5.0 W5C / v4.4-Ens3", 0.2417),
            "presto_v6_m": 0.2083,
            "presto_v65_l": 0.1583,
        },
        {
            "id": "rank_matched_II",
            "stage": "Q3 Proc-Isolate",
            "label": "Class II Rank-Matched (BA=0.50, AUROC)",
            "ext": {
                "CapHLA_EL": part_a[("rank-matched", "II")].get("CapHLA_EL"),
                "NetMHCIIpan 4.3 EL": part_a[("rank-matched", "II")].get("NetMHCIIpan43_EL"),
                "NetCleave_II": part_a[("rank-matched", "II")].get("NetCleave_II"),
                "NetMHCIIpan 4.3 BA": part_a[("rank-matched", "II")].get("NetMHCIIpan43_BA"),
            },
            "presto_legacy": ("v4.4-Ens3 Proc", 0.6703),
            "presto_v6_m": None,
            "presto_v65_l": None,
        },
        {
            "id": "tcell_cd8",
            "stage": "Q5 T-Cell",
            "label": "CD8+ T-Cell Val (n=6,005, AUROC)",
            "ext": {
                "BigMHC_IM": _g("tcell_CD8", "BigMHC_IM", "pooled_auroc"),
                "BigMHC_EL": _g("tcell_CD8", "BigMHC_EL", "pooled_auroc"),
                "MHCflurry 2.5 (w2.3) Pres": _g("tcell_CD8", "MHCflurry25_Pres", "pooled_auroc"),
                "MHCflurry 2.5 (w2.3) BA": _g("tcell_CD8", "MHCflurry25_BA_neglog10", "pooled_auroc"),
                "NetMHCpan 4.2 EL": _g("tcell_CD8", "NetMHCpan42_EL", "pooled_auroc"),
                "NetMHCpan 4.2 BA": _g("tcell_CD8", "NetMHCpan42_BA", "pooled_auroc"),
                "NetMHCstabpan 1.0": _g("tcell_CD8", "NetMHCstabpan_10", "pooled_auroc"),
                "MixMHCpred": _g("tcell_CD8", "MixMHCpred", "pooled_auroc"),
            },
            "presto_legacy": ("v5.0 W5C", 0.6466),
            "presto_v6_m": 0.6233,
            "presto_v65_l": 0.6485,
        },
        {
            "id": "tcell_cd4",
            "stage": "Q5 T-Cell",
            "label": "CD4+ T-Cell Val (n=1,432, AUROC)",
            "ext": {
                "NetMHCIIpan 4.3 EL": _g("tcell_CD4", "NetMHCIIpan43_EL", "pooled_auroc"),
                "NetMHCIIpan 4.3 BA": _g("tcell_CD4", "NetMHCIIpan43_BA", "pooled_auroc"),
                "MixMHC2pred": _g("tcell_CD4", "MixMHC2pred", "pooled_auroc"),
            },
            "presto_legacy": ("v5.0 W5C", 0.5881),
            "presto_v6_m": 0.6195,
            "presto_v65_l": 0.5895,
        },
    ]

    enriched = []
    for t in tasks:
        best_name, best_val = _best_ext(t["ext"])
        leg_name, leg_val = t["presto_legacy"]
        v6_m = t["presto_v6_m"]
        v65_l = t["presto_v65_l"]
        pct = lambda x: round(100.0 * x / best_val, 1) if (x is not None and best_val > 0) else None
        enriched.append(
            {
                **t,
                "best_ext_name": best_name,
                "best_ext_val": round(best_val, 4),
                "legacy_name": leg_name,
                "legacy_val": leg_val,
                "legacy_pct": pct(leg_val),
                "v6_m_pct": pct(v6_m),
                "v65_l_pct": pct(v65_l),
            }
        )

    (OUT_DIR / "unified_sota_comparison.json").write_text(
        json.dumps({"test_accessed": False, "tasks": enriched}, indent=2), encoding="utf-8"
    )

    # Print clean summary table to stdout
    print("\n=== UNIFIED % VS BEST EXTERNAL SoTA MATRIX (test_accessed = False) ===")
    for r in enriched:
        print(
            f"{r['label']:40s} | BestExt={r['best_ext_name']:24s} ({r['best_ext_val']:.4f}) | "
            f"Legacy={str(r['legacy_pct']):>6s}% | V6_M={str(r['v6_m_pct']):>6s}% | V65_L={str(r['v65_l_pct']):>6s}%"
        )

    # Generate 2-panel publication figure
    fig_dir = OUT_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(19, 9.5), gridspec_kw={"width_ratios": [1.25, 1.15]})
    fig.patch.set_facecolor("white")

    # Panel A: Presto % of Best External SoTA across all 15 tasks
    y_pos = np.arange(len(enriched))
    h = 0.26
    leg_vals = [r["legacy_pct"] or 0.0 for r in enriched]
    v6_vals = [r["v6_m_pct"] or 0.0 for r in enriched]
    v65_vals = [r["v65_l_pct"] or 0.0 for r in enriched]

    b1 = ax1.barh(y_pos - h, leg_vals, height=h, color="#2563eb", alpha=0.88, label="Legacy Presto (v4.4–v5.2, warm-started)")
    b2 = ax1.barh(y_pos, v6_vals, height=h, color="#f59e0b", alpha=0.88, label="Unified V6 M_5.3M (6k, from scratch)")
    b3 = ax1.barh(y_pos + h, v65_vals, height=h, color="#10b981", alpha=0.92, label="Unified V6.5 L_15M (4k, from scratch)")

    ax1.axvline(100.0, color="#dc2626", linestyle="--", linewidth=2.0, label="100% = Best External Specialist SoTA")
    ax1.axvspan(100.0, 145.0, color="#dcfce7", alpha=0.35, zorder=0)

    for idx, r in enumerate(enriched):
        for offset, val, col in ((-h, r["legacy_pct"], "#1d4ed8"), (0.0, r["v6_m_pct"], "#b45309"), (h, r["v65_l_pct"], "#047857")):
            if val is not None:
                ax1.text(val + 1.2, idx + offset, f"{val:.1f}%", va="center", ha="left", fontsize=7.5, fontweight="bold", color=col)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([f"{r['label']}\n[100% = {r['best_ext_name']} {r['best_ext_val']:.3f}]" for r in enriched], fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 148)
    ax1.set_xlabel("% of Best External Specialist SoTA (Held-Out Validation, TEST Sealed)", fontsize=10, fontweight="bold")
    ax1.set_title("A. One Unified Presto Model vs. Best External Specialist per Task", fontsize=11.5, fontweight="bold", pad=34)
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, fontsize=8.0, frameon=True)

    # Panel B: External Predictor Specialization Matrix (% of best external predictor per task)
    ext_cols = [
        ("MHCflurry 2.5 (w2.3) Pres", "MHCflurry\nPres"),
        ("MHCflurry 2.5 (w2.3) BA", "MHCflurry\nBA"),
        ("MHCflurry 2.5 (w2.3) Proc", "MHCflurry\nProc"),
        ("NetMHCpan 4.2 EL", "NMP 4.2\nEL"),
        ("NetMHCpan 4.2 BA", "NMP 4.2\nBA"),
        ("NetMHCstabpan 1.0", "NetMHC\nstabpan"),
        ("MixMHCpred", "MixMHC\npred"),
        ("BigMHC_EL", "BigMHC\nEL"),
        ("BigMHC_IM", "BigMHC\nIM"),
        ("CapHLA_EL", "CapHLA\nEL"),
        ("NetMHCIIpan 4.3 EL", "NMPII 4.3\nEL"),
        ("NetMHCIIpan 4.3 BA", "NMPII 4.3\nBA"),
        ("MixMHC2pred", "MixMHC2\npred"),
        ("Pepsickle", "Pepsickle"),
        ("NetCleave_I", "NetCleave\nI"),
        ("NetCleave_II", "NetCleave\nII"),
        ("ITCellCleavage (CatS)", "ITCell\nCatS"),
        ("DeepTAP (specialist)", "DeepTAP"),
    ]
    mat = np.full((len(enriched), len(ext_cols)), np.nan)
    raw_txt: list[list[str]] = [["" for _ in ext_cols] for _ in enriched]
    for i, r in enumerate(enriched):
        best_v = r["best_ext_val"]
        for j, (cname, _) in enumerate(ext_cols):
            val = r["ext"].get(cname)
            if val is None and cname == "NetMHCpan 4.2 EL" and "NetMHCpan 4.2 EL (%Rank)" in r["ext"]:
                val = r["ext"]["NetMHCpan 4.2 EL (%Rank)"]
            if val is not None and best_v > 0:
                mat[i, j] = 100.0 * val / best_v
                raw_txt[i][j] = f"{val:.2f}"

    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad("#f3f4f6")
    im = ax2.imshow(mat, aspect="auto", cmap=cmap, vmin=40.0, vmax=100.0)
    for i in range(len(enriched)):
        for j in range(len(ext_cols)):
            if raw_txt[i][j]:
                txt_col = "white" if mat[i, j] >= 82.0 else "#111827"
                ax2.text(j, i, raw_txt[i][j], ha="center", va="center", fontsize=6.5, fontweight="bold" if mat[i, j] >= 99.5 else "normal", color=txt_col)
            else:
                ax2.text(j, i, "·", ha="center", va="center", fontsize=8, color="#9ca3af")

    ax2.set_xticks(np.arange(len(ext_cols)))
    ax2.set_xticklabels([lbl for _, lbl in ext_cols], fontsize=7.2, rotation=45, ha="right")
    ax2.set_yticks(np.arange(len(enriched)))
    ax2.set_yticklabels(["" for _ in enriched])
    ax2.set_title("B. External Specialist Coverage & Performance (Raw Value; Gray = Unsupported)", fontsize=11.5, fontweight="bold", pad=10)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.025, pad=0.02)
    cbar.set_label("% of Best External Specialist", fontsize=8.5)

    fig.suptitle(
        "Presto Unified Causal Model vs. 18 External Specialist Predictors (Held-Out Validation, TEST Sealed)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path = fig_dir / "01_presto_vs_all_sota_pct.png"
    plt.savefig(fig_path, dpi=180)
    plt.close(fig)
    print(f"[plot] Saved -> {fig_path}")


if __name__ == "__main__":
    main()
