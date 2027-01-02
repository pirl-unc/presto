#!/usr/bin/env python3
"""Analyze and visualize the controlled 5-version PrestoV6 causal latent spectrum sweep."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
MODAL_RUNS = REPO_ROOT / "modal_runs"

VARIANTS = [
    ("v1_minimal_latent", "v1 Minimal\nLatent"),
    ("v2_imgt_latent", "v2 IMGT\nLatent"),
    ("v3_pocket_latent", "v3 Pocket\nLatent"),
    ("v4_dual_proc_latent", "v4 Dual-Proc\nLatent"),
    ("v5_biophys_fixed", "v5 Biophys\nFixed"),
]

# Canonical Best External SoTA denominators from experiments/experiment_log.md
SOTA = {
    "ppv_1to99_I": ("NMP 4.2", 0.5162),
    "ppv_1to999_I": ("MHCf 2.3", 0.2321),
    "ppv_1to99_II": ("NMPII 4.3", 0.4333),
    "ppv_1to999_II": ("NMPII 4.3", 0.2417),
    "ic50_i": ("MHCf 2.3", 0.7794),
    "ic50_ii": ("NMPII 4.3*", 0.7705),
    "hl_clean74_rho": ("NMPstab 1.0", 0.3423),
    "cd8_auc": ("MHCf 2.3", 0.6508),
}


def _load_trajectory(variant: str) -> list[dict[str, Any]]:
    run_parent = MODAL_RUNS / f"2026-12-13_presto-v6_5ver_{variant}"
    if not run_parent.is_dir():
        return []
    # Prefer complete run dir val_trajectory.jsonl
    cands = sorted(run_parent.glob(f"V6_5ver_{variant}__*/val_trajectory.jsonl"))
    if not cands:
        cands = sorted(run_parent.glob("*val_trajectory.jsonl"))
    if not cands:
        return []
    # Pick file with highest final step
    best_rows: list[dict[str, Any]] = []
    best_step = -1
    for p in cands:
        rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        if rows and int(rows[-1].get("step", 0)) > best_step:
            best_step = int(rows[-1].get("step", 0))
            best_rows = rows
    return best_rows


def _pct(val: float | None, denom: float) -> float | None:
    if val is None:
        return None
    return round(100.0 * float(val) / float(denom), 1)


def _extract_row(variant: str, rec: dict[str, Any]) -> dict[str, Any]:
    rg = rec.get("release_gates") or {}
    ma = rec.get("mechanistic_audit") or {}
    ko = ma.get("ko_counterfactual_probes") or {}
    ihl = rec.get("isolated_half_life") or {}
    q1 = rec.get("q1_direct_cleavage_val") or {}
    xsp = rec.get("cross_species_val") or {}

    def _f(k: str) -> float | None:
        v = rec.get(k)
        return None if v is None else round(float(v), 4)

    def _hl(k: str) -> float | None:
        v = ihl.get(k)
        return None if not isinstance(v, dict) or v.get("spearman") is None else round(float(v["spearman"]), 4)

    out: dict[str, Any] = {
        "variant": variant,
        "step": int(rec.get("step", 0)),
        "params": int(rec.get("params", 0)),
        "observed_gpu": rec.get("observed_gpu"),
        "ppv_1to99_I_phys": _f("ppv_1to99_I_physics"),
        "ppv_1to99_I_pres": _f("ppv_1to99_I_pres"),
        "ppv_1to99_I_ms": _f("ppv_1to99_I_ms"),
        "ppv_1to99_I_pres_sota_pct": _pct(rec.get("ppv_1to99_I_pres"), SOTA["ppv_1to99_I"][1]),
        "ppv_1to99_I_ms_sota_pct": _pct(rec.get("ppv_1to99_I_ms"), SOTA["ppv_1to99_I"][1]),
        "ppv_1to999_I_phys": _f("ppv_1to999_I_physics"),
        "ppv_1to999_I_pres": _f("ppv_1to999_I_pres"),
        "ppv_1to999_I_ms": _f("ppv_1to999_I_ms"),
        "ppv_1to999_I_pres_sota_pct": _pct(rec.get("ppv_1to999_I_pres"), SOTA["ppv_1to999_I"][1]),
        "ppv_1to999_I_ms_sota_pct": _pct(rec.get("ppv_1to999_I_ms"), SOTA["ppv_1to999_I"][1]),
        "ppv_1to99_II_phys": _f("ppv_1to99_II_physics"),
        "ppv_1to99_II_pres": _f("ppv_1to99_II_pres"),
        "ppv_1to99_II_ms": _f("ppv_1to99_II_ms"),
        "ppv_1to99_II_pres_sota_pct": _pct(rec.get("ppv_1to99_II_pres"), SOTA["ppv_1to99_II"][1]),
        "ppv_1to99_II_ms_sota_pct": _pct(rec.get("ppv_1to99_II_ms"), SOTA["ppv_1to99_II"][1]),
        "ppv_1to999_II_phys": _f("ppv_1to999_II_physics"),
        "ppv_1to999_II_pres": _f("ppv_1to999_II_pres"),
        "ppv_1to999_II_ms": _f("ppv_1to999_II_ms"),
        "ppv_1to999_II_pres_sota_pct": _pct(rec.get("ppv_1to999_II_pres"), SOTA["ppv_1to999_II"][1]),
        "ppv_1to999_II_ms_sota_pct": _pct(rec.get("ppv_1to999_II_ms"), SOTA["ppv_1to999_II"][1]),
        "ic50_i": _f("ic50_i"),
        "ic50_i_sota_pct": _pct(rec.get("ic50_i"), SOTA["ic50_i"][1]),
        "ic50_ii": _f("ic50_ii"),
        "ic50_ii_sota_pct": _pct(rec.get("ic50_ii"), SOTA["ic50_ii"][1]),
        "hl_clean74_rho": _f("hl_clean74_rho"),
        "hl_clean74_sota_pct": _pct(rec.get("hl_clean74_rho"), SOTA["hl_clean74_rho"][1]),
        "hl_I_fluor": _hl("I__fluorescence__clean"),
        "hl_I_radio": _hl("I__radioactivity__clean"),
        "hl_II_fluor": _hl("II__fluorescence__clean"),
        "cd8_auc": _f("cd8_auc"),
        "cd8_auc_sota_pct": _pct(rec.get("cd8_auc"), SOTA["cd8_auc"][1]),
        "cd8_multimer_auc": _f("cd8_multimer_auc"),
        "cd8_soluble_auc": _f("cd8_soluble_auc"),
        "cd8_act_auc": _f("cd8_act_auc"),
        "cd8_cyto_auc": _f("cd8_cyto_auc"),
        "cd4_auc": _f("cd4_auc"),
        "cd4_multimer_auc": _f("cd4_multimer_auc"),
        "cd4_soluble_auc": _f("cd4_soluble_auc"),
        "q1_deeptap_auroc": round(float((q1.get("deeptap_2023_tap_classification__none") or {}).get("auroc", 0.0)), 4),
        "q1_i20s_auroc": round(float((q1.get("invitrospi_2023_proteasome__immunoproteasome_20s") or {}).get("auroc", 0.0)), 4),
        "q1_20s_auroc": round(float((q1.get("invitrospi_2023_proteasome__proteasome_20s") or {}).get("auroc", 0.0)), 4),
        "xsp_chicken_II_auroc": round(float((xsp.get("chicken_clsII_BLB_02_01") or {}).get("auroc_pres", 0.0)), 4),
        "xsp_cattle_I_auroc": round(float((xsp.get("cattle_clsI_BoLA_6_013_01") or {}).get("auroc_pres", 0.0)), 4),
        "xsp_pig_I_auroc": round(float((xsp.get("pig_clsI_SLA_1_04_01_bag15") or {}).get("auroc_pres", 0.0)), 4),
        "ko_I_B2M": round(float(ko.get("dPres_I_B2M_KO", 0.0)), 4),
        "ko_I_TAP1_canon": round(float(ko.get("dPres_I_TAP1_KO_canon", 0.0)), 4),
        "ko_I_TAP1_teipp": round(float(ko.get("dPres_I_TAP1_KO_teipp", 0.0)), 4),
        "ko_I_IFNG": round(float(ko.get("dPres_I_IFNG", 0.0)), 4),
        "ko_II_CIITA": round(float(ko.get("dPres_II_CIITA_KO", 0.0)), 4),
        "ko_II_IFNG": round(float(ko.get("dPres_II_IFNG", 0.0)), 4),
        "gate1": (rg.get("gate1_training_consistency") or {}).get("status"),
        "gate2": (rg.get("gate2_joint_predictive") or {}).get("status"),
        "gate4": (rg.get("gate4_mechanistic_interpretability") or {}).get("status"),
    }
    return out


def main() -> None:
    trajs: dict[str, list[dict[str, Any]]] = {}
    latest_rows: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    for variant, _ in VARIANTS:
        tr = _load_trajectory(variant)
        if not tr:
            continue
        trajs[variant] = tr
        for rec in tr:
            all_rows.append(_extract_row(variant, rec))
        latest_rows.append(_extract_row(variant, tr[-1]))

    summary = {
        "sota_denominators": {k: {"model": m, "value": v} for k, (m, v) in SOTA.items()},
        "latest_by_variant": latest_rows,
        "all_eval_points": all_rows,
    }
    (EXP_DIR / "summary_table.json").write_text(json.dumps(summary, indent=2) + "\n")

    if latest_rows:
        cols = list(latest_rows[0].keys())
        with (EXP_DIR / "summary_table.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(latest_rows)

    print(f"Wrote {len(latest_rows)} variants ({len(all_rows)} eval points) to {EXP_DIR}")
    for r in latest_rows:
        print(
            f"  {r['variant']:20s} @{r['step']:4d} | "
            f"1:99 I={r['ppv_1to99_I_pres']} ({r['ppv_1to99_I_pres_sota_pct']}%) "
            f"1:999 I={r['ppv_1to999_I_pres']} ({r['ppv_1to999_I_pres_sota_pct']}%) | "
            f"1:99 II={r['ppv_1to99_II_pres']} ({r['ppv_1to99_II_pres_sota_pct']}%) | "
            f"IC50 I/II={r['ic50_i']}({r['ic50_i_sota_pct']}%)/{r['ic50_ii']}({r['ic50_ii_sota_pct']}%) | "
            f"HL74={r['hl_clean74_rho']}({r['hl_clean74_sota_pct']}%) | "
            f"CD8={r['cd8_auc']}({r['cd8_auc_sota_pct']}%) | "
            f"ChknII={r['xsp_chicken_II_auroc']} | Gates={r['gate1']}/{r['gate2']}/{r['gate4']}"
        )

    # Render comparison figure if matplotlib is available
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib unavailable; skipped plotting")
        return

    fig_dir = EXP_DIR / "figures"
    fig_dir.mkdir(exist_ok=True)
    if not latest_rows:
        return

    # Figure 1: % of Best External SoTA across the 5-version architecture spectrum
    metrics = [
        ("ppv_1to99_I_pres_sota_pct", "Cls I 1:99\n(Pres)"),
        ("ppv_1to999_I_pres_sota_pct", "Cls I 1:999\n(Pres)"),
        ("ppv_1to99_II_pres_sota_pct", "Cls II 1:99\n(Pres)"),
        ("ic50_i_sota_pct", "IC50 I\n(Sp)"),
        ("ic50_ii_sota_pct", "IC50 II\n(Sp)"),
        ("hl_clean74_sota_pct", "HL74\n(Clean)"),
        ("cd8_auc_sota_pct", "CD8+\n(All)"),
    ]
    colors = ["#4e79a7", "#59a14f", "#f28e2b", "#e15759", "#76b7b2"]
    fig, ax = plt.subplots(figsize=(13, 5.2), dpi=160)
    x = np.arange(len(metrics))
    width = 0.8 / max(1, len(latest_rows))
    for i, r in enumerate(latest_rows):
        vals = [float(r.get(k) or 0.0) for k, _ in metrics]
        lbl = f"{r['variant']} (@{r['step']})"
        bars = ax.bar(x + (i - (len(latest_rows) - 1) / 2.0) * width, vals, width, label=lbl, color=colors[i % len(colors)])
        for b, v in zip(bars, vals):
            if v > 0:
                ax.text(b.get_x() + b.get_width() / 2.0, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax.axhline(100.0, color="#222222", linestyle="--", linewidth=1.2, label="100% Best External SoTA")
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in metrics], fontsize=9.5)
    ax.set_ylabel("% of Best External SoTA (Held-Out Val)")
    ax.set_ylim(0, 122)
    ax.set_title("PrestoV6 5-Version Causal Latent Spectrum — % of Best External SoTA (Controlled uniform_450k, M_5.3M)")
    ax.legend(loc="upper right", fontsize=8.5, ncol=2)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "01_spectrum_sota_pct.png")
    plt.close(fig)

    # Figure 2: Generalization (Unseen Chicken II / Cattle / Pig + Q1 Direct Cleavage) & KO Counterfactuals
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)
    g_metrics = [
        ("xsp_chicken_II_auroc", "Chicken II\n(0 overlap!)"),
        ("xsp_cattle_I_auroc", "Cattle I\n(BoLA)"),
        ("xsp_pig_I_auroc", "Pig I\n(SLA)"),
        ("q1_deeptap_auroc", "DeepTAP\n(Q1)"),
        ("q1_i20s_auroc", "i20S\n(Q1)"),
        ("q1_20s_auroc", "20S\n(Q1)"),
    ]
    gx = np.arange(len(g_metrics))
    for i, r in enumerate(latest_rows):
        vals = [float(r.get(k) or 0.0) for k, _ in g_metrics]
        axes[0].bar(gx + (i - (len(latest_rows) - 1) / 2.0) * width, vals, width, label=f"{r['variant']} (@{r['step']})", color=colors[i % len(colors)])
    axes[0].set_xticks(gx)
    axes[0].set_xticklabels([m[1] for m in g_metrics], fontsize=8.5)
    axes[0].set_ylabel("Held-Out AUROC")
    axes[0].set_ylim(0.5, 1.0)
    axes[0].set_title("Gate 3: Cross-Species & Direct Q1 Processing Generalization")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=7.5)

    ko_metrics = [
        ("ko_I_B2M", "I: B2M_KO\n(exp < 0)"),
        ("ko_I_TAP1_canon", "I: TAP1_KO\ncanon (< 0)"),
        ("ko_I_TAP1_teipp", "I: TAP1_KO\nTEIPP (>=0)"),
        ("ko_I_IFNG", "I: IFNG\n(exp > 0)"),
        ("ko_II_CIITA", "II: CIITA_KO\n(exp < 0)"),
        ("ko_II_IFNG", "II: IFNG\n(exp > 0)"),
    ]
    kx = np.arange(len(ko_metrics))
    for i, r in enumerate(latest_rows):
        vals = [float(r.get(k) or 0.0) for k, _ in ko_metrics]
        axes[1].bar(kx + (i - (len(latest_rows) - 1) / 2.0) * width, vals, width, label=f"{r['variant']} (@{r['step']})", color=colors[i % len(colors)])
    axes[1].axhline(0.0, color="#222222", linewidth=1.0)
    axes[1].set_xticks(kx)
    axes[1].set_xticklabels([m[1] for m in ko_metrics], fontsize=8.5)
    axes[1].set_ylabel("Δ Surface Presentation Logit")
    axes[1].set_title("Gate 4: Zero-Shot APC Knockout & Cytokine Counterfactuals")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "02_generalization_and_ko_probes.png")
    plt.close(fig)
    print(f"Saved figures to {fig_dir}")


if __name__ == "__main__":
    main()
