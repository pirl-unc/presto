#!/usr/bin/env python3
"""Render publication comparison figure for the 4-way Presto V8 InteractionNode benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_EXP_DIR = (
    Path(__file__).resolve().parents[1]
    / "experiments/2026-12-14_1740_antigravity_presto-v8-interaction-node-benchmark"
)


def main() -> None:
    data = json.loads((_EXP_DIR / "summary.json").read_text(encoding="utf-8"))
    results = data["results"]
    modes = list(results.keys())
    colors = {
        "concat_ffn": "#3b82f6",
        "add_proj": "#10b981",
        "hadamard_proj": "#f59e0b",
        "gated_add_hadamard": "#8b5cf6",
    }

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)

    # Panel 1: Training loss curves (5-step moving average)
    ax = axes[0]
    for m in modes:
        curve = np.asarray(results[m]["loss_curve"], dtype=float)
        if len(curve) >= 5:
            smooth = np.convolve(curve, np.ones(5) / 5.0, mode="valid")
            xs = np.arange(5, len(curve) + 1)
        else:
            smooth = curve
            xs = np.arange(1, len(curve) + 1)
        ax.plot(xs, smooth, label=m, color=colors[m], linewidth=2.2)
    ax.set_title("11-Family FAMO Training Loss (5-step MA)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Total Loss")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5)

    # Panel 2: Per-stage steady-state gradient norms across the causal DAG
    ax = axes[1]
    stages = [
        ("grad_encoder", "Enc"),
        ("grad_binding", "Bind"),
        ("grad_processing", "Proc"),
        ("grad_presentation", "Pres"),
        ("grad_ms_obs", "MS"),
        ("grad_recognition", "Rec"),
        ("grad_readout", "Read"),
    ]
    x = np.arange(len(stages))
    width = 0.19
    for idx, m in enumerate(modes):
        vals = [results[m]["stage_grad_means"][k] for k, _ in stages]
        ax.bar(x + (idx - 1.5) * width, vals, width=width, label=m, color=colors[m], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in stages])
    ax.set_title("Steady-State Stage Gradient Norms")
    ax.set_ylabel("Mean L2 Grad Norm")
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: Held-out multi-modality validation metrics
    ax = axes[2]
    val_keys = [
        ("ic50_cls1_spearman", "IC50 I"),
        ("ic50_cls2_spearman", "IC50 II"),
        ("hl_clean_spearman", "HL74"),
        ("yeast_lod_auroc", "LoD"),
        ("q1_proc_auroc", "Q1"),
        ("q3_abund_spearman", "Q3"),
        ("q4_ms1_auroc", "MS1"),
        ("q5_nk_mean_spearman", "NK"),
        ("tcell_val_auroc", "Tcell"),
        ("apc_ko_spearman", "KO"),
        ("composite_mean", "Mean"),
    ]
    xv = np.arange(len(val_keys))
    for idx, m in enumerate(modes):
        vals = [results[m]["val_metrics"].get(k) or 0.0 for k, _ in val_keys]
        ax.bar(xv + (idx - 1.5) * width, vals, width=width, label=m, color=colors[m], alpha=0.9)
    ax.axhline(0.0, color="#666", linewidth=0.8)
    ax.set_xticks(xv)
    ax.set_xticklabels([lbl for _, lbl in val_keys], rotation=35, ha="right", fontsize=8.5)
    ax.set_title("Held-Out Validation Across 10 Modalities")
    ax.set_ylabel("Spearman / AUROC")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Presto V8 Controlled 4-Way InteractionNode Benchmark "
        "(11-Family Wave 10, test_accessed=False)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    out_p = _EXP_DIR / "figures/01_interaction_node_comparison.png"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p)
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
