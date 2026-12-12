"""Plot PrestoV6 Scaling Curves: Model Size (Params) × Training Steps vs. % Best External SoTA.

Reads ``val_trajectory.jsonl`` (and/or ``summary.json``) across one or more local run
directories — or directly from the Modal Volume ``presto-checkpoints`` prefix — and
renders:

  1. A 2D ``Model Size (x) × Training Steps (y)`` grid of ``% of best external SoTA``
     for Class I MS_Obs (1:99 & 1:999), Class II MS_Obs (1:99 & 1:999), Exact IC50 I,
     and Clean Half-Life.
  2. Multi-panel log-parameter scaling curves across training horizons.

Usage:
    python scripts/plot_v6_scaling.py \
        --runs-dir modal_runs/2026-12-12_presto-v6-scaling \
        --out figures/presto_v6_scaling.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

# Best-in-class external SoTA reference denominators (identical across Waves 2–8 & V6)
EXTERNAL_SOTA: dict[str, tuple[str, float]] = {
    "ppv_1to99_I_ms": ("Class I MS 1:99 (% NMP4.2 EL)", 0.5162),
    "ppv_1to999_I_ms": ("Class I MS 1:999 (% MHCf2.3 Pres)", 0.2321),
    "ppv_1to99_II_ms": ("Class II MS 1:99 (% NMPII4.3 EL)", 0.4331),
    "ppv_1to999_II_ms": ("Class II MS 1:999 (% NMPII4.3 EL)", 0.1497),
    "ic50_i": ("Exact IC50 I (% MHCf2.3 Aff)", 0.7794),
    "ic50_ii": ("Exact IC50 II (% NMPII4.3 BA)", 0.7702),
    "hl_rho": ("Half-Life (% NetMHCstabpan)", 0.3424),
    "cd8_auc": ("CD8+ T-cell (% PRIME/Ext)", 0.6540),
}


def load_scaling_records(runs_dirs: list[Path]) -> list[dict[str, Any]]:
    """Collect all ``val_trajectory.jsonl`` records under ``runs_dirs``."""
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for root in runs_dirs:
        for traj_p in sorted(root.rglob("val_trajectory.jsonl")):
            run_dir = traj_p.parent
            summary_p = run_dir / "summary.json"
            meta: dict[str, Any] = {}
            if summary_p.is_file():
                try:
                    meta = json.loads(summary_p.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
            for line in traj_p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                run_name = str(rec.get("run_name") or meta.get("run_name") or run_dir.name)
                step = int(rec.get("step", 0))
                params = int(rec.get("params") or meta.get("params") or 0)
                if params <= 0 or step <= 0:
                    continue
                key = (run_name, step)
                if key in seen:
                    continue
                seen.add(key)
                rec = dict(rec)
                rec["run_name"] = run_name
                rec["params"] = params
                rec["size_preset"] = str(
                    rec.get("size_preset") or meta.get("size_preset") or f"{params / 1e6:.1f}M"
                )
                records.append(rec)
    return records


def render_scaling_figure(
    records: list[dict[str, Any]],
    out_path: Path,
    metrics: tuple[str, ...] = ("ppv_1to99_I_ms", "ppv_1to99_II_ms", "ic50_i", "hl_rho"),
) -> None:
    """Render a 2-row scaling figure: top = (Size × Steps) heatmap, bottom = log-param curves."""
    if not records:
        raise ValueError("No scaling records found; verify val_trajectory.jsonl paths.")

    # Group by distinct parameter counts & steps
    sizes = sorted({int(r["params"]) for r in records})
    steps = sorted({int(r["step"]) for r in records})
    size_labels = {}
    for s in sizes:
        matching = [r["size_preset"] for r in records if int(r["params"]) == s]
        lbl = matching[0] if matching else f"{s / 1e6:.1f}M"
        size_labels[s] = f"{lbl}\n({s / 1e6:.1f}M)"

    n_m = len(metrics)
    fig, axes = plt.subplots(2, n_m, figsize=(4.6 * n_m, 8.2), constrained_layout=True)
    if n_m == 1:
        axes = np.asarray(axes).reshape(2, 1)

    for col, m_key in enumerate(metrics):
        title, denom = EXTERNAL_SOTA.get(m_key, (m_key, 1.0))

        # Top row: Model Size (x) × Steps (y) heatmap of % SoTA
        grid = np.full((len(steps), len(sizes)), np.nan, dtype=np.float64)
        for r in records:
            if m_key not in r or r[m_key] is None:
                continue
            si = sizes.index(int(r["params"]))
            ti = steps.index(int(r["step"]))
            pct = 100.0 * float(r[m_key]) / denom
            if np.isnan(grid[ti, si]) or pct > grid[ti, si]:
                grid[ti, si] = pct

        ax_h = axes[0, col]
        im = ax_h.imshow(grid, aspect="auto", origin="lower", cmap="viridis", vmin=70.0, vmax=110.0)
        ax_h.set_xticks(range(len(sizes)))
        ax_h.set_xticklabels([size_labels[s] for s in sizes], fontsize=8)
        ax_h.set_yticks(range(len(steps)))
        ax_h.set_yticklabels([str(st) for st in steps], fontsize=8)
        ax_h.set_xlabel("Model Size (Params)")
        if col == 0:
            ax_h.set_ylabel("Training Steps")
        ax_h.set_title(title, fontsize=10, fontweight="bold")
        for ti in range(len(steps)):
            for si in range(len(sizes)):
                val = grid[ti, si]
                if not np.isnan(val):
                    txt_color = "black" if val >= 95.0 else "white"
                    ax_h.text(
                        si,
                        ti,
                        f"{val:.1f}%",
                        ha="center",
                        va="center",
                        color=txt_color,
                        fontsize=8,
                        fontweight="bold",
                    )
        fig.colorbar(im, ax=ax_h, fraction=0.046, pad=0.04, label="% Best External SoTA")

        # Bottom row: % SoTA vs log10(Params) by step horizon
        ax_c = axes[1, col]
        cmap = plt.get_cmap("plasma")
        for ti, st in enumerate(steps):
            xs, ys = [], []
            for si, sz in enumerate(sizes):
                if not np.isnan(grid[ti, si]):
                    xs.append(sz / 1e6)
                    ys.append(grid[ti, si])
            if xs:
                color = cmap(0.15 + 0.75 * ti / max(1, len(steps) - 1))
                ax_c.plot(xs, ys, marker="o", linewidth=2.0, label=f"step {st}", color=color)
        ax_c.axhline(100.0, color="#2e7d32", linestyle="--", linewidth=1.2, label="100% SoTA")
        ax_c.set_xscale("log")
        ax_c.set_xlabel("Parameters (Millions, log scale)")
        if col == 0:
            ax_c.set_ylabel("% of Best External SoTA")
        ax_c.grid(True, alpha=0.25)
        ax_c.legend(fontsize=7.5, loc="lower right")

    fig.suptitle(
        "PrestoV6 Scaling Study: Model Capacity × Training Horizon (% Best External SoTA)",
        fontsize=12,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot PrestoV6 size × steps scaling grid.")
    parser.add_argument(
        "--runs-dir",
        nargs="+",
        type=Path,
        required=True,
        help="One or more directories containing val_trajectory.jsonl files.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("figures/presto_v6_scaling.png"),
        help="Output PNG path.",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["ppv_1to99_I_ms", "ppv_1to99_II_ms", "ic50_i", "hl_rho"],
        help="Metric keys to plot.",
    )
    args = parser.parse_args()
    records = load_scaling_records(args.runs_dir)
    render_scaling_figure(records, args.out, metrics=tuple(args.metrics))
    print(f"Wrote scaling figure ({len(records)} checkpoints) to {args.out}")


if __name__ == "__main__":
    main()
