"""Publication-Grade Multi-Assay & Scaling Plots for PrestoV6.

Reads ``val_trajectory.jsonl`` (plus ``summary.json`` and optional ``telemetry.jsonl``)
from one or more local run directories — or fetches them directly from the Modal Volume
``presto-checkpoints`` — and writes a complete 4-figure suite into ``--out-dir``:

  1. ``01_scaling_heatmaps_sota.png``
       2×4 grid of ``Model Size (x) × Training Steps (y)`` heatmaps in ``% Best External SoTA``
       (Class I & II 1:99 / 1:999 MS_Obs, Exact IC50 I/II, Clean HL74, CD8+ T-cell).
  2. ``02_scaling_curves_by_assay.png``
       2×4 log-parameter scaling curves across step horizons with explicit reference lines for
       NetMHCpan 4.2 (EL & BA), MHCflurry 2.3/2.5 (Pres & Aff), NetMHCIIpan 4.3 (EL & BA),
       NetMHCstabpan 1.0, and legacy Presto v5.2.
  3. ``03_convergence_and_pres_vs_ms.png``
       Step-by-step convergence curves per model size + MS-free ``Pres`` vs. ``MS_Obs``
       disentanglement bars (quantifying exact MS assay bias lift).
  4. ``04_isolated_assays_and_groove_geometry.png``
       Disaggregated binding assays (Radio vs. Fluor IC50 I/II, Clean HL74 Sp/Pr), pure T-cell
       assay families (pMHC multimer vs. soluble/activation/cytotoxicity for CD8+ & CD4+),
       learned continuous GrooveGeometry openness per allele, and training speed/VRAM scaling.

Usage:
    python scripts/plot_v6_scaling.py \
        --runs-dir modal_runs/2026-12-12_presto-v6-scaling \
        --out-dir figures/presto_v6_scaling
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
    "ppv_1to99_I_ms": ("Class I MS 1:99\n(% NMP4.2 EL)", 0.5162),
    "ppv_1to999_I_ms": ("Class I MS 1:999\n(% MHCf2.3 Pres)", 0.2321),
    "ppv_1to99_II_ms": ("Class II MS 1:99\n(% NMPII4.3 EL)", 0.4331),
    "ppv_1to999_II_ms": ("Class II MS 1:999\n(% NMPII4.3 EL)", 0.1497),
    "ic50_i": ("Exact IC50 I\n(% MHCf2.3 Aff)", 0.7794),
    "ic50_ii": ("Exact IC50 II\n(% NMPII4.3 BA)", 0.7702),
    "hl_clean74_rho": ("Clean HL74\n(% NetMHCstabpan)", 0.3424),
    "cd8_auc": ("CD8+ T-cell\n(% External SoTA)", 0.6540),
}

# Additional external + legacy Presto reference lines (raw -> % of EXTERNAL_SOTA)
EXTRA_REFERENCES: dict[str, list[tuple[str, float, str]]] = {
    "ppv_1to99_I_ms": [
        ("NetMHCpan 4.2 EL", 0.5162, "#2e7d32"),
        ("MHCflurry 2.3 Pres", 0.5050, "#1565c0"),
        ("NetMHCpan 4.2 BA", 0.3690, "#757575"),
        ("Presto v5.2 (W8A2)", 0.5323, "#c62828"),
    ],
    "ppv_1to999_I_ms": [
        ("MHCflurry 2.3 Pres", 0.2321, "#1565c0"),
        ("NetMHCpan 4.2 EL", 0.2288, "#2e7d32"),
        ("Presto v5.2 (W5C)", 0.2341, "#c62828"),
    ],
    "ppv_1to99_II_ms": [
        ("NetMHCIIpan 4.3 EL", 0.4331, "#2e7d32"),
        ("NetMHCIIpan 4.3 BA", 0.2890, "#757575"),
        ("Presto v5.1 (W3C)", 0.4167, "#c62828"),
    ],
    "ppv_1to999_II_ms": [
        ("NetMHCIIpan 4.3 EL", 0.1497, "#2e7d32"),
        ("Presto v5.1 (W5B)", 0.1548, "#c62828"),
    ],
    "ic50_i": [
        ("MHCflurry 2.3 Aff", 0.7794, "#1565c0"),
        ("NetMHCpan 4.2 BA", 0.7580, "#2e7d32"),
        ("Presto v5.1 (W6C)", 0.7879, "#c62828"),
    ],
    "ic50_ii": [
        ("NetMHCIIpan 4.3 BA", 0.7702, "#2e7d32"),
        ("Presto v5.1 (W6A)", 0.5916, "#c62828"),
    ],
    "hl_clean74_rho": [
        ("NetMHCstabpan 1.0", 0.3424, "#2e7d32"),
        ("Presto v5.1 (W5C)", 0.3770, "#c62828"),
    ],
    "cd8_auc": [
        ("External SoTA", 0.6540, "#2e7d32"),
        ("Presto v5.1 (W5B)", 0.6546, "#c62828"),
    ],
}

HEADLINE_8: tuple[str, ...] = (
    "ppv_1to99_I_ms",
    "ppv_1to999_I_ms",
    "ppv_1to99_II_ms",
    "ppv_1to999_II_ms",
    "ic50_i",
    "ic50_ii",
    "hl_clean74_rho",
    "cd8_auc",
)


def _metric_value(rec: dict[str, Any], key: str) -> float | None:
    val = rec.get(key)
    if val is None and key == "hl_clean74_rho":
        val = rec.get("hl_rho")
    if val is None:
        return None
    try:
        fv = float(val)
        return fv if np.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def fetch_from_modal_volume(volume_name: str, prefix: str, dst_dir: Path) -> Path:
    """Download ``val_trajectory.jsonl``, ``summary.json``, and ``telemetry.jsonl`` from Modal."""
    import modal

    vol = modal.Volume.from_name(volume_name)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for entry in vol.listdir(prefix, recursive=True):
        path = str(entry.path)
        if not path.endswith(("val_trajectory.jsonl", "summary.json", "telemetry.jsonl")):
            continue
        rel = path[len(prefix) :].lstrip("/") if path.startswith(prefix) else path
        out_p = dst_dir / rel
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("wb") as fh:
            for chunk in vol.read_file(path):
                fh.write(chunk)
    return dst_dir


def load_scaling_records(
    runs_dirs: list[Path],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]]]:
    """Collect ``val_trajectory.jsonl`` records and per-run median ``telemetry.jsonl`` stats."""
    records: list[dict[str, Any]] = []
    telem_stats: dict[str, dict[str, float]] = {}
    seen: set[tuple[str, int]] = set()
    for root in runs_dirs:
        for traj_p in sorted(root.rglob("val_trajectory.jsonl")):
            run_dir = traj_p.parent
            summary_p = run_dir / "summary.json"
            telem_p = run_dir / "telemetry.jsonl"
            meta: dict[str, Any] = {}
            if summary_p.is_file():
                try:
                    meta = json.loads(summary_p.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}

            run_name_default = str(meta.get("run_name") or run_dir.name)
            if telem_p.is_file():
                s_vals, v_vals = [], []
                for line in telem_p.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        tr = json.loads(line)
                    except Exception:
                        continue
                    if tr.get("s_per_step") is not None:
                        s_vals.append(float(tr["s_per_step"]))
                    if tr.get("vram_gb") is not None:
                        v_vals.append(float(tr["vram_gb"]))
                if s_vals or v_vals:
                    telem_stats[run_name_default] = {
                        "median_s_per_step": float(np.median(s_vals)) if s_vals else 0.0,
                        "peak_vram_gb": float(np.max(v_vals)) if v_vals else 0.0,
                    }

            for line in traj_p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                run_name = str(rec.get("run_name") or run_name_default)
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
    return records, telem_stats


def _size_groups(records: list[dict[str, Any]]) -> tuple[list[int], dict[int, str], list[int]]:
    sizes = sorted({int(r["params"]) for r in records})
    steps = sorted({int(r["step"]) for r in records})
    labels: dict[int, str] = {}
    for s in sizes:
        matching = [r["size_preset"] for r in records if int(r["params"]) == s]
        lbl = matching[0] if matching else f"{s / 1e6:.1f}M"
        labels[s] = f"{lbl}\n({s / 1e6:.1f}M)"
    return sizes, labels, steps


def _latest_per_size(records: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    latest: dict[int, dict[str, Any]] = {}
    for r in records:
        p = int(r["params"])
        if p not in latest or int(r["step"]) > int(latest[p]["step"]):
            latest[p] = r
    return latest


def render_heatmaps_figure(records: list[dict[str, Any]], out_path: Path) -> None:
    """Figure 1: 2×4 grid of ``Model Size (x) × Training Steps (y)`` in ``% Best External SoTA``."""
    sizes, size_labels, steps = _size_groups(records)
    fig, axes = plt.subplots(2, 4, figsize=(18.5, 8.8), constrained_layout=True)

    for idx, m_key in enumerate(HEADLINE_8):
        ax = axes[idx // 4, idx % 4]
        title, denom = EXTERNAL_SOTA[m_key]
        grid = np.full((len(steps), len(sizes)), np.nan, dtype=np.float64)
        for r in records:
            fv = _metric_value(r, m_key)
            if fv is None:
                continue
            si = sizes.index(int(r["params"]))
            ti = steps.index(int(r["step"]))
            pct = 100.0 * fv / denom
            if np.isnan(grid[ti, si]) or pct > grid[ti, si]:
                grid[ti, si] = pct

        im = ax.imshow(grid, aspect="auto", origin="lower", cmap="viridis", vmin=65.0, vmax=110.0)
        ax.set_xticks(range(len(sizes)))
        ax.set_xticklabels([size_labels[s] for s in sizes], fontsize=8)
        ax.set_yticks(range(len(steps)))
        ax.set_yticklabels([str(st) for st in steps], fontsize=8)
        ax.set_title(title, fontsize=10, fontweight="bold")
        if idx >= 4:
            ax.set_xlabel("Model Size (Params)")
        if idx % 4 == 0:
            ax.set_ylabel("Training Steps")
        for ti in range(len(steps)):
            for si in range(len(sizes)):
                v = grid[ti, si]
                if not np.isnan(v):
                    ax.text(
                        si,
                        ti,
                        f"{v:.1f}%",
                        ha="center",
                        va="center",
                        color="black" if v >= 94.0 else "white",
                        fontsize=8,
                        fontweight="bold",
                    )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        "PrestoV6 Scaling Grid: Model Size × Training Steps (% of Best External SoTA)",
        fontsize=13,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def render_scaling_curves_figure(records: list[dict[str, Any]], out_path: Path) -> None:
    """Figure 2: 2×4 log-param scaling curves overlaid with external SoTA & v5.2 reference lines."""
    sizes, _, steps = _size_groups(records)
    fig, axes = plt.subplots(2, 4, figsize=(18.5, 8.8), constrained_layout=True)
    cmap = plt.get_cmap("plasma")

    for idx, m_key in enumerate(HEADLINE_8):
        ax = axes[idx // 4, idx % 4]
        title, denom = EXTERNAL_SOTA[m_key]

        for ti, st in enumerate(steps):
            xs, ys = [], []
            for sz in sizes:
                vals = [
                    _metric_value(r, m_key)
                    for r in records
                    if int(r["params"]) == sz and int(r["step"]) == st
                ]
                vals_clean = [v for v in vals if v is not None]
                if vals_clean:
                    xs.append(sz / 1e6)
                    ys.append(100.0 * max(vals_clean) / denom)
            if xs:
                color = cmap(0.12 + 0.76 * ti / max(1, len(steps) - 1))
                ax.plot(xs, ys, marker="o", linewidth=2.1, color=color, label=f"step {st}")

        for ref_name, ref_raw, ref_col in EXTRA_REFERENCES.get(m_key, []):
            ref_pct = 100.0 * ref_raw / denom
            ls = "--" if "Presto" not in ref_name else ":"
            ax.axhline(ref_pct, color=ref_col, linestyle=ls, linewidth=1.3, label=ref_name)

        ax.set_xscale("log")
        ax.set_title(title, fontsize=10, fontweight="bold")
        if idx >= 4:
            ax.set_xlabel("Parameters (Millions, log scale)")
        if idx % 4 == 0:
            ax.set_ylabel("% of Best External SoTA")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=6.8, loc="lower right", framealpha=0.88)

    fig.suptitle(
        "PrestoV6 Log-Parameter Scaling Curves vs. External Predictors & Legacy v5.2",
        fontsize=13,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def render_convergence_and_pres_vs_ms_figure(records: list[dict[str, Any]], out_path: Path) -> None:
    """Figure 3: Step convergence trajectories + MS-free ``Pres`` vs. ``MS_Obs`` separation."""
    sizes, size_labels, _ = _size_groups(records)
    latest = _latest_per_size(records)
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.0), constrained_layout=True)
    cmap = plt.get_cmap("tab10")

    # Top row: convergence vs. training step per model size
    conv_specs = [
        ("ppv_1to99_I_ms", "Class I MS 1:99 (% NMP4.2 EL)", 0.5162),
        ("ppv_1to99_II_ms", "Class II MS 1:99 (% NMPII4.3 EL)", 0.4331),
        ("ic50_i", "Exact IC50 I (% MHCf2.3 Aff)", 0.7794),
    ]
    for col, (m_key, title, denom) in enumerate(conv_specs):
        ax = axes[0, col]
        for si, sz in enumerate(sizes):
            pts = sorted(
                (int(r["step"]), _metric_value(r, m_key)) for r in records if int(r["params"]) == sz
            )
            pts_c = [(st, 100.0 * v / denom) for st, v in pts if v is not None]
            if pts_c:
                lbl = size_labels[sz].replace("\n", " ")
                ax.plot(
                    [x[0] for x in pts_c],
                    [x[1] for x in pts_c],
                    marker="o",
                    linewidth=2.0,
                    color=cmap(si % 10),
                    label=lbl,
                )
        ax.axhline(100.0, color="#2e7d32", linestyle="--", linewidth=1.2, label="100% SoTA")
        ax.set_title(f"Convergence: {title}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Training Step")
        if col == 0:
            ax.set_ylabel("% Best External SoTA")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.5, loc="lower right")

    # Bottom row: MS-free Pres vs MS_Obs (Pres + ms_response) across model sizes
    ms_pairs = [
        ("ppv_1to99_I_pres", "ppv_1to99_I_ms", "Class I 1:99 (Pres vs. MS_Obs)", 0.5162),
        ("ppv_1to999_I_pres", "ppv_1to999_I_ms", "Class I 1:999 (Pres vs. MS_Obs)", 0.2321),
        ("ppv_1to99_II_pres", "ppv_1to99_II_ms", "Class II 1:99 (Pres vs. MS_Obs)", 0.4331),
    ]
    x_pos = np.arange(len(sizes))
    w = 0.36
    for col, (k_pres, k_ms, title, denom) in enumerate(ms_pairs):
        ax = axes[1, col]
        p_vals = [100.0 * (_metric_value(latest[s], k_pres) or 0.0) / denom for s in sizes]
        m_vals = [100.0 * (_metric_value(latest[s], k_ms) or 0.0) / denom for s in sizes]
        b1 = ax.bar(x_pos - w / 2, p_vals, width=w, label="Pres (MS-free)", color="#42a5f5")
        b2 = ax.bar(
            x_pos + w / 2, m_vals, width=w, label="MS_Obs (Pres + MS Bias)", color="#1e88e5"
        )
        ax.axhline(100.0, color="#2e7d32", linestyle="--", linewidth=1.2, label="100% Ext EL/Pres")
        ax.set_xticks(x_pos)
        ax.set_xticklabels([size_labels[s] for s in sizes], fontsize=8)
        ax.set_title(title, fontsize=10, fontweight="bold")
        if col == 0:
            ax.set_ylabel("% Best External SoTA")
        ax.grid(True, axis="y", alpha=0.25)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                if h > 0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        h + 1.0,
                        f"{h:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=7.2,
                    )
        ax.legend(fontsize=7.5, loc="lower right")

    fig.suptitle(
        "PrestoV6 Training Convergence & Biological Presentation (Pres) vs. MS_Obs Lift",
        fontsize=13,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def render_isolated_assays_and_geometry_figure(
    records: list[dict[str, Any]],
    telem_stats: dict[str, dict[str, float]],
    out_path: Path,
) -> None:
    """Figure 4: Isolated binding assays, pure T-cell families, GrooveGeometry, and speed/VRAM."""
    sizes, size_labels, _ = _size_groups(records)
    latest = _latest_per_size(records)
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.5), constrained_layout=True)
    cmap = plt.get_cmap("tab10")

    # Panel A: Isolated Binding & Stability Assays
    ax_b = axes[0, 0]
    bind_keys = [
        ("ic50_i", "IC50 I\n(All)"),
        ("ic50_i_radio", "IC50 I\n(Radio)"),
        ("ic50_i_fluor", "IC50 I\n(Fluor)"),
        ("ic50_ii", "IC50 II\n(All)"),
        ("ic50_ii_radio", "IC50 II\n(Radio)"),
        ("hl_clean74_rho", "Clean HL74\n(Sp)"),
        ("hl_clean74_pr", "Clean HL74\n(Pr)"),
    ]
    xb = np.arange(len(bind_keys))
    wb = 0.78 / max(1, len(sizes))
    for si, sz in enumerate(sizes):
        vals = [_metric_value(latest[sz], k) or 0.0 for k, _ in bind_keys]
        lbl = size_labels[sz].replace("\n", " ")
        ax_b.bar(xb + (si - (len(sizes) - 1) / 2) * wb, vals, width=wb, label=lbl, color=cmap(si))
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl in bind_keys], fontsize=8)
    ax_b.set_ylabel("Spearman / Pearson Correlation")
    ax_b.set_ylim(0.0, 1.0)
    ax_b.set_title("Isolated Binding & Kinetic Stability Assays", fontsize=10.5, fontweight="bold")
    ax_b.grid(True, axis="y", alpha=0.25)
    ax_b.legend(fontsize=7.5)

    # Panel B: Pure T-cell Assay Families (Multimer vs. Functional)
    ax_t = axes[0, 1]
    tc_keys = [
        ("cd8_multimer_auc", "CD8\nMultimer"),
        ("cd8_soluble_auc", "CD8\nSoluble"),
        ("cd8_act_auc", "CD8\nAct/Prolif"),
        ("cd8_cyto_auc", "CD8\nCyto"),
        ("cd4_multimer_auc", "CD4\nMultimer"),
        ("cd4_soluble_auc", "CD4\nSoluble"),
        ("cd4_act_auc", "CD4\nAct/Prolif"),
    ]
    xt = np.arange(len(tc_keys))
    wt = 0.78 / max(1, len(sizes))
    for si, sz in enumerate(sizes):
        vals = [_metric_value(latest[sz], k) or 0.0 for k, _ in tc_keys]
        lbl = size_labels[sz].replace("\n", " ")
        ax_t.bar(xt + (si - (len(sizes) - 1) / 2) * wt, vals, width=wt, label=lbl, color=cmap(si))
    ax_t.axhline(0.5, color="#9e9e9e", linestyle=":", linewidth=1.1, label="Chance (0.50)")
    ax_t.set_xticks(xt)
    ax_t.set_xticklabels([lbl for _, lbl in tc_keys], fontsize=8)
    ax_t.set_ylabel("Held-Out AUROC")
    ax_t.set_ylim(0.35, 0.90)
    ax_t.set_title(
        "Isolated T-Cell Assay Families (pMHC Multimer vs. Functional)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_t.grid(True, axis="y", alpha=0.25)
    ax_t.legend(fontsize=7.5)

    # Panel C: Learned Continuous GrooveGeometry Openness (Largest Trained Model)
    ax_g = axes[1, 0]
    best_rec = latest[sizes[-1]]
    gg = best_rec.get("groove_geometry") or {}
    alleles = list(gg.keys())
    if alleles:
        xg = np.arange(len(alleles))
        open_n = [float(gg[a].get("open_n", 0.0)) for a in alleles]
        open_c = [float(gg[a].get("open_c", 0.0)) for a in alleles]
        ax_g.bar(xg - 0.18, open_n, width=0.35, label="open_n (N-term)", color="#26a69a")
        ax_g.bar(xg + 0.18, open_c, width=0.35, label="open_c (C-term)", color="#ab47bc")
        ax_g.set_xticks(xg)
        ax_g.set_xticklabels(alleles, fontsize=8, rotation=15, ha="right")
        ax_g.set_ylim(0.0, 1.05)
        ax_g.set_ylabel("Learned Groove Openness (0=Closed, 1=Open)")
        ax_g.legend(fontsize=8)
    else:
        ax_g.text(0.5, 0.5, "No groove_geometry audit logged", ha="center", va="center")
    ax_g.set_title(
        f"Learned Sequence-Only Groove Openness ({size_labels[sizes[-1]].replace(chr(10), ' ')})",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_g.grid(True, axis="y", alpha=0.25)

    # Panel D: Training Throughput & Peak VRAM vs. Model Size
    ax_e = axes[1, 1]
    xs_m, sps, vram = [], [], []
    for sz in sizes:
        rn = str(latest[sz].get("run_name", ""))
        ts = telem_stats.get(rn)
        if ts:
            xs_m.append(sz / 1e6)
            sps.append(ts["median_s_per_step"])
            vram.append(ts["peak_vram_gb"])
    if xs_m:
        ln1 = ax_e.plot(
            xs_m, sps, marker="o", linewidth=2.0, color="#ef6c00", label="Median s/step"
        )
        ax_e.set_xlabel("Parameters (Millions, log scale)")
        ax_e.set_xscale("log")
        ax_e.set_ylabel("Seconds / Step", color="#ef6c00")
        ax_e2 = ax_e.twinx()
        ln2 = ax_e2.plot(
            xs_m, vram, marker="s", linewidth=2.0, color="#0277bd", label="Peak VRAM (GB)"
        )
        ax_e2.set_ylabel("Peak VRAM (GB)", color="#0277bd")
        lns = ln1 + ln2
        ax_e.legend(lns, [str(ln.get_label()) for ln in lns], loc="upper left", fontsize=8)
    else:
        ax_e.text(
            0.5,
            0.5,
            "Telemetry stats populate automatically once telemetry.jsonl exists",
            ha="center",
            va="center",
            fontsize=9,
        )
    ax_e.set_title(
        "Compute & Memory Scaling (Speed & VRAM vs. Params)", fontsize=10.5, fontweight="bold"
    )
    ax_e.grid(True, alpha=0.25)

    fig.suptitle(
        "PrestoV6 Isolated Assay Breakdown, Learned Groove Physics & Compute Scaling",
        fontsize=13,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def render_all_figures(
    records: list[dict[str, Any]],
    telem_stats: dict[str, dict[str, float]],
    out_dir: Path,
) -> list[Path]:
    """Generate all 4 scaling & multi-assay figures into ``out_dir``."""
    if not records:
        raise ValueError("No scaling records found; verify val_trajectory.jsonl paths.")
    out_dir.mkdir(parents=True, exist_ok=True)
    p1 = out_dir / "01_scaling_heatmaps_sota.png"
    p2 = out_dir / "02_scaling_curves_by_assay.png"
    p3 = out_dir / "03_convergence_and_pres_vs_ms.png"
    p4 = out_dir / "04_isolated_assays_and_groove_geometry.png"
    render_heatmaps_figure(records, p1)
    render_scaling_curves_figure(records, p2)
    render_convergence_and_pres_vs_ms_figure(records, p3)
    render_isolated_assays_and_geometry_figure(records, telem_stats, p4)
    return [p1, p2, p3, p4]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render the 4-figure PrestoV6 multi-assay & scaling plot suite."
    )
    parser.add_argument(
        "--runs-dir",
        nargs="*",
        type=Path,
        default=[],
        help="One or more local directories containing val_trajectory.jsonl files.",
    )
    parser.add_argument(
        "--from-volume",
        type=str,
        default="",
        help="Optional Modal Volume prefix (e.g. '2026-12-12_presto-v6-unified-causal-dag').",
    )
    parser.add_argument(
        "--volume-name",
        type=str,
        default="presto-checkpoints",
        help="Modal Volume name when --from-volume is set.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("figures/presto_v6_scaling"),
        help="Output directory for the 4 PNG figures.",
    )
    args = parser.parse_args()
    dirs = list(args.runs_dir)
    if args.from_volume:
        stage_dir = args.out_dir / "_volume_cache"
        dirs.append(fetch_from_modal_volume(args.volume_name, args.from_volume, stage_dir))
    if not dirs:
        parser.error("Provide at least one --runs-dir or --from-volume.")
    records, telem = load_scaling_records(dirs)
    paths = render_all_figures(records, telem, args.out_dir)
    print(f"Rendered {len(paths)} figures from {len(records)} checkpoints into {args.out_dir}:")
    for p in paths:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
