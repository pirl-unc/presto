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

Replicate Aggregation Policy (#212):
  - Every run is keyed by its immutable ``run_id`` (falling back to resolved directory path +
    ``(run_name, params)`` when loading pre-#212 directories), so distinct sizes sharing a
    ``run_name`` are never dropped.
  - Conflicting duplicate ``(run_id, step)`` records raise ``ValueError`` explicitly.
  - All 4 figures use ONE consistent replicate rule: **mean ± SD across replicates (seeds)**
    with replicate counts (``n=...``) and error bars / individual traces shown.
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
    "ppv_1to99_II_ms": ("Class II MS 1:99\n(% NMPII4.3 EL)", 0.4333),
    "ppv_1to999_II_ms": ("Class II MS 1:999\n(% NMPII4.3 EL)", 0.2417),
    "ic50_i": ("Exact IC50 I\n(% MHCf2.3 Aff)", 0.7794),
    "ic50_ii": ("Exact IC50 II\n(% NMPII4.3 BA)", 0.7705),
    "hl_clean74_rho": ("Clean HL74\n(% NetMHCstabpan)", 0.3423),
    "cd8_auc": ("CD8+ T-cell\n(% MHCf2.3 / Ext)", 0.6508),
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
        ("NetMHCIIpan 4.3 EL", 0.4333, "#2e7d32"),
        ("NetMHCIIpan 4.3 BA", 0.2890, "#757575"),
        ("Presto v5.1 (W3C)", 0.4167, "#c62828"),
    ],
    "ppv_1to999_II_ms": [
        ("NetMHCIIpan 4.3 EL", 0.2417, "#2e7d32"),
        ("Presto v5.1 (W5B)", 0.2500, "#c62828"),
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
        ("NetMHCstabpan 1.0", 0.3423, "#2e7d32"),
        ("Presto v5.1 (W5C)", 0.3770, "#c62828"),
    ],
    "cd8_auc": [
        ("MHCflurry 2.3 / Ext", 0.6508, "#2e7d32"),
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


def _records_conflict(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if int(a.get("params", 0)) != int(b.get("params", 0)):
        return True
    for k in HEADLINE_8:
        va, vb = _metric_value(a, k), _metric_value(b, k)
        if (va is None) != (vb is None):
            return True
        if va is not None and vb is not None and abs(va - vb) > 1e-9:
            return True
    return False


def fetch_from_modal_volume(volume_name: str, prefix: str, dst_dir: Path) -> Path:
    """Download ``val_trajectory.jsonl``, ``summary.json``, and ``telemetry.jsonl`` from Modal."""
    import importlib

    modal = importlib.import_module("modal")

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
    """Collect ``val_trajectory.jsonl`` records keyed by immutable ``(run_id, step)`` (#212)."""
    records: list[dict[str, Any]] = []
    telem_stats: dict[str, dict[str, float]] = {}
    seen: dict[tuple[str, int], dict[str, Any]] = {}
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
            telem_entry: dict[str, float] | None = None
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
                    telem_entry = {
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
                # Immutable identity: explicit run_id, else unique resolved directory + params
                run_id = str(
                    rec.get("run_id")
                    or meta.get("run_id")
                    or f"{run_dir.resolve()}::{run_name}::{params}"
                )
                rec = dict(rec)
                rec["run_id"] = run_id
                rec["run_name"] = run_name
                rec["params"] = params
                rec["size_preset"] = str(
                    rec.get("size_preset") or meta.get("size_preset") or f"{params / 1e6:.1f}M"
                )
                key = (run_id, step)
                if key in seen:
                    if _records_conflict(seen[key], rec):
                        raise ValueError(
                            f"Conflicting duplicate scaling record for run_id={run_id!r}, "
                            f"step={step}: params {seen[key]['params']} vs {rec['params']}"
                        )
                    continue
                seen[key] = rec
                records.append(rec)
                if telem_entry is not None:
                    telem_stats[run_id] = telem_entry

        # Enrich matching (run_id, step) records with STRICTLY compatible offline Gate 1–4 audits
        # only (#214: never merge non-strict legacy checkpoint audits onto trajectories).
        for gate_p in sorted(root.rglob("gates_report.json")):
            try:
                gr = json.loads(gate_p.read_text(encoding="utf-8"))
            except Exception:
                continue
            ci = gr.get("checkpoint_info") or {}
            if ci.get("strict_load") is not True:
                continue
            g_rid = str(ci.get("run_id") or "")
            g_step = int(gr.get("step") or ci.get("step") or 0)
            if not g_rid or g_step <= 0:
                continue
            target = seen.get((g_rid, g_step))
            if target is None:
                continue
            for field in (
                "ppv_1to99_I_physics",
                "ppv_1to99_II_physics",
                "cross_species_val",
                "q1_direct_cleavage_val",
                "mechanistic_audit",
                "release_gates",
            ):
                if target.get(field) is None and gr.get(field) is not None:
                    target[field] = gr[field]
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


def _latest_replicates_per_size(records: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    """Return all replicate records at each size's latest step (consistent across all figures)."""
    by_size_step: dict[tuple[int, int], list[dict[str, Any]]] = {}
    max_step_by_size: dict[int, int] = {}
    for r in records:
        p = int(r["params"])
        st = int(r["step"])
        by_size_step.setdefault((p, st), []).append(r)
        if p not in max_step_by_size or st > max_step_by_size[p]:
            max_step_by_size[p] = st
    return {p: by_size_step[(p, st)] for p, st in max_step_by_size.items()}


def _mean_std_n(vals: list[float]) -> tuple[float, float, int]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), 0.0, 0
    return float(arr.mean()), float(arr.std(ddof=0)) if arr.size > 1 else 0.0, int(arr.size)


def render_heatmaps_figure(records: list[dict[str, Any]], out_path: Path) -> None:
    """Figure 1: 2×4 ``Model Size (x) × Steps (y)`` heatmaps (mean % Best External SoTA + n)."""
    sizes, size_labels, steps = _size_groups(records)
    fig, axes = plt.subplots(2, 4, figsize=(18.5, 8.8), constrained_layout=True)

    for idx, m_key in enumerate(HEADLINE_8):
        ax = axes[idx // 4, idx % 4]
        title, denom = EXTERNAL_SOTA[m_key]
        grid_mean = np.full((len(steps), len(sizes)), np.nan, dtype=np.float64)
        grid_n = np.zeros((len(steps), len(sizes)), dtype=np.int64)
        for ti, st in enumerate(steps):
            for si, sz in enumerate(sizes):
                vals = [
                    100.0 * v / denom
                    for r in records
                    if int(r["params"]) == sz and int(r["step"]) == st
                    if (v := _metric_value(r, m_key)) is not None
                ]
                if vals:
                    mu, _, cnt = _mean_std_n(vals)
                    grid_mean[ti, si] = mu
                    grid_n[ti, si] = cnt

        im = ax.imshow(
            grid_mean, aspect="auto", origin="lower", cmap="viridis", vmin=65.0, vmax=110.0
        )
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
                v = grid_mean[ti, si]
                cnt = int(grid_n[ti, si])
                if not np.isnan(v):
                    txt = f"{v:.1f}%\n(n={cnt})" if cnt > 1 else f"{v:.1f}%"
                    ax.text(
                        si,
                        ti,
                        txt,
                        ha="center",
                        va="center",
                        color="black" if v >= 94.0 else "white",
                        fontsize=7.6,
                        fontweight="bold",
                    )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        "PrestoV6 Scaling Grid: Model Size × Training Steps (Mean % of Best External SoTA)",
        fontsize=13,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def render_scaling_curves_figure(records: list[dict[str, Any]], out_path: Path) -> None:
    """Figure 2: 2×4 log-param scaling curves (mean ± SD across replicates + individual points)."""
    sizes, _, steps = _size_groups(records)
    fig, axes = plt.subplots(2, 4, figsize=(18.5, 8.8), constrained_layout=True)
    cmap = plt.get_cmap("plasma")

    for idx, m_key in enumerate(HEADLINE_8):
        ax = axes[idx // 4, idx % 4]
        title, denom = EXTERNAL_SOTA[m_key]

        for ti, st in enumerate(steps):
            xs, ys, sds = [], [], []
            raw_x, raw_y = [], []
            for sz in sizes:
                vals = [
                    100.0 * v / denom
                    for r in records
                    if int(r["params"]) == sz and int(r["step"]) == st
                    if (v := _metric_value(r, m_key)) is not None
                ]
                if vals:
                    mu, sd, _ = _mean_std_n(vals)
                    xs.append(sz / 1e6)
                    ys.append(mu)
                    sds.append(sd)
                    for vv in vals:
                        raw_x.append(sz / 1e6)
                        raw_y.append(vv)
            if xs:
                color = cmap(0.12 + 0.76 * ti / max(1, len(steps) - 1))
                ax.plot(xs, ys, marker="o", linewidth=2.1, color=color, label=f"step {st}")
                if any(s > 0 for s in sds):
                    y_arr = np.array(ys)
                    s_arr = np.array(sds)
                    ax.fill_between(xs, y_arr - s_arr, y_arr + s_arr, color=color, alpha=0.16)
                    ax.scatter(raw_x, raw_y, color=color, s=16, alpha=0.55)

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
        "PrestoV6 Log-Parameter Scaling Curves (Mean ± SD Across Replicates vs. External SoTA)",
        fontsize=13,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def render_convergence_and_pres_vs_ms_figure(records: list[dict[str, Any]], out_path: Path) -> None:
    """Figure 3: Step convergence trajectories (mean ± SD) + MS-free ``Pres`` vs. ``MS_Obs``."""
    sizes, size_labels, steps = _size_groups(records)
    latest_reps = _latest_replicates_per_size(records)
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.0), constrained_layout=True)
    cmap = plt.get_cmap("tab10")

    conv_specs = [
        ("ppv_1to99_I_ms", "Class I MS 1:99 (% NMP4.2 EL)", 0.5162),
        ("ppv_1to99_II_ms", "Class II MS 1:99 (% NMPII4.3 EL)", 0.4333),
        ("ic50_i", "Exact IC50 I (% MHCf2.3 Aff)", 0.7794),
    ]
    for col, (m_key, title, denom) in enumerate(conv_specs):
        ax = axes[0, col]
        for si, sz in enumerate(sizes):
            xs, ys, sds = [], [], []
            for st in steps:
                vals = [
                    100.0 * v / denom
                    for r in records
                    if int(r["params"]) == sz and int(r["step"]) == st
                    if (v := _metric_value(r, m_key)) is not None
                ]
                if vals:
                    mu, sd, _ = _mean_std_n(vals)
                    xs.append(st)
                    ys.append(mu)
                    sds.append(sd)
            if xs:
                lbl = size_labels[sz].replace("\n", " ")
                c = cmap(si % 10)
                ax.plot(xs, ys, marker="o", linewidth=2.0, color=c, label=lbl)
                if any(s > 0 for s in sds):
                    y_arr = np.array(ys)
                    s_arr = np.array(sds)
                    ax.fill_between(xs, y_arr - s_arr, y_arr + s_arr, color=c, alpha=0.16)
        ax.axhline(100.0, color="#2e7d32", linestyle="--", linewidth=1.2, label="100% SoTA")
        ax.set_title(f"Convergence: {title}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Training Step")
        if col == 0:
            ax.set_ylabel("% Best External SoTA")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.5, loc="lower right")

    ms_pairs = [
        ("ppv_1to99_I_pres", "ppv_1to99_I_ms", "Class I 1:99 (Pres vs. MS_Obs)", 0.5162),
        ("ppv_1to999_I_pres", "ppv_1to999_I_ms", "Class I 1:999 (Pres vs. MS_Obs)", 0.2321),
        ("ppv_1to99_II_pres", "ppv_1to99_II_ms", "Class II 1:99 (Pres vs. MS_Obs)", 0.4333),
    ]
    x_pos = np.arange(len(sizes))
    w = 0.36
    for col, (k_pres, k_ms, title, denom) in enumerate(ms_pairs):
        ax = axes[1, col]
        p_mu, p_sd, m_mu, m_sd = [], [], [], []
        for s in sizes:
            pv = [
                100.0 * v / denom
                for r in latest_reps[s]
                if (v := _metric_value(r, k_pres)) is not None
            ]
            mv = [
                100.0 * v / denom
                for r in latest_reps[s]
                if (v := _metric_value(r, k_ms)) is not None
            ]
            pm, ps, _ = _mean_std_n(pv) if pv else (0.0, 0.0, 0)
            mm, ms, _ = _mean_std_n(mv) if mv else (0.0, 0.0, 0)
            p_mu.append(pm)
            p_sd.append(ps)
            m_mu.append(mm)
            m_sd.append(ms)
        b1 = ax.bar(
            x_pos - w / 2,
            p_mu,
            yerr=p_sd if any(p_sd) else None,
            capsize=3,
            width=w,
            label="Pres (MS-free)",
            color="#42a5f5",
        )
        b2 = ax.bar(
            x_pos + w / 2,
            m_mu,
            yerr=m_sd if any(m_sd) else None,
            capsize=3,
            width=w,
            label="MS_Obs (Pres + MS Bias)",
            color="#1e88e5",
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
        "PrestoV6 Convergence & Presentation (Pres) vs. MS_Obs Lift (Mean ± SD Across Replicates)",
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
    latest_reps = _latest_replicates_per_size(records)
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.5), constrained_layout=True)
    cmap = plt.get_cmap("tab10")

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
        mus, sds = [], []
        for k, _ in bind_keys:
            vs = [v for r in latest_reps[sz] if (v := _metric_value(r, k)) is not None]
            m_v, s_v, _ = _mean_std_n(vs) if vs else (0.0, 0.0, 0)
            mus.append(m_v)
            sds.append(s_v)
        lbl = f"{size_labels[sz].replace(chr(10), ' ')} (n={len(latest_reps[sz])})"
        ax_b.bar(
            xb + (si - (len(sizes) - 1) / 2) * wb,
            mus,
            yerr=sds if any(sds) else None,
            capsize=2.5,
            width=wb,
            label=lbl,
            color=cmap(si),
        )
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl in bind_keys], fontsize=8)
    ax_b.set_ylabel("Spearman / Pearson Correlation")
    ax_b.set_ylim(0.0, 1.0)
    ax_b.set_title("Isolated Binding & Kinetic Stability Assays", fontsize=10.5, fontweight="bold")
    ax_b.grid(True, axis="y", alpha=0.25)
    ax_b.legend(fontsize=7.5)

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
        mus, sds = [], []
        for k, _ in tc_keys:
            vs = [v for r in latest_reps[sz] if (v := _metric_value(r, k)) is not None]
            m_v, s_v, _ = _mean_std_n(vs) if vs else (0.0, 0.0, 0)
            mus.append(m_v)
            sds.append(s_v)
        lbl = f"{size_labels[sz].replace(chr(10), ' ')} (n={len(latest_reps[sz])})"
        ax_t.bar(
            xt + (si - (len(sizes) - 1) / 2) * wt,
            mus,
            yerr=sds if any(sds) else None,
            capsize=2.5,
            width=wt,
            label=lbl,
            color=cmap(si),
        )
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

    # Panel C: Mean learned GrooveGeometry openness across largest-size replicates
    ax_g = axes[1, 0]
    largest_reps = latest_reps[sizes[-1]]
    alleles = sorted({a for r in largest_reps for a in (r.get("groove_geometry") or {})})
    if alleles:
        xg = np.arange(len(alleles))
        open_n = [
            float(
                np.mean(
                    [
                        float((r.get("groove_geometry") or {})[a]["open_n"])
                        for r in largest_reps
                        if a in (r.get("groove_geometry") or {})
                    ]
                )
            )
            for a in alleles
        ]
        open_c = [
            float(
                np.mean(
                    [
                        float((r.get("groove_geometry") or {})[a]["open_c"])
                        for r in largest_reps
                        if a in (r.get("groove_geometry") or {})
                    ]
                )
            )
            for a in alleles
        ]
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

    # Panel D: Training Throughput & Peak VRAM vs. Model Size (mean across replicates)
    ax_e = axes[1, 1]
    xs_m, sps, vram = [], [], []
    for sz in sizes:
        ts_list = [
            telem_stats[str(r.get("run_id") or r.get("run_name", ""))]
            for r in latest_reps[sz]
            if str(r.get("run_id") or r.get("run_name", "")) in telem_stats
        ]
        if ts_list:
            xs_m.append(sz / 1e6)
            sps.append(float(np.mean([t["median_s_per_step"] for t in ts_list])))
            vram.append(float(np.mean([t["peak_vram_gb"] for t in ts_list])))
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
        "PrestoV6 Isolated Assay Breakdown, Learned Groove Physics & Compute Scaling (Mean ± SD)",
        fontsize=13,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def render_codex_gates_figure(
    records: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Figure 5: Codex Gates 2–4 (Pure-Physics vs Pres vs MS, HL74, Cross-Species & KO Probes)."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), constrained_layout=True)

    # Group trajectories by run_id (latest checkpoint per run for bar charts)
    by_run: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        rid = str(r.get("run_id") or r.get("run_name") or "unknown")
        by_run.setdefault(rid, []).append(r)
    for lst in by_run.values():
        lst.sort(key=lambda x: int(x.get("step", 0)))
    run_ids = sorted(by_run.keys())
    latest = [by_run[rid][-1] for rid in run_ids]
    short_labels = [
        f"{str(r.get('run_name') or r.get('run_id', ''))[:20]}@{r.get('step', 0)}" for r in latest
    ]

    # Panel A: Pure-Physics vs Full Pres vs MS_Obs 1:99 PPV (Codex Gate 4 / 4B)
    ax_a = axes[0, 0]
    x = np.arange(len(latest))
    w = 0.25
    i_phys_raw = [_metric_value(r, "ppv_1to99_I_physics") for r in latest]
    i_pres = [float(r.get("ppv_1to99_I_pres") or 0.0) for r in latest]
    i_ms = [float(r.get("ppv_1to99_I_ms") or 0.0) for r in latest]
    ii_phys_raw = [_metric_value(r, "ppv_1to99_II_physics") for r in latest]
    ii_pres = [float(r.get("ppv_1to99_II_pres") or 0.0) for r in latest]
    ii_ms = [float(r.get("ppv_1to99_II_ms") or 0.0) for r in latest]
    i_phys_x = [xi - w for xi, v in zip(x, i_phys_raw, strict=True) if v is not None]
    i_phys_y = [float(v) for v in i_phys_raw if v is not None]
    if i_phys_y:
        ax_a.bar(i_phys_x, i_phys_y, width=w, color="#43a047", label="Cls I Pure-Physics")
    ax_a.bar(x, i_pres, width=w, color="#1e88e5", label="Cls I Full Pres")
    ax_a.bar(x + w, i_ms, width=w, color="#1565c0", alpha=0.65, label="Cls I MS_Obs")
    ii_phys_arr = [float(v) if v is not None else float("nan") for v in ii_phys_raw]
    if any(v is not None for v in ii_phys_raw):
        ax_a.plot(x - w, ii_phys_arr, "o--", color="#fb8c00", label="Cls II Pure-Physics")
    ax_a.plot(x, ii_pres, "s-", color="#e53935", label="Cls II Full Pres")
    ax_a.plot(x + w, ii_ms, "^:", color="#8e24aa", label="Cls II MS_Obs")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(short_labels, rotation=20, ha="right", fontsize=8)
    ax_a.set_ylabel("Part B 1:99 PPV")
    ax_a.set_title("Gate 4B: Pure-Physics vs Full Pres vs MS_Obs", fontsize=10.5, fontweight="bold")
    ax_a.legend(fontsize=7.5, ncol=2)
    ax_a.grid(True, alpha=0.25)

    # Panel B: Clean HL74 Stability Trajectory (Codex Gate 2 non-degradation)
    ax_b = axes[0, 1]
    for rid in run_ids:
        pts = [
            (int(r["step"]), float(r["hl_clean74_rho"]))
            for r in by_run[rid]
            if r.get("hl_clean74_rho") is not None
        ]
        if pts:
            ax_b.plot(
                [p[0] for p in pts],
                [p[1] for p in pts],
                marker="o",
                linewidth=2.0,
                label=str(by_run[rid][-1].get("run_name") or rid)[:24],
            )
    ax_b.axhline(0.3423, color="#2e7d32", linestyle="--", linewidth=1.4, label="NetMHCstabpan 1.0")
    ax_b.set_xlabel("Training Step")
    ax_b.set_ylabel("Clean HL74 Spearman ρ")
    ax_b.set_title("Gate 2: Clean HL74 Stability Non-Degradation", fontsize=10.5, fontweight="bold")
    ax_b.legend(fontsize=8)
    ax_b.grid(True, alpha=0.25)

    # Panel C: Gate 3 Out-of-Species Unseen-Peptide AUROC (Pure-Physics vs Full Pres)
    ax_c = axes[1, 0]
    xsp_runs = [r for r in latest if r.get("cross_species_val")]
    if xsp_runs:
        cohorts = sorted({c for r in xsp_runs for c in (r.get("cross_species_val") or {}).keys()})
        xc = np.arange(len(cohorts))
        if len(xsp_runs) == 1:
            r0 = xsp_runs[0]
            pres_v = [
                float((r0["cross_species_val"].get(c) or {}).get("auroc_pres") or 0.0)
                for c in cohorts
            ]
            phys_v = [
                float((r0["cross_species_val"].get(c) or {}).get("auroc_physics") or 0.0)
                for c in cohorts
            ]
            ms_v = [
                float((r0["cross_species_val"].get(c) or {}).get("auroc_ms") or 0.0)
                for c in cohorts
            ]
            wc = 0.26
            ax_c.bar(xc - wc, phys_v, width=wc, color="#43a047", label="Pure-Physics")
            ax_c.bar(xc, pres_v, width=wc, color="#1e88e5", label="Full Pres")
            ax_c.bar(xc + wc, ms_v, width=wc, color="#8e24aa", alpha=0.75, label="MS_Obs")
        else:
            wc = 0.8 / max(1, len(xsp_runs))
            for ri, r in enumerate(xsp_runs):
                vals = [
                    float((r["cross_species_val"].get(c) or {}).get("auroc_pres") or 0.0)
                    for c in cohorts
                ]
                ax_c.bar(
                    xc + (ri - 0.5 * (len(xsp_runs) - 1)) * wc,
                    vals,
                    width=wc,
                    label=str(r.get("run_name") or r.get("run_id"))[:22],
                )
        ax_c.axhline(0.5, color="#757575", linestyle=":", linewidth=1.0)
        ax_c.set_xticks(xc)
        ax_c.set_xticklabels(cohorts, rotation=20, ha="right", fontsize=8)
        ax_c.set_ylim(0.0, 1.05)
        ax_c.set_ylabel("Unseen-Peptide AUROC")
        ax_c.legend(fontsize=8)
    else:
        ax_c.text(
            0.5,
            0.5,
            "Cross-species AUROC populates once Wave 9B eval runs",
            ha="center",
            va="center",
            fontsize=9,
        )
    ax_c.set_title(
        "Gate 3: Out-Of-Species Generalization (Unseen)", fontsize=10.5, fontweight="bold"
    )
    ax_c.grid(True, alpha=0.25)

    # Panel D: Gate 4 Mechanistic KO Counterfactual Probes (latest run with audit)
    ax_d = axes[1, 1]
    ko_runs = [
        r for r in latest if (r.get("mechanistic_audit") or {}).get("ko_counterfactual_probes")
    ]
    if ko_runs:
        probes = ko_runs[-1]["mechanistic_audit"]["ko_counterfactual_probes"]
        p_keys = list(probes.keys())
        p_vals = [float(probes[k]) for k in p_keys]
        cols = ["#c62828" if v < 0 else "#2e7d32" for v in p_vals]
        ax_d.barh(np.arange(len(p_keys)), p_vals, color=cols)
        ax_d.axvline(0.0, color="#212121", linewidth=1.0)
        ax_d.set_yticks(np.arange(len(p_keys)))
        ax_d.set_yticklabels(p_keys, fontsize=8)
        ax_d.set_xlabel("Δ log N_surface (Perturbed − WT)")
    else:
        ax_d.text(
            0.5,
            0.5,
            "KO counterfactual probes populate on v4+ checkpoints",
            ha="center",
            va="center",
            fontsize=9,
        )
    ax_d.set_title("Gate 4: Mechanistic KO & Cytokine Probes", fontsize=10.5, fontweight="bold")
    ax_d.grid(True, alpha=0.25)

    fig.suptitle(
        "PrestoV6 Codex Release Gates (Physics vs Shortcuts, HL74, Cross-Species & KO Probes)",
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
    """Generate all 5 scaling, multi-assay, and Codex Gate 1–4 figures into ``out_dir``."""
    if not records:
        raise ValueError("No scaling records found; verify val_trajectory.jsonl paths.")
    out_dir.mkdir(parents=True, exist_ok=True)
    p1 = out_dir / "01_scaling_heatmaps_sota.png"
    p2 = out_dir / "02_scaling_curves_by_assay.png"
    p3 = out_dir / "03_convergence_and_pres_vs_ms.png"
    p4 = out_dir / "04_isolated_assays_and_groove_geometry.png"
    p5 = out_dir / "05_codex_gates_physics_and_species.png"
    render_heatmaps_figure(records, p1)
    render_scaling_curves_figure(records, p2)
    render_convergence_and_pres_vs_ms_figure(records, p3)
    render_isolated_assays_and_geometry_figure(records, telem_stats, p4)
    render_codex_gates_figure(records, p5)
    return [p1, p2, p3, p4, p5]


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
