"""Generate 9-panel % SoTA learning-curve figure comparing F0-F6 vs A6, V9_C, B1, and V4.9 B2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "experiments" / "reports" / "v9_campaign_figs"
OUT_PNG = OUT_DIR / "f0_f6_vs_v4_learning_curves.png"
OUT_PDF = OUT_DIR / "f0_f6_vs_v4_learning_curves.pdf"

RT_REF = 0.9211
IM_REF = 0.9529
CD4_PROXY_REF = 0.6454

# Historical V4.9 B2 (with thymic sidecar, ~25k cumulative warm-start steps) on Dec 18 SoTA %
V49_B2_PCT = {
    "m6": 93.8,
    "ppv_1to99_I": 100.0 * 0.5203 / 0.5550,
    "ppv_1to99_II": 100.0 * 0.3917 / 0.4333,
    "ic50_I": 100.0 * 0.7991 / 0.7584,
    "ic50_II": 100.0 * 0.6167 / 0.7779,
    "hl74": 100.0 * 0.2995 / 0.2903,
    "cd8": 100.0 * 0.6124 / 0.6735,
    "cd4": 100.0 * 0.5963 / CD4_PROXY_REF,
}

# Track 1 B1 final (Step 2,500, ~28k cumulative warm-start steps, sidecars stripped)
B1_FINAL_PCT = {
    "m6": 97.7,
    "ppv_1to99_I": 91.8,
    "ppv_1to99_II": 100.0,
    "ic50_I": 104.7,
    "ic50_II": 79.3,
    "hl74": 118.9,
    "cd8": 91.7,
    "cd4": 98.2,
}


def load_traj(path: Path) -> list[dict[str, float]]:
    if not path.is_file():
        return []
    out: list[dict[str, float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r: dict[str, Any] = json.loads(line)
        sb = r.get("sota_scoreboard", {})
        m = sb.get("metrics", {})
        w11 = r.get("wave11_probes", {}) or {}
        cd4_raw = r.get("cd4_macro_auc") or 0.0
        rt_u = w11.get("rt_unseen_study_val_spearman")
        im_r = w11.get("im_val_within_run_spearman")
        out.append(
            {
                "step": float(r["step"]),
                "m6": float(sb.get("matched_6metric_avg_pct", 0.0)),
                "ppv_1to99_I": float(m["ppv_1to99_I_pres"]["pct_of_sota"]),
                "ppv_1to99_II": float(m["ppv_1to99_II_pres"]["pct_of_sota"]),
                "ic50_I": float(m["ic50_i"]["pct_of_sota"]),
                "ic50_II": float(m["ic50_ii"]["pct_of_sota"]),
                "hl74": float(m["hl_clean74_rho"]["pct_of_sota"]),
                "cd8": float(m["cd8_macro_auc"]["pct_of_sota"]),
                "cd4": 100.0 * float(cd4_raw) / CD4_PROXY_REF,
                "rt_u": (100.0 * float(rt_u) / RT_REF) if rt_u is not None else float("nan"),
                "im": (100.0 * float(im_r) / IM_REF) if im_r is not None else float("nan"),
            }
        )
    out.sort(key=lambda d: d["step"])
    return out


def resolve_f_path(arm: str) -> Path:
    exp_dir = REPO_ROOT / "experiments"
    for p in (
        exp_dir
        / "2026-12-22_1115_antigravity_v9-forensics-fast-screen"
        / "results"
        / arm
        / "val_trajectory.jsonl",
        exp_dir
        / "2026-12-22_1315_antigravity_v9-diversity-optimizer-2x2"
        / "results"
        / arm
        / "val_trajectory.jsonl",
        exp_dir
        / "2026-12-22_2040_antigravity_v9-boltzmann-kd-and-synth"
        / "results"
        / arm
        / "val_trajectory.jsonl",
        Path("/tmp/f0_f6_latest") / f"{arm}.jsonl",
    ):
        if p.is_file():
            return p
    return Path("/tmp/f0_f6_latest") / f"{arm}.jsonl"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    exp_dir = REPO_ROOT / "experiments"
    series: list[tuple[str, Path, dict[str, Any]]] = [
        # Prior L18M Track 2 curves (dashed context)
        (
            "A6 (L18M unaligned64)",
            exp_dir
            / "2026-12-20_1905_antigravity_v9-anchor-bulge-physim-and-a1plus"
            / "results"
            / "A6_v9_anchor_bulge_L18M_physIM"
            / "val_trajectory.jsonl",
            dict(color="#6B7280", ls="--", lw=1.6, marker=".", ms=4, alpha=0.75, zorder=3),
        ),
        (
            "V9_C (L18M surface98)",
            exp_dir
            / "2026-12-21_1815_antigravity_v9-unified-synthesis-bakeoff"
            / "results"
            / "V9_C_surface98_L18M_direct_bilinear"
            / "val_trajectory.jsonl",
            dict(color="#A855F7", ls="--", lw=1.6, marker=".", ms=4, alpha=0.75, zorder=3),
        ),
        # Active Tier-1 Fast M11M arms (solid foreground)
        (
            "F0 anchor (M11M surface100)",
            resolve_f_path("F0_anchor_surface100"),
            dict(color="#222222", ls="-", lw=2.2, marker="x", ms=5.5, alpha=0.9, zorder=6),
        ),
        (
            "F1 core72 (72 slots)",
            resolve_f_path("F1_core72"),
            dict(color="#1D4ED8", ls="-", lw=2.4, marker="^", ms=5.5, alpha=0.95, zorder=8),
        ),
        (
            "F2 topopres",
            resolve_f_path("F2_topopres"),
            dict(color="#0891B2", ls="-", lw=1.7, marker="v", ms=4.5, alpha=0.8, zorder=5),
        ),
        (
            "F3 cleanfluor",
            resolve_f_path("F3_cleanfluor"),
            dict(color="#7C3AED", ls="-", lw=1.8, marker="P", ms=5.0, alpha=0.85, zorder=5),
        ),
        (
            "F4 diverse_batch",
            resolve_f_path("F4_diverse_batch"),
            dict(color="#15803D", ls="-", lw=2.0, marker="D", ms=4.5, alpha=0.9, zorder=7),
        ),
        (
            "F5 muon_opt (WSD)",
            resolve_f_path("F5_muon_opt"),
            dict(color="#EA580C", ls="-", lw=2.4, marker="s", ms=5.0, alpha=0.95, zorder=9),
        ),
        (
            "F6 diverse_muon (2x2 winner)",
            resolve_f_path("F6_diverse_muon"),
            dict(color="#DC2626", ls="-", lw=3.0, marker="o", ms=6.0, alpha=1.0, zorder=10),
        ),
    ]

    loaded = [(label, load_traj(path), style) for label, path, style in series]

    panels = [
        ("m6", "Matched-6 Average (% SoTA)", (45, 105)),
        ("ppv_1to99_I", "MHC-I 1:99 Pres (% BigMHC_EL)", (20, 108)),
        ("ppv_1to99_II", "MHC-II 1:99 Pres (% NetMHCIIpan_4.3_EL)", (5, 108)),
        ("ic50_I", "MHC-I Exact IC50 (% NetMHCpan_4.2_BA)", (65, 112)),
        ("ic50_II", "MHC-II Exact IC50 (% NetMHCIIpan_4.3_BA)", (35, 92)),
        ("hl74", "MHC-I Clean HL74 (% NetMHCstabpan)", (25, 132)),
        ("cd8", "CD8+ T-cell Macro (% BigMHC_IM)", (65, 105)),
        ("cd4", "CD4+† T-cell Macro (% NetMHCIIpan_EL proxy)", (62, 106)),
        ("rt_im", "MS Physics: RT unseen (solid) & IM (dotted)", (78, 105)),
    ]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
        }
    )

    fig, axes = plt.subplots(3, 3, figsize=(16.5, 11.8), dpi=220)
    axes_flat = axes.ravel()

    ref_handles: list[Any] = []
    curve_handles: list[Any] = []
    curve_labels: list[str] = []

    for idx, (key, title, ylim) in enumerate(panels):
        ax = axes_flat[idx]
        ax.set_facecolor("#FCFCFD")
        ax.grid(True, color="#E5E7EB", linewidth=0.7, linestyle="-")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Subtle WSD decay window for F5/F6 (Steps 1,125-1,500)
        ax.axvspan(1125, 1500, color="#FEE2E2", alpha=0.28, zorder=0)

        # 100% SoTA line
        h_sota = ax.axhline(100.0, color="#111827", ls=":", lw=1.3, alpha=0.85, zorder=2)

        # B1 and V4.9 B2 horizontal baselines (except RT/IM where V4/B1 have no predictor)
        if key in B1_FINAL_PCT:
            h_b1 = ax.axhline(
                B1_FINAL_PCT[key], color="#0F172A", ls="--", lw=1.4, alpha=0.75, zorder=2
            )
            h_v4 = ax.axhline(
                V49_B2_PCT[key], color="#64748B", ls="-.", lw=1.3, alpha=0.75, zorder=2
            )
            if idx == 0:
                ref_handles = [
                    (h_sota, "100% SoTA ref"),
                    (h_b1, "B1 final (T1 V4-adapted, ~28k cumul.)"),
                    (h_v4, "V4.9 B2 (old best w/ sidecar, ~25k cumul.)"),
                ]
            # Subtle right-side numeric tags for B1 & V4.9 B2
            ax.text(
                2810,
                B1_FINAL_PCT[key] + 0.8,
                f"B1 {B1_FINAL_PCT[key]:.0f}%",
                ha="right",
                va="bottom",
                fontsize=7.3,
                color="#0F172A",
                fontweight="bold",
            )
            if abs(B1_FINAL_PCT[key] - V49_B2_PCT[key]) > 3.2:
                va_v4 = (
                    "top" if (V49_B2_PCT[key] < B1_FINAL_PCT[key] and key != "hl74") else "bottom"
                )
                dy_v4 = -1.2 if va_v4 == "top" else 0.9
                ax.text(
                    2810,
                    V49_B2_PCT[key] + dy_v4,
                    f"V4 {V49_B2_PCT[key]:.0f}%",
                    ha="right",
                    va=va_v4,
                    fontsize=7.3,
                    color="#475569",
                )

        if key == "rt_im":
            for _label, rows, style in loaded:
                if not rows:
                    continue
                xs = [r["step"] for r in rows]
                ys_rt = [r["rt_u"] for r in rows]
                ys_im = [r["im"] for r in rows]
                ax.plot(xs, ys_rt, **style)
                im_style = {
                    **style,
                    "ls": ":",
                    "lw": max(1.1, float(style["lw"]) * 0.65),
                    "marker": None,
                    "alpha": 0.65,
                }
                ax.plot(xs, ys_im, **im_style)
            ax.text(
                2800,
                80.5,
                "V4.9 B2 & B1: no RT/IM head",
                ha="right",
                va="bottom",
                fontsize=7.8,
                color="#64748B",
                style="italic",
            )
        else:
            for label, rows, style in loaded:
                if not rows:
                    continue
                xs = [r["step"] for r in rows]
                ys = [r[key] for r in rows]
                (ln,) = ax.plot(xs, ys, label=label, **style)
                if idx == 0:
                    curve_handles.append(ln)
                    curve_labels.append(label)

        # Clean non-overlapping callouts for F6 (and panel leader where different)
        f6_rows = next((rows for lbl, rows, _ in loaded if lbl.startswith("F6 ")), [])
        f1_rows = next((rows for lbl, rows, _ in loaded if lbl.startswith("F1 ")), [])
        f4_rows = next((rows for lbl, rows, _ in loaded if lbl.startswith("F4 ")), [])
        f6_dy = {"ic50_I": -4.2, "hl74": 4.2, "cd8": 1.6, "cd4": -2.8}.get(key, 1.8)
        if f6_rows and key != "rt_im":
            last_x = f6_rows[-1]["step"]
            last_y = f6_rows[-1][key]
            ax.annotate(
                f"F6: {last_y:.1f}%",
                xy=(last_x, last_y),
                xytext=(last_x + 115, max(ylim[0] + 3, min(ylim[1] - 4, last_y + f6_dy))),
                fontsize=7.8,
                fontweight="bold",
                color="#B91C1C",
                arrowprops=dict(arrowstyle="-", color="#DC2626", lw=0.8),
            )
        if key in ("ppv_1to99_I", "ic50_II") and f1_rows:
            lx, ly = f1_rows[-1]["step"], f1_rows[-1][key]
            ax.annotate(
                f"F1: {ly:.1f}%",
                xy=(lx, ly),
                xytext=(lx + 115, ly + (4.0 if key == "ppv_1to99_I" else 2.2)),
                fontsize=7.6,
                fontweight="bold",
                color="#1E40AF",
                arrowprops=dict(arrowstyle="-", color="#1D4ED8", lw=0.8),
            )
        if key == "cd4" and f4_rows:
            lx, ly = f4_rows[-1]["step"], f4_rows[-1][key]
            ax.annotate(
                f"F4: {ly:.1f}%",
                xy=(lx, ly),
                xytext=(lx + 115, ly + 0.5),
                fontsize=7.6,
                fontweight="bold",
                color="#166534",
                arrowprops=dict(arrowstyle="-", color="#15803D", lw=0.8),
            )
        if idx == 0:
            ax.text(
                1312,
                ylim[0] + 2.0,
                "WSD\ndecay",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#991B1B",
                alpha=0.85,
            )

        ax.set_title(title, pad=6)
        ax.set_xlim(150, 2860)
        ax.set_ylim(*ylim)
        ax.set_xticks([250, 500, 750, 1000, 1250, 1500, 2000, 2500])
        if idx >= 6:
            ax.set_xlabel("Training Step (scratch for T2 F0–F6/A6/V9_C)")
        if idx % 3 == 0:
            ax.set_ylabel("% of SoTA Reference")

    all_handles = curve_handles + [h for h, _ in ref_handles]
    all_labels = curve_labels + [lbl for _, lbl in ref_handles]
    fig.legend(
        all_handles,
        all_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.968),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#D1D5DB",
        fontsize=8.6,
        columnspacing=1.2,
        handlelength=2.2,
    )
    fig.suptitle(
        "Presto V9 Tier-1 Fast Screen (F0–F6, M11M Scratch) vs L18M (A6, V9_C) "
        "& Warm-Start V4 Lineage (V4.9 B2, B1)",
        fontsize=13.0,
        fontweight="bold",
        y=0.992,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.895))
    fig.savefig(OUT_PNG, dpi=220)
    fig.savefig(OUT_PDF)
    print(f"Wrote {OUT_PNG} and {OUT_PDF}")


if __name__ == "__main__":
    main()
