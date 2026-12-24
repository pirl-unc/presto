# ruff: noqa: E501
"""Generate a complete 8-page visual atlas of the entire Presto V9 campaign (Waves 1–11).

Reads every metric directly from canonical disk artifacts:
  - ``experiments/2026-12-2*/results/**/val_trajectory.jsonl`` & ``telemetry.jsonl``
  - ``register_accuracy_{R0_R7,P1_P4,T1_T4}.json``
  - ``forensics_bootstrap_{R0_R7,P1_P4,T1_T4}.json``

Outputs 8 standalone 220-DPI PNG figures under
``experiments/reports/v9_full_campaign_plots_2026-12-24/`` and compiles them into a single
landscape 8-page PDF at ``experiments/reports/presto_v9_everything_plots_2026-12-24.pdf``.

Canonical TEST remains strictly sealed (``test_accessed = False``).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = REPO_ROOT / "experiments"
OUT_DIR = EXP_DIR / "reports" / "v9_full_campaign_plots_2026-12-24"
OUT_PDF = EXP_DIR / "reports" / "presto_v9_everything_plots_2026-12-24.pdf"

# Canonical held-out VAL external references (presto.training.sota_scoreboard)
SOTA = {
    "ppv_1to99_I_pres": 0.5550,  # BigMHC_EL
    "ppv_1to999_I_pres": 0.2321,  # MHCflurry_Pres
    "ppv_1to99_II_pres": 0.4333,  # NetMHCIIpan_4.3_EL
    "ppv_1to999_II_pres": 0.2417,  # NetMHCIIpan_4.3_EL
    "ic50_i": 0.7584,  # NetMHCpan_4.2_BA
    "ic50_ii": 0.7779,  # NetMHCIIpan_4.3_BA
    "hl_clean74_rho": 0.2903,  # NetMHCstabpan_1.0
    "cd8_macro_auc": 0.6735,  # BigMHC_IM
    "cd4_macro_auc": 0.6454,  # NetMHCIIpan_4.3_EL proxy (labelled CD4+†)
    "rt_unseen": 0.9211,  # AlphaPeptDeep 1.5.1
    "im": 0.9529,  # AlphaPeptDeep 1.5.1
}

# Historical V4.9 B2 (with thymic sidecar, ~25k cumulative warm-start steps)
V49_B2 = {
    "mean6": 93.8,
    "p1_99": 100.0 * 0.5203 / SOTA["ppv_1to99_I_pres"],
    "p2_99": 100.0 * 0.3917 / SOTA["ppv_1to99_II_pres"],
    "ic50_i": 100.0 * 0.7991 / SOTA["ic50_i"],
    "ic50_ii": 100.0 * 0.6167 / SOTA["ic50_ii"],
    "hl_i": 100.0 * 0.2995 / SOTA["hl_clean74_rho"],
    "cd8": 100.0 * 0.6124 / SOTA["cd8_macro_auc"],
    "cd4": 100.0 * 0.5963 / SOTA["cd4_macro_auc"],
}

# Ordered catalog of campaign arms: (short_id, wave_num, track, groove_tier, path_glob, note)
# Track codes: "T1_warm" (Track 1 warm-start ModularPresto), "pure" (100% pure wet-lab PrestoV8/V9),
# "distill" (train-only teacher assay heads)
ARM_CATALOG: list[tuple[str, int, str, str, str, str]] = [
    (
        "A1",
        1,
        "T1_warm",
        "pocket46",
        "2026-12-20_0900*/results/A1_v4_adapted_v13/val_trajectory.jsonl",
        "V4-adapted warm-start",
    ),
    (
        "A2",
        1,
        "pure",
        "unaligned64",
        "2026-12-20_0900*/results/A2_v9_dense_scan_dualproc/val_trajectory.jsonl",
        "Dense scan + dual proc",
    ),
    (
        "A3",
        1,
        "pure",
        "unaligned64",
        "2026-12-20_0900*/results/A3_v9_sliding_xattn_dualproc/val_trajectory.jsonl",
        "Sliding x-attn",
    ),
    (
        "A4",
        1,
        "pure",
        "unaligned64",
        "2026-12-20_0900*/results/A4_v9_sliding_softpocket_dualproc/val_trajectory.jsonl",
        "Sliding soft-pocket",
    ),
    (
        "B1",
        2,
        "T1_warm",
        "pocket46",
        "2026-12-20_1905*/results/B1_a1plus_trackreg_cls2_khard/val_trajectory.jsonl",
        "Track 1 anchor",
    ),
    (
        "B2",
        2,
        "T1_warm",
        "pocket46",
        "2026-12-20_1905*/results/B2_a1plus_trackreg_cls2_khard_alleleswap/val_trajectory.jsonl",
        "Track 1 + allele-swap",
    ),
    (
        "A6",
        2,
        "pure",
        "unaligned64",
        "2026-12-20_1905*/results/A6_v9_anchor_bulge_L18M_physIM/val_trajectory.jsonl",
        "L18M anchor-bulge + IM",
    ),
    (
        "A7",
        2,
        "pure",
        "unaligned96",
        "2026-12-20_1905*/results/A7_v9_unified_prior_96grid/val_trajectory.jsonl",
        "Unaligned 96 grid",
    ),
    (
        "A10",
        3,
        "pure",
        "pocket46",
        "2026-12-21_1110*/results/A10_v9_mhcseqs_pocket46/val_trajectory.jsonl",
        "IMGT pocket (46 aa)",
    ),
    (
        "A8",
        3,
        "pure",
        "groove97",
        "2026-12-21_1110*/results/A8_v9_mhcseqs_groove97/val_trajectory.jsonl",
        "IMGT groove (97 aa)",
    ),
    (
        "A9",
        3,
        "pure",
        "full193",
        "2026-12-21_1110*/results/A9_v9_mhcseqs_full193/val_trajectory.jsonl",
        "IMGT full (193 aa)",
    ),
    (
        "B4",
        3,
        "T1_warm",
        "groove91",
        "2026-12-21_1110*/results/B4_a1plus_groove91_alleleswap/val_trajectory.jsonl",
        "Track 1 groove91",
    ),
    (
        "V9_A",
        4,
        "pure",
        "surface98",
        "2026-12-21_1815*/results/V9_A_surface98_L18M/val_trajectory.jsonl",
        "L18M surface98",
    ),
    (
        "V9_B",
        4,
        "pure",
        "core61",
        "2026-12-21_1815*/results/V9_B_core61_L18M/val_trajectory.jsonl",
        "L18M core61",
    ),
    (
        "V9_C",
        4,
        "pure",
        "surface98",
        "2026-12-21_1815*/results/V9_C_surface98_L18M_direct_bilinear/val_trajectory.jsonl",
        "L18M + direct bilinear",
    ),
    (
        "V9_D",
        4,
        "pure",
        "surface98",
        "2026-12-21_1815*/results/V9_D_surface98_L18M_dense_scan/val_trajectory.jsonl",
        "L18M dense scan",
    ),
    (
        "F0",
        5,
        "pure",
        "surface100",
        "2026-12-22_1115*/results/F0_anchor_surface100/val_trajectory.jsonl",
        "Surface 100 anchor",
    ),
    (
        "F1",
        5,
        "pure",
        "core72",
        "2026-12-22_1115*/results/F1_core72/val_trajectory.jsonl",
        "Groove core (72 aa)",
    ),
    (
        "F2",
        5,
        "pure",
        "surface100",
        "2026-12-22_1115*/results/F2_topopres/val_trajectory.jsonl",
        "Topology-split pres",
    ),
    (
        "F3",
        5,
        "pure",
        "surface100",
        "2026-12-22_1115*/results/F3_cleanfluor/val_trajectory.jsonl",
        "Clean Class II fluor",
    ),
    (
        "F4",
        6,
        "pure",
        "surface100",
        "2026-12-22_1315*/results/F4_diverse_batch/val_trajectory.jsonl",
        "Legacy diversity",
    ),
    (
        "F5",
        6,
        "pure",
        "surface100",
        "2026-12-22_1315*/results/F5_muon_opt/val_trajectory.jsonl",
        "Muon + WSD",
    ),
    (
        "F6",
        6,
        "pure",
        "surface100",
        "2026-12-22_1315*/results/F6_diverse_muon/val_trajectory.jsonl",
        "Legacy div + Muon",
    ),
    (
        "F7",
        7,
        "pure",
        "surface100",
        "2026-12-22_2040*/results/F7_boltzmann_kd/val_trajectory.jsonl",
        "Boltzmann Kd (bounded)",
    ),
    (
        "F7m",
        7,
        "pure",
        "surface100",
        "2026-12-22_2040*/results/F7m_boltzmann_diverse_muon/val_trajectory.jsonl",
        "Boltzmann + Muon",
    ),
    (
        "D1",
        8,
        "pure",
        "core72",
        "2026-12-22_2325*/results/D1_exo_div_p070/val_trajectory.jsonl",
        "Exog div p=0.70",
    ),
    (
        "D2",
        8,
        "pure",
        "core72",
        "2026-12-22_2325*/results/D2_exo_div_p050/val_trajectory.jsonl",
        "Exog div p=0.50",
    ),
    (
        "D3",
        8,
        "pure",
        "core72",
        "2026-12-22_2325*/results/D3_exo_p070_cleanfluor/val_trajectory.jsonl",
        "Exog + clean fluor",
    ),
    (
        "R0",
        9,
        "pure",
        "core72",
        "2026-12-23_1305*/results/R0_reg_anchor_s42/val_trajectory.jsonl",
        "H100! anchor",
    ),
    (
        "R1",
        9,
        "pure",
        "core72",
        "2026-12-23_1305*/results/R1_boltz_unbounded_s42/val_trajectory.jsonl",
        "Unbounded Boltzmann",
    ),
    (
        "R2",
        9,
        "pure",
        "core72",
        "2026-12-23_1305*/results/R2_nested_reg_kl_s42/val_trajectory.jsonl",
        "Nested-set KL + PDB",
    ),
    (
        "R3",
        9,
        "pure",
        "core72",
        "2026-12-23_1305*/results/R3_boltz_binder_ent_s42/val_trajectory.jsonl",
        "Boltz + binder ent",
    ),
    (
        "R4",
        9,
        "distill",
        "core72",
        "2026-12-23_1305*/results/R4_distill_netmhc_s42/**/val_trajectory.jsonl",
        "Distilled NetMHC (train)",
    ),
    (
        "R5",
        9,
        "pure",
        "core72",
        "2026-12-23_1305*/results/R5_synth_R1_R2_s42/**/val_trajectory.jsonl",
        "Pure synth R1+R2",
    ),
    (
        "R6",
        9,
        "pure",
        "groove87",
        "2026-12-23_1305*/results/R6_binding_groove87_s42/**/val_trajectory.jsonl",
        "Binding groove 87",
    ),
    (
        "R7",
        9,
        "pure",
        "bg87+rim13",
        "2026-12-23_1305*/results/R7_bg87_q5rim13_s42/**/val_trajectory.jsonl",
        "87 + 13 recog rim",
    ),
    (
        "P1",
        10,
        "pure",
        "core72",
        "2026-12-23_2000*/results/P1_em_boltz_core72_s42/val_trajectory.jsonl",
        "EM-Boltz core72",
    ),
    (
        "P2",
        10,
        "pure",
        "core72",
        "2026-12-23_2000*/results/P2_em_boltz_pinned_ent_s42/val_trajectory.jsonl",
        "EM-Boltz + pinned ent",
    ),
    (
        "P3",
        10,
        "pure",
        "bg87+rim13",
        "2026-12-23_2000*/results/P3_em_boltz_bg87_rim13_s42/val_trajectory.jsonl",
        "EM-Boltz 87+13 rim",
    ),
    (
        "P4",
        10,
        "pure",
        "lean87+13",
        "2026-12-23_2000*/results/P4_lean_encoder_bg87_s42/val_trajectory.jsonl",
        "Lean encoder (10.3M)",
    ),
    (
        "T1",
        11,
        "pure",
        "core72",
        "2026-12-24_0105*/results/T1_pure_core72_detgeom_3k_s42/val_trajectory.jsonl",
        "3k core72 det-geom",
    ),
    (
        "T2",
        11,
        "pure",
        "bg87+rim13",
        "2026-12-24_0105*/results/T2_pure_bg87_rim13_detgeom_3k_s42/val_trajectory.jsonl",
        "3k 87+13 det-geom",
    ),
    (
        "T3",
        11,
        "pure",
        "bg87+rim13",
        "2026-12-24_0105*/results/T3_ic50ii_gradflow_allelediff_3k_s42/val_trajectory.jsonl",
        "3k IC50-II grad-flow",
    ),
    (
        "T4",
        11,
        "pure",
        "bg87+rim13",
        "2026-12-24_0105*/results/T4_full_synth_open_physics_3k_s42/val_trajectory.jsonl",
        "3k open-groove physics",
    ),
]


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.85,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CBD5E1",
            "legend.fontsize": 7.8,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "figure.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.dpi": 220,
        }
    )


def _pct(val: Any, ref: float) -> float:
    if val is None:
        return float("nan")
    try:
        f = float(val)
    except (TypeError, ValueError):
        return float("nan")
    return 100.0 * f / ref if math.isfinite(f) else float("nan")


def _extract_row(r: dict[str, Any]) -> dict[str, Any]:
    # Track 1 ModularPresto wraps metrics under r["metrics"]
    src = r["metrics"] if isinstance(r.get("metrics"), dict) else r
    sb = src.get("sota_scoreboard") or {}
    m = sb.get("metrics") or {}

    def _m_pct(k: str) -> float:
        if k in m and isinstance(m[k], dict) and m[k].get("pct_of_sota") is not None:
            return float(m[k]["pct_of_sota"])
        return _pct(src.get(k), SOTA[k])

    p1_99 = _m_pct("ppv_1to99_I_pres")
    p2_99 = _m_pct("ppv_1to99_II_pres")
    ic1 = _m_pct("ic50_i")
    ic2 = _m_pct("ic50_ii")
    hl1 = _m_pct("hl_clean74_rho")
    cd8 = _m_pct("cd8_macro_auc")
    m6_vals = [p1_99, p2_99, ic1, ic2, hl1, cd8]
    if sb.get("matched_6metric_avg_pct") is not None:
        mean6 = float(sb["matched_6metric_avg_pct"])
    elif all(math.isfinite(x) for x in m6_vals):
        mean6 = sum(m6_vals) / 6.0
    else:
        mean6 = float("nan")

    tc_raw = src.get("tcell")
    tc_sub: dict[str, Any] = tc_raw if isinstance(tc_raw, dict) else {}
    cd4_raw = (
        (m.get("cd4_macro_auc") or {}).get("raw")
        if isinstance(m.get("cd4_macro_auc"), dict)
        else None
    )
    if cd4_raw is None:
        cd4_raw = src.get("cd4_macro_auc", tc_sub.get("cd4_macro_auc"))
    cd4 = _pct(cd4_raw, SOTA["cd4_macro_auc"])

    p1_999 = _m_pct("ppv_1to999_I_pres")
    p2_999 = _m_pct("ppv_1to999_II_pres")

    ihl_dict = (
        src.get("isolated_half_life")
        or (src.get("half_life_clsI") or {}).get("isolated_half_life")
        or {}
    )
    hl2_d = ihl_dict.get("II__fluorescence__clean") or {}
    hl2 = float(hl2_d["spearman"]) if hl2_d.get("spearman") is not None else float("nan")

    ib = src.get("isolated_binding") or {}
    ic2_r = (
        ib.get("II__ic50__competitive__radioactivity")
        or (src.get("affinity") or {}).get("ic50_clsII")
        or {}
    )
    ic2_f = ib.get("II__ic50__competitive__fluorescence") or {}
    ec2_f = ib.get("II__kd_via_ec50__direct__fluorescence") or {}

    xsp = src.get("cross_species_val") or {}
    cat_d = xsp.get("cattle_clsI_BoLA_6_013_01") or {}
    chk_d = xsp.get("chicken_clsII_BLB_02_01") or {}
    pig_d = xsp.get("pig_clsI_SLA_1_04_01_bag15") or {}
    cat = float(cat_d["auroc_pres"]) if cat_d.get("auroc_pres") is not None else float("nan")
    chk = float(chk_d["auroc_pres"]) if chk_d.get("auroc_pres") is not None else float("nan")
    chk_phys = (
        float(chk_d["auroc_physics"]) if chk_d.get("auroc_physics") is not None else float("nan")
    )
    chk_ms = float(chk_d["auroc_ms"]) if chk_d.get("auroc_ms") is not None else float("nan")
    chk_ppv = float(chk_d["ppv_pres"]) if chk_d.get("ppv_pres") is not None else float("nan")
    pig = float(pig_d["auroc_pres"]) if pig_d.get("auroc_pres") is not None else float("nan")
    xsp_m = (
        (cat + chk + pig) / 3.0 if all(math.isfinite(x) for x in (cat, chk, pig)) else float("nan")
    )

    w11 = src.get("wave11_probes") or {}
    rt_u_raw = w11.get("rt_unseen_study_val_spearman")
    im_raw = w11.get("im_val_within_run_spearman")
    im_rmse = (
        float(w11["im_val_rmse_inv_k0"])
        if w11.get("im_val_rmse_inv_k0") is not None
        else float("nan")
    )

    gg = src.get("groove_geometry") or {}
    a2 = gg.get("HLA-A*02:01") or {}
    dr1 = gg.get("HLA-DRB1*01:01") or {}
    itc_raw = tc_sub.get("isolated_tcell")
    itc: dict[str, Any] = itc_raw if isinstance(itc_raw, dict) else {}

    def _tc_fam(direct_k: str, iso_k: str) -> float:
        if src.get(direct_k) is not None:
            return float(src[direct_k])
        sub = itc.get(iso_k) or {}
        v = sub.get("track_auroc") if sub.get("track_auroc") is not None else sub.get("recog_auroc")
        return float(v) if v is not None else float("nan")

    return {
        "step": int(r["step"]),
        "mean6": mean6,
        "p1_99": p1_99,
        "p2_99": p2_99,
        "p1_999": p1_999,
        "p2_999": p2_999,
        "ic50_i": ic1,
        "ic50_ii": ic2,
        "ic50_ii_rmse": float(ic2_r["rmse_log10_nm"])
        if ic2_r.get("rmse_log10_nm") is not None
        else float("nan"),
        "ic50_ii_fl": float(ic2_f["spearman"])
        if ic2_f.get("spearman") is not None
        else float("nan"),
        "ec50_ii_fl": float(ec2_f["spearman"])
        if ec2_f.get("spearman") is not None
        else float("nan"),
        "hl_i": hl1,
        "hl_ii": hl2,
        "cd8": cd8,
        "cd4": cd4,
        "cd8_multimer": _tc_fam("cd8_multimer_auc", "I__pmhc_multimer"),
        "cd8_soluble": _tc_fam("cd8_soluble_auc", "I__soluble_factor_release"),
        "cd8_cyto": _tc_fam("cd8_cyto_auc", "I__cytotoxicity"),
        "cd8_act": _tc_fam("cd8_act_auc", "I__activation_or_proliferation"),
        "cd4_multimer": _tc_fam("cd4_multimer_auc", "II__pmhc_multimer"),
        "cd4_soluble": _tc_fam("cd4_soluble_auc", "II__soluble_factor_release"),
        "cd4_act": _tc_fam("cd4_act_auc", "II__activation_or_proliferation"),
        "xsp_macro": xsp_m,
        "xsp_cattle": cat,
        "xsp_chicken": chk,
        "xsp_chicken_phys": chk_phys,
        "xsp_chicken_ms": chk_ms,
        "xsp_chicken_ppv": chk_ppv,
        "xsp_pig": pig,
        "rt_u_pct": _pct(rt_u_raw, SOTA["rt_unseen"]),
        "im_pct": _pct(im_raw, SOTA["im"]),
        "im_rmse": im_rmse,
        "a02_kappa": float(a2["kappa_n"]) if a2.get("kappa_n") is not None else float("nan"),
        "a02_pfr": (float(a2.get("probe_n_pfr", 0.0)) + float(a2.get("probe_c_pfr", 0.0)))
        if a2
        else float("nan"),
        "dr1_pfr": (float(dr1.get("probe_n_pfr", 0.0)) + float(dr1.get("probe_c_pfr", 0.0)))
        if dr1
        else float("nan"),
        "params": int(r.get("params") or 0),
    }


def load_all_arms() -> dict[str, dict[str, Any]]:
    data: dict[str, dict[str, Any]] = {}
    for arm_id, wave, track, groove, pat, note in ARM_CATALOG:
        matches = sorted(EXP_DIR.glob(pat))
        if not matches:
            continue
        vt = matches[0]
        rows = [
            _extract_row(json.loads(line))
            for line in vt.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        rows.sort(key=lambda d: d["step"])
        if not rows:
            continue
        tel_p = vt.parent / "telemetry.jsonl"
        med_sps = float("nan")
        peak_vram = float("nan")
        if tel_p.is_file():
            tlines = [
                json.loads(line)
                for line in tel_p.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            sps_l = [float(x["s_per_step"]) for x in tlines[1:] if x.get("s_per_step") is not None]
            if sps_l:
                med_sps = float(statistics.median(sps_l))
            vram_l = [float(x["vram_gb"]) for x in tlines if x.get("vram_gb") is not None]
            if vram_l:
                peak_vram = max(vram_l)
        data[arm_id] = {
            "id": arm_id,
            "wave": wave,
            "track": track,
            "groove": groove,
            "note": note,
            "traj": rows,
            "final": rows[-1],
            "med_sps": med_sps,
            "peak_vram": peak_vram,
        }
    return data


def _save_fig(fig: plt.Figure, pdf: PdfPages, name: str) -> None:
    fig.savefig(OUT_DIR / f"{name}.png", dpi=220, bbox_inches="tight")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Page 1: Full Campaign Evolution Across All 11 Waves + Milestone Bar Chart
# ---------------------------------------------------------------------------
def plot_page1_campaign_evolution(arms: dict[str, dict[str, Any]], pdf: PdfPages) -> None:
    fig = plt.figure(figsize=(15.5, 9.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0])

    # Panel A: All 44 arms chronologically
    ax = fig.add_subplot(gs[0])
    ordered = [a for a in [x[0] for x in ARM_CATALOG] if a in arms]
    xs = np.arange(len(ordered))
    vals = [arms[a]["final"]["mean6"] for a in ordered]
    colors = []
    for a in ordered:
        tr = arms[a]["track"]
        if tr == "T1_warm":
            colors.append("#64748B")
        elif tr == "distill":
            colors.append("#9333EA")
        elif arms[a]["wave"] == 11:
            colors.append("#DC2626")
        elif arms[a]["wave"] == 10:
            colors.append("#0284C7")
        elif arms[a]["wave"] == 9:
            colors.append("#059669")
        else:
            colors.append("#2563EB")

    bars = ax.bar(xs, vals, color=colors, width=0.72, edgecolor="#1E293B", linewidth=0.5, zorder=3)
    ax.axhline(100.0, color="#111827", ls="-", lw=1.1, alpha=0.7, label="100% External SoTA")
    ax.axhline(
        V49_B2["mean6"],
        color="#D97706",
        ls="--",
        lw=1.3,
        label=f"V4.9 B2 (sidecar, {V49_B2['mean6']:.1f}%)",
    )
    if "B1" in arms:
        ax.axhline(
            arms["B1"]["final"]["mean6"],
            color="#475569",
            ls=":",
            lw=1.4,
            label=f"Track 1 B1 warm-start ({arms['B1']['final']['mean6']:.1f}%)",
        )

    # Wave separator spans
    wave_labels = {
        1: "W1\nArch",
        2: "W2\nBulge+IM",
        3: "W3\nIMGT",
        4: "W4\nL18M",
        5: "W5\nForensics",
        6: "W6\nMuon",
        7: "W7\nBoltz",
        8: "W8\nExog",
        9: "W9\nRegisters",
        10: "W10\nEM-Pure",
        11: "W11\nTier-2 3k",
    }
    prev_w = None
    start_i = 0
    for i, a in enumerate(ordered + [None]):
        w = arms[a]["wave"] if a is not None else -1
        if prev_w is not None and w != prev_w:
            if prev_w % 2 == 0:
                ax.axvspan(start_i - 0.5, i - 0.5, color="#F1F5F9", alpha=0.75, zorder=0)
            mid = 0.5 * (start_i + i - 1)
            ax.text(
                mid,
                105.5,
                wave_labels.get(prev_w, f"W{prev_w}"),
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#334155",
            )
            start_i = i
        prev_w = w

    for b, a, v in zip(bars, ordered, vals):
        if math.isfinite(v) and (
            a in ("B1", "A6", "V9_C", "F5", "R4", "R5", "R7", "P3", "T1", "T3", "T4") or v >= 90.0
        ):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.9,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold",
                color="#0F172A",
            )

    ax.set_xticks(xs)
    ax.set_xticklabels(ordered, rotation=52, ha="right", fontsize=7.5)
    ax.set_ylim(50, 113)
    ax.set_ylabel("Mean % SoTA (6 Matched Tasks)")
    ax.set_title(
        "Page 1 — Full Presto V9 Research Progression Across All 11 Waves (44 Held-Out VAL Runs, Canonical TEST Sealed)"
    )
    leg_patches = [
        mpatches.Patch(color="#64748B", label="Track 1 Warm-Start (~28k steps)"),
        mpatches.Patch(color="#2563EB", label="Pure Wet-Lab W1–W8 (GCP A100)"),
        mpatches.Patch(color="#059669", label="Pure Wet-Lab W9 (H100! 1.5k)"),
        mpatches.Patch(color="#9333EA", label="Train-Only Distilled R4 (H100!)"),
        mpatches.Patch(color="#0284C7", label="Pure EM-Boltz W10 (H100! 1.5k)"),
        mpatches.Patch(color="#DC2626", label="Pure Tier-2 W11 (H100! 3k)"),
    ]
    h_l, lbl_l = ax.get_legend_handles_labels()
    ax.legend(handles=h_l + leg_patches, ncol=5, loc="lower right", fontsize=7.3)

    # Panel B: Milestone checkpoints across all 7 headline tasks
    ax2 = fig.add_subplot(gs[1])
    milestones = [
        ("V4.9 B2*", V49_B2, "#94A3B8"),
        ("B1 (T1 warm)", arms["B1"]["final"], "#475569"),
        ("A6 (L18M)", arms["A6"]["final"], "#60A5FA"),
        ("F5 (Muon)", arms["F5"]["final"], "#3B82F6"),
        ("R5 (Pure 1.5k)", arms["R5"]["final"], "#10B981"),
        ("R4 (Distilled)", arms["R4"]["final"], "#9333EA"),
        ("P3 (EM 87+13)", arms["P3"]["final"], "#0284C7"),
        ("T3 (3k Grad)", arms["T3"]["final"], "#F97316"),
        ("T4 (3k Open)", arms["T4"]["final"], "#DC2626"),
    ]
    tasks = [
        ("p1_99", "Class I\n1:99 Pres"),
        ("p2_99", "Class II\n1:99 Pres"),
        ("ic50_i", "Class I\nIC50"),
        ("ic50_ii", "Class II\nIC50"),
        ("hl_i", "Class I\nHalf-Life"),
        ("cd8", "CD8+\nT-Cell"),
        ("cd4", "CD4+†\n(EL proxy)"),
    ]
    n_m = len(milestones)
    w = 0.84 / n_m
    tx = np.arange(len(tasks))
    for j, (mlab, mdict, col) in enumerate(milestones):
        ys = [mdict.get(tk, float("nan")) for tk, _ in tasks]
        off = (j - (n_m - 1) / 2.0) * w
        ax2.bar(
            tx + off,
            ys,
            width=w * 0.92,
            color=col,
            label=mlab,
            edgecolor="#0F172A",
            linewidth=0.35,
            zorder=3,
        )
    ax2.axhline(100.0, color="#111827", ls="--", lw=1.1, alpha=0.8)
    ax2.set_xticks(tx)
    ax2.set_xticklabels([tl for _, tl in tasks], fontsize=8.8, fontweight="bold")
    ax2.set_ylim(45, 145)
    ax2.set_ylabel("% of External SoTA Reference")
    ax2.set_title(
        "Milestone Checkpoints Across All 7 Headline Tasks (Held-Out Validation, % SoTA; *V4.9 B2 used thymic sidecar)"
    )
    ax2.legend(ncol=5, loc="upper right", fontsize=7.6)

    _save_fig(fig, pdf, "fig1_campaign_timeline_all_waves")


# ---------------------------------------------------------------------------
# Page 2: 9-Panel Learning Curves (T1-T4 vs P1/P3/R5/R4 + V4.9 B2 & B1)
# ---------------------------------------------------------------------------
def plot_page2_learning_curves(arms: dict[str, dict[str, Any]], pdf: PdfPages) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(15.5, 10.2), constrained_layout=True)
    fig.suptitle(
        "Page 2 — Tier-2 3,000-Step Learning Curves (T1–T4) vs 1,500-Step Pure Anchors (P1, P3, R5) & Distilled R4 (% SoTA)",
        fontsize=12.5,
        fontweight="bold",
    )

    styles = [
        (
            "T1",
            "T1: 3k core72 (det-geom)",
            dict(color="#64748B", lw=2.0, ls="-", marker="o", ms=4.5),
        ),
        (
            "T2",
            "T2: 3k 87+13 (det-geom, κ→0)",
            dict(color="#D97706", lw=1.9, ls="-", marker="v", ms=4.5),
        ),
        (
            "T3",
            "T3: 3k IC50-II grad-flow",
            dict(color="#0284C7", lw=2.3, ls="-", marker="s", ms=4.8),
        ),
        (
            "T4",
            "T4: 3k open-groove physics",
            dict(color="#DC2626", lw=2.6, ls="-", marker="D", ms=5.2, zorder=6),
        ),
        (
            "P3",
            "P3: 1.5k EM-Boltz 87+13",
            dict(color="#059669", lw=2.0, ls="--", marker="^", ms=4.5),
        ),
        (
            "R5",
            "R5: 1.5k pure synth R1+R2",
            dict(color="#16A34A", lw=1.7, ls=":", marker="o", ms=3.8),
        ),
        (
            "R4",
            "R4: 1.5k distilled NetMHC",
            dict(color="#9333EA", lw=1.7, ls="-.", marker="*", ms=5.5),
        ),
    ]

    panels = [
        (
            "mean6",
            "Mean % SoTA (6 Matched Tasks)",
            (58, 103),
            V49_B2["mean6"],
            arms["B1"]["final"]["mean6"],
        ),
        (
            "p1_99",
            "Class I Presentation (1:99 PPV)",
            (58, 104),
            V49_B2["p1_99"],
            arms["B1"]["final"]["p1_99"],
        ),
        (
            "p2_99",
            "Class II Presentation (1:99 PPV)",
            (38, 105),
            V49_B2["p2_99"],
            arms["B1"]["final"]["p2_99"],
        ),
        (
            "ic50_i",
            "Class I Binding (Exact IC50)",
            (62, 108),
            V49_B2["ic50_i"],
            arms["B1"]["final"]["ic50_i"],
        ),
        (
            "ic50_ii",
            "Class II Binding (Exact IC50)",
            (48, 84),
            V49_B2["ic50_ii"],
            arms["B1"]["final"]["ic50_ii"],
        ),
        (
            "hl_i",
            "Class I Stability (Half-Life, n=74)",
            (45, 145),
            V49_B2["hl_i"],
            arms["B1"]["final"]["hl_i"],
        ),
        (
            "cd8",
            "CD8+ T-Cell Recognition (Macro)",
            (74, 102),
            V49_B2["cd8"],
            arms["B1"]["final"]["cd8"],
        ),
        (
            "cd4",
            "CD4+† T-Cell Recognition (vs EL proxy)",
            (76, 114),
            V49_B2["cd4"],
            arms["B1"]["final"]["cd4"],
        ),
        ("ms_phys", "MS Physics: Unseen RT (solid) & IM (dotted)", (94, 103.5), None, None),
    ]

    for ax, (key, title, ylim, v4_ref, b1_ref) in zip(axes.flat, panels):
        ax.axvspan(2250, 3000, color="#FEF2F2", alpha=0.55, zorder=0)
        if key != "ms_phys":
            ax.axhline(100.0, color="#111827", ls="-", lw=0.9, alpha=0.5)
            if v4_ref is not None:
                ax.axhline(v4_ref, color="#B45309", ls="--", lw=1.0, alpha=0.7)
            if b1_ref is not None:
                ax.axhline(b1_ref, color="#334155", ls=":", lw=1.1, alpha=0.8)
            for aid, lab, st in styles:
                if aid not in arms:
                    continue
                tr = arms[aid]["traj"]
                xs = [r["step"] for r in tr]
                ys = [r[key] for r in tr]
                ax.plot(xs, ys, label=lab, **st)
            if key == "ic50_ii":
                ax.annotate(
                    "T4 @2500: 76.2%\n(Pure record!)",
                    xy=(2500, 76.2),
                    xytext=(1700, 80.5),
                    arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1),
                    fontsize=7.6,
                    fontweight="bold",
                    color="#991B1B",
                )
        else:
            ax.axhline(100.0, color="#111827", ls="-", lw=0.9, alpha=0.55)
            for aid, _lab, st in styles:
                if aid not in arms:
                    continue
                tr = arms[aid]["traj"]
                xs = [r["step"] for r in tr]
                ax.plot(
                    xs,
                    [r["rt_u_pct"] for r in tr],
                    color=st["color"],
                    lw=1.8,
                    ls="-",
                    marker="o",
                    ms=3.2,
                    label=f"{aid} RT",
                )
                ax.plot(
                    xs,
                    [r["im_pct"] for r in tr],
                    color=st["color"],
                    lw=1.5,
                    ls=":",
                    marker="s",
                    ms=3.0,
                )
        ax.set_title(title)
        ax.set_xlim(150, 3100)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Step (shaded: WSD decay 2,250→3,000)")
        ax.set_ylabel("% SoTA")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.extend(
        [
            plt.Line2D([0], [0], color="#B45309", ls="--", lw=1.2, label="V4.9 B2 (sidecar)"),
            plt.Line2D([0], [0], color="#334155", ls=":", lw=1.3, label="Track 1 B1 (warm-start)"),
        ]
    )
    fig.legend(
        handles=handles, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.055), fontsize=8.2
    )
    _save_fig(fig, pdf, "fig2_tier2_T1_T4_vs_P1_P4_R5_learning_curves")


# ---------------------------------------------------------------------------
# Page 3: Master All-Tasks Heatmap Across Key Campaign Arms (15 Metrics)
# ---------------------------------------------------------------------------
def plot_page3_master_heatmap(arms: dict[str, dict[str, Any]], pdf: PdfPages) -> None:
    row_specs: list[tuple[str, dict[str, Any]]] = []
    selected = [
        "B1",
        "B2",
        "A6",
        "V9_C",
        "F0",
        "F1",
        "F5",
        "F6",
        "D1",
        "R0",
        "R1",
        "R2",
        "R4",
        "R5",
        "R6",
        "R7",
        "P1",
        "P2",
        "P3",
        "P4",
        "T1",
        "T2",
        "T3",
        "T4",
    ]
    for aid in selected:
        if aid in arms:
            tag = (
                " [distill]"
                if arms[aid]["track"] == "distill"
                else (" [T1]" if arms[aid]["track"] == "T1_warm" else "")
            )
            row_specs.append((f"{aid}{tag} (@{arms[aid]['final']['step']})", arms[aid]["final"]))
            if aid == "T4":
                r25 = next((x for x in arms[aid]["traj"] if x["step"] == 2500), None)
                if r25:
                    row_specs.append(("T4 peak IC50-II (@2500)", r25))

    # Columns: (key, label, fmt, higher_is_better, vmin, vmax)
    cols = [
        ("mean6", "Mean6\n%SoTA", "{:.1f}", True, 72, 98),
        ("p1_99", "1:99 I\n%SoTA", "{:.1f}", True, 75, 100),
        ("p2_99", "1:99 II\n%SoTA", "{:.1f}", True, 55, 100),
        ("p1_999", "1:999 I\n%SoTA", "{:.1f}", True, 70, 120),
        ("p2_999", "1:999 II\n%SoTA", "{:.1f}", True, 40, 100),
        ("ic50_i", "IC50 I\n%SoTA", "{:.1f}", True, 80, 105),
        ("ic50_ii", "IC50 II\n%SoTA", "{:.1f}", True, 58, 79),
        ("ic50_ii_rmse", "IC50 II\nRMSE↓", "{:.2f}", False, 0.85, 1.50),
        ("hl_i", "HL (I)\n%SoTA", "{:.1f}", True, 75, 138),
        ("hl_ii", "HL (II)\nρ (n=28)", "{:+.2f}", True, -0.35, 0.42),
        ("cd8", "CD8+\n%SoTA", "{:.1f}", True, 78, 96),
        ("cd4", "CD4+†\n%Proxy", "{:.1f}", True, 82, 110),
        ("xsp_chicken", "Chicken II\n0-shot AUC", "{:.3f}", True, 0.84, 0.99),
        ("rt_u_pct", "RT Unseen\n%SoTA", "{:.1f}", True, 99.0, 101.5),
        ("im_rmse", "IM RMSE\n1/K0↓", "{:.4f}", False, 0.0225, 0.036),
    ]

    mat = np.full((len(row_specs), len(cols)), np.nan)
    norm_mat = np.full_like(mat, np.nan)
    for i, (_, r) in enumerate(row_specs):
        for j, (ck, _, _, hib, vmin, vmax) in enumerate(cols):
            v = r.get(ck, float("nan"))
            mat[i, j] = v
            if math.isfinite(v):
                nv = (v - vmin) / (vmax - vmin) if hib else (vmax - v) / (vmax - vmin)
                norm_mat[i, j] = float(np.clip(nv, 0.0, 1.0))

    fig, ax = plt.subplots(figsize=(16.0, 9.8), constrained_layout=True)
    cmap = plt.cm.RdYlGn
    cmap_copy = cmap.copy()
    cmap_copy.set_bad("#F1F5F9")
    ax.imshow(norm_mat, aspect="auto", cmap=cmap_copy, vmin=0.0, vmax=1.0)

    # Identify best pure wet-lab row per column
    pure_indices = [
        i for i, (lab, _) in enumerate(row_specs) if "[distill]" not in lab and "[T1]" not in lab
    ]
    best_pure: dict[int, int] = {}
    for j, (_, _, _, hib, _, _) in enumerate(cols):
        cands = [(mat[i, j], i) for i in pure_indices if math.isfinite(mat[i, j])]
        if cands:
            best_pure[j] = (max(cands) if hib else min(cands))[1]

    for i in range(len(row_specs)):
        for j, (_, _, fmt, _, _, _) in enumerate(cols):
            v = mat[i, j]
            if not math.isfinite(v):
                ax.text(j, i, "—", ha="center", va="center", fontsize=7.2, color="#94A3B8")
            else:
                nv = norm_mat[i, j]
                txt_col = "#FFFFFF" if (nv < 0.22 or nv > 0.85) else "#0F172A"
                is_best = best_pure.get(j) == i
                ax.text(
                    j,
                    i,
                    fmt.format(v) + ("★" if is_best else ""),
                    ha="center",
                    va="center",
                    fontsize=7.3 if not is_best else 7.7,
                    fontweight="bold" if is_best else "normal",
                    color=txt_col,
                )
                if is_best:
                    ax.add_patch(
                        mpatches.Rectangle(
                            (j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#0F172A", lw=1.6
                        )
                    )

    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels([c[1] for c in cols], fontsize=8.0, fontweight="bold")
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(row_specs)))
    ax.set_yticklabels([r[0] for r in row_specs], fontsize=8.0)
    ax.grid(False)
    ax.set_title(
        "Page 3 — Master All-Tasks Scoreboard Heatmap (25 Key Arms × 15 Held-Out VAL Metrics; ★ = All-Time 100% Pure Wet-Lab Record)",
        pad=28,
        fontsize=11.5,
    )
    _save_fig(fig, pdf, "fig3_all_tasks_heatmap_master_matrix")


# ---------------------------------------------------------------------------
# Page 4: Class II IC50, Cross-Allele Δρ, Dual-Class Stability & 1:999 Deep Dive
# ---------------------------------------------------------------------------
def plot_page4_ic50ii_and_stability(
    arms: dict[str, dict[str, Any]], foren_t: dict[str, Any], pdf: PdfPages
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.6), constrained_layout=True)
    fig.suptitle(
        "Page 4 — Class II Binding (IC50 II & Cross-Allele Δρ), Dual-Class Stability (I & II), and 1:999 Deep Presentation",
        fontsize=12.2,
        fontweight="bold",
    )

    # Panel A: IC50 II Radioactivity RMSE trajectory
    ax = axes[0, 0]
    for aid, col, ls, mk in [
        ("T1", "#64748B", "-", "o"),
        ("T2", "#D97706", "-", "v"),
        ("T3", "#0284C7", "-", "s"),
        ("T4", "#DC2626", "-", "D"),
        ("P3", "#059669", "--", "^"),
        ("R5", "#16A34A", ":", "o"),
        ("R4", "#9333EA", "-.", "*"),
    ]:
        if aid not in arms:
            continue
        tr = arms[aid]["traj"]
        ax.plot(
            [r["step"] for r in tr],
            [r["ic50_ii_rmse"] for r in tr],
            color=col,
            ls=ls,
            marker=mk,
            lw=2.0,
            ms=4.5,
            label=aid,
        )
    ax.axvspan(2250, 3000, color="#FEF2F2", alpha=0.5, zorder=0)
    ax.annotate(
        "T4 @2000: 0.821\n(All-time low RMSE)",
        xy=(2000, 0.821),
        xytext=(1250, 0.72),
        arrowprops=dict(arrowstyle="->", color="#DC2626"),
        fontsize=7.8,
        fontweight="bold",
        color="#991B1B",
    )
    ax.set_title("A. Class II Exact IC50 Radioactivity Error (log10 nM RMSE ↓)")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("RMSE in log10(nM) (lower is better)")
    ax.set_ylim(0.65, 2.05)
    ax.legend(ncol=4, fontsize=7.8)

    # Panel B: Class II Binding Breakdown (from forensics_bootstrap_T1_T4.json)
    ax = axes[0, 1]
    ic_det = foren_t.get("ic50_detailed_500nM") or {}
    show_k = [k for k in ("B1", "R4", "R5", "P1", "P3", "T1", "T2", "T3", "T4") if k in ic_det]
    x = np.arange(len(show_k))
    w = 0.25
    all_rho = [ic_det[k]["II"]["spearman"] for k in show_k]
    pure_rho = [ic_det[k]["II"].get("pure_binding_spearman", float("nan")) for k in show_k]
    delta_rho = [ic_det[k]["II"].get("cross_allele_delta_spearman", float("nan")) for k in show_k]
    ax.bar(x - w, all_rho, width=w, color="#2563EB", label="IC50 II Spearman (assay readout)")
    ax.bar(x, pure_rho, width=w, color="#059669", label="Pure Binding Kd Spearman (zero offset)")
    ax.bar(x + w, delta_rho, width=w, color="#DC2626", label="Same-Peptide Cross-Allele Δ Spearman")
    for xi, a_v, d_v in zip(x, all_rho, delta_rho):
        ax.text(xi - w, a_v + 0.012, f"{a_v:.2f}", ha="center", va="bottom", fontsize=6.7)
        if math.isfinite(d_v):
            ax.text(
                xi + w,
                d_v + 0.012,
                f"{d_v:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.7,
                fontweight="bold",
                color="#991B1B",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(show_k, fontweight="bold")
    ax.set_ylim(0.25, 0.72)
    ax.set_ylabel("Spearman ρ (Held-Out VAL, n=1,170)")
    ax.set_title("B. Class II Binding: Overall vs Pure Binding vs Cross-Allele Δρ")
    ax.legend(loc="upper right", fontsize=7.5)

    # Panel C: Class II Stability (Half-Life II, n=28) Trajectory
    ax = axes[1, 0]
    ax.axhline(0.0, color="#111827", ls="-", lw=0.9, alpha=0.6)
    for aid, col, ls, mk in [
        ("T1", "#64748B", "-", "o"),
        ("T2", "#D97706", "-", "v"),
        ("T3", "#0284C7", "-", "s"),
        ("T4", "#DC2626", "-", "D"),
        ("P3", "#059669", "--", "^"),
        ("R5", "#16A34A", ":", "o"),
    ]:
        if aid not in arms:
            continue
        tr = arms[aid]["traj"]
        ax.plot(
            [r["step"] for r in tr],
            [r["hl_ii"] for r in tr],
            color=col,
            ls=ls,
            marker=mk,
            lw=2.0,
            ms=4.5,
            label=aid,
        )
    ax.annotate(
        "T3 @2500: +0.415 (r=0.49)\n(Consistently positive!)",
        xy=(2500, 0.415),
        xytext=(1550, 0.50),
        arrowprops=dict(arrowstyle="->", color="#0284C7"),
        fontsize=7.8,
        fontweight="bold",
        color="#0369A1",
    )
    ax.set_title("C. Class II Stability Trajectory: Half-Life (II, Fluorescence, n=28)")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Spearman ρ (Class II Half-Life, n=28)")
    ax.set_ylim(-0.62, 0.68)
    ax.legend(ncol=3, loc="lower left", fontsize=7.8)

    # Panel D: 1:999 Deep Presentation Enrichment (Class I vs Class II)
    ax = axes[1, 1]
    arms_999 = [
        k
        for k in (
            "B1",
            "B2",
            "V9_C",
            "F5",
            "R4",
            "R5",
            "R6",
            "R7",
            "P1",
            "P2",
            "P3",
            "P4",
            "T1",
            "T2",
            "T3",
            "T4",
        )
        if k in arms and math.isfinite(arms[k]["final"]["p1_999"])
    ]
    x9 = np.arange(len(arms_999))
    w9 = 0.38
    y1 = [arms[k]["final"]["p1_999"] for k in arms_999]
    y2 = [arms[k]["final"]["p2_999"] for k in arms_999]
    ax.bar(x9 - w9 / 2, y1, width=w9, color="#2563EB", label="Class I 1:999 PPV (% MHCflurry_Pres)")
    ax.bar(
        x9 + w9 / 2,
        y2,
        width=w9,
        color="#F97316",
        label="Class II 1:999 PPV (% NetMHCIIpan_4.3_EL)",
    )
    ax.axhline(100.0, color="#111827", ls="--", lw=1.0, alpha=0.7)
    ax.set_xticks(x9)
    ax.set_xticklabels(arms_999, rotation=35, ha="right", fontweight="bold")
    ax.set_ylim(25, 130)
    ax.set_ylabel("% External SoTA (1:999 Deep Decoy Suite)")
    ax.set_title("D. 1:999 Deep Proteome-Decoy Presentation Enrichment")
    ax.legend(loc="upper right", fontsize=7.8)

    _save_fig(fig, pdf, "fig4_ic50ii_and_stability_deep_dive")


# ---------------------------------------------------------------------------
# Page 5: MHC Groove Tiers & Cross-Species Generalization
# ---------------------------------------------------------------------------
def plot_page5_groove_tiers_and_xsp(arms: dict[str, dict[str, Any]], pdf: PdfPages) -> None:
    fig = plt.figure(figsize=(15.5, 9.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    fig.suptitle(
        "Page 5 — MHC Groove Representations (46 → 72 → 87 → 87+13 Rim → 100 → 193) & Cross-Species Generalization",
        fontsize=12.2,
        fontweight="bold",
    )

    # Panel A: Controlled Groove Tier Comparison
    ax = fig.add_subplot(gs[0, 0])
    tier_arms = [
        ("A10\npocket46", "A10"),
        ("F1\ncore72", "F1"),
        ("R5\ncore72*", "R5"),
        ("R6\ngroove87", "R6"),
        ("R7\n87+13", "R7"),
        ("P3\n87+13*", "P3"),
        ("P4\nlean87+13", "P4"),
        ("F0\nsurf100", "F0"),
        ("A9\nfull193", "A9"),
    ]
    tier_arms = [(lab, k) for lab, k in tier_arms if k in arms]
    x = np.arange(len(tier_arms))
    w = 0.20
    metrics_t = [
        ("ic50_i", "IC50 I (%)", "#2563EB"),
        ("ic50_ii", "IC50 II (%)", "#DC2626"),
        ("p2_99", "1:99 II (%)", "#059669"),
        ("cd8", "CD8+ (%)", "#D97706"),
    ]
    for j, (mk, mlab, col) in enumerate(metrics_t):
        ys = [arms[k]["final"][mk] for _, k in tier_arms]
        ax.bar(x + (j - 1.5) * w, ys, width=w, color=col, label=mlab)
    ax.axhline(100.0, color="#111827", ls="--", lw=0.9, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([lab for lab, _ in tier_arms], fontsize=7.6)
    ax.set_ylim(42, 115)
    ax.set_ylabel("% External SoTA")
    ax.set_title("A. MHC Groove Tier Ablations (*R5/P3 include Boltzmann+Nested-KL)")
    ax.legend(ncol=4, loc="upper center", fontsize=7.5)

    # Panel B: Zero-Shot Chicken Class II Trajectory (0 training overlap rows!)
    ax = fig.add_subplot(gs[0, 1])
    for aid, col, ls, mk in [
        ("T1", "#64748B", "-", "o"),
        ("T2", "#D97706", "-", "v"),
        ("T3", "#0284C7", "-", "s"),
        ("T4", "#DC2626", "-", "D"),
        ("P3", "#059669", "--", "^"),
        ("R7", "#10B981", ":", "o"),
        ("R4", "#9333EA", "-.", "*"),
    ]:
        if aid not in arms:
            continue
        tr = arms[aid]["traj"]
        ax.plot(
            [r["step"] for r in tr],
            [r["xsp_chicken"] for r in tr],
            color=col,
            ls=ls,
            marker=mk,
            lw=2.1,
            ms=4.5,
            label=aid,
        )
    ax.annotate(
        "T1 @3000: 0.988 AUROC\nT3 @3000: 0.985 (0.750 PPV!)",
        xy=(3000, 0.985),
        xytext=(1650, 0.82),
        arrowprops=dict(arrowstyle="->", color="#0284C7", lw=1.2),
        fontsize=7.8,
        fontweight="bold",
        color="#0F172A",
    )
    ax.annotate(
        "R4 (distilled EL)\nMammalian bias drop!",
        xy=(1500, arms["R4"]["final"]["xsp_chicken"]),
        xytext=(650, 0.69),
        arrowprops=dict(arrowstyle="->", color="#9333EA"),
        fontsize=7.6,
        fontweight="bold",
        color="#7E22CE",
    )
    ax.set_title("B. Zero-Shot Avian Class II (Chicken BLB*02:01, 0 Training Overlap)")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Presentation AUROC (n=4,000, 200 pos)")
    ax.set_ylim(0.64, 1.01)
    ax.legend(ncol=4, loc="lower right", fontsize=7.6)

    # Panel C: All 3 Cross-Species Holdouts (Cattle, Zero-Shot Chicken, Pig)
    ax = fig.add_subplot(gs[1, 0])
    x_arms = [
        k
        for k in ("F0", "F1", "R4", "R5", "R6", "R7", "P1", "P3", "P4", "T1", "T2", "T3", "T4")
        if k in arms and math.isfinite(arms[k]["final"]["xsp_macro"])
    ]
    xx = np.arange(len(x_arms))
    wx = 0.26
    ax.bar(
        xx - wx,
        [arms[k]["final"]["xsp_cattle"] for k in x_arms],
        width=wx,
        color="#0284C7",
        label="Cattle BoLA-6*013:01 (I)",
    )
    ax.bar(
        xx,
        [arms[k]["final"]["xsp_chicken"] for k in x_arms],
        width=wx,
        color="#DC2626",
        label="Zero-Shot Chicken BLB (II)",
    )
    ax.bar(
        xx + wx,
        [arms[k]["final"]["xsp_pig"] for k in x_arms],
        width=wx,
        color="#059669",
        label="Pig SLA-1*04:01 (I)",
    )
    ax.set_xticks(xx)
    ax.set_xticklabels(x_arms, fontweight="bold")
    ax.set_ylim(0.62, 1.02)
    ax.set_ylabel("Presentation AUROC")
    ax.set_title("C. Non-Human Vertebrate Cross-Species Generalization")
    ax.legend(loc="lower left", fontsize=7.6)

    # Panel D: Zero-Shot Chicken Physics vs Presentation vs Top-200 PPV
    ax = fig.add_subplot(gs[1, 1])
    c_arms = [k for k in ("R4", "R5", "R7", "P1", "P3", "P4", "T1", "T2", "T3", "T4") if k in arms]
    xc = np.arange(len(c_arms))
    wc = 0.26
    ax.bar(
        xc - wc,
        [arms[k]["final"]["xsp_chicken_phys"] for k in c_arms],
        width=wc,
        color="#60A5FA",
        label="Binding Physics AUROC",
    )
    ax.bar(
        xc,
        [arms[k]["final"]["xsp_chicken"] for k in c_arms],
        width=wc,
        color="#1D4ED8",
        label="Presentation AUROC",
    )
    ax.bar(
        xc + wc,
        [arms[k]["final"]["xsp_chicken_ppv"] for k in c_arms],
        width=wc,
        color="#F59E0B",
        label="Presentation Top-200 PPV",
    )
    for xi, k in enumerate(c_arms):
        pv = arms[k]["final"]["xsp_chicken_ppv"]
        if math.isfinite(pv):
            ax.text(
                xi + wc,
                pv + 0.015,
                f"{pv:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
                fontweight="bold",
            )
    ax.set_xticks(xc)
    ax.set_xticklabels(c_arms, fontweight="bold")
    ax.set_ylim(0.15, 1.05)
    ax.set_ylabel("Score on Chicken BLB*02:01 (0 Overlap)")
    ax.set_title("D. Zero-Shot Avian Decomposition: Binding Physics → Presentation & PPV")
    ax.legend(loc="lower right", fontsize=7.6)

    _save_fig(fig, pdf, "fig5_groove_tiers_and_cross_species")


# ---------------------------------------------------------------------------
# Page 6: Binding Register Accuracy, Groove Closure Physics & κ_n Forensics
# ---------------------------------------------------------------------------
def plot_page6_registers_and_groove_physics(
    arms: dict[str, dict[str, Any]],
    reg_all: dict[str, Any],
    foren_t: dict[str, Any],
    pdf: PdfPages,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.6), constrained_layout=True)
    fig.suptitle(
        "Page 6 — Class II Binding Register Accuracy, Sequence-Only Groove Closure & Late-Stage κ_n Forensics",
        fontsize=12.2,
        fontweight="bold",
    )

    # Panel A: PDB Crystal & Unseen VAL Register Accuracy across R0-R7, P1-P4, T1-T4
    ax = axes[0, 0]
    order_reg = [
        ("R2", "R2_nested_reg_kl"),
        ("R4*", "R4_distill"),
        ("R5", "R5_synth_R1R2"),
        ("R6", "R6_bg87"),
        ("R7", "R7_bg87_q5rim13"),
        ("P1", "P1_em_boltz_core72"),
        ("P2", "P2_em_boltz_pinned_ent"),
        ("P3", "P3_em_boltz_bg87_rim13"),
        ("P4", "P4_lean_encoder_bg87"),
        ("T1", "T1_core72_3k"),
        ("T2", "T2_bg87_rim13_3k"),
        ("T3", "T3_ic50ii_gradflow_3k"),
        ("T4", "T4_open_physics_3k"),
    ]
    present = [(short, k) for short, k in order_reg if k in reg_all]
    x = np.arange(len(present))
    w = 0.21
    pdb_orig = [100.0 * reg_all[k]["pdb"]["orig"]["top1_exact"] for _, k in present]
    pdb_5n = [100.0 * reg_all[k]["pdb"]["+5rand_N"]["top1_exact"] for _, k in present]
    val_ex = [
        100.0 * reg_all[k]["val_vs_netmhciipan"]["agree_exact"]
        if "val_vs_netmhciipan" in reg_all[k]
        else float("nan")
        for _, k in present
    ]
    val_dr3 = [
        100.0 * reg_all[k]["val_vs_netmhciipan"]["by_locus"]["DRB345"]["agree"]
        if "val_vs_netmhciipan" in reg_all[k]
        else float("nan")
        for _, k in present
    ]
    ax.bar(x - 1.5 * w, pdb_orig, width=w, color="#1D4ED8", label="PDB Crystal Exact (n=151)")
    ax.bar(x - 0.5 * w, pdb_5n, width=w, color="#60A5FA", label="PDB +5N Random Flank")
    ax.bar(x + 0.5 * w, val_ex, width=w, color="#059669", label="Unseen VAL Exact (n=244)")
    ax.bar(x + 1.5 * w, val_dr3, width=w, color="#F59E0B", label="Unseen DRB3/4/5 Locus")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [s for s, _ in present], rotation=30, ha="right", fontsize=7.8, fontweight="bold"
    )
    ax.set_ylim(60, 105)
    ax.set_ylabel("Exact 9-mer Register Match (%)")
    ax.set_title("A. Binding Register Accuracy Across Waves 9–11 (*R4 = distilled)")
    ax.legend(ncol=2, loc="lower left", fontsize=7.4)

    # Panel B: Register Entropy H/Hmax vs Top-1 Confidence vs VAL Agreement
    ax = axes[0, 1]
    pts = [
        (short, reg_all[k]["val_vs_netmhciipan"])
        for short, k in present
        if "val_vs_netmhciipan" in reg_all[k]
    ]
    nudges = {
        "P3": (-20, -11),
        "R2": (5, -10),
        "R7": (-18, -11),
        "R5": (5, 4),
        "R6": (-18, 4),
        "P1": (-16, 4),
        "T1": (6, 3),
        "P4": (-18, 4),
        "R4*": (6, -3),
    }
    for short, vd in pts:
        h = vd["mean_norm_entropy"]
        ag = 100.0 * vd["agree_exact"]
        p1 = vd["mean_top1_p"]
        col = (
            "#9333EA"
            if short == "R4*"
            else (
                "#DC2626"
                if short.startswith("T")
                else ("#0284C7" if short.startswith("P") else "#059669")
            )
        )
        ax.scatter(h, ag, s=160 * p1, color=col, edgecolor="#0F172A", linewidth=0.8, zorder=4)
        dx, dy = nudges.get(short, (5, 3))
        ax.annotate(
            short,
            (h, ag),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.6,
            fontweight="bold",
            color=col,
        )
    ax.set_xlabel("Mean Normalized Register Entropy H / H_max (lower = sharper)")
    ax.set_ylabel("Unseen VAL Register Agreement (%)")
    ax.set_ylim(75, 98)
    ax.set_title("B. Register Sharpness vs Unseen Accuracy (bubble size = top-1 prob)")

    # Panel C: Smoking Gun — HLA-A*02:01 kappa_n Drift Across Steps (log scale!)
    ax = axes[1, 0]
    for aid, col, ls, mk in [
        ("T1", "#64748B", "-", "o"),
        ("T2", "#D97706", "-", "v"),
        ("T3", "#0284C7", "-", "s"),
        ("T4", "#DC2626", "-", "D"),
        ("P1", "#10B981", "--", "^"),
        ("P3", "#059669", "--", "P"),
    ]:
        if aid not in arms:
            continue
        tr = arms[aid]["traj"]
        xs = [r["step"] for r in tr if math.isfinite(r["a02_kappa"])]
        ys = [max(1e-3, r["a02_kappa"]) for r in tr if math.isfinite(r["a02_kappa"])]
        ax.plot(xs, ys, color=col, ls=ls, marker=mk, lw=2.1, ms=4.8, label=aid)
    ax.axhspan(10.0, 40.0, color="#DCFCE7", alpha=0.5, label="Healthy closed-groove band (κ=10–40)")
    ax.set_yscale("log")
    ax.set_ylim(5e-4, 1200)
    ax.set_xlabel("Training Step")
    ax.set_ylabel("HLA-A*02:01 Closure Barrier κ_n (log scale)")
    ax.set_title("C. Forensics Smoking Gun: Detached-Geom κ_n Runaway (T1/T3/T4) & Collapse (T2)")
    ax.legend(ncol=3, loc="lower left", fontsize=7.4)

    # Panel D: Sequence-Only Groove Openness & Probe Overhang (Class I vs Class II)
    ax = axes[1, 1]
    pf = foren_t.get("parameter_forensics") or {}
    models_pf = [k for k in ("P1", "P3", "T1", "T2", "T3", "T4") if k in pf]
    xm = np.arange(len(models_pf))
    wm = 0.25
    c1_open = [
        float(np.mean([p["open_p"] for p in pf[k]["probes"] if p["cls"] == "I"])) for k in models_pf
    ]
    c2_open = [
        float(np.mean([p["open_p"] for p in pf[k]["probes"] if p["cls"] == "II"]))
        for k in models_pf
    ]
    a2_pfr = [arms[k]["final"]["a02_pfr"] for k in models_pf]
    ax.bar(xm - wm, c1_open, width=wm, color="#2563EB", label="Class I Mean open_p (target 0.00)")
    ax.bar(xm, c2_open, width=wm, color="#DC2626", label="Class II Mean open_p (target 1.00)")
    ax.bar(
        xm + wm, a2_pfr, width=wm, color="#F59E0B", label="HLA-A*02:01 Overhang (aa, target 0.00)"
    )
    for xi, o1, o2, pfr in zip(xm, c1_open, c2_open, a2_pfr):
        ax.text(xi - wm, o1 + 0.02, f"{o1:.2f}", ha="center", fontsize=7.0)
        ax.text(xi, o2 + 0.02, f"{o2:.2f}", ha="center", fontsize=7.0)
        if math.isfinite(pfr):
            ax.text(xi + wm, pfr + 0.02, f"{pfr:.2f}", ha="center", fontsize=7.0)
    ax.set_xticks(xm)
    ax.set_xticklabels(models_pf, fontweight="bold")
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Probability / Overhang (aa)")
    ax.set_title("D. Pure Sequence-Only Class I vs Class II Closure Audit (Zero Class Labels)")
    ax.legend(loc="center right", fontsize=7.5)

    _save_fig(fig, pdf, "fig6_binding_registers_and_groove_physics")


# ---------------------------------------------------------------------------
# Page 7: MS Physics (RT & IM), T-Cell Recognition Families & H100! Speedup
# ---------------------------------------------------------------------------
def plot_page7_ms_tcell_and_efficiency(arms: dict[str, dict[str, Any]], pdf: PdfPages) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.6), constrained_layout=True)
    fig.suptitle(
        "Page 7 — Mass Spec Physics (Unseen RT & Ion Mobility RMSE), T-Cell Assay Families & H100! Throughput Speedup",
        fontsize=12.2,
        fontweight="bold",
    )

    # Panel A: Ion Mobility 1/K0 RMSE Trajectory
    ax = axes[0, 0]
    for aid, col, ls, mk in [
        ("T1", "#64748B", "-", "o"),
        ("T2", "#D97706", "-", "v"),
        ("T3", "#0284C7", "-", "s"),
        ("T4", "#DC2626", "-", "D"),
        ("P3", "#059669", "--", "^"),
        ("R6", "#16A34A", ":", "o"),
    ]:
        if aid not in arms:
            continue
        tr = arms[aid]["traj"]
        ax.plot(
            [r["step"] for r in tr],
            [r["im_rmse"] for r in tr],
            color=col,
            ls=ls,
            marker=mk,
            lw=2.0,
            ms=4.5,
            label=aid,
        )
    ax.annotate(
        "T3 @3000: 0.0226 1/K0\n(All-time IM RMSE record!)",
        xy=(3000, 0.0226),
        xytext=(1750, 0.036),
        arrowprops=dict(arrowstyle="->", color="#0284C7"),
        fontsize=7.8,
        fontweight="bold",
        color="#0369A1",
    )
    ax.set_title("A. Ion Mobility Physical Error Trajectory (1/K0 RMSE ↓)")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Validation RMSE (1/K0, lower is better)")
    ax.set_ylim(0.019, 0.098)
    ax.legend(ncol=3, loc="upper right", fontsize=7.8)

    # Panel B: T-Cell Recognition Breakdown Across All 7 Assay Families
    ax = axes[0, 1]
    tc_arms = [k for k in ("R5", "R7", "P3", "P4", "T1", "T3", "T4") if k in arms]
    fams = [
        ("cd8_multimer", "CD8+\nMultimer"),
        ("cd8_soluble", "CD8+\nSoluble"),
        ("cd8_cyto", "CD8+\nCytokine"),
        ("cd8_act", "CD8+\nActiv."),
        ("cd4_multimer", "CD4+\nMultimer"),
        ("cd4_soluble", "CD4+\nSoluble"),
        ("cd4_act", "CD4+\nActiv."),
    ]
    xf = np.arange(len(fams))
    wf = 0.82 / len(tc_arms)
    tc_cols = ["#16A34A", "#10B981", "#0284C7", "#94A3B8", "#64748B", "#F97316", "#DC2626"]
    for j, (aid, col) in enumerate(zip(tc_arms, tc_cols)):
        ys = [arms[aid]["final"].get(fk, float("nan")) for fk, _ in fams]
        ax.bar(xf + (j - (len(tc_arms) - 1) / 2.0) * wf, ys, width=wf * 0.92, color=col, label=aid)
    ax.set_xticks(xf)
    ax.set_xticklabels([fl for _, fl in fams], fontsize=8.0, fontweight="bold")
    ax.set_ylim(0.45, 0.84)
    ax.set_ylabel("Held-Out Validation AUROC")
    ax.set_title("B. T-Cell Recognition Per-Family Breakdown (CD8+ & CD4+)")
    ax.legend(ncol=4, loc="upper right", fontsize=7.5)

    # Panel C: Engineering Speedup — Median s/step on Modal H100! (Before vs After 192d541f)
    ax = axes[1, 0]
    spd_arms = [
        k
        for k in ("R5", "R6", "R7", "P1", "P2", "P3", "P4", "T1", "T2", "T3", "T4")
        if k in arms and math.isfinite(arms[k]["med_sps"])
    ]
    xs = np.arange(len(spd_arms))
    ys = [arms[k]["med_sps"] for k in spd_arms]
    scols = ["#94A3B8" if k.startswith(("R", "P")) else "#059669" for k in spd_arms]
    bs = ax.bar(xs, ys, color=scols, edgecolor="#0F172A", linewidth=0.5)
    for b, v in zip(bs, ys):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            v + 0.25,
            f"{v:.1f}s",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
        )
    ax.set_xticks(xs)
    ax.set_xticklabels(spd_arms, fontweight="bold")
    ax.set_ylim(0, max(ys) * 1.22 if ys else 16)
    ax.set_ylabel("Median Seconds / Step (Modal H100!)")
    ax.set_title("C. Modal H100! Engine Speedup: Pre-Opt (R/P) vs Vectorized Polyallelic (T1–T4)")
    ax.legend(
        handles=[
            mpatches.Patch(color="#94A3B8", label="Pre-optimization (P1–P4: 9–12 s/step)"),
            mpatches.Patch(
                color="#059669", label="Post-192d541f (T1–T4: 4.6–6.5 s/step, 1 micro-batch)"
            ),
        ],
        loc="upper right",
        fontsize=7.6,
    )

    # Panel D: Compute Pareto — Mean % SoTA (6) vs Total Training Steps (Pure vs Distilled vs Warm-Start)
    ax = axes[1, 1]
    pareto_arms = [
        k
        for k in (
            "A6",
            "V9_C",
            "F1",
            "F5",
            "D1",
            "R0",
            "R1",
            "R2",
            "R4",
            "R5",
            "R6",
            "R7",
            "P1",
            "P2",
            "P3",
            "P4",
            "T1",
            "T2",
            "T3",
            "T4",
        )
        if k in arms
    ]
    for k in pareto_arms:
        st = arms[k]["final"]["step"]
        m6 = arms[k]["final"]["mean6"]
        ic2 = arms[k]["final"]["ic50_ii"]
        tr = arms[k]["track"]
        col = (
            "#9333EA"
            if tr == "distill"
            else (
                "#DC2626"
                if k.startswith("T")
                else (
                    "#0284C7"
                    if k.startswith("P")
                    else ("#059669" if k.startswith("R") else "#64748B")
                )
            )
        )
        ax.scatter(
            ic2,
            m6,
            s=75 + 0.03 * st,
            color=col,
            edgecolor="#0F172A",
            linewidth=0.7,
            alpha=0.9,
            zorder=4,
        )
        dx, dy = (4, 3)
        if k in ("P1", "R6", "R7"):
            dy = -9
        ax.annotate(
            k,
            (ic2, m6),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.6,
            fontweight="bold",
            color=col,
        )
    if "B1" in arms:
        ax.scatter(
            arms["B1"]["final"]["ic50_ii"],
            arms["B1"]["final"]["mean6"],
            s=140,
            marker="s",
            color="#334155",
            edgecolor="#0F172A",
            label="B1 (Track 1 warm-start)",
        )
        ax.annotate(
            "B1 (T1)",
            (arms["B1"]["final"]["ic50_ii"], arms["B1"]["final"]["mean6"]),
            xytext=(-36, -12),
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold",
            color="#334155",
        )
    ax.set_xlabel("Class II Exact IC50 (% SoTA)")
    ax.set_ylabel("Mean % SoTA (6 Matched Tasks)")
    ax.set_title("D. Pareto Frontier: Overall Multi-Task Accuracy vs Class II Binding")
    ax.set_xlim(49, 83)
    ax.set_ylim(72, 100)

    _save_fig(fig, pdf, "fig7_ms_physics_tcell_and_efficiency")


# ---------------------------------------------------------------------------
# Page 8: 4,000-Resample Paired Bootstrap 95% Confidence Interval Forest Plot
# ---------------------------------------------------------------------------
def plot_page8_paired_bootstraps(
    foren_p: dict[str, Any],
    foren_t: dict[str, Any],
    pdf: PdfPages,
) -> None:
    bp = foren_p.get("paired_bootstrap_4000") or {}
    bt = foren_t.get("paired_bootstrap_4000") or {}

    # Ordered single-factor and synthesis comparisons
    rows: list[tuple[str, dict[str, Any], str]] = []
    specs = [
        ("P3 − P1 (87+13 vs 72, EM)", bp.get("P3_minus_P1"), "#0284C7"),
        ("P3 − R7 (EM vs Nested-KL)", bp.get("P3_minus_R7"), "#0284C7"),
        ("P2 − P1 (Pinned Entropy)", bp.get("P2_minus_P1"), "#64748B"),
        ("P4 − P3 (Lean vs Full Enc)", bp.get("P4_minus_P3"), "#94A3B8"),
        ("T2 − T1 (87+13 vs 72, 3k)", bt.get("T2_minus_T1"), "#D97706"),
        ("T3 − T2 (+IC50-II GradFlow)", bt.get("T3_minus_T2"), "#0284C7"),
        ("T4 − T3 (+Open Physics)", bt.get("T4_minus_T3"), "#DC2626"),
        ("T4 − T1 (Full Synth vs Base)", bt.get("T4_minus_T1"), "#DC2626"),
        ("T4 − P3 (3k Open vs 1.5k EM)", bt.get("T4_minus_P3"), "#7C3AED"),
        ("T4 − R5 (3k Open vs 1.5k R5)", bt.get("T4_minus_R5"), "#7C3AED"),
        ("T4 − R4 (Pure 3k vs Distill)", bt.get("T4_minus_R4"), "#9333EA"),
        ("T4 − B1 (Pure 3k vs T1 Warm)", bt.get("T4_minus_B1"), "#334155"),
    ]
    for lab, d, col in specs:
        if d:
            rows.append((lab, d, col))

    fig, axes = plt.subplots(1, 4, figsize=(16.0, 8.2), sharey=True, constrained_layout=True)
    fig.suptitle(
        "Page 8 — 4,000-Resample Paired Bootstrap 95% Confidence Intervals (All Causal Ablations & Head-to-Head Comparisons)",
        fontsize=12.0,
        fontweight="bold",
    )
    metrics_b = [
        ("ic50_I", "Δ Class I IC50 (Spearman ρ)"),
        ("ic50_II", "Δ Class II IC50 (Spearman ρ)"),
        ("ppv_1to99_I", "Δ Class I 1:99 PPV"),
        ("ppv_1to99_II", "Δ Class II 1:99 PPV"),
    ]
    ys = np.arange(len(rows))[::-1]
    for ax, (mk, title) in zip(axes, metrics_b):
        ax.axvline(0.0, color="#111827", ls="--", lw=1.1, alpha=0.8)
        for y_pos, (_, d, _col) in zip(ys, rows):
            if mk not in d:
                continue
            item = d[mk]
            delta = item["delta"]
            lo, hi = item["ci95"]
            pval = item["p_two_sided"]
            sig = "***" if pval < 0.001 else ("**" if pval < 0.01 else ("*" if pval < 0.05 else ""))
            c_use = "#16A34A" if (lo > 0) else ("#DC2626" if (hi < 0) else "#64748B")
            ax.errorbar(
                delta,
                y_pos,
                xerr=[[delta - lo], [hi - delta]],
                fmt="o",
                color=c_use,
                ecolor=c_use,
                elinewidth=2.0,
                capsize=3.5,
                ms=5.5,
                zorder=4,
            )
            ax.text(
                hi + 0.005,
                y_pos,
                f"{delta:+.3f}{sig}",
                va="center",
                ha="left",
                fontsize=7.2,
                fontweight="bold" if sig else "normal",
                color=c_use,
            )
        ax.set_title(title)
        ax.set_xlabel("Paired Difference (95% CI)")
        # Expand xlim slightly right for text labels
        lo_x, hi_x = ax.get_xlim()
        span = hi_x - lo_x
        ax.set_xlim(lo_x - 0.05 * span, hi_x + 0.28 * span)

    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([r[0] for r in rows], fontsize=8.4, fontweight="bold")
    fig.text(
        0.5,
        -0.02,
        "Green = statistically significant positive gain (95% CI > 0); Red = significant drop (95% CI < 0); Gray = CI spans 0.  * p<0.05, ** p<0.01, *** p<0.001.",
        ha="center",
        fontsize=8.3,
        color="#334155",
    )
    _save_fig(fig, pdf, "fig8_paired_bootstrap_forest_and_synthesis")


def main() -> None:
    _setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    arms = load_all_arms()
    print(f"Loaded {len(arms)} campaign arms from {EXP_DIR}")

    reg_all: dict[str, Any] = {}
    for rp in (
        EXP_DIR
        / "2026-12-23_1305_antigravity_v9-register-gradients-and-distill-screen/results/register_accuracy_R0_R7.json",
        EXP_DIR
        / "2026-12-23_2000_antigravity_v9-pure-em-register-and-lean-encoder/results/register_accuracy_P1_P4.json",
        EXP_DIR
        / "2026-12-24_0105_antigravity_v9-tier2-3k-pure-ic50ii-and-open-physics/results/register_accuracy_T1_T4.json",
    ):
        if rp.is_file():
            reg_all.update(json.loads(rp.read_text(encoding="utf-8")))

    foren_p_p = (
        EXP_DIR
        / "2026-12-23_2000_antigravity_v9-pure-em-register-and-lean-encoder/results/forensics_bootstrap_P1_P4.json"
    )
    foren_t_p = (
        EXP_DIR
        / "2026-12-24_0105_antigravity_v9-tier2-3k-pure-ic50ii-and-open-physics/results/forensics_bootstrap_T1_T4.json"
    )
    foren_p = json.loads(foren_p_p.read_text(encoding="utf-8")) if foren_p_p.is_file() else {}
    foren_t = json.loads(foren_t_p.read_text(encoding="utf-8")) if foren_t_p.is_file() else {}

    with PdfPages(OUT_PDF) as pdf:
        plot_page1_campaign_evolution(arms, pdf)
        plot_page2_learning_curves(arms, pdf)
        plot_page3_master_heatmap(arms, pdf)
        plot_page4_ic50ii_and_stability(arms, foren_t, pdf)
        plot_page5_groove_tiers_and_xsp(arms, pdf)
        plot_page6_registers_and_groove_physics(arms, reg_all, foren_t, pdf)
        plot_page7_ms_tcell_and_efficiency(arms, pdf)
        plot_page8_paired_bootstraps(foren_p, foren_t, pdf)

    print(f"Wrote 8 PNGs to {OUT_DIR} and compiled PDF to {OUT_PDF}")


if __name__ == "__main__":
    main()
