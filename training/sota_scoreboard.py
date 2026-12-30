"""Task-specific external references, cross-stage interference, and causality audit.

Provides ONE single source of truth across every Presto V8 trainer, micro-benchmark, and
multi-seed ensemble evaluator for:
  1. Selected external baselines for binding, presentation, CD8+ and half-life.
  2. Percentages relative to these references, with raw CD4+ AUROC reported separately.
  3. Cross-stage interference drift detection (tracking peak-so-far vs. current across every
     upstream stage output: MS physics, DIA/DDA, binding/stability, presentation, and T-cell).
  4. Biological plausibility & causal mechanism pass/fail scorecard (pure sequence-only class
     invariance, CRISPR KO counterfactuals, TEIPP TAP-independence, Q4 Cys double dissociation,
     groove geometry PFR separation, and T-cell functional assay separation).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

#: Held-out VAL only. See experiments/2026-12-18_0710_codex_presto-recovery-controls
#: for the external score replay. Macro AUROC averages four CD8+ or three CD4+
#: assay families. Pooled AUROC includes all rows and has a different reference.
CANONICAL_EXTERNAL_SOTA: dict[str, dict[str, Any]] = {
    "ppv_1to99_I_pres": {
        "label": "MHC-I 1:99 Pres",
        "group": "mhc_i",
        "tool": "BigMHC_EL",
        "score": 0.5550,
        "alt_tool": "NetMHCpan_4.2_EL",
        "alt_score": 0.5162,
    },
    "ppv_1to999_I_pres": {
        "label": "MHC-I 1:999 Pres",
        "group": "mhc_i_999",
        "tool": "MHCflurry_Pres",
        "score": 0.2321,
    },
    "ppv_1to99_II_pres": {
        "label": "MHC-II 1:99 Pres",
        "group": "mhc_ii",
        "tool": "NetMHCIIpan_4.3_EL",
        "score": 0.4333,
    },
    "ppv_1to999_II_pres": {
        "label": "MHC-II 1:999 Pres",
        "group": "mhc_ii_999",
        "tool": "NetMHCIIpan_4.3_EL",
        "score": 0.2417,
    },
    "ic50_i": {
        "label": "MHC-I Exact IC50",
        "group": "mhc_i",
        "tool": "NetMHCpan_4.2_BA",
        "score": 0.7584,
        "alt_tool": "MHCflurry_2.5_BA",
        "alt_score": 0.7794,
    },
    "ic50_ii": {
        "label": "MHC-II Exact IC50",
        "group": "mhc_ii",
        "tool": "NetMHCIIpan_4.3_BA",
        "score": 0.7779,
    },
    "hl_clean74_rho": {
        "label": "MHC-I Half-Life (within detector)",
        "group": "mhc_i",
        "tool": "NetMHCstabpan_1.0",
        "score": 0.2903,
    },
    "cd8_macro_auc": {
        "label": "CD8+ T-cell (Macro)",
        "group": "tcell",
        "tool": "BigMHC_IM",
        "score": 0.6735,
    },
    "cd8_auc": {
        "label": "CD8+ T-cell (Pooled)",
        "group": "tcell_pooled",
        "tool": "BigMHC_IM",
        "score": 0.7013,
    },
}

#: EL scores measured against other endpoints are diagnostics only.
_PRESENTATION_PROXIES = {
    "hl_clean74_rho": ("BigMHC_EL", 0.4100),
    "cd4_macro_auc": ("NetMHCIIpan_4.3_EL", 0.6454),
    "cd4_auc": ("NetMHCIIpan_4.3_EL", 0.6524),
}

#: Complete pinned external SoTA references across all 15 primary, cross-species, and MS-physics
#: held-out validation benchmarks (canonical TEST strictly sealed, test_accessed = False).
#: Cross-species & Half-Life II references directly re-verified on exact held-out splits in
#: experiments/reports/verified_external_sota_xsp_hlii_2026-12-24.json.
EXTENDED_EXTERNAL_SOTA: dict[str, dict[str, Any]] = {
    **{
        k: {"label": v["label"], "tool": v["tool"], "score": v["score"]}
        for k, v in CANONICAL_EXTERNAL_SOTA.items()
        if k != "cd8_auc"
    },
    "half_life_class_ii": {
        "label": "MHC-II Half-Life (n=28)",
        "tool": "NetMHCIIpan_4.3_BA",
        "score": 0.5413,
    },
    "cd4_macro_auc": {
        "label": "CD4+ T-cell (Macro)",
        "tool": "NetMHCIIpan_4.3_EL",
        "score": 0.6454,
    },
    "cattle_clsI_zero_flank": {
        "label": "Cattle MHC-I (BoLA-6*013:01 zf)",
        "tool": "NetMHCpan_4.2_EL",
        "score": 0.9455,
    },
    "chicken_clsII_zero_flank": {
        "label": "Zero-Shot Chicken MHC-II (BLB*02:01 zf)",
        "tool": "NetMHCIIpan_4.3_BA",
        "score": 0.6029,
    },
    "pig_clsI_zero_flank": {
        "label": "Pig 15-Allele MHC-I (SLA zf)",
        "tool": "NetMHCpan_4.2_EL",
        "score": 0.8922,
    },
    "rt_unseen_study": {
        "label": "Retention Time (unseen study)",
        "tool": "AlphaPeptDeep_1.5.1",
        "score": 0.9211,
    },
    "im_within_run": {
        "label": "Ion Mobility (within-run)",
        "tool": "AlphaPeptDeep_1.5.1",
        "score": 0.9529,
    },
}

MATCHED_6_KEYS = (
    "ppv_1to99_I_pres",
    "ppv_1to99_II_pres",
    "ic50_i",
    "ic50_ii",
    "hl_clean74_rho",
    "cd8_macro_auc",
)
HEADLINE_7_KEYS = (*MATCHED_6_KEYS, "cd4_macro_auc")

#: Upstream metrics tracked for cross-stage interference across progressive stages.
INTERFERENCE_TRACKED_KEYS: tuple[tuple[str, str], ...] = (
    ("wave10_probes.ms1_val_intensity_spearman", "ms1_val"),
    ("wave11_probes.rt_val_within_run_spearman", "rt_val"),
    ("wave11_probes.im_val_within_run_spearman", "im_val"),
    ("wave11_probes.paired_dia_vs_dda_val_spearman", "dia_dda_val"),
    ("ic50_i", "ic50_i"),
    ("ic50_ii", "ic50_ii"),
    ("hl_clean74_rho", "hl74"),
    ("ppv_1to99_I_pres", "ppv_1to99_I"),
    ("ppv_1to99_II_pres", "ppv_1to99_II"),
    ("cd8_macro_auc", "cd8_auc"),
    ("cd4_macro_auc", "cd4_auc"),
)


def _finite(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _get_nested(rec: Mapping[str, Any], dotted_key: str) -> float | None:
    cur: Any = rec
    for part in dotted_key.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return None
        cur = cur[part]
    return _finite(cur)


def clean_hl74_correlation(isolated: Mapping[str, Mapping[str, Any]], metric: str) -> float | None:
    """Weight correlations within each detector on the canonical 74-row panel."""
    total = 0.0
    for detector, count in (("fluorescence", 39), ("radioactivity", 35)):
        entry = isolated.get(f"I__{detector}__clean", {})
        value = _finite(entry.get(metric))
        if entry.get("n") != count or value is None:
            return None
        total += count * value
    return round(total / 74, 4)


def tcell_family_macro_auc(
    isolated: Mapping[str, Mapping[str, Any]], mhc_class: str
) -> float | None:
    """Average the same assay families as the matched external validation scores."""
    families = ["pmhc_multimer", "soluble_factor_release", "activation_or_proliferation"]
    if mhc_class == "I":
        families.append("cytotoxicity")
    values = []
    for family in families:
        entry = isolated.get(f"{mhc_class}__{family}", {})
        value = _finite(entry.get("track_auroc"))
        if value is None:
            return None
        values.append(round(value, 4))
    return round(sum(values) / len(values), 4)


def compute_sota_scoreboard(val_rec: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the legacy percentage fields while reporting the selected reference by name."""
    metrics: dict[str, dict[str, Any]] = {}
    grp_pcts: dict[str, list[float]] = {"mhc_i": [], "mhc_ii": [], "tcell": []}
    percentages: dict[str, float] = {}

    for key, spec in CANONICAL_EXTERNAL_SOTA.items():
        raw = _finite(val_rec.get(key))
        if raw is None:
            continue
        ref = float(spec["score"])
        pct = round(100.0 * raw / ref, 1) if ref > 0 else None
        entry: dict[str, Any] = {
            "label": str(spec["label"]),
            "raw": round(raw, 4),
            "ref_tool": str(spec["tool"]),
            "ref_score": ref,
            "pct_of_sota": pct,
        }
        if "alt_score" in spec and float(spec["alt_score"]) > 0:
            entry["alt_tool"] = str(spec["alt_tool"])
            entry["alt_score"] = float(spec["alt_score"])
            entry["pct_of_alt"] = round(100.0 * raw / float(spec["alt_score"]), 1)
        metrics[key] = entry
        if pct is not None:
            grp = str(spec["group"])
            if grp in grp_pcts:
                grp_pcts[grp].append(pct)
            percentages[key] = pct

    for key, aggregation in (("cd4_macro_auc", "Macro"), ("cd4_auc", "Pooled")):
        raw = _finite(val_rec.get(key))
        if raw is not None:
            metrics[key] = {
                "label": f"CD4+ T-cell ({aggregation})",
                "raw": round(raw, 4),
                "ref_tool": None,
                "ref_score": None,
                "pct_of_sota": None,
            }
    for key, (tool, score) in _PRESENTATION_PROXIES.items():
        if key in metrics:
            metrics[key]["presentation_proxy"] = {"tool": tool, "score": score}

    def _mean(xs: list[float]) -> float | None:
        return round(sum(xs) / len(xs), 1) if xs else None

    def _complete_mean(keys: Sequence[str]) -> float | None:
        if not all(key in percentages for key in keys):
            return None
        return _mean([percentages[key] for key in keys])

    def _complete_min(keys: Sequence[str]) -> float | None:
        if not all(key in percentages for key in keys):
            return None
        return round(min(percentages[key] for key in keys), 1)

    mean_6 = _complete_mean(MATCHED_6_KEYS)
    xsp = val_rec.get("cross_species_val")
    xsp_zf_vals: list[float] = []
    if isinstance(xsp, Mapping):
        for cohort in xsp.values():
            if isinstance(cohort, Mapping):
                zv = _finite(cohort.get("auroc_pres_zero_flank", cohort.get("auroc_pres")))
                if zv is not None:
                    xsp_zf_vals.append(zv)
    xsp_zf_mean = round(sum(xsp_zf_vals) / len(xsp_zf_vals), 4) if xsp_zf_vals else None
    hl_ii_rho = _finite(val_rec.get("half_life_class_ii"))
    if hl_ii_rho is None and isinstance(val_rec.get("isolated_half_life"), Mapping):
        iso_hl = val_rec["isolated_half_life"]
        c2_fl = iso_hl.get("II__fluorescence__clean")
        if isinstance(c2_fl, Mapping):
            hl_ii_rho = _finite(c2_fl.get("spearman"))
    w11_raw = val_rec.get("wave11_probes")
    w11: Mapping[str, Any] = w11_raw if isinstance(w11_raw, Mapping) else {}
    ext_raw: dict[str, float | None] = {
        **{k: _finite(val_rec.get(k)) for k in CANONICAL_EXTERNAL_SOTA if k != "cd8_auc"},
        "half_life_class_ii": hl_ii_rho,
        "cd4_macro_auc": _finite(val_rec.get("cd4_macro_auc")),
        "cattle_clsI_zero_flank": (
            _finite(
                xsp["cattle_clsI_BoLA_6_013_01"].get(
                    "auroc_pres_zero_flank", xsp["cattle_clsI_BoLA_6_013_01"].get("auroc_pres")
                )
            )
            if isinstance(xsp, Mapping)
            and isinstance(xsp.get("cattle_clsI_BoLA_6_013_01"), Mapping)
            else None
        ),
        "chicken_clsII_zero_flank": (
            _finite(
                xsp["chicken_clsII_BLB_02_01"].get(
                    "auroc_pres_zero_flank", xsp["chicken_clsII_BLB_02_01"].get("auroc_pres")
                )
            )
            if isinstance(xsp, Mapping) and isinstance(xsp.get("chicken_clsII_BLB_02_01"), Mapping)
            else None
        ),
        "pig_clsI_zero_flank": (
            _finite(
                xsp["pig_clsI_SLA_1_04_01_bag15"].get(
                    "auroc_pres_zero_flank", xsp["pig_clsI_SLA_1_04_01_bag15"].get("auroc_pres")
                )
            )
            if isinstance(xsp, Mapping)
            and isinstance(xsp.get("pig_clsI_SLA_1_04_01_bag15"), Mapping)
            else None
        ),
        "rt_unseen_study": _finite(w11.get("rt_unseen_study_val_spearman")),
        "im_within_run": _finite(w11.get("im_val_within_run_spearman")),
    }
    extended_pct_sota: dict[str, dict[str, Any]] = {}
    xsp_pcts: list[float] = []
    for ek, espec in EXTENDED_EXTERNAL_SOTA.items():
        rv = ext_raw.get(ek)
        if rv is None:
            continue
        eref = float(espec["score"])
        epct = round(100.0 * rv / eref, 1) if eref > 0 else None
        extended_pct_sota[ek] = {
            "label": str(espec["label"]),
            "ref_tool": str(espec["tool"]),
            "ref_score": eref,
            "raw": round(rv, 4),
            "pct_of_sota": epct,
        }
        if epct is not None and ek in (
            "cattle_clsI_zero_flank",
            "chicken_clsII_zero_flank",
            "pig_clsI_zero_flank",
        ):
            xsp_pcts.append(epct)
    return {
        "metrics": metrics,
        "extended_pct_sota": extended_pct_sota,
        "mhc_i_avg_pct": _mean(grp_pcts["mhc_i"]),
        "mhc_ii_avg_pct": _mean(grp_pcts["mhc_ii"]),
        "tcell_avg_pct": _mean(grp_pcts["tcell"]),
        "matched_6metric_avg_pct": mean_6,
        "mean_6_pct_sota": mean_6,
        "min_6_pct_sota": _complete_min(MATCHED_6_KEYS),
        "overall_7metric_avg_pct": _complete_mean(HEADLINE_7_KEYS),
        "half_life_class_i_pct_sota": percentages.get("hl_clean74_rho"),
        "half_life_class_ii_rho": hl_ii_rho,
        "half_life_class_ii_pct_sota": (
            extended_pct_sota["half_life_class_ii"]["pct_of_sota"]
            if "half_life_class_ii" in extended_pct_sota
            else None
        ),
        "cross_species_zero_flank_mean_auroc": xsp_zf_mean,
        "cross_species_zero_flank_mean_pct_sota": _mean(xsp_pcts),
    }


def compute_stage_interference_report(
    val_history: Sequence[Mapping[str, Any]],
    *,
    drop_threshold: float = 0.03,
) -> dict[str, Any]:
    """Quantify cross-stage interference by comparing current vs. prior peak on upstream outputs."""
    if not val_history:
        return {"n_checkpoints": 0, "tracked": {}, "interference_alerts": [], "max_drop": 0.0}

    peaks: dict[str, tuple[float, int]] = {}
    tracked: dict[str, dict[str, Any]] = {}
    alerts: list[dict[str, Any]] = []
    max_drop = 0.0

    for rec in val_history[:-1]:
        step_i = int(rec.get("step", 0) or 0)
        for dotted, short_name in INTERFERENCE_TRACKED_KEYS:
            v = _get_nested(rec, dotted)
            if v is None:
                continue
            prev = peaks.get(short_name)
            if prev is None or v > prev[0]:
                peaks[short_name] = (v, step_i)

    latest = val_history[-1]
    latest_step = int(latest.get("step", 0) or 0)
    for dotted, short_name in INTERFERENCE_TRACKED_KEYS:
        cur_v = _get_nested(latest, dotted)
        if cur_v is None:
            continue
        prev = peaks.get(short_name)
        if prev is None:
            tracked[short_name] = {
                "current": round(cur_v, 4),
                "prior_peak": round(cur_v, 4),
                "peak_step": latest_step,
                "delta_vs_peak": 0.0,
            }
            continue
        peak_v, peak_step = prev
        delta = cur_v - peak_v
        tracked[short_name] = {
            "current": round(cur_v, 4),
            "prior_peak": round(peak_v, 4),
            "peak_step": peak_step,
            "delta_vs_peak": round(delta, 4),
        }
        if delta < -max_drop:
            max_drop = -delta
        if delta < -abs(float(drop_threshold)):
            alerts.append(
                {
                    "metric": short_name,
                    "prior_peak": round(peak_v, 4),
                    "peak_step": peak_step,
                    "current": round(cur_v, 4),
                    "current_step": latest_step,
                    "drop": round(delta, 4),
                }
            )

    return {
        "n_checkpoints": len(val_history),
        "latest_step": latest_step,
        "tracked": tracked,
        "interference_alerts": alerts,
        "max_drop": round(max_drop, 4),
        "non_interfering_pass": len(alerts) == 0,
    }


def compute_biological_causality_scorecard(val_rec: Mapping[str, Any]) -> dict[str, Any]:
    """Score biological plausibility & causal invariants from Gate 4 + groove geometry."""
    mech = val_rec.get("mechanistic_audit") or {}
    ko = mech.get("ko_counterfactual_probes") or {}
    tc_sep = mech.get("tcell_functional_separation") or {}
    gg = val_rec.get("groove_geometry") or {}

    checks: dict[str, dict[str, Any]] = {}

    def _add(name: str, passed: bool, value: Any, rule: str) -> None:
        checks[name] = {"pass": bool(passed), "value": value, "rule": rule}

    inv_diff = _finite(mech.get("seqonly_class_invariance_max_diff"))
    if inv_diff is not None:
        _add("seqonly_class_invariance", inv_diff < 1e-6, inv_diff, "max_diff < 1e-6")

    b2m_i = _finite(ko.get("dPres_I_B2M_KO"))
    if b2m_i is not None:
        _add("ko_cls1_b2m_collapse", b2m_i < -0.5, b2m_i, "dPres_I_B2M_KO < -0.5")

    b2m_ii = _finite(ko.get("dPres_II_B2M_KO"))
    if b2m_ii is not None:
        _add("ko_cls2_b2m_spared", b2m_ii > -0.35, b2m_ii, "dPres_II_B2M_KO > -0.35")

    tap1_c = _finite(ko.get("dPres_I_TAP1_KO_canon"))
    tap1_t = _finite(ko.get("dPres_I_TAP1_KO_teipp"))
    if tap1_c is not None:
        _add("ko_cls1_tap1_drop", tap1_c < -0.3, tap1_c, "dPres_I_TAP1_KO_canon < -0.3")
    if tap1_c is not None and tap1_t is not None:
        _add(
            "ko_teipp_tap1_independence",
            (tap1_t - tap1_c) > 0.15,
            round(tap1_t - tap1_c, 4),
            "TEIPP - canon > +0.15",
        )

    ifng_i = _finite(ko.get("dPres_I_IFNG"))
    if ifng_i is not None:
        _add("cytokine_ifng_cls1_lift", ifng_i > 0.05, ifng_i, "dPres_I_IFNG > +0.05")

    doa_ii = _finite(ko.get("dPres_II_HLADOA_KO"))
    if doa_ii is not None:
        _add("ko_cls2_hladoa_lift", doa_ii > 0.0, doa_ii, "dPres_II_HLADOA_KO > 0.0")

    cys_dd = _finite(mech.get("q4_cys_double_dissociation"))
    if cys_dd is not None:
        _add("q4_cys_alkylation_dissoc", cys_dd < -0.05, cys_dd, "unalk - alk Cys delta < -0.05")

    # Groove geometry: Class II alleles must exhibit larger PFR mass on long peptides than Class I
    c1_pfr: list[float] = []
    c2_pfr: list[float] = []
    for al, gd in gg.items():
        if not isinstance(gd, Mapping):
            continue
        npfr = _finite(gd.get("probe_n_pfr"))
        cpfr = _finite(gd.get("probe_c_pfr"))
        if npfr is None or cpfr is None:
            continue
        tot_pfr = npfr + cpfr
        al_u = str(al).upper()
        if any(tok in al_u for tok in ("DRB", "DQA", "DQB", "DPA", "DPB", "H2-IA", "H2-IE")):
            c2_pfr.append(tot_pfr)
        else:
            c1_pfr.append(tot_pfr)
    if c1_pfr and c2_pfr:
        m1 = sum(c1_pfr) / len(c1_pfr)
        m2 = sum(c2_pfr) / len(c2_pfr)
        _add(
            "groove_cls2_open_pfr_gt_cls1",
            m2 > m1 + 1.0,
            {"cls1_pfr": round(m1, 3), "cls2_pfr": round(m2, 3)},
            "cls2_pfr > cls1_pfr + 1.0",
        )

    sol_act = _finite(tc_sep.get("sol_vs_act_spearman"))
    max_tc_d = _finite(tc_sep.get("sol_vs_cyto_max_diff"))
    if sol_act is not None and max_tc_d is not None:
        _add(
            "tcell_assay_non_collapse",
            (sol_act < 0.95) and (max_tc_d > 0.01),
            {"sol_vs_act_rho": sol_act, "max_diff": max_tc_d},
            "rho < 0.95 & max_diff > 0.01",
        )

    flk = mech.get("flank_missingness_shortcut")
    if isinstance(flk, Mapping):
        flk_max = _finite(flk.get("max_abs_shift"))
        if flk_max is not None:
            _add(
                "flank_missingness_no_shortcut",
                flk_max < 0.25,
                flk_max,
                "max_abs_shift < 0.25",
            )

    n_tot = len(checks)
    n_pass = sum(1 for c in checks.values() if c["pass"])
    return {
        "passed": n_pass,
        "total": n_tot,
        "score_pct": round(100.0 * n_pass / n_tot, 1) if n_tot > 0 else None,
        "checks": checks,
    }


def format_sota_summary_line(
    scoreboard: Mapping[str, Any],
    interference: Mapping[str, Any] | None = None,
    causality: Mapping[str, Any] | None = None,
) -> str:
    """Show reference percentages and label any raw AUROCs separately."""
    m = scoreboard.get("metrics") or {}

    def _fmt(k: str, tag: str) -> str:
        e = m.get(k)
        if not e:
            return f"{tag}=n/a"
        if e.get("pct_of_sota") is None:
            return f"{tag}_AUROC={e['raw']:.4f}" if e.get("raw") is not None else f"{tag}=n/a"
        return f"{tag}={e['pct_of_sota']:.1f}%"

    parts = [
        _fmt("ppv_1to99_I_pres", "1:99_I"),
        _fmt("ppv_1to99_II_pres", "1:99_II"),
        _fmt("ic50_i", "IC50_I"),
        _fmt("ic50_ii", "IC50_II"),
        _fmt("hl_clean74_rho", "HalfLife_I"),
        _fmt("cd8_macro_auc", "CD8"),
        _fmt("cd4_macro_auc", "CD4"),
    ]

    def _group(key: str) -> str:
        value = scoreboard.get(key)
        return f"{value}%" if value is not None else "n/a"

    cls_str = (
        f"Grp[I={_group('mhc_i_avg_pct')} "
        f"II={_group('mhc_ii_avg_pct')} "
        f"Matched6={_group('matched_6metric_avg_pct')} "
        f"All7={_group('overall_7metric_avg_pct')}]"
    )
    extra = ""
    if causality and causality.get("total", 0) > 0:
        extra += f" | Causality={causality['passed']}/{causality['total']}"
    if interference and interference.get("n_checkpoints", 0) > 1:
        alerts = interference.get("interference_alerts") or []
        if alerts:
            al_s = ",".join(f"{a['metric']}({a['drop']:+.3f})" for a in alerts[:3])
            extra += f" | INTERFERENCE_ALERT[{al_s}]"
        else:
            extra += f" | Interference=OK(max_drop={interference.get('max_drop', 0.0):.3f})"
    return f"[v6-reference] {' '.join(parts)} | {cls_str}{extra}"


def compute_disjoint_sota_scoreboard(
    v_rec: Mapping[str, Any],
    pinned_sota: Mapping[str, Any],
    *,
    min_samples: int = 101,
) -> dict[str, Any]:
    """Compute ``% of SoTA`` strictly across mutually-disjoint (>100-sample) validation strata.

    Separates binding assays (by ``endpoint__mechanism__detector``) and T-cell families
    (by ``assay_family``), automatically filtering out any stratum with ``n < min_samples``
    (enforcing ``> 100`` samples/positives) into ``demoted_small_n``.
    """
    from .isolated_assay_eval import validate_headline_disjoint_panel

    panels_ref = pinned_sota.get("panels") or {}
    headline: dict[str, dict[str, Any]] = {}
    demoted_small_n: dict[str, str] = {}

    def _add_row(
        key: str,
        label: str,
        raw: float | None,
        n_samples: int,
        ref_tool: str,
        ref_score: float | None,
    ) -> None:
        if raw is None or ref_score is None or not math.isfinite(raw) or ref_score <= 0.0:
            return
        ok, reason = validate_headline_disjoint_panel(
            label,
            n_samples=n_samples,
            external_disjoint_verified=True,
            min_samples=min_samples,
        )
        if not ok:
            demoted_small_n[key] = reason
            return
        headline[key] = {
            "label": label,
            "n": int(n_samples),
            "raw": round(float(raw), 4),
            "ref_tool": ref_tool,
            "ref_score": round(float(ref_score), 4),
            "pct_of_sota": round(100.0 * float(raw) / float(ref_score), 1),
        }

    def _best_ext(panel_dict: Mapping[str, Any], metric_key: str) -> tuple[str, float | None]:
        best_t, best_v = "", None
        for tname, td in panel_dict.items():
            if not isinstance(td, Mapping):
                continue
            v = _finite(td.get(metric_key))
            if v is not None and (best_v is None or v > best_v):
                best_t, best_v = str(tname), v
        return best_t, best_v

    # 1. Disjoint Elution (SA I, MA I, SA II, MA II)
    for pk, label in (
        ("v16_disjoint_elution_i_val", "Disjoint Class I SA Elution 1:99"),
        ("v16_disjoint_multiallele_elution_i_val", "Disjoint Class I MA Elution 1:99"),
        ("v16_disjoint_elution_ii_val", "Disjoint Class II SA Elution 1:99"),
        ("v16_disjoint_multiallele_elution_ii_val", "Disjoint Class II MA Elution 1:99"),
    ):
        pv = v_rec.get(pk)
        pr = panels_ref.get(pk)
        if isinstance(pv, Mapping) and isinstance(pr, Mapping):
            rt, rv = _best_ext(pr, "ppv_1to99")
            _add_row(
                pk, label, _finite(pv.get("ppv_1to99_pres")), int(pv.get("n_pos") or 0), rt, rv
            )

    # 2. Disjoint Class II BA separated by assay (by_assay)
    ba_v = v_rec.get("v16_nonoverlap_cls2_ba_val")
    ba_r = (panels_ref.get("v16_nonoverlap_cls2_ba_val") or {}).get("NetMHCIIpan_4_3_BA")
    if isinstance(ba_v, Mapping) and isinstance(ba_r, Mapping):
        by_a_v = ba_v.get("by_assay") or {}
        by_a_r = ba_r.get("by_assay") or {}
        for ak, av in sorted(by_a_v.items()):
            ar = by_a_r.get(ak)
            if isinstance(av, Mapping) and isinstance(ar, Mapping):
                _add_row(
                    f"disjoint_cls2_ba:{ak}",
                    f"Disjoint Class II BA ({ak})",
                    _finite(av.get("spearman")),
                    int(av.get("n_exact") or 0),
                    "NetMHCIIpan_4_3_BA",
                    _finite(ar.get("spearman")),
                )

    # 3. Disjoint CD8+ & CD4+ T-cell separated by assay family
    for pk, cls_lbl in (
        ("v16_disjoint_tcell_i_val", "Disjoint CD8+ T-cell"),
        ("v16_disjoint_tcell_ii_val", "Disjoint CD4+ T-cell"),
    ):
        tv = v_rec.get(pk)
        tr = panels_ref.get(pk)
        if isinstance(tv, Mapping) and isinstance(tr, Mapping):
            fams_v = tv.get("by_family") or {}
            for fam, fv in sorted(fams_v.items()):
                if not isinstance(fv, Mapping):
                    continue
                best_t, best_v = "", None
                for tname, td in tr.items():
                    if not isinstance(td, Mapping):
                        continue
                    f_ref = (td.get("by_family") or {}).get(fam)
                    v_ref = _finite(f_ref.get("auroc")) if isinstance(f_ref, Mapping) else None
                    if v_ref is not None and (best_v is None or v_ref > best_v):
                        best_t, best_v = str(tname), v_ref
                _add_row(
                    f"{pk}:{fam}",
                    f"{cls_lbl} ({fam})",
                    _finite(fv.get("auroc")),
                    int(fv.get("n") or 0),
                    best_t,
                    best_v,
                )

    # 4. Strictly OOS Stability, MS Physics, and Zero-Shot Cross-Species
    stab_ref = panels_ref.get("oos_class1_stability") or {}
    jappe_ref = _finite(
        ((stab_ref.get("jappe_2020_td50_n400") or {}).get("NetMHCstabpan_1.0") or {}).get(
            "thalf_spearman"
        )
    )
    jappe_v = (v_rec.get("expanded_stability_val") or {}).get("I__td50")
    if isinstance(jappe_v, Mapping):
        _add_row(
            "oos_jappe_td50",
            "OOS Jappe 2020 Class I Td50",
            _finite(jappe_v.get("spearman")),
            int(jappe_v.get("n") or 400),
            "NetMHCstabpan_1.0",
            jappe_ref,
        )

    pcts = [float(e["pct_of_sota"]) for e in headline.values()]
    return {
        "min_samples_enforced": int(min_samples),
        "n_headline_panels": len(headline),
        "mean_pct_of_sota": round(sum(pcts) / len(pcts), 1) if pcts else None,
        "headline": headline,
        "demoted_small_n": demoted_small_n,
    }


__all__ = [
    "CANONICAL_EXTERNAL_SOTA",
    "EXTENDED_EXTERNAL_SOTA",
    "HEADLINE_7_KEYS",
    "MATCHED_6_KEYS",
    "INTERFERENCE_TRACKED_KEYS",
    "compute_biological_causality_scorecard",
    "clean_hl74_correlation",
    "tcell_family_macro_auc",
    "compute_disjoint_sota_scoreboard",
    "compute_sota_scoreboard",
    "compute_stage_interference_report",
    "format_sota_summary_line",
]
