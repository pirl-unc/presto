"""Isolated per-assay-type evaluation for binding, stability, and T-cell immunogenicity.

Eliminates confounding from pooled cross-assay offsets (e.g. radioactivity vs. fluorescence
competitive IC50, clean vs. unit-suspect half_life cohorts, and T-cell assay families with
wildly different base rates) by reporting pure isolated assay slices alongside pooled metrics.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
import math
from typing import Any

import numpy as np

from ..data.modular import ENDPOINTS, observation_target


def _safe_spearman(y: np.ndarray, p: np.ndarray) -> float | None:
    if len(y) < 3 or np.std(y) == 0.0 or np.std(p) == 0.0:
        return None
    from scipy.stats import spearmanr

    val = float(spearmanr(y, p).statistic)
    return val if math.isfinite(val) else None


def _safe_pearson(y: np.ndarray, p: np.ndarray) -> float | None:
    if len(y) < 3 or np.std(y) == 0.0 or np.std(p) == 0.0:
        return None
    from scipy.stats import pearsonr

    val = float(pearsonr(y, p).statistic)
    return val if math.isfinite(val) else None


def _safe_auroc(yb: np.ndarray, score: np.ndarray) -> float | None:
    if len(yb) < 2 or len(set(yb.tolist())) < 2:
        return None
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(yb, score))


def _safe_auprc(yb: np.ndarray, score: np.ndarray) -> float | None:
    if len(yb) < 2 or len(set(yb.tolist())) < 2:
        return None
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(yb, score))


def _mhc_class_of(row: Any) -> str:
    mhc = getattr(row, "mhc", ()) or ()
    if not mhc:
        return "unknown"
    return str(getattr(mhc[0], "class_override", None) or getattr(mhc[0], "mhc_class", "unknown"))


def _assay_mech_det(row: Any) -> tuple[str, str]:
    am = getattr(row, "assay_method", None)
    if am is None:
        return "unknown", "unknown"
    return str(getattr(am, "mechanism", None) or "unknown"), str(
        getattr(am, "detector", None) or "unknown"
    )


def compute_isolated_affinity_metrics(
    rows: list[Any],
    pred_log10_nm: np.ndarray,
    *,
    cutoff_nm: float = 500.0,
) -> dict[str, dict[str, Any]]:
    """Compute exact & censored metrics isolated by (mhc_class, endpoint, mechanism, detector)."""
    cutoff_log10 = math.log10(float(cutoff_nm))
    exact_groups: dict[str, list[tuple[float, float]]] = defaultdict(list)
    cens_groups: dict[str, list[tuple[int, float]]] = defaultdict(list)

    for row, pred in zip(rows, pred_log10_nm, strict=True):
        ep = row.endpoint
        if row.value is None or ep not in ENDPOINTS or ENDPOINTS[ep].unit != "nM":
            continue
        cls = _mhc_class_of(row)
        mech, det = _assay_mech_det(row)
        key = f"{cls}__{ep}__{mech}__{det}"
        q = row.qualifier
        y_l10 = observation_target(row)
        p_val = float(pred)

        if q == "=":
            exact_groups[key].append((y_l10, p_val))
            cens_groups[key].append((int(y_l10 <= cutoff_log10), p_val))
        # At the cutoff itself, ">" rules out a positive but ">=" leaves it possible.
        elif (q == ">" and y_l10 >= cutoff_log10) or (q == ">=" and y_l10 > cutoff_log10):
            cens_groups[key].append((0, p_val))
        elif q in ("<", "<=") and y_l10 <= cutoff_log10:
            cens_groups[key].append((1, p_val))

    out: dict[str, dict[str, Any]] = {}
    for key in sorted(set(exact_groups) | set(cens_groups)):
        entry: dict[str, Any] = {}
        ex = exact_groups.get(key, ())
        if ex:
            ys = np.array([x[0] for x in ex], dtype=np.float64)
            ps = np.array([x[1] for x in ex], dtype=np.float64)
            yb = (ys <= cutoff_log10).astype(int)
            entry["n_exact"] = int(len(ys))
            entry["n_exact_pos500"] = int(yb.sum())
            entry["spearman"] = _safe_spearman(ys, ps)
            entry["pearson"] = _safe_pearson(ys, ps)
            entry["rmse_log10_nm"] = float(np.sqrt(np.mean((ps - ys) ** 2)))
            entry["bias_log10_nm"] = float(np.mean(ps - ys))
            entry["auroc_500nm_exact"] = _safe_auroc(yb, -ps)
            entry["auprc_500nm_exact"] = _safe_auprc(yb, -ps)
        ce = cens_groups.get(key, ())
        if ce:
            ybc = np.array([x[0] for x in ce], dtype=int)
            psc = np.array([x[1] for x in ce], dtype=np.float64)
            entry["n_all_500nm"] = int(len(ybc))
            entry["n_all_pos500"] = int(ybc.sum())
            entry["auroc_500nm_all"] = _safe_auroc(ybc, -psc)
            entry["auprc_500nm_all"] = _safe_auprc(ybc, -psc)
        out[key] = entry
    return out


def compute_isolated_half_life_metrics(
    rows: list[Any],
    pred_log10_min: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Compute stability metrics isolated by ``(mhc_class, detector, cohort)``."""
    groups: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row, pred in zip(rows, pred_log10_min, strict=True):
        if row.endpoint != "half_life" or row.qualifier != "=" or row.value is None:
            continue
        cls = _mhc_class_of(row)
        _, det = _assay_mech_det(row)
        prov = getattr(row, "provenance", None) or {}
        st = str(prov.get("study_id") or prov.get("study") or "")
        cohort = "suspect_hrs_1014192_194" if ("1014192" in st or "1014194" in st) else "clean"
        key = f"{cls}__{det}__{cohort}"
        groups[key].append((observation_target(row), float(pred)))

    out: dict[str, dict[str, Any]] = {}
    for key in sorted(groups):
        pts = groups[key]
        ys = np.array([x[0] for x in pts], dtype=np.float64)
        ps = np.array([x[1] for x in pts], dtype=np.float64)
        out[key] = {
            "n": int(len(ys)),
            "spearman": _safe_spearman(ys, ps),
            "pearson": _safe_pearson(ys, ps),
            "rmse_log10_min": float(np.sqrt(np.mean((ps - ys) ** 2))),
            "bias_log10_min": float(np.mean(ps - ys)),
        }
    return out


def compute_isolated_tcell_metrics(
    rows: list[Any],
    recog_scores: np.ndarray,
    track_scores: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Compute T-cell immunogenicity AUROC/AUPRC isolated by ``(mhc_class, assay_family)``."""
    groups: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
    for row, rec, trk in zip(rows, recog_scores, track_scores, strict=True):
        if getattr(row, "value", None) is None:
            continue
        cls = _mhc_class_of(row)
        tt = getattr(row, "tcell_track", None)
        fam = str(getattr(tt, "family", None) or "unknown")
        key = f"{cls}__{fam}"
        groups[key].append((int(round(float(row.value))), float(rec), float(trk)))

    out: dict[str, dict[str, Any]] = {}
    for key in sorted(groups):
        pts = groups[key]
        yb = np.array([x[0] for x in pts], dtype=int)
        rs = np.array([x[1] for x in pts], dtype=np.float64)
        ts = np.array([x[2] for x in pts], dtype=np.float64)
        out[key] = {
            "n": int(len(yb)),
            "n_pos": int(yb.sum()),
            "pos_rate": round(float(yb.mean()), 4),
            "recog_auroc": _safe_auroc(yb, rs),
            "recog_auprc": _safe_auprc(yb, rs),
            "track_auroc": _safe_auroc(yb, ts),
            "track_auprc": _safe_auprc(yb, ts),
        }
    return out


def compute_ms_bias_audit(
    model: Any,
    *,
    elution_rows: Sequence[Any] = (),
    tcell_rows: Sequence[Any] = (),
    aff_rows: Sequence[Any] = (),
    max_elution: int = 800,
    max_tcell: int = 800,
    max_aff: int = 600,
    batch_size: int = 128,
) -> dict[str, Any]:
    """4-point MS-bias separation audit verifying `MS_Obs = Pres + MS_Bias`.

    Checks:
      1. Elution MS separation & Cys dissociation (`MS_Obs` vs `Pres` AUROC, `std(MS_Obs - Pres)`,
         `corr(Pres, ms_response)`, `delta_cys_ms_response`, `delta_cys_pres`).
      2. Alkylated vs. unalkylated Cys double-dissociation (`ms_response` on alkylated vs
         unalkylated elution contexts for matched Cys vs non-Cys peptides).
      3. Non-MS T-cell specificity (`Pres` vs `MS_Obs` AUROC on all & Cys-containing T-cell rows).
      4. Purified binding independence (`ms_response` AUROC & Spearman on `IC50 <= 500 nM` —
         should stay near chance ~0.50 if `ms_response` captures MS detectability, not binding).
    """
    from dataclasses import replace as _dc_replace

    import torch

    from ..data.modular import Context, Observation

    def _evenly_sample(seq: list[Any], limit: int) -> list[Any]:
        if len(seq) <= limit:
            return list(seq)
        idxs = np.linspace(0, len(seq) - 1, limit, dtype=int)
        return [seq[int(i)] for i in idxs]

    def _score_elut_batch(obs_list: list[Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pres_l, ms_l, obs_l = [], [], []
        prev_fast = bool(getattr(model, "_fast_train_diagnostics", False))
        model.eval()
        model._fast_train_diagnostics = False
        try:
            with torch.inference_mode():
                for i in range(0, len(obs_list), batch_size):
                    chunk = obs_list[i : i + batch_size]
                    outs = model(chunk)
                    for o in outs:
                        p_v = float(
                            o.components.get("elution_presentation", o.value)
                            .detach()
                            .float()
                            .cpu()
                            .item()
                        )
                        m_v = (
                            float(o.components["ms_response"].detach().float().cpu().item())
                            if "ms_response" in o.components
                            else 0.0
                        )
                        o_v = float(o.value.detach().float().cpu().item())
                        pres_l.append(p_v)
                        ms_l.append(m_v)
                        obs_l.append(o_v)
        finally:
            model._fast_train_diagnostics = prev_fast
        return (
            np.array(pres_l, dtype=np.float64),
            np.array(ms_l, dtype=np.float64),
            np.array(obs_l, dtype=np.float64),
        )

    audit: dict[str, Any] = {}

    # 1. Elution MS separation & Cys dissociation
    elut_sub = _evenly_sample(
        [r for r in elution_rows if getattr(r, "value", None) is not None],
        max_elution,
    )
    if elut_sub:
        pres_e, ms_e, obs_e = _score_elut_batch(elut_sub)
        yb_e = np.array([int(round(float(r.value))) for r in elut_sub], dtype=int)
        has_c_e = np.array(["C" in str(r.peptide) for r in elut_sub], dtype=bool)
        pres_auc = _safe_auroc(yb_e, pres_e)
        obs_auc = _safe_auroc(yb_e, obs_e)
        diff_e = obs_e - pres_e
        audit["elution"] = {
            "n": int(len(elut_sub)),
            "n_cys": int(has_c_e.sum()),
            "pres_auroc": pres_auc,
            "ms_obs_auroc": obs_auc,
            "delta_ms_minus_pres_auroc": (
                round(obs_auc - pres_auc, 5)
                if (obs_auc is not None and pres_auc is not None)
                else None
            ),
            "pres_std": round(float(np.std(pres_e)), 4),
            "ms_response_std": round(float(np.std(ms_e)), 4),
            "ms_minus_pres_std": round(float(np.std(diff_e)), 4),
            "corr_pres_ms_response": _safe_pearson(pres_e, ms_e),
            "delta_cys_ms_response": (
                round(float(ms_e[has_c_e].mean() - ms_e[~has_c_e].mean()), 4)
                if (has_c_e.any() and (~has_c_e).any())
                else None
            ),
            "delta_cys_pres": (
                round(float(pres_e[has_c_e].mean() - pres_e[~has_c_e].mean()), 4)
                if (has_c_e.any() and (~has_c_e).any())
                else None
            ),
        }

        # 2. Alkylated vs. unalkylated Cys double-dissociation probe
        cys_rows = [r for r in elut_sub if "C" in str(r.peptide)][:96]
        noncys_rows = [r for r in elut_sub if "C" not in str(r.peptide)][:96]
        probe_base = [*cys_rows, *noncys_rows]
        if cys_rows and noncys_rows:
            unalk_rows = [
                _dc_replace(
                    r,
                    context=_dc_replace(
                        r.context,
                        ms_assay={"alkylation_state": "unalkylated"},
                    ),
                )
                for r in probe_base
            ]
            alk_rows = [
                _dc_replace(
                    r,
                    context=_dc_replace(
                        r.context,
                        ms_assay={"alkylation_state": "alkylated"},
                    ),
                )
                for r in probe_base
            ]
            _, ms_unalk, _ = _score_elut_batch(unalk_rows)
            _, ms_alk, _ = _score_elut_batch(alk_rows)
            n_c = len(cys_rows)
            d_cys_unalk = float(ms_unalk[:n_c].mean() - ms_unalk[n_c:].mean())
            d_cys_alk = float(ms_alk[:n_c].mean() - ms_alk[n_c:].mean())
            audit["alkylation_probe"] = {
                "n_cys": n_c,
                "n_noncys": len(noncys_rows),
                "delta_cys_unalkylated": round(d_cys_unalk, 4),
                "delta_cys_alkylated": round(d_cys_alk, 4),
                "alkylation_cys_rescue": round(d_cys_alk - d_cys_unalk, 4),
            }

    # 3. Non-MS T-cell & Cys-epitope specificity (Pres should >= MS_Obs)
    tc_sub = _evenly_sample(
        [r for r in tcell_rows if getattr(r, "value", None) is not None and getattr(r, "mhc", ())],
        max_tcell,
    )
    if tc_sub:
        tc_elut_proxies = [
            Observation(
                observation_id=f"ms_audit_tc_{idx}",
                source="ms_bias_audit",
                endpoint="elution_observation",
                peptide=str(r.peptide),
                mhc=tuple(r.mhc),
                context=Context(),
                split="validation",
                value=None,
            )
            for idx, r in enumerate(tc_sub)
        ]
        pres_t, ms_t, obs_t = _score_elut_batch(tc_elut_proxies)
        yb_t = np.array([int(round(float(r.value))) for r in tc_sub], dtype=int)
        has_c_t = np.array(["C" in str(r.peptide) for r in tc_sub], dtype=bool)
        tc_pres_auc = _safe_auroc(yb_t, pres_t)
        tc_obs_auc = _safe_auroc(yb_t, obs_t)
        tc_cys_pres_auc = (
            _safe_auroc(yb_t[has_c_t], pres_t[has_c_t]) if has_c_t.sum() >= 5 else None
        )
        tc_cys_obs_auc = _safe_auroc(yb_t[has_c_t], obs_t[has_c_t]) if has_c_t.sum() >= 5 else None
        audit["tcell_non_ms"] = {
            "n": int(len(tc_sub)),
            "n_cys": int(has_c_t.sum()),
            "pres_auroc": tc_pres_auc,
            "ms_obs_auroc": tc_obs_auc,
            "pres_minus_ms_obs_auroc": (
                round(tc_pres_auc - tc_obs_auc, 5)
                if (tc_pres_auc is not None and tc_obs_auc is not None)
                else None
            ),
            "cys_pres_auroc": tc_cys_pres_auc,
            "cys_ms_obs_auroc": tc_cys_obs_auc,
            "ms_response_auroc": _safe_auroc(yb_t, ms_t),
        }

    # 4. Purified binding independence (ms_response should NOT predict purified IC50)
    aff_exact = _evenly_sample(
        [
            r
            for r in aff_rows
            if getattr(r, "endpoint", None) == "ic50"
            and getattr(r, "qualifier", "=") == "="
            and getattr(r, "value", None) is not None
            and getattr(r, "mhc", ())
        ],
        max_aff,
    )
    if aff_exact:
        aff_proxies = [
            Observation(
                observation_id=f"ms_audit_aff_{idx}",
                source="ms_bias_audit",
                endpoint="elution_observation",
                peptide=str(r.peptide),
                mhc=tuple(r.mhc),
                context=Context(),
                split="validation",
                value=None,
            )
            for idx, r in enumerate(aff_exact)
        ]
        _, ms_a, _ = _score_elut_batch(aff_proxies)
        y_l10 = np.array([observation_target(r) for r in aff_exact], dtype=np.float64)
        yb_a = (y_l10 <= math.log10(500.0)).astype(int)
        audit["purified_binding_independence"] = {
            "n": int(len(aff_exact)),
            "ms_response_auroc_ic50_500nm": _safe_auroc(yb_a, ms_a),
            "ms_response_spearman_ic50": _safe_spearman(y_l10, ms_a),
            "ms_response_std": round(float(np.std(ms_a)), 4),
        }

    return audit


def compute_groove_geometry_audit(
    model: Any,
    *,
    allele_catalog: dict[str, dict[str, Any]] | None = None,
    elution_rows: Sequence[Any] = (),
    max_rows_per_slice: int = 128,
) -> dict[str, Any]:
    """Audit learned `(open_n, open_c, pref_core_len, bulge_stiffness, reg_beta_scale)`
    and dominant binding-mode fractions (`bulge`, `c_ext`, `n_ext`, `both_ext`)."""
    import torch

    if not getattr(model.config, "unified_groove_geometry", False) or not hasattr(
        model, "groove_geometry"
    ):
        return {}

    from ..data.modular import Context, Observation, mhc_grooves_on_same_chain

    audit: dict[str, Any] = {"alleles": {}, "register_modes": {}}
    was_training = model.training
    prev_fast = bool(getattr(model, "_fast_train_diagnostics", False))
    model.eval()
    model._fast_train_diagnostics = False
    try:
        with torch.inference_mode():
            if allele_catalog:
                probe_targets = [
                    ("I", "HLA-A*02:01"),
                    ("I", "HLA-B*07:02"),
                    ("I", "HLA-B*08:01"),
                    ("I", "HLA-A*11:01"),
                    ("I", "HLA-B*57:01"),
                    ("I", "HLA-A*68:01"),
                    ("I", "HLA-A*24:02"),
                    ("II", "HLA-DRB1*01:01"),
                    ("II", "HLA-DRB1*15:01"),
                    ("II", "HLA-DPA1*01:03/DPB1*04:01"),
                    ("II", "HLA-DPA1*02:01/DPB1*11:01"),
                    ("II", "HLA-DQA1*01:02/DQB1*06:02"),
                ]
                valid_targets = []
                for cls_k, al_name in probe_targets:
                    m_obj = (allele_catalog.get(cls_k) or {}).get(al_name)
                    if m_obj is None:
                        continue
                    valid_targets.append((cls_k, al_name, m_obj))
                if valid_targets:
                    dummy_rows = [
                        Observation(
                            observation_id=f"gg_audit_{idx}",
                            source="groove_geom_audit",
                            endpoint="elution_observation",
                            peptide="SIINFEKL",
                            mhc=(m_obj,),
                            context=Context(),
                            split="validation",
                            value=None,
                        )
                        for idx, (_, _, m_obj) in enumerate(valid_targets)
                    ]
                    encoded_g, _ = model._encode(dummy_rows)
                    for cls_k, al_name, m_obj in valid_targets:
                        sc = 1.0 if mhc_grooves_on_same_chain(m_obj, cls_k) else 0.0
                        g1_e = encoded_g[m_obj.groove1].unsqueeze(0)
                        g2_e = encoded_g[m_obj.groove2].unsqueeze(0)
                        gp = model.groove_geometry.predict_allele_params(
                            g1_e, g2_e, g1_e.new_tensor([[sc]])
                        )
                        audit["alleles"][al_name] = {
                            "mhc_class": cls_k,
                            "open_n": round(float(gp["open_n"].item()), 4),
                            "open_c": round(float(gp["open_c"].item()), 4),
                            "pref_core_len": round(float(gp["pref_core_len"].item()), 3),
                            "bulge_stiffness": round(float(gp["bulge_stiffness"].item()), 4),
                            "reg_beta_scale": round(float(gp["reg_beta_scale"].item()), 4),
                        }

            # Register mode breakdown on positive held-out elution peptides across length regimes
            slices = {
                "clsI_10_14mer": [
                    r
                    for r in elution_rows
                    if getattr(r, "value", None) is not None
                    and float(r.value) >= 0.5
                    and _mhc_class_of(r) == "I"
                    and 10 <= len(str(r.peptide)) <= 14
                ][:max_rows_per_slice],
                "clsI_15mer": [
                    r
                    for r in elution_rows
                    if getattr(r, "value", None) is not None
                    and float(r.value) >= 0.5
                    and _mhc_class_of(r) == "I"
                    and len(str(r.peptide)) == 15
                ][:max_rows_per_slice],
                "clsI_16_25mer": [
                    r
                    for r in elution_rows
                    if getattr(r, "value", None) is not None
                    and float(r.value) >= 0.5
                    and _mhc_class_of(r) == "I"
                    and 16 <= len(str(r.peptide)) <= 25
                ][:max_rows_per_slice],
                "clsII_11_25mer": [
                    r
                    for r in elution_rows
                    if getattr(r, "value", None) is not None
                    and float(r.value) >= 0.5
                    and _mhc_class_of(r) == "II"
                    and 11 <= len(str(r.peptide)) <= 25
                ][:max_rows_per_slice],
            }
            for sname, srows in slices.items():
                if not srows:
                    continue
                outs = model(srows)
                counts = {"bulge": 0, "c_ext": 0, "n_ext": 0, "both_ext": 0}
                core_lens: list[int] = []
                for row_s, out_s in zip(srows, outs, strict=True):
                    cands = out_s.diagnostics.get("candidates") or ()
                    if not cands:
                        continue
                    regs = cands[0].get("registers") or ()
                    if not regs:
                        continue
                    reg0 = regs[0]
                    w = reg0.get("weights")
                    if w is None or len(w) == 0:
                        continue
                    best_i = int(torch.argmax(w).item())
                    mc_s = str(reg0.get("class") or _mhc_class_of(row_s))
                    rc_list = model._register_candidates(row_s.peptide, mc_s)
                    if best_i >= len(rc_list):
                        continue
                    st, core, _ = rc_list[best_i]
                    L = len(row_s.peptide)
                    n_e = st
                    c_e = L - st - len(core)
                    core_lens.append(len(core))
                    if n_e == 0 and c_e == 0:
                        counts["bulge"] += 1
                    elif n_e == 0 and c_e > 0:
                        counts["c_ext"] += 1
                    elif n_e > 0 and c_e == 0:
                        counts["n_ext"] += 1
                    else:
                        counts["both_ext"] += 1
                tot = sum(counts.values())
                if tot > 0:
                    any_ext = tot - counts["bulge"]
                    audit["register_modes"][sname] = {
                        "n": tot,
                        "mean_core_len": round(float(np.mean(core_lens)), 2),
                        "pct_any_ext": round(100.0 * any_ext / tot, 1),
                        **{f"pct_{k}": round(100.0 * v / tot, 1) for k, v in counts.items()},
                    }
    finally:
        model._fast_train_diagnostics = prev_fast
        model.train(was_training)
    return audit


def evaluate_nonoverlap_binding_panel(
    model: Any,
    rows: Sequence[Any],
    *,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Evaluate quantitative binding affinity on a non-overlapping held-out validation panel.

    Returns exact-value regression metrics (Spearman, Pearson, RMSE/bias in ``log10(nM)``),
    ``<=500 nM`` classification metrics (AUROC/AUPRC across all exact and unambiguous censored
    rows), unique peptide/allele counts, and per-detector breakdowns.
    """
    import torch

    valid = [
        r
        for r in rows
        if getattr(r, "value", None) is not None
        and getattr(r, "mhc", ())
        and len(str(getattr(r, "peptide", "") or "")) >= 5
    ]
    if not valid:
        return {}
    was_training = bool(getattr(model, "training", False))
    model.eval()
    preds_l: list[np.ndarray] = []
    try:
        with torch.inference_mode():
            for i0 in range(0, len(valid), max(1, int(batch_size))):
                ch = valid[i0 : i0 + max(1, int(batch_size))]
                fb = model.forward_batch(ch, compute_receptors=False)
                preds_l.append(fb["primary_values"].detach().float().cpu().numpy())
    finally:
        model.train(was_training)
    preds = np.concatenate(preds_l, axis=0) if preds_l else np.zeros((0,), dtype=np.float64)
    y_l10 = np.asarray([observation_target(r) for r in valid], dtype=np.float64)
    quals = [str(getattr(r, "qualifier", "=") or "=") for r in valid]
    ex_idx = [i for i, q in enumerate(quals) if q == "=" and math.isfinite(float(y_l10[i]))]

    cutoff = math.log10(500.0)
    cls_y: list[int] = []
    cls_p: list[float] = []
    for i, q in enumerate(quals):
        yi = float(y_l10[i])
        if not math.isfinite(yi) or not math.isfinite(float(preds[i])):
            continue
        if q == "=":
            cls_y.append(1 if yi <= cutoff else 0)
            cls_p.append(-float(preds[i]))
        elif q in ("<", "<=") and yi <= cutoff:
            cls_y.append(1)
            cls_p.append(-float(preds[i]))
        elif q in (">", ">=") and yi >= cutoff:
            cls_y.append(0)
            cls_p.append(-float(preds[i]))

    res: dict[str, Any] = {
        "n_total": len(valid),
        "n_exact": len(ex_idx),
        "n_unique_peptides_exact": len({str(valid[i].peptide).upper() for i in ex_idx}),
        "n_unique_alleles_exact": len(
            {(valid[i].mhc[0].groove1, valid[i].mhc[0].groove2) for i in ex_idx}
        ),
        "n_500nm": len(cls_y),
        "n_pos_500nm": int(sum(cls_y)),
    }
    if len(ex_idx) >= 5:
        ye = y_l10[ex_idx]
        pe = preds[ex_idx]
        res["spearman"] = _safe_spearman(ye, pe)
        res["pearson"] = _safe_pearson(ye, pe)
        res["rmse_log10_nm"] = round(float(np.sqrt(np.mean((pe - ye) ** 2))), 4)
        res["bias_log10_nm"] = round(float(np.mean(pe - ye)), 4)
    if cls_y:
        yb = np.asarray(cls_y, dtype=int)
        pb = np.asarray(cls_p, dtype=np.float64)
        res["auroc_500nm"] = _safe_auroc(yb, pb)
        res["auprc_500nm"] = _safe_auprc(yb, pb)
    by_det: dict[str, list[int]] = {}
    for i in ex_idx:
        am = getattr(valid[i], "assay_method", None)
        det = str(getattr(am, "detector", None) or "unknown")
        by_det.setdefault(det, []).append(i)
    det_summary: dict[str, dict[str, Any]] = {}
    for det, idxs in sorted(by_det.items()):
        if len(idxs) >= 10:
            yd = y_l10[idxs]
            pd = preds[idxs]
            det_summary[det] = {
                "n_exact": len(idxs),
                "spearman": _safe_spearman(yd, pd),
                "rmse_log10_nm": round(float(np.sqrt(np.mean((pd - yd) ** 2))), 4),
                "bias_log10_nm": round(float(np.mean(pd - yd)), 4),
            }
    if det_summary:
        res["by_detector"] = det_summary
    return res


def evaluate_native_stability_panel(
    model: Any,
    rows: Sequence[Any],
    *,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Evaluate exact Hitlist native held-out stability rows (``half_life``, ``tm``, ``koff``)."""
    import torch

    valid = [
        r
        for r in rows
        if getattr(r, "qualifier", "=") == "="
        and getattr(r, "value", None) is not None
        and getattr(r, "mhc", ())
        and len(str(getattr(r, "peptide", "") or "")) >= 5
    ]
    if not valid:
        return {}
    was_training = bool(getattr(model, "training", False))
    model.eval()
    preds_l: list[np.ndarray] = []
    try:
        with torch.inference_mode():
            for i0 in range(0, len(valid), max(1, int(batch_size))):
                ch = valid[i0 : i0 + max(1, int(batch_size))]
                fb = model.forward_batch(ch, compute_receptors=False)
                preds_l.append(fb["primary_values"].detach().float().cpu().numpy())
    finally:
        model.train(was_training)
    preds = np.concatenate(preds_l, axis=0) if preds_l else np.zeros((0,), dtype=np.float64)
    y_val = np.asarray([observation_target(r) for r in valid], dtype=np.float64)
    by_grp: dict[str, list[int]] = {}
    for i, r in enumerate(valid):
        if not math.isfinite(float(y_val[i])) or not math.isfinite(float(preds[i])):
            continue
        cls_s = str(r.mhc[0].class_override or r.mhc[0].mhc_class or "I")
        ep_s = str(getattr(r, "endpoint", "") or "unknown")
        by_grp.setdefault(f"{cls_s}__{ep_s}", []).append(i)
    out: dict[str, Any] = {}
    for k, idxs in sorted(by_grp.items()):
        if len(idxs) >= 5:
            yk = y_val[idxs]
            pk = preds[idxs]
            out[k] = {
                "n": len(idxs),
                "spearman": _safe_spearman(yk, pk),
                "pearson": _safe_pearson(yk, pk),
                "rmse": round(float(np.sqrt(np.mean((pk - yk) ** 2))), 4),
                "bias": round(float(np.mean(pk - yk)), 4),
            }
    return out
