"""Isolated per-assay-type evaluation for binding, stability, and T-cell immunogenicity.

Eliminates confounding from pooled cross-assay offsets (e.g. radioactivity vs. fluorescence
competitive IC50, clean vs. unit-suspect half_life cohorts, and T-cell assay families with
wildly different base rates) by reporting pure isolated assay slices alongside pooled metrics.
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any

import numpy as np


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
        val = getattr(row, "value", None)
        if val is None:
            continue
        cls = _mhc_class_of(row)
        ep = str(getattr(row, "endpoint", "unknown"))
        mech, det = _assay_mech_det(row)
        key = f"{cls}__{ep}__{mech}__{det}"
        q = str(getattr(row, "qualifier", "="))
        v_nm = float(val)
        p_val = float(pred)

        if q == "=":
            y_l10 = math.log10(max(v_nm, 1e-3))
            exact_groups[key].append((y_l10, p_val))
            cens_groups[key].append((1 if v_nm <= cutoff_nm else 0, p_val))
        elif q in (">", ">=") and v_nm >= cutoff_nm:
            cens_groups[key].append((0, p_val))
        elif q in ("<", "<=") and v_nm <= cutoff_nm:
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
        if getattr(row, "qualifier", "=") != "=" or getattr(row, "value", None) is None:
            continue
        cls = _mhc_class_of(row)
        _, det = _assay_mech_det(row)
        prov = getattr(row, "provenance", None) or {}
        st = str(prov.get("study_id") or prov.get("study") or "")
        cohort = "suspect_hrs_1014192_194" if ("1014192" in st or "1014194" in st) else "clean"
        key = f"{cls}__{det}__{cohort}"
        groups[key].append((math.log10(max(float(row.value), 1e-3)), float(pred)))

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
    elution_rows: list[Any] = (),
    tcell_rows: list[Any] = (),
    aff_rows: list[Any] = (),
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
        y_l10 = np.array(
            [math.log10(max(float(r.value), 1e-3)) for r in aff_exact], dtype=np.float64
        )
        yb_a = (y_l10 <= math.log10(500.0)).astype(int)
        audit["purified_binding_independence"] = {
            "n": int(len(aff_exact)),
            "ms_response_auroc_ic50_500nm": _safe_auroc(yb_a, ms_a),
            "ms_response_spearman_ic50": _safe_spearman(y_l10, ms_a),
            "ms_response_std": round(float(np.std(ms_a)), 4),
        }

    return audit
