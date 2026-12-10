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
