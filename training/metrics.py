"""Shared numerical evaluation metrics for Presto training and validation suites."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import numpy as np


def safe_spearman(
    y: Any,
    p: Any,
    *,
    min_n: int = 3,
    decimals: int | None = None,
) -> float | None:
    """Return finite Spearman rank correlation, or ``None`` if degenerate."""
    ya = np.asarray(y, dtype=np.float64)
    pa = np.asarray(p, dtype=np.float64)
    if len(ya) < int(min_n) or float(np.std(ya)) < 1e-12 or float(np.std(pa)) < 1e-12:
        return None
    from scipy.stats import spearmanr

    res: Any = spearmanr(ya, pa)
    val = float(getattr(res, "statistic", res[0]))
    if not math.isfinite(val):
        return None
    return round(val, decimals) if decimals is not None else val


def safe_pearson(
    y: Any,
    p: Any,
    *,
    min_n: int = 3,
    decimals: int | None = None,
) -> float | None:
    """Return finite Pearson correlation, or ``None`` if degenerate."""
    ya = np.asarray(y, dtype=np.float64)
    pa = np.asarray(p, dtype=np.float64)
    if len(ya) < int(min_n) or float(np.std(ya)) < 1e-12 or float(np.std(pa)) < 1e-12:
        return None
    from scipy.stats import pearsonr

    res: Any = pearsonr(ya, pa)
    val = float(getattr(res, "statistic", res[0]))
    if not math.isfinite(val):
        return None
    return round(val, decimals) if decimals is not None else val


def safe_auroc(
    yb: Sequence[int] | np.ndarray,
    score: Sequence[float] | np.ndarray,
    *,
    min_n: int = 2,
    decimals: int | None = None,
) -> float | None:
    """Return AUROC if both classes are present and ``len >= min_n``, else ``None``."""
    ya = np.asarray(yb)
    if len(ya) < int(min_n) or len(set(ya.tolist())) < 2:
        return None
    from sklearn.metrics import roc_auc_score

    val = float(roc_auc_score(ya, score))
    if not math.isfinite(val):
        return None
    return round(val, decimals) if decimals is not None else val


def safe_auprc(
    yb: Sequence[int] | np.ndarray,
    score: Sequence[float] | np.ndarray,
    *,
    min_n: int = 2,
    decimals: int | None = None,
) -> float | None:
    """Return AUPRC if both classes are present and ``len >= min_n``, else ``None``."""
    ya = np.asarray(yb)
    if len(ya) < int(min_n) or len(set(ya.tolist())) < 2:
        return None
    from sklearn.metrics import average_precision_score

    val = float(average_precision_score(ya, score))
    if not math.isfinite(val):
        return None
    return round(val, decimals) if decimals is not None else val


def ndcg_at_k(y_true_log10: np.ndarray, y_pred: np.ndarray, k: int = 20) -> float:
    """Compute NDCG@k on non-negative min-shifted log10 intensities."""
    n = len(y_true_log10)
    if n < 2:
        return float("nan")
    kk = min(int(k), n)
    rel = np.asarray(y_true_log10, dtype=np.float64) - float(np.min(y_true_log10))
    gains = np.expm1(np.clip(rel, 0.0, 8.0))
    if float(np.max(gains)) <= 0.0:
        return float("nan")
    disc = 1.0 / np.log2(np.arange(2, kk + 2, dtype=np.float64))
    pred_order = np.argsort(-np.asarray(y_pred, dtype=np.float64))[:kk]
    ideal_order = np.argsort(-gains)[:kk]
    dcg = float(np.sum(gains[pred_order] * disc))
    idcg = float(np.sum(gains[ideal_order] * disc))
    return float(dcg / idcg) if idcg > 0.0 else float("nan")


__all__ = [
    "ndcg_at_k",
    "safe_auprc",
    "safe_auroc",
    "safe_pearson",
    "safe_spearman",
]
