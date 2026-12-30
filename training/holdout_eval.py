"""Generic held-out evaluation for any supervised task.

Until now the only path that produced held-out AUROC/AUPRC/Spearman and
per-example prediction dumps was ``scripts/focused_binding_probe.py``, which is
hardcoded to binding affinity. The unified trainer emitted scalar losses only.
That is why a question about elution AUPRC could not be answered by the
canonical trainer, and why every March 2026 experiment ran the probe script
instead.

This module closes that gap by deriving the metric family from the loss type
already declared in the shared task registry (``TaskLossSpec.loss_type`` in
``training/supervision.py``):

- ``bce``            -> binary metrics (AUROC, AUPRC, F1, balanced accuracy)
- ``mse`` / ``censor`` -> regression metrics (Spearman, Pearson, RMSE)
- ``ce``             -> accuracy

So a task added to the registry gets held-out metrics with no extra wiring, and
the metric choice cannot drift out of step with the loss.

No scikit-learn dependency: the estimators here are small and exact, and Presto
otherwise needs only torch/numpy.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Union

import numpy as np

# A peptide:MHC pair at or under 500 nM is the conventional binder cutoff.
DEFAULT_BINDING_THRESHOLD_NM = 500.0

# Persist this with held-out artifacts so old row-wise AP can be distinguished
# from the corrected threshold-group estimator without guessing from values.
AUPRC_ESTIMATOR = "average_precision_distinct_thresholds_v2"
AFFINITY_THRESHOLD_ESTIMATOR = "physical_nm_when_available_conservative_censor_v2"

PREDICTION_LINEAGE_FIELDS = (
    "peptide",
    "source_mhc_alleles",
    "resolved_mhc_alleles",
    "source_sample_label",
    "source_sample_attribution",
    "mapping_gene_name",
    "mapping_gene_id",
    "mapping_protein_id",
    "mapping_transcript_id",
    "mapping_position",
    "mapping_proteome",
    "mapping_proteome_source",
    "mapping_is_canonical_transcript",
    "is_il_ambiguous_in_proteome",
    "n_proteome_il_candidates",
)


def _rankdata(values: np.ndarray) -> np.ndarray:
    """Average ranks, ties shared (the Spearman/AUROC convention).

    Tie-averaging is vectorized rather than looped. The held-out summary now
    recomputes this family per task, per synthetic-decoy kind, and per mapping
    category -- tens of passes over the full split -- so an interpreted
    per-element loop here set the cost of the whole evaluation.
    """
    n = len(values)
    if n == 0:
        return np.empty(0, dtype=float)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    # Start of each run of equal values, in sorted order.
    is_start = np.empty(n, dtype=bool)
    is_start[0] = True
    np.not_equal(sorted_values[1:], sorted_values[:-1], out=is_start[1:])
    starts = np.flatnonzero(is_start)
    ends = np.append(starts[1:], n)
    # A run covering sorted positions [s, e) holds 1-based ranks s+1..e, whose
    # mean is (s + e + 1) / 2. `cumsum(is_start) - 1` maps each position to its
    # run, so every tied element gets that mean in one scatter.
    group_mean = (starts + ends + 1) / 2.0
    ranks = np.empty(n, dtype=float)
    ranks[order] = group_mean[np.cumsum(is_start) - 1]
    return ranks


def spearman(y_true: np.ndarray, y_pred: np.ndarray) -> Optional[float]:
    if len(y_true) < 2:
        return None
    return pearson(_rankdata(y_true), _rankdata(y_pred))


def pearson(y_true: np.ndarray, y_pred: np.ndarray) -> Optional[float]:
    if len(y_true) < 2:
        return None
    # The mean of a constant floating-point vector can round away from its
    # repeated value. Detect degeneracy before that residual creates a false r.
    if np.all(y_true == y_true[0]) or np.all(y_pred == y_pred[0]):
        return None
    true_centered = y_true - y_true.mean()
    pred_centered = y_pred - y_pred.mean()
    denominator = math.sqrt(float((true_centered**2).sum() * (pred_centered**2).sum()))
    if denominator <= 0:
        return None
    return float((true_centered * pred_centered).sum() / denominator)


def auroc(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    """Rank-statistic AUROC (equivalent to the Mann-Whitney U form)."""
    positives = y_true > 0.5
    n_pos = int(positives.sum())
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _rankdata(y_score)
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def auprc(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    """Non-interpolated average precision at distinct score thresholds.

    All observations sharing a score enter together. Counting individual hits
    within a tie makes AP depend on input order, even for a constant predictor.
    As with AUROC, retain the reporting policy of omitting one-class results.
    """
    positives = y_true > 0.5
    n_pos = int(positives.sum())
    if n_pos == 0 or n_pos == len(y_true):
        return None
    order = np.argsort(-y_score, kind="mergesort")
    sorted_scores = y_score[order]
    # Inclusive final position of each score group, including the last group.
    ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(order) - 1]
    cumulative_hits = np.cumsum(positives[order])[ends]
    precision = cumulative_hits / (ends + 1)
    new_hits = np.diff(np.r_[0, cumulative_hits])
    return float(np.sum(precision * new_hits) / n_pos)


def binary_metrics(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5
) -> Dict[str, float]:
    predicted = y_score >= threshold
    actual = y_true > 0.5
    true_pos = float((predicted & actual).sum())
    false_pos = float((predicted & ~actual).sum())
    false_neg = float((~predicted & actual).sum())
    true_neg = float((~predicted & ~actual).sum())

    precision = true_pos / (true_pos + false_pos) if (true_pos + false_pos) else 0.0
    recall = true_pos / (true_pos + false_neg) if (true_pos + false_neg) else 0.0
    specificity = true_neg / (true_neg + false_pos) if (true_neg + false_pos) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    metrics: Dict[str, float] = {
        "accuracy": (true_pos + true_neg) / max(len(y_true), 1),
        "balanced_accuracy": 0.5 * (recall + specificity),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "n_positive": float(actual.sum()),
        "n": float(len(y_true)),
    }
    area_under_roc = auroc(y_true, y_score)
    if area_under_roc is not None:
        metrics["auroc"] = area_under_roc
    area_under_pr = auprc(y_true, y_score)
    if area_under_pr is not None:
        metrics["auprc"] = area_under_pr
    return metrics


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    metrics: Dict[str, float] = {
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "mae": float(np.mean(np.abs(y_true - y_pred))),
        "n": float(len(y_true)),
    }
    rho = spearman(y_true, y_pred)
    if rho is not None:
        metrics["spearman"] = rho
    r = pearson(y_true, y_pred)
    if r is not None:
        metrics["pearson"] = r
    return metrics


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def binding_threshold_metrics(
    y_true_log10: np.ndarray,
    y_pred_log10: np.ndarray,
    qualifiers: np.ndarray,
    *,
    threshold_nm: float = 500.0,
    raw_target_nm: Optional[Union[Sequence[float], np.ndarray]] = None,
) -> Dict[str, float]:
    """Qualifier-aware binding classification at an affinity threshold.

    Exact observations are always usable. A ``<=`` observation is definite
    only when its bound is already at or below the threshold; a ``>``
    observation is definite only when its bound is above it. The remaining
    censored rows do not determine a class and are excluded.

    Aligned physical nM targets avoid rounding a measured threshold value
    across the cutoff during log transformation or serialization. NaN denotes
    unavailable physical values; these retain the transformed-log diagnostic.
    Counts expose both bases. Predictions remain continuous log10(nM) estimates.
    """
    cutoff = math.log10(float(threshold_nm))
    at_or_below = y_true_log10 <= cutoff
    physical = np.zeros(len(y_true_log10), dtype=bool)
    if raw_target_nm is not None:
        raw = np.asarray(raw_target_nm, dtype=float)
        if raw.shape != y_true_log10.shape:
            raise ValueError("Physical nM targets must align with transformed targets")
        physical = ~np.isnan(raw)
        if np.any(physical & (~np.isfinite(raw) | (raw <= 0))):
            raise ValueError("Physical nM targets must be finite and positive, or NaN if unknown")
        at_or_below = np.where(physical, raw <= threshold_nm, at_or_below)
    exact = qualifiers == 0
    definite_binder = (qualifiers < 0) & at_or_below
    definite_nonbinder = (qualifiers > 0) & ~at_or_below
    usable = exact | definite_binder | definite_nonbinder
    if not usable.any():
        return {}

    labels = at_or_below[usable]
    predicted = y_pred_log10[usable] <= cutoff
    tp = int(np.sum(predicted & labels))
    tn = int(np.sum(~predicted & ~labels))
    fp = int(np.sum(predicted & ~labels))
    fn = int(np.sum(~predicted & labels))
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    metrics: Dict[str, float] = {
        "accuracy": _safe_div(tp + tn, len(labels)),
        "balanced_accuracy": (recall + specificity) / 2.0,
        "precision": precision,
        "recall": recall,
        "f1": _safe_div(2.0 * precision * recall, precision + recall),
        "n": float(len(labels)),
        "n_physical_target_observations": float(np.sum(usable & physical)),
        "n_transformed_target_observations": float(np.sum(usable & ~physical)),
    }
    # Lower log10(nM) means stronger binding, so negate for ranking metrics.
    area_under_roc = auroc(labels.astype(float), -y_pred_log10[usable])
    area_under_pr = auprc(labels.astype(float), -y_pred_log10[usable])
    if area_under_roc is not None:
        metrics["auroc"] = area_under_roc
    if area_under_pr is not None:
        metrics["auprc"] = area_under_pr
    return metrics


def metrics_for_loss_type(
    loss_type: str, y_true: np.ndarray, y_pred: np.ndarray
) -> Dict[str, float]:
    """Choose the metric family from the task's declared loss type.

    Deriving this from the registry rather than a second hand-maintained table
    is what keeps a newly added task from silently getting no held-out metrics.
    """
    if len(y_true) == 0:
        return {}
    if loss_type == "bce":
        # Predictions arrive as logits; map to probability for thresholding.
        probabilities = 1.0 / (1.0 + np.exp(-y_pred))
        return binary_metrics(y_true, probabilities)
    if loss_type == "ce":
        return {
            "accuracy": float(np.mean(y_true == y_pred)),
            "n": float(len(y_true)),
        }
    return regression_metrics(y_true, y_pred)
