"""Unclipped target-space metrics and one record per measured outcome."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
import math
from typing import Any

import numpy as np
import torch

from ..data.modular import endpoint_spec, observation_target
from ..data.assay_measurement import observation_method
from .modular import identity_targets, observation_loss, observation_loss_parts


def _plain(value):
    """Detach report-only diagnostics without changing model or loss tensors."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _ranks(values):
    values = np.asarray(values)
    order = np.argsort(values, kind="stable")
    result = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        result[order[start:end]] = (start + end - 1) / 2 + 1
        start = end
    return result


def _correlation(left, right):
    if len(left) < 2 or np.ptp(left) == 0 or np.ptp(right) == 0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def binary_metrics(labels, scores, decisions):
    labels, scores, decisions = (
        np.asarray(labels, bool),
        np.asarray(scores),
        np.asarray(decisions, bool),
    )
    tp, tn = int(np.sum(labels & decisions)), int(np.sum(~labels & ~decisions))
    fp, fn = int(np.sum(~labels & decisions)), int(np.sum(labels & ~decisions))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else None
    result = {
        "n": len(labels),
        "accuracy": (tp + tn) / len(labels),
        "precision": precision,
        "recall": recall,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "auroc": None,
        "auprc": None,
        "balanced_accuracy": None,
    }
    positives, negatives = int(labels.sum()), int((~labels).sum())
    if positives and negatives:
        assert recall is not None
        result["balanced_accuracy"] = (recall + tn / negatives) / 2
        result["auroc"] = float(
            (_ranks(scores)[labels].sum() - positives * (positives + 1) / 2)
            / (positives * negatives)
        )
    if positives:
        order = np.argsort(-scores, kind="stable")
        ordered_scores, ordered_labels = scores[order], labels[order]
        cumulative = np.cumsum(ordered_labels)
        ends = np.r_[np.flatnonzero(np.diff(ordered_scores)), len(scores) - 1]
        recall_points = cumulative[ends] / positives
        precision_points = cumulative[ends] / (ends + 1)
        result["auprc"] = float(np.sum(np.diff(np.r_[0, recall_points]) * precision_points))
    return result


def regression_metrics(targets, predictions, *, binding: bool):
    targets, predictions = np.asarray(targets), np.asarray(predictions)
    result = {
        "n": len(targets),
        "rmse": float(np.sqrt(np.mean((predictions - targets) ** 2))),
        "pearson": _correlation(targets, predictions),
        "spearman": _correlation(_ranks(targets), _ranks(predictions)),
        "prediction_sd": float(np.std(predictions)),
        "target_sd": float(np.std(targets)),
        "prediction_range": [float(np.min(predictions)), float(np.max(predictions))],
        "prediction_quantiles": np.quantile(predictions, [0, 0.25, 0.5, 0.75, 1]).tolist(),
        "sd_ratio": float(np.std(predictions) / np.std(targets)) if np.std(targets) else None,
    }
    if binding:
        result["binding_at_500_nM"] = binary_metrics(
            targets <= math.log10(500), -predictions, predictions <= math.log10(500)
        )
    return result


def evaluate(model, index, indices, scales, *, batch_size=64, require_support=False):
    """Returns serializable predictions, including exact/censored targets and identity labels."""
    was_training = model.training
    model.eval()
    records = []
    try:
        with torch.no_grad():
            for start in range(0, len(indices), batch_size):
                rows = [index[i] for i in indices[start : start + batch_size]]
                outputs = model.predict(rows) if require_support else model(rows)
                for row, output in zip(rows, outputs, strict=True):
                    base = {
                        "observation_id": row.observation_id,
                        "endpoint": row.endpoint,
                        "source": row.source,
                        "group_id": row.group_id,
                        "split": row.split,
                        "peptide": row.peptide,
                        "qualifier": row.qualifier,
                        "mhc_classes": [x.class_override or x.mhc_class for x in row.mhc],
                        "observation": row.to_dict(),
                        "diagnostics": _plain(output.diagnostics),
                        "component_scores": _plain(output.components),
                    }
                    if row.endpoint == "identity":
                        for name, target in identity_targets(row, model).items():
                            probabilities = output.identity[name].softmax(-1).cpu().tolist()
                            loss = -output.identity[name].log_softmax(-1)[target]
                            records.append(
                                {
                                    **base,
                                    "identity_task": name,
                                    "target": target,
                                    "probabilities": probabilities,
                                    "prediction": int(np.argmax(probabilities)),
                                    "loss": float(loss),
                                }
                            )
                    else:
                        loss = observation_loss(
                            output,
                            row,
                            scales,
                            tcell_ordinal_weight=model.config.tcell_ordinal_loss_weight,
                        )
                        assert loss is not None
                        value = float(output.value)
                        spec = endpoint_spec(row.endpoint)
                        panel = {
                            key: float(item)
                            if spec.binary or spec.quantitative
                            else scales[row.endpoint].decode(float(item))
                            for key, item in getattr(output, "assay_values", {}).items()
                        }
                        if not spec.binary and not spec.quantitative:
                            value = scales[row.endpoint].decode(value)
                        record = {
                            **base,
                            "prediction": value,
                            "assay_panel": panel,
                            "assay_method": asdict(observation_method(row)),
                            "target": observation_target(row),
                            "raw_value": row.value,
                            "raw_unit": row.unit,
                            "target_space": "logit"
                            if spec.binary
                            else row.quantity_contract.target_space
                            if spec.quantitative
                            else (f"log10({spec.unit})" if spec.log10 else spec.unit),
                            "quantity_contract": asdict(row.quantity_contract)
                            if spec.quantitative
                            else None,
                            "value_encoding": row.value_encoding,
                            "loss": float(loss),
                        }
                        if row.tcell_track is not None:
                            record["tcell_track"] = asdict(row.tcell_track)
                            record["tcell_panel"] = {
                                key: float(item) for key, item in output.tcell_values.items()
                            }
                            record["tcell_intensity_panel"] = {
                                key: _plain(item)
                                for key, item in output.tcell_intensity_values.items()
                            }
                        if (
                            row.tcell_intensity is not None
                            and output.tcell_intensity_value is not None
                        ):
                            logits = output.tcell_intensity_value
                            greater = logits.sigmoid()
                            probabilities = torch.stack(
                                (1 - greater[0], greater[0] - greater[1], greater[1])
                            )
                            parts = observation_loss_parts(
                                output,
                                row,
                                scales,
                                include_ordinal=True,
                            )
                            if parts is not None and "conditional_ordinal" in parts:
                                record["conditional_intensity_loss"] = float(
                                    parts["conditional_ordinal"]
                                )
                            record.update(
                                {
                                    "conditional_intensity_target": row.tcell_intensity,
                                    "conditional_intensity_logits": _plain(logits),
                                    "conditional_intensity_probabilities": _plain(probabilities),
                                    "conditional_intensity_prediction": int(probabilities.argmax()),
                                    "conditional_intensity_expected": float(
                                        (probabilities * probabilities.new_tensor([0, 1, 2])).sum()
                                    ),
                                }
                            )
                        records.append(record)
    finally:
        model.train(was_training)
    return summarize(records), records


def summarize(
    records: list[dict[str, Any]], *, assay_strata=True, tcell_strata=True
) -> dict[str, Any]:
    grouped = defaultdict(list)
    for record in records:
        grouped[record.get("identity_task", record["endpoint"])].append(record)
    result = {}
    for endpoint, rows in grouped.items():
        metrics: dict[str, Any] = {
            "n": len(rows),
            "loss": float(np.mean([row["loss"] for row in rows])),
        }
        if "identity_task" in rows[0]:
            metrics["accuracy"] = sum(row["target"] == row["prediction"] for row in rows) / len(
                rows
            )
        elif endpoint_spec(endpoint).binary:
            metrics.update(
                binary_metrics(
                    [row["target"] for row in rows],
                    [row["prediction"] for row in rows],
                    [row["prediction"] >= 0 for row in rows],
                )
            )
            metrics["by_class"] = {}
            for mhc_class in ("I", "II"):
                subset = [row for row in rows if set(row["mhc_classes"]) == {mhc_class}]
                if subset:
                    metrics["by_class"][mhc_class] = binary_metrics(
                        [row["target"] for row in subset],
                        [row["prediction"] for row in subset],
                        [row["prediction"] >= 0 for row in subset],
                    )
            ordinal = [row for row in rows if "conditional_intensity_target" in row]
            if ordinal:
                targets = [row["conditional_intensity_target"] for row in ordinal]
                predictions = [row["conditional_intensity_prediction"] for row in ordinal]
                expected = [row["conditional_intensity_expected"] for row in ordinal]
                ord_losses = [
                    row["conditional_intensity_loss"]
                    for row in ordinal
                    if "conditional_intensity_loss" in row
                ]
                metrics["conditional_intensity"] = {
                    "n": len(ordinal),
                    **(
                        {"loss": float(np.mean(ord_losses))}
                        if ord_losses
                        else {"loss": float("nan")}
                    ),
                    "spearman": _correlation(_ranks(targets), _ranks(expected)),
                    "accuracy": float(np.mean(np.asarray(targets) == predictions)),
                    "within_one_level": float(
                        np.mean(np.abs(np.asarray(targets) - predictions) <= 1)
                    ),
                }
        else:
            exact = [row for row in rows if row["qualifier"] == "="]
            if exact:
                metrics["exact"] = regression_metrics(
                    [row["target"] for row in exact],
                    [row["prediction"] for row in exact],
                    binding=not endpoint_spec(endpoint).quantitative
                    and endpoint_spec(endpoint).unit == "nM",
                )
                metrics["by_class"] = {}
                for mhc_class in ("I", "II"):
                    subset = [row for row in exact if set(row["mhc_classes"]) == {mhc_class}]
                    if subset:
                        metrics["by_class"][mhc_class] = regression_metrics(
                            [row["target"] for row in subset],
                            [row["prediction"] for row in subset],
                            binding=not endpoint_spec(endpoint).quantitative
                            and endpoint_spec(endpoint).unit == "nM",
                        )
            bounds = [row for row in rows if row["qualifier"] != "="]
            if bounds:
                metrics["censored"] = {
                    "n": len(bounds),
                    "satisfaction": sum(
                        row["prediction"] <= row["target"]
                        if row["qualifier"] in ("<", "<=")
                        else row["prediction"] >= row["target"]
                        for row in bounds
                    )
                    / len(bounds),
                }
        result[endpoint] = metrics
        if assay_strata and "identity_task" not in rows[0]:
            methods = defaultdict(list)
            for row in rows:
                method = row.get("assay_method")
                if method:
                    key = "/".join(
                        method[axis]
                        for axis in ("preparation", "mechanism", "detector", "review_status")
                    )
                    methods[key].append(row)
            if methods:
                metrics["by_assay_method"] = {
                    key: summarize(subset, assay_strata=False, tcell_strata=False)[endpoint]
                    for key, subset in sorted(methods.items())
                }
        if tcell_strata and "identity_task" not in rows[0]:
            tracks = defaultdict(list)
            for row in rows:
                track = row.get("tcell_track")
                if track:
                    key = "/".join(("tcell", track["family"], track["response"], track["method"]))
                    tracks[key].append(row)
            if tracks:
                metrics["by_tcell_track"] = {
                    key: summarize(subset, assay_strata=False, tcell_strata=False)[endpoint]
                    for key, subset in sorted(tracks.items())
                }
    return result


def summarize_strata(records, *, fields=("mhc_class", "assay_method", "study")):
    """Reuse endpoint metrics within source-defined strata, including missingness.

    Candidate MHCs remain one outcome. Their count is never a replication weight.
    Publication identity and assay method are reporting metadata, not model inputs.
    """
    supported = {"mhc_class", "assay_method", "study", "background_kind"}
    if not fields or len(set(fields)) != len(fields) or set(fields) - supported:
        raise ValueError("distinct supported evaluation stratum fields required")
    grouped = defaultdict(list)
    for row in records:
        provenance = row.get("observation", {}).get("provenance", {})
        raw = provenance.get("raw_record", {})
        classes = sorted({cls if cls else "unknown" for cls in (row.get("mhc_classes") or ())})
        values = {
            "mhc_class": ";".join(classes) or "unknown",
            "assay_method": raw.get("assay_method") or "unknown",
            "study": provenance.get("study_id")
            or raw.get("pmid")
            or raw.get("reference_iri")
            or "unknown",
            "background_kind": provenance.get("evaluation_population") or "reported_measurement",
        }
        grouped[tuple(str(values[field]) for field in fields)].append(row)
    return [
        {**dict(zip(fields, key, strict=True)), "metrics": summarize(rows)}
        for key, rows in sorted(grouped.items())
    ]
