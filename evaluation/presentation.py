"""Complete-pair presentation metrics and #181/#183 MS I/L equivalence audits."""

from collections import defaultdict
import math
from typing import Any, Mapping, Sequence

from ..data.ms_equivalence import il_key


def paired_metrics(records):
    groups = defaultdict(dict)
    for record in records:
        if record["endpoint"] != "elution_observation":
            continue
        observation = record["observation"]
        pair = observation.get("provenance", {}).get("pair_id")
        if not pair:
            continue
        classes = set(record["mhc_classes"])
        if len(classes) != 1:
            raise ValueError("pair metrics require one declared MHC class per observation")
        key = (next(iter(classes)), pair)
        label = record["target"]
        if label not in (0, 1) or label in groups[key]:
            raise ValueError("pair requires exactly one positive and one background")
        score = record["prediction"]
        if not math.isfinite(score):
            raise ValueError("pair metrics require finite predictions")
        groups[key][label] = score
    scores = defaultdict(list)
    for (cls, _), values in groups.items():
        if set(values) != {0, 1}:
            raise ValueError("incomplete presentation pair")
        delta = values[1] - values[0]
        scores[cls].append(float(delta > 0) + 0.5 * (delta == 0))
    return {
        cls: {"pairs": len(values), "win_rate": sum(values) / len(values)}
        for cls, values in sorted(scores.items())
    }


def audit_modular_il_split_disjointness(
    train_rows: Sequence[Any],
    eval_rows: Sequence[Any],
) -> dict[str, Any]:
    """Audit I/L-equivalence (`il_key`) overlap across modular MS train and eval splits (#183)."""

    def _keys(rows: Sequence[Any]) -> set[str]:
        out: set[str] = set()
        for row in rows:
            ep = row.endpoint if hasattr(row, "endpoint") else row.get("endpoint")
            if ep != "elution_observation":
                continue
            pep = row.peptide if hasattr(row, "peptide") else row.get("peptide")
            if pep:
                out.add(il_key(pep))
            cands = (
                row.peptide_candidates
                if hasattr(row, "peptide_candidates")
                else row.get("peptide_candidates") or ()
            )
            for cand in cands:
                cpep = cand.peptide if hasattr(cand, "peptide") else cand.get("peptide")
                if cpep:
                    out.add(il_key(cpep))
        return out

    train_keys = _keys(train_rows)
    eval_keys = _keys(eval_rows)
    leaked = sorted(train_keys & eval_keys)
    return {
        "n_train_il_keys": len(train_keys),
        "n_eval_il_keys": len(eval_keys),
        "n_leaked_il_keys": len(leaked),
        "disjoint": len(leaked) == 0,
        "sample_leaked_il_keys": leaked[:20],
    }


def unambiguous_il_bearing_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Evaluate MS rows bearing `I` or `L` that have exactly one resolved proteome candidate (#183).

    Unmapped MS rows (zero resolved candidates) are strictly excluded from the unambiguous slice.
    """
    import numpy as np

    from ..training.holdout_eval import auprc, auroc

    ys: list[int] = []
    scores: list[float] = []
    n_total_ms = 0
    n_il_bearing = 0
    for rec in records:
        if rec.get("endpoint") != "elution_observation":
            continue
        n_total_ms += 1
        pep = str(rec.get("peptide") or "").upper()
        if "I" not in pep and "L" not in pep:
            continue
        n_il_bearing += 1
        obs = rec.get("observation") or {}
        cands = obs.get("peptide_candidates") or rec.get("peptide_candidates") or ()
        prov_pol = (obs.get("provenance") or {}).get("ms_equivalence_policy") or {}
        n_resolved = len(cands) if cands else int(prov_pol.get("n_mil_candidates", 0) or 0)
        if n_resolved != 1:
            continue
        ys.append(int(round(float(rec["target"]))))
        scores.append(float(rec["prediction"]))
    out: dict[str, Any] = {
        "n_total_ms": n_total_ms,
        "n_il_bearing_ms": n_il_bearing,
        "n_unambiguous_il_bearing": len(ys),
    }
    if len(ys) >= 2 and len(set(ys)) == 2:
        y_arr = np.asarray(ys, dtype=np.float64)
        s_arr = np.asarray(scores, dtype=np.float64)
        roc_val = auroc(y_arr, s_arr)
        prc_val = auprc(y_arr, s_arr)
        if roc_val is not None:
            out["auroc"] = round(float(roc_val), 4)
        if prc_val is not None:
            out["auprc"] = round(float(prc_val), 4)
    return out
