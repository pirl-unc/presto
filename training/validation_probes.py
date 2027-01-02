"""Validation-only diagnostics, with the historical Wave 10 and 11 output keys."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import math
from typing import Any

import numpy as np

from presto.data.modular import Observation

from .contrasts import group_dia_dda_assays
from .metrics import safe_auroc, safe_spearman
from .sota_scoreboard import DIA_DDA_METRIC
from .validation import evaluation_mode, score_rows


def _measured(value: Any) -> bool:
    return value is not None and math.isfinite(float(value))


def update_holdout_coverage(coverage: dict[str, Any], record: Mapping[str, Any]) -> None:
    """Advance coverage only for completed probes. Keep cohort and staging metadata."""
    for key, panel in (
        ("isolated_binding", "affinity_validation_isolated"),
        ("isolated_half_life", "purified_half_life_clean74"),
        ("isolated_tcell", "tcell_validation_isolated"),
        ("mechanistic_audit", "mechanistic_ko_and_cys_audit"),
        ("q1_direct_cleavage_val", "out_of_protein_holdout"),
    ):
        if record.get(key):
            coverage[panel] = "evaluated"
    if any(_measured(record.get(k)) for k in ("ppv_1to99_I_pres", "ppv_1to99_II_pres")):
        coverage["part_b_proteome_decoy_ppv"] = "evaluated"
    if record.get("cross_species_val"):
        previous = coverage.get("cross_species_holdout")
        coverage["cross_species_holdout"] = {
            **(previous if isinstance(previous, dict) else {}),
            "status": "evaluated",
        }
    if _measured((record.get("wave11_probes") or {}).get(DIA_DDA_METRIC)):
        coverage["paired_dia_vs_dda_val"] = "evaluated"


def record_holdout_coverage(manifest: dict[str, Any], record: dict[str, Any]) -> None:
    """Snapshot each completed checkpoint so later checks cannot rewrite its history."""
    current = dict(manifest["holdout_coverage"])
    update_holdout_coverage(current, record)
    manifest["holdout_coverage"] = current
    gate = (record.get("release_gates") or {}).get("gate3_generalization")
    if gate is not None:
        gate["holdout_coverage"] = current


@dataclass(frozen=True, kw_only=True)
class ProbeRows:
    ms1: Sequence[Observation] = ()
    yeast: Sequence[Observation] = ()
    nk: Sequence[Observation] = ()
    abundance: Sequence[Observation] = ()
    paired: Sequence[tuple[Any, ...]] = ()
    physical: Sequence[Observation] = ()


def _wave10(model: Any, rows: ProbeRows) -> dict[str, float]:
    results: dict[str, float] = {}
    # Detection and intensity use independent masks on the same capped cohort.
    ms1 = rows.ms1[:1024]
    if ms1:
        scores = score_rows(model, ms1)
        valid = [i for i, r in enumerate(ms1) if _measured(r.value)]
        auc = safe_auroc(np.asarray([ms1[i].value for i in valid]), scores[valid], decimals=4)
        if auc is not None:
            results["ms1_val_auroc"] = auc
        intensity = [(r.provenance or {}).get("ms1_intensity_z") for r in ms1]
        observed = [i for i, v in enumerate(intensity) if _measured(v)]
        rho = safe_spearman(
            [intensity[i] for i in observed], scores[observed], min_n=10, decimals=4
        )
        if rho is not None:
            results["ms1_val_intensity_spearman"] = rho

    def rank(key: str, cohort: list[Observation]) -> None:
        sub = [r for r in cohort[:1024] if _measured(r.value)]
        if len(sub) >= 10:
            rho = safe_spearman([r.value for r in sub], score_rows(model, sub), decimals=4)
            if rho is not None:
                results[key] = rho

    for tag, sources in (
        ("I", ("holec_2025_sct_class1_yeast",)),
        ("II", ("huisman_2023_peptide_display_mhc2", "huisman_2022_pathogen_scmhc2")),
    ):
        rank(
            f"yeast_{tag}_spearman",
            [
                r
                for r in rows.yeast
                if r.qualifier == "=" and r.value is not None and r.source in sources
            ],
        )
    for tag, endpoints in (
        ("nkg2a", ("pmhc_quantity:nk_nkg2a_cd94", "pmhc_quantity:nk_klrc1_klrd1")),
        ("nkg2c", ("pmhc_quantity:nk_nkg2c_cd94", "pmhc_quantity:nk_klrc2_klrd1")),
    ):
        rank(f"nk_{tag}_spearman", [r for r in rows.nk if r.endpoint in endpoints])
    rank(
        "qabund_val_spearman",
        [r for r in rows.abundance if r.endpoint.startswith("elution_quantity:")],
    )
    return results


def _paired_rank(model: Any, pairs: Sequence[tuple[Any, ...]]) -> float | None:
    sub = [r for r in pairs[:1024] if _measured(r[1])]
    if len(sub) < 3:
        return None
    groups = group_dia_dda_assays(
        len(sub),
        dia_assays=[r[2] if len(r) >= 4 else None for r in sub],
        dda_assays=[r[3] if len(r) >= 4 else None for r in sub],
    )
    target = np.asarray([r[1] for r in sub], dtype=np.float64)
    pred = np.empty_like(target)
    for dia, dda, indices in groups:
        for start in range(0, len(indices), 256):
            idx = indices[start : start + 256]
            peptides = [str(sub[i][0]) for i in idx]
            a, _ = model.predict_ms_intensity_component(peptides, paradigm="dia", ms_assay=dia)
            b, _ = model.predict_ms_intensity_component(peptides, paradigm="dda", ms_assay=dda)
            delta = (a - b).detach().float().cpu().numpy()
            if delta.shape != (len(idx),):
                raise ValueError("DIA/DDA prediction count does not match the validation pairs")
            pred[idx] = delta
        # Keep historical singleton behavior and remove offsets between instruments.
        if len(groups) > 1 and len(indices) >= 2:
            pred[indices] -= pred[indices].mean()
            target[indices] -= target[indices].mean()
    return safe_spearman(target, pred, decimals=4)


def _run_metrics(model: Any, rows: Sequence[Observation]) -> dict[str, float]:
    rt: dict[str, list[Observation]] = {}
    unseen: dict[str, list[Observation]] = {}
    im: dict[str, list[Observation]] = {}
    for row in rows:
        prov = row.provenance or {}
        key = str(prov.get("run_group_id") or row.source)
        if row.endpoint == "ms_quantity:retention_time":
            rt.setdefault(key, []).append(row)
            if prov.get("unseen_study_val"):
                unseen.setdefault(key, []).append(row)
        elif row.endpoint == "ms_quantity:ion_mobility":
            im.setdefault(key, []).append(row)

    results: dict[str, float] = {}
    # Use separate caps per population. Only reuse scores for identical row objects.
    rt_cache: dict[tuple[int, ...], np.ndarray] = {}

    def summarize(
        groups: dict[str, list[Observation]],
        rank_key: str,
        rmse_key: str | None = None,
        *,
        remove_charge: bool = False,
    ) -> None:
        ranks = []
        errors = []
        for group in list(groups.values())[:24]:
            sub = [r for r in group[:256] if _measured(r.value)]
            if len(sub) < 10:
                continue
            if remove_charge:
                sub = [
                    replace(
                        r,
                        provenance={
                            k: v for k, v in (r.provenance or {}).items() if k != "precursor_charge"
                        },
                    )
                    for r in sub
                ]
            y = np.asarray([r.value for r in sub], dtype=np.float64)
            if rmse_key is None:
                ids = tuple(map(id, sub))
                if ids not in rt_cache:
                    rt_cache[ids] = score_rows(model, sub, output="primary_mu")
                pred = rt_cache[ids]
            else:
                pred = score_rows(model, sub, output="primary_mu")
                errors.extend(((pred - y) ** 2).tolist())
            rho = safe_spearman(y, pred)
            if rho is not None:
                ranks.append(rho)
        if ranks:
            results[rank_key] = round(float(np.mean(ranks)), 4)
        if rmse_key and errors and np.isfinite(errors).all():
            results[rmse_key] = round(float(np.sqrt(np.mean(errors))), 4)

    summarize(rt, "rt_val_within_run_spearman")
    summarize(unseen, "rt_unseen_study_val_spearman")
    summarize(im, "im_val_within_run_spearman", "im_val_rmse_inv_k0")
    summarize(im, "im_val_no_charge_spearman", "im_val_no_charge_rmse_inv_k0", remove_charge=True)
    return results


def evaluate_probes(model: Any, rows: ProbeRows) -> dict[str, dict[str, float]]:
    with evaluation_mode(model):
        out = {"wave10_probes": _wave10(model, rows)}
        if rows.paired or rows.physical:
            metrics = _run_metrics(model, rows.physical)
            paired = _paired_rank(model, rows.paired)
            if paired is not None:
                metrics[DIA_DDA_METRIC] = paired
            out["wave11_probes"] = metrics
    return out
