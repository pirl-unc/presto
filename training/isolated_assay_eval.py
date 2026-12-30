"""Isolated per-assay-type evaluation for binding, stability, and T-cell immunogenicity.

Eliminates confounding from pooled cross-assay offsets (e.g. radioactivity vs. fluorescence
competitive IC50, clean vs. unit-suspect half_life cohorts, and T-cell assay families with
wildly different base rates) by reporting pure isolated assay slices alongside pooled metrics.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
import math
from typing import Any

import numpy as np

from ..data.modular import ENDPOINTS, observation_target

#: Canonical external-predictor training-set overlap exclusions for strictly mutually-disjoint
#: Hitlist v16 validation panels (0% Presto training overlap AND 0% external SoTA overlap).
DISJOINT_CLASS1_ELUTION_EXCL: tuple[str, ...] = (
    "netmhcpan_4_2",
    "mhcflurry_2_3",
    "mhcflurry_2_0",
    "mhcflurry_1",
    "hlapollo",
)
DISJOINT_CLASS2_ELUTION_EXCL: tuple[str, ...] = ("netmhciipan_4_3",)
DISJOINT_CLASS1_BA_EXCL: tuple[str, ...] = (
    "netmhcpan_4_2",
    "mhcflurry_2_3",
    "mhcflurry_2_0",
    "mhcflurry_1",
    "kim2014",
)
DISJOINT_CLASS2_BA_EXCL: tuple[str, ...] = ("netmhciipan_4_3",)
DISJOINT_CLASS1_TCELL_EXCL: tuple[str, ...] = (
    "netmhcpan_4_2",
    "mhcflurry_2_3",
    "mhcflurry_2_0",
    "mhcflurry_1",
    "tlimm_2024",
)
DISJOINT_CLASS2_TCELL_EXCL: tuple[str, ...] = ("netmhciipan_4_3",)

#: Fixed canonical seeds for mutually-disjoint elution decoy sampling so multi-seed runs and
#: pinned external SoTA baselines always evaluate the exact same peptide/decoy sets.
DISJOINT_ELUTION_SEEDS: dict[str, int] = {
    "sa_i": 202612291,
    "sa_ii": 202612292,
    "ma_i": 202612293,
    "ma_ii": 202612294,
}

#: Single source of truth for mutually-disjoint Hitlist v16 elution validation suites
#: (every suite strictly >100 positives, 0% Presto train overlap, 0% external SoTA overlap).
DISJOINT_ELUTION_SUITE_SPECS: dict[str, dict[str, Any]] = {
    "sa_i": {
        "max_alleles": 12,
        "max_pos_per_allele": 80,
        "min_pos_per_allele": 15,
        "min_len": 8,
        "max_len": 14,
        "k_neg": 99,
        "seed": DISJOINT_ELUTION_SEEDS["sa_i"],
        "excluded_tool_tags": DISJOINT_CLASS1_ELUTION_EXCL,
        "human_only": True,
        "classical_only": True,
    },
    "sa_ii": {
        "max_alleles": 12,
        "max_pos_per_allele": 60,
        "min_pos_per_allele": 15,
        "min_len": 9,
        "max_len": 30,
        "k_neg": 99,
        "seed": DISJOINT_ELUTION_SEEDS["sa_ii"],
        "excluded_tool_tags": DISJOINT_CLASS2_ELUTION_EXCL,
        "human_only": True,
    },
    "ma_i": {
        "max_bags": 6,
        "max_pos_per_bag": 40,
        "min_pos_per_bag": 30,
        "min_len": 8,
        "max_len": 14,
        "max_alleles": 12,
        "k_neg": 99,
        "seed": DISJOINT_ELUTION_SEEDS["ma_i"],
        "excluded_tool_tags": DISJOINT_CLASS1_ELUTION_EXCL,
        "human_only": True,
    },
    "ma_ii": {
        "max_bags": 8,
        "max_pos_per_bag": 150,
        "min_pos_per_bag": 20,
        "min_len": 9,
        "max_len": 30,
        "max_alleles": 24,
        "k_neg": 99,
        "seed": DISJOINT_ELUTION_SEEDS["ma_ii"],
        "excluded_tool_tags": DISJOINT_CLASS2_ELUTION_EXCL,
        "human_only": True,
    },
}


#: Minimum sample/positive count strictly required for any headline validation panel (>100).
HEADLINE_MIN_SAMPLES: int = 101


def require_parquet_columns(
    table: Any,
    required_columns: Iterable[str],
    *,
    context: str = "parquet table",
) -> None:
    """Fail loudly if any required column is missing from an Arrow table (prevents 0-row typos)."""
    names = set(getattr(table, "column_names", None) or getattr(table.schema, "names", ()))
    missing = sorted(set(required_columns) - names)
    if missing:
        raise ValueError(
            f"{context} is missing required column(s): {missing}; available={sorted(names)}"
        )


def validate_headline_disjoint_panel(
    panel_name: str,
    *,
    n_samples: int,
    external_disjoint_verified: bool,
    min_samples: int = HEADLINE_MIN_SAMPLES,
) -> tuple[bool, str]:
    """Return ``(eligible, reason)`` enforcing >100 samples AND verified external disjointness."""
    if not external_disjoint_verified:
        return False, f"{panel_name}: not verified disjoint from external SoTA training archive"
    if int(n_samples) < int(min_samples):
        return (
            False,
            f"{panel_name}: n={int(n_samples)} < {int(min_samples)} (requires >100 samples)",
        )
    return True, "ok"


def _overlap_tags_hit(raw_tags: Any, excl_set: set[str]) -> bool:
    """Return True if ``raw_tags`` hits any excluded external-predictor tag (or ``'*'``)."""
    if not excl_set or raw_tags is None:
        return False
    if isinstance(raw_tags, str):
        tags = [
            t.strip().lower()
            for t in raw_tags.split(",")
            if t.strip() and t.strip().lower() not in ("none", "no_overlap", "disjoint")
        ]
    elif isinstance(raw_tags, Iterable):
        tags = [
            str(t).strip().lower()
            for t in raw_tags
            if str(t).strip() and str(t).strip().lower() not in ("none", "no_overlap", "disjoint")
        ]
    else:
        return False
    if not tags:
        return False
    if "*" in excl_set:
        return True
    return any(t in excl_set for t in tags)


def _is_human_mhc(mhc_obj: Any) -> bool:
    sp = str(getattr(mhc_obj, "species", None) or "").strip().lower()
    if sp in ("human", "homo sapiens", "homo_sapiens"):
        return True
    prov = getattr(mhc_obj, "provenance", None) or {}
    al = str(
        prov.get("allele") or prov.get("mhc_name") or getattr(mhc_obj, "name", None) or ""
    ).upper()
    return al.startswith("HLA-")


def _is_classical_human_mhc(mhc_obj: Any) -> bool:
    """Return True for classical polymorphic HLA-A/B/C/DR/DQ/DP (excludes HLA-E/F/G/H Ib)."""
    if not _is_human_mhc(mhc_obj):
        return False
    prov = getattr(mhc_obj, "provenance", None) or {}
    al = str(
        prov.get("allele") or prov.get("mhc_name") or getattr(mhc_obj, "name", None) or ""
    ).upper()
    return any(tok in al for tok in ("HLA-A*", "HLA-B*", "HLA-C*", "HLA-DR", "HLA-DQ", "HLA-DP"))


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
    exclude_mixed: bool = True,
) -> dict[str, dict[str, Any]]:
    """Compute exact & censored metrics isolated by (mhc_class, endpoint, mechanism, detector)."""
    cutoff_log10 = math.log10(float(cutoff_nm))
    exact_groups: dict[str, list[tuple[float, float]]] = defaultdict(list)
    cens_groups: dict[str, list[tuple[int, float]]] = defaultdict(list)

    for row, pred in zip(rows, pred_log10_nm, strict=True):
        ep = row.endpoint
        if row.value is None or ep not in ENDPOINTS or ENDPOINTS[ep].unit != "nM":
            continue
        if exclude_mixed and ep == "affinity_mixed":
            continue
        cls = _mhc_class_of(row)
        mech, det = _assay_mech_det(row)
        key = f"{cls}__{ep}__{mech}__{det}"
        q = row.qualifier
        y_l10 = observation_target(row)
        p_val = float(pred)

        prov = getattr(row, "provenance", None) or {}
        raw_vlo = prov.get("value_low")
        raw_vhi = prov.get("value_high")
        has_vlo = raw_vlo is not None and not isinstance(raw_vlo, bool) and float(raw_vlo) > 0.0
        has_vhi = raw_vhi is not None and not isinstance(raw_vhi, bool) and float(raw_vhi) > 0.0
        is_interval = (
            has_vlo
            or has_vhi
            or str(prov.get("measurement_resolution") or "").strip().lower()
            in ("interval", "interval_left_outer", "interval_right_outer")
        )
        if is_interval:
            # Exclude category/band edges from point-only regression/rank (#1837/#1838);
            # include in binary <=cutoff_nm only when the entire interval lies on one side.
            if has_vhi and float(raw_vhi) <= float(cutoff_nm):
                cens_groups[key].append((1, p_val))
            elif has_vlo and float(raw_vlo) > float(cutoff_nm):
                cens_groups[key].append((0, p_val))
            continue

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
    by_assay: dict[str, list[int]] = {}
    by_assay_all: dict[str, list[int]] = {}
    for i, r in enumerate(valid):
        ep = str(getattr(r, "endpoint", None) or "unknown").strip().lower()
        am = getattr(r, "assay_method", None)
        meth = str(getattr(am, "mechanism", None) or "unknown").strip().lower()
        det = str(getattr(am, "detector", None) or "unknown").strip().lower()
        a_key = f"{ep}__{meth}__{det}"
        by_assay_all.setdefault(a_key, []).append(i)
        if quals[i] == "=" and math.isfinite(float(y_l10[i])):
            by_assay.setdefault(a_key, []).append(i)
    assay_summary: dict[str, dict[str, Any]] = {}
    for a_key, idxs in sorted(by_assay.items()):
        if len(idxs) < 10:
            continue
        ya = y_l10[idxs]
        pa = preds[idxs]
        a_cls_y: list[int] = []
        a_cls_p: list[float] = []
        for ii in by_assay_all.get(a_key, ()):
            yi = float(y_l10[ii])
            if not math.isfinite(yi) or not math.isfinite(float(preds[ii])):
                continue
            qi = quals[ii]
            if qi == "=":
                a_cls_y.append(1 if yi <= cutoff else 0)
                a_cls_p.append(-float(preds[ii]))
            elif qi in ("<", "<=") and yi <= cutoff:
                a_cls_y.append(1)
                a_cls_p.append(-float(preds[ii]))
            elif qi in (">", ">=") and yi >= cutoff:
                a_cls_y.append(0)
                a_cls_p.append(-float(preds[ii]))
        entry_a: dict[str, Any] = {
            "n_total": len(by_assay_all.get(a_key, ())),
            "n_exact": len(idxs),
            "n_unique_peptides_exact": len({str(valid[ii].peptide).upper() for ii in idxs}),
            "n_unique_alleles_exact": len(
                {(valid[ii].mhc[0].groove1, valid[ii].mhc[0].groove2) for ii in idxs}
            ),
            "spearman": _safe_spearman(ya, pa),
            "pearson": _safe_pearson(ya, pa),
            "rmse_log10_nm": round(float(np.sqrt(np.mean((pa - ya) ** 2))), 4),
            "bias_log10_nm": round(float(np.mean(pa - ya)), 4),
        }
        if a_cls_y:
            ayb = np.asarray(a_cls_y, dtype=int)
            apb = np.asarray(a_cls_p, dtype=np.float64)
            entry_a["n_500nm"] = len(a_cls_y)
            entry_a["n_pos_500nm"] = int(sum(a_cls_y))
            entry_a["auroc_500nm"] = _safe_auroc(ayb, apb)
            entry_a["auprc_500nm"] = _safe_auprc(ayb, apb)
        assay_summary[a_key] = entry_a
    if assay_summary:
        res["by_assay"] = assay_summary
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


def evaluate_native_tcell_panel(
    model: Any,
    rows: Sequence[Any],
    *,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Evaluate Hitlist native held-out ``receptor_assays`` via within-family macro AUROC/AUPRC.

    Strictly avoids Simpson's Paradox across assay families (``th1_cytokine``, ``tcr_binding``,
    ``cytotoxicity``, ``proliferation``, ``activation_aim``, ``degranulation``, etc.).
    """
    import torch

    valid = [
        r
        for r in rows
        if getattr(r, "value", None) is not None
        and math.isfinite(float(r.value))
        and getattr(r, "mhc", ())
        and len(str(getattr(r, "peptide", "") or "")) >= 5
    ]
    if not valid:
        return {}
    was_training = bool(getattr(model, "training", False))
    model.eval()
    scores_l: list[np.ndarray] = []
    try:
        with torch.inference_mode():
            for i0 in range(0, len(valid), max(1, int(batch_size))):
                ch = valid[i0 : i0 + max(1, int(batch_size))]
                fb = model.forward_batch(ch, compute_receptors=False)
                scores_l.append(fb["primary_values"].detach().float().cpu().numpy())
    finally:
        model.train(was_training)
    scores = np.concatenate(scores_l, axis=0) if scores_l else np.zeros((0,), dtype=np.float64)
    labels = np.asarray([1 if float(r.value) >= 0.5 else 0 for r in valid], dtype=int)

    by_fam: dict[str, list[int]] = {}
    for i, r in enumerate(valid):
        if not math.isfinite(float(scores[i])):
            continue
        tt = getattr(r, "tcell_track", None)
        fam = (
            str(getattr(tt, "family", None) or "")
            if tt is not None
            else str(getattr(r, "endpoint", None) or "unknown")
        )
        if not fam:
            fam = str(getattr(r, "endpoint", None) or "unknown")
        by_fam.setdefault(fam, []).append(i)

    families: dict[str, dict[str, Any]] = {}
    aucs: list[float] = []
    auprcs: list[float] = []
    for fam, idxs in sorted(by_fam.items()):
        yf = labels[idxs]
        sf = scores[idxs]
        n_pos = int(yf.sum())
        n_neg = int(len(yf) - n_pos)
        if n_pos >= 5 and n_neg >= 5:
            au = _safe_auroc(yf, sf)
            ap = _safe_auprc(yf, sf)
            families[fam] = {
                "n": len(idxs),
                "n_pos": n_pos,
                "auroc": au,
                "auprc": ap,
            }
            if au is not None:
                aucs.append(float(au))
            if ap is not None:
                auprcs.append(float(ap))
    if not families:
        return {}
    return {
        "n_total": len(valid),
        "n_unique_peptides": len({str(r.peptide).upper() for r in valid}),
        "n_families": len(families),
        "macro_auroc": round(float(np.mean(aucs)), 4) if aucs else None,
        "macro_auprc": round(float(np.mean(auprcs)), 4) if auprcs else None,
        "by_family": families,
    }


def build_v16_largen_elution_suite(
    elut_pool: Any,
    otf_sampler: Any,
    *,
    max_alleles: int = 20,
    max_pos_per_allele: int = 100,
    min_pos_per_allele: int = 15,
    min_len: int = 8,
    max_len: int = 35,
    k_neg: int = 99,
    seed: int = 42,
    excluded_tool_tags: Sequence[str] = (),
    human_only: bool = False,
    classical_only: bool = False,
) -> list[dict[str, Any]]:
    """Build a deterministic Large-N single-allele unseen-study validation elution suite.

    Draws strictly from ``elut_pool`` (Hitlist ``v16`` ``split="validation"``, zero ``TEST``
    access) and pairs each allele's unique positive peptides with ``k_neg`` length-matched,
    I/L-disjoint proteome decoys (neutral zero-flank context for both positives & decoys so
    flank missingness cannot leak). When ``excluded_tool_tags`` is non-empty, filters out any
    row whose ``training_set_overlap`` intersects ``excluded_tool_tags`` (or any overlap when
    ``"*"`` is present) to yield a strictly mutually-disjoint benchmark.
    """
    import random

    if elut_pool is None or len(elut_pool) == 0 or otf_sampler is None:
        return []

    def _il(s: str) -> str:
        return s.upper().replace("I", "L")

    excl_set = {str(t).strip().lower() for t in excluded_tool_tags if str(t or "").strip()}

    # Fast C++ Arrow scan for single-allele rows (handles 858k Class I rows in <0.15s!)
    by_al_peps: dict[Any, dict[str, int]] = {}
    if hasattr(elut_pool, "has_column") and elut_pool.has_column("mhc_ids"):
        if excl_set and not elut_pool.has_column("training_set_overlap"):
            raise ValueError(
                "Cannot build externally-disjoint elution suite: pool is missing "
                "'training_set_overlap' column (failing closed)."
            )
        mhc_col = elut_pool.column_pylist("mhc_ids")
        pep_col = elut_pool.column_pylist("peptide")
        ov_col = elut_pool.column_pylist("training_set_overlap") if excl_set else None
        for idx, (mids, pep_raw) in enumerate(zip(mhc_col, pep_col, strict=True)):
            if not mids or len(mids) != 1 or not pep_raw:
                continue
            if ov_col is not None and _overlap_tags_hit(ov_col[idx], excl_set):
                continue
            pep = str(pep_raw).strip().upper()
            if len(pep) < int(min_len) or len(pep) > int(max_len):
                continue
            al_id = mids[0]
            slot = by_al_peps.setdefault(al_id, {})
            il_k = _il(pep)
            if il_k not in slot:
                slot[il_k] = idx
    else:
        step = max(1, len(elut_pool) // 60_000)
        for idx in range(0, len(elut_pool), step):
            r = elut_pool[idx]
            if len(getattr(r, "mhc", ())) != 1:
                continue
            if excl_set:
                prov_r = getattr(r, "provenance", None) or {}
                if "training_set_overlap" not in prov_r:
                    raise ValueError(
                        "Cannot build externally-disjoint elution suite: observation provenance "
                        "is missing 'training_set_overlap' (failing closed)."
                    )
                if _overlap_tags_hit(prov_r.get("training_set_overlap"), excl_set):
                    continue
            m0 = r.mhc[0]
            if not m0.groove1:
                continue
            pep = str(r.peptide).strip().upper()
            if len(pep) < int(min_len) or len(pep) > int(max_len):
                continue
            al_k = (m0.groove1, m0.groove2)
            slot = by_al_peps.setdefault(al_k, {})
            il_k = _il(pep)
            if il_k not in slot:
                slot[il_k] = idx

    ranked_all = sorted(
        [
            (al_k, pep_map)
            for al_k, pep_map in by_al_peps.items()
            if len(pep_map) >= min_pos_per_allele
        ],
        key=lambda x: (-len(x[1]), str(x[0])),
    )
    if human_only or classical_only:
        ranked_h = []
        for al_k, pep_map in ranked_all:
            sample_obs = elut_pool[next(iter(pep_map.values()))]
            if not sample_obs.mhc:
                continue
            m_ok = (
                _is_classical_human_mhc(sample_obs.mhc[0])
                if classical_only
                else _is_human_mhc(sample_obs.mhc[0])
            )
            if m_ok:
                ranked_h.append((al_k, pep_map))
            if len(ranked_h) >= int(max_alleles):
                break
        ranked = ranked_h
    else:
        ranked = ranked_all[: int(max_alleles)]
    if not ranked:
        return []

    rng = random.Random(int(seed))
    suite: list[dict[str, Any]] = []
    seen_grooves: set[tuple[str, str]] = set()
    for _al_k, pep_map in ranked:
        all_il = set(pep_map.keys())
        sorted_items = sorted(pep_map.items(), key=lambda x: x[0])
        if len(sorted_items) > int(max_pos_per_allele):
            chosen_items = rng.sample(sorted_items, int(max_pos_per_allele))
        else:
            chosen_items = sorted_items
        chosen_indices = [idx for _, idx in chosen_items]
        pos_obs_raw = [elut_pool[idx] for idx in chosen_indices]
        if not pos_obs_raw or not pos_obs_raw[0].mhc:
            continue
        m_obj = pos_obs_raw[0].mhc[0]
        g_key = (m_obj.groove1, m_obj.groove2)
        if not m_obj.groove1 or g_key in seen_grooves:
            continue
        seen_grooves.add(g_key)
        pos_peps = [str(r.peptide).strip().upper() for r in pos_obs_raw]
        pos_flanks = [
            (
                str(getattr(r.context, "source_n", "") or "").strip().upper(),
                str(getattr(r.context, "source_c", "") or "").strip().upper(),
            )
            for r in pos_obs_raw
        ]
        prot_key = (
            otf_sampler._resolve_proteome_key(pos_obs_raw[0])
            if hasattr(otf_sampler, "_resolve_proteome_key")
            else otf_sampler.default_proteome
        )
        dec_peps: list[str] = []
        dec_flanks: list[tuple[str, str]] = []
        used_dec_il: set[str] = set(all_il)
        for p_str in pos_peps:
            p_len = len(p_str)
            got_n = 0
            tries = 0
            while got_n < int(k_neg) and tries < int(k_neg) * 4:
                tries += 1
                got = otf_sampler._sample_uniform_proteome(prot_key, (p_len,), rng)
                if got is None:
                    break
                d_pep = str(got[1]).strip().upper()
                d_il = _il(d_pep)
                if d_il in used_dec_il:
                    continue
                used_dec_il.add(d_il)
                dec_peps.append(d_pep)
                dec_flanks.append(
                    (
                        str(got[2] or "").strip().upper(),
                        str(got[3] or "").strip().upper(),
                    )
                )
                got_n += 1
        if len(dec_peps) < len(pos_peps) * 10:
            continue
        prov = getattr(m_obj, "provenance", None) or {}
        al_label = str(
            prov.get("allele")
            or prov.get("mhc_name")
            or getattr(m_obj, "name", None)
            or f"mhc_{len(suite)}"
        )
        suite.append(
            {
                "allele": al_label,
                "mhc": m_obj,
                "positives": tuple(pos_peps),
                "decoys": tuple(dec_peps),
                "pos_flanks": tuple(pos_flanks),
                "dec_flanks": tuple(dec_flanks),
            }
        )
    return suite


def evaluate_largen_elution_suite(
    model: Any,
    suite: Sequence[dict[str, Any]],
    *,
    batch_size: int = 1024,
) -> dict[str, Any]:
    """Evaluate a Large-N ``v16`` unseen-study elution validation suite (1:99 + top-0.1%)."""
    import torch

    from ..data.modular import Context, Observation

    if not suite:
        return {}
    was_training = bool(getattr(model, "training", False))
    model.eval()
    per_allele: dict[str, dict[str, Any]] = {}
    ppv99_pres_l: list[float] = []
    ppv99_phys_l: list[float] = []
    auroc_pres_l: list[float] = []
    auprc_pres_l: list[float] = []
    top01_pres_l: list[float] = []
    tot_pos = 0
    tot_dec = 0
    try:
        with torch.inference_mode():
            for entry in suite:
                al = str(entry["allele"])
                m_obj = entry["mhc"]
                pos_peps = entry["positives"]
                dec_peps = entry["decoys"]
                n_pos = len(pos_peps)
                n_dec = len(dec_peps)
                if n_pos == 0 or n_dec == 0:
                    continue
                all_peps = [*pos_peps, *dec_peps]
                pres_parts: list[np.ndarray] = []
                phys_parts: list[np.ndarray] = []
                for s0 in range(0, len(all_peps), max(1, int(batch_size))):
                    ch_peps = all_peps[s0 : s0 + max(1, int(batch_size))]
                    obs_ch = [
                        Observation(
                            observation_id=f"v16el:{al}:{s0 + j}",
                            source="v16_largen_val",
                            endpoint="elution_observation",
                            peptide=p_s,
                            mhc=(m_obj,),
                            context=Context(),
                            split="validation",
                            value=None,
                        )
                        for j, p_s in enumerate(ch_peps)
                    ]
                    fb = model.forward_batch(obs_ch, compute_receptors=False, surface_only=True)
                    pres_parts.append(fb["row_pres_mu"].detach().float().cpu().numpy())
                    phys_t = fb.get("row_log_n_surface_physics")
                    if isinstance(phys_t, torch.Tensor):
                        phys_parts.append(phys_t.detach().float().cpu().numpy())
                y = np.zeros(n_pos + n_dec, dtype=int)
                y[:n_pos] = 1
                s_pres = np.concatenate(pres_parts, axis=0)
                ord_p = np.argsort(-s_pres, kind="mergesort")
                ppv99 = float(y[ord_p[:n_pos]].mean())
                k01 = max(1, int(round(0.001 * (n_pos + n_dec))))
                ppv01 = float(y[ord_p[:k01]].mean())
                au = _safe_auroc(y, s_pres)
                ap = _safe_auprc(y, s_pres)
                ppv99_pres_l.append(ppv99)
                top01_pres_l.append(ppv01)
                if au is not None:
                    auroc_pres_l.append(float(au))
                if ap is not None:
                    auprc_pres_l.append(float(ap))
                ppv99_ph: float | None = None
                if phys_parts:
                    s_phys = np.concatenate(phys_parts, axis=0)
                    ord_ph = np.argsort(-s_phys, kind="mergesort")
                    ppv99_ph = float(y[ord_ph[:n_pos]].mean())
                    ppv99_phys_l.append(ppv99_ph)
                per_allele[al] = {
                    "n_pos": n_pos,
                    "n_dec": n_dec,
                    "ppv_1to99_pres": round(ppv99, 4),
                    "ppv_top0_1pct_pres": round(ppv01, 4),
                    "auroc_pres": au,
                    "auprc_pres": ap,
                    "ppv_1to99_physics": round(ppv99_ph, 4) if ppv99_ph is not None else None,
                    "mean_pos_pres_logit": round(float(np.mean(s_pres[:n_pos])), 4),
                }
                tot_pos += n_pos
                tot_dec += n_dec
    finally:
        model.train(was_training)
    if not ppv99_pres_l:
        return {}
    pos_mu_l = [
        float(v["mean_pos_pres_logit"])
        for v in per_allele.values()
        if v.get("mean_pos_pres_logit") is not None
    ]
    return {
        "n_alleles": len(ppv99_pres_l),
        "n_pos": tot_pos,
        "n_dec": tot_dec,
        "ppv_1to99_pres": round(float(np.mean(ppv99_pres_l)), 4),
        "ppv_top0_1pct_pres": round(float(np.mean(top01_pres_l)), 4),
        "auroc_pres": round(float(np.mean(auroc_pres_l)), 4) if auroc_pres_l else None,
        "auprc_pres": round(float(np.mean(auprc_pres_l)), 4) if auprc_pres_l else None,
        "ppv_1to99_physics": (round(float(np.mean(ppv99_phys_l)), 4) if ppv99_phys_l else None),
        "mean_pos_pres_logit": round(float(np.mean(pos_mu_l)), 4) if pos_mu_l else None,
        "per_allele": per_allele,
    }


def _locus_group_of_allele(name: str) -> str:
    s = str(name or "").upper()
    if s.startswith("HLA-A"):
        return "HLA-A"
    if s.startswith("HLA-B"):
        return "HLA-B"
    if s.startswith("HLA-C"):
        return "HLA-C"
    if s.startswith("HLA-DR"):
        return "HLA-DR"
    if s.startswith("HLA-DQ"):
        return "HLA-DQ"
    if s.startswith("HLA-DP"):
        return "HLA-DP"
    return "other"


def build_v16_multiallele_elution_suite(
    elut_pool: Any,
    otf_sampler: Any,
    *,
    max_bags: int = 12,
    max_pos_per_bag: int = 100,
    min_pos_per_bag: int = 30,
    min_len: int = 8,
    max_len: int = 35,
    min_alleles: int = 2,
    max_alleles: int = 12,
    k_neg: int = 99,
    seed: int = 42,
    excluded_tool_tags: Sequence[str] = (),
    human_only: bool = False,
) -> list[dict[str, Any]]:
    """Build a deterministic Large-N multi-allele unseen-study validation elution suite.

    Groups strictly held-out ``v16`` validation rows with ``min_alleles <= |A| <= max_alleles``
    by their exact allele set (e.g. 4–6 allele diploid human cell lines / patient tissues),
    pairing each bag's unique positives with ``k_neg`` length-matched I/L-disjoint proteome
    decoys under neutral zero-flank context so bag PPV and allele deconvolution can be
    measured cleanly online with zero ``TEST`` access. When ``excluded_tool_tags`` is non-empty,
    filters out rows whose ``training_set_overlap`` intersects ``excluded_tool_tags``.
    """
    import random

    if elut_pool is None or len(elut_pool) == 0 or otf_sampler is None:
        return []

    def _il(s: str) -> str:
        return s.upper().replace("I", "L")

    excl_set = {str(t).strip().lower() for t in excluded_tool_tags if str(t or "").strip()}

    by_bag_peps: dict[tuple[Any, ...], dict[str, int]] = {}
    if hasattr(elut_pool, "has_column") and elut_pool.has_column("mhc_ids"):
        if excl_set and not elut_pool.has_column("training_set_overlap"):
            raise ValueError(
                "Cannot build externally-disjoint multi-allele elution suite: pool is missing "
                "'training_set_overlap' column (failing closed)."
            )
        mhc_col = elut_pool.column_pylist("mhc_ids")
        pep_col = elut_pool.column_pylist("peptide")
        ov_col = elut_pool.column_pylist("training_set_overlap") if excl_set else None
        for idx, (mids, pep_raw) in enumerate(zip(mhc_col, pep_col, strict=True)):
            if not mids or not (int(min_alleles) <= len(mids) <= int(max_alleles)) or not pep_raw:
                continue
            if ov_col is not None and _overlap_tags_hit(ov_col[idx], excl_set):
                continue
            pep = str(pep_raw).strip().upper()
            if len(pep) < int(min_len) or len(pep) > int(max_len):
                continue
            bag_k = tuple(sorted(int(x) for x in mids))
            slot = by_bag_peps.setdefault(bag_k, {})
            il_k = _il(pep)
            if il_k not in slot:
                slot[il_k] = idx
    else:
        step = max(1, len(elut_pool) // 60_000)
        for idx in range(0, len(elut_pool), step):
            r = elut_pool[idx]
            ms = getattr(r, "mhc", ())
            if not (int(min_alleles) <= len(ms) <= int(max_alleles)):
                continue
            if excl_set:
                prov_r = getattr(r, "provenance", None) or {}
                if "training_set_overlap" not in prov_r:
                    raise ValueError(
                        "Cannot build externally-disjoint multi-allele elution suite: observation "
                        "provenance is missing 'training_set_overlap' (failing closed)."
                    )
                if _overlap_tags_hit(prov_r.get("training_set_overlap"), excl_set):
                    continue
            if not all(m.groove1 for m in ms):
                continue
            pep = str(r.peptide).strip().upper()
            if len(pep) < int(min_len) or len(pep) > int(max_len):
                continue
            bag_k = tuple(sorted((m.groove1, m.groove2) for m in ms))
            slot = by_bag_peps.setdefault(bag_k, {})
            il_k = _il(pep)
            if il_k not in slot:
                slot[il_k] = idx

    ranked_all = sorted(
        [
            (bk, pep_map)
            for bk, pep_map in by_bag_peps.items()
            if len(pep_map) >= int(min_pos_per_bag)
        ],
        key=lambda x: (-len(x[1]), str(x[0])),
    )
    if human_only:
        ranked_h = []
        for bk, pep_map in ranked_all:
            sample_obs = elut_pool[next(iter(pep_map.values()))]
            if sample_obs.mhc and all(_is_human_mhc(m) for m in sample_obs.mhc):
                ranked_h.append((bk, pep_map))
            if len(ranked_h) >= int(max_bags):
                break
        ranked = ranked_h
    else:
        ranked = ranked_all[: int(max_bags)]
    if not ranked:
        return []

    rng = random.Random(int(seed))
    suite: list[dict[str, Any]] = []
    seen_bags: set[tuple[tuple[str, str], ...]] = set()
    for _bk, pep_map in ranked:
        all_il = set(pep_map.keys())
        sorted_items = sorted(pep_map.items(), key=lambda x: x[0])
        if len(sorted_items) > int(max_pos_per_bag):
            chosen_items = rng.sample(sorted_items, int(max_pos_per_bag))
        else:
            chosen_items = sorted_items
        chosen_indices = [idx for _, idx in chosen_items]
        pos_obs_raw = [elut_pool[idx] for idx in chosen_indices]
        if not pos_obs_raw or len(pos_obs_raw[0].mhc) < int(min_alleles):
            continue
        mhc_tuple = tuple(pos_obs_raw[0].mhc)
        g_bag = tuple(sorted((m.groove1, m.groove2) for m in mhc_tuple))
        if not all(g[0] for g in g_bag) or g_bag in seen_bags:
            continue
        seen_bags.add(g_bag)
        pos_peps = [str(r.peptide).strip().upper() for r in pos_obs_raw]
        pos_flanks = [
            (
                str(getattr(r.context, "source_n", "") or "").strip().upper(),
                str(getattr(r.context, "source_c", "") or "").strip().upper(),
            )
            for r in pos_obs_raw
        ]
        prot_key = (
            otf_sampler._resolve_proteome_key(pos_obs_raw[0])
            if hasattr(otf_sampler, "_resolve_proteome_key")
            else otf_sampler.default_proteome
        )
        dec_peps: list[str] = []
        dec_flanks: list[tuple[str, str]] = []
        used_dec_il: set[str] = set(all_il)
        for p_str in pos_peps:
            p_len = len(p_str)
            got_n = 0
            tries = 0
            while got_n < int(k_neg) and tries < int(k_neg) * 4:
                tries += 1
                got = otf_sampler._sample_uniform_proteome(prot_key, (p_len,), rng)
                if got is None:
                    break
                d_pep = str(got[1]).strip().upper()
                d_il = _il(d_pep)
                if d_il in used_dec_il:
                    continue
                used_dec_il.add(d_il)
                dec_peps.append(d_pep)
                dec_flanks.append(
                    (
                        str(got[2] or "").strip().upper(),
                        str(got[3] or "").strip().upper(),
                    )
                )
                got_n += 1
        if len(dec_peps) < len(pos_peps) * 10:
            continue
        al_labels: list[str] = []
        for idx_m, m_o in enumerate(mhc_tuple):
            prov = getattr(m_o, "provenance", None) or {}
            al_labels.append(
                str(
                    prov.get("allele")
                    or prov.get("mhc_name")
                    or getattr(m_o, "name", None)
                    or f"al_{idx_m}"
                )
            )
        suite.append(
            {
                "bag_id": f"bag_{len(suite)}_{len(mhc_tuple)}al",
                "alleles": tuple(al_labels),
                "mhc": mhc_tuple,
                "positives": tuple(pos_peps),
                "decoys": tuple(dec_peps),
                "pos_flanks": tuple(pos_flanks),
                "dec_flanks": tuple(dec_flanks),
            }
        )
    return suite


def evaluate_multiallele_elution_suite(
    model: Any,
    suite: Sequence[dict[str, Any]],
    *,
    batch_size: int = 512,
) -> dict[str, Any]:
    """Evaluate multi-allele unseen-study elution PPV, calibration, and allele deconvolution."""
    import torch

    from ..data.modular import Context, Observation

    if not suite:
        return {}
    was_training = bool(getattr(model, "training", False))
    model.eval()
    per_bag: dict[str, dict[str, Any]] = {}
    ppv99_l: list[float] = []
    top01_l: list[float] = []
    auroc_l: list[float] = []
    auprc_l: list[float] = []
    pos_mu_l: list[float] = []
    top1_resp_l: list[float] = []
    norm_ent_l: list[float] = []
    locus_totals: dict[str, float] = {}
    tot_pos = 0
    tot_dec = 0
    try:
        with torch.inference_mode():
            for entry in suite:
                bag_id = str(entry["bag_id"])
                al_labels = tuple(entry["alleles"])
                mhc_bag = tuple(entry["mhc"])
                n_al = len(mhc_bag)
                pos_peps = entry["positives"]
                dec_peps = entry["decoys"]
                n_pos = len(pos_peps)
                n_dec = len(dec_peps)
                if n_pos == 0 or n_dec == 0 or n_al < 2:
                    continue
                all_peps = [*pos_peps, *dec_peps]
                pres_parts: list[np.ndarray] = []
                pos_w_rows: list[np.ndarray] = []
                for s0 in range(0, len(all_peps), max(1, int(batch_size))):
                    ch_peps = all_peps[s0 : s0 + max(1, int(batch_size))]
                    obs_ch = [
                        Observation(
                            observation_id=f"v16ma:{bag_id}:{s0 + j}",
                            source="v16_multiallele_val",
                            endpoint="elution_observation",
                            peptide=p_s,
                            mhc=mhc_bag,
                            context=Context(),
                            split="validation",
                            value=None,
                        )
                        for j, p_s in enumerate(ch_peps)
                    ]
                    fb = model.forward_batch(obs_ch, compute_receptors=False, surface_only=True)
                    pres_parts.append(fb["row_pres_mu"].detach().float().cpu().numpy())
                    # Extract per-allele deconvolution responsibilities for positive slice
                    if s0 < n_pos:
                        n_take = min(len(ch_peps), n_pos - s0)
                        cw = fb.get("c_pres_weights")
                        if isinstance(cw, torch.Tensor) and int(cw.numel()) >= n_take * n_al:
                            w_np = (
                                cw[: n_take * n_al]
                                .detach()
                                .float()
                                .cpu()
                                .numpy()
                                .reshape(n_take, n_al)
                            )
                            pos_w_rows.append(w_np)
                y = np.zeros(n_pos + n_dec, dtype=int)
                y[:n_pos] = 1
                s_pres = np.concatenate(pres_parts, axis=0)
                ord_p = np.argsort(-s_pres, kind="mergesort")
                ppv99 = float(y[ord_p[:n_pos]].mean())
                k01 = max(1, int(round(0.001 * (n_pos + n_dec))))
                ppv01 = float(y[ord_p[:k01]].mean())
                au = _safe_auroc(y, s_pres)
                ap = _safe_auprc(y, s_pres)
                pos_mu = float(np.mean(s_pres[:n_pos]))
                ppv99_l.append(ppv99)
                top01_l.append(ppv01)
                pos_mu_l.append(pos_mu)
                if au is not None:
                    auroc_l.append(float(au))
                if ap is not None:
                    auprc_l.append(float(ap))
                bag_rec: dict[str, Any] = {
                    "n_alleles": n_al,
                    "alleles": list(al_labels),
                    "n_pos": n_pos,
                    "n_dec": n_dec,
                    "ppv_1to99_pres": round(ppv99, 4),
                    "ppv_top0_1pct_pres": round(ppv01, 4),
                    "auroc_pres": au,
                    "auprc_pres": ap,
                    "mean_pos_pres_logit": round(pos_mu, 4),
                }
                if pos_w_rows:
                    w_mat = np.concatenate(pos_w_rows, axis=0)
                    w_clip = np.clip(w_mat, 1e-8, 1.0)
                    top1_r = float(np.mean(np.max(w_mat, axis=1)))
                    nent_r = float(np.mean(-np.sum(w_clip * np.log(w_clip), axis=1)) / np.log(n_al))
                    top1_resp_l.append(top1_r)
                    norm_ent_l.append(nent_r)
                    bag_rec["mean_top1_allele_resp"] = round(top1_r, 4)
                    bag_rec["mean_resp_norm_entropy"] = round(nent_r, 4)
                    # Track soft locus shares when bag contains HLA-A/B/C or DR/DQ/DP
                    loc_sum = np.sum(w_mat, axis=0)
                    bag_loc: dict[str, float] = {}
                    for a_i, al_name in enumerate(al_labels):
                        lg = _locus_group_of_allele(al_name)
                        bag_loc[lg] = bag_loc.get(lg, 0.0) + float(loc_sum[a_i])
                        locus_totals[lg] = locus_totals.get(lg, 0.0) + float(loc_sum[a_i])
                    bag_tot = max(1e-8, sum(bag_loc.values()))
                    bag_rec["locus_resp_share"] = {
                        k: round(v / bag_tot, 4) for k, v in sorted(bag_loc.items())
                    }
                per_bag[bag_id] = bag_rec
                tot_pos += n_pos
                tot_dec += n_dec
    finally:
        model.train(was_training)
    if not ppv99_l:
        return {}
    loc_tot_sum = sum(locus_totals.values())
    return {
        "n_bags": len(ppv99_l),
        "n_pos": tot_pos,
        "n_dec": tot_dec,
        "ppv_1to99_pres": round(float(np.mean(ppv99_l)), 4),
        "ppv_top0_1pct_pres": round(float(np.mean(top01_l)), 4),
        "auroc_pres": round(float(np.mean(auroc_l)), 4) if auroc_l else None,
        "auprc_pres": round(float(np.mean(auprc_l)), 4) if auprc_l else None,
        "mean_pos_pres_logit": round(float(np.mean(pos_mu_l)), 4),
        "mean_top1_allele_resp": round(float(np.mean(top1_resp_l)), 4) if top1_resp_l else None,
        "mean_resp_norm_entropy": round(float(np.mean(norm_ent_l)), 4) if norm_ent_l else None,
        "locus_resp_share": (
            {k: round(v / loc_tot_sum, 4) for k, v in sorted(locus_totals.items())}
            if loc_tot_sum > 0.0
            else {}
        ),
        "per_bag": per_bag,
    }
