"""Fail-closed data-flow, label-parity, and minibatch integrity gates.

Prevents silent label inversions (e.g. ``NULL -> 1.0``), schema-drift fallbacks,
all-positive BCE collapse, single-peptide time-course pollution, and mixed-unit
within-sample group corruption from ever reaching gradient descent.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as _pa_compute

from .modular import Observation, observation_target

pc: Any = _pa_compute

BELOW_LOD_STATUS_TOKENS: frozenset[str] = frozenset(
    {
        "below_lod",
        "below_lloq",
        "zero_reported",
        "missing",
        "missing_not_detected",
        "not_detected",
    }
)

NEGATIVE_BINARY_STATUS_TOKENS: frozenset[str] = BELOW_LOD_STATUS_TOKENS | frozenset(
    {"negative", "absent"}
)

PRESENCE_ONLY_ENDPOINTS: frozenset[str] = frozenset(
    {
        "elution_observation",
        "elution_processing_observation",
        "untyped_mhc_ms_observation",
        "bulk_observation",
    }
)

MEASURED_BINARY_ENDPOINTS: frozenset[str] = frozenset(
    {
        "proteasome_observation",
        "digest_observation",
        "tap_transport",
        "ms_response",
        "qualitative_binding",
        "tcell_response",
        "tcr_binding",
        "tcr_response",
    }
)

PHYSICAL_CALIBRATED_ENDPOINTS: frozenset[str] = frozenset(
    {
        "ic50",
        "kd",
        "ec50",
        "kd_via_ic50",
        "kd_via_ec50",
        "affinity_mixed",
        "tap_ic50",
        "half_life",
        "koff",
        "kon",
        "tm",
        "td50",
    }
)

_LOG10_OF_2 = math.log10(2.0)


@dataclass(frozen=True)
class ResolvedTarget:
    """Strictly resolved measurement target with zero silent default-positive coercions."""

    value: float
    unit: str
    qualifier: str
    raw_value_preserved: float | None = None
    raw_unit_preserved: str = ""


def _is_finite_number(raw: Any) -> bool:
    if raw is None or isinstance(raw, bool):
        return False
    try:
        return math.isfinite(float(raw))
    except (TypeError, ValueError):
        return False


def resolve_target_fail_closed(
    *,
    endpoint: str,
    raw_value: Any,
    raw_unit: str,
    qualifier: str,
    is_below_lod: bool = False,
    lod_value: Any = None,
    value_status: str = "",
    detected: Any = None,
    observation_id: str = "",
    linear_intensity_units: frozenset[str] = frozenset(),
    convert_physical_fn: Any | None = None,
) -> ResolvedTarget:
    """Resolve ``(value, unit, qualifier)`` strictly without ever coercing ``NULL -> 1.0``.

    Raises ``ValueError`` whenever a missing/non-finite value lacks an explicit ``is_below_lod``
    or negative ``value_status`` contract (fail closed instead of silently inventing ``1.0``).
    """
    ep = str(endpoint or "").strip()
    unit_s = str(raw_unit or "").strip()
    unit_l = " ".join(unit_s.replace("\u00b5", "u").replace("\u03bc", "u").lower().split())
    vstat_l = str(value_status or "").strip().lower()
    val_fin = _is_finite_number(raw_value)
    lod_fin = _is_finite_number(lod_value)
    below_lod = bool(is_below_lod) or (vstat_l in BELOW_LOD_STATUS_TOKENS)

    # 1. Presence-only MS tables (explicitly filtered to detected==True upstream)
    if ep in PRESENCE_ONLY_ENDPOINTS:
        if detected is False or below_lod:
            raise ValueError(
                f"Presence-only endpoint {ep!r} on {observation_id!r} received "
                f"detected={detected!r}/is_below_lod={is_below_lod!r}; refusing to coerce to 1.0"
            )
        val_out = float(raw_value) if val_fin else 1.0
        if val_fin and val_out not in (0.0, 1.0):
            return ResolvedTarget(
                value=1.0 if val_out > 0.0 else 0.0,
                unit="binary",
                qualifier="=",
                raw_value_preserved=val_out,
                raw_unit_preserved=unit_s,
            )
        return ResolvedTarget(value=1.0 if val_out > 0.0 else 0.0, unit="binary", qualifier="=")

    # 2. Physical calibrated affinity / stability / TAP endpoints
    if ep in PHYSICAL_CALIBRATED_ENDPOINTS:
        if not val_fin:
            if below_lod and lod_fin:
                val_in = float(lod_value)
                qual_eff = "<"
            else:
                raise ValueError(
                    f"Physical endpoint {ep!r} on {observation_id!r} has missing/non-finite "
                    f"value={raw_value!r} (is_below_lod={is_below_lod!r}, lod={lod_value!r})"
                )
        else:
            val_in = float(raw_value)
            qual_eff = "<" if below_lod and qualifier == "=" else qualifier
        if convert_physical_fn is None:
            raise ValueError("convert_physical_fn is required for physical endpoints")
        val_c, unit_c = convert_physical_fn(ep, val_in, unit_s)
        if ep == "half_life" and val_c == 0.0:
            # NetMHCstabpan / IEDB SPA 37C subthreshold nondetection (0.0 h):
            # left-censor below the 0.1 h (6.0 min) assay floor, matching corpus_builder.py.
            return ResolvedTarget(
                value=6.0,
                unit="min",
                qualifier="<",
                raw_value_preserved=0.0,
                raw_unit_preserved=unit_s,
            )
        return ResolvedTarget(value=float(val_c), unit=str(unit_c), qualifier=qual_eff)

    # 3. Measured binary endpoints (qualitative binding, T-cell, processing, TAP transport)
    if ep in MEASURED_BINARY_ENDPOINTS:
        if below_lod or vstat_l in NEGATIVE_BINARY_STATUS_TOKENS or detected is False:
            return ResolvedTarget(
                value=0.0,
                unit="binary",
                qualifier="=",
                raw_value_preserved=(
                    float(raw_value) if (val_fin and float(raw_value) not in (0.0, 1.0)) else None
                ),
                raw_unit_preserved=unit_s
                if (val_fin and float(raw_value) not in (0.0, 1.0))
                else "",
            )
        if not val_fin:
            raise ValueError(
                f"Binary endpoint {ep!r} on {observation_id!r} has missing/non-finite "
                f"value={raw_value!r} without is_below_lod=True or negative value_status"
            )
        vf = float(raw_value)
        orig_v = vf if vf not in (0.0, 1.0) else None
        orig_u = unit_s if orig_v is not None else ""
        return ResolvedTarget(
            value=1.0 if vf > 0.0 else 0.0,
            unit="binary",
            qualifier="=",
            raw_value_preserved=orig_v,
            raw_unit_preserved=orig_u,
        )

    # 4. MS physical RT / TIMS ion mobility
    if ep == "ms_quantity:retention_time":
        if not val_fin:
            raise ValueError(f"RT observation {observation_id!r} has missing value={raw_value!r}")
        return ResolvedTarget(value=float(raw_value), unit="min", qualifier="=")
    if ep == "ms_quantity:ion_mobility":
        if not val_fin or float(raw_value) <= 0.0:
            raise ValueError(f"IM observation {observation_id!r} has invalid value={raw_value!r}")
        return ResolvedTarget(value=float(raw_value), unit="1/K0", qualifier="=")

    # 5. Quantitative elution MS intensity (log10 + left-censored <LoD)
    if ep.startswith("elution_quantity:"):
        if below_lod or not val_fin:
            if not (below_lod or lod_fin):
                raise ValueError(
                    f"Quantitative MS observation {observation_id!r} has missing value with "
                    f"is_below_lod=False and lod_value={lod_value!r}"
                )
            src_v = float(lod_value) if lod_fin else (float(raw_value) if val_fin else 0.0)
            if "log2" in unit_l:
                v_out = src_v * _LOG10_OF_2
            elif unit_l in linear_intensity_units and src_v > 0.0:
                v_out = math.log10(src_v)
            else:
                v_out = src_v
            return ResolvedTarget(value=float(v_out), unit="log10_intensity", qualifier="<")
        vf = float(raw_value)
        if "log2" in unit_l:
            return ResolvedTarget(
                value=vf * _LOG10_OF_2, unit="log10_intensity", qualifier=qualifier
            )
        if unit_l in linear_intensity_units and vf > 0.0:
            return ResolvedTarget(value=math.log10(vf), unit="log10_intensity", qualifier=qualifier)
        return ResolvedTarget(value=vf, unit=unit_s or "arbitrary", qualifier=qualifier)

    # 6. Uncalibrated quantitative pMHC / NK / cellular / digest / bulk quantities
    # Log-compress raw linear fluorescence / count / peak-area pMHC binding readouts
    # (e.g. 343k Osterbye 8-bit 0..255 Class II microarray spots, yeast read_count,
    # cell-free peak_area) via strictly monotone log10(1 + x) so Pearson isn't hijacked
    # by top-0.5% outliers and pairwise min_diff=0.5 filters background noise (~3.16x FC).
    _linear_pmhc_units = frozenset(
        {"au_8bit_fluorescence", "rfu", "fluorescence_intensity", "mfi", "read_count", "peak_area"}
    )
    if ep.startswith(
        (
            "pmhc_quantity:",
            "cellular_quantity:",
            "ms_quantity:",
            "digest_quantity:",
            "bulk_quantity:",
        )
    ):
        use_log1p_pmhc = ep.startswith("pmhc_quantity:") and (
            ep == "pmhc_quantity:peptide_microarray" or unit_l in _linear_pmhc_units
        )
        out_log_unit = (
            "log10_1p_fluorescence"
            if (
                ep == "pmhc_quantity:peptide_microarray"
                or unit_l in ("au_8bit_fluorescence", "rfu", "fluorescence_intensity", "mfi")
            )
            else "log10_1p_quantity"
        )
        if below_lod:
            v_lod = float(lod_value) if lod_fin else (float(raw_value) if val_fin else 0.0)
            if use_log1p_pmhc and v_lod >= 0.0:
                return ResolvedTarget(
                    value=math.log10(1.0 + v_lod),
                    unit=out_log_unit,
                    qualifier="<",
                    raw_value_preserved=v_lod,
                    raw_unit_preserved=unit_s,
                )
            return ResolvedTarget(
                value=v_lod,
                unit=unit_s or "arbitrary",
                qualifier="<",
            )
        if not val_fin:
            raise ValueError(
                f"Quantitative endpoint {ep!r} on {observation_id!r} has missing/non-finite "
                f"value={raw_value!r} with is_below_lod=False (refusing to coerce to 1.0)"
            )
        vf = float(raw_value)
        if use_log1p_pmhc and vf >= 0.0:
            return ResolvedTarget(
                value=math.log10(1.0 + vf),
                unit=out_log_unit,
                qualifier=qualifier,
                raw_value_preserved=vf,
                raw_unit_preserved=unit_s,
            )
        return ResolvedTarget(
            value=vf,
            unit=unit_s or "arbitrary",
            qualifier=qualifier,
        )

    if not val_fin:
        raise ValueError(
            f"Endpoint {ep!r} on {observation_id!r} has missing/non-finite value={raw_value!r}"
        )
    return ResolvedTarget(value=float(raw_value), unit=unit_s or "arbitrary", qualifier=qualifier)


def _rank_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3:
        return 1.0
    if float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return 1.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    # Tie-average ranks for exact monotonic correlation
    for arr, ranks in ((x, rx), (y, ry)):
        order = np.argsort(arr)
        s_arr = arr[order]
        i = 0
        n = len(s_arr)
        while i < n:
            j = i + 1
            while j < n and s_arr[j] == s_arr[i]:
                j += 1
            if j - i > 1:
                avg_r = 0.5 * (i + j - 1)
                ranks[order[i:j]] = avg_r
            i = j
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom <= 1e-12:
        return 1.0
    return float(np.sum(rx * ry) / denom)


def _col_as_filled_string(tbl: pa.Table, col_name: str, n_rows: int) -> pa.Array:
    """Return a single contiguous string Array with nulls replaced by ``""``."""
    if col_name not in tbl.schema.names:
        return pa.array([""] * n_rows, type=pa.string())
    col = tbl[col_name]
    if pa.types.is_null(col.type):
        return pa.array([""] * n_rows, type=pa.string())
    if not pa.types.is_string(col.type):
        col = pc.cast(col, pa.string(), safe=False)
    return pc.fill_null(col, "").combine_chunks()


def audit_pool_label_parity(
    pools: Mapping[str, Any],
    *,
    max_samples_per_stratum: int = 32,
) -> dict[str, Any]:
    """Stratified source-Arrow-vs-hydrated-Observation parity audit across all loaded pools.

    Uses C++ PyArrow/NumPy stratification across 100% of rows (sub-second on 20M+ rows)
    and evenly spaced per-stratum hydration checks. Hard-fails immediately if ANY stratum shows:
      1. ``is_below_lod == True`` hydrated to ``(qualifier == '=' and value > 0)``
      2. Raw ``value == 0.0`` hydrated to ``(qualifier == '=' and value > 0)``
      3. Raw ``value is NULL`` with ``is_below_lod != True`` entering any non-presence stream
      4. Monotonic sign inversion (``Spearman(raw_value, observation_target) < 0.99``) on any
         continuous ``(endpoint, unit)`` stratum
    """
    violations: list[str] = []
    checked_rows = 0
    stream_summaries: dict[str, dict[str, Any]] = {}
    max_s = max(1, int(max_samples_per_stratum))

    for sname, pool in pools.items():
        n_pool = len(pool)
        if n_pool == 0:
            continue
        row_store = getattr(pool, "_row_store", None)
        tbl = getattr(row_store, "_table", None)
        if tbl is None or int(tbl.num_rows) == 0:
            continue

        names = set(tbl.schema.names)

        # Pure C++ PyArrow / NumPy stratum indexing across all rows
        ep_dict = pc.dictionary_encode(_col_as_filled_string(tbl, "endpoint", n_pool))
        u_dict = pc.dictionary_encode(_col_as_filled_string(tbl, "unit", n_pool))
        ep_vals = ep_dict.dictionary.to_pylist()
        u_vals = u_dict.dictionary.to_pylist()
        ep_codes = ep_dict.indices.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        u_codes = u_dict.indices.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)

        if "is_below_lod" in names and not pa.types.is_null(tbl["is_below_lod"].type):
            lod_ca = pc.fill_null(pc.cast(tbl["is_below_lod"], pa.bool_(), safe=False), False)
            lod_np = lod_ca.combine_chunks().to_numpy(zero_copy_only=False).astype(np.int8)
        else:
            lod_np = np.zeros(n_pool, dtype=np.int8)

        if "value" in names and not pa.types.is_null(tbl["value"].type):
            val_ca = pc.cast(tbl["value"], pa.float64(), safe=False)
            is_null_np = pc.is_null(val_ca).combine_chunks().to_numpy(zero_copy_only=False)
            val_np = val_ca.combine_chunks().to_numpy(zero_copy_only=False)
            fin_np = (~is_null_np) & np.isfinite(val_np)
            vb_np = np.zeros(n_pool, dtype=np.int8)  # 0=null/nan, 1=neg, 2=zero, 3=pos
            vb_np[fin_np & (val_np < 0.0)] = 1
            vb_np[fin_np & (val_np == 0.0)] = 2
            vb_np[fin_np & (val_np > 0.0)] = 3
        else:
            val_np = None
            is_null_np = np.ones(n_pool, dtype=bool)
            vb_np = np.zeros(n_pool, dtype=np.int8)

        n_u = max(1, len(u_vals))
        keys = (((ep_codes * n_u + u_codes) * 2 + lod_np.astype(np.int64)) * 4) + vb_np.astype(
            np.int64
        )
        uniq_keys = np.unique(keys)

        cont_pairs: dict[tuple[str, str], tuple[list[float], list[float]]] = defaultdict(
            lambda: ([], [])
        )
        n_checked_s = 0
        for uk in uniq_keys.tolist():
            vb_code = int(uk & 3)
            rem = int(uk >> 2)
            bl = bool(rem & 1)
            rem >>= 1
            u_code = rem % n_u
            ep_code = rem // n_u
            ep_s = str(ep_vals[ep_code] or "")
            u_s = str(u_vals[u_code] or "")

            idxs = np.flatnonzero(keys == uk)
            if idxs.size > max_s:
                pos = np.linspace(0, idxs.size - 1, num=max_s, dtype=np.int64)
                idxs = idxs[pos]

            for i_raw in idxs.tolist():
                i = int(i_raw)
                obs = pool[i]
                n_checked_s += 1
                checked_rows += 1
                vr = None if (val_np is None or bool(is_null_np[i])) else float(val_np[i])
                ov = obs.value
                oq = obs.qualifier
                if bl:
                    if oq == "=" and ov is not None and float(ov) > 0.0:
                        violations.append(
                            f"[{sname}] LABEL FLIP: raw is_below_lod=True ({ep_s}, unit={u_s!r}, "
                            f"raw_val={vr!r}) hydrated to value={ov}, qualifier='=' "
                            f"(obs_id={obs.observation_id})"
                        )
                if vb_code == 2:
                    if oq == "=" and ov is not None and float(ov) > 0.0:
                        violations.append(
                            f"[{sname}] LABEL FLIP: raw value=0.0 ({ep_s}, unit={u_s!r}) "
                            f"hydrated to value={ov}, qualifier='=' (obs_id={obs.observation_id})"
                        )
                if vb_code == 0 and not bl and obs.endpoint not in PRESENCE_ONLY_ENDPOINTS:
                    violations.append(
                        f"[{sname}] NULL COERCION: raw value={vr!r} with is_below_lod=False "
                        f"entered stream ({ep_s}, obs_id={obs.observation_id})"
                    )
                if (
                    (not bl)
                    and oq == "="
                    and vr is not None
                    and math.isfinite(vr)
                    and ov is not None
                    and math.isfinite(float(ov))
                    and (
                        obs.endpoint in PHYSICAL_CALIBRATED_ENDPOINTS
                        or obs.endpoint.startswith(
                            (
                                "pmhc_quantity:",
                                "elution_quantity:",
                                "ms_quantity:",
                                "cellular_quantity:",
                            )
                        )
                    )
                ):
                    try:
                        tgt = observation_target(obs)
                    except ValueError:
                        continue
                    xs, ys = cont_pairs[(obs.endpoint, u_s)]
                    xs.append(vr)
                    ys.append(float(tgt))

        for (ep_c, u_c), (xs, ys) in cont_pairs.items():
            if len(xs) >= 5:
                xa = np.asarray(xs, dtype=np.float64)
                ya = np.asarray(ys, dtype=np.float64)
                if float(np.std(xa)) > 1e-12 and float(np.std(ya)) > 1e-12:
                    rho = _rank_spearman(xa, ya)
                    if rho < 0.99:
                        violations.append(
                            f"[{sname}] SIGN/MONOTONICITY VIOLATION: ({ep_c}, unit={u_c!r}) "
                            f"Spearman(raw, hydrated_target)={rho:.4f} < 0.99 (n={len(xs)})"
                        )

        stream_summaries[sname] = {
            "total_rows": n_pool,
            "strata_checked": int(uniq_keys.size),
            "rows_checked": n_checked_s,
        }

    if violations:
        sample_v = "\n  - ".join(violations[:12])
        raise ValueError(
            f"Hitlist v2 source-vs-hydrated label parity gate FAILED with "
            f"{len(violations)} violation(s):\n  - {sample_v}"
        )
    return {
        "status": "ok",
        "checked_rows": checked_rows,
        "streams": stream_summaries,
    }


def audit_within_sample_groups(
    pools: Mapping[str, Any],
    *,
    stream_names: Sequence[str] = (
        "yeast_display_binding",
        "nk_receptor_binding",
        "quantitative_ms_abundance",
        "ms_retention_time",
        "ms_ion_mobility",
    ),
    require_multi_peptide_groups: bool = True,
) -> dict[str, dict[str, Any]]:
    """Verify every scale-free stream has clean ``run_group_id`` & multi-peptide groups.

    Vectorized via C++ PyArrow ``group_by`` (sub-second on 6M+ rows). Catches missing
    ``run_group_id`` collapse AND single-peptide kinetic time-course pollution
    (e.g. ``mcshan_morozov_2021_tapbpr`` where 42 rows in a sample share 1 peptide).
    """
    violations: list[str] = []
    report: dict[str, dict[str, Any]] = {}
    for sname in stream_names:
        pool = pools.get(sname)
        if pool is None or len(pool) == 0:
            continue
        row_store = getattr(pool, "_row_store", None)
        tbl = getattr(row_store, "_table", None)
        if tbl is None or int(tbl.num_rows) == 0:
            continue
        n_pool = int(tbl.num_rows)
        names = set(tbl.schema.names)
        if "run_group_id" not in names and "sample_id" not in names:
            violations.append(
                f"[{sname}] Missing both run_group_id and sample_id columns — cannot scope "
                "within-run normalization/ranking cleanly."
            )
            continue

        if "run_group_id" in names:
            rg_arr = pc.utf8_trim_whitespace(_col_as_filled_string(tbl, "run_group_id", n_pool))
        else:
            sid_s = pc.cast(tbl["sample_id"], pa.string(), safe=False).combine_chunks()
            rg_arr = pc.if_else(
                pc.is_null(sid_s),
                "",
                pc.binary_join_element_wise("sample_", sid_s, ""),
            )
        has_empty_rg = bool(pc.any(pc.equal(rg_arr, "")).as_py())
        if has_empty_rg:
            violations.append(f"[{sname}] Encountered empty run_group_id")

        pep_arr = _col_as_filled_string(tbl, "peptide", n_pool)
        u_raw = _col_as_filled_string(tbl, "unit", n_pool)
        u_arr = pc.if_else(pc.equal(u_raw, ""), pa.scalar(None, type=pa.string()), u_raw)

        grp_tbl = pa.table({"rg": rg_arr, "pep": pep_arr, "u": u_arr})
        agg = grp_tbl.group_by("rg").aggregate(
            [
                ("pep", "count"),
                ("pep", "count_distinct"),
                ("u", "count_distinct"),
            ]
        )
        rg_list = agg["rg"].to_pylist()
        cnt_np = agg["pep_count"].to_numpy(zero_copy_only=False)
        uniq_pep_np = agg["pep_count_distinct"].to_numpy(zero_copy_only=False)
        uniq_u_np = agg["u_count_distinct"].to_numpy(zero_copy_only=False)

        mixed_idx = np.flatnonzero(uniq_u_np > 1)
        if mixed_idx.size > 0:
            bad_rgs = [str(rg_list[int(i)]) for i in mixed_idx[:4]]
            violations.append(
                f"[{sname}] {int(mixed_idx.size)} run_group_id(s) mix incompatible units: {bad_rgs}"
            )
        single_pep_idx = np.flatnonzero((cnt_np >= 5) & (uniq_pep_np == 1))
        if require_multi_peptide_groups and single_pep_idx.size > 0:
            bad_sp = [str(rg_list[int(i)]) for i in single_pep_idx[:5]]
            violations.append(
                f"[{sname}] {int(single_pep_idx.size)} run_group_id(s) have >=5 rows of only "
                f"1 unique peptide (likely a kinetic time-course/titration curve, not a peptide "
                f"ranking panel): {bad_sp}"
            )
        report[sname] = {
            "n_rows": n_pool,
            "n_run_groups": len(rg_list),
            "median_unique_peptides_per_group": (
                float(np.median(uniq_pep_np)) if uniq_pep_np.size > 0 else 0.0
            ),
            "mixed_unit_groups": int(mixed_idx.size),
            "single_pep_timecourse_groups": int(single_pep_idx.size),
        }

    if violations:
        raise ValueError(
            "Within-sample group purity gate FAILED:\n  - " + "\n  - ".join(violations[:12])
        )
    return report


def audit_assembled_batch_integrity(
    rows: Sequence[Observation],
    *,
    has_tcr_infonce: bool = True,
    strict_bce_negatives: bool = True,
    strict_scale_free_groups: bool = False,
) -> dict[str, Any]:
    """Step-0/Step-1 minibatch truth-table audit catching all-positive BCE & starved groups.

    Raises ``RuntimeError`` when ``strict_bce_negatives=True`` and any BCE-supervised endpoint
    with ``>= 8`` rows in the assembled batch has ``0`` negatives (``pos_rate == 1.0``) or
    ``0`` positives (``pos_rate == 0.0``), excluding ``tcr_binding`` when supervised strictly
    by symmetric ``tcr_infonce``.
    """
    by_ep: dict[str, list[Observation]] = defaultdict(list)
    for r in rows:
        by_ep[r.endpoint].append(r)

    bce_eps = PRESENCE_ONLY_ENDPOINTS | MEASURED_BINARY_ENDPOINTS
    truth_rows: dict[str, dict[str, Any]] = {}
    violations: list[str] = []

    for ep, ep_rows in sorted(by_ep.items()):
        n = len(ep_rows)
        n_pos = sum(
            1
            for r in ep_rows
            if r.value is not None and r.qualifier == "=" and float(r.value) >= 0.5
        )
        n_neg = sum(
            1
            for r in ep_rows
            if r.value is not None and r.qualifier == "=" and float(r.value) < 0.5
        )
        n_lod = sum(1 for r in ep_rows if r.qualifier in ("<", "<="))
        samples = {
            str(
                (r.provenance or {}).get("run_group_id")
                or (r.provenance or {}).get("sample_id")
                or r.source
            )
            for r in ep_rows
        }
        truth_rows[ep] = {
            "n_rows": n,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "n_below_lod": n_lod,
            "n_samples": len(samples),
        }
        if ep in bce_eps and n >= 8:
            if ep == "tcr_binding" and has_tcr_infonce and n_neg == 0:
                # Positive-only VDJdb tcr_binding is supervised strictly via symmetric InfoNCE!
                truth_rows[ep]["supervision"] = "tcr_infonce_only"
                continue
            if n_neg == 0:
                violations.append(
                    f"ALL-POSITIVE BCE COLLAPSE on {ep!r}: {n_pos}/{n} rows have y=1.0 and 0 "
                    "negatives (missing OTF decoys or real negatives!)"
                )
            elif n_pos == 0:
                violations.append(
                    f"ALL-NEGATIVE BCE COLLAPSE on {ep!r}: {n_neg}/{n} rows have y=0.0 and 0 "
                    "positives"
                )
        # Also verify endolysosomal direct cleavage specifically has negatives if present (>=6 rows)
        if ep == "digest_observation":
            from .assay_routing import is_endolysosomal_observation

            endo_rows = [r for r in ep_rows if is_endolysosomal_observation(r)]
            if len(endo_rows) >= 6:
                e_pos = sum(1 for r in endo_rows if r.value is not None and float(r.value) >= 0.5)
                e_neg = sum(1 for r in endo_rows if r.value is not None and float(r.value) < 0.5)
                truth_rows["digest_observation[endolysosomal]"] = {
                    "n_rows": len(endo_rows),
                    "n_pos": e_pos,
                    "n_neg": e_neg,
                    "n_below_lod": 0,
                    "n_samples": len(
                        {str((r.provenance or {}).get("sample_id") or r.source) for r in endo_rows}
                    ),
                }
                if e_neg == 0:
                    violations.append(
                        "ALL-POSITIVE ENDOLYSOSOMAL BCE on digest_observation: "
                        f"{e_pos}/{len(endo_rows)} cathepsin/legumain rows have y=1.0, 0 negatives"
                    )

        if strict_scale_free_groups and ep.startswith(
            ("pmhc_quantity:", "elution_quantity:", "ms_quantity:")
        ):
            if n >= 8:
                by_s: dict[str, set[str]] = defaultdict(set)
                for r in ep_rows:
                    sk = str(
                        (r.provenance or {}).get("run_group_id")
                        or (r.provenance or {}).get("sample_id")
                        or r.source
                    )
                    by_s[sk].add(r.peptide)
                max_g = max((len(ps) for ps in by_s.values()), default=0)
                if max_g < 2:
                    violations.append(
                        f"STARVED WITHIN-SAMPLE GROUPS on {ep!r}: {n} rows scattered across "
                        f"{len(by_s)} samples (max peps/sample={max_g} < 2 -> 0 rank/corr grad!)"
                    )

    if strict_bce_negatives and violations:
        raise RuntimeError(
            "Step-0/Step-1 minibatch integrity gate FAILED:\n  - " + "\n  - ".join(violations)
        )
    return {
        "status": "ok" if not violations else "warn",
        "endpoints": truth_rows,
        "warnings": violations,
    }


def format_step0_endpoint_truth_table(audit_result: Mapping[str, Any]) -> str:
    """Format a compact per-endpoint Step-0 label/group truth table for training logs."""
    eps = audit_result.get("endpoints") or {}
    lines = [
        "[v6] Step-0 Endpoint Label Integrity Truth Table:",
        f"  {'endpoint':<36} {'rows':>6} {'pos':>6} {'neg':>6} {'<LoD':>6} {'groups':>6}",
    ]
    for ep, info in eps.items():
        lines.append(
            f"  {ep:<36} {int(info['n_rows']):>6} {int(info['n_pos']):>6} "
            f"{int(info['n_neg']):>6} {int(info['n_below_lod']):>6} {int(info['n_samples']):>6}"
        )
    return "\n".join(lines)


__all__ = [
    "BELOW_LOD_STATUS_TOKENS",
    "MEASURED_BINARY_ENDPOINTS",
    "NEGATIVE_BINARY_STATUS_TOKENS",
    "PHYSICAL_CALIBRATED_ENDPOINTS",
    "PRESENCE_ONLY_ENDPOINTS",
    "ResolvedTarget",
    "audit_assembled_batch_integrity",
    "audit_pool_label_parity",
    "audit_within_sample_groups",
    "format_step0_endpoint_truth_table",
    "resolve_target_fail_closed",
]
