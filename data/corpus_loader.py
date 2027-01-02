"""Hitlist v2 columnar observation pools, contrast builders, and partition invariants (#225, #242).

Provides shared PyArrow pool compaction, class-separated embargo filtering,
cross-partition contrast-leak checks, DIA-vs-DDA & APC perturbation contrast
builders, and the unified ``load_hitlist_unified_export`` entry point backed
exclusively by Hitlist v2 ``open_release`` star-schema directories.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
import gzip
import hashlib
import inspect
import json
import math
from pathlib import Path
from typing import Any, Literal, overload
import warnings

import numpy as np

from .arrow_pool import (
    _HITLIST_MS_AXIS_COLUMNS,
    ArrowObservationPool,
    _ColumnarArrowRowStore,
    _is_canonical_aa_seq,
    canonicalize_hitlist_ms_assay_value,
    convert_measurement_to_canonical,
    normalize_hitlist_endpoint_name,
    normalize_qualifier_strict,
)
from .contrast_plans import ContrastPair, ContrastPlan, PlanResult, resolve_contrast_plan
from .hitlist_normalizer import ContrastCurationPolicy, CuratedContrast, PeptideFlankHydrator
from .modular import MHCInput


def assert_lossless_pool_load(
    stream_name: str,
    loaded_rows: int,
    expected_train_rows: int,
    *,
    explicit_cap: int | None = None,
) -> None:
    """Fail fast if a training pool silently truncated rows vs its shard count (#225)."""
    if explicit_cap is not None and int(explicit_cap) > 0:
        return
    if int(loaded_rows) != int(expected_train_rows):
        raise ValueError(
            f"Silent row truncation detected in stream {stream_name!r}: loaded "
            f"{int(loaded_rows):,} rows vs {int(expected_train_rows):,} eligible train rows "
            "in shard with no explicit cap."
        )


def assert_complete_partition(
    parent_name: str,
    parent_len: int,
    parts: Mapping[str, int],
) -> None:
    """Assert that curriculum/length partitions cover 100% of ``parent_name`` (#225)."""
    tot = sum(int(v) for v in parts.values())
    if tot != int(parent_len):
        raise ValueError(
            f"Incomplete partition for {parent_name!r}: sum({dict(parts)}) = {tot:,} "
            f"!= parent_len {int(parent_len):,} (dropped {int(parent_len) - tot:,} rows!)."
        )


def is_hitlist_unified_export_dir(path: str | Path) -> bool:
    """Detect Hitlist v2 ``open_release`` star-schema directory (``#242``)."""
    from .hitlist_v2_loader import is_hitlist_v2_release_dir

    return is_hitlist_v2_release_dir(path)


_DICT_ENCODE_ARROW_COLS: frozenset[str] = frozenset(
    {
        "modality",
        "endpoint",
        "study_id",
        "dataset_id",
        "pmid",
        "benchmark_partition",
        "external_overlap_flags",
        "run_group_id",
        "split",
        "proteome_id",
        "line_key",
        "parent_line_key",
        "mhc_class",
        "mhc_resolution_status",
        "qualifier",
        "unit",
        "value_status",
        "species_apc",
        "species_mhc",
        "species_antigen",
        "assay_preparation",
        "assay_mechanism",
        "assay_detector",
        "delivery_mode",
        "unit_review_status",
        "ms_acquisition_scheme",
        "ms_analyzer_family",
        "ms_ion_mobility",
        "ms_fragmentation_mode",
        "ms_alkylation_state",
        "ms_labeling_chemistry",
        "ms_prep_protocol",
        "ms_search_mode",
        "ms_rescoring_method",
        "ms_id_evidence",
        "digestion_enzyme",
        "processing_pathway",
        "active_machinery",
        "absent_machinery",
        "cytokines",
        "cell_line_name",
        "perturbation_target",
        "perturbation_mode",
        "coreceptor",
        "receptor_gene",
        "tcell_assay_family",
        "in_vivo_exposure",
        "apc_context",
        "antigen_origin",
        "host_mhc_genotype",
        "source_protein",
        "gene_id",
        "gene_name",
    }
)


_CORE_KEEP_COLS: frozenset[str] = frozenset(
    {
        "peptide",
        "mhc_ids",
        "value",
        "endpoint",
        "split",
        "qualifier",
        "unit",
        "modality",
        "study_id",
        "dataset_id",
    }
)


def _compact_arrow_table_lossless(tbl: Any) -> Any:
    """100% lossless C++ Arrow RAM compaction: drop empty cols + dict-encode low-card strings.

    Preserves every non-null/non-empty field value bit-for-bit (``sub_tbl.to_pylist()``
    transparently decodes Arrow dictionary columns back to Python ``str``) while cutting
    78-column Hitlist table memory by ~4-6x across 18.89M rows.
    """
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    n = int(tbl.num_rows)
    if n == 0:
        return tbl
    out_cols: dict[str, Any] = {}
    for col_name in tbl.schema.names:
        col = tbl[col_name]
        if col_name not in _CORE_KEEP_COLS:
            if int(col.null_count) >= n:
                continue
            if pa.types.is_string(col.type) or pa.types.is_large_string(col.type):
                max_len = pc.max(pc.utf8_length(col)).as_py()
                if max_len is None or int(max_len) == 0:
                    continue
        if col_name in _DICT_ENCODE_ARROW_COLS and (
            pa.types.is_string(col.type) or pa.types.is_large_string(col.type)
        ):
            col = pc.dictionary_encode(col)
        out_cols[col_name] = col
    return pa.table(out_cols)


def _build_columnar_arrow_pool(
    table: Any,
    *,
    mhc_objs: tuple[MHCInput, ...],
    mhc_id_to_slot: dict[int, int],
    total_in_shard: int,
    stream_name: str,
    postprocess: Callable[[Any], Any] | None = None,
) -> ArrowObservationPool:
    """Wrap a native PyArrow ``Table`` directly in ``ArrowObservationPool`` (zero JSON!)."""
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    tbl = table.combine_chunks() if hasattr(table, "combine_chunks") else table
    n = int(tbl.num_rows)
    names = set(tbl.schema.names)

    def _str_col(col_name: str, default_val: str) -> Any:
        if col_name in names:
            return pc.fill_null(tbl[col_name].cast(pa.string()), default_val)
        return pa.array([default_val] * n, type=pa.string())

    peps = pc.utf8_upper(pc.utf8_trim_whitespace(_str_col("peptide", "")))
    pep_lens = pc.utf8_length(peps).cast(pa.int32())
    if "split" in names:
        raw_sp = pc.utf8_lower(pc.utf8_trim_whitespace(_str_col("split", "train")))
        split_col = pc.if_else(pc.equal(raw_sp, "val"), "validation", raw_sp)
    else:
        split_col = pa.array(["train"] * n, type=pa.string())
    if "value" in names:
        val_col = pc.fill_null(tbl["value"].cast(pa.float64()), 1.0)
    else:
        val_col = pa.array([1.0] * n, type=pa.float64())
    if "mhc_ids" in names:
        n_al_col = pc.fill_null(pc.list_value_length(tbl["mhc_ids"]), 0).cast(pa.int32())
    else:
        n_al_col = pa.array([0] * n, type=pa.int32())
    # Consistent dataset_id -> study_id fallback matching _ColumnarArrowRowStore (#274)
    ds_str = pc.utf8_trim_whitespace(_str_col("dataset_id", ""))
    st_str = pc.utf8_trim_whitespace(_str_col("study_id", ""))
    src_nonempty = pc.if_else(pc.greater(pc.utf8_length(ds_str), 0), ds_str, st_str)
    source_col = pc.if_else(
        pc.greater(pc.utf8_length(src_nonempty), 0), src_nonempty, "hitlist_export"
    )

    # Canonicalize summary endpoint column using identical evidence as row materialization (#264)
    raw_ep_col = _str_col("endpoint", "elution_observation")
    raw_mod_col = _str_col("modality", "")
    raw_unit_col = _str_col("unit", "")
    raw_rec_col = _str_col("receptor_gene", "")
    raw_ta_col = _str_col("tcr_alpha", "")
    raw_tb_col = _str_col("tcr_beta", "")
    _const_ep_by_stream = {
        "class1_elution_ms": "elution_observation",
        "class2_elution_ms": "elution_observation",
        "untyped_elution_ms": "untyped_mhc_ms_observation",
        "ms_retention_time": "ms_quantity:retention_time",
        "ms_ion_mobility": "ms_quantity:ion_mobility",
        "quantitative_ms_abundance": "elution_quantity:intensity",
        "yeast_display_binding": "pmhc_quantity:yeast_display",
        "mapp_proteasome_ms": "elution_processing_observation",
        "bulk_proteomics_digests": "bulk_observation",
        "ms1_detectability": "ms_response",
    }
    if stream_name in _const_ep_by_stream:
        ep_col = pa.array([_const_ep_by_stream[stream_name]] * n, type=pa.string())
    else:
        mods_l = raw_mod_col.to_pylist()
        eps_l = raw_ep_col.to_pylist()
        units_l = raw_unit_col.to_pylist()
        recs_l = raw_rec_col.to_pylist()
        nals_l = n_al_col.to_pylist()
        ta_l = raw_ta_col.to_pylist() if "tcr_alpha" in names else [""] * n
        tb_l = raw_tb_col.to_pylist() if "tcr_beta" in names else [""] * n
        ep_list = [
            normalize_hitlist_endpoint_name(
                str(m or ""),
                str(e or ""),
                raw_unit=str(u or ""),
                receptor_gene=str(rg or ""),
                has_mhc=bool(na and int(na) > 0),
                has_tcr_aa=(
                    _is_canonical_aa_seq(ta, min_len=6) or _is_canonical_aa_seq(tb, min_len=6)
                ),
            )
            for m, e, u, rg, na, ta, tb in zip(
                mods_l, eps_l, units_l, recs_l, nals_l, ta_l, tb_l, strict=True
            )
        ]
        ep_col = pa.array(ep_list, type=pa.string())
        # Convert physical measurement summary values to canonical units identically to row
        # materialization so build_quant_allele_diff_sampler compares canonical nM/min (#261)!
        _phys_eps = {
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
        if any(ep_s in _phys_eps for ep_s in ep_list):
            vals_raw_l = val_col.to_pylist()
            conv_vals: list[float] = []
            for ep_s, vf, u_s in zip(ep_list, vals_raw_l, units_l, strict=True):
                if ep_s in _phys_eps and vf is not None and math.isfinite(float(vf)):
                    cv, _ = convert_measurement_to_canonical(ep_s, float(vf), str(u_s or ""))
                    conv_vals.append(cv)
                else:
                    conv_vals.append(float(vf) if vf is not None else 1.0)
            val_col = pa.array(conv_vals, type=pa.float64())

    if stream_name == "ms1_detectability" and "value_status" in names:
        vstat_m = pc.utf8_lower(
            pc.utf8_trim_whitespace(pc.fill_null(tbl["value_status"].cast(pa.string()), ""))
        )
        is_neg = pc.is_in(
            vstat_m,
            value_set=pa.array(
                [
                    "negative",
                    "absent",
                    "not_detected",
                    "zero_reported",
                    "missing",
                    "missing_not_detected",
                    "below_lod",
                    "below_lloq",
                ]
            ),
        )
        is_pos = pc.and_(
            pc.invert(pc.fill_null(is_neg, False)),
            pc.greater(pc.fill_null(val_col, 0.0), 0.0),
        )
        val_col = pc.if_else(is_pos, 1.0, 0.0)

    raw_qual_col = _str_col("qualifier", "=")
    q_dict = pc.dictionary_encode(raw_qual_col)
    if hasattr(q_dict, "combine_chunks"):
        q_dict = q_dict.combine_chunks()
    q_mapped = [normalize_qualifier_strict(u) or "=" for u in q_dict.dictionary.to_pylist()]
    qual_col = pc.take(pa.array(q_mapped, type=pa.string()), q_dict.indices)
    if stream_name == "quantitative_ms_abundance":
        lod_m = pc.invert(pc.is_finite(val_col))
        if "is_below_lod" in names:
            lod_m = pc.or_(lod_m, pc.fill_null(tbl["is_below_lod"].cast(pa.bool_()), False))
        if "value_status" in names:
            vstat_c = pc.utf8_lower(
                pc.utf8_trim_whitespace(pc.fill_null(tbl["value_status"].cast(pa.string()), ""))
            )
            lod_m = pc.or_(
                lod_m,
                pc.is_in(
                    vstat_c,
                    value_set=pa.array(
                        [
                            "below_lod",
                            "below_lloq",
                            "zero_reported",
                            "missing",
                            "missing_not_detected",
                            "not_detected",
                        ]
                    ),
                ),
            )
        qual_col = pc.if_else(pc.fill_null(lod_m, False), "<", qual_col)

    def _dict_enc(arr: Any) -> Any:
        if n > 0 and (pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type)):
            return pc.dictionary_encode(arr)
        return arr

    unit_col = _str_col("unit", "") if "unit" in names else _str_col("value_unit", "")
    cols_pa: dict[str, Any] = {
        "split": _dict_enc(split_col),
        "endpoint": _dict_enc(ep_col),
        "source": _dict_enc(source_col),
        "mhc_class": _dict_enc(_str_col("mhc_class", "I")),
        "peptide": peps,
        "peptide_len": pep_lens,
        "value": val_col,
        "unit": _dict_enc(unit_col),
        "qualifier": _dict_enc(qual_col),
        "n_alleles": n_al_col,
    }
    if "study_id" in names:
        cols_pa["study_id"] = _dict_enc(_str_col("study_id", ""))
    if "run_group_id" in names:
        rg_c = _str_col("run_group_id", "")
        cols_pa["run_group_id"] = _dict_enc(
            pc.if_else(pc.greater(pc.utf8_length(rg_c), 0), rg_c, source_col)
        )
    if "tcell_assay_family" in names:
        cols_pa["tcell_assay_family"] = _dict_enc(_str_col("tcell_assay_family", ""))
    if "digestion_enzyme" in names:
        cols_pa["digestion_enzyme"] = _dict_enc(
            pc.utf8_lower(pc.utf8_trim_whitespace(_str_col("digestion_enzyme", "none")))
        )
    if "mhc_ids" in names and n > 0 and bool(pc.all(pc.greater(n_al_col, 0)).as_py()):
        cols_pa["first_mhc_id"] = pc.fill_null(
            pc.list_element(tbl["mhc_ids"], 0).cast(pa.int32()), -1
        )

    compact_tbl = _compact_arrow_table_lossless(tbl)
    store = _ColumnarArrowRowStore(compact_tbl, mhc_id_to_slot=mhc_id_to_slot)
    return ArrowObservationPool(
        row_store=store,
        indices=np.arange(n, dtype=np.int32),
        columns=cols_pa,
        mhc_catalog_objs=mhc_objs,
        mhc_catalog_dicts=None,
        postprocess=postprocess,
        total_in_shard=total_in_shard,
        stats={
            "stream_name": stream_name,
            "loaded_rows": n,
            "total_in_shard": total_in_shard,
            "storage_format": "native_columnar_arrow",
            "arrow_nbytes_mb": round(store.compressed_bytes() / 1e6, 2),
        },
    )


def empty_arrow_pool(stream_name: str = "empty") -> ArrowObservationPool:
    """Construct an empty columnar ``ArrowObservationPool`` for optional missing streams."""
    import pyarrow as pa

    tbl = pa.table(
        {
            "split": pa.array([], type=pa.string()),
            "endpoint": pa.array([], type=pa.string()),
            "peptide": pa.array([], type=pa.string()),
            "mhc_ids": pa.array([], type=pa.list_(pa.int32())),
            "value": pa.array([], type=pa.float64()),
            "qualifier": pa.array([], type=pa.string()),
        }
    )
    return _build_columnar_arrow_pool(
        tbl,
        mhc_objs=(),
        mhc_id_to_slot={},
        total_in_shard=0,
        stream_name=stream_name,
    )


def _protected_takes_mhc_class(protected: Any) -> bool:
    fn = getattr(protected, "is_protected", None)
    if fn is None:
        return False
    try:
        params = list(inspect.signature(fn).parameters.values())
        return len(params) >= 2
    except (TypeError, ValueError):
        return False


def _filter_table_by_protected(
    tbl: Any,
    pep_norm: Any,
    protected: Any,
    *,
    default_mhc_class: str | None = None,
) -> Any:
    """Vectorized C++ ``pc.dictionary_encode`` embargo mask supporting class-separated indices."""
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    n = int(tbl.num_rows)
    if n == 0 or protected is None:
        return pa.array([True] * n, type=pa.bool_())

    class_aware = _protected_takes_mhc_class(protected)
    has_pmid_excl = bool(
        getattr(protected, "exclude_pmids_cls1", None)
        or getattr(protected, "exclude_pmids_cls2", None)
    )
    has_pmid_col = has_pmid_excl and ("pmid" in tbl.schema.names)

    def _pmid_blocked_mask(cls_fixed: str | None, cls_col: Any | None = None) -> Any | None:
        if not has_pmid_col:
            return None
        pmids = pc.fill_null(tbl["pmid"].cast(pa.string()), "")
        excl1 = {str(x) for x in (getattr(protected, "exclude_pmids_cls1", None) or ())}
        excl2 = {str(x) for x in (getattr(protected, "exclude_pmids_cls2", None) or ())}
        if cls_fixed == "I":
            return (
                pc.is_in(pmids, value_set=pa.array(sorted(excl1)))
                if excl1
                else pa.array([False] * n, type=pa.bool_())
            )
        if cls_fixed == "II":
            return (
                pc.is_in(pmids, value_set=pa.array(sorted(excl2)))
                if excl2
                else pa.array([False] * n, type=pa.bool_())
            )
        both = excl1 | excl2
        if not both:
            return pa.array([False] * n, type=pa.bool_())
        if cls_col is None:
            return pc.is_in(pmids, value_set=pa.array(sorted(both)))
        in_1 = (
            pc.is_in(pmids, value_set=pa.array(sorted(excl1)))
            if excl1
            else pa.array([False] * n, type=pa.bool_())
        )
        in_2 = (
            pc.is_in(pmids, value_set=pa.array(sorted(excl2)))
            if excl2
            else pa.array([False] * n, type=pa.bool_())
        )
        in_both = pc.is_in(pmids, value_set=pa.array(sorted(both)))
        is_c1 = pc.equal(cls_col, "I")
        is_c2 = pc.equal(cls_col, "II")
        return pc.if_else(is_c1, in_1, pc.if_else(is_c2, in_2, in_both))

    if not class_aware or default_mhc_class in ("I", "II"):
        dict_arr = pc.dictionary_encode(pep_norm).combine_chunks()
        uniq_peps = dict_arr.dictionary.to_pylist()
        if class_aware and default_mhc_class in ("I", "II"):
            blocked = [
                bool(protected.is_protected(str(p or ""), default_mhc_class)) for p in uniq_peps
            ]
        else:
            blocked = [bool(protected.is_protected(str(p or ""))) for p in uniq_peps]
        row_blocked = pc.take(pa.array(blocked, type=pa.bool_()), dict_arr.indices)
        pm_mask = _pmid_blocked_mask(default_mhc_class)
        if pm_mask is not None:
            row_blocked = pc.or_(pc.fill_null(row_blocked, False), pc.fill_null(pm_mask, False))
        return pc.invert(pc.fill_null(row_blocked, False))

    # Mixed-class table with ClassSeparatedProtectedIndex: evaluate once per (class, unique_pep)
    has_cls = "mhc_class" in tbl.schema.names
    if not has_cls:
        dict_arr = pc.dictionary_encode(pep_norm).combine_chunks()
        uniq_peps = dict_arr.dictionary.to_pylist()
        blocked = [bool(protected.is_protected(str(p or ""), "")) for p in uniq_peps]
        row_blocked = pc.take(pa.array(blocked, type=pa.bool_()), dict_arr.indices)
        pm_mask = _pmid_blocked_mask(None)
        if pm_mask is not None:
            row_blocked = pc.or_(pc.fill_null(row_blocked, False), pc.fill_null(pm_mask, False))
        return pc.invert(pc.fill_null(row_blocked, False))

    cls_norm = pc.utf8_upper(
        pc.utf8_trim_whitespace(pc.fill_null(tbl["mhc_class"].cast(pa.string()), ""))
    )
    key_col = pc.binary_join_element_wise(cls_norm, pep_norm, "|")
    dict_arr = pc.dictionary_encode(key_col).combine_chunks()
    uniq_keys = dict_arr.dictionary.to_pylist()
    blocked_k: list[bool] = []
    for k in uniq_keys:
        ks = str(k or "|")
        c_s, p_s = ks.split("|", 1)
        c_arg = c_s if c_s in ("I", "II") else ""
        blocked_k.append(bool(protected.is_protected(p_s, c_arg)))
    row_blocked = pc.take(pa.array(blocked_k, type=pa.bool_()), dict_arr.indices)
    pm_mask = _pmid_blocked_mask(None, cls_col=cls_norm)
    if pm_mask is not None:
        row_blocked = pc.or_(pc.fill_null(row_blocked, False), pc.fill_null(pm_mask, False))
    return pc.invert(pc.fill_null(row_blocked, False))


def save_protected_embargo_sidecar(protected: Any, path: str | Path) -> Path:
    """Persist label-free class-separated embargo sequences/PMIDs for remote training."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(protected, "cls1") and hasattr(protected, "cls2"):
        payload = {
            "schema": "presto.protected_embargo_sidecar.v1",
            "test_accessed": False,
            "cls1_peptides": sorted(str(p) for p in getattr(protected.cls1, "exact", ())),
            "cls2_peptides": sorted(str(p) for p in getattr(protected.cls2, "exact", ())),
            "exclude_pmids_cls1": sorted(
                str(p) for p in getattr(protected, "exclude_pmids_cls1", ())
            ),
            "exclude_pmids_cls2": sorted(
                str(p) for p in getattr(protected, "exclude_pmids_cls2", ())
            ),
        }
    else:
        exact_all = sorted(str(p) for p in getattr(protected, "exact", ()))
        payload = {
            "schema": "presto.protected_embargo_sidecar.v1",
            "test_accessed": False,
            "cls1_peptides": exact_all,
            "cls2_peptides": exact_all,
            "exclude_pmids_cls1": [],
            "exclude_pmids_cls2": [],
        }
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh)
    return out


def load_protected_embargo_sidecar(path: str | Path) -> Any:
    """Load a label-free ``ClassSeparatedProtectedIndex`` sidecar (``test_accessed=False``)."""
    from .embargo import ClassSeparatedProtectedIndex

    p = Path(path)
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
    else:
        payload = json.loads(p.read_text(encoding="utf-8"))
    return ClassSeparatedProtectedIndex(
        cls1_peptides=set(payload.get("cls1_peptides") or ()),
        cls2_peptides=set(payload.get("cls2_peptides") or ()),
        exclude_pmids_cls1=set(payload.get("exclude_pmids_cls1") or ()),
        exclude_pmids_cls2=set(payload.get("exclude_pmids_cls2") or ()),
    )


_VALID_SPLIT_ALIASES: dict[str, str] = {
    "train": "train",
    "val": "validation",
    "validation": "validation",
    "test": "test",
}
# Shared deterministic I/L-collapsed salt for quantitative MS observations AND derived
# DIA-vs-DDA comparisons so no linked observation can ever cross train/validation (#271).
_CANONICAL_MS_SPLIT_SALT: str = "hl_ms_canonical_split"
_PHYSICAL_MEASUREMENT_ENDPOINTS: frozenset[str] = frozenset(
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
_QUANTITY_CONTRACT_STREAMS: frozenset[str] = frozenset(
    {
        "quantitative_ms_abundance",
        "ms_retention_time",
        "ms_ion_mobility",
        "yeast_display_binding",
        "nk_receptor_binding",
    }
)


def _normalize_split_request(split: str, *, allow_test_split: bool = False) -> str:
    """Validate and canonicalize split requests before scanning any Parquet files (#244, #257)."""
    raw = str(split or "").strip().lower()
    if raw not in _VALID_SPLIT_ALIASES:
        raise ValueError(
            f"Unsupported split={split!r}; expected one of 'train', 'val', 'validation', 'test'."
        )
    canonical = _VALID_SPLIT_ALIASES[raw]
    if canonical == "test" and not allow_test_split:
        raise PermissionError(
            "Refusing to load sealed TEST split (test_accessed=False policy; "
            "pass allow_test_split=True only for authorized test evaluation)."
        )
    return canonical


def _canonical_split_salt_for_modality(modality: str) -> str:
    """Return canonical I/L-hash salt shared across qMS obs and DIA/DDA contrasts (#271)."""
    mod = str(modality or "").strip().lower()
    if mod == "quantitative_ms_abundance":
        return _CANONICAL_MS_SPLIT_SALT
    return f"hl_{mod}"


def find_cross_partition_contrast_leaks(
    train_obs_ids: Iterable[str],
    contrasts_table: Any | None,
    *,
    contrast_split: str = "validation",
    contrast_types: Iterable[str] | None = ("dia_vs_dda",),
    split_policy: str = "hitlist_native",
    protected: Any | None = None,
    allow_test_split: bool = False,
    default_obs_prefix: str = "mhc_ms",
) -> list[dict[str, Any]]:
    """Detect any contrast in ``contrast_split`` referencing ``train_obs_ids`` (#271, #308).

    Compares stable table-qualified IDs (e.g. ``mhc_ms:<raw_id>``) on both sides so v2
    prefixed fact IDs and raw contrast arm IDs never silently miss each other.
    """
    if contrasts_table is None or int(contrasts_table.num_rows) == 0:
        return []
    from .hitlist_v2_loader import qualify_contrast_obs_id

    train_id_set = {
        qualify_contrast_obs_id(x, default_prefix=default_obs_prefix)
        for x in train_obs_ids
        if str(x or "").strip()
    }
    train_id_set.discard("")
    if not train_id_set:
        return []
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    canonical_split = _normalize_split_request(contrast_split, allow_test_split=allow_test_split)
    names = set(contrasts_table.schema.names)
    if not ({"obs_id_a", "obs_id_b", "qualified_obs_id_a", "qualified_obs_id_b"} & names):
        return []

    n = int(contrasts_table.num_rows)
    mask = pa.array([True] * n, type=pa.bool_())
    ct_col = (
        "contrast_type"
        if "contrast_type" in names
        else ("comparison_type" if "comparison_type" in names else None)
    )
    if contrast_types is not None and ct_col is not None:
        ctypes = [str(c).strip().lower() for c in contrast_types if str(c).strip()]
        ct = pc.utf8_lower(
            pc.utf8_trim_whitespace(pc.fill_null(contrasts_table[ct_col].cast(pa.string()), ""))
        )
        mask = pc.and_(mask, pc.is_in(ct, value_set=pa.array(ctypes)))

    is_val_req = canonical_split == "validation"
    if "split" in names:
        sp = pc.utf8_lower(
            pc.utf8_trim_whitespace(
                pc.fill_null(contrasts_table["split"].cast(pa.string()), "train")
            )
        )
        if canonical_split == "test":
            mask = pc.and_(mask, pc.equal(sp, "test"))
        else:
            mask = pc.and_(mask, pc.not_equal(sp, "test"))
            if split_policy == "hitlist_native":
                t_sp = ["val", "validation"] if is_val_req else [canonical_split]
                mask = pc.and_(mask, pc.is_in(sp, value_set=pa.array(t_sp)))

    sub = contrasts_table.filter(pc.fill_null(mask, False)).combine_chunks()
    if int(sub.num_rows) == 0:
        return []
    if (
        split_policy == "presto_canonical_embargo"
        and "peptide" in sub.schema.names
        and canonical_split != "test"
    ):
        peps = pc.utf8_upper(
            pc.utf8_trim_whitespace(pc.fill_null(sub["peptide"].cast(pa.string()), ""))
        )
        is_val_m = _il_peptide_is_val_mask(peps, salt=_CANONICAL_MS_SPLIT_SALT)
        keep = is_val_m if is_val_req else pc.invert(is_val_m)
        if protected is not None and canonical_split == "train":
            keep = pc.and_(keep, _filter_table_by_protected(sub, peps, protected))
        sub = sub.filter(pc.fill_null(keep, False)).combine_chunks()
        if int(sub.num_rows) == 0:
            return []

    leaks: list[dict[str, Any]] = []
    n_sub = int(sub.num_rows)
    sub_names = set(sub.schema.names)
    oa_col = sub["obs_id_a"].to_pylist() if "obs_id_a" in sub_names else [None] * n_sub
    ob_col = sub["obs_id_b"].to_pylist() if "obs_id_b" in sub_names else [None] * n_sub
    qa_col = (
        sub["qualified_obs_id_a"].to_pylist()
        if "qualified_obs_id_a" in sub_names
        else [None] * n_sub
    )
    qb_col = (
        sub["qualified_obs_id_b"].to_pylist()
        if "qualified_obs_id_b" in sub_names
        else [None] * n_sub
    )
    sa_col = sub["source_table_a"].to_pylist() if "source_table_a" in sub_names else [None] * n_sub
    sb_col = sub["source_table_b"].to_pylist() if "source_table_b" in sub_names else [None] * n_sub
    pep_col = sub["peptide"].to_pylist() if "peptide" in sub_names else [""] * n_sub
    for oa, ob, qa, qb, sa, sb, pep_s in zip(
        oa_col, ob_col, qa_col, qb_col, sa_col, sb_col, pep_col, strict=True
    ):
        oa_raw = str(oa).strip() if oa is not None else ""
        ob_raw = str(ob).strip() if ob is not None else ""
        qa_s = (
            str(qa).strip()
            if qa is not None and str(qa).strip()
            else qualify_contrast_obs_id(oa, sa, default_prefix=default_obs_prefix)
        )
        qb_s = (
            str(qb).strip()
            if qb is not None and str(qb).strip()
            else qualify_contrast_obs_id(ob, sb, default_prefix=default_obs_prefix)
        )
        hit_a = bool(qa_s and qa_s in train_id_set)
        hit_b = bool(qb_s and qb_s in train_id_set)
        if hit_a or hit_b:
            leaks.append(
                {
                    "peptide": str(pep_s or ""),
                    "obs_id_a": oa_raw,
                    "obs_id_b": ob_raw,
                    "qualified_obs_id_a": qa_s,
                    "qualified_obs_id_b": qb_s,
                    "overlapping_arms": [a for a, h in (("a", hit_a), ("b", hit_b)) if h],
                }
            )
    return leaks


def assert_no_cross_partition_contrast_leaks(
    train_obs_ids: Iterable[str],
    contrasts_table: Any | None,
    *,
    contrast_split: str = "validation",
    contrast_types: Iterable[str] | None = ("dia_vs_dda",),
    split_policy: str = "hitlist_native",
    protected: Any | None = None,
) -> None:
    """Fail fast if any validation comparison references a training observation ID (#271)."""
    leaks = find_cross_partition_contrast_leaks(
        train_obs_ids,
        contrasts_table,
        contrast_split=contrast_split,
        contrast_types=contrast_types,
        split_policy=split_policy,
        protected=protected,
    )
    if leaks:
        raise ValueError(
            f"Cross-partition contrast leakage detected ({len(leaks)} comparison(s) in "
            f"{contrast_split!r} reference training observation IDs): {leaks[:5]} (#271)."
        )


def _il_peptide_is_val_mask(pep_norm: Any, *, salt: str, val_mod: int = 10) -> Any:
    """Deterministic I/L-collapsed peptide validation mask via C++ dictionary encoding."""
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    dict_arr = pc.dictionary_encode(pep_norm).combine_chunks()
    uniq = dict_arr.dictionary.to_pylist()
    flags = [
        (
            int.from_bytes(
                hashlib.blake2b(
                    f"{salt}:{str(p or '').upper().replace('I', 'L')}".encode("utf-8"),
                    digest_size=8,
                ).digest(),
                "big",
            )
            % int(val_mod)
            == 0
        )
        for p in uniq
    ]
    return pc.take(pa.array(flags, type=pa.bool_()), dict_arr.indices)


def _holdout_species_keep_mask(
    tbl: Any,
    *,
    excluded_mhc_ids: set[int],
    exclude_prefixes: tuple[str, ...],
) -> Any:
    """Vectorized C++ mask excluding rows touching holdout cross-species MHC alleles."""
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    n = int(tbl.num_rows)
    keep = pa.array([True] * n, type=pa.bool_())
    if not exclude_prefixes or n == 0:
        return keep
    names = set(tbl.schema.names)
    for column in ("species_mhc", "arm_b_species_mhc"):
        if column not in names:
            continue
        sp_low = pc.utf8_lower(
            pc.utf8_trim_whitespace(pc.fill_null(tbl[column].cast(pa.string()), ""))
        )
        for pref in exclude_prefixes:
            keep = pc.and_(keep, pc.invert(pc.starts_with(sp_low, pref)))
    for column in ("mhc_ids", "arm_b_mhc_ids"):
        if column not in names or not excluded_mhc_ids:
            continue
        mids_arr = tbl[column].combine_chunks()
        flat_vals = mids_arr.values
        if len(flat_vals) > 0:
            excl_pa = pa.array(sorted(int(x) for x in excluded_mhc_ids), type=pa.int32())
            is_excl_flat = pc.fill_null(
                pc.is_in(flat_vals.cast(pa.int32()), value_set=excl_pa), False
            ).to_numpy(zero_copy_only=False)
            if bool(is_excl_flat.any()):
                offsets = mids_arr.offsets.to_numpy(zero_copy_only=False)
                csum = np.empty(len(is_excl_flat) + 1, dtype=np.int32)
                csum[0] = 0
                np.cumsum(is_excl_flat, out=csum[1:])
                row_has_excl = (csum[offsets[1:]] - csum[offsets[:-1]]) > 0
                keep = pc.and_(keep, pa.array(~row_has_excl, type=pa.bool_()))
    return keep


@overload
def extract_dia_vs_dda_pairs_from_contrasts(
    contrasts_table: Any | None,
    *,
    split: str = "train",
    protected: Any | None = None,
    split_policy: str = "hitlist_native",
    allow_test_split: bool = False,
    forbidden_obs_ids: Iterable[str] | None = None,
    include_ms_assay: Literal[False] = False,
) -> list[tuple[str, float]]: ...


@overload
def extract_dia_vs_dda_pairs_from_contrasts(
    contrasts_table: Any | None,
    *,
    split: str = "train",
    protected: Any | None = None,
    split_policy: str = "hitlist_native",
    allow_test_split: bool = False,
    forbidden_obs_ids: Iterable[str] | None = None,
    include_ms_assay: Literal[True],
) -> list[tuple[str, float, dict[str, str], dict[str, str]]]: ...


def extract_dia_vs_dda_pairs_from_contrasts(
    contrasts_table: Any | None,
    *,
    split: str = "train",
    protected: Any | None = None,
    split_policy: str = "hitlist_native",
    allow_test_split: bool = False,
    forbidden_obs_ids: Iterable[str] | None = None,
    include_ms_assay: bool = False,
) -> list[tuple[str, float]] | list[tuple[str, float, dict[str, str], dict[str, str]]]:
    """Extract median-aggregated DIA-vs-DDA pairs cleanly, optionally with per-arm MS context."""
    canonical_split = _normalize_split_request(split, allow_test_split=allow_test_split)
    if split_policy not in ("hitlist_native", "presto_canonical_embargo"):
        raise ValueError(
            f"Unsupported split_policy={split_policy!r}; expected 'hitlist_native' or "
            "'presto_canonical_embargo'"
        )
    if contrasts_table is None or int(contrasts_table.num_rows) == 0:
        return []
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    names = set(contrasts_table.schema.names)
    ct_col = (
        "contrast_type"
        if "contrast_type" in names
        else ("comparison_type" if "comparison_type" in names else None)
    )
    if ct_col is None or not {"peptide", "delta_value"} <= names:
        return []
    ct = pc.utf8_lower(
        pc.utf8_trim_whitespace(pc.fill_null(contrasts_table[ct_col].cast(pa.string()), ""))
    )
    mask = pc.equal(ct, "dia_vs_dda")
    is_val_req = canonical_split == "validation"
    if "split" in names:
        sp = pc.utf8_lower(
            pc.utf8_trim_whitespace(
                pc.fill_null(contrasts_table["split"].cast(pa.string()), "train")
            )
        )
        if canonical_split == "test":
            # Authorized test read selects only stored test rows
            mask = pc.and_(mask, pc.equal(sp, "test"))
        else:
            # Always exclude explicitly sealed test rows from development splits (#244)!
            mask = pc.and_(mask, pc.not_equal(sp, "test"))
            if split_policy == "hitlist_native":
                target_splits = ["val", "validation"] if is_val_req else [canonical_split]
                mask = pc.and_(mask, pc.is_in(sp, value_set=pa.array(sorted(target_splits))))
    sub = contrasts_table.filter(pc.fill_null(mask, False)).combine_chunks()
    if int(sub.num_rows) == 0:
        return []
    peps = pc.utf8_upper(
        pc.utf8_trim_whitespace(pc.fill_null(sub["peptide"].cast(pa.string()), ""))
    )
    keep = pc.and_(
        pc.greater_equal(pc.utf8_length(peps), 5),
        pc.match_substring_regex(peps, "^[ACDEFGHIKLMNPQRSTVWY]+$"),
    )
    if split_policy == "presto_canonical_embargo" and canonical_split != "test":
        # Shared canonical salt matching quantitative_ms_abundance observations (#271)
        is_val_m = _il_peptide_is_val_mask(peps, salt=_CANONICAL_MS_SPLIT_SALT)
        keep = pc.and_(keep, is_val_m if is_val_req else pc.invert(is_val_m))
    if protected is not None and canonical_split == "train":
        keep = pc.and_(keep, _filter_table_by_protected(sub, peps, protected))
    sub = sub.filter(pc.fill_null(keep, False)).combine_chunks()
    if int(sub.num_rows) == 0:
        return []
    if forbidden_obs_ids is not None:
        from .hitlist_v2_loader import qualify_contrast_obs_id

        forbid = {
            qualify_contrast_obs_id(x, default_prefix="mhc_ms")
            for x in forbidden_obs_ids
            if str(x or "").strip()
        }
        forbid.discard("")
        if forbid:
            leaks = []
            n_sub = int(sub.num_rows)
            sub_names = set(sub.schema.names)
            oa_l = sub["obs_id_a"].to_pylist() if "obs_id_a" in sub_names else [None] * n_sub
            ob_l = sub["obs_id_b"].to_pylist() if "obs_id_b" in sub_names else [None] * n_sub
            qa_l = (
                sub["qualified_obs_id_a"].to_pylist()
                if "qualified_obs_id_a" in sub_names
                else [None] * n_sub
            )
            qb_l = (
                sub["qualified_obs_id_b"].to_pylist()
                if "qualified_obs_id_b" in sub_names
                else [None] * n_sub
            )
            sa_l = (
                sub["source_table_a"].to_pylist()
                if "source_table_a" in sub_names
                else [None] * n_sub
            )
            sb_l = (
                sub["source_table_b"].to_pylist()
                if "source_table_b" in sub_names
                else [None] * n_sub
            )
            for oa, ob, qa, qb, sa, sb in zip(oa_l, ob_l, qa_l, qb_l, sa_l, sb_l, strict=True):
                qa_s = (
                    str(qa).strip()
                    if qa is not None and str(qa).strip()
                    else qualify_contrast_obs_id(oa, sa, default_prefix="mhc_ms")
                )
                qb_s = (
                    str(qb).strip()
                    if qb is not None and str(qb).strip()
                    else qualify_contrast_obs_id(ob, sb, default_prefix="mhc_ms")
                )
                if (qa_s and qa_s in forbid) or (qb_s and qb_s in forbid):
                    leaks.append((qa_s, qb_s))
            if leaks:
                raise ValueError(
                    f"DIA-vs-DDA contrast split {canonical_split!r} references forbidden "
                    f"cross-partition observation IDs: {leaks[:5]} (#271, #308)."
                )
    peps = pc.utf8_upper(
        pc.utf8_trim_whitespace(pc.fill_null(sub["peptide"].cast(pa.string()), ""))
    )
    has_du = "delta_unit" in sub.schema.names
    du_list = sub["delta_unit"].to_pylist() if has_du else ["log10"] * int(sub.num_rows)
    _log10_of_2 = 0.3010299956639812
    if not include_ms_assay:
        by_pep: dict[str, list[float]] = {}
        for pep_s, d_v, du_raw in zip(
            peps.to_pylist(), sub["delta_value"].to_pylist(), du_list, strict=True
        ):
            if not pep_s or d_v is None:
                continue
            fv = float(d_v)
            if not math.isfinite(fv):
                continue
            du_l = str(du_raw or "").strip().lower()
            if "log2" in du_l:
                # compute_v8_dia_dda_contrast_loss supervises log10(DIA) - log10(DDA)
                fv *= _log10_of_2
            by_pep.setdefault(str(pep_s), []).append(fv)
        return [(p, float(np.median(vs))) for p, vs in sorted(by_pep.items()) if vs]

    # Extract per-arm canonical MS assay covariates (Arm A = DIA, Arm B = DDA).
    # Shared sample-prep axes (alkylation/labeling/prep) fall back from Arm A only when
    # Arm B lacks them; acquisition/search/rescoring/id_evidence never bleed across arms.
    sub_names = set(sub.schema.names)
    a_cols: list[tuple[str, list[Any]]] = [
        (axis_k, sub[col_k].to_pylist())
        for col_k, axis_k in _HITLIST_MS_AXIS_COLUMNS
        if col_k in sub_names
    ]
    b_cols: list[tuple[str, list[Any]]] = [
        (axis_k, sub[f"arm_b_{col_k}"].to_pylist())
        for col_k, axis_k in _HITLIST_MS_AXIS_COLUMNS
        if f"arm_b_{col_k}" in sub_names
    ]
    _shared_prep_axes = frozenset(
        {
            "alkylation_state",
            "reduction_reagent",
            "alkylation_timing",
            "labeling_chemistry",
            "prep_protocol",
        }
    )
    by_mod: dict[
        tuple[str, tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]], list[float]
    ] = {}
    for row_i, (pep_s, d_v, du_raw) in enumerate(
        zip(peps.to_pylist(), sub["delta_value"].to_pylist(), du_list, strict=True)
    ):
        if not pep_s or d_v is None:
            continue
        fv = float(d_v)
        if not math.isfinite(fv):
            continue
        du_l = str(du_raw or "").strip().lower()
        if "log2" in du_l:
            fv *= _log10_of_2
        ms_a: dict[str, str] = {}
        for axis_k, col_vals in a_cols:
            cv = canonicalize_hitlist_ms_assay_value(axis_k, col_vals[row_i])
            if cv:
                ms_a[axis_k] = cv
        ms_b: dict[str, str] = {}
        for axis_k, col_vals in b_cols:
            cv = canonicalize_hitlist_ms_assay_value(axis_k, col_vals[row_i])
            if cv:
                ms_b[axis_k] = cv
        for ax_p in _shared_prep_axes:
            if ax_p in ms_a and ax_p not in ms_b:
                ms_b[ax_p] = ms_a[ax_p]
        ms_a.setdefault("acquisition_scheme", "dia")
        ms_b.setdefault("acquisition_scheme", "dda")
        ka = tuple(sorted(ms_a.items()))
        kb = tuple(sorted(ms_b.items()))
        by_mod.setdefault((str(pep_s), ka, kb), []).append(fv)
    return [
        (p, float(np.median(vs)), dict(ka), dict(kb))
        for (p, ka, kb), vs in sorted(by_mod.items())
        if vs
    ]


def _filter_apc_contrasts(
    contrasts_table: Any,
    *,
    canonical_split: str,
    split_policy: str,
    protected: Any,
    exclude_mhc_species: Iterable[str],
    mhc_by_id: Mapping[int, MHCInput],
    max_rows: int | None,
) -> tuple[Any, str] | None:
    """Select eligible pairs before decoding. Preserve source order and cap deterministically."""
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    names = set(contrasts_table.schema.names)
    ct_col = (
        "contrast_type"
        if "contrast_type" in names
        else ("comparison_type" if "comparison_type" in names else None)
    )
    if ct_col is None or not {"peptide", "delta_value"} <= names:
        return None

    target_types = (
        "apc_perturbation",
        "cytokine_stimulation",
        "dm_editing",
        "proteasome_isoform",
        "erap_allotype",
        "thermal_ramp",
        "temperature_ramp",
        "thermostability",
        "thermal_stability",
        "temperature",
        "cetsa",
        "ph_shift",
    )
    ct = pc.utf8_lower(
        pc.utf8_trim_whitespace(pc.fill_null(contrasts_table[ct_col].cast(pa.string()), ""))
    )
    mask = pc.is_in(ct, value_set=pa.array(list(target_types)))
    if {"temperature_c", "arm_b_temperature_c"} <= names:
        ta_f = contrasts_table["temperature_c"].cast(pa.float64())
        tb_f = contrasts_table["arm_b_temperature_c"].cast(pa.float64())
        has_temp_diff = pc.fill_null(
            pc.and_(
                pc.and_(pc.is_finite(ta_f), pc.is_finite(tb_f)),
                pc.greater(pc.abs(pc.subtract(ta_f, tb_f)), 1e-3),
            ),
            False,
        )
        mask = pc.or_(mask, has_temp_diff)
    is_val_req = canonical_split == "validation"
    if "split" in names:
        sp = pc.utf8_lower(
            pc.utf8_trim_whitespace(
                pc.fill_null(contrasts_table["split"].cast(pa.string()), "train")
            )
        )
        if canonical_split == "test":
            mask = pc.and_(mask, pc.equal(sp, "test"))
        else:
            # Always exclude sealed test rows from development partitions (#244)!
            mask = pc.and_(mask, pc.not_equal(sp, "test"))
            if split_policy == "hitlist_native":
                target_splits = ["val", "validation"] if is_val_req else [canonical_split]
                mask = pc.and_(mask, pc.is_in(sp, value_set=pa.array(sorted(target_splits))))
    has_dv = pc.fill_null(pc.is_finite(contrasts_table["delta_value"].cast(pa.float64())), False)
    if "delta_unit" in names:
        du_col = pc.utf8_lower(
            pc.utf8_trim_whitespace(
                pc.fill_null(contrasts_table["delta_unit"].cast(pa.string()), "")
            )
        )
        # Keep presence_delta (delta_value is NULL in Hitlist 2.211+/v15; direction comes from
        # value_a vs value_b via ContrastCurationPolicy -> left/right-censored KO signals).
        is_pd = pc.equal(du_col, "presence_delta")
        if "value_a" in names and "value_b" in names:
            va_f = contrasts_table["value_a"].cast(pa.float64())
            vb_f = contrasts_table["value_b"].cast(pa.float64())
            va_det = pc.fill_null(pc.and_(pc.is_finite(va_f), pc.greater(va_f, 0.0)), False)
            vb_det = pc.fill_null(pc.and_(pc.is_finite(vb_f), pc.greater(vb_f, 0.0)), False)
            pd_valid = pc.and_(is_pd, pc.or_(has_dv, pc.xor(va_det, vb_det)))
        else:
            pd_valid = pc.and_(is_pd, has_dv)
        mask = pc.and_(mask, pc.not_equal(du_col, "enrichment_delta"))
        mask = pc.and_(mask, pc.or_(has_dv, pd_valid))
    else:
        mask = pc.and_(mask, has_dv)
    sub = contrasts_table.filter(pc.fill_null(mask, False)).combine_chunks()
    if int(sub.num_rows) == 0:
        return None

    peps = pc.utf8_upper(
        pc.utf8_trim_whitespace(pc.fill_null(sub["peptide"].cast(pa.string()), ""))
    )
    keep = pc.and_(
        pc.greater_equal(pc.utf8_length(peps), 5),
        pc.match_substring_regex(peps, "^[ACDEFGHIKLMNPQRSTVWY]+$"),
    )
    excl_pref = tuple(str(s).strip().lower() for s in exclude_mhc_species if str(s).strip())
    if excl_pref and canonical_split == "train":
        excl_ids = {
            mid
            for mid, m_obj in mhc_by_id.items()
            if any(
                str(m_obj.species1 or "").strip().lower().startswith(p)
                or str(m_obj.species2 or "").strip().lower().startswith(p)
                for p in excl_pref
            )
        }
        keep = pc.and_(
            keep,
            _holdout_species_keep_mask(sub, excluded_mhc_ids=excl_ids, exclude_prefixes=excl_pref),
        )
    if protected is not None and canonical_split == "train":
        keep = pc.and_(keep, _filter_table_by_protected(sub, peps, protected))
    sub = sub.filter(pc.fill_null(keep, False)).combine_chunks()
    if int(sub.num_rows) == 0:
        return None

    n_sub = int(sub.num_rows)
    if max_rows is not None and int(max_rows) > 0 and n_sub > int(max_rows):
        step = max(1, n_sub // int(max_rows))
        sub = sub.take(pa.array(np.arange(0, n_sub, step, dtype=np.int32)[: int(max_rows)]))

    return sub, ct_col


def _prep_units_for(prep: Mapping[str, float] | None) -> dict[str, str]:
    if not prep:
        return {}
    unit_map = {
        "temperature_c": "C",
        "ph": "pH",
        "incubation_time_min": "min",
    }
    return {k: unit_map[k] for k in prep if k in unit_map}


def _curate_apc_contrast(
    row: Mapping[str, Any],
    pair: ContrastPair,
    plan: ContrastPlan,
    *,
    dataset_id: str,
    policy: ContrastCurationPolicy,
) -> CuratedContrast | None:
    """Apply label and censoring policy per observation, including on a cached plan."""
    delta = row.get("delta_value")
    va, vb = row.get("value_a"), row.get("value_b")
    return policy.curate(
        perturbation_target=pair.target,
        perturbation_mode=plan.mode,
        delta_value=float(delta) if delta is not None and math.isfinite(float(delta)) else None,
        delta_unit=str(row.get("delta_unit") or "").strip().lower(),
        dataset_id=dataset_id,
        contrast_type=pair.kind,
        has_mhc=bool(pair.a.mhc_ids),
        value_a=float(va) if va is not None else None,
        value_b=float(vb) if vb is not None else None,
    )


@dataclass(frozen=True, slots=True)
class _SerializedContrast:
    data: bytes
    endpoint: str
    hydrated: bool


def _serialize_apc_contrast(
    row: Mapping[str, Any],
    pair: ContrastPair,
    plan: ContrastPlan,
    curated: CuratedContrast,
    *,
    dataset_id: str,
    peptide: str,
    slot_ids: list[int],
    canonical_split: str,
    row_number: int,
    flank_hydrator: PeptideFlankHydrator | None,
) -> _SerializedContrast:
    from .modular import SCHEMA
    from ..training.helpers import QUANT_CONTRAST_KEY

    hydrated = False
    # Scope plex_id by dataset_id so local sample_group_ids never collide (#268)
    raw_sg_id = str(row.get("sample_group_id") or "").strip()
    scoped_plex_id = f"{dataset_id}::{raw_sg_id}" if raw_sg_id else dataset_id

    ms_map: dict[str, str] = {}
    for col_k, axis_k in _HITLIST_MS_AXIS_COLUMNS:
        if col_k in row:
            mv_c = canonicalize_hitlist_ms_assay_value(axis_k, row.get(col_k))
            if mv_c:
                ms_map[axis_k] = mv_c

    ctx_d: dict[str, Any] = {}
    if plan.interventions:
        ctx_d["interventions"] = plan.interventions
    if plan.cytokines:
        ctx_d["cytokines"] = plan.cytokines
    if plan.components:
        ctx_d["components"] = plan.components
    if plan.enzyme:
        ctx_d["enzyme"] = plan.enzyme
    if plan.preparation:
        ctx_d["preparation"] = plan.preparation
        ctx_d["preparation_units"] = _prep_units_for(plan.preparation)
    if ms_map:
        ctx_d["ms_assay"] = ms_map
    # Hydrate flanks non-destructively scoped by source_protein (#248, #249)
    row_sn = str(row.get("source_n") or "").strip().upper()
    row_sc = str(row.get("source_c") or "").strip().upper()
    row_nt = row.get("n_terminus")
    row_ct = row.get("c_terminus")
    if row_sn:
        ctx_d["source_n"] = row_sn
    if row_sc:
        ctx_d["source_c"] = row_sc
    if row_nt is not None:
        ctx_d["n_terminus"] = bool(row_nt)
    if row_ct is not None:
        ctx_d["c_terminus"] = bool(row_ct)
    if (not row_sn or not row_sc) and flank_hydrator is not None:
        got_f = flank_hydrator.lookup(
            peptide, source_protein=str(row.get("source_protein") or "").strip() or None
        )
        if got_f is not None:
            h_sn, h_sc, h_nt, h_ct = got_f
            did_hyd = False
            if not row_sn and h_sn:
                ctx_d["source_n"] = h_sn
                did_hyd = True
            if not row_sc and h_sc:
                ctx_d["source_c"] = h_sc
                did_hyd = True
            if row_nt is None and h_nt is not None:
                ctx_d["n_terminus"] = bool(h_nt)
                did_hyd = True
            if row_ct is None and h_ct is not None:
                ctx_d["c_terminus"] = bool(h_ct)
                did_hyd = True
            if did_hyd:
                hydrated = True

    ep_out = (
        str(plan.endpoint_override)
        if plan.endpoint_override
        else ("elution_observation" if slot_ids else "proteasome_observation")
    )
    qmeta: dict[str, Any] = {
        "dataset_id": dataset_id,
        "plex_id": scoped_plex_id,
        "raw_sample_group_id": raw_sg_id,
        "condition_id": pair.a.condition,
        "control_condition_id": pair.b.condition,
        "perturbation_target": pair.target,
        "perturbation_mode": plan.mode,
        "contrast_type": pair.kind,
        "target_log2_fc": curated.target_log2_fc,
        "fc_censor_status": curated.fc_censor_status,
        "calibration_mode": curated.calibration_mode,
        "weight": curated.weight,
        "control_interventions": plan.control_interventions,
        "control_cytokines": plan.control_cytokines,
        "control_components": plan.control_components,
    }
    if plan.has_control_enzyme:
        qmeta["control_enzyme"] = plan.control_enzyme
    if plan.control_preparation:
        qmeta["control_preparation"] = plan.control_preparation
        qmeta["control_preparation_units"] = _prep_units_for(plan.control_preparation)
    if plan.control_mhc:
        qmeta["control_mhc"] = plan.control_mhc

    obs_d: dict[str, Any] = {
        "schema": SCHEMA,
        "observation_id": str(
            row.get("contrast_id") or row.get("comparison_id") or f"hl4_ctr:{row_number}"
        ),
        "endpoint": ep_out,
        "source": dataset_id,
        "peptide": peptide,
        "mhc_ids": slot_ids,
        "context": ctx_d,
        "split": canonical_split,
        "value": 1.0,
        "unit": "binary",
        "qualifier": "=",
        "provenance": {
            "study_id": str(row.get("study_id") or dataset_id),
            "dataset_id": dataset_id,
            QUANT_CONTRAST_KEY: qmeta,
        },
    }
    return _SerializedContrast(
        json.dumps(obs_d, separators=(",", ":")).encode("utf-8"), ep_out, hydrated
    )


def build_apc_contrast_pool_from_contrasts(
    contrasts_table: Any | None,
    *,
    mhc_by_id: Mapping[int, MHCInput],
    mhc_tuple: tuple[MHCInput, ...],
    id_to_slot: Mapping[int, int],
    split: str = "train",
    protected: Any | None = None,
    max_rows: int | None = None,
    split_policy: str = "hitlist_native",
    exclude_mhc_species: Iterable[str] = (),
    flank_hydrator: PeptideFlankHydrator | None = None,
    curation_policy: ContrastCurationPolicy | None = None,
    allow_test_split: bool = True,
) -> ArrowObservationPool | None:
    """Convert Hitlist ``contrasts.parquet`` perturbation pairs into ``QUANT_CONTRAST_KEY`` rows."""
    # Validate and canonicalize split ONCE before scanning (#244, #257)
    canonical_split = _normalize_split_request(split, allow_test_split=allow_test_split)
    if split_policy not in ("hitlist_native", "presto_canonical_embargo"):
        raise ValueError(
            f"Unsupported split_policy={split_policy!r}; expected 'hitlist_native' or "
            "'presto_canonical_embargo'"
        )
    if contrasts_table is None or int(contrasts_table.num_rows) == 0:
        return None
    import pyarrow as pa

    from .arrow_pool import _ZstdRowStore

    selected = _filter_apc_contrasts(
        contrasts_table,
        canonical_split=canonical_split,
        split_policy=split_policy,
        protected=protected,
        exclude_mhc_species=exclude_mhc_species,
        mhc_by_id=mhc_by_id,
        max_rows=max_rows,
    )
    if selected is None:
        return None
    sub, ct_col = selected
    catalog_ids = set(id_to_slot).intersection(mhc_by_id)
    policy = curation_policy if curation_policy is not None else ContrastCurationPolicy()
    cache: dict[ContrastPair, PlanResult] = {}
    drop_counts: dict[str, int] = {}
    rows_json: list[bytes] = []
    out_splits: list[str] = []
    out_eps: list[str] = []
    out_srcs: list[str] = []
    out_cls: list[str] = []
    out_peps: list[str] = []
    out_lens: list[int] = []
    out_vals: list[float] = []
    out_quals: list[str] = []
    out_nals: list[int] = []
    out_perts: list[str] = []

    idx_r = 0
    n_censored = 0
    n_flank_hydrated = 0
    for rec_batch in sub.to_batches(max_chunksize=16_384):
        for row in rec_batch.to_pylist():
            idx_r += 1
            pep_s = str(row.get("peptide") or "").strip().upper()
            pair = ContrastPair.decode(row, ct_col, catalog_ids)
            result = cache.get(pair)
            if result is None:
                result = cache[pair] = resolve_contrast_plan(pair, mhc_by_id)
            plan, reason = result
            if plan is None:
                drop_counts[reason] = drop_counts.get(reason, 0) + 1
                continue
            ds_id = str(row.get("dataset_id") or row.get("study_id") or "hitlist_contrasts").strip()
            curated = _curate_apc_contrast(row, pair, plan, dataset_id=ds_id, policy=policy)
            if curated is None:
                drop_counts["policy_curate"] = drop_counts.get("policy_curate", 0) + 1
                continue
            slot_ids = [int(id_to_slot[m]) for m in pair.a.mhc_ids]
            m_cls = str(mhc_by_id[pair.a.mhc_ids[0]].mhc_class) if slot_ids else "I"
            serialized = _serialize_apc_contrast(
                row,
                pair,
                plan,
                curated,
                dataset_id=ds_id,
                peptide=pep_s,
                slot_ids=slot_ids,
                canonical_split=canonical_split,
                row_number=idx_r,
                flank_hydrator=flank_hydrator,
            )
            n_flank_hydrated += int(serialized.hydrated)
            n_censored += int(curated.fc_censor_status != "exact")
            rows_json.append(serialized.data)
            out_splits.append(canonical_split)
            out_eps.append(serialized.endpoint)
            out_srcs.append(ds_id)
            out_cls.append(m_cls)
            out_peps.append(pep_s)
            out_lens.append(len(pep_s))
            out_vals.append(1.0)
            out_quals.append("=")
            out_nals.append(len(slot_ids))
            out_perts.append(pair.target or pair.a.condition or "default")

    if not rows_json:
        return None
    n_out = len(rows_json)
    store = _ZstdRowStore.from_bytes_list(rows_json)
    return ArrowObservationPool(
        row_store=store,
        indices=np.arange(n_out, dtype=np.int32),
        columns={
            "split": pa.array(out_splits, type=pa.string()),
            "endpoint": pa.array(out_eps, type=pa.string()),
            "source": pa.array(out_srcs, type=pa.string()),
            "mhc_class": pa.array(out_cls, type=pa.string()),
            "peptide": pa.array(out_peps, type=pa.string()),
            "peptide_len": pa.array(out_lens, type=pa.int32()),
            "value": pa.array(out_vals, type=pa.float64()),
            "qualifier": pa.array(out_quals, type=pa.string()),
            "n_alleles": pa.array(out_nals, type=pa.int32()),
            "perturbation_target": pa.array(out_perts, type=pa.string()),
        },
        mhc_catalog_objs=mhc_tuple,
        mhc_catalog_dicts=None,
        total_in_shard=n_out,
        stats={
            "stream_name": "apc_perturbation_contrasts",
            "loaded_rows": n_out,
            "total_in_shard": n_out,
            "censored_rows": n_censored,
            "flank_hydrated_rows": n_flank_hydrated,
            "drop_reasons": drop_counts,
            "storage_format": "zstd_from_hitlist_contrasts",
        },
    )


@dataclass
class HitlistUnifiedExport:
    """Loaded canonical Hitlist 4-table export ready for ``StratifiedCyclicPool``."""

    export_dir: Path
    manifest: dict[str, Any]
    mhc_catalog: dict[int, MHCInput]
    mhc_tuple: tuple[MHCInput, ...]
    mhc_id_to_slot: dict[int, int]
    streams: dict[str, ArrowObservationPool]
    contrasts_table: Any | None
    proteomes_path: Path | None
    total_loaded_rows: int
    flank_hydrator: PeptideFlankHydrator | None = None
    normalization_receipt: dict[str, Any] = field(default_factory=dict)
    test_accessed: bool = False

    @property
    def contrasts(self) -> dict[str, list[dict[str, Any]]]:
        """Materialize contrasts grouped by ``contrast_type`` (prefer columnar helpers at scale)."""
        out: dict[str, list[dict[str, Any]]] = {}
        if self.contrasts_table is None or int(self.contrasts_table.num_rows) == 0:
            return out
        for cr in self.contrasts_table.to_pylist():
            ctype = (
                str(cr.get("contrast_type") or cr.get("comparison_type") or "unknown")
                .strip()
                .lower()
            )
            out.setdefault(ctype, []).append(cr)
        return out


def load_hitlist_unified_export(
    export_dir: str | Path,
    *,
    split: str = "train",
    min_peptide_len: int = 5,
    enrich_mhc_fn: Callable[[MHCInput], MHCInput] | None = None,
    allow_test_split: bool = False,
    protected: Any | None = None,
    stream_postprocess: Mapping[str, Callable[[Any], Any]] | None = None,
    split_policy: str = "hitlist_native",
    exclude_mhc_species: Iterable[str] = (),
    skip_modalities: Iterable[str] = (),
    load_contrasts: bool = True,
    verify_manifest_checksums: bool = True,
    exclude_predicted_restriction: bool = True,
    max_reference_year: int | None = None,
    include_unknown_reference_year: bool = False,
    compute_rank_gauss_scores: bool = False,
    il_holdout_modalities: Iterable[str] = (),
    il_holdout_val_mod: int = 10,
    shared_ctx: Any | None = None,
    cache_dir: str | Path | None = None,
) -> HitlistUnifiedExport:
    """Read a Hitlist v2 ``open_release`` star-schema directory (#242).

    Validates split labels & enforces ``test_accessed=False`` before delegating
    directly to :func:`presto.data.hitlist_v2_loader.load_hitlist_v2_release`.
    Legacy pre-v2 4-table ``observations.parquet`` exports are retired.
    """
    if enrich_mhc_fn is not None:
        warnings.warn(
            "enrich_mhc_fn is deprecated and has no effect on the v2 release catalog. "
            "Use stream_postprocess for per-observation transformations.",
            DeprecationWarning,
            stacklevel=2,
        )
    d = Path(export_dir)
    canonical_split = _normalize_split_request(split, allow_test_split=allow_test_split)
    eff_split_policy = str(split_policy or "hitlist_native").strip().lower()
    if eff_split_policy not in ("hitlist_native", "presto_canonical_embargo"):
        raise ValueError(
            f"Unsupported split_policy={split_policy!r}; expected 'hitlist_native' or "
            "'presto_canonical_embargo'"
        )

    from .hitlist_v2_loader import (
        HitlistV2LoadPolicy,
        is_hitlist_v2_release_dir,
        load_hitlist_v2_release,
    )

    if not is_hitlist_v2_release_dir(d):
        raise FileNotFoundError(
            f"{d} is not a Hitlist v2 open_release directory "
            "(expected mhc.parquet, samples.parquet, and mhc_ms_peptides.parquet; "
            "legacy v12/v14 4-table exports are retired)."
        )
    raw_excl = tuple(str(s).strip().lower() for s in exclude_mhc_species if str(s).strip())
    eff_excl = raw_excl if raw_excl else (("gallus", "canis") if canonical_split == "train" else ())
    v2_pol = HitlistV2LoadPolicy(
        splits=(canonical_split,),
        allow_test_split=bool(allow_test_split),
        max_reference_year=max_reference_year,
        include_unknown_reference_year=bool(include_unknown_reference_year),
        exclude_mhc_species=eff_excl,
        exclude_predicted_restriction=bool(exclude_predicted_restriction),
        min_peptide_len=int(min_peptide_len),
        load_contrasts=bool(load_contrasts),
        load_bulk_ms=("bulk_proteomics" not in {str(m).strip().lower() for m in skip_modalities}),
        compute_rank_gauss_scores=bool(compute_rank_gauss_scores),
        il_holdout_modalities=tuple(str(m) for m in il_holdout_modalities),
        il_holdout_val_mod=int(il_holdout_val_mod),
        split_policy=eff_split_policy,
        verify_manifest_checksums=bool(verify_manifest_checksums),
    )
    return load_hitlist_v2_release(
        d,
        policy=v2_pol,
        protected=protected,
        stream_postprocess=stream_postprocess,
        shared_ctx=shared_ctx,
        cache_dir=cache_dir,
    )


__all__ = [
    "HitlistUnifiedExport",
    "assert_complete_partition",
    "assert_lossless_pool_load",
    "assert_no_cross_partition_contrast_leaks",
    "build_apc_contrast_pool_from_contrasts",
    "empty_arrow_pool",
    "extract_dia_vs_dda_pairs_from_contrasts",
    "find_cross_partition_contrast_leaks",
    "is_hitlist_unified_export_dir",
    "load_hitlist_unified_export",
    "load_protected_embargo_sidecar",
    "save_protected_embargo_sidecar",
]
