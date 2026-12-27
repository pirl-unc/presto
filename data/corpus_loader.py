"""Manifest-driven lossless corpus accounting & Hitlist 4-table unified export reader (#225).

Enforces three startup invariants across both Hitlist v14 shards and the canonical
Hitlist 4-table unified export (``hitlist#1723``-``#1725``):

  1. **100% Shard Accounting:** Every ``.parquet`` file in a corpus directory MUST map
     to an active training stream, a validation panel, a reference table, or an explicit
     ``ignored_shards`` entry with a documented reason — otherwise fail fast at Step 0.
  2. **Zero Silent Truncation:** ``assert_lossless_pool_load`` fails fast if
     ``loaded_rows != shard_train_rows`` unless an explicit cap was requested.
  3. **Complete Partition Conservation:** ``assert_complete_partition`` verifies that
     length/curriculum partitions (e.g. ``length <= 14`` vs ``length >= 15``) sum to
     100% of their parent pool with zero dropped rows.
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
from typing import Any

import numpy as np

from .arrow_pool import (
    _HITLIST_MS_AXIS_COLUMNS,
    ArrowObservationPool,
    _ColumnarArrowRowStore,
    canonicalize_hitlist_ms_assay_value,
    normalize_hitlist_endpoint_name,
)
from .hitlist_normalizer import (
    ContrastCurationPolicy,
    HitlistMSProtocolNormalizer,
    PeptideFlankHydrator,
)
from .modular import MHCInput

# Canonical Hitlist v14 shard -> role mapping (stream:*, validation:*, reference:*).
DEFAULT_V14_SHARD_ROLES: dict[str, str] = {
    "host_protein_sequences.parquet": "reference:host_proteome",
    "binding_and_stability_cls1.parquet": "stream:class1_quantitative_affinity",
    "binding_and_stability_cls2.parquet": "stream:class2_quantitative_affinity",
    "elution_ms_positives_cls1.parquet": "stream:class1_elution_ms",
    "elution_ms_positives_cls2.parquet": "stream:class2_elution_ms",
    "elution_ms_untyped_mhc.parquet": "stream:untyped_elution_ms",
    "tcell_and_tcr_cls1.parquet": "stream:class1_tcell_response",
    "tcell_and_tcr_cls2.parquet": "stream:class2_tcell_response",
    "bulk_proteomics_4enzyme_v1.parquet": "stream:bulk_proteomics_digests",
    "quantitative_apc_contrasts_v2.parquet": "stream:apc_perturbation_contrasts",
    "mechanistic_processing_v1.parquet": "stream:apc_perturbation_contrasts",
    "wave10_q1_processing_full.parquet": "stream:antigen_processing_cleavage",
    "wave10_yeast_continuous.parquet": "stream:yeast_display_binding",
    "wave10_q4_ms1_detect.parquet": "stream:bulk_proteomics_digests",
    "wave10_q5_nk_receptors.parquet": "stream:nk_receptor_binding",
    "wave10_q3_quant_abundance.parquet": "stream:quantitative_ms_abundance",
    "wave11_dia_dda_observations.parquet": "stream:quantitative_ms_abundance",
    "wave11_paired_dia_vs_dda.parquet": "stream:paired_dia_vs_dda_ms",
    "wave11_ms_physics_observations.parquet": "stream:ms_retention_time",
    "expanded_stability_val.parquet": "validation:expanded_stability_val",
}

DEFAULT_IGNORED_SHARDS: dict[str, str] = {
    "wave11_dia_dda_intensity.parquet": (
        "Intermediate flat intensity table superseded by "
        "wave11_dia_dda_observations.parquet and wave11_ms_physics_observations.parquet."
    ),
}

# Canonical Hitlist 4-table modality -> Presto plain-English stream mapping.
HITLIST_MODALITY_TO_STREAM: dict[str, str] = {
    "class1_elution_ms": "class1_elution_ms",
    "class2_elution_ms": "class2_elution_ms",
    "untyped_elution_ms": "untyped_elution_ms",
    "class1_quantitative_affinity": "class1_quantitative_affinity",
    "class2_quantitative_affinity": "class2_quantitative_affinity",
    "class1_qualitative_binding": "class1_qualitative_binding",
    "class2_qualitative_binding": "class2_qualitative_binding",
    "peptide_mhc_stability": "peptide_mhc_stability",
    "binding_and_stability": "class1_quantitative_affinity",
    "class1_tcell_response": "class1_tcell_response",
    "class2_tcell_response": "class2_tcell_response",
    "tcell_and_tcr": "class1_tcell_response",
    "paired_tcr_recognition": "paired_tcr_recognition",
    "antigen_processing": "antigen_processing_cleavage",
    "antigen_processing_cleavage": "antigen_processing_cleavage",
    "bulk_proteomics": "bulk_proteomics_digests",
    "bulk_proteomics_digests": "bulk_proteomics_digests",
    "apc_perturbation_contrasts": "apc_perturbation_contrasts",
    "yeast_display_binding": "yeast_display_binding",
    "nk_receptor_binding": "nk_receptor_binding",
    "quantitative_ms_abundance": "quantitative_ms_abundance",
    "ms_retention_time": "ms_retention_time",
    "ms_ion_mobility": "ms_ion_mobility",
    "paired_dia_vs_dda_ms": "paired_dia_vs_dda_ms",
}


def validate_corpus_directory_accounting(
    parquet_filenames: Iterable[str] | Path,
    *,
    active_shards: Mapping[str, str] | None = None,
    validation_shards: Iterable[str] = (),
    reference_shards: Iterable[str] = (),
    ignored_shards: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Fail fast if ANY ``.parquet`` file in a corpus directory is unaccounted for (#225).

    Returns a mapping ``filename -> assigned_role`` covering 100% of present Parquet files.
    """
    if isinstance(parquet_filenames, Path):
        if not parquet_filenames.is_dir():
            raise FileNotFoundError(f"Corpus directory does not exist: {parquet_filenames}")
        files = sorted(p.name for p in parquet_filenames.glob("*.parquet") if p.is_file())
    else:
        files = sorted(str(f) for f in parquet_filenames if str(f).endswith(".parquet"))

    roles: dict[str, str] = dict(DEFAULT_V14_SHARD_ROLES) if active_shards is None else {}
    if active_shards is not None:
        for fn, stream_name in active_shards.items():
            roles[str(fn)] = (
                stream_name
                if str(stream_name).startswith(("stream:", "validation:", "reference:"))
                else f"stream:{stream_name}"
            )
    for fn in validation_shards:
        roles[str(fn)] = f"validation:{Path(fn).stem}"
    for fn in reference_shards:
        roles[str(fn)] = f"reference:{Path(fn).stem}"

    eff_ignored = dict(DEFAULT_IGNORED_SHARDS if ignored_shards is None else ignored_shards)
    for fn, reason in eff_ignored.items():
        if not str(reason or "").strip():
            raise ValueError(
                f"ignored_shards entry {fn!r} must include a non-empty documented reason."
            )
        roles.setdefault(str(fn), f"ignored:{reason}")

    unaccounted = [fn for fn in files if fn not in roles]
    if unaccounted:
        raise ValueError(
            "Corpus 100% shard accounting failed — unaccounted .parquet shard(s) found: "
            f"{unaccounted}. Assign each shard to an active stream, validation panel, "
            "reference table, or explicit ignored_shards allowlist with a documented reason."
        )
    return {fn: roles[fn] for fn in files}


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


def write_corpus_manifest(
    corpus_dir: Path,
    *,
    shard_roles: Mapping[str, str] | None = None,
    ignored_shards: Mapping[str, str] | None = None,
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Scan ``corpus_dir`` and write canonical ``corpus_manifest.json`` with split counts."""
    import pyarrow.parquet as pq

    accounting = validate_corpus_directory_accounting(
        corpus_dir,
        active_shards=shard_roles,
        ignored_shards=ignored_shards,
    )
    shards_meta: dict[str, dict[str, Any]] = {}
    for fn, role in accounting.items():
        fp = corpus_dir / fn
        pf = pq.ParquetFile(fp)
        total_rows = int(pf.metadata.num_rows)
        entry: dict[str, Any] = {
            "role": role,
            "bytes": int(fp.stat().st_size),
            "total_rows": total_rows,
        }
        if "split" in pf.schema_arrow.names:
            sp_tbl = pq.read_table(fp, columns=["split"])
            splits = sp_tbl.column("split").to_pylist()
            entry["train_rows"] = sum(1 for s in splits if s == "train")
            entry["validation_rows"] = sum(1 for s in splits if s in ("val", "validation"))
            entry["test_rows"] = sum(1 for s in splits if s == "test")
        shards_meta[fn] = entry
    manifest: dict[str, Any] = {
        "schema": "presto.corpus_manifest.v1",
        "test_accessed": False,
        "shards": shards_meta,
    }
    if extra_meta:
        manifest.update(dict(extra_meta))
    out_path = corpus_dir / "corpus_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Canonical Hitlist 4-table unified export reader (hitlist#1723 - #1725)
# ---------------------------------------------------------------------------


def is_hitlist_unified_export_dir(path: str | Path) -> bool:
    """Detect Hitlist's canonical 4-table unified export layout.

    Supports both Hitlist ``2.210.0+`` per-modality directory layout
    (``observations/<modality>.parquet``) and single-file/hive ``observations.parquet``.
    """
    d = Path(path)
    if not d.is_dir():
        return False
    has_manifest = (d / "manifest.json").is_file()
    has_mhc = (d / "mhc_catalog.parquet").is_file()
    obs_dir = d / "observations"
    has_obs_dir = obs_dir.is_dir() and any(obs_dir.glob("*.parquet"))
    has_obs_file = (d / "observations.parquet").exists()
    return bool(has_manifest and has_mhc and (has_obs_dir or has_obs_file))


def _infer_stream_name(
    modality: str,
    endpoint: str,
    mhc_class: str,
    *,
    has_mhc: bool = True,
    has_tcr_aa: bool = False,
) -> str:
    mod = str(modality or "").strip().lower()
    ep_raw = str(endpoint or "").strip().lower()
    cls = str(mhc_class or "").strip().upper()
    ep = normalize_hitlist_endpoint_name(
        mod,
        ep_raw,
        has_mhc=has_mhc,
        has_tcr_aa=has_tcr_aa,
    )
    if mod in HITLIST_MODALITY_TO_STREAM and mod not in (
        "binding_and_stability",
        "tcell_and_tcr",
        "antigen_processing",
    ):
        return HITLIST_MODALITY_TO_STREAM[mod]
    if ep in ("half_life", "koff", "kon", "tm", "td50"):
        return "peptide_mhc_stability"
    if ep == "qualitative_binding":
        return "class2_qualitative_binding" if cls == "II" else "class1_qualitative_binding"
    if ep in ("ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50"):
        return "class2_quantitative_affinity" if cls == "II" else "class1_quantitative_affinity"
    if ep == "untyped_mhc_ms_observation":
        return "untyped_elution_ms"
    if ep == "elution_observation":
        return "class2_elution_ms" if cls == "II" else "class1_elution_ms"
    if ep in ("tcr_binding", "tcr_response"):
        return "paired_tcr_recognition"
    if ep == "tcell_response":
        return "class2_tcell_response" if cls == "II" else "class1_tcell_response"
    if ep == "ms_quantity:retention_time":
        return "ms_retention_time"
    if ep == "ms_quantity:ion_mobility":
        return "ms_ion_mobility"
    if ep.startswith("elution_quantity:") or ep.startswith("cellular_quantity:"):
        return "quantitative_ms_abundance"
    if ep.startswith("pmhc_quantity:nk_"):
        return "nk_receptor_binding"
    if ep.startswith("pmhc_quantity:"):
        return "yeast_display_binding"
    if ep == "ms_response":
        return "ms1_detectability"
    if ep in ("digest_observation", "proteasome_observation", "tap_transport", "tap_ic50"):
        return "antigen_processing_cleavage"
    if ep == "bulk_observation":
        return "bulk_proteomics_digests"
    return HITLIST_MODALITY_TO_STREAM.get(mod, "class1_elution_ms")


def _load_mhc_catalog_table(
    catalog_path: Path,
    *,
    enrich_mhc_fn: Callable[[MHCInput], MHCInput] | None = None,
) -> tuple[dict[int, MHCInput], tuple[MHCInput, ...], dict[int, int]]:
    """Load deduplicated ``mhc_catalog.parquet`` into shared 4-domain ``MHCInput``s."""
    import pyarrow.parquet as pq

    tbl = pq.read_table(catalog_path)
    cols = set(tbl.schema.names)
    rows = tbl.to_pylist()
    by_id: dict[int, MHCInput] = {}
    ordered: list[MHCInput] = []
    id_to_slot: dict[int, int] = {}
    for row in rows:
        mid = int(row["mhc_id"])
        mhc_cls = str(row.get("mhc_class") or "I").strip().upper()
        if mhc_cls not in ("I", "II"):
            mhc_cls = "I"
        sp = str(row.get("species") or "").strip() or None
        prov: dict[str, Any] = {}
        if "canonical_allele" in cols and row.get("canonical_allele"):
            prov["allele"] = str(row["canonical_allele"])
        if "gene" in cols and row.get("gene"):
            prov["gene"] = str(row["gene"])
        for extra_k in ("species_category", "binding_groove", "groove_surface"):
            if extra_k in cols and row.get(extra_k):
                prov[extra_k] = str(row[extra_k])
        if "is_mutant" in cols and row.get("is_mutant") is not None:
            prov["is_mutant"] = bool(row["is_mutant"])
        m_obj = MHCInput(
            mhc_class=mhc_cls,  # type: ignore[arg-type]
            groove1=str(row.get("groove1") or ""),
            groove2=str(row.get("groove2") or ""),
            stalk1=str(row.get("stalk1") or ""),
            stalk2=str(row.get("stalk2") or ""),
            species1=sp,
            species2=sp,
            provenance=prov,
        )
        if enrich_mhc_fn is not None:
            m_obj = enrich_mhc_fn(m_obj)
        id_to_slot[mid] = len(ordered)
        ordered.append(m_obj)
        by_id[mid] = m_obj
    return by_id, tuple(ordered), id_to_slot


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


def _prune_all_empty_columns(tbl: Any) -> Any:
    """Drop 100%-null or 100%-empty-string non-core columns in C++ (0 data loss)."""
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    n = int(tbl.num_rows)
    if n == 0:
        return tbl
    keep_names: list[str] = []
    for col_name in tbl.schema.names:
        if col_name in _CORE_KEEP_COLS:
            keep_names.append(col_name)
            continue
        col = tbl[col_name]
        if int(col.null_count) >= n:
            continue
        if pa.types.is_string(col.type) or pa.types.is_large_string(col.type):
            max_len = pc.max(pc.utf8_length(col)).as_py()
            if max_len is None or int(max_len) == 0:
                continue
        keep_names.append(col_name)
    if len(keep_names) == len(tbl.schema.names):
        return tbl
    return tbl.select(keep_names)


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
    source_col = (
        _str_col("dataset_id", "hitlist_export")
        if "dataset_id" in names
        else _str_col("study_id", "hitlist_export")
    )

    # Canonicalize summary endpoint column via dictionary encoding (O(unique_endpoints)!)
    raw_ep_col = _str_col("endpoint", "elution_observation")
    raw_mod_col = _str_col("modality", "")
    raw_unit_col = _str_col("unit", "")
    raw_rec_col = _str_col("receptor_gene", "")
    # Fast path for single-modality streams whose canonical endpoint is constant
    _const_ep_by_stream = {
        "class1_elution_ms": "elution_observation",
        "class2_elution_ms": "elution_observation",
        "untyped_elution_ms": "untyped_mhc_ms_observation",
        "ms_retention_time": "ms_quantity:retention_time",
        "ms_ion_mobility": "ms_quantity:ion_mobility",
        "quantitative_ms_abundance": "elution_quantity:intensity",
        "yeast_display_binding": "pmhc_quantity:yeast_display",
        "bulk_proteomics_digests": "bulk_observation",
        "ms1_detectability": "ms_response",
    }
    if stream_name in _const_ep_by_stream:
        ep_col = pa.array([_const_ep_by_stream[stream_name]] * n, type=pa.string())
    else:
        ep_dict = pc.dictionary_encode(raw_ep_col).combine_chunks()
        if "modality" not in names and "unit" not in names and "receptor_gene" not in names:
            mapped_u = [
                normalize_hitlist_endpoint_name("", str(u or ""), has_mhc=True)
                for u in ep_dict.dictionary.to_pylist()
            ]
            ep_col = pc.take(pa.array(mapped_u, type=pa.string()), ep_dict.indices)
        else:
            mods_l = raw_mod_col.to_pylist()
            eps_l = raw_ep_col.to_pylist()
            units_l = raw_unit_col.to_pylist()
            recs_l = raw_rec_col.to_pylist()
            nals_l = n_al_col.to_pylist()
            ep_col = pa.array(
                [
                    normalize_hitlist_endpoint_name(
                        str(m or ""),
                        str(e or ""),
                        raw_unit=str(u or ""),
                        receptor_gene=str(rg or ""),
                        has_mhc=bool(na and int(na) > 0),
                    )
                    for m, e, u, rg, na in zip(mods_l, eps_l, units_l, recs_l, nals_l, strict=True)
                ],
                type=pa.string(),
            )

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

    qual_col = _str_col("qualifier", "=")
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

    cols_pa: dict[str, Any] = {
        "split": _dict_enc(split_col),
        "endpoint": _dict_enc(ep_col),
        "source": _dict_enc(source_col),
        "mhc_class": _dict_enc(_str_col("mhc_class", "I")),
        "peptide": peps,
        "peptide_len": pep_lens,
        "value": val_col,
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
    from .corpus_builder import ClassSeparatedProtectedIndex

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


_PREVENT_VAL_LEAK_RT_VAL_STUDIES: tuple[str, ...] = ("sarkizova_2020_monoallelic_hla1",)
_PREVENT_VAL_LEAK_IM_VAL_STUDIES: tuple[str, ...] = ("hofer_2023_tofims_pasef",)
_IL_HASH_90_10_MODALITIES: frozenset[str] = frozenset(
    {
        "antigen_processing",
        "yeast_display_binding",
        "nk_receptor_binding",
        "quantitative_ms_abundance",
    }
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
    if "species_mhc" in names:
        sp_low = pc.utf8_lower(
            pc.utf8_trim_whitespace(pc.fill_null(tbl["species_mhc"].cast(pa.string()), ""))
        )
        for pref in exclude_prefixes:
            keep = pc.and_(keep, pc.invert(pc.starts_with(sp_low, pref)))
    if "mhc_ids" in names and excluded_mhc_ids:
        mids_arr = tbl["mhc_ids"].combine_chunks()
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


def extract_dia_vs_dda_pairs_from_contrasts(
    contrasts_table: Any | None,
    *,
    split: str = "train",
    protected: Any | None = None,
    split_policy: str = "hitlist_native",
) -> list[tuple[str, float]]:
    """Extract median-aggregated ``(peptide, delta_centered)`` DIA-vs-DDA pairs cleanly."""
    if contrasts_table is None or int(contrasts_table.num_rows) == 0:
        return []
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    names = set(contrasts_table.schema.names)
    if not {"contrast_type", "peptide", "delta_value"} <= names:
        return []
    ct = pc.utf8_lower(
        pc.utf8_trim_whitespace(
            pc.fill_null(contrasts_table["contrast_type"].cast(pa.string()), "")
        )
    )
    mask = pc.equal(ct, "dia_vs_dda")
    is_val_req = str(split).strip().lower() in ("val", "validation")
    if split_policy == "hitlist_native" and "split" in names:
        target_splits = {"val", "validation"} if is_val_req else {str(split).strip().lower()}
        sp = pc.utf8_lower(
            pc.utf8_trim_whitespace(
                pc.fill_null(contrasts_table["split"].cast(pa.string()), "train")
            )
        )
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
    if split_policy == "presto_canonical_embargo":
        is_val_m = _il_peptide_is_val_mask(peps, salt="w11_diadda")
        keep = pc.and_(keep, is_val_m if is_val_req else pc.invert(is_val_m))
    if protected is not None and not is_val_req:
        keep = pc.and_(keep, _filter_table_by_protected(sub, peps, protected))
    sub = sub.filter(pc.fill_null(keep, False)).combine_chunks()
    if int(sub.num_rows) == 0:
        return []
    peps = pc.utf8_upper(
        pc.utf8_trim_whitespace(pc.fill_null(sub["peptide"].cast(pa.string()), ""))
    )
    by_pep: dict[str, list[float]] = {}
    has_du = "delta_unit" in sub.schema.names
    du_list = sub["delta_unit"].to_pylist() if has_du else ["log10"] * int(sub.num_rows)
    _log10_of_2 = 0.3010299956639812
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
) -> ArrowObservationPool | None:
    """Convert Hitlist ``contrasts.parquet`` perturbation pairs into ``QUANT_CONTRAST_KEY`` rows."""
    if contrasts_table is None or int(contrasts_table.num_rows) == 0:
        return None
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    from .quantitative_processing_ingestion import _map_perturbation_to_context
    from ..training.apc_contrasts import QUANT_CONTRAST_KEY

    pc: Any = _pc_mod
    policy = curation_policy if curation_policy is not None else ContrastCurationPolicy()
    names = set(contrasts_table.schema.names)
    if not {"contrast_type", "peptide", "delta_value"} <= names:
        return None

    target_types = (
        "apc_perturbation",
        "cytokine_stimulation",
        "dm_editing",
        "proteasome_isoform",
        "erap_allotype",
    )
    ct = pc.utf8_lower(
        pc.utf8_trim_whitespace(
            pc.fill_null(contrasts_table["contrast_type"].cast(pa.string()), "")
        )
    )
    mask = pc.is_in(ct, value_set=pa.array(list(target_types)))
    is_val_req = str(split).strip().lower() in ("val", "validation")
    if split_policy == "hitlist_native" and "split" in names:
        target_splits = {"val", "validation"} if is_val_req else {str(split).strip().lower()}
        sp = pc.utf8_lower(
            pc.utf8_trim_whitespace(
                pc.fill_null(contrasts_table["split"].cast(pa.string()), "train")
            )
        )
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
    if excl_pref and not is_val_req:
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
    if protected is not None and not is_val_req:
        keep = pc.and_(keep, _filter_table_by_protected(sub, peps, protected))
    sub = sub.filter(pc.fill_null(keep, False)).combine_chunks()
    if int(sub.num_rows) == 0:
        return None

    n_sub = int(sub.num_rows)
    if max_rows is not None and int(max_rows) > 0 and n_sub > int(max_rows):
        step = max(1, n_sub // int(max_rows))
        sub = sub.take(pa.array(np.arange(0, n_sub, step, dtype=np.int32)[: int(max_rows)]))

    # Materialize compact ZSTD-compressed Observation dicts for train_v8 apc_contrast_loss
    from .arrow_pool import _ZstdRowStore
    from .modular import SCHEMA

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

    def _infer_pert_mode(ctype_s: str, cond_a_s: str, pert_s: str) -> str:
        c_low = f"{cond_a_s} {pert_s}".lower()
        if ctype_s == "cytokine_stimulation" or any(
            k in c_low for k in ("ifng", "ifn_g", "tnfa", "gmcsf", "il4")
        ):
            return "cytokine"
        if any(k in c_low for k in ("inhib", "epox", "carfilz", "bortez", "mg132", "palbo")):
            return "inhibitor"
        if any(k in c_low for k in ("oe", "overexpr", "transfect", "transduc", "+dm", "erap2_oe")):
            return "overexpression"
        if any(k in c_low for k in ("kd", "sirna", "shrna", "knockdown")):
            return "knockdown"
        if ctype_s in ("dm_editing", "apc_perturbation"):
            return "knockout"
        return "knockout"

    sub_names = set(sub.schema.names)
    idx_r = 0
    n_censored = 0
    n_flank_hydrated = 0
    for rec_batch in sub.to_batches(max_chunksize=16_384):
        for row in rec_batch.to_pylist():
            idx_r += 1
            pep_s = str(row.get("peptide") or "").strip().upper()
            du_s = str(row.get("delta_unit") or "").strip().lower()
            d_raw = row.get("delta_value")
            if not pep_s:
                continue
            d_f: float | None = None
            if d_raw is not None:
                d_cand = float(d_raw)
                if math.isfinite(d_cand):
                    d_f = d_cand
            if d_f is None and du_s != "presence_delta":
                continue
            va_raw = row.get("value_a")
            vb_raw = row.get("value_b")
            va_f = float(va_raw) if va_raw is not None else None
            vb_f = float(vb_raw) if vb_raw is not None else None
            ctype_s = str(row.get("contrast_type") or "").strip().lower()
            cond_a = str(row.get("condition_a") or "").strip()
            pert_t = str(row.get("perturbation_target") or "").strip()
            pmode = _infer_pert_mode(ctype_s, cond_a, pert_t)
            mapped = _map_perturbation_to_context(pert_t, pmode, cond_a)
            if mapped is None:
                continue
            intervs, cytos, comps, ctrl_i, ctrl_c, ctrl_comp = mapped
            raw_mids = row.get("mhc_ids") or ()
            slot_ids = [int(id_to_slot[int(m)]) for m in raw_mids if int(m) in id_to_slot]
            ds_id = str(row.get("dataset_id") or row.get("study_id") or "hitlist_contrasts")
            curated = policy.curate(
                perturbation_target=pert_t,
                perturbation_mode=pmode,
                delta_value=d_f,
                delta_unit=du_s,
                dataset_id=ds_id,
                contrast_type=ctype_s,
                has_mhc=bool(slot_ids),
                value_a=va_f,
                value_b=vb_f,
            )
            if curated is None:
                continue
            if curated.fc_censor_status != "exact":
                n_censored += 1
            m_cls = (
                str(mhc_by_id[int(raw_mids[0])].mhc_class)
                if (raw_mids and int(raw_mids[0]) in mhc_by_id)
                else "I"
            )
            sg_id = str(row.get("sample_group_id") or ds_id)

            ms_map: dict[str, str] = {}
            for col_k, axis_k in _HITLIST_MS_AXIS_COLUMNS:
                if col_k in sub_names:
                    mv_c = canonicalize_hitlist_ms_assay_value(axis_k, row.get(col_k))
                    if mv_c:
                        ms_map[axis_k] = mv_c

            ctx_d: dict[str, Any] = {}
            if intervs:
                ctx_d["interventions"] = {k: {"state": v.state} for k, v in intervs.items()}
            if cytos:
                ctx_d["cytokines"] = {k: {"state": v.state} for k, v in cytos.items()}
            if comps:
                ctx_d["components"] = {k: {"state": v.state} for k, v in comps.items()}
            if ms_map:
                ctx_d["ms_assay"] = ms_map
            # Hydrate flanks from row columns or shared PeptideFlankHydrator (hitlist#1771)
            row_sn = str(row.get("source_n") or "").strip().upper()
            row_sc = str(row.get("source_c") or "").strip().upper()
            if row_sn or row_sc:
                if row_sn:
                    ctx_d["source_n"] = row_sn
                if row_sc:
                    ctx_d["source_c"] = row_sc
            elif flank_hydrator is not None:
                got_f = flank_hydrator.lookup(pep_s)
                if got_f is not None:
                    h_sn, h_sc, h_nt, h_ct = got_f
                    if h_sn:
                        ctx_d["source_n"] = h_sn
                    if h_sc:
                        ctx_d["source_c"] = h_sc
                    ctx_d["n_terminus"] = bool(h_nt)
                    ctx_d["c_terminus"] = bool(h_ct)
                    n_flank_hydrated += 1

            obs_d: dict[str, Any] = {
                "schema": SCHEMA,
                "observation_id": str(row.get("contrast_id") or f"hl4_ctr:{idx_r}"),
                "endpoint": "elution_observation" if slot_ids else "proteasome_observation",
                "source": ds_id,
                "peptide": pep_s,
                "mhc_ids": slot_ids,
                "context": ctx_d,
                "split": "validation" if str(split).lower() in ("val", "validation") else "train",
                "value": 1.0,
                "unit": "binary",
                "qualifier": "=",
                "provenance": {
                    "study_id": str(row.get("study_id") or ds_id),
                    "dataset_id": ds_id,
                    QUANT_CONTRAST_KEY: {
                        "dataset_id": ds_id,
                        "plex_id": sg_id,
                        "condition_id": cond_a,
                        "control_condition_id": str(row.get("condition_b") or ""),
                        "perturbation_target": pert_t,
                        "perturbation_mode": pmode,
                        "contrast_type": ctype_s,
                        "target_log2_fc": curated.target_log2_fc,
                        "fc_censor_status": curated.fc_censor_status,
                        "calibration_mode": curated.calibration_mode,
                        "weight": curated.weight,
                        "control_interventions": ctrl_i,
                        "control_cytokines": ctrl_c,
                        "control_components": ctrl_comp or {},
                    },
                },
            }
            rows_json.append(json.dumps(obs_d, separators=(",", ":")).encode("utf-8"))
            out_splits.append(obs_d["split"])
            out_eps.append(obs_d["endpoint"])
            out_srcs.append(ds_id)
            out_cls.append(m_cls)
            out_peps.append(pep_s)
            out_lens.append(len(pep_s))
            out_vals.append(1.0)
            out_quals.append("=")
            out_nals.append(len(slot_ids))
            out_perts.append(pert_t or cond_a or "default")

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

    @property
    def contrasts(self) -> dict[str, list[dict[str, Any]]]:
        """Materialize contrasts grouped by ``contrast_type`` (prefer columnar helpers at scale)."""
        out: dict[str, list[dict[str, Any]]] = {}
        if self.contrasts_table is None or int(self.contrasts_table.num_rows) == 0:
            return out
        for cr in self.contrasts_table.to_pylist():
            ctype = str(cr.get("contrast_type") or "unknown").strip().lower()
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
) -> HitlistUnifiedExport:
    """Read Hitlist's canonical 4-table lossless export (``hitlist#1723``-``#1725``).

    Vectorized C++ PyArrow path (ZERO ``row_json``, ZERO ``json.dumps``/``json.loads``):
      - Enforces ``test_accessed=False`` hygiene and 100% row conservation vs ``manifest.json``.
      - Resolves ``mhc_ids`` directly against ``mhc_catalog.parquet`` with zero ``mhcseqs`` calls.
      - Runs vectorized C++ filters on ``split`` (or ``presto_canonical_embargo``), canonical
        20-AA peptides, wet-lab ``value_status``, holdout species, and optional ``protected``
        embargo (via ``pc.dictionary_encode`` unique-peptide evaluation).
      - Keeps each stream in a native columnar ``_ColumnarArrowRowStore``-backed pool.
    """
    import pyarrow as pa
    import pyarrow.compute as _pc_mod
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    pc: Any = _pc_mod
    d = Path(export_dir)
    sp_req = str(split).strip().lower()
    if sp_req == "test" and not allow_test_split:
        raise PermissionError("Refusing to load sealed TEST split (test_accessed=False policy).")
    if split_policy not in ("hitlist_native", "presto_canonical_embargo"):
        raise ValueError(
            f"Unsupported split_policy={split_policy!r}; expected 'hitlist_native' or "
            "'presto_canonical_embargo'"
        )
    if split_policy == "presto_canonical_embargo" and sp_req == "train" and protected is None:
        raise ValueError(
            "split_policy='presto_canonical_embargo' requires a ClassSeparatedProtectedIndex"
        )
    manifest_path = d / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in Hitlist unified export: {d}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if manifest.get("zero_export_caps") is False:
        raise ValueError(
            "Hitlist unified export manifest reports zero_export_caps=False; "
            "lossless export required."
        )

    mhc_by_id, mhc_tuple, id_to_slot = _load_mhc_catalog_table(
        d / "mhc_catalog.parquet", enrich_mhc_fn=enrich_mhc_fn
    )
    raw_excl_species = tuple(str(s).strip().lower() for s in exclude_mhc_species if str(s).strip())
    eff_excl_species = (
        raw_excl_species
        if raw_excl_species
        else (
            ("gallus", "canis")
            if (split_policy == "presto_canonical_embargo" and sp_req == "train")
            else ()
        )
    )
    excluded_mhc_ids: set[int] = (
        {
            mid
            for mid, m_obj in mhc_by_id.items()
            if any(
                str(m_obj.species1 or "").strip().lower().startswith(p)
                or str(m_obj.species2 or "").strip().lower().startswith(p)
                for p in eff_excl_species
            )
        }
        if eff_excl_species
        else set()
    )
    skip_mod_set = {str(m).strip().lower() for m in skip_modalities if str(m).strip()}

    obs_dir = d / "observations"
    obs_file = d / "observations.parquet"
    if obs_dir.is_dir() and any(obs_dir.glob("*.parquet")):
        obs_sources = sorted(obs_dir.glob("*.parquet"))
    elif obs_file.exists():
        obs_sources = [obs_file]
    else:
        raise FileNotFoundError(
            f"Missing observations/<modality>.parquet or observations.parquet in {d}"
        )

    is_val_req = sp_req in ("val", "validation")
    target_splits = {"val", "validation"} if is_val_req else {sp_req}

    # Verify 100% row conservation via Parquet metadata (zero Python row scan!)
    total_seen_rows = 0
    for src_path in obs_sources:
        if src_path.is_file():
            total_seen_rows += int(pq.ParquetFile(src_path).metadata.num_rows)
        else:
            total_seen_rows += int(
                ds.dataset(src_path, format="parquet", partitioning="hive").count_rows()
            )
    expected_total = manifest.get("n_total_observations")
    if expected_total is None:
        expected_total = manifest.get("observations_total_rows")
    if expected_total is None:
        obs_meta = (manifest.get("tables") or {}).get("observations")
        if isinstance(obs_meta, Mapping):
            expected_total = obs_meta.get("n_rows")
    if expected_total is not None and int(expected_total) != total_seen_rows:
        raise ValueError(
            f"Hitlist unified export row-conservation mismatch: manifest reports "
            f"{int(expected_total):,} total rows, observed {total_seen_rows:,}."
        )

    # Stream one modality source at a time to keep peak RAM low even at 25M+ rows!
    stream_tables: dict[str, list[Any]] = {}
    n_kept_total = 0

    for src_path in obs_sources:
        stem_mod = src_path.stem.strip().lower() if src_path.is_file() else ""
        if stem_mod and stem_mod in skip_mod_set:
            continue
        if (
            split_policy == "presto_canonical_embargo"
            and is_val_req
            and stem_mod
            in (
                "class1_elution_ms",
                "class2_elution_ms",
                "untyped_elution_ms",
                "binding_and_stability",
                "tcell_and_tcr",
                "bulk_proteomics",
            )
        ):
            # Canonical Presto validation panels evaluate these streams directly
            continue

        src_ds = ds.dataset(src_path, format="parquet", partitioning="hive")
        schema_names = set(src_ds.schema.names)
        if split_policy == "hitlist_native" and "split" in schema_names:
            split_filter = ds.field("split").isin(sorted(target_splits))
            tbl = src_ds.to_table(filter=split_filter)
        elif split_policy == "presto_canonical_embargo":
            if stem_mod == "ms_retention_time" and "dataset_id" in schema_names:
                val_ds_f = ds.field("dataset_id").isin(list(_PREVENT_VAL_LEAK_RT_VAL_STUDIES))
                tbl = src_ds.to_table(filter=val_ds_f if is_val_req else ~val_ds_f)
            elif stem_mod == "ms_ion_mobility" and "dataset_id" in schema_names:
                val_ds_f = ds.field("dataset_id").isin(list(_PREVENT_VAL_LEAK_IM_VAL_STUDIES))
                tbl = src_ds.to_table(filter=val_ds_f if is_val_req else ~val_ds_f)
            else:
                tbl = src_ds.to_table()
        else:
            tbl = src_ds.to_table() if "train" in target_splits else pa.table({})

        # Vectorized C++ hygiene, canonical 20-AA, wet-lab QC, holdout species, & embargo filters
        default_cls = (
            "I"
            if stem_mod == "class1_elution_ms"
            else ("II" if stem_mod == "class2_elution_ms" else None)
        )
        if tbl.num_rows > 0 and "peptide" in schema_names:
            pep_norm = pc.utf8_upper(
                pc.utf8_trim_whitespace(pc.fill_null(tbl["peptide"].cast(pa.string()), ""))
            )
            keep_mask = pc.and_(
                pc.greater_equal(pc.utf8_length(pep_norm), int(min_peptide_len)),
                pc.match_substring_regex(pep_norm, "^[ACDEFGHIKLMNPQRSTVWY]+$"),
            )
            # Pure wet-lab QC: exclude predicted/failed/unsearched rows
            if "value_status" in schema_names:
                vstat_c = pc.utf8_lower(
                    pc.utf8_trim_whitespace(pc.fill_null(tbl["value_status"].cast(pa.string()), ""))
                )
                keep_mask = pc.and_(
                    keep_mask,
                    pc.invert(
                        pc.is_in(
                            vstat_c,
                            value_set=pa.array(
                                ["predicted_not_measured", "failed_qc", "unsearched"]
                            ),
                        )
                    ),
                )
            # Exclude PMID 22394599 (inverted t1/2_on, #1718) from binding_and_stability
            if stem_mod == "binding_and_stability" and "pmid" in schema_names:
                pm_s = pc.fill_null(tbl["pmid"].cast(pa.string()), "")
                keep_mask = pc.and_(keep_mask, pc.not_equal(pm_s, "22394599"))
            # Exclude relative ratios from absolute quantitative MS intensity
            if stem_mod == "quantitative_ms_abundance" and "endpoint" in schema_names:
                ep_l = pc.utf8_lower(
                    pc.utf8_trim_whitespace(pc.fill_null(tbl["endpoint"].cast(pa.string()), ""))
                )
                keep_mask = pc.and_(keep_mask, pc.not_equal(ep_l, "ratio_or_fold_change"))
            # Exclude stray nM IC50 & missing rows from yeast_display_binding
            if stem_mod == "yeast_display_binding":
                if "endpoint" in schema_names:
                    ep_l = pc.utf8_lower(
                        pc.utf8_trim_whitespace(pc.fill_null(tbl["endpoint"].cast(pa.string()), ""))
                    )
                    keep_mask = pc.and_(keep_mask, pc.not_equal(ep_l, "mhc_binding_ic50"))
                if "value_status" in schema_names:
                    vstat_y = pc.utf8_lower(
                        pc.utf8_trim_whitespace(
                            pc.fill_null(tbl["value_status"].cast(pa.string()), "")
                        )
                    )
                    keep_mask = pc.and_(keep_mask, pc.not_equal(vstat_y, "missing"))
            # Exclude unsupported non-cleavage/non-elution rows from antigen_processing
            if stem_mod == "antigen_processing" and "endpoint" in schema_names:
                ep_l = pc.utf8_lower(
                    pc.utf8_trim_whitespace(pc.fill_null(tbl["endpoint"].cast(pa.string()), ""))
                )
                keep_mask = pc.and_(
                    keep_mask,
                    pc.invert(
                        pc.is_in(
                            ep_l,
                            value_set=pa.array(
                                [
                                    "tapasin_dependence_score",
                                    "mhc_surface_stabilization",
                                    "other",
                                ]
                            ),
                        )
                    ),
                )
            # Require resolved MHC grooves on pMHC/cellular/T-cell/qMS streams
            if "mhc_ids" in schema_names and stem_mod in (
                "binding_and_stability",
                "tcell_and_tcr",
                "quantitative_ms_abundance",
                "yeast_display_binding",
                "nk_receptor_binding",
            ):
                keep_mask = pc.and_(keep_mask, pc.greater(pc.list_value_length(tbl["mhc_ids"]), 0))
            if "value" in schema_names and stem_mod in (
                "binding_and_stability",
                "tcell_and_tcr",
                "yeast_display_binding",
                "nk_receptor_binding",
                "ms_retention_time",
                "ms_ion_mobility",
            ):
                keep_mask = pc.and_(keep_mask, pc.is_finite(tbl["value"].cast(pa.float64())))
            if split_policy == "presto_canonical_embargo" and stem_mod in _IL_HASH_90_10_MODALITIES:
                is_val_m = _il_peptide_is_val_mask(pep_norm, salt=f"hl_{stem_mod}")
                keep_mask = pc.and_(keep_mask, is_val_m if is_val_req else pc.invert(is_val_m))
            if eff_excl_species and not is_val_req:
                keep_mask = pc.and_(
                    keep_mask,
                    _holdout_species_keep_mask(
                        tbl,
                        excluded_mhc_ids=excluded_mhc_ids,
                        exclude_prefixes=eff_excl_species,
                    ),
                )
            if protected is not None and not is_val_req:
                keep_mask = pc.and_(
                    keep_mask,
                    _filter_table_by_protected(
                        tbl, pep_norm, protected, default_mhc_class=default_cls
                    ),
                )
            tbl = _prune_all_empty_columns(tbl)
            schema_names = set(tbl.schema.names)
            tbl = tbl.filter(pc.fill_null(keep_mask, False))

        n_kept = int(tbl.num_rows)
        if n_kept == 0:
            continue
        n_kept_total += n_kept

        # Validate mhc_ids foreign keys in bulk (unique IDs only!)
        if "mhc_ids" in schema_names:
            flat_mids = pc.list_flatten(tbl["mhc_ids"])
            if len(flat_mids) > 0:
                uniq_mids = pc.unique(flat_mids).to_pylist()
                missing_mids = [
                    int(m) for m in uniq_mids if m is not None and int(m) not in id_to_slot
                ]
                if missing_mids:
                    raise KeyError(
                        "Observations reference missing mhc_id(s) not in catalog: "
                        f"{missing_mids[:5]}"
                    )

        # Route any allele-less rows inside class1/2_elution_ms cleanly into untyped_elution_ms!
        if (
            len(obs_sources) > 1
            and stem_mod in ("class1_elution_ms", "class2_elution_ms")
            and "mhc_ids" in schema_names
        ):
            has_m = pc.greater(pc.list_value_length(tbl["mhc_ids"]), 0)
            if bool(pc.all(has_m).as_py()):
                stream_tables.setdefault(HITLIST_MODALITY_TO_STREAM[stem_mod], []).append(
                    _compact_arrow_table_lossless(tbl)
                )
            else:
                typed_tbl = tbl.filter(has_m)
                untyped_tbl = tbl.filter(pc.invert(has_m))
                if typed_tbl.num_rows > 0:
                    stream_tables.setdefault(HITLIST_MODALITY_TO_STREAM[stem_mod], []).append(
                        _compact_arrow_table_lossless(typed_tbl)
                    )
                if untyped_tbl.num_rows > 0:
                    stream_tables.setdefault("untyped_elution_ms", []).append(
                        _compact_arrow_table_lossless(untyped_tbl)
                    )
            continue

        # Fast path: single-stream modality Parquet file -> ZERO Python row scan!
        if (
            len(obs_sources) > 1
            and stem_mod in HITLIST_MODALITY_TO_STREAM
            and stem_mod not in ("binding_and_stability", "tcell_and_tcr", "antigen_processing")
        ):
            stream_tables.setdefault(HITLIST_MODALITY_TO_STREAM[stem_mod], []).append(
                _compact_arrow_table_lossless(tbl)
            )
            continue

        mods = tbl["modality"].to_pylist() if "modality" in schema_names else [""] * n_kept
        eps = (
            tbl["endpoint"].to_pylist()
            if "endpoint" in schema_names
            else ["elution_observation"] * n_kept
        )
        raw_cls = tbl["mhc_class"].to_pylist() if "mhc_class" in schema_names else [None] * n_kept
        mids_col = tbl["mhc_ids"].to_pylist() if "mhc_ids" in schema_names else [None] * n_kept
        tcr_a_col = tbl["tcr_alpha"].to_pylist() if "tcr_alpha" in schema_names else [""] * n_kept
        tcr_b_col = tbl["tcr_beta"].to_pylist() if "tcr_beta" in schema_names else [""] * n_kept
        from .arrow_pool import _is_canonical_aa_seq

        by_stream: dict[str, list[int]] = {}
        for i in range(n_kept):
            mids_i = mids_col[i] or ()
            cls_i = (
                str(mhc_by_id[int(mids_i[0])].mhc_class)
                if mids_i
                else (str(raw_cls[i] or "U").upper())
            )
            has_tcr = _is_canonical_aa_seq(tcr_a_col[i], min_len=6) and _is_canonical_aa_seq(
                tcr_b_col[i], min_len=6
            )
            sname = _infer_stream_name(
                str(mods[i] or stem_mod),
                str(eps[i] or ""),
                cls_i,
                has_mhc=bool(mids_i),
                has_tcr_aa=has_tcr,
            )
            by_stream.setdefault(sname, []).append(i)
        for sname, idxs in by_stream.items():
            sub_tbl = tbl.take(pa.array(idxs, type=pa.int32()))
            stream_tables.setdefault(sname, []).append(_compact_arrow_table_lossless(sub_tbl))

    # Build one compact PeptideFlankHydrator from already-loaded flank-bearing streams (zero I/O)
    flank_hydrator = PeptideFlankHydrator()
    for src_s in (
        "class1_elution_ms",
        "class2_elution_ms",
        "untyped_elution_ms",
        "antigen_processing_cleavage",
    ):
        for t_f in stream_tables.get(src_s, ()):
            flank_hydrator.register_arrow_table(t_f)

    norm_receipt: dict[str, Any] = {
        "flank_hydrator_unique_peptides": len(flank_hydrator),
        "alkylation_remapped_rows": {},
        "flanks_hydrated_rows": {},
    }
    _hydrate_streams = frozenset(
        {
            "quantitative_ms_abundance",
            "class1_tcell_response",
            "class2_tcell_response",
            "paired_tcr_recognition",
        }
    )

    pools: dict[str, ArrowObservationPool] = {}
    pp_map = dict(stream_postprocess or {})
    for sname, tbl_list in stream_tables.items():
        if len(tbl_list) == 1:
            merged = tbl_list[0]
        else:
            # Align any dictionary-vs-string columns across shards before concatenating
            dict_cols: set[str] = set()
            for t_i in tbl_list:
                for fld in t_i.schema:
                    if pa.types.is_dictionary(fld.type):
                        dict_cols.add(fld.name)
            aligned: list[Any] = []
            for t_i in tbl_list:
                if not dict_cols:
                    aligned.append(t_i)
                    continue
                cols_a: dict[str, Any] = {}
                for cname in t_i.schema.names:
                    col = t_i[cname]
                    if cname in dict_cols and (
                        pa.types.is_string(col.type) or pa.types.is_large_string(col.type)
                    ):
                        col = pc.dictionary_encode(col)
                    cols_a[cname] = col
                aligned.append(pa.table(cols_a))
            merged = pa.concat_tables(aligned, promote_options="default")
        merged, n_alk_remap = HitlistMSProtocolNormalizer.normalize_alkylation_column(
            merged, stream_name=sname
        )
        if n_alk_remap > 0:
            norm_receipt["alkylation_remapped_rows"][sname] = n_alk_remap
        if sname in _hydrate_streams and len(flank_hydrator) > 0:
            merged, n_flk_hyd = flank_hydrator.hydrate_arrow_table(merged)
            if n_flk_hyd > 0:
                norm_receipt["flanks_hydrated_rows"][sname] = n_flk_hyd
        pools[sname] = _build_columnar_arrow_pool(
            merged,
            mhc_objs=mhc_tuple,
            mhc_id_to_slot=id_to_slot,
            total_in_shard=int(merged.num_rows),
            stream_name=sname,
            postprocess=pp_map.get(sname),
        )

    contrasts_table: Any | None = None
    contrasts_path = d / "contrasts.parquet"
    if load_contrasts and contrasts_path.is_file():
        c_ds = ds.dataset(contrasts_path, format="parquet")
        if split_policy == "hitlist_native" and "split" in c_ds.schema.names:
            c_tbl = c_ds.to_table(filter=ds.field("split").isin(sorted(target_splits)))
        else:
            c_tbl = c_ds.to_table()
        contrasts_table = c_tbl

    proteomes_path = d / "proteomes.parquet"
    return HitlistUnifiedExport(
        export_dir=d,
        manifest=manifest,
        mhc_catalog=mhc_by_id,
        mhc_tuple=mhc_tuple,
        mhc_id_to_slot=id_to_slot,
        streams=pools,
        contrasts_table=contrasts_table,
        proteomes_path=proteomes_path if proteomes_path.is_file() else None,
        total_loaded_rows=n_kept_total,
        flank_hydrator=flank_hydrator,
        normalization_receipt=norm_receipt,
    )


__all__ = [
    "DEFAULT_IGNORED_SHARDS",
    "DEFAULT_V14_SHARD_ROLES",
    "HITLIST_MODALITY_TO_STREAM",
    "HitlistUnifiedExport",
    "assert_complete_partition",
    "assert_lossless_pool_load",
    "build_apc_contrast_pool_from_contrasts",
    "empty_arrow_pool",
    "extract_dia_vs_dda_pairs_from_contrasts",
    "is_hitlist_unified_export_dir",
    "load_hitlist_unified_export",
    "load_protected_embargo_sidecar",
    "save_protected_embargo_sidecar",
    "validate_corpus_directory_accounting",
    "write_corpus_manifest",
]
