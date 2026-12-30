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
    _is_canonical_aa_seq,
    canonicalize_hitlist_ms_assay_value,
    convert_measurement_to_canonical,
    normalize_hitlist_endpoint_name,
    normalize_qualifier_strict,
    resolve_hitlist_endpoint_strict,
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
    """Detect Hitlist's canonical 4-table unified export OR Hitlist v2 ``open_release`` layout.

    Supports:
      - Hitlist v2 ``open_release`` star-schema (``mhc.parquet`` + ``samples.parquet`` +
        ``mhc_ms_peptides.parquet``, ``pirl-unc/presto#242``),
      - Hitlist ``2.210.0+`` per-modality directory layout (``observations/<modality>.parquet``),
      - Single-file / hive ``observations.parquet`` layout.
    """
    d = Path(path)
    if not d.is_dir():
        return False
    # Hitlist v2 open_release star-schema (hitlist >= 2.214.0, #242)
    if (
        (d / "mhc.parquet").is_file()
        and (d / "samples.parquet").is_file()
        and (d / "mhc_ms_peptides.parquet").is_file()
    ):
        return True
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
    raw_unit: str = "",
    receptor_gene: str = "",
) -> str | None:
    """Resolve canonical Presto stream name; return ``None`` on unrecognized endpoints (#259)."""
    mod = str(modality or "").strip().lower()
    ep_raw = str(endpoint or "").strip().lower()
    cls = str(mhc_class or "").strip().upper()
    ep = resolve_hitlist_endpoint_strict(
        mod,
        ep_raw,
        raw_unit=raw_unit,
        receptor_gene=receptor_gene,
        has_mhc=has_mhc,
        has_tcr_aa=has_tcr_aa,
    )
    if ep is None:
        return None
    # Route strictly by canonical resolved endpoint (no modality shadowing, #259, #263).
    if ep == "untyped_mhc_ms_observation":
        return "untyped_elution_ms"
    if ep == "elution_observation":
        return "class2_elution_ms" if cls == "II" else "class1_elution_ms"
    if ep in ("half_life", "koff", "kon", "tm", "td50"):
        return "peptide_mhc_stability"
    if ep == "qualitative_binding":
        return "class2_qualitative_binding" if cls == "II" else "class1_qualitative_binding"
    if ep in ("ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50", "affinity_mixed"):
        return "class2_quantitative_affinity" if cls == "II" else "class1_quantitative_affinity"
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
    return HITLIST_MODALITY_TO_STREAM.get(mod)


def _load_mhc_catalog_table(
    catalog_path: Path,
    *,
    enrich_mhc_fn: Callable[[MHCInput], MHCInput] | None = None,
) -> tuple[dict[int, MHCInput], tuple[MHCInput, ...], dict[int, int]]:
    """Load deduplicated ``mhc_catalog.parquet`` into shared 4-domain ``MHCInput``s (#247)."""
    import pyarrow.parquet as pq

    tbl = pq.read_table(catalog_path)
    cols = set(tbl.schema.names)
    rows = tbl.to_pylist()
    by_id: dict[int, MHCInput] = {}
    ordered: list[MHCInput] = []
    id_to_slot: dict[int, int] = {}
    for row in rows:
        mid = int(row["mhc_id"])
        if mid in by_id:
            raise ValueError(
                f"Duplicate mhc_id={mid} detected in {catalog_path} "
                "(catalog IDs must be strictly unique, #247)."
            )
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


_VALID_SPLIT_ALIASES: dict[str, str] = {
    "train": "train",
    "val": "validation",
    "validation": "validation",
    "test": "test",
}
_PREVENT_VAL_LEAK_RT_VAL_STUDIES: tuple[str, ...] = ("sarkizova_2020_monoallelic_hla1",)
_PREVENT_VAL_LEAK_IM_VAL_STUDIES: tuple[str, ...] = ("hofer_2023_tofims_pasef",)
_CANONICAL_PANEL_SKIP_MODALITIES: frozenset[str] = frozenset(
    {
        "class1_elution_ms",
        "class2_elution_ms",
        "untyped_elution_ms",
        "binding_and_stability",
        "tcell_and_tcr",
        "bulk_proteomics",
    }
)
# Shared deterministic I/L-collapsed salt for quantitative MS observations AND derived
# DIA-vs-DDA comparisons so no linked observation can ever cross train/validation (#271).
_CANONICAL_MS_SPLIT_SALT: str = "hl_ms_canonical_split"
_IL_HASH_90_10_MODALITIES: frozenset[str] = frozenset(
    {
        "antigen_processing",
        "yeast_display_binding",
        "nk_receptor_binding",
        "quantitative_ms_abundance",
    }
)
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


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _parquet_row_count(path: Path) -> int:
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    if path.is_file():
        return int(pq.ParquetFile(path).metadata.num_rows)
    return int(ds.dataset(path, format="parquet", partitioning="hive").count_rows())


def _validate_declared_table_entry(
    root: Path,
    rel_path: str,
    meta: Mapping[str, Any] | None,
    *,
    verify_checksums: bool,
) -> tuple[Path, int, bool]:
    fp = root / rel_path
    if not fp.exists():
        raise FileNotFoundError(
            f"Hitlist manifest declares {rel_path!r}, but file is missing in {root} (#246)."
        )
    n_rows = _parquet_row_count(fp)
    verified_sha = False
    if isinstance(meta, Mapping):
        decl_rows = meta.get("n_rows")
        if decl_rows is not None and int(decl_rows) != n_rows:
            raise ValueError(
                f"Hitlist manifest row-count mismatch for {rel_path!r}: "
                f"manifest declares {int(decl_rows):,}, observed {n_rows:,} (#246)."
            )
        decl_sha = str(meta.get("sha256") or "").strip().lower()
        if decl_sha and verify_checksums and fp.is_file():
            actual_sha = _file_sha256(fp)
            if actual_sha != decl_sha:
                raise ValueError(
                    f"Hitlist manifest SHA-256 mismatch for {rel_path!r}: "
                    f"expected {decl_sha[:16]}..., got {actual_sha[:16]}... (#246)."
                )
            verified_sha = True
    return fp, n_rows, verified_sha


def _validate_unified_export_manifest(
    root: Path,
    manifest: Mapping[str, Any],
    *,
    verify_checksums: bool = True,
) -> tuple[list[Path], dict[str, Any]]:
    """Validate Hitlist 4-table manifest inventory, per-file counts, and SHA-256 digests (#246)."""
    if manifest.get("zero_export_caps") is False:
        raise ValueError(
            "Hitlist unified export manifest reports zero_export_caps=False; "
            "lossless export required."
        )

    obs_dir = root / "observations"
    obs_file = root / "observations.parquet"
    dir_parquets = sorted(obs_dir.glob("*.parquet")) if obs_dir.is_dir() else []
    has_single = obs_file.exists()
    if dir_parquets and has_single:
        raise ValueError(
            f"Ambiguous Hitlist unified export in {root}: both observations.parquet and "
            f"observations/*.parquet ({len(dir_parquets)} files) exist simultaneously (#246)."
        )
    disk_obs_sources: list[Path] = (
        list(dir_parquets) if dir_parquets else ([obs_file] if has_single else [])
    )
    if not disk_obs_sources:
        raise FileNotFoundError(
            f"Missing observations/<modality>.parquet or observations.parquet in {root}"
        )

    tables_meta = manifest.get("tables")
    verified_files: list[str] = []
    verified_sha_count = 0
    mode = "minimal"
    obs_sources = disk_obs_sources

    if isinstance(tables_meta, Mapping):
        obs_meta = tables_meta.get("observations")
        if isinstance(obs_meta, Mapping):
            decl_files_raw = obs_meta.get("files")
            decl_path_raw = obs_meta.get("path")
            decl_entries: list[tuple[str, Mapping[str, Any] | None]] = []
            if isinstance(decl_files_raw, Mapping):
                for rel_p, f_meta in decl_files_raw.items():
                    decl_entries.append(
                        (str(rel_p), f_meta if isinstance(f_meta, Mapping) else None)
                    )
            elif isinstance(decl_files_raw, list):
                for item in decl_files_raw:
                    if isinstance(item, str):
                        decl_entries.append((item, None))
                    elif isinstance(item, Mapping) and item.get("path"):
                        decl_entries.append((str(item["path"]), item))
            elif isinstance(decl_path_raw, str) and decl_path_raw.strip():
                decl_entries.append((decl_path_raw.strip(), obs_meta))

            if decl_entries:
                mode = "complete"
                decl_paths: list[Path] = []
                total_decl_obs_rows = 0
                for rel_p, f_meta in decl_entries:
                    fp, n_r, v_sha = _validate_declared_table_entry(
                        root, rel_p, f_meta, verify_checksums=verify_checksums
                    )
                    decl_paths.append(fp)
                    total_decl_obs_rows += n_r
                    verified_files.append(rel_p)
                    if v_sha:
                        verified_sha_count += 1
                decl_resolved = {p.resolve() for p in decl_paths}
                undeclared = sorted(
                    str(p.relative_to(root))
                    for p in disk_obs_sources
                    if p.resolve() not in decl_resolved
                )
                if undeclared:
                    raise ValueError(
                        "Hitlist manifest inventory mismatch — undeclared observation parquet "
                        f"file(s) present on disk: {undeclared} (#246)."
                    )
                expected_obs_total = obs_meta.get("n_rows")
                if (
                    expected_obs_total is not None
                    and int(expected_obs_total) != total_decl_obs_rows
                ):
                    raise ValueError(
                        f"Hitlist manifest observations total mismatch: declared "
                        f"{int(expected_obs_total):,}, observed {total_decl_obs_rows:,} (#246)."
                    )
                obs_sources = sorted(decl_paths)

        # Validate declared auxiliary tables (mhc_catalog, contrasts, proteomes)
        for tbl_key, default_rel in (
            ("mhc_catalog", "mhc_catalog.parquet"),
            ("contrasts", "contrasts.parquet"),
            ("proteomes", "proteomes.parquet"),
        ):
            t_meta = tables_meta.get(tbl_key)
            if not isinstance(t_meta, Mapping):
                continue
            t_files = t_meta.get("files")
            t_path = t_meta.get("path")
            t_n_rows = t_meta.get("n_rows")
            t_sha = str(t_meta.get("sha256") or "").strip()
            if isinstance(t_files, Mapping) and t_files:
                mode = "complete"
                for rel_p, f_meta in t_files.items():
                    _, _, v_sha = _validate_declared_table_entry(
                        root,
                        str(rel_p),
                        f_meta if isinstance(f_meta, Mapping) else None,
                        verify_checksums=verify_checksums,
                    )
                    verified_files.append(str(rel_p))
                    if v_sha:
                        verified_sha_count += 1
            elif (
                (isinstance(t_path, str) and t_path.strip())
                or t_sha
                or (t_n_rows is not None and int(t_n_rows) > 0)
            ):
                mode = "complete"
                rel_p = (
                    str(t_path).strip()
                    if (isinstance(t_path, str) and t_path.strip())
                    else default_rel
                )
                _, _, v_sha = _validate_declared_table_entry(
                    root, rel_p, t_meta, verify_checksums=verify_checksums
                )
                verified_files.append(rel_p)
                if v_sha:
                    verified_sha_count += 1

    # Always enforce total observation row conservation across observed files
    total_seen_rows = sum(_parquet_row_count(src_path) for src_path in obs_sources)
    expected_total = manifest.get("n_total_observations")
    if expected_total is None:
        expected_total = manifest.get("observations_total_rows")
    if expected_total is None and isinstance(tables_meta, Mapping):
        obs_meta = tables_meta.get("observations")
        if isinstance(obs_meta, Mapping):
            expected_total = obs_meta.get("n_rows")
    if expected_total is not None and int(expected_total) != total_seen_rows:
        raise ValueError(
            f"Hitlist unified export row-conservation mismatch: manifest reports "
            f"{int(expected_total):,} total rows, observed {total_seen_rows:,}."
        )

    return obs_sources, {
        "mode": mode,
        "total_observed_rows": total_seen_rows,
        "verified_files": sorted(set(verified_files)),
        "verified_sha256_count": verified_sha_count,
    }


def find_cross_partition_contrast_leaks(
    train_obs_ids: Iterable[str],
    contrasts_table: Any | None,
    *,
    contrast_split: str = "validation",
    contrast_types: Iterable[str] | None = ("dia_vs_dda",),
    split_policy: str = "hitlist_native",
    protected: Any | None = None,
    allow_test_split: bool = False,
) -> list[dict[str, str]]:
    """Detect any contrast in ``contrast_split`` referencing ``train_obs_ids`` (#271)."""
    if contrasts_table is None or int(contrasts_table.num_rows) == 0:
        return []
    train_id_set = {str(x) for x in train_obs_ids if str(x or "").strip()}
    if not train_id_set:
        return []
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    canonical_split = _normalize_split_request(contrast_split, allow_test_split=allow_test_split)
    names = set(contrasts_table.schema.names)
    if not ({"obs_id_a", "obs_id_b"} & names):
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

    leaks: list[dict[str, str]] = []
    oa_col = (
        sub["obs_id_a"].to_pylist()
        if "obs_id_a" in sub.schema.names
        else [None] * int(sub.num_rows)
    )
    ob_col = (
        sub["obs_id_b"].to_pylist()
        if "obs_id_b" in sub.schema.names
        else [None] * int(sub.num_rows)
    )
    pep_col = (
        sub["peptide"].to_pylist() if "peptide" in sub.schema.names else [""] * int(sub.num_rows)
    )
    for oa, ob, pep_s in zip(oa_col, ob_col, pep_col, strict=True):
        oa_s = str(oa or "").strip()
        ob_s = str(ob or "").strip()
        if (oa_s and oa_s in train_id_set) or (ob_s and ob_s in train_id_set):
            leaks.append({"peptide": str(pep_s or ""), "obs_id_a": oa_s, "obs_id_b": ob_s})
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
    allow_test_split: bool = False,
    forbidden_obs_ids: Iterable[str] | None = None,
) -> list[tuple[str, float]]:
    """Extract median-aggregated ``(peptide, delta_centered)`` DIA-vs-DDA pairs cleanly."""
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
        forbid = {str(x) for x in forbidden_obs_ids if str(x or "").strip()}
        if forbid:
            leaks = []
            oa_l = (
                sub["obs_id_a"].to_pylist()
                if "obs_id_a" in sub.schema.names
                else [None] * int(sub.num_rows)
            )
            ob_l = (
                sub["obs_id_b"].to_pylist()
                if "obs_id_b" in sub.schema.names
                else [None] * int(sub.num_rows)
            )
            for oa, ob in zip(oa_l, ob_l, strict=True):
                if (oa is not None and str(oa) in forbid) or (ob is not None and str(ob) in forbid):
                    leaks.append((str(oa or ""), str(ob or "")))
            if leaks:
                raise ValueError(
                    f"DIA-vs-DDA contrast split {canonical_split!r} references forbidden "
                    f"cross-partition observation IDs: {leaks[:5]} (#271)."
                )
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
    import pyarrow.compute as _pc_mod

    from .biological_context import map_perturbation_to_context as _map_perturbation_to_context
    from ..training.apc_contrasts import QUANT_CONTRAST_KEY

    pc: Any = _pc_mod
    policy = curation_policy if curation_policy is not None else ContrastCurationPolicy()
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

    # Materialize compact ZSTD-compressed Observation dicts for train_v8 apc_contrast_loss
    from .arrow_pool import _ZstdRowStore
    from .biology_sequences import offline_context_signature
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

    def _tok_upper_set(raw: Any) -> frozenset[str]:
        if raw is None:
            return frozenset()
        s = str(raw).strip()
        if not s:
            return frozenset()
        return frozenset(t.strip().upper() for t in s.split(";") if t.strip())

    def _opt_finite_float(raw: Any) -> float | None:
        if raw is None:
            return None
        try:
            v = float(raw)
        except (TypeError, ValueError):
            return None
        return v if math.isfinite(v) else None

    def _serialize_mhc_min(m_obj: MHCInput) -> dict[str, Any]:
        d_m: dict[str, Any] = {
            "groove1": m_obj.groove1,
            "groove2": m_obj.groove2,
            "mhc_class": m_obj.mhc_class,
        }
        if m_obj.stalk1:
            d_m["stalk1"] = m_obj.stalk1
        if m_obj.stalk2:
            d_m["stalk2"] = m_obj.stalk2
        if m_obj.species1:
            d_m["species1"] = m_obj.species1
        if m_obj.species2:
            d_m["species2"] = m_obj.species2
        return d_m

    def _apply_ctrl_state(
        pert_d: dict[str, Any], ctrl_spec: Mapping[str, Any] | None, *, is_interv: bool = False
    ) -> dict[str, Any]:
        if is_interv and isinstance(ctrl_spec, Mapping) and not ctrl_spec:
            return {}
        out_d = dict(pert_d)
        for k, st in (ctrl_spec or {}).items():
            if st in ("absent", "none", None):
                out_d.pop(str(k), None)
            elif isinstance(st, dict):
                out_d[str(k)] = dict(st)
            else:
                out_d[str(k)] = {"state": str(st)}
        return out_d

    # Cache per unique arm-pair metadata key -> ~200x faster across 4M rows!
    pair_ctx_cache: dict[tuple[Any, ...], tuple[dict[str, Any] | None, str]] = {}
    drop_counts: dict[str, int] = {}

    def _prep_units_for(prep: Mapping[str, float] | None) -> dict[str, str]:
        if not prep:
            return {}
        unit_map = {
            "temperature_c": "C",
            "ph": "pH",
            "incubation_time_min": "min",
        }
        return {k: unit_map[k] for k in prep if k in unit_map}

    def _resolve_pair_plan(
        ctype_s: str,
        cond_a: str,
        cond_b: str,
        pert_t: str,
        sa_mode: str,
        sa_act_s: str,
        sa_abs_s: str,
        sb_act_s: str,
        sb_abs_s: str,
        sa_cyto_s: str,
        sb_cyto_s: str,
        sa_inc: float | None,
        sb_inc: float | None,
        sa_temp: float | None,
        sb_temp: float | None,
        sa_ph: float | None,
        sb_ph: float | None,
        raw_mids_t: tuple[int, ...],
        arm_b_mids_t: tuple[int, ...],
    ) -> tuple[dict[str, Any] | None, str]:
        ckey = (
            ctype_s,
            cond_a,
            cond_b,
            pert_t,
            sa_mode,
            sa_act_s,
            sa_abs_s,
            sb_act_s,
            sb_abs_s,
            sa_cyto_s,
            sb_cyto_s,
            sa_inc,
            sb_inc,
            sa_temp,
            sb_temp,
            sa_ph,
            sb_ph,
            raw_mids_t,
            arm_b_mids_t,
        )
        hit = pair_ctx_cache.get(ckey)
        if hit is not None:
            return hit

        sa_act = _tok_upper_set(sa_act_s)
        sa_abs = _tok_upper_set(sa_abs_s)
        sb_act = _tok_upper_set(sb_act_s)
        sb_abs = _tok_upper_set(sb_abs_s)
        sa_cyto = _tok_upper_set(sa_cyto_s)
        sb_cyto = _tok_upper_set(sb_cyto_s)

        intervs_d: dict[str, dict[str, Any]] = {}
        cytos_d: dict[str, dict[str, Any]] = {}
        comps_d: dict[str, dict[str, Any]] = {}
        ctrl_i: dict[str, str] = {}
        ctrl_c: dict[str, str] = {}
        ctrl_comp: dict[str, Any] = {}
        enz_a: str | None = None
        enz_b: str | None = None
        has_ctrl_enz = False
        prep_a: dict[str, float] | None = None
        prep_b: dict[str, float] | None = None
        ctrl_mhc_dicts: list[dict[str, Any]] | None = None
        endpoint_override: str | None = None
        eff_pmode = sa_mode

        def _store(plan: dict[str, Any] | None, reason: str) -> tuple[dict[str, Any] | None, str]:
            res = (plan, reason)
            pair_ctx_cache[ckey] = res
            return res

        # 1. Cross-MHC allotype polymorphism contrast (e.g. HLA-B*44:02 vs B*44:05, SLA-1 R156A)
        if (
            sa_mode == "allotype_variant"
            and raw_mids_t
            and arm_b_mids_t
            and raw_mids_t != arm_b_mids_t
            and all(m in mhc_by_id for m in arm_b_mids_t)
        ):
            ctrl_mhc_dicts = [_serialize_mhc_min(mhc_by_id[m]) for m in arm_b_mids_t]
            return _store(
                {
                    "intervs": {},
                    "cytos": {},
                    "comps": {},
                    "ctrl_i": {},
                    "ctrl_c": {},
                    "ctrl_comp": {},
                    "enz_a": None,
                    "enz_b": None,
                    "has_ctrl_enz": False,
                    "prep_a": None,
                    "prep_b": None,
                    "ctrl_mhc": ctrl_mhc_dicts,
                    "eff_pmode": "allotype_variant",
                    "endpoint_override": None,
                },
                "ok_cross_mhc",
            )

        # 2. Pure physical condition contrasts (temperature ramp, pH shift, timecourse)
        #    when machinery/cytokines/MHC match across arms (or explicit thermal/pH mode).
        eff_ta = sa_temp if sa_temp is not None else (37.0 if sb_temp is not None else None)
        eff_tb = sb_temp if sb_temp is not None else (37.0 if sa_temp is not None else None)
        has_temp_delta = eff_ta is not None and eff_tb is not None and abs(eff_ta - eff_tb) > 1e-3
        eff_pha = sa_ph if sa_ph is not None else (7.4 if sb_ph is not None else None)
        eff_phb = sb_ph if sb_ph is not None else (7.4 if sa_ph is not None else None)
        has_ph_delta = eff_pha is not None and eff_phb is not None and abs(eff_pha - eff_phb) > 1e-3
        has_inc_delta = sa_inc is not None and sb_inc is not None and abs(sa_inc - sb_inc) > 1e-6

        if (
            sa_mode
            in (
                "none",
                "",
                "thermal",
                "thermal_ramp",
                "temperature",
                "thermostability",
                "heat",
                "cetsa",
                "ph",
                "ph_shift",
            )
            and sa_act == sb_act
            and sa_abs == sb_abs
            and sa_cyto == sb_cyto
            and (not arm_b_mids_t or raw_mids_t == arm_b_mids_t)
        ):
            if has_temp_delta or has_ph_delta:
                pa_phys: dict[str, float] = {}
                pb_phys: dict[str, float] = {}
                if eff_ta is not None and eff_tb is not None:
                    pa_phys["temperature_c"] = float(eff_ta)
                    pb_phys["temperature_c"] = float(eff_tb)
                if eff_pha is not None and eff_phb is not None:
                    pa_phys["ph"] = float(eff_pha)
                    pb_phys["ph"] = float(eff_phb)
                if sa_inc is not None:
                    pa_phys["incubation_time_min"] = float(sa_inc)
                if sb_inc is not None:
                    pb_phys["incubation_time_min"] = float(sb_inc)
                return _store(
                    {
                        "intervs": {},
                        "cytos": {},
                        "comps": {},
                        "ctrl_i": {},
                        "ctrl_c": {},
                        "ctrl_comp": {},
                        "enz_a": None,
                        "enz_b": None,
                        "has_ctrl_enz": False,
                        "prep_a": pa_phys,
                        "prep_b": pb_phys,
                        "ctrl_mhc": None,
                        "eff_pmode": "thermal_ramp" if has_temp_delta else "ph_shift",
                        "endpoint_override": None,
                    },
                    "ok_thermal_ramp" if has_temp_delta else "ok_ph_shift",
                )
            if has_inc_delta and sa_inc is not None and sb_inc is not None:
                if {"PSMB8", "PSMB9", "PSMB10", "I20S"} & sa_act:
                    enz_a = enz_b = "i20s"
                elif {"PSMB5", "PSMB6", "PSMB7", "C20S"} & sa_act:
                    enz_a = enz_b = "c20s"
                elif "ERAP1" in sa_act:
                    enz_a = enz_b = "erap1"
                elif "ERAP2" in sa_act:
                    enz_a = enz_b = "erap2"
                elif "LNPEP" in sa_act or "IRAP" in sa_act:
                    enz_a = enz_b = "irap"
                else:
                    enz_a = enz_b = "proteasome"
                has_ctrl_enz = True
                prep_a = {"incubation_time_min": sa_inc}
                prep_b = {"incubation_time_min": sb_inc}
                if sa_temp is not None:
                    prep_a["temperature_c"] = float(sa_temp)
                if sb_temp is not None:
                    prep_b["temperature_c"] = float(sb_temp)
                if sa_ph is not None:
                    prep_a["ph"] = float(sa_ph)
                if sb_ph is not None:
                    prep_b["ph"] = float(sb_ph)
                return _store(
                    {
                        "intervs": {},
                        "cytos": {},
                        "comps": {},
                        "ctrl_i": {},
                        "ctrl_c": {},
                        "ctrl_comp": {},
                        "enz_a": enz_a,
                        "enz_b": enz_b,
                        "has_ctrl_enz": has_ctrl_enz,
                        "prep_a": prep_a,
                        "prep_b": prep_b,
                        "ctrl_mhc": None,
                        "eff_pmode": "timecourse",
                        "endpoint_override": None,
                    },
                    "ok_timecourse",
                )
            if sa_mode == "none":
                return _store(None, "non_perturbation_none_mode")

        # 3. MHC-free proteasome isoform swap / i20S induction (winter_2017, invitrospi, goldberg)
        a_has_i20s = bool({"PSMB8", "PSMB9", "PSMB10", "I20S"} & sa_act)
        b_has_i20s = bool({"PSMB8", "PSMB9", "PSMB10", "I20S"} & sb_act)
        a_has_c20s = bool({"PSMB5", "PSMB6", "PSMB7", "C20S"} & sa_act)
        b_has_c20s = bool({"PSMB5", "PSMB6", "PSMB7", "C20S"} & sb_act)
        if not raw_mids_t and ctype_s == "proteasome_isoform" and a_has_i20s and not b_has_i20s:
            enz_a = "i20s"
            enz_b = "c20s"
            has_ctrl_enz = True
            if not a_has_c20s and b_has_c20s:
                # Pure i20S vs c20S swap (winter_2017, invitrospi_2023)
                for g in ("PSMB8", "PSMB9", "PSMB10"):
                    comps_d[g] = {"state": "intact"}
                    ctrl_comp[g] = "lost"
                for g in ("PSMB5", "PSMB6", "PSMB7"):
                    comps_d[g] = {"state": "lost"}
                    ctrl_comp[g] = "intact"
            else:
                # Immunoproteasome induction on top of c20S (goldberg_2025_mapp)
                for g in ("PSMB8", "PSMB9", "PSMB10"):
                    k_int = f"transfection:{g}"
                    intervs_d[k_int] = {"state": "present"}
                    ctrl_i[k_int] = "absent"
                    comps_d[g] = {"state": "intact"}
                    ctrl_comp[g] = "lost"
            return _store(
                {
                    "intervs": intervs_d,
                    "cytos": {},
                    "comps": comps_d,
                    "ctrl_i": ctrl_i,
                    "ctrl_c": {},
                    "ctrl_comp": ctrl_comp,
                    "enz_a": enz_a,
                    "enz_b": enz_b,
                    "has_ctrl_enz": has_ctrl_enz,
                    "prep_a": None,
                    "prep_b": None,
                    "ctrl_mhc": None,
                    "eff_pmode": "overexpression",
                    "endpoint_override": "proteasome_observation",
                },
                "ok_proteasome_isoform_diff",
            )

        # 4. MHC-free ERAP/IRAP enzyme addition or allotype comparison (stamatakis_2020/2021)
        from .biology_sequences import (
            extract_enzyme_concentration_uM,
            extract_erap1_haplotype_token,
        )

        hap_a = extract_erap1_haplotype_token(cond_a)
        hap_b = extract_erap1_haplotype_token(cond_b)
        conc_a = extract_enzyme_concentration_uM(cond_a)
        conc_b = extract_enzyme_concentration_uM(cond_b)
        gained_trim = [g for g in ("ERAP1", "ERAP2", "LNPEP") if g in sa_act and g not in sb_act]
        if (
            not raw_mids_t
            and ctype_s == "erap_allotype"
            and (gained_trim or (hap_a and hap_a != hap_b))
        ):
            if gained_trim:
                for g in gained_trim:
                    k_int = f"transfection:{g}"
                    intervs_d[k_int] = {"state": "present"}
                    ctrl_i[k_int] = "absent"
                    comps_d[g] = {"state": "intact"}
                    ctrl_comp[g] = "lost"
                if len(gained_trim) == 1:
                    enz_map = {"ERAP1": hap_a or "erap1", "ERAP2": "erap2", "LNPEP": "irap"}
                    enz_a = enz_map[gained_trim[0]]
                    enz_b = hap_b
                    has_ctrl_enz = True
                elif set(gained_trim) == {"ERAP1", "ERAP2"}:
                    enz_a = "erap1_erap2"
                    enz_b = None
                    has_ctrl_enz = True
            else:
                enz_a = hap_a
                enz_b = hap_b or "erap1"
                has_ctrl_enz = True
            prep_a_e = {"concentration_uM": conc_a} if conc_a is not None else None
            prep_b_e = (
                {"concentration_uM": conc_b} if (conc_b is not None and not gained_trim) else None
            )
            return _store(
                {
                    "intervs": intervs_d,
                    "cytos": {},
                    "comps": comps_d,
                    "ctrl_i": ctrl_i,
                    "ctrl_c": {},
                    "ctrl_comp": ctrl_comp,
                    "enz_a": enz_a,
                    "enz_b": enz_b,
                    "has_ctrl_enz": has_ctrl_enz,
                    "prep_a": prep_a_e,
                    "prep_b": prep_b_e,
                    "ctrl_mhc": None,
                    "eff_pmode": "absent_vs_present" if gained_trim else "allotype_variant",
                    "endpoint_override": "digest_observation",
                },
                "ok_erap_enzyme_addition",
            )

        # 5. Structured perturbation_mode (prefer samples.parquet; fallback to heuristic if empty)
        eff_pmode = sa_mode if sa_mode else _infer_pert_mode(ctype_s, cond_a, pert_t)
        eff_target = pert_t
        cond_a_low = cond_a.lower()
        if eff_pmode == "inhibitor" and "torin" in f"{cond_a_low} {pert_t.lower()}":
            eff_target = "MTOR"
        mapped = _map_perturbation_to_context(eff_target, eff_pmode, cond_a)
        if mapped is None:
            return _store(None, "unmapped_perturbation")
        intervs_o, cytos_o, comps_o, ctrl_i_m, ctrl_c_m, ctrl_comp_m = mapped
        intervs_d = {k: {"state": v.state} for k, v in intervs_o.items()}
        cytos_d = {k: {"state": v.state} for k, v in cytos_o.items()}
        comps_d = {
            k: (
                {"state": v.state, "activity": v.activity}
                if v.activity is not None
                else {"state": v.state}
            )
            for k, v in comps_o.items()
        }
        ctrl_i = dict(ctrl_i_m)
        ctrl_c = dict(ctrl_c_m)
        ctrl_comp = dict(ctrl_comp_m or {})

        # Preserve HLA-DO dose tiers on overexpression ratio contrasts (olsson_2022_dodm_ratio);
        # use valid Component state "unknown" + continuous activity (0.5/1.0/2.0) alongside
        # positive transfection:HLA-DO so PhysiologicalContextEncoder encodes exact dose ordering!
        if eff_pmode == "overexpression" and "HLA-DO" in comps_d:
            if "_do_low" in cond_a_low:
                comps_d["HLA-DO"] = {
                    "state": "unknown",
                    "activity": 0.5,
                    "unit": "relative_expression",
                }
            elif "_do_med" in cond_a_low:
                comps_d["HLA-DO"] = {
                    "state": "unknown",
                    "activity": 1.0,
                    "unit": "relative_expression",
                }
            elif "_do_high" in cond_a_low:
                comps_d["HLA-DO"] = {
                    "state": "unknown",
                    "activity": 2.0,
                    "unit": "relative_expression",
                }

        # Keep MHC-free arms on the same processing_cleavage head (avoid is_tap_bin mismatch!)
        if not raw_mids_t:
            if ctype_s == "erap_allotype":
                enz_a = enz_b = "erap1"
                has_ctrl_enz = True
                endpoint_override = "digest_observation"
            elif ctype_s == "proteasome_isoform":
                enz_a = enz_b = "i20s" if a_has_i20s else "c20s"
                has_ctrl_enz = True
            elif ctype_s == "cytokine_stimulation":
                enz_a = "i20s" if a_has_i20s else "c20s"
                enz_b = "c20s"
                has_ctrl_enz = True

        # Preserve explicit physical conditions (temperature_c, pH, incubation_time_min) on
        # structured biological contrasts too (e.g. perturbation assayed at non-37 C or acidic pH)
        if has_temp_delta or has_ph_delta or has_inc_delta:
            pa_m = dict(prep_a or {})
            pb_m = dict(prep_b or {})
            if eff_ta is not None and eff_tb is not None and has_temp_delta:
                pa_m["temperature_c"] = float(eff_ta)
                pb_m["temperature_c"] = float(eff_tb)
            if eff_pha is not None and eff_phb is not None and has_ph_delta:
                pa_m["ph"] = float(eff_pha)
                pb_m["ph"] = float(eff_phb)
            if has_inc_delta and sa_inc is not None and sb_inc is not None:
                pa_m["incubation_time_min"] = float(sa_inc)
                pb_m["incubation_time_min"] = float(sb_inc)
            if pa_m:
                prep_a = pa_m
            if pb_m:
                prep_b = pb_m

        # 6. Offline non-zero-delta invariant gate (guarantees non-zero PrestoV8 input diff!)
        eff_ctrl_i = _apply_ctrl_state(intervs_d, ctrl_i, is_interv=True)
        eff_ctrl_c = _apply_ctrl_state(cytos_d, ctrl_c)
        eff_ctrl_comp = _apply_ctrl_state(comps_d, ctrl_comp)
        sig_a = offline_context_signature(
            interventions=intervs_d,
            cytokines=cytos_d,
            components=comps_d,
            enzyme=enz_a,
            preparation=prep_a,
        )
        sig_b = offline_context_signature(
            interventions=eff_ctrl_i,
            cytokines=eff_ctrl_c,
            components=eff_ctrl_comp,
            enzyme=(enz_b if has_ctrl_enz else enz_a),
            preparation=prep_b,
        )
        if sig_a == sig_b:
            return _store(None, "zero_resolvable_delta")

        return _store(
            {
                "intervs": intervs_d,
                "cytos": cytos_d,
                "comps": comps_d,
                "ctrl_i": ctrl_i,
                "ctrl_c": ctrl_c,
                "ctrl_comp": ctrl_comp,
                "enz_a": enz_a,
                "enz_b": enz_b,
                "has_ctrl_enz": has_ctrl_enz,
                "prep_a": prep_a,
                "prep_b": prep_b,
                "ctrl_mhc": None,
                "eff_pmode": eff_pmode,
                "endpoint_override": endpoint_override,
            },
            "ok_structured",
        )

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
            ctype_s = str(row.get(ct_col) or "").strip().lower()
            cond_a = str(row.get("condition_a") or "").strip()
            cond_b = str(row.get("condition_b") or "").strip()
            pert_t = str(row.get("perturbation_target") or "").strip()

            # Validate ALL mhc_ids references BEFORE mapping/curating (#258)!
            raw_mids = list(row.get("mhc_ids") or ())
            missing_mids = [
                m
                for m in raw_mids
                if (m is None or int(m) not in id_to_slot or int(m) not in mhc_by_id)
            ]
            if missing_mids:
                raise KeyError(
                    "Contrast references missing mhc_id(s) not in catalog: "
                    f"{missing_mids[:5]} (#258)."
                )
            raw_mids_t = tuple(int(m) for m in raw_mids)
            arm_b_mids_raw = list(row.get("arm_b_mhc_ids") or ())
            arm_b_mids_t = tuple(int(m) for m in arm_b_mids_raw if m is not None)

            sa_mode = str(row.get("perturbation_mode") or "").strip().lower()
            plan, plan_reason = _resolve_pair_plan(
                ctype_s,
                cond_a,
                cond_b,
                pert_t,
                sa_mode,
                str(row.get("active_machinery") or ""),
                str(row.get("absent_machinery") or ""),
                str(row.get("arm_b_active_machinery") or ""),
                str(row.get("arm_b_absent_machinery") or ""),
                str(row.get("cytokines") or ""),
                str(row.get("arm_b_cytokines") or ""),
                _opt_finite_float(row.get("incubation_time_min")),
                _opt_finite_float(row.get("arm_b_incubation_time_min")),
                _opt_finite_float(row.get("temperature_c")),
                _opt_finite_float(row.get("arm_b_temperature_c")),
                _opt_finite_float(row.get("ph")),
                _opt_finite_float(row.get("arm_b_ph")),
                raw_mids_t,
                arm_b_mids_t,
            )
            if plan is None:
                drop_counts[plan_reason] = drop_counts.get(plan_reason, 0) + 1
                continue

            pmode = str(plan["eff_pmode"])
            slot_ids = [int(id_to_slot[m]) for m in raw_mids_t]
            ds_id = str(row.get("dataset_id") or row.get("study_id") or "hitlist_contrasts").strip()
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
                drop_counts["policy_curate"] = drop_counts.get("policy_curate", 0) + 1
                continue
            if curated.fc_censor_status != "exact":
                n_censored += 1
            m_cls = str(mhc_by_id[raw_mids_t[0]].mhc_class) if raw_mids_t else "I"
            # Scope plex_id by dataset_id so local sample_group_ids never collide (#268)
            raw_sg_id = str(row.get("sample_group_id") or "").strip()
            scoped_plex_id = f"{ds_id}::{raw_sg_id}" if raw_sg_id else ds_id

            ms_map: dict[str, str] = {}
            for col_k, axis_k in _HITLIST_MS_AXIS_COLUMNS:
                if col_k in sub_names:
                    mv_c = canonicalize_hitlist_ms_assay_value(axis_k, row.get(col_k))
                    if mv_c:
                        ms_map[axis_k] = mv_c

            ctx_d: dict[str, Any] = {}
            if plan["intervs"]:
                ctx_d["interventions"] = plan["intervs"]
            if plan["cytos"]:
                ctx_d["cytokines"] = plan["cytos"]
            if plan["comps"]:
                ctx_d["components"] = plan["comps"]
            if plan["enz_a"]:
                ctx_d["enzyme"] = plan["enz_a"]
            if plan["prep_a"]:
                ctx_d["preparation"] = plan["prep_a"]
                ctx_d["preparation_units"] = _prep_units_for(plan["prep_a"])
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
                    pep_s, source_protein=str(row.get("source_protein") or "").strip() or None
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
                        n_flank_hydrated += 1

            ep_out = (
                str(plan["endpoint_override"])
                if plan["endpoint_override"]
                else ("elution_observation" if slot_ids else "proteasome_observation")
            )
            qmeta: dict[str, Any] = {
                "dataset_id": ds_id,
                "plex_id": scoped_plex_id,
                "raw_sample_group_id": raw_sg_id,
                "condition_id": cond_a,
                "control_condition_id": cond_b,
                "perturbation_target": pert_t,
                "perturbation_mode": pmode,
                "contrast_type": ctype_s,
                "target_log2_fc": curated.target_log2_fc,
                "fc_censor_status": curated.fc_censor_status,
                "calibration_mode": curated.calibration_mode,
                "weight": curated.weight,
                "control_interventions": plan["ctrl_i"],
                "control_cytokines": plan["ctrl_c"],
                "control_components": plan["ctrl_comp"],
            }
            if plan["has_ctrl_enz"]:
                qmeta["control_enzyme"] = plan["enz_b"]
            if plan["prep_b"]:
                qmeta["control_preparation"] = plan["prep_b"]
                qmeta["control_preparation_units"] = _prep_units_for(plan["prep_b"])
            if plan["ctrl_mhc"]:
                qmeta["control_mhc"] = plan["ctrl_mhc"]

            obs_d: dict[str, Any] = {
                "schema": SCHEMA,
                "observation_id": str(
                    row.get("contrast_id") or row.get("comparison_id") or f"hl4_ctr:{idx_r}"
                ),
                "endpoint": ep_out,
                "source": ds_id,
                "peptide": pep_s,
                "mhc_ids": slot_ids,
                "context": ctx_d,
                "split": canonical_split,
                "value": 1.0,
                "unit": "binary",
                "qualifier": "=",
                "provenance": {
                    "study_id": str(row.get("study_id") or ds_id),
                    "dataset_id": ds_id,
                    QUANT_CONTRAST_KEY: qmeta,
                },
            }
            rows_json.append(json.dumps(obs_d, separators=(",", ":")).encode("utf-8"))
            out_splits.append(canonical_split)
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
    apply_curated_band_intervals: bool = False,
    shared_ctx: Any | None = None,
    cache_dir: str | Path | None = None,
) -> HitlistUnifiedExport:
    """Read Hitlist's canonical 4-table lossless export OR Hitlist v2 ``open_release`` (#242).

    Auto-delegates to ``load_hitlist_v2_release`` when ``export_dir`` is a Hitlist v2
    star-schema release directory (``mhc.parquet`` + ``samples.parquet`` +
    ``mhc_ms_peptides.parquet``), preserving a single unified contract for all callers.

    Vectorized C++ PyArrow path (ZERO ``row_json``, ZERO ``json.dumps``/``json.loads``):
      - Validates split labels & enforces ``test_accessed=False`` across BOTH observations
        and contrasts under BOTH split policies (#244).
      - Validates declared manifest file inventory, per-file counts, and SHA-256 checksums
        (#246) and strictly unique ``mhc_id`` catalog keys (#247).
      - Dispatches every file (single-file ``observations.parquet``, mixed shards, or
        per-modality shards) by actual ``modality`` column before applying skips, QC,
        split hashing, and typed-vs-untyped elution routing (#245, #263).
      - Quarantines unrecognized endpoints (#259), unsupported physical units (#260),
        unsupported qualifiers (#262), and quantitative rows lacking both ``dataset_id``
        and ``study_id`` (#274) with explicit counts in ``normalization_receipt``.
    """
    import pyarrow as pa
    import pyarrow.compute as _pc_mod
    import pyarrow.dataset as ds

    pc: Any = _pc_mod
    d = Path(export_dir)
    canonical_split = _normalize_split_request(split, allow_test_split=allow_test_split)

    from .hitlist_v2_loader import (
        HitlistV2LoadPolicy,
        is_hitlist_v2_release_dir,
        load_hitlist_v2_release,
    )

    if is_hitlist_v2_release_dir(d):
        raw_excl = tuple(str(s).strip().lower() for s in exclude_mhc_species if str(s).strip())
        eff_excl = (
            raw_excl if raw_excl else (("gallus", "canis") if canonical_split == "train" else ())
        )
        v2_pol = HitlistV2LoadPolicy(
            splits=(canonical_split,),
            allow_test_split=bool(allow_test_split),
            max_reference_year=max_reference_year,
            include_unknown_reference_year=bool(include_unknown_reference_year),
            exclude_mhc_species=eff_excl,
            exclude_predicted_restriction=bool(exclude_predicted_restriction),
            min_peptide_len=int(min_peptide_len),
            load_contrasts=bool(load_contrasts),
            load_bulk_ms=(
                "bulk_proteomics" not in {str(m).strip().lower() for m in skip_modalities}
            ),
            compute_rank_gauss_scores=bool(compute_rank_gauss_scores),
            il_holdout_modalities=tuple(str(m) for m in il_holdout_modalities),
            il_holdout_val_mod=int(il_holdout_val_mod),
            apply_curated_band_intervals=bool(apply_curated_band_intervals),
        )
        return load_hitlist_v2_release(
            d,
            policy=v2_pol,
            protected=protected,
            stream_postprocess=stream_postprocess,
            shared_ctx=shared_ctx,
            cache_dir=cache_dir,
        )
    if split_policy not in ("hitlist_native", "presto_canonical_embargo"):
        raise ValueError(
            f"Unsupported split_policy={split_policy!r}; expected 'hitlist_native' or "
            "'presto_canonical_embargo'"
        )
    if (
        split_policy == "presto_canonical_embargo"
        and canonical_split == "train"
        and protected is None
    ):
        raise ValueError(
            "split_policy='presto_canonical_embargo' requires a ClassSeparatedProtectedIndex"
        )
    manifest_path = d / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in Hitlist unified export: {d}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    obs_sources, manifest_verification = _validate_unified_export_manifest(
        d, manifest, verify_checksums=verify_manifest_checksums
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
            if (split_policy == "presto_canonical_embargo" and canonical_split == "train")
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
    is_val_req = canonical_split == "validation"
    target_splits = {"val", "validation"} if is_val_req else {canonical_split}

    stream_tables: dict[str, list[Any]] = {}
    quarantine_counts: dict[str, int] = {
        "unsupported_endpoint": 0,
        "unsupported_unit": 0,
        "unsupported_qualifier": 0,
        "missing_quantity_reference": 0,
    }
    quarantine_examples: dict[str, list[str]] = {
        "unsupported_endpoint": [],
        "unsupported_unit": [],
        "unsupported_qualifier": [],
    }
    unit_ok_cache: dict[tuple[str, str], bool] = {}

    def _unit_supported(ep_canon: str, raw_u: str) -> bool:
        if ep_canon not in _PHYSICAL_MEASUREMENT_ENDPOINTS:
            return True
        key = (ep_canon, raw_u)
        cached = unit_ok_cache.get(key)
        if cached is not None:
            return cached
        try:
            convert_measurement_to_canonical(ep_canon, 1.0, raw_u)
            unit_ok_cache[key] = True
            return True
        except ValueError:
            unit_ok_cache[key] = False
            return False

    def _process_modality_table(eff_mod: str, tbl: Any) -> None:
        if int(tbl.num_rows) == 0:
            return
        if eff_mod and eff_mod in skip_mod_set:
            return
        if (
            split_policy == "presto_canonical_embargo"
            and is_val_req
            and eff_mod in _CANONICAL_PANEL_SKIP_MODALITIES
        ):
            return

        schema_names = set(tbl.schema.names)
        # Apply split & sealed-test hygiene identically for single-file & sharded (#244, #245)
        if "split" in schema_names:
            sp_norm = pc.utf8_lower(
                pc.utf8_trim_whitespace(pc.fill_null(tbl["split"].cast(pa.string()), ""))
            )
            if canonical_split == "test":
                tbl = tbl.filter(pc.fill_null(pc.equal(sp_norm, "test"), False))
            else:
                split_keep = pc.not_equal(sp_norm, "test")
                if split_policy == "hitlist_native":
                    split_keep = pc.and_(
                        split_keep,
                        pc.is_in(sp_norm, value_set=pa.array(sorted(target_splits))),
                    )
                tbl = tbl.filter(pc.fill_null(split_keep, False))
        elif canonical_split != "train" and split_policy == "hitlist_native":
            return
        if int(tbl.num_rows) == 0:
            return

        if split_policy == "presto_canonical_embargo" and canonical_split != "test":
            if eff_mod == "ms_retention_time" and "dataset_id" in schema_names:
                ds_col = pc.utf8_trim_whitespace(
                    pc.fill_null(tbl["dataset_id"].cast(pa.string()), "")
                )
                val_ds_m = pc.is_in(
                    ds_col, value_set=pa.array(list(_PREVENT_VAL_LEAK_RT_VAL_STUDIES))
                )
                tbl = tbl.filter(
                    pc.fill_null(val_ds_m if is_val_req else pc.invert(val_ds_m), False)
                )
            elif eff_mod == "ms_ion_mobility" and "dataset_id" in schema_names:
                ds_col = pc.utf8_trim_whitespace(
                    pc.fill_null(tbl["dataset_id"].cast(pa.string()), "")
                )
                val_ds_m = pc.is_in(
                    ds_col, value_set=pa.array(list(_PREVENT_VAL_LEAK_IM_VAL_STUDIES))
                )
                tbl = tbl.filter(
                    pc.fill_null(val_ds_m if is_val_req else pc.invert(val_ds_m), False)
                )
        if int(tbl.num_rows) == 0:
            return

        default_cls = (
            "I"
            if eff_mod == "class1_elution_ms"
            else ("II" if eff_mod == "class2_elution_ms" else None)
        )
        if "peptide" in schema_names:
            pep_norm = pc.utf8_upper(
                pc.utf8_trim_whitespace(pc.fill_null(tbl["peptide"].cast(pa.string()), ""))
            )
            keep_mask = pc.and_(
                pc.greater_equal(pc.utf8_length(pep_norm), int(min_peptide_len)),
                pc.match_substring_regex(pep_norm, "^[ACDEFGHIKLMNPQRSTVWY]+$"),
            )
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
            if eff_mod == "binding_and_stability" and "pmid" in schema_names:
                pm_s = pc.fill_null(tbl["pmid"].cast(pa.string()), "")
                keep_mask = pc.and_(keep_mask, pc.not_equal(pm_s, "22394599"))
            if eff_mod == "quantitative_ms_abundance" and "endpoint" in schema_names:
                ep_l = pc.utf8_lower(
                    pc.utf8_trim_whitespace(pc.fill_null(tbl["endpoint"].cast(pa.string()), ""))
                )
                keep_mask = pc.and_(keep_mask, pc.not_equal(ep_l, "ratio_or_fold_change"))
            if eff_mod == "yeast_display_binding":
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
            if eff_mod == "antigen_processing" and "endpoint" in schema_names:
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
            if "mhc_ids" in schema_names and eff_mod in (
                "binding_and_stability",
                "tcell_and_tcr",
                "quantitative_ms_abundance",
                "yeast_display_binding",
                "nk_receptor_binding",
            ):
                keep_mask = pc.and_(keep_mask, pc.greater(pc.list_value_length(tbl["mhc_ids"]), 0))
            if "value" in schema_names and eff_mod in (
                "binding_and_stability",
                "tcell_and_tcr",
                "yeast_display_binding",
                "nk_receptor_binding",
                "ms_retention_time",
                "ms_ion_mobility",
            ):
                keep_mask = pc.and_(keep_mask, pc.is_finite(tbl["value"].cast(pa.float64())))
            if (
                split_policy == "presto_canonical_embargo"
                and canonical_split != "test"
                and eff_mod in _IL_HASH_90_10_MODALITIES
            ):
                is_val_m = _il_peptide_is_val_mask(
                    pep_norm, salt=_canonical_split_salt_for_modality(eff_mod)
                )
                keep_mask = pc.and_(keep_mask, is_val_m if is_val_req else pc.invert(is_val_m))
            if eff_excl_species and canonical_split == "train":
                keep_mask = pc.and_(
                    keep_mask,
                    _holdout_species_keep_mask(
                        tbl,
                        excluded_mhc_ids=excluded_mhc_ids,
                        exclude_prefixes=eff_excl_species,
                    ),
                )
            if protected is not None and canonical_split == "train":
                keep_mask = pc.and_(
                    keep_mask,
                    _filter_table_by_protected(
                        tbl, pep_norm, protected, default_mhc_class=default_cls
                    ),
                )
            tbl = _prune_all_empty_columns(tbl)
            schema_names = set(tbl.schema.names)
            tbl = tbl.filter(pc.fill_null(keep_mask, False))

        if int(tbl.num_rows) == 0:
            return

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

        # Quarantine unsupported inequality qualifiers instead of coercing to '=' (#262)
        if "qualifier" in schema_names:
            q_raw = pc.fill_null(tbl["qualifier"].cast(pa.string()), "")
            q_dict = pc.dictionary_encode(q_raw)
            if hasattr(q_dict, "combine_chunks"):
                q_dict = q_dict.combine_chunks()
            q_uniq = q_dict.dictionary.to_pylist()
            q_valid_flags = [normalize_qualifier_strict(u) is not None for u in q_uniq]
            if not all(q_valid_flags):
                bad_q = [str(u) for u, ok in zip(q_uniq, q_valid_flags, strict=True) if not ok]
                q_row_ok = pc.take(pa.array(q_valid_flags, type=pa.bool_()), q_dict.indices)
                n_bad_q = int(tbl.num_rows) - int(
                    pc.sum(pc.fill_null(q_row_ok, False)).as_py() or 0
                )
                quarantine_counts["unsupported_qualifier"] += n_bad_q
                for bq in bad_q:
                    if (
                        bq not in quarantine_examples["unsupported_qualifier"]
                        and len(quarantine_examples["unsupported_qualifier"]) < 10
                    ):
                        quarantine_examples["unsupported_qualifier"].append(bq)
                tbl = tbl.filter(pc.fill_null(q_row_ok, False))
                if int(tbl.num_rows) == 0:
                    return

        # Quarantine quantitative rows missing BOTH dataset_id and study_id (#274)
        def _filter_quantity_reference(sub_t: Any, sname: str) -> Any:
            if sname not in _QUANTITY_CONTRACT_STREAMS or int(sub_t.num_rows) == 0:
                return sub_t
            s_names = set(sub_t.schema.names)
            n_t = int(sub_t.num_rows)
            ds_ok = (
                pc.greater(
                    pc.utf8_length(
                        pc.utf8_trim_whitespace(
                            pc.fill_null(sub_t["dataset_id"].cast(pa.string()), "")
                        )
                    ),
                    0,
                )
                if "dataset_id" in s_names
                else pa.array([False] * n_t, type=pa.bool_())
            )
            st_ok = (
                pc.greater(
                    pc.utf8_length(
                        pc.utf8_trim_whitespace(
                            pc.fill_null(sub_t["study_id"].cast(pa.string()), "")
                        )
                    ),
                    0,
                )
                if "study_id" in s_names
                else pa.array([False] * n_t, type=pa.bool_())
            )
            has_ref = pc.or_(ds_ok, st_ok)
            n_ok = int(pc.sum(pc.fill_null(has_ref, False)).as_py() or 0)
            if n_ok < n_t:
                quarantine_counts["missing_quantity_reference"] += n_t - n_ok
                return sub_t.filter(pc.fill_null(has_ref, False))
            return sub_t

        # Always route typed vs untyped elution MS by actual row mhc_ids on EVERY path (#263)!
        if eff_mod in ("class1_elution_ms", "class2_elution_ms"):
            if "mhc_ids" in schema_names:
                has_m = pc.greater(pc.list_value_length(tbl["mhc_ids"]), 0)
                if bool(pc.all(has_m).as_py()):
                    stream_tables.setdefault(HITLIST_MODALITY_TO_STREAM[eff_mod], []).append(
                        _compact_arrow_table_lossless(tbl)
                    )
                else:
                    typed_tbl = tbl.filter(pc.fill_null(has_m, False))
                    untyped_tbl = tbl.filter(pc.invert(pc.fill_null(has_m, False)))
                    if int(typed_tbl.num_rows) > 0:
                        stream_tables.setdefault(HITLIST_MODALITY_TO_STREAM[eff_mod], []).append(
                            _compact_arrow_table_lossless(typed_tbl)
                        )
                    if int(untyped_tbl.num_rows) > 0:
                        stream_tables.setdefault("untyped_elution_ms", []).append(
                            _compact_arrow_table_lossless(untyped_tbl)
                        )
            else:
                stream_tables.setdefault("untyped_elution_ms", []).append(
                    _compact_arrow_table_lossless(tbl)
                )
            return

        # Fast path for pure single-stream modalities (ZERO Python row loop at multi-M scale!)
        if eff_mod in (
            "untyped_elution_ms",
            "ms_retention_time",
            "ms_ion_mobility",
            "quantitative_ms_abundance",
            "yeast_display_binding",
            "bulk_proteomics",
            "bulk_proteomics_digests",
        ):
            target_sname = HITLIST_MODALITY_TO_STREAM[eff_mod]
            if (
                eff_mod in ("bulk_proteomics", "bulk_proteomics_digests")
                and "endpoint" in schema_names
            ):
                uniq_beps = {
                    str(x or "").strip().lower()
                    for x in pc.unique(
                        pc.fill_null(tbl["endpoint"].cast(pa.string()), "")
                    ).to_pylist()
                }
                if not uniq_beps <= {"", "bulk_peptide_detection", "bulk_observation"}:
                    target_sname = ""
            if target_sname:
                tbl = _filter_quantity_reference(tbl, target_sname)
                if int(tbl.num_rows) > 0:
                    stream_tables.setdefault(target_sname, []).append(
                        _compact_arrow_table_lossless(tbl)
                    )
                return

        # Strict per-row endpoint + unit + reference dispatch for mixed/physical (#259, #260)
        n_kept = int(tbl.num_rows)
        eps = tbl["endpoint"].to_pylist() if "endpoint" in schema_names else [""] * n_kept
        units_col = tbl["unit"].to_pylist() if "unit" in schema_names else [""] * n_kept
        rec_col = (
            tbl["receptor_gene"].to_pylist() if "receptor_gene" in schema_names else [""] * n_kept
        )
        raw_cls = tbl["mhc_class"].to_pylist() if "mhc_class" in schema_names else [None] * n_kept
        mids_col = tbl["mhc_ids"].to_pylist() if "mhc_ids" in schema_names else [None] * n_kept
        tcr_a_col = tbl["tcr_alpha"].to_pylist() if "tcr_alpha" in schema_names else [""] * n_kept
        tcr_b_col = tbl["tcr_beta"].to_pylist() if "tcr_beta" in schema_names else [""] * n_kept

        by_stream: dict[str, list[int]] = {}
        for i in range(n_kept):
            mids_i = mids_col[i] or ()
            cls_i = (
                str(mhc_by_id[int(mids_i[0])].mhc_class)
                if mids_i
                else (str(raw_cls[i] or "U").upper())
            )
            has_tcr = _is_canonical_aa_seq(tcr_a_col[i], min_len=6) or _is_canonical_aa_seq(
                tcr_b_col[i], min_len=6
            )
            ep_raw_i = str(eps[i] or "")
            u_raw_i = str(units_col[i] or "")
            rg_i = str(rec_col[i] or "")
            ep_canon = resolve_hitlist_endpoint_strict(
                eff_mod,
                ep_raw_i,
                raw_unit=u_raw_i,
                receptor_gene=rg_i,
                has_mhc=bool(mids_i),
                has_tcr_aa=has_tcr,
            )
            if ep_canon is None:
                quarantine_counts["unsupported_endpoint"] += 1
                ex = f"{eff_mod}:{ep_raw_i}"
                if (
                    ex not in quarantine_examples["unsupported_endpoint"]
                    and len(quarantine_examples["unsupported_endpoint"]) < 10
                ):
                    quarantine_examples["unsupported_endpoint"].append(ex)
                continue
            if not _unit_supported(ep_canon, u_raw_i):
                quarantine_counts["unsupported_unit"] += 1
                ex = f"{ep_canon}:{u_raw_i}"
                if (
                    ex not in quarantine_examples["unsupported_unit"]
                    and len(quarantine_examples["unsupported_unit"]) < 10
                ):
                    quarantine_examples["unsupported_unit"].append(ex)
                continue
            sname = _infer_stream_name(
                eff_mod,
                ep_raw_i,
                cls_i,
                has_mhc=bool(mids_i),
                has_tcr_aa=has_tcr,
                raw_unit=u_raw_i,
                receptor_gene=rg_i,
            )
            if sname is None:
                quarantine_counts["unsupported_endpoint"] += 1
                continue
            by_stream.setdefault(sname, []).append(i)
        for sname, idxs in by_stream.items():
            sub_tbl = tbl.take(pa.array(idxs, type=pa.int32()))
            sub_tbl = _filter_quantity_reference(sub_tbl, sname)
            if int(sub_tbl.num_rows) > 0:
                stream_tables.setdefault(sname, []).append(_compact_arrow_table_lossless(sub_tbl))

    # Stream one source file at a time; dispatch strictly by actual modality column (#245)
    for src_path in obs_sources:
        stem_mod = src_path.stem.strip().lower() if src_path.is_file() else ""
        src_ds = ds.dataset(src_path, format="parquet", partitioning="hive")
        schema_names = set(src_ds.schema.names)

        # Fast-skip sharded single-modality files without reading all columns when safe
        if stem_mod in HITLIST_MODALITY_TO_STREAM and (
            stem_mod in skip_mod_set
            or (
                split_policy == "presto_canonical_embargo"
                and is_val_req
                and stem_mod in _CANONICAL_PANEL_SKIP_MODALITIES
            )
        ):
            if "modality" not in schema_names:
                continue
            mod_only = src_ds.to_table(columns=["modality"])
            uniq_file_mods = {
                str(x or "").strip().lower() or stem_mod
                for x in pc.unique(
                    pc.fill_null(mod_only["modality"].cast(pa.string()), "")
                ).to_pylist()
            }
            if all(
                (m in skip_mod_set)
                or (
                    split_policy == "presto_canonical_embargo"
                    and is_val_req
                    and m in _CANONICAL_PANEL_SKIP_MODALITIES
                )
                for m in uniq_file_mods
            ):
                continue

        # Push down coarse split/sealed-test predicate at Parquet scan level for low RAM (#244)
        scan_filter = None
        if "split" in schema_names:
            if canonical_split == "test":
                scan_filter = None
            elif split_policy == "hitlist_native":
                push_vals = sorted(
                    target_splits
                    | {s.upper() for s in target_splits}
                    | {s.capitalize() for s in target_splits}
                )
                scan_filter = ds.field("split").isin(push_vals)
            else:
                # presto_canonical_embargo dev splits: exclude sealed test rows in scan!
                scan_filter = ds.field("split").is_null() | (
                    ~ds.field("split").isin(["test", "TEST", "Test"])
                )

        tbl = src_ds.to_table(filter=scan_filter) if scan_filter is not None else src_ds.to_table()
        if int(tbl.num_rows) == 0:
            continue

        if "modality" in tbl.schema.names:
            mod_col = pc.utf8_lower(
                pc.utf8_trim_whitespace(pc.fill_null(tbl["modality"].cast(pa.string()), ""))
            )
            uniq_mods = [str(m or "") for m in pc.unique(mod_col).to_pylist()]
            if len(uniq_mods) == 1:
                eff_m = uniq_mods[0] or (stem_mod if stem_mod in HITLIST_MODALITY_TO_STREAM else "")
                _process_modality_table(eff_m, tbl)
            else:
                for m_val in sorted(uniq_mods):
                    eff_m = m_val or (stem_mod if stem_mod in HITLIST_MODALITY_TO_STREAM else "")
                    sub_m = tbl.filter(pc.fill_null(pc.equal(mod_col, m_val), False))
                    _process_modality_table(eff_m, sub_m)
        else:
            eff_m = stem_mod if stem_mod in HITLIST_MODALITY_TO_STREAM else ""
            _process_modality_table(eff_m, tbl)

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
        "requested_split": canonical_split,
        "split_policy": split_policy,
        "test_accessed": bool(canonical_split == "test"),
        "manifest_verification": manifest_verification,
        "flank_hydrator_unique_peptides": len(flank_hydrator),
        "alkylation_remapped_rows": {},
        "flanks_hydrated_rows": {},
        "flanks_ambiguous_rows": {},
        "quarantined_rows": {k: v for k, v in quarantine_counts.items() if v > 0},
        "quarantined_examples": {k: v for k, v in quarantine_examples.items() if v},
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
            if flank_hydrator.last_ambiguous_count > 0:
                norm_receipt["flanks_ambiguous_rows"][sname] = flank_hydrator.last_ambiguous_count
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
        if "split" in c_ds.schema.names:
            if canonical_split == "test":
                c_tbl = c_ds.to_table()
                sp_c = pc.utf8_lower(
                    pc.utf8_trim_whitespace(pc.fill_null(c_tbl["split"].cast(pa.string()), ""))
                )
                c_tbl = c_tbl.filter(pc.fill_null(pc.equal(sp_c, "test"), False))
            else:
                # Always exclude sealed test contrasts from development reads (#244)!
                c_filter = ds.field("split").is_null() | (
                    ~ds.field("split").isin(["test", "TEST", "Test"])
                )
                if split_policy == "hitlist_native":
                    push_vals = sorted(
                        target_splits
                        | {s.upper() for s in target_splits}
                        | {s.capitalize() for s in target_splits}
                    )
                    c_filter = ds.field("split").isin(push_vals)
                c_tbl = c_ds.to_table(filter=c_filter)
                if int(c_tbl.num_rows) > 0:
                    sp_c = pc.utf8_lower(
                        pc.utf8_trim_whitespace(
                            pc.fill_null(c_tbl["split"].cast(pa.string()), "train")
                        )
                    )
                    c_keep = pc.not_equal(sp_c, "test")
                    if split_policy == "hitlist_native":
                        c_keep = pc.and_(
                            c_keep,
                            pc.is_in(sp_c, value_set=pa.array(sorted(target_splits))),
                        )
                    c_tbl = c_tbl.filter(pc.fill_null(c_keep, False))
        else:
            c_tbl = c_ds.to_table()
        contrasts_table = c_tbl

    n_kept_total = sum(len(p) for p in pools.values())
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
        test_accessed=bool(canonical_split == "test"),
    )


__all__ = [
    "DEFAULT_IGNORED_SHARDS",
    "DEFAULT_V14_SHARD_ROLES",
    "HITLIST_MODALITY_TO_STREAM",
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
    "validate_corpus_directory_accounting",
    "write_corpus_manifest",
]
