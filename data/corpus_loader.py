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
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from .arrow_pool import ArrowObservationPool, _ColumnarArrowRowStore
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


def _infer_stream_name(modality: str, endpoint: str, mhc_class: str) -> str:
    mod = str(modality or "").strip().lower()
    ep = str(endpoint or "").strip().lower()
    cls = str(mhc_class or "").strip().upper()
    if mod in HITLIST_MODALITY_TO_STREAM and mod not in ("binding_and_stability", "tcell_and_tcr"):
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


def _build_columnar_arrow_pool(
    table: Any,
    *,
    mhc_objs: tuple[MHCInput, ...],
    mhc_id_to_slot: dict[int, int],
    total_in_shard: int,
    stream_name: str,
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

    cols_pa: dict[str, Any] = {
        "split": split_col,
        "endpoint": _str_col("endpoint", "elution_observation"),
        "source": source_col,
        "mhc_class": _str_col("mhc_class", "I"),
        "peptide": peps,
        "peptide_len": pep_lens,
        "value": val_col,
        "qualifier": _str_col("qualifier", "="),
        "n_alleles": n_al_col,
    }
    if "study_id" in names:
        cols_pa["study_id"] = _str_col("study_id", "")

    store = _ColumnarArrowRowStore(tbl, mhc_id_to_slot=mhc_id_to_slot)
    return ArrowObservationPool(
        row_store=store,
        indices=np.arange(n, dtype=np.int32),
        columns=cols_pa,
        mhc_catalog_objs=mhc_objs,
        mhc_catalog_dicts=None,
        total_in_shard=total_in_shard,
        stats={
            "stream_name": stream_name,
            "loaded_rows": n,
            "total_in_shard": total_in_shard,
            "storage_format": "native_columnar_arrow",
            "arrow_nbytes_mb": round(store.compressed_bytes() / 1e6, 2),
        },
    )


@dataclass
class HitlistUnifiedExport:
    """Loaded canonical Hitlist 4-table export ready for ``StratifiedCyclicPool``."""

    export_dir: Path
    manifest: dict[str, Any]
    mhc_catalog: dict[int, MHCInput]
    streams: dict[str, ArrowObservationPool]
    contrasts: dict[str, list[dict[str, Any]]]
    proteomes_path: Path | None
    total_loaded_rows: int


def load_hitlist_unified_export(
    export_dir: str | Path,
    *,
    split: str = "train",
    min_peptide_len: int = 5,
    enrich_mhc_fn: Callable[[MHCInput], MHCInput] | None = None,
    allow_test_split: bool = False,
    protected: Any | None = None,
) -> HitlistUnifiedExport:
    """Read Hitlist's canonical 4-table lossless export (``hitlist#1723``-``#1725``).

    Vectorized C++ PyArrow path (ZERO ``row_json``, ZERO ``json.dumps``/``json.loads``):
      - Enforces ``test_accessed=False`` hygiene and 100% row conservation vs ``manifest.json``.
      - Resolves ``mhc_ids`` directly against ``mhc_catalog.parquet`` with zero ``mhcseqs`` calls.
      - Runs vectorized C++ filters on ``split``, ``peptide_len``, and optional ``protected``
        embargo (via ``pc.dictionary_encode`` unique-peptide evaluation).
      - Keeps each stream in a native columnar ``_ColumnarArrowRowStore``-backed pool.
    """
    import pyarrow as pa
    import pyarrow.compute as _pc_mod
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    pc: Any = _pc_mod
    d = Path(export_dir)
    if str(split).strip().lower() == "test" and not allow_test_split:
        raise PermissionError("Refusing to load sealed TEST split (test_accessed=False policy).")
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

    target_splits = (
        {"val", "validation"} if str(split).strip().lower() in ("val", "validation") else {split}
    )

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

    # Stream one modality source at a time to keep peak RAM low even at 22M+ rows!
    stream_tables: dict[str, list[Any]] = {}
    n_kept_total = 0

    for src_path in obs_sources:
        src_ds = ds.dataset(src_path, format="parquet", partitioning="hive")
        schema_names = set(src_ds.schema.names)
        if "split" in schema_names:
            split_filter = ds.field("split").isin(sorted(target_splits))
            tbl = src_ds.to_table(filter=split_filter).combine_chunks()
        else:
            tbl = src_ds.to_table().combine_chunks() if "train" in target_splits else pa.table({})

        # Vectorized peptide length + optional embargo filter in C++
        if tbl.num_rows > 0 and "peptide" in schema_names:
            pep_norm = pc.utf8_upper(
                pc.utf8_trim_whitespace(pc.fill_null(tbl["peptide"].cast(pa.string()), ""))
            )
            keep_mask = pc.greater_equal(pc.utf8_length(pep_norm), int(min_peptide_len))
            if protected is not None and str(split).strip().lower() == "train":
                # Evaluate embargo strictly once per unique peptide via dictionary encoding!
                dict_arr = pc.dictionary_encode(pep_norm).combine_chunks()
                uniq_peps = dict_arr.dictionary.to_pylist()
                blocked_dict = pa.array(
                    [bool(protected.is_protected(str(p or ""))) for p in uniq_peps],
                    type=pa.bool_(),
                )
                row_blocked = pc.take(blocked_dict, dict_arr.indices)
                keep_mask = pc.and_(keep_mask, pc.invert(pc.fill_null(row_blocked, False)))
            tbl = tbl.filter(pc.fill_null(keep_mask, False)).combine_chunks()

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

        # Fast path: single-stream modality Parquet file -> ZERO Python row scan!
        stem_mod = src_path.stem.strip().lower() if src_path.is_file() else ""
        if (
            len(obs_sources) > 1
            and stem_mod in HITLIST_MODALITY_TO_STREAM
            and stem_mod not in ("binding_and_stability", "tcell_and_tcr")
        ):
            stream_tables.setdefault(HITLIST_MODALITY_TO_STREAM[stem_mod], []).append(tbl)
            continue

        mods = tbl["modality"].to_pylist() if "modality" in schema_names else [""] * n_kept
        eps = (
            tbl["endpoint"].to_pylist()
            if "endpoint" in schema_names
            else ["elution_observation"] * n_kept
        )
        raw_cls = tbl["mhc_class"].to_pylist() if "mhc_class" in schema_names else [None] * n_kept
        mids_col = tbl["mhc_ids"].to_pylist() if "mhc_ids" in schema_names else [None] * n_kept
        by_stream: dict[str, list[int]] = {}
        for i in range(n_kept):
            mids_i = mids_col[i] or ()
            cls_i = (
                str(mhc_by_id[int(mids_i[0])].mhc_class)
                if mids_i
                else (str(raw_cls[i] or "U").upper())
            )
            sname = _infer_stream_name(str(mods[i] or ""), str(eps[i] or ""), cls_i)
            by_stream.setdefault(sname, []).append(i)
        for sname, idxs in by_stream.items():
            sub_tbl = tbl.take(pa.array(idxs, type=pa.int32())).combine_chunks()
            stream_tables.setdefault(sname, []).append(sub_tbl)

    pools: dict[str, ArrowObservationPool] = {}
    for sname, tbl_list in stream_tables.items():
        merged = tbl_list[0] if len(tbl_list) == 1 else pa.concat_tables(tbl_list).combine_chunks()
        pools[sname] = _build_columnar_arrow_pool(
            merged,
            mhc_objs=mhc_tuple,
            mhc_id_to_slot=id_to_slot,
            total_in_shard=int(merged.num_rows),
            stream_name=sname,
        )

    contrasts: dict[str, list[dict[str, Any]]] = {}
    contrasts_path = d / "contrasts.parquet"
    if contrasts_path.is_file():
        c_tbl = pq.read_table(contrasts_path)
        if "split" in c_tbl.schema.names:
            c_sp = pc.utf8_lower(
                pc.utf8_trim_whitespace(pc.fill_null(c_tbl["split"].cast(pa.string()), "train"))
            )
            c_tbl = c_tbl.filter(pc.is_in(c_sp, value_set=pa.array(sorted(target_splits))))
        for cr in c_tbl.to_pylist():
            ctype = str(cr.get("contrast_type") or "unknown").strip().lower()
            contrasts.setdefault(ctype, []).append(cr)

    proteomes_path = d / "proteomes.parquet"
    return HitlistUnifiedExport(
        export_dir=d,
        manifest=manifest,
        mhc_catalog=mhc_by_id,
        streams=pools,
        contrasts=contrasts,
        proteomes_path=proteomes_path if proteomes_path.is_file() else None,
        total_loaded_rows=n_kept_total,
    )


__all__ = [
    "DEFAULT_IGNORED_SHARDS",
    "DEFAULT_V14_SHARD_ROLES",
    "HITLIST_MODALITY_TO_STREAM",
    "HitlistUnifiedExport",
    "assert_complete_partition",
    "assert_lossless_pool_load",
    "is_hitlist_unified_export_dir",
    "load_hitlist_unified_export",
    "validate_corpus_directory_accounting",
    "write_corpus_manifest",
]
