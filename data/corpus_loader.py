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
import math
from pathlib import Path
from typing import Any

import numpy as np

from .arrow_pool import ArrowObservationPool, _ZstdRowStore
from .modular import SCHEMA, MHCInput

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
    """Detect Hitlist's canonical 4-table unified export layout."""
    d = Path(path)
    if not d.is_dir():
        return False
    has_manifest = (d / "manifest.json").is_file()
    has_mhc = (d / "mhc_catalog.parquet").is_file()
    has_obs = (d / "observations.parquet").exists()
    return bool(has_manifest and has_mhc and has_obs)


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


def _build_arrow_pool_from_obs_dicts(
    obs_dicts: list[dict[str, Any]],
    summary_cols: dict[str, list[Any]],
    *,
    mhc_objs: tuple[MHCInput, ...],
    total_in_shard: int,
    stream_name: str,
) -> ArrowObservationPool:
    """Pack row dicts + summary columns into a compact ZSTD ``ArrowObservationPool``."""
    import pyarrow as pa

    blocks: list[bytes] = []
    raw_sizes: list[int] = []
    buf: list[bytes] = []
    for d in obs_dicts:
        buf.append(json.dumps(d, separators=(",", ":")).encode("utf-8"))
        if len(buf) == _ZstdRowStore.BLOCK_SIZE:
            joined = b"\x00".join(buf)
            blocks.append(pa.compress(joined, codec="zstd", asbytes=True))
            raw_sizes.append(len(joined))
            buf.clear()
    if buf:
        joined = b"\x00".join(buf)
        blocks.append(pa.compress(joined, codec="zstd", asbytes=True))
        raw_sizes.append(len(joined))
    n = len(obs_dicts)
    store = _ZstdRowStore(blocks, np.asarray(raw_sizes, dtype=np.int32), n)
    cols_pa: dict[str, Any] = {
        "split": pa.array(summary_cols["split"], type=pa.string()),
        "endpoint": pa.array(summary_cols["endpoint"], type=pa.string()),
        "source": pa.array(summary_cols["source"], type=pa.string()),
        "mhc_class": pa.array(summary_cols["mhc_class"], type=pa.string()),
        "peptide": pa.array(summary_cols["peptide"], type=pa.string()),
        "peptide_len": pa.array(summary_cols["peptide_len"], type=pa.int32()),
        "value": pa.array(summary_cols["value"], type=pa.float64()),
        "qualifier": pa.array(summary_cols["qualifier"], type=pa.string()),
        "n_alleles": pa.array(summary_cols["n_alleles"], type=pa.int32()),
    }
    return ArrowObservationPool(
        row_store=store,
        indices=np.arange(n, dtype=np.int32),
        columns=cols_pa,
        mhc_catalog_objs=mhc_objs,
        mhc_catalog_dicts=None,
        total_in_shard=total_in_shard,
        stats={"stream_name": stream_name, "loaded_rows": n, "total_in_shard": total_in_shard},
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
) -> HitlistUnifiedExport:
    """Read Hitlist's canonical 4-table lossless export (``hitlist#1723``-``#1725``).

    Enforces ``test_accessed=False`` hygiene, resolves ``mhc_ids`` directly against
    ``mhc_catalog.parquet`` with zero redundant ``mhcseqs`` calls, verifies 100% row
    conservation against ``manifest.json``, and emits plain-English keyed
    ``ArrowObservationPool`` streams.
    """
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    d = Path(export_dir)
    if str(split).strip().lower() == "test" and not allow_test_split:
        raise PermissionError("Refusing to load sealed TEST split (test_accessed=False policy).")
    manifest_path = d / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in Hitlist unified export: {d}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    mhc_by_id, mhc_tuple, id_to_slot = _load_mhc_catalog_table(
        d / "mhc_catalog.parquet", enrich_mhc_fn=enrich_mhc_fn
    )

    obs_path = d / "observations.parquet"
    dataset = ds.dataset(obs_path, format="parquet", partitioning="hive")
    target_splits = (
        {"val", "validation"} if str(split).strip().lower() in ("val", "validation") else {split}
    )

    stream_dicts: dict[str, list[dict[str, Any]]] = {}
    stream_cols: dict[str, dict[str, list[Any]]] = {}
    total_seen_rows = 0
    total_loaded = 0

    for batch in dataset.to_batches():
        for row in batch.to_pylist():
            total_seen_rows += 1
            sp = str(row.get("split") or "train").strip().lower()
            if sp not in target_splits:
                continue
            pep = str(row.get("peptide") or "").strip().upper()
            if len(pep) < int(min_peptide_len):
                continue
            raw_mids = row.get("mhc_ids") or ()
            slot_ids: list[int] = []
            mhc_cls = ""
            for mid in raw_mids:
                mi = int(mid)
                if mi not in id_to_slot:
                    raise KeyError(
                        f"Observation {row.get('observation_id')!r} references missing mhc_id={mi}"
                    )
                slot_ids.append(id_to_slot[mi])
                if not mhc_cls:
                    mhc_cls = str(mhc_by_id[mi].mhc_class)
            if not mhc_cls:
                mhc_cls = str(row.get("mhc_class") or ("U" if not slot_ids else "I")).upper()

            ep = str(row.get("endpoint") or "elution_observation").strip()
            mod = str(row.get("modality") or "").strip()
            sname = _infer_stream_name(mod, ep, mhc_cls)

            ctx: dict[str, Any] = {}
            if row.get("source_n"):
                ctx["source_n"] = str(row["source_n"])
            if row.get("source_c"):
                ctx["source_c"] = str(row["source_c"])
            if row.get("n_terminus") is not None:
                ctx["n_terminus"] = bool(row["n_terminus"])
            if row.get("c_terminus") is not None:
                ctx["c_terminus"] = bool(row["c_terminus"])
            if row.get("cell_type"):
                ctx["cell_type"] = str(row["cell_type"])
            if row.get("delivery"):
                ctx["delivery"] = str(row["delivery"])
            if row.get("enzyme"):
                ctx["enzyme"] = str(row["enzyme"])
            if row.get("coreceptor"):
                ctx["coreceptor"] = str(row["coreceptor"])
            if isinstance(row.get("species"), dict) and row["species"]:
                ctx["species"] = dict(row["species"])
            if isinstance(row.get("ms_assay"), dict) and row["ms_assay"]:
                ctx["ms_assay"] = dict(row["ms_assay"])
            if isinstance(row.get("components"), dict) and row["components"]:
                ctx["components"] = {
                    str(k): (v if isinstance(v, dict) else {"state": str(v)})
                    for k, v in row["components"].items()
                }
            if isinstance(row.get("cytokines"), dict) and row["cytokines"]:
                ctx["cytokines"] = {
                    str(k): (v if isinstance(v, dict) else {"state": str(v)})
                    for k, v in row["cytokines"].items()
                }

            val_raw = row.get("value")
            val_f = (
                float(val_raw) if (val_raw is not None and math.isfinite(float(val_raw))) else 1.0
            )
            qual_s = str(row.get("qualifier") or "=")
            prov: dict[str, Any] = {}
            for pk in (
                "study_id",
                "dataset_id",
                "run_group_id",
                "proteome_id",
                "source_protein",
                "precursor_charge",
                "unseen_study_val",
            ):
                if row.get(pk) is not None and row.get(pk) != "":
                    prov[pk] = row[pk]

            obs_dict: dict[str, Any] = {
                "schema": SCHEMA,
                "observation_id": str(row.get("observation_id") or f"hl4:{total_seen_rows}"),
                "endpoint": ep,
                "source": str(row.get("dataset_id") or row.get("study_id") or "hitlist_export"),
                "peptide": pep,
                "mhc_ids": slot_ids,
                "context": ctx,
                "split": "validation" if sp in ("val", "validation") else sp,
                "value": val_f,
                "unit": str(row.get("unit") or ""),
                "qualifier": qual_s,
                "tcr_a": str(row.get("tcr_alpha") or ""),
                "tcr_b": str(row.get("tcr_beta") or ""),
                "provenance": prov,
            }
            if isinstance(row.get("assay_method"), dict) and row["assay_method"]:
                obs_dict["assay_method"] = dict(row["assay_method"])
            if row.get("run_group_id") and ep.startswith(("elution_quantity:", "ms_quantity:")):
                obs_dict["quantity_contract"] = {
                    "quantity": ep,
                    "unit": str(row.get("unit") or ""),
                    "transform": "identity",
                    "normalization": f"within_run:{row['run_group_id']}",
                    "reference": str(row.get("dataset_id") or ""),
                }

            stream_dicts.setdefault(sname, []).append(obs_dict)
            sc = stream_cols.setdefault(
                sname,
                {
                    "split": [],
                    "endpoint": [],
                    "source": [],
                    "mhc_class": [],
                    "peptide": [],
                    "peptide_len": [],
                    "value": [],
                    "qualifier": [],
                    "n_alleles": [],
                },
            )
            sc["split"].append(obs_dict["split"])
            sc["endpoint"].append(ep)
            sc["source"].append(obs_dict["source"])
            sc["mhc_class"].append(mhc_cls)
            sc["peptide"].append(pep)
            sc["peptide_len"].append(len(pep))
            sc["value"].append(val_f)
            sc["qualifier"].append(qual_s)
            sc["n_alleles"].append(len(slot_ids))
            total_loaded += 1

    expected_total = manifest.get("observations_total_rows")
    if expected_total is not None and int(expected_total) != total_seen_rows:
        raise ValueError(
            f"Hitlist unified export row-conservation mismatch: manifest reports "
            f"{int(expected_total):,} total rows, observed {total_seen_rows:,}."
        )

    pools: dict[str, ArrowObservationPool] = {}
    for sname, dicts in stream_dicts.items():
        pools[sname] = _build_arrow_pool_from_obs_dicts(
            dicts,
            stream_cols[sname],
            mhc_objs=mhc_tuple,
            total_in_shard=len(dicts),
            stream_name=sname,
        )

    contrasts: dict[str, list[dict[str, Any]]] = {}
    contrasts_path = d / "contrasts.parquet"
    if contrasts_path.is_file():
        c_rows = pq.read_table(contrasts_path).to_pylist()
        for cr in c_rows:
            csp = str(cr.get("split") or "train").strip().lower()
            if csp not in target_splits:
                continue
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
        total_loaded_rows=total_loaded,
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
