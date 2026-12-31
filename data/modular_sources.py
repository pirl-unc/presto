"""Canonical ZSTD Parquet / JSONL serialization for Presto ``Observation`` records."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

try:
    import orjson as _orjson
except ImportError:  # pragma: no cover - optional speedup
    _orjson = None

from .modular import MHCInput, Observation, supervised_targets

PARQUET_MHC_CATALOG_KEY = b"presto.mhc_catalog"
PARQUET_COLUMNAR_META_KEY = b"presto.columnar_meta_v1"


def _loads_json(raw: bytes | str) -> dict[str, Any]:
    if _orjson is not None:
        return _orjson.loads(raw)
    return json.loads(raw)


def _dumps_json_compact(obj: dict[str, Any]) -> str:
    if _orjson is not None:
        return _orjson.dumps(obj, option=_orjson.OPT_SORT_KEYS).decode("utf-8")
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _obs_measurement_key(observation: Observation) -> tuple[str, str, str, str] | None:
    """Stable measurement lineage key for deduplicating replicate observations."""
    provenance = observation.provenance or {}
    declared = provenance.get("measurement_lineage", {})
    if not isinstance(declared, dict):
        raise ValueError("measurement_lineage must be a mapping")
    namespace = declared.get("namespace", "")
    measurement = declared.get("measurement_id", "")
    replicate = declared.get("replicate_id", provenance.get("replicate_id", ""))
    if not measurement and provenance.get("original_measurement_id"):
        measurement = provenance["original_measurement_id"]
        namespace = provenance.get("measurement_namespace", observation.source)
    raw_rec = provenance.get("raw_record", {})
    if not isinstance(raw_rec, dict):
        raise ValueError("raw_record must be a mapping")
    if not measurement and raw_rec.get("assay_iri"):
        measurement, namespace = raw_rec["assay_iri"], "assay_iri"
    if not measurement and raw_rec.get("evidence_row_id"):
        measurement = raw_rec["evidence_row_id"]
        namespace = raw_rec.get("source") or observation.source
    if not measurement or not namespace:
        return None
    return str(namespace), str(measurement), str(replicate), str(observation.endpoint)


def write_observations(path: str | Path, observations: Iterable[Observation]) -> dict:
    """Write validated observations as JSONL (fails if target file already exists)."""
    path = Path(path)
    counts = Counter()
    with path.open("x") as stream:
        for observation in observations:
            observation.validate()
            stream.write(json.dumps(observation.to_dict(), sort_keys=True, allow_nan=False) + "\n")
            counts[observation.endpoint] += 1
    return {"path": str(path.resolve()), "sha256": file_sha256(path), "counts": dict(counts)}


def _inflate_parquet_row(
    raw: dict[str, Any], mhc_catalog: list[dict[str, Any]] | None
) -> dict[str, Any]:
    if mhc_catalog is not None and "mhc_ids" in raw and "mhc" not in raw:
        raw = dict(raw)
        mhc_ids = raw.pop("mhc_ids")
        raw["mhc"] = [mhc_catalog[int(idx)] for idx in mhc_ids]
    return raw


def _measurement_hash(mkey: tuple[str, str, str, str]) -> str:
    return hashlib.blake2b("\x1f".join(mkey).encode("utf-8"), digest_size=16).hexdigest()


def write_observations_parquet(
    path: str | Path,
    observations: Iterable[Observation],
    *,
    compression: str = "zstd",
    compression_level: int = 6,
    row_group_size: int = 65536,
    compact_mhc_catalog: bool = True,
    overwrite: bool = False,
    label_policy: str = "measured",
) -> dict:
    """Write validated observations as a ZSTD Parquet table with queryable summary columns.

    When ``compact_mhc_catalog=True``, distinct ``MHCInput`` dicts are deduplicated into the
    Parquet schema metadata under ``presto.mhc_catalog`` and replaced by compact integer
    ``mhc_ids`` inside ``row_json``.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"output parquet already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)

    counts = Counter()
    mhc_catalog: list[dict[str, Any]] = []
    mhc_to_id: dict[str, int] = {}
    mhc_obj_to_id: dict[int, int] = {}
    mhc_obj_refs: list[MHCInput] = []
    validated_mhc_ids: set[int] = set()
    has_identity = False
    all_have_lineage = True

    cols_buf: dict[str, list[Any]] = {
        "observation_id": [],
        "source": [],
        "endpoint": [],
        "split": [],
        "mhc_class": [],
        "peptide": [],
        "peptide_len": [],
        "value": [],
        "qualifier": [],
        "n_alleles": [],
        "group_id": [],
        "study_id": [],
        "targets_csv": [],
        "tcell_track": [],
        "group_aliases_csv": [],
        "measurement_hash": [],
        "row_json": [],
    }
    schema_fields = [
        pa.field("observation_id", pa.string()),
        pa.field("source", pa.string()),
        pa.field("endpoint", pa.string()),
        pa.field("split", pa.string()),
        pa.field("mhc_class", pa.string()),
        pa.field("peptide", pa.string()),
        pa.field("peptide_len", pa.int32()),
        pa.field("value", pa.float64()),
        pa.field("qualifier", pa.string()),
        pa.field("n_alleles", pa.int32()),
        pa.field("group_id", pa.string()),
        pa.field("study_id", pa.string()),
        pa.field("targets_csv", pa.string()),
        pa.field("tcell_track", pa.string()),
        pa.field("group_aliases_csv", pa.string()),
        pa.field("measurement_hash", pa.string()),
        pa.field("row_json", pa.large_string()),
    ]

    def _row_mhc_class(obs: Observation) -> str:
        classes = sorted({m.class_override or m.mhc_class or "" for m in obs.mhc} - {""})
        if not classes and obs.endpoint in (
            "elution_processing_observation",
            "untyped_mhc_ms_observation",
        ):
            pcls = obs.provenance.get("processing_mhc_class")
            if pcls in ("I", "II"):
                return str(pcls)
        return ",".join(classes)

    def _encode_row(obs: Observation) -> tuple[str, str, str, str, str, str]:
        nonlocal has_identity, all_have_lineage
        is_ident = obs.endpoint == "identity"
        if is_ident:
            has_identity = True
            obs.validate()
        else:
            for cand in obs.mhc:
                cid = id(cand)
                if cid not in validated_mhc_ids:
                    cand.validate(512, allow_partial=False)
                    if len(validated_mhc_ids) < 50_000:
                        validated_mhc_ids.add(cid)
                        mhc_obj_refs.append(cand)
            obs.validate(_skip_mhc_validate=True)
        try:
            mkey = _obs_measurement_key(obs)
        except ValueError:
            mkey = None
        if mkey is None:
            all_have_lineage = False
            mhash = ""
        else:
            mhash = _measurement_hash(mkey)
        if compact_mhc_catalog and obs.mhc:
            mhc_ids: list[int] = []
            for cand in obs.mhc:
                cid = id(cand)
                mid = mhc_obj_to_id.get(cid)
                if mid is None:
                    m_dict = cand.to_dict()
                    m_key = _dumps_json_compact(m_dict)
                    mid = mhc_to_id.get(m_key)
                    if mid is None:
                        mid = len(mhc_catalog)
                        mhc_to_id[m_key] = mid
                        mhc_catalog.append(m_dict)
                    if len(mhc_obj_to_id) < 50_000:
                        mhc_obj_to_id[cid] = mid
                        mhc_obj_refs.append(cand)
                mhc_ids.append(mid)
            d = obs.to_dict(include_mhc=False)
            d["mhc_ids"] = mhc_ids
        else:
            d = obs.to_dict(include_mhc=True)
        study = obs.provenance.get("study_id") or (obs.provenance.get("raw_record") or {}).get(
            "pmid"
        )
        targets_s = ",".join(sorted(supervised_targets(obs)))
        ttrack_s = obs.tcell_track.key if obs.tcell_track is not None else ""
        aliases = obs.provenance.get("group_aliases") or ()
        aliases_s = "\x1f".join(str(a) for a in aliases)
        return (
            _dumps_json_compact(d),
            "" if study is None else str(study),
            targets_s,
            ttrack_s,
            aliases_s,
            mhash,
        )

    total_rows = 0
    batches: list[pa.RecordBatch] = []
    base_schema = pa.schema(schema_fields)
    for obs in observations:
        rj, study_s, targets_s, ttrack_s, aliases_s, mhash = _encode_row(obs)
        cols_buf["observation_id"].append(obs.observation_id)
        cols_buf["source"].append(obs.source)
        cols_buf["endpoint"].append(obs.endpoint)
        cols_buf["split"].append(obs.split)
        cols_buf["mhc_class"].append(_row_mhc_class(obs))
        cols_buf["peptide"].append(obs.peptide or "")
        cols_buf["peptide_len"].append(len(obs.peptide or ""))
        cols_buf["value"].append(None if obs.value is None else float(obs.value))
        cols_buf["qualifier"].append(obs.qualifier or "")
        cols_buf["n_alleles"].append(len(obs.mhc))
        cols_buf["group_id"].append(obs.group_id or "")
        cols_buf["study_id"].append(study_s)
        cols_buf["targets_csv"].append(targets_s)
        cols_buf["tcell_track"].append(ttrack_s)
        cols_buf["group_aliases_csv"].append(aliases_s)
        cols_buf["measurement_hash"].append(mhash)
        cols_buf["row_json"].append(rj)
        counts[obs.endpoint] += 1
        total_rows += 1
        if len(cols_buf["row_json"]) >= row_group_size:
            batches.append(pa.RecordBatch.from_pydict(cols_buf, schema=base_schema))
            for lst in cols_buf.values():
                lst.clear()
    if cols_buf["row_json"] or not batches:
        batches.append(pa.RecordBatch.from_pydict(cols_buf, schema=base_schema))

    meta: dict[bytes, bytes] = {}
    if compact_mhc_catalog:
        meta[PARQUET_MHC_CATALOG_KEY] = _dumps_json_compact({"mhc": mhc_catalog}).encode("utf-8")
    if all_have_lineage and not has_identity:
        meta[PARQUET_COLUMNAR_META_KEY] = _dumps_json_compact(
            {"version": 1, "has_identity": False, "label_policy": label_policy}
        ).encode("utf-8")
    schema = base_schema.with_metadata(meta) if meta else base_schema
    writer = pq.ParquetWriter(
        path, schema, compression=compression, compression_level=compression_level
    )
    try:
        for batch in batches:
            writer.write_batch(pa.RecordBatch.from_arrays(batch.columns, schema=schema))
    finally:
        writer.close()

    return {
        "path": str(path.resolve()),
        "sha256": file_sha256(path),
        "counts": dict(counts),
        "rows": total_rows,
        "mhc_catalog_size": len(mhc_catalog),
    }


def read_observations_parquet(path: str | Path) -> list[Observation]:
    """Read canonical Observation objects from a Presto ZSTD Parquet shard."""
    import pyarrow.parquet as pq

    p = Path(path)
    pf = pq.ParquetFile(p)
    schema_meta = {
        **(pf.metadata.metadata or {}),
        **(pf.schema_arrow.metadata or {}),
    }
    mhc_cat: list[dict[str, Any]] | None = None
    if PARQUET_MHC_CATALOG_KEY in schema_meta:
        mhc_cat = _loads_json(schema_meta[PARQUET_MHC_CATALOG_KEY])["mhc"]
    tbl = pf.read(columns=["row_json"])
    out: list[Observation] = []
    for raw_s in tbl["row_json"].to_pylist():
        d = _inflate_parquet_row(_loads_json(raw_s), mhc_cat)
        out.append(Observation.from_dict(d))
    return out


def load_observations_file(path: str | Path) -> list[Observation]:
    """Load Observation list from ZSTD `.parquet` (preferred) or legacy `.jsonl`/`.jsonl.gz`."""
    p = Path(path)
    if p.suffix == ".parquet":
        return read_observations_parquet(p)
    pq_alt = p.with_suffix(".parquet")
    if pq_alt.exists():
        return read_observations_parquet(pq_alt)
    import gzip

    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8") as fh:
        return [Observation.from_dict(json.loads(line)) for line in fh if line.strip()]
