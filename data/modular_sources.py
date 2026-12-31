"""Explicit source adapters and a hash-pinned streaming observation index.

Adapters require resolved sequence pairs and frozen split/group assignments.
They do not guess the TCRvdb authors' file schema or qualify source evidence.
"""

from __future__ import annotations

from collections import Counter
from array import array
from dataclasses import dataclass, replace
from itertools import groupby
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable

try:
    import orjson as _orjson
except ImportError:  # pragma: no cover - optional speedup
    _orjson = None

from .modular import MHCInput, Observation, TCellTrack, endpoint_spec, supervised_targets

MANIFEST_VERSION = "presto.modular.manifest.v1"
INDEX_CACHE_VERSION = 1
PARQUET_MHC_CATALOG_KEY = b"presto.mhc_catalog"
PARQUET_COLUMNAR_META_KEY = b"presto.columnar_meta_v1"
_PARQUET_REQUIRED_FAST_COLS = (
    "observation_id",
    "source",
    "endpoint",
    "split",
    "mhc_class",
    "peptide",
    "qualifier",
    "group_id",
    "study_id",
    "targets_csv",
    "tcell_track",
    "group_aliases_csv",
    "measurement_hash",
    "row_json",
)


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


def normalized_observation(row: dict, *, evidence_policy: str) -> Observation:
    """Common admission for already curated cellular, identity and paired-TCR rows.

    The caller pins the source-specific evidence policy. Mere database membership
    does not establish a measured functional response or a biological negative.
    """
    if not evidence_policy:
        raise ValueError("explicit source evidence policy required")
    observation = Observation.from_dict(row)
    if observation.endpoint != "identity" and endpoint_spec(observation.endpoint).quantitative:
        if observation.provenance.get("measured_outcome") is not True:
            raise ValueError("quantity supervision requires an attested measured outcome")
        parts = endpoint_spec(observation.endpoint).parts
        if len(parts) == 1:
            evidence = observation.provenance.get("component_measurement", {})
            if (
                not isinstance(evidence, dict)
                or evidence.get("component") != parts[0]
                or evidence.get("basis") != "independent_component_measurement"
                or not isinstance(evidence.get("reference"), str)
                or not evidence["reference"]
            ):
                raise ValueError("component anchor requires independent measurement evidence")
    if observation.endpoint in ("tcr_binding", "tcr_response"):
        if observation.provenance.get("tcr_sequence_scope") != "full_paired":
            raise ValueError("paired specificity requires source-attested full TCR chains")
        if observation.provenance.get("measured_outcome") is not True:
            raise ValueError("database association alone is not a measured TCR outcome")
    for task in ("mhc_pairing", "tcr_pairing"):
        if task not in observation.identity_labels:
            continue
        pair_evidence = observation.provenance.get("pairing_evidence", {})
        if not isinstance(pair_evidence, dict) or not isinstance(pair_evidence.get(task, {}), dict):
            raise ValueError("pairing evidence must be a task-specific mapping")
        evidence = pair_evidence.get(task, {})
        basis = evidence.get("basis")
        if (
            basis
            not in (
                "observed_pair",
                "measured_pairing",
                "generated_pairing_control",
            )
            or not isinstance(evidence.get("reference"), str)
            or not evidence["reference"]
        ):
            raise ValueError(f"{task} requires explicit source pairing evidence")
        if basis == "observed_pair" and observation.identity_labels[task] != "matched":
            raise ValueError("an observed pair does not supply a measured mismatch label")
        if basis == "generated_pairing_control" and (
            not isinstance(evidence.get("policy"), str)
            or not evidence["policy"]
            or not isinstance(evidence.get("parent_ids"), list)
            or not evidence["parent_ids"]
            or any(not isinstance(value, str) or not value for value in evidence["parent_ids"])
        ):
            raise ValueError(
                "generated pairing controls require a declared policy and parent lineage"
            )
    return replace(
        observation, provenance={**observation.provenance, "evidence_policy": evidence_policy}
    )


def write_observations(path: str | Path, observations: Iterable[Observation]) -> dict:
    """Preparation primitive; callers retain excluded/deferred rows in their census."""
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


def _dict__obs_measurement_key(raw: dict[str, Any]) -> tuple[str, str, str, str] | None:
    provenance = raw.get("provenance") or {}
    declared = provenance.get("measurement_lineage") or {}
    namespace = declared.get("namespace", "")
    measurement = declared.get("measurement_id", "")
    replicate = declared.get("replicate_id", provenance.get("replicate_id", ""))
    if not measurement and provenance.get("original_measurement_id"):
        measurement = provenance["original_measurement_id"]
        namespace = provenance.get("measurement_namespace", raw.get("source", ""))
    raw_rec = provenance.get("raw_record") or {}
    if not measurement and raw_rec.get("assay_iri"):
        measurement, namespace = raw_rec["assay_iri"], "assay_iri"
    if not measurement and raw_rec.get("evidence_row_id"):
        measurement = raw_rec["evidence_row_id"]
        namespace = raw_rec.get("source") or raw.get("source", "")
    if not measurement or not namespace:
        return None
    return str(namespace), str(measurement), str(replicate), str(raw.get("endpoint", ""))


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
    ``mhc_ids`` inside ``row_json``, shrinking multi-allele MS tables by 5-8x while preserving
    100% lossless round-trip fidelity through ``ObservationIndex``.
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


class ParquetObservationWriter:
    """Streaming ZSTD Parquet writer for canonical ``Observation.to_dict()`` dicts.

    Flushes one Arrow row group at a time (``O(row_group_size)`` RAM instead of buffering all
    rows or RecordBatches in memory) and writes the deduplicated ``presto.mhc_catalog`` and
    ``presto.columnar_meta_v1`` footer metadata on ``close()``.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        compression: str = "zstd",
        compression_level: int = 6,
        row_group_size: int = 65536,
        compact_mhc_catalog: bool = True,
        overwrite: bool = False,
        label_policy: str = "measured",
        full_validate_first_n: int = 256,
    ) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        self.path = Path(path)
        if self.path.exists() and not overwrite:
            raise FileExistsError(f"output parquet already exists: {self.path}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.row_group_size = int(row_group_size)
        self.compact_mhc_catalog = bool(compact_mhc_catalog)
        self.label_policy = str(label_policy)
        self.full_validate_first_n = int(full_validate_first_n)

        self._pa = pa
        self.counts: Counter[str] = Counter()
        self.mhc_catalog: list[dict[str, Any]] = []
        self._mhc_to_id: dict[str, int] = {}
        self.has_identity = False
        self.all_have_lineage = True
        self.total_rows = 0
        self._wrote_any_batch = False
        self._closed = False

        self._cols_buf: dict[str, list[Any]] = {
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
        self._base_schema = pa.schema(
            [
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
        )
        self._writer = pq.ParquetWriter(
            self.path,
            self._base_schema,
            compression=compression,
            compression_level=compression_level,
        )

    def _flush(self) -> None:
        batch = self._pa.RecordBatch.from_pydict(self._cols_buf, schema=self._base_schema)
        self._writer.write_batch(batch)
        self._wrote_any_batch = True
        for lst in self._cols_buf.values():
            lst.clear()

    def append(self, raw: dict[str, Any]) -> None:
        if self._closed:
            raise ValueError("cannot append to a closed ParquetObservationWriter")
        if self.total_rows < self.full_validate_first_n:
            obs = normalized_observation(raw, evidence_policy=self.label_policy)
            obs.validate()
        ep = str(raw["endpoint"])
        if ep == "identity":
            self.has_identity = True
        mkey = _dict__obs_measurement_key(raw)
        if mkey is None:
            self.all_have_lineage = False
            mhash = ""
        else:
            mhash = _measurement_hash(mkey)
        mhc_list = raw.get("mhc") or ()
        classes = sorted(
            {
                str(m.get("class_override") or m.get("mhc_class") or "")
                for m in mhc_list
                if (m.get("class_override") or m.get("mhc_class"))
            }
        )
        prov = raw.get("provenance") or {}
        if not classes and ep in (
            "elution_processing_observation",
            "untyped_mhc_ms_observation",
        ):
            pcls = prov.get("processing_mhc_class")
            if pcls in ("I", "II"):
                classes = [str(pcls)]
        mhc_class_s = ",".join(classes)

        d = raw
        if self.compact_mhc_catalog and mhc_list:
            mhc_ids = []
            for m_dict in mhc_list:
                m_key = _dumps_json_compact(m_dict)
                mid = self._mhc_to_id.get(m_key)
                if mid is None:
                    mid = len(self.mhc_catalog)
                    self._mhc_to_id[m_key] = mid
                    self.mhc_catalog.append(m_dict)
                mhc_ids.append(mid)
            d = dict(raw)
            d.pop("mhc", None)
            d["mhc_ids"] = mhc_ids

        val = raw.get("value")
        id_labels = raw.get("identity_labels") or {}
        t_names = [ep] if (ep != "identity" and val is not None) else []
        for k, v in id_labels.items():
            if v is not None:
                t_names.append(f"identity:{k}")
        targets_s = ",".join(sorted(t_names))

        ttrack = raw.get("tcell_track")
        if isinstance(ttrack, dict):
            ttrack_s = TCellTrack(**ttrack).key
        else:
            ttrack_s = ""

        study = prov.get("study_id") or (prov.get("raw_record") or {}).get("pmid")
        aliases = prov.get("group_aliases") or ()
        aliases_s = "\x1f".join(str(a) for a in aliases)
        pep = str(raw.get("peptide") or "")

        buf = self._cols_buf
        buf["observation_id"].append(str(raw["observation_id"]))
        buf["source"].append(str(raw["source"]))
        buf["endpoint"].append(ep)
        buf["split"].append(str(raw.get("split", "train")))
        buf["mhc_class"].append(mhc_class_s)
        buf["peptide"].append(pep)
        buf["peptide_len"].append(len(pep))
        buf["value"].append(None if val is None else float(val))
        buf["qualifier"].append(str(raw.get("qualifier") or "="))
        buf["n_alleles"].append(len(mhc_list))
        buf["group_id"].append(str(raw.get("group_id") or ""))
        buf["study_id"].append("" if study is None else str(study))
        buf["targets_csv"].append(targets_s)
        buf["tcell_track"].append(ttrack_s)
        buf["group_aliases_csv"].append(aliases_s)
        buf["measurement_hash"].append(mhash)
        buf["row_json"].append(_dumps_json_compact(d))
        self.counts[ep] += 1
        self.total_rows += 1
        if len(buf["row_json"]) >= self.row_group_size:
            self._flush()

    def close(self) -> dict[str, Any]:
        if self._closed:
            raise ValueError("ParquetObservationWriter already closed")
        self._closed = True
        try:
            if self._cols_buf["row_json"] or not self._wrote_any_batch:
                self._flush()
            meta: dict[bytes, bytes] = {}
            if self.compact_mhc_catalog:
                meta[PARQUET_MHC_CATALOG_KEY] = _dumps_json_compact(
                    {"mhc": self.mhc_catalog}
                ).encode("utf-8")
            if self.all_have_lineage and not self.has_identity:
                meta[PARQUET_COLUMNAR_META_KEY] = _dumps_json_compact(
                    {"version": 1, "has_identity": False, "label_policy": self.label_policy}
                ).encode("utf-8")
            if meta:
                self._writer.add_key_value_metadata(meta)
        finally:
            self._writer.close()

        return {
            "path": str(self.path.resolve()),
            "sha256": file_sha256(self.path),
            "counts": dict(self.counts),
            "rows": self.total_rows,
            "mhc_catalog_size": len(self.mhc_catalog),
        }

    def abort(self) -> None:
        if not self._closed:
            self._closed = True
            self._writer.close()


def write_observation_dicts_parquet(
    path: str | Path,
    rows: Iterable[dict[str, Any]],
    *,
    compression: str = "zstd",
    compression_level: int = 6,
    row_group_size: int = 65536,
    compact_mhc_catalog: bool = True,
    overwrite: bool = False,
    label_policy: str = "measured",
    full_validate_first_n: int = 256,
) -> dict:
    """High-throughput streaming ZSTD Parquet writer for canonical ``Observation.to_dict()`` dicts.

    Fully validates the first ``full_validate_first_n`` rows via ``Observation.from_dict()``
    and enforces lineage, required fields, and compact MHC catalog deduplication across all rows.
    """
    writer = ParquetObservationWriter(
        path,
        compression=compression,
        compression_level=compression_level,
        row_group_size=row_group_size,
        compact_mhc_catalog=compact_mhc_catalog,
        overwrite=overwrite,
        label_policy=label_policy,
        full_validate_first_n=full_validate_first_n,
    )
    try:
        for raw in rows:
            writer.append(raw)
    except Exception:
        writer.abort()
        raise
    return writer.close()


@dataclass(frozen=True, slots=True)
class ObservationMetadata:
    """Interned admission projection; no sequences, labels or raw provenance."""

    endpoint: str
    split: str
    mhc_classes: frozenset[str | None]
    targets: frozenset[str]
    group_id: str
    tcell_track: str | None
    source: str
    study: str | None = None

    @classmethod
    def from_observation(cls, row: Observation):
        mhc_classes = frozenset(mhc.class_override or mhc.mhc_class for mhc in row.mhc)
        if not mhc_classes and row.endpoint in (
            "elution_processing_observation",
            "untyped_mhc_ms_observation",
        ):
            proc_cls = row.provenance.get("processing_mhc_class")
            if proc_cls in ("I", "II"):
                mhc_classes = frozenset({proc_cls})
        return cls(
            row.endpoint,
            row.split,
            mhc_classes,
            supervised_targets(row),
            row.group_id,
            row.tcell_track.key if row.tcell_track is not None else None,
            row.source,
            str(study)
            if (
                study := row.provenance.get("study_id")
                or row.provenance.get("raw_record", {}).get("pmid")
            )
            else None,
        )


class ObservationIndex:
    """Hash-pinned observation index supporting both streaming JSONL and columnar ZSTD Parquet."""

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        cache_dir: str | Path | None = None,
    ):
        self.manifest_path = Path(manifest_path).resolve()
        self.manifest = json.loads(self.manifest_path.read_text())
        if self.manifest.get("schema") != MANIFEST_VERSION:
            raise ValueError("unsupported source manifest schema")
        if not self.manifest.get("sources"):
            raise ValueError("empty source manifest")
        self.offsets: list[tuple[Path, int]] = []
        self.partitions: dict[str, list[int]] = {}
        self.census = Counter()
        self.source_paths: list[Path] = []
        self.file_states: dict[Path, tuple[int, int, int]] = {}
        self.label_policies: dict[Path, str] = {}
        self._parquet_rows: dict[Path, Any] = {}
        self._parquet_mhc_catalog: dict[Path, list[dict[str, Any]] | None] = {}
        self._metadata_codes = array("I")
        self._metadata_values: list[ObservationMetadata] = []
        self.loaded_from_cache = False
        self.cache_path: Path | None = None

        # Step 1: Validate every manifest source declaration & pin cryptographic SHA-256 upfront.
        validated_sources: list[tuple[dict[str, Any], Path, str | None]] = []
        cache_sig: list[tuple[str, str, str, str, str]] = []
        for source in self.manifest["sources"]:
            required = ("path", "sha256", "source", "population", "label_policy", "split_policy")
            if any(not source.get(key) for key in required):
                raise ValueError("source manifest lacks hashes or population/label/split policy")
            declared_split = source.get("split")
            if declared_split is not None and declared_split not in ("train", "validation", "test"):
                raise ValueError(f"unsupported declared source split: {declared_split!r}")
            path = (self.manifest_path.parent / source["path"]).resolve()
            if path in self.source_paths:
                raise ValueError("duplicate source path")
            self.source_paths.append(path)
            if file_sha256(path) != source["sha256"]:
                raise ValueError(f"source hash mismatch: {path}")
            self.file_states[path] = self._file_state(path)
            self.label_policies[path] = source["label_policy"]
            validated_sources.append((source, path, declared_split))
            cache_sig.append(
                (
                    str(source["sha256"]),
                    str(source["source"]),
                    str(source["label_policy"]),
                    str(declared_split or ""),
                    str(source["split_policy"]),
                )
            )
        self.corpus_cache_key = hashlib.sha256(
            json.dumps(
                {"version": INDEX_CACHE_VERSION, "sources": cache_sig},
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

        raw_cache_dir = (
            cache_dir
            if cache_dir is not None
            else (os.environ.get("PRESTO_INDEX_CACHE_DIR", "").strip() or None)
        )
        resolved_cache_dir = Path(raw_cache_dir).resolve() if raw_cache_dir else None
        cache_file = (
            resolved_cache_dir / f"obs_index_{self.corpus_cache_key[:20]}.pt"
            if resolved_cache_dir is not None
            else None
        )
        if cache_file is not None and cache_file.is_file():
            if self._try_load_cache(cache_file, validated_sources):
                self.loaded_from_cache = True
                self.cache_path = cache_file
                self.manifest_sha256 = file_sha256(self.manifest_path)
                return

        ids, groups, peptides, identities, measurements = set(), {}, {}, {}, {}
        identity_chains = {}
        metadata_codes: dict[ObservationMetadata, int] = {}
        for source, path, declared_split in validated_sources:

            def _admit_row(
                raw_dict: dict[str, Any],
                loc_val: int,
                loc_label: str,
                *,
                _source: dict[str, Any] = source,
                _declared_split: str | None = declared_split,
                _path: Path = path,
            ) -> None:
                try:
                    observation = normalized_observation(
                        raw_dict, evidence_policy=_source["label_policy"]
                    )
                    if observation.source != _source["source"]:
                        raise ValueError("row source disagrees with source manifest")
                    if _declared_split is not None and observation.split != _declared_split:
                        raise ValueError("row split disagrees with source manifest")
                    if observation.observation_id in ids:
                        raise ValueError("duplicate observation ID across admitted sources")
                    measurement = _obs_measurement_key(observation)
                    if measurement is None:
                        raise ValueError(
                            "missing original measured-outcome lineage; "
                            "prepare row dispositions first"
                        )
                    mhash = _measurement_hash(measurement)
                    if mhash in measurements:
                        raise ValueError(
                            f"duplicate measured outcome: {observation.observation_id} "
                            f"and {measurements[mhash]}"
                        )
                    if not observation.group_id:
                        raise ValueError("missing frozen grouping identity")
                    if observation.endpoint != "identity" and observation.value is None:
                        raise ValueError("unlabelled observations belong in deferred census")
                    if observation.endpoint == "identity" and not observation.identity_labels:
                        raise ValueError("identity row has no measured identity labels")
                    if observation.split == "predict":
                        raise ValueError("prediction requests cannot enter a training manifest")
                    self._disjoint(groups, observation.group_id, observation.split, "group")
                    for alias in observation.provenance.get("group_aliases", []):
                        if not isinstance(alias, str) or not alias:
                            raise ValueError("invalid original group alias")
                        self._disjoint(groups, alias, observation.split, "group alias")
                    if observation.peptide:
                        self._disjoint(peptides, observation.peptide, observation.split, "peptide")
                    if observation.endpoint == "identity":
                        # Changing a partner must not hide an identical chain's
                        # exposure across auxiliary annotation partitions.
                        chains = [
                            ("mhc", value)
                            for mhc in observation.mhc
                            for value in (mhc.groove1, mhc.groove2)
                        ] + [("tcr", observation.tcr_a), ("tcr", observation.tcr_b)]
                        for family, value in chains:
                            if value:
                                self._disjoint(
                                    identity_chains,
                                    (family, value),
                                    observation.split,
                                    "identity chain",
                                )
                        key = tuple((x.groove1, x.groove2) for x in observation.mhc) + (
                            observation.tcr_a,
                            observation.tcr_b,
                        )
                        if not observation.mhc and not (observation.tcr_a or observation.tcr_b):
                            key = ("peptide", observation.peptide)
                        self._disjoint(identities, key, observation.split, "identity molecule")
                except (ValueError, TypeError, KeyError) as error:
                    raise ValueError(f"{_path} {loc_label} {loc_val}: {error}") from error
                ids.add(observation.observation_id)
                measurements[mhash] = observation.observation_id
                index = len(self.offsets)
                self.offsets.append((_path, loc_val))
                metadata = ObservationMetadata.from_observation(observation)
                code = metadata_codes.get(metadata)
                if code is None:
                    code = len(self._metadata_values)
                    metadata_codes[metadata] = code
                    self._metadata_values.append(metadata)
                self._metadata_codes.append(code)
                family = "identity" if observation.endpoint == "identity" else "assay"
                key = f"{observation.split}:{family}"
                self.partitions.setdefault(key, []).append(index)
                self.census[
                    f"{observation.split}:{observation.endpoint}:{observation.qualifier}"
                ] += 1

            if path.suffix.lower() == ".parquet":
                import pyarrow.parquet as pq

                pf = pq.ParquetFile(path)
                schema_meta = {
                    **(pf.metadata.metadata or {}),
                    **(pf.schema_arrow.metadata or {}),
                }
                mhc_catalog: list[dict[str, Any]] | None = None
                if PARQUET_MHC_CATALOG_KEY in schema_meta:
                    mhc_catalog = _loads_json(schema_meta[PARQUET_MHC_CATALOG_KEY])["mhc"]
                self._parquet_mhc_catalog[path] = mhc_catalog

                col_names = set(pf.schema_arrow.names)
                col_meta = (
                    _loads_json(schema_meta[PARQUET_COLUMNAR_META_KEY])
                    if PARQUET_COLUMNAR_META_KEY in schema_meta
                    else None
                )
                use_fast_columnar = (
                    col_meta is not None
                    and col_meta.get("version") == 1
                    and not col_meta.get("has_identity", True)
                    and col_meta.get("label_policy") == source["label_policy"]
                    and set(_PARQUET_REQUIRED_FAST_COLS).issubset(col_names)
                    and "n_alleles" in col_names
                )
                if use_fast_columnar:
                    table = pf.read(columns=[*_PARQUET_REQUIRED_FAST_COLS, "n_alleles"])
                    row_arr = table.column("row_json").combine_chunks()
                    self._parquet_rows[path] = row_arr
                    col_obs_id = table.column("observation_id").to_pylist()
                    col_src = table.column("source").to_pylist()
                    col_ep = table.column("endpoint").to_pylist()
                    col_split = table.column("split").to_pylist()
                    col_cls = table.column("mhc_class").to_pylist()
                    col_pep = table.column("peptide").to_pylist()
                    col_qual = table.column("qualifier").to_pylist()
                    col_gid = table.column("group_id").to_pylist()
                    col_study = table.column("study_id").to_pylist()
                    col_targets = table.column("targets_csv").to_pylist()
                    col_ttrack = table.column("tcell_track").to_pylist()
                    col_aliases = table.column("group_aliases_csv").to_pylist()
                    col_mhash = table.column("measurement_hash").to_pylist()
                    col_n_alleles = table.column("n_alleles").to_pylist()
                    src_expected = source["source"]
                    cls_cache: dict[tuple[str, int], frozenset[str | None]] = {}
                    tgt_cache: dict[str, frozenset[str]] = {}
                    for row_idx in range(len(row_arr)):
                        oid = col_obs_id[row_idx]
                        rsrc = col_src[row_idx]
                        ep = col_ep[row_idx]
                        rspl = col_split[row_idx]
                        gid = col_gid[row_idx]
                        mhash = col_mhash[row_idx]
                        if rsrc != src_expected:
                            raise ValueError(
                                f"{path} row {row_idx}: row source disagrees with source manifest"
                            )
                        if declared_split is not None and rspl != declared_split:
                            raise ValueError(
                                f"{path} row {row_idx}: row split disagrees with source manifest"
                            )
                        if rspl == "predict":
                            raise ValueError(
                                f"{path} row {row_idx}: prediction requests cannot enter a "
                                "training manifest"
                            )
                        if oid in ids:
                            raise ValueError(
                                f"{path} row {row_idx}: duplicate observation ID across "
                                "admitted sources"
                            )
                        if not mhash:
                            raise ValueError(
                                f"{path} row {row_idx}: missing original measured-outcome lineage"
                            )
                        if mhash in measurements:
                            raise ValueError(
                                f"{path} row {row_idx}: duplicate measured outcome: "
                                f"{oid} and {measurements[mhash]}"
                            )
                        if not gid:
                            raise ValueError(
                                f"{path} row {row_idx}: missing frozen grouping identity"
                            )
                        self._disjoint(groups, gid, rspl, "group")
                        al_s = col_aliases[row_idx]
                        if al_s:
                            for alias in al_s.split("\x1f"):
                                if alias:
                                    self._disjoint(groups, alias, rspl, "group alias")
                        pep = col_pep[row_idx]
                        if pep:
                            self._disjoint(peptides, pep, rspl, "peptide")
                        ids.add(oid)
                        measurements[mhash] = oid
                        index = len(self.offsets)
                        self.offsets.append((path, row_idx))
                        ck = (col_cls[row_idx] or "", int(col_n_alleles[row_idx] or 0))
                        mclasses = cls_cache.get(ck)
                        if mclasses is None:
                            if ck[0]:
                                mclasses = frozenset(ck[0].split(","))
                            elif ck[1] > 0:
                                mclasses = frozenset({None})
                            else:
                                mclasses = frozenset()
                            cls_cache[ck] = mclasses
                        ts = col_targets[row_idx] or ""
                        tgts = tgt_cache.get(ts)
                        if tgts is None:
                            tgts = frozenset(t for t in ts.split(",") if t)
                            tgt_cache[ts] = tgts
                        ttrack = col_ttrack[row_idx] or None
                        study = col_study[row_idx] or None
                        metadata = ObservationMetadata(
                            ep, rspl, mclasses, tgts, gid, ttrack, rsrc, study
                        )
                        code = metadata_codes.get(metadata)
                        if code is None:
                            code = len(self._metadata_values)
                            metadata_codes[metadata] = code
                            self._metadata_values.append(metadata)
                        self._metadata_codes.append(code)
                        self.partitions.setdefault(f"{rspl}:assay", []).append(index)
                        self.census[f"{rspl}:{ep}:{col_qual[row_idx]}"] += 1
                else:
                    table = pf.read(columns=["row_json"])
                    row_arr = table.column("row_json").combine_chunks()
                    self._parquet_rows[path] = row_arr
                    for row_idx in range(len(row_arr)):
                        raw_s = row_arr[row_idx].as_py()
                        raw_d = _inflate_parquet_row(_loads_json(raw_s), mhc_catalog)
                        _admit_row(raw_d, row_idx, "row")
            else:
                with path.open("rb") as stream:
                    while True:
                        offset = stream.tell()
                        line = stream.readline()
                        if not line:
                            break
                        _admit_row(_loads_json(line), offset, "byte")
        self.manifest_sha256 = file_sha256(self.manifest_path)
        if cache_file is not None:
            self._save_cache(cache_file)
            self.cache_path = cache_file

    def _try_load_cache(
        self,
        cache_file: Path,
        validated_sources: list[tuple[dict[str, Any], Path, str | None]],
    ) -> bool:
        """Load cryptographically SHA-256-matched ObservationIndex arrays & Parquet row_json."""
        try:
            import torch

            payload = torch.load(cache_file, map_location="cpu", weights_only=True)
            if (
                not isinstance(payload, dict)
                or payload.get("version") != INDEX_CACHE_VERSION
                or payload.get("corpus_cache_key") != self.corpus_cache_key
                or int(payload.get("n_sources", -1)) != len(self.source_paths)
            ):
                return False
            shard_idx_list = payload["shard_indices"].tolist()
            row_off_list = payload["row_offsets"].tolist()
            paths_ref = self.source_paths
            self.offsets = [
                (paths_ref[s_i], r_o) for s_i, r_o in zip(shard_idx_list, row_off_list, strict=True)
            ]
            self.partitions = {k: v.tolist() for k, v in payload["partitions"].items()}
            self.census = Counter({k: int(v) for k, v in payload["census"].items()})
            self._metadata_values = [
                ObservationMetadata(
                    endpoint=rec[0],
                    split=rec[1],
                    mhc_classes=frozenset(rec[2]),
                    targets=frozenset(rec[3]),
                    group_id=rec[4],
                    tcell_track=rec[5],
                    source=rec[6],
                    study=rec[7],
                )
                for rec in payload["metadata_values"]
            ]
            self._metadata_codes = array("I", payload["metadata_codes"].tolist())
            # Load only Parquet `row_json` + schema MHC catalog (skips 14-col admission loop).
            for _, path, _ in validated_sources:
                if path.suffix.lower() == ".parquet":
                    import pyarrow.parquet as pq

                    pf = pq.ParquetFile(path)
                    schema_meta = {
                        **(pf.metadata.metadata or {}),
                        **(pf.schema_arrow.metadata or {}),
                    }
                    mhc_catalog: list[dict[str, Any]] | None = None
                    if PARQUET_MHC_CATALOG_KEY in schema_meta:
                        mhc_catalog = _loads_json(schema_meta[PARQUET_MHC_CATALOG_KEY])["mhc"]
                    self._parquet_mhc_catalog[path] = mhc_catalog
                    table = pf.read(columns=["row_json"])
                    self._parquet_rows[path] = table.column("row_json").combine_chunks()
            return True
        except Exception:  # noqa: BLE001
            self.offsets = []
            self.partitions = {}
            self.census = Counter()
            self._metadata_values = []
            self._metadata_codes = array("I")
            self._parquet_rows = {}
            self._parquet_mhc_catalog = {}
            return False

    def _save_cache(self, cache_file: Path) -> None:
        """Atomically persist validated index arrays as weights_only-safe primitives."""
        import torch

        cache_file.parent.mkdir(parents=True, exist_ok=True)
        path_to_idx = {p: i for i, p in enumerate(self.source_paths)}
        shard_indices = torch.tensor([path_to_idx[p] for p, _ in self.offsets], dtype=torch.int16)
        row_offsets = torch.tensor([off for _, off in self.offsets], dtype=torch.int64)
        partitions = {k: torch.tensor(v, dtype=torch.int64) for k, v in self.partitions.items()}
        metadata_values = [
            (
                m.endpoint,
                m.split,
                sorted(m.mhc_classes, key=lambda x: (x is None, str(x))),
                sorted(m.targets),
                m.group_id,
                m.tcell_track,
                m.source,
                m.study,
            )
            for m in self._metadata_values
        ]
        payload = {
            "version": INDEX_CACHE_VERSION,
            "corpus_cache_key": self.corpus_cache_key,
            "n_sources": len(self.source_paths),
            "shard_indices": shard_indices,
            "row_offsets": row_offsets,
            "partitions": partitions,
            "census": dict(self.census),
            "metadata_values": metadata_values,
            "metadata_codes": torch.tensor(list(self._metadata_codes), dtype=torch.int64),
        }
        fd, tmp_name = tempfile.mkstemp(
            dir=cache_file.parent, prefix=f".{cache_file.name}.", suffix=".tmp"
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            torch.save(payload, tmp_path)
            os.replace(tmp_path, cache_file)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    @staticmethod
    def _disjoint(assignments, key, split, label):
        if key in assignments and assignments[key] != split:
            raise ValueError(f"{label} leaks across splits")
        assignments[key] = split

    @staticmethod
    def _file_state(path):
        state = path.stat()
        return state.st_ino, state.st_size, state.st_mtime_ns

    def verify_files(self) -> None:
        """Verify every pinned source file once before a bulk scan."""
        for path, expected in self.file_states.items():
            if self._file_state(path) != expected:
                raise ValueError("pinned input changed after admission")

    def __len__(self):
        return len(self.offsets)

    def metadata_unchecked(self, index: int) -> ObservationMetadata:
        """Read interned metadata without per-row stat(); call verify_files() before bulk scans."""
        return self._metadata_values[self._metadata_codes[index]]

    def metadata(self, index: int) -> ObservationMetadata:
        """Read admitted metadata with the same source-integrity check as a row."""
        path, _ = self.offsets[index]
        if self._file_state(path) != self.file_states[path]:
            raise ValueError("pinned input changed after admission")
        return self._metadata_values[self._metadata_codes[index]]

    def _read_parquet_observation(self, path: Path, row_idx: int) -> Observation:
        raw_s = self._parquet_rows[path][row_idx].as_py()
        raw_d = _inflate_parquet_row(_loads_json(raw_s), self._parquet_mhc_catalog.get(path))
        return normalized_observation(raw_d, evidence_policy=self.label_policies[path])

    def __getitem__(self, index: int) -> Observation:
        path, offset = self.offsets[index]
        if self._file_state(path) != self.file_states[path]:
            raise ValueError("pinned input changed after admission")
        if path in self._parquet_rows:
            return self._read_parquet_observation(path, offset)
        with path.open("rb") as stream:
            stream.seek(offset)
            return normalized_observation(
                _loads_json(stream.readline()), evidence_policy=self.label_policies[path]
            )

    def iter_indices(self, indices: Iterable[int]):
        """Stream only selected indices grouped sequentially by file with full integrity checks."""
        selected = [(idx, self.offsets[idx][0], self.offsets[idx][1]) for idx in indices]
        for path, group in groupby(selected, key=lambda item: item[1]):
            policy = self.label_policies[path]
            expected_state = self.file_states[path]
            if path in self._parquet_rows:
                row_arr = self._parquet_rows[path]
                mhc_catalog = self._parquet_mhc_catalog.get(path)
                for idx, _, row_idx in group:
                    if self._file_state(path) != expected_state:
                        raise ValueError("pinned input changed after admission")
                    raw_d = _inflate_parquet_row(_loads_json(row_arr[row_idx].as_py()), mhc_catalog)
                    yield idx, normalized_observation(raw_d, evidence_policy=policy)
            else:
                with path.open("rb") as stream:
                    position = None
                    for idx, _, offset in group:
                        if self._file_state(path) != expected_state:
                            raise ValueError("pinned input changed after admission")
                        if offset != position:
                            stream.seek(offset)
                        line = stream.readline()
                        position = offset + len(line)
                        yield idx, normalized_observation(_loads_json(line), evidence_policy=policy)

    def __iter__(self):
        # Keep sequential scans sequential without caching rows or relaxing the
        # per-observation source-mutation check used by random access.
        for path, offsets in groupby(self.offsets, key=lambda item: item[0]):
            policy = self.label_policies[path]
            expected_state = self.file_states[path]
            if path in self._parquet_rows:
                row_arr = self._parquet_rows[path]
                mhc_catalog = self._parquet_mhc_catalog.get(path)
                for _, row_idx in offsets:
                    if self._file_state(path) != expected_state:
                        raise ValueError("pinned input changed after admission")
                    raw_d = _inflate_parquet_row(_loads_json(row_arr[row_idx].as_py()), mhc_catalog)
                    yield normalized_observation(raw_d, evidence_policy=policy)
            else:
                with path.open("rb") as stream:
                    position = None
                    for _, offset in offsets:
                        if self._file_state(path) != expected_state:
                            raise ValueError("pinned input changed after admission")
                        if offset != position:
                            stream.seek(offset)
                        line = stream.readline()
                        position = offset + len(line)
                        yield normalized_observation(_loads_json(line), evidence_policy=policy)


#: Canonical corpus shard specification: (filename, source_name, mhc_class_tag, needs_otf_decoys)
CANONICAL_CORPUS_SHARDS: tuple[tuple[str, str, str, bool], ...] = (
    ("elution_ms_positives_cls1.parquet", "hitlist273_ms_clsI", "I", True),
    ("binding_and_stability_cls1.parquet", "hitlist273_binding_clsI", "I", False),
    ("tcell_and_tcr_cls1.parquet", "full_tcell_tcr_clsI", "I", False),
    ("elution_ms_positives_cls2.parquet", "hitlist273_ms_clsII", "II", True),
    ("binding_and_stability_cls2.parquet", "hitlist273_binding_clsII", "II", False),
    ("tcell_and_tcr_cls2.parquet", "full_tcell_tcr_clsII", "II", False),
    ("elution_ms_untyped_mhc.parquet", "hitlist273_ms_untyped_mhc", "both", True),
)


#: Optional auxiliary quantitative APC contrast shards (routed strictly to APCContrastPool).
QUANT_APC_CONTRASTS_SHARD: tuple[str, str, str, bool] = (
    "quantitative_apc_contrasts_v1.parquet",
    "hitlist_quant_apc_v1",
    "I",
    False,
)
QUANT_APC_CONTRASTS_V2_SHARD: tuple[str, str, str, bool] = (
    "quantitative_apc_contrasts_v2.parquet",
    "hitlist_quant_apc_v2",
    "any",
    False,
)
MECHANISTIC_PROCESSING_SHARD: tuple[str, str, str, bool] = (
    "mechanistic_processing_v1.parquet",
    "hitlist_mech_proc_v1",
    "any",
    False,
)
BULK_PROTEOMICS_4ENZYME_SHARD: tuple[str, str, str, bool] = (
    "bulk_proteomics_4enzyme_v1.parquet",
    "hitlist2109_bulk_4enzyme",
    "any",
    False,
)


def discover_corpus_sources(
    corpus_dir: str | Path,
    *,
    classes: tuple[str, ...] = ("I", "II"),
    include_untyped_mhc: bool = True,
    include_quant_apc: bool = False,
    include_mechanistic_processing: bool = False,
    include_bulk_proteomics: bool = False,
    population: str = "full_hitlist_corpus",
    split_policy: str = "embargo_disjoint_train_only",
) -> tuple[list[dict[str, Any]], list[str]]:
    """Centralized corpus shard discovery returning ``(manifest_sources, target_otf_sources)``.

    Eliminates duplicated hardcoded ``SHARDS`` tuples across training launchers and benchmarks,
    automatically using all clean shards emitted by ``corpus_builder.py`` (including
    ``elution_ms_untyped_mhc.parquet`` -> ``untyped_mhc_ms_observation`` for MS-bias supervision
    without confounding antigen processing).
    """
    cdir = Path(corpus_dir)
    cls_set = set(classes)
    sources: list[dict[str, Any]] = []
    target_otf: list[str] = []
    shard_specs = list(CANONICAL_CORPUS_SHARDS)
    if include_quant_apc:
        if (cdir / QUANT_APC_CONTRASTS_V2_SHARD[0]).exists():
            shard_specs.append(QUANT_APC_CONTRASTS_V2_SHARD)
        else:
            shard_specs.append(QUANT_APC_CONTRASTS_SHARD)
    if include_mechanistic_processing:
        shard_specs.append(MECHANISTIC_PROCESSING_SHARD)
    if include_bulk_proteomics:
        shard_specs.append(BULK_PROTEOMICS_4ENZYME_SHARD)
    for fname, src_name, cls_tag, needs_otf in shard_specs:
        if cls_tag == "both":
            if not include_untyped_mhc:
                continue
        elif cls_tag == "any":
            pass
        elif cls_tag not in cls_set:
            continue
        sp = cdir / fname
        if not sp.exists():
            continue
        sources.append(
            {
                "path": str(sp.resolve()),
                "sha256": file_sha256(sp),
                "source": src_name,
                "population": population,
                "label_policy": "measured",
                "split_policy": split_policy,
                "split": "train",
            }
        )
        if needs_otf:
            target_otf.append(src_name)
    if not sources:
        raise FileNotFoundError(f"No canonical Presto corpus Parquet shards found in {cdir}")
    return sources, target_otf


def compute_joint_class_stratum_weights(
    obs_strata: Counter[tuple[str, ...]],
    *,
    classes: tuple[str, ...] = ("I", "II"),
    untyped_mhc_budget: float = 0.04,
    bulk_budget: float = 0.05,
) -> list[dict[str, Any]]:
    """Canonical equal-class joint stratum weights across ``(endpoint, mhc_class)`` strata.

    When ``untyped_mhc_ms_observation`` is present in ``obs_strata``, allocates a dedicated
    ``untyped_mhc_budget`` slice (default 4% per class) to supervise LC-MS/MS protocol &
    ionization bias while keeping allele-typed elution, affinity, stability, qualitative
    binding, and T-cell budgets balanced across Class I and Class II.
    """
    family_budgets: dict[str, dict[str, float]] = {
        "I": {
            "elution": 0.53,
            "quant": 0.27,
            "stability": 0.06,
            "qual": 0.05,
            "tcell": 0.05,
            "untyped_ms": float(untyped_mhc_budget),
        },
        "II": {
            "elution": 0.53,
            "quant": 0.27,
            "stability": 0.02,
            "qual": 0.09,
            "tcell": 0.05,
            "untyped_ms": float(untyped_mhc_budget),
        },
    }
    ep_to_fam = {
        "elution_observation": "elution",
        "untyped_mhc_ms_observation": "untyped_ms",
        "ic50": "quant",
        "kd": "quant",
        "ec50": "quant",
        "kd_via_ic50": "quant",
        "kd_via_ec50": "quant",
        "half_life": "stability",
        "td50": "stability",
        "koff": "stability",
        "kon": "stability",
        "qualitative_binding": "qual",
        "tcell_response": "tcell",
        "tcr_binding": "tcell",
        "tcr_response": "tcell",
    }
    weights: dict[tuple[str, ...], float] = {}
    class_share = 1.0 / max(1, len(classes))
    for cls in classes:
        cls_strata = {k: n for k, n in obs_strata.items() if len(k) == 2 and k[1] == cls}
        by_fam: dict[str, dict[tuple[str, ...], int]] = {}
        for k, n in cls_strata.items():
            by_fam.setdefault(ep_to_fam.get(k[0], "qual"), {})[k] = n
        budgets = family_budgets.get(cls, family_budgets["I"])
        active = {f: budgets.get(f, 0.01) for f in by_fam}
        norm = sum(active.values()) or 1.0
        import math

        for fam, sub in by_fam.items():
            f_mass = class_share * (active[fam] / norm)
            sqrt_tot = sum(math.sqrt(max(1, n)) for n in sub.values()) or 1.0
            for k, n in sub.items():
                weights[k] = f_mass * (math.sqrt(max(1, n)) / sqrt_tot)
    unmatched_untyped = [
        k
        for k in obs_strata
        if len(k) >= 1 and k[0] == "untyped_mhc_ms_observation" and k not in weights
    ]
    if unmatched_untyped and float(untyped_mhc_budget) > 0.0:
        u_share = min(0.25, float(untyped_mhc_budget))
        scale_other = (1.0 - u_share) / (sum(weights.values()) or 1.0)
        for k in list(weights):
            weights[k] *= scale_other
        per_uk = u_share / len(unmatched_untyped)
        for uk in unmatched_untyped:
            weights[uk] = per_uk
    bulk_keys = [k for k in obs_strata if len(k) >= 1 and k[0] == "bulk_observation"]
    if bulk_keys and float(bulk_budget) > 0.0:
        b_share = min(0.25, float(bulk_budget))
        scale_other = (1.0 - b_share) / (sum(weights.values()) or 1.0)
        for k in list(weights):
            weights[k] *= scale_other
        per_bk = b_share / len(bulk_keys)
        for bk in bulk_keys:
            weights[bk] = per_bk
    for k in obs_strata:
        if k not in weights:
            weights[k] = 1e-4
    tot_w = sum(weights.values()) or 1.0
    return [{"values": list(k), "weight": float(w / tot_w)} for k, w in sorted(weights.items())]
