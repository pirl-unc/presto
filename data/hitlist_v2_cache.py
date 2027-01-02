"""Fail-closed persistent Arrow IPC & sampler-index disk cache for Hitlist v2 releases.

Eliminates the ~7-8 minute cold-start preprocessing tax when launching multi-arm sweeps on
Modal or GCP Spot VMs against an immutable Hitlist v2 release (e.g. ``v16`` ``SCHEMA_VERSION=8``):
  - Stream tables (``mhc_ms_peptides``, ``bulk_ms``, ``assays``, ``contrasts``) are cached as
    LZ4-compressed Arrow IPC (``.feather``) files and reloaded in ~3-8 s.
  - Pre-indexed ``int32`` pair arrays for ``ArrowNestedSetSampler`` and
    ``ArrowQuantAlleleDiffSampler`` are cached as compact ``.npz`` files and reloaded in <0.1 s.

Safety guarantees (fail-closed):
  - Strict SHA-256 fingerprint over ``manifest.json``, every ``HitlistV2LoadPolicy`` field,
    protected embargo peptide keys, and ``CACHE_SCHEMA_VERSION``. Any mismatch rebuilds cleanly.
  - Never caches or reads ``"test"`` split (``allow_test_split=True`` bypasses cache completely).
  - Atomic temp-dir write + rename so concurrent multi-GPU workers never see partial state.
"""

from __future__ import annotations

from dataclasses import fields as dataclass_fields, is_dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any, Callable, Literal, Mapping
import uuid

from filelock import FileLock
import numpy as np

CACHE_SCHEMA_VERSION = "hitlist_v2_ipc_cache_v8"


def resolve_default_pool_cache_dir(volume_root: Path | None = None) -> Path | None:
    """Resolve portable persistent cache directory across Modal, GCP, and local workstations."""
    if str(os.environ.get("PRESTO_DISABLE_POOL_CACHE", "")).strip().lower() in ("1", "true", "yes"):
        return None
    env_dir = str(os.environ.get("PRESTO_POOL_CACHE_DIR", "")).strip()
    if env_dir:
        return Path(env_dir)
    if volume_root is not None and volume_root.is_dir() and os.access(volume_root, os.W_OK):
        return volume_root / ".cache" / "hitlist_v2_cache"
    return Path.home() / ".cache" / "presto" / "hitlist_v2_cache"


def _hash_protected_embargo(protected: Any | None) -> str:
    """Compute a deterministic SHA-256 digest of ALL effective embargo fields (#301)."""
    if protected is None:
        return "none"
    h = hashlib.sha256()
    h.update(f"type:{type(protected).__name__}\n".encode("utf-8"))
    for attr in (
        "exclude_pmids",
        "exclude_pmids_cls1",
        "exclude_pmids_cls2",
        "exclude_studies",
        "exclude_studies_cls1",
        "exclude_studies_cls2",
    ):
        vals = getattr(protected, attr, None)
        if vals is not None:
            items = sorted(str(x).strip() for x in vals)
            h.update(f"root:{attr}:{len(items)}\n".encode("utf-8"))
            for item in items:
                h.update(item.encode("utf-8"))
                h.update(b"\n")
    for label, sub in (
        ("root", protected),
        ("cls1", getattr(protected, "cls1", None)),
        ("cls2", getattr(protected, "cls2", None)),
    ):
        if sub is None:
            continue
        for attr in ("exact", "cores", "il_exact", "exclude_pmids", "exclude_studies"):
            vals = getattr(sub, attr, None)
            if vals is not None:
                items = sorted(str(x) for x in vals)
                h.update(f"{label}:{attr}:{len(items)}\n".encode("utf-8"))
                for item in items:
                    h.update(item.encode("utf-8"))
                    h.update(b"\n")
    return h.hexdigest()


_UNORDERED_POLICY_FIELDS: frozenset[str] = frozenset(
    {
        "splits",
        "exclude_benchmark_partitions",
        "exclude_pmids",
        "exclude_study_ids",
        "exclude_dataset_ids",
        "exclude_mhc_species",
        "allowed_fdr_tiers",
        "exclude_non_pmhc_stability_pmids",
        "il_holdout_modalities",
    }
)
# Fields whose filtering in data/hitlist_v2_loader.py is case-insensitive & whitespace-trimmed.
# Exact-match fields (exclude_study_ids, exclude_dataset_ids) MUST keep original case/whitespace
# so e.g. "IEDB_CURATED_BANDS" vs "iedb_curated_bands" never collide (#301).
_CASE_INSENSITIVE_POLICY_FIELDS: frozenset[str] = frozenset(
    {
        "splits",
        "exclude_benchmark_partitions",
        "exclude_mhc_species",
        "allowed_fdr_tiers",
        "il_holdout_modalities",
        "split_policy",
    }
)
_CACHE_KEY_EXCLUDED_POLICY_FIELDS: frozenset[str] = frozenset(
    {"verify_integrity", "verify_manifest_checksums"}
)


def _normalize_policy_value(name: str, val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, float)):
        return val
    if isinstance(val, str):
        if name in _CASE_INSENSITIVE_POLICY_FIELDS:
            s = val.strip().lower()
            if name == "splits" and s == "val":
                return "validation"
            return s
        return val
    if isinstance(val, (tuple, list, set, frozenset)):
        items = [_normalize_policy_value(name, x) for x in val]
        if name in _UNORDERED_POLICY_FIELDS:
            deduped: list[Any] = []
            seen: set[tuple[str, Any]] = set()
            for item in items:
                k = (type(item).__name__, item)
                if k not in seen:
                    seen.add(k)
                    deduped.append(item)
            return sorted(deduped, key=lambda x: (type(x).__name__, str(x)))
        return items
    if isinstance(val, Mapping):
        return {str(k): _normalize_policy_value(str(k), v) for k, v in sorted(val.items())}
    return str(val)


def _serialize_full_policy(policy: Any) -> dict[str, Any]:
    if is_dataclass(policy):
        raw_items = [(f.name, getattr(policy, f.name)) for f in dataclass_fields(policy)]
    else:
        raw_items = list(vars(policy).items())
    out: dict[str, Any] = {}
    for name, val in raw_items:
        if name in _CACHE_KEY_EXCLUDED_POLICY_FIELDS or name.startswith("_"):
            continue
        out[name] = _normalize_policy_value(name, val)
    return out


def compute_hitlist_v2_cache_key(
    release_dir: Path,
    policy: Any,
    protected: Any | None = None,
    *,
    manifest_sha256: str | None = None,
) -> str | None:
    """Compute strict fail-closed SHA-256 cache key over the FULL normalized policy (#301, #316)."""
    req_splits = tuple(sorted(str(s).strip().lower() for s in getattr(policy, "splits", ())))
    if "test" in req_splits or bool(getattr(policy, "allow_test_split", False)):
        return None
    if manifest_sha256 is not None:
        m_sha = str(manifest_sha256).strip()
        if not m_sha:
            return None
    else:
        manifest_p = Path(release_dir) / "manifest.json"
        if not manifest_p.is_file():
            return None
        m_sha = hashlib.sha256(manifest_p.read_bytes()).hexdigest()
    payload = {
        "schema": CACHE_SCHEMA_VERSION,
        "manifest_sha256": m_sha,
        "protected_sha256": _hash_protected_embargo(protected),
        "policy": _serialize_full_policy(policy),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def try_load_cached_v2_tables(
    cache_dir: Path | None,
    cache_key: str | None,
    *,
    require_integrity_verified: bool = False,
    expected_manifest_sha256: str | None = None,
) -> tuple[dict[str, Any], Any | None, dict[str, Any]] | None:
    """Load cached normalized Arrow tables + receipt if a complete, valid entry exists."""
    if cache_dir is None or not cache_key:
        return None
    entry_dir = Path(cache_dir) / cache_key
    complete_p = entry_dir / "_COMPLETE.json"
    if not complete_p.is_file():
        return None
    try:
        import pyarrow.feather as feather

        meta = json.loads(complete_p.read_text(encoding="utf-8"))
        if meta.get("schema") != CACHE_SCHEMA_VERSION or meta.get("cache_key") != cache_key:
            return None
        if meta.get("test_accessed") is not False:
            return None
        if require_integrity_verified and meta.get("integrity_verified") is not True:
            return None
        if expected_manifest_sha256 is not None:
            stored_msha = str(meta.get("manifest_sha256") or "").strip()
            if not stored_msha or stored_msha != str(expected_manifest_sha256).strip():
                return None
        stream_tables: dict[str, Any] = {}
        for sname in meta["stream_names"]:
            fp = entry_dir / f"stream__{sname}.feather"
            if not fp.is_file():
                return None
            stream_tables[str(sname)] = feather.read_table(fp, memory_map=True)
        contrasts_table: Any | None = None
        if meta["has_contrasts"]:
            cfp = entry_dir / "contrasts.feather"
            if not cfp.is_file():
                return None
            contrasts_table = feather.read_table(cfp, memory_map=True)
        receipt = dict(meta.get("receipt") or {})
        counts = receipt.get("stream_row_counts")
        if counts is not None and counts != {k: v.num_rows for k, v in stream_tables.items()}:
            return None
        receipt["disk_cache_hit"] = True
        receipt["disk_cache_written"] = False
        receipt["disk_cache_status"] = "hit"
        receipt["disk_cache_key"] = cache_key
        return stream_tables, contrasts_table, receipt
    except Exception:
        return None


def save_cached_v2_tables(
    cache_dir: Path | None,
    cache_key: str | None,
    stream_tables: Mapping[str, Any],
    contrasts_table: Any | None,
    receipt: Mapping[str, Any],
    *,
    integrity_verified: bool = False,
    manifest_sha256: str | None = None,
) -> bool:
    """Return whether a usable entry is available, preserving the public boolean API."""
    return (
        publish_cached_v2_tables(
            cache_dir,
            cache_key,
            stream_tables,
            contrasts_table,
            receipt,
            integrity_verified=integrity_verified,
            manifest_sha256=manifest_sha256,
        )
        != "failed"
    )


def publish_cached_v2_tables(
    cache_dir: Path | None,
    cache_key: str | None,
    stream_tables: Mapping[str, Any],
    contrasts_table: Any | None,
    receipt: Mapping[str, Any],
    *,
    integrity_verified: bool = False,
    manifest_sha256: str | None = None,
) -> Literal["written", "reused", "failed"]:
    """Publish a complete directory, rechecking competitors with the reader's full contract."""
    if cache_dir is None or not cache_key or receipt.get("test_accessed", False):
        return "failed"
    root = Path(cache_dir)
    entry_dir = root / cache_key
    digest = manifest_sha256 or receipt.get("manifest_sha256")

    def usable() -> bool:
        return (
            try_load_cached_v2_tables(
                root,
                cache_key,
                require_integrity_verified=integrity_verified,
                expected_manifest_sha256=digest,
            )
            is not None
        )

    stale: Path | None = None
    tmp_dir = root / f".tmp_{cache_key}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    try:
        import pyarrow.feather as feather

        if usable():
            return "reused"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        stream_names = sorted(stream_tables.keys())
        for sname in stream_names:
            feather.write_feather(
                stream_tables[sname],
                tmp_dir / f"stream__{sname}.feather",
                compression="lz4",
            )
        has_ctr = contrasts_table is not None and int(getattr(contrasts_table, "num_rows", 0)) > 0
        if has_ctr:
            feather.write_feather(
                contrasts_table,
                tmp_dir / "contrasts.feather",
                compression="lz4",
            )
        meta = {
            "schema": CACHE_SCHEMA_VERSION,
            "cache_key": cache_key,
            "manifest_sha256": str(digest or ""),
            "test_accessed": False,
            "integrity_verified": bool(integrity_verified),
            "stream_names": stream_names,
            "has_contrasts": has_ctr,
            "receipt": dict(receipt),
        }
        (tmp_dir / "_COMPLETE.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        # Serialize just the publication. Never delete the live directory in place:
        # readers can see a miss during repair, but never a partially written entry.
        with FileLock(str(root / f".{cache_key}.lock"), timeout=60):
            if usable():
                return "reused"
            if entry_dir.exists():
                stale = tmp_dir.with_name(f"{tmp_dir.name}.stale")
                os.replace(entry_dir, stale)
            try:
                os.replace(tmp_dir, entry_dir)
            except OSError:
                # A writer on another mount may have won. If publication itself failed,
                # preserve the old entry for readers that require less strict verification.
                if stale is not None and not entry_dir.exists():
                    os.replace(stale, entry_dir)
                    stale = None
                    return "failed"
                return "reused" if usable() else "failed"
        return "written"
    except Exception:
        return "failed"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if stale is not None:
            shutil.rmtree(stale, ignore_errors=True)


def load_or_build_npz_index_cache(
    cache_dir: Path | None,
    cache_key: str,
    build_fn: Callable[[], dict[str, np.ndarray]],
) -> tuple[dict[str, np.ndarray], bool]:
    """Load or atomically build compact ``int32`` sampler index arrays (nested/QAD)."""
    if cache_dir is None or not cache_key:
        return build_fn(), False
    root = Path(cache_dir) / "sampler_indexes"
    versioned_key = f"{CACHE_SCHEMA_VERSION}__{cache_key}"
    target = root / f"{versioned_key}.npz"
    if target.is_file():
        try:
            with np.load(target, allow_pickle=False) as z:
                return {k: np.asarray(z[k]) for k in z.files}, True
        except Exception:
            pass
    arrays = build_fn()
    tmp = root / f".tmp_{versioned_key}_{os.getpid()}_{uuid.uuid4().hex[:8]}.npz"
    try:
        root.mkdir(parents=True, exist_ok=True)
        savez_fn: Any = np.savez
        savez_fn(tmp, **arrays)
        try:
            os.replace(tmp, target)
        except OSError:
            tmp.unlink(missing_ok=True)
    except Exception:
        tmp.unlink(missing_ok=True)
    return arrays, False


def commit_mounted_cache_dir(
    volume: Any | None,
    local_dir: Path | None,
    mounted_vol: Path | None,
) -> tuple[bool, str]:
    """Commit local writes inside a mounted Modal Volume without re-uploading via RPC.

    Calling ``volume.batch_upload(force=True).put_directory(...)`` on a directory that already
    lives inside ``mounted_vol`` (e.g. ``/out/.cache/presto_compile`` at 2.4+ GB) streams the
    entire cache back onto itself over RPC and deadlocks concurrent containers at Step 1.
    Always use ``volume.commit()`` (or rely on container-exit commit) for mounted volume paths.
    """
    if volume is None or local_dir is None or mounted_vol is None or not local_dir.is_dir():
        return False, "inactive"
    try:
        rel_sub = local_dir.resolve().relative_to(mounted_vol.resolve()).as_posix()
    except ValueError:
        try:
            rel_sub = local_dir.relative_to(mounted_vol).as_posix()
        except ValueError:
            return False, "outside_mounted_volume"
    commit_fn = getattr(volume, "commit", None)
    if not callable(commit_fn):
        return False, f"no_commit_api:{rel_sub}"
    try:
        commit_fn()
        return True, f"committed:{rel_sub}"
    except Exception as exc:  # noqa: BLE001
        return False, f"commit_skipped:{rel_sub}:{exc}"


__all__ = [
    "CACHE_SCHEMA_VERSION",
    "commit_mounted_cache_dir",
    "compute_hitlist_v2_cache_key",
    "load_or_build_npz_index_cache",
    "publish_cached_v2_tables",
    "resolve_default_pool_cache_dir",
    "save_cached_v2_tables",
    "try_load_cached_v2_tables",
]
