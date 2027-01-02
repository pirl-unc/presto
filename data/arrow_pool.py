"""Lazy Arrow-backed vectorized observation pool for zero-bloat Hitlist training.

Replaces eager Python ``Observation`` materialization (which inflates 877 MB of Hitlist v13
Parquet into ~72 GB of Python heap objects over ~24 minutes) with a compact PyArrow/NumPy
columnar store (~2-3 GB total RAM, ~5-10s load time):

  - Reads native Parquet summary columns (``split``, ``endpoint``, ``source``, ``mhc_class``,
    ``peptide``, ``peptide_len``, ``value``, ``qualifier``, ``n_alleles``, ``tcell_track``,
    ``row_json``) with PyArrow's multi-threaded C++ reader.
  - Pre-builds and enriches each shard's deduplicated ``presto.mhc_catalog`` (~300 unique
    ``MHCInput`` objects) ONCE per shard, sharing those immutable tuples across every
    materialized row with zero per-row duplication.
  - Exposes ``ArrowPoolView`` implementing ``Sequence[Observation]`` backed only by a compact
    ``np.ndarray[int32]`` index array, so ``rng.sample(view, k)`` materializes ONLY the
    sampled minibatch rows via SIMD ``orjson`` in ~1-2 ms!
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import replace
from itertools import accumulate
import json
import math
from pathlib import Path
import queue
import random
import threading
import time
from typing import Any, Generic, TypeVar, overload

import numpy as np

from presto.data import sampler_state as snapshot

from ..models.ms_assay import (
    MS_ASSAY_VALUE_ALIASES as _MS_ASSAY_VALUE_ALIASES,
    MS_ASSAY_VOCAB as _MS_ASSAY_VOCAB,
)
from .batch_recipe import curriculum_counts
from .assay_measurement import AXES as _ASSAY_METHOD_AXES
from .biological_context import split_semicolon_tokens as _split_semicolon_tokens
from .modular import (
    _AA_SET,
    CORECEPTORS,
    DELIVERY,
    SCHEMA,
    TCELL_APC_CONTEXTS,
    TCELL_EXPOSURE_CONTEXTS,
    AssayMethod,
    Component,
    Context,
    ContextAssertion,
    Exposure,
    MHCInput,
    Observation,
    OrdinalValue,
    QuantitativeDomain,
    SourceJunction,
    TCellTrack,
    il_key,
)
from .modular_sources import PARQUET_MHC_CATALOG_KEY, _inflate_parquet_row

# Unambiguous Hitlist v15/v16 binding & stability assay-descriptor aliases into
# Presto's canonical AssayMethod axes (fixes silent drop to "unknown" across 283k+ rows!).
# Preserves ``fluorescence_or_luminescence`` as its own explicit combined optical category
# rather than conflating it with pure fluorescence or pure luminescence.
_HITLIST_ASSAY_METHOD_ALIASES: dict[str, dict[str, str]] = {
    "preparation": {
        "purified_mhc": "purified",
        "purified mhc": "purified",
        "cellular_mhc": "cellular",
        "cellular mhc": "cellular",
        "cell_surface": "cellular",
        "cell_lysate": "lysate",
    },
    "mechanism": {
        "competitive_binding": "competitive",
        "direct_biophysical_binding": "direct",
        "direct_binding": "direct",
    },
    "detector": {
        "radiometric": "radioactivity",
        "radioactive": "radioactivity",
        "optical": "fluorescence_or_luminescence",
    },
}

_HITLIST_MS_AXIS_COLUMNS: tuple[tuple[str, str], ...] = (
    ("ms_acquisition_scheme", "acquisition_scheme"),
    ("ms_analyzer_family", "analyzer_family"),
    ("ms_ion_mobility", "ion_mobility"),
    ("ms_fragmentation_mode", "fragmentation_mode"),
    ("ms_alkylation_state", "alkylation_state"),
    ("ms_reduction_reagent", "reduction_reagent"),
    ("ms_alkylation_timing", "alkylation_timing"),
    ("ms_labeling_chemistry", "labeling_chemistry"),
    ("ms_prep_protocol", "prep_protocol"),
    ("ms_search_mode", "search_mode"),
    ("ms_rescoring_method", "rescoring_method"),
    ("ms_id_evidence", "id_evidence"),
)
_ASSAY_REVIEW_STATUSES: frozenset[str] = frozenset(
    {
        "unknown",
        "source_tag_unreviewed",
        "database_curated",
        "verified",
        "protocol_citation_conflict",
    }
)
# Single source of truth shared with models/ms_assay.py (zero vocabulary drift!).
_HITLIST_MS_VALUE_MAP: dict[str, dict[str, str]] = _MS_ASSAY_VALUE_ALIASES
_MHC_FREE_ENDPOINTS: frozenset[str] = frozenset(
    {
        "ms_quantity:retention_time",
        "ms_quantity:ion_mobility",
        "ms_response",
        "proteasome_observation",
        "digest_observation",
        "elution_processing_observation",
        "tap_transport",
        "tap_ic50",
        "bulk_observation",
        "untyped_mhc_ms_observation",
    }
)


def canonicalize_hitlist_ms_assay_value(axis: str, raw_val: Any) -> str | None:
    """Map Hitlist 2.210+ flat ``ms_*`` axis values into strictly valid ``MS_ASSAY_VOCAB``."""
    if not raw_val:
        return None
    s = str(raw_val).strip().lower()
    if not s or s == "unknown":
        return None
    valid = _MS_ASSAY_VOCAB.get(axis)
    if valid is None:
        return None
    if s in valid:
        return s
    mapped = _HITLIST_MS_VALUE_MAP.get(axis, {}).get(s)
    if mapped and mapped != "unknown" and mapped in valid:
        return mapped
    return None


def audit_unmapped_hitlist_ms_assay_tokens(
    samples_table: Any,
    *,
    raise_on_unmapped: bool = False,
) -> dict[str, dict[str, int]]:
    """Detect any non-empty Hitlist ``ms_*`` tokens that would silently drop to ``None``.

    Explicitly recognized aliases (including tokens intentionally folded to ``"unknown"`` such as
    ``"mixed"``, ``"maldi"``, ``"twims"``, ``"unobserved"``) are treated as handled; anything else
    is returned under ``{column_name: {token: row_count}}`` (and raises when ``raise_on_unmapped``
    is True) so upstream vocabulary drift never silently discards MS modality signal.
    """
    if samples_table is None or int(samples_table.num_rows) == 0:
        return {}
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    names = set(samples_table.schema.names)
    unmapped: dict[str, dict[str, int]] = {}
    for col_k, axis_k in _HITLIST_MS_AXIS_COLUMNS:
        if col_k not in names:
            continue
        valid = set(_MS_ASSAY_VOCAB.get(axis_k, ()))
        handled = valid | set(_HITLIST_MS_VALUE_MAP.get(axis_k, {}).keys()) | {"", "unknown"}
        norm_col = pc.utf8_lower(
            pc.utf8_trim_whitespace(pc.fill_null(samples_table[col_k].cast(pa.string()), ""))
        )
        for item in pc.value_counts(norm_col).to_pylist():
            tok = str(item.get("values") or "")
            cnt = int(item.get("counts") or 0)
            if cnt > 0 and tok not in handled:
                unmapped.setdefault(col_k, {})[tok] = cnt
    if raise_on_unmapped and unmapped:
        raise ValueError(
            f"Unmapped Hitlist MS assay tokens would silently drop to None: {unmapped}"
        )
    return unmapped


_LINEAR_INTENSITY_UNITS: frozenset[str] = frozenset(
    {
        "arbitrary_intensity",
        "peak_area",
        "peak_intensity",
        "lfq_intensity",
        "tmt_reporter_intensity",
        "relative_abundance",
        "psm_count",
        "copies_per_cell",
        "fmol",
    }
)
_HITLIST_TCELL_FAMILY_MAP: dict[str, str] = {
    "pmhc_multimer": "pmhc_multimer",
    "tcr_binding": "pmhc_multimer",
    "th1_cytokine": "soluble_factor_release",
    "th2_cytokine": "soluble_factor_release",
    "th17_cytokine": "soluble_factor_release",
    "treg_regulatory_cytokine": "soluble_factor_release",
    "other_cytokine": "soluble_factor_release",
    "soluble_factor_release": "soluble_factor_release",
    "cytotoxicity": "cytotoxicity",
    "degranulation": "cytotoxicity",
    "proliferation": "activation_or_proliferation",
    "activation_aim": "activation_or_proliferation",
    "activation_or_proliferation": "activation_or_proliferation",
    "other_cellular_tcell": "activation_or_proliferation",
}
_CANONICAL_TCELL_TOKEN_RE_CHARS: frozenset[str] = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_")


def _is_canonical_aa_seq(raw: Any, *, min_len: int = 1) -> bool:
    if not raw or not isinstance(raw, str):
        return False
    s = raw.strip().upper()
    return len(s) >= min_len and _AA_SET.issuperset(s)


def _norm_tcell_token(raw: str, default: str) -> str:
    s = "".join(ch if ch in _CANONICAL_TCELL_TOKEN_RE_CHARS else "_" for ch in raw.lower()).strip(
        "_"
    )
    while "__" in s:
        s = s.replace("__", "_")
    if not s or not s[0].isalpha():
        return default
    return s


def _infer_processing_enzyme(
    *,
    raw_enzyme: Any,
    active_toks: list[str],
    dataset_id: str,
    run_group_id: str,
    processing_pathway: str,
    raw_endpoint: str,
) -> str | None:
    from .biological_context import infer_processing_enzyme

    return infer_processing_enzyme(
        raw_enzyme=raw_enzyme,
        active_toks=active_toks,
        dataset_id=dataset_id,
        run_group_id=run_group_id,
        processing_pathway=processing_pathway,
        raw_endpoint=raw_endpoint,
    )


def normalize_qualifier_strict(raw: Any) -> str | None:
    """Normalize ASCII & Unicode inequalities; return ``None`` on unsupported tokens (#262)."""
    if raw is None:
        return "="
    s = str(raw).strip()
    if not s or s in ("=", "=="):
        return "="
    sl = s.lower()
    if sl == "exact":
        return "="
    if s == "<" or sl == "lt":
        return "<"
    if s in ("<=", "≤") or sl == "le":
        return "<="
    if s == ">" or sl == "gt":
        return ">"
    if s in (">=", "≥") or sl == "ge":
        return ">="
    return None


def _normalize_unit_token(raw_unit: str) -> str:
    # Normalize Unicode micro sign (\u00b5) and Greek mu (\u03bc) to ASCII 'u', collapse spaces
    u = str(raw_unit or "").strip().replace("\u00b5", "u").replace("\u03bc", "u")
    return " ".join(u.lower().split())


def convert_measurement_to_canonical(
    endpoint: str,
    value: float,
    raw_unit: str,
) -> tuple[float, str]:
    """Convert physical measurement ``(value, raw_unit)`` to canonical Presto units (#260, #261).

    Raises ``ValueError`` on unsupported units instead of silently relabeling values.
    """
    ep = str(endpoint or "").strip()
    val_f = float(value)
    u = _normalize_unit_token(raw_unit)
    u_compact = u.replace(" ", "")

    if ep in ("ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50", "affinity_mixed", "tap_ic50"):
        if not u_compact or u_compact in ("nm", "nanomolar"):
            return val_f, "nM"
        if u_compact in ("pm", "picomolar"):
            return val_f * 1e-3, "nM"
        if u_compact in ("um", "micromolar"):
            return val_f * 1e3, "nM"
        if u_compact in ("mm", "millimolar"):
            return val_f * 1e6, "nM"
        if u_compact in ("m", "molar"):
            return val_f * 1e9, "nM"
        if u_compact in ("log10_nm", "log10(nm)"):
            return float(10.0**val_f), "nM"
        raise ValueError(f"Unsupported molar affinity unit {raw_unit!r} for endpoint {ep!r}")

    if ep == "half_life":
        if not u_compact or u_compact in ("min", "mins", "minute", "minutes"):
            return val_f, "min"
        if u_compact in ("s", "sec", "secs", "second", "seconds"):
            return val_f / 60.0, "min"
        if u_compact in ("h", "hr", "hrs", "hour", "hours"):
            return val_f * 60.0, "min"
        if u_compact in ("d", "day", "days"):
            return val_f * 1440.0, "min"
        raise ValueError(f"Unsupported half-life unit {raw_unit!r} for endpoint {ep!r}")

    if ep == "koff":
        if not u_compact or u_compact in ("1/s", "s^-1", "s-1", "sec^-1", "1/sec", "/s"):
            return val_f, "1/s"
        if u_compact in ("1/min", "min^-1", "min-1", "/min"):
            return val_f / 60.0, "1/s"
        if u_compact in ("1/h", "1/hr", "h^-1", "hr^-1", "/h", "/hr"):
            return val_f / 3600.0, "1/s"
        raise ValueError(f"Unsupported koff unit {raw_unit!r} for endpoint {ep!r}")

    if ep == "kon":
        if not u_compact or u_compact in (
            "1/(m*s)",
            "1/(m·s)",
            "m^-1s^-1",
            "m-1s-1",
            "m^-1*s^-1",
            "1/ms",
        ):
            return val_f, "1/(M*s)"
        if u_compact in ("1/(mm*s)", "mm^-1s^-1", "mm-1s-1", "mm^-1*s^-1"):
            return val_f * 1e3, "1/(M*s)"
        if u_compact in ("1/(um*s)", "um^-1s^-1", "um-1s-1", "um^-1*s^-1"):
            return val_f * 1e6, "1/(M*s)"
        if u_compact in ("1/(nm*s)", "nm^-1s^-1", "nm-1s-1", "nm^-1*s^-1"):
            return val_f * 1e9, "1/(M*s)"
        if u_compact in ("1/(m*min)", "m^-1min^-1", "m-1min-1"):
            return val_f / 60.0, "1/(M*s)"
        if u_compact in ("1/(nm*min)", "nm^-1min^-1", "nm-1min-1"):
            return val_f * 1e9 / 60.0, "1/(M*s)"
        raise ValueError(f"Unsupported kon unit {raw_unit!r} for endpoint {ep!r}")

    if ep in ("tm", "td50"):
        if not u_compact or u_compact in ("c", "°c", "degc", "celsius"):
            return val_f, "C"
        if u_compact in ("k", "kelvin"):
            return val_f - 273.15, "C"
        raise ValueError(f"Unsupported thermal stability unit {raw_unit!r} for endpoint {ep!r}")

    return val_f, str(raw_unit or "").strip()


def resolve_hitlist_endpoint_strict(
    modality: str,
    raw_endpoint: str,
    *,
    raw_unit: str = "",
    receptor_gene: str = "",
    has_mhc: bool = True,
    has_tcr_aa: bool = False,
    assay_detector: str = "",
    assay_mechanism: str = "",
    processing_pathway: str = "",
    ms_acquisition_scheme: str = "",
) -> str | None:
    """Resolve Hitlist modality/endpoint strictly via declarative ``data/assay_routing.py``."""
    from .assay_routing import resolve_assay_route

    # Preserve legacy fallback for explicit mhc_surface_stabilization tests when called directly
    if str(raw_endpoint or "").strip().lower() == "mhc_surface_stabilization":
        return "elution_observation" if has_mhc else "digest_observation"

    dec = resolve_assay_route(
        modality,
        raw_endpoint,
        raw_unit=raw_unit,
        receptor_gene=receptor_gene,
        assay_detector=assay_detector,
        assay_mechanism=assay_mechanism,
        processing_pathway=processing_pathway,
        ms_acquisition_scheme=ms_acquisition_scheme,
        has_mhc=has_mhc,
        has_tcr_aa=has_tcr_aa,
    )
    return dec.canonical_endpoint


def normalize_hitlist_endpoint_name(
    modality: str,
    raw_endpoint: str,
    *,
    raw_unit: str = "",
    receptor_gene: str = "",
    has_mhc: bool = True,
    has_tcr_aa: bool = False,
) -> str:
    """Map Hitlist 2.210+ raw modality/endpoint names onto canonical Presto ``ENDPOINTS`` (#259)."""
    resolved = resolve_hitlist_endpoint_strict(
        modality,
        raw_endpoint,
        raw_unit=raw_unit,
        receptor_gene=receptor_gene,
        has_mhc=has_mhc,
        has_tcr_aa=has_tcr_aa,
    )
    if resolved is None:
        raise ValueError(
            f"Unrecognized Hitlist endpoint {raw_endpoint!r} under modality {modality!r} "
            "(refusing to coerce unknown measurement to positive elution label)."
        )
    return resolved


try:
    import orjson as _orjson

    def _loads_json(raw: str | bytes) -> Any:
        return _orjson.loads(raw)

except Exception:  # noqa: BLE001

    def _loads_json(raw: str | bytes) -> Any:
        return json.loads(raw)


_SUMMARY_COLS: tuple[str, ...] = (
    "split",
    "endpoint",
    "source",
    "study_id",
    "mhc_class",
    "peptide",
    "peptide_len",
    "value",
    "qualifier",
    "n_alleles",
    "tcell_track",
    "row_json",
)


class _ZstdRowStore:
    """Compact 32-row ZSTD-compressed UTF-8 JSON block store (~20-80x smaller than raw Arrow)."""

    BLOCK_SHIFT: int = 5
    BLOCK_SIZE: int = 32
    BLOCK_MASK: int = 31

    def __init__(self, blocks: list[bytes], raw_sizes: np.ndarray, num_rows: int) -> None:
        self._blocks = blocks
        self._raw_sizes = np.asarray(raw_sizes, dtype=np.int32)
        self._num_rows = int(num_rows)

    def __len__(self) -> int:
        return self._num_rows

    def compressed_bytes(self) -> int:
        return sum(len(b) for b in self._blocks)

    @classmethod
    def from_bytes_list(cls, rows: Sequence[bytes]) -> _ZstdRowStore:
        import pyarrow as pa

        blocks: list[bytes] = []
        raw_sizes: list[int] = []
        bsz = cls.BLOCK_SIZE
        for start in range(0, len(rows), bsz):
            joined = b"\x00".join(rows[start : start + bsz])
            raw_sizes.append(len(joined))
            blocks.append(pa.compress(joined, codec="zstd", asbytes=True))
        return cls(blocks, np.asarray(raw_sizes, dtype=np.int32), len(rows))

    def get_bytes(self, idx: int) -> bytes:
        import pyarrow as pa

        bi = int(idx) >> self.BLOCK_SHIFT
        raw = pa.decompress(
            self._blocks[bi], decompressed_size=int(self._raw_sizes[bi]), codec="zstd"
        ).to_pybytes()
        return raw.split(b"\x00")[int(idx) & self.BLOCK_MASK]

    def iter_bytes(self, indices: Sequence[int] | np.ndarray) -> Iterator[tuple[int, bytes]]:
        """Yield ``(idx, json_bytes)`` decompressing each contiguous block once."""
        import pyarrow as pa

        cur_bi = -1
        cur_lines: list[bytes] = []
        for idx in indices:
            i = int(idx)
            bi = i >> self.BLOCK_SHIFT
            if bi != cur_bi:
                raw = pa.decompress(
                    self._blocks[bi], decompressed_size=int(self._raw_sizes[bi]), codec="zstd"
                ).to_pybytes()
                cur_lines = raw.split(b"\x00")
                cur_bi = bi
            yield i, cur_lines[i & self.BLOCK_MASK]

    def get_dict(self, idx: int) -> dict[str, Any]:
        return _loads_json(self.get_bytes(idx))

    def iter_dicts(
        self, indices: Sequence[int] | np.ndarray
    ) -> Iterator[tuple[int, dict[str, Any]]]:
        for i, raw_b in self.iter_bytes(indices):
            yield i, _loads_json(raw_b)


class _ColumnarArrowRowStore:
    """Native columnar Arrow row store for Hitlist 4-table exports (zero JSON/ZSTD bloat!).

    Holds a PyArrow ``Table`` directly in memory and constructs lightweight ``Observation``
    dicts strictly on demand for the sampled minibatch via C++ ``table.take()``, eliminating
    ``row_json``, ``json.dumps``, and full-table ``to_pylist()`` inflation at startup.
    """

    def __init__(
        self,
        table: Any,
        *,
        mhc_id_to_slot: dict[int, int] | None = None,
    ) -> None:
        self._table = table
        self._num_rows = int(self._table.num_rows)
        self._cols = set(self._table.schema.names)
        self._mhc_id_to_slot = dict(mhc_id_to_slot) if mhc_id_to_slot is not None else None

    def __len__(self) -> int:
        return self._num_rows

    def compressed_bytes(self) -> int:
        return int(getattr(self._table, "nbytes", 0))

    @property
    def has_columnar_mhc_ids(self) -> bool:
        return "mhc_ids" in self._cols

    def mhc_slot_ids_column(self) -> list[list[int]]:
        """Return mapped slot-ID lists for all rows directly from Arrow without dict inflation."""
        if "mhc_ids" not in self._cols:
            return [[] for _ in range(self._num_rows)]
        raw_lists = self._table["mhc_ids"].to_pylist()
        lut = self._mhc_id_to_slot
        if lut is None:
            return [[int(x) for x in (lst or ())] for lst in raw_lists]
        return [[lut[int(x)] for x in (lst or ())] for lst in raw_lists]

    def _row_to_obs_dict(self, idx: int, row: dict[str, Any]) -> dict[str, Any]:
        raw_mids = row.get("mhc_ids") or ()
        lut = self._mhc_id_to_slot
        slot_ids = (
            [lut[int(m)] for m in raw_mids] if lut is not None else [int(m) for m in raw_mids]
        )

        mod_raw = str(row.get("modality") or "").strip().lower()
        ep_raw = str(row.get("endpoint") or "elution_observation").strip()
        raw_unit = str(row.get("unit") or "").strip()
        rec_gene = str(row.get("receptor_gene") or "").strip()

        # Prefer Hitlist 2.211+ effector_tcr_name; guard non-AA clone names in tcr_alpha/beta
        raw_tcr_a = str(row.get("tcr_alpha") or "").strip()
        raw_tcr_b = str(row.get("tcr_beta") or "").strip()
        tcr_a_aa = raw_tcr_a.upper() if _is_canonical_aa_seq(raw_tcr_a, min_len=6) else ""
        tcr_b_aa = raw_tcr_b.upper() if _is_canonical_aa_seq(raw_tcr_b, min_len=6) else ""
        effector_tcr_name = str(row.get("effector_tcr_name") or "").strip()
        if not effector_tcr_name:
            if raw_tcr_b and not tcr_b_aa:
                effector_tcr_name = raw_tcr_b
            elif raw_tcr_a and not tcr_a_aa:
                effector_tcr_name = raw_tcr_a

        from .assay_routing import resolve_assay_route
        from .biological_context import extract_sample_biology

        route_dec = resolve_assay_route(
            mod_raw,
            ep_raw,
            raw_unit=raw_unit,
            receptor_gene=rec_gene,
            assay_detector=str(row.get("assay_detector") or ""),
            assay_mechanism=str(row.get("assay_mechanism") or ""),
            processing_pathway=str(row.get("processing_pathway") or ""),
            ms_acquisition_scheme=str(row.get("ms_acquisition_scheme") or ""),
            has_mhc=bool(slot_ids),
            has_tcr_aa=bool(tcr_a_aa or tcr_b_aa),
        )
        ep = (
            route_dec.canonical_endpoint
            if route_dec.canonical_endpoint is not None
            else normalize_hitlist_endpoint_name(
                mod_raw,
                ep_raw,
                raw_unit=raw_unit,
                receptor_gene=rec_gene,
                has_mhc=bool(slot_ids),
                has_tcr_aa=bool(tcr_a_aa or tcr_b_aa),
            )
        )
        if ep in _MHC_FREE_ENDPOINTS:
            slot_ids = []
        sp = str(row.get("split") or "train").strip().lower()
        sp_norm = "validation" if sp in ("val", "validation") else sp
        pep = str(row.get("peptide") or "").strip().upper()
        qual_norm = normalize_qualifier_strict(row.get("qualifier"))
        if qual_norm is None:
            raise ValueError(
                f"Unsupported inequality qualifier {row.get('qualifier')!r} on observation "
                f"{row.get('observation_id')!r} (refusing to coerce to '=')"
            )

        # Fail-closed target resolution: NEVER coerce NULL/is_below_lod to positive 1.0!
        from .integrity_gates import resolve_target_fail_closed

        resolved_tgt = resolve_target_fail_closed(
            endpoint=ep,
            raw_value=row.get("value"),
            raw_unit=raw_unit,
            qualifier=qual_norm,
            is_below_lod=bool(row.get("is_below_lod")),
            lod_value=row.get("lod_value"),
            value_status=str(row.get("value_status") or ""),
            detected=row.get("detected"),
            observation_id=str(row.get("observation_id") or f"hl4:{idx}"),
            linear_intensity_units=_LINEAR_INTENSITY_UNITS,
            convert_physical_fn=convert_measurement_to_canonical,
        )
        val_f = resolved_tgt.value
        norm_unit = resolved_tgt.unit
        qual_s = resolved_tgt.qualifier
        orig_val_preserved = resolved_tgt.raw_value_preserved
        orig_unit_preserved = resolved_tgt.raw_unit_preserved

        ctx: dict[str, Any] = {}
        for ck in ("source_n", "source_c"):
            cv = row.get(ck)
            if cv:
                cs = str(cv).strip().upper()
                if _is_canonical_aa_seq(cs):
                    ctx[ck] = cs
        active_toks = _split_semicolon_tokens(row.get("active_machinery"))
        absent_toks = _split_semicolon_tokens(row.get("absent_machinery"))
        bio = extract_sample_biology(row, delivery_override=route_dec.delivery_override)
        if bio.cell_type:
            ctx["cell_type"] = bio.cell_type
        if bio.enzyme:
            ctx["enzyme"] = bio.enzyme
        if bio.delivery and bio.delivery in DELIVERY:
            ctx["delivery"] = bio.delivery
        corec_raw = row.get("coreceptor")
        if corec_raw:
            corec_s = str(corec_raw).strip()
            if corec_s in CORECEPTORS:
                ctx["coreceptor"] = corec_s
        exp_ctx = row.get("in_vivo_exposure")
        if exp_ctx and str(exp_ctx).strip() in TCELL_EXPOSURE_CONTEXTS:
            ctx["in_vivo_exposure"] = str(exp_ctx).strip()
        apc_ctx = row.get("apc_context")
        if apc_ctx and str(apc_ctx).strip() in TCELL_APC_CONTEXTS:
            ctx["apc_context"] = str(apc_ctx).strip()
        if row.get("n_terminus") is not None:
            ctx["n_terminus"] = bool(row["n_terminus"])
        if row.get("c_terminus") is not None:
            ctx["c_terminus"] = bool(row["c_terminus"])
        src_expr = row.get("source_expression")
        src_log2_tpm = row.get("source_log2_tpm")
        if src_expr is not None and math.isfinite(float(src_expr)):
            ctx["source_expression"] = float(src_expr)
            ctx["source_expression_unit"] = str(row.get("source_expression_unit") or "tpm")
        elif src_log2_tpm is not None and math.isfinite(float(src_log2_tpm)):
            # Hitlist 2.210+ emits source_log2_tpm = log2(TPM + 1) -> lossless TPM conversion
            ctx["source_expression"] = float(max(0.0, (2.0 ** float(src_log2_tpm)) - 1.0))
            ctx["source_expression_unit"] = "tpm"

        # Species map: support nested dict OR Hitlist 2.210+ flat species_* columns
        sp_map: dict[str, str] = {}
        raw_sp = row.get("species")
        if isinstance(raw_sp, dict):
            sp_map.update({str(k): str(v) for k, v in raw_sp.items() if v})
        if row.get("species_apc"):
            sp_map.setdefault("apc", str(row["species_apc"]).strip())
        if row.get("species_mhc"):
            sp_m = str(row["species_mhc"]).strip()
            sp_map.setdefault("mhc1", sp_m)
            sp_map.setdefault("mhc2", sp_m)
        if row.get("species_antigen"):
            sp_map.setdefault("antigen", str(row["species_antigen"]).strip())
        if sp_map:
            ctx["species"] = sp_map

        # 10-axis MS protocol & subcellular localization: single source of truth
        from .biological_context import (
            canonicalize_source_localization,
            extract_ms_assay_from_row,
        )

        ms_map = extract_ms_assay_from_row(row)
        if ms_map:
            ctx["ms_assay"] = ms_map

        src_loc = canonicalize_source_localization(row.get("source_localization"))
        if src_loc is not None:
            ctx["source_localization"] = src_loc

        if bio.preparation:
            ctx["preparation"] = dict(bio.preparation)
            ctx["preparation_units"] = dict(bio.preparation_units)
        if bio.components:
            ctx["components"] = dict(bio.components)
        if bio.interventions:
            ctx["interventions"] = dict(bio.interventions)
        if bio.cytokines:
            ctx["cytokines"] = dict(bio.cytokines)

        # Preserve processing_pathways assertions when explicitly present on row metadata
        pw_map: dict[str, dict[str, Any]] = {}
        act_low = {t.lower() for t in active_toks}
        abs_low = {t.lower() for t in absent_toks}
        pw_raw = bio.processing_pathway.lower()
        if any(k in act_low for k in ("proteasome", "psmb5", "psmb8")) or "proteasome" in pw_raw:
            pw_map["cytosolic_proteasome"] = {"state": "present"}
        elif "proteasome" in abs_low:
            pw_map["cytosolic_proteasome"] = {"state": "absent"}
        if any(k in act_low for k in ("tap1", "tap2", "tap")) or "tap" in pw_raw:
            pw_map["tap_transport"] = {"state": "present"}
        elif any(k in abs_low for k in ("tap1", "tap2", "tap")):
            pw_map["tap_transport"] = {"state": "absent"}
        if any(k in act_low for k in ("erap1", "erap2")) or "erap" in pw_raw:
            pw_map["erap_trimming"] = {"state": "present"}
        elif any(k in abs_low for k in ("erap1", "erap2")):
            pw_map["erap_trimming"] = {"state": "absent"}
        if "hla-dm" in act_low or "hla_dm" in act_low:
            pw_map["class2_dm_editing"] = {"state": "present"}
        elif "hla-dm" in abs_low or "hla_dm" in abs_low:
            pw_map["class2_dm_editing"] = {"state": "absent"}
        if pw_map:
            ctx["processing_pathways"] = pw_map

        prov: dict[str, Any] = {}
        for pk in (
            "study_id",
            "dataset_id",
            "sample_id",
            "protein_id",
            "pmid",
            "reference_year",
            "benchmark_partition",
            "external_overlap_flags",
            "run_group_id",
            "source_record_id",
            "proteome_id",
            "source_protein",
            "gene_id",
            "gene_name",
            "line_key",
            "parent_line_key",
            "wt_peptide",
            "peptide_proforma",
            "peptide_modifications",
            "has_ptm",
            "mhc_resolution_status",
            "is_monoallelic",
            "mhc_allele_set_completeness",
            "allele_pairing_status",
            "mhc_capture_locus",
            "fdr_tier",
            "ms_id_evidence",
            "value_status",
            "is_below_lod",
            "lod_value",
            "lod_basis",
            "qualifier_provenance",
            "raw_qualifier",
            "measurement_relation",
            "operator_review_status",
            "unit_review_status",
            "measurement_resolution",
            "interval_low_inclusive",
            "interval_high_inclusive",
            "lower_inclusive",
            "upper_inclusive",
            "intensity_unit",
            "ms1_rank_gauss",
            "precursor_charge",
            "pep",
            "q_value",
            "unseen_study_val",
            "cell_line_name",
            "expression_profile_id",
            "perturbation_target",
            "perturbation_mode",
            "processing_stage",
            "substrate_protein_id",
            "cut_boundary",
            "receptor_family",
            "receptor_gene",
            "receptor_origin",
            "pmhc_presentation_format",
            "verification_assay",
            "curation_confidence_tier",
            "evidence_criteria",
            "clonal_frequency",
            "tcr_sequence_provenance",
            "tcr_cdr3_alpha",
            "tcr_cdr3_beta",
            "tcell_assay_family",
            "antigen_origin",
            "host_mhc_genotype",
        ):
            pv = row.get(pk)
            if pv is not None and pv != "" and pv != []:
                prov[pk] = pv
        if not prov.get("run_group_id") and prov.get("sample_id") is not None:
            prov["run_group_id"] = f"sample_{prov['sample_id']}"
        if not prov.get("source_protein") and prov.get("substrate_protein_id") is not None:
            prov["source_protein"] = str(prov["substrate_protein_id"])
        if effector_tcr_name:
            prov["effector_tcr_name"] = effector_tcr_name
        if orig_val_preserved is not None:
            prov["raw_value"] = orig_val_preserved
            if orig_unit_preserved:
                prov["raw_unit"] = orig_unit_preserved
        # Preserve explicit interval bounds (value_low/value_lower, value_high/value_upper)
        raw_vlo = row.get("value_low") if "value_low" in row else row.get("value_lower")
        raw_vhi = row.get("value_high") if "value_high" in row else row.get("value_upper")
        has_vlo = (
            raw_vlo is not None and not isinstance(raw_vlo, bool) and math.isfinite(float(raw_vlo))
        )
        has_vhi = (
            raw_vhi is not None and not isinstance(raw_vhi, bool) and math.isfinite(float(raw_vhi))
        )
        if has_vlo or has_vhi:
            from .integrity_gates import PHYSICAL_CALIBRATED_ENDPOINTS as _PHYS_EPS

            _log_scale_eps = (
                "ic50",
                "kd",
                "ec50",
                "kd_via_ic50",
                "kd_via_ec50",
                "affinity_mixed",
                "koff",
                "kon",
            )
            vlo_c: float | None = None
            vhi_c: float | None = None
            if has_vlo:
                vlo_raw_f = float(raw_vlo)
                if ep in _PHYS_EPS:
                    vlo_c, _ = convert_measurement_to_canonical(ep, vlo_raw_f, raw_unit)
                else:
                    vlo_c = vlo_raw_f
                if ep in _log_scale_eps and vlo_c <= 0.0:
                    if has_vhi and vlo_c == 0.0:
                        # Schema-11 left-open concentration interval [0, hi] -> value_low=None
                        vlo_c = None
                    else:
                        raise ValueError(
                            f"Non-positive interval value_low={vlo_c!r} "
                            f"on log-scale endpoint {ep!r}"
                        )
                if vlo_c is not None:
                    prov["value_low"] = float(vlo_c)
            if has_vhi:
                vhi_raw_f = float(raw_vhi)
                if ep in _PHYS_EPS:
                    vhi_c, _ = convert_measurement_to_canonical(ep, vhi_raw_f, raw_unit)
                else:
                    vhi_c = vhi_raw_f
                if ep in _log_scale_eps and vhi_c <= 0.0:
                    raise ValueError(
                        f"Non-positive interval value_high={vhi_c!r} on log-scale endpoint {ep!r}"
                    )
                prov["value_high"] = float(vhi_c)
            if vlo_c is not None and vhi_c is not None and vlo_c > vhi_c:
                raise ValueError(
                    f"Inverted interval bounds value_low={vlo_c!r} > value_high={vhi_c!r} "
                    f"on observation {row.get('observation_id')!r}"
                )
        if ep_raw and ep_raw != ep:
            prov["hitlist_endpoint"] = ep_raw
        if ep == "untyped_mhc_ms_observation":
            raw_c = str(row.get("mhc_class") or "").strip().upper()
            prov["processing_mhc_class"] = (
                raw_c if raw_c in ("I", "II") else ("II" if len(pep) >= 13 else "I")
            )
        if ep.startswith(("elution_quantity:", "ms_quantity:", "pmhc_quantity:")) and not norm_unit:
            norm_unit = "arbitrary"

        ds_s = str(row.get("dataset_id") or "").strip()
        st_s = str(row.get("study_id") or "").strip()
        source_ref = ds_s or st_s
        obs_dict: dict[str, Any] = {
            "schema": SCHEMA,
            "observation_id": str(row.get("observation_id") or f"hl4:{idx}"),
            "endpoint": ep,
            "source": source_ref or "hitlist_export",
            "peptide": pep,
            "mhc_ids": slot_ids,
            "context": ctx,
            "split": sp_norm,
            "value": val_f,
            "unit": norm_unit,
            "qualifier": qual_s,
            "tcr_a": tcr_a_aa,
            "tcr_b": tcr_b_aa,
            "provenance": prov,
        }
        if ep == "tcell_response":
            raw_fam = (
                str(row.get("tcell_assay_family") or row.get("assay_family") or ep_raw or "")
                .strip()
                .lower()
            )
            canon_fam = _HITLIST_TCELL_FAMILY_MAP.get(raw_fam) or _HITLIST_TCELL_FAMILY_MAP.get(
                ep_raw.lower(), "soluble_factor_release"
            )
            obs_dict["tcell_track"] = {
                "family": canon_fam,
                "response": _norm_tcell_token(raw_fam or ep_raw, canon_fam),
                "method": _norm_tcell_token(
                    str(row.get("assay_detector") or row.get("assay_mechanism") or "unknown"),
                    "unknown",
                ),
            }
        am = row.get("assay_method")
        if isinstance(am, dict) and am:
            obs_dict["assay_method"] = dict(am)
        else:
            am_prep_raw = str(row.get("assay_preparation") or "").strip().lower()
            am_mech_raw = str(row.get("assay_mechanism") or "").strip().lower()
            am_det_raw = str(row.get("assay_detector") or "").strip().lower()
            am_rev = str(row.get("unit_review_status") or "").strip().lower()
            am_prep = _HITLIST_ASSAY_METHOD_ALIASES["preparation"].get(am_prep_raw, am_prep_raw)
            am_mech = _HITLIST_ASSAY_METHOD_ALIASES["mechanism"].get(am_mech_raw, am_mech_raw)
            am_det = _HITLIST_ASSAY_METHOD_ALIASES["detector"].get(am_det_raw, am_det_raw)
            prep_ok = am_prep if am_prep in _ASSAY_METHOD_AXES["preparation"] else "unknown"
            mech_ok = am_mech if am_mech in _ASSAY_METHOD_AXES["mechanism"] else "unknown"
            det_ok = am_det if am_det in _ASSAY_METHOD_AXES["detector"] else "unknown"
            rev_ok = am_rev if am_rev in _ASSAY_REVIEW_STATUSES else "unknown"
            if any(x != "unknown" for x in (prep_ok, mech_ok, det_ok)):
                obs_dict["assay_method"] = {
                    "preparation": prep_ok,
                    "mechanism": mech_ok,
                    "detector": det_ok,
                    "review_status": rev_ok,
                }
        rg = prov.get("run_group_id") or row.get("run_group_id")
        if ep.startswith(("elution_quantity:", "ms_quantity:", "pmhc_quantity:")):
            if not source_ref:
                raise ValueError(
                    f"Quantitative observation {obs_dict['observation_id']!r} requires a non-empty "
                    "dataset_id or study_id reference (#274)."
                )
            obs_dict["quantity_contract"] = {
                "quantity": ep,
                "unit": norm_unit or "arbitrary",
                "transform": "identity",
                "normalization": f"within_run:{rg}" if rg else f"within_study:{source_ref}",
                "reference": source_ref,
            }
        return obs_dict

    def get_dict(self, idx: int) -> dict[str, Any]:
        i = int(idx)
        row = self._table.slice(i, 1).to_pylist()[0]
        return self._row_to_obs_dict(i, row)

    def iter_mhc_bucket_keys(
        self, indices: Sequence[int] | np.ndarray
    ) -> Iterator[tuple[int, tuple[str, Any]]]:
        """Zero-dict-allocation fast path yielding ``(raw_idx, mhc_bucket_key)`` from Arrow."""
        import pyarrow as pa

        arr = np.asarray(indices, dtype=np.int32)
        if arr.size == 0:
            return
        if "mhc_ids" not in self._cols:
            for orig_i in arr.tolist():
                yield int(orig_i), ("none", 0)
            return
        id_map = self._mhc_id_to_slot
        col = self._table["mhc_ids"]
        chunk = 65_536
        for start in range(0, int(arr.size), chunk):
            sub_idx = arr[start : start + chunk]
            sub_mids = col.take(pa.array(sub_idx, type=pa.int32())).to_pylist()
            for orig_i, raw_mids in zip(sub_idx.tolist(), sub_mids, strict=True):
                if not raw_mids:
                    yield int(orig_i), ("none", 0)
                elif len(raw_mids) == 1:
                    s0 = int(raw_mids[0]) if id_map is None else id_map.get(int(raw_mids[0]))
                    yield int(orig_i), (("m", s0) if s0 is not None else ("none", 0))
                else:
                    slots = (
                        sorted(int(m) for m in raw_mids)
                        if id_map is None
                        else sorted(id_map[int(m)] for m in raw_mids if int(m) in id_map)
                    )
                    if not slots:
                        yield int(orig_i), ("none", 0)
                    elif len(slots) == 1:
                        yield int(orig_i), ("m", slots[0])
                    else:
                        yield int(orig_i), ("p", tuple(slots))

    def iter_dicts(
        self, indices: Sequence[int] | np.ndarray
    ) -> Iterator[tuple[int, dict[str, Any]]]:
        import pyarrow as pa

        arr = np.asarray(indices, dtype=np.int32)
        if arr.size == 0:
            return
        # Chunk C++ take() so even full-pool scans stay tiny in peak RAM
        chunk = 8192
        for start in range(0, int(arr.size), chunk):
            sub_idx = arr[start : start + chunk]
            sub_tbl = self._table.take(pa.array(sub_idx, type=pa.int32()))
            for orig_i, row in zip(sub_idx.tolist(), sub_tbl.to_pylist(), strict=True):
                yield int(orig_i), self._row_to_obs_dict(int(orig_i), row)


def _observation_from_dict_fast(
    row: dict[str, Any],
    *,
    prebuilt_mhc: tuple[MHCInput, ...] | None = None,
    validate: bool = False,
) -> Observation:
    """Fast lossless ``Observation`` constructor supporting pre-built shared ``MHCInput``s."""
    if row.get("schema") != SCHEMA:
        raise ValueError("explicit supported observation schema required")
    data = dict(row)
    am = data.get("assay_method")
    if am is not None:
        data["assay_method"] = am if isinstance(am, AssayMethod) else AssayMethod(**am)
    tt = data.get("tcell_track")
    if tt is not None:
        data["tcell_track"] = tt if isinstance(tt, TCellTrack) else TCellTrack(**tt)
    if prebuilt_mhc is not None:
        data["mhc"] = prebuilt_mhc
    else:
        data["mhc"] = tuple(
            c if isinstance(c, MHCInput) else MHCInput(**c) for c in data.get("mhc", ())
        )
    raw_ctx = data.get("context")
    if not raw_ctx:
        data["context"] = Context()
    elif isinstance(raw_ctx, Context):
        data["context"] = raw_ctx
    else:
        context = dict(raw_ctx)
        if "candidate_junctions" in context:
            cj = context.get("candidate_junctions")
            context["candidate_junctions"] = (
                tuple(j if isinstance(j, SourceJunction) else SourceJunction(**j) for j in cj)
                if cj
                else ()
            )
        for key in ("components", "component_overrides"):
            val = context.get(key)
            if val:
                context[key] = {
                    name: (v if isinstance(v, Component) else Component(**v))
                    for name, v in val.items()
                }
        for key in ("cytokines", "cytokine_overrides"):
            val = context.get(key)
            if val:
                context[key] = {
                    name: (v if isinstance(v, Exposure) else Exposure(**v))
                    for name, v in val.items()
                }
        for key in ("ordinal_values", "ordinal_overrides"):
            val = context.get(key)
            if val:
                context[key] = {
                    name: (v if isinstance(v, OrdinalValue) else OrdinalValue(**v))
                    for name, v in val.items()
                }
        for key in (
            "processing_pathways",
            "pathway_overrides",
            "interventions",
            "intervention_overrides",
        ):
            val = context.get(key)
            if val:
                context[key] = {
                    name: (v if isinstance(v, ContextAssertion) else ContextAssertion(**v))
                    for name, v in val.items()
                }
        data["context"] = Context(**context)
    qc = data.get("quantity_contract")
    if qc is not None:
        data["quantity_contract"] = (
            qc if isinstance(qc, QuantitativeDomain) else QuantitativeDomain(**qc)
        )
    result = Observation(**data)
    if validate:
        result.validate()
    return result


class ArrowObservationPool(Sequence[Observation]):
    """Compact PyArrow + ZSTD-block observation pool with lazy SIMD-JSON row materialization."""

    def __init__(
        self,
        *,
        row_store: _ZstdRowStore | _ColumnarArrowRowStore,
        indices: np.ndarray,
        columns: dict[str, Any],
        mhc_catalog_objs: tuple[MHCInput, ...] | None,
        mhc_catalog_dicts: list[dict[str, Any]] | None,
        postprocess: Callable[[Observation], Observation] | None = None,
        enrich_mhc_fn: Callable[[MHCInput], MHCInput] | None = None,
        total_in_shard: int = 0,
        stats: dict[str, Any] | None = None,
    ) -> None:
        self._row_store = row_store
        self._indices = np.asarray(indices, dtype=np.int32)
        self._columns = columns
        self._mhc_objs = mhc_catalog_objs
        self._mhc_dicts = mhc_catalog_dicts
        self._postprocess = postprocess
        self._enrich_mhc_fn = enrich_mhc_fn
        self.total_in_shard = int(total_in_shard)
        self.stats = dict(stats or {})

    @classmethod
    def from_parquet(
        cls,
        path: str | Path,
        *,
        split: str | None = "train",
        min_peptide_len: int = 5,
        max_rows: int | None = None,
        rng: random.Random | None = None,
        enrich_mhc_fn: Callable[[MHCInput], MHCInput] | None = None,
        postprocess: Callable[[Observation], Observation] | None = None,
    ) -> ArrowObservationPool:
        """Stream-load a Presto observation Parquet shard into compact ZSTD blocks + Arrow meta.

        Never materializes the full uncompressed ``row_json`` column in RAM (which can exceed
        23 GB on multi-million-row MS elution shards): summary columns are read and filtered in
        C++ first, then ``row_json`` is streamed one Parquet row group at a time and packed into
        32-row ZSTD blocks (~20-80x smaller than raw Arrow, ~100x smaller than Python objects).
        """
        import pyarrow as pa
        import pyarrow.compute as _pc_mod
        import pyarrow.parquet as pq

        pc: Any = _pc_mod
        path = Path(path)
        pf = pq.ParquetFile(path)
        schema_meta = {**(pf.metadata.metadata or {}), **(pf.schema_arrow.metadata or {})}
        avail = set(pf.schema_arrow.names)
        if "row_json" not in avail:
            raise ValueError(f"Parquet shard missing required row_json column: {path}")
        meta_cols = [c for c in _SUMMARY_COLS if c in avail and c != "row_json"]
        n_tot = int(pf.metadata.num_rows)

        # Build deduplicated 4-domain MHC catalog ONCE per shard (shared across all rows)
        mhc_dicts: list[dict[str, Any]] | None = None
        mhc_objs: tuple[MHCInput, ...] | None = None
        if PARQUET_MHC_CATALOG_KEY in schema_meta:
            raw_cat = _loads_json(schema_meta[PARQUET_MHC_CATALOG_KEY])["mhc"]
            mhc_dicts = raw_cat
            built: list[MHCInput] = []
            for entry in raw_cat:
                m_obj = MHCInput(**entry)
                if enrich_mhc_fn is not None:
                    m_obj = enrich_mhc_fn(m_obj)
                built.append(m_obj)
            mhc_objs = tuple(built)

        # Pass 1: read ONLY lightweight summary columns (zero row_json decompression!)
        tbl_meta = (
            pf.read(columns=meta_cols, use_threads=True).combine_chunks() if meta_cols else None
        )
        need_json_filter = (split is not None and "split" not in avail) or (
            min_peptide_len > 0 and "peptide_len" not in avail
        )
        if tbl_meta is not None and not need_json_filter:
            mask = pa.array(np.ones(n_tot, dtype=bool))
            if split is not None and "split" in avail:
                mask = pc.and_(mask, pc.equal(tbl_meta["split"], split))
            if min_peptide_len > 0 and "peptide_len" in avail:
                mask = pc.and_(
                    mask, pc.greater_equal(tbl_meta["peptide_len"], int(min_peptide_len))
                )
            mask = pc.fill_null(mask, False)
            valid_mask_np = mask.to_numpy(zero_copy_only=False).astype(bool, copy=False)
            valid_idxs = np.flatnonzero(valid_mask_np).astype(np.int32)
        else:
            # Rare legacy fallback without split/peptide_len summary columns: stream row groups
            kept_list: list[int] = []
            rg_off = 0
            for rg_i in range(pf.num_row_groups):
                rg_rj = pf.read_row_group(rg_i, columns=["row_json"], use_threads=True)["row_json"]
                for loc_i, raw_s in enumerate(rg_rj.to_pylist()):
                    d = _loads_json(raw_s)
                    if split is not None and d.get("split") != split:
                        continue
                    if min_peptide_len > 0 and len(str(d.get("peptide") or "")) < min_peptide_len:
                        continue
                    kept_list.append(rg_off + loc_i)
                rg_off += len(rg_rj)
                del rg_rj
            valid_idxs = np.asarray(kept_list, dtype=np.int32)

        if max_rows is not None and valid_idxs.size > int(max_rows):
            if rng is not None:
                chosen = rng.sample(range(int(valid_idxs.size)), int(max_rows))
                chosen.sort()
                valid_idxs = valid_idxs[np.asarray(chosen, dtype=np.int64)]
            else:
                step = np.linspace(0, valid_idxs.size - 1, int(max_rows), dtype=np.int64)
                valid_idxs = valid_idxs[step]

        # Compact lightweight summary columns to retained rows only
        n_kept = int(valid_idxs.size)
        cols_map: dict[str, Any] = {}
        if tbl_meta is not None:
            if n_kept < n_tot:
                tbl_meta = tbl_meta.take(pa.array(valid_idxs, type=pa.int32())).combine_chunks()
            cols_map = {c: tbl_meta[c] for c in meta_cols}
            del tbl_meta

        # Pass 2: stream row_json ONE Parquet row group at a time into 32-row ZSTD blocks
        blocks: list[bytes] = []
        raw_sizes: list[int] = []
        pending: list[bytes] = []
        bsz = _ZstdRowStore.BLOCK_SIZE

        def _flush_block() -> None:
            if not pending:
                return
            joined = b"\x00".join(pending)
            raw_sizes.append(len(joined))
            blocks.append(pa.compress(joined, codec="zstd", asbytes=True))
            pending.clear()

        if n_kept > 0:
            rg_start = 0
            pos_cursor = 0
            for rg_i in range(pf.num_row_groups):
                rg_len = int(pf.metadata.row_group(rg_i).num_rows)
                rg_end = rg_start + rg_len
                if pos_cursor >= n_kept or int(valid_idxs[pos_cursor]) >= rg_end:
                    rg_start = rg_end
                    continue
                end_cursor = int(np.searchsorted(valid_idxs, rg_end, side="left"))
                local_offs = valid_idxs[pos_cursor:end_cursor] - rg_start
                rg_col = pf.read_row_group(rg_i, columns=["row_json"], use_threads=True)["row_json"]
                if local_offs.size < rg_len:
                    rg_col = rg_col.take(pa.array(local_offs, type=pa.int32()))
                for s in rg_col.to_pylist():
                    pending.append(s.encode("utf-8") if isinstance(s, str) else bytes(s))
                    if len(pending) == bsz:
                        _flush_block()
                del rg_col
                pos_cursor = end_cursor
                rg_start = rg_end
            _flush_block()

        pa.default_memory_pool().release_unused()
        row_store = _ZstdRowStore(blocks, np.asarray(raw_sizes, dtype=np.int32), n_kept)
        local_idxs = np.arange(n_kept, dtype=np.int32)

        ep_counts: dict[str, int] = {}
        if "endpoint" in cols_map and n_kept > 0:
            vc = pc.value_counts(cols_map["endpoint"])
            for item in vc.to_pylist():
                if item["values"] is not None:
                    ep_counts[str(item["values"])] = int(item["counts"])
        mhc_rows = 0
        if "n_alleles" in cols_map and n_kept > 0:
            mhc_rows = int(pc.sum(pc.greater(cols_map["n_alleles"], 0)).as_py() or 0)
        stalk_rows = (
            mhc_rows
            if (mhc_objs is not None and any(m.stalk1 or m.stalk2 for m in mhc_objs))
            else 0
        )
        stats = {
            "total_in_shard": n_tot,
            "sampled": n_kept,
            "loaded_train": n_kept,
            "skipped_non_train": max(0, n_tot - n_kept),
            "endpoints": ep_counts,
            "mhc_rows": mhc_rows,
            "rows_with_4domain_stalks": stalk_rows,
            "zstd_row_store_mb": round(row_store.compressed_bytes() / 1e6, 2),
        }
        return cls(
            row_store=row_store,
            indices=local_idxs,
            columns=cols_map,
            mhc_catalog_objs=mhc_objs,
            mhc_catalog_dicts=mhc_dicts,
            postprocess=postprocess,
            enrich_mhc_fn=enrich_mhc_fn,
            total_in_shard=n_tot,
            stats=stats,
        )

    @classmethod
    def from_parquet_train_val(
        cls,
        path: str | Path,
        *,
        min_peptide_len: int = 5,
        max_train: int | None = None,
        max_val: int | None = None,
        rng: random.Random | None = None,
        enrich_mhc_fn: Callable[[MHCInput], MHCInput] | None = None,
        postprocess: Callable[[Observation], Observation] | None = None,
    ) -> tuple[ArrowObservationPool, list[Observation]]:
        """Load train split as a lazy ``ArrowObservationPool`` and validation split as a list."""
        train_pool = cls.from_parquet(
            path,
            split="train",
            min_peptide_len=min_peptide_len,
            max_rows=max_train,
            rng=rng,
            enrich_mhc_fn=enrich_mhc_fn,
            postprocess=postprocess,
        )
        val_pool = cls.from_parquet(
            path,
            split="validation",
            min_peptide_len=min_peptide_len,
            max_rows=max_val,
            rng=rng,
            enrich_mhc_fn=enrich_mhc_fn,
            postprocess=postprocess,
        )
        val_rows = list(val_pool)
        return train_pool, val_rows

    def _materialize_dict(self, d: dict[str, Any]) -> Observation:
        if self._mhc_objs is not None and "mhc_ids" in d:
            mids = d.pop("mhc_ids")
            prebuilt = tuple(self._mhc_objs[int(mid)] for mid in mids)
            obs = _observation_from_dict_fast(d, prebuilt_mhc=prebuilt, validate=False)
        else:
            if self._mhc_dicts is not None:
                d = _inflate_parquet_row(d, self._mhc_dicts)
            obs = _observation_from_dict_fast(d, prebuilt_mhc=None, validate=False)
            if self._enrich_mhc_fn is not None and obs.mhc:
                obs = replace(obs, mhc=tuple(self._enrich_mhc_fn(m) for m in obs.mhc))
        if self._postprocess is not None:
            obs = self._postprocess(obs)
        return obs

    def materialize_raw(self, raw_idx: int) -> Observation:
        """Inflate a single row index sharing cached 4-domain MHCs."""
        return self._materialize_dict(self._row_store.get_dict(int(raw_idx)))

    def materialize_many(self, raw_indices: Sequence[int] | np.ndarray) -> list[Observation]:
        """Inflate a sequence of raw indices (decompressing contiguous blocks once)."""
        return [self._materialize_dict(d) for _, d in self._row_store.iter_dicts(raw_indices)]

    def materialize_many_sorted(self, raw_indices: Sequence[int] | np.ndarray) -> list[Observation]:
        """Inflate raw indices in sorted block/table order, restoring caller order."""
        arr = np.asarray(raw_indices, dtype=np.int64)
        n = int(arr.size)
        if n == 0:
            return []
        if n == 1:
            return [self.materialize_raw(int(arr[0]))]
        order = np.argsort(arr, kind="mergesort")
        sorted_raw = arr[order]
        out: list[Observation | None] = [None] * n
        for pos, (_, row_d) in enumerate(self._row_store.iter_dicts(sorted_raw)):
            out[int(order[pos])] = self._materialize_dict(row_d)
        return [o for o in out if o is not None]

    def materialize_indices(self, local_indices: Sequence[int] | np.ndarray) -> list[Observation]:
        """Inflate local pool indices using block-sorted ZSTD decompression."""
        arr = np.asarray(local_indices, dtype=np.int64)
        if arr.size == 0:
            return []
        return self.materialize_many_sorted(self._indices[arr])

    def __len__(self) -> int:
        return int(self._indices.size)

    @overload
    def __getitem__(self, item: int) -> Observation: ...

    @overload
    def __getitem__(self, item: slice) -> list[Observation]: ...

    def __getitem__(self, item: int | slice) -> Observation | list[Observation]:
        if isinstance(item, slice):
            return self.materialize_many(self._indices[item])
        return self.materialize_raw(int(self._indices[int(item)]))

    def __iter__(self) -> Iterator[Observation]:
        for _, row_d in self._row_store.iter_dicts(self._indices):
            yield self._materialize_dict(row_d)

    def view(self, sub_indices: np.ndarray | Sequence[int]) -> ArrowPoolView:
        """Create a zero-copy ``Sequence[Observation]`` view over selected local indices."""
        arr = np.asarray(sub_indices, dtype=np.int32)
        return ArrowPoolView(self, self._indices[arr])

    def filter_view(self, mask: np.ndarray) -> ArrowPoolView:
        """Return a zero-copy view matching a boolean mask over ``self``."""
        return ArrowPoolView(self, self._indices[np.asarray(mask, dtype=bool)])

    def column_numpy(self, name: str, *, dtype: Any = None) -> np.ndarray:
        """Return a numeric column as a contiguous NumPy array (zero JSON parsing)."""
        arr = self._columns[name].to_numpy(zero_copy_only=False)
        if dtype is not None:
            return np.asarray(arr, dtype=dtype)
        return arr

    def has_column(self, name: str) -> bool:
        """Return True if ``name`` is available directly as a columnar Arrow array."""
        if name in self._columns:
            return True
        tbl = getattr(self._row_store, "_table", None)
        return tbl is not None and name in tbl.schema.names

    def column_pylist(self, name: str) -> list[Any]:
        """Return a columnar Arrow array as a Python list without materializing Observations."""
        if name in self._columns:
            return self._columns[name].to_pylist()
        tbl = getattr(self._row_store, "_table", None)
        if tbl is not None and name in tbl.schema.names:
            import pyarrow as pa

            col = tbl[name]
            n_idx = int(self._indices.size)
            if n_idx == int(tbl.num_rows) and (
                n_idx == 0
                or (
                    int(self._indices[0]) == 0
                    and int(self._indices[-1]) == n_idx - 1
                    and bool(np.all(np.diff(self._indices) == 1))
                )
            ):
                return col.to_pylist()
            return col.take(pa.array(self._indices, type=pa.int32())).to_pylist()
        raise KeyError(f"Column {name!r} not found in ArrowObservationPool")

    def unique_mhc_catalog(self) -> list[MHCInput]:
        """Return unique pre-built 4-domain ``MHCInput`` objects in O(1) without scanning rows."""
        if self._mhc_objs is not None:
            return list(self._mhc_objs)
        seen: dict[tuple[str, str], MHCInput] = {}
        for i in self._indices[: min(20_000, self._indices.size)].tolist():
            obs = self.materialize_raw(int(i))
            for m in obs.mhc:
                k = (m.groove1, m.groove2)
                if k not in seen:
                    seen[k] = m
        return list(seen.values())

    def extract_positive_pair_keys(
        self, endpoints: frozenset[str]
    ) -> set[tuple[str, str, str, str]]:
        """Extract positive ``(il_key(peptide), cls, g1, g2)`` exclusion keys (0 Obj bloat).

        Matches ``training.causal_negatives._pair_key`` bit-for-bit.
        """
        out: set[tuple[str, str, str, str]] = set()
        if self._indices.size == 0:
            return out
        has_ep = "endpoint" in self._columns
        has_val = "value" in self._columns
        has_pep = "peptide" in self._columns
        eps = self._columns["endpoint"].to_pylist() if has_ep else None
        vals = self._columns["value"].to_numpy(zero_copy_only=False) if has_val else None
        peps = self._columns["peptide"].to_pylist() if has_pep else None
        mhc_keys: tuple[tuple[str, str, str], ...] | None = None
        if self._mhc_objs is not None:
            mhc_keys = tuple(
                (str(m.class_override or m.mhc_class or "I").upper(), m.groove1, m.groove2)
                for m in self._mhc_objs
            )
        # Filter strictly via native Arrow columns first so untouched blocks are never decompressed
        cand_positions: list[int] = []
        for pos in self._indices.tolist():
            if eps is not None and eps[pos] not in endpoints:
                continue
            if vals is not None:
                v = vals[pos]
                if v is None or not math.isfinite(float(v)) or float(v) < 0.5:
                    continue
            cand_positions.append(pos)
        # Fast zero-JSON path for native columnar Arrow stores (Hitlist 4-table export!)
        if (
            isinstance(self._row_store, _ColumnarArrowRowStore)
            and self._row_store.has_columnar_mhc_ids
            and mhc_keys is not None
            and peps is not None
        ):
            splits = self._columns["split"].to_pylist() if "split" in self._columns else None
            slot_lists = self._row_store.mhc_slot_ids_column()
            for pos in cand_positions:
                if splits is not None and splits[pos] != "train":
                    continue
                ik = il_key(str(peps[pos] or ""))
                for mid in slot_lists[pos]:
                    cls_k, g1, g2 = mhc_keys[int(mid)]
                    out.add((ik, cls_k, g1, g2))
            return out
        for pos, d in self._row_store.iter_dicts(cand_positions):
            if d.get("split") != "train":
                continue
            if eps is None and d.get("endpoint") not in endpoints:
                continue
            if vals is None:
                rv = d.get("value")
                if rv is None or float(rv) < 0.5:
                    continue
            pep = peps[pos] if peps is not None else str(d.get("peptide") or "")
            ik = il_key(pep)
            if mhc_keys is not None and "mhc_ids" in d:
                for mid in d["mhc_ids"]:
                    cls_k, g1, g2 = mhc_keys[int(mid)]
                    out.add((ik, cls_k, g1, g2))
            else:
                for m_d in d.get("mhc") or ():
                    cls_k = str(m_d.get("class_override") or m_d.get("mhc_class") or "I").upper()
                    out.add((ik, cls_k, str(m_d["groove1"]), str(m_d["groove2"])))
        return out

    def group_views_by_key(
        self,
        key_fn: Callable[[int, dict[str, Any]], Any],
        *,
        indices: np.ndarray | None = None,
        min_bucket_size: int = 1,
    ) -> list[ArrowPoolView]:
        """Group row indices into ``ArrowPoolView`` buckets without retaining ``Observation``s."""
        target = self._indices if indices is None else np.asarray(indices, dtype=np.int32)
        by_k: dict[Any, list[int]] = {}
        for raw_i, d in self._row_store.iter_dicts(target):
            k = key_fn(raw_i, d)
            if k is not None:
                by_k.setdefault(k, []).append(raw_i)
        return [
            ArrowPoolView(self, np.asarray(v, dtype=np.int32))
            for v in by_k.values()
            if len(v) >= int(min_bucket_size)
        ]

    def group_views_by_columns(
        self,
        col_names: Sequence[str],
        *,
        indices: np.ndarray | None = None,
        min_bucket_size: int = 1,
    ) -> list[ArrowPoolView]:
        """Group rows strictly from native Arrow summary columns (0 JSON parsing!)."""
        target = self._indices if indices is None else np.asarray(indices, dtype=np.int32)
        cols_py = [self._columns[c].to_pylist() for c in col_names]
        by_k: dict[tuple[Any, ...], list[int]] = {}
        for raw_i in target.tolist():
            k = tuple(c[raw_i] for c in cols_py)
            by_k.setdefault(k, []).append(raw_i)
        return [
            ArrowPoolView(self, np.asarray(v, dtype=np.int32))
            for v in by_k.values()
            if len(v) >= int(min_bucket_size)
        ]


class ArrowPoolView(Sequence[Observation]):
    """Zero-copy ``Sequence[Observation]`` view over a subset of an ``ArrowObservationPool``."""

    def __init__(self, pool: ArrowObservationPool, raw_indices: np.ndarray) -> None:
        self._pool = pool
        self._raw_indices = np.asarray(raw_indices, dtype=np.int32)

    def __len__(self) -> int:
        return int(self._raw_indices.size)

    @overload
    def __getitem__(self, item: int) -> Observation: ...

    @overload
    def __getitem__(self, item: slice) -> list[Observation]: ...

    def __getitem__(self, item: int | slice) -> Observation | list[Observation]:
        if isinstance(item, slice):
            return self._pool.materialize_many(self._raw_indices[item])
        return self._pool.materialize_raw(int(self._raw_indices[int(item)]))

    def __iter__(self) -> Iterator[Observation]:
        for _, d in self._pool._row_store.iter_dicts(self._raw_indices):
            yield self._pool._materialize_dict(d)

    def sample_list(self, rng: random.Random, k: int) -> list[Observation]:
        n = int(self._raw_indices.size)
        if n == 0 or k <= 0:
            return []
        if k >= n:
            return self._pool.materialize_many_sorted(self._raw_indices)
        chosen = rng.sample(range(n), k)
        return self._pool.materialize_many_sorted(self._raw_indices[chosen])

    def materialize_indices(self, local_indices: Sequence[int] | np.ndarray) -> list[Observation]:
        """Inflate local view indices using block-sorted ZSTD decompression."""
        arr = np.asarray(local_indices, dtype=np.int64)
        if arr.size == 0:
            return []
        return self._pool.materialize_many_sorted(self._raw_indices[arr])

    def first_column_value(self, col_name: str) -> Any:
        """Read a single summary-column value for the first element (zero JSON parsing)."""
        if self._raw_indices.size == 0:
            return None
        return self._pool._columns[col_name][int(self._raw_indices[0])].as_py()

    def has_column(self, name: str) -> bool:
        """Return True if ``name`` is available directly as a columnar Arrow array."""
        return self._pool.has_column(name)

    def column_pylist(self, name: str) -> list[Any]:
        """Return a columnar Arrow array sliced to this view's indices."""
        import pyarrow as pa

        if name in self._pool._columns:
            # _columns on ArrowObservationPool is aligned with _pool._indices; only safe when
            # identity-indexed, otherwise prefer the underlying row-store table directly.
            tbl = getattr(self._pool._row_store, "_table", None)
            if tbl is not None and name in tbl.schema.names:
                return tbl[name].take(pa.array(self._raw_indices, type=pa.int32())).to_pylist()
            return (
                self._pool._columns[name]
                .take(pa.array(self._raw_indices, type=pa.int32()))
                .to_pylist()
            )
        tbl = getattr(self._pool._row_store, "_table", None)
        if tbl is not None and name in tbl.schema.names:
            return tbl[name].take(pa.array(self._raw_indices, type=pa.int32())).to_pylist()
        raise KeyError(f"Column {name!r} not found in ArrowPoolView")


class ConcatPoolView(Sequence[Observation]):
    """Zero-copy concatenation of multiple ``Sequence[Observation]`` pools/views."""

    def __init__(self, parts: Sequence[Sequence[Observation]]) -> None:
        self._parts: tuple[Sequence[Observation], ...] = tuple(p for p in parts if len(p) > 0)
        offsets: list[int] = [0]
        tot = 0
        for p in self._parts:
            tot += len(p)
            offsets.append(tot)
        self._offsets = offsets
        self._total = tot

    def __len__(self) -> int:
        return self._total

    @overload
    def __getitem__(self, item: int) -> Observation: ...

    @overload
    def __getitem__(self, item: slice) -> list[Observation]: ...

    def __getitem__(self, item: int | slice) -> Observation | list[Observation]:
        if isinstance(item, slice):
            start, stop, step = item.indices(self._total)
            return [self[i] for i in range(start, stop, step)]
        idx = int(item)
        if idx < 0:
            idx += self._total
        if idx < 0 or idx >= self._total:
            raise IndexError(idx)
        lo, hi = 0, len(self._parts) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if self._offsets[mid] <= idx < self._offsets[mid + 1]:
                return self._parts[mid][idx - self._offsets[mid]]
            if idx < self._offsets[mid]:
                hi = mid - 1
            else:
                lo = mid + 1
        raise IndexError(idx)


def count_pool_endpoints(pool: ArrowObservationPool) -> Counter[str]:
    """Return endpoint counts from Arrow summary metadata."""
    return Counter(pool.stats.get("endpoints") or {})


_Payload = TypeVar("_Payload")


class StepPrefetcher(Generic[_Payload]):
    """Bounded deterministic background CPU prefetcher overlapping sampling with GPU compute.

    Executes ``build_fn(step)`` strictly sequentially across ``steps`` on one daemon worker
    thread so PRNG streams and stateful CPU samplers stay 100% deterministic with synchronous
    execution while hiding CPU materialization, decoy sampling, and augmentation behind GPU work.
    """

    def __init__(
        self,
        steps: Iterable[int],
        build_fn: Callable[[int], _Payload],
        *,
        maxsize: int = 2,
        name: str = "presto-cpu-prefetch",
    ) -> None:
        self._steps = list(steps)
        self._build_fn = build_fn
        self._q: queue.Queue[_Payload | None] = queue.Queue(maxsize=max(1, int(maxsize)))
        self._stop = threading.Event()
        self._err: list[BaseException] = []
        self._name = name
        self._thread: threading.Thread | None = None

    def _worker(self) -> None:
        try:
            for step in self._steps:
                if self._stop.is_set():
                    break
                payload = self._build_fn(step)
                while not self._stop.is_set():
                    try:
                        self._q.put(payload, timeout=0.25)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:  # noqa: BLE001
            self._err.append(exc)
        finally:
            while True:
                try:
                    self._q.put(None, timeout=0.25)
                    break
                except queue.Full:
                    if self._stop.is_set():
                        break

    def __enter__(self) -> StepPrefetcher[_Payload]:
        self._thread = threading.Thread(target=self._worker, name=self._name, daemon=True)
        self._thread.start()
        return self

    def __iter__(self) -> Iterator[tuple[int, _Payload, float]]:
        for step in self._steps:
            t0 = time.monotonic()
            payload = self._q.get()
            wait_ms = (time.monotonic() - t0) * 1000.0
            if payload is None:
                if self._err:
                    raise self._err[0]
                raise RuntimeError(f"Prefetch worker stopped unexpectedly before step={step}")
            yield step, payload, wait_ms

    def __exit__(self, *_exc: Any) -> None:
        self._stop.set()
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        if self._thread is not None:
            self._thread.join(timeout=5.0)


def _row_mhc_bucket_key(d: dict[str, Any]) -> tuple[str, Any]:
    """Compact deterministic MHC key (exact catalog id or groove prefix) for diversity buckets."""
    mids = d.get("mhc_ids")
    if mids:
        if len(mids) == 1:
            return ("m", int(mids[0]))
        return ("p", tuple(sorted(int(x) for x in mids)))
    mhcs = d.get("mhc") or ()
    if not mhcs:
        return ("none", 0)
    if len(mhcs) == 1:
        m0 = mhcs[0]
        return ("m", (str(m0.get("groove1") or "")[:32], str(m0.get("groove2") or "")[:32]))
    return (
        "p",
        tuple(
            sorted(
                (str(m.get("groove1") or "")[:16], str(m.get("groove2") or "")[:16]) for m in mhcs
            )
        ),
    )


_T = TypeVar("_T")


class CyclicDeckRegistry:
    """Zero-bloat per-pool cyclic without-replacement epoch-deck sampler.

    Maintains one shuffled ``np.int32`` index permutation + cursor per registered sequence
    (``~4 bytes/row``), guaranteeing **100.0% unique row coverage before any repeat** while
    reshuffling cleanly at every epoch wrap and tracking exact per-pool pass/coverage stats.
    """

    def __init__(self, *, seed: int = 42) -> None:
        self._np_rng = np.random.default_rng(int(seed))
        self._decks: dict[int, tuple[Sequence[Any], np.ndarray, int, int, str]] = {}
        self._restored_by_tag: dict[str, tuple[np.ndarray, int, int]] = {}

    def draw_indices(
        self,
        seq: Sequence[Any],
        k: int,
        *,
        name: str = "",
    ) -> np.ndarray:
        """Draw ``k`` cyclic without-replacement local indices from ``seq``."""
        n = len(seq)
        k_req = int(k)
        if n == 0 or k_req <= 0:
            return np.zeros((0,), dtype=np.int32)
        key = id(seq)
        entry = self._decks.get(key)
        if entry is None or entry[0] is not seq or len(entry[1]) != n:
            tag = name or f"pool_{len(self._decks)}"
            restored = self._restored_by_tag.get(tag)
            if restored is not None:
                if len(restored[0]) != n:
                    raise ValueError(f"Deck size mismatch for {tag}")
                del self._restored_by_tag[tag]
                perm, pos, total_draws = restored[0].copy(), int(restored[1]), int(restored[2])
            else:
                perm = np.arange(n, dtype=np.int32)
                self._np_rng.shuffle(perm)
                pos = 0
                total_draws = 0
        else:
            _, perm, pos, total_draws, tag = entry
            if name and tag.startswith("pool_"):
                tag = name

        chunks: list[np.ndarray] = []
        rem = k_req
        while rem > 0:
            avail = n - pos
            if avail <= 0:
                self._np_rng.shuffle(perm)
                pos = 0
                avail = n
            take = min(rem, avail)
            chunks.append(perm[pos : pos + take].copy())
            pos += take
            rem -= take
            total_draws += take
        self._decks[key] = (seq, perm, pos, total_draws, tag)
        return chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)

    def draw(
        self,
        seq: Sequence[_T],
        k: int,
        *,
        name: str = "",
    ) -> list[_T]:
        idxs = self.draw_indices(seq, k, name=name)
        if idxs.size == 0:
            return []
        mat_fn = getattr(seq, "materialize_indices", None)
        if callable(mat_fn):
            return list(mat_fn(idxs))
        return [seq[int(idx)] for idx in idxs.tolist()]

    def summary(self) -> dict[str, dict[str, float | int]]:
        """Return per-pool draw counts, completed epochs, and exact unique coverage %."""
        out: dict[str, dict[str, float | int]] = {}
        seen_tags: dict[str, int] = {}
        live = ((len(seq), draws, tag) for seq, _, _, draws, tag in self._decks.values())
        pending = ((len(p), draws, tag) for tag, (p, _, draws) in self._restored_by_tag.items())
        for n, draws, tag in (*live, *pending):
            if n <= 0:
                continue
            cnt = seen_tags.get(tag, 0)
            seen_tags[tag] = cnt + 1
            out_key = tag if cnt == 0 else f"{tag}#{cnt}"
            out[out_key] = {
                "pool_rows": n,
                "total_draws": draws,
                "epochs": round(float(draws) / float(n), 3),
                "unique_coverage_pct": round(min(100.0, 100.0 * float(draws) / float(n)), 2),
            }
        return out

    def state_dict(self) -> dict[str, Any]:
        """Serialize active deck permutations, cursors, and RNG state (#310)."""
        decks_by_tag: dict[str, dict[str, Any]] = {}
        for tag, (perm, pos, total_draws) in self._restored_by_tag.items():
            decks_by_tag[tag] = {
                "n": int(perm.size),
                "perm": perm.copy(),
                "pos": int(pos),
                "total_draws": int(total_draws),
            }
        for _, (_, perm, pos, total_draws, tag) in self._decks.items():
            if tag in decks_by_tag:
                raise ValueError(f"Duplicate sampler checkpoint key {tag!r}")
            decks_by_tag[tag] = {
                "n": int(perm.size),
                "perm": perm.copy(),
                "pos": int(pos),
                "total_draws": int(total_draws),
            }
        return {
            "np_rng_state": self._np_rng.bit_generator.state,
            "decks_by_tag": decks_by_tag,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore deck permutations, cursors, and RNG state (#310)."""
        rng = snapshot.generator(state)
        decks = state.get("decks_by_tag")
        if not isinstance(decks, dict):
            raise ValueError("Missing sampler decks")
        restored = {}
        for tag, d in decks.items():
            if not isinstance(tag, str) or not tag or not isinstance(d, dict):
                raise ValueError("Invalid sampler deck")
            if tag in {"w11_run_obs", "w11_run_lod", "w11_run_all", "elut_ii_curric"}:
                raise ValueError(
                    f"Ambiguous legacy deck {tag!r}, cannot recover individual cursors"
                )
            n = snapshot.count(d.get("n"))
            pos = snapshot.count(d.get("pos"))
            draws = snapshot.count(d.get("total_draws"))
            restored[tag] = (snapshot.permutation(d.get("perm"), n, pos, draws), pos, draws)
        self._np_rng = rng
        self._decks.clear()
        self._restored_by_tag = restored


class SqrtStratifiedSampler:
    """Zero-RAM power-law (default sqrt, ``power=0.5``) stratified sampler over ``ArrowPoolView``s.

    Precomputes cumulative weights once at startup so every step samples ``n_req`` diverse rows in
    ``O(n_req log B)`` without duplicating any ``Observation`` objects. When ``cyclic=True``,
    within-bucket draws use a per-bucket shuffled without-replacement epoch deck (100% unique
    coverage per bucket pass) while preserving exact power-law bucket selection probabilities.
    """

    def __init__(
        self,
        buckets: Sequence[Sequence[Observation]],
        *,
        power: float = 0.5,
        cyclic: bool = False,
        seed: int = 42,
        shared_seen_mask: np.ndarray | None = None,
    ) -> None:
        self._buckets: tuple[Sequence[Observation], ...] = tuple(b for b in buckets if len(b) > 0)
        self._power = float(power)
        self._cyclic = bool(cyclic)
        self._decks: CyclicDeckRegistry | None = (
            CyclicDeckRegistry(seed=seed) if self._cyclic else None
        )
        self._total_rows = sum(len(b) for b in self._buckets)
        self._bucket_draws: list[int] = [0] * len(self._buckets)
        self._seen_masks: list[np.ndarray | None] = [None] * len(self._buckets)
        self._seen_unique_counts: list[int] = [0] * len(self._buckets)
        self._shared_seen_mask: np.ndarray | None = shared_seen_mask
        weights = [float(len(b)) ** self._power for b in self._buckets]
        self._cum_weights: list[float] = list(accumulate(weights))
        self._bucket_ids: list[int] = list(range(len(self._buckets)))
        first_pool = getattr(self._buckets[0], "_pool", None) if self._buckets else None
        if first_pool is not None and all(
            isinstance(b, ArrowPoolView) and b._pool is first_pool for b in self._buckets
        ):
            self._shared_arrow_pool: ArrowObservationPool | None = first_pool
            self._shared_arrow_raw: tuple[np.ndarray, ...] = tuple(
                b._raw_indices for b in self._buckets if isinstance(b, ArrowPoolView)
            )
        else:
            self._shared_arrow_pool = None
            self._shared_arrow_raw = ()

    def __len__(self) -> int:
        return self._total_rows

    @property
    def num_buckets(self) -> int:
        return len(self._buckets)

    def _record_seen_bucket_indices(self, bi: int, idxs: np.ndarray) -> None:
        if self._cyclic or idxs.size == 0:
            return
        n = len(self._buckets[bi])
        if self._seen_unique_counts[bi] >= n:
            return
        mask = self._seen_masks[bi]
        if mask is None:
            mask = np.zeros(n, dtype=np.bool_)
            self._seen_masks[bi] = mask
        uniq_idx = np.unique(idxs)
        newly_seen = int(np.count_nonzero(~mask[uniq_idx]))
        if newly_seen > 0:
            mask[uniq_idx] = True
            self._seen_unique_counts[bi] += newly_seen
            if self._seen_unique_counts[bi] >= n:
                self._seen_masks[bi] = None

    def shared_unique_rows_seen(self) -> int | None:
        """Exact deduplicated distinct-row count across sibling samplers sharing a bitmask."""
        if self._shared_seen_mask is None:
            return None
        return int(np.count_nonzero(self._shared_seen_mask))

    def _draw_indices_from_bucket(self, bi: int, k: int, rng: random.Random) -> np.ndarray:
        b = self._buckets[bi]
        n = len(b)
        if n <= 0 or k <= 0:
            return np.zeros((0,), dtype=np.int32)
        if self._decks is not None:
            return self._decks.draw_indices(b, k, name=f"b_{bi}")
        if k <= n:
            out_idx = np.asarray(rng.sample(range(n), k), dtype=np.int32)
        else:
            out_idx = np.asarray([rng.randrange(n) for _ in range(k)], dtype=np.int32)
        self._record_seen_bucket_indices(bi, out_idx)
        return out_idx

    def _draw_from_bucket(self, bi: int, k: int, rng: random.Random) -> list[Observation]:
        b = self._buckets[bi]
        if self._decks is not None:
            return self._decks.draw(b, k, name=f"b_{bi}")
        idxs = self._draw_indices_from_bucket(bi, k, rng)
        return [b[int(i)] for i in idxs.tolist()]

    def _materialize_counts(self, counts: dict[int, int], rng: random.Random) -> list[Observation]:
        for bi, k in counts.items():
            self._bucket_draws[bi] += int(k)
        if self._shared_arrow_pool is not None:
            raw_chunks: list[np.ndarray] = []
            for bi, k in counts.items():
                idxs = self._draw_indices_from_bucket(bi, k, rng)
                if idxs.size > 0:
                    raw_chunks.append(self._shared_arrow_raw[bi][idxs])
            if not raw_chunks:
                return []
            all_raw = raw_chunks[0] if len(raw_chunks) == 1 else np.concatenate(raw_chunks, axis=0)
            if self._shared_seen_mask is not None and all_raw.size > 0:
                self._shared_seen_mask[all_raw] = True
            return self._shared_arrow_pool.materialize_many_sorted(all_raw)
        out: list[Observation] = []
        for bi, k in counts.items():
            out.extend(self._draw_from_bucket(bi, k, rng))
        return out

    def sample(self, rng: random.Random, n_req: int) -> list[Observation]:
        if not self._buckets or n_req <= 0:
            return []
        chosen_bi = rng.choices(self._bucket_ids, cum_weights=self._cum_weights, k=int(n_req))
        counts: dict[int, int] = {}
        for bi in chosen_bi:
            counts[bi] = counts.get(bi, 0) + 1
        return self._materialize_counts(counts, rng)

    def state_dict(self) -> dict[str, Any]:
        """Serialize stratified bucket decks and coverage masks (#310)."""
        return {
            "bucket_sizes": [len(b) for b in self._buckets],
            "cyclic": bool(self._cyclic),
            "decks": self._decks.state_dict() if self._decks is not None else None,
            "bucket_draws": list(self._bucket_draws),
            "seen_masks": [None if m is None else m.copy() for m in self._seen_masks],
            "seen_unique_counts": list(self._seen_unique_counts),
            "shared_seen_mask": (
                None if self._shared_seen_mask is None else self._shared_seen_mask.copy()
            ),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore stratified bucket decks and coverage masks (#310)."""
        sizes = [len(b) for b in self._buckets]
        if [snapshot.count(x) for x in snapshot.vector(state, "bucket_sizes", len(sizes))] != sizes:
            raise ValueError("SqrtStratifiedSampler bucket size mismatch on resume")
        if state.get("cyclic") is not self._cyclic:
            raise ValueError("Sampler cyclic mode mismatch")
        draws, unique, masks = snapshot.coverage(state, sizes, self._cyclic, "bucket_draws")
        shared = state.get("shared_seen_mask")
        if self._shared_seen_mask is not None:
            shared = snapshot.mask(shared, len(self._shared_seen_mask))
        elif shared is not None:
            raise ValueError("Unexpected shared sampler mask")
        decks = state.get("decks")
        if self._cyclic:
            if not isinstance(decks, dict):
                raise ValueError("Missing cyclic bucket decks")
            registry = CyclicDeckRegistry()
            registry.load_state_dict(decks)
            expected = {f"b_{i}": (n, draws[i]) for i, n in enumerate(sizes) if draws[i]}
            if {
                k: (v["pool_rows"], v["total_draws"]) for k, v in registry.summary().items()
            } != expected:
                raise ValueError("Inconsistent cyclic bucket draws")
            self._decks = registry
        elif decks is not None:
            raise ValueError("Unexpected cyclic bucket decks")
        self._bucket_draws, self._seen_unique_counts, self._seen_masks = draws, unique, masks
        if self._shared_seen_mask is not None:
            self._shared_seen_mask[:] = shared

    def sample_blocks(
        self, rng: random.Random, n_req: int, *, block_size: int = 4
    ) -> list[Observation]:
        """Draw ``n_req`` rows in exogenous allele blocks (guarantees dense within-allele pairs).

        Draws ``ceil(n_req / block_size)`` buckets using the exact power-law exogenous weights and
        samples up to ``block_size`` random rows from each bucket, preserving each bucket's exact
        empirical target/censoring distribution while ensuring within-allele ranking fires cleanly.
        """
        if not self._buckets or n_req <= 0:
            return []
        bsz = max(1, int(block_size))
        if bsz <= 1:
            return self.sample(rng, n_req)
        n_blocks = max(1, (int(n_req) + bsz - 1) // bsz)
        chosen_bi = rng.choices(self._bucket_ids, cum_weights=self._cum_weights, k=n_blocks)
        counts: dict[int, int] = {}
        rem = int(n_req)
        for bi in chosen_bi:
            take = min(bsz, rem)
            if take <= 0:
                break
            counts[bi] = counts.get(bi, 0) + take
            rem -= take
        return self._materialize_counts(counts, rng)

    def coverage_telemetry(self) -> dict[str, float | int]:
        """Return exact per-bucket epoch and distinct unique-row coverage telemetry."""
        total_draws = int(sum(self._bucket_draws))
        if self._total_rows <= 0 or not self._buckets:
            return {
                "total_rows": 0,
                "num_strata": 0,
                "total_draws": 0,
                "unique_rows_seen": 0,
                "overall_epochs": 0.0,
                "unique_coverage_pct": 0.0,
                "min_stratum_epochs": 0.0,
                "median_stratum_epochs": 0.0,
                "max_stratum_epochs": 0.0,
            }
        sizes = [len(b) for b in self._buckets]
        epochs = sorted(float(d) / float(n) for d, n in zip(self._bucket_draws, sizes) if n > 0)
        if self._cyclic:
            unique_seen = sum(min(d, n) for d, n in zip(self._bucket_draws, sizes))
        else:
            unique_seen = sum(self._seen_unique_counts)
        mid = len(epochs) // 2
        med_ep = epochs[mid] if len(epochs) % 2 == 1 else 0.5 * (epochs[mid - 1] + epochs[mid])
        return {
            "total_rows": int(self._total_rows),
            "num_strata": int(len(self._buckets)),
            "total_draws": total_draws,
            "unique_rows_seen": int(unique_seen),
            "overall_epochs": round(float(total_draws) / float(self._total_rows), 4),
            "unique_coverage_pct": round(100.0 * float(unique_seen) / float(self._total_rows), 2),
            "min_stratum_epochs": round(epochs[0], 4),
            "median_stratum_epochs": round(med_ep, 4),
            "max_stratum_epochs": round(epochs[-1], 4),
        }


def build_binding_diversity_samplers(
    bind_pool: ArrowObservationPool,
    *,
    quant_endpoints: frozenset[str],
    power: float = 0.5,
    quant_power: float | None = None,
    exogenous_only: bool = True,
    cyclic: bool = False,
    seed: int = 42,
) -> tuple[SqrtStratifiedSampler, SqrtStratifiedSampler]:
    """Single-pass zero-RAM diversity samplers for ``aff_quant`` and ``aff_qual``.

    - ``exogenous_only=True`` (default, calibration-safe): buckets strictly on exogenous
      conditioning strata — ``(mhc_key, endpoint)`` for ``aff_quant`` and ``mhc_key`` for
      ``aff_qual`` — boosting rare alleles and non-human species while preserving each
      allele's exact empirical exact-vs-censored (``=`` vs ``>``), detector, and
      positive-binder prevalence.
    - ``exogenous_only=False`` (legacy ``F4``/``F6`` behavior): buckets by
      ``(mhc_key, endpoint, detector, is_exact)`` and ``(mhc_key, detector, is_pos)``.
    """
    eps = bind_pool.column_pylist("endpoint") if "endpoint" in bind_pool._columns else None
    quals = bind_pool.column_pylist("qualifier") if "qualifier" in bind_pool._columns else None
    vals = (
        bind_pool.column_numpy("value", dtype=np.float64) if "value" in bind_pool._columns else None
    )
    quant_by_k: dict[Any, list[int]] = {}
    qual_by_k: dict[Any, list[int]] = {}
    if (
        exogenous_only
        and eps is not None
        and isinstance(bind_pool._row_store, _ColumnarArrowRowStore)
    ):
        for raw_i, mk in bind_pool._row_store.iter_mhc_bucket_keys(bind_pool._indices):
            ep = str(eps[raw_i])
            if ep in quant_endpoints:
                quant_by_k.setdefault((mk, ep), []).append(raw_i)
            elif ep == "qualitative_binding":
                qual_by_k.setdefault(mk, []).append(raw_i)
    else:
        for raw_i, d in bind_pool._row_store.iter_dicts(bind_pool._indices):
            ep = str(eps[raw_i]) if eps is not None else None
            if ep is not None and ep not in quant_endpoints and ep != "qualitative_binding":
                continue
            if ep is None:
                ep = str(d.get("endpoint") or "")
            if ep not in quant_endpoints and ep != "qualitative_binding":
                continue
            mk = _row_mhc_bucket_key(d)
            if exogenous_only:
                if ep in quant_endpoints:
                    quant_by_k.setdefault((mk, ep), []).append(raw_i)
                else:
                    qual_by_k.setdefault(mk, []).append(raw_i)
            else:
                det = str((d.get("assay_method") or {}).get("detector") or "unknown").lower()
                if ep in quant_endpoints:
                    q_str = (
                        str(quals[raw_i]) if quals is not None else str(d.get("qualifier") or "=")
                    )
                    is_exact = 1 if q_str == "=" else 0
                    quant_by_k.setdefault((mk, ep, det, is_exact), []).append(raw_i)
                else:
                    v = float(vals[raw_i]) if vals is not None else float(d.get("value") or 0.0)
                    is_pos = 1 if (math.isfinite(v) and v >= 0.5) else 0
                    qual_by_k.setdefault((mk, det, is_pos), []).append(raw_i)
    quant_views = [
        ArrowPoolView(bind_pool, np.asarray(v, dtype=np.int32)) for v in quant_by_k.values()
    ]
    qual_views = [
        ArrowPoolView(bind_pool, np.asarray(v, dtype=np.int32)) for v in qual_by_k.values()
    ]
    return (
        SqrtStratifiedSampler(
            quant_views,
            power=float(power if quant_power is None else quant_power),
            cyclic=cyclic,
            seed=seed,
        ),
        SqrtStratifiedSampler(qual_views, power=power, cyclic=cyclic, seed=seed + 1),
    )


def build_elut_i_diversity_samplers(
    elut_i_pool: ArrowObservationPool,
    *,
    power: float = 0.5,
    exogenous_only: bool = True,
    cyclic: bool = False,
    seed: int = 42,
) -> tuple[SqrtStratifiedSampler, SqrtStratifiedSampler]:
    """Single-pass zero-RAM ``(mono, multi)`` diversity samplers for Class I elution.

    Separates monoallelic vs multi-allelic MS so combinatorial human 6-allele cell lines cannot
    crowd out monoallelic alleles or non-human species.
    - ``exogenous_only=True`` (default, length-safe): buckets strictly by ``mhc_key`` so each
      allele's true 8/9/10/11+mer ligand length distribution is preserved without distortion.
    - ``exogenous_only=False`` (legacy ``F4``/``F6`` behavior): buckets by ``(mhc_key, len_bin)``.
    """
    lens = (
        elut_i_pool.column_numpy("peptide_len", dtype=np.int32)
        if (not exogenous_only and "peptide_len" in elut_i_pool._columns)
        else None
    )
    mono_by_k: dict[Any, list[int]] = {}
    multi_by_k: dict[Any, list[int]] = {}
    if (exogenous_only or lens is not None) and isinstance(
        elut_i_pool._row_store, _ColumnarArrowRowStore
    ):
        for raw_i, mk in elut_i_pool._row_store.iter_mhc_bucket_keys(elut_i_pool._indices):
            if exogenous_only:
                k: Any = mk
            else:
                assert lens is not None
                plen = int(lens[raw_i])
                lbin = "8" if plen <= 8 else ("9" if plen == 9 else ("10" if plen == 10 else "11p"))
                k = (mk, lbin)
            if mk[0] == "m":
                mono_by_k.setdefault(k, []).append(raw_i)
            else:
                multi_by_k.setdefault(k, []).append(raw_i)
    else:
        for raw_i, d in elut_i_pool._row_store.iter_dicts(elut_i_pool._indices):
            mk = _row_mhc_bucket_key(d)
            if exogenous_only:
                k = mk
            else:
                plen = int(lens[raw_i]) if lens is not None else len(str(d.get("peptide") or ""))
                lbin = "8" if plen <= 8 else ("9" if plen == 9 else ("10" if plen == 10 else "11p"))
                k = (mk, lbin)
            if mk[0] == "m":
                mono_by_k.setdefault(k, []).append(raw_i)
            else:
                multi_by_k.setdefault(k, []).append(raw_i)
    mono_views = [
        ArrowPoolView(elut_i_pool, np.asarray(v, dtype=np.int32)) for v in mono_by_k.values()
    ]
    multi_views = [
        ArrowPoolView(elut_i_pool, np.asarray(v, dtype=np.int32)) for v in multi_by_k.values()
    ]
    return (
        SqrtStratifiedSampler(mono_views, power=power, cyclic=cyclic, seed=seed),
        SqrtStratifiedSampler(multi_views, power=power, cyclic=cyclic, seed=seed + 1),
    )


def build_elut_ii_diversity_samplers(
    elut_ii_pool: ArrowObservationPool,
    *,
    power: float = 0.5,
    cyclic: bool = False,
    seed: int = 42,
) -> dict[str, SqrtStratifiedSampler]:
    """Single-pass zero-RAM diversity samplers for Class II elution preserving length/mono views.

    Returns ``{"mono_short", "mono_long", "mono_any", "all_short", "all_long", "all_any"}`` keyed
    by ``mhc_key`` so existing monoallelic warmup (80% -> 50%) and short-length (11-14mer vs
    >=15mer) curricula remain exact while boosting rare DQ/DP/DRB3/4/5 and non-human alleles.
    """
    lens = (
        elut_ii_pool.column_numpy("peptide_len", dtype=np.int32)
        if "peptide_len" in elut_ii_pool._columns
        else None
    )
    nals = (
        elut_ii_pool.column_numpy("n_alleles", dtype=np.int32)
        if "n_alleles" in elut_ii_pool._columns
        else None
    )
    maps: dict[str, dict[Any, list[int]]] = {
        "mono_short": {},
        "mono_long": {},
        "mono_any": {},
        "all_short": {},
        "all_long": {},
        "all_any": {},
    }
    if (
        lens is not None
        and nals is not None
        and isinstance(elut_ii_pool._row_store, _ColumnarArrowRowStore)
    ):
        for raw_i, mk in elut_ii_pool._row_store.iter_mhc_bucket_keys(elut_ii_pool._indices):
            plen = int(lens[raw_i])
            is_mono = int(nals[raw_i]) == 1
            is_short = plen <= 14
            is_long = plen >= 15
            maps["all_any"].setdefault(mk, []).append(raw_i)
            if is_short:
                maps["all_short"].setdefault(mk, []).append(raw_i)
            elif is_long:
                maps["all_long"].setdefault(mk, []).append(raw_i)
            if is_mono:
                maps["mono_any"].setdefault(mk, []).append(raw_i)
                if is_short:
                    maps["mono_short"].setdefault(mk, []).append(raw_i)
                elif is_long:
                    maps["mono_long"].setdefault(mk, []).append(raw_i)
    else:
        for raw_i, d in elut_ii_pool._row_store.iter_dicts(elut_ii_pool._indices):
            mk = _row_mhc_bucket_key(d)
            plen = int(lens[raw_i]) if lens is not None else len(str(d.get("peptide") or ""))
            is_mono = (int(nals[raw_i]) == 1) if nals is not None else (mk[0] == "m")
            is_short = plen <= 14
            is_long = plen >= 15
            maps["all_any"].setdefault(mk, []).append(raw_i)
            if is_short:
                maps["all_short"].setdefault(mk, []).append(raw_i)
            elif is_long:
                maps["all_long"].setdefault(mk, []).append(raw_i)
            if is_mono:
                maps["mono_any"].setdefault(mk, []).append(raw_i)
                if is_short:
                    maps["mono_short"].setdefault(mk, []).append(raw_i)
                elif is_long:
                    maps["mono_long"].setdefault(mk, []).append(raw_i)
    max_raw = max((max(v) for m in maps.values() for v in m.values() if v), default=-1) + 1
    shared_seen_mask = np.zeros(max_raw, dtype=np.bool_) if max_raw > 0 else None
    return {
        name: SqrtStratifiedSampler(
            [ArrowPoolView(elut_ii_pool, np.asarray(v, dtype=np.int32)) for v in m.values()],
            power=power,
            cyclic=cyclic,
            seed=seed + i,
            shared_seen_mask=shared_seen_mask,
        )
        for i, (name, m) in enumerate(maps.items())
    }


def sample_class2_curriculum_stratified(
    sampler_short: SqrtStratifiedSampler,
    sampler_long: SqrtStratifiedSampler,
    k: int,
    rng: random.Random,
    *,
    step: int,
    warmup_steps: int,
    start_short_frac: float = 0.65,
) -> list[Observation]:
    """Stratified drop-in equivalent of ``sample_class2_curriculum`` matching length ratios."""
    n_short, n_long = curriculum_counts(
        len(sampler_short),
        len(sampler_long),
        k,
        step=step,
        warmup_steps=warmup_steps,
        start_short_frac=start_short_frac,
    )
    out = sampler_short.sample(rng, n_short)
    out.extend(sampler_long.sample(rng, n_long))
    return out


class ArrowNestedSetSampler:
    """Zero-RAM wet-lab Class II nested-set sister-pair sampler over ``ArrowObservationPool``.

    Mines monoallelic Class II elution rows sharing an exact substring containment relationship
    (``short_pep in long_pep``, ``len(long_pep) > len(short_pep) >= min_short_len``) on the
    exact same MHC groove, storing only compact ``int32`` index pairs ``(short_idx, long_idx)``
    per allele (< 3 MB RAM for ~68k pairs across 100 alleles!) and sampling with ``power``
    (default ``0.5``) allele stratification so rare DQ/DP/DRB3/4/5 alleles receive rich
    shift-invariant binding-register & ``log10_kd`` consistency supervision.
    """

    def __init__(
        self,
        pool: ArrowObservationPool,
        allele_pair_arrays: Sequence[np.ndarray],
        *,
        power: float = 0.5,
        cyclic: bool = True,
        seed: int = 42,
    ) -> None:
        self._pool = pool
        self._buckets = [np.asarray(a, dtype=np.int32) for a in allele_pair_arrays if len(a) > 0]
        self._total = sum(int(a.shape[0]) for a in self._buckets)
        weights = [float(a.shape[0]) ** float(power) for a in self._buckets]
        self._cum_weights = list(accumulate(weights)) if weights else []
        self._cyclic = bool(cyclic)
        self._np_rng = np.random.default_rng(int(seed))
        self._perms: list[np.ndarray | None] = [None] * len(self._buckets)
        self._cursors: list[int] = [0] * len(self._buckets)
        self._draws: list[int] = [0] * len(self._buckets)
        self._seen_masks: list[np.ndarray | None] = [None] * len(self._buckets)
        self._seen_unique_counts: list[int] = [0] * len(self._buckets)

    def __len__(self) -> int:
        return self._total

    @property
    def num_alleles(self) -> int:
        return len(self._buckets)

    def _draw_bucket_rows(self, bi: int, k: int, rng: random.Random) -> np.ndarray:
        n = int(self._buckets[bi].shape[0])
        if n <= 0 or k <= 0:
            return np.zeros((0,), dtype=np.int32)
        if not self._cyclic:
            self._draws[bi] += int(k)
            out_idx = np.asarray([rng.randrange(n) for _ in range(k)], dtype=np.int32)
            if self._seen_unique_counts[bi] < n and out_idx.size > 0:
                mask = self._seen_masks[bi]
                if mask is None:
                    mask = np.zeros(n, dtype=np.bool_)
                    self._seen_masks[bi] = mask
                u = np.unique(out_idx)
                newly = int(np.count_nonzero(~mask[u]))
                if newly > 0:
                    mask[u] = True
                    self._seen_unique_counts[bi] += newly
                    if self._seen_unique_counts[bi] >= n:
                        self._seen_masks[bi] = None
            return out_idx
        perm = self._perms[bi]
        if perm is None or perm.size != n:
            perm = np.arange(n, dtype=np.int32)
            self._np_rng.shuffle(perm)
            self._perms[bi] = perm
            self._cursors[bi] = 0
        pos = self._cursors[bi]
        chunks: list[np.ndarray] = []
        rem = int(k)
        while rem > 0:
            avail = n - pos
            if avail <= 0:
                self._np_rng.shuffle(perm)
                pos = 0
                avail = n
            take = min(rem, avail)
            chunks.append(perm[pos : pos + take].copy())
            pos += take
            rem -= take
        self._cursors[bi] = pos
        self._draws[bi] += int(k)
        return chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)

    def sample(self, rng: random.Random, n: int) -> list[tuple[Observation, Observation]]:
        if n <= 0 or not self._buckets:
            return []
        nb = len(self._buckets)
        chosen_bi = rng.choices(range(nb), cum_weights=self._cum_weights, k=int(n))
        counts: dict[int, int] = {}
        for bi in chosen_bi:
            counts[bi] = counts.get(bi, 0) + 1
        raw_flat: list[int] = []
        for bi, k in counts.items():
            arr = self._buckets[bi]
            rows = self._draw_bucket_rows(bi, k, rng)
            for ri in rows.tolist():
                raw_flat.append(int(arr[ri, 0]))
                raw_flat.append(int(arr[ri, 1]))
        mats = self._pool.materialize_many_sorted(raw_flat)
        return [(mats[i], mats[i + 1]) for i in range(0, len(mats), 2)]

    def coverage_telemetry(self) -> dict[str, float | int | str]:
        tot_draws = int(sum(self._draws))
        if self._total <= 0 or not self._buckets:
            return {
                "stream_name": "class2_nested_set_pairs",
                "total_rows": 0,
                "num_strata": 0,
                "total_draws": 0,
                "unique_rows_seen": 0,
                "overall_epochs": 0.0,
                "unique_coverage_pct": 0.0,
            }
        if self._cyclic:
            uniq = sum(
                min(d, int(b.shape[0])) for d, b in zip(self._draws, self._buckets, strict=True)
            )
        else:
            uniq = sum(self._seen_unique_counts)
        return {
            "stream_name": "class2_nested_set_pairs",
            "total_rows": int(self._total),
            "num_strata": len(self._buckets),
            "total_draws": tot_draws,
            "unique_rows_seen": int(uniq),
            "overall_epochs": round(float(tot_draws) / float(self._total), 4),
            "unique_coverage_pct": round(100.0 * float(uniq) / float(self._total), 2),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "bucket_sizes": [int(b.shape[0]) for b in self._buckets],
            "np_rng_state": self._np_rng.bit_generator.state,
            "perms": [None if p is None else p.copy() for p in self._perms],
            "cursors": list(self._cursors),
            "draws": list(self._draws),
            "seen_masks": [None if m is None else m.copy() for m in self._seen_masks],
            "seen_unique_counts": list(self._seen_unique_counts),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        saved_sizes = [int(x) for x in state.get("bucket_sizes", ())]
        cur_sizes = [int(b.shape[0]) for b in self._buckets]
        if saved_sizes != cur_sizes:
            raise ValueError(
                f"ArrowNestedSetSampler bucket size mismatch on resume: "
                f"checkpoint n={len(saved_sizes)} vs active n={len(cur_sizes)}."
            )
        if "np_rng_state" in state:
            self._np_rng.bit_generator.state = state["np_rng_state"]
        if "perms" in state:
            self._perms = [
                None if p is None else np.asarray(p, dtype=np.int32).copy() for p in state["perms"]
            ]
        if "cursors" in state:
            self._cursors = [int(x) for x in state["cursors"]]
        if "draws" in state:
            self._draws = [int(x) for x in state["draws"]]
        if "seen_masks" in state:
            self._seen_masks = [
                None if m is None else np.asarray(m, dtype=np.bool_).copy()
                for m in state["seen_masks"]
            ]
        if "seen_unique_counts" in state:
            self._seen_unique_counts = [int(x) for x in state["seen_unique_counts"]]


def build_nested_set_sister_sampler(
    elut_ii_pool: ArrowObservationPool,
    *,
    kmer_len: int = 9,
    min_short_len: int = 10,
    min_len_diff: int = 1,
    max_pairs_per_cluster: int | None = None,
    power: float = 0.5,
    cyclic: bool = True,
    seed: int = 42,
) -> ArrowNestedSetSampler:
    """Single-pass zero-RAM mining of monoallelic Class II exact-substring sister pairs."""
    nals = (
        elut_ii_pool.column_numpy("n_alleles", dtype=np.int32)
        if "n_alleles" in elut_ii_pool._columns
        else None
    )
    peps_col = elut_ii_pool.column_pylist("peptide") if "peptide" in elut_ii_pool._columns else None
    vals_col = (
        elut_ii_pool.column_numpy("value", dtype=np.float64)
        if "value" in elut_ii_pool._columns
        else None
    )
    by_allele: dict[Any, dict[str, int]] = {}
    if (
        nals is not None
        and peps_col is not None
        and vals_col is not None
        and isinstance(elut_ii_pool._row_store, _ColumnarArrowRowStore)
    ):
        mono_pos_idxs = [
            int(ri)
            for ri in elut_ii_pool._indices.tolist()
            if int(nals[ri]) == 1
            and math.isfinite(float(vals_col[ri]))
            and float(vals_col[ri]) >= 0.5
            and len(str(peps_col[ri] or "")) >= min_short_len
        ]
        for raw_i, mk in elut_ii_pool._row_store.iter_mhc_bucket_keys(mono_pos_idxs):
            if mk[0] != "m":
                continue
            pep = str(peps_col[raw_i] or "")
            pmap = by_allele.setdefault(mk, {})
            if pep not in pmap:
                pmap[pep] = raw_i
    else:
        for raw_i, d in elut_ii_pool._row_store.iter_dicts(elut_ii_pool._indices):
            if nals is not None and int(nals[raw_i]) != 1:
                continue
            if vals_col is not None and (
                not math.isfinite(float(vals_col[raw_i])) or float(vals_col[raw_i]) < 0.5
            ):
                continue
            pep = str(peps_col[raw_i] or "") if peps_col is not None else ""
            if pep and len(pep) < min_short_len:
                continue
            if not pep:
                pep = str(d.get("peptide") or "")
            if len(pep) < min_short_len:
                continue
            if vals_col is None:
                v = d.get("value")
                if v is not None and float(v) < 0.5:
                    continue
            mk = _row_mhc_bucket_key(d)
            if mk[0] != "m":
                continue
            pmap = by_allele.setdefault(mk, {})
            if pep not in pmap:
                pmap[pep] = raw_i

    allele_arrays: list[np.ndarray] = []
    for pmap in by_allele.values():
        if len(pmap) < 2:
            continue
        peps = list(pmap.keys())
        kmer_to_peps: dict[str, list[str]] = {}
        for p in peps:
            for s0 in range(len(p) - kmer_len + 1):
                kmer_to_peps.setdefault(p[s0 : s0 + kmer_len], []).append(p)
        parent: dict[str, str] = {p: p for p in peps}

        def _find(x: str, pdict: dict[str, str] = parent) -> str:
            while pdict[x] != x:
                pdict[x] = pdict[pdict[x]]
                x = pdict[x]
            return x

        for lst in kmer_to_peps.values():
            if len(lst) < 2:
                continue
            r0 = _find(lst[0])
            for q in lst[1:]:
                rq = _find(q)
                if rq != r0:
                    parent[rq] = r0

        clusters: dict[str, list[str]] = {}
        for p in peps:
            clusters.setdefault(_find(p), []).append(p)

        pairs_al: list[tuple[int, int]] = []
        for members in clusters.values():
            if len(members) < 2:
                continue
            members.sort(key=len)
            added = 0
            # Pair shortest core-localized ligands with longer strict-containment sisters
            for si in range(len(members) - 1):
                if max_pairs_per_cluster is not None and added >= int(max_pairs_per_cluster):
                    break
                lo = members[si]
                # Prefer longest strict-containment sister first for maximal shift span
                for li in range(len(members) - 1, si, -1):
                    hi = members[li]
                    if len(hi) - len(lo) >= min_len_diff and lo in hi:
                        pairs_al.append((pmap[lo], pmap[hi]))
                        added += 1
                        break
        if pairs_al:
            allele_arrays.append(np.asarray(pairs_al, dtype=np.int32))
    return ArrowNestedSetSampler(elut_ii_pool, allele_arrays, power=power, cyclic=cyclic, seed=seed)


class ArrowQuantAlleleDiffSampler:
    """Zero-RAM cyclic sampler of exact same-peptide cross-allele quantitative binding pairs.

    Stores only compact ``int32`` index pairs ``(idx_a, idx_b)`` split into close same-locus
    alleles (high groove identity, e.g. DRB1*04:01 vs *04:05 differing at beta57/71/86) and
    general allele pairs, drawing via cyclic without-replacement decks and block-sorted ZSTD
    materialization via ``ArrowObservationPool``.
    """

    def __init__(
        self,
        pool: ArrowObservationPool,
        hard_close_pairs: np.ndarray,
        general_pairs: np.ndarray,
        *,
        cyclic: bool = True,
        seed: int = 42,
    ) -> None:
        self._pool = pool
        self._hard = np.asarray(hard_close_pairs, dtype=np.int32).reshape(-1, 2)
        self._general = np.asarray(general_pairs, dtype=np.int32).reshape(-1, 2)
        self._cyclic = bool(cyclic)
        self._np_rng = np.random.default_rng(int(seed))
        self._perms: list[np.ndarray | None] = [None, None]
        self._cursors: list[int] = [0, 0]
        self._draws: list[int] = [0, 0]
        self._seen_masks: list[np.ndarray | None] = [None, None]
        self._seen_unique_counts: list[int] = [0, 0]

    def __len__(self) -> int:
        return int(self._hard.shape[0] + self._general.shape[0])

    @property
    def counts(self) -> dict[str, int]:
        return {
            "hard_close": int(self._hard.shape[0]),
            "general": int(self._general.shape[0]),
            "total": len(self),
        }

    def _draw_slot_indices(self, slot: int, m: int, k: int, rng: random.Random) -> np.ndarray:
        if m <= 0 or k <= 0:
            return np.zeros((0,), dtype=np.int32)
        if not self._cyclic:
            self._draws[slot] += int(k)
            if k <= m:
                out_idx = np.asarray(rng.sample(range(m), k), dtype=np.int32)
            else:
                out_idx = np.asarray([rng.randrange(m) for _ in range(k)], dtype=np.int32)
            if self._seen_unique_counts[slot] < m and out_idx.size > 0:
                mask = self._seen_masks[slot]
                if mask is None:
                    mask = np.zeros(m, dtype=np.bool_)
                    self._seen_masks[slot] = mask
                u = np.unique(out_idx)
                newly = int(np.count_nonzero(~mask[u]))
                if newly > 0:
                    mask[u] = True
                    self._seen_unique_counts[slot] += newly
                    if self._seen_unique_counts[slot] >= m:
                        self._seen_masks[slot] = None
            return out_idx
        perm = self._perms[slot]
        if perm is None or perm.size != m:
            perm = np.arange(m, dtype=np.int32)
            self._np_rng.shuffle(perm)
            self._perms[slot] = perm
            self._cursors[slot] = 0
        pos = self._cursors[slot]
        chunks: list[np.ndarray] = []
        rem = int(k)
        while rem > 0:
            avail = m - pos
            if avail <= 0:
                self._np_rng.shuffle(perm)
                pos = 0
                avail = m
            take = min(rem, avail)
            chunks.append(perm[pos : pos + take].copy())
            pos += take
            rem -= take
        self._cursors[slot] = pos
        self._draws[slot] += int(k)
        return chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)

    def sample(
        self,
        rng: random.Random,
        n: int,
        *,
        hard_close_fraction: float = 0.65,
    ) -> list[tuple[Observation, Observation]]:
        if n <= 0 or len(self) == 0:
            return []
        nh = int(self._hard.shape[0])
        ng = int(self._general.shape[0])
        if nh == 0:
            n_hard, n_gen = 0, int(n)
        elif ng == 0:
            n_hard, n_gen = int(n), 0
        else:
            n_hard = int(round(int(n) * float(hard_close_fraction)))
            n_hard = max(0, min(int(n), n_hard))
            n_gen = int(n) - n_hard
        raw_flat: list[int] = []
        for slot, arr, k in ((0, self._hard, n_hard), (1, self._general, n_gen)):
            m = int(arr.shape[0])
            if m == 0 or k <= 0:
                continue
            idxs = self._draw_slot_indices(slot, m, k, rng)
            for ri in idxs.tolist():
                raw_flat.append(int(arr[ri, 0]))
                raw_flat.append(int(arr[ri, 1]))
        mats = self._pool.materialize_many_sorted(raw_flat)
        return [(mats[i], mats[i + 1]) for i in range(0, len(mats), 2)]

    def coverage_telemetry(self) -> dict[str, float | int | str]:
        tot = len(self)
        tot_draws = int(sum(self._draws))
        if tot <= 0:
            return {
                "stream_name": "cross_allele_affinity_pairs",
                "total_rows": 0,
                "num_strata": 0,
                "total_draws": 0,
                "unique_rows_seen": 0,
                "overall_epochs": 0.0,
                "unique_coverage_pct": 0.0,
            }
        if self._cyclic:
            uniq = min(self._draws[0], int(self._hard.shape[0])) + min(
                self._draws[1], int(self._general.shape[0])
            )
        else:
            uniq = sum(self._seen_unique_counts)
        return {
            "stream_name": "cross_allele_affinity_pairs",
            "total_rows": tot,
            "num_strata": int(self._hard.shape[0] > 0) + int(self._general.shape[0] > 0),
            "total_draws": tot_draws,
            "unique_rows_seen": int(uniq),
            "overall_epochs": round(float(tot_draws) / float(tot), 4),
            "unique_coverage_pct": round(100.0 * float(uniq) / float(tot), 2),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "slot_sizes": [int(self._hard.shape[0]), int(self._general.shape[0])],
            "np_rng_state": self._np_rng.bit_generator.state,
            "perms": [None if p is None else p.copy() for p in self._perms],
            "cursors": list(self._cursors),
            "draws": list(self._draws),
            "seen_masks": [None if m is None else m.copy() for m in self._seen_masks],
            "seen_unique_counts": list(self._seen_unique_counts),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        saved_sizes = [int(x) for x in state.get("slot_sizes", ())]
        cur_sizes = [int(self._hard.shape[0]), int(self._general.shape[0])]
        if saved_sizes != cur_sizes:
            raise ValueError(
                f"ArrowQuantAlleleDiffSampler slot size mismatch on resume: "
                f"checkpoint={saved_sizes} vs active={cur_sizes}."
            )
        if "np_rng_state" in state:
            self._np_rng.bit_generator.state = state["np_rng_state"]
        if "perms" in state:
            self._perms = [
                None if p is None else np.asarray(p, dtype=np.int32).copy() for p in state["perms"]
            ]
        if "cursors" in state:
            self._cursors = [int(x) for x in state["cursors"]]
        if "draws" in state:
            self._draws = [int(x) for x in state["draws"]]
        if "seen_masks" in state:
            self._seen_masks = [
                None if m is None else np.asarray(m, dtype=np.bool_).copy()
                for m in state["seen_masks"]
            ]
        if "seen_unique_counts" in state:
            self._seen_unique_counts = [int(x) for x in state["seen_unique_counts"]]


def _groove_seq_identity(g1_a: str, g2_a: str, g1_b: str, g2_b: str) -> float:
    sa = f"{g1_a}|{g2_a}"
    sb = f"{g1_b}|{g2_b}"
    n = max(len(sa), len(sb), 1)
    return sum(1 for a, b in zip(sa, sb, strict=False) if a == b) / float(n)


def build_quant_allele_diff_sampler(
    bind_pool: ArrowObservationPool,
    *,
    quant_endpoints: frozenset[str] = frozenset(
        {"ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50"}
    ),
    min_diff_log10: float = 0.15,
    close_identity_threshold: float = 0.78,
    max_pairs_per_group: int | None = None,
    cyclic: bool = True,
    seed: int = 42,
) -> ArrowQuantAlleleDiffSampler:
    """Single-pass zero-RAM index of exact same-peptide, same-head cross-allele binding pairs."""
    eps = bind_pool.column_pylist("endpoint") if "endpoint" in bind_pool._columns else None
    quals = bind_pool.column_pylist("qualifier") if "qualifier" in bind_pool._columns else None
    vals = (
        bind_pool.column_numpy("value", dtype=np.float64) if "value" in bind_pool._columns else None
    )
    nals = (
        bind_pool.column_numpy("n_alleles", dtype=np.int32)
        if "n_alleles" in bind_pool._columns
        else None
    )
    peps = bind_pool.column_pylist("peptide") if "peptide" in bind_pool._columns else None

    # Group by (peptide, endpoint, prep, mech, det) so assay offsets cancel identically to 0!
    grouped: dict[
        tuple[str, str, str, str, str],
        dict[tuple[str, str], list[tuple[float, int]]],
    ] = {}
    cat = bind_pool._mhc_objs
    for raw_i, d in bind_pool._row_store.iter_dicts(bind_pool._indices):
        if nals is not None and int(nals[raw_i]) != 1:
            continue
        if quals is not None and str(quals[raw_i]) != "=":
            continue
        ep = str(eps[raw_i]) if eps is not None else ""
        if ep and ep not in quant_endpoints:
            continue
        if vals is not None:
            v = float(vals[raw_i])
            if not math.isfinite(v) or v <= 0.0:
                continue
        else:
            v = float("nan")
        if not ep:
            ep = str(d.get("endpoint") or "")
        if ep not in quant_endpoints:
            continue
        if quals is None and str(d.get("qualifier") or "=") != "=":
            continue
        # Exclude interval-bounded rows and non-point resolutions from exact point allele diffs
        prov_d = d.get("provenance") or {}
        if (
            prov_d.get("value_low") is not None
            or prov_d.get("value_high") is not None
            or str(prov_d.get("measurement_resolution") or "").strip().lower() == "interval"
        ):
            continue
        if not math.isfinite(v):
            raw_v = d.get("value")
            if raw_v is None:
                continue
            v = float(raw_v)
            if not math.isfinite(v) or v <= 0.0:
                continue
        pep = str(peps[raw_i] or "") if peps is not None else str(d.get("peptide") or "")
        if len(pep) < 5:
            continue
        mids = d.get("mhc_ids")
        if mids is not None and cat is not None:
            if len(mids) != 1:
                continue
            m0 = cat[int(mids[0])]
            g1, g2 = m0.groove1, m0.groove2
        else:
            mhcs = d.get("mhc") or ()
            if len(mhcs) != 1:
                continue
            g1 = str(mhcs[0].get("groove1") or "")
            g2 = str(mhcs[0].get("groove2") or "")
        if not g1 or not g2:
            continue
        am = d.get("assay_method") or {}
        prep = str(am.get("preparation") or "unknown").lower()
        mech = str(am.get("mechanism") or "unknown").lower()
        det = str(am.get("detector") or "unknown").lower()
        log_v = math.log10(max(v, 1e-3))
        grouped.setdefault((pep, ep, prep, mech, det), {}).setdefault((g1, g2), []).append(
            (log_v, int(raw_i))
        )

    hard_list: list[tuple[int, int]] = []
    gen_list: list[tuple[int, int]] = []
    for by_allele in grouped.values():
        if len(by_allele) < 2:
            continue
        # Pick median representative row per allele (deterministic, outlier-robust)
        reps: list[tuple[tuple[str, str], float, int]] = []
        for gkey, items in by_allele.items():
            items.sort(key=lambda x: x[0])
            med_v, med_idx = items[len(items) // 2]
            reps.append((gkey, med_v, med_idx))
        cands: list[tuple[float, float, int, int]] = []
        n_r = len(reps)
        for i in range(n_r):
            (g1a, g2a), va, ia = reps[i]
            for j in range(i + 1, n_r):
                (g1b, g2b), vb, ib = reps[j]
                dv = abs(va - vb)
                if dv < float(min_diff_log10):
                    continue
                ident = _groove_seq_identity(g1a, g2a, g1b, g2b)
                cands.append((ident, dv, ia, ib))
        if not cands:
            continue
        # Prioritize closest homologous alleles with largest contrast signal
        cands.sort(key=lambda t: (t[0] >= close_identity_threshold, t[0], t[1]), reverse=True)
        sel_cands = (
            cands[: int(max_pairs_per_group)]
            if max_pairs_per_group is not None and int(max_pairs_per_group) > 0
            else cands
        )
        for ident, _dv, ia, ib in sel_cands:
            if ident >= float(close_identity_threshold):
                hard_list.append((ia, ib))
            else:
                gen_list.append((ia, ib))

    hard_arr = (
        np.asarray(hard_list, dtype=np.int32) if hard_list else np.zeros((0, 2), dtype=np.int32)
    )
    gen_arr = np.asarray(gen_list, dtype=np.int32) if gen_list else np.zeros((0, 2), dtype=np.int32)
    return ArrowQuantAlleleDiffSampler(bind_pool, hard_arr, gen_arr, cyclic=cyclic, seed=seed)
