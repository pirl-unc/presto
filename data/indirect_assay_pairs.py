"""Indirect nuisance-cancelling pair/quad builders for processing, yeast & NK assays (#278).

Generalizes #243's nuisance-cancelling sampling layer to the three large non-elution
arbitrary-scale / monotone-distorted Hitlist v2 assay families:

  1. **Quantitative In-Vitro Processing (``processing_assays.parquet``, ~417k rows):**
     - Same-substrate within-sample pairs ``(sample_id, substrate_protein_id)`` cancelling
       substrate loading & MS injection gain (supervises ``q1_cleavage + g_theta``).
     - Within-sample Rank-Gauss & deadbanded ranking across ``peak_area``, ``lfq_intensity``,
       ``peak_intensity``, and discrete ``psm_count``.
     - Cross-arm 2x2 double-differences (``c20S vs i20S``, ``ERAP1 vs ERAP2 vs IRAP vs
       no-enzyme``) cancelling BOTH MS flyability ``g_theta`` and tube/injection gains.
  2. **Yeast Display MHC Binding (``pmhc_assays.parquet``, ~843k rows across 3 scales):**
     - Unifies ordinal ``selection_round``, heavy-tailed ``read_count``, and continuous
       ``log2_enrichment`` via within-sample deadbanded ranking, Rank-Gauss, and closed-form
       offset (for ``log2_enrichment``).
     - Cross-allele 2x2 double-differences across shared library peptides cancelling BOTH
       peptide display/PCR amplification bias and per-sort sequencing depth.
  3. **Quantitative NK Receptor Binding (``receptor_assays.parquet``, ~51k rows):**
     - Within-sample deadbanded ranking & Rank-Gauss on ``ngs_read_count`` for
       ``NKG2A/CD94`` and ``NKG2C/CD94``.
     - Cross-receptor 2x2 double-differences (``NKG2A`` vs ``NKG2C`` on shared HLA-E
       peptides) cancelling BOTH HLA-E pMHC display efficiency and per-sort depth.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path
import random
from typing import Any

import numpy as np

from .arrow_pool import _infer_processing_enzyme
from .biological_context import split_semicolon_tokens as _split_semicolon_tokens
from .corpus_loader import (
    _filter_table_by_protected,
    _holdout_species_keep_mask,
    _normalize_split_request,
)
from .hitlist_normalizer import HitlistMSProtocolNormalizer
from .hitlist_v2_loader import (
    HitlistV2LoadPolicy,
    _apply_v2_il_holdout_filter,
    _filter_samples_table,
    _join_samples_columns,
    _load_v2_mhc_catalog,
    _norm_v2_il_holdout_modalities,
    _open_v2_release,
    _PrimaryMappingIndex,
    _read_v2_fact,
    _read_v2_optional_peptide_mappings,
    is_hitlist_v2_release_dir,
)
from .modular import MHCInput
from .ms_intensity_pairs import (
    _CyclicDeck,
    _extract_ms_assay_by_sample,
    compute_within_sample_rank_gauss,
)

PROCESSING_LINEAR_UNITS: frozenset[str] = frozenset(
    {"peak_area", "lfq_intensity", "peak_intensity"}
)
PROCESSING_RANK_ONLY_UNITS: frozenset[str] = frozenset({"psm_count"})
PROCESSING_QUANT_UNITS: frozenset[str] = PROCESSING_LINEAR_UNITS | PROCESSING_RANK_ONLY_UNITS
PROCESSING_QUANT_ENDPOINTS: frozenset[str] = frozenset(
    {"proteasome_cleavage", "erap_endpoint_fraction"}
)

YEAST_CONTINUOUS_UNITS: frozenset[str] = frozenset({"log2_enrichment"})
YEAST_RANK_ONLY_UNITS: frozenset[str] = frozenset({"read_count", "selection_round"})
YEAST_QUANT_UNITS: frozenset[str] = YEAST_CONTINUOUS_UNITS | YEAST_RANK_ONLY_UNITS

NK_QUANT_UNITS: frozenset[str] = frozenset({"ngs_read_count"})
NK_FAMILY_TO_ENDPOINT: dict[str, str] = {
    "nkg2a_cd94": "pmhc_quantity:nk_nkg2a",
    "nkg2c_cd94": "pmhc_quantity:nk_nkg2c",
}

_LOG10_OF_2 = 0.3010299956639812


def transform_assay_value(value: float, unit: str) -> float | None:
    """Map raw assay measurement onto a consistent monotone log10/ordinal score scale.

    - Positive linear MS/NGS counts (``peak_area``, ``lfq_intensity``, ``peak_intensity``,
      ``psm_count``, ``read_count``, ``ngs_read_count``): ``log10(value)``.
    - ``log2_enrichment``: ``value * log10(2)`` (exact log10 enrichment, signed finite allowed).
    - ``selection_round``: raw ordinal round ``float(value)``.
    """
    if not math.isfinite(float(value)):
        return None
    u = str(unit or "").strip().lower()
    vf = float(value)
    if u == "log2_enrichment":
        return vf * _LOG10_OF_2
    if u == "selection_round":
        return vf
    if vf <= 0.0:
        return None
    return math.log10(vf)


def is_rank_only_assay_unit(unit: str) -> bool:
    """Return True for discrete/ordinal units that should NEVER use continuous Huber regression."""
    u = str(unit or "").strip().lower()
    return u in (PROCESSING_RANK_ONLY_UNITS | YEAST_RANK_ONLY_UNITS | NK_QUANT_UNITS)


def default_deadband_for_unit(unit: str) -> float:
    """Noise deadband in transformed units (0.30 log10 ~= 2x; 0.50 for ordinal round {4,5})."""
    u = str(unit or "").strip().lower()
    if u == "selection_round":
        return 0.50
    return 0.30


@dataclass(frozen=True)
class IndirectAssayItem:
    """Single quantitative processing, yeast-display, or NK-receptor record."""

    family: str  # "processing" | "yeast_display" | "nk_receptor"
    endpoint: str  # e.g. "proteasome_observation", "digest_observation", "pmhc_quantity:*"
    peptide: str
    sample_id: int
    study_id: str
    dataset_id: str
    unit: str
    transformed_value: float
    rank_gauss: float | None
    mhc_inputs: tuple[MHCInput, ...] = ()
    enzyme: str = ""
    ms_assay: dict[str, str] = field(default_factory=dict)
    paradigm: str = "unknown"
    substrate_protein_id: int | None = None
    source_n: str = ""
    source_c: str = ""
    n_terminus: bool | None = None
    c_terminus: bool | None = None
    receptor_family: str = ""


@dataclass(frozen=True)
class IndirectAssayGroupBatch:
    """Within-sample subset for closed-form offset & Rank-Gauss supervision."""

    family: str
    sample_id: int
    unit: str
    items: tuple[IndirectAssayItem, ...]


@dataclass(frozen=True)
class IndirectAssayPair:
    """Within-sample pair ``(item_i, item_j)`` (optionally same ``substrate_protein_id``)."""

    family: str
    item_i: IndirectAssayItem
    item_j: IndirectAssayItem
    delta: float
    unit: str
    sample_id: int
    same_substrate: bool = False
    substrate_protein_id: int | None = None


@dataclass(frozen=True)
class IndirectAssayDoubleDiffQuad:
    """2x2 cross-arm double-difference quad ``(i, j) x (arm_a, arm_b)``.

    Cancels BOTH peptide-specific nuisance (MS flyability for processing, display/PCR bias
    for yeast, HLA-E display efficiency for NKG2A/NKG2C) AND arm-specific run/sort gains!
    """

    family: str
    item_i_a: IndirectAssayItem
    item_i_b: IndirectAssayItem
    item_j_a: IndirectAssayItem
    item_j_b: IndirectAssayItem
    target_dd: float
    unit: str
    sample_id_a: int
    sample_id_b: int
    study_id: str


@dataclass(frozen=True)
class IndirectAssayBatch:
    """Unified per-step batch consumed by ``compute_v8_indirect_assay_loss``."""

    processing_groups: tuple[IndirectAssayGroupBatch, ...] = ()
    processing_same_substrate_pairs: tuple[IndirectAssayPair, ...] = ()
    processing_within_sample_pairs: tuple[IndirectAssayPair, ...] = ()
    processing_double_diff_quads: tuple[IndirectAssayDoubleDiffQuad, ...] = ()

    yeast_groups: tuple[IndirectAssayGroupBatch, ...] = ()
    yeast_within_sample_pairs: tuple[IndirectAssayPair, ...] = ()
    yeast_double_diff_quads: tuple[IndirectAssayDoubleDiffQuad, ...] = ()

    nk_groups: tuple[IndirectAssayGroupBatch, ...] = ()
    nk_within_sample_pairs: tuple[IndirectAssayPair, ...] = ()
    nk_double_diff_quads: tuple[IndirectAssayDoubleDiffQuad, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (
            self.processing_groups
            or self.processing_same_substrate_pairs
            or self.processing_within_sample_pairs
            or self.processing_double_diff_quads
            or self.yeast_groups
            or self.yeast_within_sample_pairs
            or self.yeast_double_diff_quads
            or self.nk_groups
            or self.nk_within_sample_pairs
            or self.nk_double_diff_quads
        )


@dataclass
class _CompactAssayIndex:
    """Columnar in-memory store for one indirect assay family with O(1) materialization."""

    family: str
    endpoints: list[str]
    peptides: list[str]
    sample_ids: np.ndarray
    study_ids: list[str]
    dataset_ids: list[str]
    units: list[str]
    values: np.ndarray
    rank_gauss: np.ndarray
    mhc_id_lists: list[tuple[int, ...]]
    enzymes: list[str]
    substrate_ids: np.ndarray
    source_n: list[str]
    source_c: list[str]
    n_terminus: list[bool | None]
    c_terminus: list[bool | None]
    receptor_families: list[str]
    ms_assay_by_sample: dict[int, dict[str, str]]
    paradigm_by_sample: dict[int, str]
    mhc_by_id: Mapping[int, MHCInput]
    obs_ids: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.peptides)

    def materialize(self, idx: int) -> IndirectAssayItem:
        i = int(idx)
        sid = int(self.sample_ids[i])
        rg_v = float(self.rank_gauss[i])
        sub_id = int(self.substrate_ids[i])
        mhc_objs = tuple(self.mhc_by_id[m] for m in self.mhc_id_lists[i] if m in self.mhc_by_id)
        return IndirectAssayItem(
            family=self.family,
            endpoint=self.endpoints[i],
            peptide=self.peptides[i],
            sample_id=sid,
            study_id=self.study_ids[i],
            dataset_id=self.dataset_ids[i],
            unit=self.units[i],
            transformed_value=float(self.values[i]),
            rank_gauss=rg_v if math.isfinite(rg_v) else None,
            mhc_inputs=mhc_objs,
            enzyme=self.enzymes[i],
            ms_assay=self.ms_assay_by_sample.get(sid, {}),
            paradigm=self.paradigm_by_sample.get(sid, "unknown"),
            substrate_protein_id=sub_id if sub_id >= 0 else None,
            source_n=self.source_n[i],
            source_c=self.source_c[i],
            n_terminus=self.n_terminus[i],
            c_terminus=self.c_terminus[i],
            receptor_family=self.receptor_families[i],
        )


def _empty_assay_index(
    family: str,
    mhc_by_id: Mapping[int, MHCInput],
    ms_by_s: dict[int, dict[str, str]],
    par_by_s: dict[int, str],
) -> _CompactAssayIndex:
    return _CompactAssayIndex(
        family=family,
        endpoints=[],
        peptides=[],
        sample_ids=np.empty(0, dtype=np.int64),
        study_ids=[],
        dataset_ids=[],
        units=[],
        values=np.empty(0, dtype=np.float32),
        rank_gauss=np.empty(0, dtype=np.float32),
        mhc_id_lists=[],
        enzymes=[],
        substrate_ids=np.empty(0, dtype=np.int64),
        source_n=[],
        source_c=[],
        n_terminus=[],
        c_terminus=[],
        receptor_families=[],
        ms_assay_by_sample=ms_by_s,
        paradigm_by_sample=par_by_s,
        mhc_by_id=mhc_by_id,
        obs_ids=[],
    )


def _compute_signed_or_pos_rank_gauss(
    sample_ids: np.ndarray,
    transformed_vals: np.ndarray,
    *,
    min_group_size: int = 5,
) -> np.ndarray:
    """Compute within-sample Rank-Gauss supporting signed continuous values."""
    return compute_within_sample_rank_gauss(
        sample_ids, transformed_vals, min_group_size=min_group_size, allow_nonpositive=True
    )


def _build_family_index(
    table: Any | None,
    *,
    family: str,
    mhc_by_id: Mapping[int, MHCInput],
    ms_by_s: dict[int, dict[str, str]],
    par_by_s: dict[int, str],
    min_peptide_len: int = 5,
    excluded_mhc_ids: set[int] | frozenset[int] = frozenset(),
    exclude_prefixes: tuple[str, ...] = (),
    protected: Any | None = None,
    apply_train_embargo: bool = True,
) -> _CompactAssayIndex:
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    empty = _empty_assay_index(family, mhc_by_id, ms_by_s, par_by_s)
    if table is None or int(table.num_rows) == 0:
        return empty
    names = set(table.schema.names)
    if not {"peptide", "sample_id", "value", "unit"} <= names:
        return empty

    peps = pc.utf8_upper(
        pc.utf8_trim_whitespace(pc.fill_null(table["peptide"].cast(pa.string()), ""))
    )
    keep = pc.and_(
        pc.greater_equal(pc.utf8_length(peps), int(min_peptide_len)),
        pc.match_substring_regex(peps, "^[ACDEFGHIKLMNPQRSTVWY]+$"),
    )
    keep = pc.and_(keep, pc.fill_null(pc.is_finite(table["value"].cast(pa.float64())), False))
    u_col = pc.utf8_lower(
        pc.utf8_trim_whitespace(pc.fill_null(table["unit"].cast(pa.string()), ""))
    )

    if family == "processing":
        if "endpoint" not in names:
            return empty
        ep_l = pc.utf8_lower(
            pc.utf8_trim_whitespace(pc.fill_null(table["endpoint"].cast(pa.string()), ""))
        )
        keep = pc.and_(
            keep,
            pc.and_(
                pc.is_in(ep_l, value_set=pa.array(sorted(PROCESSING_QUANT_ENDPOINTS))),
                pc.is_in(u_col, value_set=pa.array(sorted(PROCESSING_QUANT_UNITS))),
            ),
        )
        keep = pc.and_(keep, pc.greater(table["value"].cast(pa.float64()), 0.0))
    elif family == "yeast_display":
        if "endpoint" not in names:
            return empty
        ep_l = pc.utf8_lower(
            pc.utf8_trim_whitespace(pc.fill_null(table["endpoint"].cast(pa.string()), ""))
        )
        keep = pc.and_(
            keep,
            pc.and_(
                pc.equal(ep_l, "yeast_display_mhc_binding"),
                pc.is_in(u_col, value_set=pa.array(sorted(YEAST_QUANT_UNITS))),
            ),
        )
        if "mhc_ids" in names:
            keep = pc.and_(keep, pc.greater(pc.list_value_length(table["mhc_ids"]), 0))
    elif family == "nk_receptor":
        if "receptor_family" not in names:
            return empty
        rf_l = pc.utf8_lower(
            pc.utf8_trim_whitespace(pc.fill_null(table["receptor_family"].cast(pa.string()), ""))
        )
        keep = pc.and_(
            keep,
            pc.and_(
                pc.is_in(rf_l, value_set=pa.array(sorted(NK_FAMILY_TO_ENDPOINT))),
                pc.is_in(u_col, value_set=pa.array(sorted(NK_QUANT_UNITS))),
            ),
        )
        keep = pc.and_(keep, pc.greater(table["value"].cast(pa.float64()), 0.0))
        if "mhc_ids" in names:
            keep = pc.and_(keep, pc.greater(pc.list_value_length(table["mhc_ids"]), 0))
    else:
        raise ValueError(f"Unsupported indirect assay family: {family!r}")

    if "is_predicted_restriction" in names:
        keep = pc.and_(
            keep, pc.invert(pc.fill_null(table["is_predicted_restriction"].cast(pa.bool_()), False))
        )
    if family != "processing" and exclude_prefixes and apply_train_embargo:
        keep = pc.and_(
            keep,
            _holdout_species_keep_mask(
                table,
                excluded_mhc_ids=set(excluded_mhc_ids),
                exclude_prefixes=exclude_prefixes,
            ),
        )
    if protected is not None and apply_train_embargo:
        keep = pc.and_(keep, _filter_table_by_protected(table, peps, protected))

    sub = table.filter(pc.fill_null(keep, False)).combine_chunks()
    n = int(sub.num_rows)
    if n == 0:
        return empty
    snames = set(sub.schema.names)
    _fam_prefix = {
        "processing": "proc",
        "yeast_display": "pmhc",
        "nk_receptor": "rcpt",
    }.get(family, family)
    if "observation_id" in snames:
        raw_obs_ids = [
            (
                str(x).strip()
                if (x is not None and ":" in str(x).strip())
                else (
                    f"{_fam_prefix}:{str(x).strip()}" if (x is not None and str(x).strip()) else ""
                )
            )
            for x in sub["observation_id"].cast(pa.string()).to_pylist()
        ]
    elif "obs_id" in snames:
        raw_obs_ids = [
            (
                str(x).strip()
                if (x is not None and ":" in str(x).strip())
                else (
                    f"{_fam_prefix}:{str(x).strip()}" if (x is not None and str(x).strip()) else ""
                )
            )
            for x in sub["obs_id"].cast(pa.string()).to_pylist()
        ]
    else:
        raw_obs_ids = [""] * n

    raw_peps = [str(x or "").strip().upper() for x in sub["peptide"].cast(pa.string()).to_pylist()]
    raw_sids = np.asarray(
        sub["sample_id"].cast(pa.int64()).to_numpy(zero_copy_only=False), dtype=np.int64
    )
    raw_units = [str(x or "").strip().lower() for x in sub["unit"].cast(pa.string()).to_pylist()]
    raw_vals = np.asarray(
        sub["value"].cast(pa.float64()).to_numpy(zero_copy_only=False), dtype=np.float64
    )
    raw_studies = (
        [str(x or "").strip() for x in sub["study_id"].cast(pa.string()).to_pylist()]
        if "study_id" in snames
        else [""] * n
    )
    raw_ds = (
        [str(x or "").strip() for x in sub["dataset_id"].cast(pa.string()).to_pylist()]
        if "dataset_id" in snames
        else [""] * n
    )
    raw_eps = (
        [str(x or "").strip().lower() for x in sub["endpoint"].cast(pa.string()).to_pylist()]
        if "endpoint" in snames
        else [""] * n
    )
    raw_rfs = (
        [str(x or "").strip().lower() for x in sub["receptor_family"].cast(pa.string()).to_pylist()]
        if "receptor_family" in snames
        else [""] * n
    )
    raw_mids = (
        [tuple(int(m) for m in (lst or ())) for lst in sub["mhc_ids"].to_pylist()]
        if (family != "processing" and "mhc_ids" in snames)
        else [() for _ in range(n)]
    )
    raw_subs = (
        np.array(
            [int(x) if x is not None else -1 for x in sub["substrate_protein_id"].to_pylist()],
            dtype=np.int64,
        )
        if "substrate_protein_id" in snames
        else np.full(n, -1, dtype=np.int64)
    )
    raw_sn = (
        [str(x or "").strip().upper() for x in sub["source_n"].cast(pa.string()).to_pylist()]
        if "source_n" in snames
        else [""] * n
    )
    raw_sc = (
        [str(x or "").strip().upper() for x in sub["source_c"].cast(pa.string()).to_pylist()]
        if "source_c" in snames
        else [""] * n
    )
    raw_nt = (
        [None if x is None else bool(x) for x in sub["n_terminus"].to_pylist()]
        if "n_terminus" in snames
        else [None] * n
    )
    raw_ct = (
        [None if x is None else bool(x) for x in sub["c_terminus"].to_pylist()]
        if "c_terminus" in snames
        else [None] * n
    )
    # Hydrate exact experimental synthetic substrate flanks from precursor_peptide when present
    if family == "processing" and "precursor_peptide" in snames:
        raw_prec = [
            str(x or "").strip().upper()
            for x in sub["precursor_peptide"].cast(pa.string()).to_pylist()
        ]
        for i in range(n):
            prec_p = raw_prec[i]
            pep_p = raw_peps[i]
            if prec_p and len(prec_p) > len(pep_p):
                pos_sub = prec_p.find(pep_p)
                if pos_sub >= 0 and all(ch in "ACDEFGHIKLMNPQRSTVWY" for ch in prec_p):
                    raw_sn[i] = prec_p[max(0, pos_sub - 15) : pos_sub]
                    end_sub = pos_sub + len(pep_p)
                    raw_sc[i] = prec_p[end_sub : min(len(prec_p), end_sub + 15)]
                    raw_nt[i] = pos_sub == 0
                    raw_ct[i] = end_sub == len(prec_p)
    # Resolve enzymes per unique sample_id for processing_assays (O(n_samples), not O(n_rows)!)
    enz_by_sample: dict[int, str] = {}
    if family == "processing":
        act_col = (
            sub["active_machinery"].cast(pa.string()).to_pylist()
            if "active_machinery" in snames
            else [""] * n
        )
        dig_col = (
            sub["digestion_enzyme"].cast(pa.string()).to_pylist()
            if "digestion_enzyme" in snames
            else [""] * n
        )
        pw_col = (
            sub["processing_pathway"].cast(pa.string()).to_pylist()
            if "processing_pathway" in snames
            else [""] * n
        )
        for i in range(n):
            sid = int(raw_sids[i])
            if sid not in enz_by_sample:
                act_t = _split_semicolon_tokens(act_col[i])
                # Preserve explicit no-enzyme control arms as "none" for ERAP contrasts!
                if (
                    raw_eps[i] == "erap_endpoint_fraction"
                    and not act_t
                    and not str(dig_col[i] or "").strip()
                ):
                    enz_by_sample[sid] = "none"
                else:
                    enz_by_sample[sid] = (
                        _infer_processing_enzyme(
                            raw_enzyme=dig_col[i],
                            active_toks=act_t,
                            dataset_id=raw_ds[i],
                            run_group_id="",
                            processing_pathway=str(pw_col[i] or ""),
                            raw_endpoint=raw_eps[i],
                        )
                        or "proteasome"
                    )

    # Filter rows whose transformed value is finite (and whose MHC resolves for yeast/NK)
    keep_idxs: list[int] = []
    tvals: list[float] = []
    out_eps: list[str] = []
    out_enzs: list[str] = []
    for i in range(n):
        tv = transform_assay_value(float(raw_vals[i]), raw_units[i])
        if tv is None:
            continue
        if family != "processing" and not any(m in mhc_by_id for m in raw_mids[i]):
            continue
        if family == "processing":
            ep_out = (
                "proteasome_observation"
                if raw_eps[i] == "proteasome_cleavage"
                else "digest_observation"
            )
            enz_out = enz_by_sample.get(int(raw_sids[i]), "proteasome")
        elif family == "yeast_display":
            ep_out = "pmhc_quantity:yeast_display"
            enz_out = ""
        else:
            ep_out = NK_FAMILY_TO_ENDPOINT[raw_rfs[i]]
            enz_out = ""
        keep_idxs.append(i)
        tvals.append(float(tv))
        out_eps.append(ep_out)
        out_enzs.append(enz_out)

    if not keep_idxs:
        return empty
    k_np = np.asarray(keep_idxs, dtype=np.int64)
    sids_k = raw_sids[k_np]
    tvals_np = np.asarray(tvals, dtype=np.float32)
    rg_np = _compute_signed_or_pos_rank_gauss(sids_k, tvals_np, min_group_size=5)

    return _CompactAssayIndex(
        family=family,
        endpoints=out_eps,
        peptides=[raw_peps[i] for i in keep_idxs],
        sample_ids=sids_k,
        study_ids=[raw_studies[i] for i in keep_idxs],
        dataset_ids=[raw_ds[i] for i in keep_idxs],
        units=[raw_units[i] for i in keep_idxs],
        values=tvals_np,
        rank_gauss=rg_np,
        mhc_id_lists=[raw_mids[i] for i in keep_idxs],
        enzymes=out_enzs,
        substrate_ids=raw_subs[k_np],
        source_n=[raw_sn[i] for i in keep_idxs],
        source_c=[raw_sc[i] for i in keep_idxs],
        n_terminus=[raw_nt[i] for i in keep_idxs],
        c_terminus=[raw_ct[i] for i in keep_idxs],
        receptor_families=[raw_rfs[i] for i in keep_idxs],
        ms_assay_by_sample=ms_by_s,
        paradigm_by_sample=par_by_s,
        mhc_by_id=mhc_by_id,
        obs_ids=[raw_obs_ids[i] for i in keep_idxs],
    )


class _FamilyGroupRouter:
    """Cyclic within-sample, same-substrate, and cross-arm 2x2 double-difference router."""

    def __init__(
        self,
        index: _CompactAssayIndex,
        *,
        require_distinct_arms: str = "sample",  # "sample" | "enzyme" | "mhc" | "receptor"
    ) -> None:
        self.index = index
        self.sample_rows: dict[int, list[int]] = {}
        self.sample_sub_rows: dict[tuple[int, int], list[int]] = {}
        self.sample_pep_map: dict[int, dict[str, int]] = {}
        for i in range(len(index)):
            sid = int(index.sample_ids[i])
            self.sample_rows.setdefault(sid, []).append(i)
            sub_id = int(index.substrate_ids[i])
            if sub_id >= 0:
                self.sample_sub_rows.setdefault((sid, sub_id), []).append(i)
            self.sample_pep_map.setdefault(sid, {}).setdefault(index.peptides[i], i)

        self.pair_samples: list[int] = sorted(
            sid for sid, idxs in self.sample_rows.items() if len(idxs) >= 2
        )
        self.group_samples: list[int] = sorted(
            sid for sid, idxs in self.sample_rows.items() if len(idxs) >= 4
        )
        self.same_sub_groups: list[tuple[int, int, list[int]]] = [
            (sid, sub_id, idxs)
            for (sid, sub_id), idxs in sorted(self.sample_sub_rows.items())
            if len(idxs) >= 2
        ]

        # Build cross-arm 2x2 double-difference arm pairs within same (study_id, unit)
        self.dd_arms: list[tuple[int, int, str, str, list[tuple[int, int]]]] = []
        by_study_unit: dict[tuple[str, str], list[int]] = {}
        for sid in self.pair_samples:
            i0 = self.sample_rows[sid][0]
            by_study_unit.setdefault((index.study_ids[i0], index.units[i0]), []).append(sid)
        for (st, u_s), sids in sorted(by_study_unit.items()):
            if len(sids) < 2:
                continue
            s_use = sids[:24]
            for a_i in range(len(s_use)):
                sid_a = s_use[a_i]
                r_a0 = self.sample_rows[sid_a][0]
                for b_i in range(a_i + 1, len(s_use)):
                    sid_b = s_use[b_i]
                    r_b0 = self.sample_rows[sid_b][0]
                    if require_distinct_arms == "enzyme" and (
                        index.enzymes[r_a0] == index.enzymes[r_b0]
                    ):
                        continue
                    if require_distinct_arms == "mhc" and (
                        index.mhc_id_lists[r_a0] == index.mhc_id_lists[r_b0]
                    ):
                        continue
                    if require_distinct_arms == "receptor" and (
                        index.receptor_families[r_a0] == index.receptor_families[r_b0]
                    ):
                        continue
                    map_a = self.sample_pep_map[sid_a]
                    map_b = self.sample_pep_map[sid_b]
                    shared = sorted(set(map_a) & set(map_b))
                    if len(shared) < 2:
                        continue
                    self.dd_arms.append(
                        (sid_a, sid_b, st, u_s, [(map_a[p], map_b[p]) for p in shared])
                    )

        self._deck_pairs = _CyclicDeck(len(self.pair_samples))
        self._deck_groups = _CyclicDeck(len(self.group_samples))
        self._deck_sub = _CyclicDeck(len(self.same_sub_groups))
        self._deck_dd = _CyclicDeck(len(self.dd_arms))

    def covered_observation_ids(
        self,
        *,
        include_groups: bool = True,
        include_same_substrate: bool = True,
        include_within_sample: bool = True,
        include_double_diff: bool = True,
    ) -> frozenset[str]:
        """Return qualified observation IDs participating in active comparison groups (#307)."""
        obs_ids = self.index.obs_ids
        if not obs_ids:
            return frozenset()
        row_idxs: set[int] = set()
        if include_groups:
            for sid in self.group_samples:
                row_idxs.update(self.sample_rows.get(sid, ()))
        if include_within_sample:
            for sid in self.pair_samples:
                row_idxs.update(self.sample_rows.get(sid, ()))
        if include_same_substrate:
            for _, _, idxs in self.same_sub_groups:
                row_idxs.update(idxs)
        if include_double_diff:
            for _, _, _, _, shared_pairs in self.dd_arms:
                for ia, ib in shared_pairs:
                    row_idxs.add(ia)
                    row_idxs.add(ib)
        return frozenset(obs_ids[i] for i in row_idxs if 0 <= i < len(obs_ids) and obs_ids[i])

    def state_dict(self) -> dict[str, Any]:
        return {
            "groups": self._deck_groups.state_dict(),
            "sub": self._deck_sub.state_dict(),
            "pairs": self._deck_pairs.state_dict(),
            "dd": self._deck_dd.state_dict(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if "groups" in state:
            self._deck_groups.load_state_dict(state["groups"])
        if "sub" in state:
            self._deck_sub.load_state_dict(state["sub"])
        if "pairs" in state:
            self._deck_pairs.load_state_dict(state["pairs"])
        if "dd" in state:
            self._deck_dd.load_state_dict(state["dd"])

    def sample_groups(
        self, rng: random.Random, n_groups: int, *, max_items: int = 16
    ) -> list[IndirectAssayGroupBatch]:
        if not self.group_samples or n_groups <= 0:
            return []
        out: list[IndirectAssayGroupBatch] = []
        for gi in self._deck_groups.draw(rng, int(n_groups)):
            sid = self.group_samples[gi]
            idxs = self.sample_rows[sid]
            chosen = rng.sample(idxs, min(int(max_items), len(idxs)))
            items = tuple(self.index.materialize(i) for i in chosen)
            if items:
                out.append(
                    IndirectAssayGroupBatch(
                        family=self.index.family,
                        sample_id=sid,
                        unit=items[0].unit,
                        items=items,
                    )
                )
        return out

    def sample_same_substrate_pairs(
        self, rng: random.Random, n_pairs: int
    ) -> list[IndirectAssayPair]:
        if not self.same_sub_groups or n_pairs <= 0:
            return []
        out: list[IndirectAssayPair] = []
        for gi in self._deck_sub.draw(rng, int(n_pairs)):
            sid, sub_id, idxs = self.same_sub_groups[gi]
            i_r, j_r = rng.sample(idxs, 2)
            it_i = self.index.materialize(i_r)
            it_j = self.index.materialize(j_r)
            out.append(
                IndirectAssayPair(
                    family=self.index.family,
                    item_i=it_i,
                    item_j=it_j,
                    delta=float(it_i.transformed_value - it_j.transformed_value),
                    unit=it_i.unit,
                    sample_id=sid,
                    same_substrate=True,
                    substrate_protein_id=sub_id,
                )
            )
        return out

    def sample_within_sample_pairs(
        self, rng: random.Random, n_pairs: int
    ) -> list[IndirectAssayPair]:
        if not self.pair_samples or n_pairs <= 0:
            return []
        out: list[IndirectAssayPair] = []
        for gi in self._deck_pairs.draw(rng, int(n_pairs)):
            sid = self.pair_samples[gi]
            i_r, j_r = rng.sample(self.sample_rows[sid], 2)
            it_i = self.index.materialize(i_r)
            it_j = self.index.materialize(j_r)
            same_s = (
                it_i.substrate_protein_id is not None
                and it_j.substrate_protein_id is not None
                and it_i.substrate_protein_id == it_j.substrate_protein_id
            )
            out.append(
                IndirectAssayPair(
                    family=self.index.family,
                    item_i=it_i,
                    item_j=it_j,
                    delta=float(it_i.transformed_value - it_j.transformed_value),
                    unit=it_i.unit,
                    sample_id=sid,
                    same_substrate=same_s,
                    substrate_protein_id=it_i.substrate_protein_id if same_s else None,
                )
            )
        return out

    def sample_double_diff_quads(
        self, rng: random.Random, n_quads: int
    ) -> list[IndirectAssayDoubleDiffQuad]:
        if not self.dd_arms or n_quads <= 0:
            return []
        out: list[IndirectAssayDoubleDiffQuad] = []
        for gi in self._deck_dd.draw(rng, int(n_quads)):
            sid_a, sid_b, st, u_s, shared_pairs = self.dd_arms[gi]
            (ia, ib), (ja, jb) = rng.sample(shared_pairs, 2)
            it_ia = self.index.materialize(ia)
            it_ib = self.index.materialize(ib)
            it_ja = self.index.materialize(ja)
            it_jb = self.index.materialize(jb)
            dd = (it_ia.transformed_value - it_ib.transformed_value) - (
                it_ja.transformed_value - it_jb.transformed_value
            )
            out.append(
                IndirectAssayDoubleDiffQuad(
                    family=self.index.family,
                    item_i_a=it_ia,
                    item_i_b=it_ib,
                    item_j_a=it_ja,
                    item_j_b=it_jb,
                    target_dd=float(dd),
                    unit=u_s,
                    sample_id_a=sid_a,
                    sample_id_b=sid_b,
                    study_id=st,
                )
            )
        return out


class IndirectAssaySampler:
    """Unified cyclic sampler across quantitative processing, yeast display, and NK libraries."""

    def __init__(
        self,
        *,
        processing_index: _CompactAssayIndex,
        yeast_index: _CompactAssayIndex,
        nk_index: _CompactAssayIndex,
    ) -> None:
        self.processing = _FamilyGroupRouter(processing_index, require_distinct_arms="enzyme")
        self.yeast = _FamilyGroupRouter(yeast_index, require_distinct_arms="mhc")
        self.nk = _FamilyGroupRouter(nk_index, require_distinct_arms="receptor")

    def summary(self) -> dict[str, int]:
        return {
            "processing_rows": len(self.processing.index),
            "processing_same_substrate_groups": len(self.processing.same_sub_groups),
            "processing_double_diff_arm_pairs": len(self.processing.dd_arms),
            "yeast_rows": len(self.yeast.index),
            "yeast_samples": len(self.yeast.pair_samples),
            "yeast_double_diff_arm_pairs": len(self.yeast.dd_arms),
            "nk_rows": len(self.nk.index),
            "nk_samples": len(self.nk.pair_samples),
            "nk_double_diff_arm_pairs": len(self.nk.dd_arms),
        }

    def covered_yeast_observation_ids(
        self,
        *,
        groups: bool = True,
        within_sample: bool = True,
        double_diff: bool = True,
    ) -> frozenset[str]:
        return self.yeast.covered_observation_ids(
            include_groups=groups,
            include_same_substrate=False,
            include_within_sample=within_sample,
            include_double_diff=double_diff,
        )

    def covered_nk_observation_ids(
        self,
        *,
        groups: bool = True,
        within_sample: bool = True,
        double_diff: bool = True,
    ) -> frozenset[str]:
        return self.nk.covered_observation_ids(
            include_groups=groups,
            include_same_substrate=False,
            include_within_sample=within_sample,
            include_double_diff=double_diff,
        )

    def covered_processing_observation_ids(
        self,
        *,
        groups: bool = True,
        same_substrate: bool = True,
        within_sample: bool = True,
        double_diff: bool = True,
    ) -> frozenset[str]:
        return self.processing.covered_observation_ids(
            include_groups=groups,
            include_same_substrate=same_substrate,
            include_within_sample=within_sample,
            include_double_diff=double_diff,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "processing": self.processing.state_dict(),
            "yeast": self.yeast.state_dict(),
            "nk": self.nk.state_dict(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if "processing" in state:
            self.processing.load_state_dict(state["processing"])
        if "yeast" in state:
            self.yeast.load_state_dict(state["yeast"])
        if "nk" in state:
            self.nk.load_state_dict(state["nk"])

    @classmethod
    def from_tables(
        cls,
        *,
        mhc_table: Any | None = None,
        samples_table: Any,
        processing_table: Any | None = None,
        pmhc_table: Any | None = None,
        receptor_table: Any | None = None,
        peptide_mappings_table: Any | None = None,
        policy: HitlistV2LoadPolicy | None = None,
        protected: Any | None = None,
        mhc_by_id: Mapping[int, MHCInput] | None = None,
        pmap_idx: Any | None = None,
    ) -> IndirectAssaySampler:
        pol = policy if policy is not None else HitlistV2LoadPolicy()
        canon_splits = {
            _normalize_split_request(s, allow_test_split=bool(pol.allow_test_split))
            for s in pol.splits
            if str(s).strip()
        }
        apply_train_embargo = bool("train" in canon_splits)
        if mhc_by_id is None:
            mhc_by_id_eff: Mapping[int, MHCInput] = _load_v2_mhc_catalog(mhc_table)[0]
        else:
            mhc_by_id_eff = mhc_by_id
        excl_pref = tuple(str(s).strip().lower() for s in pol.exclude_mhc_species if str(s).strip())
        excl_mhc_ids = {
            mid
            for mid, m_obj in mhc_by_id_eff.items()
            if any(
                str(m_obj.species1 or "").strip().lower().startswith(p)
                or str(m_obj.species2 or "").strip().lower().startswith(p)
                for p in excl_pref
            )
        }
        samples_filt = _filter_samples_table(samples_table, pol)
        samples_filt, _ = HitlistMSProtocolNormalizer.normalize_alkylation_column(
            samples_filt, stream_name="class1_elution_ms"
        )
        is_val_req = bool(canon_splits == {"validation"})
        il_holdout_set = _norm_v2_il_holdout_modalities(pol.il_holdout_modalities)
        samples_il_val = (
            HitlistMSProtocolNormalizer.normalize_alkylation_column(
                _filter_samples_table(samples_table, pol, extra_splits=("train",)),
                stream_name="class1_elution_ms",
            )[0]
            if (is_val_req and bool(il_holdout_set))
            else samples_filt
        )
        ms_by_s, par_by_s = _extract_ms_assay_by_sample(samples_il_val)
        pmap_idx_eff = (
            pmap_idx if pmap_idx is not None else _PrimaryMappingIndex(peptide_mappings_table)
        )

        def _prep(
            raw_tbl: Any | None,
            *,
            modality: str,
            include_mhc: bool,
            attach_flanks: bool,
        ) -> Any | None:
            use_il_s = is_val_req and (modality in il_holdout_set)
            s_tbl = samples_il_val if use_il_s else samples_filt
            if raw_tbl is None or int(raw_tbl.num_rows) == 0 or int(s_tbl.num_rows) == 0:
                return None
            import pyarrow.compute as _pc_mod

            pc: Any = _pc_mod
            sids_arr = s_tbl["sample_id"].combine_chunks()
            m_in = pc.fill_null(pc.is_in(raw_tbl["sample_id"], value_set=sids_arr), False)
            sub = raw_tbl.filter(m_in).combine_chunks()
            if int(sub.num_rows) == 0:
                return None
            joined = _join_samples_columns(sub, s_tbl, include_sample_mhc_fallback=include_mhc)
            joined = _apply_v2_il_holdout_filter(
                joined,
                modality=modality,
                canon_splits=canon_splits,
                policy=pol,
            )
            if attach_flanks:
                joined, _ = pmap_idx_eff.attach_to_table(joined)
            return joined

        proc_j = _prep(
            processing_table,
            modality="antigen_processing",
            include_mhc=False,
            attach_flanks=True,
        )
        pmhc_j = _prep(
            pmhc_table,
            modality="yeast_display_binding",
            include_mhc=True,
            attach_flanks=False,
        )
        rec_j = _prep(
            receptor_table,
            modality="nk_receptor_binding",
            include_mhc=True,
            attach_flanks=False,
        )

        proc_idx = _build_family_index(
            proc_j,
            family="processing",
            mhc_by_id=mhc_by_id_eff,
            ms_by_s=ms_by_s,
            par_by_s=par_by_s,
            min_peptide_len=pol.min_peptide_len,
            protected=protected,
            apply_train_embargo=apply_train_embargo,
        )
        yeast_idx = _build_family_index(
            pmhc_j,
            family="yeast_display",
            mhc_by_id=mhc_by_id_eff,
            ms_by_s=ms_by_s,
            par_by_s=par_by_s,
            min_peptide_len=pol.min_peptide_len,
            excluded_mhc_ids=excl_mhc_ids,
            exclude_prefixes=excl_pref,
            protected=protected,
            apply_train_embargo=apply_train_embargo,
        )
        nk_idx = _build_family_index(
            rec_j,
            family="nk_receptor",
            mhc_by_id=mhc_by_id_eff,
            ms_by_s=ms_by_s,
            par_by_s=par_by_s,
            min_peptide_len=pol.min_peptide_len,
            excluded_mhc_ids=excl_mhc_ids,
            exclude_prefixes=excl_pref,
            protected=protected,
            apply_train_embargo=apply_train_embargo,
        )
        return cls(processing_index=proc_idx, yeast_index=yeast_idx, nk_index=nk_idx)

    @classmethod
    def from_hitlist_v2_release(
        cls,
        release_dir: str | Path,
        *,
        policy: HitlistV2LoadPolicy | None = None,
        protected: Any | None = None,
        shared_ctx: Any | None = None,
    ) -> IndirectAssaySampler:
        d = Path(release_dir)
        if shared_ctx is None and not is_hitlist_v2_release_dir(d):
            raise FileNotFoundError(f"Not a valid Hitlist v2 release directory: {d}")
        pol = policy if policy is not None else HitlistV2LoadPolicy()
        for s in pol.splits:
            if str(s).strip():
                _normalize_split_request(s, allow_test_split=bool(pol.allow_test_split))
        rel = (
            shared_ctx.rel
            if shared_ctx is not None
            else _open_v2_release(d, verify_checksums=bool(pol.verify_manifest_checksums))
        )
        samples_raw = shared_ctx.samples_table if shared_ctx is not None else rel.samples
        canon_splits = {
            _normalize_split_request(s, allow_test_split=bool(pol.allow_test_split))
            for s in pol.splits
            if str(s).strip()
        }
        is_val_req = bool(canon_splits == {"validation"})
        il_holdout_set = _norm_v2_il_holdout_modalities(pol.il_holdout_modalities)
        samples_base = (
            _filter_samples_table(samples_raw, pol, extra_splits=("train",))
            if (is_val_req and bool(il_holdout_set))
            else _filter_samples_table(samples_raw, pol)
        )
        sids_arr = samples_base["sample_id"].combine_chunks()
        return cls.from_tables(
            mhc_table=None if shared_ctx is not None else rel.mhc,
            samples_table=samples_base,
            processing_table=_read_v2_fact(rel, "processing_assays", sample_ids=sids_arr),
            pmhc_table=_read_v2_fact(rel, "pmhc_assays", sample_ids=sids_arr),
            receptor_table=_read_v2_fact(rel, "receptor_assays", sample_ids=sids_arr),
            peptide_mappings_table=(
                None if shared_ctx is not None else _read_v2_optional_peptide_mappings(rel)
            ),
            policy=pol,
            protected=protected,
            mhc_by_id=shared_ctx.mhc_by_id if shared_ctx is not None else None,
            pmap_idx=shared_ctx.pmap_idx if shared_ctx is not None else None,
        )

    def sample_bundle(
        self,
        rng: random.Random,
        *,
        n_groups_per_family: int = 2,
        max_items_per_group: int = 12,
        n_processing_same_substrate: int = 16,
        n_pairs_per_family: int = 16,
        n_quads_per_family: int = 8,
    ) -> IndirectAssayBatch:
        return IndirectAssayBatch(
            processing_groups=tuple(
                self.processing.sample_groups(
                    rng, n_groups_per_family, max_items=max_items_per_group
                )
            ),
            processing_same_substrate_pairs=tuple(
                self.processing.sample_same_substrate_pairs(rng, n_processing_same_substrate)
            ),
            processing_within_sample_pairs=tuple(
                self.processing.sample_within_sample_pairs(rng, n_pairs_per_family)
            ),
            processing_double_diff_quads=tuple(
                self.processing.sample_double_diff_quads(rng, n_quads_per_family)
            ),
            yeast_groups=tuple(
                self.yeast.sample_groups(rng, n_groups_per_family, max_items=max_items_per_group)
            ),
            yeast_within_sample_pairs=tuple(
                self.yeast.sample_within_sample_pairs(rng, n_pairs_per_family)
            ),
            yeast_double_diff_quads=tuple(
                self.yeast.sample_double_diff_quads(rng, n_quads_per_family)
            ),
            nk_groups=tuple(
                self.nk.sample_groups(rng, n_groups_per_family, max_items=max_items_per_group)
            ),
            nk_within_sample_pairs=tuple(
                self.nk.sample_within_sample_pairs(rng, n_pairs_per_family)
            ),
            nk_double_diff_quads=tuple(self.nk.sample_double_diff_quads(rng, n_quads_per_family)),
        )


def deduplicate_direct_pool_against_indirect(
    pool: Any,
    covered_ids: Iterable[str],
    *,
    stream_name: str,
) -> tuple[Any, dict[str, Any]]:
    """Drop ONLY direct observations whose qualified IDs are covered by active comparisons (#307).

    Preserves unrelated endpoints (e.g. ``peptide_microarray_fluorescence``), singletons, and
    censored-only samples that are not represented in indirect comparison groups.
    """
    cov_set = {str(x).strip() for x in covered_ids if str(x or "").strip()}
    if pool is None or len(pool) == 0:
        return pool, {
            "stream": str(stream_name),
            "before": 0,
            "covered_ids_provided": len(cov_set),
            "removed_overlap": 0,
            "retained_direct": 0,
            "status": "empty_pool",
        }
    n_before = len(pool)
    if not cov_set:
        return pool, {
            "stream": str(stream_name),
            "before": n_before,
            "covered_ids_provided": 0,
            "removed_overlap": 0,
            "retained_direct": n_before,
            "status": "no_covered_ids_retained_all",
        }

    # Fast columnar path for ArrowObservationPool / ArrowPoolView
    has_col_fn = getattr(pool, "has_column", None)
    col_pylist_fn = getattr(pool, "column_pylist", None)
    view_fn = getattr(pool, "view", None)
    if callable(has_col_fn) and callable(col_pylist_fn):
        obs_col: list[Any] | None = None
        if has_col_fn("observation_id"):
            obs_col = list(col_pylist_fn("observation_id"))
        elif has_col_fn("obs_id"):
            obs_col = list(col_pylist_fn("obs_id"))
        if obs_col is not None and len(obs_col) == n_before:
            keep_idxs = [
                i for i, oid in enumerate(obs_col) if str(oid or "").strip() not in cov_set
            ]
            n_after = len(keep_idxs)
            n_removed = n_before - n_after
            if n_removed == 0:
                out_pool = pool
            elif callable(view_fn):
                out_pool = view_fn(np.asarray(keep_idxs, dtype=np.int32))
            elif hasattr(pool, "_pool") and hasattr(pool, "_raw_indices"):
                raw_arr = np.asarray(pool._raw_indices, dtype=np.int32)
                out_pool = pool._pool.view(raw_arr[np.asarray(keep_idxs, dtype=np.int64)])
            else:
                out_pool = [pool[i] for i in keep_idxs]
            return out_pool, {
                "stream": str(stream_name),
                "before": n_before,
                "covered_ids_provided": len(cov_set),
                "removed_overlap": n_removed,
                "retained_direct": n_after,
                "status": (
                    "deduplicated_all_covered"
                    if n_after == 0
                    else ("deduplicated_partial" if n_removed > 0 else "disjoint_retained_all")
                ),
            }

    # Generic Sequence[Observation] fallback
    kept: list[Any] = []
    n_removed = 0
    for obs in pool:
        oid = str(getattr(obs, "observation_id", None) or "").strip()
        if oid and oid in cov_set:
            n_removed += 1
            continue
        kept.append(obs)
    n_after = len(kept)
    return kept, {
        "stream": str(stream_name),
        "before": n_before,
        "covered_ids_provided": len(cov_set),
        "removed_overlap": n_removed,
        "retained_direct": n_after,
        "status": (
            "deduplicated_all_covered"
            if n_after == 0
            else ("deduplicated_partial" if n_removed > 0 else "disjoint_retained_all")
        ),
    }


def deduplicate_run_buckets_against_indirect(
    run_buckets: Sequence[Sequence[Any]],
    covered_ids: Iterable[str],
    *,
    stream_name: str,
) -> tuple[list[Any], dict[str, Any]]:
    """Deduplicate per-run ``w11_run_buckets`` at the observation-ID level (#307)."""
    cov_set = {str(x).strip() for x in covered_ids if str(x or "").strip()}
    total_before = sum(len(b) for b in run_buckets)
    if not run_buckets or not cov_set:
        return list(run_buckets), {
            "stream": str(stream_name),
            "before": total_before,
            "covered_ids_provided": len(cov_set),
            "removed_overlap": 0,
            "retained_direct": total_before,
            "buckets_before": len(run_buckets),
            "buckets_after": len(run_buckets),
            "status": "no_covered_ids_retained_all" if total_before > 0 else "empty_pool",
        }
    out_buckets: list[Any] = []
    total_removed = 0
    total_retained = 0
    for bucket in run_buckets:
        filt, rec = deduplicate_direct_pool_against_indirect(
            bucket, cov_set, stream_name=stream_name
        )
        total_removed += int(rec["removed_overlap"])
        if len(filt) > 0:
            out_buckets.append(filt)
            total_retained += len(filt)
    return out_buckets, {
        "stream": str(stream_name),
        "before": total_before,
        "covered_ids_provided": len(cov_set),
        "removed_overlap": total_removed,
        "retained_direct": total_retained,
        "buckets_before": len(run_buckets),
        "buckets_after": len(out_buckets),
        "status": (
            "deduplicated_all_covered"
            if total_retained == 0
            else ("deduplicated_partial" if total_removed > 0 else "disjoint_retained_all")
        ),
    }


__all__ = [
    "IndirectAssayBatch",
    "IndirectAssayDoubleDiffQuad",
    "IndirectAssayGroupBatch",
    "IndirectAssayItem",
    "IndirectAssayPair",
    "IndirectAssaySampler",
    "NK_FAMILY_TO_ENDPOINT",
    "NK_QUANT_UNITS",
    "PROCESSING_LINEAR_UNITS",
    "PROCESSING_QUANT_ENDPOINTS",
    "PROCESSING_QUANT_UNITS",
    "PROCESSING_RANK_ONLY_UNITS",
    "YEAST_CONTINUOUS_UNITS",
    "YEAST_QUANT_UNITS",
    "YEAST_RANK_ONLY_UNITS",
    "deduplicate_direct_pool_against_indirect",
    "deduplicate_run_buckets_against_indirect",
    "default_deadband_for_unit",
    "is_rank_only_assay_unit",
    "transform_assay_value",
]
