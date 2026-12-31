"""Indirect MS intensity pair, quad, Rank-Gauss, and LoD-margin builders (#243).

Constructs nuisance-cancelling supervision batches directly from Hitlist v2 releases
(``mhc_ms_peptides.parquet``, ``bulk_ms_peptides.parquet``, ``peptide_mappings.parquet``,
``samples.parquet``, ``mhc.parquet``, ``contrasts.parquet``) without fitting per-run
gain tables:

  1. Within-sample same-protein pairs on ``bulk_ms_peptides`` (pure flyability ``g_theta``)
     and ``mhc_ms_peptides`` (cancels run gain ``b_s`` AND source protein abundance ``E_p``).
  2. Within-sample groups & pairs for closed-form per-``sample_id`` offset + ``reported_lloq``
     Tobit bounds, deadbanded Bradley-Terry ranking, and Huber log-ratios.
  3. Vectorized within-sample Rank-Gauss normal scores ``Phi^-1(rank / (N_s + 1))``.
  4. 2x2 cross-arm double-difference quads ``(i, j) x (arm_a, arm_b)`` cancelling BOTH
     peptide flyability ``g_theta(i), g_theta(j)`` AND arm/run gains ``b_a, b_b``.
  5. Detected-vs-below-LoD asymmetric margin pairs weighted strictly by ``lod_basis``
     (``reported_lloq`` = 1.0 vs ``empirical_run_min`` = 0.15).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path
import random
from typing import Any

import numpy as np

from .corpus_loader import (
    _filter_table_by_protected,
    _holdout_species_keep_mask,
    _normalize_split_request,
)
from .hitlist_normalizer import HitlistMSProtocolNormalizer
from .hitlist_v2_loader import (
    HitlistV2LoadPolicy,
    _filter_samples_table,
    _join_samples_columns,
    _load_v2_mhc_catalog,
    _open_v2_release,
    _PrimaryMappingIndex,
    _read_v2_contrasts,
    _read_v2_fact,
    _read_v2_optional_peptide_mappings,
    compute_ms_task_eligibility,
    is_hitlist_v2_release_dir,
)
from .modular import MHCInput

LINEAR_MS_INTENSITY_UNITS: frozenset[str] = frozenset(
    {
        "arbitrary_intensity",
        "peak_area",
        "peak_intensity",
        "tmt_reporter_intensity",
        "relative_abundance",
        "fmol",
        "copies_per_cell",
    }
)
RANK_ONLY_MS_INTENSITY_UNITS: frozenset[str] = frozenset({"psm_count"})
COMPRESSED_MS_INTENSITY_UNITS: frozenset[str] = frozenset({"tmt_reporter_intensity"})
ABSOLUTE_MS_INTENSITY_UNITS: frozenset[str] = frozenset({"copies_per_cell", "fmol"})
EXCLUDED_RELATIVE_INTENSITY_UNITS: frozenset[str] = frozenset(
    {"log2_fold_change", "ratio_or_fold_change"}
)
VALID_MS_INTENSITY_UNITS: frozenset[str] = LINEAR_MS_INTENSITY_UNITS | RANK_ONLY_MS_INTENSITY_UNITS

DEFAULT_LOD_BASIS_WEIGHTS: dict[str, float] = {
    "reported_lloq": 1.0,
    "empirical_run_min": 0.15,
    "unreported_not_detected": 0.0,
    "not_applicable": 0.0,
}


def compute_within_sample_rank_gauss(
    sample_ids: Sequence[int] | np.ndarray,
    intensities: Sequence[float] | np.ndarray,
    *,
    min_group_size: int = 5,
    allow_nonpositive: bool = False,
) -> np.ndarray:
    """Compute exact tie-averaged within-sample Rank-Gauss normal scores ``Phi^-1(r/(N_s+1))``.

    Vectorized ``O(N log N)`` C/NumPy sort grouped by ``sample_id``. Invariant to any
    strictly monotone per-sample instrument transform (gain, saturation, TMT compression).
    When ``allow_nonpositive=False`` (default, MS intensities), non-positive values return
    ``NaN``; when ``allow_nonpositive=True``, all finite values (including signed
    ``log2_enrichment`` or ``0.0`` selection rounds) are ranked natively without shifting.
    """
    from scipy.special import ndtri

    sids = np.asarray(sample_ids, dtype=np.int64)
    vals = np.asarray(intensities, dtype=np.float64)
    n = len(vals)
    out = np.full(n, np.nan, dtype=np.float32)
    if n == 0:
        return out
    valid = np.isfinite(vals) if allow_nonpositive else (np.isfinite(vals) & (vals > 0.0))
    if not bool(valid.any()):
        return out

    v_idx = np.flatnonzero(valid)
    v_sids = sids[v_idx]
    v_vals = vals[v_idx]
    order = np.lexsort((v_vals, v_sids))
    s_sorted = v_sids[order]
    val_sorted = v_vals[order]
    orig_sorted = v_idx[order]

    boundaries = np.flatnonzero(np.concatenate(([True], s_sorted[1:] != s_sorted[:-1], [True])))
    for b0, b1 in zip(boundaries[:-1], boundaries[1:], strict=True):
        cnt = int(b1 - b0)
        if cnt < int(min_group_size):
            continue
        seg_vals = val_sorted[b0:b1]
        ranks = np.arange(1, cnt + 1, dtype=np.float64)
        if cnt > 1 and bool((seg_vals[1:] == seg_vals[:-1]).any()):
            i = 0
            while i < cnt:
                j = i + 1
                while j < cnt and seg_vals[j] == seg_vals[i]:
                    j += 1
                if j > i + 1:
                    ranks[i:j] = 0.5 * (i + 1 + j)
                i = j
        u = ranks / float(cnt + 1)
        out[orig_sorted[b0:b1]] = ndtri(u).astype(np.float32)
    return out


def infer_ms_paradigm(ms_assay: Mapping[str, str]) -> str:
    """Resolve canonical Presto MS paradigm ``dda|dia|targeted|unknown`` from ``ms_assay``."""
    acq = str(ms_assay.get("acquisition_scheme") or "").strip().lower()
    if acq in ("dia", "dia_pasef"):
        return "dia"
    if acq in ("dda", "dda_pasef"):
        return "dda"
    if acq in ("targeted_ms2", "prm", "srm", "mrm"):
        return "targeted"
    return "unknown"


@dataclass(frozen=True)
class WithinSampleMSItem:
    """Single detected or below-LoD MS peptide record for indirect intensity objectives."""

    peptide: str
    sample_id: int
    study_id: str
    dataset_id: str
    intensity_unit: str
    detected: bool
    log10_intensity: float | None
    lod_log10: float | None
    lod_basis: str
    rank_gauss: float | None
    mhc_inputs: tuple[MHCInput, ...] = ()
    ms_assay: dict[str, str] = field(default_factory=dict)
    paradigm: str = "unknown"
    precursor_charge: int | None = None
    protein_id: int | None = None
    source_n: str = ""
    source_c: str = ""
    n_terminus: bool | None = None
    c_terminus: bool | None = None
    is_bulk: bool = False
    interventions: dict[str, str] = field(default_factory=dict)
    cytokines: dict[str, str] = field(default_factory=dict)
    components: dict[str, str] = field(default_factory=dict)
    cell_type: str | None = None
    preparation: dict[str, float] = field(default_factory=dict)
    preparation_units: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class WithinSampleGroupBatch:
    """Subset of observations sharing a single ``sample_id`` for offset/Tobit/Rank-Gauss."""

    sample_id: int
    intensity_unit: str
    items: tuple[WithinSampleMSItem, ...]
    is_bulk: bool = False


@dataclass(frozen=True)
class WithinSampleIntensityPair:
    """Pair ``(item_i, item_j)`` within the same ``sample_id`` (optionally same ``protein_id``)."""

    item_i: WithinSampleMSItem
    item_j: WithinSampleMSItem
    delta_log10: float
    intensity_unit: str
    sample_id: int
    same_protein: bool
    protein_id: int | None = None
    is_bulk: bool = False


@dataclass(frozen=True)
class DoubleDifferenceQuad:
    """2x2 quad ``(i, j) x (arm_a, arm_b)`` cancelling both flyability and arm run gains."""

    item_i_a: WithinSampleMSItem
    item_i_b: WithinSampleMSItem
    item_j_a: WithinSampleMSItem
    item_j_b: WithinSampleMSItem
    target_dd_log10: float
    intensity_unit: str
    sample_id_a: int
    sample_id_b: int
    study_id: str


@dataclass(frozen=True)
class AsymmetricLoDPair:
    """Detected peptide ``i`` paired with below-LoD peptide ``j`` in the same ``sample_id``."""

    detected_item: WithinSampleMSItem
    below_lod_item: WithinSampleMSItem
    margin_log10: float
    intensity_unit: str
    lod_basis: str
    basis_weight: float
    same_protein: bool
    sample_id: int
    is_bulk: bool = False


@dataclass(frozen=True)
class IndirectMSIntensityBatch:
    """Unified per-step batch consumed by ``compute_v8_indirect_ms_intensity_loss``."""

    within_sample_groups: tuple[WithinSampleGroupBatch, ...] = ()
    bulk_same_protein_pairs: tuple[WithinSampleIntensityPair, ...] = ()
    mhc_same_protein_pairs: tuple[WithinSampleIntensityPair, ...] = ()
    within_sample_pairs: tuple[WithinSampleIntensityPair, ...] = ()
    double_diff_quads: tuple[DoubleDifferenceQuad, ...] = ()
    asymmetric_lod_pairs: tuple[AsymmetricLoDPair, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (
            self.within_sample_groups
            or self.bulk_same_protein_pairs
            or self.mhc_same_protein_pairs
            or self.within_sample_pairs
            or self.double_diff_quads
            or self.asymmetric_lod_pairs
        )


class _CyclicDeck:
    """Lightweight without-replacement cyclic permutation deck over integer indices."""

    def __init__(self, n: int) -> None:
        self._n = int(n)
        self._order: list[int] = list(range(self._n))
        self._pos = self._n  # forces initial shuffle on first draw

    def __len__(self) -> int:
        return self._n

    def draw(self, rng: random.Random, k: int) -> list[int]:
        if self._n <= 0 or k <= 0:
            return []
        out: list[int] = []
        while len(out) < k:
            if self._pos >= self._n:
                rng.shuffle(self._order)
                self._pos = 0
            take = min(k - len(out), self._n - self._pos)
            out.extend(self._order[self._pos : self._pos + take])
            self._pos += take
        return out

    def state_dict(self) -> dict[str, Any]:
        return {"n": self._n, "order": list(self._order), "pos": int(self._pos)}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if int(state.get("n", -1)) != self._n:
            raise ValueError(
                f"_CyclicDeck length mismatch on resume: checkpoint n={state.get('n')!r} "
                f"vs active n={self._n}."
            )
        self._order = [int(x) for x in state["order"]]
        self._pos = int(state["pos"])


@dataclass
class _CompactMSTableIndex:
    """Columnar in-memory index over MS intensity records with O(1) item materialization."""

    peptides: list[str]
    sample_ids: np.ndarray
    study_ids: list[str]
    dataset_ids: list[str]
    intensity_units: list[str]
    detected: np.ndarray
    log10_intensity: np.ndarray
    lod_log10: np.ndarray
    lod_basis: list[str]
    rank_gauss: np.ndarray
    precursor_charges: list[int | None]
    protein_ids: np.ndarray
    source_n: list[str]
    source_c: list[str]
    n_terminus: list[bool | None]
    c_terminus: list[bool | None]
    mhc_id_lists: list[tuple[int, ...]]
    ms_assay_by_sample: dict[int, dict[str, str]]
    paradigm_by_sample: dict[int, str]
    mhc_by_id: Mapping[int, MHCInput]
    is_bulk: bool
    bio_ctx_by_sample: dict[int, dict[str, Any]] = field(default_factory=dict)
    bio_sig_by_sample: dict[int, tuple[Any, ...]] = field(default_factory=dict)
    obs_ids: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.peptides)

    def materialize(self, idx: int) -> WithinSampleMSItem:
        i = int(idx)
        sid = int(self.sample_ids[i])
        l_int = float(self.log10_intensity[i])
        l_lod = float(self.lod_log10[i])
        rg_v = float(self.rank_gauss[i])
        pid_v = int(self.protein_ids[i])
        ms_a = self.ms_assay_by_sample.get(sid, {})
        bio = self.bio_ctx_by_sample.get(sid) or {}
        mhc_objs = (
            tuple(self.mhc_by_id[m] for m in self.mhc_id_lists[i] if m in self.mhc_by_id)
            if not self.is_bulk
            else ()
        )
        return WithinSampleMSItem(
            peptide=self.peptides[i],
            sample_id=sid,
            study_id=self.study_ids[i],
            dataset_id=self.dataset_ids[i],
            intensity_unit=self.intensity_units[i],
            detected=bool(self.detected[i]),
            log10_intensity=l_int if math.isfinite(l_int) else None,
            lod_log10=l_lod if math.isfinite(l_lod) else None,
            lod_basis=self.lod_basis[i],
            rank_gauss=rg_v if math.isfinite(rg_v) else None,
            mhc_inputs=mhc_objs,
            ms_assay=ms_a,
            paradigm=self.paradigm_by_sample.get(sid, "unknown"),
            precursor_charge=self.precursor_charges[i],
            protein_id=pid_v if pid_v >= 0 else None,
            source_n=self.source_n[i],
            source_c=self.source_c[i],
            n_terminus=self.n_terminus[i],
            c_terminus=self.c_terminus[i],
            is_bulk=self.is_bulk,
            interventions=dict(bio.get("interventions") or {}),
            cytokines=dict(bio.get("cytokines") or {}),
            components=dict(bio.get("components") or {}),
            cell_type=bio.get("cell_type"),
            preparation=dict(bio.get("preparation") or {}),
            preparation_units=dict(bio.get("preparation_units") or {}),
        )


def _extract_bio_context_by_sample(
    samples_table: Any,
) -> tuple[dict[int, dict[str, Any]], dict[int, tuple[Any, ...]]]:
    """Extract per-sample biological perturbation/cytokine/component state + offline signatures."""
    from .biological_context import extract_sample_biology_by_id

    return extract_sample_biology_by_id(samples_table)


def _extract_ms_assay_by_sample(
    samples_table: Any,
) -> tuple[dict[int, dict[str, str]], dict[int, str]]:
    from .biological_context import extract_ms_assay_by_sample

    return extract_ms_assay_by_sample(samples_table)


def _build_compact_ms_index(
    table: Any,
    *,
    mhc_by_id: Mapping[int, MHCInput],
    ms_assay_by_sample: dict[int, dict[str, str]],
    paradigm_by_sample: dict[int, str],
    bio_ctx_by_sample: dict[int, dict[str, Any]] | None = None,
    bio_sig_by_sample: dict[int, tuple[Any, ...]] | None = None,
    is_bulk: bool,
    min_peptide_len: int = 5,
    excluded_mhc_ids: set[int] | frozenset[int] = frozenset(),
    exclude_prefixes: tuple[str, ...] = (),
    protected: Any | None = None,
    apply_train_embargo: bool = True,
) -> _CompactMSTableIndex:
    """Filter raw v2 MS table in C++ and pack compact columnar arrays for O(1) sampling."""
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    bio_ctx_map = dict(bio_ctx_by_sample) if bio_ctx_by_sample is not None else {}
    bio_sig_map = dict(bio_sig_by_sample) if bio_sig_by_sample is not None else {}
    empty = _CompactMSTableIndex(
        peptides=[],
        sample_ids=np.empty(0, dtype=np.int64),
        study_ids=[],
        dataset_ids=[],
        intensity_units=[],
        detected=np.empty(0, dtype=bool),
        log10_intensity=np.empty(0, dtype=np.float32),
        lod_log10=np.empty(0, dtype=np.float32),
        lod_basis=[],
        rank_gauss=np.empty(0, dtype=np.float32),
        precursor_charges=[],
        protein_ids=np.empty(0, dtype=np.int64),
        source_n=[],
        source_c=[],
        n_terminus=[],
        c_terminus=[],
        mhc_id_lists=[],
        ms_assay_by_sample=ms_assay_by_sample,
        paradigm_by_sample=paradigm_by_sample,
        mhc_by_id=mhc_by_id,
        is_bulk=is_bulk,
        bio_ctx_by_sample=bio_ctx_map,
        bio_sig_by_sample=bio_sig_map,
        obs_ids=[],
    )
    if table is None or int(table.num_rows) == 0:
        return empty
    names = set(table.schema.names)
    if not {"peptide", "sample_id", "intensity"} <= names:
        return empty

    n0 = int(table.num_rows)
    peps = pc.utf8_upper(
        pc.utf8_trim_whitespace(pc.fill_null(table["peptide"].cast(pa.string()), ""))
    )
    keep = pc.and_(
        pc.greater_equal(pc.utf8_length(peps), int(min_peptide_len)),
        pc.match_substring_regex(peps, "^[ACDEFGHIKLMNPQRSTVWY]+$"),
    )
    if "is_primary_precursor" in names:
        keep = pc.and_(keep, pc.fill_null(table["is_primary_precursor"].cast(pa.bool_()), True))
    if "is_potential_contaminant" in names:
        keep = pc.and_(
            keep, pc.invert(pc.fill_null(table["is_potential_contaminant"].cast(pa.bool_()), False))
        )
    if "is_predicted_restriction" in names:
        keep = pc.and_(
            keep, pc.invert(pc.fill_null(table["is_predicted_restriction"].cast(pa.bool_()), False))
        )

    # Enforce task-specific eligibility_status, synthetic-calibration, differential-summary,
    # and control/decoy role guards (#299)
    ms_elig = compute_ms_task_eligibility(table, table_role="bulk_ms" if is_bulk else "mhc_ms")

    # Filter to valid single-sample intensity units (excluding log2_fold_change / ratios!)
    if "intensity_unit" in names:
        iu = pc.utf8_lower(
            pc.utf8_trim_whitespace(pc.fill_null(table["intensity_unit"].cast(pa.string()), ""))
        )
        keep = pc.and_(keep, pc.is_in(iu, value_set=pa.array(sorted(VALID_MS_INTENSITY_UNITS))))

    det_c = (
        pc.fill_null(table["detected"].cast(pa.bool_()), True)
        if "detected" in names
        else pa.array([True] * n0, type=pa.bool_())
    )
    int_f = table["intensity"].cast(pa.float64())
    det_valid = pc.and_(
        pc.and_(det_c, ms_elig["abundance_role_ok"]),
        pc.fill_null(pc.and_(pc.is_finite(int_f), pc.greater(int_f, 0.0)), False),
    )
    if "lod_value" in names and "lod_basis" in names:
        lod_f = table["lod_value"].cast(pa.float64())
        lb = pc.utf8_lower(
            pc.utf8_trim_whitespace(pc.fill_null(table["lod_basis"].cast(pa.string()), ""))
        )
        lod_valid = pc.and_(
            pc.and_(pc.invert(det_c), ms_elig["lloq_role_ok"]),
            pc.and_(
                pc.is_in(lb, value_set=pa.array(["reported_lloq", "empirical_run_min"])),
                pc.fill_null(pc.and_(pc.is_finite(lod_f), pc.greater(lod_f, 0.0)), False),
            ),
        )
    else:
        lod_valid = pa.array([False] * n0, type=pa.bool_())
    keep = pc.and_(keep, pc.or_(det_valid, lod_valid))

    if not is_bulk and "mhc_ids" in names:
        keep = pc.and_(keep, pc.greater(pc.list_value_length(table["mhc_ids"]), 0))
    if not is_bulk and exclude_prefixes and apply_train_embargo:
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

    _ms_prefix = "bulk_ms" if is_bulk else "mhc_ms"
    if "observation_id" in snames:
        obs_id_list = [
            (
                str(x).strip()
                if (x is not None and ":" in str(x).strip())
                else (
                    f"{_ms_prefix}:{str(x).strip()}" if (x is not None and str(x).strip()) else ""
                )
            )
            for x in sub["observation_id"].cast(pa.string()).to_pylist()
        ]
    elif "obs_id" in snames:
        obs_id_list = [
            (
                str(x).strip()
                if (x is not None and ":" in str(x).strip())
                else (
                    f"{_ms_prefix}:{str(x).strip()}" if (x is not None and str(x).strip()) else ""
                )
            )
            for x in sub["obs_id"].cast(pa.string()).to_pylist()
        ]
    else:
        obs_id_list = [""] * n
    pep_list = [str(x or "").strip().upper() for x in sub["peptide"].cast(pa.string()).to_pylist()]
    sids_np = np.asarray(
        sub["sample_id"].cast(pa.int64()).to_numpy(zero_copy_only=False), dtype=np.int64
    )
    study_list = (
        [str(x or "").strip() for x in sub["study_id"].cast(pa.string()).to_pylist()]
        if "study_id" in snames
        else [""] * n
    )
    ds_list = (
        [str(x or "").strip() for x in sub["dataset_id"].cast(pa.string()).to_pylist()]
        if "dataset_id" in snames
        else [""] * n
    )
    unit_list = (
        [
            str(x or "arbitrary_intensity").strip().lower()
            for x in sub["intensity_unit"].cast(pa.string()).to_pylist()
        ]
        if "intensity_unit" in snames
        else ["arbitrary_intensity"] * n
    )
    det_np = (
        np.asarray(
            pc.fill_null(sub["detected"].cast(pa.bool_()), True).to_numpy(zero_copy_only=False),
            dtype=bool,
        )
        if "detected" in snames
        else np.ones(n, dtype=bool)
    )
    raw_int_np = np.asarray(
        sub["intensity"].cast(pa.float64()).to_numpy(zero_copy_only=False), dtype=np.float64
    )
    log10_int_np = np.full(n, np.nan, dtype=np.float32)
    pos_int = det_np & np.isfinite(raw_int_np) & (raw_int_np > 0.0)
    log10_int_np[pos_int] = np.log10(raw_int_np[pos_int]).astype(np.float32)

    lod_log10_np = np.full(n, np.nan, dtype=np.float32)
    if "lod_value" in snames:
        raw_lod_np = np.asarray(
            sub["lod_value"].cast(pa.float64()).to_numpy(zero_copy_only=False), dtype=np.float64
        )
        pos_lod = np.isfinite(raw_lod_np) & (raw_lod_np > 0.0)
        lod_log10_np[pos_lod] = np.log10(raw_lod_np[pos_lod]).astype(np.float32)
    lod_basis_list = (
        [str(x or "").strip().lower() for x in sub["lod_basis"].cast(pa.string()).to_pylist()]
        if "lod_basis" in snames
        else [""] * n
    )

    # Exact within-sample Rank-Gauss on detected intensities (NaN for below-LoD rows!)
    det_for_rg = np.where(pos_int, raw_int_np, np.nan)
    rg_np = compute_within_sample_rank_gauss(sids_np, det_for_rg, min_group_size=5)

    charges: list[int | None] = (
        [
            int(x) if x is not None and math.isfinite(float(x)) else None
            for x in sub["precursor_charge"].to_pylist()
        ]
        if "precursor_charge" in snames
        else [None] * n
    )
    if "source_protein" in snames:
        sp_raw = sub["source_protein"].cast(pa.string()).to_pylist()
        pid_np = np.array(
            [int(x) if (x is not None and str(x).strip().isdigit()) else -1 for x in sp_raw],
            dtype=np.int64,
        )
    elif "protein_id" in snames:
        pid_raw = sub["protein_id"].to_pylist()
        pid_np = np.array([int(x) if x is not None else -1 for x in pid_raw], dtype=np.int64)
    else:
        pid_np = np.full(n, -1, dtype=np.int64)

    sn_list = (
        [str(x or "").strip().upper() for x in sub["source_n"].cast(pa.string()).to_pylist()]
        if "source_n" in snames
        else [""] * n
    )
    sc_list = (
        [str(x or "").strip().upper() for x in sub["source_c"].cast(pa.string()).to_pylist()]
        if "source_c" in snames
        else [""] * n
    )
    nt_list = (
        [None if x is None else bool(x) for x in sub["n_terminus"].to_pylist()]
        if "n_terminus" in snames
        else [None] * n
    )
    ct_list = (
        [None if x is None else bool(x) for x in sub["c_terminus"].to_pylist()]
        if "c_terminus" in snames
        else [None] * n
    )
    mhc_lists: list[tuple[int, ...]] = (
        [tuple(int(m) for m in (row_m or ())) for row_m in sub["mhc_ids"].to_pylist()]
        if (not is_bulk and "mhc_ids" in snames)
        else [() for _ in range(n)]
    )
    return _CompactMSTableIndex(
        peptides=pep_list,
        sample_ids=sids_np,
        study_ids=study_list,
        dataset_ids=ds_list,
        intensity_units=unit_list,
        detected=det_np,
        log10_intensity=log10_int_np,
        lod_log10=lod_log10_np,
        lod_basis=lod_basis_list,
        rank_gauss=rg_np,
        precursor_charges=charges,
        protein_ids=pid_np,
        source_n=sn_list,
        source_c=sc_list,
        n_terminus=nt_list,
        c_terminus=ct_list,
        mhc_id_lists=mhc_lists,
        ms_assay_by_sample=ms_assay_by_sample,
        paradigm_by_sample=paradigm_by_sample,
        mhc_by_id=mhc_by_id,
        is_bulk=is_bulk,
        bio_ctx_by_sample=bio_ctx_map,
        bio_sig_by_sample=bio_sig_map,
        obs_ids=obs_id_list,
    )


class IndirectMSIntensitySampler:
    """Cyclic zero-explosion sampler for all 5 indirect MS intensity objectives (#243)."""

    def __init__(
        self,
        *,
        mhc_index: _CompactMSTableIndex,
        bulk_index: _CompactMSTableIndex,
        arm_pairs: Sequence[tuple[int, int, str]] = (),
        lod_basis_weights: Mapping[str, float] | None = None,
        require_distinct_arm_context: bool = True,
    ) -> None:
        self.mhc_index = mhc_index
        self.bulk_index = bulk_index
        self.lod_basis_weights: dict[str, float] = dict(
            DEFAULT_LOD_BASIS_WEIGHTS if lod_basis_weights is None else lod_basis_weights
        )

        # 1. Within-sample detected & below-LoD buckets per sample_id
        self._mhc_sample_det: dict[int, list[int]] = {}
        self._mhc_sample_lod: dict[int, list[int]] = {}
        self._mhc_sample_prot_det: dict[tuple[int, int], list[int]] = {}
        self._mhc_sample_prot_lod: dict[tuple[int, int], list[int]] = {}
        self._mhc_sample_pep_to_idx: dict[int, dict[str, int]] = {}
        self._index_groups(
            self.mhc_index,
            sample_det=self._mhc_sample_det,
            sample_lod=self._mhc_sample_lod,
            sample_prot_det=self._mhc_sample_prot_det,
            sample_prot_lod=self._mhc_sample_prot_lod,
            sample_pep_map=self._mhc_sample_pep_to_idx,
        )

        self._bulk_sample_det: dict[int, list[int]] = {}
        self._bulk_sample_lod: dict[int, list[int]] = {}
        self._bulk_sample_prot_det: dict[tuple[int, int], list[int]] = {}
        self._bulk_sample_prot_lod: dict[tuple[int, int], list[int]] = {}
        self._index_groups(
            self.bulk_index,
            sample_det=self._bulk_sample_det,
            sample_lod=self._bulk_sample_lod,
            sample_prot_det=self._bulk_sample_prot_det,
            sample_prot_lod=self._bulk_sample_prot_lod,
            sample_pep_map=None,
        )

        # Active multi-item groups backed by cyclic decks
        self._bulk_sp_groups: list[tuple[int, int, list[int]]] = [
            (sid, pid, idxs)
            for (sid, pid), idxs in sorted(self._bulk_sample_prot_det.items())
            if len(idxs) >= 2
        ]
        self._mhc_sp_groups: list[tuple[int, int, list[int]]] = [
            (sid, pid, idxs)
            for (sid, pid), idxs in sorted(self._mhc_sample_prot_det.items())
            if len(idxs) >= 2
        ]
        self._mhc_within_samples: list[int] = sorted(
            sid for sid, idxs in self._mhc_sample_det.items() if len(idxs) >= 2
        )
        self._mhc_group_samples: list[int] = sorted(
            sid for sid, idxs in self._mhc_sample_det.items() if len(idxs) >= 4
        )
        # LoD groups (both MHC and bulk samples having >=1 detected AND >=1 below-LoD row)
        self._lod_groups: list[tuple[bool, int, str]] = []
        for is_b, s_det, s_lod, idx_obj in (
            (False, self._mhc_sample_det, self._mhc_sample_lod, self.mhc_index),
            (True, self._bulk_sample_det, self._bulk_sample_lod, self.bulk_index),
        ):
            for sid in sorted(set(s_det) & set(s_lod)):
                # Prefer reported_lloq entries in their own high-priority bucket
                bases = {idx_obj.lod_basis[j] for j in s_lod[sid]}
                for basis in sorted(bases):
                    if self.lod_basis_weights.get(basis, 0.0) > 0.0:
                        self._lod_groups.append((is_b, sid, basis))

        # 2x2 double-difference arm pairs: pairs (sid_a, sid_b) sharing >=2 detected peptides
        self._dd_arm_shared: list[tuple[int, int, str, list[tuple[int, int]]]] = []
        self._dd_skipped_identical_ctx: int = 0
        seen_arm_pairs: set[tuple[int, int]] = set()
        # Explicit arm pairs (e.g. from contrasts.parquet) + same-study multi-arm pairs
        cand_arm_pairs: list[tuple[int, int, str]] = list(arm_pairs)
        if not cand_arm_pairs:
            by_study: dict[str, list[int]] = {}
            for sid in self._mhc_within_samples:
                first_i = self._mhc_sample_det[sid][0]
                st = self.mhc_index.study_ids[first_i]
                if st:
                    by_study.setdefault(st, []).append(sid)
            for st, sids in sorted(by_study.items()):
                if len(sids) < 2:
                    continue
                # Cap per-study combinatorial growth to first 32 arms paired in a cyclic ring
                s_use = sids[:32]
                for a_idx in range(len(s_use)):
                    for b_idx in range(a_idx + 1, min(len(s_use), a_idx + 5)):
                        cand_arm_pairs.append((s_use[a_idx], s_use[b_idx], st))

        for sid_a, sid_b, st in cand_arm_pairs:
            key = (min(sid_a, sid_b), max(sid_a, sid_b))
            if sid_a == sid_b or key in seen_arm_pairs:
                continue
            map_a = self._mhc_sample_pep_to_idx.get(sid_a)
            map_b = self._mhc_sample_pep_to_idx.get(sid_b)
            if not map_a or not map_b:
                continue
            shared_peps = sorted(set(map_a) & set(map_b))
            if len(shared_peps) < 2:
                continue
            # Require compatible continuous unit on both arms
            shared_idx_pairs = [
                (map_a[p], map_b[p])
                for p in shared_peps
                if self.mhc_index.intensity_units[map_a[p]] not in RANK_ONLY_MS_INTENSITY_UNITS
                and self.mhc_index.intensity_units[map_b[p]] not in RANK_ONLY_MS_INTENSITY_UNITS
            ]
            if len(shared_idx_pairs) >= 2:
                if require_distinct_arm_context:
                    ia0, ib0 = shared_idx_pairs[0]
                    m_a = self.mhc_index.mhc_id_lists[ia0]
                    m_b = self.mhc_index.mhc_id_lists[ib0]
                    ms_a = self.mhc_index.ms_assay_by_sample.get(sid_a, {})
                    ms_b = self.mhc_index.ms_assay_by_sample.get(sid_b, {})
                    bio_a = self.mhc_index.bio_sig_by_sample.get(sid_a, ())
                    bio_b = self.mhc_index.bio_sig_by_sample.get(sid_b, ())
                    if m_a == m_b and ms_a == ms_b and bio_a == bio_b:
                        self._dd_skipped_identical_ctx += 1
                        continue
                seen_arm_pairs.add(key)
                self._dd_arm_shared.append((sid_a, sid_b, st, shared_idx_pairs))

        self._deck_bulk_sp = _CyclicDeck(len(self._bulk_sp_groups))
        self._deck_mhc_sp = _CyclicDeck(len(self._mhc_sp_groups))
        self._deck_within_pairs = _CyclicDeck(len(self._mhc_within_samples))
        self._deck_groups = _CyclicDeck(len(self._mhc_group_samples))
        self._deck_dd = _CyclicDeck(len(self._dd_arm_shared))
        self._deck_lod = _CyclicDeck(len(self._lod_groups))

    @staticmethod
    def _index_groups(
        idx_obj: _CompactMSTableIndex,
        *,
        sample_det: dict[int, list[int]],
        sample_lod: dict[int, list[int]],
        sample_prot_det: dict[tuple[int, int], list[int]],
        sample_prot_lod: dict[tuple[int, int], list[int]],
        sample_pep_map: dict[int, dict[str, int]] | None,
    ) -> None:
        for i in range(len(idx_obj)):
            sid = int(idx_obj.sample_ids[i])
            pid = int(idx_obj.protein_ids[i])
            if bool(idx_obj.detected[i]) and math.isfinite(float(idx_obj.log10_intensity[i])):
                sample_det.setdefault(sid, []).append(i)
                if pid >= 0:
                    sample_prot_det.setdefault((sid, pid), []).append(i)
                if sample_pep_map is not None:
                    sample_pep_map.setdefault(sid, {}).setdefault(idx_obj.peptides[i], i)
            elif (not bool(idx_obj.detected[i])) and math.isfinite(float(idx_obj.lod_log10[i])):
                sample_lod.setdefault(sid, []).append(i)
                if pid >= 0:
                    sample_prot_lod.setdefault((sid, pid), []).append(i)

    def summary(self) -> dict[str, int]:
        return {
            "mhc_rows": len(self.mhc_index),
            "bulk_rows": len(self.bulk_index),
            "bulk_same_protein_groups": len(self._bulk_sp_groups),
            "mhc_same_protein_groups": len(self._mhc_sp_groups),
            "within_sample_pair_samples": len(self._mhc_within_samples),
            "within_sample_offset_samples": len(self._mhc_group_samples),
            "double_difference_arm_pairs": len(self._dd_arm_shared),
            "dd_arm_pairs_skipped_identical_context": int(self._dd_skipped_identical_ctx),
            "asymmetric_lod_groups": len(self._lod_groups),
        }

    def covered_mhc_observation_ids(
        self,
        *,
        groups: bool = True,
        same_protein: bool = True,
        within_sample: bool = True,
        double_diff: bool = True,
        asymmetric_lod: bool = True,
    ) -> frozenset[str]:
        """Return qualified MHC MS observation IDs covered by active indirect objectives (#307).

        Censored-only samples (no detected anchor in ``_lod_groups``) and singleton samples
        (``len < 2``) are never included, so their direct supervision is preserved.
        """
        obs_ids = self.mhc_index.obs_ids
        if not obs_ids:
            return frozenset()
        row_idxs: set[int] = set()
        if groups:
            for sid in self._mhc_group_samples:
                row_idxs.update(self._mhc_sample_det.get(sid, ()))
        if same_protein:
            for _, _, idxs in self._mhc_sp_groups:
                row_idxs.update(idxs)
        if within_sample:
            for sid in self._mhc_within_samples:
                row_idxs.update(self._mhc_sample_det.get(sid, ()))
        if double_diff:
            for _, _, _, shared_pairs in self._dd_arm_shared:
                for ia, ib in shared_pairs:
                    row_idxs.add(ia)
                    row_idxs.add(ib)
        if asymmetric_lod:
            for is_b, sid, basis in self._lod_groups:
                if is_b:
                    continue
                row_idxs.update(self._mhc_sample_det.get(sid, ()))
                for j in self._mhc_sample_lod.get(sid, ()):
                    if self.mhc_index.lod_basis[j] == basis:
                        row_idxs.add(j)
        return frozenset(obs_ids[i] for i in row_idxs if 0 <= i < len(obs_ids) and obs_ids[i])

    def state_dict(self) -> dict[str, Any]:
        return {
            "bulk_sp": self._deck_bulk_sp.state_dict(),
            "mhc_sp": self._deck_mhc_sp.state_dict(),
            "within_pairs": self._deck_within_pairs.state_dict(),
            "groups": self._deck_groups.state_dict(),
            "dd": self._deck_dd.state_dict(),
            "lod": self._deck_lod.state_dict(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if "bulk_sp" in state:
            self._deck_bulk_sp.load_state_dict(state["bulk_sp"])
        if "mhc_sp" in state:
            self._deck_mhc_sp.load_state_dict(state["mhc_sp"])
        if "within_pairs" in state:
            self._deck_within_pairs.load_state_dict(state["within_pairs"])
        if "groups" in state:
            self._deck_groups.load_state_dict(state["groups"])
        if "dd" in state:
            self._deck_dd.load_state_dict(state["dd"])
        if "lod" in state:
            self._deck_lod.load_state_dict(state["lod"])

    @classmethod
    def from_tables(
        cls,
        *,
        mhc_table: Any | None = None,
        samples_table: Any,
        mhc_ms_table: Any | None = None,
        bulk_ms_table: Any | None = None,
        peptide_mappings_table: Any | None = None,
        contrasts_table: Any | None = None,
        policy: HitlistV2LoadPolicy | None = None,
        protected: Any | None = None,
        lod_basis_weights: Mapping[str, float] | None = None,
        mhc_by_id: Mapping[int, MHCInput] | None = None,
        pmap_idx: Any | None = None,
    ) -> IndirectMSIntensitySampler:
        """Build directly from PyArrow v2 tables (used by both live loader and unit tests)."""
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
        ms_by_s, par_by_s = _extract_ms_assay_by_sample(samples_filt)
        bio_ctx_by_s, bio_sig_by_s = _extract_bio_context_by_sample(samples_filt)
        pmap_idx_eff = (
            pmap_idx if pmap_idx is not None else _PrimaryMappingIndex(peptide_mappings_table)
        )

        def _prep_fact(raw_tbl: Any | None, *, include_mhc: bool) -> Any | None:
            if raw_tbl is None or int(raw_tbl.num_rows) == 0 or int(samples_filt.num_rows) == 0:
                return None
            import pyarrow.compute as _pc_mod

            pc: Any = _pc_mod
            sids_arr = samples_filt["sample_id"].combine_chunks()
            m_in = pc.fill_null(pc.is_in(raw_tbl["sample_id"], value_set=sids_arr), False)
            sub = raw_tbl.filter(m_in).combine_chunks()
            if int(sub.num_rows) == 0:
                return None
            joined = _join_samples_columns(
                sub, samples_filt, include_sample_mhc_fallback=include_mhc
            )
            joined, _ = pmap_idx_eff.attach_to_table(joined)
            return joined

        mhc_joined = _prep_fact(mhc_ms_table, include_mhc=True)
        bulk_joined = _prep_fact(bulk_ms_table, include_mhc=False)

        mhc_idx = _build_compact_ms_index(
            mhc_joined,
            mhc_by_id=mhc_by_id_eff,
            ms_assay_by_sample=ms_by_s,
            paradigm_by_sample=par_by_s,
            bio_ctx_by_sample=bio_ctx_by_s,
            bio_sig_by_sample=bio_sig_by_s,
            is_bulk=False,
            min_peptide_len=pol.min_peptide_len,
            excluded_mhc_ids=excl_mhc_ids,
            exclude_prefixes=excl_pref,
            protected=protected,
            apply_train_embargo=apply_train_embargo,
        )
        bulk_idx = _build_compact_ms_index(
            bulk_joined,
            mhc_by_id=mhc_by_id_eff,
            ms_assay_by_sample=ms_by_s,
            paradigm_by_sample=par_by_s,
            bio_ctx_by_sample=bio_ctx_by_s,
            bio_sig_by_sample=bio_sig_by_s,
            is_bulk=True,
            min_peptide_len=pol.min_peptide_len,
            protected=protected,
            apply_train_embargo=apply_train_embargo,
        )

        # Extract valid arm pairs from contrasts_table when available
        arm_pairs: list[tuple[int, int, str]] = []
        if contrasts_table is not None and int(contrasts_table.num_rows) > 0:
            cnames = set(contrasts_table.schema.names)
            if {"sample_id_a", "sample_id_b"} <= cnames:
                valid_sids = set(samples_filt["sample_id"].to_pylist())
                study_by_sid = {
                    int(r["sample_id"]): str(r.get("study_id") or "")
                    for r in samples_filt.select(["sample_id", "study_id"]).to_pylist()
                }
                sa_col = contrasts_table["sample_id_a"].to_pylist()
                sb_col = contrasts_table["sample_id_b"].to_pylist()
                seen_ab: set[tuple[int, int]] = set()
                for sa, sb in zip(sa_col, sb_col, strict=True):
                    if sa is None or sb is None:
                        continue
                    a_i, b_i = int(sa), int(sb)
                    if a_i == b_i or a_i not in valid_sids or b_i not in valid_sids:
                        continue
                    k = (min(a_i, b_i), max(a_i, b_i))
                    if k not in seen_ab:
                        seen_ab.add(k)
                        arm_pairs.append((a_i, b_i, study_by_sid.get(a_i, "")))

        return cls(
            mhc_index=mhc_idx,
            bulk_index=bulk_idx,
            arm_pairs=arm_pairs,
            lod_basis_weights=lod_basis_weights,
        )

    @classmethod
    def from_hitlist_v2_release(
        cls,
        release_dir: str | Path,
        *,
        policy: HitlistV2LoadPolicy | None = None,
        protected: Any | None = None,
        lod_basis_weights: Mapping[str, float] | None = None,
        shared_ctx: Any | None = None,
    ) -> IndirectMSIntensitySampler:
        """Open a Hitlist v2 release directory via ``hitlist.open_release`` and index pairs."""
        d = Path(release_dir)
        if shared_ctx is None and not is_hitlist_v2_release_dir(d):
            raise FileNotFoundError(f"Not a valid Hitlist v2 release directory: {d}")
        pol = policy if policy is not None else HitlistV2LoadPolicy()
        # Validate splits BEFORE opening fact tables (#244)
        for s in pol.splits:
            if str(s).strip():
                _normalize_split_request(s, allow_test_split=bool(pol.allow_test_split))
        rel = (
            shared_ctx.rel
            if shared_ctx is not None
            else _open_v2_release(d, verify_checksums=bool(pol.verify_manifest_checksums))
        )
        samples_raw = shared_ctx.samples_table if shared_ctx is not None else rel.samples
        samples_filt = _filter_samples_table(samples_raw, pol)
        sids_arr = samples_filt["sample_id"].combine_chunks()
        mhc_ms = _read_v2_fact(rel, "mhc_ms_peptides", sample_ids=sids_arr)
        bulk_ms = (
            _read_v2_fact(rel, "bulk_ms_peptides", sample_ids=sids_arr)
            if pol.load_bulk_ms
            else None
        )
        ctr = _read_v2_contrasts(rel, sample_ids=sids_arr) if pol.load_contrasts else None
        return cls.from_tables(
            mhc_table=None if shared_ctx is not None else rel.mhc,
            samples_table=samples_filt,
            mhc_ms_table=mhc_ms,
            bulk_ms_table=bulk_ms,
            peptide_mappings_table=(
                None if shared_ctx is not None else _read_v2_optional_peptide_mappings(rel)
            ),
            contrasts_table=ctr,
            policy=pol,
            protected=protected,
            lod_basis_weights=lod_basis_weights,
            mhc_by_id=shared_ctx.mhc_by_id if shared_ctx is not None else None,
            pmap_idx=shared_ctx.pmap_idx if shared_ctx is not None else None,
        )

    def _sample_same_protein_pairs(
        self,
        rng: random.Random,
        n_pairs: int,
        *,
        groups: Sequence[tuple[int, int, list[int]]],
        deck: _CyclicDeck,
        idx_obj: _CompactMSTableIndex,
        is_bulk: bool,
    ) -> list[WithinSampleIntensityPair]:
        if not groups or n_pairs <= 0:
            return []
        out: list[WithinSampleIntensityPair] = []
        for g_i in deck.draw(rng, int(n_pairs)):
            sid, pid, row_idxs = groups[g_i]
            i_row, j_row = rng.sample(row_idxs, 2)
            it_i = idx_obj.materialize(i_row)
            it_j = idx_obj.materialize(j_row)
            if it_i.log10_intensity is None or it_j.log10_intensity is None:
                continue
            out.append(
                WithinSampleIntensityPair(
                    item_i=it_i,
                    item_j=it_j,
                    delta_log10=float(it_i.log10_intensity - it_j.log10_intensity),
                    intensity_unit=it_i.intensity_unit,
                    sample_id=sid,
                    same_protein=True,
                    protein_id=pid,
                    is_bulk=is_bulk,
                )
            )
        return out

    def sample_bulk_same_protein_pairs(
        self, rng: random.Random, n_pairs: int
    ) -> list[WithinSampleIntensityPair]:
        return self._sample_same_protein_pairs(
            rng,
            n_pairs,
            groups=self._bulk_sp_groups,
            deck=self._deck_bulk_sp,
            idx_obj=self.bulk_index,
            is_bulk=True,
        )

    def sample_mhc_same_protein_pairs(
        self, rng: random.Random, n_pairs: int
    ) -> list[WithinSampleIntensityPair]:
        return self._sample_same_protein_pairs(
            rng,
            n_pairs,
            groups=self._mhc_sp_groups,
            deck=self._deck_mhc_sp,
            idx_obj=self.mhc_index,
            is_bulk=False,
        )

    def sample_within_sample_groups(
        self,
        rng: random.Random,
        n_groups: int,
        *,
        max_items_per_group: int = 16,
        max_lloq_per_group: int = 4,
    ) -> list[WithinSampleGroupBatch]:
        """Sample within-sample groups containing detected rows + calibrated ``reported_lloq``."""
        if not self._mhc_group_samples or n_groups <= 0:
            return []
        out: list[WithinSampleGroupBatch] = []
        for g_i in self._deck_groups.draw(rng, int(n_groups)):
            sid = self._mhc_group_samples[g_i]
            det_idxs = self._mhc_sample_det[sid]
            k_det = min(int(max_items_per_group), len(det_idxs))
            chosen = rng.sample(det_idxs, k_det)
            # Attach calibrated reported_lloq censored bounds from the same sample_id
            lloq_idxs = [
                j
                for j in self._mhc_sample_lod.get(sid, ())
                if self.mhc_index.lod_basis[j] == "reported_lloq"
            ]
            if lloq_idxs and max_lloq_per_group > 0:
                chosen.extend(rng.sample(lloq_idxs, min(int(max_lloq_per_group), len(lloq_idxs))))
            items = tuple(self.mhc_index.materialize(i) for i in chosen)
            if items:
                out.append(
                    WithinSampleGroupBatch(
                        sample_id=sid,
                        intensity_unit=items[0].intensity_unit,
                        items=items,
                        is_bulk=False,
                    )
                )
        return out

    def sample_within_sample_pairs(
        self, rng: random.Random, n_pairs: int
    ) -> list[WithinSampleIntensityPair]:
        if not self._mhc_within_samples or n_pairs <= 0:
            return []
        out: list[WithinSampleIntensityPair] = []
        for g_i in self._deck_within_pairs.draw(rng, int(n_pairs)):
            sid = self._mhc_within_samples[g_i]
            idxs = self._mhc_sample_det[sid]
            i_row, j_row = rng.sample(idxs, 2)
            it_i = self.mhc_index.materialize(i_row)
            it_j = self.mhc_index.materialize(j_row)
            if it_i.log10_intensity is None or it_j.log10_intensity is None:
                continue
            same_p = (
                it_i.protein_id is not None
                and it_j.protein_id is not None
                and it_i.protein_id == it_j.protein_id
            )
            out.append(
                WithinSampleIntensityPair(
                    item_i=it_i,
                    item_j=it_j,
                    delta_log10=float(it_i.log10_intensity - it_j.log10_intensity),
                    intensity_unit=it_i.intensity_unit,
                    sample_id=sid,
                    same_protein=same_p,
                    protein_id=it_i.protein_id if same_p else None,
                    is_bulk=False,
                )
            )
        return out

    def sample_double_difference_quads(
        self, rng: random.Random, n_quads: int
    ) -> list[DoubleDifferenceQuad]:
        if not self._dd_arm_shared or n_quads <= 0:
            return []
        out: list[DoubleDifferenceQuad] = []
        for g_i in self._deck_dd.draw(rng, int(n_quads)):
            sid_a, sid_b, st, shared_pairs = self._dd_arm_shared[g_i]
            (ia, ib), (ja, jb) = rng.sample(shared_pairs, 2)
            it_ia = self.mhc_index.materialize(ia)
            it_ib = self.mhc_index.materialize(ib)
            it_ja = self.mhc_index.materialize(ja)
            it_jb = self.mhc_index.materialize(jb)
            if (
                it_ia.log10_intensity is None
                or it_ib.log10_intensity is None
                or it_ja.log10_intensity is None
                or it_jb.log10_intensity is None
            ):
                continue
            dd = (it_ia.log10_intensity - it_ib.log10_intensity) - (
                it_ja.log10_intensity - it_jb.log10_intensity
            )
            out.append(
                DoubleDifferenceQuad(
                    item_i_a=it_ia,
                    item_i_b=it_ib,
                    item_j_a=it_ja,
                    item_j_b=it_jb,
                    target_dd_log10=float(dd),
                    intensity_unit=it_ia.intensity_unit,
                    sample_id_a=sid_a,
                    sample_id_b=sid_b,
                    study_id=st,
                )
            )
        return out

    def sample_asymmetric_lod_pairs(
        self,
        rng: random.Random,
        n_pairs: int,
        *,
        include_empirical_run_min: bool = True,
    ) -> list[AsymmetricLoDPair]:
        if not self._lod_groups or n_pairs <= 0:
            return []
        out: list[AsymmetricLoDPair] = []
        for g_i in self._deck_lod.draw(rng, int(n_pairs)):
            is_b, sid, basis = self._lod_groups[g_i]
            if basis == "empirical_run_min" and not include_empirical_run_min:
                continue
            bw = float(self.lod_basis_weights.get(basis, 0.0))
            if bw <= 0.0:
                continue
            idx_obj = self.bulk_index if is_b else self.mhc_index
            s_det = self._bulk_sample_det if is_b else self._mhc_sample_det
            s_lod = self._bulk_sample_lod if is_b else self._mhc_sample_lod
            sp_det = self._bulk_sample_prot_det if is_b else self._mhc_sample_prot_det
            lod_cands = [j for j in s_lod[sid] if idx_obj.lod_basis[j] == basis]
            if not lod_cands:
                continue
            j_row = rng.choice(lod_cands)
            pid = int(idx_obj.protein_ids[j_row])
            # Prefer a detected partner from the exact same source protein when available!
            same_p_cands = sp_det.get((sid, pid), ()) if pid >= 0 else ()
            if same_p_cands:
                i_row = rng.choice(same_p_cands)
                same_p = True
            else:
                i_row = rng.choice(s_det[sid])
                same_p = False
            it_i = idx_obj.materialize(i_row)
            it_j = idx_obj.materialize(j_row)
            if it_i.log10_intensity is None or it_j.lod_log10 is None:
                continue
            margin = float(it_i.log10_intensity - it_j.lod_log10)
            if margin <= 0.0:
                continue
            out.append(
                AsymmetricLoDPair(
                    detected_item=it_i,
                    below_lod_item=it_j,
                    margin_log10=margin,
                    intensity_unit=it_i.intensity_unit,
                    lod_basis=basis,
                    basis_weight=bw,
                    same_protein=same_p,
                    sample_id=sid,
                    is_bulk=is_b,
                )
            )
        return out

    def sample_bundle(
        self,
        rng: random.Random,
        *,
        n_groups: int = 4,
        max_items_per_group: int = 12,
        n_bulk_same_protein_pairs: int = 16,
        n_mhc_same_protein_pairs: int = 16,
        n_within_sample_pairs: int = 32,
        n_double_diff_quads: int = 8,
        n_asymmetric_lod_pairs: int = 16,
        include_empirical_run_min: bool = True,
    ) -> IndirectMSIntensityBatch:
        return IndirectMSIntensityBatch(
            within_sample_groups=tuple(
                self.sample_within_sample_groups(
                    rng, n_groups, max_items_per_group=max_items_per_group
                )
            ),
            bulk_same_protein_pairs=tuple(
                self.sample_bulk_same_protein_pairs(rng, n_bulk_same_protein_pairs)
            ),
            mhc_same_protein_pairs=tuple(
                self.sample_mhc_same_protein_pairs(rng, n_mhc_same_protein_pairs)
            ),
            within_sample_pairs=tuple(self.sample_within_sample_pairs(rng, n_within_sample_pairs)),
            double_diff_quads=tuple(self.sample_double_difference_quads(rng, n_double_diff_quads)),
            asymmetric_lod_pairs=tuple(
                self.sample_asymmetric_lod_pairs(
                    rng,
                    n_asymmetric_lod_pairs,
                    include_empirical_run_min=include_empirical_run_min,
                )
            ),
        )


__all__ = [
    "ABSOLUTE_MS_INTENSITY_UNITS",
    "AsymmetricLoDPair",
    "COMPRESSED_MS_INTENSITY_UNITS",
    "DEFAULT_LOD_BASIS_WEIGHTS",
    "DoubleDifferenceQuad",
    "EXCLUDED_RELATIVE_INTENSITY_UNITS",
    "IndirectMSIntensityBatch",
    "IndirectMSIntensitySampler",
    "LINEAR_MS_INTENSITY_UNITS",
    "RANK_ONLY_MS_INTENSITY_UNITS",
    "VALID_MS_INTENSITY_UNITS",
    "WithinSampleGroupBatch",
    "WithinSampleIntensityPair",
    "WithinSampleMSItem",
    "compute_within_sample_rank_gauss",
    "infer_ms_paradigm",
]
