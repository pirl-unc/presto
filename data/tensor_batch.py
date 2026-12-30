"""Tensor-native CPU pre-collation for ``PrestoV8`` (zero per-row Python loops on GPU thread).

Builds a pinned ``CollatedV8Batch`` inside the background ``StepPrefetcher`` CPU worker so the
GPU training thread never executes per-row Python string hashing, ASCII tokenization, IMGT
groove alignment, biological-context inspection, MS-assay canonicalization, or endpoint
dispatch loops:

  - Pre-bucketed main/aux/MS sequence token tensors (``FixedBucketPadder.AUX_SEQ_BUCKETS``)
    with flat integer gather indices (eliminating 5,000+ dict lookups and ``torch.stack``).
  - Pre-tokenized processing junction flank windows and optional ``LabDigestionHead`` inputs.
  - Pre-indexed ``PhysiologicalContextEncoder`` cell/localization/expression/perturbation tensors.
  - Pre-deduplicated ``(peptide, groove1, groove2, same_chain)`` & 4-domain MHC candidate graphs
    with pre-aligned IMGT surface slot tensors (LRU-cached once per unique allele per process).
  - Pre-computed MS acquisition paradigm, MS assay key, continuous covariate, precursor charge,
    ion-mobility physics features, and endpoint dispatch index tensors.

Guarantees exact numerical & gradient parity (``<1e-5``) with ``PrestoV8.forward_batch``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Any

import numpy as np
import torch

from ..models.execution_policy import FixedBucketPadder
from ..models.lab_digestion import (
    CollatedLabDigestionInputs,
    collate_lab_digestion_observations,
    is_mapp_proteasome_observation,
)
from ..models.ms_assay import canonicalize_ms_assay_context
from .assay_routing import is_endolysosomal_observation
from .biology_sequences import (
    parse_intervention_name_and_sign,
    resolve_cytokine_sequences,
    resolve_enzyme_sequences,
    resolve_gene_sequences,
)
from .ectodomain import ReceptorInput, resolve_receptor
from .modular import Observation

_MS_PARADIGM_NAMES: tuple[str, ...] = ("unknown", "dda", "dia", "targeted")
_MS_PARADIGM_TO_IDX: dict[str, int] = {p: i for i, p in enumerate(_MS_PARADIGM_NAMES)}


def _pin(t: torch.Tensor, pin_memory: bool) -> torch.Tensor:
    if pin_memory and t.device.type == "cpu" and torch.cuda.is_available():
        return t.pin_memory()
    return t


def _to_dev(
    t: torch.Tensor | None, device: torch.device | str, *, non_blocking: bool
) -> torch.Tensor | None:
    if t is None:
        return None
    return t.to(device=device, non_blocking=non_blocking)


def _tokenize_seq_buckets(
    seqs: Sequence[str],
    aa_lut: np.ndarray,
    *,
    pin_memory: bool,
) -> tuple[tuple[int, torch.Tensor, tuple[str, ...]], ...]:
    """Deduplicate and bucket ``seqs`` into fixed multiple-of-8 token tensors."""
    uniq = list(dict.fromkeys(s for s in seqs if s))
    if not uniq:
        return ()
    by_bkt: dict[int, list[str]] = {}
    for s in uniq:
        w = FixedBucketPadder.bucket_width(len(s), buckets=FixedBucketPadder.AUX_SEQ_BUCKETS)
        by_bkt.setdefault(w, []).append(s)
    out: list[tuple[int, torch.Tensor, tuple[str, ...]]] = []
    for bkt_w, bucket in by_bkt.items():
        arr = np.zeros((len(bucket), bkt_w), dtype=np.int64)
        for i, s in enumerate(bucket):
            raw = np.frombuffer(s.encode("ascii"), dtype=np.uint8)
            arr[i, : raw.size] = aa_lut[raw]
        out.append((bkt_w, _pin(torch.from_numpy(arr), pin_memory), tuple(bucket)))
    return tuple(out)


@lru_cache(maxsize=4096)
def _cached_surface_alignment(
    g1: str, g2: str, surface_indices: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    from ..models.presto_v8 import _align_groove_indices_arrays

    aa_i, _h1c, _h1q, _h2c, _h2q, ins_i = _align_groove_indices_arrays(g1, g2, surface_indices)
    return aa_i, ins_i


@dataclass(frozen=True)
class CollatedSeqBuckets:
    """Pre-bucketed main, aux, and dedicated-MS sequence token tensors."""

    main_buckets: tuple[tuple[int, torch.Tensor, tuple[str, ...]], ...]
    aux_buckets: tuple[tuple[int, torch.Tensor, tuple[str, ...]], ...]
    ms_buckets: tuple[tuple[int, torch.Tensor, tuple[str, ...]], ...]
    ms_row_idx: torch.Tensor | None  # (N,) int64 into concatenated ms_buckets pooled outputs

    def to(self, device: torch.device | str, *, non_blocking: bool = False) -> CollatedSeqBuckets:
        return CollatedSeqBuckets(
            main_buckets=tuple(
                (w, t.to(device=device, non_blocking=non_blocking), seqs)
                for w, t, seqs in self.main_buckets
            ),
            aux_buckets=tuple(
                (w, t.to(device=device, non_blocking=non_blocking), seqs)
                for w, t, seqs in self.aux_buckets
            ),
            ms_buckets=tuple(
                (w, t.to(device=device, non_blocking=non_blocking), seqs)
                for w, t, seqs in self.ms_buckets
            ),
            ms_row_idx=_to_dev(self.ms_row_idx, device, non_blocking=non_blocking),
        )


@dataclass(frozen=True)
class CollatedJunctions:
    """Pre-tokenized antigen-processing junction windows & optional lab-digestion tensors."""

    tokens: torch.Tensor  # (M, 2w + max_p) int64
    pep_lens: torch.Tensor  # (M,) int64
    c_pos: torch.Tensor  # (M,) int64
    nt_flags: torch.Tensor  # (M, 1) float32
    ct_flags: torch.Tensor  # (M, 1) float32
    junc_row_ids: torch.Tensor  # (M,) int64
    max_p: int
    row_is_endo_proc: torch.Tensor | None  # (N,) bool or None if all False
    lab_digestion: CollatedLabDigestionInputs | None

    def to(self, device: torch.device | str, *, non_blocking: bool = False) -> CollatedJunctions:
        return CollatedJunctions(
            tokens=self.tokens.to(device=device, non_blocking=non_blocking),
            pep_lens=self.pep_lens.to(device=device, non_blocking=non_blocking),
            c_pos=self.c_pos.to(device=device, non_blocking=non_blocking),
            nt_flags=self.nt_flags.to(device=device, non_blocking=non_blocking),
            ct_flags=self.ct_flags.to(device=device, non_blocking=non_blocking),
            junc_row_ids=self.junc_row_ids.to(device=device, non_blocking=non_blocking),
            max_p=self.max_p,
            row_is_endo_proc=_to_dev(self.row_is_endo_proc, device, non_blocking=non_blocking),
            lab_digestion=(
                self.lab_digestion.to(device=device, non_blocking=non_blocking)
                if self.lab_digestion is not None
                else None
            ),
        )


@dataclass(frozen=True)
class CollatedBioContext:
    """Pre-indexed ``PhysiologicalContextEncoder`` tensors (exact-0 at wild-type)."""

    cell_ids: torch.Tensor  # (N,) int64
    loc_ids: torch.Tensor  # (N,) int64
    expr_vals: torch.Tensor  # (N, 1) float32
    pert_rows: torch.Tensor | None  # (P,) int64
    pert_state_feats: torch.Tensor | None  # (P, 4) float32
    pert_chunk_seqs: tuple[tuple[str, ...], ...]

    def to(self, device: torch.device | str, *, non_blocking: bool = False) -> CollatedBioContext:
        return CollatedBioContext(
            cell_ids=self.cell_ids.to(device=device, non_blocking=non_blocking),
            loc_ids=self.loc_ids.to(device=device, non_blocking=non_blocking),
            expr_vals=self.expr_vals.to(device=device, non_blocking=non_blocking),
            pert_rows=_to_dev(self.pert_rows, device, non_blocking=non_blocking),
            pert_state_feats=_to_dev(self.pert_state_feats, device, non_blocking=non_blocking),
            pert_chunk_seqs=self.pert_chunk_seqs,
        )


@dataclass(frozen=True)
class CollatedAssayInputs:
    """Pre-indexed enzyme, MS protocol, continuous covariate, charge, and IM-physics tensors."""

    unique_enzymes: tuple[str, ...]
    row_enz_ids: torch.Tensor  # (N,) int64
    row_proc_head_ids: torch.Tensor  # (N,) int64
    q1_cont_idx: torch.Tensor | None  # (Kq,) int64 (non-zero continuous Q1 rows only)
    q1_cont_feats: torch.Tensor | None  # (Kq, 5) float32
    row_ms_paradigms: tuple[str, ...]
    row_ms_paradigm_ids: torch.Tensor  # (N,) int64
    ms_assay_uniq_keys: tuple[tuple[tuple[str, str], ...], ...]
    row_ms_assay_ids: torch.Tensor  # (N,) int64
    ms_cont_idx: torch.Tensor | None  # (Km,) int64 (non-zero continuous MS rows only)
    ms_cont_feats: torch.Tensor | None  # (Km, 5) float32
    ms_charge_nz_idx: torch.Tensor | None  # (Kc,) int64
    ms_charge_nz_feats: torch.Tensor | None  # (Kc, 4) float32
    row_eff_charges: tuple[int | None, ...]
    im_phys_feats: torch.Tensor | None  # (N_im, 7) float32 aligned with groups.ms_ion_mobility_rows
    row_thermal_temp_c: torch.Tensor | None = None  # (N,) float32 (NaN absent; None if all 37 C)

    def to(self, device: torch.device | str, *, non_blocking: bool = False) -> CollatedAssayInputs:
        return CollatedAssayInputs(
            unique_enzymes=self.unique_enzymes,
            row_enz_ids=self.row_enz_ids.to(device=device, non_blocking=non_blocking),
            row_proc_head_ids=self.row_proc_head_ids.to(device=device, non_blocking=non_blocking),
            q1_cont_idx=_to_dev(self.q1_cont_idx, device, non_blocking=non_blocking),
            q1_cont_feats=_to_dev(self.q1_cont_feats, device, non_blocking=non_blocking),
            row_ms_paradigms=self.row_ms_paradigms,
            row_ms_paradigm_ids=self.row_ms_paradigm_ids.to(
                device=device, non_blocking=non_blocking
            ),
            ms_assay_uniq_keys=self.ms_assay_uniq_keys,
            row_ms_assay_ids=self.row_ms_assay_ids.to(device=device, non_blocking=non_blocking),
            ms_cont_idx=_to_dev(self.ms_cont_idx, device, non_blocking=non_blocking),
            ms_cont_feats=_to_dev(self.ms_cont_feats, device, non_blocking=non_blocking),
            ms_charge_nz_idx=_to_dev(self.ms_charge_nz_idx, device, non_blocking=non_blocking),
            ms_charge_nz_feats=_to_dev(self.ms_charge_nz_feats, device, non_blocking=non_blocking),
            row_eff_charges=self.row_eff_charges,
            im_phys_feats=_to_dev(self.im_phys_feats, device, non_blocking=non_blocking),
            row_thermal_temp_c=_to_dev(self.row_thermal_temp_c, device, non_blocking=non_blocking),
        )


@dataclass(frozen=True)
class CollatedBindingPairs:
    """Pre-deduplicated candidate pairs, 4D MHC ectodomains, and pre-aligned IMGT surface slots."""

    n_cands: int
    unique_pairs: tuple[tuple[str, str, str, bool | None], ...]
    unique_mhc4d: tuple[tuple[str, str, str | None, str | None], ...]
    unique_alleles: tuple[tuple[str, str, bool | None], ...]
    cand_row_ids_list: tuple[int, ...]
    cand_pair_ids_list: tuple[int, ...]
    cand_mhc4d_ids_list: tuple[int, ...]
    cand_row_t: torch.Tensor | None  # (C,) int64
    cand_pair_t: torch.Tensor | None  # (C,) int64
    cand_m4_t: torch.Tensor | None  # (C,) int64
    cand_is_endog: torch.Tensor | None  # (C,) float32
    row_cand_spans: tuple[tuple[int, int], ...]
    has_multi_cand: bool
    pair_al_idx: torch.Tensor | None  # (U_pair,) int64
    pair_pep_lens: torch.Tensor | None  # (U_pair,) int64
    pair_pep_raw_ids: torch.Tensor | None  # (U_pair, max_p) int64
    pair_surf_aa_ids: torch.Tensor | None  # (U_al, n_surface) int64
    pair_surf_ins: torch.Tensor | None  # (U_al, n_surface) float32
    pair_surf_topo_ids: torch.Tensor | None  # (U_al,) int64 (-1=None, 0=False, 1=True)
    mhc4d_surf_aa_ids: torch.Tensor | None  # (U_m4, n_surface) int64
    mhc4d_surf_ins: torch.Tensor | None  # (U_m4, n_surface) float32

    def to(self, device: torch.device | str, *, non_blocking: bool = False) -> CollatedBindingPairs:
        return CollatedBindingPairs(
            n_cands=self.n_cands,
            unique_pairs=self.unique_pairs,
            unique_mhc4d=self.unique_mhc4d,
            unique_alleles=self.unique_alleles,
            cand_row_ids_list=self.cand_row_ids_list,
            cand_pair_ids_list=self.cand_pair_ids_list,
            cand_mhc4d_ids_list=self.cand_mhc4d_ids_list,
            cand_row_t=_to_dev(self.cand_row_t, device, non_blocking=non_blocking),
            cand_pair_t=_to_dev(self.cand_pair_t, device, non_blocking=non_blocking),
            cand_m4_t=_to_dev(self.cand_m4_t, device, non_blocking=non_blocking),
            cand_is_endog=_to_dev(self.cand_is_endog, device, non_blocking=non_blocking),
            row_cand_spans=self.row_cand_spans,
            has_multi_cand=self.has_multi_cand,
            pair_al_idx=_to_dev(self.pair_al_idx, device, non_blocking=non_blocking),
            pair_pep_lens=_to_dev(self.pair_pep_lens, device, non_blocking=non_blocking),
            pair_pep_raw_ids=_to_dev(self.pair_pep_raw_ids, device, non_blocking=non_blocking),
            pair_surf_aa_ids=_to_dev(self.pair_surf_aa_ids, device, non_blocking=non_blocking),
            pair_surf_ins=_to_dev(self.pair_surf_ins, device, non_blocking=non_blocking),
            pair_surf_topo_ids=_to_dev(self.pair_surf_topo_ids, device, non_blocking=non_blocking),
            mhc4d_surf_aa_ids=_to_dev(self.mhc4d_surf_aa_ids, device, non_blocking=non_blocking),
            mhc4d_surf_ins=_to_dev(self.mhc4d_surf_ins, device, non_blocking=non_blocking),
        )


@dataclass(frozen=True)
class CollatedEndpointGroups:
    """Pre-partitioned endpoint dispatch index groups built on the CPU prefetch thread."""

    elution_rows: tuple[int, ...]
    elution_t: torch.Tensor | None
    surface_quantity_rows: tuple[int, ...]
    surface_quantity_t: torch.Tensor | None
    ms_flyability_rows: tuple[int, ...]
    ms_flyability_t: torch.Tensor | None
    processing_rows: tuple[int, ...]
    processing_t: torch.Tensor | None
    lab_bulk_rows: tuple[int, ...]
    lab_bulk_t: torch.Tensor | None
    endog_bulk_rows: tuple[int, ...]
    endog_bulk_t: torch.Tensor | None
    endog_bulk_c2_mask: torch.Tensor | None
    ms_ion_mobility_rows: tuple[int, ...]
    ms_ion_mobility_t: torch.Tensor | None
    ms_quantity_rows: tuple[tuple[int, str], ...]
    ms_quantity_t: torch.Tensor | None
    elution_quantity_rows: tuple[tuple[int, str], ...]
    elution_quantity_t: torch.Tensor | None
    binding_and_stability_rows: tuple[int, ...]
    nk_recognition_rows: tuple[tuple[int, str], ...]
    uncalibrated_pmhc_rows: tuple[int, ...]
    exogenous_tcell_rows: tuple[tuple[int, str, bool], ...]
    endogenous_tcell_rows: tuple[tuple[int, str], ...]

    def to(
        self, device: torch.device | str, *, non_blocking: bool = False
    ) -> CollatedEndpointGroups:
        return CollatedEndpointGroups(
            elution_rows=self.elution_rows,
            elution_t=_to_dev(self.elution_t, device, non_blocking=non_blocking),
            surface_quantity_rows=self.surface_quantity_rows,
            surface_quantity_t=_to_dev(self.surface_quantity_t, device, non_blocking=non_blocking),
            ms_flyability_rows=self.ms_flyability_rows,
            ms_flyability_t=_to_dev(self.ms_flyability_t, device, non_blocking=non_blocking),
            processing_rows=self.processing_rows,
            processing_t=_to_dev(self.processing_t, device, non_blocking=non_blocking),
            lab_bulk_rows=self.lab_bulk_rows,
            lab_bulk_t=_to_dev(self.lab_bulk_t, device, non_blocking=non_blocking),
            endog_bulk_rows=self.endog_bulk_rows,
            endog_bulk_t=_to_dev(self.endog_bulk_t, device, non_blocking=non_blocking),
            endog_bulk_c2_mask=_to_dev(self.endog_bulk_c2_mask, device, non_blocking=non_blocking),
            ms_ion_mobility_rows=self.ms_ion_mobility_rows,
            ms_ion_mobility_t=_to_dev(self.ms_ion_mobility_t, device, non_blocking=non_blocking),
            ms_quantity_rows=self.ms_quantity_rows,
            ms_quantity_t=_to_dev(self.ms_quantity_t, device, non_blocking=non_blocking),
            elution_quantity_rows=self.elution_quantity_rows,
            elution_quantity_t=_to_dev(self.elution_quantity_t, device, non_blocking=non_blocking),
            binding_and_stability_rows=self.binding_and_stability_rows,
            nk_recognition_rows=self.nk_recognition_rows,
            uncalibrated_pmhc_rows=self.uncalibrated_pmhc_rows,
            exogenous_tcell_rows=self.exogenous_tcell_rows,
            endogenous_tcell_rows=self.endogenous_tcell_rows,
        )


@dataclass(frozen=True)
class CollatedV8Batch:
    """Self-contained pinned numeric batch consumed directly by ``PrestoV8.forward_collated``."""

    n: int
    rows: tuple[Observation, ...]
    surface_only: bool
    compute_receptors: bool
    resolved_recs: tuple[ReceptorInput, ...]
    dock_rec_names: frozenset[str]
    seqs: CollatedSeqBuckets
    junctions: CollatedJunctions
    bio_ctx: CollatedBioContext
    assays: CollatedAssayInputs
    binding: CollatedBindingPairs
    groups: CollatedEndpointGroups | None
    erap_arrays: dict[str, torch.Tensor] | None = None

    def to(self, device: torch.device | str, *, non_blocking: bool = False) -> CollatedV8Batch:
        return CollatedV8Batch(
            n=self.n,
            rows=self.rows,
            surface_only=self.surface_only,
            compute_receptors=self.compute_receptors,
            resolved_recs=self.resolved_recs,
            dock_rec_names=self.dock_rec_names,
            seqs=self.seqs.to(device=device, non_blocking=non_blocking),
            junctions=self.junctions.to(device=device, non_blocking=non_blocking),
            bio_ctx=self.bio_ctx.to(device=device, non_blocking=non_blocking),
            assays=self.assays.to(device=device, non_blocking=non_blocking),
            binding=self.binding.to(device=device, non_blocking=non_blocking),
            groups=(
                self.groups.to(device=device, non_blocking=non_blocking)
                if self.groups is not None
                else None
            ),
            erap_arrays=(
                {
                    k: v.to(device=device, non_blocking=non_blocking)
                    for k, v in self.erap_arrays.items()
                }
                if self.erap_arrays is not None
                else None
            ),
        )


def collate_observations_to_v8_batch(
    rows: Sequence[Observation],
    model: Any,
    *,
    receptors: Sequence[str | ReceptorInput] | None = None,
    compute_receptors: bool = True,
    surface_only: bool = False,
    training: bool | None = None,
    pin_memory: bool = False,
) -> CollatedV8Batch:
    """Pre-collate ``rows`` into a pinned numeric ``CollatedV8Batch`` on CPU."""
    from ..models.presto_v6 import resolve_row_immune_species
    from ..models.presto_v8 import (
        _AA_ASCII_LUT,
        _CELL_TO_IDX,
        _FLANK_AA_LUT,
        _LOC_TO_IDX,
        DEFAULT_BINDING_ENDPOINTS,
        STANDARD_RECEPTOR_BUNDLE,
        ContinuousAssayModulator,
        _extract_precursor_charge,
        _normalize_cell_type,
        _peptide_im_physics_features,
        infer_ms_acquisition_paradigm,
    )

    rows_t = tuple(rows)
    n = len(rows_t)
    eff_receptors = STANDARD_RECEPTOR_BUNDLE if receptors is None else receptors
    is_train = bool(model.training) if training is None else bool(training)
    cfg = model.config
    has_surf_enc = getattr(model, "groove_surface_encoder", None) is not None
    surf_indices: tuple[int, ...] | None = (
        tuple(model.groove_surface_encoder.surface_indices) if has_surf_enc else None
    )
    use_aux_cnn = getattr(model, "aux_protein_encoder", None) is not None
    use_ded_ms = getattr(model, "ms_backbone", None) is not None
    use_sep_lab = getattr(model, "lab_digestion_head", None) is not None
    use_dual_proc = bool(cfg.use_dual_processing)
    has_im_phys = getattr(model, "im_phys_head", None) is not None

    # 1. Resolve immune receptors (CD8/CD4/NK)
    resolved_recs: list[ReceptorInput] = []
    dock_rec_names: set[str] = set()
    nk_aliases: set[str] = set()
    cr_aliases: set[str] = set()
    if not surface_only:
        for row in rows_t:
            if row.endpoint.startswith("pmhc_quantity:nk_"):
                nk_aliases.add(row.endpoint.split("pmhc_quantity:nk_", 1)[1])
            eff_cr = row.context.coreceptor_override or row.context.coreceptor
            if eff_cr in ("CD8", "CD4"):
                cr_aliases.add(eff_cr)
            elif eff_cr == "both":
                cr_aliases.update(("CD8", "CD4"))
    if (not surface_only) and (compute_receptors or nk_aliases or cr_aliases):
        host_species: list[str | None] = [None]
        seen_sp: set[str | None] = {None}
        for row in rows_t:
            for sp in (
                resolve_row_immune_species(row),
                *(m.species1 for m in row.mhc),
                *(m.species2 for m in row.mhc),
            ):
                if sp and sp not in seen_sp:
                    seen_sp.add(sp)
                    host_species.append(sp)
        seen_rec: set[str] = set()
        dock_in: list[str | ReceptorInput] = list(eff_receptors) if compute_receptors else []
        dock_in.extend(sorted(nk_aliases))
        extra_cr_in: list[str] = sorted(cr_aliases)
        for is_dock, rec_list in ((True, dock_in), (False, extra_cr_in)):
            for r in rec_list:
                if isinstance(r, ReceptorInput):
                    if is_dock:
                        dock_rec_names.add(r.name)
                    if r.name not in seen_rec:
                        seen_rec.add(r.name)
                        resolved_recs.append(r)
                    continue
                for sp in host_species:
                    try:
                        rr = resolve_receptor(r, species=sp)
                    except (KeyError, ValueError):
                        continue
                    if is_dock:
                        dock_rec_names.add(rr.name)
                    if rr.name not in seen_rec:
                        seen_rec.add(rr.name)
                        resolved_recs.append(rr)

    # 2. Sequence bags & biological context pre-indexing (single pass over rows!)
    seq_bag: list[str] = []
    mhc_aux_bag: list[str] = []
    ctx_aux_bag: list[str] = []
    cell_ids = np.zeros((n,), dtype=np.int64)
    loc_ids = np.zeros((n,), dtype=np.int64)
    expr_vals = np.zeros((n, 1), dtype=np.float32)
    pert_rows: list[int] = []
    pert_state_feats: list[tuple[float, float, float, float]] = []
    pert_chunk_seqs: list[tuple[str, ...]] = []

    enz_cache: dict[str, int] = {}
    uniq_enzymes: list[str] = []
    row_enz_ids = np.zeros((n,), dtype=np.int64)
    row_proc_head_ids = np.zeros((n,), dtype=np.int64)
    q1_cont_idx_l: list[int] = []
    q1_cont_feats_l: list[tuple[float, float, float, float, float]] = []

    row_ms_paradigms: list[str] = []
    row_ms_paradigm_ids = np.zeros((n,), dtype=np.int64)
    ms_key_to_i: dict[tuple[tuple[str, str], ...], int] = {}
    ms_assay_uniq_keys: list[tuple[tuple[str, str], ...]] = []
    row_ms_assay_ids = np.zeros((n,), dtype=np.int64)
    ms_cont_idx_l: list[int] = []
    ms_cont_feats_l: list[tuple[float, float, float, float, float]] = []
    ms_chg_idx_l: list[int] = []
    ms_chg_feats_l: list[tuple[float, float, float, float]] = []
    row_eff_charges: list[int | None] = []
    row_thermal_temps = np.full((n,), np.nan, dtype=np.float32)
    has_non37_temp = False
    chg_drop_p = float(cfg.charge_dropout_p) if is_train else 0.0

    # Candidate MHC deduplication
    pair_to_idx: dict[tuple[str, str, str, bool | None], int] = {}
    unique_pairs: list[tuple[str, str, str, bool | None]] = []
    mhc4d_to_idx: dict[tuple[str, str, str | None, str | None], int] = {}
    unique_mhc4d: list[tuple[str, str, str | None, str | None]] = []
    cand_row_ids: list[int] = []
    cand_pair_ids: list[int] = []
    cand_mhc4d_ids: list[int] = []
    cand_is_endog_l: list[float] = []
    row_cand_spans: list[tuple[int, int]] = []
    c_cur = 0

    # Processing junctions
    w = int(cfg.flank_window)
    junc_rows: list[int] = []
    junc_tuples: list[tuple[str, str, str, bool, bool]] = []
    endo_flags = np.zeros((n,), dtype=np.bool_)
    any_endo = False

    for i, row in enumerate(rows_t):
        ctx = row.context
        if row.peptide:
            seq_bag.append(row.peptide)
        if not surface_only:
            if row.tcr_a:
                seq_bag.append(row.tcr_a)
            if row.tcr_b:
                seq_bag.append(row.tcr_b)

        # MHC candidates & sequences
        if not row.mhc:
            row_cand_spans.append((c_cur, c_cur))
        else:
            s0 = c_cur
            is_endog_v = 0.0 if ctx.delivery in ("peptide", "preformed_pmhc") else 1.0
            for m in row.mhc:
                if not has_surf_enc:
                    mhc_aux_bag.extend((m.groove1, m.groove2))
                if m.stalk1:
                    mhc_aux_bag.append(m.stalk1)
                if m.stalk2:
                    mhc_aux_bag.append(m.stalk2)
                pk = (row.peptide, m.groove1, m.groove2, m.grooves_on_same_chain)
                pi = pair_to_idx.get(pk)
                if pi is None:
                    pi = len(unique_pairs)
                    pair_to_idx[pk] = pi
                    unique_pairs.append(pk)
                mk = (m.groove1, m.groove2, m.stalk1, m.stalk2)
                mi = mhc4d_to_idx.get(mk)
                if mi is None:
                    mi = len(unique_mhc4d)
                    mhc4d_to_idx[mk] = mi
                    unique_mhc4d.append(mk)
                cand_row_ids.append(i)
                cand_pair_ids.append(pi)
                cand_mhc4d_ids.append(mi)
                cand_is_endog_l.append(is_endog_v)
                c_cur += 1
            row_cand_spans.append((s0, c_cur))

        # Processing junctions
        if ctx.candidate_junctions:
            for j in ctx.candidate_junctions:
                junc_rows.append(i)
                junc_tuples.append(
                    (
                        row.peptide,
                        (j.source_n or "")[-w:],
                        (j.source_c or "")[:w],
                        bool(j.n_terminus),
                        bool(j.c_terminus),
                    )
                )
        else:
            junc_rows.append(i)
            junc_tuples.append(
                (
                    row.peptide,
                    (ctx.source_n or "")[-w:],
                    (ctx.source_c or "")[:w],
                    bool(ctx.n_terminus),
                    bool(ctx.c_terminus),
                )
            )
        if use_dual_proc and is_endolysosomal_observation(row):
            endo_flags[i] = True
            any_endo = True

        # Biological context
        ct = _normalize_cell_type(ctx.cell_type_override or ctx.cell_type)
        if ct and ct in _CELL_TO_IDX:
            cell_ids[i] = _CELL_TO_IDX[ct] + 1
        if ctx.source_localization in _LOC_TO_IDX:
            loc_ids[i] = _LOC_TO_IDX[ctx.source_localization] + 1
        if ctx.source_expression is not None and math.isfinite(float(ctx.source_expression)):
            v = float(ctx.source_expression)
            expr_vals[i, 0] = math.log1p(max(0.0, v)) if ctx.source_expression_unit == "tpm" else v

        merged_c = (
            {**ctx.components, **ctx.component_overrides}
            if ctx.component_overrides
            else ctx.components
        )
        for name, comp in merged_c.items():
            st = str(comp.state or "").strip().lower()
            mag = 0.0
            if st == "lost":
                mag = -1.0
            elif st == "reduced":
                mag = -0.5
            elif st in ("elevated", "overexpressed", "increased", "high"):
                mag = 1.0
            act_v = 0.0
            if st != "intact" and comp.activity is not None and math.isfinite(float(comp.activity)):
                u_norm = str(comp.unit or "").strip().lower()
                raw_a = float(comp.activity)
                act_v = raw_a if u_norm == "log1p_tpm" else math.log1p(max(0.0, raw_a))
            if mag == 0.0 and act_v == 0.0:
                continue
            chunks = resolve_gene_sequences(name)
            if chunks:
                ctx_aux_bag.extend(chunks)
                pert_rows.append(i)
                pert_state_feats.append((mag, act_v, 0.0, 0.0))
                pert_chunk_seqs.append(chunks)

        merged_cy = (
            {**ctx.cytokines, **ctx.cytokine_overrides} if ctx.cytokine_overrides else ctx.cytokines
        )
        for name, exp in merged_cy.items():
            if exp.state != "present":
                continue
            dose_v = (
                math.log1p(max(0.0, float(exp.dose)))
                if (exp.dose is not None and math.isfinite(float(exp.dose)))
                else 0.0
            )
            dur_v = (
                math.log1p(max(0.0, float(exp.duration_hours)))
                if (exp.duration_hours is not None and math.isfinite(float(exp.duration_hours)))
                else 0.0
            )
            chunks = resolve_cytokine_sequences(name)
            if chunks:
                ctx_aux_bag.extend(chunks)
                pert_rows.append(i)
                pert_state_feats.append((1.0, dose_v, dur_v, 1.0))
                pert_chunk_seqs.append(chunks)

        merged_in = (
            {**ctx.interventions, **ctx.intervention_overrides}
            if ctx.intervention_overrides
            else ctx.interventions
        )
        for name, ass in merged_in.items():
            if ass.state != "present":
                continue
            chunks, sign = parse_intervention_name_and_sign(name)
            if chunks:
                ctx_aux_bag.extend(chunks)
                pert_rows.append(i)
                pert_state_feats.append((sign, 0.0, 0.0, sign))
                pert_chunk_seqs.append(chunks)

        # Enzyme & Q1 continuous covariates
        enz_s = str(ctx.enzyme or "none").lower()
        is_tap_ic50 = row.endpoint == "tap_ic50"
        is_tap_bin = row.endpoint == "tap_transport" or (enz_s == "tap" and not is_tap_ic50)
        eff_enz = (
            "tap"
            if (is_tap_ic50 or is_tap_bin)
            else (
                "proteasome"
                if (
                    enz_s == "none"
                    and (
                        row.endpoint == "proteasome_observation"
                        or is_mapp_proteasome_observation(row)
                    )
                )
                else enz_s
            )
        )
        ei = enz_cache.get(eff_enz)
        if ei is None:
            ei = len(uniq_enzymes)
            enz_cache[eff_enz] = ei
            uniq_enzymes.append(eff_enz)
            ctx_aux_bag.extend(resolve_enzyme_sequences(eff_enz))
        row_enz_ids[i] = ei
        row_proc_head_ids[i] = 2 if is_tap_ic50 else (1 if is_tap_bin else 0)
        t_row = ContinuousAssayModulator.extract_temperature_c(ctx)
        if t_row is not None:
            row_thermal_temps[i] = float(t_row)
            if abs(t_row - 37.0) > 1e-3:
                has_non37_temp = True

        if not surface_only:
            if row.endpoint in (
                "digest_observation",
                "proteasome_observation",
                "tap_transport",
                "tap_ic50",
                "bulk_observation",
                "elution_processing_observation",
            ) or row.endpoint.startswith(("digest_quantity:", "bulk_quantity:")):
                q1_vec = ContinuousAssayModulator.extract_normalized_vector(ctx)
                if q1_vec != (0.0, 0.0, 0.0, 0.0, 0.0):
                    q1_cont_idx_l.append(i)
                    q1_cont_feats_l.append(q1_vec)

            mp = infer_ms_acquisition_paradigm(row.endpoint, ctx.ms_assay)
            row_ms_paradigms.append(mp)
            row_ms_paradigm_ids[i] = _MS_PARADIGM_TO_IDX.get(mp, 0)
            canon_ma = canonicalize_ms_assay_context(ctx.ms_assay)
            ma_key = tuple(sorted(canon_ma.items())) if canon_ma else ()
            mi_k = ms_key_to_i.get(ma_key)
            if mi_k is None:
                mi_k = len(ms_assay_uniq_keys)
                ms_key_to_i[ma_key] = mi_k
                ms_assay_uniq_keys.append(ma_key)
            row_ms_assay_ids[i] = mi_k
            if row.endpoint.startswith(("ms_", "elution_", "bulk_", "digest_", "untyped_mhc_ms")):
                strip_t_ms = row.endpoint.startswith(("elution_", "cellular_quantity:")) or bool(
                    row.mhc
                )
                ms_vec = ContinuousAssayModulator.extract_normalized_vector(
                    ctx, strip_temperature=strip_t_ms
                )
                if ms_vec != (0.0, 0.0, 0.0, 0.0, 0.0):
                    ms_cont_idx_l.append(i)
                    ms_cont_feats_l.append(ms_vec)
            z_chg = _extract_precursor_charge(row)
            if (
                z_chg is not None
                and chg_drop_p > 0.0
                and row.endpoint == "ms_quantity:ion_mobility"
                and float(torch.rand((), device="cpu").item()) < chg_drop_p
            ):
                z_chg = None
            row_eff_charges.append(z_chg)
            if z_chg is not None and z_chg >= 1:
                zf = float(z_chg)
                ms_chg_idx_l.append(i)
                ms_chg_feats_l.append((zf / 3.0, 1.0 / zf, math.log(zf), 1.0))

    rec_aux_bag: list[str] = []
    for rec in resolved_recs:
        if rec.chain1:
            rec_aux_bag.append(rec.chain1)
        if rec.chain2:
            rec_aux_bag.append(rec.chain2)
    # Exact same aux sequence order as forward_batch: MHC -> receptors -> context/enzymes!
    aux_bag: list[str] = [*mhc_aux_bag, *rec_aux_bag, *ctx_aux_bag]

    # 3. Bucket & tokenize main, aux, and dedicated-MS sequences
    if use_aux_cnn:
        main_buckets = _tokenize_seq_buckets(seq_bag, _AA_ASCII_LUT, pin_memory=pin_memory)
        main_seen = {s for _, _, seqs in main_buckets for s in seqs}
        aux_only = [s for s in aux_bag if s and s not in main_seen]
        aux_buckets = _tokenize_seq_buckets(aux_only, _AA_ASCII_LUT, pin_memory=pin_memory)
    else:
        all_in = (*seq_bag, *aux_bag)
        main_buckets = _tokenize_seq_buckets(all_in, _AA_ASCII_LUT, pin_memory=pin_memory)
        aux_buckets = ()

    ms_buckets: tuple[tuple[int, torch.Tensor, tuple[str, ...]], ...] = ()
    ms_row_idx_t: torch.Tensor | None = None
    if (not surface_only) and use_ded_ms and n > 0:
        ms_buckets = _tokenize_seq_buckets(
            [r.peptide for r in rows_t], _AA_ASCII_LUT, pin_memory=pin_memory
        )
        ms_seq_to_flat: dict[str, int] = {}
        flat_cur = 0
        for _, _, b_seqs in ms_buckets:
            for s in b_seqs:
                ms_seq_to_flat[s] = flat_cur
                flat_cur += 1
        ms_row_idx_t = _pin(
            torch.tensor([ms_seq_to_flat[r.peptide] for r in rows_t], dtype=torch.long),
            pin_memory,
        )

    # 4. Tokenize processing junctions
    m_junc = len(junc_tuples)
    j_pep_lens = [len(t[0]) for t in junc_tuples]
    max_j_p = max(j_pep_lens) if j_pep_lens else 1
    j_tok_arr = np.full((m_junc, 2 * w + max_j_p), 20, dtype=np.int64)
    j_nt_np = np.zeros((m_junc, 1), dtype=np.float32)
    j_ct_np = np.zeros((m_junc, 1), dtype=np.float32)
    for ji, (pep, sn, sc, nt, ct) in enumerate(junc_tuples):
        lp = len(pep)
        if sn:
            b = np.frombuffer(sn.encode("ascii"), dtype=np.uint8)
            j_tok_arr[ji, w - len(sn) : w] = _FLANK_AA_LUT[b]
        if lp > 0:
            pb = np.frombuffer(pep.encode("ascii"), dtype=np.uint8)
            j_tok_arr[ji, w : w + lp] = _FLANK_AA_LUT[pb]
        if sc:
            b = np.frombuffer(sc.encode("ascii"), dtype=np.uint8)
            j_tok_arr[ji, w + lp : w + lp + len(sc)] = _FLANK_AA_LUT[b]
        j_nt_np[ji, 0] = 1.0 if nt else 0.0
        j_ct_np[ji, 0] = 1.0 if ct else 0.0

    # 5. Pre-align binding pairs & IMGT surface tensors (LRU-cached per unique allele!)
    n_cands = c_cur
    allele_to_idx: dict[tuple[str, str, bool | None], int] = {}
    unique_alleles: list[tuple[str, str, bool | None]] = []
    pair_allele_idx: list[int] = []
    for _pep, g1, g2, same_chain in unique_pairs:
        ak = (g1, g2, same_chain)
        ai = allele_to_idx.get(ak)
        if ai is None:
            ai = len(unique_alleles)
            allele_to_idx[ak] = ai
            unique_alleles.append(ak)
        pair_allele_idx.append(ai)

    pair_al_t: torch.Tensor | None = None
    pair_pep_lens_t: torch.Tensor | None = None
    pair_pep_raw_t: torch.Tensor | None = None
    pair_surf_aa_t: torch.Tensor | None = None
    pair_surf_ins_t: torch.Tensor | None = None
    pair_surf_topo_t: torch.Tensor | None = None
    mhc4d_surf_aa_t: torch.Tensor | None = None
    mhc4d_surf_ins_t: torch.Tensor | None = None

    if n_cands > 0:
        u_pair_lens = [len(p[0]) for p in unique_pairs]
        max_up = max(u_pair_lens)
        p_raw_arr = np.zeros((len(unique_pairs), max_up), dtype=np.int64)
        for p_i, pair in enumerate(unique_pairs):
            bp = np.frombuffer(pair[0].encode("ascii"), dtype=np.uint8)
            p_raw_arr[p_i, : bp.size] = _AA_ASCII_LUT[bp]
        pair_al_t = _pin(torch.tensor(pair_allele_idx, dtype=torch.long), pin_memory)
        pair_pep_lens_t = _pin(torch.tensor(u_pair_lens, dtype=torch.long), pin_memory)
        pair_pep_raw_t = _pin(torch.from_numpy(p_raw_arr), pin_memory)

        if surf_indices is not None:
            n_s = len(surf_indices)
            n_al = len(unique_alleles)
            al_aa = np.empty((n_al, n_s), dtype=np.int64)
            al_ins = np.empty((n_al, n_s), dtype=np.float32)
            al_topo = np.full((n_al,), -1, dtype=np.int64)
            for al_i, (g1, g2, sc) in enumerate(unique_alleles):
                aa_i, ins_i = _cached_surface_alignment(g1, g2, surf_indices)
                al_aa[al_i] = aa_i
                al_ins[al_i] = ins_i
                if sc is not None:
                    al_topo[al_i] = 1 if sc else 0
            pair_surf_aa_t = _pin(torch.from_numpy(al_aa), pin_memory)
            pair_surf_ins_t = _pin(torch.from_numpy(al_ins), pin_memory)
            pair_surf_topo_t = _pin(torch.from_numpy(al_topo), pin_memory)

            n_m4 = len(unique_mhc4d)
            m4_aa = np.empty((n_m4, n_s), dtype=np.int64)
            m4_ins = np.empty((n_m4, n_s), dtype=np.float32)
            for m_i, (g1, g2, _s1, _s2) in enumerate(unique_mhc4d):
                aa_i, ins_i = _cached_surface_alignment(g1, g2, surf_indices)
                m4_aa[m_i] = aa_i
                m4_ins[m_i] = ins_i
            mhc4d_surf_aa_t = _pin(torch.from_numpy(m4_aa), pin_memory)
            mhc4d_surf_ins_t = _pin(torch.from_numpy(m4_ins), pin_memory)

    # 6. Pre-partition endpoint dispatch groups & lab-digestion / IM-physics features
    groups: CollatedEndpointGroups | None = None
    lab_dig_coll: CollatedLabDigestionInputs | None = None
    im_phys_t: torch.Tensor | None = None
    if not surface_only:
        elution_rows: list[int] = []
        surface_quantity_rows: list[int] = []
        ms_flyability_rows: list[int] = []
        processing_rows: list[int] = []
        lab_bulk_rows: list[int] = []
        endog_bulk_rows: list[int] = []
        ms_ion_mobility_rows: list[int] = []
        ms_quantity_rows: list[tuple[int, str]] = []
        elution_quantity_rows: list[tuple[int, str]] = []
        binding_and_stability_rows: list[int] = []
        nk_recognition_rows: list[tuple[int, str]] = []
        uncalibrated_pmhc_rows: list[int] = []
        exogenous_tcell_rows: list[tuple[int, str, bool]] = []
        endogenous_tcell_rows: list[tuple[int, str]] = []

        bind_stab_eps = set(DEFAULT_BINDING_ENDPOINTS) | {
            "affinity_mixed",
            "half_life",
            "koff",
            "kon",
            "tm",
            "td50",
        }
        for r_i, row in enumerate(rows_t):
            ep = row.endpoint
            has_mhc = row_cand_spans[r_i][1] > row_cand_spans[r_i][0]
            ms_p = row_ms_paradigms[r_i]
            if ep.startswith("ms_quantity:"):
                dom = ep.split(":", 1)[1].lower() if ":" in ep else ""
                if dom.startswith(("retention_time", "rt")):
                    ms_quantity_rows.append((r_i, "ms_retention_time"))
                elif dom.startswith(("ion_mobility", "im", "inv_k0")):
                    if has_im_phys:
                        ms_ion_mobility_rows.append(r_i)
                    else:
                        ms_quantity_rows.append((r_i, "ms_ion_mobility"))
                else:
                    ep_c = f"elution_quantity_{ms_p}" if ms_p != "unknown" else "elution_quantity"
                    ms_quantity_rows.append((r_i, ep_c))
                continue
            if ep in (
                "digest_observation",
                "proteasome_observation",
                "tap_transport",
                "tap_ic50",
            ) or ep.startswith("digest_quantity:"):
                processing_rows.append(r_i)
                continue
            if ep in ("elution_processing_observation", "untyped_mhc_ms_observation"):
                if has_mhc:
                    raise ValueError(f"{ep} is allele-less and forbids MHC grooves")
                endog_bulk_rows.append(r_i)
                continue
            if ep == "bulk_observation" or ep.startswith("bulk_quantity:"):
                if use_sep_lab and not is_mapp_proteasome_observation(row):
                    lab_bulk_rows.append(r_i)
                else:
                    endog_bulk_rows.append(r_i)
                continue
            if ep == "ms_response":
                ms_flyability_rows.append(r_i)
                continue
            if ep == "elution_observation":
                if not has_mhc:
                    raise ValueError(f"{ep} requires resolved MHC grooves")
                elution_rows.append(r_i)
            elif ep.startswith("elution_quantity:"):
                if not has_mhc:
                    raise ValueError(f"{ep} requires resolved MHC grooves")
                elution_quantity_rows.append((r_i, ms_p))
            elif ep.startswith("cellular_quantity:"):
                if not has_mhc:
                    raise ValueError(f"{ep} requires resolved MHC grooves")
                surface_quantity_rows.append(r_i)
            elif ep in bind_stab_eps:
                if not has_mhc:
                    raise ValueError(f"{ep} requires resolved MHC grooves")
                binding_and_stability_rows.append(r_i)
            elif ep.startswith("pmhc_quantity:nk_"):
                if not has_mhc:
                    raise ValueError(f"{ep} requires resolved MHC grooves")
                nk_recognition_rows.append((r_i, ep.split("pmhc_quantity:nk_", 1)[1]))
            elif ep.startswith("pmhc_quantity:"):
                if not has_mhc:
                    raise ValueError(f"{ep} requires resolved MHC grooves")
                uncalibrated_pmhc_rows.append(r_i)
            elif ep in ("tcell_response", "tcr_binding", "tcr_response"):
                if not has_mhc:
                    raise ValueError(f"{ep} requires resolved MHC grooves")
                fam = (
                    row.tcell_track.family
                    if row.tcell_track is not None
                    else ("tcr_binding" if ep == "tcr_binding" else "soluble_factor_release")
                )
                is_exog = (
                    ep == "tcr_binding"
                    or fam == "pmhc_multimer"
                    or row.context.delivery in ("peptide", "preformed_pmhc")
                )
                if is_exog:
                    add_exog = fam != "pmhc_multimer" and ep != "tcr_binding"
                    exogenous_tcell_rows.append((r_i, fam, add_exog))
                else:
                    endogenous_tcell_rows.append((r_i, fam))
            else:
                raise ValueError(f"unsupported endpoint for PrestoV8.forward_batch: {ep!r}")

        if lab_bulk_rows and use_sep_lab:
            lab_dig_coll = collate_lab_digestion_observations(
                [rows_t[r_i] for r_i in lab_bulk_rows], pin_memory=pin_memory
            )
        if ms_ion_mobility_rows and has_im_phys:
            im_phys_t = _pin(
                torch.tensor(
                    [
                        _peptide_im_physics_features(rows_t[r_i].peptide, row_eff_charges[r_i])
                        for r_i in ms_ion_mobility_rows
                    ],
                    dtype=torch.float32,
                ),
                pin_memory,
            )

        c2_mask_t: torch.Tensor | None = None
        if use_dual_proc and endog_bulk_rows:
            c2_flags = [
                rows_t[r_i].endpoint == "untyped_mhc_ms_observation"
                and str((rows_t[r_i].provenance or {}).get("processing_mhc_class") or "").upper()
                == "II"
                for r_i in endog_bulk_rows
            ]
            if any(c2_flags):
                c2_mask_t = _pin(torch.tensor(c2_flags, dtype=torch.bool), pin_memory)

        def _idx_t(lst: Sequence[int]) -> torch.Tensor | None:
            return _pin(torch.tensor(lst, dtype=torch.long), pin_memory) if lst else None

        groups = CollatedEndpointGroups(
            elution_rows=tuple(elution_rows),
            elution_t=_idx_t(elution_rows),
            surface_quantity_rows=tuple(surface_quantity_rows),
            surface_quantity_t=_idx_t(surface_quantity_rows),
            ms_flyability_rows=tuple(ms_flyability_rows),
            ms_flyability_t=_idx_t(ms_flyability_rows),
            processing_rows=tuple(processing_rows),
            processing_t=_idx_t(processing_rows),
            lab_bulk_rows=tuple(lab_bulk_rows),
            lab_bulk_t=_idx_t(lab_bulk_rows),
            endog_bulk_rows=tuple(endog_bulk_rows),
            endog_bulk_t=_idx_t(endog_bulk_rows),
            endog_bulk_c2_mask=c2_mask_t,
            ms_ion_mobility_rows=tuple(ms_ion_mobility_rows),
            ms_ion_mobility_t=_idx_t(ms_ion_mobility_rows),
            ms_quantity_rows=tuple(ms_quantity_rows),
            ms_quantity_t=_idx_t([x[0] for x in ms_quantity_rows]),
            elution_quantity_rows=tuple(elution_quantity_rows),
            elution_quantity_t=_idx_t([x[0] for x in elution_quantity_rows]),
            binding_and_stability_rows=tuple(binding_and_stability_rows),
            nk_recognition_rows=tuple(nk_recognition_rows),
            uncalibrated_pmhc_rows=tuple(uncalibrated_pmhc_rows),
            exogenous_tcell_rows=tuple(exogenous_tcell_rows),
            endogenous_tcell_rows=tuple(endogenous_tcell_rows),
        )

    return CollatedV8Batch(
        n=n,
        rows=rows_t,
        surface_only=surface_only,
        compute_receptors=compute_receptors,
        resolved_recs=tuple(resolved_recs),
        dock_rec_names=frozenset(dock_rec_names),
        seqs=CollatedSeqBuckets(
            main_buckets=main_buckets,
            aux_buckets=aux_buckets,
            ms_buckets=ms_buckets,
            ms_row_idx=ms_row_idx_t,
        ),
        junctions=CollatedJunctions(
            tokens=_pin(torch.from_numpy(j_tok_arr), pin_memory),
            pep_lens=_pin(torch.tensor(j_pep_lens, dtype=torch.long), pin_memory),
            c_pos=_pin(
                torch.tensor([w + lp - 1 for lp in j_pep_lens], dtype=torch.long), pin_memory
            ),
            nt_flags=_pin(torch.from_numpy(j_nt_np), pin_memory),
            ct_flags=_pin(torch.from_numpy(j_ct_np), pin_memory),
            junc_row_ids=_pin(torch.tensor(junc_rows, dtype=torch.long), pin_memory),
            max_p=max_j_p,
            row_is_endo_proc=_pin(torch.from_numpy(endo_flags), pin_memory) if any_endo else None,
            lab_digestion=lab_dig_coll,
        ),
        bio_ctx=CollatedBioContext(
            cell_ids=_pin(torch.from_numpy(cell_ids), pin_memory),
            loc_ids=_pin(torch.from_numpy(loc_ids), pin_memory),
            expr_vals=_pin(torch.from_numpy(expr_vals), pin_memory),
            pert_rows=(
                _pin(torch.tensor(pert_rows, dtype=torch.long), pin_memory) if pert_rows else None
            ),
            pert_state_feats=(
                _pin(torch.tensor(pert_state_feats, dtype=torch.float32), pin_memory)
                if pert_state_feats
                else None
            ),
            pert_chunk_seqs=tuple(pert_chunk_seqs),
        ),
        assays=CollatedAssayInputs(
            unique_enzymes=tuple(uniq_enzymes),
            row_enz_ids=_pin(torch.from_numpy(row_enz_ids), pin_memory),
            row_proc_head_ids=_pin(torch.from_numpy(row_proc_head_ids), pin_memory),
            q1_cont_idx=(
                _pin(torch.tensor(q1_cont_idx_l, dtype=torch.long), pin_memory)
                if q1_cont_idx_l
                else None
            ),
            q1_cont_feats=(
                _pin(torch.tensor(q1_cont_feats_l, dtype=torch.float32), pin_memory)
                if q1_cont_feats_l
                else None
            ),
            row_ms_paradigms=tuple(row_ms_paradigms),
            row_ms_paradigm_ids=_pin(torch.from_numpy(row_ms_paradigm_ids), pin_memory),
            ms_assay_uniq_keys=tuple(ms_assay_uniq_keys),
            row_ms_assay_ids=_pin(torch.from_numpy(row_ms_assay_ids), pin_memory),
            ms_cont_idx=(
                _pin(torch.tensor(ms_cont_idx_l, dtype=torch.long), pin_memory)
                if ms_cont_idx_l
                else None
            ),
            ms_cont_feats=(
                _pin(torch.tensor(ms_cont_feats_l, dtype=torch.float32), pin_memory)
                if ms_cont_feats_l
                else None
            ),
            ms_charge_nz_idx=(
                _pin(torch.tensor(ms_chg_idx_l, dtype=torch.long), pin_memory)
                if ms_chg_idx_l
                else None
            ),
            ms_charge_nz_feats=(
                _pin(torch.tensor(ms_chg_feats_l, dtype=torch.float32), pin_memory)
                if ms_chg_feats_l
                else None
            ),
            row_eff_charges=tuple(row_eff_charges),
            im_phys_feats=im_phys_t,
            row_thermal_temp_c=(
                _pin(torch.from_numpy(row_thermal_temps), pin_memory) if has_non37_temp else None
            ),
        ),
        binding=CollatedBindingPairs(
            n_cands=n_cands,
            unique_pairs=tuple(unique_pairs),
            unique_mhc4d=tuple(unique_mhc4d),
            unique_alleles=tuple(unique_alleles),
            cand_row_ids_list=tuple(cand_row_ids),
            cand_pair_ids_list=tuple(cand_pair_ids),
            cand_mhc4d_ids_list=tuple(cand_mhc4d_ids),
            cand_row_t=(
                _pin(torch.tensor(cand_row_ids, dtype=torch.long), pin_memory)
                if n_cands > 0
                else None
            ),
            cand_pair_t=(
                _pin(torch.tensor(cand_pair_ids, dtype=torch.long), pin_memory)
                if n_cands > 0
                else None
            ),
            cand_m4_t=(
                _pin(torch.tensor(cand_mhc4d_ids, dtype=torch.long), pin_memory)
                if n_cands > 0
                else None
            ),
            cand_is_endog=(
                _pin(torch.tensor(cand_is_endog_l, dtype=torch.float32), pin_memory)
                if n_cands > 0
                else None
            ),
            row_cand_spans=tuple(row_cand_spans),
            has_multi_cand=any((s1 - s0) > 1 for s0, s1 in row_cand_spans),
            pair_al_idx=pair_al_t,
            pair_pep_lens=pair_pep_lens_t,
            pair_pep_raw_ids=pair_pep_raw_t,
            pair_surf_aa_ids=pair_surf_aa_t,
            pair_surf_ins=pair_surf_ins_t,
            pair_surf_topo_ids=pair_surf_topo_t,
            mhc4d_surf_aa_ids=mhc4d_surf_aa_t,
            mhc4d_surf_ins=mhc4d_surf_ins_t,
        ),
        groups=groups,
        erap_arrays=(
            model.erap_kinetics.prepare_batch_arrays_cpu(rows, pin_memory=pin_memory)
            if (getattr(model, "erap_kinetics", None) is not None and n > 0)
            else None
        ),
    )


def collate_binding_pairs_only(
    unique_pairs: Sequence[tuple[str, str, str, bool | None]],
    model: Any,
    *,
    extra_main_seqs: Sequence[str] = (),
    extra_aux_seqs: Sequence[str] = (),
    pin_memory: bool = False,
) -> tuple[CollatedSeqBuckets, CollatedBindingPairs]:
    """Pre-collate deduplicated ``(peptide, groove1, groove2, same_chain)`` binding pairs on CPU.

    Used to fuse auxiliary binding-contrast objectives (quantitative allele-diff, nested-set
    consistency, allele-swap) into ONE collated ``_encode_all_collated`` + ONE
    ``_encode_binding_pairs`` call with LRU-cached IMGT surface alignment and bucket-gather.
    """
    from ..models.presto_v8 import _AA_ASCII_LUT

    pairs_t = tuple(unique_pairs)
    n_pairs = len(pairs_t)
    has_surf_enc = getattr(model, "groove_surface_encoder", None) is not None
    surf_indices: tuple[int, ...] | None = (
        tuple(model.groove_surface_encoder.surface_indices) if has_surf_enc else None
    )
    use_aux_cnn = getattr(model, "aux_protein_encoder", None) is not None

    main_seqs: list[str] = [p[0] for p in pairs_t if p[0]]
    if extra_main_seqs:
        main_seqs.extend(s for s in extra_main_seqs if s)
    aux_seqs: list[str] = []
    if not has_surf_enc:
        for _pep, g1, g2, _sc in pairs_t:
            if g1:
                aux_seqs.append(g1)
            if g2:
                aux_seqs.append(g2)
    if extra_aux_seqs:
        aux_seqs.extend(s for s in extra_aux_seqs if s)

    if use_aux_cnn:
        main_buckets = _tokenize_seq_buckets(main_seqs, _AA_ASCII_LUT, pin_memory=pin_memory)
        aux_buckets = _tokenize_seq_buckets(aux_seqs, _AA_ASCII_LUT, pin_memory=pin_memory)
    else:
        main_buckets = _tokenize_seq_buckets(
            (*main_seqs, *aux_seqs), _AA_ASCII_LUT, pin_memory=pin_memory
        )
        aux_buckets = ()

    allele_to_idx: dict[tuple[str, str, bool | None], int] = {}
    unique_alleles: list[tuple[str, str, bool | None]] = []
    pair_allele_idx: list[int] = []
    for _pep, g1, g2, same_chain in pairs_t:
        ak = (g1, g2, same_chain)
        ai = allele_to_idx.get(ak)
        if ai is None:
            ai = len(unique_alleles)
            allele_to_idx[ak] = ai
            unique_alleles.append(ak)
        pair_allele_idx.append(ai)

    pair_al_t: torch.Tensor | None = None
    pair_pep_lens_t: torch.Tensor | None = None
    pair_pep_raw_t: torch.Tensor | None = None
    pair_surf_aa_t: torch.Tensor | None = None
    pair_surf_ins_t: torch.Tensor | None = None
    pair_surf_topo_t: torch.Tensor | None = None

    if n_pairs > 0:
        u_pair_lens = [len(p[0]) for p in pairs_t]
        max_up = max(u_pair_lens)
        p_raw_arr = np.zeros((n_pairs, max_up), dtype=np.int64)
        for p_i, pair in enumerate(pairs_t):
            bp = np.frombuffer(pair[0].encode("ascii"), dtype=np.uint8)
            p_raw_arr[p_i, : bp.size] = _AA_ASCII_LUT[bp]
        pair_al_t = _pin(torch.tensor(pair_allele_idx, dtype=torch.long), pin_memory)
        pair_pep_lens_t = _pin(torch.tensor(u_pair_lens, dtype=torch.long), pin_memory)
        pair_pep_raw_t = _pin(torch.from_numpy(p_raw_arr), pin_memory)

        if surf_indices is not None:
            n_s = len(surf_indices)
            n_al = len(unique_alleles)
            al_aa = np.empty((n_al, n_s), dtype=np.int64)
            al_ins = np.empty((n_al, n_s), dtype=np.float32)
            al_topo = np.full((n_al,), -1, dtype=np.int64)
            for al_i, (g1, g2, sc) in enumerate(unique_alleles):
                aa_i, ins_i = _cached_surface_alignment(g1, g2, surf_indices)
                al_aa[al_i] = aa_i
                al_ins[al_i] = ins_i
                if sc is not None:
                    al_topo[al_i] = 1 if sc else 0
            pair_surf_aa_t = _pin(torch.from_numpy(al_aa), pin_memory)
            pair_surf_ins_t = _pin(torch.from_numpy(al_ins), pin_memory)
            pair_surf_topo_t = _pin(torch.from_numpy(al_topo), pin_memory)

    seq_buckets = CollatedSeqBuckets(
        main_buckets=main_buckets,
        aux_buckets=aux_buckets,
        ms_buckets=(),
        ms_row_idx=None,
    )
    binding = CollatedBindingPairs(
        n_cands=n_pairs,
        unique_pairs=pairs_t,
        unique_mhc4d=(),
        unique_alleles=tuple(unique_alleles),
        cand_row_ids_list=(),
        cand_pair_ids_list=(),
        cand_mhc4d_ids_list=(),
        cand_row_t=None,
        cand_pair_t=None,
        cand_m4_t=None,
        cand_is_endog=None,
        row_cand_spans=(),
        has_multi_cand=False,
        pair_al_idx=pair_al_t,
        pair_pep_lens=pair_pep_lens_t,
        pair_pep_raw_ids=pair_pep_raw_t,
        pair_surf_aa_ids=pair_surf_aa_t,
        pair_surf_ins=pair_surf_ins_t,
        pair_surf_topo_ids=pair_surf_topo_t,
        mhc4d_surf_aa_ids=None,
        mhc4d_surf_ins=None,
    )
    return seq_buckets, binding


__all__ = [
    "CollatedAssayInputs",
    "CollatedBindingPairs",
    "CollatedBioContext",
    "CollatedEndpointGroups",
    "CollatedJunctions",
    "CollatedSeqBuckets",
    "CollatedV8Batch",
    "collate_binding_pairs_only",
    "collate_observations_to_v8_batch",
]
