"""Async Shared-Bank 50:1 Negative Engine & Zero-Extra-Forward-Pass Hard-Decoy Replay (#282).

Solves two bottlenecks simultaneously for immunopeptidomics MS elution training:

1. **Shared-Bank Deduplicated 50:1 (or 32:1–64:1) Negatives (100% async on CPU):**
   - Partitions the background proteome into ``N_sets`` (default ``500``) HLApollo-style
     disjoint rotating negative sets so consecutive steps/epochs sweep millions of unique
     proteome peptides without memorizing false negatives.
   - Inside ``StepPrefetcher`` on CPU, draws a rotating length-stratified bank per active
     ``(mhc_class, species)`` group plus per-allele replayed hard decoys, and pre-collates
     only the deduplicated unique bank peptides (``~200–400``), unique ``(decoy, allele)``
     binding pairs (``~4k–7k`` at ``bs=2048`` — smaller than ``10:1`` independent decoys!),
     unique ``(decoy, ctx)`` processing contexts, and unique ``(decoy, ms_assay)`` pairs into
     pinned ``CollatedSharedBankDecoys`` tensors.
   - On GPU, ``PrestoV8.forward_shared_bank_decoys`` computes exact ``logmeanexp`` polyallelic
     surface presentation + MS detection bias into a ``[N_pos, K_neg]`` tensor (exact ``<1e-5``
     parity with independent ``forward_batch``), feeding true ``(K_neg + 1)``-way in-bag
     InfoNCE/ListNet + Bayes-calibrated BCE with exact gradients and false-negative masking.

2. **Zero-Extra-Forward-Pass Hard-Decoy Replay (0 ms synchronous GPU mining):**
   - Eliminates synchronous GPU ``select_hard_decoys_shared_bank`` passes completely.
   - At the end of every step, takes detached presentation logits already computed on all bank
     ``(decoy, allele)`` pairs during the normal forward pass and pushes top-K false positives
     per unique allele into a thread-safe ``HardDecoyReplayCache`` (``<0.5 ms`` CPU transfer).
   - Subsequent steps asynchronously mix replayed hard decoys with fresh rotating proteome
     bank decoys (e.g., ``42`` fresh + ``8`` hard = ``50:1``) right inside ``StepPrefetcher``.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import random
import zlib
import threading
from typing import Any

import numpy as np
import torch

from ..data.modular import Context, Observation
from ..data.tensor_batch import (
    CollatedBindingPairs,
    CollatedJunctions,
    CollatedSeqBuckets,
    _pin,
    _tokenize_seq_buckets,
)
from ..models.ms_assay import canonicalize_ms_assay_context, infer_ms_acquisition_paradigm
from .on_the_fly_decoys import OnTheFlyElutionDecoySampler, _il_key

_MS_PARADIGM_TO_IDX: dict[str, int] = {"unknown": 0, "dda": 1, "dia": 2, "targeted": 3}


@dataclass(frozen=True, slots=True)
class BankDecoyEntry:
    """Compact CPU descriptor of a single proteome or replayed hard decoy peptide."""

    peptide: str
    il_key: str
    source_n: str
    source_c: str
    n_terminus: bool
    c_terminus: bool
    protein_id: str
    species: str = ""
    source_localization: str = ""


class HardDecoyReplayCache:
    """Thread-safe per-allele ring buffer fed by detached bank scores (0 ms extra GPU pass)."""

    def __init__(self, *, max_alleles: int = 4096, ring_size: int = 64) -> None:
        self.max_alleles = max(16, int(max_alleles))
        self.ring_size = max(4, int(ring_size))
        self._lock = threading.RLock()
        self._by_allele: OrderedDict[tuple[str, str, bool | None], deque[BankDecoyEntry]] = (
            OrderedDict()
        )
        self._total_pushes: int = 0

    def push_allele_hits(
        self,
        updates: Mapping[tuple[str, str, bool | None], Sequence[BankDecoyEntry]],
    ) -> int:
        """Insert newly scored high-logit false-positive decoys into each allele's ring buffer."""
        n_added = 0
        with self._lock:
            for akey, entries in updates.items():
                if not entries:
                    continue
                dq = self._by_allele.get(akey)
                if dq is None:
                    dq = deque(maxlen=self.ring_size)
                    self._by_allele[akey] = dq
                else:
                    self._by_allele.move_to_end(akey)
                existing = {e.il_key for e in dq}
                for entry in entries:
                    if entry.il_key in existing:
                        continue
                    if len(dq) == dq.maxlen and dq:
                        evicted = dq.popleft()
                        existing.discard(evicted.il_key)
                    dq.append(entry)
                    existing.add(entry.il_key)
                    n_added += 1
            while len(self._by_allele) > self.max_alleles:
                self._by_allele.popitem(last=False)
            self._total_pushes += n_added
        return n_added

    def sample_for_alleles(
        self,
        allele_keys: Sequence[tuple[str, str, bool | None]],
        rng: random.Random,
        *,
        k_hard: int,
        exclude_il_keys: frozenset[str] | set[str],
        allowed_lengths: frozenset[int] | None = None,
    ) -> list[BankDecoyEntry]:
        """Draw up to ``k_hard`` unique replayed hard decoys across a positive's MHC alleles."""
        if k_hard <= 0 or not allele_keys:
            return []
        candidates: list[BankDecoyEntry] = []
        with self._lock:
            for akey in allele_keys:
                dq = self._by_allele.get(akey)
                if dq:
                    candidates.extend(dq)
        if not candidates:
            return []
        rng.shuffle(candidates)
        out: list[BankDecoyEntry] = []
        seen: set[str] = set(exclude_il_keys)
        for entry in candidates:
            if len(out) >= k_hard:
                break
            if entry.il_key in seen:
                continue
            if allowed_lengths is not None and len(entry.peptide) not in allowed_lengths:
                continue
            seen.add(entry.il_key)
            out.append(entry)
        return out

    def stats(self) -> dict[str, int]:
        with self._lock:
            n_entries = sum(len(dq) for dq in self._by_allele.values())
            return {
                "cached_alleles": len(self._by_allele),
                "cached_entries": n_entries,
                "total_pushes": self._total_pushes,
            }


@dataclass(frozen=True)
class CollatedSharedBankDecoys:
    """Pinned tensor bundle for deduplicated ``K_neg:1`` shared-bank elution scoring."""

    pos_row_indices: torch.Tensor  # (N_pos,) int64 into main batch
    k_neg: int
    unique_decoys: tuple[BankDecoyEntry, ...]  # (U_d,)
    decoy_peptides: tuple[str, ...]  # (U_d,)
    seq_buckets: CollatedSeqBuckets
    junctions: CollatedJunctions
    decoy_loc_ids: torch.Tensor  # (U_d,) int64
    binding: CollatedBindingPairs  # unique (decoy, allele) pairs (U_pair,)
    pair_decoy_idx: torch.Tensor  # (U_pair,) int64 into U_d
    pair_allele_idx: torch.Tensor  # (U_pair,) int64 into U_a
    unique_allele_keys: tuple[tuple[str, str, bool | None], ...]  # (U_a,)
    unique_mhc4d_keys: tuple[tuple[str, str, str | None, str | None], ...]  # (U_m4,)
    dctx_decoy_idx: torch.Tensor  # (U_dctx,) int64 into U_d
    dctx_parent_row: torch.Tensor  # (U_dctx,) int64 into main batch
    dctx_pos_slot: torch.Tensor  # (U_dctx,) int64 into [0, N_pos)
    dctx_loc_ids: torch.Tensor  # (U_dctx,) int64 mirrored parent/decoy localization IDs
    dctx_expr_vals: torch.Tensor  # (U_dctx, 1) float32
    dctx_is_endog: torch.Tensor  # (U_dctx,) float32
    dctx_erap_obs: tuple[Observation, ...] | None  # legacy fallback when not pre-collated
    pres_pair_idx: torch.Tensor  # (U_pres,) int64 into U_pair
    pres_dctx_idx: torch.Tensor  # (U_pres,) int64 into U_dctx
    pres_mhc4d_idx: torch.Tensor  # (U_pres,) int64 into U_m4
    dms_decoy_idx: torch.Tensor  # (U_dms,) int64 into U_d
    dms_parent_row: torch.Tensor  # (U_dms,) int64 into main batch
    dms_pos_slot: torch.Tensor  # (U_dms,) int64 into [0, N_pos)
    cand_pos_slot: torch.Tensor  # (N_cand,) int64 in [0, N_pos)
    cand_neg_slot: torch.Tensor  # (N_cand,) int64 in [0, K_neg)
    cand_pres_idx: torch.Tensor  # (N_cand,) int64 in [0, U_pres)
    pos_neg_dms_idx: torch.Tensor  # (N_pos, K_neg) int64 in [0, U_dms)
    pos_neg_valid: torch.Tensor  # (N_pos, K_neg) bool
    pos_neg_weight: torch.Tensor  # (N_pos, K_neg) float32
    pos_neg_is_hard: torch.Tensor  # (N_pos, K_neg) bool
    set_idx: int
    n_hard_assigned: int
    n_fresh_assigned: int
    pos_collated: Any | None = None  # optional CollatedV8Batch for N_pos positive rows only
    dctx_erap_arrays: dict[str, torch.Tensor] | None = None  # pre-collated unique ERAP inputs
    dctx_erap_idx: torch.Tensor | None = None  # (U_dctx,) int64 into dctx_erap_arrays
    pair_is_fresh: torch.Tensor | None = None  # (U_pair,) bool True if seen as fresh bank decoy

    def to(
        self, device: torch.device | str, *, non_blocking: bool = False
    ) -> CollatedSharedBankDecoys:
        return CollatedSharedBankDecoys(
            pos_row_indices=self.pos_row_indices.to(device=device, non_blocking=non_blocking),
            k_neg=self.k_neg,
            unique_decoys=self.unique_decoys,
            decoy_peptides=self.decoy_peptides,
            seq_buckets=self.seq_buckets.to(device, non_blocking=non_blocking),
            junctions=self.junctions.to(device, non_blocking=non_blocking),
            decoy_loc_ids=self.decoy_loc_ids.to(device=device, non_blocking=non_blocking),
            binding=self.binding.to(device, non_blocking=non_blocking),
            pair_decoy_idx=self.pair_decoy_idx.to(device=device, non_blocking=non_blocking),
            pair_allele_idx=self.pair_allele_idx.to(device=device, non_blocking=non_blocking),
            unique_allele_keys=self.unique_allele_keys,
            unique_mhc4d_keys=self.unique_mhc4d_keys,
            dctx_decoy_idx=self.dctx_decoy_idx.to(device=device, non_blocking=non_blocking),
            dctx_parent_row=self.dctx_parent_row.to(device=device, non_blocking=non_blocking),
            dctx_pos_slot=self.dctx_pos_slot.to(device=device, non_blocking=non_blocking),
            dctx_loc_ids=self.dctx_loc_ids.to(device=device, non_blocking=non_blocking),
            dctx_expr_vals=self.dctx_expr_vals.to(device=device, non_blocking=non_blocking),
            dctx_is_endog=self.dctx_is_endog.to(device=device, non_blocking=non_blocking),
            dctx_erap_obs=self.dctx_erap_obs,
            pres_pair_idx=self.pres_pair_idx.to(device=device, non_blocking=non_blocking),
            pres_dctx_idx=self.pres_dctx_idx.to(device=device, non_blocking=non_blocking),
            pres_mhc4d_idx=self.pres_mhc4d_idx.to(device=device, non_blocking=non_blocking),
            dms_decoy_idx=self.dms_decoy_idx.to(device=device, non_blocking=non_blocking),
            dms_parent_row=self.dms_parent_row.to(device=device, non_blocking=non_blocking),
            dms_pos_slot=self.dms_pos_slot.to(device=device, non_blocking=non_blocking),
            cand_pos_slot=self.cand_pos_slot.to(device=device, non_blocking=non_blocking),
            cand_neg_slot=self.cand_neg_slot.to(device=device, non_blocking=non_blocking),
            cand_pres_idx=self.cand_pres_idx.to(device=device, non_blocking=non_blocking),
            pos_neg_dms_idx=self.pos_neg_dms_idx.to(device=device, non_blocking=non_blocking),
            pos_neg_valid=self.pos_neg_valid.to(device=device, non_blocking=non_blocking),
            pos_neg_weight=self.pos_neg_weight.to(device=device, non_blocking=non_blocking),
            pos_neg_is_hard=self.pos_neg_is_hard.to(device=device, non_blocking=non_blocking),
            set_idx=self.set_idx,
            n_hard_assigned=self.n_hard_assigned,
            n_fresh_assigned=self.n_fresh_assigned,
            pos_collated=(
                self.pos_collated.to(device, non_blocking=non_blocking)
                if self.pos_collated is not None
                else None
            ),
            dctx_erap_arrays=(
                {
                    k: v.to(device=device, non_blocking=non_blocking)
                    for k, v in self.dctx_erap_arrays.items()
                }
                if self.dctx_erap_arrays is not None
                else None
            ),
            dctx_erap_idx=(
                self.dctx_erap_idx.to(device=device, non_blocking=non_blocking)
                if self.dctx_erap_idx is not None
                else None
            ),
            pair_is_fresh=(
                self.pair_is_fresh.to(device=device, non_blocking=non_blocking)
                if self.pair_is_fresh is not None
                else None
            ),
        )


def _base_bio_ctx_signature(row: Observation) -> tuple[Any, ...]:
    """Hashable biological context key invariant to source_expression / source_localization."""
    ctx = row.context
    comps = tuple(
        sorted(
            (
                str(k),
                str(v.state),
                None if v.activity is None else round(float(v.activity), 5),
                str(v.unit or ""),
            )
            for k, v in (
                {**ctx.components, **ctx.component_overrides}
                if ctx.component_overrides
                else ctx.components
            ).items()
        )
    )
    cyts = tuple(
        sorted(
            (
                str(k),
                str(v.state),
                None if v.dose is None else round(float(v.dose), 5),
                None if v.duration_hours is None else round(float(v.duration_hours), 5),
            )
            for k, v in (
                {**ctx.cytokines, **ctx.cytokine_overrides}
                if ctx.cytokine_overrides
                else ctx.cytokines
            ).items()
        )
    )
    intvs = tuple(
        sorted(
            (str(k), str(v.state))
            for k, v in (
                {**ctx.interventions, **ctx.intervention_overrides}
                if ctx.intervention_overrides
                else ctx.interventions
            ).items()
        )
    )
    return (
        str(ctx.cell_type_override or ctx.cell_type or "").strip().lower(),
        str(ctx.delivery or ""),
        str(ctx.enzyme or ""),
        comps,
        cyts,
        intvs,
    )


def _ms_ctx_signature(row: Observation) -> tuple[Any, ...]:
    """Hashable MS detection context key matching ``PrestoV8.forward_batch``."""
    from ..models.presto import ContinuousAssayModulator

    ctx = row.context
    paradigm = infer_ms_acquisition_paradigm(row.endpoint, ctx.ms_assay)
    canon = tuple(sorted(canonicalize_ms_assay_context(ctx.ms_assay).items()))
    prov = row.provenance or {}
    chg_raw = prov.get("precursor_charge")
    chg = int(chg_raw) if isinstance(chg_raw, (int, float)) and chg_raw > 0 else None
    cont = tuple(
        round(float(v), 5) for v in ContinuousAssayModulator.extract_normalized_vector(ctx)
    )
    return (paradigm, canon, chg, cont)


def build_known_allele_positive_il_index(
    pools: Sequence[Any],
) -> dict[tuple[str, str, bool | None], frozenset[str]]:
    """Build per-allele I/L-collapsed known training positive sets for decoy exclusion.

    Uses Arrow columnar ``peptide`` + ``mhc_ids`` directly when available (~2s on 3.5M rows,
    zero Observation inflation), falling back to iterating ``Observation`` sequences.
    Explicit negative rows (``value == 0.0``) are never added as positives.
    """
    by_al: dict[tuple[str, str, bool | None], set[str]] = {}
    for pool in pools:
        if pool is None:
            continue
        row_store = getattr(pool, "_row_store", None)
        mhc_objs = getattr(pool, "_mhc_objs", None)
        indices = getattr(pool, "_indices", None)
        table = getattr(row_store, "_table", None) if row_store is not None else None
        if (
            row_store is not None
            and table is not None
            and mhc_objs is not None
            and indices is not None
            and getattr(row_store, "has_columnar_mhc_ids", False)
            and "peptide" in getattr(row_store, "_cols", ())
        ):
            slot_keys = tuple((m.groove1, m.groove2, m.grooves_on_same_chain) for m in mhc_objs)
            sub_idx = [int(x) for x in indices]
            peps_all = table["peptide"].to_pylist()
            mids_all = row_store.mhc_slot_ids_column()
            vals_all = table["value"].to_pylist() if "value" in row_store._cols else None
            n_slots = len(slot_keys)
            for idx_r in sub_idx:
                if vals_all is not None:
                    vr = vals_all[idx_r]
                    if vr is not None and float(vr) <= 0.0:
                        continue
                pep = peps_all[idx_r]
                if not pep:
                    continue
                ik = _il_key(str(pep))
                for sid in mids_all[idx_r]:
                    if 0 <= sid < n_slots:
                        ak = slot_keys[sid]
                        s_al = by_al.get(ak)
                        if s_al is None:
                            by_al[ak] = {ik}
                        else:
                            s_al.add(ik)
            continue

        for row in pool:
            if not getattr(row, "mhc", None) or not getattr(row, "peptide", None):
                continue
            val = getattr(row, "value", None)
            if val is not None and float(val) <= 0.0:
                continue
            ik = _il_key(str(row.peptide))
            for m in row.mhc:
                ak = (m.groove1, m.groove2, m.grooves_on_same_chain)
                s_al = by_al.get(ak)
                if s_al is None:
                    by_al[ak] = {ik}
                else:
                    s_al.add(ik)
    return {ak: frozenset(v) for ak, v in by_al.items()}


class SharedBankNegativeEngine:
    """Async CPU generator for HLApollo-style rotating 50:1 shared-bank negatives + hard replay."""

    def __init__(
        self,
        otf: OnTheFlyElutionDecoySampler,
        *,
        k_neg: int = 50,
        k_hard: int = 8,
        bank_size_per_class: int = 56,
        n_disjoint_sets: int = 500,
        n_sub_banks: int = 1,
        hard_cache_max_alleles: int = 4096,
        hard_cache_ring_size: int = 256,
        hard_push_topk_per_allele: int = 6,
        expr_quant_step: float = 0.25,
        known_allele_pos_il: Mapping[tuple[str, str, bool | None], frozenset[str]] | None = None,
        semi_hard_max_logit: float | None = 0.0,
    ) -> None:
        if k_neg <= 0:
            raise ValueError("k_neg must be > 0")
        if k_hard < 0 or k_hard > k_neg:
            raise ValueError("k_hard must be in [0, k_neg]")
        self.otf = otf
        self.k_neg = int(k_neg)
        self.k_hard = int(k_hard)
        self.bank_size_per_class = max(int(bank_size_per_class), int(k_neg))
        self.n_disjoint_sets = max(1, int(n_disjoint_sets))
        self.n_sub_banks = max(1, int(n_sub_banks))
        self.hard_push_topk_per_allele = max(1, int(hard_push_topk_per_allele))
        self.expr_quant_step = max(0.0, float(expr_quant_step))
        self.known_allele_pos_il: dict[tuple[str, str, bool | None], frozenset[str]] = (
            dict(known_allele_pos_il) if known_allele_pos_il is not None else {}
        )
        self.semi_hard_max_logit: float | None = (
            None if semi_hard_max_logit is None else float(semi_hard_max_logit)
        )
        self.hard_cache = HardDecoyReplayCache(
            max_alleles=hard_cache_max_alleles,
            ring_size=hard_cache_ring_size,
        )
        # Pre-partition each proteome into disjoint protein shards (O(1) sampling, zero rejection!)
        # For small proteomes (len < n_disjoint_sets), store all proteins and stride start offsets.
        self._protein_shards: dict[str, tuple[bool, list[list[tuple[str, str]]]]] = {}
        for prot_key, entries in self.otf.by_proteome.items():
            if len(entries) >= self.n_disjoint_sets:
                shards: list[list[tuple[str, str]]] = [[] for _ in range(self.n_disjoint_sets)]
                for idx, item in enumerate(entries):
                    shards[idx % self.n_disjoint_sets].append(item)
                self._protein_shards[prot_key] = (True, shards)
            else:
                self._protein_shards[prot_key] = (False, [list(entries)])

    def _sample_from_disjoint_set(
        self,
        prot_key: str,
        lengths: Sequence[int],
        rng: random.Random,
        *,
        set_idx: int,
        exclude_il: set[str],
    ) -> BankDecoyEntry | None:
        """Sample one valid proteome decoy strictly from disjoint set ``set_idx``."""
        use_protein_shards, shards = self._protein_shards.get(
            prot_key, self._protein_shards[self.otf.default_proteome]
        )
        pool = shards[set_idx % len(shards)] if use_protein_shards else shards[0]
        if not pool or not lengths:
            return None
        flank_len = self.otf.flank_len
        n_sets = self.n_disjoint_sets
        eff_set = set_idx % n_sets

        for _ in range(32):
            pid, seq = pool[rng.randrange(len(pool))]
            plen = int(lengths[rng.randrange(len(lengths))])
            max_start = len(seq) - plen
            if max_start < 0:
                continue
            if use_protein_shards:
                start = rng.randint(0, max_start)
            else:
                # Position-strided disjointness when proteome has < n_disjoint_sets proteins
                eff_mod = min(n_sets, max(1, max_start + 1))
                rem = eff_set % eff_mod
                n_pos = ((max_start - rem) // eff_mod) + 1
                if n_pos <= 0:
                    continue
                start = rem + rng.randrange(n_pos) * eff_mod
            pep = seq[start : start + plen]
            ik = _il_key(pep)
            if ik in exclude_il or self.otf._is_forbidden(pep):
                continue
            src_n = seq[max(0, start - flank_len) : start]
            src_c = seq[start + plen : min(len(seq), start + plen + flank_len)]
            return BankDecoyEntry(
                peptide=pep,
                il_key=ik,
                source_n=src_n,
                source_c=src_c,
                n_terminus=(start == 0),
                c_terminus=(start + plen == len(seq)),
                protein_id=pid,
                species=prot_key,
            )
        return None

    def _parent_length_fraction(self, mhc_class: str) -> float:
        """Mirror OTF parent-length-matched decoy fraction for exact length distribution parity."""
        if self.otf.unified_lengths is not None:
            if mhc_class == "II" and self.otf.class2_parent_length_fraction > 0.0:
                return float(self.otf.class2_parent_length_fraction)
            return float(self.otf.unified_parent_length_fraction)
        if mhc_class == "I":
            return float(self.otf.class1_parent_length_fraction)
        return float(self.otf.class2_parent_length_fraction)

    def _draw_rotating_bank(
        self,
        mhc_class: str,
        prot_key: str,
        rng: random.Random,
        *,
        set_idx: int,
        target_size: int,
        exclude_il: set[str],
        lengths_override: Sequence[int] | None = None,
    ) -> list[BankDecoyEntry]:
        """Draw a length-stratified rotating proteome bank for one ``(mhc_class, species)``."""
        if lengths_override is not None:
            lengths = lengths_override
        elif self.otf.unified_lengths is not None:
            lengths = self.otf.unified_lengths
        elif mhc_class == "I":
            lengths = self.otf.class1_lengths
        else:
            lengths = self.otf.class2_lengths
        bank: list[BankDecoyEntry] = []
        seen = set(exclude_il)
        # Shuffle length order before the stratified sweep AND shuffle the resulting bank so
        # taking the prefix bank[:k_broad] covers ALL lengths uniformly (including 30..40-mers!)
        # rather than truncating at the ascending-order prefix (5..26-mers) while still keeping
        # 100% identical prefix sharing across positives in the same sub-bank.
        len_order = list(lengths)
        rng.shuffle(len_order)
        n_l = max(1, len(len_order))
        for i in range(target_size * 3):
            if len(bank) >= target_size:
                break
            if i < target_size:
                len_pick: Sequence[int] = (len_order[i % n_l],)
            else:
                len_pick = len_order
            entry = self._sample_from_disjoint_set(
                prot_key, len_pick, rng, set_idx=set_idx, exclude_il=seen
            )
            if entry is None:
                continue
            seen.add(entry.il_key)
            bank.append(entry)
        rng.shuffle(bank)
        return bank

    @staticmethod
    def _length_bank_bucket(
        mhc_class: str,
        p_len: int,
        allowed_lengths: Sequence[int] | frozenset[int] | None = None,
    ) -> tuple[int, ...]:
        """Exact length for core binders (I: 8..12, II: 12..16), coarse buckets for long tails.

        Prevents drawing 24+ separate rotating length sub-banks for sparse 17..40-mer tails
        (which dominate sliding-window candidate FLOPs) while preserving exact parent-length
        competition across all canonical Class I and Class II core peptide lengths.
        """
        ln = int(p_len)
        if str(mhc_class).upper() == "I":
            if 8 <= ln <= 12:
                raw: tuple[int, ...] = (ln,)
            elif ln <= 7:
                raw = (5, 6, 7)
            elif ln <= 15:
                raw = (13, 14, 15)
            elif ln <= 20:
                raw = (16, 17, 18, 19, 20)
            else:
                raw = tuple(range(21, 41))
        else:
            if 12 <= ln <= 16:
                raw = (ln,)
            elif ln <= 9:
                raw = (5, 6, 7, 8, 9)
            elif ln <= 11:
                raw = (10, 11)
            elif ln <= 18:
                raw = (17, 18)
            elif ln <= 21:
                raw = (19, 20, 21)
            elif ln <= 25:
                raw = (22, 23, 24, 25)
            elif ln <= 30:
                raw = (26, 27, 28, 29, 30)
            else:
                raw = tuple(range(31, 41))
        if allowed_lengths is not None:
            allow_s = frozenset(int(x) for x in allowed_lengths)
            filt = tuple(x for x in raw if x in allow_s)
            if filt:
                return filt
            return (ln,)
        return raw

    def build_collated_bank(
        self,
        rows: Sequence[Observation],
        model: Any,
        rng: random.Random,
        *,
        step: int,
        total_steps: int | None = None,
        pin_memory: bool = False,
        training: bool = True,
    ) -> CollatedSharedBankDecoys | None:
        """Assemble and pre-collate ``K_neg:1`` rotating + hard-replayed negatives on CPU."""
        from ..models.presto import _AA_ASCII_LUT, _FLANK_AA_LUT, _LOC_TO_IDX

        pos_row_indices: list[int] = []
        for r_i, row in enumerate(rows):
            if (
                row.endpoint == "elution_observation"
                and row.mhc
                and self.otf._row_needs_decoys(row)
            ):
                pos_row_indices.append(r_i)
        if not pos_row_indices:
            return None

        set_idx = max(0, int(step) - 1) % self.n_disjoint_sets
        n_pos = len(pos_row_indices)
        k_neg = self.k_neg

        # Collect per-allele positive I/L keys + deterministic allele-sharded sub-bank IDs
        # so positives sharing an allele share the exact same bank (keeping U_pair compact)
        # while the batch as a whole sweeps n_sub_banks x bank_size unique decoy peptides
        # (~896/step for MS flyability & flank encoders instead of 112/step!).
        allele_pos_il: dict[tuple[str, str, bool | None], set[str]] = {}
        slot_sub_bank: list[int] = [0] * n_pos
        group_sub_keys: set[tuple[str, str, int]] = set()
        group_len_keys: set[tuple[str, str, int, tuple[int, ...]]] = set()
        n_sb = self.n_sub_banks
        for slot_i, r_i in enumerate(pos_row_indices):
            row = rows[r_i]
            ik = _il_key(row.peptide)
            mhc_class = self.otf._row_mhc_class(row)
            prot_key = self.otf._resolve_proteome_key(row)
            min_ak: tuple[str, str, bool | None] | None = None
            for m in row.mhc:
                ak = (m.groove1, m.groove2, m.grooves_on_same_chain)
                allele_pos_il.setdefault(ak, set()).add(ik)
                if min_ak is None or (ak[0], ak[1]) < (min_ak[0], min_ak[1]):
                    min_ak = ak
            sb_id = (
                int(zlib.crc32(f"{min_ak[0]}|{min_ak[1]}".encode()) % n_sb)
                if (min_ak is not None and n_sb > 1)
                else 0
            )
            slot_sub_bank[slot_i] = sb_id
            group_sub_keys.add((mhc_class, prot_key, sb_id))
            if self._parent_length_fraction(mhc_class) > 0.0 and len(row.peptide) > 0:
                allowed_cls = (
                    self.otf.unified_lengths
                    if self.otf.unified_lengths is not None
                    else (self.otf.class1_lengths if mhc_class == "I" else self.otf.class2_lengths)
                )
                l_bkt = self._length_bank_bucket(mhc_class, len(row.peptide), allowed_cls)
                group_len_keys.add((mhc_class, prot_key, sb_id, l_bkt))

        # Draw distinct rotating disjoint sub-banks per (mhc_class, prot_key, sub_bank_id)
        group_banks: dict[tuple[str, str, int], list[BankDecoyEntry]] = {}
        seen_by_cls_prot: dict[tuple[str, str], set[str]] = {}
        for mhc_class, prot_key, sb_id in sorted(group_sub_keys):
            used_set = seen_by_cls_prot.setdefault((mhc_class, prot_key), set())
            b_list = self._draw_rotating_bank(
                mhc_class,
                prot_key,
                rng,
                set_idx=set_idx,
                target_size=self.bank_size_per_class,
                exclude_il=used_set,
            )
            # Fall back cleanly without cross-sub-bank exclusion on tiny unit-test proteomes
            if len(b_list) < k_neg:
                b_list = self._draw_rotating_bank(
                    mhc_class,
                    prot_key,
                    rng,
                    set_idx=set_idx,
                    target_size=self.bank_size_per_class,
                    exclude_il=set(),
                )
            used_set.update(e.il_key for e in b_list)
            group_banks[(mhc_class, prot_key, sb_id)] = b_list

        # Draw compact length-bucketed rotating sub-banks (exact length for core Class I 8..12 &
        # Class II 12..16; coarse buckets for sparse long tails) so core positives compete against
        # deep same-length decoys while collapsing long-tail 17..40-mer bank explosions.
        len_banks: dict[tuple[str, str, int, tuple[int, ...]], list[BankDecoyEntry]] = {}
        for mhc_class, prot_key, sb_id, l_bkt in sorted(group_len_keys):
            plf = self._parent_length_fraction(mhc_class)
            target_len_n = min(k_neg, max(4, int(round(k_neg * plf)) + 6))
            used_set = seen_by_cls_prot.setdefault((mhc_class, prot_key), set())
            lb_list = self._draw_rotating_bank(
                mhc_class,
                prot_key,
                rng,
                set_idx=set_idx,
                target_size=target_len_n,
                exclude_il=used_set,
                lengths_override=l_bkt,
            )
            if len(lb_list) < max(1, target_len_n // 2):
                lb_list = self._draw_rotating_bank(
                    mhc_class,
                    prot_key,
                    rng,
                    set_idx=set_idx,
                    target_size=target_len_n,
                    exclude_il=set(),
                    lengths_override=l_bkt,
                )
            used_set.update(e.il_key for e in lb_list)
            len_banks[(mhc_class, prot_key, sb_id, l_bkt)] = lb_list

        # Resolve per-decoy weight schedule matching OTF sampler.
        # NOTE: otf.augment_batch ALREADY applied matched_flank_dropout_p (N/C independently) and
        # matched_expression_dropout_p to parent positives before build_collated_bank is called!
        # Mirror parent N/C flanks & expression presence verbatim with ZERO second dropout roll so
        # positives and decoys have exact 1:1 identical missingness (preventing flank shortcuts!).
        fresh_w = float(self.otf.effective_decoy_weight(step=step, total_steps=total_steps))
        # Decay hard_negative_weight in lockstep with fresh_w so late-stage cosine decay never
        # lets replayed hard false positives dominate >60% of diploid BCE weight (Wave G2).
        base_dec_w = max(1e-6, float(self.otf.decoy_loss_weight))
        hard_w = float(self.otf.hard_negative_weight) * (fresh_w / base_dec_w)
        eff_k_hard = min(self.k_hard, k_neg)
        expr_idx = self.otf.source_expression_index
        mirror_flank = bool(self.otf.mirror_parent_flank_missingness)

        # Unique lookup tables built in one linear pass
        decoy_to_idx: dict[tuple[str, str, str, bool, bool, str], int] = {}
        unique_decoys: list[BankDecoyEntry] = []

        def _intern_decoy(entry: BankDecoyEntry, *, mask_n: bool, mask_c: bool) -> int:
            if mask_n or mask_c:
                e = BankDecoyEntry(
                    peptide=entry.peptide,
                    il_key=entry.il_key,
                    source_n="" if mask_n else entry.source_n,
                    source_c="" if mask_c else entry.source_c,
                    n_terminus=False if mask_n else entry.n_terminus,
                    c_terminus=False if mask_c else entry.c_terminus,
                    protein_id=entry.protein_id,
                    species=entry.species,
                    source_localization=entry.source_localization,
                )
            else:
                e = entry
            dk = (
                e.peptide,
                e.source_n,
                e.source_c,
                e.n_terminus,
                e.c_terminus,
                e.source_localization,
            )
            di = decoy_to_idx.get(dk)
            if di is None:
                di = len(unique_decoys)
                decoy_to_idx[dk] = di
                unique_decoys.append(e)
            return di

        allele_to_idx: dict[tuple[str, str, bool | None], int] = {}
        unique_alleles: list[tuple[str, str, bool | None]] = []
        mhc4d_to_idx: dict[tuple[str, str, str | None, str | None], int] = {}
        unique_mhc4d: list[tuple[str, str, str | None, str | None]] = []

        # Key binding pairs strictly on (peptide, allele_idx) — NOT (di, allele_idx)!
        # Intrinsic binding ignores N/C flanks & localization, so deduplicating by peptide
        # eliminates 2x-4x redundant binding passes caused by parent flank dropout while
        # remaining 100% bit-identical to independent forward_batch!
        pair_to_idx: dict[tuple[str, int], int] = {}
        pair_decoy_ids: list[int] = []
        pair_decoy_flank_score: list[int] = []
        pair_allele_ids: list[int] = []
        pair_is_fresh_l: list[bool] = []
        unique_pairs_str: list[tuple[str, str, str, bool | None]] = []

        # Deduplicate parent biological contexts & MS contexts
        base_ctx_sig_to_rep: dict[tuple[Any, ...], int] = {}
        ms_ctx_sig_to_rep: dict[tuple[Any, ...], int] = {}
        row_base_ctx_rep: dict[int, int] = {}
        row_ms_ctx_rep: dict[int, int] = {}
        for r_i in pos_row_indices:
            row = rows[r_i]
            bsig = _base_bio_ctx_signature(row)
            rep_b = base_ctx_sig_to_rep.get(bsig)
            if rep_b is None:
                rep_b = r_i
                base_ctx_sig_to_rep[bsig] = rep_b
            row_base_ctx_rep[r_i] = rep_b

            msig = _ms_ctx_signature(row)
            rep_m = ms_ctx_sig_to_rep.get(msig)
            if rep_m is None:
                rep_m = r_i
                ms_ctx_sig_to_rep[msig] = rep_m
            row_ms_ctx_rep[r_i] = rep_m

        dctx_to_idx: dict[tuple[int, int, int, float, int], int] = {}
        dctx_decoy_ids: list[int] = []
        dctx_parent_rows: list[int] = []
        dctx_loc_ids_l: list[int] = []
        dctx_expr_vals_l: list[float] = []
        dctx_is_endog_l: list[float] = []

        pres_to_idx: dict[tuple[int, int, int], int] = {}
        pres_pair_ids: list[int] = []
        pres_dctx_ids: list[int] = []
        pres_mhc4d_ids: list[int] = []

        dms_to_idx: dict[tuple[str, int], int] = {}
        dms_decoy_ids: list[int] = []
        dms_parent_rows: list[int] = []

        cand_pos_slot_l: list[int] = []
        cand_neg_slot_l: list[int] = []
        cand_pres_idx_l: list[int] = []

        pos_neg_dms = np.zeros((n_pos, k_neg), dtype=np.int64)
        pos_neg_valid = np.zeros((n_pos, k_neg), dtype=np.bool_)
        pos_neg_weight = np.full((n_pos, k_neg), fresh_w, dtype=np.float32)
        pos_neg_is_hard = np.zeros((n_pos, k_neg), dtype=np.bool_)

        n_hard_assigned = 0
        n_fresh_assigned = 0

        # Pre-draw ONE step-shared rotating hard slice per unique allele from the 64-entry ring
        # buffer (broad enough to cover length buckets while keeping positives sharing an allele
        # + length bucket reusing the exact same K_hard binding pairs per step!).
        step_hard_by_allele: dict[tuple[str, str, bool | None], list[BankDecoyEntry]] = {}
        if eff_k_hard > 0:
            hard_pool_draw = min(64, max(eff_k_hard * 3, 24))
            for ak in allele_pos_il:
                known_ak = self.known_allele_pos_il.get(ak)
                excl_ak: frozenset[str] | set[str] = (
                    allele_pos_il.get(ak, set()) | known_ak
                    if known_ak
                    else allele_pos_il.get(ak, frozenset())
                )
                step_hard_by_allele[ak] = self.hard_cache.sample_for_alleles(
                    (ak,),
                    rng,
                    k_hard=hard_pool_draw,
                    exclude_il_keys=excl_ak,
                )

        for slot_i, r_i in enumerate(pos_row_indices):
            row = rows[r_i]
            mhc_class = self.otf._row_mhc_class(row)
            prot_key = self.otf._resolve_proteome_key(row)
            sb_id = slot_sub_bank[slot_i]
            bank = group_banks.get((mhc_class, prot_key, sb_id), ())
            p_len = len(row.peptide)
            plf = self._parent_length_fraction(mhc_class)
            allowed_cls = (
                self.otf.unified_lengths
                if self.otf.unified_lengths is not None
                else (self.otf.class1_lengths if mhc_class == "I" else self.otf.class2_lengths)
            )
            l_bkt = self._length_bank_bucket(mhc_class, p_len, allowed_cls)
            len_bank = len_banks.get((mhc_class, prot_key, sb_id, l_bkt), ()) if plf > 0.0 else ()

            # Alleles in this positive's bag + forbidden positive I/L keys
            bag_al_ids: list[int] = []
            bag_m4_ids: list[int] = []
            bag_al_keys: list[tuple[str, str, bool | None]] = []
            forbid_il: set[str] = {_il_key(row.peptide)}
            known_bag_sets: list[frozenset[str]] = []
            for m in row.mhc:
                ak = (m.groove1, m.groove2, m.grooves_on_same_chain)
                bag_al_keys.append(ak)
                forbid_il.update(allele_pos_il.get(ak, ()))
                known_ak = self.known_allele_pos_il.get(ak)
                if known_ak:
                    known_bag_sets.append(known_ak)
                ai = allele_to_idx.get(ak)
                if ai is None:
                    ai = len(unique_alleles)
                    allele_to_idx[ak] = ai
                    unique_alleles.append(ak)
                bag_al_ids.append(ai)
                mk = (m.groove1, m.groove2, m.stalk1, m.stalk2)
                mi = mhc4d_to_idx.get(mk)
                if mi is None:
                    mi = len(unique_mhc4d)
                    mhc4d_to_idx[mk] = mi
                    unique_mhc4d.append(mk)
                bag_m4_ids.append(mi)

            used_il = set(forbid_il)

            def _is_forbidden_for_bag(
                ik_v: str,
                _used: set[str] = used_il,
                _known_sets: list[frozenset[str]] = known_bag_sets,
            ) -> bool:
                if ik_v in _used:
                    return True
                for ks in _known_sets:
                    if ik_v in ks:
                        return True
                return False

            # 1. Draw step-shared replayed hard decoys (preferring same length bucket first!)
            allowed_lens = (
                frozenset(self.otf.unified_lengths)
                if self.otf.unified_lengths is not None
                else frozenset(
                    self.otf.class1_lengths if mhc_class == "I" else self.otf.class2_lengths
                )
            )
            len_lo, len_hi = OnTheFlyElutionDecoySampler._hnm_length_bucket(mhc_class, p_len)
            hard_entries: list[BankDecoyEntry] = []
            # Gentle diploid hard-decoy scaling (e.g. 8/50 mono -> 12/50 diploid = 24% cap)
            # keeps >=75% fresh calibration decoys and avoids multi-allele false-negative flooding.
            n_bag_al = len(bag_al_keys)
            if eff_k_hard > 0 and n_bag_al > 0:
                if n_bag_al == 1:
                    bag_k_hard = eff_k_hard
                else:
                    max_hard_cap = max(eff_k_hard, min(12, k_neg - max(4, (k_neg * 2) // 5)))
                    bag_k_hard = min(max_hard_cap, eff_k_hard + min(4, n_bag_al - 1))
            else:
                bag_k_hard = 0
            if bag_k_hard > 0 and bag_al_keys:
                # Balanced round-robin across ALL alleles in a multi-allele bag!
                rr_alleles = list(bag_al_keys)
                if len(rr_alleles) > 1:
                    rng.shuffle(rr_alleles)
                # Pass 1: tight length-bucket hard decoys (9-mer vs 9-mer, Class II 14-16 vs 14-16)
                rr_lists_p1 = [
                    [
                        e
                        for e in step_hard_by_allele.get(ak, ())
                        if (len_lo <= len(e.peptide) <= len_hi) and len(e.peptide) in allowed_lens
                    ]
                    for ak in rr_alleles
                ]
                rr_ptrs = [0] * len(rr_alleles)
                while len(hard_entries) < bag_k_hard:
                    progressed = False
                    for idx_a, cand_list in enumerate(rr_lists_p1):
                        if len(hard_entries) >= bag_k_hard:
                            break
                        ptr = rr_ptrs[idx_a]
                        while ptr < len(cand_list):
                            e = cand_list[ptr]
                            ptr += 1
                            if _is_forbidden_for_bag(e.il_key):
                                continue
                            used_il.add(e.il_key)
                            hard_entries.append(e)
                            progressed = True
                            break
                        rr_ptrs[idx_a] = ptr
                    if not progressed:
                        break
                # Pass 2: round-robin fallback across allowed_lens for any remaining hard slots
                if len(hard_entries) < bag_k_hard:
                    rr_lists_p2 = [
                        [
                            e
                            for e in step_hard_by_allele.get(ak, ())
                            if len(e.peptide) in allowed_lens
                        ]
                        for ak in rr_alleles
                    ]
                    rr_ptrs2 = [0] * len(rr_alleles)
                    while len(hard_entries) < bag_k_hard:
                        progressed = False
                        for idx_a, cand_list in enumerate(rr_lists_p2):
                            if len(hard_entries) >= bag_k_hard:
                                break
                            ptr = rr_ptrs2[idx_a]
                            while ptr < len(cand_list):
                                e = cand_list[ptr]
                                ptr += 1
                                if _is_forbidden_for_bag(e.il_key):
                                    continue
                                used_il.add(e.il_key)
                                hard_entries.append(e)
                                progressed = True
                                break
                            rr_ptrs2[idx_a] = ptr
                        if not progressed:
                            break
            chosen: list[tuple[BankDecoyEntry, bool]] = [(e, True) for e in hard_entries]

            # 2a. Fill parent-length-matched fraction from exact-length rotating sub-bank
            rem_fresh = max(0, k_neg - len(chosen))
            k_matched_slot = int(round(rem_fresh * plf)) if (plf > 0.0 and len_bank) else 0
            if k_matched_slot > 0:
                target_after_matched = min(k_neg, len(chosen) + k_matched_slot)
                for cand_e in len_bank:
                    if len(chosen) >= target_after_matched:
                        break
                    if _is_forbidden_for_bag(cand_e.il_key):
                        continue
                    used_il.add(cand_e.il_key)
                    chosen.append((cand_e, False))

            # 2b. Fill remaining slots from the broad uniform rotating bank (length-cliff prior!)
            if len(chosen) < k_neg and bank:
                for cand_e in bank:
                    if len(chosen) >= k_neg:
                        break
                    if _is_forbidden_for_bag(cand_e.il_key):
                        continue
                    used_il.add(cand_e.il_key)
                    chosen.append((cand_e, False))

            mask_n = (
                mirror_flank and not bool(row.context.source_n) and not bool(row.context.n_terminus)
            )
            mask_c = (
                mirror_flank and not bool(row.context.source_c) and not bool(row.context.c_terminus)
            )
            is_endog_f = 0.0 if row.context.delivery in ("peptide", "preformed_pmhc") else 1.0
            rep_b = row_base_ctx_rep[r_i]
            rep_m = row_ms_ctx_rep[r_i]
            parent_expr_key = (
                self.otf._extract_expression_profile_key(row.provenance)
                if expr_idx is not None
                else None
            )
            use_expr = (
                expr_idx is not None
                and parent_expr_key is not None
                and row.context.source_expression is not None
            )

            parent_loc_str = str(row.context.source_localization or "")
            parent_loc_id = (
                int(_LOC_TO_IDX[parent_loc_str]) + 1 if parent_loc_str in _LOC_TO_IDX else 0
            )
            for j, (entry, is_hard) in enumerate(chosen):
                di = _intern_decoy(entry, mask_n=mask_n, mask_c=mask_c)
                dec_e = unique_decoys[di]

                # Source expression value (exact match to OTF sampler, quantized to compact
                # log1p(TPM) bins when expr_quant_step > 0 so decoys deduplicate cleanly!)
                expr_val = 0.0
                if (
                    use_expr
                    and expr_idx is not None
                    and parent_expr_key is not None
                    and entry.protein_id
                ):
                    raw_tpm = expr_idx.lookup_decoy_tpm(
                        parent_expr_key, protein_id=entry.protein_id, rng=rng
                    )
                    if raw_tpm is not None and math.isfinite(float(raw_tpm)):
                        expr_val = math.log1p(max(0.0, float(raw_tpm)))
                        if expr_val > 0.0 and self.expr_quant_step > 0.0:
                            q_step = self.expr_quant_step
                            expr_val = max(q_step, round(expr_val / q_step) * q_step)
                expr_q = round(expr_val, 4)

                # Mirror parent source_localization when BankDecoyEntry has none (exact match to
                # OTF _make_decoy_obs copying p_ctx.source_localization — prevents loc==0 leak!)
                eff_loc_id = (
                    int(_LOC_TO_IDX[dec_e.source_localization]) + 1
                    if dec_e.source_localization in _LOC_TO_IDX
                    else parent_loc_id
                )

                # Intern (decoy, base_ctx, is_endog, expr, loc_id)
                dck = (di, rep_b, int(is_endog_f > 0.5), expr_q, eff_loc_id)
                dci = dctx_to_idx.get(dck)
                if dci is None:
                    dci = len(dctx_decoy_ids)
                    dctx_to_idx[dck] = dci
                    dctx_decoy_ids.append(di)
                    dctx_parent_rows.append(rep_b)
                    dctx_loc_ids_l.append(eff_loc_id)
                    dctx_expr_vals_l.append(expr_val)
                    dctx_is_endog_l.append(is_endog_f)

                # Intern (peptide, ms_ctx) — MS flyability ignores flanks & localization!
                dmk = (dec_e.peptide, rep_m)
                dmi = dms_to_idx.get(dmk)
                if dmi is None:
                    dmi = len(dms_decoy_ids)
                    dms_to_idx[dmk] = dmi
                    dms_decoy_ids.append(di)
                    dms_parent_rows.append(rep_m)

                pos_neg_dms[slot_i, j] = dmi
                pos_neg_valid[slot_i, j] = True
                pos_neg_weight[slot_i, j] = hard_w if is_hard else fresh_w
                pos_neg_is_hard[slot_i, j] = is_hard
                if is_hard:
                    n_hard_assigned += 1
                else:
                    n_fresh_assigned += 1

                # Intern unique (peptide, allele) binding pairs + (pair, dctx, mhc4d) pres triples.
                # Prefer the fullest-flank BankDecoyEntry as the replay representative for each pair
                # so hard-decoy replay retains genomic flanks even when a parent had flank dropout!
                flank_richness = (1 if dec_e.source_n or dec_e.n_terminus else 0) + (
                    1 if dec_e.source_c or dec_e.c_terminus else 0
                )
                for ai, mi in zip(bag_al_ids, bag_m4_ids, strict=True):
                    pk_i = (dec_e.peptide, ai)
                    pi = pair_to_idx.get(pk_i)
                    if pi is None:
                        pi = len(pair_decoy_ids)
                        pair_to_idx[pk_i] = pi
                        pair_decoy_ids.append(di)
                        pair_decoy_flank_score.append(flank_richness)
                        pair_allele_ids.append(ai)
                        pair_is_fresh_l.append(not is_hard)
                        g1, g2, sc = unique_alleles[ai]
                        unique_pairs_str.append((dec_e.peptide, g1, g2, sc))
                    else:
                        if not is_hard:
                            pair_is_fresh_l[pi] = True
                        if flank_richness > pair_decoy_flank_score[pi]:
                            pair_decoy_ids[pi] = di
                            pair_decoy_flank_score[pi] = flank_richness

                    prk = (pi, dci, mi)
                    pri = pres_to_idx.get(prk)
                    if pri is None:
                        pri = len(pres_pair_ids)
                        pres_to_idx[prk] = pri
                        pres_pair_ids.append(pi)
                        pres_dctx_ids.append(dci)
                        pres_mhc4d_ids.append(mi)

                    cand_pos_slot_l.append(slot_i)
                    cand_neg_slot_l.append(j)
                    cand_pres_idx_l.append(pri)

        if not unique_decoys or not cand_pres_idx_l:
            return None

        # Pre-tokenize unique bank decoy peptides into CollatedSeqBuckets + CollatedJunctions
        decoy_peps = tuple(e.peptide for e in unique_decoys)
        main_seqs_extra: list[str] = list(decoy_peps)
        for g1, g2, _sc in unique_alleles:
            main_seqs_extra.append(g1)
            main_seqs_extra.append(g2)
        main_buckets = _tokenize_seq_buckets(main_seqs_extra, _AA_ASCII_LUT, pin_memory=pin_memory)
        ded_ms = bool(getattr(model.config, "dedicated_ms_encoder", False))
        ms_buckets = (
            _tokenize_seq_buckets(decoy_peps, _AA_ASCII_LUT, pin_memory=pin_memory)
            if ded_ms
            else ()
        )
        ms_row_idx: torch.Tensor | None = None
        if ms_buckets:
            ms_seq_to_i: dict[str, int] = {}
            cur_m = 0
            for _w, _t, seqs in ms_buckets:
                for s in seqs:
                    ms_seq_to_i[s] = cur_m
                    cur_m += 1
            ms_row_idx = _pin(
                torch.tensor([ms_seq_to_i[p] for p in decoy_peps], dtype=torch.long),
                pin_memory,
            )
        seq_buckets = CollatedSeqBuckets(
            main_buckets=main_buckets,
            aux_buckets=(),
            ms_buckets=ms_buckets,
            ms_row_idx=ms_row_idx,
        )

        # Pre-tokenize N/C flank junctions for U_d unique decoys (exact match to tensor_batch!)
        w_f = int(getattr(model.config, "flank_window", 12))
        u_d = len(unique_decoys)
        j_pep_lens = [len(e.peptide) for e in unique_decoys]
        max_p = max(1, max(j_pep_lens))
        j_arr = np.full((u_d, 2 * w_f + max_p), 20, dtype=np.int64)
        c_pos_arr = np.zeros((u_d,), dtype=np.int64)
        nt_arr = np.zeros((u_d, 1), dtype=np.float32)
        ct_arr = np.zeros((u_d, 1), dtype=np.float32)
        loc_arr = np.zeros((u_d,), dtype=np.int64)
        for i, e in enumerate(unique_decoys):
            p_raw = np.frombuffer(e.peptide.encode("ascii"), dtype=np.uint8)
            lp = p_raw.size
            if e.source_n:
                sn = e.source_n[-w_f:]
                sn_raw = np.frombuffer(sn.encode("ascii"), dtype=np.uint8)
                j_arr[i, w_f - sn_raw.size : w_f] = _FLANK_AA_LUT[sn_raw]
            if lp > 0:
                j_arr[i, w_f : w_f + lp] = _FLANK_AA_LUT[p_raw]
            if e.source_c:
                sc = e.source_c[:w_f]
                sc_raw = np.frombuffer(sc.encode("ascii"), dtype=np.uint8)
                j_arr[i, w_f + lp : w_f + lp + sc_raw.size] = _FLANK_AA_LUT[sc_raw]
            c_pos_arr[i] = w_f + lp - 1
            if e.n_terminus:
                nt_arr[i, 0] = 1.0
            if e.c_terminus:
                ct_arr[i, 0] = 1.0
            if e.source_localization in _LOC_TO_IDX:
                loc_arr[i] = _LOC_TO_IDX[e.source_localization] + 1

        junctions = CollatedJunctions(
            tokens=_pin(torch.from_numpy(j_arr), pin_memory),
            pep_lens=_pin(torch.tensor(j_pep_lens, dtype=torch.long), pin_memory),
            c_pos=_pin(torch.from_numpy(c_pos_arr), pin_memory),
            nt_flags=_pin(torch.from_numpy(nt_arr), pin_memory),
            ct_flags=_pin(torch.from_numpy(ct_arr), pin_memory),
            junc_row_ids=_pin(torch.arange(u_d, dtype=torch.long), pin_memory),
            max_p=max_p,
            row_is_endo_proc=None,
            lab_digestion=None,
        )

        # Length-sort unique (decoy, allele) binding pairs so chunked sliding-window scoring
        # evaluates 8-11-mer chunks at max_p<=11 (1-3 windows) instead of padding every Class I
        # chunk out to max_p=40 (32 windows)! Exact zero-approximation permutation.
        if len(unique_pairs_str) > 1:
            pair_order = sorted(
                range(len(unique_pairs_str)), key=lambda idx: len(unique_pairs_str[idx][0])
            )
            old_to_new = [0] * len(pair_order)
            for new_i, old_i in enumerate(pair_order):
                old_to_new[old_i] = new_i
            unique_pairs_str = [unique_pairs_str[i] for i in pair_order]
            pair_decoy_ids = [pair_decoy_ids[i] for i in pair_order]
            pair_allele_ids = [pair_allele_ids[i] for i in pair_order]
            pres_pair_ids = [old_to_new[pi] for pi in pres_pair_ids]

        # Pre-align unique alleles & raw peptide tokens for CollatedBindingPairs (LRU-cached!)
        u_pair_lens = [len(p[0]) for p in unique_pairs_str]
        max_up = max(1, max(u_pair_lens))
        p_raw_arr = np.zeros((len(unique_pairs_str), max_up), dtype=np.int64)
        for p_i, pair in enumerate(unique_pairs_str):
            bp = np.frombuffer(pair[0].encode("ascii"), dtype=np.uint8)
            p_raw_arr[p_i, : bp.size] = _AA_ASCII_LUT[bp]

        binding = CollatedBindingPairs(
            n_cands=len(unique_pairs_str),
            unique_pairs=tuple(unique_pairs_str),
            unique_mhc4d=tuple(unique_mhc4d),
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
            pair_al_idx=_pin(torch.tensor(pair_allele_ids, dtype=torch.long), pin_memory),
            pair_pep_lens=_pin(torch.tensor(u_pair_lens, dtype=torch.long), pin_memory),
            pair_pep_raw_ids=_pin(torch.from_numpy(p_raw_arr), pin_memory),
        )

        # Deduplicated, pre-collated ERAP tensor bundle built on the CPU prefetch thread
        # (eliminates ~25k Python Observation loops on the GPU main thread -> -3.5 s/step!).
        dctx_erap_obs: tuple[Observation, ...] | None = None
        dctx_erap_arrays: dict[str, torch.Tensor] | None = None
        dctx_erap_idx: torch.Tensor | None = None
        erap_mod = getattr(model, "erap_kinetics", None)
        if erap_mod is not None:
            from ..models.erap_kinetics import resolve_erap_state

            # Pre-resolve ERAP state per unique representative parent row (<= ~60 unique rows!)
            rep_erap_cache: dict[int, tuple[int, int, int, float, bool, str]] = {}
            uniq_erap_to_i: dict[tuple[Any, ...], int] = {}
            uniq_erap_obs: list[Observation] = []
            dctx_to_erap: list[int] = []
            for di, rep_b, is_e_f in zip(
                dctx_decoy_ids, dctx_parent_rows, dctx_is_endog_l, strict=True
            ):
                st_key = rep_erap_cache.get(rep_b)
                if st_key is None:
                    st = resolve_erap_state(rows[rep_b])
                    st_key = (
                        st.erap1_mode,
                        st.erap2_mode,
                        st.irap_mode,
                        round(float(st.conc_scale), 4),
                        bool(st.is_cell_free_erap),
                        str(st.erap1_poly_residues),
                    )
                    rep_erap_cache[rep_b] = st_key
                dec_e = unique_decoys[di]
                # ERAP depends ONLY on (peptide, source_n, n_terminus, erap_state), NOT C-flank,
                # source_expression, or source_localization -> ~15x deduplication!
                ek = (dec_e.peptide, dec_e.source_n, dec_e.n_terminus, st_key)
                ei = uniq_erap_to_i.get(ek)
                if ei is None:
                    ei = len(uniq_erap_obs)
                    uniq_erap_to_i[ek] = ei
                    p_row = rows[rep_b]
                    p_ctx = p_row.context
                    uniq_erap_obs.append(
                        Observation(
                            observation_id=f"sb_erap:{ei}",
                            endpoint="elution_observation",
                            source="shared_bank_decoy",
                            peptide=dec_e.peptide,
                            mhc=(),
                            value=0.0,
                            unit="binary",
                            context=Context(
                                cell_type=p_ctx.cell_type,
                                cell_type_override=p_ctx.cell_type_override,
                                components=p_ctx.components,
                                component_overrides=p_ctx.component_overrides,
                                cytokines=p_ctx.cytokines,
                                cytokine_overrides=p_ctx.cytokine_overrides,
                                interventions=p_ctx.interventions,
                                intervention_overrides=p_ctx.intervention_overrides,
                                delivery=p_ctx.delivery if is_e_f < 0.5 else "endogenous",
                                source_n=dec_e.source_n,
                                source_c=dec_e.source_c,
                                n_terminus=dec_e.n_terminus,
                                c_terminus=dec_e.c_terminus,
                            ),
                            provenance=p_row.provenance,
                        )
                    )
                dctx_to_erap.append(ei)
            if uniq_erap_obs:
                dctx_erap_arrays = erap_mod.prepare_batch_arrays_cpu(
                    uniq_erap_obs, pin_memory=pin_memory
                )
                dctx_erap_idx = _pin(torch.tensor(dctx_to_erap, dtype=torch.long), pin_memory)

        from ..data.tensor_batch import collate_observations_to_v8_batch

        pos_row_to_slot = {r_i: s_i for s_i, r_i in enumerate(pos_row_indices)}
        dctx_pos_slots = [pos_row_to_slot[r_i] for r_i in dctx_parent_rows]
        dms_pos_slots = [pos_row_to_slot[r_i] for r_i in dms_parent_rows]
        pos_rows = [rows[r_i] for r_i in pos_row_indices]
        pos_collated = collate_observations_to_v8_batch(
            pos_rows,
            model,
            receptors=(),
            compute_receptors=False,
            training=training,
            pin_memory=pin_memory,
        )

        return CollatedSharedBankDecoys(
            pos_row_indices=_pin(torch.tensor(pos_row_indices, dtype=torch.long), pin_memory),
            k_neg=k_neg,
            unique_decoys=tuple(unique_decoys),
            decoy_peptides=decoy_peps,
            seq_buckets=seq_buckets,
            junctions=junctions,
            decoy_loc_ids=_pin(torch.from_numpy(loc_arr), pin_memory),
            binding=binding,
            pair_decoy_idx=_pin(torch.tensor(pair_decoy_ids, dtype=torch.long), pin_memory),
            pair_allele_idx=_pin(torch.tensor(pair_allele_ids, dtype=torch.long), pin_memory),
            unique_allele_keys=tuple(unique_alleles),
            unique_mhc4d_keys=tuple(unique_mhc4d),
            dctx_decoy_idx=_pin(torch.tensor(dctx_decoy_ids, dtype=torch.long), pin_memory),
            dctx_parent_row=_pin(torch.tensor(dctx_parent_rows, dtype=torch.long), pin_memory),
            dctx_pos_slot=_pin(torch.tensor(dctx_pos_slots, dtype=torch.long), pin_memory),
            dctx_loc_ids=_pin(torch.tensor(dctx_loc_ids_l, dtype=torch.long), pin_memory),
            dctx_expr_vals=_pin(
                torch.tensor(dctx_expr_vals_l, dtype=torch.float32).unsqueeze(-1),
                pin_memory,
            ),
            dctx_is_endog=_pin(torch.tensor(dctx_is_endog_l, dtype=torch.float32), pin_memory),
            dctx_erap_obs=dctx_erap_obs,
            pres_pair_idx=_pin(torch.tensor(pres_pair_ids, dtype=torch.long), pin_memory),
            pres_dctx_idx=_pin(torch.tensor(pres_dctx_ids, dtype=torch.long), pin_memory),
            pres_mhc4d_idx=_pin(torch.tensor(pres_mhc4d_ids, dtype=torch.long), pin_memory),
            dms_decoy_idx=_pin(torch.tensor(dms_decoy_ids, dtype=torch.long), pin_memory),
            dms_parent_row=_pin(torch.tensor(dms_parent_rows, dtype=torch.long), pin_memory),
            dms_pos_slot=_pin(torch.tensor(dms_pos_slots, dtype=torch.long), pin_memory),
            cand_pos_slot=_pin(torch.tensor(cand_pos_slot_l, dtype=torch.long), pin_memory),
            cand_neg_slot=_pin(torch.tensor(cand_neg_slot_l, dtype=torch.long), pin_memory),
            cand_pres_idx=_pin(torch.tensor(cand_pres_idx_l, dtype=torch.long), pin_memory),
            pos_neg_dms_idx=_pin(torch.from_numpy(pos_neg_dms), pin_memory),
            pos_neg_valid=_pin(torch.from_numpy(pos_neg_valid), pin_memory),
            pos_neg_weight=_pin(torch.from_numpy(pos_neg_weight), pin_memory),
            pos_neg_is_hard=_pin(torch.from_numpy(pos_neg_is_hard), pin_memory),
            set_idx=set_idx,
            n_hard_assigned=n_hard_assigned,
            n_fresh_assigned=n_fresh_assigned,
            pos_collated=pos_collated,
            dctx_erap_arrays=dctx_erap_arrays,
            dctx_erap_idx=dctx_erap_idx,
            pair_is_fresh=_pin(torch.tensor(pair_is_fresh_l, dtype=torch.bool), pin_memory),
        )

    def update_hard_cache_from_scores(
        self,
        sb: CollatedSharedBankDecoys,
        pair_max_pres_logit: torch.Tensor,
    ) -> int:
        """Zero-extra-pass semi-hard HNM update (<0.5 ms).

        Harvests fresh bank decoys per allele while:
          1. Skipping known training elution positives for that allele (``known_allele_pos_il``).
          2. Skipping already-replayed hard decoys (``pair_is_fresh == False``) to keep the ring
             buffer rotating with diverse proteome negatives.
          3. Applying an upper semi-hard logit cap (``semi_hard_max_logit``, default ``0.0`` ->
             ``p <= 0.5``) so unmeasured true proteome binders are not concentrated into permanent
             ``y = 0`` hard negatives (Wave G2 forensics).
        """
        n_pairs = int(pair_max_pres_logit.numel())
        if n_pairs <= 0:
            return 0
        scores_np = pair_max_pres_logit.detach().float().cpu().numpy()
        d_idx_np = sb.pair_decoy_idx.detach().cpu().numpy()
        a_idx_np = sb.pair_allele_idx.detach().cpu().numpy()
        fresh_np = (
            sb.pair_is_fresh.detach().cpu().numpy()
            if isinstance(sb.pair_is_fresh, torch.Tensor)
            else None
        )
        max_logit = self.semi_hard_max_logit

        by_al: dict[int, list[tuple[float, int]]] = {}
        for p_i in range(n_pairs):
            if fresh_np is not None and not bool(fresh_np[p_i]):
                continue
            sc = float(scores_np[p_i])
            if not math.isfinite(sc):
                continue
            if max_logit is not None and sc > max_logit:
                continue
            ai = int(a_idx_np[p_i])
            di = int(d_idx_np[p_i])
            known_ak = self.known_allele_pos_il.get(sb.unique_allele_keys[ai])
            if known_ak and sb.unique_decoys[di].il_key in known_ak:
                continue
            by_al.setdefault(ai, []).append((sc, di))

        k_push = self.hard_push_topk_per_allele
        updates: dict[tuple[str, str, bool | None], list[BankDecoyEntry]] = {}
        for ai, scored in by_al.items():
            scored.sort(key=lambda x: x[0], reverse=True)
            akey = sb.unique_allele_keys[ai]
            updates[akey] = [sb.unique_decoys[di] for _, di in scored[:k_push]]
        return self.hard_cache.push_allele_hits(updates)
