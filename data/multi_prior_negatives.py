"""Multi-prior negative generation encoding distinct biological priors for Presto MS training.

Implements causally routed negative families (N1–N10):
  - N1 ``whole_protein_disjoint``: length-matched, same-protein, strictly disjoint from all
    occurrences of the positive (controls protein expression & subcellular localization).
  - N2 ``local_disjoint``: length-matched, same-protein, ``L <= |offset - start| <= 64``
    (controls local structural domain, disorder, & cleavage neighborhood).
  - N3 ``expr_matched_proteome``: length-matched window from a *different* protein in the same
    expression decile (controls cross-proteome cellular competition; also supplies exact
    masked-flank negatives for unmapped/spliced/neoantigen positives).
  - N4 ``cleavage_shift_decoy``: ``±1..3`` aa boundary-shifted same-protein windows intended
    strictly for affinity-matched detached ``PairPool`` (NEVER raw joint BCE).
  - N6 ``length_prior_decoy``: disjoint window drawn from a broad class length range
    (``7..20`` Class I, ``9..30`` Class II, ``L != len(pos)``) restoring true length priors.
  - N8 ``ms_detectable_non_eluted``: verified-flank LC-MS/MS-detected peptides from
    ``bulk_proteomics.parquet`` absent from MHC immunopeptidomics (controls MS flyability).
  - N9 ``composition_matched_decoy``: real-protein disjoint window minimizing L1 amino-acid
    composition distance to the positive (controls AA-composition / Cys-depletion shortcuts).
  - N10 ``allele_agnostic_processing_neg``: balanced ``N1 + N2 + N6 + N8`` controls routed to
    detached class-aware ``elution_processing_observation`` for truly allele-less MS rows.

Every generator enforces:
  1. Upfront exclusion of ``ProtectedIdentityIndex`` (all 15 validation panels + blind sealed
     TEST; ``test_accessed=False``) and all globally observed MS peptides.
  2. Strict non-overlap with every occurrence of the positive peptide in its source protein
     (except explicitly flagged ``N4`` cleavage-shift candidates).
  3. Exact flank / ``candidate_junctions`` knownness parity against the paired positive.
  4. Uniform negative count ``K`` across every subgroup entering unweighted BCE.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import random
from typing import Callable, Sequence

from .hitlist_binding_expansion import AA_SET
from .presentation import junction

CLASS_I_BROAD_LENGTHS: tuple[int, ...] = tuple(range(7, 26))
CLASS_II_BROAD_LENGTHS: tuple[int, ...] = tuple(range(9, 31))
CLASS_I_UNIFORM_LENGTHS: tuple[int, ...] = tuple(range(8, 16))
CLASS_I_LONG_LENGTHS: tuple[int, ...] = tuple(range(16, 26))
CLASS_II_UNIFORM_LENGTHS: tuple[int, ...] = tuple(range(11, 31))

DEFAULT_MAPPED_ELUTION_RECIPE: tuple[str, ...] = (
    "whole_protein_disjoint",
    "whole_protein_disjoint",
    "local_disjoint",
    "expr_matched_proteome",
    "length_prior_decoy",
    "ms_detectable_non_eluted",
)

V45_MAPPED_ELUTION_RECIPE: tuple[str, ...] = (
    "uniform_length_proteome",
    "uniform_length_proteome",
    "uniform_length_proteome",
    "whole_protein_disjoint",
    "local_disjoint",
    "ms_detectable_non_eluted",
)

V45_UNMAPPED_ELUTION_RECIPE: tuple[str, ...] = (
    "uniform_length_proteome",
    "uniform_length_proteome",
    "uniform_length_proteome",
    "uniform_length_proteome",
    "uniform_length_proteome",
    "expr_matched_proteome",
)

DEFAULT_UNMAPPED_ELUTION_RECIPE: tuple[str, ...] = (
    "expr_matched_proteome",
    "expr_matched_proteome",
    "expr_matched_proteome",
    "expr_matched_proteome",
    "expr_matched_proteome",
    "length_prior_decoy",
)

DEFAULT_ALLELE_LESS_MAPPED_RECIPE: tuple[str, ...] = (
    "whole_protein_disjoint",
    "local_disjoint",
    "length_prior_decoy",
    "ms_detectable_non_eluted",
)

DEFAULT_ALLELE_LESS_UNMAPPED_RECIPE: tuple[str, ...] = (
    "expr_matched_proteome",
    "expr_matched_proteome",
    "expr_matched_proteome",
    "length_prior_decoy",
)


@dataclass(frozen=True)
class SampledNegative:
    """One sampled control peptide with exact biological-prior provenance & flanks."""

    peptide: str
    method: str  # e.g. whole_protein_disjoint, local_disjoint, expr_matched_proteome, ...
    protein_id: str | None
    proteome_id: str
    offset: int | None
    source_n: str | None
    source_c: str | None
    n_terminus: bool | None
    c_terminus: bool | None
    causal_route: str = "joint_elution_bce"


@dataclass(frozen=True)
class BulkMSFlankedPeptide:
    """Verified-flank bulk proteomics peptide never observed in MHC elution."""

    peptide: str
    protein_id: str
    offset: int
    source_n: str
    source_c: str
    n_terminus: bool
    c_terminus: bool


def all_occurrences(sequence: str, peptide: str) -> list[int]:
    """Return every 0-based start offset of ``peptide`` in ``sequence``."""
    starts: list[int] = []
    if not sequence or not peptide:
        return starts
    idx = sequence.find(peptide)
    while idx >= 0:
        starts.append(idx)
        idx = sequence.find(peptide, idx + 1)
    return starts


def _aa_hist(peptide: str) -> Counter[str]:
    return Counter(peptide)


def _l1_comp_distance(h1: Counter[str], h2: Counter[str]) -> int:
    keys = set(h1) | set(h2)
    return sum(abs(h1[k] - h2[k]) for k in keys)


class ProteomeSamplingIndex:
    """Fast O(1) cross-protein & expression-decile sampler over one or more proteomes."""

    def __init__(
        self,
        proteomes: dict[str, dict[str, str]],
        *,
        protein_expression_rank: dict[str, int] | None = None,
        min_protein_length: int = 25,
    ) -> None:
        self.proteomes = proteomes
        self.protein_expression_rank = protein_expression_rank or {}
        self._all_by_proteome: dict[str, list[tuple[str, str]]] = {}
        self._deciles_by_proteome: dict[str, dict[int, list[tuple[str, str]]]] = {}

        for pname, seq_map in proteomes.items():
            seen_seqs: set[str] = set()
            entries: list[tuple[str, str]] = []
            deciles: dict[int, list[tuple[str, str]]] = defaultdict(list)
            for pid, seq in seq_map.items():
                if len(seq) < min_protein_length or seq in seen_seqs:
                    continue
                seen_seqs.add(seq)
                item = (pid, seq)
                entries.append(item)
                dec = self.protein_expression_rank.get(pid)
                if dec is not None:
                    deciles[dec].append(item)
            self._all_by_proteome[pname] = entries
            self._deciles_by_proteome[pname] = dict(deciles)

    def lookup_protein(self, proteome_id: str, protein_id: str) -> str:
        pseqs = self.proteomes.get(proteome_id) or {}
        seq = pseqs.get(protein_id, "")
        if not seq and "|" in protein_id:
            parts = protein_id.split("|")
            if len(parts) >= 2:
                seq = pseqs.get(parts[1], "")
        return seq

    def expression_decile(self, protein_id: str) -> int | None:
        if protein_id in self.protein_expression_rank:
            return self.protein_expression_rank[protein_id]
        if "|" in protein_id:
            parts = protein_id.split("|")
            if len(parts) >= 2:
                return self.protein_expression_rank.get(parts[1])
        return None

    def sample_cross_protein(
        self,
        *,
        proteome_id: str,
        exclude_protein_id: str | None,
        length: int,
        seen: set[str],
        observed: set[str],
        blocked: Callable[[str], bool],
        rng: random.Random,
        flank_len: int = 15,
        masked_flanks: bool = False,
        target_decile: int | None = None,
        max_probes: int = 48,
        method_name: str = "expr_matched_proteome",
        causal_route: str = "joint_elution_bce",
    ) -> SampledNegative | None:
        """Sample a peptide from a different protein (preferring matching expression decile)."""
        eff_proteome = (
            proteome_id
            if self._all_by_proteome.get(proteome_id)
            else ("Homo sapiens" if self._all_by_proteome.get("Homo sapiens") else "")
        )
        if not eff_proteome:
            return None
        pool = (
            self._deciles_by_proteome.get(eff_proteome, {}).get(target_decile)
            if target_decile is not None
            else None
        )
        if not pool or len(pool) < 2:
            pool = self._all_by_proteome.get(eff_proteome) or []
        if not pool:
            return None

        n_pool = len(pool)
        for _ in range(max_probes):
            pid, seq = pool[rng.randrange(n_pool)]
            if exclude_protein_id and pid == exclude_protein_id and n_pool > 1:
                continue
            if len(seq) < length:
                continue
            offset = rng.randrange(len(seq) - length + 1)
            cand = seq[offset : offset + length]
            if cand in seen or cand in observed or not AA_SET.issuperset(cand):
                continue
            if blocked(cand):
                continue
            if masked_flanks:
                seen.add(cand)
                return SampledNegative(
                    peptide=cand,
                    method=method_name,
                    protein_id=pid,
                    proteome_id=eff_proteome,
                    offset=offset,
                    source_n=None,
                    source_c=None,
                    n_terminus=None,
                    c_terminus=None,
                    causal_route=causal_route,
                )
            j = junction(seq, offset, length, flank_length=flank_len)
            if j["source_n"] is None or j["source_c"] is None:
                continue
            seen.add(cand)
            return SampledNegative(
                peptide=cand,
                method=method_name,
                protein_id=pid,
                proteome_id=eff_proteome,
                offset=offset,
                source_n=j["source_n"],
                source_c=j["source_c"],
                n_terminus=j["n_terminus"],
                c_terminus=j["c_terminus"],
                causal_route=causal_route,
            )
        return None


class BulkMSNegativeIndex:
    """Length-indexed pool of verified-flank LC-MS/MS-detected peptides absent from MHC elution."""

    def __init__(self, entries_by_length: dict[int, list[BulkMSFlankedPeptide]]) -> None:
        self.entries_by_length = entries_by_length
        self.total_entries = sum(len(v) for v in entries_by_length.values())

    @classmethod
    def from_bulk_peptides(
        cls,
        bulk_peptides: Sequence[tuple[str, str | None]],
        *,
        gene_to_proteins: dict[str, list[tuple[str, str]]],
        observed: set[str],
        blocked: Callable[[str], bool],
        flank_len: int = 15,
    ) -> BulkMSNegativeIndex:
        """Build verified-flank N8 pool from ``(peptide, gene_symbol)`` bulk MS records."""
        by_len: dict[int, list[BulkMSFlankedPeptide]] = defaultdict(list)
        seen_peps: set[str] = set()
        for raw_pep, gene in bulk_peptides:
            pep = str(raw_pep or "").strip().upper()
            if not pep or pep in seen_peps or pep in observed or not AA_SET.issuperset(pep):
                continue
            if not (7 <= len(pep) <= 40) or blocked(pep):
                continue
            if not gene:
                continue
            prot_hits = gene_to_proteins.get(str(gene).strip().upper())
            if not prot_hits:
                continue
            for pid, seq in prot_hits:
                off = seq.find(pep)
                if off >= 0:
                    j = junction(seq, off, len(pep), flank_length=flank_len)
                    if j["source_n"] is None or j["source_c"] is None:
                        continue
                    seen_peps.add(pep)
                    by_len[len(pep)].append(
                        BulkMSFlankedPeptide(
                            peptide=pep,
                            protein_id=pid,
                            offset=off,
                            source_n=j["source_n"],
                            source_c=j["source_c"],
                            n_terminus=j["n_terminus"],
                            c_terminus=j["c_terminus"],
                        )
                    )
                    break
        return cls(dict(by_len))

    def sample(
        self,
        *,
        length: int,
        seen: set[str],
        rng: random.Random,
        masked_flanks: bool = False,
        max_probes: int = 24,
        causal_route: str = "joint_elution_bce",
    ) -> SampledNegative | None:
        pool = self.entries_by_length.get(length)
        if not pool:
            return None
        n = len(pool)
        for _ in range(max_probes):
            item = pool[rng.randrange(n)]
            if item.peptide in seen:
                continue
            seen.add(item.peptide)
            return SampledNegative(
                peptide=item.peptide,
                method="ms_detectable_non_eluted",
                protein_id=item.protein_id,
                proteome_id="Homo sapiens",
                offset=item.offset,
                source_n=None if masked_flanks else item.source_n,
                source_c=None if masked_flanks else item.source_c,
                n_terminus=None if masked_flanks else item.n_terminus,
                c_terminus=None if masked_flanks else item.c_terminus,
                causal_route=causal_route,
            )
        return None


def sample_same_protein_disjoint(
    *,
    protein_seq: str,
    protein_id: str,
    proteome_id: str,
    pos_starts: Sequence[int],
    pos_length: int,
    target_length: int,
    seen: set[str],
    observed: set[str],
    blocked: Callable[[str], bool],
    rng: random.Random,
    local_radius: int | None = None,
    flank_len: int = 15,
    masked_flanks: bool = False,
    method_name: str = "whole_protein_disjoint",
    causal_route: str = "joint_elution_bce",
    max_probes: int = 48,
) -> SampledNegative | None:
    """Sample one same-protein window strictly disjoint from every occurrence of the positive."""
    last = len(protein_seq) - target_length
    if last < 0:
        return None
    if local_radius is not None:
        if len(pos_starts) != 1:
            return None
        anchor = pos_starts[0]
        lo = max(0, anchor - local_radius)
        hi = min(last, anchor + local_radius)
        if lo > hi:
            return None
        pool = range(lo, hi + 1)
    else:
        pool = range(last + 1)
    if not pool:
        return None

    # Disjoint condition between [offset, offset + target_length) and [p, p + pos_length):
    # offset + target_length <= p  OR  offset >= p + pos_length
    def _overlaps_any(offset: int) -> bool:
        end = offset + target_length
        return any(offset < p + pos_length and end > p for p in pos_starts)

    sample_n = min(len(pool), max_probes)
    for offset in rng.sample(pool, sample_n):
        if _overlaps_any(offset):
            continue
        cand = protein_seq[offset : offset + target_length]
        if cand in seen or cand in observed or not AA_SET.issuperset(cand):
            continue
        if blocked(cand):
            continue
        if masked_flanks:
            seen.add(cand)
            return SampledNegative(
                peptide=cand,
                method=method_name,
                protein_id=protein_id,
                proteome_id=proteome_id,
                offset=offset,
                source_n=None,
                source_c=None,
                n_terminus=None,
                c_terminus=None,
                causal_route=causal_route,
            )
        j = junction(protein_seq, offset, target_length, flank_length=flank_len)
        if j["source_n"] is None or j["source_c"] is None:
            continue
        seen.add(cand)
        return SampledNegative(
            peptide=cand,
            method=method_name,
            protein_id=protein_id,
            proteome_id=proteome_id,
            offset=offset,
            source_n=j["source_n"],
            source_c=j["source_c"],
            n_terminus=j["n_terminus"],
            c_terminus=j["c_terminus"],
            causal_route=causal_route,
        )
    return None


def sample_composition_matched_disjoint(
    *,
    protein_seq: str,
    protein_id: str,
    proteome_id: str,
    positive_peptide: str,
    pos_starts: Sequence[int],
    seen: set[str],
    observed: set[str],
    blocked: Callable[[str], bool],
    rng: random.Random,
    flank_len: int = 15,
    masked_flanks: bool = False,
    n_candidates: int = 48,
    causal_route: str = "joint_elution_bce",
) -> SampledNegative | None:
    """N9: pick the disjoint same-protein window closest in AA composition to the positive."""
    length = len(positive_peptide)
    last = len(protein_seq) - length
    if last < 0:
        return None
    pos_hist = _aa_hist(positive_peptide)
    best_dist = math.inf
    best: tuple[int, str] | None = None
    pool = range(last + 1)
    for offset in rng.sample(pool, min(len(pool), n_candidates)):
        if any(offset < p + length and offset + length > p for p in pos_starts):
            continue
        cand = protein_seq[offset : offset + length]
        if cand in seen or cand in observed or not AA_SET.issuperset(cand):
            continue
        if blocked(cand):
            continue
        if not masked_flanks:
            j_chk = junction(protein_seq, offset, length, flank_length=flank_len)
            if j_chk["source_n"] is None or j_chk["source_c"] is None:
                continue
        dist = _l1_comp_distance(pos_hist, _aa_hist(cand))
        if dist < best_dist:
            best_dist = dist
            best = (offset, cand)
            if dist == 0:
                break
    if best is None:
        return None
    offset, cand = best
    seen.add(cand)
    if masked_flanks:
        return SampledNegative(
            peptide=cand,
            method="composition_matched_decoy",
            protein_id=protein_id,
            proteome_id=proteome_id,
            offset=offset,
            source_n=None,
            source_c=None,
            n_terminus=None,
            c_terminus=None,
            causal_route=causal_route,
        )
    j = junction(protein_seq, offset, length, flank_length=flank_len)
    return SampledNegative(
        peptide=cand,
        method="composition_matched_decoy",
        protein_id=protein_id,
        proteome_id=proteome_id,
        offset=offset,
        source_n=j["source_n"],
        source_c=j["source_c"],
        n_terminus=j["n_terminus"],
        c_terminus=j["c_terminus"],
        causal_route=causal_route,
    )


def generate_cleavage_shift_candidates(
    *,
    protein_seq: str,
    protein_id: str,
    proteome_id: str,
    pos_start: int,
    length: int,
    observed: set[str],
    blocked: Callable[[str], bool],
    shifts: Sequence[int] = (-3, -2, -1, 1, 2, 3),
    flank_len: int = 15,
) -> list[SampledNegative]:
    """N4: generate ``±1..3`` aa boundary-shifted decoys strictly for detached PairPool.

    These decoys MUST be affinity-matched before entering detached ``PairPool`` and
    MUST NEVER enter raw joint ``elution_observation`` BCE.
    """
    out: list[SampledNegative] = []
    seen: set[str] = set()
    n = len(protein_seq)
    for delta in shifts:
        off = pos_start + delta
        if off < 0 or off + length > n:
            continue
        cand = protein_seq[off : off + length]
        if cand in seen or cand in observed or not AA_SET.issuperset(cand) or blocked(cand):
            continue
        seen.add(cand)
        j = junction(protein_seq, off, length, flank_length=flank_len)
        if j["source_n"] is None or j["source_c"] is None:
            continue
        out.append(
            SampledNegative(
                peptide=cand,
                method="cleavage_shift_decoy",
                protein_id=protein_id,
                proteome_id=proteome_id,
                offset=off,
                source_n=j["source_n"],
                source_c=j["source_c"],
                n_terminus=j["n_terminus"],
                c_terminus=j["c_terminus"],
                causal_route="detached_processing_pair",
            )
        )
    return out


def sample_multi_prior_group(
    *,
    positive_peptide: str,
    mhc_class: str,
    proteome_id: str,
    protein_id: str | None,
    protein_seq: str | None,
    pos_starts: Sequence[int],
    recipe: Sequence[str],
    proteome_index: ProteomeSamplingIndex,
    bulk_index: BulkMSNegativeIndex | None,
    observed: set[str],
    blocked: Callable[[str], bool],
    rng: random.Random,
    masked_flanks: bool = False,
    flank_len: int = 15,
    causal_route: str = "joint_elution_bce",
    require_exact_k: bool = True,
    class1_uniform_lengths: Sequence[int] | None = None,
    class2_uniform_lengths: Sequence[int] | None = None,
) -> list[SampledNegative]:
    """Sample a multi-prior negative group following ``recipe`` with deterministic fallbacks.

    When ``require_exact_k=True`` (default), returns ``[]`` if the full ``len(recipe)``
    distinct clean negatives cannot be assembled, guaranteeing uniform ``1:K`` prevalence
    across all subgroups in unweighted BCE.
    """
    pos_len = len(positive_peptide)
    seen: set[str] = {positive_peptide}
    chosen: list[SampledNegative] = []
    broad_lengths = [
        L
        for L in (CLASS_II_BROAD_LENGTHS if mhc_class == "II" else CLASS_I_BROAD_LENGTHS)
        if L != pos_len
    ]
    decile = proteome_index.expression_decile(protein_id) if protein_id else None
    has_prot = bool(protein_seq and protein_id and pos_starts)

    def _draw_one(spec: str) -> SampledNegative | None:
        if spec == "local_disjoint" and has_prot:
            hit = sample_same_protein_disjoint(
                protein_seq=protein_seq,  # type: ignore[arg-type]
                protein_id=protein_id,  # type: ignore[arg-type]
                proteome_id=proteome_id,
                pos_starts=pos_starts,
                pos_length=pos_len,
                target_length=pos_len,
                seen=seen,
                observed=observed,
                blocked=blocked,
                rng=rng,
                local_radius=64,
                flank_len=flank_len,
                masked_flanks=masked_flanks,
                method_name="local_disjoint",
                causal_route=causal_route,
            )
            if hit is not None:
                return hit
            spec = "whole_protein_disjoint"

        if spec == "whole_protein_disjoint" and has_prot:
            hit = sample_same_protein_disjoint(
                protein_seq=protein_seq,  # type: ignore[arg-type]
                protein_id=protein_id,  # type: ignore[arg-type]
                proteome_id=proteome_id,
                pos_starts=pos_starts,
                pos_length=pos_len,
                target_length=pos_len,
                seen=seen,
                observed=observed,
                blocked=blocked,
                rng=rng,
                local_radius=None,
                flank_len=flank_len,
                masked_flanks=masked_flanks,
                method_name="whole_protein_disjoint",
                causal_route=causal_route,
            )
            if hit is not None:
                return hit
            spec = "expr_matched_proteome"

        if spec == "composition_matched_decoy" and has_prot:
            hit = sample_composition_matched_disjoint(
                protein_seq=protein_seq,  # type: ignore[arg-type]
                protein_id=protein_id,  # type: ignore[arg-type]
                proteome_id=proteome_id,
                positive_peptide=positive_peptide,
                pos_starts=pos_starts,
                seen=seen,
                observed=observed,
                blocked=blocked,
                rng=rng,
                flank_len=flank_len,
                masked_flanks=masked_flanks,
                causal_route=causal_route,
            )
            if hit is not None:
                return hit
            spec = "expr_matched_proteome"

        if spec == "uniform_length_proteome":
            u_lengths = (
                tuple(class2_uniform_lengths)
                if (mhc_class == "II" and class2_uniform_lengths is not None)
                else tuple(class1_uniform_lengths)
                if (mhc_class != "II" and class1_uniform_lengths is not None)
                else (CLASS_II_UNIFORM_LENGTHS if mhc_class == "II" else CLASS_I_UNIFORM_LENGTHS)
            )
            for _ in range(4):
                u_len = u_lengths[rng.randrange(len(u_lengths))]
                hit = proteome_index.sample_cross_protein(
                    proteome_id=proteome_id,
                    exclude_protein_id=protein_id,
                    length=u_len,
                    seen=seen,
                    observed=observed,
                    blocked=blocked,
                    rng=rng,
                    flank_len=flank_len,
                    masked_flanks=masked_flanks,
                    target_decile=None,
                    method_name="uniform_length_proteome",
                    causal_route=causal_route,
                )
                if hit is not None:
                    return hit
            spec = "expr_matched_proteome"

        if spec == "length_prior_decoy" and broad_lengths:
            for _ in range(4):
                alt_len = broad_lengths[rng.randrange(len(broad_lengths))]
                if has_prot:
                    hit = sample_same_protein_disjoint(
                        protein_seq=protein_seq,  # type: ignore[arg-type]
                        protein_id=protein_id,  # type: ignore[arg-type]
                        proteome_id=proteome_id,
                        pos_starts=pos_starts,
                        pos_length=pos_len,
                        target_length=alt_len,
                        seen=seen,
                        observed=observed,
                        blocked=blocked,
                        rng=rng,
                        local_radius=None,
                        flank_len=flank_len,
                        masked_flanks=masked_flanks,
                        method_name="length_prior_decoy",
                        causal_route=causal_route,
                    )
                    if hit is not None:
                        return hit
                hit = proteome_index.sample_cross_protein(
                    proteome_id=proteome_id,
                    exclude_protein_id=protein_id,
                    length=alt_len,
                    seen=seen,
                    observed=observed,
                    blocked=blocked,
                    rng=rng,
                    flank_len=flank_len,
                    masked_flanks=masked_flanks,
                    target_decile=decile,
                    method_name="length_prior_decoy",
                    causal_route=causal_route,
                )
                if hit is not None:
                    return hit
            spec = "expr_matched_proteome"

        if spec == "ms_detectable_non_eluted" and bulk_index is not None:
            if proteome_id == "Homo sapiens":
                hit = bulk_index.sample(
                    length=pos_len,
                    seen=seen,
                    rng=rng,
                    masked_flanks=masked_flanks,
                    causal_route=causal_route,
                )
                if hit is not None:
                    return hit
            spec = "expr_matched_proteome"

        return proteome_index.sample_cross_protein(
            proteome_id=proteome_id,
            exclude_protein_id=protein_id,
            length=pos_len,
            seen=seen,
            observed=observed,
            blocked=blocked,
            rng=rng,
            flank_len=flank_len,
            masked_flanks=masked_flanks,
            target_decile=decile,
            method_name="expr_matched_proteome",
            causal_route=causal_route,
        )

    for slot in recipe:
        neg = _draw_one(slot)
        if neg is not None:
            chosen.append(neg)
    if require_exact_k and len(chosen) != len(recipe):
        return []
    return chosen
