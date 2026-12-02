"""Hitlist-aligned MS peptide equivalence sets, PTM dispositions, and decoy exclusion (#181).

Synced with ``pirl-unc/hitlist`` #1037 (v2.59.0 acquisition/prep/search metadata)
and #1038 (v2.60.0 ``hitlist.ms_equivalence`` and ``hitlist.peptide_modifications``):

- Preserves exact ``I`` and ``L`` amino-acid tokens in sequence inputs (anchored
  by synthetic binding/stability/T-cell assays and ``|P_IL| = 1`` MS hits).
- Represents host-proteome-filtered candidate peptide sets
  ``[(peptide, flank_n, flank_c, match_kind, ...)]`` for joint
  ``(candidate peptide x candidate allele)`` MIL supervision.
- Applies PTM and MS1-resolution training policies: retains
  ``ngly1_high_confidence`` MHC-I ``D``-sequences as real presented ligands,
  filters/downweights ``low_res`` MS1 studies rather than expanding ~33-36 mDa
  near-isobaric shifts into MIL bags, and never expands P1-P2 inversions on
  standard database-searched MS data.
- Excludes full ``il_key`` equivalence classes, ``met_ox_bare`` /
  ``prep_artifact_likely`` bare sequences, and ``deamidation_wt_candidate``
  precursors from **MS negative decoy sampling only**, leaving measured
  synthetic ``I`` vs. ``L`` negatives untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple

#: Canonical Hitlist #1038 candidate-set match kinds.
MATCH_KIND_VALUES: Tuple[str, ...] = (
    "exact",
    "isobaric_il",
    "isobaric_il_reference_match",
    "observed_unmapped",
    "ngly1_deamidated",
    "deamidation_wt_candidate",
    "met_ox_bare",
    "low_res_kq",
    "low_res_mox_f",
    "low_res_hyp_il",
    "p1_p2_inversion",
)

#: Host-proteome-mapped match kinds eligible for joint (peptide x allele) MIL bags.
DEFAULT_MIL_MATCH_KINDS: frozenset[str] = frozenset(
    {
        "exact",
        "isobaric_il",
        "isobaric_il_reference_match",
        "ngly1_deamidated",
    }
)

#: Match kinds representing biologically/chemically linked sequences that must
#: be excluded from MS negative decoy sampling whenever the parent row is MS+.
DECOY_EXCLUSION_MATCH_KINDS: frozenset[str] = frozenset(
    {
        "exact",
        "isobaric_il",
        "isobaric_il_reference_match",
        "observed_unmapped",
        "ngly1_deamidated",
        "deamidation_wt_candidate",
        "met_ox_bare",
    }
)

#: Canonical Hitlist #1038 orthogonal PTM biological-vs-artifact dispositions.
PTM_DISPOSITION_VALUES: Tuple[str, ...] = (
    "unmodified",
    "prep_artifact_likely",
    "biological_enzymatic",
    "ambiguous_deamidation",
    "other",
    "unknown",
)

#: Canonical Hitlist #1038 NGLY1 vs. chemical deamidation dispositions.
DEAMIDATION_DISPOSITION_VALUES: Tuple[str, ...] = (
    "not_applicable",
    "ngly1_high_confidence",
    "ngly1_motif_only",
    "chemical_deamidation_hotspot",
    "glutamine_deamidation_ambiguous",
    "deamidation_ambiguous",
)

#: Canonical Hitlist #1037 acquisition/prep/search vocabularies.
MS1_RESOLUTION_TIER_VALUES: Tuple[str, ...] = (
    "high_res",
    "medium_res",
    "low_res",
    "unknown",
)
PREP_PROTOCOL_VALUES: Tuple[str, ...] = (
    "acid_elution_ip",
    "mild_acid_surface",
    "enzymatic_digest",
    "synthetic_assay",
    "unknown",
)
SEARCH_MODE_VALUES: Tuple[str, ...] = (
    "database_search",
    "de_novo",
    "hybrid",
    "unknown",
)

#: Synthetic non-MS assay modalities that carry zero MS sequence ambiguity.
SYNTHETIC_ASSAY_MODALITIES: frozenset[str] = frozenset(
    {
        "binding",
        "mhc_binding",
        "mhc_stability",
        "stability",
        "kinetics",
        "tcell",
        "t_cell",
        "synthetic_assay",
    }
)

HITLIST_DEFAULT_FLANK_WIDTH = 15


def il_key(peptide: str) -> str:
    """Canonical MS-isobaric I/L equivalence key (replaces ``I`` with ``L``).

    Matches ``hitlist.ms_equivalence.il_key`` identically.
    """
    return str(peptide or "").strip().upper().replace("I", "L")


@dataclass(frozen=True)
class PeptideCandidate:
    """One host-proteome-resolved candidate peptide in an MS equivalence bag."""

    peptide: str
    flank_n: str = ""
    flank_c: str = ""
    flank_n_is_terminus: bool = False
    flank_c_is_terminus: bool = False
    match_kind: str = "exact"
    gene_id: str = ""
    gene_name: str = ""
    protein_id: str = ""
    position: int = -1

    def __post_init__(self) -> None:
        pep = str(self.peptide or "").strip().upper()
        if not pep:
            raise ValueError("PeptideCandidate.peptide must be non-empty")
        kind = str(self.match_kind or "exact").strip()
        if kind not in MATCH_KIND_VALUES:
            raise ValueError(f"Invalid match_kind {kind!r}; expected one of {MATCH_KIND_VALUES}")
        object.__setattr__(self, "peptide", pep)
        object.__setattr__(self, "flank_n", str(self.flank_n or "").strip().upper())
        object.__setattr__(self, "flank_c", str(self.flank_c or "").strip().upper())
        object.__setattr__(self, "flank_n_is_terminus", bool(self.flank_n_is_terminus))
        object.__setattr__(self, "flank_c_is_terminus", bool(self.flank_c_is_terminus))
        object.__setattr__(self, "match_kind", kind)
        object.__setattr__(self, "gene_id", str(self.gene_id or "").strip())
        object.__setattr__(self, "gene_name", str(self.gene_name or "").strip())
        object.__setattr__(self, "protein_id", str(self.protein_id or "").strip())
        object.__setattr__(self, "position", int(self.position))

    @classmethod
    def from_hitlist_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        flank_width: int = HITLIST_DEFAULT_FLANK_WIDTH,
    ) -> "PeptideCandidate":
        """Construct from a ``hitlist.ms_equivalence.resolve_ms_peptide_candidates`` dict."""
        if isinstance(raw, cls):
            return raw

        def _text(value: Any, default: str = "") -> str:
            if value is None:
                return default
            if isinstance(value, float) and math.isnan(value):
                return default
            try:
                if value != value:
                    return default
            except (TypeError, ValueError):
                pass
            text = str(value).strip()
            return text if text else default

        raw_flank_n = raw.get("flank_n")
        if raw_flank_n is None or raw_flank_n != raw_flank_n:
            raw_flank_n = raw.get("n_flank")
        raw_flank_c = raw.get("flank_c")
        if raw_flank_c is None or raw_flank_c != raw_flank_c:
            raw_flank_c = raw.get("c_flank")
        flank_n = _text(raw_flank_n).upper()
        flank_c = _text(raw_flank_c).upper()
        pos_raw = raw.get("position", -1)
        try:
            position = -1 if pos_raw is None or pos_raw != pos_raw else int(pos_raw)
        except (TypeError, ValueError):
            position = -1
        mapped = position >= 0
        n_term = raw.get("flank_n_is_terminus")
        if n_term is None or (isinstance(n_term, float) and math.isnan(n_term)):
            n_term = bool(mapped and len(flank_n) < int(flank_width))
        c_term = raw.get("flank_c_is_terminus")
        if c_term is None or (isinstance(c_term, float) and math.isnan(c_term)):
            c_term = bool(mapped and len(flank_c) < int(flank_width))
        return cls(
            peptide=_text(raw.get("peptide")),
            flank_n=flank_n,
            flank_c=flank_c,
            flank_n_is_terminus=bool(n_term),
            flank_c_is_terminus=bool(c_term),
            match_kind=_text(raw.get("match_kind"), "exact"),
            gene_id=_text(raw.get("gene_id")),
            gene_name=_text(raw.get("gene_name")),
            protein_id=_text(raw.get("protein_id")),
            position=position,
        )


def _coerce_candidate_sequence(raw_candidates: Any) -> Optional[list[Any]]:
    """Coerce list / tuple / Arrow / numpy / JSON candidate payloads without array truthiness."""
    if raw_candidates is None:
        return None
    if isinstance(raw_candidates, float):
        if math.isnan(raw_candidates):
            return None
        raise TypeError(f"Expected candidate sequence, got float ({raw_candidates!r})")
    if isinstance(raw_candidates, (bytes, bytearray)):
        raw_candidates = raw_candidates.decode("utf-8")
    if isinstance(raw_candidates, str):
        text = raw_candidates.strip()
        if not text:
            return []
        import json

        parsed = json.loads(text)
        if parsed is None:
            return []
        if not isinstance(parsed, list):
            raise TypeError(f"Expected JSON list of candidates, got {type(parsed).__name__}")
        return parsed
    # PyArrow scalars / arrays expose as_py() / to_pylist(); numpy arrays expose tolist().
    if hasattr(raw_candidates, "as_py"):
        raw_candidates = raw_candidates.as_py()
        if raw_candidates is None:
            return None
    elif hasattr(raw_candidates, "to_pylist"):
        raw_candidates = raw_candidates.to_pylist()
    elif hasattr(raw_candidates, "tolist") and not isinstance(raw_candidates, (list, tuple)):
        raw_candidates = raw_candidates.tolist()
        if raw_candidates is None:
            return None
    # Handle pandas.NA or scalar NaN safely without triggering array __bool__.
    if isinstance(raw_candidates, (list, tuple)):
        return list(raw_candidates)
    if isinstance(raw_candidates, Mapping):
        raise TypeError("Expected sequence of candidates, got mapping")
    try:
        if raw_candidates != raw_candidates:
            return None
    except (TypeError, ValueError):
        pass
    # pandas.NA is a singleton whose bool() raises TypeError.
    if type(raw_candidates).__name__ == "NAType":
        return None
    return list(raw_candidates)


def normalize_peptide_candidates(
    raw_candidates: Optional[Sequence[Any]],
    *,
    flank_width: int = HITLIST_DEFAULT_FLANK_WIDTH,
) -> Tuple[PeptideCandidate, ...]:
    """Coerce a sequence, Arrow/numpy list, or JSON string of candidates to a tuple."""
    items = _coerce_candidate_sequence(raw_candidates)
    if items is None or len(items) == 0:
        return ()
    out: list[PeptideCandidate] = []
    for item in items:
        if item is None:
            continue
        if hasattr(item, "as_py"):
            item = item.as_py()
            if item is None:
                continue
        if isinstance(item, PeptideCandidate):
            out.append(item)
        elif isinstance(item, Mapping):
            pep = item.get("peptide")
            pep_str = "" if pep is None or pep != pep else str(pep).strip()
            if pep_str:
                out.append(PeptideCandidate.from_hitlist_dict(item, flank_width=flank_width))
        else:
            raise TypeError(f"Expected PeptideCandidate or mapping, got {type(item).__name__}")
    return tuple(out)


def select_mil_peptide_candidates(
    candidates: Optional[Sequence[Any]],
    *,
    include_deamidation_wt: bool = False,
    flank_width: int = HITLIST_DEFAULT_FLANK_WIDTH,
) -> Tuple[PeptideCandidate, ...]:
    """Filter candidate peptides to host-mapped MIL bag members.

    Never expands ``observed_unmapped``, ``low_res_*``, or ``p1_p2_inversion``
    candidates into MIL bags. Deduplicates deterministically by
    ``(peptide, flank_n, flank_c, flank_n_is_terminus, flank_c_is_terminus)``.
    """
    normalized = normalize_peptide_candidates(candidates, flank_width=flank_width)
    if not normalized:
        return ()
    allowed = set(DEFAULT_MIL_MATCH_KINDS)
    if include_deamidation_wt:
        allowed.add("deamidation_wt_candidate")
    selected: list[PeptideCandidate] = []
    seen: set[tuple[str, str, str, bool, bool]] = set()
    for cand in normalized:
        if cand.match_kind not in allowed:
            continue
        key = (
            cand.peptide,
            cand.flank_n,
            cand.flank_c,
            cand.flank_n_is_terminus,
            cand.flank_c_is_terminus,
        )
        if key not in seen:
            seen.add(key)
            selected.append(cand)
    return tuple(selected)


@dataclass(frozen=True)
class MSObservationPolicyDecision:
    """Resolved Presto training policy for one MS elution observation."""

    include: bool
    weight: float
    presented_peptide: str
    reason: str
    mil_candidates: Tuple[PeptideCandidate, ...] = ()


def ms_observation_training_policy(
    *,
    peptide: str,
    candidates: Optional[Sequence[Any]] = None,
    ptm_disposition: str = "unknown",
    deamidation_disposition: str = "not_applicable",
    ms1_resolution_tier: str = "unknown",
    low_res_weight: float = 0.0,
    include_deamidation_wt_in_bag: bool = False,
    drop_ambiguous_deamidation: bool = True,
    drop_biological_non_ngly1_ptm: bool = True,
    retain_prep_artifact_bare: bool = True,
    flank_width: int = HITLIST_DEFAULT_FLANK_WIDTH,
) -> MSObservationPolicyDecision:
    """Resolve inclusion, weight, presented sequence, and MIL candidates for an MS row.

    Implements the policy specified in ``pirl-unc/presto#181`` aligned with
    Hitlist ``#1037`` / ``#1038`` vocabularies:

    - ``ms1_resolution_tier == "low_res"``: excluded when ``low_res_weight <= 0``,
      otherwise downweighted to ``low_res_weight`` without expanding ~33-36 mDa
      near-isobaric shifts into MIL bags.
    - ``deamidation_disposition == "ngly1_high_confidence"``: retained as a real
      biologically presented ``D``-sequence (``match_kind="ngly1_deamidated"``).
    - ``ptm_disposition == "biological_enzymatic"`` (non-NGLY1 PTMs such as
      ``PHOS``, ``CITR``, ``GLYC``): excluded from unmodified MS elution when
      ``drop_biological_non_ngly1_ptm=True``.
    - ``ptm_disposition == "ambiguous_deamidation"``: excluded when
      ``drop_ambiguous_deamidation=True``.
    - ``ptm_disposition == "prep_artifact_likely"`` (``OX:M``, ``SCM``, ``PYRE``,
      chemical deamidation hotspots): retains the unmodified/WT sequence when
      ``retain_prep_artifact_bare=True``.
    """
    pep = str(peptide or "").strip().upper()
    ptm_norm = str(ptm_disposition or "unknown").strip().lower()
    deam_norm = str(deamidation_disposition or "not_applicable").strip().lower()
    tier_norm = str(ms1_resolution_tier or "unknown").strip().lower()
    all_cands = normalize_peptide_candidates(candidates, flank_width=flank_width)

    if tier_norm == "low_res" and float(low_res_weight) <= 0.0:
        return MSObservationPolicyDecision(
            include=False,
            weight=0.0,
            presented_peptide=pep,
            reason="low_res_ms1_filtered",
            mil_candidates=(),
        )
    weight = float(low_res_weight) if tier_norm == "low_res" else 1.0
    tier_suffix = "_low_res_downweighted" if tier_norm == "low_res" else ""

    if deam_norm == "ngly1_high_confidence":
        ngly1_cands = tuple(c for c in all_cands if c.match_kind == "ngly1_deamidated")
        presented = ngly1_cands[0].peptide if ngly1_cands else pep
        mil_cands = ngly1_cands if ngly1_cands else select_mil_peptide_candidates(all_cands)
        return MSObservationPolicyDecision(
            include=True,
            weight=weight,
            presented_peptide=presented,
            reason=f"ngly1_high_confidence{tier_suffix}",
            mil_candidates=mil_cands,
        )

    if ptm_norm == "biological_enzymatic" and drop_biological_non_ngly1_ptm:
        return MSObservationPolicyDecision(
            include=False,
            weight=0.0,
            presented_peptide=pep,
            reason="biological_ptm_deferred",
            mil_candidates=(),
        )

    if ptm_norm == "ambiguous_deamidation" and drop_ambiguous_deamidation:
        return MSObservationPolicyDecision(
            include=False,
            weight=0.0,
            presented_peptide=pep,
            reason="ambiguous_deamidation_filtered",
            mil_candidates=(),
        )

    if ptm_norm == "prep_artifact_likely":
        if not retain_prep_artifact_bare:
            return MSObservationPolicyDecision(
                include=False,
                weight=0.0,
                presented_peptide=pep,
                reason="prep_artifact_filtered",
                mil_candidates=(),
            )
        if deam_norm == "chemical_deamidation_hotspot":
            wt_cands = tuple(c for c in all_cands if c.match_kind == "deamidation_wt_candidate")
            presented = wt_cands[0].peptide if wt_cands else pep
            mil_cands = select_mil_peptide_candidates(
                all_cands,
                include_deamidation_wt=include_deamidation_wt_in_bag or bool(wt_cands),
            )
            return MSObservationPolicyDecision(
                include=True,
                weight=weight,
                presented_peptide=presented,
                reason=f"prep_artifact_chemical_deamidation{tier_suffix}",
                mil_candidates=mil_cands,
            )
        bare_cands = tuple(c for c in all_cands if c.match_kind == "met_ox_bare")
        presented = bare_cands[0].peptide if bare_cands else pep
        mil_cands = select_mil_peptide_candidates(
            all_cands, include_deamidation_wt=include_deamidation_wt_in_bag
        )
        return MSObservationPolicyDecision(
            include=True,
            weight=weight,
            presented_peptide=presented,
            reason=f"prep_artifact_bare_retained{tier_suffix}",
            mil_candidates=mil_cands,
        )

    mil_cands = select_mil_peptide_candidates(
        all_cands, include_deamidation_wt=include_deamidation_wt_in_bag
    )
    return MSObservationPolicyDecision(
        include=True,
        weight=weight,
        presented_peptide=pep,
        reason=f"unmodified_or_default{tier_suffix}",
        mil_candidates=mil_cands,
    )


class MSEquivalenceExclusionIndex:
    """Equivalence-class & PTM-aware negative decoy exclusion index for MS elution (#181).

    Tracks ``il_key`` equivalence classes of positive MS observations along with
    their linked ``met_ox_bare``, ``deamidation_wt_candidate``, and optional
    ``ngly1`` WT precursors so negative MS decoys never contradict the presented
    repertoire.

    **Scope boundary:** Only intended for MS negative decoy exclusion; never
    applied to measured synthetic ``I`` vs. ``L`` binding, stability, or T-cell
    negatives.
    """

    def __init__(self) -> None:
        self.excluded_il_keys: set[str] = set()
        self.excluded_il_allele_pairs: set[Tuple[str, str]] = set()

    def add_positive_observation(
        self,
        peptide: str,
        *,
        alleles: Sequence[str] = (),
        candidates: Optional[Sequence[Any]] = None,
        wt_peptide: str = "",
        exclude_wt_precursor: bool = True,
    ) -> None:
        """Register one positive MS observation and all its decoy-linked sequences."""
        keys: set[str] = set()
        base_key = il_key(peptide)
        if base_key:
            keys.add(base_key)
        for cand in normalize_peptide_candidates(candidates):
            if cand.match_kind in DECOY_EXCLUSION_MATCH_KINDS:
                ck = il_key(cand.peptide)
                if ck:
                    keys.add(ck)
        if exclude_wt_precursor and wt_peptide:
            wk = il_key(wt_peptide)
            if wk:
                keys.add(wk)

        clean_alleles = [str(a).strip() for a in alleles if str(a or "").strip()]
        for key in keys:
            self.excluded_il_keys.add(key)
            for allele in clean_alleles:
                self.excluded_il_allele_pairs.add((key, allele))

    @classmethod
    def from_elution_records(
        cls,
        records: Iterable[Any],
        *,
        exclude_wt_precursor: bool = True,
    ) -> "MSEquivalenceExclusionIndex":
        """Build an exclusion index from positive :class:`ElutionRecord` objects."""
        index = cls()
        for rec in records:
            if not getattr(rec, "detected", False):
                continue
            index.add_positive_observation(
                getattr(rec, "peptide", ""),
                alleles=getattr(rec, "alleles", ()) or (),
                candidates=getattr(rec, "peptide_candidates", ()) or (),
                wt_peptide=getattr(rec, "wt_peptide", "") or "",
                exclude_wt_precursor=exclude_wt_precursor,
            )
        return index

    def is_excluded(
        self,
        peptide: str,
        alleles: Optional[Sequence[str]] = None,
        *,
        match_allele: bool = True,
    ) -> bool:
        """Return True if ``peptide`` collides with an excluded MS equivalence class.

        When ``match_allele=True`` and ``alleles`` is non-empty, checks whether
        any ``(il_key(peptide), allele)`` pair was observed as MS+. Otherwise
        checks global ``il_key(peptide)`` exclusion.
        """
        key = il_key(peptide)
        if not key:
            return False
        if match_allele and alleles:
            clean_alleles = [str(a).strip() for a in alleles if str(a or "").strip()]
            if clean_alleles:
                return any(
                    (key, allele) in self.excluded_il_allele_pairs for allele in clean_alleles
                )
        return key in self.excluded_il_keys

    def filter_ms_decoys(
        self,
        records: Sequence[Any],
        *,
        match_allele: bool = False,
    ) -> Tuple[list[Any], int]:
        """Drop negative MS decoys colliding with excluded equivalence classes.

        Positive MS rows and non-MS synthetic records (binding/stability/T-cell,
        identified by lacking ``detected`` or having ``detected=True``) are
        always preserved untouched.
        """
        kept: list[Any] = []
        n_dropped = 0
        for rec in records:
            if not hasattr(rec, "detected") or bool(getattr(rec, "detected", False)):
                kept.append(rec)
                continue
            if self.is_excluded(
                getattr(rec, "peptide", ""),
                alleles=getattr(rec, "alleles", None),
                match_allele=match_allele,
            ):
                n_dropped += 1
                continue
            kept.append(rec)
        return kept, n_dropped
