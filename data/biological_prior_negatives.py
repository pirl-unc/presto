"""Cross-class MHC swap negatives and biological KO/overexpression counterfactuals.

Implements two complementary families of biologically grounded synthetic controls for
Presto training, strictly gated to admitted ``split == "train"`` rows:

1. **Cross-Class MHC Swap Negatives** (``generate_cross_class_mhc_swaps``):
   - Takes a positive Class I / CD8+ observation (``tcell_response``,
     ``elution_observation``, ``ic50``/``kd``/``ec50``, or ``qualitative_binding``)
     and swaps its MHC to a real **Class II** heterodimer while keeping the peptide
     (and, for ``tcell_response``, preserving the recorded ``coreceptor``), flipping
     the label to negative (``0.0`` or right-censored ``> 20,000–50,000 nM``).
   - Vice versa: takes a positive Class II / CD4+ observation and swaps its MHC to a
     real **Class I** heavy chain, flipping the label to negative.
   - Distinct from pure coreceptor-label swaps (which keep the same MHC and only flip
     ``CD4 <-> CD8``): here the physical MHC groove class itself is swapped, enforcing
     groove geometry, peptide-length, and MHC-class × coreceptor restriction together.
     Note: per Codex's 2026-11-30 coreceptor calibration audit (43/55 measured
     discordant T-cell validation rows were positive due to selection/curation bias),
     ``tcell_response`` swap weights should be kept moderate and ablated against both
     concordant and discordant held-out validation splits.

2. **Biological KO / Overexpression Counterfactuals**
   (``generate_apc_perturbation_counterfactuals``):
   - Encodes high-confidence, class-scoped pathway-ablation priors and their exact
     biological invariance/sparing counterparts using Presto's canonical
     ``Context(interventions={...})`` contract (e.g. ``knockout:B2M``,
     ``knockout:CIITA``, ``knockout:TAP1``, ``knockout:TAP2``, ``knockout:HLA-A/B/C``,
     ``knockout:NLRC5``, ``knockout:CD74``, ``knockout:HLA-DM``,
     ``overexpression:HLA-DO``).
   - Explicitly guards against well-established biological exceptions:
     * ``B2M`` KO ablates Class I / CD8+ (97.9% loss in Shapiro 2025 HAP1 CRISPR KO,
       PMID 40113210) while **sparing Class II / CD4+** (encoded via paired invariance
       control ``b2m_ko_class_ii_spared``), ``HLA-F`` open conformers, and exogenous
       ``delivery="preformed_pmhc"``.
     * ``CIITA`` KO ablates Class II / CD4+ while **sparing Class I / CD8+**.
     * ``TAP1`` / ``TAP2`` KO skips ER signal-peptide / hydrophobic **TEIPP** ligands
       (which nearly double from 10.4% to 19.7% in Shapiro 2025 HAP1 TAP2 KO),
       ``HLA-E`` leader presentation, and exogenous ``delivery="peptide"`` (T2-cell
       peptide pulsing bypasses TAP!).
     * ``HLA-DM`` KO and inhibitory ``HLA-DO`` overexpression skip ``CLIP``
       (``RMATPLLMQ`` / ``CD74``) and exogenous peptide pulsing.
   - Repertoire-shift and mild/redundant chaperone KOs (``ERAP1/2``, ``TAPBP``,
     ``PSMB8/9/10``, ``CALR``, ``CANX``, ``PDIA3``, ``GANAB``, ``SPPL3``, ``USP7``)
     are intentionally NOT emitted as flat ``y=0`` ablation negatives and are cataloged
     in ``NON_ABLATION_REPERTOIRE_SHIFT_GENES`` for pairwise / contrast supervision.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import hashlib
import random
from typing import Callable, Mapping, Sequence

from .modular import ContextAssertion, MHCInput, Observation
from .biological_context import is_supported_gene_perturbation, supported_perturbation_genes

_QUANT_BINDING_ENDPOINTS = frozenset(
    {"ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50", "affinity_mixed"}
)
_BINARY_ENDPOINTS = frozenset({"tcell_response", "elution_observation", "qualitative_binding"})
_SUPPORTED_SWAP_ENDPOINTS = _QUANT_BINDING_ENDPOINTS | _BINARY_ENDPOINTS
_HYDROPHOBIC_AA = frozenset("AILMFWV")
_CLIP_CORE = "RMATPLLMQ"

#: Genes whose KO/OE produces a motif, length, allele-specific, or mild/positive shift
#: rather than global ablation (empirically verified in Shapiro 2025 HAP1 CRISPR KO,
#: PMID 40113210). These should be supervised via ``APCContrastPool`` / pairwise motif
#: contrasts rather than flat ``value=0.0`` ablation counterfactuals.
NON_ABLATION_REPERTOIRE_SHIFT_GENES: Mapping[str, str] = {
    "ERAP1": (
        "N-terminal trimming length/P2-Pro shift (49.8% WT yield; >=11-mers rise 13.3% -> 15.9%)"
    ),
    "ERAP2": "N-terminal basic-residue (R/K) trimming shift, not global ablation",
    "TAPBP": (
        "Allele-dependent tapasin sensitivity (24.2% WT in HAP1; "
        "B*44:02 collapses while B*44:05/A*02:01 survive)"
    ),
    "PSMB8": "Immunoproteasome C-terminal chymotrypsin-like anchor shift, not global ablation",
    "PSMB9": "Immunoproteasome subunit shift, not global ablation",
    "PSMB10": "Immunoproteasome subunit shift, not global ablation",
    "CALR": "Redundant ER chaperone (93.1% WT yield, 87.9% WT retention in HAP1 CALR KO)",
    "CANX": "Redundant ER chaperone (87.3% WT yield, 84.4% WT retention in HAP1 CANX KO)",
    "SPPL3": (
        "Glycosphingolipid shielding modulator "
        "(80.0% WT yield, 78.0% WT retention in HAP1 SPPL3 KO)"
    ),
    "GANAB": "Glucosidase II partial depletion (61.5% WT yield in HAP1 GANAB KO)",
    "PDIA3": "PLC oxidoreductase partial depletion (38.9% WT yield in HAP1 PDIA3 KO)",
    "IRF2": "Transcriptional partial depletion of Class I APM (28.5% WT yield in HAP1 IRF2 KO)",
    "CTSS": "Cell-type-specific endosomal cathepsin (redundant with CTSL/CTSB in several APCs)",
    "CTSL": "Thymic/cell-type-specific cathepsin, not universal Class II ablation",
    "USP7": (
        "Negative regulator: HAP1 USP7 KO INCREASES Class I peptidome to 132.1% of WT "
        "(24,593 vs 18,624)"
    ),
    "IFNG": "Positive cytokine upregulation (modeled via directional APC contrasts, not ablation)",
}


def _effective_mhc_class(row: Observation) -> str | None:
    classes = {m.class_override or m.mhc_class for m in row.mhc}
    if len(classes) != 1:
        return None
    cls = next(iter(classes))
    return cls if cls in ("I", "II") else None


def _mhc_allele_tokens(row: Observation) -> tuple[str, ...]:
    tokens: list[str] = []
    for m in row.mhc:
        prov = m.provenance or {}
        for key in ("catalog_alleles", "alleles"):
            vals = prov.get(key)
            if isinstance(vals, (list, tuple)):
                tokens.extend(str(v) for v in vals if v)
            elif isinstance(vals, str) and vals:
                tokens.append(vals)
        for key in ("allele", "name", "mhc_allele_name"):
            v = prov.get(key)
            if isinstance(v, str) and v:
                tokens.append(v)
    return tuple(tokens)


def _single_class_i_hla_locus(row: Observation) -> str | None:
    """Return ``'HLA-A'``, ``'HLA-B'``, or ``'HLA-C'`` if all candidates belong to one locus."""
    if _effective_mhc_class(row) != "I":
        return None
    loci: set[str] = set()
    for m in row.mhc:
        prov = m.provenance or {}
        alleles = prov.get("catalog_alleles") or ()
        if not alleles:
            single = prov.get("allele") or prov.get("mhc_allele_name")
            alleles = (single,) if single else ()
        if not alleles:
            return None
        cand_loci: set[str] = set()
        for allele in alleles:
            a_str = str(allele).upper()
            for locus in ("HLA-A", "HLA-B", "HLA-C"):
                if a_str.startswith(locus + "*"):
                    cand_loci.add(locus)
        if not cand_loci:
            return None
        loci |= cand_loci
    return next(iter(loci)) if len(loci) == 1 else None


def _is_positive_row(row: Observation, *, ic50_positive_max_nm: float = 500.0) -> bool:
    if row.value is None:
        return False
    if row.endpoint in _BINARY_ENDPOINTS:
        return row.qualifier == "=" and float(row.value) >= 0.5
    if row.endpoint in _QUANT_BINDING_ENDPOINTS:
        return row.qualifier in ("=", "<") and float(row.value) <= ic50_positive_max_nm
    return False


def _deterministic_id(prefix: str, *parts: str) -> str:
    h = hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]
    return f"{prefix}_{h}"


# =============================================================================
# 1. Cross-Class MHC Swap Negatives (Class I / CD8+ <-> Class II / CD4+)
# =============================================================================


@dataclass(frozen=True)
class CrossClassSwapConfig:
    """Configuration for cross-class MHC swap negative generation."""

    endpoints: tuple[str, ...] = (
        "tcell_response",
        "elution_observation",
        "ic50",
        "kd",
        "ec50",
        "qualitative_binding",
    )
    swaps_per_positive: int = 1
    max_swaps_per_endpoint: int | None = None
    ic50_positive_max_nm: float = 500.0
    ic50_negative_nm_range: tuple[float, float] = (20000.0, 50000.0)
    # Optional length-overlap guardrail for pure binding/elution (11-13mers can
    # occasionally cross-bind Class I overhangs and short Class II cores).
    # Never applied to tcell_response where MHC-class x coreceptor restriction holds.
    skip_ambiguous_length_for_binding_elution: bool = True
    ambiguous_length_range: tuple[int, int] = (11, 13)
    # For tcell_response: only flip clean concordant positives (I+CD8/unknown or II+CD4/unknown).
    tcell_require_concordant_coreceptor: bool = True
    # Preserve original coreceptor on tcell_response (CD8+ peptide gets Class II MHC,
    # CD4+ peptide gets Class I MHC) rather than overwriting coreceptor.
    preserve_tcell_coreceptor: bool = True


def collect_mhc_pools_by_class(
    rows: Sequence[Observation],
) -> dict[str, list[MHCInput]]:
    """Extract deduplicated real ``MHCInput`` pools for Class I and Class II."""
    pools: dict[str, list[MHCInput]] = {"I": [], "II": []}
    seen: dict[str, set[tuple[str, str]]] = {"I": set(), "II": set()}
    for row in rows:
        for m in row.mhc:
            cls = m.class_override or m.mhc_class
            if cls not in ("I", "II") or not m.groove1 or not m.groove2:
                continue
            gkey = (m.groove1, m.groove2)
            if gkey in seen[cls]:
                continue
            seen[cls].add(gkey)
            pools[cls].append(
                MHCInput(
                    groove1=m.groove1,
                    groove2=m.groove2,
                    mhc_class=cls,
                    species1=m.species1,
                    species2=m.species2,
                    provenance=dict(m.provenance),
                )
            )
    return pools


def generate_cross_class_mhc_swaps(
    train_rows: Sequence[Observation],
    rng: random.Random,
    *,
    mhc_pool_by_class: Mapping[str, Sequence[MHCInput]] | None = None,
    config: CrossClassSwapConfig | None = None,
    is_protected: Callable[[str], bool] | None = None,
    epoch: int = 0,
) -> tuple[list[Observation], dict[str, int]]:
    """Generate cross-class MHC swap negatives (Class I/CD8+ -> Class II MHC and vice versa).

    Only admitted ``split == "train"``, non-synthetic positive observations are used as
    parents. Every emitted negative swaps ``row.mhc`` to a real opposite-class ``MHCInput``
    from ``mhc_pool_by_class`` (or extracted from ``train_rows``) and verifies that the
    resulting ``(endpoint, peptide, swapped_groove)`` is not an observed training positive.
    """
    cfg = config or CrossClassSwapConfig()
    allowed_eps = set(cfg.endpoints) & _SUPPORTED_SWAP_ENDPOINTS
    if not allowed_eps:
        return [], {"generated_total": 0}

    pools = (
        {k: list(v) for k, v in mhc_pool_by_class.items()}
        if mhc_pool_by_class is not None
        else collect_mhc_pools_by_class(train_rows)
    )
    if not pools.get("I") or not pools.get("II"):
        return [], {"generated_total": 0, "skipped_missing_opposite_pool": len(train_rows)}

    # Guard against colliding with an actually observed positive on the swapped MHC.
    observed_positives: set[tuple[str, str, str, str]] = set()
    for row in train_rows:
        if row.endpoint not in allowed_eps:
            continue
        if _is_positive_row(row, ic50_positive_max_nm=cfg.ic50_positive_max_nm):
            for m in row.mhc:
                observed_positives.add((row.endpoint, row.peptide, m.groove1, m.groove2))

    emitted: list[Observation] = []
    stats: Counter[str] = Counter()
    per_ep_count: Counter[str] = Counter()
    lo_nm, hi_nm = cfg.ic50_negative_nm_range
    amb_lo, amb_hi = cfg.ambiguous_length_range

    for row in train_rows:
        if row.split != "train":
            stats["skipped_non_train"] += 1
            continue
        if row.provenance.get("synthetic"):
            stats["skipped_already_synthetic"] += 1
            continue
        if row.endpoint not in allowed_eps:
            continue
        if not _is_positive_row(row, ic50_positive_max_nm=cfg.ic50_positive_max_nm):
            continue
        if is_protected is not None and is_protected(row.peptide):
            stats["skipped_protected"] += 1
            continue

        orig_cls = _effective_mhc_class(row)
        if orig_cls not in ("I", "II"):
            stats["skipped_mixed_or_unknown_class"] += 1
            continue

        if row.endpoint == "tcell_response":
            coreceptor = row.context.coreceptor_override or row.context.coreceptor
            if cfg.tcell_require_concordant_coreceptor:
                if orig_cls == "I" and coreceptor not in ("CD8", "unknown"):
                    stats["skipped_discordant_tcell_parent"] += 1
                    continue
                if orig_cls == "II" and coreceptor not in ("CD4", "unknown"):
                    stats["skipped_discordant_tcell_parent"] += 1
                    continue
        else:
            coreceptor = row.context.coreceptor
            if cfg.skip_ambiguous_length_for_binding_elution and (
                amb_lo <= len(row.peptide) <= amb_hi
            ):
                stats["skipped_ambiguous_length"] += 1
                continue

        if (
            cfg.max_swaps_per_endpoint is not None
            and per_ep_count[row.endpoint] >= cfg.max_swaps_per_endpoint
        ):
            continue

        target_cls = "II" if orig_cls == "I" else "I"
        if target_cls == "II" and len(row.peptide) < 9:
            stats["skipped_too_short_for_class_ii"] += 1
            continue
        target_pool = pools[target_cls]
        swap_dir = f"{orig_cls}_to_{target_cls}"

        for k in range(cfg.swaps_per_positive):
            if (
                cfg.max_swaps_per_endpoint is not None
                and per_ep_count[row.endpoint] >= cfg.max_swaps_per_endpoint
            ):
                break
            chosen: MHCInput | None = None
            for _ in range(16):
                cand = target_pool[rng.randrange(len(target_pool))]
                key = (row.endpoint, row.peptide, cand.groove1, cand.groove2)
                if key not in observed_positives:
                    chosen = cand
                    break
            if chosen is None:
                stats["skipped_collision"] += 1
                continue

            if row.endpoint in _QUANT_BINDING_ENDPOINTS:
                neg_val = round(rng.uniform(lo_nm, hi_nm), 2)
                neg_qual = ">"
            else:
                neg_val = 0.0
                neg_qual = "="

            new_ctx = row.context
            if row.endpoint == "tcell_response" and not cfg.preserve_tcell_coreceptor:
                new_ctx = replace(new_ctx, coreceptor="unknown", coreceptor_override=None)

            obs_id = _deterministic_id(
                "xcls",
                row.observation_id,
                row.endpoint,
                swap_dir,
                str(epoch),
                str(k),
                chosen.groove1[:16],
                chosen.groove2[:16],
            )
            prov = {
                "synthetic": True,
                "negative_prior": "cross_class_mhc_swap",
                "swap_direction": swap_dir,
                "original_mhc_class": orig_cls,
                "swapped_mhc_class": target_cls,
                "parent_observation_id": row.observation_id,
                "epoch": epoch,
            }
            if row.endpoint == "tcell_response":
                prov["preserved_coreceptor"] = coreceptor

            swapped = replace(
                row,
                observation_id=obs_id,
                mhc=(chosen,),
                context=new_ctx,
                value=neg_val,
                qualifier=neg_qual,
                tcell_intensity=None,
                provenance=prov,
            )
            swapped.validate()
            emitted.append(swapped)
            per_ep_count[row.endpoint] += 1
            stats["generated_total"] += 1
            stats[f"dir:{swap_dir}"] += 1
            stats[f"endpoint:{row.endpoint}"] += 1

    return emitted, dict(stats)


# =============================================================================
# 2. Biological KO / Overexpression Counterfactual Negatives & Invariance Priors
# =============================================================================


@dataclass(frozen=True)
class PerturbationPriorSpec:
    """Declarative specification for one biological KO/OE counterfactual prior."""

    name: str
    tier: str  # "hard_ablation" | "conditional_ablation" | "invariance_spared"
    interventions: Mapping[str, str]
    target_mhc_class: str  # "I" or "II"
    target_value: float  # 0.0 for ablation negative, 1.0 for invariance control
    endpoints: tuple[str, ...] = ("elution_observation", "tcell_response")
    skip_deliveries: tuple[str, ...] = ("preformed_pmhc",)
    skip_ifng_present: bool = False
    guard_teipp_signal_peptide: bool = False
    guard_hla_f_open_conformer: bool = False
    guard_clip_peptide: bool = False
    require_hla_locus: str | None = None
    exclude_hla_locus: str | None = None
    recommended_weight: float = 1.0
    rationale: str = ""


BIOLOGICAL_PERTURBATION_PRIORS: dict[str, PerturbationPriorSpec] = {
    # --- Tier 1: Hard pathway-ablation negatives ---
    "b2m_ko_class_i_ablation": PerturbationPriorSpec(
        name="b2m_ko_class_i_ablation",
        tier="hard_ablation",
        interventions={"knockout:B2M": "present"},
        target_mhc_class="I",
        target_value=0.0,
        skip_deliveries=("preformed_pmhc",),
        guard_hla_f_open_conformer=True,
        recommended_weight=1.0,
        rationale=(
            "B2M is an obligate subunit for Class I heavy-chain folding and ER exit "
            "(97.9% loss of WT repertoire in Shapiro 2025 HAP1 B2M KO, PMID 40113210; "
            "ablates Class I elution and CD8+ T-cell recognition). Excludes HLA-F open "
            "conformers and preformed recombinant pMHC."
        ),
    ),
    "ciita_ko_class_ii_ablation": PerturbationPriorSpec(
        name="ciita_ko_class_ii_ablation",
        tier="hard_ablation",
        interventions={"knockout:CIITA": "present"},
        target_mhc_class="II",
        target_value=0.0,
        skip_deliveries=("preformed_pmhc",),
        recommended_weight=1.0,
        rationale=(
            "CIITA is the master transcriptional coactivator required for HLA-DR/DQ/DP, "
            "HLA-DM, and CD74 expression; CIITA KO ablates Class II presentation and "
            "CD4+ T-cell recognition while sparing Class I."
        ),
    ),
    "hla_a_ko_matched_ablation": PerturbationPriorSpec(
        name="hla_a_ko_matched_ablation",
        tier="hard_ablation",
        interventions={"knockout:HLA-A": "present"},
        target_mhc_class="I",
        target_value=0.0,
        skip_deliveries=("preformed_pmhc",),
        require_hla_locus="HLA-A",
        recommended_weight=1.0,
        rationale=(
            "Direct genetic ablation of HLA-A eliminates HLA-A-restricted "
            "presentation and CD8+ recognition."
        ),
    ),
    "hla_b_ko_matched_ablation": PerturbationPriorSpec(
        name="hla_b_ko_matched_ablation",
        tier="hard_ablation",
        interventions={"knockout:HLA-B": "present"},
        target_mhc_class="I",
        target_value=0.0,
        skip_deliveries=("preformed_pmhc",),
        require_hla_locus="HLA-B",
        recommended_weight=1.0,
        rationale=(
            "Direct genetic ablation of HLA-B eliminates HLA-B-restricted "
            "presentation and CD8+ recognition."
        ),
    ),
    "hla_c_ko_matched_ablation": PerturbationPriorSpec(
        name="hla_c_ko_matched_ablation",
        tier="hard_ablation",
        interventions={"knockout:HLA-C": "present"},
        target_mhc_class="I",
        target_value=0.0,
        skip_deliveries=("preformed_pmhc",),
        require_hla_locus="HLA-C",
        recommended_weight=1.0,
        rationale=(
            "Direct genetic ablation of HLA-C eliminates HLA-C-restricted "
            "presentation and CD8+ recognition."
        ),
    ),
    # --- Tier 3: Cross-class & cross-locus invariance / positive-retention controls ---
    "b2m_ko_class_ii_spared": PerturbationPriorSpec(
        name="b2m_ko_class_ii_spared",
        tier="invariance_spared",
        interventions={"knockout:B2M": "present"},
        target_mhc_class="II",
        target_value=1.0,
        skip_deliveries=(),
        recommended_weight=1.0,
        rationale=(
            "Class II heterodimers (alpha/beta) are B2M-independent; B2M KO does NOT "
            "ablate Class II elution or CD4+ T-cell immunogenicity (confirmed in 55A3/51AL "
            "B2M KO melanoma data and clinical B2M-loss tumor escape biology)."
        ),
    ),
    "ciita_ko_class_i_spared": PerturbationPriorSpec(
        name="ciita_ko_class_i_spared",
        tier="invariance_spared",
        interventions={"knockout:CIITA": "present"},
        target_mhc_class="I",
        target_value=1.0,
        skip_deliveries=(),
        recommended_weight=1.0,
        rationale=(
            "CIITA KO selectively ablates Class II while sparing Class I / CD8+ presentation."
        ),
    ),
    "hla_a_ko_unmatched_spared": PerturbationPriorSpec(
        name="hla_a_ko_unmatched_spared",
        tier="invariance_spared",
        interventions={"knockout:HLA-A": "present"},
        target_mhc_class="I",
        target_value=1.0,
        skip_deliveries=(),
        exclude_hla_locus="HLA-A",
        recommended_weight=1.0,
        rationale="HLA-A KO leaves mono-locus HLA-B and HLA-C presentation intact.",
    ),
    "hla_b_ko_unmatched_spared": PerturbationPriorSpec(
        name="hla_b_ko_unmatched_spared",
        tier="invariance_spared",
        interventions={"knockout:HLA-B": "present"},
        target_mhc_class="I",
        target_value=1.0,
        skip_deliveries=(),
        exclude_hla_locus="HLA-B",
        recommended_weight=1.0,
        rationale="HLA-B KO leaves mono-locus HLA-A and HLA-C presentation intact.",
    ),
    "hla_c_ko_unmatched_spared": PerturbationPriorSpec(
        name="hla_c_ko_unmatched_spared",
        tier="invariance_spared",
        interventions={"knockout:HLA-C": "present"},
        target_mhc_class="I",
        target_value=1.0,
        skip_deliveries=(),
        exclude_hla_locus="HLA-C",
        recommended_weight=1.0,
        rationale="HLA-C KO leaves mono-locus HLA-A and HLA-B presentation intact.",
    ),
    # --- Tier 2: Conditional / exception-guarded ablation priors ---
    "tap1_ko_cytosolic_class_i_ablation": PerturbationPriorSpec(
        name="tap1_ko_cytosolic_class_i_ablation",
        tier="conditional_ablation",
        interventions={"knockout:TAP1": "present"},
        target_mhc_class="I",
        target_value=0.0,
        skip_deliveries=("peptide", "preformed_pmhc"),
        guard_teipp_signal_peptide=True,
        recommended_weight=0.4,
        rationale=(
            "TAP1 KO blocks cytosolic peptide import into the ER for classical Class I, "
            "EXCEPT ER signal-peptide/hydrophobic TEIPP ligands, HLA-E leader peptides, "
            "and exogenous peptide pulsing (e.g. T2 cell assays)."
        ),
    ),
    "tap2_ko_cytosolic_class_i_ablation": PerturbationPriorSpec(
        name="tap2_ko_cytosolic_class_i_ablation",
        tier="conditional_ablation",
        interventions={"knockout:TAP2": "present"},
        target_mhc_class="I",
        target_value=0.0,
        skip_deliveries=("peptide", "preformed_pmhc"),
        guard_teipp_signal_peptide=True,
        recommended_weight=0.5,
        rationale=(
            "TAP2 KO depletes 85.3% of WT Class I peptides in Shapiro 2025 HAP1 TAP2 KO, "
            "while N-terminal signal peptides (pos<25) nearly double (10.4% -> 19.7%). "
            "Strictly guards against TEIPP/signal peptides, HLA-E, and exogenous peptide pulsing."
        ),
    ),
    "nlrc5_ko_class_i_ablation": PerturbationPriorSpec(
        name="nlrc5_ko_class_i_ablation",
        tier="conditional_ablation",
        interventions={"knockout:NLRC5": "present"},
        target_mhc_class="I",
        target_value=0.0,
        skip_deliveries=("preformed_pmhc",),
        skip_ifng_present=True,
        recommended_weight=0.5,
        rationale=(
            "NLRC5 (CITA) is the Class I master transactivator (HLA-I, B2M, TAP1, PSMB9); "
            "skips IFN-gamma-stimulated cells where IRF1/NF-kB can partially compensate."
        ),
    ),
    "cd74_ko_class_ii_ablation": PerturbationPriorSpec(
        name="cd74_ko_class_ii_ablation",
        tier="conditional_ablation",
        interventions={"knockout:CD74": "present"},
        target_mhc_class="II",
        target_value=0.0,
        skip_deliveries=("peptide", "preformed_pmhc"),
        guard_clip_peptide=True,
        recommended_weight=0.35,
        rationale=(
            "CD74 (invariant chain / Ii) chaperones Class II ER exit and endosomal routing; "
            "soft prior excluding exogenous peptide pulsing and CLIP."
        ),
    ),
    "hla_dm_ko_class_ii_editing_ablation": PerturbationPriorSpec(
        name="hla_dm_ko_class_ii_editing_ablation",
        tier="conditional_ablation",
        interventions={"knockout:HLA-DM": "present"},
        target_mhc_class="II",
        target_value=0.0,
        skip_deliveries=("peptide", "preformed_pmhc"),
        guard_clip_peptide=True,
        recommended_weight=0.35,
        rationale=(
            "HLA-DM catalyzes CLIP release and high-affinity Class II peptide editing; "
            "HLA-DM loss suppresses canonical non-CLIP endogenous ligands while sparing CLIP."
        ),
    ),
    "hla_do_oe_class_ii_editing_ablation": PerturbationPriorSpec(
        name="hla_do_oe_class_ii_editing_ablation",
        tier="conditional_ablation",
        interventions={"overexpression:HLA-DO": "present"},
        target_mhc_class="II",
        target_value=0.0,
        skip_deliveries=("peptide", "preformed_pmhc"),
        guard_clip_peptide=True,
        recommended_weight=0.35,
        rationale=(
            "HLA-DO is a competitive inhibitor of HLA-DM; HLA-DO overexpression suppresses "
            "DM-catalyzed editing of endogenous non-CLIP Class II ligands (inverted polarity "
            "relative to positive APM genes)."
        ),
    ),
}


def _is_teipp_or_signal_candidate(row: Observation) -> bool:
    """Return True if a Class I row looks like a TAP-independent signal/TEIPP/HLA-E ligand."""
    if row.context.n_terminus is True:
        return True
    # Check provenance offset if recorded (positions < 25 fall inside canonical ER signal peptides)
    prov = row.provenance or {}
    for key in ("source_offset", "offset", "position", "peptide_start"):
        val = prov.get(key)
        if isinstance(val, (int, float)) and val < 25:
            return True
    # Empty N-flank with non-empty C-flank and unknown terminus is often an N-terminal signal
    if row.context.source_n == "" and row.context.source_c:
        return True
    # HLA-E predominantly presents TAP-independent leader peptides (e.g. VMAPRTLVL)
    for tok in _mhc_allele_tokens(row):
        if tok.upper().startswith("HLA-E"):
            return True
    # True ER signal-peptide h-regions are ultra-hydrophobic (>=78% AILMFWV, e.g. >=7/9,
    # or an uninterrupted >=5-aa hydrophobic core run), distinct from canonical cytosolic
    # HLA-A*02:01 epitopes like GILGFVFTL or NLVPMVATV (~67% hydrophobic).
    if row.peptide:
        hyd_frac = sum(ch in _HYDROPHOBIC_AA for ch in row.peptide) / len(row.peptide)
        if hyd_frac >= 0.78:
            return True
        run = 0
        for ch in row.peptide:
            if ch in _HYDROPHOBIC_AA:
                run += 1
                if run >= 5:
                    return True
            else:
                run = 0
    return False


def _is_hla_f_row(row: Observation) -> bool:
    return any(tok.upper().startswith("HLA-F") for tok in _mhc_allele_tokens(row))


def _is_clip_row(row: Observation) -> bool:
    if _CLIP_CORE in row.peptide:
        return True
    prov = row.provenance or {}
    for key in ("gene_name", "source_gene", "source_protein", "source_protein_name"):
        v = str(prov.get(key) or "").upper()
        if "CD74" in v or "INVARIANT CHAIN" in v or "CLIP" in v:
            return True
    return False


def _interventions_supported(
    interventions: Mapping[str, str],
    allowed_interventions: Sequence[str] | None,
    *,
    shared_gene_perturbations: bool = False,
) -> bool:
    if allowed_interventions is None:
        return True
    allowed_set = set(allowed_interventions)
    supported_genes = (
        frozenset(supported_perturbation_genes(allowed_interventions))
        if shared_gene_perturbations
        else frozenset()
    )
    for key in interventions:
        if key in allowed_set:
            continue
        if shared_gene_perturbations and is_supported_gene_perturbation(key, supported_genes):
            continue
        return False
    return True


def _has_conflicting_intervention(row: Observation, new_interventions: Mapping[str, str]) -> bool:
    """Avoid applying a KO/OE counterfactual onto a row already perturbed on the same gene."""
    effective = dict(row.context.interventions)
    effective.update(row.context.intervention_overrides)
    active = {k for k, assertion in effective.items() if assertion.state == "present"}
    if not active:
        return False
    active_genes = {k.split(":", 1)[-1].upper() for k in active}
    for k in new_interventions:
        if k in active or k.split(":", 1)[-1].upper() in active_genes:
            return True
    return False


def generate_apc_perturbation_counterfactuals(
    train_rows: Sequence[Observation],
    rng: random.Random,
    *,
    prior_names: Sequence[str] | None = None,
    include_conditional: bool = False,
    include_invariance: bool = True,
    allowed_interventions: Sequence[str] | None = None,
    shared_gene_perturbations: bool = False,
    max_per_prior: int | None = None,
    sample_prob: float = 1.0,
    is_protected: Callable[[str], bool] | None = None,
    epoch: int = 0,
) -> tuple[list[Observation], dict[str, int]]:
    """Generate biologically grounded KO/overexpression counterfactual observations.

    By default enables Tier 1 hard ablations (``B2M`` KO -> Class I=0, ``CIITA`` KO ->
    Class II=0, matched ``HLA-A/B/C`` KO -> 0) paired with Tier 3 invariance controls
    (``B2M`` KO -> Class II=1, ``CIITA`` KO -> Class I=1, unmatched ``HLA-A/B/C`` KO -> 1).
    Set ``include_conditional=True`` (or pass explicit ``prior_names``) to also emit
    Tier 2 exception-guarded priors (``TAP1/2`` KO with TEIPP guard, ``NLRC5`` KO with
    IFN-g guard, ``CD74`` KO, ``HLA-DM`` KO, inhibitory ``HLA-DO`` OE).
    """
    if prior_names is not None:
        selected: list[PerturbationPriorSpec] = []
        for name in prior_names:
            if name not in BIOLOGICAL_PERTURBATION_PRIORS:
                raise ValueError(f"unknown biological perturbation prior: {name}")
            selected.append(BIOLOGICAL_PERTURBATION_PRIORS[name])
    else:
        allowed_tiers = {"hard_ablation"}
        if include_invariance:
            allowed_tiers.add("invariance_spared")
        if include_conditional:
            allowed_tiers.add("conditional_ablation")
        selected = [
            spec for spec in BIOLOGICAL_PERTURBATION_PRIORS.values() if spec.tier in allowed_tiers
        ]

    stats: Counter[str] = Counter()
    active_specs: list[PerturbationPriorSpec] = []
    for spec in selected:
        if _interventions_supported(
            spec.interventions,
            allowed_interventions,
            shared_gene_perturbations=shared_gene_perturbations,
        ):
            active_specs.append(spec)
        else:
            stats[f"unsupported_vocab:{spec.name}"] += 1

    if not active_specs:
        return [], {"generated_total": 0, **dict(stats)}

    emitted: list[Observation] = []
    per_prior_count: Counter[str] = Counter()

    for row in train_rows:
        if row.split != "train":
            stats["skipped_non_train"] += 1
            continue
        if row.provenance.get("synthetic"):
            stats["skipped_already_synthetic"] += 1
            continue
        if row.endpoint not in ("elution_observation", "tcell_response"):
            continue
        if row.qualifier != "=" or row.value is None or float(row.value) < 0.5:
            continue
        if is_protected is not None and is_protected(row.peptide):
            stats["skipped_protected"] += 1
            continue

        row_cls = _effective_mhc_class(row)
        if row_cls not in ("I", "II"):
            continue

        # For tcell_response, only apply class-specific KO priors to concordant/unknown coreceptors
        if row.endpoint == "tcell_response":
            corec = row.context.coreceptor_override or row.context.coreceptor
            if row_cls == "I" and corec not in ("CD8", "unknown"):
                continue
            if row_cls == "II" and corec not in ("CD4", "unknown"):
                continue

        ifng_exp = row.context.cytokine_overrides.get("IFNG") or row.context.cytokines.get("IFNG")
        ifng_present = ifng_exp is not None and ifng_exp.state == "present"
        row_locus = _single_class_i_hla_locus(row) if row_cls == "I" else None

        for spec in active_specs:
            if row_cls != spec.target_mhc_class:
                continue
            if row.endpoint not in spec.endpoints:
                continue
            if max_per_prior is not None and per_prior_count[spec.name] >= max_per_prior:
                continue
            if row.context.delivery in spec.skip_deliveries:
                stats[f"guarded_delivery:{spec.name}"] += 1
                continue
            if spec.skip_ifng_present and ifng_present:
                stats[f"guarded_ifng:{spec.name}"] += 1
                continue
            if _has_conflicting_intervention(row, spec.interventions):
                stats[f"guarded_conflict:{spec.name}"] += 1
                continue
            if spec.require_hla_locus is not None and row_locus != spec.require_hla_locus:
                continue
            if spec.exclude_hla_locus is not None:
                if row_locus is None or row_locus == spec.exclude_hla_locus:
                    continue
            if spec.guard_hla_f_open_conformer and _is_hla_f_row(row):
                stats[f"guarded_hla_f:{spec.name}"] += 1
                continue
            if spec.guard_teipp_signal_peptide and _is_teipp_or_signal_candidate(row):
                stats[f"guarded_teipp:{spec.name}"] += 1
                continue
            if spec.guard_clip_peptide and _is_clip_row(row):
                stats[f"guarded_clip:{spec.name}"] += 1
                continue
            if sample_prob < 1.0 and rng.random() > sample_prob:
                continue

            merged_interventions = dict(row.context.interventions)
            for k, state in spec.interventions.items():
                merged_interventions[k] = ContextAssertion(state)

            new_ctx = replace(
                row.context,
                interventions=merged_interventions,
                intervention_overrides={},
            )
            obs_id = _deterministic_id(
                "bioko",
                spec.name,
                row.observation_id,
                row.endpoint,
                str(epoch),
            )
            cf = replace(
                row,
                observation_id=obs_id,
                context=new_ctx,
                value=float(spec.target_value),
                qualifier="=",
                tcell_intensity=None if spec.target_value < 0.5 else row.tcell_intensity,
                provenance={
                    "synthetic": True,
                    "negative_prior": f"apc_perturbation:{spec.name}",
                    "prior_tier": spec.tier,
                    "recommended_weight": spec.recommended_weight,
                    "interventions_applied": dict(spec.interventions),
                    "parent_observation_id": row.observation_id,
                    "epoch": epoch,
                },
            )
            cf.validate()
            emitted.append(cf)
            per_prior_count[spec.name] += 1
            stats["generated_total"] += 1
            stats[f"prior:{spec.name}"] += 1
            stats[f"tier:{spec.tier}"] += 1
            stats[f"endpoint:{row.endpoint}"] += 1

    return emitted, dict(stats)
