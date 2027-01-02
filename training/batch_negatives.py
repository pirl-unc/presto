"""Unified batch-level negative generators for Presto training.

Consolidates all active on-the-fly batch negative families into one module:

  1. **Non-MS Binding Negatives** (``generate_binding_negatives``): random peptides
     (proteome, uniform, or AA-matched), IMGT pocket-only scrambled MHC grooves, and
     distant real MHC mismatches (right-censored ``> 20,000–50,000 nM`` or binary ``0.0``).
  2. **Cross-Class MHC Swaps** (``generate_cross_class_mhc_swaps``): swaps real Class I
     positives onto real Class II grooves (and vice versa) while preserving T-cell
     coreceptors and guarding against known-positive collisions.
  3. **Causal Cross-Endpoint Negatives** (``CausalCrossEndpointNegativeGenerator``):
     propagates strictly one-way biophysical negative implications (severe quantitative
     non-binders ``>= 20,000 nM`` and ultra-unstable Class I half-lives ``<= 5 min``)
     to downweighted elution / T-cell negatives, balanced across strata and guarded
     against training-positive exclusions.
  4. **Scheduled Synthetic Negative Layering** (``SyntheticNegativeLayerer``): cosine-decay
     scheduled budget split across non-MS binding negatives and cross-class MHC swaps.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import hashlib
import math
import random
import threading
from typing import Any, Callable, Iterable, Mapping, Sequence

from ..data.assay_measurement import AssayMethod
from ..data.modular import (
    _AA_SET as AA_SET,
    Context,
    MHCInput,
    Observation,
    TCellTrack,
    il_key,
)
from ..models.imgt_groove import (
    _align_groove_cached,
    canonical_class_pocket_slot_indices,
)

AA20 = "ACDEFGHIKLMNPQRSTVWY"
CLASS_I_RANDOM_LENGTHS: tuple[int, ...] = (8, 9, 10, 11, 12, 13, 14, 15)
CLASS_II_RANDOM_LENGTHS: tuple[int, ...] = (11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21)
SYNTHETIC_SCHEDULES: tuple[str, ...] = ("cosine_decay", "constant")

_QUANT_BINDING_ENDPOINTS = frozenset(
    {"ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50", "affinity_mixed"}
)
_BINARY_ENDPOINTS = frozenset({"tcell_response", "elution_observation", "qualitative_binding"})
_SUPPORTED_SWAP_ENDPOINTS = _QUANT_BINDING_ENDPOINTS | _BINARY_ENDPOINTS


def _mhc_class_of(mhc: MHCInput) -> str:
    return "II" if str(mhc.class_override or mhc.mhc_class or "I").upper() == "II" else "I"


def _mhc_groove_key(mhc: MHCInput) -> tuple[str, str, str]:
    cls = str(mhc.class_override or mhc.mhc_class or "I").upper()
    return (cls, mhc.groove1, mhc.groove2)


def _pair_key(peptide: str, mhc: MHCInput) -> tuple[str, str, str, str]:
    cls, g1, g2 = _mhc_groove_key(mhc)
    return (il_key(peptide), cls, g1, g2)


def _effective_mhc_class(row: Observation) -> str | None:
    classes = {m.class_override or m.mhc_class for m in row.mhc}
    if len(classes) != 1:
        return None
    cls = next(iter(classes))
    return cls if cls in ("I", "II") else None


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
# 1. Non-MS MHC Binding Negatives (Random Peptides & IMGT Pocket-Scrambled MHC)
# =============================================================================


def _pocket_positions_in_grooves(
    mhc: MHCInput,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Return ``([(idx_in_g1, slot), ...], [(idx_in_g2, slot), ...])`` for 3D pocket slots."""
    cls = _mhc_class_of(mhc)
    s1, s2, _ = _align_groove_cached(mhc.groove1, mhc.groove2, cls)
    pocket_slots = set(canonical_class_pocket_slot_indices(cls))
    pos1 = [(i, slot) for i, slot in enumerate(s1) if slot in pocket_slots]
    pos2 = [(i, slot) for i, slot in enumerate(s2) if slot in pocket_slots]
    return pos1, pos2


def build_empirical_pocket_distributions(
    mhcs: Sequence[MHCInput],
) -> dict[tuple[str, int], tuple[str, ...]]:
    """Collect empirical amino acids at each ``(mhc_class, imgt_slot)`` across real MHCs."""
    by_slot: dict[tuple[str, int], list[str]] = defaultdict(list)
    seen_grooves: set[tuple[str, str, str]] = set()
    for mhc in mhcs:
        cls = _mhc_class_of(mhc)
        gkey = (cls, mhc.groove1, mhc.groove2)
        if gkey in seen_grooves:
            continue
        seen_grooves.add(gkey)
        pos1, pos2 = _pocket_positions_in_grooves(mhc)
        for idx, slot in pos1:
            aa = mhc.groove1[idx]
            if aa in AA_SET:
                by_slot[(cls, slot)].append(aa)
        for idx, slot in pos2:
            aa = mhc.groove2[idx]
            if aa in AA_SET:
                by_slot[(cls, slot)].append(aa)
    return {k: tuple(v) for k, v in by_slot.items() if v}


def pocket_signature(mhc: MHCInput) -> dict[int, str]:
    """Return ``{imgt_slot: aa}`` for all 3D peptide-contacting pocket slots of ``mhc``."""
    pos1, pos2 = _pocket_positions_in_grooves(mhc)
    sig: dict[int, str] = {}
    for idx, slot in pos1:
        sig[slot] = mhc.groove1[idx]
    for idx, slot in pos2:
        sig[slot] = mhc.groove2[idx]
    return sig


def pocket_hamming_distance(a: MHCInput, b: MHCInput) -> int:
    """Number of differing residues across shared IMGT pocket contact slots."""
    sa, sb = pocket_signature(a), pocket_signature(b)
    shared = set(sa) & set(sb)
    return sum(sa[s] != sb[s] for s in shared)


def scramble_mhc_pockets(
    mhc: MHCInput,
    rng: random.Random,
    *,
    mode: str = "permute_pockets",
    empirical_slot_aas: Mapping[tuple[str, int], Sequence[str]] | None = None,
    min_changes: int = 8,
    max_attempts: int = 12,
) -> MHCInput:
    """Scramble ONLY the 3D IMGT peptide-contacting pocket slots, preserving framework motifs."""
    if mode not in ("permute_pockets", "empirical_column", "uniform_pockets"):
        raise ValueError(f"unsupported pocket scramble mode: {mode}")
    cls = _mhc_class_of(mhc)
    pos1, pos2 = _pocket_positions_in_grooves(mhc)
    all_positions = [("g1", i, slot) for i, slot in pos1] + [("g2", i, slot) for i, slot in pos2]
    if not all_positions:
        raise ValueError("MHC groove has no aligned IMGT pocket slots to scramble")

    orig_aas = [
        mhc.groove1[i] if which == "g1" else mhc.groove2[i] for which, i, _ in all_positions
    ]
    eff_min = min(min_changes, max(1, len(all_positions) // 2))
    best_g1, best_g2, best_changes = mhc.groove1, mhc.groove2, -1

    for _ in range(max_attempts):
        g1 = list(mhc.groove1)
        g2 = list(mhc.groove2)
        if mode == "permute_pockets":
            new_aas = list(orig_aas)
            rng.shuffle(new_aas)
        elif mode == "empirical_column":
            new_aas = []
            for _, _, slot in all_positions:
                pool = (empirical_slot_aas or {}).get((cls, slot))
                if pool and len(set(pool)) > 1:
                    new_aas.append(pool[rng.randrange(len(pool))])
                else:
                    new_aas.append(AA20[rng.randrange(len(AA20))])
        else:
            new_aas = [AA20[rng.randrange(len(AA20))] for _ in all_positions]

        changes = 0
        for (which, idx, _), orig, repl in zip(all_positions, orig_aas, new_aas, strict=True):
            if which == "g1":
                g1[idx] = repl
            else:
                g2[idx] = repl
            if repl != orig:
                changes += 1
        cand_g1, cand_g2 = "".join(g1), "".join(g2)
        if changes > best_changes:
            best_g1, best_g2, best_changes = cand_g1, cand_g2, changes
        if changes >= eff_min:
            break

    return MHCInput(
        groove1=best_g1,
        groove2=best_g2,
        mhc_class=mhc.mhc_class,
        class_override=mhc.class_override,
        species1=mhc.species1,
        species2=mhc.species2,
        provenance={
            **mhc.provenance,
            "pocket_scrambled": True,
            "pocket_scramble_mode": mode,
            "pocket_residues_changed": best_changes,
        },
    )


def compute_aa_weights(peptides: Sequence[str], smoothing: float = 0.05) -> tuple[str, list[float]]:
    """Compute canonical 20-AA sampling distribution from training peptides."""
    counts = Counter(ch for p in peptides for ch in p if ch in AA_SET)
    total = sum(counts.values())
    if total == 0:
        return AA20, [1.0 / len(AA20)] * len(AA20)
    raw = [(counts[aa] / total) + smoothing / len(AA20) for aa in AA20]
    norm = sum(raw)
    return AA20, [w / norm for w in raw]


@dataclass(frozen=True)
class BindingNegativeConfig:
    """Configuration for generating non-MS MHC binding assay negatives."""

    proteome_random_per_pos: float = 0.5
    uniform_random_per_pos: float = 0.5
    pocket_scrambled_per_strong_binder: float = 0.5
    distant_mhc_per_strong_binder: float = 0.25
    strong_binder_nm_cutoff: float = 500.0
    affinity_min_nm: float = 20000.0
    affinity_max_nm: float = 50000.0
    pocket_scramble_mode: str = "permute_pockets"
    min_distant_pocket_hamming: int = 12
    match_training_aa_distribution: bool = False
    seed: int = 20261201


def generate_binding_negatives(
    measured_rows: Sequence[Observation],
    *,
    proteome_index: Any | None = None,
    blocked: Callable[[str], bool] | None = None,
    config: BindingNegativeConfig | None = None,
    epoch: int = 0,
) -> tuple[list[Observation], dict[str, int]]:
    """Generate resampled non-MS binding negatives for one training epoch."""
    cfg = config or BindingNegativeConfig()
    is_blocked = blocked or (lambda _: False)
    rng = random.Random(
        hashlib.sha256(f"{cfg.seed}/binding_neg/epoch={epoch}".encode("utf-8")).digest()
    )

    known_peps: set[str] = {r.peptide.upper() for r in measured_rows if r.peptide}
    eligible: list[Observation] = [
        r
        for r in measured_rows
        if r.split == "train"
        and r.endpoint in ("ic50", "kd", "ec50", "qualitative_binding")
        and len(r.mhc) == 1
        and r.value is not None
    ]
    if not eligible:
        return [], {"eligible_rows": 0}

    all_mhcs = [r.mhc[0] for r in eligible]
    empirical_pockets = build_empirical_pocket_distributions(all_mhcs)
    unique_mhcs_by_class: dict[str, list[MHCInput]] = defaultdict(list)
    seen_m: set[tuple[str, str, str]] = set()
    for m in all_mhcs:
        cls = _mhc_class_of(m)
        mk = (cls, m.groove1, m.groove2)
        if mk not in seen_m:
            seen_m.add(mk)
            unique_mhcs_by_class[cls].append(m)

    aa_chars, aa_weights = (
        compute_aa_weights([r.peptide for r in eligible])
        if cfg.match_training_aa_distribution
        else (AA20, [1.0 / len(AA20)] * len(AA20))
    )

    def _draw_count(rate: float) -> int:
        whole = int(rate)
        frac = rate - whole
        return whole + (1 if rng.random() < frac else 0)

    def _is_strong_binder(r: Observation) -> bool:
        if r.endpoint == "qualitative_binding":
            return r.value == 1.0 and r.qualifier == "="
        return (
            r.value is not None
            and r.qualifier in ("=", "<", "<=")
            and float(r.value) <= cfg.strong_binder_nm_cutoff
        )

    def _make_neg_obs(
        ref: Observation,
        *,
        peptide: str,
        mhc: MHCInput,
        method: str,
        idx: int,
    ) -> Observation:
        if ref.endpoint == "qualitative_binding":
            val, unit, qual = 0.0, "binary", "="
            assay_method: AssayMethod | None = None
        else:
            val = round(rng.uniform(cfg.affinity_min_nm, cfg.affinity_max_nm), 2)
            unit, qual, assay_method = "nM", ">", ref.assay_method
        return Observation(
            observation_id=f"{ref.observation_id}:bneg:{epoch}:{method}:{idx}",
            source=f"{ref.source}:synthetic_binding_neg",
            split="train",
            group_id=ref.group_id or f"bneg:{ref.source}",
            endpoint=ref.endpoint,
            peptide=peptide,
            mhc=(mhc,),
            value=val,
            unit=unit,
            qualifier=qual,
            assay_method=assay_method,
            context=Context(),
            provenance={
                "synthetic": True,
                "binding_negative_method": method,
                "parent_observation_id": ref.observation_id,
                "epoch": epoch,
            },
        )

    out: list[Observation] = []
    counts: Counter[str] = Counter(eligible_rows=len(eligible))
    emitted_peps: set[str] = set(known_peps)

    for row in eligible:
        mhc = row.mhc[0]
        cls = _mhc_class_of(mhc)
        lengths = CLASS_II_RANDOM_LENGTHS if cls == "II" else CLASS_I_RANDOM_LENGTHS
        species = str(row.provenance.get("mhc_species") or "Homo sapiens")

        if proteome_index is not None and cfg.proteome_random_per_pos > 0:
            for k in range(_draw_count(cfg.proteome_random_per_pos)):
                L = lengths[rng.randrange(len(lengths))]
                samp = proteome_index.sample_cross_protein(
                    proteome_id=species,
                    exclude_protein_id=None,
                    length=L,
                    seen=emitted_peps,
                    observed=known_peps,
                    blocked=is_blocked,
                    rng=rng,
                    masked_flanks=True,
                    method_name="proteome_random_peptide",
                    causal_route="binding_negative",
                )
                if samp is not None:
                    out.append(
                        _make_neg_obs(
                            row,
                            peptide=samp.peptide,
                            mhc=mhc,
                            method="proteome_random_peptide",
                            idx=k,
                        )
                    )
                    counts["proteome_random_peptide"] += 1

        if cfg.uniform_random_per_pos > 0:
            method_b2 = (
                "aa_dist_random_peptide"
                if cfg.match_training_aa_distribution
                else "uniform_random_peptide"
            )
            for k in range(_draw_count(cfg.uniform_random_per_pos)):
                L = lengths[rng.randrange(len(lengths))]
                for _ in range(16):
                    pep = "".join(rng.choices(aa_chars, weights=aa_weights, k=L))
                    if pep not in emitted_peps and not is_blocked(pep):
                        emitted_peps.add(pep)
                        out.append(
                            _make_neg_obs(row, peptide=pep, mhc=mhc, method=method_b2, idx=k)
                        )
                        counts[method_b2] += 1
                        break

        if not _is_strong_binder(row):
            continue

        if cfg.pocket_scrambled_per_strong_binder > 0:
            for k in range(_draw_count(cfg.pocket_scrambled_per_strong_binder)):
                scr_mhc = scramble_mhc_pockets(
                    mhc,
                    rng,
                    mode=cfg.pocket_scramble_mode,
                    empirical_slot_aas=empirical_pockets,
                )
                out.append(
                    _make_neg_obs(
                        row,
                        peptide=row.peptide,
                        mhc=scr_mhc,
                        method="pocket_scrambled_mhc",
                        idx=k,
                    )
                )
                counts["pocket_scrambled_mhc"] += 1

        if cfg.distant_mhc_per_strong_binder > 0 and len(unique_mhcs_by_class[cls]) > 1:
            pool_m = unique_mhcs_by_class[cls]
            for k in range(_draw_count(cfg.distant_mhc_per_strong_binder)):
                best_other: MHCInput | None = None
                best_dist = -1
                for cand_m in rng.sample(pool_m, min(len(pool_m), 16)):
                    if cand_m.groove1 == mhc.groove1 and cand_m.groove2 == mhc.groove2:
                        continue
                    d = pocket_hamming_distance(mhc, cand_m)
                    if d > best_dist:
                        best_dist = d
                        best_other = cand_m
                if best_other is not None and best_dist >= cfg.min_distant_pocket_hamming:
                    out.append(
                        _make_neg_obs(
                            row,
                            peptide=row.peptide,
                            mhc=best_other,
                            method="distant_mhc_mismatch",
                            idx=k,
                        )
                    )
                    counts["distant_mhc_mismatch"] += 1

    return out, dict(counts)


# =============================================================================
# 2. Cross-Class MHC Swap Negatives (Class I / CD8+ <-> Class II / CD4+)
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
    skip_ambiguous_length_for_binding_elution: bool = True
    ambiguous_length_range: tuple[int, int] = (11, 13)
    tcell_require_concordant_coreceptor: bool = True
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
    """Generate cross-class MHC swap negatives (Class I/CD8+ -> Class II MHC and vice versa)."""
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
                if (
                    row.endpoint,
                    row.peptide,
                    cand.groove1,
                    cand.groove2,
                ) not in observed_positives:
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
# 3. Causal Cross-Endpoint Negative Generator
# =============================================================================


@dataclass(frozen=True)
class CausalNegativeConfig:
    """Configuration for on-the-fly causal cross-endpoint negatives."""

    enable_quant_nonbinder: bool = True
    quant_min_nm: float = 20000.0
    quant_elution_weight: float = 0.25
    quant_tcell_weight: float = 0.20

    enable_qual_nonbinder: bool = False
    qual_elution_weight: float = 0.20
    qual_ht_cls2_elution_weight: float = 0.10
    qual_tcell_weight: float = 0.10

    enable_unstable_half_life: bool = True
    unstable_max_min: float = 5.0
    unstable_elution_weight: float = 0.15
    unstable_tcell_weight: float = 0.15

    emit_elution: bool = True
    emit_tcell: bool = True
    max_emitted_per_step: int = 96
    schedule: str = "constant"
    min_weight_scale: float = 0.20


class CausalCrossEndpointNegativeGenerator:
    """Batch-level causal negative emitter backed by a train-positive exclusion index."""

    def __init__(
        self,
        train_rows: Iterable[Observation] = (),
        *,
        config: CausalNegativeConfig | None = None,
        excluded_il_keys: set[str] | frozenset[str] | None = None,
        default_tcell_track: TCellTrack | None = None,
        positive_elution_pairs: Iterable[tuple[str, str, str, str]] | None = None,
        positive_tcell_pairs: Iterable[tuple[str, str, str, str]] | None = None,
    ) -> None:
        self.config = config or CausalNegativeConfig()
        self.default_tcell_track = default_tcell_track
        self.positive_elution_pairs: set[tuple[str, str, str, str]] = (
            set(positive_elution_pairs) if positive_elution_pairs is not None else set()
        )
        self.positive_tcell_pairs: set[tuple[str, str, str, str]] = (
            set(positive_tcell_pairs) if positive_tcell_pairs is not None else set()
        )
        self.excluded_il_keys: frozenset[str] = (
            frozenset(excluded_il_keys) if excluded_il_keys is not None else frozenset()
        )
        self.counts: Counter[str] = Counter()
        self._counts_lock = threading.Lock()
        for row in train_rows:
            if row.split != "train" or row.value is None or float(row.value) < 0.5:
                continue
            if row.endpoint == "elution_observation":
                for mhc in row.mhc:
                    self.positive_elution_pairs.add(_pair_key(row.peptide, mhc))
            elif row.endpoint in ("tcell_response", "tcr_response", "tcr_binding"):
                for mhc in row.mhc:
                    self.positive_tcell_pairs.add(_pair_key(row.peptide, mhc))

    def weight_scale(self, step: int | None = None, total_steps: int | None = None) -> float:
        """Schedule multiplier for causal negative loss weights (`constant` or `cosine_decay`)."""
        cfg = self.config
        if cfg.schedule != "cosine_decay" or step is None or not total_steps or total_steps <= 0:
            return 1.0
        progress = min(1.0, max(0.0, float(step) / float(total_steps)))
        floor = min(1.0, max(0.0, float(cfg.min_weight_scale)))
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    def augment_batch(
        self,
        real_rows: Sequence[Observation],
        *,
        supported_endpoints: set[str] | frozenset[str] | None = None,
        step: int | None = None,
        total_steps: int | None = None,
        rng: random.Random | None = None,
        max_emitted_override: int | None = None,
    ) -> tuple[list[Observation], Counter[str]]:
        """Append causally justified virtual negative observations balanced across strata."""
        cfg = self.config
        emitted: list[Observation] = []
        step_counts: Counter[str] = Counter()
        sched_scale = self.weight_scale(step=step, total_steps=total_steps)
        eff_cap = (
            int(max_emitted_override)
            if max_emitted_override is not None
            else int(cfg.max_emitted_per_step)
        )
        if sched_scale <= 0.0:
            return list(real_rows), step_counts

        allow_elut = cfg.emit_elution and (
            supported_endpoints is None or "elution_observation" in supported_endpoints
        )
        allow_tc = cfg.emit_tcell and (
            supported_endpoints is None or "tcell_response" in supported_endpoints
        )
        if not (allow_elut or allow_tc) or eff_cap <= 0:
            return list(real_rows), step_counts

        strata: dict[str, list[tuple[Observation, MHCInput, str, str, float, float]]] = {
            "class1_quant": [],
            "class2_quant": [],
            "unstable_hl": [],
            "class1_qual": [],
            "class2_qual": [],
        }

        for row in real_rows:
            if row.split != "train" or row.value is None or len(row.mhc) != 1:
                continue
            if (row.provenance or {}).get("synthetic"):
                continue

            mhc = row.mhc[0]
            cls_k = str(mhc.class_override or mhc.mhc_class or "I").upper()
            if cls_k not in ("I", "II"):
                continue
            val = float(row.value)
            qual = str(row.qualifier or "=")

            rule_tag: str | None = None
            stratum_k: str | None = None
            w_elut = 0.0
            w_tc = 0.0

            if (
                cfg.enable_quant_nonbinder
                and row.endpoint in _QUANT_BINDING_ENDPOINTS
                and qual in ("=", ">", ">=")
                and val >= cfg.quant_min_nm
            ):
                rule_tag = "c1a_quant_nonbinder"
                stratum_k = "class1_quant" if cls_k == "I" else "class2_quant"
                w_elut = cfg.quant_elution_weight
                w_tc = cfg.quant_tcell_weight
            elif (
                cfg.enable_qual_nonbinder
                and row.endpoint == "qualitative_binding"
                and qual == "="
                and val < 0.5
            ):
                rule_tag = "c1b_qual_nonbinder"
                stratum_k = "class1_qual" if cls_k == "I" else "class2_qual"
                is_ht_c2 = cls_k == "II" and (
                    "ht_multiplex" in str(row.source or "").lower()
                    or "ht_multiplex" in str((row.provenance or {}).get("sub_cohort", "")).lower()
                )
                w_elut = cfg.qual_ht_cls2_elution_weight if is_ht_c2 else cfg.qual_elution_weight
                w_tc = cfg.qual_tcell_weight
            elif (
                cfg.enable_unstable_half_life
                and row.endpoint == "half_life"
                and cls_k == "I"
                and qual in ("=", "<", "<=")
                and 0.0 < val <= cfg.unstable_max_min
            ):
                rule_tag = "c2_unstable_hl"
                stratum_k = "unstable_hl"
                w_elut = cfg.unstable_elution_weight
                w_tc = cfg.unstable_tcell_weight

            if rule_tag is None or stratum_k is None:
                continue
            strata[stratum_k].append((row, mhc, cls_k, rule_tag, w_elut, w_tc))

        active_lists = [lst for lst in strata.values() if lst]
        if not active_lists:
            return list(real_rows), step_counts

        if rng is not None:
            for lst in active_lists:
                rng.shuffle(lst)
            rng.shuffle(active_lists)

        interleaved: list[tuple[Observation, MHCInput, str, str, float, float]] = []
        max_len = max(len(lst) for lst in active_lists)
        for pos in range(max_len):
            for lst in active_lists:
                if pos < len(lst):
                    interleaved.append(lst[pos])

        seen_batch: set[tuple[str, tuple[str, str, str, str]]] = set()

        for row, mhc, row_cls, rule_tag, w_elut, w_tc in interleaved:
            if len(emitted) >= eff_cap:
                break

            pkey = _pair_key(row.peptide, mhc)
            pep_il = pkey[0]

            if (
                allow_elut
                and w_elut > 0.0
                and len(emitted) < eff_cap
                and pep_il not in self.excluded_il_keys
                and pkey not in self.positive_elution_pairs
                and ("elution_observation", pkey) not in seen_batch
            ):
                seen_batch.add(("elution_observation", pkey))
                emitted.append(
                    Observation(
                        observation_id=f"cneg_elut:{row.observation_id}",
                        source=f"{row.source}:causal_neg",
                        endpoint="elution_observation",
                        peptide=row.peptide,
                        mhc=(mhc,),
                        value=0.0,
                        unit="binary",
                        qualifier="=",
                        split="train",
                        context=Context(),
                        provenance={
                            "synthetic": True,
                            "causal_neg": f"{rule_tag}_to_elution",
                            "parent_observation_id": row.observation_id,
                            "loss_weight": float(w_elut * sched_scale),
                        },
                    )
                )
                step_counts[f"{rule_tag}:elution"] += 1

            if (
                allow_tc
                and w_tc > 0.0
                and len(emitted) < eff_cap
                and pkey not in self.positive_tcell_pairs
                and ("tcell_response", pkey) not in seen_batch
            ):
                seen_batch.add(("tcell_response", pkey))
                emitted.append(
                    Observation(
                        observation_id=f"cneg_tc:{row.observation_id}",
                        source=f"{row.source}:causal_neg",
                        endpoint="tcell_response",
                        peptide=row.peptide,
                        mhc=(mhc,),
                        value=0.0,
                        unit="binary",
                        qualifier="=",
                        split="train",
                        context=Context(coreceptor="CD8" if row_cls == "I" else "CD4"),
                        tcell_track=self.default_tcell_track,
                        provenance={
                            "synthetic": True,
                            "causal_neg": f"{rule_tag}_to_tcell",
                            "parent_observation_id": row.observation_id,
                            "loss_weight": float(w_tc * sched_scale),
                        },
                    )
                )
                step_counts[f"{rule_tag}:tcell"] += 1

        if step_counts:
            with self._counts_lock:
                self.counts.update(step_counts)
        return [*real_rows, *emitted], step_counts


# =============================================================================
# 4. Scheduled Synthetic Negative Layering
# =============================================================================


def scheduled_synthetic_fraction(
    step: int,
    total_steps: int,
    avg_fraction: float,
    schedule: str = "cosine_decay",
) -> float:
    """Return active synthetic-to-real batch ratio for ``step`` in ``[0, total_steps)``."""
    frac = float(avg_fraction)
    if frac <= 0.0:
        return 0.0
    if schedule == "constant":
        return frac
    if schedule == "cosine_decay":
        hi = frac / 0.70
        lo = hi * 0.20
        progress = min(1.0, max(0.0, step / max(1, int(total_steps))))
        if progress < 0.25:
            return hi
        t = (progress - 0.25) / 0.75
        return lo + 0.5 * (hi - lo) * (1.0 + math.cos(math.pi * t))
    raise ValueError(
        f"unsupported synthetic negative schedule {schedule!r}; expected one of "
        f"{SYNTHETIC_SCHEDULES}"
    )


class SyntheticNegativeLayerer:
    """Self-adapting synthetic negative generator (binding negatives + cross-class swaps)."""

    def __init__(
        self,
        train_rows: Iterable[Observation] = (),
        *,
        mhc_catalog: Iterable[MHCInput] | None = None,
        avg_fraction: float = 0.15,
        schedule: str = "cosine_decay",
        seed: int = 42,
    ) -> None:
        if schedule not in SYNTHETIC_SCHEDULES:
            raise ValueError(
                f"unsupported synthetic negative schedule {schedule!r}; expected one of "
                f"{SYNTHETIC_SCHEDULES}"
            )
        self.avg_fraction = float(avg_fraction)
        self.schedule = str(schedule)
        self.seed = int(seed)
        if mhc_catalog is not None:
            pools: dict[str, list[MHCInput]] = {"I": [], "II": []}
            seen: set[tuple[str, str, str]] = set()
            for m in mhc_catalog:
                cls_k = str(m.class_override or m.mhc_class or "").upper()
                if cls_k not in ("I", "II") or not m.groove1 or not m.groove2:
                    continue
                key = (cls_k, m.groove1, m.groove2)
                if key not in seen:
                    seen.add(key)
                    pools[cls_k].append(m)
            self.mhc_pools = pools
        else:
            self.mhc_pools = collect_mhc_pools_by_class(list(train_rows))
        self.counts: Counter[str] = Counter()
        self._counts_lock = threading.Lock()

    def augment_batch(
        self,
        real_rows: Sequence[Observation],
        *,
        step: int,
        total_steps: int,
        rng: random.Random,
    ) -> tuple[list[Observation], Counter[str]]:
        """Return ``[*real_rows, *synth_rows]`` and per-kind counts for this step."""
        step_counts: Counter[str] = Counter()
        if not real_rows or self.avg_fraction <= 0.0:
            return list(real_rows), step_counts

        active_frac = scheduled_synthetic_fraction(
            step, total_steps, self.avg_fraction, self.schedule
        )
        n_budget = int(round(len(real_rows) * active_frac))
        if n_budget <= 0:
            return list(real_rows), step_counts

        binding_rows = [r for r in real_rows if r.endpoint in _QUANT_BINDING_ENDPOINTS]
        has_both_classes = bool(self.mhc_pools.get("I")) and bool(self.mhc_pools.get("II"))

        families: list[str] = []
        if binding_rows:
            families.append("binding")
        if has_both_classes:
            families.append("cross_class_swap")
        if not families:
            return list(real_rows), step_counts

        base_quota = n_budget // len(families)
        rem = n_budget - base_quota * len(families)
        quotas = {fam: base_quota + (1 if idx < rem else 0) for idx, fam in enumerate(families)}

        synth_rows: list[Observation] = []

        if quotas.get("binding", 0) > 0:
            q_bind = quotas["binding"]
            b_rand, _ = generate_binding_negatives(
                binding_rows,
                config=BindingNegativeConfig(
                    proteome_random_per_pos=0.0,
                    uniform_random_per_pos=1.0,
                    pocket_scrambled_per_strong_binder=0.0,
                    distant_mhc_per_strong_binder=0.0,
                    match_training_aa_distribution=True,
                    seed=self.seed + 101,
                ),
                epoch=step,
            )
            b_scram, _ = generate_binding_negatives(
                binding_rows,
                config=BindingNegativeConfig(
                    proteome_random_per_pos=0.0,
                    uniform_random_per_pos=0.0,
                    pocket_scrambled_per_strong_binder=1.0,
                    distant_mhc_per_strong_binder=0.0,
                    pocket_scramble_mode="empirical_column",
                    seed=self.seed + 202,
                ),
                epoch=step,
            )
            rng.shuffle(b_rand)
            rng.shuffle(b_scram)
            n_scram = min(len(b_scram), q_bind // 2)
            n_rand = min(len(b_rand), q_bind - n_scram)
            synth_rows.extend(b_rand[:n_rand] + b_scram[:n_scram])
            step_counts["binding_random"] += n_rand
            step_counts["binding_pocket_scrambled"] += n_scram

        if quotas.get("cross_class_swap", 0) > 0:
            q_xcls = quotas["cross_class_swap"]
            x_rows, _ = generate_cross_class_mhc_swaps(
                real_rows,
                rng,
                mhc_pool_by_class=self.mhc_pools,
                config=CrossClassSwapConfig(swaps_per_positive=1),
                epoch=step,
            )
            rng.shuffle(x_rows)
            chosen_x = x_rows[:q_xcls]
            synth_rows.extend(chosen_x)
            step_counts["cross_class_mhc_swap"] += len(chosen_x)

        if step_counts:
            with self._counts_lock:
                self.counts.update(step_counts)
        return [*real_rows, *synth_rows], step_counts


__all__ = [
    "AA20",
    "BindingNegativeConfig",
    "CLASS_I_RANDOM_LENGTHS",
    "CLASS_II_RANDOM_LENGTHS",
    "CausalCrossEndpointNegativeGenerator",
    "CausalNegativeConfig",
    "CrossClassSwapConfig",
    "SYNTHETIC_SCHEDULES",
    "SyntheticNegativeLayerer",
    "build_empirical_pocket_distributions",
    "collect_mhc_pools_by_class",
    "compute_aa_weights",
    "generate_binding_negatives",
    "generate_cross_class_mhc_swaps",
    "pocket_hamming_distance",
    "pocket_signature",
    "scheduled_synthetic_fraction",
    "scramble_mhc_pockets",
]
