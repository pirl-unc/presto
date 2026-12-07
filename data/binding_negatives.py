"""Non-MS negative generators for MHC binding assays (random peptides & pocket-scrambled MHC).

Provides four complementary synthetic negative priors for purified binding supervision
(``ic50``, ``kd``, ``ec50``, ``qualitative_binding``), designed to be resampled per epoch
and supervised with **right-censored** ``qualifier=">"`` (``20,000–50,000 nM``) or binary
``0.0`` so they establish a clean non-binder floor without distorting calibrated affinity
regression slopes:

  - **B1 ``proteome_random_peptide``:** Random peptides from the same-species proteome
    paired with real MHC alleles (MHCflurry-style background non-binders).
  - **B2 ``uniform_random_peptide`` / ``aa_dist_random_peptide``:** Random peptides drawn
    from uniform 20-AA (or empirical training AA frequencies, matching MHCflurry 2.0) paired
    with real MHC alleles.
  - **B3 ``pocket_scrambled_mhc``:** Real measured strong-binding peptides paired with an
    **IMGT pocket-only scrambled MHC groove** — leaves 100% of conserved α-helix/β-sheet
    framework residues untouched (so ``models/imgt_groove.py`` structural alignment remains
    intact) while permuting or empirically resampling ONLY the 34 Class I / 34 Class II
    peptide-contacting pocket slots. Forces genuine peptide–MHC pocket complementarity
    rather than memorizing universally "popular" peptides.
  - **B4 ``distant_mhc_mismatch``:** Real measured strong-binding peptides paired with a
    low-pocket-identity real MHC allele of the same class (stays 100% on the real MHC
    manifold).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import random
from typing import Callable, Mapping, Sequence

from .assay_measurement import AssayMethod
from .hitlist_binding_expansion import AA_SET
from .modular import Context, MHCInput, Observation
from .multi_prior_negatives import ProteomeSamplingIndex
from ..models.imgt_groove import (
    _align_groove_cached,
    canonical_class_pocket_slot_indices,
)

AA20 = "ACDEFGHIKLMNPQRSTVWY"
CLASS_I_RANDOM_LENGTHS: tuple[int, ...] = (8, 9, 10, 11, 12, 13, 14, 15)
CLASS_II_RANDOM_LENGTHS: tuple[int, ...] = (11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21)


def _pocket_positions_in_grooves(
    mhc: MHCInput,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Return ``([(idx_in_g1, slot), ...], [(idx_in_g2, slot), ...])`` for 3D pocket slots."""
    cls = "II" if str(mhc.class_override or mhc.mhc_class or "I").upper() == "II" else "I"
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
        cls = "II" if str(mhc.class_override or mhc.mhc_class or "I").upper() == "II" else "I"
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
    """Scramble ONLY the 3D IMGT peptide-contacting pocket slots, preserving framework motifs.

    Modes:
      - ``"permute_pockets"``: randomly permute the allele's pocket residues across its
        pocket positions (preserves groove AA composition while destroying pocket geometry).
      - ``"empirical_column"``: independently resample each pocket slot from the empirical
        amino-acid distribution observed at that slot across real MHC alleles of the same class.
      - ``"uniform_pockets"``: resample pocket positions uniformly from the 20 canonical AAs.
    """
    if mode not in ("permute_pockets", "empirical_column", "uniform_pockets"):
        raise ValueError(f"unsupported pocket scramble mode: {mode}")
    cls = "II" if str(mhc.class_override or mhc.mhc_class or "I").upper() == "II" else "I"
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
    """Compute canonical 20-AA sampling distribution from training peptides (MHCflurry-style)."""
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
    proteome_index: ProteomeSamplingIndex | None = None,
    blocked: Callable[[str], bool] | None = None,
    config: BindingNegativeConfig | None = None,
    epoch: int = 0,
) -> tuple[list[Observation], dict[str, int]]:
    """Generate resampled non-MS binding negatives for one training epoch.

    Emits right-censored ``qualifier=">"`` ``ic50``/``kd``/``ec50`` rows (``20,000–50,000 nM``)
    or ``value=0.0`` ``qualitative_binding`` rows. Excludes every peptide present in
    ``measured_rows`` and every protected peptide in ``blocked``.
    """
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
        cls = "II" if str(m.class_override or m.mhc_class or "I").upper() == "II" else "I"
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
            val = 0.0
            unit = "binary"
            qual = "="
            assay_method: AssayMethod | None = None
        else:
            val = round(rng.uniform(cfg.affinity_min_nm, cfg.affinity_max_nm), 2)
            unit = "nM"
            qual = ">"
            assay_method = ref.assay_method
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
        cls = "II" if str(mhc.class_override or mhc.mhc_class or "I").upper() == "II" else "I"
        lengths = CLASS_II_RANDOM_LENGTHS if cls == "II" else CLASS_I_RANDOM_LENGTHS
        species = str(row.provenance.get("mhc_species") or "Homo sapiens")

        # B1: Same-species proteome random peptides + real MHC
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

        # B2: Uniform / AA-distribution random peptides + real MHC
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

        # B3: Real strong-binding peptide + IMGT pocket-only scrambled MHC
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

        # B4: Real strong-binding peptide + distant real MHC allele (same class)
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
