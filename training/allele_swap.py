"""Cross-allele swap binding contrast — the exact mathematical dual of PairPool.

- PairPool (same allele, affinity-matched pos vs same-protein neg, binding detached)
  isolates **pure processing** (Binding ⊥ Processing).
- AlleleSwapPool (different allele's real MS-eluted peptide scored on the anchor MHC
  through pure `pmhc_binding` / `ic50` with ZERO processing, ZERO flanks, ZERO MS bias)
  isolates **pure allele-specific binding** (Processing ⊥ Binding) for BOTH Class I
  and Class II.

Because every negative peptide is a real MS-eluted training ligand from a disjoint MHC
allele of the same class, neither antigen processing nor MS detectability can act as a
shortcut; the shift-invariant InfoNCE loss sharpens 9-mer pocket motifs directly inside
the calibrated affinity head without shifting absolute `log10(nM)` intercepts.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
import random
import threading
from typing import Any

import torch
from torch.nn import functional as F

from ..data.modular import MHCInput, Observation
from ..data.ms_equivalence import il_key

_AA20 = frozenset("ACDEFGHIKLMNPQRSTVWY")


def _valid_peptide(peptide: str, mhc_class: str) -> bool:
    if not peptide:
        return False
    min_len = 9 if mhc_class == "II" else 8
    if len(peptide) < min_len:
        return False
    return all(ch in _AA20 for ch in peptide)


def _groove_key(mhc: MHCInput, mhc_class: str) -> tuple[str, str, str]:
    return (mhc_class, mhc.groove1, mhc.groove2)


@lru_cache(maxsize=65536)
def _chain_identity(a: str, b: str) -> float:
    """Fast positional sequence identity between two single groove chains in ``[0, 1]``."""
    n = max(len(a), len(b), 1)
    matches = sum(1 for ca, cb in zip(a, b) if ca == cb)
    return float(matches) / float(n)


@lru_cache(maxsize=65536)
def _groove_identity(g1a: str, g2a: str, g1b: str, g2b: str) -> float:
    """Fast positional sequence identity between two MHC groove pairs in ``[0, 1]``."""
    s_a = g1a + "|" + g2a
    s_b = g1b + "|" + g2b
    n = max(len(s_a), len(s_b), 1)
    matches = sum(1 for a, b in zip(s_a, s_b) if a == b)
    return float(matches) / float(n)


@dataclass(frozen=True)
class AlleleSwapGroup:
    mhc_class: str
    mhc: MHCInput
    positive_peptide: str
    negative_peptides: tuple[str, ...]


class AlleleSwapPool:
    """Allele-balanced per-class reservoir of monoallelic MS elution training positives (#229).

    Prevents two failure modes of a naive flat ring buffer:
      1. **Full-corpus false-negative exclusion:** Checks candidate swap negatives against
         the full-corpus ``positive_elution_pairs`` index ``(il_key(pep), cls, g1, g2)``
         (not merely the recent buffer window), eliminating false-negative contrasts on
         promiscuous Class II ligands.
      2. **Per-allele balanced reservoir:** Caps each allele at ``max_per_allele`` and
         evicts from the most over-represented allele when hitting ``max_buffer_per_class``,
         so high-volume human mega-alleles cannot flush rare DP/DQ/non-human alleles.
    """

    def __init__(
        self,
        max_buffer_per_class: int = 512,
        *,
        max_per_allele: int = 32,
        positive_elution_pairs: Iterable[tuple[str, str, str, str]] | None = None,
    ):
        if max_buffer_per_class < 8:
            raise ValueError("max_buffer_per_class must be >= 8")
        self.max_buffer_per_class = int(max_buffer_per_class)
        self.max_per_allele = max(2, int(max_per_allele))
        self._positive_elution_pairs: frozenset[tuple[str, str, str, str]] = (
            frozenset(positive_elution_pairs) if positive_elution_pairs is not None else frozenset()
        )
        self._by_allele: dict[
            str, dict[tuple[str, str, str], deque[tuple[str, MHCInput, tuple[str, str, str]]]]
        ] = {"I": {}, "II": {}}
        self._counts: dict[str, int] = {"I": 0, "II": 0}
        self._lock = threading.Lock()

    def _evict_one(self, mhc_class: str) -> None:
        alleles = self._by_allele[mhc_class]
        if not alleles:
            return
        # Evict oldest item from the largest allele bucket so rare alleles stay retained!
        biggest_key = max(alleles, key=lambda k: len(alleles[k]))
        dq = alleles[biggest_key]
        if dq:
            dq.popleft()
            self._counts[mhc_class] = max(0, self._counts[mhc_class] - 1)
            if not dq:
                del alleles[biggest_key]

    def _snapshot(self, mhc_class: str) -> list[tuple[str, MHCInput, tuple[str, str, str]]]:
        out: list[tuple[str, MHCInput, tuple[str, str, str]]] = []
        for dq in self._by_allele[mhc_class].values():
            out.extend(dq)
        return out

    def observe_batch(
        self, rows: Sequence[Observation]
    ) -> list[tuple[str, str, MHCInput, tuple[str, str, str]]]:
        """Record monoallelic MS elution training positives and return batch anchors."""
        batch_anchors: list[tuple[str, str, MHCInput, tuple[str, str, str]]] = []
        for row in rows:
            if row.endpoint != "elution_observation" or row.value != 1.0:
                continue
            if row.split not in ("train", ""):
                continue
            if len(row.mhc) != 1:
                continue
            mhc = row.mhc[0]
            mhc_class = mhc.class_override or mhc.mhc_class
            if mhc_class not in ("I", "II"):
                continue
            if not mhc.groove1 or not mhc.groove2:
                continue
            pep = row.peptide.upper()
            if not _valid_peptide(pep, mhc_class):
                continue
            gkey = _groove_key(mhc, mhc_class)
            entry = (pep, mhc, gkey)
            alleles = self._by_allele[mhc_class]
            dq = alleles.get(gkey)
            if dq is None:
                dq = deque(maxlen=self.max_per_allele)
                alleles[gkey] = dq
            was_full = len(dq) >= self.max_per_allele
            dq.append(entry)
            if not was_full:
                self._counts[mhc_class] += 1
                while self._counts[mhc_class] > self.max_buffer_per_class:
                    self._evict_one(mhc_class)
            batch_anchors.append((mhc_class, pep, mhc, gkey))
        return batch_anchors

    def sample_groups(
        self,
        rows: Sequence[Observation],
        rng: random.Random,
        *,
        anchors_per_class: int = 12,
        negatives_per_anchor: int = 16,
        match_length: bool = True,
        max_len_delta: int = 1,
        max_groove_identity: float = 0.85,
    ) -> list[AlleleSwapGroup]:
        """Update buffer from batch rows and draw length- & dissimilarity-matched contrasts."""
        with self._lock:
            batch_anchors = self.observe_batch(rows)
            bufs_snap = {"I": self._snapshot("I"), "II": self._snapshot("II")}
        by_cls_anchors: dict[str, list[tuple[str, MHCInput, tuple[str, str, str]]]] = {
            "I": [],
            "II": [],
        }
        seen_anchor: set[tuple[str, tuple[str, str, str]]] = set()
        for mhc_class, pep, mhc, gkey in batch_anchors:
            ak = (pep, gkey)
            if ak not in seen_anchor:
                seen_anchor.add(ak)
                by_cls_anchors[mhc_class].append((pep, mhc, gkey))

        groups: list[AlleleSwapGroup] = []
        for mhc_class in ("I", "II"):
            buf = bufs_snap[mhc_class]
            if len(buf) < 2:
                continue
            known_on_allele: dict[tuple[str, str, str], set[str]] = {}
            for b_pep, _, b_gkey in buf:
                known_on_allele.setdefault(b_gkey, set()).add(b_pep)
            if len(known_on_allele) < 2:
                continue

            anchors = list(by_cls_anchors[mhc_class])
            if len(anchors) < anchors_per_class:
                # Top up from buffer so both Class I and Class II stay active every step
                extra = [e for e in buf if (e[0], e[2]) not in seen_anchor]
                rng.shuffle(extra)
                anchors.extend(extra[: anchors_per_class - len(anchors)])
            if len(anchors) > anchors_per_class:
                rng.shuffle(anchors)
                anchors = anchors[:anchors_per_class]

            for pep_i, mhc_i, gkey_i in anchors:
                forbidden = known_on_allele.get(gkey_i, set())
                lp_i = len(pep_i)
                # Tiered negative selection:
                # - Class I: exact/near-same length AND combined groove identity < cap.
                # - Class II: invariant HLA-DRA inflates combined identity across DRB1
                #   alleles to ~0.91, previously excluding DRB1-vs-DRB1 contrasts! Use
                #   min(id_g1, id_g2) < 0.94 and reserve half of Class II negatives for
                #   same-locus (shared alpha, distinct beta) contrasts.
                tier_same_locus_exact: set[str] = set()
                tier_same_locus_near: set[str] = set()
                tier_exact_dissim: set[str] = set()
                tier_near_dissim: set[str] = set()
                tier_near_any: set[str] = set()
                tier_any: set[str] = set()
                for b_pep, _, b_gkey in buf:
                    if b_gkey == gkey_i or b_pep == pep_i or b_pep in forbidden:
                        continue
                    if (
                        self._positive_elution_pairs
                        and (il_key(b_pep), gkey_i[0], gkey_i[1], gkey_i[2])
                        in self._positive_elution_pairs
                    ):
                        continue
                    dl = abs(len(b_pep) - lp_i)
                    if mhc_class == "II":
                        id1 = _chain_identity(gkey_i[1], b_gkey[1])
                        id2 = _chain_identity(gkey_i[2], b_gkey[2])
                        dissim = min(id1, id2) < 0.94
                        same_locus = (id1 >= 0.96 and id2 < 0.96) or (id2 >= 0.96 and id1 < 0.96)
                    else:
                        dissim = (
                            _groove_identity(gkey_i[1], gkey_i[2], b_gkey[1], b_gkey[2])
                            < max_groove_identity
                        )
                        same_locus = False
                    if match_length:
                        if same_locus and dissim and dl == 0:
                            tier_same_locus_exact.add(b_pep)
                        elif same_locus and dissim and dl <= max_len_delta:
                            tier_same_locus_near.add(b_pep)
                        elif dl == 0 and dissim:
                            tier_exact_dissim.add(b_pep)
                        elif dl <= max_len_delta and dissim:
                            tier_near_dissim.add(b_pep)
                        elif dl <= max_len_delta:
                            tier_near_any.add(b_pep)
                        else:
                            tier_any.add(b_pep)
                    else:
                        if same_locus and dissim:
                            tier_same_locus_exact.add(b_pep)
                        elif dissim:
                            tier_exact_dissim.add(b_pep)
                        else:
                            tier_any.add(b_pep)

                chosen: list[str] = []
                if mhc_class == "II":
                    sl_cap = max(1, negatives_per_anchor // 2)
                    for tier in (tier_same_locus_exact, tier_same_locus_near):
                        if not tier or len(chosen) >= sl_cap:
                            continue
                        pool_t = list(tier - set(chosen))
                        need = sl_cap - len(chosen)
                        chosen.extend(rng.sample(pool_t, need) if len(pool_t) > need else pool_t)
                for tier in (
                    tier_exact_dissim,
                    tier_near_dissim,
                    tier_same_locus_exact,
                    tier_same_locus_near,
                    tier_near_any,
                    tier_any,
                ):
                    if not tier or len(chosen) >= negatives_per_anchor:
                        continue
                    pool_t = list(tier - set(chosen))
                    need = negatives_per_anchor - len(chosen)
                    if len(pool_t) > need:
                        chosen.extend(rng.sample(pool_t, need))
                    else:
                        chosen.extend(pool_t)
                if not chosen:
                    continue
                groups.append(
                    AlleleSwapGroup(
                        mhc_class=mhc_class,
                        mhc=mhc_i,
                        positive_peptide=pep_i,
                        negative_peptides=tuple(chosen),
                    )
                )
        return groups


def flatten_allele_swap_pairs(
    groups: Sequence[AlleleSwapGroup],
) -> tuple[list[tuple[str, MHCInput, str]], list[tuple[str, int, int]]]:
    flat_pairs: list[tuple[str, MHCInput, str]] = []
    spans: list[tuple[str, int, int]] = []
    offset = 0
    for grp in groups:
        flat_pairs.append((grp.positive_peptide, grp.mhc, grp.mhc_class))
        for neg_pep in grp.negative_peptides:
            flat_pairs.append((neg_pep, grp.mhc, grp.mhc_class))
        length = 1 + len(grp.negative_peptides)
        spans.append((grp.mhc_class, offset, offset + length))
        offset += length
    return flat_pairs, spans


def allele_swap_loss(
    model,
    groups: Sequence[AlleleSwapGroup],
    *,
    temperature: float = 0.5,
    precomputed_outputs=None,
    defer_sync: bool = False,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Compute class-balanced shift-invariant InfoNCE over pure pMHC binding scores."""
    if not groups:
        return None, {}
    if temperature <= 0:
        raise ValueError("allele_swap temperature must be positive")

    flat_pairs, spans = flatten_allele_swap_pairs(groups)

    # Pure calibrated binding scores (lower = tighter binding, exact 0.0 processing/MS)
    if precomputed_outputs is not None:
        binding_scores = torch.stack([pred.value for pred in precomputed_outputs])
    else:
        binding_scores = model.score_binding_pairs(flat_pairs)
    by_cls_losses: dict[str, list[torch.Tensor]] = {"I": [], "II": []}
    by_cls_acc: dict[str, list[torch.Tensor]] = {"I": [], "II": []}
    zero_target = torch.zeros(1, dtype=torch.long, device=binding_scores.device)

    for mhc_class, start, end in spans:
        logits = (-binding_scores[start:end].float()) / float(temperature)
        by_cls_losses[mhc_class].append(F.cross_entropy(logits.unsqueeze(0), zero_target))
        with torch.no_grad():
            by_cls_acc[mhc_class].append((logits.argmax() == 0).float())

    cls_means: list[torch.Tensor] = []
    stats: dict[str, Any] = {
        "allele_swap_groups": float(len(groups)),
        "allele_swap_queries": float(len(flat_pairs)),
    }
    for mhc_class in ("I", "II"):
        if by_cls_losses[mhc_class]:
            m_loss = torch.stack(by_cls_losses[mhc_class]).mean()
            cls_means.append(m_loss)
            top1_t = torch.stack(by_cls_acc[mhc_class]).mean()
            stats[f"allele_swap_loss_{mhc_class}"] = (
                m_loss.detach() if defer_sync else float(m_loss.detach())
            )
            stats[f"allele_swap_top1_{mhc_class}"] = (
                top1_t.detach() if defer_sync else float(top1_t.detach())
            )
            stats[f"allele_swap_groups_{mhc_class}"] = float(len(by_cls_losses[mhc_class]))
    if not cls_means:
        return None, {}
    total = torch.stack(cls_means).mean()
    stats["allele_swap_loss"] = total.detach() if defer_sync else float(total.detach())
    return total, stats
