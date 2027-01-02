"""Aggregate checks for held-out observation identities. Does not return individual rows."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Set
from dataclasses import dataclass

PairKey = tuple[str, str, str]


@dataclass(frozen=True)
class PanelCounts:
    observations: int
    unresolved: int
    overlapping: int
    remaining: int
    remaining_pairs: int

    def remaining_bounds(self, sampled: int) -> tuple[int, int]:
        """Bound retained observations for an archived subset with no saved row IDs."""
        if not 0 <= sampled <= self.observations:
            raise ValueError("Sample size outside the parent cohort")
        return max(0, sampled - self.overlapping - self.unresolved), min(sampled, self.remaining)

    def verified(self, *, exhaustive: bool, minimum: int) -> bool:
        """Require a complete audit of the same observations that produced the score."""
        return (
            exhaustive is True
            and self.unresolved == 0
            and self.overlapping == 0
            and self.observations == self.remaining
            and self.remaining >= minimum
        )


def audit_membership(
    observations: Iterable[Collection[PairKey]],
    training: Set[PairKey],
    *,
    unresolved_peptides: Set[str] = frozenset(),
) -> PanelCounts:
    """Count one observation per row and reject a bag if any candidate pair recurs."""
    n = unresolved = overlap = 0
    remaining_pairs: set[PairKey] = set()
    for candidates in observations:
        n += 1
        if any(key in training for key in candidates):
            overlap += 1
        elif not candidates or any(
            not all(key) or key[0] in unresolved_peptides for key in candidates
        ):
            unresolved += 1
        else:
            remaining_pairs.update(candidates)
    return PanelCounts(n, unresolved, overlap, n - unresolved - overlap, len(remaining_pairs))
