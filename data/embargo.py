"""Leakage-prevention embargo indices (exact, 8-mer substring, and Hamming-1)."""

from __future__ import annotations

from collections import defaultdict

from .modular import _AA_SET


class ProtectedIdentityIndex:
    """Exact, 8-mer substring, and equal-length Hamming-1 embargo index."""

    def __init__(self, peptides: set[str]):
        self.exact: set[str] = set()
        self.eightmers: set[str] = set()
        self._halves: dict[tuple[int, int, str], set[str]] = defaultdict(set)
        self._reason_cache: dict[str, str | None] = {}
        self._reason_cache_max = 500_000
        for raw in peptides:
            s = raw.strip().upper()
            if not s or not (set(s) <= _AA_SET):
                continue
            self.exact.add(s)
            n = len(s)
            if n >= 8:
                for i in range(n - 7):
                    self.eightmers.add(s[i : i + 8])
            midpoint = n // 2
            self._halves[(n, 0, s[:midpoint])].add(s)
            self._halves[(n, 1, s[midpoint:])].add(s)

    def reason(self, peptide: str) -> str | None:
        """Return embargo collision reason ('exact', 'shared8mer', 'hamming1') or None."""
        s = peptide.strip().upper()
        if s in self._reason_cache:
            return self._reason_cache[s]
        res: str | None = None
        if s in self.exact:
            res = "exact"
        else:
            n = len(s)
            if n >= 8:
                for i in range(n - 7):
                    if s[i : i + 8] in self.eightmers:
                        res = "shared8mer"
                        break
            if res is None:
                midpoint = n // 2
                for side, part in ((0, s[:midpoint]), (1, s[midpoint:])):
                    for other in self._halves.get((n, side, part), ()):
                        if sum(a != b for a, b in zip(s, other, strict=True)) <= 1:
                            res = "hamming1"
                            break
                    if res is not None:
                        break
        if len(self._reason_cache) >= self._reason_cache_max:
            self._reason_cache.clear()
        self._reason_cache[s] = res
        return res

    def is_protected(self, peptide: str) -> bool:
        return self.reason(peptide) is not None


class ClassSeparatedProtectedIndex:
    """Strict within-class anti-leakage index (zero Class I <-> Class II cross-blocking)."""

    def __init__(
        self,
        *,
        cls1_peptides: set[str],
        cls2_peptides: set[str],
        exclude_pmids_cls1: set[str] | None = None,
        exclude_pmids_cls2: set[str] | None = None,
    ) -> None:
        self.cls1 = ProtectedIdentityIndex(cls1_peptides)
        self.cls2 = ProtectedIdentityIndex(cls2_peptides)
        self.exclude_pmids_cls1 = frozenset(exclude_pmids_cls1 or ())
        self.exclude_pmids_cls2 = frozenset(exclude_pmids_cls2 or ())
        self.exact = self.cls1.exact | self.cls2.exact
        self.eightmers = self.cls1.eightmers | self.cls2.eightmers

    def is_protected(self, peptide: str, mhc_class: str = "", pmid: str = "") -> bool:
        cls = mhc_class.strip().upper()
        if cls == "I":
            if pmid and pmid in self.exclude_pmids_cls1:
                return True
            return self.cls1.is_protected(peptide)
        if cls == "II":
            if pmid and pmid in self.exclude_pmids_cls2:
                return True
            return self.cls2.is_protected(peptide)
        if pmid and (pmid in self.exclude_pmids_cls1 or pmid in self.exclude_pmids_cls2):
            return True
        return self.cls1.is_protected(peptide) or self.cls2.is_protected(peptide)


__all__ = ["ClassSeparatedProtectedIndex", "ProtectedIdentityIndex"]
