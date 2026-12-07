"""Five-tier deterministic MHC allele recovery for leave-no-entry-behind MS ingestion.

Recovers MHC groove bags from Hitlist MS observations in strict provenance order:
  Tier 1: Explicit ``mhc_allele_set`` / ``mhc_restriction`` with heterodimer pairing
          and ``max_alleles=32`` (recovering 13..29-allele bags and Class Ib).
  Tier 2: Previously unread ``host_mhc_types`` and ``serotype`` / ``serotypes`` columns
          (filtered for species & MHC-class agreement).
  Tier 3: Verified endogenous clonal cell-line HLA registry
          (``data/cell_line_hla_registry.json``) plus unambiguous within-``(pmid, cell_line_name)``
          propagation (strictly excluding transfected hosts like C1R/K562/721.221 and
          generic tissue/lineage labels like ``B cell``, ``PBMC``, ``fibroblast``).
  Tier 4: Oversized/Class Ib classification & honest ``is_verified_monoallelic`` tagging
          (a 1-candidate resolved bag is NEVER labeled monoallelic if tokens went
          unresolved or ``is_monoallelic`` was False).
  Tier 5: Truly allele-less observations return an empty bag with
          ``tier="allele_less_processing"`` so downstream builders route them to the
          detached class-aware ``elution_processing_observation`` pathway instead of
          dropping them.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Iterable

from .hitlist_binding_expansion import FastGrooveResolver

_REGISTRY_PATH = Path(__file__).with_name("cell_line_hla_registry.json")

# PTM tokens representing LC-MS/MS sample-preparation artifacts rather than in-vivo
# biological post-translational modifications (chemical oxidation / cysteine alkylation).
MS_ARTIFACT_PTM_PREFIXES: frozenset[str] = frozenset(
    {
        "OX:M",
        "OX(M",
        "OX:W",
        "OX:C",
        "SCM:C",
        "CAM:C",
        "CARBAMIDOMETHYL:C",
        "AMID:C",
        "SCM:W",
    }
)


def classify_ptm_tokens(raw_modifications: str | None) -> tuple[str, tuple[str, ...]]:
    """Classify ``peptide_modifications`` into ``('none' | 'ms_artifact_only' | 'biological_ptm')``.

    Returns ``(category, normalized_prefixes)``. Pure MS sample-prep artifacts
    (e.g., ``OX:M9``, ``SCM:C4``) are eligible for canonical elution recovery with
    explicit ``ms_artifact_ptm`` provenance so ``ms_response`` learns artifact
    detectability without losing >245k eluted ligands.
    """
    raw = str(raw_modifications or "").strip()
    if not raw or raw.lower() in {"none", "nan", "null"}:
        return "none", ()
    prefixes: list[str] = []
    all_artifact = True
    for tok in re.split(r"[;|,]", raw):
        t = tok.strip().upper()
        if not t:
            continue
        # Strip trailing residue position digits (e.g. "OX:M12" -> "OX:M", "OX(M13)" -> "OX(M")
        norm = re.sub(r"\d+\)?$", "", t).strip()
        prefixes.append(norm)
        if norm not in MS_ARTIFACT_PTM_PREFIXES:
            all_artifact = False
    if not prefixes:
        return "none", ()
    return ("ms_artifact_only" if all_artifact else "biological_ptm"), tuple(prefixes)


def normalize_cell_line_key(raw: str | None) -> str:
    """Normalize a cell-line label for registry / blocklist lookup."""
    s = str(raw or "").strip().lower()
    if not s or s in {"none", "nan", "null"}:
        return ""
    s = re.sub(r"\s+", " ", s)
    return s


def _strip_cell_suffix(key: str) -> str:
    """Strip common IEDB parenthetical suffixes like ``' cell (epithelial cell)'``."""
    stripped = re.sub(r"\s*\([^)]*\)\s*$", "", key).strip()
    stripped = re.sub(r"\s+cell$", "", stripped).strip()
    return stripped


@dataclass(frozen=True)
class AlleleRecoveryResult:
    """Resolved MHC candidate bag with explicit recovery provenance."""

    bag: tuple[tuple[str, str, str], ...]
    mhc_class: str  # "I" or "II" (Class Ib structurally maps to "I" with is_nonclassical=True)
    is_nonclassical: bool
    tier: str
    is_verified_monoallelic: bool
    unresolved_tokens: int
    resolver_stats: dict[str, int]
    evidence: str = ""


class CellLineHLARegistry:
    """Verified endogenous HLA genotype lookup + blocklists for clonal cell lines."""

    def __init__(self, registry_path: Path | None = None) -> None:
        path = registry_path or _REGISTRY_PATH
        data = json.loads(path.read_text(encoding="utf-8"))
        self.transfected_blocklist: frozenset[str] = frozenset(
            normalize_cell_line_key(x) for x in data.get("transfected_host_blocklist", ())
        )
        self.generic_blocklist: frozenset[str] = frozenset(
            normalize_cell_line_key(x) for x in data.get("generic_lineage_blocklist", ())
        )
        self._by_alias: dict[str, dict[str, Any]] = {}
        for entry in data.get("cell_lines", {}).values():
            for alias in entry.get("aliases", ()):
                k = normalize_cell_line_key(alias)
                if k:
                    self._by_alias[k] = entry
                    base = _strip_cell_suffix(k)
                    if base:
                        self._by_alias.setdefault(base, entry)

    def is_blocked_for_propagation(self, raw_name: str | None) -> bool:
        """Return True if a label is empty, a transfected host, or a generic tissue/lineage."""
        k = normalize_cell_line_key(raw_name)
        if not k:
            return True
        base = _strip_cell_suffix(k)
        if k in self.transfected_blocklist or base in self.transfected_blocklist:
            return True
        if k in self.generic_blocklist or base in self.generic_blocklist:
            return True
        # Guard against transfected subline names containing C1R / K562 / 721.221
        if any(tok in k for tok in ("c1r", "k562", "721.221", "b721")):
            return True
        return False

    def lookup(
        self,
        cell_line_name: str | None,
        cell_name: str | None,
        mhc_class: str,
        mhc_species: str,
    ) -> tuple[str, str] | None:
        """Return ``(allele_set_str, canonical_name)`` if an endogenous genotype is verified."""
        if str(mhc_species or "").strip() not in {"Homo sapiens", ""}:
            return None
        cls = "II" if str(mhc_class or "").strip() == "II" else "I"
        for candidate in (cell_line_name, cell_name):
            k = normalize_cell_line_key(candidate)
            if not k or self.is_blocked_for_propagation(k):
                continue
            entry = self._by_alias.get(k) or self._by_alias.get(_strip_cell_suffix(k))
            if entry is not None and entry.get(cls):
                return str(entry[cls]), str(entry["canonical_name"])
        return None


def build_pmid_cell_line_index(
    rows: Iterable[dict[str, Any]],
    registry: CellLineHLARegistry,
) -> dict[tuple[int, str, str], str]:
    """Build unambiguous ``(pmid, normalized_cell_line, mhc_class) -> allele_set`` lookup.

    Only records a mapping when a clonal (non-blocked) cell line in a given PMID and
    MHC class has a **single unique** non-empty ``mhc_allele_set`` across all typed rows.
    """
    candidates: dict[tuple[int, str, str], set[str]] = defaultdict(set)
    for row in rows:
        pmid = row.get("pmid")
        if pmid is None or pmid != pmid:  # None or NaN
            continue
        aset = str(row.get("mhc_allele_set") or "").strip()
        if not aset:
            continue
        line = str(row.get("cell_line_name") or "").strip()
        if registry.is_blocked_for_propagation(line):
            continue
        cls_raw = str(row.get("mhc_class") or "").strip()
        if cls_raw not in ("I", "II"):
            continue
        key = (int(pmid), normalize_cell_line_key(line), cls_raw)
        candidates[key].add(aset)
    return {k: next(iter(v)) for k, v in candidates.items() if len(v) == 1}


def _filter_tokens_by_class(raw: str, mhc_class: str) -> str:
    """Keep only tokens plausibly belonging to ``mhc_class`` (prevents cross-class leakage)."""
    cls = "II" if mhc_class == "II" else "I"
    kept: list[str] = []
    for tok in re.split(r"[;,]", str(raw or "")):
        t = tok.strip()
        if not t:
            continue
        up = t.upper()
        is_c2 = any(
            marker in up
            for marker in (
                "HLA-DR",
                "HLA-DQ",
                "HLA-DP",
                "DRB",
                "DRA",
                "DQB",
                "DQA",
                "DPB",
                "DPA",
                "H2-IA",
                "H2-IE",
                "H2-AA",
                "H2-AB",
                "H2-EA",
                "H2-EB",
                "RT1-B",
                "RT1-D",
                "CLASS II",
            )
        )
        is_c1 = (
            any(
                marker in up
                for marker in (
                    "HLA-A",
                    "HLA-B",
                    "HLA-C",
                    "HLA-E",
                    "HLA-F",
                    "HLA-G",
                    "H2-K",
                    "H2-D",
                    "H2-L",
                    "H2-Q",
                    "BOLA-",
                    "MAMU-A",
                    "MAMU-B",
                    "PATR-A",
                    "PATR-B",
                    "SLA-",
                    "CLASS I",
                )
            )
            and not is_c2
        )
        if cls == "II" and is_c1:
            continue
        if cls == "I" and is_c2:
            continue
        kept.append(t)
    return ";".join(kept)


class MultiTierAlleleRecovery:
    """Deterministic 5-tier MHC allele resolver with caching and strict provenance."""

    def __init__(
        self,
        resolver: FastGrooveResolver | None = None,
        *,
        registry: CellLineHLARegistry | None = None,
        pmid_line_index: dict[tuple[int, str, str], str] | None = None,
        max_alleles: int = 32,
    ) -> None:
        self.resolver = resolver if resolver is not None else FastGrooveResolver(None)
        self.registry = registry if registry is not None else CellLineHLARegistry()
        self.pmid_line_index = pmid_line_index or {}
        self.max_alleles = int(max_alleles)
        self._resolve_cache: dict[
            tuple[str, str, str], tuple[list[tuple[str, str, str]], dict[str, int]]
        ] = {}

    def _cached_resolve(
        self, allele_set: str, cls: str, restriction: str = ""
    ) -> tuple[list[tuple[str, str, str]], dict[str, int]]:
        key = (allele_set, cls, restriction)
        hit = self._resolve_cache.get(key)
        if hit is None:
            hit = self.resolver.resolve_allele_set(
                allele_set,
                cls,
                restriction=restriction,
                max_alleles=self.max_alleles,
            )
            self._resolve_cache[key] = hit
        return hit

    def resolve_observation(
        self,
        *,
        mhc_class: str,
        mhc_species: str = "",
        mhc_allele_set: str = "",
        mhc_restriction: str = "",
        host_mhc_types: str = "",
        serotype: str = "",
        serotypes: str = "",
        cell_line_name: str = "",
        cell_name: str = "",
        pmid: int | None = None,
        is_monoallelic: bool = False,
    ) -> AlleleRecoveryResult:
        """Resolve an observation through Tiers 1–5; never raises on missing alleles."""
        cls_raw = str(mhc_class or "").strip()
        is_nonclassical = cls_raw.lower() == "non-classical"
        cls = "II" if cls_raw == "II" else "I"
        aset = str(mhc_allele_set or "").strip()
        rest = str(mhc_restriction or "").strip()

        # Tier 1: Explicit mhc_allele_set or mhc_restriction (supports K <= max_alleles & Class Ib)
        if aset or rest:
            bag, st = self._cached_resolve(aset, cls, rest)
            if bag:
                unresolved = int(st.get("unresolved_tokens", 0))
                verified_mono = bool(is_monoallelic and len(bag) == 1 and unresolved == 0)
                tier = (
                    "tier1_nonclassical"
                    if is_nonclassical
                    else ("tier1_oversized_recovered" if len(bag) > 12 else "tier1_explicit")
                )
                return AlleleRecoveryResult(
                    bag=tuple(bag),
                    mhc_class=cls,
                    is_nonclassical=is_nonclassical,
                    tier=tier,
                    is_verified_monoallelic=verified_mono,
                    unresolved_tokens=unresolved,
                    resolver_stats=dict(st),
                    evidence=aset or rest,
                )

        # Tier 2: host_mhc_types and serotype / serotypes columns (class-filtered)
        for src_name, raw_val in (
            ("tier2_host_mhc_types", host_mhc_types),
            ("tier2_serotypes", serotypes),
            ("tier2_serotype", serotype),
        ):
            filtered = _filter_tokens_by_class(str(raw_val or ""), cls)
            if not filtered:
                continue
            bag, st = self._cached_resolve(filtered, cls, "")
            if bag:
                return AlleleRecoveryResult(
                    bag=tuple(bag),
                    mhc_class=cls,
                    is_nonclassical=is_nonclassical,
                    tier=src_name,
                    is_verified_monoallelic=False,
                    unresolved_tokens=int(st.get("unresolved_tokens", 0)),
                    resolver_stats=dict(st),
                    evidence=filtered,
                )

        # Tier 3a: Unambiguous within-(pmid, clonal_cell_line, class) propagation
        if pmid is not None and not self.registry.is_blocked_for_propagation(cell_line_name):
            pkey = (int(pmid), normalize_cell_line_key(cell_line_name), cls)
            prop_aset = self.pmid_line_index.get(pkey)
            if prop_aset:
                bag, st = self._cached_resolve(prop_aset, cls, "")
                if bag:
                    return AlleleRecoveryResult(
                        bag=tuple(bag),
                        mhc_class=cls,
                        is_nonclassical=is_nonclassical,
                        tier="tier3_pmid_cell_line",
                        is_verified_monoallelic=False,
                        unresolved_tokens=int(st.get("unresolved_tokens", 0)),
                        resolver_stats=dict(st),
                        evidence=f"pmid={pmid}:{cell_line_name}->{prop_aset}",
                    )

        # Tier 3b: Curated endogenous clonal cell-line HLA registry
        reg_hit = self.registry.lookup(cell_line_name, cell_name, cls, mhc_species)
        if reg_hit is not None:
            reg_aset, canon_name = reg_hit
            bag, st = self._cached_resolve(reg_aset, cls, "")
            if bag:
                return AlleleRecoveryResult(
                    bag=tuple(bag),
                    mhc_class=cls,
                    is_nonclassical=is_nonclassical,
                    tier="tier3_cell_line_registry",
                    is_verified_monoallelic=False,
                    unresolved_tokens=int(st.get("unresolved_tokens", 0)),
                    resolver_stats=dict(st),
                    evidence=f"{canon_name}->{reg_aset}",
                )

        # Tier 5: Truly allele-less observation -> route to detached elution_processing_observation
        return AlleleRecoveryResult(
            bag=(),
            mhc_class=cls,
            is_nonclassical=is_nonclassical,
            tier="tier5_allele_less_processing",
            is_verified_monoallelic=False,
            unresolved_tokens=0,
            resolver_stats={},
            evidence=rest or str(mhc_species or ""),
        )
