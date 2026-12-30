"""Peptide-family validation panel recovery and family-aware evaluation (#289).

Recovers otherwise eligible measured training observations that were excluded solely by
*validation* embargo protections—without touching canonical benchmarks, training pools, or
sealed ``TEST`` / blind clinical cohorts (``test_accessed = False``).

Key safety invariants (fail-closed):
  1. **Provenance separation:** Validation protections are tracked separately from sealed
     (``TEST`` / blind) and unknown/legacy protections using label-free sequence & PMID sets.
     A sealed match ALWAYS wins (including dual validation+sealed matches). Ambiguous or
     missing provenance fails closed (never promoted).
  2. **A-B-C non-transitivity bridge guard:** Every candidate ``B`` excluded by validation
     peptide ``A`` is re-checked against ALL retained training peptides ``C`` across all
     related assay streams, duplicate experiments, and paired contrasts (exact, I/L-collapsed,
     8-mer substring, and equal-length Hamming-1). Any bridge to ``C`` is rejected.
  3. **Fidelity & deduplication:** Preserves both MHC chains, peptide modifications
     (``peptide_proforma``), assay identity, units, and censoring qualifiers; never promotes
     generated negatives or quality-rejected rows; deduplicates against existing validation
     records and writes a versioned expansion manifest.
  4. **Family-aware reporting:** Computes both observation-weighted and family-balanced metrics
     with confidence intervals resampled over connected-component peptide families, and exposes
     the external-predictor-disjoint slice separately from internal training disjointness.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .hitlist_binding_expansion import AA_SET, ProtectedIdentityIndex

PEPTIDE_FAMILY_PANEL_SCHEMA = "presto.peptide_family_validation_panel.v1"
PROVENANCE_SIDECAR_SCHEMA_V2 = "presto.protected_embargo_sidecar.v2"

_DISJOINT_OVERLAP_TAGS = frozenset({"none", "no_overlap", "disjoint", "verified_disjoint"})
_VALID_QUALIFIERS = frozenset({"=", "<", "<=", ">", ">="})


def _format_overlap_provenance(raw: Any, *, audited: bool) -> str:
    """Normalize external training-set overlap tags fail-closed.

    ``audited=True`` with an empty list/string records explicit ``"none"`` (verified disjoint);
    ``audited=False`` (missing column / legacy untagged source) records ``"unknown_unchecked"``
    so unchecked records NEVER pass ``is_external_predictor_disjoint()``.
    """
    if not audited or raw is None:
        return "unknown_unchecked"
    if isinstance(raw, str):
        tags = sorted(
            {
                t.strip().lower()
                for t in raw.split(",")
                if t.strip()
                and t.strip().lower() not in ("none", "no_overlap", "disjoint", "verified_disjoint")
            }
        )
    elif isinstance(raw, Iterable):
        tags = sorted(
            {
                str(t).strip().lower()
                for t in raw
                if str(t).strip()
                and str(t).strip().lower()
                not in ("none", "no_overlap", "disjoint", "verified_disjoint")
            }
        )
    else:
        return "unknown_unchecked"
    return ",".join(tags) if tags else "none"


def _norm_pep(peptide: str) -> str:
    return str(peptide or "").strip().upper()


def _il_collapse(peptide: str) -> str:
    return _norm_pep(peptide).replace("I", "L")


def _is_valid_aa(peptide: str, min_len: int = 5) -> bool:
    s = _norm_pep(peptide)
    return len(s) >= int(min_len) and (set(s) <= AA_SET)


class _ILProtectedIndex:
    """Dual raw + I/L-collapsed exact / 8-mer / equal-length Hamming-1 matcher."""

    def __init__(self, peptides: Iterable[str]) -> None:
        raw_set = {_norm_pep(p) for p in peptides if _norm_pep(p)}
        il_set = {_il_collapse(p) for p in raw_set}
        self._raw = ProtectedIdentityIndex(raw_set)
        self._il = ProtectedIdentityIndex(il_set)
        self.exact = self._raw.exact
        self.il_exact = self._il.exact

    def reason(self, peptide: str) -> str | None:
        s = _norm_pep(peptide)
        if not s:
            return None
        r = self._raw.reason(s)
        if r is not None:
            return r
        r_il = self._il.reason(_il_collapse(s))
        if r_il is not None:
            return f"il_{r_il}"
        return None


@dataclass(frozen=True)
class ExclusionClassification:
    """Label-free provenance decision for a candidate peptide/PMID."""

    status: str  # "sealed" | "unknown_ambiguous" | "validation_only" | "not_protected"
    eligible_for_recovery: bool
    match_reason: str | None = None
    also_matched_validation: bool = False


class ProvenanceProtectedIndex:
    """Class-separated, provenance-aware embargo index (sealed always wins; unknown fails closed).

    Never inspects outcome labels or modifies sealed ``TEST`` splits.
    """

    def __init__(
        self,
        *,
        validation_cls1: Iterable[str] = (),
        validation_cls2: Iterable[str] = (),
        sealed_cls1: Iterable[str] = (),
        sealed_cls2: Iterable[str] = (),
        unknown_cls1: Iterable[str] = (),
        unknown_cls2: Iterable[str] = (),
        validation_pmids_cls1: Iterable[str] = (),
        validation_pmids_cls2: Iterable[str] = (),
        sealed_pmids_cls1: Iterable[str] = (),
        sealed_pmids_cls2: Iterable[str] = (),
        unknown_pmids_cls1: Iterable[str] = (),
        unknown_pmids_cls2: Iterable[str] = (),
    ) -> None:
        self.val_cls1 = _ILProtectedIndex(validation_cls1)
        self.val_cls2 = _ILProtectedIndex(validation_cls2)
        self.sealed_cls1 = _ILProtectedIndex(sealed_cls1)
        self.sealed_cls2 = _ILProtectedIndex(sealed_cls2)
        self.unknown_cls1 = _ILProtectedIndex(unknown_cls1)
        self.unknown_cls2 = _ILProtectedIndex(unknown_cls2)

        self.val_pmids_cls1 = frozenset(
            str(x).strip() for x in validation_pmids_cls1 if str(x).strip()
        )
        self.val_pmids_cls2 = frozenset(
            str(x).strip() for x in validation_pmids_cls2 if str(x).strip()
        )
        self.sealed_pmids_cls1 = frozenset(
            str(x).strip() for x in sealed_pmids_cls1 if str(x).strip()
        )
        self.sealed_pmids_cls2 = frozenset(
            str(x).strip() for x in sealed_pmids_cls2 if str(x).strip()
        )
        self.unknown_pmids_cls1 = frozenset(
            str(x).strip() for x in unknown_pmids_cls1 if str(x).strip()
        )
        self.unknown_pmids_cls2 = frozenset(
            str(x).strip() for x in unknown_pmids_cls2 if str(x).strip()
        )

    @classmethod
    def from_split_v2_and_validation(
        cls,
        split_v2_dir: str | Path,
        *,
        validation_cls1: Iterable[str] = (),
        validation_cls2: Iterable[str] = (),
        extra_sealed_cls1: Iterable[str] = (),
        extra_sealed_cls2: Iterable[str] = (),
        unknown_cls1: Iterable[str] = (),
        unknown_cls2: Iterable[str] = (),
    ) -> ProvenanceProtectedIndex:
        """Build a label-free provenance index from ``split_manifest.json`` + val peptide sets.

        Reads ONLY the label-free sealed peptide text files declared in ``split_manifest.json``
        (``test_accessed = False``; never inspects sealed labels or outcomes).
        """
        sdir = Path(split_v2_dir)
        meta = json.loads((sdir / "split_manifest.json").read_text(encoding="utf-8"))

        def _read_gz_peps(rel_name: str) -> set[str]:
            out: set[str] = set()
            with gzip.open(sdir / rel_name, "rt", encoding="utf-8") as fh:
                for line in fh:
                    s = _norm_pep(line)
                    if s:
                        out.add(s)
            return out

        t1 = _read_gz_peps(str(meta["class_I_test"]["peptides_file"]))
        t2 = _read_gz_peps(str(meta["class_II_test"]["peptides_file"]))
        p1 = {str(x).strip() for x in (meta["class_I_test"].get("pmids") or ()) if str(x).strip()}
        p2 = {str(x).strip() for x in (meta["class_II_test"].get("pmids") or ()) if str(x).strip()}
        return cls(
            validation_cls1=validation_cls1,
            validation_cls2=validation_cls2,
            sealed_cls1=t1 | {_norm_pep(p) for p in extra_sealed_cls1 if _norm_pep(p)},
            sealed_cls2=t2 | {_norm_pep(p) for p in extra_sealed_cls2 if _norm_pep(p)},
            unknown_cls1=unknown_cls1,
            unknown_cls2=unknown_cls2,
            sealed_pmids_cls1=p1,
            sealed_pmids_cls2=p2,
        )

    @classmethod
    def from_validation_panels_and_split_v2(
        cls,
        split_v2_dir: str | Path,
        *,
        validation_jsonl_dirs: Sequence[str | Path] = (),
        validation_parquet_paths: Sequence[tuple[str | Path, str | None]] = (),
        extra_validation_cls1: Iterable[str] = (),
        extra_validation_cls2: Iterable[str] = (),
        extra_sealed_cls1: Iterable[str] = (),
        extra_sealed_cls2: Iterable[str] = (),
        legacy_sidecar_path: str | Path | None = None,
    ) -> ProvenanceProtectedIndex:
        """Build a provenance-separated index from validation panels + label-free split_v2.

        If ``legacy_sidecar_path`` is supplied, any peptide or PMID in the legacy sidecar not
        explicitly accounted for by ``validation`` or ``sealed`` is automatically routed to
        ``unknown`` so it fails closed and can never be promoted.
        """
        import pyarrow.parquet as pq

        val1: set[str] = {_norm_pep(p) for p in extra_validation_cls1 if _norm_pep(p)}
        val2: set[str] = {_norm_pep(p) for p in extra_validation_cls2 if _norm_pep(p)}

        for d_raw in validation_jsonl_dirs:
            d_path = Path(d_raw)
            if not d_path.exists():
                continue
            files = [d_path] if d_path.is_file() else sorted(d_path.glob("*.jsonl"))
            for p in files:
                opener = gzip.open if p.name.endswith(".gz") else open
                with opener(p, "rt", encoding="utf-8") as fh:
                    for line in fh:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        pep = _norm_pep(row.get("peptide") or "")
                        if not pep:
                            continue
                        mhc = row.get("mhc") or []
                        classes = {
                            str(m.get("class_override") or m.get("mhc_class") or "").strip().upper()
                            for m in mhc
                            if isinstance(m, dict)
                        } - {""}
                        if not classes:
                            pcls = (
                                str((row.get("provenance") or {}).get("processing_mhc_class") or "")
                                .strip()
                                .upper()
                            )
                            if pcls in ("I", "II"):
                                classes = {pcls}
                        if "I" in classes:
                            val1.add(pep)
                        if "II" in classes:
                            val2.add(pep)
                        if not classes:
                            val1.add(pep)
                            val2.add(pep)

        for pq_raw, default_cls in validation_parquet_paths:
            pq_path = Path(pq_raw)
            if not pq_path.is_file():
                continue
            sch_names = set(pq.read_schema(pq_path).names)
            cols = ["peptide"] + (["mhc_class"] if "mhc_class" in sch_names else [])
            tbl = pq.read_table(pq_path, columns=cols)
            peps_l = tbl["peptide"].to_pylist()
            cls_l = (
                tbl["mhc_class"].to_pylist() if "mhc_class" in sch_names else [None] * len(peps_l)
            )
            def_c = str(default_cls or "").strip().upper()
            for p_v, c_v in zip(peps_l, cls_l, strict=True):
                pep = _norm_pep(p_v or "")
                if not pep:
                    continue
                mc = str(c_v or def_c).strip().upper()
                if mc in ("I", "1"):
                    val1.add(pep)
                elif mc in ("II", "2"):
                    val2.add(pep)
                else:
                    val1.add(pep)
                    val2.add(pep)

        base = cls.from_split_v2_and_validation(
            split_v2_dir,
            validation_cls1=val1,
            validation_cls2=val2,
            extra_sealed_cls1=extra_sealed_cls1,
            extra_sealed_cls2=extra_sealed_cls2,
        )
        if legacy_sidecar_path is None:
            return base

        lp = Path(legacy_sidecar_path)
        if lp.suffix == ".gz":
            with gzip.open(lp, "rt", encoding="utf-8") as fh:
                leg = json.load(fh)
        else:
            leg = json.loads(lp.read_text(encoding="utf-8"))
        leg_c1 = {_norm_pep(p) for p in (leg.get("cls1_peptides") or ()) if _norm_pep(p)}
        leg_c2 = {_norm_pep(p) for p in (leg.get("cls2_peptides") or ()) if _norm_pep(p)}
        leg_p1 = {str(x).strip() for x in (leg.get("exclude_pmids_cls1") or ()) if str(x).strip()}
        leg_p2 = {str(x).strip() for x in (leg.get("exclude_pmids_cls2") or ()) if str(x).strip()}

        unk_c1 = leg_c1 - (base.val_cls1.exact | base.sealed_cls1.exact)
        unk_c2 = leg_c2 - (base.val_cls2.exact | base.sealed_cls2.exact)
        unk_p1 = leg_p1 - (base.val_pmids_cls1 | base.sealed_pmids_cls1)
        unk_p2 = leg_p2 - (base.val_pmids_cls2 | base.sealed_pmids_cls2)
        return cls(
            validation_cls1=base.val_cls1.exact,
            validation_cls2=base.val_cls2.exact,
            sealed_cls1=base.sealed_cls1.exact,
            sealed_cls2=base.sealed_cls2.exact,
            unknown_cls1=unk_c1,
            unknown_cls2=unk_c2,
            validation_pmids_cls1=base.val_pmids_cls1,
            validation_pmids_cls2=base.val_pmids_cls2,
            sealed_pmids_cls1=base.sealed_pmids_cls1,
            sealed_pmids_cls2=base.sealed_pmids_cls2,
            unknown_pmids_cls1=unk_p1,
            unknown_pmids_cls2=unk_p2,
        )

    def to_class_separated_protected_index(self) -> Any:
        """Return the union ``ClassSeparatedProtectedIndex`` matching training embargo."""
        from .corpus_builder import ClassSeparatedProtectedIndex

        return ClassSeparatedProtectedIndex(
            cls1_peptides=set(self.val_cls1.exact)
            | set(self.sealed_cls1.exact)
            | set(self.unknown_cls1.exact),
            cls2_peptides=set(self.val_cls2.exact)
            | set(self.sealed_cls2.exact)
            | set(self.unknown_cls2.exact),
            exclude_pmids_cls1=set(self.val_pmids_cls1)
            | set(self.sealed_pmids_cls1)
            | set(self.unknown_pmids_cls1),
            exclude_pmids_cls2=set(self.val_pmids_cls2)
            | set(self.sealed_pmids_cls2)
            | set(self.unknown_pmids_cls2),
        )

    def save_sidecar_v2(self, out_path: str | Path) -> Path:
        """Persist a label-free v2 provenance sidecar (``test_accessed = False``)."""
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": PROVENANCE_SIDECAR_SCHEMA_V2,
            "test_accessed": False,
            "validation_cls1_peptides": sorted(self.val_cls1.exact),
            "validation_cls2_peptides": sorted(self.val_cls2.exact),
            "sealed_cls1_peptides": sorted(self.sealed_cls1.exact),
            "sealed_cls2_peptides": sorted(self.sealed_cls2.exact),
            "unknown_cls1_peptides": sorted(self.unknown_cls1.exact),
            "unknown_cls2_peptides": sorted(self.unknown_cls2.exact),
            "validation_pmids_cls1": sorted(self.val_pmids_cls1),
            "validation_pmids_cls2": sorted(self.val_pmids_cls2),
            "sealed_pmids_cls1": sorted(self.sealed_pmids_cls1),
            "sealed_pmids_cls2": sorted(self.sealed_pmids_cls2),
            "unknown_pmids_cls1": sorted(self.unknown_pmids_cls1),
            "unknown_pmids_cls2": sorted(self.unknown_pmids_cls2),
        }
        if p.suffix == ".gz":
            with gzip.open(p, "wt", encoding="utf-8") as fh:
                json.dump(payload, fh)
        else:
            p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return p

    @classmethod
    def from_sidecar(cls, path: str | Path) -> ProvenanceProtectedIndex:
        """Load a provenance sidecar; legacy merged v1 sidecars fail closed into ``unknown``."""
        p = Path(path)
        if p.suffix == ".gz":
            with gzip.open(p, "rt", encoding="utf-8") as fh:
                payload = json.load(fh)
        else:
            payload = json.loads(p.read_text(encoding="utf-8"))
        schema = str(payload.get("schema") or "")
        if schema == PROVENANCE_SIDECAR_SCHEMA_V2:
            return cls(
                validation_cls1=payload.get("validation_cls1_peptides") or (),
                validation_cls2=payload.get("validation_cls2_peptides") or (),
                sealed_cls1=payload.get("sealed_cls1_peptides") or (),
                sealed_cls2=payload.get("sealed_cls2_peptides") or (),
                unknown_cls1=payload.get("unknown_cls1_peptides") or (),
                unknown_cls2=payload.get("unknown_cls2_peptides") or (),
                validation_pmids_cls1=payload.get("validation_pmids_cls1") or (),
                validation_pmids_cls2=payload.get("validation_pmids_cls2") or (),
                sealed_pmids_cls1=payload.get("sealed_pmids_cls1") or (),
                sealed_pmids_cls2=payload.get("sealed_pmids_cls2") or (),
                unknown_pmids_cls1=payload.get("unknown_pmids_cls1") or (),
                unknown_pmids_cls2=payload.get("unknown_pmids_cls2") or (),
            )
        # Legacy combined v1 sidecar lacks validation-vs-sealed separation: FAIL CLOSED!
        return cls(
            unknown_cls1=payload.get("cls1_peptides") or (),
            unknown_cls2=payload.get("cls2_peptides") or (),
            unknown_pmids_cls1=payload.get("exclude_pmids_cls1") or (),
            unknown_pmids_cls2=payload.get("exclude_pmids_cls2") or (),
        )

    def _match_tier(
        self,
        peptide: str,
        mhc_class: str,
        pmid: str,
        idx1: _ILProtectedIndex,
        idx2: _ILProtectedIndex,
        pmids1: frozenset[str],
        pmids2: frozenset[str],
    ) -> str | None:
        cls = str(mhc_class or "").strip().upper()
        pm = str(pmid or "").strip()
        if cls == "I":
            if pm and pm in pmids1:
                return "pmid"
            return idx1.reason(peptide)
        if cls == "II":
            if pm and pm in pmids2:
                return "pmid"
            return idx2.reason(peptide)
        # Unknown MHC class: check BOTH classes (fail-closed conservative union)
        if pm and (pm in pmids1 or pm in pmids2):
            return "pmid"
        return idx1.reason(peptide) or idx2.reason(peptide)

    def classify_exclusion(
        self,
        peptide: str,
        *,
        mhc_class: str = "",
        pmid: str = "",
    ) -> ExclusionClassification:
        """Classify a candidate by label-free provenance; sealed wins, unknown fails closed."""
        val_reason = self._match_tier(
            peptide,
            mhc_class,
            pmid,
            self.val_cls1,
            self.val_cls2,
            self.val_pmids_cls1,
            self.val_pmids_cls2,
        )
        sealed_reason = self._match_tier(
            peptide,
            mhc_class,
            pmid,
            self.sealed_cls1,
            self.sealed_cls2,
            self.sealed_pmids_cls1,
            self.sealed_pmids_cls2,
        )
        if sealed_reason is not None:
            return ExclusionClassification(
                status="sealed",
                eligible_for_recovery=False,
                match_reason=sealed_reason,
                also_matched_validation=(val_reason is not None),
            )
        unknown_reason = self._match_tier(
            peptide,
            mhc_class,
            pmid,
            self.unknown_cls1,
            self.unknown_cls2,
            self.unknown_pmids_cls1,
            self.unknown_pmids_cls2,
        )
        if unknown_reason is not None:
            return ExclusionClassification(
                status="unknown_ambiguous",
                eligible_for_recovery=False,
                match_reason=unknown_reason,
                also_matched_validation=(val_reason is not None),
            )
        if val_reason is not None:
            return ExclusionClassification(
                status="validation_only",
                eligible_for_recovery=True,
                match_reason=val_reason,
                also_matched_validation=True,
            )
        return ExclusionClassification(
            status="not_protected",
            eligible_for_recovery=False,
            match_reason=None,
            also_matched_validation=False,
        )


@dataclass(frozen=True)
class CandidateMeasurement:
    """Normalized observation preserving both MHC chains, PTMs, assay, units & censoring."""

    record_id: str
    peptide: str
    mhc_class: str  # "I" | "II"
    mhc_chain1: str
    mhc_chain2: str
    mhc_label: str
    endpoint: str
    value: float | None
    qualifier: str
    unit: str
    assay_method: str
    study_id: str
    pmid: str = ""
    peptide_proforma: str = ""
    is_below_lod: bool = False
    lod_value: float | None = None
    training_set_overlap: str = ""
    is_generated_negative: bool = False
    quality_rejection_reason: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def mhc_pair_key(self) -> tuple[str, str, str]:
        return (
            self.mhc_class.strip().upper(),
            self.mhc_chain1.strip().upper(),
            self.mhc_chain2.strip().upper(),
        )

    def peptide_mhc_pair_key(self) -> tuple[str, str, str, str, str]:
        return (
            _norm_pep(self.peptide),
            str(self.peptide_proforma or _norm_pep(self.peptide)).strip(),
            *self.mhc_pair_key(),
        )

    def exact_measurement_key(self) -> tuple[Any, ...]:
        val_r = None if self.value is None else round(float(self.value), 4)
        pm = str(self.pmid or "").strip()
        if pm.endswith(".0"):
            pm = pm[:-2]
        study_key = self.study_id.strip().lower()
        if pm and (not study_key or study_key.startswith(("pmid:", "iedb_", "ref_"))):
            study_key = f"pmid:{pm}"
        return (
            self.peptide_mhc_pair_key(),
            self.endpoint.strip().lower(),
            val_r,
            self.unit.strip().lower(),
            study_key,
        )

    def is_external_predictor_disjoint(self) -> bool:
        return str(self.training_set_overlap or "").strip().lower() in _DISJOINT_OVERLAP_TAGS


def assign_peptide_families(peptides: Iterable[str]) -> dict[str, str]:
    """Partition peptides into deterministic connected-component families.

    Two peptides belong to the same family if they match under exact identity, I/L collapse,
    a shared 8-mer substring (raw or I/L-collapsed), or equal-length Hamming distance <= 1
    (raw or I/L-collapsed).
    """
    uniq = sorted({_norm_pep(p) for p in peptides if _norm_pep(p)})
    if not uniq:
        return {}
    parent = list(range(len(uniq)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    il_reps = [_il_collapse(p) for p in uniq]

    # 1. Exact I/L-collapsed identity
    by_il: dict[str, int] = {}
    for i, s_il in enumerate(il_reps):
        prev = by_il.get(s_il)
        if prev is None:
            by_il[s_il] = i
        else:
            union(prev, i)

    # 2. Shared 8-mer substrings (I/L-collapsed covers raw 8-mers too)
    by_8mer: dict[str, int] = {}
    for i, s_il in enumerate(il_reps):
        n = len(s_il)
        if n >= 8:
            for j in range(n - 7):
                k = s_il[j : j + 8]
                prev = by_8mer.get(k)
                if prev is None:
                    by_8mer[k] = i
                else:
                    union(prev, i)

    # 3. Equal-length Hamming-1 (pigeonhole via halves on I/L-collapsed sequences)
    by_half: dict[tuple[int, int, str], list[int]] = defaultdict(list)
    for i, s_il in enumerate(il_reps):
        n = len(s_il)
        mid = n // 2
        for side, part in ((0, s_il[:mid]), (1, s_il[mid:])):
            bucket = by_half[(n, side, part)]
            for other_i in bucket:
                if find(i) == find(other_i):
                    continue
                other_s = il_reps[other_i]
                if sum(a != b for a, b in zip(s_il, other_s, strict=True)) <= 1:
                    union(i, other_i)
            bucket.append(i)

    comps: dict[int, list[str]] = defaultdict(list)
    for i, pep in enumerate(uniq):
        comps[find(i)].append(pep)

    pep_to_family: dict[str, str] = {}
    for members in comps.values():
        members_s = sorted(members)
        fid = "fam_" + hashlib.sha256("\n".join(members_s).encode("utf-8")).hexdigest()[:12]
        for pep in members_s:
            pep_to_family[pep] = fid
    return pep_to_family


@dataclass(frozen=True)
class PeptideFamilyPanelResult:
    """Recovered peptide-family validation panel plus unchanged canonical records & manifest."""

    canonical_records: tuple[CandidateMeasurement, ...]
    recovered_records: tuple[CandidateMeasurement, ...]
    combined_records: tuple[CandidateMeasurement, ...]
    family_map: Mapping[str, str]
    manifest: dict[str, Any]


def _slice_counts(
    records: Sequence[CandidateMeasurement], family_map: Mapping[str, str]
) -> dict[str, int]:
    return {
        "rows": len(records),
        "distinct_peptide_mhc_pairs": len({r.peptide_mhc_pair_key() for r in records}),
        "distinct_peptides": len({_norm_pep(r.peptide) for r in records}),
        "peptide_families": len({family_map[_norm_pep(r.peptide)] for r in records}),
        "studies": len({r.study_id.strip().lower() for r in records if r.study_id.strip()}),
    }


def recover_peptide_family_validation_panel(
    *,
    train_candidates: Sequence[CandidateMeasurement],
    existing_validation: Sequence[CandidateMeasurement],
    provenance_index: ProvenanceProtectedIndex,
    retained_training_peptides_cls1: Iterable[str] = (),
    retained_training_peptides_cls2: Iterable[str] = (),
    retained_training_peptides_shared: Iterable[str] = (),
    target_mhc_classes: Iterable[str] = ("II",),
    min_peptide_len: int = 5,
) -> PeptideFamilyPanelResult:
    """Recover eligible validation-excluded measurements with strict A-B-C bridge & sealed guards.

    Canonical validation membership is returned verbatim and unchanged.
    """
    allowed_classes = {str(c).strip().upper() for c in target_mhc_classes if str(c).strip()}
    shared_ret = {_norm_pep(p) for p in retained_training_peptides_shared if _norm_pep(p)}
    ret_idx_c1 = _ILProtectedIndex(
        set(shared_ret) | {_norm_pep(p) for p in retained_training_peptides_cls1 if _norm_pep(p)}
    )
    ret_idx_c2 = _ILProtectedIndex(
        set(shared_ret) | {_norm_pep(p) for p in retained_training_peptides_cls2 if _norm_pep(p)}
    )

    existing_keys = {r.exact_measurement_key() for r in existing_validation}
    seen_recovered_keys: set[tuple[Any, ...]] = set()
    recovered: list[CandidateMeasurement] = []
    excluded_by_reason: Counter[str] = Counter()

    for rec in train_candidates:
        cls = rec.mhc_class.strip().upper()
        if allowed_classes and cls not in allowed_classes:
            excluded_by_reason["outside_target_mhc_class"] += 1
            continue
        if rec.is_generated_negative:
            excluded_by_reason["generated_negative"] += 1
            continue
        if rec.quality_rejection_reason:
            excluded_by_reason[f"quality_rejected:{rec.quality_rejection_reason}"] += 1
            continue
        if not _is_valid_aa(rec.peptide, min_len=min_peptide_len):
            excluded_by_reason["quality_rejected:non_canonical_or_short_peptide"] += 1
            continue
        if not rec.mhc_chain1.strip():
            excluded_by_reason["quality_rejected:missing_mhc_chain"] += 1
            continue
        if cls == "II" and not rec.mhc_chain2.strip():
            excluded_by_reason["quality_rejected:missing_mhc2_beta_chain"] += 1
            continue
        q = rec.qualifier.strip()
        if q not in _VALID_QUALIFIERS:
            excluded_by_reason["quality_rejected:unsupported_qualifier"] += 1
            continue
        has_fin_val = (
            rec.value is not None and math.isfinite(float(rec.value)) and float(rec.value) > 0
        )
        has_fin_lod = (
            rec.is_below_lod
            and rec.lod_value is not None
            and math.isfinite(float(rec.lod_value))
            and float(rec.lod_value) > 0
        )
        if not (has_fin_val or has_fin_lod):
            excluded_by_reason["quality_rejected:missing_or_nonpositive_value"] += 1
            continue

        # Step 1: Provenance gate (sealed wins; unknown/ambiguous fails closed)
        prov = provenance_index.classify_exclusion(rec.peptide, mhc_class=cls, pmid=rec.pmid)
        if prov.status == "sealed":
            key_r = "dual_validation_and_sealed" if prov.also_matched_validation else "sealed_match"
            excluded_by_reason[key_r] += 1
            continue
        if prov.status == "unknown_ambiguous":
            excluded_by_reason["unknown_ambiguous_provenance"] += 1
            continue
        if not prov.eligible_for_recovery:
            excluded_by_reason["not_validation_excluded"] += 1
            continue

        # Step 2: A-B-C non-transitivity bridge check against ALL retained training peptides
        ret_idx = ret_idx_c2 if cls == "II" else ret_idx_c1
        bridge_reason = ret_idx.reason(rec.peptide)
        if bridge_reason is not None:
            excluded_by_reason[f"abc_train_bridge:{bridge_reason}"] += 1
            continue

        # Step 3: Deduplicate against existing validation & within recovered set
        mkey = rec.exact_measurement_key()
        if mkey in existing_keys:
            excluded_by_reason["duplicate_of_existing_validation"] += 1
            continue
        if mkey in seen_recovered_keys:
            excluded_by_reason["duplicate_within_recovered"] += 1
            continue
        seen_recovered_keys.add(mkey)
        recovered.append(rec)

    canonical_t = tuple(existing_validation)
    recovered_t = tuple(recovered)
    combined_t = canonical_t + recovered_t
    all_peps = [_norm_pep(r.peptide) for r in combined_t]
    family_map = assign_peptide_families(all_peps)

    # Final fail-closed zero-overlap assertion on recovered set against retained training
    for r in recovered_t:
        r_cls = r.mhc_class.strip().upper()
        r_idx = ret_idx_c2 if r_cls == "II" else ret_idx_c1
        if r_idx.reason(r.peptide) is not None:
            raise AssertionError(f"Prohibited training overlap escaped recovery gate: {r.peptide}")

    ext_disjoint_combined = [r for r in combined_t if r.is_external_predictor_disjoint()]
    ext_disjoint_recovered = [r for r in recovered_t if r.is_external_predictor_disjoint()]

    manifest: dict[str, Any] = {
        "schema": PEPTIDE_FAMILY_PANEL_SCHEMA,
        "test_accessed": False,
        "canonical_membership_unchanged": True,
        "zero_prohibited_train_overlap": True,
        "target_mhc_classes": sorted(allowed_classes),
        "canonical_existing": _slice_counts(canonical_t, family_map),
        "recovered_added": _slice_counts(recovered_t, family_map),
        "combined_expanded": _slice_counts(combined_t, family_map),
        "external_predictor_disjoint_recovered": _slice_counts(ext_disjoint_recovered, family_map),
        "external_predictor_disjoint_combined": _slice_counts(ext_disjoint_combined, family_map),
        "excluded_by_reason": dict(sorted(excluded_by_reason.items())),
    }
    return PeptideFamilyPanelResult(
        canonical_records=canonical_t,
        recovered_records=recovered_t,
        combined_records=combined_t,
        family_map=family_map,
        manifest=manifest,
    )


def _weighted_pearson(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    w_sum = float(w.sum())
    if w_sum <= 0.0 or len(x) < 2:
        return float("nan")
    wn = w / w_sum
    mx = float((wn * x).sum())
    my = float((wn * y).sum())
    dx = x - mx
    dy = y - my
    vx = float((wn * dx * dx).sum())
    vy = float((wn * dy * dy).sum())
    if vx <= 1e-12 or vy <= 1e-12:
        return float("nan")
    return float((wn * dx * dy).sum() / math.sqrt(vx * vy))


def _weighted_spearman(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    from scipy.stats import rankdata

    if len(x) < 2:
        return float("nan")
    rx = rankdata(x).astype(np.float64)
    ry = rankdata(y).astype(np.float64)
    return _weighted_pearson(rx, ry, w)


def _weighted_binary_auroc(y_bin: np.ndarray, scores: np.ndarray, w: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    if len(y_bin) < 2 or int(y_bin.sum()) == 0 or int(y_bin.sum()) == len(y_bin):
        return float("nan")
    return float(roc_auc_score(y_bin, scores, sample_weight=w))


def _weighted_binary_auprc(y_bin: np.ndarray, scores: np.ndarray, w: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    if len(y_bin) < 2 or int(y_bin.sum()) == 0 or int(y_bin.sum()) == len(y_bin):
        return float("nan")
    return float(average_precision_score(y_bin, scores, sample_weight=w))


def _compute_panel_metrics(
    records: Sequence[CandidateMeasurement],
    preds_log10_nm: np.ndarray,
    family_map: Mapping[str, str],
    *,
    n_boot: int = 1000,
    seed: int = 42,
    binder_cutoff_nm: float = 500.0,
) -> dict[str, Any]:
    """Compute observation-weighted & family-balanced metrics with family-cluster bootstrap CIs."""
    if not records:
        return {"n_rows": 0, "n_families": 0}
    exact_pairs: list[tuple[int, float]] = []
    for i, r in enumerate(records):
        if r.qualifier.strip() == "=" and r.value is not None and float(r.value) > 0:
            exact_pairs.append((i, float(r.value)))
    exact_idx = [i for i, _ in exact_pairs]
    # Thresholded <=500 nM decisive rows (honors inequality direction: <=500 is pos, >500 is neg)
    thresh_idx: list[int] = []
    thresh_y: list[int] = []
    for i, r in enumerate(records):
        v = r.value if (r.value is not None and float(r.value) > 0) else r.lod_value
        if v is None or float(v) <= 0:
            continue
        vf = float(v)
        q = r.qualifier.strip()
        if vf <= binder_cutoff_nm and q in ("=", "<", "<="):
            thresh_idx.append(i)
            thresh_y.append(1)
        elif vf > binder_cutoff_nm and q in ("=", ">", ">="):
            thresh_idx.append(i)
            thresh_y.append(0)

    fams = [family_map.get(_norm_pep(r.peptide), _norm_pep(r.peptide)) for r in records]
    out: dict[str, Any] = {
        "n_rows": len(records),
        "n_exact": len(exact_idx),
        "n_thresh": len(thresh_idx),
        "n_families": len(set(fams)),
    }

    if len(exact_pairs) >= 2:
        yt = np.array([math.log10(val_f) for _, val_f in exact_pairs], dtype=np.float64)
        yp = preds_log10_nm[exact_idx].astype(np.float64)
        efams = [fams[i] for i in exact_idx]
        fam_cnt = Counter(efams)
        w_obs = np.ones(len(exact_idx), dtype=np.float64)
        w_fam = np.array([1.0 / fam_cnt[f] for f in efams], dtype=np.float64)

        def _reg_block(w: np.ndarray) -> dict[str, float]:
            wn = w / max(float(w.sum()), 1e-12)
            diff = yp - yt
            return {
                "spearman": round(_weighted_spearman(yt, yp, w), 4),
                "pearson": round(_weighted_pearson(yt, yp, w), 4),
                "rmse_log10_nm": round(float(math.sqrt(float((wn * diff * diff).sum()))), 4),
                "bias_log10_nm": round(float((wn * diff).sum()), 4),
            }

        out["observation_weighted"] = _reg_block(w_obs)
        out["family_balanced"] = _reg_block(w_fam)

        # Family-cluster bootstrap 95% CIs (resampling connected-component families)
        by_fam: dict[str, list[int]] = defaultdict(list)
        for local_i, f in enumerate(efams):
            by_fam[f].append(local_i)
        fam_keys = sorted(by_fam.keys())
        if len(fam_keys) >= 2 and n_boot > 0:
            rng = np.random.default_rng(seed)
            obs_rhos: list[float] = []
            fam_rhos: list[float] = []
            for _ in range(int(n_boot)):
                sampled = rng.integers(0, len(fam_keys), size=len(fam_keys))
                idxs: list[int] = []
                wf_b: list[float] = []
                for fk_i in sampled:
                    members = by_fam[fam_keys[int(fk_i)]]
                    idxs.extend(members)
                    wf_b.extend([1.0 / len(members)] * len(members))
                ii = np.array(idxs, dtype=np.int64)
                y_b = yt[ii]
                p_b = yp[ii]
                r_o = _weighted_spearman(y_b, p_b, np.ones(len(ii), dtype=np.float64))
                r_f = _weighted_spearman(y_b, p_b, np.array(wf_b, dtype=np.float64))
                if math.isfinite(r_o):
                    obs_rhos.append(r_o)
                if math.isfinite(r_f):
                    fam_rhos.append(r_f)
            if obs_rhos:
                out["observation_weighted_spearman_ci95"] = [
                    round(float(np.percentile(obs_rhos, 2.5)), 4),
                    round(float(np.percentile(obs_rhos, 97.5)), 4),
                ]
            if fam_rhos:
                out["family_balanced_spearman_ci95"] = [
                    round(float(np.percentile(fam_rhos, 2.5)), 4),
                    round(float(np.percentile(fam_rhos, 97.5)), 4),
                ]

    if len(thresh_idx) >= 2:
        yb = np.array(thresh_y, dtype=np.int64)
        sc = -preds_log10_nm[thresh_idx].astype(np.float64)  # lower Kd = stronger binder
        tfams = [fams[i] for i in thresh_idx]
        tfam_cnt = Counter(tfams)
        w_obs_t = np.ones(len(thresh_idx), dtype=np.float64)
        w_fam_t = np.array([1.0 / tfam_cnt[f] for f in tfams], dtype=np.float64)
        out["threshold_500nm"] = {
            "n_pos": int(yb.sum()),
            "obs_weighted_auroc": round(_weighted_binary_auroc(yb, sc, w_obs_t), 4),
            "obs_weighted_auprc": round(_weighted_binary_auprc(yb, sc, w_obs_t), 4),
            "family_balanced_auroc": round(_weighted_binary_auroc(yb, sc, w_fam_t), 4),
            "family_balanced_auprc": round(_weighted_binary_auprc(yb, sc, w_fam_t), 4),
        }
    return out


def evaluate_peptide_family_panel(
    panel: PeptideFamilyPanelResult,
    predictions_by_record_id: Mapping[str, float],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate canonical, recovered, combined, and external-predictor-disjoint slices."""

    def _eval_subset(recs: Sequence[CandidateMeasurement]) -> dict[str, Any]:
        scored = [r for r in recs if r.record_id in predictions_by_record_id]
        preds = np.array(
            [float(predictions_by_record_id[r.record_id]) for r in scored], dtype=np.float64
        )
        return _compute_panel_metrics(scored, preds, panel.family_map, n_boot=n_boot, seed=seed)

    ext_disjoint = [r for r in panel.combined_records if r.is_external_predictor_disjoint()]
    ext_disjoint_rec = [r for r in panel.recovered_records if r.is_external_predictor_disjoint()]
    return {
        "schema": PEPTIDE_FAMILY_PANEL_SCHEMA,
        "test_accessed": False,
        "canonical_existing": _eval_subset(panel.canonical_records),
        "recovered_added": _eval_subset(panel.recovered_records),
        "combined_expanded": _eval_subset(panel.combined_records),
        "external_predictor_disjoint_combined": _eval_subset(ext_disjoint),
        "external_predictor_disjoint_recovered": _eval_subset(ext_disjoint_rec),
    }


def _extract_v2_pmhc_quant_candidates(
    ctx: Any,
    *,
    policy: Any,
    split_name: str,
    target_mhc_classes: set[str],
) -> tuple[list[CandidateMeasurement], dict[str, int]]:
    """Extract eligible quantitative affinity candidates from Hitlist v2 ``pmhc_assays``.

    Mirrors ``hitlist_v2_loader.load_hitlist_v2_release`` hygiene, unit conversion, and assay
    routing (with ``protected=None`` so validation-excluded rows remain visible to provenance).
    """
    from dataclasses import replace

    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    from .arrow_pool import convert_measurement_to_canonical, normalize_qualifier_strict
    from .assay_routing import resolve_assay_route
    from .corpus_loader import _PHYSICAL_MEASUREMENT_ENDPOINTS, _holdout_species_keep_mask
    from .hitlist_v2_loader import (
        _QUANT_AFFINITY_ENDPOINTS,
        _classify_mhc_class_array,
        _filter_samples_table,
        _join_samples_columns,
        _normalize_v2_obs_id,
        _read_v2_fact,
    )

    pc: Any = _pc_mod
    is_val = split_name in ("val", "validation")
    split_pol = replace(policy, splits=(split_name,), allow_test_split=False)
    samples_filt = _filter_samples_table(ctx.samples_table, split_pol)
    if int(samples_filt.num_rows) == 0:
        return [], {}
    sids_arr = samples_filt["sample_id"].combine_chunks()
    pmhc_raw = _read_v2_fact(ctx.rel, "pmhc_assays", sample_ids=sids_arr)
    if pmhc_raw is None or int(pmhc_raw.num_rows) == 0:
        return [], {}
    pmhc = _join_samples_columns(pmhc_raw, samples_filt)
    pmhc = _normalize_v2_obs_id(pmhc, "pmhc")

    names = set(pmhc.schema.names)
    eps_l = pc.utf8_lower(pc.fill_null(pmhc["endpoint"].cast(pa.string()), ""))
    literal_quant_eps = sorted(_QUANT_AFFINITY_ENDPOINTS - {"affinity_mixed"})
    is_quant = pc.is_in(eps_l, value_set=pa.array(literal_quant_eps))
    pmhc = pmhc.filter(pc.fill_null(is_quant, False)).combine_chunks()
    if int(pmhc.num_rows) == 0:
        return [], {}

    excl_pref = tuple(
        str(s).strip().lower() for s in split_pol.exclude_mhc_species if str(s).strip()
    )
    excl_mhc_ids = {
        mid
        for mid, m_obj in ctx.mhc_by_id.items()
        if any(
            str(m_obj.species1 or "").strip().lower().startswith(p)
            or str(m_obj.species2 or "").strip().lower().startswith(p)
            for p in excl_pref
        )
    }

    # Pre-filter hygiene masks with explicit counts so quality-rejected rows are never promoted
    n_tot = int(pmhc.num_rows)
    peps_arr = pc.utf8_upper(
        pc.utf8_trim_whitespace(pc.fill_null(pmhc["peptide"].cast(pa.string()), ""))
    )
    ok_aa = pc.and_(
        pc.greater_equal(pc.utf8_length(peps_arr), int(split_pol.min_peptide_len)),
        pc.match_substring_regex(peps_arr, "^[ACDEFGHIKLMNPQRSTVWY]+$"),
    ).to_pylist()
    is_pr = (
        pc.fill_null(pmhc["is_predicted_restriction"].cast(pa.bool_()), False).to_pylist()
        if (split_pol.exclude_predicted_restriction and "is_predicted_restriction" in names)
        else [False] * n_tot
    )
    is_ct = (
        pc.fill_null(pmhc["is_potential_contaminant"].cast(pa.bool_()), False).to_pylist()
        if (split_pol.exclude_contaminants and "is_potential_contaminant" in names)
        else [False] * n_tot
    )
    ok_species = (
        pc.fill_null(
            _holdout_species_keep_mask(
                pmhc, excluded_mhc_ids=excl_mhc_ids, exclude_prefixes=excl_pref
            ),
            False,
        ).to_pylist()
        if (excl_pref and not is_val)
        else [True] * n_tot
    )

    has_mhc, is_c2 = _classify_mhc_class_array(pmhc, ctx.mhc_by_id)

    def _col_py(col: str, default: Any = "") -> list[Any]:
        return pmhc[col].to_pylist() if col in names else [default] * n_tot

    obs_ids = _col_py("obs_id", "")
    peps = peps_arr.to_pylist()
    proformas = _col_py("peptide_proforma", "")
    mids_l = _col_py("mhc_ids", None)
    eps = [str(x or "").strip().lower() for x in _col_py("endpoint", "")]
    vals = _col_py("value", None)
    quals = _col_py("qualifier", "")
    units = [str(x or "").strip() for x in _col_py("unit", "")]
    blods = [bool(x) if x is not None else False for x in _col_py("is_below_lod", False)]
    lods = _col_py("lod_value", None)
    has_overlap_col = "training_set_overlap" in names
    overlaps = _col_py("training_set_overlap", None) if has_overlap_col else [None] * n_tot
    studies = _col_py("study_id", "")
    pmids = _col_py("pmid", "")
    preps = _col_py("assay_preparation", "")
    mechs = _col_py("assay_mechanism", "")
    dets = _col_py("assay_detector", "")
    pws = _col_py("processing_pathway", "")
    acqs = _col_py("ms_acquisition_scheme", "")
    pmodes = _col_py("perturbation_mode", "")
    ptargs = _col_py("perturbation_target", "")
    sids = _col_py("sample_id", "")
    src_rids = _col_py("source_record_id", "")
    urevs = _col_py("unit_review_status", "")

    out: list[CandidateMeasurement] = []
    pre_excl: Counter[str] = Counter()
    for i in range(n_tot):
        cls_s = "II" if bool(is_c2[i]) else "I"
        if target_mhc_classes and cls_s not in target_mhc_classes:
            continue
        if not ok_aa[i]:
            pre_excl["quality_rejected:non_canonical_or_short_peptide"] += 1
            continue
        if is_pr[i]:
            pre_excl["quality_rejected:predicted_restriction"] += 1
            continue
        if is_ct[i]:
            pre_excl["quality_rejected:contaminant"] += 1
            continue
        if not ok_species[i]:
            pre_excl["quality_rejected:holdout_species"] += 1
            continue
        if not has_mhc[i]:
            pre_excl["quality_rejected:untyped_mhc"] += 1
            continue
        row_mids = mids_l[i] or ()
        if not row_mids:
            pre_excl["quality_rejected:untyped_mhc"] += 1
            continue
        m_obj = ctx.mhc_by_id.get(int(row_mids[0]))
        if m_obj is None:
            pre_excl["quality_rejected:unknown_mhc_id"] += 1
            continue
        row_is_mut = any(
            bool((ctx.mhc_by_id[int(mid)].provenance or {}).get("is_mutant", False))
            for mid in row_mids
            if int(mid) in ctx.mhc_by_id
        )
        q_norm = normalize_qualifier_strict(quals[i])
        if q_norm is None:
            pre_excl["quality_rejected:unsupported_qualifier"] += 1
            continue
        dec = resolve_assay_route(
            "binding_and_stability",
            eps[i],
            raw_unit=units[i],
            assay_detector=str(dets[i] or ""),
            assay_mechanism=str(mechs[i] or ""),
            processing_pathway=str(pws[i] or ""),
            ms_acquisition_scheme=str(acqs[i] or ""),
            perturbation_mode=str(pmodes[i] or ""),
            perturbation_target=str(ptargs[i] or ""),
            is_mhc_mutant=row_is_mut,
            has_mhc=True,
            value=vals[i],
            is_class2=bool(is_c2[i]),
        )
        if dec.canonical_endpoint is None:
            pre_excl[f"quality_rejected:{dec.quarantine_reason or 'unsupported_endpoint'}"] += 1
            continue
        ep_canon = dec.canonical_endpoint
        v_raw = vals[i]
        l_raw = lods[i]
        v_fin = v_raw is not None and math.isfinite(float(v_raw))
        l_fin = l_raw is not None and math.isfinite(float(l_raw))
        if not v_fin:
            if blods[i] and l_fin:
                v_raw = l_raw
                v_fin = True
            else:
                pre_excl["quality_rejected:null_value_not_below_lod"] += 1
                continue
        if ep_canon in _PHYSICAL_MEASUREMENT_ENDPOINTS and float(v_raw) <= 0.0:
            pre_excl["quality_rejected:nonpositive_log_target"] += 1
            continue
        try:
            v_nm = float(convert_measurement_to_canonical(ep_canon, float(v_raw), units[i])[0])
            l_nm = (
                float(convert_measurement_to_canonical(ep_canon, float(l_raw), units[i])[0])
                if (l_fin and float(l_raw) > 0.0)
                else None
            )
        except ValueError:
            pre_excl["quality_rejected:unsupported_unit"] += 1
            continue

        assay_method = "/".join(
            part
            for part in (
                str(preps[i] or "").strip(),
                str(mechs[i] or "").strip(),
                str(dets[i] or "").strip(),
            )
            if part
        )
        pmid_s = "" if pmids[i] is None else str(pmids[i]).strip()
        if pmid_s.endswith(".0"):
            pmid_s = pmid_s[:-2]
        mhc_allele = str((m_obj.provenance or {}).get("allele") or "").strip()
        out.append(
            CandidateMeasurement(
                record_id=str(obs_ids[i] or f"{split_name}_{i}"),
                peptide=str(peps[i]),
                mhc_class=cls_s,
                mhc_chain1=str(m_obj.groove1 or ""),
                mhc_chain2=str(m_obj.groove2 or ""),
                mhc_label=mhc_allele,
                endpoint=ep_canon,
                value=v_nm,
                qualifier=q_norm,
                unit="nM",
                assay_method=assay_method,
                study_id=str(studies[i] or ""),
                pmid=pmid_s,
                peptide_proforma=str(proformas[i] or peps[i]),
                is_below_lod=bool(blods[i]),
                lod_value=l_nm,
                training_set_overlap=_format_overlap_provenance(
                    overlaps[i], audited=has_overlap_col
                ),
                metadata={
                    "sample_id": sids[i],
                    "source_record_id": str(src_rids[i] or ""),
                    "raw_unit": units[i],
                    "unit_review_status": str(urevs[i] or ""),
                    "mhc_ids": [int(x) for x in row_mids],
                },
            )
        )
    return out, dict(pre_excl)


def load_canonical_validation_measurements(
    path: str | Path,
    *,
    target_mhc_classes: Iterable[str] = ("II",),
) -> list[CandidateMeasurement]:
    """Load canonical Presto validation records (jsonl/parquet) without altering them."""
    from .arrow_pool import convert_measurement_to_canonical, normalize_qualifier_strict

    p = Path(path)
    allowed = {str(c).strip().upper() for c in target_mhc_classes if str(c).strip()}
    out: list[CandidateMeasurement] = []

    def _from_dict(row: Mapping[str, Any], idx: int) -> CandidateMeasurement | None:
        pep = _norm_pep(row.get("peptide") or "")
        if not pep:
            return None
        mhc_l = row.get("mhc") or []
        if not mhc_l or not isinstance(mhc_l[0], Mapping):
            return None
        m0 = mhc_l[0]
        cls_s = str(m0.get("class_override") or m0.get("mhc_class") or "I").strip().upper()
        cls_s = "II" if cls_s in ("II", "2") else "I"
        if allowed and cls_s not in allowed:
            return None
        ep = str(row.get("endpoint") or "").strip().lower()
        q = normalize_qualifier_strict(row.get("qualifier")) or "="
        raw_v = row.get("value")
        raw_u = str(row.get("unit") or "nM").strip()
        v_nm: float | None = None
        if raw_v is not None and math.isfinite(float(raw_v)) and float(raw_v) > 0.0:
            try:
                v_nm = float(convert_measurement_to_canonical(ep, float(raw_v), raw_u)[0])
            except ValueError:
                v_nm = float(raw_v)
        prov = row.get("provenance") or {}
        am = row.get("assay_method") or {}
        if isinstance(am, Mapping):
            assay_method = "/".join(
                part
                for part in (
                    str(am.get("preparation") or "").strip(),
                    str(am.get("mechanism") or "").strip(),
                    str(am.get("detector") or "").strip(),
                )
                if part
            )
        else:
            assay_method = str(am or "").strip()
        raw_rec = prov.get("raw_record") if isinstance(prov, Mapping) else {}
        raw_rec = raw_rec if isinstance(raw_rec, Mapping) else {}
        pmid_v = raw_rec.get("pmid") or ""
        pmid_s = str(pmid_v).strip()
        if pmid_s.endswith(".0"):
            pmid_s = pmid_s[:-2]
        study_s = str(prov.get("study_id") or (f"pmid:{pmid_s}" if pmid_s else "")).strip()
        m_prov = m0.get("provenance") if isinstance(m0.get("provenance"), Mapping) else {}
        label = str(
            (m_prov or {}).get("reported_restriction") or (m_prov or {}).get("allele") or ""
        ).strip()
        return CandidateMeasurement(
            record_id=str(row.get("observation_id") or f"canon_{idx}"),
            peptide=pep,
            mhc_class=cls_s,
            mhc_chain1=str(m0.get("groove1") or "").strip().upper(),
            mhc_chain2=str(m0.get("groove2") or "").strip().upper(),
            mhc_label=label,
            endpoint=ep,
            value=v_nm,
            qualifier=q,
            unit="nM",
            assay_method=assay_method,
            study_id=study_s,
            pmid=pmid_s,
            peptide_proforma=str(row.get("peptide_proforma") or pep),
            training_set_overlap=_format_overlap_provenance(
                prov.get("training_set_overlap") if isinstance(prov, Mapping) else None,
                audited=isinstance(prov, Mapping) and ("training_set_overlap" in prov),
            ),
        )

    if p.suffix == ".parquet":
        from .modular_sources import read_observations_parquet

        for idx, obs in enumerate(read_observations_parquet(p)):
            m0 = obs.mhc[0] if obs.mhc else None
            if m0 is None:
                continue
            cls_s = str(m0.class_override or m0.mhc_class or "I").strip().upper()
            cls_s = "II" if cls_s in ("II", "2") else "I"
            if allowed and cls_s not in allowed:
                continue
            q = normalize_qualifier_strict(obs.qualifier) or "="
            v_nm_p: float | None = None
            if obs.value is not None and math.isfinite(float(obs.value)) and float(obs.value) > 0:
                try:
                    v_nm_p = float(
                        convert_measurement_to_canonical(
                            str(obs.endpoint or "").lower(), float(obs.value), str(obs.unit or "nM")
                        )[0]
                    )
                except ValueError:
                    v_nm_p = float(obs.value)
            prov_o = obs.provenance or {}
            am_o = obs.assay_method
            if isinstance(am_o, Mapping):
                am_parts = (
                    str(am_o.get("preparation") or "").strip(),
                    str(am_o.get("mechanism") or "").strip(),
                    str(am_o.get("detector") or "").strip(),
                )
            elif am_o is not None:
                am_parts = (
                    str(getattr(am_o, "preparation", "") or "").strip(),
                    str(getattr(am_o, "mechanism", "") or "").strip(),
                    str(getattr(am_o, "detector", "") or "").strip(),
                )
            else:
                am_parts = ("", "", "")
            assay_m = "/".join(part for part in am_parts if part)
            raw_r = (
                prov_o.get("raw_record") if isinstance(prov_o.get("raw_record"), Mapping) else {}
            )
            pmid_o = str((raw_r or {}).get("pmid") or "").strip()
            if pmid_o.endswith(".0"):
                pmid_o = pmid_o[:-2]
            study_o = str(prov_o.get("study_id") or (f"pmid:{pmid_o}" if pmid_o else "")).strip()
            m_prov_o = m0.provenance or {}
            out.append(
                CandidateMeasurement(
                    record_id=str(obs.observation_id or f"canon_{idx}"),
                    peptide=_norm_pep(obs.peptide),
                    mhc_class=cls_s,
                    mhc_chain1=str(m0.groove1 or "").strip().upper(),
                    mhc_chain2=str(m0.groove2 or "").strip().upper(),
                    mhc_label=str(
                        m_prov_o.get("reported_restriction") or m_prov_o.get("allele") or ""
                    ).strip(),
                    endpoint=str(obs.endpoint or "").strip().lower(),
                    value=v_nm_p,
                    qualifier=q,
                    unit="nM",
                    assay_method=assay_m,
                    study_id=study_o,
                    pmid=pmid_o,
                    peptide_proforma=_norm_pep(obs.peptide),
                    training_set_overlap=_format_overlap_provenance(
                        prov_o.get("training_set_overlap") if isinstance(prov_o, Mapping) else None,
                        audited=isinstance(prov_o, Mapping) and ("training_set_overlap" in prov_o),
                    ),
                )
            )
        return out

    opener = gzip.open if p.name.endswith(".gz") else open
    with opener(p, "rt", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if not line.strip():
                continue
            rec = _from_dict(json.loads(line), idx)
            if rec is not None:
                out.append(rec)
    return out


def save_peptide_family_panel(
    panel: PeptideFamilyPanelResult,
    out_dir: str | Path,
) -> tuple[Path, Path]:
    """Save the recovered + canonical validation panel Parquet and versioned JSON manifest."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for role, recs in (
        ("canonical", panel.canonical_records),
        ("recovered", panel.recovered_records),
    ):
        for r in recs:
            pep_n = _norm_pep(r.peptide)
            rows.append(
                {
                    "panel_role": role,
                    "record_id": r.record_id,
                    "peptide": pep_n,
                    "peptide_proforma": r.peptide_proforma or pep_n,
                    "peptide_family_id": panel.family_map.get(pep_n, ""),
                    "mhc_class": r.mhc_class,
                    "mhc_label": r.mhc_label,
                    "mhc_chain1": r.mhc_chain1,
                    "mhc_chain2": r.mhc_chain2,
                    "endpoint": r.endpoint,
                    "value_nm": r.value,
                    "qualifier": r.qualifier,
                    "unit": r.unit,
                    "is_below_lod": r.is_below_lod,
                    "lod_value_nm": r.lod_value,
                    "assay_method": r.assay_method,
                    "study_id": r.study_id,
                    "pmid": r.pmid,
                    "training_set_overlap": r.training_set_overlap,
                    "is_external_predictor_disjoint": r.is_external_predictor_disjoint(),
                }
            )

    schema = pa.schema(
        [
            ("panel_role", pa.string()),
            ("record_id", pa.string()),
            ("peptide", pa.string()),
            ("peptide_proforma", pa.string()),
            ("peptide_family_id", pa.string()),
            ("mhc_class", pa.string()),
            ("mhc_label", pa.string()),
            ("mhc_chain1", pa.string()),
            ("mhc_chain2", pa.string()),
            ("endpoint", pa.string()),
            ("value_nm", pa.float64()),
            ("qualifier", pa.string()),
            ("unit", pa.string()),
            ("is_below_lod", pa.bool_()),
            ("lod_value_nm", pa.float64()),
            ("assay_method", pa.string()),
            ("study_id", pa.string()),
            ("pmid", pa.string()),
            ("training_set_overlap", pa.string()),
            ("is_external_predictor_disjoint", pa.bool_()),
        ]
    )
    pq_path = d / "peptide_family_val_panel.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), pq_path)
    man_path = d / "expansion_manifest.json"
    man_path.write_text(
        json.dumps(panel.manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return pq_path, man_path


def build_v2_pmhc_peptide_family_panel(
    release_dir: str | Path,
    provenance_index: ProvenanceProtectedIndex,
    *,
    target_mhc_classes: Iterable[str] = ("II",),
    policy: Any | None = None,
    extra_existing_validation: Sequence[CandidateMeasurement] = (),
    include_hitlist_validation_split: bool = True,
    out_dir: str | Path | None = None,
) -> PeptideFamilyPanelResult:
    """Build the #289 peptide-family validation panel directly from a Hitlist v2 release.

    Strictly preserves ``test_accessed = False`` and canonical validation membership while
    rechecking every validation-excluded candidate against ALL retained training streams and
    paired contrasts (A-B-C non-transitivity bridge guard).
    """
    from dataclasses import replace

    from .hitlist_v2_loader import (
        HitlistV2LoadPolicy,
        HitlistV2SharedContext,
        _classify_mhc_class_array,
        load_hitlist_v2_release,
    )

    allowed_classes = {str(c).strip().upper() for c in target_mhc_classes if str(c).strip()}
    base_pol = (
        policy
        if policy is not None
        else HitlistV2LoadPolicy(
            splits=("train",),
            allow_test_split=False,
            il_holdout_modalities=(
                "antigen_processing",
                "yeast_display_binding",
                "nk_receptor_binding",
            ),
        )
    )
    if bool(base_pol.allow_test_split):
        raise ValueError("build_v2_pmhc_peptide_family_panel requires allow_test_split=False.")
    train_pol = replace(base_pol, splits=("train",), allow_test_split=False)

    ctx = HitlistV2SharedContext.open(release_dir)
    # 1. Load ACTUAL retained training inputs across all streams + paired contrasts
    train_export = load_hitlist_v2_release(
        release_dir,
        policy=train_pol,
        protected=provenance_index.to_class_separated_protected_index(),
        shared_ctx=ctx,
    )
    if bool(train_export.test_accessed):
        raise AssertionError("Sealed TEST split must never be accessed.")

    ret_c1: set[str] = set()
    ret_c2: set[str] = set()
    ret_shared: set[str] = set()
    stream_audit: dict[str, int] = {}

    for sname, pool in train_export.streams.items():
        tbl = getattr(getattr(pool, "_row_store", None), "_table", None)
        if tbl is None or int(tbl.num_rows) == 0 or "peptide" not in tbl.schema.names:
            continue
        peps_u = {_norm_pep(p) for p in tbl["peptide"].to_pylist() if _norm_pep(p)}
        stream_audit[sname] = len(peps_u)
        if sname.startswith("class1_") or sname == "nk_receptor_binding":
            ret_c1.update(peps_u)
        elif sname.startswith("class2_"):
            ret_c2.update(peps_u)
        elif sname in ("peptide_mhc_stability", "yeast_display_binding", "paired_tcr_recognition"):
            has_m, is_c2 = _classify_mhc_class_array(tbl, ctx.mhc_by_id)
            raw_ps = tbl["peptide"].to_pylist()
            for p_s, hm, c2 in zip(raw_ps, has_m, is_c2, strict=True):
                pn = _norm_pep(p_s or "")
                if not pn:
                    continue
                if not hm:
                    ret_shared.add(pn)
                elif c2:
                    ret_c2.add(pn)
                else:
                    ret_c1.add(pn)
        else:
            # Shared / untyped / processing / bulk / MS-physics streams bridge BOTH classes!
            ret_shared.update(peps_u)

    ctbl = train_export.contrasts_table
    n_contrast_peps = 0
    if ctbl is not None and int(ctbl.num_rows) > 0 and "peptide" in ctbl.schema.names:
        c_peps = {_norm_pep(p) for p in ctbl["peptide"].to_pylist() if _norm_pep(p)}
        ret_shared.update(c_peps)
        n_contrast_peps = len(c_peps)
    stream_audit["paired_comparisons_contrasts"] = n_contrast_peps

    # 2. Extract eligible un-embargoed train candidates and existing validation rows
    train_cands, pre_excl = _extract_v2_pmhc_quant_candidates(
        ctx,
        policy=train_pol,
        split_name="train",
        target_mhc_classes=allowed_classes,
    )
    existing_val: list[CandidateMeasurement] = list(extra_existing_validation)
    n_hitlist_val = 0
    if include_hitlist_validation_split:
        hl_val, _ = _extract_v2_pmhc_quant_candidates(
            ctx,
            policy=train_pol,
            split_name="validation",
            target_mhc_classes=allowed_classes,
        )
        n_hitlist_val = len(hl_val)
        existing_val.extend(hl_val)

    # 3. Run fail-closed provenance + A-B-C bridge + deduplication recovery
    res = recover_peptide_family_validation_panel(
        train_candidates=train_cands,
        existing_validation=existing_val,
        provenance_index=provenance_index,
        retained_training_peptides_cls1=ret_c1,
        retained_training_peptides_cls2=ret_c2,
        retained_training_peptides_shared=ret_shared,
        target_mhc_classes=allowed_classes,
        min_peptide_len=int(train_pol.min_peptide_len),
    )

    # Merge pre-filter quality exclusions into manifest cleanly
    merged_excl = dict(res.manifest.get("excluded_by_reason") or {})
    for k, v in pre_excl.items():
        merged_excl[k] = merged_excl.get(k, 0) + int(v)
    res.manifest["excluded_by_reason"] = dict(sorted(merged_excl.items()))
    res.manifest["release_dir"] = str(Path(release_dir).resolve())
    res.manifest["release_manifest_version"] = ctx.manifest.get(
        "release_version"
    ) or ctx.manifest.get("version")
    res.manifest["existing_validation_sources"] = {
        "extra_canonical_rows": len(extra_existing_validation),
        "hitlist_validation_rows": n_hitlist_val,
    }
    res.manifest["retained_training_audit"] = {
        "unique_peptides_cls1_only": len(ret_c1),
        "unique_peptides_cls2_only": len(ret_c2),
        "unique_peptides_shared_all_classes": len(ret_shared),
        "per_stream_unique_peptides": dict(sorted(stream_audit.items())),
    }
    res.manifest["provenance_index_counts"] = {
        "validation_cls1": len(provenance_index.val_cls1.exact),
        "validation_cls2": len(provenance_index.val_cls2.exact),
        "sealed_cls1": len(provenance_index.sealed_cls1.exact),
        "sealed_cls2": len(provenance_index.sealed_cls2.exact),
        "unknown_cls1": len(provenance_index.unknown_cls1.exact),
        "unknown_cls2": len(provenance_index.unknown_cls2.exact),
    }

    if out_dir is not None:
        save_peptide_family_panel(res, out_dir)
    return res


__all__ = [
    "CandidateMeasurement",
    "ExclusionClassification",
    "PEPTIDE_FAMILY_PANEL_SCHEMA",
    "PROVENANCE_SIDECAR_SCHEMA_V2",
    "PeptideFamilyPanelResult",
    "ProvenanceProtectedIndex",
    "assign_peptide_families",
    "build_v2_pmhc_peptide_family_panel",
    "evaluate_peptide_family_panel",
    "load_canonical_validation_measurements",
    "recover_peptide_family_validation_panel",
    "save_peptide_family_panel",
]
