"""Source-preserving inequalities and study-scoped floor/ceiling review.

Panel rules identify statistical censoring assumptions, not confirmed protocols.
Their frozen decisions can be applied by the same admission adapter as explicit
source qualifiers. No rule uses model predictions or universal nM thresholds.
"""

from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import math
import re
import unicodedata


POLICY = "presto.measurement-curation.v1"
_DEGREE_OR_SUFFIX = frozenset(
    {
        "phd",
        "md",
        "msc",
        "ms",
        "bs",
        "ba",
        "ma",
        "mph",
        "dvm",
        "dds",
        "dr",
        "prof",
        "jr",
        "sr",
        "ii",
        "iii",
        "iv",
        "2nd",
        "3rd",
    }
)


def _fold_ascii(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in norm if not unicodedata.combining(ch))


def _parse_author_identities(authors_raw: str) -> list[tuple[str, str]]:
    """Parse an author list into normalized ``(first_initial, surname)`` pairs."""
    s = _fold_ascii(str(authors_raw or "")).strip()
    if not s:
        return []
    # Strip dotted degrees/titles before splitting on commas
    s = re.sub(
        r"\b(?:Ph\.?\s*D\.?|M\.?\s*D\.?|M\.?\s*Sc\.?|B\.?\s*Sc\.?|M\.?\s*P\.?\s*H\.?)\b",
        "",
        s,
        flags=re.IGNORECASE,
    )
    if ";" in s:
        raw_parts = [p.strip() for p in s.split(";")]
    else:
        # Replace " and " with comma before splitting
        raw_parts = [p.strip() for p in re.split(r"\s+and\s+|,", s) if p.strip()]
    identities: list[tuple[str, str]] = []
    for part in raw_parts:
        if not part:
            continue
        # Handle "Surname, Given" inside semicolon-delimited strings
        if "," in part:
            chunks = [c.strip() for c in part.split(",") if c.strip()]
            tokens_left = [
                t.lower()
                for t in re.findall(r"[A-Za-z]+", chunks[0])
                if t.lower() not in _DEGREE_OR_SUFFIX
            ]
            tokens_right = [
                t.lower()
                for t in re.findall(r"[A-Za-z]+", " ".join(chunks[1:]))
                if t.lower() not in _DEGREE_OR_SUFFIX
            ]
            if tokens_left and tokens_right:
                identities.append((tokens_right[0][0], tokens_left[-1]))
                continue
        tokens = [
            t.lower() for t in re.findall(r"[A-Za-z]+", part) if t.lower() not in _DEGREE_OR_SUFFIX
        ]
        if not tokens:
            continue
        if len(tokens) == 1:
            identities.append(("", tokens[0]))
        else:
            identities.append((tokens[0][0], tokens[-1]))
    return identities


@lru_cache(maxsize=16384)
def _infer_lab_key_str(authors: str) -> str | None:
    ids = _parse_author_identities(authors)
    if not ids:
        return None
    id_set = set(ids)
    # Recognize high-volume multi-study MHC binding assay cores even on
    # collaborative submissions where a clinical/virology PI is last author.
    if ("j", "sidney") in id_set and (("a", "sette") in id_set or ("b", "peters") in id_set):
        return "lab:sette_sidney"
    if ("s", "buus") in id_set:
        return "lab:buus"
    first_init, surname = ids[-1]
    if not surname:
        return None
    return f"lab:{first_init}.{surname}" if first_init else f"lab:{surname}"


def infer_lab_key(raw: dict) -> str | None:
    """Derive a stable per-lab identifier from ``reference_authors``.

    Groups multiple papers/submissions from the same experimental binding lab so
    explicit censoring bounds and protocol ceilings/floors can inform unlabeled
    submissions from the same lab and assay. Recognizes high-volume multi-study
    binding assay core labs when they appear as co-authors on collaborative
    submissions (e.g. Sidney/Sette, Buus), and otherwise uses the normalized
    senior (last) author ``(first_initial, surname)``.
    """
    authors = raw.get("reference_authors")
    if not isinstance(authors, str) or not authors.strip():
        return None
    return _infer_lab_key_str(authors)


CONCENTRATION_RESPONSES = frozenset(
    {
        "half maximal inhibitory concentration (IC50)",
        "dissociation constant KD",
        "half maximal effective concentration (EC50)",
        "dissociation constant KD (~IC50)",
        "dissociation constant KD (~EC50)",
    }
)
NM = {"pM": 0.001, "nM": 1.0, "uM": 1000.0, "mM": 1e6, "M": 1e9}
_NUMBER = re.compile(r"\s*(<=|>=|=|<|>)?\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*")
_FINGERPRINT_FIELDS = (
    "assay_iri",
    "reference_iri",
    "pmid",
    "peptide",
    "mhc_restriction",
    "mhc_class",
    "assay_method",
    "response_measured",
    "measurement_units",
    "quantitative_value",
    "quantitative_measurement",
    "measurement_inequality",
    "qualitative_measurement",
)


class MeasurementCurationError(ValueError):
    pass


def source_fingerprint(raw):
    return hashlib.sha256(
        json.dumps(
            {key: raw.get(key) for key in _FINGERPRINT_FIELDS},
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def reported_measurement(raw):
    """Reconcile a literal value and qualifier without assuming blank means exact."""
    value = raw.get("quantitative_value")
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise MeasurementCurationError("nonfinite_or_nonnumeric_measurement")
    text = raw.get("quantitative_measurement")
    match = (
        _NUMBER.fullmatch(text.replace("≤", "<=").replace("≥", ">="))
        if isinstance(text, str)
        else None
    )
    if match is None or float(match[2]) != value:
        raise MeasurementCurationError("raw_numeric_or_qualifier_disagreement")
    original = raw.get("measurement_inequality")
    reported = (
        original.strip().replace("≤", "<=").replace("≥", ">=")
        if isinstance(original, str)
        else original
    )
    if reported not in (None, "", "=", "<", "<=", ">", ">="):
        raise MeasurementCurationError("unsupported_measurement_qualifier")
    embedded = match[1]
    if reported and embedded and reported != embedded:
        raise MeasurementCurationError("conflicting_reported_qualifiers")
    effective = reported or embedded or "="
    return dict(
        policy=POLICY,
        reported_qualifier=original,
        numeric_text_qualifier=embedded,
        effective_qualifier=effective,
        status="reported" if reported or embedded else "unspecified_assumed_exact",
        basis="structured_qualifier"
        if reported
        else "numeric_text"
        if embedded
        else "missing_qualifier_convention",
    )


@dataclass(frozen=True)
class CensorDecision:
    assay_iri: str
    source_sha256: str
    qualifier: str | None
    status: str
    evidence: dict
    policy: str = POLICY

    def __post_init__(self):
        if not self.assay_iri or not re.fullmatch(r"[0-9a-f]{64}", self.source_sha256):
            raise ValueError("censor decision requires source identity and fingerprint")
        if self.policy != POLICY or self.status not in (
            "source_confirmed",
            "inferred_panel_limit",
            "needs_review",
        ):
            raise ValueError("unsupported censor decision policy/status")
        if (self.status == "needs_review") != (self.qualifier is None):
            raise ValueError("unresolved censor review cannot assert a qualifier")
        if self.qualifier is not None and self.qualifier not in ("<", "<=", ">", ">="):
            raise ValueError("censor review requires an inequality")
        if not isinstance(self.evidence, dict) or not self.evidence:
            raise ValueError("censor review requires evidence")
        if self.status == "source_confirmed" and any(
            not isinstance(self.evidence.get(k), str) or not self.evidence[k].strip()
            for k in ("reference", "locator")
        ):
            raise ValueError("confirmed censoring requires a source reference and locator")


def curated_measurement(raw, decision=None):
    result = reported_measurement(raw)
    if decision is None:
        return result
    if not isinstance(decision, CensorDecision):
        raise MeasurementCurationError("untyped_censor_decision")
    if decision.assay_iri != raw.get("assay_iri") or decision.source_sha256 != source_fingerprint(
        raw
    ):
        raise MeasurementCurationError("censor_review_source_changed")
    # Preserve explicit inequalities, including their original strictness.
    if result["effective_qualifier"] != "=":
        raise MeasurementCurationError("censor_review_changes_reported_bound")
    if decision.status == "needs_review":
        raise MeasurementCurationError("suspected_assay_limit_requires_review")
    return {
        **result,
        "effective_qualifier": decision.qualifier,
        "status": decision.status,
        "basis": "frozen_censor_review",
        "review": asdict(decision),
    }


def assay_method_context(raw):
    """Reported quantity and unreviewed method are independent provenance axes."""
    method = raw.get("assay_method") or ""
    parts = method.split("/")
    conflict = "12135423" in (raw.get("assay_comments") or "") and parts[1:] == [
        "competitive",
        "fluorescence",
    ]
    return dict(
        reported_method=method,
        reported_quantity=raw.get("response_measured"),
        preparation=parts[0] or "unknown",
        mechanism=parts[1] if len(parts) > 1 else "unknown",
        detector="/".join(parts[2:]) if len(parts) > 2 else "unknown",
        review_status="protocol_citation_conflict" if conflict else "source_tag_unreviewed",
        issue="https://github.com/pirl-unc/hitlist/issues/871" if conflict else None,
        quantity_establishes_direct_method=False,
    )


@dataclass(frozen=True)
class CensorScreenPolicy:
    min_panel_rows: int = 20
    min_heap_rows: int = 5
    min_heap_fraction: float = 0.1
    inference_heap_fraction: float = 0.2
    min_qualitative_agreement: float = 0.8
    min_distinct_values: int = 3
    floor_gap_ratio: float = 4.0
    scope: str = "study"  # "study" | "lab_and_study"
    stratify_by_peptide_length: bool = False
    max_beyond_fraction: float = 0.0
    min_heap_spike_ratio: float | None = None
    min_spike_qualitative_agreement: float = 0.9
    min_lab_assay_alleles: int = 2
    min_lab_assay_qualitative_agreement: float = 0.95

    @classmethod
    def lab_assay_default(cls) -> "CensorScreenPolicy":
        """Canonical per-lab & per-study length-aware censoring policy.

        Shares explicit bounds and extreme-heap evidence across submissions from
        the same lab and assay while remaining 100% scale-invariant (no universal
        nM cutoffs, never overriding explicit inequalities). Requires continuous
        resolution (``min_distinct_values=8``) so coarse 3–5 bucket discrete
        dilution grids are never misclassified as assay floors.
        """
        return cls(
            min_panel_rows=20,
            min_heap_rows=5,
            min_heap_fraction=0.05,
            inference_heap_fraction=0.20,
            min_qualitative_agreement=0.80,
            min_distinct_values=8,
            floor_gap_ratio=4.0,
            scope="lab_and_study",
            stratify_by_peptide_length=True,
            max_beyond_fraction=0.02,
            min_heap_spike_ratio=5.0,
            min_spike_qualitative_agreement=0.90,
            min_lab_assay_alleles=2,
            min_lab_assay_qualitative_agreement=0.95,
        )

    def __post_init__(self):
        if self.min_panel_rows < 1 or self.min_heap_rows < 1 or self.min_distinct_values < 2:
            raise ValueError("invalid censor screen support")
        if not (0 < self.min_heap_fraction <= self.inference_heap_fraction <= 1):
            raise ValueError("invalid heap fractions")
        if not 0.5 < self.min_qualitative_agreement <= 1 or self.floor_gap_ratio <= 1:
            raise ValueError("invalid limit inference support")
        if self.scope not in ("study", "lab_and_study"):
            raise ValueError("unsupported censor screen scope")
        if not (0.0 <= self.max_beyond_fraction < 0.25):
            raise ValueError("max_beyond_fraction must be in [0, 0.25)")
        if self.min_heap_spike_ratio is not None and self.min_heap_spike_ratio <= 1.0:
            raise ValueError("min_heap_spike_ratio must be > 1.0")
        if not (0.5 < self.min_spike_qualitative_agreement <= 1.0):
            raise ValueError("invalid min_spike_qualitative_agreement")
        if self.min_lab_assay_alleles < 2:
            raise ValueError("min_lab_assay_alleles must be >= 2")
        if not (0.5 < self.min_lab_assay_qualitative_agreement <= 1.0):
            raise ValueError("invalid min_lab_assay_qualitative_agreement")


_SCOPE_PRIORITY = {
    "study_len": 0,
    "study": 1,
    "lab_allele_len": 2,
    "lab_allele": 3,
    "lab_assay_len": 4,
    "lab_assay": 5,
}


def _evaluate_panel_extremes(
    scope_name: str,
    panel_key: tuple,
    rows: list[dict],
    policy: CensorScreenPolicy,
    policy_dict: dict,
    *,
    is_assay_wide: bool = False,
) -> tuple[list[tuple[str, CensorDecision]], list[dict]]:
    if len(rows) < policy.min_panel_rows:
        return [], []
    by_val: dict[float, list[dict]] = defaultdict(list)
    for r in rows:
        by_val[r["value"]].append(r)
    values = sorted(by_val.keys())
    if len(values) < policy.min_distinct_values:
        return [], []

    n_rows = len(rows)
    max_beyond = int(math.floor(policy.max_beyond_fraction * n_rows))
    out_decisions: list[tuple[str, CensorDecision]] = []
    out_audit: list[dict] = []

    for direction in ("floor", "ceiling"):
        ordered = values if direction == "floor" else list(reversed(values))
        beyond_count = 0
        for idx, value in enumerate(ordered):
            if beyond_count > max_beyond:
                break
            at_value = by_val[value]
            exact = [r for r in at_value if r["qualifier"] == "="]
            fraction = len(exact) / n_rows
            meets_heap = len(exact) >= policy.min_heap_rows and fraction >= policy.min_heap_fraction
            # Also allow smaller fraction if explicit same-direction bounds exist at exact value
            same = ("<", "<=") if direction == "floor" else (">", ">=")
            opposite = (">", ">=") if direction == "floor" else ("<", "<=")
            same_bounds = sum(r["qualifier"] in same for r in at_value)
            opposite_bounds = sum(r["qualifier"] in opposite for r in at_value)
            if not meets_heap and not (
                policy.scope == "lab_and_study"
                and not is_assay_wide
                and same_bounds >= 1
                and len(exact) >= 1
            ):
                beyond_count += len(at_value)
                continue

            if idx + 1 >= len(ordered):
                beyond_count += len(at_value)
                continue
            neighbor_val = ordered[idx + 1]
            neighbor_count = len(by_val[neighbor_val])
            gap = (neighbor_val / value) if direction == "floor" else (value / neighbor_val)
            spike_ratio = len(exact) / max(1, neighbor_count)

            label = "positive" if direction == "floor" else "negative"
            agree = sum(r["qualitative"].startswith(label) for r in exact) / len(exact)

            if is_assay_wide:
                alleles_at_val = {r["allele"] for r in at_value}
                if len(alleles_at_val) < policy.min_lab_assay_alleles:
                    beyond_count += len(at_value)
                    continue
                if opposite_bounds > 0 or agree < policy.min_lab_assay_qualitative_agreement:
                    beyond_count += len(at_value)
                    continue
                pos_high_frac = sum(r["qualitative"] == "positive-high" for r in exact) / len(exact)
                spike_ok = (
                    policy.min_heap_spike_ratio is not None
                    and spike_ratio >= policy.min_heap_spike_ratio
                    and (
                        direction == "ceiling"
                        or pos_high_frac >= 0.80
                        or not any(r["qualitative"] for r in exact)
                    )
                )
                if not (same_bounds > 0 or spike_ok):
                    beyond_count += len(at_value)
                    continue
                inferred = True
            else:
                qualitative_support = (
                    fraction >= policy.inference_heap_fraction
                    and agree >= policy.min_qualitative_agreement
                    and (
                        direction == "ceiling"
                        or (
                            gap >= policy.floor_gap_ratio
                            and (policy.min_heap_spike_ratio is None or spike_ratio >= 2.0)
                        )
                    )
                )
                spike_support = (
                    policy.min_heap_spike_ratio is not None
                    and len(exact) >= policy.min_heap_rows
                    and spike_ratio >= policy.min_heap_spike_ratio
                    and agree >= policy.min_spike_qualitative_agreement
                    and (
                        direction == "ceiling"
                        or any(r["qualitative"] == "positive-high" for r in exact)
                        or not any(r["qualitative"] for r in exact)
                    )
                )
                has_qual = any(r["qualitative"] for r in exact)
                explicit_support = same_bounds > 0 and (
                    agree >= policy.min_qualitative_agreement if has_qual else True
                )
                inferred = not opposite_bounds and (
                    explicit_support or qualitative_support or spike_support
                )

            evidence = dict(
                panel=list(panel_key),
                scope=scope_name,
                direction=direction,
                value_nM=value,
                panel_rows=n_rows,
                exact_heap_rows=len(exact),
                heap_fraction=fraction,
                beyond_rows=beyond_count,
                same_direction_explicit_bounds=same_bounds,
                opposite_direction_bounds=opposite_bounds,
                qualitative_agreement=agree,
                neighbor_gap_ratio=gap,
                heap_spike_ratio=spike_ratio,
                screen_policy=policy_dict,
                interpretation="Statistical source-panel inference; not a verified assay protocol.",
            )
            status = "inferred_panel_limit" if inferred else "needs_review"
            qualifier = ("<=" if direction == "floor" else ">=") if inferred else None
            out_audit.append({**evidence, "status": status, "effective_qualifier": qualifier})
            for row in exact:
                sha = row["source_sha256"]
                if sha is None:
                    sha = source_fingerprint(row["raw"])
                    row["source_sha256"] = sha
                out_decisions.append(
                    (
                        row["assay_iri"],
                        CensorDecision(
                            row["assay_iri"],
                            sha,
                            qualifier,
                            status,
                            evidence,
                        ),
                    )
                )
            beyond_count += len(at_value)
            # Only consider the outermost valid extreme per direction
            if inferred:
                break
    return out_decisions, out_audit


def screen_censoring(records, policy=None):
    """Freeze source-fingerprinted decisions using a caller-declared source scope.

    Returns decisions and a compact panel audit. An isolated repeated internal
    value is retained as exact. Extreme heaps with insufficient directional
    evidence require review. Strong statistical floors/ceilings use inclusive
    inequalities and remain explicitly inferred. Explicit bounds are unchanged.

    With ``policy=CensorScreenPolicy.lab_assay_default()``, additionally screens
    peptide-length-stratified panels (catching mass-concentration ceilings that
    scale as ``1 / len(peptide)``) and same-lab panels (so explicit bounds or
    clamped assay floors/ceilings transfer across papers from the same lab and
    assay method).
    """
    policy = CensorScreenPolicy() if policy is None else policy
    parsed_rows: list[dict] = []
    seen = set()
    for raw in records:
        if (
            raw.get("response_measured") not in CONCENTRATION_RESPONSES
            or raw.get("measurement_units") not in NM
        ):
            continue
        parsed = reported_measurement(raw)
        value = raw["quantitative_value"] * NM[raw["measurement_units"]]
        if value <= 0:
            continue
        identity = raw.get("assay_iri")
        study = raw.get("reference_iri") or raw.get("pmid")
        if (
            not identity
            or not study
            or not raw.get("mhc_restriction")
            or not raw.get("assay_method")
        ):
            continue
        if identity in seen:
            raise MeasurementCurationError("duplicate_assay_identity_in_censor_screen")
        seen.add(identity)
        pep = raw.get("peptide") or ""
        parsed_rows.append(
            dict(
                assay_iri=identity,
                source_sha256=None,
                raw=raw,
                study=str(study),
                lab=infer_lab_key(raw) if policy.scope == "lab_and_study" else None,
                mhc_class=raw.get("mhc_class"),
                allele=raw["mhc_restriction"],
                method=raw["assay_method"],
                response=raw["response_measured"],
                pep_len=len(pep) if isinstance(pep, str) and pep else None,
                value=value,
                qualifier=parsed["effective_qualifier"],
                qualitative=(raw.get("qualitative_measurement") or "").lower(),
            )
        )

    policy_dict = asdict(policy)
    scope_panels: list[tuple[str, bool, dict[tuple, list[dict]]]] = []
    # 1. Study-scoped panels (always run)
    if policy.stratify_by_peptide_length:
        p_study_len: dict[tuple, list[dict]] = defaultdict(list)
        for r in parsed_rows:
            if r["pep_len"] is not None:
                p_study_len[
                    (
                        r["study"],
                        r["mhc_class"],
                        r["allele"],
                        r["method"],
                        r["response"],
                        r["pep_len"],
                    )
                ].append(r)
        scope_panels.append(("study_len", False, p_study_len))

    p_study: dict[tuple, list[dict]] = defaultdict(list)
    for r in parsed_rows:
        p_study[(r["study"], r["mhc_class"], r["allele"], r["method"], r["response"])].append(r)
    scope_panels.append(("study", False, p_study))

    # 2. Lab-scoped panels (when scope == "lab_and_study")
    if policy.scope == "lab_and_study":
        if policy.stratify_by_peptide_length:
            p_lab_al_len: dict[tuple, list[dict]] = defaultdict(list)
            for r in parsed_rows:
                if r["lab"] and r["pep_len"] is not None:
                    p_lab_al_len[
                        (
                            r["lab"],
                            r["mhc_class"],
                            r["allele"],
                            r["method"],
                            r["response"],
                            r["pep_len"],
                        )
                    ].append(r)
            scope_panels.append(("lab_allele_len", False, p_lab_al_len))

        p_lab_al: dict[tuple, list[dict]] = defaultdict(list)
        for r in parsed_rows:
            if r["lab"]:
                p_lab_al[
                    (r["lab"], r["mhc_class"], r["allele"], r["method"], r["response"])
                ].append(r)
        scope_panels.append(("lab_allele", False, p_lab_al))

        if policy.stratify_by_peptide_length:
            p_lab_assay_len: dict[tuple, list[dict]] = defaultdict(list)
            for r in parsed_rows:
                if r["lab"] and r["pep_len"] is not None:
                    p_lab_assay_len[
                        (r["lab"], r["mhc_class"], r["method"], r["response"], r["pep_len"])
                    ].append(r)
            scope_panels.append(("lab_assay_len", True, p_lab_assay_len))

        p_lab_assay: dict[tuple, list[dict]] = defaultdict(list)
        for r in parsed_rows:
            if r["lab"]:
                p_lab_assay[(r["lab"], r["mhc_class"], r["method"], r["response"])].append(r)
        scope_panels.append(("lab_assay", True, p_lab_assay))

    candidates: dict[str, list[CensorDecision]] = defaultdict(list)
    audit: list[dict] = []
    for scope_name, is_assay_wide, panels in scope_panels:
        for panel_key, rows in panels.items():
            decs, aud = _evaluate_panel_extremes(
                scope_name, panel_key, rows, policy, policy_dict, is_assay_wide=is_assay_wide
            )
            audit.extend(aud)
            for iri, dec in decs:
                candidates[iri].append(dec)

    decisions: dict[str, CensorDecision] = {}
    for iri, dec_list in candidates.items():
        inferred_list = [d for d in dec_list if d.status == "inferred_panel_limit"]
        if inferred_list:
            quals = {d.qualifier for d in inferred_list}
            if len(quals) > 1:
                # Conflicting directions across scopes -> defer to needs_review
                first = inferred_list[0]
                decisions[iri] = CensorDecision(
                    iri,
                    first.source_sha256,
                    None,
                    "needs_review",
                    {
                        **first.evidence,
                        "conflict_scopes": [d.evidence.get("scope") for d in inferred_list],
                    },
                )
            else:
                inferred_list.sort(
                    key=lambda d: _SCOPE_PRIORITY.get(str(d.evidence.get("scope", "study")), 99)
                )
                decisions[iri] = inferred_list[0]
        else:
            dec_list.sort(
                key=lambda d: _SCOPE_PRIORITY.get(str(d.evidence.get("scope", "study")), 99)
            )
            decisions[iri] = dec_list[0]
    return decisions, audit


@dataclass(frozen=True)
class SharedLimitPolicy:
    min_source_components: int = 3
    min_explicit_bound_components: int = 2
    min_affected_rows: int = 100
    min_directional_agreement: float = 0.95

    def __post_init__(self):
        if (
            self.min_source_components < 3
            or self.min_explicit_bound_components < 2
            or self.min_affected_rows < 100
            or not 0.95 <= self.min_directional_agreement <= 1
        ):
            raise ValueError("shared-limit evidence must be stricter than local screening")


def summarize_shared_limits(panels, source_components, verified_protocols=None, policy=None):
    """Summarize independent support; never issue or transfer a censor decision.

    Maps use the complete local panel tuple as key. A verified protocol mapping
    supplies ``family``, ``reference`` and ``locator``; raw assay tags alone do
    not establish equivalence. Missing component identities cannot count as
    independent sources. Explicit bounds in a panel support its direction but
    do not establish that every exact observation there was censored.
    """
    policy = SharedLimitPolicy() if policy is None else policy
    verified_protocols = verified_protocols or {}
    grouped = defaultdict(list)
    for panel in panels:
        key = tuple(panel["panel"])
        review = verified_protocols.get(key)
        verified = isinstance(review, dict) and all(
            isinstance(review.get(k), str) and review[k].strip()
            for k in ("family", "reference", "locator")
        )
        family = review["family"] if verified else key[3]
        group = (panel["direction"], panel["value_nM"], family, key[4], verified)
        grouped[group].append((panel, source_components.get(key)))
    result = []
    for (direction, value, family, quantity, verified), entries in sorted(grouped.items()):
        sources = {component for _, component in entries if component}
        explicit = {
            component
            for panel, component in entries
            if component and panel["same_direction_explicit_bounds"] > 0
        }
        affected = sum(p["exact_heap_rows"] for p, _ in entries)
        concordance = (
            sum(p["exact_heap_rows"] * p["qualitative_agreement"] for p, _ in entries) / affected
        )
        conflicts = sum(p["opposite_direction_bounds"] for p, _ in entries)
        gates = dict(
            independent_sources=len(sources) >= policy.min_source_components,
            explicit_bound_sources=len(explicit) >= policy.min_explicit_bound_components,
            affected_rows=affected >= policy.min_affected_rows,
            directional_agreement=concordance >= policy.min_directional_agreement,
            no_opposing_bounds=conflicts == 0,
            verified_protocol_family=verified,
            complete_independence_metadata=all(c for _, c in entries),
        )
        result.append(
            dict(
                direction=direction,
                value_nM=value,
                assay_family=family,
                quantity=quantity,
                local_panels=len(entries),
                affected_rows=affected,
                independent_source_components=len(sources),
                source_components_with_explicit_bounds=len(explicit),
                directional_agreement=concordance,
                gates=gates,
                status="shared_review_candidate" if all(gates.values()) else "local_only",
                policy=asdict(policy),
                transfers_applied=0,
            )
        )
    return result
