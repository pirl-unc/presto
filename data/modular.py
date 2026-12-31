"""Versioned inputs and targets for the small, directly supervised model.

This contract is deliberately separate from legacy clipped targets. Provenance
is retained but never flattened into predictive features.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Mapping

from .assay_measurement import AssayMethod

QUANTITY_PARTS = {
    "pmhc_quantity": ("pmhc", ("pmhc",)),
    "bulk_quantity": ("bulk", ("digest", "ms_response")),
    "elution_quantity": ("cellular", ("cellular", "ms_response")),
    "ms_quantity": ("detector", ("ms_response",)),
    "digest_quantity": ("digest", ("digest",)),
    "cellular_quantity": ("cellular", ("cellular",)),
}


def quantity_domain(endpoint: str) -> str | None:
    if ":" not in endpoint:
        return None
    family, domain = endpoint.split(":", 1)
    if family not in QUANTITY_PARTS or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", domain):
        raise ValueError("unsupported quantity endpoint or domain name")
    return domain


@dataclass(frozen=True)
class QuantitativeDomain:
    quantity: str
    unit: str
    transform: str
    normalization: str
    reference: str

    def __post_init__(self):
        if any(
            not isinstance(value, str) or not value.strip()
            for value in (self.quantity, self.unit, self.normalization, self.reference)
        ):
            raise ValueError("quantity domain requires meaning, unit, normalization and reference")
        if self.transform not in ("identity", "log2", "log10"):
            raise ValueError("unsupported quantitative target transform")

    @property
    def target_space(self):
        return self.unit if self.transform == "identity" else f"{self.transform}({self.unit})"

    def convert(self, value: float, unit: str | None, encoding: str = "linear") -> float:
        if unit != self.unit:
            raise ValueError("quantitative measurement unit mismatch")
        if encoding not in ("linear", "log2", "log10") or not math.isfinite(value):
            raise ValueError("invalid quantitative value or encoding")
        if encoding == "linear":
            if self.transform == "identity":
                return float(value)
            if value <= 0:
                raise ValueError("log quantity target requires a positive measured value/bound")
            return math.log2(value) if self.transform == "log2" else math.log10(value)
        if self.transform == "identity":
            try:
                result = (2.0 if encoding == "log2" else 10.0) ** value
            except OverflowError as error:
                raise ValueError("quantity conversion exceeds floating-point range") from error
            if not math.isfinite(result) or result == 0:
                raise ValueError("quantity conversion exceeds floating-point range")
            return result
        factor = math.log(2) if encoding == "log2" else math.log(10)
        divisor = math.log(2) if self.transform == "log2" else math.log(10)
        result = value * (factor / divisor)
        if not math.isfinite(result):
            raise ValueError("nonfinite transformed quantity")
        return result

    def inverse(self, value: float) -> float | None:
        try:
            result = (
                value
                if self.transform == "identity"
                else (2.0 if self.transform == "log2" else 10.0) ** value
            )
        except OverflowError:
            return None
        return (
            result
            if math.isfinite(result) and (result != 0 or self.transform == "identity")
            else None
        )


def _ordinal_label(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value != "unknown"


@dataclass(frozen=True)
class OrdinalValue:
    """A reported level; None is unknown, not the lowest category or absence."""

    level: str | None = None
    scale: str | None = None
    evidence: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.level is None:
            if self.scale is not None:
                raise ValueError("unknown ordinal value cannot declare a known scale")
        elif (
            not _ordinal_label(self.level)
            or not isinstance(self.scale, str)
            or not self.scale.strip()
        ):
            raise ValueError("known ordinal value requires a level and scale reference")
        if not isinstance(self.evidence, dict):
            raise ValueError("ordinal evidence must be a mapping")


INTENSITY_LEVELS = ("low", "intermediate", "high")
_TCELL_TOKEN = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")


@dataclass(frozen=True)
class TCellTrack:
    """One declared counterfactual output, never an encoder input."""

    family: str
    response: str
    method: str

    def __post_init__(self):
        if any(
            not isinstance(value, str) or not _TCELL_TOKEN.fullmatch(value) for value in self.values
        ):
            raise ValueError("T-cell track axes require normalized lowercase tokens")

    @property
    def values(self) -> tuple[str, str, str]:
        return self.family, self.response, self.method

    @property
    def key(self) -> str:
        return "/".join(("tcell", *self.values))


def il_key(peptide: str) -> str:
    """Canonical MS-isobaric I/L equivalence key (replaces ``I`` with ``L``)."""
    return str(peptide or "").strip().upper().replace("I", "L")


SCHEMA = "presto.modular.observation.v1"
AA = "ACDEFGHIKLMNPQRSTVWY"
_AA_SET = frozenset(AA)
STATES = ("reference", "intact", "reduced", "lost", "unknown")
EXPOSURE_STATES = ("present", "absent", "unknown")
ROLES = ("mhc1", "mhc2", "immune", "apc", "repertoire", "tcr_a", "tcr_b", "antigen")
CORECEPTORS = ("CD4", "CD8", "both", "neither", "unknown")
DELIVERY = ("endogenous", "protein", "peptide", "preformed_pmhc", "unknown")
SOURCE_LOCALIZATIONS = (
    "cytosolic",
    "er_lumen_signal",
    "transmembrane",
    "endosomal",
    "secreted",
    "nuclear",
    "mitochondrial",
)
SOURCE_EXPRESSION_UNITS = ("tpm", "log1p_tpm")
TCELL_EXPOSURE_CONTEXTS = (
    "infection",
    "vaccination",
    "cancer",
    "autoimmunity",
    "healthy_naive",
    "allergy_or_transplant",
)
TCELL_CULTURE_PROTOCOLS = (
    "direct_ex_vivo",
    "in_vitro_restimulated",
    "in_vitro_primed",
    "clone_or_hybridoma",
)
TCELL_APC_CONTEXTS = (
    "pbmc",
    "modc",
    "b_lcl",
    "t2_tap_deficient",
    "monoallelic_line",
    "tumor_target",
    "none_multimer",
)
IDENTITY_HEADS = {
    "mhc_class": "mhc_class",
    "mhc1": "mhc_species",
    "mhc2": "mhc_species",
    "tcr_a": "tcr_species",
    "tcr_b": "tcr_species",
    "tcr_lineage": "tcr_lineage",
    "mhc_pairing": "mhc_pairing",
    "tcr_pairing": "tcr_pairing",
}


def identity_head(name: str) -> str | None:
    return "peptide_source" if name.startswith("peptide_source:") else IDENTITY_HEADS.get(name)


def identity_vocabulary(name: str, species=(), source_categories=()) -> tuple[str, ...]:
    if name.startswith("peptide_source:"):
        if name.split(":", 1)[1] not in source_categories:
            raise ValueError(f"unsupported peptide source category: {name}")
        return ("absent", "present")
    if name in ("mhc_pairing", "tcr_pairing"):
        return ("matched", "mismatched")
    if name == "mhc_class":
        return ("I", "II")
    if name == "tcr_lineage":
        return ("CD4", "CD8")
    if name in ("mhc1", "mhc2", "tcr_a", "tcr_b"):
        return tuple(species)
    raise ValueError(f"unsupported auxiliary outcome: {name}")


def has_identity_input(row: Observation, name: str) -> bool:
    """Availability of a supervised output, distinct from its label/support."""
    mhc = row.mhc[0] if len(row.mhc) == 1 else None
    if name in ("mhc1", "mhc2"):
        return bool(mhc and (mhc.groove1 if name == "mhc1" else mhc.groove2))
    if name == "mhc_species":
        return any(mhc.groove1 or mhc.groove2 for mhc in row.mhc)
    if name in ("mhc_class", "mhc_pairing"):
        return any(mhc.groove1 and mhc.groove2 for mhc in row.mhc)
    if name in ("tcr_a", "tcr_b"):
        return bool(getattr(row, name))
    if name == "tcr_species":
        return bool(row.tcr_a or row.tcr_b)
    if name in ("tcr_lineage", "tcr_pairing"):
        return bool(row.tcr_a and row.tcr_b)
    if name == "peptide_source" or name.startswith("peptide_source:"):
        return bool(row.peptide)
    return False


@dataclass(frozen=True)
class Endpoint:
    route: str
    unit: str
    log10: bool = False
    binary: bool = False
    parts: tuple[str, ...] = ()
    quantitative: bool = False
    register_direction: int = 1

    @property
    def observation_covariates(self):
        return self.quantitative or len(self.parts) > 1


ENDPOINTS = {
    "ic50": Endpoint("pmhc", "nM", True, register_direction=-1),
    "kd": Endpoint("pmhc", "nM", True, register_direction=-1),
    "ec50": Endpoint("pmhc", "nM", True, register_direction=-1),
    "kd_via_ic50": Endpoint("pmhc", "nM", True, register_direction=-1),
    "kd_via_ec50": Endpoint("pmhc", "nM", True, register_direction=-1),
    "affinity_mixed": Endpoint("pmhc", "nM", True, register_direction=-1),
    "koff": Endpoint("pmhc", "1/s", True, register_direction=-1),
    "kon": Endpoint("pmhc", "1/(M*s)", True),
    "half_life": Endpoint("pmhc", "min", True),
    "tm": Endpoint("pmhc", "C"),
    "td50": Endpoint("pmhc", "C"),
    "qualitative_binding": Endpoint("pmhc", "binary", binary=True),
    "bulk_observation": Endpoint("bulk", "binary", binary=True, parts=("digest", "ms_response")),
    "elution_observation": Endpoint(
        "cellular", "binary", binary=True, parts=("cellular", "ms_response")
    ),
    "ms_response": Endpoint("detector", "binary", binary=True, parts=("ms_response",)),
    "digest_observation": Endpoint("digest", "binary", binary=True, parts=("digest",)),
    "tap_transport": Endpoint("tap", "binary", binary=True, parts=("processing",)),
    "tap_ic50": Endpoint("tap", "nM", True, parts=("processing",), register_direction=-1),
    "proteasome_observation": Endpoint(
        "proteasome", "binary", binary=True, parts=("processing", "ms_response")
    ),
    "elution_processing_observation": Endpoint(
        "elution_processing", "binary", binary=True, parts=("processing", "ms_response")
    ),
    "untyped_mhc_ms_observation": Endpoint(
        "untyped_mhc_ms",
        "binary",
        binary=True,
        parts=("untyped_mhc_nuisance", "ms_response"),
    ),
    "tcell_response": Endpoint("cellular", "binary", binary=True),
    "tcr_binding": Endpoint("tcr", "binary", binary=True),
    "tcr_response": Endpoint("tcr_cellular", "binary", binary=True),
}


def endpoint_spec(name: str) -> Endpoint:
    if name in ENDPOINTS:
        return ENDPOINTS[name]
    if quantity_domain(name) is not None:
        route, parts = QUANTITY_PARTS[name.split(":", 1)[0]]
        return Endpoint(route, "declared_quantity", parts=parts, quantitative=True)
    raise ValueError(f"unsupported endpoint: {name}")


def sequence(value: str, *, required: bool = True, max_length: int = 512) -> str:
    """Validate, never normalize away unsupported residues or truncate."""
    if not isinstance(value, str) or (required and not value):
        raise ValueError("required canonical amino-acid sequence is missing")
    if len(value) > max_length or not _AA_SET.issuperset(value):
        raise ValueError("unsupported residues or sequence length")
    return value


@dataclass(frozen=True)
class MHCInput:
    groove1: str
    groove2: str
    mhc_class: str | None = None
    class_override: str | None = None
    species1: str | None = None
    species2: str | None = None
    provenance: dict[str, Any] = field(default_factory=dict)
    grooves_on_same_chain: bool | None = None
    stalk1: str | None = None
    stalk2: str | None = None

    def validate(self, max_length: int = 512, *, allow_partial: bool = False) -> None:
        sequence(self.groove1, required=not allow_partial, max_length=max_length)
        sequence(self.groove2, required=not allow_partial, max_length=max_length)
        if not (self.groove1 or self.groove2):
            raise ValueError("at least one actual MHC groove sequence required")
        if self.stalk1 is not None:
            sequence(self.stalk1, required=False, max_length=max_length)
        if self.stalk2 is not None:
            sequence(self.stalk2, required=False, max_length=max_length)
        for value in (self.mhc_class, self.class_override):
            if value is not None and value not in ("I", "II"):
                raise ValueError(f"unsupported MHC class: {value}")
        if self.grooves_on_same_chain is not None and type(self.grooves_on_same_chain) is not bool:
            raise ValueError("grooves_on_same_chain must be boolean or None")

    def to_dict(self) -> dict[str, Any]:
        """Fast non-``asdict`` dict export preserving legacy optional-field omission."""
        d: dict[str, Any] = {
            "groove1": self.groove1,
            "groove2": self.groove2,
            "mhc_class": self.mhc_class,
            "class_override": self.class_override,
            "species1": self.species1,
            "species2": self.species2,
            "provenance": dict(self.provenance) if self.provenance else {},
            "stalk1": self.stalk1,
            "stalk2": self.stalk2,
        }
        if self.grooves_on_same_chain is not None:
            d["grooves_on_same_chain"] = self.grooves_on_same_chain
        return d


def mhc_grooves_on_same_chain(mhc: MHCInput, mhc_class: str) -> bool:
    """Return True when groove1 and groove2 sit on the same polypeptide chain.

    Natural MHC Class I (alpha1 + alpha2 on one heavy chain) -> True;
    natural MHC Class II (alpha1 + beta1 heterodimer) -> False.
    An explicit boolean override on ``MHCInput.grooves_on_same_chain`` takes precedence
    (e.g. engineered single-chain Class II constructs).
    """
    if mhc.grooves_on_same_chain is not None:
        return bool(mhc.grooves_on_same_chain)
    return str(mhc_class).upper() == "I"


@dataclass(frozen=True)
class Component:
    state: str = "unknown"
    activity: float | None = None
    unit: str | None = None
    evidence: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.state not in STATES:
            raise ValueError(f"unsupported component state: {self.state}")
        if self.activity is not None and (not math.isfinite(self.activity) or not self.unit):
            raise ValueError("measured component activity requires a finite value and unit")


@dataclass(frozen=True)
class Exposure:
    state: str = "unknown"
    dose: float | None = None
    unit: str | None = None
    duration_hours: float | None = None
    evidence: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.state not in EXPOSURE_STATES:
            raise ValueError("unsupported cytokine exposure state")
        for value in (self.dose, self.duration_hours):
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError("exposure dose and duration must be finite and nonnegative")
        if self.dose is not None and not self.unit:
            raise ValueError("exposure dose requires a declared unit")
        if self.state == "unknown" and (self.dose is not None or self.duration_hours is not None):
            raise ValueError("unknown exposure cannot supply a measured dose or duration")
        if self.state == "absent" and self.dose not in (None, 0):
            raise ValueError("absent exposure cannot have a positive dose")


@dataclass(frozen=True)
class ContextAssertion:
    """A scoped claim, separate from measured activity or exposure dose."""

    state: str = "unknown"
    evidence: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.state not in EXPOSURE_STATES:
            raise ValueError("unsupported context assertion state")
        if not isinstance(self.evidence, dict):
            raise ValueError("context assertion evidence must be a mapping")


@dataclass(frozen=True)
class SourceJunction:
    source_n: str | None = None
    source_c: str | None = None
    n_terminus: bool | None = None
    c_terminus: bool | None = None
    weight: float | None = None

    def validate(self, max_length: int = 512, *, _skip_mhc_validate: bool = False) -> None:
        for value in (self.source_n, self.source_c):
            if value is not None:
                sequence(value, required=False, max_length=max_length)
        for flag in (self.n_terminus, self.c_terminus):
            if flag is not None and type(flag) is not bool:
                raise ValueError("junction terminus flag must be boolean or None")
        if self.weight is not None and (
            isinstance(self.weight, bool)
            or not isinstance(self.weight, (int, float))
            or not math.isfinite(self.weight)
            or self.weight <= 0.0
        ):
            raise ValueError("candidate junction weight must be positive finite or None")


@dataclass(frozen=True)
class Context:
    species: dict[str, str] = field(default_factory=dict)
    species_overrides: dict[str, str] = field(default_factory=dict)
    components: dict[str, Component] = field(default_factory=dict)
    component_overrides: dict[str, Component] = field(default_factory=dict)
    source_n: str | None = None
    source_c: str | None = None
    n_terminus: bool | None = None
    c_terminus: bool | None = None
    candidate_junctions: tuple[SourceJunction, ...] = ()
    enzyme: str | None = None
    delivery: str = "unknown"
    coreceptor: str = "unknown"
    coreceptor_override: str | None = None
    acquisition: dict[str, float] = field(default_factory=dict)
    observation: dict[str, float] = field(default_factory=dict)
    acquisition_units: dict[str, str] = field(default_factory=dict)
    observation_units: dict[str, str] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    auxiliary_values: dict[str, str] = field(default_factory=dict)
    auxiliary_overrides: dict[str, str] = field(default_factory=dict)
    cell_type: str | None = None
    cell_type_override: str | None = None
    cytokines: dict[str, Exposure] = field(default_factory=dict)
    cytokine_overrides: dict[str, Exposure] = field(default_factory=dict)
    processing_pathways: dict[str, ContextAssertion] = field(default_factory=dict)
    pathway_overrides: dict[str, ContextAssertion] = field(default_factory=dict)
    interventions: dict[str, ContextAssertion] = field(default_factory=dict)
    intervention_overrides: dict[str, ContextAssertion] = field(default_factory=dict)
    ordinal_values: dict[str, OrdinalValue] = field(default_factory=dict)
    ordinal_overrides: dict[str, OrdinalValue] = field(default_factory=dict)
    preparation: dict[str, float] = field(default_factory=dict)
    preparation_units: dict[str, str] = field(default_factory=dict)
    ms_assay: dict[str, str] = field(default_factory=dict)
    source_expression: float | None = None
    source_expression_unit: str | None = None
    source_localization: str | None = None
    in_vivo_exposure: str | None = None
    culture_protocol: str | None = None
    apc_context: str | None = None

    def validate(self, max_length: int = 512, *, _skip_mhc_validate: bool = False) -> None:
        if self.ms_assay:
            from ..models.ms_assay import validate_ms_assay_context

            validate_ms_assay_context(self.ms_assay)
        for values in (self.ordinal_values, self.ordinal_overrides):
            if any(
                not isinstance(name, str) or not name.strip() or not isinstance(value, OrdinalValue)
                for name, value in values.items()
            ):
                raise ValueError("ordinal context requires named typed values")
        for values in (
            self.processing_pathways,
            self.pathway_overrides,
            self.interventions,
            self.intervention_overrides,
        ):
            if any(
                not isinstance(name, str)
                or not name.strip()
                or not isinstance(value, ContextAssertion)
                for name, value in values.items()
            ):
                raise ValueError("pathways/interventions require named context assertions")
        for value in (self.cell_type, self.cell_type_override):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError("cell type must be a nonempty vocabulary label")
        for values in (self.cytokines, self.cytokine_overrides):
            if any(not name or not isinstance(value, Exposure) for name, value in values.items()):
                raise ValueError("cytokines require typed exposure records")
        for values in (self.auxiliary_values, self.auxiliary_overrides):
            for name, value in values.items():
                categories = (name.split(":", 1)[1],) if name.startswith("peptide_source:") else ()
                if name not in ("mhc_pairing", "tcr_pairing", "tcr_lineage") and not categories:
                    raise ValueError(f"unsupported auxiliary context: {name}")
                if value not in identity_vocabulary(name, source_categories=categories):
                    raise ValueError(f"unsupported auxiliary context value: {name}={value}")
        if (set(self.species) | set(self.species_overrides)) - set(ROLES):
            raise ValueError("unknown species role")
        if self.delivery not in DELIVERY:
            raise ValueError("unsupported antigen delivery")
        if self.coreceptor not in CORECEPTORS or (
            self.coreceptor_override is not None and self.coreceptor_override not in CORECEPTORS
        ):
            raise ValueError("unsupported actual coreceptor state")
        for value in (self.source_n, self.source_c):
            if value is not None:
                sequence(value, required=False, max_length=max_length)
        for item in self.candidate_junctions:
            if not isinstance(item, SourceJunction):
                raise ValueError("candidate_junctions must contain SourceJunction records")
            item.validate(max_length)
        for features in (self.acquisition, self.observation, self.preparation):
            if any(not math.isfinite(value) for value in features.values()):
                raise ValueError("nonfinite context covariate")
        if self.source_expression is not None:
            if (
                isinstance(self.source_expression, bool)
                or not isinstance(self.source_expression, (int, float))
                or not math.isfinite(self.source_expression)
                or self.source_expression < 0.0
            ):
                raise ValueError("source_expression must be nonnegative finite or None")
            if (
                self.source_expression_unit is not None
                and self.source_expression_unit not in SOURCE_EXPRESSION_UNITS
            ):
                raise ValueError(
                    f"source_expression_unit must be in {SOURCE_EXPRESSION_UNITS} or None"
                )
        elif self.source_expression_unit is not None:
            raise ValueError("source_expression_unit requires source_expression")
        if (
            self.source_localization is not None
            and self.source_localization not in SOURCE_LOCALIZATIONS
        ):
            raise ValueError(f"source_localization must be in {SOURCE_LOCALIZATIONS} or None")
        if (
            self.in_vivo_exposure is not None
            and self.in_vivo_exposure not in TCELL_EXPOSURE_CONTEXTS
        ):
            raise ValueError(f"in_vivo_exposure must be in {TCELL_EXPOSURE_CONTEXTS} or None")
        if (
            self.culture_protocol is not None
            and self.culture_protocol not in TCELL_CULTURE_PROTOCOLS
        ):
            raise ValueError(f"culture_protocol must be in {TCELL_CULTURE_PROTOCOLS} or None")
        if self.apc_context is not None and self.apc_context not in TCELL_APC_CONTEXTS:
            raise ValueError(f"apc_context must be in {TCELL_APC_CONTEXTS} or None")

    def to_dict(self) -> dict[str, Any]:
        """Fast non-``asdict`` dict export preserving legacy byte-for-byte JSON schema."""
        d: dict[str, Any] = {
            "species": dict(self.species) if self.species else {},
            "species_overrides": dict(self.species_overrides) if self.species_overrides else {},
            "components": (
                {
                    k: {
                        "state": v.state,
                        "activity": v.activity,
                        "unit": v.unit,
                        "evidence": dict(v.evidence) if v.evidence else {},
                    }
                    for k, v in self.components.items()
                }
                if self.components
                else {}
            ),
            "component_overrides": (
                {
                    k: {
                        "state": v.state,
                        "activity": v.activity,
                        "unit": v.unit,
                        "evidence": dict(v.evidence) if v.evidence else {},
                    }
                    for k, v in self.component_overrides.items()
                }
                if self.component_overrides
                else {}
            ),
            "source_n": self.source_n,
            "source_c": self.source_c,
            "n_terminus": self.n_terminus,
            "c_terminus": self.c_terminus,
            "enzyme": self.enzyme,
            "delivery": self.delivery,
            "coreceptor": self.coreceptor,
            "coreceptor_override": self.coreceptor_override,
            "acquisition": dict(self.acquisition) if self.acquisition else {},
            "observation": dict(self.observation) if self.observation else {},
            "acquisition_units": dict(self.acquisition_units) if self.acquisition_units else {},
            "observation_units": dict(self.observation_units) if self.observation_units else {},
            "provenance": dict(self.provenance) if self.provenance else {},
            "auxiliary_values": dict(self.auxiliary_values) if self.auxiliary_values else {},
            "auxiliary_overrides": (
                dict(self.auxiliary_overrides) if self.auxiliary_overrides else {}
            ),
            "cell_type": self.cell_type,
            "cell_type_override": self.cell_type_override,
            "cytokines": (
                {
                    k: {
                        "state": v.state,
                        "dose": v.dose,
                        "unit": v.unit,
                        "duration_hours": v.duration_hours,
                        "evidence": dict(v.evidence) if v.evidence else {},
                    }
                    for k, v in self.cytokines.items()
                }
                if self.cytokines
                else {}
            ),
            "cytokine_overrides": (
                {
                    k: {
                        "state": v.state,
                        "dose": v.dose,
                        "unit": v.unit,
                        "duration_hours": v.duration_hours,
                        "evidence": dict(v.evidence) if v.evidence else {},
                    }
                    for k, v in self.cytokine_overrides.items()
                }
                if self.cytokine_overrides
                else {}
            ),
            "processing_pathways": (
                {
                    k: {"state": v.state, "evidence": dict(v.evidence) if v.evidence else {}}
                    for k, v in self.processing_pathways.items()
                }
                if self.processing_pathways
                else {}
            ),
            "pathway_overrides": (
                {
                    k: {"state": v.state, "evidence": dict(v.evidence) if v.evidence else {}}
                    for k, v in self.pathway_overrides.items()
                }
                if self.pathway_overrides
                else {}
            ),
            "interventions": (
                {
                    k: {"state": v.state, "evidence": dict(v.evidence) if v.evidence else {}}
                    for k, v in self.interventions.items()
                }
                if self.interventions
                else {}
            ),
            "intervention_overrides": (
                {
                    k: {"state": v.state, "evidence": dict(v.evidence) if v.evidence else {}}
                    for k, v in self.intervention_overrides.items()
                }
                if self.intervention_overrides
                else {}
            ),
            "ordinal_values": (
                {
                    k: {
                        "level": v.level,
                        "scale": v.scale,
                        "evidence": dict(v.evidence) if v.evidence else {},
                    }
                    for k, v in self.ordinal_values.items()
                }
                if self.ordinal_values
                else {}
            ),
            "ordinal_overrides": (
                {
                    k: {
                        "level": v.level,
                        "scale": v.scale,
                        "evidence": dict(v.evidence) if v.evidence else {},
                    }
                    for k, v in self.ordinal_overrides.items()
                }
                if self.ordinal_overrides
                else {}
            ),
            "preparation": dict(self.preparation) if self.preparation else {},
            "preparation_units": dict(self.preparation_units) if self.preparation_units else {},
        }
        if self.candidate_junctions:
            d["candidate_junctions"] = [
                {
                    "source_n": j.source_n,
                    "source_c": j.source_c,
                    "n_terminus": j.n_terminus,
                    "c_terminus": j.c_terminus,
                    "weight": j.weight,
                }
                for j in self.candidate_junctions
            ]
        if self.ms_assay:
            d["ms_assay"] = dict(self.ms_assay)
        if self.source_expression is not None:
            d["source_expression"] = self.source_expression
        if self.source_expression_unit is not None:
            d["source_expression_unit"] = self.source_expression_unit
        if self.source_localization is not None:
            d["source_localization"] = self.source_localization
        if self.in_vivo_exposure is not None:
            d["in_vivo_exposure"] = self.in_vivo_exposure
        if self.culture_protocol is not None:
            d["culture_protocol"] = self.culture_protocol
        if self.apc_context is not None:
            d["apc_context"] = self.apc_context
        return d


@dataclass(frozen=True)
class Observation:
    observation_id: str
    source: str
    endpoint: str
    peptide: str = ""
    mhc: tuple[MHCInput, ...] = ()
    tcr_a: str = ""
    tcr_b: str = ""
    value: float | None = None
    unit: str | None = None
    qualifier: str = "="
    split: str = "train"
    group_id: str = ""
    context: Context = field(default_factory=Context)
    identity_labels: dict[str, str] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    schema: str = SCHEMA
    quantity_contract: QuantitativeDomain | None = None
    value_encoding: str = "linear"
    assay_method: AssayMethod | None = None
    tcell_track: TCellTrack | None = None
    tcell_intensity: int | None = None

    def validate(self, max_length: int = 512, *, _skip_mhc_validate: bool = False) -> None:
        if self.assay_method is not None and not isinstance(self.assay_method, AssayMethod):
            raise ValueError("assay method requires a normalized descriptor")
        if self.tcell_track is not None and not isinstance(self.tcell_track, TCellTrack):
            raise ValueError("T-cell output descriptor requires a typed track")
        if self.tcell_track is not None and self.endpoint != "tcell_response":
            raise ValueError("T-cell output descriptors require the T-cell response endpoint")
        if self.tcell_intensity is not None:
            if (
                self.endpoint != "tcell_response"
                or self.tcell_track is None
                or type(self.tcell_intensity) is not int
                or not 0 <= self.tcell_intensity < len(INTENSITY_LEVELS)
                or self.value != 1
                or self.unit != "binary"
                or self.qualifier != "="
            ):
                raise ValueError(
                    "conditional T-cell intensity requires an exact positive track label"
                )
        if self.schema != SCHEMA or not self.observation_id or not self.source:
            raise ValueError("observation requires versioned schema, source and stable ID")
        if self.split not in ("train", "validation", "test", "predict"):
            raise ValueError("unsupported split")
        if self.qualifier not in ("=", "<", "<=", ">", ">="):
            raise ValueError("unsupported qualifier")
        if not _skip_mhc_validate:
            for candidate in self.mhc:
                candidate.validate(max_length, allow_partial=self.endpoint == "identity")
        self.context.validate(max_length)
        if self.value_encoding not in ("linear", "log2", "log10"):
            raise ValueError("unsupported raw value encoding")
        quantitative = self.endpoint != "identity" and endpoint_spec(self.endpoint).quantitative
        if quantitative:
            if not isinstance(self.quantity_contract, QuantitativeDomain):
                raise ValueError("quantity endpoint requires a measurement contract")
            if self.unit is not None and self.unit != self.quantity_contract.unit:
                raise ValueError("quantitative measurement unit mismatch")
        elif self.quantity_contract is not None or self.value_encoding != "linear":
            raise ValueError("quantity contracts/encoded values require a quantity endpoint")
        if self.endpoint == "identity":
            sequence(self.peptide, required=False, max_length=max_length)
            if self.value is not None:
                raise ValueError("identity outcomes are labels, not scalar assay values")
            if not self.peptide and not self.mhc and not (self.tcr_a or self.tcr_b):
                raise ValueError("identity requires a peptide, MHC grooves or receptor sequence")
            if len(self.mhc) > 1:
                raise ValueError("identity labels require one molecular input")
            for name in self.identity_labels:
                if identity_head(name) is None:
                    raise ValueError(f"unsupported identity label: {name}")
                if not has_identity_input(self, name):
                    raise ValueError(f"identity input missing for {name}")
        else:
            spec = endpoint_spec(self.endpoint)
            route = spec.route
            sequence(self.peptide, max_length=max_length)
            if route in ("pmhc", "cellular", "tcr", "tcr_cellular") and not self.mhc:
                raise ValueError("endpoint requires resolved MHC grooves")
            if route in ("elution_processing", "untyped_mhc_ms"):
                if self.mhc:
                    raise ValueError(f"{self.endpoint} is allele-less and forbids MHC grooves")
                if self.provenance.get("processing_mhc_class") not in ("I", "II"):
                    raise ValueError(
                        f"{self.endpoint} requires "
                        "provenance['processing_mhc_class'] in ('I', 'II')"
                    )
            if (
                len(self.mhc) > 1
                and route not in ("cellular", "pmhc")
                and "cellular" not in spec.parts
            ):
                raise ValueError("only cellular and pMHC observations support candidate MHC bags")
            if route in ("tcr", "tcr_cellular") and not (self.tcr_a or self.tcr_b):
                raise ValueError("at least one TCR chain sequence required")
            if self.value is not None:
                observation_target(self)
            if self.identity_labels:
                raise ValueError("identity supervision must use separately sampled identity rows")
        for value in (self.tcr_a, self.tcr_b):
            if value:
                sequence(value, max_length=max_length)
        if self.provenance.get("modifications"):
            raise ValueError("modified peptidoforms are not supported in schema v1")

    def to_dict(self, *, include_mhc: bool = True) -> dict[str, Any]:
        """Fast non-``asdict`` dict export (10x faster, byte-for-byte identical JSON)."""
        qc = self.quantity_contract
        am = self.assay_method
        data: dict[str, Any] = {
            "observation_id": self.observation_id,
            "source": self.source,
            "endpoint": self.endpoint,
            "peptide": self.peptide,
            "tcr_a": self.tcr_a,
            "tcr_b": self.tcr_b,
            "value": self.value,
            "unit": self.unit,
            "qualifier": self.qualifier,
            "split": self.split,
            "group_id": self.group_id,
            "context": self.context.to_dict(),
            "identity_labels": dict(self.identity_labels) if self.identity_labels else {},
            "provenance": dict(self.provenance) if self.provenance else {},
            "schema": self.schema,
            "quantity_contract": (
                {
                    "quantity": qc.quantity,
                    "unit": qc.unit,
                    "transform": qc.transform,
                    "normalization": qc.normalization,
                    "reference": qc.reference,
                }
                if qc is not None
                else None
            ),
            "value_encoding": self.value_encoding,
            "assay_method": (
                {
                    "preparation": am.preparation,
                    "mechanism": am.mechanism,
                    "detector": am.detector,
                    "review_status": am.review_status,
                }
                if am is not None
                else None
            ),
        }
        if include_mhc:
            data["mhc"] = [c.to_dict() for c in self.mhc]
        if self.tcell_track is not None:
            data["tcell_track"] = {
                "family": self.tcell_track.family,
                "response": self.tcell_track.response,
                "method": self.tcell_track.method,
            }
        if self.tcell_intensity is not None:
            data["tcell_intensity"] = self.tcell_intensity
        return data

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> Observation:
        if row.get("schema") != SCHEMA:
            raise ValueError("explicit supported observation schema required")
        data = dict(row)
        if data.get("assay_method") is not None:
            data["assay_method"] = AssayMethod(**data["assay_method"])
        if data.get("tcell_track") is not None:
            data["tcell_track"] = TCellTrack(**data["tcell_track"])
        data["mhc"] = tuple(MHCInput(**candidate) for candidate in data.get("mhc", ()))
        context = dict(data.get("context", {}))
        if "candidate_junctions" in context:
            context["candidate_junctions"] = tuple(
                j if isinstance(j, SourceJunction) else SourceJunction(**j)
                for j in (context.get("candidate_junctions") or ())
            )
        for key in ("components", "component_overrides"):
            context[key] = {
                name: Component(**value) for name, value in context.get(key, {}).items()
            }
        for key in ("cytokines", "cytokine_overrides"):
            context[key] = {name: Exposure(**value) for name, value in context.get(key, {}).items()}
        for key in ("ordinal_values", "ordinal_overrides"):
            context[key] = {
                name: OrdinalValue(**value) for name, value in context.get(key, {}).items()
            }
        for key in (
            "processing_pathways",
            "pathway_overrides",
            "interventions",
            "intervention_overrides",
        ):
            context[key] = {
                name: ContextAssertion(**value) for name, value in context.get(key, {}).items()
            }
        data["context"] = Context(**context)
        if data.get("quantity_contract") is not None:
            data["quantity_contract"] = QuantitativeDomain(**data["quantity_contract"])
        result = cls(**data)
        result.validate()
        return result


def transformed_target(
    endpoint: str,
    value: float,
    unit: str | None,
    qualifier: str = "=",
    *,
    quantity_contract: QuantitativeDomain | None = None,
    value_encoding: str = "linear",
) -> float:
    spec = endpoint_spec(endpoint)
    if spec.quantitative:
        if quantity_contract is None:
            raise ValueError("quantity target requires a measurement contract")
        return quantity_contract.convert(value, unit, value_encoding)
    if not math.isfinite(value):
        raise ValueError("nonfinite target")
    if spec.binary:
        if unit != "binary" or value not in (0, 1) or qualifier != "=":
            raise ValueError("binary outcome requires an exact 0/1 measured or search-scoped label")
        return float(value)
    conversions = {
        "nM": {"nM": 1.0, "uM": 1e3, "mM": 1e6, "M": 1e9, "pM": 1e-3},
        "min": {"min": 1.0, "h": 60.0, "s": 1 / 60},
        "1/s": {"1/s": 1.0, "1/min": 1 / 60},
        "1/(M*s)": {"1/(M*s)": 1.0, "M^-1s^-1": 1.0, "nM^-1s^-1": 1e9},
        "C": {"C": 1.0},
    }
    if unit not in conversions[spec.unit]:
        raise ValueError(f"unsupported unit {unit!r} for {endpoint}")
    canonical = value * conversions[spec.unit][unit]
    if spec.log10:
        if canonical <= 0:
            raise ValueError("log target must be positive")
        return math.log10(canonical)
    return canonical


def observation_target(row: Observation) -> float:
    if row.value is None:
        raise ValueError(f"observation {row.observation_id!r} has no target value")
    return transformed_target(
        row.endpoint,
        row.value,
        row.unit,
        row.qualifier,
        quantity_contract=row.quantity_contract,
        value_encoding=row.value_encoding,
    )


def supervised_targets(row: Observation) -> frozenset[str]:
    """Task names with observed labels, without interpreting label values."""
    if row.endpoint == "identity":
        return frozenset(
            head for name in row.identity_labels if (head := identity_head(name)) is not None
        )
    return frozenset((row.endpoint,)) if row.value is not None else frozenset()
