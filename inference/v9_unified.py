"""Unified Presto V9 Sample / Question / Measurement / Answer inference interface.

Wraps any standalone trained Presto V9 / V8 checkpoint directly in the streamlined, causal
``Sample`` vs ``Measurement`` contract with zero sidecars and zero required ``run_id`` lookup
tables:

  - **Generalizing instrument physics:** ``retention_time`` predicts standardized iRT and
    ``ion_mobility`` predicts physical ``1/K0`` (supporting both recorded and missing
    ``precursor_charge``) on arbitrary unseen labs/runs. Optional few-shot affine per-run
    calibration (``calibrate_run_rt`` / ``calibrate_run_im``) can be layered on top without
    ever causing unseen runs to abstain.
  - **Honest endpoint gating:** shared thermal readouts require endpoint-specific
    verification in the checkpoint. Legacy predictors continue to withhold Tm.
    ``tcr_binding`` and ``individual_response``
    explicitly require paired ``tcr_a`` + ``tcr_b`` sequences and never silently fall back to
    population T-cell estimates.
  - **Strict causal boundary:** ``Sample`` carries biological inputs (peptide, MHC, flanks,
    coreceptor, TCR, cell_state); ``Measurement`` carries terminal readout protocol descriptors
    (binding preparation/mechanism/detector, MS acquisition/analyzer/charge, T-cell family/method).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from ..data.assay_measurement import AssayMethod
from ..data.modular import (
    Context,
    ContextAssertion,
    Exposure,
    MHCInput,
    Observation,
    QuantitativeDomain,
    TCellTrack,
)
from ..models.ms_assay import MS_ASSAY_AXES
from ..models.physical_readouts import binding_scale
from .percentiles import PercentileReference
from ..models.presto_v8 import (
    PrestoV8,
    PrestoV8Config,
    _extract_reg_info_cpu,
    decode_binding_register,
)

V9_OUTPUT_UNITS: dict[str, str] = {
    "ic50": "log10_nM",
    "kd": "log10_nM",
    "kd_via_ic50": "log10_nM",
    "kd_via_ec50": "log10_nM",
    "ec50": "log10_nM",
    "qualitative_binding": "logit",
    "binding_register": "offset_0based",
    "half_life": "log10_min",
    "td50": "C",
    "koff": "log10_1_per_s",
    "kon": "log10_1_per_Ms",
    "tm": "C",
    "processing_cleavage": "logit",
    "processing_transport": "logit",
    "surface_presentation": "logit",
    "apc_ms_observation": "logit",
    "elution_intensity": "relative_score",
    "elution_amount": "log10_copies_per_cell",
    "presentation_percentile": "percent",
    "ms_observation_percentile": "percent",
    "retention_time": "irt",
    "ion_mobility": "inv_k0",
    "detectability": "logit",
    "multimer": "logit",
    "tcell_response": "logit",
    "tcr_binding": "logit",
    "individual_response": "logit",
}

V9_ENDPOINT_ALIASES: dict[str, str] = {
    "cleavage": "processing_cleavage",
    "transport": "processing_transport",
    "ms_elution": "apc_ms_observation",
    "presentation_logit": "surface_presentation",
    "ms_observation_logit": "apc_ms_observation",
    "binding_register_distribution": "binding_register",
    "tcr_response": "individual_response",
}


_RANK_SOURCES = {
    "presentation_percentile": "surface_presentation",
    "ms_observation_percentile": "apc_ms_observation",
}

DEFAULT_PANEL = (
    "kd",
    "ic50",
    "ec50",
    "qualitative_binding",
    "kon",
    "koff",
    "half_life",
    "tm",
    "td50",
    "binding_register_distribution",
    "presentation_logit",
    "presentation_percentile",
    "ms_observation_logit",
    "ms_observation_percentile",
    "elution_intensity",
    "elution_amount",
    "multimer",
    "tcell_response",
    "processing_cleavage",
    "processing_transport",
    "detectability",
    "retention_time",
    "ion_mobility",
)


def resolve_v9_endpoint(endpoint: str) -> str:
    """Resolve plain-English V9 endpoint aliases to canonical catalog names."""
    return V9_ENDPOINT_ALIASES.get(str(endpoint), str(endpoint))


_UNAVAILABLE_ENDPOINTS: dict[str, str] = {
    "tm": "no_verified_training_data",
}

_REQUIRES_MHC: frozenset[str] = frozenset(
    (
        "ic50",
        "kd",
        "kd_via_ic50",
        "kd_via_ec50",
        "ec50",
        "qualitative_binding",
        "binding_register",
        "half_life",
        "tm",
        "td50",
        "koff",
        "kon",
        "surface_presentation",
        "apc_ms_observation",
        "elution_intensity",
        "elution_amount",
        "multimer",
        "tcell_response",
        "tcr_binding",
        "individual_response",
    )
)

_REQUIRES_PAIRED_TCR: frozenset[str] = frozenset(("tcr_binding", "individual_response"))


@dataclass(frozen=True)
class CellState:
    """Biological APC / cellular state (exact zero modulation at wild-type defaults)."""

    cell_type: str | None = None
    delivery: str = "unknown"
    interventions: Mapping[str, str] = field(default_factory=dict)
    cytokines: Mapping[str, float | str] = field(default_factory=dict)
    enzyme: str | None = None
    source_expression_tpm: float | None = None
    source_localization: str | None = None

    def __post_init__(self) -> None:
        abundance = self.source_expression_tpm
        if abundance is not None and (not np.isfinite(abundance) or abundance < 0):
            raise ValueError("source_expression_tpm must be finite and nonnegative")


@dataclass(frozen=True)
class Sample:
    """Pure biological sample inputs (strictly separated from terminal measurement protocol)."""

    observation_id: str
    peptide: str
    mhc: tuple[MHCInput, ...] = ()
    source_n: str | None = None
    source_c: str | None = None
    n_terminus: bool | None = None
    c_terminus: bool | None = None
    coreceptor: str = "unknown"
    tcr_a: str = ""
    tcr_b: str = ""
    cell_state: CellState = field(default_factory=CellState)
    n_flank: str | None = field(default=None, kw_only=True)
    c_flank: str | None = field(default=None, kw_only=True)
    tcr_alpha: str = field(default="", kw_only=True)
    tcr_beta: str = field(default="", kw_only=True)

    def __post_init__(self) -> None:
        if self.n_flank is not None and self.source_n is not None and self.n_flank != self.source_n:
            raise ValueError(f"Conflicting n_flank={self.n_flank!r} vs source_n={self.source_n!r}")
        if self.n_flank is not None and self.source_n is None:
            object.__setattr__(self, "source_n", self.n_flank)
        elif self.source_n is not None and self.n_flank is None:
            object.__setattr__(self, "n_flank", self.source_n)

        if self.c_flank is not None and self.source_c is not None and self.c_flank != self.source_c:
            raise ValueError(f"Conflicting c_flank={self.c_flank!r} vs source_c={self.source_c!r}")
        if self.c_flank is not None and self.source_c is None:
            object.__setattr__(self, "source_c", self.c_flank)
        elif self.source_c is not None and self.c_flank is None:
            object.__setattr__(self, "c_flank", self.source_c)

        if self.tcr_alpha and self.tcr_a and self.tcr_alpha != self.tcr_a:
            raise ValueError(f"Conflicting tcr_alpha={self.tcr_alpha!r} vs tcr_a={self.tcr_a!r}")
        if self.tcr_alpha and not self.tcr_a:
            object.__setattr__(self, "tcr_a", self.tcr_alpha)
        elif self.tcr_a and not self.tcr_alpha:
            object.__setattr__(self, "tcr_alpha", self.tcr_a)

        if self.tcr_beta and self.tcr_b and self.tcr_beta != self.tcr_b:
            raise ValueError(f"Conflicting tcr_beta={self.tcr_beta!r} vs tcr_b={self.tcr_b!r}")
        if self.tcr_beta and not self.tcr_b:
            object.__setattr__(self, "tcr_b", self.tcr_beta)
        elif self.tcr_b and not self.tcr_beta:
            object.__setattr__(self, "tcr_beta", self.tcr_b)


@dataclass(frozen=True)
class Measurement:
    """Terminal assay / instrument protocol descriptors (zero leak into biological latents)."""

    preparation: str = "unknown"
    mechanism: str = "unknown"
    detector: str = "unknown"
    acquisition_scheme: str | None = None
    analyzer_family: str | None = None
    ion_mobility: str | None = None
    fragmentation_mode: str | None = None
    search_mode: str | None = None
    precursor_charge: int | None = None
    run_id: str | None = None
    tcell_family: str = "soluble_factor_release"
    tcell_response: str = "ifng"
    tcell_method: str = "elispot"
    alkylation_state: str | None = None
    labeling_chemistry: str | None = None
    prep_protocol: str | None = None
    rescoring_method: str | None = None
    id_evidence: str | None = None
    amount_unit: str = "copies_per_cell"

    def __post_init__(self) -> None:
        if self.amount_unit not in ("copies_per_cell", "fmol"):
            raise ValueError("amount_unit must be copies_per_cell or fmol")


@dataclass(frozen=True)
class Question:
    """Single requested V9 output endpoint paired with its terminal measurement protocol."""

    endpoint: str
    measurement: Measurement = field(default_factory=Measurement)
    name: str | None = field(default=None, kw_only=True)


@dataclass(frozen=True)
class Answer:
    """Structured V9 prediction with explicit unit, status, uncertainty, and provenance."""

    observation_id: str
    endpoint: str
    value: float | None
    unit: str
    status: str
    uncertainty_log_var: float | None = None
    used: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    issues: tuple[str, ...] = ()
    checkpoint: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def log_variance(self) -> float | None:
        """Plain-English alias for ``uncertainty_log_var``."""
        return self.uncertainty_log_var

    def short(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "observation_id": self.observation_id,
            "endpoint": self.endpoint,
            "value": self.value,
            "unit": self.unit,
            "status": self.status,
            "checkpoint": self.checkpoint,
        }
        if self.metadata:
            if "core" in self.metadata:
                out["core"] = self.metadata["core"]
                out["core_start"] = self.metadata["core_start"]
                out["core_end"] = self.metadata["core_end"]
                out["core_prob"] = self.metadata["core_prob"]
        return out


def _build_context(sample: Sample, meas: Measurement) -> Context:
    cs = sample.cell_state
    ms_assay: dict[str, str] = {}
    for k in MS_ASSAY_AXES:
        val = getattr(meas, k)
        if val:
            ms_assay[k] = str(val)
    interventions = {
        str(k): ContextAssertion(state=str(v)) for k, v in (cs.interventions or {}).items()
    }
    cytokines: dict[str, Exposure] = {}
    for k, v in (cs.cytokines or {}).items():
        if isinstance(v, str):
            cytokines[str(k)] = Exposure(state=v)
        else:
            fv = float(v)
            if fv > 0.0:
                cytokines[str(k)] = Exposure(state="present", dose=fv, unit="ng/mL")
            else:
                cytokines[str(k)] = Exposure(state="absent")
    return Context(
        source_n=sample.source_n,
        source_c=sample.source_c,
        n_terminus=sample.n_terminus,
        c_terminus=sample.c_terminus,
        enzyme=cs.enzyme,
        source_expression=cs.source_expression_tpm,
        source_expression_unit="tpm" if cs.source_expression_tpm is not None else None,
        source_localization=cs.source_localization,
        delivery=cs.delivery,
        coreceptor=sample.coreceptor,
        cell_type=cs.cell_type,
        interventions=interventions,
        cytokines=cytokines,
        ms_assay=ms_assay,
    )


def _sample_question_to_observation(sample: Sample, q: Question) -> tuple[Observation, str]:
    """Translate ``(Sample, Question)`` into an internal V8/V9 ``Observation`` + readout target."""
    ep = resolve_v9_endpoint(q.endpoint)
    meas = q.measurement
    ctx = _build_context(sample, meas)
    prov: dict[str, Any] = {}
    if meas.run_id:
        prov["run_group_id"] = str(meas.run_id)
    if meas.precursor_charge is not None:
        prov["precursor_charge"] = int(meas.precursor_charge)

    am: AssayMethod | None = None
    if any(x != "unknown" for x in (meas.preparation, meas.mechanism, meas.detector)):
        am = AssayMethod(
            preparation=meas.preparation,
            mechanism=meas.mechanism,
            detector=meas.detector,
        )

    if ep in (
        "ic50",
        "kd",
        "kd_via_ic50",
        "kd_via_ec50",
        "ec50",
        "qualitative_binding",
        "half_life",
        "tm",
        "td50",
        "koff",
        "kon",
    ):
        return (
            Observation(
                observation_id=sample.observation_id,
                source="v9_query",
                split="predict",
                endpoint=ep,
                peptide=sample.peptide,
                mhc=sample.mhc,
                assay_method=am,
                context=ctx,
                provenance=prov,
            ),
            "primary_mu",
        )
    if ep == "binding_register":
        return (
            Observation(
                observation_id=sample.observation_id,
                source="v9_query",
                split="predict",
                endpoint="ic50",
                peptide=sample.peptide,
                mhc=sample.mhc,
                assay_method=am,
                context=ctx,
                provenance=prov,
            ),
            "binding_register",
        )
    if ep == "processing_cleavage":
        return (
            Observation(
                observation_id=sample.observation_id,
                source="v9_query",
                split="predict",
                endpoint="digest_observation",
                peptide=sample.peptide,
                mhc=(),
                context=ctx,
                provenance=prov,
            ),
            "q1_mu",
        )
    if ep == "processing_transport":
        prov["processing_mechanism"] = "tap_transport"
        return (
            Observation(
                observation_id=sample.observation_id,
                source="v9_query",
                split="predict",
                endpoint="tap_transport",
                peptide=sample.peptide,
                mhc=(),
                context=ctx,
                provenance=prov,
            ),
            "q1_mu",
        )
    if ep == "surface_presentation":
        return (
            Observation(
                observation_id=sample.observation_id,
                source="v9_query",
                split="predict",
                endpoint="elution_observation",
                peptide=sample.peptide,
                mhc=sample.mhc,
                context=ctx,
                provenance=prov,
            ),
            "row_log_n_surface",
        )
    if ep == "apc_ms_observation":
        return (
            Observation(
                observation_id=sample.observation_id,
                source="v9_query",
                split="predict",
                endpoint="elution_observation",
                peptide=sample.peptide,
                mhc=sample.mhc,
                context=ctx,
                provenance=prov,
            ),
            "primary_mu",
        )
    if ep in ("elution_intensity", "elution_amount"):
        absolute = ep == "elution_amount"
        qd = QuantitativeDomain(
            quantity=meas.amount_unit if absolute else "intensity",
            unit=f"log10_{meas.amount_unit}" if absolute else "log10_intensity",
            transform="identity",
            normalization="none" if absolute else "within_run",
            reference="calibrated_amount" if absolute else "run_median",
        )
        return (
            Observation(
                observation_id=sample.observation_id,
                source="v9_query",
                split="predict",
                # A "dia_" prefix would override the actual protocol even on DDA.
                endpoint="elution_quantity:intensity",
                unit=qd.unit,
                peptide=sample.peptide,
                mhc=sample.mhc,
                quantity_contract=qd,
                context=ctx,
                provenance=prov,
            ),
            "primary_mu",
        )
    if ep == "retention_time":
        qd = QuantitativeDomain(
            quantity="retention_time",
            unit="irt",
            transform="identity",
            normalization="within_run_zscore",
            reference="run_median",
        )
        return (
            Observation(
                observation_id=sample.observation_id,
                source="v9_query",
                split="predict",
                endpoint="ms_quantity:retention_time",
                peptide=sample.peptide,
                mhc=(),
                quantity_contract=qd,
                context=ctx,
                provenance=prov,
            ),
            "primary_mu",
        )
    if ep == "ion_mobility":
        qd = QuantitativeDomain(
            quantity="ion_mobility",
            unit="inv_k0",
            transform="identity",
            normalization="physical",
            reference="ccs_calibration",
        )
        return (
            Observation(
                observation_id=sample.observation_id,
                source="v9_query",
                split="predict",
                endpoint="ms_quantity:ion_mobility",
                peptide=sample.peptide,
                mhc=(),
                quantity_contract=qd,
                context=ctx,
                provenance=prov,
            ),
            "primary_mu",
        )
    if ep == "detectability":
        return (
            Observation(
                observation_id=sample.observation_id,
                source="v9_query",
                split="predict",
                endpoint="ms_response",
                peptide=sample.peptide,
                mhc=(),
                context=ctx,
                provenance=prov,
            ),
            "primary_mu",
        )
    if ep == "multimer":
        return (
            Observation(
                observation_id=sample.observation_id,
                source="v9_query",
                split="predict",
                endpoint="tcell_response",
                peptide=sample.peptide,
                mhc=sample.mhc,
                tcell_track=TCellTrack(
                    family="pmhc_multimer", response="binding", method="multimer"
                ),
                context=ctx,
                provenance=prov,
            ),
            "primary_mu",
        )
    if ep == "tcell_response":
        return (
            Observation(
                observation_id=sample.observation_id,
                source="v9_query",
                split="predict",
                endpoint="tcell_response",
                peptide=sample.peptide,
                mhc=sample.mhc,
                tcell_track=TCellTrack(
                    family=meas.tcell_family,
                    response=meas.tcell_response,
                    method=meas.tcell_method,
                ),
                context=ctx,
                provenance=prov,
            ),
            "primary_mu",
        )
    if ep == "tcr_binding":
        return (
            Observation(
                observation_id=sample.observation_id,
                source="v9_query",
                split="predict",
                endpoint="tcr_binding",
                peptide=sample.peptide,
                mhc=sample.mhc,
                tcr_a=sample.tcr_a,
                tcr_b=sample.tcr_b,
                context=ctx,
                provenance=prov,
            ),
            "primary_mu",
        )
    if ep == "individual_response":
        return (
            Observation(
                observation_id=sample.observation_id,
                source="v9_query",
                split="predict",
                endpoint="tcr_response",
                peptide=sample.peptide,
                mhc=sample.mhc,
                tcr_a=sample.tcr_a,
                tcr_b=sample.tcr_b,
                context=ctx,
                provenance=prov,
            ),
            "primary_mu",
        )
    raise ValueError(f"Unsupported V9 endpoint: {ep!r}")


class PrestoV9Unified:
    """Unified standalone Presto V9 predictor wrapping a single trained PrestoV8/V9 checkpoint."""

    def __init__(
        self,
        model: PrestoV8,
        *,
        checkpoint_id: str = "in_memory",
        verified_endpoints: Sequence[str] = (),
    ) -> None:
        self.model = model.eval()
        self.verified_endpoints = frozenset(verified_endpoints)
        self.checkpoint_id = str(checkpoint_id)
        self._rank_curves: dict[str, PercentileReference] = {}
        # Optional few-shot affine calibration (slope, intercept, unit) per run_id
        self._rt_calibrations: dict[str, tuple[float, float, str]] = {}
        self._im_calibrations: dict[str, tuple[float, float]] = {}

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        device: str | torch.device = "cpu",
        use_ema: bool = True,
    ) -> PrestoV9Unified:
        """Load a standalone Presto V9 / V8 ``.pt`` checkpoint."""
        p = Path(path)
        digest = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
        ckpt = torch.load(p, map_location=device, weights_only=False)
        cfg_dict = ckpt.get("model_config") or {}
        valid_fields = set(PrestoV8Config.__dataclass_fields__.keys())
        cfg = PrestoV8Config(**{k: v for k, v in cfg_dict.items() if k in valid_fields})
        model = PrestoV8(cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        ema_sd = ckpt.get("ema_state_dict") if use_ema else None
        shadow = None
        if isinstance(ema_sd, Mapping):
            shadow = ema_sd.get("shadow") if isinstance(ema_sd.get("shadow"), Mapping) else ema_sd
            if shadow:
                model.load_state_dict(shadow, strict=False)
        run_tag = str(ckpt.get("run_id") or p.stem)
        weights = "ema" if isinstance(ema_sd, Mapping) and shadow else "raw"
        return cls(
            model,
            checkpoint_id=f"{run_tag}@{digest}/{weights}",
            verified_endpoints=ckpt.get("verified_endpoints", ()),
        )

    def calibrate_run_rt(
        self,
        run_id: str,
        peptides: Sequence[str],
        observed_rt: Sequence[float],
        *,
        unit: str = "min",
    ) -> tuple[float, float]:
        """Optional few-shot affine calibration mapping standardized iRT -> run-specific RT."""
        if len(peptides) < 2 or len(peptides) != len(observed_rt):
            raise ValueError("Need >= 2 paired (peptide, observed_rt) anchors for RT calibration")
        samples = [Sample(f"cal_{i}", peptide=p) for i, p in enumerate(peptides)]
        qs = [Question("retention_time")] * len(samples)
        ans = self.batch(list(zip(samples, qs, strict=True)))
        x = np.asarray([float(a.value or 0.0) for a in ans], dtype=np.float64)
        y = np.asarray([float(v) for v in observed_rt], dtype=np.float64)
        slope, intercept = np.polyfit(x, y, 1)
        self._rt_calibrations[str(run_id)] = (float(slope), float(intercept), str(unit))
        return float(slope), float(intercept)

    def calibrate_run_im(
        self,
        run_id: str,
        peptides: Sequence[str],
        observed_inv_k0: Sequence[float],
        *,
        charges: Sequence[int | None] | None = None,
    ) -> tuple[float, float]:
        """Optional few-shot affine calibration refining physical ``1/K0`` on a target run."""
        if len(peptides) < 2 or len(peptides) != len(observed_inv_k0):
            raise ValueError("Need >= 2 paired (peptide, observed_inv_k0) anchors")
        chgs = list(charges) if charges is not None else [None] * len(peptides)
        pairs = [
            (
                Sample(f"cal_{i}", peptide=p),
                Question("ion_mobility", Measurement(precursor_charge=z)),
            )
            for i, (p, z) in enumerate(zip(peptides, chgs, strict=True))
        ]
        ans = self.batch(pairs)
        x = np.asarray([float(a.value or 0.0) for a in ans], dtype=np.float64)
        y = np.asarray([float(v) for v in observed_inv_k0], dtype=np.float64)
        slope, intercept = np.polyfit(x, y, 1)
        self._im_calibrations[str(run_id)] = (float(slope), float(intercept))
        return float(slope), float(intercept)

    def _rank_key(self, sample: Sample, question: Question) -> str:
        """Bind the reference to the ordered allele bag and scoring context."""
        if question.endpoint not in _RANK_SOURCES or not sample.mhc:
            raise ValueError("A percentile endpoint and MHC context are required")
        scope: dict[str, Any] = {
            "checkpoint": self.checkpoint_id,
            "endpoint": question.endpoint,
            "mhc": [
                (m.groove1, m.groove2, m.grooves_on_same_chain, m.stalk1, m.stalk2)
                for m in sample.mhc
            ],
            "cell": asdict(sample.cell_state),
            "source_context": (
                bool(sample.source_n),
                bool(sample.source_c),
                sample.n_terminus,
                sample.c_terminus,
            ),
        }
        if question.endpoint == "ms_observation_percentile":
            scope["ms"] = _build_context(sample, question.measurement).ms_assay
            scope["charge"] = question.measurement.precursor_charge
        return hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()

    def fit_percentile_reference(
        self, sample: Sample, question: Question, logits: Sequence[float], *, background: str
    ) -> None:
        """Fit one output on reference logits scored with this checkpoint and context."""
        key = self._rank_key(sample, question)
        self._rank_curves[key] = PercentileReference.fit(logits, background=background)

    def export_percentile_references(self) -> dict[str, dict[str, Any]]:
        """Return JSON-compatible curves scoped to a specific set of weights."""
        if self.checkpoint_id == "in_memory":
            raise ValueError("Assign a unique checkpoint_id before exporting references")
        return {key: asdict(curve) for key, curve in self._rank_curves.items()}

    def load_percentile_references(self, references: Mapping[str, Mapping[str, Any]]) -> None:
        self._rank_curves.update(
            {key: PercentileReference(**ref) for key, ref in references.items()}
        )

    def batch(self, requests: Sequence[tuple[Sample, Question]]) -> list[Answer]:
        """Answer in order, sharing the same forward pass and logits with percentile requests."""
        direct: list[tuple[Sample, Question]] = []
        positions: list[int] = []
        indices: dict[tuple[int, str, Measurement], int] = {}
        for sample, question in requests:
            source = _RANK_SOURCES.get(question.endpoint, resolve_v9_endpoint(question.endpoint))
            key = (id(sample), source, question.measurement)
            if key not in indices:
                indices[key] = len(direct)
                direct.append((sample, Question(source, question.measurement)))
            positions.append(indices[key])
        scores = self._score(direct)
        results = []
        for (sample, question), index in zip(requests, positions, strict=True):
            answer = replace(scores[index], endpoint=question.endpoint)
            if (
                question.endpoint == "binding_register_distribution"
                and answer.status == "ok"
                and "by_allele" not in answer.metadata
            ):
                # A best-window heuristic from an older model is not a distribution.
                answer = replace(
                    answer,
                    value=None,
                    status="unavailable",
                    issues=("no_register_distribution",),
                    metadata={},
                )
            if question.endpoint in _RANK_SOURCES:
                score = answer.value
                answer = replace(answer, value=None, unit="percent", uncertainty_log_var=None)
                if score is not None:
                    curve = self._rank_curves.get(self._rank_key(sample, question))
                    if curve is None:
                        answer = replace(
                            answer, status="unavailable", issues=("no_matching_reference",)
                        )
                    else:
                        percent, log_percent, outside = curve.evaluate(score)
                        answer = replace(
                            answer,
                            value=percent,
                            status="calibrated",
                            metadata={
                                "background": curve.background,
                                "reference_size": curve.size,
                                "log_percentile": log_percent,
                                "extrapolated": outside,
                            },
                        )
            results.append(answer)
        return results

    @torch.no_grad()
    def _score(self, requests: Sequence[tuple[Sample, Question]]) -> list[Answer]:
        out: list[Answer | None] = [None] * len(requests)
        active_pos: list[int] = []
        active_obs: list[Observation] = []
        active_key: list[str] = []

        for idx, (sample, q) in enumerate(requests):
            req_ep = q.endpoint
            ep = resolve_v9_endpoint(req_ep)
            if ep not in V9_OUTPUT_UNITS:
                raise ValueError(f"Unknown V9 endpoint: {req_ep!r}")
            unit = V9_OUTPUT_UNITS[ep]
            issue = _UNAVAILABLE_ENDPOINTS.get(ep)
            if ep in ("tm", "td50") and self.model.config.shared_stability:
                issue = None if ep in self.verified_endpoints else "no_verified_training_data"
            if ep == "elution_amount":
                unit = f"log10_{q.measurement.amount_unit}"
                if unit not in self.model.ms_amount_heads:
                    issue = "no_calibrated_amount_head"
            if (
                ep
                in (
                    "apc_ms_observation",
                    "elution_intensity",
                    "elution_amount",
                    "retention_time",
                    "ion_mobility",
                    "detectability",
                )
                and q.measurement.alkylation_state == "mixed"
                and not self.model.config.learn_mixed_alkylation
            ):
                issue = "mixed_alkylation_not_supported"
            if issue:
                out[idx] = Answer(
                    observation_id=sample.observation_id,
                    endpoint=req_ep,
                    value=None,
                    unit=unit,
                    status="unavailable",
                    issues=(issue,),
                    checkpoint=self.checkpoint_id,
                )
                continue
            missing: list[str] = []
            if not sample.peptide:
                missing.append("peptide")
            if ep in _REQUIRES_MHC and not sample.mhc:
                missing.append("mhc")
            if ep in _REQUIRES_PAIRED_TCR and not (sample.tcr_a and sample.tcr_b):
                missing.append("tcr_a_and_tcr_b")
            if missing:
                out[idx] = Answer(
                    observation_id=sample.observation_id,
                    endpoint=req_ep,
                    value=None,
                    unit=unit,
                    status="missing_context",
                    missing=tuple(missing),
                    checkpoint=self.checkpoint_id,
                )
                continue
            obs, key = _sample_question_to_observation(sample, q)
            active_pos.append(idx)
            active_obs.append(obs)
            active_key.append(key)

        if active_obs:
            fb = self.model.forward_batch(active_obs, compute_receptors=True)
            vals_by_key = {
                k: fb[k].detach().float().cpu().tolist()
                for k in ("primary_mu", "primary_log_var", "q1_mu", "row_log_n_surface")
                if k in fb
            }
            grades = None
            calls = self.model.binding_calls
            if (
                calls is not None
                and calls.grade_gaps is not None
                and "binding_strength" in self.verified_endpoints
            ):
                grades = calls.grade_log_probabilities(fb["primary_mu"]).exp().cpu().tolist()
            need_reg = any(k == "binding_register" for k in active_key)
            reg_cpu = _extract_reg_info_cpu(fb.get("q0")) if need_reg else None
            by_pair = reg_cpu.get("by_pair") if reg_cpu is not None else None
            register_offsets = [0]
            explained = None
            if by_pair and "presentation_registers" in fb:
                for pair in fb["cand_pair_ids"]:
                    register_offsets.append(register_offsets[-1] + len(by_pair[pair]))
                explained = fb["presentation_registers"]["presentation_weights"].cpu().tolist()
            for j, pos in enumerate(active_pos):
                sample, q = requests[pos]
                req_ep = q.endpoint
                ep = resolve_v9_endpoint(req_ep)
                meas = q.measurement
                unit = (
                    f"log10_{meas.amount_unit}" if ep == "elution_amount" else V9_OUTPUT_UNITS[ep]
                )
                status = "ok"
                used = ["peptide"]
                if sample.mhc and ep in _REQUIRES_MHC:
                    used.append("mhc")
                if active_key[j] == "binding_register":
                    bc = fb["row_best_q0"][j]
                    reg_d = (
                        decode_binding_register(
                            sample.peptide,
                            fb.get("q0"),
                            fb["cand_pair_ids"][bc],
                            cached_cpu=reg_cpu,
                        )
                        if bc >= 0
                        else None
                    )
                    if reg_d is not None and by_pair:
                        first, last = fb["row_cand_spans"][j]
                        alleles = []
                        for candidate in range(first, last):
                            pair = fb["cand_pair_ids"][candidate]
                            placements = []
                            for index, (start, length, weight, _) in enumerate(by_pair[pair]):
                                end = start + length
                                placement = {
                                    "start": start,
                                    "end": end,
                                    "core": sample.peptide[start:end],
                                    "n_pfr": sample.peptide[:start],
                                    "c_pfr": sample.peptide[end:],
                                    "binding_weight": weight,
                                }
                                if explained is not None:
                                    offset = register_offsets[candidate]
                                    placement["presentation_weight"] = explained[offset + index]
                                placements.append(placement)
                            alleles.append(placements)
                        reg_d["by_allele"] = alleles
                    if reg_d is None:
                        out[pos] = Answer(
                            observation_id=sample.observation_id,
                            endpoint=req_ep,
                            value=None,
                            unit=unit,
                            status="unavailable",
                            issues=("binding_register_unavailable",),
                            used=tuple(used),
                            checkpoint=self.checkpoint_id,
                        )
                    else:
                        out[pos] = Answer(
                            observation_id=sample.observation_id,
                            endpoint=req_ep,
                            value=float(reg_d["core_start"]),
                            unit=unit,
                            status=status,
                            used=tuple(used),
                            checkpoint=self.checkpoint_id,
                            metadata=reg_d,
                        )
                    continue
                raw_v = float(vals_by_key[active_key[j]][j])
                lv = (
                    float(vals_by_key["primary_log_var"][j])
                    if active_key[j] == "primary_mu" and "primary_log_var" in vals_by_key
                    else None
                )
                metadata: dict[str, Any] = {}
                if ep == "qualitative_binding" and calls is not None:
                    lv = None
                    metadata["binding_scale"] = binding_scale(active_obs[j].assay_method)
                    metadata["positive_probability"] = float(np.exp(-np.logaddexp(0.0, -raw_v)))
                    if grades is not None:
                        metadata["strength_probabilities"] = dict(
                            zip(("negative", "low", "intermediate", "high"), grades[j], strict=True)
                        )
                if ep in _REQUIRES_PAIRED_TCR:
                    used.extend(("tcr_a", "tcr_b"))
                if ep == "ion_mobility" and meas.precursor_charge is not None:
                    used.append("precursor_charge")
                if ep == "retention_time" and meas.run_id and meas.run_id in self._rt_calibrations:
                    sl, ic, cal_u = self._rt_calibrations[meas.run_id]
                    raw_v = sl * raw_v + ic
                    unit = cal_u
                    status = "calibrated"
                    used.append("run_calibration")
                elif ep == "ion_mobility" and meas.run_id and meas.run_id in self._im_calibrations:
                    sl, ic = self._im_calibrations[meas.run_id]
                    raw_v = sl * raw_v + ic
                    status = "calibrated"
                    used.append("run_calibration")
                out[pos] = Answer(
                    observation_id=sample.observation_id,
                    endpoint=req_ep,
                    value=raw_v,
                    unit=unit,
                    status=status,
                    uncertainty_log_var=lv,
                    metadata=metadata,
                    used=tuple(used),
                    checkpoint=self.checkpoint_id,
                )

        return [a for a in out if a is not None]

    def answer(self, sample: Sample, question: Question) -> Answer:
        return self.batch([(sample, question)])[0]

    def predict_register(self, sample: Sample) -> Answer:
        """Return the predicted binding core, offset, flanks, and candidate distribution."""
        return self.answer(sample, Question("binding_register"))

    def panel(
        self,
        sample: Sample,
        questions: Sequence[Question] | None = None,
        *,
        measurement: Measurement | None = None,
    ) -> dict[str, Answer]:
        """Return the standard panel, or a user-selected set with unique result names."""
        if questions is None:
            conditions = measurement or Measurement()
            endpoints = DEFAULT_PANEL
            if sample.tcr_a and sample.tcr_b:
                endpoints += ("tcr_binding", "individual_response")
            questions = [Question(endpoint, conditions) for endpoint in endpoints]
        elif measurement is not None:
            raise ValueError("Pass conditions on individual questions for a custom panel")
        names = [q.name or q.endpoint for q in questions]
        if len(set(names)) != len(names):
            raise ValueError("Use unique Question names for repeated endpoints")
        answers = self.batch([(sample, q) for q in questions])
        return dict(zip(names, answers, strict=True))

    def measure(
        self,
        sample: Sample,
        *,
        precursor_charge: int | None = None,
        run_id: str | None = None,
        include_detectability: bool = True,
    ) -> dict[str, Answer]:
        """Return generalizing instrument readings (RT + IM + optional detectability)."""
        meas = Measurement(precursor_charge=precursor_charge, run_id=run_id)
        qs = [Question("retention_time", meas), Question("ion_mobility", meas)]
        if include_detectability:
            qs.append(Question("detectability", meas))
        return self.panel(sample, qs)


__all__ = [
    "Answer",
    "DEFAULT_PANEL",
    "CellState",
    "Measurement",
    "PrestoV9Unified",
    "Question",
    "Sample",
    "V9_ENDPOINT_ALIASES",
    "V9_OUTPUT_UNITS",
    "resolve_v9_endpoint",
]
