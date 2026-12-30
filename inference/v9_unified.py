"""Unified Presto V9 Sample / Question / Measurement / Answer inference interface.

Wraps any standalone trained Presto V9 / V8 checkpoint directly in the streamlined, causal
``Sample`` vs ``Measurement`` contract with zero sidecars and zero required ``run_id`` lookup
tables:

  - **Generalizing instrument physics:** ``retention_time`` predicts standardized iRT and
    ``ion_mobility`` predicts physical ``1/K0`` (supporting both recorded and missing
    ``precursor_charge``) on arbitrary unseen labs/runs. Optional few-shot affine per-run
    calibration (``calibrate_run_rt`` / ``calibrate_run_im``) can be layered on top without
    ever causing unseen runs to abstain.
  - **Honest endpoint gating:** ``tm`` / ``thermostability`` (deg C), ``td50`` (deg C), and
    ``thermal_survival`` (folded fraction in ``(0, 1)`` at ``Measurement(temperature_c=T)``)
    expose pMHC thermostability directly; ``tcr_binding`` and ``individual_response``
    explicitly require paired ``tcr_a`` + ``tcr_b`` sequences and never silently fall back to
    population T-cell estimates.
  - **Strict causal boundary:** ``Sample`` carries biological inputs (peptide, MHC, flanks,
    coreceptor, TCR, cell_state); ``Measurement`` carries terminal readout protocol descriptors
    (binding preparation/mechanism/detector, MS acquisition/analyzer/charge, T-cell family/method).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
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
from ..data.tensor_batch import collate_observations_to_v8_batch
from ..models.execution_policy import (
    HardwareRuntimePlanner,
    InferenceExecutionPlan,
    V8CompileRegistry,
)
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
    "thermal_survival": "fraction",
    "processing_cleavage": "logit",
    "processing_transport": "logit",
    "surface_presentation": "logit",
    "apc_ms_observation": "logit",
    "elution_intensity": "log10_intensity",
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
    "tcr_response": "individual_response",
    "thermostability": "tm",
    "melting_temp": "tm",
    "melting_temperature": "tm",
}


def resolve_v9_endpoint(endpoint: str) -> str:
    """Resolve plain-English V9 endpoint aliases to canonical catalog names."""
    return V9_ENDPOINT_ALIASES.get(str(endpoint), str(endpoint))


_UNAVAILABLE_ENDPOINTS: dict[str, str] = {}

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
        "td50",
        "tm",
        "thermal_survival",
        "koff",
        "kon",
        "surface_presentation",
        "apc_ms_observation",
        "elution_intensity",
        "multimer",
        "tcell_response",
        "tcr_binding",
        "individual_response",
    )
)

_REQUIRES_PAIRED_TCR: frozenset[str] = frozenset(("tcr_binding", "individual_response"))

_REQUIRES_RECEPTORS: frozenset[str] = frozenset(
    ("multimer", "tcell_response", "tcr_binding", "individual_response")
)


@dataclass(frozen=True)
class CellState:
    """Biological APC / cellular state (exact zero modulation at wild-type defaults)."""

    cell_type: str | None = None
    delivery: str = "unknown"
    interventions: Mapping[str, str] = field(default_factory=dict)
    cytokines: Mapping[str, float | str] = field(default_factory=dict)
    enzyme: str | None = None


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
    temperature_c: float | None = None
    ph: float | None = None
    tcell_family: str = "soluble_factor_release"
    tcell_response: str = "ifng"
    tcell_method: str = "elispot"


@dataclass(frozen=True)
class Question:
    """Single requested V9 output endpoint paired with its terminal measurement protocol."""

    endpoint: str
    measurement: Measurement = field(default_factory=Measurement)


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
    for k in (
        "acquisition_scheme",
        "analyzer_family",
        "ion_mobility",
        "fragmentation_mode",
        "search_mode",
    ):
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
    prep_vals: dict[str, float] = {}
    prep_units: dict[str, str] = {}
    if meas.temperature_c is not None and math.isfinite(float(meas.temperature_c)):
        prep_vals["temperature_c"] = float(meas.temperature_c)
        prep_units["temperature_c"] = "C"
    if meas.ph is not None and math.isfinite(float(meas.ph)):
        prep_vals["ph"] = float(meas.ph)
        prep_units["ph"] = "pH"
    return Context(
        source_n=sample.source_n,
        source_c=sample.source_c,
        n_terminus=sample.n_terminus,
        c_terminus=sample.c_terminus,
        enzyme=cs.enzyme,
        delivery=cs.delivery,
        coreceptor=sample.coreceptor,
        cell_type=cs.cell_type,
        interventions=interventions,
        cytokines=cytokines,
        ms_assay=ms_assay,
        preparation=prep_vals,
        preparation_units=prep_units,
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
        "td50",
        "tm",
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
    if ep == "thermal_survival":
        return (
            Observation(
                observation_id=sample.observation_id,
                source="v9_query",
                split="predict",
                endpoint="tm",
                peptide=sample.peptide,
                mhc=sample.mhc,
                assay_method=am,
                context=ctx,
                provenance=prov,
            ),
            "thermal_survival",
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
                endpoint="digest_observation",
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
    if ep == "elution_intensity":
        qd = QuantitativeDomain(
            quantity="dia_peak_area",
            unit="log10_intensity",
            transform="identity",
            normalization="within_run_zscore",
            reference="run_median",
        )
        return (
            Observation(
                observation_id=sample.observation_id,
                source="v9_query",
                split="predict",
                endpoint="elution_quantity:dia_peak_area",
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
        execution_plan: InferenceExecutionPlan | None = None,
    ) -> None:
        self.model = model.eval()
        self.checkpoint_id = str(checkpoint_id)
        self._explicit_execution_plan: InferenceExecutionPlan | None = execution_plan
        # Optional few-shot affine calibration (slope, intercept, unit) per run_id
        self._rt_calibrations: dict[str, tuple[float, float, str]] = {}
        self._im_calibrations: dict[str, tuple[float, float]] = {}

    @property
    def execution_plan(self) -> InferenceExecutionPlan:
        """Hardware- and model-aware inference execution plan (auto-refreshed on device moves)."""
        if self._explicit_execution_plan is not None:
            return self._explicit_execution_plan
        return HardwareRuntimePlanner.plan_inference(self.model)

    def enable_compile(self, *, mode: str = "default", dynamic: bool = True) -> list[str]:
        """Compile pure-tensor hot paths when supported by the target device."""
        return V8CompileRegistry.compile_model(
            self.model, mode=mode, dynamic=dynamic, respect_hardware_policy=True
        )

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        device: str | torch.device = "cpu",
        use_ema: bool = True,
    ) -> PrestoV9Unified:
        """Load a standalone Presto V9 / V8 ``.pt`` checkpoint (supports ``device='auto'``)."""
        p = Path(path)
        target_dev = HardwareRuntimePlanner.resolve_device(device)
        digest = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
        ckpt = torch.load(p, map_location=target_dev, weights_only=False)
        cfg_dict = ckpt.get("model_config") or {}
        valid_fields = set(PrestoV8Config.__dataclass_fields__.keys())
        cfg = PrestoV8Config(**{k: v for k, v in cfg_dict.items() if k in valid_fields})
        model = PrestoV8(cfg).to(target_dev)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        ema_sd = ckpt.get("ema_state_dict") if use_ema else None
        if isinstance(ema_sd, Mapping):
            shadow = ema_sd.get("shadow") if isinstance(ema_sd.get("shadow"), Mapping) else ema_sd
            if shadow:
                model.load_state_dict(shadow, strict=False)
        run_tag = str(ckpt.get("run_id") or p.stem)
        return cls(model, checkpoint_id=f"{run_tag}@{digest}")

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

    @torch.inference_mode()
    def batch(
        self,
        requests: Sequence[tuple[Sample, Question]],
        *,
        batch_size: int | None = None,
        use_autocast: bool | None = None,
        use_collated: bool | None = None,
    ) -> list[Answer]:
        """Score an ordered batch of ``(Sample, Question)`` pairs with hardware-aware execution.

        Uses ``HardwareRuntimePlanner.plan_inference`` for hardware-sized chunking, portable
        AMP autocast (BF16/FP16 on CUDA, FP32 on CPU/MPS), collated tensor execution, automatic
        receptor gating (skipping receptor encoding/docking when no T-cell/receptor endpoint is
        requested), and lossless OOM chunk backoff.
        """
        out: list[Answer | None] = [None] * len(requests)
        active_pos: list[int] = []
        active_obs: list[Observation] = []
        active_key: list[str] = []
        active_ep: list[str] = []

        for idx, (sample, q) in enumerate(requests):
            req_ep = q.endpoint
            ep = resolve_v9_endpoint(req_ep)
            if ep not in V9_OUTPUT_UNITS:
                raise ValueError(f"Unknown V9 endpoint: {req_ep!r}")
            unit = V9_OUTPUT_UNITS[ep]
            if ep in _UNAVAILABLE_ENDPOINTS:
                out[idx] = Answer(
                    observation_id=sample.observation_id,
                    endpoint=req_ep,
                    value=None,
                    unit=unit,
                    status="unavailable",
                    issues=(_UNAVAILABLE_ENDPOINTS[ep],),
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
            active_ep.append(ep)

        if active_obs:
            plan = self.execution_plan
            cur_bs = (
                max(1, int(batch_size))
                if (batch_size is not None and int(batch_size) > 0)
                else max(1, int(plan.row_batch_size))
            )
            eff_collated = plan.use_collated if use_collated is None else bool(use_collated)
            n_active = len(active_obs)
            start = 0
            while start < n_active:
                end = min(n_active, start + cur_bs)
                chunk_obs = active_obs[start:end]
                chunk_pos = active_pos[start:end]
                chunk_key = active_key[start:end]
                chunk_ep = active_ep[start:end]
                need_receptors = any(ep in _REQUIRES_RECEPTORS for ep in chunk_ep)
                try:
                    with plan.autocast_context(use_autocast):
                        if eff_collated:
                            coll = collate_observations_to_v8_batch(
                                chunk_obs,
                                self.model,
                                compute_receptors=need_receptors,
                                training=False,
                                pin_memory=plan.pin_memory,
                            )
                            fb = self.model.forward_collated(
                                coll, compute_tcell_candidates=need_receptors
                            )
                        else:
                            fb = self.model.forward_batch(
                                chunk_obs,
                                compute_receptors=need_receptors,
                                compute_tcell_candidates=need_receptors,
                            )
                except (torch.OutOfMemoryError, RuntimeError) as exc:
                    if (
                        not isinstance(exc, torch.OutOfMemoryError)
                        and "out of memory" not in str(exc).lower()
                    ) or cur_bs <= 1:
                        raise
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    cur_bs = max(1, cur_bs // 2)
                    continue

                vals_by_key = {
                    k: fb[k].detach().float().cpu().tolist()
                    for k in (
                        "primary_mu",
                        "primary_log_var",
                        "q1_mu",
                        "row_log_n_surface",
                        "row_thermal_log_survival",
                    )
                    if k in fb and isinstance(fb[k], torch.Tensor)
                }
                tau_c_val = float(
                    self.model._thermal_melt_tau(
                        device=torch.device("cpu"), dtype=torch.float32
                    ).item()
                )
                need_reg = any(k == "binding_register" for k in chunk_key)
                reg_cpu = _extract_reg_info_cpu(fb.get("q0")) if need_reg else None
                for j, pos in enumerate(chunk_pos):
                    sample, q = requests[pos]
                    req_ep = q.endpoint
                    ep = chunk_ep[j]
                    meas = q.measurement
                    unit = V9_OUTPUT_UNITS[ep]
                    status = "ok"
                    used = ["peptide"]
                    if sample.mhc and ep in _REQUIRES_MHC:
                        used.append("mhc")
                    if chunk_key[j] == "binding_register":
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
                    if chunk_key[j] == "thermal_survival":
                        temp_q = (
                            float(meas.temperature_c)
                            if (
                                meas.temperature_c is not None
                                and math.isfinite(float(meas.temperature_c))
                            )
                            else 37.0
                        )
                        tm_c = float(vals_by_key["primary_mu"][j])
                        z_t = (tm_c - temp_q) / max(tau_c_val, 1e-3)
                        z_37 = (tm_c - 37.0) / max(tau_c_val, 1e-3)
                        # Numerically stable logistic folded fraction S(T) in (0, 1)
                        s_t = (
                            1.0 / (1.0 + math.exp(-z_t))
                            if z_t >= 0.0
                            else math.exp(z_t) / (1.0 + math.exp(z_t))
                        )
                        s_37 = (
                            1.0 / (1.0 + math.exp(-z_37))
                            if z_37 >= 0.0
                            else math.exp(z_37) / (1.0 + math.exp(z_37))
                        )
                        rel_37 = (
                            math.exp(float(vals_by_key["row_thermal_log_survival"][j]))
                            if "row_thermal_log_survival" in vals_by_key
                            else (s_t / max(s_37, 1e-12))
                        )
                        if meas.temperature_c is not None:
                            used.append("temperature_c")
                        out[pos] = Answer(
                            observation_id=sample.observation_id,
                            endpoint=req_ep,
                            value=float(s_t),
                            unit=unit,
                            status=status,
                            used=tuple(used),
                            checkpoint=self.checkpoint_id,
                            metadata={
                                "temperature_c": temp_q,
                                "tm_c": tm_c,
                                "tau_c": tau_c_val,
                                "relative_to_37c": float(rel_37),
                            },
                        )
                        continue
                    raw_v = float(vals_by_key[chunk_key[j]][j])
                    lv = (
                        float(vals_by_key["primary_log_var"][j])
                        if chunk_key[j] == "primary_mu" and "primary_log_var" in vals_by_key
                        else None
                    )
                    if ep in _REQUIRES_PAIRED_TCR:
                        used.extend(("tcr_a", "tcr_b"))
                    if ep == "ion_mobility" and meas.precursor_charge is not None:
                        used.append("precursor_charge")
                    if (
                        ep == "retention_time"
                        and meas.run_id
                        and meas.run_id in self._rt_calibrations
                    ):
                        sl, ic, cal_u = self._rt_calibrations[meas.run_id]
                        raw_v = sl * raw_v + ic
                        unit = cal_u
                        status = "calibrated"
                        used.append("run_calibration")
                    elif (
                        ep == "ion_mobility"
                        and meas.run_id
                        and meas.run_id in self._im_calibrations
                    ):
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
                        used=tuple(used),
                        checkpoint=self.checkpoint_id,
                    )
                start = end

        return [a for a in out if a is not None]

    def answer(self, sample: Sample, question: Question) -> Answer:
        return self.batch([(sample, question)])[0]

    def predict_register(self, sample: Sample) -> Answer:
        """Return the predicted binding core, offset, flanks, and candidate distribution."""
        return self.answer(sample, Question("binding_register"))

    def predict_thermostability(
        self,
        sample: Sample,
        *,
        temperatures_c: Sequence[float] = (37.0, 45.0, 55.0, 65.0, 73.0),
    ) -> dict[str, Any]:
        """Return pMHC melting temperatures (``tm``, ``td50`` in C) and folded curve ``S(T)``."""
        reqs: list[tuple[Sample, Question]] = [
            (sample, Question("tm")),
            (sample, Question("td50")),
        ]
        temps = [float(t) for t in temperatures_c]
        for t in temps:
            reqs.append((sample, Question("thermal_survival", Measurement(temperature_c=t))))
        ans = self.batch(reqs)
        return {
            "tm": ans[0],
            "td50": ans[1],
            "survival_curve": {t: a for t, a in zip(temps, ans[2:], strict=True)},
        }

    def panel(self, sample: Sample, questions: Sequence[Question]) -> dict[str, Answer]:
        ans = self.batch([(sample, q) for q in questions])
        return {q.endpoint: a for q, a in zip(questions, ans, strict=True)}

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
    "CellState",
    "Measurement",
    "PrestoV9Unified",
    "Question",
    "Sample",
    "V9_ENDPOINT_ALIASES",
    "V9_OUTPUT_UNITS",
    "resolve_v9_endpoint",
]
