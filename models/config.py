"""Presto V9 configuration, canonical constants, output head resolvers, and bag math."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, replace
import math
from typing import Any

import numpy as np
import torch

from ..data.modular import AA, SOURCE_LOCALIZATIONS, Observation
from .binding_interfaces import VALID_PFR_POS_MODES
from .imgt_groove import VALID_V8_IMGT_GRID_MODES

PRESTO_MODEL_VERSION: str = "9.0"
PRESTO_CONFIG_SCHEMA_VERSION: int = 2
SUPPORTED_PRESTO_CONFIG_SCHEMA_VERSIONS: frozenset[int] = frozenset({2})

DEFAULT_CELL_TYPES: tuple[str, ...] = (
    "pbmc_leukocyte",
    "modc",
    "primary_b_cell",
    "b_lcl",
    "monoallelic_host",
    "hap1",
    "tumor_line",
    "t2_tap_deficient",
)

DEFAULT_BINDING_ENDPOINTS: tuple[str, ...] = (
    "ic50",
    "kd",
    "ec50",
    "kd_via_ic50",
    "kd_via_ec50",
    "qualitative_binding",
)


def _segment_logsumexp_and_softmax(
    values: torch.Tensor, seg_ids: torch.Tensor, n_segs: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Numerically stable vectorized segment logsumexp + softmax (CPU & CUDA bf16-safe)."""
    dev, dt = values.device, values.dtype
    vf = values.float()
    seg_max = torch.full((n_segs,), -1e9, device=dev, dtype=torch.float32)
    seg_max.scatter_reduce_(0, seg_ids, vf.detach(), reduce="amax", include_self=False)
    shifted = vf - seg_max.index_select(0, seg_ids)
    exp_v = torch.exp(shifted)
    seg_sum = torch.zeros((n_segs,), device=dev, dtype=torch.float32)
    seg_sum.index_add_(0, seg_ids, exp_v)
    lse = seg_max + torch.log(seg_sum.clamp_min(1e-30))
    weights = exp_v / seg_sum.index_select(0, seg_ids).clamp_min(1e-30)
    return lse.to(dtype=dt), weights.to(dtype=dt)


def resolve_row_immune_species(row: Observation) -> str | None:
    """Resolve canonical host immune species using schema-valid ``ROLES`` (#217).

    Priority: ``context.species_overrides`` > ``context.species`` across schema-valid
    host roles (``immune``, ``repertoire``, ``apc``), falling back to ``mhc[0].species1`` /
    ``species2``. Used identically by receptor docking and optional thymic tolerance.
    """
    sp_map = {
        **(row.context.species or {}),
        **(row.context.species_overrides or {}),
    }
    for role in ("immune", "repertoire", "apc"):
        val = sp_map.get(role)
        if val and str(val).strip():
            return str(val).strip()
    if row.mhc:
        if row.mhc[0].species1 and str(row.mhc[0].species1).strip():
            return str(row.mhc[0].species1).strip()
        if row.mhc[0].species2 and str(row.mhc[0].species2).strip():
            return str(row.mhc[0].species2).strip()
    return None


VALID_GROOVE_GRID_MODES: tuple[str, ...] = VALID_V8_IMGT_GRID_MODES
VALID_BAG_AGG_MODES: tuple[str, ...] = (
    "logmeanexp",
    "logsumexp",
    "bag_locus_logsumexp",
)
VALID_SEQUENCE_POS_ENCODINGS: tuple[str, ...] = (
    "rope",
    "sinusoidal",
)
VALID_MS_ENCODER_MODES: tuple[str, ...] = (
    "dedicated",
    "shared",
    "shared_rope_adapter",
    "shared_rope_adapter_detach_fly",
)
VALID_TCR_PEP_SURFACE_MODES: tuple[str, ...] = (
    "default",
    "core_rel_surface",
    "core_rel_surface_physchem",
)

MODEL_SIZE_PRESETS: dict[str, dict[str, int]] = {
    "XS": {"d_model": 64, "n_layers": 1, "n_heads": 4, "d_ff": 128, "d_ctx": 64},
    "S": {"d_model": 192, "n_layers": 3, "n_heads": 6, "d_ff": 768, "d_ctx": 128},
    "M": {"d_model": 256, "n_layers": 4, "n_heads": 8, "d_ff": 1024, "d_ctx": 128},
    "L": {"d_model": 384, "n_layers": 6, "n_heads": 8, "d_ff": 1536, "d_ctx": 128},
    "XL": {"d_model": 512, "n_layers": 8, "n_heads": 8, "d_ff": 2048, "d_ctx": 128},
}
_SIZE_PRESET_ALIASES: dict[str, str] = {
    "S_2.6M": "S",
    "M_5.3M": "M",
    "L_15M": "L",
    "XL_32M": "XL",
}


def _aggregate_allele_bag_logits(
    scores: torch.Tensor,
    seg_ids: torch.Tensor,
    n_segs: int,
    bag_cnt: torch.Tensor,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Aggregate per-allele presentation logits over each row's candidate MHC bag.

    Returns ``(bag_logit [n_segs], resp_weights [n_cands])``:
      - ``"logmeanexp"``: ``logsumexp(s) - log(|A|)``, ``w = softmax(s)``.
      - ``"logsumexp"`` / ``"bag_locus_logsumexp"`` (physical additive surface copies
        ``N_tot = sum_a N_a``): ``logsumexp(s)``, ``w = softmax(s) = N_a / N_tot``.
    """
    lse, w = _segment_logsumexp_and_softmax(scores, seg_ids, n_segs)
    if mode in ("logsumexp", "bag_locus_logsumexp"):
        return lse, w
    log_bag = torch.log(bag_cnt.float().clamp_min(1.0))
    return lse - log_bag, w


_AA_ASCII_LUT = np.zeros(128, dtype=np.int64)
for _idx, _ch in enumerate(AA, start=1):
    _AA_ASCII_LUT[ord(_ch)] = _idx

_FLANK_AA_LUT = np.full(128, 20, dtype=np.int64)
for _idx, _ch in enumerate(AA):
    _FLANK_AA_LUT[ord(_ch)] = _idx

_LOC_TO_IDX = {loc: idx for idx, loc in enumerate(SOURCE_LOCALIZATIONS)}
# Full canonical cell-type vocabulary aligned with data/corpus_builder.py (all 14 corpus
# types + legacy V6 names) with case-insensitive alias normalization so zero corpus rows drop!
_CANONICAL_CELL_TYPES: tuple[str, ...] = (
    *DEFAULT_CELL_TYPES,
    "ebv_lcl",
    "macrophage_monocyte",
    "t_cell_lineage",
    "melanoma",
    "glioma_neural_tumor",
    "sarcoma_stromal_tumor",
    "hematologic_tumor",
    "carcinoma",
    "tumor_unspecified",
    "healthy_tissue",
)
_CELL_TO_IDX: dict[str, int] = {ct: idx for idx, ct in enumerate(_CANONICAL_CELL_TYPES)}
_CELL_TYPE_NORM_ALIASES: dict[str, str] = {
    "b_lcl": "ebv_lcl",
    "lcl": "ebv_lcl",
    "b_cell": "primary_b_cell",
    "monoallelic_b_cell": "monoallelic_host",
    "dendritic_cell": "modc",
    "dc": "modc",
    "pbmc": "pbmc_leukocyte",
    "t2": "t2_tap_deficient",
}


def _normalize_cell_type(ct: str | None) -> str | None:
    if not ct:
        return None
    norm = str(ct).strip().lower()
    if norm in _CELL_TO_IDX:
        return norm
    hit = _CELL_TYPE_NORM_ALIASES.get(norm)
    if hit:
        return hit
    from ..data.biological_context import canonicalize_cell_type

    mapped = canonicalize_cell_type(cell_type=ct)
    return mapped if (mapped in _CELL_TO_IDX) else None


def _extract_precursor_charge(row: Observation) -> int | None:
    """Extract physical gas-phase precursor charge ``z in 1..6`` from provenance or acquisition."""
    prov = row.provenance or {}
    raw = prov.get("precursor_charge")
    if raw is None and row.context.acquisition:
        raw = row.context.acquisition.get("precursor_charge")
    if raw is None:
        return None
    try:
        fv = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fv):
        return None
    iv = int(round(fv))
    return iv if 1 <= iv <= 6 else None


_CANONICAL_OUTPUT_TYPES: tuple[str, ...] = (
    "dissociation_constant",  # Shared base physical quantity for ic50/kd/ec50/kd_via_*
    "qualitative_binding",
    "pmhc_quantity",
    "half_life",
    "koff",
    "kon",
    "tm",
    "td50",
    "processing_cleavage",
    "processing_transport",
    "surface_presentation",
    "cellular_quantity",
    "ms_detectability",
    "ms_detectability_dda",
    "ms_detectability_dia",
    "ms_detectability_targeted",
    "ms_retention_time",
    "ms_ion_mobility",
    "elution_observation",
    "elution_quantity",
    "elution_quantity_dda",
    "elution_quantity_dia",
    "elution_quantity_targeted",
    "receptor_docking",
    "tcr_binding",
    "tcr_response",
    "pmhc_multimer",
    "soluble_factor_release",
    "activation_or_proliferation",
    "cytotoxicity",
    # Appended at the end so indices 0..29 remain bit-for-bit compatible with legacy checkpoints!
    "processing_cleavage_n",
    "processing_cleavage_c",
    "tap_ic50",
    "endogenous_processing_score",
)
_OUT_TYPE_TO_IDX = {k: i for i, k in enumerate(_CANONICAL_OUTPUT_TYPES)}
# Physical scale centers at Step 0 so log10(IC50) starts at 500 nM (2.70) instead of 1 nM (0.0),
# preventing Step-0 readout gradient explosion & Boltzmann binding saturation.
_CANONICAL_PRIOR_BIAS: dict[str, float] = {
    "dissociation_constant": 2.70,  # log10(500 nM)
    "half_life": 1.50,  # log10(32 min)
    "koff": -3.50,  # log10(1/s)
    "kon": 5.00,  # log10(1/(M*s))
    "ms_ion_mobility": 1.00,  # physical TIMS 1/K0 (V*s/cm^2)
    "tap_ic50": 3.00,  # log10(1,000 nM) Peters 2003 TAP affinity center
}
# Endpoints that measure the same underlying physical dissociation constant (log10 nM)
# share ``dissociation_constant`` base embedding + a zero-init endpoint residual delta!
_AFFINITY_ENDPOINT_DELTAS: tuple[str, ...] = ("ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50")
# Distinct physical affinity & stability assay heads:
# - ``ic50_radio_purified``: canonical Kd anchor (0.000 shift vs kd_via_ic50 radio)
# - ``ic50_fluor_purified``: (z_bind, z_mhc) -> learns +1.5 MHC-I FITC vs ~0 MHC-II DELFIA
# - ``ic50_cellular`` & ``ec50_cellular``: live-cell displacement/stabilization (+1.5..+2.2)
# - ``kd_direct_purified``: direct-binding folding Kd/EC50 without competitive tracer shift
AFFINITY_ASSAY_OFFSET_BOUNDS: dict[str, float] = {
    "ic50_fluor_purified": 2.5,
    "ic50_cellular": 3.0,
    "kd_direct_purified": 1.5,
    "ec50_cellular": 3.0,
}
STABILITY_HALF_LIFE_HEADS: tuple[str, ...] = ("half_life_radio", "half_life_fluor")


def resolve_binding_output_head(endpoint: str, assay_method: Any = None) -> str:
    """Map ``(endpoint, assay_method)`` to its canonical physical equilibrium-binding head."""
    ep = str(endpoint or "").strip().lower()
    if ep == "qualitative_binding":
        return "qualitative_binding"
    if ep == "affinity_mixed":
        return "affinity_mixed"
    det = str(getattr(assay_method, "detector", "") or "").strip().lower()
    prep = str(getattr(assay_method, "preparation", "") or "").strip().lower()
    mech = str(getattr(assay_method, "mechanism", "") or "").strip().lower()
    rev = str(getattr(assay_method, "review_status", "") or "").strip().lower()
    if ep in ("ic50", "kd_via_ic50") or (ep == "kd" and mech == "competitive"):
        if prep == "cellular":
            return "ic50_cellular"
        if det in ("fluorescence", "fluorescence_or_luminescence") and (
            rev != "protocol_citation_conflict"
        ):
            return "ic50_fluor_purified"
        return "ic50_radio_purified"
    if ep == "ec50":
        return "ec50_cellular" if prep == "cellular" else "kd_direct_purified"
    if ep in ("kd", "kd_via_ec50"):
        return "kd_direct_purified"
    return ep or "ic50_radio_purified"


def resolve_stability_output_head(endpoint: str, assay_method: Any = None) -> str:
    """Map ``(endpoint, assay_method)`` to its canonical kinetic/thermal stability head."""
    ep = str(endpoint or "").strip().lower()
    if ep == "half_life":
        det = str(getattr(assay_method, "detector", "") or "").strip().lower()
        if det == "radioactivity":
            return "half_life_radio"
        if det in ("fluorescence", "fluorescence_or_luminescence"):
            return "half_life_fluor"
        return "half_life"
    return ep or "half_life"


_LN2_OVER_60_LOG10 = math.log10(math.log(2.0) / 60.0)


@dataclass(frozen=True)
class BackboneConfig:
    """Stage 0 shared macromolecule sequence encoder design parameters."""

    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    d_ff: int = 1024
    d_ctx: int = 128
    dropout: float = 0.1
    max_length: int = 512
    pos_encoding: str = "rope"
    conformer_kernel_size: int = 0
    use_qk_norm: bool = False
    use_rmsnorm: bool = False

    def __post_init__(self) -> None:
        if self.pos_encoding not in VALID_SEQUENCE_POS_ENCODINGS:
            raise ValueError(
                f"Unknown pos_encoding={self.pos_encoding!r}; "
                f"expected one of {VALID_SEQUENCE_POS_ENCODINGS}"
            )


@dataclass(frozen=True)
class BindingConfig:
    """Stage 1 pMHC sliding-register binding & thermodynamic stability parameters."""

    groove_grid_mode: str = "binding_groove"
    pfr_pos_mode: str = "default"
    groove_3d_contact_bias: bool = False
    direct_bilinear_rank: int = 16
    kd_residual_bound: float = 0.0
    half_life_residual_bound: float = 0.45
    thermal_anchor: bool = False
    thermal_residual_bound: float = 15.0
    groove_topology_dropout_p: float = 0.15
    aff_fluor_open_bound: float = 0.5
    mod_bound: float = 0.5

    def __post_init__(self) -> None:
        if self.groove_grid_mode not in VALID_GROOVE_GRID_MODES:
            raise ValueError(
                f"Unknown groove_grid_mode={self.groove_grid_mode!r}; "
                f"expected one of {VALID_GROOVE_GRID_MODES}"
            )
        if self.pfr_pos_mode not in VALID_PFR_POS_MODES:
            raise ValueError(
                f"Unknown pfr_pos_mode={self.pfr_pos_mode!r}; expected one of {VALID_PFR_POS_MODES}"
            )


@dataclass(frozen=True)
class ProcessingConfig:
    """Stage 2 endogenous antigen processing & optional ERAP trimming kinetics."""

    mechanistic_erap: bool = False
    erap_max_precursor_ext: int = 8
    flank_window: int = 12


@dataclass(frozen=True)
class PresentationConfig:
    """Stage 3 Langmuir surface loading, register editing, and multi-allele bag aggregation."""

    bag_agg_mode: str = "logmeanexp"
    register_preserving: bool = True
    wt_delta_bound: float = 1.5
    loading_half_max_kd_nm: float = 500.0

    def __post_init__(self) -> None:
        if self.bag_agg_mode not in VALID_BAG_AGG_MODES:
            raise ValueError(
                f"Unknown bag_agg_mode={self.bag_agg_mode!r}; expected one of {VALID_BAG_AGG_MODES}"
            )
        if float(self.loading_half_max_kd_nm) <= 0.0:
            raise ValueError("loading_half_max_kd_nm must be > 0 nM")


@dataclass(frozen=True)
class MassSpecConfig:
    """Stage 4 strictly MHC-free MS flyability, retention time, and ion mobility."""

    encoder_mode: str = "dedicated"
    charge_dropout_p: float = 0.25

    def __post_init__(self) -> None:
        if self.encoder_mode not in VALID_MS_ENCODER_MODES:
            raise ValueError(
                f"Unknown encoder_mode={self.encoder_mode!r}; "
                f"expected one of {VALID_MS_ENCODER_MODES}"
            )


@dataclass(frozen=True)
class RecognitionConfig:
    """Stage 5 upstream-detached TCR / NK / population immunogenicity recognition."""

    core_relative: bool = True
    tcr_surface_mode: str = "default"
    n_tcr_slots: int = 16

    def __post_init__(self) -> None:
        if self.tcr_surface_mode not in VALID_TCR_PEP_SURFACE_MODES:
            raise ValueError(
                f"Unknown tcr_surface_mode={self.tcr_surface_mode!r}; "
                f"expected one of {VALID_TCR_PEP_SURFACE_MODES}"
            )


_STAGE_FIELD_MAP: dict[str, tuple[str, str]] = {
    # Stage 0: backbone
    "d_model": ("backbone", "d_model"),
    "n_layers": ("backbone", "n_layers"),
    "n_heads": ("backbone", "n_heads"),
    "d_ff": ("backbone", "d_ff"),
    "d_ctx": ("backbone", "d_ctx"),
    "dropout": ("backbone", "dropout"),
    "max_length": ("backbone", "max_length"),
    "pos_encoding": ("backbone", "pos_encoding"),
    "sequence_pos_encoding": ("backbone", "pos_encoding"),
    "conformer_kernel_size": ("backbone", "conformer_kernel_size"),
    "use_qk_norm": ("backbone", "use_qk_norm"),
    "use_rmsnorm": ("backbone", "use_rmsnorm"),
    # Stage 1: binding
    "groove_grid_mode": ("binding", "groove_grid_mode"),
    "binding_groove_tier": ("binding", "groove_grid_mode"),
    "pfr_pos_mode": ("binding", "pfr_pos_mode"),
    "groove_3d_contact_bias": ("binding", "groove_3d_contact_bias"),
    "direct_bilinear_rank": ("binding", "direct_bilinear_rank"),
    "kd_residual_bound": ("binding", "kd_residual_bound"),
    "boltzmann_kd_residual_bound": ("binding", "kd_residual_bound"),
    "half_life_residual_bound": ("binding", "half_life_residual_bound"),
    "half_life_kinetic_residual_bound": ("binding", "half_life_residual_bound"),
    "thermal_anchor": ("binding", "thermal_anchor"),
    "thermodynamic_thermal_anchor": ("binding", "thermal_anchor"),
    "thermal_residual_bound": ("binding", "thermal_residual_bound"),
    "groove_topology_dropout_p": ("binding", "groove_topology_dropout_p"),
    "aff_fluor_open_bound": ("binding", "aff_fluor_open_bound"),
    "mod_bound": ("binding", "mod_bound"),
    "binding_mod_bound": ("binding", "mod_bound"),
    # Stage 2: processing
    "mechanistic_erap": ("processing", "mechanistic_erap"),
    "use_mechanistic_erap_module": ("processing", "mechanistic_erap"),
    "erap_max_precursor_ext": ("processing", "erap_max_precursor_ext"),
    "flank_window": ("processing", "flank_window"),
    # Stage 3: presentation
    "bag_agg_mode": ("presentation", "bag_agg_mode"),
    "register_preserving": ("presentation", "register_preserving"),
    "register_preserving_presentation": ("presentation", "register_preserving"),
    "wt_delta_bound": ("presentation", "wt_delta_bound"),
    "pres_wt_delta_bound": ("presentation", "wt_delta_bound"),
    "wildtype_loading_residual_bound": ("presentation", "wt_delta_bound"),
    "loading_half_max_kd_nm": ("presentation", "loading_half_max_kd_nm"),
    "loading_half_max_kd_nm_init": ("presentation", "loading_half_max_kd_nm"),
    # Stage 4: mass_spec
    "encoder_mode": ("mass_spec", "encoder_mode"),
    "ms_encoder_mode": ("mass_spec", "encoder_mode"),
    "charge_dropout_p": ("mass_spec", "charge_dropout_p"),
    # Stage 5: recognition
    "core_relative": ("recognition", "core_relative"),
    "core_relative_recognition": ("recognition", "core_relative"),
    "tcr_surface_mode": ("recognition", "tcr_surface_mode"),
    "tcr_pep_surface_mode": ("recognition", "tcr_surface_mode"),
    "n_tcr_slots": ("recognition", "n_tcr_slots"),
}

_STAGE_TYPES: dict[str, type[Any]] = {
    "backbone": BackboneConfig,
    "binding": BindingConfig,
    "processing": ProcessingConfig,
    "presentation": PresentationConfig,
    "mass_spec": MassSpecConfig,
    "recognition": RecognitionConfig,
}


def _resolve_ms_encoder_mode(raw_mode: Any, dedicated_flag: Any, *, default_dedicated: bool) -> str:
    mode = str(raw_mode or "").strip()
    if mode in VALID_MS_ENCODER_MODES:
        return mode
    if mode in ("", "default"):
        is_ded = default_dedicated if dedicated_flag is None else bool(dedicated_flag)
        return "dedicated" if is_ded else "shared"
    return mode


@dataclass(frozen=True)
class PrestoConfig:
    """Coherent 6-stage architectural design API for Presto (model_version='9.0').

    All 18 established Presto v9 architectural invariants (IMGT binding groove, direct pocket
    bilinear, anchor-pinned bulge, unified register priors, occupancy-weighted pocket energy,
    dual processing, Langmuir loading, openness-gated context, thermodynamic half-life anchor,
    distinct physical binding heads, upstream-detached recognition + TCR/KIR rim + separate NK
    head, physical m/z ion mobility, MS biophysics protocol, separate lab digestion) are always
    active. This config exposes only the clean orthogonal design parameters organized by stage.
    """

    model_version: str = PRESTO_MODEL_VERSION
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    binding: BindingConfig = field(default_factory=BindingConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    presentation: PresentationConfig = field(default_factory=PresentationConfig)
    mass_spec: MassSpecConfig = field(default_factory=MassSpecConfig)
    recognition: RecognitionConfig = field(default_factory=RecognitionConfig)
    groove_grid_slots: tuple[tuple[str, str], ...] = ()
    q5_rim_slots: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.groove_grid_slots:
            object.__setattr__(
                self,
                "groove_grid_slots",
                tuple((str(h), str(p)) for h, p in self.groove_grid_slots),
            )
        if self.q5_rim_slots:
            object.__setattr__(
                self,
                "q5_rim_slots",
                tuple((str(h), str(p)) for h, p in self.q5_rim_slots),
            )

    @classmethod
    def preset(cls, size: str = "M", **overrides: Any) -> PrestoConfig:
        """Build a modern Presto V9 config from size preset (``XS``/``S``/``M``/``L``/``XL``)."""
        key = _SIZE_PRESET_ALIASES.get(str(size), str(size))
        if key not in MODEL_SIZE_PRESETS:
            valid = ", ".join(sorted(MODEL_SIZE_PRESETS))
            raise ValueError(f"Unknown size preset {size!r}; choose from: {valid}")
        p = MODEL_SIZE_PRESETS[key]
        base = cls(
            backbone=BackboneConfig(
                d_model=p["d_model"],
                n_layers=p["n_layers"],
                n_heads=p["n_heads"],
                d_ff=p["d_ff"],
                d_ctx=p["d_ctx"],
            )
        )
        return base.with_updates(**overrides) if overrides else base

    @classmethod
    def from_flat(cls, **kwargs: Any) -> PrestoConfig:
        """Build ``PrestoConfig`` from flat short or canonical parameter names."""
        return cls().with_updates(**kwargs)

    def with_updates(self, **overrides: Any) -> PrestoConfig:
        """Return a new ``PrestoConfig`` with stage sub-configs or flat fields updated."""
        if not overrides:
            return self
        ov = dict(overrides)
        # Reconcile legacy dedicated_ms_encoder / ms_encoder_mode="default" when supplied
        if "dedicated_ms_encoder" in ov or ov.get("ms_encoder_mode") == "default":
            ded_raw = ov.pop("dedicated_ms_encoder", None)
            mode_raw = ov.pop("ms_encoder_mode", ov.pop("encoder_mode", None))
            ov["encoder_mode"] = _resolve_ms_encoder_mode(
                mode_raw,
                ded_raw,
                default_dedicated=(self.mass_spec.encoder_mode == "dedicated"),
            )
        stage_updates: dict[str, dict[str, Any]] = {}
        top_updates: dict[str, Any] = {}
        for k, v in ov.items():
            if k == "model_version":
                top_updates[k] = str(v)
            elif k in _STAGE_TYPES:
                if not isinstance(v, _STAGE_TYPES[k]):
                    raise TypeError(
                        f"Expected {_STAGE_TYPES[k].__name__} for {k!r}, got {type(v).__name__}"
                    )
                top_updates[k] = v
            elif k in ("groove_grid_slots", "q5_rim_slots"):
                top_updates[k] = tuple((str(h), str(p)) for h, p in v) if v else ()
            elif k in _STAGE_FIELD_MAP:
                st_name, fld_name = _STAGE_FIELD_MAP[k]
                stage_updates.setdefault(st_name, {})[fld_name] = v
            else:
                raise TypeError(f"Unknown PrestoConfig parameter: {k!r}")
        for st_name, fld_dict in stage_updates.items():
            base_st = top_updates.get(st_name, getattr(self, st_name))
            top_updates[st_name] = replace(base_st, **fld_dict)
        return replace(self, **top_updates)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a clean JSON-compatible nested stage dict."""
        d = asdict(self)
        d["schema_version"] = PRESTO_CONFIG_SCHEMA_VERSION
        d["groove_grid_slots"] = [[h, p] for h, p in self.groove_grid_slots]
        d["q5_rim_slots"] = [[h, p] for h, p in self.q5_rim_slots]
        return d

    @classmethod
    def _from_v2_nested_dict(cls, data: Mapping[str, Any]) -> PrestoConfig:
        """Strictly parse a v2 nested ``PrestoConfig`` dict with full dotted error paths (#320)."""
        if "schema_version" in data:
            raw_sv = data["schema_version"]
            if (
                isinstance(raw_sv, bool)
                or not isinstance(raw_sv, int)
                or raw_sv not in SUPPORTED_PRESTO_CONFIG_SCHEMA_VERSIONS
            ):
                raise ValueError(
                    f"Unsupported PrestoConfig schema_version={raw_sv!r}; "
                    f"supported versions: {sorted(SUPPORTED_PRESTO_CONFIG_SCHEMA_VERSIONS)}."
                )
        allowed_top = {
            "schema_version",
            "model_version",
            "groove_grid_slots",
            "q5_rim_slots",
            *_STAGE_TYPES.keys(),
        }
        unknown_top = sorted(str(k) for k in data if k not in allowed_top)
        if unknown_top:
            raise ValueError(f"Unknown PrestoConfig top-level field(s): {unknown_top}")

        kwargs: dict[str, Any] = {}
        if "model_version" in data and data.get("model_version") is not None:
            raw_mv = data["model_version"]
            if not isinstance(raw_mv, str):
                raise TypeError(
                    f"Invalid PrestoConfig field 'model_version': expected str, "
                    f"got {type(raw_mv).__name__}"
                )
            kwargs["model_version"] = raw_mv
        for st_name, st_cls in _STAGE_TYPES.items():
            if st_name not in data:
                continue
            raw_st = data[st_name]
            if isinstance(raw_st, st_cls):
                kwargs[st_name] = raw_st
            elif isinstance(raw_st, Mapping):
                valid_f = {f.name for f in fields(st_cls)}
                bad_f = sorted(f"{st_name}.{k}" for k in raw_st if k not in valid_f)
                if bad_f:
                    raise ValueError(f"Unknown PrestoConfig field(s): {bad_f}")
                kwargs[st_name] = st_cls(**dict(raw_st))
            else:
                raise TypeError(
                    f"Invalid PrestoConfig section '{st_name}': expected mapping or "
                    f"{st_cls.__name__}, got {type(raw_st).__name__}"
                )
        for sk in ("groove_grid_slots", "q5_rim_slots"):
            if sk not in data:
                continue
            sv = data[sk]
            if sv is None:
                kwargs[sk] = ()
            elif isinstance(sv, (list, tuple)):
                kwargs[sk] = tuple((str(h), str(p)) for h, p in sv)
            else:
                raise TypeError(
                    f"Invalid PrestoConfig field '{sk}': expected list or tuple, "
                    f"got {type(sv).__name__}"
                )
        return cls(**kwargs)

    @classmethod
    def _from_legacy_flat_dict(cls, data: Mapping[str, Any]) -> PrestoConfig:
        """Convert an unversioned historical flat checkpoint dict with legacy defaults (#320)."""
        legacy_base = cls(
            backbone=BackboneConfig(pos_encoding="sinusoidal"),
            binding=BindingConfig(
                half_life_residual_bound=1.5,
                groove_topology_dropout_p=0.0,
            ),
            presentation=PresentationConfig(
                register_preserving=False,
                wt_delta_bound=0.0,
            ),
            mass_spec=MassSpecConfig(encoder_mode="shared"),
            recognition=RecognitionConfig(core_relative=False),
        )
        updates: dict[str, Any] = {}
        # Resolve MS encoder mode from paired (ms_encoder_mode, dedicated_ms_encoder)
        if "ms_encoder_mode" in data or "dedicated_ms_encoder" in data or "encoder_mode" in data:
            raw_m = data.get("ms_encoder_mode", data.get("encoder_mode"))
            raw_ded = data.get("dedicated_ms_encoder")
            updates["encoder_mode"] = _resolve_ms_encoder_mode(
                raw_m, raw_ded, default_dedicated=False
            )
        for k, v in data.items():
            if k in ("ms_encoder_mode", "dedicated_ms_encoder", "encoder_mode"):
                continue
            if k in ("groove_grid_slots", "q5_rim_slots") and isinstance(v, (list, tuple)):
                updates[k] = tuple((str(h), str(p)) for h, p in v)
            elif k in _STAGE_FIELD_MAP:
                updates[k] = v
        return legacy_base.with_updates(**updates)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PrestoConfig:
        """Construct ``PrestoConfig`` from strict v2 nested dict or unversioned legacy flat dict."""
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected Mapping for model_config, got {type(data).__name__}")
        if "schema_version" in data or any(k in data for k in _STAGE_TYPES):
            return cls._from_v2_nested_dict(data)
        return cls._from_legacy_flat_dict(data)

    # Read-only flat attribute delegates for concise internal reads
    @property
    def d_model(self) -> int:
        return self.backbone.d_model

    @property
    def n_layers(self) -> int:
        return self.backbone.n_layers

    @property
    def n_heads(self) -> int:
        return self.backbone.n_heads

    @property
    def d_ff(self) -> int:
        return self.backbone.d_ff

    @property
    def d_ctx(self) -> int:
        return self.backbone.d_ctx

    @property
    def dropout(self) -> float:
        return self.backbone.dropout

    @property
    def max_length(self) -> int:
        return self.backbone.max_length

    @property
    def sequence_pos_encoding(self) -> str:
        return self.backbone.pos_encoding

    @property
    def conformer_kernel_size(self) -> int:
        return self.backbone.conformer_kernel_size

    @property
    def use_qk_norm(self) -> bool:
        return self.backbone.use_qk_norm

    @property
    def use_rmsnorm(self) -> bool:
        return self.backbone.use_rmsnorm

    @property
    def groove_grid_mode(self) -> str:
        return self.binding.groove_grid_mode

    @property
    def binding_groove_tier(self) -> str:
        return self.binding.groove_grid_mode

    @property
    def pfr_pos_mode(self) -> str:
        return self.binding.pfr_pos_mode

    @property
    def groove_3d_contact_bias(self) -> bool:
        return self.binding.groove_3d_contact_bias

    @property
    def direct_bilinear_rank(self) -> int:
        return self.binding.direct_bilinear_rank

    @property
    def boltzmann_kd_residual_bound(self) -> float:
        return self.binding.kd_residual_bound

    @property
    def half_life_kinetic_residual_bound(self) -> float:
        return self.binding.half_life_residual_bound

    @property
    def thermodynamic_thermal_anchor(self) -> bool:
        return self.binding.thermal_anchor

    @property
    def thermal_residual_bound(self) -> float:
        return self.binding.thermal_residual_bound

    @property
    def groove_topology_dropout_p(self) -> float:
        return self.binding.groove_topology_dropout_p

    @property
    def aff_fluor_open_bound(self) -> float:
        return self.binding.aff_fluor_open_bound

    @property
    def binding_mod_bound(self) -> float:
        return self.binding.mod_bound

    @property
    def use_mechanistic_erap_module(self) -> bool:
        return self.processing.mechanistic_erap

    @property
    def erap_max_precursor_ext(self) -> int:
        return self.processing.erap_max_precursor_ext

    @property
    def flank_window(self) -> int:
        return self.processing.flank_window

    @property
    def bag_agg_mode(self) -> str:
        return self.presentation.bag_agg_mode

    @property
    def register_preserving_presentation(self) -> bool:
        return self.presentation.register_preserving

    @property
    def pres_wt_delta_bound(self) -> float:
        return self.presentation.wt_delta_bound

    @property
    def wildtype_loading_residual_bound(self) -> float:
        return self.presentation.wt_delta_bound

    @property
    def loading_half_max_kd_nm_init(self) -> float:
        return self.presentation.loading_half_max_kd_nm

    @property
    def ms_encoder_mode(self) -> str:
        return self.mass_spec.encoder_mode

    @property
    def dedicated_ms_encoder(self) -> bool:
        return self.mass_spec.encoder_mode == "dedicated"

    @property
    def has_ms_adapter_or_dedicated(self) -> bool:
        return self.mass_spec.encoder_mode in (
            "dedicated",
            "shared_rope_adapter",
            "shared_rope_adapter_detach_fly",
        )

    @property
    def has_isolated_ms_flyability(self) -> bool:
        return self.mass_spec.encoder_mode in ("dedicated", "shared_rope_adapter_detach_fly")

    @property
    def charge_dropout_p(self) -> float:
        return self.mass_spec.charge_dropout_p

    @property
    def core_relative_recognition(self) -> bool:
        return self.recognition.core_relative

    @property
    def tcr_pep_surface_mode(self) -> str:
        return self.recognition.tcr_surface_mode

    @property
    def n_tcr_slots(self) -> int:
        return self.recognition.n_tcr_slots


PrestoV8Config = PrestoConfig


@dataclass
class V8Prediction:
    """Simultaneous biological latent + heteroscedastic ``(mu, log_var)`` predictions."""

    observation_id: str
    primary_mu: torch.Tensor
    primary_log_var: torch.Tensor
    q0_biophysics: dict[str, Any] | None = None
    q1_processing: dict[str, Any] | None = None
    q3_presentation: dict[str, Any] | None = None
    q4_ms: dict[str, Any] | None = None
    q5_recognition: dict[str, Any] | None = None
    binding_register: dict[str, Any] | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def binding(self) -> dict[str, Any] | None:
        """Plain-English alias for ``q0_biophysics``."""
        return self.q0_biophysics

    @property
    def processing(self) -> dict[str, Any] | None:
        """Plain-English alias for ``q1_processing``."""
        return self.q1_processing

    @property
    def presentation(self) -> dict[str, Any] | None:
        """Plain-English alias for ``q3_presentation``."""
        return self.q3_presentation

    @property
    def mass_spec(self) -> dict[str, Any] | None:
        """Plain-English alias for ``q4_ms``."""
        return self.q4_ms

    @property
    def recognition(self) -> dict[str, Any] | None:
        """Plain-English alias for ``q5_recognition``."""
        return self.q5_recognition


def _hard_deadzone_open_gate(c_open: torch.Tensor) -> torch.Tensor:
    """Smooth ramp ``[0.15, 0.85] -> [0.0, 1.0]`` with exact 0/1 deadzones.

    Prevents scale-invariant Adam/AdamW from turning tiny ``~0.001`` softmax-tail
    gradients on closed Class I grooves into full ``±lr`` updates on open-groove Class II
    context, endosomal-processing, and stability modules (and vice versa), while remaining
    100% sequence-derived and smooth across the intermediate transition zone.
    """
    return torch.clamp((c_open - 0.15) * (1.0 / 0.70), 0.0, 1.0)
