"""Presto V8 configuration, canonical constants, output head resolvers, and bag math."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
import math
from typing import Any
import warnings

import numpy as np
import torch
from torch.nn import functional as F

from ..data.modular import AA, SOURCE_LOCALIZATIONS, Observation
from .binding_interfaces import VALID_PFR_POS_MODES
from .imgt_groove import VALID_V8_IMGT_GRID_MODES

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


VALID_INTERACTION_MODES: tuple[str, ...] = (
    "concat_ffn",
    "add_proj",
    "hadamard_proj",
    "gated_add_hadamard",
)
VALID_Q0_ARCHS: tuple[str, ...] = (
    "sliding_softpocket",
    "sliding_softpocket_fixed",
)
VALID_READOUT_MODES: tuple[str, ...] = (
    "shared_film",
    "split_linear",
    "binding_mlp",
)
VALID_GROOVE_GRID_MODES: tuple[str, ...] = ("resample", *VALID_V8_IMGT_GRID_MODES)
VALID_REGISTER_FREE_ENERGY_MODES: tuple[str, ...] = (
    "none",
    "occupancy_weighted_pocket_energy",
    "full_register_free_energy",
    "frozen_steric_free_energy",
    "exact_equilibrium_partition",
)
VALID_BAG_AGG_MODES: tuple[str, ...] = (
    "logmeanexp",
    "logsumexp",
    "locus_weighted_logsumexp",
    "bag_langmuir_logsumexp",
    "bag_locus_logsumexp",
    "noisy_or",
)
VALID_PRESENTATION_BINDING_MODES: tuple[str, ...] = (
    "linear",
    "langmuir_occupancy",
)
VALID_SEQUENCE_POS_ENCODINGS: tuple[str, ...] = (
    "sinusoidal",
    "rope",
    "rope_closed_early_term",
)
VALID_DISCRETE_TERMINUS_MODES: tuple[str, ...] = (
    "none",
    "class1",
    "class1_and_ms",
)
VALID_MS_ENCODER_MODES: tuple[str, ...] = (
    "default",
    "shared_rope_adapter",
    "shared_rope_adapter_detach_fly",
)
VALID_TCR_PEP_SURFACE_MODES: tuple[str, ...] = (
    "default",
    "core_rel_surface",
    "core_rel_surface_physchem",
)


def _aggregate_allele_bag_logits(
    scores: torch.Tensor,
    seg_ids: torch.Tensor,
    n_segs: int,
    bag_cnt: torch.Tensor,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Aggregate per-allele presentation logits over each row's candidate MHC bag.

    Returns ``(bag_logit [n_segs], resp_weights [n_cands])``:
      - ``"logmeanexp"`` (legacy): ``logsumexp(s) - log(|A|)``, ``w = softmax(s)``.
      - ``"logsumexp"`` (physical additive surface copies ``N_tot = sum_a N_a``):
        ``logsumexp(s)``, ``w = softmax(s) = N_a / N_tot``. Monotone in ``|A|``,
        zero ``-log(|A|)`` bias between monoallelic and 6–10-allele bags, exact
        post-IP additive MS factorization.
      - ``"noisy_or"`` (probabilistic union ``1 - prod_a (1 - sigmoid(s_a))``):
        exact float32 ``logit(1 - exp(-sum_a softplus(s_a)))``, responsibility
        ``w_a = softplus(s_a) / sum_b softplus(s_b)``.
    """
    if mode in (
        "logsumexp",
        "locus_weighted_logsumexp",
        "bag_langmuir_logsumexp",
        "bag_locus_logsumexp",
    ):
        lse, w = _segment_logsumexp_and_softmax(scores, seg_ids, n_segs)
        return lse, w
    if mode == "noisy_or":
        sp = F.softplus(scores.float())
        lam = torch.zeros((n_segs,), device=scores.device, dtype=torch.float32).index_add_(
            0, seg_ids, sp
        )
        lam_safe = lam.clamp_min(1e-7)
        # Exact stable log(exp(lam) - 1) across all lam > 0:
        #   lam <= ln(2): log(expm1(lam))
        #   lam >  ln(2): lam + log1p(-exp(-lam))
        big = lam_safe > 0.6931471805599453
        logit_small = torch.log(torch.expm1(lam_safe.clamp_max(1.0)).clamp_min(1e-12))
        logit_big = lam_safe + torch.log1p(-torch.exp(-lam_safe).clamp_max(1.0 - 1e-7))
        bag_logit = torch.where(big, logit_big, logit_small)
        denom = lam.index_select(0, seg_ids).clamp_min(1e-12)
        w = sp / denom
        # Fall back to softmax responsibility when all alleles are deeply negative (sp -> 0)
        _, w_sm = _segment_logsumexp_and_softmax(scores, seg_ids, n_segs)
        w = torch.where(denom > 1e-6, w, w_sm)
        return bag_logit, w
    # Legacy default: "logmeanexp"
    lse, w = _segment_logsumexp_and_softmax(scores, seg_ids, n_segs)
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
# Distinct physical affinity & stability assay heads (V8.6):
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
class PrestoV8Config:
    """Zero-sidecar, sequence-grounded configuration for ``PrestoV8``."""

    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    d_ff: int = 1024
    dropout: float = 0.1
    max_length: int = 512
    interaction_mode: str = "add_proj"
    q0_arch: str = "sliding_softpocket_fixed"
    readout_mode: str = "split_linear"
    n_q0_layers: int = 2
    n_pockets: int = 32
    n_core_slots: int = 10
    n_core_candidates: int = 4
    n_tcr_slots: int = 16
    core_kernels: tuple[int, ...] = (3, 5, 7)
    n_pool_queries: int = 4
    flank_window: int = 12
    d_ctx: int = 128
    use_groove_cross_chain_sa: bool = True
    use_topology_embedding: bool = True
    enable_identity_heads: bool = True
    dedicated_ms_encoder: bool = False
    detach_q5_upstream: bool = False
    distinct_binding_assay_heads: bool = False
    use_core_groove_contact: bool = False
    use_dense_shift_scan: bool = False
    groove_conditioned_contact: bool = False
    max_scan_shifts: int = 24
    use_dual_processing: bool = False
    anchor_pinned_bulge: bool = False
    unified_register_priors: bool = False
    groove_grid_per_chain: int = 32
    groove_grid_mode: str = "resample"
    groove_grid_slots: tuple[tuple[str, str], ...] = ()
    q5_tcr_kir_rim: bool = False
    q5_rim_slots: tuple[tuple[str, str], ...] = ()
    direct_pocket_bilinear: bool = False
    physical_mz_im: bool = False
    groove_topology_dropout_p: float = 0.0
    charge_dropout_p: float = 0.25
    pres_wt_delta_bound: float = 0.0
    topology_split_presentation: bool = False
    pres_wt_delta_bound_open: float = 0.0
    topology_gated_aff_offset: bool = False
    aff_fluor_open_bound: float = 0.5
    register_free_energy_mode: str = ""
    coupled_boltzmann_kd: bool = False
    boltzmann_kd_residual_bound: float = 0.0
    boltzmann_em_energy: bool = False
    boltzmann_detached_geom: bool = False
    direct_bilinear_rank: int = 16
    openness_gated_direct_bilinear: bool = False
    topology_gated_stab_offset: bool = False
    use_lean_aligned_encoder: bool = False
    use_streamlined_groove_surface: bool = False
    thermodynamic_half_life_anchor: bool = False
    half_life_kinetic_residual_bound: float = 1.5
    thermodynamic_thermal_anchor: bool = False
    thermal_residual_bound: float = 15.0
    recog_supply_anchor: bool = False
    recog_peptide_tcr_surface: bool = False
    recog_pep_surface_bound: float = 0.0
    binding_mod_bound: float = 0.5
    pairformer_d_pair: int = 32
    pairformer_n_layers: int = 3
    bidirectional_rounds: int = 2
    sinkhorn_iters: int = 5
    openness_gated_pres_ctx: bool = False
    use_mechanistic_erap_module: bool = False
    erap_max_precursor_ext: int = 8
    wide_flank_conv: bool = False
    separate_lab_digestion: bool = False
    use_ms_biophys_protocol: bool = False
    bag_agg_mode: str = "logmeanexp"
    presentation_binding_model: str = "linear"
    loading_half_max_kd_nm_init: float = 500.0
    nonspecific_binding_kd_nm: float = 0.0
    pres_kd_nonbinder_cap: float = 0.0  # deprecated legacy log10 alias
    separate_nk_head: bool = False
    sequence_pos_encoding: str = "sinusoidal"
    discrete_terminus_mode: str = "none"
    ms_encoder_mode: str = "default"
    groove_3d_contact_bias: bool = False
    groove_cross_layers: int = 1
    use_qk_norm: bool = False
    use_rmsnorm: bool = False
    tcr_pep_surface_mode: str = "default"
    core_relative_pfr_pos: bool = False
    pfr_pos_mode: str = "default"
    register_preserving_presentation: bool = False
    core_relative_recognition: bool = False
    mixed_affinity_dispersion: bool = False
    conformer_kernel_size: int = 0
    enable_teacher_heads: bool = False
    teacher_names: tuple[str, ...] = (
        "netmhcpan_4_2",
        "netmhciipan_4_3",
        "mhcflurry_2",
        "pepsickle",
    )
    teacher_kd_offset_bound: float = 1.0
    species_vocab: tuple[str, ...] = (
        "Homo sapiens",
        "Mus musculus",
        "Macaca mulatta",
        "Bos taurus",
        "Sus scrofa",
        "Gallus gallus",
        "Canis lupus familiaris",
        "other",
    )

    def __post_init__(self) -> None:
        if self.interaction_mode not in VALID_INTERACTION_MODES:
            raise ValueError(
                f"Unknown interaction_mode={self.interaction_mode!r}; "
                f"expected one of {VALID_INTERACTION_MODES}"
            )
        if self.q0_arch not in VALID_Q0_ARCHS:
            raise ValueError(f"Unknown q0_arch={self.q0_arch!r}; expected one of {VALID_Q0_ARCHS}")
        if self.readout_mode not in VALID_READOUT_MODES:
            raise ValueError(
                f"Unknown readout_mode={self.readout_mode!r}; expected one of {VALID_READOUT_MODES}"
            )
        if self.bag_agg_mode not in VALID_BAG_AGG_MODES:
            raise ValueError(
                f"Unknown bag_agg_mode={self.bag_agg_mode!r}; expected one of {VALID_BAG_AGG_MODES}"
            )
        if self.presentation_binding_model not in VALID_PRESENTATION_BINDING_MODES:
            raise ValueError(
                f"Unknown presentation_binding_model={self.presentation_binding_model!r}; "
                f"expected one of {VALID_PRESENTATION_BINDING_MODES}"
            )
        if self.sequence_pos_encoding not in VALID_SEQUENCE_POS_ENCODINGS:
            raise ValueError(
                f"Unknown sequence_pos_encoding={self.sequence_pos_encoding!r}; "
                f"expected one of {VALID_SEQUENCE_POS_ENCODINGS}"
            )
        if self.discrete_terminus_mode not in VALID_DISCRETE_TERMINUS_MODES:
            raise ValueError(
                f"Unknown discrete_terminus_mode={self.discrete_terminus_mode!r}; "
                f"expected one of {VALID_DISCRETE_TERMINUS_MODES}"
            )
        if self.ms_encoder_mode not in VALID_MS_ENCODER_MODES:
            raise ValueError(
                f"Unknown ms_encoder_mode={self.ms_encoder_mode!r}; "
                f"expected one of {VALID_MS_ENCODER_MODES}"
            )
        if int(self.groove_cross_layers) < 1:
            raise ValueError(f"groove_cross_layers must be >= 1, got {self.groove_cross_layers}")
        if self.tcr_pep_surface_mode not in VALID_TCR_PEP_SURFACE_MODES:
            raise ValueError(
                f"Unknown tcr_pep_surface_mode={self.tcr_pep_surface_mode!r}; "
                f"expected one of {VALID_TCR_PEP_SURFACE_MODES}"
            )
        if self.pfr_pos_mode not in VALID_PFR_POS_MODES:
            raise ValueError(
                f"Unknown pfr_pos_mode={self.pfr_pos_mode!r}; expected one of {VALID_PFR_POS_MODES}"
            )
        if float(self.loading_half_max_kd_nm_init) <= 0.0:
            raise ValueError("loading_half_max_kd_nm_init must be > 0 nM")
        if float(self.nonspecific_binding_kd_nm) < 0.0:
            raise ValueError("nonspecific_binding_kd_nm must be >= 0 nM")
        if self.groove_grid_mode not in VALID_GROOVE_GRID_MODES:
            raise ValueError(
                f"Unknown groove_grid_mode={self.groove_grid_mode!r}; "
                f"expected one of {VALID_GROOVE_GRID_MODES}"
            )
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
        # Reconcile plain-English register_free_energy_mode with legacy boolean flags (#223)
        rfe_mode = str(self.register_free_energy_mode or "").strip()
        if rfe_mode:
            if rfe_mode not in VALID_REGISTER_FREE_ENERGY_MODES:
                raise ValueError(
                    f"Unknown register_free_energy_mode={rfe_mode!r}; "
                    f"expected one of {VALID_REGISTER_FREE_ENERGY_MODES}"
                )
            object.__setattr__(self, "register_free_energy_mode", rfe_mode)
            object.__setattr__(self, "coupled_boltzmann_kd", rfe_mode != "none")
            object.__setattr__(
                self, "boltzmann_em_energy", rfe_mode == "occupancy_weighted_pocket_energy"
            )
            object.__setattr__(
                self, "boltzmann_detached_geom", rfe_mode == "frozen_steric_free_energy"
            )
        else:
            if self.boltzmann_detached_geom:
                derived_rfe = "frozen_steric_free_energy"
            elif self.boltzmann_em_energy:
                derived_rfe = "occupancy_weighted_pocket_energy"
            elif self.coupled_boltzmann_kd:
                derived_rfe = "full_register_free_energy"
            else:
                derived_rfe = "none"
            object.__setattr__(self, "register_free_energy_mode", derived_rfe)
        if self.register_free_energy_mode == "frozen_steric_free_energy":
            warnings.warn(
                "register_free_energy_mode='frozen_steric_free_energy' "
                "(boltzmann_detached_geom=True) is retired due to steric-wall runaway (#223); "
                "use register_free_energy_mode='occupancy_weighted_pocket_energy' instead.",
                DeprecationWarning,
                stacklevel=2,
            )
        if self.use_lean_aligned_encoder:
            warnings.warn(
                "use_lean_aligned_encoder=True is retired per P4 forensics (#223) due to "
                "IC50 II, zero-shot avian, and Half-Life (I) regressions.",
                DeprecationWarning,
                stacklevel=2,
            )
        if self.use_streamlined_groove_surface and (
            self.q0_arch not in VALID_Q0_ARCHS
            or self.groove_grid_mode not in VALID_V8_IMGT_GRID_MODES
        ):
            raise ValueError(
                "use_streamlined_groove_surface=True requires a sliding softpocket q0_arch and "
                f"an IMGT groove_grid_mode in {VALID_V8_IMGT_GRID_MODES}; "
                f"got q0_arch={self.q0_arch!r}, groove_grid_mode={self.groove_grid_mode!r}"
            )
        if self.use_lean_aligned_encoder and (
            self.q0_arch != "sliding_softpocket"
            or self.groove_grid_mode not in VALID_V8_IMGT_GRID_MODES
        ):
            raise ValueError(
                "use_lean_aligned_encoder=True requires q0_arch='sliding_softpocket' and "
                f"an IMGT groove_grid_mode in {VALID_V8_IMGT_GRID_MODES}; "
                f"got q0_arch={self.q0_arch!r}, groove_grid_mode={self.groove_grid_mode!r}"
            )

    @property
    def binding_groove_tier(self) -> str:
        """Plain-English alias for ``groove_grid_mode``."""
        return self.groove_grid_mode

    @property
    def enable_tcr_kir_rim(self) -> bool:
        """Plain-English alias for ``q5_tcr_kir_rim``."""
        return self.q5_tcr_kir_rim

    @property
    def detach_recognition_upstream(self) -> bool:
        """Plain-English alias for ``detach_q5_upstream``."""
        return self.detach_q5_upstream

    @property
    def wildtype_loading_residual_bound(self) -> float:
        """Plain-English alias for ``pres_wt_delta_bound``."""
        return self.pres_wt_delta_bound

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PrestoV8Config:
        """Construct ``PrestoV8Config`` from a checkpoint dict, ignoring retired legacy keys."""
        valid_names = {f.name for f in fields(cls)}
        filtered: dict[str, Any] = {}
        for k, v in data.items():
            if k not in valid_names:
                continue
            if k in ("groove_grid_slots", "q5_rim_slots") and isinstance(v, (list, tuple)):
                filtered[k] = tuple((str(h), str(p)) for h, p in v)
            elif k in ("teacher_names", "species_vocab") and isinstance(v, list):
                filtered[k] = tuple(str(x) for x in v)
            elif k == "core_kernels" and isinstance(v, list):
                filtered[k] = tuple(int(x) for x in v)
            else:
                filtered[k] = v
        return cls(**filtered)

    @classmethod
    def from_plain_english(cls, **kwargs: Any) -> PrestoV8Config:
        """Construct ``PrestoV8Config`` accepting plain-English biological parameter aliases."""
        alias_map = {
            "binding_arch": "q0_arch",
            "binding_groove_tier": "groove_grid_mode",
            "enable_tcr_kir_rim": "q5_tcr_kir_rim",
            "tcr_kir_rim_slots": "q5_rim_slots",
            "detach_recognition_upstream": "detach_q5_upstream",
            "wildtype_loading_residual_bound": "pres_wt_delta_bound",
        }
        resolved: dict[str, Any] = {}
        for k, v in kwargs.items():
            target_k = alias_map.get(k, k)
            if target_k in resolved and resolved[target_k] != v:
                raise ValueError(
                    f"Conflicting plain-English alias {k!r}={v!r} and "
                    f"{target_k!r}={resolved[target_k]!r}"
                )
            resolved[target_k] = v
        return cls(**resolved)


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


VALID_TEACHER_NAMES: tuple[str, ...] = (
    "netmhcpan_4_2",
    "netmhciipan_4_3",
    "mhcflurry_2",
    "pepsickle",
)


def _hard_deadzone_open_gate(c_open: torch.Tensor) -> torch.Tensor:
    """Smooth ramp ``[0.15, 0.85] -> [0.0, 1.0]`` with exact 0/1 deadzones.

    Prevents scale-invariant Adam/AdamW from turning tiny ``~0.001`` softmax-tail
    gradients on closed Class I grooves into full ``±lr`` updates on open-groove Class II
    context, endosomal-processing, and stability modules (and vice versa), while remaining
    100% sequence-derived and smooth across the intermediate transition zone.
    """
    return torch.clamp((c_open - 0.15) * (1.0 / 0.70), 0.0, 1.0)
