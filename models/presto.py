"""The shared observation-based Presto model for all new training.

Register attention is statistical pooling, not physical occupancy. Component
scores in an MS mixture are not independently identified by mixture labels.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
import math
from typing import Any, Generic, Sequence, TypeVar, cast

import numpy as np
import torch
from torch import nn

from ..data.modular import (
    AA,
    CORECEPTORS,
    DELIVERY,
    EXPOSURE_STATES,
    ENDPOINTS,
    IDENTITY_TASKS,
    ROLES,
    STATES,
    Context,
    MHCInput,
    Observation,
    MachineryProfile,
    identity_vocabulary,
    has_identity_input,
    endpoint_spec,
    is_endpoint,
    mhc_grooves_on_same_chain,
)
from ..data.modular_quantitative import QuantitativeDomain, quantity_domain
from ..data.modular_ordinal import OrdinalScale
from ..data.modular_context import (
    resolve_cell_context,
    resolve_components,
    resolve_field,
    resolve_species,
)
from .apm_state_bottleneck import ApmStateBottleneck
from .apc_state import HarmonizedAPCState
from .junction_processing import JunctionProcessing
from .shared_processing import SharedProcessingModule
from .encoders import SequenceEncoder
from .flank_cleavage_cnn import (
    BoundaryDigestHead,
    ElutionMSAlkylationHead,
    JunctionCleavageCNN,
    encode_junction_windows,
)
from .groove_geometry import (
    GrooveGeometryModule,
    unified_candidates,
    unified_candidates_cached,
    unified_candidates_v2,
    unified_candidates_v2_cached,
)
from .mhc_trafficking import MHCTraffickingModule, TRAFFICKING_ROUTES
from .receptor_docking import ReceptorDockingModule
from ..data.ectodomain import STANDARD_RECEPTOR_BUNDLE, ReceptorInput, resolve_receptor
from .imgt_groove import (
    IMGT_VOCAB_SIZE,
    POCKET_SLOT_SCHEME_UNION46,
    VALID_POCKET_SLOT_SCHEMES,
    DirectPocketBilinearHead,
    IMGTPocketAlleleEncoder,
    IMGTPocketCrossInteraction,
    IMGTPocketScalarOffset,
    UnifiedPocketBilinearBasis,
    imgt_groove_slot_indices,
    imgt_pan_class_aa_ids,
    peptide_core_aa_ids,
)
from .kinetics_latent import KINETIC_ENDPOINTS, PMHCBiophysicsCore
from .thymic_tolerance import thymic_foreignness_vector
from .modular_support import feature_inputs, feature_layout
from .modular_dependencies import frozen_output, staged_elution_parameters
from ..data.assay_measurement import (
    AXES as ASSAY_AXES,
    AssayTrack,
    observation_track,
    observation_method,
)
from .assay_measurement import (
    AFFINITY_ENDPOINTS,
    ASSAY_HEAD_MODES,
    TRACKED_ENDPOINTS,
    AssayMeasurementLayer,
)
from .ms_assay import MSAssayLayer
from ..data.tcell_assay import TCellTrack
from .tcell_assay import (
    TCellAssayLayer,
    TCellStagedHead,
    tcr_bulge_physicochem,
    tcr_facing_indices,
)

MODEL_VERSION = "presto.shared.v7"
ELUTION_STAGINGS = ("legacy_joint", "affinity_downstream")

# 256-entry ASCII -> AA token ID lookup table for SIMD NumPy sequence tokenization
_AA_ASCII_LUT = np.zeros(256, dtype=np.int64)
for _aa_i, _aa_ch in enumerate(AA):
    _AA_ASCII_LUT[ord(_aa_ch)] = _aa_i + 1


class _FlatValueRef:
    """Zero-copy reference to element `idx` of a contiguous 1-D batch logit tensor."""

    __slots__ = ("tensor", "idx")

    def __init__(self, tensor: torch.Tensor, idx: int) -> None:
        self.tensor = tensor
        self.idx = idx


_K = TypeVar("_K")


def _zero_init_last_linear(seq: nn.Sequential) -> None:
    last = seq[-1]
    assert isinstance(last, nn.Linear)
    nn.init.zeros_(last.weight)
    if last.bias is not None:
        nn.init.zeros_(last.bias)


def _first_linear_in_features(seq: nn.Sequential) -> int:
    first = seq[0]
    assert isinstance(first, nn.Linear)
    return int(first.in_features)


class _LazyPooledMap(Generic[_K]):
    """Dict-compatible view over concatenated `(N, D)` pooled embeddings with zero eager unbind."""

    __slots__ = ("pooled_all", "name_to_idx", "_cache", "_zero_row")

    def __init__(self, pooled_all: torch.Tensor, name_to_idx: dict[_K, int]) -> None:
        self.pooled_all = pooled_all
        self.name_to_idx = name_to_idx
        self._cache: dict[_K, torch.Tensor] = {}
        self._zero_row: torch.Tensor | None = None

    def __len__(self) -> int:
        return len(self.name_to_idx)

    def __bool__(self) -> bool:
        return bool(self.name_to_idx)

    def __contains__(self, key: object) -> bool:
        return key in self.name_to_idx

    def __iter__(self):
        return iter(self.name_to_idx)

    def keys(self):
        return self.name_to_idx.keys()

    def __getitem__(self, key: _K) -> torch.Tensor:
        t = self._cache.get(key)
        if t is None:
            idx = self.name_to_idx[key]
            t = self.pooled_all[idx]
            self._cache[key] = t
        return t

    def get(self, key: _K | None, default: Any = None) -> Any:
        if key is None or key not in self.name_to_idx:
            return default
        return self[key]

    def values(self):
        for k in self.name_to_idx:
            yield self[k]

    def items(self):
        for k in self.name_to_idx:
            yield k, self[k]

    def gather(
        self,
        names: Sequence[_K | None],
        *,
        allow_none_zero: bool = False,
    ) -> torch.Tensor:
        """Gather embeddings for `names` in a single `index_select` GPU kernel."""
        dev = self.pooled_all.device
        if not allow_none_zero:
            idxs: list[int] = []
            for n in names:
                if n is None:
                    raise KeyError(None)
                idxs.append(self.name_to_idx[n])
            return self.pooled_all.index_select(0, torch.tensor(idxs, dtype=torch.long, device=dev))
        n_total = self.pooled_all.size(0)
        has_miss = False
        idxs_opt: list[int] = []
        for n in names:
            idx = self.name_to_idx.get(n) if n is not None else None
            if idx is None:
                idxs_opt.append(n_total)
                has_miss = True
            else:
                idxs_opt.append(idx)
        idx_t = torch.tensor(idxs_opt, dtype=torch.long, device=dev)
        if not has_miss:
            return self.pooled_all.index_select(0, idx_t)
        if self._zero_row is None:
            self._zero_row = torch.cat(
                [self.pooled_all, self.pooled_all.new_zeros((1, self.pooled_all.size(1)))],
                dim=0,
            )
        return self._zero_row.index_select(0, idx_t)


class _LazyStatesMap:
    """Dict-compatible view over per-bucket `(B_k, L_k, D)` residue states (no eager unbind)."""

    __slots__ = ("bucket_states", "name_to_loc", "_cache")

    def __init__(
        self,
        bucket_states: list[torch.Tensor],
        name_to_loc: dict[str, tuple[int, int, int]],
    ) -> None:
        self.bucket_states = bucket_states
        self.name_to_loc = name_to_loc
        self._cache: dict[str, torch.Tensor] = {}

    def __len__(self) -> int:
        return len(self.name_to_loc)

    def __bool__(self) -> bool:
        return bool(self.name_to_loc)

    def __contains__(self, key: object) -> bool:
        return key in self.name_to_loc

    def __iter__(self):
        return iter(self.name_to_loc)

    def keys(self):
        return self.name_to_loc.keys()

    def __getitem__(self, key: str) -> torch.Tensor:
        t = self._cache.get(key)
        if t is None:
            b_idx, r_idx, seq_len = self.name_to_loc[key]
            st = self.bucket_states[b_idx][r_idx]
            t = st if st.size(0) == seq_len else st[:seq_len]
            self._cache[key] = t
        return t

    def get(self, key: str | None, default: Any = None) -> Any:
        if key is None or key not in self.name_to_loc:
            return default
        return self[key]

    def values(self):
        for k in self.name_to_loc:
            yield self[k]

    def items(self):
        for k in self.name_to_loc:
            yield k, self[k]

    def gather_fixed_len(self, names: Sequence[str], length: int) -> torch.Tensor:
        """Gather `(N, length, D)` states for equal-length sequences in 1 `index_select`."""
        b0 = self.name_to_loc[names[0]][0]
        rows: list[int] = []
        same_b = True
        for n in names:
            bi, ri, _ = self.name_to_loc[n]
            if bi != b0:
                same_b = False
                break
            rows.append(ri)
        if same_b:
            bt = self.bucket_states[b0]
            dev = bt.device
            gathered = bt.index_select(0, torch.tensor(rows, dtype=torch.long, device=dev))
            return gathered if gathered.size(1) == length else gathered[:, :length, :]
        # Mixed buckets (rare): group by bucket and reorder
        by_b: dict[int, tuple[list[int], list[int]]] = {}
        for pos, n in enumerate(names):
            bi, ri, _ = self.name_to_loc[n]
            pair = by_b.get(bi)
            if pair is None:
                pair = ([], [])
                by_b[bi] = pair
            pair[0].append(ri)
            pair[1].append(pos)
        dev = self.bucket_states[0].device
        dt = self.bucket_states[0].dtype
        d_m = self.bucket_states[0].size(-1)
        out = torch.empty((len(names), length, d_m), device=dev, dtype=dt)
        for bi, (r_idxs, dst_idxs) in by_b.items():
            bt = self.bucket_states[bi]
            g = bt.index_select(0, torch.tensor(r_idxs, dtype=torch.long, device=dev))
            if g.size(1) != length:
                g = g[:, :length, :]
            out = out.index_copy(
                0, torch.tensor(dst_idxs, dtype=torch.long, device=dev), g.to(dtype=out.dtype)
            )
        return out


class _SpanTensorIndex:
    """Dict-compatible span index over flat bucket tensors (avoids `torch.split` + `torch.cat`)."""

    __slots__ = ("buckets", "key_to_span", "_flat", "_bucket_offsets", "_slice_cache")

    def __init__(self) -> None:
        self.buckets: list[torch.Tensor] = []
        self.key_to_span: dict[Any, tuple[int, int, int]] = {}
        self._flat: torch.Tensor | None = None
        self._bucket_offsets: list[int] | None = None
        self._slice_cache: dict[Any, torch.Tensor] = {}

    def add_bucket(self, tensor: torch.Tensor, spans: list[tuple[Any, int, int]]) -> None:
        b_idx = len(self.buckets)
        self.buckets.append(tensor)
        self._flat = None
        self._bucket_offsets = None
        for key, start, end in spans:
            self.key_to_span[key] = (b_idx, start, end)
            self._slice_cache.pop(key, None)

    def __bool__(self) -> bool:
        return bool(self.key_to_span)

    def __len__(self) -> int:
        return len(self.key_to_span)

    def __contains__(self, key: object) -> bool:
        return key in self.key_to_span

    def span_len(self, key: Any) -> int:
        _, s, e = self.key_to_span[key]
        return e - s

    def __getitem__(self, key: Any) -> torch.Tensor:
        t = self._slice_cache.get(key)
        if t is None:
            b_idx, s, e = self.key_to_span[key]
            t = self.buckets[b_idx][s:e]
            self._slice_cache[key] = t
        return t

    def get(self, key: Any, default: Any = None) -> Any:
        if key not in self.key_to_span:
            return default
        return self[key]

    def _ensure_flat(self) -> tuple[torch.Tensor, list[int]]:
        if self._flat is None or self._bucket_offsets is None:
            offsets: list[int] = []
            cur = 0
            for b in self.buckets:
                offsets.append(cur)
                cur += b.size(0)
            self._flat = (
                self.buckets[0] if len(self.buckets) == 1 else torch.cat(self.buckets, dim=0)
            )
            self._bucket_offsets = offsets
        return self._flat, self._bucket_offsets

    def gather_keys(self, keys: Sequence[Any]) -> torch.Tensor:
        """Concatenate slices for `keys` via ONE flat `index_select` (zero-copy if contiguous)."""
        flat, offsets = self._ensure_flat()
        idxs: list[int] = []
        contiguous = True
        expected = 0
        for k in keys:
            b_idx, s, e = self.key_to_span[k]
            gs = offsets[b_idx] + s
            ge = offsets[b_idx] + e
            if contiguous and gs != expected:
                contiguous = False
            expected = ge
            idxs.extend(range(gs, ge))
        if contiguous and expected == flat.size(0):
            return flat
        return flat.index_select(0, torch.tensor(idxs, dtype=torch.long, device=flat.device))


_EncodedMap = dict[str, torch.Tensor] | _LazyPooledMap[str]
_StatesMap = dict[str, torch.Tensor] | _LazyStatesMap


@dataclass(frozen=True)
class PrestoConfig:
    endpoints: tuple[str, ...] = ("ic50",)
    assay_tracks: tuple[AssayTrack, ...] = ()
    tcell_tracks: tuple[TCellTrack, ...] = ()
    tcell_ordinal_loss_weight: float = 1.0
    tcell_staged: bool = False
    assay_mode: str = "factorized"
    identity_tasks: tuple[str, ...] = ()
    mhc_classes: tuple[str, ...] = ("I", "II")
    register_pooling: bool = True
    species: tuple[str, ...] = ()
    source_categories: tuple[str, ...] = ()
    auxiliary_context: tuple[str, ...] = ()
    components: tuple[str, ...] = ()
    component_activity_units: dict[str, str] = field(default_factory=dict)
    machinery_profiles: dict[str, tuple[str, ...]] = field(default_factory=dict)
    machinery_references: tuple[MachineryProfile, ...] = ()
    cell_types: tuple[str, ...] = ()
    cytokines: tuple[str, ...] = ()
    cytokine_dose_units: dict[str, str] = field(default_factory=dict)
    cytokine_duration_features: tuple[str, ...] = ()
    processing_pathways: tuple[str, ...] = ()
    interventions: tuple[str, ...] = ()
    ordinal_scales: dict[str, OrdinalScale] = field(default_factory=dict)
    context_species: tuple[str, ...] = ()
    enzymes: tuple[str, ...] = ()
    acquisition_features: tuple[str, ...] = ()
    observation_features: tuple[str, ...] = ()
    acquisition_units: dict[str, str] = field(default_factory=dict)
    observation_units: dict[str, str] = field(default_factory=dict)
    preparation_features: tuple[str, ...] = ()
    preparation_units: dict[str, str] = field(default_factory=dict)
    quantity_domains: dict[str, QuantitativeDomain] = field(default_factory=dict)
    source_context: bool = False
    species_defaults: bool = True
    identity_threshold: float = 0.8
    dropout: float = 0.1
    max_length: int = 512
    d_model: int = 128
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int = 512
    peptide_context: str = "shared_core_context_v2"
    # "legacy_joint": elution reads the fused trunk through `cellular_score`.
    # "affinity_downstream": elution = a*(-pooled affinity score) [+ b*pooled
    # half-life score] + processing + ms_response + bias; see docs/modular_model.md.
    # The three staging fields are omitted from `to_dict()` while legacy so frozen
    # checkpoints and their contract digests are unchanged.
    elution_staging: str = "legacy_joint"
    elution_affinity_endpoint: str | None = None
    elution_detach_affinity: bool = False
    elution_pathway_conditioning: bool = False
    elution_junction_processing: bool = False
    elution_shared_processing: bool = False
    interaction_mode: str = "mean"
    groove_segment_embedding: bool = False
    groove_topology_embedding: bool = False
    imgt_groove_embedding: bool = False
    imgt_pocket_cross: bool = False
    imgt_pocket_slot_scheme: str = POCKET_SLOT_SCHEME_UNION46
    groove_cross_chain: bool = False
    query_anchor_embedding: bool = False
    groove_pocket_pool: bool = False
    interaction_cooperativity: bool = False
    pmhc_pfr_conditioning: bool = False
    pmhc_refine: bool = False
    register_pooling_mode: str = "normalized"
    class2_register_temp: float = 1.0
    unified_groove_geometry: bool = False
    groove_geometry_use_topology: bool = True
    groove_geometry_v2: bool = False
    receptor_docking: bool = False
    mhc_trafficking: bool = False
    allow_runtime_provenance_enrichment: bool = True
    elution_pmhc_residual: bool = False
    elution_mhc_abundance: bool = False
    class1_overhang_registers: bool = False
    tcell_class_specific_tcr: bool = False
    tcell_shared_tcr_trunk: bool = False
    tcell_register_aligned_supply: bool = False
    class_conditioned_assay_offset: bool = False
    direct_pocket_bilinear: bool = False
    direct_pocket_bilinear_shared: bool = False
    imgt_pocket_allele_encoder: bool = False
    ms_elution_alkylation_delta: bool = False
    bulk_digest_boundary_only: bool = False
    bulk_digest_missed_cleavage: bool = False
    elution_flank_cnn_w12: bool = False
    tcell_thymic_tolerance: bool = False
    tcell_class_bias: bool = False
    tcell_unknown_track_fallback: bool = False
    monotonic_tpm_gate: bool = False
    monotonic_discrete_apm_gate: bool = False
    imgt_allele_assay_offset: bool = False
    elution_pocket_bilinear: bool = False
    stability_pocket_bilinear: bool = False
    shared_processing_v2: bool = False
    candidate_junction_mode: str = "masked"
    candidate_junction_temp: float = 1.0
    elution_bag_pooling: str = "logmeanexp"
    elution_bag_norm_power: float = 1.0
    # Opt-in monotone scalar / calibrated affinity head ("nonlinear" = legacy default),
    # parameterized MS assay layer (#185), ceiling-0 biophysical transmission gating,
    # and left-tail asymmetric negative focal BCE for MS elution.
    assay_head_mode: str = "nonlinear"
    elution_affinity_grad_scale: float | None = None
    elution_stability_grad_scale: float | None = None
    elution_stability_positive: bool = False
    direct_dg_polarity_aligned: bool = False
    ms_assay_layer: bool = False
    elution_transmission_gating: bool = False
    elution_pmhc_residual_cap: float | None = None
    elution_proc_gate_max_scale: float | None = None
    elution_ms_gate_max_scale: float | None = None
    elution_neg_focal_gamma: float = 0.0
    # Presto v5.0 unified shared pocket basis & physics-coupled kinetic/thermodynamic core.
    unified_pocket_bilinear: bool = False
    unified_pocket_elution_grad_scale: float = 0.25
    unified_pocket_class_residual: bool = False
    pmhc_biophysics_core: bool = False
    pmhc_biophysics_soft_coop: bool = False
    pmhc_biophysics_mlp_koff: bool = False
    # Non-saturating asinh + widened sequence/length/allele APC/chaperone caps (v5.0 Phase 2b).
    apc_expressive_asinh: bool = False
    # DiT AdaLN-Zero + SwiGLU peptide-MHC x APC conditioning (Wave 3, zero-init at WT & step 0).
    apc_adaln_swiglu: bool = False
    # Unconstrained continuous Fourier/log-length residual encoders (Wave 4, zero-init at step 0;
    # replaces 14+mer pocket bucket cap & 21-mer RBF ceiling across 5..50+mer peptides).
    continuous_length_encoder: bool = False
    # Bypass intracellular proteasome/TAP/ERAP processing gate on exogenous/cell-free loading
    # (`delivery in ("peptide", "preformed_pmhc")`, e.g. Morozov TAPBPR loading & T2 pulsing)
    # while keeping intrinsic binding, stability, and chaperone editing active.
    exogenous_loading_bypass: bool = False
    # Composable processing_pathways gates (`cytosolic_proteasome`, `tap_transport`,
    # `erap_trimming`, `plc_tapasin`, `tapbpr`) for partial-machinery & Morozov TAPBPR loading.
    composable_processing_pathways: bool = False
    # Zero-init optional source_expression (TPM) & source_localization (ER/TEIPP/endosomal/...)
    # conditioning in SharedProcessingModule (exact 0.0 when absent).
    source_context_abundance: bool = False
    # Zero-init delivery-gated T-cell biological context (in_vivo_exposure, culture_protocol,
    # apc_context) + distinct tcell_multimer_binding vs tcell_functional_response outputs.
    tcell_bio_context: bool = False
    # Output-side APM state bottleneck (0 = off; omitted from to_dict, contracts unchanged).
    state_bottleneck: int = 0
    state_mode: str = "structured"
    tcell_class_coreceptor: bool = False

    def __post_init__(self):
        if self.interaction_mode not in ("mean", "anchor_v2", "anchor_v3"):
            raise ValueError("interaction_mode must be 'mean', 'anchor_v2', or 'anchor_v3'")
        if type(self.groove_segment_embedding) is not bool:
            raise ValueError("groove_segment_embedding must be boolean")
        if type(self.imgt_groove_embedding) is not bool:
            raise ValueError("imgt_groove_embedding must be boolean")
        if type(self.imgt_pocket_cross) is not bool:
            raise ValueError("imgt_pocket_cross must be boolean")
        if self.imgt_pocket_slot_scheme not in VALID_POCKET_SLOT_SCHEMES:
            raise ValueError(f"imgt_pocket_slot_scheme must be one of {VALID_POCKET_SLOT_SCHEMES}")
        if type(self.groove_cross_chain) is not bool:
            raise ValueError("groove_cross_chain must be boolean")
        if type(self.query_anchor_embedding) is not bool:
            raise ValueError("query_anchor_embedding must be boolean")
        if type(self.groove_pocket_pool) is not bool:
            raise ValueError("groove_pocket_pool must be boolean")
        if type(self.interaction_cooperativity) is not bool:
            raise ValueError("interaction_cooperativity must be boolean")
        if self.interaction_cooperativity and self.interaction_mode not in (
            "anchor_v2",
            "anchor_v3",
        ):
            raise ValueError("interaction_cooperativity requires anchor_v2 or anchor_v3")
        if type(self.pmhc_pfr_conditioning) is not bool:
            raise ValueError("pmhc_pfr_conditioning must be boolean")
        if type(self.pmhc_refine) is not bool:
            raise ValueError("pmhc_refine must be boolean")
        if self.register_pooling_mode not in ("normalized", "thermodynamic"):
            raise ValueError("register_pooling_mode must be 'normalized' or 'thermodynamic'")
        if (
            isinstance(self.class2_register_temp, bool)
            or not isinstance(self.class2_register_temp, (int, float))
            or not math.isfinite(float(self.class2_register_temp))
            or float(self.class2_register_temp) <= 0.0
        ):
            raise ValueError("class2_register_temp must be a positive finite float")
        if type(self.unified_groove_geometry) is not bool:
            raise ValueError("unified_groove_geometry must be boolean")
        if type(self.groove_geometry_use_topology) is not bool:
            raise ValueError("groove_geometry_use_topology must be boolean")
        if type(self.groove_geometry_v2) is not bool:
            raise ValueError("groove_geometry_v2 must be boolean")
        if self.groove_geometry_v2 and not self.unified_groove_geometry:
            raise ValueError("groove_geometry_v2 requires unified_groove_geometry=True")
        if type(self.receptor_docking) is not bool:
            raise ValueError("receptor_docking must be boolean")
        if type(self.mhc_trafficking) is not bool:
            raise ValueError("mhc_trafficking must be boolean")
        if type(self.allow_runtime_provenance_enrichment) is not bool:
            raise ValueError("allow_runtime_provenance_enrichment must be boolean")
        if type(self.elution_pmhc_residual) is not bool:
            raise ValueError("elution_pmhc_residual must be boolean")
        if self.elution_pmhc_residual and self.elution_staging != "affinity_downstream":
            raise ValueError("elution_pmhc_residual requires affinity_downstream staged elution")
        if type(self.elution_mhc_abundance) is not bool:
            raise ValueError("elution_mhc_abundance must be boolean")
        if self.elution_mhc_abundance and self.elution_staging != "affinity_downstream":
            raise ValueError("elution_mhc_abundance requires affinity_downstream staged elution")
        if type(self.class1_overhang_registers) is not bool:
            raise ValueError("class1_overhang_registers must be boolean")
        if type(self.tcell_class_specific_tcr) is not bool:
            raise ValueError("tcell_class_specific_tcr must be boolean")
        if self.tcell_class_specific_tcr and not self.tcell_staged:
            raise ValueError("tcell_class_specific_tcr requires tcell_staged=True")
        if type(self.tcell_register_aligned_supply) is not bool:
            raise ValueError("tcell_register_aligned_supply must be boolean")
        if self.tcell_register_aligned_supply and not self.tcell_staged:
            raise ValueError("tcell_register_aligned_supply requires tcell_staged=True")
        if type(self.class_conditioned_assay_offset) is not bool:
            raise ValueError("class_conditioned_assay_offset must be boolean")
        if type(self.direct_pocket_bilinear) is not bool:
            raise ValueError("direct_pocket_bilinear must be boolean")
        if type(self.direct_pocket_bilinear_shared) is not bool:
            raise ValueError("direct_pocket_bilinear_shared must be boolean")
        if self.direct_pocket_bilinear_shared and not self.direct_pocket_bilinear:
            raise ValueError("direct_pocket_bilinear_shared requires direct_pocket_bilinear=True")
        if type(self.imgt_pocket_allele_encoder) is not bool:
            raise ValueError("imgt_pocket_allele_encoder must be boolean")
        if type(self.ms_elution_alkylation_delta) is not bool:
            raise ValueError("ms_elution_alkylation_delta must be boolean")
        if type(self.bulk_digest_boundary_only) is not bool:
            raise ValueError("bulk_digest_boundary_only must be boolean")
        if type(self.bulk_digest_missed_cleavage) is not bool:
            raise ValueError("bulk_digest_missed_cleavage must be boolean")
        if self.bulk_digest_missed_cleavage and not self.bulk_digest_boundary_only:
            raise ValueError("bulk_digest_missed_cleavage requires bulk_digest_boundary_only")
        if type(self.elution_flank_cnn_w12) is not bool:
            raise ValueError("elution_flank_cnn_w12 must be boolean")
        if self.elution_flank_cnn_w12 and self.elution_staging != "affinity_downstream":
            raise ValueError("elution_flank_cnn_w12 requires affinity_downstream staged elution")
        if type(self.tcell_thymic_tolerance) is not bool:
            raise ValueError("tcell_thymic_tolerance must be boolean")
        if self.tcell_thymic_tolerance and not self.tcell_staged:
            raise ValueError("tcell_thymic_tolerance requires tcell_staged=True")
        if type(self.tcell_class_coreceptor) is not bool:
            raise ValueError("tcell_class_coreceptor must be boolean")
        if self.tcell_class_coreceptor and not self.tcell_staged:
            raise ValueError("tcell_class_coreceptor requires tcell_staged=True")
        if type(self.tcell_class_bias) is not bool:
            raise ValueError("tcell_class_bias must be boolean")
        if self.tcell_class_bias and not self.tcell_staged:
            raise ValueError("tcell_class_bias requires tcell_staged=True")
        if type(self.monotonic_tpm_gate) is not bool:
            raise ValueError("monotonic_tpm_gate must be boolean")
        if self.monotonic_tpm_gate and (
            not self.state_bottleneck or self.state_mode != "harmonized"
        ):
            raise ValueError("monotonic_tpm_gate requires harmonized APC state_bottleneck > 0")
        if type(self.imgt_allele_assay_offset) is not bool:
            raise ValueError("imgt_allele_assay_offset must be boolean")
        if type(self.elution_pocket_bilinear) is not bool:
            raise ValueError("elution_pocket_bilinear must be boolean")
        if self.elution_pocket_bilinear and not self.elution_pmhc_residual:
            raise ValueError("elution_pocket_bilinear requires elution_pmhc_residual=True")
        if type(self.stability_pocket_bilinear) is not bool:
            raise ValueError("stability_pocket_bilinear must be boolean")
        if self.stability_pocket_bilinear and "half_life" not in self.endpoints:
            raise ValueError("stability_pocket_bilinear requires 'half_life' endpoint")
        if type(self.shared_processing_v2) is not bool:
            raise ValueError("shared_processing_v2 must be boolean")
        if self.shared_processing_v2 and not self.elution_shared_processing:
            raise ValueError("shared_processing_v2 requires elution_shared_processing")
        if self.candidate_junction_mode not in ("masked", "sample", "mil"):
            raise ValueError("candidate_junction_mode must be 'masked', 'sample', or 'mil'")
        if (
            isinstance(self.candidate_junction_temp, bool)
            or not isinstance(self.candidate_junction_temp, (int, float))
            or not math.isfinite(self.candidate_junction_temp)
            or self.candidate_junction_temp <= 0.0
        ):
            raise ValueError("candidate_junction_temp must be positive finite")
        if self.elution_bag_pooling not in ("logmeanexp", "power_norm", "noisy_or"):
            raise ValueError(
                "elution_bag_pooling must be 'logmeanexp', 'power_norm', or 'noisy_or'"
            )
        if (
            isinstance(self.elution_bag_norm_power, bool)
            or not isinstance(self.elution_bag_norm_power, (int, float))
            or not math.isfinite(self.elution_bag_norm_power)
            or not (0.0 <= float(self.elution_bag_norm_power) <= 1.0)
        ):
            raise ValueError("elution_bag_norm_power must be finite in [0, 1]")
        if self.assay_head_mode not in ASSAY_HEAD_MODES:
            raise ValueError(f"assay_head_mode must be one of {ASSAY_HEAD_MODES}")
        if type(self.ms_assay_layer) is not bool:
            raise ValueError("ms_assay_layer must be boolean")
        if type(self.elution_transmission_gating) is not bool:
            raise ValueError("elution_transmission_gating must be boolean")
        if self.elution_transmission_gating and self.elution_staging != "affinity_downstream":
            raise ValueError(
                "elution_transmission_gating requires affinity_downstream staged elution"
            )
        for cap_name in (
            "elution_pmhc_residual_cap",
            "elution_proc_gate_max_scale",
            "elution_ms_gate_max_scale",
        ):
            cap_val = getattr(self, cap_name)
            if cap_val is not None:
                if (
                    isinstance(cap_val, bool)
                    or not isinstance(cap_val, (int, float))
                    or not math.isfinite(cap_val)
                    or float(cap_val) <= 0.0
                ):
                    raise ValueError(f"{cap_name} must be finite > 0.0")
        if (
            isinstance(self.elution_neg_focal_gamma, bool)
            or not isinstance(self.elution_neg_focal_gamma, (int, float))
            or not math.isfinite(self.elution_neg_focal_gamma)
            or float(self.elution_neg_focal_gamma) < 0.0
        ):
            raise ValueError("elution_neg_focal_gamma must be finite >= 0.0")
        for gs_name in ("elution_affinity_grad_scale", "elution_stability_grad_scale"):
            gs_val = getattr(self, gs_name)
            if gs_val is not None:
                if (
                    isinstance(gs_val, bool)
                    or not isinstance(gs_val, (int, float))
                    or not math.isfinite(gs_val)
                    or not (0.0 <= float(gs_val) <= 1.0)
                ):
                    raise ValueError(f"{gs_name} must be finite in [0, 1]")
        for bname in (
            "tcell_shared_tcr_trunk",
            "tcell_unknown_track_fallback",
            "groove_topology_embedding",
            "elution_stability_positive",
            "monotonic_discrete_apm_gate",
            "unified_pocket_bilinear",
            "unified_pocket_class_residual",
            "pmhc_biophysics_core",
            "pmhc_biophysics_soft_coop",
            "pmhc_biophysics_mlp_koff",
            "apc_expressive_asinh",
            "apc_adaln_swiglu",
        ):
            if type(getattr(self, bname)) is not bool:
                raise ValueError(f"{bname} must be boolean")
        if (
            isinstance(self.unified_pocket_elution_grad_scale, bool)
            or not isinstance(self.unified_pocket_elution_grad_scale, (int, float))
            or not math.isfinite(self.unified_pocket_elution_grad_scale)
            or not (0.0 <= float(self.unified_pocket_elution_grad_scale) <= 1.0)
        ):
            raise ValueError("unified_pocket_elution_grad_scale must be finite in [0, 1]")
        if self.pmhc_biophysics_core and self.assay_head_mode not in (
            "monotone_scalar",
            "monotone_calibrated",
        ):
            raise ValueError(
                "pmhc_biophysics_core requires assay_head_mode in "
                "('monotone_scalar', 'monotone_calibrated')"
            )
        if self.pmhc_biophysics_soft_coop and not self.pmhc_biophysics_core:
            raise ValueError("pmhc_biophysics_soft_coop requires pmhc_biophysics_core=True")
        if self.pmhc_biophysics_mlp_koff and not self.pmhc_biophysics_core:
            raise ValueError("pmhc_biophysics_mlp_koff requires pmhc_biophysics_core=True")
        if type(self.elution_shared_processing) is not bool:
            raise ValueError("elution_shared_processing must be boolean")
        if self.elution_shared_processing and (
            self.elution_staging != "affinity_downstream"
            or not self.source_context
            or (self.state_bottleneck and self.state_mode != "harmonized")
        ):
            raise ValueError(
                "shared processing requires source-aware staged elution and harmonized APC state"
            )
        if type(self.elution_junction_processing) is not bool:
            raise ValueError("elution_junction_processing must be boolean")
        if self.elution_junction_processing and (
            self.elution_staging != "affinity_downstream"
            or not self.source_context
            or (self.state_bottleneck and self.state_mode != "harmonized")
        ):
            raise ValueError(
                "junction processing requires source-aware staged elution and shared APC state"
            )
        if type(self.elution_pathway_conditioning) is not bool:
            raise ValueError("elution_pathway_conditioning must be boolean")
        if self.elution_pathway_conditioning and self.elution_staging != "affinity_downstream":
            raise ValueError("pathway-conditioned processing requires staged elution")
        if type(self.state_bottleneck) is not int or self.state_bottleneck < 0:
            raise ValueError("state_bottleneck must be a nonnegative integer")
        if self.state_mode not in ("structured", "free", "harmonized"):
            raise ValueError("state_mode must be one of structured, free, harmonized")
        if self.state_bottleneck and self.elution_staging != "affinity_downstream":
            raise ValueError("APC state requires staged elution")
        if self.assay_mode != "factorized":
            raise ValueError(
                "new training requires factorized assay_mode; v6 controls are historical"
            )
        if any(not isinstance(track, AssayTrack) for track in self.assay_tracks):
            raise ValueError("normalized assay tracks required")
        if len({track.key for track in self.assay_tracks}) != len(self.assay_tracks):
            raise ValueError("duplicate assay tracks")
        for track in self.assay_tracks:
            if track.endpoint not in TRACKED_ENDPOINTS:
                raise ValueError("unsupported factorized assay-track endpoint")
            spec = endpoint_spec(track.endpoint)
            if (
                track.endpoint not in self.endpoints
                or spec.parts
                or spec.route not in ("pmhc", "cellular", "tcr", "tcr_cellular")
            ):
                raise ValueError("assay track needs an allocated direct measurement output")
            allowed_preps = (
                ("purified", "cellular")
                if spec.route == "pmhc"
                else (("purified",) if spec.route == "tcr" else ("cellular",))
            )
            if track.preparation not in allowed_preps:
                raise ValueError("assay preparation conflicts with the biological endpoint route")
        if any(not isinstance(track, TCellTrack) for track in self.tcell_tracks):
            raise ValueError("normalized T-cell tracks required")
        if len({track.key for track in self.tcell_tracks}) != len(self.tcell_tracks):
            raise ValueError("duplicate T-cell tracks")
        if self.tcell_tracks and "tcell_response" not in self.endpoints:
            raise ValueError("T-cell tracks require the T-cell response endpoint")
        if type(self.tcell_staged) is not bool:
            raise ValueError("tcell_staged must be boolean")
        if self.tcell_staged and not self.tcell_tracks:
            raise ValueError("tcell_staged requires declared tcell_tracks")
        if (
            type(self.tcell_ordinal_loss_weight) not in (int, float)
            or not math.isfinite(self.tcell_ordinal_loss_weight)
            or self.tcell_ordinal_loss_weight < 0
        ):
            raise ValueError("T-cell ordinal loss weight must be finite and nonnegative")
        for name in ("d_model", "n_layers", "n_heads", "d_ff"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.d_model % 2 or self.d_model % self.n_heads:
            raise ValueError("model width must be even and divisible by attention heads")
        if self.elution_staging not in ELUTION_STAGINGS:
            raise ValueError(f"elution_staging must be one of {ELUTION_STAGINGS}")
        if self.elution_staging == "legacy_joint":
            if self.elution_affinity_endpoint is not None or self.elution_detach_affinity:
                raise ValueError("elution affinity options require elution_staging")
        else:
            if "elution_observation" not in self.endpoints:
                raise ValueError("staged elution needs the elution_observation endpoint")
            if (
                self.elution_affinity_endpoint not in AFFINITY_ENDPOINTS
                or self.elution_affinity_endpoint not in self.endpoints
            ):
                raise ValueError(
                    "staged elution needs an allocated concentration affinity endpoint"
                )
            if type(self.elution_detach_affinity) is not bool:
                raise ValueError("elution_detach_affinity must be boolean")
        if self.peptide_context != "shared_core_context_v2":
            raise ValueError("new training requires the shared core/full ordered context contract")
        if not self.register_pooling:
            raise ValueError("new training requires shared candidate register pooling")
        for name in (
            "endpoints",
            "identity_tasks",
            "mhc_classes",
            "species",
            "source_categories",
            "auxiliary_context",
            "components",
            "cell_types",
            "cytokines",
            "cytokine_duration_features",
            "processing_pathways",
            "interventions",
            "context_species",
            "enzymes",
            "acquisition_features",
            "observation_features",
            "preparation_features",
        ):
            values = getattr(self, name)
            if len(values) != len(set(values)):
                raise ValueError(f"duplicate {name}")
        if any(not is_endpoint(name) for name in self.endpoints) or set(self.identity_tasks) - set(
            IDENTITY_TASKS
        ):
            raise ValueError("unsupported endpoint or identity task")
        domains = {quantity_domain(name) for name in self.endpoints} - {None}
        if domains != set(self.quantity_domains) or any(
            not isinstance(value, QuantitativeDomain) for value in self.quantity_domains.values()
        ):
            raise ValueError(
                "quantity endpoints require exactly their declared measurement domains"
            )
        if "peptide_source" in self.identity_tasks and not self.source_categories:
            raise ValueError("peptide source prediction requires declared category labels")
        for name in self.auxiliary_context:
            if name not in ("mhc_pairing", "tcr_pairing", "tcr_lineage") and not name.startswith(
                "peptide_source:"
            ):
                raise ValueError(f"unsupported auxiliary context slot: {name}")
            identity_vocabulary(name, self.species, self.source_categories)
        if not self.endpoints and not self.identity_tasks:
            raise ValueError("no active supervision")
        if set(self.mhc_classes) - {"I", "II"} or not self.mhc_classes:
            raise ValueError("unsupported class vocabulary")
        if set(self.context_species) - (set(ROLES) - {"mhc1", "mhc2", "antigen"}):
            raise ValueError("unsupported context species slot")
        if any(task.endswith("species") for task in self.identity_tasks) and len(self.species) < 2:
            raise ValueError("species prediction requires a varied, declared vocabulary")
        if self.context_species and not self.species:
            raise ValueError("context species needs a vocabulary")
        for names, units in (
            (self.acquisition_features, self.acquisition_units),
            (self.observation_features, self.observation_units),
            (self.preparation_features, self.preparation_units),
        ):
            if set(names) != set(units) or any(not value for value in units.values()):
                raise ValueError("each numeric feature requires a declared unit/scale")
        if set(self.component_activity_units) - set(self.components):
            raise ValueError("activity units refer to inactive components")
        for species, names in self.machinery_profiles.items():
            if species not in self.species or set(names) - set(self.components):
                raise ValueError("reference profile outside declared vocabulary")
        if any(not name or name == "unknown" for name in (*self.cell_types, *self.cytokines)):
            raise ValueError("cell/cytokine vocabulary requires nonempty, nonreserved labels")
        if any(
            not isinstance(name, str) or not name.strip() or name == "unknown"
            for name in (*self.processing_pathways, *self.interventions)
        ):
            raise ValueError("pathway/intervention vocabulary requires nonempty named claims")
        if (set(self.cytokine_dose_units) | set(self.cytokine_duration_features)) - set(
            self.cytokines
        ):
            raise ValueError("cytokine numeric features require an allocated exposure")
        if any(not unit for unit in self.cytokine_dose_units.values()):
            raise ValueError("cytokine dose features require declared units")
        profile_ids, profile_scopes = set(), set()
        for profile in self.machinery_references:
            if not isinstance(profile, MachineryProfile):
                raise ValueError("machinery references require typed profiles")
            scope = (profile.species, profile.cell_type)
            if profile.profile_id in profile_ids or scope in profile_scopes:
                raise ValueError("duplicate or ambiguous machinery reference profile")
            profile_ids.add(profile.profile_id)
            profile_scopes.add(scope)
            if (
                profile.species not in self.species
                or (profile.cell_type is not None and profile.cell_type not in self.cell_types)
                or set(profile.components) - set(self.components)
            ):
                raise ValueError("machinery reference outside declared vocabulary")
        if not 0 <= self.dropout < 1 or not 0 < self.identity_threshold <= 1:
            raise ValueError("invalid dropout or identity threshold")
        if self.max_length < 9:
            raise ValueError("max_length must support canonical cores")
        routes = {endpoint_spec(name).route for name in self.endpoints}
        cellular = bool(routes & {"cellular", "tcr_cellular"})
        contextual = bool(routes & {"cellular", "tcr", "tcr_cellular"})
        if self.components and not cellular:
            raise ValueError("machinery slots need a cellular outcome")
        if (self.cell_types or self.cytokines or self.machinery_references) and not cellular:
            raise ValueError("APC cell/cytokine context requires a cellular outcome")
        if (self.processing_pathways or self.interventions) and not cellular:
            raise ValueError("pathway/intervention context requires a cellular outcome")
        if self.ordinal_scales and not cellular:
            raise ValueError("ordinal context requires a cellular outcome")
        if any(
            not isinstance(name, str)
            or not name.strip()
            or name == "unknown"
            or not isinstance(scale, OrdinalScale)
            for name, scale in self.ordinal_scales.items()
        ):
            raise ValueError("ordinal context requires named typed scales")
        if self.context_species and not contextual:
            raise ValueError("context species slots need a contextual outcome")
        receptor = bool(routes & {"tcr", "tcr_cellular"})
        for name in self.auxiliary_context:
            if name == "mhc_pairing" and not routes & {"pmhc", "cellular", "tcr", "tcr_cellular"}:
                raise ValueError("MHC pairing context requires a pMHC outcome")
            if name == "tcr_pairing" and not receptor:
                raise ValueError("TCR pairing context requires a receptor outcome")
            if (name == "tcr_lineage" or name.startswith("peptide_source:")) and not cellular:
                raise ValueError("source/lineage priors require a cellular outcome")
            if name == "tcr_lineage" and "tcr_cellular" not in routes:
                raise ValueError("TCR lineage context requires a paired cellular outcome")
        for role in self.context_species:
            if role in ("apc", "immune") and not cellular:
                raise ValueError("APC/immune species slots require cellular outcomes")
            if role in ("tcr_a", "tcr_b", "repertoire") and not receptor:
                raise ValueError("receptor species slots require receptor outcomes")
        if self.source_context and not (
            routes
            & {
                "cellular",
                "tcr_cellular",
                "digest",
                "bulk",
                "proteasome",
                "elution_processing",
            }
        ):
            raise ValueError("source context has no active loss path")
        if self.enzymes and not (routes & {"digest", "bulk"}):
            raise ValueError("enzyme features have no digest loss path")
        if self.preparation_features and not routes & {"digest", "bulk"}:
            raise ValueError("preparation features have no digest loss path")
        if self.acquisition_features and not any(
            "ms_response" in endpoint_spec(name).parts for name in self.endpoints
        ):
            raise ValueError("acquisition features have no MS loss path")
        if self.observation_features and not any(
            endpoint_spec(name).observation_covariates for name in self.endpoints
        ):
            raise ValueError("observation covariates have no observation loss path")

    def to_dict(self) -> dict[str, Any]:
        """Serializable contract; legacy elution staging adds no keys."""
        data = asdict(self)
        if not self.elution_shared_processing:
            del data["elution_shared_processing"]
        if self.interaction_mode == "mean":
            del data["interaction_mode"]
        if not self.groove_segment_embedding:
            del data["groove_segment_embedding"]
        if not self.groove_topology_embedding:
            del data["groove_topology_embedding"]
        if not self.imgt_groove_embedding:
            del data["imgt_groove_embedding"]
        if not self.imgt_pocket_cross:
            del data["imgt_pocket_cross"]
        if not self.groove_cross_chain:
            del data["groove_cross_chain"]
        if not self.query_anchor_embedding:
            del data["query_anchor_embedding"]
        if not self.groove_pocket_pool:
            del data["groove_pocket_pool"]
        if not self.interaction_cooperativity:
            del data["interaction_cooperativity"]
        if not self.pmhc_pfr_conditioning:
            del data["pmhc_pfr_conditioning"]
        if not self.pmhc_refine:
            del data["pmhc_refine"]
        if self.register_pooling_mode == "normalized":
            del data["register_pooling_mode"]
        if float(self.class2_register_temp) == 1.0:
            del data["class2_register_temp"]
        if not self.unified_groove_geometry:
            del data["unified_groove_geometry"]
        if self.groove_geometry_use_topology:
            del data["groove_geometry_use_topology"]
        if not self.groove_geometry_v2:
            del data["groove_geometry_v2"]
        if not self.receptor_docking:
            del data["receptor_docking"]
        if not self.mhc_trafficking:
            del data["mhc_trafficking"]
        if self.allow_runtime_provenance_enrichment:
            del data["allow_runtime_provenance_enrichment"]
        if not self.elution_pmhc_residual:
            del data["elution_pmhc_residual"]
        if not self.elution_mhc_abundance:
            del data["elution_mhc_abundance"]
        if not self.class1_overhang_registers:
            del data["class1_overhang_registers"]
        if not self.tcell_class_specific_tcr:
            del data["tcell_class_specific_tcr"]
        if not self.tcell_register_aligned_supply:
            del data["tcell_register_aligned_supply"]
        if not self.class_conditioned_assay_offset:
            del data["class_conditioned_assay_offset"]
        if not self.direct_pocket_bilinear:
            del data["direct_pocket_bilinear"]
        if not self.direct_pocket_bilinear_shared:
            del data["direct_pocket_bilinear_shared"]
        if not self.imgt_pocket_allele_encoder:
            del data["imgt_pocket_allele_encoder"]
        if not self.ms_elution_alkylation_delta:
            del data["ms_elution_alkylation_delta"]
        if not self.bulk_digest_boundary_only:
            del data["bulk_digest_boundary_only"]
        if not self.bulk_digest_missed_cleavage:
            del data["bulk_digest_missed_cleavage"]
        if not self.elution_flank_cnn_w12:
            del data["elution_flank_cnn_w12"]
        if not self.tcell_thymic_tolerance:
            del data["tcell_thymic_tolerance"]
        if not self.tcell_class_coreceptor:
            del data["tcell_class_coreceptor"]
        if not self.tcell_class_bias:
            del data["tcell_class_bias"]
        if not self.tcell_unknown_track_fallback:
            del data["tcell_unknown_track_fallback"]
        if not self.monotonic_tpm_gate:
            del data["monotonic_tpm_gate"]
        if not self.imgt_allele_assay_offset:
            del data["imgt_allele_assay_offset"]
        if not self.elution_pocket_bilinear:
            del data["elution_pocket_bilinear"]
        if not self.stability_pocket_bilinear:
            del data["stability_pocket_bilinear"]
        if (
            not self.imgt_pocket_cross
            and not self.direct_pocket_bilinear
            and not self.imgt_pocket_allele_encoder
            and not self.imgt_allele_assay_offset
            and not self.elution_pocket_bilinear
            and not self.stability_pocket_bilinear
            and not self.unified_pocket_bilinear
            and not self.pmhc_biophysics_core
        ):
            del data["imgt_pocket_slot_scheme"]
        if not self.unified_pocket_bilinear:
            del data["unified_pocket_bilinear"]
            del data["unified_pocket_elution_grad_scale"]
            del data["unified_pocket_class_residual"]
        elif not self.unified_pocket_class_residual:
            del data["unified_pocket_class_residual"]
        if not self.pmhc_biophysics_core:
            del data["pmhc_biophysics_core"]
            del data["pmhc_biophysics_soft_coop"]
            del data["pmhc_biophysics_mlp_koff"]
        elif not self.pmhc_biophysics_mlp_koff:
            del data["pmhc_biophysics_mlp_koff"]
        if not self.shared_processing_v2:
            del data["shared_processing_v2"]
        if not self.apc_expressive_asinh:
            del data["apc_expressive_asinh"]
        if not self.apc_adaln_swiglu:
            del data["apc_adaln_swiglu"]
        if not self.continuous_length_encoder:
            del data["continuous_length_encoder"]
        if not self.exogenous_loading_bypass:
            del data["exogenous_loading_bypass"]
        if not self.composable_processing_pathways:
            del data["composable_processing_pathways"]
        if not self.source_context_abundance:
            del data["source_context_abundance"]
        if not self.tcell_bio_context:
            del data["tcell_bio_context"]
        if self.candidate_junction_mode == "masked":
            del data["candidate_junction_mode"]
            del data["candidate_junction_temp"]
        if self.elution_bag_pooling == "logmeanexp" and self.elution_bag_norm_power == 1.0:
            del data["elution_bag_pooling"]
            del data["elution_bag_norm_power"]
        if self.assay_head_mode == "nonlinear":
            del data["assay_head_mode"]
        if self.elution_affinity_grad_scale is None:
            del data["elution_affinity_grad_scale"]
        if self.elution_stability_grad_scale is None:
            del data["elution_stability_grad_scale"]
        if not self.elution_stability_positive:
            del data["elution_stability_positive"]
        if not self.tcell_shared_tcr_trunk:
            del data["tcell_shared_tcr_trunk"]
        if not self.monotonic_discrete_apm_gate:
            del data["monotonic_discrete_apm_gate"]
        if not self.direct_dg_polarity_aligned:
            del data["direct_dg_polarity_aligned"]
        if not self.ms_assay_layer:
            del data["ms_assay_layer"]
        if not self.elution_transmission_gating:
            del data["elution_transmission_gating"]
        if self.elution_pmhc_residual_cap is None:
            del data["elution_pmhc_residual_cap"]
        if self.elution_proc_gate_max_scale is None:
            del data["elution_proc_gate_max_scale"]
        if self.elution_ms_gate_max_scale is None:
            del data["elution_ms_gate_max_scale"]
        if self.elution_neg_focal_gamma == 0.0:
            del data["elution_neg_focal_gamma"]
        if not self.elution_junction_processing:
            del data["elution_junction_processing"]
        if not self.elution_pathway_conditioning:
            del data["elution_pathway_conditioning"]
        if not self.tcell_tracks:
            del data["tcell_tracks"]
            del data["tcell_ordinal_loss_weight"]
        if not self.tcell_staged:
            del data["tcell_staged"]
        if self.elution_staging == "legacy_joint":
            for name in ("elution_staging", "elution_affinity_endpoint", "elution_detach_affinity"):
                del data[name]
        if not self.state_bottleneck:
            del data["state_bottleneck"]
            del data["state_mode"]
        return data

    @classmethod
    def modern(cls, **overrides: Any) -> PrestoConfig:
        """Build the canonical modern Presto configuration with optional overrides."""
        from .defaults import default_model_config

        return cls.from_dict(default_model_config(**overrides))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PrestoConfig:
        data = dict(data)
        if "assay_tracks" in data:
            data["assay_tracks"] = tuple(AssayTrack(**track) for track in data["assay_tracks"])
        if "tcell_tracks" in data:
            data["tcell_tracks"] = tuple(TCellTrack(**track) for track in data["tcell_tracks"])
        for name in (
            "endpoints",
            "identity_tasks",
            "mhc_classes",
            "species",
            "source_categories",
            "auxiliary_context",
            "components",
            "cell_types",
            "cytokines",
            "cytokine_duration_features",
            "processing_pathways",
            "interventions",
            "context_species",
            "enzymes",
            "acquisition_features",
            "observation_features",
            "preparation_features",
        ):
            if name in data:
                data[name] = tuple(data[name])
        if "machinery_profiles" in data:
            data["machinery_profiles"] = {
                key: tuple(value) for key, value in data["machinery_profiles"].items()
            }
        if "machinery_references" in data:
            data["machinery_references"] = tuple(
                MachineryProfile.from_dict(value) for value in data["machinery_references"]
            )
        if "quantity_domains" in data:
            data["quantity_domains"] = {
                name: QuantitativeDomain(**value)
                for name, value in data["quantity_domains"].items()
            }
        if "ordinal_scales" in data:
            data["ordinal_scales"] = {
                name: OrdinalScale.from_dict(value)
                for name, value in data["ordinal_scales"].items()
            }
        return cls(**data)


@dataclass
class Prediction:
    observation_id: str
    endpoint: str
    _value: torch.Tensor | None = field(default=None, repr=False)
    identity: dict[str, torch.Tensor] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    components: dict[str, torch.Tensor] = field(default_factory=dict)
    assay_values: dict[str, torch.Tensor] = field(default_factory=dict)
    tcell_values: dict[str, torch.Tensor] = field(default_factory=dict)
    tcell_intensity_values: dict[str, torch.Tensor] = field(default_factory=dict)
    tcell_intensity_value: torch.Tensor | None = None
    reference_value: torch.Tensor | None = None
    _flat_value_ref: _FlatValueRef | None = field(default=None, repr=False)

    @property
    def value(self) -> torch.Tensor | None:
        if self._value is None and self._flat_value_ref is not None:
            self._value = self._flat_value_ref.tensor[self._flat_value_ref.idx]
        return self._value

    @value.setter
    def value(self, val: torch.Tensor | None) -> None:
        self._value = val
        self._flat_value_ref = None


@lru_cache(maxsize=65536)
def _candidates_cached(
    peptide: str, mhc_class: str, class1_overhang: bool
) -> tuple[tuple[int, str, tuple[float, float, float]], ...]:
    if mhc_class == "I":
        if class1_overhang and len(peptide) >= 15:
            lp = math.log1p(len(peptide))
            return tuple(
                (
                    start,
                    peptide[start : start + 9],
                    (math.log1p(start), math.log1p(len(peptide) - start - 9), lp),
                )
                for start in range(len(peptide) - 8)
            )
        return ((0, peptide, (0.0, 0.0, math.log1p(len(peptide)))),)
    if mhc_class != "II" or len(peptide) < 9:
        raise ValueError("canonical class-II prediction requires a peptide of at least 9 residues")
    lp = math.log1p(len(peptide))
    return tuple(
        (
            start,
            peptide[start : start + 9],
            (math.log1p(start), math.log1p(len(peptide) - start - 9), lp),
        )
        for start in range(len(peptide) - 8)
    )


def candidates(
    peptide: str, mhc_class: str, *, class1_overhang: bool = False
) -> list[tuple[int, str, list[float]]]:
    """Return (start, sequence, flank/peptide lengths); no flank sequence cutoff.

    For Class I peptides of length <= 14, returns the canonical single bulging span
    `(0, peptide)`. When `class1_overhang=True` and `len(peptide) >= 15`, scans
    sliding 9-mer sub-registers `(s, peptide[s:s+9], [log1p(left), log1p(right), log1p(L)])`
    to capture nested Class I epitopes and long N/C-terminal overhangs cleanly.
    """
    return [
        (s, c, list(pfr)) for s, c, pfr in _candidates_cached(peptide, mhc_class, class1_overhang)
    ]


class ObservationOffset(nn.Module):
    """One intercept, with optional measured observation covariates."""

    def __init__(self, width: int):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1))
        self.covariates = nn.Linear(width, 1, bias=False) if width else None

    def forward(self, values):
        return self.bias if self.covariates is None else self.bias + self.covariates(values)


class Presto(nn.Module):
    """One encoder; construct only modules reachable from the declared tasks."""

    def __init__(self, config: PrestoConfig):
        super().__init__()
        self.config = config
        self.encoder = SequenceEncoder(
            d_model=config.d_model,
            n_layers=config.n_layers,
            n_heads=config.n_heads,
            d_ff=config.d_ff,
            vocab_size=21,
            max_len=config.max_length,
            dropout=config.dropout,
        )
        self._gradient_checkpointing: bool = False
        self._compiled_submodules: list[str] = []
        routes = {endpoint_spec(name).route for name in config.endpoints}
        self.has_pmhc = bool(routes & {"pmhc", "cellular", "tcr", "tcr_cellular"})
        self.has_cellular = bool(routes & {"cellular", "tcr_cellular"})
        self.has_tcr = bool(routes & {"tcr", "tcr_cellular"})
        self.staged_elution = config.elution_staging == "affinity_downstream"
        self.fixed_tcell = bool(config.tcell_tracks)
        # Staged elution bypasses context_fusion; other contextual routes still use it.
        self.has_context = bool(
            {
                endpoint_spec(name).route
                for name in config.endpoints
                if not (self.staged_elution and name == "elution_observation")
                and not (self.fixed_tcell and name == "tcell_response")
            }
            & {"cellular", "tcr", "tcr_cellular"}
        )
        self.elution_stability = self.staged_elution and "half_life" in config.endpoints
        self.has_digest = bool(routes & {"bulk", "digest"})
        self.has_ms = any("ms_response" in endpoint_spec(name).parts for name in config.endpoints)
        self.has_coreceptor = bool(set(config.endpoints) & {"tcell_response", "tcr_response"})
        self.shared_has_coreceptor = self.has_coreceptor and (
            not self.fixed_tcell or "tcr_response" in config.endpoints
        )
        self.identity_heads = nn.ModuleDict()
        for name in config.identity_tasks:
            width, classes = {
                "mhc_class": (2 * config.d_model, 2),
                "mhc_species": (config.d_model, len(config.species)),
                "tcr_species": (config.d_model, len(config.species)),
                "tcr_lineage": (2 * config.d_model, 2),
                "mhc_pairing": (2 * config.d_model, 2),
                "tcr_pairing": (2 * config.d_model, 2),
                "peptide_source": (config.d_model, len(config.source_categories)),
            }[name]
            self.identity_heads[name] = nn.Linear(width, classes)
        if config.imgt_allele_assay_offset and self.has_pmhc:
            with torch.random.fork_rng(devices=[]):
                self.qual_binding_allele_offset = IMGTPocketScalarOffset(
                    dropout=config.dropout,
                    pocket_slot_scheme=config.imgt_pocket_slot_scheme,
                )
        self._class_one_hot: torch.Tensor
        self.register_buffer("_class_one_hot", torch.eye(2), persistent=False)
        if self.has_pmhc:
            if config.groove_segment_embedding:
                self.groove_segment = nn.Embedding(2, config.d_model)
                nn.init.zeros_(self.groove_segment.weight)
            if config.groove_topology_embedding:
                # Explicit boolean MHC groove topology: 0 = two-chain heterodimer (alpha1/beta1),
                # 1 = grooves on same chain (alpha1-alpha2). Zero-init -> exact 0.0 step-0 shift.
                self.groove_topology_emb = nn.Embedding(2, config.d_model)
                self.pmhc_topology_emb = nn.Embedding(2, config.d_model)
                nn.init.zeros_(self.groove_topology_emb.weight)
                nn.init.zeros_(self.pmhc_topology_emb.weight)
            if config.imgt_groove_embedding:
                self.imgt_slot_embedding = nn.Embedding(IMGT_VOCAB_SIZE, config.d_model)
                nn.init.zeros_(self.imgt_slot_embedding.weight)
            if config.imgt_pocket_cross:
                with torch.random.fork_rng(devices=[]):
                    self.imgt_pocket_cross = IMGTPocketCrossInteraction(
                        config.d_model,
                        n_heads=config.n_heads,
                        dropout=config.dropout,
                        pocket_slot_scheme=config.imgt_pocket_slot_scheme,
                    )
            if config.groove_cross_chain:
                with torch.random.fork_rng(devices=[]):
                    self.groove_self_attn = nn.MultiheadAttention(
                        config.d_model, config.n_heads, dropout=config.dropout, batch_first=True
                    )
                    self.groove_self_norm = nn.LayerNorm(config.d_model)
                self.groove_self_gate = nn.Parameter(torch.zeros(1))
            if config.query_anchor_embedding:
                self.query_n_anchor = nn.Embedding(5, config.d_model)
                self.query_c_anchor = nn.Embedding(5, config.d_model)
                self.query_class_emb = nn.Embedding(2, config.d_model)
                nn.init.zeros_(self.query_n_anchor.weight)
                nn.init.zeros_(self.query_c_anchor.weight)
                nn.init.zeros_(self.query_class_emb.weight)
            if config.groove_pocket_pool:
                with torch.random.fork_rng(devices=[]):
                    self.groove_pocket_queries = nn.Parameter(torch.randn(8, config.d_model) * 0.02)
                    self.groove_pocket_attn = nn.MultiheadAttention(
                        config.d_model, config.n_heads, dropout=config.dropout, batch_first=True
                    )
                    self.groove_pocket_norm = nn.LayerNorm(config.d_model)
                    self.groove_pocket_proj = nn.Linear(8 * config.d_model, config.d_model)
                    nn.init.zeros_(self.groove_pocket_proj.weight)
                    nn.init.zeros_(self.groove_pocket_proj.bias)
            if config.imgt_pocket_allele_encoder:
                with torch.random.fork_rng(devices=[]):
                    self.imgt_pocket_allele_encoder = IMGTPocketAlleleEncoder(
                        config.d_model,
                        d_aa=16,
                        dropout=config.dropout,
                        pocket_slot_scheme=config.imgt_pocket_slot_scheme,
                    )
            self.residue_interaction = nn.MultiheadAttention(
                config.d_model, config.n_heads, dropout=config.dropout, batch_first=True
            )
            self.interaction_norm = nn.LayerNorm(config.d_model)
            if config.interaction_mode in ("anchor_v2", "anchor_v3"):
                self.interaction_ffn_norm = nn.LayerNorm(config.d_model)
                self.interaction_ffn = nn.Sequential(
                    nn.Linear(config.d_model, config.d_ff),
                    nn.GELU(),
                    nn.Dropout(config.dropout),
                    nn.Linear(config.d_ff, config.d_model),
                    nn.Dropout(config.dropout),
                )
                if config.interaction_cooperativity:
                    with torch.random.fork_rng(devices=[]):
                        self.interaction_self_attn = nn.MultiheadAttention(
                            config.d_model, config.n_heads, dropout=config.dropout, batch_first=True
                        )
                        self.interaction_self_norm = nn.LayerNorm(config.d_model)
                    self.interaction_self_gate = nn.Parameter(torch.zeros(1))
                self.residue_interaction_2 = nn.MultiheadAttention(
                    config.d_model, config.n_heads, dropout=config.dropout, batch_first=True
                )
                self.interaction_norm_2 = nn.LayerNorm(config.d_model)
                n_anchor_slots = 9 if config.interaction_mode == "anchor_v3" else 5
                self.interaction_anchor_proj = nn.Linear(
                    n_anchor_slots * config.d_model, config.d_model
                )
                self.interaction_anchor_norm = nn.LayerNorm(config.d_model)
            self.pmhc_fusion = self._fusion(
                3 * config.d_model
                + 2 * len(config.species)
                + 2 * ("mhc_pairing" in config.auxiliary_context)
            )
            if config.pmhc_pfr_conditioning:
                with torch.random.fork_rng(devices=[]):
                    self.pmhc_pfr_mlp = nn.Sequential(
                        nn.Linear(2 * config.d_model + 6, config.d_model),
                        nn.GELU(),
                        nn.Dropout(config.dropout),
                        nn.Linear(config.d_model, config.d_model),
                    )
                    _zero_init_last_linear(self.pmhc_pfr_mlp)
            if config.pmhc_refine:
                with torch.random.fork_rng(devices=[]):
                    self.pmhc_refine = nn.Sequential(
                        nn.LayerNorm(config.d_model),
                        nn.Linear(config.d_model, config.d_ff),
                        nn.GELU(),
                        nn.Dropout(config.dropout),
                        nn.Linear(config.d_ff, config.d_model),
                    )
                    _zero_init_last_linear(self.pmhc_refine)
        source_width = (2 * config.d_model + 6) if config.source_context else 0
        self.context_width = (
            (3 * config.d_model if self.has_tcr else 0)
            + (source_width if self.has_cellular else 0)
            + len(config.context_species) * len(config.species)
            + sum(
                5 + (2 if name in config.component_activity_units else 0)
                for name in config.components
            )
            + (len(config.cell_types) + 1 if config.cell_types else 0)
            + len(EXPOSURE_STATES) * len(config.cytokines)
            + 2 * (len(config.cytokine_dose_units) + len(config.cytokine_duration_features))
            + len(EXPOSURE_STATES) * (len(config.processing_pathways) + len(config.interventions))
            + sum(len(scale.levels) + 1 for scale in config.ordinal_scales.values())
            + (len(DELIVERY) if self.has_cellular else 0)
            + (len(CORECEPTORS) if self.shared_has_coreceptor else 0)
            + 2 * sum(name != "mhc_pairing" for name in config.auxiliary_context)
        )
        self.tcell_context_width = self.context_width + (
            len(CORECEPTORS) if self.fixed_tcell and not self.shared_has_coreceptor else 0
        )
        if self.has_context:
            self.context_fusion = self._fusion(config.d_model + self.context_width)
        if self.staged_elution:
            self.harmonized_apc = config.state_bottleneck > 0 and config.state_mode == "harmonized"
            apc_start = (
                (3 * config.d_model if self.has_tcr else 0)
                + source_width
                + len(config.context_species) * len(config.species)
            )
            apc_width = (
                sum(
                    5 + (2 if n in config.component_activity_units else 0)
                    for n in config.components
                )
                + (len(config.cell_types) + 1 if config.cell_types else 0)
                + 3 * len(config.cytokines)
                + 2 * (len(config.cytokine_dose_units) + len(config.cytokine_duration_features))
                + 3 * (len(config.processing_pathways) + len(config.interventions))
            )
            self.apc_context_slice = (apc_start, apc_start + apc_width)
            # Supply-side term: peptide (+ source/flank when source_context) and APC context.
            self.elution_processing = nn.Sequential(
                nn.Linear(
                    config.d_model + self.context_width - (apc_width if self.harmonized_apc else 0),
                    config.d_model,
                ),
                nn.GELU(),
                nn.Linear(config.d_model, 1, bias=False),
            )
            if config.elution_pmhc_residual:
                self.elution_pmhc_mlp = nn.Sequential(
                    nn.Linear(config.d_model + 2, max(32, config.d_model // 2)),
                    nn.GELU(),
                    nn.Linear(max(32, config.d_model // 2), 1),
                )
                _zero_init_last_linear(self.elution_pmhc_mlp)
                if config.elution_pocket_bilinear and not config.unified_pocket_bilinear:
                    with torch.random.fork_rng(devices=[]):
                        self.elution_pocket_bilinear = DirectPocketBilinearHead(
                            config.mhc_classes,
                            d_rank=16,
                            d_hidden=128,
                            dropout=config.dropout,
                            pocket_slot_scheme=config.imgt_pocket_slot_scheme,
                            shared_factor=True,
                            continuous_length_encoder=config.continuous_length_encoder,
                            gap_aligned_short_cores=config.groove_geometry_v2,
                            energy_direction=1,
                        )
                self.elution_binding_linear = nn.Parameter(torch.full((2,), 0.54132485))
                self.elution_binding_sat_gain = nn.Parameter(torch.zeros(2))
                self.elution_binding_sat_center = nn.Parameter(torch.tensor([2.5, 2.7]))
                self.elution_binding_sat_slope = nn.Parameter(torch.tensor([1.5, 1.2]))
                if self.elution_stability:
                    self.elution_stability_class_weight = nn.Parameter(torch.zeros(2))
            else:
                self.elution_affinity_weight = nn.Parameter(torch.tensor(1.0))
                if self.elution_stability:
                    self.elution_stability_weight = nn.Parameter(torch.tensor(0.5))
            if config.elution_transmission_gating:
                # Biophysical ceiling-0 transmission gating:
                #   Pres = Bind + softplus(s_p)*logsigmoid(Proc+b_p) + c*tanh(pmhc_res/c)
                #   MS_Obs = Pres + softplus(s_m)*logsigmoid(ms_raw+b_m)
                # Keeps Bind linear in log-affinity while guaranteeing Proc, pmhc_res, and MS
                # detectability cannot rescue a non-binder into the top 0.1%.
                self.elution_proc_gate_scale = nn.Parameter(torch.full((2,), 0.54132485))
                self.elution_proc_gate_bias = nn.Parameter(torch.full((2,), 0.5))
                self.elution_ms_gate_scale = nn.Parameter(torch.tensor(0.54132485))
                self.elution_ms_gate_bias = nn.Parameter(torch.tensor(0.5))
            if config.elution_mhc_abundance:
                with torch.random.fork_rng(devices=[]):
                    self.elution_mhc_abundance_mlp = nn.Sequential(
                        nn.LayerNorm(2 * config.d_model),
                        nn.Linear(2 * config.d_model, max(32, config.d_model // 2)),
                        nn.GELU(),
                        nn.Linear(max(32, config.d_model // 2), 1),
                    )
                _zero_init_last_linear(self.elution_mhc_abundance_mlp)
                if config.imgt_allele_assay_offset:
                    with torch.random.fork_rng(devices=[]):
                        self.elution_mhc_abundance_pocket = IMGTPocketScalarOffset(
                            dropout=config.dropout,
                            pocket_slot_scheme=config.imgt_pocket_slot_scheme,
                        )
            if config.state_bottleneck:
                self.apm_state = (
                    HarmonizedAPCState(config)
                    if self.harmonized_apc
                    else ApmStateBottleneck(
                        config.state_bottleneck, config.d_model, config.state_mode
                    )
                )
        if self.has_digest:
            if config.bulk_digest_boundary_only:
                with torch.random.fork_rng(devices=[]):
                    self.boundary_digest = BoundaryDigestHead(
                        len(config.enzymes),
                        2 * len(config.preparation_features),
                        config.d_model,
                        include_missed_cleavage=config.bulk_digest_missed_cleavage,
                    )
            else:
                self.digest_fusion = self._fusion(
                    config.d_model
                    + source_width
                    + len(config.enzymes)
                    + 1
                    + 2 * len(config.preparation_features)
                )
        if self.has_pmhc and config.unified_groove_geometry:
            with torch.random.fork_rng(devices=[]):
                self.groove_geometry = GrooveGeometryModule(
                    config.d_model,
                    use_topology_hint=config.groove_geometry_use_topology,
                    asymmetric_stretch_bulge=config.groove_geometry_v2,
                )
        if self.has_pmhc and config.receptor_docking:
            with torch.random.fork_rng(devices=[]):
                self.receptor_docking = ReceptorDockingModule(config.d_model)
        if self.has_pmhc and config.mhc_trafficking:
            with torch.random.fork_rng(devices=[]):
                self.mhc_trafficking = MHCTraffickingModule(config.d_model)
        if self.has_ms:
            self.ms_fusion = self._fusion(config.d_model + 2 * len(config.acquisition_features))
            if config.ms_elution_alkylation_delta:
                with torch.random.fork_rng(devices=[]):
                    self.ms_elution_alkylation = ElutionMSAlkylationHead(hidden=32)
            if config.ms_assay_layer:
                with torch.random.fork_rng(devices=[]):
                    self.ms_assay = MSAssayLayer()
        binary_parts = {
            part
            for name in config.endpoints
            if not endpoint_spec(name).quantitative
            for part in endpoint_spec(name).parts
        }
        if self.staged_elution:
            binary_parts.discard("cellular")
        binary_parts.discard("processing")
        binary_parts.discard("untyped_mhc_nuisance")
        if "untyped_mhc_ms_observation" in config.endpoints:
            with torch.random.fork_rng(devices=[]):
                nuis_hidden = max(32, config.d_model // 2)
                self.untyped_mhc_nuisance = nn.ModuleDict(
                    {
                        cls: nn.Sequential(
                            nn.Linear(config.d_model, nuis_hidden),
                            nn.GELU(),
                            nn.Linear(nuis_hidden, 1),
                        )
                        for cls in config.mhc_classes
                    }
                )
        for part in sorted(binary_parts):
            setattr(
                self,
                "ms_score" if part == "ms_response" else f"{part}_score",
                nn.Linear(config.d_model, 1, bias=False),
            )
        self.quantity_scores = nn.ModuleDict()
        for domain in config.quantity_domains:
            parts = {
                part
                for name in config.endpoints
                if quantity_domain(name) == domain
                for part in endpoint_spec(name).parts
            }
            self.quantity_scores[domain] = nn.ModuleDict(
                {part: nn.Linear(config.d_model, 1, bias=False) for part in sorted(parts)}
            )
        self.heads = nn.ModuleDict()
        self.offsets = nn.ModuleDict()
        self.affinity_endpoints = tuple(sorted(set(config.endpoints) & AFFINITY_ENDPOINTS))
        self.assay_endpoints = tuple(
            sorted(set(self.affinity_endpoints) | {track.endpoint for track in config.assay_tracks})
        )
        for name in config.endpoints:
            spec = endpoint_spec(name)
            if spec.parts:
                self.offsets[name] = ObservationOffset(
                    2 * len(config.observation_features) if spec.observation_covariates else 0
                )
            elif (
                name not in self.assay_endpoints
                and not (name == "tcell_response" and config.tcell_tracks)
                and not (config.pmhc_biophysics_core and name in KINETIC_ENDPOINTS)
            ):
                self.heads[name] = nn.Linear(config.d_model, 1)
        if config.unified_pocket_bilinear and self.has_pmhc:
            with torch.random.fork_rng(devices=[]):
                self.unified_pocket_bilinear = UnifiedPocketBilinearBasis(
                    mhc_classes=config.mhc_classes,
                    d_rank=32,
                    d_hidden=96,
                    dropout=config.dropout,
                    pocket_slot_scheme=config.imgt_pocket_slot_scheme,
                    elution_basis_grad_scale=config.unified_pocket_elution_grad_scale,
                    class_aa_residual=config.unified_pocket_class_residual,
                )
        if config.pmhc_biophysics_core and self.has_pmhc:
            with torch.random.fork_rng(devices=[]):
                self.biophysics_core = PMHCBiophysicsCore(
                    config.d_model,
                    mhc_classes=config.mhc_classes,
                    pocket_slot_scheme=config.imgt_pocket_slot_scheme,
                    soft_coop=config.pmhc_biophysics_soft_coop,
                    mlp_koff_head=config.pmhc_biophysics_mlp_koff,
                )
        if self.assay_endpoints:
            with torch.random.fork_rng(devices=[]):
                self.assay_layer = AssayMeasurementLayer(
                    config.d_model,
                    self.assay_endpoints,
                    config.assay_tracks,
                    head_mode=config.assay_head_mode,
                    direct_dg_polarity_aligned=config.direct_dg_polarity_aligned,
                    allele_width=config.d_model,
                    external_dg=config.pmhc_biophysics_core,
                )
            if config.direct_pocket_bilinear and not config.unified_pocket_bilinear:
                with torch.random.fork_rng(devices=[]):
                    self.direct_pocket_bilinear = DirectPocketBilinearHead(
                        mhc_classes=config.mhc_classes,
                        d_rank=24,
                        d_hidden=192,
                        dropout=config.dropout,
                        pocket_slot_scheme=config.imgt_pocket_slot_scheme,
                        shared_factor=config.direct_pocket_bilinear_shared,
                        continuous_length_encoder=config.continuous_length_encoder,
                        gap_aligned_short_cores=config.groove_geometry_v2,
                        energy_direction=-1,
                    )
            if (
                config.class_conditioned_assay_offset
                and "II" in config.mhc_classes
                and not config.pmhc_biophysics_core
            ):
                self.assay_class_offset = nn.ParameterDict(
                    {
                        f"{ep}__II": nn.Parameter(torch.zeros(()))
                        for ep in ("ic50", "kd_via_ic50", "kd_via_ec50")
                        if ep in self.assay_endpoints
                    }
                )
        if (
            config.stability_pocket_bilinear
            and "half_life" in config.endpoints
            and not config.pmhc_biophysics_core
        ):
            if not config.unified_pocket_bilinear:
                with torch.random.fork_rng(devices=[]):
                    self.stability_pocket_bilinear = DirectPocketBilinearHead(
                        mhc_classes=config.mhc_classes,
                        d_rank=24,
                        d_hidden=192,
                        dropout=config.dropout,
                        pocket_slot_scheme=config.imgt_pocket_slot_scheme,
                        shared_factor=True,
                        continuous_length_encoder=config.continuous_length_encoder,
                        gap_aligned_short_cores=config.groove_geometry_v2,
                        energy_direction=1,
                    )
            self.stability_dg_coupling = nn.ParameterDict(
                {cls: nn.Parameter(torch.zeros(())) for cls in config.mhc_classes}
            )
            self.stability_class_offset = nn.ParameterDict(
                {cls: nn.Parameter(torch.zeros(())) for cls in config.mhc_classes}
            )
            method_keys = []
            for axis, vocab in ASSAY_AXES.items():
                for val in vocab:
                    if val != "unknown":
                        method_keys.append(f"{axis}_{val}")
            self.stability_method_offset = nn.ParameterDict(
                {k: nn.Parameter(torch.zeros(())) for k in method_keys}
            )
        self._fast_train_diagnostics = False
        if config.tcell_tracks:
            with torch.random.fork_rng(devices=[]):
                self.tcell_assay_layer = TCellAssayLayer(
                    config.d_model + self.tcell_context_width,
                    config.tcell_tracks,
                    hidden_width=config.d_model,
                    include_positivity=not config.tcell_staged,
                )
            if config.tcell_staged:
                # Shared context places coreceptor before auxiliary features. A fixed
                # T-cell-only panel appends coreceptor after all shared features.
                coreceptor_end = self.tcell_context_width
                if self.shared_has_coreceptor:
                    coreceptor_end -= 2 * sum(k != "mhc_pairing" for k in config.auxiliary_context)
                with torch.random.fork_rng(devices=[]):
                    self.tcell_staged_head = TCellStagedHead(
                        config.d_model,
                        self.tcell_context_width,
                        config.tcell_tracks,
                        mhc_classes=config.mhc_classes,
                        dropout=config.dropout,
                        has_affinity=bool(self.assay_endpoints),
                        has_stability="half_life" in config.endpoints,
                        has_presentation=bool(config.elution_pmhc_residual),
                        class_specific_tcr=config.tcell_class_specific_tcr,
                        shared_tcr_trunk=config.tcell_shared_tcr_trunk,
                        thymic_tolerance=config.tcell_thymic_tolerance,
                        class_bias=config.tcell_class_bias,
                        coreceptor_start=(
                            coreceptor_end - len(CORECEPTORS)
                            if config.tcell_class_coreceptor
                            else None
                        ),
                        bio_context=config.tcell_bio_context,
                    )
        if config.elution_pathway_conditioning:
            # Preserve all existing initial weights and the caller's RNG stream.
            with torch.random.fork_rng(devices=[]):
                self.elution_pathway = nn.Linear(2, config.d_model, bias=False)
            nn.init.zeros_(self.elution_pathway.weight)
        if config.elution_junction_processing:
            with torch.random.fork_rng(devices=[]):
                self.elution_junction = JunctionProcessing(config.d_model, config.state_bottleneck)
        if config.elution_shared_processing:
            with torch.random.fork_rng(devices=[]):
                self.elution_shared = SharedProcessingModule(config)
        if config.elution_flank_cnn_w12:
            with torch.random.fork_rng(devices=[]):
                self.elution_flank_cnn = JunctionCleavageCNN(
                    mhc_classes=config.mhc_classes,
                    d_emb=24,
                    d_ch=48,
                    dropout=max(0.15, float(config.dropout)),
                )
        self.assay_support = {track.key: 0 for track in config.assay_tracks}
        self.tcell_support = {
            track.key: {"binary": 0, "conditional_ordinal": 0} for track in config.tcell_tracks
        }
        self.trained_elements = {
            name: torch.zeros_like(p, dtype=torch.bool) for name, p in self.named_parameters()
        }
        self.element_history_complete = set(self.trained_elements)
        self.trained_parameters: set[str] = set()
        self.frozen_targets: tuple[str, ...] = ()
        self.frozen_parameters: set[str] = set()
        self.feature_layout = feature_layout(self)
        self.trained_features = {name: set() for name in self.feature_layout}
        self.exposed_features = {name: set() for name in self.feature_layout}
        self.source_label_support = {name: set() for name in config.source_categories}
        self.support = {
            name: {"status": "random/untrained", "observations": 0, "validation": "not_evaluated"}
            for name in (*config.endpoints, *config.identity_tasks)
        }

    def _fusion(self, width: int) -> nn.Sequential:
        return nn.Sequential(nn.Linear(width, self.config.d_model), nn.GELU())

    def assay_selection(self, row):
        if row.endpoint not in self.assay_endpoints:
            return None
        track = observation_track(row)
        if track is not None and track not in self.config.assay_tracks:
            raise ValueError(f"assay track outside checkpoint registry: {track.key}")
        return track

    def tcell_selection(self, row):
        if row.endpoint != "tcell_response" or not self.config.tcell_tracks:
            return None
        track = row.tcell_track
        if row.value is not None and track is None:
            raise ValueError("measured T-cell response requires a declared output track")
        if track is not None and track not in self.config.tcell_tracks:
            if self.config.tcell_unknown_track_fallback and self.config.tcell_staged:
                return track
            raise ValueError(f"T-cell track outside checkpoint registry: {track.key}")
        return track

    def assay_capabilities(self):
        return {
            track.key: {
                "observations": self.assay_support[track.key],
                "status": "directly_supervised"
                if self.assay_support[track.key]
                and self.assay_layer.trained(track, self.trained_elements)
                else "indirectly_trained"
                if self.assay_layer.trained(track, self.trained_elements)
                else "random/untrained",
                "combination_exposed": bool(self.assay_support[track.key]),
                "validation": "not_evaluated",
                "descriptor": asdict(track),
            }
            for track in self.config.assay_tracks
        }

    def tcell_capabilities(self):
        if not self.config.tcell_tracks:
            return {}
        return {
            track.key: {
                "observations": self.tcell_support[track.key]["binary"],
                "conditional_ordinal_observations": self.tcell_support[track.key][
                    "conditional_ordinal"
                ],
                "status": "directly_supervised"
                if self.tcell_support[track.key]["binary"]
                and (
                    self.tcell_staged_head.trained(track, self.trained_elements)
                    if self.config.tcell_staged
                    else self.tcell_assay_layer.trained(track, self.trained_elements)
                )
                else "random/untrained",
                "conditional_ordinal_status": "directly_supervised"
                if self.tcell_support[track.key]["conditional_ordinal"]
                and self.tcell_assay_layer.trained(track, self.trained_elements, ordinal=True)
                else "random/untrained",
                "validation": "not_evaluated",
                "descriptor": asdict(track),
            }
            for track in self.config.tcell_tracks
        }

    def train(self, mode=True):
        super().train(mode)
        # Every declared function depends on the shared encoder. Its dropout
        # must remain disabled for frozen behavior even while sibling heads learn.
        if self.frozen_parameters:
            self.encoder.eval()
            if hasattr(self, "residue_interaction") and any(
                name.startswith("residue_interaction.") for name in self.frozen_parameters
            ):
                self.residue_interaction.eval()
        return self

    @property
    def device(self):
        return self.encoder.embedding.weight.device

    def set_gradient_checkpointing(
        self, enabled: bool, *, checkpoint_encoder: bool = False
    ) -> None:
        """Toggle activation checkpointing on pMHC interaction buckets (and optionally encoder).

        Runtime-only memory optimization: zero effect on checkpoint state_dict, contract digest,
        or forward/backward math (uses `use_reentrant=False` with RNG preservation). Checkpointing
        `_precompute_interactions` alone saves ~85% of activation VRAM (the B x R cross-attention +
        IMGT pocket cross block) while keeping the small deduplicated SequenceEncoder fast.
        """
        flag = bool(enabled)
        self._gradient_checkpointing = flag
        self.encoder.gradient_checkpointing = bool(flag and checkpoint_encoder)

    def compile_hot_submodules(self, *, dynamic: bool = True) -> list[str]:
        """Compile pure-tensor SequenceEncoder transformer in-place via PyTorch 2.x `.compile()`.

        Avoids compiling raw `nn.Sequential` instances (which collide on shared `Sequential.forward`
        code objects) or modules with Python `mhc_class` / variable `allele_groups` branches, and
        uses in-place `.compile()` so `state_dict()` and `named_parameters()` stay free of
        `_orig_mod.` prefixes.
        """
        if not hasattr(torch, "compile"):
            return []
        try:
            import torch._dynamo as _dynamo

            _dynamo.config.cache_size_limit = max(32, int(_dynamo.config.cache_size_limit))
        except Exception:  # noqa: BLE001
            pass
        compiled: list[str] = []
        if not self.encoder.gradient_checkpointing and self.encoder.transformer is not None:
            try:
                self.encoder.transformer.compile(dynamic=dynamic)
                compiled.append("encoder.transformer")
            except Exception:  # noqa: BLE001
                pass
        self._compiled_submodules = compiled
        return compiled

    def _tensor(self, values) -> torch.Tensor:
        return torch.tensor(values, dtype=self.encoder.embedding.weight.dtype, device=self.device)

    def _zero(self, length: int) -> torch.Tensor:
        return self.encoder.embedding.weight.new_zeros(length)

    def _harmonized_apm_state(self) -> HarmonizedAPCState:
        assert isinstance(self.apm_state, HarmonizedAPCState)
        return self.apm_state

    def _component_score(self, endpoint, part, features):
        domain = quantity_domain(endpoint)
        if domain is not None:
            domain_scores = self.quantity_scores[domain]
            assert isinstance(domain_scores, nn.ModuleDict)
            head = domain_scores[part]
        else:
            head = getattr(self, "ms_score" if part == "ms_response" else f"{part}_score")
        return head(features).squeeze(-1)

    def _candidate_mean(self, endpoint, scores):
        domain = quantity_domain(endpoint)
        if domain is None:
            if endpoint == "elution_observation" and len(scores) > 0:
                mode = self.config.elution_bag_pooling
                if mode == "noisy_or":
                    # Exact logit of 1 - prod_k(1 - sigmoid(s_k)) = 1 - exp(-sum_k softplus(s_k)).
                    # Reduces identically to s_0 for K == 1 with zero -log(K) dilution for
                    # single-presenting-allele binders in large polyallelic bags.
                    a = torch.nn.functional.softplus(scores).sum(dim=0)
                    return torch.where(
                        a > 20.0,
                        a + torch.log1p(-torch.exp(-a)),
                        torch.expm1(a).clamp_min(1e-30).log(),
                    )
                if mode == "power_norm":
                    gamma = float(self.config.elution_bag_norm_power)
                    return torch.logsumexp(scores, 0) - gamma * math.log(len(scores))
            factor = 1.0
        else:
            transform = self.config.quantity_domains[domain].transform
            if transform == "identity":
                return scores.mean()
            factor = math.log(2) if transform == "log2" else math.log(10)
        return (torch.logsumexp(scores * factor, 0) - math.log(len(scores))) / factor

    def _encode(self, rows: Sequence[Observation]) -> tuple[_EncodedMap, _StatesMap]:
        prepacked = getattr(self, "_prepacked_encode_buckets", None)
        prepacked_row_ids = getattr(self, "_prepacked_row_ids", None)
        prevalid_ids = getattr(self, "_prevalidated_row_ids", None)
        is_cuda = self.device.type == "cuda"
        bucket_items = None
        if prepacked is not None and prepacked_row_ids is not None:
            if len(rows) == len(prepacked_row_ids) and all(
                id(r) == rid for r, rid in zip(rows, prepacked_row_ids)
            ):
                if not prepacked:
                    return {}, {}
                bucket_items = prepacked
            elif (
                len(rows) >= max(16, int(0.5 * len(prepacked_row_ids)))
                and isinstance(prevalid_ids, (set, frozenset))
                and all(id(r) in prevalid_ids for r in rows)
            ):
                bucket_items = prepacked
        if bucket_items is None:
            sequences: dict[str, None] = {}
            for row in rows:
                route = (
                    endpoint_spec(row.endpoint).route if row.endpoint != "identity" else "identity"
                )
                receptor = route in ("tcr", "tcr_cellular") or any(
                    name.startswith("tcr") for name in self.config.identity_tasks
                )
                for value in (
                    row.peptide,
                    row.tcr_a if receptor else "",
                    row.tcr_b if receptor else "",
                ):
                    if value:
                        sequences[value] = None
                pmhc = route in ("pmhc", "cellular", "tcr", "tcr_cellular", "identity")
                for mhc in row.mhc if pmhc else ():
                    for value in (mhc.groove1, mhc.groove2):
                        if value:
                            sequences[value] = None
                    known = mhc.class_override or mhc.mhc_class
                    need_sliding_9mers = ("II" in self.config.mhc_classes and known != "I") or (
                        self.config.class1_overhang_registers and len(row.peptide) >= 15
                    )
                    if row.peptide:
                        if self.config.unified_groove_geometry:
                            cand_fn = (
                                unified_candidates_v2_cached
                                if self.config.groove_geometry_v2
                                else unified_candidates_cached
                            )
                            for _, core_seq, _ in cand_fn(row.peptide):
                                sequences[core_seq] = None
                        elif need_sliding_9mers:
                            for start in range(max(0, len(row.peptide) - 8)):
                                sequences[row.peptide[start : start + 9]] = None
                if self.config.source_context and route in (
                    "cellular",
                    "tcr_cellular",
                    "bulk",
                    "digest",
                    "proteasome",
                    "elution_processing",
                ):
                    for value in (row.context.source_n, row.context.source_c):
                        if value:
                            sequences[value] = None
                    if self.config.candidate_junction_mode != "masked":
                        for cand_j in row.context.candidate_junctions:
                            for value in (cand_j.source_n, cand_j.source_c):
                                if value:
                                    sequences[value] = None
            names = list(sequences)
            if not names:
                return {}, {}
            if prepacked is not None and sum(len(bn) for bn, _ in prepacked) == len(names):
                bucket_items = prepacked
            else:
                buckets: dict[int, list[str]] = {}
                for value in names:
                    length = len(value)
                    b = (
                        0
                        if length == 9
                        else 1
                        if length == 15
                        else 2
                        if length <= 16
                        else 3
                        if length <= 32
                        else 4
                        if length <= 128
                        else 5
                    )
                    buckets.setdefault(b, []).append(value)
                bucket_items = []
                for b_names in buckets.values():
                    max_len = max(map(len, b_names))
                    arr = np.zeros((len(b_names), max_len), dtype=np.int64)
                    for row_i, val in enumerate(b_names):
                        raw_b = np.frombuffer(val.encode("ascii"), dtype=np.uint8)
                        arr[row_i, : raw_b.size] = _AA_ASCII_LUT[raw_b]
                    cpu_tokens = torch.from_numpy(arr)
                    if is_cuda:
                        cpu_tokens = cpu_tokens.pin_memory()
                    bucket_items.append((b_names, cpu_tokens))

        pooled_chunks: list[torch.Tensor] = []
        bucket_states_list: list[torch.Tensor] = []
        name_to_pooled_idx: dict[str, int] = {}
        name_to_state_loc: dict[str, tuple[int, int, int]] = {}
        p_offset = 0
        for b_names, tok_src in bucket_items:
            tokens = (
                tok_src
                if tok_src.device == self.device
                else tok_src.to(self.device, non_blocking=is_cuda)
            )
            pooled, states = self.encoder(tokens)
            b_idx = len(bucket_states_list)
            pooled_chunks.append(pooled)
            bucket_states_list.append(states)
            for row_i, name in enumerate(b_names):
                name_to_pooled_idx[name] = p_offset + row_i
                name_to_state_loc[name] = (b_idx, row_i, len(name))
            p_offset += len(b_names)
        pooled_all = (
            pooled_chunks[0] if len(pooled_chunks) == 1 else torch.cat(pooled_chunks, dim=0)
        )
        return (
            _LazyPooledMap(pooled_all, name_to_pooled_idx),
            _LazyStatesMap(bucket_states_list, name_to_state_loc),
        )

    def _groove_states(
        self,
        groove1: str,
        groove2: str,
        states: _StatesMap,
        mhc_class: str = "I",
        *,
        same_chain: bool | None = None,
    ):
        g1 = states[groove1]
        g2 = states[groove2]
        if self.config.groove_segment_embedding:
            g1 = g1 + self.groove_segment.weight[0]
            g2 = g2 + self.groove_segment.weight[1]
        groove = torch.cat([g1, g2], 0)
        if self.config.imgt_groove_embedding:
            s1, s2 = imgt_groove_slot_indices(groove1, groove2, mhc_class)
            slot_idx = torch.tensor((*s1, *s2), dtype=torch.long, device=groove.device)
            groove = groove + self.imgt_slot_embedding(slot_idx)
        if self.config.groove_topology_embedding:
            topo_id = (
                1
                if (same_chain if same_chain is not None else str(mhc_class).upper() == "I")
                else 0
            )
            groove = groove + self.groove_topology_emb.weight[topo_id].to(dtype=groove.dtype)
        if self.config.groove_cross_chain:
            g_in = groove.unsqueeze(0)
            g_attn, _ = self.groove_self_attn(g_in, g_in, g_in, need_weights=False)
            groove = groove + self.groove_self_gate * self.groove_self_norm(g_attn.squeeze(0))
        return groove

    def _groove_pocket_vector(self, groove: torch.Tensor) -> torch.Tensor:
        """K=8 learned pocket-attention summary over cross-chain groove residues."""
        q = self.groove_pocket_queries.unsqueeze(0)
        g_in = groove.unsqueeze(0)
        out, _ = self.groove_pocket_attn(q, g_in, g_in, need_weights=False)
        out = self.groove_pocket_norm(out.squeeze(0))
        return self.groove_pocket_proj(out.reshape(-1))

    def _batch_groove_states_and_pockets(
        self,
        allele_keys: list[tuple[str, str, str]],
        states: _StatesMap,
        groove_cache: dict[tuple[str, str, str], torch.Tensor],
        pocket_cache: dict[tuple[str, str, int], torch.Tensor] | None,
    ) -> None:
        """Compute groove states and optional pocket pools for all unique alleles in one batch."""
        missing = [k for k in allele_keys if k not in groove_cache]
        if not missing:
            return
        u_cnt = len(missing)
        g_lens = [len(g1_s) + len(g2_s) for g1_s, g2_s, _ in missing]
        max_g = max(g_lens)
        same_len = min(g_lens) == max_g
        first_st = (
            states.bucket_states[0]
            if isinstance(states, _LazyStatesMap)
            else next(iter(states.values()))
        )
        dev = first_st.device

        # Group alleles by (len(g1), len(g2)) so g1+g2 concatenation runs in ~2-4 batched ops
        # instead of U individual torch.cat calls, and IMGT slot embedding runs in ONE batched op.
        by_pair_len: dict[tuple[int, int], list[int]] = {}
        for idx_u, (g1_s, g2_s, _) in enumerate(missing):
            by_pair_len.setdefault((len(g1_s), len(g2_s)), []).append(idx_u)

        seg0 = self.groove_segment.weight[0] if self.config.groove_segment_embedding else None
        seg1 = self.groove_segment.weight[1] if self.config.groove_segment_embedding else None

        g_pad_chunks: list[torch.Tensor] = []
        dst_order: list[int] = []
        for (l1, l2), idxs in by_pair_len.items():
            if isinstance(states, _LazyStatesMap):
                g1_b = states.gather_fixed_len([missing[i][0] for i in idxs], l1)
                g2_b = states.gather_fixed_len([missing[i][1] for i in idxs], l2)
            else:
                g1_b = torch.stack([states[missing[i][0]] for i in idxs], dim=0)
                g2_b = torch.stack([states[missing[i][1]] for i in idxs], dim=0)
            if seg0 is not None and seg1 is not None:
                g1_b = g1_b + seg0
                g2_b = g2_b + seg1
            g_b = torch.cat([g1_b, g2_b], dim=1)  # (M_grp, l1+l2, D)
            lg = l1 + l2
            if lg < max_g:
                g_b = nn.functional.pad(g_b, (0, 0, 0, max_g - lg))
            g_pad_chunks.append(g_b)
            dst_order.extend(idxs)

        if len(g_pad_chunks) == 1 and dst_order == list(range(u_cnt)):
            g_pad = g_pad_chunks[0]
        else:
            cat_g = g_pad_chunks[0] if len(g_pad_chunks) == 1 else torch.cat(g_pad_chunks, dim=0)
            inv_order = [0] * u_cnt
            for src_i, dst_i in enumerate(dst_order):
                inv_order[dst_i] = src_i
            g_pad = cat_g.index_select(0, torch.tensor(inv_order, dtype=torch.long, device=dev))

        kpm: torch.Tensor | None = None
        if not same_len:
            len_t = torch.tensor(g_lens, dtype=torch.long, device=dev).unsqueeze(1)
            kpm = torch.arange(max_g, device=dev).unsqueeze(0) >= len_t

        if self.config.imgt_groove_embedding:
            slot_arr = np.zeros((u_cnt, max_g), dtype=np.int64)
            for idx_u, (g1_s, g2_s, mc) in enumerate(missing):
                s1, s2 = imgt_groove_slot_indices(g1_s, g2_s, mc)
                lg = len(s1) + len(s2)
                slot_arr[idx_u, : len(s1)] = s1
                slot_arr[idx_u, len(s1) : lg] = s2
            slot_mat = torch.from_numpy(slot_arr).to(device=dev, non_blocking=dev.type == "cuda")
            slot_emb = self.imgt_slot_embedding(slot_mat)
            if kpm is not None:
                slot_emb = slot_emb.masked_fill(kpm.unsqueeze(-1), 0.0)
            g_pad = g_pad + slot_emb

        if self.config.groove_topology_embedding:
            topo_ids = torch.tensor(
                [1 if str(mc).upper() == "I" else 0 for _, _, mc in missing],
                dtype=torch.long,
                device=dev,
            )
            topo_emb = self.groove_topology_emb(topo_ids).to(dtype=g_pad.dtype).unsqueeze(1)
            if kpm is not None:
                g_pad = g_pad + topo_emb.masked_fill(kpm.unsqueeze(-1), 0.0)
            else:
                g_pad = g_pad + topo_emb

        if self.config.groove_cross_chain:
            g_attn, _ = self.groove_self_attn(
                g_pad, g_pad, g_pad, key_padding_mask=kpm, need_weights=False
            )
            g_pad = g_pad + self.groove_self_gate * self.groove_self_norm(g_attn)
            if kpm is not None:
                g_pad = g_pad.masked_fill(kpm.unsqueeze(-1), 0.0)

        g_pad_u = g_pad.unbind(0)
        for idx_u, k in enumerate(missing):
            g_row = g_pad_u[idx_u]
            groove_cache[k] = g_row if g_lens[idx_u] == max_g else g_row[: g_lens[idx_u]]

        if self.config.groove_pocket_pool and pocket_cache is not None:
            q_p = self.groove_pocket_queries.unsqueeze(0).expand(u_cnt, -1, -1)
            p_out, _ = self.groove_pocket_attn(
                q_p, g_pad, g_pad, key_padding_mask=kpm, need_weights=False
            )
            p_vecs = self.groove_pocket_proj(
                self.groove_pocket_norm(p_out).reshape(u_cnt, -1)
            ).unbind(0)
            for idx_u, (g1_s, g2_s, mc) in enumerate(missing):
                topo_id = 1 if str(mc).upper() == "I" else 0
                pocket_cache[(g1_s, g2_s, topo_id)] = p_vecs[idx_u]

    def _batched_cross_attention(
        self,
        mha: nn.MultiheadAttention,
        queries: torch.Tensor,
        unique_grooves: list[torch.Tensor],
        allele_indices: torch.Tensor,
        allele_groups: list[tuple[int, torch.Tensor]] | None,
        *,
        precomputed_grooves: tuple[torch.Tensor, bool, torch.Tensor | None, torch.Tensor | None]
        | None = None,
    ) -> torch.Tensor:
        """Exact multi-head cross-attention sharing K/V projections across unique alleles.

        Projects K/V once per unique allele (eliminating 50-300x duplicated groove projections
        and VRAM copies on polyallelic/decoy batches) and dispatches high-reuse alleles through
        unpadded FlashAttention2 SDPA with zero key-padding masks.
        """
        n_q, q_len, d_model = queries.shape
        n_heads = mha.num_heads
        head_dim = d_model // n_heads
        w_q = mha.in_proj_weight[:d_model]
        w_kv = mha.in_proj_weight[d_model:]
        b_q = mha.in_proj_bias[:d_model] if mha.in_proj_bias is not None else None
        b_kv = mha.in_proj_bias[d_model:] if mha.in_proj_bias is not None else None

        q_all = (
            torch.nn.functional.linear(queries, w_q, b_q)
            .view(n_q, q_len, n_heads, head_dim)
            .transpose(1, 2)
        )

        if precomputed_grooves is not None:
            g_pad, same_g_len, g_lens_t, pos_g = precomputed_grooves
            u_cnt, max_g = g_pad.size(0), g_pad.size(1)
        else:
            u_cnt = len(unique_grooves)
            g_lens = [g.size(0) for g in unique_grooves]
            max_g = max(g_lens)
            same_g_len = min(g_lens) == max_g
            if same_g_len:
                g_pad = torch.stack(unique_grooves, dim=0)
            else:
                g_pad = nn.utils.rnn.pad_sequence(unique_grooves, batch_first=True)
            g_lens_t = (
                None
                if same_g_len
                else torch.tensor(g_lens, device=queries.device, dtype=torch.long)
            )
            pos_g = None if same_g_len else torch.arange(max_g, device=queries.device).unsqueeze(0)
        kv_u = torch.nn.functional.linear(g_pad, w_kv, b_kv)
        k_u, v_u = kv_u.chunk(2, dim=-1)
        k_u = k_u.view(u_cnt, max_g, n_heads, head_dim).transpose(1, 2)
        v_u = v_u.view(u_cnt, max_g, n_heads, head_dim).transpose(1, 2)

        drop_p = float(mha.dropout) if mha.training else 0.0

        # Dispatch in large fused SDPA chunks (single FlashAttention kernel for typical batches)
        # while still sharing K/V linear projections across unique alleles.
        chunk_sz = 4096
        if n_q <= chunk_sz:
            k_all = k_u.index_select(0, allele_indices)
            v_all = v_u.index_select(0, allele_indices)
            attn_mask = (
                None
                if (same_g_len or pos_g is None or g_lens_t is None)
                else (pos_g < g_lens_t.index_select(0, allele_indices).unsqueeze(1))
                .unsqueeze(1)
                .unsqueeze(2)
            )
            out_h = torch.nn.functional.scaled_dot_product_attention(
                q_all, k_all, v_all, attn_mask=attn_mask, dropout_p=drop_p
            )
        else:
            out_parts: list[torch.Tensor] = []
            for st in range(0, n_q, chunk_sz):
                en = min(n_q, st + chunk_sz)
                al_c = allele_indices[st:en]
                k_c = k_u.index_select(0, al_c)
                v_c = v_u.index_select(0, al_c)
                attn_mask = (
                    None
                    if (same_g_len or pos_g is None or g_lens_t is None)
                    else (pos_g < g_lens_t.index_select(0, al_c).unsqueeze(1))
                    .unsqueeze(1)
                    .unsqueeze(2)
                )
                out_parts.append(
                    torch.nn.functional.scaled_dot_product_attention(
                        q_all[st:en], k_c, v_c, attn_mask=attn_mask, dropout_p=drop_p
                    )
                )
            out_h = torch.cat(out_parts, dim=0)
        merged = out_h.transpose(1, 2).contiguous().view(n_q, q_len, d_model)
        return mha.out_proj(merged)

    def _add_query_anchor_embedding(self, queries: torch.Tensor, mhc_class: str) -> torch.Tensor:
        """Add invariant N-offset, C-offset, and MHC-class pocket-frame embeddings."""
        length = queries.size(1)
        pos = torch.arange(length, device=queries.device)
        n_idx = pos.clamp_max(4)
        c_idx = (length - 1 - pos).clamp_max(4)
        cls_idx = 0 if mhc_class == "I" else 1
        frame = (
            self.query_n_anchor(n_idx)
            + self.query_c_anchor(c_idx)
            + self.query_class_emb.weight[cls_idx]
        )
        return queries + frame.unsqueeze(0)

    def _anchor_readout(self, out: torch.Tensor) -> torch.Tensor:
        if self.config.interaction_mode == "mean":
            return out.mean(1)
        if self.config.interaction_mode == "anchor_v2":
            p1 = out[:, 0]
            p2 = out[:, 1] if out.size(1) > 1 else out[:, 0]
            p_mid = out.mean(1)
            p_m2 = out[:, -2] if out.size(1) > 1 else out[:, -1]
            p_end = out[:, -1]
            anchors = torch.cat([p1, p2, p_mid, p_m2, p_end], dim=-1)
            return self.interaction_anchor_norm(
                nn.functional.gelu(self.interaction_anchor_proj(anchors))
            )
        # anchor_v3: full 9-slot structural pocket readout preserving Class I (P1, P2, P3,
        # central bulge, P-2, P-1) AND Class II (P1, P4, P6, P7, P9 + TCR-facing P2, P3, P5, P8).
        length = out.size(1)
        p1 = out[:, 0]
        p2 = out[:, min(1, length - 1)]
        p3 = out[:, min(2, length - 1)]
        p4 = out[:, min(3, length - 1)]
        if length >= 9:
            p5 = out[:, 4 : length - 4].mean(1)
        elif length == 8:
            p5 = out[:, 3:5].mean(1)
        else:
            p5 = out.mean(1)
        p6 = out[:, max(0, length - 4)]
        p7 = out[:, max(0, length - 3)]
        p8 = out[:, max(0, length - 2)]
        p9 = out[:, length - 1]
        anchors = torch.cat([p1, p2, p3, p4, p5, p6, p7, p8, p9], dim=-1)
        return self.interaction_anchor_norm(
            nn.functional.gelu(self.interaction_anchor_proj(anchors))
        )

    def _register_candidates(
        self, peptide: str, mhc_class: str
    ) -> list[tuple[int, str, list[float]]]:
        if self.config.unified_groove_geometry:
            if self.config.groove_geometry_v2:
                return unified_candidates_v2(peptide)
            return unified_candidates(peptide)
        return candidates(
            peptide,
            mhc_class,
            class1_overhang=self.config.class1_overhang_registers,
        )

    @staticmethod
    def _dispatch_mixed_core_len(register_candidates, fn):
        if len(register_candidates) <= 1 or len({len(c) for _, c, _ in register_candidates}) == 1:
            return fn(register_candidates)
        by_len: dict[int, list[tuple[int, Any]]] = {}
        for idx_r, rc in enumerate(register_candidates):
            by_len.setdefault(len(rc[1]), []).append((idx_r, rc))
        pieces: list[tuple[list[int], torch.Tensor]] = []
        for sub_items in by_len.values():
            idxs = [x[0] for x in sub_items]
            res = fn([x[1] for x in sub_items])
            if res is None:
                return None
            pieces.append((idxs, res))
        out = pieces[0][1].new_empty((len(register_candidates), *pieces[0][1].shape[1:]))
        for idxs, res in pieces:
            out[torch.tensor(idxs, dtype=torch.long, device=res.device)] = res
        return out

    def _groove_geom_params(
        self,
        encoded,
        mhc: MHCInput,
        mhc_class: str,
        batch_caches: dict[str, Any] | None = None,
    ) -> dict[str, torch.Tensor] | None:
        if not self.config.unified_groove_geometry or not hasattr(self, "groove_geometry"):
            return None
        sc_bool = mhc_grooves_on_same_chain(mhc, mhc_class)
        gk = (mhc.groove1, mhc.groove2, 1 if sc_bool else 0)
        gcache = batch_caches.get("groove_geom") if batch_caches is not None else None
        if gcache is not None and gk in gcache:
            return gcache[gk]
        g1_e = encoded[mhc.groove1]
        g2_e = encoded[mhc.groove2]
        sc_t = g1_e.new_tensor([1.0 if sc_bool else 0.0])
        return self.groove_geometry.predict_allele_params(g1_e, g2_e, sc_t)

    def _groove_geom_dg(
        self,
        peptide: str,
        register_candidates,
        g_params: dict[str, torch.Tensor],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        L = len(peptide)
        n_ext = torch.tensor(
            [float(s) for s, _, _ in register_candidates], device=device, dtype=dtype
        )
        c_len = torch.tensor(
            [float(len(c)) for _, c, _ in register_candidates], device=device, dtype=dtype
        )
        c_ext = (float(L) - n_ext - c_len).clamp_min(0.0)
        return self.groove_geometry.register_energy_delta(g_params, n_ext, c_ext, c_len)

    def _direct_pocket_energy(
        self,
        mhc: MHCInput,
        register_candidates: list[tuple[int, str, list[float]]],
        mhc_class: str,
        device: torch.device,
    ) -> torch.Tensor | None:
        """Compute unblurred `9 × S` IMGT bilinear contact-energy scalar per register."""
        use_uni = self.config.unified_pocket_bilinear and hasattr(self, "unified_pocket_bilinear")
        if not use_uni and (
            not self.config.direct_pocket_bilinear or not hasattr(self, "direct_pocket_bilinear")
        ):
            return None

        def _one(sub_rc):
            core_ids = torch.tensor(
                [peptide_core_aa_ids(core) for _, core, _ in sub_rc],
                dtype=torch.long,
                device=device,
            )
            pan_one = imgt_pan_class_aa_ids(mhc.groove1, mhc.groove2, mhc_class)
            pan_ids = torch.tensor([pan_one] * len(sub_rc), dtype=torch.long, device=device)
            pfr = torch.tensor(
                [pfr_vals for _, _, pfr_vals in sub_rc], dtype=torch.float32, device=device
            )
            if use_uni:
                return self.unified_pocket_bilinear.forward_task(
                    "affinity",
                    core_ids,
                    pan_ids,
                    pfr,
                    mhc_class,
                    same_chain=mhc_grooves_on_same_chain(mhc, mhc_class),
                )
            return self.direct_pocket_bilinear(core_ids, pan_ids, pfr, mhc_class)

        return self._dispatch_mixed_core_len(register_candidates, _one)

    def _elution_pocket_bilinear_scores(
        self,
        mhc,
        register_candidates,
        mhc_class: str,
        device: torch.device,
    ) -> torch.Tensor | None:
        """Compute unblurred `9 × 46` IMGT elution-residual bilinear score per register."""
        use_uni = self.config.unified_pocket_bilinear and hasattr(self, "unified_pocket_bilinear")
        if not use_uni and (
            not self.config.elution_pocket_bilinear or not hasattr(self, "elution_pocket_bilinear")
        ):
            return None

        def _one(sub_rc):
            core_ids = torch.tensor(
                [peptide_core_aa_ids(core) for _, core, _ in sub_rc],
                dtype=torch.long,
                device=device,
            )
            pan_one = imgt_pan_class_aa_ids(mhc.groove1, mhc.groove2, mhc_class)
            pan_ids = torch.tensor([pan_one] * len(sub_rc), dtype=torch.long, device=device)
            pfr = torch.tensor(
                [pfr_vals for _, _, pfr_vals in sub_rc], dtype=torch.float32, device=device
            )
            if use_uni:
                return self.unified_pocket_bilinear.forward_task(
                    "elution",
                    core_ids,
                    pan_ids,
                    pfr,
                    mhc_class,
                    same_chain=mhc_grooves_on_same_chain(mhc, mhc_class),
                )
            return self.elution_pocket_bilinear(core_ids, pan_ids, pfr, mhc_class)

        return self._dispatch_mixed_core_len(register_candidates, _one)

    def _stability_pocket_bilinear_scores(
        self,
        mhc,
        register_candidates,
        mhc_class: str,
        device: torch.device,
    ) -> torch.Tensor | None:
        """Compute unblurred `9 × 46` IMGT kinetic-stability bilinear score per register."""
        use_uni = self.config.unified_pocket_bilinear and hasattr(self, "unified_pocket_bilinear")
        if not use_uni and (
            not self.config.stability_pocket_bilinear
            or not hasattr(self, "stability_pocket_bilinear")
        ):
            return None

        def _one(sub_rc):
            core_ids = torch.tensor(
                [peptide_core_aa_ids(core) for _, core, _ in sub_rc],
                dtype=torch.long,
                device=device,
            )
            pan_one = imgt_pan_class_aa_ids(mhc.groove1, mhc.groove2, mhc_class)
            pan_ids = torch.tensor([pan_one] * len(sub_rc), dtype=torch.long, device=device)
            pfr = torch.tensor(
                [pfr_vals for _, _, pfr_vals in sub_rc], dtype=torch.float32, device=device
            )
            if use_uni:
                return self.unified_pocket_bilinear.forward_task(
                    "stability",
                    core_ids,
                    pan_ids,
                    pfr,
                    mhc_class,
                    same_chain=mhc_grooves_on_same_chain(mhc, mhc_class),
                )
            return self.stability_pocket_bilinear(core_ids, pan_ids, pfr, mhc_class)

        return self._dispatch_mixed_core_len(register_candidates, _one)

    def _half_life_intrinsic_scores(
        self,
        hidden: torch.Tensor,
        direct_dg: torch.Tensor | None,
        stab_pb: torch.Tensor | None,
        mhc_class: str,
        *,
        detach_pocket: bool = False,
        precomputed_base: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Assay-neutral intrinsic kinetic stability (log10 min on canonical SPA anchor)."""
        scores = (
            precomputed_base
            if precomputed_base is not None
            else self.heads["half_life"](hidden).squeeze(-1)
        )
        if not self.config.stability_pocket_bilinear:
            return scores
        if stab_pb is not None:
            pb_term = stab_pb.detach() if detach_pocket else stab_pb
            scores = scores + pb_term.to(dtype=scores.dtype)
        if (
            direct_dg is not None
            and hasattr(self, "stability_dg_coupling")
            and mhc_class in self.stability_dg_coupling
        ):
            coup = self.stability_dg_coupling[mhc_class]
            if detach_pocket:
                coup = coup.detach()
            # Always detach direct_dg so half_life gradients cannot distort IC50 pocket weights.
            scores = scores + coup.to(dtype=scores.dtype) * direct_dg.detach().to(
                dtype=scores.dtype
            )
        if hasattr(self, "stability_class_offset") and mhc_class in self.stability_class_offset:
            cls_off = self.stability_class_offset[mhc_class]
            if detach_pocket:
                cls_off = cls_off.detach()
            scores = scores + cls_off.to(dtype=scores.dtype)
        return scores

    def _half_life_method_offset(
        self, row: Observation, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor | None:
        """Output-side assay-method offset for half_life (unknown/unknown/unknown = exact 0.0)."""
        if not self.config.stability_pocket_bilinear or not hasattr(
            self, "stability_method_offset"
        ):
            return None
        method = observation_method(row)
        terms = []
        for axis in ASSAY_AXES:
            val = getattr(method, axis, "unknown")
            if val != "unknown":
                key = f"{axis}_{val}"
                if key in self.stability_method_offset:
                    terms.append(self.stability_method_offset[key])
        if not terms:
            return None
        return torch.stack(terms).sum().to(device=device, dtype=dtype)

    def _pocket_scalar_offset(
        self,
        module: IMGTPocketScalarOffset,
        mhc,
        mhc_class: str,
        device: torch.device,
    ) -> torch.Tensor:
        pan_ids = torch.tensor(
            imgt_pan_class_aa_ids(mhc.groove1, mhc.groove2, mhc_class),
            dtype=torch.long,
            device=device,
        )
        return module(pan_ids, mhc_class)

    def _interaction_candidates(
        self, peptide, mhc, register_candidates, states, mhc_class: str = "I"
    ):
        """One residue interaction for either class, before any candidate pooling."""

        def _one(sub_rc):
            queries = torch.stack(
                [
                    0.5 * (states[core] + states[peptide][start : start + len(core)])
                    for start, core, _ in sub_rc
                ]
            )
            if self.config.query_anchor_embedding:
                queries = self._add_query_anchor_embedding(queries, mhc_class)
            groove = self._groove_states(
                mhc.groove1,
                mhc.groove2,
                states,
                mhc_class=mhc_class,
                same_chain=mhc_grooves_on_same_chain(mhc, mhc_class),
            )
            groove = groove.unsqueeze(0).expand(len(queries), -1, -1)
            interaction, _ = self.residue_interaction(queries, groove, groove, need_weights=False)
            out = self.interaction_norm(queries + interaction)
            if self.config.interaction_mode in ("anchor_v2", "anchor_v3"):
                out = self.interaction_ffn_norm(out + self.interaction_ffn(out))
                if self.config.interaction_cooperativity:
                    self_out, _ = self.interaction_self_attn(out, out, out, need_weights=False)
                    out = out + self.interaction_self_gate * self.interaction_self_norm(self_out)
                interaction2, _ = self.residue_interaction_2(
                    out, groove, groove, need_weights=False
                )
                out = self.interaction_norm_2(out + interaction2)
            pooled = self._anchor_readout(out)
            if self.config.imgt_pocket_cross:
                core_ids = torch.tensor(
                    [peptide_core_aa_ids(core) for _, core, _ in sub_rc],
                    dtype=torch.long,
                    device=out.device,
                )
                pan_ids = (
                    torch.tensor(
                        imgt_pan_class_aa_ids(mhc.groove1, mhc.groove2, mhc_class),
                        dtype=torch.long,
                        device=out.device,
                    )
                    .unsqueeze(0)
                    .expand(len(sub_rc), -1)
                )
                pooled = pooled + self.imgt_pocket_cross(out, core_ids, pan_ids, mhc_class)
            return pooled

        return self._dispatch_mixed_core_len(register_candidates, _one)

    def _resolve_tail_probs(
        self,
        row: Observation,
        mhc: MHCInput,
        id_probs_cache: dict[tuple[str, Any], list[float]] | None,
    ) -> tuple[float, ...] | None:
        """Resolve exact `(mhc1_probs, mhc2_probs[, mhc_pairing_probs])` for batched pmhc_fusion."""
        if id_probs_cache is None and self.identity_heads:
            return None
        supplied = row.context.species
        probs_out: list[float] = []
        for role, mhc_sp, groove in (
            ("mhc1", mhc.species1, mhc.groove1),
            ("mhc2", mhc.species2, mhc.groove2),
        ):
            if mhc_sp is not None and role in supplied and supplied[role] != mhc_sp:
                return None
            val = mhc_sp if mhc_sp is not None else supplied.get(role)
            pred = (
                id_probs_cache.get(("mhc_species", groove), ())
                if (id_probs_cache is not None and groove and "mhc_species" in self.identity_heads)
                else ()
            )
            rf = resolve_field(
                self.config.species,
                supplied=val,
                override=row.context.species_overrides.get(role),
                prediction=pred,
                threshold=self.config.identity_threshold,
            )
            probs_out.extend(rf.probabilities)
        if "mhc_pairing" in self.config.auxiliary_context:
            pred_pair = (
                id_probs_cache.get(("mhc_pairing", (mhc.groove1, mhc.groove2)), ())
                if (
                    id_probs_cache is not None
                    and mhc.groove1
                    and mhc.groove2
                    and "mhc_pairing" in self.identity_heads
                )
                else ()
            )
            rf_pair = resolve_field(
                identity_vocabulary(
                    "mhc_pairing", self.config.species, self.config.source_categories
                ),
                supplied=row.context.auxiliary_values.get("mhc_pairing"),
                override=row.context.auxiliary_overrides.get("mhc_pairing"),
                prediction=pred_pair,
                threshold=self.config.identity_threshold,
            )
            probs_out.extend(rf_pair.probabilities)
        return tuple(probs_out)

    def _precompute_flank_cnn(
        self,
        rows: Sequence[Observation],
        target_dev: torch.device,
        target_dtype: torch.dtype,
    ) -> (
        dict[tuple[str, str | None, str | None, bool | None, bool | None, str], torch.Tensor]
        | _LazyPooledMap[tuple[str, str | None, str | None, bool | None, bool | None, str]]
    ):
        """Batch JunctionCleavageCNN.score_tensors once per MHC class across the full batch."""
        if not (self.config.elution_flank_cnn_w12 and hasattr(self, "elution_flank_cnn")):
            return {}
        by_class: dict[
            str,
            dict[tuple[str, str | None, str | None, bool | None, bool | None], None],
        ] = {}
        for row in rows:
            if row.endpoint not in ("elution_observation", "tcell_response"):
                continue
            if row.endpoint == "tcell_response" and not (
                self.config.tcell_staged
                and self.config.tcell_register_aligned_supply
                and self.staged_elution
                and self.has_cellular
            ):
                continue
            classes_here: set[str] = set()
            for mhc in row.mhc:
                mc = mhc.class_override or mhc.mhc_class
                if mc in self.config.mhc_classes:
                    classes_here.add(mc)
                elif not mc:
                    classes_here.update(self.config.mhc_classes)
            if not classes_here:
                continue
            if row.endpoint == "tcell_response":
                j_keys = [(row.peptide, None, None, None, None)]
            else:
                ctx = row.context
                j_keys = [
                    (
                        row.peptide,
                        ctx.source_n,
                        ctx.source_c,
                        ctx.n_terminus,
                        ctx.c_terminus,
                    )
                ]
                if ctx.candidate_junctions:
                    for cj in ctx.candidate_junctions:
                        j_keys.append(
                            (
                                row.peptide,
                                cj.source_n,
                                cj.source_c,
                                cj.n_terminus,
                                cj.c_terminus,
                            )
                        )
            for mc in classes_here:
                cls_map = by_class.setdefault(mc, {})
                for jk in j_keys:
                    cls_map[jk] = None

        flank_chunks: list[torch.Tensor] = []
        flank_key_to_idx: dict[
            tuple[str, str | None, str | None, bool | None, bool | None, str], int
        ] = {}
        f_off = 0
        for mc, key_map in by_class.items():
            keys_list = list(key_map.keys())
            if not keys_list:
                continue
            njs, cjs, jms = [], [], []
            for pep, sn, sc, nt, ct in keys_list:
                nj, cj, jm = encode_junction_windows(pep, sn, sc, nt, ct)
                njs.append(nj)
                cjs.append(cj)
                jms.append(jm)
            nj_t = torch.tensor(njs, dtype=torch.long, device=target_dev)
            cj_t = torch.tensor(cjs, dtype=torch.long, device=target_dev)
            jm_t = torch.tensor(jms, dtype=target_dtype, device=target_dev)
            scores_mc = self.elution_flank_cnn.score_tensors(nj_t, cj_t, jm_t, mc)
            flank_chunks.append(scores_mc)
            for idx_k, (pep, sn, sc, nt, ct) in enumerate(keys_list):
                flank_key_to_idx[(pep, sn, sc, nt, ct, mc)] = f_off + idx_k
            f_off += len(keys_list)
        if not flank_chunks:
            return {}
        flank_all = flank_chunks[0] if len(flank_chunks) == 1 else torch.cat(flank_chunks, dim=0)
        return _LazyPooledMap(flank_all, flank_key_to_idx)

    def _precompute_interactions(
        self,
        rows: Sequence[Observation],
        states: _StatesMap,
        *,
        encoded: _EncodedMap | None = None,
        id_probs_cache: dict[tuple[str, Any], list[float]] | None = None,
        pocket_cache: dict[tuple[str, str, int], torch.Tensor] | None = None,
        batch_caches: dict[str, Any] | None = None,
    ) -> dict[tuple[str, str, str, str], torch.Tensor] | _SpanTensorIndex:
        """Batch known-class residue cross-attentions, IMGT pocket heads, and pMHC MLPs."""
        if not self.has_pmhc:
            return {}
        has_unified_pb = self.config.unified_pocket_bilinear and hasattr(
            self, "unified_pocket_bilinear"
        )
        has_direct_dg = has_unified_pb or (
            self.config.direct_pocket_bilinear and hasattr(self, "direct_pocket_bilinear")
        )
        has_elution_pb = has_unified_pb or (
            self.config.elution_pocket_bilinear and hasattr(self, "elution_pocket_bilinear")
        )
        has_stability_pb = has_unified_pb or (
            self.config.stability_pocket_bilinear and hasattr(self, "stability_pocket_bilinear")
        )
        has_allele_enc = self.config.imgt_pocket_allele_encoder and hasattr(
            self, "imgt_pocket_allele_encoder"
        )
        has_elut_ab_pocket = (
            self.config.elution_mhc_abundance
            and self.config.imgt_allele_assay_offset
            and hasattr(self, "elution_mhc_abundance_pocket")
        )
        has_elut_ab_mlp = self.config.elution_mhc_abundance and hasattr(
            self, "elution_mhc_abundance_mlp"
        )
        has_qb_offset = self.config.imgt_allele_assay_offset and hasattr(
            self, "qual_binding_allele_offset"
        )

        need_elution_pb = False
        need_elut_pmhc_res = False
        need_stability_pb = False
        need_half_life_head = False
        need_elut_ab_pocket = False
        need_elut_ab_mlp = False
        need_qb_offset = False
        need_assay_eps: set[str] = set()
        need_assay_tracks: dict[
            tuple[str, Any], set[tuple[str, str, str, str, tuple[float, ...]]]
        ] = {}
        buckets: dict[
            tuple[int, str], list[tuple[Any, list[tuple[int, str, list[float]]], str, str]]
        ] = {}
        seen: set[tuple[str, str, str, str]] = set()
        mixed_key_plan: dict[
            tuple[str, str, str, str],
            tuple[list[tuple[int, str, list[float]]], str, list[tuple[int, list[int]]]],
        ] = {}
        single_key_cands: dict[tuple[str, str, str, str], list[tuple[int, str, list[float]]]] = {}
        alleles_by_class: dict[str, dict[tuple[str, str], None]] = {}
        all_alleles: dict[tuple[str, str], None] = {}
        hidden_tail_by_key: dict[tuple[str, str, str, str], dict[tuple[float, ...], None]] = {}
        for row in rows:
            if row.endpoint == "identity":
                continue
            route = endpoint_spec(row.endpoint).route
            if route not in ("pmhc", "cellular", "tcr", "tcr_cellular"):
                continue
            if row.endpoint in ("elution_observation", "tcell_response"):
                need_elution_pb = need_elution_pb or has_elution_pb
                need_elut_pmhc_res = need_elut_pmhc_res or (
                    self.config.elution_pmhc_residual and hasattr(self, "elution_pmhc_mlp")
                )
                need_elut_ab_pocket = need_elut_ab_pocket or has_elut_ab_pocket
                need_elut_ab_mlp = need_elut_ab_mlp or has_elut_ab_mlp
                need_stability_pb = need_stability_pb or (
                    has_stability_pb
                    and (self.elution_stability or row.endpoint == "tcell_response")
                )
                if "half_life" in self.heads and (
                    self.elution_stability
                    or (row.endpoint == "tcell_response" and self.config.tcell_staged)
                ):
                    need_half_life_head = True
                aff_ep = self.config.elution_affinity_endpoint or (
                    "ic50"
                    if "ic50" in self.assay_endpoints
                    else (self.assay_endpoints[0] if self.assay_endpoints else None)
                )
                if (
                    aff_ep is not None
                    and aff_ep in self.assay_endpoints
                    and not self.config.pmhc_biophysics_core
                ):
                    need_assay_eps.add(aff_ep)
            elif row.endpoint in KINETIC_ENDPOINTS:
                need_stability_pb = need_stability_pb or has_stability_pb
                if row.endpoint == "half_life" and "half_life" in self.heads:
                    need_half_life_head = True
            elif row.endpoint == "qualitative_binding":
                need_qb_offset = need_qb_offset or has_qb_offset
                if row.endpoint in self.assay_endpoints and not self.config.pmhc_biophysics_core:
                    need_assay_eps.add(row.endpoint)
            elif row.endpoint in self.assay_endpoints and not self.config.pmhc_biophysics_core:
                need_assay_eps.add(row.endpoint)
            fast_track_sel = (
                self.assay_selection(row)
                if (
                    batch_caches is not None
                    and encoded is not None
                    and not self.config.pmhc_biophysics_core
                    and getattr(self, "_fast_train_diagnostics", False)
                    and row.endpoint in self.assay_endpoints
                    and self.config.assay_head_mode in ("nonlinear", "monotone_scalar")
                )
                else None
            )
            for mhc in row.mhc:
                mhc_class = mhc.class_override or mhc.mhc_class
                if mhc_class not in self.config.mhc_classes:
                    continue
                if (
                    self.config.groove_topology_embedding
                    and mhc.grooves_on_same_chain is not None
                    and bool(mhc.grooves_on_same_chain) != (mhc_class == "I")
                ):
                    # Explicit non-default topology override (e.g. engineered single-chain Class II)
                    # routes cleanly through the exact single-row path without cache collisions.
                    continue
                alleles_by_class.setdefault(mhc_class, {})[(mhc.groove1, mhc.groove2)] = None
                all_alleles[(mhc.groove1, mhc.groove2)] = None
                key = (row.peptide, mhc.groove1, mhc.groove2, mhc_class)
                if encoded is not None and batch_caches is not None:
                    tp = self._resolve_tail_probs(row, mhc, id_probs_cache)
                    if tp is not None:
                        hidden_tail_by_key.setdefault(key, {})[tp] = None
                        if fast_track_sel is not None:
                            need_assay_tracks.setdefault((row.endpoint, fast_track_sel), set()).add(
                                (row.peptide, mhc.groove1, mhc.groove2, mhc_class, tp)
                            )
                if key in seen:
                    continue
                seen.add(key)
                reg_cands = self._register_candidates(row.peptide, mhc_class)
                if not reg_cands:
                    continue
                if (
                    self.config.unified_groove_geometry
                    and len({len(c) for _, c, _ in reg_cands}) > 1
                ):
                    by_clen: dict[int, list[tuple[int, Any]]] = {}
                    for r_pos, rc_item in enumerate(reg_cands):
                        by_clen.setdefault(len(rc_item[1]), []).append((r_pos, rc_item))
                    mixed_key_plan[key] = (
                        reg_cands,
                        mhc_class,
                        [(ql_s, [p for p, _ in sub_l]) for ql_s, sub_l in by_clen.items()],
                    )
                    for ql_s, sub_l in by_clen.items():
                        buckets.setdefault((ql_s, mhc_class), []).append(
                            ((key, ql_s), [rc_i for _, rc_i in sub_l], mhc.groove1, mhc.groove2)
                        )
                else:
                    q_len = len(reg_cands[0][1])
                    if self.config.unified_groove_geometry:
                        single_key_cands[key] = reg_cands
                    buckets.setdefault((q_len, mhc_class), []).append(
                        (key, reg_cands, mhc.groove1, mhc.groove2)
                    )

        first_state = (
            states.bucket_states[0]
            if isinstance(states, _LazyStatesMap)
            else next(iter(states.values()), None)
        )
        target_dev = first_state.device if first_state is not None else self.device
        target_dtype = first_state.dtype if first_state is not None else torch.float32

        if batch_caches is not None:
            flank_cache = self._precompute_flank_cnn(rows, target_dev, target_dtype)
            if flank_cache:
                batch_caches["flank_cnn"] = flank_cache

        if batch_caches is not None and encoded is not None and need_elut_ab_mlp and all_alleles:
            ab_mlp_cache = batch_caches.setdefault("elut_ab_mlp", {})
            al_list = list(all_alleles.keys())
            if isinstance(encoded, _LazyPooledMap):
                al_pairs = torch.cat(
                    [
                        encoded.gather([g1 for g1, _ in al_list]),
                        encoded.gather([g2 for _, g2 in al_list]),
                    ],
                    dim=-1,
                )
            else:
                al_pairs = torch.cat(
                    [
                        torch.stack([encoded[g1] for g1, _ in al_list], dim=0),
                        torch.stack([encoded[g2] for _, g2 in al_list], dim=0),
                    ],
                    dim=-1,
                )
            ab_mlp_out = self.elution_mhc_abundance_mlp(al_pairs).squeeze(-1).unbind(0)
            for idx_a, (g1, g2) in enumerate(al_list):
                ab_mlp_cache[(g1, g2)] = ab_mlp_out[idx_a]

        if (
            batch_caches is not None
            and encoded is not None
            and self.config.unified_groove_geometry
            and hasattr(self, "groove_geometry")
            and alleles_by_class
        ):
            gg_cache = batch_caches.setdefault("groove_geom", {})
            gg_keys: list[tuple[str, str, int]] = []
            seen_gg: set[tuple[str, str, int]] = set()
            for mc_g, al_map_g in alleles_by_class.items():
                sc_i = 1 if mc_g == "I" else 0
                for g1_g, g2_g in al_map_g:
                    gk = (g1_g, g2_g, sc_i)
                    if gk not in seen_gg:
                        seen_gg.add(gk)
                        gg_keys.append(gk)
            if gg_keys:
                if isinstance(encoded, _LazyPooledMap):
                    gg_g1 = encoded.gather([k[0] for k in gg_keys])
                    gg_g2 = encoded.gather([k[1] for k in gg_keys])
                else:
                    gg_g1 = torch.stack([encoded[k[0]] for k in gg_keys], dim=0)
                    gg_g2 = torch.stack([encoded[k[1]] for k in gg_keys], dim=0)
                gg_sc = gg_g1.new_tensor([[float(k[2])] for k in gg_keys])
                gg_out = self.groove_geometry.predict_allele_params(gg_g1, gg_g2, gg_sc)
                gg_unbind = {pk: pv.unbind(0) for pk, pv in gg_out.items()}
                for idx_g, gk in enumerate(gg_keys):
                    gg_cache[gk] = {pk: gg_unbind[pk][idx_g] for pk in gg_unbind}

        pan_id_memo: dict[tuple[str, str, str], tuple[int, ...]] = {}
        if batch_caches is not None and (has_allele_enc or need_elut_ab_pocket or need_qb_offset):
            allele_enc_cache = batch_caches.setdefault("allele_enc", {})
            elut_ab_cache = batch_caches.setdefault("elut_ab_pocket", {})
            qb_off_cache = batch_caches.setdefault("qb_offset", {})
            for mhc_class, allele_map in alleles_by_class.items():
                allele_keys = list(allele_map.keys())
                if not allele_keys:
                    continue
                pan_rows = []
                for g1, g2 in allele_keys:
                    t_ids = imgt_pan_class_aa_ids(g1, g2, mhc_class)
                    pan_id_memo[(g1, g2, mhc_class)] = t_ids
                    pan_rows.append(t_ids)
                pan_batch = torch.tensor(pan_rows, dtype=torch.long, device=target_dev)
                if has_allele_enc:
                    enc_out = self.imgt_pocket_allele_encoder(pan_batch, mhc_class).unbind(0)
                    for idx_a, (g1, g2) in enumerate(allele_keys):
                        allele_enc_cache[(g1, g2, mhc_class)] = enc_out[idx_a]
                if need_elut_ab_pocket:
                    ab_out = self.elution_mhc_abundance_pocket(pan_batch, mhc_class).unbind(0)
                    for idx_a, (g1, g2) in enumerate(allele_keys):
                        elut_ab_cache[(g1, g2, mhc_class)] = ab_out[idx_a]
                if need_qb_offset:
                    qb_out = self.qual_binding_allele_offset(pan_batch, mhc_class).unbind(0)
                    for idx_a, (g1, g2) in enumerate(allele_keys):
                        qb_off_cache[(g1, g2, mhc_class)] = qb_out[idx_a]

        need_any_pocket_pair = self.config.imgt_pocket_cross or (
            batch_caches is not None and (has_direct_dg or need_elution_pb or need_stability_pb)
        )
        need_pfr_batch = batch_caches is not None and (
            has_direct_dg or need_elution_pb or need_stability_pb
        )
        direct_dg_cache = (
            batch_caches.setdefault("direct_dg", _SpanTensorIndex())
            if batch_caches is not None
            else None
        )
        elution_pb_cache = (
            batch_caches.setdefault("elution_pb", _SpanTensorIndex())
            if batch_caches is not None
            else None
        )
        stability_pb_cache = (
            batch_caches.setdefault("stability_pb", _SpanTensorIndex())
            if batch_caches is not None
            else None
        )
        pmhc_hidden_cache = (
            batch_caches.setdefault("pmhc_hidden", _SpanTensorIndex())
            if (batch_caches is not None and encoded is not None)
            else None
        )
        assay_score_cache = (
            batch_caches.setdefault("assay_score", _SpanTensorIndex())
            if (batch_caches is not None and encoded is not None and need_assay_eps)
            else None
        )
        elut_pmhc_res_cache = (
            batch_caches.setdefault("elut_pmhc_res", _SpanTensorIndex())
            if (batch_caches is not None and encoded is not None and need_elut_pmhc_res)
            else None
        )
        hl_head_cache = (
            batch_caches.setdefault("hl_head", _SpanTensorIndex())
            if (batch_caches is not None and encoded is not None and need_half_life_head)
            else None
        )
        allele_enc_cache_ref = batch_caches.get("allele_enc") if batch_caches is not None else None

        cache = _SpanTensorIndex()
        groove_cache: dict[tuple[str, str, str], torch.Tensor] = {}
        all_bucket_allele_keys: list[tuple[str, str, str]] = []
        seen_gk: set[tuple[str, str, str]] = set()
        for (_, mhc_class), items in buckets.items():
            for _key, _reg_cands, g1, g2 in items:
                gk = (g1, g2, mhc_class)
                if gk not in seen_gk:
                    seen_gk.add(gk)
                    all_bucket_allele_keys.append(gk)
        self._batch_groove_states_and_pockets(
            all_bucket_allele_keys, states, groove_cache, pocket_cache
        )

        all_pooled_chunks: list[torch.Tensor] = []
        all_pooled_spans: list[tuple[tuple[str, str, str, str], int, int]] = []
        all_cls_is_ii: list[int] = []
        all_unique_peps: dict[tuple[str, str], list] = {}
        global_pooled_off = 0

        for (q_len_b, mhc_class), items in buckets.items():
            spans = []
            core_id_rows, pfr_rows = [], []
            bucket_allele_to_idx: dict[tuple[str, str, str], int] = {}
            bucket_grooves: list[torch.Tensor] = []
            bucket_pan_id_rows: list[tuple[int, ...]] = []
            allele_idx_rows: list[int] = []
            by_allele_pos: dict[int, list[int]] = {}
            pep_core_ids_memo: dict[tuple[str, int, int, int], list[tuple[int, ...]]] = {}
            pep_pfr_memo: dict[tuple[str, int, int, int], list[list[float]]] = {}
            # Collect unique peptides in this bucket first so we can gather ALL cores in ONE op!
            uniq_pep_order: list[tuple[str, list[tuple[int, str, list[float]]]]] = []
            pep_to_uniq_idx: dict[tuple[str, int, int, int], int] = {}
            item_pep_uniq_idx: list[int] = []
            offset = 0
            for key, reg_cands, g1, g2 in items:
                g_key = (g1, g2, mhc_class)
                al_i = bucket_allele_to_idx.get(g_key)
                if al_i is None:
                    al_i = len(bucket_grooves)
                    bucket_allele_to_idx[g_key] = al_i
                    bucket_grooves.append(groove_cache[g_key])
                    if need_any_pocket_pair:
                        pan_ids_tuple = pan_id_memo.get(g_key)
                        if pan_ids_tuple is None:
                            pan_ids_tuple = imgt_pan_class_aa_ids(g1, g2, mhc_class)
                            pan_id_memo[g_key] = pan_ids_tuple
                        bucket_pan_id_rows.append(pan_ids_tuple)
                pep: str = key[0] if isinstance(key[0], str) else key[0][0]
                if pmhc_hidden_cache is not None and self.config.pmhc_pfr_conditioning:
                    if isinstance(key[0], str):
                        all_unique_peps.setdefault((pep, mhc_class), reg_cands)
                n_rc = len(reg_cands)
                al_positions = by_allele_pos.setdefault(al_i, [])
                al_positions.extend(range(offset, offset + n_rc))
                allele_idx_rows.extend([al_i] * n_rc)
                pu_key = (pep, len(reg_cands), reg_cands[0][0], len(reg_cands[0][1]))
                pu_i = pep_to_uniq_idx.get(pu_key)
                if pu_i is None:
                    pu_i = len(uniq_pep_order)
                    pep_to_uniq_idx[pu_key] = pu_i
                    uniq_pep_order.append((pep, reg_cands))
                    if need_any_pocket_pair:
                        pep_core_ids_memo[pu_key] = [
                            peptide_core_aa_ids(core) for _, core, _ in reg_cands
                        ]
                    if need_pfr_batch:
                        pep_pfr_memo[pu_key] = [pfr_vals for _, _, pfr_vals in reg_cands]
                item_pep_uniq_idx.append(pu_i)
                if need_any_pocket_pair:
                    core_id_rows.extend(pep_core_ids_memo[pu_key])
                if need_pfr_batch:
                    pfr_rows.extend(pep_pfr_memo[pu_key])
                spans.append((key, offset, offset + n_rc))
                offset += n_rc

            # Build unique-peptide query tensor in 1 batched core gather (eliminates ~182 stacks!)
            all_identity_single = all(
                len(rc) == 1 and rc[0][0] == 0 and rc[0][1] == pep for pep, rc in uniq_pep_order
            )
            if isinstance(states, _LazyStatesMap) and all_identity_single:
                uniq_q_all = states.gather_fixed_len([pep for pep, _ in uniq_pep_order], q_len_b)
                if len(item_pep_uniq_idx) == len(uniq_pep_order) and item_pep_uniq_idx == list(
                    range(len(uniq_pep_order))
                ):
                    queries = uniq_q_all
                else:
                    queries = uniq_q_all.index_select(
                        0, torch.tensor(item_pep_uniq_idx, dtype=torch.long, device=target_dev)
                    )
            else:
                uniq_core_names: list[str] = []
                pep_slice_chunks: list[torch.Tensor] = []
                uniq_pep_spans: list[tuple[int, int]] = []
                u_off = 0
                for pep, reg_cands in uniq_pep_order:
                    n_rc = len(reg_cands)
                    for _, core, _ in reg_cands:
                        uniq_core_names.append(core)
                    pep_states = states[pep]
                    if n_rc == 1:
                        start0, core0, _ = reg_cands[0]
                        pep_slice = (
                            pep_states
                            if (start0 == 0 and len(core0) == len(pep))
                            else pep_states[start0 : start0 + len(core0)]
                        )
                        pep_slice_chunks.append(pep_slice.unsqueeze(0))
                    elif (
                        reg_cands[0][0] == 0
                        and reg_cands[-1][0] == n_rc - 1
                        and n_rc == len(pep) - q_len_b + 1
                        and all(len(c) == q_len_b for _, c, _ in reg_cands)
                    ):
                        pep_slice_chunks.append(pep_states.unfold(0, q_len_b, 1).transpose(1, 2))
                    else:
                        pep_slice_chunks.append(
                            torch.stack(
                                [
                                    pep_states[start : start + len(core)]
                                    for start, core, _ in reg_cands
                                ],
                                dim=0,
                            )
                        )
                    uniq_pep_spans.append((u_off, u_off + n_rc))
                    u_off += n_rc
                if isinstance(states, _LazyStatesMap):
                    all_cores_t = states.gather_fixed_len(uniq_core_names, q_len_b)
                else:
                    all_cores_t = torch.stack([states[c] for c in uniq_core_names], dim=0)
                all_peps_t = (
                    pep_slice_chunks[0]
                    if len(pep_slice_chunks) == 1
                    else torch.cat(pep_slice_chunks, dim=0)
                )
                uniq_q_all = 0.5 * (all_cores_t + all_peps_t)
                q_gather_idxs: list[int] = []
                q_contig = True
                q_exp = 0
                for pu_i in item_pep_uniq_idx:
                    us, ue = uniq_pep_spans[pu_i]
                    if q_contig and us != q_exp:
                        q_contig = False
                    q_exp = ue
                    q_gather_idxs.extend(range(us, ue))
                if q_contig and q_exp == uniq_q_all.size(0):
                    queries = uniq_q_all
                else:
                    queries = uniq_q_all.index_select(
                        0, torch.tensor(q_gather_idxs, dtype=torch.long, device=target_dev)
                    )
            if self.config.query_anchor_embedding:
                queries = self._add_query_anchor_embedding(queries, mhc_class)
            allele_idx_t = torch.tensor(allele_idx_rows, dtype=torch.long, device=queries.device)
            allele_groups = None
            # Precompute padded grooves ONCE per bucket (reused by both cross-attention layers)
            g_lens_b = [g.size(0) for g in bucket_grooves]
            max_g_b = max(g_lens_b)
            same_g_len_b = min(g_lens_b) == max_g_b
            g_pad_b = (
                torch.stack(bucket_grooves, dim=0)
                if same_g_len_b
                else nn.utils.rnn.pad_sequence(bucket_grooves, batch_first=True)
            )
            g_lens_t_b = (
                None
                if same_g_len_b
                else torch.tensor(g_lens_b, device=queries.device, dtype=torch.long)
            )
            pos_g_b = (
                None if same_g_len_b else torch.arange(max_g_b, device=queries.device).unsqueeze(0)
            )
            core_ids_t = None
            unique_pan_ids_t = None
            if need_any_pocket_pair:
                core_ids_t = torch.tensor(core_id_rows, dtype=torch.long, device=queries.device)
                unique_pan_ids_t = torch.tensor(
                    bucket_pan_id_rows, dtype=torch.long, device=queries.device
                )

            def _run_interaction_bucket(
                q_in: torch.Tensor,
                g_in: torch.Tensor,
                _bucket_grooves: list[torch.Tensor] = bucket_grooves,
                _same_g: bool = same_g_len_b,
                _g_lens: torch.Tensor | None = g_lens_t_b,
                _pos_g: torch.Tensor | None = pos_g_b,
                _allele_idx: torch.Tensor = allele_idx_t,
                _allele_groups: list[tuple[int, torch.Tensor]] | None = allele_groups,
                _core_ids: torch.Tensor | None = core_ids_t,
                _unique_pan: torch.Tensor | None = unique_pan_ids_t,
                _mhc_cls: str = mhc_class,
            ) -> torch.Tensor:
                p_g = (g_in, _same_g, _g_lens, _pos_g)
                inter = self._batched_cross_attention(
                    self.residue_interaction,
                    q_in,
                    _bucket_grooves,
                    _allele_idx,
                    _allele_groups,
                    precomputed_grooves=p_g,
                )
                h_out = self.interaction_norm(q_in + inter)
                if self.config.interaction_mode in ("anchor_v2", "anchor_v3"):
                    h_out = self.interaction_ffn_norm(h_out + self.interaction_ffn(h_out))
                    if self.config.interaction_cooperativity:
                        if h_out.size(0) > 8192:
                            s_out = torch.cat(
                                [
                                    self.interaction_self_attn(
                                        h_out[s : s + 8192],
                                        h_out[s : s + 8192],
                                        h_out[s : s + 8192],
                                        need_weights=False,
                                    )[0]
                                    for s in range(0, h_out.size(0), 8192)
                                ],
                                dim=0,
                            )
                        else:
                            s_out, _ = self.interaction_self_attn(
                                h_out, h_out, h_out, need_weights=False
                            )
                        h_out = h_out + self.interaction_self_gate * self.interaction_self_norm(
                            s_out
                        )
                    inter2 = self._batched_cross_attention(
                        self.residue_interaction_2,
                        h_out,
                        _bucket_grooves,
                        _allele_idx,
                        _allele_groups,
                        precomputed_grooves=p_g,
                    )
                    h_out = self.interaction_norm_2(h_out + inter2)
                p_out = self._anchor_readout(h_out)
                if self.config.imgt_pocket_cross:
                    p_out = p_out + self.imgt_pocket_cross(
                        h_out,
                        _core_ids,
                        None,
                        _mhc_cls,
                        unique_pan_groove_ids=_unique_pan,
                        allele_indices=_allele_idx,
                        allele_groups=_allele_groups,
                    )
                return p_out

            if (
                self._gradient_checkpointing
                and self.training
                and torch.is_grad_enabled()
                and (queries.requires_grad or g_pad_b.requires_grad)
            ):
                from torch.utils.checkpoint import checkpoint as _ckpt

                pooled = _ckpt(_run_interaction_bucket, queries, g_pad_b, use_reentrant=False)
            else:
                pooled = _run_interaction_bucket(queries, g_pad_b)
            pfr_t = (
                torch.tensor(pfr_rows, dtype=torch.float32, device=pooled.device)
                if need_pfr_batch
                else None
            )
            if has_unified_pb:
                need_aff = direct_dg_cache is not None and has_direct_dg
                need_elut = elution_pb_cache is not None and need_elution_pb
                need_stab = stability_pb_cache is not None and need_stability_pb
                if need_aff or need_elut or need_stab:
                    assert core_ids_t is not None and pfr_t is not None
                    direct_dg_all, elution_pb_all, stability_pb_all = (
                        self.unified_pocket_bilinear.forward_all(
                            core_ids_t,
                            None,
                            pfr_t,
                            mhc_class,
                            need_affinity=need_aff,
                            need_elution=need_elut,
                            need_stability=need_stab,
                            unique_pan_groove_ids=unique_pan_ids_t,
                            allele_indices=allele_idx_t,
                        )
                    )
                else:
                    direct_dg_all = elution_pb_all = stability_pb_all = None
            else:
                direct_dg_all = (
                    self.direct_pocket_bilinear(
                        core_ids_t,
                        None,
                        pfr_t,
                        mhc_class,
                        unique_pan_groove_ids=unique_pan_ids_t,
                        allele_indices=allele_idx_t,
                        allele_groups=allele_groups,
                    )
                    if (direct_dg_cache is not None and has_direct_dg)
                    else None
                )
                elution_pb_all = (
                    self.elution_pocket_bilinear(
                        core_ids_t,
                        None,
                        pfr_t,
                        mhc_class,
                        unique_pan_groove_ids=unique_pan_ids_t,
                        allele_indices=allele_idx_t,
                        allele_groups=allele_groups,
                    )
                    if (elution_pb_cache is not None and need_elution_pb)
                    else None
                )
                stability_pb_all = (
                    self.stability_pocket_bilinear(
                        core_ids_t,
                        None,
                        pfr_t,
                        mhc_class,
                        unique_pan_groove_ids=unique_pan_ids_t,
                        allele_indices=allele_idx_t,
                        allele_groups=allele_groups,
                    )
                    if (stability_pb_cache is not None and need_stability_pb)
                    else None
                )
            cache.add_bucket(pooled, spans)
            if direct_dg_all is not None and direct_dg_cache is not None:
                direct_dg_cache.add_bucket(direct_dg_all, spans)
            if elution_pb_all is not None and elution_pb_cache is not None:
                elution_pb_cache.add_bucket(elution_pb_all, spans)
            if stability_pb_all is not None and stability_pb_cache is not None:
                stability_pb_cache.add_bucket(stability_pb_all, spans)

            if pmhc_hidden_cache is not None and spans:
                all_pooled_chunks.append(pooled)
                for key_s, s_i, e_i in spans:
                    all_pooled_spans.append(
                        (key_s, global_pooled_off + s_i, global_pooled_off + e_i)
                    )
                all_cls_is_ii.extend([1 if mhc_class == "II" else 0] * pooled.size(0))
                global_pooled_off += pooled.size(0)

        # Re-assemble mixed-core-length unified register candidates into exact register order
        # and add per-allele GrooveGeometry ΔG penalties onto `direct_dg_cache`!
        if self.config.unified_groove_geometry and hasattr(self, "groove_geometry"):
            if mixed_key_plan:
                reassem_pooled_chunks: list[torch.Tensor] = []
                reassem_pooled_spans: list[tuple[tuple[str, str, str, str], int, int]] = []
                reassem_cls_is_ii: list[int] = []
                reassem_off = 0
                if pmhc_hidden_cache is not None and encoded is not None and all_pooled_spans:
                    raw_pooled_cat = (
                        all_pooled_chunks[0]
                        if len(all_pooled_chunks) == 1
                        else torch.cat(all_pooled_chunks, dim=0)
                    )
                else:
                    raw_pooled_cat = None

                for ks, si, ei in all_pooled_spans:
                    if isinstance(ks[0], str):
                        assert raw_pooled_cat is not None
                        sl = raw_pooled_cat[si:ei]
                        reassem_pooled_chunks.append(sl)
                        reassem_pooled_spans.append((ks, reassem_off, reassem_off + sl.size(0)))
                        reassem_cls_is_ii.extend([1 if ks[3] == "II" else 0] * sl.size(0))
                        reassem_off += sl.size(0)

                def _reassemble_index(span_idx: _SpanTensorIndex | None, k_full, sub_plan, n_tot):
                    if span_idx is None:
                        return None
                    parts = []
                    for ql_s, orig_idxs in sub_plan:
                        sk = (k_full, ql_s)
                        if sk not in span_idx:
                            return None
                        parts.append((orig_idxs, span_idx[sk]))
                    if not parts:
                        return None
                    out_t = parts[0][1].new_empty((n_tot, *parts[0][1].shape[1:]))
                    for orig_idxs, tens in parts:
                        out_t[torch.tensor(orig_idxs, dtype=torch.long, device=tens.device)] = tens
                    span_idx.add_bucket(out_t, [(k_full, 0, n_tot)])
                    return out_t

                for k_full, (full_rc, mc_full, sub_plan) in mixed_key_plan.items():
                    n_tot = len(full_rc)
                    if pmhc_hidden_cache is not None and self.config.pmhc_pfr_conditioning:
                        all_unique_peps.setdefault((k_full[0], mc_full), full_rc)
                    pooled_full = _reassemble_index(cache, k_full, sub_plan, n_tot)
                    _reassemble_index(direct_dg_cache, k_full, sub_plan, n_tot)
                    _reassemble_index(elution_pb_cache, k_full, sub_plan, n_tot)
                    _reassemble_index(stability_pb_cache, k_full, sub_plan, n_tot)
                    if pmhc_hidden_cache is not None and pooled_full is not None:
                        reassem_pooled_chunks.append(pooled_full)
                        reassem_pooled_spans.append((k_full, reassem_off, reassem_off + n_tot))
                        reassem_cls_is_ii.extend([1 if mc_full == "II" else 0] * n_tot)
                        reassem_off += n_tot
                if pmhc_hidden_cache is not None:
                    all_pooled_chunks = reassem_pooled_chunks
                    all_pooled_spans = reassem_pooled_spans
                    all_cls_is_ii = reassem_cls_is_ii
                    global_pooled_off = reassem_off

            gg_cache_ref = batch_caches.get("groove_geom") if batch_caches is not None else None
            if direct_dg_cache is not None and gg_cache_ref:
                all_cands_by_key: dict[tuple[str, str, str, str], list] = {
                    **single_key_cands,
                    **{k: v[0] for k, v in mixed_key_plan.items()},
                }
                dg_new_chunks: list[torch.Tensor] = []
                dg_new_spans: list[tuple[tuple[str, str, str, str], int, int]] = []
                dg_off = 0
                for k_full, full_rc in all_cands_by_key.items():
                    if k_full not in direct_dg_cache:
                        continue
                    pep_k, g1_k, g2_k, mc_k = k_full
                    g_params_k = gg_cache_ref.get((g1_k, g2_k, 1 if mc_k == "I" else 0))
                    if g_params_k is None:
                        continue
                    base_dg = direct_dg_cache[k_full]
                    dg_geom = self._groove_geom_dg(
                        pep_k, full_rc, g_params_k, base_dg.device, base_dg.dtype
                    )
                    upd = base_dg + dg_geom
                    dg_new_chunks.append(upd)
                    dg_new_spans.append((k_full, dg_off, dg_off + upd.size(0)))
                    dg_off += upd.size(0)
                if dg_new_chunks:
                    dg_cat = (
                        dg_new_chunks[0]
                        if len(dg_new_chunks) == 1
                        else torch.cat(dg_new_chunks, dim=0)
                    )
                    direct_dg_cache.add_bucket(dg_cat, dg_new_spans)

        # Single merged post-interaction pass across ALL (q_len, mhc_class) buckets:
        # runs pmhc_pfr_mlp, pmhc_fusion, pmhc_refine, assay_layer, elution_pmhc_mlp,
        # and half_life ONCE as big Tensor Core GEMMs instead of 10-14 tiny per-q_len passes!
        if pmhc_hidden_cache is not None and encoded is not None and all_pooled_spans:
            pooled_global = (
                all_pooled_chunks[0]
                if len(all_pooled_chunks) == 1
                else torch.cat(all_pooled_chunks, dim=0)
            )
            pfr_out_all = None
            pfr_pep_offset: dict[tuple[str, str], int] = {}
            if self.config.pmhc_pfr_conditioning and all_unique_peps:
                d_m = self.config.d_model
                dev_p, dt_p = target_dev, target_dtype
                buf_parts: list[torch.Tensor] = [torch.zeros((1, d_m), device=dev_p, dtype=dt_p)]
                buf_off = 1
                pep_buf_off: dict[str, int] = {}
                n_idx_0, n_idx_1, n_idx_2 = [], [], []
                c_idx_0, c_idx_1, c_idx_2 = [], [], []
                geom_and_cnt_rows = []
                p_off = 0
                for (pep, mc_p), rc in all_unique_peps.items():
                    pfr_pep_offset[(pep, mc_p)] = p_off
                    p_len = len(pep)
                    b_off_p = pep_buf_off.get(pep)
                    if b_off_p is None:
                        b_off_p = buf_off
                        pep_buf_off[pep] = b_off_p
                        buf_parts.append(states[pep])
                        buf_off += p_len
                    len_sc = (p_len - 9.0) / 4.0
                    for start, core, pfr in rc:
                        c_len_p = len(core)
                        end_p = start + c_len_p
                        n_idx_0.append(b_off_p + start - 3 if start >= 3 else 0)
                        n_idx_1.append(b_off_p + start - 2 if start >= 2 else 0)
                        n_idx_2.append(b_off_p + start - 1 if start >= 1 else 0)
                        c_idx_0.append(b_off_p + end_p if end_p < p_len else 0)
                        c_idx_1.append(b_off_p + end_p + 1 if end_p + 1 < p_len else 0)
                        c_idx_2.append(b_off_p + end_p + 2 if end_p + 2 < p_len else 0)
                        geom_and_cnt_rows.append(
                            [
                                pfr[0],
                                pfr[1],
                                pfr[2],
                                float(start > 0),
                                float(end_p < p_len),
                                len_sc,
                                1.0 / float(max(1, min(3, start))),
                                1.0 / float(max(1, min(3, p_len - end_p))),
                            ]
                        )
                    p_off += len(rc)
                flat_buf = torch.cat(buf_parts, dim=0)
                nc_idx_mat = torch.tensor(
                    [n_idx_0, n_idx_1, n_idx_2, c_idx_0, c_idx_1, c_idx_2],
                    dtype=torch.long,
                    device=dev_p,
                )
                gc_mat = torch.tensor(geom_and_cnt_rows, dtype=dt_p, device=dev_p)
                pfr_n_all = (
                    flat_buf.index_select(0, nc_idx_mat[0])
                    + flat_buf.index_select(0, nc_idx_mat[1])
                    + flat_buf.index_select(0, nc_idx_mat[2])
                ) * gc_mat[:, 6:7]
                pfr_c_all = (
                    flat_buf.index_select(0, nc_idx_mat[3])
                    + flat_buf.index_select(0, nc_idx_mat[4])
                    + flat_buf.index_select(0, nc_idx_mat[5])
                ) * gc_mat[:, 7:8]
                if not self.config.unified_groove_geometry:
                    pfr_out_all = self.pmhc_pfr_mlp(
                        torch.cat([pfr_n_all, pfr_c_all, gc_mat[:, :6]], dim=-1)
                    )
                else:
                    pfr_out_all = None
            else:
                pfr_n_all = pfr_c_all = gc_mat = None

            h_spans: list[tuple[tuple[str, str, str, str, tuple[float, ...]], int, int]] = []
            h_span_map: dict[tuple[str, str, str, str, tuple[float, ...]], tuple[int, int]] = {}
            tail_to_idx: dict[tuple[str, str, tuple[float, ...]], int] = {}
            tail_g1_names: list[str] = []
            tail_g2_names: list[str] = []
            tail_tp_rows: list[tuple[float, ...]] = []
            pock_to_idx: dict[tuple[str, str, int], int] = {}
            pock_vecs: list[torch.Tensor] = []
            al_to_idx: dict[tuple[str, str, str], int] = {}
            al_vecs: list[torch.Tensor] = []

            reg_to_pooled_idx: list[int] = []
            reg_to_tail_idx: list[int] = []
            reg_to_pfr_idx: list[int] = []
            reg_to_pock_idx: list[int] = []
            reg_to_al_idx: list[int] = []
            h_cls_is_ii: list[int] = []
            all_have_pfr = (pfr_out_all is not None) or (
                self.config.unified_groove_geometry and pfr_n_all is not None
            )
            gg_cache_post = batch_caches.get("groove_geom") if batch_caches is not None else None
            gg_to_idx: dict[tuple[str, str, int], int] = {}
            gg_open_n_list: list[torch.Tensor] = []
            gg_open_c_list: list[torch.Tensor] = []
            reg_to_gg_idx: list[int] = []
            all_have_gg = bool(self.config.unified_groove_geometry and gg_cache_post is not None)
            all_have_pock = self.config.groove_pocket_pool and pocket_cache is not None
            all_have_al = has_allele_enc and allele_enc_cache_ref is not None
            exact_1to1_pooled = True
            h_off = 0
            for key, start_i, end_i in all_pooled_spans:
                tp_map = hidden_tail_by_key.get(key)
                if not tp_map:
                    exact_1to1_pooled = False
                    continue
                if len(tp_map) != 1 or start_i != h_off:
                    exact_1to1_pooled = False
                pep, g1, g2, mc = key
                n_reg = end_i - start_i
                is_ii_v = 1 if mc == "II" else 0
                pfr_off = pfr_pep_offset.get((pep, mc)) if all_have_pfr else None
                if pfr_off is None:
                    all_have_pfr = False
                pock_i = None
                if all_have_pock and pocket_cache is not None:
                    pk = (g1, g2, 1 if mc == "I" else 0)
                    pv = pocket_cache.get(pk)
                    if pv is None:
                        all_have_pock = False
                    else:
                        pock_i = pock_to_idx.get(pk)
                        if pock_i is None:
                            pock_i = len(pock_vecs)
                            pock_to_idx[pk] = pock_i
                            pock_vecs.append(pv)
                al_i = None
                if all_have_al and allele_enc_cache_ref is not None:
                    ak = (g1, g2, mc)
                    av = allele_enc_cache_ref.get(ak)
                    if av is None:
                        all_have_al = False
                    else:
                        al_i = al_to_idx.get(ak)
                        if al_i is None:
                            al_i = len(al_vecs)
                            al_to_idx[ak] = al_i
                            al_vecs.append(av)
                for tp in tp_map:
                    tt_key = (g1, g2, tp)
                    ti = tail_to_idx.get(tt_key)
                    if ti is None:
                        ti = len(tail_g1_names)
                        tail_to_idx[tt_key] = ti
                        tail_g1_names.append(g1)
                        tail_g2_names.append(g2)
                        tail_tp_rows.append(tp)
                    if not exact_1to1_pooled:
                        reg_to_pooled_idx.extend(range(start_i, end_i))
                    reg_to_tail_idx.extend([ti] * n_reg)
                    if all_have_pfr and pfr_off is not None:
                        reg_to_pfr_idx.extend(range(pfr_off, pfr_off + n_reg))
                    if all_have_gg and gg_cache_post is not None:
                        gg_k = (g1, g2, 1 if mc == "I" else 0)
                        gg_i = gg_to_idx.get(gg_k)
                        if gg_i is None:
                            gp = gg_cache_post.get(gg_k)
                            if gp is None:
                                all_have_gg = False
                            else:
                                gg_i = len(gg_open_n_list)
                                gg_to_idx[gg_k] = gg_i
                                gg_open_n_list.append(gp["open_n"])
                                gg_open_c_list.append(gp["open_c"])
                        if all_have_gg and gg_i is not None:
                            reg_to_gg_idx.extend([gg_i] * n_reg)
                    if all_have_pock and pock_i is not None:
                        reg_to_pock_idx.extend([pock_i] * n_reg)
                    if all_have_al and al_i is not None:
                        reg_to_al_idx.extend([al_i] * n_reg)
                    h_cls_is_ii.extend([is_ii_v] * n_reg)
                    hk = (pep, g1, g2, mc, tp)
                    h_spans.append((hk, h_off, h_off + n_reg))
                    h_span_map[hk] = (h_off, h_off + n_reg)
                    h_off += n_reg
            if h_spans:
                dev_h = pooled_global.device
                # Pack all integer gather index lists into ONE H2D transfer!
                idx_rows_pack: list[list[int]] = [reg_to_tail_idx]
                row_slot_pfr = -1
                row_slot_gg = -1
                row_slot_pock = -1
                row_slot_al = -1
                row_slot_pooled = -1
                row_slot_cls = -1
                if not (exact_1to1_pooled and h_off == pooled_global.size(0)):
                    if len(reg_to_pooled_idx) != h_off:
                        reg_to_pooled_idx = []
                        for key, start_i, end_i in all_pooled_spans:
                            tp_map = hidden_tail_by_key.get(key)
                            if not tp_map:
                                continue
                            for _ in tp_map:
                                reg_to_pooled_idx.extend(range(start_i, end_i))
                    row_slot_pooled = len(idx_rows_pack)
                    idx_rows_pack.append(reg_to_pooled_idx)
                if all_have_pfr and (
                    pfr_out_all is not None
                    or (self.config.unified_groove_geometry and pfr_n_all is not None)
                ):
                    row_slot_pfr = len(idx_rows_pack)
                    idx_rows_pack.append(reg_to_pfr_idx)
                if all_have_gg and gg_open_n_list:
                    row_slot_gg = len(idx_rows_pack)
                    idx_rows_pack.append(reg_to_gg_idx)
                if all_have_pock and pock_vecs:
                    row_slot_pock = len(idx_rows_pack)
                    idx_rows_pack.append(reg_to_pock_idx)
                if all_have_al and al_vecs:
                    row_slot_al = len(idx_rows_pack)
                    idx_rows_pack.append(reg_to_al_idx)
                if elut_pmhc_res_cache is not None or self.config.groove_topology_embedding:
                    row_slot_cls = len(idx_rows_pack)
                    idx_rows_pack.append(h_cls_is_ii)
                packed_idx = torch.tensor(idx_rows_pack, dtype=torch.long, device=dev_h)

                cand_full = (
                    pooled_global
                    if row_slot_pooled < 0
                    else pooled_global.index_select(0, packed_idx[row_slot_pooled])
                )
                if isinstance(encoded, _LazyPooledMap):
                    t_g1 = encoded.gather(tail_g1_names)
                    t_g2 = encoded.gather(tail_g2_names)
                else:
                    t_g1 = torch.stack([encoded[g] for g in tail_g1_names], dim=0)
                    t_g2 = torch.stack([encoded[g] for g in tail_g2_names], dim=0)
                t_tp = t_g1.new_tensor(tail_tp_rows)
                tail_mat = torch.cat([t_g1, t_g2, t_tp], dim=-1)
                tail_full = tail_mat.index_select(0, packed_idx[0])
                hidden_all = self.pmhc_fusion(torch.cat([cand_full, tail_full], dim=-1))
                if row_slot_pfr >= 0 and pfr_out_all is not None:
                    hidden_all = hidden_all + pfr_out_all.index_select(0, packed_idx[row_slot_pfr])
                elif (
                    row_slot_pfr >= 0
                    and self.config.unified_groove_geometry
                    and pfr_n_all is not None
                    and pfr_c_all is not None
                    and gc_mat is not None
                ):
                    pfr_idx = packed_idx[row_slot_pfr]
                    pn_sel = pfr_n_all.index_select(0, pfr_idx)
                    pc_sel = pfr_c_all.index_select(0, pfr_idx)
                    gc_sel = gc_mat[:, :6].index_select(0, pfr_idx)
                    if row_slot_gg >= 0 and gg_open_n_list:
                        gg_idx = packed_idx[row_slot_gg]
                        on_sel = (
                            torch.stack(gg_open_n_list, dim=0)
                            .to(dtype=pn_sel.dtype)
                            .index_select(0, gg_idx)
                            .unsqueeze(-1)
                        )
                        oc_sel = (
                            torch.stack(gg_open_c_list, dim=0)
                            .to(dtype=pc_sel.dtype)
                            .index_select(0, gg_idx)
                            .unsqueeze(-1)
                        )
                        pn_sel = pn_sel * on_sel
                        pc_sel = pc_sel * oc_sel
                        ones_col = on_sel.new_ones(on_sel.shape)
                        g_mask = torch.cat(
                            [on_sel, oc_sel, ones_col, on_sel, oc_sel, ones_col], dim=-1
                        )
                        gc_sel = gc_sel * g_mask
                    hidden_all = hidden_all + self.pmhc_pfr_mlp(
                        torch.cat([pn_sel, pc_sel, gc_sel], dim=-1)
                    )
                if row_slot_pock >= 0 and pock_vecs:
                    hidden_all = hidden_all + torch.stack(pock_vecs, dim=0).index_select(
                        0, packed_idx[row_slot_pock]
                    )
                if row_slot_al >= 0 and al_vecs:
                    hidden_all = hidden_all + torch.stack(al_vecs, dim=0).index_select(
                        0, packed_idx[row_slot_al]
                    )
                if self.config.groove_topology_embedding and row_slot_cls >= 0:
                    topo_idx_all = 1 - packed_idx[row_slot_cls]
                    hidden_all = hidden_all + self.pmhc_topology_emb(topo_idx_all).to(
                        dtype=hidden_all.dtype
                    )
                if self.config.pmhc_refine:
                    hidden_all = hidden_all + self.pmhc_refine(hidden_all)

                ep_scores_all: dict[str, torch.Tensor] = {}
                if assay_score_cache is not None and not self.config.pmhc_biophysics_core:
                    for ep in need_assay_eps:
                        ep_scores_all[ep] = self.assay_layer.score(hidden_all, ep)
                if need_assay_tracks and batch_caches is not None:
                    track_cache = batch_caches.setdefault("assay_track_score", _SpanTensorIndex())
                    for (ep_t, track_obj), hk_set in need_assay_tracks.items():
                        sub_idx: list[int] = []
                        sub_spans: list[tuple[Any, int, int]] = []
                        s_off = 0
                        t_key = track_obj.key
                        for hk in hk_set:
                            sp = h_span_map.get(hk)
                            if sp is None:
                                continue
                            hs, he = sp
                            sub_idx.extend(range(hs, he))
                            sub_spans.append(((ep_t, t_key, hk), s_off, s_off + (he - hs)))
                            s_off += he - hs
                        if sub_idx:
                            h_sub = hidden_all.index_select(
                                0, torch.tensor(sub_idx, dtype=torch.long, device=dev_h)
                            )
                            sc_sub = self.assay_layer.score(h_sub, ep_t, track_obj)
                            track_cache.add_bucket(sc_sub, sub_spans)
                elut_res_all = None
                if elut_pmhc_res_cache is not None:
                    cls_oh_all = self._class_one_hot.to(dtype=hidden_all.dtype).index_select(
                        0, packed_idx[row_slot_cls]
                    )
                    elut_res_all = self.elution_pmhc_mlp(
                        torch.cat([hidden_all, cls_oh_all], dim=-1)
                    ).squeeze(-1)
                hl_all = (
                    self.heads["half_life"](hidden_all).squeeze(-1)
                    if (hl_head_cache is not None and "half_life" in self.heads)
                    else None
                )
                pmhc_hidden_cache.add_bucket(hidden_all, h_spans)
                if assay_score_cache is not None:
                    for ep, sc_t in ep_scores_all.items():
                        assay_score_cache.add_bucket(
                            sc_t, [((ep, hk), hs, he) for hk, hs, he in h_spans]
                        )
                if elut_res_all is not None and elut_pmhc_res_cache is not None:
                    elut_pmhc_res_cache.add_bucket(elut_res_all, h_spans)
                if hl_all is not None and hl_head_cache is not None:
                    hl_head_cache.add_bucket(hl_all, h_spans)
        return cache

    def _precompute_identities(
        self, rows: Sequence[Observation], encoded: _EncodedMap
    ) -> tuple[dict[tuple[str, Any], torch.Tensor], dict[tuple[str, Any], list[float]]]:
        """Batch all identity-head projections and GPU->CPU softmax transfers once per batch."""
        if not self.identity_heads:
            return {}, {}
        peps, grooves, groove_pairs, tcrs, tcr_pairs = {}, {}, {}, {}, {}
        for row in rows:
            if row.peptide and "peptide_source" in self.identity_heads:
                peps[row.peptide] = None
            for mhc in row.mhc:
                if mhc.groove1 and mhc.groove2:
                    if "mhc_class" in self.identity_heads or "mhc_pairing" in self.identity_heads:
                        groove_pairs[(mhc.groove1, mhc.groove2)] = None
                if "mhc_species" in self.identity_heads:
                    if mhc.groove1:
                        grooves[mhc.groove1] = None
                    if mhc.groove2:
                        grooves[mhc.groove2] = None
            if "tcr_species" in self.identity_heads:
                if row.tcr_a:
                    tcrs[row.tcr_a] = None
                if row.tcr_b:
                    tcrs[row.tcr_b] = None
            if (
                row.tcr_a
                and row.tcr_b
                and ("tcr_lineage" in self.identity_heads or "tcr_pairing" in self.identity_heads)
            ):
                tcr_pairs[(row.tcr_a, row.tcr_b)] = None

        logits_cache: dict[tuple[str, Any], torch.Tensor] = {}
        probs_cache: dict[tuple[str, Any], list[float]] = {}

        def _eval_head(head_name: str, keys: list, feats: list[torch.Tensor]) -> None:
            if not keys:
                return
            out = self.identity_heads[head_name](torch.stack(feats, dim=0))
            if head_name == "peptide_source":
                # Independent sigmoids represented as two logits [0, logit] per category.
                stacked = torch.stack([torch.zeros_like(out), out], dim=-1)
                probs = stacked.detach().softmax(-1).cpu().tolist()
                for idx_k, k in enumerate(keys):
                    for idx_c, cat in enumerate(self.config.source_categories):
                        ck = (f"peptide_source:{cat}", k)
                        logits_cache[ck] = stacked[idx_k, idx_c]
                        probs_cache[ck] = probs[idx_k][idx_c]
            else:
                probs = out.detach().softmax(-1).cpu().tolist()
                out_u = out.unbind(0)
                for idx_k, k in enumerate(keys):
                    ck = (head_name, k)
                    logits_cache[ck] = out_u[idx_k]
                    probs_cache[ck] = probs[idx_k]

        if peps and "peptide_source" in self.identity_heads:
            ks = list(peps)
            _eval_head("peptide_source", ks, [encoded[k] for k in ks])
        if groove_pairs:
            ks = list(groove_pairs)
            feats = [torch.cat([encoded[g1], encoded[g2]]) for g1, g2 in ks]
            for hname in ("mhc_class", "mhc_pairing"):
                if hname in self.identity_heads:
                    _eval_head(hname, ks, feats)
        if grooves and "mhc_species" in self.identity_heads:
            ks = list(grooves)
            _eval_head("mhc_species", ks, [encoded[k] for k in ks])
        if tcrs and "tcr_species" in self.identity_heads:
            ks = list(tcrs)
            _eval_head("tcr_species", ks, [encoded[k] for k in ks])
        if tcr_pairs:
            ks = list(tcr_pairs)
            feats = [torch.cat([encoded[a], encoded[b]]) for a, b in ks]
            for hname in ("tcr_lineage", "tcr_pairing"):
                if hname in self.identity_heads:
                    _eval_head(hname, ks, feats)
        return logits_cache, probs_cache

    def _tcell_presentation_row(self, row: Observation) -> Observation:
        """Build the presentation-supply proxy row for a T-cell observation.

        Under `tcell_bio_context=True`, preserves source flanks (`source_n`/`source_c`),
        antigen `delivery` (auto-enriched when unknown so exogenous synthetic peptide /
        preformed pMHC bypasses endogenous cleavage while endogenous viral/protein/mRNA
        uses cleavage flanks), and APC presentation state. Legacy models keep `Context()`.
        """
        if not self.config.tcell_bio_context:
            return replace(row, endpoint="elution_observation", context=Context())
        ctx = row.context
        if ctx.delivery == "unknown" and self.config.allow_runtime_provenance_enrichment:
            from ..data.tcell_context_mapping import enrich_tcell_observation_context

            ctx = enrich_tcell_observation_context(row).context
        pres_ctx = Context(
            source_n=ctx.source_n,
            source_c=ctx.source_c,
            n_terminus=ctx.n_terminus,
            c_terminus=ctx.c_terminus,
            delivery=ctx.delivery,
            cell_type=ctx.cell_type,
            cell_type_override=ctx.cell_type_override,
            cytokines=dict(ctx.cytokines),
            cytokine_overrides=dict(ctx.cytokine_overrides),
            components=dict(ctx.components),
            component_overrides=dict(ctx.component_overrides),
            interventions=dict(ctx.interventions),
            intervention_overrides=dict(ctx.intervention_overrides),
            processing_pathways=dict(ctx.processing_pathways),
            pathway_overrides=dict(ctx.pathway_overrides),
            source_expression=ctx.source_expression,
            source_localization=ctx.source_localization,
        )
        return replace(row, endpoint="elution_observation", context=pres_ctx)

    def _register_beta(self, mhc_class: str | None = None, beta_scale=None):
        base = math.log(10.0) if self.config.register_pooling_mode == "thermodynamic" else 1.0
        if mhc_class == "II" and float(self.config.class2_register_temp) != 1.0:
            base = base / float(self.config.class2_register_temp)
        if beta_scale is not None:
            return base * beta_scale
        return base

    @staticmethod
    def _pool_registers_impl(
        scores,
        direction,
        *,
        mode: str = "normalized",
        temp: float = 1.0,
        beta_scale=None,
    ):
        """Pool candidate binding registers (`normalized` or physical `thermodynamic`).

        In `thermodynamic` mode, uses physical log10 partition-function pooling
        `direction * logsumexp(beta * direction * scores) / beta` (where
        `beta = ln(10) * beta_scale / temp`) without the unphysical `-log(R)` penalty against
        longer peptides; Class I singletons (`R == 1`) are exact identities.
        """
        base = math.log(10.0) if mode == "thermodynamic" else 1.0
        beta = base / float(temp) if float(temp) != 1.0 else base
        if beta_scale is not None:
            beta = beta * beta_scale
        signed = direction * scores * beta
        weights = signed.softmax(0)
        if len(scores) == 1:
            return scores[0], weights
        if mode == "thermodynamic":
            value = direction * torch.logsumexp(signed, 0) / beta
        else:
            value = direction * (torch.logsumexp(signed, 0) - math.log(len(scores))) / beta
        return value, weights

    class _PoolRegistersBinding:
        def __get__(self, instance: Presto | None, owner: type[Presto] | None = None):
            cls = (
                owner if owner is not None else (type(instance) if instance is not None else Presto)
            )
            if instance is None:
                return cls._pool_registers_impl
            return lambda scores, direction, *, mode=None, mhc_class=None, beta_scale=None: (
                cls._pool_registers_impl(
                    scores,
                    direction,
                    mode=instance.config.register_pooling_mode if mode is None else mode,
                    temp=(
                        float(instance.config.class2_register_temp) if mhc_class == "II" else 1.0
                    ),
                    beta_scale=beta_scale,
                )
            )

    _pool_registers = _PoolRegistersBinding()

    def _pfr_features(
        self,
        peptide: str,
        register_candidates,
        token_states,
        *,
        open_n: torch.Tensor | None = None,
        open_c: torch.Tensor | None = None,
    ):
        """Peptide-only PFR_N, PFR_C (up to 3 residues each) and length/overhang geometry.

        When `open_n` / `open_c` are supplied (`unified_groove_geometry=True`), N-side PFR
        sequence embeddings and N-overhang geometry are gated by `open_n`, and C-side PFR
        sequence embeddings and C-overhang geometry are gated by `open_c`.
        """
        pep_states = token_states[peptide]
        pep_len = len(peptide)
        len_scaled = (pep_len - 9.0) / 4.0
        n_rc = len(register_candidates)
        if n_rc == 1:
            start, core, pfr = register_candidates[0]
            zero_d = pep_states.new_zeros(self.config.d_model)
            n_start = max(0, start - 3)
            pfr_n = (pep_states[n_start:start].mean(0) if start > n_start else zero_d).unsqueeze(0)
            c_start = start + len(core)
            c_end = min(pep_len, c_start + 3)
            pfr_c = (pep_states[c_start:c_end].mean(0) if c_end > c_start else zero_d).unsqueeze(0)
            geom = pep_states.new_tensor(
                [[pfr[0], pfr[1], pfr[2], float(start > 0), float(c_start < pep_len), len_scaled]]
            )
            if open_n is not None and open_c is not None:
                on = open_n.to(device=pep_states.device, dtype=pep_states.dtype).reshape(1, 1)
                oc = open_c.to(device=pep_states.device, dtype=pep_states.dtype).reshape(1, 1)
                pfr_n = pfr_n * on
                pfr_c = pfr_c * oc
                g_mask = torch.cat(
                    [on, oc, on.new_ones((1, 1)), on, oc, on.new_ones((1, 1))], dim=-1
                )
                geom = geom * g_mask
            return torch.cat([pfr_n, pfr_c, geom], dim=-1)
        pad3 = pep_states.new_zeros((3, self.config.d_model))
        padded = torch.cat([pad3, pep_states, pad3], dim=0)
        starts_list = [rc[0] for rc in register_candidates]
        ends_list = [rc[0] + len(rc[1]) for rc in register_candidates]
        starts_t = torch.tensor(starts_list, dtype=torch.long, device=pep_states.device)
        ends_t = torch.tensor(ends_list, dtype=torch.long, device=pep_states.device)
        pfr_n_b = (
            padded.index_select(0, starts_t)
            + padded.index_select(0, starts_t + 1)
            + padded.index_select(0, starts_t + 2)
        ) / starts_t.clamp(max=3).clamp_min(1).to(dtype=pep_states.dtype).unsqueeze(-1)
        pfr_c_b = (
            padded.index_select(0, ends_t + 3)
            + padded.index_select(0, ends_t + 4)
            + padded.index_select(0, ends_t + 5)
        ) / (pep_len - ends_t).clamp(max=3).clamp_min(1).to(dtype=pep_states.dtype).unsqueeze(-1)
        geom_rows = [
            [
                pfr[0],
                pfr[1],
                pfr[2],
                float(start > 0),
                float(start + len(core) < pep_len),
                len_scaled,
            ]
            for start, core, pfr in register_candidates
        ]
        geom_t = pep_states.new_tensor(geom_rows)
        if open_n is not None and open_c is not None:
            on = open_n.to(device=pep_states.device, dtype=pep_states.dtype).reshape(1, 1)
            oc = open_c.to(device=pep_states.device, dtype=pep_states.dtype).reshape(1, 1)
            pfr_n_b = pfr_n_b * on
            pfr_c_b = pfr_c_b * oc
            g_mask = torch.cat([on, oc, on.new_ones((1, 1)), on, oc, on.new_ones((1, 1))], dim=-1)
            geom_t = geom_t * g_mask
        return torch.cat([pfr_n_b, pfr_c_b, geom_t], dim=-1)

    def _identity(self, row, mhc, encoded, id_logits_cache=None):
        result = {}
        if row.peptide and "peptide_source" in self.identity_heads:
            if id_logits_cache is not None:
                for category in self.config.source_categories:
                    key = f"peptide_source:{category}"
                    result[key] = id_logits_cache[(key, row.peptide)]
            else:
                logits = self.identity_heads["peptide_source"](encoded[row.peptide])
                for index, category in enumerate(self.config.source_categories):
                    # Independent sigmoids represented as two logits for the common CE path.
                    result[f"peptide_source:{category}"] = torch.stack(
                        [logits[index] * 0, logits[index]]
                    )
        if mhc is not None:
            if "mhc_class" in self.identity_heads and mhc.groove1 and mhc.groove2:
                result["mhc_class"] = (
                    id_logits_cache[("mhc_class", (mhc.groove1, mhc.groove2))]
                    if id_logits_cache is not None
                    else self.identity_heads["mhc_class"](
                        torch.cat([encoded[mhc.groove1], encoded[mhc.groove2]])
                    )
                )
            if "mhc_species" in self.identity_heads:
                for name, value in (("mhc1", mhc.groove1), ("mhc2", mhc.groove2)):
                    if value:
                        result[name] = (
                            id_logits_cache[("mhc_species", value)]
                            if id_logits_cache is not None
                            else self.identity_heads["mhc_species"](encoded[value])
                        )
            if "mhc_pairing" in self.identity_heads and mhc.groove1 and mhc.groove2:
                result["mhc_pairing"] = (
                    id_logits_cache[("mhc_pairing", (mhc.groove1, mhc.groove2))]
                    if id_logits_cache is not None
                    else self.identity_heads["mhc_pairing"](
                        torch.cat([encoded[mhc.groove1], encoded[mhc.groove2]])
                    )
                )
        if "tcr_species" in self.identity_heads:
            for name in ("tcr_a", "tcr_b"):
                val = getattr(row, name)
                if val:
                    result[name] = (
                        id_logits_cache[("tcr_species", val)]
                        if id_logits_cache is not None
                        else self.identity_heads["tcr_species"](encoded[val])
                    )
        if row.tcr_a and row.tcr_b:
            if "tcr_lineage" in self.identity_heads:
                result["tcr_lineage"] = (
                    id_logits_cache[("tcr_lineage", (row.tcr_a, row.tcr_b))]
                    if id_logits_cache is not None
                    else self.identity_heads["tcr_lineage"](
                        torch.cat([encoded[row.tcr_a], encoded[row.tcr_b]])
                    )
                )
            if "tcr_pairing" in self.identity_heads:
                result["tcr_pairing"] = (
                    id_logits_cache[("tcr_pairing", (row.tcr_a, row.tcr_b))]
                    if id_logits_cache is not None
                    else self.identity_heads["tcr_pairing"](
                        torch.cat([encoded[row.tcr_a], encoded[row.tcr_b]])
                    )
                )
        return result

    def _identity_probs(self, row, mhc, identity, id_probs_cache=None) -> dict[str, list[float]]:
        if id_probs_cache is None:
            return {
                name: value.detach().softmax(-1).cpu().tolist() for name, value in identity.items()
            }
        probs: dict[str, list[float]] = {}
        for name, value in identity.items():
            if name.startswith("peptide_source:"):
                probs[name] = id_probs_cache[(name, row.peptide)]
            elif name in ("mhc_class", "mhc_pairing") and mhc is not None:
                probs[name] = id_probs_cache[(name, (mhc.groove1, mhc.groove2))]
            elif name == "mhc1" and mhc is not None:
                probs[name] = id_probs_cache[("mhc_species", mhc.groove1)]
            elif name == "mhc2" and mhc is not None:
                probs[name] = id_probs_cache[("mhc_species", mhc.groove2)]
            elif name in ("tcr_a", "tcr_b"):
                probs[name] = id_probs_cache[("tcr_species", getattr(row, name))]
            elif name in ("tcr_lineage", "tcr_pairing"):
                probs[name] = id_probs_cache[(name, (row.tcr_a, row.tcr_b))]
            else:
                probs[name] = value.detach().softmax(-1).cpu().tolist()
        return probs

    def _auxiliary(self, row, identity, probabilities=None):
        names = set(self.config.auxiliary_context) | {
            name
            for name in identity
            if name in ("mhc_pairing", "tcr_pairing", "tcr_lineage")
            or name.startswith("peptide_source:")
        }
        return {
            name: resolve_field(
                identity_vocabulary(name, self.config.species, self.config.source_categories),
                supplied=row.context.auxiliary_values.get(name),
                override=row.context.auxiliary_overrides.get(name),
                prediction=probabilities[name]
                if probabilities is not None and name in probabilities
                else identity[name].detach().softmax(-1).cpu().tolist()
                if name in identity
                else (),
                threshold=self.config.identity_threshold,
            )
            for name in sorted(names)
        }

    def _resolve(self, row, mhc, identity, probabilities=None, precomputed_cell=None):
        # The classifier is supervised only by its own labels, not by assay gradients.
        if probabilities is None:
            probabilities = {
                name: value.detach().softmax(-1).cpu().tolist() for name, value in identity.items()
            }
        species = resolve_species(
            self.config.species,
            row.context,
            mhc,
            probabilities,
            defaults=self.config.species_defaults,
            threshold=self.config.identity_threshold,
        )
        class_field = None
        if mhc is not None and mhc.groove1 and mhc.groove2:
            class_field = resolve_field(
                ("I", "II"),
                supplied=mhc.mhc_class,
                override=mhc.class_override,
                prediction=probabilities.get("mhc_class", ()),
                threshold=self.config.identity_threshold,
            )
        cell = (
            precomputed_cell
            if precomputed_cell is not None
            else resolve_cell_context(
                row.context,
                self.config.cell_types,
                self.config.cytokines,
                self.config.cytokine_dose_units,
                self.config.cytokine_duration_features,
                strict=row.endpoint != "identity"
                and endpoint_spec(row.endpoint).route in ("cellular", "tcr_cellular"),
                processing_pathways=self.config.processing_pathways,
                interventions=self.config.interventions,
                ordinal_scales=self.config.ordinal_scales,
                shared_gene_perturbations=self.config.elution_shared_processing,
            )
        )
        components = resolve_components(
            row.context,
            species["apc"],
            self.config.components,
            self.config.machinery_profiles,
            cell_type=cell.cell_type.value,
            reference_profiles=self.config.machinery_references,
        )
        return species, class_field, components, cell

    def _source(self, row, encoded):
        context = row.context
        values = [
            encoded.get(context.source_n, self._zero(self.config.d_model)),
            encoded.get(context.source_c, self._zero(self.config.d_model)),
        ]
        flags = [float(context.source_n is not None), float(context.source_c is not None)]
        for value in (context.n_terminus, context.c_terminus):
            flags.extend([float(value or False), float(value is not None)])
        return torch.cat([*values, self._tensor(flags)])

    def _covariates(self, names, values, units, expected_units):
        for name in names:
            if name in values and units.get(name) != expected_units[name]:
                raise ValueError(f"numeric feature unit/scale mismatch for {name}")
        return self._tensor(
            [
                item
                for name in names
                for item in (float(values.get(name, 0.0)), float(name in values))
            ]
        )

    def _context_scalars(
        self, row, species, components, auxiliary, cell, *, cellular: bool, receptor: bool
    ) -> list[float]:
        allowed_roles = set()
        if cellular:
            allowed_roles.update(("apc", "immune"))
        if receptor:
            allowed_roles.update(("tcr_a", "tcr_b", "repertoire"))
        scalars: list[float] = []
        n_species = len(self.config.species)
        for role in self.config.context_species:
            if role in allowed_roles:
                scalars.extend(species[role].probabilities)
            else:
                scalars.extend((0.0,) * n_species)
        for name in self.config.components:
            component = components[name]
            has_act = name in self.config.component_activity_units
            if has_act and (
                component.activity is not None
                and component.unit != self.config.component_activity_units[name]
            ):
                raise ValueError(f"activity unit mismatch for {name}")
            if cellular:
                scalars.extend(float(component.state == state) for state in STATES)
                if has_act:
                    scalars.extend(
                        (component.activity or 0.0, float(component.activity is not None))
                    )
            else:
                scalars.extend((0.0,) * (len(STATES) + (2 if has_act else 0)))
        if self.config.cell_types:
            if cellular:
                scalars.extend(cell.cell_type.probabilities)
                scalars.append(float(cell.cell_type.source == "unknown"))
            else:
                scalars.extend((0.0,) * (len(self.config.cell_types) + 1))
        for name in self.config.cytokines:
            exposure = cell.cytokines[name]
            has_dose = name in self.config.cytokine_dose_units
            has_dur = name in self.config.cytokine_duration_features
            if cellular:
                scalars.extend(float(exposure.state == state) for state in EXPOSURE_STATES)
                if has_dose:
                    scalars.extend(
                        (math.log1p(exposure.dose or 0), float(exposure.dose is not None))
                    )
                if has_dur:
                    scalars.extend(
                        (
                            math.log1p(exposure.duration_hours or 0),
                            float(exposure.duration_hours is not None),
                        )
                    )
            else:
                scalars.extend(
                    (0.0,) * (len(EXPOSURE_STATES) + (2 if has_dose else 0) + (2 if has_dur else 0))
                )
        for configured, resolved in (
            (self.config.processing_pathways, cell.processing_pathways),
            (self.config.interventions, cell.interventions),
        ):
            for name in configured:
                if cellular:
                    st = resolved[name].state
                    scalars.extend(float(st == state) for state in EXPOSURE_STATES)
                else:
                    scalars.extend((0.0,) * len(EXPOSURE_STATES))
        for name in sorted(self.config.ordinal_scales):
            scale = self.config.ordinal_scales[name]
            if cellular:
                level = cell.ordinal_values[name].level
                scalars.extend(float(level == label) for label in (*scale.levels, None))
            else:
                scalars.extend((0.0,) * (len(scale.levels) + 1))
        if self.has_cellular:
            if cellular:
                scalars.extend(float(row.context.delivery == value) for value in DELIVERY)
            else:
                scalars.extend((0.0,) * len(DELIVERY))
        if self.shared_has_coreceptor:
            if row.endpoint in ("tcell_response", "tcr_response"):
                state = row.context.coreceptor_override or row.context.coreceptor
                scalars.extend(float(state == value) for value in CORECEPTORS)
            else:
                scalars.extend((0.0,) * len(CORECEPTORS))
        for name in self.config.auxiliary_context:
            if name == "mhc_pairing":
                continue
            allowed = (
                (name == "tcr_pairing" and receptor)
                or (name == "tcr_lineage" and row.endpoint == "tcr_response")
                or (name.startswith("peptide_source:") and cellular)
            )
            if allowed:
                scalars.extend(auxiliary[name].probabilities)
            else:
                scalars.extend((0.0, 0.0))
        return scalars

    def _context(self, row, encoded, species, components, auxiliary, cell):
        route = endpoint_spec(row.endpoint).route
        cellular = route in ("cellular", "tcr_cellular")
        receptor = route in ("tcr", "tcr_cellular")
        values = []
        if self.has_tcr:
            values.append(
                torch.cat([encoded[row.peptide], encoded[row.tcr_a], encoded[row.tcr_b]])
                if receptor
                else self._zero(3 * self.config.d_model)
            )
        if self.config.source_context and self.has_cellular:
            values.append(
                self._source(row, encoded) if cellular else self._zero(2 * self.config.d_model + 6)
            )
        scalars = self._context_scalars(
            row, species, components, auxiliary, cell, cellular=cellular, receptor=receptor
        )
        if scalars:
            values.append(self._tensor(scalars))
        return torch.cat(values) if values else self._zero(0)

    def _tcell_context(self, row, encoded, species, components, auxiliary, cell):
        context = self._context(row, encoded, species, components, auxiliary, cell)
        if self.fixed_tcell and not self.shared_has_coreceptor:
            state = row.context.coreceptor_override or row.context.coreceptor
            context = torch.cat(
                [context, self._tensor([float(state == value) for value in CORECEPTORS])]
            )
        return context

    def _processing_score(self, features, mhc_class):
        if not self.config.elution_pathway_conditioning:
            return self.elution_processing(features).squeeze(-1)
        cls_idx = 0 if mhc_class == "I" else 1
        pathway = self._class_one_hot[cls_idx].to(dtype=features.dtype)
        hidden = self.elution_processing[0](features) + self.elution_pathway(pathway)
        return self.elution_processing[2](self.elution_processing[1](hidden)).squeeze(-1)

    def _apply_elution_affinity_grad_scale(self, affinity: torch.Tensor) -> torch.Tensor:
        scale = self.config.elution_affinity_grad_scale
        if scale is None:
            return affinity.detach() if self.config.elution_detach_affinity else affinity
        s = float(scale)
        if s <= 0.0:
            return affinity.detach()
        if s >= 1.0:
            return affinity
        return s * affinity + (1.0 - s) * affinity.detach()

    def _apply_elution_stability_grad_scale(self, stability: torch.Tensor) -> torch.Tensor:
        scale = self.config.elution_stability_grad_scale
        if scale is None:
            return stability
        s = float(scale)
        if s <= 0.0:
            return stability.detach()
        if s >= 1.0:
            return stability
        return s * stability + (1.0 - s) * stability.detach()

    def _elution_ms_gate_scale_clamped(self) -> torch.Tensor:
        scale = nn.functional.softplus(self.elution_ms_gate_scale)
        if self.config.elution_ms_gate_max_scale is not None:
            scale = torch.clamp(scale, max=float(self.config.elution_ms_gate_max_scale))
        return scale

    def _staged_elution(
        self,
        hidden,
        processing,
        selection=None,
        precomputed_affinity=None,
        mhc_class: str | None = None,
        elution_direct_res: torch.Tensor | None = None,
        precomputed_stability: torch.Tensor | None = None,
        precomputed_pmhc_res: torch.Tensor | None = None,
        exogenous_loading: bool | float = False,
        beta_scale=None,
    ):
        """Elution logit with binding/stability entering only via their own scores.

        The affinity score is the reference-track decoder of the configured affinity
        endpoint, register-pooled with that endpoint's direction (as for the affinity
        endpoints themselves); higher affinity (lower value) raises the logit.
        """
        affinity_endpoint = self.config.elution_affinity_endpoint
        assert affinity_endpoint is not None
        affinity = (
            precomputed_affinity
            if precomputed_affinity is not None
            else self.assay_layer.score(hidden, affinity_endpoint)
        )
        if precomputed_affinity is None:
            affinity = self._apply_elution_affinity_grad_scale(affinity)
        pooled, attention = self._pool_registers(
            affinity,
            endpoint_spec(affinity_endpoint).register_direction,
            mhc_class=mhc_class,
            beta_scale=beta_scale,
        )
        if self.config.elution_pmhc_residual:
            cls_idx = 0 if (mhc_class or "I") == "I" else 1
            lin_w = nn.functional.softplus(self.elution_binding_linear[cls_idx])
            sat_g = nn.functional.softplus(self.elution_binding_sat_gain[cls_idx])
            sat_s = nn.functional.softplus(self.elution_binding_sat_slope[cls_idx])
            sat_c = self.elution_binding_sat_center[cls_idx]
            binding = -lin_w * pooled + sat_g * torch.sigmoid(-sat_s * (pooled - sat_c))
        else:
            binding = -self.elution_affinity_weight * pooled
        if exogenous_loading is True or (
            isinstance(exogenous_loading, (int, float))
            and not isinstance(exogenous_loading, bool)
            and float(exogenous_loading) <= 0.0
        ):
            zero_proc = binding.new_zeros(())
            total = binding
            terms = (
                {"binding": binding, "processing": zero_proc, "gated_processing": zero_proc}
                if self.config.elution_transmission_gating
                else {"binding": binding, "processing": zero_proc}
            )
        elif self.config.elution_transmission_gating:
            cls_idx = 0 if (mhc_class or "I") == "I" else 1
            proc_scale = nn.functional.softplus(self.elution_proc_gate_scale[cls_idx])
            if self.config.elution_proc_gate_max_scale is not None:
                proc_scale = torch.clamp(
                    proc_scale, max=float(self.config.elution_proc_gate_max_scale)
                )
            gated_proc = proc_scale * nn.functional.logsigmoid(
                processing + self.elution_proc_gate_bias[cls_idx]
            )
            pg_val = (
                float(exogenous_loading)
                if isinstance(exogenous_loading, (int, float))
                and not isinstance(exogenous_loading, bool)
                else 1.0
            )
            if pg_val != 1.0:
                gated_proc = gated_proc * pg_val
                processing = processing * pg_val
            total = binding + gated_proc
            terms = {
                "binding": binding,
                "processing": processing,
                "gated_processing": gated_proc,
            }
        else:
            pg_val = (
                float(exogenous_loading)
                if isinstance(exogenous_loading, (int, float))
                and not isinstance(exogenous_loading, bool)
                else 1.0
            )
            if pg_val != 1.0:
                processing = processing * pg_val
            total = binding + processing
            terms = {"binding": binding, "processing": processing}
        log_weights = (
            endpoint_spec(affinity_endpoint).register_direction
            * affinity
            * self._register_beta(mhc_class, beta_scale=beta_scale)
        ).log_softmax(0)
        if self.config.elution_pmhc_residual:
            if precomputed_pmhc_res is not None:
                pmhc_res_scores = precomputed_pmhc_res
            else:
                cls_oh = (
                    self._class_one_hot[0 if (mhc_class or "I") == "I" else 1]
                    .to(dtype=hidden.dtype)
                    .unsqueeze(0)
                    .expand(len(hidden), -1)
                )
                pmhc_res_scores = self.elution_pmhc_mlp(torch.cat([hidden, cls_oh], -1)).squeeze(-1)
            if elution_direct_res is not None:
                pmhc_res_scores = pmhc_res_scores + elution_direct_res.to(
                    dtype=pmhc_res_scores.dtype
                )
            # `log_weights` is already normalized via log_softmax(0), so logsumexp(log_weights)==0.
            pmhc_res_pooled = torch.logsumexp(log_weights + pmhc_res_scores, 0)
            if self.config.elution_transmission_gating:
                cap = float(self.config.elution_pmhc_residual_cap or 1.5)
                pmhc_res_pooled = (
                    cap * torch.asinh(pmhc_res_pooled / cap)
                    if self.config.apc_expressive_asinh
                    else cap * torch.tanh(pmhc_res_pooled / cap)
                )
            terms["pmhc_residual"] = pmhc_res_pooled
            terms["pmhc_residual_scores"] = pmhc_res_scores
            total = total + pmhc_res_pooled
            log_weights = (log_weights + pmhc_res_scores).log_softmax(0)
            attention = log_weights.exp()
        if selection is not None:
            terms["selection"] = torch.logsumexp(log_weights + selection, 0)
            terms["selection_scores"] = selection
            terms["affinity_weights"] = attention
            total = total + terms["selection"]
            attention = (log_weights + selection).softmax(0)
        if self.elution_stability:
            stab_scores = (
                precomputed_stability
                if precomputed_stability is not None
                else self.heads["half_life"](hidden).squeeze(-1)
            )
            stab_scores = self._apply_elution_stability_grad_scale(stab_scores)
            stability, _ = self._pool_registers(
                stab_scores,
                endpoint_spec("half_life").register_direction,
                mhc_class=mhc_class,
                beta_scale=beta_scale,
            )
            if self.config.elution_pmhc_residual:
                cls_idx = 0 if (mhc_class or "I") == "I" else 1
                raw_sw = self.elution_stability_class_weight[cls_idx]
                stab_w = (
                    nn.functional.softplus(raw_sw)
                    if self.config.elution_stability_positive
                    else raw_sw
                )
            else:
                stab_w = self.elution_stability_weight
            terms["stability"] = stab_w * stability
            total = total + terms["stability"]
        return affinity, total, attention, terms

    def _apply_source_junction(self, row: Observation, cand_j) -> Observation:
        return replace(
            row,
            context=replace(
                row.context,
                source_n=cand_j.source_n,
                source_c=cand_j.source_c,
                n_terminus=cand_j.n_terminus,
                c_terminus=cand_j.c_terminus,
                candidate_junctions=(),
            ),
        )

    def _resolve_candidate_junctions(
        self, row: Observation
    ) -> tuple[Observation, tuple[Observation, ...] | None, list[float] | None]:
        """Resolve `Context.candidate_junctions` per `candidate_junction_mode`."""
        mode = self.config.candidate_junction_mode
        cands = row.context.candidate_junctions
        if not self.config.source_context or mode == "masked" or not cands:
            return row, None, None
        raw_w = [float(c.weight) if c.weight is not None else 1.0 for c in cands]
        w_sum = sum(raw_w) or float(len(cands))
        prior = [w / w_sum for w in raw_w]
        if len(cands) == 1:
            return self._apply_source_junction(row, cands[0]), None, None
        if mode == "sample" and self.training:
            probs = torch.tensor(prior, dtype=torch.float32)
            idx = int(torch.multinomial(probs, num_samples=1).item())
            return self._apply_source_junction(row, cands[idx]), None, None
        # "mil" mode (and deterministic eval for "sample" mode)
        variants = tuple(self._apply_source_junction(row, c) for c in cands)
        return row, variants, prior

    def _eval_staged_processing(
        self,
        row_v: Observation,
        processing_context_v: torch.Tensor,
        mhc,
        encoded,
        token_states,
        register_candidates,
        mhc_class: str,
        components,
        cell,
        hidden: torch.Tensor,
        precomputed_affinity: torch.Tensor | None,
        *,
        precomputed_stability: torch.Tensor | None = None,
        batch_caches: dict[str, Any] | None = None,
        row_proc_cache: dict[tuple[Any, ...], dict[str, Any]] | None = None,
        proc_cache_key: tuple[Any, ...] | None = None,
    ):
        cached = (
            row_proc_cache.get(proc_cache_key)
            if (row_proc_cache is not None and proc_cache_key is not None)
            else None
        )
        if cached is None:
            processing_features_v = torch.cat([encoded[row_v.peptide], processing_context_v])
            class_processing = self._processing_score(processing_features_v, mhc_class)
            state_diagnostics = None
            if self.harmonized_apc:
                source_vector = (
                    torch.cat([encoded[row_v.peptide], self._source(row_v, encoded)])
                    if self.config.source_context
                    else encoded[row_v.peptide]
                )
                shift, state_diagnostics = self._harmonized_apm_state().compute_state_and_supply(
                    components, cell, mhc_class, source_vector
                )
                class_processing = class_processing + shift
            elif self.config.state_bottleneck:
                class_processing = class_processing + self.apm_state(
                    row_v.context, mhc_class, encoded[row_v.peptide]
                )
            junction_terms = None
            if self.config.elution_junction_processing:
                correction, junction_terms = self.elution_junction(
                    row_v,
                    token_states,
                    mhc_class,
                    state_diagnostics["state"] if state_diagnostics is not None else None,
                )
                class_processing = class_processing + correction
            shared_inv = None
            if self.config.elution_shared_processing:
                shared_inv = self.elution_shared.compute_allele_invariant(
                    row_v,
                    token_states,
                    register_candidates,
                    mhc_class,
                    cell,
                    apc_state=(
                        state_diagnostics["state"] if state_diagnostics is not None else None
                    ),
                )
                class_processing = class_processing + shared_inv["supply_shift"]
            if self.config.elution_flank_cnn_w12 and hasattr(self, "elution_flank_cnn"):
                flank_cache = batch_caches.get("flank_cnn") if batch_caches is not None else None
                f_key = (
                    row_v.peptide,
                    row_v.context.source_n,
                    row_v.context.source_c,
                    row_v.context.n_terminus,
                    row_v.context.c_terminus,
                    mhc_class,
                )
                if flank_cache is not None and f_key in flank_cache:
                    flank_cnn_score = flank_cache[f_key].to(dtype=class_processing.dtype)
                else:
                    flank_cnn_score = self.elution_flank_cnn(
                        row_v.peptide,
                        row_v.context.source_n,
                        row_v.context.source_c,
                        row_v.context.n_terminus,
                        row_v.context.c_terminus,
                        mhc_class,
                        device=class_processing.device,
                        dtype=class_processing.dtype,
                    )
                class_processing = class_processing + flank_cnn_score
            cached = {
                "class_processing": class_processing,
                "state_diagnostics": state_diagnostics,
                "junction_terms": junction_terms,
                "shared_inv": shared_inv,
            }
            if row_proc_cache is not None and proc_cache_key is not None:
                row_proc_cache[proc_cache_key] = cached

        class_processing = cached["class_processing"]
        state_diagnostics = cached["state_diagnostics"]
        junction_terms = cached["junction_terms"]
        shared_inv = cached["shared_inv"]

        selection = None
        if self.harmonized_apc and state_diagnostics is not None:
            selection = self._harmonized_apm_state().compute_selection(
                state_diagnostics["state"], hidden
            )
        shared_terms = None
        if self.config.elution_shared_processing and shared_inv is not None:
            aff_ep = self.config.elution_affinity_endpoint
            assert aff_ep is not None and precomputed_affinity is not None
            allele_groove_cache = (
                batch_caches.setdefault("shared_allele_groove", {})
                if batch_caches is not None
                else None
            )
            _, shared_selection, shared_terms = self.elution_shared.compute_allele_specific(
                mhc,
                encoded,
                mhc_class,
                precomputed_affinity,
                endpoint_spec(aff_ep).register_direction,
                shared_inv,
                pmhc_hidden=hidden,
                allele_groove_cache=allele_groove_cache,
                stability_scores=precomputed_stability,
            )
            detached_log_w = (
                endpoint_spec(aff_ep).register_direction
                * precomputed_affinity.detach()
                * self._register_beta(mhc_class)
            ).log_softmax(0)
            shared_terms["selection_detached_pool"] = torch.logsumexp(
                detached_log_w + shared_selection, 0
            )
            selection = shared_selection if selection is None else selection + shared_selection
        return class_processing, selection, state_diagnostics, junction_terms, shared_terms

    def bulk_processing_probe(
        self, bulk_rows: Sequence[Observation], mhc_class: str
    ) -> torch.Tensor:
        """Full peptide-intrinsic processing score on unbiased bulk peptides (for MS decorr).

        Detaches sequence encoder embeddings so decorrelation gradients update ONLY the
        processing heads (`elution_processing`, `elution_junction`, `elution_shared`,
        `elution_flank_cnn`) without perturbing the shared binding/stability encoder.
        """
        with torch.no_grad():
            encoded_raw, tok_raw = self._encode(bulk_rows)
        encoded = {k: v.detach() for k, v in encoded_raw.items()}
        token_states = {k: v.detach() for k, v in tok_raw.items()}
        ctx_width = _first_linear_in_features(self.elution_processing) - int(self.config.d_model)
        flank_scores_batch = None
        if self.config.elution_flank_cnn_w12 and hasattr(self, "elution_flank_cnn") and bulk_rows:
            sample_t = encoded[bulk_rows[0].peptide]
            njs, cjs, jms = [], [], []
            for row_b in bulk_rows:
                nj, cj, jm = encode_junction_windows(
                    row_b.peptide,
                    row_b.context.source_n,
                    row_b.context.source_c,
                    row_b.context.n_terminus,
                    row_b.context.c_terminus,
                )
                njs.append(nj)
                cjs.append(cj)
                jms.append(jm)
            flank_scores_batch = self.elution_flank_cnn.score_tensors(
                torch.tensor(njs, dtype=torch.long, device=sample_t.device),
                torch.tensor(cjs, dtype=torch.long, device=sample_t.device),
                torch.tensor(jms, dtype=sample_t.dtype, device=sample_t.device),
                mhc_class,
            )
        scores: list[torch.Tensor] = []
        for idx_b, row_b in enumerate(bulk_rows):
            pep_emb = encoded[row_b.peptide]
            null_ctx = pep_emb.new_zeros(ctx_width)
            val = self._processing_score(torch.cat([pep_emb, null_ctx]), mhc_class)
            if self.config.elution_junction_processing:
                j_state = (
                    pep_emb.new_zeros(self.elution_junction.state_width)
                    if getattr(self.elution_junction, "state_width", 0)
                    else None
                )
                corr_j, _ = self.elution_junction(row_b, token_states, mhc_class, j_state)
                val = val + corr_j
            if self.config.elution_shared_processing:
                val = val + self.elution_shared.supply_core_only(row_b, token_states, mhc_class)
            if flank_scores_batch is not None:
                val = val + flank_scores_batch[idx_b]
            scores.append(val)
        return torch.stack(scores)

    def _pmhc(
        self,
        row,
        mhc,
        encoded,
        token_states,
        interaction_cache=None,
        pocket_cache=None,
        batch_caches=None,
        id_logits_cache=None,
        id_probs_cache=None,
        row_context_cache=None,
        row_proc_cache=None,
        precomputed_cell=None,
        junction_variants=None,
        junction_prior=None,
    ):
        identity = self._identity(row, mhc, encoded, id_logits_cache=id_logits_cache)
        probabilities = self._identity_probs(row, mhc, identity, id_probs_cache=id_probs_cache)
        species, class_field, components, cell = self._resolve(
            row, mhc, identity, probabilities=probabilities, precomputed_cell=precomputed_cell
        )
        auxiliary = self._auxiliary(row, identity, probabilities=probabilities)
        if class_field.source in ("unknown", "unsupported"):
            raise ValueError(
                "MHC class must be supplied or predicted by an allocated identity task"
            )
        pooled, register_info = [], []
        fast_diag = bool(getattr(self, "_fast_train_diagnostics", False))
        selected_assay = self.assay_selection(row)
        selected_tcell = self.tcell_selection(row)
        fast_single_assay = fast_diag and selected_assay is not None
        fast_single_tcell = (
            fast_diag
            and self.config.tcell_staged
            and (self.config.tcell_ordinal_loss_weight == 0.0 or row.tcell_intensity is None)
            and selected_tcell is not None
        )
        panel = (
            {selected_assay.key: []}
            if fast_single_assay
            else {
                track.key: []
                for track in self.config.assay_tracks
                if track.endpoint == row.endpoint
            }
        )
        tcell_panel = (
            {selected_tcell.key: []}
            if (fast_single_tcell and row.endpoint == "tcell_response")
            else {
                track.key: []
                for track in self.config.tcell_tracks
                if row.endpoint == "tcell_response"
            }
        )
        if (
            row.endpoint == "tcell_response"
            and selected_tcell is not None
            and selected_tcell.key not in tcell_panel
        ):
            tcell_panel[selected_tcell.key] = []
        tcell_intensity_panel = (
            {}
            if fast_single_tcell
            else {
                track.key: []
                for track in self.config.tcell_tracks
                if row.endpoint == "tcell_response"
            }
        )
        staged = self.staged_elution and row.endpoint == "elution_observation"
        tail_probs = list(species["mhc1"].probabilities) + list(species["mhc2"].probabilities)
        if "mhc_pairing" in self.config.auxiliary_context:
            tail_probs.extend(auxiliary["mhc_pairing"].probabilities)
        tail_probs_tuple = tuple(tail_probs)
        staged_elut_cache = (
            batch_caches.get("staged_elut")
            if (
                staged
                and batch_caches is not None
                and not (junction_variants and len(junction_variants) > 1)
            )
            else None
        )
        all_staged_cached = staged_elut_cache is not None and all(
            (id(row), mhc.groove1, mhc.groove2, ("I", "II")[idx], tail_probs_tuple)
            in staged_elut_cache
            for idx, w in enumerate(class_field.probabilities)
            if w != 0
        )
        contextual = endpoint_spec(row.endpoint).route != "pmhc"
        if contextual and not all_staged_cached:
            ctx_key = (
                tuple(tuple(species[r].probabilities) for r in self.config.context_species),
                species["apc"].value,
            )
            if row_context_cache is not None and ctx_key in row_context_cache:
                context = row_context_cache[ctx_key]
            else:
                context = (
                    self._tcell_context(row, encoded, species, components, auxiliary, cell)
                    if tcell_panel
                    else self._context(row, encoded, species, components, auxiliary, cell)
                )
                if row_context_cache is not None:
                    row_context_cache[ctx_key] = context
        else:
            ctx_key = None
            context = None
        processing_context = context
        if staged and self.harmonized_apc and context is not None:
            start, stop = self.apc_context_slice
            processing_context = torch.cat([context[:start], context[stop:]])
        static_tail = None
        pocket_vec = None
        pmhc_hidden_cache = batch_caches.get("pmhc_hidden") if batch_caches is not None else None
        assay_score_cache = batch_caches.get("assay_score") if batch_caches is not None else None
        elut_pmhc_res_cache = (
            batch_caches.get("elut_pmhc_res") if batch_caches is not None else None
        )
        hl_head_cache = batch_caches.get("hl_head") if batch_caches is not None else None
        elut_ab_mlp_cache = batch_caches.get("elut_ab_mlp") if batch_caches is not None else None
        spec = endpoint_spec(row.endpoint)
        for index, weight in enumerate(class_field.probabilities):
            if weight == 0:
                continue
            mhc_class = ("I", "II")[index]
            if mhc_class not in self.config.mhc_classes:
                raise ValueError("effective class is outside this checkpoint's supported branches")
            register_candidates = self._register_candidates(row.peptide, mhc_class)
            geom_params = self._groove_geom_params(
                encoded, mhc, mhc_class, batch_caches=batch_caches
            )
            geom_beta_scale = geom_params["reg_beta_scale"] if geom_params is not None else None
            if all_staged_cached:
                scores, value, attention, entropy_val, terms = staged_elut_cache[
                    (id(row), mhc.groove1, mhc.groove2, mhc_class, tail_probs_tuple)
                ]
                pooled.append(value if weight == 1.0 else weight * value)
                register_info.append(
                    {
                        "class": mhc_class,
                        "class_probability": weight,
                        "flank_representation": self.config.peptide_context,
                        "starts": [x[0] for x in register_candidates],
                        "weights": attention,
                        "candidate_scores": scores,
                        "pooling": (
                            "thermodynamic_logsumexp"
                            if self.config.register_pooling_mode == "thermodynamic"
                            else "normalized_logsumexp_model_units"
                        ),
                        "direction": spec.register_direction,
                        "entropy": entropy_val,
                        "elution_terms": terms,
                    }
                )
                continue
            same_chain = mhc_grooves_on_same_chain(mhc, mhc_class)
            topo_override = (
                self.config.groove_topology_embedding
                and mhc.grooves_on_same_chain is not None
                and same_chain != (mhc_class == "I")
            )
            cache_key = (row.peptide, mhc.groove1, mhc.groove2, mhc_class)
            allele_key = (mhc.groove1, mhc.groove2, mhc_class)
            hidden_key = (
                (row.peptide, mhc.groove1, mhc.groove2, mhc_class, tail_probs_tuple, same_chain)
                if topo_override
                else (row.peptide, mhc.groove1, mhc.groove2, mhc_class, tail_probs_tuple)
            )
            if (
                not topo_override
                and pmhc_hidden_cache is not None
                and hidden_key in pmhc_hidden_cache
            ):
                hidden = pmhc_hidden_cache[hidden_key]
            else:
                if static_tail is None:
                    static_tail = torch.cat(
                        [encoded[mhc.groove1], encoded[mhc.groove2], self._tensor(tail_probs)]
                    )
                if self.config.groove_pocket_pool and pocket_vec is None:
                    g_key = (mhc.groove1, mhc.groove2, 1 if same_chain else 0)
                    pocket_vec = (
                        pocket_cache[g_key]
                        if (
                            not topo_override and pocket_cache is not None and g_key in pocket_cache
                        )
                        else self._groove_pocket_vector(
                            self._groove_states(
                                mhc.groove1,
                                mhc.groove2,
                                token_states,
                                mhc_class=mhc_class,
                                same_chain=same_chain,
                            )
                        )
                    )
                candidate_vectors = (
                    interaction_cache[cache_key]
                    if (
                        not topo_override
                        and interaction_cache is not None
                        and cache_key in interaction_cache
                    )
                    else self._interaction_candidates(
                        row.peptide, mhc, register_candidates, token_states, mhc_class=mhc_class
                    )
                )
                hidden = self.pmhc_fusion(
                    torch.cat(
                        [
                            candidate_vectors,
                            static_tail.unsqueeze(0).expand(len(register_candidates), -1),
                        ],
                        dim=-1,
                    )
                )
                if self.config.pmhc_pfr_conditioning:
                    hidden = hidden + self.pmhc_pfr_mlp(
                        self._pfr_features(
                            row.peptide,
                            register_candidates,
                            token_states,
                            open_n=geom_params["open_n"] if geom_params is not None else None,
                            open_c=geom_params["open_c"] if geom_params is not None else None,
                        )
                    )
                if pocket_vec is not None:
                    hidden = hidden + pocket_vec.unsqueeze(0)
                if self.config.imgt_pocket_allele_encoder and hasattr(
                    self, "imgt_pocket_allele_encoder"
                ):
                    allele_enc_cache = (
                        batch_caches.get("allele_enc") if batch_caches is not None else None
                    )
                    if allele_enc_cache is not None and allele_key in allele_enc_cache:
                        al_enc = allele_enc_cache[allele_key]
                    else:
                        pan_ids = torch.tensor(
                            imgt_pan_class_aa_ids(mhc.groove1, mhc.groove2, mhc_class),
                            dtype=torch.long,
                            device=hidden.device,
                        )
                        al_enc = self.imgt_pocket_allele_encoder(pan_ids, mhc_class)
                    hidden = hidden + al_enc.unsqueeze(0)
                if self.config.groove_topology_embedding:
                    hidden = hidden + self.pmhc_topology_emb.weight[1 if same_chain else 0].to(
                        dtype=hidden.dtype
                    ).unsqueeze(0)
                if self.config.pmhc_refine:
                    hidden = hidden + self.pmhc_refine(hidden)
            if contextual and not staged and not tcell_panel:
                assert context is not None
                hidden = self.context_fusion(
                    torch.cat([hidden, context.expand(len(hidden), -1)], -1)
                )
            spec = endpoint_spec(row.endpoint)
            use_biophys = self.config.pmhc_biophysics_core and hasattr(self, "biophysics_core")
            has_any_dg = self.config.direct_pocket_bilinear or self.config.unified_pocket_bilinear
            has_any_stab_pb = (
                self.config.stability_pocket_bilinear or self.config.unified_pocket_bilinear
            )
            has_any_elut_pb = (
                self.config.elution_pocket_bilinear or self.config.unified_pocket_bilinear
            )
            need_direct_dg = (
                staged
                or tcell_panel
                or row.endpoint in self.assay_endpoints
                or (row.endpoint in KINETIC_ENDPOINTS and (has_any_stab_pb or use_biophys))
            )
            if need_direct_dg and (has_any_dg or geom_params is not None):
                dg_cache = batch_caches.get("direct_dg") if batch_caches is not None else None
                if dg_cache is not None and cache_key in dg_cache and not topo_override:
                    direct_dg = dg_cache[cache_key]
                else:
                    direct_dg = (
                        self._direct_pocket_energy(
                            mhc, register_candidates, mhc_class, hidden.device
                        )
                        if has_any_dg
                        else None
                    )
                    if geom_params is not None:
                        dg_geom = self._groove_geom_dg(
                            row.peptide,
                            register_candidates,
                            geom_params,
                            hidden.device,
                            direct_dg.dtype if direct_dg is not None else hidden.dtype,
                        )
                        direct_dg = dg_geom if direct_dg is None else (direct_dg + dg_geom)
            else:
                direct_dg = None
            need_stab_pb = has_any_stab_pb and (
                row.endpoint in KINETIC_ENDPOINTS
                or (use_biophys and row.endpoint in self.assay_endpoints)
                or (staged and (self.elution_stability or use_biophys))
                or (
                    tcell_panel
                    and self.config.tcell_staged
                    and ("half_life" in self.heads or use_biophys)
                )
            )
            if need_stab_pb:
                spb_cache = batch_caches.get("stability_pb") if batch_caches is not None else None
                stab_pb = (
                    spb_cache[cache_key]
                    if spb_cache is not None and cache_key in spb_cache
                    else self._stability_pocket_bilinear_scores(
                        mhc, register_candidates, mhc_class, hidden.device
                    )
                )
            else:
                stab_pb = None
            bio_lat = (
                self.biophysics_core.intrinsic_latents(
                    hidden, direct_dg=direct_dg, stability_pb=stab_pb
                )
                if use_biophys
                else None
            )
            if bio_lat is not None and self.training:
                buf = getattr(self, "_last_biophysics_latents", None)
                if buf is not None:
                    buf.append(bio_lat)

            def _biophys_dg_for_ep(ep_name: str, _bio_lat=bio_lat) -> torch.Tensor:
                assert _bio_lat is not None
                if ep_name == "qualitative_binding":
                    return (_bio_lat["log10_kd"] - 2.7) / 1.5
                return self.biophysics_core.encode_physical(ep_name, _bio_lat["log10_kd"])

            pre_hl_base = (
                hl_head_cache[hidden_key]
                if (hl_head_cache is not None and hidden_key in hl_head_cache)
                else None
            )
            pre_elut_pmhc_res = (
                elut_pmhc_res_cache[hidden_key]
                if (elut_pmhc_res_cache is not None and hidden_key in elut_pmhc_res_cache)
                else None
            )
            terms = None
            if staged:
                precomputed_affinity = None
                if self.config.elution_shared_processing or direct_dg is not None or use_biophys:
                    aff_ep = self.config.elution_affinity_endpoint
                    assert aff_ep is not None
                    if use_biophys:
                        precomputed_affinity = self.assay_layer.score_from_dg(
                            _biophys_dg_for_ep(aff_ep), aff_ep
                        )
                    else:
                        precomputed_affinity = (
                            assay_score_cache[(aff_ep, hidden_key)]
                            if (
                                assay_score_cache is not None
                                and (aff_ep, hidden_key) in assay_score_cache
                            )
                            else self.assay_layer.score(hidden, aff_ep)
                        )
                        if direct_dg is not None:
                            precomputed_affinity = (
                                precomputed_affinity
                                + self.assay_layer.signed_scale(aff_ep) * direct_dg
                            )
                    precomputed_affinity = self._apply_elution_affinity_grad_scale(
                        precomputed_affinity
                    )
                staged_bio_stab = (
                    self.biophysics_core.predict_kinetic_encoded(
                        "half_life", bio_lat, mhc_class, include_assay_offset=False
                    )
                    if (self.elution_stability and use_biophys and bio_lat is not None)
                    else None
                )

                junc_attn_weights = None
                if junction_variants and len(junction_variants) > 1:
                    proc_list, sel_list, det_pool_list = [], [], []
                    state_diag_list, junc_terms_list, shared_terms_list = [], [], []
                    for row_m in junction_variants:
                        ctx_m = self._context(row_m, encoded, species, components, auxiliary, cell)
                        if self.harmonized_apc:
                            start_s, stop_s = self.apc_context_slice
                            pctx_m = torch.cat([ctx_m[:start_s], ctx_m[stop_s:]])
                        else:
                            pctx_m = ctx_m
                        cp_m, sel_m, sd_m, jt_m, st_m = self._eval_staged_processing(
                            row_m,
                            pctx_m,
                            mhc,
                            encoded,
                            token_states,
                            register_candidates,
                            mhc_class,
                            components,
                            cell,
                            hidden,
                            precomputed_affinity,
                            precomputed_stability=staged_bio_stab,
                            batch_caches=batch_caches,
                            row_proc_cache=row_proc_cache,
                            proc_cache_key=(id(row_m), mhc_class, ctx_key),
                        )
                        proc_list.append(cp_m)
                        sel_list.append(sel_m)
                        state_diag_list.append(sd_m)
                        junc_terms_list.append(jt_m)
                        shared_terms_list.append(st_m)
                        if st_m is not None and "selection_detached_pool" in st_m:
                            det_pool_list.append(st_m["selection_detached_pool"])

                    proc_stack = torch.stack(proc_list, dim=0)
                    tau = float(self.config.candidate_junction_temp)
                    prior_t = torch.tensor(
                        junction_prior
                        if junction_prior is not None
                        else [1.0 / len(proc_list)] * len(proc_list),
                        dtype=proc_stack.dtype,
                        device=proc_stack.device,
                    )
                    log_prior = torch.log(prior_t.clamp_min(1e-12))
                    # Normalized logmeanexp: zero log(M) bag-size inflation
                    scaled_logits = log_prior + proc_stack / tau
                    class_processing = tau * torch.logsumexp(scaled_logits, dim=0)
                    junc_attn = torch.softmax(scaled_logits, dim=0)
                    fast_diag = bool(getattr(self, "_fast_train_diagnostics", False))
                    junc_attn_weights = None if fast_diag else junc_attn.detach().tolist()
                    if any(s is not None for s in sel_list):
                        sel_stack = torch.stack(
                            [
                                s if s is not None else hidden.new_zeros(len(register_candidates))
                                for s in sel_list
                            ],
                            dim=0,
                        )
                        selection = torch.einsum("m,mr->r", junc_attn, sel_stack)
                    else:
                        selection = None
                    best_m = 0 if fast_diag else int(torch.argmax(junc_attn).item())
                    state_diagnostics = state_diag_list[best_m]
                    junction_terms = junc_terms_list[best_m]
                    shared_terms = (
                        dict(shared_terms_list[best_m])
                        if shared_terms_list[best_m] is not None
                        else None
                    )
                    if shared_terms is not None and len(det_pool_list) == len(proc_list):
                        shared_terms["selection_detached_pool"] = torch.sum(
                            junc_attn * torch.stack(det_pool_list, dim=0)
                        )
                else:
                    assert processing_context is not None
                    (
                        class_processing,
                        selection,
                        state_diagnostics,
                        junction_terms,
                        shared_terms,
                    ) = self._eval_staged_processing(
                        row,
                        processing_context,
                        mhc,
                        encoded,
                        token_states,
                        register_candidates,
                        mhc_class,
                        components,
                        cell,
                        hidden,
                        precomputed_affinity,
                        precomputed_stability=staged_bio_stab,
                        batch_caches=batch_caches,
                        row_proc_cache=row_proc_cache,
                        proc_cache_key=(id(row), mhc_class, ctx_key),
                    )
                epb_cache = batch_caches.get("elution_pb") if batch_caches is not None else None
                elut_direct_res = (
                    epb_cache[cache_key]
                    if (has_any_elut_pb and epb_cache is not None and cache_key in epb_cache)
                    else self._elution_pocket_bilinear_scores(
                        mhc, register_candidates, mhc_class, hidden.device
                    )
                )
                staged_stab = (
                    staged_bio_stab
                    if (self.elution_stability and use_biophys)
                    else self._half_life_intrinsic_scores(
                        hidden,
                        direct_dg,
                        stab_pb,
                        mhc_class,
                        detach_pocket=True,
                        precomputed_base=pre_hl_base,
                    )
                    if (self.elution_stability and self.config.stability_pocket_bilinear)
                    else pre_hl_base
                    if self.elution_stability
                    else None
                )
                if self.config.composable_processing_pathways:
                    from .shared_processing import resolve_composable_pathway_gates

                    cg_s, tg_s, lg_s, _, _ = resolve_composable_pathway_gates(row.context)
                    exo_loading: bool | float = max(cg_s, tg_s, lg_s)
                else:
                    exo_loading = bool(
                        self.config.exogenous_loading_bypass
                        and row.context.delivery in ("peptide", "preformed_pmhc")
                    )
                scores, value, attention, terms = self._staged_elution(
                    hidden,
                    class_processing,
                    selection,
                    precomputed_affinity=precomputed_affinity,
                    mhc_class=mhc_class,
                    elution_direct_res=elut_direct_res,
                    precomputed_stability=staged_stab,
                    precomputed_pmhc_res=pre_elut_pmhc_res,
                    exogenous_loading=exo_loading,
                    beta_scale=geom_beta_scale,
                )
                if self.config.elution_mhc_abundance:
                    ab_g_key = (mhc.groove1, mhc.groove2)
                    mhc_abund = (
                        elut_ab_mlp_cache[ab_g_key]
                        if (elut_ab_mlp_cache is not None and ab_g_key in elut_ab_mlp_cache)
                        else self.elution_mhc_abundance_mlp(
                            torch.cat([encoded[mhc.groove1], encoded[mhc.groove2]], dim=-1)
                        ).squeeze(-1)
                    )
                    if self.config.imgt_allele_assay_offset and hasattr(
                        self, "elution_mhc_abundance_pocket"
                    ):
                        ab_cache = (
                            batch_caches.get("elut_ab_pocket") if batch_caches is not None else None
                        )
                        ab_off = (
                            ab_cache[allele_key]
                            if ab_cache is not None and allele_key in ab_cache
                            else self._pocket_scalar_offset(
                                self.elution_mhc_abundance_pocket, mhc, mhc_class, hidden.device
                            )
                        )
                        mhc_abund = mhc_abund + ab_off.to(dtype=mhc_abund.dtype)
                    value = value + mhc_abund
                    terms["mhc_abundance"] = mhc_abund
                if state_diagnostics is not None:
                    terms["apc_state"] = state_diagnostics
                if junction_terms is not None:
                    terms["junction_processing"] = junction_terms
                if shared_terms is not None:
                    terms["shared_processing"] = shared_terms
                if junc_attn_weights is not None:
                    terms["candidate_junction_weights"] = junc_attn_weights
            elif tcell_panel:
                assert context is not None
                track_outputs = (
                    None
                    if fast_single_tcell
                    else self.tcell_assay_layer(
                        torch.cat([hidden, context.expand(len(hidden), -1)], -1)
                    )
                )
                if self.config.tcell_staged:
                    pep_st = token_states[row.peptide]
                    n_rc_t = len(register_candidates)
                    if mhc_class != "II" and all(len(c) >= 6 for _, c, _ in register_candidates):
                        # Contiguous Class I bulge slice P4..P(Omega-2): zero H2D index copies!
                        b_means = []
                        b_maxs = []
                        for start_pos, core_seq, _ in register_candidates:
                            sel_st = pep_st[start_pos + 3 : start_pos + len(core_seq) - 1]
                            b_means.append(sel_st.mean(dim=0))
                            b_maxs.append(sel_st.max(dim=0).values)
                        bulge_mean = torch.stack(b_means, dim=0)
                        bulge_max = torch.stack(b_maxs, dim=0)
                    else:
                        idx_lists = [
                            [
                                start_pos + idx
                                for idx in tcr_facing_indices(len(core_seq), mhc_class)
                            ]
                            for start_pos, core_seq, _ in register_candidates
                        ]
                        k_first = len(idx_lists[0]) if idx_lists else 0
                        if k_first > 0 and all(len(il) == k_first for il in idx_lists):
                            flat_i = [v for il in idx_lists for v in il]
                            idx_t = torch.tensor(flat_i, dtype=torch.long, device=pep_st.device)
                            sel_all = pep_st.index_select(0, idx_t).view(n_rc_t, k_first, -1)
                            bulge_mean = sel_all.mean(dim=1)
                            bulge_max = sel_all.max(dim=1).values
                        else:
                            b_means, b_maxs = [], []
                            for il in idx_lists:
                                sel_st = pep_st.index_select(
                                    0, torch.tensor(il, dtype=torch.long, device=pep_st.device)
                                )
                                b_means.append(sel_st.mean(dim=0))
                                b_maxs.append(sel_st.max(dim=0).values)
                            bulge_mean = torch.stack(b_means, dim=0)
                            bulge_max = torch.stack(b_maxs, dim=0)
                    phys8 = tcr_bulge_physicochem(
                        register_candidates, mhc_class, device=hidden.device, dtype=hidden.dtype
                    )
                    thymic_vec = (
                        hidden.new_tensor(
                            thymic_foreignness_vector(
                                row.peptide, index=getattr(self, "_thymic_index", None)
                            )
                        )
                        if self.config.tcell_thymic_tolerance
                        else None
                    )
                    aff_ep = self.config.elution_affinity_endpoint or (
                        "ic50"
                        if "ic50" in self.assay_endpoints
                        else (self.assay_endpoints[0] if self.assay_endpoints else None)
                    )
                    if use_biophys and aff_ep is not None and self.assay_endpoints:
                        aff_raw = self.assay_layer.score_from_dg(_biophys_dg_for_ep(aff_ep), aff_ep)
                    else:
                        aff_raw = (
                            assay_score_cache[(aff_ep, hidden_key)]
                            if (
                                aff_ep is not None
                                and assay_score_cache is not None
                                and (aff_ep, hidden_key) in assay_score_cache
                            )
                            else self.assay_layer.score(hidden, aff_ep)
                            if aff_ep is not None and self.assay_endpoints
                            else None
                        )
                        if aff_raw is not None and direct_dg is not None:
                            aff_raw = aff_raw + self.assay_layer.signed_scale(aff_ep) * direct_dg
                    det_aff = aff_raw.detach() if aff_raw is not None else None
                    det_stab = (
                        self.biophysics_core.predict_kinetic_encoded(
                            "half_life", bio_lat, mhc_class, include_assay_offset=False
                        ).detach()
                        if use_biophys and bio_lat is not None
                        else self._half_life_intrinsic_scores(
                            hidden,
                            direct_dg,
                            stab_pb,
                            mhc_class,
                            detach_pocket=True,
                            precomputed_base=pre_hl_base,
                        ).detach()
                        if "half_life" in self.heads
                        else None
                    )
                    if self.config.tcell_register_aligned_supply:
                        if det_aff is not None:
                            pooled_aff, aff_attn = self._pool_registers(
                                det_aff, -1, mhc_class=mhc_class
                            )
                        else:
                            pooled_aff = None
                            aff_attn = hidden.new_full((len(hidden),), 1.0 / max(1, len(hidden)))
                        pooled_stab = (
                            self._pool_registers(det_stab, 1, mhc_class=mhc_class)[0]
                            if det_stab is not None
                            else None
                        )
                        pooled_pres = None
                        if self.staged_elution and self.has_cellular:
                            tcell_nf_cache = (
                                batch_caches.get("tcell_nf_pres")
                                if batch_caches is not None
                                else None
                            )
                            tcell_nf_key = (
                                id(row),
                                mhc.groove1,
                                mhc.groove2,
                                mhc_class,
                                tail_probs_tuple,
                            )
                            if tcell_nf_cache is not None and tcell_nf_key in tcell_nf_cache:
                                pooled_pres = tcell_nf_cache[tcell_nf_key]
                            else:
                                with torch.no_grad():
                                    nf_row = self._tcell_presentation_row(row)
                                    nf_ctx = self._context(
                                        nf_row, encoded, species, components, auxiliary, cell
                                    )
                                    if self.harmonized_apc:
                                        s_s, e_s = self.apc_context_slice
                                        nf_pctx = torch.cat([nf_ctx[:s_s], nf_ctx[e_s:]])
                                    else:
                                        nf_pctx = nf_ctx
                                    nf_cp, nf_sel, _, _, _ = self._eval_staged_processing(
                                        nf_row,
                                        nf_pctx,
                                        mhc,
                                        encoded,
                                        token_states,
                                        register_candidates,
                                        mhc_class,
                                        components,
                                        cell,
                                        hidden,
                                        det_aff,
                                        batch_caches=batch_caches,
                                        row_proc_cache=row_proc_cache,
                                        proc_cache_key=("tcell_nf", id(row), mhc_class, ctx_key),
                                    )
                                    epb_cache_nf = (
                                        batch_caches.get("elution_pb")
                                        if batch_caches is not None
                                        else None
                                    )
                                    nf_elut_direct_res = (
                                        epb_cache_nf[cache_key]
                                        if (
                                            (
                                                self.config.elution_pocket_bilinear
                                                or self.config.unified_pocket_bilinear
                                            )
                                            and epb_cache_nf is not None
                                            and cache_key in epb_cache_nf
                                        )
                                        else self._elution_pocket_bilinear_scores(
                                            mhc, register_candidates, mhc_class, hidden.device
                                        )
                                    )
                                    if self.config.composable_processing_pathways:
                                        from .shared_processing import (
                                            resolve_composable_pathway_gates,
                                        )

                                        cg_n, tg_n, lg_n, _, _ = resolve_composable_pathway_gates(
                                            row.context
                                        )
                                        nf_exo_loading: bool | float = max(cg_n, tg_n, lg_n)
                                    else:
                                        nf_exo_loading = bool(
                                            self.config.exogenous_loading_bypass
                                            and row.context.delivery
                                            in ("peptide", "preformed_pmhc")
                                        )
                                    _, nf_val, _, _ = self._staged_elution(
                                        hidden,
                                        nf_cp,
                                        nf_sel,
                                        precomputed_affinity=det_aff,
                                        mhc_class=mhc_class,
                                        elution_direct_res=nf_elut_direct_res,
                                        precomputed_stability=det_stab,
                                        precomputed_pmhc_res=(
                                            pre_elut_pmhc_res.detach()
                                            if pre_elut_pmhc_res is not None
                                            else None
                                        ),
                                        exogenous_loading=nf_exo_loading,
                                    )
                                    if self.config.elution_mhc_abundance:
                                        ab_g_key = (mhc.groove1, mhc.groove2)
                                        nf_abund = (
                                            elut_ab_mlp_cache[ab_g_key].detach()
                                            if (
                                                elut_ab_mlp_cache is not None
                                                and ab_g_key in elut_ab_mlp_cache
                                            )
                                            else self.elution_mhc_abundance_mlp(
                                                torch.cat(
                                                    [encoded[mhc.groove1], encoded[mhc.groove2]],
                                                    -1,
                                                )
                                            ).squeeze(-1)
                                        )
                                        if self.config.imgt_allele_assay_offset and hasattr(
                                            self, "elution_mhc_abundance_pocket"
                                        ):
                                            ab_cache_nf = (
                                                batch_caches.get("elut_ab_pocket")
                                                if batch_caches is not None
                                                else None
                                            )
                                            ab_off_nf = (
                                                ab_cache_nf[allele_key]
                                                if ab_cache_nf is not None
                                                and allele_key in ab_cache_nf
                                                else self._pocket_scalar_offset(
                                                    self.elution_mhc_abundance_pocket,
                                                    mhc,
                                                    mhc_class,
                                                    hidden.device,
                                                )
                                            )
                                            nf_abund = nf_abund + ab_off_nf.to(dtype=nf_abund.dtype)
                                        nf_val = nf_val + nf_abund
                                    pooled_pres = nf_val.detach()
                        elif self.config.elution_pmhc_residual and hasattr(
                            self, "elution_pmhc_mlp"
                        ):
                            cls_oh_tc = (
                                self._class_one_hot[0 if mhc_class == "I" else 1]
                                .to(dtype=hidden.dtype)
                                .unsqueeze(0)
                                .expand(len(hidden), -1)
                            )
                            det_pres_reg = (
                                self.elution_pmhc_mlp(torch.cat([hidden, cls_oh_tc], -1))
                                .squeeze(-1)
                                .detach()
                            )
                            pooled_pres = (aff_attn.detach() * det_pres_reg).sum()
                        if (
                            self.config.tcell_bio_context
                            and self.config.allow_runtime_provenance_enrichment
                            and (
                                row.context.delivery == "unknown"
                                or row.context.in_vivo_exposure is None
                                or row.context.culture_protocol is None
                                or row.context.apc_context is None
                            )
                        ):
                            from ..data.tcell_context_mapping import (
                                enrich_tcell_observation_context,
                            )

                            tc_row_ctx = enrich_tcell_observation_context(row).context
                        else:
                            tc_row_ctx = row.context
                        pos_by_track, recog_pooled, tcr_pooled, sup_pooled, tcr_raw = (
                            self.tcell_staged_head.score_aligned(
                                bulge_mean,
                                bulge_max,
                                phys8,
                                aff_attn,
                                mhc_class=mhc_class,
                                pooled_affinity=pooled_aff,
                                pooled_stability=pooled_stab,
                                pooled_presentation=pooled_pres,
                                context=context,
                                thymic_features=thymic_vec,
                                tcr_drop_prob=float(getattr(self, "_tcell_tcr_drop_prob", 0.0)),
                                return_raw=True,
                                only_track=selected_tcell if fast_single_tcell else None,
                                extra_track=(
                                    selected_tcell
                                    if (
                                        not fast_single_tcell
                                        and selected_tcell is not None
                                        and selected_tcell not in self.config.tcell_tracks
                                    )
                                    else None
                                ),
                                allow_unknown_track=self.config.tcell_unknown_track_fallback,
                                row_context=tc_row_ctx,
                                row_track=selected_tcell,
                            )
                        )
                        scores = recog_pooled.expand(len(hidden))
                        value = recog_pooled
                        attention = aff_attn
                        terms = {
                            "tcell_recognition": recog_pooled,
                            "tcr_bulge_propensity": tcr_pooled,
                            "tcr_raw_propensity": tcr_raw,
                            "tcell_pmhc_supply": sup_pooled,
                        }
                        if "__tcell_multimer_binding__" in pos_by_track:
                            terms["tcell_multimer_binding"] = pos_by_track[
                                "__tcell_multimer_binding__"
                            ]
                        if "__tcell_functional_response__" in pos_by_track:
                            terms["tcell_functional_response"] = pos_by_track[
                                "__tcell_functional_response__"
                            ]
                        if fast_single_tcell:
                            tcell_panel[selected_tcell.key].append(
                                weight * pos_by_track[selected_tcell.key]
                            )
                        else:
                            assert track_outputs is not None
                            for key, values in track_outputs.items():
                                positivity = pos_by_track[key]
                                ordinal = torch.stack(
                                    [
                                        self._pool_registers(
                                            values["conditional_intensity"][:, level],
                                            spec.register_direction,
                                            mhc_class=mhc_class,
                                        )[0]
                                        for level in range(
                                            values["conditional_intensity"].shape[-1]
                                        )
                                    ]
                                )
                                tcell_panel[key].append(weight * positivity)
                                tcell_intensity_panel[key].append(weight * ordinal)
                            if (
                                selected_tcell is not None
                                and selected_tcell.key not in track_outputs
                                and selected_tcell.key in pos_by_track
                            ):
                                tcell_panel[selected_tcell.key].append(
                                    weight * pos_by_track[selected_tcell.key]
                                )
                    else:
                        det_pres = None
                        if self.config.elution_pmhc_residual and hasattr(self, "elution_pmhc_mlp"):
                            cls_oh_tc = (
                                self._class_one_hot[0 if mhc_class == "I" else 1]
                                .to(dtype=hidden.dtype)
                                .unsqueeze(0)
                                .expand(len(hidden), -1)
                            )
                            det_pres = (
                                self.elution_pmhc_mlp(torch.cat([hidden, cls_oh_tc], -1))
                                .squeeze(-1)
                                .detach()
                            )
                        if (
                            self.config.tcell_bio_context
                            and self.config.allow_runtime_provenance_enrichment
                            and (
                                row.context.delivery == "unknown"
                                or row.context.in_vivo_exposure is None
                                or row.context.culture_protocol is None
                                or row.context.apc_context is None
                            )
                        ):
                            from ..data.tcell_context_mapping import (
                                enrich_tcell_observation_context,
                            )

                            tc_row_ctx = enrich_tcell_observation_context(row).context
                        else:
                            tc_row_ctx = row.context
                        pos_by_track, recog_scores, tcr_scores, sup_scores, tcr_raw_scores = (
                            self.tcell_staged_head.score_registers(
                                hidden,
                                bulge_mean,
                                bulge_max,
                                phys8,
                                mhc_class=mhc_class,
                                detached_affinity=det_aff,
                                detached_stability=det_stab,
                                detached_presentation=det_pres,
                                context=context,
                                thymic_features=thymic_vec,
                                tcr_drop_prob=float(getattr(self, "_tcell_tcr_drop_prob", 0.0)),
                                return_raw=True,
                                only_track=selected_tcell if fast_single_tcell else None,
                                extra_track=(
                                    selected_tcell
                                    if (
                                        not fast_single_tcell
                                        and selected_tcell is not None
                                        and selected_tcell not in self.config.tcell_tracks
                                    )
                                    else None
                                ),
                                allow_unknown_track=self.config.tcell_unknown_track_fallback,
                                row_context=tc_row_ctx,
                                row_track=selected_tcell,
                            )
                        )
                        scores = recog_scores
                        value, attention = self._pool_registers(
                            scores, spec.register_direction, mhc_class=mhc_class
                        )
                        recog_pooled, _ = self._pool_registers(
                            recog_scores, spec.register_direction, mhc_class=mhc_class
                        )
                        tcr_pooled, _ = self._pool_registers(
                            tcr_scores, spec.register_direction, mhc_class=mhc_class
                        )
                        tcr_raw_pooled, _ = self._pool_registers(
                            tcr_raw_scores, spec.register_direction, mhc_class=mhc_class
                        )
                        sup_pooled, _ = self._pool_registers(
                            sup_scores, spec.register_direction, mhc_class=mhc_class
                        )
                        terms = {
                            "tcell_recognition": recog_pooled,
                            "tcr_bulge_propensity": tcr_pooled,
                            "tcr_raw_propensity": tcr_raw_pooled,
                            "tcell_pmhc_supply": sup_pooled,
                        }
                        if "__tcell_multimer_binding__" in pos_by_track:
                            mm_p, _ = self._pool_registers(
                                pos_by_track["__tcell_multimer_binding__"],
                                spec.register_direction,
                                mhc_class=mhc_class,
                            )
                            terms["tcell_multimer_binding"] = mm_p
                        if "__tcell_functional_response__" in pos_by_track:
                            fn_p, _ = self._pool_registers(
                                pos_by_track["__tcell_functional_response__"],
                                spec.register_direction,
                                mhc_class=mhc_class,
                            )
                            terms["tcell_functional_response"] = fn_p
                        if fast_single_tcell:
                            positivity, _ = self._pool_registers(
                                pos_by_track[selected_tcell.key],
                                spec.register_direction,
                                mhc_class=mhc_class,
                            )
                            tcell_panel[selected_tcell.key].append(weight * positivity)
                        else:
                            assert track_outputs is not None
                            for key, values in track_outputs.items():
                                positivity, _ = self._pool_registers(
                                    pos_by_track[key],
                                    spec.register_direction,
                                    mhc_class=mhc_class,
                                )
                                ordinal = torch.stack(
                                    [
                                        self._pool_registers(
                                            values["conditional_intensity"][:, level],
                                            spec.register_direction,
                                            mhc_class=mhc_class,
                                        )[0]
                                        for level in range(
                                            values["conditional_intensity"].shape[-1]
                                        )
                                    ]
                                )
                                tcell_panel[key].append(weight * positivity)
                                tcell_intensity_panel[key].append(weight * ordinal)
                            if (
                                selected_tcell is not None
                                and selected_tcell.key not in track_outputs
                                and selected_tcell.key in pos_by_track
                            ):
                                positivity, _ = self._pool_registers(
                                    pos_by_track[selected_tcell.key],
                                    spec.register_direction,
                                    mhc_class=mhc_class,
                                )
                                tcell_panel[selected_tcell.key].append(weight * positivity)
                else:
                    # Diagnostics use a registry-stable reference track so the observed
                    # output descriptor cannot alter biological computation or attention.
                    assert track_outputs is not None
                    diagnostic_key = next(iter(tcell_panel))
                    scores = track_outputs[diagnostic_key]["positivity"]
                    value, attention = self._pool_registers(
                        scores, spec.register_direction, mhc_class=mhc_class
                    )
                    for key, values in track_outputs.items():
                        positivity, _ = self._pool_registers(
                            values["positivity"],
                            spec.register_direction,
                            mhc_class=mhc_class,
                        )
                        ordinal = torch.stack(
                            [
                                self._pool_registers(
                                    values["conditional_intensity"][:, level],
                                    spec.register_direction,
                                    mhc_class=mhc_class,
                                )[0]
                                for level in range(values["conditional_intensity"].shape[-1])
                            ]
                        )
                        tcell_panel[key].append(weight * positivity)
                        tcell_intensity_panel[key].append(weight * ordinal)
            else:
                if use_biophys and bio_lat is not None and row.endpoint in KINETIC_ENDPOINTS:
                    tm0_off = (
                        self._pocket_scalar_offset(
                            self.biophysics_core.tm0_pocket, mhc, mhc_class, hidden.device
                        )
                        if row.endpoint == "td50"
                        else None
                    )
                    scores = self.biophysics_core.predict_kinetic_encoded(
                        row.endpoint,
                        bio_lat,
                        mhc_class,
                        row=row,
                        tm0_allele_offset=tm0_off,
                        include_assay_offset=True,
                    )
                elif use_biophys and row.endpoint in self.assay_endpoints:
                    scores = self.assay_layer.score_from_dg(
                        _biophys_dg_for_ep(row.endpoint), row.endpoint
                    )
                elif row.endpoint == "half_life" and self.config.stability_pocket_bilinear:
                    scores = self._half_life_intrinsic_scores(
                        hidden,
                        direct_dg,
                        stab_pb,
                        mhc_class,
                        detach_pocket=False,
                        precomputed_base=pre_hl_base,
                    )
                    hl_meth_off = self._half_life_method_offset(row, hidden.device, scores.dtype)
                    if hl_meth_off is not None:
                        scores = scores + hl_meth_off
                else:
                    scores = (
                        self._component_score(row.endpoint, "cellular", hidden)
                        if "cellular" in spec.parts
                        else assay_score_cache[(row.endpoint, hidden_key)]
                        if (
                            row.endpoint in self.assay_endpoints
                            and assay_score_cache is not None
                            and (row.endpoint, hidden_key) in assay_score_cache
                        )
                        else self.assay_layer.score(hidden, row.endpoint)
                        if row.endpoint in self.assay_endpoints
                        else pre_hl_base
                        if (row.endpoint == "half_life" and pre_hl_base is not None)
                        else self.heads[row.endpoint](hidden).squeeze(-1)
                    )
                if (
                    not use_biophys
                    and row.endpoint in self.assay_endpoints
                    and direct_dg is not None
                ):
                    scores = scores + self.assay_layer.signed_scale(row.endpoint) * direct_dg
                cls_off_key = f"{row.endpoint}__{mhc_class}"
                if (
                    row.endpoint in self.assay_endpoints
                    and hasattr(self, "assay_class_offset")
                    and cls_off_key in self.assay_class_offset
                ):
                    scores = scores + self.assay_class_offset[cls_off_key]
                qb_al_off = None
                if (
                    row.endpoint == "qualitative_binding"
                    and self.config.imgt_allele_assay_offset
                    and hasattr(self, "qual_binding_allele_offset")
                ):
                    qb_cache = batch_caches.get("qb_offset") if batch_caches is not None else None
                    qb_al_off = (
                        qb_cache[allele_key]
                        if qb_cache is not None and allele_key in qb_cache
                        else self._pocket_scalar_offset(
                            self.qual_binding_allele_offset, mhc, mhc_class, hidden.device
                        )
                    ).to(dtype=scores.dtype)
                if qb_al_off is not None:
                    scores = scores + qb_al_off
                value, attention = self._pool_registers(
                    scores,
                    spec.register_direction,
                    mhc_class=mhc_class,
                    beta_scale=geom_beta_scale,
                )
            if not tcell_panel or selected_tcell is not None:
                pooled.append(weight * value)
            if panel:
                cls_off_key = f"{row.endpoint}__{mhc_class}"
                cls_off = (
                    self.assay_class_offset[cls_off_key]
                    if (
                        hasattr(self, "assay_class_offset")
                        and cls_off_key in self.assay_class_offset
                    )
                    else None
                )
                qb_al_off_panel = None
                if (
                    row.endpoint == "qualitative_binding"
                    and self.config.imgt_allele_assay_offset
                    and hasattr(self, "qual_binding_allele_offset")
                ):
                    qb_cache = batch_caches.get("qb_offset") if batch_caches is not None else None
                    qb_al_off_panel = (
                        qb_cache[allele_key]
                        if qb_cache is not None and allele_key in qb_cache
                        else self._pocket_scalar_offset(
                            self.qual_binding_allele_offset, mhc, mhc_class, hidden.device
                        )
                    )
                track_score_cache = (
                    batch_caches.get("assay_track_score") if batch_caches is not None else None
                )
                precomp_track_key = (
                    (row.endpoint, selected_assay.key, hidden_key)
                    if (
                        fast_single_assay
                        and selected_assay is not None
                        and track_score_cache is not None
                    )
                    else None
                )
                if (
                    track_score_cache is not None
                    and precomp_track_key is not None
                    and precomp_track_key in track_score_cache
                ):
                    assay_scores = track_score_cache[precomp_track_key]
                    if direct_dg is not None:
                        assay_scores = assay_scores + self.assay_layer.signed_scale(
                            row.endpoint, selected_assay
                        ) * direct_dg.to(dtype=assay_scores.dtype)
                    if cls_off is not None:
                        assay_scores = assay_scores + cls_off
                    if qb_al_off_panel is not None:
                        assay_scores = assay_scores + qb_al_off_panel.to(dtype=assay_scores.dtype)
                    track_value, _ = self._pool_registers(
                        assay_scores,
                        spec.register_direction,
                        mhc_class=mhc_class,
                        beta_scale=geom_beta_scale,
                    )
                    panel[selected_assay.key].append(weight * track_value)
                else:
                    allele_repr_panel = (
                        0.5 * (encoded[mhc.groove1] + encoded[mhc.groove2])
                        if self.config.assay_head_mode == "monotone_calibrated"
                        else None
                    )
                    panel_iter = (
                        self.assay_layer.forward_from_dg(
                            _biophys_dg_for_ep(row.endpoint),
                            row.endpoint,
                            allele_repr=allele_repr_panel,
                            peptide=row.peptide,
                            only_track=selected_assay if fast_single_assay else None,
                        ).items()
                        if use_biophys
                        else self.assay_layer(
                            hidden,
                            row.endpoint,
                            direct_dg=direct_dg,
                            allele_repr=allele_repr_panel,
                            peptide=row.peptide,
                            only_track=selected_assay if fast_single_assay else None,
                        ).items()
                    )
                    for key, assay_scores in panel_iter:
                        if cls_off is not None:
                            assay_scores = assay_scores + cls_off
                        if qb_al_off_panel is not None:
                            assay_scores = assay_scores + qb_al_off_panel.to(
                                dtype=assay_scores.dtype
                            )
                        track_value, _ = self._pool_registers(
                            assay_scores,
                            spec.register_direction,
                            mhc_class=mhc_class,
                            beta_scale=geom_beta_scale,
                        )
                        panel[key].append(weight * track_value)
            fast_diag_flag = bool(getattr(self, "_fast_train_diagnostics", False))
            register_info.append(
                {
                    "class": mhc_class,
                    "class_probability": weight,
                    "flank_representation": self.config.peptide_context,
                    "starts": [x[0] for x in register_candidates],
                    "weights": attention,
                    "candidate_scores": scores,
                    "pooling": (
                        "thermodynamic_logsumexp"
                        if self.config.register_pooling_mode == "thermodynamic"
                        else "normalized_logsumexp_model_units"
                    ),
                    "direction": spec.register_direction,
                    **(
                        {}
                        if fast_diag_flag
                        else {"entropy": -(attention * attention.clamp_min(1e-12).log()).sum()}
                    ),
                    **({"elution_terms": terms} if (terms is not None and staged) else {}),
                    **({"tcell_terms": terms} if (terms is not None and bool(tcell_panel)) else {}),
                }
            )
        if getattr(self, "_fast_train_diagnostics", False):
            diagnostics = {
                "class": {"probabilities": class_field.probabilities},
                "registers": register_info,
            }
        else:
            diagnostics = {
                "mhc": asdict(mhc),
                "species": {name: asdict(value) for name, value in species.items()},
                "class": asdict(class_field),
                "components": {name: asdict(value) for name, value in components.items()},
                "cell_context": {
                    **asdict(cell),
                    "applies_to_endpoint": endpoint_spec(row.endpoint).route
                    in ("cellular", "tcr_cellular"),
                },
                "registers": register_info,
                "auxiliary": {name: asdict(value) for name, value in auxiliary.items()},
            }
        return (
            (pooled[0] if len(pooled) == 1 else torch.stack(pooled).sum(0)) if pooled else None,
            identity,
            diagnostics,
            {
                key: (values[0] if len(values) == 1 else torch.stack(values).sum(0))
                for key, values in panel.items()
            },
            {
                key: (values[0] if len(values) == 1 else torch.stack(values).sum(0))
                for key, values in tcell_panel.items()
            },
            {
                key: (values[0] if len(values) == 1 else torch.stack(values).sum(0))
                for key, values in tcell_intensity_panel.items()
                if values
            },
        )

    def _precompute_row_processing(
        self,
        rows: Sequence[Observation],
        encoded: _EncodedMap,
        token_states: _StatesMap,
        *,
        id_logits_cache: dict[tuple[str, Any], torch.Tensor] | None,
        id_probs_cache: dict[tuple[str, Any], list[float]] | None,
        batch_caches: dict[str, Any],
    ) -> None:
        """Batch row-level MS alkylation deltas and staged elution processing across all rows.

        Collapses per-row `elution_processing`, `apm_state`, `elution_junction`,
        `elution_shared.compute_allele_invariant`, and `ms_elution_alkylation` calls from
        O(B) small GPU kernel launches + hundreds of CPU->GPU transfers into single batched calls.
        """
        first_emb = next(iter(encoded.values()), None)
        if first_emb is None:
            return
        dev, dtype = first_emb.device, first_emb.dtype

        # 1. Batch ms_elution_alkylation across all ms_response rows (flat, zero unbind!)
        fast_diag = bool(getattr(self, "_fast_train_diagnostics", False))
        alk_flat_ms: torch.Tensor | None = None
        alk_flat_el: torch.Tensor | None = None
        alk_flat_map: dict[tuple[str, bool], int] = {}
        if self.config.ms_elution_alkylation_delta and hasattr(self, "ms_elution_alkylation"):
            elut_peps: dict[str, None] = {}
            non_elut_peps: dict[str, None] = {}
            for row in rows:
                if row.endpoint == "identity":
                    continue
                if "ms_response" not in endpoint_spec(row.endpoint).parts:
                    continue
                if row.endpoint in (
                    "elution_observation",
                    "elution_processing_observation",
                    "untyped_mhc_ms_observation",
                ):
                    elut_peps[row.peptide] = None
                else:
                    non_elut_peps[row.peptide] = None
            alk_cache = batch_caches.setdefault("ms_elut_alk", {})
            ms_d_chunks: list[torch.Tensor] = []
            el_d_chunks: list[torch.Tensor] = []
            a_off = 0
            for is_el, pmap in ((True, elut_peps), (False, non_elut_peps)):
                if not pmap:
                    continue
                plist = list(pmap.keys())
                ms_d, el_d = self.ms_elution_alkylation.forward_batch(
                    plist, is_elution=is_el, device=dev, dtype=dtype
                )
                ms_d_chunks.append(ms_d)
                el_d_chunks.append(el_d)
                for idx_p, pep in enumerate(plist):
                    alk_flat_map[(pep, is_el)] = a_off + idx_p
                if not fast_diag or len(rows) < 4:
                    ms_d_u, el_d_u = ms_d.unbind(0), el_d.unbind(0)
                    for idx_p, pep in enumerate(plist):
                        alk_cache[(pep, is_el)] = (ms_d_u[idx_p], el_d_u[idx_p])
                a_off += len(plist)
            if ms_d_chunks:
                alk_flat_ms = (
                    ms_d_chunks[0] if len(ms_d_chunks) == 1 else torch.cat(ms_d_chunks, dim=0)
                )
                alk_flat_el = (
                    el_d_chunks[0] if len(el_d_chunks) == 1 else torch.cat(el_d_chunks, dim=0)
                )

        # 1a. Batch ms_assay across all ms_response rows (flat, zero unbind!)
        ms_assay_flat_vec: torch.Tensor | None = None
        ms_assay_flat_map: dict[int, int] = {}
        if self.config.ms_assay_layer and hasattr(self, "ms_assay"):
            ms_assay_rows: list[Observation] = []
            for row in rows:
                if row.endpoint == "identity":
                    continue
                if "ms_response" in endpoint_spec(row.endpoint).parts:
                    ms_assay_rows.append(row)
            if ms_assay_rows:
                ms_assay_flat_vec = self.ms_assay.forward_batch_flat(
                    [(r.peptide, r.context.ms_assay) for r in ms_assay_rows],
                    device=dev,
                    dtype=dtype,
                )
                ms_assay_flat_map = {id(r): idx for idx, r in enumerate(ms_assay_rows)}
                if not fast_diag or len(rows) < 4:
                    ms_assay_cache = batch_caches.setdefault("ms_assay", {})
                    for r, d_val in zip(ms_assay_rows, ms_assay_flat_vec.unbind(0), strict=True):
                        ms_assay_cache[id(r)] = d_val

        # 1b. Batch ms_fusion + ms_score across all ms_response rows (len(rows) >= 4)
        if self.has_ms and len(rows) >= 4:
            ms_rows_by_domain: dict[str | None, list[tuple[Observation, bool]]] = {}
            cov_names = self.config.acquisition_features
            exp_units = self.config.acquisition_units
            for row in rows:
                if row.endpoint == "identity":
                    continue
                spec_r = endpoint_spec(row.endpoint)
                if "ms_response" not in spec_r.parts:
                    continue
                det_pep = spec_r.route in ("proteasome", "elution_processing", "untyped_mhc_ms")
                for name in cov_names:
                    if name in row.context.acquisition and (
                        row.context.acquisition_units.get(name) != exp_units[name]
                    ):
                        raise ValueError(f"numeric feature unit/scale mismatch for {name}")
                ms_rows_by_domain.setdefault(quantity_domain(row.endpoint), []).append(
                    (row, det_pep)
                )
            if ms_rows_by_domain:
                ms_cache = batch_caches.setdefault("ms_base", {})
                ms_final_cache = batch_caches.setdefault("ms_final", {})
                alk_cache = batch_caches.get("ms_elut_alk")
                ms_assay_cache = batch_caches.get("ms_assay")
                has_alk = self.config.ms_elution_alkylation_delta and hasattr(
                    self, "ms_elution_alkylation"
                )
                has_msa = self.config.ms_assay_layer and hasattr(self, "ms_assay")
                has_gate = self.config.elution_transmission_gating and hasattr(
                    self, "elution_ms_gate_scale"
                )
                gate_scale = self._elution_ms_gate_scale_clamped() if has_gate else None
                for dom, items_m in ms_rows_by_domain.items():
                    any_det = any(d for _, d in items_m)
                    all_det = all(d for _, d in items_m)
                    if isinstance(encoded, _LazyPooledMap) and (all_det or not any_det):
                        pep_mat = encoded.gather([r_m.peptide for r_m, _ in items_m])
                        if all_det:
                            pep_mat = pep_mat.detach()
                    else:
                        pep_mat = torch.stack(
                            [
                                encoded[r_m.peptide].detach() if d else encoded[r_m.peptide]
                                for r_m, d in items_m
                            ],
                            dim=0,
                        )
                    if cov_names:
                        cov_mat = pep_mat.new_tensor(
                            [
                                [
                                    item
                                    for name in cov_names
                                    for item in (
                                        float(r_m.context.acquisition.get(name, 0.0)),
                                        float(name in r_m.context.acquisition),
                                    )
                                ]
                                for r_m, _ in items_m
                            ]
                        )
                        ms_in = torch.cat([pep_mat, cov_mat], dim=-1)
                    else:
                        ms_in = pep_mat
                    ms_h = self.ms_fusion(ms_in)
                    if dom is not None:
                        dom_scores = self.quantity_scores[dom]
                        assert isinstance(dom_scores, nn.ModuleDict)
                        head = dom_scores["ms_response"]
                    else:
                        head = self.ms_score
                        assert isinstance(head, nn.Module)
                    ms_vec = head(ms_h).squeeze(-1)
                    elut_delta_flat: torch.Tensor | None = None
                    if has_alk and alk_flat_ms is not None and alk_flat_el is not None:
                        alk_idxs: list[int] = []
                        is_el_flags: list[bool] = []
                        for r_m, _ in items_m:
                            is_el = r_m.endpoint in (
                                "elution_observation",
                                "elution_processing_observation",
                                "untyped_mhc_ms_observation",
                            )
                            is_el_flags.append(is_el)
                            alk_idxs.append(alk_flat_map[(r_m.peptide, is_el)])
                        alk_idx_t = torch.tensor(alk_idxs, dtype=torch.long, device=ms_vec.device)
                        ms_vec = ms_vec + alk_flat_ms.index_select(0, alk_idx_t).to(
                            dtype=ms_vec.dtype
                        )
                        if any(is_el_flags):
                            elut_delta_flat = alk_flat_el.index_select(0, alk_idx_t).to(
                                dtype=ms_vec.dtype
                            )
                            if not all(is_el_flags):
                                el_mask_t = torch.tensor(
                                    is_el_flags, dtype=torch.bool, device=ms_vec.device
                                )
                                elut_delta_flat = elut_delta_flat.masked_fill(~el_mask_t, 0.0)
                    if has_msa and ms_assay_flat_vec is not None:
                        msa_idxs = [ms_assay_flat_map[id(r_m)] for r_m, _ in items_m]
                        if len(msa_idxs) == ms_assay_flat_vec.size(0) and msa_idxs == list(
                            range(len(msa_idxs))
                        ):
                            ms_vec = ms_vec + ms_assay_flat_vec.to(dtype=ms_vec.dtype)
                        else:
                            ms_vec = ms_vec + ms_assay_flat_vec.index_select(
                                0, torch.tensor(msa_idxs, dtype=torch.long, device=ms_vec.device)
                            ).to(dtype=ms_vec.dtype)
                    if gate_scale is not None:
                        is_el_obs = [r_m.endpoint == "elution_observation" for r_m, _ in items_m]
                        if all(is_el_obs):
                            ms_vec = gate_scale * nn.functional.logsigmoid(
                                ms_vec + self.elution_ms_gate_bias
                            )
                        elif any(is_el_obs):
                            m_mask = torch.tensor(is_el_obs, dtype=torch.bool, device=ms_vec.device)
                            gated = gate_scale * nn.functional.logsigmoid(
                                ms_vec + self.elution_ms_gate_bias
                            )
                            ms_vec = torch.where(m_mask, gated.to(dtype=ms_vec.dtype), ms_vec)
                    if dom is None:
                        batch_caches["ms_final_flat"] = (
                            ms_vec,
                            {id(r_m): idx_m for idx_m, (r_m, _) in enumerate(items_m)},
                            elut_delta_flat,
                        )
                    if not (
                        fast_diag
                        and dom is None
                        and all(r_m.endpoint == "elution_observation" for r_m, _ in items_m)
                    ):
                        ms_scores = ms_vec.unbind(0)
                        ed_u = elut_delta_flat.unbind(0) if elut_delta_flat is not None else None
                        for idx_m, ((r_m, _), sc) in enumerate(
                            zip(items_m, ms_scores, strict=True)
                        ):
                            ms_cache[id(r_m)] = sc
                            ed_val = (
                                ed_u[idx_m]
                                if (
                                    ed_u is not None
                                    and r_m.endpoint
                                    in (
                                        "elution_observation",
                                        "elution_processing_observation",
                                        "untyped_mhc_ms_observation",
                                    )
                                )
                                else None
                            )
                            ms_final_cache[id(r_m)] = (sc, ed_val)

        # 1c. Batch untyped_mhc_nuisance across all untyped_mhc_ms_observation rows
        if hasattr(self, "untyped_mhc_nuisance"):
            nuis_by_cls: dict[str, list[Observation]] = {}
            for row in rows:
                if row.endpoint == "untyped_mhc_ms_observation":
                    nc = str(row.provenance.get("processing_mhc_class", "I"))
                    if nc not in self.untyped_mhc_nuisance:
                        nc = next(iter(self.untyped_mhc_nuisance))
                    nuis_by_cls.setdefault(nc, []).append(row)
            if nuis_by_cls:
                nuis_cache = batch_caches.setdefault("untyped_mhc_nuis", {})
                for nc, n_rows in nuis_by_cls.items():
                    n_mat = torch.stack([encoded[r.peptide].detach() for r in n_rows], dim=0)
                    n_scores = self.untyped_mhc_nuisance[nc](n_mat).squeeze(-1).unbind(0)
                    for r_n, sc_n in zip(n_rows, n_scores, strict=True):
                        nuis_cache[id(r_n)] = sc_n

        if not self.staged_elution or len(rows) < 4:
            return

        # 2. Collect single-junction staged elution items (and no-flank T-cell supply items)
        row_meta_cache = batch_caches.setdefault("row_meta", {})
        proc_cache = batch_caches.setdefault("precomp_row_proc", {})
        flank_cache = batch_caches.get("flank_cnn")
        want_tcell_nf = (
            self.config.tcell_staged
            and self.config.tcell_register_aligned_supply
            and self.has_cellular
        )

        work_items: list[
            tuple[
                tuple[Any, ...],  # proc_cache_key
                Observation,  # eff_row
                str,  # mhc_class
                list[float],  # ctx_scalars
                dict,  # components
                Any,  # row_cell
                list,  # register_candidates
            ]
        ] = []
        seen_pkeys: set[tuple[Any, ...]] = set()
        elut_cands: list[
            tuple[Observation, Any, str, tuple[Any, ...], tuple[float, ...], list]
        ] = []

        tcell_work_items: list[
            tuple[
                tuple[Any, ...],  # proc_cache_key
                Observation,  # nf_row
                str,  # mhc_class
                list[float],  # ctx_scalars
                dict,  # components
                Any,  # row_cell
                list,  # register_candidates
            ]
        ] = []
        seen_tcell_pkeys: set[tuple[Any, ...]] = set()
        tcell_nf_cands: list[
            tuple[Observation, Any, str, tuple[Any, ...], tuple[float, ...], list, int]
        ] = []

        for row in rows:
            is_elut = row.endpoint == "elution_observation" and bool(row.mhc)
            is_tc_nf = want_tcell_nf and row.endpoint == "tcell_response" and bool(row.mhc)
            if not (is_elut or is_tc_nf):
                continue
            eff_row, j_vars, j_prior = self._resolve_candidate_junctions(row)
            row_cell = resolve_cell_context(
                eff_row.context,
                self.config.cell_types,
                self.config.cytokines,
                self.config.cytokine_dose_units,
                self.config.cytokine_duration_features,
                strict=True,
                processing_pathways=self.config.processing_pathways,
                interventions=self.config.interventions,
                ordinal_scales=self.config.ordinal_scales,
                shared_gene_perturbations=self.config.elution_shared_processing,
            )
            row_meta_cache[id(row)] = (eff_row, j_vars, j_prior, row_cell)
            if is_elut and j_vars and len(j_vars) > 1:
                continue

            nf_row = self._tcell_presentation_row(eff_row) if is_tc_nf else eff_row
            seen_row_ctx: dict[Any, list[float]] = {}
            for mhc in eff_row.mhc:
                identity = self._identity(eff_row, mhc, encoded, id_logits_cache=id_logits_cache)
                probs = self._identity_probs(eff_row, mhc, identity, id_probs_cache=id_probs_cache)
                species, class_field, components, cell = self._resolve(
                    eff_row, mhc, identity, probabilities=probs, precomputed_cell=row_cell
                )
                if class_field.source in ("unknown", "unsupported"):
                    continue
                auxiliary = self._auxiliary(eff_row, identity, probabilities=probs)
                ctx_key = (
                    tuple(tuple(species[r].probabilities) for r in self.config.context_species),
                    species["apc"].value,
                )
                ctx_scalars = seen_row_ctx.get(ctx_key)
                if ctx_scalars is None:
                    ctx_scalars = self._context_scalars(
                        nf_row,
                        species,
                        components,
                        auxiliary,
                        cell,
                        cellular=True,
                        receptor=False,
                    )
                    seen_row_ctx[ctx_key] = ctx_scalars
                tail_probs_list = list(species["mhc1"].probabilities) + list(
                    species["mhc2"].probabilities
                )
                if "mhc_pairing" in self.config.auxiliary_context:
                    tail_probs_list.extend(auxiliary["mhc_pairing"].probabilities)
                tail_probs_t = tuple(tail_probs_list)
                for c_idx, weight in enumerate(class_field.probabilities):
                    if weight == 0:
                        continue
                    mc = ("I", "II")[c_idx]
                    if mc not in self.config.mhc_classes:
                        continue
                    reg_cands = self._register_candidates(eff_row.peptide, mc)
                    if not reg_cands:
                        continue
                    if is_elut:
                        pkey: tuple[Any, ...] = (id(eff_row), mc, ctx_key)
                        elut_cands.append((eff_row, mhc, mc, pkey, tail_probs_t, reg_cands))
                        if pkey not in seen_pkeys:
                            seen_pkeys.add(pkey)
                            work_items.append(
                                (pkey, eff_row, mc, ctx_scalars, components, cell, reg_cands)
                            )
                    else:
                        pkey = ("tcell_nf", id(eff_row), mc, ctx_key)
                        tcell_nf_cands.append(
                            (nf_row, mhc, mc, pkey, tail_probs_t, reg_cands, id(eff_row))
                        )
                        if pkey not in seen_tcell_pkeys:
                            seen_tcell_pkeys.add(pkey)
                            tcell_work_items.append(
                                (pkey, nf_row, mc, ctx_scalars, components, cell, reg_cands)
                            )

        full_diag_ids_p: set[int] = getattr(self, "_full_diag_row_ids", None) or set()

        def _populate_proc_cache(
            items_list: list[
                tuple[tuple[Any, ...], Observation, str, list[float], dict, Any, list]
            ],
            target_proc_cache: dict,
            *,
            allow_flat: bool = False,
        ) -> dict[str, Any] | None:
            if not items_list:
                return None
            n_items = len(items_list)
            d_m = self.config.d_model
            zero_d = first_emb.new_zeros(d_m)
            if isinstance(encoded, _LazyPooledMap):
                pep_mat = encoded.gather([w[1].peptide for w in items_list])
            else:
                pep_mat = torch.stack([encoded[w[1].peptide] for w in items_list], dim=0)
            ctx_parts: list[torch.Tensor] = []
            if self.has_tcr:
                ctx_parts.append(first_emb.new_zeros((n_items, 3 * d_m)))
            src_mat: torch.Tensor | None = None
            if self.config.source_context and self.has_cellular:
                if isinstance(encoded, _LazyPooledMap):
                    sn_mat = encoded.gather(
                        [w[1].context.source_n for w in items_list], allow_none_zero=True
                    )
                    sc_mat = encoded.gather(
                        [w[1].context.source_c for w in items_list], allow_none_zero=True
                    )
                else:
                    sn_mat = torch.stack(
                        [encoded.get(w[1].context.source_n, zero_d) for w in items_list], dim=0
                    )
                    sc_mat = torch.stack(
                        [encoded.get(w[1].context.source_c, zero_d) for w in items_list], dim=0
                    )
                sflag_mat = first_emb.new_tensor(
                    [
                        [
                            float(w[1].context.source_n is not None),
                            float(w[1].context.source_c is not None),
                            float(w[1].context.n_terminus or False),
                            float(w[1].context.n_terminus is not None),
                            float(w[1].context.c_terminus or False),
                            float(w[1].context.c_terminus is not None),
                        ]
                        for w in items_list
                    ]
                )
                src_mat = torch.cat([sn_mat, sc_mat, sflag_mat], dim=-1)
                ctx_parts.append(src_mat)
            if items_list[0][3]:
                ctx_parts.append(first_emb.new_tensor([w[3] for w in items_list]))
            if ctx_parts:
                ctx_all = ctx_parts[0] if len(ctx_parts) == 1 else torch.cat(ctx_parts, dim=-1)
            else:
                ctx_all = first_emb.new_zeros((n_items, 0))
            if self.harmonized_apc:
                start_s, stop_s = self.apc_context_slice
                pctx_all = torch.cat([ctx_all[:, :start_s], ctx_all[:, stop_s:]], dim=-1)
            else:
                pctx_all = ctx_all
            p_feat_all = torch.cat([pep_mat, pctx_all], dim=-1)

            token_states_dict = cast(dict[str, torch.Tensor], token_states)
            use_flat_mode = allow_flat and (self.harmonized_apc or not self.config.state_bottleneck)
            if use_flat_mode:
                # End-to-end flat-tensor processing pipeline (zero unbind / re-stack!)
                if not self.config.elution_pathway_conditioning:
                    base_proc_vec = self.elution_processing(p_feat_all).squeeze(-1)
                else:
                    cls_idx_t = torch.tensor(
                        [0 if w[2] == "I" else 1 for w in items_list], dtype=torch.long, device=dev
                    )
                    pw_2 = self.elution_pathway(self._class_one_hot.to(dtype=p_feat_all.dtype))
                    h_p = self.elution_processing[0](p_feat_all) + pw_2.index_select(0, cls_idx_t)
                    base_proc_vec = self.elution_processing[2](
                        self.elution_processing[1](h_p)
                    ).squeeze(-1)

                apc_states_mat: torch.Tensor | None = None
                if self.harmonized_apc:
                    if self.config.source_context:
                        src_vec_all = (
                            torch.cat([pep_mat, src_mat], dim=-1)
                            if src_mat is not None
                            else torch.cat(
                                [
                                    pep_mat,
                                    torch.stack(
                                        [self._source(w[1], encoded) for w in items_list], dim=0
                                    ),
                                ],
                                dim=-1,
                            )
                        )
                    else:
                        src_vec_all = pep_mat
                    apc_shift_vec, apc_states_mat = (
                        self._harmonized_apm_state().compute_state_and_supply_flat(
                            [(w[4], w[5], w[2]) for w in items_list],
                            src_vec_all,
                        )
                    )
                    base_proc_vec = base_proc_vec + apc_shift_vec

                if self.config.elution_junction_processing:
                    junc_vec = self.elution_junction.forward_flat(
                        [(w[1], w[2]) for w in items_list],
                        apc_states_mat,
                        token_states_dict,
                    )
                    base_proc_vec = base_proc_vec + junc_vec

                shared_flat: dict[str, Any] | None = None
                if self.config.elution_shared_processing:
                    raw_shared_flat = self.elution_shared.compute_allele_invariant_batch(
                        [(w[1], w[6], w[2], w[5], None) for w in items_list],
                        token_states_dict,
                        apc_states_mat=apc_states_mat,
                        return_flat=True,
                    )
                    assert isinstance(raw_shared_flat, dict)
                    shared_flat = raw_shared_flat
                    base_proc_vec = base_proc_vec + shared_flat["supply_shifts"]

                if self.config.elution_flank_cnn_w12 and hasattr(self, "elution_flank_cnn"):
                    f_keys = [
                        (
                            w[1].peptide,
                            w[1].context.source_n,
                            w[1].context.source_c,
                            w[1].context.n_terminus,
                            w[1].context.c_terminus,
                            w[2],
                        )
                        for w in items_list
                    ]
                    if isinstance(flank_cache, _LazyPooledMap) and all(
                        fk in flank_cache for fk in f_keys
                    ):
                        flank_vec = flank_cache.gather(f_keys).to(dtype=base_proc_vec.dtype)
                    else:
                        flank_vec = torch.stack(
                            [
                                flank_cache[fk].to(dtype=base_proc_vec.dtype)
                                if (flank_cache is not None and fk in flank_cache)
                                else self.elution_flank_cnn(
                                    fk[0],
                                    fk[1],
                                    fk[2],
                                    fk[3],
                                    fk[4],
                                    fk[5],
                                    device=base_proc_vec.device,
                                    dtype=base_proc_vec.dtype,
                                )
                                for fk in f_keys
                            ],
                            dim=0,
                        )
                    base_proc_vec = base_proc_vec + flank_vec

                return {
                    "pkey_to_idx": {w[0]: idx for idx, w in enumerate(items_list)},
                    "class_processing": base_proc_vec,
                    "apc_states": apc_states_mat,
                    "shared_flat": shared_flat,
                }

            # 2a. Batched elution_processing score (grouped by MHC class)
            base_proc_opt: list[torch.Tensor | None] = [None] * n_items
            for mc in ("I", "II"):
                idxs = [i for i, w in enumerate(items_list) if w[2] == mc]
                if not idxs:
                    continue
                feats = (
                    p_feat_all
                    if len(idxs) == n_items
                    else p_feat_all.index_select(
                        0, torch.tensor(idxs, dtype=torch.long, device=dev)
                    )
                )
                if not self.config.elution_pathway_conditioning:
                    scores = self.elution_processing(feats).squeeze(-1)
                else:
                    cls_idx = 0 if mc == "I" else 1
                    pathway = self._class_one_hot[cls_idx].to(dtype=feats.dtype)
                    h_p = self.elution_processing[0](feats) + self.elution_pathway(
                        pathway
                    ).unsqueeze(0)
                    scores = self.elution_processing[2](self.elution_processing[1](h_p)).squeeze(-1)
                scores_u = scores.unbind(0)
                for pos, i in enumerate(idxs):
                    base_proc_opt[i] = scores_u[pos]
            base_proc: list[torch.Tensor] = [t for t in base_proc_opt if t is not None]
            assert len(base_proc) == n_items

            # 2b. Batched apm_state (harmonized APC)
            state_diags: list[dict | None] = [None] * n_items
            if self.harmonized_apc:
                if self.config.source_context:
                    src_vec_all = (
                        torch.cat([pep_mat, src_mat], dim=-1)
                        if src_mat is not None
                        else torch.cat(
                            [
                                pep_mat,
                                torch.stack(
                                    [self._source(w[1], encoded) for w in items_list], dim=0
                                ),
                            ],
                            dim=-1,
                        )
                    )
                else:
                    src_vec_all = pep_mat
                src_vec_u = src_vec_all.unbind(0)
                apc_batch_out = self._harmonized_apm_state().compute_state_and_supply_batch(
                    [(w[4], w[5], w[2], src_vec_u[i]) for i, w in enumerate(items_list)]
                )
                for i, (shift, sd) in enumerate(apc_batch_out):
                    base_proc[i] = base_proc[i] + shift
                    state_diags[i] = sd
            elif self.config.state_bottleneck:
                for i, w in enumerate(items_list):
                    base_proc[i] = base_proc[i] + self.apm_state(
                        w[1].context, w[2], encoded[w[1].peptide]
                    )

            # 2c. Batched elution_junction
            junc_terms_list: list[dict | None] = [None] * n_items
            if self.config.elution_junction_processing:
                j_batch_out = self.elution_junction.forward_batch(
                    [
                        (
                            w[1],
                            w[2],
                            sd["state"] if (sd := state_diags[i]) is not None else None,
                        )
                        for i, w in enumerate(items_list)
                    ],
                    token_states_dict,
                )
                for i, (corr, jt) in enumerate(j_batch_out):
                    base_proc[i] = base_proc[i] + corr
                    junc_terms_list[i] = jt

            # 2d. Batched elution_shared.compute_allele_invariant
            shared_invs: list[dict | None] = [None] * n_items
            if self.config.elution_shared_processing:
                sh_batch_out = self.elution_shared.compute_allele_invariant_batch(
                    [
                        (
                            w[1],
                            w[6],
                            w[2],
                            w[5],
                            sd["state"] if (sd := state_diags[i]) is not None else None,
                        )
                        for i, w in enumerate(items_list)
                    ],
                    token_states_dict,
                )
                assert isinstance(sh_batch_out, list)
                for i, sh in enumerate(sh_batch_out):
                    base_proc[i] = base_proc[i] + sh["supply_shift"]
                    shared_invs[i] = sh

            # 2e. Add cached flank_cnn and populate target_proc_cache
            for i, w in enumerate(items_list):
                cp = base_proc[i]
                eff_row_w, mc_w = w[1], w[2]
                if self.config.elution_flank_cnn_w12 and hasattr(self, "elution_flank_cnn"):
                    f_key = (
                        eff_row_w.peptide,
                        eff_row_w.context.source_n,
                        eff_row_w.context.source_c,
                        eff_row_w.context.n_terminus,
                        eff_row_w.context.c_terminus,
                        mc_w,
                    )
                    if flank_cache is not None and f_key in flank_cache:
                        cp = cp + flank_cache[f_key].to(dtype=cp.dtype)
                    else:
                        cp = cp + self.elution_flank_cnn(
                            eff_row_w.peptide,
                            eff_row_w.context.source_n,
                            eff_row_w.context.source_c,
                            eff_row_w.context.n_terminus,
                            eff_row_w.context.c_terminus,
                            mc_w,
                            device=cp.device,
                            dtype=cp.dtype,
                        )
                target_proc_cache[w[0]] = {
                    "class_processing": cp,
                    "state_diagnostics": state_diags[i],
                    "junction_terms": junc_terms_list[i],
                    "shared_inv": shared_invs[i],
                }
            return None

        if work_items:
            can_flat_main = fast_diag and not full_diag_ids_p
            proc_flat_main = _populate_proc_cache(work_items, proc_cache, allow_flat=can_flat_main)
            if elut_cands:
                self._precompute_staged_elution(
                    elut_cands, encoded, batch_caches, proc_flat_override=proc_flat_main
                )

        if tcell_work_items and tcell_nf_cands:
            tcell_proc_cache: dict = {}
            with torch.no_grad():
                tcell_proc_flat = _populate_proc_cache(
                    tcell_work_items, tcell_proc_cache, allow_flat=True
                )
                tcell_staged_tmp: dict = {}
                self._precompute_staged_elution(
                    [(c[0], c[1], c[2], c[3], c[4], c[5]) for c in tcell_nf_cands],
                    encoded,
                    batch_caches,
                    proc_cache_override=tcell_proc_cache,
                    proc_flat_override=tcell_proc_flat,
                    staged_cache_override=tcell_staged_tmp,
                )
                tcell_nf_pres = batch_caches.setdefault("tcell_nf_pres", {})
                for nf_row_c, mhc_c, mc_c, _pk, tp_c, _rc, orig_row_id in tcell_nf_cands:
                    tmp_key = (id(nf_row_c), mhc_c.groove1, mhc_c.groove2, mc_c, tp_c)
                    if tmp_key in tcell_staged_tmp:
                        tcell_nf_pres[(orig_row_id, mhc_c.groove1, mhc_c.groove2, mc_c, tp_c)] = (
                            tcell_staged_tmp[tmp_key][1].detach()
                        )

    def _precompute_staged_elution(
        self,
        elut_cands: list[tuple[Observation, Any, str, tuple[Any, ...], tuple[float, ...], list]],
        encoded: _EncodedMap,
        batch_caches: dict[str, Any],
        *,
        proc_cache_override: dict | None = None,
        proc_flat_override: dict[str, Any] | None = None,
        staged_cache_override: dict | None = None,
    ) -> None:
        """Vectorize per-candidate staged elution, APC selection, stability & register pooling."""
        pmhc_hidden_cache = batch_caches.get("pmhc_hidden")
        proc_cache = (
            proc_cache_override
            if proc_cache_override is not None
            else batch_caches.get("precomp_row_proc")
        )
        proc_flat = proc_flat_override
        if not pmhc_hidden_cache or (proc_flat is None and not proc_cache):
            return
        aff_ep = self.config.elution_affinity_endpoint
        assert aff_ep is not None
        aff_dir = endpoint_spec(aff_ep).register_direction
        assay_score_cache = batch_caches.get("assay_score")
        direct_dg_cache = batch_caches.get("direct_dg")
        epb_cache = batch_caches.get("elution_pb")
        elut_pmhc_res_cache = batch_caches.get("elut_pmhc_res")
        hl_head_cache = batch_caches.get("hl_head")
        stab_pb_cache = batch_caches.get("stability_pb")
        elut_ab_mlp_cache = batch_caches.get("elut_ab_mlp")
        elut_ab_pocket_cache = batch_caches.get("elut_ab_pocket")

        # Deduplicate exact candidate keys while collecting valid candidates
        is_span_hidden = isinstance(pmhc_hidden_cache, _SpanTensorIndex)
        pkey_to_idx = proc_flat["pkey_to_idx"] if proc_flat is not None else None
        valid_meta: list[
            tuple[
                tuple[int, str, str, str, tuple[float, ...]],  # out_key
                Observation,
                Any,  # mhc
                str,  # mc
                Any,  # proc_entry or int item_idx
                tuple[str, str, str, str, tuple[float, ...]],  # h_key
                tuple[str, str, str, str],  # c_key
            ]
        ] = []
        use_biophys = self.config.pmhc_biophysics_core and hasattr(self, "biophysics_core")
        has_any_dg = self.config.direct_pocket_bilinear or self.config.unified_pocket_bilinear
        has_any_elut_pb = self.config.elution_pocket_bilinear or self.config.unified_pocket_bilinear
        has_any_stab_pb = (
            self.config.stability_pocket_bilinear or self.config.unified_pocket_bilinear
        )
        seen_out: set[tuple[int, str, str, str, tuple[float, ...]]] = set()
        for eff_row, mhc, mc, pkey, tp, _reg_cands in elut_cands:
            out_key = (id(eff_row), mhc.groove1, mhc.groove2, mc, tp)
            if out_key in seen_out:
                continue
            h_key = (eff_row.peptide, mhc.groove1, mhc.groove2, mc, tp)
            if h_key not in pmhc_hidden_cache:
                continue
            if pkey_to_idx is not None:
                if pkey not in pkey_to_idx:
                    continue
                p_ref: Any = pkey_to_idx[pkey]
            else:
                if proc_cache is None or pkey not in proc_cache:
                    continue
                p_ref = proc_cache[pkey]
            if not use_biophys and (
                assay_score_cache is None or (aff_ep, h_key) not in assay_score_cache
            ):
                continue
            c_key = (eff_row.peptide, mhc.groove1, mhc.groove2, mc)
            if has_any_dg and (direct_dg_cache is None or c_key not in direct_dg_cache):
                continue
            if has_any_elut_pb and (epb_cache is None or c_key not in epb_cache):
                continue
            if self.config.elution_pmhc_residual and (
                elut_pmhc_res_cache is None or h_key not in elut_pmhc_res_cache
            ):
                continue
            if (
                self.elution_stability
                and not use_biophys
                and (hl_head_cache is None or h_key not in hl_head_cache)
            ):
                continue
            if (
                (self.elution_stability or use_biophys)
                and has_any_stab_pb
                and (stab_pb_cache is None or c_key not in stab_pb_cache)
            ):
                continue
            seen_out.add(out_key)
            valid_meta.append((out_key, eff_row, mhc, mc, p_ref, h_key, c_key))
        if not valid_meta:
            return

        valid = valid_meta
        n_c = len(valid)
        h_keys = [v[5] for v in valid]
        c_keys = [v[6] for v in valid]
        if is_span_hidden:
            r_lens = [pmhc_hidden_cache.span_len(hk) for hk in h_keys]
            hidden_all = pmhc_hidden_cache.gather_keys(h_keys)
            if use_biophys:
                aff_all: torch.Tensor | None = None
            else:
                assert assay_score_cache is not None
                aff_all = assay_score_cache.gather_keys([(aff_ep, hk) for hk in h_keys])
            if has_any_dg:
                assert direct_dg_cache is not None
                direct_dg_all: torch.Tensor | None = direct_dg_cache.gather_keys(c_keys)
            else:
                direct_dg_all = None
        else:
            r_lens = [pmhc_hidden_cache[hk].size(0) for hk in h_keys]
            hidden_all = torch.cat([pmhc_hidden_cache[hk] for hk in h_keys], dim=0)
            if use_biophys:
                aff_all = None
            else:
                assert assay_score_cache is not None
                aff_all = torch.cat([assay_score_cache[(aff_ep, hk)] for hk in h_keys], dim=0)
            if has_any_dg:
                assert direct_dg_cache is not None
                direct_dg_all = torch.cat([direct_dg_cache[ck] for ck in c_keys], dim=0)
            else:
                direct_dg_all = None
        bio_lat_all: dict[str, torch.Tensor] | None = None
        if use_biophys:
            if has_any_stab_pb:
                assert stab_pb_cache is not None
                spb_for_bio: torch.Tensor | None = (
                    stab_pb_cache.gather_keys(c_keys)
                    if isinstance(stab_pb_cache, _SpanTensorIndex)
                    else torch.cat([stab_pb_cache[ck] for ck in c_keys], dim=0)
                )
            else:
                spb_for_bio = None
            bio_lat_all = self.biophysics_core.intrinsic_latents(
                hidden_all, direct_dg=direct_dg_all, stability_pb=spb_for_bio
            )
            if self.training:
                buf = getattr(self, "_last_biophysics_latents", None)
                if buf is not None:
                    buf.append(bio_lat_all)
            dg_std_all = (
                (bio_lat_all["log10_kd"] - 2.7) / 1.5
                if aff_ep == "qualitative_binding"
                else self.biophysics_core.encode_physical(aff_ep, bio_lat_all["log10_kd"])
            )
            aff_all = self.assay_layer.score_from_dg(dg_std_all, aff_ep)
        dev = hidden_all.device
        reg_to_cand_list: list[int] = []
        spans: list[tuple[int, int]] = []
        off = 0
        for ci, rl in enumerate(r_lens):
            reg_to_cand_list.extend([ci] * rl)
            spans.append((off, off + rl))
            off += rl
        reg_to_cand = torch.tensor(reg_to_cand_list, dtype=torch.long, device=dev)
        cand_item_t = (
            torch.tensor([int(v[4]) for v in valid], dtype=torch.long, device=dev)
            if proc_flat is not None
            else None
        )

        # 1. Batched calibrated affinity with grad scaling
        assert aff_all is not None
        if not use_biophys and direct_dg_all is not None:
            aff_all = aff_all + self.assay_layer.signed_scale(aff_ep) * direct_dg_all
        aff_all = self._apply_elution_affinity_grad_scale(aff_all)

        # 2. Batched APC selection (1 GEMM for apm_state.selection)
        apm_sel_all: torch.Tensor | None = None
        if self.harmonized_apc:
            if proc_flat is not None and proc_flat["apc_states"] is not None:
                apc_states = proc_flat["apc_states"].index_select(0, cand_item_t)
            else:
                apc_states = torch.stack([v[4]["state_diagnostics"]["state"] for v in valid], dim=0)
            apm_sel_all = (
                self._harmonized_apm_state().selection(hidden_all)
                * apc_states.index_select(0, reg_to_cand)
            ).sum(-1)

        # 3. Batched shared processing allele-specific selection (1 GEMM + unique-allele grooves)
        shared_sel_all: torch.Tensor | None = None
        shared_pmhc_apc_all: torch.Tensor | None = None
        shared_groove_shift_c: torch.Tensor | None = None
        shared_locus_shift_c: torch.Tensor | None = None
        shared_edit_alpha_c: torch.Tensor | None = None
        bio_stab_for_edit: torch.Tensor | None = None
        if self.config.elution_shared_processing:
            sh = self.elution_shared
            sh_flat = proc_flat["shared_flat"] if proc_flat is not None else None
            if sh_flat is not None:
                reg_spans_f = sh_flat["reg_spans"]
                reg_g_idxs = [
                    pos
                    for v in valid
                    for pos in range(reg_spans_f[int(v[4])][0], reg_spans_f[int(v[4])][1])
                ]
                reg_scores_all = sh_flat["reg_scores_all"].index_select(
                    0, torch.tensor(reg_g_idxs, dtype=torch.long, device=dev)
                )
            else:
                reg_scores_all = torch.cat([v[4]["shared_inv"]["reg_scores"] for v in valid], dim=0)
            # Batch unique allele grooves once
            al_to_idx: dict[tuple[str, str], int] = {}
            al_list: list[tuple[str, str]] = []
            cand_al_idx: list[int] = []
            for v in valid:
                gk = (v[2].groove1, v[2].groove2)
                ai = al_to_idx.get(gk)
                if ai is None:
                    ai = len(al_list)
                    al_to_idx[gk] = ai
                    al_list.append(gk)
                cand_al_idx.append(ai)
            cand_al_t = torch.tensor(cand_al_idx, dtype=torch.long, device=dev)
            if isinstance(encoded, _LazyPooledMap):
                groove_u = torch.cat(
                    [
                        encoded.gather([g1 for g1, _ in al_list]).detach(),
                        encoded.gather([g2 for _, g2 in al_list]).detach(),
                    ],
                    dim=-1,
                )
            else:
                groove_u = torch.cat(
                    [
                        torch.stack([encoded[g1].detach() for g1, _ in al_list], dim=0),
                        torch.stack([encoded[g2].detach() for _, g2 in al_list], dim=0),
                    ],
                    dim=-1,
                )
            groove_c_u = nn.functional.layer_norm(groove_u, (2 * sh.d_model,))
            zero_c = hidden_all.new_zeros(n_c)
            shared_pmhc_apc_all = reg_scores_all.new_zeros(reg_scores_all.shape)
            shared_groove_shift_c = zero_c
            shared_edit_alpha_c = zero_c
            if sh.pan_columns:
                g_proj_u = sh.groove_proj(groove_c_u)
                e_proj_u = sh.edit_groove(groove_c_u)
                if sh_flat is not None:
                    pmhc_apc_c = sh_flat["pmhc_apc_vecs"].index_select(0, cand_item_t)
                    groove_apc_c = sh_flat["groove_apc_vecs"].index_select(0, cand_item_t)
                    edit_apc_c = sh_flat["edit_apc_vecs"].index_select(0, cand_item_t)
                else:
                    pmhc_apc_c = torch.stack(
                        [v[4]["shared_inv"]["pmhc_apc_vec"] for v in valid], dim=0
                    )
                    groove_apc_c = torch.stack(
                        [v[4]["shared_inv"]["groove_apc_vec"] for v in valid], dim=0
                    )
                    edit_apc_c = torch.stack(
                        [v[4]["shared_inv"]["edit_apc_vec"] for v in valid], dim=0
                    )
                pmhc_cent = nn.functional.layer_norm(hidden_all.detach(), (sh.d_model,))
                raw_pa_all = (
                    sh.pmhc_proj(pmhc_cent) * pmhc_apc_c.index_select(0, reg_to_cand)
                ).sum(-1)
                raw_gs_c = (g_proj_u.index_select(0, cand_al_t) * groove_apc_c).sum(-1)
                raw_ea_c = (e_proj_u.index_select(0, cand_al_t) * edit_apc_c).sum(-1)
                if sh.expressive_asinh:
                    shared_pmhc_apc_all = 1.00 * torch.asinh(raw_pa_all)
                    shared_groove_shift_c = 0.75 * torch.asinh(raw_gs_c)
                    shared_edit_alpha_c = 0.60 * torch.asinh(raw_ea_c)
                else:
                    shared_pmhc_apc_all = 0.25 * torch.tanh(raw_pa_all)
                    shared_groove_shift_c = 0.15 * torch.tanh(raw_gs_c)
                    shared_edit_alpha_c = 0.25 * torch.tanh(raw_ea_c)
                if sh.adaln_swiglu:
                    if sh_flat is not None:
                        apc_vec_c = sh_flat["apc_vecs"].index_select(0, cand_item_t)
                    else:
                        apc_vec_c = torch.stack(
                            [v[4]["shared_inv"]["apc_vec"] for v in valid], dim=0
                        )
                    shared_pmhc_apc_all = shared_pmhc_apc_all + sh.compute_adaln_swiglu_pmhc(
                        hidden_all, apc_vec_c.index_select(0, reg_to_cand)
                    )
            if sh.composable_pathways and hasattr(sh, "tapbpr_edit_groove"):
                if sh_flat is not None:
                    tb_raw = sh_flat.get("tapbpr_levels")
                    tb_c_list = (
                        [tb_raw[int(v[4])] for v in valid]
                        if tb_raw is not None
                        else [0.0] * len(valid)
                    )
                else:
                    tb_c_list = [float(v[4]["shared_inv"].get("tapbpr_level", 0.0)) for v in valid]
                if any(x > 0.0 for x in tb_c_list):
                    tb_u = 0.60 * torch.asinh(sh.tapbpr_edit_groove(groove_c_u).squeeze(-1))
                    tb_lvl_t = shared_edit_alpha_c.new_tensor(tb_c_list)
                    shared_edit_alpha_c = shared_edit_alpha_c + tb_lvl_t * tb_u.index_select(
                        0, cand_al_t
                    )
            shared_locus_shift_c = zero_c
            if sh.hla_columns:
                cls1_c = [ci for ci, v in enumerate(valid) if v[3] == "I"]
                if cls1_c:
                    from .shared_processing import nonneg_bounded

                    l_gates_u = torch.sigmoid(sh.hla_locus_router(groove_c_u))
                    l_gains = nonneg_bounded(sh.hla_locus_gain, cap=0.60)
                    c1_t = torch.tensor(cls1_c, dtype=torch.long, device=dev)
                    c1_al_t = cand_al_t.index_select(0, c1_t)
                    if sh_flat is not None and sh_flat["raw_hla_flat"] is not None:
                        hla_map = sh_flat["raw_hla_item_to_pos"]
                        raw_hla_c1 = sh_flat["raw_hla_flat"].index_select(
                            0,
                            torch.tensor(
                                [hla_map[int(valid[ci][4])] for ci in cls1_c],
                                dtype=torch.long,
                                device=dev,
                            ),
                        )
                    else:
                        raw_hla_c1 = torch.stack(
                            [valid[ci][4]["shared_inv"]["raw_hla"] for ci in cls1_c], dim=0
                        )
                    l_vals = (
                        l_gates_u.index_select(0, c1_al_t) * l_gains.unsqueeze(0) * raw_hla_c1
                    ).sum(-1)
                    shared_locus_shift_c = zero_c.index_copy(0, c1_t, l_vals.to(dtype=zero_c.dtype))
            bio_stab_for_edit = (
                self.biophysics_core.predict_kinetic_encoded(
                    "half_life", bio_lat_all, "I", include_assay_offset=False
                )
                if (self.elution_stability and use_biophys and bio_lat_all is not None)
                else None
            )
            edit_sig_all = aff_dir * aff_all.detach()
            if sh.expressive_asinh and bio_stab_for_edit is not None:
                edit_sig_all = 0.5 * edit_sig_all + 0.5 * bio_stab_for_edit.detach()
            edit_scores_all = shared_edit_alpha_c.index_select(0, reg_to_cand) * edit_sig_all
            shared_sel_all = (
                reg_scores_all
                + shared_pmhc_apc_all
                + shared_groove_shift_c.index_select(0, reg_to_cand)
                + shared_locus_shift_c.index_select(0, reg_to_cand)
                + edit_scores_all
            )

        total_sel_all: torch.Tensor | None = None
        if apm_sel_all is not None and shared_sel_all is not None:
            total_sel_all = apm_sel_all + shared_sel_all
        elif apm_sel_all is not None:
            total_sel_all = apm_sel_all
        elif shared_sel_all is not None:
            total_sel_all = shared_sel_all

        # 4. Batched pmhc_res and stability register scores
        pmhc_res_all: torch.Tensor | None = None
        if self.config.elution_pmhc_residual:
            assert elut_pmhc_res_cache is not None
            pmhc_res_all = (
                elut_pmhc_res_cache.gather_keys(h_keys)
                if isinstance(elut_pmhc_res_cache, _SpanTensorIndex)
                else torch.cat([elut_pmhc_res_cache[hk] for hk in h_keys], dim=0)
            )
            if has_any_elut_pb:
                assert epb_cache is not None
                epb_all = (
                    epb_cache.gather_keys(c_keys)
                    if isinstance(epb_cache, _SpanTensorIndex)
                    else torch.cat([epb_cache[ck] for ck in c_keys], dim=0)
                ).to(dtype=pmhc_res_all.dtype)
                pmhc_res_all = pmhc_res_all + epb_all

        stab_all: torch.Tensor | None = None
        if self.elution_stability:
            if use_biophys and bio_lat_all is not None:
                stab_all = (
                    bio_stab_for_edit
                    if (self.config.elution_shared_processing and bio_stab_for_edit is not None)
                    else self.biophysics_core.predict_kinetic_encoded(
                        "half_life", bio_lat_all, "I", include_assay_offset=False
                    )
                )
            else:
                assert hl_head_cache is not None
                stab_all = (
                    hl_head_cache.gather_keys(h_keys)
                    if isinstance(hl_head_cache, _SpanTensorIndex)
                    else torch.cat([hl_head_cache[hk] for hk in h_keys], dim=0)
                )
                if has_any_stab_pb:
                    assert stab_pb_cache is not None
                    spb_all = (
                        (
                            stab_pb_cache.gather_keys(c_keys)
                            if isinstance(stab_pb_cache, _SpanTensorIndex)
                            else torch.cat([stab_pb_cache[ck] for ck in c_keys], dim=0)
                        )
                        .detach()
                        .to(dtype=stab_all.dtype)
                    )
                    stab_all = stab_all + spb_all
                    cand_cls_t: torch.Tensor | None = None
                    if direct_dg_all is not None and hasattr(self, "stability_dg_coupling"):
                        has_c_i = "I" in self.stability_dg_coupling
                        has_c_ii = "II" in self.stability_dg_coupling
                        if has_c_i or has_c_ii:
                            z0 = stab_all.new_zeros(())
                            coup_2 = torch.stack(
                                [
                                    self.stability_dg_coupling["I"]
                                    .detach()
                                    .to(dtype=stab_all.dtype)
                                    if has_c_i
                                    else z0,
                                    self.stability_dg_coupling["II"]
                                    .detach()
                                    .to(dtype=stab_all.dtype)
                                    if has_c_ii
                                    else z0,
                                ],
                                dim=0,
                            )
                            cand_cls_t = torch.tensor(
                                [0 if v[3] == "I" else 1 for v in valid],
                                dtype=torch.long,
                                device=dev,
                            )
                            c_vec = coup_2.index_select(0, cand_cls_t.index_select(0, reg_to_cand))
                            stab_all = stab_all + c_vec * direct_dg_all.detach().to(
                                dtype=stab_all.dtype
                            )
                    if hasattr(self, "stability_class_offset"):
                        has_o_i = "I" in self.stability_class_offset
                        has_o_ii = "II" in self.stability_class_offset
                        if has_o_i or has_o_ii:
                            z0 = stab_all.new_zeros(())
                            off_2 = torch.stack(
                                [
                                    self.stability_class_offset["I"]
                                    .detach()
                                    .to(dtype=stab_all.dtype)
                                    if has_o_i
                                    else z0,
                                    self.stability_class_offset["II"]
                                    .detach()
                                    .to(dtype=stab_all.dtype)
                                    if has_o_ii
                                    else z0,
                                ],
                                dim=0,
                            )
                            if cand_cls_t is None:
                                cand_cls_t = torch.tensor(
                                    [0 if v[3] == "I" else 1 for v in valid],
                                    dtype=torch.long,
                                    device=dev,
                                )
                            o_vec = off_2.index_select(0, cand_cls_t.index_select(0, reg_to_cand))
                            stab_all = stab_all + o_vec

        # 5. Batched MHC abundance per unique (groove1, groove2, mhc_class)
        mhc_abund_c: torch.Tensor | None = None
        if self.config.elution_mhc_abundance:
            ab_key_to_idx: dict[tuple[str, str, str], int] = {}
            ab_u_list: list[torch.Tensor] = []
            cand_ab_idx: list[int] = []
            has_ab_pocket = self.config.imgt_allele_assay_offset and hasattr(
                self, "elution_mhc_abundance_pocket"
            )
            for v in valid:
                gk = (v[2].groove1, v[2].groove2)
                ak = (gk[0], gk[1], v[3])
                ai = ab_key_to_idx.get(ak)
                if ai is None:
                    ai = len(ab_u_list)
                    ab_key_to_idx[ak] = ai
                    ab = (
                        elut_ab_mlp_cache[gk]
                        if (elut_ab_mlp_cache is not None and gk in elut_ab_mlp_cache)
                        else self.elution_mhc_abundance_mlp(
                            torch.cat([encoded[gk[0]], encoded[gk[1]]], dim=-1)
                        ).squeeze(-1)
                    )
                    if has_ab_pocket:
                        ab_off = (
                            elut_ab_pocket_cache[ak]
                            if (elut_ab_pocket_cache is not None and ak in elut_ab_pocket_cache)
                            else self._pocket_scalar_offset(
                                self.elution_mhc_abundance_pocket, v[2], v[3], dev
                            )
                        )
                        ab = ab + ab_off.to(dtype=ab.dtype)
                    ab_u_list.append(ab)
                cand_ab_idx.append(ai)
            mhc_abund_c = torch.stack(ab_u_list, dim=0).index_select(
                0, torch.tensor(cand_ab_idx, dtype=torch.long, device=dev)
            )

        # 6. Group candidates by (mhc_class, R_c) for pure 2D [M, R] staged elution ops!
        proc_c_all = (
            proc_flat["class_processing"].index_select(0, cand_item_t)
            if proc_flat is not None
            else torch.stack([v[4]["class_processing"] for v in valid], dim=0)
        )
        thermo = self.config.register_pooling_mode == "thermodynamic"
        stab_dir = endpoint_spec("half_life").register_direction if self.elution_stability else 1
        fast_diag = bool(getattr(self, "_fast_train_diagnostics", False))

        groups: dict[tuple[str, int], list[int]] = {}
        for ci, v in enumerate(valid):
            groups.setdefault((v[3], r_lens[ci]), []).append(ci)

        staged_cache = (
            staged_cache_override
            if staged_cache_override is not None
            else batch_caches.setdefault("staged_elut", {})
        )
        full_diag_ids: set[int] = getattr(self, "_full_diag_row_ids", None) or set()
        use_flat_fast = fast_diag and staged_cache_override is None
        is_tcell_nf_only = staged_cache_override is not None
        need_pmhc_res_flat = use_flat_fast and bool(
            getattr(self, "_need_pmhc_residual_diag", False)
        )

        # Pack ALL buckets' candidate & register gather indices into 2 H2D transfers (vs ~54!)
        group_items = list(groups.items())
        all_c_idx_list: list[int] = []
        all_reg_idx_list: list[int] = []
        c_sizes: list[int] = []
        r_sizes: list[int] = []
        for (_mc, _r_len), c_idxs in group_items:
            all_c_idx_list.extend(c_idxs)
            c_sizes.append(len(c_idxs))
            r_start = len(all_reg_idx_list)
            for ci in c_idxs:
                all_reg_idx_list.extend(range(spans[ci][0], spans[ci][1]))
            r_sizes.append(len(all_reg_idx_list) - r_start)
        c_idx_splits = torch.tensor(all_c_idx_list, dtype=torch.long, device=dev).split(c_sizes)
        reg_idx_splits = torch.tensor(all_reg_idx_list, dtype=torch.long, device=dev).split(r_sizes)

        flat_total_chunks: list[torch.Tensor] = []
        flat_pmhc_res_chunks: list[torch.Tensor] = []
        flat_key_to_pos: dict[tuple[int, str, str, str, tuple[float, ...]], int] = {}
        flat_offset = 0

        gg_cache_elut = batch_caches.get("groove_geom") if batch_caches is not None else None
        for grp_i, ((mc, r_len), c_idxs) in enumerate(group_items):
            cls_idx = 0 if mc == "I" else 1
            base_beta = self._register_beta(mc)
            m_cnt = len(c_idxs)
            c_idx_t = c_idx_splits[grp_i]
            reg_idx_t = reg_idx_splits[grp_i]
            need_bucket_full_diag = (not use_flat_fast and not is_tcell_nf_only) or (
                bool(full_diag_ids) and any(id(valid[ci][1]) in full_diag_ids for ci in c_idxs)
            )

            aff_b = aff_all.index_select(0, reg_idx_t).view(m_cnt, r_len)
            proc_b = proc_c_all.index_select(0, c_idx_t)
            if self.config.unified_groove_geometry and gg_cache_elut is not None:
                sc_mc = 1 if mc == "I" else 0
                b_scales = torch.stack(
                    [
                        gg_cache_elut[(valid[ci][2].groove1, valid[ci][2].groove2, sc_mc)][
                            "reg_beta_scale"
                        ]
                        for ci in c_idxs
                    ],
                    dim=0,
                ).to(dtype=aff_b.dtype)
                beta_vec = base_beta * b_scales  # [m_cnt]
                beta_2d = beta_vec.unsqueeze(1)  # [m_cnt, 1]
            else:
                beta_vec = base_beta
                beta_2d = base_beta

            # Register pooling for affinity
            signed_aff = aff_dir * aff_b * beta_2d
            if r_len == 1:
                pooled_aff = aff_b[:, 0]
                attn_b = aff_b.new_ones((m_cnt, 1)) if need_bucket_full_diag else None
                log_w = None
            else:
                log_w = signed_aff.log_softmax(dim=1)
                attn_b = log_w.exp() if need_bucket_full_diag else None
                if thermo:
                    pooled_aff = aff_dir * torch.logsumexp(signed_aff, dim=1) / beta_vec
                else:
                    pooled_aff = (
                        aff_dir * (torch.logsumexp(signed_aff, dim=1) - math.log(r_len)) / beta_vec
                    )

            if self.config.elution_pmhc_residual:
                lin_w = nn.functional.softplus(self.elution_binding_linear[cls_idx])
                sat_g = nn.functional.softplus(self.elution_binding_sat_gain[cls_idx])
                sat_s = nn.functional.softplus(self.elution_binding_sat_slope[cls_idx])
                sat_c = self.elution_binding_sat_center[cls_idx]
                binding_b = -lin_w * pooled_aff + sat_g * torch.sigmoid(
                    -sat_s * (pooled_aff - sat_c)
                )
            else:
                binding_b = -self.elution_affinity_weight * pooled_aff

            exo_mask_b = None
            if self.config.composable_processing_pathways:
                from .shared_processing import resolve_composable_pathway_gates

                exo_flags = [
                    max(resolve_composable_pathway_gates(valid[ci][1].context)[:3]) for ci in c_idxs
                ]
                if any(f != 1.0 for f in exo_flags):
                    exo_mask_b = binding_b.new_tensor(exo_flags)
            elif self.config.exogenous_loading_bypass:
                exo_flags = [
                    0.0 if valid[ci][1].context.delivery in ("peptide", "preformed_pmhc") else 1.0
                    for ci in c_idxs
                ]
                if any(f == 0.0 for f in exo_flags):
                    exo_mask_b = binding_b.new_tensor(exo_flags)
            gated_proc_b = None
            if self.config.elution_transmission_gating:
                proc_scale = nn.functional.softplus(self.elution_proc_gate_scale[cls_idx])
                if self.config.elution_proc_gate_max_scale is not None:
                    proc_scale = torch.clamp(
                        proc_scale, max=float(self.config.elution_proc_gate_max_scale)
                    )
                gated_proc_b = proc_scale * nn.functional.logsigmoid(
                    proc_b + self.elution_proc_gate_bias[cls_idx]
                )
                if exo_mask_b is not None:
                    gated_proc_b = gated_proc_b * exo_mask_b
                    proc_b = proc_b * exo_mask_b
                total_b = binding_b + gated_proc_b
            else:
                if exo_mask_b is not None:
                    proc_b = proc_b * exo_mask_b
                total_b = binding_b + proc_b

            pmhc_res_b = None
            pmhc_res_pooled_b = None
            if pmhc_res_all is not None:
                pmhc_res_b = pmhc_res_all.index_select(0, reg_idx_t).view(m_cnt, r_len)
                if r_len == 1:
                    pmhc_res_pooled_b = pmhc_res_b[:, 0]
                else:
                    assert log_w is not None
                    pmhc_res_pooled_b = torch.logsumexp(log_w + pmhc_res_b, dim=1)
                if self.config.elution_transmission_gating:
                    cap = float(self.config.elution_pmhc_residual_cap or 1.5)
                    pmhc_res_pooled_b = (
                        cap * torch.asinh(pmhc_res_pooled_b / cap)
                        if self.config.apc_expressive_asinh
                        else cap * torch.tanh(pmhc_res_pooled_b / cap)
                    )
                total_b = total_b + pmhc_res_pooled_b
                if r_len > 1:
                    assert log_w is not None
                    log_w = (log_w + pmhc_res_b).log_softmax(dim=1)
                    if need_bucket_full_diag:
                        attn_b = log_w.exp()

            aff_attn_before_sel = attn_b
            sel_b = None
            sel_pooled_b = None
            if total_sel_all is not None:
                sel_b = total_sel_all.index_select(0, reg_idx_t).view(m_cnt, r_len)
                if r_len == 1:
                    sel_pooled_b = sel_b[:, 0]
                else:
                    assert log_w is not None
                    sel_pooled_b = torch.logsumexp(log_w + sel_b, dim=1)
                    if need_bucket_full_diag:
                        attn_b = (log_w + sel_b).softmax(dim=1)
                total_b = total_b + sel_pooled_b

            det_pool_b = None
            if need_bucket_full_diag and shared_sel_all is not None:
                sh_sel_b = shared_sel_all.index_select(0, reg_idx_t).view(m_cnt, r_len)
                if r_len == 1:
                    det_pool_b = sh_sel_b[:, 0]
                else:
                    det_log_w = (aff_dir * aff_b.detach() * beta_2d).log_softmax(dim=1)
                    det_pool_b = torch.logsumexp(det_log_w + sh_sel_b, dim=1)

            stab_term_b = None
            if stab_all is not None:
                stab_b = self._apply_elution_stability_grad_scale(
                    stab_all.index_select(0, reg_idx_t).view(m_cnt, r_len)
                )
                if r_len == 1:
                    pooled_stab = stab_b[:, 0]
                else:
                    signed_st = stab_dir * stab_b * beta_2d
                    if thermo:
                        pooled_stab = stab_dir * torch.logsumexp(signed_st, dim=1) / beta_vec
                    else:
                        pooled_stab = (
                            stab_dir
                            * (torch.logsumexp(signed_st, dim=1) - math.log(r_len))
                            / beta_vec
                        )
                if self.config.elution_pmhc_residual:
                    raw_sw = self.elution_stability_class_weight[cls_idx]
                    stab_w = (
                        nn.functional.softplus(raw_sw)
                        if self.config.elution_stability_positive
                        else raw_sw
                    )
                else:
                    stab_w = self.elution_stability_weight
                stab_term_b = stab_w * pooled_stab
                total_b = total_b + stab_term_b

            abund_b = None
            if mhc_abund_c is not None:
                abund_b = mhc_abund_c.index_select(0, c_idx_t)
                total_b = total_b + abund_b

            if is_tcell_nf_only:
                total_u = total_b.unbind(0)
                for pos_m, ci in enumerate(c_idxs):
                    staged_cache[valid[ci][0]] = (None, total_u[pos_m], None, None, {})
                continue

            if use_flat_fast:
                flat_total_chunks.append(total_b)
                if need_pmhc_res_flat:
                    flat_pmhc_res_chunks.append(
                        pmhc_res_pooled_b
                        if pmhc_res_pooled_b is not None
                        else total_b.new_zeros(m_cnt)
                    )
                for pos_m, ci in enumerate(c_idxs):
                    flat_key_to_pos[valid[ci][0]] = flat_offset + pos_m
                flat_offset += m_cnt
                if not need_bucket_full_diag:
                    continue

            assert attn_b is not None and aff_attn_before_sel is not None
            entropy_b = (
                attn_b.new_zeros(m_cnt)
                if r_len == 1
                else -(attn_b * attn_b.clamp_min(1e-12).log()).sum(dim=1)
            )

            # Unpack with .unbind(0) once per bucket (only for eval/full-diag rows)
            aff_u = aff_b.unbind(0)
            total_u = total_b.unbind(0)
            attn_u = attn_b.unbind(0)
            entropy_u = entropy_b.unbind(0)
            binding_u = binding_b.unbind(0)
            proc_u = proc_b.unbind(0)
            gated_proc_u = gated_proc_b.unbind(0) if gated_proc_b is not None else None
            pmhc_res_p_u = pmhc_res_pooled_b.unbind(0) if pmhc_res_pooled_b is not None else None
            pmhc_res_u = (
                pmhc_res_b.unbind(0) if (pmhc_res_b is not None and not fast_diag) else None
            )
            sel_p_u = sel_pooled_b.unbind(0) if sel_pooled_b is not None else None
            sel_u = sel_b.unbind(0) if (sel_b is not None and not fast_diag) else None
            aff_attn_u = (
                aff_attn_before_sel.unbind(0) if (sel_p_u is not None and not fast_diag) else None
            )
            stab_u = stab_term_b.unbind(0) if stab_term_b is not None else None
            abund_u = abund_b.unbind(0) if abund_b is not None else None
            det_pool_u = det_pool_b.unbind(0) if det_pool_b is not None else None
            sh_g_u = (
                shared_groove_shift_c.index_select(0, c_idx_t).unbind(0)
                if shared_groove_shift_c is not None
                else None
            )
            sh_l_u = (
                shared_locus_shift_c.index_select(0, c_idx_t).unbind(0)
                if shared_locus_shift_c is not None
                else None
            )
            sh_e_u = (
                shared_edit_alpha_c.index_select(0, c_idx_t).unbind(0)
                if shared_edit_alpha_c is not None
                else None
            )

            for pos_m, ci in enumerate(c_idxs):
                v = valid[ci]
                if use_flat_fast and id(v[1]) not in full_diag_ids:
                    continue
                proc_entry = v[4]
                terms: dict[str, Any] = {
                    "binding": binding_u[pos_m],
                    "processing": proc_u[pos_m],
                }
                if gated_proc_u is not None:
                    terms["gated_processing"] = gated_proc_u[pos_m]
                if pmhc_res_p_u is not None:
                    terms["pmhc_residual"] = pmhc_res_p_u[pos_m]
                    if pmhc_res_u is not None:
                        terms["pmhc_residual_scores"] = pmhc_res_u[pos_m]
                if sel_p_u is not None:
                    terms["selection"] = sel_p_u[pos_m]
                    if sel_u is not None and aff_attn_u is not None:
                        terms["selection_scores"] = sel_u[pos_m]
                        terms["affinity_weights"] = aff_attn_u[pos_m]
                if stab_u is not None:
                    terms["stability"] = stab_u[pos_m]
                if abund_u is not None:
                    terms["mhc_abundance"] = abund_u[pos_m]
                if proc_entry["state_diagnostics"] is not None:
                    terms["apc_state"] = proc_entry["state_diagnostics"]
                if proc_entry["junction_terms"] is not None:
                    terms["junction_processing"] = proc_entry["junction_terms"]
                if proc_entry["shared_inv"] is not None:
                    assert (
                        sh_g_u is not None
                        and sh_l_u is not None
                        and sh_e_u is not None
                        and det_pool_u is not None
                    )
                    inv = proc_entry["shared_inv"]
                    sh_terms: dict[str, Any] = {
                        "supply_core": inv["supply_core"],
                        "apc_yield_shift": inv["yield_shift"],
                        "register_overhang_scores": inv["reg_scores"],
                        "groove_apc_shift": sh_g_u[pos_m],
                        "hla_locus_shift": sh_l_u[pos_m],
                        "chaperone_edit_alpha": sh_e_u[pos_m],
                        "selection_detached_pool": det_pool_u[pos_m],
                    }
                    if not fast_diag:
                        assert shared_pmhc_apc_all is not None
                        s0, s1 = spans[ci]
                        sh_terms["pmhc_apc_scores"] = shared_pmhc_apc_all[s0:s1]
                    if inv["masked_pan"] is not None:
                        sh_terms["signed_apc_features"] = inv["masked_pan"]
                    terms["shared_processing"] = sh_terms
                staged_cache[v[0]] = (
                    aff_u[pos_m],
                    total_u[pos_m],
                    attn_u[pos_m],
                    entropy_u[pos_m],
                    terms,
                )

        if use_flat_fast and flat_total_chunks:
            total_flat = (
                flat_total_chunks[0]
                if len(flat_total_chunks) == 1
                else torch.cat(flat_total_chunks, dim=0)
            )
            pmhc_res_flat = (
                (
                    flat_pmhc_res_chunks[0]
                    if len(flat_pmhc_res_chunks) == 1
                    else torch.cat(flat_pmhc_res_chunks, dim=0)
                )
                if (need_pmhc_res_flat and flat_pmhc_res_chunks)
                else None
            )
            batch_caches["staged_elut_flat"] = (total_flat, flat_key_to_pos, pmhc_res_flat)

    def forward(self, rows: Sequence[Observation]) -> list[Prediction]:
        if not rows:
            return []
        self._last_biophysics_latents = [] if hasattr(self, "biophysics_core") else None
        prevalidated: frozenset[int] | None = getattr(self, "_prevalidated_row_ids", None)
        for row in rows:
            if prevalidated is None or id(row) not in prevalidated:
                row.validate(self.config.max_length)
            if row.endpoint != "identity" and row.endpoint not in self.config.endpoints:
                raise ValueError(f"endpoint not allocated: {row.endpoint}")
            if row.endpoint != "identity" and endpoint_spec(row.endpoint).quantitative:
                dom = quantity_domain(row.endpoint)
                assert dom is not None
                if row.quantity_contract != self.config.quantity_domains[dom]:
                    raise ValueError("quantity measurement contract differs from checkpoint domain")
        encoded, token_states = self._encode(rows)
        disable_vec = bool(getattr(self, "_disable_batch_vectorization", False))
        pocket_cache: dict[tuple[str, str, int], torch.Tensor] | None
        batch_caches: dict[str, Any] | None
        if disable_vec:
            id_logits_cache, id_probs_cache = None, None
            pocket_cache, batch_caches, interaction_cache = None, None, None
        else:
            id_logits_cache, id_probs_cache = self._precompute_identities(rows, encoded)
            pocket_cache = {}
            batch_caches = {}
            interaction_cache = self._precompute_interactions(
                rows,
                token_states,
                encoded=encoded,
                id_probs_cache=id_probs_cache,
                pocket_cache=pocket_cache,
                batch_caches=batch_caches,
            )
            self._precompute_row_processing(
                rows,
                encoded,
                token_states,
                id_logits_cache=id_logits_cache,
                id_probs_cache=id_probs_cache,
                batch_caches=batch_caches,
            )
        ms_base_cache = batch_caches.get("ms_base") if batch_caches is not None else None
        ms_final_cache = batch_caches.get("ms_final") if batch_caches is not None else None
        ms_final_flat = batch_caches.get("ms_final_flat") if batch_caches is not None else None
        hoisted_ms_gate_scale = (
            self._elution_ms_gate_scale_clamped()
            if (self.config.elution_transmission_gating and hasattr(self, "elution_ms_gate_scale"))
            else None
        )
        hoisted_cal_scales = (
            1.0 + 0.50 * torch.tanh(self.elution_shared.logit_temp)
            if (self.staged_elution and self.config.elution_shared_processing)
            else None
        )
        zero_0_hoisted = self._zero(0)
        hoisted_zero_offsets: dict[str, torch.Tensor] = {}
        for ep_off_name, off_mod in self.offsets.items():
            if (
                not self.config.observation_features
                or not endpoint_spec(ep_off_name).observation_covariates
            ):
                hoisted_zero_offsets[ep_off_name] = off_mod(zero_0_hoisted).squeeze(-1)

        # Vectorized fast-path elution bag pooling + cal_scale + MS + offset (when fast_diag=True).
        # Collapses ~160 per-row stacks + ~280 scalar ops into ~8 fused GPU kernels!
        fast_diag = bool(getattr(self, "_fast_train_diagnostics", False))
        full_diag_ids: set[int] = getattr(self, "_full_diag_row_ids", None) or set()
        self._last_fast_elution_aux = None
        fast_elut_preds: dict[int, Prediction] = {}
        staged_elut_flat = (
            batch_caches.get("staged_elut_flat") if batch_caches is not None else None
        )
        if (
            fast_diag
            and self.staged_elution
            and staged_elut_flat is not None
            and ms_final_flat is not None
            and "elution_observation" in hoisted_zero_offsets
        ):
            total_flat, flat_key_to_pos, pmhc_res_flat = staged_elut_flat
            ms_flat_vec, ms_flat_map, elut_delta_flat = ms_final_flat
            row_meta_map = batch_caches.get("row_meta", {}) if batch_caches is not None else {}
            fe_rows: list[Observation] = []
            fe_cand_pos_lists: list[list[int]] = []
            fe_ms_idxs: list[int] = []
            fe_pi_list: list[float] = []
            fe_all_pure_cls = True
            fe_pure_cls_idxs: list[int] = []
            for row in rows:
                if row.endpoint != "elution_observation" or id(row) in full_diag_ids:
                    continue
                ms_i = ms_flat_map.get(id(row))
                if ms_i is None:
                    continue
                rm = row_meta_map.get(id(row))
                if rm is None:
                    continue
                eff_row, j_vars, _j_prior, _r_cell = rm
                if j_vars and len(j_vars) > 1:
                    continue
                uniq_mhc: dict[
                    tuple[str, str, str | None, str | None, str | None, str | None], MHCInput
                ] = {}
                for mhc in eff_row.mhc:
                    uk = (
                        mhc.groove1,
                        mhc.groove2,
                        mhc.mhc_class,
                        mhc.class_override,
                        mhc.species1,
                        mhc.species2,
                    )
                    uniq_mhc.setdefault(uk, mhc)
                if not uniq_mhc:
                    continue
                c_positions: list[int] = []
                n_c1 = 0
                ok_all = True
                for mhc in uniq_mhc.values():
                    mc = mhc.class_override or mhc.mhc_class
                    if mc not in ("I", "II"):
                        ok_all = False
                        break
                    tp = self._resolve_tail_probs(eff_row, mhc, id_probs_cache)
                    if tp is None:
                        ok_all = False
                        break
                    pos = flat_key_to_pos.get((id(eff_row), mhc.groove1, mhc.groove2, mc, tp))
                    if pos is None:
                        ok_all = False
                        break
                    c_positions.append(pos)
                    if mc == "I":
                        n_c1 += 1
                if not ok_all:
                    continue
                k_bag = len(c_positions)
                p_i = n_c1 / k_bag
                if p_i == 1.0:
                    fe_pure_cls_idxs.append(0)
                elif p_i == 0.0:
                    fe_pure_cls_idxs.append(1)
                else:
                    fe_all_pure_cls = False
                fe_rows.append(row)
                fe_cand_pos_lists.append(c_positions)
                fe_ms_idxs.append(ms_i)
                fe_pi_list.append(p_i)

            if fe_rows:
                dev_f = total_flat.device
                dt_f = total_flat.dtype
                n_fe = len(fe_rows)
                k_max = max(len(x) for x in fe_cand_pos_lists)
                cand_idx_arr = np.zeros((n_fe, k_max), dtype=np.int64)
                valid_mask_arr = np.zeros((n_fe, k_max), dtype=np.bool_)
                log_k_arr = np.zeros(n_fe, dtype=np.float32)
                all_flat_cand_pos: list[int] = []
                for r_i, c_pos in enumerate(fe_cand_pos_lists):
                    k_b = len(c_pos)
                    cand_idx_arr[r_i, :k_b] = c_pos
                    valid_mask_arr[r_i, :k_b] = True
                    log_k_arr[r_i] = math.log(k_b)
                    all_flat_cand_pos.extend(c_pos)
                non_blk = dev_f.type == "cuda"
                cand_idx_t = torch.from_numpy(cand_idx_arr).to(device=dev_f, non_blocking=non_blk)
                valid_mask_t = torch.from_numpy(valid_mask_arr).to(
                    device=dev_f, non_blocking=non_blk
                )
                scores_mat = total_flat[cand_idx_t]
                bag_mode = self.config.elution_bag_pooling
                if bag_mode == "noisy_or":
                    a_sum = (
                        nn.functional.softplus(scores_mat)
                        .masked_fill(~valid_mask_t, 0.0)
                        .sum(dim=1)
                    )
                    pooled_fe = torch.where(
                        a_sum > 20.0,
                        a_sum + torch.log1p(-torch.exp(-a_sum)),
                        torch.expm1(a_sum).clamp_min(1e-30).log(),
                    )
                else:
                    gamma = (
                        float(self.config.elution_bag_norm_power)
                        if bag_mode == "power_norm"
                        else 1.0
                    )
                    lse_fe = torch.logsumexp(
                        scores_mat.masked_fill(~valid_mask_t, float("-inf")), dim=1
                    )
                    if gamma == 0.0:
                        pooled_fe = lse_fe
                    else:
                        log_k_t = torch.from_numpy(log_k_arr).to(
                            device=dev_f, dtype=dt_f, non_blocking=non_blk
                        )
                        pooled_fe = lse_fe - gamma * log_k_t
                if hoisted_cal_scales is not None:
                    if fe_all_pure_cls:
                        cls_t = torch.tensor(fe_pure_cls_idxs, dtype=torch.long, device=dev_f)
                        cal_w = hoisted_cal_scales.index_select(0, cls_t)
                    else:
                        pi_t = torch.tensor(fe_pi_list, dtype=dt_f, device=dev_f)
                        cal_w = pi_t * hoisted_cal_scales[0] + (1.0 - pi_t) * hoisted_cal_scales[1]
                    pooled_fe = cal_w * pooled_fe
                ms_idx_t = torch.tensor(fe_ms_idxs, dtype=torch.long, device=dev_f)
                ms_fe_vec = ms_flat_vec.index_select(0, ms_idx_t)
                elut_logits_all = (
                    pooled_fe + ms_fe_vec + hoisted_zero_offsets["elution_observation"]
                )
                for slot_i, row in enumerate(fe_rows):
                    fast_elut_preds[id(row)] = Prediction(
                        row.observation_id,
                        row.endpoint,
                        _flat_value_ref=_FlatValueRef(elut_logits_all, slot_i),
                    )
                self._last_fast_elution_aux = {
                    "row_ids": frozenset(id(r) for r in fe_rows),
                    "row_id_to_slot": {id(r): i for i, r in enumerate(fe_rows)},
                    "elution_presentation": pooled_fe,
                    "ms_response": ms_fe_vec,
                    "ms_elution_delta": (
                        elut_delta_flat.index_select(0, ms_idx_t)
                        if elut_delta_flat is not None
                        else None
                    ),
                    "pmhc_residual": (
                        pmhc_res_flat.index_select(
                            0, torch.tensor(all_flat_cand_pos, dtype=torch.long, device=dev_f)
                        )
                        if pmhc_res_flat is not None
                        else None
                    ),
                }

        results = []
        for row in rows:
            fast_pred = fast_elut_preds.get(id(row))
            if fast_pred is not None:
                results.append(fast_pred)
                continue
            output = Prediction(row.observation_id, row.endpoint)
            if row.endpoint == "identity":
                mhc = row.mhc[0] if row.mhc else None
                output.identity = self._identity(row, mhc, encoded, id_logits_cache=id_logits_cache)
                probabilities = self._identity_probs(
                    row, mhc, output.identity, id_probs_cache=id_probs_cache
                )
                species, mhc_class, _, cell = self._resolve(
                    row, mhc, output.identity, probabilities=probabilities
                )
                output.diagnostics = {
                    "species": {key: asdict(value) for key, value in species.items()},
                    "class": asdict(mhc_class) if mhc_class else None,
                    "cell_context": {**asdict(cell), "applies_to_endpoint": False},
                    "auxiliary": {
                        name: asdict(value)
                        for name, value in self._auxiliary(
                            row, output.identity, probabilities=probabilities
                        ).items()
                    },
                }
                results.append(output)
                continue
            spec = endpoint_spec(row.endpoint)
            route = spec.route
            if route in (
                "bulk",
                "digest",
                "detector",
                "proteasome",
                "elution_processing",
                "untyped_mhc_ms",
            ):
                output.identity = self._identity(
                    row, None, encoded, id_logits_cache=id_logits_cache
                )
                probabilities = self._identity_probs(
                    row, None, output.identity, id_probs_cache=id_probs_cache
                )
                output.diagnostics["auxiliary"] = {
                    name: asdict(value)
                    for name, value in self._auxiliary(
                        row, output.identity, probabilities=probabilities
                    ).items()
                }
            if "ms_response" in spec.parts:
                if ms_final_cache is not None and id(row) in ms_final_cache:
                    ms_val, elut_delta = ms_final_cache[id(row)]
                    if elut_delta is not None:
                        output.diagnostics["ms_elution_delta"] = elut_delta
                    output.components["ms_response"] = ms_val
                elif ms_final_flat is not None and id(row) in ms_final_flat[1]:
                    _mf_vec, _mf_map, _mf_ed = ms_final_flat
                    _mf_i = _mf_map[id(row)]
                    ms_val = _mf_vec[_mf_i]
                    if _mf_ed is not None and row.endpoint in (
                        "elution_observation",
                        "elution_processing_observation",
                        "untyped_mhc_ms_observation",
                    ):
                        output.diagnostics["ms_elution_delta"] = _mf_ed[_mf_i]
                    output.components["ms_response"] = ms_val
                else:
                    if ms_base_cache is not None and id(row) in ms_base_cache:
                        ms_val = ms_base_cache[id(row)]
                    else:
                        ms_pep_emb = (
                            encoded[row.peptide].detach()
                            if route in ("proteasome", "elution_processing", "untyped_mhc_ms")
                            else encoded[row.peptide]
                        )
                        ms_features = torch.cat(
                            [
                                ms_pep_emb,
                                self._covariates(
                                    self.config.acquisition_features,
                                    row.context.acquisition,
                                    row.context.acquisition_units,
                                    self.config.acquisition_units,
                                ),
                            ]
                        )
                        ms_val = self._component_score(
                            row.endpoint, "ms_response", self.ms_fusion(ms_features)
                        )
                    if self.config.ms_elution_alkylation_delta and hasattr(
                        self, "ms_elution_alkylation"
                    ):
                        is_elut_ep = row.endpoint in (
                            "elution_observation",
                            "elution_processing_observation",
                            "untyped_mhc_ms_observation",
                        )
                        alk_cache = (
                            batch_caches.get("ms_elut_alk") if batch_caches is not None else None
                        )
                        if alk_cache is not None and (row.peptide, is_elut_ep) in alk_cache:
                            ms_delta, elut_delta = alk_cache[(row.peptide, is_elut_ep)]
                            ms_delta = ms_delta.to(dtype=ms_val.dtype)
                            elut_delta = elut_delta.to(dtype=ms_val.dtype)
                        else:
                            ms_delta, elut_delta = self.ms_elution_alkylation(
                                row.peptide,
                                is_elution=is_elut_ep,
                                device=ms_val.device,
                                dtype=ms_val.dtype,
                            )
                        ms_val = ms_val + ms_delta
                        if is_elut_ep:
                            output.diagnostics["ms_elution_delta"] = elut_delta
                    if self.config.ms_assay_layer and hasattr(self, "ms_assay"):
                        ms_assay_cache = (
                            batch_caches.get("ms_assay") if batch_caches is not None else None
                        )
                        if ms_assay_cache is not None and id(row) in ms_assay_cache:
                            ms_val = ms_val + ms_assay_cache[id(row)].to(dtype=ms_val.dtype)
                        else:
                            ms_val = ms_val + self.ms_assay(
                                row.peptide,
                                row.context.ms_assay,
                                device=ms_val.device,
                                dtype=ms_val.dtype,
                            )
                    if hoisted_ms_gate_scale is not None and row.endpoint == "elution_observation":
                        ms_val = hoisted_ms_gate_scale * nn.functional.logsigmoid(
                            ms_val + self.elution_ms_gate_bias
                        )
                    output.components["ms_response"] = ms_val
            if route in ("bulk", "digest"):
                enzyme = row.context.enzyme
                if enzyme is not None and enzyme not in self.config.enzymes:
                    raise ValueError(f"enzyme outside checkpoint vocabulary: {enzyme}")
                enz_oh = self._tensor(
                    [float(enzyme == name) for name in (*self.config.enzymes, None)]
                )
                prep_cov = self._covariates(
                    self.config.preparation_features,
                    row.context.preparation,
                    row.context.preparation_units,
                    self.config.preparation_units,
                )
                if self.config.bulk_digest_boundary_only and hasattr(self, "boundary_digest"):
                    digest_hidden = self.boundary_digest(
                        row.peptide,
                        row.context.source_n,
                        row.context.source_c,
                        row.context.n_terminus,
                        row.context.c_terminus,
                        enz_oh,
                        prep_cov,
                    )
                else:
                    features = [encoded[row.peptide]]
                    if self.config.source_context:
                        features.append(self._source(row, encoded))
                    features.append(enz_oh)
                    features.append(prep_cov)
                    digest_hidden = self.digest_fusion(torch.cat(features))
                output.components["digest"] = self._component_score(
                    row.endpoint, "digest", digest_hidden
                )
            if route == "untyped_mhc_ms":
                # Untyped / pooled MHC-eluted MS (unknown donor alleles):
                # Supervises MS detectability & protocol bias (ms_fusion + ms_score +
                # ms_elution_alkylation + ms_assay) while a dedicated class-specific
                # nuisance head absorbs population-average MHC binding + length filters.
                # Guarantees EXACT 0.0 gradient into processing, binding, stability, and encoder.
                nuis_cls = str(row.provenance.get("processing_mhc_class", "I"))
                if nuis_cls not in self.untyped_mhc_nuisance:
                    nuis_cls = next(iter(self.untyped_mhc_nuisance))
                nuis_cache = (
                    batch_caches.get("untyped_mhc_nuis") if batch_caches is not None else None
                )
                if nuis_cache is not None and id(row) in nuis_cache:
                    nuis_val = nuis_cache[id(row)]
                else:
                    nuis_val = self.untyped_mhc_nuisance[nuis_cls](
                        encoded[row.peptide].detach()
                    ).squeeze(-1)
                output.components["untyped_mhc_nuisance"] = nuis_val
            if route in ("proteasome", "elution_processing"):
                # Detached allele-agnostic processing + MS supervision:
                # - "proteasome" (e.g. Goldberg 2025 MAPP): Class I intracellular cleavage.
                # - "elution_processing": truly allele-less Class I or Class II MS observations.
                # Detaches peptide encoder embeddings and token states so gradients update ONLY
                # processing/cleavage heads + ms_response with exact 0.0 gradient into MHC
                # binding, stability, or shared residue embeddings.
                proc_cls = (
                    "I"
                    if route == "proteasome"
                    else str(row.provenance.get("processing_mhc_class", "I"))
                )
                pep_emb_det = encoded[row.peptide].detach()
                tok_det = {k: v.detach() for k, v in token_states.items()}
                ctx_w = _first_linear_in_features(self.elution_processing) - int(
                    self.config.d_model
                )
                null_ctx = pep_emb_det.new_zeros(ctx_w)
                eff_proc_row, proc_j_vars, proc_j_prior = self._resolve_candidate_junctions(row)

                j_items = (
                    proc_j_vars
                    if (proc_j_vars is not None and len(proc_j_vars) > 1)
                    else (eff_proc_row,)
                )
                proc_vals: list[torch.Tensor] = []
                for r_item in j_items:
                    val = self._processing_score(torch.cat([pep_emb_det, null_ctx]), proc_cls)
                    if self.config.elution_junction_processing:
                        j_state = (
                            pep_emb_det.new_zeros(self.elution_junction.state_width)
                            if getattr(self.elution_junction, "state_width", 0)
                            else None
                        )
                        corr_j, _ = self.elution_junction(r_item, tok_det, proc_cls, j_state)
                        val = val + corr_j
                    if self.config.elution_shared_processing:
                        val = val + self.elution_shared.supply_core_only(r_item, tok_det, proc_cls)
                    if self.config.elution_flank_cnn_w12 and hasattr(self, "elution_flank_cnn"):
                        nj, cj, jm = encode_junction_windows(
                            r_item.peptide,
                            r_item.context.source_n,
                            r_item.context.source_c,
                            r_item.context.n_terminus,
                            r_item.context.c_terminus,
                        )
                        val = (
                            val
                            + self.elution_flank_cnn.score_tensors(
                                torch.tensor([nj], dtype=torch.long, device=pep_emb_det.device),
                                torch.tensor([cj], dtype=torch.long, device=pep_emb_det.device),
                                torch.tensor(
                                    [jm], dtype=pep_emb_det.dtype, device=pep_emb_det.device
                                ),
                                proc_cls,
                            )[0]
                        )
                    proc_vals.append(val)

                if len(proc_vals) > 1:
                    proc_stack = torch.stack(proc_vals, dim=0)
                    tau = float(self.config.candidate_junction_temp)
                    prior_t = torch.tensor(
                        proc_j_prior
                        if proc_j_prior is not None
                        else [1.0 / len(proc_vals)] * len(proc_vals),
                        dtype=proc_stack.dtype,
                        device=proc_stack.device,
                    )
                    log_prior = torch.log(prior_t.clamp_min(1e-12))
                    proc_val = tau * torch.logsumexp(log_prior + proc_stack / tau, dim=0)
                else:
                    proc_val = proc_vals[0]
                output.components["processing"] = proc_val
            if route in ("pmhc", "cellular", "tcr", "tcr_cellular"):
                # Resolve candidate junctions once per row (only for cellular routes;
                # pmhc endpoints stay strictly context-invariant).
                row_meta = (
                    batch_caches.get("row_meta", {}).get(id(row))
                    if batch_caches is not None
                    else None
                )
                if row_meta is not None:
                    eff_row, junction_variants, junction_prior, row_cell = row_meta
                else:
                    if route in ("cellular", "tcr_cellular"):
                        eff_row, junction_variants, junction_prior = (
                            self._resolve_candidate_junctions(row)
                        )
                    else:
                        eff_row, junction_variants, junction_prior = row, None, None
                    row_cell = (
                        None
                        if disable_vec
                        else resolve_cell_context(
                            eff_row.context,
                            self.config.cell_types,
                            self.config.cytokines,
                            self.config.cytokine_dose_units,
                            self.config.cytokine_duration_features,
                            strict=eff_row.endpoint != "identity"
                            and endpoint_spec(eff_row.endpoint).route
                            in ("cellular", "tcr_cellular"),
                            processing_pathways=self.config.processing_pathways,
                            interventions=self.config.interventions,
                            ordinal_scales=self.config.ordinal_scales,
                            shared_gene_perturbations=self.config.elution_shared_processing,
                        )
                    )
                # Provenance differences do not duplicate a biological candidate.
                unique = {}
                for mhc in eff_row.mhc:
                    key = (
                        mhc.groove1,
                        mhc.groove2,
                        mhc.mhc_class,
                        mhc.class_override,
                        mhc.species1,
                        mhc.species2,
                    )
                    unique.setdefault(key, mhc)
                vectors, diagnostics, panel_per_cand = [], [], []
                tcell_panel_per_cand, tcell_intensity_per_cand = [], []
                row_context_cache: dict = {}
                row_proc_cache: dict | None = (
                    None
                    if disable_vec
                    else (
                        batch_caches.get("precomp_row_proc")
                        if (batch_caches is not None and "precomp_row_proc" in batch_caches)
                        else {}
                    )
                )
                for mhc in unique.values():
                    (
                        vector,
                        identity,
                        diagnostic,
                        panel,
                        tcell_panel,
                        tcell_intensity_panel,
                    ) = self._pmhc(
                        eff_row,
                        mhc,
                        encoded,
                        token_states,
                        interaction_cache=interaction_cache,
                        pocket_cache=pocket_cache,
                        batch_caches=batch_caches,
                        id_logits_cache=id_logits_cache,
                        id_probs_cache=id_probs_cache,
                        row_context_cache=row_context_cache,
                        row_proc_cache=row_proc_cache,
                        precomputed_cell=row_cell,
                        junction_variants=junction_variants,
                        junction_prior=junction_prior,
                    )
                    vectors.append(vector)
                    diagnostics.append(diagnostic)
                    if panel:
                        panel_per_cand.append(panel)
                    if tcell_panel:
                        tcell_panel_per_cand.append(tcell_panel)
                    if tcell_intensity_panel:
                        tcell_intensity_per_cand.append(tcell_intensity_panel)
                    if len(unique) == 1:
                        output.identity = identity
                        output.assay_values = panel
                        output.tcell_values = tcell_panel
                        output.tcell_intensity_values = tcell_intensity_panel
                if len(unique) > 1 and tcell_panel_per_cand:
                    # Multi-allele T-cell bag (donor haplotype/serotype): exact noisy-OR over
                    # candidate alleles (positive if any allele presents and triggers T cells).
                    for track_key in tcell_panel_per_cand[0]:
                        track_stack = torch.stack([p[track_key] for p in tcell_panel_per_cand])
                        output.tcell_values[track_key] = self._candidate_mean(
                            "elution_observation", track_stack
                        )
                        if (
                            tcell_intensity_per_cand
                            and len(tcell_intensity_per_cand) == len(tcell_panel_per_cand)
                            and track_key in tcell_intensity_per_cand[0]
                        ):
                            weights = torch.softmax(track_stack.detach(), dim=0)
                            int_stack = torch.stack(
                                [p[track_key] for p in tcell_intensity_per_cand]
                            )
                            output.tcell_intensity_values[track_key] = (
                                weights.unsqueeze(-1) * int_stack
                            ).sum(dim=0)
                output.diagnostics["candidates"] = diagnostics
                cand_assay_panels: dict[str, torch.Tensor] = {}
                if row.endpoint == "tcell_response" and self.config.tcell_staged:
                    tc_keys = (
                        "tcell_recognition",
                        "tcr_bulge_propensity",
                        "tcell_pmhc_supply",
                        "tcell_multimer_binding",
                        "tcell_functional_response",
                    )
                    for tc_key in tc_keys:
                        cand_vals = []
                        for diag in diagnostics:
                            reg_vals = [
                                float(reg["class_probability"]) * reg["tcell_terms"][tc_key]
                                for reg in diag.get("registers", ())
                                if "tcell_terms" in reg and tc_key in reg["tcell_terms"]
                            ]
                            if reg_vals:
                                cand_vals.append(torch.stack(reg_vals).sum(0))
                        if cand_vals:
                            output.components[tc_key] = torch.stack(cand_vals).mean(0)
                if "cellular" in spec.parts:
                    staged = self.staged_elution and row.endpoint == "elution_observation"
                    if len(vectors) == 1 and (
                        row.endpoint == "elution_observation"
                        and self.config.elution_bag_pooling != "noisy_or"
                    ):
                        pooled_score = vectors[0]
                    else:
                        scores = torch.stack(vectors)
                        pooled_score = self._candidate_mean(row.endpoint, scores)
                    if staged and hoisted_cal_scales is not None:
                        p_i = sum(d["class"]["probabilities"][0] for d in diagnostics) / len(
                            diagnostics
                        )
                        p_ii = sum(d["class"]["probabilities"][1] for d in diagnostics) / len(
                            diagnostics
                        )
                        if p_i == 1.0:
                            pooled_score = hoisted_cal_scales[0] * pooled_score
                        elif p_ii == 1.0:
                            pooled_score = hoisted_cal_scales[1] * pooled_score
                        else:
                            pooled_score = (
                                p_i * hoisted_cal_scales[0] + p_ii * hoisted_cal_scales[1]
                            ) * pooled_score
                    output.components["elution_presentation" if staged else "cellular"] = (
                        pooled_score
                    )
                    if staged:
                        output.diagnostics["elution_staging"] = {
                            "mode": self.config.elution_staging,
                            "affinity_endpoint": self.config.elution_affinity_endpoint,
                            "affinity_detached": self.config.elution_detach_affinity,
                            "stability_term": self.elution_stability,
                            "processing_term": (
                                "processing"
                                if self.config.source_context
                                else "processing_peptide_only"
                            ),
                            "processing_identified": False,
                        }
                        if self.config.elution_pathway_conditioning:
                            output.diagnostics["elution_staging"]["pathway_conditioned"] = True
                        if self.config.elution_shared_processing:
                            output.diagnostics["elution_staging"]["shared_processing"] = True
                else:
                    if len(vectors) > 1:
                        cand_scores = torch.stack(vectors)
                        output.value = self._candidate_mean(row.endpoint, cand_scores)
                        output.diagnostics["pmhc_candidate_values"] = cand_scores
                        if panel_per_cand and len(panel_per_cand) == len(vectors):
                            for track_key in panel_per_cand[0]:
                                track_stack = torch.stack([p[track_key] for p in panel_per_cand])
                                cand_assay_panels[track_key] = track_stack
                                output.assay_values[track_key] = self._candidate_mean(
                                    row.endpoint, track_stack
                                )
                    else:
                        output.value = vectors[0]
            if row.endpoint in self.offsets:
                if row.endpoint in hoisted_zero_offsets:
                    off_val = hoisted_zero_offsets[row.endpoint]
                else:
                    covariates = self._covariates(
                        self.config.observation_features,
                        row.context.observation,
                        row.context.observation_units,
                        self.config.observation_units,
                    )
                    off_val = self.offsets[row.endpoint](covariates).squeeze(-1)
                output.value = sum(output.components.values()) + off_val
            output.reference_value = (
                output.components.get("tcell_recognition")
                if row.endpoint == "tcell_response" and self.config.tcell_staged
                else None
                if row.endpoint == "tcell_response" and self.config.tcell_tracks
                else output.value
            )
            selected = self.assay_selection(row)
            if selected is not None:
                output.value = output.assay_values[selected.key]
                if route in ("pmhc", "cellular", "tcr", "tcr_cellular") and (
                    selected.key in cand_assay_panels
                ):
                    output.diagnostics["pmhc_candidate_values"] = cand_assay_panels[selected.key]
            selected_tcell = self.tcell_selection(row)
            if selected_tcell is not None:
                output.value = output.tcell_values[selected_tcell.key]
                output.tcell_intensity_value = output.tcell_intensity_values.get(selected_tcell.key)
            if row.endpoint in self.assay_endpoints:
                output.diagnostics["measurement"] = {
                    "selected_track": selected.key if selected else None,
                    "method": asdict(observation_method(row)),
                    "mode": self.config.assay_mode,
                    "reference_interpretation": (
                        "unknown-method prediction from the shared decoder, "
                        "not thermodynamic affinity"
                    ),
                }
            if row.endpoint == "tcell_response" and self.config.tcell_tracks:
                output.diagnostics["tcell_measurement"] = {
                    "selected_track": selected_tcell.key if selected_tcell else None,
                    "unknown_track_fallback": bool(
                        selected_tcell is not None
                        and selected_tcell not in self.config.tcell_tracks
                    ),
                    "output_descriptor_only": True,
                    "conditional_intensity_levels": ["low", "intermediate", "high"],
                }
            results.append(output)
        return results

    def build_binding_pair_rows(
        self, pairs: Sequence[tuple[str, Any, str]], *, id_prefix: str = "allele_swap"
    ) -> list[Observation]:
        """Build pure pMHC binding Observation rows (`ic50` reference track, no flanks/MS)."""
        if not pairs:
            return []
        aff_ep = self.config.elution_affinity_endpoint or (
            "ic50"
            if "ic50" in self.assay_endpoints
            else (self.assay_endpoints[0] if self.assay_endpoints else None)
        )
        if aff_ep is None or not self.assay_endpoints:
            raise ValueError("score_binding_pairs requires an allocated affinity assay endpoint")
        return [
            Observation(
                observation_id=f"{id_prefix}:{idx}",
                endpoint=aff_ep,
                source=id_prefix,
                peptide=pep,
                mhc=(
                    (
                        replace(mhc, mhc_class=cls, class_override=None)
                        if (mhc.class_override or mhc.mhc_class) != cls
                        else mhc
                    ),
                ),
                split="predict",
            )
            for idx, (pep, mhc, cls) in enumerate(pairs)
        ]

    def score_binding_pairs(self, pairs: Sequence[tuple[str, Any, str]]) -> torch.Tensor:
        """Score pure calibrated pMHC binding (`ic50` reference track, lower = tighter)
        for a batch of `(peptide, mhc, mhc_class)` pairs with ZERO processing, ZERO flanks,
        and ZERO MS bias — used by `AlleleSwapPool` cross-allele binding contrasts.
        """
        if not pairs:
            return self._zero(0)
        synth_rows = self.build_binding_pair_rows(pairs, id_prefix="allele_swap")
        preds = self.forward(synth_rows)
        values: list[torch.Tensor] = []
        for pred in preds:
            val = pred.value
            assert val is not None
            values.append(val)
        return torch.stack(values)

    def capabilities(self) -> dict:
        outputs = {
            name: self.support.get(
                name, {"status": "not_allocated", "observations": 0, "validation": "not_evaluated"}
            )
            for name in dict.fromkeys((*ENDPOINTS, *self.config.endpoints, *IDENTITY_TASKS))
        }
        components = {}
        for name, anchor, mixtures, allocated in (
            (
                "ms_response",
                "ms_response",
                (
                    "bulk_observation",
                    "elution_observation",
                    "proteasome_observation",
                    "elution_processing_observation",
                    "untyped_mhc_ms_observation",
                ),
                hasattr(self, "ms_score"),
            ),
            ("digest", "digest_observation", ("bulk_observation",), hasattr(self, "digest_score")),
            (
                "cellular",
                None,
                ("elution_observation",),
                "elution_observation" in self.config.endpoints,
            ),
        ):
            status = "random/untrained" if allocated else "not_allocated"
            if anchor and outputs[anchor]["status"] in ("directly_supervised", "pretrained_frozen"):
                status = outputs[anchor]["status"]
            elif any(
                outputs[endpoint]["status"] in ("directly_supervised", "pretrained_frozen")
                for endpoint in mixtures
            ):
                status = "indirectly_trained"
            components[name] = {
                "status": status,
                "validation": "not_evaluated",
                "identifiable_from_mixture_labels_alone": False,
                "frozen": allocated and frozen_output(self, f"component:{name}"),
            }
        source_membership = {
            name: {
                "status": (
                    "not_allocated"
                    if "peptide_source" not in self.identity_heads
                    else "directly_supervised"
                    if values
                    else "random/untrained"
                ),
                "observed_labels": sorted(values),
                "validation": self.support.get("peptide_source", {}).get(
                    "validation", "not_evaluated"
                ),
            }
            for name, values in self.source_label_support.items()
        }
        quantity_components = {}
        for domain, readouts in self.quantity_scores.items():
            assert isinstance(readouts, nn.ModuleDict)
            quantity_components[domain] = {}
            for component in readouts:
                relevant = [
                    name
                    for name in self.config.endpoints
                    if quantity_domain(name) == domain and component in endpoint_spec(name).parts
                ]
                direct = [
                    name
                    for name in relevant
                    if len(endpoint_spec(name).parts) == 1
                    and outputs[name]["status"] in ("directly_supervised", "pretrained_frozen")
                ]
                indirect = [
                    name
                    for name in relevant
                    if outputs[name]["status"] in ("directly_supervised", "pretrained_frozen")
                ]
                quantity_components[domain][component] = {
                    "status": "directly_supervised"
                    if direct
                    else "indirectly_trained"
                    if indirect
                    else "random/untrained",
                    "anchor_endpoints": direct,
                    "validation": "not_evaluated",
                    "identifiable_from_mixture_labels_alone": False,
                    "contract": asdict(self.config.quantity_domains[domain]),
                    "frozen": frozen_output(self, f"component:{component}:{domain}"),
                }
        return {
            "outputs": outputs,
            "assay_tracks": self.assay_capabilities(),
            "tcell_tracks": self.tcell_capabilities(),
            "components": components,
            "source_membership": source_membership,
            "quantity_components": quantity_components,
            "freeze": {
                "targets": list(self.frozen_targets),
                "parameters": sorted(self.frozen_parameters),
            },
        }

    def predict(self, rows: Sequence[Observation]) -> list[Prediction]:
        """Inference refuses random requested outputs; qualification stays visible."""
        track_support = None
        tcell_support = None
        for row in rows:
            row.validate(self.config.max_length)
            selected = self.assay_selection(row)
            self.tcell_selection(row)
            if selected is not None:
                if track_support is None:
                    track_support = self.assay_capabilities()
                if track_support[selected.key]["status"] == "random/untrained":
                    raise ValueError(f"assay track: no trained support for {selected.key}")
            if row.endpoint == "tcell_response" and self.config.tcell_tracks:
                if tcell_support is None:
                    tcell_support = self.tcell_capabilities()
                unsupported = [
                    key
                    for key, value in tcell_support.items()
                    if value["status"] == "random/untrained"
                    or (
                        self.config.tcell_ordinal_loss_weight > 0
                        and value["conditional_ordinal_status"] == "random/untrained"
                    )
                ]
                if unsupported:
                    raise ValueError(
                        "T-cell tracks lack direct trained support: " + ", ".join(unsupported)
                    )
            relevant_identity = tuple(
                name for name in self.config.identity_tasks if has_identity_input(row, name)
            )
            requested = (
                relevant_identity
                if row.endpoint == "identity"
                else (row.endpoint, *relevant_identity)
            )
            if not requested:
                raise ValueError("no allocated identity capability for these inputs")
            if "peptide_source" in requested:
                missing_categories = [
                    key for key, values in self.source_label_support.items() if not values
                ]
                if missing_categories:
                    raise ValueError(f"untrained peptide source outputs: {missing_categories}")
            if row.endpoint != "identity" and endpoint_spec(row.endpoint).route in (
                "cellular",
                "tcr_cellular",
            ):
                unsupported = (
                    set(row.context.components) | set(row.context.component_overrides)
                ) - set(self.config.components)
                if unsupported:
                    raise ValueError(
                        "unsupported APC component effects: " + ", ".join(sorted(unsupported))
                    )
            for name in requested:
                if self.support.get(name, {}).get("status", "not_allocated") in (
                    "not_allocated",
                    "random/untrained",
                ):
                    raise ValueError(f"{name}: no trained output support")
            if row.endpoint != "identity" and any(
                not (candidate.class_override or candidate.mhc_class) for candidate in row.mhc
            ):
                if self.support.get("mhc_class", {}).get("status") not in (
                    "directly_supervised",
                    "pretrained_frozen",
                ):
                    raise ValueError("inferred class requires trained identity support")
        required = {name for name, _ in self.named_parameters() if name.startswith("encoder.")}
        prefixes = set()
        for row in rows:
            prefixes.update(
                f"identity_heads.{task}."
                for task in self.config.identity_tasks
                if has_identity_input(row, task)
            )
            if row.endpoint == "identity":
                continue
            route = endpoint_spec(row.endpoint).route
            if route in ("pmhc", "cellular", "tcr", "tcr_cellular"):
                prefixes.update(
                    (
                        "groove_segment.",
                        "groove_topology_emb.",
                        "pmhc_topology_emb.",
                        "imgt_slot_embedding.",
                        "imgt_pocket_cross.",
                        "imgt_pocket_allele_encoder.",
                        "groove_self_attn.",
                        "groove_self_norm.",
                        "groove_self_gate",
                        "query_n_anchor.",
                        "query_c_anchor.",
                        "query_class_emb.",
                        "groove_pocket_",
                        "pmhc_fusion.",
                        "pmhc_pfr_mlp.",
                        "pmhc_refine.",
                        "residue_interaction.",
                        "residue_interaction_2.",
                        "interaction_norm.",
                        "interaction_norm_2.",
                        "interaction_ffn.",
                        "interaction_ffn_norm.",
                        "interaction_self_attn.",
                        "interaction_self_norm.",
                        "interaction_self_gate",
                        "interaction_anchor_proj.",
                        "interaction_anchor_norm.",
                    )
                )
                if len(row.peptide) > 9 and any(
                    (mhc.class_override or mhc.mhc_class) != "I" for mhc in row.mhc
                ):
                    prefixes.add("register_score.")
            staged_row = self.staged_elution and row.endpoint == "elution_observation"
            if staged_row:
                required.update(staged_elution_parameters(self))
            elif route in ("cellular", "tcr", "tcr_cellular"):
                prefixes.add("context_fusion.")
            spec = endpoint_spec(row.endpoint)
            if "ms_response" in spec.parts:
                prefixes.add("ms_fusion.")
                if self.config.ms_elution_alkylation_delta:
                    if row.endpoint == "elution_observation":
                        prefixes.add("ms_elution_alkylation.")
                    else:
                        prefixes.add("ms_elution_alkylation.biophys.")
                if self.config.ms_assay_layer and row.context.ms_assay:
                    for axis, val in row.context.ms_assay.items():
                        if val and val != "unknown":
                            required.add(f"ms_assay.weights.{axis}.{val}")
                            required.add(f"ms_assay.biases.{axis}.{val}")
                if (
                    self.config.elution_transmission_gating
                    and row.endpoint == "elution_observation"
                ):
                    prefixes.update(("elution_ms_gate_", "elution_proc_gate_"))
            if route in ("bulk", "digest"):
                if self.config.bulk_digest_boundary_only:
                    prefixes.add("boundary_digest.")
                else:
                    prefixes.add("digest_fusion.")
            domain = quantity_domain(row.endpoint)
            for part in spec.parts:
                prefixes.add(
                    f"quantity_scores.{domain}.{part}."
                    if domain is not None
                    else "ms_score."
                    if part == "ms_response"
                    else f"{part}_score."
                )
            prefixes.update((f"heads.{row.endpoint}.", f"offsets.{row.endpoint}."))
            if row.endpoint == "tcell_response" and self.config.tcell_tracks:
                required.update(
                    self.tcell_assay_layer.dependencies(
                        ordinal=self.config.tcell_ordinal_loss_weight > 0
                    )
                )
                if self.config.tcell_staged:
                    required.update(self.tcell_staged_head.dependencies())
        required.update(
            name
            for name, _ in self.named_parameters()
            if any(name.startswith(prefix) for prefix in prefixes)
        )
        missing = required - self.trained_parameters
        if missing:
            raise ValueError(
                "requested path contains parameters without gradient/update evidence: "
                + ", ".join(sorted(missing))
            )
        was_training = self.training
        try:
            self.eval()
            with torch.no_grad(), feature_inputs(self, enforce=True):
                result = self(rows)
                for output in result:
                    output.diagnostics["support"] = self.capabilities()
                return result
        finally:
            self.train(was_training)

    def _encode_sequence_map(self, seqs: Sequence[str]) -> dict[str, torch.Tensor]:
        """Encode a deduplicated list of canonical AA sequences to pooled `(d_model,)` vectors."""
        uniq = list(dict.fromkeys(s for s in seqs if s))
        if not uniq:
            return {}
        dev = next(self.parameters()).device
        by_len: dict[int, list[str]] = {}
        for s in uniq:
            by_len.setdefault(len(s), []).append(s)
        out: dict[str, torch.Tensor] = {}
        for length, bucket in by_len.items():
            arr = np.zeros((len(bucket), length), dtype=np.int64)
            for row_i, s in enumerate(bucket):
                raw_b = np.frombuffer(s.encode("ascii"), dtype=np.uint8)
                arr[row_i, : raw_b.size] = _AA_ASCII_LUT[raw_b]
            tokens = torch.from_numpy(arr).to(device=dev)
            pooled, _ = self.encoder(tokens)
            for idx, s in enumerate(bucket):
                out[s] = pooled[idx]
        return out

    def predict_all(
        self,
        rows: Sequence[Observation],
        *,
        receptors: Sequence[str | ReceptorInput] = STANDARD_RECEPTOR_BUNDLE,
    ) -> list[dict[str, Any]]:
        """Simultaneous full-DAG inference emitting Q0–Q5 for every input observation.

        Guarantees causal isolation by construction:
          - **Q0 (`q0_biophysics`)**: Intrinsic pMHC binding, kinetics (`K_d, k_off, k_on, t_1/2`),
            groove geometry, identity, and all counterfactual binding assay tracks — evaluated with
            a stripped empty `Context()` so flanks/APC/MS/T-cell metadata can NEVER leak into Q0.
          - **Q1 (`q1_peptide_availability`)**: Intracellular generation/processing terms from
            flanks, cellular APC state, and pathway gates.
          - **Q2 (`q2_loading_trafficking`)**: Continuous 5-route `MHCTraffickingModule` simplex
            `(er_plc, tap_independent_er, non_er_tapbpr, endosomal_miic, autophagy_ii)` + APC
            chaperone/editing selection terms.
          - **Q3 (`q3_surface_abundance`)**: MS-free presentation (`Pres` = `log N_surface`).
          - **Q4 (`q4_ms_observation`)**: Apparatus-conditioned `ms_response` and `ms_observation`.
          - **Q5 (`q5_effector_and_tcell`)**: Sequence-conditioned `ReceptorDockingModule` scores
            across any requested vertebrate receptors (`CD8`, `CD4`, `NKG2A`, `KIR3DS1`, `LILRB1`,
            `coreceptor_independent`, or custom `ReceptorInput`), plus simultaneous T-cell assay
            tracks (`pmhc_multimer` strictly bypassing APC processing!) and ordinal intensities.
        """
        if not rows:
            return []
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                has_ic50 = "ic50" in self.assay_endpoints or "ic50" in self.config.endpoints
                has_hl = "half_life" in self.config.endpoints
                has_elut = "elution_observation" in self.config.endpoints
                has_tc = "tcell_response" in self.config.endpoints

                pmhc_idx = [i for i, r in enumerate(rows) if r.mhc and r.peptide]

                # Q0: Strict context-free intrinsic pMHC binding & stability
                ic50_by_i: dict[int, Prediction] = {}
                hl_by_i: dict[int, Prediction] = {}
                if pmhc_idx and has_ic50:
                    ic50_rows = [
                        replace(rows[i], endpoint="ic50", context=Context()) for i in pmhc_idx
                    ]
                    for i, pred in zip(pmhc_idx, self(ic50_rows), strict=True):
                        ic50_by_i[i] = pred
                if pmhc_idx and has_hl:
                    hl_rows = [
                        replace(rows[i], endpoint="half_life", context=Context()) for i in pmhc_idx
                    ]
                    for i, pred in zip(pmhc_idx, self(hl_rows), strict=True):
                        hl_by_i[i] = pred

                # Q1–Q4: Cellular processing, presentation (Pres), and MS observation
                elut_by_i: dict[int, Prediction] = {}
                if pmhc_idx and has_elut:
                    elut_rows = [replace(rows[i], endpoint="elution_observation") for i in pmhc_idx]
                    for i, pred in zip(pmhc_idx, self(elut_rows), strict=True):
                        elut_by_i[i] = pred

                # Q5 (T-cell): Simultaneous TCellTracks + multimer (strictly APC-free) vs functional
                tc_by_i: dict[int, Prediction] = {}
                if pmhc_idx and has_tc:
                    tc_rows = [replace(rows[i], endpoint="tcell_response") for i in pmhc_idx]
                    for i, pred in zip(pmhc_idx, self(tc_rows), strict=True):
                        tc_by_i[i] = pred

                # Shared sequence encoding for Q0 groove geometry, Q2 trafficking & Q5 docking
                resolved_recs = [resolve_receptor(r) for r in receptors]
                need_extra_enc = bool(
                    pmhc_idx
                    and (
                        hasattr(self, "groove_geometry")
                        or hasattr(self, "mhc_trafficking")
                        or hasattr(self, "receptor_docking")
                    )
                )
                enc_map: dict[str, torch.Tensor] = {}
                if need_extra_enc:
                    seq_list: list[str] = []
                    for i in pmhc_idx:
                        for m in rows[i].mhc:
                            seq_list.extend([m.groove1, m.groove2])
                            if m.stalk1:
                                seq_list.append(m.stalk1)
                            if m.stalk2:
                                seq_list.append(m.stalk2)
                    if hasattr(self, "receptor_docking"):
                        for rec in resolved_recs:
                            if rec.chain1:
                                seq_list.append(rec.chain1)
                            if rec.chain2:
                                seq_list.append(rec.chain2)
                    enc_map = self._encode_sequence_map(seq_list)

                outputs: list[dict[str, Any]] = []
                for idx, row in enumerate(rows):
                    ic_p = ic50_by_i.get(idx)
                    hl_p = hl_by_i.get(idx)
                    el_p = elut_by_i.get(idx)
                    tc_p = tc_by_i.get(idx)

                    # Extract Q0 groove geometry per MHC candidate
                    gg_list: list[dict[str, float]] = []
                    if idx in ic50_by_i or idx in elut_by_i:
                        if hasattr(self, "groove_geometry"):
                            for m in row.mhc:
                                mc = m.class_override or m.mhc_class or "I"
                                sc = 1.0 if mhc_grooves_on_same_chain(m, mc) else 0.0
                                g1_e = enc_map[m.groove1].unsqueeze(0)
                                g2_e = enc_map[m.groove2].unsqueeze(0)
                                gp = self.groove_geometry.predict_allele_params(
                                    g1_e, g2_e, g1_e.new_tensor([[sc]])
                                )
                                gg_list.append({k: float(v.item()) for k, v in gp.items()})

                    q0: dict[str, Any] | None = None
                    if row.mhc and row.peptide:
                        kinetics: dict[str, Any] = {}
                        if ic_p is not None:
                            for k in ("log10_kd", "log10_koff", "log10_kon", "log10_half_life"):
                                if k in ic_p.components:
                                    kinetics[k] = ic_p.components[k]
                        if hl_p is not None and hl_p.value is not None:
                            kinetics["half_life"] = hl_p.value
                        q0 = {
                            "ic50": ic_p.value if ic_p is not None else None,
                            "binding_assays": dict(ic_p.assay_values) if ic_p is not None else {},
                            "kinetics": kinetics,
                            "groove_geometry": gg_list,
                            "identity": dict(ic_p.identity) if ic_p is not None else {},
                        }

                    # Q1 & Q2 & Q3 & Q4 from elution DAG + MHCTraffickingModule
                    q1: dict[str, Any] | None = None
                    q2: dict[str, Any] | None = None
                    q3: dict[str, Any] | None = None
                    q4: dict[str, Any] | None = None
                    if el_p is not None:
                        cands_diag = el_p.diagnostics.get("candidates") or ()
                        e_terms = (
                            dict(cands_diag[0].get("elution_terms") or {})
                            if cands_diag and isinstance(cands_diag[0], dict)
                            else {}
                        )
                        q1 = {
                            "processing": e_terms.get("processing"),
                            "delivery": row.context.delivery,
                            "has_flanks": bool(row.context.source_n or row.context.source_c),
                        }
                        traff_list: list[dict[str, float]] = []
                        if hasattr(self, "mhc_trafficking"):
                            pw_map = {
                                **dict(row.context.processing_pathways),
                                **dict(row.context.pathway_overrides),
                            }
                            pw_names = (
                                "cytosolic_proteasome",
                                "tap_transport",
                                "erap_trimming",
                                "plc_tapasin",
                                "tapbpr",
                            )
                            pg_vals = [
                                0.0
                                if (
                                    pw_map.get(pn) is not None
                                    and getattr(pw_map[pn], "state", "unknown") == "absent"
                                )
                                else 1.0
                                for pn in pw_names
                            ]
                            for m in row.mhc:
                                g1_e = enc_map[m.groove1].unsqueeze(0)
                                g2_e = enc_map[m.groove2].unsqueeze(0)
                                s1_e = enc_map[m.stalk1].unsqueeze(0) if m.stalk1 else None
                                s2_e = enc_map[m.stalk2].unsqueeze(0) if m.stalk2 else None
                                pg_t = g1_e.new_tensor([pg_vals])
                                tr = self.mhc_trafficking(
                                    g1_e, g2_e, s1_e, s2_e, pathway_gates=pg_t
                                )
                                traff_list.append(
                                    {
                                        r_n: float(tr["by_route"][r_n].item())
                                        for r_n in TRAFFICKING_ROUTES
                                    }
                                )
                        q2 = {
                            "trafficking_routes": traff_list,
                            "apc_selection": e_terms.get("apc_selection"),
                            "mhc_abundance": e_terms.get("mhc_abundance"),
                            "binding_term": e_terms.get("binding"),
                            "stability_term": e_terms.get("stability"),
                        }
                        pres_t = el_p.components.get("elution_presentation")
                        ms_t = el_p.components.get("ms_response")
                        q3 = {
                            "elution_presentation": pres_t,
                            "surface_abundance_logit": pres_t,
                        }
                        q4 = {
                            "ms_response": ms_t,
                            "ms_observation": el_p.value,
                        }

                    # Q5: Sequence-conditioned receptor docking + simultaneous T-cell tracks
                    q5: dict[str, Any] | None = None
                    if row.mhc and row.peptide:
                        dock_by_rec: dict[str, list[dict[str, float]]] = {}
                        if hasattr(self, "receptor_docking"):
                            for rec in resolved_recs:
                                per_mhc: list[dict[str, float]] = []
                                r1_e = enc_map[rec.chain1].unsqueeze(0) if rec.chain1 else None
                                r2_e = enc_map[rec.chain2].unsqueeze(0) if rec.chain2 else None
                                for m in row.mhc:
                                    g1_e = enc_map[m.groove1].unsqueeze(0)
                                    g2_e = enc_map[m.groove2].unsqueeze(0)
                                    s1_e = enc_map[m.stalk1].unsqueeze(0) if m.stalk1 else None
                                    s2_e = enc_map[m.stalk2].unsqueeze(0) if m.stalk2 else None
                                    dk = self.receptor_docking(g1_e, g2_e, s1_e, s2_e, r1_e, r2_e)
                                    per_mhc.append(
                                        {
                                            "logit": float(dk["logit"].item()),
                                            "prob": float(dk["prob"].item()),
                                            "stalk_score": float(dk["stalk_score"].item()),
                                            "groove_score": float(dk["groove_score"].item()),
                                        }
                                    )
                                dock_by_rec[rec.name] = per_mhc
                        q5 = {
                            "receptor_docking": dock_by_rec,
                            "tcell_recognition": (
                                tc_p.components.get("tcell_recognition")
                                if tc_p is not None
                                else None
                            ),
                            "tcell_multimer_binding": (
                                tc_p.components.get("tcell_multimer_binding")
                                if tc_p is not None
                                else None
                            ),
                            "tcell_functional_response": (
                                tc_p.components.get("tcell_functional_response")
                                if tc_p is not None
                                else None
                            ),
                            "tcell_values": dict(tc_p.tcell_values) if tc_p is not None else {},
                            "tcell_intensity_values": (
                                dict(tc_p.tcell_intensity_values) if tc_p is not None else {}
                            ),
                        }

                    outputs.append(
                        {
                            "observation_id": row.observation_id,
                            "q0_biophysics": q0,
                            "q1_peptide_availability": q1,
                            "q2_loading_trafficking": q2,
                            "q3_surface_abundance": q3,
                            "q4_ms_observation": q4,
                            "q5_effector_and_tcell": q5,
                        }
                    )
                return outputs
        finally:
            self.train(was_training)
