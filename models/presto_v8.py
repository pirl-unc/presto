"""Presto V8: Pure Biological Latent-Chain + Interaction-Node Causal DAG.

Built from three clean, general deep-learning primitives with ZERO sidecars, ZERO
hardcoded dataset lists, ZERO closed-world gene/protease drops, and ZERO opaque hashing:

  1. ``InteractionNode(inputs..., mode)``:
     Combines 2 or 3 biological latent vectors using one of four selectable primitives
     (``concat_ffn``, ``add_proj``, ``hadamard_proj``, ``gated_add_hadamard``) so gradient
     flow and predictive quality can be benchmarked cleanly across interaction operators.
  2. ``ZeroAtWTContextModulator(z_base, z_ctx)``:
     Modulates biological processing/presentation latents by sequence-grounded cellular
     perturbations (perturbed APM genes, cytokines, pharmacological inhibitor targets —
     all encoded via their canonical Ensembl protein sequences through the shared
     ``SequenceEncoder``!), guaranteed exact ``0.0`` delta at wild-type.
  3. ``HeteroscedasticAssayReadout(z_latent, e_output_type) -> (mu, log_var)``:
     Single universal measurement readout emitting both predicted mean ``mu`` and
     aleatoric log-variance ``log_var`` for every biological output. Physical measurement
     toggles (delivery, MS alkylation/instrument, binding assay physics, T-cell assay
     family) enter STRICTLY as terminal output-type embeddings ``e_output_type`` — NEVER
     as inputs to upstream biological latents.

Restores all 7 legacy ``models/presto.py`` generalities inside a strictly causal DAG:
  - Groove cross-chain self-attention (``groove1 <-> groove2``) before pocket extraction
  - Paired ``TCRa/TCRb`` sequence conditioning unified with CD8/CD4/NKG2A/NKG2C/KIR/LILRB1
  - Multi-junction source-protein MIL (``context.candidate_junctions``)
  - Sequence-grounded biological perturbations with continuous activity/dose/duration
  - Open-ended ``quantity_domains`` (zero hardcoded dataset lists)
  - Optional physical ``grooves_on_same_chain`` topology embedding (zero-init)
  - Optional output-only auxiliary identity heads (``mhc_pairing``, ``tcr_pairing``, etc.)
"""

from __future__ import annotations

from collections import ChainMap
from dataclasses import replace
import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..data.biology_sequences import (
    resolve_enzyme_sequences,
)
from ..data.ectodomain import STANDARD_RECEPTOR_BUNDLE, ReceptorInput, resolve_receptor
from ..data.modular import Observation
from .binding_interfaces import (
    BINDING_ROLE_NAMES as BINDING_ROLE_NAMES,
    VALID_PFR_POS_MODES as VALID_PFR_POS_MODES,
    BidirectionalInducedFitBlock as BidirectionalInducedFitBlock,
    CoreRelativePositionEncoder as CoreRelativePositionEncoder,
    DualTerminusEncoder as DualTerminusEncoder,
    GlobalSummaryAdaLN as GlobalSummaryAdaLN,
    Groove3DRBFBias as Groove3DRBFBias,
    GrooveCrossChainBlock as GrooveCrossChainBlock,
    PFRGrooveRimAttention as PFRGrooveRimAttention,
    PairformerMonotoneDPBindingHead as PairformerMonotoneDPBindingHead,
    PairformerSinkhornBindingHead as PairformerSinkhornBindingHead,
    RoPESelfAttentionBlock as RoPESelfAttentionBlock,
    build_imgt_groove_3d_tensors as build_imgt_groove_3d_tensors,
    build_imgt_groove_coords as build_imgt_groove_coords,
    compute_core_relative_template_features as compute_core_relative_template_features,
    get_aa_biophysics_table as get_aa_biophysics_table,
    get_cached_arange as get_cached_arange,
)
from .encoders import MSDualTerminusAdapter, SequenceEncoder
from .erap_kinetics import MechanisticERAPModule
from .execution_policy import (
    CUDA_GROUPED_MM_MAX_GROUPS as CUDA_GROUPED_MM_MAX_GROUPS,
    FixedBucketPadder as FixedBucketPadder,
    HardwareRuntimePlanner as HardwareRuntimePlanner,
    TrainingExecutionPlan as TrainingExecutionPlan,
    V8CompileRegistry as V8CompileRegistry,
    probe_cuda_grouped_mm_autograd as probe_cuda_grouped_mm_autograd,
    resolve_binding_compute_policy as resolve_binding_compute_policy,
)
from .imgt_groove import (
    IMGT_AA_VOCAB_SIZE as IMGT_AA_VOCAB_SIZE,
    VALID_V8_IMGT_GRID_MODES as VALID_V8_IMGT_GRID_MODES,
    align_groove_pan193_seqonly as align_groove_pan193_seqonly,
    init_imgt_core_groove_contact_logits as init_imgt_core_groove_contact_logits,
    pan193_grid_specs as pan193_grid_specs,
    resolve_pan_grid_slots as resolve_pan_grid_slots,
    tcr_kir_rim_grid_specs as tcr_kir_rim_grid_specs,
)
from .lab_digestion import LabDigestionHead, is_mapp_proteasome_observation
from .ms_assay import (
    MS_ASSAY_AXES as MS_ASSAY_AXES,
    MS_ASSAY_VOCAB as MS_ASSAY_VOCAB,
    MSAssayLayer as MSAssayLayer,
    canonicalize_ms_assay_context as canonicalize_ms_assay_context,
    infer_ms_acquisition_paradigm as infer_ms_acquisition_paradigm,
)
from .presto_v6 import (
    DEFAULT_BINDING_ENDPOINTS as DEFAULT_BINDING_ENDPOINTS,
    DEFAULT_CELL_TYPES as DEFAULT_CELL_TYPES,
    _PairBiasedCrossAttn as _PairBiasedCrossAttn,
    _SoftStructuralPocketExtractor as _SoftStructuralPocketExtractor,
    _segment_logsumexp_and_softmax as _segment_logsumexp_and_softmax,
    resolve_row_immune_species as resolve_row_immune_species,
)
from .register_layout import RegisterLayout as RegisterLayout, spans_for_length as spans_for_length
from .v8_binding import (
    GrooveSurfaceTransformer as GrooveSurfaceTransformer,
    _DirectPocketBilinearModule as _DirectPocketBilinearModule,
    _GrooveParameterizedCoreAttention as _GrooveParameterizedCoreAttention,
    _PairContactBlock as _PairContactBlock,
    _PolyGridBlock as _PolyGridBlock,
    _PreLNCrossAttnBlock as _PreLNCrossAttnBlock,
    _PreLNJointBlock as _PreLNJointBlock,
    _SlidingRegisterBindingHead as _SlidingRegisterBindingHead,
    _align_groove_indices_arrays as _align_groove_indices_arrays,
    _call_grouped_mm as _call_grouped_mm,
    _can_use_cuda_grouped_mm as _can_use_cuda_grouped_mm,
    _effective_grouped_mm_dtype as _effective_grouped_mm_dtype,
    _extract_reg_info_cpu as _extract_reg_info_cpu,
    _fourier_pos_embed as _fourier_pos_embed,
    _init_mhc_core_groove_contact_logits as _init_mhc_core_groove_contact_logits,
    _probe_cuda_grouped_mm_autograd as _probe_cuda_grouped_mm_autograd,
    _resample_chain_to_grid as _resample_chain_to_grid,
    _unified_spans_for_len as _unified_spans_for_len,
    decode_binding_register as decode_binding_register,
)
from .v8_config import (
    _AA_ASCII_LUT as _AA_ASCII_LUT,
    _AFFINITY_ENDPOINT_DELTAS as _AFFINITY_ENDPOINT_DELTAS,
    _CANONICAL_CELL_TYPES as _CANONICAL_CELL_TYPES,
    _CANONICAL_OUTPUT_TYPES as _CANONICAL_OUTPUT_TYPES,
    _CANONICAL_PRIOR_BIAS as _CANONICAL_PRIOR_BIAS,
    _CELL_TO_IDX as _CELL_TO_IDX,
    _CELL_TYPE_NORM_ALIASES as _CELL_TYPE_NORM_ALIASES,
    _FLANK_AA_LUT as _FLANK_AA_LUT,
    _LN2_OVER_60_LOG10 as _LN2_OVER_60_LOG10,
    _LOC_TO_IDX as _LOC_TO_IDX,
    _OUT_TYPE_TO_IDX as _OUT_TYPE_TO_IDX,
    AFFINITY_ASSAY_OFFSET_BOUNDS as AFFINITY_ASSAY_OFFSET_BOUNDS,
    STABILITY_HALF_LIFE_HEADS as STABILITY_HALF_LIFE_HEADS,
    VALID_BAG_AGG_MODES as VALID_BAG_AGG_MODES,
    VALID_DISCRETE_TERMINUS_MODES as VALID_DISCRETE_TERMINUS_MODES,
    VALID_GROOVE_GRID_MODES as VALID_GROOVE_GRID_MODES,
    VALID_INTERACTION_MODES as VALID_INTERACTION_MODES,
    VALID_MS_ENCODER_MODES as VALID_MS_ENCODER_MODES,
    VALID_PRESENTATION_BINDING_MODES as VALID_PRESENTATION_BINDING_MODES,
    VALID_Q0_ARCHS as VALID_Q0_ARCHS,
    VALID_READOUT_MODES as VALID_READOUT_MODES,
    VALID_REGISTER_FREE_ENERGY_MODES as VALID_REGISTER_FREE_ENERGY_MODES,
    VALID_SEQUENCE_POS_ENCODINGS as VALID_SEQUENCE_POS_ENCODINGS,
    VALID_TCR_PEP_SURFACE_MODES as VALID_TCR_PEP_SURFACE_MODES,
    VALID_TEACHER_NAMES as VALID_TEACHER_NAMES,
    PrestoV8Config as PrestoV8Config,
    V8Prediction as V8Prediction,
    _aggregate_allele_bag_logits as _aggregate_allele_bag_logits,
    _extract_precursor_charge as _extract_precursor_charge,
    _hard_deadzone_open_gate as _hard_deadzone_open_gate,
    _normalize_cell_type as _normalize_cell_type,
    resolve_binding_output_head as resolve_binding_output_head,
    resolve_stability_output_head as resolve_stability_output_head,
)
from .v8_context import (
    _AA_MONO_MASS as _AA_MONO_MASS,
    _TCELL_PROTOCOL_ALIASES as _TCELL_PROTOCOL_ALIASES,
    _TCELL_PROTOCOL_VOCAB as _TCELL_PROTOCOL_VOCAB,
    ContinuousAssayModulator as ContinuousAssayModulator,
    HeteroscedasticAssayReadout as HeteroscedasticAssayReadout,
    InteractionNode as InteractionNode,
    OutputTypeEmbedder as OutputTypeEmbedder,
    PhysiologicalContextEncoder as PhysiologicalContextEncoder,
    ProteinPoolCNN as ProteinPoolCNN,
    Q5RimEncoder as Q5RimEncoder,
    TeacherAssayHeads as TeacherAssayHeads,
    ZeroAtWTContextModulator as ZeroAtWTContextModulator,
    _LocalizedTCRAttention as _LocalizedTCRAttention,
    _PackedResidues as _PackedResidues,
    _PhysicalIonMobilityHead as _PhysicalIonMobilityHead,
    _WideFlankConv as _WideFlankConv,
    _peptide_im_physics_features as _peptide_im_physics_features,
)
from .v8_panel import (
    forward_observations as _forward_observations_impl,
    predict_panel as _predict_panel_impl,
    predict_panel_eval_body as _predict_panel_eval_body_impl,
    predict_panel_with_batch as _predict_panel_with_batch_impl,
    score_fast_bilinear_proxy as _score_fast_bilinear_proxy_impl,
)
from .v8_priors import (
    _BLOSUM62_AA20 as _BLOSUM62_AA20,
    _PHYSCHEM_AA20 as _PHYSCHEM_AA20,
    _add_allele_panel as _add_allele_panel,
    _compute_groove_slot_entropy_split as _compute_groove_slot_entropy_split,
    _compute_imgt_slot_entropy_split as _compute_imgt_slot_entropy_split,
    clean_v8_state_dict as clean_v8_state_dict,
    compile_v8_submodules as compile_v8_submodules,
    initialize_v8_structural_priors as initialize_v8_structural_priors,
)


class PrestoV8(nn.Module):
    """Unified, zero-sidecar, sequence-grounded causal latent DAG (Presto V8)."""

    def __init__(self, config: PrestoV8Config | None = None) -> None:
        super().__init__()
        self.config = config or PrestoV8Config()
        d = int(self.config.d_model)
        imode = str(self.config.interaction_mode)

        seq_pe_mode = str(self.config.sequence_pos_encoding)
        enc_pos_encoding = (
            "rope" if seq_pe_mode in ("rope", "rope_closed_early_term") else "sinusoidal"
        )

        if self.config.use_streamlined_groove_surface or self.config.use_lean_aligned_encoder:
            # Compact 2-layer Transformer strictly for short peptides & TCR chains, plus O(L)
            # ProteinPoolCNN for long auxiliary proteins (APM genes, cytokines, receptors, stalks).
            self.encoder = SequenceEncoder(
                d_model=d,
                n_layers=min(2, self.config.n_layers),
                n_heads=self.config.n_heads,
                d_ff=max(2 * d, self.config.d_ff // 2),
                dropout=self.config.dropout,
                max_len=self.config.max_length,
                vocab_size=21,
                conformer_kernel_size=int(self.config.conformer_kernel_size),
                pos_encoding=enc_pos_encoding,
                use_qk_norm=bool(self.config.use_qk_norm),
                use_rmsnorm=bool(self.config.use_rmsnorm),
            )
            self.aux_protein_encoder: ProteinPoolCNN | None = ProteinPoolCNN(
                d_model=d, dropout=self.config.dropout, vocab_size=21
            )
        else:
            # Shared SequenceEncoder across macromolecules (peptides, MHC, TCR, NK, APM genes)
            self.encoder = SequenceEncoder(
                d_model=d,
                n_layers=self.config.n_layers,
                n_heads=self.config.n_heads,
                d_ff=self.config.d_ff,
                dropout=self.config.dropout,
                max_len=self.config.max_length,
                vocab_size=21,
                conformer_kernel_size=int(self.config.conformer_kernel_size),
                pos_encoding=enc_pos_encoding,
                use_qk_norm=bool(self.config.use_qk_norm),
                use_rmsnorm=bool(self.config.use_rmsnorm),
            )
            self.aux_protein_encoder = None

        self.groove_surface_encoder: GrooveSurfaceTransformer | None = None

        # Stage 1: MHC Ectodomain & Q0 Binding Architecture
        self.q0_arch = str(self.config.q0_arch)
        self.groove_grid_mode = str(self.config.groove_grid_mode)
        self._imgt_grid_slots: tuple[tuple[str, str], ...] | None = None
        self._imgt_grid_indices: tuple[int, ...] | None = None
        self._imgt_grid_half1_count: int = 0
        self.q0_imgt_aa_emb: nn.Embedding | None = None
        self.q0_imgt_ins_proj: nn.Linear | None = None
        self.groove_chain_emb = nn.Embedding(3, d)  # 0=groove1, 1=groove2, 2=peptide
        nn.init.normal_(self.groove_chain_emb.weight, std=0.2)
        if self.config.use_topology_embedding:
            self.groove_topology_emb: nn.Embedding | None = nn.Embedding(2, d)
            nn.init.normal_(self.groove_topology_emb.weight, std=0.1)
        else:
            self.groove_topology_emb = None

        # 4-domain MHC ectodomain summary z_mhc [d]
        self.mhc_g_proj = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d))
        self.mhc_s1_proj = nn.Linear(d, d, bias=False)
        self.mhc_s2_proj = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.mhc_s1_proj.weight)
        nn.init.zeros_(self.mhc_s2_proj.weight)

        self.groove_cross_sa: nn.MultiheadAttention | None = None
        self.groove_cross_norm: nn.LayerNorm | None = None
        self.groove_cross_gate: nn.Parameter | None = None
        self.groove_cross_blocks: nn.ModuleList | None = None
        self.pocket_extractor: _SoftStructuralPocketExtractor | None = None
        self.q0_xattn_blocks: nn.ModuleList | None = None
        self.q0_pair_blocks: nn.ModuleList | None = None
        self.q0_grid_blocks: nn.ModuleList | None = None
        self.q0_grid_slot_emb: nn.Embedding | None = None
        self.q0_g1_norm: nn.LayerNorm | None = None
        self.q0_g2_norm: nn.LayerNorm | None = None
        self.q0_pep_local_conv: nn.Conv1d | None = None
        self.q0_geom_attn: _GrooveParameterizedCoreAttention | None = None
        self.q0_sliding_head: _SlidingRegisterBindingHead | None = None
        self.q0_pairformer_head: (
            PairformerMonotoneDPBindingHead | PairformerSinkhornBindingHead | None
        ) = None
        self.groove_term_gate_mlp: nn.Sequential | None = None
        self.q0_raw_aa_proj: nn.Linear | None = None
        self.q0_joint_blocks: nn.ModuleList | None = None
        self.q0_cls_token: nn.Parameter | None = None
        self.q0_joint_norm: nn.LayerNorm | None = None
        self.q0_joint_fuse: nn.Sequential | None = None

        if self.q0_arch == "direct_xattn":
            if self.config.use_groove_cross_chain_sa:
                self.groove_cross_sa = nn.MultiheadAttention(
                    d, self.config.n_heads, dropout=self.config.dropout, batch_first=True
                )
                self.groove_cross_norm = nn.LayerNorm(d)
            self.q0_xattn_blocks = nn.ModuleList(
                [
                    _PreLNCrossAttnBlock(
                        d, self.config.n_heads, self.config.d_ff, dropout=self.config.dropout
                    )
                    for _ in range(int(self.config.n_q0_layers))
                ]
            )
            self.pep_ms_convs = nn.ModuleList(
                [
                    nn.Conv1d(d, d, kernel_size=k, padding=k // 2, groups=d)
                    for k in self.config.core_kernels
                ]
            )
            self.pep_conv_norm = nn.LayerNorm(d)
            self.pep_conv_out = nn.Linear(d, d)
            nn.init.normal_(self.pep_conv_out.weight, std=0.05)
            nn.init.zeros_(self.pep_conv_out.bias)
        elif self.q0_arch == "pair_contact":
            if self.config.use_groove_cross_chain_sa:
                self.groove_cross_sa = nn.MultiheadAttention(
                    d, self.config.n_heads, dropout=self.config.dropout, batch_first=True
                )
                self.groove_cross_norm = nn.LayerNorm(d)
            # Direct unblurred raw-AA projection preserves razor-sharp single-residue polymorphisms
            self.q0_raw_aa_proj = nn.Linear(d, d, bias=False)
            self.q0_pair_blocks = nn.ModuleList(
                [
                    _PairContactBlock(
                        d, self.config.n_heads, self.config.d_ff, dropout=self.config.dropout
                    )
                    for _ in range(int(self.config.n_q0_layers))
                ]
            )
            self.pep_ms_convs = nn.ModuleList(
                [
                    nn.Conv1d(d, d, kernel_size=k, padding=k // 2, groups=d)
                    for k in self.config.core_kernels
                ]
            )
            self.pep_conv_norm = nn.LayerNorm(d)
            self.pep_conv_out = nn.Linear(d, d)
            nn.init.normal_(self.pep_conv_out.weight, std=0.05)
            nn.init.zeros_(self.pep_conv_out.bias)
        elif self.q0_arch in ("poly_grid", "poly_grid_equiv", "poly_grid_geom_attn"):
            is_imgt_grid = self.groove_grid_mode in VALID_V8_IMGT_GRID_MODES
            if is_imgt_grid:
                sel_slots, sel_idxs, _ = (
                    resolve_pan_grid_slots(self.config.groove_grid_slots)
                    if self.config.groove_grid_slots
                    else pan193_grid_specs(self.groove_grid_mode)
                )
                if not self.config.groove_grid_slots:
                    self.config = replace(self.config, groove_grid_slots=sel_slots)
                h1_n = sum(1 for h, _ in sel_slots if h == "HALF1")
                assert all(h == "HALF1" for h, _ in sel_slots[:h1_n])
                assert all(h == "HALF2" for h, _ in sel_slots[h1_n:])
                self._imgt_grid_slots = sel_slots
                self._imgt_grid_indices = sel_idxs
                self._imgt_grid_half1_count = h1_n
                self._n_grid_per_chain = max(1, h1_n)
                self._n_grid_total = len(sel_slots)
                self.q0_imgt_aa_emb = nn.Embedding(IMGT_AA_VOCAB_SIZE, d)
                nn.init.normal_(self.q0_imgt_aa_emb.weight, std=1.0 / math.sqrt(float(d)))
                self.q0_imgt_ins_proj = nn.Linear(1, d, bias=False)
                nn.init.zeros_(self.q0_imgt_ins_proj.weight)
            else:
                self._n_grid_per_chain = max(16, int(self.config.groove_grid_per_chain))
                self._n_grid_total = 2 * self._n_grid_per_chain
            is_equiv = self.q0_arch in ("poly_grid_equiv", "poly_grid_geom_attn")
            if self.config.use_groove_cross_chain_sa:
                self.groove_cross_sa = nn.MultiheadAttention(
                    d, self.config.n_heads, dropout=self.config.dropout, batch_first=True
                )
                self.groove_cross_norm = nn.LayerNorm(d)
            self.q0_raw_aa_proj = nn.Linear(d, d, bias=False)
            self.q0_grid_slot_emb = nn.Embedding(self._n_grid_total, d)
            nn.init.normal_(self.q0_grid_slot_emb.weight, std=0.2)
            if is_equiv or is_imgt_grid:
                self.q0_g1_norm = nn.LayerNorm(d)
                self.q0_g2_norm = nn.LayerNorm(d)
            if is_equiv:
                self.q0_pep_local_conv = nn.Conv1d(d, d, kernel_size=3, padding=1, groups=d)
            self.q0_grid_blocks = nn.ModuleList(
                [
                    _PolyGridBlock(
                        d,
                        self.config.n_heads,
                        self.config.d_ff,
                        n_grid=self._n_grid_total,
                        n_ch=4,
                        equiv_register_conv=is_equiv,
                        dropout=self.config.dropout,
                    )
                    for _ in range(int(self.config.n_q0_layers))
                ]
            )
            self.pep_ms_convs = nn.ModuleList(
                [
                    nn.Conv1d(d, d, kernel_size=k, padding=k // 2, groups=d)
                    for k in self.config.core_kernels
                ]
            )
            self.pep_conv_norm = nn.LayerNorm(d)
            self.pep_conv_out = nn.Linear(d, d)
            nn.init.normal_(self.pep_conv_out.weight, std=0.05)
            nn.init.zeros_(self.pep_conv_out.bias)
            if self.q0_arch == "poly_grid_geom_attn":
                self.q0_geom_attn = _GrooveParameterizedCoreAttention(
                    d,
                    n_grid=self._n_grid_total,
                    n_core_slots=int(self.config.n_core_slots),
                    n_candidates=int(self.config.n_core_candidates),
                    use_core_groove_contact=bool(self.config.use_core_groove_contact),
                    use_dense_shift_scan=bool(self.config.use_dense_shift_scan),
                    groove_conditioned_contact=bool(self.config.groove_conditioned_contact),
                    max_scan_shifts=int(self.config.max_scan_shifts),
                    groove_grid_mode=self.groove_grid_mode,
                    groove_grid_slots=self._imgt_grid_slots,
                    direct_pocket_bilinear=bool(self.config.direct_pocket_bilinear),
                    dropout=self.config.dropout,
                )
            else:
                # Sequence-only groove-conditioned terminal-anchor gate
                self.groove_term_gate_mlp = nn.Sequential(
                    nn.LayerNorm(2 * d), nn.Linear(2 * d, 64), nn.GELU(), nn.Linear(64, 1)
                )
        elif self.q0_arch in (
            "sliding_xattn",
            "sliding_softpocket",
            "sliding_softpocket_fixed",
            "sliding_bidirectional",
            "pairformer_monotone_dp",
            "pairformer_sinkhorn",
        ):
            if self.groove_grid_mode in VALID_V8_IMGT_GRID_MODES:
                sel_slots, sel_idxs, _ = (
                    resolve_pan_grid_slots(self.config.groove_grid_slots)
                    if self.config.groove_grid_slots
                    else pan193_grid_specs(self.groove_grid_mode)
                )
                if not self.config.groove_grid_slots:
                    self.config = replace(self.config, groove_grid_slots=sel_slots)
                h1_n = sum(1 for h, _ in sel_slots if h == "HALF1")
                assert all(h == "HALF1" for h, _ in sel_slots[:h1_n])
                assert all(h == "HALF2" for h, _ in sel_slots[h1_n:])
                self._imgt_grid_slots = sel_slots
                self._imgt_grid_indices = sel_idxs
                self._imgt_grid_half1_count = h1_n
                self._n_grid_per_chain = max(1, h1_n)
                self._n_grid_total = len(sel_slots)
                if self.config.use_streamlined_groove_surface:
                    rim_slots_s = self.config.q5_rim_slots or tcr_kir_rim_grid_specs()[0]
                    if not self.config.q5_rim_slots:
                        self.config = replace(self.config, q5_rim_slots=rim_slots_s)
                    self.groove_surface_encoder = GrooveSurfaceTransformer(
                        d,
                        sel_slots,
                        rim_slots_s,
                        n_layers=min(2, self.config.n_layers),
                        n_heads=self.config.n_heads,
                        d_ff=max(2 * d, self.config.d_ff // 2),
                        dropout=self.config.dropout,
                        use_topology_embedding=bool(self.config.use_topology_embedding),
                    )
                else:
                    self.q0_imgt_aa_emb = nn.Embedding(IMGT_AA_VOCAB_SIZE, d)
                    nn.init.normal_(self.q0_imgt_aa_emb.weight, std=1.0 / math.sqrt(float(d)))
                    self.q0_imgt_ins_proj = nn.Linear(1, d, bias=False)
                    nn.init.zeros_(self.q0_imgt_ins_proj.weight)
            else:
                self._n_grid_per_chain = max(16, int(self.config.groove_grid_per_chain))
                self._n_grid_total = 2 * self._n_grid_per_chain
            if self.groove_surface_encoder is None:
                if self.config.use_groove_cross_chain_sa:
                    n_gc_layers = max(1, int(self.config.groove_cross_layers))
                    if n_gc_layers > 1:
                        self.groove_cross_blocks = nn.ModuleList(
                            [
                                GrooveCrossChainBlock(
                                    d,
                                    self.config.n_heads,
                                    self.config.d_ff,
                                    dropout=self.config.dropout,
                                    use_3d_pair_bias=bool(self.config.groove_3d_contact_bias),
                                    use_rmsnorm=True,
                                )
                                for _ in range(n_gc_layers)
                            ]
                        )
                    else:
                        self.groove_cross_sa = nn.MultiheadAttention(
                            d, self.config.n_heads, dropout=self.config.dropout, batch_first=True
                        )
                        self.groove_cross_norm = nn.LayerNorm(d)
                self.q0_grid_slot_emb = nn.Embedding(self._n_grid_total, d)
                nn.init.normal_(self.q0_grid_slot_emb.weight, std=0.2)
                self.q0_g1_norm = nn.LayerNorm(d)
                self.q0_g2_norm = nn.LayerNorm(d)
            self.q0_raw_aa_proj = nn.Linear(d, d, bias=False)
            if self.q0_arch == "pairformer_monotone_dp":
                self.q0_pairformer_head = PairformerMonotoneDPBindingHead(
                    d,
                    n_grid=self._n_grid_total,
                    n_heads=self.config.n_heads,
                    d_ff=self.config.d_ff,
                    d_pair=int(self.config.pairformer_d_pair),
                    n_layers=int(self.config.pairformer_n_layers),
                    dropout=self.config.dropout,
                    groove_grid_slots=tuple(self._imgt_grid_slots or ()),  # type: ignore[arg-type]
                    boltzmann_em_energy=bool(
                        self.config.register_free_energy_mode == "occupancy_weighted_pocket_energy"
                        or self.config.boltzmann_em_energy
                    ),
                    exact_equilibrium_partition=bool(
                        self.config.register_free_energy_mode == "exact_equilibrium_partition"
                    ),
                )
            elif self.q0_arch == "pairformer_sinkhorn":
                self.q0_pairformer_head = PairformerSinkhornBindingHead(
                    d,
                    n_grid=self._n_grid_total,
                    n_heads=self.config.n_heads,
                    d_ff=self.config.d_ff,
                    d_pair=int(self.config.pairformer_d_pair),
                    n_layers=int(self.config.pairformer_n_layers),
                    sinkhorn_iters=int(self.config.sinkhorn_iters),
                    dropout=self.config.dropout,
                    groove_grid_slots=tuple(self._imgt_grid_slots or ()),  # type: ignore[arg-type]
                )
            else:
                self.q0_sliding_head = _SlidingRegisterBindingHead(
                    d,
                    mode="xattn" if self.q0_arch == "sliding_xattn" else "softpocket",
                    n_heads=self.config.n_heads,
                    d_ff=self.config.d_ff,
                    n_grid=self._n_grid_total,
                    n_core_slots=9,
                    n_ch=4,
                    n_layers=int(self.config.n_q0_layers),
                    dropout=self.config.dropout,
                    anchor_pinned_bulge=bool(self.config.anchor_pinned_bulge),
                    unified_register_priors=bool(self.config.unified_register_priors),
                    groove_grid_mode=self.groove_grid_mode,
                    groove_grid_slots=self._imgt_grid_slots,
                    direct_pocket_bilinear=bool(self.config.direct_pocket_bilinear),
                    register_free_energy_mode=str(self.config.register_free_energy_mode),
                    boltzmann_em_energy=bool(self.config.boltzmann_em_energy),
                    boltzmann_detached_geom=bool(self.config.boltzmann_detached_geom),
                    direct_bilinear_rank=int(self.config.direct_bilinear_rank),
                    openness_gated_direct_bilinear=bool(self.config.openness_gated_direct_bilinear),
                    use_frontier_rep_fixes=self.q0_arch
                    in ("sliding_softpocket_fixed", "sliding_bidirectional"),
                    bidirectional_rounds=(
                        max(1, int(self.config.bidirectional_rounds))
                        if self.q0_arch == "sliding_bidirectional"
                        else 0
                    ),
                    suppress_open_groove_terminus=bool(enc_pos_encoding == "rope"),
                    closed_early_terminus=bool(seq_pe_mode == "rope_closed_early_term"),
                    discrete_closed_slots=bool(
                        seq_pe_mode == "rope_closed_early_term"
                        or self.config.discrete_terminus_mode in ("class1", "class1_and_ms")
                    ),
                    groove_3d_contact_bias=bool(self.config.groove_3d_contact_bias),
                    use_qk_norm=bool(self.config.use_qk_norm),
                    use_rmsnorm=bool(self.config.use_rmsnorm),
                    core_relative_pfr_pos=bool(self.config.core_relative_pfr_pos),
                    pfr_pos_mode=str(self.config.pfr_pos_mode),
                    register_preserving_presentation=bool(
                        self.config.register_preserving_presentation
                    ),
                    core_relative_recognition=bool(self.config.core_relative_recognition),
                )
        elif self.q0_arch == "joint_transformer":
            self.q0_cls_token = nn.Parameter(torch.randn(1, 1, d) * 0.1)
            self.q0_joint_blocks = nn.ModuleList(
                [
                    _PreLNJointBlock(
                        d, self.config.n_heads, self.config.d_ff, dropout=self.config.dropout
                    )
                    for _ in range(int(self.config.n_q0_layers))
                ]
            )
            self.q0_joint_norm = nn.LayerNorm(d)
            self.q0_joint_fuse = nn.Sequential(
                nn.LayerNorm(2 * d),
                nn.Linear(2 * d, d),
                nn.GELU(),
                nn.Linear(d, d),
            )
        else:
            # Legacy V8.0-V8.2 pocket_extractor path (retained for apples-to-apples ablation)
            if self.config.use_groove_cross_chain_sa:
                self.groove_cross_sa = nn.MultiheadAttention(
                    d, self.config.n_heads, dropout=self.config.dropout, batch_first=True
                )
                self.groove_cross_norm = nn.LayerNorm(d)
                self.groove_cross_gate = nn.Parameter(torch.zeros(()))
            self.pocket_extractor = _SoftStructuralPocketExtractor(
                d,
                n_pockets=self.config.n_pockets,
                n_heads=self.config.n_heads,
                dropout=self.config.dropout,
            )
            self.pep_pos_proj = nn.Linear(4, d)
            nn.init.zeros_(self.pep_pos_proj.weight)
            nn.init.zeros_(self.pep_pos_proj.bias)
            c_rank = max(24, d // 8)
            pep_mod_lin = nn.Linear(2 * d, d)
            nn.init.zeros_(pep_mod_lin.weight)
            nn.init.zeros_(pep_mod_lin.bias)
            self.pep_groove_mod = nn.Sequential(nn.LayerNorm(2 * d), pep_mod_lin)
            self.pep_contact_u = nn.Linear(d, c_rank, bias=False)
            self.mhc_contact_v = nn.Linear(d, c_rank, bias=False)
            self.contact_ctx_proj = nn.Linear(d, d)
            nn.init.zeros_(self.contact_ctx_proj.weight)
            nn.init.zeros_(self.contact_ctx_proj.bias)

            self.pb_xattn_1 = _PairBiasedCrossAttn(d, self.config.n_heads, c_rank)
            self.pb_norm_1 = nn.LayerNorm(d)
            self.pb_ffn_norm_1 = nn.LayerNorm(d)
            self.pb_ffn_gate_1 = nn.Linear(d, self.config.d_ff)
            self.pb_ffn_up_1 = nn.Linear(d, self.config.d_ff)
            self.pb_ffn_down_1 = nn.Linear(self.config.d_ff, d)

            self.pep_self_attn = nn.MultiheadAttention(
                d, self.config.n_heads, dropout=self.config.dropout, batch_first=True
            )
            self.pep_self_norm = nn.LayerNorm(d)
            self.pep_ms_convs = nn.ModuleList(
                [
                    nn.Conv1d(d, d, kernel_size=k, padding=k // 2, groups=d)
                    for k in self.config.core_kernels
                ]
            )
            self.pep_conv_out = nn.Linear(d, d)
            nn.init.zeros_(self.pep_conv_out.weight)
            nn.init.zeros_(self.pep_conv_out.bias)

            self.pb_xattn_2 = _PairBiasedCrossAttn(d, self.config.n_heads, c_rank)
            self.pb_norm_2 = nn.LayerNorm(d)
            self.pb_ffn_norm_2 = nn.LayerNorm(d)
            self.pb_ffn_gate_2 = nn.Linear(d, self.config.d_ff)
            self.pb_ffn_up_2 = nn.Linear(d, self.config.d_ff)
            self.pb_ffn_down_2 = nn.Linear(self.config.d_ff, d)

        beta_out = nn.Linear(64, 1)
        with torch.no_grad():
            nn.init.zeros_(beta_out.weight)
            beta_out.bias.fill_(0.5413)
        self.groove_beta_mlp = nn.Sequential(
            nn.LayerNorm(2 * d), nn.Linear(2 * d, 64), nn.GELU(), beta_out
        )
        if self.q0_arch in (
            "poly_grid_geom_attn",
            "sliding_xattn",
            "sliding_softpocket",
            "sliding_softpocket_fixed",
            "sliding_bidirectional",
            "pairformer_monotone_dp",
            "pairformer_sinkhorn",
        ):
            self.pos_energy_head: nn.Linear | None = None
            self.allele_pool_q: nn.Sequential | None = None
            self.bind_fuse: nn.Sequential | None = None
        else:
            self.pos_energy_head = nn.Linear(d, 1)
            self.allele_pool_q = nn.Sequential(
                nn.LayerNorm(2 * d),
                nn.Linear(2 * d, d),
                nn.GELU(),
                nn.Linear(d, self.config.n_pool_queries * d),
            )
            n_fuse_slots = (
                self.config.n_pool_queries + 6
                if self.q0_arch in ("pair_contact", "poly_grid", "poly_grid_equiv")
                else self.config.n_pool_queries + 1
            )
            self.bind_fuse = nn.Sequential(
                nn.LayerNorm(n_fuse_slots * d),
                nn.Linear(n_fuse_slots * d, d),
                nn.GELU(),
                nn.Linear(d, d),
            )

        # Stage 2: Processing Node (multi-junction flank Conv -> z_proc) + Context Encoder
        self.flank_aa_emb = nn.Embedding(21, 32, padding_idx=20)
        if bool(self.config.wide_flank_conv):
            self.flank_conv: nn.Module = _WideFlankConv()
        else:
            self.flank_conv = nn.Sequential(
                nn.Conv1d(32, 64, kernel_size=5, padding=2),
                nn.GELU(),
                nn.Conv1d(64, 64, kernel_size=3, padding=1),
                nn.GELU(),
            )
        self.proc_proj = nn.Sequential(
            nn.LayerNorm(64 * 4 + 2),
            nn.Linear(64 * 4 + 2, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        # Explicit N-terminal & C-terminal cleavage boundary projections (Pepsickle/ERAMer parity):
        # strictly parallel to proc_proj so legacy z_proc / q1_mu remain bit-for-bit invariant!
        self.proc_n_boundary_proj = nn.Sequential(
            nn.LayerNorm(64 * 2 + 2),
            nn.Linear(64 * 2 + 2, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.proc_c_boundary_proj = nn.Sequential(
            nn.LayerNorm(64 * 2 + 2),
            nn.Linear(64 * 2 + 2, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        if self.config.discrete_terminus_mode == "class1_and_ms":
            # Discrete P1/P2/P3 (N-term) & PΩ-2..PΩ (C-term) slots for TAP/ERAP boundaries
            self.proc_n_disc_aa_emb: nn.Embedding | None = nn.Embedding(21, 32, padding_idx=20)
            self.proc_c_disc_aa_emb: nn.Embedding | None = nn.Embedding(21, 32, padding_idx=20)
            _pn_out = nn.Linear(d, d)
            _pc_out = nn.Linear(d, d)
            nn.init.normal_(_pn_out.weight, std=0.05)
            nn.init.zeros_(_pn_out.bias)
            nn.init.normal_(_pc_out.weight, std=0.05)
            nn.init.zeros_(_pc_out.bias)
            self.proc_n_disc_proj: nn.Sequential | None = nn.Sequential(
                nn.LayerNorm(96), nn.Linear(96, d), nn.GELU(), _pn_out
            )
            self.proc_c_disc_proj: nn.Sequential | None = nn.Sequential(
                nn.LayerNorm(96), nn.Linear(96, d), nn.GELU(), _pc_out
            )
        else:
            self.proc_n_disc_aa_emb = None
            self.proc_c_disc_aa_emb = None
            self.proc_n_disc_proj = None
            self.proc_c_disc_proj = None
        # Learnable positive weights combining [c20S_c_term, tap_transport, erap1_trimming]
        # + MHC-free residual into the composite endogenous_processing_score (MHCflurry AP analog)
        self.endog_proc_weights_raw = nn.Parameter(torch.zeros(3))
        self.endog_proc_res_scale = nn.Parameter(torch.tensor(0.5))
        self.junc_attn_q = nn.Linear(d, 1)
        if self.config.use_dual_processing:
            # V6 v4 dual-path processing (z_cyto + z_endo blended via groove+context soft gate)
            self.proc_proj_endo: nn.Sequential | None = nn.Sequential(
                nn.LayerNorm(64 * 4 + 2),
                nn.Linear(64 * 4 + 2, d),
                nn.GELU(),
                nn.Linear(d, d),
            )
            self.junc_attn_q_endo: nn.Linear | None = nn.Linear(d, 1)
            self.proc_endo_ctx_mod: ZeroAtWTContextModulator | None = ZeroAtWTContextModulator(
                d, self.config.d_ctx
            )
            gate_out = nn.Linear(64, 1)
            nn.init.zeros_(gate_out.weight)
            nn.init.zeros_(gate_out.bias)
            self.dual_proc_gate: nn.Sequential | None = nn.Sequential(
                nn.LayerNorm(d + self.config.d_ctx),
                nn.Linear(d + self.config.d_ctx, 64),
                nn.GELU(),
                gate_out,
            )
        else:
            self.proc_proj_endo = None
            self.junc_attn_q_endo = None
            self.proc_endo_ctx_mod = None
            self.dual_proc_gate = None
        self.ctx_encoder = PhysiologicalContextEncoder(d, self.config.d_ctx)
        self.proc_ctx_mod = ZeroAtWTContextModulator(d, self.config.d_ctx)
        self.proc_enzyme_node = InteractionNode((d, d), d, mode=imode, dropout=self.config.dropout)
        self.default_enzyme_vec = nn.Parameter(torch.zeros(d))
        self.erap_kinetics: MechanisticERAPModule | None = (
            MechanisticERAPModule(
                max_precursor_ext=int(self.config.erap_max_precursor_ext),
                d_aa=16,
                d_hidden=max(32, min(128, d)),
            )
            if bool(self.config.use_mechanistic_erap_module)
            else None
        )
        self.lab_digestion_head: LabDigestionHead | None = (
            LabDigestionHead(dropout=min(0.1, float(self.config.dropout)))
            if bool(self.config.separate_lab_digestion)
            else None
        )

        # Stage 3: Surface Presentation = Competitive Binding Loading + Processing + Editing
        # Legacy ("linear"): -slope * (log10_kd - log10_kd_center)
        # First-principles ("langmuir_occupancy"):
        #   theta_bind(Kd) = 1 / (1 + (Kd / loading_half_max_kd_nm)^h)
        #   binding_loading_logit = log(theta_bind(Kd) + pi_bg) + basal_logit
        # where Kd_50 (nM), kinetic-editing Hill exponent h, non-specific/MS background floor
        # pi_bg, and basal surface-loading intercept are all learned directly from data.
        use_langmuir = self.config.presentation_binding_model == "langmuir_occupancy"
        kd_half_log10_init = (
            math.log10(float(self.config.loading_half_max_kd_nm_init)) if use_langmuir else 2.70
        )
        slope_raw_init = 0.54132485 if use_langmuir else 1.313  # softplus -> 1.0 (Langmuir) / ~1.5
        self.pres_kd_slope_raw = nn.Parameter(torch.tensor(slope_raw_init))
        self.pres_kd_center = nn.Parameter(torch.tensor(kd_half_log10_init))
        self.pres_proc_scale_raw = nn.Parameter(torch.tensor(-0.55))  # softplus -> ~0.45
        if use_langmuir:
            # Learnable background occupancy floor pi_bg (init 0.5%, clamped 1e-4..0.15)
            # and basal surface presentation intercept separating global elution scale from Kd.
            self.presentation_background_floor_logit: nn.Parameter | None = nn.Parameter(
                torch.tensor(-5.2933)
            )
            self.presentation_basal_logit: nn.Parameter | None = nn.Parameter(torch.tensor(0.0))
        else:
            self.presentation_background_floor_logit = None
            self.presentation_basal_logit = None
        if self.config.topology_split_presentation:
            # Separate open-groove (Class II) biophysical presentation scalars driven purely by
            # sequence-derived groove opening probability (zero class labels!).
            self.pres_kd_slope_open_raw: nn.Parameter | None = nn.Parameter(
                torch.tensor(slope_raw_init)
            )
            self.pres_kd_center_open: nn.Parameter | None = nn.Parameter(
                torch.tensor(kd_half_log10_init)
            )
            self.pres_proc_scale_open_raw: nn.Parameter | None = nn.Parameter(torch.tensor(-0.55))
        else:
            self.pres_kd_slope_open_raw = None
            self.pres_kd_center_open = None
            self.pres_proc_scale_open_raw = None
        self.pres_interact = InteractionNode((d, d, d), d, mode=imode, dropout=self.config.dropout)
        self.pres_ctx_mod = ZeroAtWTContextModulator(d, self.config.d_ctx)
        self.pres_ctx_mod_open: ZeroAtWTContextModulator | None = (
            ZeroAtWTContextModulator(d, self.config.d_ctx)
            if self.config.openness_gated_pres_ctx
            else None
        )
        if self.config.register_preserving_presentation:
            self.reg_pres_d = 64
            self.reg_pres_base: nn.Sequential | None = nn.Sequential(
                nn.LayerNorm(self.reg_pres_d + d),
                nn.Linear(self.reg_pres_d + d, self.reg_pres_d),
                nn.GELU(),
            )
            self.reg_pres_ctx_mod: ZeroAtWTContextModulator | None = ZeroAtWTContextModulator(
                self.reg_pres_d, self.config.d_ctx
            )
            self.reg_pres_out: nn.Linear | None = nn.Linear(self.reg_pres_d, 1)
            nn.init.zeros_(self.reg_pres_out.weight)
            nn.init.zeros_(self.reg_pres_out.bias)
        else:
            self.reg_pres_d = 64
            self.reg_pres_base = None
            self.reg_pres_ctx_mod = None
            self.reg_pres_out = None

        # Optional sequence-grounded relative MHC locus surface-expression prior (M2b / M2b_bag):
        # predicts bounded [-2.5, +2.5] nat relative expression from 4-domain MHC z_mhc
        # (zero allele-name sidecars; bag-centered inside logsumexp so monoallelic |A|=1 and
        # single-locus IP bags receive exact 0.0 shift).
        self._last_locus_prior_reg: torch.Tensor | None = None
        if self.config.bag_agg_mode in ("locus_weighted_logsumexp", "bag_locus_logsumexp"):
            _loc_out = nn.Linear(max(32, d // 2), 1)
            nn.init.zeros_(_loc_out.weight)
            nn.init.zeros_(_loc_out.bias)
            self.allele_locus_expr_prior: nn.Sequential | None = nn.Sequential(
                nn.LayerNorm(d),
                nn.Linear(d, max(32, d // 2)),
                nn.GELU(),
                _loc_out,
            )
        else:
            self.allele_locus_expr_prior = None

        # Stage 4: Strictly MHC-free MS detectability & paradigm-specific intensity physics
        # (ms_obs = pres + ms_det; elution_quantity_{dda,dia,targeted} = alpha_m * pres + ms_int_m)
        ms_enc_mode = str(self.config.ms_encoder_mode)
        ms_disc_term = bool(self.config.discrete_terminus_mode == "class1_and_ms")
        if ms_enc_mode in ("shared_rope_adapter", "shared_rope_adapter_detach_fly"):
            # Dir B: wider shared pure-RoPE peptide stem -> lightweight terminus-aware MS adapter
            self.ms_backbone: SequenceEncoder | None = None
            self.ms_adapter: MSDualTerminusAdapter | None = MSDualTerminusAdapter(
                d_model=d,
                n_layers=2,
                n_heads=self.config.n_heads,
                d_ff=max(2 * d, self.config.d_ff // 2),
                dropout=self.config.dropout,
                discrete_dual_terminus=ms_disc_term,
                use_qk_norm=bool(self.config.use_qk_norm),
                use_rmsnorm=bool(self.config.use_rmsnorm),
            )
        elif self.config.dedicated_ms_encoder:
            self.ms_backbone = SequenceEncoder(
                d_model=d,
                n_layers=min(2, self.config.n_layers),
                n_heads=self.config.n_heads,
                d_ff=max(2 * d, self.config.d_ff // 2),
                dropout=self.config.dropout,
                max_len=self.config.max_length,
                vocab_size=21,
                pos_encoding=enc_pos_encoding,
                use_dual_terminus=bool(enc_pos_encoding == "rope"),
                discrete_dual_terminus=ms_disc_term,
                use_qk_norm=bool(self.config.use_qk_norm),
                use_rmsnorm=bool(self.config.use_rmsnorm),
            )
            self.ms_adapter = None
        else:
            self.ms_backbone = None
            self.ms_adapter = None
        self.ms_seq_encoder = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        # Positive biological-abundance -> MS intensity slopes (softplus(0.5413) == 1.0 at step 0)
        self.ms_int_pres_slope_raw = nn.ParameterDict(
            {k: nn.Parameter(torch.tensor(0.5413)) for k in ("dda", "dia", "targeted", "unknown")}
        )
        if self.config.physical_mz_im:
            self.im_phys_head: _PhysicalIonMobilityHead | None = _PhysicalIonMobilityHead(
                d, dropout=self.config.dropout
            )
        else:
            self.im_phys_head = None

        # Stage 5: 4-Way Recognition Node (pMHC z_bind, 4D z_mhc, z_coreceptor, localized TCR)
        self.missing_rec1 = nn.Parameter(torch.zeros(d))
        self.missing_rec2 = nn.Parameter(torch.zeros(d))
        self.rec_pair_proj = nn.Sequential(
            nn.LayerNorm(2 * d + 2),
            nn.Linear(2 * d + 2, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.unspecified_coreceptor = nn.Parameter(torch.randn(d) * 0.02)
        self.no_coreceptor = nn.Parameter(torch.randn(d) * 0.02)
        self.tcr_attn = _LocalizedTCRAttention(
            d, n_heads=self.config.n_heads, n_slots=int(self.config.n_tcr_slots)
        )
        if self.config.separate_nk_head:
            # Dedicated peptide-contact cross-attention & readout for NK receptors (NKG2A/C, KIR)
            # so peptide-dependent P5/P6/P8 contacts on HLA-E never collide with peptide-blind
            # CD8/CD4 coreceptor docking!
            self.nk_pep_norm: nn.LayerNorm | None = nn.LayerNorm(d)
            self.nk_pep_attn: nn.MultiheadAttention | None = nn.MultiheadAttention(
                d, num_heads=self.config.n_heads, dropout=self.config.dropout, batch_first=True
            )
            self.nk_pep_proj: nn.Linear | None = nn.Linear(d, d)
            nn.init.normal_(self.nk_pep_proj.weight, std=0.05)
            nn.init.zeros_(self.nk_pep_proj.bias)
            self.nk_binding_out_emb: nn.Parameter | None = nn.Parameter(torch.randn(d) * 0.02)
        else:
            self.nk_pep_norm = None
            self.nk_pep_attn = None
            self.nk_pep_proj = None
            self.nk_binding_out_emb = None
        if self.config.core_relative_recognition:
            self.recog_core_rel_pos: CoreRelativePositionEncoder | None = (
                CoreRelativePositionEncoder(d)
            )
            self.tcr_pep_norm: nn.LayerNorm | None = nn.LayerNorm(d)
            self.tcr_pep_attn: nn.MultiheadAttention | None = nn.MultiheadAttention(
                d, num_heads=self.config.n_heads, dropout=self.config.dropout, batch_first=True
            )
            self.tcr_pep_proj: nn.Linear | None = nn.Linear(d, d)
            if self.config.tcr_pep_surface_mode != "default":
                # Break exact-zero saddle point so tcr_pep_attn receives immediate Step-1 gradients!
                nn.init.normal_(self.tcr_pep_proj.weight, std=0.05)
            else:
                nn.init.zeros_(self.tcr_pep_proj.weight)
            nn.init.zeros_(self.tcr_pep_proj.bias)
        else:
            self.recog_core_rel_pos = None
            self.tcr_pep_norm = None
            self.tcr_pep_attn = None
            self.tcr_pep_proj = None
        if self.config.tcr_pep_surface_mode in ("core_rel_surface", "core_rel_surface_physchem"):
            # Dedicated Stage-5 core-relative TCR-facing peptide surface readout (P4-P8 + Bulge)
            # strictly detached from Stage 0/1 so unpaired CD8+/CD4+ heads see solvent-exposed
            # TCR contacts without ever leaking T-cell noise upstream into MHC binding!
            self.tcr_core_surf_aa_emb: nn.Embedding | None = nn.Embedding(21, 32, padding_idx=0)
            nn.init.normal_(self.tcr_core_surf_aa_emb.weight, std=0.1)
            with torch.no_grad():
                self.tcr_core_surf_aa_emb.weight[0].zero_()
            surf_in_dim = (
                d
                + 64
                + (36 if self.config.tcr_pep_surface_mode == "core_rel_surface_physchem" else 0)
            )
            _tcs_out = nn.Linear(d, d)
            nn.init.normal_(_tcs_out.weight, std=0.05)
            nn.init.zeros_(_tcs_out.bias)
            self.tcr_core_surf_proj: nn.Sequential | None = nn.Sequential(
                nn.LayerNorm(surf_in_dim),
                nn.Linear(surf_in_dim, d),
                nn.GELU(),
                _tcs_out,
            )
        else:
            self.tcr_core_surf_aa_emb = None
            self.tcr_core_surf_proj = None
        if self.config.q5_tcr_kir_rim or self.groove_surface_encoder is not None:
            rim_slots = self.config.q5_rim_slots or tcr_kir_rim_grid_specs()[0]
            if not self.config.q5_rim_slots:
                self.config = replace(self.config, q5_rim_slots=rim_slots)
            self.q5_rim_encoder: Q5RimEncoder | None = Q5RimEncoder(
                d,
                rim_slots,
                n_heads=self.config.n_heads,
                dropout=self.config.dropout,
                use_surface_states_only=self.groove_surface_encoder is not None,
            )
        else:
            self.q5_rim_encoder = None
        self.recog_interact = InteractionNode(
            (d, d, d, d), d, mode=imode, dropout=self.config.dropout
        )
        self.effector_interact: InteractionNode | None = (
            None
            if self.config.recog_supply_anchor
            else InteractionNode((d, d), d, mode=imode, dropout=self.config.dropout)
        )
        self.tcell_ordinal_head = nn.Linear(d, 3)

        # Optional Wave D thermodynamic dissociation half-life anchor:
        # log10(t_1/2) = -softplus(hl_kd_slope_raw) * (log10_kd - hl_kd_center) + kinetic_residual
        if self.config.thermodynamic_half_life_anchor:
            self.hl_kd_slope_raw: nn.Parameter | None = nn.Parameter(torch.tensor(0.0))
            self.hl_kd_center: nn.Parameter | None = nn.Parameter(torch.tensor(2.5))
            self.hl_kd_center_open: nn.Parameter | None = (
                nn.Parameter(torch.tensor(3.5)) if self.config.openness_gated_pres_ctx else None
            )
        else:
            self.hl_kd_slope_raw = None
            self.hl_kd_center = None
            self.hl_kd_center_open = None

        # Optional thermodynamic thermal-stability anchor coupling Td50/Tm <-> half_life <-> Kd
        # and learnable two-state Boltzmann melt transition width tau_m (deg C):
        # Td50 = 50 + softplus(td50_hl_slope_raw) * (log10_hl - td50_hl_center) + bounded_residual
        # log S_rel(T) = log_sigmoid((Tm - T) / tau_m) - log_sigmoid((Tm - 37) / tau_m)
        if self.config.thermodynamic_thermal_anchor:
            self.td50_hl_slope_raw: nn.Parameter | None = nn.Parameter(
                torch.tensor(math.log(math.expm1(8.0)))
            )
            self.td50_hl_center: nn.Parameter | None = nn.Parameter(torch.tensor(1.5))
            self.td50_hl_center_open: nn.Parameter | None = (
                nn.Parameter(torch.tensor(2.0)) if self.config.openness_gated_pres_ctx else None
            )
            self.thermal_melt_tau_raw: nn.Parameter | None = nn.Parameter(
                torch.tensor(math.log(math.expm1(3.0)))
            )
        else:
            self.td50_hl_slope_raw = None
            self.td50_hl_center = None
            self.td50_hl_center_open = None
            self.thermal_melt_tau_raw = None

        # Optional Wave D unified biophysical recognition supply anchor (eliminates exogenous vs
        # endogenous latent-space cliff while anchoring T-cell response to detached Kd / Pres)
        if self.config.recog_supply_anchor:
            self.recog_kd_slope_raw: nn.Parameter | None = nn.Parameter(torch.tensor(0.0))
            self.recog_kd_center: nn.Parameter | None = nn.Parameter(torch.tensor(2.5))
            self.recog_proc_lift_scale_raw: nn.Parameter | None = nn.Parameter(torch.tensor(-0.7))
        else:
            self.recog_kd_slope_raw = None
            self.recog_kd_center = None
            self.recog_proc_lift_scale_raw = None

        # Optional Wave D register-aligned peptide TCR-facing core surface (strictly Stage 5:
        # dedicated AA embeddings + zero-init projection, zero upstream gradient leak into binding)
        if self.config.recog_peptide_tcr_surface:
            d_pep_aa = 32
            self.recog_pep_aa_emb: nn.Embedding | None = nn.Embedding(24, d_pep_aa, padding_idx=0)
            p_out_rec = nn.Linear(d, d)
            nn.init.zeros_(p_out_rec.weight)
            nn.init.zeros_(p_out_rec.bias)
            self.recog_pep_proj: nn.Sequential | None = nn.Sequential(
                nn.LayerNorm(2 * d_pep_aa),
                nn.Linear(2 * d_pep_aa, d),
                nn.GELU(),
                p_out_rec,
            )
        else:
            self.recog_pep_aa_emb = None
            self.recog_pep_proj = None

        # Universal Output-Type Embedder + Heteroscedastic Readout (z + e_out + bounded e_mod)
        self.output_types = OutputTypeEmbedder(d)
        base_readout_mode = (
            "split_linear"
            if self.config.readout_mode == "binding_mlp"
            else self.config.readout_mode
        )
        self.readout = HeteroscedasticAssayReadout(
            d, dropout=self.config.dropout, mode=base_readout_mode
        )
        if self.config.readout_mode == "binding_mlp":
            # Unified nonlinear residual decoder strictly for binding/stability (zero cross-stage
            # interference with processing/presentation/MS/recognition, zero class splitting!).
            b_mlp_out = nn.Linear(d, d)
            nn.init.zeros_(b_mlp_out.weight)
            nn.init.zeros_(b_mlp_out.bias)
            self.binding_readout_mlp: nn.Sequential | None = nn.Sequential(
                nn.LayerNorm(d),
                nn.Linear(d, d),
                nn.GELU(),
                nn.Dropout(self.config.dropout),
                b_mlp_out,
            )
        else:
            self.binding_readout_mlp = None
        # Optional direct biophysical MS protocol bias layer (breaks triple-product saddle point
        # for Cysteine alkylation/reduction/timing while preserving exact 0.0 at unknown/Step-0!).
        self.ms_biophys_layer: MSAssayLayer | None = (
            MSAssayLayer() if self.config.use_ms_biophys_protocol else None
        )
        # Optional V8.6 distinct z_bind-coupled physical binding & stability assay heads:
        # Factored into allele-level shift (z_mhc, full Cheng-Prusoff bound) + small regularized
        # peptide-level residual (<=0.5 log10) so competitive offsets cannot scramble peptide ranks!
        if self.config.distinct_binding_assay_heads:
            aff_mhc_heads: dict[str, nn.Module] = {}
            aff_pep_heads: dict[str, nn.Module] = {}
            for hk in AFFINITY_ASSAY_OFFSET_BOUNDS:
                m_out = nn.Linear(64, 2)
                nn.init.zeros_(m_out.weight)
                nn.init.zeros_(m_out.bias)
                aff_mhc_heads[hk] = nn.Sequential(
                    nn.LayerNorm(d),
                    nn.Linear(d, 64),
                    nn.GELU(),
                    m_out,
                )
                p_out = nn.Linear(32, 1)
                nn.init.zeros_(p_out.weight)
                nn.init.zeros_(p_out.bias)
                aff_pep_heads[hk] = nn.Sequential(
                    nn.LayerNorm(d),
                    nn.Linear(d, 32),
                    nn.GELU(),
                    p_out,
                )
            self.aff_assay_offset: nn.ModuleDict | None = nn.ModuleDict(aff_mhc_heads)
            if self.config.topology_gated_aff_offset:
                aff_mhc_open_heads: dict[str, nn.Module] = {}
                for hk in AFFINITY_ASSAY_OFFSET_BOUNDS:
                    mo_out = nn.Linear(64, 2)
                    nn.init.zeros_(mo_out.weight)
                    nn.init.zeros_(mo_out.bias)
                    aff_mhc_open_heads[hk] = nn.Sequential(
                        nn.LayerNorm(d),
                        nn.Linear(d, 64),
                        nn.GELU(),
                        mo_out,
                    )
                self.aff_assay_offset_open: nn.ModuleDict | None = nn.ModuleDict(aff_mhc_open_heads)
            else:
                self.aff_assay_offset_open = None
            self.aff_assay_pep_offset: nn.ModuleDict | None = nn.ModuleDict(aff_pep_heads)
            self.stab_head_emb: nn.ParameterDict | None = nn.ParameterDict(
                {hk: nn.Parameter(torch.zeros(d)) for hk in STABILITY_HALF_LIFE_HEADS}
            )
            self.stab_head_bias: nn.ParameterDict | None = nn.ParameterDict(
                {hk: nn.Parameter(torch.zeros(())) for hk in STABILITY_HALF_LIFE_HEADS}
            )
            if self.config.topology_gated_stab_offset:
                self.stab_head_emb_open: nn.ParameterDict | None = nn.ParameterDict(
                    {hk: nn.Parameter(torch.zeros(d)) for hk in STABILITY_HALF_LIFE_HEADS}
                )
                self.stab_head_bias_open: nn.ParameterDict | None = nn.ParameterDict(
                    {hk: nn.Parameter(torch.zeros(())) for hk in STABILITY_HALF_LIFE_HEADS}
                )
            else:
                self.stab_head_emb_open = None
                self.stab_head_bias_open = None
        else:
            self.aff_assay_offset = None
            self.aff_assay_offset_open = None
            self.aff_assay_pep_offset = None
            self.stab_head_emb = None
            self.stab_head_bias = None
            self.stab_head_emb_open = None
            self.stab_head_bias_open = None
        # Optional regularized nuisance log-variance for ``affinity_mixed`` (Hitlist v17 DTU/Kim):
        # Shares the exact canonical affinity mean (zero detector claim) while marginalizing
        # assay/compilation uncertainty via sigma_mixed^2 = sigma_base^2 + exp(lv_nuis).
        self.mixed_affinity_log_var_delta: nn.Parameter | None = (
            nn.Parameter(torch.tensor(-2.0))
            if bool(self.config.mixed_affinity_dispersion)
            else None
        )

        # Optional output-only auxiliary identity heads (restored from legacy Presto!)
        if self.config.enable_identity_heads:
            n_sp = len(self.config.species_vocab)
            self.identity_heads: nn.ModuleDict | None = nn.ModuleDict(
                {
                    "mhc_class": nn.Linear(2 * d, 2),
                    "mhc_pairing": nn.Linear(2 * d, 2),
                    "tcr_pairing": nn.Linear(2 * d, 2),
                    "mhc_species": nn.Linear(d, n_sp),
                    "tcr_species": nn.Linear(d, n_sp),
                }
            )
        else:
            self.identity_heads = None

        # Strictly opt-in calibrated external-teacher distillation heads (0 params in Pure mode!)
        if self.config.enable_teacher_heads:
            self.teacher_heads: TeacherAssayHeads | None = TeacherAssayHeads(
                d,
                self.config.teacher_names,
                kd_offset_bound=float(self.config.teacher_kd_offset_bound),
            )
        else:
            self.teacher_heads = None

    @staticmethod
    def _seq_length_bucket(length: int) -> int:
        return FixedBucketPadder.bucket_width(length, buckets=FixedBucketPadder.AUX_SEQ_BUCKETS)

    def _encode_all_collated(
        self,
        seqs_coll: Any,
    ) -> tuple[dict[str, torch.Tensor], _PackedResidues]:
        """Run sequence encoders directly on pre-bucketed pinned token tensors."""
        pooled_map: dict[str, torch.Tensor] = {}
        states_map = _PackedResidues()
        for _bkt_w, tok_t, b_seqs in seqs_coll.main_buckets:
            pooled, states = self.encoder(tok_t)
            states_map.add_bucket(b_seqs, states)
            for i, s in enumerate(b_seqs):
                pooled_map[s] = pooled[i]
        if self.aux_protein_encoder is not None:
            for _bkt_w, tok_t, b_seqs in seqs_coll.aux_buckets:
                pooled_a = self.aux_protein_encoder(tok_t)
                for i, s in enumerate(b_seqs):
                    pooled_map[s] = pooled_a[i]
        return pooled_map, states_map

    def _encode_ms_peptides_from_states(
        self,
        peptides: Sequence[str],
        enc_states: Mapping[str, torch.Tensor] | None,
        *,
        detach_stem: bool = False,
    ) -> torch.Tensor:
        """Run ``ms_adapter`` directly on shared pure-RoPE per-residue peptide states.

        Uses flat bucket concatenation + ``index_select`` (zero Python-loop ``torch.stack``
        autograd overhead even on 30k+ shared-bank decoy peptides!).
        """
        assert self.ms_adapter is not None
        dev = next(self.parameters()).device
        dt = next(self.parameters()).dtype
        n_peps = len(peptides)
        if n_peps == 0:
            return torch.zeros((0, self.config.d_model), device=dev, dtype=dt)
        uniq_to_idx: dict[str, int] = {}
        uniq: list[str] = []
        row_u_ids: list[int] = []
        for p in peptides:
            if not p:
                row_u_ids.append(-1)
                continue
            ui = uniq_to_idx.get(p)
            if ui is None:
                ui = len(uniq)
                uniq_to_idx[p] = ui
                uniq.append(p)
            row_u_ids.append(ui)
        if not uniq:
            return torch.zeros((n_peps, self.config.d_model), device=dev, dtype=dt)
        if enc_states is None:
            _, enc_states = self._encode_all(uniq)

        pooled_parts: list[torch.Tensor] = []
        uniq_order: list[int] = []
        if isinstance(enc_states, _PackedResidues) and all(p in enc_states.locations for p in uniq):
            by_bkt_idx: dict[int, list[tuple[int, int, int]]] = {}
            for ui, p in enumerate(uniq):
                bi, ri = enc_states.locations[p]
                by_bkt_idx.setdefault(bi, []).append((ui, ri, len(p)))
            for bi, items in by_bkt_idx.items():
                bkt_t = enc_states.buckets[bi]
                w_bkt = int(bkt_t.size(1))
                rows_t = torch.tensor([ri for _, ri, _ in items], dtype=torch.long, device=dev)
                lens_t = torch.tensor([lp for _, _, lp in items], dtype=torch.long, device=dev)
                st_b = bkt_t.index_select(0, rows_t)
                if detach_stem:
                    st_b = st_b.detach()
                mask_b = (
                    get_cached_arange(w_bkt, device=dev, dtype=torch.long).unsqueeze(0)
                    < lens_t.unsqueeze(1)
                ).float()
                pooled_parts.append(self.ms_adapter(st_b, mask_b).to(dtype=dt))
                uniq_order.extend(ui for ui, _, _ in items)
        else:
            by_w: dict[int, list[tuple[int, str]]] = {}
            for ui, p in enumerate(uniq):
                by_w.setdefault(self._seq_length_bucket(len(p)), []).append((ui, p))
            d = int(self.config.d_model)
            for w_bkt, bucket in by_w.items():
                st_b = torch.zeros((len(bucket), w_bkt, d), device=dev, dtype=dt)
                lens_t = torch.tensor([len(p) for _, p in bucket], dtype=torch.long, device=dev)
                for idx_j, (_, p_s) in enumerate(bucket):
                    v = enc_states[p_s]
                    if detach_stem:
                        v = v.detach()
                    st_b[idx_j, : int(v.size(0))] = v.to(device=dev, dtype=dt)
                mask_b = (
                    get_cached_arange(w_bkt, device=dev, dtype=torch.long).unsqueeze(0)
                    < lens_t.unsqueeze(1)
                ).float()
                pooled_parts.append(self.ms_adapter(st_b, mask_b).to(dtype=dt))
                uniq_order.extend(ui for ui, _ in bucket)

        pooled_cat = torch.cat(pooled_parts, dim=0)
        inv_perm = [0] * len(uniq)
        for cat_pos, ui in enumerate(uniq_order):
            inv_perm[ui] = cat_pos
        if any(idx < 0 for idx in row_u_ids):
            zero_row = torch.zeros((1, pooled_cat.size(-1)), device=dev, dtype=dt)
            pooled_ext = torch.cat((pooled_cat, zero_row), dim=0)
            z_pos = pooled_cat.size(0)
            gather_idx = torch.tensor(
                [inv_perm[ui] if ui >= 0 else z_pos for ui in row_u_ids],
                dtype=torch.long,
                device=dev,
            )
            pep_t = pooled_ext.index_select(0, gather_idx)
        else:
            gather_idx = torch.tensor(
                [inv_perm[ui] for ui in row_u_ids], dtype=torch.long, device=dev
            )
            pep_t = pooled_cat.index_select(0, gather_idx)
        return self.ms_seq_encoder(pep_t)

    def _encode_ms_peptides_collated(
        self,
        seqs_coll: Any,
        peptides: Sequence[str],
        enc_pooled: Mapping[str, torch.Tensor] | None = None,
        *,
        enc_states: Mapping[str, torch.Tensor] | None = None,
        detach_stem: bool = False,
    ) -> torch.Tensor:
        """Pure-tensor MS peptide encoding via flat index_select (zero 5k-element stack!)."""
        if self.ms_adapter is not None:
            return self._encode_ms_peptides_from_states(
                peptides, enc_states, detach_stem=detach_stem
            )
        if self.ms_backbone is not None and seqs_coll.ms_row_idx is not None:
            chunks = [self.ms_backbone(tok_t)[0] for _w, tok_t, _seqs in seqs_coll.ms_buckets]
            pooled_cat = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
            return self.ms_seq_encoder(pooled_cat.index_select(0, seqs_coll.ms_row_idx))
        return self._encode_ms_peptides(
            peptides, enc_pooled, enc_states=enc_states, detach_stem=detach_stem
        )

    def _apply_proc_disc_termini(
        self,
        z_junc_n: torch.Tensor,
        z_junc_c: torch.Tensor,
        tok_t: torch.Tensor,
        w: int,
        p_lens_t: torch.Tensor,
        *,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Add discrete P1/P2/P3 & PΩ-2/PΩ-1/PΩ residue embeddings onto boundary junctions."""
        if (
            self.proc_n_disc_aa_emb is None
            or self.proc_c_disc_aa_emb is None
            or self.proc_n_disc_proj is None
            or self.proc_c_disc_proj is None
        ):
            return z_junc_n, z_junc_c
        m = int(tok_t.size(0))
        dev = tok_t.device
        j_idx = get_cached_arange(m, device=dev, dtype=torch.long)
        max_col = int(tok_t.size(1)) - 1
        pad_tok = torch.full((m,), 20, dtype=torch.long, device=dev)
        # N-terminus discrete P1, P2, P3 (pad id=20 when peptide length < 2 or 3)
        n_ids = []
        for off in (0, 1, 2):
            pos_o = torch.full((m,), min(w + off, max_col), dtype=torch.long, device=dev)
            tok_o = torch.where(p_lens_t > off, tok_t[j_idx, pos_o], pad_tok)
            n_ids.append(self.proc_n_disc_aa_emb(tok_o).to(dtype=dtype))
        # C-terminus discrete PΩ, PΩ-1, PΩ-2
        c_ids = []
        for off in (0, 1, 2):
            pos_o = (w + p_lens_t - 1 - off).clamp(0, max_col)
            tok_o = torch.where(p_lens_t > off, tok_t[j_idx, pos_o], pad_tok)
            c_ids.append(self.proc_c_disc_aa_emb(tok_o).to(dtype=dtype))
        z_junc_n = z_junc_n + self.proc_n_disc_proj(torch.cat(n_ids, dim=-1))
        z_junc_c = z_junc_c + self.proc_c_disc_proj(torch.cat(c_ids, dim=-1))
        return z_junc_n, z_junc_c

    def _encode_processing_junctions_collated(
        self,
        junc: Any,
        n: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Pure-tensor flank junction encoding directly from pre-tokenized ``CollatedJunctions``."""
        w = int(self.config.flank_window)
        tok_t = junc.tokens
        m = int(tok_t.size(0))
        max_p = int(junc.max_p)
        p_lens_t = junc.pep_lens
        c_pos = junc.c_pos
        nt_t = junc.nt_flags.to(dtype=dtype)
        ct_t = junc.ct_flags.to(dtype=dtype)
        j_row_t = junc.junc_row_ids

        emb = self.flank_aa_emb(tok_t).transpose(1, 2)
        conv = self.flank_conv(emb).transpose(1, 2)
        j_idx = torch.arange(m, device=device)
        pep_conv = conv[:, w : w + max_p]
        p_mask = torch.arange(max_p, device=device).unsqueeze(0) < p_lens_t.unsqueeze(1)
        pep_mean = (pep_conv * p_mask.unsqueeze(-1).to(dtype=dtype)).sum(
            dim=1
        ) / p_lens_t.clamp_min(1).to(dtype=dtype).unsqueeze(-1)
        if max_p > 2:
            inner = conv[:, w + 1 : w + max_p - 1]
            t_in = inner.size(1)
            in_lens = (p_lens_t - 2).clamp_min(0)
            in_mask = torch.arange(t_in, device=device).unsqueeze(0) < in_lens.unsqueeze(1)
            in_max = inner.masked_fill(~in_mask.unsqueeze(-1), -1e4).max(dim=1).values
            in_max = in_max * (in_lens > 0).to(dtype=dtype).unsqueeze(-1)
        else:
            in_max = torch.zeros((m, 64), device=device, dtype=dtype)

        feats = torch.cat([conv[:, w], conv[j_idx, c_pos], in_max, pep_mean, nt_t, ct_t], dim=-1)
        z_junc = self.proc_proj(feats)
        pep_len_norm = ((p_lens_t.to(dtype=dtype) - 9.0) / 5.0).unsqueeze(-1)
        z_junc_n = self.proc_n_boundary_proj(
            torch.cat([conv[:, w], pep_mean, nt_t, pep_len_norm], dim=-1)
        )
        z_junc_c = self.proc_c_boundary_proj(
            torch.cat([conv[j_idx, c_pos], pep_mean, ct_t, pep_len_norm], dim=-1)
        )
        z_junc_n, z_junc_c = self._apply_proc_disc_termini(
            z_junc_n, z_junc_c, tok_t, w, p_lens_t, dtype=dtype
        )
        _, j_w = _segment_logsumexp_and_softmax(self.junc_attn_q(z_junc).squeeze(-1), j_row_t, n)
        z_proc = torch.zeros((n, self.config.d_model), device=device, dtype=dtype).index_add_(
            0, j_row_t, (j_w.unsqueeze(-1) * z_junc).to(dtype=dtype)
        )
        self._last_z_proc_n = torch.zeros(
            (n, self.config.d_model), device=device, dtype=dtype
        ).index_add_(0, j_row_t, (j_w.unsqueeze(-1) * z_junc_n).to(dtype=dtype))
        self._last_z_proc_c = torch.zeros(
            (n, self.config.d_model), device=device, dtype=dtype
        ).index_add_(0, j_row_t, (j_w.unsqueeze(-1) * z_junc_c).to(dtype=dtype))
        if self.proc_proj_endo is not None and self.junc_attn_q_endo is not None:
            z_junc_e = self.proc_proj_endo(feats)
            _, j_we = _segment_logsumexp_and_softmax(
                self.junc_attn_q_endo(z_junc_e).squeeze(-1), j_row_t, n
            )
            self._last_z_proc_endo = torch.zeros(
                (n, self.config.d_model), device=device, dtype=dtype
            ).index_add_(0, j_row_t, (j_we.unsqueeze(-1) * z_junc_e).to(dtype=dtype))
        else:
            self._last_z_proc_endo = None
        return z_proc

    def _encode_all(
        self,
        seqs: Sequence[str],
        *,
        aux_seqs: Sequence[str] | None = None,
    ) -> tuple[dict[str, torch.Tensor], _PackedResidues]:
        dev = next(self.parameters()).device
        pooled_map: dict[str, torch.Tensor] = {}
        states_map = _PackedResidues()

        if self.aux_protein_encoder is None:
            all_in = (*seqs, *(aux_seqs or ())) if aux_seqs else seqs
            uniq = list(dict.fromkeys(s for s in all_in if s))
            if not uniq:
                return pooled_map, states_map
            by_bkt: dict[int, list[str]] = {}
            for s in uniq:
                by_bkt.setdefault(self._seq_length_bucket(len(s)), []).append(s)
            for bkt_w, bucket in by_bkt.items():
                arr = np.zeros((len(bucket), bkt_w), dtype=np.int64)
                for i, s in enumerate(bucket):
                    raw = np.frombuffer(s.encode("ascii"), dtype=np.uint8)
                    arr[i, : raw.size] = _AA_ASCII_LUT[raw]
                tokens = torch.from_numpy(arr).to(device=dev, non_blocking=True)
                pooled, states = self.encoder(tokens)
                states_map.add_bucket(bucket, states)
                for i, s in enumerate(bucket):
                    pooled_map[s] = pooled[i]
            return pooled_map, states_map

        # Lean aligned encoder: compact 2-layer Transformer for peptides/TCRs, O(L) CNN for aux!
        uniq_main = list(dict.fromkeys(s for s in seqs if s))
        if uniq_main:
            by_bkt_m: dict[int, list[str]] = {}
            for s in uniq_main:
                by_bkt_m.setdefault(self._seq_length_bucket(len(s)), []).append(s)
            for bkt_w, bucket in by_bkt_m.items():
                arr = np.zeros((len(bucket), bkt_w), dtype=np.int64)
                for i, s in enumerate(bucket):
                    raw = np.frombuffer(s.encode("ascii"), dtype=np.uint8)
                    arr[i, : raw.size] = _AA_ASCII_LUT[raw]
                tokens = torch.from_numpy(arr).to(device=dev, non_blocking=True)
                pooled, states = self.encoder(tokens)
                states_map.add_bucket(bucket, states)
                for i, s in enumerate(bucket):
                    pooled_map[s] = pooled[i]

        uniq_aux = list(dict.fromkeys(s for s in (aux_seqs or ()) if s and s not in pooled_map))
        if uniq_aux:
            by_bkt_a: dict[int, list[str]] = {}
            for s in uniq_aux:
                by_bkt_a.setdefault(self._seq_length_bucket(len(s)), []).append(s)
            for bkt_w, bucket in by_bkt_a.items():
                arr = np.zeros((len(bucket), bkt_w), dtype=np.int64)
                for i, s in enumerate(bucket):
                    raw = np.frombuffer(s.encode("ascii"), dtype=np.uint8)
                    arr[i, : raw.size] = _AA_ASCII_LUT[raw]
                tokens = torch.from_numpy(arr).to(device=dev, non_blocking=True)
                pooled_a = self.aux_protein_encoder(tokens)
                for i, s in enumerate(bucket):
                    pooled_map[s] = pooled_a[i]
        return pooled_map, states_map

    def _encode_ms_peptides(
        self,
        peptides: Sequence[str],
        enc_pooled: Mapping[str, torch.Tensor] | None = None,
        *,
        enc_states: Mapping[str, torch.Tensor] | None = None,
        detach_stem: bool = False,
    ) -> torch.Tensor:
        """Encode peptides into strictly MHC-free MS latent ``z_ms`` (dedicated or shared)."""
        if self.ms_adapter is not None:
            return self._encode_ms_peptides_from_states(
                peptides, enc_states, detach_stem=detach_stem
            )
        if self.ms_backbone is not None:
            uniq = list(dict.fromkeys(p for p in peptides if p))
            dev = next(self.parameters()).device
            by_bkt: dict[int, list[str]] = {}
            for s in uniq:
                by_bkt.setdefault(self._seq_length_bucket(len(s)), []).append(s)
            ms_map: dict[str, torch.Tensor] = {}
            for bkt_w, bucket in by_bkt.items():
                arr = np.zeros((len(bucket), bkt_w), dtype=np.int64)
                for i, s in enumerate(bucket):
                    raw = np.frombuffer(s.encode("ascii"), dtype=np.uint8)
                    arr[i, : raw.size] = _AA_ASCII_LUT[raw]
                tokens = torch.from_numpy(arr).to(device=dev, non_blocking=True)
                pooled, _ = self.ms_backbone(tokens)
                for i, s in enumerate(bucket):
                    ms_map[s] = pooled[i]
            pep_t = torch.stack([ms_map[p] for p in peptides], dim=0)
            return self.ms_seq_encoder(pep_t)
        if enc_pooled is None:
            enc_pooled, _ = self._encode_all(peptides)
        pep_t = torch.stack([enc_pooled[p] for p in peptides], dim=0)
        return self.ms_seq_encoder(pep_t)

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        # Backward-compatible upgrade for Wave A-D checkpoints trained prior to split
        # N-/C-term boundary cleavage & composite endogenous_processing_score modules.
        # Only fills missing keys when NONE of the new module keys exist in the checkpoint.
        new_prefixes = (
            f"{prefix}proc_n_boundary_proj.",
            f"{prefix}proc_c_boundary_proj.",
            f"{prefix}endog_proc_weights_raw",
            f"{prefix}endog_proc_res_scale",
        )
        if not any(k.startswith(new_prefixes) for k in state_dict):
            cur_sd = self.state_dict()
            for local_k, tensor in cur_sd.items():
                full_k = f"{prefix}{local_k}"
                if full_k.startswith(new_prefixes) and full_k not in state_dict:
                    state_dict[full_k] = tensor.detach().clone()
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def _encode_processing_junctions(
        self,
        rows: Sequence[Observation],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Encode single/multi-junction flanks (``candidate_junctions`` MIL) -> ``z_proc``."""
        n = len(rows)
        w = int(self.config.flank_window)
        junc_rows: list[int] = []
        junc_tuples: list[tuple[str, str, str, bool, bool]] = []

        for i, row in enumerate(rows):
            ctx = row.context
            if ctx.candidate_junctions:
                for j in ctx.candidate_junctions:
                    junc_rows.append(i)
                    junc_tuples.append(
                        (
                            row.peptide,
                            (j.source_n or "")[-w:],
                            (j.source_c or "")[:w],
                            bool(j.n_terminus),
                            bool(j.c_terminus),
                        )
                    )
            else:
                junc_rows.append(i)
                junc_tuples.append(
                    (
                        row.peptide,
                        (ctx.source_n or "")[-w:],
                        (ctx.source_c or "")[:w],
                        bool(ctx.n_terminus),
                        bool(ctx.c_terminus),
                    )
                )

        m = len(junc_tuples)
        pep_lens = [len(t[0]) for t in junc_tuples]
        max_p = max(pep_lens)
        tok_arr = np.full((m, 2 * w + max_p), 20, dtype=np.int64)
        nt_np = np.zeros((m, 1), dtype=np.float32)
        ct_np = np.zeros((m, 1), dtype=np.float32)
        for ji, (pep, sn, sc, nt, ct) in enumerate(junc_tuples):
            lp = len(pep)
            if sn:
                b = np.frombuffer(sn.encode("ascii"), dtype=np.uint8)
                tok_arr[ji, w - len(sn) : w] = _FLANK_AA_LUT[b]
            pb = np.frombuffer(pep.encode("ascii"), dtype=np.uint8)
            tok_arr[ji, w : w + lp] = _FLANK_AA_LUT[pb]
            if sc:
                b = np.frombuffer(sc.encode("ascii"), dtype=np.uint8)
                tok_arr[ji, w + lp : w + lp + len(sc)] = _FLANK_AA_LUT[b]
            nt_np[ji, 0] = 1.0 if nt else 0.0
            ct_np[ji, 0] = 1.0 if ct else 0.0

        tok_t = torch.from_numpy(tok_arr).to(device=device)
        emb = self.flank_aa_emb(tok_t).transpose(1, 2)
        conv = self.flank_conv(emb).transpose(1, 2)  # (M, 2w+max_p, 64)
        j_idx = torch.arange(m, device=device)
        c_pos = torch.tensor([w + lp - 1 for lp in pep_lens], dtype=torch.long, device=device)
        pep_conv = conv[:, w : w + max_p]
        p_lens_t = torch.tensor(pep_lens, device=device)
        p_mask = torch.arange(max_p, device=device).unsqueeze(0) < p_lens_t.unsqueeze(1)
        pep_mean = (pep_conv * p_mask.unsqueeze(-1).to(dtype=dtype)).sum(
            dim=1
        ) / p_lens_t.clamp_min(1).to(dtype=dtype).unsqueeze(-1)
        if max_p > 2:
            inner = conv[:, w + 1 : w + max_p - 1]
            t_in = inner.size(1)
            in_lens = (p_lens_t - 2).clamp_min(0)
            in_mask = torch.arange(t_in, device=device).unsqueeze(0) < in_lens.unsqueeze(1)
            in_max = inner.masked_fill(~in_mask.unsqueeze(-1), -1e4).max(dim=1).values
            in_max = in_max * (in_lens > 0).to(dtype=dtype).unsqueeze(-1)
        else:
            in_max = torch.zeros((m, 64), device=device, dtype=dtype)

        feats = torch.cat(
            [
                conv[:, w],
                conv[j_idx, c_pos],
                in_max,
                pep_mean,
                torch.from_numpy(nt_np).to(device=device, dtype=dtype),
                torch.from_numpy(ct_np).to(device=device, dtype=dtype),
            ],
            dim=-1,
        )
        z_junc = self.proc_proj(feats)  # (M, d)

        # Explicit N-terminal & C-terminal boundary features (junction conv + pep composition + len)
        nt_t = torch.from_numpy(nt_np).to(device=device, dtype=dtype)
        ct_t = torch.from_numpy(ct_np).to(device=device, dtype=dtype)
        pep_len_norm = ((p_lens_t.to(dtype=dtype) - 9.0) / 5.0).unsqueeze(-1)
        z_junc_n = self.proc_n_boundary_proj(
            torch.cat([conv[:, w], pep_mean, nt_t, pep_len_norm], dim=-1)
        )
        z_junc_c = self.proc_c_boundary_proj(
            torch.cat([conv[j_idx, c_pos], pep_mean, ct_t, pep_len_norm], dim=-1)
        )
        z_junc_n, z_junc_c = self._apply_proc_disc_termini(
            z_junc_n, z_junc_c, tok_t, w, p_lens_t, dtype=dtype
        )

        # Attention-pool candidate junctions back to per-row z_proc [N, d]
        j_row_t = torch.tensor(junc_rows, dtype=torch.long, device=device)
        _, j_w = _segment_logsumexp_and_softmax(self.junc_attn_q(z_junc).squeeze(-1), j_row_t, n)
        z_proc = torch.zeros((n, self.config.d_model), device=device, dtype=dtype).index_add_(
            0, j_row_t, (j_w.unsqueeze(-1) * z_junc).to(dtype=dtype)
        )
        self._last_z_proc_n: torch.Tensor = torch.zeros(
            (n, self.config.d_model), device=device, dtype=dtype
        ).index_add_(0, j_row_t, (j_w.unsqueeze(-1) * z_junc_n).to(dtype=dtype))
        self._last_z_proc_c: torch.Tensor = torch.zeros(
            (n, self.config.d_model), device=device, dtype=dtype
        ).index_add_(0, j_row_t, (j_w.unsqueeze(-1) * z_junc_c).to(dtype=dtype))
        if self.proc_proj_endo is not None and self.junc_attn_q_endo is not None:
            z_junc_e = self.proc_proj_endo(feats)
            _, j_we = _segment_logsumexp_and_softmax(
                self.junc_attn_q_endo(z_junc_e).squeeze(-1), j_row_t, n
            )
            z_proc_endo = torch.zeros(
                (n, self.config.d_model), device=device, dtype=dtype
            ).index_add_(0, j_row_t, (j_we.unsqueeze(-1) * z_junc_e).to(dtype=dtype))
            self._last_z_proc_endo: torch.Tensor | None = z_proc_endo
        else:
            self._last_z_proc_endo = None
        # Keep z_proc intrinsic to (peptide, flanks, enzyme); exogenous delivery gating
        # applies cleanly downstream in Stage 3 (c_endog=0) without creating OOD zeros in Q1!
        return z_proc

    def _imgt_aa_ids_tensor(
        self,
        unique_alleles: Sequence[tuple[str, str, bool | None]],
        *,
        device: torch.device,
    ) -> torch.Tensor | None:
        if self.groove_grid_mode not in VALID_V8_IMGT_GRID_MODES or self._imgt_grid_indices is None:
            return None
        n_al = len(unique_alleles)
        aa_arr = np.empty((n_al, self._n_grid_total), dtype=np.int64)
        for al_i, (g1, g2, _sc) in enumerate(unique_alleles):
            aa_arr[al_i] = _align_groove_indices_arrays(g1, g2, self._imgt_grid_indices)[0]
        return torch.from_numpy(aa_arr).to(device=device)

    def _build_groove_grid(
        self,
        unique_alleles: Sequence[tuple[str, str, bool | None]],
        enc_states: Mapping[str, torch.Tensor],
        c0: torch.Tensor,
        c1: torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
        top_drop_p: float = 0.0,
        apply_g_norm: bool = True,
    ) -> torch.Tensor:
        """Build ``(n_al, n_grid, d)`` groove grid (continuous resample or mhcseqs 2.58 IMGT)."""
        assert self.q0_raw_aa_proj is not None and self.q0_grid_slot_emb is not None
        slot_e = self.q0_grid_slot_emb.weight.to(device=device, dtype=dtype)

        if self.groove_grid_mode in VALID_V8_IMGT_GRID_MODES:
            assert (
                self.q0_imgt_aa_emb is not None
                and self.q0_imgt_ins_proj is not None
                and self._imgt_grid_indices is not None
            )
            n_al = len(unique_alleles)
            n_grid = self._n_grid_total
            h1_n = self._imgt_grid_half1_count
            d = self.config.d_model
            aa_arr = np.empty((n_al, n_grid), dtype=np.int64)
            ins_arr = np.empty((n_al, n_grid), dtype=np.float32)
            ctx_list: list[torch.Tensor] = []
            for al_i, (g1, g2, _sc) in enumerate(unique_alleles):
                aa_i, h1_c, h1_q, h2_c, h2_q, ins_i = _align_groove_indices_arrays(
                    g1, g2, self._imgt_grid_indices
                )
                aa_arr[al_i] = aa_i
                ins_arr[al_i] = ins_i
                g_ctx = torch.zeros((n_grid, d), device=device, dtype=dtype)
                if h1_c.size > 0:
                    h1_v = (
                        enc_states[g1].index_select(0, torch.from_numpy(h1_q).to(device=device))
                        + c0
                        if g1 in enc_states
                        else c0.unsqueeze(0).expand(int(h1_c.size), -1)
                    )
                    g_ctx = g_ctx.index_copy(
                        0,
                        torch.from_numpy(h1_c).to(device=device),
                        h1_v.to(dtype=dtype),
                    )
                if h2_c.size > 0:
                    h2_v = (
                        enc_states[g2].index_select(0, torch.from_numpy(h2_q).to(device=device))
                        + c1
                        if g2 in enc_states
                        else c1.unsqueeze(0).expand(int(h2_c.size), -1)
                    )
                    g_ctx = g_ctx.index_copy(
                        0,
                        torch.from_numpy(h2_c).to(device=device),
                        h2_v.to(dtype=dtype),
                    )
                ctx_list.append(g_ctx)
            ctx_grid = torch.stack(ctx_list, dim=0)
            aa_t = torch.from_numpy(aa_arr).to(device=device)
            ins_t = torch.from_numpy(ins_arr).to(device=device, dtype=dtype).unsqueeze(-1)
            g_grid = (
                ctx_grid
                + self.q0_raw_aa_proj(self.q0_imgt_aa_emb(aa_t).to(dtype=dtype))
                + self.q0_imgt_ins_proj(ins_t)
            )
            if apply_g_norm and self.q0_g1_norm is not None and self.q0_g2_norm is not None:
                g_grid = torch.cat(
                    [self.q0_g1_norm(g_grid[:, :h1_n]), self.q0_g2_norm(g_grid[:, h1_n:])],
                    dim=1,
                )
            if self.groove_topology_emb is not None:
                top_w = self.groove_topology_emb.weight.to(device=device, dtype=dtype)
                top_vecs: list[torch.Tensor] = []
                any_top = False
                zero_d = torch.zeros((d,), device=device, dtype=dtype)
                for _g1, _g2, same_chain in unique_alleles:
                    if same_chain is not None and (
                        top_drop_p <= 0.0
                        or float(torch.rand((), device="cpu").item()) >= top_drop_p
                    ):
                        top_vecs.append(top_w[1 if same_chain else 0])
                        any_top = True
                    else:
                        top_vecs.append(zero_d)
                if any_top:
                    g_grid = g_grid + torch.stack(top_vecs, dim=0).unsqueeze(1)
            return g_grid + slot_e.unsqueeze(0)

        n_g = self._n_grid_per_chain
        grid_list: list[torch.Tensor] = []
        for g1, g2, same_chain in unique_alleles:
            b1 = np.frombuffer(g1.encode("ascii"), dtype=np.uint8)
            b2 = np.frombuffer(g2.encode("ascii"), dtype=np.uint8)
            r1 = self.encoder.embedding(torch.from_numpy(_AA_ASCII_LUT[b1]).to(device=device)).to(
                dtype=dtype
            )
            r2 = self.encoder.embedding(torch.from_numpy(_AA_ASCII_LUT[b2]).to(device=device)).to(
                dtype=dtype
            )
            h1 = enc_states[g1] + self.q0_raw_aa_proj(r1) + c0
            h2 = enc_states[g2] + self.q0_raw_aa_proj(r2) + c1
            g1_r = _resample_chain_to_grid(h1, n_g)
            g2_r = _resample_chain_to_grid(h2, n_g)
            if apply_g_norm and self.q0_g1_norm is not None and self.q0_g2_norm is not None:
                # Separate chain norm prevents invariant HLA-DRA from diluting polymorphic DRB1!
                g1_r = self.q0_g1_norm(g1_r)
                g2_r = self.q0_g2_norm(g2_r)
            g_tok = torch.cat([g1_r, g2_r], dim=0)
            if self.groove_topology_emb is not None and same_chain is not None:
                if top_drop_p <= 0.0 or float(torch.rand((), device="cpu").item()) >= top_drop_p:
                    g_tok = g_tok + self.groove_topology_emb.weight[1 if same_chain else 0].to(
                        dtype=dtype
                    )
            grid_list.append(g_tok + slot_e)
        return torch.stack(grid_list, dim=0)

    def _encode_binding_pairs(
        self,
        unique_pairs: Sequence[tuple[str, str, str, bool | None]],
        enc_pooled: Mapping[str, torch.Tensor],
        enc_states: Mapping[str, torch.Tensor],
        *,
        collated_binding: Any | None = None,
        precomputed_surf_out: Mapping[str, torch.Tensor] | None = None,
        precomputed_state_bkts: Sequence[torch.Tensor] | None = None,
        precomputed_state_loc: Mapping[str, tuple[int, int]] | None = None,
        disable_inner_ckpt: bool = False,
        compute_core_rel_recog: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Compute strictly context-free intrinsic pMHC binding latent ``z_bind [P, d]``."""
        n_pairs = len(unique_pairs)
        first_t = enc_pooled[unique_pairs[0][0]]
        dev, dt = first_t.device, first_t.dtype
        d = self.config.d_model

        if collated_binding is not None and collated_binding.pair_al_idx is not None:
            unique_alleles: Sequence[tuple[str, str, bool | None]] = collated_binding.unique_alleles
            pair_al_t_pre: torch.Tensor | None = collated_binding.pair_al_idx
            pair_allele_idx: list[int] = []
        else:
            allele_to_idx: dict[tuple[str, str, bool | None], int] = {}
            unique_alleles_l: list[tuple[str, str, bool | None]] = []
            pair_allele_idx = []
            for _pep, g1, g2, same_chain in unique_pairs:
                ak = (g1, g2, same_chain)
                ai = allele_to_idx.get(ak)
                if ai is None:
                    ai = len(unique_alleles_l)
                    allele_to_idx[ak] = ai
                    unique_alleles_l.append(ak)
                pair_allele_idx.append(ai)
            unique_alleles = unique_alleles_l
            pair_al_t_pre = None

        n_al = len(unique_alleles)
        c0 = self.groove_chain_emb.weight[0].to(dtype=dt)
        c1 = self.groove_chain_emb.weight[1].to(dtype=dt)
        top_drop_p = float(self.config.groove_topology_dropout_p) if self.training else 0.0
        surf_out: dict[str, torch.Tensor] | None = None
        if precomputed_surf_out is not None:
            surf_out = dict(precomputed_surf_out)
            g_ctx_u = torch.cat([surf_out["z_g1"], surf_out["z_g2"]], dim=-1)
        elif self.groove_surface_encoder is not None:
            if collated_binding is not None and collated_binding.pair_surf_aa_ids is not None:
                surf_out = self.groove_surface_encoder.forward_collated(
                    collated_binding.pair_surf_aa_ids,
                    collated_binding.pair_surf_ins,
                    collated_binding.pair_surf_topo_ids,
                    dtype=dt,
                    top_drop_p=top_drop_p,
                )
            else:
                surf_out = self.groove_surface_encoder(
                    unique_alleles, device=dev, dtype=dt, top_drop_p=top_drop_p
                )
            g_ctx_u = torch.cat([surf_out["z_g1"], surf_out["z_g2"]], dim=-1)
        else:
            g1_u = torch.stack([enc_pooled[g1] for g1, _, _ in unique_alleles], dim=0)
            g2_u = torch.stack([enc_pooled[g2] for _, g2, _ in unique_alleles], dim=0)
            g_ctx_u = torch.cat([g1_u, g2_u], dim=-1)
        need_g_bank = self.q0_arch not in (
            "sliding_softpocket",
            "sliding_softpocket_fixed",
            "sliding_bidirectional",
            "pairformer_monotone_dp",
            "pairformer_sinkhorn",
            "poly_grid",
            "poly_grid_equiv",
            "poly_grid_geom_attn",
        )
        if need_g_bank:
            g_tok_list: list[torch.Tensor] = []
            g_pos_list: list[torch.Tensor] = []
            for g1, g2, same_chain in unique_alleles:
                s1, s2 = enc_states[g1], enc_states[g2]
                l1, l2 = s1.size(0), s2.size(0)
                tok = torch.cat([s1 + c0, s2 + c1], dim=0)
                use_sc = same_chain is not None and (
                    top_drop_p <= 0.0 or float(torch.rand((), device="cpu").item()) >= top_drop_p
                )
                if self.groove_topology_emb is not None and use_sc:
                    top_idx = 1 if same_chain else 0
                    tok = tok + self.groove_topology_emb.weight[top_idx].to(dtype=dt)
                g_tok_list.append(tok)
                p1 = torch.linspace(0.0, 1.0, l1, device=dev, dtype=dt)
                p2 = torch.linspace(0.0, 1.0, l2, device=dev, dtype=dt)
                f1 = torch.stack([p1, 1.0 - p1, torch.full_like(p1, math.log1p(l1) / 5.0)], dim=-1)
                f2 = torch.stack([p2, 1.0 - p2, torch.full_like(p2, math.log1p(l2) / 5.0)], dim=-1)
                g_pos_list.append(torch.cat([f1, f2], dim=0))

            max_g = max(t.size(0) for t in g_tok_list)
            g_bank = torch.zeros((n_al, max_g, d), device=dev, dtype=dt)
            g_pos = torch.zeros((n_al, max_g, 3), device=dev, dtype=dt)
            g_pad_mask = torch.ones((n_al, max_g), device=dev, dtype=torch.bool)
            for i, (gt, gp) in enumerate(zip(g_tok_list, g_pos_list, strict=True)):
                lg = gt.size(0)
                g_bank[i, :lg] = gt
                g_pos[i, :lg] = gp
                g_pad_mask[i, :lg] = False
        else:
            g_bank = torch.empty((n_al, 0, d), device=dev, dtype=dt)
            g_pos = torch.empty((n_al, 0, 3), device=dev, dtype=dt)
            g_pad_mask = torch.ones((n_al, 0), device=dev, dtype=torch.bool)

        # Build per-pair peptide tokens with ZERO CopySlices & ZERO per-pair SelectBackward0!
        # Bucket width to FixedBucketPadder.PEPTIDE_BUCKETS (16, 24, 32, 40) for sliding heads
        # to eliminate mid-run TorchDynamo recompiles and keep FlashAttention 8-aligned!
        pep_lens = [len(p[0]) for p in unique_pairs]
        max_p_raw = max(pep_lens)
        use_sliding_bkt = self.q0_arch in (
            "sliding_xattn",
            "sliding_softpocket",
            "sliding_softpocket_fixed",
            "sliding_bidirectional",
        )
        max_p = (
            FixedBucketPadder.bucket_width(max_p_raw, buckets=FixedBucketPadder.PEPTIDE_BUCKETS)
            if use_sliding_bkt
            else max_p_raw
        )
        pep_to_u: dict[str, int] = {}
        u_peps: list[str] = []
        pair_pep_idx: list[int] = []
        for pair in unique_pairs:
            p_str = pair[0]
            ui = pep_to_u.get(p_str)
            if ui is None:
                ui = len(u_peps)
                pep_to_u[p_str] = ui
                u_peps.append(p_str)
            pair_pep_idx.append(ui)
        state_bkts_ref: Sequence[torch.Tensor] | None = None
        state_loc_ref: Mapping[str, tuple[int, int]] | None = None
        if precomputed_state_bkts is not None and precomputed_state_loc is not None:
            state_bkts_ref = precomputed_state_bkts
            state_loc_ref = precomputed_state_loc
        elif isinstance(enc_states, _PackedResidues):
            state_bkts_ref = enc_states.buckets
            state_loc_ref = enc_states.locations
        use_bkt_gather = (
            bool(state_bkts_ref)
            and state_loc_ref is not None
            and all(p in state_loc_ref for p in u_peps)
        )
        self._last_bind_used_bkt_gather = bool(use_bkt_gather)
        if use_bkt_gather and state_bkts_ref is not None and state_loc_ref is not None:
            by_bkt_u: dict[int, list[tuple[int, int]]] = {}
            for ui, p_str in enumerate(u_peps):
                bkt_i, row_i = state_loc_ref[p_str]
                by_bkt_u.setdefault(bkt_i, []).append((ui, row_i))
            bkt_chunks: list[torch.Tensor] = []
            bkt_u_order: list[int] = []
            for bkt_i, items in by_bkt_u.items():
                row_idx_t = torch.tensor([ri for _, ri in items], dtype=torch.long, device=dev)
                bkt_st = state_bkts_ref[bkt_i].index_select(0, row_idx_t)
                bl = bkt_st.size(1)
                if bl > max_p:
                    bkt_st = bkt_st[:, :max_p, :]
                elif bl < max_p:
                    bkt_st = F.pad(bkt_st, (0, 0, 0, max_p - bl))
                bkt_chunks.append(bkt_st.to(dtype=dt))
                bkt_u_order.extend(ui for ui, _ in items)
            u_cat = bkt_chunks[0] if len(bkt_chunks) == 1 else torch.cat(bkt_chunks, dim=0)
            u_inv = [0] * len(u_peps)
            for pos_u, ui in enumerate(bkt_u_order):
                u_inv[ui] = pos_u
            pair_cat_t = torch.tensor(
                [u_inv[ui] for ui in pair_pep_idx], dtype=torch.long, device=dev
            )
            p_bank = u_cat.index_select(0, pair_cat_t)
        else:
            pair_pep_t = torch.tensor(pair_pep_idx, dtype=torch.long, device=dev)
            u_padded = [
                (
                    enc_states[p_str]
                    if enc_states[p_str].size(0) == max_p
                    else F.pad(enc_states[p_str], (0, 0, 0, max_p - enc_states[p_str].size(0)))
                ).to(dtype=dt)
                for p_str in u_peps
            ]
            p_bank = torch.stack(u_padded, dim=0).index_select(0, pair_pep_t)
        lp_t = (
            collated_binding.pair_pep_lens
            if (collated_binding is not None and collated_binding.pair_pep_lens is not None)
            else torch.tensor(pep_lens, dtype=torch.long, device=dev)
        )
        pos_grid = torch.arange(max_p, dtype=torch.long, device=dev).unsqueeze(0)
        p_pad_mask = pos_grid >= lp_t.unsqueeze(1)
        p_valid = (~p_pad_mask).to(dtype=dt).unsqueeze(-1)
        p_bank = p_bank * p_valid
        denom = (lp_t - 1).clamp_min(1).to(dtype=dt).unsqueeze(1)
        pos_f = pos_grid.to(dtype=dt)
        f_n = (pos_f / denom).clamp(0.0, 1.0)
        f_c = ((lp_t.to(dtype=dt).unsqueeze(1) - 1.0 - pos_f) / denom).clamp(0.0, 1.0)
        f_l = (torch.log(lp_t.to(dtype=dt).clamp_min(1.0)) / 4.0).unsqueeze(1).expand(-1, max_p)
        f_idx = (pos_f / 20.0).expand(n_pairs, -1)
        p_coords = torch.stack([f_n, f_c, f_l, f_idx], dim=-1)
        pair_al_t = (
            pair_al_t_pre
            if pair_al_t_pre is not None
            else torch.tensor(pair_allele_idx, dtype=torch.long, device=dev)
        )
        beta_u = 0.5 + F.softplus(self.groove_beta_mlp(g_ctx_u)).squeeze(-1)

        g_grid_ref: torch.Tensor | None = None
        p_raw_ids_t: torch.Tensor | None = None
        if self.q0_arch == "direct_xattn":
            assert self.q0_xattn_blocks is not None
            g_valid = (~g_pad_mask).to(dtype=dt).unsqueeze(-1)
            # Step-0 non-zero Fourier positional encoding on BOTH MHC groove & peptide!
            g_bank = (g_bank + 0.5 * _fourier_pos_embed(g_pos, d)) * g_valid
            if self.groove_cross_sa is not None and self.groove_cross_norm is not None:
                gn = self.groove_cross_norm(g_bank)
                g_sa, _ = self.groove_cross_sa(
                    gn, gn, gn, key_padding_mask=g_pad_mask, need_weights=False
                )
                g_bank = (g_bank + g_sa) * g_valid

            c_pep = self.groove_chain_emb.weight[2].to(dtype=dt)
            p_bank = (p_bank + c_pep + 0.5 * _fourier_pos_embed(p_coords, d)) * p_valid

            h_pair = torch.empty((n_pairs, max_p, d), device=dev, dtype=dt)
            pair_chunk = 256
            for s0 in range(0, n_pairs, pair_chunk):
                s1 = min(n_pairs, s0 + pair_chunk)
                hc = p_bank[s0:s1]
                pm_c = p_pad_mask[s0:s1]
                pv_c = (~pm_c).to(dtype=dt).unsqueeze(-1)
                al_c = pair_al_t[s0:s1]
                gb_c = g_bank.index_select(0, al_c)
                gm_c = g_pad_mask.index_select(0, al_c)
                for blk_i, blk in enumerate(self.q0_xattn_blocks):
                    hc = blk(hc, gb_c, pm_c, gm_c)
                    if blk_i == 0:
                        ht = self.pep_conv_norm(hc).transpose(1, 2)
                        conv_h = torch.stack(
                            [F.gelu(c(ht)) for c in self.pep_ms_convs], dim=0
                        ).mean(dim=0)
                        hc = (hc + self.pep_conv_out(conv_h.transpose(1, 2))) * pv_c
                h_pair[s0:s1] = hc.to(dtype=dt)

        elif self.q0_arch == "pair_contact":
            assert self.q0_pair_blocks is not None and self.q0_raw_aa_proj is not None
            g_valid = (~g_pad_mask).to(dtype=dt).unsqueeze(-1)
            # Raw unblurred amino-acid residual prevents 180-token SA from washing out pocket SNPs!
            g_raw_ids = np.zeros((n_al, max_g), dtype=np.int64)
            for i, (g1, g2, _sc) in enumerate(unique_alleles):
                b1 = np.frombuffer(g1.encode("ascii"), dtype=np.uint8)
                b2 = np.frombuffer(g2.encode("ascii"), dtype=np.uint8)
                l1, l2 = b1.size, b2.size
                g_raw_ids[i, :l1] = _AA_ASCII_LUT[b1]
                g_raw_ids[i, l1 : l1 + l2] = _AA_ASCII_LUT[b2]
            g_raw_e = self.encoder.embedding(torch.from_numpy(g_raw_ids).to(device=dev)).to(
                dtype=dt
            )
            g_pos_emb = _fourier_pos_embed(g_pos, d)
            g_bank = (g_bank + 0.5 * self.q0_raw_aa_proj(g_raw_e) + 0.5 * g_pos_emb) * g_valid
            if self.groove_cross_sa is not None and self.groove_cross_norm is not None:
                gn = self.groove_cross_norm(g_bank)
                g_sa, _ = self.groove_cross_sa(
                    gn, gn, gn, key_padding_mask=g_pad_mask, need_weights=False
                )
                g_bank = (g_bank + g_sa) * g_valid

            p_raw_ids = np.zeros((n_pairs, max_p), dtype=np.int64)
            for p_i, pair in enumerate(unique_pairs):
                bp = np.frombuffer(pair[0].encode("ascii"), dtype=np.uint8)
                p_raw_ids[p_i, : bp.size] = _AA_ASCII_LUT[bp]
            p_raw_e = self.encoder.embedding(torch.from_numpy(p_raw_ids).to(device=dev)).to(
                dtype=dt
            )
            p_pos_emb = _fourier_pos_embed(p_coords, d)
            c_pep = self.groove_chain_emb.weight[2].to(dtype=dt)
            p_bank = (
                p_bank + c_pep + 0.5 * self.q0_raw_aa_proj(p_raw_e) + 0.5 * p_pos_emb
            ) * p_valid

            h_pair = torch.empty((n_pairs, max_p, d), device=dev, dtype=dt)
            pair_chunk = 256
            for s0 in range(0, n_pairs, pair_chunk):
                s1 = min(n_pairs, s0 + pair_chunk)
                hc = p_bank[s0:s1]
                pm_c = p_pad_mask[s0:s1]
                pv_c = (~pm_c).to(dtype=dt).unsqueeze(-1)
                al_c = pair_al_t[s0:s1]
                gb_c = g_bank.index_select(0, al_c)
                gp_c = g_pos_emb.index_select(0, al_c)
                gm_c = g_pad_mask.index_select(0, al_c)
                pp_c = p_pos_emb[s0:s1]
                for blk_i, blk in enumerate(self.q0_pair_blocks):
                    hc = blk(hc, gb_c, pp_c, gp_c, pm_c, gm_c)
                    if blk_i == 0:
                        ht = self.pep_conv_norm(hc).transpose(1, 2)
                        conv_h = torch.stack(
                            [F.gelu(c(ht)) for c in self.pep_ms_convs], dim=0
                        ).mean(dim=0)
                        hc = (hc + self.pep_conv_out(conv_h.transpose(1, 2))) * pv_c
                h_pair[s0:s1] = hc.to(dtype=dt)

        elif self.q0_arch in ("poly_grid", "poly_grid_equiv", "poly_grid_geom_attn"):
            assert (
                self.q0_grid_blocks is not None
                and self.q0_raw_aa_proj is not None
                and self.q0_grid_slot_emb is not None
            )
            is_equiv = self.q0_arch in ("poly_grid_equiv", "poly_grid_geom_attn")
            g_grid = self._build_groove_grid(
                unique_alleles,
                enc_states,
                c0,
                c1,
                device=dev,
                dtype=dt,
                top_drop_p=top_drop_p,
                apply_g_norm=(is_equiv or self.groove_grid_mode in VALID_V8_IMGT_GRID_MODES),
            )
            if self.groove_cross_sa is not None and self.groove_cross_norm is not None:
                gn = self.groove_cross_norm(g_grid)
                g_sa, _ = self.groove_cross_sa(gn, gn, gn, need_weights=False)
                g_grid = g_grid + g_sa
            g_grid_ref = g_grid

            p_raw_ids = np.zeros((n_pairs, max_p), dtype=np.int64)
            for p_i, pair in enumerate(unique_pairs):
                bp = np.frombuffer(pair[0].encode("ascii"), dtype=np.uint8)
                p_raw_ids[p_i, : bp.size] = _AA_ASCII_LUT[bp]
            p_raw_ids_t = torch.from_numpy(p_raw_ids).to(device=dev)
            p_raw_e = self.encoder.embedding(p_raw_ids_t).to(dtype=dt)
            c_pep = self.groove_chain_emb.weight[2].to(dtype=dt)
            if is_equiv and self.q0_pep_local_conv is not None:
                # Strictly translation-equivariant peptide states (no absolute i/f_n/f_c!)
                p_loc = self.q0_raw_aa_proj(p_raw_e) * p_valid
                p_bank = (
                    p_loc
                    + F.gelu(self.q0_pep_local_conv(p_loc.transpose(1, 2)).transpose(1, 2))
                    + c_pep
                ) * p_valid
            else:
                p_bank = (
                    p_bank
                    + c_pep
                    + self.q0_raw_aa_proj(p_raw_e)
                    + 0.5 * _fourier_pos_embed(p_coords, d)
                ) * p_valid

            h_pair = torch.empty((n_pairs, max_p, d), device=dev, dtype=dt)
            pair_chunk = 256
            for s0 in range(0, n_pairs, pair_chunk):
                s1 = min(n_pairs, s0 + pair_chunk)
                hc = p_bank[s0:s1]
                pm_c = p_pad_mask[s0:s1]
                pv_c = (~pm_c).to(dtype=dt).unsqueeze(-1)
                al_c = pair_al_t[s0:s1]
                gg_c = g_grid.index_select(0, al_c)
                for blk_i, blk in enumerate(self.q0_grid_blocks):
                    hc = blk(hc, gg_c, pm_c, first_layer=(blk_i == 0))
                    if blk_i == 0:
                        ht = self.pep_conv_norm(hc).transpose(1, 2)
                        conv_h = torch.stack(
                            [F.gelu(c(ht)) for c in self.pep_ms_convs], dim=0
                        ).mean(dim=0)
                        hc = (hc + self.pep_conv_out(conv_h.transpose(1, 2))) * pv_c
                h_pair[s0:s1] = hc.to(dtype=dt)

        elif self.q0_arch in (
            "sliding_xattn",
            "sliding_softpocket",
            "sliding_softpocket_fixed",
            "sliding_bidirectional",
            "pairformer_monotone_dp",
            "pairformer_sinkhorn",
        ):
            assert self.q0_raw_aa_proj is not None
            is_pf_arch = self.q0_arch in ("pairformer_monotone_dp", "pairformer_sinkhorn")
            if surf_out is not None:
                g_grid_s = surf_out["g_bind"]
                g_aa_ids_s: torch.Tensor | None = (
                    surf_out["g_bind_aa_ids"]
                    if (self.config.direct_pocket_bilinear or is_pf_arch)
                    else None
                )
            else:
                assert self.q0_grid_slot_emb is not None
                g_grid_s = self._build_groove_grid(
                    unique_alleles,
                    enc_states,
                    c0,
                    c1,
                    device=dev,
                    dtype=dt,
                    top_drop_p=top_drop_p,
                    apply_g_norm=True,
                )
                if self.groove_cross_blocks is not None:
                    dist_pair_g: torch.Tensor | None = None
                    if self.config.groove_3d_contact_bias:
                        _g3d_cc = build_imgt_groove_3d_tensors(
                            g_grid_s.size(1),
                            tuple(self._imgt_grid_slots or ()),  # type: ignore[arg-type]
                            device=dev,
                            dtype=dt,
                        )
                        dist_pair_g = _g3d_cc["dist_pair"]
                    for gc_blk in self.groove_cross_blocks:
                        g_grid_s = gc_blk(g_grid_s, dist_pair=dist_pair_g)
                elif self.groove_cross_sa is not None and self.groove_cross_norm is not None:
                    if self.q0_arch == "sliding_xattn":
                        g_valid = (~g_pad_mask).to(dtype=dt).unsqueeze(-1)
                        g_bank = (g_bank + 0.5 * _fourier_pos_embed(g_pos, d)) * g_valid
                        gn = self.groove_cross_norm(g_bank)
                        g_sa, _ = self.groove_cross_sa(
                            gn, gn, gn, key_padding_mask=g_pad_mask, need_weights=False
                        )
                        g_bank = (g_bank + g_sa) * g_valid
                    else:
                        gn = self.groove_cross_norm(g_grid_s)
                        g_sa, _ = self.groove_cross_sa(gn, gn, gn, need_weights=False)
                        g_grid_s = g_grid_s + g_sa
                g_aa_ids_s = (
                    self._imgt_aa_ids_tensor(unique_alleles, device=dev)
                    if (
                        (self.config.direct_pocket_bilinear or is_pf_arch)
                        and self.groove_grid_mode in VALID_V8_IMGT_GRID_MODES
                    )
                    else None
                )

            if collated_binding is not None and collated_binding.pair_pep_raw_ids is not None:
                p_raw_ids_s_t = collated_binding.pair_pep_raw_ids
                if p_raw_ids_s_t.size(1) < max_p:
                    p_raw_ids_s_t = F.pad(p_raw_ids_s_t, (0, max_p - p_raw_ids_s_t.size(1)))
                elif p_raw_ids_s_t.size(1) > max_p:
                    p_raw_ids_s_t = p_raw_ids_s_t[:, :max_p]
            else:
                p_raw_ids = np.zeros((n_pairs, max_p), dtype=np.int64)
                for p_i, pair in enumerate(unique_pairs):
                    bp = np.frombuffer(pair[0].encode("ascii"), dtype=np.uint8)
                    p_raw_ids[p_i, : bp.size] = _AA_ASCII_LUT[bp]
                p_raw_ids_s_t = torch.from_numpy(p_raw_ids).to(device=dev)
            p_raw_e = self.encoder.embedding(p_raw_ids_s_t).to(dtype=dt)
            c_pep = self.groove_chain_emb.weight[2].to(dtype=dt)
            p_bank_s = (p_bank + self.q0_raw_aa_proj(p_raw_e) + c_pep) * p_valid
            beta_p = beta_u.index_select(0, pair_al_t)
            if is_pf_arch:
                assert self.q0_pairformer_head is not None
                sl_out = self.q0_pairformer_head(
                    [pair[0] for pair in unique_pairs],
                    p_bank_s,
                    g_ctx_u,
                    g_grid_s,
                    pair_al_t,
                    beta_p,
                    p_raw_ids=p_raw_ids_s_t if g_aa_ids_s is not None else None,
                    g_aa_ids=g_aa_ids_s,
                )
            else:
                assert self.q0_sliding_head is not None
                sl_out = self.q0_sliding_head(
                    [pair[0] for pair in unique_pairs],
                    p_bank_s,
                    g_ctx_u,
                    g_grid_s,
                    g_bank,
                    g_pad_mask,
                    pair_al_t,
                    beta_p,
                    p_raw_ids=p_raw_ids_s_t if g_aa_ids_s is not None else None,
                    g_aa_ids=g_aa_ids_s,
                    disable_inner_ckpt=disable_inner_ckpt,
                    compute_core_rel_recog=compute_core_rel_recog,
                )
            sl_geom = sl_out["geom"]
            pos_w_out = sl_out["pos_w"]
            if use_sliding_bkt and max_p > max_p_raw and isinstance(pos_w_out, torch.Tensor):
                pos_w_out = pos_w_out[:, :max_p_raw]
            out_sl: dict[str, Any] = {
                "z_bind": sl_out["z_bind"],
                "beta": beta_p,
                "pos_w": pos_w_out,
                "boltzmann_fe": sl_out["boltzmann_fe"],
                "reg_info": sl_out["reg_info"],
                "geom": sl_geom,
            }
            for opt_k in (
                "role_marginals",
                "contact_logits",
                "tcr_surface_w",
                "sinkhorn_plan",
                "reg_cand_log_kd",
                "reg_cand_valid",
                "reg_cand_feat",
                "expected_core_rel_slots",
                "expected_core_rel_cont",
            ):
                if opt_k in sl_out:
                    v_opt = sl_out[opt_k]
                    if (
                        use_sliding_bkt
                        and max_p > max_p_raw
                        and opt_k
                        in (
                            "role_marginals",
                            "tcr_surface_w",
                            "expected_core_rel_slots",
                            "expected_core_rel_cont",
                        )
                        and isinstance(v_opt, torch.Tensor)
                        and v_opt.size(1) == max_p
                    ):
                        v_opt = v_opt[:, :max_p_raw]
                    out_sl[opt_k] = v_opt
            if "open_n_u" in sl_geom and "open_c_u" in sl_geom:
                out_sl["pair_open_prob"] = (
                    (0.5 * (sl_geom["open_n_u"] + sl_geom["open_c_u"]))
                    .index_select(0, pair_al_t)
                    .to(dtype=dt)
                )
            return out_sl

        elif self.q0_arch == "joint_transformer":
            assert (
                self.q0_joint_blocks is not None
                and self.q0_cls_token is not None
                and self.q0_joint_norm is not None
                and self.q0_joint_fuse is not None
            )
            g_valid = (~g_pad_mask).to(dtype=dt).unsqueeze(-1)
            g_bank = (g_bank + 0.5 * _fourier_pos_embed(g_pos, d)) * g_valid
            c_pep = self.groove_chain_emb.weight[2].to(dtype=dt)
            p_bank = (p_bank + c_pep + 0.5 * _fourier_pos_embed(p_coords, d)) * p_valid

            cls_out = torch.empty((n_pairs, d), device=dev, dtype=dt)
            h_pair = torch.empty((n_pairs, max_p, d), device=dev, dtype=dt)
            pair_chunk = 128
            for s0 in range(0, n_pairs, pair_chunk):
                s1 = min(n_pairs, s0 + pair_chunk)
                bs_c = s1 - s0
                al_c = pair_al_t[s0:s1]
                cls_t = self.q0_cls_token.to(device=dev, dtype=dt).expand(bs_c, -1, -1)
                seq_c = torch.cat([cls_t, p_bank[s0:s1], g_bank.index_select(0, al_c)], dim=1)
                mask_c = torch.cat(
                    [
                        torch.zeros((bs_c, 1), device=dev, dtype=torch.bool),
                        p_pad_mask[s0:s1],
                        g_pad_mask.index_select(0, al_c),
                    ],
                    dim=1,
                )
                for blk in self.q0_joint_blocks:
                    seq_c = blk(seq_c, mask_c)
                seq_c = self.q0_joint_norm(seq_c)
                cls_out[s0:s1] = seq_c[:, 0].to(dtype=dt)
                h_pair[s0:s1] = (seq_c[:, 1 : 1 + max_p] * p_valid[s0:s1]).to(dtype=dt)

            assert self.pos_energy_head is not None
            beta_p = beta_u.index_select(0, pair_al_t)
            e_pos = self.pos_energy_head(h_pair).squeeze(-1)
            neg_scaled = (-beta_p.unsqueeze(1) * e_pos).masked_fill(p_pad_mask, -1e4)
            pos_w = F.softmax(neg_scaled.float(), dim=1).to(dtype=dt)
            e_pooled = torch.sum(pos_w.unsqueeze(-1) * h_pair, dim=1)
            z_bind = self.q0_joint_fuse(torch.cat([cls_out, e_pooled], dim=-1))
            return {"z_bind": z_bind, "beta": beta_p, "pos_w": pos_w}

        else:
            assert self.pocket_extractor is not None
            if (
                self.groove_cross_sa is not None
                and self.groove_cross_norm is not None
                and self.groove_cross_gate is not None
            ):
                g_sa, _ = self.groove_cross_sa(
                    g_bank, g_bank, g_bank, key_padding_mask=g_pad_mask, need_weights=False
                )
                g_valid = (~g_pad_mask).to(dtype=dt).unsqueeze(-1)
                g_bank = (
                    self.groove_cross_norm(g_bank + torch.tanh(self.groove_cross_gate) * g_sa)
                    * g_valid
                )

            m_pockets = self.pocket_extractor(g_bank, g_pad_mask, g_pos)
            m_v_u = self.mhc_contact_v(m_pockets)
            p_mod_u = 1.0 + torch.tanh(self.pep_groove_mod(g_ctx_u))
            p_bank = (p_bank + self.pep_pos_proj(p_coords)) * p_valid

            h_pair = torch.empty((n_pairs, max_p, d), device=dev, dtype=dt)
            pocket_pad_zero = torch.zeros((1, self.config.n_pockets), device=dev, dtype=torch.bool)
            inv_sqrt_r = 1.0 / math.sqrt(float(self.pep_contact_u.out_features))
            pair_chunk = 256

            for s0 in range(0, n_pairs, pair_chunk):
                s1 = min(n_pairs, s0 + pair_chunk)
                hc = p_bank[s0:s1]
                pm_c = p_pad_mask[s0:s1]
                pv_c = (~pm_c).to(dtype=dt).unsqueeze(-1)
                al_c = pair_al_t[s0:s1]
                pk_c = m_pockets.index_select(0, al_c)
                mv_c = m_v_u.index_select(0, al_c)
                mod_c = p_mod_u.index_select(0, al_c)
                kpm_c = pocket_pad_zero.expand(s1 - s0, -1)

                pu_c = self.pep_contact_u(hc * mod_c.unsqueeze(1))
                cmap = torch.bmm(pu_c, mv_c.transpose(1, 2)) * inv_sqrt_r
                p_attn = F.softmax(cmap.float(), dim=-1).to(dtype=dt)
                hc = (hc + self.contact_ctx_proj(torch.bmm(p_attn, pk_c))) * pv_c

                hc = self.pb_norm_1(hc + self.pb_xattn_1(hc, pk_c, kpm_c)) * pv_c
                fn1 = self.pb_ffn_norm_1(hc)
                hc = (
                    hc + self.pb_ffn_down_1(F.silu(self.pb_ffn_gate_1(fn1)) * self.pb_ffn_up_1(fn1))
                ) * pv_c

                sa, _ = self.pep_self_attn(hc, hc, hc, key_padding_mask=pm_c, need_weights=False)
                hc = self.pep_self_norm(hc + sa) * pv_c
                ht = hc.transpose(1, 2)
                conv_h = torch.stack([F.gelu(c(ht)) for c in self.pep_ms_convs], dim=0).mean(dim=0)
                hc = (hc + self.pep_conv_out(conv_h.transpose(1, 2))) * pv_c

                hc = self.pb_norm_2(hc + self.pb_xattn_2(hc, pk_c, kpm_c)) * pv_c
                fn2 = self.pb_ffn_norm_2(hc)
                hc = (
                    hc + self.pb_ffn_down_2(F.silu(self.pb_ffn_gate_2(fn2)) * self.pb_ffn_up_2(fn2))
                ) * pv_c
                h_pair[s0:s1] = hc.to(dtype=dt)

        beta_p = beta_u.index_select(0, pair_al_t)
        if self.q0_arch == "poly_grid_geom_attn" and self.q0_geom_attn is not None:
            assert g_grid_ref is not None
            g_aa_ids_g = (
                self._imgt_aa_ids_tensor(unique_alleles, device=dev)
                if self.config.direct_pocket_bilinear
                else None
            )
            ga_out = self.q0_geom_attn(
                h_pair,
                g_ctx_u,
                g_grid_ref,
                pair_al_t,
                p_pad_mask,
                lp_t,
                beta_p,
                p_raw_ids=p_raw_ids_t if g_aa_ids_g is not None else None,
                g_aa_ids=g_aa_ids_g,
            )
            ga_geom = ga_out["geom"]
            out_ga: dict[str, Any] = {
                "z_bind": ga_out["z_bind"],
                "beta": beta_p,
                "pos_w": ga_out["pos_w"],
                "boltzmann_fe": ga_out["boltzmann_fe"],
                "reg_info": ga_out["reg_info"],
                "geom": ga_geom,
            }
            if "open_n_u" in ga_geom and "open_c_u" in ga_geom:
                out_ga["pair_open_prob"] = (
                    (0.5 * (ga_geom["open_n_u"] + ga_geom["open_c_u"]))
                    .index_select(0, pair_al_t)
                    .to(dtype=dt)
                )
            return out_ga

        assert (
            self.pos_energy_head is not None
            and self.allele_pool_q is not None
            and self.bind_fuse is not None
        )
        e_pos = self.pos_energy_head(h_pair).squeeze(-1)
        neg_scaled = (-beta_p.unsqueeze(1) * e_pos).masked_fill(p_pad_mask, -1e4)
        pos_w = F.softmax(neg_scaled.float(), dim=1).to(dtype=dt)

        al_emb = g_ctx_u.index_select(0, pair_al_t)
        queries = self.allele_pool_q(al_emb).view(n_pairs, self.config.n_pool_queries, d)
        q_scores = torch.bmm(queries, h_pair.transpose(1, 2)) * (1.0 / math.sqrt(float(d)))
        q_scores = q_scores.masked_fill(p_pad_mask.unsqueeze(1), -1e4)
        q_attn = F.softmax(q_scores.float(), dim=-1).to(dtype=dt)
        q_pooled = torch.bmm(q_attn, h_pair).reshape(n_pairs, self.config.n_pool_queries * d)
        e_pooled = torch.sum(pos_w.unsqueeze(-1) * h_pair, dim=1)
        if self.q0_arch in ("pair_contact", "poly_grid", "poly_grid_equiv"):
            ar = torch.arange(n_pairs, device=dev)
            tg = (
                torch.sigmoid(self.groove_term_gate_mlp(al_emb)).to(dtype=dt)
                if self.groove_term_gate_mlp is not None
                else 1.0
            )
            h_n = h_pair[:, 0] * tg
            h_p2 = h_pair[ar, (lp_t - 1).clamp_max(1)] * tg
            h_pm1 = h_pair[ar, (lp_t - 2).clamp_min(0)] * tg
            h_c = h_pair[ar, lp_t - 1] * tg
            h_max = h_pair.masked_fill(p_pad_mask.unsqueeze(-1), -1e4).max(dim=1).values
            z_bind = self.bind_fuse(
                torch.cat([h_n, h_p2, h_pm1, h_c, h_max, e_pooled, q_pooled], dim=-1)
            )
        else:
            z_bind = self.bind_fuse(torch.cat([e_pooled, q_pooled], dim=-1))
        return {"z_bind": z_bind, "beta": beta_p, "pos_w": pos_w}

    def _encode_receptor_pair(
        self,
        r1: torch.Tensor | None,
        r2: torch.Tensor | None,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        t1 = (
            r1.to(device=device, dtype=dtype)
            if r1 is not None
            else self.missing_rec1.to(device=device, dtype=dtype)
        )
        t2 = (
            r2.to(device=device, dtype=dtype)
            if r2 is not None
            else self.missing_rec2.to(device=device, dtype=dtype)
        )
        flags = torch.tensor(
            [1.0 if r1 is not None else 0.0, 1.0 if r2 is not None else 0.0],
            device=device,
            dtype=dtype,
        )
        return self.rec_pair_proj(torch.cat([t1, t2, flags], dim=-1))

    def _resolve_row_coreceptor_vec(
        self,
        row: Observation,
        rec_vecs: Mapping[str, torch.Tensor],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Resolve ``row.context.coreceptor`` to a sequence-grounded vector (never a fake neg)."""
        eff_cr = row.context.coreceptor_override or row.context.coreceptor
        if eff_cr == "neither":
            return self.no_coreceptor.to(device=device, dtype=dtype)
        if eff_cr in ("CD8", "CD4"):
            row_sp = resolve_row_immune_species(row)
            try:
                rr = resolve_receptor(eff_cr, species=row_sp)
            except (KeyError, ValueError):
                rr = resolve_receptor(eff_cr)
            rv = rec_vecs.get(rr.name)
            if rv is None:
                rr = resolve_receptor(eff_cr)
                rv = rec_vecs.get(rr.name)
            if rv is not None:
                return rv.to(device=device, dtype=dtype)
        elif eff_cr == "both":
            row_sp = resolve_row_immune_species(row)
            vecs: list[torch.Tensor] = []
            for alias in ("CD8", "CD4"):
                try:
                    rr = resolve_receptor(alias, species=row_sp)
                except (KeyError, ValueError):
                    rr = resolve_receptor(alias)
                rv = rec_vecs.get(rr.name)
                if rv is None:
                    rr = resolve_receptor(alias)
                    rv = rec_vecs.get(rr.name)
                if rv is not None:
                    vecs.append(rv.to(device=device, dtype=dtype))
            if vecs:
                return torch.stack(vecs, dim=0).mean(dim=0)
        return self.unspecified_coreceptor.to(device=device, dtype=dtype)

    def forward_peptide_ms_batch(
        self,
        rows: Sequence[Observation],
        *,
        collated: Any | None = None,
    ) -> dict[str, Any]:
        """Ultra-fast MHC-free forward pass for large peptide-only MS sub-batches.

        Supports ``bulk_observation`` (non-MAPP lab protease digests), ``ms_response``,
        ``ms_quantity:retention_time``, and ``ms_quantity:ion_mobility`` without touching
        MHC groove alignment, binding heads, receptor encoders, or cellular context.
        Accepts an optional pre-collated ``CollatedV8Batch`` (built asynchronously on CPU);
        otherwise auto-collates once at entry so a single tensorized code path handles both.
        Matches ``forward_batch(rows, compute_receptors=False)`` numerically to ``<1e-5``.
        """
        dev = next(self.parameters()).device
        dt = next(self.parameters()).dtype
        if collated is None:
            if len(rows) == 0:
                z0 = torch.zeros((0,), device=dev, dtype=dt)
                return {"n": 0, "primary_mu": z0, "primary_log_var": z0, "ms_det_mu": z0}
            for row in rows:
                ep = row.endpoint
                if ep == "bulk_observation" or ep.startswith("bulk_quantity:"):
                    if is_mapp_proteasome_observation(row):
                        raise ValueError(
                            "forward_peptide_ms_batch expects laboratory bulk_observation, not MAPP"
                        )
                elif ep != "ms_response" and not ep.startswith("ms_quantity:"):
                    raise ValueError(f"Unsupported endpoint for forward_peptide_ms_batch: {ep!r}")
            from ..data.tensor_batch import collate_observations_to_v8_batch

            collated = collate_observations_to_v8_batch(
                rows,
                self,
                compute_receptors=False,
                surface_only=False,
                training=self.training,
                pin_memory=False,
            )
        coll_d = (
            collated.to(dev, non_blocking=True)
            if collated.junctions.tokens.device != dev
            else collated
        )
        rows = coll_d.rows
        n = len(rows)
        if n == 0:
            z0 = torch.zeros((0,), device=dev, dtype=dt)
            return {"n": 0, "primary_mu": z0, "primary_log_var": z0, "ms_det_mu": z0}

        _ms_p_names = ("unknown", "dda", "dia", "targeted")
        _ms_p_eps = tuple(
            f"ms_detectability_{p}" if p != "unknown" else "ms_detectability" for p in _ms_p_names
        )
        _ms_base_tbl = torch.stack(
            [self.output_types.embed_canonical(ep_n, device=dev, dtype=dt) for ep_n in _ms_p_eps],
            dim=0,
        )
        _ms_bias_tbl = torch.stack(
            [self.output_types.prior_bias(ep_n, device=dev, dtype=dt) for ep_n in _ms_p_eps],
            dim=0,
        )
        d = int(self.config.d_model)
        detach_fly_ms = bool(
            self.ms_adapter is not None
            and self.config.ms_encoder_mode == "shared_rope_adapter_detach_fly"
        )
        peps_ms_list = [r.peptide for r in rows]
        cg_fast = coll_d.groups
        assert cg_fast is not None
        enc_p_ms: dict[str, torch.Tensor] | None = None
        enc_s_ms: _PackedResidues | None = None
        if self.ms_adapter is not None or not bool(self.config.dedicated_ms_encoder):
            enc_p_ms, enc_s_ms = self._encode_all_collated(coll_d.seqs)
        if detach_fly_ms:
            peptide_ms_fly_state = self._encode_ms_peptides_collated(
                coll_d.seqs, peps_ms_list, enc_p_ms, enc_states=enc_s_ms, detach_stem=True
            )
            phys_ms_idx = list(cg_fast.ms_ion_mobility_rows) + [
                r_i
                for r_i, ep_c in cg_fast.ms_quantity_rows
                if ep_c in ("ms_retention_time", "ms_ion_mobility")
            ]
            if phys_ms_idx:
                phys_t = torch.tensor(phys_ms_idx, dtype=torch.long, device=dev)
                phys_st = self._encode_ms_peptides_from_states(
                    [peps_ms_list[i] for i in phys_ms_idx], enc_s_ms, detach_stem=False
                )
                peptide_ms_state = peptide_ms_fly_state.index_copy(0, phys_t, phys_st)
            else:
                peptide_ms_state = peptide_ms_fly_state
        else:
            peptide_ms_state = self._encode_ms_peptides_collated(
                coll_d.seqs, peps_ms_list, enc_p_ms, enc_states=enc_s_ms, detach_stem=False
            )
            peptide_ms_fly_state = peptide_ms_state

        ms_p_idx_t = coll_d.assays.row_ms_paradigm_ids
        e_ms_base_rows = _ms_base_tbl.index_select(0, ms_p_idx_t)
        b_ms_base_rows = _ms_bias_tbl.index_select(0, ms_p_idx_t)
        e_ms_mod = self.output_types.embed_ms_assays_collated(
            coll_d.assays.ms_assay_uniq_keys,
            coll_d.assays.row_ms_assay_ids,
            device=dev,
            dtype=dt,
        )
        if coll_d.assays.ms_cont_idx is not None and coll_d.assays.ms_cont_feats is not None:
            ms_c_sub = self.output_types.continuous_mod.forward_tensor(
                coll_d.assays.ms_cont_feats.to(dtype=dt)
            )
            e_ms_mod = e_ms_mod.index_add(
                0, coll_d.assays.ms_cont_idx, ms_c_sub.to(dtype=e_ms_mod.dtype)
            )
        if (
            coll_d.assays.ms_charge_nz_idx is not None
            and coll_d.assays.ms_charge_nz_feats is not None
        ):
            chg_h = self.output_types.charge_mod(coll_d.assays.ms_charge_nz_feats.to(dtype=dt)).to(
                dtype=dt
            )
            e_ms_charge = torch.zeros((n, d), device=dev, dtype=dt).index_copy(
                0, coll_d.assays.ms_charge_nz_idx, chg_h
            )
        else:
            e_ms_charge = torch.zeros((n, d), device=dev, dtype=dt)

        ms_flyability_logit, ms_flyability_logvar = self._score_ms_flyability(
            peptide_ms_fly_state,
            e_ms_base_rows,
            b_ms_base_rows,
            e_ms_mod,
            e_ms_charge,
            peps_ms_list,
            coll_d.assays.ms_assay_uniq_keys,
            coll_d.assays.row_ms_assay_ids,
            device=dev,
            dtype=dt,
        )

        ms_resp_rows = list(cg_fast.ms_flyability_rows)
        bulk_rows_i = (
            list(cg_fast.lab_bulk_rows)
            if self.lab_digestion_head is not None
            else list(cg_fast.endog_bulk_rows)
        )
        im_rows_i = list(cg_fast.ms_ion_mobility_rows)
        ms_qty_rows = list(cg_fast.ms_quantity_rows)

        idx_chunks: list[list[int]] = []
        mu_chunks: list[torch.Tensor] = []
        lv_chunks: list[torch.Tensor] = []

        if ms_resp_rows:
            assert cg_fast.ms_flyability_t is not None
            idx_chunks.append(ms_resp_rows)
            mu_chunks.append(ms_flyability_logit.index_select(0, cg_fast.ms_flyability_t))
            lv_chunks.append(ms_flyability_logvar.index_select(0, cg_fast.ms_flyability_t))

        if bulk_rows_i:
            ii = (
                cg_fast.lab_bulk_t
                if (self.lab_digestion_head is not None and cg_fast.lab_bulk_t is not None)
                else cg_fast.endog_bulk_t
            )
            assert ii is not None
            if self.lab_digestion_head is not None:
                assert coll_d.junctions.lab_digestion is not None
                dig_mu, dig_lv = self.lab_digestion_head.forward_tensors(
                    coll_d.junctions.lab_digestion, dtype=dt
                )
            else:
                if enc_p_ms is None:
                    enc_p_ms, _ = self._encode_all_collated(coll_d.seqs)
                z_junc = self._encode_processing_junctions_collated(
                    coll_d.junctions, n, device=dev, dtype=dt
                ).index_select(0, ii)
                z_ctx_b = self.ctx_encoder.forward_collated(
                    coll_d.bio_ctx, enc_p_ms, device=dev, dtype=dt
                ).index_select(0, ii)
                z_proc_b = self.proc_ctx_mod(z_junc, z_ctx_b)
                def_ez = self.default_enzyme_vec.to(device=dev, dtype=dt)
                uniq_ez_vecs = [
                    (
                        ev.to(device=dev, dtype=dt)
                        if (
                            ev := self.ctx_encoder._pool_protein_chunks(
                                resolve_enzyme_sequences(eff_enz), enc_p_ms
                            )
                        )
                        is not None
                        else def_ez
                    )
                    for eff_enz in coll_d.assays.unique_enzymes
                ]
                z_ez_b = torch.stack(uniq_ez_vecs, dim=0).index_select(
                    0, coll_d.assays.row_enz_ids.index_select(0, ii)
                )
                z_pe = self.proc_enzyme_node(z_proc_b, z_ez_b)
                e_clv = self.output_types.embed_canonical(
                    "processing_cleavage", device=dev, dtype=dt
                )
                b_clv = self.output_types.prior_bias("processing_cleavage", device=dev, dtype=dt)
                dig_mu, dig_lv = self.readout(
                    z_pe,
                    e_clv.unsqueeze(0).expand(len(bulk_rows_i), -1),
                    prior_bias=b_clv.unsqueeze(0).expand(len(bulk_rows_i)),
                )
            idx_chunks.append(bulk_rows_i)
            mu_chunks.append(dig_mu + ms_flyability_logit.index_select(0, ii))
            lv_chunks.append(0.5 * (dig_lv + ms_flyability_logvar.index_select(0, ii)))

        if im_rows_i:
            assert self.im_phys_head is not None
            assert cg_fast.ms_ion_mobility_t is not None
            assert coll_d.assays.im_phys_feats is not None
            ii = cg_fast.ms_ion_mobility_t
            im_mu, im_lv = self.im_phys_head(
                peptide_ms_state.index_select(0, ii),
                coll_d.assays.im_phys_feats.to(dtype=dt),
                e_ms_mod.index_select(0, ii),
            )
            idx_chunks.append(im_rows_i)
            mu_chunks.append(im_mu)
            lv_chunks.append(im_lv)

        if ms_qty_rows:
            if detach_fly_ms:
                phys_sub = [
                    x for x in ms_qty_rows if x[1] in ("ms_retention_time", "ms_ion_mobility")
                ]
                fly_sub = [
                    x for x in ms_qty_rows if x[1] not in ("ms_retention_time", "ms_ion_mobility")
                ]
                for sub_rows, src_ms in (
                    (phys_sub, peptide_ms_state),
                    (fly_sub, peptide_ms_fly_state),
                ):
                    if not sub_rows:
                        continue
                    s_ids = [x[0] for x in sub_rows]
                    ii_s = torch.tensor(s_ids, dtype=torch.long, device=dev)
                    mq_mu, mq_lv = self._readout_ms_head(
                        src_ms.index_select(0, ii_s),
                        [ep_c for _, ep_c in sub_rows],
                        e_ms_mod.index_select(0, ii_s),
                        e_ms_charge.index_select(0, ii_s),
                    )
                    idx_chunks.append(s_ids)
                    mu_chunks.append(mq_mu)
                    lv_chunks.append(mq_lv)
            else:
                assert cg_fast.ms_quantity_t is not None
                r_ids = [x[0] for x in ms_qty_rows]
                ii = cg_fast.ms_quantity_t
                mq_mu, mq_lv = self._readout_ms_head(
                    peptide_ms_state.index_select(0, ii),
                    [ep_c for _, ep_c in ms_qty_rows],
                    e_ms_mod.index_select(0, ii),
                    e_ms_charge.index_select(0, ii),
                )
                idx_chunks.append(r_ids)
                mu_chunks.append(mq_mu)
                lv_chunks.append(mq_lv)

        all_idx = [i for grp in idx_chunks for i in grp]
        all_mu = torch.cat(mu_chunks, dim=0).to(dtype=dt)
        all_lv = torch.cat(lv_chunks, dim=0).to(dtype=dt)
        inv_perm = torch.empty((n,), dtype=torch.long, device=dev)
        inv_perm[torch.tensor(all_idx, dtype=torch.long, device=dev)] = torch.arange(n, device=dev)
        return {
            "n": n,
            "primary_mu": all_mu.index_select(0, inv_perm),
            "primary_log_var": all_lv.index_select(0, inv_perm),
            "ms_det_mu": ms_flyability_logit,
        }

    def forward_collated(
        self,
        collated: Any,
        *,
        return_shared_bank_cache: bool = False,
        return_aux_cache: bool = False,
        compute_tcell_candidates: bool = True,
    ) -> dict[str, Any]:
        """Execute ``forward_batch`` directly from a pre-collated ``CollatedV8Batch``."""
        dev = next(self.parameters()).device
        coll_dev = collated.to(dev, non_blocking=True)
        return self.forward_batch(
            coll_dev.rows,
            compute_receptors=bool(coll_dev.compute_receptors),
            compute_tcell_candidates=bool(compute_tcell_candidates),
            surface_only=bool(coll_dev.surface_only),
            collated=coll_dev,
            return_shared_bank_cache=return_shared_bank_cache,
            return_aux_cache=return_aux_cache,
        )

    def forward_batch(
        self,
        rows: Sequence[Observation],
        *,
        receptors: Sequence[str | ReceptorInput] = STANDARD_RECEPTOR_BUNDLE,
        compute_receptors: bool = True,
        compute_tcell_candidates: bool = True,
        surface_only: bool = False,
        collated: Any | None = None,
        return_shared_bank_cache: bool = False,
        return_aux_cache: bool = False,
    ) -> dict[str, Any]:
        """Single-pass vectorized causal latent DAG returning dense latents & ``(mu, log_var)``.

        When ``surface_only=True`` (used by ``select_hard_decoys`` under ``inference_mode``),
        skips Q4 dedicated MS encoding, Q5 receptors/TCRs, and all primary readouts and
        returns only ``row_log_n_surface`` / ``row_pres_mu`` (bit-identical to full forward).
        When ``collated`` (a ``CollatedV8Batch`` built on the background CPU prefetch thread)
        is supplied, consumes pre-tokenized/pre-aligned tensors directly with exact parity.
        """
        self._last_locus_prior_reg = None
        n = len(rows)
        dev = next(self.parameters()).device
        dt = next(self.parameters()).dtype
        d = self.config.d_model
        if n == 0:
            z0 = torch.zeros((0,), device=dev, dtype=dt)
            if surface_only:
                return {"n": 0, "row_log_n_surface": z0, "row_pres_mu": z0}
            return {"n": 0, "primary_mu": z0, "primary_log_var": z0}

        if collated is None:
            from ..data.tensor_batch import collate_observations_to_v8_batch

            collated = collate_observations_to_v8_batch(
                rows,
                self,
                receptors=receptors,
                compute_receptors=compute_receptors,
                surface_only=surface_only,
                training=self.training,
                pin_memory=False,
            )
        if collated.junctions.tokens.device != dev:
            collated = collated.to(dev, non_blocking=True)
        resolved_recs: list[ReceptorInput] = list(collated.resolved_recs)
        dock_rec_names: set[str] = set(collated.dock_rec_names)
        enc_pooled, enc_states = self._encode_all_collated(collated.seqs)

        # Encode all resolved immune receptors (CD8/CD4/NK) once for docking & Q5 recognition
        rec_vecs: dict[str, torch.Tensor] = {}
        if not surface_only:
            for rec in resolved_recs:
                r1_e = enc_pooled[rec.chain1] if rec.chain1 else None
                r2_e = enc_pooled[rec.chain2] if rec.chain2 else None
                rec_vecs[rec.name] = self._encode_receptor_pair(r1_e, r2_e, device=dev, dtype=dt)
            row_cr_vecs = [
                self._resolve_row_coreceptor_vec(r, rec_vecs, device=dev, dtype=dt) for r in rows
            ]
        else:
            row_cr_vecs = []

        # Stage 2: Antigen Processing (multi-junction flanks) + cellular state (exact 0 at WT)
        cytosolic_junction_state = self._encode_processing_junctions_collated(
            collated.junctions, n, device=dev, dtype=dt
        )
        cellular_state = self.ctx_encoder.forward_collated(
            collated.bio_ctx, enc_pooled, device=dev, dtype=dt
        )
        n_boundary_junction_state = self._last_z_proc_n
        c_boundary_junction_state = self._last_z_proc_c
        endolysosomal_junction_state = self._last_z_proc_endo
        cytosolic_processing_state = self.proc_ctx_mod(cytosolic_junction_state, cellular_state)
        n_boundary_processing_state = self.proc_ctx_mod(n_boundary_junction_state, cellular_state)
        c_boundary_processing_state = self.proc_ctx_mod(c_boundary_junction_state, cellular_state)
        endolysosomal_processing_state = (
            self.proc_endo_ctx_mod(endolysosomal_junction_state, cellular_state)
            if (endolysosomal_junction_state is not None and self.proc_endo_ctx_mod is not None)
            else None
        )

        # Enzyme-conditioned processing readout (deduplicated per unique enzyme + batched cont!)
        e_proc_cleave = self.output_types.embed_canonical(
            "processing_cleavage", device=dev, dtype=dt
        )
        e_proc_trans = self.output_types.embed_canonical(
            "processing_transport", device=dev, dtype=dt
        )
        e_tap_ic50 = self.output_types.embed_canonical("tap_ic50", device=dev, dtype=dt)
        b_proc_cleave = self.output_types.prior_bias("processing_cleavage", device=dev, dtype=dt)
        b_proc_trans = self.output_types.prior_bias("processing_transport", device=dev, dtype=dt)
        b_tap_ic50 = self.output_types.prior_bias("tap_ic50", device=dev, dtype=dt)
        e_proc_cleave_n = self.output_types.embed_canonical(
            "processing_cleavage_n", device=dev, dtype=dt
        )
        e_proc_cleave_c = self.output_types.embed_canonical(
            "processing_cleavage_c", device=dev, dtype=dt
        )
        def_enz = self.default_enzyme_vec.to(device=dev, dtype=dt)
        uniq_enz_vecs = [
            (
                ev.to(device=dev, dtype=dt)
                if (
                    ev := self.ctx_encoder._pool_protein_chunks(
                        resolve_enzyme_sequences(eff_enz), enc_pooled
                    )
                )
                is not None
                else def_enz
            )
            for eff_enz in collated.assays.unique_enzymes
        ]
        z_enzyme = torch.stack(uniq_enz_vecs, dim=0).index_select(0, collated.assays.row_enz_ids)
        if (
            endolysosomal_processing_state is not None
            and collated.junctions.row_is_endo_proc is not None
        ):
            proc_state_for_readout = torch.where(
                collated.junctions.row_is_endo_proc.unsqueeze(-1),
                endolysosomal_processing_state,
                cytosolic_processing_state,
            )
        else:
            proc_state_for_readout = cytosolic_processing_state
        proc_head_idx = collated.assays.row_proc_head_ids
        z_proc_enz = self.proc_enzyme_node(proc_state_for_readout, z_enzyme)
        z_proc_n_enz = self.proc_enzyme_node(n_boundary_processing_state, z_enzyme)
        z_proc_c_enz = self.proc_enzyme_node(c_boundary_processing_state, z_enzyme)
        proc_head_tbl = torch.stack([e_proc_cleave, e_proc_trans, e_tap_ic50], dim=0)
        proc_bias_tbl = torch.stack([b_proc_cleave, b_proc_trans, b_tap_ic50], dim=0)
        e_proc_canon_t = proc_head_tbl.index_select(0, proc_head_idx)
        b_proc_canon_t = proc_bias_tbl.index_select(0, proc_head_idx)
        processing_canon_logit, processing_canon_logvar = self.readout(
            z_proc_enz, e_proc_canon_t, prior_bias=b_proc_canon_t
        )
        e_cn_t = e_proc_cleave_n.unsqueeze(0).expand(n, -1)
        e_cc_t = e_proc_cleave_c.unsqueeze(0).expand(n, -1)
        n_term_cleavage_logit, n_term_cleavage_logvar = self.readout(z_proc_n_enz, e_cn_t)
        c_term_cleavage_logit, c_term_cleavage_logvar = self.readout(z_proc_c_enz, e_cc_t)
        if (
            (not surface_only)
            and collated.assays.q1_cont_idx is not None
            and collated.assays.q1_cont_feats is not None
        ):
            q1_c_sub = self.output_types.continuous_mod.forward_tensor(
                collated.assays.q1_cont_feats.to(dtype=dt)
            ).to(dtype=dt)
            q1_mod_all = torch.zeros((n, d), device=dev, dtype=dt).index_copy(
                0, collated.assays.q1_cont_idx, q1_c_sub
            )
            processing_logit, processing_logvar = self.readout(
                z_proc_enz,
                e_proc_canon_t,
                q1_mod_all,
                mod_bound=1.0,
                prior_bias=b_proc_canon_t,
            )
        else:
            processing_logit, processing_logvar = processing_canon_logit, processing_canon_logvar

        # Optional Mechanistic Class-I ERAP1/ERAP2 (+ IRAP) sequential trimming module (#280)
        erap_row_kinetics: dict[str, torch.Tensor] | None = None
        if self.erap_kinetics is not None:
            erap_in = collated.erap_arrays if collated.erap_arrays is not None else rows
            erap_row_kinetics = self.erap_kinetics.compute_row_kinetics(
                erap_in, device=dev, dtype=dt
            )
            cf_f = erap_row_kinetics["is_cell_free_erap"].to(dtype=dt)
            cf_delta = cf_f * erap_row_kinetics["cell_free_logit"]
            processing_canon_logit = processing_canon_logit + cf_delta
            processing_logit = processing_logit + cf_delta
            n_term_cleavage_logit = n_term_cleavage_logit + cf_delta

        # Stage 4a: Strictly MHC-free peptide mass-spec flyability latent (skipped on surface_only)
        e_ms_base_rows: torch.Tensor | None = None
        b_ms_base_rows: torch.Tensor | None = None
        detach_fly_ms = bool(
            self.ms_adapter is not None
            and self.config.ms_encoder_mode == "shared_rope_adapter_detach_fly"
        )
        if surface_only:
            peptide_ms_state = torch.empty((0, d), device=dev, dtype=dt)
            peptide_ms_fly_state = peptide_ms_state
            e_ms_mod = torch.empty((0, d), device=dev, dtype=dt)
            e_ms_charge = torch.empty((0, d), device=dev, dtype=dt)
            ms_flyability_logit = torch.zeros((n,), device=dev, dtype=dt)
            ms_flyability_logvar = torch.zeros((n,), device=dev, dtype=dt)
        else:
            _ms_p_names = ("unknown", "dda", "dia", "targeted")
            _ms_p_eps = tuple(
                f"ms_detectability_{p}" if p != "unknown" else "ms_detectability"
                for p in _ms_p_names
            )
            _ms_base_tbl = torch.stack(
                [
                    self.output_types.embed_canonical(ep_n, device=dev, dtype=dt)
                    for ep_n in _ms_p_eps
                ],
                dim=0,
            )
            _ms_bias_tbl = torch.stack(
                [self.output_types.prior_bias(ep_n, device=dev, dtype=dt) for ep_n in _ms_p_eps],
                dim=0,
            )
            peps_all_ms = [r.peptide for r in rows]
            if detach_fly_ms:
                peptide_ms_fly_state = self._encode_ms_peptides_collated(
                    collated.seqs,
                    peps_all_ms,
                    enc_pooled,
                    enc_states=enc_states,
                    detach_stem=True,
                )
                # Only RT / IM rows carry live stem grads into shared encoder (~0.5% of main
                # batch) -> avoid a redundant second full-batch ms_adapter forward/backward!
                cg_ms = collated.groups
                assert cg_ms is not None
                phys_ms_idx = list(cg_ms.ms_ion_mobility_rows) + [
                    r_i
                    for r_i, ep_c in cg_ms.ms_quantity_rows
                    if ep_c in ("ms_retention_time", "ms_ion_mobility")
                ]
                if phys_ms_idx:
                    phys_t = torch.tensor(phys_ms_idx, dtype=torch.long, device=dev)
                    phys_st = self._encode_ms_peptides_from_states(
                        [peps_all_ms[i] for i in phys_ms_idx],
                        enc_states,
                        detach_stem=False,
                    )
                    peptide_ms_state = peptide_ms_fly_state.index_copy(0, phys_t, phys_st)
                else:
                    peptide_ms_state = peptide_ms_fly_state
            else:
                peptide_ms_state = self._encode_ms_peptides_collated(
                    collated.seqs,
                    peps_all_ms,
                    enc_pooled,
                    enc_states=enc_states,
                    detach_stem=False,
                )
                peptide_ms_fly_state = peptide_ms_state
            ms_p_idx_t = collated.assays.row_ms_paradigm_ids
            e_ms_base_rows = _ms_base_tbl.index_select(0, ms_p_idx_t)
            b_ms_base_rows = _ms_bias_tbl.index_select(0, ms_p_idx_t)
            e_ms_mod = self.output_types.embed_ms_assays_collated(
                collated.assays.ms_assay_uniq_keys,
                collated.assays.row_ms_assay_ids,
                device=dev,
                dtype=dt,
            )
            if (
                collated.assays.ms_cont_idx is not None
                and collated.assays.ms_cont_feats is not None
            ):
                ms_c_sub = self.output_types.continuous_mod.forward_tensor(
                    collated.assays.ms_cont_feats.to(dtype=dt)
                )
                e_ms_mod = e_ms_mod.index_add(
                    0, collated.assays.ms_cont_idx, ms_c_sub.to(dtype=e_ms_mod.dtype)
                )
            if (
                collated.assays.ms_charge_nz_idx is not None
                and collated.assays.ms_charge_nz_feats is not None
            ):
                chg_h = self.output_types.charge_mod(
                    collated.assays.ms_charge_nz_feats.to(dtype=dt)
                ).to(dtype=dt)
                e_ms_charge = torch.zeros((n, d), device=dev, dtype=dt).index_copy(
                    0, collated.assays.ms_charge_nz_idx, chg_h
                )
            else:
                e_ms_charge = torch.zeros((n, d), device=dev, dtype=dt)
            ms_flyability_logit, ms_flyability_logvar = self._score_ms_flyability(
                peptide_ms_fly_state,
                e_ms_base_rows,
                b_ms_base_rows,
                e_ms_mod,
                e_ms_charge,
                peps_all_ms,
                collated.assays.ms_assay_uniq_keys,
                collated.assays.row_ms_assay_ids,
                device=dev,
                dtype=dt,
            )

        # Deduplicate (pep, g1, g2, same_chain) and 4D MHC candidates across all rows
        unique_pairs = list(collated.binding.unique_pairs)
        unique_mhc4d = list(collated.binding.unique_mhc4d)
        cand_row_ids = list(collated.binding.cand_row_ids_list)
        cand_pair_ids = list(collated.binding.cand_pair_ids_list)
        cand_mhc4d_ids = list(collated.binding.cand_mhc4d_ids_list)
        row_cand_spans = list(collated.binding.row_cand_spans)
        n_cands = int(collated.binding.n_cands)
        surface_presentation_logit = torch.zeros((n,), device=dev, dtype=dt)
        surface_presentation_phys_logit = torch.zeros((n,), device=dev, dtype=dt)
        surface_presentation_logvar = torch.zeros((n,), device=dev, dtype=dt)
        c_delta_wt_out: torch.Tensor | None = None
        elution_detection_logit = ms_flyability_logit.to(dtype=dt).clone()
        elution_detection_logvar = ms_flyability_logvar.to(dtype=dt).clone()
        row_best_q0 = [-1] * n
        row_best_sf = [-1] * n

        binding_outputs: dict[str, torch.Tensor] | None = None
        mhc_ectodomain_state: torch.Tensor | None = None
        mhc_recognition_state: torch.Tensor | None = None
        rim_bank_u: torch.Tensor | None = None
        rim_pad_u: torch.Tensor | None = None
        surface_presentation_state: torch.Tensor | None = None
        c_pres_mu: torch.Tensor | None = None
        c_pres_locus_bias: torch.Tensor | None = None
        c_pres_phys: torch.Tensor | None = None
        c_pres_weights: torch.Tensor | None = None
        c_obs_mu: torch.Tensor | None = None
        erap_kd_center_out: torch.Tensor | None = None
        row_thermal_temp_c: torch.Tensor | None = None
        row_thermal_log_survival: torch.Tensor | None = None
        dock_unique: dict[str, torch.Tensor] = {}

        if n_cands > 0:
            row_thermal_temp_c = collated.assays.row_thermal_temp_c
            cand_row_t = collated.binding.cand_row_t
            cand_pair_t = collated.binding.cand_pair_t
            cand_m4_t = collated.binding.cand_m4_t
            assert (
                cand_row_t is not None
                and cand_pair_t is not None
                and cand_m4_t is not None
                and collated.binding.cand_is_endog is not None
            )

            # Stage 1: Intrinsic pMHC binding latent pmhc_binding_state [U_pair, d]
            binding_outputs = self._encode_binding_pairs(
                unique_pairs,
                enc_pooled,
                enc_states,
                collated_binding=collated.binding,
            )
            pmhc_binding_state_u = binding_outputs["z_bind"]
            kd_u_mu, kd_u_lv = self.canonical_kd_from_q0(binding_outputs)
            binding_outputs["log10_kd"] = kd_u_mu
            binding_outputs["log10_kd_logvar"] = kd_u_lv
            cal_reg = self._calibrate_register_kds(binding_outputs, kd_u_mu)
            if cal_reg is not None:
                binding_outputs["reg_cand_log_kd_cal"] = cal_reg[0]
            if (
                not surface_only
                and compute_receptors
                and self.tcr_core_surf_proj is not None
                and isinstance(binding_outputs.get("expected_core_rel_slots"), torch.Tensor)
            ):
                binding_outputs["z_tcr_pep_surf"] = self._encode_core_rel_tcr_surface(
                    [p[0] for p in unique_pairs],
                    enc_states,
                    binding_outputs["expected_core_rel_slots"],
                    device=dev,
                    dtype=dt,
                )
            elif (
                not surface_only
                and compute_receptors
                and self.config.recog_peptide_tcr_surface
                and isinstance(binding_outputs.get("pos_w"), torch.Tensor)
            ):
                tcr_w_in = (
                    binding_outputs["tcr_surface_w"]
                    if isinstance(binding_outputs.get("tcr_surface_w"), torch.Tensor)
                    else binding_outputs["pos_w"]
                )
                binding_outputs["z_tcr_pep_surf"] = self._encode_recog_peptide_tcr_surface(
                    [p[0] for p in unique_pairs],
                    tcr_w_in,
                    device=dev,
                    dtype=dt,
                )
            if not surface_only:
                e_hl = self.output_types.embed_canonical("half_life", device=dev, dtype=dt)
                b_hl = self.output_types.prior_bias("half_life", device=dev, dtype=dt)
                hl_u_mu, hl_u_lv = self.readout(
                    pmhc_binding_state_u,
                    e_hl.unsqueeze(0).expand(pmhc_binding_state_u.size(0), -1),
                    prior_bias=b_hl,
                )
                hl_u_mu = self._apply_thermodynamic_half_life(
                    hl_u_mu,
                    pmhc_binding_state_u,
                    b_hl,
                    kd_canon_mu=kd_u_mu,
                    open_prob=binding_outputs.get("pair_open_prob"),
                )
                binding_outputs["log10_half_life"] = hl_u_mu
                binding_outputs["log10_half_life_logvar"] = hl_u_lv

            # 4-domain MHC ectodomain summary mhc_ectodomain_state [U_mhc, d] (+ groove_surface rim)
            mhc_ectodomain_state, mhc_surf_u = self._build_mhc_ectodomain_state(
                unique_mhc4d,
                enc_pooled,
                mhc4d_surf_aa_ids=collated.binding.mhc4d_surf_aa_ids,
                mhc4d_surf_ins=collated.binding.mhc4d_surf_ins,
                device=dev,
                dtype=dt,
            )

            # Stage 3: Unified candidate presentation + multi-allele bag aggregation & thermal melt
            q1_endo_canon_mu: torch.Tensor | None = None
            if (
                self.config.openness_gated_pres_ctx
                and endolysosomal_processing_state is not None
                and isinstance(binding_outputs.get("pair_open_prob"), torch.Tensor)
            ):
                z_pe_all = self.proc_enzyme_node(endolysosomal_processing_state, z_enzyme)
                q1_endo_canon_mu, _ = self.readout(
                    z_pe_all, e_proc_canon_t, prior_bias=b_proc_canon_t
                )
            e_pres = self.output_types.embed_canonical("surface_presentation", device=dev, dtype=dt)
            pair_op = binding_outputs.get("pair_open_prob")
            pair_op_det = (
                pair_op.detach().to(dtype=dt) if isinstance(pair_op, torch.Tensor) else None
            )
            s3 = self._score_stage3_candidates(
                sl_pair=cand_pair_t,
                sl_ctx=cand_row_t,
                sl_m4=cand_m4_t,
                z_bind_u=pmhc_binding_state_u,
                z_proc_cyto=cytosolic_processing_state,
                z_proc_endo=endolysosomal_processing_state,
                mhc_ecto_u=mhc_ectodomain_state,
                z_ctx=cellular_state,
                kd_u_mu=kd_u_mu,
                q1_cyto=processing_canon_logit,
                q1_endo=q1_endo_canon_mu,
                c_endog=collated.binding.cand_is_endog.to(dtype=dt),
                pair_op_det=pair_op_det,
                e_pres=e_pres,
                reg_kd_u=cal_reg[0] if cal_reg is not None else None,
                reg_val_u=cal_reg[1] if cal_reg is not None else None,
                reg_feat_u=cal_reg[2] if cal_reg is not None else None,
                erap_row_kinetics=erap_row_kinetics,
                erap_cand_t=cand_row_t,
                dtype=dt,
            )
            surface_presentation_state = s3["surface_presentation_state"]
            c_pres_lv = s3["c_pres_lv"]
            c_delta_wt_out = s3["c_delta_wt"]
            erap_kd_center_out = s3["kd_center"]

            bag_out = self._aggregate_stage3_bags(
                c_pres_spec=s3["c_pres_spec"],
                c_pres_phys_spec=s3["c_pres_phys"],
                cand_bag_t=cand_row_t,
                cand_pair_t=cand_pair_t,
                cand_m4_t=cand_m4_t,
                n_bags=n,
                mhc_ectodomain_state=mhc_ectodomain_state,
                binding_outputs=binding_outputs,
                row_thermal_temp_c=row_thermal_temp_c,
                record_locus_reg=True,
                dtype=dt,
            )
            bag_cnt = bag_out["bag_cnt"]
            bag_p = bag_out["bag_p"]
            w_p = bag_out["w_p"]
            c_pres_mu = bag_out["c_pres_mu"]
            c_pres_phys = bag_out["c_pres_phys"]
            c_pres_agg = bag_out["c_pres_agg"]
            c_pres_locus_bias = bag_out["c_pres_locus_bias"]
            c_thermal_log_surv = bag_out["c_thermal_log_surv"]
            row_thermal_log_survival = bag_out["row_thermal_log_survival"]
            bag_pp = bag_out["bag_pp"]
            assert (
                bag_cnt is not None
                and bag_p is not None
                and w_p is not None
                and c_pres_mu is not None
                and c_pres_agg is not None
            )

            # Stage 4b: Exact additive MS log-odds factorization (100% elution grads -> pres!)
            c_ms_mu = ms_flyability_logit.index_select(0, cand_row_t)
            c_obs_mu = c_pres_mu + c_ms_mu
            c_pres_weights = w_p.to(dtype=dt)
            surface_presentation_logit = torch.where(
                bag_cnt > 0.5, bag_p.to(dtype=dt), surface_presentation_logit
            )
            if surface_only:
                return {
                    "n": n,
                    "row_log_n_surface": surface_presentation_logit,
                    "row_pres_mu": surface_presentation_logit,
                    "c_pres_mu": c_pres_mu,
                    "c_pres_locus_bias": c_pres_locus_bias,
                    "c_pres_weights": c_pres_weights,
                    "row_cand_spans": row_cand_spans,
                    "row_thermal_log_survival": row_thermal_log_survival,
                }
            assert bag_pp is not None
            surface_presentation_phys_logit = torch.where(
                bag_cnt > 0.5, bag_pp.to(dtype=dt), surface_presentation_phys_logit
            )
            surface_presentation_logvar = torch.zeros((n,), device=dev, dtype=dt).index_add_(
                0, cand_row_t, (w_p * c_pres_lv).to(dtype=dt)
            )
            # Post-IP MS detection happens ONCE on the pooled eluted peptides:
            # ElutionLogit = PresBagLogit + MSDetectabilityLogit (exact for logsumexp,
            # logmeanexp, and noisy_or alike, with zero redundant segment reduction!).
            elution_detection_logit = torch.where(
                bag_cnt > 0.5,
                (surface_presentation_logit + ms_flyability_logit).to(dtype=dt),
                elution_detection_logit,
            )
            elution_detection_logvar = torch.where(
                bag_cnt > 0.5,
                (0.5 * (surface_presentation_logvar + ms_flyability_logvar)).to(dtype=dt),
                elution_detection_logvar,
            )

            # Separate causal selectors (binding argmin Kd vs presentation argmax surface)
            has_multi = any((s1 - s0) > 1 for s0, s1 in row_cand_spans)
            if not has_multi:
                for r_i, (s0, s1) in enumerate(row_cand_spans):
                    if s1 > s0:
                        row_best_q0[r_i] = s0
                        row_best_sf[r_i] = s0
            else:
                c_kd_det = kd_u_mu.index_select(0, cand_pair_t).detach()
                c_sf_src = (
                    c_pres_agg + c_thermal_log_surv
                    if c_thermal_log_surv is not None
                    else c_pres_agg
                )
                c_sf_det = c_sf_src.detach()
                both_np = torch.stack([c_kd_det.float(), c_sf_det.float()], dim=0).cpu().numpy()
                kd_np, sf_np = both_np[0], both_np[1]
                for r_i, (s0, s1) in enumerate(row_cand_spans):
                    if s1 > s0:
                        if s1 - s0 == 1:
                            row_best_q0[r_i] = s0
                            row_best_sf[r_i] = s0
                        else:
                            row_best_q0[r_i] = s0 + int(np.argmin(kd_np[s0:s1]))
                            row_best_sf[r_i] = s0 + int(np.argmax(sf_np[s0:s1]))

            # Stage 5a: Sequence-conditioned MHC x Receptor docking over unique MHCs
            e_dock = self.output_types.embed_canonical("receptor_docking", device=dev, dtype=dt)
            z_zero_u = torch.zeros_like(mhc_ectodomain_state)
            z_pop_tcr_u = (
                self.tcr_attn.population_repertoire_tcr.to(device=dev, dtype=dt)
                .unsqueeze(0)
                .expand(mhc_ectodomain_state.size(0), -1)
            )
            mhc_recognition_state = (
                mhc_ectodomain_state.detach()
                if self.config.detach_q5_upstream
                else mhc_ectodomain_state
            )
            if self.q5_rim_encoder is not None:
                if mhc_surf_u is not None and self.q5_rim_encoder.use_surface_states_only:
                    rim_sum_u, rim_bank_u, rim_pad_u = (
                        self.q5_rim_encoder.encode_from_surface_tokens(
                            mhc_surf_u["g_rim"],
                            mhc_surf_u["rim_pad"],
                            detach_encoder=bool(self.config.detach_q5_upstream),
                        )
                    )
                else:
                    rim_sum_u, rim_bank_u, rim_pad_u = self.q5_rim_encoder.encode_mhc_rim(
                        [(m[0], m[1]) for m in unique_mhc4d],
                        enc_states,
                        detach_encoder=bool(self.config.detach_q5_upstream),
                        device=dev,
                        dtype=dt,
                    )
                mhc_recognition_state = mhc_recognition_state + rim_sum_u
            for rec in resolved_recs:
                if rec.name not in dock_rec_names:
                    continue
                rv = rec_vecs[rec.name]
                rv_u = rv.unsqueeze(0).expand(mhc_ectodomain_state.size(0), -1)
                if (
                    self.q5_rim_encoder is not None
                    and rim_bank_u is not None
                    and rim_pad_u is not None
                ):
                    rv_u = rv_u + self.q5_rim_encoder.attend_receptor(rv_u, rim_bank_u, rim_pad_u)
                z_d = self.recog_interact(
                    z_zero_u,
                    mhc_recognition_state,
                    rv_u,
                    z_pop_tcr_u,
                )
                d_mu, _ = self.readout(
                    z_d, e_dock.unsqueeze(0).expand(mhc_ectodomain_state.size(0), -1)
                )
                dock_unique[rec.name] = d_mu

        if surface_only:
            return {
                "n": n,
                "row_log_n_surface": surface_presentation_logit,
                "row_pres_mu": surface_presentation_logit,
            }

        # Resolve per-row primary (mu, log_var) via endpoint-grouped vectorized GPU batches!
        tcell_ord_logits: dict[int, torch.Tensor] = {}
        idx_chunks: list[list[int]] = []
        mu_chunks: list[torch.Tensor] = []
        lv_chunks: list[torch.Tensor] = []

        cg = collated.groups
        assert cg is not None
        elution_rows = list(cg.elution_rows)
        surface_quantity_rows = list(cg.surface_quantity_rows)
        ms_flyability_rows = list(cg.ms_flyability_rows)
        processing_rows = list(cg.processing_rows)
        lab_bulk_rows = list(cg.lab_bulk_rows)
        endog_bulk_rows = list(cg.endog_bulk_rows)
        ms_ion_mobility_rows = list(cg.ms_ion_mobility_rows)
        ms_quantity_rows = list(cg.ms_quantity_rows)
        elution_quantity_rows = list(cg.elution_quantity_rows)
        binding_and_stability_rows = list(cg.binding_and_stability_rows)
        nk_recognition_rows = list(cg.nk_recognition_rows)
        uncalibrated_pmhc_rows = list(cg.uncalibrated_pmhc_rows)
        exogenous_tcell_rows = list(cg.exogenous_tcell_rows)
        endogenous_tcell_rows = list(cg.endogenous_tcell_rows)

        # Group 1: zero-cost direct gathers
        if elution_rows:
            assert cg.elution_t is not None
            idx_chunks.append(elution_rows)
            mu_chunks.append(elution_detection_logit.index_select(0, cg.elution_t))
            lv_chunks.append(elution_detection_logvar.index_select(0, cg.elution_t))
        if surface_quantity_rows:
            assert cg.surface_quantity_t is not None
            idx_chunks.append(surface_quantity_rows)
            mu_chunks.append(surface_presentation_logit.index_select(0, cg.surface_quantity_t))
            lv_chunks.append(surface_presentation_logvar.index_select(0, cg.surface_quantity_t))
        if ms_flyability_rows:
            assert cg.ms_flyability_t is not None
            idx_chunks.append(ms_flyability_rows)
            mu_chunks.append(ms_flyability_logit.index_select(0, cg.ms_flyability_t))
            lv_chunks.append(ms_flyability_logvar.index_select(0, cg.ms_flyability_t))
        if processing_rows:
            assert cg.processing_t is not None
            idx_chunks.append(processing_rows)
            mu_chunks.append(processing_logit.index_select(0, cg.processing_t))
            lv_chunks.append(processing_logvar.index_select(0, cg.processing_t))
        if lab_bulk_rows:
            assert (
                self.lab_digestion_head is not None
                and cg.lab_bulk_t is not None
                and collated.junctions.lab_digestion is not None
            )
            lab_mu, lab_lv = self.lab_digestion_head.forward_tensors(
                collated.junctions.lab_digestion, dtype=dt
            )
            idx_chunks.append(lab_bulk_rows)
            mu_chunks.append(lab_mu + ms_flyability_logit.index_select(0, cg.lab_bulk_t))
            lv_chunks.append(0.5 * (lab_lv + ms_flyability_logvar.index_select(0, cg.lab_bulk_t)))
        if endog_bulk_rows:
            assert cg.endog_bulk_t is not None
            ii = cg.endog_bulk_t
            idx_chunks.append(endog_bulk_rows)
            # Route untyped Class II MS through endolysosomal processing when dual processing is
            # active, keeping Class I untyped MS and MAPP proteasome IP on cytosolic processing!
            if endolysosomal_processing_state is not None and cg.endog_bulk_c2_mask is not None:
                z_pe_sub = self.proc_enzyme_node(
                    endolysosomal_processing_state.index_select(0, ii),
                    z_enzyme.index_select(0, ii),
                )
                q1_e_mu, q1_e_lv = self.readout(
                    z_pe_sub,
                    e_proc_cleave.unsqueeze(0).expand(len(endog_bulk_rows), -1),
                    prior_bias=b_proc_cleave.unsqueeze(0).expand(len(endog_bulk_rows)),
                )
                q1_b_mu = torch.where(
                    cg.endog_bulk_c2_mask, q1_e_mu, processing_logit.index_select(0, ii)
                )
                q1_b_lv = torch.where(
                    cg.endog_bulk_c2_mask, q1_e_lv, processing_logvar.index_select(0, ii)
                )
            else:
                q1_b_mu = processing_logit.index_select(0, ii)
                q1_b_lv = processing_logvar.index_select(0, ii)
            mu_chunks.append(q1_b_mu + ms_flyability_logit.index_select(0, ii))
            lv_chunks.append(0.5 * (q1_b_lv + ms_flyability_logvar.index_select(0, ii)))

        # Group 2: batched MHC-free MS physics / intensity
        if ms_ion_mobility_rows:
            assert (
                self.im_phys_head is not None
                and cg.ms_ion_mobility_t is not None
                and collated.assays.im_phys_feats is not None
            )
            ii = cg.ms_ion_mobility_t
            im_mu, im_lv = self.im_phys_head(
                peptide_ms_state.index_select(0, ii),
                collated.assays.im_phys_feats.to(dtype=dt),
                e_ms_mod.index_select(0, ii),
            )
            idx_chunks.append(ms_ion_mobility_rows)
            mu_chunks.append(im_mu)
            lv_chunks.append(im_lv)
        if ms_quantity_rows:
            if detach_fly_ms:
                phys_sub_b = [
                    x for x in ms_quantity_rows if x[1] in ("ms_retention_time", "ms_ion_mobility")
                ]
                fly_sub_b = [
                    x
                    for x in ms_quantity_rows
                    if x[1] not in ("ms_retention_time", "ms_ion_mobility")
                ]
                for sub_rows, src_ms in (
                    (phys_sub_b, peptide_ms_state),
                    (fly_sub_b, peptide_ms_fly_state),
                ):
                    if not sub_rows:
                        continue
                    s_ids = [x[0] for x in sub_rows]
                    ii_s = torch.tensor(s_ids, dtype=torch.long, device=dev)
                    mq_mu, mq_lv = self._readout_ms_head(
                        src_ms.index_select(0, ii_s),
                        [ep_c for _, ep_c in sub_rows],
                        e_ms_mod.index_select(0, ii_s),
                        e_ms_charge.index_select(0, ii_s),
                    )
                    idx_chunks.append(s_ids)
                    mu_chunks.append(mq_mu)
                    lv_chunks.append(mq_lv)
            else:
                r_ids = [x[0] for x in ms_quantity_rows]
                ii = torch.tensor(r_ids, dtype=torch.long, device=dev)
                mq_mu, mq_lv = self._readout_ms_head(
                    peptide_ms_state.index_select(0, ii),
                    [ep_c for _, ep_c in ms_quantity_rows],
                    e_ms_mod.index_select(0, ii),
                    e_ms_charge.index_select(0, ii),
                )
                idx_chunks.append(r_ids)
                mu_chunks.append(mq_mu)
                lv_chunks.append(mq_lv)

        # Group 3: batched elution_quantity:* (shared MS readout + intensity composition contract)
        if elution_quantity_rows:
            r_ids = [x[0] for x in elution_quantity_rows]
            ii = torch.tensor(r_ids, dtype=torch.long, device=dev)
            ep_names = [
                f"elution_quantity_{mp}" if mp != "unknown" else "elution_quantity"
                for _, mp in elution_quantity_rows
            ]
            ms_int_mu, ms_int_lv = self._readout_ms_head(
                peptide_ms_fly_state.index_select(0, ii),
                ep_names,
                e_ms_mod.index_select(0, ii),
                e_ms_charge.index_select(0, ii),
            )
            el_mu, el_lv = self._combine_elution_intensity(
                surface_presentation_logit.index_select(0, ii),
                surface_presentation_logvar.index_select(0, ii),
                ms_int_mu,
                ms_int_lv,
                [mp for _, mp in elution_quantity_rows],
            )
            idx_chunks.append(r_ids)
            mu_chunks.append(el_mu)
            lv_chunks.append(el_lv)

        # Group 4: batched binding & stability readouts
        if binding_and_stability_rows:
            assert binding_outputs is not None and mhc_ectodomain_state is not None
            pi_t = torch.tensor(
                [cand_pair_ids[row_best_q0[r_i]] for r_i in binding_and_stability_rows],
                dtype=torch.long,
                device=dev,
            )
            mi_t = torch.tensor(
                [cand_mhc4d_ids[row_best_q0[r_i]] for r_i in binding_and_stability_rows],
                dtype=torch.long,
                device=dev,
            )
            pair_op_bs = binding_outputs.get("pair_open_prob")
            op_bs = (
                pair_op_bs.detach().index_select(0, pi_t)
                if isinstance(pair_op_bs, torch.Tensor)
                else None
            )
            pair_bfe_bs = binding_outputs.get("boltzmann_fe")
            bfe_bs = (
                pair_bfe_bs.index_select(0, pi_t) if isinstance(pair_bfe_bs, torch.Tensor) else None
            )
            bs_mu, bs_lv = self._predict_binding_or_stability_batch(
                [rows[r_i].endpoint for r_i in binding_and_stability_rows],
                binding_outputs["z_bind"].index_select(0, pi_t),
                mhc_ectodomain_state.index_select(0, mi_t),
                assay_methods=[rows[r_i].assay_method for r_i in binding_and_stability_rows],
                contexts=[rows[r_i].context for r_i in binding_and_stability_rows],
                open_prob=op_bs,
                boltzmann_fe=bfe_bs,
                kd_canon_mu=binding_outputs["log10_kd"].index_select(0, pi_t),
            )
            idx_chunks.append(binding_and_stability_rows)
            mu_chunks.append(bs_mu)
            lv_chunks.append(bs_lv)

        # Group 5: batched NK & uncalibrated pmhc_quantity:* (yeast display, cell-free capture)
        if nk_recognition_rows:
            assert binding_outputs is not None and mhc_ectodomain_state is not None
            r_ids = [x[0] for x in nk_recognition_rows]
            pi_t = torch.tensor(
                [cand_pair_ids[row_best_q0[r_i]] for r_i in r_ids], dtype=torch.long, device=dev
            )
            mi_t = torch.tensor(
                [cand_mhc4d_ids[row_best_q0[r_i]] for r_i in r_ids], dtype=torch.long, device=dev
            )
            zb_nk = binding_outputs["z_bind"].index_select(0, pi_t)
            if self.config.detach_q5_upstream:
                zb_nk = zb_nk.detach()
            zm_nk = (
                mhc_recognition_state.index_select(0, mi_t)
                if mhc_recognition_state is not None
                else (
                    mhc_ectodomain_state.index_select(0, mi_t).detach()
                    if self.config.detach_q5_upstream
                    else mhc_ectodomain_state.index_select(0, mi_t)
                )
            )
            rv_l: list[torch.Tensor] = []
            for r_i, rec_alias in nk_recognition_rows:
                row_sp = resolve_row_immune_species(rows[r_i])
                try:
                    rr = resolve_receptor(rec_alias, species=row_sp)
                except (KeyError, ValueError):
                    rr = resolve_receptor(rec_alias)
                rv = rec_vecs.get(rr.name)
                if rv is None:
                    rr = resolve_receptor(rec_alias)
                    rv = rec_vecs[rr.name]
                rv_l.append(rv)
            rv_nk = torch.stack(rv_l, dim=0)
            if self.q5_rim_encoder is not None and rim_bank_u is not None and rim_pad_u is not None:
                rv_nk = rv_nk + self.q5_rim_encoder.attend_receptor(
                    rv_nk,
                    rim_bank_u.index_select(0, mi_t),
                    rim_pad_u.index_select(0, mi_t),
                )
            if (
                self.nk_pep_attn is not None
                and self.nk_pep_norm is not None
                and self.nk_pep_proj is not None
            ):
                # Receptor-queried cross-attention over per-residue peptide states (P5/P6/P8
                # solvent-exposed contacts for NKG2A/NKG2C/KIR!), respecting detach_q5_upstream!
                nk_pair_ids = [cand_pair_ids[row_best_q0[r_i]] for r_i in r_ids]
                nk_p_bank, nk_p_pad = self._build_core_rel_pep_bank(
                    [rows[r_i].peptide for r_i in r_ids],
                    nk_pair_ids,
                    enc_states,
                    binding_outputs,
                    device=dev,
                    dtype=dt,
                )
                q_nk = self.nk_pep_norm(rv_nk).unsqueeze(1)
                kv_nk = self.nk_pep_norm(nk_p_bank)
                attn_nk, _ = self.nk_pep_attn(
                    q_nk, kv_nk, kv_nk, key_padding_mask=nk_p_pad, need_weights=False
                )
                zb_nk = zb_nk + self.nk_pep_proj(attn_nk.squeeze(1))
            z_pop_tcr = (
                self.tcr_attn.population_repertoire_tcr.to(device=dev, dtype=dt)
                .unsqueeze(0)
                .expand(len(r_ids), -1)
            )
            nk_recognition_state = self.recog_interact(zb_nk, zm_nk, rv_nk, z_pop_tcr)
            if self.nk_binding_out_emb is not None:
                e_t = (
                    self.nk_binding_out_emb.to(device=dev, dtype=dt)
                    .unsqueeze(0)
                    .expand(len(r_ids), -1)
                )
            else:
                e_t = (
                    self.output_types.embed_canonical("receptor_docking", device=dev, dtype=dt)
                    .unsqueeze(0)
                    .expand(len(r_ids), -1)
                )
            nk_mu, nk_lv = self.readout(nk_recognition_state, e_t)
            idx_chunks.append(r_ids)
            mu_chunks.append(nk_mu)
            lv_chunks.append(nk_lv)
        if uncalibrated_pmhc_rows:
            assert binding_outputs is not None
            pi_t = torch.tensor(
                [cand_pair_ids[row_best_q0[r_i]] for r_i in uncalibrated_pmhc_rows],
                dtype=torch.long,
                device=dev,
            )
            e_t = (
                self.output_types.embed_canonical("pmhc_quantity", device=dev, dtype=dt)
                .unsqueeze(0)
                .expand(len(uncalibrated_pmhc_rows), -1)
            )
            pq_mu, pq_lv = self.readout(binding_outputs["z_bind"].index_select(0, pi_t), e_t)
            idx_chunks.append(uncalibrated_pmhc_rows)
            mu_chunks.append(pq_mu)
            lv_chunks.append(pq_lv)

        # Group 6: batched T-cell & TCR recognition (exogenous + endogenous)
        z_tcr_pep_u = (
            binding_outputs.get("z_tcr_pep_surf")
            if (
                binding_outputs is not None
                and isinstance(binding_outputs.get("z_tcr_pep_surf"), torch.Tensor)
            )
            else None
        )
        if exogenous_tcell_rows:
            assert binding_outputs is not None and mhc_ectodomain_state is not None
            r_ids = [x[0] for x in exogenous_tcell_rows]
            pi_t = torch.tensor(
                [cand_pair_ids[row_best_q0[r_i]] for r_i in r_ids], dtype=torch.long, device=dev
            )
            mi_t = torch.tensor(
                [cand_mhc4d_ids[row_best_q0[r_i]] for r_i in r_ids], dtype=torch.long, device=dev
            )
            zb_recog = binding_outputs["z_bind"].index_select(0, pi_t)
            if self.config.detach_q5_upstream:
                zb_recog = zb_recog.detach()
            if z_tcr_pep_u is not None:
                zb_recog = zb_recog + z_tcr_pep_u.index_select(0, pi_t)
            zm_recog = (
                mhc_recognition_state.index_select(0, mi_t)
                if mhc_recognition_state is not None
                else (
                    mhc_ectodomain_state.index_select(0, mi_t).detach()
                    if self.config.detach_q5_upstream
                    else mhc_ectodomain_state.index_select(0, mi_t)
                )
            )
            z_cr_b = torch.stack([row_cr_vecs[r_i] for r_i in r_ids], dim=0)
            z_tcr_b = self.tcr_attn.encode_batch(
                zb_recog,
                [(rows[r_i].tcr_a, rows[r_i].tcr_b) for r_i in r_ids],
                enc_pooled,
                enc_states,
            )
            if self.q5_rim_encoder is not None and rim_bank_u is not None and rim_pad_u is not None:
                z_tcr_b = z_tcr_b + self.q5_rim_encoder.attend_receptor(
                    z_tcr_b,
                    rim_bank_u.index_select(0, mi_t),
                    rim_pad_u.index_select(0, mi_t),
                )
            if (
                self.tcr_pep_attn is not None
                and self.tcr_pep_norm is not None
                and self.tcr_pep_proj is not None
            ):
                ex_pair_ids = [cand_pair_ids[row_best_q0[r_i]] for r_i in r_ids]
                tcr_p_bank, tcr_p_pad = self._build_core_rel_pep_bank(
                    [rows[r_i].peptide for r_i in r_ids],
                    ex_pair_ids,
                    enc_states,
                    binding_outputs,
                    device=dev,
                    dtype=dt,
                )
                q_tcr_p = self.tcr_pep_norm(z_tcr_b + z_cr_b).unsqueeze(1)
                kv_tcr_p = self.tcr_pep_norm(tcr_p_bank)
                attn_tcr_p, _ = self.tcr_pep_attn(
                    q_tcr_p, kv_tcr_p, kv_tcr_p, key_padding_mask=tcr_p_pad, need_weights=False
                )
                zb_recog = zb_recog + self.tcr_pep_proj(attn_tcr_p.squeeze(1))
            receptor_recognition_state = self.recog_interact(zb_recog, zm_recog, z_cr_b, z_tcr_b)
            ctxs_b = [rows[r_i].context for r_i in r_ids]
            e_tc_mod = self.output_types.embed_tcell_protocols_batch(
                ctxs_b, device=dev, dtype=dt
            ) + self.output_types.embed_continuous_batch(ctxs_b, device=dev, dtype=dt)
            if any(add_e for _, _, add_e in exogenous_tcell_rows):
                exog_mask = torch.tensor(
                    [1.0 if add_e else 0.0 for _, _, add_e in exogenous_tcell_rows],
                    device=dev,
                    dtype=dt,
                ).unsqueeze(-1)
                e_tc_mod = e_tc_mod + exog_mask * self.output_types.exogenous_emb.to(
                    device=dev, dtype=dt
                ).unsqueeze(0)
            e_t = torch.stack(
                [
                    self.output_types.embed_canonical(
                        "pmhc_multimer" if fam == "pmhc_multimer" else fam, device=dev, dtype=dt
                    )
                    for _, fam, _ in exogenous_tcell_rows
                ],
                dim=0,
            )
            tc_mu, tc_lv = self.readout(receptor_recognition_state, e_t, e_tc_mod, mod_bound=1.5)
            sup_ex = self._compute_recog_supply_anchor(
                binding_outputs["log10_kd"].index_select(0, pi_t), is_endog=False
            )
            if sup_ex is not None:
                tc_mu = tc_mu + sup_ex
            ord_b = self.tcell_ordinal_head(receptor_recognition_state)
            for pos_j, r_i in enumerate(r_ids):
                tcell_ord_logits[r_i] = ord_b[pos_j]
            idx_chunks.append(r_ids)
            mu_chunks.append(tc_mu)
            lv_chunks.append(tc_lv)

        if endogenous_tcell_rows:
            assert (
                binding_outputs is not None
                and mhc_ectodomain_state is not None
                and surface_presentation_state is not None
                and c_pres_mu is not None
            )
            r_ids = [x[0] for x in endogenous_tcell_rows]
            bc_sf_l = [row_best_sf[r_i] for r_i in r_ids]
            pi_sf_t = torch.tensor(
                [cand_pair_ids[bc] for bc in bc_sf_l], dtype=torch.long, device=dev
            )
            mi_sf_t = torch.tensor(
                [cand_mhc4d_ids[bc] for bc in bc_sf_l], dtype=torch.long, device=dev
            )
            bc_sf_t = torch.tensor(bc_sf_l, dtype=torch.long, device=dev)
            zb_sf = binding_outputs["z_bind"].index_select(0, pi_sf_t)
            zp_sf = surface_presentation_state.index_select(0, bc_sf_t)
            if self.config.detach_q5_upstream:
                zb_sf = zb_sf.detach()
                zp_sf = zp_sf.detach()
            if z_tcr_pep_u is not None:
                zb_sf = zb_sf + z_tcr_pep_u.index_select(0, pi_sf_t)
            zm_sf = (
                mhc_recognition_state.index_select(0, mi_sf_t)
                if mhc_recognition_state is not None
                else (
                    mhc_ectodomain_state.index_select(0, mi_sf_t).detach()
                    if self.config.detach_q5_upstream
                    else mhc_ectodomain_state.index_select(0, mi_sf_t)
                )
            )
            z_cr_b = torch.stack([row_cr_vecs[r_i] for r_i in r_ids], dim=0)
            z_tcr_b = self.tcr_attn.encode_batch(
                zb_sf, [(rows[r_i].tcr_a, rows[r_i].tcr_b) for r_i in r_ids], enc_pooled, enc_states
            )
            if self.q5_rim_encoder is not None and rim_bank_u is not None and rim_pad_u is not None:
                z_tcr_b = z_tcr_b + self.q5_rim_encoder.attend_receptor(
                    z_tcr_b,
                    rim_bank_u.index_select(0, mi_sf_t),
                    rim_pad_u.index_select(0, mi_sf_t),
                )
            if (
                self.tcr_pep_attn is not None
                and self.tcr_pep_norm is not None
                and self.tcr_pep_proj is not None
            ):
                en_pair_ids = [cand_pair_ids[bc] for bc in bc_sf_l]
                tcr_p_bank_en, tcr_p_pad_en = self._build_core_rel_pep_bank(
                    [rows[r_i].peptide for r_i in r_ids],
                    en_pair_ids,
                    enc_states,
                    binding_outputs,
                    device=dev,
                    dtype=dt,
                )
                q_tcr_en = self.tcr_pep_norm(z_tcr_b + z_cr_b).unsqueeze(1)
                kv_tcr_en = self.tcr_pep_norm(tcr_p_bank_en)
                attn_tcr_en, _ = self.tcr_pep_attn(
                    q_tcr_en,
                    kv_tcr_en,
                    kv_tcr_en,
                    key_padding_mask=tcr_p_pad_en,
                    need_weights=False,
                )
                zb_sf = zb_sf + self.tcr_pep_proj(attn_tcr_en.squeeze(1))
            receptor_recognition_state = self.recog_interact(zb_sf, zm_sf, z_cr_b, z_tcr_b)
            tcell_effector_state = (
                receptor_recognition_state
                if (self.config.recog_supply_anchor or self.effector_interact is None)
                else self.effector_interact(receptor_recognition_state, zp_sf)
            )
            ctxs_b = [rows[r_i].context for r_i in r_ids]
            e_tc_mod = self.output_types.embed_tcell_protocols_batch(
                ctxs_b, device=dev, dtype=dt
            ) + self.output_types.embed_continuous_batch(ctxs_b, device=dev, dtype=dt)
            e_t = torch.stack(
                [
                    self.output_types.embed_canonical(fam, device=dev, dtype=dt)
                    for _, fam in endogenous_tcell_rows
                ],
                dim=0,
            )
            tc_mu, tc_lv = self.readout(tcell_effector_state, e_t, e_tc_mod, mod_bound=1.5)
            sup_en = self._compute_recog_supply_anchor(
                binding_outputs["log10_kd"].index_select(0, pi_sf_t),
                c_pres_mu.index_select(0, bc_sf_t),
                is_endog=True,
            )
            if sup_en is not None:
                tc_mu = tc_mu + sup_en
            ord_b = self.tcell_ordinal_head(tcell_effector_state)
            for pos_j, r_i in enumerate(r_ids):
                tcell_ord_logits[r_i] = ord_b[pos_j]
            idx_chunks.append(r_ids)
            mu_chunks.append(tc_mu)
            lv_chunks.append(tc_lv)

        all_idx = [i for grp in idx_chunks for i in grp]
        assert len(all_idx) == n
        all_mu = torch.cat(mu_chunks, dim=0).to(dtype=dt)
        all_lv = torch.cat(lv_chunks, dim=0).to(dtype=dt)
        inv_perm = torch.empty((n,), dtype=torch.long, device=dev)
        inv_perm[torch.tensor(all_idx, dtype=torch.long, device=dev)] = torch.arange(n, device=dev)
        primary_mu = all_mu.index_select(0, inv_perm)
        primary_log_var = all_lv.index_select(0, inv_perm)

        # Optional eval-time candidate-level receptor recognition summary
        receptor_recognition_candidates: dict[str, Any] | None = None
        if (
            compute_tcell_candidates
            and n_cands > 0
            and (not self.training)
            and binding_outputs is not None
            and mhc_ectodomain_state is not None
            and surface_presentation_state is not None
        ):
            cand_row_t = torch.tensor(cand_row_ids, dtype=torch.long, device=dev)
            cand_pair_t = torch.tensor(cand_pair_ids, dtype=torch.long, device=dev)
            cand_m4_t = torch.tensor(cand_mhc4d_ids, dtype=torch.long, device=dev)
            c_zbind_recog = binding_outputs["z_bind"].index_select(0, cand_pair_t)
            if z_tcr_pep_u is not None:
                c_zbind_recog = c_zbind_recog + z_tcr_pep_u.index_select(0, cand_pair_t)
            c_cr = torch.stack(row_cr_vecs, dim=0).index_select(0, cand_row_t)
            c_tcr_pairs = [(rows[ri].tcr_a, rows[ri].tcr_b) for ri in cand_row_ids]
            c_z_tcr = self.tcr_attn.encode_batch(c_zbind_recog, c_tcr_pairs, enc_pooled, enc_states)
            c_zmhc_recog = (
                mhc_recognition_state.index_select(0, cand_m4_t)
                if mhc_recognition_state is not None
                else mhc_ectodomain_state.index_select(0, cand_m4_t)
            )
            if self.q5_rim_encoder is not None and rim_bank_u is not None and rim_pad_u is not None:
                c_z_tcr = c_z_tcr + self.q5_rim_encoder.attend_receptor(
                    c_z_tcr,
                    rim_bank_u.index_select(0, cand_m4_t),
                    rim_pad_u.index_select(0, cand_m4_t),
                )
            cand_recognition_state = self.recog_interact(
                c_zbind_recog,
                c_zmhc_recog,
                c_cr,
                c_z_tcr,
            )
            cand_effector_state = (
                cand_recognition_state
                if (self.config.recog_supply_anchor or self.effector_interact is None)
                else self.effector_interact(cand_recognition_state, surface_presentation_state)
            )
            e_mm = (
                self.output_types.embed_canonical("pmhc_multimer", device=dev, dtype=dt)
                .unsqueeze(0)
                .expand(n_cands, -1)
            )
            mm_c, _ = self.readout(cand_recognition_state, e_mm)
            c_kd_recog = binding_outputs["log10_kd"].index_select(0, cand_pair_t)
            sup_c_ex = self._compute_recog_supply_anchor(c_kd_recog, is_endog=False)
            sup_c_en = self._compute_recog_supply_anchor(c_kd_recog, c_pres_mu, is_endog=True)
            if sup_c_ex is not None:
                mm_c = mm_c + sup_c_ex
            tc_vals: dict[str, torch.Tensor] = {}
            for fam_k in (
                "soluble_factor_release",
                "activation_or_proliferation",
                "cytotoxicity",
            ):
                ef = (
                    self.output_types.embed_canonical(fam_k, device=dev, dtype=dt)
                    .unsqueeze(0)
                    .expand(n_cands, -1)
                )
                v_c, _ = self.readout(cand_effector_state, ef)
                if sup_c_en is not None:
                    v_c = v_c + sup_c_en
                tc_vals[fam_k] = v_c
            receptor_recognition_candidates = {
                "tcell_multimer_binding": mm_c,
                "tcell_functional_endogenous": tc_vals["soluble_factor_release"],
                "tcell_values": tc_vals,
            }

        return {
            "n": n,
            "primary_mu": primary_mu,
            "primary_values": primary_mu,
            "primary_log_var": primary_log_var,
            "q0": binding_outputs,
            "q0_pairs": binding_outputs,
            "q1_mu": processing_logit,
            "q1_log_var": processing_logvar,
            "q1_n_mu": n_term_cleavage_logit,
            "q1_n_log_var": n_term_cleavage_logvar,
            "q1_c_mu": c_term_cleavage_logit,
            "q1_c_log_var": c_term_cleavage_logvar,
            "z_proc_ctx": cytosolic_processing_state,
            "z_proc_n_ctx": n_boundary_processing_state,
            "z_proc_c_ctx": c_boundary_processing_state,
            "z_ctx": cellular_state,
            "row_pres_mu": surface_presentation_logit,
            "row_log_n_surface": surface_presentation_logit,
            "row_log_n_surface_physics": surface_presentation_phys_logit,
            "c_delta_wt": c_delta_wt_out,
            "row_pres_log_var": surface_presentation_logvar,
            "row_obs_mu": elution_detection_logit,
            "row_obs_log_var": elution_detection_logvar,
            "ms_det_mu": ms_flyability_logit,
            "ms_det_log_var": ms_flyability_logvar,
            "z_ms": peptide_ms_state,
            "e_ms_mod": e_ms_mod,
            "e_ms_charge": e_ms_charge,
            "q4": {
                "ms_observation": elution_detection_logit,
                "ms_detectability": ms_flyability_logit,
            },
            "q5_cands": receptor_recognition_candidates,
            "dock_unique": dock_unique,
            "tcell_ord_logits": tcell_ord_logits,
            "row_best_q0": row_best_q0,
            "row_best_q0_cand": row_best_q0,
            "row_best_sf": row_best_sf,
            "row_best_cand": row_best_sf,
            "cand_pair_ids": cand_pair_ids,
            "cand_mhc4d_ids": cand_mhc4d_ids,
            "row_cand_spans": row_cand_spans,
            "enc_pooled": enc_pooled,
            "enc_states": None if self.training else enc_states,
            "z_mhc_u": mhc_ectodomain_state,
            "z_mhc_q5_u": mhc_recognition_state,
            "rim_bank_u": rim_bank_u,
            "rim_pad_u": rim_pad_u,
            "z_pres_c": surface_presentation_state,
            "c_pres_mu": c_pres_mu,
            "c_pres_locus_bias": c_pres_locus_bias,
            "c_pres_phys": c_pres_phys,
            "c_pres_weights": c_pres_weights,
            "c_obs_mu": c_obs_mu,
            "row_cr_vecs": row_cr_vecs,
            # Plain-English stage/latent aliases (zero copy; same tensors as legacy keys)
            "binding": binding_outputs,
            "processing_score": processing_logit,
            "processing_cleavage_n_score": n_term_cleavage_logit,
            "processing_cleavage_c_score": c_term_cleavage_logit,
            "cytosolic_processing_state": cytosolic_processing_state,
            "endolysosomal_processing_state": endolysosomal_processing_state,
            "cellular_state": cellular_state,
            "presentation_score": surface_presentation_logit,
            "surface_presentation_state": surface_presentation_state,
            "wildtype_loading_residual": c_delta_wt_out,
            "ms_flyability_score": ms_flyability_logit,
            "ms_elution_score": elution_detection_logit,
            "mhc_latent": mhc_ectodomain_state,
            "mhc_recognition_latent": mhc_recognition_state,
            "processing_latent": cytosolic_processing_state,
            "ms_latent": peptide_ms_state,
            "receptor_recognition_candidates": receptor_recognition_candidates,
            "erap_row_kinetics": erap_row_kinetics,
            "erap_kd_center": erap_kd_center_out,
            "row_thermal_log_survival": row_thermal_log_survival,
            **(
                {
                    "_sb_cache": {
                        "cellular_state_pre_source": getattr(
                            self.ctx_encoder, "_last_z_ctx_pre_source", None
                        ),
                        "mhc_ectodomain_state": mhc_ectodomain_state,
                        "unique_mhc4d_to_idx": {mk: idx for idx, mk in enumerate(unique_mhc4d)},
                        "e_ms_base_rows": e_ms_base_rows,
                        "b_ms_base_rows": b_ms_base_rows,
                        "e_ms_mod": e_ms_mod,
                        "e_ms_charge": e_ms_charge,
                        "ms_assay_uniq_keys": collated.assays.ms_assay_uniq_keys,
                        "row_ms_assay_ids": collated.assays.row_ms_assay_ids,
                        "row_thermal_temp_c": row_thermal_temp_c,
                        "z_enzyme": z_enzyme,
                        "e_proc_canon_t": e_proc_canon_t,
                        "b_proc_canon_t": b_proc_canon_t,
                        "enc_pooled": enc_pooled,
                        "enc_states": enc_states,
                    }
                }
                if return_shared_bank_cache
                else {}
            ),
            **(
                {
                    "_aux_cache": {
                        "enc_states": enc_states,
                        "cytosolic_junction_state": cytosolic_junction_state,
                        "endolysosomal_junction_state": endolysosomal_junction_state,
                    }
                }
                if return_aux_cache
                else {}
            ),
        }

    def forward_shared_bank_decoys(
        self,
        sb: Any,
        *,
        main_out: Mapping[str, Any],
        cache_indexed_by_pos_slot: bool = False,
        pair_chunk_size: int = 0,
        pres_chunk_size: int = 0,
        cand_budget: int | None = None,
        skip_ckpt_budget: int | None = None,
        execution_plan: TrainingExecutionPlan | None = None,
    ) -> dict[str, torch.Tensor]:
        """Score deduplicated ``K_neg:1`` shared-bank decoys with exact parity to ``forward_batch``.

        Encodes each unique bank peptide ONCE, runs intrinsic pMHC binding ONLY on unique
        ``(decoy, allele)`` pairs (optionally pair-chunked with activation checkpointing to cap
        peak H100 VRAM even at ``bs=4096`` / ``L_15M`` / ``64:1``), reuses parent MHC ectodomain /
        biological context / MS assay embeddings from ``main_out["_sb_cache"]``, and scatters exact
        MIL ``logmeanexp`` surface presentation + MS detection logits into ``[N_pos, K_neg]``.
        """
        from torch.utils.checkpoint import checkpoint as _ckpt

        from ..data.tensor_batch import CollatedBindingPairs

        cache = main_out.get("_sb_cache")
        if not isinstance(cache, Mapping):
            raise ValueError(
                "forward_shared_bank_decoys requires main_out from "
                "forward_batch/forward_collated(..., return_shared_bank_cache=True)"
            )
        dev = next(self.parameters()).device
        dt = next(self.parameters()).dtype
        sb_d = sb.to(dev, non_blocking=True)
        dctx_row_idx: torch.Tensor = (
            sb_d.dctx_pos_slot if cache_indexed_by_pos_slot else sb_d.dctx_parent_row
        )
        dms_row_idx: torch.Tensor = (
            sb_d.dms_pos_slot if cache_indexed_by_pos_slot else sb_d.dms_parent_row
        )

        # 1. Encode U_d unique bank decoy peptides ONCE (main + dedicated MS + N/C flanks)
        enc_pooled_d, enc_states_d = self._encode_all_collated(sb_d.seq_buckets)
        # Both the forward and checkpoint replay use this bank's own tensors and
        # row locations, even when another batch has since used the encoder.
        sb_state_bkts = tuple(enc_states_d.buckets)
        sb_state_loc = enc_states_d.locations
        enc_pooled_all = ChainMap(enc_pooled_d, cache["enc_pooled"])
        enc_states_all = ChainMap(enc_states_d, cache["enc_states"])

        # 2. Intrinsic pMHC binding on U_pair unique (decoy, allele) pairs ONLY (chunk-safe!)
        n_pairs_total = len(sb_d.binding.unique_pairs)
        eff_pair_chunk = int(pair_chunk_size)
        if eff_pair_chunk > 0 and n_pairs_total > eff_pair_chunk:
            zb_parts: list[torch.Tensor] = []
            kd_parts: list[torch.Tensor] = []
            op_parts: list[torch.Tensor] = []
            reg_kd_parts: list[torch.Tensor] = []
            reg_val_parts: list[torch.Tensor] = []
            reg_feat_parts: list[torch.Tensor] = []
            has_op = True
            has_reg_pres = bool(self.config.register_preserving_presentation)
            cb_full = sb_d.binding
            # Precompute MHC groove surfaces ONCE across all unique alleles instead of repeating
            # groove_surface_encoder on every chunk & checkpoint recomputation!
            top_drop_p_sb = float(self.config.groove_topology_dropout_p) if self.training else 0.0
            surf_keys_sb: tuple[str, ...] = ()
            surf_vals_sb: tuple[torch.Tensor, ...] = ()
            if self.groove_surface_encoder is not None and cb_full.pair_surf_aa_ids is not None:
                surf_dict_sb = self.groove_surface_encoder.forward_collated(
                    cb_full.pair_surf_aa_ids,
                    cb_full.pair_surf_ins,
                    cb_full.pair_surf_topo_ids,
                    dtype=dt,
                    top_drop_p=top_drop_p_sb,
                )
                surf_keys_sb = tuple(surf_dict_sb.keys())
                surf_vals_sb = tuple(surf_dict_sb[k] for k in surf_keys_sb)
            n_bkt_sb = len(sb_state_bkts)
            ckpt_inputs_sb: tuple[torch.Tensor, ...] = (*sb_state_bkts, *surf_vals_sb)
            has_real_ckpt_inputs = len(ckpt_inputs_sb) > 0
            if not has_real_ckpt_inputs:
                ckpt_inputs_sb = (torch.zeros((), device=dev, dtype=dt, requires_grad=True),)
            # Build candidate-budgeted outer pair slices on length-sorted unique_pairs so short
            # 5-9-mers pack up to 2*eff_pair_chunk pairs in one wide call while long 18-40-mers
            # stay cleanly bounded at <= cand_budget candidates (preventing 188k-candidate spikes
            # and eliminating double-nested inner checkpointing inside q0_sliding_head!).
            pair_slices: list[tuple[int, int, int]] = []
            if eff_pair_chunk < 256:
                for s0 in range(0, n_pairs_total, eff_pair_chunk):
                    e0 = min(n_pairs_total, s0 + eff_pair_chunk)
                    c_est = sum(
                        len(spans_for_length(len(cb_full.unique_pairs[i][0])))
                        for i in range(s0, e0)
                    )
                    pair_slices.append((s0, e0, c_est))
            else:
                # Derive candidate-chunk and selective-checkpointing budgets from the unified
                # HardwareRuntimePlanner (or explicit caller overrides) instead of VRAM heuristics.
                sb_plan = (
                    execution_plan
                    if execution_plan is not None
                    else HardwareRuntimePlanner.plan_training(self, uses_shared_bank=True)
                )
                eff_cand_budget = (
                    int(cand_budget)
                    if (cand_budget is not None and int(cand_budget) > 0)
                    else max(int(sb_plan.sb_cand_budget), eff_pair_chunk * 2)
                )
                max_pairs_sl = eff_pair_chunk * 2
                s0 = 0
                while s0 < n_pairs_total:
                    c_acc = 0
                    e0 = s0
                    while e0 < n_pairs_total and (e0 - s0) < max_pairs_sl:
                        n_sp = len(spans_for_length(len(cb_full.unique_pairs[e0][0])))
                        if e0 > s0 and (c_acc + n_sp) > eff_cand_budget:
                            break
                        c_acc += n_sp
                        e0 += 1
                    # Align non-terminal slice sizes to multiples of 256 pairs so torch.compile
                    # sees a compact discrete set of batch dimensions rather than arbitrary counts.
                    sl_len = e0 - s0
                    if e0 < n_pairs_total and sl_len > 256:
                        aligned_len = (sl_len // 256) * 256
                        if aligned_len >= 256 and aligned_len < sl_len:
                            e0 = s0 + aligned_len
                            c_acc = sum(
                                len(spans_for_length(len(cb_full.unique_pairs[i][0])))
                                for i in range(s0, e0)
                            )
                    pair_slices.append((s0, e0, c_acc))
                    s0 = e0
                # Merge tiny trailing slice (<128 pairs) into previous slice when within 1.25x
                # candidate budget to eliminate degenerate 1-pair torch.compile shape guards!
                if len(pair_slices) >= 2:
                    ps_prev, pe_prev, pc_prev = pair_slices[-2]
                    ps_last, pe_last, pc_last = pair_slices[-1]
                    if (pe_last - ps_last) < 128 and (pc_prev + pc_last) <= int(
                        eff_cand_budget * 1.25
                    ):
                        pair_slices[-2] = (ps_prev, pe_last, pc_prev + pc_last)
                        pair_slices.pop()

            if skip_ckpt_budget is not None:
                eff_skip_ckpt_budget = max(0, int(skip_ckpt_budget))
            elif eff_pair_chunk < 256:
                eff_skip_ckpt_budget = 0
            else:
                sb_plan_sk = (
                    execution_plan
                    if execution_plan is not None
                    else HardwareRuntimePlanner.plan_training(self, uses_shared_bank=True)
                )
                eff_skip_ckpt_budget = max(0, int(sb_plan_sk.sb_skip_ckpt_budget))
            unckpt_cands_used = 0
            _sb_width_buckets = (10, 12, 16, 20, 24, 32, 40)
            full_raw_w = (
                int(cb_full.pair_pep_raw_ids.size(1)) if cb_full.pair_pep_raw_ids is not None else 0
            )
            for s0, e0, c_slice in pair_slices:
                sl_pairs = cb_full.unique_pairs[s0:e0]
                raw_max_p_sl = max(1, max(len(p[0]) for p in sl_pairs))
                # Snap slice peptide width to fixed bucket widths so torch.compile sees <=7 shapes
                max_p_sl = next(
                    (b for b in _sb_width_buckets if b >= raw_max_p_sl),
                    raw_max_p_sl,
                )
                if full_raw_w > 0:
                    max_p_sl = min(max_p_sl, full_raw_w)
                cb_sl = CollatedBindingPairs(
                    n_cands=e0 - s0,
                    unique_pairs=sl_pairs,
                    unique_mhc4d=cb_full.unique_mhc4d,
                    unique_alleles=cb_full.unique_alleles,
                    cand_row_ids_list=(),
                    cand_pair_ids_list=(),
                    cand_mhc4d_ids_list=(),
                    cand_row_t=None,
                    cand_pair_t=None,
                    cand_m4_t=None,
                    cand_is_endog=None,
                    row_cand_spans=(),
                    has_multi_cand=False,
                    pair_al_idx=(
                        cb_full.pair_al_idx[s0:e0] if cb_full.pair_al_idx is not None else None
                    ),
                    pair_pep_lens=(
                        cb_full.pair_pep_lens[s0:e0] if cb_full.pair_pep_lens is not None else None
                    ),
                    pair_pep_raw_ids=(
                        cb_full.pair_pep_raw_ids[s0:e0, :max_p_sl]
                        if cb_full.pair_pep_raw_ids is not None
                        else None
                    ),
                    pair_surf_aa_ids=cb_full.pair_surf_aa_ids,
                    pair_surf_ins=cb_full.pair_surf_ins,
                    pair_surf_topo_ids=cb_full.pair_surf_topo_ids,
                    mhc4d_surf_aa_ids=None,
                    mhc4d_surf_ins=None,
                )

                def _bind_chunk_fn(
                    *tensors: torch.Tensor,
                    _cb: CollatedBindingPairs = cb_sl,
                ) -> tuple[
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                ]:
                    _bkts = tensors[:n_bkt_sb] if has_real_ckpt_inputs else sb_state_bkts
                    _surf_map: dict[str, torch.Tensor] | None = (
                        dict(zip(surf_keys_sb, tensors[n_bkt_sb:], strict=True))
                        if (has_real_ckpt_inputs and surf_keys_sb)
                        else None
                    )
                    bo = self._encode_binding_pairs(
                        _cb.unique_pairs,
                        enc_pooled_all,
                        enc_states_all,
                        collated_binding=_cb,
                        precomputed_surf_out=_surf_map,
                        precomputed_state_bkts=_bkts,
                        precomputed_state_loc=sb_state_loc,
                        disable_inner_ckpt=True,
                        compute_core_rel_recog=False,
                    )
                    zb_c = bo["z_bind"]
                    kd_c, _ = self.canonical_kd_from_q0(bo)
                    op_c = bo.get("pair_open_prob")
                    op_t = (
                        op_c
                        if isinstance(op_c, torch.Tensor)
                        else torch.empty((0,), device=dev, dtype=dt)
                    )
                    cal_reg_c = self._calibrate_register_kds(bo, kd_c)
                    if cal_reg_c is not None:
                        rkd_t, rval_t, rfeat_t = cal_reg_c
                    else:
                        rkd_t = torch.empty((0,), device=dev, dtype=dt)
                        rval_t = torch.empty((0,), device=dev, dtype=torch.bool)
                        rfeat_t = torch.empty((0,), device=dev, dtype=dt)
                    return zb_c, kd_c, op_t, rkd_t, rval_t, rfeat_t

                use_outer_ckpt = torch.is_grad_enabled()
                if use_outer_ckpt and (unckpt_cands_used + c_slice) <= eff_skip_ckpt_budget:
                    use_outer_ckpt = False
                    unckpt_cands_used += c_slice

                if use_outer_ckpt:
                    zb_c, kd_c, op_t, rkd_t, rval_t, rfeat_t = _ckpt(
                        _bind_chunk_fn,
                        *ckpt_inputs_sb,
                        use_reentrant=False,
                    )
                else:
                    zb_c, kd_c, op_t, rkd_t, rval_t, rfeat_t = _bind_chunk_fn(*ckpt_inputs_sb)
                zb_parts.append(zb_c)
                kd_parts.append(kd_c)
                if op_t.numel() > 0:
                    op_parts.append(op_t)
                else:
                    has_op = False
                if rkd_t.numel() > 0:
                    reg_kd_parts.append(rkd_t)
                    reg_val_parts.append(rval_t)
                    reg_feat_parts.append(rfeat_t)
                else:
                    has_reg_pres = False
            z_bind_u = torch.cat(zb_parts, dim=0)
            kd_u_mu = torch.cat(kd_parts, dim=0)
            pair_op: torch.Tensor | None = (
                torch.cat(op_parts, dim=0) if (has_op and op_parts) else None
            )
            reg_kd_u: torch.Tensor | None = (
                torch.cat(reg_kd_parts, dim=0) if (has_reg_pres and reg_kd_parts) else None
            )
            reg_val_u: torch.Tensor | None = (
                torch.cat(reg_val_parts, dim=0) if (has_reg_pres and reg_val_parts) else None
            )
            reg_feat_u: torch.Tensor | None = (
                torch.cat(reg_feat_parts, dim=0) if (has_reg_pres and reg_feat_parts) else None
            )
        else:
            binding_out = self._encode_binding_pairs(
                sb_d.binding.unique_pairs,
                enc_pooled_all,
                enc_states_all,
                collated_binding=sb_d.binding,
                precomputed_state_bkts=sb_state_bkts,
                precomputed_state_loc=sb_state_loc,
                compute_core_rel_recog=False,
            )
            z_bind_u = binding_out["z_bind"]
            kd_u_mu, _ = self.canonical_kd_from_q0(binding_out)
            pair_op = binding_out.get("pair_open_prob")
            cal_reg_sb = self._calibrate_register_kds(binding_out, kd_u_mu)
            if cal_reg_sb is not None:
                reg_kd_u, reg_val_u, reg_feat_u = cal_reg_sb
            else:
                reg_kd_u = None
                reg_val_u = None
                reg_feat_u = None

        # 3. Reuse parent 4-domain MHC ectodomain latents for U_m4 unique bag MHCs
        mhc4d_map: Mapping[tuple[str, str, str | None, str | None], int] = cache[
            "unique_mhc4d_to_idx"
        ]
        mhc_ecto_main: torch.Tensor = cache["mhc_ectodomain_state"]
        mhc4d_idx_t = torch.tensor(
            [mhc4d_map[mk] for mk in sb_d.unique_mhc4d_keys], dtype=torch.long, device=dev
        )
        mhc_ecto_u = mhc_ecto_main.index_select(0, mhc4d_idx_t)

        # 4. Flanks on U_d unique decoys -> context-modulated processing on U_dctx
        z_junc_d = self._encode_processing_junctions_collated(
            sb_d.junctions, len(sb_d.unique_decoys), device=dev, dtype=dt
        )
        z_junc_endo_d = self._last_z_proc_endo
        z_pre_main: torch.Tensor = cache["cellular_state_pre_source"]
        z_ctx_dctx = self.ctx_encoder.finish_from_pre_source(
            z_pre_main.index_select(0, dctx_row_idx),
            sb_d.dctx_loc_ids,
            sb_d.dctx_expr_vals,
            dtype=dt,
        )
        z_proc_cyto_dctx = self.proc_ctx_mod(
            z_junc_d.index_select(0, sb_d.dctx_decoy_idx), z_ctx_dctx
        )
        z_proc_endo_dctx = (
            self.proc_endo_ctx_mod(z_junc_endo_d.index_select(0, sb_d.dctx_decoy_idx), z_ctx_dctx)
            if (z_junc_endo_d is not None and self.proc_endo_ctx_mod is not None)
            else None
        )
        z_enz_dctx = cache["z_enzyme"].index_select(0, dctx_row_idx)
        e_pc_dctx = cache["e_proc_canon_t"].index_select(0, dctx_row_idx)
        b_pc_dctx = cache["b_proc_canon_t"].index_select(0, dctx_row_idx)
        q1_cyto_dctx, _ = self.readout(
            self.proc_enzyme_node(z_proc_cyto_dctx, z_enz_dctx),
            e_pc_dctx,
            prior_bias=b_pc_dctx,
        )
        q1_endo_dctx: torch.Tensor | None = None
        if self.config.openness_gated_pres_ctx and z_proc_endo_dctx is not None:
            q1_endo_dctx, _ = self.readout(
                self.proc_enzyme_node(z_proc_endo_dctx, z_enz_dctx),
                e_pc_dctx,
                prior_bias=b_pc_dctx,
            )

        erap_dctx_kin: dict[str, torch.Tensor] | None = None
        erap_dctx_idx: torch.Tensor | None = None
        if self.erap_kinetics is not None:
            if sb_d.dctx_erap_arrays is not None and sb_d.dctx_erap_idx is not None:
                erap_dctx_kin = self.erap_kinetics.compute_row_kinetics(
                    sb_d.dctx_erap_arrays, device=dev, dtype=dt
                )
                erap_dctx_idx = sb_d.dctx_erap_idx
            elif sb_d.dctx_erap_obs:
                erap_dctx_kin = self.erap_kinetics.compute_row_kinetics(
                    sb_d.dctx_erap_obs, device=dev, dtype=dt
                )

        # 5. Stage 3 presentation on U_pres unique (pair, dctx, mhc4d) triples (chunk-safe!)
        p_pair = sb_d.pres_pair_idx
        p_dctx = sb_d.pres_dctx_idx
        p_m4 = sb_d.pres_mhc4d_idx
        n_pres = int(p_pair.numel())
        e_pres = self.output_types.embed_canonical("surface_presentation", device=dev, dtype=dt)
        pair_op_det: torch.Tensor | None = (
            pair_op.detach().to(dtype=dt) if isinstance(pair_op, torch.Tensor) else None
        )
        dctx_endog_dt = sb_d.dctx_is_endog.to(dtype=dt)

        def _stage3_pres_slice(
            sl_pair: torch.Tensor,
            sl_dctx: torch.Tensor,
            sl_m4: torch.Tensor,
            _z_bind_u: torch.Tensor,
            _z_proc_cyto: torch.Tensor,
            _mhc_ecto_u: torch.Tensor,
            _z_ctx_dctx: torch.Tensor,
            _kd_u_mu: torch.Tensor,
            _q1_cyto_dctx: torch.Tensor,
        ) -> torch.Tensor:
            erap_cand_sl = (
                erap_dctx_idx.index_select(0, sl_dctx) if erap_dctx_idx is not None else sl_dctx
            )
            return self._score_stage3_candidates(
                sl_pair=sl_pair,
                sl_ctx=sl_dctx,
                sl_m4=sl_m4,
                z_bind_u=_z_bind_u,
                z_proc_cyto=_z_proc_cyto,
                z_proc_endo=z_proc_endo_dctx,
                mhc_ecto_u=_mhc_ecto_u,
                z_ctx=_z_ctx_dctx,
                kd_u_mu=_kd_u_mu,
                q1_cyto=_q1_cyto_dctx,
                q1_endo=q1_endo_dctx,
                c_endog=dctx_endog_dt.index_select(0, sl_dctx),
                pair_op_det=pair_op_det,
                e_pres=e_pres,
                reg_kd_u=reg_kd_u,
                reg_val_u=reg_val_u,
                reg_feat_u=reg_feat_u,
                erap_row_kinetics=erap_dctx_kin,
                erap_cand_t=erap_cand_sl,
                dtype=dt,
            )["c_pres_spec"]

        eff_pres_chunk = int(pres_chunk_size)
        if eff_pres_chunk > 0 and n_pres > eff_pres_chunk:
            pres_parts: list[torch.Tensor] = []
            for s0 in range(0, n_pres, eff_pres_chunk):
                e0 = min(n_pres, s0 + eff_pres_chunk)
                if torch.is_grad_enabled():
                    part_p = _ckpt(
                        _stage3_pres_slice,
                        p_pair[s0:e0],
                        p_dctx[s0:e0],
                        p_m4[s0:e0],
                        z_bind_u,
                        z_proc_cyto_dctx,
                        mhc_ecto_u,
                        z_ctx_dctx,
                        kd_u_mu,
                        q1_cyto_dctx,
                        use_reentrant=False,
                    )
                else:
                    part_p = _stage3_pres_slice(
                        p_pair[s0:e0],
                        p_dctx[s0:e0],
                        p_m4[s0:e0],
                        z_bind_u,
                        z_proc_cyto_dctx,
                        mhc_ecto_u,
                        z_ctx_dctx,
                        kd_u_mu,
                        q1_cyto_dctx,
                    )
                pres_parts.append(part_p)
            c_pres_mu = torch.cat(pres_parts, dim=0)
        else:
            c_pres_mu = _stage3_pres_slice(
                p_pair,
                p_dctx,
                p_m4,
                z_bind_u,
                z_proc_cyto_dctx,
                mhc_ecto_u,
                z_ctx_dctx,
                kd_u_mu,
                q1_cyto_dctx,
            )

        # 6. Stage 4 MS flyability on U_dms unique (decoy, ms_assay) pairs
        z_ms_d = self._encode_ms_peptides_collated(
            sb_d.seq_buckets,
            sb_d.decoy_peptides,
            enc_pooled_d,
            enc_states=enc_states_d,
            detach_stem=bool(
                self.ms_adapter is not None
                and self.config.ms_encoder_mode == "shared_rope_adapter_detach_fly"
            ),
        )
        e_ms_base_main: torch.Tensor = cache["e_ms_base_rows"]
        b_ms_base_main: torch.Tensor = cache["b_ms_base_rows"]
        e_ms_mod_main: torch.Tensor = cache["e_ms_mod"]
        e_ms_chg_main: torch.Tensor = cache["e_ms_charge"]
        dms_peps = (
            [sb_d.decoy_peptides[int(i)] for i in sb_d.dms_decoy_idx.detach().cpu().tolist()]
            if self.ms_biophys_layer is not None
            else ()
        )
        r_ma_ids = cache.get("row_ms_assay_ids")
        ms_det_dms, _ = self._score_ms_flyability(
            z_ms_d.index_select(0, sb_d.dms_decoy_idx),
            e_ms_base_main.index_select(0, dms_row_idx),
            b_ms_base_main.index_select(0, dms_row_idx),
            e_ms_mod_main.index_select(0, dms_row_idx),
            e_ms_chg_main.index_select(0, dms_row_idx),
            dms_peps,
            cache.get("ms_assay_uniq_keys"),
            r_ma_ids.index_select(0, dms_row_idx) if isinstance(r_ma_ids, torch.Tensor) else None,
            device=dev,
            dtype=dt,
        )

        # 7. Exact multi-allele bag aggregation into [N_pos, K_neg] + additive MS detection logit
        n_pos = int(sb_d.pos_row_indices.numel())
        k_neg = int(sb_d.k_neg)
        n_slots = n_pos * k_neg
        flat_slot = sb_d.cand_pos_slot * k_neg + sb_d.cand_neg_slot
        cached_temps = cache.get("row_thermal_temp_c")
        slot_temp_c = (
            cached_temps.index_select(0, sb_d.pos_row_indices)
            .unsqueeze(1)
            .expand(n_pos, k_neg)
            .reshape(n_slots)
            if isinstance(cached_temps, torch.Tensor)
            else None
        )
        bag_neg_out = self._aggregate_stage3_bags(
            c_pres_spec=c_pres_mu.index_select(0, sb_d.cand_pres_idx),
            c_pres_phys_spec=None,
            cand_bag_t=flat_slot,
            cand_pair_t=p_pair.index_select(0, sb_d.cand_pres_idx),
            cand_m4_t=p_m4.index_select(0, sb_d.cand_pres_idx),
            n_bags=n_slots,
            mhc_ectodomain_state=mhc_ecto_u,
            binding_outputs={
                "z_bind": z_bind_u,
                "log10_kd": kd_u_mu,
                "pair_open_prob": pair_op,
            },
            row_thermal_temp_c=slot_temp_c,
            record_locus_reg=False,
            dtype=dt,
        )
        bag_p_neg = bag_neg_out["bag_p"]
        assert bag_p_neg is not None
        use_bag_langmuir_neg = self._uses_bag_level_langmuir_floor()
        neg_pres_logits = bag_p_neg.to(dtype=dt).view(n_pos, k_neg)
        neg_ms_logits = ms_det_dms.index_select(0, sb_d.pos_neg_dms_idx.reshape(-1)).view(
            n_pos, k_neg
        )
        neg_obs_logits = neg_pres_logits + neg_ms_logits

        # Detached per-(decoy, allele) max presentation score for zero-extra-pass HNM replay!
        n_pairs = int(z_bind_u.size(0))
        pair_max_pres = torch.full((n_pairs,), -1e4, device=dev, dtype=torch.float32)
        c_pres_hnm = (
            self._apply_bag_langmuir_floor(c_pres_mu.detach(), dtype=torch.float32)
            if use_bag_langmuir_neg
            else c_pres_mu.detach().float()
        )
        pair_max_pres.scatter_reduce_(
            0,
            p_pair,
            c_pres_hnm,
            reduce="amax",
            include_self=False,
        )
        return {
            "neg_obs_logits": neg_obs_logits,
            "neg_pres_logits": neg_pres_logits,
            "pair_max_pres_logit": pair_max_pres,
            "pos_row_indices": sb_d.pos_row_indices,
            "pos_neg_valid": sb_d.pos_neg_valid,
            "pos_neg_weight": sb_d.pos_neg_weight,
            "pos_neg_is_hard": sb_d.pos_neg_is_hard,
        }

    @property
    def binding_architecture(self) -> str:
        """Plain-English alias for the active peptide-MHC binding architecture name."""
        return self.q0_arch

    @property
    def binding_head(self) -> nn.Module | None:
        """Plain-English alias for the active peptide-MHC binding register head."""
        return getattr(self, "q0_sliding_head", None) or getattr(self, "q0_pairformer_head", None)

    @property
    def sliding_register_binding_head(self) -> _SlidingRegisterBindingHead | None:
        """Plain-English alias for the sliding-register pMHC binding head."""
        return self.q0_sliding_head

    @property
    def pairformer_binding_head(
        self,
    ) -> PairformerMonotoneDPBindingHead | PairformerSinkhornBindingHead | None:
        """Plain-English alias for the Pairformer pMHC binding head."""
        return self.q0_pairformer_head

    @property
    def cytosolic_flank_projector(self) -> nn.Sequential:
        """Plain-English alias for the cytosolic (proteasome/ERAP) junction projector."""
        return self.proc_proj

    @property
    def endolysosomal_flank_projector(self) -> nn.Sequential | None:
        """Plain-English alias for the endolysosomal (cathepsin/legumain) junction projector."""
        return self.proc_proj_endo

    @property
    def cellular_state_encoder(self) -> PhysiologicalContextEncoder:
        """Plain-English alias for the biological perturbation & cell-state encoder."""
        return self.ctx_encoder

    @property
    def tcr_kir_rim_encoder(self) -> Q5RimEncoder | None:
        """Plain-English alias for the 13-slot MHC TCR/KIR helix-rim encoder."""
        return self.q5_rim_encoder

    @property
    def mhc_receptor_rim_encoder(self) -> Q5RimEncoder | None:
        """Plain-English alias for the MHC helix-rim receptor-docking encoder."""
        return self.q5_rim_encoder

    @property
    def ms_encoder(self) -> SequenceEncoder | None:
        """Plain-English alias for the dedicated MHC-free mass-spec sequence encoder."""
        return self.ms_backbone

    @property
    def protein_encoder(self) -> ProteinPoolCNN | None:
        """Plain-English alias for the lightweight auxiliary protein summary encoder."""
        return self.aux_protein_encoder

    def _apply_boltzmann_kd(
        self,
        readout_mu: torch.Tensor,
        prior_bias: torch.Tensor,
        boltzmann_fe: torch.Tensor | None,
    ) -> torch.Tensor:
        """Couple per-register Boltzmann free energy into ``log10_kd``."""
        if not self.config.coupled_boltzmann_kd or boltzmann_fe is None:
            return readout_mu
        fe = boltzmann_fe.to(device=readout_mu.device, dtype=readout_mu.dtype)
        if self.config.register_free_energy_mode == "exact_equilibrium_partition":
            # M4a (res_b == 0): 100% equilibrium partition-function affinity.
            # M4b (res_b > 0): exact equilibrium partition + bounded residual (e.g. +-0.5 log10 nM)
            # for entropic/allosteric effects outside pairwise pocket energies.
            res_b = float(self.config.boltzmann_kd_residual_bound)
            if res_b > 0.0:
                return prior_bias + fe + res_b * torch.tanh((readout_mu - prior_bias) / res_b)
            return prior_bias + fe
        res_b = float(self.config.boltzmann_kd_residual_bound)
        if res_b > 0.0:
            return prior_bias + fe + res_b * torch.tanh((readout_mu - prior_bias) / res_b)
        return readout_mu + fe

    def _decode_binding_latent(self, z_bind: torch.Tensor) -> torch.Tensor:
        if self.binding_readout_mlp is not None:
            return z_bind + self.binding_readout_mlp(z_bind)
        return z_bind

    def _uses_bag_level_langmuir_floor(self) -> bool:
        """True when ``pi_bg`` and ``basal_logit`` are applied ONCE per peptide bag after LSE."""
        return (
            self.config.bag_agg_mode in ("bag_langmuir_logsumexp", "bag_locus_logsumexp")
            and self.config.presentation_binding_model == "langmuir_occupancy"
            and self.presentation_background_floor_logit is not None
            and self.presentation_basal_logit is not None
        )

    def _apply_bag_langmuir_floor(
        self, log_specific_rate: torch.Tensor, *, dtype: torch.dtype
    ) -> torch.Tensor:
        """Apply a single per-peptide background floor ``pi_bg`` and ``basal_logit`` once.

        Fixes the ``K * pi_bg`` non-binder floor inflation when summing ``K`` alleles in
        multi-allele diploid bags via ``logsumexp``:
        ``bag_logit = log(sum_{a in A} lambda_a + pi_bg) + basal_logit``.
        """
        assert (
            self.presentation_background_floor_logit is not None
            and self.presentation_basal_logit is not None
        )
        dev = log_specific_rate.device
        log_pi = (
            F.logsigmoid(self.presentation_background_floor_logit.float())
            .clamp(math.log(1e-4), math.log(0.15))
            .to(device=dev)
        )
        basal = self.presentation_basal_logit.float().to(device=dev)
        return (torch.logaddexp(log_specific_rate.float(), log_pi) + basal).to(dtype=dtype)

    def _calibrate_register_kds(
        self,
        binding_outputs: Mapping[str, Any],
        kd_u_mu: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Align per-register ``reg_cand_log_kd`` onto calibrated ``kd_u_mu`` in one place."""
        if (
            self.config.register_preserving_presentation
            and isinstance(binding_outputs.get("reg_cand_log_kd"), torch.Tensor)
            and isinstance(binding_outputs.get("reg_cand_valid"), torch.Tensor)
            and isinstance(binding_outputs.get("reg_cand_feat"), torch.Tensor)
            and isinstance(binding_outputs.get("boltzmann_fe"), torch.Tensor)
        ):
            kd_shift = (
                kd_u_mu - binding_outputs["boltzmann_fe"].to(dtype=kd_u_mu.dtype)
            ).unsqueeze(-1)
            return (
                binding_outputs["reg_cand_log_kd"].to(dtype=kd_u_mu.dtype) + kd_shift,
                binding_outputs["reg_cand_valid"],
                binding_outputs["reg_cand_feat"],
            )
        return None

    def _build_mhc_ectodomain_state(
        self,
        unique_mhc4d: Sequence[tuple[str, str, str | None, str | None]],
        enc_pooled: Mapping[str, torch.Tensor],
        *,
        mhc4d_surf_aa_ids: torch.Tensor | None,
        mhc4d_surf_ins: torch.Tensor | None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Compute 4-domain MHC ectodomain latents ``[U_mhc, d]`` + optional surface rim dict."""
        mhc_surf_u: dict[str, torch.Tensor] | None = None
        if self.groove_surface_encoder is not None:
            if mhc4d_surf_aa_ids is not None and mhc4d_surf_ins is not None:
                mhc_surf_u = self.groove_surface_encoder.forward_collated(
                    mhc4d_surf_aa_ids,
                    mhc4d_surf_ins,
                    None,
                    dtype=dtype,
                    top_drop_p=0.0,
                )
            else:
                mhc_surf_u = self.groove_surface_encoder(
                    [(m[0], m[1], None) for m in unique_mhc4d],
                    device=device,
                    dtype=dtype,
                    top_drop_p=0.0,
                )
            g1_u = mhc_surf_u["z_g1"]
            g2_u = mhc_surf_u["z_g2"]
        else:
            g1_u = torch.stack([enc_pooled[m[0]] for m in unique_mhc4d], dim=0)
            g2_u = torch.stack([enc_pooled[m[1]] for m in unique_mhc4d], dim=0)
        mhc_ectodomain_state = self.mhc_g_proj(torch.cat([g1_u, g2_u], dim=-1))
        zero_d = torch.zeros((int(self.config.d_model),), device=device, dtype=dtype)
        if any(m[2] is not None for m in unique_mhc4d):
            s1_u = torch.stack([enc_pooled[m[2]] if m[2] else zero_d for m in unique_mhc4d], dim=0)
            hs1 = torch.tensor(
                [1.0 if m[2] else 0.0 for m in unique_mhc4d], device=device, dtype=dtype
            ).unsqueeze(-1)
            mhc_ectodomain_state = mhc_ectodomain_state + hs1 * self.mhc_s1_proj(s1_u)
        if any(m[3] is not None for m in unique_mhc4d):
            s2_u = torch.stack([enc_pooled[m[3]] if m[3] else zero_d for m in unique_mhc4d], dim=0)
            hs2 = torch.tensor(
                [1.0 if m[3] else 0.0 for m in unique_mhc4d], device=device, dtype=dtype
            ).unsqueeze(-1)
            mhc_ectodomain_state = mhc_ectodomain_state + hs2 * self.mhc_s2_proj(s2_u)
        return mhc_ectodomain_state, mhc_surf_u

    def _score_ms_flyability(
        self,
        z_ms_fly: torch.Tensor,
        e_ms_base: torch.Tensor,
        b_ms_base: torch.Tensor,
        e_ms_mod: torch.Tensor,
        e_ms_charge: torch.Tensor,
        peptides: Sequence[str],
        ms_assay_uniq_keys: Sequence[tuple[tuple[str, str], ...]] | None,
        row_ms_assay_ids: torch.Tensor | None,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-source-of-truth Stage 4a MHC-free MS flyability readout + biophysics delta."""
        ms_logit, ms_lv = self.readout(
            z_ms_fly,
            e_ms_base,
            e_ms_mod + e_ms_charge,
            mod_bound=1.5,
            prior_bias=b_ms_base,
        )
        if (
            self.ms_biophys_layer is not None
            and ms_assay_uniq_keys is not None
            and row_ms_assay_ids is not None
        ):
            bio_d = self.ms_biophys_layer.forward_collated(
                peptides,
                ms_assay_uniq_keys,
                row_ms_assay_ids,
                device=device,
                dtype=dtype,
            )
            ms_logit = ms_logit + 2.0 * torch.tanh(bio_d / 2.0)
        return ms_logit, ms_lv

    def _score_stage3_candidates(
        self,
        *,
        sl_pair: torch.Tensor,
        sl_ctx: torch.Tensor,
        sl_m4: torch.Tensor,
        z_bind_u: torch.Tensor,
        z_proc_cyto: torch.Tensor,
        z_proc_endo: torch.Tensor | None,
        mhc_ecto_u: torch.Tensor,
        z_ctx: torch.Tensor,
        kd_u_mu: torch.Tensor,
        q1_cyto: torch.Tensor,
        q1_endo: torch.Tensor | None,
        c_endog: torch.Tensor,
        pair_op_det: torch.Tensor | None,
        e_pres: torch.Tensor,
        reg_kd_u: torch.Tensor | None,
        reg_val_u: torch.Tensor | None,
        reg_feat_u: torch.Tensor | None,
        erap_row_kinetics: dict[str, torch.Tensor] | None,
        erap_cand_t: torch.Tensor,
        dtype: torch.dtype,
    ) -> dict[str, torch.Tensor]:
        """Single-source-of-truth Stage 3 candidate presentation physics.

        Shared identically by ``forward_batch`` (positives + eval + panel) and
        ``forward_shared_bank_decoys`` (50:1 negatives), eliminating train/eval/decoy drift.
        """
        m_sl = int(sl_pair.numel())
        c_zbind = z_bind_u.index_select(0, sl_pair)
        c_zproc = z_proc_cyto.index_select(0, sl_ctx)
        c_zmhc = mhc_ecto_u.index_select(0, sl_m4)
        c_zctx = z_ctx.index_select(0, sl_ctx)
        c_kd = kd_u_mu.index_select(0, sl_pair)
        c_open = pair_op_det.index_select(0, sl_pair) if pair_op_det is not None else None
        c_open_gate = (
            _hard_deadzone_open_gate(c_open)
            if (self.config.openness_gated_pres_ctx and c_open is not None)
            else c_open
        )
        if z_proc_endo is not None and self.dual_proc_gate is not None:
            c_zproc_e = z_proc_endo.index_select(0, sl_ctx)
            g_endo_raw = self.dual_proc_gate(torch.cat([c_zmhc, c_zctx], dim=-1))
            if self.config.openness_gated_pres_ctx and c_open_gate is not None:
                op_g = c_open_gate.unsqueeze(-1)
                in_mid = ((op_g > 0.0) & (op_g < 1.0)).to(dtype=dtype)
                g_endo_mid = torch.sigmoid(g_endo_raw.float()).to(dtype=dtype)
                g_endo = (1.0 - in_mid) * op_g + in_mid * (0.5 * op_g + 0.5 * g_endo_mid)
            else:
                g_endo = torch.sigmoid(g_endo_raw).to(dtype=dtype)
            c_zproc = (1.0 - g_endo) * c_zproc + g_endo * c_zproc_e

        c_zproc_eff = c_endog.unsqueeze(-1) * c_zproc
        z_pres_base = self.pres_interact(c_zbind, c_zproc_eff, c_zmhc)
        z_pres_closed = self.pres_ctx_mod(z_pres_base, c_zctx)
        if self.pres_ctx_mod_open is not None and c_open_gate is not None:
            z_pres_open = self.pres_ctx_mod_open(z_pres_base, c_zctx)
            op_w = c_open_gate.unsqueeze(-1)
            surface_presentation_state = (1.0 - op_w) * z_pres_closed + op_w * z_pres_open
        else:
            surface_presentation_state = z_pres_closed

        use_bag_langmuir = self._uses_bag_level_langmuir_floor()
        if (
            self.config.register_preserving_presentation
            and reg_kd_u is not None
            and reg_val_u is not None
            and reg_feat_u is not None
        ):
            c_bind_loading_logit, kd_center, proc_scale = (
                self._compute_register_preserving_loading_logit(
                    reg_kd_u.index_select(0, sl_pair),
                    reg_val_u.index_select(0, sl_pair),
                    reg_feat_u.index_select(0, sl_pair),
                    c_zmhc=c_zmhc,
                    c_zctx=c_zctx,
                    c_endog=c_endog,
                    c_open=c_open,
                    dtype=dtype,
                    omit_background_floor=use_bag_langmuir,
                )
            )
        else:
            c_bind_loading_logit, kd_center, proc_scale = self._compute_binding_loading_logit(
                c_kd, c_open=c_open, dtype=dtype, omit_background_floor=use_bag_langmuir
            )

        c_q1_cyto = q1_cyto.index_select(0, sl_ctx)
        if q1_endo is not None and c_open_gate is not None:
            c_q1 = (1.0 - c_open_gate) * c_q1_cyto + c_open_gate * q1_endo.index_select(0, sl_ctx)
        else:
            c_q1 = c_q1_cyto
        c_pres_phys = c_bind_loading_logit + (c_endog * proc_scale * F.logsigmoid(c_q1))
        if self.erap_kinetics is not None and erap_row_kinetics is not None:
            c_erap_open = _hard_deadzone_open_gate(c_open) if c_open is not None else None
            c_erap_out = self.erap_kinetics.score_candidates(
                erap_row_kinetics,
                cand_row_t=erap_cand_t,
                c_kd=c_kd,
                kd_center=kd_center,
                c_endog=c_endog,
                c_open_gate=c_erap_open,
            )
            c_pres_phys = c_pres_phys + c_erap_out["delta_pres"]

        e_pres_exp = e_pres.unsqueeze(0).expand(m_sl, -1)
        c_delta_wt_raw, _ = self.readout(z_pres_base, e_pres_exp)
        c_delta_all_raw, c_pres_lv = self.readout(surface_presentation_state, e_pres_exp)
        wt_bound = float(self.config.pres_wt_delta_bound)
        wt_bound_open = float(self.config.pres_wt_delta_bound_open)
        if wt_bound_open > 0.0 and c_open is not None:
            wb_closed = wt_bound if wt_bound > 0.0 else 2.0
            wb_eff = ((1.0 - c_open) * wb_closed + c_open * wt_bound_open).clamp_min(1e-3)
            c_delta_wt = wb_eff * torch.tanh(c_delta_wt_raw / wb_eff)
        elif wt_bound > 0.0:
            c_delta_wt = wt_bound * torch.tanh(c_delta_wt_raw / wt_bound)
        else:
            c_delta_wt = c_delta_wt_raw
        c_delta_wt = c_endog * c_delta_wt
        c_delta_ctx = c_delta_all_raw - c_delta_wt_raw
        return {
            "c_pres_spec": c_pres_phys + c_delta_wt + c_delta_ctx,
            "c_pres_phys": c_pres_phys,
            "c_pres_lv": c_pres_lv,
            "surface_presentation_state": surface_presentation_state,
            "c_delta_wt": c_delta_wt,
            "kd_center": kd_center,
        }

    def _aggregate_stage3_bags(
        self,
        *,
        c_pres_spec: torch.Tensor,
        c_pres_phys_spec: torch.Tensor | None,
        cand_bag_t: torch.Tensor,
        cand_pair_t: torch.Tensor,
        cand_m4_t: torch.Tensor,
        n_bags: int,
        mhc_ectodomain_state: torch.Tensor,
        binding_outputs: Mapping[str, Any],
        row_thermal_temp_c: torch.Tensor | None,
        record_locus_reg: bool,
        dtype: torch.dtype,
    ) -> dict[str, torch.Tensor | None]:
        """Single-source-of-truth multi-allele bag aggregation + Langmuir floor + thermal melt."""
        dev = c_pres_spec.device
        bag_cnt = torch.zeros((n_bags,), device=dev, dtype=dtype).index_add_(
            0, cand_bag_t, torch.ones((c_pres_spec.size(0),), device=dev, dtype=dtype)
        )
        agg_mode = str(self.config.bag_agg_mode)
        use_bag_langmuir = self._uses_bag_level_langmuir_floor()
        c_pres_locus_bias: torch.Tensor | None = None
        if self.allele_locus_expr_prior is not None:
            c_pres_locus_bias = self._compute_bag_centered_locus_bias(
                mhc_ectodomain_state,
                cand_m4_t,
                cand_bag_t,
                n_bags,
                bag_cnt,
                record_reg=record_locus_reg,
            )
            c_pres_agg = c_pres_spec + c_pres_locus_bias
            c_pres_phys_agg = (
                c_pres_phys_spec + c_pres_locus_bias if c_pres_phys_spec is not None else None
            )
        else:
            c_pres_agg = c_pres_spec
            c_pres_phys_agg = c_pres_phys_spec

        bag_p, w_p = _aggregate_allele_bag_logits(c_pres_agg, cand_bag_t, n_bags, bag_cnt, agg_mode)
        bag_pp: torch.Tensor | None = None
        if c_pres_phys_agg is not None:
            bag_pp, _ = _aggregate_allele_bag_logits(
                c_pres_phys_agg, cand_bag_t, n_bags, bag_cnt, agg_mode
            )
        if use_bag_langmuir:
            bag_p = self._apply_bag_langmuir_floor(bag_p, dtype=dtype)
            c_pres_mu = self._apply_bag_langmuir_floor(c_pres_spec, dtype=dtype)
            c_pres_phys = (
                self._apply_bag_langmuir_floor(c_pres_phys_spec, dtype=dtype)
                if c_pres_phys_spec is not None
                else None
            )
            if bag_pp is not None:
                bag_pp = self._apply_bag_langmuir_floor(bag_pp, dtype=dtype)
        else:
            c_pres_mu = c_pres_spec
            c_pres_phys = c_pres_phys_spec

        c_thermal_log_surv, row_thermal_log_survival, w_p_therm = (
            self._apply_thermal_survival_to_bag(
                row_thermal_temp_c=row_thermal_temp_c,
                cand_row_t=cand_bag_t,
                cand_pair_t=cand_pair_t,
                cand_m4_t=cand_m4_t,
                c_pres_agg=c_pres_agg,
                bag_cnt=bag_cnt,
                n_bags=n_bags,
                binding_outputs=binding_outputs,
                mhc_ectodomain_state=mhc_ectodomain_state,
                dtype=dtype,
            )
        )
        if c_thermal_log_surv is not None and row_thermal_log_survival is not None:
            bag_p = bag_p + row_thermal_log_survival
            c_pres_mu = c_pres_mu + c_thermal_log_surv
            if c_pres_phys is not None:
                c_pres_phys = c_pres_phys + c_thermal_log_surv
            if bag_pp is not None:
                bag_pp = bag_pp + row_thermal_log_survival
            if w_p_therm is not None:
                w_p = w_p_therm

        return {
            "bag_cnt": bag_cnt,
            "bag_p": bag_p,
            "bag_pp": bag_pp,
            "w_p": w_p,
            "c_pres_mu": c_pres_mu,
            "c_pres_phys": c_pres_phys,
            "c_pres_agg": c_pres_agg,
            "c_pres_locus_bias": c_pres_locus_bias,
            "c_thermal_log_surv": c_thermal_log_surv,
            "row_thermal_log_survival": row_thermal_log_survival,
        }

    def _compute_binding_loading_logit(
        self,
        c_kd: torch.Tensor,
        *,
        c_open: torch.Tensor | None = None,
        dtype: torch.dtype,
        detach_params: bool = False,
        omit_background_floor: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map intrinsic binding affinity ``log10(Kd_nM)`` into surface-loading log-rate.

        Returns ``(binding_loading_logit, kd_center_log10_nm, proc_scale)``.

        - ``presentation_binding_model == "langmuir_occupancy"``: First-principles competitive
          Langmuir/Hill equilibrium binding occupancy plus a data-learned non-specific / MS
          background floor (Dalchau et al. 2011; Racle et al. 2019):
          ``theta_bind(Kd) = 1 / (1 + (Kd / loading_half_max_kd_nm)^h)``
          ``binding_loading_logit = log(theta_bind(Kd) + pi_bg) + basal_logit``
          Smoothly saturates on BOTH strong binders (``theta -> 1``) and non-binders
          (``theta -> pi_bg``) with zero hardcoded ``Kd`` thresholds.
        - ``presentation_binding_model == "linear"``: Legacy linear log-odds
          ``-slope * (log10_kd_eff - kd_center)``, with optional two-state non-specific binding
          dissociation constant ``nonspecific_binding_kd_nm`` (in nM, exact partition sum
          ``1/Kd_eff = 1/Kd + 1/Kd_nonspecific``) or deprecated ``pres_kd_nonbinder_cap``.
        """
        dev = c_kd.device
        p_slope = self.pres_kd_slope_raw.detach() if detach_params else self.pres_kd_slope_raw
        p_center = self.pres_kd_center.detach() if detach_params else self.pres_kd_center
        p_proc = self.pres_proc_scale_raw.detach() if detach_params else self.pres_proc_scale_raw
        if (
            self.config.topology_split_presentation
            and c_open is not None
            and self.pres_kd_slope_open_raw is not None
            and self.pres_kd_center_open is not None
            and self.pres_proc_scale_open_raw is not None
        ):
            p_slope_o = (
                self.pres_kd_slope_open_raw.detach()
                if detach_params
                else self.pres_kd_slope_open_raw
            )
            p_center_o = (
                self.pres_kd_center_open.detach() if detach_params else self.pres_kd_center_open
            )
            p_proc_o = (
                self.pres_proc_scale_open_raw.detach()
                if detach_params
                else self.pres_proc_scale_open_raw
            )
            kd_slope = (1.0 - c_open) * F.softplus(p_slope).to(
                device=dev, dtype=dtype
            ) + c_open * F.softplus(p_slope_o).to(device=dev, dtype=dtype)
            kd_center = (1.0 - c_open) * p_center.to(
                device=dev, dtype=dtype
            ) + c_open * p_center_o.to(device=dev, dtype=dtype)
            proc_scale = (1.0 - c_open) * F.softplus(p_proc).to(
                device=dev, dtype=dtype
            ) + c_open * F.softplus(p_proc_o).to(device=dev, dtype=dtype)
        else:
            kd_slope = F.softplus(p_slope).to(device=dev, dtype=dtype)
            kd_center = p_center.to(device=dev, dtype=dtype)
            proc_scale = F.softplus(p_proc).to(device=dev, dtype=dtype)

        if (
            self.config.presentation_binding_model == "langmuir_occupancy"
            and self.presentation_background_floor_logit is not None
            and self.presentation_basal_logit is not None
        ):
            ln10 = math.log(10.0)
            p_bg = (
                self.presentation_background_floor_logit.detach()
                if detach_params
                else self.presentation_background_floor_logit
            )
            p_basal = (
                self.presentation_basal_logit.detach()
                if detach_params
                else self.presentation_basal_logit
            )
            # Compute log(theta_bind + pi_bg) in FP32 for exact dynamic range across 1..1e6 nM
            hill_f = kd_slope.float()
            log_occ = -F.softplus(hill_f * ln10 * (c_kd.float() - kd_center.float()))
            if omit_background_floor:
                return log_occ.to(dtype=dtype), kd_center, proc_scale
            log_pi = F.logsigmoid(p_bg.float()).clamp(math.log(1e-4), math.log(0.15)).to(device=dev)
            binding_logit = (torch.logaddexp(log_occ, log_pi) + p_basal.float().to(device=dev)).to(
                dtype=dtype
            )
            return binding_logit, kd_center, proc_scale

        c_kd_eff = c_kd
        ns_kd_nm = float(self.config.nonspecific_binding_kd_nm)
        if ns_kd_nm > 0.0:
            ln10 = math.log(10.0)
            neg_ln_ns = torch.tensor(-ln10 * math.log10(ns_kd_nm), device=dev, dtype=torch.float32)
            c_kd_eff = (-torch.logaddexp(-ln10 * c_kd.float(), neg_ln_ns) / ln10).to(dtype=dtype)
        elif float(self.config.pres_kd_nonbinder_cap) > 0.0:
            kd_cap = float(self.config.pres_kd_nonbinder_cap)
            c_kd_eff = kd_cap - 0.5 * F.softplus(2.0 * (kd_cap - c_kd))
        return -kd_slope * (c_kd_eff - kd_center), kd_center, proc_scale

    def _compute_register_preserving_loading_logit(
        self,
        reg_log_kd: torch.Tensor,
        reg_valid: torch.Tensor,
        reg_feat: torch.Tensor,
        *,
        c_zmhc: torch.Tensor,
        c_zctx: torch.Tensor,
        c_endog: torch.Tensor,
        c_open: torch.Tensor | None = None,
        dtype: torch.dtype,
        omit_background_floor: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute register-preserving competitive loading & HLA-DM/context editing before pooling.

        Combines per-register competitive occupancy ``theta_k * exp(delta_edit_k)`` across valid
        registers with a single per-pair background floor ``pi_bg`` in log-space so non-binders
        have zero multi-register length inflation and 1-register peptides match exact Langmuir.
        """
        assert (
            self.reg_pres_base is not None
            and self.reg_pres_ctx_mod is not None
            and self.reg_pres_out is not None
        )
        dev = reg_log_kd.device
        m_b, k_reg, _ = reg_feat.shape
        if (
            self.config.topology_split_presentation
            and c_open is not None
            and self.pres_kd_slope_open_raw is not None
            and self.pres_kd_center_open is not None
            and self.pres_proc_scale_open_raw is not None
        ):
            kd_slope = (1.0 - c_open) * F.softplus(self.pres_kd_slope_raw).to(
                device=dev, dtype=dtype
            ) + c_open * F.softplus(self.pres_kd_slope_open_raw).to(device=dev, dtype=dtype)
            kd_center = (1.0 - c_open) * self.pres_kd_center.to(
                device=dev, dtype=dtype
            ) + c_open * self.pres_kd_center_open.to(device=dev, dtype=dtype)
            proc_scale = (1.0 - c_open) * F.softplus(self.pres_proc_scale_raw).to(
                device=dev, dtype=dtype
            ) + c_open * F.softplus(self.pres_proc_scale_open_raw).to(device=dev, dtype=dtype)
        else:
            kd_slope = F.softplus(self.pres_kd_slope_raw).to(device=dev, dtype=dtype)
            kd_center = self.pres_kd_center.to(device=dev, dtype=dtype)
            proc_scale = F.softplus(self.pres_proc_scale_raw).to(device=dev, dtype=dtype)

        # Pack strictly onto valid registers (4-8x fewer vectors on Class I/II shared-bank decoys!)
        # and hoist per-candidate c_zctx projections ONCE per candidate instead of k_reg times.
        vb, vr = torch.nonzero(reg_valid, as_tuple=True)
        delta_reg = torch.zeros((m_b, k_reg), device=dev, dtype=torch.float32)
        if vb.numel() > 0:
            rf_v = reg_feat[vb, vr].to(dtype=dtype)
            zm_v = c_zmhc.index_select(0, vb)
            reg_h_base = self.reg_pres_base(torch.cat((rf_v, zm_v), dim=-1))
            reg_h_all = self.reg_pres_ctx_mod(reg_h_base, c_zctx, vb)
            delta_wt_v = self.reg_pres_out(reg_h_base).squeeze(-1).float()
            delta_all_v = self.reg_pres_out(reg_h_all).squeeze(-1).float()
            endog_v = c_endog.float().index_select(0, vb)
            delta_v = 2.0 * torch.tanh(delta_wt_v / 2.0) * endog_v + (delta_all_v - delta_wt_v)
            delta_reg.index_put_((vb, vr), delta_v)

        slope_f = kd_slope.float().unsqueeze(-1) if kd_slope.ndim == 1 else kd_slope.float()
        center_f = kd_center.float().unsqueeze(-1) if kd_center.ndim == 1 else kd_center.float()
        if (
            self.config.presentation_binding_model == "langmuir_occupancy"
            and self.presentation_background_floor_logit is not None
            and self.presentation_basal_logit is not None
        ):
            ln10 = math.log(10.0)
            # Exact grand-canonical multi-register Langmuir/Hill occupancy on a single MHC groove:
            #   a_k = (Kd_50 / Kd_k)^h * exp(delta_edit_k), Z = sum_k a_k, theta = Z / (1 + Z)
            #   loading_logit = log(theta + pi_bg) + basal_logit
            log_a_k = -slope_f * ln10 * (reg_log_kd.float() - center_f) + delta_reg
            log_a_k = log_a_k.masked_fill(~reg_valid, -1e4)
            log_z = torch.logsumexp(log_a_k, dim=-1)
            log_occ_total = -F.softplus(-log_z)
            if omit_background_floor:
                return log_occ_total.to(dtype=dtype), kd_center, proc_scale
            log_pi = (
                F.logsigmoid(self.presentation_background_floor_logit.float())
                .clamp(math.log(1e-4), math.log(0.15))
                .to(device=dev)
            )
            binding_logit = (
                torch.logaddexp(log_occ_total, log_pi)
                + self.presentation_basal_logit.float().to(device=dev)
            ).to(dtype=dtype)
            return binding_logit, kd_center, proc_scale

        reg_kd_eff = reg_log_kd.float()
        ns_kd_nm = float(self.config.nonspecific_binding_kd_nm)
        if ns_kd_nm > 0.0:
            ln10 = math.log(10.0)
            neg_ln_ns = torch.tensor(-ln10 * math.log10(ns_kd_nm), device=dev, dtype=torch.float32)
            reg_kd_eff = -torch.logaddexp(-ln10 * reg_kd_eff, neg_ln_ns) / ln10
        elif float(self.config.pres_kd_nonbinder_cap) > 0.0:
            kd_cap = float(self.config.pres_kd_nonbinder_cap)
            reg_kd_eff = kd_cap - 0.5 * F.softplus(2.0 * (kd_cap - reg_kd_eff))
        log_eff_k = (-slope_f * (reg_kd_eff - center_f) + delta_reg).masked_fill(~reg_valid, -1e4)
        return torch.logsumexp(log_eff_k, dim=-1).to(dtype=dtype), kd_center, proc_scale

    def _compute_bag_centered_locus_bias(
        self,
        mhc_ectodomain_state: torch.Tensor,
        cand_mhc_idx: torch.Tensor,
        seg_ids: torch.Tensor,
        n_segs: int,
        bag_cnt: torch.Tensor,
        *,
        record_reg: bool = False,
    ) -> torch.Tensor:
        """Compute bag-centered relative locus log-abundance ``b_a - mean_{a' in A} b_{a'}``.

        Derived strictly from the 4-domain MHC ectodomain sequence state (zero allele-name
        sidecars) and bounded in ``[-2.5, +2.5]`` nats. Guaranteed exact ``0.0`` on
        monoallelic (``|A| = 1``) and single-locus IP bags while learning relative copy-number
        ratios (e.g. HLA-A/B vs HLA-C, HLA-DR vs HLA-DQ/DP) inside pan-locus multi-allele bags.
        """
        assert self.allele_locus_expr_prior is not None
        raw_pre = self.allele_locus_expr_prior(mhc_ectodomain_state).squeeze(-1)
        if self.config.bag_agg_mode == "bag_locus_logsumexp":
            raw_b = 2.5 * torch.tanh(raw_pre / 2.5)
            if record_reg and raw_pre.numel() > 0:
                rp_f = raw_pre.float()
                self._last_locus_prior_reg = rp_f.mean().pow(2) + 0.1 * rp_f.pow(2).mean()
        else:
            raw_b = 2.5 * torch.tanh(raw_pre)
        cand_b = raw_b.index_select(0, cand_mhc_idx)
        seg_sum = torch.zeros((n_segs,), device=cand_b.device, dtype=torch.float32).index_add_(
            0, seg_ids, cand_b.float()
        )
        seg_mean = seg_sum / bag_cnt.float().clamp_min(1.0)
        return (cand_b.float() - seg_mean.index_select(0, seg_ids)).to(dtype=cand_b.dtype)

    def _build_core_rel_pep_bank(
        self,
        peptides: Sequence[str],
        pair_ids: Sequence[int],
        enc_states: Mapping[str, torch.Tensor],
        binding_outputs: Mapping[str, Any] | None,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build detached per-residue peptide bank optionally tagged with core-relative coords."""
        b_n = len(peptides)
        d = int(self.config.d_model)
        max_p = max(max(len(p), 1) for p in peptides)
        p_bank = torch.zeros((b_n, max_p, d), device=device, dtype=dtype)
        p_pad = torch.ones((b_n, max_p), device=device, dtype=torch.bool)
        for row_j, pep_s in enumerate(peptides):
            st_p = enc_states[pep_s]
            if self.config.detach_q5_upstream:
                st_p = st_p.detach()
            lp_j = int(st_p.size(0))
            p_bank[row_j, :lp_j] = st_p.to(device=device, dtype=dtype)
            p_pad[row_j, :lp_j] = False

        if (
            self.recog_core_rel_pos is not None
            and binding_outputs is not None
            and isinstance(binding_outputs.get("expected_core_rel_slots"), torch.Tensor)
            and isinstance(binding_outputs.get("expected_core_rel_cont"), torch.Tensor)
        ):
            exp_slots = binding_outputs["expected_core_rel_slots"]
            exp_cont = binding_outputs["expected_core_rel_cont"]
            pi_t = torch.tensor(pair_ids, dtype=torch.long, device=device)
            s_sel = exp_slots.index_select(0, pi_t)
            c_sel = exp_cont.index_select(0, pi_t)
            if self.config.detach_q5_upstream:
                s_sel = s_sel.detach()
                c_sel = c_sel.detach()
            l_sel = int(s_sel.size(1))
            if l_sel > max_p:
                s_sel = s_sel[:, :max_p, :]
                c_sel = c_sel[:, :max_p, :]
            elif l_sel < max_p:
                s_sel = F.pad(s_sel, (0, 0, 0, max_p - l_sel))
                c_sel = F.pad(c_sel, (0, 0, 0, max_p - l_sel))
            valid_m = (~p_pad).to(dtype=dtype).unsqueeze(-1)
            cr_emb = self.recog_core_rel_pos(s_sel, c_sel, valid_mask=valid_m).to(dtype=dtype)
            p_bank = (p_bank + cr_emb) * valid_m
        return p_bank, p_pad

    def presentation_physics_summary(self) -> dict[str, float | str]:
        """Return plain-English presentation loading parameters in nanomolar (nM)."""
        with torch.no_grad():
            kd_half_nm = float(10.0 ** float(self.pres_kd_center.detach().float().item()))
            slope_v = float(F.softplus(self.pres_kd_slope_raw.detach().float()).item())
            proc_v = float(F.softplus(self.pres_proc_scale_raw.detach().float()).item())
            out: dict[str, float | str] = {
                "presentation_binding_model": str(self.config.presentation_binding_model),
                "loading_half_max_kd_nm": round(kd_half_nm, 2),
                "processing_log_scale": round(proc_v, 4),
            }
            if (
                self.config.presentation_binding_model == "langmuir_occupancy"
                and self.presentation_background_floor_logit is not None
                and self.presentation_basal_logit is not None
            ):
                pi_bg = float(
                    torch.sigmoid(self.presentation_background_floor_logit.detach().float())
                    .clamp(1e-4, 0.15)
                    .item()
                )
                basal = float(self.presentation_basal_logit.detach().float().item())
                kd_bg_nm = kd_half_nm * (pi_bg ** (-1.0 / max(slope_v, 0.1)))
                out["loading_hill_exponent"] = round(slope_v, 4)
                out["presentation_background_floor"] = round(pi_bg, 5)
                out["presentation_basal_logit"] = round(basal, 4)
                out["implied_background_transition_kd_nm"] = round(kd_bg_nm, 1)
            else:
                out["linear_log10_kd_slope"] = round(slope_v, 4)
                if float(self.config.nonspecific_binding_kd_nm) > 0.0:
                    out["nonspecific_binding_kd_nm"] = float(self.config.nonspecific_binding_kd_nm)
            return out

    def canonical_kd_from_q0(self, q0_out: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        """Single source of truth for canonical ``(log10_kd, log_var)`` from Q0 binding outputs."""
        z_bind_u: torch.Tensor = self._decode_binding_latent(q0_out["z_bind"])
        dev, dt = z_bind_u.device, z_bind_u.dtype
        e_kd = self.output_types.embed_canonical("ic50", device=dev, dtype=dt)
        b_kd = self.output_types.prior_bias("ic50", device=dev, dtype=dt)
        kd_mu, kd_lv = self.readout(
            z_bind_u, e_kd.unsqueeze(0).expand(z_bind_u.size(0), -1), prior_bias=b_kd
        )
        bfe = q0_out.get("boltzmann_fe")
        kd_mu = self._apply_boltzmann_kd(
            kd_mu, b_kd, bfe if isinstance(bfe, torch.Tensor) else None
        )
        return kd_mu, kd_lv

    def _apply_thermodynamic_half_life(
        self,
        hl_mu: torch.Tensor,
        z_b: torch.Tensor,
        b_hl: torch.Tensor,
        *,
        boltzmann_fe: torch.Tensor | None = None,
        kd_canon_mu: torch.Tensor | None = None,
        open_prob: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Anchor ``log10(half_life)`` thermodynamically to ``-log10(Kd)`` plus a kinetic residual.

        Reflects physical ``K_d = k_off / k_on`` and ``t_1/2 = ln(2) / k_off``: strong binding
        automatically lifts dissociation half-life across both Class I and sparse Class II assays,
        while ``z_bind`` and detector heads model ``k_on`` and assay-detector kinetic shifts.
        """
        if (
            not self.config.thermodynamic_half_life_anchor
            or self.hl_kd_slope_raw is None
            or self.hl_kd_center is None
        ):
            return hl_mu
        dev, dt = hl_mu.device, hl_mu.dtype
        if kd_canon_mu is None:
            e_kd = self.output_types.embed_canonical("dissociation_constant", device=dev, dtype=dt)
            b_kd = self.output_types.prior_bias("dissociation_constant", device=dev, dtype=dt)
            if z_b.ndim == 2:
                e_kd_in = e_kd.unsqueeze(0).expand(z_b.size(0), -1)
            else:
                e_kd_in = e_kd
            kd_raw, _ = self.readout(z_b, e_kd_in, prior_bias=b_kd)
            kd_c = self._apply_boltzmann_kd(kd_raw, b_kd, boltzmann_fe)
        else:
            kd_c = kd_canon_mu.to(device=dev, dtype=dt)
        bound = float(self.config.half_life_kinetic_residual_bound)
        b_hl_t = b_hl.to(device=dev, dtype=dt)
        if bound > 0.0:
            delta_kin = b_hl_t + bound * torch.tanh((hl_mu - b_hl_t) / bound)
        else:
            delta_kin = hl_mu
        slope = F.softplus(self.hl_kd_slope_raw).to(device=dev, dtype=dt)
        center = self.hl_kd_center.to(device=dev, dtype=dt)
        if self.hl_kd_center_open is not None and open_prob is not None:
            op_w = _hard_deadzone_open_gate(open_prob.detach().to(device=dev, dtype=dt))
            center = (1.0 - op_w) * center + op_w * self.hl_kd_center_open.to(device=dev, dtype=dt)
        return -slope * (kd_c - center) + delta_kin

    def _thermal_melt_tau(self, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Two-state Boltzmann thermal unfolding transition width ``tau_m`` (deg C, >= 1.0)."""
        if self.thermal_melt_tau_raw is not None:
            return (1.0 + F.softplus(self.thermal_melt_tau_raw.float())).to(
                device=device, dtype=dtype
            )
        return torch.tensor(4.0, device=device, dtype=dtype)

    def _apply_thermodynamic_thermal(
        self,
        td_raw: torch.Tensor,
        z_b: torch.Tensor,
        *,
        boltzmann_fe: torch.Tensor | None = None,
        kd_canon_mu: torch.Tensor | None = None,
        open_prob: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Anchor ``Td50`` (deg C) to ``log10(half_life)`` (and thus ``-log10(Kd)``) + residual.

        Closes the cross-assay stability chain ``Kd <-> half_life <-> Td50 <-> Tm`` so thermal
        denaturation (DSC, DSF, Jappe Td50, ZenoSWATH-DIA temperature ramps) transfers directly
        to/from kinetic dissociation half-life and equilibrium affinity.
        """
        if (
            not self.config.thermodynamic_thermal_anchor
            or self.td50_hl_slope_raw is None
            or self.td50_hl_center is None
        ):
            return td_raw * 25.0 + 50.0
        dev, dt = td_raw.device, td_raw.dtype
        e_hl = self.output_types.embed_canonical("half_life", device=dev, dtype=dt)
        b_hl = self.output_types.prior_bias("half_life", device=dev, dtype=dt)
        e_hl_in = e_hl.unsqueeze(0).expand(z_b.size(0), -1) if z_b.ndim == 2 else e_hl
        hl_raw, _ = self.readout(z_b, e_hl_in, prior_bias=b_hl)
        hl_c = self._apply_thermodynamic_half_life(
            hl_raw,
            z_b,
            b_hl,
            boltzmann_fe=boltzmann_fe,
            kd_canon_mu=kd_canon_mu,
            open_prob=open_prob,
        )
        slope = F.softplus(self.td50_hl_slope_raw).to(device=dev, dtype=dt)
        center = self.td50_hl_center.to(device=dev, dtype=dt)
        if self.td50_hl_center_open is not None and open_prob is not None:
            op_w = _hard_deadzone_open_gate(open_prob.detach().to(device=dev, dtype=dt))
            center = (1.0 - op_w) * center + op_w * self.td50_hl_center_open.to(
                device=dev, dtype=dt
            )
        bound = float(self.config.thermal_residual_bound)
        raw_c = td_raw * 25.0
        delta_therm = bound * torch.tanh(raw_c / bound) if bound > 0.0 else raw_c
        return 50.0 + slope * (hl_c - center) + delta_therm

    def _apply_thermal_survival_to_bag(
        self,
        *,
        row_thermal_temp_c: torch.Tensor | None,
        cand_row_t: torch.Tensor,
        cand_pair_t: torch.Tensor,
        cand_m4_t: torch.Tensor,
        c_pres_agg: torch.Tensor,
        bag_cnt: torch.Tensor,
        n_bags: int,
        binding_outputs: Mapping[str, Any],
        mhc_ectodomain_state: torch.Tensor,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Compute reference-normalized two-state Boltzmann pMHC thermal log-survival at ``T``.

        For each candidate ``(p, m)`` at temperature ``T`` (deg C):
            ``log S_rel(p, m; T) = log sigma((Tm(p, m) - T) / tau_m)
                                   - log sigma((Tm(p, m) - 37.0) / tau_m)``
        Exact ``0.0`` (and 0 GPU ops) when all rows are at physiological ``37 C`` or untagged.
        For multi-allele bags, returns the exact population-weighted log survival shift
        ``log(sum_a w_a(37 C) * S_rel(p, a; T))`` independent of any Langmuir background floor.
        """
        if row_thermal_temp_c is None or cand_row_t.numel() == 0:
            return None, None, None
        dev = c_pres_agg.device
        c_temp = row_thermal_temp_c.to(device=dev, dtype=torch.float32).index_select(0, cand_row_t)
        c_active = torch.isfinite(c_temp) & ((c_temp - 37.0).abs() > 1e-3)
        if not bool(c_active.any().item()):
            return None, None, None
        act_idx = torch.nonzero(c_active, as_tuple=False).squeeze(-1)
        k_act = int(act_idx.numel())
        pi_act = cand_pair_t.index_select(0, act_idx)
        mi_act = cand_m4_t.index_select(0, act_idx)
        pair_op = binding_outputs.get("pair_open_prob")
        op_act = (
            pair_op.detach().index_select(0, pi_act) if isinstance(pair_op, torch.Tensor) else None
        )
        pair_bfe = binding_outputs.get("boltzmann_fe")
        bfe_act = pair_bfe.index_select(0, pi_act) if isinstance(pair_bfe, torch.Tensor) else None
        kd_all = binding_outputs.get("log10_kd")
        kd_act = kd_all.index_select(0, pi_act) if isinstance(kd_all, torch.Tensor) else None
        tm_act, _ = self._predict_binding_or_stability_batch(
            ["tm"] * k_act,
            binding_outputs["z_bind"].index_select(0, pi_act),
            mhc_ectodomain_state.index_select(0, mi_act),
            assay_methods=[None] * k_act,
            contexts=[None] * k_act,
            open_prob=op_act,
            boltzmann_fe=bfe_act,
            kd_canon_mu=kd_act,
        )
        tau_m = self._thermal_melt_tau(device=dev, dtype=torch.float32)
        t_act = c_temp.index_select(0, act_idx)
        tm_f = tm_act.float()
        surv_act = F.logsigmoid((tm_f - t_act) / tau_m) - F.logsigmoid((tm_f - 37.0) / tau_m)
        c_surv = torch.zeros((int(cand_row_t.numel()),), device=dev, dtype=torch.float32)
        c_surv = c_surv.index_copy(0, act_idx, surv_act)

        lse_37, _ = _segment_logsumexp_and_softmax(c_pres_agg.float(), cand_row_t, n_bags)
        lse_t, w_t = _segment_logsumexp_and_softmax(c_pres_agg.float() + c_surv, cand_row_t, n_bags)
        bag_has_temp = torch.zeros((n_bags,), device=dev, dtype=torch.bool).index_put_(
            (cand_row_t.index_select(0, act_idx),),
            torch.ones((k_act,), device=dev, dtype=torch.bool),
        )
        bag_shift = torch.where(
            bag_has_temp & (bag_cnt > 0.5), lse_t - lse_37, torch.zeros_like(lse_37)
        )
        return c_surv.to(dtype=dtype), bag_shift.to(dtype=dtype), w_t.to(dtype=dtype)

    def _encode_core_rel_tcr_surface(
        self,
        peptides: Sequence[str],
        enc_states: Mapping[str, torch.Tensor],
        expected_core_rel_slots: torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Encode core-relative TCR-facing peptide surface (P4-P8 + Bulge) strictly in Stage 5.

        Uses detached per-residue peptide states and detached expected core-relative role
        weights (20 slots: ``P-5+..P-1, P1..P4, Bulge, P5..P9, P10..P14+``) plus dedicated
        Stage-5 AA embeddings (and optional 12-dim biophysical surface descriptors in
        ``core_rel_surface_physchem`` mode) so zero T-cell gradients leak upstream into Stage 0/1.
        """
        assert self.tcr_core_surf_aa_emb is not None and self.tcr_core_surf_proj is not None
        p_n = len(peptides)
        d = int(self.config.d_model)
        max_p = int(expected_core_rel_slots.size(1))
        aa_arr = np.zeros((p_n, max_p), dtype=np.int64)
        for i, pep in enumerate(peptides):
            b = np.frombuffer(pep[:max_p].encode("ascii"), dtype=np.uint8)
            aa_arr[i, : len(b)] = _AA_ASCII_LUT[b]
        aa_t = torch.from_numpy(aa_arr).to(device=device)
        aa_e = self.tcr_core_surf_aa_emb(aa_t).to(dtype=dtype)  # [P, L, 32]

        # Vectorized bucket gather from _PackedResidues (1 CUDA op/bucket vs 8,000 copy_ loops!)
        h_pep = torch.zeros((p_n, max_p, d), device=device, dtype=dtype)
        if isinstance(enc_states, _PackedResidues) and all(
            p in enc_states.locations for p in peptides
        ):
            by_bkt_tcr: dict[int, list[tuple[int, int]]] = {}
            for i, pep in enumerate(peptides):
                bi, ri = enc_states.locations[pep]
                by_bkt_tcr.setdefault(bi, []).append((i, ri))
            for bi, items in by_bkt_tcr.items():
                bkt_t = enc_states.buckets[bi]
                if self.config.detach_q5_upstream:
                    bkt_t = bkt_t.detach()
                w_use = min(int(bkt_t.size(1)), max_p)
                dst_idx = torch.tensor([i for i, _ in items], dtype=torch.long, device=device)
                src_idx = torch.tensor([ri for _, ri in items], dtype=torch.long, device=device)
                h_pep[dst_idx, :w_use] = bkt_t.index_select(0, src_idx)[:, :w_use].to(
                    device=device, dtype=dtype
                )
        else:
            for i, pep in enumerate(peptides):
                st_i = enc_states[pep]
                if self.config.detach_q5_upstream:
                    st_i = st_i.detach()
                lp_i = min(int(st_i.size(0)), max_p)
                h_pep[i, :lp_i] = st_i[:lp_i].to(device=device, dtype=dtype)

        slots_w = expected_core_rel_slots.detach().float()  # [P, L, 20]
        # TCR-facing central bulge & P4-P8: indices 8..13 = {P4, Bulge, P5, P6, P7, P8}
        w_tcr_raw = slots_w[:, :, 8:14].sum(dim=-1)
        w_tcr = (w_tcr_raw / w_tcr_raw.sum(dim=1, keepdim=True).clamp_min(1e-6)).to(dtype=dtype)
        # Full binding core P1..P9 + Bulge: indices 5..14
        w_core_raw = slots_w[:, :, 5:15].sum(dim=-1)
        w_core = (w_core_raw / w_core_raw.sum(dim=1, keepdim=True).clamp_min(1e-6)).to(dtype=dtype)

        h_tcr_pool = torch.einsum("pl,pld->pd", w_tcr, h_pep)
        aa_tcr_pool = torch.einsum("pl,pld->pd", w_tcr, aa_e)
        aa_core_pool = torch.einsum("pl,pld->pd", w_core, aa_e)
        parts: list[torch.Tensor] = [h_tcr_pool, aa_tcr_pool, aa_core_pool]

        if self.config.tcr_pep_surface_mode == "core_rel_surface_physchem":
            bio_tbl = get_aa_biophysics_table(device=device, dtype=dtype)
            bio_res = bio_tbl.index_select(0, aa_t.reshape(-1)).view(p_n, max_p, 12)
            # Flanking rim residues {P-2, P-1, P10, P11}: indices 3, 4, 15, 16
            w_flk_raw = slots_w[:, :, 3] + slots_w[:, :, 4] + slots_w[:, :, 15] + slots_w[:, :, 16]
            has_flk = (w_flk_raw.sum(dim=1, keepdim=True) > 1e-4).to(dtype=dtype)
            w_flk = (w_flk_raw / w_flk_raw.sum(dim=1, keepdim=True).clamp_min(1e-6)).to(dtype=dtype)
            parts.append(torch.einsum("pl,pld->pd", w_tcr, bio_res))
            parts.append(torch.einsum("pl,pld->pd", w_core, bio_res))
            parts.append(torch.einsum("pl,pld->pd", w_flk, bio_res) * has_flk)

        out = self.tcr_core_surf_proj(torch.cat(parts, dim=-1))
        bound = float(self.config.recog_pep_surface_bound)
        if bound > 0.0:
            out = bound * torch.tanh(out / bound)
        return out

    def _encode_recog_peptide_tcr_surface(
        self,
        peptides: Sequence[str],
        pos_w: torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Encode binding-register-aligned peptide core & central TCR-exposed bulge (Stage 5 only).

        Uses detached ``pos_w`` weights and dedicated Stage 5 amino-acid embeddings so zero T-cell
        gradients leak upstream into Stage 0/1 sequence or binding encoders.
        """
        assert self.recog_pep_aa_emb is not None and self.recog_pep_proj is not None
        p_n = len(peptides)
        max_p = int(pos_w.size(1))
        aa_arr = np.zeros((p_n, max_p), dtype=np.int64)
        for i, pep in enumerate(peptides):
            b = np.frombuffer(pep[:max_p].encode("ascii"), dtype=np.uint8)
            aa_arr[i, : len(b)] = _AA_ASCII_LUT[b]
        aa_t = torch.from_numpy(aa_arr).to(device=device)
        aa_e = self.recog_pep_aa_emb(aa_t).to(dtype=dtype)  # [P, max_p, d_aa]
        w = pos_w.detach().float()
        w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-6)
        t_idx = torch.arange(max_p, device=device, dtype=torch.float32).unsqueeze(0)
        center = (w * t_idx).sum(dim=1, keepdim=True)
        bulge_w = w * torch.exp(-0.5 * ((t_idx - center) / 1.8).pow(2))
        bulge_w = bulge_w / bulge_w.sum(dim=1, keepdim=True).clamp_min(1e-6)
        core_pool = torch.einsum("pl,pld->pd", w.to(dtype=dtype), aa_e)
        bulge_pool = torch.einsum("pl,pld->pd", bulge_w.to(dtype=dtype), aa_e)
        out = self.recog_pep_proj(torch.cat([core_pool, bulge_pool], dim=-1))
        bound = float(self.config.recog_pep_surface_bound)
        if bound > 0.0:
            out = bound * torch.tanh(out / bound)
        return out

    def _compute_recog_supply_anchor(
        self,
        kd_mu: torch.Tensor,
        pres_mu: torch.Tensor | None = None,
        *,
        is_endog: bool = False,
    ) -> torch.Tensor | None:
        """Causal biophysical supply term for Stage 5 recognition (zero exogenous/endogenous cliff).

        Both exogenous (peptide/multimer) and endogenous assays share the exact same detached
        binding baseline ``-s_kd * (log10_kd - c_kd)``; endogenous assays add only the bounded
        processing + APC loading delta above binding so delivery splits never induce a logit cliff.
        """
        if (
            not self.config.recog_supply_anchor
            or self.recog_kd_slope_raw is None
            or self.recog_kd_center is None
        ):
            return None
        kd_in = kd_mu.detach() if self.config.detach_q5_upstream else kd_mu
        dev, dt = kd_in.device, kd_in.dtype
        s_kd = F.softplus(self.recog_kd_slope_raw).to(device=dev, dtype=dt)
        c_kd = self.recog_kd_center.to(device=dev, dtype=dt)
        supply = -s_kd * (kd_in - c_kd)
        if is_endog and pres_mu is not None and self.recog_proc_lift_scale_raw is not None:
            pres_in = pres_mu.detach() if self.config.detach_q5_upstream else pres_mu
            bind_base, _, _ = self._compute_binding_loading_logit(
                kd_in, dtype=dt, detach_params=True
            )
            proc_load_delta = pres_in.to(device=dev, dtype=dt) - bind_base
            s_proc = F.softplus(self.recog_proc_lift_scale_raw).to(device=dev, dtype=dt)
            supply = supply + s_proc * (3.0 * torch.tanh(proc_load_delta / 3.0))
        return supply

    def _predict_binding_or_stability(
        self,
        ep: str,
        z_b: torch.Tensor,
        z_m: torch.Tensor,
        *,
        assay_method: Any = None,
        context: Any = None,
        override_head: str | None = None,
        open_prob: torch.Tensor | None = None,
        boltzmann_fe: torch.Tensor | None = None,
        kd_canon_mu: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-endpoint wrapper delegating strictly to ``_predict_binding_or_stability_batch``.

        Accepts either 1D ``(d,)`` or batched 2D ``(B, d)`` latent tensors so ``predict_panel``
        and ``forward_batch`` share one exact Cheng-Prusoff / thermodynamic-anchor implementation.
        """
        squeeze_1d = z_b.ndim == 1
        zb_2d = z_b.unsqueeze(0) if squeeze_1d else z_b
        zm_2d = z_m.unsqueeze(0) if z_m.ndim == 1 else z_m
        bsz = int(zb_2d.size(0))

        def _as_1d(t: torch.Tensor | None) -> torch.Tensor | None:
            if t is None:
                return None
            return t.unsqueeze(0) if t.ndim == 0 else t

        mu_b, lv_b = self._predict_binding_or_stability_batch(
            [ep] * bsz,
            zb_2d,
            zm_2d,
            assay_methods=[assay_method] * bsz,
            contexts=[context] * bsz,
            override_heads=([override_head] * bsz if override_head is not None else None),
            open_prob=_as_1d(open_prob),
            boltzmann_fe=_as_1d(boltzmann_fe),
            kd_canon_mu=_as_1d(kd_canon_mu),
        )
        if squeeze_1d:
            return mu_b.squeeze(0), lv_b.squeeze(0)
        return mu_b, lv_b

    def _predict_binding_or_stability_batch(
        self,
        endpoints: Sequence[str],
        z_b: torch.Tensor,
        z_m: torch.Tensor,
        *,
        assay_methods: Sequence[Any],
        contexts: Sequence[Any],
        override_heads: Sequence[str | None] | None = None,
        open_prob: torch.Tensor | None = None,
        boltzmann_fe: torch.Tensor | None = None,
        kd_canon_mu: torch.Tensor | None = None,
        _z_decoded: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single source of truth for equilibrium binding & kinetic/thermal stability readouts."""
        k_n = len(endpoints)
        dev, dt = z_b.device, z_b.dtype
        if k_n == 0:
            z0 = torch.zeros((0,), device=dev, dtype=dt)
            return z0, z0
        if not _z_decoded:
            z_b = self._decode_binding_latent(z_b)
        mod_b = float(self.config.binding_mod_bound)
        e_cont = self.output_types.embed_continuous_batch(
            contexts,
            device=dev,
            dtype=dt,
            strip_temperature_mask=[ep in ("tm", "td50", "half_life", "koff") for ep in endpoints],
        )

        # Always-on physical Arrhenius kinetic temperature shift on log10(half_life) & log10(k_off)
        # (Ea = 27.5 kcal/mol -> Ea / (2.303 * R) = 6010.2 K; exact 0.0 at 37 C or untagged,
        # +0.71 log10 at 26 C, +0.78 log10 at 25 C, +2.31 log10 at 4 C; works even unpaired!)
        def _arrhenius_hl_delta(sub_indices: Sequence[int]) -> torch.Tensor | None:
            shifts: list[float] = []
            any_nz = False
            for idx_i in sub_indices:
                t_c = ContinuousAssayModulator.extract_temperature_c(contexts[idx_i])
                if t_c is not None and abs(t_c - 37.0) > 1e-3:
                    t_k = max(250.0, min(400.0, float(t_c) + 273.15))
                    d_hl = max(-4.0, min(4.0, 6010.2 * ((1.0 / t_k) - (1.0 / 310.15))))
                    shifts.append(d_hl)
                    any_nz = True
                else:
                    shifts.append(0.0)
            if not any_nz:
                return None
            return torch.tensor(shifts, device=dev, dtype=dt)

        if not self.config.distinct_binding_assay_heads:
            e_t = torch.stack(
                [self.output_types.embed_canonical(ep, device=dev, dtype=dt) for ep in endpoints],
                dim=0,
            )
            b_t = torch.stack(
                [self.output_types.prior_bias(ep, device=dev, dtype=dt) for ep in endpoints],
                dim=0,
            )
            e_ep_d = torch.stack(
                [
                    self.output_types.embed_endpoint_delta(ep, device=dev, dtype=dt)
                    for ep in endpoints
                ],
                dim=0,
            )
            e_am = self.output_types.embed_assay_methods_batch(assay_methods, device=dev, dtype=dt)
            mu_v, lv_v = self.readout(
                z_b, e_t, e_ep_d + e_am + e_cont, mod_bound=mod_b, prior_bias=b_t
            )
            if self.config.thermodynamic_half_life_anchor and any(
                ep == "half_life" for ep in endpoints
            ):
                is_hl = torch.tensor(
                    [ep == "half_life" for ep in endpoints], dtype=torch.bool, device=dev
                )
                hl_anchored = self._apply_thermodynamic_half_life(
                    mu_v,
                    z_b,
                    b_t,
                    boltzmann_fe=boltzmann_fe,
                    kd_canon_mu=kd_canon_mu,
                    open_prob=open_prob,
                )
                mu_v = torch.where(is_hl, hl_anchored, mu_v)
            if any(ep in ("half_life", "koff") for ep in endpoints):
                arrh_all = _arrhenius_hl_delta(range(k_n))
                if arrh_all is not None:
                    sgn = torch.tensor(
                        [
                            1.0 if ep == "half_life" else (-1.0 if ep == "koff" else 0.0)
                            for ep in endpoints
                        ],
                        device=dev,
                        dtype=dt,
                    )
                    mu_v = mu_v + sgn * arrh_all
            if any(ep in ("tm", "td50") for ep in endpoints):
                is_c = torch.tensor(
                    [ep in ("tm", "td50") for ep in endpoints], dtype=torch.bool, device=dev
                )
                td_anchored = self._apply_thermodynamic_thermal(
                    mu_v,
                    z_b,
                    boltzmann_fe=boltzmann_fe,
                    kd_canon_mu=kd_canon_mu,
                    open_prob=open_prob,
                )
                mu_v = torch.where(is_c, td_anchored, mu_v)
            return mu_v, lv_v

        # Distinct physical binding & stability heads: partition into compact vectorized groups
        idx_parts: list[list[int]] = []
        mu_parts: list[torch.Tensor] = []
        lv_parts: list[torch.Tensor] = []

        g_qual: list[int] = []
        g_aff_by_head: dict[str, list[int]] = {}
        g_hl: list[tuple[int, str]] = []
        g_td50: list[int] = []
        g_tm: list[int] = []
        g_koff: list[int] = []
        g_kon: list[int] = []

        for i, ep in enumerate(endpoints):
            ov_h = override_heads[i] if override_heads is not None else None
            if ep in DEFAULT_BINDING_ENDPOINTS or ep == "affinity_mixed":
                hd = ov_h or resolve_binding_output_head(ep, assay_methods[i])
                if hd == "qualitative_binding":
                    g_qual.append(i)
                else:
                    g_aff_by_head.setdefault(hd, []).append(i)
            elif ep == "half_life":
                g_hl.append((i, ov_h or resolve_stability_output_head(ep, assay_methods[i])))
            elif ep == "td50":
                g_td50.append(i)
            elif ep == "tm":
                g_tm.append(i)
            elif ep == "koff":
                g_koff.append(i)
            elif ep == "kon":
                g_kon.append(i)
            else:
                raise ValueError(f"Unsupported binding/stability endpoint: {ep!r}")

        if g_qual:
            ii = torch.tensor(g_qual, dtype=torch.long, device=dev)
            e_t = (
                self.output_types.embed_canonical("qualitative_binding", device=dev, dtype=dt)
                .unsqueeze(0)
                .expand(len(g_qual), -1)
            )
            e_am = self.output_types.embed_assay_methods_batch(
                [assay_methods[i] for i in g_qual], device=dev, dtype=dt
            )
            q_mu, q_lv = self.readout(
                z_b.index_select(0, ii), e_t, e_am + e_cont.index_select(0, ii), mod_bound=mod_b
            )
            idx_parts.append(g_qual)
            mu_parts.append(q_mu)
            lv_parts.append(q_lv)

        if g_aff_by_head:
            aff_all_idx = [i for grp in g_aff_by_head.values() for i in grp]
            ii_all = torch.tensor(aff_all_idx, dtype=torch.long, device=dev)
            e_kd = (
                self.output_types.embed_canonical("dissociation_constant", device=dev, dtype=dt)
                .unsqueeze(0)
                .expand(len(aff_all_idx), -1)
            )
            b_kd = self.output_types.prior_bias("dissociation_constant", device=dev, dtype=dt)
            e_cont_aff = e_cont.index_select(0, ii_all)
            base_mu, base_lv = self.readout(
                z_b.index_select(0, ii_all),
                e_kd,
                e_cont_aff,
                mod_bound=0.5,
                prior_bias=b_kd,
            )
            if (
                self.config.register_free_energy_mode == "exact_equilibrium_partition"
                and boltzmann_fe is not None
            ):
                base_mu_nomod, _ = self.readout(
                    z_b.index_select(0, ii_all),
                    e_kd,
                    None,
                    mod_bound=0.5,
                    prior_bias=b_kd,
                )
                cont_delta = base_mu - base_mu_nomod
                base_mu = (
                    self._apply_boltzmann_kd(
                        base_mu_nomod,
                        b_kd,
                        boltzmann_fe.index_select(0, ii_all),
                    )
                    + cont_delta
                )
            else:
                base_mu = self._apply_boltzmann_kd(
                    base_mu,
                    b_kd,
                    boltzmann_fe.index_select(0, ii_all) if boltzmann_fe is not None else None,
                )
            pos = 0
            for hd, grp in g_aff_by_head.items():
                m_cnt = len(grp)
                sub_mu = base_mu[pos : pos + m_cnt]
                sub_lv = base_lv[pos : pos + m_cnt]
                pos += m_cnt
                if self.aff_assay_offset is not None and hd in self.aff_assay_offset:
                    gi = torch.tensor(grp, dtype=torch.long, device=dev)
                    zm_g = z_m.index_select(0, gi)
                    off_m = self.aff_assay_offset[hd](zm_g)
                    bound_c = float(AFFINITY_ASSAY_OFFSET_BOUNDS[hd])
                    if (
                        self.config.topology_gated_aff_offset
                        and self.aff_assay_offset_open is not None
                        and hd in self.aff_assay_offset_open
                        and open_prob is not None
                    ):
                        off_o = self.aff_assay_offset_open[hd](zm_g)
                        bound_o = (
                            float(self.config.aff_fluor_open_bound)
                            if hd == "ic50_fluor_purified"
                            else bound_c
                        )
                        op_g = open_prob.index_select(0, gi).to(device=dev, dtype=dt)
                        mu_shift = (1.0 - op_g) * (bound_c * torch.tanh(off_m[..., 0])) + op_g * (
                            bound_o * torch.tanh(off_o[..., 0])
                        )
                        lv_off = (1.0 - op_g) * off_m[..., 1] + op_g * off_o[..., 1]
                        pep_b: float | torch.Tensor = (1.0 - op_g) * 0.5 + op_g * (
                            0.25 if hd == "ic50_fluor_purified" else 0.5
                        )
                    else:
                        mu_shift = bound_c * torch.tanh(off_m[..., 0])
                        lv_off = off_m[..., 1]
                        pep_b = 0.5
                    if self.aff_assay_pep_offset is not None and hd in self.aff_assay_pep_offset:
                        off_p = self.aff_assay_pep_offset[hd](z_b.index_select(0, gi)).squeeze(-1)
                        mu_shift = mu_shift + pep_b * torch.tanh(off_p)
                    sub_mu = sub_mu + mu_shift
                    sub_lv = 2.0 * torch.tanh((sub_lv + lv_off) / 2.0)
                elif hd == "affinity_mixed" and self.mixed_affinity_log_var_delta is not None:
                    lv_nuis = self.mixed_affinity_log_var_delta.to(device=dev, dtype=dt).clamp(
                        -4.0, 1.5
                    )
                    sub_lv = torch.logaddexp(sub_lv, lv_nuis).clamp(-2.0, 2.0)
                idx_parts.append(grp)
                mu_parts.append(sub_mu)
                lv_parts.append(sub_lv)

        if g_hl:
            r_ids = [x[0] for x in g_hl]
            ii = torch.tensor(r_ids, dtype=torch.long, device=dev)
            e_hl0 = self.output_types.embed_canonical("half_life", device=dev, dtype=dt)
            b_hl0 = self.output_types.prior_bias("half_life", device=dev, dtype=dt)
            if self.stab_head_emb is not None and self.stab_head_bias is not None:
                e_hl = torch.stack(
                    [
                        (
                            e_hl0 + self.stab_head_emb[sh].to(device=dev, dtype=dt)
                            if sh in self.stab_head_emb
                            else e_hl0
                        )
                        for _, sh in g_hl
                    ],
                    dim=0,
                )
                b_hl = torch.stack(
                    [
                        (
                            b_hl0 + self.stab_head_bias[sh].to(device=dev, dtype=dt)
                            if sh in self.stab_head_bias
                            else b_hl0
                        )
                        for _, sh in g_hl
                    ],
                    dim=0,
                )
                if (
                    self.config.topology_gated_stab_offset
                    and self.stab_head_emb_open is not None
                    and self.stab_head_bias_open is not None
                    and open_prob is not None
                ):
                    op_hl = open_prob.index_select(0, ii).to(device=dev, dtype=dt)
                    z_e0 = torch.zeros_like(e_hl0)
                    z_b0 = torch.zeros_like(b_hl0)
                    e_open_d = torch.stack(
                        [
                            (
                                self.stab_head_emb_open[sh].to(device=dev, dtype=dt)
                                if sh in self.stab_head_emb_open
                                else z_e0
                            )
                            for _, sh in g_hl
                        ],
                        dim=0,
                    )
                    b_open_d = torch.stack(
                        [
                            (
                                self.stab_head_bias_open[sh].to(device=dev, dtype=dt)
                                if sh in self.stab_head_bias_open
                                else z_b0
                            )
                            for _, sh in g_hl
                        ],
                        dim=0,
                    )
                    e_hl = e_hl + op_hl.unsqueeze(-1) * e_open_d
                    b_hl = b_hl + op_hl * b_open_d
            else:
                e_hl = e_hl0.unsqueeze(0).expand(len(r_ids), -1)
                b_hl = b_hl0
            h_mu, h_lv = self.readout(
                z_b.index_select(0, ii),
                e_hl,
                e_cont.index_select(0, ii),
                mod_bound=0.5,
                prior_bias=b_hl,
            )
            h_mu = self._apply_thermodynamic_half_life(
                h_mu,
                z_b.index_select(0, ii),
                b_hl,
                boltzmann_fe=boltzmann_fe.index_select(0, ii) if boltzmann_fe is not None else None,
                kd_canon_mu=kd_canon_mu.index_select(0, ii) if kd_canon_mu is not None else None,
                open_prob=open_prob.index_select(0, ii) if open_prob is not None else None,
            )
            arrh_hl = _arrhenius_hl_delta(r_ids)
            if arrh_hl is not None:
                h_mu = h_mu + arrh_hl
            idx_parts.append(r_ids)
            mu_parts.append(h_mu)
            lv_parts.append(h_lv)

        if g_td50:
            ii = torch.tensor(g_td50, dtype=torch.long, device=dev)
            e_td = (
                self.output_types.embed_canonical("td50", device=dev, dtype=dt)
                .unsqueeze(0)
                .expand(len(g_td50), -1)
            )
            b_td = self.output_types.prior_bias("td50", device=dev, dtype=dt)
            e_am = self.output_types.embed_assay_methods_batch(
                [assay_methods[i] for i in g_td50], device=dev, dtype=dt
            )
            zb_td = z_b.index_select(0, ii)
            td_mu, td_lv = self.readout(
                zb_td,
                e_td,
                e_am + e_cont.index_select(0, ii),
                mod_bound=mod_b,
                prior_bias=b_td,
            )
            td_c = self._apply_thermodynamic_thermal(
                td_mu,
                zb_td,
                boltzmann_fe=boltzmann_fe.index_select(0, ii) if boltzmann_fe is not None else None,
                kd_canon_mu=kd_canon_mu.index_select(0, ii) if kd_canon_mu is not None else None,
                open_prob=open_prob.index_select(0, ii) if open_prob is not None else None,
            )
            idx_parts.append(g_td50)
            mu_parts.append(td_c)
            lv_parts.append(td_lv)

        if g_tm:
            ii = torch.tensor(g_tm, dtype=torch.long, device=dev)
            td_mu, td_lv = self._predict_binding_or_stability_batch(
                ["td50"] * len(g_tm),
                z_b.index_select(0, ii),
                z_m.index_select(0, ii),
                assay_methods=[assay_methods[i] for i in g_tm],
                contexts=[contexts[i] for i in g_tm],
                open_prob=open_prob.index_select(0, ii) if open_prob is not None else None,
                boltzmann_fe=boltzmann_fe.index_select(0, ii) if boltzmann_fe is not None else None,
                kd_canon_mu=kd_canon_mu.index_select(0, ii) if kd_canon_mu is not None else None,
                _z_decoded=True,
            )
            e_tm = (
                self.output_types.embed_canonical("tm", device=dev, dtype=dt)
                .unsqueeze(0)
                .expand(len(g_tm), -1)
            )
            tm_delta, tm_lv = self.readout(
                z_b.index_select(0, ii), e_tm, e_cont.index_select(0, ii), mod_bound=0.5
            )
            idx_parts.append(g_tm)
            mu_parts.append(td_mu + 10.0 * torch.tanh(tm_delta / 10.0))
            lv_parts.append(0.5 * (td_lv + tm_lv))

        if g_koff:
            ii = torch.tensor(g_koff, dtype=torch.long, device=dev)
            hl_mu, hl_lv = self._predict_binding_or_stability_batch(
                ["half_life"] * len(g_koff),
                z_b.index_select(0, ii),
                z_m.index_select(0, ii),
                assay_methods=[assay_methods[i] for i in g_koff],
                contexts=[contexts[i] for i in g_koff],
                open_prob=open_prob.index_select(0, ii) if open_prob is not None else None,
                boltzmann_fe=boltzmann_fe.index_select(0, ii) if boltzmann_fe is not None else None,
                kd_canon_mu=kd_canon_mu.index_select(0, ii) if kd_canon_mu is not None else None,
                _z_decoded=True,
            )
            e_ko = (
                self.output_types.embed_canonical("koff", device=dev, dtype=dt)
                .unsqueeze(0)
                .expand(len(g_koff), -1)
            )
            ko_delta, ko_lv = self.readout(
                z_b.index_select(0, ii), e_ko, e_cont.index_select(0, ii), mod_bound=0.5
            )
            idx_parts.append(g_koff)
            mu_parts.append((_LN2_OVER_60_LOG10 - hl_mu) + 1.5 * torch.tanh(ko_delta / 1.5))
            lv_parts.append(0.5 * (hl_lv + ko_lv))

        if g_kon:
            ii = torch.tensor(g_kon, dtype=torch.long, device=dev)
            ko_mu, ko_lv = self._predict_binding_or_stability_batch(
                ["koff"] * len(g_kon),
                z_b.index_select(0, ii),
                z_m.index_select(0, ii),
                assay_methods=[assay_methods[i] for i in g_kon],
                contexts=[contexts[i] for i in g_kon],
                open_prob=open_prob.index_select(0, ii) if open_prob is not None else None,
                boltzmann_fe=boltzmann_fe.index_select(0, ii) if boltzmann_fe is not None else None,
                kd_canon_mu=kd_canon_mu.index_select(0, ii) if kd_canon_mu is not None else None,
                _z_decoded=True,
            )
            kd_mu, kd_lv = self._predict_binding_or_stability_batch(
                ["kd"] * len(g_kon),
                z_b.index_select(0, ii),
                z_m.index_select(0, ii),
                assay_methods=[assay_methods[i] for i in g_kon],
                contexts=[contexts[i] for i in g_kon],
                open_prob=open_prob.index_select(0, ii) if open_prob is not None else None,
                boltzmann_fe=boltzmann_fe.index_select(0, ii) if boltzmann_fe is not None else None,
                _z_decoded=True,
            )
            e_kn = (
                self.output_types.embed_canonical("kon", device=dev, dtype=dt)
                .unsqueeze(0)
                .expand(len(g_kon), -1)
            )
            kn_delta, kn_lv = self.readout(
                z_b.index_select(0, ii), e_kn, e_cont.index_select(0, ii), mod_bound=0.5
            )
            idx_parts.append(g_kon)
            mu_parts.append((ko_mu - kd_mu + 9.0) + 1.5 * torch.tanh(kn_delta / 1.5))
            lv_parts.append((ko_lv + kd_lv + kn_lv) / 3.0)

        flat_i = [i for grp in idx_parts for i in grp]
        all_m = torch.cat(mu_parts, dim=0).to(dtype=dt)
        all_l = torch.cat(lv_parts, dim=0).to(dtype=dt)
        inv_p = torch.empty((k_n,), dtype=torch.long, device=dev)
        inv_p[torch.tensor(flat_i, dtype=torch.long, device=dev)] = torch.arange(k_n, device=dev)
        return all_m.index_select(0, inv_p), all_l.index_select(0, inv_p)

    def _readout_ms_head(
        self,
        z_ms: torch.Tensor,
        output_types: str | Sequence[str],
        e_ms_mod: torch.Tensor,
        e_ms_charge: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Shared MS readout contract for ``forward_batch``, ``predict_panel``, and helpers.

        Always combines ``e_ms_mod + e_ms_charge`` (zero when charge is absent) and supplies
        the canonical ``prior_bias`` for every MS output head so batch and panel predictions
        cannot drift.
        """
        n = z_ms.size(0)
        dev, dt = z_ms.device, z_ms.dtype
        if isinstance(output_types, str):
            e_base = (
                self.output_types.embed_canonical(output_types, device=dev, dtype=dt)
                .unsqueeze(0)
                .expand(n, -1)
            )
            b_prior = self.output_types.prior_bias(output_types, device=dev, dtype=dt)
        else:
            e_base = torch.stack(
                [
                    self.output_types.embed_canonical(ep, device=dev, dtype=dt)
                    for ep in output_types
                ],
                dim=0,
            )
            b_prior = torch.stack(
                [self.output_types.prior_bias(ep, device=dev, dtype=dt) for ep in output_types],
                dim=0,
            )
        e_mod = e_ms_mod if e_ms_charge is None else (e_ms_mod + e_ms_charge)
        return self.readout(z_ms, e_base, e_mod, mod_bound=1.5, prior_bias=b_prior)

    def _combine_elution_intensity(
        self,
        pres_mu: torch.Tensor,
        pres_lv: torch.Tensor,
        ms_int_mu: torch.Tensor,
        ms_int_lv: torch.Tensor,
        paradigm: str | Sequence[str],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Shared elution-intensity composition ``(alpha * pres + ms_int, 0.5 * (lv_p + lv_m))``."""
        dev, dt = pres_mu.device, pres_mu.dtype
        if isinstance(paradigm, str):
            alpha = F.softplus(self.ms_int_pres_slope_raw[paradigm]).to(device=dev, dtype=dt)
        else:
            alpha = torch.stack(
                [
                    F.softplus(self.ms_int_pres_slope_raw[mp]).to(device=dev, dtype=dt)
                    for mp in paradigm
                ],
                dim=0,
            )
        return alpha * pres_mu + ms_int_mu, 0.5 * (pres_lv + ms_int_lv)

    def predict_ms_intensity_component(
        self,
        peptides: Sequence[str],
        *,
        paradigm: str = "unknown",
        ms_assay: Mapping[str, str] | None = None,
        precursor_charges: Sequence[int | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict strictly MHC-free MS intensity bias ``(mu, log_var)`` for a given paradigm.

        Uses distinct canonical readout heads ``elution_quantity_{dda,dia,targeted}`` (or
        marginalized ``elution_quantity``) parameterized by the 10 orthogonal low-rank
        ``MS_ASSAY_VOCAB`` axes and optional precursor charges via ``_readout_ms_head``.
        """
        dev = next(self.parameters()).device
        dt = next(self.parameters()).dtype
        n = len(peptides)
        if n == 0:
            z = torch.zeros((0,), device=dev, dtype=dt)
            return z, z
        z_ms = self._encode_ms_peptides(peptides)
        p_key = paradigm if paradigm in ("dda", "dia", "targeted") else "unknown"
        ep_q = f"elution_quantity_{p_key}" if p_key != "unknown" else "elution_quantity"
        e_mod = (
            self.output_types.embed_ms_assay(ms_assay, device=dev, dtype=dt)
            .unsqueeze(0)
            .expand(n, -1)
        )
        e_charge = (
            self.output_types.embed_precursor_charges_batch(precursor_charges, device=dev, dtype=dt)
            if precursor_charges is not None
            else None
        )
        return self._readout_ms_head(z_ms, ep_q, e_mod, e_charge)

    def _predict_panel_with_batch(
        self,
        rows: Sequence[Observation],
        *,
        receptors: Sequence[str | ReceptorInput] = STANDARD_RECEPTOR_BUNDLE,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Run deterministic eval-mode panel prediction and return the underlying batch dict."""
        return _predict_panel_with_batch_impl(self, rows, receptors=receptors)

    def predict_panel(
        self,
        rows: Sequence[Observation],
        *,
        receptors: Sequence[str | ReceptorInput] = STANDARD_RECEPTOR_BUNDLE,
        batch_size: int | None = None,
        use_autocast: bool = False,
    ) -> list[dict[str, Any]]:
        """Generate the complete simultaneous biological + assay output panel for every row."""
        return _predict_panel_impl(
            self,
            rows,
            receptors=receptors,
            batch_size=batch_size,
            use_autocast=use_autocast,
        )

    def _predict_panel_eval_body(
        self,
        rows: Sequence[Observation],
        *,
        receptors: Sequence[str | ReceptorInput] = STANDARD_RECEPTOR_BUNDLE,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        return _predict_panel_eval_body_impl(self, rows, receptors=receptors)

    def forward(
        self,
        rows: Sequence[Observation],
        *,
        receptors: Sequence[str | ReceptorInput] = STANDARD_RECEPTOR_BUNDLE,
        compute_receptors: bool = True,
    ) -> list[V8Prediction]:
        return _forward_observations_impl(
            self,
            rows,
            receptors=receptors,
            compute_receptors=compute_receptors,
        )

    @torch.inference_mode()
    def score_fast_bilinear_proxy(
        self,
        peptides: Sequence[str],
        unique_alleles: Sequence[Any],
    ) -> torch.Tensor | None:
        """Ultra-fast (<2 ms) raw-AA x IMGT-groove bilinear binding proxy ``[N_pep, U_al]``."""
        return _score_fast_bilinear_proxy_impl(self, peptides, unique_alleles)
