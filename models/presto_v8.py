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
from dataclasses import dataclass, field, replace
from functools import lru_cache
import math
from typing import Any, Mapping, Sequence
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from ..data.assay_measurement import AXES as ASSAY_AXES
from ..data.biology_sequences import (
    parse_intervention_name_and_sign,
    resolve_cytokine_sequences,
    resolve_enzyme_sequences,
    resolve_gene_sequences,
    resolve_intervention_sequences,
)
from ..data.ectodomain import STANDARD_RECEPTOR_BUNDLE, ReceptorInput, resolve_receptor
from ..data.modular import AA, SOURCE_LOCALIZATIONS, Observation
from .encoders import MSDualTerminusAdapter, SequenceEncoder
from .erap_kinetics import MechanisticERAPModule
from .lab_digestion import LabDigestionHead, is_mapp_proteasome_observation
from .execution_policy import (
    CUDA_GROUPED_MM_MAX_GROUPS,
    FixedBucketPadder,
    HardwareRuntimePlanner,
    TrainingExecutionPlan,
    V8CompileRegistry,
    probe_cuda_grouped_mm_autograd,
    resolve_binding_compute_policy,
)
from .register_layout import RegisterLayout, spans_for_length
from .binding_interfaces import (
    BINDING_ROLE_NAMES,
    VALID_PFR_POS_MODES,
    BidirectionalInducedFitBlock,
    CoreRelativePositionEncoder,
    DualTerminusEncoder,
    GlobalSummaryAdaLN,
    Groove3DRBFBias,
    GrooveCrossChainBlock,
    PFRGrooveRimAttention,
    PairformerMonotoneDPBindingHead,
    PairformerSinkhornBindingHead,
    RoPESelfAttentionBlock,
    build_imgt_groove_3d_tensors,
    build_imgt_groove_coords,
    compute_core_relative_template_features,
    get_aa_biophysics_table,
    get_cached_arange,
)
from .imgt_groove import (
    IMGT_AA_VOCAB_SIZE,
    VALID_V8_IMGT_GRID_MODES,
    align_groove_pan193_seqonly,
    init_imgt_core_groove_contact_logits,
    pan193_grid_specs,
    resolve_pan_grid_slots,
    tcr_kir_rim_grid_specs,
)
from .ms_assay import (
    MS_ASSAY_AXES,
    MS_ASSAY_VOCAB,
    MSAssayLayer,
    canonicalize_ms_assay_context,
    infer_ms_acquisition_paradigm,
)
from .presto_v6 import (
    DEFAULT_BINDING_ENDPOINTS,
    DEFAULT_CELL_TYPES,
    _PairBiasedCrossAttn,
    _SoftStructuralPocketExtractor,
    _segment_logsumexp_and_softmax,
    resolve_row_immune_species,
)

VALID_INTERACTION_MODES: tuple[str, ...] = (
    "concat_ffn",
    "add_proj",
    "hadamard_proj",
    "gated_add_hadamard",
)
VALID_Q0_ARCHS: tuple[str, ...] = (
    "pocket_extractor",
    "direct_xattn",
    "pair_contact",
    "poly_grid",
    "poly_grid_equiv",
    "poly_grid_geom_attn",
    "sliding_xattn",
    "sliding_softpocket",
    "sliding_softpocket_fixed",
    "sliding_bidirectional",
    "pairformer_monotone_dp",
    "pairformer_sinkhorn",
    "joint_transformer",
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


@lru_cache(maxsize=16384)
def _align_groove_indices_arrays(
    groove1: str, groove2: str, sel_idxs: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return cached numpy arrays ``(aa_ids, h1_cols, h1_qidx, h2_cols, h2_qidx, log1p_ins)``."""
    aa193, qh193, qi193, ins193 = align_groove_pan193_seqonly(groove1, groove2)
    n_g = len(sel_idxs)
    aa_arr = np.empty((n_g,), dtype=np.int64)
    ins_arr = np.empty((n_g,), dtype=np.float32)
    h1_cols: list[int] = []
    h1_qidx: list[int] = []
    h2_cols: list[int] = []
    h2_qidx: list[int] = []
    for col_i, src_i in enumerate(sel_idxs):
        if src_i < 0:
            aa_arr[col_i] = 20  # structural gap '-' for legacy retired columns
            ins_arr[col_i] = 0.0
            continue
        aa_arr[col_i] = aa193[src_i]
        ins_arr[col_i] = math.log1p(float(ins193[src_i]))
        qh = qh193[src_i]
        qi = qi193[src_i]
        if qh == 1 and qi >= 0:
            h1_cols.append(col_i)
            h1_qidx.append(qi)
        elif qh == 2 and qi >= 0:
            h2_cols.append(col_i)
            h2_qidx.append(qi)
    return (
        aa_arr,
        np.asarray(h1_cols, dtype=np.int64),
        np.asarray(h1_qidx, dtype=np.int64),
        np.asarray(h2_cols, dtype=np.int64),
        np.asarray(h2_qidx, dtype=np.int64),
        ins_arr,
    )


def _fourier_pos_embed(
    coords: torch.Tensor, d_model: int, *, max_freq: float = 100.0
) -> torch.Tensor:
    """Non-zero Step-0 sinusoidal/Fourier positional encoding for arbitrary continuous coords.

    ``coords`` has shape ``(..., K)``; returns ``(..., d_model)`` with unit-scale sin/cos
    features so residue & pocket positions are immediately distinguishable from Step 0.
    """
    k = coords.size(-1)
    n_pairs = max(1, d_model // (2 * k))
    freqs = torch.exp(
        torch.linspace(0.0, math.log(max_freq), n_pairs, device=coords.device, dtype=torch.float32)
    )
    angles = coords.float().unsqueeze(-1) * freqs  # (..., K, n_pairs)
    emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1).flatten(-2)
    if emb.size(-1) < d_model:
        pad = torch.zeros(
            (*emb.shape[:-1], d_model - emb.size(-1)), device=coords.device, dtype=torch.float32
        )
        emb = torch.cat([emb, pad], dim=-1)
    else:
        emb = emb[..., :d_model]
    return (emb * (1.0 / math.sqrt(float(k)))).to(dtype=coords.dtype)


class _PreLNJointBlock(nn.Module):
    """Standard Pre-LN Transformer block (native PyTorch SDPA / FlashAttention + SwiGLU)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff)
        self.w_up = nn.Linear(d_model, d_ff)
        self.w_down = nn.Linear(d_ff, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        sa, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop1(sa)
        fn = self.norm2(x)
        x = x + self.drop2(self.w_down(F.silu(self.w_gate(fn)) * self.w_up(fn)))
        return x


# Retain the length helper for register-level presentation callers.
_unified_spans_for_len = spans_for_length


class _PreLNCrossAttnBlock(nn.Module):
    """Standard Pre-LN Cross-Attention + Self-Attention + SwiGLU block (zero sidecars)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.q_norm = nn.LayerNorm(d_model)
        self.kv_norm = nn.LayerNorm(d_model)
        self.xattn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.sa_norm = nn.LayerNorm(d_model)
        self.sattn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop2 = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff)
        self.w_up = nn.Linear(d_model, d_ff)
        self.w_down = nn.Linear(d_ff, d_model)
        self.drop3 = nn.Dropout(dropout)
        self._compiled_xattn_batched: Any | None = None
        self._compiled_sattn_ffn: Any | None = None

    def enable_compiled_kernels(
        self, *, compile_fn: Any, mode: str = "default", dynamic: bool = True
    ) -> None:
        """Compile hot batched cross-attention & FFN kernels with zero state_dict key drift."""
        self._compiled_xattn_batched = compile_fn(
            self._forward_xattn_batched_impl, mode=mode, dynamic=dynamic
        )
        self._compiled_sattn_ffn = compile_fn(
            self._forward_sattn_ffn_impl, mode=mode, dynamic=dynamic
        )

    def precompute_kv(self, kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project unique-allele ``kv [U, K, d]`` once into ``(k_al, v_al)`` ``[U, H, K, dh]``."""
        u_n, k_len, d = kv.shape
        n_h = self.xattn.num_heads
        dh = d // n_h
        kv_n = self.kv_norm(kv)
        w_kv = self.xattn.in_proj_weight[d:]
        b_kv = self.xattn.in_proj_bias[d:] if self.xattn.in_proj_bias is not None else None
        kv_proj = F.linear(kv_n, w_kv, b_kv)
        k_al, v_al = kv_proj.chunk(2, dim=-1)
        k_al = k_al.view(u_n, k_len, n_h, dh).transpose(1, 2).contiguous()
        v_al = v_al.view(u_n, k_len, n_h, dh).transpose(1, 2).contiguous()
        return k_al, v_al

    def _forward_xattn_batched_impl(
        self,
        q: torch.Tensor,
        k_al: torch.Tensor,
        v_al: torch.Tensor,
        al_idx: torch.Tensor,
    ) -> torch.Tensor:
        bs, m_len, d = q.shape
        n_h = self.xattn.num_heads
        dh = d // n_h
        w_q = self.xattn.in_proj_weight[:d]
        b_q = self.xattn.in_proj_bias[:d] if self.xattn.in_proj_bias is not None else None
        q_proj = F.linear(self.q_norm(q), w_q, b_q)
        q_h = q_proj.view(bs, m_len, n_h, dh).transpose(1, 2)
        k_c = k_al.index_select(0, al_idx)
        v_c = v_al.index_select(0, al_idx)
        xa_h = F.scaled_dot_product_attention(
            q_h,
            k_c,
            v_c,
            dropout_p=self.xattn.dropout if self.training else 0.0,
        )
        xa = self.xattn.out_proj(xa_h.transpose(1, 2).reshape(bs, m_len, d))
        return q + self.drop1(xa)

    def forward_xattn_batched_kv(
        self,
        q: torch.Tensor,
        k_al: torch.Tensor,
        v_al: torch.Tensor,
        al_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Fully vectorized batched cross-attention across arbitrary allele indices (zero loops).

        Eliminates serial per-allele Python loops and ``.bincount().cpu().tolist()`` CUDA syncs
        while matching ``forward_xattn_shared_kv`` to FP32 1-ULP (#224).
        """
        fn = (
            self._compiled_xattn_batched
            if self._compiled_xattn_batched is not None
            else self._forward_xattn_batched_impl
        )
        return fn(q, k_al, v_al, al_idx)

    def forward_xattn_shared_kv(
        self, q: torch.Tensor, k_one: torch.Tensor, v_one: torch.Tensor
    ) -> torch.Tensor:
        """Exact zero-copy cross-attention of ``q [B, M, d]`` against shared ``[1, H, K, dh]``."""
        bs, m_len, d = q.shape
        n_h = self.xattn.num_heads
        dh = d // n_h
        w_q = self.xattn.in_proj_weight[:d]
        b_q = self.xattn.in_proj_bias[:d] if self.xattn.in_proj_bias is not None else None
        q_proj = F.linear(self.q_norm(q), w_q, b_q)
        q_h = q_proj.view(1, bs * m_len, n_h, dh).transpose(1, 2)
        xa_h = F.scaled_dot_product_attention(
            q_h,
            k_one,
            v_one,
            dropout_p=self.xattn.dropout if self.training else 0.0,
        )
        xa = self.xattn.out_proj(xa_h.transpose(1, 2).reshape(bs, m_len, d))
        return q + self.drop1(xa)

    def _forward_sattn_ffn_impl(self, q: torch.Tensor) -> torch.Tensor:
        bs, m_len, d = q.shape
        n_h = self.sattn.num_heads
        dh = d // n_h
        qn = self.sa_norm(q)
        qkv = F.linear(qn, self.sattn.in_proj_weight, self.sattn.in_proj_bias)
        q_s, k_s, v_s = qkv.chunk(3, dim=-1)
        q_s = q_s.view(bs, m_len, n_h, dh).transpose(1, 2)
        k_s = k_s.view(bs, m_len, n_h, dh).transpose(1, 2)
        v_s = v_s.view(bs, m_len, n_h, dh).transpose(1, 2)
        sa_h = F.scaled_dot_product_attention(
            q_s,
            k_s,
            v_s,
            dropout_p=self.sattn.dropout if self.training else 0.0,
        )
        sa = self.sattn.out_proj(sa_h.transpose(1, 2).reshape(bs, m_len, d))
        q = q + self.drop2(sa)
        fn = self.ffn_norm(q)
        q = q + self.drop3(self.w_down(F.silu(self.w_gate(fn)) * self.w_up(fn)))
        return q

    def forward_sattn_ffn(self, q: torch.Tensor) -> torch.Tensor:
        """Unmasked FlashAttention self-attention + SwiGLU FFN on full ``[B, M, d]`` cores."""
        fn = (
            self._compiled_sattn_ffn
            if self._compiled_sattn_ffn is not None
            else self._forward_sattn_ffn_impl
        )
        return fn(q)

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        q_pad_mask: torch.Tensor,
        kv_pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        qv = (~q_pad_mask).to(dtype=q.dtype).unsqueeze(-1)
        kv_n = self.kv_norm(kv)
        xa, _ = self.xattn(
            self.q_norm(q),
            kv_n,
            kv_n,
            key_padding_mask=kv_pad_mask,
            need_weights=False,
        )
        q = (q + self.drop1(xa)) * qv
        qn = self.sa_norm(q)
        sa, _ = self.sattn(qn, qn, qn, key_padding_mask=q_pad_mask, need_weights=False)
        q = (q + self.drop2(sa)) * qv
        fn = self.ffn_norm(q)
        q = (q + self.drop3(self.w_down(F.silu(self.w_gate(fn)) * self.w_up(fn)))) * qv
        return q


class _PairContactBlock(nn.Module):
    """All-pairs peptide x groove chemistry block (ZERO IMGT tables, ZERO 9-mer hardcoding).

    Breaks the 1/180 conserved-residue softmax dilution by computing a full ``L_p x L_g``
    multi-head residue-residue compatibility tensor ``C[b, h, i, j]`` with continuous
    positional coupling and extracting THREE complementary groove signals per peptide residue:
      1. Sharp favorable pocket contact: ``0.5 * logsumexp_j(2 * C)``
      2. Sharp steric/electrostatic clash: ``-0.5 * logsumexp_j(-2 * C)``
      3. Contact-weighted groove context: ``sum_j softmax_j(C) * V(g_j)``
    followed by Pre-LN peptide self-attention and SwiGLU FFN.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = int(d_model)
        h_cnt = 2 * int(n_heads) if (self.d_model % (2 * int(n_heads)) == 0) else int(n_heads)
        self.n_ch = h_cnt
        self.d_h = self.d_model // self.n_ch
        self.r_dim = max(16, self.d_model // 8)
        self.pos_r = 8

        self.p_norm = nn.LayerNorm(self.d_model)
        self.g_norm = nn.LayerNorm(self.d_model)
        self.to_u = nn.Linear(self.d_model, self.n_ch * self.r_dim, bias=False)
        self.to_v = nn.Linear(self.d_model, self.n_ch * self.r_dim, bias=False)
        self.pos_u = nn.Linear(self.d_model, self.n_ch * self.pos_r, bias=False)
        self.pos_v = nn.Linear(self.d_model, self.n_ch * self.pos_r, bias=False)
        self.to_val = nn.Linear(self.d_model, self.n_ch * self.d_h, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.stat_proj = nn.Sequential(
            nn.LayerNorm(2 * self.n_ch),
            nn.Linear(2 * self.n_ch, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.drop1 = nn.Dropout(dropout)

        self.sa_norm = nn.LayerNorm(self.d_model)
        self.sattn = nn.MultiheadAttention(self.d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop2 = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(self.d_model)
        self.w_gate = nn.Linear(self.d_model, d_ff)
        self.w_up = nn.Linear(self.d_model, d_ff)
        self.w_down = nn.Linear(d_ff, self.d_model)
        self.drop3 = nn.Dropout(dropout)

    def forward(
        self,
        p: torch.Tensor,
        g: torch.Tensor,
        p_pos_emb: torch.Tensor,
        g_pos_emb: torch.Tensor,
        p_pad_mask: torch.Tensor,
        g_pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        bs, lp, _ = p.shape
        lg = g.size(1)
        pv = (~p_pad_mask).to(dtype=p.dtype).unsqueeze(-1)
        pn = self.p_norm(p)
        gn = self.g_norm(g)

        u = self.to_u(pn).view(bs, lp, self.n_ch, self.r_dim)
        v = self.to_v(gn).view(bs, lg, self.n_ch, self.r_dim)
        pu = self.pos_u(p_pos_emb).view(bs, lp, self.n_ch, self.pos_r)
        pv_pos = self.pos_v(g_pos_emb).view(bs, lg, self.n_ch, self.pos_r)

        c_mat = torch.einsum("bihr,bjhr->bhij", u, v) * (1.0 / math.sqrt(float(self.r_dim)))
        c_mat = c_mat + torch.einsum("bihk,bjhk->bhij", pu, pv_pos) * (
            1.0 / math.sqrt(float(self.pos_r))
        )
        gm = g_pad_mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, L_g)
        c_f = c_mat.float()
        s_max = 0.5 * torch.logsumexp((2.0 * c_f).masked_fill(gm, -1e4), dim=-1)  # (B, H, L_p)
        s_min = -0.5 * torch.logsumexp((-2.0 * c_f).masked_fill(gm, -1e4), dim=-1)
        stats = torch.cat([s_max.transpose(1, 2), s_min.transpose(1, 2)], dim=-1).to(dtype=p.dtype)

        attn = F.softmax(c_f.masked_fill(gm, -1e4), dim=-1).to(dtype=p.dtype)
        val_g = self.to_val(gn).view(bs, lg, self.n_ch, self.d_h)
        ctx = self.out_proj(torch.einsum("bhij,bjhd->bihd", attn, val_g).reshape(bs, lp, -1))
        p = (p + self.drop1(ctx + self.stat_proj(stats))) * pv

        qn = self.sa_norm(p)
        sa, _ = self.sattn(qn, qn, qn, key_padding_mask=p_pad_mask, need_weights=False)
        p = (p + self.drop2(sa)) * pv
        fn = self.ffn_norm(p)
        p = (p + self.drop3(self.w_down(F.silu(self.w_gate(fn)) * self.w_up(fn)))) * pv
        return p


class _PolyGridBlock(nn.Module):
    """Direct L_p x M (M=64) bilinear peptide-groove interaction block (ZERO IMGT tables).

    Resamples any-length (groove1, groove2) onto M=64 localized continuous coordinates
    (32 per chain, sigma ~ 1.5 residues), computes direct multi-channel bilinear contact
    energies ``E[b, i, k, h]`` for every peptide residue i and every groove slot k with
    ZERO 1/180 softmax dilution and ZERO additive peptide bypass, then refines across
    peptide length with Pre-LN self-attention + SwiGLU.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        n_grid: int = 64,
        n_ch: int = 4,
        equiv_register_conv: bool = False,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_grid = int(n_grid)
        self.n_ch = int(n_ch)
        self.equiv_register_conv = bool(equiv_register_conv)
        self.r_dim = max(24, self.d_model // 4)

        self.p_norm = nn.LayerNorm(self.d_model)
        self.g_norm = nn.LayerNorm(self.d_model)
        self.to_u = nn.Linear(self.d_model, self.n_ch * self.r_dim, bias=False)
        self.to_v = nn.Linear(self.d_model, self.n_ch * self.r_dim, bias=False)
        # Direct per-slot projection: every groove slot k has its own unblurred weight!
        self.slot_proj = nn.Linear(self.n_grid * self.n_ch, self.d_model)
        if self.equiv_register_conv:
            # Shift-equivariant multi-pocket register scan over E[b, i, k*h]:
            # d=1 (i-2..i+2) + d=2 (i-4, i-2, i, i+2, i+4) reads all anchor spacings jointly!
            r_reg = max(32, self.d_model // 2)
            self.reg_bottleneck: nn.Linear | None = nn.Linear(self.n_grid * self.n_ch, r_reg)
            self.reg_conv_d1: nn.Conv1d | None = nn.Conv1d(
                r_reg, self.d_model, kernel_size=5, padding=2, dilation=1
            )
            self.reg_conv_d2: nn.Conv1d | None = nn.Conv1d(
                r_reg, self.d_model, kernel_size=5, padding=4, dilation=2
            )
        else:
            self.reg_bottleneck = None
            self.reg_conv_d1 = None
            self.reg_conv_d2 = None
        self.int_norm = nn.LayerNorm(self.d_model)
        self.drop1 = nn.Dropout(dropout)

        self.sa_norm = nn.LayerNorm(self.d_model)
        self.sattn = nn.MultiheadAttention(self.d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop2 = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(self.d_model)
        self.w_gate = nn.Linear(self.d_model, d_ff)
        self.w_up = nn.Linear(self.d_model, d_ff)
        self.w_down = nn.Linear(d_ff, self.d_model)
        self.drop3 = nn.Dropout(dropout)

    def forward(
        self,
        p: torch.Tensor,
        g_grid: torch.Tensor,
        p_pad_mask: torch.Tensor,
        *,
        first_layer: bool = False,
    ) -> torch.Tensor:
        bs, lp, _ = p.shape
        pv = (~p_pad_mask).to(dtype=p.dtype).unsqueeze(-1)
        u = self.to_u(self.p_norm(p)).view(bs, lp, self.n_ch, self.r_dim)
        v = self.to_v(self.g_norm(g_grid)).view(bs, self.n_grid, self.n_ch, self.r_dim)
        e_mat = torch.einsum("bihr,bkhr->bikh", u, v) * (1.0 / math.sqrt(float(self.r_dim)))
        e_flat = e_mat.reshape(bs, lp, self.n_grid * self.n_ch) * pv
        proj_h = self.slot_proj(e_flat)
        if (
            self.equiv_register_conv
            and self.reg_bottleneck is not None
            and self.reg_conv_d1 is not None
            and self.reg_conv_d2 is not None
        ):
            e_low = (F.gelu(self.reg_bottleneck(e_flat)) * pv).transpose(1, 2)  # (B, r_reg, L_p)
            reg_h = (self.reg_conv_d1(e_low) + self.reg_conv_d2(e_low)).transpose(1, 2)
            proj_h = proj_h + reg_h
        int_h = self.int_norm(proj_h)
        # First layer uses pure interaction (zero peptide-only bypass!) so allele sensitivity
        # matches peptide sensitivity 1:1 from Step 0!
        p = (self.drop1(int_h) if first_layer else (p + self.drop1(int_h))) * pv

        qn = self.sa_norm(p)
        sa, _ = self.sattn(qn, qn, qn, key_padding_mask=p_pad_mask, need_weights=False)
        p = (p + self.drop2(sa)) * pv
        fn = self.ffn_norm(p)
        p = (p + self.drop3(self.w_down(F.silu(self.w_gate(fn)) * self.w_up(fn)))) * pv
        return p


def _resample_chain_to_grid(seq_states: torch.Tensor, n_slots: int) -> torch.Tensor:
    """Continuously resample a variable-length chain ``(L, d)`` onto ``(n_slots, d)``.

    Uses sharp localized Gaussian kernels (``sigma = 0.75 / max(n_slots - 1, 1)``, ~1.5
    residues wide on a 90-residue MHC groove) so every slot captures its local structural
    neighborhood with zero IMGT tables and zero global averaging.
    """
    length = seq_states.size(0)
    dev, dt = seq_states.device, seq_states.dtype
    u = (
        torch.linspace(0.0, 1.0, length, device=dev, dtype=torch.float32)
        if length > 1
        else torch.zeros((1,), device=dev, dtype=torch.float32)
    )
    t = torch.linspace(0.0, 1.0, n_slots, device=dev, dtype=torch.float32)
    sigma = 0.75 / float(max(n_slots - 1, 1))
    dist2 = (t.unsqueeze(1) - u.unsqueeze(0)).pow(2)
    w = F.softmax(-0.5 * dist2 / (sigma * sigma), dim=-1).to(dtype=dt)  # (n_slots, L)
    return w @ seq_states


def _init_mhc_core_groove_contact_logits(
    n_core_slots: int, n_grid: int, *, anchor_mode: str = "default"
) -> torch.Tensor:
    """Smooth antiparallel MHC alpha1 / (alpha2 or beta1) structural contact prior (ZERO IMGT).

    Maps ordered peptide core positions ``u in [0, 1]`` (N-term P1/P2 -> mid -> C-term P9)
    to normalized coordinates along ``groove1`` (``0..n_g-1``: beta-floor + alpha1 helix)
    and ``groove2`` (``n_g..2*n_g-1``: beta-floor + antiparallel alpha2/beta1 helix):
      - N-term peptide (P1/P2, A/B pockets): N-half of groove1 (beta-strand 1 + N-alpha1)
        & C-half of groove2 (C-alpha2/beta1 helix).
      - Central peptide (P4-P6): central groove1 & central groove2.
      - C-term peptide (P8/P9, F pocket): C-half of groove1 (C-alpha1 helix) & N-half of
        groove2 (beta-strand 1 + N-alpha2/beta1).
    ``anchor_mode`` optionally sharpens crystallographic anchor pockets:
      - ``"closed"``: tighter B-pocket (P2) and F-pocket (P9/PΩ) contact geometry.
      - ``"open"``: tighter P1/P4/P6/P7/P9 pockets including β82/β86 (P1) and β57 (P9).
    Learnable ``nn.Parameter`` logits so gradients freely adapt to 8-mers, bulges, & non-humans.
    """
    m = max(1, int(n_core_slots))
    g = max(2, int(n_grid))
    half = g // 2
    u = torch.linspace(0.0, 1.0, m, dtype=torch.float32).unsqueeze(1)  # (M, 1)
    x1 = torch.linspace(0.0, 1.0, half, dtype=torch.float32).unsqueeze(0)  # (1, G/2)
    x2 = torch.linspace(0.0, 1.0, g - half, dtype=torch.float32).unsqueeze(0)
    sigma = torch.full((m, 1), 0.14, dtype=torch.float32)
    gain = torch.full((m, 1), 1.2, dtype=torch.float32)
    if anchor_mode == "closed" and m == 9:
        for idx in (1, 8):  # P2 (B-pocket) & P9/PΩ (F-pocket)
            sigma[idx, 0] = 0.095
            gain[idx, 0] = 1.55
    elif anchor_mode == "open" and m == 9:
        for idx in (0, 3, 5, 6, 8):  # P1, P4, P6, P7, P9 Class II anchor pockets
            sigma[idx, 0] = 0.095
            gain[idx, 0] = 1.50
    # Chain 1 (alpha1): beta-floor (0.05..0.45) + parallel alpha1 helix (0.55..0.95)
    c1_beta = 0.08 + 0.36 * u
    c1_helix = 0.56 + 0.36 * u
    s1 = torch.logaddexp(
        -0.5 * ((x1 - c1_beta) / sigma).pow(2),
        -0.5 * ((x1 - c1_helix) / sigma).pow(2),
    )
    # Chain 2 (alpha2/beta1): antiparallel beta-floor (0.45..0.05) + helix (0.95..0.55)
    c2_beta = 0.44 - 0.36 * u
    c2_helix = 0.92 - 0.36 * u
    s2 = torch.logaddexp(
        -0.5 * ((x2 - c2_beta) / sigma).pow(2),
        -0.5 * ((x2 - c2_helix) / sigma).pow(2),
    )
    if anchor_mode == "open" and m == 9:
        # Sharpen anatomical Class II beta-chain pocket landmarks (β82/β86 at P1, β57 at P9)
        s2[0] = torch.logaddexp(s2[0], -0.5 * ((x2[0] - 0.88) / 0.06).pow(2) + 0.35)
        s2[8] = torch.logaddexp(s2[8], -0.5 * ((x2[0] - 0.61) / 0.06).pow(2) + 0.35)
    return gain * torch.cat([s1, s2], dim=-1)


_probe_cuda_grouped_mm_autograd = probe_cuda_grouped_mm_autograd


def _can_use_cuda_grouped_mm(
    device: torch.device,
    dtype: torch.dtype,
    k_dim: int,
    n_groups: int,
    cnt: int,
) -> bool:
    if (
        device.type != "cuda"
        or dtype not in (torch.bfloat16, torch.float16)
        or (k_dim % 16) != 0
        or n_groups <= 0
        or n_groups > CUDA_GROUPED_MM_MAX_GROUPS
        or cnt < max(64, 4 * n_groups)
    ):
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return _probe_cuda_grouped_mm_autograd(int(idx), dtype)


def _effective_grouped_mm_dtype(tensor: torch.Tensor) -> torch.dtype:
    if tensor.device.type == "cuda" and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return tensor.dtype


def _call_grouped_mm(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    gmm = getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)
    assert gmm is not None
    if offs.numel() > CUDA_GROUPED_MM_MAX_GROUPS:
        raise ValueError(
            f"grouped_mm got {offs.numel()} groups (> {CUDA_GROUPED_MM_MAX_GROUPS} kernel limit)"
        )
    if mat_b.dtype != mat_a.dtype:
        mat_b = mat_b.to(dtype=mat_a.dtype)
    return gmm(mat_a, mat_b, offs=offs)


class _DirectPocketBilinearModule(nn.Module):
    """Unblurred direct ``M x G`` raw-AA peptide-core x IMGT-groove bilinear contact head.

    Bypasses Transformer self-attention dilution over conserved MHC scaffolding so single-residue
    pocket polymorphisms (e.g. Class II β57/β82/β86, Class I B/F pockets) directly score every
    candidate register and inject unblurred pocket energy into ``z_cand`` with zero class labels.
    """

    def __init__(
        self,
        d_model: int,
        *,
        n_core_slots: int,
        n_grid: int,
        rank: int = 16,
        openness_gated: bool = False,
        cooperative_energy: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_core_slots = int(n_core_slots)
        self.n_grid = int(n_grid)
        self.rank = int(rank)
        self.openness_gated = bool(openness_gated)
        self.cooperative_energy = bool(cooperative_energy)
        self.pep_emb = nn.Embedding(24, self.rank, padding_idx=0)
        self.mhc_emb = nn.Embedding(IMGT_AA_VOCAB_SIZE, self.rank)
        nn.init.normal_(self.pep_emb.weight, std=0.25)
        with torch.no_grad():
            self.pep_emb.weight[0].zero_()
        nn.init.normal_(self.mhc_emb.weight, std=0.25)
        self.slot_w = nn.Parameter(
            torch.randn(self.n_core_slots, self.n_grid, self.rank)
            * (1.0 / math.sqrt(float(self.rank)))
        )
        flat_dim = self.n_core_slots * self.n_grid
        out_lin = nn.Linear(flat_dim, self.d_model)
        nn.init.normal_(out_lin.weight, std=0.02)
        nn.init.zeros_(out_lin.bias)
        self.out_proj = nn.Sequential(nn.LayerNorm(flat_dim), out_lin)
        self.energy_head = nn.Linear(self.n_core_slots, 1)
        nn.init.normal_(self.energy_head.weight, std=0.02)
        nn.init.zeros_(self.energy_head.bias)
        if self.cooperative_energy:
            coop_out = nn.Linear(32, 1)
            nn.init.zeros_(coop_out.weight)
            nn.init.zeros_(coop_out.bias)
            self.energy_coop_mlp: nn.Sequential | None = nn.Sequential(
                nn.LayerNorm(self.n_core_slots),
                nn.Linear(self.n_core_slots, 32),
                nn.GELU(),
                coop_out,
            )
        else:
            self.energy_coop_mlp = None
        if self.openness_gated:
            self.energy_head_open: nn.Linear | None = nn.Linear(self.n_core_slots, 1)
            with torch.no_grad():
                self.energy_head_open.weight.copy_(self.energy_head.weight)
                self.energy_head_open.bias.copy_(self.energy_head.bias)
        else:
            self.energy_head_open = None
        self._compiled_tail: Any | None = None
        self._compiled_eager_chunk: Any | None = None
        self._last_used_grouped_mm: bool = False

    def enable_compiled_kernels(
        self, *, compile_fn: Any, mode: str = "default", dynamic: bool = True
    ) -> None:
        """Compile direct-bilinear readout & fallback einsum kernels (zero state_dict drift)."""
        self._compiled_tail = compile_fn(
            self._direct_bilinear_tail_impl, mode=mode, dynamic=dynamic
        )
        self._compiled_eager_chunk = compile_fn(
            self._direct_bilinear_eager_impl, mode=mode, dynamic=dynamic
        )

    def _direct_bilinear_tail_impl(
        self,
        e_cmg: torch.Tensor,
        al_ch: torch.Tensor,
        cg_w_al: torch.Tensor | None,
        cg_w_shared: torch.Tensor | None,
        open_avg_u: torch.Tensor | None,
        out_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cnt = e_cmg.size(0)
        z_ch = self.out_proj(e_cmg.reshape(cnt, -1)).to(dtype=out_dtype)
        if cg_w_al is not None:
            e_m = (e_cmg * cg_w_al.index_select(0, al_ch).to(dtype=e_cmg.dtype)).sum(dim=-1)
        elif cg_w_shared is not None:
            e_m = (e_cmg * cg_w_shared.unsqueeze(0).to(dtype=e_cmg.dtype)).sum(dim=-1)
        else:
            e_m = e_cmg.mean(dim=-1)
        if self.energy_head_open is not None and open_avg_u is not None:
            oa = open_avg_u.index_select(0, al_ch).float()
            e_c = self.energy_head(e_m).squeeze(-1).float()
            e_o = self.energy_head_open(e_m).squeeze(-1).float()
            e_ch = (1.0 - oa) * e_c + oa * e_o
        else:
            e_ch = self.energy_head(e_m).squeeze(-1).float()
        if self.energy_coop_mlp is not None:
            e_ch = e_ch + self.energy_coop_mlp(e_m).squeeze(-1).float()
        return z_ch, e_ch

    def _direct_bilinear_eager_impl(
        self,
        pc_ch: torch.Tensor,
        m_slot_t: torch.Tensor,
        al_ch: torch.Tensor,
        cg_w_al: torch.Tensor | None,
        cg_w_shared: torch.Tensor | None,
        open_avg_u: torch.Tensor | None,
        inv_sr: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dt = pc_ch.dtype
        ms_ch = m_slot_t.index_select(0, al_ch)  # (cnt, M, R, G)
        e_cmg = torch.einsum("cmr,cmrg->cmg", pc_ch, ms_ch) * inv_sr
        return self._direct_bilinear_tail_impl(e_cmg, al_ch, cg_w_al, cg_w_shared, open_avg_u, dt)

    def _direct_bilinear_chunk(
        self,
        cw_ch: torch.Tensor | None,
        p_emb: torch.Tensor,
        pair_ch: torch.Tensor,
        m_slot_t: torch.Tensor,
        al_ch: torch.Tensor,
        cg_w_al: torch.Tensor | None,
        cg_w_shared: torch.Tensor | None,
        open_avg_u: torch.Tensor | None,
        inv_sr: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pc_ch = p_emb if cw_ch is None else torch.bmm(cw_ch, p_emb.index_select(0, pair_ch))
        dt = pc_ch.dtype
        gmm_dt = _effective_grouped_mm_dtype(pc_ch)
        cnt, m_slots, r_dim = pc_ch.shape
        n_al = m_slot_t.size(0)
        g_dim = m_slot_t.size(3)
        if _can_use_cuda_grouped_mm(pc_ch.device, gmm_dt, r_dim, n_al, cnt):
            self._last_used_grouped_mm = True
            dev = pc_ch.device
            perm = torch.argsort(al_ch)
            counts = torch.bincount(al_ch, minlength=n_al)
            offs_c = torch.cumsum(counts, dim=0, dtype=torch.int32)
            pc_sorted = pc_ch.index_select(0, perm).to(dtype=gmm_dt)
            al_sorted = al_ch.index_select(0, perm)
            g_pad = ((g_dim + 15) // 16) * 16
            ms_use = (F.pad(m_slot_t, (0, g_pad - g_dim)) if g_pad > g_dim else m_slot_t).to(
                dtype=gmm_dt
            )
            if m_slots * n_al <= CUDA_GROUPED_MM_MAX_GROUPS:
                pc_flat = pc_sorted.transpose(0, 1).contiguous().reshape(m_slots * cnt, r_dim)
                ms_b = ms_use.transpose(0, 1).contiguous().reshape(m_slots * n_al, r_dim, g_pad)
                offs_all = (
                    offs_c.unsqueeze(0)
                    + (torch.arange(m_slots, device=dev, dtype=torch.int32) * cnt).unsqueeze(1)
                ).reshape(-1)
                e_flat = _call_grouped_mm(pc_flat, ms_b, offs_all)
                e_cmg_s = (
                    e_flat.view(m_slots, cnt, g_pad)[:, :, :g_dim].transpose(0, 1).contiguous()
                )
            else:
                # Tile across core slots so every grouped_mm call stays <= 1024 groups
                slot_step = max(1, CUDA_GROUPED_MM_MAX_GROUPS // n_al)
                pc_t = pc_sorted.transpose(0, 1).contiguous()
                ms_t = ms_use.transpose(0, 1).contiguous()
                e_parts: list[torch.Tensor] = []
                for s0 in range(0, m_slots, slot_step):
                    s1 = min(m_slots, s0 + slot_step)
                    k_s = s1 - s0
                    offs_s = (
                        offs_c.unsqueeze(0)
                        + (torch.arange(k_s, device=dev, dtype=torch.int32) * cnt).unsqueeze(1)
                    ).reshape(-1)
                    ef_s = _call_grouped_mm(
                        pc_t[s0:s1].reshape(k_s * cnt, r_dim),
                        ms_t[s0:s1].reshape(k_s * n_al, r_dim, g_pad),
                        offs_s,
                    )
                    e_parts.append(ef_s.view(k_s, cnt, g_pad)[:, :, :g_dim])
                e_cmg_s = torch.cat(e_parts, dim=0).transpose(0, 1).contiguous()
            e_cmg_s = e_cmg_s * inv_sr
            tail_fn = (
                self._compiled_tail
                if self._compiled_tail is not None
                else self._direct_bilinear_tail_impl
            )
            z_s, e_s = tail_fn(e_cmg_s, al_sorted, cg_w_al, cg_w_shared, open_avg_u, dt)
            inv_perm = torch.empty_like(perm)
            inv_perm[perm] = torch.arange(cnt, device=dev)
            return z_s.index_select(0, inv_perm), e_s.index_select(0, inv_perm)

        self._last_used_grouped_mm = False
        eager_fn = (
            self._compiled_eager_chunk
            if self._compiled_eager_chunk is not None
            else self._direct_bilinear_eager_impl
        )
        return eager_fn(pc_ch, m_slot_t, al_ch, cg_w_al, cg_w_shared, open_avg_u, inv_sr)

    def forward(
        self,
        core_w: torch.Tensor,
        p_raw_ids: torch.Tensor,
        g_aa_ids: torch.Tensor,
        pair_idx: torch.Tensor,
        al_idx: torch.Tensor,
        *,
        cg_w_al: torch.Tensor | None = None,
        cg_w_shared: torch.Tensor | None = None,
        open_avg_u: torch.Tensor | None = None,
        chunk_size: int | None = None,
        disable_inner_ckpt: bool = False,
        layout: RegisterLayout | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(z_direct: (C, d), e_direct: (C,) float32)`` with zero allele Python loops."""
        n_c = pair_idx.numel()
        dev = pair_idx.device
        dt = core_w.dtype
        inv_sr = 1.0 / math.sqrt(float(self.rank))
        p_emb = self.pep_emb(p_raw_ids).to(dtype=dt)  # (N_pairs, L, R)
        if layout is not None:
            p_emb = layout.project(p_emb, core_w)
        m_emb = self.mhc_emb(g_aa_ids).to(dtype=dt)  # (U_al, G, R)
        # Pre-transpose per unique allele: (U_al, M, R, G) (~0.5-2 MB total)
        m_slot_t = (
            (m_emb.unsqueeze(1) * self.slot_w.to(dtype=dt).unsqueeze(0))
            .transpose(2, 3)
            .contiguous()
        )

        policy = resolve_binding_compute_policy(dev, d_model=self.d_model)
        if chunk_size is None:
            cs = (
                policy.sliding_pocket_chunk_train
                if self.training
                else policy.sliding_pocket_chunk_eval
            )
        else:
            cs = max(256, int(chunk_size) if self.training else max(2048, int(chunk_size)))
        use_ckpt = bool(
            (not disable_inner_ckpt)
            and self.training
            and n_c > policy.sliding_ckpt_candidate_threshold
            and torch.is_grad_enabled()
        )
        if n_c <= cs and not use_ckpt:
            return self._direct_bilinear_chunk(
                core_w if layout is None else None,
                p_emb,
                pair_idx,
                m_slot_t,
                al_idx,
                cg_w_al,
                cg_w_shared,
                open_avg_u,
                inv_sr,
            )

        z_parts: list[torch.Tensor] = []
        e_parts: list[torch.Tensor] = []
        for s0 in range(0, n_c, cs):
            s1 = min(n_c, s0 + cs)
            cw_ch = core_w[s0:s1] if layout is None else None
            p_ch = p_emb if layout is None else p_emb[s0:s1]
            pair_ch = pair_idx[s0:s1]
            al_ch = al_idx[s0:s1]
            if use_ckpt:
                z_ch, e_ch = _grad_checkpoint(
                    self._direct_bilinear_chunk,
                    cw_ch,
                    p_ch,
                    pair_ch,
                    m_slot_t,
                    al_ch,
                    cg_w_al,
                    cg_w_shared,
                    open_avg_u,
                    inv_sr,
                    use_reentrant=False,
                )
            else:
                z_ch, e_ch = self._direct_bilinear_chunk(
                    cw_ch,
                    p_ch,
                    pair_ch,
                    m_slot_t,
                    al_ch,
                    cg_w_al,
                    cg_w_shared,
                    open_avg_u,
                    inv_sr,
                )
            z_parts.append(z_ch)
            e_parts.append(e_ch)
        return torch.cat(z_parts, dim=0), torch.cat(e_parts, dim=0)


class _GrooveParameterizedCoreAttention(nn.Module):
    """Symmetric, MHC-groove-parameterized contiguous core + bulge + PFR attention.

    Zero class labels, zero IMGT tables, zero hardcoded 9-mer slicing:
    1. MHC groove sequence ``(g1, g2)`` predicts smooth continuous structural parameters:
       - ``kappa_n, kappa_c >= 0``: independent N-side and C-side groove closure stiffnesses
       - ``w0 in (3, 13)``: preferred unstrained core span (inter-residue steps)
       - ``gamma_short, gamma_long >= 0``: asymmetric stretch vs. bulge stiffnesses
       - ``bulge_center in (0.25, 0.75)`` and ``bulge_flex in (0, 1)``: monotonic bulge warp
    2. Global shift-equivariant proposal with differentiable sequential soft-NMS extracts
       ``K`` distinct candidate contiguous windows ``(t0_k, t1_k)`` across any ``5..42mer``.
    3. Each candidate resamples ``M`` ordered bulge-warped core slots, a bulge-apex vector,
       and symmetric ``R=3`` ordered N-PFR / C-PFR slots + far tails (EXACT 0 when pinned!),
       interacting with groove-derived N-rim, C-rim, and bulge roof representations.
    4. Candidates combine via a Boltzmann partition function into ``z_bind`` and a strictly
       contiguous core density ``pos_w``.
    """

    def __init__(
        self,
        d_model: int,
        *,
        n_grid: int = 64,
        n_core_slots: int = 10,
        n_candidates: int = 4,
        n_pfr_slots: int = 3,
        use_core_groove_contact: bool = False,
        use_dense_shift_scan: bool = False,
        groove_conditioned_contact: bool = False,
        max_scan_shifts: int = 16,
        groove_grid_mode: str = "resample",
        groove_grid_slots: tuple[tuple[str, str], ...] | None = None,
        direct_pocket_bilinear: bool = False,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_grid = int(n_grid)
        self.n_core_slots = int(n_core_slots)
        self.n_candidates = int(n_candidates)
        self.n_pfr_slots = int(n_pfr_slots)
        self.use_core_groove_contact = bool(use_core_groove_contact)
        self.use_dense_shift_scan = bool(use_dense_shift_scan)
        self.groove_conditioned_contact = bool(groove_conditioned_contact)
        self.max_scan_shifts = max(4, int(max_scan_shifts))
        self.groove_grid_mode = str(groove_grid_mode)
        self.groove_grid_slots = groove_grid_slots
        self.direct_pocket_bilinear = bool(direct_pocket_bilinear)
        self.direct_bilinear: _DirectPocketBilinearModule | None = (
            _DirectPocketBilinearModule(
                self.d_model, n_core_slots=self.n_core_slots, n_grid=self.n_grid, rank=16
            )
            if self.direct_pocket_bilinear
            else None
        )
        self.d_slot = max(24, self.d_model // 4)
        self.d_grid_geom = 8

        # 1. Sequence-only localized MHC groove grid -> continuous physical geometry parameters
        # Reads directly from the 64-slot groove grid (zero 1/90 mean-pool dilution on A/F pockets!)
        # Outputs: [kappa_n_raw, kappa_c_raw, w0_raw, g_short_raw, g_long_raw, b_ctr_raw, b_flx_raw]
        self.groove_grid_geom_proj = nn.Linear(self.d_model, self.d_grid_geom)
        geom_in_dim = 2 * self.d_model + self.n_grid * self.d_grid_geom
        geom_out = nn.Linear(64, 7)
        with torch.no_grad():
            nn.init.normal_(geom_out.weight, std=0.05)
            # Gentle neutral Step-0 init: slight openness/closure symmetry, w0=8.0, balanced warp
            geom_out.bias.copy_(torch.tensor([-0.3, -0.3, 0.0, -1.5, -1.5, 0.0, 0.0]))
        self.groove_geom_mlp = nn.Sequential(
            nn.LayerNorm(geom_in_dim),
            nn.Linear(geom_in_dim, 64),
            nn.GELU(),
            geom_out,
        )

        # Groove-side outer-rim & bulge-roof interaction vectors (for PFR & bulge stabilization)
        self.groove_n_rim = nn.Sequential(
            nn.LayerNorm(2 * self.d_model), nn.Linear(2 * self.d_model, self.d_model)
        )
        self.groove_c_rim = nn.Sequential(
            nn.LayerNorm(2 * self.d_model), nn.Linear(2 * self.d_model, self.d_model)
        )
        self.groove_bulge_ctx = nn.Sequential(
            nn.LayerNorm(2 * self.d_model), nn.Linear(2 * self.d_model, self.d_model)
        )
        self.groove_slot_mod = nn.Sequential(
            nn.LayerNorm(2 * self.d_model),
            nn.Linear(2 * self.d_model, self.n_core_slots * self.d_slot),
        )
        if self.use_core_groove_contact:
            gate_init = (
                init_imgt_core_groove_contact_logits(
                    self.n_core_slots,
                    self.groove_grid_mode,
                    anchor_mode="closed",
                    grid_slots=self.groove_grid_slots,
                )
                if self.groove_grid_mode in VALID_V8_IMGT_GRID_MODES
                else _init_mhc_core_groove_contact_logits(self.n_core_slots, self.n_grid)
            )
            self.core_groove_gate: nn.Parameter | None = nn.Parameter(gate_init)
            self.core_groove_proj: nn.Linear | None = nn.Linear(
                self.d_model, self.d_slot, bias=False
            )
            nn.init.normal_(self.core_groove_proj.weight, std=0.05)
            if self.groove_conditioned_contact:
                self.core_groove_gate_cond: nn.Linear | None = nn.Linear(
                    2 * self.d_model, self.n_core_slots * self.n_grid
                )
                nn.init.zeros_(self.core_groove_gate_cond.weight)
                nn.init.zeros_(self.core_groove_gate_cond.bias)
            else:
                self.core_groove_gate_cond = None
        else:
            self.core_groove_gate = None
            self.core_groove_proj = None
            self.core_groove_gate_cond = None

        # 2. Candidate core window proposal:
        #    - use_dense_shift_scan=True: evaluates ALL 1-residue contiguous starts in parallel
        #      (exact Boltzmann partition function, zero center-averaging dead zone for Class II!)
        #    - use_dense_shift_scan=False: legacy K=4 sequential soft-NMS center proposal
        if not self.use_dense_shift_scan:
            self.center_score: nn.Linear | None = nn.Linear(self.d_model, 1)
            self.cand_center_mod: nn.Linear | None = nn.Linear(self.d_model, self.n_candidates)
            nn.init.normal_(self.cand_center_mod.weight, std=0.05)
            nn.init.zeros_(self.cand_center_mod.bias)
            self.cand_emb: nn.Embedding | None = nn.Embedding(self.n_candidates, 32)
            nn.init.normal_(self.cand_emb.weight, std=0.2)

            # Per-candidate smooth geometry adjustment (dw, dpin_n, dpin_c)
            win_out = nn.Linear(64, 3)
            nn.init.zeros_(win_out.weight)
            nn.init.zeros_(win_out.bias)
            self.cand_win_mlp: nn.Sequential | None = nn.Sequential(
                nn.LayerNorm(self.d_model + 2 * self.d_model + 32 + 6),
                nn.Linear(self.d_model + 2 * self.d_model + 32 + 6, 64),
                nn.GELU(),
                win_out,
            )
        else:
            self.center_score = None
            self.cand_center_mod = None
            self.cand_emb = None
            self.cand_win_mlp = None

        # 3. Ordered core, bulge-apex, and exact-zero-at-pinned N/C-PFR readouts
        self.core_slot_bottleneck = nn.Linear(self.d_model, self.d_slot)
        self.core_ordered_proj = nn.Sequential(
            nn.LayerNorm(self.n_core_slots * self.d_slot),
            nn.Linear(self.n_core_slots * self.d_slot, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.bulge_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        # Bias-free PFR projections guarantee EXACT 0.0 output when overhang == 0!
        # Gentle Step-0 scale keeps ordered core interactions dominant before PFR/bulge learn.
        self.n_pfr_proj = nn.Linear((self.n_pfr_slots + 1) * self.d_model, self.d_model, bias=False)
        self.c_pfr_proj = nn.Linear((self.n_pfr_slots + 1) * self.d_model, self.d_model, bias=False)
        self.n_pfr_len_proj = nn.Linear(1, self.d_model, bias=False)
        self.c_pfr_len_proj = nn.Linear(1, self.d_model, bias=False)
        for mod in (
            self.bulge_proj,
            self.n_pfr_proj,
            self.c_pfr_proj,
            self.n_pfr_len_proj,
            self.c_pfr_len_proj,
        ):
            nn.init.normal_(mod.weight, std=0.02)

        # 4. Candidate latent fusion + Boltzmann candidate free-energy scorer
        self.cand_fuse = nn.Sequential(
            nn.LayerNorm(4 * self.d_model + 5),
            nn.Linear(4 * self.d_model + 5, self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_model, self.d_model),
        )
        self.cand_energy_head = nn.Linear(self.d_model, 1)

    def groove_geometry(
        self, g_ctx_u: torch.Tensor, g_grid: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Compute interpretable groove geometry parameters per unique allele ``(n_al,)``."""
        g_loc = self.groove_grid_geom_proj(g_grid).reshape(g_grid.size(0), -1)
        raw = self.groove_geom_mlp(torch.cat([g_ctx_u, g_loc], dim=-1)).float()
        kappa_n_raw = raw[:, 0]
        kappa_c_raw = raw[:, 1]
        kappa_n = F.softplus(kappa_n_raw)
        kappa_c = F.softplus(kappa_c_raw)
        w0 = (
            6.0 + 4.0 * torch.sigmoid(raw[:, 2])
            if self.use_dense_shift_scan
            else 5.0 + 6.0 * torch.sigmoid(raw[:, 2])
        )  # centered at 8.0 (9 residues)
        gamma_short = F.softplus(raw[:, 3])
        gamma_long = F.softplus(raw[:, 4])
        bulge_center = 0.25 + 0.50 * torch.sigmoid(raw[:, 5])
        bulge_flex = torch.sigmoid(raw[:, 6])
        return {
            "kappa_n_raw": kappa_n_raw,
            "kappa_c_raw": kappa_c_raw,
            "kappa_n": kappa_n,
            "kappa_c": kappa_c,
            "w0": w0,
            "gamma_short": gamma_short,
            "gamma_long": gamma_long,
            "bulge_center": bulge_center,
            "bulge_flex": bulge_flex,
        }

    def forward(
        self,
        h_pair: torch.Tensor,
        g_ctx_u: torch.Tensor,
        g_grid: torch.Tensor,
        pair_al_t: torch.Tensor,
        p_pad_mask: torch.Tensor,
        lp_t: torch.Tensor,
        beta_p: torch.Tensor,
        *,
        p_raw_ids: torch.Tensor | None = None,
        g_aa_ids: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        bs, max_p, d = h_pair.shape
        dev, dt = h_pair.device, h_pair.dtype
        k_cands = self.n_candidates
        m_slots = self.n_core_slots
        r_pfr = self.n_pfr_slots

        # Per-allele groove geometry & outer-rim/bulge vectors
        g_u = self.groove_geometry(g_ctx_u, g_grid)
        g_n_rim = self.groove_n_rim(g_ctx_u).index_select(0, pair_al_t)  # (B, d)
        g_c_rim = self.groove_c_rim(g_ctx_u).index_select(0, pair_al_t)  # (B, d)
        g_bulge = self.groove_bulge_ctx(g_ctx_u).index_select(0, pair_al_t)  # (B, d)
        slot_mod = 1.0 + 0.5 * torch.tanh(
            self.groove_slot_mod(g_ctx_u)
            .index_select(0, pair_al_t)
            .view(bs, 1, m_slots, self.d_slot)
        )
        cg_w_al_ref: torch.Tensor | None = None
        cg_w_shared_ref: torch.Tensor | None = None
        if self.core_groove_gate is not None and self.core_groove_proj is not None:
            if self.core_groove_gate_cond is not None:
                cg_logits = self.core_groove_gate.float().unsqueeze(0) + (
                    self.core_groove_gate_cond(g_ctx_u)
                    .float()
                    .view(g_grid.size(0), m_slots, self.n_grid)
                )
                cg_w = F.softmax(cg_logits, dim=-1).to(dtype=dt)  # (U_al, M, 64)
                cg_w_al_ref = cg_w
                g_slot = self.core_groove_proj(torch.einsum("amk,akd->amd", cg_w, g_grid))
                slot_mod = slot_mod + torch.tanh(g_slot.index_select(0, pair_al_t).unsqueeze(1))
            else:
                cg_w = F.softmax(self.core_groove_gate.float(), dim=-1).to(dtype=dt)  # (M, 64)
                cg_w_shared_ref = cg_w
                g_slot = self.core_groove_proj(torch.einsum("mk,akd->amd", cg_w, g_grid))
                slot_mod = slot_mod + 0.5 * torch.tanh(
                    g_slot.index_select(0, pair_al_t).unsqueeze(1)
                )
        al_emb = g_ctx_u.index_select(0, pair_al_t)  # (B, 2*d)

        kn_raw = g_u["kappa_n_raw"].index_select(0, pair_al_t)  # (B,)
        kc_raw = g_u["kappa_c_raw"].index_select(0, pair_al_t)
        kn = g_u["kappa_n"].index_select(0, pair_al_t)
        kc = g_u["kappa_c"].index_select(0, pair_al_t)
        w0 = g_u["w0"].index_select(0, pair_al_t)
        g_short = g_u["gamma_short"].index_select(0, pair_al_t)
        g_long = g_u["gamma_long"].index_select(0, pair_al_t)
        b_ctr = g_u["bulge_center"].index_select(0, pair_al_t)
        b_flx = g_u["bulge_flex"].index_select(0, pair_al_t)

        idx_f = get_cached_arange(max_p, device=dev, dtype=torch.float32).unsqueeze(0)  # (1, L)
        valid_f = (~p_pad_mask).to(dtype=torch.float32)  # (B, L)
        lp_f = lp_t.to(dtype=torch.float32)
        l_span = (lp_f - 1.0).clamp_min(0.0)  # (B,) max valid residue index
        l_span_k = l_span.unsqueeze(1)  # (B, 1)

        shift_valid: torch.Tensor | None = None
        if self.use_dense_shift_scan:
            # Dense 1-residue contiguous window scan over ALL valid start frames:
            # Closed Class I grooves pin [0, L-1] identically; open Class II grooves score
            # every single integer register in parallel with exact Boltzmann logsumexp!
            k_cands = min(self.max_scan_shifts, max(1, max_p - 5))
            w_base_1d = w0.clamp(min=2.0).minimum(l_span)  # (B,)
            room = (l_span - w_base_1d).clamp_min(0.0)  # (B,)
            s_idx = get_cached_arange(k_cands, device=dev, dtype=torch.float32).unsqueeze(
                0
            )  # (1, S)
            if k_cands > 1:
                stride = torch.where(
                    room > float(k_cands - 1),
                    room / float(k_cands - 1),
                    torch.ones_like(room),
                )
            else:
                stride = torch.ones_like(room)
            raw_t0 = s_idx * stride.unsqueeze(1)  # (B, S)
            t0_base = raw_t0.minimum(room.unsqueeze(1))
            w_base = w_base_1d.unsqueeze(1).expand(-1, k_cands)
            t1_base = t0_base + w_base
            shift_valid = (s_idx < 0.5) | (raw_t0 <= room.unsqueeze(1) + 1e-4)  # (B, S)
            pin_n = torch.sigmoid(kn_raw).unsqueeze(1).expand(-1, k_cands)
            pin_c = torch.sigmoid(kc_raw).unsqueeze(1).expand(-1, k_cands)
        else:
            # Legacy K=4 sequential soft-NMS proposal
            assert (
                self.center_score is not None
                and self.cand_center_mod is not None
                and self.cand_emb is not None
                and self.cand_win_mlp is not None
            )
            base_c = self.center_score(h_pair).squeeze(-1).float()  # (B, L)
            cand_c = self.cand_center_mod(h_pair).transpose(1, 2).float()  # (B, K, L)
            repulsion = torch.zeros((bs, max_p), device=dev, dtype=torch.float32)
            mu_list: list[torch.Tensor] = []
            h_ctr_list: list[torch.Tensor] = []
            for k in range(k_cands):
                logits_k = (base_c + cand_c[:, k] - 3.0 * repulsion).masked_fill(p_pad_mask, -1e4)
                alpha_k = F.softmax(logits_k, dim=-1)  # (B, L)
                mu_k = (alpha_k * idx_f).sum(dim=-1)  # (B,)
                h_ctr_k = torch.einsum("bl,bld->bd", alpha_k.to(dtype=dt), h_pair)
                mu_list.append(mu_k)
                h_ctr_list.append(h_ctr_k)
                repulsion = repulsion + torch.exp(-0.5 * ((idx_f - mu_k.unsqueeze(1)) / 2.5).pow(2))

            mu = torch.stack(mu_list, dim=1)  # (B, K)
            h_ctr = torch.stack(h_ctr_list, dim=1)  # (B, K, d)

            # Groove-driven window endpoints (t0, t1) with per-candidate smooth refinement
            ce = self.cand_emb.weight.to(device=dev, dtype=dt).unsqueeze(0).expand(bs, -1, -1)
            g_scalars = (
                torch.stack([torch.log1p(lp_f), w0 / 10.0, kn, kc, g_short, g_long], dim=-1)
                .to(dtype=dt)
                .unsqueeze(1)
                .expand(-1, k_cands, -1)
            )
            win_in = torch.cat(
                [h_ctr, al_emb.unsqueeze(1).expand(-1, k_cands, -1), ce, g_scalars], dim=-1
            )
            win_adj = self.cand_win_mlp(win_in).float()  # (B, K, 3)
            dw = 2.0 * torch.tanh(win_adj[..., 0])
            pin_n = torch.sigmoid(kn_raw.unsqueeze(1) + win_adj[..., 1])
            pin_c = torch.sigmoid(kc_raw.unsqueeze(1) + win_adj[..., 2])

            w_base = (w0.unsqueeze(1) + dw).clamp(min=2.0).minimum(l_span_k)  # (B, K)
            half_w = 0.5 * w_base
            t0_base = (mu - half_w).clamp(min=0.0).minimum((l_span_k - w_base).clamp_min(0.0))
            t1_base = t0_base + w_base

        # Closed N/C grooves pin t0 -> 0 and/or t1 -> L-1; open grooves leave (t0_base, t1_base)!
        t0 = t0_base * (1.0 - pin_n)
        t1 = t1_base + (l_span_k - t1_base) * pin_c
        w_k = (t1 - t0).clamp_min(0.0)
        oh_n = t0.clamp_min(0.0)
        oh_c = (l_span_k - t1).clamp_min(0.0)

        # Smooth groove-geometry prior energy E_geom <= 0 (symmetric Class I & Class II!)
        w0_k = w0.unsqueeze(1)
        short_def = F.softplus(2.0 * (w0_k - w_k)) * 0.5
        long_exc = F.softplus(2.0 * (w_k - w0_k)) * 0.5
        e_geom = (
            -kn.unsqueeze(1) * oh_n
            - kc.unsqueeze(1) * oh_c
            - 0.25 * g_short.unsqueeze(1) * short_def.pow(2)
            - 0.25 * g_long.unsqueeze(1) * long_exc.pow(2)
        ).clamp(min=-20.0)  # (B, K)

        # Monotonic bulge-warped M ordered core coordinates in [t0, t1]
        u = torch.linspace(0.0, 1.0, m_slots, device=dev, dtype=torch.float32).view(1, 1, m_slots)
        rho = b_ctr.view(bs, 1, 1)
        flx = b_flx.view(bs, 1, 1)
        f_raw = torch.sigmoid((u - rho) / 0.14)
        f0 = torch.sigmoid((0.0 - rho) / 0.14)
        f1 = torch.sigmoid((1.0 - rho) / 0.14)
        f_bulge = (f_raw - f0) / (f1 - f0).clamp_min(1e-4)  # exact 0 at u=0, exact 1 at u=1

        excess_w = (w_k - w0_k).clamp_min(0.0).minimum(0.8 * w_k).unsqueeze(-1)  # (B, K, 1)
        warp_w = flx * excess_w
        lin_w = w_k.unsqueeze(-1) - warp_w
        t_slots = t0.unsqueeze(-1) + u * lin_w + warp_w * f_bulge  # (B, K, M)

        # Strictly contiguous smooth core density span_box[b, k, i] over [t0, t1]
        span_box = (
            torch.sigmoid((idx_f.unsqueeze(1) - t0.unsqueeze(-1) + 0.5) / 0.4)
            * torch.sigmoid((t1.unsqueeze(-1) - idx_f.unsqueeze(1) + 0.5) / 0.4)
            * valid_f.unsqueeze(1)
        )  # (B, K, L)
        span_box = span_box / span_box.sum(dim=-1, keepdim=True).clamp_min(1e-5)

        # Localized Gaussian kernel resampling onto M ordered core slots (sigma=0.65 residues)
        idx_4d = idx_f.view(1, 1, 1, max_p)  # (1, 1, 1, L)
        pad_4d = p_pad_mask.view(bs, 1, 1, max_p)
        core_logits = (-0.5 * ((idx_4d - t_slots.unsqueeze(-1)) / 0.65).pow(2)).masked_fill(
            pad_4d, -1e4
        )
        core_w = F.softmax(core_logits, dim=-1).to(dtype=dt)  # (B, K, M, L)
        h_slot_in = self.core_slot_bottleneck(h_pair)  # (B, L, d_slot)
        c_slots = torch.einsum("bkml,bls->bkms", core_w, h_slot_in) * slot_mod  # (B, K, M, d_slot)
        # Direct contiguous-span residual skip gives fast Step-0 gradient into _PolyGridBlock!
        h_span_mean = torch.einsum("bkl,bld->bkd", span_box.to(dtype=dt), h_pair)
        z_core = self.core_ordered_proj(c_slots.reshape(bs, k_cands, m_slots * self.d_slot)) + (
            h_span_mean
        )

        # Bulge-apex representation (active only when w_k > w0, interacts with groove bulge roof)
        t_apex = t0 + b_ctr.unsqueeze(1) * w_k  # (B, K)
        sig_bulge = 1.0 + 0.35 * excess_w.squeeze(-1)  # (B, K)
        bulge_logits = (
            -0.5 * ((idx_f.unsqueeze(1) - t_apex.unsqueeze(-1)) / sig_bulge.unsqueeze(-1)).pow(2)
        ).masked_fill(p_pad_mask.unsqueeze(1), -1e4)
        bulge_w = F.softmax(bulge_logits, dim=-1).to(dtype=dt)  # (B, K, L)
        bulge_gate = torch.tanh(0.5 * excess_w.squeeze(-1)).to(dtype=dt).unsqueeze(-1)  # (B, K, 1)
        h_bulge = torch.einsum("bkl,bld->bkd", bulge_w, h_pair)
        z_bulge = bulge_gate * self.bulge_proj(h_bulge) * (1.0 + torch.tanh(g_bulge).unsqueeze(1))

        # Symmetric N-PFR & C-PFR contiguous windows (EXACT 0.0 when end is pinned!)
        r_offsets = torch.arange(r_pfr, device=dev, dtype=torch.float32).view(1, 1, r_pfr)
        # N-PFR slots at t0 - 1, t0 - 2, t0 - 3
        t_npfr = t0.unsqueeze(-1) - (r_offsets + 1.0)  # (B, K, R)
        g_npfr = torch.tanh(2.0 * F.relu(oh_n.unsqueeze(-1) - (r_offsets + 0.15)))  # (B, K, R)
        npfr_logits = (-0.5 * ((idx_4d - t_npfr.unsqueeze(-1)) / 0.65).pow(2)).masked_fill(
            pad_4d, -1e4
        )
        npfr_w = F.softmax(npfr_logits, dim=-1) * g_npfr.unsqueeze(-1)  # (B, K, R, L)
        h_npfr_slots = torch.einsum("bkrl,bld->bkrd", npfr_w.to(dtype=dt), h_pair)
        # Far N-tail pool (residues strictly left of t0 - R)
        n_tail_raw = F.relu(
            t0.unsqueeze(-1) - float(r_pfr) - idx_f.unsqueeze(1)
        ) * valid_f.unsqueeze(1)
        n_tail_sum = n_tail_raw.sum(dim=-1, keepdim=True)
        n_tail_w = (n_tail_raw / n_tail_sum.clamp_min(1e-5)) * torch.tanh(n_tail_sum)
        h_ntail = torch.einsum("bkl,bld->bkd", n_tail_w.to(dtype=dt), h_pair)
        n_oh_gate = torch.tanh(2.0 * F.relu(oh_n - 0.15)).to(dtype=dt).unsqueeze(-1)  # exact 0!
        h_npfr_all = torch.cat([h_npfr_slots.reshape(bs, k_cands, r_pfr * d), h_ntail], dim=-1)
        z_n_pfr = (
            self.n_pfr_proj(h_npfr_all)
            + self.n_pfr_len_proj(torch.log1p(F.relu(oh_n - 0.15)).to(dtype=dt).unsqueeze(-1))
        ) * (n_oh_gate * (1.0 + torch.tanh(g_n_rim).unsqueeze(1)))

        # C-PFR slots at t1 + 1, t1 + 2, t1 + 3
        t_cpfr = t1.unsqueeze(-1) + (r_offsets + 1.0)  # (B, K, R)
        g_cpfr = torch.tanh(2.0 * F.relu(oh_c.unsqueeze(-1) - (r_offsets + 0.15)))  # (B, K, R)
        cpfr_logits = (-0.5 * ((idx_4d - t_cpfr.unsqueeze(-1)) / 0.65).pow(2)).masked_fill(
            pad_4d, -1e4
        )
        cpfr_w = F.softmax(cpfr_logits, dim=-1) * g_cpfr.unsqueeze(-1)  # (B, K, R, L)
        h_cpfr_slots = torch.einsum("bkrl,bld->bkrd", cpfr_w.to(dtype=dt), h_pair)
        c_tail_raw = F.relu(idx_f.unsqueeze(1) - (t1.unsqueeze(-1) + float(r_pfr))) * (
            valid_f.unsqueeze(1)
        )
        c_tail_sum = c_tail_raw.sum(dim=-1, keepdim=True)
        c_tail_w = (c_tail_raw / c_tail_sum.clamp_min(1e-5)) * torch.tanh(c_tail_sum)
        h_ctail = torch.einsum("bkl,bld->bkd", c_tail_w.to(dtype=dt), h_pair)
        c_oh_gate = torch.tanh(2.0 * F.relu(oh_c - 0.15)).to(dtype=dt).unsqueeze(-1)  # exact 0!
        h_cpfr_all = torch.cat([h_cpfr_slots.reshape(bs, k_cands, r_pfr * d), h_ctail], dim=-1)
        z_c_pfr = (
            self.c_pfr_proj(h_cpfr_all)
            + self.c_pfr_len_proj(torch.log1p(F.relu(oh_c - 0.15)).to(dtype=dt).unsqueeze(-1))
        ) * (c_oh_gate * (1.0 + torch.tanh(g_c_rim).unsqueeze(1)))

        # Fuse each candidate window into a rich latent z_k and score via Boltzmann partition fn
        geom_feats = (
            torch.stack(
                [
                    torch.log1p(w_k),
                    (w_k - w0_k) * 0.25,
                    torch.log1p(oh_n),
                    torch.log1p(oh_c),
                    e_geom * 0.2,
                ],
                dim=-1,
            ).to(dtype=dt)
            * 0.1
        )
        z_k = self.cand_fuse(torch.cat([z_core, z_bulge, z_n_pfr, z_c_pfr, geom_feats], dim=-1))
        e_k = self.cand_energy_head(z_k).squeeze(-1).float() - 0.25 * e_geom  # (B, K)
        if self.direct_bilinear is not None and p_raw_ids is not None and g_aa_ids is not None:
            k_cur = core_w.size(1)
            cw_flat = core_w.reshape(bs * k_cur, m_slots, max_p)
            p_idx_f = torch.arange(bs, device=dev, dtype=torch.long).repeat_interleave(k_cur)
            al_idx_f = pair_al_t.repeat_interleave(k_cur)
            z_dir_f, e_dir_f = self.direct_bilinear(
                cw_flat,
                p_raw_ids,
                g_aa_ids,
                p_idx_f,
                al_idx_f,
                cg_w_al=cg_w_al_ref,
                cg_w_shared=cg_w_shared_ref,
            )
            z_k = z_k + z_dir_f.view(bs, k_cur, d).to(dtype=z_k.dtype)
            e_k = e_k - e_dir_f.view(bs, k_cur)
        if shift_valid is not None:
            e_k = e_k.masked_fill(~shift_valid, 1e4)
        neg_scaled_k = -beta_p.float().unsqueeze(1) * e_k
        lse_k = torch.logsumexp(neg_scaled_k, dim=1)  # (B,)
        boltzmann_fe = (-lse_k / beta_p.float().clamp_min(1e-3)).to(dtype=dt)
        cand_log_probs_k = neg_scaled_k - lse_k.unsqueeze(1)  # (B, K)
        cand_probs = F.softmax(neg_scaled_k, dim=1)  # (B, K)
        if shift_valid is not None:
            cand_counts_k = shift_valid.float().sum(dim=1)
            ent_terms_k = torch.where(
                shift_valid, -(cand_probs * cand_log_probs_k), torch.zeros_like(cand_probs)
            )
            flat_mask = shift_valid.reshape(-1)
        else:
            cand_counts_k = torch.full((bs,), float(k_cands), device=dev, dtype=torch.float32)
            ent_terms_k = -(cand_probs * cand_log_probs_k)
            flat_mask = None
        reg_entropy = ent_terms_k.sum(dim=1)
        reg_norm_entropy = torch.where(
            cand_counts_k > 1.5,
            reg_entropy / torch.log(cand_counts_k.clamp_min(2.0)),
            torch.zeros_like(reg_entropy),
        )
        pair_ids_k = torch.arange(bs, device=dev, dtype=torch.long).unsqueeze(1).expand(bs, k_cands)
        starts_k = t0.round().long().clamp_min(0)
        lens_k = (t1 - t0 + 1.0).round().long().clamp_min(1)
        if flat_mask is not None:
            reg_info_ga: dict[str, torch.Tensor] = {
                "cand_pair_ids": pair_ids_k.reshape(-1)[flat_mask],
                "cand_starts": starts_k.reshape(-1)[flat_mask],
                "cand_lens": lens_k.reshape(-1)[flat_mask],
                "cand_energies": e_k.reshape(-1)[flat_mask],
                "cand_log_probs": cand_log_probs_k.reshape(-1)[flat_mask],
                "cand_probs": cand_probs.reshape(-1)[flat_mask],
                "reg_entropy": reg_entropy,
                "reg_norm_entropy": reg_norm_entropy,
                "cand_counts": cand_counts_k,
            }
        else:
            reg_info_ga = {
                "cand_pair_ids": pair_ids_k.reshape(-1),
                "cand_starts": starts_k.reshape(-1),
                "cand_lens": lens_k.reshape(-1),
                "cand_energies": e_k.reshape(-1),
                "cand_log_probs": cand_log_probs_k.reshape(-1),
                "cand_probs": cand_probs.reshape(-1),
                "reg_entropy": reg_entropy,
                "reg_norm_entropy": reg_norm_entropy,
                "cand_counts": cand_counts_k,
            }
        z_bind = torch.einsum("bk,bkd->bd", cand_probs.to(dtype=dt), z_k)
        pos_w = torch.einsum("bk,bkl->bl", cand_probs, span_box).to(dtype=dt)

        eff_t0 = (cand_probs * t0).sum(dim=1)
        eff_t1 = (cand_probs * t1).sum(dim=1)
        return {
            "z_bind": z_bind,
            "pos_w": pos_w,
            "boltzmann_fe": boltzmann_fe,
            "reg_info": reg_info_ga,
            "geom": {
                "kappa_n_u": g_u["kappa_n"],
                "kappa_c_u": g_u["kappa_c"],
                "open_n_u": torch.sigmoid(1.5 - g_u["kappa_n"]),
                "open_c_u": torch.sigmoid(1.5 - g_u["kappa_c"]),
                "w0_u": g_u["w0"],
                "gamma_short_u": g_u["gamma_short"],
                "gamma_long_u": g_u["gamma_long"],
                "bulge_center_u": g_u["bulge_center"],
                "bulge_flex_u": g_u["bulge_flex"],
                "cand_t0": t0,
                "cand_t1": t1,
                "cand_probs": cand_probs,
                "eff_t0": eff_t0,
                "eff_t1": eff_t1,
                "n_pfr_mass": (cand_probs * oh_n).sum(dim=1),
                "c_pfr_mass": (cand_probs * oh_c).sum(dim=1),
                "bulge_excess": (cand_probs * excess_w.squeeze(-1)).sum(dim=1),
                "z_n_pfr_norm": (cand_probs * z_n_pfr.float().norm(dim=-1)).sum(dim=1),
                "z_c_pfr_norm": (cand_probs * z_c_pfr.float().norm(dim=-1)).sum(dim=1),
            },
        }


class _SlidingRegisterBindingHead(nn.Module):
    """Explicit sliding contiguous core register interaction (ZERO IMGT tables, ZERO class labels).

    Enumerates contiguous binding core candidates via ``unified_candidates_v2_cached(peptide)``
    (full-span for short peptides + sliding 9-mers with explicit N/C PFRs) and supports two
    clean, apples-to-apples register-interaction modes:
      - ``mode="xattn"`` (V4-style explicit register cross-attention, zero IMGT):
        2 layers of ``_PreLNCrossAttnBlock`` attending from ordered 9-slot cores directly
        into raw encoded MHC groove residues ``(g1, g2)`` + learned groove geometric prior.
      - ``mode="softpocket"`` (V4/V6-style unblurred ``9 x 64`` pocket chemistry, zero IMGT):
        direct multi-channel bilinear contact energies ``E[cand, slot_9, pocket_64, ch]``
        against the 64-slot localized groove grid (entropy + PDB crystal contact prior init,
        100% unconstrained!) + 1 layer of core-to-grid cross-attention + geometric prior.

    Both modes combine candidates via an exact Boltzmann partition function into ``z_bind``
    and project register probabilities back onto peptide residues to emit contiguous ``pos_w``
    (enabling identical PDB crystal ``core_align`` supervision across all Q0 architectures).
    """

    def __init__(
        self,
        d_model: int,
        *,
        mode: str = "softpocket",
        n_heads: int = 8,
        d_ff: int = 1024,
        n_grid: int = 64,
        n_core_slots: int = 9,
        n_ch: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
        anchor_pinned_bulge: bool = False,
        unified_register_priors: bool = False,
        groove_grid_mode: str = "resample",
        groove_grid_slots: tuple[tuple[str, str], ...] | None = None,
        direct_pocket_bilinear: bool = False,
        register_free_energy_mode: str = "",
        boltzmann_em_energy: bool = False,
        boltzmann_detached_geom: bool = False,
        direct_bilinear_rank: int = 16,
        openness_gated_direct_bilinear: bool = False,
        use_frontier_rep_fixes: bool = False,
        bidirectional_rounds: int = 0,
        suppress_open_groove_terminus: bool = False,
        closed_early_terminus: bool = False,
        discrete_closed_slots: bool = False,
        groove_3d_contact_bias: bool = False,
        use_qk_norm: bool = False,
        use_rmsnorm: bool = False,
        core_relative_pfr_pos: bool = False,
        pfr_pos_mode: str = "default",
        register_preserving_presentation: bool = False,
        core_relative_recognition: bool = False,
        n_pres_registers: int = 4,
        d_reg_pres: int = 64,
    ) -> None:
        super().__init__()
        if mode not in ("xattn", "softpocket"):
            raise ValueError(f"Unknown _SlidingRegisterBindingHead mode={mode!r}")
        self.d_model = int(d_model)
        self.mode = str(mode)
        self.n_grid = int(n_grid)
        self.n_core_slots = int(n_core_slots)
        self.n_ch = int(n_ch)
        self.anchor_pinned_bulge = bool(anchor_pinned_bulge)
        self.unified_register_priors = bool(unified_register_priors)
        self.groove_grid_mode = str(groove_grid_mode)
        self.groove_grid_slots = groove_grid_slots
        self.direct_pocket_bilinear = bool(direct_pocket_bilinear)
        if register_free_energy_mode:
            if register_free_energy_mode not in VALID_REGISTER_FREE_ENERGY_MODES:
                raise ValueError(
                    f"Unknown register_free_energy_mode={register_free_energy_mode!r}; "
                    f"expected one of {VALID_REGISTER_FREE_ENERGY_MODES}"
                )
            self.register_free_energy_mode = str(register_free_energy_mode)
            self.boltzmann_em_energy = (
                self.register_free_energy_mode == "occupancy_weighted_pocket_energy"
            )
            self.boltzmann_detached_geom = (
                self.register_free_energy_mode == "frozen_steric_free_energy"
            )
            self.exact_equilibrium_partition = (
                self.register_free_energy_mode == "exact_equilibrium_partition"
            )
        else:
            self.boltzmann_em_energy = bool(boltzmann_em_energy)
            self.boltzmann_detached_geom = bool(boltzmann_detached_geom)
            self.exact_equilibrium_partition = False
            if self.boltzmann_detached_geom:
                self.register_free_energy_mode = "frozen_steric_free_energy"
            elif self.boltzmann_em_energy:
                self.register_free_energy_mode = "occupancy_weighted_pocket_energy"
            else:
                self.register_free_energy_mode = "full_register_free_energy"
        self.openness_gated_direct_bilinear = bool(openness_gated_direct_bilinear)
        self.use_frontier_rep_fixes = bool(use_frontier_rep_fixes or int(bidirectional_rounds) > 0)
        self.bidirectional_rounds = max(0, int(bidirectional_rounds))
        self.suppress_open_groove_terminus = bool(suppress_open_groove_terminus)
        self.closed_early_terminus = bool(closed_early_terminus)
        self.discrete_closed_slots = bool(discrete_closed_slots or closed_early_terminus)
        self.groove_3d_contact_bias = bool(groove_3d_contact_bias)
        self.use_qk_norm = bool(use_qk_norm)
        self.use_rmsnorm = bool(use_rmsnorm)
        eff_pfr_mode = str(pfr_pos_mode or "default").strip()
        if eff_pfr_mode == "default" and bool(core_relative_pfr_pos):
            eff_mode = "discrete_slots"
        else:
            eff_mode = eff_pfr_mode
        if eff_mode not in VALID_PFR_POS_MODES:
            raise ValueError(
                f"Unknown pfr_pos_mode={eff_mode!r}; expected one of {VALID_PFR_POS_MODES}"
            )
        self.pfr_pos_mode = eff_mode
        self.core_relative_pfr_pos = self.pfr_pos_mode == "discrete_slots"
        self.register_preserving_presentation = bool(register_preserving_presentation)
        self.core_relative_recognition = bool(core_relative_recognition)
        self.n_pres_registers = max(1, int(n_pres_registers))
        self.d_reg_pres = max(16, int(d_reg_pres))
        if self.use_frontier_rep_fixes:
            self.dual_term_enc: DualTerminusEncoder | None = DualTerminusEncoder(
                self.d_model,
                suppress_open_groove=self.suppress_open_groove_terminus,
                discrete_closed_slots=self.discrete_closed_slots,
            )
            self.pep_closed_early_sa: RoPESelfAttentionBlock | None = (
                RoPESelfAttentionBlock(
                    self.d_model,
                    n_heads,
                    d_ff,
                    dropout=dropout,
                    use_qk_norm=self.use_qk_norm,
                    use_rmsnorm=self.use_rmsnorm,
                )
                if self.closed_early_terminus
                else None
            )
            self.pep_rope_sa: RoPESelfAttentionBlock | None = RoPESelfAttentionBlock(
                self.d_model,
                n_heads,
                d_ff,
                dropout=dropout,
                use_qk_norm=self.use_qk_norm,
                use_rmsnorm=self.use_rmsnorm,
            )
            self.pep_global_adaln: GlobalSummaryAdaLN | None = GlobalSummaryAdaLN(
                self.d_model, 3 * self.d_model
            )
            self.mhc_global_adaln: GlobalSummaryAdaLN | None = GlobalSummaryAdaLN(
                self.d_model,
                3 * self.d_model if self.bidirectional_rounds > 0 else 2 * self.d_model,
            )
            self.groove_coord_proj: nn.Linear | None = nn.Linear(
                8 if self.groove_3d_contact_bias else 5, self.d_model
            )
            self.pfr_rim_attn: PFRGrooveRimAttention | None = PFRGrooveRimAttention(
                self.d_model,
                n_heads=n_heads,
                dropout=dropout,
                core_relative_pfr_pos=self.core_relative_pfr_pos,
                pfr_pos_mode=self.pfr_pos_mode,
                use_qk_norm=self.use_qk_norm,
                use_rmsnorm=self.use_rmsnorm,
                use_3d_rim_bias=self.groove_3d_contact_bias,
            )
        else:
            self.dual_term_enc = None
            self.pep_closed_early_sa = None
            self.pep_rope_sa = None
            self.pep_global_adaln = None
            self.mhc_global_adaln = None
            self.groove_coord_proj = None
            self.pfr_rim_attn = None
        if self.groove_3d_contact_bias:
            self.pocket_3d_rbf_closed: Groove3DRBFBias | None = Groove3DRBFBias(1)
            self.pocket_3d_rbf_open: Groove3DRBFBias | None = Groove3DRBFBias(1)
        else:
            self.pocket_3d_rbf_closed = None
            self.pocket_3d_rbf_open = None
        if self.register_preserving_presentation:
            self.reg_pres_feat_proj: nn.Sequential | None = nn.Sequential(
                nn.LayerNorm(3 * self.d_model + 3),
                nn.Linear(3 * self.d_model + 3, self.d_reg_pres),
                nn.GELU(),
            )
        else:
            self.reg_pres_feat_proj = None
        if self.bidirectional_rounds > 0:
            self.bidir_blocks: nn.ModuleList | None = nn.ModuleList(
                [
                    BidirectionalInducedFitBlock(self.d_model, n_heads, d_ff, dropout=dropout)
                    for _ in range(self.bidirectional_rounds)
                ]
            )
        else:
            self.bidir_blocks = None
        self.direct_bilinear: _DirectPocketBilinearModule | None = (
            _DirectPocketBilinearModule(
                self.d_model,
                n_core_slots=self.n_core_slots,
                n_grid=self.n_grid,
                rank=int(direct_bilinear_rank),
                openness_gated=self.openness_gated_direct_bilinear,
                cooperative_energy=self.exact_equilibrium_partition,
            )
            if self.direct_pocket_bilinear
            else None
        )
        self.d_slot = max(24, self.d_model // 4)
        self.d_grid_geom = 8

        # 1. Sequence-only MHC groove geometry prior: (kappa_n, kappa_c, w0, g_short, g_long)
        self.groove_grid_geom_proj = nn.Linear(self.d_model, self.d_grid_geom)
        geom_in_dim = 2 * self.d_model + self.n_grid * self.d_grid_geom
        geom_out = nn.Linear(64, 7)
        with torch.no_grad():
            nn.init.normal_(geom_out.weight, std=0.05)
            geom_out.bias.copy_(torch.tensor([-0.3, -0.3, 0.0, -1.5, -1.5, 0.0, 0.0]))
        self.groove_geom_mlp = nn.Sequential(
            nn.LayerNorm(geom_in_dim),
            nn.Linear(geom_in_dim, 64),
            nn.GELU(),
            geom_out,
        )

        # Ordered 9-slot core positional embeddings
        self.core_slot_emb = nn.Embedding(self.n_core_slots, self.d_model)
        nn.init.normal_(self.core_slot_emb.weight, std=0.2)

        # 2. Core-to-groove interaction blocks (mode-specific)
        if self.mode == "xattn":
            self.xattn_blocks = nn.ModuleList(
                [
                    _PreLNCrossAttnBlock(self.d_model, n_heads, d_ff, dropout=dropout)
                    for _ in range(max(1, int(n_layers)))
                ]
            )
            self.core_norm: nn.LayerNorm | None = None
            self.grid_norm: nn.LayerNorm | None = None
            self.to_u: nn.Linear | None = None
            self.to_v: nn.Linear | None = None
            self.core_groove_gate: nn.Parameter | None = None
            self.core_groove_gate_open: nn.Parameter | None = None
            self.allele_gate_rank = 0
            self.allele_gate_u: nn.Linear | None = None
            self.allele_gate_v: nn.Parameter | None = None
            self.slot_log_salience_closed: nn.Parameter | None = None
            self.slot_log_salience_open: nn.Parameter | None = None
            self.pocket_slot_proj: nn.Linear | None = None
            self.pocket_energy_proj: nn.Sequential | None = None
        else:
            r_dim = max(24, self.d_model // 4)
            self.r_dim = r_dim
            self.core_norm = nn.LayerNorm(self.d_model)
            self.grid_norm = nn.LayerNorm(self.d_model)
            self.to_u = nn.Linear(self.d_model, self.n_ch * r_dim, bias=False)
            self.to_v = nn.Linear(self.d_model, self.n_ch * r_dim, bias=False)
            if self.groove_grid_mode in VALID_V8_IMGT_GRID_MODES:
                self.core_groove_gate = nn.Parameter(
                    init_imgt_core_groove_contact_logits(
                        self.n_core_slots,
                        self.groove_grid_mode,
                        anchor_mode="closed",
                        grid_slots=self.groove_grid_slots,
                    )
                )
            else:
                self.core_groove_gate = nn.Parameter(
                    _init_mhc_core_groove_contact_logits(
                        self.n_core_slots,
                        self.n_grid,
                        anchor_mode="closed" if self.unified_register_priors else "default",
                    )
                )
            if self.unified_register_priors:
                if self.groove_grid_mode in VALID_V8_IMGT_GRID_MODES:
                    self.core_groove_gate_open = nn.Parameter(
                        init_imgt_core_groove_contact_logits(
                            self.n_core_slots,
                            self.groove_grid_mode,
                            anchor_mode="open",
                            grid_slots=self.groove_grid_slots,
                        )
                    )
                else:
                    self.core_groove_gate_open = nn.Parameter(
                        _init_mhc_core_groove_contact_logits(
                            self.n_core_slots, self.n_grid, anchor_mode="open"
                        )
                    )
                self.allele_gate_rank = 8
                self.allele_gate_u = nn.Linear(
                    2 * self.d_model, self.n_core_slots * self.allele_gate_rank
                )
                nn.init.zeros_(self.allele_gate_u.weight)
                nn.init.zeros_(self.allele_gate_u.bias)
                self.allele_gate_v = nn.Parameter(
                    torch.randn(self.n_grid, self.allele_gate_rank) * 0.1
                )
                if self.n_core_slots == 9:
                    sal_c = torch.tensor(
                        [1.0, 1.5, 1.0, 0.8, 0.8, 0.8, 0.9, 0.9, 1.6], dtype=torch.float32
                    )
                    sal_o = torch.tensor(
                        [1.5, 0.8, 0.8, 1.5, 0.8, 1.4, 1.3, 0.8, 1.5], dtype=torch.float32
                    )
                else:
                    sal_c = torch.ones((self.n_core_slots,), dtype=torch.float32)
                    sal_o = torch.ones((self.n_core_slots,), dtype=torch.float32)
                self.slot_log_salience_closed = nn.Parameter(torch.log(sal_c))
                self.slot_log_salience_open = nn.Parameter(torch.log(sal_o))
            else:
                self.core_groove_gate_open = None
                self.allele_gate_rank = 0
                self.allele_gate_u = None
                self.allele_gate_v = None
                self.slot_log_salience_closed = None
                self.slot_log_salience_open = None
            self.pocket_slot_proj = nn.Linear(self.n_grid * self.n_ch, self.d_model)
            self.pocket_energy_proj = nn.Sequential(
                nn.LayerNorm(self.n_core_slots * self.n_ch),
                nn.Linear(self.n_core_slots * self.n_ch, self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, self.d_model),
            )
            self.xattn_blocks = nn.ModuleList(
                [_PreLNCrossAttnBlock(self.d_model, n_heads, d_ff, dropout=dropout)]
            )

        # 3. Ordered 9-slot core readout + bias-free PFR readouts (exact 0 when overhang == 0!)
        self.core_slot_bottleneck = nn.Linear(self.d_model, self.d_slot)
        self.core_ordered_proj = nn.Sequential(
            nn.LayerNorm(self.n_core_slots * self.d_slot),
            nn.Linear(self.n_core_slots * self.d_slot, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        if self.unified_register_priors:
            self.pfr_open_delta: nn.Linear | None = nn.Linear(2 * self.d_model, 2)
            nn.init.zeros_(self.pfr_open_delta.weight)
            nn.init.zeros_(self.pfr_open_delta.bias)
        else:
            self.pfr_open_delta = None
        if not self.use_frontier_rep_fixes:
            self.groove_n_rim: nn.Sequential | None = nn.Sequential(
                nn.LayerNorm(2 * self.d_model), nn.Linear(2 * self.d_model, self.d_model)
            )
            self.groove_c_rim: nn.Sequential | None = nn.Sequential(
                nn.LayerNorm(2 * self.d_model), nn.Linear(2 * self.d_model, self.d_model)
            )
            self.n_pfr_proj: nn.Linear | None = nn.Linear(
                2 * self.d_model, self.d_model, bias=False
            )
            self.c_pfr_proj: nn.Linear | None = nn.Linear(
                2 * self.d_model, self.d_model, bias=False
            )
            self.n_pfr_len_proj: nn.Linear | None = nn.Linear(1, self.d_model, bias=False)
            self.c_pfr_len_proj: nn.Linear | None = nn.Linear(1, self.d_model, bias=False)
            for mod in (
                self.n_pfr_proj,
                self.c_pfr_proj,
                self.n_pfr_len_proj,
                self.c_pfr_len_proj,
            ):
                nn.init.normal_(mod.weight, std=0.02)
        else:
            self.groove_n_rim = None
            self.groove_c_rim = None
            self.n_pfr_proj = None
            self.c_pfr_proj = None
            self.n_pfr_len_proj = None
            self.c_pfr_len_proj = None

        fuse_in = (4 if self.mode == "softpocket" else 3) * self.d_model + 5
        self.cand_fuse = nn.Sequential(
            nn.LayerNorm(fuse_in),
            nn.Linear(fuse_in, self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_model, self.d_model),
        )
        if self.exact_equilibrium_partition:
            # Unified nonlinear per-register binding free-energy MLP (d -> d -> 1) operating
            # BEFORE register pooling across core + pocket + rim-PFR representations.
            e_out = nn.Linear(self.d_model, 1)
            nn.init.normal_(e_out.weight, std=0.02)
            nn.init.zeros_(e_out.bias)
            self.cand_energy_head: nn.Module = nn.Sequential(
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, self.d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                e_out,
            )
        else:
            self.cand_energy_head = nn.Linear(self.d_model, 1)
        if self.openness_gated_direct_bilinear:
            # Zero-at-overhang-0 direct PFR & flank-length energy residual for open grooves
            self.pfr_energy_head: nn.Linear | None = nn.Linear(2 * self.d_model + 2, 1, bias=False)
            nn.init.zeros_(self.pfr_energy_head.weight)
        else:
            self.pfr_energy_head = None
        self._per_chunk_grid_threshold = 512
        self._compiled_softpocket_pre: Any | None = None
        self._compiled_softpocket_post: Any | None = None
        self._compiled_softpocket_eager: Any | None = None
        self._last_softpocket_used_grouped_mm: bool = False

    def enable_compiled_kernels(
        self, *, compile_fn: Any, mode: str = "default", dynamic: bool = True
    ) -> None:
        """Compile pure-tensor soft-pocket pre/post/fallback kernels (zero state_dict drift)."""
        if self.mode != "softpocket":
            return
        self._compiled_softpocket_pre = compile_fn(
            self._softpocket_pre_impl, mode=mode, dynamic=dynamic
        )
        self._compiled_softpocket_post = compile_fn(
            self._softpocket_post_impl, mode=mode, dynamic=dynamic
        )
        self._compiled_softpocket_eager = compile_fn(
            self._softpocket_eager_impl, mode=mode, dynamic=dynamic
        )

    def _softpocket_pre_impl(self, hc_ch: torch.Tensor) -> torch.Tensor:
        assert self.core_norm is not None and self.to_u is not None
        cnt = hc_ch.size(0)
        return self.to_u(self.core_norm(hc_ch)).view(cnt, self.n_core_slots, self.n_ch, self.r_dim)

    def _softpocket_post_impl(
        self,
        hc_ch: torch.Tensor,
        e_mat_ch: torch.Tensor,
        al_ch: torch.Tensor,
        cg_w_al_in: torch.Tensor | None,
        sal_al_in: torch.Tensor | None,
        cg_w_in: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.pocket_energy_proj is not None and self.pocket_slot_proj is not None
        cnt = hc_ch.size(0)
        edt = e_mat_ch.dtype
        if cg_w_al_in is not None and sal_al_in is not None:
            e_sum_ch = (
                torch.einsum(
                    "cmkh,cmk->cmh",
                    e_mat_ch,
                    cg_w_al_in.index_select(0, al_ch).to(dtype=edt),
                )
                * sal_al_in.index_select(0, al_ch).to(dtype=edt).unsqueeze(-1)
            ).reshape(cnt, -1)
        else:
            assert cg_w_in is not None
            e_sum_ch = torch.einsum("cmkh,mk->cmh", e_mat_ch, cg_w_in.to(dtype=edt)).reshape(
                cnt, -1
            )
        p_out_ch = self.pocket_energy_proj(e_sum_ch)
        hc_p_ch = hc_ch + self.pocket_slot_proj(e_mat_ch.reshape(cnt, self.n_core_slots, -1))
        return p_out_ch, hc_p_ch

    def _softpocket_eager_impl(
        self,
        hc_ch: torch.Tensor,
        grid_ch: torch.Tensor,
        al_ch: torch.Tensor,
        v_al_t_in: torch.Tensor,
        cg_w_al_in: torch.Tensor | None,
        sal_al_in: torch.Tensor | None,
        cg_w_in: torch.Tensor | None,
        inv_sr: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        u_ch = self._softpocket_pre_impl(hc_ch)
        v_ch = v_al_t_in.index_select(0, grid_ch)
        e_mat_ch = torch.einsum("cmhr,chrk->cmkh", u_ch, v_ch) * inv_sr
        return self._softpocket_post_impl(hc_ch, e_mat_ch, al_ch, cg_w_al_in, sal_al_in, cg_w_in)

    def groove_geometry(
        self, g_ctx_u: torch.Tensor, g_grid: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Compute interpretable groove geometry parameters per unique allele ``(n_al,)``."""
        g_loc = self.groove_grid_geom_proj(g_grid).reshape(g_grid.size(0), -1)
        raw = self.groove_geom_mlp(torch.cat([g_ctx_u, g_loc], dim=-1)).float()
        # Smooth physical bounds prevent early Adam spikes / kappa -> 400 saturation
        # while staying near-identity across the entire physical range ([-3.5, +3.5]).
        kappa_n_raw = 8.0 * torch.tanh(raw[:, 0] / 8.0)
        kappa_c_raw = 8.0 * torch.tanh(raw[:, 1] / 8.0)
        if self.exact_equilibrium_partition:
            # Exact-zero-floor open-groove wall: open ends (kappa_raw < 0) have exact 0.0 wall
            # penalty AND exact 0.0 wall-closing gradient from non-binding long peptides!
            kappa_n = F.relu(kappa_n_raw)
            kappa_c = F.relu(kappa_c_raw)
        else:
            kappa_n = F.softplus(kappa_n_raw)
            kappa_c = F.softplus(kappa_c_raw)
        w0 = 6.0 + 4.0 * torch.sigmoid(raw[:, 2])  # centered at 8.0 (9 residues)
        gamma_short = F.softplus(6.0 * torch.tanh(raw[:, 3] / 6.0))
        gamma_long = F.softplus(6.0 * torch.tanh(raw[:, 4] / 6.0))
        bulge_center = 0.25 + 0.50 * torch.sigmoid(raw[:, 5])
        bulge_flex = torch.sigmoid(raw[:, 6])
        return {
            "kappa_n_raw": kappa_n_raw,
            "kappa_c_raw": kappa_c_raw,
            "kappa_n": kappa_n,
            "kappa_c": kappa_c,
            "w0": w0,
            "gamma_short": gamma_short,
            "gamma_long": gamma_long,
            "bulge_center": bulge_center,
            "bulge_flex": bulge_flex,
        }

    def forward(
        self,
        peptides: Sequence[str],
        p_bank: torch.Tensor,
        g_ctx_u: torch.Tensor,
        g_grid: torch.Tensor,
        g_bank: torch.Tensor,
        g_pad_mask: torch.Tensor,
        pair_al_t: torch.Tensor,
        beta_p: torch.Tensor,
        *,
        p_raw_ids: torch.Tensor | None = None,
        g_aa_ids: torch.Tensor | None = None,
        disable_inner_ckpt: bool = False,
        compute_core_rel_recog: bool = True,
    ) -> dict[str, Any]:
        n_pairs, max_p, d = p_bank.shape
        dev, dt = p_bank.device, p_bank.dtype
        m_slots = self.n_core_slots

        g_u = self.groove_geometry(g_ctx_u, g_grid)
        g_n_rim_u = self.groove_n_rim(g_ctx_u) if self.groove_n_rim is not None else None
        g_c_rim_u = self.groove_c_rim(g_ctx_u) if self.groove_c_rim is not None else None
        if (
            self.boltzmann_em_energy
            or self.boltzmann_detached_geom
            or self.exact_equilibrium_partition
        ):
            # Uncapped openness: ~0.03 for closed Class I (+3.5) vs ~0.95 for open Class II (-3.0)
            open_n_u = torch.sigmoid(-g_u["kappa_n_raw"])
            open_c_u = torch.sigmoid(-g_u["kappa_c_raw"])
        else:
            open_n_u = torch.sigmoid(1.5 - g_u["kappa_n"])
            open_c_u = torch.sigmoid(1.5 - g_u["kappa_c"])
        open_avg_u = 0.5 * (open_n_u + open_c_u)
        pfr_n_scale_u: torch.Tensor | None = None
        pfr_c_scale_u: torch.Tensor | None = None
        if self.unified_register_priors and self.pfr_open_delta is not None:
            pfr_d = 0.35 * torch.tanh(self.pfr_open_delta(g_ctx_u).float())
            pfr_n_scale_u = (open_n_u + pfr_d[:, 0]).clamp(0.0, 1.5).to(dtype=dt)
            pfr_c_scale_u = (open_c_u + pfr_d[:, 1]).clamp(0.0, 1.5).to(dtype=dt)

        # Optional G1 / G2 frontier representation fixes (#232) & bidirectional induced fit (#234):
        # Fixes dead p_coords by injecting openness-gated dual-terminus (d_N, d_C, log L), RoPE
        # peptide self-attention, global (z_pep, z_mhc) AdaLN, and optional induced-fit rounds!
        g_grid_eff = g_grid
        grid_is_per_pair = False
        if self.use_frontier_rep_fixes:
            assert (
                self.dual_term_enc is not None
                and self.pep_rope_sa is not None
                and self.pep_global_adaln is not None
                and self.mhc_global_adaln is not None
                and self.groove_coord_proj is not None
            )
            pep_lens_t = torch.tensor([len(p) for p in peptides], dtype=torch.long, device=dev)
            pos_p = get_cached_arange(max_p, dtype=torch.long, device=dev).unsqueeze(0)
            p_pad_m = pos_p >= pep_lens_t.unsqueeze(1)
            p_val_m = (~p_pad_m).to(dtype=dt).unsqueeze(-1)
            open_pair = open_avg_u.index_select(0, pair_al_t)
            p_bank = (
                p_bank + self.dual_term_enc(pep_lens_t, max_p, open_pair, p_valid=p_val_m)
            ) * p_val_m
            all_unpadded_p = all(len(p) == max_p for p in peptides)
            if self.pep_closed_early_sa is not None:
                # Extra closed-groove-only RoPE self-attention over terminus-tagged tokens:
                # exact 0.0 gate on open-groove Class II (open_pair >= 0.85), full 1.0 on Class I!
                closed_gate_p = (
                    (1.0 - ((open_pair - 0.15) / 0.70).clamp(0.0, 1.0)).to(dtype=dt).view(-1, 1, 1)
                )
                p_bank_early = self.pep_closed_early_sa(
                    p_bank, p_pad_m, all_unpadded=all_unpadded_p
                )
                p_bank = (p_bank + closed_gate_p * (p_bank_early - p_bank)) * p_val_m
            z_pep_g = (p_bank * p_val_m).sum(dim=1) / pep_lens_t.to(dtype=dt).clamp_min(
                1.0
            ).unsqueeze(-1)
            cond_g = torch.cat((z_pep_g, g_ctx_u.index_select(0, pair_al_t)), dim=-1)
            p_bank = self.pep_global_adaln(p_bank, cond_g, valid_mask=p_val_m)
            p_bank = self.pep_rope_sa(p_bank, p_pad_m, all_unpadded=all_unpadded_p)
            g_coords = build_imgt_groove_coords(
                g_grid.size(1),
                tuple(self.groove_grid_slots or ()),  # type: ignore[arg-type]
                device=dev,
                dtype=dt,
            )
            g3d_tensors: dict[str, torch.Tensor] | None = (
                build_imgt_groove_3d_tensors(
                    g_grid.size(1),
                    tuple(self.groove_grid_slots or ()),  # type: ignore[arg-type]
                    device=dev,
                    dtype=dt,
                )
                if self.groove_3d_contact_bias
                else None
            )
            if g3d_tensors is not None:
                g_coords = torch.cat((g_coords, g3d_tensors["slot_xyz"]), dim=-1)
            g_grid_c = g_grid + self.groove_coord_proj(g_coords).unsqueeze(0)
            if self.bidir_blocks is not None and len(self.bidir_blocks) > 0:
                b_chunk = 512 if self.training else 1024
                use_b_ckpt = bool(self.training and torch.is_grad_enabled() and n_pairs > b_chunk)
                if n_pairs <= b_chunk:
                    h_m = self.mhc_global_adaln(g_grid_c.index_select(0, pair_al_t), cond_g)
                    for bblk in self.bidir_blocks:
                        p_bank, h_m = bblk(p_bank, h_m, p_pad_m)
                else:
                    pb_parts: list[torch.Tensor] = []
                    hm_parts: list[torch.Tensor] = []
                    for p0 in range(0, n_pairs, b_chunk):
                        p1 = min(n_pairs, p0 + b_chunk)
                        pb_c = p_bank[p0:p1]
                        hm_c = self.mhc_global_adaln(
                            g_grid_c.index_select(0, pair_al_t[p0:p1]), cond_g[p0:p1]
                        )
                        pm_c = p_pad_m[p0:p1]
                        for bblk in self.bidir_blocks:
                            if use_b_ckpt:
                                pb_c, hm_c = _grad_checkpoint(
                                    bblk, pb_c, hm_c, pm_c, use_reentrant=False
                                )
                            else:
                                pb_c, hm_c = bblk(pb_c, hm_c, pm_c)
                        pb_parts.append(pb_c)
                        hm_parts.append(hm_c)
                    p_bank = torch.cat(pb_parts, dim=0)
                    h_m = torch.cat(hm_parts, dim=0)
                g_grid_eff = h_m
                grid_is_per_pair = True
            else:
                g_grid_eff = self.mhc_global_adaln(g_grid_c, g_ctx_u)

        # Interpolation depends only on the span geometry. Build it once per
        # (peptide length, register), then project all pairs sharing that length.
        layout = RegisterLayout.build(peptides, dev)
        c_pair_t = layout.pair_ids
        n_c = c_pair_t.numel()
        c_al_t = pair_al_t.index_select(0, c_pair_t)
        starts_f = layout.starts.float()
        clens_f = layout.lengths.float()
        plens_f = layout.peptide_lengths.float()
        w_c = (clens_f - 1.0).clamp_min(1.0)
        n_templates = starts_f.numel()

        # Extract M=9 ordered core tokens (exact identity when core_len==9; smooth grid or
        # crystallographically anchor-pinned bulge mapping otherwise — zero mhc_class branch!)
        slot_u = torch.linspace(0.0, 1.0, m_slots, device=dev, dtype=torch.float32)  # (M,)
        pos_l = torch.arange(max_p, device=dev, dtype=torch.float32).unsqueeze(0)  # (1, L)
        c_t0 = starts_f.unsqueeze(1)  # (C, 1)
        c_t1 = (starts_f + clens_f - 1.0).unsqueeze(1)  # (C, 1)
        centers = c_t0 + slot_u.unsqueeze(0) * (c_t1 - c_t0)  # (C, M)
        in_core = (pos_l >= c_t0 - 1e-4) & (pos_l <= c_t1 + 1e-4)  # (C, L)
        slot_in_core = in_core.unsqueeze(1).expand(n_templates, m_slots, max_p)  # (C, M, L)
        sigma = (
            torch.where(
                (clens_f - float(m_slots)).abs() < 0.1,
                torch.full_like(clens_f, 0.25),
                (w_c / float(max(m_slots - 1, 1))).clamp(0.45, 1.25),
            )
            .view(n_templates, 1, 1)
            .expand(n_templates, m_slots, 1)
        )
        if self.anchor_pinned_bulge and m_slots == 9:
            # Pin N-term P1-P4 [0..3] and C-term P7-P9 [L-3..L-1] at sigma=0.25 (zero blur)
            # while focusing the central bulge strictly on slots P5-P6 (L>=10) or P5 (L==8).
            # Check in Python from template lengths to avoid 3 GPU->CPU .item() sync stalls!
            has_bulge = any(cl >= 10 for cl in layout.core_lengths)
            has_8mer = any(cl == 8 for cl in layout.core_lengths)
            if has_bulge or has_8mer:
                is_bulge = clens_f >= 9.5  # (C,)
                is_8mer = (clens_f - 8.0).abs() < 0.1  # (C,)
                centers = centers.clone()
                sigma = sigma.clone()
                slot_in_core = slot_in_core.clone()
                if has_bulge:
                    b_s = starts_f[is_bulge]  # (Cb,)
                    b_l = clens_f[is_bulge]
                    mid_lo = b_s + 4.0
                    mid_hi = b_s + b_l - 4.0
                    mid_span = (mid_hi - mid_lo).clamp_min(1.0)
                    b_centers = torch.stack(
                        [
                            b_s + 0.0,
                            b_s + 1.0,
                            b_s + 2.0,
                            b_s + 3.0,
                            mid_lo + 0.25 * mid_span,
                            mid_lo + 0.75 * mid_span,
                            b_s + b_l - 3.0,
                            b_s + b_l - 2.0,
                            b_s + b_l - 1.0,
                        ],
                        dim=1,
                    )
                    mid_sig = (0.35 * mid_span).clamp(0.45, 1.15)
                    pin_sig = torch.full_like(mid_sig, 0.25)
                    b_sigma = torch.stack(
                        [
                            pin_sig,
                            pin_sig,
                            pin_sig,
                            pin_sig,
                            mid_sig,
                            mid_sig,
                            pin_sig,
                            pin_sig,
                            pin_sig,
                        ],
                        dim=1,
                    ).unsqueeze(-1)
                    centers[is_bulge] = b_centers
                    sigma[is_bulge] = b_sigma
                    mid_mask = (pos_l >= mid_lo.unsqueeze(1) - 1e-4) & (
                        pos_l <= mid_hi.unsqueeze(1) + 1e-4
                    )  # (Cb, L)
                    slot_in_core[is_bulge, 4, :] = mid_mask
                    slot_in_core[is_bulge, 5, :] = mid_mask
                if has_8mer:
                    e_s = starts_f[is_8mer]
                    e_offsets = torch.tensor(
                        [0.0, 1.0, 2.0, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0],
                        device=dev,
                        dtype=torch.float32,
                    ).unsqueeze(0)
                    e_sigs = torch.tensor(
                        [0.25, 0.25, 0.25, 0.25, 0.55, 0.25, 0.25, 0.25, 0.25],
                        device=dev,
                        dtype=torch.float32,
                    ).view(1, 9, 1)
                    centers[is_8mer] = e_s.unsqueeze(1) + e_offsets
                    sigma[is_8mer] = e_sigs.expand(e_s.size(0), -1, -1)

        dist2 = (pos_l.unsqueeze(1) - centers.unsqueeze(-1)).pow(2)  # (C, M, L)
        core_logits = (-0.5 * dist2 / sigma.pow(2)).masked_fill(~slot_in_core, -1e4)
        core_w = F.softmax(core_logits, dim=-1).to(dtype=dt)  # (C, M, L)

        n_mask = (pos_l < c_t0) & (pos_l < plens_f.unsqueeze(1))
        c_mask = (pos_l > c_t1) & (pos_l < plens_f.unsqueeze(1))
        if self.pfr_rim_attn is None:
            # The two ordinary flank means are two more rows of the same projection.
            flanks = torch.stack((n_mask, c_mask), dim=1).float()
            means = flanks / flanks.sum(dim=2, keepdim=True).clamp_min(1.0)
            weights = torch.cat((core_w, means.to(dtype=dt)), dim=1)
        else:
            weights = core_w
        projected = layout.project(p_bank, weights)
        # The embedding is tiny, but adding it in FP32 widens the entire
        # [register, slot, channel] residual stream under BF16 autocast.
        slot_dtype = torch.bfloat16 if projected.dtype == torch.bfloat16 else dt
        slot_embedding = self.core_slot_emb.weight.to(dtype=slot_dtype)
        core_h = projected[:, :m_slots] + slot_embedding

        # Only the compressed register outputs and small scalar metadata need
        # candidate order. The interaction and pooling below remain allele-specific.
        starts_l = layout.expand(layout.starts)
        lens_l = layout.expand(layout.lengths)
        starts_f = starts_l.float()
        clens_f = lens_l.float()
        oh_n = starts_f
        oh_c = (layout.expand(plens_f) - starts_f - clens_f).clamp_min(0.0)
        w_c = (clens_f - 1.0).clamp_min(1.0)

        if self.pfr_rim_attn is not None:
            pfr_n_sc = (
                pfr_n_scale_u.index_select(0, c_al_t)
                if pfr_n_scale_u is not None
                else torch.ones((n_c,), device=dev, dtype=dt)
            )
            pfr_c_sc = (
                pfr_c_scale_u.index_select(0, c_al_t)
                if pfr_c_scale_u is not None
                else torch.ones((n_c,), device=dev, dtype=dt)
            )
            pfr_pair_al = (
                torch.arange(n_pairs, device=dev, dtype=torch.long)
                if grid_is_per_pair
                else pair_al_t
            )
            dist_rim_min: torch.Tensor | None = None
            if self.groove_3d_contact_bias:
                _g3d_pfr = build_imgt_groove_3d_tensors(
                    g_grid_eff.size(1),
                    tuple(self.groove_grid_slots or ()),  # type: ignore[arg-type]
                    device=dev,
                    dtype=dt,
                )
                dist_rim_min = torch.minimum(_g3d_pfr["dist_rim_n_ii"], _g3d_pfr["dist_rim_c_ii"])
            z_n_pfr, z_c_pfr = self.pfr_rim_attn(
                p_bank,
                g_grid_eff,
                pfr_pair_al,
                c_pair_t,
                n_mask,
                c_mask,
                c_t0.squeeze(1),
                c_t1.squeeze(1),
                pfr_n_sc,
                pfr_c_sc,
                layout=layout,
                dist_rim_min=dist_rim_min,
            )
        else:
            assert (
                self.n_pfr_proj is not None
                and self.c_pfr_proj is not None
                and self.n_pfr_len_proj is not None
                and self.c_pfr_len_proj is not None
                and g_n_rim_u is not None
                and g_c_rim_u is not None
            )
            n_mean = projected[:, m_slots]
            n_adj = p_bank[c_pair_t, (starts_l - 1).clamp_min(0)]
            n_gate = (oh_n > 0.5).to(dtype=dt).unsqueeze(-1)
            if pfr_n_scale_u is not None:
                n_gate = n_gate * pfr_n_scale_u.index_select(0, c_al_t).unsqueeze(-1)
            z_n_pfr = (
                self.n_pfr_proj(torch.cat([n_adj, n_mean], dim=-1))
                + self.n_pfr_len_proj(torch.log1p(oh_n).to(dtype=dt).unsqueeze(-1))
            ) * (n_gate * (1.0 + torch.tanh(g_n_rim_u.index_select(0, c_al_t))))

            c_mean = projected[:, m_slots + 1]
            c_adj = p_bank[c_pair_t, (starts_l + lens_l).clamp_max(max_p - 1)]
            c_gate = (oh_c > 0.5).to(dtype=dt).unsqueeze(-1)
            if pfr_c_scale_u is not None:
                c_gate = c_gate * pfr_c_scale_u.index_select(0, c_al_t).unsqueeze(-1)
            z_c_pfr = (
                self.c_pfr_proj(torch.cat([c_adj, c_mean], dim=-1))
                + self.c_pfr_len_proj(torch.log1p(oh_c).to(dtype=dt).unsqueeze(-1))
            ) * (c_gate * (1.0 + torch.tanh(g_c_rim_u.index_select(0, c_al_t))))

        # Groove-conditioned geometric free-energy prior (zero class label!)
        kn = g_u["kappa_n"].index_select(0, c_al_t)
        kc = g_u["kappa_c"].index_select(0, c_al_t)
        w0 = g_u["w0"].index_select(0, c_al_t)
        g_short = g_u["gamma_short"].index_select(0, c_al_t)
        g_long = g_u["gamma_long"].index_select(0, c_al_t)
        dw_c = w_c - w0
        e_geom = (
            -kn * oh_n - kc * oh_c - g_short * F.relu(-dw_c).pow(2) - g_long * F.relu(dw_c).pow(2)
        )

        # Allele-grouped zero-copy core-to-groove interaction (zero O(n_c * n_grid) copies)
        core_out: torch.Tensor
        pocket_out: torch.Tensor | None = None
        if self.mode == "xattn":
            xa_pol = resolve_binding_compute_policy(
                dev, d_model=self.d_model, binding_arch="sliding_xattn"
            )
            c_chunk = (
                max(2048, xa_pol.sliding_xattn_chunk_eval // 4)
                if not self.training
                else max(512, xa_pol.sliding_xattn_chunk_train // 4)
            )
            q_zero_mask = torch.zeros((1, m_slots), device=dev, dtype=torch.bool)
            core_x_parts: list[torch.Tensor] = []
            for s0 in range(0, n_c, c_chunk):
                s1 = min(n_c, s0 + c_chunk)
                bs_c = s1 - s0
                hc = core_h[s0:s1]
                al_c = c_al_t[s0:s1]
                qm_c = q_zero_mask.expand(bs_c, -1)
                gb_c = g_bank.index_select(0, al_c)
                gm_c = g_pad_mask.index_select(0, al_c)
                for blk in self.xattn_blocks:
                    hc = blk(hc, gb_c, qm_c, gm_c)
                core_x_parts.append(hc)
            core_out = torch.cat(core_x_parts, dim=0)
        else:
            assert (
                self.core_norm is not None
                and self.grid_norm is not None
                and self.to_u is not None
                and self.to_v is not None
                and self.core_groove_gate is not None
                and self.pocket_slot_proj is not None
                and self.pocket_energy_proj is not None
            )
            n_al = g_ctx_u.size(0)
            n_grid_src = g_grid_eff.size(0)
            c_grid_t = c_pair_t if grid_is_per_pair else c_al_t
            per_chunk_grid = bool(n_grid_src > self._per_chunk_grid_threshold)
            v_al_t: torch.Tensor | None = None
            if not per_chunk_grid:
                g_grid_n = self.grid_norm(g_grid_eff)
                v_all = self.to_v(g_grid_n).view(n_grid_src, self.n_grid, self.n_ch, self.r_dim)
                # Pre-transpose per source: (n_grid_src, n_ch, r_dim, n_grid)
                v_al_t = v_all.permute(0, 2, 3, 1).contiguous()
            cg_w_al: torch.Tensor | None = None
            sal_al: torch.Tensor | None = None
            if (
                self.unified_register_priors
                and self.core_groove_gate_open is not None
                and self.allele_gate_u is not None
                and self.allele_gate_v is not None
                and self.slot_log_salience_closed is not None
                and self.slot_log_salience_open is not None
            ):
                oa3 = open_avg_u.view(n_al, 1, 1)
                delta_u = (
                    self.allele_gate_u(g_ctx_u).float().view(n_al, m_slots, self.allele_gate_rank)
                )
                delta_gate = torch.einsum("amr,kr->amk", delta_u, self.allele_gate_v.float())
                gate_c = self.core_groove_gate.float()
                gate_o = self.core_groove_gate_open.float()
                if (
                    self.groove_3d_contact_bias
                    and self.pocket_3d_rbf_closed is not None
                    and self.pocket_3d_rbf_open is not None
                    and m_slots == 9
                ):
                    _g3d_pk = build_imgt_groove_3d_tensors(
                        self.n_grid,
                        tuple(self.groove_grid_slots or ()),  # type: ignore[arg-type]
                        device=dev,
                        dtype=dt,
                    )
                    gate_c = gate_c + self.pocket_3d_rbf_closed(_g3d_pk["dist_i"]).float()
                    gate_o = gate_o + self.pocket_3d_rbf_open(_g3d_pk["dist_ii"]).float()
                gate_al = (1.0 - oa3) * gate_c.unsqueeze(0) + oa3 * gate_o.unsqueeze(0) + delta_gate
                cg_w_al = F.softmax(gate_al, dim=-1).to(dtype=dt)
                oa2 = open_avg_u.view(n_al, 1)
                sal_c = torch.exp(self.slot_log_salience_closed.float().clamp(-2.0, 2.0))
                sal_o = torch.exp(self.slot_log_salience_open.float().clamp(-2.0, 2.0))
                sal_al = ((1.0 - oa2) * sal_c.unsqueeze(0) + oa2 * sal_o.unsqueeze(0)).to(dtype=dt)
                cg_w = None
            else:
                cg_w = F.softmax(self.core_groove_gate.float(), dim=-1).to(dtype=dt)  # (M, K)
            inv_sr = 1.0 / math.sqrt(float(self.r_dim))
            sl_arch = (
                "sliding_bidirectional"
                if self.bidir_blocks is not None
                else (
                    "sliding_softpocket_fixed"
                    if self.pfr_rim_attn is not None
                    else "sliding_softpocket"
                )
            )
            policy = resolve_binding_compute_policy(dev, d_model=self.d_model, binding_arch=sl_arch)
            p_chunk = (
                policy.sliding_pocket_chunk_train
                if self.training
                else policy.sliding_pocket_chunk_eval
            )
            use_chunk_ckpt = bool(
                (not disable_inner_ckpt)
                and self.training
                and torch.is_grad_enabled()
                and (
                    n_c > policy.sliding_ckpt_candidate_threshold
                    or (per_chunk_grid and n_c > p_chunk)
                )
            )

            # 1. Fully vectorized chunked soft-pocket bilinear GEMMs (zero Python allele loops,
            #    zero .bincount().cpu().tolist() CUDA sync stalls, Hopper grouped_mm fast-path!).
            #    When per_chunk_grid=True (G2 per-pair g_grid_eff with 5k-50k pairs), project
            #    v_sub per chunk on ONLY the unique groove sources in [s0:s1] (~128 pairs vs 50k).
            def _softpocket_chunk(
                hc_ch: torch.Tensor,
                grid_ch: torch.Tensor,
                al_ch: torch.Tensor,
                v_al_t_in: torch.Tensor,
                cg_w_al_in: torch.Tensor | None,
                sal_al_in: torch.Tensor | None,
                cg_w_in: torch.Tensor | None,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                cnt = hc_ch.size(0)
                n_src = v_al_t_in.size(0)
                gmm_dt = _effective_grouped_mm_dtype(hc_ch)
                if _can_use_cuda_grouped_mm(hc_ch.device, gmm_dt, self.r_dim, n_src, cnt):
                    self._last_softpocket_used_grouped_mm = True
                    pre_fn = (
                        self._compiled_softpocket_pre
                        if self._compiled_softpocket_pre is not None
                        else self._softpocket_pre_impl
                    )
                    post_fn = (
                        self._compiled_softpocket_post
                        if self._compiled_softpocket_post is not None
                        else self._softpocket_post_impl
                    )
                    u_ch = pre_fn(hc_ch).to(dtype=gmm_dt)  # (C, M, H, R)
                    perm = torch.argsort(grid_ch)
                    counts = torch.bincount(grid_ch, minlength=n_src)
                    offs_m = torch.cumsum(counts * m_slots, dim=0, dtype=torch.int32)
                    u_s = u_ch.index_select(0, perm)
                    hc_s = hc_ch.index_select(0, perm)
                    al_s = al_ch.index_select(0, perm)
                    k_dim = v_al_t_in.size(3)
                    k_pad = ((k_dim + 15) // 16) * 16
                    v_use = (
                        F.pad(v_al_t_in, (0, k_pad - k_dim)) if k_pad > k_dim else v_al_t_in
                    ).to(dtype=gmm_dt)
                    if self.n_ch * n_src <= CUDA_GROUPED_MM_MAX_GROUPS:
                        u_flat = (
                            u_s.permute(2, 0, 1, 3)
                            .contiguous()
                            .reshape(self.n_ch * cnt * m_slots, self.r_dim)
                        )
                        v_b = (
                            v_use.permute(1, 0, 2, 3)
                            .contiguous()
                            .reshape(self.n_ch * n_src, self.r_dim, k_pad)
                        )
                        offs_all = (
                            offs_m.unsqueeze(0)
                            + (
                                torch.arange(self.n_ch, device=dev, dtype=torch.int32)
                                * (cnt * m_slots)
                            ).unsqueeze(1)
                        ).reshape(-1)
                        e_flat = _call_grouped_mm(u_flat, v_b, offs_all)
                        e_mat_s = (
                            e_flat.view(self.n_ch, cnt, m_slots, k_pad)[..., :k_dim]
                            .permute(1, 2, 3, 0)
                            .contiguous()
                            * inv_sr
                        )
                    else:
                        # Tile across channels so every grouped_mm call stays <= 1024 groups
                        ch_step = max(1, CUDA_GROUPED_MM_MAX_GROUPS // n_src)
                        u_c = u_s.permute(2, 0, 1, 3).contiguous()
                        v_c = v_use.permute(1, 0, 2, 3).contiguous()
                        e_parts_ch: list[torch.Tensor] = []
                        for c0 in range(0, self.n_ch, ch_step):
                            c1 = min(self.n_ch, c0 + ch_step)
                            k_c = c1 - c0
                            offs_ch = (
                                offs_m.unsqueeze(0)
                                + (
                                    torch.arange(k_c, device=dev, dtype=torch.int32)
                                    * (cnt * m_slots)
                                ).unsqueeze(1)
                            ).reshape(-1)
                            ef_c = _call_grouped_mm(
                                u_c[c0:c1].reshape(k_c * cnt * m_slots, self.r_dim),
                                v_c[c0:c1].reshape(k_c * n_src, self.r_dim, k_pad),
                                offs_ch,
                            )
                            e_parts_ch.append(ef_c.view(k_c, cnt, m_slots, k_pad)[..., :k_dim])
                        e_mat_s = (
                            torch.cat(e_parts_ch, dim=0).permute(1, 2, 3, 0).contiguous() * inv_sr
                        )
                    p_s, h_s = post_fn(hc_s, e_mat_s, al_s, cg_w_al_in, sal_al_in, cg_w_in)
                    inv_perm = torch.empty_like(perm)
                    inv_perm[perm] = torch.arange(cnt, device=dev)
                    return p_s.index_select(0, inv_perm), h_s.index_select(0, inv_perm)

                self._last_softpocket_used_grouped_mm = False
                eager_fn = (
                    self._compiled_softpocket_eager
                    if self._compiled_softpocket_eager is not None
                    else self._softpocket_eager_impl
                )
                return eager_fn(
                    hc_ch, grid_ch, al_ch, v_al_t_in, cg_w_al_in, sal_al_in, cg_w_in, inv_sr
                )

            def _softpocket_chunk_from_grid(
                hc_ch: torch.Tensor,
                g_sub: torch.Tensor,
                inv_g: torch.Tensor,
                al_ch: torch.Tensor,
                cg_w_al_in: torch.Tensor | None,
                sal_al_in: torch.Tensor | None,
                cg_w_in: torch.Tensor | None,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                assert self.grid_norm is not None and self.to_v is not None
                v_sub = (
                    self.to_v(self.grid_norm(g_sub))
                    .view(g_sub.size(0), self.n_grid, self.n_ch, self.r_dim)
                    .permute(0, 2, 3, 1)
                    .contiguous()
                )
                return _softpocket_chunk(hc_ch, inv_g, al_ch, v_sub, cg_w_al_in, sal_al_in, cg_w_in)

            if not per_chunk_grid and n_c <= p_chunk and not use_chunk_ckpt:
                assert v_al_t is not None
                pocket_out, hc_cur = _softpocket_chunk(
                    core_h, c_grid_t, c_al_t, v_al_t, cg_w_al, sal_al, cg_w
                )
            else:
                pocket_parts: list[torch.Tensor] = []
                hc_p_parts: list[torch.Tensor] = []
                for s0 in range(0, n_c, p_chunk):
                    s1 = min(n_c, s0 + p_chunk)
                    if per_chunk_grid:
                        uniq_g, inv_g = torch.unique(c_grid_t[s0:s1], return_inverse=True)
                        g_sub = g_grid_eff.index_select(0, uniq_g)
                        if use_chunk_ckpt:
                            p_ch, h_ch = _grad_checkpoint(
                                _softpocket_chunk_from_grid,
                                core_h[s0:s1],
                                g_sub,
                                inv_g,
                                c_al_t[s0:s1],
                                cg_w_al,
                                sal_al,
                                cg_w,
                                use_reentrant=False,
                            )
                        else:
                            p_ch, h_ch = _softpocket_chunk_from_grid(
                                core_h[s0:s1],
                                g_sub,
                                inv_g,
                                c_al_t[s0:s1],
                                cg_w_al,
                                sal_al,
                                cg_w,
                            )
                    else:
                        assert v_al_t is not None
                        if use_chunk_ckpt:
                            p_ch, h_ch = _grad_checkpoint(
                                _softpocket_chunk,
                                core_h[s0:s1],
                                c_grid_t[s0:s1],
                                c_al_t[s0:s1],
                                v_al_t,
                                cg_w_al,
                                sal_al,
                                cg_w,
                                use_reentrant=False,
                            )
                        else:
                            p_ch, h_ch = _softpocket_chunk(
                                core_h[s0:s1],
                                c_grid_t[s0:s1],
                                c_al_t[s0:s1],
                                v_al_t,
                                cg_w_al,
                                sal_al,
                                cg_w,
                            )
                    pocket_parts.append(p_ch)
                    hc_p_parts.append(h_ch)
                pocket_out = torch.cat(pocket_parts, dim=0)
                hc_cur = torch.cat(hc_p_parts, dim=0)

            # 2. Precompute K/V ONCE for per-allele grids (<=512) OR per-chunk on unique groove
            #    sources when g_grid_eff is per-pair (>512, G2 sliding_bidirectional) so large
            #    polyallelic hard-mining batches never allocate multi-GB (N_pairs, 87, 512) K/V.
            xa_chunk = (
                policy.sliding_xattn_chunk_train
                if self.training
                else policy.sliding_xattn_chunk_eval
            )
            use_ffn_ckpt = bool(
                (not disable_inner_ckpt)
                and self.training
                and n_c > max(32768, policy.sliding_ckpt_candidate_threshold)
                and torch.is_grad_enabled()
            )
            ffn_chunk = (
                policy.sliding_ffn_chunk_train if self.training else policy.sliding_ffn_chunk_eval
            )
            for blk in self.xattn_blocks:
                assert isinstance(blk, _PreLNCrossAttnBlock)
                if not per_chunk_grid:
                    k_al, v_al = blk.precompute_kv(g_grid_eff)
                    if n_c <= xa_chunk and not use_chunk_ckpt:
                        hc_xa = blk.forward_xattn_batched_kv(hc_cur, k_al, v_al, c_grid_t)
                    else:
                        hc_xa_parts: list[torch.Tensor] = []
                        for s0 in range(0, n_c, xa_chunk):
                            s1 = min(n_c, s0 + xa_chunk)
                            if use_chunk_ckpt:
                                hc_xa_parts.append(
                                    _grad_checkpoint(
                                        blk.forward_xattn_batched_kv,
                                        hc_cur[s0:s1],
                                        k_al,
                                        v_al,
                                        c_grid_t[s0:s1],
                                        use_reentrant=False,
                                    )
                                )
                            else:
                                hc_xa_parts.append(
                                    blk.forward_xattn_batched_kv(
                                        hc_cur[s0:s1], k_al, v_al, c_grid_t[s0:s1]
                                    )
                                )
                        hc_xa = torch.cat(hc_xa_parts, dim=0)
                else:

                    def _xattn_chunk_from_grid(
                        hc_ch: torch.Tensor,
                        g_sub: torch.Tensor,
                        inv_g: torch.Tensor,
                        _blk: _PreLNCrossAttnBlock = blk,
                    ) -> torch.Tensor:
                        k_sub, v_sub = _blk.precompute_kv(g_sub)
                        return _blk.forward_xattn_batched_kv(hc_ch, k_sub, v_sub, inv_g)

                    hc_xa_parts = []
                    for s0 in range(0, n_c, xa_chunk):
                        s1 = min(n_c, s0 + xa_chunk)
                        uniq_g, inv_g = torch.unique(c_grid_t[s0:s1], return_inverse=True)
                        g_sub = g_grid_eff.index_select(0, uniq_g)
                        if use_chunk_ckpt:
                            hc_xa_parts.append(
                                _grad_checkpoint(
                                    _xattn_chunk_from_grid,
                                    hc_cur[s0:s1],
                                    g_sub,
                                    inv_g,
                                    use_reentrant=False,
                                )
                            )
                        else:
                            hc_xa_parts.append(_xattn_chunk_from_grid(hc_cur[s0:s1], g_sub, inv_g))
                    hc_xa = torch.cat(hc_xa_parts, dim=0)
                if n_c <= ffn_chunk and not use_ffn_ckpt:
                    hc_cur = blk.forward_sattn_ffn(hc_xa)
                else:
                    hc_next_parts: list[torch.Tensor] = []
                    for s0 in range(0, n_c, ffn_chunk):
                        s1 = min(n_c, s0 + ffn_chunk)
                        if use_ffn_ckpt:
                            hc_next_parts.append(
                                _grad_checkpoint(
                                    blk.forward_sattn_ffn, hc_xa[s0:s1], use_reentrant=False
                                )
                            )
                        else:
                            hc_next_parts.append(blk.forward_sattn_ffn(hc_xa[s0:s1]))
                    hc_cur = torch.cat(hc_next_parts, dim=0)

            core_out = hc_cur

        z_core = self.core_ordered_proj(
            self.core_slot_bottleneck(core_out).reshape(n_c, m_slots * self.d_slot)
        )
        detach_g = bool(self.boltzmann_em_energy or self.boltzmann_detached_geom)
        geom_w0 = w0.detach() if detach_g else w0
        geom_e = e_geom.detach() if detach_g else e_geom
        geom_feats = (
            torch.stack(
                [
                    torch.log1p(w_c),
                    (w_c - geom_w0) * 0.25,
                    torch.log1p(oh_n),
                    torch.log1p(oh_c),
                    geom_e * 0.2,
                ],
                dim=-1,
            ).to(dtype=dt)
            * 0.1
        )
        fuse_parts = (
            [z_core, pocket_out, z_n_pfr, z_c_pfr, geom_feats]
            if pocket_out is not None
            else [z_core, z_n_pfr, z_c_pfr, geom_feats]
        )
        z_cand = self.cand_fuse(torch.cat(fuse_parts, dim=-1))
        e_pocket_c = self.cand_energy_head(z_cand).squeeze(-1).float()
        if self.direct_bilinear is not None and p_raw_ids is not None and g_aa_ids is not None:
            db_policy = resolve_binding_compute_policy(dev, d_model=self.d_model)
            db_chunk = (
                db_policy.sliding_pocket_chunk_train
                if self.training
                else db_policy.sliding_pocket_chunk_eval
            )
            z_dir, e_dir = self.direct_bilinear(
                core_w,
                p_raw_ids,
                g_aa_ids,
                c_pair_t,
                c_al_t,
                layout=layout,
                chunk_size=db_chunk,
                disable_inner_ckpt=disable_inner_ckpt,
                cg_w_al=cg_w_al if self.mode == "softpocket" else None,
                cg_w_shared=cg_w if self.mode == "softpocket" else None,
                open_avg_u=open_avg_u.detach() if self.openness_gated_direct_bilinear else None,
            )
            z_cand = z_cand + z_dir.to(dtype=z_cand.dtype)
            e_pocket_c = e_pocket_c - e_dir
        if self.pfr_energy_head is not None:
            has_oh = ((oh_n + oh_c) > 0.0).float() * open_avg_u.detach().index_select(0, c_al_t)
            pfr_in = torch.cat(
                [
                    z_n_pfr,
                    z_c_pfr,
                    torch.log1p(oh_n).to(dtype=dt).unsqueeze(-1),
                    torch.log1p(oh_c).to(dtype=dt).unsqueeze(-1),
                ],
                dim=-1,
            )
            e_pfr = self.pfr_energy_head(pfr_in).squeeze(-1).float()
            e_pocket_c = e_pocket_c + has_oh * e_pfr
        if self.exact_equilibrium_partition:
            # Exact equilibrium statistical-mechanics partition function in log10(nM) units:
            #   g_r = E_chem(r) + DeltaG_steric(r),  DeltaG_steric in [0, 5.0] log10 nM
            #   w_r = softmax(-ln(10) * g_r),  F_eq = -(1/ln(10)) * logsumexp(-ln(10) * g_r)
            # Zero class split, zero learnable temperature cheating, zero wall runaway,
            # and exact responsibility-weighted gradients (dF_eq / dg_r = w_r)!
            steric_raw = (
                kn * oh_n
                + kc * oh_c
                + g_short * F.relu(-dw_c).pow(2)
                + g_long * F.relu(dw_c).pow(2)
            )
            delta_g_steric = 5.0 * torch.tanh(steric_raw / 5.0)
            e_cand = e_pocket_c + delta_g_steric
            beta_phys = math.log(10.0)
            neg_scaled_c = -beta_phys * e_cand
            lse_neg, reg_w = _segment_logsumexp_and_softmax(neg_scaled_c, c_pair_t, n_pairs)
            boltzmann_fe = (-lse_neg / beta_phys).to(dtype=dt)
        else:
            e_cand = e_pocket_c - 0.25 * e_geom
            beta_c = beta_p.float().index_select(0, c_pair_t)
            neg_scaled_c = -beta_c * e_cand
            lse_neg, reg_w = _segment_logsumexp_and_softmax(neg_scaled_c, c_pair_t, n_pairs)
            if self.boltzmann_detached_geom:
                # Exact thermodynamic free energy with detached geometry & inverse temperature:
                # preserves true min_r thermodynamic free energy + Class I bulge steric cost AND
                # exact 0.0 gradient leak into kappa/gamma/beta_p!
                e_cand_fe = e_pocket_c - 0.25 * e_geom.detach()
                beta_det_c = beta_c.detach().clamp_min(1e-3)
                lse_fe, _ = _segment_logsumexp_and_softmax(
                    -beta_det_c * e_cand_fe, c_pair_t, n_pairs
                )
                boltzmann_fe = (-lse_fe / beta_p.float().detach().clamp_min(1e-3)).to(dtype=dt)
            elif self.boltzmann_em_energy:
                # Exact EM expected pocket energy: identical first-order EM weight w_r on pocket
                # chemistry (cand_energy_head & direct_bilinear), zero gradient leak into overhang
                # steric penalties or beta_p, and zero -(1/beta)*H(w) multi-register decoy bias!
                boltzmann_fe = (
                    torch.zeros((n_pairs,), device=dev, dtype=torch.float32)
                    .index_add_(0, c_pair_t, reg_w.detach() * e_pocket_c)
                    .to(dtype=dt)
                )
            else:
                boltzmann_fe = (-lse_neg / beta_p.float().clamp_min(1e-3)).to(dtype=dt)
        cand_log_probs = neg_scaled_c - lse_neg.index_select(0, c_pair_t)
        reg_entropy = torch.zeros((n_pairs,), device=dev, dtype=torch.float32).index_add_(
            0, c_pair_t, -(reg_w * cand_log_probs)
        )
        cand_counts = torch.zeros((n_pairs,), device=dev, dtype=torch.float32).index_add_(
            0, c_pair_t, torch.ones_like(reg_w)
        )
        reg_norm_entropy = torch.where(
            cand_counts > 1.5,
            reg_entropy / torch.log(cand_counts.clamp_min(2.0)),
            torch.zeros_like(reg_entropy),
        )

        # Accumulate the posterior expectation in FP32. Rounding each weight
        # before summation can erase small contributions on long peptides.
        z_bind = (
            torch.zeros((n_pairs, d), device=dev, dtype=torch.float32)
            .index_add_(0, c_pair_t, reg_w.unsqueeze(-1) * z_cand)
            .to(dtype=z_cand.dtype)
        )
        # Project candidate register weights back onto peptide positions -> contiguous pos_w
        span_box = layout.expand(in_core).float() / clens_f.unsqueeze(1).clamp_min(1.0)
        pos_w = (
            torch.zeros((n_pairs, max_p), device=dev, dtype=torch.float32)
            .index_add_(0, c_pair_t, reg_w.unsqueeze(-1) * span_box)
            .to(dtype=dt)
        )

        eff_t0 = torch.zeros((n_pairs,), device=dev, dtype=torch.float32).index_add_(
            0, c_pair_t, reg_w * starts_f
        )
        eff_t1 = torch.zeros((n_pairs,), device=dev, dtype=torch.float32).index_add_(
            0, c_pair_t, reg_w * (starts_f + clens_f - 1.0)
        )
        n_pfr_mass = torch.zeros((n_pairs,), device=dev, dtype=torch.float32).index_add_(
            0, c_pair_t, reg_w * oh_n
        )
        c_pfr_mass = torch.zeros((n_pairs,), device=dev, dtype=torch.float32).index_add_(
            0, c_pair_t, reg_w * oh_c
        )
        bulge_excess = torch.zeros((n_pairs,), device=dev, dtype=torch.float32).index_add_(
            0, c_pair_t, reg_w * F.relu(w_c - w0)
        )
        out_dict: dict[str, Any] = {
            "z_bind": z_bind,
            "pos_w": pos_w,
            "boltzmann_fe": boltzmann_fe,
            "reg_info": {
                "cand_pair_ids": c_pair_t,
                "cand_starts": starts_l,
                "cand_lens": lens_l,
                "cand_energies": e_cand,
                "cand_log_probs": cand_log_probs,
                "cand_probs": reg_w,
                "reg_entropy": reg_entropy,
                "reg_norm_entropy": reg_norm_entropy,
                "cand_counts": cand_counts,
            },
            "geom": {
                "kappa_n_u": g_u["kappa_n"],
                "kappa_c_u": g_u["kappa_c"],
                "open_n_u": open_n_u,
                "open_c_u": open_c_u,
                "w0_u": g_u["w0"],
                "gamma_short_u": g_u["gamma_short"],
                "gamma_long_u": g_u["gamma_long"],
                "bulge_center_u": g_u["bulge_center"],
                "bulge_flex_u": g_u["bulge_flex"],
                "eff_t0": eff_t0,
                "eff_t1": eff_t1,
                "n_pfr_mass": n_pfr_mass,
                "c_pfr_mass": c_pfr_mass,
                "bulge_excess": bulge_excess,
                "z_n_pfr_norm": torch.zeros((n_pairs,), device=dev, dtype=torch.float32).index_add_(
                    0, c_pair_t, reg_w * z_n_pfr.float().norm(dim=-1)
                ),
                "z_c_pfr_norm": torch.zeros((n_pairs,), device=dev, dtype=torch.float32).index_add_(
                    0, c_pair_t, reg_w * z_c_pfr.float().norm(dim=-1)
                ),
            },
        }
        if self.register_preserving_presentation and self.reg_pres_feat_proj is not None:
            k_reg = self.n_pres_registers
            sort_key = c_pair_t.to(torch.int64) * 1_000_000 - (
                reg_w.detach().clamp(0.0, 1.0) * 999_999.0
            ).to(torch.int64)
            order = torch.argsort(sort_key)
            p_sorted = c_pair_t.index_select(0, order)
            counts_p = torch.bincount(c_pair_t, minlength=n_pairs)
            starts_seg = torch.cumsum(counts_p, dim=0) - counts_p
            rank_in_pair = get_cached_arange(
                n_c, device=dev, dtype=torch.long
            ) - starts_seg.index_select(0, p_sorted)
            keep_m = rank_in_pair < k_reg
            kept_orig = order[keep_m]
            kept_p = p_sorted[keep_m]
            kept_r = rank_in_pair[keep_m]

            reg_cand_log_kd = torch.full((n_pairs, k_reg), 6.0, device=dev, dtype=dt)
            reg_cand_valid = torch.zeros((n_pairs, k_reg), device=dev, dtype=torch.bool)
            reg_cand_feat = torch.zeros((n_pairs, k_reg, self.d_reg_pres), device=dev, dtype=dt)

            reg_cand_log_kd[kept_p, kept_r] = e_cand.index_select(0, kept_orig).to(dtype=dt)
            reg_cand_valid[kept_p, kept_r] = True
            kept_scalars = torch.stack(
                (
                    torch.log1p(oh_n.index_select(0, kept_orig)),
                    torch.log1p(oh_c.index_select(0, kept_orig)),
                    torch.log1p(
                        F.relu(w_c.index_select(0, kept_orig) - w0.index_select(0, kept_orig))
                    ),
                ),
                dim=-1,
            ).to(dtype=z_core.dtype)
            kept_raw = torch.cat(
                (
                    z_core.index_select(0, kept_orig),
                    z_n_pfr.index_select(0, kept_orig).to(dtype=z_core.dtype),
                    z_c_pfr.index_select(0, kept_orig).to(dtype=z_core.dtype),
                    kept_scalars,
                ),
                dim=-1,
            )
            reg_cand_feat[kept_p, kept_r] = self.reg_pres_feat_proj(kept_raw).to(dtype=dt)
            out_dict["reg_cand_log_kd"] = reg_cand_log_kd
            out_dict["reg_cand_valid"] = reg_cand_valid
            out_dict["reg_cand_feat"] = reg_cand_feat

        if self.core_relative_recognition and compute_core_rel_recog:
            tmpl_slots, tmpl_cont = compute_core_relative_template_features(
                layout.starts,
                layout.lengths,
                layout.peptide_lengths,
                core_w,
                max_p,
            )
            exp_slots = torch.zeros((n_pairs, max_p, 20), device=dev, dtype=torch.float32)
            exp_cont = torch.zeros((n_pairs, max_p, 5), device=dev, dtype=torch.float32)
            tmpl_ids = layout.template_ids
            cr_chunk = 16384
            for s0 in range(0, n_c, cr_chunk):
                s1 = min(n_c, s0 + cr_chunk)
                tid_c = tmpl_ids[s0:s1]
                pid_c = c_pair_t[s0:s1]
                w_c_ch = reg_w[s0:s1].view(-1, 1, 1)
                exp_slots.index_add_(0, pid_c, w_c_ch * tmpl_slots.index_select(0, tid_c))
                exp_cont.index_add_(0, pid_c, w_c_ch * tmpl_cont.index_select(0, tid_c))
            out_dict["expected_core_rel_slots"] = exp_slots.to(dtype=dt)
            out_dict["expected_core_rel_cont"] = exp_cont.to(dtype=dt)
        return out_dict


class _LocalizedTCRAttention(nn.Module):
    """CDR-preserving localized TCRa/b encoder conditioned on pMHC latent ``z_bind``.

    Zero IMGT tables and zero ANARCI sidecars:
      - Resamples any variable-length ``tcr_a`` and ``tcr_b`` (full V-domains or CDR3-only
        strings, any vertebrate species) onto ``n_slots`` localized structural slots each
        (default ``16 + 16 = 32`` slots) via Gaussian kernel resampling, preserving hypervariable
        CDR1/CDR2/CDR3 loop identity without 1/120 framework mean-pool dilution.
      - Uses ``z_bind`` (aligned pMHC core+bulge representation) as a multi-head cross-attention
        query over the localized TCR slots, fused with global chain pools and presence flags.
      - When both ``tcr_a`` and ``tcr_b`` are absent, returns the learned
        ``population_repertoire_tcr`` marginalization vector (never treated as a negative).
    """

    def __init__(self, d_model: int, *, n_heads: int = 8, n_slots: int = 16) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads) if (self.d_model % int(n_heads) == 0) else 4
        self.d_head = self.d_model // self.n_heads
        self.n_slots = int(n_slots)

        self.slot_emb = nn.Embedding(2 * self.n_slots, self.d_model)
        nn.init.normal_(self.slot_emb.weight, std=0.1)
        self.population_repertoire_tcr = nn.Parameter(torch.randn(self.d_model) * 0.02)
        self.missing_chain_vec = nn.Parameter(torch.zeros(self.d_model))

        self.q_norm = nn.LayerNorm(self.d_model)
        self.kv_norm = nn.LayerNorm(self.d_model)
        self.to_q = nn.Linear(self.d_model, self.d_model, bias=False)
        self.to_k = nn.Linear(self.d_model, self.d_model, bias=False)
        self.to_v = nn.Linear(self.d_model, self.d_model, bias=False)
        self.attn_out = nn.Linear(self.d_model, self.d_model)
        self.fuse = nn.Sequential(
            nn.LayerNorm(3 * self.d_model + 2),
            nn.Linear(3 * self.d_model + 2, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )

    def _build_tcr_bank(
        self,
        tcr_pairs: Sequence[tuple[str, str]],
        enc_pooled: Mapping[str, torch.Tensor],
        enc_states: Mapping[str, torch.Tensor],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s = self.n_slots
        d = self.d_model
        se = self.slot_emb.weight.to(device=device, dtype=dtype)
        miss_c = self.missing_chain_vec.to(device=device, dtype=dtype)
        zero_s = torch.zeros((s, d), device=device, dtype=dtype)
        m_valid = torch.zeros((s,), device=device, dtype=torch.bool)
        m_pad = torch.ones((s,), device=device, dtype=torch.bool)

        slots_l: list[torch.Tensor] = []
        mask_l: list[torch.Tensor] = []
        pa_l: list[torch.Tensor] = []
        pb_l: list[torch.Tensor] = []
        flg_l: list[tuple[float, float]] = []
        for ta, tb in tcr_pairs:
            if ta and ta in enc_states:
                sa = _resample_chain_to_grid(enc_states[ta].to(device=device, dtype=dtype), s)
                sa = sa + se[:s]
                ma = m_valid
                pa = enc_pooled[ta].to(device=device, dtype=dtype)
                fa = 1.0
            else:
                sa, ma, pa, fa = zero_s, m_pad, miss_c, 0.0
            if tb and tb in enc_states:
                sb = _resample_chain_to_grid(enc_states[tb].to(device=device, dtype=dtype), s)
                sb = sb + se[s:]
                mb = m_valid
                pb = enc_pooled[tb].to(device=device, dtype=dtype)
                fb = 1.0
            else:
                sb, mb, pb, fb = zero_s, m_pad, miss_c, 0.0
            slots_l.append(torch.cat([sa, sb], dim=0))
            mask_l.append(torch.cat([ma, mb], dim=0))
            pa_l.append(pa)
            pb_l.append(pb)
            flg_l.append((fa, fb))

        return (
            torch.stack(slots_l, dim=0),  # (M, 2S, d)
            torch.stack(mask_l, dim=0),  # (M, 2S) True=pad
            torch.stack(pa_l, dim=0),  # (M, d)
            torch.stack(pb_l, dim=0),  # (M, d)
            torch.tensor(flg_l, device=device, dtype=dtype),  # (M, 2)
        )

    def encode_batch(
        self,
        z_bind: torch.Tensor,
        tcr_pairs: Sequence[tuple[str, str]],
        enc_pooled: Mapping[str, torch.Tensor],
        enc_states: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        """Return localized ``z_tcr [B, d]`` (or ``population_repertoire_tcr`` where absent)."""
        bs, d = z_bind.shape
        dev, dt = z_bind.device, z_bind.dtype
        pop = self.population_repertoire_tcr.to(device=dev, dtype=dt)
        out = pop.unsqueeze(0).expand(bs, -1).clone()

        has_idx = [i for i, (ta, tb) in enumerate(tcr_pairs) if (ta or tb)]
        if not has_idx:
            return out

        idx_t = torch.tensor(has_idx, dtype=torch.long, device=dev)
        sub_pairs = [tcr_pairs[i] for i in has_idx]
        slots, pad_mask, pa, pb, flg = self._build_tcr_bank(
            sub_pairs, enc_pooled, enc_states, device=dev, dtype=dt
        )
        m = len(has_idx)
        h = self.n_heads
        dh = self.d_head
        zb = z_bind.index_select(0, idx_t)
        q = self.to_q(self.q_norm(zb)).view(m, h, dh)
        kv = self.kv_norm(slots)
        k = self.to_k(kv).view(m, 2 * self.n_slots, h, dh)
        v = self.to_v(kv).view(m, 2 * self.n_slots, h, dh)
        scores = torch.einsum("mhd,mshd->mhs", q.float(), k.float()) * (1.0 / math.sqrt(float(dh)))
        scores = scores.masked_fill(pad_mask.unsqueeze(1), -1e4)
        attn = F.softmax(scores, dim=-1).to(dtype=v.dtype)
        ctx = self.attn_out(torch.einsum("mhs,mshd->mhd", attn, v).reshape(m, d))
        z_sub = self.fuse(
            torch.cat(
                [ctx, pa.to(dtype=ctx.dtype), pb.to(dtype=ctx.dtype), flg.to(dtype=ctx.dtype)],
                dim=-1,
            )
        )
        out[idx_t] = z_sub.to(dtype=out.dtype)
        return out

    def encode_pairwise(
        self,
        z_bind: torch.Tensor,
        tcr_pairs: Sequence[tuple[str, str]],
        enc_pooled: Mapping[str, torch.Tensor],
        enc_states: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        """Compute full ``(M, M, d)`` localized ``z_tcr[i, j]`` for pMHC ``i`` x TCR ``j``."""
        m, d = z_bind.shape
        dev, dt = z_bind.device, z_bind.dtype
        slots, pad_mask, pa, pb, flg = self._build_tcr_bank(
            tcr_pairs, enc_pooled, enc_states, device=dev, dtype=dt
        )
        h = self.n_heads
        dh = self.d_head
        q = self.to_q(self.q_norm(z_bind)).view(m, h, dh)  # (M_i, h, dh)
        kv = self.kv_norm(slots)
        k = self.to_k(kv).view(m, 2 * self.n_slots, h, dh)  # (M_j, 2S, h, dh)
        v = self.to_v(kv).view(m, 2 * self.n_slots, h, dh)
        scores = torch.einsum("ihd,jshd->ijhs", q.float(), k.float()) * (1.0 / math.sqrt(float(dh)))
        scores = scores.masked_fill(pad_mask.view(1, m, 1, 2 * self.n_slots), -1e4)
        attn = F.softmax(scores, dim=-1).to(dtype=dt)  # (M_i, M_j, h, 2S)
        ctx = self.attn_out(torch.einsum("ijhs,jshd->ijhd", attn, v).reshape(m, m, d))
        pa_e = pa.unsqueeze(0).expand(m, -1, -1)
        pb_e = pb.unsqueeze(0).expand(m, -1, -1)
        flg_e = flg.unsqueeze(0).expand(m, -1, -1)
        return self.fuse(torch.cat([ctx, pa_e, pb_e, flg_e], dim=-1))


class GrooveSurfaceTransformer(nn.Module):
    """Unified contextual 100-slot IMGT ``groove_surface`` MHC encoder (#223 streamlined V9).

    Replaces separate 4-layer raw full-length ``groove1``/``groove2`` encoding + ``groove_cross_sa``
    + duplicate ``Q5RimEncoder`` residue embeddings with ONE single alignment and ONE 2-layer
    Pre-LN Transformer over all 100 pan-class ``groove_surface`` slots (``87`` ``binding_groove``
    + ``13`` ``tcr_kir_rim``). Preserves full cross-chain ``alpha1 <-> alpha2/beta1`` contextual
    allosteric attention at fixed length ``100`` while partitioning cleanly into:
      - ``g_bind [U, 87, d]`` (+ separate HALF1/HALF2 norms) -> Stage 1 Binding
      - ``g_rim [U, 13, d]`` + ``rim_pad [U, 13]`` -> Stage 5 TCR/KIR Recognition
      - ``z_g1 [U, d]``, ``z_g2 [U, d]`` -> compact chain summaries for groove geometry & loading
    """

    def __init__(
        self,
        d_model: int,
        binding_slots: tuple[tuple[str, str], ...],
        rim_slots: tuple[tuple[str, str], ...],
        *,
        n_layers: int = 2,
        n_heads: int = 8,
        d_ff: int = 512,
        dropout: float = 0.1,
        use_topology_embedding: bool = True,
    ) -> None:
        super().__init__()
        bind_norm, bind_idxs, _ = resolve_pan_grid_slots(binding_slots)
        rim_norm, rim_idxs, _ = resolve_pan_grid_slots(rim_slots)
        self.d_model = int(d_model)
        self.binding_slots: tuple[tuple[str, str], ...] = bind_norm
        self.rim_slots: tuple[tuple[str, str], ...] = rim_norm
        self.surface_slots: tuple[tuple[str, str], ...] = (*bind_norm, *rim_norm)
        self.surface_indices: tuple[int, ...] = (*bind_idxs, *rim_idxs)
        self.n_bind: int = len(bind_norm)
        self.n_rim: int = len(rim_norm)
        self.n_surface: int = len(self.surface_slots)
        h1_bind = sum(1 for h, _ in bind_norm if h == "HALF1")
        assert all(h == "HALF1" for h, _ in bind_norm[:h1_bind])
        assert all(h == "HALF2" for h, _ in bind_norm[h1_bind:])
        self.bind_half1_count: int = h1_bind

        chain_ids = torch.tensor(
            [0 if h == "HALF1" else 1 for h, _ in self.surface_slots], dtype=torch.long
        )
        role_ids = torch.tensor([0] * self.n_bind + [1] * self.n_rim, dtype=torch.long)
        self.register_buffer("slot_chain_ids", chain_ids, persistent=False)
        self.register_buffer("slot_role_ids", role_ids, persistent=False)

        self.aa_emb = nn.Embedding(IMGT_AA_VOCAB_SIZE, self.d_model)
        nn.init.normal_(self.aa_emb.weight, std=1.0 / math.sqrt(float(self.d_model)))
        self.aa_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.slot_emb = nn.Embedding(self.n_surface, self.d_model)
        nn.init.normal_(self.slot_emb.weight, std=0.2)
        self.chain_emb = nn.Embedding(2, self.d_model)
        nn.init.normal_(self.chain_emb.weight, std=0.15)
        self.role_emb = nn.Embedding(2, self.d_model)
        nn.init.normal_(self.role_emb.weight, std=0.1)
        self.ins_proj = nn.Linear(1, self.d_model, bias=False)
        nn.init.zeros_(self.ins_proj.weight)
        if use_topology_embedding:
            self.topo_emb: nn.Embedding | None = nn.Embedding(2, self.d_model)
            nn.init.normal_(self.topo_emb.weight, std=0.1)
        else:
            self.topo_emb = None

        self.in_norm = nn.LayerNorm(self.d_model)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=self.d_model,
                    nhead=int(n_heads),
                    dim_feedforward=int(d_ff),
                    dropout=float(dropout),
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(max(1, int(n_layers)))
            ]
        )
        self.out_norm = nn.LayerNorm(self.d_model)
        self.bind_h1_norm = nn.LayerNorm(self.d_model)
        self.bind_h2_norm = nn.LayerNorm(self.d_model)

    def forward_collated(
        self,
        aa_t: torch.Tensor,
        ins_t_raw: torch.Tensor,
        topo_ids: torch.Tensor | None,
        *,
        dtype: torch.dtype,
        top_drop_p: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Pure-tensor entry point for pre-aligned IMGT surface slots (zero CPU alignment!)."""
        device = aa_t.device
        ins_t = ins_t_raw.to(device=device, dtype=dtype).unsqueeze(-1)
        chain_buf = self.slot_chain_ids
        role_buf = self.slot_role_ids
        assert isinstance(chain_buf, torch.Tensor) and isinstance(role_buf, torch.Tensor)
        x = (
            self.aa_proj(self.aa_emb(aa_t).to(dtype=dtype))
            + self.slot_emb.weight.to(device=device, dtype=dtype).unsqueeze(0)
            + self.chain_emb(chain_buf.to(device=device)).to(dtype=dtype).unsqueeze(0)
            + self.role_emb(role_buf.to(device=device)).to(dtype=dtype).unsqueeze(0)
            + self.ins_proj(ins_t)
        )
        if self.topo_emb is not None and topo_ids is not None:
            valid_m = topo_ids >= 0
            if top_drop_p > 0.0:
                keep_m = torch.rand((topo_ids.size(0),), device=device) >= float(top_drop_p)
                valid_m = valid_m & keep_m
            safe_ids = topo_ids.clamp_min(0)
            top_v = self.topo_emb(safe_ids).to(dtype=dtype) * valid_m.to(dtype=dtype).unsqueeze(-1)
            x = x + top_v.unsqueeze(1)

        h = self.in_norm(x)
        for layer in self.layers:
            h = layer(h)
        h = self.out_norm(h)

        nb = self.n_bind
        h1_n = self.bind_half1_count
        g_bind_raw = h[:, :nb]
        g_bind = torch.cat(
            [self.bind_h1_norm(g_bind_raw[:, :h1_n]), self.bind_h2_norm(g_bind_raw[:, h1_n:])],
            dim=1,
        )
        g_bind_aa = aa_t[:, :nb]
        g_rim = h[:, nb:]
        rim_pad = aa_t[:, nb:] == 20

        m1 = (g_bind_aa[:, :h1_n] != 20).to(dtype=dtype).unsqueeze(-1)
        m2 = (g_bind_aa[:, h1_n:] != 20).to(dtype=dtype).unsqueeze(-1)
        z_g1 = (g_bind[:, :h1_n] * m1).sum(dim=1) / m1.sum(dim=1).clamp_min(1.0)
        z_g2 = (g_bind[:, h1_n:] * m2).sum(dim=1) / m2.sum(dim=1).clamp_min(1.0)
        return {
            "g_bind": g_bind,
            "g_bind_aa_ids": g_bind_aa,
            "g_rim": g_rim,
            "rim_pad": rim_pad,
            "z_g1": z_g1,
            "z_g2": z_g2,
        }

    def forward(
        self,
        unique_alleles: Sequence[tuple[str, str, bool | None]],
        *,
        device: torch.device,
        dtype: torch.dtype,
        top_drop_p: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Encode ``unique_alleles`` once into causally partitioned binding & rim states."""
        n_al = len(unique_alleles)
        n_s = self.n_surface
        aa_arr = np.empty((n_al, n_s), dtype=np.int64)
        ins_arr = np.empty((n_al, n_s), dtype=np.float32)
        for al_i, (g1, g2, _sc) in enumerate(unique_alleles):
            aa_i, _h1c, _h1q, _h2c, _h2q, ins_i = _align_groove_indices_arrays(
                g1, g2, self.surface_indices
            )
            aa_arr[al_i] = aa_i
            ins_arr[al_i] = ins_i

        aa_t = torch.from_numpy(aa_arr).to(device=device)
        ins_t = torch.from_numpy(ins_arr).to(device=device, dtype=dtype).unsqueeze(-1)
        chain_buf = self.slot_chain_ids
        role_buf = self.slot_role_ids
        assert isinstance(chain_buf, torch.Tensor) and isinstance(role_buf, torch.Tensor)
        x = (
            self.aa_proj(self.aa_emb(aa_t).to(dtype=dtype))
            + self.slot_emb.weight.to(device=device, dtype=dtype).unsqueeze(0)
            + self.chain_emb(chain_buf.to(device=device)).to(dtype=dtype).unsqueeze(0)
            + self.role_emb(role_buf.to(device=device)).to(dtype=dtype).unsqueeze(0)
            + self.ins_proj(ins_t)
        )
        if self.topo_emb is not None:
            top_w = self.topo_emb.weight.to(device=device, dtype=dtype)
            zero_d = torch.zeros((self.d_model,), device=device, dtype=dtype)
            top_vecs: list[torch.Tensor] = []
            any_top = False
            for _g1, _g2, same_chain in unique_alleles:
                if same_chain is not None and (
                    top_drop_p <= 0.0 or float(torch.rand((), device="cpu").item()) >= top_drop_p
                ):
                    top_vecs.append(top_w[1 if same_chain else 0])
                    any_top = True
                else:
                    top_vecs.append(zero_d)
            if any_top:
                x = x + torch.stack(top_vecs, dim=0).unsqueeze(1)

        h = self.in_norm(x)
        for layer in self.layers:
            h = layer(h)
        h = self.out_norm(h)

        nb = self.n_bind
        h1_n = self.bind_half1_count
        g_bind_raw = h[:, :nb]
        g_bind = torch.cat(
            [self.bind_h1_norm(g_bind_raw[:, :h1_n]), self.bind_h2_norm(g_bind_raw[:, h1_n:])],
            dim=1,
        )
        g_bind_aa = aa_t[:, :nb]
        g_rim = h[:, nb:]
        rim_pad = aa_t[:, nb:] == 20

        # Non-gap masked mean summaries for HALF1 (alpha1) and HALF2 (alpha2 / beta1)
        m1 = (g_bind_aa[:, :h1_n] != 20).to(dtype=dtype).unsqueeze(-1)
        m2 = (g_bind_aa[:, h1_n:] != 20).to(dtype=dtype).unsqueeze(-1)
        z_g1 = (g_bind[:, :h1_n] * m1).sum(dim=1) / m1.sum(dim=1).clamp_min(1.0)
        z_g2 = (g_bind[:, h1_n:] * m2).sum(dim=1) / m2.sum(dim=1).clamp_min(1.0)
        return {
            "g_bind": g_bind,
            "g_bind_aa_ids": g_bind_aa,
            "g_rim": g_rim,
            "rim_pad": rim_pad,
            "z_g1": z_g1,
            "z_g2": z_g2,
        }


class Q5RimEncoder(nn.Module):
    """Dedicated Q5 MHC TCR/KIR helix-rim encoder (exact ``groove_surface \\ binding_groove``).

    Reuses the single cached ``mhcseqs`` pan-class alignment per MHC to route the 13 upward/
    outward α1/α2/β1 helix-rim slots (Bw4 α79/82/83 + TCR clamp α65/71/72/155/158) strictly into
    Stage-5 recognition (NK/KIR/CD8/CD4 docking, population T-cell immunogenicity, and paired
    pMHC:TCR recognition) — keeping Stage-1 Q0 peptide binding free of rim memorization while
    giving Q5 exact, unblurred residue-level rim identity with zero extra user inputs.

    Both residual outputs (ordered slot-preserving ``rim_summary [U, d]`` and receptor-to-rim
    cross-attention ``attend_receptor [B, d]``) are zero-initialized so step-0 behavior matches
    ``q5_tcr_kir_rim=False`` identically while carrying full O(1) step-1 gradients.
    """

    def __init__(
        self,
        d_model: int,
        rim_slots: tuple[tuple[str, str], ...],
        *,
        n_heads: int = 8,
        dropout: float = 0.1,
        use_surface_states_only: bool = False,
    ) -> None:
        super().__init__()
        norm_slots, rim_indices, _ = resolve_pan_grid_slots(rim_slots)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads) if (self.d_model % int(n_heads) == 0) else 4
        self.d_head = self.d_model // self.n_heads
        self.rim_slots: tuple[tuple[str, str], ...] = norm_slots
        self.rim_indices: tuple[int, ...] = rim_indices
        self.n_rim: int = len(norm_slots)
        self.use_surface_states_only: bool = bool(use_surface_states_only)

        if self.use_surface_states_only:
            self.rim_aa_emb: nn.Embedding | None = None
            self.rim_aa_proj: nn.Linear | None = None
            self.rim_slot_emb: nn.Embedding | None = None
        else:
            self.rim_aa_emb = nn.Embedding(IMGT_AA_VOCAB_SIZE, self.d_model)
            nn.init.normal_(self.rim_aa_emb.weight, std=1.0 / math.sqrt(float(self.d_model)))
            self.rim_aa_proj = nn.Linear(self.d_model, self.d_model, bias=False)
            self.rim_slot_emb = nn.Embedding(self.n_rim, self.d_model)
            nn.init.normal_(self.rim_slot_emb.weight, std=0.2)
        self.rim_norm = nn.LayerNorm(self.d_model)

        # Ordered slot-preserving MHC rim summary (zero-init residual into z_mhc_q5)
        d_slot = max(16, self.d_model // 8)
        self.slot_compress = nn.Linear(self.d_model, d_slot, bias=False)
        self.summary_mlp = nn.Sequential(
            nn.LayerNorm(self.n_rim * d_slot),
            nn.Linear(self.n_rim * d_slot, self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_model, self.d_model),
        )
        summary_out = self.summary_mlp[-1]
        assert isinstance(summary_out, nn.Linear)
        nn.init.zeros_(summary_out.weight)
        nn.init.zeros_(summary_out.bias)

        # Receptor (NK/KIR/CD8/CD4 or TCR) -> 13-slot MHC rim cross-attention (zero-init residual)
        self.q_norm = nn.LayerNorm(self.d_model)
        self.kv_norm = nn.LayerNorm(self.d_model)
        self.to_q = nn.Linear(self.d_model, self.d_model, bias=False)
        self.to_k = nn.Linear(self.d_model, self.d_model, bias=False)
        self.to_v = nn.Linear(self.d_model, self.d_model, bias=False)
        self.attn_out = nn.Linear(self.d_model, self.d_model)
        nn.init.zeros_(self.attn_out.weight)
        nn.init.zeros_(self.attn_out.bias)

    def encode_from_surface_tokens(
        self,
        rim_states: torch.Tensor,
        rim_pad: torch.Tensor,
        *,
        detach_encoder: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build ``(rim_summary, rim_bank, rim_pad)`` directly from contextual surface tokens."""
        st = rim_states.detach() if detach_encoder else rim_states
        rim_bank = self.rim_norm(st)
        dt = rim_bank.dtype
        u = rim_bank.size(0)
        slot_valid = (~rim_pad).to(dtype=dt).unsqueeze(-1)
        flat = (self.slot_compress(rim_bank) * slot_valid).reshape(u, -1)
        rim_summary = self.summary_mlp(flat).to(dtype=dt)
        return rim_summary, rim_bank, rim_pad

    def encode_mhc_rim(
        self,
        unique_mhc_grooves: Sequence[tuple[str, str]],
        enc_states: Mapping[str, torch.Tensor],
        *,
        detach_encoder: bool = False,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(rim_summary [U, d], rim_bank [U, R, d], rim_pad [U, R])`` for unique MHCs."""
        assert (
            self.rim_aa_emb is not None
            and self.rim_aa_proj is not None
            and self.rim_slot_emb is not None
        )
        u = len(unique_mhc_grooves)
        r = self.n_rim
        d = self.d_model
        aa_arr = np.empty((u, r), dtype=np.int64)
        ctx_list: list[torch.Tensor] = []
        for ui, (g1, g2) in enumerate(unique_mhc_grooves):
            aa_i, h1_c, h1_q, h2_c, h2_q, _ins = _align_groove_indices_arrays(
                g1, g2, self.rim_indices
            )
            aa_arr[ui] = aa_i
            r_ctx = torch.zeros((r, d), device=device, dtype=dtype)
            if h1_c.size > 0 and g1 in enc_states:
                st1 = enc_states[g1].detach() if detach_encoder else enc_states[g1]
                r_ctx = r_ctx.index_copy(
                    0,
                    torch.from_numpy(h1_c).to(device=device),
                    st1.index_select(0, torch.from_numpy(h1_q).to(device=device)).to(dtype=dtype),
                )
            if h2_c.size > 0 and g2 in enc_states:
                st2 = enc_states[g2].detach() if detach_encoder else enc_states[g2]
                r_ctx = r_ctx.index_copy(
                    0,
                    torch.from_numpy(h2_c).to(device=device),
                    st2.index_select(0, torch.from_numpy(h2_q).to(device=device)).to(dtype=dtype),
                )
            ctx_list.append(r_ctx)
        ctx_bank = torch.stack(ctx_list, dim=0)  # (U, R, d)
        aa_t = torch.from_numpy(aa_arr).to(device=device)  # (U, R)
        slot_e = self.rim_slot_emb.weight.to(device=device, dtype=dtype).unsqueeze(0)
        aa_e = self.rim_aa_proj(self.rim_aa_emb(aa_t).to(dtype=dtype))
        rim_bank = self.rim_norm(ctx_bank + aa_e + slot_e)  # (U, R, d)
        rim_pad = aa_t == 20  # True where structural gap '-'

        slot_valid = (~rim_pad).to(dtype=dtype).unsqueeze(-1)  # (U, R, 1)
        flat = (self.slot_compress(rim_bank) * slot_valid).reshape(u, -1)
        rim_summary = self.summary_mlp(flat).to(dtype=dtype)  # (U, d), exact 0 at step 0
        return rim_summary, rim_bank, rim_pad

    def attend_receptor(
        self,
        q_rec: torch.Tensor,
        rim_bank: torch.Tensor,
        rim_pad: torch.Tensor,
    ) -> torch.Tensor:
        """Cross-attend receptor ``q_rec [B, d]`` over ``rim_bank [B, R, d]`` -> ``[B, d]``."""
        b, d = q_rec.shape
        r = rim_bank.size(1)
        h = self.n_heads
        dh = self.d_head
        dt = q_rec.dtype

        q = self.to_q(self.q_norm(q_rec)).view(b, h, dh)
        kv = self.kv_norm(rim_bank.to(dtype=dt))
        k = self.to_k(kv).view(b, r, h, dh)
        v = self.to_v(kv).view(b, r, h, dh)
        scores = torch.einsum("bhd,brhd->bhr", q.float(), k.float()) * (1.0 / math.sqrt(float(dh)))
        all_pad = rim_pad.all(dim=-1)  # (B,) guard against degenerate all-gap inputs
        safe_pad = torch.where(all_pad.unsqueeze(-1), torch.zeros_like(rim_pad), rim_pad)
        scores = scores.masked_fill(safe_pad.unsqueeze(1), -1e4)
        attn = F.softmax(scores, dim=-1).to(dtype=dt)
        ctx = torch.einsum("bhr,brhd->bhd", attn, v).reshape(b, d)
        out = self.attn_out(ctx)
        return out * (~all_pad).to(dtype=dt).unsqueeze(-1)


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
    q0_arch: str = "poly_grid"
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
            self.q0_arch
            not in (
                "sliding_softpocket",
                "sliding_softpocket_fixed",
                "sliding_bidirectional",
                "pairformer_monotone_dp",
                "pairformer_sinkhorn",
            )
            or self.groove_grid_mode not in VALID_V8_IMGT_GRID_MODES
        ):
            raise ValueError(
                "use_streamlined_groove_surface=True requires a sliding/pairformer q0_arch and "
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


class TeacherAssayHeads(nn.Module):
    """Strictly optional calibrated auxiliary readout adapters for external teacher distillation.

    Instantiated on ``PrestoV8`` ONLY when ``enable_teacher_heads=True`` (zero parameters and
    zero inference overhead for standalone ``Presto-V9-Pure`` checkpoints):
      - ``Q0`` binding affinity: zero-init bounded per-teacher allele offset added to
        ``canonical_kd`` (``±kd_offset_bound log10(nM)``).
      - ``Q0`` binding core/register: directly supervises native ``cand_log_probs`` (0 extra
        parameters!).
      - ``Q1`` processing/cleavage: strictly MHC-free ``readout(z_proc_cyto, e_teacher_proc)``.
      - ``Q4`` eluted presentation: positive-monotonic affine calibration on ``row_obs_mu``
        (Q4 MS observation, isolating external EL MS-bias from MS-free Q3 surface presentation!).
    """

    def __init__(
        self,
        d_model: int,
        teacher_names: Sequence[str] = VALID_TEACHER_NAMES,
        *,
        kd_offset_bound: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.teacher_names = tuple(dict.fromkeys(str(t) for t in teacher_names))
        self.kd_offset_bound = float(kd_offset_bound)
        kd_heads: dict[str, nn.Module] = {}
        el_scales: dict[str, nn.Parameter] = {}
        el_biases: dict[str, nn.Parameter] = {}
        proc_embs: dict[str, nn.Parameter] = {}
        proc_biases: dict[str, nn.Parameter] = {}
        for tname in self.teacher_names:
            out_lin = nn.Linear(32, 1)
            nn.init.zeros_(out_lin.weight)
            nn.init.zeros_(out_lin.bias)
            kd_heads[tname] = nn.Sequential(
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, 32),
                nn.GELU(),
                out_lin,
            )
            # softplus(0.5413) ≈ 1.0 -> identity slope at initialization
            el_scales[tname] = nn.Parameter(torch.tensor(0.54132485))
            el_biases[tname] = nn.Parameter(torch.tensor(0.0))
            proc_embs[tname] = nn.Parameter(torch.zeros(self.d_model))
            proc_biases[tname] = nn.Parameter(torch.tensor(0.0))
        self.kd_offset = nn.ModuleDict(kd_heads)
        self.el_scale_raw = nn.ParameterDict(el_scales)
        self.el_bias = nn.ParameterDict(el_biases)
        self.proc_emb = nn.ParameterDict(proc_embs)
        self.proc_bias = nn.ParameterDict(proc_biases)

    def predict_kd(
        self, teacher: str, canonical_kd: torch.Tensor, z_mhc: torch.Tensor
    ) -> torch.Tensor:
        if teacher not in self.kd_offset:
            return canonical_kd
        raw = self.kd_offset[teacher](z_mhc).squeeze(-1).to(dtype=canonical_kd.dtype)
        if self.kd_offset_bound > 0.0:
            return canonical_kd + self.kd_offset_bound * torch.tanh(raw)
        return canonical_kd + raw

    def predict_el_logit(self, teacher: str, row_obs_mu: torch.Tensor) -> torch.Tensor:
        if teacher not in self.el_scale_raw:
            return row_obs_mu
        scale = F.softplus(self.el_scale_raw[teacher]).to(
            device=row_obs_mu.device, dtype=row_obs_mu.dtype
        )
        bias = self.el_bias[teacher].to(device=row_obs_mu.device, dtype=row_obs_mu.dtype)
        return scale * row_obs_mu + bias

    def predict_proc_logit(
        self,
        teacher: str,
        z_proc: torch.Tensor,
        readout: HeteroscedasticAssayReadout,
        base_proc_emb: torch.Tensor,
    ) -> torch.Tensor:
        dev, dt = z_proc.device, z_proc.dtype
        e_t = base_proc_emb.to(device=dev, dtype=dt)
        if teacher in self.proc_emb:
            e_t = e_t + self.proc_emb[teacher].to(device=dev, dtype=dt)
        mu, _ = readout(z_proc, e_t.unsqueeze(0).expand(z_proc.size(0), -1))
        if teacher in self.proc_bias:
            mu = mu + self.proc_bias[teacher].to(device=dev, dtype=dt)
        return mu


def _extract_reg_info_cpu(q0_out: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Single bulk GPU->CPU transfer of binding-register posteriors for batched decoding."""
    if not isinstance(q0_out, Mapping):
        return None
    ri = q0_out.get("reg_info")
    pos_w_t = q0_out.get("pos_w")
    bfe_t = q0_out.get("boltzmann_fe")
    role_m_t = q0_out.get("role_marginals")
    pos_w_cpu = (
        pos_w_t.detach().float().cpu().tolist() if isinstance(pos_w_t, torch.Tensor) else None
    )
    bfe_cpu = bfe_t.detach().float().cpu().tolist() if isinstance(bfe_t, torch.Tensor) else None
    role_m_cpu = (
        role_m_t.detach().float().cpu().tolist() if isinstance(role_m_t, torch.Tensor) else None
    )
    if not isinstance(ri, Mapping):
        return {
            "by_pair": None,
            "pos_w": pos_w_cpu,
            "boltzmann_fe": bfe_cpu,
            "role_marginals": role_m_cpu,
        }
    pair_ids = ri["cand_pair_ids"].detach().cpu().tolist()
    starts = ri["cand_starts"].detach().cpu().tolist()
    lens = ri["cand_lens"].detach().cpu().tolist()
    probs = ri["cand_probs"].detach().float().cpu().tolist()
    energies = ri["cand_energies"].detach().float().cpu().tolist()
    ent_cpu = ri["reg_entropy"].detach().float().cpu().tolist()
    nent_cpu = ri["reg_norm_entropy"].detach().float().cpu().tolist()
    by_pair: dict[int, list[tuple[int, int, float, float]]] = {}
    for pi, st, ln, pr, en in zip(pair_ids, starts, lens, probs, energies, strict=True):
        by_pair.setdefault(int(pi), []).append((int(st), int(ln), float(pr), float(en)))
    return {
        "by_pair": by_pair,
        "reg_entropy": ent_cpu,
        "reg_norm_entropy": nent_cpu,
        "pos_w": pos_w_cpu,
        "boltzmann_fe": bfe_cpu,
        "role_marginals": role_m_cpu,
    }


def decode_binding_register(
    peptide: str,
    q0_out: Mapping[str, Any] | None,
    pair_idx: int,
    *,
    top_k: int = 5,
    cached_cpu: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Decode a human-readable, JSON-serializable binding register prediction for ``pair_idx``."""
    if not peptide:
        return None
    cpu = cached_cpu if cached_cpu is not None else _extract_reg_info_cpu(q0_out)
    if cpu is None:
        return None
    lp = len(peptide)
    pos_w_all = cpu.get("pos_w")
    pos_occ = (
        [round(float(x), 6) for x in pos_w_all[pair_idx][:lp]]
        if isinstance(pos_w_all, list) and pair_idx < len(pos_w_all)
        else []
    )
    bfe_all = cpu.get("boltzmann_fe")
    bfe_val = (
        float(bfe_all[pair_idx]) if isinstance(bfe_all, list) and pair_idx < len(bfe_all) else None
    )
    by_pair = cpu.get("by_pair")
    if isinstance(by_pair, dict) and pair_idx in by_pair and by_pair[pair_idx]:
        raw_cands = sorted(by_pair[pair_idx], key=lambda item: item[2], reverse=True)
        best_s, best_l, best_p, best_e = raw_cands[0]
        best_s = max(0, min(lp - 1, best_s))
        best_e_idx = max(best_s + 1, min(lp, best_s + best_l))
        cands_out = []
        for s0, ln, pr, en in raw_cands[: max(1, int(top_k))]:
            cs0 = max(0, min(lp - 1, s0))
            cs1 = max(cs0 + 1, min(lp, cs0 + ln))
            cands_out.append(
                {
                    "core": peptide[cs0:cs1],
                    "start": cs0,
                    "end": cs1,
                    "len": cs1 - cs0,
                    "prob": round(float(pr), 6),
                    "energy": round(float(en), 6),
                }
            )
        ent_all = cpu.get("reg_entropy")
        nent_all = cpu.get("reg_norm_entropy")
        role_m_all = cpu.get("role_marginals")
        out_reg: dict[str, Any] = {
            "core": peptide[best_s:best_e_idx],
            "core_start": best_s,
            "core_end": best_e_idx,
            "core_len": best_e_idx - best_s,
            "core_prob": round(float(best_p), 6),
            "core_energy": round(float(best_e), 6),
            "boltzmann_fe": round(bfe_val, 6) if bfe_val is not None else None,
            "register_entropy": (
                round(float(ent_all[pair_idx]), 6)
                if isinstance(ent_all, list) and pair_idx < len(ent_all)
                else None
            ),
            "register_norm_entropy": (
                round(float(nent_all[pair_idx]), 6)
                if isinstance(nent_all, list) and pair_idx < len(nent_all)
                else None
            ),
            "n_flank": peptide[:best_s],
            "c_flank": peptide[best_e_idx:],
            "pos_occupancy": pos_occ,
            "candidates": cands_out,
        }
        if isinstance(role_m_all, list) and pair_idx < len(role_m_all):
            rm_p = role_m_all[pair_idx][:lp]
            out_reg["role_marginals"] = {
                rname: [round(float(row[ri]), 5) for row in rm_p]
                for ri, rname in enumerate(BINDING_ROLE_NAMES)
            }
            out_reg["top_roles"] = [
                BINDING_ROLE_NAMES[max(range(len(BINDING_ROLE_NAMES)), key=lambda ri: row[ri])]
                for row in rm_p
            ]
        return out_reg
    # Graceful fallback for non-register Q0 architectures (pos_w sliding 9-mer sum)
    if not pos_occ:
        return None
    clen = min(9, lp)
    best_s = max(range(lp - clen + 1), key=lambda s: sum(pos_occ[s : s + clen]))
    best_e_idx = best_s + clen
    mass = sum(pos_occ[best_s:best_e_idx])
    return {
        "core": peptide[best_s:best_e_idx],
        "core_start": best_s,
        "core_end": best_e_idx,
        "core_len": clen,
        "core_prob": round(float(mass), 6),
        "core_energy": None,
        "boltzmann_fe": round(bfe_val, 6) if bfe_val is not None else None,
        "register_entropy": None,
        "register_norm_entropy": None,
        "n_flank": peptide[:best_s],
        "c_flank": peptide[best_e_idx:],
        "pos_occupancy": pos_occ,
        "candidates": [
            {
                "core": peptide[best_s:best_e_idx],
                "start": best_s,
                "end": best_e_idx,
                "len": clen,
                "prob": round(float(mass), 6),
                "energy": None,
            }
        ],
    }


class InteractionNode(nn.Module):
    """Configurable deep-learning interaction node combining ``m >= 2`` latent vectors.

    Modes:
      - ``concat_ffn``: ``LN(FFN(cat(z_1, ..., z_m)))``
      - ``add_proj``: ``s = sum_i W_i(z_i); LN(s + FFN(LN(s)))``
      - ``hadamard_proj``: ``p = prod_i W_i(z_i); LN(p + FFN(LN(p)))``
      - ``gated_add_hadamard`` (SwiGLU / DCN-v2 hybrid):
        ``p_i = W_i(z_i); h = LN(sum_i p_i + W_m(sum_{i<j} SiLU(p_i) * p_j)); LN(h + FFN(h))``
    """

    def __init__(
        self,
        in_dims: Sequence[int],
        out_dim: int,
        *,
        mode: str = "gated_add_hadamard",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if len(in_dims) < 2:
            raise ValueError("InteractionNode requires at least 2 input latents")
        if mode not in VALID_INTERACTION_MODES:
            raise ValueError(f"Unsupported interaction mode: {mode!r}")
        self.in_dims = tuple(int(x) for x in in_dims)
        self.out_dim = int(out_dim)
        self.mode = str(mode)

        d = self.out_dim
        self.in_norms = nn.ModuleList([nn.LayerNorm(dim) for dim in self.in_dims])

        if self.mode == "concat_ffn":
            tot_in = sum(self.in_dims)
            self.concat_mlp = nn.Sequential(
                nn.Linear(tot_in, 2 * d),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(2 * d, d),
            )
            self.out_norm = nn.LayerNorm(d)
        else:
            self.projs = nn.ModuleList([nn.Linear(dim, d) for dim in self.in_dims])
            if self.mode == "gated_add_hadamard":
                self.mult_proj = nn.Linear(d, d)
                nn.init.normal_(self.mult_proj.weight, std=0.02)
                nn.init.zeros_(self.mult_proj.bias)
            self.mid_norm = nn.LayerNorm(d)
            self.ffn = nn.Sequential(
                nn.Linear(d, 2 * d),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(2 * d, d),
                nn.Dropout(dropout),
            )
            self.out_norm = nn.LayerNorm(d)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        if len(inputs) != len(self.in_dims):
            raise ValueError(f"Expected {len(self.in_dims)} inputs, got {len(inputs)}")
        normed = [ln(x) for ln, x in zip(self.in_norms, inputs, strict=True)]
        if self.mode == "concat_ffn":
            return self.out_norm(self.concat_mlp(torch.cat(normed, dim=-1)))

        projs = [proj(x) for proj, x in zip(self.projs, normed, strict=True)]
        if self.mode == "add_proj":
            h = torch.stack(projs, dim=0).sum(dim=0)
        elif self.mode == "hadamard_proj":
            h = projs[0]
            for p in projs[1:]:
                h = h * p
        else:
            add_term = torch.stack(projs, dim=0).sum(dim=0)
            pair_terms: list[torch.Tensor] = []
            for i in range(len(projs)):
                for j in range(i + 1, len(projs)):
                    pair_terms.append(F.silu(projs[i]) * projs[j])
            pair_sum = torch.stack(pair_terms, dim=0).sum(dim=0) * (
                1.0 / math.sqrt(float(len(pair_terms)))
            )
            h = add_term + self.mult_proj(pair_sum)

        h = self.mid_norm(h)
        return self.out_norm(h + self.ffn(h))


def _hard_deadzone_open_gate(c_open: torch.Tensor) -> torch.Tensor:
    """Smooth ramp ``[0.15, 0.85] -> [0.0, 1.0]`` with exact 0/1 deadzones.

    Prevents scale-invariant Adam/AdamW from turning tiny ``~0.001`` softmax-tail
    gradients on closed Class I grooves into full ``±lr`` updates on open-groove Class II
    context, endosomal-processing, and stability modules (and vice versa), while remaining
    100% sequence-derived and smooth across the intermediate transition zone.
    """
    return torch.clamp((c_open - 0.15) * (1.0 / 0.70), 0.0, 1.0)


class ZeroAtWTContextModulator(nn.Module):
    """Smooth exact-zero-at-WT biological context modulation ``(z_base, z_ctx) -> z_out``."""

    def __init__(self, d_model: int, d_ctx: int, *, rank: int = 32) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_ctx = int(d_ctx)
        self.scale = nn.Linear(self.d_ctx, self.d_model, bias=False)
        self.shift = nn.Linear(self.d_ctx, self.d_model, bias=False)
        self.ctx_u = nn.Linear(self.d_ctx, rank, bias=False)
        self.base_v = nn.Linear(self.d_model, rank, bias=False)
        self.bilin_out = nn.Linear(rank, self.d_model, bias=False)
        # Small non-zero weights with bias=False preserve EXACT 0.0 delta at WT (z_ctx == 0)
        # while giving non-zero Jacobian d(out)/d(z_ctx) and d(out)/d(z_base) from Step 1!
        for mod in (self.scale, self.shift, self.ctx_u):
            nn.init.normal_(mod.weight, std=0.02)

    def forward(
        self,
        z_base: torch.Tensor,
        z_ctx: torch.Tensor,
        ctx_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        gamma = 0.5 * torch.tanh(self.scale(z_ctx))
        beta = self.shift(z_ctx)
        u_ctx = self.ctx_u(z_ctx)
        if ctx_idx is not None:
            gamma = gamma.index_select(0, ctx_idx)
            beta = beta.index_select(0, ctx_idx)
            u_ctx = u_ctx.index_select(0, ctx_idx)
        bilin = self.bilin_out(u_ctx * torch.tanh(self.base_v(z_base)))
        return z_base * (1.0 + gamma) + beta + bilin


class ContinuousAssayModulator(nn.Module):
    """Exact-zero-at-canonical continuous physical modulator (pH, temp, time, salt, conc).

    Maps normalized deviations ``dx`` (where canonical physiological defaults and missing
    fields both equal ``0.0``) through a bias-free linear + tanh nonlinear basis:
        ``phi(dx) = W_lin(dx) + W_out(tanh(W_hid(dx)))``
    Because every linear layer has ``bias=False`` and ``tanh(0) == 0``, omitting any
    modulator or passing canonical values (``pH=7.4``, ``T=37C``, ``150 mM`` salt, etc.)
    produces an **exact 0.0** modulation vector while still modeling non-monotonic biology
    (e.g. endosomal pH 5.5 optima or high-temperature unfolding).
    """

    # 5 canonical physical axes: [delta_pH, delta_T_C, delta_log_t, delta_log_salt, delta_log_conc]
    N_AXES: int = 5

    def __init__(self, d_model: int, *, hidden: int = 32) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.w_lin = nn.Linear(self.N_AXES, self.d_model, bias=False)
        self.w_hid = nn.Linear(self.N_AXES, hidden, bias=False)
        self.w_out = nn.Linear(hidden, self.d_model, bias=False)
        # Zero-init outputs so 0-row physical axes (time/salt/conc) NEVER inject random OOD noise!
        nn.init.zeros_(self.w_lin.weight)
        nn.init.normal_(self.w_hid.weight, std=0.2)
        nn.init.zeros_(self.w_out.weight)

    @staticmethod
    def extract_temperature_c(ctx: Any) -> float | None:
        """Extract numeric assay/sample temperature in Celsius, or ``None`` if absent."""
        if ctx is None:
            return None
        vals: dict[str, float] = {}
        units: dict[str, str] = {}
        for d_name, u_name in (
            ("preparation", "preparation_units"),
            ("acquisition", "acquisition_units"),
            ("observation", "observation_units"),
        ):
            d_map = getattr(ctx, d_name, None) or {}
            u_map = getattr(ctx, u_name, None) or {}
            for k, v in d_map.items():
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    kl = str(k).strip().lower()
                    vals[kl] = float(v)
                    if k in u_map and u_map[k]:
                        units[kl] = str(u_map[k]).strip().lower()
        for tk in (
            "thermal_temp_c",
            "melt_temp_c",
            "temperature_c",
            "temp_c",
            "temperature",
            "temp",
            "assay_temp",
        ):
            if tk in vals:
                tv = vals[tk]
                tu = units.get(tk, "")
                if tu in ("k", "kelvin") or tv > 150.0:
                    tv = tv - 273.15
                return float(tv)
        return None

    @staticmethod
    def extract_normalized_vector(
        ctx: Any, *, strip_temperature: bool = False
    ) -> tuple[float, float, float, float, float]:
        """Extract canonical-zero normalized ``(dpH, dT, dlog_t, dlog_salt, dlog_conc)``."""
        if ctx is None:
            return (0.0, 0.0, 0.0, 0.0, 0.0)
        vals: dict[str, float] = {}
        units: dict[str, str] = {}
        for d_name, u_name in (
            ("preparation", "preparation_units"),
            ("acquisition", "acquisition_units"),
            ("observation", "observation_units"),
        ):
            d_map = getattr(ctx, d_name, None) or {}
            u_map = getattr(ctx, u_name, None) or {}
            for k, v in d_map.items():
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    kl = str(k).strip().lower()
                    vals[kl] = float(v)
                    if k in u_map and u_map[k]:
                        units[kl] = str(u_map[k]).strip().lower()

        if not vals:
            return (0.0, 0.0, 0.0, 0.0, 0.0)

        # 1. pH: neutral physiological 7.4 -> 0.0
        d_ph = 0.0
        for pk in ("ph", "buffer_ph", "assay_ph"):
            if pk in vals:
                d_ph = max(-4.0, min(4.0, (vals[pk] - 7.4) / 1.5))
                break

        # 2. Temperature: physiological 37 C -> 0.0 (converts Kelvin if > 150 or unit == 'k')
        d_temp = 0.0
        if not strip_temperature:
            for tk in (
                "thermal_temp_c",
                "melt_temp_c",
                "temperature_c",
                "temp_c",
                "temperature",
                "temp",
                "assay_temp",
            ):
                if tk in vals:
                    tv = vals[tk]
                    tu = units.get(tk, "")
                    if tu in ("k", "kelvin") or tv > 150.0:
                        tv = tv - 273.15
                    d_temp = max(-4.0, min(4.0, (tv - 37.0) / 10.0))
                    break

        # 3. Incubation / assay time: canonical 1.0 h -> 0.0 (explicit 0.0 -> 1e-3 h = -3.0)
        d_time = 0.0
        for dk in (
            "incubation_time",
            "incubation_time_min",
            "time",
            "duration",
            "duration_hours",
            "assay_time",
        ):
            if dk in vals and vals[dk] >= 0.0:
                t_hr = vals[dk]
                tu = units.get(dk, "")
                if tu in ("min", "mins", "minute", "minutes") or (
                    not tu and dk == "incubation_time_min"
                ):
                    t_hr = t_hr / 60.0
                elif tu in ("s", "sec", "secs", "second", "seconds"):
                    t_hr = t_hr / 3600.0
                elif tu in ("d", "day", "days"):
                    t_hr = t_hr * 24.0
                d_time = max(-4.0, min(4.0, math.log10(max(t_hr, 1e-3))))
                break

        # 4. Ionic strength / salt: physiological 150 mM -> 0.0
        d_salt = 0.0
        for sk in ("ionic_strength", "salt", "nacl", "salt_mm"):
            if sk in vals and vals[sk] > 0.0:
                s_mm = vals[sk]
                if units.get(sk, "") in ("m", "mol/l"):
                    s_mm = s_mm * 1000.0
                d_salt = max(-3.0, min(3.0, math.log10(max(s_mm, 1.0) / 150.0)))
                break

        # 5. Peptide / competitor concentration: canonical 1.0 uM -> 0.0
        d_conc = 0.0
        for ck in ("concentration", "peptide_conc", "competitor_conc", "conc_um"):
            if ck in vals and vals[ck] > 0.0:
                c_um = vals[ck]
                cu = units.get(ck, "")
                if cu in ("nm", "nanomolar"):
                    c_um = c_um / 1000.0
                elif cu in ("mm", "millimolar"):
                    c_um = c_um * 1000.0
                d_conc = max(-4.0, min(4.0, math.log10(max(c_um, 1e-4))))
                break

        return (d_ph, d_temp, d_time, d_salt, d_conc)

    def forward_context(
        self, ctx: Any, *, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        vec = self.extract_normalized_vector(ctx)
        if vec == (0.0, 0.0, 0.0, 0.0, 0.0):
            return torch.zeros((self.d_model,), device=device, dtype=dtype)
        x = torch.tensor(vec, device=device, dtype=dtype)
        return (self.w_lin(x) + self.w_out(torch.tanh(self.w_hid(x)))).to(dtype=dtype)

    def forward_tensor(self, x: torch.Tensor) -> torch.Tensor:
        """Pure-tensor continuous assay modulation on pre-extracted ``(K, 5)`` features."""
        return self.w_lin(x) + self.w_out(torch.tanh(self.w_hid(x)))

    def forward_contexts(
        self,
        ctxs: Sequence[Any],
        *,
        device: torch.device,
        dtype: torch.dtype,
        strip_temperature: bool = False,
        strip_temperature_mask: Sequence[bool] | None = None,
    ) -> torch.Tensor:
        """Vectorized continuous assay modulation across a batch (0 GPU ops when all canonical)."""
        n = len(ctxs)
        out = torch.zeros((n, self.d_model), device=device, dtype=dtype)
        if n == 0:
            return out
        nz_idx: list[int] = []
        nz_vecs: list[tuple[float, float, float, float, float]] = []
        for i, c in enumerate(ctxs):
            st_i = (
                bool(strip_temperature_mask[i])
                if strip_temperature_mask is not None
                else bool(strip_temperature)
            )
            v = self.extract_normalized_vector(c, strip_temperature=st_i)
            if v != (0.0, 0.0, 0.0, 0.0, 0.0):
                nz_idx.append(i)
                nz_vecs.append(v)
        if not nz_idx:
            return out
        x = torch.tensor(nz_vecs, device=device, dtype=dtype)
        h = (self.w_lin(x) + self.w_out(torch.tanh(self.w_hid(x)))).to(dtype=dtype)
        return out.index_copy(0, torch.tensor(nz_idx, dtype=torch.long, device=device), h)


_TCELL_PROTOCOL_VOCAB: dict[str, tuple[str, ...]] = {
    "culture_protocol": (
        "direct_ex_vivo",
        "in_vitro_restimulated",
        "in_vitro_primed",
        "clone_or_hybridoma",
    ),
    "in_vivo_exposure": (
        "healthy_naive",
        "infection",
        "vaccination",
        "cancer",
        "autoimmunity",
        "allergy_or_transplant",
    ),
    "apc_context": (
        "none_multimer",
        "t2_tap_deficient",
        "modc",
        "pbmc",
        "b_lcl",
        "monoallelic_line",
        "tumor_target",
    ),
}
_TCELL_PROTOCOL_ALIASES: dict[tuple[str, str], str] = {
    ("culture_protocol", "ex_vivo"): "direct_ex_vivo",
    ("culture_protocol", "short_term_expanded"): "in_vitro_restimulated",
    ("culture_protocol", "long_term_expanded"): "in_vitro_restimulated",
    ("culture_protocol", "in_vitro"): "in_vitro_primed",
    ("in_vivo_exposure", "naive"): "healthy_naive",
    ("in_vivo_exposure", "infected"): "infection",
    ("in_vivo_exposure", "vaccinated"): "vaccination",
    ("in_vivo_exposure", "tumor"): "cancer",
    ("in_vivo_exposure", "autoimmune"): "autoimmunity",
    ("apc_context", "autologous_pbmc"): "pbmc",
    ("apc_context", "dendritic_cell"): "modc",
    ("apc_context", "artificial_apc"): "monoallelic_line",
    ("apc_context", "tumor_cell"): "tumor_target",
}


_AA_MONO_MASS: dict[str, float] = {
    "G": 57.021464,
    "A": 71.037114,
    "S": 87.032028,
    "P": 97.052764,
    "V": 99.068414,
    "T": 101.047679,
    "C": 103.009185,
    "I": 113.084064,
    "L": 113.084064,
    "N": 114.042927,
    "D": 115.026943,
    "Q": 128.058578,
    "K": 128.094963,
    "E": 129.042593,
    "M": 131.040485,
    "H": 137.058912,
    "F": 147.068414,
    "R": 156.101111,
    "Y": 163.063329,
    "W": 186.079313,
}


def _peptide_im_physics_features(peptide: str, charge: int | None) -> tuple[float, ...]:
    """Analytical monoisotopic mass + Mason-Schamp ``M^(2/3)/z`` features (zero run_id!)."""
    seq = peptide.upper()
    mass = 18.010565 + sum(_AA_MONO_MASS.get(aa, 111.1) for aa in seq)
    m_kda = mass / 1000.0
    m23 = m_kda ** (2.0 / 3.0)
    n_cys = float(seq.count("C")) / 4.0
    n_pro = float(seq.count("P")) / 4.0
    n_bas = float(seq.count("K") + seq.count("R") + seq.count("H")) / 4.0
    l_sc = float(len(seq)) / 15.0
    if charge is not None and charge >= 1:
        z = float(charge)
        mz_kda = (mass + z * 1.007276) / (1000.0 * z)
        return (
            m_kda,
            math.log(max(m_kda, 0.1)),
            m23,
            l_sc,
            n_cys,
            n_pro,
            n_bas,
            1.0,
            z / 3.0,
            1.0 / z,
            m23 / z,
            mz_kda,
        )
    return (
        m_kda,
        math.log(max(m_kda, 0.1)),
        m23,
        l_sc,
        n_cys,
        n_pro,
        n_bas,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )


class _PhysicalIonMobilityHead(nn.Module):
    """Zero-run-ID physical ``1/K0`` ion-mobility head: Mason-Schamp baseline + charge-FiLM MLP."""

    N_FEATS = 12

    def __init__(self, d_model: int, *, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.z_norm = nn.LayerNorm(self.d_model)
        self.phys_lin = nn.Linear(self.N_FEATS, 1)
        with torch.no_grad():
            nn.init.zeros_(self.phys_lin.weight)
            # Initialize near Mason-Schamp curve: 1/K0 ≈ 0.50 + 0.65 * (M_kDa^(2/3) / z)
            self.phys_lin.weight[0, 10] = 0.65
            self.phys_lin.weight[0, 2] = 0.25
            self.phys_lin.bias.fill_(0.50)
        self.film_gamma = nn.Linear(self.N_FEATS, self.d_model)
        self.film_beta = nn.Linear(self.N_FEATS, self.d_model)
        nn.init.zeros_(self.film_gamma.weight)
        nn.init.zeros_(self.film_gamma.bias)
        nn.init.zeros_(self.film_beta.weight)
        nn.init.zeros_(self.film_beta.bias)
        self.h_norm = nn.LayerNorm(self.d_model)
        out_lin = nn.Linear(self.d_model, 1)
        nn.init.zeros_(out_lin.weight)
        nn.init.zeros_(out_lin.bias)
        self.delta_mlp = nn.Sequential(
            nn.Linear(self.d_model + self.N_FEATS, self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            out_lin,
        )
        self.mod_lin = nn.Linear(self.d_model, 1, bias=False)
        nn.init.zeros_(self.mod_lin.weight)
        self.lv_lin = nn.Linear(self.d_model, 1)
        nn.init.zeros_(self.lv_lin.weight)
        nn.init.zeros_(self.lv_lin.bias)

    def forward(
        self,
        z_ms: torch.Tensor,
        phi: torch.Tensor,
        e_ms_mod: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        zn = self.z_norm(z_ms)
        h = self.h_norm(zn * (1.0 + torch.tanh(self.film_gamma(phi))) + self.film_beta(phi))
        base = self.phys_lin(phi).squeeze(-1)
        delta_seq = self.delta_mlp(torch.cat([h, phi], dim=-1)).squeeze(-1)
        delta_mod = 0.25 * torch.tanh(self.mod_lin(e_ms_mod).squeeze(-1))
        mu = base + delta_seq + delta_mod
        lv = 2.0 * torch.tanh(self.lv_lin(h).squeeze(-1) / 2.0)
        return mu, lv


class OutputTypeEmbedder(nn.Module):
    """Physically factored terminal output-type & assay-modulator embeddings (ZERO hashing!).

    Produces ``e_out + e_assay + e_phys`` added ONLY at ``HeteroscedasticAssayReadout``.
    Exact ``0.0`` delta for unknown/canonical physical toggles and omitted continuous
    modulators (``pH=7.4``, ``T=37C``, canonical time/salt/conc).
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.type_emb = nn.Embedding(len(_CANONICAL_OUTPUT_TYPES), self.d_model)
        nn.init.normal_(self.type_emb.weight, std=0.5)
        self.type_prior_bias = nn.Parameter(
            torch.tensor(
                [_CANONICAL_PRIOR_BIAS.get(k, 0.0) for k in _CANONICAL_OUTPUT_TYPES],
                dtype=torch.float32,
            )
        )
        # Zero-init endpoint deltas for affinity endpoints sharing physical log10 K_d
        self.aff_ep_delta = nn.ParameterDict(
            {ep: nn.Parameter(torch.zeros(self.d_model)) for ep in _AFFINITY_ENDPOINT_DELTAS}
        )

        # Physical binding/stability assay-method axes (zero-init -> exact 0 at canonical!)
        self.assay_axis_emb = nn.ParameterDict(
            {
                f"{axis}__{val}": nn.Parameter(torch.zeros(self.d_model))
                for axis, vals in ASSAY_AXES.items()
                for val in vals
                if val != "unknown"
            }
        )
        # Low-rank orthogonal MS measurement axes (10 axes, d_ms=32 -> d_model; exact 0 at unknown!)
        self.ms_axis_rank = min(32, self.d_model)
        self.ms_axis_emb = nn.ParameterDict(
            {
                f"{axis}__{val}": nn.Parameter(torch.zeros(self.ms_axis_rank))
                for axis in MS_ASSAY_AXES
                for val in MS_ASSAY_VOCAB[axis]
                if val != "unknown"
            }
        )
        self.ms_axis_proj = nn.Linear(self.ms_axis_rank, self.d_model, bias=False)
        nn.init.normal_(self.ms_axis_proj.weight, std=1.0 / math.sqrt(self.ms_axis_rank))
        # Optional T-cell protocol axes (strictly Q5 readout, exact 0 when omitted!)
        self.tcell_proto_emb = nn.ParameterDict(
            {
                f"{axis}__{val}": nn.Parameter(torch.zeros(self.d_model))
                for axis, vals in _TCELL_PROTOCOL_VOCAB.items()
                for val in vals
            }
        )
        # Continuous physical assay modulators (pH, temp, time, salt, conc -> exact 0 at canonical!)
        self.continuous_mod = ContinuousAssayModulator(self.d_model)
        # Continuous physical precursor-charge modulator for Q4 MS (exact 0 when charge omitted!)
        chg_out = nn.Linear(32, self.d_model, bias=False)
        nn.init.zeros_(chg_out.weight)
        self.charge_mod = nn.Sequential(
            nn.Linear(4, 32, bias=False),
            nn.SiLU(),
            chg_out,
        )
        # Physical delivery toggle (endogenous vs exogenous/preformed)
        self.exogenous_emb = nn.Parameter(torch.zeros(self.d_model))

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
        # Backward-compatible upgrade for checkpoints trained with fewer canonical output types
        # (e.g. Wave A-D checkpoints with 30 output types -> 34 with boundary/TAP/endog heads).
        k_emb = f"{prefix}type_emb.weight"
        if k_emb in state_dict:
            old_w = state_dict[k_emb]
            cur_n = self.type_emb.weight.size(0)
            if old_w.ndim == 2 and old_w.size(0) < cur_n and old_w.size(1) == self.d_model:
                padded = (
                    self.type_emb.weight.detach().to(device=old_w.device, dtype=old_w.dtype).clone()
                )
                padded[: old_w.size(0)] = old_w
                state_dict[k_emb] = padded
        k_bias = f"{prefix}type_prior_bias"
        if k_bias in state_dict:
            old_b = state_dict[k_bias]
            cur_n = self.type_prior_bias.size(0)
            if old_b.ndim == 1 and old_b.size(0) < cur_n:
                padded_b = (
                    self.type_prior_bias.detach().to(device=old_b.device, dtype=old_b.dtype).clone()
                )
                padded_b[: old_b.size(0)] = old_b
                state_dict[k_bias] = padded_b
        # Backward-compatible zero-fill for newly added binding/stability assay axes
        # (e.g. preparation__yeast_display, detector__fluorescence_or_luminescence -> exact 0.0!).
        for ax_k, ax_p in self.assay_axis_emb.items():
            full_ax_k = f"{prefix}assay_axis_emb.{ax_k}"
            if full_ax_k not in state_dict:
                state_dict[full_ax_k] = torch.zeros_like(ax_p)
        # Backward-compatible zero-fill for newly added MS assay axes/values
        # (e.g. alkylation_state__mixed, reduction_reagent__*, alkylation_timing__* -> exact 0.0!).
        for ms_k, ms_p in self.ms_axis_emb.items():
            full_k = f"{prefix}ms_axis_emb.{ms_k}"
            if full_k not in state_dict:
                state_dict[full_k] = torch.zeros_like(ms_p)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def embed_canonical(
        self, output_type: str, *, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        if output_type in self.aff_ep_delta or output_type == "affinity_mixed":
            return self.type_emb.weight[_OUT_TYPE_TO_IDX["dissociation_constant"]].to(
                device=device, dtype=dtype
            )
        idx = _OUT_TYPE_TO_IDX.get(output_type, 0)
        return self.type_emb.weight[idx].to(device=device, dtype=dtype)

    def prior_bias(
        self, output_type: str, *, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        if output_type in self.aff_ep_delta or output_type == "affinity_mixed":
            idx = _OUT_TYPE_TO_IDX["dissociation_constant"]
        else:
            idx = _OUT_TYPE_TO_IDX.get(output_type, 0)
        return self.type_prior_bias[idx].to(device=device, dtype=dtype)

    def embed_endpoint_delta(
        self, output_type: str, *, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        if output_type in self.aff_ep_delta:
            return self.aff_ep_delta[output_type].to(device=device, dtype=dtype)
        return torch.zeros((self.d_model,), device=device, dtype=dtype)

    def embed_assay_method(
        self,
        assay_method: Any,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        out = torch.zeros((self.d_model,), device=device, dtype=dtype)
        if assay_method is None:
            return out
        for axis in ("preparation", "mechanism", "detector"):
            val = getattr(assay_method, axis, None)
            if val and val != "unknown":
                k = f"{axis}__{val}"
                if k in self.assay_axis_emb:
                    out = out + self.assay_axis_emb[k].to(device=device, dtype=dtype)
        return out

    def embed_ms_assay(
        self,
        ms_assay: Mapping[str, str] | None,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        canon = canonicalize_ms_assay_context(ms_assay)
        if not canon:
            return torch.zeros((self.d_model,), device=device, dtype=dtype)
        raw = torch.zeros((self.ms_axis_rank,), device=device, dtype=dtype)
        any_hit = False
        for axis, val in canon.items():
            k = f"{axis}__{val}"
            if k in self.ms_axis_emb:
                raw = raw + self.ms_axis_emb[k].to(device=device, dtype=dtype)
                any_hit = True
        if not any_hit:
            return torch.zeros((self.d_model,), device=device, dtype=dtype)
        return F.linear(raw, self.ms_axis_proj.weight.to(device=device, dtype=dtype))

    def embed_tcell_protocol(
        self,
        ctx: Any,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        out = torch.zeros((self.d_model,), device=device, dtype=dtype)
        if ctx is None:
            return out
        for axis in _TCELL_PROTOCOL_VOCAB:
            val = getattr(ctx, axis, None)
            if val:
                v_norm = str(val).strip().lower()
                v_canon = _TCELL_PROTOCOL_ALIASES.get((axis, v_norm), v_norm)
                k = f"{axis}__{v_canon}"
                if k in self.tcell_proto_emb:
                    out = out + self.tcell_proto_emb[k].to(device=device, dtype=dtype)
        return out

    def embed_continuous(
        self,
        ctx: Any,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return self.continuous_mod.forward_context(ctx, device=device, dtype=dtype)

    def embed_precursor_charge(
        self,
        charge: int | None,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Continuous physical charge encoding ``[z/3, 1/z, log(z), 1]`` (exact 0 when unknown)."""
        if charge is None or charge < 1:
            return torch.zeros((self.d_model,), device=device, dtype=dtype)
        z = float(charge)
        vec = torch.tensor([z / 3.0, 1.0 / z, math.log(z), 1.0], device=device, dtype=dtype)
        return self.charge_mod(vec).to(dtype=dtype)

    def embed_assay_methods_batch(
        self,
        assay_methods: Sequence[Any],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Vectorized deduplicated assay-method embedding across a batch."""
        n = len(assay_methods)
        if n == 0:
            return torch.zeros((0, self.d_model), device=device, dtype=dtype)
        key_to_i: dict[tuple[str | None, str | None, str | None], int] = {}
        uniq_vecs: list[torch.Tensor] = []
        row_ids: list[int] = []
        for am in assay_methods:
            if am is None:
                key: tuple[str | None, str | None, str | None] = (None, None, None)
            else:
                key = (
                    getattr(am, "preparation", None),
                    getattr(am, "mechanism", None),
                    getattr(am, "detector", None),
                )
            ki = key_to_i.get(key)
            if ki is None:
                ki = len(uniq_vecs)
                key_to_i[key] = ki
                uniq_vecs.append(self.embed_assay_method(am, device=device, dtype=dtype))
            row_ids.append(ki)
        table = torch.stack(uniq_vecs, dim=0)
        return table.index_select(0, torch.tensor(row_ids, dtype=torch.long, device=device))

    def embed_ms_assays_collated(
        self,
        uniq_keys: Sequence[tuple[tuple[str, str], ...]],
        row_ids: torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Pure-tensor MS-assay embedding from pre-canonicalized unique keys and row IDs."""
        n = int(row_ids.size(0))
        if n == 0 or (len(uniq_keys) == 1 and not uniq_keys[0]):
            return torch.zeros((n, self.d_model), device=device, dtype=dtype)
        zero_r = torch.zeros((self.ms_axis_rank,), device=device, dtype=dtype)
        uniq_raw: list[torch.Tensor] = []
        for key in uniq_keys:
            if not key:
                uniq_raw.append(zero_r)
            else:
                r_v = zero_r
                for axis, val in key:
                    k_name = f"{axis}__{val}"
                    if k_name in self.ms_axis_emb:
                        r_v = r_v + self.ms_axis_emb[k_name].to(device=device, dtype=dtype)
                uniq_raw.append(r_v)
        raw_tbl = torch.stack(uniq_raw, dim=0)
        proj_tbl = F.linear(raw_tbl, self.ms_axis_proj.weight.to(device=device, dtype=dtype))
        return proj_tbl.index_select(0, row_ids)

    def embed_ms_assays_batch(
        self,
        ms_assays: Sequence[Mapping[str, str] | None],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Vectorized deduplicated low-rank MS-assay embedding across a batch."""
        n = len(ms_assays)
        if n == 0:
            return torch.zeros((0, self.d_model), device=device, dtype=dtype)
        key_to_i: dict[tuple[tuple[str, str], ...], int] = {}
        uniq_raw: list[torch.Tensor] = []
        row_ids: list[int] = []
        zero_r = torch.zeros((self.ms_axis_rank,), device=device, dtype=dtype)
        for ma in ms_assays:
            canon = canonicalize_ms_assay_context(ma)
            key = tuple(sorted(canon.items())) if canon else ()
            ki = key_to_i.get(key)
            if ki is None:
                ki = len(uniq_raw)
                key_to_i[key] = ki
                if not key:
                    uniq_raw.append(zero_r)
                else:
                    r_v = zero_r
                    for axis, val in key:
                        k_name = f"{axis}__{val}"
                        if k_name in self.ms_axis_emb:
                            r_v = r_v + self.ms_axis_emb[k_name].to(device=device, dtype=dtype)
                    uniq_raw.append(r_v)
            row_ids.append(ki)
        if len(uniq_raw) == 1 and () in key_to_i:
            return torch.zeros((n, self.d_model), device=device, dtype=dtype)
        raw_tbl = torch.stack(uniq_raw, dim=0)
        proj_tbl = F.linear(raw_tbl, self.ms_axis_proj.weight.to(device=device, dtype=dtype))
        return proj_tbl.index_select(0, torch.tensor(row_ids, dtype=torch.long, device=device))

    def embed_tcell_protocols_batch(
        self,
        ctxs: Sequence[Any],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Vectorized deduplicated T-cell protocol embedding across a batch."""
        n = len(ctxs)
        if n == 0:
            return torch.zeros((0, self.d_model), device=device, dtype=dtype)
        key_to_i: dict[tuple[str | None, str | None, str | None], int] = {}
        uniq_vecs: list[torch.Tensor] = []
        row_ids: list[int] = []
        for c in ctxs:
            if c is None:
                key: tuple[str | None, str | None, str | None] = (None, None, None)
            else:
                key = (
                    getattr(c, "culture_protocol", None),
                    getattr(c, "in_vivo_exposure", None),
                    getattr(c, "apc_context", None),
                )
            ki = key_to_i.get(key)
            if ki is None:
                ki = len(uniq_vecs)
                key_to_i[key] = ki
                uniq_vecs.append(self.embed_tcell_protocol(c, device=device, dtype=dtype))
            row_ids.append(ki)
        table = torch.stack(uniq_vecs, dim=0)
        return table.index_select(0, torch.tensor(row_ids, dtype=torch.long, device=device))

    def embed_continuous_batch(
        self,
        ctxs: Sequence[Any],
        *,
        device: torch.device,
        dtype: torch.dtype,
        strip_temperature: bool = False,
        strip_temperature_mask: Sequence[bool] | None = None,
    ) -> torch.Tensor:
        return self.continuous_mod.forward_contexts(
            ctxs,
            device=device,
            dtype=dtype,
            strip_temperature=strip_temperature,
            strip_temperature_mask=strip_temperature_mask,
        )

    def embed_precursor_charges_batch(
        self,
        charges: Sequence[int | None],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Vectorized precursor charge embedding (0 GPU ops when all charges missing)."""
        n = len(charges)
        out = torch.zeros((n, self.d_model), device=device, dtype=dtype)
        if n == 0:
            return out
        nz_idx: list[int] = []
        nz_vecs: list[tuple[float, float, float, float]] = []
        for i, chg in enumerate(charges):
            if chg is not None and chg >= 1:
                z = float(chg)
                nz_idx.append(i)
                nz_vecs.append((z / 3.0, 1.0 / z, math.log(z), 1.0))
        if not nz_idx:
            return out
        x = torch.tensor(nz_vecs, device=device, dtype=dtype)
        h = self.charge_mod(x).to(dtype=dtype)
        return out.index_copy(0, torch.tensor(nz_idx, dtype=torch.long, device=device), h)


class HeteroscedasticAssayReadout(nn.Module):
    """Universal output-conditioned readout: ``(z_latent, e_out, e_mod?) -> (mu, log_var)``.

    Uses FiLM conditioning + dynamic output-type projection ``w(e_out) · h + b(e_out)``
    strictly on the canonical biological output type ``e_out`` so one readout supports
    opposite-sign and multi-scale endpoints with zero sign/scale collision.

    Optional assay & physical modulators ``e_mod`` (detector, mechanism, MS assay,
    ``ΔpH``, ``ΔT``, ``Δlog_t``, T-cell protocol) enter ONLY through a bias-free,
    physically bounded residual ``mod_bound * tanh(delta(h, e_mod))`` on ``mu``
    (exact ``0.0`` when ``e_mod == 0``; mathematically impossible to memorize bogus
    ``+3.6 log10`` detector shortcuts!) while modulating ``log_var`` freely.
    """

    def __init__(self, d_model: int, *, dropout: float = 0.1, mode: str = "shared_film") -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.mode = str(mode)
        self.z_norm = nn.LayerNorm(self.d_model)
        self.e_norm = nn.LayerNorm(self.d_model)
        if self.mode == "shared_film":
            self.film_gamma: nn.Linear | None = nn.Linear(self.d_model, self.d_model)
            self.film_beta: nn.Linear | None = nn.Linear(self.d_model, self.d_model)
            nn.init.zeros_(self.film_gamma.weight)
            nn.init.zeros_(self.film_gamma.bias)
            self.hid_norm: nn.LayerNorm | None = nn.LayerNorm(self.d_model)
            self.ffn: nn.Sequential | None = nn.Sequential(
                nn.Linear(self.d_model, self.d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.d_model, self.d_model),
            )
            self.out_norm: nn.LayerNorm | None = nn.LayerNorm(self.d_model)
        else:
            # Zero shared-FFN interference across biological stages!
            self.film_gamma = None
            self.film_beta = None
            self.hid_norm = None
            self.ffn = None
            self.out_norm = None
        self.to_w_mu = nn.Linear(self.d_model, self.d_model)
        self.to_b_mu = nn.Linear(self.d_model, 1)
        self.to_w_lv = nn.Linear(self.d_model, self.d_model)
        self.to_b_lv = nn.Linear(self.d_model, 1)
        nn.init.zeros_(self.to_w_lv.weight)
        nn.init.zeros_(self.to_w_lv.bias)
        nn.init.zeros_(self.to_b_lv.weight)
        nn.init.zeros_(self.to_b_lv.bias)

        # Bias-free bounded assay/physical modulator head (exact 0.0 when e_mod == 0!)
        self.mod_w_mu = nn.Linear(self.d_model, self.d_model, bias=False)
        self.mod_b_mu = nn.Linear(self.d_model, 1, bias=False)
        self.mod_w_lv = nn.Linear(self.d_model, self.d_model, bias=False)
        self.mod_b_lv = nn.Linear(self.d_model, 1, bias=False)
        nn.init.normal_(self.mod_w_mu.weight, std=0.05)
        nn.init.normal_(self.mod_b_mu.weight, std=0.05)
        nn.init.zeros_(self.mod_w_lv.weight)
        nn.init.zeros_(self.mod_b_lv.weight)
        self._compiled_core: Any | None = None
        self._compiled_core_nomod: Any | None = None
        self._compiled_core_mod: Any | None = None

    def enable_compiled_core(
        self, *, compile_fn: Any, mode: str = "default", dynamic: bool = True
    ) -> None:
        """Compile invariant 2D tensor cores (zero rank/requires_grad recompile churn!)."""
        self._compiled_core_nomod = compile_fn(
            self._forward_tensor_core_nomod, mode=mode, dynamic=dynamic
        )
        self._compiled_core_mod = compile_fn(
            self._forward_tensor_core_mod, mode=mode, dynamic=dynamic
        )
        self._compiled_core = self._compiled_core_mod

    def _forward_tensor_core_nomod(
        self,
        z_latent: torch.Tensor,
        e_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_n = self.z_norm(z_latent)
        e_n = self.e_norm(e_out)
        if (
            self.mode == "shared_film"
            and self.film_gamma is not None
            and self.film_beta is not None
            and self.hid_norm is not None
            and self.ffn is not None
            and self.out_norm is not None
        ):
            gamma = torch.tanh(self.film_gamma(e_n))
            h = self.hid_norm(z_n * (1.0 + gamma) + self.film_beta(e_n))
            h = self.out_norm(h + self.ffn(h))
        else:
            h = z_n
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d_model))
        w_mu = self.to_w_mu(e_n) * inv_sqrt_d
        b_mu = self.to_b_mu(e_n).squeeze(-1)
        mu = (h * w_mu).sum(dim=-1) + b_mu
        w_lv = self.to_w_lv(e_n) * inv_sqrt_d
        b_lv = self.to_b_lv(e_n).squeeze(-1)
        lv_raw = (h * w_lv).sum(dim=-1) + b_lv
        log_var = 2.0 * torch.tanh(lv_raw / 2.0)
        return mu, log_var

    def _forward_tensor_core_mod(
        self,
        z_latent: torch.Tensor,
        e_out: torch.Tensor,
        e_mod: torch.Tensor,
        mod_bound_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_n = self.z_norm(z_latent)
        e_n = self.e_norm(e_out)
        if (
            self.mode == "shared_film"
            and self.film_gamma is not None
            and self.film_beta is not None
            and self.hid_norm is not None
            and self.ffn is not None
            and self.out_norm is not None
        ):
            gamma = torch.tanh(self.film_gamma(e_n))
            h = self.hid_norm(z_n * (1.0 + gamma) + self.film_beta(e_n))
            h = self.out_norm(h + self.ffn(h))
        else:
            h = z_n
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d_model))
        w_mu = self.to_w_mu(e_n) * inv_sqrt_d
        b_mu = self.to_b_mu(e_n).squeeze(-1)
        mu_canon = (h * w_mu).sum(dim=-1) + b_mu
        w_lv = self.to_w_lv(e_n) * inv_sqrt_d
        b_lv = self.to_b_lv(e_n).squeeze(-1)
        lv_raw = (h * w_lv).sum(dim=-1) + b_lv

        # All mod_* linears have bias=False -> e_mod == 0 produces exact 0.0 shift & 0.0 lv delta!
        m_w = self.mod_w_mu(e_mod) * inv_sqrt_d
        m_b = self.mod_b_mu(e_mod).squeeze(-1)
        raw_delta = (h * m_w).sum(dim=-1) + m_b
        mu = mu_canon + mod_bound_t * torch.tanh(raw_delta)
        m_lvw = self.mod_w_lv(e_mod) * inv_sqrt_d
        m_lvb = self.mod_b_lv(e_mod).squeeze(-1)
        lv_raw = lv_raw + (h * m_lvw).sum(dim=-1) + m_lvb

        log_var = 2.0 * torch.tanh(lv_raw / 2.0)
        return mu, log_var

    def forward(
        self,
        z_latent: torch.Tensor,
        e_out: torch.Tensor,
        e_mod: torch.Tensor | None = None,
        *,
        mod_bound: float = 0.5,
        prior_bias: torch.Tensor | float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._compiled_core_nomod is not None and self._compiled_core_mod is not None:
            dt = z_latent.dtype
            lead_shape = z_latent.shape[:-1]
            d_last = z_latent.shape[-1]
            z_2d = z_latent.reshape(-1, d_last)
            e_out_t = e_out if e_out.dtype == dt else e_out.to(dtype=dt)
            if e_out_t.shape != z_latent.shape:
                e_out_t = e_out_t.expand(z_latent.shape)
            e_out_2d = e_out_t.reshape(-1, d_last)
            if e_mod is None:
                mu_1d, lv_1d = self._compiled_core_nomod(z_2d, e_out_2d)
            else:
                e_mod_t = e_mod if e_mod.dtype == dt else e_mod.to(dtype=dt)
                if e_mod_t.shape != z_latent.shape:
                    e_mod_t = e_mod_t.expand(z_latent.shape)
                e_mod_2d = e_mod_t.reshape(-1, d_last)
                mb_t = z_2d.new_full((), float(mod_bound))
                mu_1d, lv_1d = self._compiled_core_mod(z_2d, e_out_2d, e_mod_2d, mb_t)
            mu_c = mu_1d.reshape(lead_shape)
            lv_c = lv_1d.reshape(lead_shape)
            # Apply prior_bias OUTSIDE compiled cores so Parameter (requires_grad=True) vs
            # constant 0.0 (requires_grad=False) never causes TorchDynamo recompiles!
            if isinstance(prior_bias, torch.Tensor):
                mu_c = mu_c + prior_bias.to(device=mu_c.device, dtype=dt)
            elif float(prior_bias) != 0.0:
                mu_c = mu_c + float(prior_bias)
            return mu_c, lv_c

        z_n = self.z_norm(z_latent)
        e_n = self.e_norm(e_out)
        if (
            self.mode == "shared_film"
            and self.film_gamma is not None
            and self.film_beta is not None
            and self.hid_norm is not None
            and self.ffn is not None
            and self.out_norm is not None
        ):
            gamma = torch.tanh(self.film_gamma(e_n))
            h = self.hid_norm(z_n * (1.0 + gamma) + self.film_beta(e_n))
            h = self.out_norm(h + self.ffn(h))
        else:
            h = z_n
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d_model))
        w_mu = self.to_w_mu(e_n) * inv_sqrt_d
        b_mu = self.to_b_mu(e_n).squeeze(-1)
        mu_canon = (h * w_mu).sum(dim=-1) + b_mu + prior_bias
        w_lv = self.to_w_lv(e_n) * inv_sqrt_d
        b_lv = self.to_b_lv(e_n).squeeze(-1)
        lv_raw = (h * w_lv).sum(dim=-1) + b_lv

        if e_mod is not None:
            m_w = self.mod_w_mu(e_mod) * inv_sqrt_d
            m_b = self.mod_b_mu(e_mod).squeeze(-1)
            raw_delta = (h * m_w).sum(dim=-1) + m_b
            mu = mu_canon + float(mod_bound) * torch.tanh(raw_delta)
            m_lvw = self.mod_w_lv(e_mod) * inv_sqrt_d
            m_lvb = self.mod_b_lv(e_mod).squeeze(-1)
            lv_raw = lv_raw + (h * m_lvw).sum(dim=-1) + m_lvb
        else:
            mu = mu_canon

        log_var = 2.0 * torch.tanh(lv_raw / 2.0)
        return mu, log_var


class PhysiologicalContextEncoder(nn.Module):
    """Sequence-grounded cellular state encoder (ZERO hashing, ZERO assay covariates!).

    Encodes ONLY true biological/cellular state into ``z_ctx [N, d_ctx]`` (exact ``0.0``
    at wild-type):
      - Perturbed APM genes (``components`` + continuous ``activity``) via their canonical
        Ensembl protein sequence(s)
      - Cytokines (``cytokines`` + continuous ``dose`` & ``duration``) via their canonical
        protein sequence(s)
      - Pharmacological interventions via their molecular target protein sequence(s)
      - Cell-type physiological state + source protein localization & expression
    """

    def __init__(self, d_model: int, d_ctx: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_ctx = int(d_ctx)
        # Project encoded protein sequence + state vector [mag, log_val, kind] -> d_ctx
        self.prot_proj = nn.Linear(self.d_model, self.d_ctx, bias=False)
        self.state_mod = nn.Linear(4, self.d_ctx, bias=False)
        self.state_gate = nn.Linear(4, self.d_ctx, bias=False)
        self.cell_emb = nn.Embedding(len(_CANONICAL_CELL_TYPES) + 1, self.d_ctx, padding_idx=0)
        nn.init.zeros_(self.cell_emb.weight)
        self.loc_emb = nn.Embedding(len(SOURCE_LOCALIZATIONS) + 1, self.d_ctx, padding_idx=0)
        nn.init.zeros_(self.loc_emb.weight)
        self.expr_proj = nn.Linear(1, self.d_ctx, bias=False)
        nn.init.zeros_(self.expr_proj.weight)
        self.ctx_refine = nn.Sequential(
            nn.Linear(self.d_ctx, self.d_ctx, bias=False),
            nn.GELU(),
            nn.Linear(self.d_ctx, self.d_ctx, bias=False),
        )

    @staticmethod
    def collect_context_sequences(rows: Sequence[Observation]) -> list[str]:
        """Collect unique protein sequences for perturbed genes, cytokines, drugs, and enzymes."""
        seqs: list[str] = []
        for row in rows:
            ctx = row.context
            merged_c = (
                {**ctx.components, **ctx.component_overrides}
                if ctx.component_overrides
                else ctx.components
            )
            for name in merged_c:
                seqs.extend(resolve_gene_sequences(name))
            merged_cy = (
                {**ctx.cytokines, **ctx.cytokine_overrides}
                if ctx.cytokine_overrides
                else ctx.cytokines
            )
            for name in merged_cy:
                seqs.extend(resolve_cytokine_sequences(name))
            merged_in = (
                {**ctx.interventions, **ctx.intervention_overrides}
                if ctx.intervention_overrides
                else ctx.interventions
            )
            for name in merged_in:
                seqs.extend(resolve_intervention_sequences(name))
            if ctx.enzyme and str(ctx.enzyme).lower() != "none":
                seqs.extend(resolve_enzyme_sequences(str(ctx.enzyme)))
            elif row.endpoint in ("tap_transport", "tap_ic50"):
                seqs.extend(resolve_enzyme_sequences("tap"))
            elif row.endpoint == "proteasome_observation":
                seqs.extend(resolve_enzyme_sequences("proteasome"))
        return seqs

    def _pool_protein_chunks(
        self, chunks: tuple[str, ...], enc_pooled: Mapping[str, torch.Tensor]
    ) -> torch.Tensor | None:
        vecs = [enc_pooled[s] for s in chunks if s in enc_pooled]
        if not vecs:
            return None
        return torch.stack(vecs, dim=0).mean(dim=0)

    def forward_collated(
        self,
        bio_ctx: Any,
        enc_pooled: Mapping[str, torch.Tensor],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Pure-tensor context encoding from pre-indexed ``CollatedBioContext``."""
        n = int(bio_ctx.cell_ids.size(0))
        z_ctx = torch.zeros((n, self.d_ctx), device=device, dtype=dtype)
        if bio_ctx.pert_rows is not None and bio_ctx.pert_state_feats is not None:
            valid_rows: list[int] = []
            pv_l: list[torch.Tensor] = []
            keep_pos: list[int] = []
            for p_i, chunks in enumerate(bio_ctx.pert_chunk_seqs):
                pvec = self._pool_protein_chunks(chunks, enc_pooled)
                if pvec is not None:
                    pv_l.append(pvec)
                    keep_pos.append(p_i)
            if pv_l:
                pv_t = torch.stack(pv_l, dim=0).to(device=device, dtype=dtype)
                if len(keep_pos) == len(bio_ctx.pert_chunk_seqs):
                    sf_t = bio_ctx.pert_state_feats.to(device=device, dtype=dtype)
                    row_t = bio_ctx.pert_rows.to(device=device)
                else:
                    kp_t = torch.tensor(keep_pos, dtype=torch.long, device=device)
                    sf_t = bio_ctx.pert_state_feats.index_select(0, kp_t).to(dtype=dtype)
                    row_t = bio_ctx.pert_rows.index_select(0, kp_t)
                p_h = self.prot_proj(pv_t)
                contrib = p_h * torch.tanh(self.state_gate(sf_t)) + self.state_mod(sf_t)
                z_ctx = z_ctx.index_add(0, row_t, contrib.to(dtype=z_ctx.dtype))
            del valid_rows

        z_pre_source = z_ctx + self.cell_emb(bio_ctx.cell_ids).to(dtype=dtype)
        self._last_z_ctx_pre_source: torch.Tensor | None = z_pre_source
        return self.finish_from_pre_source(
            z_pre_source, bio_ctx.loc_ids, bio_ctx.expr_vals, dtype=dtype
        )

    def finish_from_pre_source(
        self,
        z_pre_source: torch.Tensor,
        loc_ids: torch.Tensor,
        expr_vals: torch.Tensor,
        *,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Apply source localization/expression + exact-zero-at-WT ``asinh`` refinement."""
        z_ctx = (
            z_pre_source
            + self.loc_emb(loc_ids).to(dtype=dtype)
            + self.expr_proj(expr_vals.to(dtype=dtype))
        )
        h_ctx = torch.asinh(z_ctx)
        return h_ctx + torch.asinh(self.ctx_refine(h_ctx))

    def forward_batch(
        self,
        rows: Sequence[Observation],
        enc_pooled: Mapping[str, torch.Tensor],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Compute exact-zero-at-WT ``z_ctx [N, d_ctx]`` strictly from biological state."""
        n = len(rows)
        z_ctx = torch.zeros((n, self.d_ctx), device=device, dtype=dtype)
        cell_ids = np.zeros((n,), dtype=np.int64)
        loc_ids = np.zeros((n,), dtype=np.int64)
        expr_vals = np.zeros((n, 1), dtype=np.float32)

        # Accumulate sequence-grounded perturbations (exact 0 when unperturbed!)
        pert_rows: list[int] = []
        pert_prot_vecs: list[torch.Tensor] = []
        pert_state_feats: list[tuple[float, float, float, float]] = []

        for i, row in enumerate(rows):
            ctx = row.context
            # Cell type (case-insensitive normalization over all 14 canonical corpus cell types!)
            ct = _normalize_cell_type(ctx.cell_type_override or ctx.cell_type)
            if ct and ct in _CELL_TO_IDX:
                cell_ids[i] = _CELL_TO_IDX[ct] + 1
            if ctx.source_localization in _LOC_TO_IDX:
                loc_ids[i] = _LOC_TO_IDX[ctx.source_localization] + 1
            if ctx.source_expression is not None and math.isfinite(float(ctx.source_expression)):
                v = float(ctx.source_expression)
                expr_vals[i, 0] = (
                    math.log1p(max(0.0, v)) if ctx.source_expression_unit == "tpm" else v
                )

            # 1. Genetic / APM components (+ continuous activity, zero double-log1p & exact-0 WT!)
            merged_c = (
                {**ctx.components, **ctx.component_overrides}
                if ctx.component_overrides
                else ctx.components
            )
            for name, comp in merged_c.items():
                st = str(comp.state or "").strip().lower()
                mag = 0.0
                if st == "lost":
                    mag = -1.0
                elif st == "reduced":
                    mag = -0.5
                elif st in ("elevated", "overexpressed", "increased", "high"):
                    mag = 1.0
                act_v = 0.0
                if (
                    st != "intact"
                    and comp.activity is not None
                    and math.isfinite(float(comp.activity))
                ):
                    u_norm = str(comp.unit or "").strip().lower()
                    raw_a = float(comp.activity)
                    act_v = raw_a if u_norm == "log1p_tpm" else math.log1p(max(0.0, raw_a))
                if mag == 0.0 and act_v == 0.0:
                    continue
                pvec = self._pool_protein_chunks(resolve_gene_sequences(name), enc_pooled)
                if pvec is not None:
                    pert_rows.append(i)
                    pert_prot_vecs.append(pvec)
                    pert_state_feats.append((mag, act_v, 0.0, 0.0))

            # 2. Cytokines (+ continuous dose & duration)
            merged_cy = (
                {**ctx.cytokines, **ctx.cytokine_overrides}
                if ctx.cytokine_overrides
                else ctx.cytokines
            )
            for name, exp in merged_cy.items():
                if exp.state != "present":
                    continue
                dose_v = (
                    math.log1p(max(0.0, float(exp.dose)))
                    if (exp.dose is not None and math.isfinite(float(exp.dose)))
                    else 0.0
                )
                dur_v = (
                    math.log1p(max(0.0, float(exp.duration_hours)))
                    if (exp.duration_hours is not None and math.isfinite(float(exp.duration_hours)))
                    else 0.0
                )
                pvec = self._pool_protein_chunks(resolve_cytokine_sequences(name), enc_pooled)
                if pvec is not None:
                    pert_rows.append(i)
                    pert_prot_vecs.append(pvec)
                    pert_state_feats.append((1.0, dose_v, dur_v, 1.0))

            # 3. Pharmacological interventions (mapped to target protein sequence!)
            merged_in = (
                {**ctx.interventions, **ctx.intervention_overrides}
                if ctx.intervention_overrides
                else ctx.interventions
            )
            for name, ass in merged_in.items():
                if ass.state != "present":
                    continue
                seqs, sign = parse_intervention_name_and_sign(name)
                pvec = self._pool_protein_chunks(seqs, enc_pooled)
                if pvec is not None:
                    pert_rows.append(i)
                    pert_prot_vecs.append(pvec)
                    pert_state_feats.append((sign, 0.0, 0.0, sign))

        if pert_rows:
            pv_t = torch.stack(pert_prot_vecs, dim=0).to(device=device, dtype=dtype)
            sf_t = torch.tensor(pert_state_feats, device=device, dtype=dtype)
            row_t = torch.tensor(pert_rows, dtype=torch.long, device=device)
            p_h = self.prot_proj(pv_t)
            # State-modulated protein vector: exact 0 when sf_t == 0!
            contrib = p_h * torch.tanh(self.state_gate(sf_t)) + self.state_mod(sf_t)
            z_ctx = z_ctx.index_add(0, row_t, contrib.to(dtype=z_ctx.dtype))

        z_pre_source = z_ctx + self.cell_emb(torch.from_numpy(cell_ids).to(device=device)).to(
            dtype=dtype
        )
        self._last_z_ctx_pre_source = z_pre_source
        return self.finish_from_pre_source(
            z_pre_source,
            torch.from_numpy(loc_ids).to(device=device),
            torch.from_numpy(expr_vals).to(device=device, dtype=dtype),
            dtype=dtype,
        )


class _WideFlankConv(nn.Module):
    """Multi-scale dilated flank conv preserving sharp ±3 aa cleavage while reaching ±13 aa.

    Default ``flank_conv`` (``k=5`` + ``k=3``) has a ``±3 aa`` receptive field at ``conv[:, w]``
    and ``conv[:, c_pos]``, discarding ``N-4..N-12`` and ``C+4..C+12`` even though
    ``flank_window = 12`` tokenizes them. This residual dilated block reaches the full ``±12 aa``
    N- and C-terminal flanks (for ERAP precursor and Pepsickle/proteasome C-term context) and
    internal cleavage motifs (NRDC/THOP1) while preserving sharp local P1/P1' resolution.
    """

    def __init__(self) -> None:
        super().__init__()
        self.local_conv = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.dilated_block = nn.Sequential(
            nn.Conv1d(64, 64, kernel_size=5, dilation=2, padding=4),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=5, dilation=3, padding=6),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv1d(128, 64, kernel_size=1),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_loc = self.local_conv(x)
        h_wide = self.dilated_block(h_loc)
        return h_loc + 0.5 * self.fuse(torch.cat([h_loc, h_wide], dim=1))


class ProteinPoolCNN(nn.Module):
    """Lightweight O(L) multi-scale 1D-CNN protein summary encoder (~135k params at d=256).

    Encodes variable-length auxiliary proteins (MHC domain summaries, stalks, CD8/CD4/NK chains,
    proteases, APM perturbation targets, and cytokines) in linear time without O(L^2) attention.
    """

    def __init__(self, d_model: int, *, dropout: float = 0.1, vocab_size: int = 21) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.embedding = nn.Embedding(int(vocab_size), 64, padding_idx=0)
        self.conv1 = nn.Conv1d(64, 96, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(96, 128, kernel_size=3, padding=1)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(self.d_model),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        mask = tokens != 0  # (B, L)
        x = self.embedding(tokens).transpose(1, 2)  # (B, 64, L)
        h = F.gelu(self.conv1(x))
        h = F.gelu(self.conv2(h))  # (B, 128, L)
        m_f = mask.unsqueeze(1).to(dtype=h.dtype)
        h_m = h * m_f
        mean_p = h_m.sum(dim=2) / m_f.sum(dim=2).clamp_min(1.0)
        max_p = h.masked_fill(~mask.unsqueeze(1), -1e4).max(dim=2).values
        max_p = max_p * mask.any(dim=1, keepdim=True).to(dtype=h.dtype)
        return self.out_proj(torch.cat([mean_p, max_p], dim=-1))


class _PackedResidues(dict[str, torch.Tensor]):
    """Per-encoding residue views plus the source tensors used for batched gathers."""

    def __init__(self) -> None:
        super().__init__()
        self.buckets: list[torch.Tensor] = []
        self.locations: dict[str, tuple[int, int]] = {}

    def add_bucket(self, sequences: Sequence[str], states: torch.Tensor) -> None:
        bucket = len(self.buckets)
        self.buckets.append(states)
        for row, seq in enumerate(sequences):
            self[seq] = states[row] if len(seq) == states.size(1) else states[row, : len(seq)]
            self.locations[seq] = (bucket, row)


def _add_allele_panel(
    panel: dict[str, Any],
    row: Observation,
    row_index: int,
    batch: Mapping[str, Any],
    reg_cpu: Mapping[str, Any] | None,
    bag_agg_mode: str,
) -> None:
    """Decode the same aligned candidate predictions for single and ensemble panels."""
    start, stop = batch["row_cand_spans"][row_index]
    if start == stop:
        return
    binding = batch["q0"]
    weights = batch["c_pres_weights"][start:stop]
    entries: list[dict[str, Any]] = []
    for local, candidate in enumerate(range(start, stop)):
        pair = batch["cand_pair_ids"][candidate]
        mhc = row.mhc[local]
        provenance = mhc.provenance or {}
        name = (
            provenance.get("allele")
            or provenance.get("mhc_name")
            or getattr(mhc, "name", None)
            or f"allele_{local}"
        )
        entries.append(
            {
                "allele_index": local,
                "allele": str(name),
                "canonical_log10_kd": (binding["log10_kd"][pair], binding["log10_kd_logvar"][pair]),
                "surface_presentation_logit": batch["c_pres_mu"][candidate],
                "surface_presentation_physics": batch["c_pres_phys"][candidate],
                "ms_observation_logit": batch["c_obs_mu"][candidate],
                "presentation_responsibility": weights[local],
                "binding_register": decode_binding_register(
                    row.peptide, binding, pair, cached_cpu=reg_cpu
                ),
            }
        )
    count = len(entries)
    probs = weights.float().clamp_min(1e-8)
    entropy = -(probs * probs.log()).sum()
    norm_entropy = entropy / math.log(count) if count > 1 else torch.zeros_like(entropy)
    affinities = torch.stack([entry["canonical_log10_kd"][0] for entry in entries]).float()
    bag_kd = -torch.logsumexp(-math.log(10) * affinities, dim=0) / math.log(10)
    best_binding = int(batch["row_best_q0"][row_index] - start)
    panel["alleles"] = entries
    # Members may choose different winners. Keep the canonical pair and register aligned.
    panel["binding"]["canonical_kd"] = entries[best_binding]["canonical_log10_kd"]
    panel["deconvolution"] = {
        "n_alleles": count,
        "bag_agg_mode": bag_agg_mode,
        "best_binding_allele_index": best_binding,
        "best_presentation_allele_index": int(batch["row_best_sf"][row_index] - start),
        "top_presentation_responsibility": probs.max().to(weights.dtype),
        "responsibility_entropy": entropy.to(weights.dtype),
        "responsibility_norm_entropy": norm_entropy.to(weights.dtype),
        "bag_log10_kd": bag_kd.to(weights.dtype),
    }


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
        Accepts an optional pre-collated ``CollatedV8Batch`` (built asynchronously on CPU)
        so zero Python tokenization, regex, or charge-parsing runs on the GPU thread.
        Matches ``forward_batch(rows, compute_receptors=False)`` numerically to ``<1e-5``.
        """
        coll_d: Any | None = None
        if collated is not None:
            dev = next(self.parameters()).device
            dt = next(self.parameters()).dtype
            coll_d = collated.to(dev, non_blocking=True)
            rows = coll_d.rows
        else:
            dev = next(self.parameters()).device
            dt = next(self.parameters()).dtype
        n = len(rows)
        if n == 0:
            z0 = torch.zeros((0,), device=dev, dtype=dt)
            return {"n": 0, "primary_mu": z0, "primary_log_var": z0, "ms_det_mu": z0}

        _ms_p_names = ("unknown", "dda", "dia", "targeted")
        _ms_p_to_i = {p: idx for idx, p in enumerate(_ms_p_names)}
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
        if coll_d is not None:
            enc_p_ms: dict[str, torch.Tensor] | None = None
            enc_s_ms: _PackedResidues | None = None
            if self.ms_adapter is not None or not bool(self.config.dedicated_ms_encoder):
                enc_p_ms, enc_s_ms = self._encode_all_collated(coll_d.seqs)
            peptide_ms_state = self._encode_ms_peptides_collated(
                coll_d.seqs, peps_ms_list, enc_p_ms, enc_states=enc_s_ms, detach_stem=False
            )
            peptide_ms_fly_state = (
                self._encode_ms_peptides_collated(
                    coll_d.seqs, peps_ms_list, enc_p_ms, enc_states=enc_s_ms, detach_stem=True
                )
                if detach_fly_ms
                else peptide_ms_state
            )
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
                chg_h = self.output_types.charge_mod(
                    coll_d.assays.ms_charge_nz_feats.to(dtype=dt)
                ).to(dtype=dt)
                e_ms_charge = torch.zeros((n, d), device=dev, dtype=dt).index_copy(
                    0, coll_d.assays.ms_charge_nz_idx, chg_h
                )
            else:
                e_ms_charge = torch.zeros((n, d), device=dev, dtype=dt)
            row_eff_charges: list[int | None] = list(coll_d.assays.row_eff_charges)
            row_ms_paradigms: list[str] = []
        else:
            enc_p_ms_u: dict[str, torch.Tensor] | None = None
            enc_s_ms_u: _PackedResidues | None = None
            if self.ms_adapter is not None:
                enc_p_ms_u, enc_s_ms_u = self._encode_all(peps_ms_list)
            peptide_ms_state = self._encode_ms_peptides(
                peps_ms_list, enc_p_ms_u, enc_states=enc_s_ms_u, detach_stem=False
            )
            peptide_ms_fly_state = (
                self._encode_ms_peptides(
                    peps_ms_list, enc_p_ms_u, enc_states=enc_s_ms_u, detach_stem=True
                )
                if detach_fly_ms
                else peptide_ms_state
            )
            row_ms_paradigms = [
                infer_ms_acquisition_paradigm(r.endpoint, r.context.ms_assay) for r in rows
            ]
            ms_p_idx_t = torch.tensor(
                [_ms_p_to_i.get(p, 0) for p in row_ms_paradigms], dtype=torch.long, device=dev
            )
            e_ms_base_rows = _ms_base_tbl.index_select(0, ms_p_idx_t)
            b_ms_base_rows = _ms_bias_tbl.index_select(0, ms_p_idx_t)
            chg_drop_p = float(self.config.charge_dropout_p) if self.training else 0.0
            e_ms_mod = self.output_types.embed_ms_assays_batch(
                [r.context.ms_assay for r in rows], device=dev, dtype=dt
            )
            ms_cont_idx: list[int] = []
            ms_cont_ctxs: list[Any] = []
            row_eff_charges = []
            for r_i, r in enumerate(rows):
                if r.endpoint.startswith(("ms_", "bulk_")):
                    ms_cont_idx.append(r_i)
                    ms_cont_ctxs.append(r.context)
                z_chg = _extract_precursor_charge(r)
                if (
                    z_chg is not None
                    and chg_drop_p > 0.0
                    and r.endpoint == "ms_quantity:ion_mobility"
                    and float(torch.rand((), device="cpu").item()) < chg_drop_p
                ):
                    z_chg = None
                row_eff_charges.append(z_chg)
            if ms_cont_idx:
                has_ms_cont = any(
                    any(abs(v) > 0.0 for v in ContinuousAssayModulator.extract_normalized_vector(c))
                    for c in ms_cont_ctxs
                )
                if has_ms_cont:
                    ms_c_sub = self.output_types.embed_continuous_batch(
                        ms_cont_ctxs, device=dev, dtype=dt
                    )
                    e_ms_mod = e_ms_mod.index_add(
                        0,
                        torch.tensor(ms_cont_idx, dtype=torch.long, device=dev),
                        ms_c_sub.to(dtype=e_ms_mod.dtype),
                    )
            e_ms_charge = self.output_types.embed_precursor_charges_batch(
                row_eff_charges, device=dev, dtype=dt
            )
        ms_flyability_logit, ms_flyability_logvar = self.readout(
            peptide_ms_fly_state,
            e_ms_base_rows,
            e_ms_mod + e_ms_charge,
            mod_bound=1.5,
            prior_bias=b_ms_base_rows,
        )
        if self.ms_biophys_layer is not None:
            if coll_d is not None:
                bio_d = self.ms_biophys_layer.forward_collated(
                    [r.peptide for r in rows],
                    coll_d.assays.ms_assay_uniq_keys,
                    coll_d.assays.row_ms_assay_ids,
                    device=dev,
                    dtype=dt,
                )
            else:
                bio_d = self.ms_biophys_layer.forward_batch_flat(
                    [(r.peptide, r.context.ms_assay) for r in rows],
                    device=dev,
                    dtype=dt,
                )
            ms_flyability_logit = ms_flyability_logit + 2.0 * torch.tanh(bio_d / 2.0)

        cg_fast = coll_d.groups if (coll_d is not None and coll_d.groups is not None) else None
        if cg_fast is not None:
            ms_resp_rows = list(cg_fast.ms_flyability_rows)
            bulk_rows_i = (
                list(cg_fast.lab_bulk_rows)
                if self.lab_digestion_head is not None
                else list(cg_fast.endog_bulk_rows)
            )
            im_rows_i = list(cg_fast.ms_ion_mobility_rows)
            ms_qty_rows = list(cg_fast.ms_quantity_rows)
        else:
            ms_resp_rows = []
            bulk_rows_i = []
            im_rows_i = []
            ms_qty_rows = []
            for r_i, row in enumerate(rows):
                ep = row.endpoint
                if ep == "ms_response":
                    ms_resp_rows.append(r_i)
                elif ep == "bulk_observation" or ep.startswith("bulk_quantity:"):
                    if is_mapp_proteasome_observation(row):
                        raise ValueError(
                            "forward_peptide_ms_batch expects laboratory bulk_observation, not MAPP"
                        )
                    bulk_rows_i.append(r_i)
                elif ep.startswith("ms_quantity:"):
                    dom = ep.split(":", 1)[1].lower()
                    if dom.startswith(("retention_time", "rt")):
                        ms_qty_rows.append((r_i, "ms_retention_time"))
                    elif dom.startswith(("ion_mobility", "im", "inv_k0")):
                        if self.im_phys_head is not None:
                            im_rows_i.append(r_i)
                        else:
                            ms_qty_rows.append((r_i, "ms_ion_mobility"))
                    else:
                        mp = row_ms_paradigms[r_i]
                        ep_c = f"elution_quantity_{mp}" if mp != "unknown" else "elution_quantity"
                        ms_qty_rows.append((r_i, ep_c))
                else:
                    raise ValueError(f"Unsupported endpoint for forward_peptide_ms_batch: {ep!r}")

        idx_chunks: list[list[int]] = []
        mu_chunks: list[torch.Tensor] = []
        lv_chunks: list[torch.Tensor] = []

        if ms_resp_rows:
            ii = (
                cg_fast.ms_flyability_t
                if (cg_fast is not None and cg_fast.ms_flyability_t is not None)
                else torch.tensor(ms_resp_rows, dtype=torch.long, device=dev)
            )
            idx_chunks.append(ms_resp_rows)
            mu_chunks.append(ms_flyability_logit.index_select(0, ii))
            lv_chunks.append(ms_flyability_logvar.index_select(0, ii))

        if bulk_rows_i:
            ii = (
                cg_fast.lab_bulk_t
                if (
                    cg_fast is not None
                    and self.lab_digestion_head is not None
                    and cg_fast.lab_bulk_t is not None
                )
                else torch.tensor(bulk_rows_i, dtype=torch.long, device=dev)
            )
            if self.lab_digestion_head is not None:
                if coll_d is not None and coll_d.junctions.lab_digestion is not None:
                    dig_mu, dig_lv = self.lab_digestion_head.forward_tensors(
                        coll_d.junctions.lab_digestion, dtype=dt
                    )
                else:
                    dig_mu, dig_lv = self.lab_digestion_head.forward_observations(
                        [rows[r_i] for r_i in bulk_rows_i], device=dev, dtype=dt
                    )
            else:
                b_obs = [rows[r_i] for r_i in bulk_rows_i]
                # Legacy fallback when separate_lab_digestion=False
                z_junc = self._encode_processing_junctions(b_obs, device=dev, dtype=dt)
                z_ctx_b = self.ctx_encoder.forward_batch(b_obs, {}, device=dev, dtype=dt)
                z_proc_b = self.proc_ctx_mod(z_junc, z_ctx_b)
                enz_seqs: list[str] = []
                for r in b_obs:
                    enz_seqs.extend(
                        resolve_enzyme_sequences(str(r.context.enzyme or "none").lower())
                    )
                enc_e, _ = self._encode_all((), aux_seqs=enz_seqs)
                def_ez = self.default_enzyme_vec.to(device=dev, dtype=dt)
                z_ez_l = []
                for r in b_obs:
                    ev = self.ctx_encoder._pool_protein_chunks(
                        resolve_enzyme_sequences(str(r.context.enzyme or "none").lower()), enc_e
                    )
                    z_ez_l.append(ev.to(device=dev, dtype=dt) if ev is not None else def_ez)
                z_pe = self.proc_enzyme_node(z_proc_b, torch.stack(z_ez_l, dim=0))
                e_clv = self.output_types.embed_canonical(
                    "processing_cleavage", device=dev, dtype=dt
                )
                b_clv = self.output_types.prior_bias("processing_cleavage", device=dev, dtype=dt)
                dig_mu, dig_lv = self.readout(
                    z_pe,
                    e_clv.unsqueeze(0).expand(len(b_obs), -1),
                    prior_bias=b_clv.unsqueeze(0).expand(len(b_obs)),
                )
            idx_chunks.append(bulk_rows_i)
            mu_chunks.append(dig_mu + ms_flyability_logit.index_select(0, ii))
            lv_chunks.append(0.5 * (dig_lv + ms_flyability_logvar.index_select(0, ii)))

        if im_rows_i:
            assert self.im_phys_head is not None
            ii = (
                cg_fast.ms_ion_mobility_t
                if (cg_fast is not None and cg_fast.ms_ion_mobility_t is not None)
                else torch.tensor(im_rows_i, dtype=torch.long, device=dev)
            )
            if coll_d is not None and coll_d.assays.im_phys_feats is not None:
                phi_im = coll_d.assays.im_phys_feats.to(dtype=dt)
            else:
                phi_im = torch.tensor(
                    [
                        _peptide_im_physics_features(rows[r_i].peptide, row_eff_charges[r_i])
                        for r_i in im_rows_i
                    ],
                    device=dev,
                    dtype=dt,
                )
            im_mu, im_lv = self.im_phys_head(
                peptide_ms_state.index_select(0, ii), phi_im, e_ms_mod.index_select(0, ii)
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
                r_ids = [x[0] for x in ms_qty_rows]
                ii = (
                    cg_fast.ms_quantity_t
                    if (cg_fast is not None and cg_fast.ms_quantity_t is not None)
                    else torch.tensor(r_ids, dtype=torch.long, device=dev)
                )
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

        if collated is not None:
            if collated.junctions.tokens.device != dev:
                collated = collated.to(dev, non_blocking=True)
            resolved_recs: list[ReceptorInput] = list(collated.resolved_recs)
            dock_rec_names: set[str] = set(collated.dock_rec_names)
            enc_pooled, enc_states = self._encode_all_collated(collated.seqs)
        else:
            # Collect unique sequences across peptides, 4D MHC, TCRa/b, receptors, and APM biology
            resolved_recs = []
            dock_rec_names = set()
            nk_aliases: set[str] = set()
            cr_aliases: set[str] = set()
            if not surface_only:
                for row in rows:
                    if row.endpoint.startswith("pmhc_quantity:nk_"):
                        nk_aliases.add(row.endpoint.split("pmhc_quantity:nk_", 1)[1])
                    eff_cr = row.context.coreceptor_override or row.context.coreceptor
                    if eff_cr in ("CD8", "CD4"):
                        cr_aliases.add(eff_cr)
                    elif eff_cr == "both":
                        cr_aliases.update(("CD8", "CD4"))
            if (not surface_only) and (compute_receptors or nk_aliases or cr_aliases):
                host_species: list[str | None] = [None]
                seen_sp: set[str | None] = {None}
                for row in rows:
                    for sp in (
                        resolve_row_immune_species(row),
                        *(m.species1 for m in row.mhc),
                        *(m.species2 for m in row.mhc),
                    ):
                        if sp and sp not in seen_sp:
                            seen_sp.add(sp)
                            host_species.append(sp)
                seen_rec: set[str] = set()
                dock_in: list[str | ReceptorInput] = list(receptors) if compute_receptors else []
                dock_in.extend(sorted(nk_aliases))
                extra_cr_in: list[str] = sorted(cr_aliases)
                for is_dock, rec_list in ((True, dock_in), (False, extra_cr_in)):
                    for r in rec_list:
                        if isinstance(r, ReceptorInput):
                            if is_dock:
                                dock_rec_names.add(r.name)
                            if r.name not in seen_rec:
                                seen_rec.add(r.name)
                                resolved_recs.append(r)
                            continue
                        for sp in host_species:
                            try:
                                rr = resolve_receptor(r, species=sp)
                            except (KeyError, ValueError):
                                continue
                            if is_dock:
                                dock_rec_names.add(rr.name)
                            if rr.name not in seen_rec:
                                seen_rec.add(rr.name)
                                resolved_recs.append(rr)

            seq_bag: list[str] = []
            aux_bag: list[str] = []
            for row in rows:
                if row.peptide:
                    seq_bag.append(row.peptide)
                if not surface_only:
                    if row.tcr_a:
                        seq_bag.append(row.tcr_a)
                    if row.tcr_b:
                        seq_bag.append(row.tcr_b)
                for m in row.mhc:
                    if self.groove_surface_encoder is None:
                        aux_bag.extend((m.groove1, m.groove2))
                    if m.stalk1:
                        aux_bag.append(m.stalk1)
                    if m.stalk2:
                        aux_bag.append(m.stalk2)
            for rec in resolved_recs:
                if rec.chain1:
                    aux_bag.append(rec.chain1)
                if rec.chain2:
                    aux_bag.append(rec.chain2)
            aux_bag.extend(self.ctx_encoder.collect_context_sequences(rows))

            enc_pooled, enc_states = self._encode_all(seq_bag, aux_seqs=aux_bag)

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
        if collated is not None:
            cytosolic_junction_state = self._encode_processing_junctions_collated(
                collated.junctions, n, device=dev, dtype=dt
            )
            cellular_state = self.ctx_encoder.forward_collated(
                collated.bio_ctx, enc_pooled, device=dev, dtype=dt
            )
        else:
            cytosolic_junction_state = self._encode_processing_junctions(rows, device=dev, dtype=dt)
            cellular_state = self.ctx_encoder.forward_batch(rows, enc_pooled, device=dev, dtype=dt)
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
        if collated is not None:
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
            z_enzyme = torch.stack(uniq_enz_vecs, dim=0).index_select(
                0, collated.assays.row_enz_ids
            )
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
            q1_cont_idx = []
            q1_cont_ctxs = []
        else:
            enz_cache: dict[str, int] = {}
            uniq_enz_vecs = []
            row_enz_ids: list[int] = []
            row_proc_head_ids: list[int] = []
            q1_cont_idx = []
            q1_cont_ctxs = []
            for r_i, row in enumerate(rows):
                enz_s = str(row.context.enzyme or "none").lower()
                is_tap_ic50 = row.endpoint == "tap_ic50"
                is_tap_bin = row.endpoint == "tap_transport" or (enz_s == "tap" and not is_tap_ic50)
                eff_enz = (
                    "tap"
                    if (is_tap_ic50 or is_tap_bin)
                    else (
                        "proteasome"
                        if (
                            enz_s == "none"
                            and (
                                row.endpoint == "proteasome_observation"
                                or is_mapp_proteasome_observation(row)
                            )
                        )
                        else enz_s
                    )
                )
                ei = enz_cache.get(eff_enz)
                if ei is None:
                    ei = len(uniq_enz_vecs)
                    enz_cache[eff_enz] = ei
                    ev = self.ctx_encoder._pool_protein_chunks(
                        resolve_enzyme_sequences(eff_enz), enc_pooled
                    )
                    uniq_enz_vecs.append(ev.to(device=dev, dtype=dt) if ev is not None else def_enz)
                row_enz_ids.append(ei)
                row_proc_head_ids.append(2 if is_tap_ic50 else (1 if is_tap_bin else 0))
                if row.endpoint in (
                    "digest_observation",
                    "proteasome_observation",
                    "tap_transport",
                    "tap_ic50",
                    "bulk_observation",
                    "elution_processing_observation",
                ) or row.endpoint.startswith(("digest_quantity:", "bulk_quantity:")):
                    q1_cont_idx.append(r_i)
                    q1_cont_ctxs.append(row.context)
            z_enzyme = torch.stack(uniq_enz_vecs, dim=0).index_select(
                0, torch.tensor(row_enz_ids, dtype=torch.long, device=dev)
            )
            if endolysosomal_processing_state is not None:
                from ..data.assay_routing import is_endolysosomal_observation

                endo_flags = [is_endolysosomal_observation(r) for r in rows]
                if any(endo_flags):
                    endo_mask = torch.tensor(endo_flags, dtype=torch.bool, device=dev).unsqueeze(-1)
                    proc_state_for_readout = torch.where(
                        endo_mask, endolysosomal_processing_state, cytosolic_processing_state
                    )
                else:
                    proc_state_for_readout = cytosolic_processing_state
            else:
                proc_state_for_readout = cytosolic_processing_state
            proc_head_idx = torch.tensor(row_proc_head_ids, dtype=torch.long, device=dev)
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
            and collated is not None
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
        elif (not surface_only) and q1_cont_idx:
            # Check physical continuous covariates on CPU before GPU readout (zero .item() sync!)
            has_q1_cont = any(
                any(abs(v) > 0.0 for v in ContinuousAssayModulator.extract_normalized_vector(c))
                for c in q1_cont_ctxs
            )
            if has_q1_cont:
                q1_c_sub = self.output_types.embed_continuous_batch(
                    q1_cont_ctxs, device=dev, dtype=dt
                )
                q1_mod_all = torch.zeros((n, d), device=dev, dtype=dt).index_copy(
                    0, torch.tensor(q1_cont_idx, dtype=torch.long, device=dev), q1_c_sub
                )
                processing_logit, processing_logvar = self.readout(
                    z_proc_enz,
                    e_proc_canon_t,
                    q1_mod_all,
                    mod_bound=1.0,
                    prior_bias=b_proc_canon_t,
                )
            else:
                processing_logit, processing_logvar = (
                    processing_canon_logit,
                    processing_canon_logvar,
                )
        else:
            processing_logit, processing_logvar = processing_canon_logit, processing_canon_logvar

        # Optional Mechanistic Class-I ERAP1/ERAP2 (+ IRAP) sequential trimming module (#280)
        erap_row_kinetics: dict[str, torch.Tensor] | None = None
        if self.erap_kinetics is not None:
            erap_in = (
                collated.erap_arrays
                if (collated is not None and collated.erap_arrays is not None)
                else rows
            )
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
            row_ms_paradigms: list[str] = []
        else:
            _ms_p_names = ("unknown", "dda", "dia", "targeted")
            _ms_p_to_i = {p: idx for idx, p in enumerate(_ms_p_names)}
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
            if collated is not None:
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
                    if cg_ms is not None:
                        phys_ms_idx = list(cg_ms.ms_ion_mobility_rows) + [
                            r_i
                            for r_i, ep_c in cg_ms.ms_quantity_rows
                            if ep_c in ("ms_retention_time", "ms_ion_mobility")
                        ]
                    else:
                        phys_ms_idx = [
                            i
                            for i, r in enumerate(rows)
                            if r.endpoint
                            in ("ms_quantity:retention_time", "ms_quantity:ion_mobility")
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
                row_ms_paradigms = list(collated.assays.row_ms_paradigms)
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
                row_eff_charges = list(collated.assays.row_eff_charges)
            else:
                if detach_fly_ms:
                    peptide_ms_fly_state = self._encode_ms_peptides(
                        peps_all_ms, enc_pooled, enc_states=enc_states, detach_stem=True
                    )
                    phys_ms_idx = [
                        i
                        for i, r in enumerate(rows)
                        if r.endpoint in ("ms_quantity:retention_time", "ms_quantity:ion_mobility")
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
                    peptide_ms_state = self._encode_ms_peptides(
                        peps_all_ms, enc_pooled, enc_states=enc_states, detach_stem=False
                    )
                    peptide_ms_fly_state = peptide_ms_state
                row_ms_paradigms = [
                    infer_ms_acquisition_paradigm(r.endpoint, r.context.ms_assay) for r in rows
                ]
                ms_p_idx_t = torch.tensor(
                    [_ms_p_to_i.get(p, 0) for p in row_ms_paradigms], dtype=torch.long, device=dev
                )
                e_ms_base_rows = _ms_base_tbl.index_select(0, ms_p_idx_t)
                b_ms_base_rows = _ms_bias_tbl.index_select(0, ms_p_idx_t)
                chg_drop_p = float(self.config.charge_dropout_p) if self.training else 0.0
                e_ms_mod = self.output_types.embed_ms_assays_batch(
                    [r.context.ms_assay for r in rows], device=dev, dtype=dt
                )
                ms_cont_idx: list[int] = []
                ms_cont_ctxs: list[Any] = []
                ms_cont_strip_temp: list[bool] = []
                row_eff_charges = []
                for r_i, r in enumerate(rows):
                    if r.endpoint.startswith(
                        ("ms_", "elution_", "bulk_", "digest_", "untyped_mhc_ms")
                    ):
                        ms_cont_idx.append(r_i)
                        ms_cont_ctxs.append(r.context)
                        # Sample/lysate heating temp on pMHC elution rows denatures the pMHC complex
                        # (Stage 1/3 Boltzmann survival), NEVER MHC-free LC-MS flyability (Stage 4)!
                        ms_cont_strip_temp.append(
                            r.endpoint.startswith(("elution_", "cellular_quantity:")) or bool(r.mhc)
                        )
                    z_chg = _extract_precursor_charge(r)
                    if (
                        z_chg is not None
                        and chg_drop_p > 0.0
                        and r.endpoint == "ms_quantity:ion_mobility"
                        and float(torch.rand((), device="cpu").item()) < chg_drop_p
                    ):
                        z_chg = None
                    row_eff_charges.append(z_chg)
                if ms_cont_idx:
                    ms_c_sub = self.output_types.embed_continuous_batch(
                        ms_cont_ctxs,
                        device=dev,
                        dtype=dt,
                        strip_temperature_mask=ms_cont_strip_temp,
                    )
                    e_ms_mod = e_ms_mod.index_add(
                        0,
                        torch.tensor(ms_cont_idx, dtype=torch.long, device=dev),
                        ms_c_sub.to(dtype=e_ms_mod.dtype),
                    )
                e_ms_charge = self.output_types.embed_precursor_charges_batch(
                    row_eff_charges, device=dev, dtype=dt
                )
            ms_flyability_logit, ms_flyability_logvar = self.readout(
                peptide_ms_fly_state,
                e_ms_base_rows,
                e_ms_mod + e_ms_charge,
                mod_bound=1.5,
                prior_bias=b_ms_base_rows,
            )
            if self.ms_biophys_layer is not None:
                if collated is not None:
                    bio_d = self.ms_biophys_layer.forward_collated(
                        [r.peptide for r in rows],
                        collated.assays.ms_assay_uniq_keys,
                        collated.assays.row_ms_assay_ids,
                        device=dev,
                        dtype=dt,
                    )
                else:
                    bio_d = self.ms_biophys_layer.forward_batch_flat(
                        [(r.peptide, r.context.ms_assay) for r in rows],
                        device=dev,
                        dtype=dt,
                    )
                ms_flyability_logit = ms_flyability_logit + 2.0 * torch.tanh(bio_d / 2.0)

        # Deduplicate (pep, g1, g2, same_chain) and 4D MHC candidates across all rows
        if collated is not None:
            unique_pairs = list(collated.binding.unique_pairs)
            unique_mhc4d = list(collated.binding.unique_mhc4d)
            cand_row_ids = list(collated.binding.cand_row_ids_list)
            cand_pair_ids = list(collated.binding.cand_pair_ids_list)
            cand_mhc4d_ids = list(collated.binding.cand_mhc4d_ids_list)
            row_cand_spans = list(collated.binding.row_cand_spans)
            n_cands = int(collated.binding.n_cands)
        else:
            pair_to_idx: dict[tuple[str, str, str, bool | None], int] = {}
            unique_pairs = []
            mhc4d_to_idx: dict[tuple[str, str, str | None, str | None], int] = {}
            unique_mhc4d = []
            cand_row_ids = []
            cand_pair_ids = []
            cand_mhc4d_ids = []
            row_cand_spans = []
            c_cur = 0
            for r_i, row in enumerate(rows):
                if not row.mhc:
                    row_cand_spans.append((c_cur, c_cur))
                    continue
                s0 = c_cur
                for m in row.mhc:
                    pk = (row.peptide, m.groove1, m.groove2, m.grooves_on_same_chain)
                    pi = pair_to_idx.get(pk)
                    if pi is None:
                        pi = len(unique_pairs)
                        pair_to_idx[pk] = pi
                        unique_pairs.append(pk)
                    mk = (m.groove1, m.groove2, m.stalk1, m.stalk2)
                    mi = mhc4d_to_idx.get(mk)
                    if mi is None:
                        mi = len(unique_mhc4d)
                        mhc4d_to_idx[mk] = mi
                        unique_mhc4d.append(mk)
                    cand_row_ids.append(r_i)
                    cand_pair_ids.append(pi)
                    cand_mhc4d_ids.append(mi)
                    c_cur += 1
                row_cand_spans.append((s0, c_cur))
            n_cands = c_cur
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
            if collated is not None:
                row_thermal_temp_c = collated.assays.row_thermal_temp_c
            else:
                raw_temps = [
                    ContinuousAssayModulator.extract_temperature_c(r.context) for r in rows
                ]
                if any(t is not None and abs(t - 37.0) > 1e-3 for t in raw_temps):
                    row_thermal_temp_c = torch.tensor(
                        [float("nan") if t is None else float(t) for t in raw_temps],
                        device=dev,
                        dtype=torch.float32,
                    )
            if collated is not None and collated.binding.cand_row_t is not None:
                cand_row_t = collated.binding.cand_row_t
                cand_pair_t = collated.binding.cand_pair_t
                cand_m4_t = collated.binding.cand_m4_t
            else:
                cand_row_t = torch.tensor(cand_row_ids, dtype=torch.long, device=dev)
                cand_pair_t = torch.tensor(cand_pair_ids, dtype=torch.long, device=dev)
                cand_m4_t = torch.tensor(cand_mhc4d_ids, dtype=torch.long, device=dev)

            # Stage 1: Intrinsic pMHC binding latent pmhc_binding_state [U_pair, d]
            binding_outputs = self._encode_binding_pairs(
                unique_pairs,
                enc_pooled,
                enc_states,
                collated_binding=collated.binding if collated is not None else None,
            )
            pmhc_binding_state_u = binding_outputs["z_bind"]
            kd_u_mu, kd_u_lv = self.canonical_kd_from_q0(binding_outputs)
            binding_outputs["log10_kd"] = kd_u_mu
            binding_outputs["log10_kd_logvar"] = kd_u_lv
            if (
                self.config.register_preserving_presentation
                and isinstance(binding_outputs.get("reg_cand_log_kd"), torch.Tensor)
                and isinstance(binding_outputs.get("boltzmann_fe"), torch.Tensor)
            ):
                kd_shift = (
                    kd_u_mu - binding_outputs["boltzmann_fe"].to(dtype=kd_u_mu.dtype)
                ).unsqueeze(-1)
                binding_outputs["reg_cand_log_kd_cal"] = (
                    binding_outputs["reg_cand_log_kd"].to(dtype=kd_u_mu.dtype) + kd_shift
                )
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
            mhc_surf_u: dict[str, torch.Tensor] | None = None
            if self.groove_surface_encoder is not None:
                if collated is not None and collated.binding.mhc4d_surf_aa_ids is not None:
                    mhc_surf_u = self.groove_surface_encoder.forward_collated(
                        collated.binding.mhc4d_surf_aa_ids,
                        collated.binding.mhc4d_surf_ins,
                        None,
                        dtype=dt,
                        top_drop_p=0.0,
                    )
                else:
                    mhc_surf_u = self.groove_surface_encoder(
                        [(m[0], m[1], None) for m in unique_mhc4d],
                        device=dev,
                        dtype=dt,
                        top_drop_p=0.0,
                    )
                g1_u = mhc_surf_u["z_g1"]
                g2_u = mhc_surf_u["z_g2"]
            else:
                g1_u = torch.stack([enc_pooled[m[0]] for m in unique_mhc4d], dim=0)
                g2_u = torch.stack([enc_pooled[m[1]] for m in unique_mhc4d], dim=0)
            mhc_ectodomain_state = self.mhc_g_proj(torch.cat([g1_u, g2_u], dim=-1))
            zero_d = torch.zeros((d,), device=dev, dtype=dt)
            if any(m[2] is not None for m in unique_mhc4d):
                s1_u = torch.stack(
                    [enc_pooled[m[2]] if m[2] else zero_d for m in unique_mhc4d], dim=0
                )
                hs1 = torch.tensor(
                    [1.0 if m[2] else 0.0 for m in unique_mhc4d], device=dev, dtype=dt
                ).unsqueeze(-1)
                mhc_ectodomain_state = mhc_ectodomain_state + hs1 * self.mhc_s1_proj(s1_u)
            if any(m[3] is not None for m in unique_mhc4d):
                s2_u = torch.stack(
                    [enc_pooled[m[3]] if m[3] else zero_d for m in unique_mhc4d], dim=0
                )
                hs2 = torch.tensor(
                    [1.0 if m[3] else 0.0 for m in unique_mhc4d], device=dev, dtype=dt
                ).unsqueeze(-1)
                mhc_ectodomain_state = mhc_ectodomain_state + hs2 * self.mhc_s2_proj(s2_u)

            # Stage 3: Surface Presentation = Causal Joint Log-Prob Anchor + Loading Residual
            c_zbind = pmhc_binding_state_u.index_select(0, cand_pair_t)
            c_zproc = cytosolic_processing_state.index_select(0, cand_row_t)
            c_zmhc = mhc_ectodomain_state.index_select(0, cand_m4_t)
            c_zctx = cellular_state.index_select(0, cand_row_t)
            c_kd = kd_u_mu.index_select(0, cand_pair_t)
            pair_op = binding_outputs.get("pair_open_prob")
            c_open = (
                pair_op.detach().index_select(0, cand_pair_t).to(dtype=dt)
                if isinstance(pair_op, torch.Tensor)
                else None
            )
            c_endog = (
                collated.binding.cand_is_endog.to(dtype=dt)
                if (collated is not None and collated.binding.cand_is_endog is not None)
                else torch.tensor(
                    [
                        0.0 if rows[ri].context.delivery in ("peptide", "preformed_pmhc") else 1.0
                        for ri in cand_row_ids
                    ],
                    device=dev,
                    dtype=dt,
                )
            )
            c_open_gate = (
                _hard_deadzone_open_gate(c_open)
                if (self.config.openness_gated_pres_ctx and c_open is not None)
                else c_open
            )
            if endolysosomal_processing_state is not None and self.dual_proc_gate is not None:
                c_zproc_e = endolysosomal_processing_state.index_select(0, cand_row_t)
                g_endo_raw = self.dual_proc_gate(torch.cat([c_zmhc, c_zctx], dim=-1))
                if self.config.openness_gated_pres_ctx and c_open_gate is not None:
                    # Exact 0.0 on closed grooves (<=0.15) and exact 1.0 on open grooves (>=0.85)
                    # so scale-invariant Adam cannot leak cytosolic B2M/TAP KOs into endosomal
                    # modules via 0.001 sigmoid tails; smooth learned blend in (0.15, 0.85).
                    op_g = c_open_gate.unsqueeze(-1)
                    in_mid = ((op_g > 0.0) & (op_g < 1.0)).to(dtype=dt)
                    g_endo_mid = torch.sigmoid(g_endo_raw.float()).to(dtype=dt)
                    g_endo = (1.0 - in_mid) * op_g + in_mid * (0.5 * op_g + 0.5 * g_endo_mid)
                else:
                    g_endo = torch.sigmoid(g_endo_raw).to(dtype=dt)
                c_zproc = (1.0 - g_endo) * c_zproc + g_endo * c_zproc_e
            # Gate endogenous processing features cleanly to 0 on exogenous peptide/pMHC delivery!
            c_zproc_eff = c_endog.unsqueeze(-1) * c_zproc
            z_pres_base = self.pres_interact(c_zbind, c_zproc_eff, c_zmhc)
            z_pres_closed = self.pres_ctx_mod(z_pres_base, c_zctx)
            if self.pres_ctx_mod_open is not None and c_open_gate is not None:
                z_pres_open = self.pres_ctx_mod_open(z_pres_base, c_zctx)
                op_w = c_open_gate.unsqueeze(-1)
                surface_presentation_state = (1.0 - op_w) * z_pres_closed + op_w * z_pres_open
            else:
                surface_presentation_state = z_pres_closed

            # Biophysical joint probability gating: non-binders cannot hijack top-0.1% tail!
            use_bag_langmuir = self._uses_bag_level_langmuir_floor()
            if (
                self.config.register_preserving_presentation
                and isinstance(binding_outputs.get("reg_cand_log_kd_cal"), torch.Tensor)
                and isinstance(binding_outputs.get("reg_cand_valid"), torch.Tensor)
                and isinstance(binding_outputs.get("reg_cand_feat"), torch.Tensor)
            ):
                c_bind_loading_logit, kd_center, proc_scale = (
                    self._compute_register_preserving_loading_logit(
                        binding_outputs["reg_cand_log_kd_cal"].index_select(0, cand_pair_t),
                        binding_outputs["reg_cand_valid"].index_select(0, cand_pair_t),
                        binding_outputs["reg_cand_feat"].index_select(0, cand_pair_t),
                        c_zmhc=c_zmhc,
                        c_zctx=c_zctx,
                        c_endog=c_endog,
                        c_open=c_open,
                        dtype=dt,
                        omit_background_floor=use_bag_langmuir,
                    )
                )
            else:
                c_bind_loading_logit, kd_center, proc_scale = self._compute_binding_loading_logit(
                    c_kd, c_open=c_open, dtype=dt, omit_background_floor=use_bag_langmuir
                )
            c_q1_cyto = processing_canon_logit.index_select(0, cand_row_t)
            if (
                self.config.openness_gated_pres_ctx
                and endolysosomal_processing_state is not None
                and c_open_gate is not None
            ):
                # Seal B2M/TAP cytosolic KO bleed onto open-groove Class II inside c_pres_phys!
                z_pe_all = self.proc_enzyme_node(endolysosomal_processing_state, z_enzyme)
                q1_endo_canon_mu, _ = self.readout(
                    z_pe_all, e_proc_canon_t, prior_bias=b_proc_canon_t
                )
                c_q1_endo = q1_endo_canon_mu.index_select(0, cand_row_t)
                c_q1 = (1.0 - c_open_gate) * c_q1_cyto + c_open_gate * c_q1_endo
            else:
                c_q1 = c_q1_cyto
            c_pres_phys = c_bind_loading_logit + (c_endog * proc_scale * F.logsigmoid(c_q1))
            erap_kd_center_out = kd_center
            if self.erap_kinetics is not None and erap_row_kinetics is not None:
                c_erap_open = _hard_deadzone_open_gate(c_open) if c_open is not None else None
                c_erap_out = self.erap_kinetics.score_candidates(
                    erap_row_kinetics,
                    cand_row_t=cand_row_t,
                    c_kd=c_kd,
                    kd_center=kd_center,
                    c_endog=c_endog,
                    c_open_gate=c_erap_open,
                )
                c_pres_phys = c_pres_phys + c_erap_out["delta_pres"]

            e_pres = self.output_types.embed_canonical("surface_presentation", device=dev, dtype=dt)
            e_pres_exp = e_pres.unsqueeze(0).expand(n_cands, -1)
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
            # Exogenous delivery bypasses endogenous APC loading residual (exact 0 flank leak)
            c_delta_wt = c_endog * c_delta_wt
            # Perturbation delta is EXACT 0.0 at WT, full KO range when perturbed
            c_delta_ctx = c_delta_all_raw - c_delta_wt_raw
            c_delta_load = c_delta_wt + c_delta_ctx
            c_delta_wt_out = c_delta_wt
            c_pres_spec = c_pres_phys + c_delta_load
            c_pres_phys_spec = c_pres_phys

            # Multi-allele bag aggregation across candidate MHC alleles
            bag_cnt = torch.zeros((n,), device=dev, dtype=dt).index_add_(
                0, cand_row_t, torch.ones((n_cands,), device=dev, dtype=dt)
            )
            agg_mode = str(self.config.bag_agg_mode)
            if self.allele_locus_expr_prior is not None:
                c_pres_locus_bias = self._compute_bag_centered_locus_bias(
                    mhc_ectodomain_state, cand_m4_t, cand_row_t, n, bag_cnt, record_reg=True
                )
                c_pres_agg = c_pres_spec + c_pres_locus_bias
                c_pres_phys_agg = c_pres_phys_spec + c_pres_locus_bias
            else:
                c_pres_agg = c_pres_spec
                c_pres_phys_agg = c_pres_phys_spec
            bag_p, w_p = _aggregate_allele_bag_logits(c_pres_agg, cand_row_t, n, bag_cnt, agg_mode)
            if use_bag_langmuir:
                bag_p = self._apply_bag_langmuir_floor(bag_p, dtype=dt)
                c_pres_mu = self._apply_bag_langmuir_floor(c_pres_spec, dtype=dt)
                c_pres_phys = self._apply_bag_langmuir_floor(c_pres_phys_spec, dtype=dt)
            else:
                c_pres_mu = c_pres_spec
            # Stage 1/3 two-state Boltzmann pMHC thermal survival S_rel(p, m; T) relative to 37 C
            # (0 GPU ops when all rows are 37 C or untagged; never capped by background floor!)
            c_thermal_log_surv, row_thermal_log_survival, w_p_therm = (
                self._apply_thermal_survival_to_bag(
                    row_thermal_temp_c=row_thermal_temp_c,
                    cand_row_t=cand_row_t,
                    cand_pair_t=cand_pair_t,
                    cand_m4_t=cand_m4_t,
                    c_pres_agg=c_pres_agg,
                    bag_cnt=bag_cnt,
                    n_bags=n,
                    binding_outputs=binding_outputs,
                    mhc_ectodomain_state=mhc_ectodomain_state,
                    dtype=dt,
                )
            )
            if c_thermal_log_surv is not None and row_thermal_log_survival is not None:
                bag_p = bag_p + row_thermal_log_survival
                c_pres_mu = c_pres_mu + c_thermal_log_surv
                if c_pres_phys is not None:
                    c_pres_phys = c_pres_phys + c_thermal_log_surv
                if w_p_therm is not None:
                    w_p = w_p_therm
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
            bag_pp, _ = _aggregate_allele_bag_logits(
                c_pres_phys_agg, cand_row_t, n, bag_cnt, agg_mode
            )
            if use_bag_langmuir:
                bag_pp = self._apply_bag_langmuir_floor(bag_pp, dtype=dt)
            if row_thermal_log_survival is not None:
                bag_pp = bag_pp + row_thermal_log_survival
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

        elution_rows: list[int] = []
        surface_quantity_rows: list[int] = []
        ms_flyability_rows: list[int] = []
        processing_rows: list[int] = []
        bulk_and_untyped_rows: list[int] = []
        ms_ion_mobility_rows: list[int] = []
        ms_quantity_rows: list[tuple[int, str]] = []
        elution_quantity_rows: list[tuple[int, str]] = []
        binding_and_stability_rows: list[int] = []
        nk_recognition_rows: list[tuple[int, str]] = []
        uncalibrated_pmhc_rows: list[int] = []
        exogenous_tcell_rows: list[tuple[int, str, bool]] = []
        endogenous_tcell_rows: list[tuple[int, str]] = []

        if collated is not None and collated.groups is not None:
            cg = collated.groups
            elution_rows = list(cg.elution_rows)
            surface_quantity_rows = list(cg.surface_quantity_rows)
            ms_flyability_rows = list(cg.ms_flyability_rows)
            processing_rows = list(cg.processing_rows)
            bulk_and_untyped_rows = list(cg.lab_bulk_rows) + list(cg.endog_bulk_rows)
            ms_ion_mobility_rows = list(cg.ms_ion_mobility_rows)
            ms_quantity_rows = list(cg.ms_quantity_rows)
            elution_quantity_rows = list(cg.elution_quantity_rows)
            binding_and_stability_rows = list(cg.binding_and_stability_rows)
            nk_recognition_rows = list(cg.nk_recognition_rows)
            uncalibrated_pmhc_rows = list(cg.uncalibrated_pmhc_rows)
            exogenous_tcell_rows = list(cg.exogenous_tcell_rows)
            endogenous_tcell_rows = list(cg.endogenous_tcell_rows)
        else:
            _bind_stab_eps = set(DEFAULT_BINDING_ENDPOINTS) | {
                "affinity_mixed",
                "half_life",
                "koff",
                "kon",
                "tm",
                "td50",
            }
            for r_i, row in enumerate(rows):
                ep = row.endpoint
                bc_q0 = row_best_q0[r_i]
                ms_p = row_ms_paradigms[r_i]
                # Explicit MHC-independent endpoint dispatch (never rerouted by optional MHC!)
                if ep.startswith("ms_quantity:"):
                    dom = ep.split(":", 1)[1].lower() if ":" in ep else ""
                    if dom.startswith(("retention_time", "rt")):
                        ms_quantity_rows.append((r_i, "ms_retention_time"))
                    elif dom.startswith(("ion_mobility", "im", "inv_k0")):
                        if self.im_phys_head is not None:
                            ms_ion_mobility_rows.append(r_i)
                        else:
                            ms_quantity_rows.append((r_i, "ms_ion_mobility"))
                    else:
                        ep_c = (
                            f"elution_quantity_{ms_p}" if ms_p != "unknown" else "elution_quantity"
                        )
                        ms_quantity_rows.append((r_i, ep_c))
                    continue
                if ep in (
                    "digest_observation",
                    "proteasome_observation",
                    "tap_transport",
                    "tap_ic50",
                ) or ep.startswith("digest_quantity:"):
                    processing_rows.append(r_i)
                    continue
                if ep in ("elution_processing_observation", "untyped_mhc_ms_observation"):
                    if bc_q0 >= 0:
                        raise ValueError(f"{ep} is allele-less and forbids MHC grooves")
                    bulk_and_untyped_rows.append(r_i)
                    continue
                if ep == "bulk_observation" or ep.startswith("bulk_quantity:"):
                    bulk_and_untyped_rows.append(r_i)
                    continue
                if ep == "ms_response":
                    ms_flyability_rows.append(r_i)
                    continue
                # Explicit MHC-requiring endpoint dispatch (fail clearly if MHC grooves are absent)
                if ep == "elution_observation":
                    if bc_q0 < 0:
                        raise ValueError(f"{ep} requires resolved MHC grooves")
                    elution_rows.append(r_i)
                elif ep.startswith("elution_quantity:"):
                    if bc_q0 < 0:
                        raise ValueError(f"{ep} requires resolved MHC grooves")
                    elution_quantity_rows.append((r_i, ms_p))
                elif ep.startswith("cellular_quantity:"):
                    if bc_q0 < 0:
                        raise ValueError(f"{ep} requires resolved MHC grooves")
                    surface_quantity_rows.append(r_i)
                elif ep in _bind_stab_eps:
                    if bc_q0 < 0:
                        raise ValueError(f"{ep} requires resolved MHC grooves")
                    binding_and_stability_rows.append(r_i)
                elif ep.startswith("pmhc_quantity:nk_"):
                    if bc_q0 < 0:
                        raise ValueError(f"{ep} requires resolved MHC grooves")
                    nk_recognition_rows.append((r_i, ep.split("pmhc_quantity:nk_", 1)[1]))
                elif ep.startswith("pmhc_quantity:"):
                    if bc_q0 < 0:
                        raise ValueError(f"{ep} requires resolved MHC grooves")
                    uncalibrated_pmhc_rows.append(r_i)
                elif ep in ("tcell_response", "tcr_binding", "tcr_response"):
                    if bc_q0 < 0:
                        raise ValueError(f"{ep} requires resolved MHC grooves")
                    fam = (
                        row.tcell_track.family
                        if row.tcell_track is not None
                        else ("tcr_binding" if ep == "tcr_binding" else "soluble_factor_release")
                    )
                    is_exog = (
                        ep == "tcr_binding"
                        or fam == "pmhc_multimer"
                        or row.context.delivery in ("peptide", "preformed_pmhc")
                    )
                    if is_exog:
                        add_exog = fam != "pmhc_multimer" and ep != "tcr_binding"
                        exogenous_tcell_rows.append((r_i, fam, add_exog))
                    else:
                        endogenous_tcell_rows.append((r_i, fam))
                else:
                    raise ValueError(f"unsupported endpoint for PrestoV8.forward_batch: {ep!r}")

        # Group 1: zero-cost direct gathers
        cg_opt = collated.groups if (collated is not None and collated.groups is not None) else None
        if elution_rows:
            ii = (
                cg_opt.elution_t
                if (cg_opt is not None and cg_opt.elution_t is not None)
                else torch.tensor(elution_rows, dtype=torch.long, device=dev)
            )
            idx_chunks.append(elution_rows)
            mu_chunks.append(elution_detection_logit.index_select(0, ii))
            lv_chunks.append(elution_detection_logvar.index_select(0, ii))
        if surface_quantity_rows:
            ii = (
                cg_opt.surface_quantity_t
                if (cg_opt is not None and cg_opt.surface_quantity_t is not None)
                else torch.tensor(surface_quantity_rows, dtype=torch.long, device=dev)
            )
            idx_chunks.append(surface_quantity_rows)
            mu_chunks.append(surface_presentation_logit.index_select(0, ii))
            lv_chunks.append(surface_presentation_logvar.index_select(0, ii))
        if ms_flyability_rows:
            ii = (
                cg_opt.ms_flyability_t
                if (cg_opt is not None and cg_opt.ms_flyability_t is not None)
                else torch.tensor(ms_flyability_rows, dtype=torch.long, device=dev)
            )
            idx_chunks.append(ms_flyability_rows)
            mu_chunks.append(ms_flyability_logit.index_select(0, ii))
            lv_chunks.append(ms_flyability_logvar.index_select(0, ii))
        if processing_rows:
            ii = (
                cg_opt.processing_t
                if (cg_opt is not None and cg_opt.processing_t is not None)
                else torch.tensor(processing_rows, dtype=torch.long, device=dev)
            )
            idx_chunks.append(processing_rows)
            mu_chunks.append(processing_logit.index_select(0, ii))
            lv_chunks.append(processing_logvar.index_select(0, ii))
        if bulk_and_untyped_rows:
            if cg_opt is not None:
                lab_bulk_rows = list(cg_opt.lab_bulk_rows)
                endog_bulk_rows = list(cg_opt.endog_bulk_rows)
            elif self.lab_digestion_head is not None:
                lab_bulk_rows = [
                    r_i
                    for r_i in bulk_and_untyped_rows
                    if (
                        rows[r_i].endpoint == "bulk_observation"
                        or rows[r_i].endpoint.startswith("bulk_quantity:")
                    )
                    and not is_mapp_proteasome_observation(rows[r_i])
                ]
                endog_bulk_rows = [
                    r_i
                    for r_i in bulk_and_untyped_rows
                    if not (
                        (
                            rows[r_i].endpoint == "bulk_observation"
                            or rows[r_i].endpoint.startswith("bulk_quantity:")
                        )
                        and not is_mapp_proteasome_observation(rows[r_i])
                    )
                ]
            else:
                lab_bulk_rows = []
                endog_bulk_rows = bulk_and_untyped_rows

            if lab_bulk_rows:
                assert self.lab_digestion_head is not None
                ii_lab = (
                    cg_opt.lab_bulk_t
                    if (cg_opt is not None and cg_opt.lab_bulk_t is not None)
                    else torch.tensor(lab_bulk_rows, dtype=torch.long, device=dev)
                )
                if collated is not None and collated.junctions.lab_digestion is not None:
                    lab_mu, lab_lv = self.lab_digestion_head.forward_tensors(
                        collated.junctions.lab_digestion, dtype=dt
                    )
                else:
                    lab_mu, lab_lv = self.lab_digestion_head.forward_observations(
                        [rows[r_i] for r_i in lab_bulk_rows], device=dev, dtype=dt
                    )
                idx_chunks.append(lab_bulk_rows)
                mu_chunks.append(lab_mu + ms_flyability_logit.index_select(0, ii_lab))
                lv_chunks.append(0.5 * (lab_lv + ms_flyability_logvar.index_select(0, ii_lab)))

            if endog_bulk_rows:
                ii = (
                    cg_opt.endog_bulk_t
                    if (cg_opt is not None and cg_opt.endog_bulk_t is not None)
                    else torch.tensor(endog_bulk_rows, dtype=torch.long, device=dev)
                )
                idx_chunks.append(endog_bulk_rows)
                # Route untyped Class II MS through endolysosomal processing when dual processing is
                # active, keeping Class I untyped MS and MAPP proteasome IP on cytosolic processing!
                c2_m_pre = cg_opt.endog_bulk_c2_mask if cg_opt is not None else None
                if endolysosomal_processing_state is not None and c2_m_pre is not None:
                    z_pe_sub = self.proc_enzyme_node(
                        endolysosomal_processing_state.index_select(0, ii),
                        z_enzyme.index_select(0, ii),
                    )
                    q1_e_mu, q1_e_lv = self.readout(
                        z_pe_sub,
                        e_proc_cleave.unsqueeze(0).expand(len(endog_bulk_rows), -1),
                        prior_bias=b_proc_cleave.unsqueeze(0).expand(len(endog_bulk_rows)),
                    )
                    q1_b_mu = torch.where(c2_m_pre, q1_e_mu, processing_logit.index_select(0, ii))
                    q1_b_lv = torch.where(c2_m_pre, q1_e_lv, processing_logvar.index_select(0, ii))
                elif endolysosomal_processing_state is not None and cg_opt is None:
                    is_untyped_c2 = [
                        rows[r_i].endpoint == "untyped_mhc_ms_observation"
                        and str(
                            (rows[r_i].provenance or {}).get("processing_mhc_class") or ""
                        ).upper()
                        == "II"
                        for r_i in endog_bulk_rows
                    ]
                    if any(is_untyped_c2):
                        z_pe_sub = self.proc_enzyme_node(
                            endolysosomal_processing_state.index_select(0, ii),
                            z_enzyme.index_select(0, ii),
                        )
                        q1_e_mu, q1_e_lv = self.readout(
                            z_pe_sub,
                            e_proc_cleave.unsqueeze(0).expand(len(endog_bulk_rows), -1),
                            prior_bias=b_proc_cleave.unsqueeze(0).expand(len(endog_bulk_rows)),
                        )
                        c2_m = torch.tensor(is_untyped_c2, dtype=torch.bool, device=dev)
                        q1_b_mu = torch.where(c2_m, q1_e_mu, processing_logit.index_select(0, ii))
                        q1_b_lv = torch.where(c2_m, q1_e_lv, processing_logvar.index_select(0, ii))
                    else:
                        q1_b_mu = processing_logit.index_select(0, ii)
                        q1_b_lv = processing_logvar.index_select(0, ii)
                else:
                    q1_b_mu = processing_logit.index_select(0, ii)
                    q1_b_lv = processing_logvar.index_select(0, ii)
                mu_chunks.append(q1_b_mu + ms_flyability_logit.index_select(0, ii))
                lv_chunks.append(0.5 * (q1_b_lv + ms_flyability_logvar.index_select(0, ii)))

        # Group 2: batched MHC-free MS physics / intensity
        if ms_ion_mobility_rows:
            assert self.im_phys_head is not None
            ii = (
                collated.groups.ms_ion_mobility_t
                if (
                    collated is not None
                    and collated.groups is not None
                    and collated.groups.ms_ion_mobility_t is not None
                )
                else torch.tensor(ms_ion_mobility_rows, dtype=torch.long, device=dev)
            )
            phi_im = (
                collated.assays.im_phys_feats.to(dtype=dt)
                if (collated is not None and collated.assays.im_phys_feats is not None)
                else torch.tensor(
                    [
                        _peptide_im_physics_features(rows[r_i].peptide, row_eff_charges[r_i])
                        for r_i in ms_ion_mobility_rows
                    ],
                    device=dev,
                    dtype=dt,
                )
            )
            im_mu, im_lv = self.im_phys_head(
                peptide_ms_state.index_select(0, ii), phi_im, e_ms_mod.index_select(0, ii)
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
                        "ms_assay_uniq_keys": (
                            collated.assays.ms_assay_uniq_keys if collated is not None else None
                        ),
                        "row_ms_assay_ids": (
                            collated.assays.row_ms_assay_ids if collated is not None else None
                        ),
                        "row_ms_assays": (
                            tuple(r.context.ms_assay for r in rows) if collated is None else None
                        ),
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
                    if (
                        self.config.register_preserving_presentation
                        and isinstance(bo.get("reg_cand_log_kd"), torch.Tensor)
                        and isinstance(bo.get("reg_cand_valid"), torch.Tensor)
                        and isinstance(bo.get("reg_cand_feat"), torch.Tensor)
                        and isinstance(bo.get("boltzmann_fe"), torch.Tensor)
                    ):
                        kd_sh = (kd_c - bo["boltzmann_fe"].to(dtype=kd_c.dtype)).unsqueeze(-1)
                        rkd_t = bo["reg_cand_log_kd"].to(dtype=kd_c.dtype) + kd_sh
                        rval_t = bo["reg_cand_valid"]
                        rfeat_t = bo["reg_cand_feat"]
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
            if (
                self.config.register_preserving_presentation
                and isinstance(binding_out.get("reg_cand_log_kd"), torch.Tensor)
                and isinstance(binding_out.get("reg_cand_valid"), torch.Tensor)
                and isinstance(binding_out.get("reg_cand_feat"), torch.Tensor)
                and isinstance(binding_out.get("boltzmann_fe"), torch.Tensor)
            ):
                kd_sh = (kd_u_mu - binding_out["boltzmann_fe"].to(dtype=kd_u_mu.dtype)).unsqueeze(
                    -1
                )
                reg_kd_u = binding_out["reg_cand_log_kd"].to(dtype=kd_u_mu.dtype) + kd_sh
                reg_val_u = binding_out["reg_cand_valid"]
                reg_feat_u = binding_out["reg_cand_feat"]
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
            m_sl = int(sl_pair.numel())
            c_zbind = _z_bind_u.index_select(0, sl_pair)
            c_zproc = _z_proc_cyto.index_select(0, sl_dctx)
            c_zmhc = _mhc_ecto_u.index_select(0, sl_m4)
            c_zctx = _z_ctx_dctx.index_select(0, sl_dctx)
            c_kd = _kd_u_mu.index_select(0, sl_pair)
            c_endog = dctx_endog_dt.index_select(0, sl_dctx)
            c_open = pair_op_det.index_select(0, sl_pair) if pair_op_det is not None else None
            c_open_gate = (
                _hard_deadzone_open_gate(c_open)
                if (self.config.openness_gated_pres_ctx and c_open is not None)
                else c_open
            )
            if z_proc_endo_dctx is not None and self.dual_proc_gate is not None:
                c_zproc_e = z_proc_endo_dctx.index_select(0, sl_dctx)
                g_endo_raw = self.dual_proc_gate(torch.cat([c_zmhc, c_zctx], dim=-1))
                if self.config.openness_gated_pres_ctx and c_open_gate is not None:
                    op_g = c_open_gate.unsqueeze(-1)
                    in_mid = ((op_g > 0.0) & (op_g < 1.0)).to(dtype=dt)
                    g_endo_mid = torch.sigmoid(g_endo_raw.float()).to(dtype=dt)
                    g_endo = (1.0 - in_mid) * op_g + in_mid * (0.5 * op_g + 0.5 * g_endo_mid)
                else:
                    g_endo = torch.sigmoid(g_endo_raw).to(dtype=dt)
                c_zproc = (1.0 - g_endo) * c_zproc + g_endo * c_zproc_e

            c_zproc_eff = c_endog.unsqueeze(-1) * c_zproc
            z_pres_base = self.pres_interact(c_zbind, c_zproc_eff, c_zmhc)
            z_pres_closed = self.pres_ctx_mod(z_pres_base, c_zctx)
            if self.pres_ctx_mod_open is not None and c_open_gate is not None:
                z_pres_open = self.pres_ctx_mod_open(z_pres_base, c_zctx)
                op_w = c_open_gate.unsqueeze(-1)
                z_pres_state = (1.0 - op_w) * z_pres_closed + op_w * z_pres_open
            else:
                z_pres_state = z_pres_closed

            use_bag_langmuir_sb = self._uses_bag_level_langmuir_floor()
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
                        dtype=dt,
                        omit_background_floor=use_bag_langmuir_sb,
                    )
                )
            else:
                c_bind_loading_logit, kd_center, proc_scale = self._compute_binding_loading_logit(
                    c_kd, c_open=c_open, dtype=dt, omit_background_floor=use_bag_langmuir_sb
                )

            c_q1_cyto = _q1_cyto_dctx.index_select(0, sl_dctx)
            if q1_endo_dctx is not None and c_open_gate is not None:
                c_q1 = (1.0 - c_open_gate) * c_q1_cyto + c_open_gate * q1_endo_dctx.index_select(
                    0, sl_dctx
                )
            else:
                c_q1 = c_q1_cyto
            c_pres_phys = c_bind_loading_logit + (c_endog * proc_scale * F.logsigmoid(c_q1))
            if self.erap_kinetics is not None and erap_dctx_kin is not None:
                c_erap_open = _hard_deadzone_open_gate(c_open) if c_open is not None else None
                erap_cand_t = (
                    erap_dctx_idx.index_select(0, sl_dctx) if erap_dctx_idx is not None else sl_dctx
                )
                c_erap_out = self.erap_kinetics.score_candidates(
                    erap_dctx_kin,
                    cand_row_t=erap_cand_t,
                    c_kd=c_kd,
                    kd_center=kd_center,
                    c_endog=c_endog,
                    c_open_gate=c_erap_open,
                )
                c_pres_phys = c_pres_phys + c_erap_out["delta_pres"]

            e_pres_exp = e_pres.unsqueeze(0).expand(m_sl, -1)
            c_delta_wt_raw, _ = self.readout(z_pres_base, e_pres_exp)
            c_delta_all_raw, _ = self.readout(z_pres_state, e_pres_exp)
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
            return c_pres_phys + c_delta_wt + c_delta_ctx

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
        ms_det_dms, _ = self.readout(
            z_ms_d.index_select(0, sb_d.dms_decoy_idx),
            e_ms_base_main.index_select(0, dms_row_idx),
            e_ms_mod_main.index_select(0, dms_row_idx) + e_ms_chg_main.index_select(0, dms_row_idx),
            mod_bound=1.5,
            prior_bias=b_ms_base_main.index_select(0, dms_row_idx),
        )
        if self.ms_biophys_layer is not None:
            dms_peps = [
                sb_d.decoy_peptides[int(i)] for i in sb_d.dms_decoy_idx.detach().cpu().tolist()
            ]
            uk = cache.get("ms_assay_uniq_keys")
            r_ma_ids = cache.get("row_ms_assay_ids")
            if uk is not None and isinstance(r_ma_ids, torch.Tensor):
                dms_bio = self.ms_biophys_layer.forward_collated(
                    dms_peps,
                    uk,
                    r_ma_ids.index_select(0, dms_row_idx),
                    device=dev,
                    dtype=dt,
                )
            else:
                r_ma_raw = cache.get("row_ms_assays") or ()
                dms_rows_cpu = dms_row_idx.detach().cpu().tolist()
                dms_bio = self.ms_biophys_layer.forward_batch_flat(
                    [
                        (dms_peps[k_i], r_ma_raw[int(r_i)] if int(r_i) < len(r_ma_raw) else None)
                        for k_i, r_i in enumerate(dms_rows_cpu)
                    ],
                    device=dev,
                    dtype=dt,
                )
            ms_det_dms = ms_det_dms + 2.0 * torch.tanh(dms_bio / 2.0)

        # 7. Exact multi-allele bag aggregation into [N_pos, K_neg] + additive MS detection logit
        n_pos = int(sb_d.pos_row_indices.numel())
        k_neg = int(sb_d.k_neg)
        n_slots = n_pos * k_neg
        flat_slot = sb_d.cand_pos_slot * k_neg + sb_d.cand_neg_slot
        cand_pres = c_pres_mu.index_select(0, sb_d.cand_pres_idx)
        bag_cnt = torch.zeros((n_slots,), device=dev, dtype=dt).index_add_(
            0, flat_slot, torch.ones_like(cand_pres)
        )
        if self.allele_locus_expr_prior is not None:
            cand_m4_neg = p_m4.index_select(0, sb_d.cand_pres_idx)
            b_rel_neg = self._compute_bag_centered_locus_bias(
                mhc_ecto_u, cand_m4_neg, flat_slot, n_slots, bag_cnt
            )
            cand_pres_agg = cand_pres + b_rel_neg
        else:
            cand_pres_agg = cand_pres
        bag_p_neg, _ = _aggregate_allele_bag_logits(
            cand_pres_agg, flat_slot, n_slots, bag_cnt, str(self.config.bag_agg_mode)
        )
        use_bag_langmuir_neg = self._uses_bag_level_langmuir_floor()
        if use_bag_langmuir_neg:
            bag_p_neg = self._apply_bag_langmuir_floor(bag_p_neg, dtype=dt)
        cached_temps = cache.get("row_thermal_temp_c")
        if isinstance(cached_temps, torch.Tensor):
            slot_temp_c = (
                cached_temps.index_select(0, sb_d.pos_row_indices)
                .unsqueeze(1)
                .expand(n_pos, k_neg)
                .reshape(n_slots)
            )
            _, bag_shift_neg, _ = self._apply_thermal_survival_to_bag(
                row_thermal_temp_c=slot_temp_c,
                cand_row_t=flat_slot,
                cand_pair_t=p_pair.index_select(0, sb_d.cand_pres_idx),
                cand_m4_t=p_m4.index_select(0, sb_d.cand_pres_idx),
                c_pres_agg=cand_pres_agg,
                bag_cnt=bag_cnt,
                n_bags=n_slots,
                binding_outputs={
                    "z_bind": z_bind_u,
                    "log10_kd": kd_u_mu,
                    "pair_open_prob": pair_op,
                },
                mhc_ectodomain_state=mhc_ecto_u,
                dtype=dt,
            )
            if bag_shift_neg is not None:
                bag_p_neg = bag_p_neg + bag_shift_neg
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
        """Run deterministic eval-mode panel prediction and also return the underlying batch dict.

        Snapshots every submodule's ``.training`` flag on entry, switches to eval mode for
        deterministic inference, and restores exact per-submodule flags in ``finally:`` so
        mixed-mode models and exception paths never mutate submodule training states.
        """
        if not rows:
            return [], {"n": 0}
        prev_modes = [(mod, mod.training) for mod in self.modules()]
        self.eval()
        try:
            return self._predict_panel_eval_body(rows, receptors=receptors)
        finally:
            for mod, was_tr in prev_modes:
                mod.training = was_tr

    def predict_panel(
        self,
        rows: Sequence[Observation],
        *,
        receptors: Sequence[str | ReceptorInput] = STANDARD_RECEPTOR_BUNDLE,
        batch_size: int | None = None,
        use_autocast: bool = False,
    ) -> list[dict[str, Any]]:
        """Generate the complete simultaneous biological + assay output panel for every input row.

        Runs deterministically in evaluation mode while preserving exact per-submodule
        ``.training`` flags on exit (including on exceptions). Automatically chunks large
        row lists using ``HardwareRuntimePlanner.plan_inference`` with OOM backoff.

        Every row receives all causal outputs in one pass:
          - ``binding``: canonical Kd, IC50, Kd, EC50, qualitative binding
          - ``stability``: half_life, koff, kon, Tm (°C), Td50 (°C)
          - ``processing``: enzymatic cleavage (row enzyme) & TAP transport
          - ``ms``: strictly MHC-free peptide MS detectability & bulk proteomics observation
          - ``presentation``: APC surface presentation, physics anchor, APC MS obs, cellular qty
          - ``receptors``: MHC x coreceptor/NK docking, innate/population immunogenicity given
            coreceptor (all 4 T-cell assay families), and paired pMHC:TCR binding & response
          - ``groove_geometry``: learned continuous groove parameters & core span (when present)
        """
        if not rows:
            return []
        inf_plan = HardwareRuntimePlanner.plan_inference(self)
        cur_bs = (
            max(1, int(batch_size))
            if (batch_size is not None and int(batch_size) > 0)
            else max(1, int(inf_plan.panel_batch_size))
        )
        out_panels: list[dict[str, Any]] = []
        pos = 0
        n_total = len(rows)
        while pos < n_total:
            end = min(n_total, pos + cur_bs)
            try:
                if use_autocast:
                    with torch.inference_mode(), inf_plan.autocast_context(enabled=True):
                        chunk_panels, _ = self._predict_panel_with_batch(
                            rows[pos:end], receptors=receptors
                        )
                else:
                    chunk_panels, _ = self._predict_panel_with_batch(
                        rows[pos:end], receptors=receptors
                    )
                out_panels.extend(chunk_panels)
                pos = end
            except (torch.OutOfMemoryError, RuntimeError) as exc:
                if (
                    not isinstance(exc, torch.OutOfMemoryError)
                    and "out of memory" not in str(exc).lower()
                ) or cur_bs <= 1:
                    raise
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                cur_bs = max(1, cur_bs // 2)
        return out_panels

    def _predict_panel_eval_body(
        self,
        rows: Sequence[Observation],
        *,
        receptors: Sequence[str | ReceptorInput] = STANDARD_RECEPTOR_BUNDLE,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        b = self.forward_batch(rows, receptors=receptors, compute_receptors=True)
        dev = next(self.parameters()).device
        dt = next(self.parameters()).dtype
        q0 = b["q0"]
        z_mhc_u: torch.Tensor | None = b.get("z_mhc_u")
        z_mhc_q5_u: torch.Tensor | None = b.get("z_mhc_q5_u")
        rim_bank_u: torch.Tensor | None = b.get("rim_bank_u")
        rim_pad_u: torch.Tensor | None = b.get("rim_pad_u")
        z_pres_c: torch.Tensor | None = b.get("z_pres_c")
        z_proc_ctx: torch.Tensor = b["z_proc_ctx"]
        z_proc_n_ctx: torch.Tensor = b["z_proc_n_ctx"]
        z_proc_c_ctx: torch.Tensor = b["z_proc_c_ctx"]
        row_cr_vecs: Sequence[torch.Tensor] = b["row_cr_vecs"]
        enc_pooled: Mapping[str, torch.Tensor] = b["enc_pooled"]
        enc_states: Mapping[str, torch.Tensor] | None = b.get("enc_states")
        if enc_states is None and any(r.tcr_a or r.tcr_b for r in rows):
            tcr_seqs = [s for r in rows for s in (r.tcr_a, r.tcr_b) if s]
            _, enc_states = self._encode_all(tcr_seqs)

        # Canonical MHC-free processing enzyme readouts (Class I cytosolic/ER, cross-presentation
        # IRAP, and Class II endolysosomal cathepsins/legumain): batch-encode once per call!
        z_proc_endo_ctx: torch.Tensor | None = b.get("endolysosomal_processing_state")
        endo_panel_enzymes: tuple[str, ...] = (
            ("cathepsin_s", "cathepsin_l", "cathepsin_b", "cathepsin_d", "legumain")
            if z_proc_endo_ctx is not None
            else ()
        )
        panel_enzymes = (
            "proteasome_20s",
            "immunoproteasome_20s",
            "erap1",
            "erap2",
            "irap",
            "tap",
            *endo_panel_enzymes,
        )
        enz_chunks_map = {en: resolve_enzyme_sequences(en) for en in panel_enzymes}
        enz_missing = list(
            dict.fromkeys(
                c for ch in enz_chunks_map.values() for c in ch if c and c not in enc_pooled
            )
        )
        if enz_missing:
            enz_pool, _ = self._encode_all((), aux_seqs=enz_missing)
            enz_lookup: dict[str, torch.Tensor] = {**enc_pooled, **enz_pool}
        else:
            enz_lookup = dict(enc_pooled)
        def_e = self.default_enzyme_vec.to(device=dev, dtype=dt)
        enz_vecs: dict[str, torch.Tensor] = {}
        for en, ch in enz_chunks_map.items():
            ev = self.ctx_encoder._pool_protein_chunks(ch, enz_lookup)
            enz_vecs[en] = (
                (ev.to(device=dev, dtype=dt) if ev is not None else def_e)
                .unsqueeze(0)
                .expand(len(rows), -1)
            )

        e_clv_p = self.output_types.embed_canonical("processing_cleavage", device=dev, dtype=dt)
        e_clv_n_p = self.output_types.embed_canonical("processing_cleavage_n", device=dev, dtype=dt)
        e_clv_c_p = self.output_types.embed_canonical("processing_cleavage_c", device=dev, dtype=dt)
        e_trans = self.output_types.embed_canonical("processing_transport", device=dev, dtype=dt)
        e_tap_ic50_p = self.output_types.embed_canonical("tap_ic50", device=dev, dtype=dt)
        b_tap_ic50_p = self.output_types.prior_bias("tap_ic50", device=dev, dtype=dt)
        e_endog_p = self.output_types.embed_canonical(
            "endogenous_processing_score", device=dev, dtype=dt
        )
        n_rows_p = len(rows)

        def _proc_ro(
            z_p: torch.Tensor,
            enz_k: str,
            e_out: torch.Tensor,
            pb: torch.Tensor | float = 0.0,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            z_pe = self.proc_enzyme_node(z_p, enz_vecs[enz_k])
            return self.readout(z_pe, e_out.unsqueeze(0).expand(n_rows_p, -1), prior_bias=pb)

        c20s_exc = _proc_ro(z_proc_ctx, "proteasome_20s", e_clv_p)
        c20s_n = _proc_ro(z_proc_n_ctx, "proteasome_20s", e_clv_n_p)
        c20s_c = _proc_ro(z_proc_c_ctx, "proteasome_20s", e_clv_c_p)
        i20s_exc = _proc_ro(z_proc_ctx, "immunoproteasome_20s", e_clv_p)
        i20s_n = _proc_ro(z_proc_n_ctx, "immunoproteasome_20s", e_clv_n_p)
        i20s_c = _proc_ro(z_proc_c_ctx, "immunoproteasome_20s", e_clv_c_p)
        erap1_trim = _proc_ro(z_proc_n_ctx, "erap1", e_clv_n_p)
        erap2_trim = _proc_ro(z_proc_n_ctx, "erap2", e_clv_n_p)
        irap_trim = _proc_ro(z_proc_n_ctx, "irap", e_clv_n_p)
        endo_enzyme_preds: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        if z_proc_endo_ctx is not None:
            for en_k in endo_panel_enzymes:
                endo_enzyme_preds[f"{en_k}_cleavage"] = _proc_ro(z_proc_endo_ctx, en_k, e_clv_p)

        erap_panel_ro: dict[str, torch.Tensor] | None = None
        erap_rk = b.get("erap_row_kinetics")
        if self.erap_kinetics is not None and isinstance(erap_rk, dict):
            has_best = q0 is not None and any(bc >= 0 for bc in b["row_best_q0"])
            if has_best and q0 is not None:
                best_kds: list[torch.Tensor] = []
                best_ops: list[torch.Tensor] = []
                pair_op_all = q0.get("pair_open_prob")
                kd_all = q0["log10_kd"]
                kdc_raw = b.get("erap_kd_center")
                kdc_scalar = (
                    kdc_raw.mean()
                    if isinstance(kdc_raw, torch.Tensor)
                    else self.pres_kd_center.to(device=dev, dtype=dt)
                )
                for bc_i in b["row_best_q0"]:
                    if bc_i >= 0:
                        pi_i = b["cand_pair_ids"][bc_i]
                        best_kds.append(kd_all[pi_i])
                        if isinstance(pair_op_all, torch.Tensor):
                            best_ops.append(_hard_deadzone_open_gate(pair_op_all[pi_i]))
                        else:
                            best_ops.append(torch.zeros((), device=dev, dtype=dt))
                    else:
                        best_kds.append(kdc_scalar)
                        best_ops.append(torch.ones((), device=dev, dtype=dt))
                row_endog_t = torch.tensor(
                    [
                        0.0 if r.context.delivery in ("peptide", "preformed_pmhc") else 1.0
                        for r in rows
                    ],
                    device=dev,
                    dtype=dt,
                )
                erap_panel_ro = self.erap_kinetics.compute_panel_readouts(
                    erap_rk,
                    best_cand_kd=torch.stack(best_kds, dim=0),
                    kd_center=kdc_scalar,
                    best_open_gate=torch.stack(best_ops, dim=0),
                    row_endog=row_endog_t,
                )
            else:
                erap_panel_ro = self.erap_kinetics.compute_panel_readouts(erap_rk)
        trans_mu, trans_lv = _proc_ro(z_proc_ctx, "tap", e_trans)
        tap_ic50_mu, tap_ic50_lv = _proc_ro(z_proc_ctx, "tap", e_tap_ic50_p, b_tap_ic50_p)
        endog_res_mu, endog_res_lv = self.readout(
            z_proc_ctx, e_endog_p.unsqueeze(0).expand(n_rows_p, -1)
        )
        ep_w = F.softplus(self.endog_proc_weights_raw).to(device=dev, dtype=dt)
        ep_w = ep_w / ep_w.sum().clamp_min(1e-6)
        endog_proc_mu = (
            ep_w[0] * c20s_c[0]
            + ep_w[1] * trans_mu
            + ep_w[2] * erap1_trim[0]
            + self.endog_proc_res_scale.to(device=dev, dtype=dt) * endog_res_mu
        )
        endog_proc_lv = (c20s_c[1] + trans_lv + erap1_trim[1] + endog_res_lv) * 0.25

        z_pop_tcr = self.tcr_attn.population_repertoire_tcr.to(device=dev, dtype=dt)
        dock_unique: Mapping[str, torch.Tensor] = b["dock_unique"]
        z_ms_all: torch.Tensor = b["z_ms"]
        e_ms_mod_all: torch.Tensor = b["e_ms_mod"]
        e_ms_charge_all: torch.Tensor = b["e_ms_charge"]

        def _ms_head_batch(ep_name: str) -> tuple[torch.Tensor, torch.Tensor]:
            return self._readout_ms_head(z_ms_all, ep_name, e_ms_mod_all, e_ms_charge_all)

        ms_det_dda = _ms_head_batch("ms_detectability_dda")
        ms_det_dia = _ms_head_batch("ms_detectability_dia")
        ms_det_targ = _ms_head_batch("ms_detectability_targeted")
        ms_int_dda = _ms_head_batch("elution_quantity_dda")
        ms_int_dia = _ms_head_batch("elution_quantity_dia")
        ms_int_targ = _ms_head_batch("elution_quantity_targeted")
        ms_rt = _ms_head_batch("ms_retention_time")
        if self.im_phys_head is not None:
            phi_im_all = torch.tensor(
                [
                    _peptide_im_physics_features(r.peptide, _extract_precursor_charge(r))
                    for r in rows
                ],
                device=dev,
                dtype=dt,
            )
            ms_im = self.im_phys_head(z_ms_all, phi_im_all, e_ms_mod_all)
        else:
            ms_im = _ms_head_batch("ms_ion_mobility")
        reg_cpu = _extract_reg_info_cpu(q0)
        lab_panel_pair: tuple[torch.Tensor, torch.Tensor] | None = (
            self.lab_digestion_head.forward_observations(rows, device=dev, dtype=dt)
            if self.lab_digestion_head is not None
            else None
        )

        panels: list[dict[str, Any]] = []
        for i, row in enumerate(rows):
            bc_q0 = b["row_best_q0"][i]
            bc_sf = b["row_best_sf"][i]
            ms_pair = (b["ms_det_mu"][i], b["ms_det_log_var"][i])
            cleave_pair = (b["q1_mu"][i], b["q1_log_var"][i])
            if lab_panel_pair is not None and not is_mapp_proteasome_observation(row):
                bulk_pair = (
                    lab_panel_pair[0][i] + b["ms_det_mu"][i],
                    0.5 * (lab_panel_pair[1][i] + b["ms_det_log_var"][i]),
                )
            else:
                bulk_pair = (
                    b["q1_mu"][i] + b["ms_det_mu"][i],
                    0.5 * (b["q1_log_var"][i] + b["ms_det_log_var"][i]),
                )
            panel: dict[str, Any] = {
                "observation_id": row.observation_id,
                "binding": None,
                "stability": None,
                "processing": {
                    "cleavage": cleave_pair,
                    "cleavage_n_term": (b["q1_n_mu"][i], b["q1_n_log_var"][i]),
                    "cleavage_c_term": (b["q1_c_mu"][i], b["q1_c_log_var"][i]),
                    **(
                        {"lab_digestion": (lab_panel_pair[0][i], lab_panel_pair[1][i])}
                        if lab_panel_pair is not None
                        else {}
                    ),
                    "proteasome_20s": (c20s_exc[0][i], c20s_exc[1][i]),
                    "proteasome_20s_n_term": (c20s_n[0][i], c20s_n[1][i]),
                    "proteasome_20s_c_term": (c20s_c[0][i], c20s_c[1][i]),
                    "immunoproteasome_20s": (i20s_exc[0][i], i20s_exc[1][i]),
                    "immunoproteasome_20s_n_term": (i20s_n[0][i], i20s_n[1][i]),
                    "immunoproteasome_20s_c_term": (i20s_c[0][i], i20s_c[1][i]),
                    "erap1_trimming": (erap1_trim[0][i], erap1_trim[1][i]),
                    "erap2_trimming": (erap2_trim[0][i], erap2_trim[1][i]),
                    "irap_trimming": (irap_trim[0][i], irap_trim[1][i]),
                    "transport": (trans_mu[i], trans_lv[i]),
                    "tap_transport": (trans_mu[i], trans_lv[i]),
                    "tap_ic50": (tap_ic50_mu[i], tap_ic50_lv[i]),
                    "endogenous_processing_score": (endog_proc_mu[i], endog_proc_lv[i]),
                    **{k_en: (v_en[0][i], v_en[1][i]) for k_en, v_en in endo_enzyme_preds.items()},
                    **(
                        {
                            "erap1_trimming_rate": erap_panel_ro["erap1_trimming_rate"][i],
                            "erap2_trimming_rate": erap_panel_ro["erap2_trimming_rate"][i],
                            "erap1_epitope_generation": erap_panel_ro["erap1_epitope_generation"][
                                i
                            ],
                            "erap2_epitope_generation": erap_panel_ro["erap2_epitope_generation"][
                                i
                            ],
                            "erap_epitope_generation": erap_panel_ro["erap_epitope_generation"][i],
                            **(
                                {
                                    "erap_overtrimming_survival": erap_panel_ro[
                                        "erap_overtrimming_survival"
                                    ][i],
                                    "erap1_ko_presentation_delta": erap_panel_ro[
                                        "erap1_ko_presentation_delta"
                                    ][i],
                                    "erap2_ko_presentation_delta": erap_panel_ro[
                                        "erap2_ko_presentation_delta"
                                    ][i],
                                }
                                if bc_q0 >= 0 and "erap_overtrimming_survival" in erap_panel_ro
                                else {}
                            ),
                        }
                        if erap_panel_ro is not None
                        else {}
                    ),
                },
                "ms": {
                    "peptide_detectability": ms_pair,
                    "detectability_dda": (ms_det_dda[0][i], ms_det_dda[1][i]),
                    "detectability_dia": (ms_det_dia[0][i], ms_det_dia[1][i]),
                    "detectability_targeted": (ms_det_targ[0][i], ms_det_targ[1][i]),
                    "intensity_bias_dda": (ms_int_dda[0][i], ms_int_dda[1][i]),
                    "intensity_bias_dia": (ms_int_dia[0][i], ms_int_dia[1][i]),
                    "intensity_bias_targeted": (ms_int_targ[0][i], ms_int_targ[1][i]),
                    "retention_time": (ms_rt[0][i], ms_rt[1][i]),
                    "ion_mobility": (ms_im[0][i], ms_im[1][i]),
                    "bulk_observation": bulk_pair,
                },
                "presentation": None,
                "receptors": None,
                "binding_register": None,
                "groove_geometry": None,
            }
            if bc_q0 < 0 or q0 is None or z_mhc_u is None or z_pres_c is None:
                panels.append(panel)
                continue

            pi_q0 = b["cand_pair_ids"][bc_q0]
            mi_q0 = b["cand_mhc4d_ids"][bc_q0]
            pi_sf = b["cand_pair_ids"][bc_sf]
            mi_sf = b["cand_mhc4d_ids"][bc_sf]
            z_b_q0 = q0["z_bind"][pi_q0]
            z_m_q0 = z_mhc_u[mi_q0]
            z_b_sf = q0["z_bind"][pi_sf]
            z_m_sf = z_mhc_u[mi_sf]
            z_cr = row_cr_vecs[i]

            e_cont = self.output_types.embed_continuous(row.context, device=dev, dtype=dt)

            # Binding panel (canonical + assay-modulated endpoints + V8.6 physical assay heads)
            pair_op_p = q0.get("pair_open_prob")
            op_q0 = pair_op_p[pi_q0].detach() if isinstance(pair_op_p, torch.Tensor) else None
            pair_bfe_p = q0.get("boltzmann_fe")
            bfe_q0 = pair_bfe_p[pi_q0] if isinstance(pair_bfe_p, torch.Tensor) else None
            binding_d: dict[str, tuple[torch.Tensor, torch.Tensor]] = {
                "canonical_kd": (q0["log10_kd"][pi_q0], q0["log10_kd_logvar"][pi_q0]),
            }
            for ep_b in ("ic50", "kd", "ec50", "qualitative_binding"):
                binding_d[ep_b] = self._predict_binding_or_stability(
                    ep_b,
                    z_b_q0,
                    z_m_q0,
                    assay_method=row.assay_method,
                    context=row.context,
                    open_prob=op_q0,
                    boltzmann_fe=bfe_q0,
                )
            if self.config.distinct_binding_assay_heads:
                for head_b in (
                    "ic50_radio_purified",
                    "ic50_fluor_purified",
                    "ic50_cellular",
                    "kd_direct_purified",
                    "ec50_cellular",
                ):
                    binding_d[head_b] = self._predict_binding_or_stability(
                        "ic50",
                        z_b_q0,
                        z_m_q0,
                        assay_method=row.assay_method,
                        context=row.context,
                        override_head=head_b,
                        open_prob=op_q0,
                        boltzmann_fe=bfe_q0,
                    )
            panel["binding"] = binding_d

            # Stability panel (kinetic + thermal; distinct radio/fluor half-life when enabled)
            stab_d: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            kd_q0_p = q0["log10_kd"][pi_q0]
            for ep_s in ("half_life", "koff", "kon", "tm", "td50"):
                stab_d[ep_s] = self._predict_binding_or_stability(
                    ep_s,
                    z_b_q0,
                    z_m_q0,
                    assay_method=row.assay_method,
                    context=row.context,
                    open_prob=op_q0,
                    boltzmann_fe=bfe_q0,
                    kd_canon_mu=kd_q0_p,
                )
            if self.config.distinct_binding_assay_heads:
                for s_head in STABILITY_HALF_LIFE_HEADS:
                    stab_d[s_head] = self._predict_binding_or_stability(
                        "half_life",
                        z_b_q0,
                        z_m_q0,
                        assay_method=row.assay_method,
                        context=row.context,
                        override_head=s_head,
                        open_prob=op_q0,
                        boltzmann_fe=bfe_q0,
                        kd_canon_mu=kd_q0_p,
                    )
            panel["stability"] = stab_d

            # Presentation panel (APC surface presentation + paradigm-distinct MS intensities)
            p_mu_i = b["row_pres_mu"][i]
            p_lv_i = b["row_pres_log_var"][i]
            therm_s_all = b.get("row_thermal_log_survival")
            panel["presentation"] = {
                "surface_presentation": (p_mu_i, p_lv_i),
                "surface_presentation_physics": (b["row_log_n_surface_physics"][i], p_lv_i),
                "apc_ms_observation": (b["row_obs_mu"][i], b["row_obs_log_var"][i]),
                "ms_elution": (b["row_obs_mu"][i], b["row_obs_log_var"][i]),
                "cellular_quantity": (p_mu_i, p_lv_i),
                "elution_intensity_dda": self._combine_elution_intensity(
                    p_mu_i, p_lv_i, ms_int_dda[0][i], ms_int_dda[1][i], "dda"
                ),
                "elution_intensity_dia": self._combine_elution_intensity(
                    p_mu_i, p_lv_i, ms_int_dia[0][i], ms_int_dia[1][i], "dia"
                ),
                "elution_intensity_targeted": self._combine_elution_intensity(
                    p_mu_i, p_lv_i, ms_int_targ[0][i], ms_int_targ[1][i], "targeted"
                ),
                **(
                    {"thermal_log_survival": therm_s_all[i]}
                    if isinstance(therm_s_all, torch.Tensor)
                    else {}
                ),
            }

            # Receptors panel: docking + innate immunogenicity (given coreceptor) + pMHC:TCR
            dock_d = {rn: dv[mi_q0] for rn, dv in dock_unique.items()}
            z_m_q0_q5 = z_mhc_q5_u[mi_q0] if z_mhc_q5_u is not None else z_m_q0
            z_m_sf_q5 = z_mhc_q5_u[mi_sf] if z_mhc_q5_u is not None else z_m_sf
            e_tc_mod = self.output_types.embed_tcell_protocol(row.context, device=dev, dtype=dt) + (
                e_cont
            )
            is_exog_deliv = row.context.delivery in ("peptide", "preformed_pmhc")
            e_tc_func_mod = (
                e_tc_mod + self.output_types.exogenous_emb.to(device=dev, dtype=dt)
                if is_exog_deliv
                else e_tc_mod
            )
            if self.q5_rim_encoder is not None and rim_bank_u is not None and rim_pad_u is not None:
                z_pop_q0 = z_pop_tcr + self.q5_rim_encoder.attend_receptor(
                    z_pop_tcr.unsqueeze(0),
                    rim_bank_u[mi_q0 : mi_q0 + 1],
                    rim_pad_u[mi_q0 : mi_q0 + 1],
                ).squeeze(0)
                z_pop_sf = (
                    z_pop_q0
                    if mi_sf == mi_q0
                    else z_pop_tcr
                    + self.q5_rim_encoder.attend_receptor(
                        z_pop_tcr.unsqueeze(0),
                        rim_bank_u[mi_sf : mi_sf + 1],
                        rim_pad_u[mi_sf : mi_sf + 1],
                    ).squeeze(0)
                )
            else:
                z_pop_q0 = z_pop_tcr
                z_pop_sf = z_pop_tcr
            z_tcr_pep_p = (
                q0.get("z_tcr_pep_surf")
                if isinstance(q0.get("z_tcr_pep_surf"), torch.Tensor)
                else None
            )
            z_b_q0_q5 = z_b_q0 + z_tcr_pep_p[pi_q0] if z_tcr_pep_p is not None else z_b_q0
            z_b_sf_q5 = z_b_sf + z_tcr_pep_p[pi_sf] if z_tcr_pep_p is not None else z_b_sf
            z_rc_innate_q0 = self.recog_interact(z_b_q0_q5, z_m_q0_q5, z_cr, z_pop_q0)
            z_rc_innate_sf = self.recog_interact(z_b_sf_q5, z_m_sf_q5, z_cr, z_pop_sf)
            use_unified_rc = bool(self.config.recog_supply_anchor or self.effector_interact is None)
            if is_exog_deliv:
                z_eff_innate = z_rc_innate_q0
            elif use_unified_rc:
                z_eff_innate = z_rc_innate_sf
            else:
                assert self.effector_interact is not None
                z_eff_innate = self.effector_interact(z_rc_innate_sf, z_pres_c[bc_sf])

            c_pres_all = b.get("c_pres_mu")
            c_pres_sf = c_pres_all[bc_sf] if isinstance(c_pres_all, torch.Tensor) else p_mu_i
            sup_p_ex = self._compute_recog_supply_anchor(q0["log10_kd"][pi_q0], is_endog=False)
            sup_p_func = (
                sup_p_ex
                if is_exog_deliv
                else self._compute_recog_supply_anchor(
                    q0["log10_kd"][pi_sf], c_pres_sf, is_endog=True
                )
            )
            mm_mu_p, mm_lv_p = self.readout(
                z_rc_innate_q0,
                self.output_types.embed_canonical("pmhc_multimer", device=dev, dtype=dt),
                e_tc_mod,
                mod_bound=1.5,
            )
            if sup_p_ex is not None:
                mm_mu_p = mm_mu_p + sup_p_ex
            innate_d: dict[str, tuple[torch.Tensor, torch.Tensor]] = {
                "pmhc_multimer": (mm_mu_p, mm_lv_p),
            }
            for fam_k in (
                "soluble_factor_release",
                "activation_or_proliferation",
                "cytotoxicity",
            ):
                f_mu_p, f_lv_p = self.readout(
                    z_eff_innate,
                    self.output_types.embed_canonical(fam_k, device=dev, dtype=dt),
                    e_tc_func_mod,
                    mod_bound=1.5,
                )
                if sup_p_func is not None:
                    f_mu_p = f_mu_p + sup_p_func
                innate_d[fam_k] = (f_mu_p, f_lv_p)

            if (row.tcr_a or row.tcr_b) and enc_states is not None:
                z_tcr_q0 = self.tcr_attn.encode_batch(
                    z_b_q0_q5.unsqueeze(0), [(row.tcr_a, row.tcr_b)], enc_pooled, enc_states
                ).squeeze(0)
                z_tcr_sf = (
                    z_tcr_q0
                    if pi_sf == pi_q0
                    else self.tcr_attn.encode_batch(
                        z_b_sf_q5.unsqueeze(0), [(row.tcr_a, row.tcr_b)], enc_pooled, enc_states
                    ).squeeze(0)
                )
                if (
                    self.q5_rim_encoder is not None
                    and rim_bank_u is not None
                    and rim_pad_u is not None
                ):
                    z_tcr_q0 = z_tcr_q0 + self.q5_rim_encoder.attend_receptor(
                        z_tcr_q0.unsqueeze(0),
                        rim_bank_u[mi_q0 : mi_q0 + 1],
                        rim_pad_u[mi_q0 : mi_q0 + 1],
                    ).squeeze(0)
                    z_tcr_sf = (
                        z_tcr_q0
                        if (pi_sf == pi_q0 and mi_sf == mi_q0)
                        else z_tcr_sf
                        + self.q5_rim_encoder.attend_receptor(
                            z_tcr_sf.unsqueeze(0),
                            rim_bank_u[mi_sf : mi_sf + 1],
                            rim_pad_u[mi_sf : mi_sf + 1],
                        ).squeeze(0)
                    )
                z_rc_tcr_q0 = self.recog_interact(z_b_q0_q5, z_m_q0_q5, z_cr, z_tcr_q0)
                if is_exog_deliv:
                    z_eff_tcr = z_rc_tcr_q0
                elif use_unified_rc:
                    z_eff_tcr = self.recog_interact(z_b_sf_q5, z_m_sf_q5, z_cr, z_tcr_sf)
                else:
                    assert self.effector_interact is not None
                    z_eff_tcr = self.effector_interact(
                        self.recog_interact(z_b_sf_q5, z_m_sf_q5, z_cr, z_tcr_sf), z_pres_c[bc_sf]
                    )
            else:
                z_rc_tcr_q0 = z_rc_innate_q0
                z_eff_tcr = z_eff_innate
            tb_mu_p, tb_lv_p = self.readout(
                z_rc_tcr_q0,
                self.output_types.embed_canonical("tcr_binding", device=dev, dtype=dt),
                e_tc_mod,
                mod_bound=1.5,
            )
            if sup_p_ex is not None:
                tb_mu_p = tb_mu_p + sup_p_ex
            tcr_bind_pair = (tb_mu_p, tb_lv_p)
            tr_mu_p, tr_lv_p = self.readout(
                z_eff_tcr,
                self.output_types.embed_canonical("tcr_response", device=dev, dtype=dt),
                e_tc_func_mod,
                mod_bound=1.5,
            )
            if sup_p_func is not None:
                tr_mu_p = tr_mu_p + sup_p_func
            tcr_resp_pair = (tr_mu_p, tr_lv_p)
            panel["receptors"] = {
                "coreceptor_docking": dock_d,
                "innate_immunogenicity": innate_d,
                "pmhc_tcr_binding": tcr_bind_pair,
                "pmhc_tcr_response": tcr_resp_pair,
            }

            panel["binding_register"] = decode_binding_register(
                row.peptide, q0, pi_q0, cached_cpu=reg_cpu
            )
            if isinstance(q0.get("geom"), dict):
                gm = q0["geom"]
                panel["groove_geometry"] = {
                    "eff_t0": gm["eff_t0"][pi_q0],
                    "eff_t1": gm["eff_t1"][pi_q0],
                    "n_pfr_mass": gm["n_pfr_mass"][pi_q0],
                    "c_pfr_mass": gm["c_pfr_mass"][pi_q0],
                    "bulge_excess": gm["bulge_excess"][pi_q0],
                }

            _add_allele_panel(panel, row, i, b, reg_cpu, self.config.bag_agg_mode)
            panels.append(panel)
        return panels, b

    def forward(
        self,
        rows: Sequence[Observation],
        *,
        receptors: Sequence[str | ReceptorInput] = STANDARD_RECEPTOR_BUNDLE,
        compute_receptors: bool = True,
    ) -> list[V8Prediction]:
        if not rows:
            return []
        b = self.forward_batch(rows, receptors=receptors, compute_receptors=compute_receptors)
        out: list[V8Prediction] = []
        q0 = b["q0"]
        reg_cpu = _extract_reg_info_cpu(q0)
        for i, row in enumerate(rows):
            bc_q0 = b["row_best_q0"][i]
            q0_d = None
            reg_d = None
            if bc_q0 >= 0 and q0 is not None:
                pi = b["cand_pair_ids"][bc_q0]
                q0_d = {
                    "log10_kd": q0["log10_kd"][pi],
                    "log10_kd_logvar": q0["log10_kd_logvar"][pi],
                    "log10_half_life": q0["log10_half_life"][pi],
                    "log10_half_life_logvar": q0["log10_half_life_logvar"][pi],
                }
                reg_d = decode_binding_register(row.peptide, q0, pi, cached_cpu=reg_cpu)
            out.append(
                V8Prediction(
                    observation_id=row.observation_id,
                    primary_mu=b["primary_mu"][i],
                    primary_log_var=b["primary_log_var"][i],
                    q0_biophysics=q0_d,
                    q1_processing={"mu": b["q1_mu"][i], "log_var": b["q1_log_var"][i]},
                    q3_presentation={
                        "mu": b["row_pres_mu"][i],
                        "log_var": b["row_pres_log_var"][i],
                    },
                    q4_ms={
                        "ms_detectability": b["ms_det_mu"][i],
                        "ms_observation": b["row_obs_mu"][i],
                    },
                    binding_register=reg_d,
                )
            )
        return out

    @torch.inference_mode()
    def score_fast_bilinear_proxy(
        self,
        peptides: Sequence[str],
        unique_alleles: Sequence[Any],
    ) -> torch.Tensor | None:
        """Ultra-fast (<2 ms) raw-AA x IMGT-groove bilinear binding proxy ``[N_pep, U_al]``.

        Bypasses Transformer/Pairformer layers entirely so shared-bank hard-negative mining
        can optionally pre-filter a large (e.g. 128-peptide) candidate bank down to top-K
        survivors per unique allele before full-model re-ranking (``--hard-decoy-prefilter-topk``).
        Returns ``None`` cleanly when raw-AA groove tables are unavailable.
        """
        if not peptides or not unique_alleles:
            return None
        dev = next(self.parameters()).device
        al_tuples = [(m.groove1, m.groove2, m.grooves_on_same_chain) for m in unique_alleles]
        g_aa_ids = self._imgt_aa_ids_tensor(al_tuples, device=dev)
        if g_aa_ids is None:
            return None

        n_p = len(peptides)
        max_p = max(len(p) for p in peptides)
        p_raw_np = np.zeros((n_p, max_p), dtype=np.int64)
        p_lens = np.empty((n_p,), dtype=np.int64)
        for pi, pep in enumerate(peptides):
            bp = np.frombuffer(pep.encode("ascii"), dtype=np.uint8)
            p_raw_np[pi, : bp.size] = _AA_ASCII_LUT[bp]
            p_lens[pi] = bp.size
        p_raw_ids = torch.from_numpy(p_raw_np).to(device=dev)
        p_lens_t = torch.from_numpy(p_lens).to(device=dev)

        # Path 1: G0/G1/G2 sliding head direct pocket bilinear module (exact raw-AA x pocket!)
        sl_head = self.q0_sliding_head
        if sl_head is not None and sl_head.direct_bilinear is not None:
            db = getattr(sl_head.direct_bilinear, "_orig_mod", sl_head.direct_bilinear)
            m_slots = int(db.n_core_slots)
            dt = db.pep_emb.weight.dtype
            p_emb = db.pep_emb(p_raw_ids).to(dtype=dt)  # (P, L, R)
            pos_f = torch.arange(max_p, device=dev, dtype=torch.float32).unsqueeze(0)
            valid = pos_f < p_lens_t.float().unsqueeze(1)
            # Linearly resample each peptide onto M=9 ordered core slots (zero window enumeration)
            u_slot = torch.linspace(0.0, 1.0, m_slots, device=dev, dtype=torch.float32).view(
                1, m_slots, 1
            )
            centers = u_slot * (p_lens_t.float() - 1.0).clamp_min(1.0).view(n_p, 1, 1)
            dist2 = (pos_f.unsqueeze(1) - centers).pow(2)
            w_core = F.softmax((-2.0 * dist2).masked_fill(~valid.unsqueeze(1), -1e4), dim=-1).to(
                dtype=dt
            )
            p_core = torch.bmm(w_core, p_emb)  # (P, M, R)
            m_emb = db.mhc_emb(g_aa_ids).to(dtype=dt)  # (U, G, R)
            m_slot = m_emb.unsqueeze(1) * db.slot_w.to(dtype=dt).unsqueeze(0)  # (U, M, G, R)
            inv_sr = 1.0 / math.sqrt(float(db.rank))
            # Contract over groove using core_groove_gate prior -> (U, M, R)
            assert sl_head.core_groove_gate is not None
            cg_w = F.softmax(sl_head.core_groove_gate.float(), dim=-1).to(dtype=dt)  # (M, G)
            m_agg = torch.einsum("umgr,mg->umr", m_slot, cg_w) * inv_sr  # (U, M, R)
            e_pum = torch.einsum("pmr,umr->pum", p_core, m_agg)  # (P, U, M)
            # Higher energy = tighter binding proxy (negate log10_kd-like sign if needed via head)
            return db.energy_head(e_pum).squeeze(-1).float()

        # Path 2: G3/G4 Pairformer raw-AA contact outer product proxy
        pf_head = self.q0_pairformer_head
        if pf_head is not None and hasattr(pf_head, "pair_raw_pep_emb"):
            p_raw = pf_head.pair_raw_pep_emb(p_raw_ids).float()  # (P, L, d_pair)
            m_raw = pf_head.pair_raw_mhc_emb(g_aa_ids).float()  # (U, G, d_pair)
            inv_sd = 1.0 / math.sqrt(float(p_raw.size(-1)))
            # Pool raw peptide & groove interaction through contact_logit_head linear weights
            w_c = pf_head.contact_logit_head.weight.float().squeeze(0)  # (d_pair,)
            p_w = p_raw * w_c.view(1, 1, -1) * inv_sd  # (P, L, d_pair)
            pos_f = torch.arange(max_p, device=dev, dtype=torch.float32).unsqueeze(0)
            valid = (pos_f < p_lens_t.float().unsqueeze(1)).float().unsqueeze(-1)
            p_mean = (p_w * valid).sum(dim=1) / p_lens_t.float().clamp_min(1.0).unsqueeze(-1)
            m_mean = m_raw.mean(dim=1)  # (U, d_pair)
            return torch.matmul(p_mean, m_mean.transpose(0, 1))
        return None


# Standard Henikoff & Henikoff (1992) BLOSUM62 aligned to AA = "ACDEFGHIKLMNPQRSTVWY"
_BLOSUM62_AA20: tuple[tuple[int, ...], ...] = (
    (4, 0, -2, -1, -2, 0, -2, -1, -1, -1, -1, -2, -1, -1, -1, 1, 0, 0, -3, -2),  # A
    (0, 9, -3, -4, -2, -3, -3, -1, -3, -1, -1, -3, -3, -3, -3, -1, -1, -1, -2, -2),  # C
    (-2, -3, 6, 2, -3, -1, -1, -3, -1, -4, -3, 1, -1, 0, -2, 0, -1, -3, -4, -3),  # D
    (-1, -4, 2, 5, -3, -2, 0, -3, 1, -3, -2, 0, -1, 2, 0, 0, -1, -2, -3, -2),  # E
    (-2, -2, -3, -3, 6, -3, -1, 0, -3, 0, 0, -3, -4, -3, -3, -2, -2, -1, 1, 3),  # F
    (0, -3, -1, -2, -3, 6, -2, -4, -2, -4, -3, 0, -2, -2, -2, 0, -2, -3, -2, -3),  # G
    (-2, -3, -1, 0, -1, -2, 8, -3, -1, -3, -2, 1, -2, 0, 0, -1, -2, -3, -2, 2),  # H
    (-1, -1, -3, -3, 0, -4, -3, 4, -3, 2, 1, -3, -3, -3, -3, -2, -1, 3, -3, -1),  # I
    (-1, -3, -1, 1, -3, -2, -1, -3, 5, -2, -1, 0, -1, 1, 2, 0, -1, -2, -3, -2),  # K
    (-1, -1, -4, -3, 0, -4, -3, 2, -2, 4, 2, -3, -3, -2, -2, -2, -1, 1, -2, -1),  # L
    (-1, -1, -3, -2, 0, -3, -2, 1, -1, 2, 5, -2, -2, 0, -1, -1, -1, 1, -1, -1),  # M
    (-2, -3, 1, 0, -3, 0, 1, -3, 0, -3, -2, 6, -2, 0, 0, 1, 0, -3, -4, -2),  # N
    (-1, -3, -1, -1, -4, -2, -2, -3, -1, -3, -2, -2, 7, -1, -2, -1, -1, -2, -4, -3),  # P
    (-1, -3, 0, 2, -3, -2, 0, -3, 1, -2, 0, 0, -1, 5, 1, 0, -1, -2, -2, -1),  # Q
    (-1, -3, -2, 0, -3, -2, 0, -3, 2, -2, -1, 0, -2, 1, 5, -1, -1, -3, -3, -2),  # R
    (1, -1, 0, 0, -2, 0, -1, -2, 0, -2, -1, 1, -1, 0, -1, 4, 1, -2, -3, -2),  # S
    (0, -1, -1, -1, -2, -2, -2, -1, -1, -1, -1, 0, -1, -1, -1, 1, 5, 0, -2, -2),  # T
    (0, -1, -3, -2, -1, -3, -3, 3, -2, 1, 1, -3, -2, -2, -3, -2, 0, 4, -3, -1),  # V
    (-3, -2, -4, -3, 1, -2, -2, -3, -3, -2, -1, -4, -4, -2, -3, -3, -2, -3, 11, 2),  # W
    (-2, -2, -3, -2, 3, -3, 2, -1, -2, -1, -1, -2, -3, -1, -2, -2, -2, -1, 2, 7),  # Y
)
# Physicochemical features per AA in "ACDEFGHIKLMNPQRSTVWY":
# [Kyte-Doolittle hydropathy, formal charge pH7.4, volume(A^3), polarity, aromaticity]
_PHYSCHEM_AA20: tuple[tuple[float, ...], ...] = (
    (1.8, 0.0, 88.6, 8.1, 0.0),  # A
    (2.5, 0.0, 108.5, 5.5, 0.0),  # C
    (-3.5, -1.0, 111.1, 13.0, 0.0),  # D
    (-3.5, -1.0, 138.4, 12.3, 0.0),  # E
    (2.8, 0.0, 189.9, 5.2, 1.0),  # F
    (-0.4, 0.0, 60.1, 9.0, 0.0),  # G
    (-3.2, 0.1, 153.2, 10.4, 1.0),  # H
    (4.5, 0.0, 166.7, 5.2, 0.0),  # I
    (-3.9, 1.0, 168.6, 11.3, 0.0),  # K
    (3.8, 0.0, 166.7, 4.9, 0.0),  # L
    (1.9, 0.0, 162.9, 5.7, 0.0),  # M
    (-3.5, 0.0, 114.1, 11.6, 0.0),  # N
    (-1.6, 0.0, 112.7, 8.0, 0.0),  # P
    (-3.5, 0.0, 143.8, 10.5, 0.0),  # Q
    (-4.5, 1.0, 173.4, 10.5, 0.0),  # R
    (-0.8, 0.0, 89.0, 9.2, 0.0),  # S
    (-0.7, 0.0, 116.1, 8.6, 0.0),  # T
    (4.2, 0.0, 140.0, 5.9, 0.0),  # V
    (-0.9, 0.0, 227.8, 5.4, 1.0),  # W
    (-1.3, 0.0, 193.6, 6.2, 1.0),  # Y
)


def _compute_groove_slot_entropy_split(
    mhc_catalog: Sequence[Any], n_grid_per_chain: int = 32
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(h_combined, h_cls1, h_cls2)`` normalized Shannon entropy over groove slots."""
    n_g = int(n_grid_per_chain)
    t_grid = np.linspace(0.0, 1.0, n_g, dtype=np.float64)
    sigma = 0.75 / float(max(n_g - 1, 1))
    inv_2s2 = -0.5 / (sigma * sigma)

    def _accum_chain(counts_arr: np.ndarray, seq: str, slot_offset: int) -> None:
        if not seq:
            return
        raw = np.frombuffer(seq.encode("ascii", errors="ignore"), dtype=np.uint8)
        ids = _AA_ASCII_LUT[raw] - 1  # 0..19 for valid AAs, -1 for unknown
        length = ids.size
        u = (
            np.linspace(0.0, 1.0, length, dtype=np.float64)
            if length > 1
            else np.zeros((1,), dtype=np.float64)
        )
        dist2 = (t_grid[:, None] - u[None, :]) ** 2
        logits = inv_2s2 * dist2
        logits = logits - logits.max(axis=1, keepdims=True)
        w = np.exp(logits)
        w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)  # (n_g, L)
        valid = ids >= 0
        if not np.any(valid):
            return
        one_hot = np.zeros((length, 20), dtype=np.float64)
        one_hot[np.arange(length)[valid], ids[valid]] = 1.0
        counts_arr[slot_offset : slot_offset + n_g] += w @ one_hot

    def _norm_ent(counts_arr: np.ndarray) -> np.ndarray:
        probs = counts_arr / np.maximum(counts_arr.sum(axis=1, keepdims=True), 1e-12)
        ent = -(probs * np.log(np.maximum(probs, 1e-12))).sum(axis=1)
        out_arr = np.zeros_like(ent, dtype=np.float32)
        for s0, s1 in ((0, n_g), (n_g, 2 * n_g)):
            seg = ent[s0:s1]
            lo, hi = float(seg.min()), float(seg.max())
            if hi - lo > 1e-6:
                out_arr[s0:s1] = ((seg - lo) / (hi - lo)).astype(np.float32)
            else:
                out_arr[s0:s1] = 0.5
        return out_arr

    counts_all = np.zeros((2 * n_g, 20), dtype=np.float64)
    counts_c1 = np.zeros((2 * n_g, 20), dtype=np.float64)
    counts_c2 = np.zeros((2 * n_g, 20), dtype=np.float64)
    n_c1 = n_c2 = 0
    seen: set[tuple[str, str]] = set()
    for m in mhc_catalog:
        g1 = str(getattr(m, "groove1", "") or "")
        g2 = str(getattr(m, "groove2", "") or "")
        if not g1 or not g2 or (g1, g2) in seen:
            continue
        seen.add((g1, g2))
        _accum_chain(counts_all, g1, 0)
        _accum_chain(counts_all, g2, n_g)
        sc = getattr(m, "grooves_on_same_chain", None)
        if sc is None:
            mc = str(getattr(m, "mhc_class", "") or "").strip().upper()
            sc = True if mc == "I" else (False if mc == "II" else None)
        if sc is True:
            _accum_chain(counts_c1, g1, 0)
            _accum_chain(counts_c1, g2, n_g)
            n_c1 += 1
        elif sc is False:
            _accum_chain(counts_c2, g1, 0)
            _accum_chain(counts_c2, g2, n_g)
            n_c2 += 1

    if len(seen) < 2:
        flat = np.full((2 * n_g,), 0.5, dtype=np.float32)
        return flat, flat.copy(), flat.copy()
    h_all = _norm_ent(counts_all)
    h_c1 = _norm_ent(counts_c1) if n_c1 >= 2 else h_all
    h_c2 = _norm_ent(counts_c2) if n_c2 >= 2 else h_all
    h_comb = (0.5 * (h_c1 + h_c2)).astype(np.float32) if (n_c1 >= 2 and n_c2 >= 2) else h_all
    return h_comb, h_c1, h_c2


def _compute_imgt_slot_entropy_split(
    mhc_catalog: Sequence[Any],
    mode: str,
    *,
    grid_slots: tuple[tuple[str, str], ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return class-stratified column Shannon entropy ``(h_comb, h_c1, h_c2)`` on IMGT grid."""
    sel_slots, sel_idxs, _ = (
        resolve_pan_grid_slots(grid_slots) if grid_slots else pan193_grid_specs(mode)
    )
    n_grid = len(sel_slots)
    h1_n = sum(1 for h, _ in sel_slots if h == "HALF1")

    def _norm_ent(counts_arr: np.ndarray) -> np.ndarray:
        probs = counts_arr / np.maximum(counts_arr.sum(axis=1, keepdims=True), 1e-12)
        ent = -(probs * np.log(np.maximum(probs, 1e-12))).sum(axis=1)
        out_arr = np.zeros_like(ent, dtype=np.float32)
        for s0, s1 in ((0, h1_n), (h1_n, n_grid)):
            if s1 <= s0:
                continue
            seg = ent[s0:s1]
            lo, hi = float(seg.min()), float(seg.max())
            if hi - lo > 1e-6:
                out_arr[s0:s1] = ((seg - lo) / (hi - lo)).astype(np.float32)
            else:
                out_arr[s0:s1] = 0.5
        return out_arr

    # 21 states: 0..19 canonical AAs + 20 structural gap '-' (ignore 21='X' missing)
    counts_all = np.zeros((n_grid, 21), dtype=np.float64)
    counts_c1 = np.zeros((n_grid, 21), dtype=np.float64)
    counts_c2 = np.zeros((n_grid, 21), dtype=np.float64)
    n_c1 = n_c2 = 0
    seen: set[tuple[str, str]] = set()
    for m in mhc_catalog:
        g1 = str(getattr(m, "groove1", "") or "")
        g2 = str(getattr(m, "groove2", "") or "")
        if not g1 or not g2 or (g1, g2) in seen:
            continue
        seen.add((g1, g2))
        aa193, _, _, _ = align_groove_pan193_seqonly(g1, g2)
        col_ids = np.asarray([aa193[i] if i >= 0 else 20 for i in sel_idxs], dtype=np.int64)
        valid = (col_ids >= 0) & (col_ids <= 20)
        cols = np.arange(n_grid)[valid]
        vals = col_ids[valid]
        counts_all[cols, vals] += 1.0
        sc = getattr(m, "grooves_on_same_chain", None)
        if sc is None:
            mc = str(getattr(m, "mhc_class", "") or "").strip().upper()
            sc = True if mc == "I" else (False if mc == "II" else None)
        if sc is True:
            counts_c1[cols, vals] += 1.0
            n_c1 += 1
        elif sc is False:
            counts_c2[cols, vals] += 1.0
            n_c2 += 1

    if len(seen) < 2:
        flat = np.full((n_grid,), 0.5, dtype=np.float32)
        return flat, flat.copy(), flat.copy()
    h_all = _norm_ent(counts_all)
    h_c1 = _norm_ent(counts_c1) if n_c1 >= 2 else h_all
    h_c2 = _norm_ent(counts_c2) if n_c2 >= 2 else h_all
    h_comb = (0.5 * (h_c1 + h_c2)).astype(np.float32) if (n_c1 >= 2 and n_c2 >= 2) else h_all
    return h_comb, h_c1, h_c2


@torch.no_grad()
def initialize_v8_structural_priors(
    model: PrestoV8,
    mhc_catalog: Sequence[Any] = (),
    *,
    enable_blosum: bool = True,
    enable_entropy: bool = True,
    enable_geom_ridge: bool = True,
    max_ridge_alleles: int = 256,
) -> dict[str, Any]:
    """Pure pre-training weight initialization prior (ZERO inference sidecars, ZERO fixed rules).

    Computes deterministic structural priors strictly BEFORE Step 0; all parameters remain
    100% unconstrained and trainable with zero runtime dependency on IMGT tables or class labels:
      1. ``enable_blosum``: Norm-preserving BLOSUM62 + physicochemical SVD init on amino acid
         embeddings (``encoder.embedding`` and dedicated ``ms_backbone.embedding``).
      2. ``enable_entropy``: Shannon entropy ``H(k)`` across training MHC groove grid slots
         scales initial ``_PolyGridBlock.slot_proj`` columns (norm-preserving) and gently biases
         ``core_groove_gate`` toward polymorphic pocket coordinates.
      3. ``enable_geom_ridge``: 1-second sequence-only ridge warm-init on ``groove_geom_mlp``
         using ``same_chain=None`` features so closed (single-chain) vs open (two-chain) grooves
         break symmetry at Step 0 while strictly preserving ``seqonly_class_invariance == 0.0``.
    """
    receipt: dict[str, Any] = {
        "blosum_applied": False,
        "entropy_applied": False,
        "geom_ridge_applied": False,
    }
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype

    # 1. Norm-preserving BLOSUM62 + physicochemical AA embedding init
    if enable_blosum:
        b62 = np.asarray(_BLOSUM62_AA20, dtype=np.float64)
        phy = np.asarray(_PHYSCHEM_AA20, dtype=np.float64)
        b62_z = (b62 - b62.mean(axis=0, keepdims=True)) / np.maximum(
            b62.std(axis=0, keepdims=True), 1e-6
        )
        phy_z = (phy - phy.mean(axis=0, keepdims=True)) / np.maximum(
            phy.std(axis=0, keepdims=True), 1e-6
        )
        feat = np.concatenate([b62_z, 1.5 * phy_z], axis=1)  # (20, 25)
        u_svd, s_svd, _ = np.linalg.svd(feat, full_matrices=False)
        # Keep biochemical similarity geometry in the top-20 whitened spectral basis
        spec = u_svd * np.sqrt(np.maximum(s_svd, 1e-4))[None, :]  # (20, 20)
        spec_t = torch.from_numpy(spec).to(device=dev, dtype=torch.float32)

        def _init_aa_emb(emb: nn.Embedding) -> None:
            w = emb.weight.data
            if w.size(0) < 21:
                return
            d_e = w.size(1)
            orig_rms = float(w[1:21].float().pow(2).mean().sqrt().item())
            target_rms = orig_rms if orig_rms > 1e-4 else (1.0 / math.sqrt(float(d_e)))
            # Mix 75% structured BLOSUM62/physchem + 25% orthogonal random residual across d_model
            gen = torch.Generator(device="cpu").manual_seed(20261217)
            proj_q, _ = torch.linalg.qr(torch.randn((d_e, 20), generator=gen))
            proj_q = proj_q.to(device=dev, dtype=torch.float32)  # (d_e, 20) orthonormal
            structured = spec_t @ proj_q.T  # (20, d_e)
            structured = structured / structured.pow(2).mean().sqrt().clamp_min(1e-6)
            rand_res = w[1:21].float()
            rand_res = rand_res / rand_res.pow(2).mean().sqrt().clamp_min(1e-6)
            blended = 0.78 * structured + 0.22 * rand_res
            blended = blended * (target_rms / blended.pow(2).mean().sqrt().clamp_min(1e-6))
            w[1:21].copy_(blended.to(dtype=w.dtype))
            w[0].zero_()

        _init_aa_emb(model.encoder.embedding)
        if model.aux_protein_encoder is not None:
            _init_aa_emb(model.aux_protein_encoder.embedding)
        if model.ms_backbone is not None:
            _init_aa_emb(model.ms_backbone.embedding)

        def _init_imgt_aa_emb(emb: nn.Embedding, seed_val: int) -> None:
            w_imgt = emb.weight.data
            if w_imgt.size(0) < 20:
                return
            d_e = w_imgt.size(1)
            orig_rms = float(w_imgt[:20].float().pow(2).mean().sqrt().item())
            target_rms = orig_rms if orig_rms > 1e-4 else (1.0 / math.sqrt(float(d_e)))
            gen = torch.Generator(device="cpu").manual_seed(seed_val)
            proj_q, _ = torch.linalg.qr(torch.randn((d_e, 20), generator=gen))
            proj_q = proj_q.to(device=dev, dtype=torch.float32)
            structured = spec_t @ proj_q.T
            structured = structured / structured.pow(2).mean().sqrt().clamp_min(1e-6)
            rand_res = w_imgt[:20].float()
            rand_res = rand_res / rand_res.pow(2).mean().sqrt().clamp_min(1e-6)
            blended = 0.78 * structured + 0.22 * rand_res
            blended = blended * (target_rms / blended.pow(2).mean().sqrt().clamp_min(1e-6))
            w_imgt[:20].copy_(blended.to(dtype=w_imgt.dtype))
            # Keep structural gap '-' (20) and missing 'X' (21) strictly distinct non-zero!
            for sp_idx in (20, 21):
                if sp_idx < w_imgt.size(0):
                    v_sp = w_imgt[sp_idx].float()
                    v_rms = float(v_sp.pow(2).mean().sqrt().item())
                    if v_rms > 1e-6:
                        w_imgt[sp_idx].copy_((v_sp * (target_rms / v_rms)).to(dtype=w_imgt.dtype))

        if model.groove_surface_encoder is not None:
            _init_imgt_aa_emb(model.groove_surface_encoder.aa_emb, 20261224)
            receipt["groove_surface_slots"] = int(model.groove_surface_encoder.n_surface)
        if model.q0_imgt_aa_emb is not None:
            _init_imgt_aa_emb(model.q0_imgt_aa_emb, 20261221)
        if model.q5_rim_encoder is not None:
            if model.q5_rim_encoder.rim_aa_emb is not None:
                _init_imgt_aa_emb(model.q5_rim_encoder.rim_aa_emb, 20261223)
            receipt["q5_rim_slots"] = int(model.q5_rim_encoder.n_rim)
        receipt["blosum_applied"] = True

    # 2. MHC groove slot polymorphism Shannon-entropy prior on _PolyGridBlock + core_groove_gate
    grid_mode = str(getattr(model, "groove_grid_mode", "resample"))
    n_g_per_chain = int(getattr(model, "_n_grid_per_chain", 32))
    n_grid_total = int(getattr(model, "_n_grid_total", 2 * n_g_per_chain))
    h1_split = (
        int(getattr(model, "_imgt_grid_half1_count", n_g_per_chain))
        if grid_mode in VALID_V8_IMGT_GRID_MODES
        else n_g_per_chain
    )
    h_slot: np.ndarray | None = None
    if enable_entropy and len(mhc_catalog) >= 4:
        if grid_mode in VALID_V8_IMGT_GRID_MODES:
            h_slot, h_c1, h_c2 = _compute_imgt_slot_entropy_split(
                mhc_catalog, grid_mode, grid_slots=getattr(model, "_imgt_grid_slots", None)
            )
        else:
            h_slot, h_c1, h_c2 = _compute_groove_slot_entropy_split(
                mhc_catalog, n_grid_per_chain=n_g_per_chain
            )
        scales = torch.from_numpy(0.35 + 1.30 * h_slot).to(device=dev, dtype=torch.float32)
        if model.q0_grid_blocks is not None:
            for blk in model.q0_grid_blocks:
                if isinstance(blk, _PolyGridBlock):
                    w_sp = blk.slot_proj.weight.data.float()  # (d, n_grid * n_ch)
                    orig_norm = w_sp.norm().clamp_min(1e-6)
                    w_view = w_sp.view(w_sp.size(0), blk.n_grid, blk.n_ch)
                    w_scaled = w_view * scales.view(1, blk.n_grid, 1)
                    w_scaled = w_scaled * (orig_norm / w_scaled.norm().clamp_min(1e-6))
                    blk.slot_proj.weight.data.copy_(w_scaled.reshape_as(w_sp).to(dtype=dt))
        if model.q0_geom_attn is not None and model.q0_geom_attn.core_groove_gate is not None:
            h_bias = torch.from_numpy(0.75 * (h_slot - 0.5)).to(device=dev, dtype=torch.float32)
            model.q0_geom_attn.core_groove_gate.data.add_(h_bias.unsqueeze(0).to(dtype=dt))
        if model.q0_sliding_head is not None:
            sl = model.q0_sliding_head
            if sl.pocket_slot_proj is not None:
                w_sp = sl.pocket_slot_proj.weight.data.float()
                orig_norm = w_sp.norm().clamp_min(1e-6)
                w_view = w_sp.view(w_sp.size(0), sl.n_grid, sl.n_ch)
                w_scaled = w_view * scales.view(1, sl.n_grid, 1)
                w_scaled = w_scaled * (orig_norm / w_scaled.norm().clamp_min(1e-6))
                sl.pocket_slot_proj.weight.data.copy_(w_scaled.reshape_as(w_sp).to(dtype=dt))
            if sl.core_groove_gate is not None and sl.core_groove_gate_open is not None:
                h_b1 = torch.from_numpy(0.85 * (h_c1 - 0.5)).to(device=dev, dtype=torch.float32)
                h_b2 = torch.from_numpy(0.85 * (h_c2 - 0.5)).to(device=dev, dtype=torch.float32)
                sl.core_groove_gate.data.add_(h_b1.unsqueeze(0).to(dtype=dt))
                sl.core_groove_gate_open.data.add_(h_b2.unsqueeze(0).to(dtype=dt))
            elif sl.core_groove_gate is not None:
                h_bias = torch.from_numpy(0.75 * (h_slot - 0.5)).to(device=dev, dtype=torch.float32)
                sl.core_groove_gate.data.add_(h_bias.unsqueeze(0).to(dtype=dt))
        receipt["entropy_applied"] = True
        receipt["groove_grid_mode"] = grid_mode
        receipt["n_grid_total"] = int(n_grid_total)
        receipt["entropy_top_slots_g1"] = [int(i) for i in np.argsort(-h_slot[:h1_split])[:5]]
        receipt["entropy_top_slots_g2"] = [
            int(h1_split + i) for i in np.argsort(-h_slot[h1_split:])[:5]
        ]

    # 3. Sequence-only ridge warm-init for groove_geom_mlp (geom_attn, sliding, and pairformer!)
    geom_holder: Any = (
        model.q0_geom_attn
        if model.q0_geom_attn is not None
        else (
            model.q0_sliding_head if model.q0_sliding_head is not None else model.q0_pairformer_head
        )
    )
    if enable_geom_ridge and geom_holder is not None and len(mhc_catalog) >= 4:
        was_training = model.training
        model.eval()
        seen_r: dict[tuple[str, str], bool] = {}
        cls1_pairs: list[tuple[str, str]] = []
        cls2_pairs: list[tuple[str, str]] = []
        for m in mhc_catalog:
            g1 = str(getattr(m, "groove1", "") or "")
            g2 = str(getattr(m, "groove2", "") or "")
            sc = getattr(m, "grooves_on_same_chain", None)
            if sc is None:
                mc = str(getattr(m, "mhc_class", "") or "").strip().upper()
                if mc == "I":
                    sc = True
                elif mc == "II":
                    sc = False
            if not g1 or not g2 or sc is None or (g1, g2) in seen_r:
                continue
            seen_r[(g1, g2)] = bool(sc)
            if bool(sc):
                cls1_pairs.append((g1, g2))
            else:
                cls2_pairs.append((g1, g2))
        n_each = min(len(cls1_pairs), len(cls2_pairs), max_ridge_alleles // 2)
        if n_each >= 2:
            sampled = cls1_pairs[:n_each] + cls2_pairs[:n_each]
            strong_priors = bool(getattr(model.config, "unified_register_priors", False))
            if strong_priors:
                # Strong 5-param structural ridge prior: [kappa_n, kappa_c, w0, g_short, g_long]
                # Closed Class I: kappa~3.53, w0=8.0, g_short~0.58 (8-mers), g_long~0.36 (bulge!)
                # Open Class II: kappa~0.05 (open ends!), w0=8.0, g_short~2.49, g_long~2.49 (slide!)
                targets = torch.tensor(
                    [[3.5, 3.5, 0.0, -0.25, -0.85]] * n_each
                    + [[-3.0, -3.0, 0.0, 2.4, 2.4]] * n_each,
                    device=dev,
                    dtype=torch.float32,
                )
                n_t = 5
            else:
                targets = torch.tensor(
                    [[1.1, 1.1, 0.0]] * n_each + [[-1.6, -1.6, 0.0]] * n_each,
                    device=dev,
                    dtype=torch.float32,
                )  # [kappa_n_raw, kappa_c_raw, w0_raw]
                n_t = 3
            if model.groove_surface_encoder is not None:
                # Strictly same_chain=None so ridge learns purely from aligned groove sequences!
                sf_r = model.groove_surface_encoder(
                    [(g1, g2, None) for g1, g2 in sampled],
                    device=dev,
                    dtype=dt,
                    top_drop_p=0.0,
                )
                g_ctx_u = torch.cat([sf_r["z_g1"], sf_r["z_g2"]], dim=-1)
                g_grid = sf_r["g_bind"]
            else:
                seqs = [s for p in sampled for s in p]
                enc_p, enc_s = model._encode_all((), aux_seqs=seqs)
                c0 = model.groove_chain_emb.weight[0].to(dtype=dt)
                c1 = model.groove_chain_emb.weight[1].to(dtype=dt)
                # Strictly same_chain=None so ridge learns purely from groove sequences!
                g_ctx_u = torch.stack(
                    [torch.cat([enc_p[g1], enc_p[g2]], dim=-1) for g1, g2 in sampled]
                )
                g_grid = model._build_groove_grid(
                    [(g1, g2, None) for g1, g2 in sampled],
                    enc_s,
                    c0,
                    c1,
                    device=dev,
                    dtype=dt,
                    top_drop_p=0.0,
                    apply_g_norm=True,
                )
                if model.groove_cross_sa is not None and model.groove_cross_norm is not None:
                    gn = model.groove_cross_norm(g_grid)
                    g_sa, _ = model.groove_cross_sa(gn, gn, gn, need_weights=False)
                    g_grid = g_grid + g_sa

            ga = geom_holder
            g_loc = ga.groove_grid_geom_proj(g_grid).reshape(g_grid.size(0), -1)
            x_in = torch.cat([g_ctx_u, g_loc], dim=-1)
            # Align 2 hidden units of groove_geom_mlp[1] with the sequence-only closed-vs-open
            # contrast direction (norm-matched!) so the downstream ridge solve needs only gentle
            # output weights (norm ~1.5 instead of ~11+) and stays stable under early Adam steps.
            if (
                len(ga.groove_geom_mlp) >= 4
                and isinstance(ga.groove_geom_mlp[0], nn.LayerNorm)
                and isinstance(ga.groove_geom_mlp[1], nn.Linear)
                and ga.groove_geom_mlp[1].out_features >= 2
            ):
                x_ln = ga.groove_geom_mlp[0](x_in).float()
                diff_x = x_ln[:n_each].mean(dim=0) - x_ln[n_each:].mean(dim=0)
                d_norm = float(diff_x.norm().item())
                if d_norm > 1e-4:
                    u_x = diff_x / d_norm
                    in_lin = ga.groove_geom_mlp[1]
                    row_rms = float(in_lin.weight.data.float().norm(dim=1).mean().item())
                    scale_r = max(row_rms, 0.5)
                    mid_x = 0.5 * (x_ln[:n_each].mean(dim=0) + x_ln[n_each:].mean(dim=0))
                    mid_proj = float((mid_x @ u_x).item())
                    in_lin.weight.data[0].copy_((scale_r * u_x).to(dtype=dt))
                    in_lin.weight.data[1].copy_((-scale_r * u_x).to(dtype=dt))
                    if in_lin.bias is not None:
                        in_lin.bias.data[0] = float(-scale_r * mid_proj)
                        in_lin.bias.data[1] = float(scale_r * mid_proj)
            # Extract penultimate 64-dim hidden representation before final Linear(64, 7)
            hid = x_in
            for layer in list(ga.groove_geom_mlp)[:-1]:
                hid = layer(hid)
            h_f = hid.float()  # (2*n_each, 64)
            ones = torch.ones((h_f.size(0), 1), device=dev, dtype=torch.float32)
            x_aug = torch.cat([h_f, ones], dim=-1)  # (N, 65)
            reg_lam = max(1.0, 0.05 * float(x_aug.size(0)))
            reg = reg_lam * torch.eye(x_aug.size(1), device=dev, dtype=torch.float32)
            reg[-1, -1] = 1e-3  # do not shrink intercept
            coef = torch.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ targets)  # (65, n_t)
            out_lin = ga.groove_geom_mlp[-1]
            if isinstance(out_lin, nn.Linear):
                out_lin.weight.data[:n_t].copy_(coef[:-1].T.to(dtype=dt))
                out_lin.bias.data[:n_t].copy_(coef[-1].to(dtype=dt))
                g_check = ga.groove_geometry(g_ctx_u, g_grid)
                receipt["geom_ridge_applied"] = True
                receipt["geom_ridge_strong_5param"] = bool(strong_priors)
                receipt["geom_ridge_n_per_class"] = int(n_each)
                receipt["init_kappa_c_cls1_mean"] = round(
                    float(g_check["kappa_c"][:n_each].mean().item()), 3
                )
                receipt["init_kappa_c_cls2_mean"] = round(
                    float(g_check["kappa_c"][n_each:].mean().item()), 3
                )
                receipt["init_w0_mean"] = round(float(g_check["w0"].mean().item()), 3)
                if strong_priors:
                    receipt["init_gamma_short_cls1_mean"] = round(
                        float(g_check["gamma_short"][:n_each].mean().item()), 3
                    )
                    receipt["init_gamma_short_cls2_mean"] = round(
                        float(g_check["gamma_short"][n_each:].mean().item()), 3
                    )
                    receipt["init_gamma_long_cls1_mean"] = round(
                        float(g_check["gamma_long"][:n_each].mean().item()), 3
                    )
                    receipt["init_gamma_long_cls2_mean"] = round(
                        float(g_check["gamma_long"][n_each:].mean().item()), 3
                    )
                    open_c = torch.sigmoid(1.5 - g_check["kappa_c"])
                    receipt["init_open_cls1_mean"] = round(float(open_c[:n_each].mean().item()), 3)
                    receipt["init_open_cls2_mean"] = round(float(open_c[n_each:].mean().item()), 3)
        if was_training:
            model.train()

    return receipt


def clean_v8_state_dict(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip any ``_orig_mod.`` prefixes added by ``torch.compile`` for checkpoint parity (#231)."""
    return {
        str(k).replace("._orig_mod.", ".").removeprefix("_orig_mod."): v
        for k, v in state_dict.items()
    }


def compile_v8_submodules(
    model: PrestoV8,
    *,
    mode: str = "default",
    dynamic: bool = True,
) -> list[str]:
    """Selectively ``torch.compile`` compute-heavy pure-tensor submodules of ``PrestoV8`` (#231).

    Delegates to ``V8CompileRegistry`` (see ``models/execution_policy.py``), preserving strict
    ``clean_v8_state_dict`` checkpoint key parity and PyTorch 2.9/SymPy 1.14 safeguards.
    """
    return V8CompileRegistry.compile_model(model, mode=mode, dynamic=dynamic)
