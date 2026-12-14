"""Presto v6: Vectorized, zero-sidecar, 6-module pan-MHC-class pan-species causal DAG.

Replaces the 57 accumulated sidecar modules and 100+ legacy flags in ``models/presto.py``
with exactly **six** causally isolated, fully batched modules in ONE single-pass DAG
emitting Q0–Q5 simultaneously for every input observation:

  1. ``encoder``          — Shared ``SequenceEncoder`` across peptides, 4-domain MHC,
                            and any vertebrate effector receptor (deduplicated + length-bucketed).
  2. ``groove_physics``   — **Q0** (strictly ``(peptide, groove1, groove2)`` ONLY):
                            deduplicated allele ``GrooveGeometryModule`` + batched 202-slot
                            IMGT cross-attention (padded with key_padding_mask) + ONE 58-slot
                            ``_UnifiedPocketBasis`` (with ``_GAP_ID=20`` Mode A/B/C short cores)
                            + coupled macroscopic ``(k_off, k_on -> K_d, t_1/2, T_m)`` +
                            monotone Cheng–Prusoff binding assay calibration.
  3. ``processing_flux``  — **Q1** (``log J_avail``): batched flank & destructive internal-
                            cleavage Conv1d + batched non-saturating ``asinh`` APC state
                            (exact 0.0 at WT) + optional source context + exogenous bypass.
  4. ``loading_surface``  — **Q2 & Q3** (``log J_load`` & ``log N_surface`` / ``Pres``):
                            batched 5-route ``MHCTraffickingModule`` over 4-domain MHC +
                            chaperone kinetic proofreading + steady-state ``log N_surface`` +
                            vectorized MIL bag pooling.
  5. ``ms_observation``   — **Q4** (apparatus-conditioned MS recovery & detectability):
                            batched ``D(peptide, ms_assay)`` + ``k_off`` IP recovery ->
                            ``ms_observation = Pres + ms_response``.
  6. ``effector_tcell``   — **Q5** (species- & receptor-agnostic docking + T-cell panels):
                            deduplicated batched ``ReceptorDockingModule(mhc_4d, receptor_seq)``
                            + coreceptor-independent bulge recognition + assay-causal T-cell
                            tracks (``pmhc_multimer`` strictly bypassing APC processing).

Design invariants:
  - Zero Class I / Class II binary branches or per-class length splits.
  - Zero mammalian species or coreceptor enums inside neural modules.
  - Zero runtime ``row.provenance`` parsing inside ``forward()``.
  - ``forward_batch(...)`` returns dense GPU tensors for zero-overhead batched training;
    ``forward(...)`` slices ``list[CausalPrediction]`` directly from ``forward_batch(...)``,
    guaranteeing exact numerical parity between batched training and per-row inference.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..data.assay_measurement import AXES as ASSAY_AXES, AssayTrack
from ..data.ectodomain import STANDARD_RECEPTOR_BUNDLE, ReceptorInput, resolve_receptor
from ..data.modular import (
    AA,
    SOURCE_LOCALIZATIONS,
    Observation,
)
from ..data.tcell_assay import TCellTrack
from .encoders import SequenceEncoder
from .groove_geometry import GrooveGeometryModule, unified_candidates_v2_cached
from .imgt_groove import (
    IMGT_AA_VOCAB_SIZE,
    IMGT_VOCAB_SIZE,
    POCKET_SLOT_SCHEME_UNION58,
    _short_core_gap_alignments,
    canonical_pocket_slot_indices,
    imgt_groove_slot_indices_seqonly,
    imgt_pan_class_aa_ids_seqonly,
    peptide_core_aa_ids,
)
from .mhc_trafficking import MHCTraffickingModule, NUM_TRAFFICKING_ROUTES, TRAFFICKING_ROUTES
from .ms_assay import (
    MS_ASSAY_AXES,
    MS_ASSAY_VOCAB,
    MSAssayLayer,
    PEP_BIOPHYS_DIM,
    peptide_biophys_25,
)
from .receptor_docking import ReceptorDockingModule
from .thymic_tolerance import THYMIC_FEATURE_DIM, HumanThymicIndex, thymic_foreignness_vector

_LN2_OVER_60_LOG10 = math.log10(math.log(2.0) / 60.0)
_AA_ASCII_LUT = np.zeros(128, dtype=np.int64)
for _idx, _ch in enumerate(AA, start=1):
    _AA_ASCII_LUT[ord(_ch)] = _idx

_FLANK_AA_LUT = np.full(128, 20, dtype=np.int64)  # 20 = PAD/absent flank
for _idx, _ch in enumerate(AA):
    _FLANK_AA_LUT[ord(_ch)] = _idx

_PATHWAY_NAMES: tuple[str, ...] = (
    "cytosolic_proteasome",
    "tap_transport",
    "erap_trimming",
    "plc_tapasin",
    "tapbpr",
)
_LOC_TO_IDX = {loc: idx for idx, loc in enumerate(SOURCE_LOCALIZATIONS)}
_COMP_ALIASES: dict[str, tuple[str, ...]] = {
    "TAPBPR": ("TAPBPL",),
    "HLA-DM": ("HLA_DMA", "HLA_DMB"),
    "HLA_DM": ("HLA_DMA", "HLA_DMB"),
    "HLA-DMA": ("HLA_DMA",),
    "HLA-DMB": ("HLA_DMB",),
    "HLA-DO": ("HLA_DOA", "HLA_DOB"),
    "HLA_DO": ("HLA_DOA", "HLA_DOB"),
    "HLA-DOA": ("HLA_DOA",),
    "HLA-DOB": ("HLA_DOB",),
}
_CYTOKINE_ALIASES: dict[str, str] = {"TNF": "TNFA", "TNF_ALPHA": "TNFA", "IFN_GAMMA": "IFNG"}
_CELL_TYPE_ALIASES: dict[str, str] = {
    "melanoma": "tumor_line",
    "hematologic_tumor": "tumor_line",
    "ebv_lcl": "b_lcl",
}
_INTERVENTION_ALIASES: dict[str, str] = {
    "drug:palbociclib": "palbociclib",
    "inhibitor:erap1": "erap1_inhibitor",
    "inhibitor:erap2": "erap2_inhibitor",
    "inhibitor:proteasome": "epoxomicin",
    "inhibitor:map2k1": "mek_inhibitor",
    "inhibitor:map2k2": "mek_inhibitor",
}


def _resolve_comp_targets(name: str, comp_to_idx: Mapping[str, int]) -> tuple[int, ...]:
    if name in comp_to_idx:
        return (comp_to_idx[name],)
    up = name.upper()
    if up in comp_to_idx:
        return (comp_to_idx[up],)
    norm = up.replace("-", "_")
    if norm in comp_to_idx:
        return (comp_to_idx[norm],)
    aliases = _COMP_ALIASES.get(up) or _COMP_ALIASES.get(norm)
    if aliases:
        return tuple(comp_to_idx[a] for a in aliases if a in comp_to_idx)
    return ()


DEFAULT_APM_COMPONENTS: tuple[str, ...] = (
    "B2M",
    "TAP1",
    "TAP2",
    "TAPBP",
    "TAPBPL",
    "ERAP1",
    "ERAP2",
    "CALR",
    "CANX",
    "PDIA3",
    "GANAB",
    "PSMB5",
    "PSMB8",
    "PSMB9",
    "PSMB10",
    "CIITA",
    "CD74",
    "HLA_DMA",
    "HLA_DMB",
    "HLA_DOA",
    "HLA_DOB",
    "CTSS",
    "CTSL",
    "CTSB",
    "IRF2",
    "SPPL3",
    "NLRC5",
)
DEFAULT_CYTOKINES: tuple[str, ...] = ("IFNG", "TNFA", "IFNA", "IFNB", "IL4", "GMCSF", "LPS")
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
DEFAULT_INTERVENTIONS: tuple[str, ...] = (
    "epoxomicin",
    "palbociclib",
    "erap1_inhibitor",
    "erap2_inhibitor",
    "mek_inhibitor",
)
DEFAULT_ENZYMES: tuple[str, ...] = (
    "none",
    "trypsin",
    "chymotrypsin",
    "lysc",
    "gluc",
    "proteasome_20s",
    "immunoproteasome_20s",
    "cathepsin_s",
    "cathepsin_l",
)
DEFAULT_BINDING_ENDPOINTS: tuple[str, ...] = (
    "ic50",
    "kd",
    "ec50",
    "kd_via_ic50",
    "kd_via_ec50",
    "qualitative_binding",
)
DEFAULT_VERIFIED_ASSAY_TRACKS: tuple[AssayTrack, ...] = (
    AssayTrack("ic50", "purified", "competitive", "radioactivity"),
    AssayTrack("ic50", "purified", "competitive", "fluorescence"),
    AssayTrack("kd", "purified", "direct", "fluorescence"),
    AssayTrack("ec50", "purified", "direct", "fluorescence"),
    AssayTrack("kd_via_ic50", "purified", "competitive", "radioactivity"),
    AssayTrack("kd_via_ec50", "purified", "direct", "fluorescence"),
)
DEFAULT_TCELL_FAMILIES: tuple[str, ...] = (
    "pmhc_multimer",
    "soluble_factor_release",
    "activation_or_proliferation",
    "cytotoxicity",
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


def _grad_scale(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Straight-through soft gradient scaler: identity forward, scaled backward."""
    if scale >= 1.0:
        return x
    if scale <= 0.0:
        return x.detach()
    return x * float(scale) + x.detach() * float(1.0 - scale)


DEFAULT_YEAST_DATASETS: tuple[str, ...] = (
    "huisman_2023_peptide_display_mhc2",
    "huisman_2022_pathogen_scmhc2",
    "holec_2025_sct_class1_yeast",
    "rappazzo_2020_scmhc2_yeast",
)
DEFAULT_QUANT_ABUNDANCE_DATASETS: tuple[str, ...] = (
    "bergseng_2015_dq",
    "pollock_2021_tomahaq",
    "wu_2019_lc_mrm",
)


VALID_ARCH_VARIANTS: tuple[str, ...] = (
    "v0_pure_learned",
    "v1_minimal_latent",
    "v2_imgt_latent",
    "v3_pocket_latent",
    "v4_dual_proc_latent",
    "v4_dual_geom_latent",
    "v5_biophys_fixed",
    "v7_holistic_learned",
)


@dataclass(frozen=True)
class PrestoV6Config:
    """Compact, sidecar-free configuration for ``PrestoV6``."""

    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    d_ff: int = 1024
    dropout: float = 0.1
    max_length: int = 512
    arch_variant: str = "v5_biophys_fixed"
    pocket_slot_scheme: str = POCKET_SLOT_SCHEME_UNION58
    pocket_rank: int = 32
    pocket_hidden: int = 192
    apc_dim: int = 64
    proc_dim: int = 64
    pres_dim: int = 128
    flank_window: int = 8
    components: tuple[str, ...] = DEFAULT_APM_COMPONENTS
    cytokines: tuple[str, ...] = DEFAULT_CYTOKINES
    cell_types: tuple[str, ...] = DEFAULT_CELL_TYPES
    interventions: tuple[str, ...] = DEFAULT_INTERVENTIONS
    enzymes: tuple[str, ...] = DEFAULT_ENZYMES
    assay_tracks: tuple[AssayTrack, ...] = DEFAULT_VERIFIED_ASSAY_TRACKS
    tcell_tracks: tuple[TCellTrack, ...] = ()
    use_thymic_tolerance: bool = False

    def __post_init__(self) -> None:
        if self.arch_variant not in VALID_ARCH_VARIANTS:
            raise ValueError(
                f"Unknown arch_variant={self.arch_variant!r}; expected one of {VALID_ARCH_VARIANTS}"
            )


@dataclass
class CausalPrediction:
    """Simultaneous Q0–Q5 outputs produced by a single ``PrestoV6.forward`` pass."""

    observation_id: str
    q0_biophysics: dict[str, Any] | None = None
    q1_peptide_availability: dict[str, Any] | None = None
    q2_loading_trafficking: dict[str, Any] | None = None
    q3_surface_abundance: dict[str, Any] | None = None
    q4_ms_observation: dict[str, Any] | None = None
    q5_effector_and_tcell: dict[str, Any] | None = None
    primary_value: torch.Tensor | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


class _UnifiedPocketBasis(nn.Module):
    """ONE pan-class 9 × S IMGT pocket bilinear contact basis with `_GAP_ID=20` short cores."""

    def __init__(
        self,
        *,
        pocket_slot_scheme: str = POCKET_SLOT_SCHEME_UNION58,
        d_rank: int = 32,
        d_hidden: int = 192,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.pocket_slot_scheme = str(pocket_slot_scheme)
        self.d_rank = int(d_rank)
        pocket_idx = torch.tensor(
            canonical_pocket_slot_indices(self.pocket_slot_scheme), dtype=torch.long
        )
        self.n_mhc = int(pocket_idx.numel())
        self.pocket_slot_idx: torch.Tensor
        self._p9_idx: torch.Tensor
        self._s_idx: torch.Tensor
        self._anchor_slots: torch.Tensor
        self.register_buffer("pocket_slot_idx", pocket_idx, persistent=False)
        self.register_buffer(
            "_p9_idx", torch.arange(9, dtype=torch.long).unsqueeze(0), persistent=False
        )
        self.register_buffer(
            "_s_idx", torch.arange(self.n_mhc, dtype=torch.long).unsqueeze(0), persistent=False
        )
        self.register_buffer(
            "_anchor_slots",
            torch.tensor([[0, 1, 2, 3, 5, 6, 7, 8]], dtype=torch.long),
            persistent=False,
        )

        self.pep_u = nn.Parameter(torch.randn(9, IMGT_AA_VOCAB_SIZE, self.d_rank) * 0.1)
        self.mhc_v = nn.Parameter(torch.randn(self.n_mhc, IMGT_AA_VOCAB_SIZE, self.d_rank) * 0.1)
        self.pep_bias = nn.Parameter(torch.zeros(9, IMGT_AA_VOCAB_SIZE))
        self.mhc_bias = nn.Parameter(torch.zeros(self.n_mhc, IMGT_AA_VOCAB_SIZE))
        self.empty_a_cost_raw = nn.Parameter(torch.tensor(-0.2))
        self.empty_f_cost_raw = nn.Parameter(torch.tensor(0.55))

        in_dim = 9 * self.n_mhc + 3
        self.linear_out = nn.Linear(in_dim, 3)
        mlp_out = nn.Linear(d_hidden // 2, 3)
        # Small non-zero init on linear_out so Step-1 gradients flow immediately into pep_u & mhc_v
        nn.init.normal_(self.linear_out.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.linear_out.bias)
        nn.init.zeros_(mlp_out.weight)
        nn.init.zeros_(mlp_out.bias)
        self.mlp_trunk = nn.Sequential(
            nn.Linear(in_dim, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.mlp_out = mlp_out
        self.hidden_dim = d_hidden // 2

    def _score_ids(
        self,
        core_ids: torch.Tensor,
        v_unique: torch.Tensor,
        mb_unique: torch.Tensor,
        allele_indices: torch.Tensor,
        pfr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, length = core_ids.shape
        if length == 9:
            p_idx = self._p9_idx.expand(bsz, -1)
            u = self.pep_u[p_idx, core_ids]
            pb = self.pep_bias[p_idx, core_ids].sum(-1)
        else:
            anchor_pos = [
                0,
                min(1, length - 1),
                min(2, length - 1),
                min(3, length - 1),
                max(0, length - 4),
                max(0, length - 3),
                max(0, length - 2),
                length - 1,
            ]
            anch = core_ids[:, anchor_pos]
            u_anch = self.pep_u[self._anchor_slots, anch]
            pb_anch = self.pep_bias[self._anchor_slots, anch]
            mid_ids = core_ids[:, 4 : length - 4]
            u_mid = self.pep_u[4, mid_ids].mean(dim=1, keepdim=True)
            pb_mid = self.pep_bias[4, mid_ids].mean(dim=1)
            u = torch.cat([u_anch[:, :4], u_mid, u_anch[:, 4:]], dim=1)
            pb = pb_anch.sum(-1) + pb_mid

        v = v_unique.index_select(0, allele_indices)
        mb = mb_unique.index_select(0, allele_indices)
        e_mat = torch.bmm(u, v.transpose(1, 2)) * (1.0 / math.sqrt(self.d_rank))
        flat = torch.cat([e_mat.reshape(bsz, -1), pfr.to(dtype=u.dtype)], dim=-1)
        hid = self.mlp_trunk(flat)
        out = self.linear_out(flat) + self.mlp_out(hid)
        base = (pb + mb).unsqueeze(-1)
        return out + torch.cat([base, base * 0.5, -base], dim=-1), hid

    def precompute_unique_alleles(
        self, unique_pan_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather pocket factors ONCE per unique allele ``[U_al, S, R]``."""
        pk = unique_pan_ids.index_select(1, self.pocket_slot_idx)
        s_idx = self._s_idx.expand(pk.size(0), -1)
        return self.mhc_v[s_idx, pk], self.mhc_bias[s_idx, pk].sum(-1)

    def forward_precomputed(
        self,
        core_ids: torch.Tensor,
        v_unique: torch.Tensor,
        mb_unique: torch.Tensor,
        allele_indices: torch.Tensor,
        pfr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(dg, koff, elut, pocket_hid)`` with `_GAP_ID` Mode A/B/C for L<9."""
        bsz, length = core_ids.shape
        if length < 9:
            mode_a, mode_b, mode_c = _short_core_gap_alignments(core_ids)
            all_9 = torch.cat([mode_a, mode_b, mode_c], dim=0)
            out_3, hid_3 = self._score_ids(
                all_9, v_unique, mb_unique, allele_indices.repeat(3), pfr.repeat(3, 1)
            )
            dg_3, koff_3, elut_3 = out_3.view(3, bsz, 3).unbind(-1)
            c_a = F.softplus(self.empty_a_cost_raw)
            c_f = F.softplus(self.empty_f_cost_raw)
            dg_pen = torch.stack([dg_3[0], dg_3[1] + c_a, dg_3[2] + c_f], dim=0)
            beta = 2.0
            weights = F.softmax(-beta * dg_pen, dim=0)
            dg = -torch.logsumexp(-beta * dg_pen, dim=0) / beta
            koff = (weights * koff_3).sum(dim=0)
            elut = (weights * elut_3).sum(dim=0)
            hid = (weights.unsqueeze(-1) * hid_3.view(3, bsz, -1)).sum(dim=0)
            return dg, koff, elut, hid
        out, hid = self._score_ids(core_ids, v_unique, mb_unique, allele_indices, pfr)
        return out[:, 0], out[:, 1], out[:, 2], hid


class _PairBiasedCrossAttn(nn.Module):
    """Multi-head cross-attention biased by a learned ``L_pep x L_mhc`` pairwise contact map."""

    def __init__(self, d_model: int, n_heads: int, contact_rank: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.contact_rank = int(contact_rank)
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.contact_u = nn.Linear(self.d_model, self.n_heads * self.contact_rank, bias=False)
        self.contact_v = nn.Linear(self.d_model, self.n_heads * self.contact_rank, bias=False)
        self.contact_scale = nn.Parameter(torch.full((self.n_heads,), 0.5))
        self.contact_to_pep = nn.Linear(2 * self.n_heads, self.d_model)
        nn.init.zeros_(self.contact_to_pep.weight)
        nn.init.zeros_(self.contact_to_pep.bias)

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        kv_pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute pair-biased cross-attention over ``(B, L_q, d)`` and ``(B, L_kv, d)``."""
        bsz, lq, _ = q_in.shape
        lkv = kv_in.size(1)
        h, dh, r = self.n_heads, self.d_head, self.contact_rank
        dt = q_in.dtype

        q = self.q_proj(q_in).view(bsz, lq, h, dh).transpose(1, 2)
        k = self.k_proj(kv_in).view(bsz, lkv, h, dh).transpose(1, 2)
        v = self.v_proj(kv_in).view(bsz, lkv, h, dh).transpose(1, 2)

        # Learned residue-by-residue contact tensor C [B, H, L_q, L_kv] (no hardcoded core)
        u = self.contact_u(q_in).view(bsz, lq, h, r).transpose(1, 2)
        vc = self.contact_v(kv_in).view(bsz, lkv, h, r).transpose(1, 2)
        c_raw = torch.matmul(u, vc.transpose(-2, -1)) * (1.0 / math.sqrt(float(r)))
        c_scaled = c_raw * self.contact_scale.view(1, h, 1, 1).to(dtype=dt)
        pad_4d = kv_pad_mask.view(bsz, 1, 1, lkv)
        c_masked = c_scaled.masked_fill(pad_4d, -1e4)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=c_masked)
        out = self.o_proj(attn_out.transpose(1, 2).reshape(bsz, lq, self.d_model))

        # Per-residue contact summary [max_j C, logsumexp_j C] fed directly back to peptide states
        c_max = c_masked.max(dim=-1).values  # (B, H, L_q)
        c_lse = torch.logsumexp(c_masked.float(), dim=-1).to(dtype=dt)  # (B, H, L_q)
        c_feat = torch.cat([c_max, c_lse], dim=1).transpose(1, 2)  # (B, L_q, 2*H)
        return out + self.contact_to_pep(c_feat)


class _SoftStructuralPocketExtractor(nn.Module):
    """Learned soft structural pocket alignment over raw ``(groove1, groove2)`` tokens.

    Extracts ``S`` canonical pocket representations directly from arbitrary vertebrate MHC
    groove sequences via learned cross-attention queries — ZERO IMGT numbering, ZERO
    58-slot lookup table, ZERO class-specific alignment rules.
    """

    def __init__(
        self,
        d_model: int,
        *,
        n_pockets: int = 32,
        n_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_pockets = int(n_pockets)
        self.pocket_queries = nn.Parameter(
            torch.randn(1, self.n_pockets, self.d_model) * (1.0 / math.sqrt(float(self.d_model)))
        )
        self.pos_proj = nn.Linear(3, self.d_model)
        nn.init.zeros_(self.pos_proj.weight)
        nn.init.zeros_(self.pos_proj.bias)
        self.xattn = nn.MultiheadAttention(self.d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        d_ff = max(2 * self.d_model, 256)
        self.ffn_gate = nn.Linear(self.d_model, d_ff)
        self.ffn_up = nn.Linear(self.d_model, d_ff)
        self.ffn_down = nn.Linear(d_ff, self.d_model)

    def forward(
        self,
        g_bank: torch.Tensor,
        g_pad_mask: torch.Tensor,
        g_pos_feats: torch.Tensor,
    ) -> torch.Tensor:
        """Map ``(U_al, max_g, d)`` raw groove tokens -> ``(U_al, S, d)`` aligned pockets."""
        u_al = g_bank.size(0)
        kv = g_bank + self.pos_proj(g_pos_feats)
        q = self.pocket_queries.to(device=g_bank.device, dtype=g_bank.dtype).expand(u_al, -1, -1)
        attn_out, _ = self.xattn(q, kv, kv, key_padding_mask=g_pad_mask, need_weights=False)
        h = self.norm1(q + attn_out)
        fn = self.norm2(h)
        h = h + self.ffn_down(F.silu(self.ffn_gate(fn)) * self.ffn_up(fn))
        return h


class GroovePhysicsCore(nn.Module):
    """Module 2 (Q0): Fully batched, strictly isolated intrinsic pMHC binding & stability."""

    def __init__(self, config: PrestoV6Config) -> None:
        super().__init__()
        d = int(config.d_model)
        self.d_model = d
        self.arch_variant = str(config.arch_variant)
        self.pure_learned = self.arch_variant == "v0_pure_learned"
        self.holistic_learned = self.arch_variant == "v7_holistic_learned"
        self.use_imgt_slots = self.arch_variant not in (
            "v0_pure_learned",
            "v1_minimal_latent",
            "v7_holistic_learned",
        )
        self.use_pocket_basis = self.arch_variant in (
            "v3_pocket_latent",
            "v4_dual_proc_latent",
            "v4_dual_geom_latent",
            "v5_biophys_fixed",
        )
        self.use_groove_geometry = self.arch_variant in (
            "v4_dual_geom_latent",
            "v5_biophys_fixed",
        )

        if self.holistic_learned:
            # Zero-sidecar, zero-hardcoding Q0:
            #   1. Learned Soft Structural Pocket Extractor (S=32 pockets over raw groove1+groove2)
            #   2. Groove-conditioned L_p x S peptide-pocket contact (breaks Cls I/II collision)
            #   3. Fast 2x pair-biased cross-attention over S=32 pockets + peptide SA + multi-scale
            #      continuous 1D convs (k in {3, 5, 7, 9, 11})
            #   4. Learned groove-conditioned partition sharpness beta(g1, g2)
            self.geometry = None
            self.reg_geom_mlp = None
            self.imgt_slot_emb = None
            self.pocket_basis = None
            self.pocket_hid_proj = None
            self.reg_beta_raw = None
            self._n_pockets = 32
            self.groove_chain_emb = nn.Embedding(2, d)
            nn.init.normal_(self.groove_chain_emb.weight, std=0.02)
            self.pocket_extractor = _SoftStructuralPocketExtractor(
                d, n_pockets=self._n_pockets, n_heads=config.n_heads, dropout=config.dropout
            )
            self.pep_pos_proj = nn.Linear(4, d)
            nn.init.zeros_(self.pep_pos_proj.weight)
            nn.init.zeros_(self.pep_pos_proj.bias)

            # Groove-conditioned peptide x soft-pocket bilinear contact map
            c_rank = max(24, d // 8)
            pep_mod_lin = nn.Linear(2 * d, d)
            nn.init.zeros_(pep_mod_lin.weight)
            nn.init.zeros_(pep_mod_lin.bias)
            self.pep_groove_mod = nn.Sequential(nn.LayerNorm(2 * d), pep_mod_lin)
            self.pep_contact_u = nn.Linear(d, c_rank, bias=False)
            self.mhc_contact_v = nn.Linear(d, c_rank, bias=False)
            self.contact_energy_head = nn.Linear(self._n_pockets, 1)
            nn.init.zeros_(self.contact_energy_head.weight)
            nn.init.zeros_(self.contact_energy_head.bias)
            self.contact_ctx_proj = nn.Linear(d, d)
            nn.init.zeros_(self.contact_ctx_proj.weight)
            nn.init.zeros_(self.contact_ctx_proj.bias)

            self.pb_xattn_1 = _PairBiasedCrossAttn(d, config.n_heads, c_rank)
            self.pb_norm_1 = nn.LayerNorm(d)
            self.pb_ffn_norm_1 = nn.LayerNorm(d)
            self.pb_ffn_gate_1 = nn.Linear(d, config.d_ff)
            self.pb_ffn_up_1 = nn.Linear(d, config.d_ff)
            self.pb_ffn_down_1 = nn.Linear(config.d_ff, d)

            # Peptide self-attention + continuous multi-scale 1D convs (k in {3,5,7,9,11})
            self.pep_self_attn = nn.MultiheadAttention(
                d, config.n_heads, dropout=config.dropout, batch_first=True
            )
            self.pep_self_norm = nn.LayerNorm(d)
            self.pep_ms_convs = nn.ModuleList(
                [nn.Conv1d(d, d, kernel_size=k, padding=k // 2, groups=d) for k in (3, 5, 7, 9, 11)]
            )
            self.pep_conv_out = nn.Linear(d, d)
            nn.init.zeros_(self.pep_conv_out.weight)
            nn.init.zeros_(self.pep_conv_out.bias)

            self.pb_xattn_2 = _PairBiasedCrossAttn(d, config.n_heads, c_rank)
            self.pb_norm_2 = nn.LayerNorm(d)
            self.pb_ffn_norm_2 = nn.LayerNorm(d)
            self.pb_ffn_gate_2 = nn.Linear(d, config.d_ff)
            self.pb_ffn_up_2 = nn.Linear(d, config.d_ff)
            self.pb_ffn_down_2 = nn.Linear(config.d_ff, d)

            # Learned groove-conditioned partition sharpness beta(g1, g2)
            beta_out = nn.Linear(64, 1)
            with torch.no_grad():
                nn.init.zeros_(beta_out.weight)
                beta_out.bias.fill_(0.5413)
            self.groove_beta_mlp = nn.Sequential(
                nn.LayerNorm(2 * d),
                nn.Linear(2 * d, 64),
                nn.GELU(),
                beta_out,
            )

            self._n_pool_q = 4
            self.allele_pool_q = nn.Sequential(
                nn.LayerNorm(2 * d),
                nn.Linear(2 * d, d),
                nn.GELU(),
                nn.Linear(d, self._n_pool_q * d),
            )
            self.pool_fuse = nn.Sequential(
                nn.LayerNorm((self._n_pool_q + 1) * d),
                nn.Linear((self._n_pool_q + 1) * d, d),
                nn.GELU(),
                nn.Linear(d, d),
            )
            self.pos_kd_head = nn.Linear(d, 1)
            with torch.no_grad():
                self.pos_kd_head.bias.fill_(2.6)
            self.hl_kd_center = nn.Parameter(torch.tensor(2.6))
            # Continuous yeast-display monotone assay adapters (per dataset)
            self.yeast_slope_raw = nn.ParameterDict(
                {ds: nn.Parameter(torch.tensor(0.5413)) for ds in DEFAULT_YEAST_DATASETS}
            )
            self.yeast_bias = nn.ParameterDict(
                {ds: nn.Parameter(torch.zeros(())) for ds in DEFAULT_YEAST_DATASETS}
            )
            y_res_out = nn.Linear(64, 1)
            nn.init.zeros_(y_res_out.weight)
            nn.init.zeros_(y_res_out.bias)
            self.yeast_res_head = nn.Sequential(
                nn.LayerNorm(d),
                nn.Linear(d, 64),
                nn.GELU(),
                y_res_out,
            )
        elif self.pure_learned:
            # 100% data-learned arbitrary-length binding core (zero hardcoded 9-mers, zero 58 IMGT
            # slots, zero hand-enumerated sliding registers, zero GrooveGeometry equations).
            self.geometry: GrooveGeometryModule | None = None
            self.reg_geom_mlp: nn.Module | None = None
            self.imgt_slot_emb: nn.Embedding | None = None
            self.pocket_basis: _UnifiedPocketBasis | None = None
            self.pocket_hid_proj: nn.Module | None = None
            self.reg_beta_raw: nn.Parameter | None = nn.Parameter(
                torch.tensor(0.5413)
            )  # 1.0 + softplus ~ 2.0
            self.groove_chain_emb = nn.Embedding(2, d)
            nn.init.normal_(self.groove_chain_emb.weight, std=0.02)
            self.pep_dist_n_emb = nn.Embedding(16, d)
            self.pep_dist_c_emb = nn.Embedding(16, d)
            nn.init.normal_(self.pep_dist_n_emb.weight, std=0.02)
            nn.init.normal_(self.pep_dist_c_emb.weight, std=0.02)
            self.pep_len_proj = nn.Linear(3, d)
            nn.init.zeros_(self.pep_len_proj.weight)
            nn.init.zeros_(self.pep_len_proj.bias)

            c_rank = max(16, d // 8)
            self.pb_xattn_1 = _PairBiasedCrossAttn(d, config.n_heads, c_rank)
            self.pb_norm_1 = nn.LayerNorm(d)
            self.pb_ffn_norm_1 = nn.LayerNorm(d)
            self.pb_ffn_gate_1 = nn.Linear(d, config.d_ff)
            self.pb_ffn_up_1 = nn.Linear(d, config.d_ff)
            self.pb_ffn_down_1 = nn.Linear(config.d_ff, d)

            # Peptide self-attention + depthwise local convs (learns arbitrary-length binding cores)
            self.pep_self_attn = nn.MultiheadAttention(
                d, config.n_heads, dropout=config.dropout, batch_first=True
            )
            self.pep_self_norm = nn.LayerNorm(d)
            self.pep_dw_conv3 = nn.Conv1d(d, d, kernel_size=3, padding=1, groups=d)
            self.pep_dw_conv5 = nn.Conv1d(d, d, kernel_size=5, padding=2, groups=d)
            self.pep_conv_out = nn.Linear(d, d)
            nn.init.zeros_(self.pep_conv_out.weight)
            nn.init.zeros_(self.pep_conv_out.bias)

            self.pb_xattn_2 = _PairBiasedCrossAttn(d, config.n_heads, c_rank)
            self.pb_norm_2 = nn.LayerNorm(d)
            self.pb_ffn_norm_2 = nn.LayerNorm(d)
            self.pb_ffn_gate_2 = nn.Linear(d, config.d_ff)
            self.pb_ffn_up_2 = nn.Linear(d, config.d_ff)
            self.pb_ffn_down_2 = nn.Linear(config.d_ff, d)

            # Learned allele-conditioned multi-query pooling + continuous position partition energy
            self._n_pool_q = 4
            self.allele_pool_q = nn.Sequential(
                nn.LayerNorm(2 * d),
                nn.Linear(2 * d, d),
                nn.GELU(),
                nn.Linear(d, self._n_pool_q * d),
            )
            self.pool_fuse = nn.Sequential(
                nn.LayerNorm((self._n_pool_q + 1) * d),
                nn.Linear((self._n_pool_q + 1) * d, d),
                nn.GELU(),
                nn.Linear(d, d),
            )
            self.pos_kd_head = nn.Linear(d, 1)
            with torch.no_grad():
                self.pos_kd_head.bias.fill_(2.6)
        else:
            if self.use_groove_geometry:
                self.geometry = GrooveGeometryModule(
                    d, use_topology_hint=False, hidden_dim=64, asymmetric_stretch_bulge=True
                )
                self.reg_geom_mlp = None
                self.reg_beta_raw = None
            else:
                self.geometry = None
                # General allele-conditioned register geometry MLP replacing fragile 6-param eq
                reg_g_out = nn.Linear(64, 1)
                nn.init.zeros_(reg_g_out.weight)
                nn.init.zeros_(reg_g_out.bias)
                self.reg_geom_mlp = nn.Sequential(
                    nn.LayerNorm(2 * d + 6),
                    nn.Linear(2 * d + 6, 64),
                    nn.GELU(),
                    reg_g_out,
                )
                self.reg_beta_raw = nn.Parameter(torch.tensor(0.5413))  # 1.0 + softplus ~ 2.0

            if self.use_imgt_slots:
                self.imgt_slot_emb = nn.Embedding(IMGT_VOCAB_SIZE, d)
                nn.init.normal_(self.imgt_slot_emb.weight, std=0.02)
            else:
                self.imgt_slot_emb = None

            self.cross_attn_1 = nn.MultiheadAttention(
                d, config.n_heads, dropout=config.dropout, batch_first=True
            )
            self.cross_norm_1 = nn.LayerNorm(d)
            self.ffn_norm = nn.LayerNorm(d)
            self.ffn_gate = nn.Linear(d, config.d_ff)
            self.ffn_up = nn.Linear(d, config.d_ff)
            self.ffn_down = nn.Linear(config.d_ff, d)
            self.cross_attn_2 = nn.MultiheadAttention(
                d, config.n_heads, dropout=config.dropout, batch_first=True
            )
            self.cross_norm_2 = nn.LayerNorm(d)

            # Explicit 9-slot register representation [R, 9, d] -> [R, d]
            self.d_slot = max(16, d // 4)
            self.reg_slot_w = nn.Parameter(torch.randn(9, d, self.d_slot) * (1.0 / math.sqrt(d)))
            self.reg_slot_out = nn.Sequential(
                nn.LayerNorm(9 * self.d_slot),
                nn.Linear(9 * self.d_slot, d),
                nn.GELU(),
                nn.Linear(d, d),
            )

            pfr_out = nn.Linear(d, d)
            nn.init.zeros_(pfr_out.weight)
            nn.init.zeros_(pfr_out.bias)
            self.pfr_proj = nn.Sequential(
                nn.LayerNorm(2 * d + 3),
                nn.Linear(2 * d + 3, d),
                nn.GELU(),
                pfr_out,
            )

            if self.use_pocket_basis:
                self.pocket_basis = _UnifiedPocketBasis(
                    pocket_slot_scheme=config.pocket_slot_scheme,
                    d_rank=config.pocket_rank,
                    d_hidden=config.pocket_hidden,
                    dropout=config.dropout,
                )
                pk_h_out = nn.Linear(self.pocket_basis.hidden_dim, d)
                nn.init.zeros_(pk_h_out.weight)
                nn.init.zeros_(pk_h_out.bias)
                self.pocket_hid_proj = nn.Sequential(
                    nn.LayerNorm(self.pocket_basis.hidden_dim),
                    pk_h_out,
                )
            else:
                self.pocket_basis = None
                self.pocket_hid_proj = None

        # Equilibrium affinity head (trained by binding + elution) + decoupled kinetic stability
        # head (reads z_bind + detached log10_kd so 2M elution rows can NEVER swamp half_life!)
        self.kd_head = nn.Linear(d, 1)
        self.koff_head = nn.Linear(d, 1)
        with torch.no_grad():
            self.kd_head.bias.fill_(0.0 if (self.pure_learned or self.holistic_learned) else 2.6)
            if self.pure_learned or self.holistic_learned:
                nn.init.zeros_(self.kd_head.weight)
            self.koff_head.bias.fill_(0.0)
        self.hl_bias = nn.Parameter(torch.tensor(2.0))  # ~100 min baseline
        self.hl_kd_slope_raw = nn.Parameter(torch.tensor(-0.6))  # softplus ~ 0.44
        self.tm_slope_raw = nn.Parameter(torch.tensor(2.0))
        self.tm_intercept = nn.Parameter(torch.tensor(48.0))
        self.td50_offset = nn.Parameter(torch.tensor(-2.0))
        if not (self.pure_learned or self.holistic_learned):
            self.pocket_dg_scale = nn.Parameter(torch.tensor(1.0))
            self.pocket_koff_scale = nn.Parameter(torch.tensor(0.5))
            self.pocket_elut_scale = nn.Parameter(torch.tensor(1.0))
            # Continuous sequence-conditioned allele x peptide-length preference (zero class splits)
            al_len_out = nn.Linear(64, 1)
            nn.init.zeros_(al_len_out.weight)
            nn.init.zeros_(al_len_out.bias)
            self.allele_len_head = nn.Sequential(
                nn.LayerNorm(2 * d + 4),
                nn.Linear(2 * d + 4, 64),
                nn.GELU(),
                al_len_out,
            )

        self.endpoint_bias = nn.ParameterDict(
            {ep: nn.Parameter(torch.zeros(())) for ep in DEFAULT_BINDING_ENDPOINTS}
        )
        self.endpoint_slope_raw = nn.ParameterDict(
            {ep: nn.Parameter(torch.tensor(0.5413)) for ep in DEFAULT_BINDING_ENDPOINTS}
        )
        self.qual_temp_raw = nn.Parameter(torch.tensor(0.5413))
        self.qual_cutoff = nn.Parameter(torch.tensor(2.7))
        self.method_axis_bias = nn.ParameterDict(
            {
                f"{axis}__{val}": nn.Parameter(torch.zeros(()))
                for axis, vals in ASSAY_AXES.items()
                for val in vals
                if val != "unknown"
            }
        )
        # Assay-detector calibration offset for kinetic half_life (separates radioactivity SPA
        # vs fluorescence assay offsets while keeping intrinsic physical log10_half_life shared)
        self.hl_detector_bias = nn.ParameterDict(
            {
                str(val): nn.Parameter(torch.zeros(()))
                for val in ASSAY_AXES.get("detector", ())
                if val != "unknown"
            }
        )
        self.assay_tracks = tuple(config.assay_tracks)

    def score_pairs_batch(
        self,
        unique_pairs: Sequence[tuple[str, str, str] | tuple[str, str, str, str | None]],
        enc_pooled: Mapping[str, torch.Tensor],
        enc_states: Mapping[str, torch.Tensor],
    ) -> dict[str, Any]:
        """Batched Q0 scoring across deduplicated ``(peptide, groove1, groove2)`` pairs.

        Strictly sequence-only (zero ``mhc_class`` metadata or groove-length heuristics).
        """
        if self.holistic_learned:
            return self._score_pairs_holistic_learned(unique_pairs, enc_pooled, enc_states)
        if self.pure_learned:
            return self._score_pairs_pure_learned(unique_pairs, enc_pooled, enc_states)

        n_pairs = len(unique_pairs)
        first_t = next(iter(enc_pooled.values()))
        dev, dt = first_t.device, first_t.dtype

        # 1. Deduplicate unique alleles by (groove1, groove2) ONLY (strictly sequence-only)
        allele_to_idx: dict[tuple[str, str], int] = {}
        unique_alleles: list[tuple[str, str]] = []
        pair_allele_idx: list[int] = []
        for pair in unique_pairs:
            g1, g2 = pair[1], pair[2]
            ak = (g1, g2)
            ai = allele_to_idx.get(ak)
            if ai is None:
                ai = len(unique_alleles)
                allele_to_idx[ak] = ai
                unique_alleles.append(ak)
            pair_allele_idx.append(ai)

        n_al = len(unique_alleles)
        g1_u = torch.stack([enc_pooled[g1] for g1, _ in unique_alleles], dim=0)
        g2_u = torch.stack([enc_pooled[g2] for _, g2 in unique_alleles], dim=0)
        if self.geometry is not None:
            geom_u = self.geometry.predict_allele_params(g1_u, g2_u)
        else:
            half = torch.full((n_al,), 0.5, device=dev, dtype=dt)
            geom_u = {
                "open_n": half,
                "open_c": half,
                "pref_core_len": torch.full((n_al,), 9.0, device=dev, dtype=dt),
                "bulge_stiffness": torch.zeros((n_al,), device=dev, dtype=dt),
                "reg_beta_scale": torch.full((n_al,), 2.0, device=dev, dtype=dt),
                "stretch_stiffness": torch.zeros((n_al,), device=dev, dtype=dt),
            }

        # Build padded groove bank [U_al, L_g_max, d] (with or without IMGT slot embeddings)
        g_tok_list: list[torch.Tensor] = []
        pan_id_rows: list[tuple[int, ...]] = []
        for g1, g2 in unique_alleles:
            st1, st2 = enc_states[g1], enc_states[g2]
            if self.imgt_slot_emb is not None:
                s1_idx, s2_idx = imgt_groove_slot_indices_seqonly(g1, g2)
                i1 = torch.tensor(s1_idx[: st1.size(0)], dtype=torch.long, device=dev)
                i2 = torch.tensor(s2_idx[: st2.size(0)], dtype=torch.long, device=dev)
                g_tok_list.append(
                    torch.cat([st1 + self.imgt_slot_emb(i1), st2 + self.imgt_slot_emb(i2)], dim=0)
                )
            else:
                g_tok_list.append(torch.cat([st1, st2], dim=0))
            if self.pocket_basis is not None:
                pan_id_rows.append(imgt_pan_class_aa_ids_seqonly(g1, g2))

        max_g = max(t.size(0) for t in g_tok_list)
        g_bank = torch.zeros((n_al, max_g, self.d_model), device=dev, dtype=dt)
        g_pad_mask = torch.ones((n_al, max_g), device=dev, dtype=torch.bool)
        for i, gt in enumerate(g_tok_list):
            lg = gt.size(0)
            g_bank[i, :lg] = gt
            g_pad_mask[i, :lg] = False

        v_u: torch.Tensor | None = None
        mb_u: torch.Tensor | None = None
        if self.pocket_basis is not None:
            unique_pan_t = torch.tensor(pan_id_rows, dtype=torch.long, device=dev)
            v_u, mb_u = self.pocket_basis.precompute_unique_alleles(unique_pan_t)

        # 2. Run pair-level cross-attention ONCE per unique (peptide, allele) pair
        pair_al_t = torch.tensor(pair_allele_idx, dtype=torch.long, device=dev)
        pep_lens = [len(pair[0]) for pair in unique_pairs]
        max_p = max(pep_lens)
        p_bank = torch.zeros((n_pairs, max_p, self.d_model), device=dev, dtype=dt)
        for p_i, pair in enumerate(unique_pairs):
            ps = enc_states[pair[0]]
            p_bank[p_i, : ps.size(0)] = ps

        h_pair = torch.empty((n_pairs, max_p, self.d_model), device=dev, dtype=dt)
        pair_chunk = 256
        for s0 in range(0, n_pairs, pair_chunk):
            s1 = min(n_pairs, s0 + pair_chunk)
            q_c = p_bank[s0:s1]
            al_c = pair_al_t[s0:s1]
            kv_c = g_bank.index_select(0, al_c)
            kpm_c = g_pad_mask.index_select(0, al_c)
            h1, _ = self.cross_attn_1(q_c, kv_c, kv_c, key_padding_mask=kpm_c, need_weights=False)
            hc = self.cross_norm_1(q_c + h1)
            fn = self.ffn_norm(hc)
            hc = hc + self.ffn_down(F.silu(self.ffn_gate(fn)) * self.ffn_up(fn))
            h2, _ = self.cross_attn_2(hc, kv_c, kv_c, key_padding_mask=kpm_c, need_weights=False)
            h_pair[s0:s1] = self.cross_norm_2(hc + h2)

        zero_col = torch.zeros((n_pairs, 1, self.d_model), device=dev, dtype=dt)
        h_csum = torch.cat([zero_col, h_pair.cumsum(dim=1)], dim=1)  # (P, max_p + 1, d)
        p_csum = torch.cat([zero_col, p_bank.cumsum(dim=1)], dim=1)  # (P, max_p + 1, d)

        # 3. Flatten all candidate registers across all pairs
        reg_pair_ids: list[int] = []
        reg_allele_ids: list[int] = []
        reg_starts: list[int] = []
        reg_ends: list[int] = []
        reg_pep_lens: list[int] = []
        reg_n_ext: list[float] = []
        reg_c_ext: list[float] = []
        reg_c_len: list[float] = []
        reg_pfr_nums: list[tuple[float, float, float]] = []
        by_core_len: dict[int, list[tuple[int, int, tuple[int, ...]]]] = {}
        pair_reg_spans: list[tuple[int, int]] = []
        pair_reg_cands: list[tuple[tuple[int, str, tuple[float, float, float]], ...]] = []

        r_cursor = 0
        for p_i, pair in enumerate(unique_pairs):
            pep = pair[0]
            ai = pair_allele_idx[p_i]
            cands = unified_candidates_v2_cached(pep)
            pair_reg_cands.append(cands)
            pair_reg_spans.append((r_cursor, r_cursor + len(cands)))
            lp = len(pep)
            for st, core, pfr_vals in cands:
                cl = len(core)
                if self.pocket_basis is not None:
                    by_core_len.setdefault(cl, []).append((r_cursor, ai, peptide_core_aa_ids(core)))
                reg_pair_ids.append(p_i)
                reg_allele_ids.append(ai)
                reg_starts.append(st)
                reg_ends.append(st + cl)
                reg_pep_lens.append(lp)
                reg_n_ext.append(float(st))
                reg_c_ext.append(float(max(0, lp - st - cl)))
                reg_c_len.append(float(cl))
                reg_pfr_nums.append(pfr_vals)
                r_cursor += 1

        n_reg_tot = r_cursor
        r_pair_t = torch.tensor(reg_pair_ids, dtype=torch.long, device=dev)
        r_al_t = torch.tensor(reg_allele_ids, dtype=torch.long, device=dev)
        r_st_t = torch.tensor(reg_starts, dtype=torch.long, device=dev)
        r_en_t = torch.tensor(reg_ends, dtype=torch.long, device=dev)
        r_lp_t = torch.tensor(reg_pep_lens, dtype=torch.long, device=dev)
        r_cl_i = r_en_t - r_st_t
        r_cl_f = torch.tensor(reg_c_len, device=dev, dtype=dt)
        r_ne_f = torch.tensor(reg_n_ext, device=dev, dtype=dt)
        r_ce_f = torch.tensor(reg_c_ext, device=dev, dtype=dt)

        # Explicit 9-slot register extraction [R, 9, d] (P1,P2,P3,P4,P5_mid,P6,P7,P8,P9)
        h_mean = (h_csum[r_pair_t, r_en_t] - h_csum[r_pair_t, r_st_t]) / r_cl_f.unsqueeze(-1)
        idx_p1 = r_st_t
        idx_p2 = r_st_t + torch.clamp(r_cl_i - 1, max=1)
        idx_p3 = r_st_t + torch.clamp(r_cl_i - 1, max=2)
        idx_p4 = r_st_t + torch.clamp(r_cl_i - 1, max=3)
        idx_p6 = r_st_t + torch.clamp(r_cl_i - 4, min=0)
        idx_p7 = r_st_t + torch.clamp(r_cl_i - 3, min=0)
        idx_p8 = r_st_t + torch.clamp(r_cl_i - 2, min=0)
        idx_p9 = r_en_t - 1
        # Mid bulge slot P5: exact residue st+4 for 9-mers, mean of [st+4..en-4) for >9, mid for <9
        mid_lo = r_st_t + 4
        mid_hi = r_en_t - 4
        has_bulge = r_cl_i >= 9
        mid_span = (mid_hi - mid_lo).clamp_min(1).to(dtype=dt).unsqueeze(-1)
        p5_bulge = (
            h_csum[r_pair_t, mid_hi.clamp_min(0)] - h_csum[r_pair_t, mid_lo.clamp(max=max_p)]
        ) / mid_span
        p5_short = h_pair[r_pair_t, r_st_t + (r_cl_i // 2)]
        h_p5 = torch.where(has_bulge.unsqueeze(-1), p5_bulge, p5_short)
        slots_9 = torch.stack(
            [
                h_pair[r_pair_t, idx_p1],
                h_pair[r_pair_t, idx_p2],
                h_pair[r_pair_t, idx_p3],
                h_pair[r_pair_t, idx_p4],
                h_p5,
                h_pair[r_pair_t, idx_p6],
                h_pair[r_pair_t, idx_p7],
                h_pair[r_pair_t, idx_p8],
                h_pair[r_pair_t, idx_p9],
            ],
            dim=1,
        )  # (R, 9, d)
        slot_proj = torch.einsum("rpd,pdk->rpk", slots_9, self.reg_slot_w).reshape(
            n_reg_tot, 9 * self.d_slot
        )
        pooled_all = 0.5 * h_mean + self.reg_slot_out(slot_proj)

        op_n_all = geom_u["open_n"].index_select(0, r_al_t)
        op_c_all = geom_u["open_c"].index_select(0, r_al_t)
        pfr_n_raw = p_csum[r_pair_t, r_st_t] / r_ne_f.clamp_min(1.0).unsqueeze(-1)
        pfr_n_raw = pfr_n_raw * (r_st_t > 0).to(dt).unsqueeze(-1)
        pfr_c_raw = (p_csum[r_pair_t, r_lp_t] - p_csum[r_pair_t, r_en_t]) / r_ce_f.clamp_min(
            1.0
        ).unsqueeze(-1)
        pfr_c_raw = pfr_c_raw * (r_en_t < r_lp_t).to(dt).unsqueeze(-1)
        pfr_t_all = torch.tensor(reg_pfr_nums, device=dev, dtype=dt)
        if self.use_groove_geometry:
            pfr_gated_all = torch.stack(
                [pfr_t_all[:, 0] * op_n_all, pfr_t_all[:, 1] * op_c_all, pfr_t_all[:, 2]], dim=-1
            )
            pfr_n_in = pfr_n_raw * op_n_all.unsqueeze(-1)
            pfr_c_in = pfr_c_raw * op_c_all.unsqueeze(-1)
        else:
            pfr_gated_all = pfr_t_all
            pfr_n_in = pfr_n_raw
            pfr_c_in = pfr_c_raw
        reg_hidden = pooled_all + self.pfr_proj(
            torch.cat([pfr_n_in, pfr_c_in, pfr_gated_all], dim=-1)
        )

        # Optional unblurred 9x58 IMGT pocket basis (v3, v4, v5)
        dg_pb_all = torch.zeros((n_reg_tot,), device=dev, dtype=dt)
        koff_pb_all = torch.zeros((n_reg_tot,), device=dev, dtype=dt)
        elut_pb_all = torch.zeros((n_reg_tot,), device=dev, dtype=dt)
        if self.pocket_basis is not None and v_u is not None and mb_u is not None:
            pk_hid_all = torch.empty(
                (n_reg_tot, self.pocket_basis.hidden_dim), device=dev, dtype=dt
            )
            for _cl, items in by_core_len.items():
                r_idxs = torch.tensor([x[0] for x in items], dtype=torch.long, device=dev)
                al_idxs = torch.tensor([x[1] for x in items], dtype=torch.long, device=dev)
                core_ids_t = torch.tensor([x[2] for x in items], dtype=torch.long, device=dev)
                dg_pb, koff_pb, elut_pb, pk_hid = self.pocket_basis.forward_precomputed(
                    core_ids_t, v_u, mb_u, al_idxs, pfr_gated_all.index_select(0, r_idxs)
                )
                dg_pb_all.index_copy_(0, r_idxs, dg_pb.to(dtype=dt))
                koff_pb_all.index_copy_(0, r_idxs, koff_pb.to(dtype=dt))
                elut_pb_all.index_copy_(0, r_idxs, elut_pb.to(dtype=dt))
                pk_hid_all.index_copy_(0, r_idxs, pk_hid.to(dtype=dt))
            if self.pocket_hid_proj is not None:
                reg_hidden = reg_hidden + self.pocket_hid_proj(pk_hid_all)

        # 4. Register geometry penalty / learned gate + thermodynamic pooling + decoupled stability
        if self.geometry is not None:
            geom_r = {k: v.index_select(0, r_al_t) for k, v in geom_u.items()}
            dg_geom = self.geometry.register_energy_delta(geom_r, r_ne_f, r_ce_f, r_cl_f)
            beta_r = geom_r["reg_beta_scale"].clamp_min(1.0)
            beta_p = geom_u["reg_beta_scale"].index_select(0, pair_al_t).clamp_min(1.0)
        else:
            assert self.reg_geom_mlp is not None and self.reg_beta_raw is not None
            geom_feats = torch.stack(
                [
                    torch.log1p(r_ne_f),
                    torch.log1p(r_ce_f),
                    (r_cl_f - 9.0) / 4.0,
                    (r_ne_f > 0.0).to(dtype=dt),
                    (r_ce_f > 0.0).to(dtype=dt),
                    torch.log1p(r_lp_t.to(dtype=dt)) / 4.0,
                ],
                dim=-1,
            )
            dg_geom = self.reg_geom_mlp(
                torch.cat(
                    [g1_u.index_select(0, r_al_t), g2_u.index_select(0, r_al_t), geom_feats],
                    dim=-1,
                )
            ).squeeze(-1)
            beta_scalar = 1.0 + F.softplus(self.reg_beta_raw)
            beta_r = beta_scalar.expand(n_reg_tot)
            beta_p = beta_scalar.expand(n_pairs)

        log10_kd_r = self.kd_head(reg_hidden).squeeze(-1) + dg_geom
        if self.use_pocket_basis:
            log10_kd_r = log10_kd_r + self.pocket_dg_scale * dg_pb_all

        lse_neg, reg_weights = _segment_logsumexp_and_softmax(
            -beta_r * log10_kd_r, r_pair_t, n_pairs
        )
        log10_kd = -lse_neg / beta_p

        pooled_hidden = torch.zeros((n_pairs, self.d_model), device=dev, dtype=dt).index_add_(
            0, r_pair_t, (reg_weights.unsqueeze(-1) * reg_hidden).to(dtype=dt)
        )

        # Decoupled kinetic stability head: inherits equilibrium affinity (detached!) + learns
        # kinetic residual strictly from stability data (100% immune to elution swamping!).
        hl_kd_term = F.softplus(self.hl_kd_slope_raw) * (2.6 - log10_kd.detach())
        log10_hl = self.hl_bias + hl_kd_term + self.koff_head(pooled_hidden).squeeze(-1)
        if self.use_pocket_basis:
            koff_pb_pooled = torch.zeros((n_pairs,), device=dev, dtype=dt).index_add_(
                0, r_pair_t, (reg_weights * koff_pb_all).to(dtype=dt)
            )
            log10_hl = log10_hl - self.pocket_koff_scale * koff_pb_pooled
        # Exact physical identities preserved: t_1/2 = ln(2)/k_off and K_d = k_off/k_on
        log10_koff = _LN2_OVER_60_LOG10 - log10_hl
        log10_kon = log10_koff - log10_kd + 9.0
        tm = self.tm_intercept + F.softplus(self.tm_slope_raw) * log10_hl
        td50 = tm + self.td50_offset

        # Continuous allele x length preference on intrinsic elution/binding affinity
        lp_f = torch.tensor(pep_lens, device=dev, dtype=dt)
        len_feats = torch.stack(
            [
                torch.log(lp_f.clamp_min(1.0) / 9.0),
                (lp_f - 9.0) / 10.0,
                lp_f.clamp(max=15.0) / 15.0,
                (lp_f - 15.0).clamp(min=0.0) / 15.0,
            ],
            dim=-1,
        )
        al_len_delta = self.allele_len_head(
            torch.cat(
                [g1_u.index_select(0, pair_al_t), g2_u.index_select(0, pair_al_t), len_feats],
                dim=-1,
            )
        ).squeeze(-1)
        if self.use_pocket_basis:
            elut_contact = (
                self.pocket_elut_scale
                * torch.zeros((n_pairs,), device=dev, dtype=dt).index_add_(
                    0, r_pair_t, (reg_weights * elut_pb_all).to(dtype=dt)
                )
                + al_len_delta
            )
        else:
            elut_contact = al_len_delta

        # 5. Simultaneous monotone Cheng–Prusoff binding assay outputs (vectorized over all pairs)
        binding_assays: dict[str, torch.Tensor] = {}
        for ep in DEFAULT_BINDING_ENDPOINTS:
            if ep == "qualitative_binding":
                binding_assays[ep] = F.softplus(self.qual_temp_raw) * (self.qual_cutoff - log10_kd)
            else:
                binding_assays[ep] = (
                    F.softplus(self.endpoint_slope_raw[ep]) * log10_kd + self.endpoint_bias[ep]
                )
        for track in self.assay_tracks:
            base_val = binding_assays.get(track.endpoint, log10_kd)
            delta = base_val.new_zeros(())
            for axis, val in (
                ("preparation", track.preparation),
                ("mechanism", track.mechanism),
                ("detector", track.detector),
            ):
                k = f"{axis}__{val}"
                if k in self.method_axis_bias:
                    delta = delta + self.method_axis_bias[k]
            binding_assays[track.key] = base_val + delta

        geom_p = {k: v.index_select(0, pair_al_t) for k, v in geom_u.items()}
        return {
            "log10_kd": log10_kd,
            "log10_koff": log10_koff,
            "log10_kon": log10_kon,
            "log10_half_life": log10_hl,
            "tm": tm,
            "td50": td50,
            "binding_assays": binding_assays,
            "groove_geometry": geom_p,
            "pooled_hidden": pooled_hidden,
            "elut_contact": elut_contact,
            "register_weights_flat": reg_weights,
            "pair_reg_spans": pair_reg_spans,
            "pair_reg_cands": pair_reg_cands,
        }

    def _score_pairs_pure_learned(
        self,
        unique_pairs: Sequence[tuple[str, str, str] | tuple[str, str, str, str | None]],
        enc_pooled: Mapping[str, torch.Tensor],
        enc_states: Mapping[str, torch.Tensor],
    ) -> dict[str, Any]:
        """100% data-learned Q0 forward pass: zero hardcoded 9-mers, pockets, or IMGT slots."""
        n_pairs = len(unique_pairs)
        first_t = next(iter(enc_pooled.values()))
        dev, dt = first_t.device, first_t.dtype

        allele_to_idx: dict[tuple[str, str], int] = {}
        unique_alleles: list[tuple[str, str]] = []
        pair_allele_idx: list[int] = []
        for pair in unique_pairs:
            ak = (pair[1], pair[2])
            ai = allele_to_idx.get(ak)
            if ai is None:
                ai = len(unique_alleles)
                allele_to_idx[ak] = ai
                unique_alleles.append(ak)
            pair_allele_idx.append(ai)

        n_al = len(unique_alleles)
        g1_u = torch.stack([enc_pooled[g1] for g1, _ in unique_alleles], dim=0)
        g2_u = torch.stack([enc_pooled[g2] for _, g2 in unique_alleles], dim=0)

        # Raw MHC groove tokens with learned 2-chain identity embedding (zero IMGT alignment!)
        c0 = self.groove_chain_emb.weight[0].to(dtype=dt)
        c1 = self.groove_chain_emb.weight[1].to(dtype=dt)
        g_tok_list = [
            torch.cat([enc_states[g1] + c0, enc_states[g2] + c1], dim=0)
            for g1, g2 in unique_alleles
        ]
        max_g = max(t.size(0) for t in g_tok_list)
        g_bank = torch.zeros((n_al, max_g, self.d_model), device=dev, dtype=dt)
        g_pad_mask = torch.ones((n_al, max_g), device=dev, dtype=torch.bool)
        for i, gt in enumerate(g_tok_list):
            lg = gt.size(0)
            g_bank[i, :lg] = gt
            g_pad_mask[i, :lg] = False

        # Terminus-aware raw peptide states (works identically on ANY peptide length L=5..40)
        pep_lens = [len(pair[0]) for pair in unique_pairs]
        max_p = max(pep_lens)
        p_bank = torch.zeros((n_pairs, max_p, self.d_model), device=dev, dtype=dt)
        for p_i, pair in enumerate(unique_pairs):
            ps = enc_states[pair[0]]
            p_bank[p_i, : ps.size(0)] = ps
        lp_t = torch.tensor(pep_lens, dtype=torch.long, device=dev)
        pos_grid = torch.arange(max_p, dtype=torch.long, device=dev).unsqueeze(0)  # (1, max_p)
        p_pad_mask = pos_grid >= lp_t.unsqueeze(1)
        dn_idx = pos_grid.clamp(max=15).expand(n_pairs, max_p)
        dc_idx = (lp_t.unsqueeze(1) - 1 - pos_grid).clamp(min=0, max=15)
        denom = (lp_t - 1).clamp_min(1).to(dtype=dt).unsqueeze(1)
        pos_f = pos_grid.to(dtype=dt)
        f_n = (pos_f / denom).clamp(0.0, 1.0)
        f_c = ((lp_t.to(dtype=dt).unsqueeze(1) - 1.0 - pos_f) / denom).clamp(0.0, 1.0)
        f_l = (torch.log(lp_t.to(dtype=dt).clamp_min(1.0)) / 4.0).unsqueeze(1).expand(-1, max_p)
        p_geom_f = torch.stack([f_n, f_c, f_l], dim=-1)
        p_valid = (~p_pad_mask).to(dtype=dt).unsqueeze(-1)
        p_bank = (
            p_bank
            + self.pep_dist_n_emb(dn_idx).to(dtype=dt)
            + self.pep_dist_c_emb(dc_idx).to(dtype=dt)
            + self.pep_len_proj(p_geom_f)
        ) * p_valid

        # Pair-biased peptide <-> MHC interaction + peptide self-attn/conv (zero register loop!)
        pair_al_t = torch.tensor(pair_allele_idx, dtype=torch.long, device=dev)
        h_pair = torch.empty((n_pairs, max_p, self.d_model), device=dev, dtype=dt)
        pair_chunk = 256
        for s0 in range(0, n_pairs, pair_chunk):
            s1 = min(n_pairs, s0 + pair_chunk)
            hc = p_bank[s0:s1]
            pm_c = p_pad_mask[s0:s1]
            pv_c = (~pm_c).to(dtype=dt).unsqueeze(-1)
            al_c = pair_al_t[s0:s1]
            kv_c = g_bank.index_select(0, al_c)
            kpm_c = g_pad_mask.index_select(0, al_c)

            # Block 1: pair-biased peptide -> MHC cross-attention + SwiGLU FFN
            hc = self.pb_norm_1(hc + self.pb_xattn_1(hc, kv_c, kpm_c)) * pv_c
            fn1 = self.pb_ffn_norm_1(hc)
            hc = (
                hc + self.pb_ffn_down_1(F.silu(self.pb_ffn_gate_1(fn1)) * self.pb_ffn_up_1(fn1))
            ) * pv_c

            # Block 2: peptide self-attention + multi-scale local 1D convs (arbitrary core lengths)
            sa, _ = self.pep_self_attn(hc, hc, hc, key_padding_mask=pm_c, need_weights=False)
            hc = self.pep_self_norm(hc + sa) * pv_c
            ht = hc.transpose(1, 2)
            conv_h = F.gelu(self.pep_dw_conv3(ht)) + F.gelu(self.pep_dw_conv5(ht))
            hc = (hc + self.pep_conv_out(conv_h.transpose(1, 2))) * pv_c

            # Block 3: second pair-biased peptide -> MHC cross-attention + SwiGLU FFN
            hc = self.pb_norm_2(hc + self.pb_xattn_2(hc, kv_c, kpm_c)) * pv_c
            fn2 = self.pb_ffn_norm_2(hc)
            hc = (
                hc + self.pb_ffn_down_2(F.silu(self.pb_ffn_gate_2(fn2)) * self.pb_ffn_up_2(fn2))
            ) * pv_c
            h_pair[s0:s1] = hc

        # Continuous learned partition function over peptide positions (discovers sliding cores!)
        assert self.reg_beta_raw is not None
        beta = 1.0 + F.softplus(self.reg_beta_raw)
        kd_pos = self.pos_kd_head(h_pair).squeeze(-1)  # (P, max_p)
        neg_scaled = (-beta * kd_pos).masked_fill(p_pad_mask, -1e4)
        lse_neg = torch.logsumexp(neg_scaled.float(), dim=1).to(dtype=dt)
        pos_w = F.softmax(neg_scaled.float(), dim=1).to(dtype=dt)  # (P, max_p)
        log10_kd = -lse_neg / beta

        # Learned allele-conditioned multi-query attention pooling + energy-weighted summary
        al_emb = torch.cat(
            [g1_u.index_select(0, pair_al_t), g2_u.index_select(0, pair_al_t)], dim=-1
        )
        queries = self.allele_pool_q(al_emb).view(n_pairs, self._n_pool_q, self.d_model)
        q_scores = torch.bmm(queries, h_pair.transpose(1, 2)) * (
            1.0 / math.sqrt(float(self.d_model))
        )
        q_scores = q_scores.masked_fill(p_pad_mask.unsqueeze(1), -1e4)
        q_attn = F.softmax(q_scores.float(), dim=-1).to(dtype=dt)
        q_pooled = torch.bmm(q_attn, h_pair).reshape(n_pairs, self._n_pool_q * self.d_model)
        e_pooled = torch.sum(pos_w.unsqueeze(-1) * h_pair, dim=1)
        pooled_hidden = self.pool_fuse(torch.cat([e_pooled, q_pooled], dim=-1))
        log10_kd = log10_kd + self.kd_head(pooled_hidden).squeeze(-1)

        # Decoupled kinetic stability head (strictly immune to elution swamping)
        hl_kd_term = F.softplus(self.hl_kd_slope_raw) * (2.6 - log10_kd.detach())
        log10_hl = self.hl_bias + hl_kd_term + self.koff_head(pooled_hidden).squeeze(-1)
        log10_koff = _LN2_OVER_60_LOG10 - log10_hl
        log10_kon = log10_koff - log10_kd + 9.0
        tm = self.tm_intercept + F.softplus(self.tm_slope_raw) * log10_hl
        td50 = tm + self.td50_offset

        # Zero elut_contact shortcut: all intrinsic elution binding flows cleanly through z_bind
        elut_contact = torch.zeros((n_pairs,), device=dev, dtype=dt)

        binding_assays: dict[str, torch.Tensor] = {}
        for ep in DEFAULT_BINDING_ENDPOINTS:
            if ep == "qualitative_binding":
                binding_assays[ep] = F.softplus(self.qual_temp_raw) * (self.qual_cutoff - log10_kd)
            else:
                binding_assays[ep] = (
                    F.softplus(self.endpoint_slope_raw[ep]) * log10_kd + self.endpoint_bias[ep]
                )
        for track in self.assay_tracks:
            base_val = binding_assays.get(track.endpoint, log10_kd)
            delta = base_val.new_zeros(())
            for axis, val in (
                ("preparation", track.preparation),
                ("mechanism", track.mechanism),
                ("detector", track.detector),
            ):
                k = f"{axis}__{val}"
                if k in self.method_axis_bias:
                    delta = delta + self.method_axis_bias[k]
            binding_assays[track.key] = base_val + delta

        half = torch.full((n_pairs,), 0.5, device=dev, dtype=dt)
        geom_p = {
            "open_n": half,
            "open_c": half,
            "pref_core_len": torch.full((n_pairs,), 9.0, device=dev, dtype=dt),
            "bulge_stiffness": torch.zeros((n_pairs,), device=dev, dtype=dt),
            "reg_beta_scale": beta.expand(n_pairs),
            "stretch_stiffness": torch.zeros((n_pairs,), device=dev, dtype=dt),
        }
        # Diagnostic per-residue weights (no hardcoded 9-mer candidates)
        reg_w_parts: list[torch.Tensor] = []
        pair_reg_spans: list[tuple[int, int]] = []
        pair_reg_cands: list[tuple[tuple[int, str, tuple[float, float, float]], ...]] = []
        cursor = 0
        for p_i, pair in enumerate(unique_pairs):
            pep = pair[0]
            lp = len(pep)
            reg_w_parts.append(pos_w[p_i, :lp])
            pair_reg_spans.append((cursor, cursor + lp))
            lp_f = math.log1p(lp)
            pair_reg_cands.append(tuple((idx, pep[idx], (0.0, 0.0, lp_f)) for idx in range(lp)))
            cursor += lp
        reg_weights_flat = torch.cat(reg_w_parts, dim=0) if reg_w_parts else pos_w.new_zeros((0,))

        return {
            "log10_kd": log10_kd,
            "log10_koff": log10_koff,
            "log10_kon": log10_kon,
            "log10_half_life": log10_hl,
            "tm": tm,
            "td50": td50,
            "binding_assays": binding_assays,
            "groove_geometry": geom_p,
            "pooled_hidden": pooled_hidden,
            "elut_contact": elut_contact,
            "register_weights_flat": reg_weights_flat,
            "pair_reg_spans": pair_reg_spans,
            "pair_reg_cands": pair_reg_cands,
        }

    def _score_pairs_holistic_learned(
        self,
        unique_pairs: Sequence[tuple[str, str, str] | tuple[str, str, str, str | None]],
        enc_pooled: Mapping[str, torch.Tensor],
        enc_states: Mapping[str, torch.Tensor],
    ) -> dict[str, Any]:
        """Zero-sidecar soft-pocket Q0 forward pass (v7_holistic_learned)."""
        n_pairs = len(unique_pairs)
        first_t = next(iter(enc_pooled.values()))
        dev, dt = first_t.device, first_t.dtype

        allele_to_idx: dict[tuple[str, str], int] = {}
        unique_alleles: list[tuple[str, str]] = []
        pair_allele_idx: list[int] = []
        for pair in unique_pairs:
            ak = (pair[1], pair[2])
            ai = allele_to_idx.get(ak)
            if ai is None:
                ai = len(unique_alleles)
                allele_to_idx[ak] = ai
                unique_alleles.append(ak)
            pair_allele_idx.append(ai)

        n_al = len(unique_alleles)
        g1_u = torch.stack([enc_pooled[g1] for g1, _ in unique_alleles], dim=0)
        g2_u = torch.stack([enc_pooled[g2] for _, g2 in unique_alleles], dim=0)
        g_ctx_u = torch.cat([g1_u, g2_u], dim=-1)  # (U_al, 2*d)

        # Build raw groove token bank + continuous per-chain normalized positions (zero IMGT!)
        c0 = self.groove_chain_emb.weight[0].to(dtype=dt)
        c1 = self.groove_chain_emb.weight[1].to(dtype=dt)
        g_tok_list: list[torch.Tensor] = []
        g_pos_list: list[torch.Tensor] = []
        for g1, g2 in unique_alleles:
            s1, s2 = enc_states[g1], enc_states[g2]
            l1, l2 = s1.size(0), s2.size(0)
            g_tok_list.append(torch.cat([s1 + c0, s2 + c1], dim=0))
            p1 = torch.linspace(0.0, 1.0, l1, device=dev, dtype=dt)
            p2 = torch.linspace(0.0, 1.0, l2, device=dev, dtype=dt)
            f1 = torch.stack([p1, 1.0 - p1, torch.full_like(p1, math.log1p(l1) / 5.0)], dim=-1)
            f2 = torch.stack([p2, 1.0 - p2, torch.full_like(p2, math.log1p(l2) / 5.0)], dim=-1)
            g_pos_list.append(torch.cat([f1, f2], dim=0))
        max_g = max(t.size(0) for t in g_tok_list)
        g_bank = torch.zeros((n_al, max_g, self.d_model), device=dev, dtype=dt)
        g_pos = torch.zeros((n_al, max_g, 3), device=dev, dtype=dt)
        g_pad_mask = torch.ones((n_al, max_g), device=dev, dtype=torch.bool)
        for i, (gt, gp) in enumerate(zip(g_tok_list, g_pos_list)):
            lg = gt.size(0)
            g_bank[i, :lg] = gt
            g_pos[i, :lg] = gp
            g_pad_mask[i, :lg] = False

        # Learned Soft Structural Pocket Alignment: (U_al, max_g, d) -> (U_al, S=32, d)
        m_pockets = self.pocket_extractor(g_bank, g_pad_mask, g_pos)
        m_v_u = self.mhc_contact_v(m_pockets)  # (U_al, S, r)
        p_mod_u = 1.0 + torch.tanh(self.pep_groove_mod(g_ctx_u))  # (U_al, d)
        beta_u = 0.5 + F.softplus(self.groove_beta_mlp(g_ctx_u)).squeeze(-1)  # (U_al,)

        # Continuous peptide states (zero hardcoded length knots)
        pep_lens = [len(pair[0]) for pair in unique_pairs]
        max_p = max(pep_lens)
        p_bank = torch.zeros((n_pairs, max_p, self.d_model), device=dev, dtype=dt)
        for p_i, pair in enumerate(unique_pairs):
            ps = enc_states[pair[0]]
            p_bank[p_i, : ps.size(0)] = ps
        lp_t = torch.tensor(pep_lens, dtype=torch.long, device=dev)
        pos_grid = torch.arange(max_p, dtype=torch.long, device=dev).unsqueeze(0)
        p_pad_mask = pos_grid >= lp_t.unsqueeze(1)
        denom = (lp_t - 1).clamp_min(1).to(dtype=dt).unsqueeze(1)
        pos_f = pos_grid.to(dtype=dt)
        f_n = (pos_f / denom).clamp(0.0, 1.0)
        f_c = ((lp_t.to(dtype=dt).unsqueeze(1) - 1.0 - pos_f) / denom).clamp(0.0, 1.0)
        f_l = (torch.log(lp_t.to(dtype=dt).clamp_min(1.0)) / 4.0).unsqueeze(1).expand(-1, max_p)
        f_idx = (pos_f / 20.0).expand(n_pairs, -1)
        p_valid = (~p_pad_mask).to(dtype=dt).unsqueeze(-1)
        p_bank = (p_bank + self.pep_pos_proj(torch.stack([f_n, f_c, f_l, f_idx], dim=-1))) * p_valid

        pair_al_t = torch.tensor(pair_allele_idx, dtype=torch.long, device=dev)
        h_pair = torch.empty((n_pairs, max_p, self.d_model), device=dev, dtype=dt)
        contact_pos_e = torch.empty((n_pairs, max_p), device=dev, dtype=dt)
        pocket_pad_zero = torch.zeros((1, self._n_pockets), device=dev, dtype=torch.bool)
        inv_sqrt_r = 1.0 / math.sqrt(float(self.pep_contact_u.out_features))
        pair_chunk = 256

        for s0 in range(0, n_pairs, pair_chunk):
            s1 = min(n_pairs, s0 + pair_chunk)
            hc = p_bank[s0:s1]
            pm_c = p_pad_mask[s0:s1]
            pv_c = (~pm_c).to(dtype=dt).unsqueeze(-1)
            al_c = pair_al_t[s0:s1]
            pk_c = m_pockets.index_select(0, al_c)  # (B, S, d)
            mv_c = m_v_u.index_select(0, al_c)  # (B, S, r)
            mod_c = p_mod_u.index_select(0, al_c)  # (B, d)
            kpm_c = pocket_pad_zero.expand(s1 - s0, -1)

            # Groove-conditioned peptide x soft-pocket bilinear contact map (B, max_p, S)
            pu_c = self.pep_contact_u(hc * mod_c.unsqueeze(1))
            cmap = torch.bmm(pu_c, mv_c.transpose(1, 2)) * inv_sqrt_r
            contact_pos_e[s0:s1] = self.contact_energy_head(cmap).squeeze(-1) * pv_c.squeeze(-1)
            p_attn = F.softmax(cmap.float(), dim=-1).to(dtype=dt)
            p_ctx = torch.bmm(p_attn, pk_c)
            hc = (hc + self.contact_ctx_proj(p_ctx)) * pv_c

            # Block 1: fast pair-biased cross-attention over S=32 aligned pockets + SwiGLU
            hc = self.pb_norm_1(hc + self.pb_xattn_1(hc, pk_c, kpm_c)) * pv_c
            fn1 = self.pb_ffn_norm_1(hc)
            hc = (
                hc + self.pb_ffn_down_1(F.silu(self.pb_ffn_gate_1(fn1)) * self.pb_ffn_up_1(fn1))
            ) * pv_c

            # Block 2: peptide SA + multi-scale continuous 1D convs (k=3,5,7,9,11)
            sa, _ = self.pep_self_attn(hc, hc, hc, key_padding_mask=pm_c, need_weights=False)
            hc = self.pep_self_norm(hc + sa) * pv_c
            ht = hc.transpose(1, 2)
            conv_h = torch.stack([F.gelu(conv(ht)) for conv in self.pep_ms_convs], dim=0).mean(
                dim=0
            )
            hc = (hc + self.pep_conv_out(conv_h.transpose(1, 2))) * pv_c

            # Block 3: second pair-biased cross-attention over S=32 aligned pockets + SwiGLU
            hc = self.pb_norm_2(hc + self.pb_xattn_2(hc, pk_c, kpm_c)) * pv_c
            fn2 = self.pb_ffn_norm_2(hc)
            hc = (
                hc + self.pb_ffn_down_2(F.silu(self.pb_ffn_gate_2(fn2)) * self.pb_ffn_up_2(fn2))
            ) * pv_c
            h_pair[s0:s1] = hc

        # Learned groove-conditioned partition over continuous peptide positions
        beta_p = beta_u.index_select(0, pair_al_t)  # (P,)
        kd_pos = self.pos_kd_head(h_pair).squeeze(-1) + contact_pos_e  # (P, max_p)
        neg_scaled = (-beta_p.unsqueeze(1) * kd_pos).masked_fill(p_pad_mask, -1e4)
        lse_neg = torch.logsumexp(neg_scaled.float(), dim=1).to(dtype=dt)
        pos_w = F.softmax(neg_scaled.float(), dim=1).to(dtype=dt)
        log10_kd = -lse_neg / beta_p

        al_emb = g_ctx_u.index_select(0, pair_al_t)
        queries = self.allele_pool_q(al_emb).view(n_pairs, self._n_pool_q, self.d_model)
        q_scores = torch.bmm(queries, h_pair.transpose(1, 2)) * (
            1.0 / math.sqrt(float(self.d_model))
        )
        q_scores = q_scores.masked_fill(p_pad_mask.unsqueeze(1), -1e4)
        q_attn = F.softmax(q_scores.float(), dim=-1).to(dtype=dt)
        q_pooled = torch.bmm(q_attn, h_pair).reshape(n_pairs, self._n_pool_q * self.d_model)
        e_pooled = torch.sum(pos_w.unsqueeze(-1) * h_pair, dim=1)
        pooled_hidden = self.pool_fuse(torch.cat([e_pooled, q_pooled], dim=-1))
        log10_kd = log10_kd + self.kd_head(pooled_hidden).squeeze(-1)

        # Soft-coupled kinetic stability head (allows stability data to gently refine log10_kd!)
        hl_kd_term = F.softplus(self.hl_kd_slope_raw) * (
            self.hl_kd_center - _grad_scale(log10_kd, 0.25)
        )
        log10_hl = self.hl_bias + hl_kd_term + self.koff_head(pooled_hidden).squeeze(-1)
        log10_koff = _LN2_OVER_60_LOG10 - log10_hl
        log10_kon = log10_koff - log10_kd + 9.0
        tm = self.tm_intercept + F.softplus(self.tm_slope_raw) * log10_hl
        td50 = tm + self.td50_offset

        # Zero elut_contact shortcut: all intrinsic recognition flows through z_bind & (kd, hl)
        elut_contact = torch.zeros((n_pairs,), device=dev, dtype=dt)

        binding_assays: dict[str, torch.Tensor] = {}
        for ep in DEFAULT_BINDING_ENDPOINTS:
            if ep == "qualitative_binding":
                binding_assays[ep] = F.softplus(self.qual_temp_raw) * (self.qual_cutoff - log10_kd)
            else:
                binding_assays[ep] = (
                    F.softplus(self.endpoint_slope_raw[ep]) * log10_kd + self.endpoint_bias[ep]
                )
        for track in self.assay_tracks:
            base_val = binding_assays.get(track.endpoint, log10_kd)
            delta = base_val.new_zeros(())
            for axis, val in (
                ("preparation", track.preparation),
                ("mechanism", track.mechanism),
                ("detector", track.detector),
            ):
                k = f"{axis}__{val}"
                if k in self.method_axis_bias:
                    delta = delta + self.method_axis_bias[k]
            binding_assays[track.key] = base_val + delta

        # Continuous yeast-display monotone readouts (zero processing/MS confound!)
        y_res = self.yeast_res_head(pooled_hidden).squeeze(-1)
        yeast_assays: dict[str, torch.Tensor] = {}
        for ds in DEFAULT_YEAST_DATASETS:
            yeast_assays[ds] = (
                F.softplus(self.yeast_slope_raw[ds]) * (self.hl_kd_center - log10_kd)
                + self.yeast_bias[ds]
                + y_res
            )

        half = torch.full((n_pairs,), 0.5, device=dev, dtype=dt)
        geom_p = {
            "open_n": half,
            "open_c": half,
            "pref_core_len": torch.full((n_pairs,), 9.0, device=dev, dtype=dt),
            "bulge_stiffness": torch.zeros((n_pairs,), device=dev, dtype=dt),
            "reg_beta_scale": beta_p,
            "stretch_stiffness": torch.zeros((n_pairs,), device=dev, dtype=dt),
        }
        reg_w_parts: list[torch.Tensor] = []
        pair_reg_spans: list[tuple[int, int]] = []
        pair_reg_cands: list[tuple[tuple[int, str, tuple[float, float, float]], ...]] = []
        cursor = 0
        for p_i, pair in enumerate(unique_pairs):
            pep = pair[0]
            lp = len(pep)
            reg_w_parts.append(pos_w[p_i, :lp])
            pair_reg_spans.append((cursor, cursor + lp))
            lp_f = math.log1p(lp)
            pair_reg_cands.append(tuple((idx, pep[idx], (0.0, 0.0, lp_f)) for idx in range(lp)))
            cursor += lp
        reg_weights_flat = torch.cat(reg_w_parts, dim=0) if reg_w_parts else pos_w.new_zeros((0,))

        return {
            "log10_kd": log10_kd,
            "log10_koff": log10_koff,
            "log10_kon": log10_kon,
            "log10_half_life": log10_hl,
            "tm": tm,
            "td50": td50,
            "binding_assays": binding_assays,
            "yeast_assays": yeast_assays,
            "groove_geometry": geom_p,
            "pooled_hidden": pooled_hidden,
            "elut_contact": elut_contact,
            "register_weights_flat": reg_weights_flat,
            "pair_reg_spans": pair_reg_spans,
            "pair_reg_cands": pair_reg_cands,
        }

    def select_yeast_value(
        self, q0_pairs: Mapping[str, Any], pair_idx: int, dataset_id: str
    ) -> torch.Tensor:
        """Select continuous yeast-display enrichment readout for ``dataset_id``."""
        ya = q0_pairs.get("yeast_assays")
        if ya is not None and dataset_id in ya:
            return ya[dataset_id][pair_idx]
        return self.qual_cutoff - q0_pairs["log10_kd"][pair_idx]

    def select_half_life_value(
        self, q0_pairs: Mapping[str, Any], pair_idx: int, assay_method: Any
    ) -> torch.Tensor:
        """Select detector-calibrated ``log10_half_life`` (physical ``k_off`` + detector offset)."""
        base = q0_pairs["log10_half_life"][pair_idx]
        if assay_method is None:
            return base
        det = getattr(assay_method, "detector", None)
        if det and str(det) in self.hl_detector_bias:
            return base + self.hl_detector_bias[str(det)]
        return base

    def method_axis_offset(self, assay_method: Any, ref: torch.Tensor) -> torch.Tensor:
        """Additive Cheng–Prusoff method-axis offset for an observed ``AssayMethod``."""
        delta = ref.new_zeros(())
        if assay_method is None:
            return delta
        for axis in ("preparation", "mechanism", "detector"):
            val = getattr(assay_method, axis, None)
            if val and val != "unknown":
                k = f"{axis}__{val}"
                if k in self.method_axis_bias:
                    delta = delta + self.method_axis_bias[k]
        return delta

    def select_binding_value(
        self,
        q0_pairs: Mapping[str, Any],
        pair_idx: int,
        endpoint: str,
        assay_method: Any = None,
    ) -> torch.Tensor:
        """Select configured method-specific track or exact endpoint + method-axis fallback."""
        assays = q0_pairs["binding_assays"]
        if endpoint != "qualitative_binding" and assay_method is not None:
            prep = getattr(assay_method, "preparation", None)
            mech = getattr(assay_method, "mechanism", None)
            det = getattr(assay_method, "detector", None)
            if prep and mech and det:
                tk = "/".join((endpoint, str(prep), str(mech), str(det)))
                if tk in assays:
                    return assays[tk][pair_idx]
            base = assays[endpoint][pair_idx]
            return base + self.method_axis_offset(assay_method, base)
        return assays[endpoint][pair_idx]


class UnifiedProcessingAndFlux(nn.Module):
    """Module 3 (Q1): Flank-aware peptide processing & zero-at-WT cellular context."""

    def __init__(self, config: PrestoV6Config) -> None:
        super().__init__()
        self.arch_variant = str(config.arch_variant)
        self.processing_style = (
            "five_route_biophys"
            if self.arch_variant == "v5_biophys_fixed"
            else (
                "holistic_multi_latent"
                if self.arch_variant == "v7_holistic_learned"
                else (
                    "multi_latent_learned"
                    if self.arch_variant == "v0_pure_learned"
                    else (
                        "dual_latent"
                        if self.arch_variant in ("v4_dual_proc_latent", "v4_dual_geom_latent")
                        else "single_latent"
                    )
                )
            )
        )
        self.num_proc_latents = (
            4 if self.processing_style in ("multi_latent_learned", "holistic_multi_latent") else 1
        )
        self.flank_window = int(config.flank_window)
        self.apc_dim = int(config.apc_dim)
        self.proc_dim = int(config.proc_dim)
        self.components = tuple(config.components)
        self.comp_to_idx = {c: i for i, c in enumerate(self.components)}
        self.cytokines = tuple(config.cytokines)
        self.cyto_to_idx = {c: i for i, c in enumerate(self.cytokines)}
        self.cell_types = tuple(config.cell_types)
        self.cell_to_idx = {c: i for i, c in enumerate(self.cell_types)}
        self.interventions = tuple(config.interventions)
        self.int_to_idx = {c: i for i, c in enumerate(self.interventions)}
        if self.processing_style == "holistic_multi_latent" and "erap1" not in config.enzymes:
            self.enzymes = tuple(config.enzymes) + ("erap1",)
        else:
            self.enzymes = tuple(config.enzymes)
        self.enz_to_idx = {c: i for i, c in enumerate(self.enzymes)}

        self.aa_emb = nn.Embedding(21, 24, padding_idx=20)
        self.cleavage_conv = nn.Sequential(
            nn.Conv1d(24, 48, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(48, 48, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.enzyme_emb = nn.Embedding(len(self.enzymes) + 1, 16)

        apc_in = (
            2 * len(self.components)
            + len(self.cytokines)
            + len(self.cell_types)
            + len(self.interventions)
            + len(_PATHWAY_NAMES)
        )
        self.apc_in_dim = apc_in
        self.apc_proj = nn.Linear(apc_in, self.apc_dim, bias=False)
        self.apc_mlp = nn.Sequential(
            nn.Linear(self.apc_dim, self.apc_dim, bias=False),
            nn.GELU(),
            nn.Linear(self.apc_dim, self.apc_dim, bias=False),
        )
        self.source_expr_w = nn.Parameter(torch.zeros(()))

        if self.processing_style == "five_route_biophys":
            self.n_cut_head = nn.Linear(48 + 16 + 1, 1)
            self.c_cut_head = nn.Linear(48 + 16 + 1, 1)
            self.internal_cut_head = nn.Linear(48 + 16, 1)
            self.endo_n_cut_head = nn.Linear(48 + 16 + 1, 1)
            self.endo_c_cut_head = nn.Linear(48 + 16 + 1, 1)
            self.endo_internal_cut_head = nn.Linear(48 + 16, 1)
            self.destructive_weight_raw = nn.Parameter(torch.tensor(-0.5))
            self.endo_destructive_weight_raw = nn.Parameter(torch.tensor(-0.5))
            self.pathway_flux_suppress_raw = nn.Parameter(torch.tensor(1.5))
            self.b2m_assembly_suppress_raw = nn.Parameter(torch.tensor(2.0))
            self.ciita_class2_suppress_raw = nn.Parameter(torch.tensor(1.5))
            self.tap_indep_barrier_raw = nn.Parameter(torch.tensor(1.2))
            self.signal_nterm_bonus = nn.Parameter(torch.tensor(0.8))
            self._apc_route_rank = 16
            self.apc_route_direct = nn.Linear(self.apc_dim, NUM_TRAFFICKING_ROUTES, bias=False)
            nn.init.zeros_(self.apc_route_direct.weight)
            self.apc_route_u = nn.Linear(
                self.apc_dim, NUM_TRAFFICKING_ROUTES * self._apc_route_rank, bias=False
            )
            nn.init.zeros_(self.apc_route_u.weight)
            self.apc_route_v = nn.Linear(config.d_model, self._apc_route_rank, bias=False)
            self.source_loc_route_emb = nn.Embedding(
                len(SOURCE_LOCALIZATIONS) + 1, NUM_TRAFFICKING_ROUTES, padding_idx=0
            )
            nn.init.zeros_(self.source_loc_route_emb.weight)
            if "er_lumen_signal" in _LOC_TO_IDX:
                with torch.no_grad():
                    self.source_loc_route_emb.weight[_LOC_TO_IDX["er_lumen_signal"] + 1, 1] = 1.5
        elif self.processing_style in ("multi_latent_learned", "holistic_multi_latent"):
            # K unlabeled learned latent processing channels + enzyme-conditioned Q1 readout
            # (zero hardcoded cytosolic/endosomal or 5-route assumptions!)
            conv_feat_dim = 48 * 4 + 16 + 2
            self.source_loc_emb = nn.Embedding(
                len(SOURCE_LOCALIZATIONS) + 1, self.proc_dim, padding_idx=0
            )
            nn.init.zeros_(self.source_loc_emb.weight)
            self.multi_proc_proj = nn.Sequential(
                nn.LayerNorm(conv_feat_dim),
                nn.Linear(conv_feat_dim, self.proc_dim * 2),
                nn.GELU(),
                nn.Linear(self.proc_dim * 2, self.num_proc_latents * self.proc_dim),
            )
            self.enzyme_channel_gate = nn.Linear(16, self.num_proc_latents)
            self.enzyme_score_head = nn.Sequential(
                nn.LayerNorm(self.proc_dim + 16),
                nn.Linear(self.proc_dim + 16, self.proc_dim),
                nn.GELU(),
                nn.Linear(self.proc_dim, 1),
            )
            self.apc_proc_shift: nn.Linear | None = nn.Linear(
                self.apc_dim,
                (
                    self.num_proc_latents * self.proc_dim
                    if self.processing_style == "holistic_multi_latent"
                    else self.proc_dim
                ),
                bias=False,
            )
            self.apc_proc_direct: nn.Linear | None = nn.Linear(self.apc_dim, 1, bias=False)
            nn.init.zeros_(self.apc_proc_shift.weight)
            nn.init.zeros_(self.apc_proc_direct.weight)
            if self.processing_style == "holistic_multi_latent":
                # Continuous enzyme/transporter yield calibration (soh2024, peters_tap, maben_erap1)
                self.proc_yield_slope_raw = nn.Parameter(torch.tensor(0.5413))
                self.proc_yield_bias = nn.Parameter(torch.zeros(()))
        else:
            # Clean general latent processing vector(s) z_proc [N, proc_dim] (no rigid flux eqs).
            # Preserve exact attribute declaration order for optimizer_state_dict resume parity!
            conv_feat_dim = 48 * 4 + 16 + 2
            self.proc_proj = nn.Sequential(
                nn.LayerNorm(conv_feat_dim),
                nn.Linear(conv_feat_dim, self.proc_dim),
                nn.GELU(),
                nn.Linear(self.proc_dim, self.proc_dim),
            )
            self.proc_score_head = nn.Linear(self.proc_dim, 1)
            self.source_loc_emb = nn.Embedding(
                len(SOURCE_LOCALIZATIONS) + 1, self.proc_dim, padding_idx=0
            )
            nn.init.zeros_(self.source_loc_emb.weight)
            if self.processing_style == "dual_latent":
                self.endo_proc_proj = nn.Sequential(
                    nn.LayerNorm(conv_feat_dim),
                    nn.Linear(conv_feat_dim, self.proc_dim),
                    nn.GELU(),
                    nn.Linear(self.proc_dim, self.proc_dim),
                )
                self.endo_score_head = nn.Linear(self.proc_dim, 1)
            if self.arch_variant == "v4_dual_geom_latent":
                self.apc_proc_shift = nn.Linear(self.apc_dim, self.proc_dim, bias=False)
                self.apc_proc_direct = nn.Linear(self.apc_dim, 1, bias=False)
                nn.init.zeros_(self.apc_proc_shift.weight)
                nn.init.zeros_(self.apc_proc_direct.weight)
            else:
                self.apc_proc_shift = None
                self.apc_proc_direct = None

    def forward_batch(
        self,
        rows: Sequence[Observation],
        pep_pooled: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Batched Q1 computation over all ``N`` rows in ONE Conv1d + ONE APC MLP pass."""
        n = len(rows)
        dev, dt = pep_pooled.device, pep_pooled.dtype
        n_c = len(self.components)
        n_cy = len(self.cytokines)
        n_ct = len(self.cell_types)
        n_in = len(self.interventions)
        n_pw = len(_PATHWAY_NAMES)

        # Pack APC raw features, pathway gates, exogenous flags, flanks & source metadata on CPU
        raw_apc = np.zeros((n, self.apc_in_dim), dtype=np.float32)
        pw_gates_np = np.ones((n, n_pw), dtype=np.float32)
        b2m_loss_np = np.zeros((n,), dtype=np.float32)
        ciita_loss_np = np.zeros((n,), dtype=np.float32)
        exog_np = np.zeros((n,), dtype=np.bool_)
        enz_np = np.full((n,), len(self.enzymes), dtype=np.int64)
        nt_np = np.zeros((n, 1), dtype=np.float32)
        ct_np = np.zeros((n, 1), dtype=np.float32)
        expr_np = np.zeros((n,), dtype=np.float32)
        loc_np = np.zeros((n,), dtype=np.int64)
        pep_lens = [len(r.peptide) for r in rows]
        max_p = max(pep_lens)
        w = self.flank_window
        tok_arr = np.full((n, 2 * w + max_p), 20, dtype=np.int64)

        off_tpm = n_c
        off_cy = 2 * n_c
        off_ct = off_cy + n_cy
        off_in = off_ct + n_ct
        off_pw = off_in + n_in

        for i, row in enumerate(rows):
            ctx = row.context
            if ctx.delivery in ("peptide", "preformed_pmhc"):
                exog_np[i] = True
            if ctx.components or ctx.component_overrides:
                merged_c = (
                    {**ctx.components, **ctx.component_overrides}
                    if ctx.component_overrides
                    else ctx.components
                )
                for name, comp in merged_c.items():
                    c_idxs = _resolve_comp_targets(name, self.comp_to_idx)
                    if not c_idxs:
                        continue
                    c_val = 0.0
                    if comp.state == "lost":
                        c_val = -1.0
                    elif comp.state == "reduced":
                        c_val = -0.5
                    elif comp.state in ("elevated", "overexpressed", "increased", "high"):
                        c_val = 1.0
                    act_val: float | None = None
                    if comp.activity is not None and math.isfinite(float(comp.activity)):
                        v = float(comp.activity)
                        act_val = math.log1p(max(0.0, v)) if comp.unit == "tpm" else v
                    for ci in c_idxs:
                        if c_val != 0.0:
                            raw_apc[i, ci] = c_val
                        if act_val is not None:
                            raw_apc[i, off_tpm + ci] = act_val
                        cname_resolved = self.components[ci]
                        if c_val < 0.0:
                            mag = -c_val  # 1.0 for lost, 0.5 for reduced
                            if cname_resolved == "B2M":
                                b2m_loss_np[i] = max(b2m_loss_np[i], mag)
                            elif cname_resolved in ("CIITA", "CD74"):
                                ciita_loss_np[i] = max(ciita_loss_np[i], mag)
                            elif cname_resolved in ("TAP1", "TAP2"):
                                pw_gates_np[i, 1] = min(pw_gates_np[i, 1], 1.0 - mag)
                            elif cname_resolved == "TAPBPL":
                                pw_gates_np[i, 4] = min(pw_gates_np[i, 4], 1.0 - mag)
            if ctx.cytokines or ctx.cytokine_overrides:
                merged_cy = (
                    {**ctx.cytokines, **ctx.cytokine_overrides}
                    if ctx.cytokine_overrides
                    else ctx.cytokines
                )
                for name, exp in merged_cy.items():
                    if exp.state != "present":
                        continue
                    cname = _CYTOKINE_ALIASES.get(name.upper(), name.upper())
                    cyi = self.cyto_to_idx.get(name)
                    if cyi is None:
                        cyi = self.cyto_to_idx.get(cname)
                    if cyi is not None:
                        raw_apc[i, off_cy + cyi] = 1.0
            ct_raw = ctx.cell_type_override or ctx.cell_type
            if ct_raw:
                ct = (
                    ct_raw
                    if ct_raw in self.cell_to_idx
                    else _CELL_TYPE_ALIASES.get(ct_raw.lower(), ct_raw)
                )
                if ct in self.cell_to_idx:
                    raw_apc[i, off_ct + self.cell_to_idx[ct]] = 1.0
            if ctx.interventions or ctx.intervention_overrides:
                merged_in = (
                    {**ctx.interventions, **ctx.intervention_overrides}
                    if ctx.intervention_overrides
                    else ctx.interventions
                )
                for name, exp in merged_in.items():
                    if exp.state != "present":
                        continue
                    lname = name.lower()
                    in_key = (
                        name if name in self.int_to_idx else _INTERVENTION_ALIASES.get(lname, lname)
                    )
                    ii = self.int_to_idx.get(in_key)
                    if ii is not None:
                        raw_apc[i, off_in + ii] = 1.0
                        continue
                    # Map structured gene interventions (knockout:/knockdown:/transfection:)
                    if ":" in name:
                        mode_s, gene_s = name.split(":", 1)
                        mode_l = mode_s.strip().lower()
                        g_idxs = _resolve_comp_targets(gene_s.strip(), self.comp_to_idx)
                        if g_idxs:
                            g_val = (
                                -1.0
                                if mode_l == "knockout"
                                else (
                                    -0.5
                                    if mode_l == "knockdown"
                                    else (
                                        1.0
                                        if mode_l
                                        in ("transfection", "transduction", "overexpression")
                                        else 0.0
                                    )
                                )
                            )
                            if g_val != 0.0:
                                for ci in g_idxs:
                                    if raw_apc[i, ci] == 0.0:
                                        raw_apc[i, ci] = g_val
            if ctx.processing_pathways or ctx.pathway_overrides:
                merged_pw = (
                    {**ctx.processing_pathways, **ctx.pathway_overrides}
                    if ctx.pathway_overrides
                    else ctx.processing_pathways
                )
                for pi, pname in enumerate(_PATHWAY_NAMES):
                    a = merged_pw.get(pname)
                    if a is not None and a.state == "absent":
                        pw_gates_np[i, pi] = 0.0
                        raw_apc[i, off_pw + pi] = -1.0

            enz_name = str(ctx.enzyme or "none").lower()
            enz_np[i] = self.enz_to_idx.get(enz_name, len(self.enzymes))
            if ctx.n_terminus:
                nt_np[i, 0] = 1.0
            if ctx.c_terminus:
                ct_np[i, 0] = 1.0
            if ctx.source_expression is not None and math.isfinite(float(ctx.source_expression)):
                v = float(ctx.source_expression)
                expr_np[i] = math.log1p(max(0.0, v)) if ctx.source_expression_unit == "tpm" else v
            if ctx.source_localization in _LOC_TO_IDX:
                loc_np[i] = _LOC_TO_IDX[ctx.source_localization] + 1

            sn = (ctx.source_n or "")[-w:]
            sc = (ctx.source_c or "")[:w]
            pep = row.peptide
            lp = len(pep)
            if sn:
                b = np.frombuffer(sn.encode("ascii"), dtype=np.uint8)
                tok_arr[i, w - len(sn) : w] = _FLANK_AA_LUT[b]
            pb = np.frombuffer(pep.encode("ascii"), dtype=np.uint8)
            tok_arr[i, w : w + lp] = _FLANK_AA_LUT[pb]
            if sc:
                b = np.frombuffer(sc.encode("ascii"), dtype=np.uint8)
                tok_arr[i, w + lp : w + lp + len(sc)] = _FLANK_AA_LUT[b]

        raw_apc_t = torch.from_numpy(raw_apc).to(device=dev, dtype=dt)
        pw_gates = torch.from_numpy(pw_gates_np).to(device=dev, dtype=dt)
        h_apc = torch.asinh(self.apc_proj(raw_apc_t))
        apc_vec = h_apc + torch.asinh(self.apc_mlp(h_apc))  # exact 0.0 at WT!

        # ONE batched Conv1d across all N sequences
        tok_t = torch.from_numpy(tok_arr).to(device=dev)
        emb = self.aa_emb(tok_t).transpose(1, 2)  # (N, 24, 2w+max_p)
        conv = self.cleavage_conv(emb).transpose(1, 2)  # (N, 2w+max_p, 48)
        enz_e = self.enzyme_emb(torch.from_numpy(enz_np).to(device=dev))  # (N, 16)
        nt_t = torch.from_numpy(nt_np).to(device=dev, dtype=dt)
        ct_t = torch.from_numpy(ct_np).to(device=dev, dtype=dt)

        row_idx = torch.arange(n, device=dev)
        c_pos = torch.tensor([w + lp - 1 for lp in pep_lens], dtype=torch.long, device=dev)
        keep = (~torch.from_numpy(exog_np).to(device=dev)).to(dtype=dt)
        src_expr = self.source_expr_w * torch.from_numpy(expr_np).to(device=dev, dtype=dt)

        if self.processing_style != "five_route_biophys":
            # Vectorized masked peptide-interior mean & max pooling from shared Conv1d
            pep_conv = conv[:, w : w + max_p]  # (N, max_p, 48)
            p_grid = torch.arange(max_p, device=dev).unsqueeze(0)
            p_lens_t = torch.tensor(pep_lens, device=dev)
            p_mask = p_grid < p_lens_t.unsqueeze(1)
            pep_mean = (pep_conv * p_mask.unsqueeze(-1).to(dtype=dt)).sum(
                dim=1
            ) / p_lens_t.clamp_min(1).to(dtype=dt).unsqueeze(-1)
            if max_p > 2:
                inner = conv[:, w + 1 : w + max_p - 1]
                t_in = inner.size(1)
                in_lens = (p_lens_t - 2).clamp_min(0)
                in_mask = torch.arange(t_in, device=dev).unsqueeze(0) < in_lens.unsqueeze(1)
                in_max = inner.masked_fill(~in_mask.unsqueeze(-1), -1e4).max(dim=1).values
                in_max = in_max * (in_lens > 0).to(dtype=dt).unsqueeze(-1)
            else:
                in_max = torch.zeros((n, 48), device=dev, dtype=dt)
            conv_feats = torch.cat(
                [conv[:, w], conv[row_idx, c_pos], in_max, pep_mean, enz_e, nt_t, ct_t], dim=-1
            )
            loc_e = self.source_loc_emb(torch.from_numpy(loc_np).to(device=dev))
            apc_p_shift = self.apc_proc_shift(apc_vec) if self.apc_proc_shift is not None else None
            apc_p_dir = (
                self.apc_proc_direct(apc_vec).squeeze(-1)
                if self.apc_proc_direct is not None
                else 0.0
            )
            if self.processing_style in ("multi_latent_learned", "holistic_multi_latent"):
                k_ch = self.num_proc_latents
                z_multi = self.multi_proc_proj(conv_feats).view(n, k_ch, self.proc_dim)
                if apc_p_shift is None:
                    z_multi = keep.view(n, 1, 1) * (z_multi + loc_e.unsqueeze(1))
                elif self.processing_style == "holistic_multi_latent":
                    z_multi = keep.view(n, 1, 1) * (
                        z_multi + loc_e.unsqueeze(1) + apc_p_shift.view(n, k_ch, self.proc_dim)
                    )
                else:
                    z_multi = keep.view(n, 1, 1) * (z_multi + (loc_e + apc_p_shift).unsqueeze(1))
                enz_w = F.softmax(self.enzyme_channel_gate(enz_e), dim=-1)  # (N, K)
                z_read = torch.einsum("nk,nkd->nd", enz_w, z_multi)
                proc_sc = keep * (
                    self.enzyme_score_head(torch.cat([z_read, enz_e], dim=-1)).squeeze(-1)
                    + apc_p_dir
                    + src_expr
                )
                out_q1: dict[str, torch.Tensor] = {
                    "z_proc": z_multi,
                    "z_endo": z_read,
                    "log_j_avail": proc_sc,
                    "route_log_j_avail": proc_sc.unsqueeze(-1).expand(-1, NUM_TRAFFICKING_ROUTES),
                    "productive_cleavage": proc_sc,
                    "destructive_internal": torch.zeros((n,), device=dev, dtype=dt),
                    "endo_cleavage": proc_sc,
                    "apc_state": apc_vec,
                    "pathway_gates": pw_gates,
                }
                if self.processing_style == "holistic_multi_latent":
                    out_q1["proc_yield_z"] = (
                        F.softplus(self.proc_yield_slope_raw) * proc_sc + self.proc_yield_bias
                    )
                return out_q1
            z_add = loc_e if apc_p_shift is None else (loc_e + apc_p_shift)
            z_proc = keep.unsqueeze(-1) * (self.proc_proj(conv_feats) + z_add)
            proc_sc = keep * (self.proc_score_head(z_proc).squeeze(-1) + apc_p_dir + src_expr)
            if self.processing_style == "dual_latent":
                z_endo = keep.unsqueeze(-1) * (self.endo_proc_proj(conv_feats) + z_add)
                endo_sc = keep * (self.endo_score_head(z_endo).squeeze(-1) + apc_p_dir + src_expr)
            else:
                z_endo = z_proc
                endo_sc = proc_sc
            return {
                "z_proc": z_proc,
                "z_endo": z_endo,
                "log_j_avail": proc_sc,
                "route_log_j_avail": proc_sc.unsqueeze(-1).expand(-1, NUM_TRAFFICKING_ROUTES),
                "productive_cleavage": proc_sc,
                "destructive_internal": torch.zeros((n,), device=dev, dtype=dt),
                "endo_cleavage": endo_sc,
                "apc_state": apc_vec,
                "pathway_gates": pw_gates,
            }

        n_feat = torch.cat([conv[:, w], enz_e, nt_t], dim=-1)
        c_feat = torch.cat([conv[row_idx, c_pos], enz_e, ct_t], dim=-1)
        n_cut = self.n_cut_head(n_feat).squeeze(-1)
        c_cut = self.c_cut_head(c_feat).squeeze(-1)
        productive = n_cut + c_cut
        endo_productive = self.endo_n_cut_head(n_feat).squeeze(-1) + self.endo_c_cut_head(
            c_feat
        ).squeeze(-1)

        # Vectorized masked destructive internal cleavage over [w+1 .. w+lp-2]
        if max_p > 2:
            inner = conv[:, w + 1 : w + max_p - 1]  # (N, max_p-2, 48)
            t_in = inner.size(1)
            enz_rep = enz_e.unsqueeze(1).expand(-1, t_in, -1)
            in_feat = torch.cat([inner, enz_rep], dim=-1)
            in_logits = self.internal_cut_head(in_feat).squeeze(-1)
            endo_in_logits = self.endo_internal_cut_head(in_feat).squeeze(-1)
            pos_grid = torch.arange(t_in, device=dev).unsqueeze(0)
            in_lens = torch.tensor([max(0, lp - 2) for lp in pep_lens], device=dev)
            valid_in = pos_grid < in_lens.unsqueeze(1)
            has_in = (in_lens > 0).to(dtype=dt)
            denom = in_lens.clamp_min(1).to(dtype=dt)
            destructive = has_in * F.softplus(
                torch.logsumexp(in_logits.masked_fill(~valid_in, -1e9), dim=1) - torch.log(denom)
            )
            endo_destructive = has_in * F.softplus(
                torch.logsumexp(endo_in_logits.masked_fill(~valid_in, -1e9), dim=1)
                - torch.log(denom)
            )
        else:
            destructive = torch.zeros((n,), device=dev, dtype=dt)
            endo_destructive = torch.zeros((n,), device=dev, dtype=dt)

        cyto_cleave = productive - F.softplus(self.destructive_weight_raw) * destructive
        endo_cleave = (
            endo_productive - F.softplus(self.endo_destructive_weight_raw) * endo_destructive
        )

        apc_u = self.apc_route_u(apc_vec).view(n, NUM_TRAFFICKING_ROUTES, self._apc_route_rank)
        pep_v = torch.tanh(self.apc_route_v(pep_pooled))
        apc_route = self.apc_route_direct(apc_vec) + torch.einsum("nkr,nr->nk", apc_u, pep_v)
        loc_route = self.source_loc_route_emb(torch.from_numpy(loc_np).to(device=dev))

        # Distinct physical flux per trafficking route (v5_biophys_fixed)
        pw_sup = F.softplus(self.pathway_flux_suppress_raw)
        b2m_sup = F.softplus(self.b2m_assembly_suppress_raw) * torch.from_numpy(b2m_loss_np).to(
            device=dev, dtype=dt
        )
        ciita_sup = F.softplus(self.ciita_class2_suppress_raw) * torch.from_numpy(ciita_loss_np).to(
            device=dev, dtype=dt
        )
        avail_er_plc = (pw_gates[:, 0] * pw_gates[:, 1] * pw_gates[:, 2]).clamp(0.0, 1.0)
        avail_tapbpr = pw_gates[:, 4].clamp(0.0, 1.0)
        j_er_plc = (
            cyto_cleave
            + apc_route[:, 0]
            + src_expr
            + loc_route[:, 0]
            - pw_sup * (1.0 - avail_er_plc)
            - b2m_sup
        )
        j_tap_indep = (
            cyto_cleave
            - F.softplus(self.tap_indep_barrier_raw)
            + self.signal_nterm_bonus * nt_t.squeeze(-1)
            + apc_route[:, 1]
            + src_expr
            + loc_route[:, 1]
            - b2m_sup
        )
        j_tapbpr = (
            cyto_cleave
            + apc_route[:, 2]
            + src_expr
            + loc_route[:, 2]
            - pw_sup * (1.0 - avail_tapbpr)
            - 0.8 * pw_sup * (1.0 - avail_er_plc)
            - b2m_sup
        )
        j_endosomal = endo_cleave + apc_route[:, 3] + src_expr + loc_route[:, 3] - ciita_sup
        j_autophagy = (
            0.5 * (cyto_cleave + endo_cleave)
            + apc_route[:, 4]
            + src_expr
            + loc_route[:, 4]
            - ciita_sup
        )

        route_log_j_avail = keep.unsqueeze(-1) * torch.stack(
            [j_er_plc, j_tap_indep, j_tapbpr, j_endosomal, j_autophagy], dim=-1
        )
        log_j_avail = keep * (cyto_cleave + apc_route[:, 0] + src_expr + loc_route[:, 0])
        return {
            "log_j_avail": log_j_avail,
            "route_log_j_avail": route_log_j_avail,
            "productive_cleavage": keep * productive,
            "destructive_internal": keep * destructive,
            "endo_cleavage": keep * endo_cleave,
            "apc_state": apc_vec,
            "pathway_gates": pw_gates,
        }


class UnifiedLoadingAndSurface(nn.Module):
    """Module 4 (Q2 & Q3): Surface presentation latent & score (general FiLM or 5-route)."""

    def __init__(self, config: PrestoV6Config) -> None:
        super().__init__()
        d = int(config.d_model)
        self.arch_variant = str(config.arch_variant)
        self.loading_style = (
            "five_route_biophys"
            if self.arch_variant == "v5_biophys_fixed"
            else (
                "holistic_langmuir_film"
                if self.arch_variant == "v7_holistic_learned"
                else (
                    "multi_gate_film"
                    if self.arch_variant == "v0_pure_learned"
                    else (
                        "dual_gate_film"
                        if self.arch_variant in ("v4_dual_proc_latent", "v4_dual_geom_latent")
                        else "general_film"
                    )
                )
            )
        )
        self.num_proc_latents = (
            4 if self.loading_style in ("multi_gate_film", "holistic_langmuir_film") else 2
        )
        self.proc_dim = int(config.proc_dim)
        self.pres_dim = int(config.pres_dim)
        self.aff_scale_raw = nn.Parameter(torch.tensor(1.5))
        self.aff_center = nn.Parameter(torch.tensor(2.6))
        self.pres_bias = nn.Parameter(torch.tensor(-3.0))

        if self.loading_style == "five_route_biophys":
            self.trafficking = MHCTraffickingModule(d, d_context=config.apc_dim, hidden_dim=64)
            self.route_avail_scale = nn.Parameter(torch.ones(len(TRAFFICKING_ROUTES)))
            self.geom_route_prior_raw = nn.Parameter(torch.tensor(1.5))
            self._chap_rank = 16
            self.chap_direct = nn.Linear(config.apc_dim, 2, bias=False)
            nn.init.zeros_(self.chap_direct.weight)
            self.chap_u = nn.Linear(config.apc_dim, 2 * self._chap_rank, bias=False)
            nn.init.zeros_(self.chap_u.weight)
            self.chap_v = nn.Linear(d, self._chap_rank, bias=False)
            self.tau_scale_raw = nn.Parameter(torch.tensor(-0.2))
            pres_res_out = nn.Linear(64, 1)
            nn.init.zeros_(pres_res_out.weight)
            nn.init.zeros_(pres_res_out.bias)
            self.pmhc_pres_head = nn.Sequential(
                nn.LayerNorm(d),
                nn.Linear(d, 64),
                nn.GELU(),
                pres_res_out,
            )
            abund_out = nn.Linear(64, 1)
            nn.init.zeros_(abund_out.weight)
            nn.init.zeros_(abund_out.bias)
            self.mhc_abundance_head = nn.Sequential(
                nn.LayerNorm(2 * d),
                nn.Linear(2 * d, 64),
                nn.GELU(),
                abund_out,
            )
        else:
            # General batch-independent 4-domain MHC summary + FiLM/bilinear WT-continuous head
            mhc_dim = 64
            self.mhc_g_proj = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, mhc_dim))
            s1_lin = nn.Linear(d, mhc_dim, bias=False)
            s2_lin = nn.Linear(d, mhc_dim, bias=False)
            nn.init.zeros_(s1_lin.weight)
            nn.init.zeros_(s2_lin.weight)
            self.mhc_s1_proj = s1_lin
            self.mhc_s2_proj = s2_lin
            if self.loading_style in (
                "dual_gate_film",
                "multi_gate_film",
                "holistic_langmuir_film",
            ):
                self.comp_gate = nn.Sequential(
                    nn.LayerNorm(mhc_dim + config.apc_dim),
                    nn.Linear(mhc_dim + config.apc_dim, 32),
                    nn.GELU(),
                    nn.Linear(32, self.num_proc_latents),
                )
            trunk_in = d + self.proc_dim + mhc_dim + 2
            self.pres_trunk = nn.Sequential(
                nn.LayerNorm(trunk_in),
                nn.Linear(trunk_in, self.pres_dim),
                nn.GELU(),
                nn.Linear(self.pres_dim, self.pres_dim),
                nn.GELU(),
            )
            # Smooth exact-zero-at-WT context modulation (FiLM + peptide*MHC*ctx bilinear!)
            self.ctx_scale = nn.Linear(config.apc_dim, self.pres_dim, bias=False)
            self.ctx_shift = nn.Linear(config.apc_dim, self.pres_dim, bias=False)
            self.ctx_direct = nn.Linear(config.apc_dim, 1, bias=False)
            self._ctx_rank = 16
            self.ctx_u = nn.Linear(config.apc_dim, self._ctx_rank, bias=False)
            self.ctx_v = nn.Linear(self.pres_dim + mhc_dim, self._ctx_rank, bias=False)
            for mod in (self.ctx_scale, self.ctx_shift, self.ctx_direct, self.ctx_u):
                nn.init.zeros_(mod.weight)
            pres_out = nn.Linear(self.pres_dim, 1)
            nn.init.zeros_(pres_out.weight)
            nn.init.zeros_(pres_out.bias)
            self.pres_out = pres_out
            if self.loading_style == "holistic_langmuir_film":
                # Langmuir fractional occupancy saturation (zeroes easy non-binder drift!)
                self.aff_lin_w = nn.Parameter(torch.tensor(-1.5))  # softplus ~ 0.20
                self.aff_sat_gain = nn.Parameter(torch.tensor(2.4))
                self.aff_sat_slope = nn.Parameter(torch.tensor(1.3))
                self.aff_sat_center = nn.Parameter(torch.tensor(2.6))
                # Kinetic stability -> presentation + UN-DETACHED chaperone kinetic-editing gate
                self.hl_edit_center = nn.Parameter(torch.tensor(2.0))
                self.hl_surf_w = nn.Parameter(torch.tensor(-1.0))  # softplus ~ 0.31
                self.ctx_hl_direct = nn.Linear(config.apc_dim, 1, bias=False)
                self.ctx_hl_u = nn.Linear(config.apc_dim, self._ctx_rank, bias=False)
                self.ctx_hl_v = nn.Linear(mhc_dim, self._ctx_rank, bias=False)
                nn.init.zeros_(self.ctx_hl_direct.weight)
                nn.init.zeros_(self.ctx_hl_u.weight)
                # Quantitative surface abundance calibration adapters (bergseng/pollock/wu)
                self.quant_abund_slope_raw = nn.ParameterDict(
                    {
                        ds: nn.Parameter(torch.tensor(0.5413))
                        for ds in DEFAULT_QUANT_ABUNDANCE_DATASETS
                    }
                )
                self.quant_abund_bias = nn.ParameterDict(
                    {ds: nn.Parameter(torch.zeros(())) for ds in DEFAULT_QUANT_ABUNDANCE_DATASETS}
                )

    def forward_batch(
        self,
        log10_kd: torch.Tensor,
        log10_hl: torch.Tensor,
        pooled_hidden: torch.Tensor,
        elut_contact: torch.Tensor,
        log_j_avail: torch.Tensor,
        apc_vec: torch.Tensor,
        pw_gates: torch.Tensor,
        enc_g1: torch.Tensor,
        enc_g2: torch.Tensor,
        enc_s1: torch.Tensor | None,
        enc_s2: torch.Tensor | None,
        *,
        has_stalk: torch.Tensor | None = None,
        has_s1: torch.Tensor | None = None,
        has_s2: torch.Tensor | None = None,
        open_n: torch.Tensor | None = None,
        open_c: torch.Tensor | None = None,
        z_proc: torch.Tensor | None = None,
        z_endo: torch.Tensor | None = None,
        unblock_hl_grad: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Batched Q2/Q3 over all ``M`` `(row, mhc)` candidates in ONE pass."""
        if self.loading_style == "holistic_langmuir_film":
            aff_drive = F.softplus(self.aff_lin_w) * (self.aff_center - log10_kd) + F.softplus(
                self.aff_sat_gain
            ) * torch.sigmoid(-F.softplus(self.aff_sat_slope) * (log10_kd - self.aff_sat_center))
            hl_base = _grad_scale(log10_hl, 0.08)
            hl_ctx = log10_hl if unblock_hl_grad else hl_base
        else:
            aff_drive = F.softplus(self.aff_scale_raw) * (self.aff_center - log10_kd)
            hl_base = log10_hl.detach()
            hl_ctx = hl_base

        if self.loading_style != "five_route_biophys":
            mhc_vec = self.mhc_g_proj(torch.cat([enc_g1, enc_g2], dim=-1))
            if enc_s1 is not None and has_s1 is not None:
                mhc_vec = mhc_vec + has_s1.unsqueeze(-1) * self.mhc_s1_proj(enc_s1)
            if enc_s2 is not None and has_s2 is not None:
                mhc_vec = mhc_vec + has_s2.unsqueeze(-1) * self.mhc_s2_proj(enc_s2)
            assert z_proc is not None
            if (
                self.loading_style in ("multi_gate_film", "holistic_langmuir_film")
                and z_proc.ndim == 3
            ):
                comp_w = F.softmax(self.comp_gate(torch.cat([mhc_vec, apc_vec], dim=-1)), dim=-1)
                z_proc_eff = torch.einsum("mk,mkd->md", comp_w, z_proc)
                route_w = comp_w
            elif self.loading_style == "dual_gate_film" and z_endo is not None:
                comp_w = F.softmax(self.comp_gate(torch.cat([mhc_vec, apc_vec], dim=-1)), dim=-1)
                z_proc_eff = comp_w[:, 0:1] * z_proc + comp_w[:, 1:2] * z_endo
                route_w = comp_w
            else:
                z_proc_eff = z_proc
                route_w = torch.ones(
                    (mhc_vec.size(0), 1), device=mhc_vec.device, dtype=mhc_vec.dtype
                )
            trunk_in = torch.cat(
                [
                    pooled_hidden,
                    z_proc_eff,
                    mhc_vec,
                    (self.aff_center - log10_kd).unsqueeze(-1),
                    hl_base.unsqueeze(-1),
                ],
                dim=-1,
            )
            h_base = self.pres_trunk(trunk_in)
            gamma = 0.5 * torch.tanh(self.ctx_scale(apc_vec))
            beta = self.ctx_shift(apc_vec)
            z_pres = h_base * (1.0 + gamma) + beta
            ctx_bilin = self.ctx_direct(apc_vec).squeeze(-1) + (
                self.ctx_u(apc_vec) * torch.tanh(self.ctx_v(torch.cat([h_base, mhc_vec], dim=-1)))
            ).sum(dim=-1)
            if self.loading_style == "holistic_langmuir_film":
                # Zero-at-WT chaperone kinetic-editing interaction (UN-DETACHED log10_hl!)
                hl_surf_term = F.softplus(self.hl_surf_w) * torch.tanh(
                    (hl_base - self.hl_edit_center) / 1.5
                )
                chap_hl_gate = self.ctx_hl_direct(apc_vec).squeeze(-1) + (
                    self.ctx_hl_u(apc_vec) * torch.tanh(self.ctx_hl_v(mhc_vec))
                ).sum(dim=-1)
                chap_hl_edit = chap_hl_gate * torch.tanh((hl_ctx - self.hl_edit_center) / 1.5)
                ctx_bilin = ctx_bilin + chap_hl_edit
            else:
                hl_surf_term = 0.0
            pres_res = self.pres_out(z_pres).squeeze(-1)
            log_n_surface_physics = self.pres_bias + aff_drive + hl_surf_term + pres_res + ctx_bilin
            log_n_surface = log_n_surface_physics + elut_contact
            return {
                "route_weights": route_w,
                "z_pres": z_pres,
                "log_j_supply": torch.zeros_like(log_n_surface),
                "log_j_load": log_n_surface - self.pres_bias,
                "log_j_load_physics": log_n_surface_physics - self.pres_bias,
                "log_n_surface": log_n_surface,
                "log_n_surface_physics": log_n_surface_physics,
                "pmhc_pres_res": pres_res,
                "elut_contact": elut_contact,
            }

        traff = self.trafficking(
            enc_g1,
            enc_g2,
            enc_s1,
            enc_s2,
            has_stalk=has_stalk,
            has_s1=has_s1,
            has_s2=has_s2,
            pathway_gates=pw_gates,
            context_vec=apc_vec,
        )
        route_logits = traff["logits"]  # (M, 5)
        if open_n is not None and open_c is not None:
            # Detach Q0 groove openness so Q2/Q3 elution gradients NEVER invert open_n/open_c!
            open_mean = 0.5 * (open_n.detach() + open_c.detach())
            g_scale = F.softplus(self.geom_route_prior_raw)
            closed = 1.0 - open_mean
            geom_bias = torch.stack(
                [
                    g_scale * closed,
                    0.35 * g_scale * closed,
                    0.35 * g_scale * closed,
                    g_scale * open_mean,
                    0.35 * g_scale * open_mean,
                ],
                dim=-1,
            )
            route_logits = route_logits + geom_bias
        route_w = F.softmax(route_logits, dim=-1)  # (M, 5)
        if log_j_avail.ndim == 1:
            route_j = log_j_avail.unsqueeze(-1).expand(-1, route_w.size(-1))
        else:
            route_j = log_j_avail
        log_route_w = torch.log(route_w.clamp_min(1e-7))
        route_fluxes = log_route_w + F.softplus(self.route_avail_scale).unsqueeze(0) * route_j
        log_j_supply = torch.logsumexp(route_fluxes, dim=-1)

        pmhc_pres_res = self.pmhc_pres_head(pooled_hidden).squeeze(-1)
        chap_u = self.chap_u(apc_vec).view(-1, 2, self._chap_rank)
        chap_v = torch.tanh(self.chap_v(pooled_hidden))
        edit_alpha = torch.asinh(
            self.chap_direct(apc_vec) + torch.einsum("nkr,nr->nk", chap_u, chap_v)
        )
        chaperone_edit = edit_alpha[:, 0] * aff_drive + edit_alpha[:, 1] * hl_base
        mhc_abund = self.mhc_abundance_head(torch.cat([enc_g1, enc_g2], dim=-1)).squeeze(-1)

        # Pure-physics surface presentation (zero pmhc_pres_res or elut_contact shortcuts!)
        log_j_load_physics = log_j_supply + aff_drive + chaperone_edit + mhc_abund
        log_n_surface_physics = (
            self.pres_bias + log_j_load_physics + F.softplus(self.tau_scale_raw) * hl_base
        )
        log_j_load = log_j_load_physics + elut_contact + pmhc_pres_res
        log_n_surface = self.pres_bias + log_j_load + F.softplus(self.tau_scale_raw) * hl_base
        return {
            "route_weights": route_w,
            "route_fluxes": route_fluxes,
            "log_j_supply": log_j_supply,
            "log_j_load": log_j_load,
            "log_j_load_physics": log_j_load_physics,
            "log_n_surface": log_n_surface,
            "log_n_surface_physics": log_n_surface_physics,
            "pmhc_pres_res": pmhc_pres_res,
            "elut_contact": elut_contact,
        }


class UnifiedMSObservationHead(nn.Module):
    """Module 5 (Q4): Batched LC-MS detectability + `k_off` IP recovery -> `MS_Obs`."""

    def __init__(self, config: PrestoV6Config) -> None:
        super().__init__()
        self.pure_seq_ms = str(config.arch_variant) == "v7_holistic_learned"
        det_out = nn.Linear(64, 1)
        nn.init.zeros_(det_out.weight)
        nn.init.zeros_(det_out.bias)
        if self.pure_seq_ms:
            # Zero peptide_biophys_25 sidecar: pure sequence encoder + learned latent assay bias
            self.ms_assay: MSAssayLayer | None = None
            self.pep_detect_head = nn.Sequential(
                nn.LayerNorm(config.d_model),
                nn.Linear(config.d_model, 64),
                nn.GELU(),
                det_out,
            )
            self._ms_lat_dim = 16
            self.ms_pep_proj = nn.Sequential(
                nn.LayerNorm(config.d_model),
                nn.Linear(config.d_model, self._ms_lat_dim),
                nn.Tanh(),
            )
            self.ms_axis_w = nn.ParameterDict(
                {
                    f"{ax}__{val}": nn.Parameter(torch.zeros(self._ms_lat_dim))
                    for ax in MS_ASSAY_AXES
                    for val in MS_ASSAY_VOCAB[ax]
                    if val != "unknown"
                }
            )
            self.ms_axis_b = nn.ParameterDict(
                {
                    f"{ax}__{val}": nn.Parameter(torch.zeros(()))
                    for ax in MS_ASSAY_AXES
                    for val in MS_ASSAY_VOCAB[ax]
                    if val != "unknown"
                }
            )
            self.ms1_cont_slope_raw = nn.Parameter(torch.tensor(0.5413))
            self.ms1_cont_bias = nn.Parameter(torch.zeros(()))
        else:
            self.ms_assay = MSAssayLayer()
            self.pep_detect_head = nn.Sequential(
                nn.LayerNorm(config.d_model + PEP_BIOPHYS_DIM),
                nn.Linear(config.d_model + PEP_BIOPHYS_DIM, 64),
                nn.GELU(),
                det_out,
            )
        self.ip_koff_recovery_raw = nn.Parameter(torch.tensor(-2.0))

    def forward_batch(
        self,
        rows: Sequence[Observation],
        pep_pooled: torch.Tensor,
        *,
        log_n_surface: torch.Tensor,
        log10_half_life: torch.Tensor,
        has_mhc_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Batched Q4 over all ``N`` rows."""
        dev, dt = pep_pooled.device, pep_pooled.dtype
        if self.pure_seq_ms:
            detect_base = self.pep_detect_head(pep_pooled).squeeze(-1)
            pep_lat = self.ms_pep_proj(pep_pooled)  # (N, 16)
            assay_delta = torch.zeros_like(detect_base)
            for i, r in enumerate(rows):
                msa = r.context.ms_assay
                if not msa:
                    continue
                d_i = assay_delta.new_zeros(())
                for ax, val in msa.items():
                    if not val or val == "unknown":
                        continue
                    k = f"{ax}__{val}"
                    if k in self.ms_axis_w:
                        d_i = d_i + (pep_lat[i] * self.ms_axis_w[k]).sum() + self.ms_axis_b[k]
                assay_delta[i] = d_i
            ms_detect = detect_base + assay_delta
            ip_rec = (
                has_mhc_mask
                * F.softplus(self.ip_koff_recovery_raw)
                * _grad_scale(log10_half_life, 0.05)
            )
            ms_resp = ms_detect + ip_rec
            ms_obs = torch.where(has_mhc_mask > 0.5, log_n_surface + ms_resp, ms_resp)
            ms1_cont = F.softplus(self.ms1_cont_slope_raw) * ms_detect + self.ms1_cont_bias
            return {
                "ms_detectability": ms_detect,
                "ms_response": ms_resp,
                "ms_observation": ms_obs,
                "ms1_intensity_z": ms1_cont,
            }
        bio25 = torch.tensor([peptide_biophys_25(r.peptide) for r in rows], device=dev, dtype=dt)
        detect_base = self.pep_detect_head(torch.cat([pep_pooled, bio25], dim=-1)).squeeze(-1)
        assert self.ms_assay is not None
        assay_delta = self.ms_assay.forward_batch_flat(
            [(r.peptide, r.context.ms_assay) for r in rows], device=dev, dtype=dt
        )
        ms_detect = detect_base + assay_delta
        # Detach log10_half_life in Q4 IP-wash recovery so MS apparatus supervision cannot
        # distort Q0 intrinsic k_off / t_1/2 while preserving forward causal IP recovery.
        ip_rec = has_mhc_mask * F.softplus(self.ip_koff_recovery_raw) * log10_half_life.detach()
        ms_resp = ms_detect + ip_rec
        ms_obs = torch.where(has_mhc_mask > 0.5, log_n_surface + ms_resp, ms_resp)
        return {
            "ms_detectability": ms_detect,
            "ms_response": ms_resp,
            "ms_observation": ms_obs,
        }


class UnifiedEffectorAndTCellHead(nn.Module):
    """Module 6 (Q5): Population-level T-cell assay propensities + auxiliary receptor docking.

    Scope & structure:
      - Without an individual's paired TCR repertoire sequence, Q5 models **population-level
        assay response propensities** (distinct per assay family: ``pmhc_multimer``,
        ``soluble_factor_release``, ``activation_or_proliferation``, ``cytotoxicity``).
      - Each assay family combines a shared surface-recognition backbone with its own
        lightweight family-specific recognition residual and independent supply weights
        (allowing distinct rankings across cytotoxicity, cytokine release, activation, and
        multimer assays while keeping ``pmhc_multimer`` and exogenous delivery strictly
        APC-free).
      - ``ReceptorDockingModule`` emits simultaneous, sequence-conditioned MHC–receptor
        compatibility logits as an independent auxiliary Q5 output supervised by CD8/CD4 host
        biology.
    """

    def __init__(self, config: PrestoV6Config) -> None:
        super().__init__()
        d = int(config.d_model)
        self.holistic_learned = str(config.arch_variant) == "v7_holistic_learned"
        self.docking = ReceptorDockingModule(d, d_dock=64)
        rec_in_dim = 2 * d + 2
        self.tcr_recog_head = nn.Sequential(
            nn.LayerNorm(rec_in_dim),
            nn.Linear(rec_in_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        # Distinct per-assay-family residual recognition heads (zero-init output so cross-family
        # transfer starts cleanly while enabling distinct per-family rankings immediately).
        fam_heads: dict[str, nn.Module] = {}
        for fam in DEFAULT_TCELL_FAMILIES:
            out_lin = nn.Linear(32, 1)
            nn.init.zeros_(out_lin.weight)
            nn.init.zeros_(out_lin.bias)
            fam_heads[fam] = nn.Sequential(
                nn.LayerNorm(rec_in_dim),
                nn.Linear(rec_in_dim, 32),
                nn.GELU(),
                out_lin,
            )
        self.family_recog_heads = nn.ModuleDict(fam_heads)

        self.mm_aff_w = nn.Parameter(torch.tensor(0.5))
        self.mm_stab_w = nn.Parameter(torch.tensor(0.3))
        self.mm_bias = nn.Parameter(torch.tensor(0.0))
        self.family_pres_w = nn.ParameterDict(
            {
                fam: nn.Parameter(torch.tensor(0.6))
                for fam in DEFAULT_TCELL_FAMILIES
                if fam != "pmhc_multimer"
            }
        )
        self.family_exog_aff_w = nn.ParameterDict(
            {
                fam: nn.Parameter(torch.tensor(0.5))
                for fam in DEFAULT_TCELL_FAMILIES
                if fam != "pmhc_multimer"
            }
        )
        self.family_stab_w = nn.ParameterDict(
            {
                fam: nn.Parameter(torch.tensor(0.3 if fam == "cytotoxicity" else 0.1))
                for fam in DEFAULT_TCELL_FAMILIES
                if fam != "pmhc_multimer"
            }
        )
        self.func_bias = nn.Parameter(torch.tensor(0.0))
        self.track_offsets = nn.ParameterDict(
            {fam: nn.Parameter(torch.zeros(())) for fam in DEFAULT_TCELL_FAMILIES}
        )
        self.use_thymic_tolerance = bool(config.use_thymic_tolerance)
        if self.use_thymic_tolerance:
            # Non-negative bounded weights on the 4 [0, 1] human proteome foreignness features:
            # strictly Q5-only (zero connection to Q0–Q4) and monotonically increasing in
            # foreignness (models central thymic negative selection).
            self.family_thymic_theta_raw = nn.ParameterDict(
                {
                    fam: nn.Parameter(torch.full((THYMIC_FEATURE_DIM,), -1.5))
                    for fam in DEFAULT_TCELL_FAMILIES
                }
            )
        self.ordinal_head = nn.Linear(d + 2, 3)
        self.pres_dim = int(config.pres_dim)
        pres_lat_heads: dict[str, nn.Module] = {}
        for fam in DEFAULT_TCELL_FAMILIES:
            if fam == "pmhc_multimer":
                continue
            pl = nn.Linear(self.pres_dim, 1, bias=False)
            nn.init.zeros_(pl.weight)
            pres_lat_heads[fam] = pl
        self.family_pres_latent_heads = nn.ModuleDict(pres_lat_heads)
        if self.holistic_learned:
            # Peptide-dependent sequence-conditioned pMHC x Immune-Receptor head
            # (enables NKG2A_CD94 vs NKG2C_CD94 differential recognition on HLA-E, KIR on HLA-C!)
            self._pmhc_rec_dim = 64
            self.pmhc_rec_z_proj = nn.Sequential(
                nn.LayerNorm(2 * d),
                nn.Linear(2 * d, self._pmhc_rec_dim),
                nn.GELU(),
                nn.Linear(self._pmhc_rec_dim, self._pmhc_rec_dim),
            )
            self.pmhc_rec_r_proj = nn.Sequential(
                nn.LayerNorm(2 * d),
                nn.Linear(2 * d, self._pmhc_rec_dim),
                nn.GELU(),
                nn.Linear(self._pmhc_rec_dim, self._pmhc_rec_dim),
            )
            self.pmhc_rec_mlp = nn.Sequential(
                nn.LayerNorm(self._pmhc_rec_dim + 2),
                nn.Linear(self._pmhc_rec_dim + 2, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )

    def _thymic_delta(
        self,
        fam: str,
        thymic_feats: torch.Tensor | None,
        like: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_thymic_tolerance or thymic_feats is None:
            return torch.zeros_like(like)
        w = F.softplus(self.family_thymic_theta_raw[fam]).clamp(max=1.5)
        return (thymic_feats.to(device=like.device, dtype=like.dtype) * w).sum(dim=-1)

    def forward_tcell_batch(
        self,
        log10_kd: torch.Tensor,
        log10_hl: torch.Tensor,
        pooled_hidden: torch.Tensor,
        open_n: torch.Tensor,
        open_c: torch.Tensor,
        q3_pres: torch.Tensor,
        pep_pooled: torch.Tensor,
        *,
        thymic_feats: torch.Tensor | None = None,
        z_pres: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Batched per-family T-cell propensities & causal delivery logits over all ``M`` cands."""
        # Soft-scaled log10_hl in v7 (gentle stability reinforcement without swamping)
        open_pair = torch.stack([open_n.detach(), open_c.detach()], dim=-1)
        hl_det = _grad_scale(log10_hl, 0.08) if self.holistic_learned else log10_hl.detach()
        rec_in = torch.cat([pooled_hidden, pep_pooled, open_pair], dim=-1)
        tcr_recog = self.tcr_recog_head(rec_in).squeeze(-1)
        aff_sig = 2.6 - log10_kd

        mm_thym = self._thymic_delta("pmhc_multimer", thymic_feats, tcr_recog)
        mm_recog = tcr_recog + self.family_recog_heads["pmhc_multimer"](rec_in).squeeze(-1)
        mm_logit = (
            mm_recog
            + F.softplus(self.mm_aff_w) * aff_sig
            + F.softplus(self.mm_stab_w) * hl_det
            + mm_thym
            + self.mm_bias
        )

        tcell_values: dict[str, torch.Tensor] = {
            "pmhc_multimer": mm_logit + self.track_offsets["pmhc_multimer"],
        }
        tcell_values_exogenous: dict[str, torch.Tensor] = {
            "pmhc_multimer": mm_logit + self.track_offsets["pmhc_multimer"],
        }
        for fam in DEFAULT_TCELL_FAMILIES:
            if fam == "pmhc_multimer":
                continue
            fam_recog = tcr_recog + self.family_recog_heads[fam](rec_in).squeeze(-1)
            fam_thym = self._thymic_delta(fam, thymic_feats, tcr_recog)
            stab_term = F.softplus(self.family_stab_w[fam]) * hl_det
            pres_lat_term = (
                self.family_pres_latent_heads[fam](z_pres).squeeze(-1)
                if z_pres is not None
                else 0.0
            )
            endog_fam = (
                fam_recog
                + F.softplus(self.family_pres_w[fam]) * q3_pres
                + pres_lat_term
                + stab_term
                + fam_thym
                + self.func_bias
                + self.track_offsets[fam]
            )
            exog_fam = (
                fam_recog
                + F.softplus(self.family_exog_aff_w[fam]) * aff_sig
                + stab_term
                + fam_thym
                + self.func_bias
                + self.track_offsets[fam]
            )
            tcell_values[fam] = endog_fam
            tcell_values_exogenous[fam] = exog_fam

        func_endog = tcell_values["soluble_factor_release"]
        func_exog = tcell_values_exogenous["soluble_factor_release"]
        tcell_values["functional_exogenous"] = func_exog
        tcell_values["functional_endogenous"] = func_endog
        tcell_values_exogenous["functional_exogenous"] = func_exog
        tcell_values_exogenous["functional_endogenous"] = func_endog

        ordinal_logits = self.ordinal_head(
            torch.cat([pooled_hidden, mm_logit.unsqueeze(-1), func_endog.unsqueeze(-1)], dim=-1)
        )
        return {
            "tcell_recognition": tcr_recog,
            "tcell_multimer_binding": mm_logit,
            "tcell_functional_exogenous": func_exog,
            "tcell_functional_endogenous": func_endog,
            "tcell_values": tcell_values,
            "tcell_values_exogenous": tcell_values_exogenous,
            "ordinal_intensity_logits": ordinal_logits,
        }

    def forward_docking_unique(
        self,
        enc_g1_u: torch.Tensor,
        enc_g2_u: torch.Tensor,
        enc_s1_u: torch.Tensor | None,
        enc_s2_u: torch.Tensor | None,
        has_stalk_u: torch.Tensor,
        receptor_encs: Sequence[tuple[str, torch.Tensor | None, torch.Tensor | None]],
        *,
        has_s1_u: torch.Tensor | None = None,
        has_s2_u: torch.Tensor | None = None,
    ) -> dict[str, dict[str, torch.Tensor]]:
        """Score docking ONCE per unique 4-domain MHC × receptor ``[U_mhc]`` (30× faster)."""
        u_m = enc_g1_u.size(0)
        dock_by_rec: dict[str, dict[str, torch.Tensor]] = {}
        for r_name, r1_e, r2_e in receptor_encs:
            r1_b = r1_e.unsqueeze(0).expand(u_m, -1) if r1_e is not None else None
            r2_b = r2_e.unsqueeze(0).expand(u_m, -1) if r2_e is not None else None
            dock_by_rec[r_name] = self.docking(
                enc_g1_u,
                enc_g2_u,
                enc_s1_u,
                enc_s2_u,
                r1_b,
                r2_b,
                has_stalk=has_stalk_u,
                has_s1=has_s1_u,
                has_s2=has_s2_u,
            )
        return dock_by_rec

    def score_pmhc_receptor_pair(
        self,
        z_bind: torch.Tensor,
        pep_pooled: torch.Tensor,
        log10_kd: torch.Tensor,
        dock_logit: torch.Tensor,
        r1_e: torch.Tensor | None,
        r2_e: torch.Tensor | None,
    ) -> torch.Tensor:
        """Sequence-conditioned peptide-selective pMHC x Receptor recognition score."""
        if not self.holistic_learned:
            return dock_logit + (2.6 - log10_kd)
        dev, dt = z_bind.device, z_bind.dtype
        r1 = r1_e.to(device=dev, dtype=dt) if r1_e is not None else torch.zeros_like(z_bind)
        r2 = r2_e.to(device=dev, dtype=dt) if r2_e is not None else torch.zeros_like(z_bind)
        z_p = self.pmhc_rec_z_proj(torch.cat([z_bind, pep_pooled], dim=-1))
        r_p = self.pmhc_rec_r_proj(torch.cat([r1, r2], dim=-1))
        prod = z_p * r_p
        bilin = prod.sum(dim=-1, keepdim=True) * (1.0 / math.sqrt(float(self._pmhc_rec_dim)))
        feat = torch.cat([prod, bilin, dock_logit.unsqueeze(-1)], dim=-1)
        return dock_logit + self.pmhc_rec_mlp(feat).squeeze(-1)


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


class PrestoV6(nn.Module):
    """Vectorized, zero-sidecar 6-module pan-MHC-class, pan-species causal DAG."""

    def __init__(
        self,
        config: PrestoV6Config | None = None,
        *,
        thymic_index: HumanThymicIndex | None = None,
    ) -> None:
        super().__init__()
        self.config = config or PrestoV6Config()
        self._thymic_index = thymic_index
        self.encoder = SequenceEncoder(
            d_model=self.config.d_model,
            n_layers=self.config.n_layers,
            n_heads=self.config.n_heads,
            d_ff=self.config.d_ff,
            dropout=self.config.dropout,
            max_len=self.config.max_length,
            vocab_size=21,
        )
        self.groove_physics = GroovePhysicsCore(self.config)
        self.processing_flux = UnifiedProcessingAndFlux(self.config)
        self.loading_surface = UnifiedLoadingAndSurface(self.config)
        self.ms_observation = UnifiedMSObservationHead(self.config)
        self.effector_tcell = UnifiedEffectorAndTCellHead(self.config)

    def _encode_all(
        self, seqs: Sequence[str]
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Deduplicated length-bucketed encoding across all unique sequences in a batch."""
        uniq = list(dict.fromkeys(s for s in seqs if s))
        if not uniq:
            return {}, {}
        dev = next(self.parameters()).device
        by_len: dict[int, list[str]] = {}
        for s in uniq:
            by_len.setdefault(len(s), []).append(s)
        pooled_map: dict[str, torch.Tensor] = {}
        states_map: dict[str, torch.Tensor] = {}
        for length, bucket in by_len.items():
            arr = np.zeros((len(bucket), length), dtype=np.int64)
            for i, s in enumerate(bucket):
                raw = np.frombuffer(s.encode("ascii"), dtype=np.uint8)
                arr[i, : raw.size] = _AA_ASCII_LUT[raw]
            tokens = torch.from_numpy(arr).to(device=dev)
            pooled, states = self.encoder(tokens)
            for i, s in enumerate(bucket):
                pooled_map[s] = pooled[i]
                states_map[s] = states[i]
        return pooled_map, states_map

    def forward_batch(
        self,
        rows: Sequence[Observation],
        *,
        receptors: Sequence[str | ReceptorInput] = STANDARD_RECEPTOR_BUNDLE,
        compute_receptors: bool = True,
        unblock_hl_grad: bool = False,
    ) -> dict[str, Any]:
        """Single-pass fully vectorized causal DAG returning dense Q0–Q5 batch tensors."""
        n = len(rows)
        dev = next(self.parameters()).device
        dt = next(self.parameters()).dtype
        if n == 0:
            return {"n": 0, "primary_values": torch.zeros((0,), device=dev, dtype=dt)}

        # Resolve host-appropriate receptors for every distinct host species in the batch
        resolved_recs: list[ReceptorInput] = []
        dock_missing_species: list[tuple[str, str]] = []
        nk_rec_aliases: set[str] = set()
        for row in rows:
            if row.endpoint.startswith("pmhc_quantity:nk_"):
                nk_rec_aliases.add(row.endpoint.split("pmhc_quantity:nk_", 1)[1])
        if compute_receptors or nk_rec_aliases:
            host_species: list[str | None] = [None]
            seen_sp: set[str | None] = {None}
            for row in rows:
                sp_cands: list[str | None] = [resolve_row_immune_species(row)]
                for m in row.mhc:
                    sp_cands.append(m.species1)
                    sp_cands.append(m.species2)
                for sp in sp_cands:
                    if sp and sp not in seen_sp:
                        seen_sp.add(sp)
                        host_species.append(sp)
            seen_rec_names: set[str] = set()
            rec_inputs: list[str | ReceptorInput] = list(receptors) if compute_receptors else []
            for alias in sorted(nk_rec_aliases):
                rec_inputs.append(alias)
            for r in rec_inputs:
                if isinstance(r, ReceptorInput):
                    if r.name not in seen_rec_names:
                        seen_rec_names.add(r.name)
                        resolved_recs.append(r)
                    continue
                for sp in host_species:
                    try:
                        rr = resolve_receptor(r, species=sp)
                    except (KeyError, ValueError):
                        if sp is not None:
                            dock_missing_species.append((str(sp), str(r)))
                        continue
                    if rr.name not in seen_rec_names:
                        seen_rec_names.add(rr.name)
                        resolved_recs.append(rr)
        seq_bag: list[str] = []
        for row in rows:
            if row.peptide:
                seq_bag.append(row.peptide)
            for m in row.mhc:
                seq_bag.extend([m.groove1, m.groove2])
                if m.stalk1:
                    seq_bag.append(m.stalk1)
                if m.stalk2:
                    seq_bag.append(m.stalk2)
        for rec in resolved_recs:
            if rec.chain1:
                seq_bag.append(rec.chain1)
            if rec.chain2:
                seq_bag.append(rec.chain2)

        enc_pooled, enc_states = self._encode_all(seq_bag)
        pep_pooled = torch.stack([enc_pooled[r.peptide] for r in rows], dim=0)

        # Q1: Batched intracellular peptide generation & availability flux (all N rows!)
        q1 = self.processing_flux.forward_batch(rows, pep_pooled)

        # Build flattened candidate index across all rows with MHC (supports MIL bags!)
        # Strictly sequence-only pair keys (zero m.mhc_class metadata!)
        pair_to_idx: dict[tuple[str, str, str], int] = {}
        unique_pairs: list[tuple[str, str, str]] = []
        mhc4d_to_idx: dict[tuple[str, str, str | None, str | None], int] = {}
        unique_mhc4d: list[tuple[str, str, str | None, str | None]] = []

        cand_row_ids: list[int] = []
        cand_pair_ids: list[int] = []
        cand_mhc4d_ids: list[int] = []
        row_cand_spans: list[tuple[int, int]] = []
        has_mhc_list: list[float] = []

        c_cursor = 0
        for r_i, row in enumerate(rows):
            if not row.mhc:
                row_cand_spans.append((c_cursor, c_cursor))
                has_mhc_list.append(0.0)
                continue
            has_mhc_list.append(1.0)
            start_c = c_cursor
            for m in row.mhc:
                pk = (row.peptide, m.groove1, m.groove2)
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
                c_cursor += 1
            row_cand_spans.append((start_c, c_cursor))

        n_cands = c_cursor
        has_mhc_mask = torch.tensor(has_mhc_list, device=dev, dtype=dt)
        row_log_n_surface = torch.zeros((n,), device=dev, dtype=dt)
        row_log_n_surface_physics = torch.zeros((n,), device=dev, dtype=dt)
        row_log10_hl = torch.zeros((n,), device=dev, dtype=dt)
        row_best_cand = [-1] * n
        row_best_q0_cand = [-1] * n

        q0_pairs: dict[str, Any] | None = None
        q23_cands: dict[str, torch.Tensor] | None = None
        q5_cands: dict[str, Any] | None = None
        dock_unique: dict[str, dict[str, torch.Tensor]] = {}
        cand_row_t = torch.tensor(cand_row_ids, dtype=torch.long, device=dev)
        cand_pair_t = torch.tensor(cand_pair_ids, dtype=torch.long, device=dev)

        if n_cands > 0:
            # Q0: ONE batched GroovePhysicsCore pass over deduplicated (pep, g1, g2) pairs
            q0_pairs = self.groove_physics.score_pairs_batch(unique_pairs, enc_pooled, enc_states)

            c_kd = q0_pairs["log10_kd"].index_select(0, cand_pair_t)
            c_hl = q0_pairs["log10_half_life"].index_select(0, cand_pair_t)
            c_hid = q0_pairs["pooled_hidden"].index_select(0, cand_pair_t)
            c_elut_c = q0_pairs["elut_contact"].index_select(0, cand_pair_t)
            c_on = q0_pairs["groove_geometry"]["open_n"].index_select(0, cand_pair_t)
            c_oc = q0_pairs["groove_geometry"]["open_c"].index_select(0, cand_pair_t)

            # Build deduplicated 4-domain MHC embeddings + exact per-row stalk masks [U_mhc, d]
            g1_u = torch.stack([enc_pooled[m[0]] for m in unique_mhc4d], dim=0)
            g2_u = torch.stack([enc_pooled[m[1]] for m in unique_mhc4d], dim=0)
            any_s1 = any(m[2] is not None for m in unique_mhc4d)
            any_s2 = any(m[3] is not None for m in unique_mhc4d)
            zero_d = torch.zeros((self.config.d_model,), device=dev, dtype=dt)
            s1_u = (
                torch.stack(
                    [enc_pooled[m[2]] if m[2] is not None else zero_d for m in unique_mhc4d],
                    dim=0,
                )
                if any_s1
                else None
            )
            s2_u = (
                torch.stack(
                    [enc_pooled[m[3]] if m[3] is not None else zero_d for m in unique_mhc4d],
                    dim=0,
                )
                if any_s2
                else None
            )
            has_s1_u = torch.tensor(
                [1.0 if m[2] is not None else 0.0 for m in unique_mhc4d], device=dev, dtype=dt
            )
            has_s2_u = torch.tensor(
                [1.0 if m[3] is not None else 0.0 for m in unique_mhc4d], device=dev, dtype=dt
            )
            has_stalk_u = ((has_s1_u > 0.5) | (has_s2_u > 0.5)).to(dtype=dt)

            cm_t = torch.tensor(cand_mhc4d_ids, dtype=torch.long, device=dev)
            # Q2 & Q3: ONE batched surface presentation pass
            q23_cands = self.loading_surface.forward_batch(
                c_kd,
                c_hl,
                c_hid,
                c_elut_c,
                q1["route_log_j_avail"].index_select(0, cand_row_t),
                q1["apc_state"].index_select(0, cand_row_t),
                q1["pathway_gates"].index_select(0, cand_row_t),
                g1_u.index_select(0, cm_t),
                g2_u.index_select(0, cm_t),
                s1_u.index_select(0, cm_t) if s1_u is not None else None,
                s2_u.index_select(0, cm_t) if s2_u is not None else None,
                has_stalk=has_stalk_u.index_select(0, cm_t),
                has_s1=has_s1_u.index_select(0, cm_t),
                has_s2=has_s2_u.index_select(0, cm_t),
                open_n=c_on,
                open_c=c_oc,
                z_proc=(q1["z_proc"].index_select(0, cand_row_t) if "z_proc" in q1 else None),
                z_endo=(q1["z_endo"].index_select(0, cand_row_t) if "z_endo" in q1 else None),
                unblock_hl_grad=unblock_hl_grad,
            )

            # Vectorized MIL bag aggregation per row (logmeanexp over MHC bag)
            bag_counts = torch.zeros((n,), device=dev, dtype=dt).index_add_(
                0, cand_row_t, torch.ones((n_cands,), device=dev, dtype=dt)
            )
            log_bag = torch.log(bag_counts.clamp_min(1.0))
            lse_bag, _ = _segment_logsumexp_and_softmax(q23_cands["log_n_surface"], cand_row_t, n)
            row_log_n_surface = torch.where(bag_counts > 0.5, lse_bag - log_bag, row_log_n_surface)
            lse_bag_phys, _ = _segment_logsumexp_and_softmax(
                q23_cands["log_n_surface_physics"], cand_row_t, n
            )
            row_log_n_surface_physics = torch.where(
                bag_counts > 0.5, lse_bag_phys - log_bag, row_log_n_surface_physics
            )

            # Separate causal selectors:
            #   - row_best_q0_cand: argmin(log10_kd) (Q0 sequence-only for Q0 & multimer)
            #   - row_best_cand:    argmax(log_n_surface) (Q3 surface for Q3/Q4/endog)
            c_kd_det = c_kd.detach()
            c_surf_det = q23_cands["log_n_surface"].detach()
            best_c_list: list[int] = []
            best_r_list: list[int] = []
            for r_i, (s0, s1) in enumerate(row_cand_spans):
                if s1 > s0:
                    bi_q0 = s0 if (s1 - s0 == 1) else s0 + int(torch.argmin(c_kd_det[s0:s1]).item())
                    bi_sf = (
                        s0 if (s1 - s0 == 1) else s0 + int(torch.argmax(c_surf_det[s0:s1]).item())
                    )
                    row_best_q0_cand[r_i] = bi_q0
                    row_best_cand[r_i] = bi_sf
                    best_c_list.append(bi_sf)
                    best_r_list.append(r_i)
            best_c_t = torch.tensor(best_c_list, dtype=torch.long, device=dev)
            best_r_t = torch.tensor(best_r_list, dtype=torch.long, device=dev)
            row_log10_hl = row_log10_hl.index_copy(0, best_r_t, c_hl.index_select(0, best_c_t))

            # Q5: ONE batched T-cell head + ONE deduplicated docking pass [U_mhc × R]
            cand_thymic: torch.Tensor | None = None
            if self.config.use_thymic_tolerance:
                thym_rows: list[tuple[float, float, float, float]] = []
                for obs in rows:
                    sp_raw = (resolve_row_immune_species(obs) or "").lower()
                    is_human = bool(sp_raw and ("homo" in sp_raw or "human" in sp_raw))
                    if is_human:
                        thym_rows.append(
                            thymic_foreignness_vector(obs.peptide, index=self._thymic_index)
                        )
                    else:
                        thym_rows.append((0.0, 0.0, 0.0, 0.0))
                row_thymic = torch.tensor(thym_rows, device=dev, dtype=dt)
                cand_thymic = row_thymic.index_select(0, cand_row_t)

            q5_cands = self.effector_tcell.forward_tcell_batch(
                c_kd,
                c_hl,
                c_hid,
                c_on,
                c_oc,
                q23_cands["log_n_surface"],
                pep_pooled.index_select(0, cand_row_t),
                thymic_feats=cand_thymic,
                z_pres=q23_cands.get("z_pres"),
            )
            if resolved_recs:
                rec_encs = [
                    (
                        rec.name,
                        enc_pooled[rec.chain1] if rec.chain1 else None,
                        enc_pooled[rec.chain2] if rec.chain2 else None,
                    )
                    for rec in resolved_recs
                ]
                dock_unique = self.effector_tcell.forward_docking_unique(
                    g1_u,
                    g2_u,
                    s1_u,
                    s2_u,
                    has_stalk_u,
                    rec_encs,
                    has_s1_u=has_s1_u,
                    has_s2_u=has_s2_u,
                )

        # Q4: ONE batched MS observation pass across all N rows
        q4 = self.ms_observation.forward_batch(
            rows,
            pep_pooled,
            log_n_surface=row_log_n_surface,
            log10_half_life=row_log10_hl,
            has_mhc_mask=has_mhc_mask,
        )

        # Resolve per-row primary scalar vector (strictly causal selector per endpoint!)
        rec_by_name = {rec.name: rec for rec in resolved_recs}
        prim_list: list[torch.Tensor] = []
        for r_i, row in enumerate(rows):
            ep = row.endpoint
            bc_sf = row_best_cand[r_i]
            bc_q0 = row_best_q0_cand[r_i]
            if bc_q0 < 0:
                if ep == "digest_observation":
                    enz_l = str(row.context.enzyme or "").lower()
                    if enz_l.startswith("cathepsin"):
                        prim_list.append(q1["endo_cleavage"][r_i])
                    else:
                        prim_list.append(q1["log_j_avail"][r_i])
                elif ep == "proteasome_observation" and (
                    self.config.arch_variant == "v7_holistic_learned"
                    and row.source
                    in ("deeptap_2023_tap_classification", "peters_2003_tap_affinity")
                ):
                    prim_list.append(q1["log_j_avail"][r_i])
                elif ep in (
                    "proteasome_observation",
                    "bulk_observation",
                    "elution_processing_observation",
                ):
                    prim_list.append(q1["log_j_avail"][r_i] + q4["ms_response"][r_i])
                elif ep == "ms_response":
                    prim_list.append(q4["ms_detectability"][r_i])
                else:
                    prim_list.append(q4["ms_observation"][r_i])
            else:
                pi_q0 = cand_pair_ids[bc_q0]
                assert q0_pairs is not None and q5_cands is not None
                if ep in ("elution_observation", "untyped_mhc_ms_observation"):
                    prim_list.append(q4["ms_observation"][r_i])
                elif ep.startswith("elution_quantity:"):
                    ds = ep.split("elution_quantity:", 1)[1]
                    base_ab = (
                        row_log_n_surface[r_i]
                        if ds == "wu_2019_lc_mrm"
                        else q4["ms_observation"][r_i]
                    )
                    if (
                        self.loading_surface.loading_style == "holistic_langmuir_film"
                        and ds in self.loading_surface.quant_abund_slope_raw
                    ):
                        prim_list.append(
                            F.softplus(self.loading_surface.quant_abund_slope_raw[ds]) * base_ab
                            + self.loading_surface.quant_abund_bias[ds]
                        )
                    else:
                        prim_list.append(base_ab)
                elif ep.startswith("pmhc_quantity:nk_"):
                    rec_alias = ep.split("pmhc_quantity:nk_", 1)[1]
                    rr = resolve_receptor(rec_alias)
                    mi_q0 = cand_mhc4d_ids[bc_q0]
                    dock_l = dock_unique[rr.name]["logit"][mi_q0]
                    rec_obj = rec_by_name[rr.name]
                    r1_e = enc_pooled[rec_obj.chain1] if rec_obj.chain1 else None
                    r2_e = enc_pooled[rec_obj.chain2] if rec_obj.chain2 else None
                    prim_list.append(
                        self.effector_tcell.score_pmhc_receptor_pair(
                            q0_pairs["pooled_hidden"][pi_q0],
                            pep_pooled[r_i],
                            q0_pairs["log10_kd"][pi_q0],
                            dock_l,
                            r1_e,
                            r2_e,
                        )
                    )
                elif ep.startswith("pmhc_quantity:"):
                    ds = ep.split("pmhc_quantity:", 1)[1]
                    prim_list.append(self.groove_physics.select_yeast_value(q0_pairs, pi_q0, ds))
                elif ep == "ms_response":
                    prim_list.append(q4["ms_detectability"][r_i])
                elif ep in DEFAULT_BINDING_ENDPOINTS:
                    prim_list.append(
                        self.groove_physics.select_binding_value(
                            q0_pairs, pi_q0, ep, row.assay_method
                        )
                    )
                elif ep == "half_life":
                    prim_list.append(
                        self.groove_physics.select_half_life_value(
                            q0_pairs, pi_q0, row.assay_method
                        )
                    )
                elif ep == "koff":
                    prim_list.append(q0_pairs["log10_koff"][pi_q0])
                elif ep == "kon":
                    prim_list.append(q0_pairs["log10_kon"][pi_q0])
                elif ep == "tm":
                    prim_list.append(q0_pairs["tm"][pi_q0])
                elif ep == "td50":
                    prim_list.append(q0_pairs["td50"][pi_q0])
                elif ep == "tcell_response":
                    fam = (
                        row.tcell_track.family
                        if row.tcell_track is not None
                        else "soluble_factor_release"
                    )
                    if fam == "pmhc_multimer":
                        prim_list.append(q5_cands["tcell_values"]["pmhc_multimer"][bc_q0])
                    elif row.context.delivery in ("peptide", "preformed_pmhc"):
                        prim_list.append(
                            q5_cands["tcell_values_exogenous"].get(
                                fam, q5_cands["tcell_functional_exogenous"]
                            )[bc_q0]
                        )
                    else:
                        prim_list.append(
                            q5_cands["tcell_values"].get(
                                fam, q5_cands["tcell_functional_endogenous"]
                            )[bc_sf]
                        )
                else:
                    prim_list.append(q4["ms_observation"][r_i])

        return {
            "n": n,
            "primary_values": torch.stack(prim_list, dim=0),
            "q0_pairs": q0_pairs,
            "q1": q1,
            "q23_cands": q23_cands,
            "q4": q4,
            "q5_cands": q5_cands,
            "dock_unique": dock_unique,
            "dock_missing_species": dock_missing_species,
            "row_log_n_surface": row_log_n_surface,
            "row_log_n_surface_physics": row_log_n_surface_physics,
            "row_best_cand": row_best_cand,
            "row_best_q0_cand": row_best_q0_cand,
            "row_cand_spans": row_cand_spans,
            "cand_pair_ids": cand_pair_ids,
            "cand_mhc4d_ids": cand_mhc4d_ids,
        }

    def forward(
        self,
        rows: Sequence[Observation],
        *,
        receptors: Sequence[str | ReceptorInput] = STANDARD_RECEPTOR_BUNDLE,
        compute_receptors: bool = True,
    ) -> list[CausalPrediction]:
        """Single-pass vectorized causal DAG returning ``list[CausalPrediction]`` (Q0–Q5)."""
        if not rows:
            return []
        b = self.forward_batch(rows, receptors=receptors, compute_receptors=compute_receptors)
        prim = b["primary_values"]
        q0_p = b["q0_pairs"]
        q1 = b["q1"]
        q23_c = b["q23_cands"]
        q4 = b["q4"]
        q5_c = b["q5_cands"]
        dock_u = b["dock_unique"]
        row_best = b["row_best_cand"]
        row_best_q0 = b["row_best_q0_cand"]
        row_spans = b["row_cand_spans"]
        row_surf = b["row_log_n_surface"]
        row_surf_phys = b["row_log_n_surface_physics"]
        cand_pair = b["cand_pair_ids"]
        cand_m4 = b["cand_mhc4d_ids"]

        results: list[CausalPrediction] = []
        for r_i, row in enumerate(rows):
            q1_r = {k: v[r_i] for k, v in q1.items()}
            q4_r = {k: v[r_i] for k, v in q4.items()}
            bc_sf = row_best[r_i]
            bc_q0 = row_best_q0[r_i]
            if bc_q0 < 0:
                results.append(
                    CausalPrediction(
                        observation_id=row.observation_id,
                        q0_biophysics=None,
                        q1_peptide_availability=q1_r,
                        q2_loading_trafficking=None,
                        q3_surface_abundance=None,
                        q4_ms_observation=q4_r,
                        q5_effector_and_tcell=None,
                        primary_value=prim[r_i],
                    )
                )
                continue

            pi_q0 = cand_pair[bc_q0]
            mi_q0 = cand_m4[bc_q0]
            assert q0_p is not None and q23_c is not None and q5_c is not None
            rs0, rs1 = q0_p["pair_reg_spans"][pi_q0]
            q0_r = {
                "log10_kd": q0_p["log10_kd"][pi_q0],
                "log10_koff": q0_p["log10_koff"][pi_q0],
                "log10_kon": q0_p["log10_kon"][pi_q0],
                "log10_half_life": q0_p["log10_half_life"][pi_q0],
                "tm": q0_p["tm"][pi_q0],
                "td50": q0_p["td50"][pi_q0],
                "binding_assays": {k: v[pi_q0] for k, v in q0_p["binding_assays"].items()},
                "groove_geometry": {k: v[pi_q0] for k, v in q0_p["groove_geometry"].items()},
                "register_weights": q0_p["register_weights_flat"][rs0:rs1],
                "register_candidates": q0_p["pair_reg_cands"][pi_q0],
                "pooled_hidden": q0_p["pooled_hidden"][pi_q0],
            }
            rw = q23_c["route_weights"][bc_sf]
            q2_r: dict[str, Any] = {
                "route_weights": rw,
                "log_j_supply": q23_c["log_j_supply"][bc_sf],
                "log_j_load": q23_c["log_j_load"][bc_sf],
                "log_j_load_physics": q23_c["log_j_load_physics"][bc_sf],
            }
            if rw.numel() == len(TRAFFICKING_ROUTES):
                q2_r["trafficking_routes"] = {
                    rn: rw[idx] for idx, rn in enumerate(TRAFFICKING_ROUTES)
                }
            if "route_fluxes" in q23_c:
                q2_r["route_fluxes"] = q23_c["route_fluxes"][bc_sf]
            if "z_pres" in q23_c:
                q2_r["z_pres"] = q23_c["z_pres"][bc_sf]
            q3_r = {
                "log_n_surface": row_surf[r_i],
                "log_n_surface_physics": row_surf_phys[r_i],
                "elution_presentation": row_surf[r_i],
                "elution_presentation_physics": row_surf_phys[r_i],
            }
            dock_r = {
                rec_name: {k: v[mi_q0] for k, v in d_map.items()}
                for rec_name, d_map in dock_u.items()
            }
            q5_r = {
                "receptor_docking": dock_r,
                "tcell_recognition": q5_c["tcell_recognition"][bc_q0],
                "tcell_multimer_binding": q5_c["tcell_multimer_binding"][bc_q0],
                "tcell_functional_exogenous": q5_c["tcell_functional_exogenous"][bc_q0],
                "tcell_functional_endogenous": q5_c["tcell_functional_endogenous"][bc_sf],
                "tcell_values": {
                    k: (v[bc_q0] if k in ("pmhc_multimer", "functional_exogenous") else v[bc_sf])
                    for k, v in q5_c["tcell_values"].items()
                },
                "tcell_values_exogenous": {
                    k: v[bc_q0] for k, v in q5_c["tcell_values_exogenous"].items()
                },
                "ordinal_intensity_logits": q5_c["ordinal_intensity_logits"][bc_sf],
            }
            cs0, cs1 = row_spans[r_i]
            diag: dict[str, Any] = {
                "best_q0_candidate_index": bc_q0 - cs0,
                "best_surface_candidate_index": bc_sf - cs0,
                "dock_missing_species": list(b["dock_missing_species"]),
            }
            if cs1 - cs0 > 1:
                diag["per_candidate_q0"] = [
                    {
                        "log10_kd": q0_p["log10_kd"][cand_pair[ci]],
                        "log10_half_life": q0_p["log10_half_life"][cand_pair[ci]],
                    }
                    for ci in range(cs0, cs1)
                ]
            results.append(
                CausalPrediction(
                    observation_id=row.observation_id,
                    q0_biophysics=q0_r,
                    q1_peptide_availability=q1_r,
                    q2_loading_trafficking=q2_r,
                    q3_surface_abundance=q3_r,
                    q4_ms_observation=q4_r,
                    q5_effector_and_tcell=q5_r,
                    primary_value=prim[r_i],
                    diagnostics=diag,
                )
            )
        return results
