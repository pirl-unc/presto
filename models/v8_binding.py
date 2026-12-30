"""Presto V8 Stage 1 peptide-MHC binding modules, groove encoders, and register decoding."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from .binding_interfaces import (
    BINDING_ROLE_NAMES,
    VALID_PFR_POS_MODES,
    DualTerminusEncoder,
    GlobalSummaryAdaLN,
    Groove3DRBFBias,
    PFRGrooveRimAttention,
    RoPESelfAttentionBlock,
    build_imgt_groove_3d_tensors,
    build_imgt_groove_coords,
    compute_core_relative_template_features,
    get_cached_arange,
)
from .execution_policy import (
    CUDA_GROUPED_MM_MAX_GROUPS,
    probe_cuda_grouped_mm_autograd,
    resolve_binding_compute_policy,
)
from .imgt_groove import (
    IMGT_AA_VOCAB_SIZE,
    VALID_V8_IMGT_GRID_MODES,
    align_groove_pan193_seqonly,
    init_imgt_core_groove_contact_logits,
    resolve_pan_grid_slots,
)
from .presto_v6 import _segment_logsumexp_and_softmax
from .register_layout import RegisterLayout, spans_for_length
from .v8_config import VALID_REGISTER_FREE_ENERGY_MODES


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


class _SlidingRegisterBindingHead(nn.Module):
    """Explicit sliding contiguous core register interaction (canonical G1 soft-pocket head).

    Enumerates contiguous binding core candidates via ``RegisterLayout`` (full-span for short
    peptides + sliding 9-mers with explicit N/C PFRs) and scores unblurred ``9 x n_grid``
    multi-channel bilinear pocket chemistry + 1 layer of core-to-grid cross-attention +
    learned groove geometric prior. Combines candidates via an exact Boltzmann partition
    function into ``z_bind`` and projects register probabilities back onto peptide residues
    to emit contiguous ``pos_w``.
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
        if mode != "softpocket":
            raise ValueError(
                f"Unknown _SlidingRegisterBindingHead mode={mode!r}; only 'softpocket' is supported"
            )
        del n_layers
        self.d_model = int(d_model)
        self.mode = "softpocket"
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
        self.use_frontier_rep_fixes = bool(use_frontier_rep_fixes)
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
                self.d_model, 2 * self.d_model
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

        # 2. Core-to-groove soft-pocket interaction blocks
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
                self.core_groove_gate_open: nn.Parameter | None = nn.Parameter(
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
            self.allele_gate_u: nn.Linear | None = nn.Linear(
                2 * self.d_model, self.n_core_slots * self.allele_gate_rank
            )
            nn.init.zeros_(self.allele_gate_u.weight)
            nn.init.zeros_(self.allele_gate_u.bias)
            self.allele_gate_v: nn.Parameter | None = nn.Parameter(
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
            self.slot_log_salience_closed: nn.Parameter | None = nn.Parameter(torch.log(sal_c))
            self.slot_log_salience_open: nn.Parameter | None = nn.Parameter(torch.log(sal_o))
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

        fuse_in = 4 * self.d_model + 5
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

        # Optional G1 frontier representation fixes (#232):
        # injects openness-gated dual-terminus (d_N, d_C, log L), RoPE peptide self-attention,
        # and global (z_pep, z_mhc) AdaLN conditioning.
        g_grid_eff = g_grid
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
            pfr_pair_al = pair_al_t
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
        c_grid_t = c_al_t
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
            delta_u = self.allele_gate_u(g_ctx_u).float().view(n_al, m_slots, self.allele_gate_rank)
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
            "sliding_softpocket_fixed" if self.pfr_rim_attn is not None else "sliding_softpocket"
        )
        policy = resolve_binding_compute_policy(dev, d_model=self.d_model, binding_arch=sl_arch)
        p_chunk = (
            policy.sliding_pocket_chunk_train if self.training else policy.sliding_pocket_chunk_eval
        )
        use_chunk_ckpt = bool(
            (not disable_inner_ckpt)
            and self.training
            and torch.is_grad_enabled()
            and (
                n_c > policy.sliding_ckpt_candidate_threshold or (per_chunk_grid and n_c > p_chunk)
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
                v_use = (F.pad(v_al_t_in, (0, k_pad - k_dim)) if k_pad > k_dim else v_al_t_in).to(
                    dtype=gmm_dt
                )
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
                            torch.arange(self.n_ch, device=dev, dtype=torch.int32) * (cnt * m_slots)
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
                                torch.arange(k_c, device=dev, dtype=torch.int32) * (cnt * m_slots)
                            ).unsqueeze(1)
                        ).reshape(-1)
                        ef_c = _call_grouped_mm(
                            u_c[c0:c1].reshape(k_c * cnt * m_slots, self.r_dim),
                            v_c[c0:c1].reshape(k_c * n_src, self.r_dim, k_pad),
                            offs_ch,
                        )
                        e_parts_ch.append(ef_c.view(k_c, cnt, m_slots, k_pad)[..., :k_dim])
                    e_mat_s = torch.cat(e_parts_ch, dim=0).permute(1, 2, 3, 0).contiguous() * inv_sr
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
            policy.sliding_xattn_chunk_train if self.training else policy.sliding_xattn_chunk_eval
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
        z_cand = self.cand_fuse(
            torch.cat([z_core, pocket_out, z_n_pfr, z_c_pfr, geom_feats], dim=-1)
        )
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
                cg_w_al=cg_w_al,
                cg_w_shared=cg_w,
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
