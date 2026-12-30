"""Presto V8 shared conditioning, assay modulators, readouts, context, and receptor encoders."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..data.assay_measurement import AXES as ASSAY_AXES
from ..data.biology_sequences import (
    parse_intervention_name_and_sign,
    resolve_cytokine_sequences,
    resolve_enzyme_sequences,
    resolve_gene_sequences,
    resolve_intervention_sequences,
)
from ..data.modular import SOURCE_LOCALIZATIONS, Observation
from .imgt_groove import IMGT_AA_VOCAB_SIZE, resolve_pan_grid_slots
from .ms_assay import MS_ASSAY_AXES, MS_ASSAY_VOCAB, canonicalize_ms_assay_context
from .v8_binding import _align_groove_indices_arrays, _resample_chain_to_grid
from .v8_config import (
    _AFFINITY_ENDPOINT_DELTAS,
    _CANONICAL_CELL_TYPES,
    _CANONICAL_OUTPUT_TYPES,
    _CANONICAL_PRIOR_BIAS,
    _CELL_TO_IDX,
    _LOC_TO_IDX,
    _OUT_TYPE_TO_IDX,
    VALID_INTERACTION_MODES,
    VALID_TEACHER_NAMES,
    _normalize_cell_type,
)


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
