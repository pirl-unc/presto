"""Presto v6: Unified, zero-sidecar, pan-MHC-class, pan-species causal DAG.

Replaces the 57 accumulated sidecar modules and 100+ legacy flags in ``models/presto.py``
with exactly **six** causally isolated modules in a single-pass forward DAG emitting
Q0–Q5 simultaneously for every input observation:

  1. ``encoder``          — Shared ``SequenceEncoder`` across peptides, 4-domain MHC,
                            flanks, and any vertebrate effector receptor.
  2. ``groove_physics``   — **Q0** (strictly ``(peptide, groove1, groove2)`` ONLY):
                            continuous sequence-only ``GrooveGeometryModule`` + unified
                            202-slot IMGT cross-attention + unified 58-slot IMGT pocket
                            bilinear contact basis (with ``_GAP_ID=20`` Mode A/B/C short
                            cores) + coupled ``(k_off, k_on -> K_d, t_1/2, T_m)`` +
                            monotone Cheng–Prusoff binding assay calibration.
  3. ``processing_flux``  — **Q1** (``log J_avail``): unified flank & destructive
                            internal-cleavage Conv1d + non-saturating ``asinh`` APC state
                            + optional source expression/localization/structure context.
  4. ``loading_surface``  — **Q2 & Q3** (``log J_load`` & ``log N_surface`` / ``Pres``):
                            continuous 5-route ``MHCTraffickingModule`` over 4-domain MHC
                            + chaperone kinetic proofreading + steady-state surface
                            abundance ``log J_load + gamma * log t_1/2``.
  5. ``ms_observation``   — **Q4** (apparatus-conditioned MS recovery & detectability):
                            ``D(peptide, ms_assay)`` + ``k_off``-aware IP wash recovery
                            ``R`` -> ``ms_observation = Pres + ms_response``.
  6. ``effector_tcell``   — **Q5** (species- & receptor-agnostic docking + T-cell panels):
                            ``ReceptorDockingModule(mhc_4d, receptor_seq)`` + coreceptor-
                            independent bulge recognition + assay-causal T-cell tracks
                            (``pmhc_multimer`` strictly bypassing APC processing).

Design invariants:
  - Zero Class I / Class II binary branches or per-class length splits.
  - Zero mammalian species or coreceptor enums inside neural modules.
  - Zero runtime ``row.provenance`` parsing inside ``forward()``.
  - Allele-less rows (``proteometools_ms1``, ``soh2024_digestion``, ``MAPP``, bulk MS)
    cleanly execute the valid Q1/Q4 prefix without pMHC/T-cell computation.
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
    DELIVERY,
    EXPOSURE_STATES,
    SOURCE_LOCALIZATIONS,
    STATES,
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
    imgt_groove_slot_indices,
    imgt_pan_class_aa_ids,
    peptide_core_aa_ids,
)
from .mhc_trafficking import MHCTraffickingModule, TRAFFICKING_ROUTES
from .ms_assay import MSAssayLayer, PEP_BIOPHYS_DIM, peptide_biophys_25
from .receptor_docking import ReceptorDockingModule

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
_REPERTOIRE_EDITOR_GENES = frozenset({"ERAP1", "ERAP2", "TAPBPL", "TAPBPR"})
_LOC_TO_IDX = {loc: idx for idx, loc in enumerate(SOURCE_LOCALIZATIONS)}
_STATE_TO_IDX = {st: idx for idx, st in enumerate(STATES)}
_EXP_TO_IDX = {st: idx for idx, st in enumerate(EXPOSURE_STATES)}
_DELIV_TO_IDX = {d: idx for idx, d in enumerate(DELIVERY)}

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
DEFAULT_TCELL_FAMILIES: tuple[str, ...] = (
    "pmhc_multimer",
    "soluble_factor_release",
    "activation_or_proliferation",
    "cytotoxicity",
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
    pocket_slot_scheme: str = POCKET_SLOT_SCHEME_UNION58
    pocket_rank: int = 32
    pocket_hidden: int = 192
    apc_dim: int = 64
    flank_window: int = 8
    components: tuple[str, ...] = DEFAULT_APM_COMPONENTS
    cytokines: tuple[str, ...] = DEFAULT_CYTOKINES
    cell_types: tuple[str, ...] = DEFAULT_CELL_TYPES
    interventions: tuple[str, ...] = DEFAULT_INTERVENTIONS
    enzymes: tuple[str, ...] = DEFAULT_ENZYMES
    assay_tracks: tuple[AssayTrack, ...] = ()
    tcell_tracks: tuple[TCellTrack, ...] = ()


@dataclass
class CausalPrediction:
    """Simultaneous Q0–Q5 outputs produced by a single ``PrestoV6.forward`` pass."""

    observation_id: str
    # Q0: Intrinsic pMHC biophysics (None on allele-less rows)
    q0_biophysics: dict[str, Any] | None = None
    # Q1: Intracellular peptide availability flux log J_avail
    q1_peptide_availability: dict[str, Any] | None = None
    # Q2: MHC trafficking routes & chaperone loading rate log J_load
    q2_loading_trafficking: dict[str, Any] | None = None
    # Q3: Steady-state surface abundance log N_surface ("Pres")
    q3_surface_abundance: dict[str, Any] | None = None
    # Q4: Apparatus-conditioned MS detectability & observation logit (Pres + ms_response)
    q4_ms_observation: dict[str, Any] | None = None
    # Q5: Sequence-conditioned receptor docking & assay-causal T-cell panels
    q5_effector_and_tcell: dict[str, Any] | None = None
    # Canonical primary scalar for the observation's declared endpoint (convenience for loss/eval)
    primary_value: torch.Tensor | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


class _UnifiedPocketBasis(nn.Module):
    """ONE pan-class 9 × S IMGT pocket bilinear contact basis with `_GAP_ID=20` short cores.

    Replaces the 3 duplicated `DirectPocketBilinearHead` modules (`direct`, `elution`,
    `stability`) and 6 redundant allele-encoder sidecars with one shared factorized basis
    emitting coupled `(delta_g_contact, koff_contact)` per register.
    """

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
        # Vacant terminal pocket costs (Tax8 water-filled A-pocket < vacant F-pocket)
        self.empty_a_cost_raw = nn.Parameter(torch.tensor(-0.2))
        self.empty_f_cost_raw = nn.Parameter(torch.tensor(0.55))

        in_dim = 9 * self.n_mhc + 3
        self.linear_out = nn.Linear(in_dim, 2)  # [delta_g_contact, koff_contact]
        mlp_out = nn.Linear(d_hidden // 2, 2)
        nn.init.zeros_(self.linear_out.weight)
        nn.init.zeros_(self.linear_out.bias)
        nn.init.zeros_(mlp_out.weight)
        nn.init.zeros_(mlp_out.bias)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            mlp_out,
        )

    def _score_ids(
        self,
        core_ids: torch.Tensor,
        pocket_ids: torch.Tensor,
        pfr: torch.Tensor,
    ) -> torch.Tensor:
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

        s_idx = self._s_idx.expand(bsz, -1)
        v = self.mhc_v[s_idx, pocket_ids]
        mb = self.mhc_bias[s_idx, pocket_ids].sum(-1)
        e_mat = torch.bmm(u, v.transpose(1, 2)) * (1.0 / math.sqrt(self.d_rank))
        flat = torch.cat([e_mat.reshape(bsz, -1), pfr.to(dtype=u.dtype)], dim=-1)
        out = self.linear_out(flat) + self.mlp(flat)
        base = (pb + mb).unsqueeze(-1)
        return out + torch.cat([base, base * 0.5], dim=-1)

    def forward(
        self,
        core_ids: torch.Tensor,
        pan_groove_ids: torch.Tensor,
        pfr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(dg_contact, koff_contact)`` with `_GAP_ID` Mode A/B/C for L<9."""
        pocket_ids = pan_groove_ids.index_select(1, self.pocket_slot_idx)
        bsz, length = core_ids.shape
        if length < 9:
            mode_a, mode_b, mode_c = _short_core_gap_alignments(core_ids)
            all_9 = torch.cat([mode_a, mode_b, mode_c], dim=0)
            out_3 = self._score_ids(all_9, pocket_ids.repeat(3, 1), pfr.repeat(3, 1))
            dg_3, koff_3 = out_3.view(3, bsz, 2).unbind(-1)
            c_a = F.softplus(self.empty_a_cost_raw)
            c_f = F.softplus(self.empty_f_cost_raw)
            dg_pen = torch.stack([dg_3[0], dg_3[1] + c_a, dg_3[2] + c_f], dim=0)
            beta = 2.0
            weights = F.softmax(-beta * dg_pen, dim=0)
            dg = -torch.logsumexp(-beta * dg_pen, dim=0) / beta
            koff = (weights * koff_3).sum(dim=0)
            return dg, koff
        out = self._score_ids(core_ids, pocket_ids, pfr)
        return out[:, 0], out[:, 1]


class GroovePhysicsCore(nn.Module):
    """Module 2 (Q0): Strictly isolated intrinsic pMHC biophysics `(peptide, groove1, groove2)`."""

    def __init__(self, config: PrestoV6Config) -> None:
        super().__init__()
        d = int(config.d_model)
        self.d_model = d
        # Pure sequence-only continuous groove geometry (zero topology/class hint!)
        self.geometry = GrooveGeometryModule(
            d, use_topology_hint=False, hidden_dim=64, asymmetric_stretch_bulge=True
        )
        # 202-slot 3D-homologous IMGT groove coordinate embedding
        self.imgt_slot_emb = nn.Embedding(IMGT_VOCAB_SIZE, d)
        nn.init.normal_(self.imgt_slot_emb.weight, std=0.02)

        # Unified 2-layer peptide <-> IMGT-groove cross-attention + SwiGLU FFN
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

        # Openness-gated PFR projection (N-PFR gated by open_n, C-PFR gated by open_c)
        pfr_out = nn.Linear(d, d)
        nn.init.zeros_(pfr_out.weight)
        nn.init.zeros_(pfr_out.bias)
        self.pfr_proj = nn.Sequential(
            nn.LayerNorm(2 * d + 3),
            nn.Linear(2 * d + 3, d),
            nn.GELU(),
            pfr_out,
        )

        # Unified 58-slot IMGT pocket bilinear contact basis
        self.pocket_basis = _UnifiedPocketBasis(
            pocket_slot_scheme=config.pocket_slot_scheme,
            d_rank=config.pocket_rank,
            d_hidden=config.pocket_hidden,
            dropout=config.dropout,
        )

        # Coupled physical kinetic & thermodynamic readouts from unified register hidden state
        self.koff_head = nn.Linear(d, 1)  # log10(k_off [1/s])
        self.kon_head = nn.Linear(d, 1)  # log10(k_on [1/(M*s)])
        with torch.no_grad():
            self.koff_head.bias.fill_(-3.2)  # ~10^-3.2 s^-1 (~20 min t_1/2)
            self.kon_head.bias.fill_(4.8)  # ~10^4.8 M^-1 s^-1 -> K_d ~ 10 nM baseline
        self.tm_slope_raw = nn.Parameter(torch.tensor(2.0))
        self.tm_intercept = nn.Parameter(torch.tensor(48.0))
        self.td50_offset = nn.Parameter(torch.tensor(-2.0))
        self.pocket_dg_scale = nn.Parameter(torch.tensor(1.0))
        self.pocket_koff_scale = nn.Parameter(torch.tensor(0.5))

        # Monotone Cheng–Prusoff binding assay calibration across ALL binding endpoints & axes
        self.endpoint_bias = nn.ParameterDict(
            {ep: nn.Parameter(torch.zeros(())) for ep in DEFAULT_BINDING_ENDPOINTS}
        )
        self.endpoint_slope_raw = nn.ParameterDict(
            {ep: nn.Parameter(torch.tensor(0.5413)) for ep in DEFAULT_BINDING_ENDPOINTS}
        )
        self.qual_temp_raw = nn.Parameter(torch.tensor(0.5413))
        self.qual_cutoff = nn.Parameter(torch.tensor(2.7))  # ~500 nM log10 threshold
        self.method_axis_bias = nn.ParameterDict(
            {
                f"{axis}__{val}": nn.Parameter(torch.zeros(()))
                for axis, vals in ASSAY_AXES.items()
                for val in vals
                if val != "unknown"
            }
        )
        self.assay_tracks = tuple(config.assay_tracks)

    def _align_groove_tokens(
        self,
        g1_seq: str,
        g2_seq: str,
        g1_states: torch.Tensor,
        g2_states: torch.Tensor,
        mhc_hint: str | None,
    ) -> tuple[torch.Tensor, tuple[int, ...]]:
        # Use IMGT alignment for slot coordinates without any class-specific architecture branch
        mc = mhc_hint if mhc_hint in ("I", "II") else ("I" if len(g1_seq) >= 86 else "II")
        s1_idx, s2_idx = imgt_groove_slot_indices(g1_seq, g2_seq, mc)
        dev = g1_states.device
        idx1 = torch.tensor(s1_idx[: g1_states.size(0)], dtype=torch.long, device=dev)
        idx2 = torch.tensor(s2_idx[: g2_states.size(0)], dtype=torch.long, device=dev)
        g_tokens = torch.cat(
            [g1_states + self.imgt_slot_emb(idx1), g2_states + self.imgt_slot_emb(idx2)],
            dim=0,
        )
        pan_ids = imgt_pan_class_aa_ids(g1_seq, g2_seq, mc)
        return g_tokens, pan_ids

    def score_pair(
        self,
        peptide: str,
        g1_seq: str,
        g2_seq: str,
        enc_pooled: Mapping[str, torch.Tensor],
        enc_states: Mapping[str, torch.Tensor],
        *,
        mhc_hint: str | None = None,
    ) -> dict[str, Any]:
        """Score one `(peptide, groove1, groove2)` pair across all unified candidate registers."""
        dev = enc_pooled[peptide].device
        dt = enc_pooled[peptide].dtype
        g1_p = enc_pooled[g1_seq]
        g2_p = enc_pooled[g2_seq]
        geom = self.geometry.predict_allele_params(g1_p, g2_p)

        reg_cands = unified_candidates_v2_cached(peptide)
        n_reg = len(reg_cands)
        g_tokens, pan_ids_tuple = self._align_groove_tokens(
            g1_seq, g2_seq, enc_states[g1_seq], enc_states[g2_seq], mhc_hint
        )
        pep_st = enc_states[peptide]

        # Score registers grouped by core length (1-3 buckets max -> clean dense GEMMs)
        by_len: dict[int, list[int]] = {}
        for r_i, (_, core, _) in enumerate(reg_cands):
            by_len.setdefault(len(core), []).append(r_i)

        reg_hidden_parts: list[tuple[list[int], torch.Tensor]] = []
        reg_dg_parts: list[tuple[list[int], torch.Tensor]] = []
        reg_koff_pb_parts: list[tuple[list[int], torch.Tensor]] = []
        kv_base = g_tokens.unsqueeze(0)

        for core_len, idxs in by_len.items():
            sub_n = len(idxs)
            q_list = []
            pfr_n_list = []
            pfr_c_list = []
            pfr_num_list = []
            core_id_list = []
            for r_i in idxs:
                st, core, pfr_vals = reg_cands[r_i]
                q_list.append(pep_st[st : st + core_len])
                pfr_n_list.append(
                    pep_st[:st].mean(dim=0) if st > 0 else pep_st.new_zeros((self.d_model,))
                )
                end = st + core_len
                pfr_c_list.append(
                    pep_st[end:].mean(dim=0)
                    if end < len(peptide)
                    else pep_st.new_zeros((self.d_model,))
                )
                pfr_num_list.append(pfr_vals)
                core_id_list.append(peptide_core_aa_ids(core))

            q = torch.stack(q_list, dim=0)  # (sub_n, core_len, d)
            kv = kv_base.expand(sub_n, -1, -1)
            h1, _ = self.cross_attn_1(q, kv, kv, need_weights=False)
            h = self.cross_norm_1(q + h1)
            fn = self.ffn_norm(h)
            h = h + self.ffn_down(F.silu(self.ffn_gate(fn)) * self.ffn_up(fn))
            h2, _ = self.cross_attn_2(h, kv, kv, need_weights=False)
            h = self.cross_norm_2(h + h2)
            # Terminal + mean pooling (captures P1, P2, central bulge, and P_Omega uniformly)
            pooled_r = 0.5 * h.mean(dim=1) + 0.25 * h[:, 0] + 0.25 * h[:, -1]

            # Openness-gated PFR features: only active when the groove end is open!
            pfr_n = torch.stack(pfr_n_list, dim=0) * geom["open_n"]
            pfr_c = torch.stack(pfr_c_list, dim=0) * geom["open_c"]
            pfr_t = torch.tensor(pfr_num_list, device=dev, dtype=dt)
            pfr_gated = torch.stack(
                [pfr_t[:, 0] * geom["open_n"], pfr_t[:, 1] * geom["open_c"], pfr_t[:, 2]],
                dim=-1,
            )
            pooled_r = pooled_r + self.pfr_proj(torch.cat([pfr_n, pfr_c, pfr_gated], dim=-1))

            core_ids_t = torch.tensor(core_id_list, dtype=torch.long, device=dev)
            pan_t = torch.tensor([pan_ids_tuple] * sub_n, dtype=torch.long, device=dev)
            dg_pb, koff_pb = self.pocket_basis(core_ids_t, pan_t, pfr_gated)

            reg_hidden_parts.append((idxs, pooled_r))
            reg_dg_parts.append((idxs, dg_pb))
            reg_koff_pb_parts.append((idxs, koff_pb))

        reg_hidden = torch.empty((n_reg, self.d_model), device=dev, dtype=dt)
        dg_pb_all = torch.empty((n_reg,), device=dev, dtype=dt)
        koff_pb_all = torch.empty((n_reg,), device=dev, dtype=dt)
        for idxs, t in reg_hidden_parts:
            reg_hidden[torch.tensor(idxs, dtype=torch.long, device=dev)] = t
        for idxs, t in reg_dg_parts:
            dg_pb_all[torch.tensor(idxs, dtype=torch.long, device=dev)] = t
        for idxs, t in reg_koff_pb_parts:
            koff_pb_all[torch.tensor(idxs, dtype=torch.long, device=dev)] = t

        # Physical steric clash + asymmetric stretch/bulge geometry energy
        L = float(len(peptide))
        n_ext = torch.tensor([float(s) for s, _, _ in reg_cands], device=dev, dtype=dt)
        c_len = torch.tensor([float(len(c)) for _, c, _ in reg_cands], device=dev, dtype=dt)
        c_ext = (L - n_ext - c_len).clamp_min(0.0)
        dg_geom = self.geometry.register_energy_delta(geom, n_ext, c_ext, c_len)

        # Coupled physical kinetics: log10_kd = log10_koff - log10_kon + 9.0 (nM)
        log10_koff_r = (
            self.koff_head(reg_hidden).squeeze(-1)
            + self.pocket_koff_scale * koff_pb_all
            + 0.5 * dg_geom
        )
        log10_kon_r = self.kon_head(reg_hidden).squeeze(-1) - 0.5 * (
            self.pocket_dg_scale * dg_pb_all + dg_geom
        )
        log10_kd_r = (log10_koff_r - log10_kon_r) + 9.0

        # Thermodynamic register pooling with exact macroscopic kinetic identity:
        # parallel registers increase macroscopic k_on while k_off is the occupancy-weighted
        # dissociation rate -> log10_kd = log10_koff - log10_kon + 9.0 holds identically!
        beta = geom["reg_beta_scale"]
        reg_weights = F.softmax(-beta * log10_kd_r, dim=0)
        log10_kd = -torch.logsumexp(-beta * log10_kd_r, dim=0) / beta
        log10_koff = (reg_weights * log10_koff_r).sum()
        log10_kon = log10_koff - log10_kd + 9.0
        log10_hl = _LN2_OVER_60_LOG10 - log10_koff
        tm = self.tm_intercept + F.softplus(self.tm_slope_raw) * log10_hl
        td50 = tm + self.td50_offset
        pooled_hidden = (reg_weights.unsqueeze(-1) * reg_hidden).sum(dim=0)

        # Simultaneous monotone Cheng–Prusoff binding assay outputs
        binding_assays: dict[str, torch.Tensor] = {}
        for ep in DEFAULT_BINDING_ENDPOINTS:
            if ep == "qualitative_binding":
                binding_assays[ep] = F.softplus(self.qual_temp_raw) * (self.qual_cutoff - log10_kd)
            else:
                slope = F.softplus(self.endpoint_slope_raw[ep])
                binding_assays[ep] = slope * log10_kd + self.endpoint_bias[ep]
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

        return {
            "log10_kd": log10_kd,
            "log10_koff": log10_koff,
            "log10_kon": log10_kon,
            "log10_half_life": log10_hl,
            "tm": tm,
            "td50": td50,
            "binding_assays": binding_assays,
            "groove_geometry": {k: v for k, v in geom.items()},
            "register_weights": reg_weights,
            "register_candidates": reg_cands,
            "pooled_hidden": pooled_hidden,
        }


class UnifiedProcessingAndFlux(nn.Module):
    """Module 3 (Q1): Unified flank/internal-cleavage Conv1d + non-saturating `asinh` APC state."""

    def __init__(self, config: PrestoV6Config) -> None:
        super().__init__()
        self.flank_window = int(config.flank_window)
        self.apc_dim = int(config.apc_dim)
        self.components = tuple(config.components)
        self.comp_to_idx = {c: i for i, c in enumerate(self.components)}
        self.cytokines = tuple(config.cytokines)
        self.cyto_to_idx = {c: i for i, c in enumerate(self.cytokines)}
        self.cell_types = tuple(config.cell_types)
        self.cell_to_idx = {c: i for i, c in enumerate(self.cell_types)}
        self.interventions = tuple(config.interventions)
        self.int_to_idx = {c: i for i, c in enumerate(self.interventions)}
        self.enzymes = tuple(config.enzymes)
        self.enz_to_idx = {c: i for i, c in enumerate(self.enzymes)}

        # Flank + internal cleavage Conv1d over AA tokens (20 AAs + 1 PAD/absent)
        self.aa_emb = nn.Embedding(21, 24, padding_idx=20)
        self.cleavage_conv = nn.Sequential(
            nn.Conv1d(24, 48, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(48, 48, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.enzyme_emb = nn.Embedding(len(self.enzymes) + 1, 16)
        self.n_cut_head = nn.Linear(48 + 16 + 1, 1)
        self.c_cut_head = nn.Linear(48 + 16 + 1, 1)
        self.internal_cut_head = nn.Linear(48 + 16, 1)
        self.destructive_weight_raw = nn.Parameter(torch.tensor(-0.5))

        # Compact non-saturating `asinh` APC state encoder (EXACT 0.0 at WT reference!)
        # Layout: [comp_state_delta (N_c), comp_tpm (N_c), cyto_state (N_cy), cell_oh (N_ct),
        #          int_oh (N_int), pathways_delta (5)]
        apc_in = (
            2 * len(self.components)
            + len(self.cytokines)
            + len(self.cell_types)
            + len(self.interventions)
            + len(_PATHWAY_NAMES)
        )
        self.apc_proj = nn.Linear(apc_in, self.apc_dim, bias=False)
        self.apc_mlp = nn.Sequential(
            nn.Linear(self.apc_dim, self.apc_dim, bias=False),
            nn.GELU(),
            nn.Linear(self.apc_dim, self.apc_dim, bias=False),
        )
        self.apc_supply_head = nn.Linear(self.apc_dim + config.d_model, 1, bias=False)
        nn.init.zeros_(self.apc_supply_head.weight)

        # Optional source-protein context (expr, localization, structural accessibility)
        # Bias-free -> exact 0.0 when absent!
        self.source_expr_w = nn.Parameter(torch.zeros(()))
        self.source_loc_emb = nn.Embedding(len(SOURCE_LOCALIZATIONS) + 1, 1, padding_idx=0)
        nn.init.zeros_(self.source_loc_emb.weight)

    def encode_apc_state(
        self, row: Observation, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(apc_state_vec [apc_dim], pathway_gates [5])`` with exact 0.0 at WT."""
        ctx = row.context
        n_c = len(self.components)
        comp_state = torch.zeros(n_c, device=device, dtype=dtype)
        comp_tpm = torch.zeros(n_c, device=device, dtype=dtype)
        merged_comp = {**dict(ctx.components), **dict(ctx.component_overrides)}
        for name, comp in merged_comp.items():
            idx = self.comp_to_idx.get(name)
            if idx is None:
                continue
            if comp.state == "lost":
                comp_state[idx] = -1.0
            elif comp.state == "reduced":
                comp_state[idx] = -0.5
            elif comp.state == "intact":
                comp_state[idx] = 0.0
            if comp.activity is not None and math.isfinite(float(comp.activity)):
                val = float(comp.activity)
                comp_tpm[idx] = math.log1p(max(0.0, val)) if comp.unit == "tpm" else val

        cyto_vec = torch.zeros(len(self.cytokines), device=device, dtype=dtype)
        merged_cyto = {**dict(ctx.cytokines), **dict(ctx.cytokine_overrides)}
        for name, exp in merged_cyto.items():
            idx = self.cyto_to_idx.get(name)
            if idx is not None and exp.state == "present":
                cyto_vec[idx] = 1.0

        cell_vec = torch.zeros(len(self.cell_types), device=device, dtype=dtype)
        ct = ctx.cell_type_override or ctx.cell_type
        if ct in self.cell_to_idx:
            cell_vec[self.cell_to_idx[ct]] = 1.0

        int_vec = torch.zeros(len(self.interventions), device=device, dtype=dtype)
        merged_int = {**dict(ctx.interventions), **dict(ctx.intervention_overrides)}
        for name, exp in merged_int.items():
            idx = self.int_to_idx.get(name)
            if idx is not None and exp.state == "present":
                int_vec[idx] = 1.0

        pw_gates = torch.ones(len(_PATHWAY_NAMES), device=device, dtype=dtype)
        pw_delta = torch.zeros(len(_PATHWAY_NAMES), device=device, dtype=dtype)
        merged_pw = {**dict(ctx.processing_pathways), **dict(ctx.pathway_overrides)}
        for i, pname in enumerate(_PATHWAY_NAMES):
            a = merged_pw.get(pname)
            if a is not None and a.state == "absent":
                pw_gates[i] = 0.0
                pw_delta[i] = -1.0

        raw = torch.cat([comp_state, comp_tpm, cyto_vec, cell_vec, int_vec, pw_delta], dim=0)
        # Odd non-saturating `asinh`: asinh(0) == 0 exact WT invariance, never kills gradients!
        h = torch.asinh(self.apc_proj(raw))
        apc_vec = h + torch.asinh(self.apc_mlp(h))
        return apc_vec, pw_gates

    def forward(
        self,
        row: Observation,
        pep_pooled: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute ``log J_avail`` (cleavage - internal cut + APC + source) & ``apc_state``."""
        dev, dt = pep_pooled.device, pep_pooled.dtype
        apc_vec, pw_gates = self.encode_apc_state(row, dev, dt)

        # Exogenous synthetic peptide / preformed pMHC bypasses intracellular processing!
        if row.context.delivery in ("peptide", "preformed_pmhc"):
            zero = pep_pooled.new_zeros(())
            return {
                "log_j_avail": zero,
                "productive_cleavage": zero,
                "destructive_internal": zero,
                "apc_state": apc_vec,
                "pathway_gates": pw_gates,
            }

        w = self.flank_window
        sn = (row.context.source_n or "")[-w:]
        sc = (row.context.source_c or "")[:w]
        pep = row.peptide
        # Assemble fixed-pad flank + peptide + flank token stream
        n_pad = w - len(sn)
        toks = np.full(w + len(pep) + w, 20, dtype=np.int64)
        if sn:
            b = np.frombuffer(sn.encode("ascii"), dtype=np.uint8)
            toks[n_pad:w] = _FLANK_AA_LUT[b]
        pb = np.frombuffer(pep.encode("ascii"), dtype=np.uint8)
        toks[w : w + len(pep)] = _FLANK_AA_LUT[pb]
        if sc:
            b = np.frombuffer(sc.encode("ascii"), dtype=np.uint8)
            toks[w + len(pep) : w + len(pep) + len(sc)] = _FLANK_AA_LUT[b]

        tok_t = torch.from_numpy(toks).to(device=dev).unsqueeze(0)  # (1, 2w+L)
        emb = self.aa_emb(tok_t).transpose(1, 2)  # (1, 24, 2w+L)
        conv = self.cleavage_conv(emb).squeeze(0).transpose(0, 1)  # (2w+L, 48)

        enz_name = str(row.context.enzyme or "none").lower()
        enz_idx = self.enz_to_idx.get(enz_name, len(self.enzymes))
        enz_e = self.enzyme_emb(torch.tensor(enz_idx, dtype=torch.long, device=dev))

        nt_flag = pep_pooled.new_tensor([1.0 if row.context.n_terminus else 0.0])
        ct_flag = pep_pooled.new_tensor([1.0 if row.context.c_terminus else 0.0])
        # Productive terminal cleavage at N-boundary (index w) and C-boundary (index w+L-1)
        n_cut = self.n_cut_head(torch.cat([conv[w], enz_e, nt_flag])).squeeze(-1)
        c_cut = self.c_cut_head(torch.cat([conv[w + len(pep) - 1], enz_e, ct_flag])).squeeze(-1)
        productive = n_cut + c_cut

        # Destructive internal cleavage inside the peptide (indices w+1 .. w+L-2)
        if len(pep) > 2:
            inner = conv[w + 1 : w + len(pep) - 1]
            enz_rep = enz_e.unsqueeze(0).expand(inner.size(0), -1)
            inner_logits = self.internal_cut_head(torch.cat([inner, enz_rep], dim=-1)).squeeze(-1)
            destructive = F.softplus(torch.logsumexp(inner_logits, dim=0) - math.log(inner.size(0)))
        else:
            destructive = pep_pooled.new_zeros(())

        # APC sequence-conditioned supply modulation (zero when apc_vec == 0!)
        apc_gate = (apc_vec.abs().sum() > 0).to(dtype=dt)
        apc_supply = apc_gate * self.apc_supply_head(torch.cat([apc_vec, pep_pooled])).squeeze(-1)

        # Optional proteome-backed source context (exact 0.0 when absent)
        src_term = pep_pooled.new_zeros(())
        if row.context.source_expression is not None and math.isfinite(
            float(row.context.source_expression)
        ):
            val = float(row.context.source_expression)
            expr_f = (
                math.log1p(max(0.0, val)) if row.context.source_expression_unit == "tpm" else val
            )
            src_term = src_term + self.source_expr_w * expr_f
        if row.context.source_localization in _LOC_TO_IDX:
            loc_i = _LOC_TO_IDX[row.context.source_localization] + 1
            src_term = src_term + self.source_loc_emb(
                torch.tensor(loc_i, dtype=torch.long, device=dev)
            ).squeeze(-1)

        log_j_avail = (
            productive
            - F.softplus(self.destructive_weight_raw) * destructive
            + apc_supply
            + src_term
        )
        return {
            "log_j_avail": log_j_avail,
            "productive_cleavage": productive,
            "destructive_internal": destructive,
            "apc_state": apc_vec,
            "pathway_gates": pw_gates,
        }


class UnifiedLoadingAndSurface(nn.Module):
    """Module 4 (Q2 & Q3): Continuous 5-route trafficking, chaperone editing & `log N_surface`."""

    def __init__(self, config: PrestoV6Config) -> None:
        super().__init__()
        d = int(config.d_model)
        self.trafficking = MHCTraffickingModule(d, d_context=config.apc_dim, hidden_dim=64)
        # Route-specific availability transfer weights (5 routes)
        self.route_avail_scale = nn.Parameter(torch.ones(len(TRAFFICKING_ROUTES)))
        # Chaperone kinetic proofreading (edits on both -log10_kd and log10_half_life)
        self.chaperone_edit_head = nn.Linear(config.apc_dim + d, 2, bias=False)
        nn.init.zeros_(self.chaperone_edit_head.weight)
        # Steady-state physical balance: log N_surface = log J_load + gamma_tau * log10_half_life
        self.aff_scale_raw = nn.Parameter(torch.tensor(0.5413))
        self.aff_center = nn.Parameter(torch.tensor(2.6))  # ~400 nM
        self.tau_scale_raw = nn.Parameter(torch.tensor(-0.5))  # positive surface persistence weight
        abund_out = nn.Linear(64, 1)
        nn.init.zeros_(abund_out.weight)
        nn.init.zeros_(abund_out.bias)
        self.mhc_abundance_head = nn.Sequential(
            nn.LayerNorm(2 * d),
            nn.Linear(2 * d, 64),
            nn.GELU(),
            abund_out,
        )
        self.pres_bias = nn.Parameter(torch.tensor(-2.0))

    def forward(
        self,
        q0: Mapping[str, Any],
        q1: Mapping[str, torch.Tensor],
        enc_g1: torch.Tensor,
        enc_g2: torch.Tensor,
        enc_s1: torch.Tensor | None,
        enc_s2: torch.Tensor | None,
    ) -> dict[str, Any]:
        """Compute Q2 (`log J_load`, trafficking routes) and Q3 (`log N_surface` / `Pres`)."""
        apc_vec = q1["apc_state"]
        pw_gates = q1["pathway_gates"]
        traff = self.trafficking(
            enc_g1.unsqueeze(0),
            enc_g2.unsqueeze(0),
            enc_s1.unsqueeze(0) if enc_s1 is not None else None,
            enc_s2.unsqueeze(0) if enc_s2 is not None else None,
            pathway_gates=pw_gates.unsqueeze(0),
            context_vec=apc_vec.unsqueeze(0),
        )
        route_w = traff["weights"].squeeze(0)  # (5,)
        route_gain = (route_w * F.softplus(self.route_avail_scale)).sum()

        # Affinity + kinetic proofreading (TAPBP / TAPBPR / HLA-DM / HLA-DO)
        aff_drive = F.softplus(self.aff_scale_raw) * (self.aff_center - q0["log10_kd"])
        edit_alpha = torch.asinh(
            self.chaperone_edit_head(torch.cat([apc_vec, q0["pooled_hidden"]]))
        )
        chaperone_edit = edit_alpha[0] * aff_drive + edit_alpha[1] * q0["log10_half_life"]
        mhc_abund = self.mhc_abundance_head(torch.cat([enc_g1, enc_g2])).squeeze(-1)

        log_j_load = route_gain * q1["log_j_avail"] + aff_drive + chaperone_edit + mhc_abund
        log_n_surface = (
            self.pres_bias + log_j_load + F.softplus(self.tau_scale_raw) * q0["log10_half_life"]
        )
        return {
            "trafficking_routes": {r: traff["by_route"][r].squeeze(0) for r in TRAFFICKING_ROUTES},
            "route_weights": route_w,
            "log_j_load": log_j_load,
            "log_n_surface": log_n_surface,
            "elution_presentation": log_n_surface,
        }


class UnifiedMSObservationHead(nn.Module):
    """Module 5 (Q4): Peptide LC-MS detectability + `k_off` IP recovery -> `MS_Obs`."""

    def __init__(self, config: PrestoV6Config) -> None:
        super().__init__()
        self.ms_assay = MSAssayLayer()
        det_out = nn.Linear(64, 1)
        nn.init.zeros_(det_out.weight)
        nn.init.zeros_(det_out.bias)
        self.pep_detect_head = nn.Sequential(
            nn.LayerNorm(config.d_model + PEP_BIOPHYS_DIM),
            nn.Linear(config.d_model + PEP_BIOPHYS_DIM, 64),
            nn.GELU(),
            det_out,
        )
        self.ip_koff_recovery_raw = nn.Parameter(torch.tensor(-2.0))

    def forward(
        self,
        row: Observation,
        pep_pooled: torch.Tensor,
        *,
        log_n_surface: torch.Tensor | None = None,
        log10_half_life: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Compute `ms_response` (detectability + protocol + IP recovery) & `ms_observation`."""
        dev, dt = pep_pooled.device, pep_pooled.dtype
        bio25 = torch.tensor(peptide_biophys_25(row.peptide), device=dev, dtype=dt)
        detect_base = self.pep_detect_head(torch.cat([pep_pooled, bio25])).squeeze(-1)
        assay_delta = self.ms_assay(row.peptide, row.context.ms_assay, device=dev, dtype=dt)
        ip_rec = (
            F.softplus(self.ip_koff_recovery_raw) * log10_half_life
            if log10_half_life is not None
            else pep_pooled.new_zeros(())
        )
        ms_resp = detect_base + assay_delta + ip_rec
        ms_obs = (log_n_surface + ms_resp) if log_n_surface is not None else ms_resp
        return {
            "ms_detectability": detect_base + assay_delta,
            "ms_response": ms_resp,
            "ms_observation": ms_obs,
        }


class UnifiedEffectorAndTCellHead(nn.Module):
    """Module 6 (Q5): Sequence-conditioned receptor docking + assay-causal T-cell panels."""

    def __init__(self, config: PrestoV6Config) -> None:
        super().__init__()
        d = int(config.d_model)
        self.docking = ReceptorDockingModule(d, d_dock=64)
        # Peptide-intrinsic TCR-facing surface recognition (openness-conditioned, zero class table)
        self.tcr_recog_head = nn.Sequential(
            nn.LayerNorm(2 * d + 2),
            nn.Linear(2 * d + 2, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        # Assay-causal combination weights:
        #   - pmhc_multimer: strictly Q0 (Kd, t_1/2) + TCR_recog (ZERO APC processing!)
        #   - functional_endog: Q3 (Pres) + TCR_recog
        #   - functional_exog: Q0 (Kd, t_1/2) + TCR_recog
        self.mm_aff_w = nn.Parameter(torch.tensor(0.5))
        self.mm_stab_w = nn.Parameter(torch.tensor(0.3))
        self.mm_bias = nn.Parameter(torch.tensor(0.0))
        self.func_pres_w = nn.Parameter(torch.tensor(0.6))
        self.func_exog_aff_w = nn.Parameter(torch.tensor(0.5))
        self.func_bias = nn.Parameter(torch.tensor(0.0))
        self.track_offsets = nn.ParameterDict(
            {fam: nn.Parameter(torch.zeros(())) for fam in DEFAULT_TCELL_FAMILIES}
        )
        self.ordinal_head = nn.Linear(d + 2, 3)  # low / intermediate / high

    def forward(
        self,
        q0: Mapping[str, Any],
        q3_pres: torch.Tensor,
        pep_pooled: torch.Tensor,
        enc_g1: torch.Tensor,
        enc_g2: torch.Tensor,
        enc_s1: torch.Tensor | None,
        enc_s2: torch.Tensor | None,
        receptor_encs: Sequence[tuple[str, torch.Tensor | None, torch.Tensor | None]],
    ) -> dict[str, Any]:
        """Compute simultaneous sequence-conditioned receptor docking & all T-cell assay tracks."""
        geom = q0["groove_geometry"]
        open_pair = torch.stack([geom["open_n"], geom["open_c"]])
        tcr_recog = self.tcr_recog_head(
            torch.cat([q0["pooled_hidden"], pep_pooled, open_pair])
        ).squeeze(-1)

        # Strictly APC-processing-free pMHC multimer binding logit
        aff_sig = 2.6 - q0["log10_kd"]
        mm_logit = (
            tcr_recog
            + F.softplus(self.mm_aff_w) * aff_sig
            + F.softplus(self.mm_stab_w) * q0["log10_half_life"]
            + self.mm_bias
        )
        func_exog = tcr_recog + F.softplus(self.func_exog_aff_w) * aff_sig + self.func_bias
        func_endog = tcr_recog + F.softplus(self.func_pres_w) * q3_pres + self.func_bias

        tcell_values = {
            "pmhc_multimer": mm_logit + self.track_offsets["pmhc_multimer"],
            "soluble_factor_release": func_endog + self.track_offsets["soluble_factor_release"],
            "activation_or_proliferation": (
                func_endog + self.track_offsets["activation_or_proliferation"]
            ),
            "cytotoxicity": func_endog + self.track_offsets["cytotoxicity"],
            "functional_exogenous": func_exog,
            "functional_endogenous": func_endog,
        }
        ordinal_logits = self.ordinal_head(
            torch.cat([q0["pooled_hidden"], mm_logit.unsqueeze(0), func_endog.unsqueeze(0)])
        )

        dock_out: dict[str, dict[str, torch.Tensor]] = {}
        for r_name, r1_e, r2_e in receptor_encs:
            dk = self.docking(
                enc_g1.unsqueeze(0),
                enc_g2.unsqueeze(0),
                enc_s1.unsqueeze(0) if enc_s1 is not None else None,
                enc_s2.unsqueeze(0) if enc_s2 is not None else None,
                r1_e.unsqueeze(0) if r1_e is not None else None,
                r2_e.unsqueeze(0) if r2_e is not None else None,
            )
            dock_out[r_name] = {k: v.squeeze(0) for k, v in dk.items()}

        return {
            "receptor_docking": dock_out,
            "tcell_recognition": tcr_recog,
            "tcell_multimer_binding": mm_logit,
            "tcell_functional_exogenous": func_exog,
            "tcell_functional_endogenous": func_endog,
            "tcell_values": tcell_values,
            "ordinal_intensity_logits": ordinal_logits,
        }


class PrestoV6(nn.Module):
    """Unified, zero-sidecar 6-module pan-MHC-class, pan-species causal DAG."""

    def __init__(self, config: PrestoV6Config | None = None) -> None:
        super().__init__()
        self.config = config or PrestoV6Config()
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
        """Deduplicated length-bucketed encoding across all sequences in a batch."""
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

    def forward(
        self,
        rows: Sequence[Observation],
        *,
        receptors: Sequence[str | ReceptorInput] = STANDARD_RECEPTOR_BUNDLE,
        compute_receptors: bool = True,
    ) -> list[CausalPrediction]:
        """Single-pass causal DAG emitting Q0–Q5 simultaneously for every input observation."""
        if not rows:
            return []
        resolved_recs = [resolve_receptor(r) for r in receptors] if compute_receptors else []

        # Collect every unique protein sequence in one deduplicated encoder pass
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
        receptor_encs = [
            (
                rec.name,
                enc_pooled[rec.chain1] if rec.chain1 else None,
                enc_pooled[rec.chain2] if rec.chain2 else None,
            )
            for rec in resolved_recs
        ]

        out: list[CausalPrediction] = []
        for row in rows:
            pep_p = enc_pooled[row.peptide]
            # Q1: Intracellular peptide generation & availability flux (runs even without MHC!)
            q1 = self.processing_flux(row, pep_p)

            # Allele-less rows (proteometools_ms1, soh2024_digestion, MAPP, bulk proteomics)
            if not row.mhc:
                q4_only = self.ms_observation(row, pep_p)
                if row.endpoint in ("digest_observation", "proteasome_observation"):
                    primary = q1["log_j_avail"] + (
                        q4_only["ms_response"] if row.endpoint == "proteasome_observation" else 0.0
                    )
                elif row.endpoint in ("bulk_observation", "elution_processing_observation"):
                    primary = q1["log_j_avail"] + q4_only["ms_response"]
                else:
                    primary = q4_only["ms_observation"]
                out.append(
                    CausalPrediction(
                        observation_id=row.observation_id,
                        q0_biophysics=None,
                        q1_peptide_availability=q1,
                        q2_loading_trafficking=None,
                        q3_surface_abundance=None,
                        q4_ms_observation=q4_only,
                        q5_effector_and_tcell=None,
                        primary_value=primary,
                    )
                )
                continue

            # Q0 + Q2 + Q3 + Q5 across 1 (mono-allelic) or >1 (MIL bag) MHC candidates
            cand_q0: list[dict[str, Any]] = []
            cand_q23: list[dict[str, Any]] = []
            cand_q5: list[dict[str, Any]] = []
            for m in row.mhc:
                q0_m = self.groove_physics.score_pair(
                    row.peptide,
                    m.groove1,
                    m.groove2,
                    enc_pooled,
                    enc_states,
                    mhc_hint=m.mhc_class,
                )
                s1_e = enc_pooled[m.stalk1] if m.stalk1 else None
                s2_e = enc_pooled[m.stalk2] if m.stalk2 else None
                q23_m = self.loading_surface(
                    q0_m, q1, enc_pooled[m.groove1], enc_pooled[m.groove2], s1_e, s2_e
                )
                q5_m = self.effector_tcell(
                    q0_m,
                    q23_m["log_n_surface"],
                    pep_p,
                    enc_pooled[m.groove1],
                    enc_pooled[m.groove2],
                    s1_e,
                    s2_e,
                    receptor_encs,
                )
                cand_q0.append(q0_m)
                cand_q23.append(q23_m)
                cand_q5.append(q5_m)

            # Multi-allele MIL bag aggregation (logsumexp in surface-abundance space = noisy-OR)
            q0: dict[str, Any]
            q23: dict[str, Any]
            q5: dict[str, Any]
            if len(cand_q0) == 1:
                q0 = cand_q0[0]
                q23 = cand_q23[0]
                q5 = cand_q5[0]
            else:
                pres_stack = torch.stack([c["log_n_surface"] for c in cand_q23])
                bag_w = F.softmax(pres_stack, dim=0)
                best_i = int(torch.argmax(pres_stack).item())
                q0 = {
                    **cand_q0[best_i],
                    "per_mhc": cand_q0,
                }
                q23 = {
                    **cand_q23[best_i],
                    "log_n_surface": torch.logsumexp(pres_stack, dim=0)
                    - math.log(float(len(cand_q23))),
                    "elution_presentation": torch.logsumexp(pres_stack, dim=0)
                    - math.log(float(len(cand_q23))),
                    "bag_weights": bag_w,
                    "per_mhc": cand_q23,
                }
                q5 = {
                    **cand_q5[best_i],
                    "per_mhc": cand_q5,
                }

            # Q4: Apparatus-conditioned MS observation (Pres + ms_response)
            q4 = self.ms_observation(
                row,
                pep_p,
                log_n_surface=q23["log_n_surface"],
                log10_half_life=q0["log10_half_life"],
            )

            # Resolve primary scalar for the row's declared training/eval endpoint
            ep = row.endpoint
            if ep in ("elution_observation", "untyped_mhc_ms_observation"):
                primary = q4["ms_observation"]
            elif ep == "ms_response":
                primary = q4["ms_detectability"]
            elif ep in ("ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50", "qualitative_binding"):
                primary = q0["binding_assays"][ep]
            elif ep == "half_life":
                primary = q0["log10_half_life"]
            elif ep == "koff":
                primary = q0["log10_koff"]
            elif ep == "kon":
                primary = q0["log10_kon"]
            elif ep == "tm":
                primary = q0["tm"]
            elif ep == "td50":
                primary = q0["td50"]
            elif ep == "tcell_response":
                fam = (
                    row.tcell_track.family
                    if row.tcell_track is not None
                    else "soluble_factor_release"
                )
                primary = q5["tcell_values"].get(fam, q5["tcell_functional_endogenous"])
            else:
                primary = q4["ms_observation"]

            out.append(
                CausalPrediction(
                    observation_id=row.observation_id,
                    q0_biophysics=q0,
                    q1_peptide_availability=q1,
                    q2_loading_trafficking={
                        "trafficking_routes": q23["trafficking_routes"],
                        "route_weights": q23["route_weights"],
                        "log_j_load": q23["log_j_load"],
                    },
                    q3_surface_abundance={
                        "log_n_surface": q23["log_n_surface"],
                        "elution_presentation": q23["elution_presentation"],
                    },
                    q4_ms_observation=q4,
                    q5_effector_and_tcell=q5,
                    primary_value=primary,
                )
            )
        return out
