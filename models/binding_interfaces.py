"""Frontier binding-interface modules for Presto V9 Wave 4 (#232, #233, #234).

Provides clean, 100% vectorized, zero-allele-loop, ``torch.compile``-friendly building blocks
and complete binding heads for our controlled head-to-head comparison (``G0``-``G4``):

  - **Shared frontier building blocks:**
    - 1D Rotary Positional Embeddings (``apply_rope_1d``, ``RoPESelfAttentionBlock``)
    - Openness-gated bounded dual-terminus peptide features (``DualTerminusEncoder``)
    - Global-to-local ``(z_pep_global, z_mhc_global)`` AdaLN conditioning (``GlobalSummaryAdaLN``)
    - Canonical IMGT MHC groove 3D/structural coordinates (``build_imgt_groove_coords``)
    - Residue-level PFR <-> MHC groove-rim cross-attention (``PFRGrooveRimAttention``)
    - Bidirectional Peptide <-> MHC induced-fit block (``BidirectionalInducedFitBlock``)
  - **Design A (``G3``, Recommended Frontier — ``PairformerMonotoneDPBindingHead``):**
    Iterative residue-level Pairformer maintaining single tracks ``(h_p [P,L,d], h_m [P,K,d])``
    and an explicit 2D pair track ``Z [P,L,K,d_pair]`` with diagonal/axial 2D updates,
    12-role intermediate feedback, exact log-space Forward-Backward Monotone Alignment DP
    (emitting exact Boltzmann free energy ``log Z``, exact per-residue marginals ``gamma(i, role)``
    over ``{N_PFR, P1..P9, Bulge, C_PFR}``, TCR-facing bulge routing, and compatible ``reg_info``),
    plus explicit 2D ``L x K`` contact logits for optional PDB ``Cβ-Cβ < 8 Å`` supervision.
  - **Design C (``G4`` — ``PairformerSinkhornBindingHead``):**
    Same Pairformer stack + explicit 2D pair track ``Z``, decoding binding via unconstrained
    log-space Sinkhorn doubly-stochastic alignment (no 12-state DP automaton).
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from .execution_policy import FixedBucketPadder, resolve_binding_compute_policy
from .register_layout import RegisterLayout

# 12 interpretable structural roles exposed in predict_panel() and binding_register
BINDING_ROLE_NAMES: tuple[str, ...] = (
    "N_PFR",
    "P1",
    "P2",
    "P3",
    "P4",
    "P5",
    "P6",
    "P7",
    "P8",
    "P9",
    "Bulge",
    "C_PFR",
)

# 13 internal monotone automaton states: splits Bulge into Bulge_45 (state 5) and Bulge_56 (state 7)
# so every path is strictly left-to-right monotone while collapsing cleanly to the 12 public roles.
_DP_NUM_STATES: int = 13
_DP_STATE_TO_ROLE: tuple[int, ...] = (
    0,  # 0: N_PFR -> 0 (N_PFR)
    1,  # 1: P1 -> 1 (P1)
    2,  # 2: P2 -> 2 (P2)
    3,  # 3: P3 -> 3 (P3)
    4,  # 4: P4 -> 4 (P4)
    10,  # 5: Bulge_45 -> 10 (Bulge)
    5,  # 6: P5 -> 5 (P5)
    10,  # 7: Bulge_56 -> 10 (Bulge)
    6,  # 8: P6 -> 6 (P6)
    7,  # 9: P7 -> 7 (P7)
    8,  # 10: P8 -> 8 (P8)
    9,  # 11: P9 -> 9 (P9)
    11,  # 12: C_PFR -> 11 (C_PFR)
)


_ROPE_COS_SIN_CACHE: dict[tuple[int, str, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
_ARANGE_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}


def get_cached_arange(
    length: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return a cached contiguous ``0..length-1`` tensor safe for both inference and training.

    Cache entries are created outside ``torch.inference_mode`` so tensors first allocated during
    evaluation can still be saved for backward in trainable layers.
    """
    n = max(0, int(length))
    key = (str(device), dtype)
    cached = _ARANGE_CACHE.get(key)
    if (
        cached is not None
        and cached.device == device
        and cached.dtype == dtype
        and cached.size(0) >= n
    ):
        return cached[:n]
    cap = max(256, n)
    if cached is not None and cached.size(0) > 0:
        cap = max(cap, int(cached.size(0)) * 2)
    with torch.inference_mode(False):
        t = torch.arange(cap, device=device, dtype=dtype)
    if len(_ARANGE_CACHE) < 64:
        _ARANGE_CACHE[key] = t
    return t[:n]


def _get_rope_cos_sin(
    l_len: int,
    half: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached ``(cos, sin)`` tables of shape ``[1, 1, l_len, half]``."""
    key = (int(half), str(device), dtype)
    cached = _ROPE_COS_SIN_CACHE.get(key)
    if (
        cached is not None
        and cached[0].device == device
        and cached[0].dtype == dtype
        and cached[0].size(2) >= l_len
    ):
        return cached[0][:, :, :l_len, :], cached[1][:, :, :l_len, :]
    cap = max(256, int(l_len))
    if cached is not None and cached[0].size(2) > 0:
        cap = max(cap, int(cached[0].size(2)) * 2)
    with torch.inference_mode(False):
        inv_freq = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=device, dtype=torch.float32)
            / float(half)
        )
        pos = torch.arange(cap, device=device, dtype=torch.float32)
        angles = pos.unsqueeze(1) * inv_freq.unsqueeze(0)  # (cap, half)
        cos_tbl = angles.cos().to(dtype=dtype).view(1, 1, cap, half)
        sin_tbl = angles.sin().to(dtype=dtype).view(1, 1, cap, half)
    if len(_ROPE_COS_SIN_CACHE) < 64:
        _ROPE_COS_SIN_CACHE[key] = (cos_tbl, sin_tbl)
    return cos_tbl[:, :, :l_len, :], sin_tbl[:, :, :l_len, :]


def apply_rope_1d(x: torch.Tensor) -> torch.Tensor:
    """Apply shift-equivariant 1D rotary positional embedding to ``x [B, H, L, dh]``."""
    l_len = x.size(-2)
    dh = x.size(-1)
    half = dh // 2
    if half == 0:
        return x
    cos, sin = _get_rope_cos_sin(l_len, half, device=x.device, dtype=x.dtype)
    x_even = x[..., : 2 * half : 2]
    x_odd = x[..., 1 : 2 * half : 2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    rot = torch.stack((out_even, out_odd), dim=-1).flatten(-2)
    if 2 * half < dh:
        return torch.cat((rot, x[..., 2 * half :]), dim=-1)
    return rot


def compute_dual_terminus_features(
    pep_lens: torch.Tensor, max_p: int, *, dtype: torch.dtype
) -> torch.Tensor:
    """Compute bounded dual-terminus features ``[P, L, 7]`` for every peptide residue.

    Channels: ``[dist_from_n_term/6, dist_from_c_term/6, is_n_term, is_c_term,
    frac_n, frac_c, log_peptide_length/4]``.
    """
    dev = pep_lens.device
    n_p = pep_lens.size(0)
    pos = get_cached_arange(max_p, device=dev, dtype=torch.float32).unsqueeze(0).expand(n_p, max_p)
    lp = pep_lens.to(dtype=torch.float32).unsqueeze(1).clamp_min(1.0)  # (P, 1)
    valid = pos < lp
    d_n = pos.clamp(0.0, 6.0) / 6.0
    d_c = (lp - 1.0 - pos).clamp(0.0, 6.0) / 6.0
    is_n = (pos < 0.5).float()
    is_c = ((lp - 1.0 - pos).abs() < 0.5).float()
    denom = (lp - 1.0).clamp_min(1.0)
    frac_n = (pos / denom).clamp(0.0, 1.0)
    frac_c = ((lp - 1.0 - pos) / denom).clamp(0.0, 1.0)
    log_l = (torch.log(lp) / 4.0).expand(n_p, max_p)
    feats = torch.stack((d_n, d_c, is_n, is_c, frac_n, frac_c, log_l), dim=-1)
    return (feats * valid.unsqueeze(-1).float()).to(dtype=dtype)


@lru_cache(maxsize=64)
def _build_imgt_groove_coords_np(
    n_grid: int,
    groove_grid_slots: tuple[tuple[str, str], ...],
) -> np.ndarray:
    """Precompute deterministic ``[K, 5]`` IMGT groove coordinates once on CPU."""
    coords = np.zeros((n_grid, 5), dtype=np.float32)
    if groove_grid_slots and len(groove_grid_slots) == n_grid:
        for j, (half, pos_raw) in enumerate(groove_grid_slots):
            h_idx = 0.0 if half == "HALF1" else 1.0
            digits = "".join(ch for ch in str(pos_raw) if ch.isdigit())
            pos = int(digits) if digits else (j % 90) + 1
            is_helix = 1.0 if pos >= 50 else 0.0
            if pos < 50:
                x_g = float(min(max(pos - 1, 0), 48)) / 48.0
            else:
                frac_h = float(min(max(pos - 50, 0), 40)) / 40.0
                x_g = (1.0 - frac_h) if h_idx == 0.0 else frac_h
            is_n_rim = 1.0 if x_g <= 0.18 else 0.0
            is_c_rim = 1.0 if x_g >= 0.82 else 0.0
            coords[j, 0] = h_idx
            coords[j, 1] = is_helix
            coords[j, 2] = x_g
            coords[j, 3] = is_n_rim
            coords[j, 4] = is_c_rim
    else:
        half_n = max(1, n_grid // 2)
        for j in range(n_grid):
            h_idx = 0.0 if j < half_n else 1.0
            loc = float(j if j < half_n else (j - half_n)) / float(max(half_n - 1, 1))
            coords[j, 0] = h_idx
            coords[j, 1] = 1.0 if loc >= 0.5 else 0.0
            coords[j, 2] = loc
            coords[j, 3] = 1.0 if loc <= 0.18 else 0.0
            coords[j, 4] = 1.0 if loc >= 0.82 else 0.0
    return coords


_GROOVE_COORDS_TENSOR_CACHE: dict[
    tuple[int, tuple[tuple[str, str], ...], str, torch.dtype], torch.Tensor
] = {}
_GROOVE_3D_TENSOR_CACHE: dict[
    tuple[int, tuple[tuple[str, str], ...], str, torch.dtype], dict[str, torch.Tensor]
] = {}
_AA_BIOPHYSICS_TENSOR_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}

# 12 standardized biophysical descriptors for [0=PAD, 1..20=ACDEFGHIKLMNPQRSTVWY]:
# [hydropathy(KD/4.5), aromaticity, volume(norm), polarity(norm), hbd, hba,
#  charge_pH74, charge_pH55, is_pro, is_gly, is_cys, bulky_hydrophobic]
_AA_BIOPHYSICS_12_NP: np.ndarray = np.asarray(
    [
        [0.00, 0.0, 0.00, 0.00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # PAD
        [0.40, 0.0, -0.78, -0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # A
        [0.56, 0.0, -0.49, -0.82, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],  # C
        [-0.78, 0.0, -0.44, 1.48, 0.0, 1.0, -1.0, -0.9, 0.0, 0.0, 0.0, 0.0],  # D
        [-0.78, 0.0, 0.01, 1.24, 0.0, 1.0, -1.0, -0.9, 0.0, 0.0, 0.0, 0.0],  # E
        [0.62, 1.0, 0.96, -0.92, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],  # F
        [-0.09, 0.0, -1.25, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],  # G
        [-0.71, 0.5, 0.27, 0.72, 0.5, 0.5, 0.1, 0.8, 0.0, 0.0, 0.0, 0.0],  # H
        [1.00, 0.0, 0.53, -0.92, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],  # I
        [-0.87, 0.0, 0.57, 1.02, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # K
        [0.84, 0.0, 0.53, -1.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],  # L
        [0.42, 0.0, 0.45, -0.78, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],  # M
        [-0.78, 0.0, -0.35, 1.12, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # N
        [-0.36, 0.0, -0.42, -0.14, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],  # P
        [-0.78, 0.0, 0.11, 0.75, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # Q
        [-1.00, 0.0, 0.74, 0.75, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # R
        [-0.18, 0.0, -0.77, 0.35, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # S
        [-0.16, 0.0, -0.31, 0.12, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # T
        [0.93, 0.0, 0.05, -0.72, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],  # V
        [-0.20, 1.0, 1.60, -0.88, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],  # W
        [-0.29, 1.0, 1.05, -0.62, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],  # Y
    ],
    dtype=np.float32,
)


def make_norm_layer(dim: int, *, use_rmsnorm: bool = False) -> nn.Module:
    """Return ``nn.RMSNorm`` when requested, else standard ``nn.LayerNorm``."""
    if use_rmsnorm:
        return nn.RMSNorm(int(dim), eps=1e-6)
    return nn.LayerNorm(int(dim))


def get_aa_biophysics_table(*, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return cached ``[21, 12]`` biophysical AA descriptor table safe across inference/train."""
    key = (str(device), dtype)
    cached = _AA_BIOPHYSICS_TENSOR_CACHE.get(key)
    if cached is not None and cached.device == device and cached.dtype == dtype:
        return cached
    with torch.inference_mode(False):
        t = torch.from_numpy(_AA_BIOPHYSICS_12_NP.copy()).to(device=device, dtype=dtype)
    if len(_AA_BIOPHYSICS_TENSOR_CACHE) < 32:
        _AA_BIOPHYSICS_TENSOR_CACHE[key] = t
    return t


@lru_cache(maxsize=1)
def load_imgt_groove_3d_template() -> dict[str, Any]:
    """Load verified static 3D PDB MHC groove template from ``presto/data/``."""
    path = Path(__file__).resolve().parent.parent / "data" / "imgt_groove_3d_template.json"
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=64)
def _build_imgt_groove_3d_np(
    n_grid: int,
    groove_grid_slots: tuple[tuple[str, str], ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic NumPy 3D PDB groove tensors for the requested IMGT slot grid."""
    tpl = load_imgt_groove_3d_template()
    xyz_map: dict[str, list[float]] = tpl["slot_cb_xyz_angstrom"]
    dist_i_map: dict[str, dict[str, float]] = tpl["class_i_cb_dist_angstrom"]
    dist_ii_map: dict[str, dict[str, float]] = tpl["class_ii_cb_dist_angstrom"]
    pockets_9 = ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9")

    xyz = np.zeros((n_grid, 3), dtype=np.float32)
    d_i = np.full((9, n_grid), 20.0, dtype=np.float32)
    d_ii = np.full((9, n_grid), 20.0, dtype=np.float32)
    d_rim_n = np.full((n_grid,), 20.0, dtype=np.float32)
    d_rim_c = np.full((n_grid,), 20.0, dtype=np.float32)

    if groove_grid_slots and len(groove_grid_slots) == n_grid:
        for k, (half, pos) in enumerate(groove_grid_slots):
            key = f"{half}:{pos}"
            if key in xyz_map:
                xyz[k] = np.asarray(xyz_map[key], dtype=np.float32)
            if key in dist_i_map:
                row_i = dist_i_map[key]
                for p_idx, p_name in enumerate(pockets_9):
                    if p_name in row_i:
                        d_i[p_idx, k] = float(row_i[p_name])
            if key in dist_ii_map:
                row_ii = dist_ii_map[key]
                for p_idx, p_name in enumerate(pockets_9):
                    if p_name in row_ii:
                        d_ii[p_idx, k] = float(row_ii[p_name])
                n_vals = [float(row_ii[nm]) for nm in ("P-1", "P-2") if nm in row_ii]
                c_vals = [float(row_ii[nm]) for nm in ("P10", "P11") if nm in row_ii]
                if n_vals:
                    d_rim_n[k] = min(n_vals)
                if c_vals:
                    d_rim_c[k] = min(c_vals)
    else:
        # Synthetic fallback for non-IMGT grid modes
        coords = _build_imgt_groove_coords_np(n_grid, groove_grid_slots)
        xyz[:, 0] = (coords[:, 2] - 0.5) * 28.0
        xyz[:, 1] = (coords[:, 0] - 0.5) * 14.0
        xyz[:, 2] = (coords[:, 1] - 0.5) * 8.0
        p_x = np.linspace(-12.0, 12.0, 9, dtype=np.float32)[:, None]
        d_i = np.sqrt((xyz[None, :, 0] - p_x) ** 2 + xyz[None, :, 1] ** 2 + xyz[None, :, 2] ** 2)
        d_ii = d_i.copy()
        d_rim_n = np.sqrt((xyz[:, 0] + 15.0) ** 2 + xyz[:, 1] ** 2 + xyz[:, 2] ** 2)
        d_rim_c = np.sqrt((xyz[:, 0] - 15.0) ** 2 + xyz[:, 1] ** 2 + xyz[:, 2] ** 2)

    diff = xyz[:, None, :] - xyz[None, :, :]
    d_pair = np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 0.0)).astype(np.float32)
    xyz_norm = (xyz / 20.0).astype(np.float32)
    return xyz_norm, d_i, d_ii, d_rim_n, d_rim_c, d_pair


def build_imgt_groove_3d_tensors(
    n_grid: int,
    groove_grid_slots: tuple[tuple[str, int | str], ...] = (),
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    """Return cached 3D PDB groove tensors safe across inference and training."""
    norm_slots = tuple((str(h), str(p)) for h, p in groove_grid_slots)
    key = (int(n_grid), norm_slots, str(device), dtype)
    cached = _GROOVE_3D_TENSOR_CACHE.get(key)
    if (
        cached is not None
        and cached["slot_xyz"].device == device
        and cached["slot_xyz"].dtype == dtype
    ):
        return cached
    xyz_n, d_i, d_ii, d_rn, d_rc, d_pair = _build_imgt_groove_3d_np(int(n_grid), norm_slots)
    with torch.inference_mode(False):
        out = {
            "slot_xyz": torch.from_numpy(xyz_n.copy()).to(device=device, dtype=dtype),
            "dist_i": torch.from_numpy(d_i.copy()).to(device=device, dtype=dtype),
            "dist_ii": torch.from_numpy(d_ii.copy()).to(device=device, dtype=dtype),
            "dist_rim_n_ii": torch.from_numpy(d_rn.copy()).to(device=device, dtype=dtype),
            "dist_rim_c_ii": torch.from_numpy(d_rc.copy()).to(device=device, dtype=dtype),
            "dist_pair": torch.from_numpy(d_pair.copy()).to(device=device, dtype=dtype),
        }
    if len(_GROOVE_3D_TENSOR_CACHE) < 64:
        _GROOVE_3D_TENSOR_CACHE[key] = out
    return out


class Groove3DRBFBias(nn.Module):
    """Smooth Gaussian RBF projection of 3D PDB Cbeta distances (A) -> attention/gate bias."""

    def __init__(self, n_out: int = 1, *, n_rbf: int = 8) -> None:
        super().__init__()
        self.n_out = int(n_out)
        self.n_rbf = int(n_rbf)
        centers = torch.linspace(3.5, 18.0, self.n_rbf, dtype=torch.float32)
        self.register_buffer("centers", centers, persistent=False)
        self.centers: torch.Tensor
        self.sigma = 2.5
        self.proj = nn.Linear(self.n_rbf, self.n_out, bias=False)
        # Positive-contact-friendly gentle init (short distances slightly favored at step 0)
        with torch.no_grad():
            init_curve = torch.linspace(0.45, -0.15, self.n_rbf, dtype=torch.float32)
            self.proj.weight.copy_(init_curve.unsqueeze(0).expand(self.n_out, -1) * 0.5)

    def forward(self, dist_angstrom: torch.Tensor) -> torch.Tensor:
        """Map ``dist_angstrom [...]`` -> ``[..., n_out]`` (or ``[...]`` if ``n_out == 1``)."""
        c = self.centers.to(device=dist_angstrom.device, dtype=torch.float32)
        rbf = torch.exp(-0.5 * ((dist_angstrom.float().unsqueeze(-1) - c) / self.sigma).pow(2))
        out = self.proj(rbf.to(dtype=self.proj.weight.dtype))
        if self.n_out == 1:
            return out.squeeze(-1)
        return out


class GrooveCrossChainBlock(nn.Module):
    """Pre-LN QK-Norm + optional 3D pairwise distance-biased groove Transformer block."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        dropout: float = 0.1,
        use_3d_pair_bias: bool = True,
        use_rmsnorm: bool = True,
    ) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.dh = d_model // self.n_heads
        self.sa_norm = make_norm_layer(d_model, use_rmsnorm=use_rmsnorm)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.q_qk_norm = nn.RMSNorm(self.dh, eps=1e-6)
        self.k_qk_norm = nn.RMSNorm(self.dh, eps=1e-6)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop1 = nn.Dropout(dropout)
        self.pair_rbf: Groove3DRBFBias | None = (
            Groove3DRBFBias(self.n_heads) if use_3d_pair_bias else None
        )
        self.ffn_norm = make_norm_layer(d_model, use_rmsnorm=use_rmsnorm)
        self.w_gate = nn.Linear(d_model, d_ff)
        self.w_up = nn.Linear(d_model, d_ff)
        self.w_down = nn.Linear(d_ff, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        *,
        dist_pair: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bs, k_len, d = x.shape
        xn = self.sa_norm(x)
        q, k, v = self.qkv(xn).chunk(3, dim=-1)
        q = self.q_qk_norm(q.view(bs, k_len, self.n_heads, self.dh).transpose(1, 2))
        k = self.k_qk_norm(k.view(bs, k_len, self.n_heads, self.dh).transpose(1, 2))
        v = v.view(bs, k_len, self.n_heads, self.dh).transpose(1, 2)
        attn_bias: torch.Tensor | None = None
        if self.pair_rbf is not None and dist_pair is not None:
            # [K, K, H] -> [1, H, K, K]
            attn_bias = self.pair_rbf(dist_pair).permute(2, 0, 1).unsqueeze(0).to(dtype=q.dtype)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_bias, dropout_p=self.drop1.p if self.training else 0.0
        )
        x = x + self.drop1(self.out_proj(out.transpose(1, 2).reshape(bs, k_len, d)))
        fn = self.ffn_norm(x)
        x = x + self.drop2(self.w_down(F.silu(self.w_gate(fn)) * self.w_up(fn)))
        return x


def build_imgt_groove_coords(
    n_grid: int,
    groove_grid_slots: tuple[tuple[str, int | str], ...] = (),
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build cached deterministic structural coordinates ``[K, 5]`` for IMGT MHC groove slots.

    Channels: ``[half_idx (0=alpha1, 1=alpha2/beta1), is_helix (IMGT>=50), x_groove (A->F in 0..1),
    is_n_rim (A-pocket end), is_c_rim (F-pocket end)]``.
    Cached per ``(n_grid, slots, device, dtype)`` to avoid per-chunk CUDA scalar kernel launches.
    """
    norm_slots = tuple((str(h), str(p)) for h, p in groove_grid_slots)
    key = (int(n_grid), norm_slots, str(device), dtype)
    cached = _GROOVE_COORDS_TENSOR_CACHE.get(key)
    if cached is not None and cached.device == device and cached.dtype == dtype:
        return cached
    arr = _build_imgt_groove_coords_np(int(n_grid), norm_slots)
    # Inference can populate this cache before training. The trainable projection
    # must be able to save its constant input for the weight gradient.
    with torch.inference_mode(False):
        t = torch.from_numpy(arr.copy()).to(device=device, dtype=dtype)
    if len(_GROOVE_COORDS_TENSOR_CACHE) < 128:
        _GROOVE_COORDS_TENSOR_CACHE[key] = t
    return t


# 20 fine-grained core-relative positional slots for flanking, core, and central bulge geometry
CORE_RELATIVE_ROLE_NAMES: tuple[str, ...] = (
    "P-5+",
    "P-4",
    "P-3",
    "P-2",
    "P-1",
    "P1",
    "P2",
    "P3",
    "P4",
    "Bulge",
    "P5",
    "P6",
    "P7",
    "P8",
    "P9",
    "P10",
    "P11",
    "P12",
    "P13",
    "P14+",
)


def compute_core_relative_template_features(
    starts_f: torch.Tensor,
    clens_f: torch.Tensor,
    plens_f: torch.Tensor,
    core_w: torch.Tensor,
    max_p: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact 20-slot + 5-continuous core-relative coordinates per template ``[T, L, *]``.

    Slots (20): ``{P-5+, P-4, P-3, P-2, P-1, P1, P2, P3, P4, Bulge, P5, P6, P7, P8, P9,
    P10, P11, P12, P13, P14+}`` summing to 1.0 on every valid residue and 0.0 on padding.
    Continuous (5): ``[log1p(d_left), log1p(d_right), log1p(bulge_excess), is_N_term, is_C_term]``.
    """
    dev = starts_f.device
    n_t = int(starts_f.size(0))
    pos_l = get_cached_arange(max_p, device=dev, dtype=torch.float32).unsqueeze(0)  # (1, L)
    c_t0 = starts_f.float().unsqueeze(1)  # (T, 1)
    cl_1 = clens_f.float().unsqueeze(1)  # (T, 1)
    c_t1 = c_t0 + cl_1 - 1.0  # (T, 1)
    pl_1 = plens_f.float().unsqueeze(1)  # (T, 1)
    valid = pos_l < pl_1
    n_mask = (pos_l < c_t0 - 1e-4) & valid
    c_mask = (pos_l > c_t1 + 1e-4) & valid
    in_core = (pos_l >= c_t0 - 1e-4) & (pos_l <= c_t1 + 1e-4) & valid

    d_left = (c_t0 - pos_l).clamp_min(0.0)
    d_right = (pos_l - c_t1).clamp_min(0.0)
    excess = (cl_1 - 9.0).clamp_min(0.0)

    slots = torch.zeros((n_t, max_p, 20), device=dev, dtype=torch.float32)
    # Left flanking positions: P-5+ (0), P-4 (1), P-3 (2), P-2 (3), P-1 (4)
    slots[:, :, 4] = ((d_left - 1.0).abs() < 0.5).float() * n_mask.float()
    slots[:, :, 3] = ((d_left - 2.0).abs() < 0.5).float() * n_mask.float()
    slots[:, :, 2] = ((d_left - 3.0).abs() < 0.5).float() * n_mask.float()
    slots[:, :, 1] = ((d_left - 4.0).abs() < 0.5).float() * n_mask.float()
    slots[:, :, 0] = (d_left >= 4.5).float() * n_mask.float()

    # Inside core: transpose soft core_w [T, 9, L] -> [T, L, 9]
    cw = core_w.float().transpose(1, 2)  # (T, L, 9)
    mid_region = (pos_l >= c_t0 + 3.5) & (pos_l <= c_t1 - 2.5) & in_core
    bulge_w = (
        mid_region.float()
        * (excess > 0.5).float()
        * (excess / (cl_1 - 7.0).clamp_min(1.0)).clamp(0.0, 1.0)
    )
    core_10 = torch.cat((cw[:, :, :4], bulge_w.unsqueeze(-1), cw[:, :, 4:]), dim=-1)  # (T, L, 10)
    core_10 = core_10 * in_core.unsqueeze(-1).float()
    core_sum = core_10.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    core_10 = torch.where(in_core.unsqueeze(-1), core_10 / core_sum, torch.zeros_like(core_10))
    slots[:, :, 5:15] = core_10

    # Right flanking positions: P10 (15), P11 (16), P12 (17), P13 (18), P14+ (19)
    slots[:, :, 15] = ((d_right - 1.0).abs() < 0.5).float() * c_mask.float()
    slots[:, :, 16] = ((d_right - 2.0).abs() < 0.5).float() * c_mask.float()
    slots[:, :, 17] = ((d_right - 3.0).abs() < 0.5).float() * c_mask.float()
    slots[:, :, 18] = ((d_right - 4.0).abs() < 0.5).float() * c_mask.float()
    slots[:, :, 19] = (d_right >= 4.5).float() * c_mask.float()

    cont = torch.stack(
        (
            torch.log1p(d_left * n_mask.float()),
            torch.log1p(d_right * c_mask.float()),
            torch.log1p(excess).expand(n_t, max_p) * in_core.float(),
            ((pos_l < 0.5) & valid).float(),
            (((pl_1 - 1.0 - pos_l).abs() < 0.5) & valid).float(),
        ),
        dim=-1,
    )
    return slots, cont


class CoreRelativePositionEncoder(nn.Module):
    """Maps per-residue 20-slot + 5-continuous core-relative coordinates to ``d_model``."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.slot_proj = nn.Linear(20, self.d_model, bias=False)
        self.cont_proj = nn.Sequential(
            nn.Linear(5, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        nn.init.normal_(self.slot_proj.weight, std=0.05)
        out_lin = self.cont_proj[2]
        assert isinstance(out_lin, nn.Linear)
        nn.init.normal_(out_lin.weight, std=0.05)
        nn.init.zeros_(out_lin.bias)

    def forward(
        self,
        slots: torch.Tensor,
        cont: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dt = self.slot_proj.weight.dtype
        out = self.slot_proj(slots.to(dtype=dt)) + self.cont_proj(cont.to(dtype=dt))
        if valid_mask is not None:
            out = out * valid_mask.to(dtype=out.dtype)
        return out


class DualTerminusEncoder(nn.Module):
    """Openness-gated dual-terminus positional encoder for peptide tokens (#232)."""

    def __init__(
        self,
        d_model: int,
        *,
        suppress_open_groove: bool = False,
        discrete_closed_slots: bool = False,
    ) -> None:
        super().__init__()
        self.suppress_open_groove = bool(suppress_open_groove)
        self.discrete_closed_slots = bool(discrete_closed_slots)
        out_closed = nn.Linear(d_model, d_model)
        out_open = nn.Linear(d_model, d_model)
        self.proj_closed = nn.Sequential(nn.Linear(7, d_model), nn.GELU(), out_closed)
        self.proj_open = nn.Sequential(nn.Linear(7, d_model), nn.GELU(), out_open)
        # Small init so initial training stability is preserved
        nn.init.normal_(out_closed.weight, std=0.05)
        nn.init.zeros_(out_closed.bias)
        nn.init.normal_(out_open.weight, std=0.05)
        nn.init.zeros_(out_open.bias)
        if self.discrete_closed_slots:
            # High-resolution closed-groove N-term (P1..P6, P7+), C-term (PΩ..PΩ-5, PΩ-6+),
            # and peptide-length (<8, 8..14, >=15) orthogonal embeddings (exact 0 on Class II).
            self.closed_n_slot_emb: nn.Embedding | None = nn.Embedding(7, d_model)
            self.closed_c_slot_emb: nn.Embedding | None = nn.Embedding(7, d_model)
            self.closed_len_emb: nn.Embedding | None = nn.Embedding(9, d_model)
            for emb_m in (self.closed_n_slot_emb, self.closed_c_slot_emb, self.closed_len_emb):
                nn.init.normal_(emb_m.weight, std=0.05)
        else:
            self.closed_n_slot_emb = None
            self.closed_c_slot_emb = None
            self.closed_len_emb = None

    def forward(
        self,
        pep_lens: torch.Tensor,
        max_p: int,
        open_prob_pair: torch.Tensor,
        *,
        p_valid: torch.Tensor,
    ) -> torch.Tensor:
        """Return openness-gated dual-terminus embedding ``[P, L, d]``."""
        dt = p_valid.dtype
        feats = compute_dual_terminus_features(pep_lens, max_p, dtype=dt)
        closed_emb = self.proj_closed(feats)
        if (
            self.closed_n_slot_emb is not None
            and self.closed_c_slot_emb is not None
            and self.closed_len_emb is not None
        ):
            pos = get_cached_arange(max_p, device=pep_lens.device, dtype=torch.long).unsqueeze(0)
            dn_idx = pos.clamp(0, 6).expand(pep_lens.size(0), max_p)
            dc_idx = (pep_lens.unsqueeze(1) - 1 - pos).clamp(0, 6)
            len_idx = (pep_lens - 7).clamp(0, 8)
            closed_emb = (
                closed_emb
                + self.closed_n_slot_emb(dn_idx).to(dtype=dt)
                + self.closed_c_slot_emb(dc_idx).to(dtype=dt)
                + self.closed_len_emb(len_idx).to(dtype=dt).unsqueeze(1)
            )
        oa = open_prob_pair.to(dtype=dt).view(-1, 1, 1)
        if self.suppress_open_groove:
            # Never bake N/C-terminal absolute coordinates into open-groove Class II peptides:
            # smooth deadzone suppresses terminus encoding to exact 0.0 for oa >= 0.85 while
            # keeping full closed-groove Class I terminus coordinates for oa <= 0.15.
            open_gate = ((oa - 0.15) / 0.70).clamp(0.0, 1.0)
            emb = (1.0 - open_gate) * closed_emb
        else:
            emb = (1.0 - oa) * closed_emb + oa * self.proj_open(feats)
        return emb * p_valid


class GlobalSummaryAdaLN(nn.Module):
    """Global ``(z_pep_global, z_mhc_global)`` AdaLN conditioning for local tokens (#232)."""

    def __init__(self, d_model: int, d_cond: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        cond_out = nn.Linear(d_model, 2 * d_model)
        self.cond_proj = nn.Sequential(
            nn.LayerNorm(d_cond),
            nn.Linear(d_cond, d_model),
            nn.GELU(),
            cond_out,
        )
        # Near-identity init at Step 0 with live Step-1 gradient flow into upstream layers
        nn.init.normal_(cond_out.weight, std=0.01)
        nn.init.zeros_(cond_out.bias)

    def forward(
        self, x: torch.Tensor, cond: torch.Tensor, valid_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        gb = self.cond_proj(cond)
        gamma, beta = gb.chunk(2, dim=-1)
        out = self.norm(x) * (1.0 + 0.5 * torch.tanh(gamma.unsqueeze(1))) + beta.unsqueeze(1)
        if valid_mask is not None:
            out = out * valid_mask
        return x + 0.5 * (out - x)


class RoPESelfAttentionBlock(nn.Module):
    """Shift-equivariant 1D RoPE Pre-LN Self-Attention + SwiGLU FFN block (#232)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        *,
        use_qk_norm: bool = False,
        use_rmsnorm: bool = False,
    ) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.dh = d_model // self.n_heads
        self.use_qk_norm = bool(use_qk_norm)
        self.use_rmsnorm = bool(use_rmsnorm)
        self.sa_norm = make_norm_layer(d_model, use_rmsnorm=self.use_rmsnorm)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.q_qk_norm: nn.RMSNorm | None = (
            nn.RMSNorm(self.dh, eps=1e-6) if self.use_qk_norm else None
        )
        self.k_qk_norm: nn.RMSNorm | None = (
            nn.RMSNorm(self.dh, eps=1e-6) if self.use_qk_norm else None
        )
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop1 = nn.Dropout(dropout)
        self.ffn_norm = make_norm_layer(d_model, use_rmsnorm=self.use_rmsnorm)
        self.w_gate = nn.Linear(d_model, d_ff)
        self.w_up = nn.Linear(d_model, d_ff)
        self.w_down = nn.Linear(d_ff, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        pad_mask: torch.Tensor,
        *,
        all_unpadded: bool = False,
    ) -> torch.Tensor:
        bs, l_len, d = x.shape
        valid = (~pad_mask).to(dtype=x.dtype).unsqueeze(-1)
        xn = self.sa_norm(x)
        q, k, v = self.qkv(xn).chunk(3, dim=-1)
        q = q.view(bs, l_len, self.n_heads, self.dh).transpose(1, 2)
        k = k.view(bs, l_len, self.n_heads, self.dh).transpose(1, 2)
        if self.q_qk_norm is not None and self.k_qk_norm is not None:
            q = self.q_qk_norm(q)
            k = self.k_qk_norm(k)
        q = apply_rope_1d(q)
        k = apply_rope_1d(k)
        v = v.view(bs, l_len, self.n_heads, self.dh).transpose(1, 2)
        attn_mask = None if all_unpadded else (~pad_mask).view(bs, 1, 1, l_len)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.drop1.p if self.training else 0.0
        )
        x = (x + self.drop1(self.out_proj(out.transpose(1, 2).reshape(bs, l_len, d)))) * valid
        fn = self.ffn_norm(x)
        x = (x + self.drop2(self.w_down(F.silu(self.w_gate(fn)) * self.w_up(fn)))) * valid
        return x


VALID_PFR_POS_MODES: tuple[str, ...] = (
    "default",
    "discrete_slots",
    "exp_decay_hbond",
)


class PFRGrooveRimAttention(nn.Module):
    """Residue-level N-PFR and C-PFR cross-attention into the MHC groove tokens (#232).

    Replaces crude mean-pooled flanking summaries with direct attention from every flanking
    residue into the ``K`` MHC groove residues (especially outer rim slots), gated smoothly
    to exact ``0.0`` when overhang length == 0.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        dropout: float = 0.1,
        *,
        core_relative_pfr_pos: bool = False,
        pfr_pos_mode: str = "default",
        use_qk_norm: bool = False,
        use_rmsnorm: bool = False,
        use_3d_rim_bias: bool = False,
    ) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.dh = d_model // self.n_heads
        self.use_qk_norm = bool(use_qk_norm)
        self.use_rmsnorm = bool(use_rmsnorm)
        self.use_3d_rim_bias = bool(use_3d_rim_bias)
        eff_mode = str(pfr_pos_mode or "default").strip()
        if eff_mode == "default" and bool(core_relative_pfr_pos):
            eff_mode = "discrete_slots"
        if eff_mode not in VALID_PFR_POS_MODES:
            raise ValueError(
                f"Unknown pfr_pos_mode={eff_mode!r}; expected one of {VALID_PFR_POS_MODES}"
            )
        self.pfr_pos_mode = eff_mode
        self.core_relative_pfr_pos = eff_mode == "discrete_slots"
        self.q_norm = make_norm_layer(d_model, use_rmsnorm=self.use_rmsnorm)
        self.kv_norm = make_norm_layer(d_model, use_rmsnorm=self.use_rmsnorm)
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_model, 2 * d_model)
        self.q_qk_norm: nn.RMSNorm | None = (
            nn.RMSNorm(self.dh, eps=1e-6) if self.use_qk_norm else None
        )
        self.k_qk_norm: nn.RMSNorm | None = (
            nn.RMSNorm(self.dh, eps=1e-6) if self.use_qk_norm else None
        )
        self.rim_rbf_bias: Groove3DRBFBias | None = (
            Groove3DRBFBias(self.n_heads) if self.use_3d_rim_bias else None
        )
        self.out_proj = nn.Linear(d_model, d_model)
        self.n_dist_proj = nn.Linear(1, d_model)
        self.c_dist_proj = nn.Linear(1, d_model)
        self.n_fuse = nn.Linear(d_model, d_model)
        self.c_fuse = nn.Linear(d_model, d_model)
        if self.pfr_pos_mode == "discrete_slots":
            # Explicit core-relative PFR slots: N-flank {P-1, P-2, P-3+}, C-flank {P10, P11, P12+}
            # Zero-initialized residual projections preserve exact Step-0 behavior.
            self.n_rel_slot_emb: nn.Parameter | None = nn.Parameter(torch.randn(3, d_model) * 0.05)
            self.c_rel_slot_emb: nn.Parameter | None = nn.Parameter(torch.randn(3, d_model) * 0.05)
            n_cr_out = nn.Linear(d_model, d_model)
            c_cr_out = nn.Linear(d_model, d_model)
            nn.init.zeros_(n_cr_out.weight)
            nn.init.zeros_(n_cr_out.bias)
            nn.init.zeros_(c_cr_out.weight)
            nn.init.zeros_(c_cr_out.bias)
            self.n_core_rel_fuse: nn.Sequential | None = nn.Sequential(
                nn.LayerNorm(3 * d_model + 4),
                nn.Linear(3 * d_model + 4, d_model),
                nn.GELU(),
                n_cr_out,
            )
            self.c_core_rel_fuse: nn.Sequential | None = nn.Sequential(
                nn.LayerNorm(3 * d_model + 4),
                nn.Linear(3 * d_model + 4, d_model),
                nn.GELU(),
                c_cr_out,
            )
        else:
            self.n_rel_slot_emb = None
            self.c_rel_slot_emb = None
            self.n_core_rel_fuse = None
            self.c_core_rel_fuse = None
        if self.pfr_pos_mode == "exp_decay_hbond":
            # Continuous multi-scale exponential-decay rim kernels (init decay rates 0.15, 0.50,
            # 1.50 via softplus) + dedicated conserved P-1 / P10 H-bond contact readout (M3b).
            init_raw = torch.tensor([-1.821, -0.433, 1.247], dtype=torch.float32)
            self.n_decay_raw: nn.Parameter | None = nn.Parameter(init_raw.clone())
            self.c_decay_raw: nn.Parameter | None = nn.Parameter(init_raw.clone())
            n_hb_out = nn.Linear(d_model, d_model)
            c_hb_out = nn.Linear(d_model, d_model)
            nn.init.zeros_(n_hb_out.weight)
            nn.init.zeros_(n_hb_out.bias)
            nn.init.zeros_(c_hb_out.weight)
            nn.init.zeros_(c_hb_out.bias)
            self.n_exp_hbond_fuse: nn.Sequential | None = nn.Sequential(
                nn.LayerNorm(4 * d_model + 2),
                nn.Linear(4 * d_model + 2, d_model),
                nn.GELU(),
                n_hb_out,
            )
            self.c_exp_hbond_fuse: nn.Sequential | None = nn.Sequential(
                nn.LayerNorm(4 * d_model + 2),
                nn.Linear(4 * d_model + 2, d_model),
                nn.GELU(),
                c_hb_out,
            )
        else:
            self.n_decay_raw = None
            self.c_decay_raw = None
            self.n_exp_hbond_fuse = None
            self.c_exp_hbond_fuse = None
        self.drop = nn.Dropout(dropout)
        self._precompute_grid_threshold = 512
        self._compiled_attend_precomputed: Any | None = None
        self._compiled_finalize: Any | None = None

    def enable_compiled_kernels(
        self, *, compile_fn: Any, mode: str = "default", dynamic: bool = True
    ) -> None:
        """Compile pure-tensor PFR attention & pooling projections with zero state_dict drift."""
        self._compiled_attend_precomputed = compile_fn(
            self._attend_precomputed_kv_impl, mode=mode, dynamic=dynamic
        )
        self._compiled_finalize = compile_fn(self._finalize_pfr_impl, mode=mode, dynamic=dynamic)

    def _attend_precomputed_kv_impl(
        self,
        pb_ch: torch.Tensor,
        k_al: torch.Tensor,
        v_al: torch.Tensor,
        al_ch: torch.Tensor,
        rim_attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bs_c, max_p, d = pb_ch.shape
        q_ch = (
            self.q_proj(self.q_norm(pb_ch)).view(bs_c, max_p, self.n_heads, self.dh).transpose(1, 2)
        )
        if self.q_qk_norm is not None:
            q_ch = self.q_qk_norm(q_ch)
        xa_ch = F.scaled_dot_product_attention(
            q_ch,
            k_al.index_select(0, al_ch),
            v_al.index_select(0, al_ch),
            attn_mask=rim_attn_bias,
            dropout_p=self.drop.p if self.training else 0.0,
        )
        return pb_ch + self.drop(self.out_proj(xa_ch.transpose(1, 2).reshape(bs_c, max_p, d)))

    def _finalize_pfr_impl(
        self,
        pooled_n: torch.Tensor,
        pooled_c: torch.Tensor,
        n_cnt: torch.Tensor,
        c_cnt: torch.Tensor,
        pfr_n_scale: torch.Tensor,
        pfr_c_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dt = pooled_n.dtype
        has_n = (n_cnt > 0.5).to(dtype=dt)
        has_c = (c_cnt > 0.5).to(dtype=dt)
        n_len_emb = self.n_dist_proj(torch.log1p(n_cnt).to(dtype=dt))
        c_len_emb = self.c_dist_proj(torch.log1p(c_cnt).to(dtype=dt))
        z_n = (self.n_fuse(pooled_n) + n_len_emb) * has_n * pfr_n_scale.unsqueeze(-1)
        z_c = (self.c_fuse(pooled_c) + c_len_emb) * has_c * pfr_c_scale.unsqueeze(-1)
        return z_n, z_c

    def _attend_chunk_on_grid(
        self,
        pb_ch: torch.Tensor,
        g_sub: torch.Tensor,
        inv_al: torch.Tensor,
        rim_attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bs_c, max_p, d = pb_ch.shape
        n_sub, k_len, _ = g_sub.shape
        kv_sub = self.kv_proj(self.kv_norm(g_sub))
        k_sub, v_sub = kv_sub.chunk(2, dim=-1)
        k_sub = k_sub.view(n_sub, k_len, self.n_heads, self.dh).transpose(1, 2).contiguous()
        if self.k_qk_norm is not None:
            k_sub = self.k_qk_norm(k_sub)
        v_sub = v_sub.view(n_sub, k_len, self.n_heads, self.dh).transpose(1, 2).contiguous()
        q_ch = (
            self.q_proj(self.q_norm(pb_ch)).view(bs_c, max_p, self.n_heads, self.dh).transpose(1, 2)
        )
        if self.q_qk_norm is not None:
            q_ch = self.q_qk_norm(q_ch)
        xa_ch = F.scaled_dot_product_attention(
            q_ch,
            k_sub.index_select(0, inv_al),
            v_sub.index_select(0, inv_al),
            attn_mask=rim_attn_bias,
            dropout_p=self.drop.p if self.training else 0.0,
        )
        return pb_ch + self.drop(self.out_proj(xa_ch.transpose(1, 2).reshape(bs_c, max_p, d)))

    def forward(
        self,
        p_bank: torch.Tensor,
        g_grid: torch.Tensor,
        pair_al_t: torch.Tensor,
        c_pair_t: torch.Tensor,
        n_mask: torch.Tensor,
        c_mask: torch.Tensor,
        starts_f: torch.Tensor,
        ends_f: torch.Tensor,
        pfr_n_scale: torch.Tensor,
        pfr_c_scale: torch.Tensor,
        *,
        layout: RegisterLayout | None = None,
        dist_rim_min: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(z_n_pfr [C, d], z_c_pfr [C, d])`` attending directly into MHC groove."""
        n_p, max_p, d = p_bank.shape
        n_al, k_len, _ = g_grid.shape
        dev, dt = p_bank.device, p_bank.dtype

        rim_attn_bias: torch.Tensor | None = None
        if self.rim_rbf_bias is not None and dist_rim_min is not None:
            # [K, H] -> [1, H, 1, K]
            rim_attn_bias = (
                self.rim_rbf_bias(dist_rim_min)
                .transpose(0, 1)
                .unsqueeze(0)
                .unsqueeze(2)
                .to(dtype=dt)
            )

        # When g_grid is per-allele (n_al <= threshold, e.g. G1), precompute K/V once and use
        # VRAM- and width-aware chunks; when per-pair (G2), project K/V per chunk on ONLY unique
        # groove sources in that chunk.
        policy = resolve_binding_compute_policy(dev, d_model=d)
        if n_al <= self._precompute_grid_threshold:
            p_chunk = max(
                1024,
                (
                    policy.sliding_xattn_chunk_train // 2
                    if self.training
                    else policy.sliding_xattn_chunk_eval // 2
                ),
            )
            kv_al = self.kv_proj(self.kv_norm(g_grid))
            k_al, v_al = kv_al.chunk(2, dim=-1)
            k_al = k_al.view(n_al, k_len, self.n_heads, self.dh).transpose(1, 2).contiguous()
            if self.k_qk_norm is not None:
                k_al = self.k_qk_norm(k_al)
            v_al = v_al.view(n_al, k_len, self.n_heads, self.dh).transpose(1, 2).contiguous()
            attend_fn = (
                self._compiled_attend_precomputed
                if (self._compiled_attend_precomputed is not None and rim_attn_bias is None)
                else self._attend_precomputed_kv_impl
            )
            if n_p <= p_chunk:
                p_rim = (
                    attend_fn(p_bank, k_al, v_al, pair_al_t)
                    if rim_attn_bias is None
                    else self._attend_precomputed_kv_impl(
                        p_bank, k_al, v_al, pair_al_t, rim_attn_bias
                    )
                )
            else:
                p_rim_parts: list[torch.Tensor] = []
                for p0 in range(0, n_p, p_chunk):
                    p1 = min(n_p, p0 + p_chunk)
                    p_rim_parts.append(
                        attend_fn(p_bank[p0:p1], k_al, v_al, pair_al_t[p0:p1])
                        if rim_attn_bias is None
                        else self._attend_precomputed_kv_impl(
                            p_bank[p0:p1], k_al, v_al, pair_al_t[p0:p1], rim_attn_bias
                        )
                    )
                p_rim = torch.cat(p_rim_parts, dim=0)
        else:
            p_chunk = policy.pair_chunk_train if self.training else policy.pair_chunk_eval
            use_pfr_ckpt = bool(self.training and torch.is_grad_enabled() and n_p > p_chunk)
            p_rim_parts = []
            for p0 in range(0, n_p, p_chunk):
                p1 = min(n_p, p0 + p_chunk)
                uniq_al, inv_al = torch.unique(pair_al_t[p0:p1], return_inverse=True)
                g_sub = g_grid.index_select(0, uniq_al)
                if use_pfr_ckpt:
                    p_rim_parts.append(
                        _grad_checkpoint(
                            lambda _pb, _gs, _ia: self._attend_chunk_on_grid(
                                _pb, _gs, _ia, rim_attn_bias
                            ),
                            p_bank[p0:p1],
                            g_sub,
                            inv_al,
                            use_reentrant=False,
                        )
                    )
                else:
                    p_rim_parts.append(
                        self._attend_chunk_on_grid(p_bank[p0:p1], g_sub, inv_al, rim_attn_bias)
                    )
            p_rim = torch.cat(p_rim_parts, dim=0)

        # Pool attended flanking residues per candidate weighted by proximity to core boundary
        pos_f = get_cached_arange(max_p, device=dev, dtype=torch.float32).unsqueeze(0)  # (1, L)
        dist_n_raw = (starts_f.unsqueeze(1) - pos_f).clamp_min(0.0)  # 1 at P-1, 2 at P-2, ...
        dist_c_raw = (pos_f - ends_f.unsqueeze(1)).clamp_min(0.0)  # 1 at P10, 2 at P11, ...
        dist_n = dist_n_raw.clamp(0.0, 6.0)
        dist_c = dist_c_raw.clamp(0.0, 6.0)
        w_n = n_mask.float() * torch.exp(-0.35 * (dist_n - 1.0).clamp_min(0.0))
        w_c = c_mask.float() * torch.exp(-0.35 * (dist_c - 1.0).clamp_min(0.0))
        n_cnt = n_mask.float().sum(dim=1, keepdim=True)
        c_cnt = c_mask.float().sum(dim=1, keepdim=True)
        if layout is not None:
            n_cnt = layout.expand(n_cnt)
            c_cnt = layout.expand(c_cnt)
        w_n_norm = (w_n / w_n.sum(dim=1, keepdim=True).clamp_min(1e-6)).to(dtype=dt)
        w_c_norm = (w_c / w_c.sum(dim=1, keepdim=True).clamp_min(1e-6)).to(dtype=dt)

        if layout is not None:
            if (
                self.core_relative_pfr_pos
                and self.n_rel_slot_emb is not None
                and self.c_rel_slot_emb is not None
                and self.n_core_rel_fuse is not None
                and self.c_core_rel_fuse is not None
            ):
                # Extract explicit P-1, P-2, P-3+ and P10, P11, P12+ in ONE fused projection!
                w_pm1 = (n_mask & ((dist_n_raw - 1.0).abs() < 0.5)).float()
                w_pm2 = (n_mask & ((dist_n_raw - 2.0).abs() < 0.5)).float()
                w_pm3p_raw = (n_mask & (dist_n_raw >= 2.5)).float() * torch.exp(
                    -0.35 * (dist_n - 3.0).clamp_min(0.0)
                )
                w_pm3p = w_pm3p_raw / w_pm3p_raw.sum(dim=1, keepdim=True).clamp_min(1e-6)
                w_p10 = (c_mask & ((dist_c_raw - 1.0).abs() < 0.5)).float()
                w_p11 = (c_mask & ((dist_c_raw - 2.0).abs() < 0.5)).float()
                w_p12p_raw = (c_mask & (dist_c_raw >= 2.5)).float() * torch.exp(
                    -0.35 * (dist_c - 3.0).clamp_min(0.0)
                )
                w_p12p = w_p12p_raw / w_p12p_raw.sum(dim=1, keepdim=True).clamp_min(1e-6)

                templates = torch.stack(
                    (
                        w_n_norm,
                        w_c_norm,
                        w_pm1.to(dtype=dt),
                        w_pm2.to(dtype=dt),
                        w_pm3p.to(dtype=dt),
                        w_p10.to(dtype=dt),
                        w_p11.to(dtype=dt),
                        w_p12p.to(dtype=dt),
                    ),
                    dim=1,
                )
                pooled = layout.project(p_rim, templates)
                fin_fn = (
                    self._compiled_finalize
                    if self._compiled_finalize is not None
                    else self._finalize_pfr_impl
                )
                z_n, z_c = fin_fn(
                    pooled[:, 0], pooled[:, 1], n_cnt, c_cnt, pfr_n_scale, pfr_c_scale
                )
                p_dt = z_n.dtype
                has_n1 = (n_cnt >= 0.5).to(dtype=p_dt)
                has_n2 = (n_cnt >= 1.5).to(dtype=p_dt)
                has_n3 = (n_cnt >= 2.5).to(dtype=p_dt)
                n_emb = self.n_rel_slot_emb.to(dtype=p_dt)
                n_s1 = (pooled[:, 2].to(dtype=p_dt) + n_emb[0]) * has_n1
                n_s2 = (pooled[:, 3].to(dtype=p_dt) + n_emb[1]) * has_n2
                n_s3 = (pooled[:, 4].to(dtype=p_dt) + n_emb[2]) * has_n3
                n_cr_in = torch.cat(
                    (n_s1, n_s2, n_s3, has_n1, has_n2, has_n3, torch.log1p(n_cnt).to(dtype=p_dt)),
                    dim=-1,
                )
                z_n = z_n + self.n_core_rel_fuse(n_cr_in) * has_n1 * pfr_n_scale.to(
                    dtype=p_dt
                ).unsqueeze(-1)

                has_c1 = (c_cnt >= 0.5).to(dtype=p_dt)
                has_c2 = (c_cnt >= 1.5).to(dtype=p_dt)
                has_c3 = (c_cnt >= 2.5).to(dtype=p_dt)
                c_emb = self.c_rel_slot_emb.to(dtype=p_dt)
                c_s1 = (pooled[:, 5].to(dtype=p_dt) + c_emb[0]) * has_c1
                c_s2 = (pooled[:, 6].to(dtype=p_dt) + c_emb[1]) * has_c2
                c_s3 = (pooled[:, 7].to(dtype=p_dt) + c_emb[2]) * has_c3
                c_cr_in = torch.cat(
                    (c_s1, c_s2, c_s3, has_c1, has_c2, has_c3, torch.log1p(c_cnt).to(dtype=p_dt)),
                    dim=-1,
                )
                z_c = z_c + self.c_core_rel_fuse(c_cr_in) * has_c1 * pfr_c_scale.to(
                    dtype=p_dt
                ).unsqueeze(-1)
                return z_n, z_c

            if (
                self.pfr_pos_mode == "exp_decay_hbond"
                and self.n_decay_raw is not None
                and self.c_decay_raw is not None
                and self.n_exp_hbond_fuse is not None
                and self.c_exp_hbond_fuse is not None
            ):
                # 3 learned continuous exponential-decay rim kernels + explicit P-1 / P10 H-bond!
                lam_n = F.softplus(self.n_decay_raw.float()).clamp(0.02, 4.0)  # (3,)
                lam_c = F.softplus(self.c_decay_raw.float()).clamp(0.02, 4.0)  # (3,)
                dn_off = (dist_n_raw - 1.0).clamp_min(0.0)
                dc_off = (dist_c_raw - 1.0).clamp_min(0.0)
                nm_f = n_mask.float()
                cm_f = c_mask.float()
                wn_ms = []
                wc_ms = []
                for k_i in range(3):
                    wn_k = nm_f * torch.exp(-lam_n[k_i] * dn_off)
                    wn_ms.append(
                        (wn_k / wn_k.sum(dim=1, keepdim=True).clamp_min(1e-6)).to(dtype=dt)
                    )
                    wc_k = cm_f * torch.exp(-lam_c[k_i] * dc_off)
                    wc_ms.append(
                        (wc_k / wc_k.sum(dim=1, keepdim=True).clamp_min(1e-6)).to(dtype=dt)
                    )
                w_pm1 = (n_mask & ((dist_n_raw - 1.0).abs() < 0.5)).to(dtype=dt)
                w_p10 = (c_mask & ((dist_c_raw - 1.0).abs() < 0.5)).to(dtype=dt)
                templates = torch.stack(
                    (
                        w_n_norm,
                        w_c_norm,
                        wn_ms[0],
                        wn_ms[1],
                        wn_ms[2],
                        w_pm1,
                        wc_ms[0],
                        wc_ms[1],
                        wc_ms[2],
                        w_p10,
                    ),
                    dim=1,
                )
                pooled = layout.project(p_rim, templates)
                fin_fn = (
                    self._compiled_finalize
                    if self._compiled_finalize is not None
                    else self._finalize_pfr_impl
                )
                z_n, z_c = fin_fn(
                    pooled[:, 0], pooled[:, 1], n_cnt, c_cnt, pfr_n_scale, pfr_c_scale
                )
                p_dt = z_n.dtype
                has_n1 = (n_cnt >= 0.5).to(dtype=p_dt)
                has_c1 = (c_cnt >= 0.5).to(dtype=p_dt)
                n_hb_in = torch.cat(
                    (
                        pooled[:, 2].to(dtype=p_dt) * has_n1,
                        pooled[:, 3].to(dtype=p_dt) * has_n1,
                        pooled[:, 4].to(dtype=p_dt) * has_n1,
                        pooled[:, 5].to(dtype=p_dt) * has_n1,
                        has_n1,
                        torch.log1p(n_cnt).to(dtype=p_dt),
                    ),
                    dim=-1,
                )
                z_n = z_n + self.n_exp_hbond_fuse(n_hb_in) * has_n1 * pfr_n_scale.to(
                    dtype=p_dt
                ).unsqueeze(-1)
                c_hb_in = torch.cat(
                    (
                        pooled[:, 6].to(dtype=p_dt) * has_c1,
                        pooled[:, 7].to(dtype=p_dt) * has_c1,
                        pooled[:, 8].to(dtype=p_dt) * has_c1,
                        pooled[:, 9].to(dtype=p_dt) * has_c1,
                        has_c1,
                        torch.log1p(c_cnt).to(dtype=p_dt),
                    ),
                    dim=-1,
                )
                z_c = z_c + self.c_exp_hbond_fuse(c_hb_in) * has_c1 * pfr_c_scale.to(
                    dtype=p_dt
                ).unsqueeze(-1)
                return z_n, z_c

            pooled = layout.project(p_rim, torch.stack((w_n_norm, w_c_norm), dim=1))
            fin_fn = (
                self._compiled_finalize
                if self._compiled_finalize is not None
                else self._finalize_pfr_impl
            )
            return fin_fn(pooled[:, 0], pooled[:, 1], n_cnt, c_cnt, pfr_n_scale, pfr_c_scale)

        # Custom callers can supply arbitrary spans outside the shared templates.
        has_n = (n_cnt > 0.5).to(dtype=dt)
        has_c = (c_cnt > 0.5).to(dtype=dt)
        n_len_emb = self.n_dist_proj(torch.log1p(n_cnt).to(dtype=dt))
        c_len_emb = self.c_dist_proj(torch.log1p(c_cnt).to(dtype=dt))
        n_c = c_pair_t.size(0)
        cs = 2048
        zn_parts: list[torch.Tensor] = []
        zc_parts: list[torch.Tensor] = []
        for s0 in range(0, n_c, cs):
            s1 = min(n_c, s0 + cs)
            pr_ch = p_rim.index_select(0, c_pair_t[s0:s1])  # (cs, L, d)
            zn_raw = torch.bmm(w_n_norm[s0:s1].unsqueeze(1), pr_ch).squeeze(1)
            zc_raw = torch.bmm(w_c_norm[s0:s1].unsqueeze(1), pr_ch).squeeze(1)
            zn_parts.append(self.n_fuse(zn_raw))
            zc_parts.append(self.c_fuse(zc_raw))
        z_n = (torch.cat(zn_parts, dim=0) + n_len_emb) * has_n * pfr_n_scale.unsqueeze(-1)
        z_c = (torch.cat(zc_parts, dim=0) + c_len_emb) * has_c * pfr_c_scale.unsqueeze(-1)
        return z_n, z_c


class BidirectionalInducedFitBlock(nn.Module):
    """One round of bidirectional Peptide <-> MHC cross-attention + 4-role feedback (#234)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.dh = d_model // self.n_heads
        # Peptide -> MHC cross-attention
        self.p_q_norm = nn.LayerNorm(d_model)
        self.m_kv_norm = nn.LayerNorm(d_model)
        self.p_to_m_q = nn.Linear(d_model, d_model)
        self.p_to_m_kv = nn.Linear(d_model, 2 * d_model)
        self.p_to_m_out = nn.Linear(d_model, d_model)
        # MHC -> Peptide cross-attention (true induced fit!)
        self.m_q_norm = nn.LayerNorm(d_model)
        self.p_kv_norm = nn.LayerNorm(d_model)
        self.m_to_p_q = nn.Linear(d_model, d_model)
        self.m_to_p_kv = nn.Linear(d_model, 2 * d_model)
        self.m_to_p_out = nn.Linear(d_model, d_model)
        # Intermediate 4-role {N_PFR, Core, Bulge, C_PFR} occupancy feedback into MHC groove
        self.role_head = nn.Linear(d_model, 4)
        role_out = nn.Linear(d_model, d_model)
        self.role_to_mhc = nn.Sequential(
            nn.LayerNorm(4 * d_model),
            nn.Linear(4 * d_model, d_model),
            nn.GELU(),
            role_out,
        )
        nn.init.normal_(role_out.weight, std=0.01)
        nn.init.zeros_(role_out.bias)
        # Peptide RoPE self-attention + MHC FFN
        self.pep_rope_sa = RoPESelfAttentionBlock(d_model, n_heads, d_ff, dropout=dropout)
        self.m_ffn_norm = nn.LayerNorm(d_model)
        self.m_w_gate = nn.Linear(d_model, d_ff)
        self.m_w_up = nn.Linear(d_model, d_ff)
        self.m_w_down = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        h_p: torch.Tensor,
        h_m: torch.Tensor,
        p_pad_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bs, l_len, d = h_p.shape
        k_len = h_m.size(1)
        p_valid = (~p_pad_mask).to(dtype=h_p.dtype).unsqueeze(-1)

        # 1. Peptide attends to MHC groove
        qp = (
            self.p_to_m_q(self.p_q_norm(h_p)).view(bs, l_len, self.n_heads, self.dh).transpose(1, 2)
        )
        km, vm = self.p_to_m_kv(self.m_kv_norm(h_m)).chunk(2, dim=-1)
        km = km.view(bs, k_len, self.n_heads, self.dh).transpose(1, 2)
        vm = vm.view(bs, k_len, self.n_heads, self.dh).transpose(1, 2)
        xa_p = F.scaled_dot_product_attention(
            qp, km, vm, dropout_p=self.drop.p if self.training else 0.0
        )
        h_p = (
            h_p + self.drop(self.p_to_m_out(xa_p.transpose(1, 2).reshape(bs, l_len, d)))
        ) * p_valid

        # 2. Peptide RoPE self-attention
        h_p = self.pep_rope_sa(h_p, p_pad_mask)

        # 3. MHC groove attends back to Peptide (induced fit!) + role occupancy feedback
        qm = (
            self.m_to_p_q(self.m_q_norm(h_m)).view(bs, k_len, self.n_heads, self.dh).transpose(1, 2)
        )
        kp, vp = self.m_to_p_kv(self.p_kv_norm(h_p)).chunk(2, dim=-1)
        kp = kp.view(bs, l_len, self.n_heads, self.dh).transpose(1, 2)
        vp = vp.view(bs, l_len, self.n_heads, self.dh).transpose(1, 2)
        p_attn_mask = (~p_pad_mask).view(bs, 1, 1, l_len)
        xa_m = F.scaled_dot_product_attention(
            qm, kp, vp, attn_mask=p_attn_mask, dropout_p=self.drop.p if self.training else 0.0
        )
        h_m = h_m + self.drop(self.m_to_p_out(xa_m.transpose(1, 2).reshape(bs, k_len, d)))

        role_logits = self.role_head(h_p).float()
        role_probs = F.softmax(role_logits, dim=-1).to(dtype=h_p.dtype) * p_valid  # (P, L, 4)
        role_denom = role_probs.sum(dim=1, keepdim=True).clamp_min(1e-5)  # (P, 1, 4)
        role_summaries = torch.einsum("plr,pld->prd", role_probs / role_denom, h_p).reshape(
            bs, 4 * d
        )
        h_m = h_m + self.role_to_mhc(role_summaries).unsqueeze(1)

        mn = self.m_ffn_norm(h_m)
        h_m = h_m + self.drop(self.m_w_down(F.silu(self.m_w_gate(mn)) * self.m_w_up(mn)))
        return h_p, h_m


class PairformerLayer(nn.Module):
    """Co-evolving Single + 2D Pair track layer inspired by AlphaFold3 / Boltz (#233).

    Updates:
      1. Pair-biased bidirectional cross-attention: ``h_p <-> h_m`` biased by ``proj(Z)``,
      2. Shift-equivariant peptide RoPE self-attention on ``h_p``,
      3. Outer-product pair update ``(h_p[i], h_m[j]) -> Z[i, j]`` + diagonal/axial 2D depthwise
         conv over ``Z [P, L, K, d_pair]`` (propagating coherent diagonal pocket alignments while
         allowing bulges/skips in ``O(P * L * K * d_pair)``) + pair FFN,
      4. Optional intermediate 12-role distribution feedback into both ``h_p`` and ``h_m``.
    """

    def __init__(
        self,
        d_model: int,
        d_pair: int,
        n_heads: int,
        d_ff: int,
        *,
        dropout: float = 0.1,
        use_role_feedback: bool = True,
        n_grid: int | None = None,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_pair = int(d_pair)
        self.n_heads = int(n_heads)
        self.dh = d_model // self.n_heads
        self.use_role_feedback = bool(use_role_feedback)
        # Precompute static K->multiple-of-8 SDPA padding (e.g. K=87 -> +1 = 88) as a plain Python
        # int so TorchDynamo never creates SymInt `% 8` guard branches under dynamic=True!
        self._sdpa_k_pad: int = (-int(n_grid)) % 8 if n_grid is not None else 0

        # Pair bias projections (L x K -> n_heads)
        self.z_norm = nn.LayerNorm(d_pair)
        self.z_to_bias_p2m = nn.Linear(d_pair, n_heads, bias=False)
        self.z_to_bias_m2p = nn.Linear(d_pair, n_heads, bias=False)

        # Peptide -> MHC pair-biased attention
        self.p_q_norm = nn.LayerNorm(d_model)
        self.m_kv_norm = nn.LayerNorm(d_model)
        self.p2m_q = nn.Linear(d_model, d_model)
        self.p2m_kv = nn.Linear(d_model, 2 * d_model)
        self.p2m_out = nn.Linear(d_model, d_model)

        # MHC -> Peptide pair-biased attention (true induced fit!)
        self.m_q_norm = nn.LayerNorm(d_model)
        self.p_kv_norm = nn.LayerNorm(d_model)
        self.m2p_q = nn.Linear(d_model, d_model)
        self.m2p_kv = nn.Linear(d_model, 2 * d_model)
        self.m2p_out = nn.Linear(d_model, d_model)

        # Peptide RoPE SA + MHC FFN
        self.pep_sa = RoPESelfAttentionBlock(d_model, n_heads, d_ff, dropout=dropout)
        self.m_ffn_norm = nn.LayerNorm(d_model)
        self.m_w_gate = nn.Linear(d_model, d_ff)
        self.m_w_up = nn.Linear(d_model, d_ff)
        self.m_w_down = nn.Linear(d_ff, d_model)

        # Pair track update: low-rank outer product + 2D depthwise diagonal/axial conv + FFN
        self.op_p = nn.Linear(d_model, d_pair)
        self.op_m = nn.Linear(d_model, d_pair)
        self.z_conv_dw = nn.Conv2d(
            d_pair, d_pair, kernel_size=(3, 5), padding=(1, 2), groups=d_pair
        )
        self.z_conv_pw = nn.Conv2d(d_pair, d_pair, kernel_size=1)
        self.z_ffn_norm = nn.LayerNorm(d_pair)
        self.z_ffn = nn.Sequential(
            nn.Linear(d_pair, 2 * d_pair),
            nn.GELU(),
            nn.Linear(2 * d_pair, d_pair),
        )

        # Optional 12-role intermediate refinement feedback
        if self.use_role_feedback:
            self.role_logits_head = nn.Linear(d_model + d_pair, len(BINDING_ROLE_NAMES))
            self.role_to_pep = nn.Linear(len(BINDING_ROLE_NAMES), d_model, bias=False)
            self.role_to_mhc = nn.Linear(len(BINDING_ROLE_NAMES), d_model, bias=False)
            nn.init.normal_(self.role_to_pep.weight, std=0.01)
            nn.init.normal_(self.role_to_mhc.weight, std=0.01)
        else:
            self.role_logits_head = None
            self.role_to_pep = None
            self.role_to_mhc = None

        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        h_p: torch.Tensor,
        h_m: torch.Tensor,
        z_pair: torch.Tensor,
        p_pad_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bs, l_len, d = h_p.shape
        k_len = h_m.size(1)
        dt = h_p.dtype
        p_valid = (~p_pad_mask).to(dtype=dt).unsqueeze(-1)  # (P, L, 1)
        z_valid = p_valid.unsqueeze(-1)  # (P, L, 1, 1)

        zn = self.z_norm(z_pair)
        bias_p2m = self.z_to_bias_p2m(zn).permute(0, 3, 1, 2).contiguous()  # (P, H, L, K)
        bias_m2p = self.z_to_bias_m2p(zn).permute(0, 3, 2, 1).contiguous()  # (P, H, K, L)

        neg_inf = torch.finfo(dt).min / 4.0
        # 1. Peptide -> MHC pair-biased cross-attention (static K=87 -> 88 Cutlass SDPA alignment)
        qp = self.p2m_q(self.p_q_norm(h_p)).view(bs, l_len, self.n_heads, self.dh).transpose(1, 2)
        km, vm = self.p2m_kv(self.m_kv_norm(h_m)).chunk(2, dim=-1)
        km = km.view(bs, k_len, self.n_heads, self.dh).transpose(1, 2)
        vm = vm.view(bs, k_len, self.n_heads, self.dh).transpose(1, 2)
        if self._sdpa_k_pad > 0:
            km_sd = F.pad(km, (0, 0, 0, self._sdpa_k_pad), value=0.0)
            vm_sd = F.pad(vm, (0, 0, 0, self._sdpa_k_pad), value=0.0)
            bias_p2m_sd = F.pad(bias_p2m, (0, self._sdpa_k_pad), value=neg_inf)
        else:
            km_sd, vm_sd, bias_p2m_sd = km, vm, bias_p2m
        xa_p = F.scaled_dot_product_attention(
            qp, km_sd, vm_sd, attn_mask=bias_p2m_sd, dropout_p=self.drop.p if self.training else 0.0
        )
        h_p = (h_p + self.drop(self.p2m_out(xa_p.transpose(1, 2).reshape(bs, l_len, d)))) * p_valid

        # 2. Shift-equivariant peptide RoPE self-attention
        h_p = self.pep_sa(h_p, p_pad_mask)

        # 3. MHC -> Peptide pair-biased cross-attention (L is pre-padded to {16,24,32,40} upstream)
        qm = self.m2p_q(self.m_q_norm(h_m)).view(bs, k_len, self.n_heads, self.dh).transpose(1, 2)
        kp, vp = self.m2p_kv(self.p_kv_norm(h_p)).chunk(2, dim=-1)
        kp = kp.view(bs, l_len, self.n_heads, self.dh).transpose(1, 2)
        vp = vp.view(bs, l_len, self.n_heads, self.dh).transpose(1, 2)
        m2p_mask = bias_m2p.masked_fill(p_pad_mask.view(bs, 1, 1, l_len), neg_inf)
        xa_m = F.scaled_dot_product_attention(
            qm, kp, vp, attn_mask=m2p_mask, dropout_p=self.drop.p if self.training else 0.0
        )
        h_m = h_m + self.drop(self.m2p_out(xa_m.transpose(1, 2).reshape(bs, k_len, d)))
        mn = self.m_ffn_norm(h_m)
        h_m = h_m + self.drop(self.m_w_down(F.silu(self.m_w_gate(mn)) * self.m_w_up(mn)))

        # 4. Pair track update: outer-product + 2D diagonal/axial conv + FFN
        op = self.op_p(h_p).unsqueeze(2) * self.op_m(h_m).unsqueeze(1)  # (P, L, K, d_pair)
        z_cur = (z_pair + self.drop(op * (1.0 / math.sqrt(float(self.d_pair))))) * z_valid
        zt = z_cur.permute(0, 3, 1, 2).contiguous()  # (P, d_pair, L, K)
        z_conv = self.z_conv_pw(F.gelu(self.z_conv_dw(zt))).permute(0, 2, 3, 1)
        z_cur = (z_cur + self.drop(z_conv)) * z_valid
        z_cur = (z_cur + self.drop(self.z_ffn(self.z_ffn_norm(z_cur)))) * z_valid

        # 5. Intermediate 12-role feedback into both chains
        if (
            self.use_role_feedback
            and self.role_logits_head is not None
            and self.role_to_pep is not None
            and self.role_to_mhc is not None
        ):
            # Contact-pooled pair summary per peptide residue
            c_w = F.softmax(z_cur.mean(dim=-1).float(), dim=-1).to(dtype=dt)  # (P, L, K)
            z_p_sum = torch.einsum("plk,plkd->pld", c_w, z_cur)  # (P, L, d_pair)
            r_probs = (
                F.softmax(
                    self.role_logits_head(torch.cat((h_p, z_p_sum), dim=-1)).float(), dim=-1
                ).to(dtype=dt)
                * p_valid
            )  # (P, L, 12)
            h_p = (h_p + self.role_to_pep(r_probs)) * p_valid
            # Project role occupancy across contact matrix onto MHC groove slots
            m_role = torch.einsum("plk,plr->pkr", c_w, r_probs)  # (P, K, 12)
            h_m = h_m + self.role_to_mhc(m_role)

        return h_p, h_m, z_cur


def _safe_logsumexp(x: torch.Tensor, dim: int, neg_inf: float = -1e9) -> torch.Tensor:
    """Exact logsumexp over reachable entries (``> -1e8``) with zero NaN/precision loss."""
    valid = x > -1e8
    m = torch.where(valid, x, torch.full_like(x, neg_inf)).amax(dim=dim, keepdim=True)
    all_inf = m <= -1e8
    m_safe = torch.where(all_inf, torch.zeros_like(m), m)
    shifted = torch.where(valid, x - m_safe, torch.zeros_like(x))
    s = (torch.exp(shifted) * valid.float()).sum(dim=dim, keepdim=True)
    out = m_safe + torch.log(s.clamp_min(1e-38))
    return torch.where(all_inf, torch.full_like(out, neg_inf), out).squeeze(dim)


class LogSemiringMatmul(nn.Module):
    """Fusable log-semiring matrix product ``C[i, j] = logsumexp_k(X[i, k] + Y[k, j])``.

    Compiles once under ``torch.compile(dynamic=True)`` in <1.5 s and powers the O(log L)
    parallel prefix/suffix scan in ``MonotoneAlignmentDP`` with zero recompiles across any
    ``(B, L)``.
    """

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        neg_inf = -1e9
        s = (x.unsqueeze(-1) + y.unsqueeze(-3)).clamp_min(neg_inf)
        m = s.amax(dim=-2)
        valid = m > -1e8
        m_safe = torch.where(valid, m, torch.zeros_like(m))
        diff = (s - m_safe.unsqueeze(-2)).clamp_min(-80.0)
        lse = m_safe + torch.log(torch.exp(diff).sum(dim=-2).clamp_min(1e-30))
        return torch.where(valid, lse, torch.full_like(m, neg_inf))


def _monotone_dp_parallel_core(
    emissions: torch.Tensor,
    transitions: torch.Tensor,
    pep_lens: torch.Tensor,
    *,
    start_log_prior: torch.Tensor,
    accept_log_prior: torch.Tensor,
    log_matmul_fn: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact O(log L) parallel log-semiring prefix/suffix Forward-Backward DP."""
    em = emissions.float()
    tr = transitions.float()
    sp = start_log_prior.float()
    ap = accept_log_prior.float()
    bs, max_l, n_s = em.shape
    dev = em.device
    neg_inf = -1e9

    a0 = torch.where(sp > -1e8, sp + em[:, 0, :], torch.full_like(sp, neg_inf))
    if max_l == 1:
        alpha = a0.unsqueeze(1)
        beta = ap.unsqueeze(1)
    else:
        n_steps = max_l - 1
        t_idx = torch.arange(1, max_l, device=dev).unsqueeze(0)
        active = (t_idx < pep_lens.unsqueeze(1)).unsqueeze(-1).unsqueeze(-1)
        eye = torch.eye(n_s, device=dev, dtype=torch.bool)
        i_log = torch.where(
            eye,
            torch.zeros((n_s, n_s), device=dev, dtype=torch.float32),
            torch.full((n_s, n_s), neg_inf, device=dev, dtype=torch.float32),
        )
        step_raw = torch.where(
            tr.unsqueeze(1) > -1e8,
            tr.unsqueeze(1) + em[:, 1:, :].unsqueeze(2),
            torch.full((bs, n_steps, n_s, n_s), neg_inf, device=dev, dtype=torch.float32),
        )
        a_mat = torch.where(active, step_raw, i_log.view(1, 1, n_s, n_s))

        # Inclusive forward prefix scan: P[:, k] = A[0] (x) ... (x) A[k] in ceil(log2(L)) steps
        p_mat = a_mat
        stride = 1
        while stride < n_steps:
            comb = log_matmul_fn(p_mat[:, :-stride], p_mat[:, stride:])
            p_mat = torch.cat((p_mat[:, :stride], comb), dim=1)
            stride <<= 1

        s_f = (a0.view(bs, 1, n_s, 1) + p_mat).clamp_min(neg_inf)
        mf = s_f.amax(dim=2)
        vf = mf > -1e8
        mf_s = torch.where(vf, mf, torch.zeros_like(mf))
        a_rest = torch.where(
            vf,
            mf_s
            + torch.log(
                torch.exp((s_f - mf_s.unsqueeze(2)).clamp_min(-80.0)).sum(dim=2).clamp_min(1e-30)
            ),
            torch.full_like(mf, neg_inf),
        )
        alpha = torch.cat((a0.unsqueeze(1), a_rest), dim=1)

        # Inclusive backward suffix scan: Q[:, k] = A[k] (x) ... (x) A[N-1] in ceil(log2(L)) steps
        q_mat = a_mat
        stride = 1
        while stride < n_steps:
            comb = log_matmul_fn(q_mat[:, :-stride], q_mat[:, stride:])
            q_mat = torch.cat((comb, q_mat[:, -stride:]), dim=1)
            stride <<= 1

        s_b = (q_mat + ap.view(bs, 1, 1, n_s)).clamp_min(neg_inf)
        mb = s_b.amax(dim=3)
        vb = mb > -1e8
        mb_s = torch.where(vb, mb, torch.zeros_like(mb))
        b_head = torch.where(
            vb,
            mb_s
            + torch.log(
                torch.exp((s_b - mb_s.unsqueeze(3)).clamp_min(-80.0)).sum(dim=3).clamp_min(1e-30)
            ),
            torch.full_like(mb, neg_inf),
        )
        beta = torch.cat((b_head, ap.unsqueeze(1)), dim=1)

    a_last = alpha[:, -1, :]
    end_ok = (a_last > -1e8) & (ap > -1e8)
    end_scores = torch.where(end_ok, a_last + ap, torch.full_like(a_last, neg_inf))
    me = end_scores.amax(dim=-1)
    ve = me > -1e8
    me_s = torch.where(ve, me, torch.zeros_like(me))
    log_z = torch.where(
        ve,
        me_s
        + torch.log(
            torch.exp((end_scores - me_s.unsqueeze(-1)).clamp_min(-80.0))
            .sum(dim=-1)
            .clamp_min(1e-30)
        ),
        torch.full_like(me, neg_inf),
    )

    pos_grid = torch.arange(max_l, device=dev).unsqueeze(0)
    valid_mask = (pos_grid < pep_lens.unsqueeze(1)).unsqueeze(-1)
    valid_state = valid_mask & (alpha > -1e8) & (beta > -1e8) & (log_z.view(bs, 1, 1) > -1e8)
    raw_log_g = torch.where(
        valid_state,
        alpha + beta - log_z.view(bs, 1, 1),
        torch.zeros_like(alpha),
    )
    unnorm_g = torch.exp(raw_log_g.clamp(-80.0, 20.0)) * valid_state.float()
    gamma_13 = unnorm_g / unnorm_g.sum(dim=-1, keepdim=True).clamp_min(1e-12) * valid_mask.float()

    # Vectorized 13 internal states -> 12 public roles (Bulge_45 [5] + Bulge_56 [7] -> Bulge [10])
    g_bulge = gamma_13[:, :, 5:6] + gamma_13[:, :, 7:8]
    gamma_12 = torch.cat(
        (
            gamma_13[:, :, 0:5],
            gamma_13[:, :, 6:7],
            gamma_13[:, :, 8:12],
            g_bulge,
            gamma_13[:, :, 12:13],
        ),
        dim=-1,
    )
    return log_z, gamma_13, gamma_12


_DEFAULT_LOG_MATMUL = LogSemiringMatmul()


def monotone_alignment_forward_backward(
    emissions: torch.Tensor,
    transitions: torch.Tensor,
    pep_lens: torch.Tensor,
    *,
    start_log_prior: torch.Tensor,
    accept_log_prior: torch.Tensor,
    log_matmul_fn: Any | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact differentiable log-space Forward-Backward DP over the 13-state monotone DAG (#233).

    Uses an exact O(log L) parallel log-semiring prefix/suffix scan (4-6 vectorized steps for
    L <= 40 instead of 2*L sequential Python iterations), sub-chunking along the batch axis when
    ``B * (L - 1) > 40960`` so temporary scan tensors stay under ~360 MB.
    """
    fn = _DEFAULT_LOG_MATMUL if log_matmul_fn is None else log_matmul_fn
    bs, max_l, _ = emissions.shape
    n_steps = max(1, max_l - 1)
    max_bs = max(64, 40960 // n_steps)
    if bs <= max_bs:
        return _monotone_dp_parallel_core(
            emissions,
            transitions,
            pep_lens,
            start_log_prior=start_log_prior,
            accept_log_prior=accept_log_prior,
            log_matmul_fn=fn,
        )
    lz_p: list[torch.Tensor] = []
    g13_p: list[torch.Tensor] = []
    g12_p: list[torch.Tensor] = []
    for s0 in range(0, bs, max_bs):
        s1 = min(bs, s0 + max_bs)
        lz_c, g13_c, g12_c = _monotone_dp_parallel_core(
            emissions[s0:s1],
            transitions[s0:s1],
            pep_lens[s0:s1],
            start_log_prior=start_log_prior[s0:s1],
            accept_log_prior=accept_log_prior[s0:s1],
            log_matmul_fn=fn,
        )
        lz_p.append(lz_c)
        g13_p.append(g13_c)
        g12_p.append(g12_c)
    return torch.cat(lz_p, dim=0), torch.cat(g13_p, dim=0), torch.cat(g12_p, dim=0)


class MonotoneAlignmentDP(nn.Module):
    """Parameter-free parallel-scan Forward-Backward DP module with compilable ``log_matmul``."""

    def __init__(self) -> None:
        super().__init__()
        self.log_matmul = LogSemiringMatmul()

    def forward(
        self,
        emissions: torch.Tensor,
        transitions: torch.Tensor,
        pep_lens: torch.Tensor,
        start_log_prior: torch.Tensor,
        accept_log_prior: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return monotone_alignment_forward_backward(
            emissions,
            transitions,
            pep_lens,
            start_log_prior=start_log_prior,
            accept_log_prior=accept_log_prior,
            log_matmul_fn=self.log_matmul,
        )


def _build_monotone_transition_matrices(
    kappa_n: torch.Tensor,
    kappa_c: torch.Tensor,
    gamma_short: torch.Tensor,
    gamma_long: torch.Tensor,
    extra_deltas: torch.Tensor,
    *,
    exact_equilibrium_partition: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build groove-conditioned ``(transitions [P,13,13], start_prior, accept_prior)``.

    Zero class labels: closed grooves (large ``kappa_n/kappa_c``) strongly penalize ``N_PFR`` and
    ``C_PFR`` overhangs and permit central bulges, whereas open grooves (``kappa ~ 0``, large
    ``gamma_long``) permit unconstrained PFRs and favor canonical 9-mer cores.
    """
    bs = kappa_n.size(0)
    dev = kappa_n.device
    neg_inf = -1e9
    tr = torch.full((bs, _DP_NUM_STATES, _DP_NUM_STATES), neg_inf, device=dev, dtype=torch.float32)

    kn = kappa_n.float().clamp(0.0, 25.0)
    kc = kappa_c.float().clamp(0.0, 25.0)
    gs = gamma_short.float().clamp(0.0, 25.0)
    gl = gamma_long.float().clamp(0.0, 25.0)
    ed = 0.5 * torch.tanh(extra_deltas.float())  # (P, 8) fine learned adjustments

    if exact_equilibrium_partition:
        # Exact thermodynamic scaling in natural-log units (beta_phys = ln 10):
        # Open grooves (kn == 0, kc == 0) pay EXACT 0.0 per overhanging residue -> length-invariant
        # log_Z across 8-mers through 40-mers, zero wall-closing gradient from long non-binders!
        beta_phys = math.log(10.0)
        pen_n = beta_phys * 5.0 * torch.tanh((0.50 * kn) / 5.0)
        pen_c = beta_phys * 5.0 * torch.tanh((0.50 * kc) / 5.0)
        pen_gl = beta_phys * 2.5 * torch.tanh((0.25 * gl) / 2.5)
        pen_gs = beta_phys * 2.5 * torch.tanh((0.30 * gs) / 2.5)

        tr[:, 0, 0] = -pen_n
        tr[:, 0, 1] = 0.0
        tr[:, 1, 2] = 0.0
        tr[:, 2, 3] = 0.0
        tr[:, 3, 4] = 0.0
        tr[:, 4, 5] = -pen_gl + ed[:, 1]
        tr[:, 4, 6] = 0.0
        tr[:, 4, 8] = -pen_gs + ed[:, 2]
        tr[:, 5, 5] = -pen_gl + ed[:, 3]
        tr[:, 5, 6] = 0.0
        tr[:, 5, 8] = -0.5 * pen_gs + ed[:, 4]
        tr[:, 6, 7] = -pen_gl + ed[:, 5]
        tr[:, 6, 8] = 0.0
        tr[:, 7, 7] = -pen_gl + ed[:, 6]
        tr[:, 7, 8] = 0.0
        tr[:, 8, 9] = 0.0
        tr[:, 9, 10] = 0.0
        tr[:, 10, 11] = 0.0
        tr[:, 11, 12] = -pen_c
        tr[:, 12, 12] = -pen_c

        short_pen = -(25.0 + 0.5 * gs)
        tr[:, 1, 3] = short_pen
        tr[:, 2, 4] = short_pen
        tr[:, 3, 6] = short_pen
        tr[:, 3, 8] = 1.5 * short_pen
        tr[:, 8, 10] = short_pen
        tr[:, 8, 11] = short_pen
        tr[:, 9, 11] = short_pen

        start_prior = torch.full((bs, _DP_NUM_STATES), neg_inf, device=dev, dtype=torch.float32)
        start_prior[:, 0] = -pen_n
        start_prior[:, 1] = 0.0

        accept_prior = torch.full((bs, _DP_NUM_STATES), neg_inf, device=dev, dtype=torch.float32)
        accept_prior[:, 11] = 0.0
        accept_prior[:, 12] = 0.0
        return tr, start_prior, accept_prior

    # 0: N_PFR -> 0 (stay N_PFR, penalized by kappa_n), 0 -> 1 (enter P1)
    tr[:, 0, 0] = -0.35 * kn + ed[:, 0]
    tr[:, 0, 1] = 0.0
    # 1->2->3->4 canonical P1..P4 backbone
    tr[:, 1, 2] = 0.0
    tr[:, 2, 3] = 0.0
    tr[:, 3, 4] = 0.0
    # 4 (P4) -> 5 (Bulge_45), 4 -> 6 (P5), 4 -> 8 (8-mer skip P5!)
    tr[:, 4, 5] = -0.25 * gl + ed[:, 1]
    tr[:, 4, 6] = 0.0
    tr[:, 4, 8] = -0.30 * gs + ed[:, 2]
    # 5 (Bulge_45) -> 5 (extend bulge), 5 -> 6 (enter P5), 5 -> 8 (enter P6)
    tr[:, 5, 5] = -0.25 * gl + ed[:, 3]
    tr[:, 5, 6] = 0.0
    tr[:, 5, 8] = -0.15 * gs + ed[:, 4]
    # 6 (P5) -> 7 (Bulge_56), 6 -> 8 (P6)
    tr[:, 6, 7] = -0.25 * gl + ed[:, 5]
    tr[:, 6, 8] = 0.0
    # 7 (Bulge_56) -> 7 (extend bulge), 7 -> 8 (P6)
    tr[:, 7, 7] = -0.25 * gl + ed[:, 6]
    tr[:, 7, 8] = 0.0
    # 8->9->10->11 canonical P6..P9 backbone
    tr[:, 8, 9] = 0.0
    tr[:, 9, 10] = 0.0
    tr[:, 10, 11] = 0.0
    # 11 (P9) -> 12 (C_PFR), 12 -> 12 (extend C_PFR, penalized by kappa_c)
    tr[:, 11, 12] = -0.35 * kc + ed[:, 7]
    tr[:, 12, 12] = -0.35 * kc + ed[:, 7]

    # Ultra-short peptide (L=4..7) safety skips with steep stretch penalty so log_Z is ALWAYS
    # finite on rare ultra-short peptides while contributing <1e-18 on canonical L>=8 binders.
    short_pen = -(25.0 + 0.5 * gs)
    tr[:, 1, 3] = short_pen
    tr[:, 2, 4] = short_pen
    tr[:, 3, 6] = short_pen
    tr[:, 3, 8] = 1.5 * short_pen
    tr[:, 8, 10] = short_pen
    tr[:, 8, 11] = short_pen
    tr[:, 9, 11] = short_pen

    start_prior = torch.full((bs, _DP_NUM_STATES), neg_inf, device=dev, dtype=torch.float32)
    start_prior[:, 0] = -0.35 * kn  # start in N_PFR
    start_prior[:, 1] = 0.0  # start directly at P1

    accept_prior = torch.full((bs, _DP_NUM_STATES), neg_inf, device=dev, dtype=torch.float32)
    accept_prior[:, 11] = 0.0  # end directly at P9
    accept_prior[:, 12] = 0.0  # end in C_PFR (already paid kappa_c on entry/stay)
    return tr, start_prior, accept_prior


def _build_reg_info_from_p1_probs(
    p1_probs: torch.Tensor,
    pep_lens: Sequence[int],
    *,
    p9_probs: torch.Tensor | None = None,
    core_len_default: int = 9,
    max_core_len: int = 15,
) -> dict[str, Any]:
    """Emit ``reg_info`` compatible with PDB ``core_align``, nested-set KL, and register entropy.

    When ``p9_probs`` is provided (G3/G4 role marginals), decodes the full joint ``(P1, P9)``
    span distribution over valid core lengths ``[min(L, 8), min(L, max_core_len)]`` so bulged
    Class I >=10-mers report their true variable-length span instead of being capped at 9.
    100% vectorized GPU tensor ops (zero per-pair Python loops, zero serial CUDA kernel launches).
    """
    dev = p1_probs.device
    max_l = int(p1_probs.size(1))
    pep_lens_t = torch.tensor(pep_lens, dtype=torch.long, device=dev)
    if p9_probs is not None:
        pos = torch.arange(max_l, dtype=torch.long, device=dev)
        s_grid = pos.view(1, max_l, 1)
        e_grid = pos.view(1, 1, max_l)
        span_len = e_grid - s_grid + 1
        min_clen = pep_lens_t.clamp(max=min(int(core_len_default) - 1, 8)).view(-1, 1, 1)
        max_clen = pep_lens_t.clamp(max=max(int(core_len_default), int(max_core_len))).view(
            -1, 1, 1
        )
        valid_se = (
            (e_grid < pep_lens_t.view(-1, 1, 1)) & (span_len >= min_clen) & (span_len <= max_clen)
        )
        valid_f = valid_se.to(dtype=torch.float32)
        joint_raw = (
            p1_probs.float().clamp_min(1e-8).unsqueeze(2)
            * p9_probs.float().clamp_min(1e-8).unsqueeze(1)
            * valid_f
        )
        probs_3d = joint_raw / joint_raw.sum(dim=(1, 2), keepdim=True).clamp_min(1e-8)
        log_p_3d = probs_3d.clamp_min(1e-8).log() * valid_f

        n_cands = valid_se.sum(dim=(1, 2)).clamp_min(1)
        reg_entropy = -(probs_3d * log_p_3d).sum(dim=(1, 2))
        denom_h = torch.log(n_cands.to(dtype=torch.float32).clamp_min(2.0))
        reg_norm_entropy = torch.where(
            n_cands > 1, reg_entropy / denom_h, torch.zeros_like(reg_entropy)
        )

        nz = valid_se.nonzero(as_tuple=False)  # (N_cand, 3): [pair_idx, start_pos, end_pos]
        cand_pair_ids = nz[:, 0]
        cand_starts = nz[:, 1]
        cand_lens = nz[:, 2] - nz[:, 1] + 1
        cand_probs = probs_3d[valid_se]
        cand_log_probs = log_p_3d[valid_se]
        return {
            "cand_pair_ids": cand_pair_ids,
            "cand_starts": cand_starts,
            "cand_lens": cand_lens,
            "cand_energies": -cand_log_probs,
            "cand_log_probs": cand_log_probs,
            "cand_probs": cand_probs,
            "reg_entropy": reg_entropy,
            "reg_norm_entropy": reg_norm_entropy,
            "cand_counts": n_cands.to(dtype=torch.float32),
        }

    clen = pep_lens_t.clamp(max=int(core_len_default))
    n_starts = (pep_lens_t - clen + 1).clamp(min=1, max=max(1, max_l))
    pos = torch.arange(max_l, dtype=torch.long, device=dev).unsqueeze(0)
    valid = pos < n_starts.unsqueeze(1)  # (P, max_L)
    valid_f = valid.to(dtype=torch.float32)

    probs_raw = p1_probs.float().clamp_min(1e-8) * valid_f
    probs_2d = probs_raw / probs_raw.sum(dim=1, keepdim=True).clamp_min(1e-8)
    log_p_2d = probs_2d.clamp_min(1e-8).log() * valid_f

    reg_entropy = -(probs_2d * log_p_2d).sum(dim=1)
    denom_h = torch.log(n_starts.to(dtype=torch.float32).clamp_min(2.0))
    reg_norm_entropy = torch.where(
        n_starts > 1, reg_entropy / denom_h, torch.zeros_like(reg_entropy)
    )

    nz = valid.nonzero(as_tuple=False)  # (N_cand, 2): [pair_idx, start_pos]
    cand_pair_ids = nz[:, 0]
    cand_starts = nz[:, 1]
    cand_lens = clen.index_select(0, cand_pair_ids)
    cand_probs = probs_2d[valid]
    cand_log_probs = log_p_2d[valid]
    return {
        "cand_pair_ids": cand_pair_ids,
        "cand_starts": cand_starts,
        "cand_lens": cand_lens,
        "cand_energies": -cand_log_probs,
        "cand_log_probs": cand_log_probs,
        "cand_probs": cand_probs,
        "reg_entropy": reg_entropy,
        "reg_norm_entropy": reg_norm_entropy,
        "cand_counts": n_starts.to(dtype=torch.float32),
    }


class PairformerMonotoneDPBindingHead(nn.Module):
    """Design A (``G3``, Recommended Frontier): Iterative Pairformer + Monotone Alignment DP (#233).

    Unifies arbitrary Class I bulges/8-mers/N-C extensions and Class II sliding registers/PFRs
    in one fully vectorized, ``torch.compile``-friendly differentiable physics engine with zero
    pre-enumerated 9-mer slicing, zero Gaussian blurring, and zero per-allele Python loops.
    """

    def __init__(
        self,
        d_model: int,
        *,
        n_grid: int,
        n_heads: int = 4,
        d_ff: int = 512,
        d_pair: int = 32,
        n_layers: int = 3,
        dropout: float = 0.1,
        groove_grid_slots: tuple[tuple[str, int | str], ...] = (),
        boltzmann_em_energy: bool = True,
        exact_equilibrium_partition: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_grid = int(n_grid)
        self.d_pair = int(d_pair)
        self.groove_grid_slots = tuple(groove_grid_slots)
        self.boltzmann_em_energy = bool(boltzmann_em_energy)
        self.exact_equilibrium_partition = bool(exact_equilibrium_partition)

        # Groove structural parameter predictor (matches _SlidingRegisterBindingHead contract!)
        self.groove_grid_geom_proj = nn.Linear(d_model, 1)
        geom_out = nn.Linear(64, 7)
        self.groove_geom_mlp = nn.Sequential(
            nn.LayerNorm(2 * d_model + n_grid),
            nn.Linear(2 * d_model + n_grid, 64),
            nn.GELU(),
            geom_out,
        )
        nn.init.normal_(geom_out.weight, std=0.01)
        nn.init.zeros_(geom_out.bias)
        trans_out = nn.Linear(32, 8)
        self.trans_delta_head = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, 32),
            nn.GELU(),
            trans_out,
        )
        nn.init.normal_(trans_out.weight, std=0.01)
        nn.init.zeros_(trans_out.bias)

        # Rich residue + global + canonical IMGT groove coordinate + 2D pair initializers
        self.dual_term_enc = DualTerminusEncoder(d_model)
        self.groove_coord_proj = nn.Linear(5, d_model)
        self.pep_global_adaln = GlobalSummaryAdaLN(d_model, 3 * d_model)
        self.mhc_global_adaln = GlobalSummaryAdaLN(d_model, 3 * d_model)

        self.pair_init_pep = nn.Linear(d_model, d_pair)
        self.pair_init_mhc = nn.Linear(d_model, d_pair)
        self.pair_raw_pep_emb = nn.Embedding(24, d_pair, padding_idx=0)
        self.pair_raw_mhc_emb = nn.Embedding(24, d_pair, padding_idx=0)
        self.pair_coord_proj = nn.Linear(7 + 5, d_pair)

        # Iterative Pairformer layers
        self.layers = nn.ModuleList(
            [
                PairformerLayer(
                    d_model,
                    d_pair,
                    n_heads,
                    d_ff,
                    dropout=dropout,
                    use_role_feedback=(li < n_layers - 1),
                    n_grid=self.n_grid,
                )
                for li in range(max(1, int(n_layers)))
            ]
        )

        # Contact attention + 13-state emission energies + compiled MonotoneAlignmentDP
        self.contact_logit_head = nn.Linear(d_pair, 1)
        em_out = nn.Linear(d_model // 2, _DP_NUM_STATES)
        nn.init.normal_(em_out.weight, std=0.05)
        nn.init.zeros_(em_out.bias)
        self.emission_head = nn.Sequential(
            nn.LayerNorm(d_model + d_pair),
            nn.Linear(d_model + d_pair, d_model // 2),
            nn.GELU(),
            em_out,
        )
        self.monotone_dp = MonotoneAlignmentDP()

        # Role-weighted binding latent readout z_bind [P, d]
        self.role_pool_proj = nn.Sequential(
            nn.LayerNorm(len(BINDING_ROLE_NAMES) * d_model + d_model),
            nn.Linear(len(BINDING_ROLE_NAMES) * d_model + d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.z_contact_pool = nn.Linear(d_pair, d_model)
        self.out_norm = nn.LayerNorm(d_model)

    def groove_geometry(
        self, g_ctx_u: torch.Tensor, g_grid: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        g_loc = self.groove_grid_geom_proj(g_grid).squeeze(-1)
        raw = self.groove_geom_mlp(torch.cat((g_ctx_u, g_loc), dim=-1)).float()
        kappa_n_raw = 8.0 * torch.tanh(raw[:, 0] / 8.0)
        kappa_c_raw = 8.0 * torch.tanh(raw[:, 1] / 8.0)
        if self.exact_equilibrium_partition:
            kappa_n = F.relu(kappa_n_raw)
            kappa_c = F.relu(kappa_c_raw)
        else:
            kappa_n = F.softplus(kappa_n_raw)
            kappa_c = F.softplus(kappa_c_raw)
        w0 = 3.0 + 10.0 * torch.sigmoid(raw[:, 2])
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
            "open_n_u": torch.sigmoid(-kappa_n_raw),
            "open_c_u": torch.sigmoid(-kappa_c_raw),
        }

    def _run_chunk(
        self,
        p_bank_c: torch.Tensor,
        pep_lens_c: torch.Tensor,
        g_ctx_u: torch.Tensor,
        h_m_u: torch.Tensor,
        g_coords: torch.Tensor,
        al_c: torch.Tensor,
        beta_c: torch.Tensor,
        open_c: torch.Tensor,
        kn_u: torch.Tensor,
        kc_u: torch.Tensor,
        gs_u: torch.Tensor,
        gl_u: torch.Tensor,
        td_u: torch.Tensor,
        *,
        p_raw_c: torch.Tensor | None,
        g_aa_ids: torch.Tensor | None,
        use_ckpt: bool,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        n_c, l_c, d = p_bank_c.shape
        k_len = h_m_u.size(1)
        dev, dt = p_bank_c.device, p_bank_c.dtype
        pos_grid = torch.arange(l_c, dtype=torch.long, device=dev).unsqueeze(0)
        p_pad_mask = pos_grid >= pep_lens_c.unsqueeze(1)
        p_valid = (~p_pad_mask).to(dtype=dt).unsqueeze(-1)

        h_p = (p_bank_c + self.dual_term_enc(pep_lens_c, l_c, open_c, p_valid=p_valid)) * p_valid
        h_m = h_m_u.index_select(0, al_c)
        z_pep_global = (h_p * p_valid).sum(dim=1) / pep_lens_c.to(dtype=dt).clamp_min(
            1.0
        ).unsqueeze(-1)
        cond_global = torch.cat((z_pep_global, g_ctx_u.index_select(0, al_c)), dim=-1)
        h_p = self.pep_global_adaln(h_p, cond_global, valid_mask=p_valid)
        h_m = self.mhc_global_adaln(h_m, cond_global)

        z_pair = (
            self.pair_init_pep(h_p).unsqueeze(2)
            * self.pair_init_mhc(h_m).unsqueeze(1)
            * (1.0 / math.sqrt(float(self.d_pair)))
        )
        if p_raw_c is not None and g_aa_ids is not None:
            pr_e = self.pair_raw_pep_emb(p_raw_c).to(dtype=dt)
            gr_e = self.pair_raw_mhc_emb(g_aa_ids).to(dtype=dt).index_select(0, al_c)
            z_pair = z_pair + (pr_e.unsqueeze(2) * gr_e.unsqueeze(1)) * (
                1.0 / math.sqrt(float(self.d_pair))
            )
        p_dt_feats = compute_dual_terminus_features(pep_lens_c, l_c, dtype=dt)
        coord_pair = torch.cat(
            (
                p_dt_feats.unsqueeze(2).expand(n_c, l_c, k_len, 7),
                g_coords.view(1, 1, k_len, 5).expand(n_c, l_c, k_len, 5),
            ),
            dim=-1,
        )
        z_pair = (z_pair + self.pair_coord_proj(coord_pair)) * p_valid.unsqueeze(-1)

        for layer in self.layers:
            if use_ckpt:
                h_p, h_m, z_pair = _grad_checkpoint(
                    layer, h_p, h_m, z_pair, p_pad_mask, use_reentrant=False
                )
            else:
                h_p, h_m, z_pair = layer(h_p, h_m, z_pair, p_pad_mask)

        contact_logits = self.contact_logit_head(z_pair).squeeze(-1)  # (C, l_c, K)
        contact_attn = F.softmax(contact_logits.float(), dim=-1).to(dtype=dt)
        c_vec = torch.einsum("plk,plkd->pld", contact_attn, z_pair)
        emissions = self.emission_head(torch.cat((h_p, c_vec), dim=-1)).float()

        tr_mat, start_p, accept_p = _build_monotone_transition_matrices(
            kn_u.index_select(0, al_c),
            kc_u.index_select(0, al_c),
            gs_u.index_select(0, al_c),
            gl_u.index_select(0, al_c),
            td_u.index_select(0, al_c),
            exact_equilibrium_partition=self.exact_equilibrium_partition,
        )
        if self.exact_equilibrium_partition:
            # Exact equilibrium DP partition function: zero far-tail PFR emissions (strict length
            # invariance across 8-40mers), pinned universal beta_phys = ln(10), zero detach!
            em_eq = emissions.clone()
            em_eq[:, :, 0] = 0.0
            em_eq[:, :, 12] = 0.0
            beta_phys = math.log(10.0)
            scaled_em = beta_phys * em_eq
            log_z, gamma_13, gamma_12 = self.monotone_dp(
                scaled_em, tr_mat, pep_lens_c, start_p, accept_p
            )
            boltzmann_fe = (-log_z / beta_phys).to(dtype=dt)
        else:
            beta_f = beta_c.float().clamp_min(1e-3)
            scaled_em = beta_f.view(n_c, 1, 1) * emissions
            log_z, gamma_13, gamma_12 = self.monotone_dp(
                scaled_em, tr_mat, pep_lens_c, start_p, accept_p
            )

            if self.boltzmann_em_energy:
                # Length-invariant thermodynamic free energy: sum core+bulge (states 1..11) / 9
                # plus length-normalized PFR mean (exact 0 at overhang==0), avoiding L/9 drift.
                core_em = (gamma_13[:, :, 1:12].detach() * emissions[:, :, 1:12]).sum(
                    dim=(1, 2)
                ) / 9.0
                n_w = gamma_13[:, :, 0].detach()
                c_w = gamma_13[:, :, 12].detach()
                n_em = (n_w * emissions[:, :, 0]).sum(dim=1) / n_w.sum(dim=1).clamp_min(1.0)
                c_em = (c_w * emissions[:, :, 12]).sum(dim=1) / c_w.sum(dim=1).clamp_min(1.0)
                boltzmann_fe = (-(core_em + 0.25 * (n_em + c_em))).to(dtype=dt)
            else:
                boltzmann_fe = (-log_z / (beta_f * pep_lens_c.float().clamp_min(9.0))).to(dtype=dt)

        g12_dt = gamma_12.to(dtype=dt)
        role_den = g12_dt.sum(dim=1, keepdim=True).clamp_min(1e-5)
        role_vecs = torch.einsum("plr,pld->prd", g12_dt / role_den, h_p).reshape(
            n_c, len(BINDING_ROLE_NAMES) * d
        )
        core_occ = g12_dt[:, :, 1:11].sum(dim=-1)
        core_occ_norm = core_occ / core_occ.sum(dim=1, keepdim=True).clamp_min(1e-5)
        z_c_pool = self.z_contact_pool(torch.einsum("pl,pld->pd", core_occ_norm, c_vec))
        z_bind = self.out_norm(self.role_pool_proj(torch.cat((role_vecs, z_c_pool), dim=-1)))
        tcr_surface_w = (gamma_12[:, :, 4:9].sum(dim=-1) + gamma_12[:, :, 10]).to(dtype=dt)
        return z_bind, core_occ_norm, tcr_surface_w, boltzmann_fe, gamma_12, contact_logits, log_z

    def _run_chunk_positional(
        self,
        p_bank_c: torch.Tensor,
        pep_lens_c: torch.Tensor,
        g_ctx_u: torch.Tensor,
        h_m_u: torch.Tensor,
        g_coords: torch.Tensor,
        al_c: torch.Tensor,
        beta_c: torch.Tensor,
        open_c: torch.Tensor,
        kn_u: torch.Tensor,
        kc_u: torch.Tensor,
        gs_u: torch.Tensor,
        gl_u: torch.Tensor,
        td_u: torch.Tensor,
        p_raw_c: torch.Tensor,
        g_aa_ids: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        has_raw = p_raw_c.numel() > 0 and g_aa_ids.numel() > 0
        return self._run_chunk(
            p_bank_c,
            pep_lens_c,
            g_ctx_u,
            h_m_u,
            g_coords,
            al_c,
            beta_c,
            open_c,
            kn_u,
            kc_u,
            gs_u,
            gl_u,
            td_u,
            p_raw_c=p_raw_c if has_raw else None,
            g_aa_ids=g_aa_ids if has_raw else None,
            use_ckpt=False,
        )

    def _exec_chunk(
        self,
        p_bank_c: torch.Tensor,
        pep_lens_c: torch.Tensor,
        g_ctx_u: torch.Tensor,
        h_m_u: torch.Tensor,
        g_coords: torch.Tensor,
        al_c: torch.Tensor,
        beta_c: torch.Tensor,
        open_c: torch.Tensor,
        kn_u: torch.Tensor,
        kc_u: torch.Tensor,
        gs_u: torch.Tensor,
        gl_u: torch.Tensor,
        td_u: torch.Tensor,
        *,
        p_raw_c: torch.Tensor | None,
        g_aa_ids: torch.Tensor | None,
        ckpt_scope: str,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        if ckpt_scope == "full_chunk":
            dev = p_bank_c.device
            empty_raw = torch.empty((0,), dtype=torch.long, device=dev)
            has_raw = p_raw_c is not None and g_aa_ids is not None
            return _grad_checkpoint(
                self._run_chunk_positional,
                p_bank_c,
                pep_lens_c,
                g_ctx_u,
                h_m_u,
                g_coords,
                al_c,
                beta_c,
                open_c,
                kn_u,
                kc_u,
                gs_u,
                gl_u,
                td_u,
                p_raw_c if has_raw and p_raw_c is not None else empty_raw,
                g_aa_ids if has_raw and g_aa_ids is not None else empty_raw,
                use_reentrant=False,
            )
        return self._run_chunk(
            p_bank_c,
            pep_lens_c,
            g_ctx_u,
            h_m_u,
            g_coords,
            al_c,
            beta_c,
            open_c,
            kn_u,
            kc_u,
            gs_u,
            gl_u,
            td_u,
            p_raw_c=p_raw_c,
            g_aa_ids=g_aa_ids,
            use_ckpt=(ckpt_scope == "layers"),
        )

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
        pair_chunk_override: int | None = None,
    ) -> dict[str, Any]:
        n_pairs, max_p, _ = p_bank.shape
        k_len = g_grid.size(1)
        dev, dt = p_bank.device, p_bank.dtype

        pep_lens_list = [len(p) for p in peptides]
        pep_lens_t = torch.tensor(pep_lens_list, dtype=torch.long, device=dev)
        g_u = self.groove_geometry(g_ctx_u, g_grid)
        open_avg_u = 0.5 * (g_u["open_n_u"] + g_u["open_c_u"])
        g_coords = build_imgt_groove_coords(k_len, self.groove_grid_slots, device=dev, dtype=dt)
        h_m_u = g_grid + self.groove_coord_proj(g_coords).unsqueeze(0)
        td_u = self.trans_delta_head(g_ctx_u)

        # Device- & width-aware compute policy + fixed multiple-of-8 length buckets {16,24,32,40}:
        # eliminates Dynamo dynamic-shape recompiles AND keeps z_pair + DP tape out of persistent
        # VRAM via full-chunk gradient checkpointing (~18 GB vs 60 GB at bs=2048 on H100!).
        policy = resolve_binding_compute_policy(
            dev,
            d_model=int(self.d_model),
            n_layers=len(self.layers),
            binding_arch="pairformer_monotone_dp",
        )
        pair_chunk = (
            int(pair_chunk_override)
            if (pair_chunk_override is not None and int(pair_chunk_override) > 0)
            else (policy.pair_chunk_train if self.training else policy.pair_chunk_eval)
        )
        want_ckpt = bool(
            self.training
            and torch.is_grad_enabled()
            and n_pairs > policy.pairformer_ckpt_pair_threshold
        )
        ckpt_scope = policy.pairformer_checkpoint_scope if want_ckpt else "none"
        disable_buckets = pair_chunk_override is not None and int(pair_chunk_override) <= 0
        bucket_groups = FixedBucketPadder.group_indices_by_bucket(
            pep_lens_list, buckets=FixedBucketPadder.PEPTIDE_BUCKETS
        )

        if disable_buckets or (len(bucket_groups) == 1 and n_pairs <= pair_chunk):
            l_pad = FixedBucketPadder.bucket_width(max_p, buckets=FixedBucketPadder.PEPTIDE_BUCKETS)
            p_bank_pad = FixedBucketPadder.pad_right(p_bank, dim=1, target_len=l_pad, value=0.0)
            p_raw_pad = (
                FixedBucketPadder.pad_right(p_raw_ids, dim=1, target_len=l_pad, value=0)
                if p_raw_ids is not None
                else None
            )
            (
                z_bind,
                core_occ_norm,
                tcr_surface_w,
                boltzmann_fe,
                gamma_12,
                contact_logits,
                log_z,
            ) = self._exec_chunk(
                p_bank_pad,
                pep_lens_t,
                g_ctx_u,
                h_m_u,
                g_coords,
                pair_al_t,
                beta_p,
                open_avg_u.index_select(0, pair_al_t),
                g_u["kappa_n"],
                g_u["kappa_c"],
                g_u["gamma_short"],
                g_u["gamma_long"],
                td_u,
                p_raw_c=p_raw_pad,
                g_aa_ids=g_aa_ids,
                ckpt_scope=ckpt_scope,
            )
            if l_pad > max_p:
                core_occ_norm = core_occ_norm[:, :max_p]
                tcr_surface_w = tcr_surface_w[:, :max_p]
                gamma_12 = gamma_12[:, :max_p, :]
                contact_logits = contact_logits[:, :max_p, :]
        else:
            order_idx: list[int] = []
            zb_l: list[torch.Tensor] = []
            pw_l: list[torch.Tensor] = []
            ts_l: list[torch.Tensor] = []
            fe_l: list[torch.Tensor] = []
            g12_l: list[torch.Tensor] = []
            cl_l: list[torch.Tensor] = []
            lz_l: list[torch.Tensor] = []
            for l_pad, grp in bucket_groups:
                for s0 in range(0, len(grp), pair_chunk):
                    ch_ids = grp[s0 : s0 + pair_chunk]
                    order_idx.extend(ch_ids)
                    idx_t = torch.tensor(ch_ids, dtype=torch.long, device=dev)
                    al_c = pair_al_t.index_select(0, idx_t)
                    pb_sub = FixedBucketPadder.pad_right(
                        p_bank.index_select(0, idx_t), dim=1, target_len=l_pad, value=0.0
                    )
                    pr_sub = (
                        FixedBucketPadder.pad_right(
                            p_raw_ids.index_select(0, idx_t), dim=1, target_len=l_pad, value=0
                        )
                        if p_raw_ids is not None
                        else None
                    )
                    zb_c, pw_c, ts_c, fe_c, g12_c, cl_c, lz_c = self._exec_chunk(
                        pb_sub,
                        pep_lens_t.index_select(0, idx_t),
                        g_ctx_u,
                        h_m_u,
                        g_coords,
                        al_c,
                        beta_p.index_select(0, idx_t),
                        open_avg_u.index_select(0, al_c),
                        g_u["kappa_n"],
                        g_u["kappa_c"],
                        g_u["gamma_short"],
                        g_u["gamma_long"],
                        td_u,
                        p_raw_c=pr_sub,
                        g_aa_ids=g_aa_ids,
                        ckpt_scope=ckpt_scope,
                    )
                    if l_pad > max_p:
                        pw_c = pw_c[:, :max_p]
                        ts_c = ts_c[:, :max_p]
                        g12_c = g12_c[:, :max_p, :]
                        cl_c = cl_c[:, :max_p, :]
                    elif l_pad < max_p:
                        pad_r = max_p - l_pad
                        pw_c = F.pad(pw_c, (0, pad_r), value=0.0)
                        ts_c = F.pad(ts_c, (0, pad_r), value=0.0)
                        g12_c = F.pad(g12_c, (0, 0, 0, pad_r), value=0.0)
                        cl_c = F.pad(cl_c, (0, 0, 0, pad_r), value=-1e4)
                    zb_l.append(zb_c)
                    pw_l.append(pw_c)
                    ts_l.append(ts_c)
                    fe_l.append(fe_c)
                    g12_l.append(g12_c)
                    cl_l.append(cl_c)
                    lz_l.append(lz_c)
            inv_order = [0] * n_pairs
            for new_i, orig_i in enumerate(order_idx):
                inv_order[orig_i] = new_i
            inv_t = torch.tensor(inv_order, dtype=torch.long, device=dev)
            z_bind = torch.cat(zb_l, dim=0).index_select(0, inv_t)
            core_occ_norm = torch.cat(pw_l, dim=0).index_select(0, inv_t)
            tcr_surface_w = torch.cat(ts_l, dim=0).index_select(0, inv_t)
            boltzmann_fe = torch.cat(fe_l, dim=0).index_select(0, inv_t)
            gamma_12 = torch.cat(g12_l, dim=0).index_select(0, inv_t)
            contact_logits = torch.cat(cl_l, dim=0).index_select(0, inv_t)
            log_z = torch.cat(lz_l, dim=0).index_select(0, inv_t)

        reg_info = _build_reg_info_from_p1_probs(
            gamma_12[:, :, 1], pep_lens_list, p9_probs=gamma_12[:, :, 9]
        )
        reg_info["role_marginals"] = gamma_12
        reg_info["role_names"] = BINDING_ROLE_NAMES

        pos_f = torch.arange(max_p, device=dev, dtype=torch.float32).unsqueeze(0)
        p1_w = gamma_12[:, :, 1]
        p9_w = gamma_12[:, :, 9]
        eff_t0 = (p1_w * pos_f).sum(dim=1) / p1_w.sum(dim=1).clamp_min(1e-5)
        eff_t1 = (p9_w * pos_f).sum(dim=1) / p9_w.sum(dim=1).clamp_min(1e-5)
        geom_out = {
            **g_u,
            "kappa_n_u": g_u["kappa_n"],
            "kappa_c_u": g_u["kappa_c"],
            "w0_u": g_u["w0"],
            "gamma_short_u": g_u["gamma_short"],
            "gamma_long_u": g_u["gamma_long"],
            "bulge_center_u": g_u["bulge_center"],
            "bulge_flex_u": g_u["bulge_flex"],
            "eff_t0": eff_t0,
            "eff_t1": eff_t1,
            "n_pfr_mass": gamma_12[:, :, 0].sum(dim=1),
            "c_pfr_mass": gamma_12[:, :, 11].sum(dim=1),
            "bulge_excess": gamma_12[:, :, 10].sum(dim=1),
        }

        return {
            "z_bind": z_bind,
            "pos_w": core_occ_norm,
            "tcr_surface_w": tcr_surface_w,
            "boltzmann_fe": boltzmann_fe,
            "role_marginals": gamma_12,
            "contact_logits": contact_logits,
            "reg_info": reg_info,
            "geom": geom_out,
            "dp_log_z": log_z,
        }


def log_sinkhorn_alignment(
    log_alpha: torch.Tensor,
    p_valid_mask: torch.Tensor,
    *,
    n_iters: int = 5,
) -> torch.Tensor:
    """Unconstrained log-space Sinkhorn doubly-stochastic alignment ``[P, L, K]`` (Design C)."""
    neg_inf = -1e4
    m = log_alpha.float().masked_fill(~p_valid_mask.unsqueeze(-1), neg_inf)
    for _ in range(max(1, int(n_iters))):
        # Row normalize over groove K
        m = m - torch.logsumexp(m, dim=-1, keepdim=True)
        m = m.masked_fill(~p_valid_mask.unsqueeze(-1), neg_inf)
        # Soft column normalize over peptide L (with slack so unmatched groove slots stay quiet)
        col_lse = torch.logsumexp(
            torch.cat((m, torch.zeros((m.size(0), 1, m.size(2)), device=m.device)), dim=1),
            dim=1,
            keepdim=True,
        )
        m = m - col_lse
        m = m.masked_fill(~p_valid_mask.unsqueeze(-1), neg_inf)
    return torch.exp(m) * p_valid_mask.unsqueeze(-1).float()


class PairformerSinkhornBindingHead(nn.Module):
    """Design C (``G4``): Unconstrained Contact-Map Pairformer + Sinkhorn Alignment (#233).

    Uses the exact same rich initialization and Pairformer stack as Design A, removing the
    12-state monotone DP automaton in favor of unconstrained Sinkhorn doubly-stochastic
    residue-to-groove contact alignment.
    """

    def __init__(
        self,
        d_model: int,
        *,
        n_grid: int,
        n_heads: int = 4,
        d_ff: int = 512,
        d_pair: int = 32,
        n_layers: int = 3,
        sinkhorn_iters: int = 5,
        dropout: float = 0.1,
        groove_grid_slots: tuple[tuple[str, int | str], ...] = (),
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_grid = int(n_grid)
        self.d_pair = int(d_pair)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.groove_grid_slots = tuple(groove_grid_slots)

        self.groove_grid_geom_proj = nn.Linear(d_model, 1)
        geom_out = nn.Linear(64, 7)
        self.groove_geom_mlp = nn.Sequential(
            nn.LayerNorm(2 * d_model + n_grid),
            nn.Linear(2 * d_model + n_grid, 64),
            nn.GELU(),
            geom_out,
        )
        nn.init.normal_(geom_out.weight, std=0.01)
        nn.init.zeros_(geom_out.bias)

        self.dual_term_enc = DualTerminusEncoder(d_model)
        self.groove_coord_proj = nn.Linear(5, d_model)
        self.pep_global_adaln = GlobalSummaryAdaLN(d_model, 3 * d_model)
        self.mhc_global_adaln = GlobalSummaryAdaLN(d_model, 3 * d_model)

        self.pair_init_pep = nn.Linear(d_model, d_pair)
        self.pair_init_mhc = nn.Linear(d_model, d_pair)
        self.pair_raw_pep_emb = nn.Embedding(24, d_pair, padding_idx=0)
        self.pair_raw_mhc_emb = nn.Embedding(24, d_pair, padding_idx=0)
        self.pair_coord_proj = nn.Linear(7 + 5, d_pair)

        self.layers = nn.ModuleList(
            [
                PairformerLayer(
                    d_model,
                    d_pair,
                    n_heads,
                    d_ff,
                    dropout=dropout,
                    use_role_feedback=False,
                    n_grid=self.n_grid,
                )
                for _ in range(max(1, int(n_layers)))
            ]
        )

        self.contact_logit_head = nn.Linear(d_pair, 1)
        self.contact_energy_head = nn.Linear(d_pair, 1)
        nn.init.normal_(self.contact_energy_head.weight, std=0.05)
        nn.init.zeros_(self.contact_energy_head.bias)
        self.role_head = nn.Linear(d_model + d_pair, len(BINDING_ROLE_NAMES))
        self.role_to_bind = nn.Linear(len(BINDING_ROLE_NAMES), d_model, bias=False)
        nn.init.normal_(self.role_to_bind.weight, std=0.05)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(2 * d_model + d_pair),
            nn.Linear(2 * d_model + d_pair, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.out_norm = nn.LayerNorm(d_model)

    def groove_geometry(
        self, g_ctx_u: torch.Tensor, g_grid: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        g_loc = self.groove_grid_geom_proj(g_grid).squeeze(-1)
        raw = self.groove_geom_mlp(torch.cat((g_ctx_u, g_loc), dim=-1)).float()
        kappa_n_raw = 8.0 * torch.tanh(raw[:, 0] / 8.0)
        kappa_c_raw = 8.0 * torch.tanh(raw[:, 1] / 8.0)
        return {
            "kappa_n_raw": kappa_n_raw,
            "kappa_c_raw": kappa_c_raw,
            "kappa_n": F.softplus(kappa_n_raw),
            "kappa_c": F.softplus(kappa_c_raw),
            "w0": 3.0 + 10.0 * torch.sigmoid(raw[:, 2]),
            "gamma_short": F.softplus(6.0 * torch.tanh(raw[:, 3] / 6.0)),
            "gamma_long": F.softplus(6.0 * torch.tanh(raw[:, 4] / 6.0)),
            "bulge_center": 0.25 + 0.50 * torch.sigmoid(raw[:, 5]),
            "bulge_flex": torch.sigmoid(raw[:, 6]),
            "open_n_u": torch.sigmoid(-kappa_n_raw),
            "open_c_u": torch.sigmoid(-kappa_c_raw),
        }

    def _run_chunk(
        self,
        p_bank_c: torch.Tensor,
        pep_lens_c: torch.Tensor,
        g_ctx_u: torch.Tensor,
        h_m_u: torch.Tensor,
        g_coords: torch.Tensor,
        al_c: torch.Tensor,
        open_c: torch.Tensor,
        *,
        p_raw_c: torch.Tensor | None,
        g_aa_ids: torch.Tensor | None,
        use_ckpt: bool,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        n_c, l_c, _ = p_bank_c.shape
        k_len = h_m_u.size(1)
        dev, dt = p_bank_c.device, p_bank_c.dtype
        pos_grid = torch.arange(l_c, dtype=torch.long, device=dev).unsqueeze(0)
        p_pad_mask = pos_grid >= pep_lens_c.unsqueeze(1)
        p_valid_bool = ~p_pad_mask
        p_valid = p_valid_bool.to(dtype=dt).unsqueeze(-1)

        h_p = (p_bank_c + self.dual_term_enc(pep_lens_c, l_c, open_c, p_valid=p_valid)) * p_valid
        h_m = h_m_u.index_select(0, al_c)
        z_pep_global = (h_p * p_valid).sum(dim=1) / pep_lens_c.to(dtype=dt).clamp_min(
            1.0
        ).unsqueeze(-1)
        cond_global = torch.cat((z_pep_global, g_ctx_u.index_select(0, al_c)), dim=-1)
        h_p = self.pep_global_adaln(h_p, cond_global, valid_mask=p_valid)
        h_m = self.mhc_global_adaln(h_m, cond_global)

        z_pair = (
            self.pair_init_pep(h_p).unsqueeze(2)
            * self.pair_init_mhc(h_m).unsqueeze(1)
            * (1.0 / math.sqrt(float(self.d_pair)))
        )
        if p_raw_c is not None and g_aa_ids is not None:
            pr_e = self.pair_raw_pep_emb(p_raw_c).to(dtype=dt)
            gr_e = self.pair_raw_mhc_emb(g_aa_ids).to(dtype=dt).index_select(0, al_c)
            z_pair = z_pair + (pr_e.unsqueeze(2) * gr_e.unsqueeze(1)) * (
                1.0 / math.sqrt(float(self.d_pair))
            )
        p_dt_feats = compute_dual_terminus_features(pep_lens_c, l_c, dtype=dt)
        coord_pair = torch.cat(
            (
                p_dt_feats.unsqueeze(2).expand(n_c, l_c, k_len, 7),
                g_coords.view(1, 1, k_len, 5).expand(n_c, l_c, k_len, 5),
            ),
            dim=-1,
        )
        z_pair = (z_pair + self.pair_coord_proj(coord_pair)) * p_valid.unsqueeze(-1)

        for layer in self.layers:
            if use_ckpt:
                h_p, h_m, z_pair = _grad_checkpoint(
                    layer, h_p, h_m, z_pair, p_pad_mask, use_reentrant=False
                )
            else:
                h_p, h_m, z_pair = layer(h_p, h_m, z_pair, p_pad_mask)

        contact_logits = self.contact_logit_head(z_pair).squeeze(-1)
        plan = log_sinkhorn_alignment(contact_logits, p_valid_bool, n_iters=self.sinkhorn_iters)
        contact_e = self.contact_energy_head(z_pair).squeeze(-1).float()
        plan_det = plan.detach()
        boltzmann_fe = (
            -(plan_det * contact_e).sum(dim=(1, 2)) / plan_det.sum(dim=(1, 2)).clamp_min(1.0)
        ).to(dtype=dt)

        plan_dt = plan.to(dtype=dt)
        pos_mass = plan_dt.sum(dim=-1)
        pos_w = pos_mass / pos_mass.sum(dim=1, keepdim=True).clamp_min(1e-5)
        m_mass = plan_dt.sum(dim=1)
        m_w = m_mass / m_mass.sum(dim=1, keepdim=True).clamp_min(1e-5)
        c_vec = torch.einsum("plk,plkd->pld", plan_dt, z_pair)
        role_marginals = (
            F.softmax(self.role_head(torch.cat((h_p, c_vec), dim=-1)).float(), dim=-1)
            * p_valid_bool.unsqueeze(-1).float()
        )
        # Feed role_marginals into z_bind so role_head receives live gradients on all binding rows
        z_role_pool = self.role_to_bind(
            torch.einsum("pl,plr->pr", pos_w, role_marginals.to(dtype=dt))
        )
        z_p_pool = torch.einsum("pl,pld->pd", pos_w, h_p) + z_role_pool
        z_m_pool = torch.einsum("pk,pkd->pd", m_w, h_m)
        z_pair_pool = torch.einsum("plk,plkd->pd", plan_dt, z_pair) / plan_dt.sum(
            dim=(1, 2), keepdim=False
        ).clamp_min(1e-5).unsqueeze(-1)
        z_bind = self.out_norm(self.out_proj(torch.cat((z_p_pool, z_m_pool, z_pair_pool), dim=-1)))
        tcr_surface_w = (role_marginals[:, :, 4:9].sum(dim=-1) + role_marginals[:, :, 10]).to(
            dtype=dt
        )
        return z_bind, pos_w, tcr_surface_w, boltzmann_fe, role_marginals, contact_logits, plan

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
        pair_chunk_override: int | None = None,
    ) -> dict[str, Any]:
        del beta_p
        n_pairs, max_p, _ = p_bank.shape
        k_len = g_grid.size(1)
        dev, dt = p_bank.device, p_bank.dtype

        pep_lens_list = [len(p) for p in peptides]
        pep_lens_t = torch.tensor(pep_lens_list, dtype=torch.long, device=dev)
        g_u = self.groove_geometry(g_ctx_u, g_grid)
        open_avg_u = 0.5 * (g_u["open_n_u"] + g_u["open_c_u"])
        g_coords = build_imgt_groove_coords(k_len, self.groove_grid_slots, device=dev, dtype=dt)
        h_m_u = g_grid + self.groove_coord_proj(g_coords).unsqueeze(0)

        pair_chunk = (
            int(pair_chunk_override)
            if (pair_chunk_override is not None and int(pair_chunk_override) > 0)
            else (512 if self.training else 1024)
        )
        use_ckpt = bool(self.training and torch.is_grad_enabled() and n_pairs > 256)
        min_p = min(pep_lens_list) if pep_lens_list else max_p
        if pair_chunk_override is not None and int(pair_chunk_override) <= 0:
            use_buckets = False
        else:
            use_buckets = (n_pairs > pair_chunk) or (n_pairs > 256 and max_p > min_p + 4)

        if not use_buckets:
            (
                z_bind,
                pos_w,
                tcr_surface_w,
                boltzmann_fe,
                role_marginals,
                contact_logits,
                plan,
            ) = self._run_chunk(
                p_bank,
                pep_lens_t,
                g_ctx_u,
                h_m_u,
                g_coords,
                pair_al_t,
                open_avg_u.index_select(0, pair_al_t),
                p_raw_c=p_raw_ids,
                g_aa_ids=g_aa_ids,
                use_ckpt=use_ckpt,
            )
        else:
            b_groups: list[list[int]] = [[], [], [], []]
            for pi, lp in enumerate(pep_lens_list):
                bi = 0 if lp <= 10 else (1 if lp <= 15 else (2 if lp <= 22 else 3))
                b_groups[bi].append(pi)
            order_idx: list[int] = []
            zb_l: list[torch.Tensor] = []
            pw_l: list[torch.Tensor] = []
            ts_l: list[torch.Tensor] = []
            fe_l: list[torch.Tensor] = []
            rm_l: list[torch.Tensor] = []
            cl_l: list[torch.Tensor] = []
            pl_l: list[torch.Tensor] = []
            for grp in b_groups:
                if not grp:
                    continue
                for s0 in range(0, len(grp), pair_chunk):
                    ch_ids = grp[s0 : s0 + pair_chunk]
                    order_idx.extend(ch_ids)
                    idx_t = torch.tensor(ch_ids, dtype=torch.long, device=dev)
                    l_c = max(pep_lens_list[i] for i in ch_ids)
                    al_c = pair_al_t.index_select(0, idx_t)
                    zb_c, pw_c, ts_c, fe_c, rm_c, cl_c, pl_c = self._run_chunk(
                        p_bank.index_select(0, idx_t)[:, :l_c, :],
                        pep_lens_t.index_select(0, idx_t),
                        g_ctx_u,
                        h_m_u,
                        g_coords,
                        al_c,
                        open_avg_u.index_select(0, al_c),
                        p_raw_c=p_raw_ids.index_select(0, idx_t)[:, :l_c]
                        if p_raw_ids is not None
                        else None,
                        g_aa_ids=g_aa_ids,
                        use_ckpt=use_ckpt,
                    )
                    pad_r = max_p - l_c
                    if pad_r > 0:
                        pw_c = F.pad(pw_c, (0, pad_r), value=0.0)
                        ts_c = F.pad(ts_c, (0, pad_r), value=0.0)
                        rm_c = F.pad(rm_c, (0, 0, 0, pad_r), value=0.0)
                        cl_c = F.pad(cl_c, (0, 0, 0, pad_r), value=-1e4)
                        pl_c = F.pad(pl_c, (0, 0, 0, pad_r), value=0.0)
                    zb_l.append(zb_c)
                    pw_l.append(pw_c)
                    ts_l.append(ts_c)
                    fe_l.append(fe_c)
                    rm_l.append(rm_c)
                    cl_l.append(cl_c)
                    pl_l.append(pl_c)
            inv_order = [0] * n_pairs
            for new_i, orig_i in enumerate(order_idx):
                inv_order[orig_i] = new_i
            inv_t = torch.tensor(inv_order, dtype=torch.long, device=dev)
            z_bind = torch.cat(zb_l, dim=0).index_select(0, inv_t)
            pos_w = torch.cat(pw_l, dim=0).index_select(0, inv_t)
            tcr_surface_w = torch.cat(ts_l, dim=0).index_select(0, inv_t)
            boltzmann_fe = torch.cat(fe_l, dim=0).index_select(0, inv_t)
            role_marginals = torch.cat(rm_l, dim=0).index_select(0, inv_t)
            contact_logits = torch.cat(cl_l, dim=0).index_select(0, inv_t)
            plan = torch.cat(pl_l, dim=0).index_select(0, inv_t)

        reg_info = _build_reg_info_from_p1_probs(
            role_marginals[:, :, 1], pep_lens_list, p9_probs=role_marginals[:, :, 9]
        )
        reg_info["role_marginals"] = role_marginals
        reg_info["role_names"] = BINDING_ROLE_NAMES

        pos_f = torch.arange(max_p, device=dev, dtype=torch.float32).unsqueeze(0)
        p1_w = role_marginals[:, :, 1]
        p9_w = role_marginals[:, :, 9]
        eff_t0 = (p1_w * pos_f).sum(dim=1) / p1_w.sum(dim=1).clamp_min(1e-5)
        eff_t1 = (p9_w * pos_f).sum(dim=1) / p9_w.sum(dim=1).clamp_min(1e-5)
        geom_out = {
            **g_u,
            "kappa_n_u": g_u["kappa_n"],
            "kappa_c_u": g_u["kappa_c"],
            "w0_u": g_u["w0"],
            "gamma_short_u": g_u["gamma_short"],
            "gamma_long_u": g_u["gamma_long"],
            "bulge_center_u": g_u["bulge_center"],
            "bulge_flex_u": g_u["bulge_flex"],
            "eff_t0": eff_t0,
            "eff_t1": eff_t1,
            "n_pfr_mass": role_marginals[:, :, 0].sum(dim=1),
            "c_pfr_mass": role_marginals[:, :, 11].sum(dim=1),
            "bulge_excess": role_marginals[:, :, 10].sum(dim=1),
        }

        return {
            "z_bind": z_bind,
            "pos_w": pos_w,
            "tcr_surface_w": tcr_surface_w,
            "boltzmann_fe": boltzmann_fe,
            "role_marginals": role_marginals,
            "contact_logits": contact_logits,
            "sinkhorn_plan": plan,
            "reg_info": reg_info,
            "geom": geom_out,
        }


def compute_pdb_contact_map_loss(
    contact_logits: torch.Tensor,
    target_contacts: torch.Tensor,
    valid_pair_mask: torch.Tensor,
    *,
    pos_weight: float = 4.0,
) -> torch.Tensor:
    """Optional PDB ``L x K`` ``Cβ-Cβ < 8 Å`` contact-map BCE auxiliary loss (#233)."""
    pw = torch.tensor(float(pos_weight), device=contact_logits.device, dtype=torch.float32)
    bce = F.binary_cross_entropy_with_logits(
        contact_logits.float(), target_contacts.float(), pos_weight=pw, reduction="none"
    )
    mask = valid_pair_mask.float()
    return (bce * mask).sum() / mask.sum().clamp_min(1.0)


__all__ = [
    "BINDING_ROLE_NAMES",
    "BidirectionalInducedFitBlock",
    "DualTerminusEncoder",
    "GlobalSummaryAdaLN",
    "Groove3DRBFBias",
    "GrooveCrossChainBlock",
    "PFRGrooveRimAttention",
    "PairformerLayer",
    "PairformerMonotoneDPBindingHead",
    "PairformerSinkhornBindingHead",
    "RoPESelfAttentionBlock",
    "apply_rope_1d",
    "build_imgt_groove_3d_tensors",
    "build_imgt_groove_coords",
    "compute_dual_terminus_features",
    "compute_pdb_contact_map_loss",
    "get_aa_biophysics_table",
    "get_cached_arange",
    "load_imgt_groove_3d_template",
    "log_sinkhorn_alignment",
    "make_norm_layer",
    "monotone_alignment_forward_backward",
]
