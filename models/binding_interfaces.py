"""Binding-interface building blocks for Presto V8/V9 (G1 sliding soft-pocket head).

Provides 100% vectorized, zero-allele-loop, ``torch.compile``-friendly building blocks:

  - 1D Rotary Positional Embeddings (``apply_rope_1d``, ``RoPESelfAttentionBlock``)
  - Openness-gated bounded dual-terminus peptide features (``DualTerminusEncoder``)
  - Global-to-local ``(z_pep_global, z_mhc_global)`` AdaLN conditioning (``GlobalSummaryAdaLN``)
  - Canonical IMGT MHC groove 3D/structural coordinates (``build_imgt_groove_coords``,
    ``build_imgt_groove_3d_tensors``, ``Groove3DRBFBias``, ``GrooveCrossChainBlock``)
  - Core-relative peptide positional frames (``CoreRelativePositionEncoder``)
  - Residue-level PFR <-> MHC groove-rim cross-attention (``PFRGrooveRimAttention``)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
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

from .execution_policy import resolve_binding_compute_policy


@lru_cache(maxsize=128)
def spans_for_length(length: int) -> tuple[tuple[int, int], ...]:
    """Enumerate unified variable-core ``(start, core_len)`` spans for peptide length ``L``."""
    L = int(length)
    if L <= 8:
        return ((0, L),)
    out: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()

    def _add(start: int, core_len: int) -> None:
        key = (start, core_len)
        if key not in seen:
            seen.add(key)
            out.append(key)

    if L <= 15:
        _add(0, L)
    for s in range(L - 8):
        _add(s, 9)
    if L <= 12:
        for s in range(L - 7):
            _add(s, 8)
    if 11 <= L <= 15:
        _add(0, 10)
        _add(L - 10, 10)
    return tuple(out)


@dataclass(frozen=True)
class RegisterLayout:
    """A small set of interpolation templates shared by pairs of equal length.

    The model consumes candidates in input pair order. Only the linear projections
    run in length order, before any allele-specific scoring or dropout.
    """

    groups: tuple[tuple[int, int, int], ...]  # length, pairs, registers per pair
    pair_order: torch.Tensor
    restore_order: torch.Tensor
    pair_ids: torch.Tensor
    template_ids: torch.Tensor
    starts: torch.Tensor
    lengths: torch.Tensor
    peptide_lengths: torch.Tensor
    core_lengths: tuple[int, ...]

    @classmethod
    def build(cls, peptides: Sequence[str], device: torch.device) -> RegisterLayout:
        lengths = np.fromiter(map(len, peptides), dtype=np.int64, count=len(peptides))
        sizes, inverse, counts = np.unique(lengths, return_inverse=True, return_counts=True)
        groups = []
        templates = []
        for length, count in zip(sizes.tolist(), counts.tolist(), strict=True):
            spans = spans_for_length(length)
            groups.append((length, count, len(spans)))
            templates.extend((start, width, length) for start, width in spans)

        # Compute both permutations on the host without inspecting device tensors.
        sorted_input = bool(np.all(lengths[:-1] <= lengths[1:]))
        per_size = np.array([group[2] for group in groups], dtype=np.int64)
        per_pair = per_size[inverse]
        pairs = np.repeat(np.arange(len(peptides)), per_pair)
        offset = np.arange(len(pairs)) - (np.cumsum(per_pair) - per_pair)[pairs]
        template_ids = (np.cumsum(per_size) - per_size)[inverse[pairs]] + offset
        if sorted_input:
            # Shared banks are usually length-sorted before pair chunking.
            order = restore = np.empty(0, dtype=np.int64)
        else:
            order = np.argsort(lengths, kind="stable")
            sorted_counts = per_pair[order]
            sorted_starts = np.empty_like(per_pair)
            sorted_starts[order] = np.cumsum(sorted_counts) - sorted_counts
            restore = sorted_starts[pairs] + offset
        # One transfer for all indexing metadata including the ragged offsets.
        indices = np.concatenate(
            (order, restore, pairs, template_ids, np.asarray(templates).T.ravel())
        )
        meta = torch.from_numpy(indices).to(device=device, non_blocking=True)
        perm, undo, ids, tids, starts, widths, lens = meta.split(
            [len(order), len(restore), len(pairs), len(pairs)] + [len(templates)] * 3
        )
        return cls(
            tuple(groups),
            perm,
            undo,
            ids,
            tids,
            starts,
            widths,
            lens,
            tuple(width for _, width, _ in templates),
        )

    def expand(self, template_values: torch.Tensor) -> torch.Tensor:
        return template_values.index_select(0, self.template_ids)

    def project(self, states: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Contract [template, slot, position] with each [pair, position, feature]."""
        slots, features = weights.size(1), states.size(2)
        ordered = states.index_select(0, self.pair_order) if self.pair_order.numel() else states
        parts = []
        template = 0
        blocks = ordered.split([group[1] for group in self.groups], dim=0)
        for (length, count, registers), block in zip(self.groups, blocks, strict=True):
            matrix = weights[template : template + registers, :, :length].flatten(0, 1)
            tokens = block[:, :length]
            if count >= 4:
                out = torch.nn.functional.linear(tokens.transpose(1, 2), matrix).transpose(1, 2)
            else:
                out = torch.bmm(matrix.expand(count, -1, -1), tokens)
            parts.append(out.reshape(count * registers, slots, features))
            template += registers
        result = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        return result.index_select(0, self.restore_order) if self.restore_order.numel() else result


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


__all__ = [
    "BINDING_ROLE_NAMES",
    "CoreRelativePositionEncoder",
    "DualTerminusEncoder",
    "GlobalSummaryAdaLN",
    "Groove3DRBFBias",
    "GrooveCrossChainBlock",
    "PFRGrooveRimAttention",
    "RegisterLayout",
    "RoPESelfAttentionBlock",
    "VALID_PFR_POS_MODES",
    "apply_rope_1d",
    "build_imgt_groove_3d_tensors",
    "build_imgt_groove_coords",
    "compute_core_relative_template_features",
    "compute_dual_terminus_features",
    "get_aa_biophysics_table",
    "get_cached_arange",
    "load_imgt_groove_3d_template",
    "make_norm_layer",
    "spans_for_length",
]
