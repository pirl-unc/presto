"""Presto V8 structural priors, allele panel formatting, state-dict cleanup, and compilation."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from ..data.modular import Observation
from .execution_policy import V8CompileRegistry
from .imgt_groove import (
    VALID_V8_IMGT_GRID_MODES,
    align_groove_pan193_seqonly,
    pan193_grid_specs,
    resolve_pan_grid_slots,
)
from .v8_binding import _PolyGridBlock, decode_binding_register
from .v8_config import _AA_ASCII_LUT

if TYPE_CHECKING:
    from .presto_v8 import PrestoV8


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
