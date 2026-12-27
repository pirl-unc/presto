"""Indirect MS intensity objectives & 4-metric unseen-study evaluation suite (#243).

Implements all five nuisance-cancelling objectives + the 4-metric ablation benchmark
specified in ``pirl-unc/presto#243`` without ever fitting per-run gain tables:

  1. Closed-form per-``sample_id`` additive offset ``b_hat_s`` + per-unit compression
     slope ``a_unit`` (linear MS1 = 1.0, TMT compression slope, pure rank for ``psm_count``),
     preserving exact native-scale left-censored Tobit bounds on ``reported_lloq``.
  2. Within-sample same-protein pairs:
     - ``bulk_ms_peptides`` -> pure MHC-free flyability ``g_theta`` via
       ``model.predict_ms_intensity_component``;
     - ``mhc_ms_peptides`` -> full ``forward_batch`` intensity (cancels source protein
       abundance ``E_p`` and run gain ``b_s``).
  3. Within-sample deadbanded Bradley-Terry ranking (``|dy| > delta``) + Huber log-ratio.
  4. Within-sample Rank-Gauss normal-score supervision (``Phi^-1(rank / (N_s + 1))``).
  5. 2x2 cross-arm double-differences (cancels BOTH flyabilities and arm run gains) +
     ``lod_basis``-weighted detected-vs-below-LoD asymmetric margin loss.
  6. 4-metric unseen-study evaluation suite: within-sample Spearman & NDCG@20, held-out
     perturbation ``delta_log2`` correlation, absolute ``copies_per_cell``/``fmol``
     calibration, and clean mono-allelic presentation AUROC/AUPRC.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..data.modular import Context, Observation
from ..data.modular_quantitative import QuantitativeDomain
from ..data.ms_intensity_pairs import (
    COMPRESSED_MS_INTENSITY_UNITS,
    RANK_ONLY_MS_INTENSITY_UNITS,
    IndirectMSIntensityBatch,
    WithinSampleMSItem,
)

_SQRT_2 = math.sqrt(2.0)


@dataclass(frozen=True)
class IndirectMSIntensityConfig:
    """Opt-in weights and hyperparameters for #243 objectives (all weights default 0.0)."""

    offset_tobit_weight: float = 0.0
    bulk_same_protein_weight: float = 0.0
    mhc_same_protein_weight: float = 0.0
    within_sample_rank_weight: float = 0.0
    within_sample_huber_weight: float = 0.0
    rank_gauss_weight: float = 0.0
    double_diff_weight: float = 0.0
    asymmetric_lod_weight: float = 0.0
    rank_deadband_log10: float = 0.30
    rank_temperature: float = 2.0
    huber_beta: float = 0.30
    tmt_compression_slope: float = 0.70
    tobit_sigma_log10: float = 0.50
    same_protein_lod_boost: float = 1.50
    asymmetric_lod_beta: float = 0.25

    @property
    def any_enabled(self) -> bool:
        return any(
            float(w) > 0.0
            for w in (
                self.offset_tobit_weight,
                self.bulk_same_protein_weight,
                self.mhc_same_protein_weight,
                self.within_sample_rank_weight,
                self.within_sample_huber_weight,
                self.rank_gauss_weight,
                self.double_diff_weight,
                self.asymmetric_lod_weight,
            )
        )


def unit_compression_slope(
    intensity_unit: str,
    *,
    tmt_slope: float | torch.Tensor = 0.70,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return unit-specific slope ``a_unit`` (linear MS1 anchored at 1.0; TMT compressed)."""
    u = str(intensity_unit or "").strip().lower()
    if u in COMPRESSED_MS_INTENSITY_UNITS:
        if isinstance(tmt_slope, torch.Tensor):
            return tmt_slope.to(device=device, dtype=dtype).clamp(min=0.10, max=2.0)
        return torch.tensor(float(tmt_slope), device=device, dtype=dtype).clamp(min=0.10, max=2.0)
    return torch.tensor(1.0, device=device, dtype=dtype)


# ---------------------------------------------------------------------------
# Pure Tensor Loss Primitives (exact nuisance-cancellation mathematics)
# ---------------------------------------------------------------------------


def closed_form_sample_offset_tobit_loss(
    pred_detected: torch.Tensor,
    target_detected: torch.Tensor,
    *,
    pred_lloq: torch.Tensor | None = None,
    target_lloq_bound: torch.Tensor | None = None,
    unit_slope: float | torch.Tensor = 1.0,
    rank_only: bool = False,
    huber_beta: float = 0.30,
    tobit_sigma: float = 0.50,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Closed-form per-``sample_id`` offset ``b_hat_s`` + native-scale ``reported_lloq`` Tobit.

    Computes ``b_hat_s = mean(target_detected - a_u * pred_detected)`` in closed form so
    shifting ALL targets (including ``target_lloq_bound``) by any run gain ``+C`` leaves
    BOTH the detected Huber residuals AND the Tobit left-censoring z-scores
    ``(lod - (a*pred + b_hat)) / sigma`` bit-for-bit invariant!
    """
    if pred_detected.numel() < 2 or rank_only:
        zero = pred_detected.new_zeros(())
        return None, zero
    a = (
        unit_slope.to(device=pred_detected.device, dtype=torch.float32)
        if isinstance(unit_slope, torch.Tensor)
        else pred_detected.new_tensor(float(unit_slope), dtype=torch.float32)
    )
    p_det = pred_detected.float()
    y_det = target_detected.float()
    scaled_det = a * p_det
    # Closed-form additive run offset b_hat_s = mean(y_s - a_u * y_hat_s)
    b_hat = (y_det - scaled_det).mean()
    resid_det = (scaled_det + b_hat) - y_det
    loss_det = F.smooth_l1_loss(resid_det, torch.zeros_like(resid_det), beta=float(huber_beta))

    if (
        pred_lloq is not None
        and target_lloq_bound is not None
        and pred_lloq.numel() > 0
        and target_lloq_bound.numel() == pred_lloq.numel()
    ):
        sigma = max(1e-3, float(tobit_sigma))
        z_cens = (target_lloq_bound.float() - (a * pred_lloq.float() + b_hat)) / sigma
        # Exact numerically-stable -log Phi(z) via log_ndtr
        nll_cens = -torch.special.log_ndtr(z_cens.clamp(min=-12.0, max=12.0))
        loss = loss_det + 0.5 * nll_cens.mean()
    else:
        loss = loss_det
    return loss, b_hat.detach()


def deadbanded_pairwise_rank_loss(
    pred_i: torch.Tensor,
    pred_j: torch.Tensor,
    target_delta: torch.Tensor,
    *,
    deadband: float = 0.30,
    temperature: float = 2.0,
) -> torch.Tensor | None:
    """Deadbanded Bradley-Terry SoftMargin ranking loss invariant to monotone transforms."""
    if pred_i.numel() == 0:
        return None
    dy = target_delta.float()
    active = dy.abs() > float(deadband)
    if not bool(active.any()):
        return None
    sign = torch.sign(dy[active])
    diff_pred = (pred_i.float() - pred_j.float())[active]
    return F.softplus(-float(temperature) * sign * diff_pred).mean()


def pairwise_huber_log_ratio_loss(
    pred_i: torch.Tensor,
    pred_j: torch.Tensor,
    target_delta: torch.Tensor,
    *,
    unit_slopes: torch.Tensor | float = 1.0,
    active_mask: torch.Tensor | None = None,
    huber_beta: float = 0.30,
) -> torch.Tensor | None:
    """Continuous Huber log-ratio loss ``Huber(a_u * (y_hat_i - y_hat_j) - (y_i - y_j))``."""
    if pred_i.numel() == 0:
        return None
    a = (
        unit_slopes.to(device=pred_i.device, dtype=torch.float32)
        if isinstance(unit_slopes, torch.Tensor)
        else pred_i.new_tensor(float(unit_slopes), dtype=torch.float32)
    )
    pred_d = a * (pred_i.float() - pred_j.float())
    tgt_d = target_delta.float()
    if active_mask is not None:
        if not bool(active_mask.any()):
            return None
        pred_d = pred_d[active_mask]
        tgt_d = tgt_d[active_mask]
    return F.smooth_l1_loss(pred_d, tgt_d, beta=float(huber_beta))


def within_sample_rank_gauss_loss(
    pred: torch.Tensor,
    target_rank_gauss: torch.Tensor,
    *,
    huber_beta: float = 0.50,
) -> torch.Tensor | None:
    """Within-sample Rank-Gauss normal-score Huber loss on standardized group predictions."""
    if pred.numel() < 4:
        return None
    y = target_rank_gauss.float()
    fin = torch.isfinite(y)
    if int(fin.sum().item()) < 4:
        return None
    p = pred.float()[fin]
    yv = y[fin]
    p_std = p.std(unbiased=False).clamp_min(1e-3)
    p_z = (p - p.mean()) / p_std
    return F.smooth_l1_loss(p_z, yv, beta=float(huber_beta))


def double_difference_loss(
    pred_i_a: torch.Tensor,
    pred_i_b: torch.Tensor,
    pred_j_a: torch.Tensor,
    pred_j_b: torch.Tensor,
    target_dd: torch.Tensor,
    *,
    unit_slopes: torch.Tensor | float = 1.0,
    huber_beta: float = 0.30,
) -> torch.Tensor | None:
    """2x2 double-difference Huber loss cancelling both flyabilities and arm run gains."""
    if pred_i_a.numel() == 0:
        return None
    a = (
        unit_slopes.to(device=pred_i_a.device, dtype=torch.float32)
        if isinstance(unit_slopes, torch.Tensor)
        else pred_i_a.new_tensor(float(unit_slopes), dtype=torch.float32)
    )
    pred_dd = a * ((pred_i_a.float() - pred_i_b.float()) - (pred_j_a.float() - pred_j_b.float()))
    return F.smooth_l1_loss(pred_dd, target_dd.float(), beta=float(huber_beta))


def asymmetric_lod_margin_loss(
    pred_detected: torch.Tensor,
    pred_below_lod: torch.Tensor,
    margin_log10: torch.Tensor,
    basis_weights: torch.Tensor,
    *,
    unit_slopes: torch.Tensor | float = 1.0,
    smooth_beta: float = 0.25,
) -> torch.Tensor | None:
    """Detected-vs-below-LoD asymmetric margin loss weighted by ``lod_basis``."""
    if pred_detected.numel() == 0:
        return None
    w = basis_weights.float()
    active = w > 0.0
    if not bool(active.any()):
        return None
    a = (
        unit_slopes.to(device=pred_detected.device, dtype=torch.float32)
        if isinstance(unit_slopes, torch.Tensor)
        else pred_detected.new_tensor(float(unit_slopes), dtype=torch.float32)
    )
    gap = margin_log10.float() - a * (pred_detected.float() - pred_below_lod.float())
    # Smooth hinge matching max(0, margin - delta_pred) with clean gradients near 0
    if float(smooth_beta) > 0.0:
        beta = float(smooth_beta)
        hinge = beta * F.softplus(gap / beta)
    else:
        hinge = F.relu(gap)
    w_act = w[active]
    return (hinge[active] * w_act).sum() / w_act.sum().clamp_min(1e-6)


# ---------------------------------------------------------------------------
# Model-Integrated Forward & Unified Trainer Entrypoint
# ---------------------------------------------------------------------------


def _ms_item_to_observation(item: WithinSampleMSItem, obs_id: str) -> Observation:
    """Convert a ``WithinSampleMSItem`` into a canonical ``Observation`` for ``forward_batch``."""
    ref = item.dataset_id or item.study_id or f"sample_{item.sample_id}"
    prov: dict[str, Any] = {"sample_id": item.sample_id}
    if item.precursor_charge is not None:
        prov["precursor_charge"] = int(item.precursor_charge)
    ctx = Context(
        source_n=item.source_n or None,
        source_c=item.source_c or None,
        n_terminus=item.n_terminus,
        c_terminus=item.c_terminus,
        ms_assay=dict(item.ms_assay),
        delivery="endogenous",
    )
    val = (
        float(item.log10_intensity)
        if item.log10_intensity is not None
        else (float(item.lod_log10) if item.lod_log10 is not None else 0.0)
    )
    return Observation(
        observation_id=obs_id,
        source=ref,
        endpoint="elution_quantity:intensity",
        peptide=item.peptide,
        mhc=item.mhc_inputs,
        context=ctx,
        split="train",
        value=val,
        unit="log10_intensity",
        qualifier="=" if item.detected else "<",
        quantity_contract=QuantitativeDomain(
            quantity="elution_quantity:intensity",
            unit="log10_intensity",
            transform="identity",
            normalization=f"within_run:sample_{item.sample_id}",
            reference=ref,
        ),
        provenance=prov,
    )


def _predict_mhc_items_intensity(model: Any, items: Sequence[WithinSampleMSItem]) -> torch.Tensor:
    """Predict full MHC-elution intensity ``alpha * f_theta + g_theta`` in ONE batched forward."""
    if not items:
        dev = next(model.parameters()).device
        return torch.zeros((0,), device=dev, dtype=torch.float32)
    obs = [_ms_item_to_observation(it, f"ims:{idx}") for idx, it in enumerate(items)]
    out = model.forward_batch(obs)
    return out["row_obs_mu"].float()


def _predict_bulk_items_flyability(model: Any, items: Sequence[WithinSampleMSItem]) -> torch.Tensor:
    """Predict strictly MHC-free MS flyability ``g_theta`` grouped by ``(paradigm, ms_assay)``."""
    dev = next(model.parameters()).device
    n = len(items)
    if n == 0:
        return torch.zeros((0,), device=dev, dtype=torch.float32)
    # Group by (paradigm, sorted ms_assay items) so each MS protocol runs in 1 batched call
    by_proto: dict[tuple[str, tuple[tuple[str, str], ...]], list[int]] = {}
    for idx, it in enumerate(items):
        key = (it.paradigm, tuple(sorted(it.ms_assay.items())))
        by_proto.setdefault(key, []).append(idx)
    preds = torch.empty((n,), device=dev, dtype=torch.float32)
    for (paradigm, assay_items), idxs in by_proto.items():
        peps = [items[i].peptide for i in idxs]
        charges = [items[i].precursor_charge for i in idxs]
        mu, _ = model.predict_ms_intensity_component(
            peps,
            paradigm=paradigm,
            ms_assay=dict(assay_items),
            precursor_charges=charges,
        )
        idx_t = torch.tensor(idxs, device=dev, dtype=torch.long)
        preds = preds.index_copy(0, idx_t, mu.float())
    return preds


def compute_v8_indirect_ms_intensity_loss(
    model: Any,
    batch: IndirectMSIntensityBatch | None,
    config: IndirectMSIntensityConfig | None = None,
    *,
    tmt_slope: float | torch.Tensor | None = None,
    defer_metric_sync: bool = False,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Compute unified #243 indirect MS intensity loss in at most 1 MHC + 1 bulk forward pass."""
    cfg = config if config is not None else IndirectMSIntensityConfig()
    if batch is None or batch.is_empty or not cfg.any_enabled:
        return None, {}
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    eff_tmt = cfg.tmt_compression_slope if tmt_slope is None else tmt_slope

    # Collect all MHC items & all bulk items across active objectives for ONE batched forward each!
    mhc_items: list[WithinSampleMSItem] = []
    bulk_items: list[WithinSampleMSItem] = []

    def _add_mhc(it: WithinSampleMSItem) -> int:
        idx = len(mhc_items)
        mhc_items.append(it)
        return idx

    def _add_bulk(it: WithinSampleMSItem) -> int:
        idx = len(bulk_items)
        bulk_items.append(it)
        return idx

    need_groups = cfg.offset_tobit_weight > 0.0 or cfg.rank_gauss_weight > 0.0
    group_slices: list[tuple[str, list[int], list[float], list[float], list[int], list[float]]] = []
    if need_groups:
        for grp in batch.within_sample_groups:
            det_i: list[int] = []
            det_y: list[float] = []
            det_rg: list[float] = []
            lloq_i: list[int] = []
            lloq_b: list[float] = []
            for it in grp.items:
                if it.detected and it.log10_intensity is not None:
                    det_i.append(_add_mhc(it))
                    det_y.append(float(it.log10_intensity))
                    det_rg.append(
                        float(it.rank_gauss) if it.rank_gauss is not None else float("nan")
                    )
                elif (
                    not it.detected and it.lod_basis == "reported_lloq" and it.lod_log10 is not None
                ):
                    lloq_i.append(_add_mhc(it))
                    lloq_b.append(float(it.lod_log10))
            if len(det_i) >= 2:
                group_slices.append((grp.intensity_unit, det_i, det_y, det_rg, lloq_i, lloq_b))

    bulk_sp_idx: list[tuple[int, int, float, str]] = []
    if cfg.bulk_same_protein_weight > 0.0:
        for p in batch.bulk_same_protein_pairs:
            bulk_sp_idx.append(
                (_add_bulk(p.item_i), _add_bulk(p.item_j), float(p.delta_log10), p.intensity_unit)
            )

    mhc_sp_idx: list[tuple[int, int, float, str]] = []
    if cfg.mhc_same_protein_weight > 0.0:
        for p in batch.mhc_same_protein_pairs:
            mhc_sp_idx.append(
                (_add_mhc(p.item_i), _add_mhc(p.item_j), float(p.delta_log10), p.intensity_unit)
            )

    ws_pair_idx: list[tuple[int, int, float, str]] = []
    if cfg.within_sample_rank_weight > 0.0 or cfg.within_sample_huber_weight > 0.0:
        for p in batch.within_sample_pairs:
            ws_pair_idx.append(
                (_add_mhc(p.item_i), _add_mhc(p.item_j), float(p.delta_log10), p.intensity_unit)
            )

    dd_idx: list[tuple[int, int, int, int, float, str]] = []
    if cfg.double_diff_weight > 0.0:
        for q in batch.double_diff_quads:
            dd_idx.append(
                (
                    _add_mhc(q.item_i_a),
                    _add_mhc(q.item_i_b),
                    _add_mhc(q.item_j_a),
                    _add_mhc(q.item_j_b),
                    float(q.target_dd_log10),
                    q.intensity_unit,
                )
            )

    lod_mhc_idx: list[tuple[int, int, float, float, str]] = []
    lod_bulk_idx: list[tuple[int, int, float, float, str]] = []
    if cfg.asymmetric_lod_weight > 0.0:
        for lp in batch.asymmetric_lod_pairs:
            eff_w = float(lp.basis_weight) * (
                float(cfg.same_protein_lod_boost) if lp.same_protein else 1.0
            )
            if eff_w <= 0.0:
                continue
            if lp.is_bulk:
                lod_bulk_idx.append(
                    (
                        _add_bulk(lp.detected_item),
                        _add_bulk(lp.below_lod_item),
                        float(lp.margin_log10),
                        eff_w,
                        lp.intensity_unit,
                    )
                )
            else:
                lod_mhc_idx.append(
                    (
                        _add_mhc(lp.detected_item),
                        _add_mhc(lp.below_lod_item),
                        float(lp.margin_log10),
                        eff_w,
                        lp.intensity_unit,
                    )
                )

    if not mhc_items and not bulk_items:
        return None, {}

    mhc_preds = _predict_mhc_items_intensity(model, mhc_items) if mhc_items else None
    bulk_preds = _predict_bulk_items_flyability(model, bulk_items) if bulk_items else None

    loss_terms: list[torch.Tensor] = []
    raw_metrics: dict[str, torch.Tensor] = {}

    # Objective 1 (closed-form per-sample offset + reported_lloq Tobit) & Objective 4 (Rank-Gauss)
    if group_slices and mhc_preds is not None:
        tobit_losses: list[torch.Tensor] = []
        rg_losses: list[torch.Tensor] = []
        for unit_s, det_i, det_y, det_rg, lloq_i, lloq_b in group_slices:
            idx_t = torch.tensor(det_i, device=dev, dtype=torch.long)
            p_det = mhc_preds.index_select(0, idx_t)
            y_det = torch.tensor(det_y, device=dev, dtype=torch.float32)
            if cfg.offset_tobit_weight > 0.0:
                p_ll = (
                    mhc_preds.index_select(0, torch.tensor(lloq_i, device=dev, dtype=torch.long))
                    if lloq_i
                    else None
                )
                y_ll = torch.tensor(lloq_b, device=dev, dtype=torch.float32) if lloq_i else None
                a_u = unit_compression_slope(unit_s, tmt_slope=eff_tmt, device=dev)
                l_ot, _ = closed_form_sample_offset_tobit_loss(
                    p_det,
                    y_det,
                    pred_lloq=p_ll,
                    target_lloq_bound=y_ll,
                    unit_slope=a_u,
                    rank_only=(unit_s in RANK_ONLY_MS_INTENSITY_UNITS),
                    huber_beta=cfg.huber_beta,
                    tobit_sigma=cfg.tobit_sigma_log10,
                )
                if l_ot is not None:
                    tobit_losses.append(l_ot)
            if cfg.rank_gauss_weight > 0.0:
                rg_t = torch.tensor(det_rg, device=dev, dtype=torch.float32)
                l_rg = within_sample_rank_gauss_loss(p_det, rg_t)
                if l_rg is not None:
                    rg_losses.append(l_rg)
        if tobit_losses:
            l_ot_mean = torch.stack(tobit_losses).mean()
            loss_terms.append(float(cfg.offset_tobit_weight) * l_ot_mean)
            raw_metrics["loss_ms_offset_tobit"] = l_ot_mean.detach()
        if rg_losses:
            l_rg_mean = torch.stack(rg_losses).mean()
            loss_terms.append(float(cfg.rank_gauss_weight) * l_rg_mean)
            raw_metrics["loss_ms_rank_gauss"] = l_rg_mean.detach()

    def _pair_slopes_and_cont_mask(units: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        slopes = torch.stack(
            [unit_compression_slope(u, tmt_slope=eff_tmt, device=dev) for u in units]
        )
        cont = torch.tensor(
            [u not in RANK_ONLY_MS_INTENSITY_UNITS for u in units],
            device=dev,
            dtype=torch.bool,
        )
        return slopes, cont

    # Objective 2a: Bulk same-protein pairs -> pure flyability g_theta
    if bulk_sp_idx and bulk_preds is not None:
        i_t = torch.tensor([x[0] for x in bulk_sp_idx], device=dev, dtype=torch.long)
        j_t = torch.tensor([x[1] for x in bulk_sp_idx], device=dev, dtype=torch.long)
        dy_t = torch.tensor([x[2] for x in bulk_sp_idx], device=dev, dtype=torch.float32)
        slopes, cont_m = _pair_slopes_and_cont_mask([x[3] for x in bulk_sp_idx])
        l_bsp = pairwise_huber_log_ratio_loss(
            bulk_preds.index_select(0, i_t),
            bulk_preds.index_select(0, j_t),
            dy_t,
            unit_slopes=slopes,
            active_mask=cont_m,
            huber_beta=cfg.huber_beta,
        )
        if l_bsp is not None:
            loss_terms.append(float(cfg.bulk_same_protein_weight) * l_bsp)
            raw_metrics["loss_ms_bulk_same_protein"] = l_bsp.detach()

    # Objective 2b: MHC-MS same-protein pairs -> cancels E_p and b_s
    if mhc_sp_idx and mhc_preds is not None:
        i_t = torch.tensor([x[0] for x in mhc_sp_idx], device=dev, dtype=torch.long)
        j_t = torch.tensor([x[1] for x in mhc_sp_idx], device=dev, dtype=torch.long)
        dy_t = torch.tensor([x[2] for x in mhc_sp_idx], device=dev, dtype=torch.float32)
        slopes, cont_m = _pair_slopes_and_cont_mask([x[3] for x in mhc_sp_idx])
        p_i = mhc_preds.index_select(0, i_t)
        p_j = mhc_preds.index_select(0, j_t)
        l_msp = pairwise_huber_log_ratio_loss(
            p_i, p_j, dy_t, unit_slopes=slopes, active_mask=cont_m, huber_beta=cfg.huber_beta
        )
        l_msp_r = deadbanded_pairwise_rank_loss(
            p_i, p_j, dy_t, deadband=cfg.rank_deadband_log10, temperature=cfg.rank_temperature
        )
        parts = [x for x in (l_msp, l_msp_r) if x is not None]
        if parts:
            l_m = torch.stack(parts).mean()
            loss_terms.append(float(cfg.mhc_same_protein_weight) * l_m)
            raw_metrics["loss_ms_mhc_same_protein"] = l_m.detach()

    # Objective 3: Within-sample deadbanded Bradley-Terry rank + Huber log-ratio
    if ws_pair_idx and mhc_preds is not None:
        i_t = torch.tensor([x[0] for x in ws_pair_idx], device=dev, dtype=torch.long)
        j_t = torch.tensor([x[1] for x in ws_pair_idx], device=dev, dtype=torch.long)
        dy_t = torch.tensor([x[2] for x in ws_pair_idx], device=dev, dtype=torch.float32)
        slopes, cont_m = _pair_slopes_and_cont_mask([x[3] for x in ws_pair_idx])
        p_i = mhc_preds.index_select(0, i_t)
        p_j = mhc_preds.index_select(0, j_t)
        if cfg.within_sample_rank_weight > 0.0:
            l_rk = deadbanded_pairwise_rank_loss(
                p_i, p_j, dy_t, deadband=cfg.rank_deadband_log10, temperature=cfg.rank_temperature
            )
            if l_rk is not None:
                loss_terms.append(float(cfg.within_sample_rank_weight) * l_rk)
                raw_metrics["loss_ms_within_sample_rank"] = l_rk.detach()
        if cfg.within_sample_huber_weight > 0.0:
            l_hb = pairwise_huber_log_ratio_loss(
                p_i, p_j, dy_t, unit_slopes=slopes, active_mask=cont_m, huber_beta=cfg.huber_beta
            )
            if l_hb is not None:
                loss_terms.append(float(cfg.within_sample_huber_weight) * l_hb)
                raw_metrics["loss_ms_within_sample_huber"] = l_hb.detach()

    # Objective 5a: 2x2 Cross-Arm Double-Difference (cancels flyabilities + arm run gains)
    if dd_idx and mhc_preds is not None:
        ia_t = torch.tensor([x[0] for x in dd_idx], device=dev, dtype=torch.long)
        ib_t = torch.tensor([x[1] for x in dd_idx], device=dev, dtype=torch.long)
        ja_t = torch.tensor([x[2] for x in dd_idx], device=dev, dtype=torch.long)
        jb_t = torch.tensor([x[3] for x in dd_idx], device=dev, dtype=torch.long)
        dd_t = torch.tensor([x[4] for x in dd_idx], device=dev, dtype=torch.float32)
        slopes, _ = _pair_slopes_and_cont_mask([x[5] for x in dd_idx])
        l_dd = double_difference_loss(
            mhc_preds.index_select(0, ia_t),
            mhc_preds.index_select(0, ib_t),
            mhc_preds.index_select(0, ja_t),
            mhc_preds.index_select(0, jb_t),
            dd_t,
            unit_slopes=slopes,
            huber_beta=cfg.huber_beta,
        )
        if l_dd is not None:
            loss_terms.append(float(cfg.double_diff_weight) * l_dd)
            raw_metrics["loss_ms_double_diff"] = l_dd.detach()

    # Objective 5b: Detected-vs-below-LoD asymmetric margin pairs weighted by lod_basis
    if (lod_mhc_idx or lod_bulk_idx) and cfg.asymmetric_lod_weight > 0.0:
        lod_parts: list[torch.Tensor] = []
        for idx_list, pred_vec in ((lod_mhc_idx, mhc_preds), (lod_bulk_idx, bulk_preds)):
            if not idx_list or pred_vec is None:
                continue
            i_t = torch.tensor([x[0] for x in idx_list], device=dev, dtype=torch.long)
            j_t = torch.tensor([x[1] for x in idx_list], device=dev, dtype=torch.long)
            m_t = torch.tensor([x[2] for x in idx_list], device=dev, dtype=torch.float32)
            w_t = torch.tensor([x[3] for x in idx_list], device=dev, dtype=torch.float32)
            slopes, _ = _pair_slopes_and_cont_mask([x[4] for x in idx_list])
            l_al = asymmetric_lod_margin_loss(
                pred_vec.index_select(0, i_t),
                pred_vec.index_select(0, j_t),
                m_t,
                w_t,
                unit_slopes=slopes,
                smooth_beta=cfg.asymmetric_lod_beta,
            )
            if l_al is not None:
                lod_parts.append(l_al)
        if lod_parts:
            l_lod = torch.stack(lod_parts).mean()
            loss_terms.append(float(cfg.asymmetric_lod_weight) * l_lod)
            raw_metrics["loss_ms_asymmetric_lod"] = l_lod.detach()

    if not loss_terms:
        return None, {}
    total = torch.stack(loss_terms).sum().to(dtype=dt)
    raw_metrics["loss_indirect_ms_total"] = total.detach().float()
    if defer_metric_sync:
        return total, {k: v.float().reshape(()) for k, v in raw_metrics.items()}
    return total, {k: float(v.item()) for k, v in raw_metrics.items()}


# ---------------------------------------------------------------------------
# Objective 6: 4-Metric Unseen-Study Evaluation & Ablation Suite (#243)
# ---------------------------------------------------------------------------


def _spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import spearmanr

    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    res = spearmanr(x, y)
    val = float(getattr(res, "statistic", res[0]))
    return val if math.isfinite(val) else float("nan")


def _pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    r = float(np.corrcoef(x, y)[0, 1])
    return r if math.isfinite(r) else float("nan")


def _ndcg_at_k(y_true_log10: np.ndarray, y_pred: np.ndarray, k: int = 20) -> float:
    """Compute NDCG@k on non-negative min-shifted log-intensities."""
    n = len(y_true_log10)
    if n < 2:
        return float("nan")
    kk = min(int(k), n)
    # Shift relevance to strictly non-negative gains (preserving exact log-intensity ordering)
    rel = np.asarray(y_true_log10, dtype=np.float64) - float(np.min(y_true_log10))
    gains = np.expm1(np.clip(rel, 0.0, 8.0))
    if float(np.max(gains)) <= 0.0:
        return float("nan")
    disc = 1.0 / np.log2(np.arange(2, kk + 2, dtype=np.float64))
    pred_order = np.argsort(-np.asarray(y_pred, dtype=np.float64))[:kk]
    ideal_order = np.argsort(-gains)[:kk]
    dcg = float(np.sum(gains[pred_order] * disc))
    idcg = float(np.sum(gains[ideal_order] * disc))
    return (dcg / idcg) if idcg > 0.0 else float("nan")


def _binary_auroc_auprc(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    yt = np.asarray(y_true, dtype=np.int32)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan"), float("nan")
    order = np.argsort(-ys, kind="mergesort")
    yt_s = yt[order]
    tp = np.cumsum(yt_s == 1).astype(np.float64)
    fp = np.cumsum(yt_s == 0).astype(np.float64)
    tpr = tp / float(n_pos)
    fpr = fp / float(n_neg)
    _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    auroc = float(_trapz(tpr, fpr)) if _trapz is not None else float("nan")
    prec = tp / np.maximum(tp + fp, 1.0)
    auprc = float(np.sum(prec[yt_s == 1]) / float(n_pos))
    return auroc, auprc


def evaluate_indirect_ms_intensity_suite(
    *,
    within_sample_records: Sequence[tuple[int | str, float, float]] = (),
    perturbation_deltas: Sequence[tuple[float, float]] = (),
    absolute_calibration_records: Sequence[tuple[float, float]] = (),
    monoallelic_presentation_records: Sequence[tuple[int, float]] = (),
    ndcg_k: int = 20,
    min_sample_size: int = 5,
) -> dict[str, Any]:
    """Compute all four orthogonal #243 unseen-study evaluation metrics cleanly.

    Inputs:
      1. ``within_sample_records``: ``(sample_id, true_log10_intensity, pred_intensity)``
      2. ``perturbation_deltas``: ``(true_delta_log2, pred_delta_log2)``
      3. ``absolute_calibration_records``: ``(true_log10_abs, pred_intensity)``
         for ``copies_per_cell`` / ``fmol`` anchors
      4. ``monoallelic_presentation_records``: ``(label_0_or_1, pred_presentation_score)``
    """
    out: dict[str, Any] = {}

    # Metric 1: Within-sample Spearman rho & NDCG@k on held-out quantitative MS runs
    by_sample: dict[int | str, tuple[list[float], list[float]]] = {}
    for sid, yt, yp in within_sample_records:
        if math.isfinite(float(yt)) and math.isfinite(float(yp)):
            ys_l, ps_l = by_sample.setdefault(sid, ([], []))
            ys_l.append(float(yt))
            ps_l.append(float(yp))
    rhos: list[float] = []
    ndcgs: list[float] = []
    for yt_l, yp_l in by_sample.values():
        if len(yt_l) < int(min_sample_size):
            continue
        yt_a = np.asarray(yt_l, dtype=np.float64)
        yp_a = np.asarray(yp_l, dtype=np.float64)
        r = _spearman_rho(yt_a, yp_a)
        nd = _ndcg_at_k(yt_a, yp_a, k=ndcg_k)
        if math.isfinite(r):
            rhos.append(r)
        if math.isfinite(nd):
            ndcgs.append(nd)
    out["within_sample"] = {
        "n_samples": len(rhos),
        "median_spearman": float(np.median(rhos)) if rhos else float("nan"),
        "mean_spearman": float(np.mean(rhos)) if rhos else float("nan"),
        f"median_ndcg@{ndcg_k}": float(np.median(ndcgs)) if ndcgs else float("nan"),
        f"mean_ndcg@{ndcg_k}": float(np.mean(ndcgs)) if ndcgs else float("nan"),
    }

    # Metric 2: Held-out perturbation delta_log2 correlation (f_theta vs g_theta disentanglement)
    p_true = np.array(
        [float(t) for t, p in perturbation_deltas if math.isfinite(t) and math.isfinite(p)],
        dtype=np.float64,
    )
    p_pred = np.array(
        [float(p) for t, p in perturbation_deltas if math.isfinite(t) and math.isfinite(p)],
        dtype=np.float64,
    )
    out["perturbation_delta"] = {
        "n_pairs": int(len(p_true)),
        "spearman": _spearman_rho(p_true, p_pred),
        "pearson": _pearson_r(p_true, p_pred),
    }

    # Metric 3: Held-out absolute copies_per_cell / fmol calibration
    a_true = np.array(
        [
            float(t)
            for t, p in absolute_calibration_records
            if math.isfinite(t) and math.isfinite(p)
        ],
        dtype=np.float64,
    )
    a_pred = np.array(
        [
            float(p)
            for t, p in absolute_calibration_records
            if math.isfinite(t) and math.isfinite(p)
        ],
        dtype=np.float64,
    )
    if len(a_true) >= 3 and np.std(a_pred) > 1e-12:
        slope = float(np.cov(a_pred, a_true, ddof=0)[0, 1] / np.var(a_pred))
        offset = float(np.mean(a_true - a_pred))
        rmse_centered = float(np.sqrt(np.mean(((a_pred + offset) - a_true) ** 2)))
    else:
        slope = float("nan")
        offset = float("nan")
        rmse_centered = float("nan")
    out["absolute_calibration"] = {
        "n_obs": int(len(a_true)),
        "spearman": _spearman_rho(a_true, a_pred),
        "pearson": _pearson_r(a_true, a_pred),
        "slope": slope,
        "offset_adjusted_rmse_log10": rmse_centered,
    }

    # Metric 4: Downstream clean mono-allelic presentation AUROC / AUPRC
    m_true = np.array(
        [int(y) for y, s in monoallelic_presentation_records if math.isfinite(s)],
        dtype=np.int32,
    )
    m_score = np.array(
        [float(s) for _, s in monoallelic_presentation_records if math.isfinite(s)],
        dtype=np.float64,
    )
    auroc, auprc = _binary_auroc_auprc(m_true, m_score)
    out["monoallelic_presentation"] = {
        "n_obs": int(len(m_true)),
        "auroc": auroc,
        "auprc": auprc,
    }
    return out


__all__ = [
    "IndirectMSIntensityConfig",
    "asymmetric_lod_margin_loss",
    "closed_form_sample_offset_tobit_loss",
    "compute_v8_indirect_ms_intensity_loss",
    "deadbanded_pairwise_rank_loss",
    "double_difference_loss",
    "evaluate_indirect_ms_intensity_suite",
    "pairwise_huber_log_ratio_loss",
    "unit_compression_slope",
    "within_sample_rank_gauss_loss",
]
