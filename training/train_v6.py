"""Vectorized multi-modality causal training loss and microbatched step for ``PrestoV6``.

Consumes ``PrestoV6.forward_batch(...)`` directly (zero per-row Python prediction dicts
during training) and supervises EVERY node of the 6-module causal DAG:
  - **Q0 (`affinity`, `stability`):** Censored Smooth-L1 + within-allele pairwise ranking
    (scoped to same `(detector, study)` for IC50; cross-study for `half_life`) + BCE on
    `qualitative_binding`.
  - **Q1 (`processing`):** BCE on `digest_observation` (`soh2024_digestion`),
    `proteasome_observation` (`MAPP`), and `elution_processing_observation`.
  - **Q2/Q3/Q4 (`elution` & `ms_detectability`):** Effective-weight focal BCE + in-bag
    listwise InfoNCE ranking loss over each elution positive & its same-allele decoys.
  - **Q5 (`tcell` & `receptor_docking`):** BCE on `tcell_response` (routed to
    `pmhc_multimer` vs. functional tracks) + live host-aware contrastive BCE supervising
    `ReceptorDockingModule` on `CD8` vs `CD4` rows.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
from torch.nn import functional as F

from ..data.ectodomain import ReceptorInput, resolve_receptor
from ..data.modular import Observation
from ..models.presto_v6 import PrestoV6
from .famo import FAMOBalancer

_AFFINITY_EPS = frozenset({"ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50"})
_STABILITY_EPS = frozenset({"half_life", "koff", "kon", "tm", "td50"})
_PROCESSING_EPS = frozenset(
    {"digest_observation", "proteasome_observation", "elution_processing_observation"}
)
_ELUTION_EPS = frozenset({"elution_observation", "untyped_mhc_ms_observation"})
_MS_DETECT_EPS = frozenset({"bulk_observation", "ms_response"})


def build_v6_param_groups(
    model: PrestoV6,
    *,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    scalar_lr_mult: float = 8.0,
    pocket_lr_mult: float = 2.5,
) -> list[dict[str, Any]]:
    """Build AdamW parameter groups that prevent starved physics scalars and pocket factors.

    - 0-D / small physics calibration scalars (``aff_scale_raw``, ``pres_bias``, ``tau_scale_raw``,
      ``endpoint_slope_raw``, ``endpoint_bias``, ``method_axis_bias``, ``pocket_*_scale``,
      ``koff_head.bias``, ``kon_head.bias``, ``track_offsets``): ``scalar_lr_mult * lr``, ``wd=0``.
    - Pocket bilinear contact factors (``pocket_basis.pep_u/mhc_v/pep_bias/mhc_bias``):
      ``pocket_lr_mult * lr``, ``wd=0``.
    - Normalization / bias parameters: ``1.0 * lr``, ``wd=0``.
    - Core weight matrices: ``1.0 * lr``, ``wd=weight_decay``.
    """
    scalar_keys = (
        "aff_scale_raw",
        "aff_center",
        "pres_bias",
        "tau_scale_raw",
        "route_avail_scale",
        "pocket_dg_scale",
        "pocket_koff_scale",
        "pocket_elut_scale",
        "endpoint_slope_raw",
        "endpoint_bias",
        "method_axis_bias",
        "qual_temp_raw",
        "qual_cutoff",
        "tm_slope_raw",
        "tm_intercept",
        "td50_offset",
        "ip_koff_recovery_raw",
        "track_offsets",
        "koff_head.bias",
        "kon_head.bias",
        "mm_aff_w",
        "mm_stab_w",
        "mm_bias",
        "func_pres_w",
        "func_exog_aff_w",
        "func_bias",
        "destructive_weight_raw",
        "empty_a_cost_raw",
        "empty_f_cost_raw",
    )
    pocket_keys = (
        "pocket_basis.pep_u",
        "pocket_basis.mhc_v",
        "pocket_basis.pep_bias",
        "pocket_basis.mhc_bias",
    )
    g_scalar: list[torch.nn.Parameter] = []
    g_pocket: list[torch.nn.Parameter] = []
    g_nodecay: list[torch.nn.Parameter] = []
    g_decay: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in scalar_keys):
            g_scalar.append(p)
        elif any(k in name for k in pocket_keys):
            g_pocket.append(p)
        elif p.ndim < 2 or name.endswith(".bias") or "norm" in name.lower():
            g_nodecay.append(p)
        else:
            g_decay.append(p)
    groups: list[dict[str, Any]] = []
    if g_decay:
        groups.append({"params": g_decay, "lr": lr, "weight_decay": weight_decay, "lr_mult": 1.0})
    if g_nodecay:
        groups.append({"params": g_nodecay, "lr": lr, "weight_decay": 0.0, "lr_mult": 1.0})
    if g_pocket:
        groups.append(
            {
                "params": g_pocket,
                "lr": lr * pocket_lr_mult,
                "weight_decay": 0.0,
                "lr_mult": pocket_lr_mult,
            }
        )
    if g_scalar:
        groups.append(
            {
                "params": g_scalar,
                "lr": lr * scalar_lr_mult,
                "weight_decay": 0.0,
                "lr_mult": scalar_lr_mult,
            }
        )
    return groups


def _censored_smooth_l1_vec(
    pred: torch.Tensor, target: torch.Tensor, qual_code: torch.Tensor, beta: float = 0.5
) -> torch.Tensor:
    """Vectorized censored Smooth-L1 (`qual_code`: 0='=', 1='>', -1='<')."""
    err = torch.where(
        qual_code > 0,
        (target - pred).clamp_min(0.0),
        torch.where(qual_code < 0, (pred - target).clamp_min(0.0), (pred - target).abs()),
    )
    return torch.where(err < beta, 0.5 * err * err / beta, err - 0.5 * beta)


def _weighted_mean(losses: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return (losses * weights).sum() / weights.sum().clamp_min(1e-6)


def _pairwise_rank_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    groups: Sequence[tuple[Any, ...]],
    *,
    min_diff: float = 0.5,
    margin: float = 0.25,
) -> torch.Tensor | None:
    """Lightweight within-group pairwise ranking loss aligned with held-out Spearman."""
    by_g: dict[tuple[Any, ...], list[int]] = {}
    for idx, g in enumerate(groups):
        by_g.setdefault(g, []).append(idx)
    terms: list[torch.Tensor] = []
    for idxs in by_g.values():
        if len(idxs) < 2:
            continue
        it = torch.tensor(idxs, dtype=torch.long, device=preds.device)
        p = preds.index_select(0, it)
        y = targets.index_select(0, it)
        dy = y.unsqueeze(1) - y.unsqueeze(0)
        dp = p.unsqueeze(1) - p.unsqueeze(0)
        mask = dy.abs() >= float(min_diff)
        if not bool(mask.any()):
            continue
        sgn = torch.sign(dy[mask])
        terms.append(F.softplus(float(margin) - sgn * dp[mask]).mean())
    return torch.stack(terms).mean() if terms else None


def _in_bag_listwise_infonce(
    logits: torch.Tensor,
    rows: Sequence[Observation],
    elut_idxs: list[int],
    *,
    temp: float = 1.0,
) -> torch.Tensor | None:
    """In-bag listwise InfoNCE over each elution positive and its same-bag negatives."""
    by_bag: dict[tuple[str, ...], tuple[list[int], list[int]]] = {}
    for idx in elut_idxs:
        r = rows[idx]
        if not r.mhc:
            continue
        bag_k = tuple(sorted(f"{m.groove1[:16]}:{m.groove2[:16]}" for m in r.mhc))
        pos_l, neg_l = by_bag.setdefault(bag_k, ([], []))
        if r.value is not None and float(r.value) >= 0.5:
            pos_l.append(idx)
        else:
            neg_l.append(idx)
    terms: list[torch.Tensor] = []
    inv_t = 1.0 / max(1e-3, float(temp))
    for pos_l, neg_l in by_bag.values():
        if not pos_l or not neg_l:
            continue
        neg_t = logits[torch.tensor(neg_l, dtype=torch.long, device=logits.device)] * inv_t
        neg_lse = torch.logsumexp(neg_t, dim=0)
        pos_t = logits[torch.tensor(pos_l, dtype=torch.long, device=logits.device)] * inv_t
        # -log(exp(s_pos) / (exp(s_pos) + sum_neg exp(s_neg))) = softplus(neg_lse - s_pos)
        terms.append(F.softplus(neg_lse - pos_t).mean())
    return torch.stack(terms).mean() if terms else None


def compute_v6_batch_loss(
    model: PrestoV6,
    rows: Sequence[Observation],
    *,
    receptors: Sequence[str | ReceptorInput] = ("CD8", "CD4", "coreceptor_independent"),
    neg_focal_gamma: float = 2.0,
    elution_listwise_weight: float = 0.08,
    quant_pairwise_weight: float = 0.25,
    docking_loss_weight: float = 0.25,
    famo_balancer: FAMOBalancer | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Run one vectorized ``PrestoV6.forward_batch`` pass and compute grouped losses."""
    b = model.forward_batch(rows, receptors=receptors, compute_receptors=True)
    prim: torch.Tensor = b["primary_values"]
    dev, dt = prim.device, prim.dtype

    # Partition row indices by modality family in one linear scan
    aff_reg_i: list[int] = []
    aff_reg_y: list[float] = []
    aff_reg_q: list[int] = []
    aff_reg_w: list[float] = []
    aff_rank_g: list[tuple[Any, ...]] = []
    qual_i: list[int] = []
    qual_y: list[float] = []
    qual_w: list[float] = []

    stab_i: list[int] = []
    stab_y: list[float] = []
    stab_q: list[int] = []
    stab_w: list[float] = []
    stab_rank_g: list[tuple[Any, ...]] = []

    proc_i: list[int] = []
    proc_y: list[float] = []
    proc_w: list[float] = []

    elut_i: list[int] = []
    elut_y: list[float] = []
    elut_w: list[float] = []
    elut_focal: list[bool] = []
    elut_obs_i: list[int] = []

    msdet_i: list[int] = []
    msdet_y: list[float] = []
    msdet_w: list[float] = []

    tc_i: list[int] = []
    tc_y: list[float] = []
    tc_w: list[float] = []

    dock_logits_cd8: list[torch.Tensor] = []
    dock_logits_cd4: list[torch.Tensor] = []
    dock_y_cd8: list[float] = []

    dock_u = b["dock_unique"]
    row_best = b["row_best_cand"]
    cand_m4 = b["cand_mhc4d_ids"]

    for idx, row in enumerate(rows):
        if row.value is None:
            continue
        w = float(row.provenance.get("loss_weight", 1.0)) if row.provenance else 1.0
        ep = row.endpoint
        val = float(row.value)
        qc = 1 if row.qualifier == ">" else (-1 if row.qualifier == "<" else 0)

        if ep in _AFFINITY_EPS:
            aff_reg_i.append(idx)
            aff_reg_y.append(math.log10(max(val, 1e-12)))
            aff_reg_q.append(qc)
            aff_reg_w.append(w)
            det = row.assay_method.detector if row.assay_method else "unknown"
            al_k = row.mhc[0].groove1[:16] if row.mhc else ""
            aff_rank_g.append((al_k, ep, det, row.source))
        elif ep == "qualitative_binding":
            qual_i.append(idx)
            qual_y.append(val)
            qual_w.append(w)
        elif ep in _STABILITY_EPS:
            stab_i.append(idx)
            stab_y.append(
                math.log10(max(val, 1e-12)) if ep in ("half_life", "koff", "kon") else val
            )
            stab_q.append(qc)
            stab_w.append(w)
            al_k = row.mhc[0].groove1[:16] if row.mhc else ""
            stab_rank_g.append((al_k, ep))
        elif ep in _PROCESSING_EPS:
            proc_i.append(idx)
            proc_y.append(val)
            proc_w.append(w)
        elif ep in _ELUTION_EPS:
            elut_i.append(idx)
            elut_y.append(val)
            elut_w.append(w)
            elut_focal.append(ep == "elution_observation")
            if ep == "elution_observation":
                elut_obs_i.append(idx)
        elif ep in _MS_DETECT_EPS:
            msdet_i.append(idx)
            msdet_y.append(val)
            msdet_w.append(w)
        elif ep == "tcell_response":
            tc_i.append(idx)
            tc_y.append(val)
            tc_w.append(w)

        bc = row_best[idx]
        if (
            bc >= 0
            and dock_u
            and row.context.coreceptor in ("CD8", "CD4")
            and (ep != "tcell_response" or val >= 0.5)
        ):
            mi = cand_m4[bc]
            sp = row.mhc[0].species1 if row.mhc else None
            cd8_k = resolve_receptor("CD8", species=sp).name
            cd4_k = resolve_receptor("CD4", species=sp).name
            if cd8_k not in dock_u:
                cd8_k = "human_CD8"
            if cd4_k not in dock_u:
                cd4_k = "human_CD4"
            if cd8_k in dock_u and cd4_k in dock_u:
                dock_logits_cd8.append(dock_u[cd8_k]["logit"][mi])
                dock_logits_cd4.append(dock_u[cd4_k]["logit"][mi])
                dock_y_cd8.append(1.0 if row.context.coreceptor == "CD8" else 0.0)

    mean_by_fam: dict[str, torch.Tensor] = {}
    metrics: dict[str, float] = {}

    # Affinity family (regression + qualitative + scoped pairwise rank)
    aff_parts: list[torch.Tensor] = []
    if aff_reg_i:
        p = prim[torch.tensor(aff_reg_i, dtype=torch.long, device=dev)]
        y = torch.tensor(aff_reg_y, device=dev, dtype=dt)
        q = torch.tensor(aff_reg_q, device=dev, dtype=torch.long)
        w_t = torch.tensor(aff_reg_w, device=dev, dtype=dt)
        aff_parts.append(_weighted_mean(_censored_smooth_l1_vec(p, y, q), w_t))
        if quant_pairwise_weight > 0.0:
            exact_idx = [i for i, qq in enumerate(aff_reg_q) if qq == 0]
            if len(exact_idx) >= 2:
                ei = torch.tensor(exact_idx, dtype=torch.long, device=dev)
                pr = _pairwise_rank_loss(
                    p.index_select(0, ei),
                    y.index_select(0, ei),
                    [aff_rank_g[i] for i in exact_idx],
                )
                if pr is not None:
                    aff_parts.append(float(quant_pairwise_weight) * pr)
    if qual_i:
        p = prim[torch.tensor(qual_i, dtype=torch.long, device=dev)]
        y = torch.tensor(qual_y, device=dev, dtype=dt)
        w_t = torch.tensor(qual_w, device=dev, dtype=dt)
        aff_parts.append(
            _weighted_mean(F.binary_cross_entropy_with_logits(p, y, reduction="none"), w_t)
        )
    if aff_parts:
        mean_by_fam["affinity"] = torch.stack(aff_parts).sum()
        metrics["loss_affinity"] = float(mean_by_fam["affinity"].detach().item())

    # Stability family (censored Smooth-L1 + cross-study pairwise rank)
    if stab_i:
        p = prim[torch.tensor(stab_i, dtype=torch.long, device=dev)]
        y = torch.tensor(stab_y, device=dev, dtype=dt)
        q = torch.tensor(stab_q, device=dev, dtype=torch.long)
        w_t = torch.tensor(stab_w, device=dev, dtype=dt)
        s_loss = _weighted_mean(_censored_smooth_l1_vec(p, y, q), w_t)
        if quant_pairwise_weight > 0.0:
            exact_idx = [i for i, qq in enumerate(stab_q) if qq == 0]
            if len(exact_idx) >= 2:
                ei = torch.tensor(exact_idx, dtype=torch.long, device=dev)
                pr = _pairwise_rank_loss(
                    p.index_select(0, ei),
                    y.index_select(0, ei),
                    [stab_rank_g[i] for i in exact_idx],
                )
                if pr is not None:
                    s_loss = s_loss + float(quant_pairwise_weight) * pr
        mean_by_fam["stability"] = s_loss
        metrics["loss_stability"] = float(s_loss.detach().item())

    # Processing family (Q1: soh2024_digestion, MAPP, elution_processing)
    if proc_i:
        p = prim[torch.tensor(proc_i, dtype=torch.long, device=dev)]
        y = torch.tensor(proc_y, device=dev, dtype=dt)
        w_t = torch.tensor(proc_w, device=dev, dtype=dt)
        p_loss = _weighted_mean(F.binary_cross_entropy_with_logits(p, y, reduction="none"), w_t)
        mean_by_fam["processing"] = p_loss
        metrics["loss_processing"] = float(p_loss.detach().item())

    # Elution / MS family (effective-weight focal BCE + in-bag listwise InfoNCE)
    if elut_i:
        p = prim[torch.tensor(elut_i, dtype=torch.long, device=dev)]
        y = torch.tensor(elut_y, device=dev, dtype=dt)
        w_t = torch.tensor(elut_w, device=dev, dtype=dt)
        bce = F.binary_cross_entropy_with_logits(p, y, reduction="none")
        if neg_focal_gamma > 0.0:
            f_mask = torch.tensor(elut_focal, device=dev, dtype=torch.bool) & (y < 0.5)
            prob = torch.sigmoid(p.detach()).clamp_min(1e-4)
            bce = torch.where(f_mask, bce * (prob ** float(neg_focal_gamma)), bce)
        e_loss = _weighted_mean(bce, w_t)
        if elution_listwise_weight > 0.0 and elut_obs_i:
            nce = _in_bag_listwise_infonce(prim, rows, elut_obs_i)
            if nce is not None:
                e_loss = e_loss + float(elution_listwise_weight) * nce
                metrics["loss_elution_infonce"] = float(nce.detach().item())
        mean_by_fam["elution"] = e_loss
        metrics["loss_elution"] = float(e_loss.detach().item())

    # Auxiliary bulk MS detectability (isolated from elution BCE so y=1 bulk never inflates decoys)
    if msdet_i:
        p = prim[torch.tensor(msdet_i, dtype=torch.long, device=dev)]
        y = torch.tensor(msdet_y, device=dev, dtype=dt)
        w_t = torch.tensor(msdet_w, device=dev, dtype=dt)
        m_loss = _weighted_mean(F.binary_cross_entropy_with_logits(p, y, reduction="none"), w_t)
        mean_by_fam["ms_detect"] = m_loss
        metrics["loss_ms_detect"] = float(m_loss.detach().item())

    # T-cell family
    if tc_i:
        p = prim[torch.tensor(tc_i, dtype=torch.long, device=dev)]
        y = torch.tensor(tc_y, device=dev, dtype=dt)
        w_t = torch.tensor(tc_w, device=dev, dtype=dt)
        t_loss = _weighted_mean(F.binary_cross_entropy_with_logits(p, y, reduction="none"), w_t)
        mean_by_fam["tcell"] = t_loss
        metrics["loss_tcell"] = float(t_loss.detach().item())

    # Live sequence-conditioned receptor docking supervision
    if dock_logits_cd8:
        l8 = torch.stack(dock_logits_cd8)
        l4 = torch.stack(dock_logits_cd4)
        y8 = torch.tensor(dock_y_cd8, device=dev, dtype=dt)
        d_loss = 0.5 * (
            F.binary_cross_entropy_with_logits(l8, y8)
            + F.binary_cross_entropy_with_logits(l4, 1.0 - y8)
        )
        mean_by_fam["docking"] = d_loss
        metrics["loss_docking"] = float(d_loss.detach().item())

    if not mean_by_fam:
        return torch.zeros((), device=dev, requires_grad=True), metrics

    core_fams = {k: v for k, v in mean_by_fam.items() if k != "docking"}
    if famo_balancer is not None and core_fams:
        w_map = famo_balancer.weights()
        famo_terms = [w_map[k] * v for k, v in core_fams.items() if k in w_map]
        famo_w_sum = sum(w_map[k] for k in core_fams if k in w_map)
        extra = [v for k, v in core_fams.items() if k not in w_map]
        total = (
            torch.stack(famo_terms).sum() / famo_w_sum
            if (famo_terms and famo_w_sum > 0.0)
            else torch.zeros((), device=dev)
        )
        if extra:
            total = total + 0.25 * torch.stack(extra).mean()
        famo_balancer.update(
            {k: float(v.detach().item()) for k, v in core_fams.items() if k in w_map}
        )
    else:
        total = (
            torch.stack(list(core_fams.values())).mean()
            if core_fams
            else torch.zeros((), device=dev)
        )

    if "docking" in mean_by_fam:
        total = total + float(docking_loss_weight) * mean_by_fam["docking"]

    metrics["loss_total"] = float(total.detach().item())
    return total, metrics


def train_step_v6(
    model: PrestoV6,
    optimizer: torch.optim.Optimizer,
    rows: Sequence[Observation],
    *,
    receptors: Sequence[str | ReceptorInput] = ("CD8", "CD4", "coreceptor_independent"),
    neg_focal_gamma: float = 2.0,
    elution_listwise_weight: float = 0.08,
    quant_pairwise_weight: float = 0.25,
    docking_loss_weight: float = 0.25,
    max_grad_norm: float = 5.0,
    micro_batch_max_rows: int = 0,
    use_bf16: bool = False,
    famo_balancer: FAMOBalancer | None = None,
) -> dict[str, float]:
    """Execute one microbatched, length-sorted gradient step for ``PrestoV6``."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    dev_type = next(model.parameters()).device.type
    amp_ctx = torch.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=bool(use_bf16))

    n = len(rows)
    if micro_batch_max_rows > 0 and n > micro_batch_max_rows:
        # Length-sorted microbatching reduces padding waste & peak VRAM with zero math change
        ordered = sorted(rows, key=lambda r: len(r.peptide))
        chunks = [ordered[i : i + micro_batch_max_rows] for i in range(0, n, micro_batch_max_rows)]
    else:
        chunks = [list(rows)]

    agg_metrics: dict[str, float] = {}
    k_chunks = float(len(chunks))
    for chunk in chunks:
        frac = float(len(chunk)) / float(max(1, n))
        with amp_ctx:
            loss, m_chunk = compute_v6_batch_loss(
                model,
                chunk,
                receptors=receptors,
                neg_focal_gamma=neg_focal_gamma,
                elution_listwise_weight=elution_listwise_weight,
                quant_pairwise_weight=quant_pairwise_weight,
                docking_loss_weight=docking_loss_weight,
                famo_balancer=famo_balancer if len(chunks) == 1 else None,
            )
            (loss * frac).backward()
        for k, v in m_chunk.items():
            agg_metrics[k] = agg_metrics.get(k, 0.0) + v * frac
    if famo_balancer is not None and len(chunks) > 1:
        famo_balancer.update(
            {
                fam: agg_metrics[f"loss_{fam}"]
                for fam in famo_balancer.families
                if f"loss_{fam}" in agg_metrics
            }
        )
    gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm).item())
    optimizer.step()
    agg_metrics["gnorm"] = gnorm
    agg_metrics["micro_batches"] = k_chunks
    return agg_metrics
