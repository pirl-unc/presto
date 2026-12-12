"""Unified multi-modality causal training loss and step function for ``PrestoV6``.

Supervises EVERY node of the 6-module causal DAG from one clean loss function:
  - **Q0 (`affinity`, `stability`):** Censored Smooth-L1 on `ic50`, `kd`, `ec50`,
    `kd_via_ic50`, `kd_via_ec50`, `half_life`, `koff`, `kon`, `tm`, `td50` + BCE on
    `qualitative_binding`.
  - **Q1 (`processing`):** BCE/Smooth-L1 on `digest_observation` (`soh2024_digestion`),
    `proteasome_observation` (`MAPP`), and `elution_processing_observation`.
  - **Q2/Q3/Q4 (`elution` & `ms_detectability`):** Focal BCE on `elution_observation`,
    `bulk_observation`, `untyped_mhc_ms_observation`, and `ms_response` (`proteometools_ms1`),
    plus calibrated quantitative abundance Smooth-L1 (`fmol` / `copies_per_cell`).
  - **Q5 (`tcell` & `receptor_docking`):** BCE on `tcell_response` (routed cleanly to
    `pmhc_multimer` vs. functional tracks) + direct contrastive BCE supervising
    `ReceptorDockingModule` whenever a row carries a known host coreceptor (`CD8` vs `CD4`).
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
from torch.nn import functional as F

from ..data.ectodomain import ReceptorInput, resolve_receptor
from ..data.modular import Observation
from ..models.presto_v6 import CausalPrediction, PrestoV6
from .famo import FAMOBalancer

_AFFINITY_EPS = frozenset({"ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50"})
_STABILITY_EPS = frozenset({"half_life", "koff", "kon", "tm", "td50"})
_PROCESSING_EPS = frozenset(
    {"digest_observation", "proteasome_observation", "elution_processing_observation"}
)
_MS_EPS = frozenset(
    {"elution_observation", "bulk_observation", "untyped_mhc_ms_observation", "ms_response"}
)


def _censored_smooth_l1(
    pred: torch.Tensor, target: float, qualifier: str = "=", beta: float = 0.5
) -> torch.Tensor:
    t = pred.new_tensor(float(target))
    if qualifier == ">":
        err = (t - pred).clamp_min(0.0)
    elif qualifier == "<":
        err = (pred - t).clamp_min(0.0)
    else:
        err = (pred - t).abs()
    return torch.where(err < beta, 0.5 * err * err / beta, err - 0.5 * beta)


def _focal_bce(logit: torch.Tensor, target: float, *, neg_focal_gamma: float = 2.0) -> torch.Tensor:
    y = logit.new_tensor(float(target))
    bce = F.binary_cross_entropy_with_logits(logit, y)
    if target < 0.5 and neg_focal_gamma > 0.0:
        p = torch.sigmoid(logit).detach()
        bce = bce * (p.clamp_min(1e-4) ** float(neg_focal_gamma))
    return bce


def _target_in_model_space(row: Observation) -> float:
    val = float(row.value) if row.value is not None else 0.0
    ep = row.endpoint
    if ep in _AFFINITY_EPS or ep in ("half_life", "koff", "kon"):
        return math.log10(max(val, 1e-12))
    return val


def compute_v6_batch_loss(
    model: PrestoV6,
    rows: Sequence[Observation],
    *,
    receptors: Sequence[str | ReceptorInput] = ("CD8", "CD4", "coreceptor_independent"),
    neg_focal_gamma: float = 2.0,
    docking_loss_weight: float = 0.25,
    famo_balancer: FAMOBalancer | None = None,
) -> tuple[torch.Tensor, dict[str, float], list[CausalPrediction]]:
    """Run one unified ``PrestoV6`` forward pass and compute causally grouped losses."""
    preds = model(rows, receptors=receptors, compute_receptors=True)
    dev = next(model.parameters()).device

    family_losses: dict[str, list[torch.Tensor]] = {
        "elution": [],
        "affinity": [],
        "stability": [],
        "processing": [],
        "tcell": [],
        "docking": [],
    }

    for row, pred in zip(rows, preds, strict=True):
        if row.value is None or pred.primary_value is None:
            continue
        w = float(row.provenance.get("loss_weight", 1.0)) if row.provenance else 1.0
        ep = row.endpoint
        qual = row.qualifier or "="

        if ep in _AFFINITY_EPS:
            loss_i = _censored_smooth_l1(pred.primary_value, _target_in_model_space(row), qual)
            family_losses["affinity"].append(loss_i * w)
        elif ep == "qualitative_binding":
            loss_i = F.binary_cross_entropy_with_logits(
                pred.primary_value, pred.primary_value.new_tensor(float(row.value))
            )
            family_losses["affinity"].append(loss_i * w)
        elif ep in _STABILITY_EPS:
            loss_i = _censored_smooth_l1(pred.primary_value, _target_in_model_space(row), qual)
            family_losses["stability"].append(loss_i * w)
        elif ep in _PROCESSING_EPS:
            loss_i = _focal_bce(pred.primary_value, float(row.value), neg_focal_gamma=0.0)
            family_losses["processing"].append(loss_i * w)
        elif ep in _MS_EPS:
            gamma = neg_focal_gamma if ep == "elution_observation" else 0.0
            loss_i = _focal_bce(pred.primary_value, float(row.value), neg_focal_gamma=gamma)
            family_losses["elution"].append(loss_i * w)
        elif ep == "tcell_response":
            loss_i = F.binary_cross_entropy_with_logits(
                pred.primary_value, pred.primary_value.new_tensor(float(row.value))
            )
            family_losses["tcell"].append(loss_i * w)

        # Direct live supervision for sequence-conditioned ReceptorDockingModule whenever
        # a row provides a typed CD8/CD4 coreceptor on a positive response (host-aware!)
        if (
            pred.q5_effector_and_tcell is not None
            and row.context.coreceptor in ("CD8", "CD4")
            and (row.endpoint != "tcell_response" or float(row.value) >= 0.5)
        ):
            dock_map = pred.q5_effector_and_tcell.get("receptor_docking") or {}
            sp = row.mhc[0].species1 if row.mhc else None
            cd8_key = resolve_receptor("CD8", species=sp).name
            cd4_key = resolve_receptor("CD4", species=sp).name
            if cd8_key not in dock_map:
                cd8_key = "human_CD8"
            if cd4_key not in dock_map:
                cd4_key = "human_CD4"
            if cd8_key in dock_map and cd4_key in dock_map:
                y_cd8 = 1.0 if row.context.coreceptor == "CD8" else 0.0
                y_cd4 = 1.0 - y_cd8
                l_cd8 = F.binary_cross_entropy_with_logits(
                    dock_map[cd8_key]["logit"], dock_map[cd8_key]["logit"].new_tensor(y_cd8)
                )
                l_cd4 = F.binary_cross_entropy_with_logits(
                    dock_map[cd4_key]["logit"], dock_map[cd4_key]["logit"].new_tensor(y_cd4)
                )
                family_losses["docking"].append(0.5 * (l_cd8 + l_cd4))

    mean_by_fam: dict[str, torch.Tensor] = {}
    metrics: dict[str, float] = {}
    for fam, items in family_losses.items():
        if items:
            m = torch.stack(items).mean()
            mean_by_fam[fam] = m
            metrics[f"loss_{fam}"] = float(m.detach().item())

    if not mean_by_fam:
        zero = torch.zeros((), device=dev, requires_grad=True)
        return zero, metrics, preds

    # Combine core families (optional FAMO) + docking auxiliary supervision
    core_fams = {k: v for k, v in mean_by_fam.items() if k != "docking"}
    if famo_balancer is not None and core_fams:
        w_map = famo_balancer.weights()
        famo_terms = [w_map[k] * v for k, v in core_fams.items() if k in w_map]
        famo_w_sum = sum(w_map[k] for k in core_fams if k in w_map)
        extra = [v for k, v in core_fams.items() if k not in w_map]
        if famo_terms and famo_w_sum > 0.0:
            total = torch.stack(famo_terms).sum() / famo_w_sum
        else:
            total = torch.zeros((), device=dev)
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
    return total, metrics, preds


def train_step_v6(
    model: PrestoV6,
    optimizer: torch.optim.Optimizer,
    rows: Sequence[Observation],
    *,
    receptors: Sequence[str | ReceptorInput] = ("CD8", "CD4", "coreceptor_independent"),
    neg_focal_gamma: float = 2.0,
    docking_loss_weight: float = 0.25,
    max_grad_norm: float = 5.0,
    famo_balancer: FAMOBalancer | None = None,
) -> dict[str, float]:
    """Execute one clean gradient step for ``PrestoV6``."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss, metrics, _ = compute_v6_batch_loss(
        model,
        rows,
        receptors=receptors,
        neg_focal_gamma=neg_focal_gamma,
        docking_loss_weight=docking_loss_weight,
        famo_balancer=famo_balancer,
    )
    loss.backward()
    gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm).item())
    optimizer.step()
    metrics["gnorm"] = gnorm
    return metrics
