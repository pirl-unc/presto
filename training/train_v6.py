"""Vectorized multi-modality causal training loss and microbatched step for ``PrestoV6``.

Consumes ``PrestoV6.forward_batch(...)`` directly (zero per-row Python prediction dicts
during training) and supervises EVERY node of the 6-module causal DAG:
  - **Q0 (`affinity`, `stability`):** Canonical unit-converted ``observation_target`` with
    exact + inclusive/strict censoring (``=``, ``<``, ``<=``, ``>``, ``>=``) + collision-safe
    within-allele pairwise ranking (exact ``=`` rows only; scoped to full ``(groove1, groove2)``,
    endpoint, detector, and explicit study ID for affinity; cross-study for stability) + BCE on
    ``qualitative_binding``.
  - **Q1 (`processing`):** BCE on ``digest_observation``, ``proteasome_observation``, and
    ``elution_processing_observation``.
  - **Q2/Q3/Q4 (`elution` & `ms_detect`):** Effective-weight focal BCE + parent-scoped in-bag
    listwise InfoNCE ranking loss over each elution positive and its own ``parent_observation_id``
    same-allele decoys; bulk MS detectability isolated in ``ms_detect``.
  - **Q5 (`tcell` & `docking`):** Assay- and delivery-causal BCE on ``tcell_response`` +
    live host-species-exact contrastive BCE supervising ``ReceptorDockingModule`` on CD8 vs CD4
    (zero silent mouse-to-human receptor substitution).

Microbatching preserves **exact mathematical parity** with single-pass full-batch execution:
atomic comparison groups (InfoNCE bags and pairwise ranking groups) are packed intact,
full-batch per-family denominators and a frozen FAMO weight vector are computed before
chunking, and FAMO is updated exactly once per logical step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch
from torch.nn import functional as F

from ..data.ectodomain import ReceptorInput, resolve_receptor
from ..data.modular import Observation, observation_target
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


def _qualifier_code(qualifier: str) -> int:
    """Map canonical observation qualifier to censoring code (0='=', 1='>'/'>=', -1='<'/'<=')."""
    if qualifier in (">", ">="):
        return 1
    if qualifier in ("<", "<="):
        return -1
    if qualifier == "=":
        return 0
    raise ValueError(f"Unsupported qualifier {qualifier!r}")


def _mhc_bag_identity(row: Observation) -> tuple[tuple[str, str], ...]:
    """Collision-safe full molecular identity for an observation's MHC groove(s)."""
    return tuple((m.groove1, m.groove2) for m in row.mhc)


def _study_scope_key(row: Observation) -> str | None:
    """Extract explicit study provenance key (never conflating distinct studies in one source)."""
    prov = row.provenance or {}
    raw_obj = prov.get("raw_record")
    raw: dict[str, Any] = raw_obj if isinstance(raw_obj, dict) else {}
    for k in ("study_id", "study", "reference_id", "pmid"):
        v = prov.get(k)
        if v is None:
            v = raw.get(k)
        if v is not None and str(v).strip():
            return str(v).strip()
    return None


def _parent_bag_key(row: Observation) -> str | None:
    """Parent positive ID linking OTF decoys to their originating elution positive."""
    prov = row.provenance or {}
    for k in ("parent_observation_id", "parent_id"):
        v = prov.get(k)
        if v is not None and str(v).strip():
            return str(v).strip()
    return None


def _row_host_species(row: Observation) -> str | None:
    sp = row.context.species.get("immune")
    if sp:
        return str(sp)
    if row.mhc and row.mhc[0].species1:
        return str(row.mhc[0].species1)
    return None


def _censored_smooth_l1_vec(
    pred: torch.Tensor, target: torch.Tensor, qual_code: torch.Tensor, beta: float = 0.5
) -> torch.Tensor:
    """Vectorized censored Smooth-L1 (`qual_code`: 0='=', 1='>'/'>=', -1='<'/'<=')."""
    err = torch.where(
        qual_code > 0,
        F.relu(target - pred),
        torch.where(qual_code < 0, F.relu(pred - target), pred - target),
    )
    return F.smooth_l1_loss(err, torch.zeros_like(err), beta=beta, reduction="none")


def _weighted_sum_over(values: torch.Tensor, weights: torch.Tensor, denom: float) -> torch.Tensor:
    return (values * weights).sum() / max(float(denom), 1e-6)


def _pairwise_rank_terms(
    preds: torch.Tensor,
    targets: torch.Tensor,
    group_keys: Sequence[tuple[Any, ...] | None],
    *,
    min_diff: float = 0.5,
    margin: float = 0.25,
) -> tuple[torch.Tensor | None, int]:
    """Sum of per-group within-group pairwise ranking losses plus matched group count."""
    by_grp: dict[tuple[Any, ...], list[int]] = {}
    for idx, k in enumerate(group_keys):
        if k is not None:
            by_grp.setdefault(k, []).append(idx)
    terms: list[torch.Tensor] = []
    for idxs in by_grp.values():
        if len(idxs) < 2:
            continue
        ii = torch.tensor(idxs, dtype=torch.long, device=preds.device)
        p = preds.index_select(0, ii)
        y = targets.index_select(0, ii)
        dy = y.unsqueeze(1) - y.unsqueeze(0)
        dp = p.unsqueeze(1) - p.unsqueeze(0)
        mask = dy.abs() >= min_diff
        if not bool(mask.any()):
            continue
        sgn = torch.sign(dy[mask])
        terms.append(F.softplus(margin - sgn * dp[mask]).mean())
    if not terms:
        return None, 0
    return torch.stack(terms).sum(), len(terms)


def _in_bag_listwise_infonce_terms(
    prim: torch.Tensor,
    rows: Sequence[Observation],
    elut_indices: Sequence[int],
    *,
    temperature: float = 1.0,
) -> tuple[torch.Tensor | None, int]:
    """Parent-scoped in-bag listwise InfoNCE sum + matched bag count.

    Each elution positive is compared ONLY against negatives carrying its exact
    ``parent_observation_id`` AND matching full ``(groove1, groove2)`` identity.
    """
    pos_by_key: dict[tuple[str, tuple[tuple[str, str], ...]], list[int]] = {}
    neg_by_key: dict[tuple[str, tuple[tuple[str, str], ...]], list[int]] = {}
    for idx in elut_indices:
        r = rows[idx]
        if r.value is None or not r.mhc:
            continue
        bag_mhc = _mhc_bag_identity(r)
        if float(r.value) >= 0.5:
            pos_by_key.setdefault((r.observation_id, bag_mhc), []).append(idx)
        else:
            pid = _parent_bag_key(r)
            if pid is not None:
                neg_by_key.setdefault((pid, bag_mhc), []).append(idx)

    losses: list[torch.Tensor] = []
    for key, p_idxs in pos_by_key.items():
        n_idxs = neg_by_key.get(key)
        if not n_idxs:
            continue
        n_sc = prim[torch.tensor(n_idxs, dtype=torch.long, device=prim.device)] / temperature
        for pi in p_idxs:
            p_sc = prim[pi].unsqueeze(0) / temperature
            all_sc = torch.cat([p_sc, n_sc], dim=0)
            losses.append(torch.logsumexp(all_sc, dim=0) - p_sc.squeeze(0))
    if not losses:
        return None, 0
    return torch.stack(losses).sum(), len(losses)


@dataclass(frozen=True)
class _BatchDenominatorPlan:
    """Exact full-batch denominators & active family counts for microbatch parity."""

    aff_reg_w: float
    qual_w: float
    aff_pair_groups: int
    stab_w: float
    stab_pair_groups: int
    proc_w: float
    elut_w: float
    elut_infonce_bags: int
    msdet_w: float
    tc_w: float
    dock_n: int
    active_core_fams: tuple[str, ...]
    fixed_famo_weights: dict[str, float] | None


def _count_eligible_pair_groups(
    targets: Sequence[float],
    group_keys: Sequence[tuple[Any, ...] | None],
    *,
    min_diff: float = 0.5,
) -> int:
    by_grp: dict[tuple[Any, ...], list[float]] = {}
    for y, k in zip(targets, group_keys, strict=True):
        if k is not None:
            by_grp.setdefault(k, []).append(float(y))
    count = 0
    for ys in by_grp.values():
        if len(ys) >= 2 and (max(ys) - min(ys)) >= min_diff:
            count += 1
    return count


def _count_eligible_infonce_bags(rows: Sequence[Observation]) -> int:
    pos_keys: dict[tuple[str, tuple[tuple[str, str], ...]], int] = {}
    neg_keys: set[tuple[str, tuple[tuple[str, str], ...]]] = set()
    for r in rows:
        if r.endpoint != "elution_observation" or r.value is None or not r.mhc:
            continue
        bm = _mhc_bag_identity(r)
        if float(r.value) >= 0.5:
            pos_keys[(r.observation_id, bm)] = pos_keys.get((r.observation_id, bm), 0) + 1
        else:
            pid = _parent_bag_key(r)
            if pid is not None:
                neg_keys.add((pid, bm))
    return sum(cnt for k, cnt in pos_keys.items() if k in neg_keys)


def _dock_host_keys(row: Observation) -> tuple[str, str] | None:
    """Resolve exact host-species CD8/CD4 receptor names (returns None if species lacks them)."""
    sp = _row_host_species(row)
    try:
        cd8_k = resolve_receptor("CD8", species=sp).name
        cd4_k = resolve_receptor("CD4", species=sp).name
    except KeyError:
        return None
    return cd8_k, cd4_k


def _build_batch_plan(
    rows: Sequence[Observation],
    *,
    famo_balancer: FAMOBalancer | None = None,
) -> _BatchDenominatorPlan:
    aff_reg_w = 0.0
    qual_w = 0.0
    stab_w = 0.0
    proc_w = 0.0
    elut_w = 0.0
    msdet_w = 0.0
    tc_w = 0.0
    dock_n = 0

    aff_ex_y: list[float] = []
    aff_ex_g: list[tuple[Any, ...] | None] = []
    stab_ex_y: list[float] = []
    stab_ex_g: list[tuple[Any, ...] | None] = []

    for row in rows:
        if row.value is None:
            continue
        w = float(row.provenance.get("loss_weight", 1.0)) if row.provenance else 1.0
        ep = row.endpoint
        if ep in _AFFINITY_EPS:
            y_t = observation_target(row)
            qc = _qualifier_code(row.qualifier)
            aff_reg_w += w
            if qc == 0:
                det = row.assay_method.detector if row.assay_method else "unknown"
                study = _study_scope_key(row)
                aff_ex_y.append(y_t)
                aff_ex_g.append(
                    (_mhc_bag_identity(row), ep, det, study) if study is not None else None
                )
        elif ep == "qualitative_binding":
            qual_w += w
        elif ep in _STABILITY_EPS:
            y_t = observation_target(row)
            qc = _qualifier_code(row.qualifier)
            stab_w += w
            if qc == 0:
                stab_ex_y.append(y_t)
                stab_ex_g.append((_mhc_bag_identity(row), ep))
        elif ep in _PROCESSING_EPS:
            proc_w += w
        elif ep in _ELUTION_EPS:
            elut_w += w
        elif ep in _MS_DETECT_EPS:
            msdet_w += w
        elif ep == "tcell_response":
            tc_w += w

        if (
            row.mhc
            and row.context.coreceptor in ("CD8", "CD4")
            and (ep != "tcell_response" or float(row.value) >= 0.5)
            and _dock_host_keys(row) is not None
        ):
            dock_n += 1

    active: list[str] = []
    if aff_reg_w > 0.0 or qual_w > 0.0:
        active.append("affinity")
    if stab_w > 0.0:
        active.append("stability")
    if proc_w > 0.0:
        active.append("processing")
    if elut_w > 0.0:
        active.append("elution")
    if msdet_w > 0.0:
        active.append("ms_detect")
    if tc_w > 0.0:
        active.append("tcell")

    fixed_w = dict(famo_balancer.weights()) if famo_balancer is not None else None
    return _BatchDenominatorPlan(
        aff_reg_w=aff_reg_w,
        qual_w=qual_w,
        aff_pair_groups=_count_eligible_pair_groups(aff_ex_y, aff_ex_g),
        stab_w=stab_w,
        stab_pair_groups=_count_eligible_pair_groups(stab_ex_y, stab_ex_g),
        proc_w=proc_w,
        elut_w=elut_w,
        elut_infonce_bags=_count_eligible_infonce_bags(rows),
        msdet_w=msdet_w,
        tc_w=tc_w,
        dock_n=dock_n,
        active_core_fams=tuple(active),
        fixed_famo_weights=fixed_w,
    )


def _pack_atomic_microbatches(
    rows: Sequence[Observation], max_rows: int
) -> list[list[Observation]]:
    """Pack rows into length-sorted chunks without splitting InfoNCE or pairwise ranking groups."""
    if max_rows <= 0 or len(rows) <= max_rows:
        return [list(rows)]

    # Assign each row to an atomic comparison group key (or unique singleton key)
    grouped: dict[Any, list[Observation]] = {}
    for idx, r in enumerate(rows):
        gkey: Any = ("singleton", idx)
        if r.endpoint == "elution_observation" and r.value is not None and r.mhc:
            bm = _mhc_bag_identity(r)
            if float(r.value) >= 0.5:
                gkey = ("elut_bag", r.observation_id, bm)
            else:
                pid = _parent_bag_key(r)
                if pid is not None:
                    gkey = ("elut_bag", pid, bm)
        elif r.endpoint in _AFFINITY_EPS and r.qualifier == "=" and r.value is not None:
            study = _study_scope_key(r)
            if study is not None:
                det = r.assay_method.detector if r.assay_method else "unknown"
                gkey = ("aff_rank", _mhc_bag_identity(r), r.endpoint, det, study)
        elif r.endpoint in _STABILITY_EPS and r.qualifier == "=" and r.value is not None:
            gkey = ("stab_rank", _mhc_bag_identity(r), r.endpoint)
        grouped.setdefault(gkey, []).append(r)

    atomic_groups = list(grouped.values())
    atomic_groups.sort(key=lambda g: max(len(x.peptide) for x in g))

    chunks: list[list[Observation]] = []
    cur: list[Observation] = []
    for grp in atomic_groups:
        if cur and len(cur) + len(grp) > max_rows:
            chunks.append(cur)
            cur = list(grp)
        else:
            cur.extend(grp)
    if cur:
        chunks.append(cur)
    return chunks


def _compute_chunk_contribution(
    model: PrestoV6,
    rows: Sequence[Observation],
    plan: _BatchDenominatorPlan,
    *,
    receptors: Sequence[str | ReceptorInput] = ("CD8", "CD4", "coreceptor_independent"),
    neg_focal_gamma: float = 2.0,
    elution_listwise_weight: float = 0.08,
    quant_pairwise_weight: float = 0.25,
    docking_loss_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Evaluate one chunk using exact full-batch denominators & frozen family weights."""
    b = model.forward_batch(rows, receptors=receptors, compute_receptors=True)
    prim: torch.Tensor = b["primary_values"]
    dev, dt = prim.device, prim.dtype

    aff_reg_i: list[int] = []
    aff_reg_y: list[float] = []
    aff_reg_q: list[int] = []
    aff_reg_w: list[float] = []
    aff_rank_g: list[tuple[Any, ...] | None] = []
    qual_i: list[int] = []
    qual_y: list[float] = []
    qual_w: list[float] = []

    stab_i: list[int] = []
    stab_y: list[float] = []
    stab_q: list[int] = []
    stab_w: list[float] = []
    stab_rank_g: list[tuple[Any, ...] | None] = []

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
    dock_skipped_missing = 0

    dock_u = b["dock_unique"]
    row_best_q0 = b["row_best_q0_cand"]
    cand_m4 = b["cand_mhc4d_ids"]

    for idx, row in enumerate(rows):
        if row.value is None:
            continue
        w = float(row.provenance.get("loss_weight", 1.0)) if row.provenance else 1.0
        ep = row.endpoint

        if ep in _AFFINITY_EPS:
            y_t = observation_target(row)
            qc = _qualifier_code(row.qualifier)
            aff_reg_i.append(idx)
            aff_reg_y.append(y_t)
            aff_reg_q.append(qc)
            aff_reg_w.append(w)
            det = row.assay_method.detector if row.assay_method else "unknown"
            study = _study_scope_key(row)
            aff_rank_g.append(
                (_mhc_bag_identity(row), ep, det, study) if study is not None else None
            )
        elif ep == "qualitative_binding":
            qual_i.append(idx)
            qual_y.append(observation_target(row))
            qual_w.append(w)
        elif ep in _STABILITY_EPS:
            y_t = observation_target(row)
            qc = _qualifier_code(row.qualifier)
            stab_i.append(idx)
            stab_y.append(y_t)
            stab_q.append(qc)
            stab_w.append(w)
            stab_rank_g.append((_mhc_bag_identity(row), ep))
        elif ep in _PROCESSING_EPS:
            proc_i.append(idx)
            proc_y.append(observation_target(row))
            proc_w.append(w)
        elif ep in _ELUTION_EPS:
            elut_i.append(idx)
            elut_y.append(observation_target(row))
            elut_w.append(w)
            elut_focal.append(ep == "elution_observation")
            if ep == "elution_observation":
                elut_obs_i.append(idx)
        elif ep in _MS_DETECT_EPS:
            msdet_i.append(idx)
            msdet_y.append(observation_target(row))
            msdet_w.append(w)
        elif ep == "tcell_response":
            tc_i.append(idx)
            tc_y.append(observation_target(row))
            tc_w.append(w)

        bc = row_best_q0[idx]
        if (
            bc >= 0
            and dock_u
            and row.context.coreceptor in ("CD8", "CD4")
            and (ep != "tcell_response" or float(row.value) >= 0.5)
        ):
            host_keys = _dock_host_keys(row)
            if host_keys is None:
                dock_skipped_missing += 1
            else:
                cd8_k, cd4_k = host_keys
                if cd8_k in dock_u and cd4_k in dock_u:
                    mi = cand_m4[bc]
                    dock_logits_cd8.append(dock_u[cd8_k]["logit"][mi])
                    dock_logits_cd4.append(dock_u[cd4_k]["logit"][mi])
                    dock_y_cd8.append(1.0 if row.context.coreceptor == "CD8" else 0.0)
                else:
                    dock_skipped_missing += 1

    fam_contribs: dict[str, torch.Tensor] = {}
    metrics: dict[str, float] = {}
    if dock_skipped_missing > 0:
        metrics["dock_skipped_missing_species"] = float(dock_skipped_missing)

    # Affinity family (regression + qualitative + exact-only study-scoped pairwise rank)
    aff_parts: list[torch.Tensor] = []
    if aff_reg_i:
        p = prim[torch.tensor(aff_reg_i, dtype=torch.long, device=dev)]
        y = torch.tensor(aff_reg_y, device=dev, dtype=dt)
        q = torch.tensor(aff_reg_q, device=dev, dtype=torch.long)
        w_t = torch.tensor(aff_reg_w, device=dev, dtype=dt)
        aff_parts.append(_weighted_sum_over(_censored_smooth_l1_vec(p, y, q), w_t, plan.aff_reg_w))
        if quant_pairwise_weight > 0.0 and plan.aff_pair_groups > 0:
            exact_idx = [i for i, qq in enumerate(aff_reg_q) if qq == 0]
            if len(exact_idx) >= 2:
                ei = torch.tensor(exact_idx, dtype=torch.long, device=dev)
                pr_sum, pr_cnt = _pairwise_rank_terms(
                    p.index_select(0, ei),
                    y.index_select(0, ei),
                    [aff_rank_g[i] for i in exact_idx],
                )
                if pr_sum is not None and pr_cnt > 0:
                    aff_parts.append(
                        float(quant_pairwise_weight) * (pr_sum / float(plan.aff_pair_groups))
                    )
                    metrics["aff_rank_groups"] = float(pr_cnt)
    if qual_i:
        p = prim[torch.tensor(qual_i, dtype=torch.long, device=dev)]
        y = torch.tensor(qual_y, device=dev, dtype=dt)
        w_t = torch.tensor(qual_w, device=dev, dtype=dt)
        aff_parts.append(
            _weighted_sum_over(
                F.binary_cross_entropy_with_logits(p, y, reduction="none"), w_t, plan.qual_w
            )
        )
    if aff_parts:
        fam_contribs["affinity"] = torch.stack(aff_parts).sum()
        metrics["loss_affinity"] = float(fam_contribs["affinity"].detach().item())

    # Stability family (canonical unit-converted censored Smooth-L1 + cross-study pairwise rank)
    if stab_i:
        p = prim[torch.tensor(stab_i, dtype=torch.long, device=dev)]
        y = torch.tensor(stab_y, device=dev, dtype=dt)
        q = torch.tensor(stab_q, device=dev, dtype=torch.long)
        w_t = torch.tensor(stab_w, device=dev, dtype=dt)
        s_loss = _weighted_sum_over(_censored_smooth_l1_vec(p, y, q), w_t, plan.stab_w)
        if quant_pairwise_weight > 0.0 and plan.stab_pair_groups > 0:
            exact_idx = [i for i, qq in enumerate(stab_q) if qq == 0]
            if len(exact_idx) >= 2:
                ei = torch.tensor(exact_idx, dtype=torch.long, device=dev)
                pr_sum, pr_cnt = _pairwise_rank_terms(
                    p.index_select(0, ei),
                    y.index_select(0, ei),
                    [stab_rank_g[i] for i in exact_idx],
                )
                if pr_sum is not None and pr_cnt > 0:
                    s_loss = s_loss + float(quant_pairwise_weight) * (
                        pr_sum / float(plan.stab_pair_groups)
                    )
                    metrics["stab_rank_groups"] = float(pr_cnt)
        fam_contribs["stability"] = s_loss
        metrics["loss_stability"] = float(s_loss.detach().item())

    # Processing family (Q1)
    if proc_i:
        p = prim[torch.tensor(proc_i, dtype=torch.long, device=dev)]
        y = torch.tensor(proc_y, device=dev, dtype=dt)
        w_t = torch.tensor(proc_w, device=dev, dtype=dt)
        p_loss = _weighted_sum_over(
            F.binary_cross_entropy_with_logits(p, y, reduction="none"), w_t, plan.proc_w
        )
        fam_contribs["processing"] = p_loss
        metrics["loss_processing"] = float(p_loss.detach().item())

    # Elution family (effective-weight focal BCE + parent-scoped in-bag InfoNCE)
    if elut_i:
        p = prim[torch.tensor(elut_i, dtype=torch.long, device=dev)]
        y = torch.tensor(elut_y, device=dev, dtype=dt)
        w_t = torch.tensor(elut_w, device=dev, dtype=dt)
        bce = F.binary_cross_entropy_with_logits(p, y, reduction="none")
        if neg_focal_gamma > 0.0:
            f_mask = torch.tensor(elut_focal, device=dev, dtype=torch.bool) & (y < 0.5)
            prob = torch.sigmoid(p.detach()).clamp_min(1e-4)
            bce = torch.where(f_mask, bce * (prob ** float(neg_focal_gamma)), bce)
        e_loss = _weighted_sum_over(bce, w_t, plan.elut_w)
        if elution_listwise_weight > 0.0 and elut_obs_i and plan.elut_infonce_bags > 0:
            nce_sum, nce_cnt = _in_bag_listwise_infonce_terms(prim, rows, elut_obs_i)
            if nce_sum is not None and nce_cnt > 0:
                nce_contrib = nce_sum / float(plan.elut_infonce_bags)
                e_loss = e_loss + float(elution_listwise_weight) * nce_contrib
                metrics["loss_elution_infonce"] = float(nce_contrib.detach().item())
                metrics["infonce_bags"] = float(nce_cnt)
        fam_contribs["elution"] = e_loss
        metrics["loss_elution"] = float(e_loss.detach().item())

    # Isolated bulk MS detectability family
    if msdet_i:
        p = prim[torch.tensor(msdet_i, dtype=torch.long, device=dev)]
        y = torch.tensor(msdet_y, device=dev, dtype=dt)
        w_t = torch.tensor(msdet_w, device=dev, dtype=dt)
        m_loss = _weighted_sum_over(
            F.binary_cross_entropy_with_logits(p, y, reduction="none"), w_t, plan.msdet_w
        )
        fam_contribs["ms_detect"] = m_loss
        metrics["loss_ms_detect"] = float(m_loss.detach().item())

    # T-cell family
    if tc_i:
        p = prim[torch.tensor(tc_i, dtype=torch.long, device=dev)]
        y = torch.tensor(tc_y, device=dev, dtype=dt)
        w_t = torch.tensor(tc_w, device=dev, dtype=dt)
        t_loss = _weighted_sum_over(
            F.binary_cross_entropy_with_logits(p, y, reduction="none"), w_t, plan.tc_w
        )
        fam_contribs["tcell"] = t_loss
        metrics["loss_tcell"] = float(t_loss.detach().item())

    # Host-species-exact receptor docking supervision
    dock_contrib: torch.Tensor | None = None
    if dock_logits_cd8 and plan.dock_n > 0:
        l8 = torch.stack(dock_logits_cd8)
        l4 = torch.stack(dock_logits_cd4)
        y8 = torch.tensor(dock_y_cd8, device=dev, dtype=dt)
        d_sum = 0.5 * (
            F.binary_cross_entropy_with_logits(l8, y8, reduction="sum")
            + F.binary_cross_entropy_with_logits(l4, 1.0 - y8, reduction="sum")
        )
        dock_contrib = d_sum / float(plan.dock_n)
        metrics["loss_docking"] = float(dock_contrib.detach().item())

    # Combine with EXACT full-batch family weights (invariant to microbatching!)
    total = torch.zeros((), device=dev, dtype=dt)
    if plan.fixed_famo_weights is not None and plan.active_core_fams:
        w_map = plan.fixed_famo_weights
        famo_active = [f for f in plan.active_core_fams if f in w_map]
        extra_active = [f for f in plan.active_core_fams if f not in w_map]
        famo_w_sum = sum(w_map[f] for f in famo_active)
        if famo_w_sum > 0.0:
            for f in famo_active:
                if f in fam_contribs:
                    total = total + (w_map[f] / famo_w_sum) * fam_contribs[f]
        if extra_active:
            extra_scale = 0.25 / float(len(extra_active))
            for f in extra_active:
                if f in fam_contribs:
                    total = total + extra_scale * fam_contribs[f]
    elif plan.active_core_fams:
        inv_n = 1.0 / float(len(plan.active_core_fams))
        for f in plan.active_core_fams:
            if f in fam_contribs:
                total = total + inv_n * fam_contribs[f]

    if dock_contrib is not None:
        total = total + float(docking_loss_weight) * dock_contrib

    if not total.requires_grad:
        total = total.requires_grad_(True)
    metrics["loss_total"] = float(total.detach().item())
    return total, metrics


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
    """Run one vectorized ``PrestoV6.forward_batch`` pass and compute exact grouped losses."""
    plan = _build_batch_plan(rows, famo_balancer=famo_balancer)
    total, metrics = _compute_chunk_contribution(
        model,
        rows,
        plan,
        receptors=receptors,
        neg_focal_gamma=neg_focal_gamma,
        elution_listwise_weight=elution_listwise_weight,
        quant_pairwise_weight=quant_pairwise_weight,
        docking_loss_weight=docking_loss_weight,
    )
    if famo_balancer is not None:
        famo_losses = {
            fam: metrics[f"loss_{fam}"]
            for fam in famo_balancer.families
            if f"loss_{fam}" in metrics
        }
        if famo_losses:
            famo_balancer.update(famo_losses)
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
    """Execute one exact-parity microbatched gradient step for ``PrestoV6``."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    dev_type = next(model.parameters()).device.type
    amp_ctx = torch.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=bool(use_bf16))

    plan = _build_batch_plan(rows, famo_balancer=famo_balancer)
    chunks = _pack_atomic_microbatches(rows, micro_batch_max_rows)

    agg_metrics: dict[str, float] = {}
    for chunk in chunks:
        with amp_ctx:
            loss_c, m_chunk = _compute_chunk_contribution(
                model,
                chunk,
                plan,
                receptors=receptors,
                neg_focal_gamma=neg_focal_gamma,
                elution_listwise_weight=elution_listwise_weight,
                quant_pairwise_weight=quant_pairwise_weight,
                docking_loss_weight=docking_loss_weight,
            )
            loss_c.backward()
        for k, v in m_chunk.items():
            agg_metrics[k] = agg_metrics.get(k, 0.0) + v

    if famo_balancer is not None:
        famo_losses = {
            fam: agg_metrics[f"loss_{fam}"]
            for fam in famo_balancer.families
            if f"loss_{fam}" in agg_metrics
        }
        if famo_losses:
            famo_balancer.update(famo_losses)

    gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm).item())
    optimizer.step()
    agg_metrics["gnorm"] = gnorm
    agg_metrics["micro_batches"] = float(len(chunks))
    return agg_metrics
