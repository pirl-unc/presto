"""Physics-matched statistical supervision & training engine for ``PrestoV8``.

Zero study-ID inputs and zero paper-specific nuisance parameters in the model!
Instead, each observation is supervised strictly according to its physical measurement regime:

  1. **Physically calibrated absolute units** (``ic50``, ``kd``, ``ec50``, ``kd_via_*``,
     clean ``half_life``, ``koff``, ``kon``, ``tm``, ``td50``, ``cellular_quantity:*``,
     calibrated KO ``log2_fc``):
     - **NEVER mean-centered** (preserves all-binder cohort enrichment & global KO collapses!).
     - Supervised via **Heteroscedastic Tobit / Censored NLL** combining model-predicted
       ``(mu, log_var)``, exact Gaussian ``log_ndtr`` tail likelihoods for ``<`` / ``>`` bounds,
       replicate-count precision weighting, and auxiliary within-allele + cross-allele rank.

  2. **Arbitrary / uncalibrated study units** (yeast display ``pmhc_quantity:*``,
     ``pmhc_quantity:nk_*``, uncalibrated ``elution_quantity:*``, ``proteometools_ms1``
     intensity, unit-suspect ``1014192``/``1014194``):
     - **Scale-invariant within-study correlation + pairwise rank** (invariant to any
       ``a_s * y + b_s`` with ``a_s > 0`` — ZERO per-study scale/bias parameters in the model!).
     - **Implied-LoD observed-vs-``below_lod`` margin loss** (for every study with both
       observed and ``below_lod`` rows in the batch, enforces ``mu_obs > mu_lod + margin``
       without guessing a numeric threshold!).

  3. **Paired perturbation contrasts** (Shapiro CRISPR KOs, Olsson DM/DO, Kaur/TAPBPR, MAPP):
     - Supervised via paired ``(mu_pert - mu_ctrl) / ln(2)`` with plex-centering ONLY on
       TIC-normalized ``lfq_relative`` / ``mapp_proteasome_relative`` (never calibrated KOs!),
       flowing **100% un-detached gradients** into ``z_bind``, ``z_proc_ctx``, and ``z_pres``.

Preserves exact Gate 1 microbatch parity via full-batch denominator planning + union-find
atomic microbatch packing + unified 11-family FAMO.
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass, replace
import math
from typing import Any, Sequence

import torch
from torch.nn import functional as F

from ..data.ectodomain import ReceptorInput, resolve_receptor
from ..data.modular import ENDPOINTS, Observation
from ..models.execution_policy import HardwareRuntimePlanner, TrainingExecutionPlan
from ..models.presto_v6 import resolve_row_immune_species
from ..models.presto_v8 import (
    PrestoV8,
    resolve_binding_output_head,
    resolve_stability_output_head,
)
from .allele_swap import AlleleSwapGroup, flatten_allele_swap_pairs
from .apc_contrasts import QUANT_CONTRAST_KEY
from .famo import FAMOBalancer
from .teacher_distill import TeacherDistillRecord, compute_v8_teacher_distill_loss
from .train_v6 import (
    _AFFINITY_EPS,
    _ELUTION_EPS,
    _MS_DETECT_EPS,
    _PROCESSING_EPS,
    _STABILITY_CELSIUS_EPS,
    _STABILITY_CELSIUS_SCALE,
    _STABILITY_EPS,
    _TAP_QUANT_EPS,
    UNIFIED_FAMO_FAMILIES,
    _count_eligible_infonce_bags,
    _count_eligible_pair_groups,
    _dock_host_keys,
    _in_bag_listwise_infonce_terms,
    _make_control_observation,
    _mhc_bag_identity,
    _pairwise_rank_terms,
    _parent_bag_key,
    _qualifier_code,
    _study_scope_key,
    _weighted_sum_over,
    is_unit_suspect_stability_row,
    observation_target,
)


_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)

UNIFIED_FAMO_FAMILIES_SPLIT_AFFINITY: tuple[str, ...] = (
    "elution",
    "affinity_i",
    "affinity_ii",
    "yeast_continuous",
    "stability",
    "processing",
    "quant_abundance",
    "ms_detect",
    "nk_receptor",
    "tcell",
    "apc_contrast",
    "docking",
)


def _row_is_class_ii(row: Observation) -> bool:
    """Training-only loss bucketing helper (never passed as a model input)."""
    if not row.mhc:
        return False
    m0 = row.mhc[0]
    cls = m0.class_override or m0.mhc_class
    if cls == "II":
        return True
    if cls == "I":
        return False
    return m0.grooves_on_same_chain is False


def _safe_log_ndtr(z: torch.Tensor) -> torch.Tensor:
    """Device-portable exact ``log Phi(z)`` (CUDA, MPS, CPU) with smooth tail asymptotics."""
    zf = z.float()
    if zf.device.type != "mps":
        return torch.special.log_ndtr(zf)
    # MPS-native path: erfc for z >= -5, exact Mills-ratio asymptotic expansion for z < -5
    safe_pos = zf.clamp_min(-5.0)
    direct = torch.log((0.5 * torch.erfc(-safe_pos * _INV_SQRT2)).clamp_min(1e-30))
    safe_neg = zf.clamp_max(-5.0)
    inv_z2 = 1.0 / (safe_neg * safe_neg)
    asymp = (
        -0.5 * safe_neg * safe_neg
        - torch.log(-safe_neg)
        - _HALF_LOG_2PI
        + torch.log((1.0 - inv_z2 + 3.0 * inv_z2 * inv_z2).clamp_min(0.1))
    )
    return torch.where(zf >= -5.0, direct, asymp)


_LN2 = math.log(2.0)


def _log1mexp(neg_x: torch.Tensor) -> torch.Tensor:
    """Numerically stable ``log(1 - exp(neg_x))`` for ``neg_x <= 0`` (Mächler 2012)."""
    x = neg_x.float().clamp_max(-1e-7)
    return torch.where(
        x > -_LN2,
        torch.log((-torch.expm1(x)).clamp_min(1e-30)),
        torch.log1p((-torch.exp(x)).clamp_max(1.0 - 1e-30)),
    )


def _log_normal_interval_prob(z_low: torch.Tensor, z_high: torch.Tensor) -> torch.Tensor:
    """Exact, tail-stable ``log(Phi(z_high) - Phi(z_low))`` for ``z_low <= z_high``."""
    zl = z_low.float().clamp(-12.0, 12.0)
    zh = z_high.float().clamp(-12.0, 12.0)
    # Enforce tiny minimum width so degenerate l == u never produces -inf / NaN
    zh = torch.maximum(zh, zl + 1e-5)
    # Use upper-tail symmetry when z_low + z_high > 0 to eliminate catastrophic cancellation
    use_right = (zl + zh) > 0.0
    a = torch.where(use_right, -zh, zl)
    b = torch.where(use_right, -zl, zh)
    log_a = _safe_log_ndtr(a)
    log_b = _safe_log_ndtr(b)
    return log_b + _log1mexp(log_a - log_b)


def _observation_interval_bounds(row: Observation) -> tuple[float, float]:
    """Return ``(low, high)`` interval bounds in target space (``nan`` for open/absent sides)."""
    prov = row.provenance or {}
    vlo = prov.get("value_low")
    vhi = prov.get("value_high")
    if vlo is None and vhi is None:
        return float("nan"), float("nan")
    use_log10 = bool(ENDPOINTS[row.endpoint].log10) if row.endpoint in ENDPOINTS else False

    def _to_target(raw_v: Any) -> float:
        if raw_v is None or isinstance(raw_v, bool):
            return float("nan")
        vf = float(raw_v)
        if not math.isfinite(vf):
            return float("nan")
        if use_log10:
            if vf <= 0.0:
                return float("nan")
            return math.log10(max(vf, 1e-3))
        return vf

    lo_t = _to_target(vlo)
    hi_t = _to_target(vhi)
    if math.isfinite(lo_t) and math.isfinite(hi_t) and lo_t > hi_t:
        lo_t, hi_t = hi_t, lo_t
    return lo_t, hi_t


def heteroscedastic_tobit_loss(
    mu: torch.Tensor,
    log_var: torch.Tensor,
    target: torch.Tensor,
    qual_code: torch.Tensor,
    *,
    target_low: torch.Tensor | None = None,
    target_high: torch.Tensor | None = None,
    beta: float = 0.5,
    beta_nll: float = 0.5,
) -> torch.Tensor:
    """Seitzer et al. (ICLR 2022) beta-NLL Smooth-L1 + exact Gaussian Tobit & interval NLL.

    Multiplying exact heteroscedastic NLL by ``sigma^(2*beta_nll).detach()`` preserves the
    unbiased MLE variance fixed point while preventing early ``log_var`` inflation from
    attenuating gradients into ``mu`` (e.g. ``IC50`` / ``half_life``).

    ``qual_code``: ``0`` = exact ``=``, ``-1`` = left-censored ``< target``,
    ``+1`` = right-censored ``> target``.
    When ``target_low`` / ``target_high`` carry finite interval bounds (``nan`` = absent):
      - both finite (``l <= Y <= u``): ``-log(Phi((u - mu)/sigma) - Phi((l - mu)/sigma))``
      - only ``u`` finite (``Y <= u``): ``-log Phi((u - mu)/sigma)``
      - only ``l`` finite (``Y >= l``): ``-log Phi((mu - l)/sigma)``
    """
    mf = mu.float()
    tf = target.float()
    lv = log_var.float().clamp(-2.0, 2.0)
    inv_var = torch.exp(-lv)
    sigma = torch.exp(0.5 * lv).clamp_min(1e-3)

    # Exact observation: beta-NLL Smooth-L1 (robust, unit-preserving, prevents grad collapse)
    exact_err = F.smooth_l1_loss(mf, tf, reduction="none", beta=beta)
    beta_scale = torch.exp(float(beta_nll) * lv.detach())
    exact_nll = beta_scale * (0.5 * inv_var * exact_err + 0.5 * lv + 0.5)

    # Left-censored (< target): -log Phi((target - mu) / sigma)
    z_left = ((tf - mf) / sigma).clamp(-12.0, 12.0)
    left_nll = -_safe_log_ndtr(z_left)

    # Right-censored (> target): -log Phi((mu - target) / sigma)
    z_right = ((mf - tf) / sigma).clamp(-12.0, 12.0)
    right_nll = -_safe_log_ndtr(z_right)

    out = torch.where(qual_code < 0, left_nll, exact_nll)
    out = torch.where(qual_code > 0, right_nll, out)

    if target_low is not None or target_high is not None:
        lo_t = target_low.float() if target_low is not None else torch.full_like(tf, float("nan"))
        hi_t = target_high.float() if target_high is not None else torch.full_like(tf, float("nan"))
        has_lo = torch.isfinite(lo_t)
        has_hi = torch.isfinite(hi_t)
        both_int = has_lo & has_hi
        left_only = (~has_lo) & has_hi
        right_only = has_lo & (~has_hi)

        lo_safe = torch.where(has_lo, lo_t, tf)
        hi_safe = torch.where(has_hi, hi_t, tf)
        z_lo = ((lo_safe - mf) / sigma).clamp(-12.0, 12.0)
        z_hi = ((hi_safe - mf) / sigma).clamp(-12.0, 12.0)
        interval_nll = -_log_normal_interval_prob(z_lo, z_hi)
        left_int_nll = -_safe_log_ndtr(z_hi)
        right_int_nll = -_safe_log_ndtr(-z_lo)

        out = torch.where(both_int, interval_nll, out)
        out = torch.where(left_only, left_int_nll, out)
        out = torch.where(right_only, right_int_nll, out)
    return out


def _within_study_pearson_terms(
    preds: torch.Tensor,
    targets: torch.Tensor,
    group_keys: Sequence[tuple[Any, ...] | None],
) -> tuple[torch.Tensor | None, int]:
    """Scale-invariant within-study ``1 - Pearson(pred, target)`` (invariant to ``a*y+b``)."""
    by_grp: dict[tuple[Any, ...], list[int]] = {}
    for i, k in enumerate(group_keys):
        if k is not None:
            by_grp.setdefault(k, []).append(i)
    terms: list[torch.Tensor] = []
    for idxs in by_grp.values():
        if len(idxs) < 3:
            continue
        ii = torch.tensor(idxs, dtype=torch.long, device=preds.device)
        p = preds.index_select(0, ii).float()
        y = targets.index_select(0, ii).float()
        y_c = y - y.mean()
        var_y = y_c.pow(2).sum()
        # Branchless GPU variance guard (zero per-group .item() CUDA sync stalls!)
        is_valid = (var_y >= 1e-6).to(dtype=torch.float32)
        p_c = p - p.mean()
        denom = torch.sqrt(p_c.pow(2).sum().clamp_min(1e-6) * var_y.clamp_min(1e-6))
        corr = (p_c * y_c).sum() / denom
        terms.append((1.0 - corr) * is_valid)
    if not terms:
        return None, 0
    return torch.stack(terms).sum(), len(terms)


def _implied_lod_margin_terms(
    preds: torch.Tensor,
    qual_codes: Sequence[int],
    group_keys: Sequence[tuple[Any, ...] | None],
    *,
    margin: float = 1.0,
) -> tuple[torch.Tensor | None, int]:
    """Within-study implied-LoD loss: enforces ``mu_obs > mu_below_lod + margin`` with 0 params."""
    by_grp: dict[tuple[Any, ...], tuple[list[int], list[int]]] = {}
    for i, (q, k) in enumerate(zip(qual_codes, group_keys, strict=True)):
        if k is None:
            continue
        obs_l, lod_l = by_grp.setdefault(k, ([], []))
        if q == 0:
            obs_l.append(i)
        elif q < 0:
            lod_l.append(i)
    losses: list[torch.Tensor] = []
    for obs_l, lod_l in by_grp.values():
        if not obs_l or not lod_l:
            continue
        p_obs = preds[torch.tensor(obs_l, dtype=torch.long, device=preds.device)]
        p_lod = preds[torch.tensor(lod_l, dtype=torch.long, device=preds.device)]
        # Pairwise softplus margin across (observed, below_lod) pairs in the same study/allele
        diff = p_obs.unsqueeze(1) - p_lod.unsqueeze(0)
        losses.append(F.softplus(float(margin) - diff).mean())
    if not losses:
        return None, 0
    return torch.stack(losses).sum(), len(losses)


def _row_precision_weight(row: Observation) -> float:
    prov = row.provenance or {}
    base = float(prov.get("loss_weight", 1.0))
    n_rep = prov.get("n_replicates")
    if isinstance(n_rep, (int, float)) and n_rep > 1:
        base *= min(2.5, math.sqrt(float(n_rep)))
    pep = prov.get("pep")
    if isinstance(pep, (int, float)) and math.isfinite(float(pep)) and 0.0 <= float(pep) <= 1.0:
        base *= max(0.05, min(1.0, 1.0 - float(pep)))
    return base


def _row_sample_group_token(row: Observation) -> str:
    """Return canonical sample/run scope key (``run_group_id`` -> ``arm_id`` -> ``sample_id``)."""
    prov = row.provenance or {}
    rg = prov.get("run_group_id") or prov.get("arm_id")
    if rg:
        return str(rg)
    sid = prov.get("sample_id")
    if sid is not None:
        return f"sample_{sid}"
    return ""


def _yeast_arm_group_key(row: Observation) -> tuple[Any, ...]:
    """Scope continuous yeast/RPLD ranking strictly within ``(source, sample/arm, unit, mhc_bag)``.

    Prevents z-scores, selection rounds, read counts, or ``±HLA-DM`` arms from colliding inside
    the same within-sample pairwise/correlation/LoD group.
    """
    arm = _row_sample_group_token(row)
    return (row.source, arm, row.unit or "", _mhc_bag_identity(row))


def _yeast_xal_group_key(row: Observation) -> tuple[Any, ...]:
    """Scope cross-allele yeast ranking by protocol cohort & unit (keeping ±HLA-DM separated)."""
    dm_pw = row.context.processing_pathways.get("class2_dm_editing")
    dm_st = dm_pw.state if dm_pw is not None else ""
    return (row.source, dm_st, row.unit or "", row.peptide)


def _quant_abund_group_key(row: Observation) -> tuple[Any, ...]:
    """Group uncalibrated MS intensities by ``run_group_id`` / ``sample_id`` when present."""
    rg = _row_sample_group_token(row)
    if rg:
        return (row.source, rg)
    return (row.source, _mhc_bag_identity(row))


@dataclass(frozen=True)
class _V8BatchPlan:
    aff_reg_w: float
    qual_w: float
    aff_pair_groups: int
    aff_xal_groups: int
    yeast_rank_groups: int
    yeast_xal_groups: int
    yeast_corr_groups: int
    yeast_lod_groups: int
    stab_w: float
    stab_pair_groups: int
    proc_w: float
    proc_yield_groups: int
    elut_w: float
    elut_infonce_bags: int
    qabund_cal_w: float
    qabund_rank_groups: int
    qabund_corr_groups: int
    qabund_lod_groups: int
    msdet_w: float
    msdet_corr_groups: int
    ms_im_w: float
    ms_rt_groups: int
    nk_rank_groups: int
    nk_xrec_groups: int
    nk_corr_groups: int
    tc_w: float
    tc_rank_groups: int
    dock_n: int
    core_align_n: int
    binder_ent_n: int
    total_cands: int
    active_core_fams: tuple[str, ...]
    fixed_famo_weights: dict[str, float] | None
    split_affinity_by_class: bool = False
    aff_reg_w_i: float = 0.0
    aff_reg_w_ii: float = 0.0
    qual_w_i: float = 0.0
    qual_w_ii: float = 0.0
    aff_pair_groups_i: int = 0
    aff_pair_groups_ii: int = 0
    aff_xal_groups_i: int = 0
    aff_xal_groups_ii: int = 0
    tap_reg_w: float = 0.0
    tap_pair_groups: int = 0
    proc_bn_w: float = 0.0
    proc_bc_w: float = 0.0
    skip_positive_only_tcr_binding_bce: bool = False
    elut_w_eff: float = 0.0
    has_shared_bank: bool = False


def _plan_family_weight(plan: _V8BatchPlan, fam: str) -> float:
    """Exact scalar family weight matching ``_compute_v8_chunk`` (FAMO or uniform)."""
    if fam not in plan.active_core_fams:
        return 0.0
    if plan.fixed_famo_weights is not None:
        w_map = plan.fixed_famo_weights
        f_act = [f for f in plan.active_core_fams if f in w_map]
        f_ext = [f for f in plan.active_core_fams if f not in w_map]
        if fam in w_map:
            w_sum = sum(w_map[f] for f in f_act)
            return (float(w_map[fam]) / float(w_sum)) if w_sum > 0.0 else 0.0
        return (0.25 / float(len(f_ext))) if f_ext else 0.0
    return 1.0 / float(max(1, len(plan.active_core_fams)))


def _is_multi_register_strong_binder(row: Observation) -> bool:
    """True for confirmed multi-register binders (len >= 10, strong affinity or positive MS)."""
    if not row.mhc or not row.peptide or len(row.peptide) < 10 or row.value is None:
        return False
    ep = row.endpoint
    if ep in ("elution_observation", "qualitative_binding"):
        return float(row.value) >= 0.5
    if ep in _AFFINITY_EPS:
        if row.qualifier not in ("=", "<", "<="):
            return False
        return observation_target(row) <= 2.7
    return False


def _extract_core_span(row: Observation) -> tuple[int, int, bool] | None:
    """Return ``(start, end, is_crystal)`` if experimental core span is narrower than peptide."""
    if not row.mhc or not row.peptide:
        return None
    prov = row.provenance or {}
    lp = len(row.peptide)
    cr = prov.get("crystal_register")
    if isinstance(cr, dict):
        s0 = cr.get("core_start")
        c_seq = cr.get("core_9mer") or cr.get("core")
        if isinstance(s0, int) and isinstance(c_seq, str) and len(c_seq) >= 5:
            s1 = min(lp, s0 + len(c_seq))
            if 0 <= s0 < s1 and (s1 - s0) < lp:
                return (s0, s1, True)
    ns = prov.get("nested_core_span")
    if isinstance(ns, (list, tuple)) and len(ns) == 2:
        s0, s1 = int(ns[0]), int(ns[1])
        if 0 <= s0 < s1 <= lp and (s1 - s0) < lp:
            return (s0, s1, False)
    return None


def _count_corr_groups(
    targets: Sequence[float],
    group_keys: Sequence[tuple[Any, ...] | None],
) -> int:
    by_g: dict[tuple[Any, ...], list[float]] = {}
    for y, k in zip(targets, group_keys, strict=True):
        if k is not None:
            by_g.setdefault(k, []).append(float(y))
    cnt = 0
    for ys in by_g.values():
        if len(ys) >= 3:
            mu = sum(ys) / len(ys)
            if sum((v - mu) ** 2 for v in ys) >= 1e-6:
                cnt += 1
    return cnt


def _count_lod_groups(
    qual_codes: Sequence[int],
    group_keys: Sequence[tuple[Any, ...] | None],
) -> int:
    by_g: dict[tuple[Any, ...], tuple[bool, bool]] = {}
    for q, k in zip(qual_codes, group_keys, strict=True):
        if k is None:
            continue
        ho, hl = by_g.get(k, (False, False))
        by_g[k] = (ho or (q == 0), hl or (q < 0))
    return sum(1 for ho, hl in by_g.values() if ho and hl)


def _build_v8_plan(
    rows: Sequence[Observation],
    *,
    famo_balancer: FAMOBalancer | None = None,
    split_affinity_by_class: bool = False,
    has_tcr_infonce: bool = False,
    shared_bank_batch: Any | None = None,
) -> _V8BatchPlan:
    from ..data.assay_routing import is_endolysosomal_observation

    tcr_bind_pos = sum(
        1
        for r in rows
        if r.endpoint == "tcr_binding" and r.value is not None and float(r.value) >= 0.5
    )
    tcr_bind_neg = sum(
        1
        for r in rows
        if r.endpoint == "tcr_binding" and r.value is not None and float(r.value) < 0.5
    )
    # When tcr_binding is positive-only (VDJdb) and symmetric InfoNCE is active, supervise
    # tcr_binding strictly via balanced InfoNCE rather than all-positive BCE (prevents +inf drift).
    skip_pos_tcr_bind_bce = bool(has_tcr_infonce and tcr_bind_pos > 0 and tcr_bind_neg == 0)
    aff_reg_w = qual_w = stab_w = proc_w = tap_reg_w = proc_bn_w = proc_bc_w = 0.0
    elut_w = qabund_cal_w = msdet_w = ms_im_w = tc_w = 0.0
    tap_y: list[float] = []
    tap_g: list[tuple[Any, ...] | None] = []
    aff_reg_w_i = aff_reg_w_ii = qual_w_i = qual_w_ii = 0.0
    dock_n = 0
    core_align_n = 0
    binder_ent_n = 0
    total_cands = sum(len(r.mhc) for r in rows if r.mhc)

    aff_y: list[float] = []
    aff_g: list[tuple[Any, ...] | None] = []
    aff_xal_g: list[tuple[Any, ...] | None] = []
    aff_y_i: list[float] = []
    aff_g_i: list[tuple[Any, ...] | None] = []
    aff_xal_g_i: list[tuple[Any, ...] | None] = []
    aff_y_ii: list[float] = []
    aff_g_ii: list[tuple[Any, ...] | None] = []
    aff_xal_g_ii: list[tuple[Any, ...] | None] = []

    yeast_y: list[float] = []
    yeast_q: list[int] = []
    yeast_g: list[tuple[Any, ...] | None] = []
    yeast_xal_g: list[tuple[Any, ...] | None] = []
    yeast_lod_g: list[tuple[Any, ...] | None] = []

    stab_y: list[float] = []
    stab_g: list[tuple[Any, ...] | None] = []

    py_y: list[float] = []
    py_g: list[tuple[Any, ...] | None] = []

    qa_y: list[float] = []
    qa_g: list[tuple[Any, ...] | None] = []
    qa_q: list[int] = []
    qa_lod_g: list[tuple[Any, ...] | None] = []

    ms_y: list[float] = []
    ms_g: list[tuple[Any, ...] | None] = []
    ms_rt_y: list[float] = []
    ms_rt_g: list[tuple[Any, ...] | None] = []

    nk_y: list[float] = []
    nk_g: list[tuple[Any, ...] | None] = []
    nk_xrec_g: list[tuple[Any, ...] | None] = []

    tc_y: list[float] = []
    tc_g: list[tuple[Any, ...] | None] = []

    for row in rows:
        if row.value is None:
            continue
        prov = row.provenance or {}
        w = _row_precision_weight(row)
        ep = row.endpoint

        if ep in _AFFINITY_EPS:
            y_t = observation_target(row)
            qc = _qualifier_code(row.qualifier)
            lo_t, hi_t = _observation_interval_bounds(row)
            has_interval = math.isfinite(lo_t) or math.isfinite(hi_t)
            is_c2 = _row_is_class_ii(row)
            aff_reg_w += w
            if is_c2:
                aff_reg_w_ii += w
            else:
                aff_reg_w_i += w
            # Exclude ambiguous affinity_mixed and interval-bounded rows from method-matched
            # exact pairwise ranking groups!
            if qc == 0 and ep != "affinity_mixed" and not has_interval:
                b_head = resolve_binding_output_head(ep, row.assay_method)
                study = _study_scope_key(row)
                rg_k = (_mhc_bag_identity(row), b_head, study) if study else None
                xg_k = (row.peptide, b_head, study) if study else None
                aff_y.append(y_t)
                aff_g.append(rg_k)
                aff_xal_g.append(xg_k)
                if is_c2:
                    aff_y_ii.append(y_t)
                    aff_g_ii.append(rg_k)
                    aff_xal_g_ii.append(xg_k)
                else:
                    aff_y_i.append(y_t)
                    aff_g_i.append(rg_k)
                    aff_xal_g_i.append(xg_k)
        elif ep == "qualitative_binding":
            qual_w += w
            if _row_is_class_ii(row):
                qual_w_ii += w
            else:
                qual_w_i += w
        elif ep.startswith("pmhc_quantity:nk_"):
            rec_k = ep.split("pmhc_quantity:nk_", 1)[1]
            nk_y.append(float(row.value))
            nk_g.append((row.source, _row_sample_group_token(row), rec_k, _mhc_bag_identity(row)))
            nk_xrec_g.append((row.source, row.peptide, _mhc_bag_identity(row)))
        elif ep.startswith("pmhc_quantity:"):
            qc = _qualifier_code(row.qualifier)
            yg_k = _yeast_arm_group_key(row)
            yeast_q.append(qc)
            yeast_lod_g.append(yg_k)
            if qc == 0:
                yeast_y.append(float(row.value))
                yeast_g.append(yg_k)
                yeast_xal_g.append(_yeast_xal_group_key(row))
        elif ep in _STABILITY_EPS:
            y_t = observation_target(row)
            y_sc = y_t * _STABILITY_CELSIUS_SCALE if ep in _STABILITY_CELSIUS_EPS else y_t
            qc = _qualifier_code(row.qualifier)
            is_susp = is_unit_suspect_stability_row(row)
            if not is_susp:
                stab_w += w
            if qc == 0:
                s_head = resolve_stability_output_head(ep, row.assay_method)
                cohort = "suspect_1014192_194" if is_susp else "clean"
                stab_y.append(y_sc)
                stab_g.append((cohort, _mhc_bag_identity(row), s_head))
        elif ep in _PROCESSING_EPS:
            proc_w += w
            if prov.get("yield_z") is not None:
                py_y.append(float(prov["yield_z"]))
                py_g.append((row.source, str(row.context.enzyme or "none")))
            if ep in ("digest_observation", "proteasome_observation") and not (
                is_endolysosomal_observation(row)
            ):
                cb = str(prov.get("cut_boundary") or "").lower()
                if cb in ("both", "n_term") and not bool(row.context.n_terminus):
                    proc_bn_w += w
                if cb in ("both", "c_term") and not bool(row.context.c_terminus):
                    proc_bc_w += w
        elif ep in _TAP_QUANT_EPS:
            tap_reg_w += w
            if _qualifier_code(row.qualifier) == 0:
                tap_y.append(observation_target(row))
                tap_g.append((row.source, "tap_ic50"))
        elif ep in _ELUTION_EPS:
            elut_w += w
        elif ep.startswith("cellular_quantity:"):
            qabund_cal_w += w
            qa_y.append(float(row.value))
            qa_g.append(_quant_abund_group_key(row))
        elif ep.startswith("elution_quantity:"):
            qc = _qualifier_code(row.qualifier)
            qgk = _quant_abund_group_key(row)
            if bool(prov.get("calibrated_tobit")) and row.value is not None:
                qabund_cal_w += w
            qa_q.append(qc)
            qa_lod_g.append(qgk)
            if qc == 0:
                qa_y.append(float(row.value))
                qa_g.append(qgk)
        elif ep in _MS_DETECT_EPS:
            msdet_w += w
            if prov.get("ms1_intensity_z") is not None:
                ms_y.append(float(prov["ms1_intensity_z"]))
                ms_g.append((row.source,))
        elif ep.startswith("ms_quantity:") and row.value is not None:
            # Strictly MHC-free continuous MS physics (retention_time, ion_mobility, synthetic MS1)
            gk_ms = (row.source, _row_sample_group_token(row) or row.source, ep)
            ms_y.append(float(row.value))
            ms_g.append(gk_ms)
            if ep == "ms_quantity:ion_mobility":
                ms_im_w += w
            elif ep == "ms_quantity:retention_time":
                ms_rt_y.append(float(row.value))
                ms_rt_g.append(gk_ms)
        elif ep in ("tcell_response", "tcr_binding", "tcr_response"):
            if ep == "tcr_binding" and skip_pos_tcr_bind_bce:
                pass
            else:
                tc_w += w
                if row.mhc:
                    fam = row.tcell_track.family if row.tcell_track is not None else ep
                    st_k = _study_scope_key(row)
                    tc_y.append(observation_target(row))
                    tc_g.append(
                        (_mhc_bag_identity(row), fam, st_k)
                        if st_k
                        else (_mhc_bag_identity(row), fam)
                    )

        if (
            row.mhc
            and row.context.coreceptor in ("CD8", "CD4")
            and (ep != "tcell_response" or float(row.value) >= 0.5)
            and _dock_host_keys(row) is not None
        ):
            dock_n += 1
        if _extract_core_span(row) is not None:
            core_align_n += 1
        if _is_multi_register_strong_binder(row):
            binder_ent_n += 1

    yeast_rg = _count_eligible_pair_groups(yeast_y, yeast_g)
    yeast_xg = _count_eligible_pair_groups(yeast_y, yeast_xal_g)
    yeast_cg = _count_corr_groups(yeast_y, yeast_g)
    yeast_lg = _count_lod_groups(yeast_q, yeast_lod_g)
    stab_pg = _count_eligible_pair_groups(stab_y, stab_g)
    tap_pg = _count_eligible_pair_groups(tap_y, tap_g)
    qa_rg = _count_eligible_pair_groups(qa_y, qa_g)
    qa_cg = _count_corr_groups(qa_y, qa_g)
    qa_lg = _count_lod_groups(qa_q, qa_lod_g)
    ms_cg = _count_corr_groups(ms_y, ms_g)
    ms_rg = _count_eligible_pair_groups(ms_y, ms_g)
    ms_rt_cg = _count_corr_groups(ms_rt_y, ms_rt_g)
    nk_rg = _count_eligible_pair_groups(nk_y, nk_g)
    nk_xg = _count_eligible_pair_groups(nk_y, nk_xrec_g)
    nk_cg = _count_corr_groups(nk_y, nk_g)

    active: list[str] = []
    if split_affinity_by_class:
        if aff_reg_w_i > 0.0 or qual_w_i > 0.0:
            active.append("affinity_i")
        if aff_reg_w_ii > 0.0 or qual_w_ii > 0.0:
            active.append("affinity_ii")
    elif aff_reg_w > 0.0 or qual_w > 0.0:
        active.append("affinity")
    if (yeast_rg + yeast_xg + yeast_cg + yeast_lg) > 0:
        active.append("yeast_continuous")
    if stab_w > 0.0 or stab_pg > 0:
        active.append("stability")
    if proc_w > 0.0 or tap_reg_w > 0.0 or tap_pg > 0:
        active.append("processing")
    if elut_w > 0.0:
        active.append("elution")
    if qabund_cal_w > 0.0 or (qa_rg + qa_cg + qa_lg) > 0:
        active.append("quant_abundance")
    if msdet_w > 0.0 or ms_im_w > 0.0 or (ms_cg + ms_rg) > 0:
        active.append("ms_detect")
    if (nk_rg + nk_xg + nk_cg) > 0:
        active.append("nk_receptor")
    if tc_w > 0.0:
        active.append("tcell")

    has_sb = shared_bank_batch is not None
    if has_sb:
        sb_valid_f = shared_bank_batch.pos_neg_valid.to(dtype=torch.float32)
        sb_w_total = float((shared_bank_batch.pos_neg_weight.float() * sb_valid_f).sum().item())
        k_neg_sb = max(1, int(shared_bank_batch.k_neg))
        # Exact 10:1 total BCE odds parity with legacy OTF (2 same-protein in main_batch +
        # 8.0/k_neg scaled across k_neg=50/64 diverse shared-bank negatives), while keeping
        # full (k_neg + 1)-way Listwise InfoNCE for deep extreme-tail ranking pressure!
        sb_bce_scale = 8.0 / max(8.0, float(k_neg_sb))
        elut_w_eff = max(1e-6, float(elut_w) + sb_w_total * sb_bce_scale)
    else:
        elut_w_eff = float(elut_w)

    fixed_w = dict(famo_balancer.weights()) if famo_balancer is not None else None
    return _V8BatchPlan(
        aff_reg_w=aff_reg_w,
        qual_w=qual_w,
        aff_pair_groups=_count_eligible_pair_groups(aff_y, aff_g),
        aff_xal_groups=_count_eligible_pair_groups(aff_y, aff_xal_g),
        yeast_rank_groups=yeast_rg,
        yeast_xal_groups=yeast_xg,
        yeast_corr_groups=yeast_cg,
        yeast_lod_groups=yeast_lg,
        stab_w=stab_w,
        stab_pair_groups=stab_pg,
        proc_w=proc_w,
        proc_yield_groups=_count_corr_groups(py_y, py_g),
        elut_w=elut_w,
        elut_infonce_bags=_count_eligible_infonce_bags(rows),
        qabund_cal_w=qabund_cal_w,
        qabund_rank_groups=qa_rg,
        qabund_corr_groups=qa_cg,
        qabund_lod_groups=qa_lg,
        msdet_w=msdet_w,
        msdet_corr_groups=ms_cg,
        ms_im_w=ms_im_w,
        ms_rt_groups=ms_rt_cg,
        nk_rank_groups=nk_rg,
        nk_xrec_groups=nk_xg,
        nk_corr_groups=nk_cg,
        tc_w=tc_w,
        tc_rank_groups=_count_eligible_pair_groups(tc_y, tc_g, min_diff=0.5),
        dock_n=dock_n,
        core_align_n=core_align_n,
        binder_ent_n=binder_ent_n,
        total_cands=total_cands,
        active_core_fams=tuple(active),
        fixed_famo_weights=fixed_w,
        split_affinity_by_class=bool(split_affinity_by_class),
        aff_reg_w_i=aff_reg_w_i,
        aff_reg_w_ii=aff_reg_w_ii,
        qual_w_i=qual_w_i,
        qual_w_ii=qual_w_ii,
        aff_pair_groups_i=_count_eligible_pair_groups(aff_y_i, aff_g_i),
        aff_pair_groups_ii=_count_eligible_pair_groups(aff_y_ii, aff_g_ii),
        aff_xal_groups_i=_count_eligible_pair_groups(aff_y_i, aff_xal_g_i),
        aff_xal_groups_ii=_count_eligible_pair_groups(aff_y_ii, aff_xal_g_ii),
        tap_reg_w=tap_reg_w,
        tap_pair_groups=tap_pg,
        proc_bn_w=proc_bn_w,
        proc_bc_w=proc_bc_w,
        skip_positive_only_tcr_binding_bce=skip_pos_tcr_bind_bce,
        elut_w_eff=elut_w_eff,
        has_shared_bank=has_sb,
    )


def _pack_v8_atomic_microbatches(
    rows: Sequence[Observation], max_rows: int
) -> list[list[Observation]]:
    if not rows:
        return []
    if max_rows <= 0 or len(rows) <= max_rows:
        return [list(rows)]
    n = len(rows)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    owner: dict[Any, int] = {}
    for idx, r in enumerate(rows):
        keys: list[Any] = []
        ep = r.endpoint
        if ep == "elution_observation" and r.value is not None and r.mhc:
            bm = _mhc_bag_identity(r)
            if float(r.value) >= 0.5:
                keys.append(("elut_bag", r.observation_id, bm))
            else:
                pid = _parent_bag_key(r)
                if pid is not None:
                    keys.append(("elut_bag", pid, bm))
        elif (
            ep in _AFFINITY_EPS
            and ep != "affinity_mixed"
            and r.qualifier == "="
            and r.value is not None
            and not any(math.isfinite(x) for x in _observation_interval_bounds(r))
        ):
            study = _study_scope_key(r)
            if study:
                b_head = resolve_binding_output_head(ep, r.assay_method)
                keys.append(("aff_r", _mhc_bag_identity(r), b_head, study))
                keys.append(("aff_x", r.peptide, b_head, study))
        elif ep.startswith("pmhc_quantity:nk_") and r.value is not None:
            rk = ep.split("pmhc_quantity:nk_", 1)[1]
            bm = _mhc_bag_identity(r)
            keys.append(("nk_r", r.source, _row_sample_group_token(r), rk, bm))
            keys.append(("nk_x", r.source, r.peptide, bm))
        elif ep.startswith("pmhc_quantity:") and r.value is not None:
            keys.append(("y_s", _yeast_arm_group_key(r)))
            if r.qualifier == "=":
                keys.append(("y_x", _yeast_xal_group_key(r)))
        elif ep.startswith(("elution_quantity:", "cellular_quantity:")) and r.value is not None:
            keys.append(("qa_s", _quant_abund_group_key(r)))
        elif ep in _STABILITY_EPS and r.qualifier == "=" and r.value is not None:
            cohort = "suspect_1014192_194" if is_unit_suspect_stability_row(r) else "clean"
            s_head = resolve_stability_output_head(ep, r.assay_method)
            keys.append(("st_r", cohort, _mhc_bag_identity(r), s_head))
        elif ep in _PROCESSING_EPS and (r.provenance or {}).get("yield_z") is not None:
            keys.append(("py_s", r.source, str(r.context.enzyme or "none")))
        elif ep in _TAP_QUANT_EPS and r.qualifier == "=" and r.value is not None:
            keys.append(("tap_r", r.source, "tap_ic50"))
        elif ep in _MS_DETECT_EPS and (r.provenance or {}).get("ms1_intensity_z") is not None:
            keys.append(("ms_s", r.source))
        elif ep.startswith("ms_quantity:") and r.value is not None:
            rg_ms = _row_sample_group_token(r) or r.source
            keys.append(("msq_s", r.source, rg_ms, ep))
        elif ep in ("tcell_response", "tcr_binding", "tcr_response") and r.mhc:
            fam = r.tcell_track.family if r.tcell_track is not None else ep
            st_k = _study_scope_key(r)
            keys.append(
                ("tc_r", _mhc_bag_identity(r), fam, st_k)
                if st_k
                else ("tc_r", _mhc_bag_identity(r), fam)
            )
        for k in keys:
            prev = owner.get(k)
            if prev is None:
                owner[k] = idx
            else:
                _union(prev, idx)

    comps: dict[int, list[Observation]] = {}
    for idx, r in enumerate(rows):
        comps.setdefault(_find(idx), []).append(r)
    groups = list(comps.values())
    groups.sort(key=lambda g: max(len(x.peptide) for x in g))
    chunks: list[list[Observation]] = []
    cur: list[Observation] = []
    for g in groups:
        if cur and len(cur) + len(g) > max_rows:
            chunks.append(cur)
            cur = list(g)
        else:
            cur.extend(g)
    if cur:
        chunks.append(cur)
    return chunks


def _compute_v8_chunk(
    model: PrestoV8,
    rows: Sequence[Observation],
    plan: _V8BatchPlan,
    *,
    receptors: Sequence[str | ReceptorInput] = ("CD8", "CD4", "coreceptor_independent"),
    neg_focal_gamma: float = 1.5,
    elution_listwise_weight: float = 0.25,
    quant_pairwise_weight: float = 0.35,
    docking_loss_weight: float = 0.25,
    tcell_rank_weight: float = 0.15,
    core_align_weight: float = 0.0,
    pres_residual_l2_weight: float = 0.0,
    binder_reg_entropy_weight: float = 0.0,
    binder_reg_entropy_open_only: bool = False,
    tobit_beta_nll: float = 0.5,
    ms_physics_direct_weight: float = 0.0,
    collated_batch: Any | None = None,
    shared_bank_batch: Any | None = None,
    sb_scores_out: list[torch.Tensor] | None = None,
    sb_pair_chunk_size: int = 0,
    sb_pres_chunk_size: int = 0,
    sb_cand_budget: int | None = None,
    sb_skip_ckpt_budget: int | None = None,
    execution_plan: TrainingExecutionPlan | None = None,
    return_aux_cache: bool = False,
    main_out_ref: list[dict[str, Any]] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    b = model.forward_batch(
        rows,
        receptors=receptors,
        compute_receptors=True,
        collated=collated_batch,
        return_shared_bank_cache=shared_bank_batch is not None,
        return_aux_cache=return_aux_cache,
    )
    if main_out_ref is not None:
        main_out_ref.append(b)
    # Leave dense model activations in AMP, but construct targets and losses in FP32.
    mu: torch.Tensor = b["primary_mu"].float()
    lv: torch.Tensor = b["primary_log_var"].float()
    dev, dt = mu.device, mu.dtype

    aff_i: list[int] = []
    aff_y: list[float] = []
    aff_q: list[int] = []
    aff_lo: list[float] = []
    aff_hi: list[float] = []
    aff_pair_elig: list[bool] = []
    aff_w: list[float] = []
    aff_c2: list[bool] = []
    aff_rg: list[tuple[Any, ...] | None] = []
    aff_xg: list[tuple[Any, ...] | None] = []
    qual_i: list[int] = []
    qual_y: list[float] = []
    qual_w: list[float] = []
    qual_c2: list[bool] = []

    y_all_i: list[int] = []
    y_all_q: list[int] = []
    y_lod_g: list[tuple[Any, ...] | None] = []
    y_ex_i: list[int] = []
    y_ex_y: list[float] = []
    y_ex_g: list[tuple[Any, ...] | None] = []
    y_ex_xg: list[tuple[Any, ...] | None] = []

    st_reg_i: list[int] = []
    st_reg_y: list[float] = []
    st_reg_q: list[int] = []
    st_reg_w: list[float] = []
    st_reg_s: list[float] = []
    st_rk_i: list[int] = []
    st_rk_y: list[float] = []
    st_rk_s: list[float] = []
    st_rk_g: list[tuple[Any, ...] | None] = []

    pr_i: list[int] = []
    pr_y: list[float] = []
    pr_w: list[float] = []
    py_i: list[int] = []
    py_y: list[float] = []
    py_g: list[tuple[Any, ...] | None] = []
    pbn_i: list[int] = []
    pbn_y: list[float] = []
    pbn_w: list[float] = []
    pbc_i: list[int] = []
    pbc_y: list[float] = []
    pbc_w: list[float] = []
    tap_i: list[int] = []
    tap_y_l: list[float] = []
    tap_q_l: list[int] = []
    tap_w_l: list[float] = []
    tap_rg: list[tuple[Any, ...] | None] = []

    el_i: list[int] = []
    el_y: list[float] = []
    el_w: list[float] = []
    el_foc: list[bool] = []
    el_obs_i: list[int] = []

    qa_cal_i: list[int] = []
    qa_cal_y: list[float] = []
    qa_cal_q: list[int] = []
    qa_cal_w: list[float] = []
    qa_rk_i: list[int] = []
    qa_rk_y: list[float] = []
    qa_rk_g: list[tuple[Any, ...] | None] = []
    qa_lod_i: list[int] = []
    qa_lod_q: list[int] = []
    qa_lod_g: list[tuple[Any, ...] | None] = []

    ms_i: list[int] = []
    ms_y: list[float] = []
    ms_w: list[float] = []
    msc_i: list[int] = []
    msc_y: list[float] = []
    msc_g: list[tuple[Any, ...] | None] = []
    ms_im_i: list[int] = []
    ms_im_y: list[float] = []
    ms_im_w: list[float] = []
    ms_rt_i: list[int] = []
    ms_rt_g: list[tuple[Any, ...] | None] = []

    nk_i: list[int] = []
    nk_y: list[float] = []
    nk_g: list[tuple[Any, ...] | None] = []
    nk_xg: list[tuple[Any, ...] | None] = []

    tc_i: list[int] = []
    tc_y: list[float] = []
    tc_w: list[float] = []
    tc_g: list[tuple[Any, ...] | None] = []

    dock_l8: list[torch.Tensor] = []
    dock_l4: list[torch.Tensor] = []
    dock_y8: list[float] = []

    dock_u = b["dock_unique"]
    row_best_q0 = b["row_best_q0"]
    cand_m4 = b["cand_mhc4d_ids"]

    from ..data.assay_routing import is_endolysosomal_observation

    for idx, row in enumerate(rows):
        if row.value is None:
            continue
        prov = row.provenance or {}
        w = _row_precision_weight(row)
        ep = row.endpoint

        if ep in _AFFINITY_EPS:
            y_t = observation_target(row)
            qc = _qualifier_code(row.qualifier)
            lo_t, hi_t = _observation_interval_bounds(row)
            has_interval = math.isfinite(lo_t) or math.isfinite(hi_t)
            aff_i.append(idx)
            aff_y.append(y_t)
            aff_q.append(qc)
            aff_lo.append(lo_t)
            aff_hi.append(hi_t)
            aff_pair_elig.append(qc == 0 and ep != "affinity_mixed" and not has_interval)
            aff_w.append(w)
            aff_c2.append(_row_is_class_ii(row))
            if qc == 0 and ep != "affinity_mixed" and not has_interval:
                b_head = resolve_binding_output_head(ep, row.assay_method)
                study = _study_scope_key(row)
                aff_rg.append((_mhc_bag_identity(row), b_head, study) if study else None)
                aff_xg.append((row.peptide, b_head, study) if study else None)
            else:
                aff_rg.append(None)
                aff_xg.append(None)
        elif ep == "qualitative_binding":
            qual_i.append(idx)
            qual_y.append(observation_target(row))
            qual_w.append(w)
            qual_c2.append(_row_is_class_ii(row))
        elif ep.startswith("pmhc_quantity:nk_"):
            rk = ep.split("pmhc_quantity:nk_", 1)[1]
            nk_i.append(idx)
            nk_y.append(float(row.value))
            nk_g.append((row.source, _row_sample_group_token(row), rk, _mhc_bag_identity(row)))
            nk_xg.append((row.source, row.peptide, _mhc_bag_identity(row)))
        elif ep.startswith("pmhc_quantity:"):
            qc = _qualifier_code(row.qualifier)
            yg_k = _yeast_arm_group_key(row)
            y_all_i.append(idx)
            y_all_q.append(qc)
            y_lod_g.append(yg_k)
            if qc == 0:
                y_ex_i.append(idx)
                y_ex_y.append(float(row.value))
                y_ex_g.append(yg_k)
                y_ex_xg.append(_yeast_xal_group_key(row))
        elif ep in _STABILITY_EPS:
            y_t = observation_target(row)
            sc = _STABILITY_CELSIUS_SCALE if ep in _STABILITY_CELSIUS_EPS else 1.0
            qc = _qualifier_code(row.qualifier)
            is_susp = is_unit_suspect_stability_row(row)
            if not is_susp:
                st_reg_i.append(idx)
                st_reg_y.append(y_t * sc)
                st_reg_q.append(qc)
                st_reg_w.append(w)
                st_reg_s.append(sc)
            if qc == 0:
                s_head = resolve_stability_output_head(ep, row.assay_method)
                cohort = "suspect_1014192_194" if is_susp else "clean"
                st_rk_i.append(idx)
                st_rk_y.append(y_t * sc)
                st_rk_s.append(sc)
                st_rk_g.append((cohort, _mhc_bag_identity(row), s_head))
        elif ep in _PROCESSING_EPS:
            yt_p = observation_target(row)
            pr_i.append(idx)
            pr_y.append(yt_p)
            pr_w.append(w)
            if prov.get("yield_z") is not None:
                py_i.append(idx)
                py_y.append(float(prov["yield_z"]))
                py_g.append((row.source, str(row.context.enzyme or "none")))
            if ep in ("digest_observation", "proteasome_observation") and not (
                is_endolysosomal_observation(row)
            ):
                cb = str(prov.get("cut_boundary") or "").lower()
                if cb in ("both", "n_term") and not bool(row.context.n_terminus):
                    pbn_i.append(idx)
                    pbn_y.append(yt_p)
                    pbn_w.append(w)
                if cb in ("both", "c_term") and not bool(row.context.c_terminus):
                    pbc_i.append(idx)
                    pbc_y.append(yt_p)
                    pbc_w.append(w)
        elif ep in _TAP_QUANT_EPS:
            yt_t = observation_target(row)
            qc_t = _qualifier_code(row.qualifier)
            tap_i.append(idx)
            tap_y_l.append(yt_t)
            tap_q_l.append(qc_t)
            tap_w_l.append(w)
            tap_rg.append((row.source, "tap_ic50") if qc_t == 0 else None)
        elif ep in _ELUTION_EPS:
            el_i.append(idx)
            el_y.append(observation_target(row))
            el_w.append(w)
            el_foc.append(ep == "elution_observation")
            if ep == "elution_observation":
                el_obs_i.append(idx)
        elif ep.startswith("cellular_quantity:"):
            qgk = _quant_abund_group_key(row)
            qa_cal_i.append(idx)
            qa_cal_y.append(float(row.value))
            qa_cal_q.append(_qualifier_code(row.qualifier))
            qa_cal_w.append(w)
            qa_rk_i.append(idx)
            qa_rk_y.append(float(row.value))
            qa_rk_g.append(qgk)
        elif ep.startswith("elution_quantity:"):
            qc = _qualifier_code(row.qualifier)
            qgk = _quant_abund_group_key(row)
            if bool(prov.get("calibrated_tobit")) and row.value is not None:
                qa_cal_i.append(idx)
                qa_cal_y.append(float(row.value))
                qa_cal_q.append(qc)
                qa_cal_w.append(w)
            qa_lod_i.append(idx)
            qa_lod_q.append(qc)
            qa_lod_g.append(qgk)
            if qc == 0:
                qa_rk_i.append(idx)
                qa_rk_y.append(float(row.value))
                qa_rk_g.append(qgk)
        elif ep in _MS_DETECT_EPS:
            ms_i.append(idx)
            ms_y.append(observation_target(row))
            ms_w.append(w)
            if prov.get("ms1_intensity_z") is not None:
                msc_i.append(idx)
                msc_y.append(float(prov["ms1_intensity_z"]))
                msc_g.append((row.source,))
        elif ep.startswith("ms_quantity:") and row.value is not None:
            gk_ms = (row.source, _row_sample_group_token(row) or row.source, ep)
            msc_i.append(idx)
            msc_y.append(float(row.value))
            msc_g.append(gk_ms)
            if ep == "ms_quantity:ion_mobility":
                ms_im_i.append(idx)
                ms_im_y.append(float(row.value))
                ms_im_w.append(w)
            elif ep == "ms_quantity:retention_time":
                ms_rt_i.append(idx)
                ms_rt_g.append(gk_ms)
        elif ep in ("tcell_response", "tcr_binding", "tcr_response"):
            if ep == "tcr_binding" and plan.skip_positive_only_tcr_binding_bce:
                pass
            else:
                tc_i.append(idx)
                tc_y.append(observation_target(row))
                tc_w.append(w)
                if row.mhc:
                    fam = row.tcell_track.family if row.tcell_track is not None else ep
                    st_k = _study_scope_key(row)
                    tc_g.append(
                        (_mhc_bag_identity(row), fam, st_k)
                        if st_k
                        else (_mhc_bag_identity(row), fam)
                    )
                else:
                    tc_g.append(None)

        bc = row_best_q0[idx]
        if (
            bc >= 0
            and dock_u
            and row.context.coreceptor in ("CD8", "CD4")
            and (ep != "tcell_response" or float(row.value) >= 0.5)
        ):
            hk = _dock_host_keys(row)
            if hk is not None and hk[0] in dock_u and hk[1] in dock_u:
                mi = cand_m4[bc]
                dock_l8.append(dock_u[hk[0]][mi])
                dock_l4.append(dock_u[hk[1]][mi])
                dock_y8.append(1.0 if row.context.coreceptor == "CD8" else 0.0)

    fam_contribs: dict[str, torch.Tensor] = {}
    metric_tensors: dict[str, torch.Tensor] = {}

    # 1. Calibrated Affinity (preserves physical nM units via Heteroscedastic Tobit NLL!)
    def _build_aff_family(
        sel_aff: list[int],
        sel_qual: list[int],
        reg_denom: float,
        qual_denom: float,
        pair_groups: int,
        xal_groups: int,
    ) -> torch.Tensor | None:
        parts: list[torch.Tensor] = []
        if sel_aff and reg_denom > 0.0:
            ii = torch.tensor([aff_i[k] for k in sel_aff], dtype=torch.long, device=dev)
            p, l_v = mu.index_select(0, ii), lv.index_select(0, ii)
            y = torch.tensor([aff_y[k] for k in sel_aff], device=dev, dtype=dt)
            q = torch.tensor([aff_q[k] for k in sel_aff], device=dev, dtype=torch.long)
            w_t = torch.tensor([aff_w[k] for k in sel_aff], device=dev, dtype=dt)
            has_any_int = any(math.isfinite(aff_lo[k]) or math.isfinite(aff_hi[k]) for k in sel_aff)
            t_lo = (
                torch.tensor([aff_lo[k] for k in sel_aff], device=dev, dtype=dt)
                if has_any_int
                else None
            )
            t_hi = (
                torch.tensor([aff_hi[k] for k in sel_aff], device=dev, dtype=dt)
                if has_any_int
                else None
            )
            parts.append(
                _weighted_sum_over(
                    heteroscedastic_tobit_loss(
                        p,
                        l_v,
                        y,
                        q,
                        target_low=t_lo,
                        target_high=t_hi,
                        beta_nll=float(tobit_beta_nll),
                    ),
                    w_t,
                    reg_denom,
                )
            )
            ex_pos = [j for j, k in enumerate(sel_aff) if aff_pair_elig[k]]
            if quant_pairwise_weight > 0.0 and len(ex_pos) >= 2:
                ei = torch.tensor(ex_pos, dtype=torch.long, device=dev)
                pe, ye = p.index_select(0, ei), y.index_select(0, ei)
                if pair_groups > 0:
                    rs, rc = _pairwise_rank_terms(pe, ye, [aff_rg[sel_aff[j]] for j in ex_pos])
                    if rs is not None and rc > 0:
                        parts.append(float(quant_pairwise_weight) * (rs / float(pair_groups)))
                if xal_groups > 0:
                    xs, xc = _pairwise_rank_terms(pe, ye, [aff_xg[sel_aff[j]] for j in ex_pos])
                    if xs is not None and xc > 0:
                        parts.append(float(quant_pairwise_weight) * (xs / float(xal_groups)))
        if sel_qual and qual_denom > 0.0:
            ii_q = torch.tensor([qual_i[k] for k in sel_qual], dtype=torch.long, device=dev)
            p_q = mu.index_select(0, ii_q)
            y_q = torch.tensor([qual_y[k] for k in sel_qual], device=dev, dtype=dt)
            w_q = torch.tensor([qual_w[k] for k in sel_qual], device=dev, dtype=dt)
            parts.append(
                _weighted_sum_over(
                    F.binary_cross_entropy_with_logits(p_q, y_q, reduction="none"),
                    w_q,
                    qual_denom,
                )
            )
        return torch.stack(parts).sum() if parts else None

    if plan.split_affinity_by_class:
        a1 = _build_aff_family(
            [k for k, c2 in enumerate(aff_c2) if not c2],
            [k for k, c2 in enumerate(qual_c2) if not c2],
            plan.aff_reg_w_i,
            plan.qual_w_i,
            plan.aff_pair_groups_i,
            plan.aff_xal_groups_i,
        )
        a2 = _build_aff_family(
            [k for k, c2 in enumerate(aff_c2) if c2],
            [k for k, c2 in enumerate(qual_c2) if c2],
            plan.aff_reg_w_ii,
            plan.qual_w_ii,
            plan.aff_pair_groups_ii,
            plan.aff_xal_groups_ii,
        )
        if a1 is not None:
            fam_contribs["affinity_i"] = a1
            metric_tensors["loss_affinity_i"] = a1
        if a2 is not None:
            fam_contribs["affinity_ii"] = a2
            metric_tensors["loss_affinity_ii"] = a2
        if a1 is not None or a2 is not None:
            comb = (
                0.5 * (a1 + a2)
                if (a1 is not None and a2 is not None)
                else (a1 if a1 is not None else a2)
            )
            assert comb is not None
            metric_tensors["loss_affinity"] = comb
    else:
        a_all = _build_aff_family(
            list(range(len(aff_i))),
            list(range(len(qual_i))),
            plan.aff_reg_w,
            plan.qual_w,
            plan.aff_pair_groups,
            plan.aff_xal_groups,
        )
        if a_all is not None:
            fam_contribs["affinity"] = a_all
            metric_tensors["loss_affinity"] = a_all

    # 2. Uncalibrated Yeast Display (0 study params: within-study Pearson + rank + implied LoD)
    y_parts: list[torch.Tensor] = []
    if y_ex_i:
        p_ex = mu[torch.tensor(y_ex_i, dtype=torch.long, device=dev)]
        y_ex = torch.tensor(y_ex_y, device=dev, dtype=dt)
        if plan.yeast_corr_groups > 0:
            cs, cc = _within_study_pearson_terms(p_ex, y_ex, y_ex_g)
            if cs is not None and cc > 0:
                y_parts.append(cs / float(plan.yeast_corr_groups))
        if plan.yeast_rank_groups > 0:
            rs, rc = _pairwise_rank_terms(p_ex, y_ex, y_ex_g)
            if rs is not None and rc > 0:
                y_parts.append(0.5 * (rs / float(plan.yeast_rank_groups)))
        if plan.yeast_xal_groups > 0:
            xs, xc = _pairwise_rank_terms(p_ex, y_ex, y_ex_xg)
            if xs is not None and xc > 0:
                y_parts.append(0.5 * (xs / float(plan.yeast_xal_groups)))
    if y_all_i and plan.yeast_lod_groups > 0:
        p_all = mu[torch.tensor(y_all_i, dtype=torch.long, device=dev)]
        ls, lc = _implied_lod_margin_terms(p_all, y_all_q, y_lod_g, margin=1.0)
        if ls is not None and lc > 0:
            y_parts.append(ls / float(plan.yeast_lod_groups))
    if y_parts:
        fam_contribs["yeast_continuous"] = torch.stack(y_parts).sum()
        metric_tensors["loss_yeast_continuous"] = fam_contribs["yeast_continuous"]

    # 3. Calibrated Kinetic & Thermal Stability (Heteroscedastic Tobit NLL + quarantined rank-only)
    st_parts: list[torch.Tensor] = []
    if st_reg_i and plan.stab_w > 0.0:
        ii = torch.tensor(st_reg_i, dtype=torch.long, device=dev)
        s_t = torch.tensor(st_reg_s, device=dev, dtype=dt)
        p = mu.index_select(0, ii) * s_t
        l_v = lv.index_select(0, ii)
        y = torch.tensor(st_reg_y, device=dev, dtype=dt)
        q = torch.tensor(st_reg_q, device=dev, dtype=torch.long)
        w_t = torch.tensor(st_reg_w, device=dev, dtype=dt)
        st_parts.append(
            _weighted_sum_over(heteroscedastic_tobit_loss(p, l_v, y, q), w_t, plan.stab_w)
        )
    if st_rk_i and plan.stab_pair_groups > 0:
        ii = torch.tensor(st_rk_i, dtype=torch.long, device=dev)
        s_r = torch.tensor(st_rk_s, device=dev, dtype=dt)
        rs, rc = _pairwise_rank_terms(
            mu.index_select(0, ii) * s_r, torch.tensor(st_rk_y, device=dev, dtype=dt), st_rk_g
        )
        if rs is not None and rc > 0:
            st_parts.append(float(quant_pairwise_weight) * (rs / float(plan.stab_pair_groups)))
    if st_parts:
        fam_contribs["stability"] = torch.stack(st_parts).sum()
        metric_tensors["loss_stability"] = fam_contribs["stability"]

    # 4. Direct Processing (BCE + N/C boundary supervision + yield correlation + TAP IC50 Tobit)
    proc_parts: list[torch.Tensor] = []
    if pr_i and plan.proc_w > 0.0:
        p = mu[torch.tensor(pr_i, dtype=torch.long, device=dev)]
        y = torch.tensor(pr_y, device=dev, dtype=dt)
        w_t = torch.tensor(pr_w, device=dev, dtype=dt)
        proc_parts.append(
            _weighted_sum_over(
                F.binary_cross_entropy_with_logits(p, y, reduction="none"), w_t, plan.proc_w
            )
        )
        if py_i and plan.proc_yield_groups > 0:
            cs, cc = _within_study_pearson_terms(
                mu[torch.tensor(py_i, dtype=torch.long, device=dev)],
                torch.tensor(py_y, device=dev, dtype=dt),
                py_g,
            )
            if cs is not None and cc > 0:
                proc_parts.append(0.5 * (cs / float(plan.proc_yield_groups)))
    if pbn_i and plan.proc_bn_w > 0.0 and "q1_n_mu" in b:
        q1_n_all: torch.Tensor = b["q1_n_mu"]
        pn = q1_n_all[torch.tensor(pbn_i, dtype=torch.long, device=dev)]
        yn = torch.tensor(pbn_y, device=dev, dtype=dt)
        wn = torch.tensor(pbn_w, device=dev, dtype=dt)
        proc_parts.append(
            0.35
            * _weighted_sum_over(
                F.binary_cross_entropy_with_logits(pn, yn, reduction="none"), wn, plan.proc_bn_w
            )
        )
    if pbc_i and plan.proc_bc_w > 0.0 and "q1_c_mu" in b:
        q1_c_all: torch.Tensor = b["q1_c_mu"]
        pc = q1_c_all[torch.tensor(pbc_i, dtype=torch.long, device=dev)]
        yc = torch.tensor(pbc_y, device=dev, dtype=dt)
        wc = torch.tensor(pbc_w, device=dev, dtype=dt)
        proc_parts.append(
            0.35
            * _weighted_sum_over(
                F.binary_cross_entropy_with_logits(pc, yc, reduction="none"), wc, plan.proc_bc_w
            )
        )
    if tap_i and plan.tap_reg_w > 0.0:
        ii_t = torch.tensor(tap_i, dtype=torch.long, device=dev)
        p_t = mu.index_select(0, ii_t)
        lv_t = lv.index_select(0, ii_t)
        y_tt = torch.tensor(tap_y_l, device=dev, dtype=dt)
        q_tt = torch.tensor(tap_q_l, device=dev, dtype=torch.long)
        w_tt = torch.tensor(tap_w_l, device=dev, dtype=dt)
        proc_parts.append(
            _weighted_sum_over(
                heteroscedastic_tobit_loss(p_t, lv_t, y_tt, q_tt, beta_nll=tobit_beta_nll),
                w_tt,
                plan.tap_reg_w,
            )
        )
        if plan.tap_pair_groups > 0:
            ex_t = [k for k, g in enumerate(tap_rg) if g is not None]
            if len(ex_t) >= 2:
                ek = torch.tensor(ex_t, dtype=torch.long, device=dev)
                rs_t, rc_t = _pairwise_rank_terms(
                    p_t.index_select(0, ek),
                    y_tt.index_select(0, ek),
                    [tap_rg[k] for k in ex_t],
                )
                if rs_t is not None and rc_t > 0:
                    proc_parts.append(
                        float(quant_pairwise_weight) * (rs_t / float(plan.tap_pair_groups))
                    )
    if proc_parts:
        p_loss = torch.stack(proc_parts).sum()
        fam_contribs["processing"] = p_loss
        metric_tensors["loss_processing"] = p_loss

    # 5. Elution (focal BCE + in-bag listwise InfoNCE + optional deduplicated 50:1 shared bank!)
    if el_i and plan.elut_w > 0.0:
        p = mu[torch.tensor(el_i, dtype=torch.long, device=dev)]
        y = torch.tensor(el_y, device=dev, dtype=dt)
        w_t = torch.tensor(el_w, device=dev, dtype=dt)
        bce = F.binary_cross_entropy_with_logits(p, y, reduction="none")
        if neg_focal_gamma > 0.0:
            fm = torch.tensor(el_foc, device=dev, dtype=torch.bool) & (y < 0.5)
            prob = torch.sigmoid(p.detach()).clamp_min(1e-4)
            bce = torch.where(fm, bce * (prob ** float(neg_focal_gamma)), bce)
        if shared_bank_batch is not None:
            sb_out = model.forward_shared_bank_decoys(
                shared_bank_batch,
                main_out=b,
                pair_chunk_size=int(sb_pair_chunk_size),
                pres_chunk_size=int(sb_pres_chunk_size),
                cand_budget=sb_cand_budget,
                skip_ckpt_budget=sb_skip_ckpt_budget,
                execution_plan=execution_plan,
            )
            if sb_scores_out is not None:
                sb_scores_out.append(sb_out["pair_max_pres_logit"])
            pos_idx_sb = sb_out["pos_row_indices"]
            pos_mu_sb = mu.index_select(0, pos_idx_sb)
            neg_mu_sb = sb_out["neg_obs_logits"].float()
            valid_sb = sb_out["pos_neg_valid"]
            w_neg_sb = sb_out["pos_neg_weight"].to(dtype=neg_mu_sb.dtype)
            neg_bce_sb = F.binary_cross_entropy_with_logits(
                neg_mu_sb, torch.zeros_like(neg_mu_sb), reduction="none"
            )
            if neg_focal_gamma > 0.0:
                neg_prob_sb = torch.sigmoid(neg_mu_sb.detach()).clamp_min(1e-4)
                neg_bce_sb = neg_bce_sb * (neg_prob_sb ** float(neg_focal_gamma))
            valid_f_sb = valid_sb.to(dtype=neg_mu_sb.dtype)
            k_neg_sb = max(1, int(neg_mu_sb.size(1)))
            sb_bce_scale = 8.0 / max(8.0, float(k_neg_sb))
            sb_w_eff = w_neg_sb * valid_f_sb * sb_bce_scale
            sb_neg_bce_sum = (neg_bce_sb * sb_w_eff).sum()
            eff_denom = max(1e-6, float(plan.elut_w_eff))
            e_loss = ((bce * w_t).sum() + sb_neg_bce_sum) / eff_denom
            if elution_listwise_weight > 0.0:
                has_any_sb = valid_sb.any(dim=1)
                if bool(has_any_sb.any().item()):
                    all_logits_sb = torch.cat(
                        [pos_mu_sb.unsqueeze(1), neg_mu_sb.masked_fill(~valid_sb, -1e4)],
                        dim=1,
                    )
                    sel_l = all_logits_sb[has_any_sb].float()
                    sb_infonce = F.cross_entropy(
                        sel_l,
                        torch.zeros(sel_l.size(0), dtype=torch.long, device=dev),
                    ).to(dtype=dt)
                    e_loss = e_loss + float(elution_listwise_weight) * sb_infonce
                    metric_tensors["loss_sb_infonce"] = sb_infonce
        else:
            eff_elut_d = plan.elut_w_eff if plan.elut_w_eff > 0.0 else plan.elut_w
            e_loss = _weighted_sum_over(bce, w_t, eff_elut_d)
            if (
                not plan.has_shared_bank
                and elution_listwise_weight > 0.0
                and el_obs_i
                and plan.elut_infonce_bags > 0
            ):
                ns, nc = _in_bag_listwise_infonce_terms(mu, rows, el_obs_i)
                if ns is not None and nc > 0:
                    e_loss = e_loss + float(elution_listwise_weight) * (
                        ns / float(plan.elut_infonce_bags)
                    )
        fam_contribs["elution"] = e_loss
        metric_tensors["loss_elution"] = e_loss

    # 6. Quantitative Surface Abundance (calibrated copies/cell -> Tobit; peak_area -> scale-free)
    qa_parts: list[torch.Tensor] = []
    if qa_cal_i and plan.qabund_cal_w > 0.0:
        ii = torch.tensor(qa_cal_i, dtype=torch.long, device=dev)
        qa_parts.append(
            _weighted_sum_over(
                heteroscedastic_tobit_loss(
                    mu.index_select(0, ii),
                    lv.index_select(0, ii),
                    torch.tensor(qa_cal_y, device=dev, dtype=dt),
                    torch.tensor(qa_cal_q, device=dev, dtype=torch.long),
                ),
                torch.tensor(qa_cal_w, device=dev, dtype=dt),
                plan.qabund_cal_w,
            )
        )
    if qa_rk_i:
        p_q = mu[torch.tensor(qa_rk_i, dtype=torch.long, device=dev)]
        y_q = torch.tensor(qa_rk_y, device=dev, dtype=dt)
        if plan.qabund_corr_groups > 0:
            cs, cc = _within_study_pearson_terms(p_q, y_q, qa_rk_g)
            if cs is not None and cc > 0:
                qa_parts.append(cs / float(plan.qabund_corr_groups))
        if plan.qabund_rank_groups > 0:
            rs, rc = _pairwise_rank_terms(p_q, y_q, qa_rk_g)
            if rs is not None and rc > 0:
                qa_parts.append(0.5 * (rs / float(plan.qabund_rank_groups)))
    if qa_lod_i and plan.qabund_lod_groups > 0:
        ls, lc = _implied_lod_margin_terms(
            mu[torch.tensor(qa_lod_i, dtype=torch.long, device=dev)],
            qa_lod_q,
            qa_lod_g,
            margin=0.75,
        )
        if ls is not None and lc > 0:
            qa_parts.append(0.5 * (ls / float(plan.qabund_lod_groups)))
    if qa_parts:
        fam_contribs["quant_abundance"] = torch.stack(qa_parts).sum()
        metric_tensors["loss_quant_abundance"] = fam_contribs["quant_abundance"]

    # 7. Isolated MHC-Free MS Detectability & Physical MS Properties (MS1, LC-RT, 1/K0 IM)
    ms_parts: list[torch.Tensor] = []
    if ms_i and plan.msdet_w > 0.0:
        p = mu[torch.tensor(ms_i, dtype=torch.long, device=dev)]
        y = torch.tensor(ms_y, device=dev, dtype=dt)
        w_t = torch.tensor(ms_w, device=dev, dtype=dt)
        ms_parts.append(
            _weighted_sum_over(
                F.binary_cross_entropy_with_logits(p, y, reduction="none"), w_t, plan.msdet_w
            )
        )
    if msc_i and plan.msdet_corr_groups > 0:
        p_c = mu[torch.tensor(msc_i, dtype=torch.long, device=dev)]
        y_c = torch.tensor(msc_y, device=dev, dtype=dt)
        cs, cc = _within_study_pearson_terms(p_c, y_c, msc_g)
        if cs is not None and cc > 0:
            ms_parts.append(0.5 * (cs / float(plan.msdet_corr_groups)))
    if ms_im_i and plan.ms_im_w > 0.0:
        # Direct physical 1/K0 supervision (generalizes to unseen runs with recorded OR missing z!)
        p_im = mu[torch.tensor(ms_im_i, dtype=torch.long, device=dev)].float()
        y_im = torch.tensor(ms_im_y, device=dev, dtype=torch.float32)
        w_im = torch.tensor(ms_im_w, device=dev, dtype=torch.float32)
        phys_im = bool(getattr(model.config, "physical_mz_im", False))
        im_reg = (15.0 if phys_im else 10.0) * F.smooth_l1_loss(
            p_im, y_im, reduction="none", beta=0.02 if phys_im else 0.05
        )
        ms_parts.append(_weighted_sum_over(im_reg, w_im, plan.ms_im_w).to(dtype=dt))
    if ms_rt_i and plan.ms_rt_groups > 0:
        # Gentle unit-variance standardized-iRT anchor so RT has a universal run-invariant scale!
        by_rt_grp: dict[tuple[Any, ...], list[int]] = {}
        for pos_k, gk in enumerate(ms_rt_g):
            if gk is not None:
                by_rt_grp.setdefault(gk, []).append(ms_rt_i[pos_k])
        rt_anc_terms: list[torch.Tensor] = []
        for idxs in by_rt_grp.values():
            if len(idxs) < 3:
                continue
            pr = mu[torch.tensor(idxs, dtype=torch.long, device=dev)].float()
            pr_mean = pr.mean()
            pr_std = torch.sqrt(pr.var(unbiased=False).clamp_min(1e-6))
            rt_anc_terms.append(pr_mean.pow(2) + (pr_std - 1.0).pow(2))
        if rt_anc_terms:
            ms_parts.append(
                (0.05 * torch.stack(rt_anc_terms).sum() / float(plan.ms_rt_groups)).to(dtype=dt)
            )
    if ms_parts:
        m_loss = torch.stack(ms_parts).sum()
        fam_contribs["ms_detect"] = m_loss
        metric_tensors["loss_ms_detect"] = m_loss

    # 8. NK Receptor Recognition (scale-free within-receptor + cross-receptor NKG2A vs NKG2C rank!)
    nk_parts: list[torch.Tensor] = []
    if nk_i:
        p_n = mu[torch.tensor(nk_i, dtype=torch.long, device=dev)]
        y_n = torch.tensor(nk_y, device=dev, dtype=dt)
        if plan.nk_corr_groups > 0:
            cs, cc = _within_study_pearson_terms(p_n, y_n, nk_g)
            if cs is not None and cc > 0:
                nk_parts.append(cs / float(plan.nk_corr_groups))
        if plan.nk_rank_groups > 0:
            rs, rc = _pairwise_rank_terms(p_n, y_n, nk_g)
            if rs is not None and rc > 0:
                nk_parts.append(0.5 * (rs / float(plan.nk_rank_groups)))
        if plan.nk_xrec_groups > 0:
            xs, xc = _pairwise_rank_terms(p_n, y_n, nk_xg)
            if xs is not None and xc > 0:
                nk_parts.append(0.5 * (xs / float(plan.nk_xrec_groups)))
    if nk_parts:
        fam_contribs["nk_receptor"] = torch.stack(nk_parts).sum()
        metric_tensors["loss_nk_receptor"] = fam_contribs["nk_receptor"]

    # 9. T-cell & Paired TCR Responses
    if tc_i and plan.tc_w > 0.0:
        p = mu[torch.tensor(tc_i, dtype=torch.long, device=dev)]
        y = torch.tensor(tc_y, device=dev, dtype=dt)
        w_t = torch.tensor(tc_w, device=dev, dtype=dt)
        t_loss = _weighted_sum_over(
            F.binary_cross_entropy_with_logits(p, y, reduction="none"), w_t, plan.tc_w
        )
        if tcell_rank_weight > 0.0 and plan.tc_rank_groups > 0 and len(tc_i) >= 2:
            rs, rc = _pairwise_rank_terms(p, y, tc_g, min_diff=0.5, margin=0.25)
            if rs is not None and rc > 0:
                t_loss = t_loss + float(tcell_rank_weight) * (rs / float(plan.tc_rank_groups))
        fam_contribs["tcell"] = t_loss
        metric_tensors["loss_tcell"] = t_loss

    # 10. Coreceptor Docking
    dock_contrib: torch.Tensor | None = None
    if dock_l8 and plan.dock_n > 0:
        l8 = torch.stack(dock_l8)
        l4 = torch.stack(dock_l4)
        y8 = torch.tensor(dock_y8, device=dev, dtype=dt)
        dock_contrib = (
            0.5
            * (
                F.binary_cross_entropy_with_logits(l8, y8, reduction="sum")
                + F.binary_cross_entropy_with_logits(l4, 1.0 - y8, reduction="sum")
            )
            / float(plan.dock_n)
        )
        metric_tensors["loss_docking"] = dock_contrib

    # Combine with exact full-batch unified FAMO weights
    total = torch.zeros((), device=dev, dtype=dt)
    if plan.fixed_famo_weights is not None and plan.active_core_fams:
        w_map = plan.fixed_famo_weights
        f_act = [f for f in plan.active_core_fams if f in w_map]
        f_ext = [f for f in plan.active_core_fams if f not in w_map]
        w_sum = sum(w_map[f] for f in f_act)
        if w_sum > 0.0:
            for f in f_act:
                if f in fam_contribs:
                    total = total + (w_map[f] / w_sum) * fam_contribs[f]
        if f_ext:
            es = 0.25 / float(len(f_ext))
            for f in f_ext:
                if f in fam_contribs:
                    total = total + es * fam_contribs[f]
    elif plan.active_core_fams:
        inv_n = 1.0 / float(len(plan.active_core_fams))
        for f in plan.active_core_fams:
            if f in fam_contribs:
                total = total + inv_n * fam_contribs[f]

    if dock_contrib is not None:
        dw = (
            float(plan.fixed_famo_weights["docking"])
            if (plan.fixed_famo_weights is not None and "docking" in plan.fixed_famo_weights)
            else float(docking_loss_weight)
        )
        total = total + dw * dock_contrib

    # Unthrottled direct MS physics gradient onto parameter-disjoint ms_backbone (0 Q0/Q3 leak!)
    if (
        float(ms_physics_direct_weight) > 0.0
        and "ms_detect" in fam_contribs
        and bool(model.config.dedicated_ms_encoder)
    ):
        total = total + float(ms_physics_direct_weight) * fam_contribs["ms_detect"]

    # 11. Experimental core-alignment supervision (exact candidate-register NLL / span log-marginal)
    if core_align_weight > 0.0 and plan.core_align_n > 0 and b.get("q0") is not None:
        pos_w_all: torch.Tensor | None = b["q0"].get("pos_w")
        geom_d: dict[str, Any] | None = b["q0"].get("geom")
        eff_t0_all: torch.Tensor | None = geom_d.get("eff_t0") if isinstance(geom_d, dict) else None
        eff_t1_all: torch.Tensor | None = geom_d.get("eff_t1") if isinstance(geom_d, dict) else None
        reg_info_d: dict[str, Any] | None = (
            b["q0"].get("reg_info") if isinstance(b["q0"].get("reg_info"), dict) else None
        )
        cand_pair_ids: Sequence[int] = b["cand_pair_ids"]
        ca_rows: list[tuple[int, int, int, bool]] = []
        for idx, row in enumerate(rows):
            span = _extract_core_span(row)
            if span is None:
                continue
            bc = row_best_q0[idx]
            if bc < 0:
                continue
            ca_rows.append((cand_pair_ids[bc], span[0], span[1], span[2]))
        reg_exact_map: dict[tuple[int, int, int], int] = {}
        reg_by_pair: dict[int, list[tuple[int, int, int]]] = {}
        cand_log_probs_all: torch.Tensor | None = None
        if ca_rows and reg_info_d is not None:
            cand_log_probs_all = reg_info_d["cand_log_probs"]
            # GPU-filter to ONLY the ~16 core_align pairs (avoids copying 100k+ decoy candidates!)
            target_pis_t = torch.tensor(
                sorted({pi for pi, _, _, _ in ca_rows}), dtype=torch.long, device=dev
            )
            c_pi_t = reg_info_d["cand_pair_ids"]
            sel_ci_t = torch.nonzero(torch.isin(c_pi_t, target_pis_t), as_tuple=False).squeeze(-1)
            if sel_ci_t.numel() > 0:
                ca_meta = (
                    torch.stack(
                        [
                            sel_ci_t,
                            c_pi_t.index_select(0, sel_ci_t),
                            reg_info_d["cand_starts"].index_select(0, sel_ci_t),
                            reg_info_d["cand_lens"].index_select(0, sel_ci_t),
                        ],
                        dim=1,
                    )
                    .detach()
                    .cpu()
                    .tolist()
                )
                for ci, pi_v, st_v, ln_v in ca_meta:
                    reg_exact_map.setdefault((int(pi_v), int(st_v), int(ln_v)), int(ci))
                    reg_by_pair.setdefault(int(pi_v), []).append((int(st_v), int(ln_v), int(ci)))
        if ca_rows and (pos_w_all is not None or cand_log_probs_all is not None):
            ca_terms: list[torch.Tensor] = []
            for pi, s0, s1, is_crys in ca_rows:
                clen = s1 - s0
                term: torch.Tensor | None = None
                if cand_log_probs_all is not None:
                    exact_ci = reg_exact_map.get((pi, s0, clen))
                    if is_crys and exact_ci is not None:
                        term = -cand_log_probs_all[exact_ci]
                        if pos_w_all is not None:
                            mass = pos_w_all[pi, s0:s1].sum().clamp_min(1e-5)
                            term = term + 0.20 * (-torch.log(mass))
                    else:
                        in_span = [
                            ci_c
                            for st_c, ln_c, ci_c in reg_by_pair.get(pi, ())
                            if st_c >= s0 and (st_c + ln_c) <= s1
                        ]
                        if in_span:
                            idx_t = torch.tensor(in_span, dtype=torch.long, device=dev)
                            lse_s = torch.logsumexp(
                                cand_log_probs_all.index_select(0, idx_t), dim=0
                            )
                            term = -lse_s
                if term is None and pos_w_all is not None:
                    pw = pos_w_all[pi]
                    mass = pw[s0:s1].sum().clamp_min(1e-5)
                    term = -torch.log(mass)
                    if is_crys:
                        mid = (s0 + s1 - 1) // 2
                        m0 = max(s0, mid - 1)
                        m1 = min(s1, mid + 2)
                        term = term + 0.5 * (-torch.log(pw[m0:m1].sum().clamp_min(1e-5)))
                        if eff_t0_all is not None and eff_t1_all is not None:
                            t0_tgt = torch.tensor(float(s0), device=dev, dtype=eff_t0_all.dtype)
                            t1_tgt = torch.tensor(float(s1 - 1), device=dev, dtype=eff_t1_all.dtype)
                            term = term + 0.25 * (
                                F.smooth_l1_loss(eff_t0_all[pi], t0_tgt)
                                + F.smooth_l1_loss(eff_t1_all[pi], t1_tgt)
                            )
                if term is not None:
                    ca_terms.append(term.to(dtype=dt))
            if ca_terms:
                ca_loss = torch.stack(ca_terms).sum() / float(plan.core_align_n)
                total = total + float(core_align_weight) * ca_loss
                metric_tensors["loss_core_align"] = ca_loss

    # 12. Exact-microbatch-parity L2 anchor on WT presentation residual (never penalizes KOs!)
    c_delta_wt: torch.Tensor | None = b.get("c_delta_wt")
    if pres_residual_l2_weight > 0.0 and plan.total_cands > 0 and c_delta_wt is not None:
        pr_l2 = (c_delta_wt.float().pow(2).sum() / float(plan.total_cands)).to(dtype=dt)
        total = total + float(pres_residual_l2_weight) * pr_l2
        metric_tensors["loss_pres_residual_l2"] = pr_l2

    # 13. Annealed binder-only normalized register entropy sharpening (NEVER applied on decoys!)
    if (
        float(binder_reg_entropy_weight) > 0.0
        and plan.binder_ent_n > 0
        and b.get("q0") is not None
        and isinstance(b["q0"].get("reg_info"), dict)
    ):
        reg_nent: torch.Tensor = b["q0"]["reg_info"]["reg_norm_entropy"]
        cand_pair_ids_e: Sequence[int] = b["cand_pair_ids"]
        ent_pis = [
            cand_pair_ids_e[row_best_q0[idx]]
            for idx, row in enumerate(rows)
            if row_best_q0[idx] >= 0 and _is_multi_register_strong_binder(row)
        ]
        if ent_pis:
            pi_e_t = torch.tensor(ent_pis, dtype=torch.long, device=dev)
            ent_vals = reg_nent.index_select(0, pi_e_t).float()
            if binder_reg_entropy_open_only:
                pair_op_e = b["q0"].get("pair_open_prob")
                if isinstance(pair_op_e, torch.Tensor):
                    # Strictly sequence-derived groove openness gate (zero class labels!)
                    open_gate = (pair_op_e.detach().index_select(0, pi_e_t).float() >= 0.5).float()
                    ent_vals = ent_vals * open_gate
            ent_loss = (ent_vals.sum() / float(plan.binder_ent_n)).to(dtype=dt)
            total = total + float(binder_reg_entropy_weight) * ent_loss
            metric_tensors["loss_binder_reg_entropy"] = ent_loss

    if not total.requires_grad:
        total = total.requires_grad_(True)
    metric_tensors["loss_total"] = total
    # Single bulk GPU->CPU transfer instead of ~15 sequential .item() sync stalls per micro-batch!
    m_keys = list(metric_tensors.keys())
    m_vals = (
        torch.stack([metric_tensors[k].detach().float() for k in m_keys]).cpu().tolist()
        if m_keys
        else []
    )
    metrics: dict[str, float] = {k: float(v) for k, v in zip(m_keys, m_vals, strict=True)}
    return total, metrics


_RELATIVE_APC_CALIBRATION_MODES: frozenset[str] = frozenset(
    {"lfq_relative", "dia_lfq_relative", "mapp_proteasome_relative"}
)


def _apc_contrast_weight(meta: Mapping[str, Any]) -> float:
    """Return finite positive contrast weight or ``0.0`` when ignored/invalid."""
    raw = meta.get("weight", 1.0)
    if raw is None:
        return 1.0
    try:
        w = float(raw)
    except (TypeError, ValueError):
        return 0.0
    return w if (math.isfinite(w) and w > 0.0) else 0.0


def _apc_contrast_centering_scope(
    row: Observation,
    meta: Mapping[str, Any],
) -> tuple[str, str, str, str] | None:
    """Scope relative plex-centering by ``(dataset_id, study_id, calibration_mode, plex_id)``.

    Prevents unrelated datasets, studies, or normalization regimes that reuse local plex
    identifiers (e.g. ``"1"``) from being centered together.
    """
    cal = str(meta.get("calibration_mode") or "").strip()
    if cal not in _RELATIVE_APC_CALIBRATION_MODES:
        return None
    prov = row.provenance or {}
    ds_id = str(
        meta.get("dataset_id")
        or prov.get("dataset_id")
        or meta.get("study_id")
        or prov.get("study_id")
        or row.source
        or ""
    ).strip()
    study_id = str(meta.get("study_id") or prov.get("study_id") or "").strip()
    local_plex = str(meta.get("plex_id") or ds_id or "").strip()
    if not local_plex:
        return None
    return (ds_id, study_id, cal, local_plex)


def _prepare_apc_contrast_pairs(
    contrast_rows: Sequence[Observation],
) -> tuple[list[Observation], list[Observation], list[dict[str, Any]]]:
    valid_pert: list[Observation] = []
    valid_ctrl: list[Observation] = []
    metas: list[dict[str, Any]] = []
    for row in contrast_rows:
        c = (row.provenance or {}).get(QUANT_CONTRAST_KEY)
        if not isinstance(c, dict):
            continue
        if _apc_contrast_weight(c) <= 0.0:
            continue
        tgt = c.get("target_log2_fc")
        if tgt is None or not math.isfinite(float(tgt)):
            continue
        valid_pert.append(row)
        valid_ctrl.append(_make_control_observation(row, c))
        metas.append(c)
    return valid_pert, valid_ctrl, metas


def _score_apc_contrast_from_batch(
    b: Mapping[str, Any],
    valid_pert: Sequence[Observation],
    metas: Sequence[dict[str, Any]],
    *,
    offset: int = 0,
    defer_metric_sync: bool = False,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Score paired APC perturbation contrasts with dataset-scoped weighted plex-centering.

    Zero-weight (``weight <= 0``) entries are excluded before group statistics, eligibility
    counts, loss computation, and autograd so ignored rows have exact zero gradient and
    cannot shift active group means. Fractional positive weights use weight-weighted group
    means inside each ``(dataset_id, study_id, calibration_mode, plex_id)`` group with
    ``>= 2`` active exact entries, giving exact equality to unweighted means for uniform
    weights and continuous behavior as any weight approaches ``0+``.
    """
    m = len(valid_pert)
    if m == 0:
        return None, {}
    raw_weights = [_apc_contrast_weight(c) for c in metas]
    active_pos = [i for i, w in enumerate(raw_weights) if w > 0.0]
    if not active_pos:
        return None, {}

    s0 = int(offset)
    s2 = s0 + 2 * m
    surf_mu = b["row_pres_mu"][s0:s2]
    surf_lv = b["row_pres_log_var"][s0:s2]
    q1_mu = b["q1_mu"][s0:s2]
    q1_lv = b["q1_log_var"][s0:s2]
    dev, dt = surf_mu.device, surf_mu.dtype

    act_t = torch.tensor(active_pos, dtype=torch.long, device=dev)
    act_ctrl_t = act_t + m
    act_rows = [valid_pert[i] for i in active_pos]
    act_metas = [metas[i] for i in active_pos]
    act_weights = [raw_weights[i] for i in active_pos]

    use_q1 = torch.tensor(
        [
            (not r.mhc) or str(c.get("calibration_mode") or "") == "mapp_proteasome_relative"
            for r, c in zip(act_rows, act_metas, strict=True)
        ],
        device=dev,
        dtype=torch.bool,
    )
    sc_p = torch.where(use_q1, q1_mu.index_select(0, act_t), surf_mu.index_select(0, act_t))
    sc_c = torch.where(
        use_q1, q1_mu.index_select(0, act_ctrl_t), surf_mu.index_select(0, act_ctrl_t)
    )
    lv_pair = 0.5 * (
        torch.where(use_q1, q1_lv.index_select(0, act_t), surf_lv.index_select(0, act_t))
        + torch.where(
            use_q1, q1_lv.index_select(0, act_ctrl_t), surf_lv.index_select(0, act_ctrl_t)
        )
    )
    pred_fc = (sc_p - sc_c) / math.log(2.0)

    tgt_fc = torch.tensor([float(c["target_log2_fc"]) for c in act_metas], device=dev, dtype=dt)
    weights = torch.tensor(act_weights, device=dev, dtype=dt)
    censor = [str(c.get("fc_censor_status") or "exact") for c in act_metas]

    # Plex-center ONLY active exact TIC-normalized relative LFQ / MAPP within each
    # (dataset_id, study_id, calibration_mode, plex_id) scope (NEVER calibrated KOs!).
    plex_exact: dict[tuple[str, str, str, str], list[int]] = {}
    for i, (row, c) in enumerate(zip(act_rows, act_metas, strict=True)):
        if censor[i] != "exact":
            continue
        scope_key = _apc_contrast_centering_scope(row, c)
        if scope_key is not None:
            plex_exact.setdefault(scope_key, []).append(i)

    pred_adj = pred_fc.clone()
    tgt_adj = tgt_fc.clone()
    for idxs in plex_exact.values():
        if len(idxs) >= 2:
            ii = torch.tensor(idxs, dtype=torch.long, device=dev)
            w_grp = weights.index_select(0, ii)
            w_norm = w_grp / w_grp.sum().clamp_min(1e-12)
            pred_sub = pred_fc.index_select(0, ii)
            tgt_sub = tgt_fc.index_select(0, ii)
            pred_adj[ii] = pred_sub - (w_norm * pred_sub).sum()
            tgt_adj[ii] = tgt_sub - (w_norm * tgt_sub).sum()

    q_codes = torch.tensor(
        [
            -1 if cs == "left_censored_loss" else (1 if cs == "right_censored_gain" else 0)
            for cs in censor
        ],
        device=dev,
        dtype=torch.long,
    )
    err = heteroscedastic_tobit_loss(pred_adj, lv_pair, tgt_adj.clamp(-6.0, 6.0), q_codes)
    loss = (err * weights).sum() / weights.sum().clamp_min(1e-6)
    return loss, _finalize_aux_metrics(
        {
            "loss_apc_contrast": loss.detach(),
            "apc_contrast_pairs": float(len(active_pos)),
        },
        defer_metric_sync=defer_metric_sync,
    )


def compute_v8_apc_contrast_loss(
    model: PrestoV8,
    contrast_rows: Sequence[Observation],
    *,
    defer_metric_sync: bool = False,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Paired perturbation-vs-control contrast loss (plex-centering ONLY on relative LFQ/MAPP!)."""
    valid_pert, valid_ctrl, metas = _prepare_apc_contrast_pairs(contrast_rows)
    if not valid_pert:
        return None, {}
    b = model.forward_batch(valid_pert + valid_ctrl, compute_receptors=False)
    return _score_apc_contrast_from_batch(
        b, valid_pert, metas, offset=0, defer_metric_sync=defer_metric_sync
    )


def evaluate_v8_apc_contrast_suite(
    model: PrestoV8,
    contrast_rows: Sequence[Observation],
    *,
    max_rows: int = 4096,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Evaluate held-out paired biological contrasts (Spearman, Pearson, RMSE, sign & censoring).

    Also computes ``frac_nonzero_pred_delta`` as an explicit canary so silent zero-delta
    control-construction regressions can never pass undetected.
    """
    if not contrast_rows:
        return {"n_pairs": 0}
    rows_use: Sequence[Observation] = contrast_rows
    if max_rows > 0 and len(contrast_rows) > int(max_rows):
        step = max(1, len(contrast_rows) // int(max_rows))
        rows_use = [contrast_rows[i] for i in range(0, len(contrast_rows), step)][: int(max_rows)]

    valid_pert, valid_ctrl, metas = _prepare_apc_contrast_pairs(rows_use)
    if not valid_pert:
        return {"n_pairs": 0}

    prev_mode = model.training
    model.eval()
    preds_all: list[float] = []
    tgts_all: list[float] = []
    censors_all: list[str] = []
    ds_all: list[str] = []
    p2_all: list[str] = []
    try:
        with torch.no_grad():
            bs = max(1, int(batch_size))
            for i0 in range(0, len(valid_pert), bs):
                p_ch = valid_pert[i0 : i0 + bs]
                c_ch = valid_ctrl[i0 : i0 + bs]
                m_ch = metas[i0 : i0 + bs]
                m = len(p_ch)
                fb = model.forward_batch(list(p_ch) + list(c_ch), compute_receptors=False)
                surf_mu = fb["row_pres_mu"].float()
                q1_mu = fb["q1_mu"].float()
                use_q1 = torch.tensor(
                    [
                        (not r.mhc)
                        or str(cm.get("calibration_mode") or "") == "mapp_proteasome_relative"
                        for r, cm in zip(p_ch, m_ch, strict=True)
                    ],
                    device=surf_mu.device,
                    dtype=torch.bool,
                )
                sc_p = torch.where(use_q1, q1_mu[:m], surf_mu[:m])
                sc_c = torch.where(use_q1, q1_mu[m : 2 * m], surf_mu[m : 2 * m])
                p_fc = ((sc_p - sc_c) / math.log(2.0)).detach().cpu().tolist()
                for j, pf in enumerate(p_fc):
                    preds_all.append(float(pf))
                    tgts_all.append(float(m_ch[j]["target_log2_fc"]))
                    censors_all.append(str(m_ch[j].get("fc_censor_status") or "exact"))
                    ds_all.append(str(m_ch[j].get("dataset_id") or p_ch[j].source or "unknown"))
                    pep_j = p_ch[j].peptide
                    p2_all.append(pep_j[1].upper() if len(pep_j) >= 2 else "")
    finally:
        model.train(prev_mode)

    import numpy as np
    from scipy.stats import pearsonr, rankdata, spearmanr

    def _summarize(idxs: Sequence[int]) -> dict[str, Any]:
        if not idxs:
            return {"n_pairs": 0}
        p_arr = np.asarray([preds_all[i] for i in idxs], dtype=np.float64)
        t_arr = np.asarray([tgts_all[i] for i in idxs], dtype=np.float64)
        c_list = [censors_all[i] for i in idxs]
        ex_m = np.asarray([c == "exact" for c in c_list], dtype=bool)
        lo_m = np.asarray([c == "left_censored_loss" for c in c_list], dtype=bool)
        ga_m = np.asarray([c == "right_censored_gain" for c in c_list], dtype=bool)
        p2_pro_m = np.asarray([p2_all[i] == "P" for i in idxs], dtype=bool)
        p2_ala_m = np.asarray([p2_all[i] == "A" for i in idxs], dtype=bool)

        rec: dict[str, Any] = {
            "n_pairs": int(len(idxs)),
            "n_exact": int(ex_m.sum()),
            "n_censored_loss": int(lo_m.sum()),
            "n_censored_gain": int(ga_m.sum()),
            "frac_nonzero_pred_delta": round(float(np.mean(np.abs(p_arr) > 1e-6)), 4),
            "mean_abs_pred_fc": round(float(np.mean(np.abs(p_arr))), 4),
        }
        if int(ex_m.sum()) >= 3:
            pe, te = p_arr[ex_m], t_arr[ex_m]
            rec["rmse_log2_fc"] = round(float(np.sqrt(np.mean((pe - te) ** 2))), 4)
            rec["mean_pred_fc_exact"] = round(float(np.mean(pe)), 4)
            rec["mean_target_fc_exact"] = round(float(np.mean(te)), 4)
            if float(np.std(pe)) > 1e-9 and float(np.std(te)) > 1e-9:
                sp_v = spearmanr(te, pe).statistic
                pr_v = pearsonr(te, pe).statistic
                if sp_v is not None and math.isfinite(float(sp_v)):
                    rec["spearman"] = round(float(sp_v), 4)
                if pr_v is not None and math.isfinite(float(pr_v)):
                    rec["pearson"] = round(float(pr_v), 4)
            big = np.abs(te) >= 0.5
            if int(big.sum()) >= 1:
                rec["sign_accuracy_ge_0_5"] = round(
                    float(np.mean(np.sign(pe[big]) == np.sign(te[big]))), 4
                )
        if int(lo_m.sum()) > 0:
            rec["mean_pred_fc_censored_loss"] = round(float(np.mean(p_arr[lo_m])), 4)
        if int(ga_m.sum()) > 0:
            rec["mean_pred_fc_censored_gain"] = round(float(np.mean(p_arr[ga_m])), 4)
        if int(lo_m.sum()) >= 2 and int(ga_m.sum()) >= 2:
            # Mann-Whitney U AUROC for censored gain > censored loss
            g_vals = p_arr[ga_m]
            l_vals = p_arr[lo_m]
            ranks_gl = rankdata(np.concatenate([g_vals, l_vals]))
            n_g = len(g_vals)
            u_gl = float(np.sum(ranks_gl[:n_g])) - (n_g * (n_g + 1)) / 2.0
            rec["censored_gain_vs_loss_auroc"] = round(u_gl / float(n_g * len(l_vals)), 4)
        if int(p2_pro_m.sum()) >= 5 and int(p2_ala_m.sum()) >= 5:
            # P2-Pro vs. P2-Ala subpeptidome split (e.g. HLA-B*51:01 ERAP1 KD: P2-Pro
            # is protected from ERAP1 over-trimming in WT while P2-Ala is destroyed in WT
            # and spared under ERAP1 KD -> higher predicted log2 FC on P2-Ala).
            a_vals = p_arr[p2_ala_m]
            pr_vals = p_arr[p2_pro_m]
            ranks_ap = rankdata(np.concatenate([a_vals, pr_vals]))
            n_a = len(a_vals)
            u_ap = float(np.sum(ranks_ap[:n_a])) - (n_a * (n_a + 1)) / 2.0
            rec["n_p2_pro"] = int(p2_pro_m.sum())
            rec["n_p2_ala"] = int(p2_ala_m.sum())
            rec["p2_pro_pred_mean"] = round(float(np.mean(pr_vals)), 4)
            rec["p2_ala_pred_mean"] = round(float(np.mean(a_vals)), 4)
            rec["p2_ala_minus_pro_pred_gap"] = round(float(np.mean(a_vals) - np.mean(pr_vals)), 4)
            rec["p2_pro_vs_ala_auroc"] = round(u_ap / float(n_a * len(pr_vals)), 4)
            ex_pro = ex_m & p2_pro_m
            ex_ala = ex_m & p2_ala_m
            if int(ex_pro.sum()) >= 5 and int(ex_ala.sum()) >= 5:
                t_pro_m = float(np.mean(t_arr[ex_pro]))
                t_ala_m = float(np.mean(t_arr[ex_ala]))
                rec["p2_pro_tgt_mean_exact"] = round(t_pro_m, 4)
                rec["p2_ala_tgt_mean_exact"] = round(t_ala_m, 4)
                rec["p2_ala_minus_pro_tgt_gap_exact"] = round(t_ala_m - t_pro_m, 4)
        return rec

    out = _summarize(list(range(len(preds_all))))
    by_ds: dict[str, list[int]] = {}
    for i, ds_k in enumerate(ds_all):
        by_ds.setdefault(ds_k, []).append(i)
    if by_ds:
        out["by_dataset"] = {ds_k: _summarize(idxs) for ds_k, idxs in sorted(by_ds.items())}
    return out


def _finalize_aux_metrics(
    raw_metrics: dict[str, Any], *, defer_metric_sync: bool = False
) -> dict[str, Any]:
    if defer_metric_sync:
        return raw_metrics
    t_keys = [k for k, v in raw_metrics.items() if isinstance(v, torch.Tensor)]
    if not t_keys:
        return raw_metrics
    vals = torch.stack([raw_metrics[k].detach().float().reshape(()) for k in t_keys]).cpu().tolist()
    out = dict(raw_metrics)
    for k, v in zip(t_keys, vals, strict=True):
        out[k] = float(v)
    return out


def v8_stage_grad_norms(model: PrestoV8) -> dict[str, float]:
    """Per-stage L2 gradient norms across all causal stages (for InteractionNode benchmarks)."""
    stage_prefixes = {
        "encoder": ("encoder.", "aux_protein_encoder."),
        "binding": (
            "groove_",
            "pocket_extractor.",
            "q0_",
            "mhc_",
            "pep_",
            "contact_",
            "pb_",
            "pos_energy_",
            "allele_pool_",
            "bind_fuse.",
            "hl_kd_",
        ),
        "processing": (
            "flank_",
            "proc_",
            "junc_",
            "ctx_encoder.",
            "default_enzyme_",
            "erap_kinetics.",
        ),
        "lab_digestion": ("lab_digestion_head.",),
        "presentation": (
            "pres_interact.",
            "pres_ctx_mod.",
            "pres_ctx_mod_open.",
            "pres_kd_",
            "pres_proc_",
        ),
        "ms_obs": ("ms_backbone.", "ms_seq_encoder.", "ms_int_pres_slope_raw."),
        "recognition": (
            "missing_rec",
            "rec_pair_proj.",
            "unspecified_coreceptor",
            "no_coreceptor",
            "tcr_attn.",
            "q5_rim_encoder.",
            "recog_interact.",
            "recog_pep_",
            "recog_kd_",
            "recog_proc_",
            "effector_interact.",
            "tcell_ordinal_head.",
        ),
        "readout": ("output_types.", "readout."),
    }
    sums = {k: 0.0 for k in stage_prefixes}
    grad_tensors: list[torch.Tensor] = []
    grad_stages: list[str] = []
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        matched: str | None = None
        for st, prefs in stage_prefixes.items():
            if name.startswith(prefs):
                matched = st
                break
        if matched is not None:
            grad_tensors.append(p.grad.detach())
            grad_stages.append(matched)
    if grad_tensors:
        # Single fused CUDA _foreach_norm + 1 bulk D2H transfer (0 per-param .item() stalls!)
        norms = torch._foreach_norm(grad_tensors, ord=2)
        sq_vals = torch.stack([n.float().pow(2) for n in norms]).cpu().tolist()
        for st, sq in zip(grad_stages, sq_vals, strict=True):
            sums[st] += float(sq)
    return {f"grad_{k}": round(math.sqrt(v), 4) for k, v in sums.items()}


def compute_v8_allele_swap_loss(
    model: PrestoV8,
    groups: Sequence[AlleleSwapGroup],
    *,
    temperature: float = 0.50,
    margin: float = 1.5,
    preencoded: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]] | None = None,
    defer_metric_sync: bool = False,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Bounded pure-Q0 cross-allele binding margin contrast for ``PrestoV8``."""
    if not groups:
        return None, {}
    flat_pairs, spans = flatten_allele_swap_pairs(groups)
    if not flat_pairs:
        return None, {}
    pep_seqs: list[str] = []
    aux_seqs: list[str] = []
    pair_tuples: list[tuple[str, str, str, bool | None]] = []
    for pep, mhc, _ in flat_pairs:
        pep_seqs.append(pep)
        if model.groove_surface_encoder is None:
            aux_seqs.extend((mhc.groove1, mhc.groove2))
        pair_tuples.append((pep, mhc.groove1, mhc.groove2, mhc.grooves_on_same_chain))
    if preencoded is not None:
        enc_pooled, enc_states = preencoded
    else:
        enc_pooled, enc_states = model._encode_all(pep_seqs, aux_seqs=aux_seqs)
    q0 = model._encode_binding_pairs(pair_tuples, enc_pooled, enc_states)
    kd, _ = model.canonical_kd_from_q0(q0)

    temp = max(float(temperature), 1e-4)
    by_cls: dict[str, list[torch.Tensor]] = {"I": [], "II": []}
    for cls_k, s0, s1 in spans:
        if s1 - s0 < 2:
            continue
        gap = kd[s0 + 1 : s1] - kd[s0]
        loss_g = (temp * F.softplus((float(margin) - gap) / temp)).mean()
        by_cls.setdefault(cls_k, []).append(loss_g)

    cls_means: list[torch.Tensor] = []
    met: dict[str, Any] = {}
    for cls_k in ("I", "II"):
        if by_cls[cls_k]:
            cm = torch.stack(by_cls[cls_k]).mean()
            cls_means.append(cm)
            met[f"allele_swap_groups_{cls_k}"] = float(len(by_cls[cls_k]))
            met[f"loss_allele_swap_{cls_k}"] = cm.detach()
    if not cls_means:
        return None, {}
    loss = torch.stack(cls_means).mean()
    met["loss_allele_swap"] = loss.detach()
    return loss, _finalize_aux_metrics(met, defer_metric_sync=defer_metric_sync)


def compute_v8_nested_consistency_loss(
    model: PrestoV8,
    sister_pairs: Sequence[tuple[Observation, Observation]],
    *,
    kd_weight: float = 1.0,
    register_kl_weight: float = 1.0,
    preencoded: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]] | None = None,
    defer_metric_sync: bool = False,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Asymmetric stop-grad nested-set ``Kd`` + shifted-register KL consistency.

    Stopping gradient on the shorter (more core-localized) sister prevents Siamese collapse
    while transferring both binding affinity (``kd_long -> kd_short.detach()``) AND the exact
    shifted binding-register posterior (``KL(p_short_shifted.detach() || p_long)``) whenever
    ``short_pep`` occurs as a contiguous substring inside ``long_pep``.
    """
    if not sister_pairs:
        return None, {}
    pep_seqs: list[str] = []
    aux_seqs: list[str] = []
    pair_tuples: list[tuple[str, str, str, bool | None]] = []
    deltas: list[int] = []
    for obs_a, obs_b in sister_pairs:
        if not obs_a.mhc or not obs_b.mhc:
            continue
        short_obs, long_obs = (
            (obs_a, obs_b) if len(obs_a.peptide) <= len(obs_b.peptide) else (obs_b, obs_a)
        )
        ms, ml = short_obs.mhc[0], long_obs.mhc[0]
        pep_seqs.extend((short_obs.peptide, long_obs.peptide))
        if model.groove_surface_encoder is None:
            aux_seqs.extend((ms.groove1, ms.groove2, ml.groove1, ml.groove2))
        pair_tuples.append((short_obs.peptide, ms.groove1, ms.groove2, ms.grooves_on_same_chain))
        pair_tuples.append((long_obs.peptide, ml.groove1, ml.groove2, ml.grooves_on_same_chain))
        deltas.append(long_obs.peptide.find(short_obs.peptide))
    if not pair_tuples:
        return None, {}
    if preencoded is not None:
        enc_pooled, enc_states = preencoded
    else:
        enc_pooled, enc_states = model._encode_all(pep_seqs, aux_seqs=aux_seqs)
    q0 = model._encode_binding_pairs(pair_tuples, enc_pooled, enc_states)
    kd, _ = model.canonical_kd_from_q0(q0)
    dev, dt = kd.device, kd.dtype

    parts: list[torch.Tensor] = []
    met: dict[str, Any] = {}
    if float(kd_weight) > 0.0:
        kd_short = kd[0::2].detach()
        kd_long = kd[1::2]
        kd_loss = F.smooth_l1_loss(kd_long, kd_short, beta=0.25)
        parts.append(float(kd_weight) * kd_loss)
        met["loss_nested_kd"] = kd_loss.detach()

    ri = q0.get("reg_info")
    if float(register_kl_weight) > 0.0 and isinstance(ri, dict):
        role_m = ri.get("role_marginals")
        if isinstance(role_m, torch.Tensor) and role_m.ndim == 3 and role_m.size(2) >= 2:
            # Zero-sync 100% GPU-resident shift-KL directly on dense P1 marginals (G3/G4)!
            p1_all = role_m[:, :, 1].float().clamp_min(1e-8)  # (2M, max_L)
            max_l = int(p1_all.size(1))
            lens_t = torch.tensor([len(p[0]) for p in pair_tuples], dtype=torch.long, device=dev)
            n_starts_all = (lens_t - lens_t.clamp(max=9) + 1).clamp(min=1, max=max(1, max_l))
            pos_g = torch.arange(max_l, dtype=torch.long, device=dev).unsqueeze(0)
            valid_all = (pos_g < n_starts_all.unsqueeze(1)).float()
            p1_norm = p1_all * valid_all
            p1_norm = p1_norm / p1_norm.sum(dim=1, keepdim=True).clamp_min(1e-8)
            log_p1 = p1_norm.clamp_min(1e-8).log()

            p_short = p1_norm[0::2].detach()  # (M, max_L)
            log_p_long = log_p1[1::2]  # (M, max_L)
            n_st_s = n_starts_all[0::2]  # (M,)
            n_st_l = n_starts_all[1::2]  # (M,)
            deltas_t = torch.tensor(deltas, dtype=torch.long, device=dev)  # (M,)
            shifted = pos_g + deltas_t.unsqueeze(1)  # (M, max_L)
            overlap = (
                (deltas_t >= 0).unsqueeze(1)
                & (pos_g < n_st_s.unsqueeze(1))
                & (shifted >= 0)
                & (shifted < n_st_l.unsqueeze(1))
            )
            ov_f = overlap.float()
            p_s_ov = p_short * ov_f
            mass_s = p_s_ov.sum(dim=1)  # (M,)
            valid_m = (mass_s >= 0.25).float()
            q_s = p_s_ov / mass_s.clamp_min(1e-6).unsqueeze(1)
            gathered_log_l = log_p_long.gather(1, shifted.clamp(0, max_l - 1))
            kl_vec = (
                (q_s * (q_s.clamp_min(1e-8).log() - gathered_log_l) * ov_f)
                .sum(dim=1)
                .clamp_min(0.0)
            )
            n_valid = valid_m.sum()
            reg_kl_loss: torch.Tensor = ((kl_vec * valid_m).sum() / n_valid.clamp_min(1.0)).to(
                dtype=dt
            )
            parts.append(reg_kl_loss * float(register_kl_weight))
            met["loss_nested_reg_kl"] = reg_kl_loss.detach()
            met["nested_reg_kl_pairs"] = n_valid.detach()
        else:
            cand_probs: torch.Tensor = ri["cand_probs"]
            cand_log_probs: torch.Tensor = ri["cand_log_probs"]
            rp_l = ri["cand_pair_ids"].detach().cpu().tolist()
            rs_l = ri["cand_starts"].detach().cpu().tolist()
            rl_l = ri["cand_lens"].detach().cpu().tolist()
            by_pair: dict[int, list[tuple[int, int, int]]] = {}
            exact_idx: dict[tuple[int, int, int], int] = {}
            for ci, (pi_v, st_v, ln_v) in enumerate(zip(rp_l, rs_l, rl_l, strict=True)):
                by_pair.setdefault(int(pi_v), []).append((int(st_v), int(ln_v), ci))
                exact_idx[(int(pi_v), int(st_v), int(ln_v))] = ci

            kl_terms: list[torch.Tensor] = []
            kl_masks: list[torch.Tensor] = []
            for j, delta in enumerate(deltas):
                if delta < 0:
                    continue
                s_pi = 2 * j
                l_pi = 2 * j + 1
                s_cis: list[int] = []
                l_cis: list[int] = []
                for st_s, ln_s, ci_s in by_pair.get(s_pi, ()):
                    ci_l = exact_idx.get((l_pi, st_s + delta, ln_s))
                    if ci_l is not None:
                        s_cis.append(ci_s)
                        l_cis.append(ci_l)
                if not s_cis:
                    continue
                p_s = cand_probs.index_select(
                    0, torch.tensor(s_cis, dtype=torch.long, device=dev)
                ).detach()
                mass_s = p_s.sum()
                valid_m = (mass_s >= 0.25).to(dtype=torch.float32)
                q_s = p_s / mass_s.clamp_min(1e-6)
                log_p_l = cand_log_probs.index_select(
                    0, torch.tensor(l_cis, dtype=torch.long, device=dev)
                )
                kl_j = (q_s * (q_s.clamp_min(1e-8).log() - log_p_l)).sum().clamp_min(0.0)
                kl_terms.append(kl_j * valid_m)
                kl_masks.append(valid_m)
            if kl_terms:
                n_valid = torch.stack(kl_masks).sum()
                reg_kl_loss = (torch.stack(kl_terms).sum() / n_valid.clamp_min(1.0)).to(dtype=dt)
                parts.append(float(register_kl_weight) * reg_kl_loss)
                met["loss_nested_reg_kl"] = reg_kl_loss.detach()
                met["nested_reg_kl_pairs"] = n_valid.detach()

    if not parts:
        return None, {}
    loss = torch.stack(parts).sum()
    met["loss_nested_consistency"] = loss.detach()
    return loss, _finalize_aux_metrics(met, defer_metric_sync=defer_metric_sync)


def compute_v8_quant_allele_diff_loss(
    model: PrestoV8,
    quant_allele_diff_pairs: Sequence[tuple[Observation, Observation]],
    *,
    huber_beta: float = 0.5,
    rank_weight: float = 0.30,
    rank_margin: float = 0.25,
    preencoded: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]] | None = None,
    defer_metric_sync: bool = False,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Direct cross-allele quantitative Δlog10(Kd) supervision on shared peptides.

    Cancels peptide baseline and assay intercept identically to 0 while supervising canonical
    ``q0["log10_kd"]`` directly (blocking ``aff_assay_offset(z_mhc)`` shortcutting!) so 100% of
    the gradient flows into polymorphic peptide-pocket interactions (e.g. β57/β71/β86).
    """
    if not quant_allele_diff_pairs:
        return None, {}
    pep_seqs: list[str] = []
    aux_seqs: list[str] = []
    pair_tuples: list[tuple[str, str, str, bool | None]] = []
    target_diffs: list[float] = []
    cls_tags: list[str] = []
    for obs_a, obs_b in quant_allele_diff_pairs:
        if not obs_a.mhc or not obs_b.mhc or obs_a.value is None or obs_b.value is None:
            continue
        ma, mb = obs_a.mhc[0], obs_b.mhc[0]
        ya = observation_target(obs_a)
        yb = observation_target(obs_b)
        if not (math.isfinite(ya) and math.isfinite(yb)):
            continue
        pep_seqs.extend((obs_a.peptide, obs_b.peptide))
        if model.groove_surface_encoder is None:
            aux_seqs.extend((ma.groove1, ma.groove2, mb.groove1, mb.groove2))
        pair_tuples.append((obs_a.peptide, ma.groove1, ma.groove2, ma.grooves_on_same_chain))
        pair_tuples.append((obs_b.peptide, mb.groove1, mb.groove2, mb.grooves_on_same_chain))
        target_diffs.append(float(ya - yb))
        cls_tags.append("II" if _row_is_class_ii(obs_a) else "I")
    if not pair_tuples:
        return None, {}

    if preencoded is not None:
        enc_pooled, enc_states = preencoded
    else:
        enc_pooled, enc_states = model._encode_all(pep_seqs, aux_seqs=aux_seqs)
    q0 = model._encode_binding_pairs(pair_tuples, enc_pooled, enc_states)
    kd, _ = model.canonical_kd_from_q0(q0)
    dev, dt = kd.device, kd.dtype

    d_pred = (kd[0::2] - kd[1::2]).float()
    d_tgt = torch.tensor(target_diffs, device=dev, dtype=torch.float32)
    huber_v = F.smooth_l1_loss(d_pred, d_tgt, reduction="none", beta=float(huber_beta))
    rank_v = F.softplus(float(rank_margin) - torch.sign(d_tgt) * d_pred)
    per_pair = huber_v + float(rank_weight) * rank_v

    cls_losses: list[torch.Tensor] = []
    met: dict[str, Any] = {"quant_allele_diff_pairs": float(len(target_diffs))}
    for ck in ("I", "II"):
        idxs = [i for i, t in enumerate(cls_tags) if t == ck]
        if not idxs:
            continue
        ii = torch.tensor(idxs, dtype=torch.long, device=dev)
        cl = per_pair.index_select(0, ii).mean()
        cls_losses.append(cl)
        dp_c = d_pred.index_select(0, ii).detach()
        dt_c = d_tgt.index_select(0, ii)
        met[f"loss_quant_allele_diff_{ck}"] = cl.detach()
        met[f"quant_allele_diff_sign_acc_{ck}"] = ((dp_c * dt_c) > 0.0).float().mean()
        met[f"quant_allele_diff_mae_{ck}"] = (dp_c - dt_c).abs().mean()
    if not cls_losses:
        return None, {}
    loss = torch.stack(cls_losses).mean().to(dtype=dt)
    met["loss_quant_allele_diff"] = loss.detach()
    return loss, _finalize_aux_metrics(met, defer_metric_sync=defer_metric_sync)


def _compute_v8_fused_binding_contrasts(
    model: PrestoV8,
    *,
    quant_allele_diff_pairs: Sequence[tuple[Observation, Observation]] = (),
    quant_allele_diff_weight: float = 0.0,
    quant_allele_diff_beta: float = 0.5,
    quant_allele_diff_rank_weight: float = 0.30,
    nested_sister_pairs: Sequence[tuple[Observation, Observation]] = (),
    nested_consistency_weight: float = 0.0,
    nested_kd_weight: float = 1.0,
    nested_register_kl_weight: float = 1.0,
    allele_swap_groups: Sequence[AlleleSwapGroup] = (),
    allele_swap_weight: float = 0.0,
    allele_swap_temperature: float = 0.50,
    allele_swap_margin: float = 1.5,
    defer_metric_sync: bool = True,
) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
    """Fuse QAD, nested-set consistency, and allele-swap into ONE collated binding pass.

    Deduplicates every ``(peptide, groove1, groove2, same_chain)`` across all three contrast
    objectives, pre-collates sequence buckets & LRU-cached IMGT groove alignments, runs ONE
    ``_encode_all_collated`` + ONE ``_encode_binding_pairs`` + ONE ``canonical_kd_from_q0``,
    and computes exact-parity losses for each active objective.
    """
    from ..data.tensor_batch import collate_binding_pairs_only

    pair_to_uid: dict[tuple[str, str, str, bool | None], int] = {}
    unique_pairs: list[tuple[str, str, str, bool | None]] = []

    def _add_pair(pk: tuple[str, str, str, bool | None]) -> int:
        uid = pair_to_uid.get(pk)
        if uid is None:
            uid = len(unique_pairs)
            pair_to_uid[pk] = uid
            unique_pairs.append(pk)
        return uid

    # 1. Collect QAD pairs
    qad_uids: list[int] = []
    qad_target_diffs: list[float] = []
    qad_cls_tags: list[str] = []
    if quant_allele_diff_pairs and quant_allele_diff_weight > 0.0:
        for obs_a, obs_b in quant_allele_diff_pairs:
            if not obs_a.mhc or not obs_b.mhc or obs_a.value is None or obs_b.value is None:
                continue
            ya = observation_target(obs_a)
            yb = observation_target(obs_b)
            if not (math.isfinite(ya) and math.isfinite(yb)):
                continue
            ma, mb = obs_a.mhc[0], obs_b.mhc[0]
            qad_uids.append(
                _add_pair((obs_a.peptide, ma.groove1, ma.groove2, ma.grooves_on_same_chain))
            )
            qad_uids.append(
                _add_pair((obs_b.peptide, mb.groove1, mb.groove2, mb.grooves_on_same_chain))
            )
            qad_target_diffs.append(float(ya - yb))
            qad_cls_tags.append("II" if _row_is_class_ii(obs_a) else "I")

    # 2. Collect nested-set sister pairs
    nest_uids: list[int] = []
    nest_pep_lens: list[int] = []
    nest_deltas: list[int] = []
    if nested_sister_pairs and nested_consistency_weight > 0.0:
        for obs_a, obs_b in nested_sister_pairs:
            if not obs_a.mhc or not obs_b.mhc:
                continue
            short_obs, long_obs = (
                (obs_a, obs_b) if len(obs_a.peptide) <= len(obs_b.peptide) else (obs_b, obs_a)
            )
            ms, ml = short_obs.mhc[0], long_obs.mhc[0]
            nest_uids.append(
                _add_pair((short_obs.peptide, ms.groove1, ms.groove2, ms.grooves_on_same_chain))
            )
            nest_uids.append(
                _add_pair((long_obs.peptide, ml.groove1, ml.groove2, ml.grooves_on_same_chain))
            )
            nest_pep_lens.extend((len(short_obs.peptide), len(long_obs.peptide)))
            nest_deltas.append(long_obs.peptide.find(short_obs.peptide))

    # 3. Collect allele-swap pairs
    aswap_uids: list[int] = []
    aswap_spans: list[tuple[str, int, int]] = []
    if allele_swap_groups and allele_swap_weight > 0.0:
        flat_pairs, spans = flatten_allele_swap_pairs(allele_swap_groups)
        if flat_pairs:
            for pep, mhc, _ in flat_pairs:
                aswap_uids.append(
                    _add_pair((pep, mhc.groove1, mhc.groove2, mhc.grooves_on_same_chain))
                )
            aswap_spans = list(spans)

    if not unique_pairs:
        return [], []

    dev = next(model.parameters()).device
    seq_bkt_cpu, bind_cpu = collate_binding_pairs_only(unique_pairs, model, pin_memory=False)
    seq_bkt = seq_bkt_cpu.to(dev, non_blocking=True)
    bind_dev = bind_cpu.to(dev, non_blocking=True)
    enc_pooled, enc_states = model._encode_all_collated(seq_bkt)
    q0 = model._encode_binding_pairs(
        unique_pairs, enc_pooled, enc_states, collated_binding=bind_dev
    )
    kd_u, _ = model.canonical_kd_from_q0(q0)
    dt = kd_u.dtype

    weighted_losses: list[torch.Tensor] = []
    metrics_list: list[dict[str, Any]] = []

    # Score QAD
    if qad_uids:
        kd_q = kd_u.index_select(0, torch.tensor(qad_uids, dtype=torch.long, device=dev))
        d_pred = (kd_q[0::2] - kd_q[1::2]).float()
        d_tgt = torch.tensor(qad_target_diffs, device=dev, dtype=torch.float32)
        huber_v = F.smooth_l1_loss(
            d_pred, d_tgt, reduction="none", beta=float(quant_allele_diff_beta)
        )
        rank_v = F.softplus(0.25 - torch.sign(d_tgt) * d_pred)
        per_pair = huber_v + float(quant_allele_diff_rank_weight) * rank_v
        cls_losses: list[torch.Tensor] = []
        met_q: dict[str, Any] = {"quant_allele_diff_pairs": float(len(qad_target_diffs))}
        for ck in ("I", "II"):
            idxs = [i for i, t in enumerate(qad_cls_tags) if t == ck]
            if not idxs:
                continue
            ii = torch.tensor(idxs, dtype=torch.long, device=dev)
            cl = per_pair.index_select(0, ii).mean()
            cls_losses.append(cl)
            dp_c = d_pred.index_select(0, ii).detach()
            dt_c = d_tgt.index_select(0, ii)
            met_q[f"loss_quant_allele_diff_{ck}"] = cl.detach()
            met_q[f"quant_allele_diff_sign_acc_{ck}"] = ((dp_c * dt_c) > 0.0).float().mean()
            met_q[f"quant_allele_diff_mae_{ck}"] = (dp_c - dt_c).abs().mean()
        if cls_losses:
            qdl = torch.stack(cls_losses).mean().to(dtype=dt)
            met_q["loss_quant_allele_diff"] = qdl.detach()
            weighted_losses.append((float(quant_allele_diff_weight) * qdl).float())
            metrics_list.append(_finalize_aux_metrics(met_q, defer_metric_sync=defer_metric_sync))

    # Score nested-set consistency
    if nest_uids:
        nest_idx_t = torch.tensor(nest_uids, dtype=torch.long, device=dev)
        kd_n = kd_u.index_select(0, nest_idx_t)
        parts_n: list[torch.Tensor] = []
        met_n: dict[str, Any] = {}
        if float(nested_kd_weight) > 0.0:
            kd_short = kd_n[0::2].detach()
            kd_long = kd_n[1::2]
            kd_loss = F.smooth_l1_loss(kd_long, kd_short, beta=0.25)
            parts_n.append(float(nested_kd_weight) * kd_loss)
            met_n["loss_nested_kd"] = kd_loss.detach()
        ri = q0.get("reg_info")
        if float(nested_register_kl_weight) > 0.0 and isinstance(ri, dict):
            role_m = ri.get("role_marginals")
            if isinstance(role_m, torch.Tensor) and role_m.ndim == 3 and role_m.size(2) >= 2:
                p1_all = role_m.index_select(0, nest_idx_t)[:, :, 1].float().clamp_min(1e-8)
                max_l = int(p1_all.size(1))
                lens_t = torch.tensor(nest_pep_lens, dtype=torch.long, device=dev)
                n_starts_all = (lens_t - lens_t.clamp(max=9) + 1).clamp(min=1, max=max(1, max_l))
                pos_g = torch.arange(max_l, dtype=torch.long, device=dev).unsqueeze(0)
                valid_all = (pos_g < n_starts_all.unsqueeze(1)).float()
                p1_norm = p1_all * valid_all
                p1_norm = p1_norm / p1_norm.sum(dim=1, keepdim=True).clamp_min(1e-8)
                log_p1 = p1_norm.clamp_min(1e-8).log()

                p_short = p1_norm[0::2].detach()
                log_p_long = log_p1[1::2]
                n_st_s = n_starts_all[0::2]
                n_st_l = n_starts_all[1::2]
                deltas_t = torch.tensor(nest_deltas, dtype=torch.long, device=dev)
                shifted = pos_g + deltas_t.unsqueeze(1)
                overlap = (
                    (deltas_t >= 0).unsqueeze(1)
                    & (pos_g < n_st_s.unsqueeze(1))
                    & (shifted >= 0)
                    & (shifted < n_st_l.unsqueeze(1))
                )
                ov_f = overlap.float()
                p_s_ov = p_short * ov_f
                mass_s = p_s_ov.sum(dim=1)
                valid_m = (mass_s >= 0.25).float()
                q_s = p_s_ov / mass_s.clamp_min(1e-6).unsqueeze(1)
                gathered_log_l = log_p_long.gather(1, shifted.clamp(0, max_l - 1))
                kl_vec = (
                    (q_s * (q_s.clamp_min(1e-8).log() - gathered_log_l) * ov_f)
                    .sum(dim=1)
                    .clamp_min(0.0)
                )
                n_valid = valid_m.sum()
                reg_kl_loss = ((kl_vec * valid_m).sum() / n_valid.clamp_min(1.0)).to(dtype=dt)
                parts_n.append(reg_kl_loss * float(nested_register_kl_weight))
                met_n["loss_nested_reg_kl"] = reg_kl_loss.detach()
                met_n["nested_reg_kl_pairs"] = n_valid.detach()
            else:
                cand_probs: torch.Tensor = ri["cand_probs"]
                cand_log_probs: torch.Tensor = ri["cand_log_probs"]
                c_pi_t = ri["cand_pair_ids"]
                target_pis_t = torch.tensor(sorted(set(nest_uids)), dtype=torch.long, device=dev)
                sel_ci_t = torch.nonzero(torch.isin(c_pi_t, target_pis_t), as_tuple=False).squeeze(
                    -1
                )
                by_pair: dict[int, list[tuple[int, int, int]]] = {}
                exact_idx: dict[tuple[int, int, int], int] = {}
                if sel_ci_t.numel() > 0:
                    ri_meta = (
                        torch.stack(
                            [
                                sel_ci_t,
                                c_pi_t.index_select(0, sel_ci_t),
                                ri["cand_starts"].index_select(0, sel_ci_t),
                                ri["cand_lens"].index_select(0, sel_ci_t),
                            ],
                            dim=1,
                        )
                        .detach()
                        .cpu()
                        .tolist()
                    )
                    for ci, pi_v, st_v, ln_v in ri_meta:
                        by_pair.setdefault(int(pi_v), []).append((int(st_v), int(ln_v), int(ci)))
                        exact_idx[(int(pi_v), int(st_v), int(ln_v))] = int(ci)

                kl_terms: list[torch.Tensor] = []
                kl_masks: list[torch.Tensor] = []
                for j, delta in enumerate(nest_deltas):
                    if delta < 0:
                        continue
                    s_pi = nest_uids[2 * j]
                    l_pi = nest_uids[2 * j + 1]
                    s_cis: list[int] = []
                    l_cis: list[int] = []
                    for st_s, ln_s, ci_s in by_pair.get(s_pi, ()):
                        ci_l = exact_idx.get((l_pi, st_s + delta, ln_s))
                        if ci_l is not None:
                            s_cis.append(ci_s)
                            l_cis.append(ci_l)
                    if not s_cis:
                        continue
                    p_s = cand_probs.index_select(
                        0, torch.tensor(s_cis, dtype=torch.long, device=dev)
                    ).detach()
                    mass_s = p_s.sum()
                    valid_m = (mass_s >= 0.25).to(dtype=torch.float32)
                    q_s = p_s / mass_s.clamp_min(1e-6)
                    log_p_l = cand_log_probs.index_select(
                        0, torch.tensor(l_cis, dtype=torch.long, device=dev)
                    )
                    kl_j = (q_s * (q_s.clamp_min(1e-8).log() - log_p_l)).sum().clamp_min(0.0)
                    kl_terms.append(kl_j * valid_m)
                    kl_masks.append(valid_m)
                if kl_terms:
                    n_valid = torch.stack(kl_masks).sum()
                    reg_kl_loss = (torch.stack(kl_terms).sum() / n_valid.clamp_min(1.0)).to(
                        dtype=dt
                    )
                    parts_n.append(float(nested_register_kl_weight) * reg_kl_loss)
                    met_n["loss_nested_reg_kl"] = reg_kl_loss.detach()
                    met_n["nested_reg_kl_pairs"] = n_valid.detach()
        if parts_n:
            nl = torch.stack(parts_n).sum()
            met_n["loss_nested_consistency"] = nl.detach()
            weighted_losses.append((float(nested_consistency_weight) * nl).float())
            metrics_list.append(_finalize_aux_metrics(met_n, defer_metric_sync=defer_metric_sync))

    # Score allele-swap
    if aswap_uids:
        kd_a = kd_u.index_select(0, torch.tensor(aswap_uids, dtype=torch.long, device=dev))
        temp = max(float(allele_swap_temperature), 1e-4)
        by_cls: dict[str, list[torch.Tensor]] = {"I": [], "II": []}
        for cls_k, s0, s1 in aswap_spans:
            if s1 - s0 < 2:
                continue
            gap = kd_a[s0 + 1 : s1] - kd_a[s0]
            loss_g = (temp * F.softplus((float(allele_swap_margin) - gap) / temp)).mean()
            by_cls.setdefault(cls_k, []).append(loss_g)
        cls_means: list[torch.Tensor] = []
        met_a: dict[str, Any] = {}
        for cls_k in ("I", "II"):
            if by_cls[cls_k]:
                cm = torch.stack(by_cls[cls_k]).mean()
                cls_means.append(cm)
                met_a[f"allele_swap_groups_{cls_k}"] = float(len(by_cls[cls_k]))
                met_a[f"loss_allele_swap_{cls_k}"] = cm.detach()
        if cls_means:
            al = torch.stack(cls_means).mean()
            met_a["loss_allele_swap"] = al.detach()
            weighted_losses.append((float(allele_swap_weight) * al).float())
            metrics_list.append(_finalize_aux_metrics(met_a, defer_metric_sync=defer_metric_sync))

    return weighted_losses, metrics_list


def _prepare_coreceptor_swap_rows(
    rows: Sequence[Observation], *, max_rows: int = 32
) -> list[Observation]:
    swapped: list[Observation] = []
    for row in rows:
        if row.endpoint not in ("tcell_response", "tcr_binding", "tcr_response"):
            continue
        if not row.mhc or row.value is None or float(row.value) <= 0.5:
            continue
        prov = row.provenance or {}
        if prov.get("synthetic") or prov.get("synthetic_negative"):
            continue
        eff_cr = row.context.coreceptor_override or row.context.coreceptor
        if eff_cr not in ("CD8", "CD4"):
            continue
        opp = "CD4" if eff_cr == "CD8" else "CD8"
        swapped.append(replace(row, context=replace(row.context, coreceptor_override=opp)))
    if len(swapped) > max_rows:
        step = max(1, len(swapped) // max_rows)
        swapped = swapped[::step][:max_rows]
    return swapped


def _score_coreceptor_swap_from_batch(
    b: Mapping[str, Any],
    n_swapped: int,
    *,
    offset: int = 0,
    defer_metric_sync: bool = False,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    if n_swapped <= 0:
        return None, {}
    mu = b["primary_mu"][int(offset) : int(offset) + int(n_swapped)]
    zeros = torch.zeros_like(mu)
    loss = F.binary_cross_entropy_with_logits(mu, zeros)
    return loss, _finalize_aux_metrics(
        {
            "loss_coreceptor_swap": loss.detach(),
            "coreceptor_swap_n": float(n_swapped),
        },
        defer_metric_sync=defer_metric_sync,
    )


def compute_v8_coreceptor_swap_loss(
    model: PrestoV8,
    rows: Sequence[Observation],
    *,
    max_rows: int = 32,
    defer_metric_sync: bool = False,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Counterfactual CD8 <-> CD4 coreceptor-swap negative loss on known-coreceptor positives.

    NEVER treats missing/``unknown`` coreceptor as a negative! Only flips ``CD8 <-> CD4`` on
    real positive T-cell / TCR rows whose actual coreceptor is known, enforcing that a mismatched
    coreceptor cannot dock productively on the wrong MHC class.
    """
    swapped = _prepare_coreceptor_swap_rows(rows, max_rows=max_rows)
    if not swapped:
        return None, {}
    b = model.forward_batch(swapped, compute_receptors=False)
    return _score_coreceptor_swap_from_batch(
        b, len(swapped), offset=0, defer_metric_sync=defer_metric_sync
    )


def _select_tcr_infonce_inputs_with_indices(
    model: PrestoV8,
    rows: Sequence[Observation],
    *,
    max_pairs: int = 32,
) -> tuple[list[Observation], list[int], list[str], list[str], dict[str, ReceptorInput]]:
    selected: list[Observation] = []
    selected_indices: list[int] = []
    seen_exact: set[tuple[str, str, str, str, str]] = set()
    for row_idx, row in enumerate(rows):
        if row.endpoint not in ("tcell_response", "tcr_binding", "tcr_response"):
            continue
        if not row.mhc or not (row.tcr_a or row.tcr_b):
            continue
        if row.value is None or float(row.value) <= 0.5:
            continue
        prov = row.provenance or {}
        if prov.get("synthetic") or prov.get("synthetic_negative"):
            continue
        m0 = row.mhc[0]
        ek = (row.peptide, m0.groove1, m0.groove2, row.tcr_a, row.tcr_b)
        if ek in seen_exact:
            continue
        seen_exact.add(ek)
        selected.append(row)
        selected_indices.append(row_idx)
        if len(selected) >= max_pairs:
            break

    if len(selected) < 2:
        return [], [], [], [], {}
    pmhc_keys = [(r.peptide, r.mhc[0].groove1, r.mhc[0].groove2) for r in selected]
    tcr_keys = [(r.tcr_a, r.tcr_b) for r in selected]
    if len(set(pmhc_keys)) < 2 or len(set(tcr_keys)) < 2:
        return [], [], [], [], {}

    seq_bag: list[str] = []
    aux_bag: list[str] = []
    resolved_recs: dict[str, ReceptorInput] = {}
    for row in selected:
        m0 = row.mhc[0]
        seq_bag.append(row.peptide)
        if model.groove_surface_encoder is None:
            aux_bag.extend((m0.groove1, m0.groove2))
        if m0.stalk1:
            aux_bag.append(m0.stalk1)
        if m0.stalk2:
            aux_bag.append(m0.stalk2)
        if row.tcr_a:
            seq_bag.append(row.tcr_a)
        if row.tcr_b:
            seq_bag.append(row.tcr_b)
        eff_cr = row.context.coreceptor_override or row.context.coreceptor
        aliases = (
            ("CD8", "CD4") if eff_cr == "both" else ((eff_cr,) if eff_cr in ("CD8", "CD4") else ())
        )
        sp = resolve_row_immune_species(row)
        for al in aliases:
            try:
                rr = resolve_receptor(al, species=sp)
            except (KeyError, ValueError):
                rr = resolve_receptor(al)
            if rr.name not in resolved_recs:
                resolved_recs[rr.name] = rr
                if rr.chain1:
                    aux_bag.append(rr.chain1)
                if rr.chain2:
                    aux_bag.append(rr.chain2)
    return selected, selected_indices, seq_bag, aux_bag, resolved_recs


def _select_tcr_infonce_inputs(
    model: PrestoV8,
    rows: Sequence[Observation],
    *,
    max_pairs: int = 32,
) -> tuple[list[Observation], list[str], list[str], dict[str, ReceptorInput]]:
    selected, _indices, seq_bag, aux_bag, resolved_recs = _select_tcr_infonce_inputs_with_indices(
        model, rows, max_pairs=max_pairs
    )
    return selected, seq_bag, aux_bag, resolved_recs


def compute_v8_tcr_infonce_loss(
    model: PrestoV8,
    rows: Sequence[Observation],
    *,
    temperature: float = 0.25,
    max_pairs: int = 32,
    preencoded: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]] | None = None,
    precomputed_main_out: Mapping[str, Any] | None = None,
    defer_metric_sync: bool = False,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Frequency-balanced symmetric CLIP/InfoNCE contrast over real paired ``(pMHC, TCR)`` rows.

    NEVER fabricates fake TCR negatives for rows without a TCR! Uses only real positive paired
    ``(pMHC_i, TCR_i)`` observations in the batch (across ``tcell_response``, ``tcr_binding``,
    and ``tcr_response``) so every TCR and every pMHC appears symmetrically as positive and
    negative (preventing VDJdb frequency-shortcutting).
    """
    selected, selected_indices, seq_bag, aux_bag, resolved_recs = (
        _select_tcr_infonce_inputs_with_indices(model, rows, max_pairs=max_pairs)
    )
    if not selected:
        return None, {}
    pmhc_keys = [(r.peptide, r.mhc[0].groove1, r.mhc[0].groove2) for r in selected]
    tcr_keys = [(r.tcr_a, r.tcr_b) for r in selected]

    can_reuse_main = False
    enc_pooled: Any = None
    enc_states: Any = None
    if precomputed_main_out is not None and isinstance(precomputed_main_out.get("q0"), Mapping):
        aux_c = precomputed_main_out.get("_aux_cache")
        cand_es = (
            aux_c.get("enc_states")
            if isinstance(aux_c, Mapping)
            else precomputed_main_out.get("enc_states")
        )
        if cand_es is not None and precomputed_main_out.get("enc_pooled") is not None:
            enc_pooled = precomputed_main_out["enc_pooled"]
            enc_states = cand_es
            can_reuse_main = True

    if can_reuse_main and precomputed_main_out is not None:
        q0_main = precomputed_main_out["q0"]
        cand_pair_ids = precomputed_main_out["cand_pair_ids"]
        cand_mhc4d_ids = precomputed_main_out["cand_mhc4d_ids"]
        row_cand_spans = precomputed_main_out["row_cand_spans"]
        z_bind_all: torch.Tensor = q0_main["z_bind"]
        dev, dt = z_bind_all.device, z_bind_all.dtype
        pi_t = torch.tensor(
            [cand_pair_ids[row_cand_spans[ri][0]] for ri in selected_indices],
            dtype=torch.long,
            device=dev,
        )
        mi_t = torch.tensor(
            [cand_mhc4d_ids[row_cand_spans[ri][0]] for ri in selected_indices],
            dtype=torch.long,
            device=dev,
        )
        z_bind = z_bind_all.index_select(0, pi_t)
        m_n, d = z_bind.shape
        zb_in = z_bind.detach() if model.config.detach_q5_upstream else z_bind
        if model.config.recog_peptide_tcr_surface:
            z_tp_u = q0_main.get("z_tcr_pep_surf")
            if isinstance(z_tp_u, torch.Tensor):
                zb_in = zb_in + z_tp_u.index_select(0, pi_t)
            elif isinstance(q0_main.get("pos_w"), torch.Tensor):
                tcr_w_src = (
                    q0_main["tcr_surface_w"]
                    if isinstance(q0_main.get("tcr_surface_w"), torch.Tensor)
                    else q0_main["pos_w"]
                )
                zb_in = zb_in + model._encode_recog_peptide_tcr_surface(
                    [r.peptide for r in selected],
                    tcr_w_src.index_select(0, pi_t),
                    device=dev,
                    dtype=dt,
                )
        z_mhc_q5_u = precomputed_main_out.get("z_mhc_q5_u")
        if isinstance(z_mhc_q5_u, torch.Tensor):
            zm_in = z_mhc_q5_u.index_select(0, mi_t)
        else:
            z_mhc_u = precomputed_main_out["z_mhc_u"].index_select(0, mi_t)
            zm_in = z_mhc_u.detach() if model.config.detach_q5_upstream else z_mhc_u
        rim_bank_u = precomputed_main_out.get("rim_bank_u")
        rim_pad_u = precomputed_main_out.get("rim_pad_u")
        rim_bank_m = (
            rim_bank_u.index_select(0, mi_t) if isinstance(rim_bank_u, torch.Tensor) else None
        )
        rim_pad_m = rim_pad_u.index_select(0, mi_t) if isinstance(rim_pad_u, torch.Tensor) else None
        row_cr_vecs = precomputed_main_out["row_cr_vecs"]
        z_cr = torch.stack([row_cr_vecs[ri] for ri in selected_indices], dim=0)
    else:
        if preencoded is not None:
            enc_pooled, enc_states = preencoded
        else:
            enc_pooled, enc_states = model._encode_all(seq_bag, aux_seqs=aux_bag)
        pair_tuples = [
            (r.peptide, r.mhc[0].groove1, r.mhc[0].groove2, r.mhc[0].grooves_on_same_chain)
            for r in selected
        ]
        q0 = model._encode_binding_pairs(pair_tuples, enc_pooled, enc_states)
        z_bind = q0["z_bind"]  # (M, d)
        dev, dt = z_bind.device, z_bind.dtype
        m_n, d = z_bind.shape

        tcr_surf_m: dict[str, torch.Tensor] | None = None
        if model.groove_surface_encoder is not None:
            tcr_surf_m = model.groove_surface_encoder(
                [(r.mhc[0].groove1, r.mhc[0].groove2, None) for r in selected],
                device=dev,
                dtype=dt,
                top_drop_p=0.0,
            )
            g1_u = tcr_surf_m["z_g1"]
            g2_u = tcr_surf_m["z_g2"]
        else:
            g1_u = torch.stack([enc_pooled[r.mhc[0].groove1] for r in selected], dim=0)
            g2_u = torch.stack([enc_pooled[r.mhc[0].groove2] for r in selected], dim=0)
        z_mhc = model.mhc_g_proj(torch.cat([g1_u, g2_u], dim=-1))
        zero_d = torch.zeros((d,), device=dev, dtype=dt)
        if any(r.mhc[0].stalk1 for r in selected):
            s1_u = torch.stack(
                [enc_pooled[r.mhc[0].stalk1] if r.mhc[0].stalk1 else zero_d for r in selected],
                dim=0,
            )
            hs1 = torch.tensor(
                [1.0 if r.mhc[0].stalk1 else 0.0 for r in selected], device=dev, dtype=dt
            ).unsqueeze(-1)
            z_mhc = z_mhc + hs1 * model.mhc_s1_proj(s1_u)
        if any(r.mhc[0].stalk2 for r in selected):
            s2_u = torch.stack(
                [enc_pooled[r.mhc[0].stalk2] if r.mhc[0].stalk2 else zero_d for r in selected],
                dim=0,
            )
            hs2 = torch.tensor(
                [1.0 if r.mhc[0].stalk2 else 0.0 for r in selected], device=dev, dtype=dt
            ).unsqueeze(-1)
            z_mhc = z_mhc + hs2 * model.mhc_s2_proj(s2_u)

        rec_vecs = {
            rn: model._encode_receptor_pair(
                enc_pooled[rr.chain1] if rr.chain1 else None,
                enc_pooled[rr.chain2] if rr.chain2 else None,
                device=dev,
                dtype=dt,
            )
            for rn, rr in resolved_recs.items()
        }
        z_cr = torch.stack(
            [
                model._resolve_row_coreceptor_vec(r, rec_vecs, device=dev, dtype=dt)
                for r in selected
            ],
            dim=0,
        )
        zb_in = z_bind.detach() if model.config.detach_q5_upstream else z_bind
        if model.config.recog_peptide_tcr_surface and isinstance(q0.get("pos_w"), torch.Tensor):
            tcr_w_in = (
                q0["tcr_surface_w"]
                if isinstance(q0.get("tcr_surface_w"), torch.Tensor)
                else q0["pos_w"]
            )
            zb_in = zb_in + model._encode_recog_peptide_tcr_surface(
                [r.peptide for r in selected],
                tcr_w_in,
                device=dev,
                dtype=dt,
            )
        zm_in = z_mhc.detach() if model.config.detach_q5_upstream else z_mhc
        rim_bank_m = None
        rim_pad_m = None
        if model.q5_rim_encoder is not None:
            if tcr_surf_m is not None and model.q5_rim_encoder.use_surface_states_only:
                rim_sum_m, rim_bank_m, rim_pad_m = model.q5_rim_encoder.encode_from_surface_tokens(
                    tcr_surf_m["g_rim"],
                    tcr_surf_m["rim_pad"],
                    detach_encoder=bool(model.config.detach_q5_upstream),
                )
            else:
                rim_sum_m, rim_bank_m, rim_pad_m = model.q5_rim_encoder.encode_mhc_rim(
                    [(r.mhc[0].groove1, r.mhc[0].groove2) for r in selected],
                    enc_states,
                    detach_encoder=bool(model.config.detach_q5_upstream),
                    device=dev,
                    dtype=dt,
                )
            zm_in = zm_in + rim_sum_m
    z_tcr_mat = model.tcr_attn.encode_pairwise(zb_in, tcr_keys, enc_pooled, enc_states)  # (M, M, d)

    zb_e = zb_in.unsqueeze(1).expand(m_n, m_n, d).reshape(m_n * m_n, d)
    zm_e = zm_in.unsqueeze(1).expand(m_n, m_n, d).reshape(m_n * m_n, d)
    zcr_e = z_cr.unsqueeze(1).expand(m_n, m_n, d).reshape(m_n * m_n, d)
    zt_e = z_tcr_mat.reshape(m_n * m_n, d)
    if model.q5_rim_encoder is not None and rim_bank_m is not None and rim_pad_m is not None:
        n_rim = rim_bank_m.size(1)
        rb_e = rim_bank_m.unsqueeze(1).expand(m_n, m_n, n_rim, d).reshape(m_n * m_n, n_rim, d)
        rp_e = rim_pad_m.unsqueeze(1).expand(m_n, m_n, n_rim).reshape(m_n * m_n, n_rim)
        zt_e = zt_e + model.q5_rim_encoder.attend_receptor(zt_e, rb_e, rp_e)
    z_rc = model.recog_interact(zb_e, zm_e, zcr_e, zt_e)
    e_tb = model.output_types.embed_canonical("tcr_binding", device=dev, dtype=dt)
    e_tr = model.output_types.embed_canonical("tcr_response", device=dev, dtype=dt)
    logits_tb, _ = model.readout(z_rc, e_tb.unsqueeze(0).expand(m_n * m_n, -1))
    logits_tr, _ = model.readout(z_rc, e_tr.unsqueeze(0).expand(m_n * m_n, -1))

    # Stratify InfoNCE by chain-completeness signature (paired vs beta-only vs alpha-only)
    # so the contrastive loss cannot shortcut on chain completeness, AND mask shared-chain
    # false negatives whenever pMHC matches or any present TCR alpha/beta sequence matches!
    chain_sigs = [(bool(r.tcr_a), bool(r.tcr_b)) for r in selected]
    fn_rows = [[False] * m_n for _ in range(m_n)]
    for i in range(m_n):
        ta_i, tb_i = tcr_keys[i]
        for j in range(m_n):
            if i == j:
                continue
            ta_j, tb_j = tcr_keys[j]
            same_sig = chain_sigs[i] == chain_sigs[j]
            shared_tcr = bool((ta_i and ta_i == ta_j) or (tb_i and tb_i == tb_j))
            if (not same_sig) or pmhc_keys[i] == pmhc_keys[j] or shared_tcr:
                fn_rows[i][j] = True
    valid_row_ids = [i for i in range(m_n) if sum(1 for j in range(m_n) if not fn_rows[i][j]) >= 2]
    valid_col_ids = [j for j in range(m_n) if sum(1 for i in range(m_n) if not fn_rows[i][j]) >= 2]
    if not valid_row_ids and not valid_col_ids:
        return None, {}
    fn_mask = torch.tensor(fn_rows, dtype=torch.bool, device=dev)
    tau = max(float(temperature), 0.05)
    vr_t = torch.tensor(valid_row_ids, dtype=torch.long, device=dev) if valid_row_ids else None
    vc_t = torch.tensor(valid_col_ids, dtype=torch.long, device=dev) if valid_col_ids else None
    parts: list[torch.Tensor] = []
    for logits_flat in (logits_tb, logits_tr):
        s_mat = logits_flat.view(m_n, m_n).float()
        s_masked = s_mat.masked_fill(fn_mask, -1e4) / tau
        if vr_t is not None:
            parts.append(F.cross_entropy(s_masked.index_select(0, vr_t), vr_t))
        if vc_t is not None:
            parts.append(F.cross_entropy(s_masked.T.index_select(0, vc_t), vc_t))
    if not parts:
        return None, {}
    loss = torch.stack(parts).mean().to(dtype=dt)
    n_single_chain = sum(1 for ha, hb in chain_sigs if not (ha and hb))
    return loss, _finalize_aux_metrics(
        {
            "loss_tcr_infonce": loss.detach(),
            "tcr_infonce_pairs": float(m_n),
            "tcr_infonce_single_chain_pairs": float(n_single_chain),
        },
        defer_metric_sync=defer_metric_sync,
    )


def compute_v8_enzyme_contrast_loss(
    model: PrestoV8,
    rows: Sequence[Observation],
    *,
    temperature: float = 0.50,
    max_rows: int = 32,
    precomputed_main_out: Mapping[str, Any] | None = None,
    defer_metric_sync: bool = False,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Pure cleavage specificity contrast across distinct enzymes (ZERO MS detectability bias!).

    When ``model.lab_digestion_head`` is active (``separate_lab_digestion=True``), laboratory
    protease contrast (trypsin, chymotrypsin, Lys-C, Glu-C on ``bulk_observation``) runs strictly
    inside ``LabDigestionHead`` while endogenous cellular protease contrast (proteasome, ERAP,
    cathepsins, legumain on ``digest_observation`` / ``proteasome_observation`` / MAPP) runs
    strictly inside cytosolic/endolysosomal processing — preventing tryptic K/R gradients from
    leaking into cellular antigen processing!
    """
    from ..data.biology_sequences import resolve_enzyme_sequences
    from ..models.lab_digestion import (
        canonicalize_lab_digestion_enzyme,
        is_mapp_proteasome_observation,
    )

    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    inv_temp = 1.0 / max(float(temperature), 0.05)

    loss_parts: list[torch.Tensor] = []
    acc_parts: list[torch.Tensor] = []
    total_sel = 0

    use_sep_lab = model.lab_digestion_head is not None
    by_lab_enz: dict[str, list[Observation]] = {}
    by_cell_enz: dict[str, list[tuple[int, Observation]]] = {}

    for row_idx, row in enumerate(rows):
        if row.endpoint not in (
            "bulk_observation",
            "digest_observation",
            "proteasome_observation",
            "elution_processing_observation",
        ):
            continue
        if row.value is None or float(row.value) < 0.5:
            continue
        if (
            use_sep_lab
            and row.endpoint == "bulk_observation"
            and not is_mapp_proteasome_observation(row)
        ):
            lab_e = canonicalize_lab_digestion_enzyme(row.context.enzyme)
            if lab_e != "unknown":
                by_lab_enz.setdefault(lab_e, []).append(row)
            continue
        enz = str(row.context.enzyme or "").strip().lower()
        if not enz or enz in ("none", "tap"):
            if row.endpoint == "proteasome_observation" or is_mapp_proteasome_observation(row):
                enz = "proteasome"
            else:
                continue
        if not resolve_enzyme_sequences(enz):
            continue
        by_cell_enz.setdefault(enz, []).append((row_idx, row))

    # 1. Isolated laboratory protease contrast (trypsin vs chymotrypsin vs Lys-C vs Glu-C)
    if use_sep_lab and len(by_lab_enz) >= 2:
        assert model.lab_digestion_head is not None
        lab_names = sorted(by_lab_enz.keys())
        per_le = max(1, int(max_rows) // len(lab_names))
        lab_sel: list[Observation] = []
        lab_tgt: list[int] = []
        for e_idx, enz in enumerate(lab_names):
            for r in by_lab_enz[enz][:per_le]:
                lab_sel.append(r)
                lab_tgt.append(e_idx)
        if len(lab_sel) >= 2:
            s_lab = (
                model.lab_digestion_head.score_all_enzymes(
                    lab_sel, lab_names, device=dev, dtype=dt
                ).float()
                * inv_temp
            )
            tgt_lab = torch.tensor(lab_tgt, dtype=torch.long, device=dev)
            loss_parts.append(F.cross_entropy(s_lab, tgt_lab).to(dtype=dt))
            acc_parts.append((s_lab.argmax(dim=-1) == tgt_lab).float().mean().detach())
            total_sel += len(lab_sel)

    # 2. Endogenous cellular protease contrast (cytosolic proteasome/ERAP & endolysosomal)
    if len(by_cell_enz) >= 2:
        enz_names = sorted(by_cell_enz.keys())
        per_e = max(1, int(max_rows) // len(enz_names))
        selected: list[Observation] = []
        selected_indices: list[int] = []
        targets_l: list[int] = []
        for e_idx, enz in enumerate(enz_names):
            for r_idx, r in by_cell_enz[enz][:per_e]:
                selected.append(r)
                selected_indices.append(r_idx)
                targets_l.append(e_idx)
        if len(selected) >= 2:
            aux_c = (
                precomputed_main_out.get("_aux_cache") if precomputed_main_out is not None else None
            )
            if isinstance(aux_c, Mapping) and isinstance(
                aux_c.get("cytosolic_junction_state"), torch.Tensor
            ):
                sel_t = torch.tensor(selected_indices, dtype=torch.long, device=dev)
                z_proc = aux_c["cytosolic_junction_state"].index_select(0, sel_t)
                z_endo_all = aux_c.get("endolysosomal_junction_state")
                z_proc_endo = (
                    z_endo_all.index_select(0, sel_t)
                    if isinstance(z_endo_all, torch.Tensor)
                    else None
                )
            else:
                z_proc = model._encode_processing_junctions(selected, device=dev, dtype=dt)
                z_proc_endo = model._last_z_proc_endo
            enz_seq_bag: list[str] = []
            enz_chunks: dict[str, tuple[str, ...]] = {}
            for enz in enz_names:
                ch = resolve_enzyme_sequences(enz)
                enz_chunks[enz] = ch
                enz_seq_bag.extend(ch)
            ep_main = (
                precomputed_main_out.get("enc_pooled") if precomputed_main_out is not None else None
            )
            if isinstance(ep_main, Mapping):
                missing_enz = [s for s in enz_seq_bag if s not in ep_main]
                if missing_enz:
                    ep_extra, _ = model._encode_all((), aux_seqs=missing_enz)
                    enc_pooled: Mapping[str, torch.Tensor] = {**ep_main, **ep_extra}
                else:
                    enc_pooled = ep_main
            else:
                enc_pooled, _ = model._encode_all((), aux_seqs=enz_seq_bag)
            enz_vecs_list: list[torch.Tensor] = []
            for enz in enz_names:
                ev = model.ctx_encoder._pool_protein_chunks(enz_chunks[enz], enc_pooled)
                enz_vecs_list.append(
                    ev.to(device=dev, dtype=dt)
                    if ev is not None
                    else model.default_enzyme_vec.to(device=dev, dtype=dt)
                )
            enz_mat = torch.stack(enz_vecs_list, dim=0)  # (E, d)
            n_sel, d = z_proc.shape
            n_enz = enz_mat.size(0)
            zp_grid = z_proc.unsqueeze(1).expand(n_sel, n_enz, d)
            if z_proc_endo is not None:
                from ..data.assay_routing import is_endolysosomal_enzyme

                endo_enz_flags = [is_endolysosomal_enzyme(enz) for enz in enz_names]
                if any(endo_enz_flags):
                    endo_enz_mask = torch.tensor(endo_enz_flags, dtype=torch.bool, device=dev).view(
                        1, n_enz, 1
                    )
                    zp_grid = torch.where(
                        endo_enz_mask, z_proc_endo.unsqueeze(1).expand(n_sel, n_enz, d), zp_grid
                    )
            zp_e = zp_grid.reshape(n_sel * n_enz, d)
            ez_e = enz_mat.unsqueeze(0).expand(n_sel, n_enz, d).reshape(n_sel * n_enz, d)
            z_pe = model.proc_enzyme_node(zp_e, ez_e)
            e_clv = model.output_types.embed_canonical("processing_cleavage", device=dev, dtype=dt)
            logits_flat, _ = model.readout(z_pe, e_clv.unsqueeze(0).expand(n_sel * n_enz, -1))
            s_mat = logits_flat.view(n_sel, n_enz).float() * inv_temp
            tgt = torch.tensor(targets_l, dtype=torch.long, device=dev)
            loss_parts.append(F.cross_entropy(s_mat, tgt).to(dtype=dt))
            acc_parts.append((s_mat.argmax(dim=-1) == tgt).float().mean().detach())
            total_sel += n_sel

    if not loss_parts:
        return None, {}
    loss = torch.stack(loss_parts).mean()
    acc_t = torch.stack(acc_parts).mean().detach()
    return loss, _finalize_aux_metrics(
        {
            "loss_enzyme_contrast": loss.detach(),
            "enzyme_contrast_acc": acc_t,
            "enzyme_contrast_n": float(total_sel),
        },
        defer_metric_sync=defer_metric_sync,
    )


def compute_v8_mhc_pretrain_loss(
    model: PrestoV8,
    mhc_inputs: Sequence[Any],
    *,
    species_labels: Sequence[str | None] | None = None,
    class_labels: Sequence[str | None] | None = None,
) -> tuple[torch.Tensor | None, dict[str, float]]:
    """Stage 1B MHC-only structural pretraining (strictly output-only auxiliary heads!).

    Trains the shared ``SequenceEncoder`` + 4-domain MHC projection on:
      1. ``mhc_class`` (I vs II) strictly as an OUTPUT from ``(g1, g2)`` (never an input!),
      2. ``mhc_species`` (vertebrate species vocabulary) from ``g1`` & ``g2``,
      3. ``mhc_pairing`` (real matched ``(g1, g2)`` vs cross-shuffled mismatched pairs),
      4. ``CD8`` vs ``CD4`` stalk docking (when Class I/II labels & stalks are available).
    """
    if not mhc_inputs or model.identity_heads is None:
        return None, {}
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    d = model.config.d_model

    seqs: list[str] = []
    cd8_rec = resolve_receptor("CD8")
    cd4_rec = resolve_receptor("CD4")
    for rr in (cd8_rec, cd4_rec):
        if rr.chain1:
            seqs.append(rr.chain1)
        if rr.chain2:
            seqs.append(rr.chain2)
    for m in mhc_inputs:
        seqs.extend((m.groove1, m.groove2))
        if m.stalk1:
            seqs.append(m.stalk1)
        if m.stalk2:
            seqs.append(m.stalk2)
    enc_pooled, _ = model._encode_all((), aux_seqs=seqs)

    g1 = torch.stack([enc_pooled[m.groove1] for m in mhc_inputs], dim=0)
    g2 = torch.stack([enc_pooled[m.groove2] for m in mhc_inputs], dim=0)
    g_cat = torch.cat([g1, g2], dim=-1)
    n = len(mhc_inputs)
    parts: list[torch.Tensor] = []
    met: dict[str, float] = {}

    # 1. Output-only MHC class (I=0, II=1)
    cls_idx: list[int] = []
    cls_y: list[int] = []
    for i, m in enumerate(mhc_inputs):
        cl = (
            class_labels[i]
            if (class_labels is not None and class_labels[i] is not None)
            else (m.class_override or m.mhc_class)
        )
        if cl in ("I", "II"):
            cls_idx.append(i)
            cls_y.append(0 if cl == "I" else 1)
    if cls_idx and "mhc_class" in model.identity_heads:
        ii = torch.tensor(cls_idx, dtype=torch.long, device=dev)
        y_c = torch.tensor(cls_y, dtype=torch.long, device=dev)
        l_cls = F.cross_entropy(model.identity_heads["mhc_class"](g_cat.index_select(0, ii)), y_c)
        parts.append(l_cls)
        met["loss_stage1b_mhc_class"] = float(l_cls.detach().item())

    # 2. Output-only MHC species (accept both Latin binomials and canonical common names!)
    sp_vocab = {s.lower(): idx for idx, s in enumerate(model.config.species_vocab)}
    _sp_common_aliases = {
        "human": "homo sapiens",
        "mouse": "mus musculus",
        "macaque": "macaca mulatta",
        "rhesus": "macaca mulatta",
        "cattle": "bos taurus",
        "bovine": "bos taurus",
        "cow": "bos taurus",
        "pig": "sus scrofa",
        "swine": "sus scrofa",
        "chicken": "gallus gallus",
        "dog": "canis lupus familiaris",
        "canine": "canis lupus familiaris",
    }
    other_idx = sp_vocab.get("other", len(model.config.species_vocab) - 1)
    sp_idx: list[int] = []
    sp_y: list[int] = []
    for i, m in enumerate(mhc_inputs):
        sp = (
            species_labels[i]
            if (species_labels is not None and species_labels[i] is not None)
            else (m.species1 or m.species2)
        )
        if sp:
            sp_idx.append(i)
            sp_key = str(sp).strip().lower()
            sp_canon = _sp_common_aliases.get(sp_key, sp_key)
            sp_y.append(sp_vocab.get(sp_canon, other_idx))
    if sp_idx and "mhc_species" in model.identity_heads:
        ii = torch.tensor(sp_idx, dtype=torch.long, device=dev)
        y_s = torch.tensor(sp_y, dtype=torch.long, device=dev)
        logits_s = 0.5 * (
            model.identity_heads["mhc_species"](g1.index_select(0, ii))
            + model.identity_heads["mhc_species"](g2.index_select(0, ii))
        )
        l_sp = F.cross_entropy(logits_s, y_s)
        parts.append(l_sp)
        met["loss_stage1b_mhc_species"] = float(l_sp.detach().item())

    # 3. Real matched (g1, g2) vs rolled mismatched (g1, g2_other) pairing
    if n >= 2 and "mhc_pairing" in model.identity_heads:
        g2_shuf = torch.roll(g2, shifts=1, dims=0)
        keep_neg = [i for i in range(n) if mhc_inputs[i].groove2 != mhc_inputs[(i - 1) % n].groove2]
        if keep_neg:
            ni = torch.tensor(keep_neg, dtype=torch.long, device=dev)
            pos_logits = model.identity_heads["mhc_pairing"](g_cat)
            neg_logits = model.identity_heads["mhc_pairing"](
                torch.cat([g1.index_select(0, ni), g2_shuf.index_select(0, ni)], dim=-1)
            )
            l_pair = 0.5 * (
                F.cross_entropy(pos_logits, torch.ones(n, dtype=torch.long, device=dev))
                + F.cross_entropy(
                    neg_logits, torch.zeros(len(keep_neg), dtype=torch.long, device=dev)
                )
            )
            parts.append(l_pair)
            met["loss_stage1b_mhc_pairing"] = float(l_pair.detach().item())

    # 4. CD8 vs CD4 stalk docking on 4D MHC ectodomain
    if cls_idx:
        ii = torch.tensor(cls_idx, dtype=torch.long, device=dev)
        z_mhc = model.mhc_g_proj(g_cat)
        zero_d = torch.zeros((d,), device=dev, dtype=dt)
        if any(m.stalk1 for m in mhc_inputs):
            s1 = torch.stack(
                [enc_pooled[m.stalk1] if m.stalk1 else zero_d for m in mhc_inputs], dim=0
            )
            hs1 = torch.tensor(
                [1.0 if m.stalk1 else 0.0 for m in mhc_inputs], device=dev, dtype=dt
            ).unsqueeze(-1)
            z_mhc = z_mhc + hs1 * model.mhc_s1_proj(s1)
        if any(m.stalk2 for m in mhc_inputs):
            s2 = torch.stack(
                [enc_pooled[m.stalk2] if m.stalk2 else zero_d for m in mhc_inputs], dim=0
            )
            hs2 = torch.tensor(
                [1.0 if m.stalk2 else 0.0 for m in mhc_inputs], device=dev, dtype=dt
            ).unsqueeze(-1)
            z_mhc = z_mhc + hs2 * model.mhc_s2_proj(s2)
        z_m_sub = z_mhc.index_select(0, ii)
        z0 = torch.zeros_like(z_m_sub)
        z_pop = (
            model.tcr_attn.population_repertoire_tcr.to(device=dev, dtype=dt)
            .unsqueeze(0)
            .expand(len(cls_idx), -1)
        )
        e_dock = (
            model.output_types.embed_canonical("receptor_docking", device=dev, dtype=dt)
            .unsqueeze(0)
            .expand(len(cls_idx), -1)
        )
        rv8 = model._encode_receptor_pair(
            enc_pooled[cd8_rec.chain1] if cd8_rec.chain1 else None,
            enc_pooled[cd8_rec.chain2] if cd8_rec.chain2 else None,
            device=dev,
            dtype=dt,
        )
        rv4 = model._encode_receptor_pair(
            enc_pooled[cd4_rec.chain1] if cd4_rec.chain1 else None,
            enc_pooled[cd4_rec.chain2] if cd4_rec.chain2 else None,
            device=dev,
            dtype=dt,
        )
        l8, _ = model.readout(
            model.recog_interact(z0, z_m_sub, rv8.unsqueeze(0).expand(len(cls_idx), -1), z_pop),
            e_dock,
        )
        l4, _ = model.readout(
            model.recog_interact(z0, z_m_sub, rv4.unsqueeze(0).expand(len(cls_idx), -1), z_pop),
            e_dock,
        )
        y8 = torch.tensor([1.0 if y == 0 else 0.0 for y in cls_y], device=dev, dtype=dt)
        l_dock = 0.5 * (
            F.binary_cross_entropy_with_logits(l8, y8)
            + F.binary_cross_entropy_with_logits(l4, 1.0 - y8)
        )
        parts.append(l_dock)
        met["loss_stage1b_docking"] = float(l_dock.detach().item())

    if not parts:
        return None, {}
    loss = torch.stack(parts).mean()
    met["loss_stage1b_total"] = float(loss.detach().item())
    return loss, met


def compute_v8_dia_dda_contrast_loss(
    model: PrestoV8,
    peptides: Sequence[str],
    target_deltas: Sequence[float],
    *,
    dia_assay: dict[str, str] | None = None,
    dda_assay: dict[str, str] | None = None,
    defer_metric_sync: bool = False,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Paired within-sample DIA-vs-DDA MS intensity contrast (biological abundance cancels!).

    Supervises ``elution_quantity_dia(z_ms, e_dia) - elution_quantity_dda(z_ms, e_dda)``
    against centered ``log10(DIA) - log10(DDA)`` via Smooth-L1 + Pearson correlation,
    supervising BOTH the distinct DIA vs. DDA intensity heads AND the 10 orthogonal low-rank
    ``MS_ASSAY_VOCAB`` covariates without touching Q0/Q3!
    """
    if len(peptides) < 3:
        return None, {}
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    dia_m = dia_assay or {
        "acquisition_scheme": "dia",
        "analyzer_family": "orbitrap_high_res",
        "ion_mobility": "none",
        "fragmentation_mode": "hcd",
        "search_mode": "spectral_library_dia",
    }
    dda_m = dda_assay or {
        "acquisition_scheme": "dda",
        "analyzer_family": "orbitrap_high_res",
        "ion_mobility": "none",
        "fragmentation_mode": "hcd",
        "search_mode": "hybrid",
    }
    mu_dia, _ = model.predict_ms_intensity_component(peptides, paradigm="dia", ms_assay=dia_m)
    mu_dda, _ = model.predict_ms_intensity_component(peptides, paradigm="dda", ms_assay=dda_m)
    pred_d = (mu_dia - mu_dda).float()
    tgt_d = torch.tensor(target_deltas, device=dev, dtype=torch.float32)

    pred_c = pred_d - pred_d.mean()
    tgt_c = tgt_d - tgt_d.mean()
    l_reg = F.smooth_l1_loss(pred_c, tgt_c, beta=0.25)
    denom = torch.sqrt(pred_c.pow(2).sum().clamp_min(1e-6) * tgt_c.pow(2).sum().clamp_min(1e-6))
    corr = (pred_c * tgt_c).sum() / denom
    loss = (l_reg + 0.15 * (1.0 - corr)).to(dtype=dt)
    return loss, _finalize_aux_metrics(
        {
            "loss_dia_dda_contrast": loss.detach(),
            "dia_dda_train_pearson": corr.detach(),
        },
        defer_metric_sync=defer_metric_sync,
    )


def resolve_v8_progressive_stage(
    step: int,
    total_steps: int,
    *,
    stage_fracs: tuple[float, float, float, float, float] = (0.05, 0.17, 0.54, 0.12, 0.12),
    stage1b_mhc_weight: float = 0.0,
) -> dict[str, Any]:
    """Map optimizer step -> active stage of Presto V8.5e 5-stage progressive curriculum.

    Stages (with full replay & targeted Q1/Q4_ms LR dampening, zero hard freezes):
      1. ``stage1_identifiability``: Stage 1A (MHC-free Q1+Q4_ms+DIA/DDA pre-anchoring);
         optional Stage 1B MHC-only class/species aux is strictly opt-in (default ``0.0``
         because coarse MHC class/species pretraining before Q0 collapses intra-class
         Class II pocket polymorphism in controlled Exp 1 micro-ablations).
      2. ``stage2_q0_binding``: Unlock Q0 ``poly_grid_geom_attn`` (binding + stability +
         yeast + crystals + allele_swap) + gentle Stage 1A replay.
      3. ``stage3_q3_elution_ms``: Unlock Q3 presentation + MS elution + APC KOs + Wave 11
         DIA/DDA intensities, dampening Q1/Q4_ms LR to ``0.2x`` to prevent MS-bias drift!
      4. ``stage4_q5a_immunogenicity``: Unlock 4-way Q5 coreceptor + population T-cell & NK
         + counterfactual ``CD8 <-> CD4`` ``coreceptor_swap`` negatives + Stages 1-3 replay.
      5. ``stage5_q5b_tcr_polish``: Unlock localized TCR ``_LocalizedTCRAttention`` +
         symmetric ``tcr_infonce`` + full 11-family Protected-Core FAMO joint polish.
    """
    tot = max(5, int(total_steps))
    s = max(1, min(int(step), tot))
    f1, f2, f3, f4, _ = stage_fracs
    b1 = max(1, int(round(tot * f1)))
    b2 = max(b1 + 1, int(round(tot * (f1 + f2))))
    b3 = max(b2 + 1, int(round(tot * (f1 + f2 + f3))))
    b4 = max(b3 + 1, int(round(tot * (f1 + f2 + f3 + f4))))
    m_w = max(0.0, float(stage1b_mhc_weight))

    if s <= b1:
        return {
            "stage_id": 1,
            "stage_name": "stage1_identifiability",
            "q14_lr_scale": 1.0,
            "ms_dedicated_lr_scale": 1.0,
            "mhc_pretrain_weight": m_w,
            "dia_dda_weight": 0.25,
            "enable_q0": False,
            "enable_elution": False,
            "enable_wave11_intensity": False,
            "enable_tcell": False,
            "enable_tcr": False,
            "stage_start": 1,
            "stage_end": b1,
            "elution_stage_start": b2 + 1,
        }
    if s <= b2:
        return {
            "stage_id": 2,
            "stage_name": "stage2_q0_binding",
            "q14_lr_scale": 0.5,
            "ms_dedicated_lr_scale": 0.5,
            "mhc_pretrain_weight": 0.25 * m_w,
            "dia_dda_weight": 0.10,
            "enable_q0": True,
            "enable_elution": False,
            "enable_wave11_intensity": False,
            "enable_tcell": False,
            "enable_tcr": False,
            "stage_start": b1 + 1,
            "stage_end": b2,
            "elution_stage_start": b2 + 1,
        }
    if s <= b3:
        return {
            "stage_id": 3,
            "stage_name": "stage3_q3_elution_ms",
            "q14_lr_scale": 0.2,
            "ms_dedicated_lr_scale": 0.5,
            "mhc_pretrain_weight": 0.10 * m_w,
            "dia_dda_weight": 0.10,
            "enable_q0": True,
            "enable_elution": True,
            "enable_wave11_intensity": True,
            "enable_tcell": False,
            "enable_tcr": False,
            "stage_start": b2 + 1,
            "stage_end": b3,
            "elution_stage_start": b2 + 1,
        }
    if s <= b4:
        return {
            "stage_id": 4,
            "stage_name": "stage4_q5a_immunogenicity",
            "q14_lr_scale": 0.2,
            "ms_dedicated_lr_scale": 0.5,
            "mhc_pretrain_weight": 0.05 * m_w,
            "dia_dda_weight": 0.08,
            "enable_q0": True,
            "enable_elution": True,
            "enable_wave11_intensity": True,
            "enable_tcell": True,
            "enable_tcr": False,
            "stage_start": b3 + 1,
            "stage_end": b4,
            "elution_stage_start": b2 + 1,
        }
    return {
        "stage_id": 5,
        "stage_name": "stage5_q5b_tcr_polish",
        "q14_lr_scale": 0.2,
        "ms_dedicated_lr_scale": 0.5,
        "mhc_pretrain_weight": 0.05 * m_w,
        "dia_dda_weight": 0.08,
        "enable_q0": True,
        "enable_elution": True,
        "enable_wave11_intensity": True,
        "enable_tcell": True,
        "enable_tcr": True,
        "stage_start": b4 + 1,
        "stage_end": tot,
        "elution_stage_start": b2 + 1,
    }


class StageAnchorRegularizer:
    """Elastic Weight Consolidation (EWC) / quadratic anchor across progressive stages.

    Snapshots selected parameter groups (e.g. Stage-2 ``Q0`` binding/stability parameters)
    before Stage 3 unlocks, optionally accumulating empirical diagonal Fisher importance
    from Stage-2 batches so downstream stages can sharpen unseen alleles without drifting
    Stage-2 binding/stability directions.
    """

    DEFAULT_Q0_PREFIXES: tuple[str, ...] = (
        "q0_",
        "groove_",
        "pocket_extractor.",
        "pep_",
        "pb_",
        "mhc_contact_",
        "contact_",
        "pos_energy_",
        "allele_pool_",
        "bind_fuse.",
    )

    def __init__(self, prefixes: Sequence[str] | None = None) -> None:
        self.prefixes: tuple[str, ...] = tuple(prefixes or self.DEFAULT_Q0_PREFIXES)
        self.anchor_params: dict[str, torch.Tensor] = {}
        self.fisher_diag: dict[str, torch.Tensor] = {}
        self._fisher_steps: int = 0
        self._finalized: bool = False

    def snapshot(self, model: PrestoV8) -> int:
        """Record current parameter values as the stage anchor."""
        self.anchor_params.clear()
        self.fisher_diag.clear()
        self._fisher_steps = 0
        self._finalized = False
        n_tensors = 0
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith(self.prefixes):
                self.anchor_params[name] = p.detach().float().clone()
                n_tensors += 1
        return n_tensors

    def accumulate_fisher(self, model: PrestoV8) -> None:
        """Accumulate squared gradients into empirical diagonal Fisher importance."""
        if not self.anchor_params:
            return
        any_grad = False
        for name, p in model.named_parameters():
            if name not in self.anchor_params or p.grad is None:
                continue
            g2 = p.grad.detach().float().pow(2)
            if name not in self.fisher_diag:
                self.fisher_diag[name] = g2.clone()
            else:
                self.fisher_diag[name].add_(g2)
            any_grad = True
        if any_grad:
            self._fisher_steps += 1
            self._finalized = False

    def finalize_fisher(self) -> None:
        """Normalize diagonal Fisher weights to unit mean (clamped ``[0.1, 10.0]``)."""
        if not self.fisher_diag or self._fisher_steps <= 0:
            self._finalized = True
            return
        total_sum = 0.0
        total_numel = 0
        for f in self.fisher_diag.values():
            total_sum += float(f.sum().item())
            total_numel += int(f.numel())
        mean_f = total_sum / max(1, total_numel)
        if mean_f <= 1e-12:
            self.fisher_diag.clear()
            self._finalized = True
            return
        inv_mean = 1.0 / mean_f
        for name in list(self.fisher_diag.keys()):
            self.fisher_diag[name] = (self.fisher_diag[name] * inv_mean).clamp(0.1, 10.0)
        self._finalized = True

    def penalty(self, model: PrestoV8) -> torch.Tensor | None:
        """Return mean-normalized Fisher-weighted quadratic drift penalty."""
        if not self.anchor_params:
            return None
        if self.fisher_diag and not self._finalized:
            self.finalize_fisher()
        dev = next(model.parameters()).device
        dt = next(model.parameters()).dtype
        total = torch.zeros((), device=dev, dtype=torch.float32)
        numel = 0
        for name, p in model.named_parameters():
            anc = self.anchor_params.get(name)
            if anc is None or not p.requires_grad:
                continue
            diff2 = (p.float() - anc.to(device=dev)).pow(2)
            f_w = self.fisher_diag.get(name)
            if f_w is not None:
                diff2 = diff2 * f_w.to(device=dev)
            total = total + diff2.sum()
            numel += int(p.numel())
        if numel <= 0:
            return None
        return (total / float(numel)).to(dtype=dt)


def compute_v8_fast_peptide_ms_loss(
    model: PrestoV8,
    rows: Sequence[Observation],
    *,
    collated: Any | None = None,
    defer_metric_sync: bool = False,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Fast MHC-free peptide-only MS supervision (bulk digests, MS1, LC-RT, TIMS 1/K0)."""
    if not rows:
        return None, {}
    out = model.forward_peptide_ms_batch(rows, collated=collated)
    mu: torch.Tensor = out["primary_mu"].float()
    dev = mu.device
    dt = mu.dtype

    ms_i: list[int] = []
    ms_y: list[float] = []
    ms_w: list[float] = []
    msc_i: list[int] = []
    msc_y: list[float] = []
    msc_g: list[tuple[Any, ...] | None] = []
    ms_im_i: list[int] = []
    ms_im_y: list[float] = []
    ms_im_w: list[float] = []
    ms_rt_i: list[int] = []
    ms_rt_g: list[tuple[Any, ...] | None] = []

    for idx, row in enumerate(rows):
        if row.value is None:
            continue
        ep = row.endpoint
        w = _row_precision_weight(row)
        if ep in _MS_DETECT_EPS:
            ms_i.append(idx)
            ms_y.append(observation_target(row))
            ms_w.append(w)
        elif ep.startswith("ms_quantity:"):
            gk = (row.source, _row_sample_group_token(row) or row.source, ep)
            msc_i.append(idx)
            msc_y.append(float(row.value))
            msc_g.append(gk)
            if ep == "ms_quantity:ion_mobility":
                ms_im_i.append(idx)
                ms_im_y.append(float(row.value))
                ms_im_w.append(w)
            elif ep == "ms_quantity:retention_time":
                ms_rt_i.append(idx)
                ms_rt_g.append(gk)

    parts: list[torch.Tensor] = []
    if ms_i:
        p = mu[torch.tensor(ms_i, dtype=torch.long, device=dev)]
        y = torch.tensor(ms_y, device=dev, dtype=dt)
        w_t = torch.tensor(ms_w, device=dev, dtype=dt)
        denom = float(sum(ms_w))
        if denom > 0.0:
            parts.append(
                _weighted_sum_over(
                    F.binary_cross_entropy_with_logits(p, y, reduction="none"), w_t, denom
                )
            )
    if msc_i:
        p_c = mu[torch.tensor(msc_i, dtype=torch.long, device=dev)]
        y_c = torch.tensor(msc_y, device=dev, dtype=dt)
        cs, cc = _within_study_pearson_terms(p_c, y_c, msc_g)
        if cs is not None and cc > 0:
            parts.append(0.5 * (cs / float(cc)))
    if ms_im_i:
        p_im = mu[torch.tensor(ms_im_i, dtype=torch.long, device=dev)].float()
        y_im = torch.tensor(ms_im_y, device=dev, dtype=torch.float32)
        w_im = torch.tensor(ms_im_w, device=dev, dtype=torch.float32)
        denom_im = float(sum(ms_im_w))
        if denom_im > 0.0:
            phys_im = bool(getattr(model.config, "physical_mz_im", False))
            im_reg = (15.0 if phys_im else 10.0) * F.smooth_l1_loss(
                p_im, y_im, reduction="none", beta=0.02 if phys_im else 0.05
            )
            parts.append(_weighted_sum_over(im_reg, w_im, denom_im).to(dtype=dt))
    if ms_rt_i:
        by_rt: dict[tuple[Any, ...], list[int]] = {}
        for pos_k, gk in enumerate(ms_rt_g):
            if gk is not None:
                by_rt.setdefault(gk, []).append(ms_rt_i[pos_k])
        rt_anc: list[torch.Tensor] = []
        for idxs in by_rt.values():
            if len(idxs) < 3:
                continue
            pr = mu[torch.tensor(idxs, dtype=torch.long, device=dev)].float()
            pr_mean = pr.mean()
            pr_std = torch.sqrt(pr.var(unbiased=False).clamp_min(1e-6))
            rt_anc.append(pr_mean.pow(2) + (pr_std - 1.0).pow(2))
        if rt_anc:
            parts.append((0.05 * torch.stack(rt_anc).mean()).to(dtype=dt))

    if not parts:
        return None, {}
    loss = torch.stack(parts).sum()
    return loss, _finalize_aux_metrics(
        {"loss_fast_peptide_ms": loss.detach(), "fast_peptide_ms_n": float(len(rows))},
        defer_metric_sync=defer_metric_sync,
    )


def backward_v8_loss(loss: torch.Tensor, *, grad_scaler: Any | None = None) -> None:
    """Accumulate one loss in the trainer or in an isolated phase profile."""
    if grad_scaler is not None:
        loss = grad_scaler.scale(loss)
    loss.backward()


def train_step_v8(
    model: PrestoV8,
    optimizer: torch.optim.Optimizer,
    rows: Sequence[Observation],
    *,
    receptors: Sequence[str | ReceptorInput] = ("CD8", "CD4", "coreceptor_independent"),
    neg_focal_gamma: float = 1.5,
    elution_listwise_weight: float = 0.25,
    quant_pairwise_weight: float = 0.35,
    docking_loss_weight: float = 0.25,
    tcell_rank_weight: float = 0.15,
    core_align_weight: float = 0.0,
    pres_residual_l2_weight: float = 0.0,
    binder_reg_entropy_weight: float = 0.0,
    binder_reg_entropy_open_only: bool = False,
    split_affinity_by_class: bool = False,
    tobit_beta_nll: float = 0.5,
    ms_physics_direct_weight: float = 0.0,
    tcell_mod_l2_weight: float = 0.0,
    aff_offset_l2_weight: float = 0.0,
    enzyme_contrast_weight: float = 0.0,
    nested_sister_pairs: Sequence[tuple[Observation, Observation]] = (),
    nested_consistency_weight: float = 0.0,
    nested_kd_weight: float = 1.0,
    nested_register_kl_weight: float = 1.0,
    quant_allele_diff_pairs: Sequence[tuple[Observation, Observation]] = (),
    quant_allele_diff_weight: float = 0.0,
    quant_allele_diff_beta: float = 0.5,
    quant_allele_diff_rank_weight: float = 0.30,
    teacher_distill_records: Sequence[TeacherDistillRecord] = (),
    teacher_distill_weight: float = 0.0,
    teacher_ba_weight: float = 1.0,
    teacher_el_weight: float = 1.0,
    teacher_core_weight: float = 1.0,
    teacher_proc_weight: float = 0.5,
    apc_contrast_rows: Sequence[Observation] = (),
    apc_contrast_weight: float = 0.25,
    allele_swap_groups: Sequence[AlleleSwapGroup] = (),
    allele_swap_weight: float = 0.0,
    allele_swap_temperature: float = 0.50,
    allele_swap_margin: float = 1.5,
    coreceptor_swap_weight: float = 0.08,
    tcr_infonce_weight: float = 0.15,
    tcr_infonce_temperature: float = 0.25,
    mhc_pretrain_inputs: Sequence[Any] = (),
    mhc_pretrain_weight: float = 0.0,
    dia_dda_pairs: Sequence[tuple[str, float]] = (),
    dia_dda_weight: float = 0.0,
    indirect_ms_batch: Any | None = None,
    indirect_ms_config: Any | None = None,
    indirect_assay_batch: Any | None = None,
    indirect_assay_config: Any | None = None,
    fast_peptide_ms_rows: Sequence[Observation] = (),
    fast_peptide_ms_collated: Any | None = None,
    fast_peptide_ms_weight: float = 0.35,
    apc_cswap_collated: Any | None = None,
    stage_anchor: StageAnchorRegularizer | None = None,
    stage_anchor_weight: float = 0.0,
    max_grad_norm: float = 5.0,
    micro_batch_max_rows: int = 0,
    use_bf16: bool = False,
    use_fp16: bool = False,
    grad_scaler: Any | None = None,
    famo_balancer: FAMOBalancer | None = None,
    collated_batch: Any | None = None,
    shared_bank_batch: Any | None = None,
    shared_bank_engine: Any | None = None,
    fuse_aux_passes: bool = True,
    fuse_shared_bank_phase_a: bool | None = None,
    execution_plan: TrainingExecutionPlan | None = None,
) -> dict[str, float]:
    """Execute one exact-parity microbatched V8 gradient step with unified FAMO & bf16/fp16 AMP."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    model_dev = HardwareRuntimePlanner.model_device(model)
    dev_type = model_dev.type
    exec_plan = (
        execution_plan
        if execution_plan is not None
        else HardwareRuntimePlanner.plan_training(
            model,
            device=model_dev,
            uses_shared_bank=(shared_bank_batch is not None),
        )
    )
    amp_enabled = bool(use_bf16 or use_fp16) and dev_type == "cuda"
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    amp_ctx: Any = (
        torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=True)
        if amp_enabled
        else nullcontext()
    )
    use_scaler = bool(grad_scaler is not None and use_fp16 and not use_bf16 and dev_type == "cuda")

    has_grad = False

    def _backward(loss_t: torch.Tensor) -> None:
        nonlocal has_grad
        has_grad = True
        backward_v8_loss(loss_t, grad_scaler=grad_scaler if use_scaler else None)

    use_tcr = bool(rows and tcr_infonce_weight > 0.0)
    tcr_sel: list[Observation] = []
    tcr_seq_bag: list[str] = []
    tcr_aux_bag: list[str] = []
    if use_tcr:
        tcr_sel, tcr_seq_bag, tcr_aux_bag, _ = _select_tcr_infonce_inputs(model, rows)
        use_tcr = bool(tcr_sel)

    plan = _build_v8_plan(
        rows,
        famo_balancer=famo_balancer,
        split_affinity_by_class=bool(split_affinity_by_class),
        has_tcr_infonce=use_tcr,
        shared_bank_batch=shared_bank_batch,
    )
    chunks = _pack_v8_atomic_microbatches(rows, micro_batch_max_rows)
    agg: dict[str, float] = {}
    deferred_gpu: dict[str, torch.Tensor] = {}
    deferred_total_terms: list[torch.Tensor] = []

    def _record_aux_metrics(m_dict: dict[str, Any]) -> None:
        for mk, mv in m_dict.items():
            if isinstance(mv, torch.Tensor):
                deferred_gpu[mk] = mv.detach().float().reshape(())
            else:
                agg[mk] = float(mv)

    def _collect_step_regularizers() -> list[torch.Tensor]:
        reg_terms: list[torch.Tensor] = []
        if stage_anchor is not None and stage_anchor_weight > 0.0:
            anc_l = stage_anchor.penalty(model)
            if anc_l is not None:
                w_anc = (float(stage_anchor_weight) * anc_l).float()
                reg_terms.append(w_anc)
                deferred_gpu["loss_stage_anchor"] = anc_l.detach().float().reshape(())
                deferred_total_terms.append(w_anc.detach().float().reshape(()))

        if float(tcell_mod_l2_weight) > 0.0:
            ot = model.output_types
            tc_reg_params: list[torch.Tensor] = [ot.exogenous_emb]
            for attr_name in ("tcell_proto_emb", "tcell_mod"):
                tc_mod = getattr(ot, attr_name, None)
                if isinstance(tc_mod, torch.nn.Module):
                    tc_reg_params.extend(p for p in tc_mod.parameters() if p.requires_grad)
            if float(getattr(model.config, "recog_pep_surface_bound", 0.0)) > 0.0:
                for attr_name in ("recog_pep_proj", "recog_pep_aa_emb"):
                    rp_mod = getattr(model, attr_name, None)
                    if isinstance(rp_mod, torch.nn.Module):
                        tc_reg_params.extend(p for p in rp_mod.parameters() if p.requires_grad)
            tc_l2 = torch.stack([p.float().pow(2).mean() for p in tc_reg_params]).mean()
            w_tc = (float(tcell_mod_l2_weight) * tc_l2).float()
            reg_terms.append(w_tc)
            deferred_gpu["loss_tcell_mod_l2"] = tc_l2.detach().float().reshape(())
            deferred_total_terms.append(w_tc.detach().float().reshape(()))

        if float(aff_offset_l2_weight) > 0.0:
            aff_reg_terms: list[torch.Tensor] = []
            for attr_name in ("aff_assay_offset", "aff_assay_offset_open", "aff_assay_pep_offset"):
                mod_a = getattr(model, attr_name, None)
                if isinstance(mod_a, torch.nn.Module):
                    for p in mod_a.parameters():
                        if p.requires_grad:
                            aff_reg_terms.append(p.float().pow(2).mean())
            mixed_lv_p = getattr(model, "mixed_affinity_log_var_delta", None)
            if isinstance(mixed_lv_p, torch.nn.Parameter) and mixed_lv_p.requires_grad:
                # Regularize mixed-affinity nuisance dispersion gently toward its -2.0 prior
                aff_reg_terms.append((mixed_lv_p.float() + 2.0).pow(2).mean())
            if aff_reg_terms:
                aff_l2 = torch.stack(aff_reg_terms).mean()
                w_aff = (float(aff_offset_l2_weight) * aff_l2).float()
                reg_terms.append(w_aff)
                deferred_gpu["loss_aff_offset_l2"] = aff_l2.detach().float().reshape(())
                deferred_total_terms.append(w_aff.detach().float().reshape(()))
        loc_reg = getattr(model, "_last_locus_prior_reg", None)
        if isinstance(loc_reg, torch.Tensor) and loc_reg.requires_grad:
            w_loc = loc_reg.float() * 0.05
            reg_terms.append(w_loc)
            deferred_gpu["loss_locus_prior_center"] = loc_reg.detach().float().reshape(())
            deferred_total_terms.append(w_loc.detach().float().reshape(()))
        return reg_terms

    sb_pair_chunk_sz = int(exec_plan.sb_pair_chunk_size)
    sb_pres_chunk_sz = int(exec_plan.sb_pres_chunk_size)
    sb_cand_budget_sz = int(exec_plan.sb_cand_budget)
    sb_skip_ckpt_sz = int(exec_plan.sb_skip_ckpt_budget)

    w_elut_sb = _plan_family_weight(plan, "elution") if shared_bank_batch is not None else 0.0
    can_fuse_sb = shared_bank_batch is not None and len(chunks) == 1 and w_elut_sb > 0.0
    if fuse_shared_bank_phase_a is None:
        fuse_sb_in_a = (
            can_fuse_sb
            and bool(fuse_aux_passes)
            and exec_plan.should_fuse_shared_bank_phase_a(len(rows), len(chunks))
        )
    else:
        fuse_sb_in_a = can_fuse_sb and bool(fuse_shared_bank_phase_a)

    want_phase_a_tcr = bool(fuse_aux_passes and len(chunks) == 1 and use_tcr)
    want_phase_a_enz = bool(
        fuse_aux_passes and len(chunks) == 1 and rows and enzyme_contrast_weight > 0.0
    )
    tcr_done_in_phase_a = False
    enzyme_done_in_phase_a = False
    regs_done_in_phase_a = False
    fast_ms_done_in_phase_a = False
    sb_scores_phase_a: list[torch.Tensor] = []

    # Phase A: Main batch micro-chunks (+ fused Shared-Bank, TCR InfoNCE, enzyme contrast,
    # fast-peptide-MS, and L2 regularizers when single-chunk & VRAM-safe!)
    for ch_idx, ch in enumerate(chunks):
        is_single_chunk = len(chunks) == 1 and ch_idx == 0
        is_last_chunk = ch_idx == len(chunks) - 1
        if is_single_chunk:
            use_coll = collated_batch
        elif collated_batch is not None:
            from ..data.tensor_batch import collate_observations_to_v8_batch

            use_coll = collate_observations_to_v8_batch(
                ch,
                model,
                receptors=receptors,
                compute_receptors=True,
                training=model.training,
                pin_memory=False,
            )
        else:
            use_coll = None
        need_aux_cache = is_single_chunk and (want_phase_a_tcr or want_phase_a_enz)
        main_out_ref: list[dict[str, Any]] | None = [] if need_aux_cache else None
        with amp_ctx:
            lc, mc = _compute_v8_chunk(
                model,
                ch,
                plan,
                receptors=receptors,
                neg_focal_gamma=neg_focal_gamma,
                elution_listwise_weight=elution_listwise_weight,
                quant_pairwise_weight=quant_pairwise_weight,
                docking_loss_weight=docking_loss_weight,
                tcell_rank_weight=tcell_rank_weight,
                core_align_weight=core_align_weight,
                pres_residual_l2_weight=pres_residual_l2_weight,
                binder_reg_entropy_weight=binder_reg_entropy_weight,
                binder_reg_entropy_open_only=binder_reg_entropy_open_only,
                tobit_beta_nll=tobit_beta_nll,
                ms_physics_direct_weight=ms_physics_direct_weight,
                collated_batch=use_coll,
                shared_bank_batch=shared_bank_batch if (is_single_chunk and fuse_sb_in_a) else None,
                sb_scores_out=sb_scores_phase_a if (is_single_chunk and fuse_sb_in_a) else None,
                sb_pair_chunk_size=sb_pair_chunk_sz,
                sb_pres_chunk_size=sb_pres_chunk_sz,
                sb_cand_budget=sb_cand_budget_sz,
                sb_skip_ckpt_budget=sb_skip_ckpt_sz,
                execution_plan=exec_plan,
                return_aux_cache=need_aux_cache,
                main_out_ref=main_out_ref,
            )
            phase_a_extra: list[torch.Tensor] = []
            if main_out_ref:
                b_main = main_out_ref[0]
                if want_phase_a_tcr:
                    til, tim = compute_v8_tcr_infonce_loss(
                        model,
                        rows,
                        temperature=tcr_infonce_temperature,
                        precomputed_main_out=b_main,
                        defer_metric_sync=True,
                    )
                    tcr_done_in_phase_a = True
                    if til is not None:
                        w_til = (float(tcr_infonce_weight) * til).float()
                        phase_a_extra.append(w_til)
                        _record_aux_metrics(tim)
                        deferred_total_terms.append(w_til.detach().float().reshape(()))
                if want_phase_a_enz:
                    ezl, ezm = compute_v8_enzyme_contrast_loss(
                        model,
                        rows,
                        precomputed_main_out=b_main,
                        defer_metric_sync=True,
                    )
                    enzyme_done_in_phase_a = True
                    if ezl is not None:
                        w_ezl = (float(enzyme_contrast_weight) * ezl).float()
                        phase_a_extra.append(w_ezl)
                        _record_aux_metrics(ezm)
                        deferred_total_terms.append(w_ezl.detach().float().reshape(()))
                main_out_ref.clear()
                del b_main
            if is_last_chunk and fuse_aux_passes:
                phase_a_extra.extend(_collect_step_regularizers())
                regs_done_in_phase_a = True
                if fast_peptide_ms_rows and float(fast_peptide_ms_weight) > 0.0:
                    fp_l, fp_m = compute_v8_fast_peptide_ms_loss(
                        model,
                        fast_peptide_ms_rows,
                        collated=fast_peptide_ms_collated,
                        defer_metric_sync=True,
                    )
                    fast_ms_done_in_phase_a = True
                    if fp_l is not None:
                        w_fp = (float(fast_peptide_ms_weight) * fp_l).float()
                        phase_a_extra.append(w_fp)
                        _record_aux_metrics(fp_m)
                        deferred_total_terms.append(w_fp.detach().float().reshape(()))
            if phase_a_extra:
                lc = lc.float() + torch.stack(phase_a_extra).sum()
        _backward(lc)
        for k, v in mc.items():
            agg[k] = agg.get(k, 0.0) + v

    if fuse_sb_in_a and shared_bank_batch is not None:
        agg["sb_k_neg"] = float(shared_bank_batch.k_neg)
        agg["sb_u_pair"] = float(len(shared_bank_batch.binding.unique_pairs))
        agg["sb_u_pres"] = float(shared_bank_batch.pres_pair_idx.numel())
        if shared_bank_engine is not None and sb_scores_phase_a:
            n_pushed = int(
                shared_bank_engine.update_hard_cache_from_scores(
                    shared_bank_batch, sb_scores_phase_a[0]
                )
            )
            agg["sb_hard_pushed"] = float(n_pushed)
            agg["sb_hard_assigned"] = float(shared_bank_batch.n_hard_assigned)
            agg["sb_fresh_assigned"] = float(shared_bank_batch.n_fresh_assigned)

    # Phase B: Decoupled chunk-safe 50:1/64:1 Shared-Bank elution pass (runs for L_15M,
    # bs=4096, multi-chunk microbatches, or whenever Phase-A fusion is disabled!)
    if shared_bank_batch is not None and not fuse_sb_in_a:
        if w_elut_sb > 0.0:
            with amp_ctx:
                if getattr(shared_bank_batch, "pos_collated", None) is not None:
                    pos_out_sb = model.forward_collated(
                        shared_bank_batch.pos_collated,
                        return_shared_bank_cache=True,
                    )
                else:
                    pos_rows_sb = [
                        rows[int(i)]
                        for i in shared_bank_batch.pos_row_indices.detach().cpu().tolist()
                    ]
                    pos_out_sb = model.forward_batch(
                        pos_rows_sb,
                        compute_receptors=False,
                        return_shared_bank_cache=True,
                    )
                sb_out = model.forward_shared_bank_decoys(
                    shared_bank_batch,
                    main_out=pos_out_sb,
                    cache_indexed_by_pos_slot=True,
                    pair_chunk_size=sb_pair_chunk_sz,
                    pres_chunk_size=sb_pres_chunk_sz,
                    cand_budget=sb_cand_budget_sz,
                    skip_ckpt_budget=sb_skip_ckpt_sz,
                    execution_plan=exec_plan,
                )
                pos_mu_sb: torch.Tensor = pos_out_sb["primary_mu"].float()
                neg_mu_sb: torch.Tensor = sb_out["neg_obs_logits"].float()
                valid_sb: torch.Tensor = sb_out["pos_neg_valid"]
                w_neg_sb = sb_out["pos_neg_weight"].to(dtype=neg_mu_sb.dtype)
                neg_bce_sb = F.binary_cross_entropy_with_logits(
                    neg_mu_sb, torch.zeros_like(neg_mu_sb), reduction="none"
                )
                if neg_focal_gamma > 0.0:
                    neg_prob_sb = torch.sigmoid(neg_mu_sb.detach()).clamp_min(1e-4)
                    neg_bce_sb = neg_bce_sb * (neg_prob_sb ** float(neg_focal_gamma))
                valid_f_sb = valid_sb.to(dtype=neg_mu_sb.dtype)
                k_neg_sb = max(1, int(neg_mu_sb.size(1)))
                sb_bce_scale = 8.0 / max(8.0, float(k_neg_sb))
                sb_w_eff = w_neg_sb * valid_f_sb * sb_bce_scale
                eff_denom_sb = max(1e-6, float(plan.elut_w_eff))
                sb_elut_loss = (neg_bce_sb * sb_w_eff).sum() / eff_denom_sb
                sb_infonce_val: torch.Tensor | None = None
                if elution_listwise_weight > 0.0:
                    has_any_sb = valid_sb.any(dim=1)
                    if bool(has_any_sb.any().item()):
                        all_logits_sb = torch.cat(
                            [pos_mu_sb.unsqueeze(1), neg_mu_sb.masked_fill(~valid_sb, -1e4)],
                            dim=1,
                        )
                        sel_l = all_logits_sb[has_any_sb].float()
                        sb_infonce_val = F.cross_entropy(
                            sel_l,
                            torch.zeros(sel_l.size(0), dtype=torch.long, device=sel_l.device),
                        ).to(dtype=pos_mu_sb.dtype)
                        sb_elut_loss = (
                            sb_elut_loss + float(elution_listwise_weight) * sb_infonce_val
                        )
                sb_weighted = float(w_elut_sb) * sb_elut_loss
            _backward(sb_weighted)
            agg["loss_elution"] = agg.get("loss_elution", 0.0) + float(sb_elut_loss.detach().item())
            agg["loss_total"] = agg.get("loss_total", 0.0) + float(sb_weighted.detach().item())
            if sb_infonce_val is not None:
                agg["loss_sb_infonce"] = float(sb_infonce_val.detach().item())
            agg["sb_k_neg"] = float(shared_bank_batch.k_neg)
            agg["sb_u_pair"] = float(len(shared_bank_batch.binding.unique_pairs))
            agg["sb_u_pres"] = float(shared_bank_batch.pres_pair_idx.numel())
            if shared_bank_engine is not None:
                n_pushed = int(
                    shared_bank_engine.update_hard_cache_from_scores(
                        shared_bank_batch, sb_out["pair_max_pres_logit"]
                    )
                )
                agg["sb_hard_pushed"] = float(n_pushed)
                agg["sb_hard_assigned"] = float(shared_bank_batch.n_hard_assigned)
                agg["sb_fresh_assigned"] = float(shared_bank_batch.n_fresh_assigned)

    # Phase 1: Fused collated binding contrasts across QAD, nested-set, and allele-swap
    # (+ fallback TCR InfoNCE only when Phase A was multi-chunked or fusion was disabled!)
    use_qad = bool(quant_allele_diff_pairs and quant_allele_diff_weight > 0.0)
    use_nest = bool(nested_sister_pairs and nested_consistency_weight > 0.0)
    use_aswap = bool(allele_swap_groups and allele_swap_weight > 0.0)
    need_p1_tcr = bool(use_tcr and not tcr_done_in_phase_a)

    if use_qad or use_nest or use_aswap or need_p1_tcr:
        if fuse_aux_passes:
            with amp_ctx:
                p1_losses: list[torch.Tensor] = []
                if use_qad or use_nest or use_aswap:
                    fc_losses, fc_mets = _compute_v8_fused_binding_contrasts(
                        model,
                        quant_allele_diff_pairs=quant_allele_diff_pairs,
                        quant_allele_diff_weight=quant_allele_diff_weight,
                        quant_allele_diff_beta=float(quant_allele_diff_beta),
                        quant_allele_diff_rank_weight=float(quant_allele_diff_rank_weight),
                        nested_sister_pairs=nested_sister_pairs,
                        nested_consistency_weight=nested_consistency_weight,
                        nested_kd_weight=float(nested_kd_weight),
                        nested_register_kl_weight=float(nested_register_kl_weight),
                        allele_swap_groups=allele_swap_groups,
                        allele_swap_weight=allele_swap_weight,
                        allele_swap_temperature=allele_swap_temperature,
                        allele_swap_margin=allele_swap_margin,
                        defer_metric_sync=True,
                    )
                    for wl, wm in zip(fc_losses, fc_mets, strict=True):
                        p1_losses.append(wl)
                        _record_aux_metrics(wm)
                        deferred_total_terms.append(wl.detach().float().reshape(()))
                if need_p1_tcr:
                    til, tim = compute_v8_tcr_infonce_loss(
                        model,
                        rows,
                        temperature=tcr_infonce_temperature,
                        defer_metric_sync=True,
                    )
                    if til is not None:
                        w_til = (float(tcr_infonce_weight) * til).float()
                        p1_losses.append(w_til)
                        _record_aux_metrics(tim)
                        deferred_total_terms.append(w_til.detach().float().reshape(()))
                shared_aux_total = torch.stack(p1_losses).sum() if p1_losses else None
            if shared_aux_total is not None:
                _backward(shared_aux_total)
        else:
            shared_peps: list[str] = []
            shared_aux: list[str] = []
            need_mhc_aux = model.groove_surface_encoder is None
            if use_qad:
                for oa, ob in quant_allele_diff_pairs:
                    if not oa.mhc or not ob.mhc or oa.value is None or ob.value is None:
                        continue
                    shared_peps.extend((oa.peptide, ob.peptide))
                    if need_mhc_aux:
                        shared_aux.extend(
                            (
                                oa.mhc[0].groove1,
                                oa.mhc[0].groove2,
                                ob.mhc[0].groove1,
                                ob.mhc[0].groove2,
                            )
                        )
            if use_nest:
                for oa, ob in nested_sister_pairs:
                    if not oa.mhc or not ob.mhc:
                        continue
                    shared_peps.extend((oa.peptide, ob.peptide))
                    if need_mhc_aux:
                        shared_aux.extend(
                            (
                                oa.mhc[0].groove1,
                                oa.mhc[0].groove2,
                                ob.mhc[0].groove1,
                                ob.mhc[0].groove2,
                            )
                        )
            if use_aswap:
                as_flat, _ = flatten_allele_swap_pairs(allele_swap_groups)
                for pep, mhc, _ in as_flat:
                    shared_peps.append(pep)
                    if need_mhc_aux:
                        shared_aux.extend((mhc.groove1, mhc.groove2))
            if need_p1_tcr:
                shared_peps.extend(tcr_seq_bag)
                shared_aux.extend(tcr_aux_bag)

            with amp_ctx:
                shared_enc: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]] | None = (
                    model._encode_all(shared_peps, aux_seqs=shared_aux)
                    if (shared_peps or shared_aux)
                    else None
                )
                shared_losses: list[torch.Tensor] = []
                if use_qad:
                    qdl, qdm = compute_v8_quant_allele_diff_loss(
                        model,
                        quant_allele_diff_pairs,
                        huber_beta=float(quant_allele_diff_beta),
                        rank_weight=float(quant_allele_diff_rank_weight),
                        preencoded=shared_enc,
                        defer_metric_sync=True,
                    )
                    if qdl is not None:
                        w_qdl = (float(quant_allele_diff_weight) * qdl).float()
                        shared_losses.append(w_qdl)
                        _record_aux_metrics(qdm)
                        deferred_total_terms.append(w_qdl.detach().float().reshape(()))
                if use_nest:
                    nl, nm = compute_v8_nested_consistency_loss(
                        model,
                        nested_sister_pairs,
                        kd_weight=float(nested_kd_weight),
                        register_kl_weight=float(nested_register_kl_weight),
                        preencoded=shared_enc,
                        defer_metric_sync=True,
                    )
                    if nl is not None:
                        w_nl = (float(nested_consistency_weight) * nl).float()
                        shared_losses.append(w_nl)
                        _record_aux_metrics(nm)
                        deferred_total_terms.append(w_nl.detach().float().reshape(()))
                if use_aswap:
                    al, am = compute_v8_allele_swap_loss(
                        model,
                        allele_swap_groups,
                        temperature=allele_swap_temperature,
                        margin=allele_swap_margin,
                        preencoded=shared_enc,
                        defer_metric_sync=True,
                    )
                    if al is not None:
                        w_al = (float(allele_swap_weight) * al).float()
                        shared_losses.append(w_al)
                        _record_aux_metrics(am)
                        deferred_total_terms.append(w_al.detach().float().reshape(()))
                if need_p1_tcr:
                    til, tim = compute_v8_tcr_infonce_loss(
                        model,
                        rows,
                        temperature=tcr_infonce_temperature,
                        preencoded=shared_enc,
                        defer_metric_sync=True,
                    )
                    if til is not None:
                        w_til = (float(tcr_infonce_weight) * til).float()
                        shared_losses.append(w_til)
                        _record_aux_metrics(tim)
                        deferred_total_terms.append(w_til.detach().float().reshape(()))
                shared_aux_total = torch.stack(shared_losses).sum() if shared_losses else None
            if shared_aux_total is not None:
                _backward(shared_aux_total)

    if teacher_distill_records and teacher_distill_weight > 0.0:
        with amp_ctx:
            tdl, tdm = compute_v8_teacher_distill_loss(
                model,
                teacher_distill_records,
                ba_weight=float(teacher_ba_weight),
                el_weight=float(teacher_el_weight),
                core_weight=float(teacher_core_weight),
                proc_weight=float(teacher_proc_weight),
            )
        if tdl is not None:
            w_tdl = float(teacher_distill_weight) * tdl
            _backward(w_tdl)
            _record_aux_metrics(tdm)
            deferred_total_terms.append(w_tdl.detach().float().reshape(()))

    # Phase 2: Coalesce APC contrast + coreceptor swap into ONE collated forward and sum with
    # DIA/DDA, indirect objectives, and any unfused fallback terms into ONE single backward!
    phase2_losses: list[torch.Tensor] = []
    apc_pert: list[Observation] = []
    apc_ctrl: list[Observation] = []
    apc_metas: list[dict[str, Any]] = []
    if apc_contrast_rows and apc_contrast_weight > 0.0:
        apc_pert, apc_ctrl, apc_metas = _prepare_apc_contrast_pairs(apc_contrast_rows)
    cswap_rows: list[Observation] = (
        _prepare_coreceptor_swap_rows(rows) if (rows and coreceptor_swap_weight > 0.0) else []
    )
    with amp_ctx:
        if apc_pert or cswap_rows:
            comb_rows = apc_pert + apc_ctrl + cswap_rows
            if apc_cswap_collated is not None and len(
                getattr(apc_cswap_collated, "rows", ())
            ) == len(comb_rows):
                comb_out = model.forward_collated(apc_cswap_collated)
            elif fuse_aux_passes:
                from ..data.tensor_batch import collate_observations_to_v8_batch

                comb_coll = collate_observations_to_v8_batch(
                    comb_rows,
                    model,
                    compute_receptors=False,
                    training=model.training,
                    pin_memory=False,
                )
                comb_out = model.forward_collated(comb_coll)
            else:
                comb_out = model.forward_batch(comb_rows, compute_receptors=False)
            if apc_pert:
                cl, cm = _score_apc_contrast_from_batch(
                    comb_out, apc_pert, apc_metas, offset=0, defer_metric_sync=True
                )
                if cl is not None:
                    ew = (
                        float(plan.fixed_famo_weights["apc_contrast"])
                        if (
                            plan.fixed_famo_weights is not None
                            and "apc_contrast" in plan.fixed_famo_weights
                        )
                        else float(apc_contrast_weight)
                    )
                    w_cl = (ew * cl).float()
                    phase2_losses.append(w_cl)
                    _record_aux_metrics(cm)
                    deferred_total_terms.append(w_cl.detach().float().reshape(()))
            if cswap_rows:
                csl, csm = _score_coreceptor_swap_from_batch(
                    comb_out,
                    len(cswap_rows),
                    offset=2 * len(apc_pert),
                    defer_metric_sync=True,
                )
                if csl is not None:
                    w_csl = (float(coreceptor_swap_weight) * csl).float()
                    phase2_losses.append(w_csl)
                    _record_aux_metrics(csm)
                    deferred_total_terms.append(w_csl.detach().float().reshape(()))

        if rows and enzyme_contrast_weight > 0.0 and not enzyme_done_in_phase_a:
            ezl, ezm = compute_v8_enzyme_contrast_loss(model, rows, defer_metric_sync=True)
            if ezl is not None:
                w_ezl = (float(enzyme_contrast_weight) * ezl).float()
                phase2_losses.append(w_ezl)
                _record_aux_metrics(ezm)
                deferred_total_terms.append(w_ezl.detach().float().reshape(()))

        if mhc_pretrain_inputs and mhc_pretrain_weight > 0.0:
            ml, mm = compute_v8_mhc_pretrain_loss(model, mhc_pretrain_inputs)
            if ml is not None:
                w_ml = (float(mhc_pretrain_weight) * ml).float()
                phase2_losses.append(w_ml)
                _record_aux_metrics(mm)
                deferred_total_terms.append(w_ml.detach().float().reshape(()))

        if dia_dda_pairs and dia_dda_weight > 0.0:
            dl, dm = compute_v8_dia_dda_contrast_loss(
                model,
                [p for p, _ in dia_dda_pairs],
                [d for _, d in dia_dda_pairs],
                defer_metric_sync=True,
            )
            if dl is not None:
                w_dl = (float(dia_dda_weight) * dl).float()
                phase2_losses.append(w_dl)
                _record_aux_metrics(dm)
                deferred_total_terms.append(w_dl.detach().float().reshape(()))

        if (
            indirect_ms_batch is not None
            and indirect_ms_config is not None
            and getattr(indirect_ms_config, "any_enabled", False)
        ):
            from .indirect_ms_intensity import compute_v8_indirect_ms_intensity_loss

            il, im = compute_v8_indirect_ms_intensity_loss(
                model,
                indirect_ms_batch,
                indirect_ms_config,
                defer_metric_sync=True,
            )
            if il is not None:
                il_f = il.float()
                phase2_losses.append(il_f)
                _record_aux_metrics(im)
                deferred_total_terms.append(il_f.detach().float().reshape(()))

        if (
            indirect_assay_batch is not None
            and indirect_assay_config is not None
            and getattr(indirect_assay_config, "any_enabled", False)
        ):
            from .indirect_assay_objectives import compute_v8_indirect_assay_loss

            ial, iam = compute_v8_indirect_assay_loss(
                model,
                indirect_assay_batch,
                indirect_assay_config,
                defer_metric_sync=True,
            )
            if ial is not None:
                ial_f = ial.float()
                phase2_losses.append(ial_f)
                _record_aux_metrics(iam)
                deferred_total_terms.append(ial_f.detach().float().reshape(()))

        if not regs_done_in_phase_a:
            phase2_losses.extend(_collect_step_regularizers())

        phase2_total = torch.stack(phase2_losses).sum() if phase2_losses else None
    if phase2_total is not None:
        _backward(phase2_total)

    if fast_peptide_ms_rows and float(fast_peptide_ms_weight) > 0.0 and not fast_ms_done_in_phase_a:
        with amp_ctx:
            fp_l, fp_m = compute_v8_fast_peptide_ms_loss(
                model,
                fast_peptide_ms_rows,
                collated=fast_peptide_ms_collated,
                defer_metric_sync=True,
            )
            w_fp = (float(fast_peptide_ms_weight) * fp_l) if fp_l is not None else None
        if w_fp is not None:
            _backward(w_fp)
            _record_aux_metrics(fp_m)
            deferred_total_terms.append(w_fp.detach().float().reshape(()))

    if use_scaler and has_grad and grad_scaler is not None:
        grad_scaler.unscale_(optimizer)
    agg.update(v8_stage_grad_norms(model))
    gnorm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    # Reuse the existing metric transfer to validate unscaled steps before any
    # optimizer state changes. FP16 GradScaler retains its own overflow handling.
    deferred_gpu["gnorm"] = gnorm_t.detach().float().reshape(())
    if deferred_total_terms:
        deferred_gpu["_aux_total_add"] = torch.stack(deferred_total_terms).sum()
    if deferred_gpu:
        d_keys = list(deferred_gpu.keys())
        d_vals = torch.stack([deferred_gpu[k] for k in d_keys]).cpu().tolist()
        for dk, dv in zip(d_keys, d_vals, strict=True):
            if dk == "_aux_total_add":
                agg["loss_total"] = agg.get("loss_total", 0.0) + float(dv)
            else:
                agg[dk] = float(dv)

    if has_grad:
        if use_scaler and grad_scaler is not None:
            grad_scaler.step(optimizer)
            grad_scaler.update()
        else:
            if not math.isfinite(agg["gnorm"]) or not math.isfinite(agg.get("loss_total", 0.0)):
                optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError(
                    f"Nonfinite training step before optimizer update "
                    f"(loss={agg.get('loss_total')}, gradient norm={agg['gnorm']})"
                )
            optimizer.step()

    if famo_balancer is not None:
        fl = {fam: agg[f"loss_{fam}"] for fam in famo_balancer.families if f"loss_{fam}" in agg}
        if fl:
            famo_balancer.update(fl)

    agg["micro_batches"] = float(len(chunks))
    agg.setdefault("loss_total", 0.0)
    return agg


def compute_v8_lr(
    step: int,
    *,
    total_steps: int,
    lr: float,
    warmup_steps: int,
    lr_schedule: str = "cosine",
    min_lr_ratio: float = 0.05,
    wsd_decay_frac: float = 0.25,
) -> float:
    """Compute scalar learning rate for ``cosine`` or ``wsd`` (Warmup-Stable-Decay) schedules."""
    step_i = max(1, int(step))
    tot_i = max(1, int(total_steps))
    wu_i = max(1, int(warmup_steps))
    min_r = max(0.0, min(1.0, float(min_lr_ratio)))
    if step_i <= wu_i:
        return float(lr) * float(step_i) / float(wu_i)
    sched = str(lr_schedule or "cosine").strip().lower()
    if sched == "cosine":
        prog = min(1.0, max(0.0, float(step_i - wu_i) / float(max(1, tot_i - wu_i))))
        return float(lr) * (min_r + (1.0 - min_r) * 0.5 * (1.0 + math.cos(math.pi * prog)))
    if sched == "wsd":
        decay_f = max(0.01, min(0.80, float(wsd_decay_frac)))
        decay_steps = max(1, int(round(float(tot_i) * decay_f)))
        decay_start = max(wu_i, tot_i - decay_steps)
        if step_i <= decay_start:
            return float(lr)
        prog = min(1.0, max(0.0, float(step_i - decay_start) / float(max(1, tot_i - decay_start))))
        return float(lr) * (min_r + (1.0 - min_r) * 0.5 * (1.0 + math.cos(math.pi * prog)))
    raise ValueError(f"Unsupported lr_schedule={lr_schedule!r}; expected 'cosine' or 'wsd'")


def _classify_v8_param(
    model: PrestoV8,
    name: str,
    p: torch.nn.Parameter,
    *,
    decouple_bilinear: bool = False,
) -> tuple[str, bool]:
    """Return ``(bucket_tag, no_wd)`` for a trainable ``PrestoV8`` parameter."""
    q0_prefixes = (
        "q0_",
        "groove_",
        "pocket_extractor.",
        "pep_",
        "pb_",
        "mhc_contact_",
        "contact_",
        "pos_energy_",
        "allele_pool_",
        "bind_fuse.",
        "binding_readout_mlp.",
    )
    ms_ded_prefixes = (
        "ms_backbone.",
        "ms_adapter.",
        "ms_seq_encoder.",
        "lab_digestion_head.",
        "ms_biophys_layer.",
    )
    q14_prefixes = (
        "flank_",
        "proc_",
        "junc_",
        "dual_proc_gate.",
    ) + (() if bool(model.config.dedicated_ms_encoder) else ms_ded_prefixes)
    scalar_keys = (
        "pres_kd_slope",
        "pres_kd_center",
        "pres_proc_scale",
        "presentation_background_floor_logit",
        "presentation_basal_logit",
        "hl_kd_slope",
        "hl_kd_center",
        "td50_hl_slope",
        "td50_hl_center",
        "thermal_melt_tau",
        "recog_kd_slope",
        "recog_kd_center",
        "recog_proc_lift_scale",
        "endog_proc_weights_raw",
        "endog_proc_res_scale",
    )
    if any(k in name for k in scalar_keys):
        return ("scalar", True)
    if decouple_bilinear and "direct_bilinear." in name:
        return ("bilinear", True)
    is_ms_axis = name.startswith(
        ("output_types.ms_axis_emb.", "output_types.ms_axis_proj.", "ms_biophys_layer.weights.")
    )
    no_wd = (not is_ms_axis) and (
        p.ndim < 2
        or name.endswith(".bias")
        or "norm" in name.lower()
        or "emb" in name.lower()
        or name.startswith("output_types.")
    )
    # Shared 100-slot GrooveSurfaceTransformer is the backbone MHC encoder -> 1.0x core LR
    # (never 1.5x q0 LR, which caused Class I groove-closure kappa_n collapse in C5!).
    if name.startswith("groove_surface_encoder."):
        return ("core", no_wd)
    if name.startswith(q0_prefixes):
        return ("q0", no_wd)
    if bool(model.config.dedicated_ms_encoder) and name.startswith(ms_ded_prefixes):
        return ("ms_dedicated", no_wd)
    if name.startswith(q14_prefixes):
        return ("q14_anchor", no_wd)
    return ("core", no_wd)


def _is_muon_eligible(name: str, p: torch.nn.Parameter, bucket_tag: str, no_wd: bool) -> bool:
    """True for 2D hidden linear/attention matrices suited to Newton-Schulz orthogonalization.

    Excludes embeddings, norms, biases, 1D/3D+ tensors, bilinear lookup projections, output-type
    tables, sparse binding assay-offset calibration MLPs, and narrow terminal heads
    (``min(shape) < 8``, whose scalar outputs would be distorted by unit-norm orthogonalization).
    """
    if no_wd or bucket_tag in ("scalar", "bilinear"):
        return False
    if p.ndim != 2 or min(p.shape) < 8:
        return False
    low = name.lower()
    if "emb" in low or "norm" in low or "rbf" in low or name.endswith(".bias"):
        return False
    if name.startswith(
        ("output_types.", "aff_assay_offset", "aff_assay_pep_offset", "teacher_heads.")
    ):
        return False
    return True


def build_v8_param_groups(
    model: PrestoV8,
    *,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    q0_lr_mult: float = 1.5,
    scalar_lr_mult: float = 4.0,
    bilinear_lr_mult: float | None = None,
    bilinear_weight_decay: float = 0.0,
) -> list[dict[str, Any]]:
    """Build clean AdamW parameter groups for PrestoV8 (zero WD on norms/biases/scalars/embs)."""
    decouple_bilin = bilinear_lr_mult is not None
    buckets: dict[tuple[str, bool], list[torch.nn.Parameter]] = defaultdict(list)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        btag, no_wd = _classify_v8_param(model, name, p, decouple_bilinear=decouple_bilin)
        buckets[(btag, no_wd)].append(p)

    lr_mult_map = {
        "scalar": float(scalar_lr_mult),
        "bilinear": float(bilinear_lr_mult) if bilinear_lr_mult is not None else float(q0_lr_mult),
        "q0": float(q0_lr_mult),
        "q14_anchor": 1.0,
        "ms_dedicated": 1.0,
        "core": 1.0,
    }
    order = (
        ("scalar", True),
        ("bilinear", True),
        ("q0", False),
        ("q0", True),
        ("q14_anchor", False),
        ("q14_anchor", True),
        ("ms_dedicated", False),
        ("ms_dedicated", True),
        ("core", False),
        ("core", True),
    )
    groups: list[dict[str, Any]] = []
    for btag, no_wd in order:
        params = buckets.get((btag, no_wd))
        if not params:
            continue
        lm = lr_mult_map[btag]
        wd = (
            float(bilinear_weight_decay)
            if btag == "bilinear"
            else (0.0 if no_wd else float(weight_decay))
        )
        groups.append(
            {
                "params": params,
                "lr": float(lr) * lm,
                "lr_mult": lm,
                "group_tag": btag,
                "weight_decay": wd,
            }
        )
    return groups


def build_v8_muon_adamw_param_groups(
    model: PrestoV8,
    *,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    q0_lr_mult: float = 1.5,
    scalar_lr_mult: float = 4.0,
    bilinear_lr_mult: float = 2.5,
    bilinear_weight_decay: float = 0.0,
    muon_lr_mult: float = 1.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition ``PrestoV8`` trainable parameters into ``(muon_groups, adamw_groups)``."""
    muon_buckets: dict[str, list[torch.nn.Parameter]] = defaultdict(list)
    adam_buckets: dict[tuple[str, bool], list[torch.nn.Parameter]] = defaultdict(list)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        btag, no_wd = _classify_v8_param(model, name, p, decouple_bilinear=True)
        if _is_muon_eligible(name, p, btag, no_wd):
            muon_buckets[btag].append(p)
        else:
            adam_buckets[(btag, no_wd)].append(p)

    lr_mult_map = {
        "scalar": float(scalar_lr_mult),
        "bilinear": float(bilinear_lr_mult),
        "q0": float(q0_lr_mult),
        "q14_anchor": 1.0,
        "ms_dedicated": 1.0,
        "core": 1.0,
    }
    muon_groups: list[dict[str, Any]] = []
    for btag in ("q0", "q14_anchor", "ms_dedicated", "core"):
        params = muon_buckets.get(btag)
        if not params:
            continue
        lm = lr_mult_map[btag] * float(muon_lr_mult)
        muon_groups.append(
            {
                "params": params,
                "lr": float(lr) * lm,
                "lr_mult": lm,
                "group_tag": btag,
                "weight_decay": float(weight_decay),
            }
        )

    adamw_groups: list[dict[str, Any]] = []
    for btag, no_wd in (
        ("scalar", True),
        ("bilinear", True),
        ("q0", False),
        ("q0", True),
        ("q14_anchor", False),
        ("q14_anchor", True),
        ("ms_dedicated", False),
        ("ms_dedicated", True),
        ("core", False),
        ("core", True),
    ):
        params = adam_buckets.get((btag, no_wd))
        if not params:
            continue
        lm = lr_mult_map[btag]
        wd = (
            float(bilinear_weight_decay)
            if btag == "bilinear"
            else (0.0 if no_wd else float(weight_decay))
        )
        adamw_groups.append(
            {
                "params": params,
                "lr": float(lr) * lm,
                "lr_mult": lm,
                "group_tag": btag,
                "weight_decay": wd,
            }
        )
    return muon_groups, adamw_groups


class CompositeMuonAdamW(torch.optim.Optimizer):
    """Unified optimizer combining ``torch.optim.Muon`` (2D hidden matrices) and ``AdamW``.

    Shares the exact underlying ``param_groups`` dict references so LR schedulers,
    ``torch.amp.GradScaler``, ``zero_grad``, ``step``, and continuation ``state_dict`` /
    ``load_state_dict`` work identically to a standard single PyTorch optimizer.
    """

    def __init__(
        self,
        muon: torch.optim.Optimizer,
        adamw: torch.optim.Optimizer,
    ) -> None:
        self.muon = muon
        self.adamw = adamw
        self.defaults = {}
        self.state = defaultdict(dict)
        self.param_groups = [*muon.param_groups, *adamw.param_groups]
        self._optimizer_step_pre_hooks = OrderedDict()
        self._optimizer_step_post_hooks = OrderedDict()
        self._optimizer_state_dict_pre_hooks = OrderedDict()
        self._optimizer_state_dict_post_hooks = OrderedDict()
        self._optimizer_load_state_dict_pre_hooks = OrderedDict()
        self._optimizer_load_state_dict_post_hooks = OrderedDict()

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.muon.step()
        self.adamw.step()
        return loss

    def state_dict(self) -> dict[str, Any]:
        return {
            "composite_type": "muon_adamw",
            "muon": self.muon.state_dict(),
            "adamw": self.adamw.state_dict(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if state_dict.get("composite_type") != "muon_adamw":
            raise ValueError(
                f"Expected composite_type='muon_adamw', got {state_dict.get('composite_type')!r}"
            )
        self.muon.load_state_dict(state_dict["muon"])
        self.adamw.load_state_dict(state_dict["adamw"])

    def summary(self) -> dict[str, int]:
        muon_t = sum(len(g["params"]) for g in self.muon.param_groups)
        muon_p = sum(p.numel() for g in self.muon.param_groups for p in g["params"])
        adam_t = sum(len(g["params"]) for g in self.adamw.param_groups)
        adam_p = sum(p.numel() for g in self.adamw.param_groups for p in g["params"])
        return {
            "muon_tensors": int(muon_t),
            "muon_params": int(muon_p),
            "adamw_tensors": int(adam_t),
            "adamw_params": int(adam_p),
        }


def build_v8_optimizer(
    model: PrestoV8,
    *,
    optimizer_type: str = "adamw",
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    q0_lr_mult: float = 1.5,
    scalar_lr_mult: float = 4.0,
    adam_beta2: float = 0.999,
    bilinear_lr_mult: float | None = None,
    bilinear_weight_decay: float = 0.0,
    muon_momentum: float = 0.95,
    muon_lr_mult: float = 1.0,
    muon_adjust_lr_fn: str = "match_rms_adamw",
    fused_adamw: bool | None = None,
) -> torch.optim.Optimizer:
    """Build ``PrestoV8`` optimizer (``adamw`` or hybrid ``muon_adamw``)."""
    opt_kind = str(optimizer_type or "adamw").strip().lower()
    use_fused = (
        HardwareRuntimePlanner.supports_fused_adamw_for_model(model)
        if fused_adamw is None
        else bool(fused_adamw)
    )
    betas = (0.9, float(adam_beta2))
    if opt_kind == "adamw":
        groups = build_v8_param_groups(
            model,
            lr=lr,
            weight_decay=weight_decay,
            q0_lr_mult=q0_lr_mult,
            scalar_lr_mult=scalar_lr_mult,
            bilinear_lr_mult=bilinear_lr_mult,
            bilinear_weight_decay=bilinear_weight_decay,
        )
        return torch.optim.AdamW(groups, betas=betas, fused=use_fused)
    if opt_kind == "muon_adamw":
        muon_cls: Any = getattr(torch.optim, "Muon", None)
        if muon_cls is None:
            raise RuntimeError(
                f"optimizer_type='muon_adamw' requires PyTorch with torch.optim.Muon "
                f"(found torch=={torch.__version__})"
            )
        eff_bilin_lm = 2.5 if bilinear_lr_mult is None else float(bilinear_lr_mult)
        muon_groups, adamw_groups = build_v8_muon_adamw_param_groups(
            model,
            lr=lr,
            weight_decay=weight_decay,
            q0_lr_mult=q0_lr_mult,
            scalar_lr_mult=scalar_lr_mult,
            bilinear_lr_mult=eff_bilin_lm,
            bilinear_weight_decay=bilinear_weight_decay,
            muon_lr_mult=muon_lr_mult,
        )
        if not muon_groups:
            return torch.optim.AdamW(adamw_groups, betas=betas, fused=use_fused)
        muon_opt = muon_cls(
            muon_groups,
            lr=float(lr),
            weight_decay=float(weight_decay),
            momentum=float(muon_momentum),
            nesterov=True,
            ns_steps=5,
            adjust_lr_fn=str(muon_adjust_lr_fn),
        )
        adamw_opt = torch.optim.AdamW(adamw_groups, betas=betas, fused=use_fused)
        return CompositeMuonAdamW(muon_opt, adamw_opt)
    raise ValueError(
        f"Unsupported optimizer_type={optimizer_type!r}; expected 'adamw' or 'muon_adamw'"
    )


def evaluate_v8_structural_registers(
    model: PrestoV8,
    records: Sequence[Any],
    *,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Evaluate binding-register accuracy on held-out experimental PDB structures (v16 #1795).

    Supports ``StructuralRegisterRecord`` items from ``load_hitlist_v2_structural_registers``.
    Reports Class II exact core-start accuracy (all & non-tethered), Class I exact span/start
    accuracy (all & bulged >=10-mers), and combined accuracy across all evaluated complexes.
    """
    from ..data.modular import Context
    from ..models.presto_v8 import _extract_reg_info_cpu, decode_binding_register
    import numpy as np

    if not records:
        return {"n_total": 0}
    was_training = model.training
    model.eval()
    obs_all = [
        Observation(
            observation_id=f"sreg:{r.register_id}:{r.pdb_id}",
            endpoint="kd",
            source="structural_registers",
            peptide=r.peptide,
            mhc=(r.mhc,),
            value=100.0,
            unit="nM",
            context=Context(delivery="peptide"),
        )
        for r in records
    ]
    c1_exact = 0
    c1_n = 0
    c1_bulge_exact = 0
    c1_bulge_n = 0
    c2_exact = 0
    c2_pm1 = 0
    c2_n = 0
    c2_nt_exact = 0
    c2_nt_n = 0
    occ_masses: list[float] = []

    bs = max(1, int(batch_size))
    with torch.inference_mode():
        for s0 in range(0, len(obs_all), bs):
            chunk_obs = obs_all[s0 : s0 + bs]
            chunk_rec = records[s0 : s0 + bs]
            out = model.forward_batch(chunk_obs, compute_receptors=False)
            q0 = out.get("q0")
            reg_cpu = _extract_reg_info_cpu(q0)
            row_best = out["row_best_q0"]
            cand_pairs = out["cand_pair_ids"]
            for i, rec in enumerate(chunk_rec):
                bc = row_best[i]
                if bc < 0:
                    continue
                pi = cand_pairs[bc]
                dec = decode_binding_register(rec.peptide, q0, pi, cached_cpu=reg_cpu)
                if not isinstance(dec, dict):
                    continue
                pred_s = int(dec["core_start"])
                pred_e = int(dec["core_end"])
                true_s = int(rec.core_start)
                true_len = (
                    len(rec.binding_span)
                    if rec.binding_span
                    else (len(rec.core_9mer) if rec.core_9mer else min(9, len(rec.peptide)))
                )
                true_e = min(len(rec.peptide), true_s + max(1, true_len))
                pos_occ = dec.get("pos_occupancy") or []
                if pos_occ and true_e > true_s:
                    occ_masses.append(float(sum(pos_occ[true_s:true_e])))
                if rec.mhc_class == "II":
                    c2_n += 1
                    hit = pred_s == true_s
                    if hit:
                        c2_exact += 1
                    if abs(pred_s - true_s) <= 1:
                        c2_pm1 += 1
                    if not bool(rec.is_tethered):
                        c2_nt_n += 1
                        if hit:
                            c2_nt_exact += 1
                else:
                    c1_n += 1
                    # Class I: exact start & binding span match (overhangs & bulged >=10-mers)
                    hit_c1 = pred_s == true_s and pred_e == true_e
                    if hit_c1:
                        c1_exact += 1
                    if len(rec.peptide) >= 10:
                        c1_bulge_n += 1
                        if hit_c1:
                            c1_bulge_exact += 1

    if was_training:
        model.train()
    n_tot = c1_n + c2_n
    return {
        "n_total": n_tot,
        "combined_exact_acc": round((c1_exact + c2_exact) / max(1, n_tot), 4),
        "class1_n": c1_n,
        "class1_exact_acc": round(c1_exact / max(1, c1_n), 4) if c1_n else None,
        "class1_bulge_n": c1_bulge_n,
        "class1_bulge_exact_acc": round(c1_bulge_exact / max(1, c1_bulge_n), 4)
        if c1_bulge_n
        else None,
        "class2_n": c2_n,
        "class2_exact_acc": round(c2_exact / max(1, c2_n), 4) if c2_n else None,
        "class2_pm1_acc": round(c2_pm1 / max(1, c2_n), 4) if c2_n else None,
        "class2_nontethered_n": c2_nt_n,
        "class2_nontethered_exact_acc": round(c2_nt_exact / max(1, c2_nt_n), 4)
        if c2_nt_n
        else None,
        "mean_core_occupancy_mass": round(float(np.mean(occ_masses)), 4) if occ_masses else None,
    }


def evaluate_v8_cysteine_debiasing_gate(
    model: PrestoV8,
    ba_binder_rows: Sequence[Observation],
    *,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Cysteine de-biasing validation gate (#282 Item 4): MS-free ``Pres`` vs. ``MS_Obs``.

    Conditioned strictly on held-out in-vitro binding-affinity binders (``Kd/IC50 <= 500 nM``),
    verifies:
      1. Exact architectural invariance of MS-free ``Pres`` across MS protocols (``max_diff == 0``).
      2. Near-neutral Cysteine enrichment in biological ``Pres`` (no MS Cysteine blind spot).
      3. Protocol-conditioned Cysteine shifts in ``MS_Obs`` across ``unalkylated``,
         ``alkylated+lysis_only``, ``alkylated+post_elution+tcep``, ``open_cysteinylation``,
         and ``mixed``.
    """
    from ..data.modular import Context
    import numpy as np

    valid_rows = [r for r in ba_binder_rows if r.mhc and r.peptide]
    has_cys = np.asarray(["C" in r.peptide.upper() for r in valid_rows], dtype=bool)
    n_cys = int(has_cys.sum())
    n_nocys = int((~has_cys).sum())
    if n_cys < 1 or n_nocys < 1:
        return {"n_binders": len(valid_rows), "n_cys": n_cys, "n_non_cys": n_nocys}

    protocols: dict[str, dict[str, str]] = {
        "unalkylated": {
            "alkylation_state": "unalkylated",
            "reduction_reagent": "none",
            "alkylation_timing": "none",
        },
        "alkylated_lysis_only": {
            "alkylation_state": "alkylated",
            "reduction_reagent": "none",
            "alkylation_timing": "lysis_only",
        },
        "alkylated_post_elution_tcep": {
            "alkylation_state": "alkylated",
            "reduction_reagent": "tcep",
            "alkylation_timing": "post_elution",
        },
        "open_cysteinylation": {
            "alkylation_state": "open_cysteinylation",
            "reduction_reagent": "none",
            "alkylation_timing": "none",
        },
        "mixed": {
            "alkylation_state": "mixed",
        },
    }

    was_training = model.training
    model.eval()
    bs = max(1, int(batch_size))

    def _score_proto(ms_dict: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
        pres_l: list[np.ndarray] = []
        obs_l: list[np.ndarray] = []
        with torch.inference_mode():
            for s0 in range(0, len(valid_rows), bs):
                chunk = [
                    Observation(
                        observation_id=f"cys:{r.observation_id}",
                        endpoint="elution_observation",
                        source="cysteine_gate",
                        peptide=r.peptide,
                        mhc=r.mhc,
                        value=1.0,
                        unit="binary",
                        context=Context(
                            cell_type=r.context.cell_type,
                            source_n=r.context.source_n,
                            source_c=r.context.source_c,
                            n_terminus=r.context.n_terminus,
                            c_terminus=r.context.c_terminus,
                            ms_assay=ms_dict,
                        ),
                    )
                    for r in valid_rows[s0 : s0 + bs]
                ]
                out = model.forward_batch(chunk, compute_receptors=False)
                pres_l.append(out["row_pres_mu"].detach().float().cpu().numpy())
                obs_l.append(out["row_obs_mu"].detach().float().cpu().numpy())
        return np.concatenate(pres_l, axis=0), np.concatenate(obs_l, axis=0)

    def _cys_stats(scores: np.ndarray) -> dict[str, float]:
        c_s = scores[has_cys]
        nc_s = scores[~has_cys]
        delta = float(np.median(c_s) - np.median(nc_s))
        thresh = float(np.quantile(scores, 0.75))
        top_c = float((c_s >= thresh).mean())
        top_nc = float((nc_s >= thresh).mean())
        ratio = float(top_c / max(1e-6, top_nc))
        # Exact Mann-Whitney AUROC (0.50 = neutral, <0.50 = Cys penalized)
        n_tot = len(scores)
        order = np.argsort(scores, kind="mergesort")
        ranks = np.empty(n_tot, dtype=np.float64)
        ranks[order] = np.arange(1, n_tot + 1, dtype=np.float64)
        u = float(ranks[has_cys].sum() - n_cys * (n_cys + 1) / 2.0)
        auroc = u / float(n_cys * n_nocys)
        return {
            "cys_minus_noncys_median_delta": round(delta, 4),
            "cys_top25_enrichment_ratio": round(ratio, 4),
            "cys_auroc": round(auroc, 4),
        }

    pres_by_p: dict[str, np.ndarray] = {}
    obs_stats: dict[str, dict[str, float]] = {}
    for pname, ms_d in protocols.items():
        p_arr, o_arr = _score_proto(ms_d)
        pres_by_p[pname] = p_arr
        obs_stats[pname] = _cys_stats(o_arr)

    if was_training:
        model.train()

    ref_pres = pres_by_p["unalkylated"]
    max_pres_diff = max(float(np.max(np.abs(ref_pres - arr))) for arr in pres_by_p.values())
    unalk_delta = obs_stats["unalkylated"]["cys_minus_noncys_median_delta"]
    alk_tcep_delta = obs_stats["alkylated_post_elution_tcep"]["cys_minus_noncys_median_delta"]
    alk_lysis_delta = obs_stats["alkylated_lysis_only"]["cys_minus_noncys_median_delta"]

    return {
        "n_binders": len(valid_rows),
        "n_cys": n_cys,
        "n_non_cys": n_nocys,
        "pres_protocol_invariance_max_abs_diff": max_pres_diff,
        "pres_neutrality": _cys_stats(ref_pres),
        "ms_obs_by_protocol": obs_stats,
        "ms_obs_unalk_minus_alk_tcep_cys_delta": round(unalk_delta - alk_tcep_delta, 4),
        "ms_obs_unalk_minus_alk_lysis_cys_delta": round(unalk_delta - alk_lysis_delta, 4),
    }


__all__ = [
    "CompositeMuonAdamW",
    "StageAnchorRegularizer",
    "UNIFIED_FAMO_FAMILIES",
    "build_v8_muon_adamw_param_groups",
    "build_v8_optimizer",
    "build_v8_param_groups",
    "compute_v8_lr",
    "compute_v8_allele_swap_loss",
    "compute_v8_apc_contrast_loss",
    "compute_v8_coreceptor_swap_loss",
    "compute_v8_dia_dda_contrast_loss",
    "compute_v8_enzyme_contrast_loss",
    "compute_v8_mhc_pretrain_loss",
    "compute_v8_nested_consistency_loss",
    "compute_v8_tcr_infonce_loss",
    "evaluate_v8_apc_contrast_suite",
    "evaluate_v8_cysteine_debiasing_gate",
    "evaluate_v8_structural_registers",
    "heteroscedastic_tobit_loss",
    "resolve_v8_progressive_stage",
    "train_step_v8",
    "v8_stage_grad_norms",
]
