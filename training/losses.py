"""Primary chunk loss, Tobit/interval NLL, batch planning, and fast peptide MS loss for PrestoV8."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from typing import Any, NamedTuple, Sequence

import torch
from torch.nn import functional as F

from ..data.ectodomain import ReceptorInput
from ..data.modular import ENDPOINTS, Observation
from ..models.execution_policy import TrainingExecutionPlan
from ..models.presto import (
    Presto as PrestoV8,
    resolve_binding_output_head,
    resolve_stability_output_head,
)
from .famo import FAMOBalancer
from .helpers import (
    _AFFINITY_EPS,
    _ELUTION_EPS,
    _MS_DETECT_EPS,
    _PROCESSING_EPS,
    _STABILITY_CELSIUS_EPS,
    _STABILITY_CELSIUS_SCALE,
    _STABILITY_EPS,
    _TAP_QUANT_EPS,
    _count_eligible_infonce_bags,
    _count_eligible_pair_groups,
    _dock_host_keys,
    _in_bag_listwise_infonce_terms,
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


def _pearson_penalty(p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    y_c = y - y.mean()
    var_y = y_c.pow(2).sum()
    # Branchless GPU variance guard (zero per-group .item() CUDA sync stalls!)
    is_valid = (var_y >= 1e-6).to(dtype=torch.float32)
    p_c = p - p.mean()
    denom = torch.sqrt(p_c.pow(2).sum().clamp_min(1e-6) * var_y.clamp_min(1e-6))
    corr = (p_c * y_c).sum() / denom
    return (1.0 - corr) * is_valid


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
        terms.append(_pearson_penalty(p, y))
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
    ms: _MSPlan
    nk_rank_groups: int
    nk_xrec_groups: int
    nk_corr_groups: int
    tc_w: float
    tc_rank_groups: int
    dock_n: int
    core_align_n: int
    binder_ent_n: int
    total_cands: int
    family_weights: dict[str, float]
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


def _family_weights(active: Sequence[str], fixed: Mapping[str, float] | None) -> dict[str, float]:
    """One normalization for every chunk and the separate shared-bank pass."""
    if fixed is None:
        return {family: 1.0 / len(active) for family in active}
    known = [family for family in active if family in fixed]
    other = [family for family in active if family not in fixed]
    total = sum(fixed[family] for family in known)
    weights = {family: fixed[family] / total for family in known} if total > 0 else {}
    weights.update({family: 0.25 / len(other) for family in other})
    return weights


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
    return sum(_has_variation(ys) for ys in by_g.values())


def _has_variation(values: Sequence[float]) -> bool:
    if len(values) < 3:
        return False
    mean = sum(values) / len(values)
    return sum((v - mean) ** 2 for v in values) >= 1e-6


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


def _affinity_rank_groups(
    row: Observation, bounds: tuple[float, float]
) -> tuple[tuple[Any, ...], tuple[Any, ...]] | None:
    """One eligibility rule for batch planning, atomic packing and ranking."""
    if row.endpoint == "affinity_mixed" or row.qualifier != "=" or any(map(math.isfinite, bounds)):
        return None
    study = _study_scope_key(row)
    if not study:
        return None
    head = resolve_binding_output_head(row.endpoint, row.assay_method)
    return (_mhc_bag_identity(row), head, study), (row.peptide, head, study)


@dataclass
class _AffinityColumns:
    """Indices address the input chunk. Ranking keys align with quantitative targets."""

    indices: list[int] = field(default_factory=list)
    targets: list[float] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)
    qualifiers: list[int] = field(default_factory=list)
    lower: list[float] = field(default_factory=list)
    upper: list[float] = field(default_factory=list)
    within: list[tuple[Any, ...] | None] = field(default_factory=list)
    across: list[tuple[Any, ...] | None] = field(default_factory=list)
    binary_indices: list[int] = field(default_factory=list)
    binary_targets: list[float] = field(default_factory=list)
    binary_weights: list[float] = field(default_factory=list)

    def append(self, index: int, row: Observation, weight: float) -> None:
        target = observation_target(row)
        if row.endpoint == "qualitative_binding":
            self.binary_indices.append(index)
            self.binary_targets.append(target)
            self.binary_weights.append(weight)
            return
        bounds = _observation_interval_bounds(row)
        qualifier = _qualifier_code(row.qualifier)
        groups = _affinity_rank_groups(row, bounds)
        self.indices.append(index)
        self.targets.append(target)
        self.weights.append(weight)
        self.qualifiers.append(qualifier)
        self.lower.append(bounds[0])
        self.upper.append(bounds[1])
        self.within.append(groups[0] if groups else None)
        self.across.append(groups[1] if groups else None)

    def loss(
        self,
        mu: torch.Tensor,
        log_var: torch.Tensor,
        *,
        reg_denom: float,
        qual_denom: float,
        pair_groups: int,
        xal_groups: int,
        pairwise_weight: float,
        tobit_beta_nll: float,
    ) -> torch.Tensor | None:
        """Compute contributions using the full batch's family denominators."""
        parts: list[torch.Tensor] = []
        if self.indices and reg_denom > 0.0:
            idx = torch.tensor(self.indices, dtype=torch.long, device=mu.device)
            pred = mu.index_select(0, idx)
            target = mu.new_tensor(self.targets)
            bounded = any(map(math.isfinite, self.lower)) or any(map(math.isfinite, self.upper))
            nll = heteroscedastic_tobit_loss(
                pred,
                log_var.index_select(0, idx),
                target,
                torch.tensor(self.qualifiers, dtype=torch.long, device=mu.device),
                target_low=mu.new_tensor(self.lower) if bounded else None,
                target_high=mu.new_tensor(self.upper) if bounded else None,
                beta_nll=float(tobit_beta_nll),
            )
            parts.append(_weighted_sum_over(nll, mu.new_tensor(self.weights), reg_denom))
            if pairwise_weight > 0.0:
                for keys, count in ((self.within, pair_groups), (self.across, xal_groups)):
                    if count:
                        rank, _ = _pairwise_rank_terms(pred, target, keys)
                        if rank is not None:
                            parts.append(float(pairwise_weight) * (rank / float(count)))
        if self.binary_indices and qual_denom > 0.0:
            idx = torch.tensor(self.binary_indices, dtype=torch.long, device=mu.device)
            bce = F.binary_cross_entropy_with_logits(
                mu.index_select(0, idx), mu.new_tensor(self.binary_targets), reduction="none"
            )
            parts.append(_weighted_sum_over(bce, mu.new_tensor(self.binary_weights), qual_denom))
        return torch.stack(parts).sum() if parts else None


def _response_group(row: Observation) -> tuple[Any, ...] | None:
    if not row.mhc:
        return None
    family = row.tcell_track.family if row.tcell_track is not None else row.endpoint
    key = (_mhc_bag_identity(row), family)
    study = _study_scope_key(row)
    return (*key, study) if study else key


def _ms_group(row: Observation) -> tuple[str, ...] | None:
    """Exactly the scope used by both loss paths and the atomic packer."""
    if row.value is None:
        return None
    if row.endpoint.startswith("ms_quantity:"):
        return (row.source, _row_sample_group_token(row) or row.source, row.endpoint)
    if row.endpoint in _MS_DETECT_EPS and (row.provenance or {}).get("ms1_intensity_z") is not None:
        return (row.source,)
    return None


class _Target(NamedTuple):
    index: int
    value: float
    weight: float


@dataclass(frozen=True)
class _MSPlan:
    detect_weight: float
    mobility_weight: float
    correlations: frozenset[tuple[str, ...]]
    rt_groups: int

    @property
    def active(self) -> bool:
        return self.detect_weight > 0 or self.mobility_weight > 0 or bool(self.correlations)


@dataclass
class _MSTargets:
    """Use full-batch denominators even when evaluating a single chunk."""

    detection: list[_Target] = field(default_factory=list)
    mobility: list[_Target] = field(default_factory=list)
    grouped: dict[tuple[str, ...], list[_Target]] = field(default_factory=dict)

    def append(self, index: int, row: Observation, weight: float) -> None:
        if row.value is None:
            return
        group = _ms_group(row)
        if row.endpoint in _MS_DETECT_EPS:
            self.detection.append(_Target(index, observation_target(row), weight))
            if group is None:
                return
            target = float((row.provenance or {})["ms1_intensity_z"])
        else:
            target = float(row.value)
        item = _Target(index, target, weight)
        if row.endpoint == "ms_quantity:ion_mobility":
            self.mobility.append(item)
        if group is not None:
            self.grouped.setdefault(group, []).append(item)

    def plan(self) -> _MSPlan:
        eligible = frozenset(
            k for k, group in self.grouped.items() if _has_variation([r.value for r in group])
        )
        return _MSPlan(
            sum(r.weight for r in self.detection),
            sum(r.weight for r in self.mobility),
            eligible,
            sum(_is_rt_group(k) for k in eligible),
        )

    def loss(self, mu: torch.Tensor, plan: _MSPlan) -> torch.Tensor | None:
        parts: list[torch.Tensor] = []
        for items, total, binary in (
            (self.detection, plan.detect_weight, True),
            (self.mobility, plan.mobility_weight, False),
        ):
            if not items or total <= 0:
                continue
            indices, values, weights = zip(*items, strict=True)
            p = mu[torch.tensor(indices, device=mu.device)]
            y = mu.new_tensor(values)
            terms = (
                F.binary_cross_entropy_with_logits(p, y, reduction="none")
                if binary
                else 15.0 * F.smooth_l1_loss(p, y, reduction="none", beta=0.02)
            )
            parts.append(_weighted_sum_over(terms, mu.new_tensor(weights), total))

        # Correlation and the RT scale anchor must cover the same eligible runs.
        correlations: list[torch.Tensor] = []
        anchors: list[torch.Tensor] = []
        for key, group in self.grouped.items():
            if key not in plan.correlations:
                continue
            indices, values, _ = zip(*group, strict=True)
            p = mu.index_select(0, torch.tensor(indices, device=mu.device))
            correlations.append(_pearson_penalty(p, mu.new_tensor(values)))
            if _is_rt_group(key):
                std = p.var(unbiased=False).clamp_min(1e-6).sqrt()
                anchors.append(p.mean().square() + (std - 1).square())
        if correlations:
            parts.append(0.5 * (torch.stack(correlations).sum() / len(plan.correlations)))
        if anchors:
            parts.append(0.05 * torch.stack(anchors).sum() / plan.rt_groups)
        return torch.stack(parts).sum() if parts else None


def _is_rt_group(key: tuple[str, ...]) -> bool:
    return len(key) == 3 and key[-1] == "ms_quantity:retention_time"


class _AbundanceTarget(NamedTuple):
    index: int
    value: float
    weight: float
    qualifier: int
    group: tuple[Any, ...]


@dataclass
class _AbundanceTargets:
    """Calibrated, rankable and censored subsets share a single inclusion rule."""

    calibrated: list[_AbundanceTarget] = field(default_factory=list)
    ranked: list[_AbundanceTarget] = field(default_factory=list)
    detection: list[_AbundanceTarget] = field(default_factory=list)

    def append(self, index: int, row: Observation, weight: float) -> None:
        assert row.value is not None
        item = _AbundanceTarget(
            index,
            float(row.value),
            weight,
            _qualifier_code(row.qualifier),
            _quant_abund_group_key(row),
        )
        cellular = row.endpoint.startswith("cellular_quantity:")
        if cellular or (row.provenance or {}).get("calibrated_tobit"):
            self.calibrated.append(item)
        if cellular or item.qualifier == 0:
            self.ranked.append(item)
        if not cellular:
            self.detection.append(item)

    def loss(self, mu: torch.Tensor, lv: torch.Tensor, plan: _V8BatchPlan) -> torch.Tensor | None:
        parts: list[torch.Tensor] = []
        if self.calibrated and plan.qabund_cal_w > 0:
            indices, values, weights, quals, _ = zip(*self.calibrated, strict=True)
            ii = torch.tensor(indices, device=mu.device)
            terms = heteroscedastic_tobit_loss(
                mu.index_select(0, ii),
                lv.index_select(0, ii),
                mu.new_tensor(values),
                torch.tensor(quals, device=mu.device, dtype=torch.long),
            )
            parts.append(_weighted_sum_over(terms, mu.new_tensor(weights), plan.qabund_cal_w))
        if self.ranked and (plan.qabund_corr_groups or plan.qabund_rank_groups):
            ids, y, _, _, keys = zip(*self.ranked, strict=True)
            p = mu[torch.tensor(ids, device=mu.device)]
            targets = mu.new_tensor(y)
            if plan.qabund_corr_groups:
                corr, _ = _within_study_pearson_terms(p, targets, keys)
                if corr is not None:
                    parts.append(corr / plan.qabund_corr_groups)
            if plan.qabund_rank_groups:
                rank, _ = _pairwise_rank_terms(p, targets, keys)
                if rank is not None:
                    parts.append(0.5 * (rank / plan.qabund_rank_groups))
        if self.detection and plan.qabund_lod_groups:
            ids, _, _, quals, keys = zip(*self.detection, strict=True)
            lod, _ = _implied_lod_margin_terms(
                mu[torch.tensor(ids, device=mu.device)], quals, keys, margin=0.75
            )
            if lod is not None:
                parts.append(0.5 * (lod / plan.qabund_lod_groups))
        return torch.stack(parts).sum() if parts else None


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
    elut_w = tc_w = 0.0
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

    abundance = _AbundanceTargets()
    ms_targets = _MSTargets()

    nk_y: list[float] = []
    nk_g: list[tuple[Any, ...] | None] = []
    nk_xrec_g: list[tuple[Any, ...] | None] = []

    tc_y: list[float] = []
    tc_g: list[tuple[Any, ...] | None] = []

    for idx, row in enumerate(rows):
        if row.value is None:
            continue
        prov = row.provenance or {}
        w = _row_precision_weight(row)
        ep = row.endpoint

        if ep in _AFFINITY_EPS:
            y_t = observation_target(row)
            groups = _affinity_rank_groups(row, _observation_interval_bounds(row))
            is_c2 = _row_is_class_ii(row)
            aff_reg_w += w
            if is_c2:
                aff_reg_w_ii += w
            else:
                aff_reg_w_i += w
            if groups is not None:
                rg_k, xg_k = groups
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
        elif ep.startswith(("cellular_quantity:", "elution_quantity:")):
            abundance.append(idx, row, w)
        elif ep in _MS_DETECT_EPS or ep.startswith("ms_quantity:"):
            ms_targets.append(idx, row, w)
        elif ep in ("tcell_response", "tcr_binding", "tcr_response"):
            if ep == "tcr_binding" and skip_pos_tcr_bind_bce:
                pass
            else:
                tc_w += w
                tc_y.append(observation_target(row))
                tc_g.append(_response_group(row))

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
    qabund_cal_w = sum(r.weight for r in abundance.calibrated)
    qa_y = [r.value for r in abundance.ranked]
    qa_g = [r.group for r in abundance.ranked]
    qa_rg = _count_eligible_pair_groups(qa_y, qa_g)
    qa_cg = _count_corr_groups(qa_y, qa_g)
    qa_lg = _count_lod_groups(
        [r.qualifier for r in abundance.detection], [r.group for r in abundance.detection]
    )
    ms = ms_targets.plan()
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
    if ms.active:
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
        ms=ms,
        nk_rank_groups=nk_rg,
        nk_xrec_groups=nk_xg,
        nk_corr_groups=nk_cg,
        tc_w=tc_w,
        tc_rank_groups=_count_eligible_pair_groups(tc_y, tc_g, min_diff=0.5),
        dock_n=dock_n,
        core_align_n=core_align_n,
        binder_ent_n=binder_ent_n,
        total_cands=total_cands,
        family_weights=_family_weights(active, fixed_w),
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
        elif ep in _AFFINITY_EPS and r.value is not None:
            groups = _affinity_rank_groups(r, _observation_interval_bounds(r))
            if groups is not None:
                keys.append(("aff_r", *groups[0]))
                keys.append(("aff_x", *groups[1]))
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
        elif ep in _MS_DETECT_EPS or ep.startswith("ms_quantity:"):
            if (ms_key := _ms_group(r)) is not None:
                keys.append(("ms", *ms_key))
        elif ep in ("tcell_response", "tcr_binding", "tcr_response") and r.value is not None:
            if (tc_key := _response_group(r)) is not None:
                keys.append(("tc_r", *tc_key))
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


def _compute_shared_bank_elution_terms(
    pos_mu: torch.Tensor,
    sb_out: Mapping[str, torch.Tensor],
    *,
    neg_focal_gamma: float,
    elution_listwise_weight: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute shared-bank negative BCE sum and optional listwise InfoNCE (Phase-A & Phase-B)."""
    valid_sb = sb_out["pos_neg_valid"]
    # Mask before nonlinear operations. Multiplication by zero cannot remove NaNs.
    neg_mu = sb_out["neg_obs_logits"].float().masked_fill(~valid_sb, 0.0)
    w_neg_sb = sb_out["pos_neg_weight"].float().masked_fill(~valid_sb, 0.0)
    neg_bce_sb = F.binary_cross_entropy_with_logits(
        neg_mu, torch.zeros_like(neg_mu), reduction="none"
    )
    if neg_focal_gamma > 0.0:
        neg_prob_sb = torch.sigmoid(neg_mu.detach()).clamp_min(1e-4)
        neg_bce_sb = neg_bce_sb * (neg_prob_sb ** float(neg_focal_gamma))
    k_neg_sb = max(1, int(neg_mu.size(1)))
    sb_bce_scale = 8.0 / max(8.0, float(k_neg_sb))
    neg_bce_sum = (neg_bce_sb * w_neg_sb * sb_bce_scale).sum()
    sb_infonce: torch.Tensor | None = None
    if elution_listwise_weight > 0.0:
        has_any_sb = valid_sb.any(dim=1)
        if bool(has_any_sb.any().item()):
            all_logits_sb = torch.cat(
                [pos_mu.float().unsqueeze(1), neg_mu.masked_fill(~valid_sb, -torch.inf)],
                dim=1,
            )
            sel_l = all_logits_sb[has_any_sb].float()
            sb_infonce = F.cross_entropy(
                sel_l,
                torch.zeros(sel_l.size(0), dtype=torch.long, device=sel_l.device),
            ).to(dtype=pos_mu.dtype)
    return neg_bce_sum, sb_infonce


@dataclass(frozen=True)
class ChunkResult:
    loss: torch.Tensor
    metrics: dict[str, float]
    main_out: dict[str, Any] | None
    replay_scores: torch.Tensor | None


def compute_training_chunk(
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
    sb_pair_chunk_size: int = 0,
    sb_pres_chunk_size: int = 0,
    sb_cand_budget: int | None = None,
    sb_skip_ckpt_budget: int | None = None,
    execution_plan: TrainingExecutionPlan | None = None,
    return_aux_cache: bool = False,
) -> ChunkResult:
    b = model.forward_batch(
        rows,
        receptors=receptors,
        compute_receptors=True,
        collated=collated_batch,
        return_shared_bank_cache=shared_bank_batch is not None,
        return_aux_cache=return_aux_cache,
        execution_plan=execution_plan,
    )
    replay_scores = None
    # Leave dense model activations in AMP, but construct targets and losses in FP32.
    mu: torch.Tensor = b["primary_mu"].float()
    lv: torch.Tensor = b["primary_log_var"].float()
    dev, dt = mu.device, mu.dtype

    affinity = _AffinityColumns()
    affinity_ii = _AffinityColumns() if plan.split_affinity_by_class else None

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

    abundance = _AbundanceTargets()
    ms_targets = _MSTargets()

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

        if ep in _AFFINITY_EPS or ep == "qualitative_binding":
            columns = affinity_ii if affinity_ii is not None and _row_is_class_ii(row) else affinity
            columns.append(idx, row, w)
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
        elif ep.startswith(("cellular_quantity:", "elution_quantity:")):
            abundance.append(idx, row, w)
        elif ep in _MS_DETECT_EPS or ep.startswith("ms_quantity:"):
            ms_targets.append(idx, row, w)
        elif ep in ("tcell_response", "tcr_binding", "tcr_response"):
            if ep == "tcr_binding" and plan.skip_positive_only_tcr_binding_bce:
                pass
            else:
                tc_i.append(idx)
                tc_y.append(observation_target(row))
                tc_w.append(w)
                tc_g.append(_response_group(row))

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

    if affinity_ii is not None:
        a1 = affinity.loss(
            mu,
            lv,
            reg_denom=plan.aff_reg_w_i,
            qual_denom=plan.qual_w_i,
            pair_groups=plan.aff_pair_groups_i,
            xal_groups=plan.aff_xal_groups_i,
            pairwise_weight=quant_pairwise_weight,
            tobit_beta_nll=tobit_beta_nll,
        )
        a2 = affinity_ii.loss(
            mu,
            lv,
            reg_denom=plan.aff_reg_w_ii,
            qual_denom=plan.qual_w_ii,
            pair_groups=plan.aff_pair_groups_ii,
            xal_groups=plan.aff_xal_groups_ii,
            pairwise_weight=quant_pairwise_weight,
            tobit_beta_nll=tobit_beta_nll,
        )
        if a1 is not None:
            fam_contribs["affinity_i"] = a1
            metric_tensors["loss_affinity_i"] = a1
        if a2 is not None:
            fam_contribs["affinity_ii"] = a2
            metric_tensors["loss_affinity_ii"] = a2
        # Family losses use full-batch denominators. Keep the class average on
        # that same basis even when a microbatch contains only one class.
        parts = [a for a in (a1, a2) if a is not None]
        if parts:
            n_classes = sum(f in plan.family_weights for f in ("affinity_i", "affinity_ii"))
            metric_tensors["loss_affinity"] = torch.stack(parts).sum() / n_classes
    else:
        a_all = affinity.loss(
            mu,
            lv,
            reg_denom=plan.aff_reg_w,
            qual_denom=plan.qual_w,
            pair_groups=plan.aff_pair_groups,
            xal_groups=plan.aff_xal_groups,
            pairwise_weight=quant_pairwise_weight,
            tobit_beta_nll=tobit_beta_nll,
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
            replay_scores = sb_out["pair_max_pres_logit"].detach()
            pos_idx_sb = sb_out["pos_row_indices"]
            pos_mu_sb = mu.index_select(0, pos_idx_sb)
            sb_neg_bce_sum, sb_infonce = _compute_shared_bank_elution_terms(
                pos_mu_sb,
                sb_out,
                neg_focal_gamma=neg_focal_gamma,
                elution_listwise_weight=elution_listwise_weight,
            )
            eff_denom = max(1e-6, float(plan.elut_w_eff))
            e_loss = ((bce * w_t).sum() + sb_neg_bce_sum) / eff_denom
            if sb_infonce is not None:
                e_loss = e_loss + float(elution_listwise_weight) * sb_infonce.to(dtype=dt)
                metric_tensors["loss_sb_infonce"] = sb_infonce.to(dtype=dt)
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

    abundance_loss = abundance.loss(mu, lv, plan)
    if abundance_loss is not None:
        fam_contribs["quant_abundance"] = abundance_loss
        metric_tensors["loss_quant_abundance"] = abundance_loss

    ms_loss = ms_targets.loss(mu, plan.ms)
    if ms_loss is not None:
        fam_contribs["ms_detect"] = ms_loss
        metric_tensors["loss_ms_detect"] = ms_loss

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
    for family, weight in plan.family_weights.items():
        if family in fam_contribs:
            total = total + weight * fam_contribs[family]

    if dock_contrib is not None:
        dw = (
            float(plan.fixed_famo_weights["docking"])
            if (plan.fixed_famo_weights is not None and "docking" in plan.fixed_famo_weights)
            else float(docking_loss_weight)
        )
        total = total + dw * dock_contrib

    # Unthrottled direct MS physics gradient onto isolated MS encoder/adapter (0 flyability leak!)
    if (
        float(ms_physics_direct_weight) > 0.0
        and "ms_detect" in fam_contribs
        and bool(model.config.has_isolated_ms_flyability)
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
    return ChunkResult(total, metrics, b if return_aux_cache else None, replay_scores)


def _compute_v8_chunk(
    model: PrestoV8, rows: Sequence[Observation], plan: _V8BatchPlan, **kwargs: Any
) -> tuple[torch.Tensor, dict[str, float]]:
    """Keep the two-value interface for standalone loss callers."""
    result = compute_training_chunk(model, rows, plan, **kwargs)
    return result.loss, result.metrics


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
    targets = _MSTargets()
    for idx, row in enumerate(rows):
        if row.value is not None:
            targets.append(idx, row, _row_precision_weight(row))
    loss = targets.loss(mu, targets.plan())
    if loss is None:
        return None, {}
    return loss, _finalize_aux_metrics(
        {"loss_fast_peptide_ms": loss.detach(), "fast_peptide_ms_n": float(len(rows))},
        defer_metric_sync=defer_metric_sync,
    )
