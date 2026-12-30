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

from dataclasses import dataclass, replace
import math
from typing import Any, Sequence

import torch
from torch.nn import functional as F

from ..data.ectodomain import ReceptorInput, resolve_receptor
from ..data.modular import (
    Component,
    ContextAssertion,
    Exposure,
    MHCInput,
    Observation,
    observation_target,
)
from ..models.presto_v6 import PrestoV6, resolve_row_immune_species
from .allele_swap import AlleleSwapGroup, flatten_allele_swap_pairs
from .apc_contrasts import QUANT_CONTRAST_KEY
from .famo import FAMOBalancer

_AFFINITY_EPS = frozenset({"ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50", "affinity_mixed"})
_STABILITY_EPS = frozenset({"half_life", "koff", "kon", "tm", "td50"})
_STABILITY_CELSIUS_EPS = frozenset({"tm", "td50"})
_STABILITY_CELSIUS_SCALE = 0.1  # 10 C == 1.0 log10 unit in SmoothL1 loss
_SUSPECT_STABILITY_STUDY_SUBSTRS = ("1014192", "1014194")
# Verified zero-overlap IEDB assay_iri numeric range for 1014192/1014194 (~60x hrs-as-min)
_SUSPECT_STABILITY_ASSAY_ID_MIN = 1621688
_SUSPECT_STABILITY_ASSAY_ID_MAX = 1630645
_PROCESSING_EPS = frozenset(
    {
        "digest_observation",
        "proteasome_observation",
        "elution_processing_observation",
        "tap_transport",
    }
)
_TAP_QUANT_EPS = frozenset({"tap_ic50"})
_ELUTION_EPS = frozenset({"elution_observation", "untyped_mhc_ms_observation"})
_MS_DETECT_EPS = frozenset({"bulk_observation", "ms_response"})


def is_unit_suspect_stability_row(row: Observation) -> bool:
    """Detect unit-suspect stability studies (#1142 IEDB 1014192/1014194 & #1243 reviews).

    Checks explicit ``unit_qc_flag`` / ``unit_review_status`` (``unit_suspect_*``), study /
    reference provenance strings, AND the verified zero-overlap IEDB ``assay_iri`` ID range
    ``[1621688, 1630645]`` (for legacy shards where missing PMIDs collapsed ``study_id``).
    """
    if row.endpoint not in ("half_life", "koff", "kon", "tm", "td50"):
        return False
    prov = row.provenance or {}
    for flag_k in ("unit_review_status", "unit_qc_flag"):
        if str(prov.get(flag_k) or "").startswith("unit_suspect_"):
            return True
    if row.endpoint != "half_life":
        return False
    raw_obj = prov.get("raw_record")
    raw: dict[str, Any] = raw_obj if isinstance(raw_obj, dict) else {}
    for k in ("study_id", "study", "reference_id", "reference_iri"):
        val = prov.get(k)
        if val is None:
            val = raw.get(k)
        if val is not None:
            s = str(val)
            if any(tok in s for tok in _SUSPECT_STABILITY_STUDY_SUBSTRS):
                return True
    airi = prov.get("assay_iri") or raw.get("assay_iri")
    if airi is not None:
        tail = str(airi).rstrip("/").rsplit("/", 1)[-1]
        if tail.isdigit():
            aid = int(tail)
            if _SUSPECT_STABILITY_ASSAY_ID_MIN <= aid <= _SUSPECT_STABILITY_ASSAY_ID_MAX:
                return True
    return False


def build_v6_param_groups(
    model: PrestoV6,
    *,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    scalar_lr_mult: float = 8.0,
    pocket_lr_mult: float = 2.5,
    pocket_weight_decay: float = 0.0,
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
        "hl_detector_bias",
        "b2m_assembly_suppress_raw",
        "ciita_class2_suppress_raw",
        "tap_indep_barrier_raw",
        "geom_route_prior_raw",
        "qual_temp_raw",
        "qual_cutoff",
        "tm_slope_raw",
        "tm_intercept",
        "td50_offset",
        "ip_koff_recovery_raw",
        "track_offsets",
        "koff_head.bias",
        "kd_head.bias",
        "hl_bias",
        "hl_kd_slope_raw",
        "reg_beta_raw",
        "kon_head.bias",
        "mm_aff_w",
        "mm_stab_w",
        "mm_bias",
        "family_pres_w",
        "family_exog_aff_w",
        "family_stab_w",
        "func_pres_w",
        "func_exog_aff_w",
        "func_bias",
        "destructive_weight_raw",
        "endo_destructive_weight_raw",
        "pathway_flux_suppress_raw",
        "signal_nterm_bonus",
        "empty_a_cost_raw",
        "empty_f_cost_raw",
        "ctx_direct",
        "apc_proc_direct",
        "aff_lin_w",
        "aff_sat_gain",
        "aff_sat_slope",
        "aff_sat_center",
        "hl_kd_center",
        "hl_edit_center",
        "hl_surf_w",
        "ctx_hl_direct",
        "yeast_slope_raw",
        "yeast_bias",
        "quant_abund_slope_raw",
        "quant_abund_bias",
        "proc_yield_slope_raw",
        "proc_yield_bias",
        "ms1_cont_slope_raw",
        "ms1_cont_bias",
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
                "weight_decay": pocket_weight_decay,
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
    return resolve_row_immune_species(row)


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


UNIFIED_FAMO_FAMILIES: tuple[str, ...] = (
    "elution",
    "affinity",
    "yeast_continuous",
    "stability",
    "processing",
    "quant_abundance",
    "ms_detect",
    "nk_receptor",
    "tcell",
    "docking",
    "apc_contrast",
)


@dataclass(frozen=True)
class _BatchDenominatorPlan:
    """Exact full-batch denominators & active family counts for microbatch parity."""

    aff_reg_w: float
    qual_w: float
    aff_pair_groups: int
    aff_xal_groups: int
    yeast_w: float
    yeast_pair_groups: int
    yeast_xal_groups: int
    stab_w: float
    stab_pair_groups: int
    proc_w: float
    proc_yield_w: float
    elut_w: float
    elut_infonce_bags: int
    elut_obs_n: int
    elut_cand_n: int
    qabund_w: float
    qabund_pair_groups: int
    msdet_w: float
    msdet_cont_w: float
    nk_w: float
    nk_pair_groups: int
    nk_xrec_groups: int
    tc_w: float
    tc_rank_groups: int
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
    yeast_w = 0.0
    stab_w = 0.0
    proc_w = 0.0
    proc_yield_w = 0.0
    elut_w = 0.0
    elut_obs_n = 0
    elut_cand_n = 0
    qabund_w = 0.0
    msdet_w = 0.0
    msdet_cont_w = 0.0
    nk_w = 0.0
    tc_w = 0.0
    dock_n = 0

    aff_ex_y: list[float] = []
    aff_ex_g: list[tuple[Any, ...] | None] = []
    aff_xal_g: list[tuple[Any, ...] | None] = []
    yeast_ex_y: list[float] = []
    yeast_ex_g: list[tuple[Any, ...] | None] = []
    yeast_xal_g: list[tuple[Any, ...] | None] = []
    stab_ex_y: list[float] = []
    stab_ex_g: list[tuple[Any, ...] | None] = []
    qabund_y: list[float] = []
    qabund_g: list[tuple[Any, ...] | None] = []
    nk_y: list[float] = []
    nk_g: list[tuple[Any, ...] | None] = []
    nk_xrec_g: list[tuple[Any, ...] | None] = []
    tc_rank_y: list[float] = []
    tc_rank_g: list[tuple[Any, ...] | None] = []

    for row in rows:
        if row.value is None:
            continue
        prov = row.provenance or {}
        w = float(prov.get("loss_weight", 1.0))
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
                aff_xal_g.append((row.peptide, ep, det, study) if study is not None else None)
        elif ep == "qualitative_binding":
            qual_w += w
        elif ep.startswith("pmhc_quantity:nk_"):
            nk_w += w
            rec_k = ep.split("pmhc_quantity:nk_", 1)[1]
            y_t = float(row.value)
            nk_y.append(y_t)
            nk_g.append((row.source, rec_k, _mhc_bag_identity(row)))
            nk_xrec_g.append((row.source, row.peptide, _mhc_bag_identity(row)))
        elif ep.startswith("pmhc_quantity:"):
            yeast_w += w
            qc = _qualifier_code(row.qualifier)
            if qc == 0:
                y_t = float(row.value)
                yeast_ex_y.append(y_t)
                yeast_ex_g.append((ep, _mhc_bag_identity(row)))
                yeast_xal_g.append((ep, row.peptide))
        elif ep in _STABILITY_EPS:
            y_t = observation_target(row)
            y_scaled = y_t * _STABILITY_CELSIUS_SCALE if ep in _STABILITY_CELSIUS_EPS else y_t
            qc = _qualifier_code(row.qualifier)
            is_suspect = is_unit_suspect_stability_row(row)
            if not is_suspect:
                stab_w += w
            if qc == 0:
                stab_ex_y.append(y_scaled)
                det = row.assay_method.detector if row.assay_method else "unknown"
                if is_suspect:
                    stab_ex_g.append(("suspect_1014192_194", _mhc_bag_identity(row), ep, det))
                else:
                    stab_ex_g.append(("clean", _mhc_bag_identity(row), ep, det))
        elif ep in _PROCESSING_EPS:
            proc_w += w
            if prov.get("yield_z") is not None:
                proc_yield_w += w
        elif ep in _ELUTION_EPS:
            elut_w += w
            elut_obs_n += 1
            elut_cand_n += len(row.mhc)
        elif ep.startswith("elution_quantity:"):
            qabund_w += w
            qabund_y.append(float(row.value))
            qabund_g.append((ep, _mhc_bag_identity(row)))
        elif ep in _MS_DETECT_EPS:
            msdet_w += w
            if prov.get("ms1_intensity_z") is not None:
                msdet_cont_w += w
        elif ep == "tcell_response":
            tc_w += w
            if row.mhc:
                fam = (
                    row.tcell_track.family
                    if row.tcell_track is not None
                    else "soluble_factor_release"
                )
                tc_rank_y.append(observation_target(row))
                tc_rank_g.append((_mhc_bag_identity(row), fam))

        if (
            row.mhc
            and row.context.coreceptor in ("CD8", "CD4")
            and (ep != "tcell_response" or float(row.value) >= 0.5)
            and _dock_host_keys(row) is not None
        ):
            dock_n += 1

    stab_pair_groups = _count_eligible_pair_groups(stab_ex_y, stab_ex_g)
    active: list[str] = []
    if aff_reg_w > 0.0 or qual_w > 0.0:
        active.append("affinity")
    if yeast_w > 0.0:
        active.append("yeast_continuous")
    if stab_w > 0.0 or stab_pair_groups > 0:
        active.append("stability")
    if proc_w > 0.0:
        active.append("processing")
    if elut_w > 0.0:
        active.append("elution")
    if qabund_w > 0.0:
        active.append("quant_abundance")
    if msdet_w > 0.0:
        active.append("ms_detect")
    if nk_w > 0.0:
        active.append("nk_receptor")
    if tc_w > 0.0:
        active.append("tcell")

    fixed_w = dict(famo_balancer.weights()) if famo_balancer is not None else None
    return _BatchDenominatorPlan(
        aff_reg_w=aff_reg_w,
        qual_w=qual_w,
        aff_pair_groups=_count_eligible_pair_groups(aff_ex_y, aff_ex_g),
        aff_xal_groups=_count_eligible_pair_groups(aff_ex_y, aff_xal_g),
        yeast_w=yeast_w,
        yeast_pair_groups=_count_eligible_pair_groups(yeast_ex_y, yeast_ex_g),
        yeast_xal_groups=_count_eligible_pair_groups(yeast_ex_y, yeast_xal_g),
        stab_w=stab_w,
        stab_pair_groups=stab_pair_groups,
        proc_w=proc_w,
        proc_yield_w=proc_yield_w,
        elut_w=elut_w,
        elut_infonce_bags=_count_eligible_infonce_bags(rows),
        elut_obs_n=elut_obs_n,
        elut_cand_n=elut_cand_n,
        qabund_w=qabund_w,
        qabund_pair_groups=_count_eligible_pair_groups(qabund_y, qabund_g),
        msdet_w=msdet_w,
        msdet_cont_w=msdet_cont_w,
        nk_w=nk_w,
        nk_pair_groups=_count_eligible_pair_groups(nk_y, nk_g),
        nk_xrec_groups=_count_eligible_pair_groups(nk_y, nk_xrec_g),
        tc_w=tc_w,
        tc_rank_groups=_count_eligible_pair_groups(tc_rank_y, tc_rank_g, min_diff=0.5),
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

    # Union-Find over all comparison group keys so within-allele & cross-allele / cross-receptor
    # ranking pairs NEVER split across microbatch boundaries (exact Gate 1 parity!).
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

    key_owner: dict[Any, int] = {}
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
        elif ep in _AFFINITY_EPS and r.qualifier == "=" and r.value is not None:
            study = _study_scope_key(r)
            if study is not None:
                det = r.assay_method.detector if r.assay_method else "unknown"
                keys.append(("aff_rank", _mhc_bag_identity(r), ep, det, study))
                keys.append(("aff_xal", r.peptide, ep, det, study))
        elif ep.startswith("pmhc_quantity:nk_") and r.value is not None:
            rec_k = ep.split("pmhc_quantity:nk_", 1)[1]
            bm = _mhc_bag_identity(r)
            keys.append(("nk_rank", r.source, rec_k, bm))
            keys.append(("nk_xrec", r.source, r.peptide, bm))
        elif ep.startswith("pmhc_quantity:") and r.qualifier == "=" and r.value is not None:
            keys.append(("yeast_rank", ep, _mhc_bag_identity(r)))
            keys.append(("yeast_xal", ep, r.peptide))
        elif ep.startswith("elution_quantity:") and r.value is not None:
            keys.append(("qabund_rank", ep, _mhc_bag_identity(r)))
        elif ep in _STABILITY_EPS and r.qualifier == "=" and r.value is not None:
            cohort = "suspect_1014192_194" if is_unit_suspect_stability_row(r) else "clean"
            det = r.assay_method.detector if r.assay_method else "unknown"
            keys.append(("stab_rank", cohort, _mhc_bag_identity(r), ep, det))
        elif ep == "tcell_response" and r.value is not None and r.mhc:
            fam = r.tcell_track.family if r.tcell_track is not None else "soluble_factor_release"
            keys.append(("tc_rank", _mhc_bag_identity(r), fam))
        for k in keys:
            prev = key_owner.get(k)
            if prev is None:
                key_owner[k] = idx
            else:
                _union(prev, idx)

    comp_map: dict[int, list[Observation]] = {}
    for idx, r in enumerate(rows):
        comp_map.setdefault(_find(idx), []).append(r)
    atomic_groups = list(comp_map.values())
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
    tcell_rank_weight: float = 0.0,
    pres_residual_l2_weight: float = 0.0,
    ms_response_elution_l2_weight: float = 0.0,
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
    aff_xal_g: list[tuple[Any, ...] | None] = []
    qual_i: list[int] = []
    qual_y: list[float] = []
    qual_w: list[float] = []

    yeast_i: list[int] = []
    yeast_y: list[float] = []
    yeast_q: list[int] = []
    yeast_w: list[float] = []
    yeast_rank_g: list[tuple[Any, ...] | None] = []
    yeast_xal_g: list[tuple[Any, ...] | None] = []

    stab_reg_i: list[int] = []
    stab_reg_y: list[float] = []
    stab_reg_q: list[int] = []
    stab_reg_w: list[float] = []
    stab_reg_s: list[float] = []
    stab_rank_i: list[int] = []
    stab_rank_y: list[float] = []
    stab_rank_s: list[float] = []
    stab_rank_g: list[tuple[Any, ...] | None] = []
    stab_suspect_n = 0

    proc_i: list[int] = []
    proc_y: list[float] = []
    proc_w: list[float] = []
    proc_yield_i: list[int] = []
    proc_yield_y: list[float] = []
    proc_yield_w: list[float] = []

    elut_i: list[int] = []
    elut_y: list[float] = []
    elut_w: list[float] = []
    elut_focal: list[bool] = []
    elut_obs_i: list[int] = []

    qabund_i: list[int] = []
    qabund_y: list[float] = []
    qabund_w: list[float] = []
    qabund_rank_g: list[tuple[Any, ...] | None] = []

    msdet_i: list[int] = []
    msdet_y: list[float] = []
    msdet_w: list[float] = []
    msdet_cont_i: list[int] = []
    msdet_cont_y: list[float] = []
    msdet_cont_w: list[float] = []

    nk_i: list[int] = []
    nk_y: list[float] = []
    nk_w: list[float] = []
    nk_rank_g: list[tuple[Any, ...] | None] = []
    nk_xrec_g: list[tuple[Any, ...] | None] = []

    tc_i: list[int] = []
    tc_y: list[float] = []
    tc_w: list[float] = []
    tc_rank_g: list[tuple[Any, ...] | None] = []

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
        prov = row.provenance or {}
        w = float(prov.get("loss_weight", 1.0))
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
            aff_xal_g.append((row.peptide, ep, det, study) if study is not None else None)
        elif ep == "qualitative_binding":
            qual_i.append(idx)
            qual_y.append(observation_target(row))
            qual_w.append(w)
        elif ep.startswith("pmhc_quantity:nk_"):
            rec_k = ep.split("pmhc_quantity:nk_", 1)[1]
            nk_i.append(idx)
            nk_y.append(float(row.value))
            nk_w.append(w)
            nk_rank_g.append((row.source, rec_k, _mhc_bag_identity(row)))
            nk_xrec_g.append((row.source, row.peptide, _mhc_bag_identity(row)))
        elif ep.startswith("pmhc_quantity:"):
            qc = _qualifier_code(row.qualifier)
            yeast_i.append(idx)
            yeast_y.append(float(row.value))
            yeast_q.append(qc)
            yeast_w.append(w)
            yeast_rank_g.append((ep, _mhc_bag_identity(row)) if qc == 0 else None)
            yeast_xal_g.append((ep, row.peptide) if qc == 0 else None)
        elif ep in _STABILITY_EPS:
            y_t = observation_target(row)
            scale = _STABILITY_CELSIUS_SCALE if ep in _STABILITY_CELSIUS_EPS else 1.0
            qc = _qualifier_code(row.qualifier)
            is_suspect = is_unit_suspect_stability_row(row)
            if is_suspect:
                stab_suspect_n += 1
            else:
                stab_reg_i.append(idx)
                stab_reg_y.append(y_t * scale)
                stab_reg_q.append(qc)
                stab_reg_w.append(w)
                stab_reg_s.append(scale)
            if qc == 0:
                stab_rank_i.append(idx)
                stab_rank_y.append(y_t * scale)
                stab_rank_s.append(scale)
                cohort = "suspect_1014192_194" if is_suspect else "clean"
                det = row.assay_method.detector if row.assay_method else "unknown"
                stab_rank_g.append((cohort, _mhc_bag_identity(row), ep, det))
        elif ep in _PROCESSING_EPS:
            proc_i.append(idx)
            proc_y.append(observation_target(row))
            proc_w.append(w)
            if prov.get("yield_z") is not None:
                proc_yield_i.append(idx)
                proc_yield_y.append(float(prov["yield_z"]))
                proc_yield_w.append(w)
        elif ep in _ELUTION_EPS:
            elut_i.append(idx)
            elut_y.append(observation_target(row))
            elut_w.append(w)
            elut_focal.append(ep == "elution_observation")
            if ep == "elution_observation":
                elut_obs_i.append(idx)
        elif ep.startswith("elution_quantity:"):
            qabund_i.append(idx)
            qabund_y.append(float(row.value))
            qabund_w.append(w)
            qabund_rank_g.append((ep, _mhc_bag_identity(row)))
        elif ep in _MS_DETECT_EPS:
            msdet_i.append(idx)
            msdet_y.append(observation_target(row))
            msdet_w.append(w)
            if prov.get("ms1_intensity_z") is not None:
                msdet_cont_i.append(idx)
                msdet_cont_y.append(float(prov["ms1_intensity_z"]))
                msdet_cont_w.append(w)
        elif ep == "tcell_response":
            tc_i.append(idx)
            tc_y.append(observation_target(row))
            tc_w.append(w)
            if row.mhc:
                fam = (
                    row.tcell_track.family
                    if row.tcell_track is not None
                    else "soluble_factor_release"
                )
                tc_rank_g.append((_mhc_bag_identity(row), fam))
            else:
                tc_rank_g.append(None)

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
        if quant_pairwise_weight > 0.0 and (plan.aff_pair_groups > 0 or plan.aff_xal_groups > 0):
            exact_idx = [i for i, qq in enumerate(aff_reg_q) if qq == 0]
            if len(exact_idx) >= 2:
                ei = torch.tensor(exact_idx, dtype=torch.long, device=dev)
                p_ex = p.index_select(0, ei)
                y_ex = y.index_select(0, ei)
                if plan.aff_pair_groups > 0:
                    pr_sum, pr_cnt = _pairwise_rank_terms(
                        p_ex,
                        y_ex,
                        [aff_rank_g[i] for i in exact_idx],
                    )
                    if pr_sum is not None and pr_cnt > 0:
                        aff_parts.append(
                            float(quant_pairwise_weight) * (pr_sum / float(plan.aff_pair_groups))
                        )
                        metrics["aff_rank_groups"] = float(pr_cnt)
                if plan.aff_xal_groups > 0:
                    xa_sum, xa_cnt = _pairwise_rank_terms(
                        p_ex,
                        y_ex,
                        [aff_xal_g[i] for i in exact_idx],
                    )
                    if xa_sum is not None and xa_cnt > 0:
                        aff_parts.append(
                            float(quant_pairwise_weight) * (xa_sum / float(plan.aff_xal_groups))
                        )
                        metrics["aff_xal_groups"] = float(xa_cnt)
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

    # Continuous yeast-display intrinsic binding curves (exact + below_lod left-censored +
    # within-allele AND cross-allele pairwise rank)
    if yeast_i and plan.yeast_w > 0.0:
        p = prim[torch.tensor(yeast_i, dtype=torch.long, device=dev)]
        y = torch.tensor(yeast_y, device=dev, dtype=dt)
        q = torch.tensor(yeast_q, device=dev, dtype=torch.long)
        w_t = torch.tensor(yeast_w, device=dev, dtype=dt)
        y_parts = [_weighted_sum_over(_censored_smooth_l1_vec(p, y, q), w_t, plan.yeast_w)]
        if quant_pairwise_weight > 0.0 and (
            plan.yeast_pair_groups > 0 or plan.yeast_xal_groups > 0
        ):
            ex_i = [i for i, qq in enumerate(yeast_q) if qq == 0]
            if len(ex_i) >= 2:
                ei = torch.tensor(ex_i, dtype=torch.long, device=dev)
                p_ex = p.index_select(0, ei)
                y_ex = y.index_select(0, ei)
                if plan.yeast_pair_groups > 0:
                    pr_s, pr_c = _pairwise_rank_terms(p_ex, y_ex, [yeast_rank_g[i] for i in ex_i])
                    if pr_s is not None and pr_c > 0:
                        y_parts.append(
                            float(quant_pairwise_weight) * (pr_s / float(plan.yeast_pair_groups))
                        )
                if plan.yeast_xal_groups > 0:
                    xa_s, xa_c = _pairwise_rank_terms(p_ex, y_ex, [yeast_xal_g[i] for i in ex_i])
                    if xa_s is not None and xa_c > 0:
                        y_parts.append(
                            float(quant_pairwise_weight) * (xa_s / float(plan.yeast_xal_groups))
                        )
        fam_contribs["yeast_continuous"] = torch.stack(y_parts).sum()
        metrics["loss_yeast_continuous"] = float(fam_contribs["yeast_continuous"].detach().item())

    # Stability family (clean unit-converted censored Smooth-L1 w/ Celsius scaling +
    # cohort-isolated pairwise rank; unit-suspect 1014192/1014194 strictly rank-only)
    if stab_suspect_n > 0:
        metrics["stab_suspect_quarantined"] = float(stab_suspect_n)
    stab_parts: list[torch.Tensor] = []
    if stab_reg_i and plan.stab_w > 0.0:
        p = prim[torch.tensor(stab_reg_i, dtype=torch.long, device=dev)]
        s_t = torch.tensor(stab_reg_s, device=dev, dtype=dt)
        y = torch.tensor(stab_reg_y, device=dev, dtype=dt)
        q = torch.tensor(stab_reg_q, device=dev, dtype=torch.long)
        w_t = torch.tensor(stab_reg_w, device=dev, dtype=dt)
        stab_parts.append(
            _weighted_sum_over(_censored_smooth_l1_vec(p * s_t, y, q), w_t, plan.stab_w)
        )
    if quant_pairwise_weight > 0.0 and plan.stab_pair_groups > 0 and len(stab_rank_i) >= 2:
        p_r = prim[torch.tensor(stab_rank_i, dtype=torch.long, device=dev)]
        s_r = torch.tensor(stab_rank_s, device=dev, dtype=dt)
        y_r = torch.tensor(stab_rank_y, device=dev, dtype=dt)
        pr_sum, pr_cnt = _pairwise_rank_terms(p_r * s_r, y_r, stab_rank_g)
        if pr_sum is not None and pr_cnt > 0:
            stab_parts.append(
                float(quant_pairwise_weight) * (pr_sum / float(plan.stab_pair_groups))
            )
            metrics["stab_rank_groups"] = float(pr_cnt)
    if stab_parts:
        s_loss = torch.stack(stab_parts).sum()
        fam_contribs["stability"] = s_loss
        metrics["loss_stability"] = float(s_loss.detach().item())

    # Processing family (Q1 binary cleavage/TAP + continuous yield/kinetics supervision!)
    if proc_i:
        p = prim[torch.tensor(proc_i, dtype=torch.long, device=dev)]
        y = torch.tensor(proc_y, device=dev, dtype=dt)
        w_t = torch.tensor(proc_w, device=dev, dtype=dt)
        p_loss = _weighted_sum_over(
            F.binary_cross_entropy_with_logits(p, y, reduction="none"), w_t, plan.proc_w
        )
        if proc_yield_i and plan.proc_yield_w > 0.0 and "proc_yield_z" in b["q1"]:
            py_p = b["q1"]["proc_yield_z"][torch.tensor(proc_yield_i, dtype=torch.long, device=dev)]
            py_y = torch.tensor(proc_yield_y, device=dev, dtype=dt)
            py_w = torch.tensor(proc_yield_w, device=dev, dtype=dt)
            p_loss = p_loss + 0.5 * _weighted_sum_over(
                F.smooth_l1_loss(py_p, py_y, reduction="none", beta=0.5), py_w, plan.proc_yield_w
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

    # Quantitative surface abundance family (bergseng DQ, pollock TMT, wu copies/cell)
    if qabund_i and plan.qabund_w > 0.0:
        p = prim[torch.tensor(qabund_i, dtype=torch.long, device=dev)]
        y = torch.tensor(qabund_y, device=dev, dtype=dt)
        w_t = torch.tensor(qabund_w, device=dev, dtype=dt)
        qa_loss = _weighted_sum_over(
            F.smooth_l1_loss(p, y, reduction="none", beta=0.5), w_t, plan.qabund_w
        )
        if quant_pairwise_weight > 0.0 and plan.qabund_pair_groups > 0 and len(qabund_i) >= 2:
            pr_s, pr_c = _pairwise_rank_terms(p, y, qabund_rank_g)
            if pr_s is not None and pr_c > 0:
                qa_loss = qa_loss + float(quant_pairwise_weight) * (
                    pr_s / float(plan.qabund_pair_groups)
                )
        fam_contribs["quant_abundance"] = qa_loss
        metrics["loss_quant_abundance"] = float(qa_loss.detach().item())

    # Isolated MS1 detectability family (ProteomeTools binary detection + continuous MS1 intensity!)
    if msdet_i:
        p = prim[torch.tensor(msdet_i, dtype=torch.long, device=dev)]
        y = torch.tensor(msdet_y, device=dev, dtype=dt)
        w_t = torch.tensor(msdet_w, device=dev, dtype=dt)
        m_loss = _weighted_sum_over(
            F.binary_cross_entropy_with_logits(p, y, reduction="none"), w_t, plan.msdet_w
        )
        if msdet_cont_i and plan.msdet_cont_w > 0.0 and "ms1_intensity_z" in b["q4"]:
            mc_p = b["q4"]["ms1_intensity_z"][
                torch.tensor(msdet_cont_i, dtype=torch.long, device=dev)
            ]
            mc_y = torch.tensor(msdet_cont_y, device=dev, dtype=dt)
            mc_w = torch.tensor(msdet_cont_w, device=dev, dtype=dt)
            m_loss = m_loss + 0.5 * _weighted_sum_over(
                F.smooth_l1_loss(mc_p, mc_y, reduction="none", beta=0.5), mc_w, plan.msdet_cont_w
            )
        fam_contribs["ms_detect"] = m_loss
        metrics["loss_ms_detect"] = float(m_loss.detach().item())

    # Sequence-conditioned NK receptor recognition family (NKG2A_CD94 vs NKG2C_CD94 on HLA-E!)
    if nk_i and plan.nk_w > 0.0:
        p = prim[torch.tensor(nk_i, dtype=torch.long, device=dev)]
        y = torch.tensor(nk_y, device=dev, dtype=dt)
        w_t = torch.tensor(nk_w, device=dev, dtype=dt)
        nk_loss = _weighted_sum_over(
            F.smooth_l1_loss(p, y, reduction="none", beta=0.5), w_t, plan.nk_w
        )
        if quant_pairwise_weight > 0.0 and len(nk_i) >= 2:
            if plan.nk_pair_groups > 0:
                pr_s, pr_c = _pairwise_rank_terms(p, y, nk_rank_g)
                if pr_s is not None and pr_c > 0:
                    nk_loss = nk_loss + float(quant_pairwise_weight) * (
                        pr_s / float(plan.nk_pair_groups)
                    )
            if plan.nk_xrec_groups > 0:
                xr_s, xr_c = _pairwise_rank_terms(p, y, nk_xrec_g)
                if xr_s is not None and xr_c > 0:
                    nk_loss = nk_loss + float(quant_pairwise_weight) * (
                        xr_s / float(plan.nk_xrec_groups)
                    )
        fam_contribs["nk_receptor"] = nk_loss
        metrics["loss_nk_receptor"] = float(nk_loss.detach().item())

    # T-cell family (BCE + optional within-(MHC, assay_family) pairwise ranking)
    if tc_i:
        p = prim[torch.tensor(tc_i, dtype=torch.long, device=dev)]
        y = torch.tensor(tc_y, device=dev, dtype=dt)
        w_t = torch.tensor(tc_w, device=dev, dtype=dt)
        t_loss = _weighted_sum_over(
            F.binary_cross_entropy_with_logits(p, y, reduction="none"), w_t, plan.tc_w
        )
        if tcell_rank_weight > 0.0 and plan.tc_rank_groups > 0 and len(tc_i) >= 2:
            tr_sum, tr_cnt = _pairwise_rank_terms(p, y, tc_rank_g, min_diff=0.5, margin=0.25)
            if tr_sum is not None and tr_cnt > 0:
                t_loss = t_loss + float(tcell_rank_weight) * (tr_sum / float(plan.tc_rank_groups))
                metrics["tc_rank_groups"] = float(tr_cnt)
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
        if plan.fixed_famo_weights is not None and "docking" in plan.fixed_famo_weights:
            dock_w = float(plan.fixed_famo_weights["docking"])
        else:
            dock_w = float(docking_loss_weight)
        total = total + dock_w * dock_contrib

    # Shortcut & MS-bias regularization (Codex 4B) with exact full-batch denominators!
    if pres_residual_l2_weight > 0.0 and elut_i and plan.elut_cand_n > 0:
        q23_c = b.get("q23_cands")
        row_spans = b.get("row_cand_spans") or ()
        if q23_c is not None and "pmhc_pres_res" in q23_c:
            elut_cand_idxs: list[int] = []
            for ri in elut_i:
                cs0, cs1 = row_spans[ri]
                elut_cand_idxs.extend(range(cs0, cs1))
            if elut_cand_idxs:
                ci_t = torch.tensor(elut_cand_idxs, dtype=torch.long, device=dev)
                pres_res = q23_c["pmhc_pres_res"].index_select(0, ci_t)
                elut_c = q23_c["elut_contact"].index_select(0, ci_t)
                reg_pres = (pres_res.pow(2) + 0.25 * elut_c.pow(2)).sum() / float(plan.elut_cand_n)
                total = total + float(pres_residual_l2_weight) * reg_pres
                metrics["loss_pres_res_l2"] = float(reg_pres.detach().item())

    if ms_response_elution_l2_weight > 0.0 and elut_i and plan.elut_obs_n > 0:
        ms_det = b["q4"]["ms_detectability"][torch.tensor(elut_i, dtype=torch.long, device=dev)]
        reg_ms = ms_det.pow(2).sum() / float(plan.elut_obs_n)
        total = total + float(ms_response_elution_l2_weight) * reg_ms
        metrics["loss_ms_elut_l2"] = float(reg_ms.detach().item())

    if not total.requires_grad:
        total = total.requires_grad_(True)
    metrics["loss_total"] = float(total.detach().item())
    return total, metrics


def _make_control_observation(row: Observation, contrast: dict[str, Any]) -> Observation:
    """Construct the paired biological control Observation for an ``apc_quantitative_contrast``."""
    ctx = row.context
    ctrl_comps = dict(ctx.components)
    for k, st in (contrast.get("control_components") or {}).items():
        if st in ("absent", "none", None):
            ctrl_comps.pop(str(k), None)
        elif isinstance(st, dict):
            ctrl_comps[str(k)] = Component(
                state=str(st.get("state") or "unknown"),
                activity=st.get("activity"),
                unit=st.get("unit"),
            )
        else:
            ctrl_comps[str(k)] = Component(state=str(st))
    ctrl_cyto = dict(ctx.cytokines)
    for k, st in (contrast.get("control_cytokines") or {}).items():
        if st in ("absent", "none", None):
            ctrl_cyto.pop(str(k), None)
        else:
            ctrl_cyto[str(k)] = Exposure(state=str(st))
    raw_ctrl_i = contrast.get("control_interventions")
    if isinstance(raw_ctrl_i, dict) and raw_ctrl_i:
        ctrl_interv = dict(ctx.interventions)
        for k, st in raw_ctrl_i.items():
            if st in ("absent", "none", None):
                ctrl_interv.pop(str(k), None)
            else:
                ctrl_interv[str(k)] = ContextAssertion(state=str(st))
    elif isinstance(raw_ctrl_i, dict):
        # Empty control_interventions={} denotes an unperturbed WT control arm
        # (matching training/apc_contrasts.py:_apply_apc_condition; fixes silent 0-delta bug).
        ctrl_interv = {}
    else:
        ctrl_interv = dict(ctx.interventions)
    ctrl_pw = dict(ctx.processing_pathways)
    for k, st in (contrast.get("control_pathways") or {}).items():
        if st in ("none", None):
            ctrl_pw.pop(str(k), None)
        else:
            ctrl_pw[str(k)] = ContextAssertion(state=str(st))
    ctrl_kwargs: dict[str, Any] = {
        "components": ctrl_comps,
        "component_overrides": {},
        "cytokines": ctrl_cyto,
        "cytokine_overrides": {},
        "interventions": ctrl_interv,
        "intervention_overrides": {},
        "processing_pathways": ctrl_pw,
        "pathway_overrides": {},
    }
    if "control_enzyme" in contrast:
        raw_enz = contrast.get("control_enzyme")
        ctrl_kwargs["enzyme"] = str(raw_enz) if raw_enz else None
    if "control_preparation" in contrast and isinstance(contrast.get("control_preparation"), dict):
        ctrl_kwargs["preparation"] = dict(contrast["control_preparation"])
        if isinstance(contrast.get("control_preparation_units"), dict):
            ctrl_kwargs["preparation_units"] = dict(contrast["control_preparation_units"])
    raw_ctrl_temp = contrast.get("control_temp_c", contrast.get("control_temperature_c"))
    if isinstance(raw_ctrl_temp, (int, float)) and math.isfinite(float(raw_ctrl_temp)):
        ctrl_prep = dict(ctrl_kwargs.get("preparation", ctx.preparation) or {})
        for tk in (
            "thermal_temp_c",
            "melt_temp_c",
            "temperature_c",
            "temp_c",
            "temperature",
            "temp",
        ):
            ctrl_prep.pop(tk, None)
        ctrl_prep["temp_c"] = float(raw_ctrl_temp)
        ctrl_kwargs["preparation"] = ctrl_prep
        if ctx.acquisition:
            ctrl_acq = {
                k: v
                for k, v in ctx.acquisition.items()
                if str(k).strip().lower()
                not in (
                    "thermal_temp_c",
                    "melt_temp_c",
                    "temperature_c",
                    "temp_c",
                    "temperature",
                    "temp",
                    "assay_temp",
                )
            }
            ctrl_kwargs["acquisition"] = ctrl_acq
        if ctx.observation:
            ctrl_obs = {
                k: v
                for k, v in ctx.observation.items()
                if str(k).strip().lower()
                not in (
                    "thermal_temp_c",
                    "melt_temp_c",
                    "temperature_c",
                    "temp_c",
                    "temperature",
                    "temp",
                    "assay_temp",
                )
            }
            ctrl_kwargs["observation"] = ctrl_obs
    # Clear perturbed-arm overrides so control represents the explicit control arm
    ctrl_ctx = replace(ctx, **ctrl_kwargs)
    raw_ctrl_mhc = contrast.get("control_mhc")
    if isinstance(raw_ctrl_mhc, (list, tuple)) and raw_ctrl_mhc:
        ctrl_mhc = tuple(
            m
            if isinstance(m, MHCInput)
            else MHCInput(
                groove1=str(m["groove1"]),
                groove2=str(m["groove2"]),
                stalk1=m.get("stalk1"),
                stalk2=m.get("stalk2"),
                mhc_class=str(m.get("mhc_class") or "I"),
                species1=m.get("species1"),
                species2=m.get("species2"),
            )
            for m in raw_ctrl_mhc
        )
        return replace(
            row,
            observation_id=f"{row.observation_id}:ctrl",
            mhc=ctrl_mhc,
            context=ctrl_ctx,
        )
    return replace(row, observation_id=f"{row.observation_id}:ctrl", context=ctrl_ctx)


def compute_v6_apc_contrast_loss(
    model: PrestoV6,
    contrast_rows: Sequence[Observation],
) -> tuple[torch.Tensor | None, dict[str, float]]:
    """Batched paired-control quantitative APC perturbation loss (Q1/Q2/Q3 identifiability).

    Supervises ``(log_n_surface(pert) - log_n_surface(ctrl)) / ln(2)`` (or Q1 ``log_j_avail``
    for MHC-free MAPP rows) against measured exact and censored ``target_log2_fc`` from
    Shapiro 2025 HAP1 CRISPR KOs, HLA-DM/DO ratios, ERAP1/2, TAPBPR, Stopfer hipMHC TMT,
    Morozov cell-free TAPBPR, and MAPP proteasome contrasts.
    """
    valid_pert: list[Observation] = []
    valid_ctrl: list[Observation] = []
    metas: list[dict[str, Any]] = []
    for row in contrast_rows:
        prov = row.provenance or {}
        c = prov.get(QUANT_CONTRAST_KEY)
        if not isinstance(c, dict):
            continue
        tgt = c.get("target_log2_fc")
        if tgt is None or not math.isfinite(float(tgt)):
            continue
        valid_pert.append(row)
        valid_ctrl.append(_make_control_observation(row, c))
        metas.append(c)

    if not valid_pert:
        return None, {}

    m = len(valid_pert)
    # Unblock kinetic-stability (log10_hl) gradients on paired chaperone/KO contrasts!
    b = model.forward_batch(valid_pert + valid_ctrl, compute_receptors=False, unblock_hl_grad=True)
    surf = b["row_log_n_surface"]
    q1_avail = b["q1"]["log_j_avail"]
    dev, dt = surf.device, surf.dtype

    use_q1 = torch.tensor(
        [
            (not r.mhc) or str(c.get("calibration_mode") or "") == "mapp_proteasome_relative"
            for r, c in zip(valid_pert, metas, strict=True)
        ],
        device=dev,
        dtype=torch.bool,
    )
    score_pert = torch.where(use_q1, q1_avail[:m], surf[:m])
    score_ctrl = torch.where(use_q1, q1_avail[m:], surf[m:])
    pred_fc = (score_pert - score_ctrl) / math.log(2.0)

    tgt_fc = torch.tensor([float(c["target_log2_fc"]) for c in metas], device=dev, dtype=dt)
    weights = torch.tensor(
        [max(0.0, float(c.get("weight", 1.0))) for c in metas], device=dev, dtype=dt
    )
    censor = [str(c.get("fc_censor_status") or "exact") for c in metas]

    # Center relative LFQ/MAPP plexes with >=2 exact rows to supervise selectivity without
    # conflating uncalibrated per-plex normalization offsets with absolute yield.
    plex_exact: dict[str, list[int]] = {}
    for i, c in enumerate(metas):
        cal = str(c.get("calibration_mode") or "")
        if censor[i] == "exact" and cal in (
            "lfq_relative",
            "dia_lfq_relative",
            "mapp_proteasome_relative",
        ):
            pid = str(c.get("plex_id") or c.get("dataset_id") or "")
            if pid:
                plex_exact.setdefault(pid, []).append(i)

    pred_adj = pred_fc.clone()
    tgt_adj = tgt_fc.clone()
    for idxs in plex_exact.values():
        if len(idxs) >= 2:
            ii = torch.tensor(idxs, dtype=torch.long, device=dev)
            pred_adj[ii] = pred_fc[ii] - pred_fc[ii].mean()
            tgt_adj[ii] = tgt_fc[ii] - tgt_fc[ii].mean()

    qual_codes = torch.tensor(
        [
            -1 if cs == "left_censored_loss" else (1 if cs == "right_censored_gain" else 0)
            for cs in censor
        ],
        device=dev,
        dtype=torch.long,
    )
    # Clamp target FC magnitude to [-6, 6] log2 so extreme censored caps don't explode gradients
    err = _censored_smooth_l1_vec(pred_adj, tgt_adj.clamp(-6.0, 6.0), qual_codes, beta=0.5)
    loss = (err * weights).sum() / weights.sum().clamp_min(1e-6)
    return loss, {
        "loss_apc_contrast": float(loss.detach().item()),
        "apc_contrast_pairs": float(m),
    }


def compute_v6_allele_swap_loss(
    model: PrestoV6,
    groups: Sequence[AlleleSwapGroup],
    *,
    temperature: float = 0.50,
    margin: float = 1.5,
) -> tuple[torch.Tensor | None, dict[str, float]]:
    """Bounded pure-Q0 cross-allele binding margin contrast (equal Class I & II).

    Scores real length-matched MS-eluted ligands from groove-dissimilar alleles strictly
    through ``groove_physics`` (``log10_kd`` ONLY — zero processing, flanks, or MS bias).
    Uses a smooth bounded hinge ``T * softplus((margin - (kd_neg - kd_pos)) / T)`` so it
    sharpens Class I & II pocket specificity without stretching ``log10_kd`` scale to ±∞.
    """
    if not groups:
        return None, {}
    flat_pairs, spans = flatten_allele_swap_pairs(groups)
    if not flat_pairs:
        return None, {}
    all_seqs: list[str] = []
    pair_tuples: list[tuple[str, str, str]] = []
    for pep, mhc, _ in flat_pairs:
        all_seqs.extend((pep, mhc.groove1, mhc.groove2))
        pair_tuples.append((pep, mhc.groove1, mhc.groove2))
    enc_pooled, enc_states = model._encode_all(all_seqs)
    q0 = model.groove_physics.score_pairs_batch(pair_tuples, enc_pooled, enc_states)
    kd = q0["log10_kd"]  # lower = tighter binding

    temp = max(float(temperature), 1e-4)
    by_cls: dict[str, list[torch.Tensor]] = {"I": [], "II": []}
    for cls_k, s0, s1 in spans:
        if s1 - s0 < 2:
            continue
        kd_pos = kd[s0]
        kd_negs = kd[s0 + 1 : s1]
        gap = kd_negs - kd_pos  # want gap >= margin (neg weaker than pos)
        loss_g = (temp * F.softplus((float(margin) - gap) / temp)).mean()
        by_cls.setdefault(cls_k, []).append(loss_g)

    cls_means: list[torch.Tensor] = []
    met: dict[str, float] = {}
    for cls_k in ("I", "II"):
        if by_cls[cls_k]:
            cm = torch.stack(by_cls[cls_k]).mean()
            cls_means.append(cm)
            met[f"allele_swap_groups_{cls_k}"] = float(len(by_cls[cls_k]))
            met[f"loss_allele_swap_{cls_k}"] = float(cm.detach().item())
    if not cls_means:
        return None, {}
    loss = torch.stack(cls_means).mean()
    met["loss_allele_swap"] = float(loss.detach().item())
    return loss, met


def compute_v6_batch_loss(
    model: PrestoV6,
    rows: Sequence[Observation],
    *,
    receptors: Sequence[str | ReceptorInput] = ("CD8", "CD4", "coreceptor_independent"),
    neg_focal_gamma: float = 2.0,
    elution_listwise_weight: float = 0.08,
    quant_pairwise_weight: float = 0.25,
    docking_loss_weight: float = 0.25,
    tcell_rank_weight: float = 0.0,
    pres_residual_l2_weight: float = 0.0,
    ms_response_elution_l2_weight: float = 0.0,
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
        tcell_rank_weight=tcell_rank_weight,
        pres_residual_l2_weight=pres_residual_l2_weight,
        ms_response_elution_l2_weight=ms_response_elution_l2_weight,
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


def _module_grad_norms(model: PrestoV6) -> dict[str, float]:
    """Compute per-module L2 gradient norms across all 6 PrestoV6 sub-modules."""
    out: dict[str, float] = {}
    for m_name in (
        "encoder",
        "groove_physics",
        "processing_flux",
        "loading_surface",
        "ms_observation",
        "effector_tcell",
    ):
        sub = getattr(model, m_name, None)
        if sub is None:
            continue
        sq = 0.0
        for p in sub.parameters():
            if p.grad is not None:
                sq += float(p.grad.detach().float().pow(2).sum().item())
        out[f"grad_norm_{m_name}"] = round(math.sqrt(sq), 4)
    return out


class AdaptiveMicrobatchController:
    """AIMD VRAM controller for exact-parity microbatching + lossless OOM retry.

    Because ``train_step_v6`` has exact Gate 1 microbatch parity, ``micro_cap`` is a pure
    hardware throughput knob (zero effect on gradients or optimization math). This controller:
      - Grows ``micro_cap`` (x1.5, aligned to ``step_align``) when ``peak_vram < target_low``
        and the batch is still split across >1 microbatches.
      - Gently shrinks ``micro_cap`` (x0.85) if ``peak_vram > target_high``. If the
        step ran as one microbatch, keep the lower cap as a ceiling to avoid
        alternating between one and two microbatches.
      - On ``torch.OutOfMemoryError``, halves ``micro_cap`` and latches ``max_safe_cap`` so
        training retries the exact same step cleanly and never oscillates back into OOM.
    """

    def __init__(
        self,
        initial_cap: int,
        *,
        min_cap: int = 64,
        max_cap: int = 16384,
        step_align: int = 32,
        target_low: float = 0.78,
        target_high: float = 0.88,
        grow_factor: float = 1.5,
        shrink_factor: float = 0.85,
        probe_interval: int = 5,
        sb_skip_ckpt_budget: int = 0,
        sb_skip_ckpt_max: int = 0,
        sb_skip_ckpt_step: int = 8192,
    ) -> None:
        self.min_cap = max(32, int(min_cap))
        self.max_cap = max(self.min_cap, int(max_cap))
        self.step_align = max(1, int(step_align))
        self.target_low = float(target_low)
        self.target_high = float(target_high)
        self.grow_factor = float(grow_factor)
        self.shrink_factor = float(shrink_factor)
        self.probe_interval = max(1, int(probe_interval))
        self.micro_cap = self._align(max(self.min_cap, min(self.max_cap, int(initial_cap))))
        self.max_safe_cap = self.max_cap
        self.sb_skip_ckpt_step = max(1024, int(sb_skip_ckpt_step))
        self.sb_skip_ckpt_budget = max(0, int(sb_skip_ckpt_budget))
        self.sb_skip_ckpt_max = max(self.sb_skip_ckpt_budget, int(sb_skip_ckpt_max))
        self.max_safe_sb_skip_ckpt = self.sb_skip_ckpt_max
        self.oom_count = 0
        self.steps_since_change = 0

    def _align(self, val: int) -> int:
        a = self.step_align
        return max(self.min_cap, int(round(val / float(a))) * a)

    def _align_sb(self, val: int) -> int:
        if val <= 0:
            return 0
        a = self.sb_skip_ckpt_step
        return max(a, int(round(val / float(a))) * a)

    def on_step_ok(
        self,
        *,
        peak_vram_gb: float,
        total_vram_gb: float,
        batch_rows: int,
        micro_batches: int,
    ) -> int:
        """Update ``micro_cap`` and ``sb_skip_ckpt_budget`` from observed GPU VRAM."""
        self.steps_since_change += 1
        if total_vram_gb <= 0.0 or peak_vram_gb <= 0.0:
            return self.micro_cap
        frac = peak_vram_gb / total_vram_gb
        if frac > self.target_high:
            changed = False
            if self.sb_skip_ckpt_budget > 0:
                # Re-enable shared-bank gradient checkpointing BEFORE ever shrinking
                # micro_cap below batch_rows (splitting main into 2 microbatches forces
                # Phase-B double forwards and recompiles). Latch max_safe_sb_skip_ckpt so
                # AIMD converges once instead of oscillating into >target_high VRAM.
                shrunk_sb = self._align_sb(int(self.sb_skip_ckpt_budget * 0.75))
                if shrunk_sb >= self.sb_skip_ckpt_budget:
                    shrunk_sb = max(0, self.sb_skip_ckpt_budget - self.sb_skip_ckpt_step)
                self.sb_skip_ckpt_budget = shrunk_sb
                self.max_safe_sb_skip_ckpt = min(self.max_safe_sb_skip_ckpt, shrunk_sb)
                changed = True
            elif self.micro_cap > self.min_cap:
                new_cap = self._align(int(self.micro_cap * self.shrink_factor))
                if new_cap < self.micro_cap:
                    self.micro_cap = new_cap
                    # A split batch can still recover from a transient warmup spike.
                    # Keep any earlier ceiling from a single microbatch or an OOM.
                    if micro_batches == 1:
                        self.max_safe_cap = min(self.max_safe_cap, new_cap)
                    changed = True
            if changed:
                self.steps_since_change = 0
            return self.micro_cap
        if frac < self.target_low and self.steps_since_change >= self.probe_interval:
            if micro_batches > 1 and self.micro_cap < min(batch_rows, self.max_safe_cap):
                # Pad target ceiling up to the next 512-row boundary so ±20-row batch
                # fluctuations cannot accidentally split a single-chunk batch into 2.
                padded_rows = ((max(batch_rows, self.min_cap) + 511) // 512) * 512
                ceiling = min(padded_rows, self.max_safe_cap)
                grown = self._align(int(self.micro_cap * self.grow_factor))
                if grown <= self.micro_cap:
                    grown = self._align(self.micro_cap + self.step_align)
                new_cap = min(ceiling, grown)
                if new_cap > self.micro_cap:
                    self.micro_cap = new_cap
                    self.steps_since_change = 0
            elif self.sb_skip_ckpt_budget < self.max_safe_sb_skip_ckpt:
                # Single-chunk microbatch is already saturated; step uncheckpointed
                # shared-bank candidates additively (+sb_skip_ckpt_step) into free VRAM.
                grown_sb = self.sb_skip_ckpt_budget + self.sb_skip_ckpt_step
                new_sb = min(self.max_safe_sb_skip_ckpt, grown_sb)
                if new_sb > self.sb_skip_ckpt_budget:
                    self.sb_skip_ckpt_budget = new_sb
                    self.steps_since_change = 0
        return self.micro_cap

    def on_oom(self, *, batch_rows: int | None = None) -> int:
        """Disable skip-ckpt first (preserving single-chunk fusion), then halve cleanly.

        Uses ceiling alignment on ``eff_prev / 2`` so halving e.g. ``11,472`` rows yields
        ``5,760`` (exact 2 microbatches) instead of ``5,728`` (2×5,728=11,456 -> a wasteful
        16-row 3rd microbatch!).
        """
        self.oom_count += 1
        prev = self.micro_cap
        if self.sb_skip_ckpt_budget > 0:
            self.max_safe_sb_skip_ckpt = min(
                self.max_safe_sb_skip_ckpt, max(0, self.sb_skip_ckpt_budget // 2)
            )
            self.sb_skip_ckpt_budget = 0
            if batch_rows is not None and prev >= int(batch_rows):
                # Retry single-chunk with full shared-bank checkpointing before splitting!
                self.steps_since_change = 0
                return self.micro_cap
        eff_prev = prev
        if batch_rows is not None and int(batch_rows) > self.min_cap and prev >= int(batch_rows):
            eff_prev = int(batch_rows)
        a = self.step_align
        half_raw = max(self.min_cap, (eff_prev + 1) // 2)
        halved = max(self.min_cap, ((half_raw + a - 1) // a) * a)
        if halved >= prev and prev > self.min_cap:
            halved = max(self.min_cap, prev - a)
        self.micro_cap = halved
        self.max_safe_cap = min(self.max_safe_cap, halved)
        self.steps_since_change = 0
        return self.micro_cap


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
    tcell_rank_weight: float = 0.0,
    pres_residual_l2_weight: float = 0.0,
    ms_response_elution_l2_weight: float = 0.0,
    apc_contrast_rows: Sequence[Observation] = (),
    apc_contrast_weight: float = 0.15,
    allele_swap_groups: Sequence[AlleleSwapGroup] = (),
    allele_swap_weight: float = 0.06,
    allele_swap_temperature: float = 0.50,
    allele_swap_margin: float = 1.5,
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
                tcell_rank_weight=tcell_rank_weight,
                pres_residual_l2_weight=pres_residual_l2_weight,
                ms_response_elution_l2_weight=ms_response_elution_l2_weight,
            )
            loss_c.backward()
        for k, v in m_chunk.items():
            agg_metrics[k] = agg_metrics.get(k, 0.0) + v

    if apc_contrast_rows and apc_contrast_weight > 0.0:
        with amp_ctx:
            c_loss, c_metrics = compute_v6_apc_contrast_loss(model, apc_contrast_rows)
            if c_loss is not None:
                eff_apc_w = (
                    float(plan.fixed_famo_weights["apc_contrast"])
                    if (
                        plan.fixed_famo_weights is not None
                        and "apc_contrast" in plan.fixed_famo_weights
                    )
                    else float(apc_contrast_weight)
                )
                (eff_apc_w * c_loss).backward()
                agg_metrics.update(c_metrics)
                agg_metrics["loss_total"] = agg_metrics.get("loss_total", 0.0) + eff_apc_w * float(
                    c_loss.detach().item()
                )

    if allele_swap_groups and allele_swap_weight > 0.0:
        with amp_ctx:
            as_loss, as_metrics = compute_v6_allele_swap_loss(
                model,
                allele_swap_groups,
                temperature=allele_swap_temperature,
                margin=allele_swap_margin,
            )
            if as_loss is not None:
                (float(allele_swap_weight) * as_loss).backward()
                agg_metrics.update(as_metrics)
                agg_metrics["loss_total"] = agg_metrics.get("loss_total", 0.0) + float(
                    allele_swap_weight
                ) * float(as_loss.detach().item())

    if famo_balancer is not None:
        famo_losses = {
            fam: agg_metrics[f"loss_{fam}"]
            for fam in famo_balancer.families
            if f"loss_{fam}" in agg_metrics
        }
        if famo_losses:
            famo_balancer.update(famo_losses)

    agg_metrics.update(_module_grad_norms(model))
    gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm).item())
    optimizer.step()
    agg_metrics["gnorm"] = gnorm
    agg_metrics["micro_batches"] = float(len(chunks))
    return agg_metrics
