"""Direct observation losses, training coverage and strict modular checkpoints."""

from __future__ import annotations

from collections import Counter
import contextlib
from dataclasses import asdict
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence, cast

import torch
from torch.nn import functional as F

from ..data.modular import (
    endpoint_spec,
    Observation,
    TargetScale,
    observation_target,
    identity_head,
    identity_vocabulary,
    has_identity_input,
)
from .allele_diff import allele_diff_loss, flatten_allele_diff_queries
from .allele_swap import allele_swap_loss, flatten_allele_swap_pairs
from .apc_contrasts import (
    apc_contrast_loss,
    biological_prior_anchor_loss,
    flatten_apc_contrast_rows,
)
from .modular_controls import (
    count_elution_listwise_bags,
    count_quant_pairwise_pairs,
    elution_listwise_loss,
    quant_allele_pairwise_ranking_loss,
    ranking_loss,
    state_contrast_loss,
    tcell_ranking_loss,
)
from .processing_pairs import pair_loss, validate_pair
from ..models.imgt_groove import (
    NUM_LEGACY_POCKET_SLOTS,
    POCKET_SLOT_SCHEME_GROOVE91,
    POCKET_SLOT_SCHEME_LEGACY58,
    POCKET_SLOT_SCHEME_UNION46,
    POCKET_SLOT_SCHEME_UNION58,
    pocket_slot_overlap_mapping,
    pocket_slot_specs,
)
from ..models.modular import MODEL_VERSION, ModularConfig, ModularPresto, Prediction
from ..models.modular_support import feature_inputs, record_feature_updates
from ..models.modular_dependencies import (
    freeze_dependencies,
    parameter_dependencies,
    validate_freezing,
)


def identity_targets(row: Observation, model: ModularPresto) -> dict[str, int]:
    targets = {}
    for name, label in row.identity_labels.items():
        head = identity_head(name)
        if head is None or head not in model.config.identity_tasks:
            raise ValueError(f"unsupported identity label: {name}")
        if not has_identity_input(row, name):
            raise ValueError(f"identity input missing for {name}")
        vocabulary = identity_vocabulary(name, model.config.species, model.config.source_categories)
        if label not in vocabulary:
            raise ValueError(f"identity label {name}={label} outside declared vocabulary")
        targets[name] = vocabulary.index(label)
    return targets


def observation_loss(
    output: Prediction,
    row: Observation,
    scales: dict[str, TargetScale],
    *,
    tcell_ordinal_weight: float = 1.0,
    elution_neg_focal_gamma: float = 0.0,
) -> torch.Tensor | None:
    parts = observation_loss_parts(
        output,
        row,
        scales,
        elution_neg_focal_gamma=elution_neg_focal_gamma,
        include_ordinal=bool(tcell_ordinal_weight != 0),
    )
    if parts is None:
        return None
    if tcell_ordinal_weight == 0 or "conditional_ordinal" not in parts:
        return parts["primary"]
    return parts["primary"] + tcell_ordinal_weight * parts["conditional_ordinal"]


def observation_loss_parts(
    output: Prediction,
    row: Observation,
    scales: dict[str, TargetScale],
    *,
    elution_neg_focal_gamma: float = 0.0,
    include_ordinal: bool = True,
) -> dict[str, torch.Tensor] | None:
    if row.value is None:
        return None
    if output.value is None:
        raise ValueError("missing assay prediction")
    value = observation_target(row)
    spec = endpoint_spec(row.endpoint)
    if spec.binary:
        primary = F.binary_cross_entropy_with_logits(output.value, output.value.new_tensor(value))
        if elution_neg_focal_gamma > 0.0 and row.endpoint == "elution_observation" and value == 0.0:
            p_pos = output.value.sigmoid().detach().clamp_min(1e-4)
            primary = primary * p_pos.pow(float(elution_neg_focal_gamma))
        row_w = row.provenance.get("loss_weight")
        if row_w is not None and float(row_w) != 1.0:
            primary = primary * float(row_w)
        parts = {"primary": primary}
        if include_ordinal and row.tcell_intensity is not None:
            logits = output.tcell_intensity_value
            if logits is None or logits.shape != (2,):
                raise ValueError("missing conditional T-cell intensity prediction")
            ordinal_targets = logits.new_tensor(
                [row.tcell_intensity > boundary for boundary in range(2)]
            )
            parts["conditional_ordinal"] = F.binary_cross_entropy_with_logits(
                logits, ordinal_targets
            )
        return parts
    if row.endpoint not in scales:
        raise ValueError(f"missing training-only scaler for {row.endpoint}")
    cand_vals = (getattr(output, "diagnostics", None) or {}).get("pmhc_candidate_values")
    if isinstance(cand_vals, torch.Tensor) and cand_vals.numel() > 1:
        residuals = (
            (cand_vals - value) / scales[row.endpoint].scale
            if spec.quantitative
            else cand_vals - scales[row.endpoint].encode(value)
        )
        if row.qualifier in ("<", "<="):
            residuals = residuals.clamp_min(0)
        elif row.qualifier in (">", ">="):
            residuals = residuals.clamp_max(0)
        per_cand_sq = residuals.square()
        # Exact marginal mixture log-likelihood over unknown single allele in a
        # serotype/haplotype/single-chain bag: 2 * (-logsumexp(-0.5 * r_k^2) + log K).
        # Reduces identically to r_0^2 for K == 1 (EM weights softmax(-0.5 r_k^2)).
        nll = -torch.logsumexp(per_cand_sq * -0.5, dim=0) + math.log(float(per_cand_sq.numel()))
        return {"primary": 2.0 * nll}
    residual = (
        (output.value - value) / scales[row.endpoint].scale
        if spec.quantitative
        else output.value - scales[row.endpoint].encode(value)
    )
    if row.qualifier in ("<", "<="):
        residual = residual.clamp_min(0)
    elif row.qualifier in (">", ">="):
        residual = residual.clamp_max(0)
    return {"primary": residual.square()}


def _precompute_microbatch_key_scales(
    model: ModularPresto,
    rows: Sequence[Observation],
    *,
    normalization: str,
    endpoint_weights: dict[str, float] | None = None,
    famo_balancer: Any = None,
) -> tuple[dict[str, float], dict[str, float], dict[str, int]]:
    """Precompute exact global per-key multipliers for exact microbatch gradient accumulation.

    For ``observation_mean``, ``per_endpoint``, and ``famo``, the full-batch primary loss is
    exact linear sum ``sum_i alpha[key_i] * (w_i * l_i)`` where ``alpha[key_i]`` depends only
    on full-batch weights/counts and current FAMO weights (known before forward).
    Returns ``(key_scales, famo_denoms, famo_counts)``.
    """
    key_weights: dict[str, float] = {}
    for row in rows:
        if row.endpoint == "identity":
            for name in identity_targets(row, model):
                ikey = identity_head(name)
                assert ikey is not None
                key_weights[ikey] = key_weights.get(ikey, 0.0) + 1.0
            continue
        if row.value is None:
            continue
        spec = endpoint_spec(row.endpoint)
        rw = float(row.provenance.get("loss_weight", 1.0)) if spec.binary else 1.0
        key_weights[row.endpoint] = key_weights.get(row.endpoint, 0.0) + rw

    if normalization == "observation_mean":
        denom = max(1.0, sum(key_weights.values()))
        return {k: 1.0 / denom for k in key_weights}, {}, {}
    if normalization == "per_endpoint":
        ew = endpoint_weights or {}
        w_sum = max(1e-8, sum(float(ew.get(k, 1.0)) for k in key_weights))
        return (
            {
                k: (float(ew.get(k, 1.0)) / w_sum) / max(1e-6, w_tot)
                for k, w_tot in key_weights.items()
            },
            {},
            {},
        )
    if normalization == "famo":
        from .famo import FAMOBalancer, endpoint_family

        balancer = famo_balancer if famo_balancer is not None else FAMOBalancer()
        fam_denoms: dict[str, float] = {}
        fam_counts: dict[str, int] = {}
        for row in rows:
            if row.endpoint == "identity":
                for name in identity_targets(row, model):
                    ikey = identity_head(name)
                    assert ikey is not None
                    fam = endpoint_family(ikey)
                    fam_denoms[fam] = fam_denoms.get(fam, 0.0) + 1.0
                    fam_counts[fam] = fam_counts.get(fam, 0) + 1
                continue
            if row.value is None:
                continue
            spec = endpoint_spec(row.endpoint)
            rw = float(row.provenance.get("loss_weight", 1.0)) if spec.binary else 1.0
            fam = endpoint_family(row.endpoint)
            fam_denoms[fam] = fam_denoms.get(fam, 0.0) + rw
            fam_counts[fam] = fam_counts.get(fam, 0) + 1
        cur_w = balancer.weights()
        fam_eff_w = {
            f: float(cur_w.get(f, 0.10)) * math.sqrt(min(1.0, float(fam_counts[f]) / 4.0))
            for f in fam_denoms
        }
        eff_sum = max(1e-8, sum(fam_eff_w.values()))
        key_scales = {
            k: (fam_eff_w[endpoint_family(k)] / eff_sum) / max(1e-6, fam_denoms[endpoint_family(k)])
            for k in key_weights
        }
        return key_scales, fam_denoms, fam_counts
    raise ValueError("unsupported loss normalization")


def _reduce_grouped_losses(
    all_losses: torch.Tensor,
    all_keys: Sequence[str],
    *,
    normalization: str,
    all_weights: torch.Tensor | None = None,
    endpoint_weights: dict[str, float] | None = None,
    famo_balancer: Any = None,
    famo_family_losses_out: dict[str, float] | None = None,
    raw_family_losses_out: dict[str, torch.Tensor] | None = None,
    precomputed_key_scales: dict[str, float] | None = None,
    famo_family_sums_out: dict[str, float] | None = None,
) -> torch.Tensor:
    """Vectorized reduction of per-observation losses for obs_mean/per_endpoint/famo."""
    if raw_family_losses_out is not None and all_keys:
        from .famo import endpoint_family

        with torch.no_grad():
            raw_obs = (
                all_losses.detach().float() / all_weights.detach().float().clamp_min(1e-6)
                if all_weights is not None
                else all_losses.detach().float()
            )
            rf_keys = [endpoint_family(k) for k in all_keys]
            rf_uniq = list(dict.fromkeys(rf_keys))
            rf_map = {f: i for i, f in enumerate(rf_uniq)}
            rf_idx = torch.tensor(
                [rf_map[f] for f in rf_keys], dtype=torch.long, device=raw_obs.device
            )
            rf_sums = torch.zeros(len(rf_uniq), dtype=raw_obs.dtype, device=raw_obs.device)
            rf_cnts = torch.zeros(len(rf_uniq), dtype=raw_obs.dtype, device=raw_obs.device)
            rf_sums.scatter_add_(0, rf_idx, raw_obs)
            rf_cnts.scatter_add_(0, rf_idx, torch.ones_like(raw_obs))
            rf_means = rf_sums / rf_cnts.clamp_min(1.0)
            for rf_i, rf_name in enumerate(rf_uniq):
                raw_family_losses_out[rf_name] = rf_means[rf_i]
    if precomputed_key_scales is not None:
        if famo_family_sums_out is not None and all_keys:
            from .famo import endpoint_family

            with torch.no_grad():
                vals_cpu = all_losses.detach().float().cpu().tolist()
                for k_name, v_val in zip(all_keys, vals_cpu, strict=True):
                    fname = endpoint_family(k_name)
                    famo_family_sums_out[fname] = famo_family_sums_out.get(fname, 0.0) + float(
                        v_val
                    )
        scales_t = all_losses.new_tensor([float(precomputed_key_scales[k]) for k in all_keys])
        return (all_losses * scales_t).sum()
    if normalization == "observation_mean":
        if all_weights is not None:
            return all_losses.sum() / all_weights.sum().clamp_min(1.0)
        return all_losses.mean()
    if normalization == "per_endpoint":
        weights = endpoint_weights or {}
        uniq_keys = list(dict.fromkeys(all_keys))
        k_to_i = {k: i for i, k in enumerate(uniq_keys)}
        idx_t = torch.tensor(
            [k_to_i[k] for k in all_keys], dtype=torch.long, device=all_losses.device
        )
        k_cnt = len(uniq_keys)
        sums = torch.zeros(k_cnt, dtype=all_losses.dtype, device=all_losses.device)
        denoms = torch.zeros(k_cnt, dtype=all_losses.dtype, device=all_losses.device)
        sums.scatter_add_(0, idx_t, all_losses)
        denoms.scatter_add_(
            0, idx_t, all_weights if all_weights is not None else torch.ones_like(all_losses)
        )
        means = sums / denoms.clamp_min(1e-6)
        w_vec = all_losses.new_tensor([float(weights.get(k, 1.0)) for k in uniq_keys])
        return (w_vec * means).sum() / w_vec.sum().clamp_min(1e-8)
    if normalization == "famo":
        from .famo import FAMOBalancer, endpoint_family

        balancer = famo_balancer if famo_balancer is not None else FAMOBalancer()
        fam_keys = [endpoint_family(k) for k in all_keys]
        uniq_fams = list(dict.fromkeys(fam_keys))
        f_to_i = {f: i for i, f in enumerate(uniq_fams)}
        idx_t = torch.tensor(
            [f_to_i[f] for f in fam_keys], dtype=torch.long, device=all_losses.device
        )
        f_cnt = len(uniq_fams)
        sums = torch.zeros(f_cnt, dtype=all_losses.dtype, device=all_losses.device)
        denoms = torch.zeros(f_cnt, dtype=all_losses.dtype, device=all_losses.device)
        raw_cnts = torch.zeros(f_cnt, dtype=all_losses.dtype, device=all_losses.device)
        sums.scatter_add_(0, idx_t, all_losses)
        denoms.scatter_add_(
            0, idx_t, all_weights if all_weights is not None else torch.ones_like(all_losses)
        )
        raw_cnts.scatter_add_(0, idx_t, torch.ones_like(all_losses))
        means = sums / denoms.clamp_min(1e-6)
        if famo_family_losses_out is not None:
            m_cpu = means.detach().float().cpu().tolist()
            c_cpu = raw_cnts.detach().float().cpu().tolist()
            for f_name, m_val, c_val in zip(uniq_fams, m_cpu, c_cpu, strict=True):
                if c_val >= 2.0:
                    famo_family_losses_out[f_name] = float(m_val)
        cur_w = balancer.weights()
        w_vec = all_losses.new_tensor([float(cur_w.get(f, 0.10)) for f in uniq_fams])
        # Dampen tiny (<4 row) families so a single noisy kinetic/tcell outlier cannot spike gnorm
        w_eff = w_vec * (raw_cnts / 4.0).clamp_max(1.0).sqrt()
        return (w_eff * means).sum() / w_eff.sum().clamp_min(1e-8)
    raise ValueError("unsupported loss normalization")


def batch_loss(
    model: ModularPresto,
    rows: Sequence[Observation],
    outputs: Sequence[Prediction],
    scales: dict[str, TargetScale],
    *,
    normalization: str = "observation_mean",
    endpoint_weights: dict[str, float] | None = None,
    famo_balancer: Any = None,
    famo_family_losses_out: dict[str, float] | None = None,
    raw_family_losses_out: dict[str, torch.Tensor] | None = None,
    precomputed_key_scales: dict[str, float] | None = None,
    famo_family_sums_out: dict[str, float] | None = None,
    artifact_l2_scale: float = 1.0,
) -> tuple[torch.Tensor, dict[str, int]]:
    """Mean loss per observation, per_endpoint weighted mean, or FAMO family-balanced mean."""
    if len(rows) != len(outputs):
        raise ValueError("prediction/observation alignment mismatch")
    tcell_ord_w = float(getattr(model.config, "tcell_ordinal_loss_weight", 1.0))
    elut_focal = float(getattr(model.config, "elution_neg_focal_gamma", 0.0))
    counts: Counter[str] = Counter()

    if len(rows) >= 4:
        bin_preds: list[torch.Tensor] = []
        bin_tgts: list[float] = []
        bin_is_elut_neg: list[bool] = []
        bin_weights: list[float] = []
        bin_keys: list[str] = []
        flat_bin_groups: dict[
            int, tuple[torch.Tensor, list[int], list[float], list[bool], list[float], list[str]]
        ] = {}
        cont_preds: list[torch.Tensor] = []
        cont_offsets: list[float] = []
        cont_inv_scales: list[float] = []
        cont_lo_mask: list[bool] = []
        cont_hi_mask: list[bool] = []
        cont_keys: list[str] = []
        fallback_losses: list[torch.Tensor] = []
        fallback_keys: list[str] = []
        fallback_weights: list[float] = []

        for row, output in zip(rows, outputs, strict=True):
            if row.observation_id != output.observation_id or row.endpoint != output.endpoint:
                raise ValueError("prediction identity mismatch")
            if row.endpoint == "identity":
                for name, target in identity_targets(row, model).items():
                    if name not in output.identity:
                        raise ValueError(f"identity input missing for {name}")
                    logits = output.identity[name]
                    fallback_losses.append(
                        F.cross_entropy(logits[None], torch.tensor([target], device=logits.device))
                    )
                    ikey = identity_head(name)
                    assert ikey is not None
                    fallback_keys.append(ikey)
                    fallback_weights.append(1.0)
                    counts[ikey] += 1
                continue
            if row.value is None:
                continue
            flat_ref = getattr(output, "_flat_value_ref", None)
            if flat_ref is None and output.value is None:
                raise ValueError("missing assay prediction")
            spec = endpoint_spec(row.endpoint)
            if spec.binary and not (tcell_ord_w != 0.0 and row.tcell_intensity is not None):
                val = observation_target(row)
                is_en = elut_focal > 0.0 and row.endpoint == "elution_observation" and val == 0.0
                row_w = float(row.provenance.get("loss_weight", 1.0))
                if flat_ref is not None:
                    tid = id(flat_ref.tensor)
                    grp = flat_bin_groups.get(tid)
                    if grp is None:
                        grp = (flat_ref.tensor, [], [], [], [], [])
                        flat_bin_groups[tid] = grp
                    grp[1].append(flat_ref.idx)
                    grp[2].append(float(val))
                    grp[3].append(is_en)
                    grp[4].append(row_w)
                    grp[5].append(row.endpoint)
                else:
                    assert output.value is not None
                    bin_preds.append(output.value)
                    bin_tgts.append(float(val))
                    bin_is_elut_neg.append(is_en)
                    bin_weights.append(row_w)
                    bin_keys.append(row.endpoint)
                counts[row.endpoint] += 1
                continue
            cand_vals = (getattr(output, "diagnostics", None) or {}).get("pmhc_candidate_values")
            if not spec.binary and not (
                isinstance(cand_vals, torch.Tensor) and cand_vals.numel() > 1
            ):
                if row.endpoint not in scales:
                    raise ValueError(f"missing training-only scaler for {row.endpoint}")
                val = observation_target(row)
                sc = scales[row.endpoint]
                assert output.value is not None
                cont_preds.append(output.value)
                if spec.quantitative:
                    cont_offsets.append(float(val))
                    cont_inv_scales.append(1.0 / float(sc.scale))
                else:
                    cont_offsets.append(float(sc.encode(val)))
                    cont_inv_scales.append(1.0)
                cont_lo_mask.append(row.qualifier in ("<", "<="))
                cont_hi_mask.append(row.qualifier in (">", ">="))
                cont_keys.append(row.endpoint)
                counts[row.endpoint] += 1
                continue
            loss = observation_loss(
                output,
                row,
                scales,
                tcell_ordinal_weight=tcell_ord_w,
                elution_neg_focal_gamma=elut_focal,
            )
            if loss is not None:
                fallback_losses.append(loss)
                fallback_keys.append(row.endpoint)
                fallback_weights.append(float(row.provenance.get("loss_weight", 1.0)))
                counts[row.endpoint] += 1

        loss_chunks: list[torch.Tensor] = []
        weight_chunks: list[torch.Tensor] = []
        all_keys: list[str] = []
        has_nonunit_weight = False
        if flat_bin_groups or bin_preds:
            bp_parts: list[torch.Tensor] = []
            bt_all: list[float] = []
            ben_all: list[bool] = []
            bw_all: list[float] = []
            bk_all: list[str] = []
            for f_ten, f_idxs, f_tgts, f_en, f_w, f_k in flat_bin_groups.values():
                if len(f_idxs) == f_ten.size(0) and f_idxs == list(range(f_ten.size(0))):
                    bp_parts.append(f_ten)
                else:
                    bp_parts.append(
                        f_ten.index_select(
                            0, torch.tensor(f_idxs, dtype=torch.long, device=f_ten.device)
                        )
                    )
                bt_all.extend(f_tgts)
                ben_all.extend(f_en)
                bw_all.extend(f_w)
                bk_all.extend(f_k)
            if bin_preds:
                bp_parts.append(torch.stack(bin_preds, dim=0))
                bt_all.extend(bin_tgts)
                ben_all.extend(bin_is_elut_neg)
                bw_all.extend(bin_weights)
                bk_all.extend(bin_keys)
            bp = bp_parts[0] if len(bp_parts) == 1 else torch.cat(bp_parts, dim=0)
            bt = bp.new_tensor(bt_all)
            bl = F.binary_cross_entropy_with_logits(bp, bt, reduction="none")
            if elut_focal > 0.0 and any(ben_all):
                neg_mask = torch.tensor(ben_all, dtype=torch.bool, device=bp.device)
                p_pos = bp.sigmoid().detach().clamp_min(1e-4)
                bl = torch.where(neg_mask, bl * p_pos.pow(elut_focal), bl)
            if any(w != 1.0 for w in bw_all):
                has_nonunit_weight = True
                bw_t = bp.new_tensor(bw_all)
                bl = bl * bw_t
                weight_chunks.append(bw_t)
            else:
                weight_chunks.append(torch.ones_like(bl))
            loss_chunks.append(bl)
            all_keys.extend(bk_all)
        if cont_preds:
            cp = torch.stack(cont_preds, dim=0)
            res = (cp - cp.new_tensor(cont_offsets)) * cp.new_tensor(cont_inv_scales)
            if any(cont_lo_mask):
                lo_m = torch.tensor(cont_lo_mask, dtype=torch.bool, device=cp.device)
                res = torch.where(lo_m, res.clamp_min(0.0), res)
            if any(cont_hi_mask):
                hi_m = torch.tensor(cont_hi_mask, dtype=torch.bool, device=cp.device)
                res = torch.where(hi_m, res.clamp_max(0.0), res)
            sq = res.square()
            loss_chunks.append(sq)
            weight_chunks.append(torch.ones_like(sq))
            all_keys.extend(cont_keys)
        if fallback_losses:
            fl = torch.stack(fallback_losses, dim=0)
            loss_chunks.append(fl)
            if any(w != 1.0 for w in fallback_weights):
                has_nonunit_weight = True
                weight_chunks.append(fl.new_tensor(fallback_weights))
            else:
                weight_chunks.append(torch.ones_like(fl))
            all_keys.extend(fallback_keys)
        if not loss_chunks:
            raise ValueError("batch has no supported measured labels")
        all_losses = loss_chunks[0] if len(loss_chunks) == 1 else torch.cat(loss_chunks, dim=0)
        all_weights_t = (
            (weight_chunks[0] if len(weight_chunks) == 1 else torch.cat(weight_chunks, dim=0))
            if has_nonunit_weight
            else None
        )
        base_loss = _reduce_grouped_losses(
            all_losses,
            all_keys,
            normalization=normalization,
            all_weights=all_weights_t,
            endpoint_weights=endpoint_weights,
            famo_balancer=famo_balancer,
            famo_family_losses_out=famo_family_losses_out,
            raw_family_losses_out=raw_family_losses_out,
            precomputed_key_scales=precomputed_key_scales,
            famo_family_sums_out=famo_family_sums_out,
        )
    else:
        losses, keys, weights_list = [], [], []
        for row, output in zip(rows, outputs, strict=True):
            if row.observation_id != output.observation_id or row.endpoint != output.endpoint:
                raise ValueError("prediction identity mismatch")
            if row.endpoint == "identity":
                for name, target in identity_targets(row, model).items():
                    if name not in output.identity:
                        raise ValueError(f"identity input missing for {name}")
                    logits = output.identity[name]
                    losses.append(
                        F.cross_entropy(logits[None], torch.tensor([target], device=logits.device))
                    )
                    ikey = identity_head(name)
                    assert ikey is not None
                    counts[ikey] += 1
                    keys.append(ikey)
                    weights_list.append(1.0)
            else:
                loss = observation_loss(
                    output,
                    row,
                    scales,
                    tcell_ordinal_weight=tcell_ord_w,
                    elution_neg_focal_gamma=elut_focal,
                )
                if loss is not None:
                    losses.append(loss)
                    counts[row.endpoint] += 1
                    keys.append(row.endpoint)
                    spec = endpoint_spec(row.endpoint)
                    weights_list.append(
                        float(row.provenance.get("loss_weight", 1.0)) if spec.binary else 1.0
                    )
        if not losses:
            raise ValueError("batch has no supported measured labels")
        stacked_losses = torch.stack(losses)
        all_weights_small = (
            stacked_losses.new_tensor(weights_list) if any(w != 1.0 for w in weights_list) else None
        )
        base_loss = _reduce_grouped_losses(
            stacked_losses,
            keys,
            normalization=normalization,
            all_weights=all_weights_small,
            endpoint_weights=endpoint_weights,
            famo_balancer=famo_balancer,
            famo_family_losses_out=famo_family_losses_out,
            raw_family_losses_out=raw_family_losses_out,
            precomputed_key_scales=precomputed_key_scales,
            famo_family_sums_out=famo_family_sums_out,
        )
    if (
        getattr(model.config, "assay_head_mode", "nonlinear") == "monotone_calibrated"
        and hasattr(model, "assay_layer")
        and hasattr(model.assay_layer, "artifact_l2_penalty")
    ):
        base_loss = (
            base_loss + float(artifact_l2_scale) * 0.002 * model.assay_layer.artifact_l2_penalty()
        )
    if hasattr(model, "biophysics_core"):
        bio_buf = getattr(model, "_last_biophysics_latents", None) or []
        agg_lat: dict[str, torch.Tensor] | None = None
        if bio_buf:
            kon_all = torch.cat([b["log10_kon"].reshape(-1) for b in bio_buf], dim=0)
            coop_list = [
                b["delta_coop"].reshape(-1) for b in bio_buf if b.get("delta_coop") is not None
            ]
            agg_lat = {"log10_kon": kon_all}
            if coop_list:
                agg_lat["delta_coop"] = torch.cat(coop_list, dim=0)
        base_loss = base_loss + float(
            artifact_l2_scale
        ) * model.biophysics_core.regularization_penalty(agg_lat)
    return base_loss, dict(counts)


def optimizer_membership(model: ModularPresto, optimizer: torch.optim.Optimizer) -> None:
    expected = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    actual = [id(parameter) for group in optimizer.param_groups for parameter in group["params"]]
    if set(actual) != expected or len(actual) != len(set(actual)):
        raise ValueError("optimizer must contain each trainable parameter exactly once")


def train_step(
    model: ModularPresto,
    optimizer: torch.optim.Optimizer,
    rows: Sequence[Observation],
    scales: dict[str, TargetScale],
    *,
    identity_rows: Sequence[Observation] = (),
    identity_weight: float = 0.1,
    normalization: str = "observation_mean",
    endpoint_weights: dict[str, float] | None = None,
    ranking: dict[str, Any] | None = None,
    state_contrast: dict[str, Any] | None = None,
    processing_pairs: Sequence[tuple[Observation, Observation]] = (),
    processing_pair_weight: float = 1.0,
    processing_pair_logit_weight: float = 0.0,
    processing_pair_selection_weight: float = 0.0,
    processing_pair_margin: float = 0.0,
    apc_contrasts: (
        tuple[Sequence[Any], Sequence[Any]]
        | tuple[Sequence[Any], Sequence[Any], Sequence[Any]]
        | None
    ) = None,
    apc_contrast_options: dict[str, Any] | None = None,
    allele_swap_groups: Sequence[Any] = (),
    allele_swap_weight: float = 0.0,
    allele_swap_temperature: float = 0.5,
    allele_diff_pairs: Sequence[Any] = (),
    allele_diff_weight: float = 0.0,
    allele_diff_beta: float = 0.5,
    tcell_ranking_weight: float = 0.0,
    elution_listwise_weight: float = 0.0,
    elution_listwise_temp: float = 1.0,
    elution_listwise_target: str = "presentation",
    quant_pairwise_rank_weight: float = 0.0,
    quant_pairwise_min_diff: float = 0.5,
    quant_pairwise_same_assay: bool = False,
    grad_clip_norm: float | None = None,
    amp_bfloat16: bool = False,
    elution_pmhc_residual_l2_weight: float = 0.0,
    ms_response_elution_l2_weight: float = 0.0,
    ms_elution_delta_l2_weight: float = 0.0,
    processing_bulk_decorr_weight: float = 0.0,
    flank_dropout_prob: float = 0.0,
    tcr_raw_l2_weight: float = 0.0,
    tcell_track_bias_l2_weight: float = 0.0,
    bio_prior_anchor_weight: float = 0.0,
    tcell_tcr_drop_prob: float = 0.0,
    tcell_coreceptor_swap_prob: float = 0.0,
    crystal_register_loss_weight: float = 0.0,
    track_coverage: bool = True,
    pre_dropped_flanks: bool = False,
    pre_apc_flat_rows: Sequence[Observation] | None = None,
    pre_swap_rows: Sequence[Observation] | None = None,
    pre_diff_rows: Sequence[Observation] | None = None,
    micro_batch_max_rows: int | None = None,
    bucket_microbatches: bool = True,
    famo_balancer: Any = None,
) -> dict[str, Any]:
    """One measured vote per row/bag; identity replay is a separate mean CE."""
    if type(model) is not ModularPresto:
        raise ValueError(
            "new training requires the shared Presto model; historical models are inference-only"
        )
    if any(row.split != "train" for row in (*rows, *identity_rows)):
        raise ValueError("training may not consume held-out observations")
    if not 0 <= tcell_coreceptor_swap_prob <= 1:
        raise ValueError("tcell_coreceptor_swap_prob must be in [0, 1]")
    if tcell_coreceptor_swap_prob and not model.config.tcell_class_coreceptor:
        raise ValueError("coreceptor augmentation requires tcell_class_coreceptor")
    if processing_pairs:
        if not model.staged_elution or model.frozen_parameters:
            raise ValueError("processing pair training requires unfrozen staged presentation")
        if type(processing_pair_weight) not in (
            int,
            float,
        ) or not 0 < processing_pair_weight < float("inf"):
            raise ValueError("processing pair weight must be positive and finite")
        for positive, background in processing_pairs:
            validate_pair(positive, background)
    if identity_weight < 0:
        raise ValueError("negative identity weight")
    if any(row.endpoint == "identity" for row in rows) and any(
        row.endpoint != "identity" for row in rows
    ):
        raise ValueError("assay and identity batches must be sampled separately")
    if any(row.endpoint != "identity" for row in identity_rows):
        raise ValueError("identity replay contains assay rows")
    optimizer_membership(model, optimizer)
    validate_freezing(model)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    use_amp = bool(amp_bfloat16) and model.device.type == "cuda"
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp else contextlib.nullcontext()
    )
    eff_rows = rows
    if flank_dropout_prob > 0 and not pre_dropped_flanks:
        from dataclasses import replace as _dc_replace

        dropped_rows = []
        for r in rows:
            if (
                r.endpoint == "elution_observation"
                and (r.context.source_n or r.context.source_c)
                and float(torch.rand(()).item()) < float(flank_dropout_prob)
            ):
                dropped_rows.append(
                    _dc_replace(
                        r,
                        context=_dc_replace(
                            r.context,
                            source_n=None,
                            source_c=None,
                            n_terminus=None,
                            c_terminus=None,
                            candidate_junctions=(),
                        ),
                    )
                )
            else:
                dropped_rows.append(r)
        eff_rows = dropped_rows
    pair_rows = [r for pair in processing_pairs for r in pair] if processing_pairs else []
    sel_draws, yld_draws, quant_draws = (), (), ()
    apc_flat_rows: list[Observation] = []
    if apc_contrasts is not None and apc_contrast_options is not None:
        if len(apc_contrasts) == 3:
            sel_draws, yld_draws, quant_draws = apc_contrasts
        else:
            sel_draws, yld_draws = apc_contrasts
        if pre_apc_flat_rows is not None:
            apc_flat_rows = list(pre_apc_flat_rows)
        elif sel_draws or yld_draws or quant_draws:
            apc_flat_rows = flatten_apc_contrast_rows(sel_draws, yld_draws, quant_draws)
    swap_rows: list[Observation] = []
    if allele_swap_groups and allele_swap_weight > 0:
        if pre_swap_rows is not None:
            swap_rows = list(pre_swap_rows)
        else:
            swap_pairs, _ = flatten_allele_swap_pairs(allele_swap_groups)
            swap_rows = model.build_binding_pair_rows(swap_pairs, id_prefix="allele_swap")
    diff_rows: list[Observation] = []
    if allele_diff_pairs and allele_diff_weight > 0:
        if pre_diff_rows is not None:
            diff_rows = list(pre_diff_rows)
        else:
            diff_queries = flatten_allele_diff_queries(allele_diff_pairs)
            diff_rows = model.build_binding_pair_rows(diff_queries, id_prefix="allele_diff")
    id_rows = list(identity_rows) if (identity_rows and identity_weight > 0) else []

    combined_rows = [*eff_rows, *pair_rows, *apc_flat_rows, *swap_rows, *diff_rows, *id_rows]
    n_main = len(eff_rows)
    n_pair = len(pair_rows)
    n_apc = len(apc_flat_rows)
    n_swap = len(swap_rows)
    n_diff = len(diff_rows)
    n_id = len(id_rows)

    loss_parts: dict[str, Any] = {}
    deferred_loss_parts: dict[str, torch.Tensor] = {}

    def _record_part(name: str, val: Any) -> None:
        if isinstance(val, torch.Tensor):
            deferred_loss_parts[name] = val.detach().float().reshape(())
        else:
            loss_parts[name] = val

    prev_tcr_drop = float(getattr(model, "_tcell_tcr_drop_prob", 0.0))
    prev_fast_diag = bool(getattr(model, "_fast_train_diagnostics", False))
    prev_need_pmhc_res = bool(getattr(model, "_need_pmhc_residual_diag", False))
    prev_full_diag_ids = getattr(model, "_full_diag_row_ids", None)
    full_diag_ids: set[int] = set()
    if pair_rows:
        full_diag_ids.update(id(r) for r in pair_rows)
    if apc_flat_rows:
        full_diag_ids.update(id(r) for r in apc_flat_rows)
    if crystal_register_loss_weight > 0:
        for r in eff_rows:
            if isinstance(r.provenance.get("crystal_register"), dict):
                full_diag_ids.add(id(r))
    if state_contrast is not None:
        full_diag_ids.update(id(r) for r in eff_rows)

    mb_chunks_idx: list[list[int]] | None = None
    if (
        micro_batch_max_rows is not None
        and int(micro_batch_max_rows) > 0
        and n_main > 1
        and normalization in ("observation_mean", "per_endpoint", "famo")
        and ranking is None
        and state_contrast is None
    ):
        from .resource_budget import pack_microbatch_indices

        cand_chunks = pack_microbatch_indices(
            eff_rows if isinstance(eff_rows, (list, tuple)) else list(eff_rows),
            int(micro_batch_max_rows),
            class1_overhang=bool(getattr(model.config, "class1_overhang_registers", False)),
            unified_groove_geometry=bool(getattr(model.config, "unified_groove_geometry", False)),
            bucket=bool(bucket_microbatches),
            keep_groups=bool(elution_listwise_weight > 0.0 or quant_pairwise_rank_weight > 0.0),
        )
        if len(cand_chunks) > 1:
            mb_chunks_idx = cand_chunks

    use_microbatch = mb_chunks_idx is not None

    if use_microbatch and mb_chunks_idx is not None:
        eff_chunks = [[eff_rows[idx] for idx in idxs] for idxs in mb_chunks_idx]
        orig_chunks = [[rows[idx] for idx in idxs] for idxs in mb_chunks_idx]
        chunk_obs_counts = [
            sum(1 for r in ch if r.value is not None or r.endpoint == "identity")
            for ch in orig_chunks
        ]
        total_obs_count = max(1, sum(chunk_obs_counts))
        total_elut_count = max(1, sum(1 for r in rows if r.endpoint == "elution_observation"))
        total_tcell_count = max(1, sum(1 for r in rows if r.endpoint == "tcell_response"))
        mb_key_scales, mb_famo_denoms, mb_famo_counts = _precompute_microbatch_key_scales(
            model,
            rows,
            normalization=normalization,
            endpoint_weights=endpoint_weights,
            famo_balancer=famo_balancer,
        )
        mb_famo_sums: dict[str, float] = {}
        total_elut_bags = count_elution_listwise_bags(rows) if elution_listwise_weight > 0.0 else 0
        total_q_pairs = (
            count_quant_pairwise_pairs(
                rows,
                min_diff=quant_pairwise_min_diff,
                same_assay_for_affinity=quant_pairwise_same_assay,
            )
            if quant_pairwise_rank_weight > 0.0
            else 0
        )
        counts_counter: Counter[str] = Counter()
        loss_accum = torch.zeros((), device=model.device, dtype=torch.float32)
        primary_accum = torch.zeros((), device=model.device, dtype=torch.float32)
        elut_lw_accum = torch.zeros((), device=model.device, dtype=torch.float32)
        q_rank_accum = torch.zeros((), device=model.device, dtype=torch.float32)
        elut_lw_bags_seen = 0
        q_rank_pairs_seen = 0
        res_l2_accum = torch.zeros((), device=model.device, dtype=torch.float32)
        ms_l2_accum = torch.zeros((), device=model.device, dtype=torch.float32)
        delta_l2_accum = torch.zeros((), device=model.device, dtype=torch.float32)
        tcr_l2_accum = torch.zeros((), device=model.device, dtype=torch.float32)
        tb_l2_accum = torch.zeros((), device=model.device, dtype=torch.float32)
        raw_fam_accum: dict[str, torch.Tensor] = {}
        raw_fam_w: dict[str, float] = {}
        mb_bulk_items: list[tuple[Observation, torch.Tensor]] = []
        saw_res_l2 = saw_ms_l2 = saw_delta_l2 = saw_tcr_l2 = saw_tb_l2 = False
        has_grad = False
        is_cuda_step = model.device.type == "cuda"

        model_dyn: Any = model
        model_dyn._tcell_tcr_drop_prob = float(tcell_tcr_drop_prob)
        model._fast_train_diagnostics = True
        model_dyn._need_pmhc_residual_diag = bool(elution_pmhc_residual_l2_weight > 0)
        model_dyn._full_diag_row_ids = full_diag_ids
        try:
            with feature_inputs(model):
                for ch_eff, ch_orig, ch_n in zip(
                    eff_chunks, orig_chunks, chunk_obs_counts, strict=True
                ):
                    if ch_n <= 0:
                        continue
                    w_k = float(ch_n) / float(total_obs_count)
                    ch_elut_n = sum(1 for r in ch_orig if r.endpoint == "elution_observation")
                    ch_tc_n = sum(1 for r in ch_orig if r.endpoint == "tcell_response")
                    w_elut = float(ch_elut_n) / float(total_elut_count)
                    w_tc = float(ch_tc_n) / float(total_tcell_count)
                    with amp_ctx:
                        ch_out = model(ch_eff)
                    ch_raw_fam: dict[str, torch.Tensor] = {}
                    ch_primary, ch_counts = batch_loss(
                        model,
                        ch_orig,
                        ch_out,
                        scales,
                        normalization=normalization,
                        endpoint_weights=endpoint_weights,
                        famo_balancer=famo_balancer,
                        raw_family_losses_out=ch_raw_fam,
                        precomputed_key_scales=mb_key_scales,
                        famo_family_sums_out=mb_famo_sums if normalization == "famo" else None,
                        artifact_l2_scale=w_k,
                    )
                    for _rf_k, _rf_v in ch_raw_fam.items():
                        raw_fam_accum[_rf_k] = (
                            raw_fam_accum[_rf_k] + w_k * _rf_v
                            if _rf_k in raw_fam_accum
                            else w_k * _rf_v
                        )
                        raw_fam_w[_rf_k] = raw_fam_w.get(_rf_k, 0.0) + w_k
                    counts_counter.update(ch_counts)
                    weighted_ch = ch_primary.float()
                    primary_accum = primary_accum + ch_primary.detach().float()
                    fast_elut_aux = getattr(model, "_last_fast_elution_aux", None)
                    if elution_listwise_weight > 0.0 and total_elut_bags > 0 and ch_elut_n > 0:
                        ch_elut_lw, ch_bags = elution_listwise_loss(
                            ch_orig,
                            ch_out,
                            temperature=elution_listwise_temp,
                            target=elution_listwise_target,
                            fast_elut_aux=fast_elut_aux,
                        )
                        if ch_elut_lw is not None and ch_bags > 0:
                            w_bag = float(ch_bags) / float(total_elut_bags)
                            weighted_ch = (
                                weighted_ch
                                + w_bag * float(elution_listwise_weight) * ch_elut_lw.float()
                            )
                            elut_lw_accum = elut_lw_accum + w_bag * ch_elut_lw.detach().float()
                            elut_lw_bags_seen += ch_bags
                    if quant_pairwise_rank_weight > 0.0 and total_q_pairs > 0:
                        ch_q_rank, ch_q_pairs = quant_allele_pairwise_ranking_loss(
                            ch_orig,
                            ch_out,
                            min_diff=quant_pairwise_min_diff,
                            same_assay_for_affinity=quant_pairwise_same_assay,
                        )
                        if ch_q_rank is not None and ch_q_pairs > 0:
                            w_qp = float(ch_q_pairs) / float(total_q_pairs)
                            weighted_ch = (
                                weighted_ch
                                + w_qp * float(quant_pairwise_rank_weight) * ch_q_rank.float()
                            )
                            q_rank_accum = q_rank_accum + w_qp * ch_q_rank.detach().float()
                            q_rank_pairs_seen += ch_q_pairs
                    if tcell_ranking_weight > 0 and ch_tc_n > 0:
                        tc_rank, _ = tcell_ranking_loss(ch_orig, ch_out)
                        if tc_rank is not None:
                            weighted_ch = (
                                weighted_ch + w_tc * float(tcell_ranking_weight) * tc_rank.float()
                            )
                    if tcr_raw_l2_weight > 0 and ch_tc_n > 0:
                        raw_tcr_terms = [
                            reg["tcell_terms"]["tcr_raw_propensity"].float().pow(2)
                            for row_t, out_t in zip(ch_orig, ch_out, strict=True)
                            if row_t.endpoint == "tcell_response"
                            for cand in out_t.diagnostics.get("candidates", ())
                            for reg in cand.get("registers", ())
                            if reg.get("tcell_terms") and "tcr_raw_propensity" in reg["tcell_terms"]
                        ]
                        if raw_tcr_terms:
                            tcr_l2 = torch.stack(raw_tcr_terms).mean()
                            weighted_ch = weighted_ch + w_tc * float(tcr_raw_l2_weight) * tcr_l2
                            tcr_l2_accum = tcr_l2_accum + w_tc * tcr_l2.detach()
                            saw_tcr_l2 = True
                    if (
                        tcell_track_bias_l2_weight > 0
                        and getattr(model, "tcell_staged_head", None) is not None
                        and ch_tc_n > 0
                    ):
                        tb_l2 = model.tcell_staged_head.track_bias_l2().float()
                        weighted_ch = weighted_ch + w_tc * float(tcell_track_bias_l2_weight) * tb_l2
                        tb_l2_accum = tb_l2_accum + w_tc * tb_l2.detach()
                        saw_tb_l2 = True
                    if tcell_coreceptor_swap_prob and ch_tc_n > 0:
                        swapped_logits = []
                        for row_t, out_t in zip(ch_orig, ch_out, strict=True):
                            if (
                                row_t.endpoint == "tcell_response"
                                and row_t.value == 1
                                and row_t.tcell_track is not None
                                and len(row_t.mhc) == 1
                                and row_t.mhc[0].class_override is None
                                and row_t.context.coreceptor_override is None
                            ):
                                cls_t = row_t.mhc[0].mhc_class
                                obs_c = row_t.context.coreceptor
                                sw_c = {("I", "CD8"): "CD4", ("II", "CD4"): "CD8"}.get(
                                    (cls_t, obs_c)
                                )
                                if sw_c and torch.rand(()).item() < tcell_coreceptor_swap_prob:
                                    swapped_logits.append(
                                        model.tcell_staged_head.swapped_coreceptor_logit(
                                            out_t.value, cls_t, obs_c, sw_c
                                        )
                                    )
                        if swapped_logits:
                            weighted_ch = weighted_ch + (
                                F.softplus(torch.stack(swapped_logits)).sum() / len(rows)
                            )
                    fast_elut_aux = getattr(model, "_last_fast_elution_aux", None)
                    fast_elut_rids = (
                        fast_elut_aux["row_ids"] if fast_elut_aux is not None else frozenset()
                    )
                    if elution_pmhc_residual_l2_weight > 0 and ch_elut_n > 0:
                        res_chunks: list[torch.Tensor] = []
                        if (
                            fast_elut_aux is not None
                            and fast_elut_aux.get("pmhc_residual") is not None
                        ):
                            res_chunks.append(fast_elut_aux["pmhc_residual"].float().pow(2))
                        res_terms = [
                            reg["elution_terms"]["pmhc_residual"].float().pow(2)
                            for row_e, out_e in zip(ch_orig, ch_out, strict=True)
                            if row_e.endpoint == "elution_observation"
                            and id(row_e) not in fast_elut_rids
                            for cand in out_e.diagnostics.get("candidates", ())
                            for reg in cand.get("registers", ())
                            if reg.get("elution_terms") and "pmhc_residual" in reg["elution_terms"]
                        ]
                        if res_terms:
                            res_chunks.append(torch.stack(res_terms))
                        if res_chunks:
                            res_l2 = (
                                res_chunks[0]
                                if len(res_chunks) == 1
                                else torch.cat(res_chunks, dim=0)
                            ).mean()
                            weighted_ch = (
                                weighted_ch
                                + w_elut * float(elution_pmhc_residual_l2_weight) * res_l2
                            )
                            res_l2_accum = res_l2_accum + w_elut * res_l2.detach()
                            saw_res_l2 = True
                    if ms_response_elution_l2_weight > 0 and ch_elut_n > 0:
                        ms_chunks: list[torch.Tensor] = []
                        if (
                            fast_elut_aux is not None
                            and fast_elut_aux.get("ms_response") is not None
                        ):
                            ms_chunks.append(fast_elut_aux["ms_response"].float().pow(2))
                        ms_terms = [
                            out_e.components["ms_response"].float().pow(2)
                            for row_e, out_e in zip(ch_orig, ch_out, strict=True)
                            if row_e.endpoint == "elution_observation"
                            and id(row_e) not in fast_elut_rids
                            and "ms_response" in out_e.components
                        ]
                        if ms_terms:
                            ms_chunks.append(torch.stack(ms_terms))
                        if ms_chunks:
                            ms_l2 = (
                                ms_chunks[0] if len(ms_chunks) == 1 else torch.cat(ms_chunks, dim=0)
                            ).mean()
                            weighted_ch = (
                                weighted_ch + w_elut * float(ms_response_elution_l2_weight) * ms_l2
                            )
                            ms_l2_accum = ms_l2_accum + w_elut * ms_l2.detach()
                            saw_ms_l2 = True
                    if ms_elution_delta_l2_weight > 0 and ch_elut_n > 0:
                        delta_chunks: list[torch.Tensor] = []
                        if (
                            fast_elut_aux is not None
                            and fast_elut_aux.get("ms_elution_delta") is not None
                        ):
                            delta_chunks.append(fast_elut_aux["ms_elution_delta"].float().pow(2))
                        delta_terms = [
                            out_e.diagnostics["ms_elution_delta"].float().pow(2)
                            for row_e, out_e in zip(ch_orig, ch_out, strict=True)
                            if row_e.endpoint == "elution_observation"
                            and id(row_e) not in fast_elut_rids
                            and "ms_elution_delta" in out_e.diagnostics
                        ]
                        if delta_terms:
                            delta_chunks.append(torch.stack(delta_terms))
                        if delta_chunks:
                            delta_l2 = (
                                delta_chunks[0]
                                if len(delta_chunks) == 1
                                else torch.cat(delta_chunks, dim=0)
                            ).mean()
                            weighted_ch = (
                                weighted_ch + w_elut * float(ms_elution_delta_l2_weight) * delta_l2
                            )
                            delta_l2_accum = delta_l2_accum + w_elut * delta_l2.detach()
                            saw_delta_l2 = True
                    if crystal_register_loss_weight > 0:
                        reg_ce_terms = []
                        reg_scale = (
                            math.log(10.0)
                            if getattr(model.config, "register_pooling_mode", "normalized")
                            == "thermodynamic"
                            else 1.0
                        )
                        for row_cr, out_cr in zip(ch_orig, ch_out, strict=True):
                            cr_meta = row_cr.provenance.get("crystal_register")
                            if not isinstance(cr_meta, dict) or "core_start" not in cr_meta:
                                continue
                            target_start = int(cr_meta["core_start"])
                            cands_diag = out_cr.diagnostics.get("candidates") or ()
                            if not cands_diag:
                                continue
                            regs = cands_diag[0].get("registers") or ()
                            if not regs:
                                continue
                            reg0 = regs[0]
                            starts = reg0.get("starts") or ()
                            cand_scores = reg0.get("candidate_scores")
                            direction = int(reg0.get("direction", 1))
                            if cand_scores is None or len(starts) < 2 or target_start not in starts:
                                continue
                            t_idx = starts.index(target_start)
                            log_probs = F.log_softmax(
                                direction * cand_scores.float() * reg_scale, dim=0
                            )
                            reg_ce_terms.append(-log_probs[t_idx])
                        if reg_ce_terms:
                            weighted_ch = weighted_ch + (
                                w_k
                                * float(crystal_register_loss_weight)
                                * torch.stack(reg_ce_terms).mean()
                            )
                    if processing_bulk_decorr_weight > 0 and hasattr(
                        model, "bulk_processing_probe"
                    ):
                        for row_b, out_b in zip(ch_orig, ch_out, strict=True):
                            if (
                                row_b.endpoint == "bulk_observation"
                                and "ms_response" in out_b.components
                            ):
                                mb_bulk_items.append(
                                    (row_b, out_b.components["ms_response"].float().detach())
                                )
                    if weighted_ch.requires_grad:
                        has_grad = True
                        if not is_cuda_step and not torch.isfinite(weighted_ch):
                            raise ValueError("nonfinite training loss")
                        weighted_ch.backward()
                        # Guard against PyTorch AccumulateGrad view-aliasing: summed
                        # scalar/1-elem parameters (e.g. bias + squeeze(0)) can share
                        # one .grad storage on their first backward(), causing subsequent
                        # microbatch in-place grad accumulation to corrupt peer params.
                        seen_grad_ptrs: set[int] = set()
                        for p_chk in model.parameters():
                            g_chk = p_chk.grad
                            if g_chk is not None:
                                sptr = g_chk.untyped_storage().data_ptr()
                                if sptr in seen_grad_ptrs:
                                    p_chk.grad = g_chk.clone()
                                else:
                                    seen_grad_ptrs.add(sptr)
                    loss_accum = loss_accum + weighted_ch.detach()
                    del ch_out, weighted_ch

                # Auxiliary contrast & bio-prior pass (compact ~24-56 rows)
                aux_rows = [*pair_rows, *apc_flat_rows, *swap_rows, *diff_rows, *id_rows]
                aux_loss_terms: list[torch.Tensor] = []
                if aux_rows:
                    with amp_ctx:
                        aux_outputs = model(aux_rows)
                    acur = 0
                    pair_outputs = aux_outputs[acur : acur + n_pair]
                    acur += n_pair
                    apc_outputs = aux_outputs[acur : acur + n_apc]
                    acur += n_apc
                    swap_outputs = aux_outputs[acur : acur + n_swap]
                    acur += n_swap
                    diff_outputs = aux_outputs[acur : acur + n_diff]
                    acur += n_diff
                    id_outputs = aux_outputs[acur : acur + n_id]
                    if processing_pairs:
                        paired_loss = pair_loss(
                            pair_outputs,
                            logit_weight=processing_pair_logit_weight,
                            selection_weight=processing_pair_selection_weight,
                            margin=processing_pair_margin,
                        )
                        aux_loss_terms.append(processing_pair_weight * paired_loss.float())
                        loss_parts["processing_pairs"] = len(processing_pairs)
                        _record_part("processing_pair_loss", paired_loss)
                        loss_parts["processing_pair_weight"] = processing_pair_weight
                    if apc_flat_rows and apc_contrast_options is not None:
                        apc_term, apc_parts = apc_contrast_loss(
                            model,
                            sel_draws,
                            yld_draws,
                            quant_draws=quant_draws,
                            yield_weight=apc_contrast_options.get("yield_weight", 0.5),
                            margin=apc_contrast_options.get("margin", 0.25),
                            quant_weight=apc_contrast_options.get("quant_weight", 0.5),
                            quant_rank_weight=apc_contrast_options.get("quant_rank_weight", 0.5),
                            quant_scale=apc_contrast_options.get("quant_scale", 0.40),
                            precomputed_outputs=apc_outputs,
                            defer_sync=True,
                        )
                        if apc_term is not None:
                            aux_loss_terms.append(apc_contrast_options["weight"] * apc_term.float())
                            _record_part("apc_contrast_loss", apc_term)
                            for _k, _v in apc_parts.items():
                                _record_part(_k, _v)
                    if swap_rows:
                        swap_term, swap_parts = allele_swap_loss(
                            model,
                            allele_swap_groups,
                            temperature=allele_swap_temperature,
                            precomputed_outputs=swap_outputs,
                            defer_sync=True,
                        )
                        if swap_term is not None:
                            aux_loss_terms.append(float(allele_swap_weight) * swap_term.float())
                            for _k, _v in swap_parts.items():
                                _record_part(_k, _v)
                    if diff_rows:
                        diff_term, diff_parts = allele_diff_loss(
                            model,
                            allele_diff_pairs,
                            scales,
                            beta=allele_diff_beta,
                            precomputed_outputs=diff_outputs,
                            defer_sync=True,
                        )
                        if diff_term is not None:
                            aux_loss_terms.append(float(allele_diff_weight) * diff_term.float())
                            for _k, _v in diff_parts.items():
                                _record_part(_k, _v)
                    if id_rows:
                        identity_loss, identity_counts = batch_loss(
                            model, identity_rows, id_outputs, scales
                        )
                        aux_loss_terms.append(identity_weight * identity_loss.float())
                        _record_part("identity", identity_loss)
                        counts_counter.update(identity_counts)
                if bio_prior_anchor_weight > 0 and getattr(model, "apm_state", None) is not None:
                    with amp_ctx:
                        bio_term, bio_parts = biological_prior_anchor_loss(
                            model, rows, defer_sync=True
                        )
                    if bio_term is not None:
                        aux_loss_terms.append(float(bio_prior_anchor_weight) * bio_term.float())
                        for _k, _v in bio_parts.items():
                            _record_part(_k, _v)
                if (
                    processing_bulk_decorr_weight > 0
                    and hasattr(model, "bulk_processing_probe")
                    and len(mb_bulk_items) >= 4
                ):
                    bulk_rows = [row_b for row_b, _ in mb_bulk_items]
                    ms_list = []
                    use_elut_delta = getattr(
                        model.config, "ms_elution_alkylation_delta", False
                    ) and hasattr(model, "ms_elution_alkylation")
                    with torch.no_grad():
                        for row_b, ms_b in mb_bulk_items:
                            if use_elut_delta:
                                _, elut_d = model.ms_elution_alkylation(
                                    row_b.peptide,
                                    is_elution=True,
                                    device=ms_b.device,
                                    dtype=ms_b.dtype,
                                )
                                ms_list.append(ms_b + elut_d.float().detach())
                            else:
                                ms_list.append(ms_b)
                    ms_vec = torch.stack(ms_list)
                    ms_norm = (ms_vec - ms_vec.mean()) / (ms_vec.std(unbiased=False) + 1e-6)
                    decorr_terms = []
                    for cls_b in model.config.mhc_classes:
                        p_vec = model.bulk_processing_probe(bulk_rows, cls_b).float()
                        p_std = p_vec.std(unbiased=False)
                        p_valid = (p_std > 1e-6).to(dtype=p_vec.dtype)
                        p_norm = (p_vec - p_vec.mean()) / (p_std + 1e-6)
                        decorr_terms.append(p_valid * (p_norm * ms_norm).mean().pow(2))
                    if decorr_terms:
                        decorr_loss = torch.stack(decorr_terms).mean()
                        aux_loss_terms.append(float(processing_bulk_decorr_weight) * decorr_loss)
                        _record_part("processing_bulk_decorr", decorr_loss)
                if aux_loss_terms:
                    aux_total = sum(aux_loss_terms[1:], aux_loss_terms[0])
                    if aux_total.requires_grad:
                        has_grad = True
                        if not is_cuda_step and not torch.isfinite(aux_total):
                            raise ValueError("nonfinite training loss")
                        aux_total.backward()
                    loss_accum = loss_accum + aux_total.detach()
        finally:
            model_dyn._tcell_tcr_drop_prob = prev_tcr_drop
            model._fast_train_diagnostics = prev_fast_diag
            model_dyn._need_pmhc_residual_diag = prev_need_pmhc_res
            model_dyn._full_diag_row_ids = prev_full_diag_ids

        if not has_grad:
            raise ValueError("batch contains no trainable loss; frozen rows belong in evaluation")
        counts = dict(counts_counter)
        loss = loss_accum
        if normalization == "famo" and famo_balancer is not None:
            famo_fam_losses_mb = {
                f: float(mb_famo_sums.get(f, 0.0)) / max(1e-6, float(mb_famo_denoms[f]))
                for f in mb_famo_denoms
                if mb_famo_counts.get(f, 0) >= 2
            }
            if famo_fam_losses_mb:
                famo_w_after = famo_balancer.update(famo_fam_losses_mb)
                for _fk, _fw in famo_w_after.items():
                    loss_parts[f"famo_w_{_fk}"] = round(float(_fw), 4)
        _record_part("primary", primary_accum)
        if elution_listwise_weight > 0.0:
            if elut_lw_bags_seen > 0:
                _record_part("elution_listwise_loss", elut_lw_accum)
            loss_parts["elution_listwise_bags"] = elut_lw_bags_seen
        if quant_pairwise_rank_weight > 0.0:
            if q_rank_pairs_seen > 0:
                _record_part("quant_pairwise_rank_loss", q_rank_accum)
            loss_parts["quant_pairwise_rank_pairs"] = q_rank_pairs_seen
        if famo_balancer is not None or normalization == "famo":
            for _rf_k, _rf_v in raw_fam_accum.items():
                if raw_fam_w.get(_rf_k, 0.0) > 0.0:
                    _record_part(f"raw_fam_{_rf_k}", _rf_v / raw_fam_w[_rf_k])
        loss_parts["micro_batches"] = len(eff_chunks)
        if saw_res_l2:
            _record_part("pmhc_residual_l2", res_l2_accum)
        if saw_ms_l2:
            _record_part("ms_response_elution_l2", ms_l2_accum)
        if saw_delta_l2:
            _record_part("ms_elution_delta_l2", delta_l2_accum)
        if saw_tcr_l2:
            _record_part("tcr_raw_l2", tcr_l2_accum)
        if saw_tb_l2:
            _record_part("tcell_track_bias_l2", tb_l2_accum)
    else:
        model_dyn: Any = model
        model_dyn._tcell_tcr_drop_prob = float(tcell_tcr_drop_prob)
        model._fast_train_diagnostics = True
        model_dyn._need_pmhc_residual_diag = bool(elution_pmhc_residual_l2_weight > 0)
        model_dyn._full_diag_row_ids = full_diag_ids
        try:
            with feature_inputs(model), amp_ctx:
                all_outputs = model(combined_rows)
        finally:
            model_dyn._tcell_tcr_drop_prob = prev_tcr_drop
            model._fast_train_diagnostics = prev_fast_diag
            model_dyn._need_pmhc_residual_diag = prev_need_pmhc_res
            model_dyn._full_diag_row_ids = prev_full_diag_ids

        cur = 0
        outputs = all_outputs[cur : cur + n_main]
        cur += n_main
        pair_outputs = all_outputs[cur : cur + n_pair]
        cur += n_pair
        apc_outputs = all_outputs[cur : cur + n_apc]
        cur += n_apc
        swap_outputs = all_outputs[cur : cur + n_swap]
        cur += n_swap
        diff_outputs = all_outputs[cur : cur + n_diff]
        cur += n_diff
        id_outputs = all_outputs[cur : cur + n_id]

        famo_fam_losses: dict[str, float] = {}
        raw_fam_losses: dict[str, torch.Tensor] = {}
        loss, counts = batch_loss(
            model,
            rows,
            outputs,
            scales,
            normalization=normalization,
            endpoint_weights=endpoint_weights,
            famo_balancer=famo_balancer,
            famo_family_losses_out=famo_fam_losses if normalization == "famo" else None,
            raw_family_losses_out=raw_fam_losses,
        )
        if famo_balancer is not None or normalization == "famo":
            for _rf_k, _rf_v in raw_fam_losses.items():
                _record_part(f"raw_fam_{_rf_k}", _rf_v)
        if normalization == "famo" and famo_balancer is not None and famo_fam_losses:
            famo_w_after = famo_balancer.update(famo_fam_losses)
            for _fk, _fw in famo_w_after.items():
                loss_parts[f"famo_w_{_fk}"] = round(float(_fw), 4)
        _record_part("primary", loss)
        fast_elut_aux_pre = getattr(model, "_last_fast_elution_aux", None)
        if elution_listwise_weight > 0:
            elut_lw, elut_bags = elution_listwise_loss(
                rows,
                outputs,
                temperature=elution_listwise_temp,
                target=elution_listwise_target,
                fast_elut_aux=fast_elut_aux_pre,
            )
            if elut_lw is not None:
                loss = loss + float(elution_listwise_weight) * elut_lw.float()
                _record_part("elution_listwise_loss", elut_lw)
            loss_parts["elution_listwise_bags"] = elut_bags
        if quant_pairwise_rank_weight > 0:
            q_rank, q_pairs = quant_allele_pairwise_ranking_loss(
                rows,
                outputs,
                min_diff=quant_pairwise_min_diff,
                same_assay_for_affinity=quant_pairwise_same_assay,
            )
            if q_rank is not None:
                loss = loss + float(quant_pairwise_rank_weight) * q_rank.float()
                _record_part("quant_pairwise_rank_loss", q_rank)
            loss_parts["quant_pairwise_rank_pairs"] = q_pairs
        if processing_pairs:
            paired_loss = pair_loss(
                pair_outputs,
                logit_weight=processing_pair_logit_weight,
                selection_weight=processing_pair_selection_weight,
                margin=processing_pair_margin,
            )
            loss = loss + processing_pair_weight * paired_loss
            loss_parts["processing_pairs"] = len(processing_pairs)
            _record_part("processing_pair_loss", paired_loss)
            loss_parts["processing_pair_weight"] = processing_pair_weight
            if processing_pair_logit_weight:
                loss_parts["processing_pair_logit_weight"] = processing_pair_logit_weight
            if processing_pair_selection_weight:
                loss_parts["processing_pair_selection_weight"] = processing_pair_selection_weight
            if processing_pair_margin:
                loss_parts["processing_pair_margin"] = processing_pair_margin
        if apc_flat_rows:
            assert apc_contrast_options is not None
            apc_term, apc_parts = apc_contrast_loss(
                model,
                sel_draws,
                yld_draws,
                quant_draws=quant_draws,
                yield_weight=apc_contrast_options.get("yield_weight", 0.5),
                margin=apc_contrast_options.get("margin", 0.25),
                quant_weight=apc_contrast_options.get("quant_weight", 0.5),
                quant_rank_weight=apc_contrast_options.get("quant_rank_weight", 0.5),
                quant_scale=apc_contrast_options.get("quant_scale", 0.40),
                precomputed_outputs=apc_outputs,
                defer_sync=True,
            )
            if apc_term is not None:
                loss = loss + apc_contrast_options["weight"] * apc_term.float()
                _record_part("apc_contrast_loss", apc_term)
                for _k, _v in apc_parts.items():
                    _record_part(_k, _v)
        if bio_prior_anchor_weight > 0 and getattr(model, "apm_state", None) is not None:
            with feature_inputs(model), amp_ctx:
                bio_term, bio_parts = biological_prior_anchor_loss(model, rows, defer_sync=True)
            if bio_term is not None:
                loss = loss + float(bio_prior_anchor_weight) * bio_term.float()
                for _k, _v in bio_parts.items():
                    _record_part(_k, _v)
        if swap_rows:
            swap_term, swap_parts = allele_swap_loss(
                model,
                allele_swap_groups,
                temperature=allele_swap_temperature,
                precomputed_outputs=swap_outputs,
                defer_sync=True,
            )
            if swap_term is not None:
                loss = loss + float(allele_swap_weight) * swap_term.float()
                for _k, _v in swap_parts.items():
                    _record_part(_k, _v)
        if diff_rows:
            diff_term, diff_parts = allele_diff_loss(
                model,
                allele_diff_pairs,
                scales,
                beta=allele_diff_beta,
                precomputed_outputs=diff_outputs,
                defer_sync=True,
            )
            if diff_term is not None:
                loss = loss + float(allele_diff_weight) * diff_term.float()
                for _k, _v in diff_parts.items():
                    _record_part(_k, _v)
        if tcell_ranking_weight > 0:
            tc_rank, tc_pairs = tcell_ranking_loss(rows, outputs)
            if tc_rank is not None:
                loss = loss + float(tcell_ranking_weight) * tc_rank.float()
                _record_part("tcell_ranking_loss", tc_rank)
                loss_parts["tcell_ranking_pairs"] = tc_pairs
        if tcr_raw_l2_weight > 0:
            raw_tcr_terms = []
            for row, output in zip(rows, outputs, strict=True):
                if row.endpoint != "tcell_response":
                    continue
                for cand in output.diagnostics.get("candidates", ()):
                    for reg in cand.get("registers", ()):
                        tt = reg.get("tcell_terms")
                        if tt and "tcr_raw_propensity" in tt:
                            raw_tcr_terms.append(tt["tcr_raw_propensity"].float().pow(2))
            if raw_tcr_terms:
                tcr_raw_l2 = torch.stack(raw_tcr_terms).mean()
                loss = loss + float(tcr_raw_l2_weight) * tcr_raw_l2
                _record_part("tcr_raw_l2", tcr_raw_l2)
        if (
            tcell_track_bias_l2_weight > 0
            and getattr(model, "tcell_staged_head", None) is not None
            and any(row.endpoint == "tcell_response" for row in rows)
        ):
            tb_l2 = model.tcell_staged_head.track_bias_l2().float()
            loss = loss + float(tcell_track_bias_l2_weight) * tb_l2
            _record_part("tcell_track_bias_l2", tb_l2)
        tcell_binary_preds, tcell_binary_tgts, tcell_ordinal, swapped_logits = [], [], [], []
        include_tcell_ord = bool(getattr(model.config, "tcell_ordinal_loss_weight", 1.0) != 0)
        for row, output in zip(rows, outputs, strict=True):
            if row.endpoint != "tcell_response" or row.value is None:
                continue
            if include_tcell_ord and row.tcell_intensity is not None:
                with torch.no_grad():
                    parts = observation_loss_parts(
                        output, row, scales, include_ordinal=include_tcell_ord
                    )
                    assert parts is not None
                    tcell_binary_preds.append(parts["primary"])
                    if "conditional_ordinal" in parts:
                        tcell_ordinal.append(parts["conditional_ordinal"])
            else:
                tcell_binary_preds.append(output.value.detach())
                tcell_binary_tgts.append(float(observation_target(row)))
            if (
                tcell_coreceptor_swap_prob
                and row.value == 1
                and row.tcell_track is not None
                and len(row.mhc) == 1
                and row.mhc[0].class_override is None
                and row.context.coreceptor_override is None
            ):
                cls = row.mhc[0].mhc_class
                observed = row.context.coreceptor
                swapped = {("I", "CD8"): "CD4", ("II", "CD4"): "CD8"}.get((cls, observed))
                if swapped and torch.rand(()).item() < tcell_coreceptor_swap_prob:
                    swapped_logits.append(
                        model.tcell_staged_head.swapped_coreceptor_logit(
                            output.value, cls, observed, swapped
                        )
                    )
        if tcell_coreceptor_swap_prob:
            loss_parts["tcell_coreceptor_synthetic_n"] = len(swapped_logits)
            if swapped_logits:
                # BCE(target=0), scaled per measured assay row so the draw probability
                # controls the strength of the auxiliary signal even in small batches.
                swap_loss = F.softplus(torch.stack(swapped_logits)).sum() / len(rows)
                loss = loss + swap_loss
                _record_part("tcell_coreceptor_synthetic_loss", swap_loss)
        if tcell_binary_preds:
            with torch.no_grad():
                if len(tcell_binary_tgts) == len(tcell_binary_preds):
                    tb_p = torch.stack(tcell_binary_preds, dim=0)
                    tb_t = tb_p.new_tensor(tcell_binary_tgts)
                    _record_part("tcell_binary", F.binary_cross_entropy_with_logits(tb_p, tb_t))
                else:
                    # Mixed ordinal + non-ordinal rows: recompute cleanly in batch
                    tb_losses: list[torch.Tensor] = []
                    for row, output in zip(rows, outputs, strict=True):
                        if row.endpoint == "tcell_response" and row.value is not None:
                            tb_parts = observation_loss_parts(
                                output, row, scales, include_ordinal=False
                            )
                            assert tb_parts is not None
                            tb_losses.append(tb_parts["primary"])
                    _record_part("tcell_binary", torch.stack(tb_losses).mean())
        if tcell_ordinal:
            _record_part("tcell_conditional_ordinal", torch.stack(tcell_ordinal).mean())
            loss_parts["tcell_ordinal_weight"] = model.config.tcell_ordinal_loss_weight
        if ranking is not None:
            pairwise, pairs = ranking_loss(
                rows,
                outputs,
                ranking["endpoints"],
                grouping=ranking.get("grouping", "study"),
                include_censored=bool(ranking.get("include_censored", False)),
            )
            if pairwise is not None:
                loss = loss + ranking["weight"] * pairwise
                _record_part("ranking", pairwise)
            loss_parts["ranking_pairs"] = pairs
        if state_contrast is not None:
            with feature_inputs(model):
                contrast, contrast_rows = state_contrast_loss(model, rows)
            if contrast is not None:
                loss = loss + state_contrast["weight"] * contrast
                _record_part("state_contrast", contrast)
            loss_parts["state_contrast_rows"] = contrast_rows
        fast_elut_aux = getattr(model, "_last_fast_elution_aux", None)
        fast_elut_rids = fast_elut_aux["row_ids"] if fast_elut_aux is not None else frozenset()
        if elution_pmhc_residual_l2_weight > 0:
            res_chunks: list[torch.Tensor] = []
            if fast_elut_aux is not None and fast_elut_aux.get("pmhc_residual") is not None:
                res_chunks.append(fast_elut_aux["pmhc_residual"].float().pow(2))
            res_terms = []
            for row, output in zip(rows, outputs, strict=True):
                if row.endpoint != "elution_observation" or id(row) in fast_elut_rids:
                    continue
                for cand in output.diagnostics.get("candidates", ()):
                    for reg in cand.get("registers", ()):
                        et = reg.get("elution_terms")
                        if et and "pmhc_residual" in et:
                            res_terms.append(et["pmhc_residual"].float().pow(2))
            if res_terms:
                res_chunks.append(torch.stack(res_terms))
            if res_chunks:
                res_all = res_chunks[0] if len(res_chunks) == 1 else torch.cat(res_chunks, dim=0)
                res_l2 = res_all.mean()
                loss = loss + float(elution_pmhc_residual_l2_weight) * res_l2
                _record_part("pmhc_residual_l2", res_l2)
        if ms_response_elution_l2_weight > 0:
            ms_chunks: list[torch.Tensor] = []
            if fast_elut_aux is not None and fast_elut_aux.get("ms_response") is not None:
                ms_chunks.append(fast_elut_aux["ms_response"].float().pow(2))
            ms_terms = [
                output.components["ms_response"].float().pow(2)
                for row, output in zip(rows, outputs, strict=True)
                if row.endpoint == "elution_observation"
                and id(row) not in fast_elut_rids
                and "ms_response" in output.components
            ]
            if ms_terms:
                ms_chunks.append(torch.stack(ms_terms))
            if ms_chunks:
                ms_all = ms_chunks[0] if len(ms_chunks) == 1 else torch.cat(ms_chunks, dim=0)
                ms_l2 = ms_all.mean()
                loss = loss + float(ms_response_elution_l2_weight) * ms_l2
                _record_part("ms_response_elution_l2", ms_l2)
        if ms_elution_delta_l2_weight > 0:
            delta_chunks: list[torch.Tensor] = []
            if fast_elut_aux is not None and fast_elut_aux.get("ms_elution_delta") is not None:
                delta_chunks.append(fast_elut_aux["ms_elution_delta"].float().pow(2))
            delta_terms = [
                output.diagnostics["ms_elution_delta"].float().pow(2)
                for row, output in zip(rows, outputs, strict=True)
                if row.endpoint == "elution_observation"
                and id(row) not in fast_elut_rids
                and "ms_elution_delta" in output.diagnostics
            ]
            if delta_terms:
                delta_chunks.append(torch.stack(delta_terms))
            if delta_chunks:
                delta_all = (
                    delta_chunks[0] if len(delta_chunks) == 1 else torch.cat(delta_chunks, dim=0)
                )
                delta_l2 = delta_all.mean()
                loss = loss + float(ms_elution_delta_l2_weight) * delta_l2
                _record_part("ms_elution_delta_l2", delta_l2)
        if processing_bulk_decorr_weight > 0 and hasattr(model, "bulk_processing_probe"):
            bulk_items = [
                (row, output.components["ms_response"].float().detach())
                for row, output in zip(rows, outputs, strict=True)
                if row.endpoint == "bulk_observation" and "ms_response" in output.components
            ]
            if len(bulk_items) >= 4:
                bulk_rows = [row_b for row_b, _ in bulk_items]
                ms_list = []
                use_elut_delta = getattr(
                    model.config, "ms_elution_alkylation_delta", False
                ) and hasattr(model, "ms_elution_alkylation")
                with torch.no_grad():
                    for row_b, ms_b in bulk_items:
                        if use_elut_delta:
                            _, elut_d = model.ms_elution_alkylation(
                                row_b.peptide,
                                is_elution=True,
                                device=ms_b.device,
                                dtype=ms_b.dtype,
                            )
                            ms_list.append(ms_b + elut_d.float().detach())
                        else:
                            ms_list.append(ms_b)
                ms_vec = torch.stack(ms_list)
                ms_norm = (ms_vec - ms_vec.mean()) / (ms_vec.std(unbiased=False) + 1e-6)
                decorr_terms = []
                for cls_b in model.config.mhc_classes:
                    p_vec = model.bulk_processing_probe(bulk_rows, cls_b).float()
                    p_std = p_vec.std(unbiased=False)
                    p_valid = (p_std > 1e-6).to(dtype=p_vec.dtype)
                    p_norm = (p_vec - p_vec.mean()) / (p_std + 1e-6)
                    decorr_terms.append(p_valid * (p_norm * ms_norm).mean().pow(2))
                if decorr_terms:
                    decorr_loss = torch.stack(decorr_terms).mean()
                    loss = loss + float(processing_bulk_decorr_weight) * decorr_loss
                    _record_part("processing_bulk_decorr", decorr_loss)
        if crystal_register_loss_weight > 0:
            reg_ce_terms = []
            reg_scale = (
                math.log(10.0)
                if getattr(model.config, "register_pooling_mode", "normalized") == "thermodynamic"
                else 1.0
            )
            for row_cr, out_cr in zip(rows, outputs, strict=True):
                cr_meta = row_cr.provenance.get("crystal_register")
                if not isinstance(cr_meta, dict) or "core_start" not in cr_meta:
                    continue
                target_start = int(cr_meta["core_start"])
                cands_diag = out_cr.diagnostics.get("candidates") or ()
                if not cands_diag:
                    continue
                regs = cands_diag[0].get("registers") or ()
                if not regs:
                    continue
                reg0 = regs[0]
                starts = reg0.get("starts") or ()
                cand_scores = reg0.get("candidate_scores")
                direction = int(reg0.get("direction", 1))
                if cand_scores is None or len(starts) < 2 or target_start not in starts:
                    continue
                t_idx = starts.index(target_start)
                log_probs = F.log_softmax(direction * cand_scores.float() * reg_scale, dim=0)
                reg_ce_terms.append(-log_probs[t_idx])
            if reg_ce_terms:
                reg_ce = torch.stack(reg_ce_terms).mean()
                loss = loss + float(crystal_register_loss_weight) * reg_ce
                _record_part("crystal_register_ce", reg_ce)
                loss_parts["crystal_register_n"] = len(reg_ce_terms)
        if id_rows:
            identity_loss, identity_counts = batch_loss(model, identity_rows, id_outputs, scales)
            loss = loss + identity_weight * identity_loss
            _record_part("identity", identity_loss)
            counts = dict(Counter(counts) + Counter(identity_counts))
        loss = loss.float()
        if not loss.requires_grad:
            raise ValueError("batch contains no trainable loss; frozen rows belong in evaluation")
        is_cuda_step = loss.device.type == "cuda"
        if not is_cuda_step and not torch.isfinite(loss):
            raise ValueError("nonfinite training loss")
        loss.backward()
    named_params = list(model.named_parameters())
    coverage: dict[str, dict[str, Any]] = {}
    grad_names: list[str] = []
    grad_tensors: list[torch.Tensor] = []
    for name, parameter in named_params:
        gradient = parameter.grad
        if gradient is not None:
            grad_names.append(name)
            grad_tensors.append(gradient.detach())
        if track_coverage:
            coverage[name] = {
                "gradient_norm": 0.0,
                "gradient_present": gradient is not None,
                "frozen": name in model.frozen_parameters,
            }
    before: dict[str, torch.Tensor] = {}
    if track_coverage:
        for name, parameter in named_params:
            before[name] = parameter.detach().clone()
    grad_norm_t: torch.Tensor | None = None
    if grad_clip_norm is not None:
        grad_norm_t = torch.nn.utils.clip_grad_norm_(
            [parameter for _, parameter in named_params if parameter.grad is not None],
            grad_clip_norm,
        )
    # Single batched host transfer for loss, grad_norm, and all deferred loss_parts
    # (eliminates 12-20 mid-step CUDA pipeline flushes before backward/optimizer.step).
    scalar_keys = list(deferred_loss_parts.keys())
    scalar_tensors: list[torch.Tensor] = [loss.detach().float().reshape(())]
    if grad_norm_t is not None:
        scalar_tensors.append(grad_norm_t.detach().float().reshape(()))
    g_stack_fast: torch.Tensor | None = None
    if grad_tensors and not track_coverage and grad_clip_norm is None:
        g_norms_t = torch._foreach_norm(grad_tensors)
        g_stack_fast = torch.stack(
            g_norms_t if g_norms_t[0].dtype == torch.float32 else [t.float() for t in g_norms_t]
        )
        scalar_tensors.append(torch.isfinite(g_stack_fast).all().float().reshape(()))
    for sk in scalar_keys:
        scalar_tensors.append(deferred_loss_parts[sk].to(device=loss.device, dtype=torch.float32))
    scalar_vals = torch.stack(scalar_tensors).cpu().tolist()
    val_cursor = 0
    loss_val = float(scalar_vals[val_cursor])
    val_cursor += 1
    grad_norm: float | None = None
    if grad_norm_t is not None:
        grad_norm = float(scalar_vals[val_cursor])
        val_cursor += 1
    g_all_finite = True
    if g_stack_fast is not None:
        g_all_finite = bool(scalar_vals[val_cursor] > 0.5)
        val_cursor += 1
    for sk in scalar_keys:
        loss_parts[sk] = float(scalar_vals[val_cursor])
        val_cursor += 1

    if not math.isfinite(loss_val):
        optimizer.zero_grad(set_to_none=True)
        raise ValueError("nonfinite training loss")
    if grad_tensors:
        # Single fused multi-tensor norm check (replaces 400+ individual .norm() + isfinite() ops).
        if track_coverage:
            g_norms_t = torch._foreach_norm(grad_tensors)
            g_norm_list = torch.stack([t.float() for t in g_norms_t]).cpu().tolist()
            for name, g_t, g_norm in zip(grad_names, grad_tensors, g_norm_list, strict=True):
                if not math.isfinite(g_norm) and not bool(torch.isfinite(g_t).all()):
                    optimizer.zero_grad(set_to_none=True)
                    raise ValueError(f"nonfinite gradient: {name}")
                coverage[name]["gradient_norm"] = float(g_norm)
        elif grad_clip_norm is None:
            if not g_all_finite and g_stack_fast is not None:
                for name, g_t, g_norm in zip(
                    grad_names, grad_tensors, g_stack_fast.cpu().tolist(), strict=True
                ):
                    if not math.isfinite(g_norm) and not bool(torch.isfinite(g_t).all()):
                        optimizer.zero_grad(set_to_none=True)
                        raise ValueError(f"nonfinite gradient: {name}")
        elif grad_norm is not None and not math.isfinite(grad_norm):
            for name, g_t in zip(grad_names, grad_tensors, strict=True):
                if not bool(torch.isfinite(g_t).all()):
                    optimizer.zero_grad(set_to_none=True)
                    raise ValueError(f"nonfinite gradient: {name}")
    optimizer.step()
    if track_coverage:
        record_feature_updates(model, before)
        p_dets = [parameter.detach() for _, parameter in named_params]
        b_dets = [before[name] for name, _ in named_params]
        p_norms_t = torch._foreach_norm(p_dets) if p_dets else ()
        diffs = torch._foreach_sub(p_dets, b_dets) if p_dets else ()
        c_norms_t = torch._foreach_norm(diffs) if diffs else ()
        ev_counts_t: list[torch.Tensor] = []
        for (name, parameter), p_det, b_det in zip(named_params, p_dets, b_dets, strict=True):
            if parameter.grad is not None:
                evidence = parameter.grad.ne(0) & p_det.ne(b_det)
                model.trained_elements[name] = (
                    model.trained_elements[name].to(parameter.device) | evidence
                )
                ev_counts_t.append(evidence.sum())
            else:
                ev_counts_t.append(p_det.new_zeros((), dtype=torch.long))
        if named_params:
            p_norm_list = torch.stack([t.float() for t in p_norms_t]).cpu().tolist()
            for (name, parameter), p_norm in zip(named_params, p_norm_list, strict=True):
                if not math.isfinite(p_norm) and not bool(torch.isfinite(parameter.detach()).all()):
                    raise ValueError(f"nonfinite parameter after optimizer update: {name}")
            c_norm_list = torch.stack([t.float() for t in c_norms_t]).cpu().tolist()
            ev_cnt_list = torch.stack(ev_counts_t).cpu().tolist()
            for (name, _), change, count in zip(
                named_params, c_norm_list, ev_cnt_list, strict=True
            ):
                coverage[name]["update_norm"] = float(change)
                coverage[name]["gradient_and_update"] = int(count) > 0
                coverage[name]["gradient_and_update_elements"] = int(count)
        model.trained_parameters.update(
            name for name, evidence in coverage.items() if evidence["gradient_and_update"]
        )
    elif not is_cuda_step:
        if named_params:
            p_dets = [parameter.detach() for _, parameter in named_params]
            p_norms_t = torch._foreach_norm(p_dets)
            p_stack = torch.stack(
                p_norms_t if p_norms_t[0].dtype == torch.float32 else [t.float() for t in p_norms_t]
            )
            if not bool(torch.isfinite(p_stack).all().item()):
                for (name, parameter), p_norm in zip(
                    named_params, p_stack.cpu().tolist(), strict=True
                ):
                    if not math.isfinite(p_norm) and not bool(
                        torch.isfinite(parameter.detach()).all()
                    ):
                        raise ValueError(f"nonfinite parameter after optimizer update: {name}")
    for row in rows:
        if row.value is not None and row.endpoint != "identity":
            track = model.assay_selection(row)
            if track is not None:
                model.assay_support[track.key] += 1
            tcell_track = model.tcell_selection(row)
            if tcell_track is not None:
                model.tcell_support[tcell_track.key]["binary"] += 1
                if row.tcell_intensity is not None:
                    model.tcell_support[tcell_track.key]["conditional_ordinal"] += 1
    updated = {name for name, evidence in coverage.items() if evidence["gradient_and_update"]}
    for target, support in model.support.items():
        if parameter_dependencies(model, target) & updated:
            support["validation"] = "not_evaluated"
    if track_coverage:
        for row in (*rows, *(identity_rows if identity_weight > 0 else ())):
            if row.endpoint != "identity":
                continue
            for name, label in row.identity_labels.items():
                if name.startswith("peptide_source:"):
                    category = name.split(":", 1)[1]
                    index = model.config.source_categories.index(category)
                    parameter_name = "identity_heads.peptide_source.weight"
                    parameter = model.get_parameter(parameter_name)
                    if (
                        parameter.grad is not None
                        and (
                            parameter.grad[index].ne(0)
                            & (parameter.detach()[index] - before[parameter_name][index]).ne(0)
                        ).any()
                    ):
                        model.source_label_support[category].add(label)
    for name, count in counts.items():
        model.support[name]["observations"] = int(model.support[name]["observations"]) + count
        if name in model.config.identity_tasks:
            prefixes = (f"identity_heads.{name}.",)
            exact_match = False
        elif name in model.assay_endpoints:
            if getattr(model.config, "assay_head_mode", "nonlinear") in (
                "monotone_scalar",
                "monotone_calibrated",
            ):
                prefixes = (
                    f"assay_layer.scale_factors.endpoint.{name}",
                    f"assay_layer.bias_factors.endpoint.{name}",
                )
            else:
                prefixes = (f"assay_layer.factors.endpoint.{name}",)
            exact_match = True
        elif getattr(model.config, "pmhc_biophysics_core", False) and name in (
            "half_life",
            "koff",
            "kon",
            "td50",
        ):
            prefixes = (
                ("biophysics_core.kon_head.", "biophysics_core.kon_pocket_scale")
                if name == "kon"
                else ("biophysics_core.td50_",)
                if name == "td50"
                else ("biophysics_core.koff_head.",)
            )
            exact_match = False
        elif name in model.heads:
            prefixes = (f"heads.{name}.",)
            exact_match = False
        else:
            prefixes = (f"offsets.{name}.",)
            exact_match = False
        trained = any(
            evidence["gradient_and_update"]
            for parameter, evidence in coverage.items()
            if (
                parameter in prefixes
                if exact_match
                else any(parameter.startswith(p) for p in prefixes)
            )
        )
        if name == "tcell_response" and model.config.tcell_tracks and track_coverage:
            trained = any(
                coverage[parameter]["gradient_and_update"]
                for parameter in model.tcell_assay_layer.dependencies(ordinal=False)
            )
        if trained:
            model.support[name]["status"] = "directly_supervised"
        if model.support[name]["status"] != "pretrained_frozen":
            model.support[name]["validation"] = "not_evaluated"
    return {
        "loss": loss_val,
        "loss_parts": loss_parts,
        **({"grad_norm": grad_norm} if grad_clip_norm is not None else {}),
        "counts": counts,
        "coverage": coverage,
    }


def coverage_summary(steps: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Count gradient-driven updates, never count weight-decay movement as training."""
    parameters: dict[str, dict[str, Any]] = {}
    for step in steps:
        for name, evidence in step["coverage"].items():
            record = parameters.setdefault(
                name,
                {
                    "gradient_steps": 0,
                    "update_steps": 0,
                    "gradient_and_update_steps": 0,
                    "max_gradient_norm": 0.0,
                    "trainable_steps": 0,
                },
            )
            record["gradient_steps"] += evidence["gradient_norm"] > 0
            record["trainable_steps"] += not evidence.get("frozen", False)
            record["update_steps"] += evidence["update_norm"] > 0
            record["gradient_and_update_steps"] += evidence["gradient_and_update"]
            record["max_gradient_norm"] = max(
                record["max_gradient_norm"], evidence["gradient_norm"]
            )
    return {
        "parameters": parameters,
        "untrained_parameters": [
            name
            for name, value in parameters.items()
            if value["trainable_steps"] and not value["gradient_and_update_steps"]
        ],
    }


def save_checkpoint(
    path: str | Path,
    model: ModularPresto,
    scales: dict[str, TargetScale],
    *,
    optimizer: torch.optim.Optimizer | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    if type(model) is not ModularPresto:
        raise ValueError("cannot save a historical model as a current training checkpoint")
    validate_freezing(model)
    payload = {
        "format": MODEL_VERSION,
        "config": model.config.to_dict(),
        "state_dict": model.state_dict(),
        "scales": {key: asdict(value) for key, value in scales.items()},
        "support": model.support,
        "assay_support": model.assay_support,
        "tcell_support": model.tcell_support,
        "trained_parameters": sorted(model.trained_parameters),
        "element_coverage": {
            "masks": {name: value.cpu() for name, value in model.trained_elements.items()},
            "complete_history": sorted(model.element_history_complete),
        },
        "frozen_targets": list(model.frozen_targets),
        "frozen_parameters": sorted(model.frozen_parameters),
        "trained_features": {key: sorted(value) for key, value in model.trained_features.items()},
        "exposed_features": {key: sorted(value) for key, value in model.exposed_features.items()},
        "source_label_support": {
            key: sorted(value) for key, value in model.source_label_support.items()
        },
        "metadata": metadata or {},
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
    }
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def load_checkpoint(
    path: str | Path, *, device: str = "cpu"
) -> tuple[ModularPresto, dict[str, TargetScale], dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=True)
    model: Any
    if payload.get("format") == "presto.modular.v2":
        from ..legacy.modular_v2 import ModularConfig as HistoricalConfig
        from ..legacy.modular_v2 import ModularPresto as HistoricalPresto

        model = HistoricalPresto(HistoricalConfig.from_dict(payload["config"])).to(device)
    elif payload.get("format") == "presto.shared.v3":
        from ..legacy.shared_v3 import PrestoConfig as HistoricalConfig
        from ..legacy.shared_v3 import Presto as HistoricalPresto

        model = HistoricalPresto(HistoricalConfig.from_dict(payload["config"])).to(device)
    elif payload.get("format") == "presto.shared.v4":
        from ..legacy.shared_v4 import PrestoConfig as HistoricalConfig
        from ..legacy.shared_v4 import Presto as HistoricalPresto

        model = HistoricalPresto(HistoricalConfig.from_dict(payload["config"])).to(device)
    elif payload.get("format") == "presto.shared.v5":
        from ..legacy.shared_v5 import PrestoConfig as HistoricalConfig
        from ..legacy.shared_v5 import Presto as HistoricalPresto

        model = HistoricalPresto(HistoricalConfig.from_dict(payload["config"])).to(device)
    elif payload.get("format") == "presto.shared.v6":
        from ..legacy.shared_v6 import PrestoConfig as HistoricalConfig
        from ..legacy.shared_v6 import Presto as HistoricalPresto

        model = HistoricalPresto(HistoricalConfig.from_dict(payload["config"])).to(device)
    elif payload.get("format") == MODEL_VERSION:
        cfg_data = dict(payload["config"])
        if (
            cfg_data.get("imgt_pocket_cross") or cfg_data.get("direct_pocket_bilinear")
        ) and "imgt_pocket_slot_scheme" not in cfg_data:
            sd = payload.get("state_dict") or {}
            dpb_v = sd.get("direct_pocket_bilinear.by_class.I.mhc_v")
            if dpb_v is None:
                dpb_v = sd.get("direct_pocket_bilinear.by_class.II.mhc_v")
            ipc_ln = sd.get("imgt_pocket_cross.direct_mlp.0.weight")
            if (dpb_v is not None and dpb_v.shape[0] == NUM_LEGACY_POCKET_SLOTS) or (
                ipc_ln is not None and ipc_ln.shape[0] == (9 + NUM_LEGACY_POCKET_SLOTS) * 16 + 2
            ):
                cfg_data["imgt_pocket_slot_scheme"] = POCKET_SLOT_SCHEME_LEGACY58
        model = ModularPresto(ModularConfig.from_dict(cfg_data)).to(device)
    else:
        raise ValueError("incompatible checkpoint format")
    sd_to_load = dict(payload["state_dict"])
    model_sd = model.state_dict()
    legacy_ms_only = (
        payload.get("format") == MODEL_VERSION
        and set(sd_to_load) != set(model_sd)
        and all(k.startswith("ms_assay.") for k in (set(sd_to_load) ^ set(model_sd)))
    )
    if legacy_ms_only:
        for k in list(sd_to_load):
            if k not in model_sd:
                del sd_to_load[k]
        for k, v in model_sd.items():
            if k not in sd_to_load:
                sd_to_load[k] = v.detach().clone()
    model.load_state_dict(sd_to_load, strict=True)
    if set(payload["support"]) != set(model.support):
        raise ValueError("checkpoint support/module mismatch")
    allowed = {"random/untrained", "indirectly_trained", "directly_supervised", "pretrained_frozen"}
    for name, value in payload["support"].items():
        if value.get("status") not in allowed or value.get("observations", -1) < 0:
            raise ValueError(f"invalid checkpoint support: {name}")
    model.support = payload["support"]
    trained = set(payload["trained_parameters"])
    if legacy_ms_only:
        trained = {k for k in trained if k in model_sd or not k.startswith("ms_assay.")}
    if trained - dict(model.named_parameters()).keys():
        raise ValueError("checkpoint training coverage refers to absent parameters")
    model.trained_parameters = trained
    if hasattr(model, "assay_support"):
        support = payload.get("assay_support")
        if (
            not isinstance(support, dict)
            or set(support) != set(model.assay_support)
            or any(type(value) is not int or value < 0 for value in support.values())
        ):
            raise ValueError("invalid checkpoint assay support")
        model.assay_support = support
    if hasattr(model, "tcell_support"):
        support = payload.get("tcell_support", {})
        if (
            not isinstance(support, dict)
            or set(support) != set(model.tcell_support)
            or any(
                not isinstance(value, dict)
                or set(value) != {"binary", "conditional_ordinal"}
                or any(type(count) is not int or count < 0 for count in value.values())
                for value in support.values()
            )
        ):
            raise ValueError("invalid checkpoint T-cell support")
        model.tcell_support = support
    # v5 already saved coordinate evidence. Changing its reader to historical
    # inference must not erase that evidence or fabricate complete zero masks.
    if hasattr(model, "trained_elements"):
        evidence = payload.get("element_coverage")
        if evidence is None:
            model.element_history_complete = set()
        else:
            masks, complete = evidence.get("masks"), evidence.get("complete_history")
            parameters = dict(model.named_parameters())
            if legacy_ms_only and isinstance(masks, dict) and isinstance(complete, list):
                masks = {
                    k: v
                    for k, v in masks.items()
                    if k in parameters or not k.startswith("ms_assay.")
                }
                for name, param in parameters.items():
                    if name not in masks and name.startswith("ms_assay."):
                        masks[name] = torch.zeros_like(param, dtype=torch.bool, device="cpu")
                complete = [k for k in complete if k in parameters or not k.startswith("ms_assay.")]
            if (
                not isinstance(masks, dict)
                or set(masks) != set(parameters)
                or not isinstance(complete, list)
                or set(complete) - set(parameters)
            ):
                raise ValueError("invalid checkpoint element coverage names")
            for name, mask in masks.items():
                if (
                    not isinstance(mask, torch.Tensor)
                    or mask.dtype != torch.bool
                    or mask.shape != parameters[name].shape
                ):
                    raise ValueError("invalid checkpoint element coverage mask")
            model.trained_elements = masks
            model.element_history_complete = set(complete)
    source_support = payload.get("source_label_support", {})
    if set(source_support) != set(model.config.source_categories) or any(
        not isinstance(values, list) or set(values) - {"present", "absent"}
        for values in source_support.values()
    ):
        raise ValueError("invalid checkpoint peptide source output support")
    model.source_label_support = {key: set(value) for key, value in source_support.items()}
    for key in ("trained_features", "exposed_features"):
        values = payload.get(key)
        if not isinstance(values, dict) or set(values) != set(model.feature_layout):
            raise ValueError("checkpoint input-feature support/module mismatch")
        for name, indices in values.items():
            size = len(model.feature_layout[name][1])
            if not isinstance(indices, list) or any(
                type(i) is not int or not 0 <= i < size for i in indices
            ):
                raise ValueError("invalid checkpoint input-feature evidence")
            getattr(model, key)[name] = set(indices)
    if any(
        model.trained_features[name] - model.exposed_features[name] for name in model.feature_layout
    ):
        raise ValueError("trained feature lacks exposure evidence")
    scales = {key: TargetScale(**value) for key, value in payload["scales"].items()}
    expected = {name for name in model.config.endpoints if not endpoint_spec(name).binary}
    if set(scales) != expected:
        raise ValueError("checkpoint scaler/endpoint mismatch")
    declared = payload.get("frozen_targets", [])
    frozen = payload.get("frozen_parameters", [])
    if not isinstance(declared, list) or not isinstance(frozen, list):
        raise ValueError("invalid checkpoint freeze contract")
    restored_freeze = freeze_dependencies(model, declared)
    if restored_freeze["parameters"] != sorted(frozen):
        raise ValueError("checkpoint frozen dependencies disagree with target declarations")
    return model, scales, payload


def initialize_from_checkpoint(
    model: ModularPresto,
    path: str | Path,
    *,
    allow_task_removal: bool = False,
    allow_apc_expansion: bool = False,
    allow_apc_vocab_expansion: bool = False,
    allow_pathway_expansion: bool = False,
    allow_junction_expansion: bool = False,
    allow_shared_processing_expansion: bool = False,
    allow_interaction_expansion: bool = False,
    allow_tcell_staging_expansion: bool = False,
) -> dict[str, Any]:
    """Transfer compatible tasks; retained scalers keep learned output meanings."""
    previous, scales, payload = load_checkpoint(path, device=str(model.device))
    if type(model) is not ModularPresto or type(previous) is not ModularPresto:
        raise ValueError(
            "historical checkpoint feature contracts require frozen-code reproduction, "
            "not warm-start"
        )
    old, new = asdict(previous.config), asdict(model.config)
    if type(allow_interaction_expansion) is not bool:
        raise ValueError("allow_interaction_expansion must be boolean")
    old_im = old.get("interaction_mode", "mean")
    new_im = new.get("interaction_mode", "mean")
    old_gse = bool(old.get("groove_segment_embedding", False))
    new_gse = bool(new.get("groove_segment_embedding", False))
    old_gte = bool(old.get("groove_topology_embedding", False))
    new_gte = bool(new.get("groove_topology_embedding", False))
    old_imgt = bool(old.get("imgt_groove_embedding", False))
    new_imgt = bool(new.get("imgt_groove_embedding", False))
    old_ipc = bool(old.get("imgt_pocket_cross", False))
    new_ipc = bool(new.get("imgt_pocket_cross", False))
    old_pss = str(old.get("imgt_pocket_slot_scheme", POCKET_SLOT_SCHEME_UNION46))
    new_pss = str(new.get("imgt_pocket_slot_scheme", POCKET_SLOT_SCHEME_UNION46))
    has_any_pocket_module = (
        old_ipc
        or bool(old.get("direct_pocket_bilinear", False))
        or bool(old.get("elution_pocket_bilinear", False))
        or bool(old.get("stability_pocket_bilinear", False))
        or bool(old.get("imgt_pocket_allele_encoder", False))
        or bool(old.get("imgt_allele_assay_offset", False))
    )
    pocket_scheme_upgraded = has_any_pocket_module and (
        (old_pss == POCKET_SLOT_SCHEME_LEGACY58 and new_pss == POCKET_SLOT_SCHEME_UNION46)
        or (old_pss == POCKET_SLOT_SCHEME_UNION46 and new_pss == POCKET_SLOT_SCHEME_UNION58)
        or (old_pss == POCKET_SLOT_SCHEME_UNION46 and new_pss == POCKET_SLOT_SCHEME_GROOVE91)
    )
    pocket_scheme_superset = old_pss == POCKET_SLOT_SCHEME_UNION46 and new_pss in (
        POCKET_SLOT_SCHEME_UNION58,
        POCKET_SLOT_SCHEME_GROOVE91,
    )
    old_ema = bool(old.get("elution_mhc_abundance", False))
    new_ema = bool(new.get("elution_mhc_abundance", False))
    old_c1o = bool(old.get("class1_overhang_registers", False))
    new_c1o = bool(new.get("class1_overhang_registers", False))
    old_tcst = bool(old.get("tcell_class_specific_tcr", False))
    new_tcst = bool(new.get("tcell_class_specific_tcr", False))
    old_tras = bool(old.get("tcell_register_aligned_supply", False))
    new_tras = bool(new.get("tcell_register_aligned_supply", False))
    old_ccao = bool(old.get("class_conditioned_assay_offset", False))
    new_ccao = bool(new.get("class_conditioned_assay_offset", False))
    old_dpb = bool(old.get("direct_pocket_bilinear", False))
    new_dpb = bool(new.get("direct_pocket_bilinear", False))
    old_dpbs = bool(old.get("direct_pocket_bilinear_shared", False))
    new_dpbs = bool(new.get("direct_pocket_bilinear_shared", False))
    old_ipae = bool(old.get("imgt_pocket_allele_encoder", False))
    new_ipae = bool(new.get("imgt_pocket_allele_encoder", False))
    old_msad = bool(old.get("ms_elution_alkylation_delta", False))
    new_msad = bool(new.get("ms_elution_alkylation_delta", False))
    old_bdbo = bool(old.get("bulk_digest_boundary_only", False))
    new_bdbo = bool(new.get("bulk_digest_boundary_only", False))
    old_bdmc = bool(old.get("bulk_digest_missed_cleavage", False))
    new_bdmc = bool(new.get("bulk_digest_missed_cleavage", False))
    old_efcw = bool(old.get("elution_flank_cnn_w12", False))
    new_efcw = bool(new.get("elution_flank_cnn_w12", False))
    old_tcth = bool(old.get("tcell_thymic_tolerance", False))
    new_tcth = bool(new.get("tcell_thymic_tolerance", False))
    old_tccb = bool(old.get("tcell_class_bias", False))
    new_tccb = bool(new.get("tcell_class_bias", False))
    old_mtpm = bool(old.get("monotonic_tpm_gate", False))
    new_mtpm = bool(new.get("monotonic_tpm_gate", False))
    old_mdap = bool(old.get("monotonic_discrete_apm_gate", False))
    new_mdap = bool(new.get("monotonic_discrete_apm_gate", False))
    old_tstr = bool(old.get("tcell_shared_tcr_trunk", False))
    new_tstr = bool(new.get("tcell_shared_tcr_trunk", False))
    old_tutf = bool(old.get("tcell_unknown_track_fallback", False))
    new_tutf = bool(new.get("tcell_unknown_track_fallback", False))
    old_iaao = bool(old.get("imgt_allele_assay_offset", False))
    new_iaao = bool(new.get("imgt_allele_assay_offset", False))
    old_epb = bool(old.get("elution_pocket_bilinear", False))
    new_epb = bool(new.get("elution_pocket_bilinear", False))
    old_spb = bool(old.get("stability_pocket_bilinear", False))
    new_spb = bool(new.get("stability_pocket_bilinear", False))
    old_gcc = bool(old.get("groove_cross_chain", False))
    new_gcc = bool(new.get("groove_cross_chain", False))
    old_qae = bool(old.get("query_anchor_embedding", False))
    new_qae = bool(new.get("query_anchor_embedding", False))
    old_gpp = bool(old.get("groove_pocket_pool", False))
    new_gpp = bool(new.get("groove_pocket_pool", False))
    old_coop = bool(old.get("interaction_cooperativity", False))
    new_coop = bool(new.get("interaction_cooperativity", False))
    old_pfr = bool(old.get("pmhc_pfr_conditioning", False))
    new_pfr = bool(new.get("pmhc_pfr_conditioning", False))
    old_ref = bool(old.get("pmhc_refine", False))
    new_ref = bool(new.get("pmhc_refine", False))
    old_rpm = old.get("register_pooling_mode", "normalized")
    new_rpm = new.get("register_pooling_mode", "normalized")
    old_ahm = str(old.get("assay_head_mode", "nonlinear"))
    new_ahm = str(new.get("assay_head_mode", "nonlinear"))
    assay_head_upgraded = old_ahm == "nonlinear" and new_ahm in (
        "monotone_scalar",
        "monotone_calibrated",
    )
    old_etg = bool(old.get("elution_transmission_gating", False))
    new_etg = bool(new.get("elution_transmission_gating", False))
    old_mal = bool(old.get("ms_assay_layer", False))
    new_mal = bool(new.get("ms_assay_layer", False))
    old_upb = bool(old.get("unified_pocket_bilinear", False))
    new_upb = bool(new.get("unified_pocket_bilinear", False))
    old_pbc = bool(old.get("pmhc_biophysics_core", False))
    new_pbc = bool(new.get("pmhc_biophysics_core", False))
    old_adaln = bool(old.get("apc_adaln_swiglu", False))
    new_adaln = bool(new.get("apc_adaln_swiglu", False))
    old_cle = bool(old.get("continuous_length_encoder", False))
    new_cle = bool(new.get("continuous_length_encoder", False))
    old_exo = bool(old.get("exogenous_loading_bypass", False))
    new_exo = bool(new.get("exogenous_loading_bypass", False))
    old_cpw = bool(old.get("composable_processing_pathways", False))
    new_cpw = bool(new.get("composable_processing_pathways", False))
    old_sca = bool(old.get("source_context_abundance", False))
    new_sca = bool(new.get("source_context_abundance", False))
    old_tbc = bool(old.get("tcell_bio_context", False))
    new_tbc = bool(new.get("tcell_bio_context", False))
    old_c2t = float(old.get("class2_register_temp", 1.0))
    new_c2t = float(new.get("class2_register_temp", 1.0))
    old_ugg = bool(old.get("unified_groove_geometry", False))
    new_ugg = bool(new.get("unified_groove_geometry", False))
    old_gg2 = bool(old.get("groove_geometry_v2", False))
    new_gg2 = bool(new.get("groove_geometry_v2", False))
    old_rd = bool(old.get("receptor_docking", False))
    new_rd = bool(new.get("receptor_docking", False))
    old_mt = bool(old.get("mhc_trafficking", False))
    new_mt = bool(new.get("mhc_trafficking", False))
    interaction_expanded = (
        (old_im == "anchor_v2" and new_im == "anchor_v3")
        or (not old_gse and new_gse)
        or (not old_gte and new_gte)
        or (not old_imgt and new_imgt)
        or (not old_ipc and new_ipc)
        or pocket_scheme_upgraded
        or (not old_ema and new_ema)
        or (not old_c1o and new_c1o)
        or (not old_tcst and new_tcst)
        or (not old_tras and new_tras)
        or (not old_ccao and new_ccao)
        or (not old_dpb and new_dpb)
        or (not old_dpbs and new_dpbs)
        or (not old_ipae and new_ipae)
        or (not old_msad and new_msad)
        or (not old_bdbo and new_bdbo)
        or (not old_bdmc and new_bdmc)
        or (not old_efcw and new_efcw)
        or (old_tcth != new_tcth)
        or (not old_tccb and new_tccb)
        or (not previous.config.tcell_class_coreceptor and model.config.tcell_class_coreceptor)
        or (not old_mtpm and new_mtpm)
        or (old_mdap != new_mdap)
        or (not old_tstr and new_tstr)
        or (not old_tutf and new_tutf)
        or (not old_iaao and new_iaao)
        or (not old_epb and new_epb)
        or (not old_spb and new_spb)
        or (not old_gcc and new_gcc)
        or (not old_qae and new_qae)
        or (not old_gpp and new_gpp)
        or (not old_coop and new_coop)
        or (not old_pfr and new_pfr)
        or (not old_ref and new_ref)
        or (old_rpm == "normalized" and new_rpm == "thermodynamic")
        or assay_head_upgraded
        or (not old_etg and new_etg)
        or (not old_mal and new_mal)
        or (not old_upb and new_upb)
        or (not old_pbc and new_pbc)
        or (not old_adaln and new_adaln)
        or (not old_cle and new_cle)
        or (not old_exo and new_exo)
        or (not old_cpw and new_cpw)
        or (not old_sca and new_sca)
        or (not old_tbc and new_tbc)
        or (abs(old_c2t - new_c2t) > 1e-9)
        or (not old_ugg and new_ugg)
        or (not old_gg2 and new_gg2)
        or (not old_rd and new_rd)
        or (not old_mt and new_mt)
    )
    if old_im != new_im and not (old_im == "anchor_v2" and new_im == "anchor_v3"):
        raise ValueError(f"unsupported interaction_mode migration: {old_im} -> {new_im}")
    if old_gse and not new_gse:
        raise ValueError("cannot remove pretrained groove_segment_embedding")
    if old_gte and not new_gte:
        raise ValueError("cannot remove pretrained groove_topology_embedding")
    if old_imgt and not new_imgt:
        raise ValueError("cannot remove pretrained imgt_groove_embedding")
    if old_ipc and not new_ipc:
        raise ValueError("cannot remove pretrained imgt_pocket_cross")
    if (old_ipc or old_dpb) and old_pss != new_pss and not pocket_scheme_upgraded:
        raise ValueError(f"unsupported imgt_pocket_slot_scheme migration: {old_pss} -> {new_pss}")
    if old_ema and not new_ema:
        raise ValueError("cannot remove pretrained elution_mhc_abundance")
    if old_c1o and not new_c1o:
        raise ValueError("cannot remove pretrained class1_overhang_registers")
    if old_tcst and not new_tcst:
        raise ValueError("cannot remove pretrained tcell_class_specific_tcr")
    if old_tras and not new_tras:
        raise ValueError("cannot remove pretrained tcell_register_aligned_supply")
    if old_ccao and not new_ccao:
        raise ValueError("cannot remove pretrained class_conditioned_assay_offset")
    if old_dpb and not new_dpb and not new_upb:
        raise ValueError("cannot remove pretrained direct_pocket_bilinear")
    if old_dpbs and not new_dpbs and not new_upb:
        raise ValueError("cannot remove pretrained direct_pocket_bilinear_shared")
    if old_ipae and not new_ipae:
        raise ValueError("cannot remove pretrained imgt_pocket_allele_encoder")
    if old_msad and not new_msad:
        raise ValueError("cannot remove pretrained ms_elution_alkylation_delta")
    if old_bdbo and not new_bdbo:
        raise ValueError("cannot remove pretrained bulk_digest_boundary_only")
    if old_bdmc and not new_bdmc:
        raise ValueError("cannot remove pretrained bulk_digest_missed_cleavage")
    if old_efcw and not new_efcw:
        raise ValueError("cannot remove pretrained elution_flank_cnn_w12")
    if old_tcth and not new_tcth and not allow_interaction_expansion:
        raise ValueError("cannot remove pretrained tcell_thymic_tolerance")
    if previous.config.tcell_class_coreceptor and not model.config.tcell_class_coreceptor:
        raise ValueError("cannot remove pretrained tcell_class_coreceptor")
    if old_tccb and not new_tccb:
        raise ValueError("cannot remove pretrained tcell_class_bias")
    if old_mtpm and not new_mtpm:
        raise ValueError("cannot remove pretrained monotonic_tpm_gate")
    if old_mdap and not new_mdap and not allow_interaction_expansion:
        raise ValueError("cannot remove pretrained monotonic_discrete_apm_gate")
    if old_ugg and not new_ugg:
        raise ValueError("cannot remove pretrained unified_groove_geometry")
    if old_gg2 and not new_gg2:
        raise ValueError("cannot remove pretrained groove_geometry_v2")
    if old_rd and not new_rd:
        raise ValueError("cannot remove pretrained receptor_docking")
    if old_mt and not new_mt:
        raise ValueError("cannot remove pretrained mhc_trafficking")
    if old_iaao and not new_iaao:
        raise ValueError("cannot remove pretrained imgt_allele_assay_offset")
    if old_epb and not new_epb and not new_upb:
        raise ValueError("cannot remove pretrained elution_pocket_bilinear")
    if old_spb and not new_spb and not new_upb and not new_pbc:
        raise ValueError("cannot remove pretrained stability_pocket_bilinear")
    if old_adaln and not new_adaln:
        raise ValueError("cannot remove pretrained apc_adaln_swiglu")
    if old_gcc and not new_gcc:
        raise ValueError("cannot remove pretrained groove_cross_chain")
    if old_qae and not new_qae:
        raise ValueError("cannot remove pretrained query_anchor_embedding")
    if old_gpp and not new_gpp:
        raise ValueError("cannot remove pretrained groove_pocket_pool")
    if old_coop and not new_coop:
        raise ValueError("cannot remove pretrained interaction_cooperativity")
    if old_pfr and not new_pfr:
        raise ValueError("cannot remove pretrained pmhc_pfr_conditioning")
    if old_ref and not new_ref:
        raise ValueError("cannot remove pretrained pmhc_refine")
    if old_rpm != new_rpm and not (old_rpm == "normalized" and new_rpm == "thermodynamic"):
        raise ValueError(f"unsupported register_pooling_mode migration: {old_rpm} -> {new_rpm}")
    if old_ahm != new_ahm and not assay_head_upgraded:
        raise ValueError(f"unsupported assay_head_mode migration: {old_ahm} -> {new_ahm}")
    if allow_interaction_expansion != interaction_expanded:
        raise ValueError(
            "expanding pMHC interaction/readout architecture requires explicit "
            "allow_interaction_expansion"
        )
    if type(allow_tcell_staging_expansion) is not bool:
        raise ValueError("allow_tcell_staging_expansion must be boolean")
    old_tcs = bool(old.get("tcell_staged", False))
    new_tcs = bool(new.get("tcell_staged", False))
    tcell_staging_added = not old_tcs and new_tcs
    if old_tcs and not new_tcs:
        raise ValueError("cannot remove pretrained tcell_staged head")
    if allow_tcell_staging_expansion != tcell_staging_added:
        raise ValueError("enabling tcell_staged requires explicit allow_tcell_staging_expansion")
    if type(allow_shared_processing_expansion) is not bool:
        raise ValueError("allow_shared_processing_expansion must be boolean")
    shared_added = not old["elution_shared_processing"] and new["elution_shared_processing"]
    if allow_shared_processing_expansion != shared_added:
        raise ValueError(
            "adding shared processing requires explicit allow_shared_processing_expansion"
        )
    if old["elution_shared_processing"] and not new["elution_shared_processing"]:
        raise ValueError("cannot remove pretrained shared processing")
    if type(allow_junction_expansion) is not bool:
        raise ValueError("allow_junction_expansion must be boolean")
    junction_added = not old["elution_junction_processing"] and new["elution_junction_processing"]
    if allow_junction_expansion != junction_added:
        raise ValueError("adding junction processing requires explicit allow_junction_expansion")
    if old["elution_junction_processing"] and not new["elution_junction_processing"]:
        raise ValueError("cannot remove pretrained junction processing")
    if type(allow_pathway_expansion) is not bool:
        raise ValueError("allow_pathway_expansion must be boolean")
    pathway_added = not old["elution_pathway_conditioning"] and new["elution_pathway_conditioning"]
    if allow_pathway_expansion != pathway_added:
        raise ValueError("adding pathway conditioning requires explicit allow_pathway_expansion")
    if old["elution_pathway_conditioning"] and not new["elution_pathway_conditioning"]:
        raise ValueError("cannot remove pretrained pathway conditioning")
    apc_keys = {
        "components",
        "component_activity_units",
        "machinery_profiles",
        "machinery_references",
        "cell_types",
        "cytokines",
        "cytokine_dose_units",
        "cytokine_duration_features",
        "processing_pathways",
        "interventions",
    }
    if type(allow_apc_vocab_expansion) is not bool:
        raise ValueError("allow_apc_vocab_expansion must be boolean")
    if allow_apc_expansion and allow_apc_vocab_expansion:
        raise ValueError("allow_apc_expansion and allow_apc_vocab_expansion are mutually exclusive")
    if allow_apc_expansion and (
        not getattr(model, "harmonized_apc", False)
        or previous.config.state_bottleneck
        or any(old[k] for k in apc_keys)
    ):
        raise ValueError(
            "APC expansion requires a context-unallocated parent and harmonized target"
        )
    if allow_apc_vocab_expansion:
        if not getattr(model, "harmonized_apc", False):
            raise ValueError("APC vocabulary expansion requires harmonized APC target")
        for k in apc_keys:
            ov, nv = old[k], new[k]
            if isinstance(ov, dict):
                if not isinstance(nv, dict) or any(nv.get(dk) != dv for dk, dv in ov.items()):
                    raise ValueError(f"APC vocabulary expansion must preserve existing {k}")
            elif not (set(ov) <= set(nv)):
                raise ValueError(f"APC vocabulary expansion must be a superset for {k}")
    # Endpoint/identity unions may grow; feature slots may not silently change meaning.
    shared_contract = {
        "assay_mode",
        "max_length",
        "d_model",
        "n_layers",
        "n_heads",
        "d_ff",
        "peptide_context",
        "species_defaults",
        "identity_threshold",
    }
    if previous.has_pmhc and model.has_pmhc:
        shared_contract.update({"mhc_classes", "register_pooling"})
    if previous.has_context and model.has_context:
        shared_contract.add("auxiliary_context")
    if (
        (
            "peptide_source" in previous.config.identity_tasks
            and "peptide_source" in model.config.identity_tasks
        )
        or any(name.startswith("peptide_source:") for name in previous.config.auxiliary_context)
        and model.has_context
    ):
        shared_contract.add("source_categories")
    if (
        previous.has_pmhc
        and model.has_pmhc
        or previous.config.context_species
        and model.config.context_species
        or any(
            task.endswith("species")
            for task in set(previous.config.identity_tasks) & set(model.config.identity_tasks)
        )
    ):
        shared_contract.add("species")
    if previous.has_context and model.has_context:
        shared_contract.add("context_species")
    if previous.has_cellular and model.has_cellular:
        shared_contract.update({"components", "component_activity_units", "machinery_profiles"})
        shared_contract.update(
            {
                "machinery_references",
                "cell_types",
                "cytokines",
                "cytokine_dose_units",
                "cytokine_duration_features",
                "processing_pathways",
                "interventions",
                "ordinal_scales",
            }
        )
    if previous.has_digest and model.has_digest:
        shared_contract.update({"enzymes", "preparation_features", "preparation_units"})
    if previous.has_cellular and model.has_cellular or previous.has_digest and model.has_digest:
        shared_contract.add("source_context")
    if previous.has_ms and model.has_ms:
        shared_contract.update({"acquisition_features", "acquisition_units"})
    if any(
        endpoint_spec(name).observation_covariates
        for name in set(previous.config.endpoints) & set(model.config.endpoints)
    ):
        shared_contract.update({"observation_features", "observation_units"})
    for domain, contract in previous.config.quantity_domains.items():
        if (
            domain in model.config.quantity_domains
            and model.config.quantity_domains[domain] != contract
        ):
            raise ValueError(f"incompatible pretrained measurement domain: {domain}")
    # A newly added elution output has no learned staging contract to preserve.
    # Existing presentation outputs still require the identical dependency path.
    if "elution_observation" in previous.config.endpoints and (
        getattr(previous, "staged_elution", False) or model.staged_elution
    ):
        shared_contract.update(
            {"elution_staging", "elution_affinity_endpoint", "elution_detach_affinity"}
        )
        old, new = ({"elution_staging": "legacy_joint", **side} for side in (old, new))
    for key in shared_contract:
        if (allow_apc_expansion or allow_apc_vocab_expansion) and key in apc_keys:
            continue
        if old[key] != new[key]:
            raise ValueError(f"incompatible pretrained feature contract: {key}")
    old_tracks = set(previous.config.assay_tracks)
    new_tracks = set(model.config.assay_tracks)
    removed_tracks = old_tracks - new_tracks
    if removed_tracks and not allow_task_removal:
        raise ValueError("pretrained assay-track removal requires an explicit migration")
    old_tcell_tracks = set(previous.config.tcell_tracks)
    new_tcell_tracks = set(model.config.tcell_tracks)
    removed_tcell_tracks = old_tcell_tracks - new_tcell_tracks
    if removed_tcell_tracks and not allow_task_removal:
        raise ValueError("pretrained T-cell-track removal requires an explicit migration")
    removed_tasks = (set(previous.config.endpoints) | set(previous.config.identity_tasks)) - (
        set(model.config.endpoints) | set(model.config.identity_tasks)
    )
    if removed_tasks and not allow_task_removal:
        raise ValueError("pretrained task removal requires an explicit migration")
    current = {name: value.clone() for name, value in model.state_dict().items()}
    pocket_overlap = pocket_slot_overlap_mapping(old_pss, new_pss) if pocket_scheme_upgraded else []
    old_n_pockets = len(pocket_slot_specs(old_pss)) if pocket_scheme_upgraded else 0
    new_n_pockets = len(pocket_slot_specs(new_pss)) if pocket_scheme_upgraded else 0
    inherited, projected = [], {}
    dpb_prefixes = (
        "direct_pocket_bilinear.",
        "elution_pocket_bilinear.",
        "stability_pocket_bilinear.",
    )
    ln_pocket_mlp_specs = (
        ("imgt_pocket_cross.direct_mlp.", 9, 16),
        ("imgt_pocket_allele_encoder.mlp.", 0, 16),
        ("qual_binding_allele_offset.mlp.", 0, 8),
        ("elution_mhc_abundance_pocket.mlp.", 0, 8),
        ("biophysics_core.tm0_pocket.mlp.", 0, 8),
    )

    def _migrate_ln_pocket_tensor(
        dst: torch.Tensor, src: torch.Tensor, prefix_slots: int, d_aa: int
    ) -> None:
        dst.zero_()
        pref = prefix_slots * d_aa
        if dst.dim() == 1:
            if pref > 0:
                dst[:pref] = src[:pref]
            for old_s, new_s in pocket_overlap:
                o0 = pref + old_s * d_aa
                n0 = pref + new_s * d_aa
                dst[n0 : n0 + d_aa] = src[o0 : o0 + d_aa]
            dst[-2:] = src[-2:]
        else:
            if pref > 0:
                dst[:, :pref] = src[:, :pref]
            for old_s, new_s in pocket_overlap:
                o0 = pref + old_s * d_aa
                n0 = pref + new_s * d_aa
                dst[:, n0 : n0 + d_aa] = src[:, o0 : o0 + d_aa]
            dst[:, -2:] = src[:, -2:]

    for name, value in previous.state_dict().items():
        if (
            pocket_scheme_upgraded
            and not pocket_scheme_superset
            and name.startswith("imgt_pocket_cross.direct_mlp.")
        ):
            # Re-init direct_mlp cleanly for non-superset legacy58 -> union46 migration.
            continue
        if name not in current:
            if (
                allow_task_removal
                or (
                    allow_tcell_staging_expansion
                    and name.startswith("tcell_assay_layer.positivity_decoder.")
                )
                or (
                    allow_interaction_expansion
                    and name == "tcell_staged_head.stab_weight_raw.II"
                    and new_tcst
                )
                or (
                    allow_interaction_expansion
                    and name.startswith("digest_fusion.")
                    and getattr(model.config, "bulk_digest_boundary_only", False)
                    and not getattr(previous.config, "bulk_digest_boundary_only", False)
                )
                or (
                    allow_interaction_expansion
                    and assay_head_upgraded
                    and name.startswith("assay_layer.factors.")
                )
                or (
                    allow_interaction_expansion
                    and new_upb
                    and name.startswith(
                        (
                            "direct_pocket_bilinear.",
                            "elution_pocket_bilinear.",
                            "stability_pocket_bilinear.",
                        )
                    )
                )
                or (
                    allow_interaction_expansion
                    and new_pbc
                    and name.startswith(
                        (
                            "heads.half_life.",
                            "heads.koff.",
                            "heads.kon.",
                            "heads.td50.",
                            "assay_layer.decoder.",
                            "assay_class_offset.",
                            "stability_pocket_bilinear.",
                            "stability_dg_coupling.",
                            "stability_class_offset.",
                            "stability_method_offset.",
                        )
                    )
                )
                or (
                    allow_interaction_expansion
                    and old_mdap
                    and not new_mdap
                    and name in ("apm_state.discrete_mono_raw", "apm_state.discrete_mono_sign")
                )
                or (
                    allow_interaction_expansion
                    and old_tcth
                    and not new_tcth
                    and name.startswith("tcell_staged_head.thymic_theta_raw.")
                )
            ):
                continue
            raise ValueError(f"incompatible pretrained module: {name}")
        old_layout, new_layout = previous.feature_layout.get(name), model.feature_layout.get(name)
        if old_layout != new_layout and old_layout is not None and new_layout is not None:
            axis, old_labels = old_layout
            new_axis, new_labels = new_layout
            if axis != new_axis or current[name].shape[1 - axis] != value.shape[1 - axis]:
                raise ValueError(f"incompatible pretrained input feature layout: {name}")
            removed = set(old_labels) - set(new_labels)
            removable_prefixes = []
            if name in ("context_fusion.0.weight", "elution_processing.0.weight"):
                if previous.has_tcr and not model.has_tcr:
                    removable_prefixes += ["full_peptide:", "tcr_a:", "tcr_b:"]
                if previous.has_cellular and not model.has_cellular:
                    removable_prefixes += [
                        "source_",
                        "n_terminus:",
                        "c_terminus:",
                        "cell_type:",
                        "cytokine:",
                        "component:",
                        "activity:",
                        "delivery:",
                    ]
                if previous.has_coreceptor and not model.has_coreceptor:
                    removable_prefixes += ["coreceptor:"]
            if any(not label.startswith(tuple(removable_prefixes)) for label in removed):
                raise ValueError(f"retained function loses active input features: {name}")
            old_positions = {label: index for index, label in enumerate(old_labels)}
            if allow_apc_vocab_expansion and name in (
                "apm_state.encoder.weight",
                "elution_shared.apc_encoder.weight",
            ):
                current[name].zero_()
            copied = []
            for j, label in enumerate(new_labels):
                if label not in old_positions:
                    continue
                i = old_positions[label]
                if axis == 1:
                    current[name][:, j] = value[:, i]
                else:
                    current[name][j] = value[i]
                copied.append(label)
            projected[name] = {
                "copied": copied,
                "new": sorted(set(new_labels) - set(old_labels)),
                "removed": sorted(set(old_labels) - set(new_labels)),
            }
        elif current[name].shape != value.shape:
            if allow_apc_vocab_expansion and name in (
                "apm_state.mask_i",
                "apm_state.mask_ii",
                "apm_state.tpm_mono_mask",
                "apm_state.discrete_mono_sign",
                "elution_shared.apc_mask_i",
                "elution_shared.apc_mask_ii",
                "elution_shared.pan_yield_caps",
            ):
                pass
            elif (
                allow_apc_vocab_expansion
                and name in ("apm_state.tpm_mono_raw", "apm_state.discrete_mono_raw")
                and hasattr(previous, "apm_state")
                and hasattr(model, "apm_state")
            ):
                prev_cols = cast(Sequence[Any], previous.apm_state.columns)
                cur_cols = cast(Sequence[Any], model.apm_state.columns)
                old_cols = {col[0]: idx for idx, col in enumerate(prev_cols)}
                current[name].zero_()
                for j, col in enumerate(cur_cols):
                    if col[0] in old_cols:
                        current[name][j] = value[old_cols[col[0]]]
            elif allow_apc_vocab_expansion and name in (
                "tcell_staged_head.context_proj.weight",
                "tcell_assay_layer.intensity_decoder.0.weight",
                "tcell_assay_layer.positivity_decoder.0.weight",
            ):
                from ..models.modular_support import tcell_context_feature_names

                d_m = model.config.d_model
                old_ctx = tcell_context_feature_names(previous)
                new_ctx = tcell_context_feature_names(model)
                old_pos = {lbl: idx for idx, lbl in enumerate(old_ctx)}
                current[name].zero_()
                if name == "tcell_staged_head.context_proj.weight":
                    for j, lbl in enumerate(new_ctx):
                        if lbl in old_pos:
                            current[name][:, j] = value[:, old_pos[lbl]]
                else:
                    # [pmhc(d_m), tcell_context(len(ctx)), track_factors(tail)]
                    tail_w = value.shape[1] - d_m - len(old_ctx)
                    current[name][:, :d_m] = value[:, :d_m]
                    for j, lbl in enumerate(new_ctx):
                        if lbl in old_pos:
                            current[name][:, d_m + j] = value[:, d_m + old_pos[lbl]]
                    if tail_w > 0:
                        current[name][:, -tail_w:] = value[:, -tail_w:]
            elif (
                allow_apc_vocab_expansion
                and name == "elution_shared.yield_theta"
                and hasattr(previous, "elution_shared")
                and hasattr(model, "elution_shared")
            ):
                old_pan = {
                    col[0]: idx for idx, col in enumerate(previous.elution_shared.pan_columns)
                }
                current[name].zero_()
                for j, col in enumerate(model.elution_shared.pan_columns):
                    if col[0] in old_pan:
                        current[name][j] = value[old_pan[col[0]]]
            elif (
                allow_apc_vocab_expansion
                and name
                in (
                    "elution_shared.hla_locus_gain",
                    "elution_shared.hla_locus_router.weight",
                    "elution_shared.hla_locus_router.bias",
                )
                and hasattr(previous, "elution_shared")
                and hasattr(model, "elution_shared")
            ):
                old_hla = {
                    col[0]: idx for idx, col in enumerate(previous.elution_shared.hla_columns)
                }
                current[name].zero_()
                for j, col in enumerate(model.elution_shared.hla_columns):
                    if col[0] in old_hla:
                        current[name][j] = value[old_hla[col[0]]]
            elif (
                allow_interaction_expansion
                and name == "interaction_anchor_proj.weight"
                and old_im == "anchor_v2"
                and new_im == "anchor_v3"
            ):
                d = model.config.d_model
                current[name].zero_()
                for old_slot, new_slot in ((0, 0), (1, 1), (2, 4), (3, 7), (4, 8)):
                    current[name][:, new_slot * d : (new_slot + 1) * d] = value[
                        :, old_slot * d : (old_slot + 1) * d
                    ]
            elif (
                allow_interaction_expansion
                and pocket_scheme_upgraded
                and name.startswith(dpb_prefixes)
                and (
                    name.endswith(".mhc_v")
                    or name.endswith(".mhc_bias")
                    or name.endswith(".shared_mhc_v")
                    or name.endswith(".shared_mhc_bias")
                )
            ):
                # Keep random init on newly added `by_class.*.mhc_v` slots so bilinear
                # readouts receive O(1) step-1 gradients (no 0*0 saddle point), while
                # zeroing `mhc_bias`/`shared_mhc_v`/`shared_mhc_bias` guarantees exact 0.0
                # step-0 output shift because readout weights on new slots are zero-init.
                if not name.endswith(".mhc_v") or name.endswith(".shared_mhc_v"):
                    current[name].zero_()
                for old_s, new_s in pocket_overlap:
                    current[name][new_s] = value[old_s]
            elif (
                allow_interaction_expansion
                and pocket_scheme_upgraded
                and name.startswith(dpb_prefixes)
                and (
                    name.endswith(".linear_energy.weight")
                    or name.endswith(".shared_linear_energy.weight")
                    or name.endswith(".mlp.0.weight")
                )
            ):
                current[name].zero_()
                for p in range(9):
                    for old_s, new_s in pocket_overlap:
                        current[name][:, p * new_n_pockets + new_s] = value[
                            :, p * old_n_pockets + old_s
                        ]
                current[name][:, -3:] = value[:, -3:]
            elif (
                allow_interaction_expansion
                and pocket_scheme_upgraded
                and name.startswith(dpb_prefixes)
                and (
                    name.endswith(".len_linear.weight") or name.endswith(".len_cont_linear.weight")
                )
            ):
                current[name].zero_()
                for old_s, new_s in pocket_overlap:
                    current[name][:, new_s] = value[:, old_s]
            elif (
                allow_interaction_expansion
                and pocket_scheme_upgraded
                and pocket_scheme_superset
                and any(
                    name.startswith(pfx) and name[len(pfx) :] in ("0.weight", "0.bias", "1.weight")
                    for pfx, _, _ in ln_pocket_mlp_specs
                )
            ):
                for pfx, pref_slots, d_aa in ln_pocket_mlp_specs:
                    if name.startswith(pfx):
                        _migrate_ln_pocket_tensor(current[name], value, pref_slots, d_aa)
                        break
            elif (
                allow_interaction_expansion
                and assay_head_upgraded
                and name == "assay_layer.decoder.0.weight"
            ):
                # Slice biological d_model columns from legacy [hidden, assay_factors] decoder,
                # excising the nonlinear assay-factor shortcut while preserving learned ΔG weights.
                current[name] = value[:, : current[name].shape[1]].clone()
            else:
                raise ValueError(f"incompatible pretrained module: {name}")
        elif name in ("apm_state.discrete_mono_sign", "apm_state.tpm_mono_mask"):
            # Deterministic structural sign/mask buffers from current config & apc_columns();
            # never overwrite with older checkpoints (e.g. pre-repertoire-editor exemption).
            pass
        else:
            current[name] = value
        inherited.append(name)
    if (
        "elution_stability_weight" in current
        and "elution_stability_weight" not in previous.state_dict()
    ):
        current["elution_stability_weight"].zero_()
    # Exact lossless warm-start decomposition when upgrading DirectPocketBilinearHead
    # from class-disjoint -> shared + Δ_class (`u_shared + u_delta[c] == u_old[c]` exactly).
    shared_dpb_decomposed: list[str] = []
    if (
        allow_interaction_expansion
        and getattr(model.config, "direct_pocket_bilinear_shared", False)
        and not getattr(previous.config, "direct_pocket_bilinear_shared", False)
        and "I" in model.config.mhc_classes
        and "II" in model.config.mhc_classes
    ):
        for suffix in ("pep_u", "mhc_v", "pep_bias", "mhc_bias"):
            k_i = f"direct_pocket_bilinear.by_class.I.{suffix}"
            k_ii = f"direct_pocket_bilinear.by_class.II.{suffix}"
            k_s = f"direct_pocket_bilinear.shared_{suffix}"
            if k_i in current and k_ii in current and k_s in current:
                v_i = current[k_i].clone()
                v_ii = current[k_ii].clone()
                avg = 0.5 * (v_i + v_ii)
                current[k_s] = avg
                current[k_i] = v_i - avg
                current[k_ii] = v_ii - avg
                shared_dpb_decomposed.append(suffix)
    # Warm-start migration from legacy v4.x (assay_layer.decoder + direct_pocket_bilinear)
    # into v5.0 (PMHCBiophysicsCore + UnifiedPocketBilinearBasis) with near-zero step-0 shock.
    v50_warm_transferred: list[str] = []
    if allow_interaction_expansion:
        prev_sd = previous.state_dict()
        ic50_sc = scales.get("ic50") if isinstance(scales, Mapping) else None
        mu_ic50 = float(ic50_sc.mean) if ic50_sc is not None else 2.5
        sd_ic50 = max(1e-6, float(ic50_sc.scale)) if ic50_sc is not None else 1.4
        if hasattr(model, "biophysics_core") and not hasattr(previous, "biophysics_core"):
            if isinstance(scales, Mapping):
                model.biophysics_core.set_target_scales(scales)
                current["biophysics_core.scale_means"] = (
                    model.biophysics_core.scale_means.detach().clone()
                )
                current["biophysics_core.scale_stds"] = (
                    model.biophysics_core.scale_stds.detach().clone()
                )
            base_kd = float(
                model.biophysics_core.koff_center - model.biophysics_core.kon_center + 9.0
            )
            if (
                "biophysics_core.koff_head.0.weight" in current
                and "assay_layer.decoder.0.weight" in prev_sd
                and current["biophysics_core.koff_head.0.weight"].shape
                == prev_sd["assay_layer.decoder.0.weight"].shape
                and current["biophysics_core.koff_head.2.weight"].shape
                == prev_sd["assay_layer.decoder.2.weight"].shape
            ):
                current["biophysics_core.koff_head.0.weight"] = prev_sd[
                    "assay_layer.decoder.0.weight"
                ].to(dtype=current["biophysics_core.koff_head.0.weight"].dtype)
                current["biophysics_core.koff_head.0.bias"] = prev_sd[
                    "assay_layer.decoder.0.bias"
                ].to(dtype=current["biophysics_core.koff_head.0.bias"].dtype)
                current["biophysics_core.koff_head.2.weight"] = (
                    prev_sd["assay_layer.decoder.2.weight"].to(
                        dtype=current["biophysics_core.koff_head.2.weight"].dtype
                    )
                    * sd_ic50
                )
                current["biophysics_core.koff_head.2.bias"] = prev_sd[
                    "assay_layer.decoder.2.bias"
                ].to(dtype=current["biophysics_core.koff_head.2.bias"].dtype) * sd_ic50 + (
                    mu_ic50 - base_kd
                )
                v50_warm_transferred.append("biophysics_core.koff_head<-assay_layer.decoder")
        if (
            hasattr(model, "unified_pocket_bilinear")
            and not hasattr(previous, "unified_pocket_bilinear")
            and hasattr(previous, "direct_pocket_bilinear")
            and model.unified_pocket_bilinear.n_pocket_slots
            == previous.direct_pocket_bilinear.n_pocket_slots
        ):
            r_new = int(model.unified_pocket_bilinear.d_rank)
            old_u_key = "direct_pocket_bilinear.by_class.I.pep_u"
            if old_u_key in prev_sd:
                r_old = int(prev_sd[old_u_key].shape[-1])
                if r_new >= r_old > 0:
                    rank_scale = (float(r_new) / float(r_old)) ** 0.25
                    classes_avail = [
                        c
                        for c in ("I", "II")
                        if f"direct_pocket_bilinear.by_class.{c}.pep_u" in prev_sd
                    ]

                    def _dpb_by_class(suffix: str) -> dict[str, torch.Tensor]:
                        out_c: dict[str, torch.Tensor] = {}
                        s_val = prev_sd.get(f"direct_pocket_bilinear.shared_{suffix}")
                        for c in classes_avail:
                            val = prev_sd[f"direct_pocket_bilinear.by_class.{c}.{suffix}"]
                            if s_val is not None:
                                val = val + s_val
                            out_c[c] = val
                        return out_c

                    def _dpb_mean(suffix: str) -> torch.Tensor:
                        parts = list(_dpb_by_class(suffix).values())
                        return sum(parts[1:], parts[0].clone()) / float(len(parts))

                    if classes_avail:
                        has_cls_res = bool(
                            getattr(model.unified_pocket_bilinear, "class_aa_residual", False)
                        )
                        for target_k, cls_k, suffix in (
                            (
                                "unified_pocket_bilinear.shared_pep_u",
                                "unified_pocket_bilinear.cls_pep_u",
                                "pep_u",
                            ),
                            (
                                "unified_pocket_bilinear.shared_mhc_v",
                                "unified_pocket_bilinear.cls_mhc_v",
                                "mhc_v",
                            ),
                        ):
                            by_c = _dpb_by_class(suffix)
                            mean_v = sum(list(by_c.values())[1:], next(iter(by_c.values())).clone())
                            mean_v = mean_v / float(len(by_c))
                            dst = current[target_k].clone()
                            dst[..., :r_old] = mean_v.to(dtype=dst.dtype) * rank_scale
                            if r_new > r_old:
                                dst[..., r_old:] = dst[..., r_old:] * 0.05
                            current[target_k] = dst
                            if has_cls_res and cls_k in current:
                                cls_dst = torch.zeros_like(current[cls_k])
                                for c_i, c_name in enumerate(("I", "II")):
                                    if c_name in by_c:
                                        cls_dst[c_i, ..., :r_old] = (by_c[c_name] - mean_v).to(
                                            dtype=cls_dst.dtype
                                        ) * rank_scale
                                current[cls_k] = cls_dst
                        for target_k, cls_k, suffix in (
                            (
                                "unified_pocket_bilinear.shared_pep_bias",
                                "unified_pocket_bilinear.cls_pep_bias",
                                "pep_bias",
                            ),
                            (
                                "unified_pocket_bilinear.shared_mhc_bias",
                                "unified_pocket_bilinear.cls_mhc_bias",
                                "mhc_bias",
                            ),
                        ):
                            by_c = _dpb_by_class(suffix)
                            mean_v = sum(list(by_c.values())[1:], next(iter(by_c.values())).clone())
                            mean_v = mean_v / float(len(by_c))
                            current[target_k] = mean_v.to(dtype=current[target_k].dtype)
                            if has_cls_res and cls_k in current:
                                cls_dst = torch.zeros_like(current[cls_k])
                                for c_i, c_name in enumerate(("I", "II")):
                                    if c_name in by_c:
                                        cls_dst[c_i] = (by_c[c_name] - mean_v).to(
                                            dtype=cls_dst.dtype
                                        )
                                current[cls_k] = cls_dst
                        if "direct_pocket_bilinear.len_u" in prev_sd:
                            dst_lu = current["unified_pocket_bilinear.len_u"].clone()
                            dst_lu[..., :r_old] = (
                                prev_sd["direct_pocket_bilinear.len_u"].to(dtype=dst_lu.dtype)
                                * rank_scale
                            )
                            if r_new > r_old:
                                dst_lu[..., r_old:] = dst_lu[..., r_old:] * 0.05
                            current["unified_pocket_bilinear.len_u"] = dst_lu
                            current["unified_pocket_bilinear.len_bias"] = prev_sd[
                                "direct_pocket_bilinear.len_bias"
                            ].to(dtype=current["unified_pocket_bilinear.len_bias"].dtype)
                            current["unified_pocket_bilinear.len_linear.weight"] = prev_sd[
                                "direct_pocket_bilinear.len_linear.weight"
                            ].to(dtype=current["unified_pocket_bilinear.len_linear.weight"].dtype)
                            current["unified_pocket_bilinear.len_linear.bias"] = prev_sd[
                                "direct_pocket_bilinear.len_linear.bias"
                            ].to(dtype=current["unified_pocket_bilinear.len_linear.bias"].dtype)
                        aff_mult = sd_ic50 if hasattr(model, "biophysics_core") else 1.0
                        if "direct_pocket_bilinear.shared_linear_energy.weight" in prev_sd:
                            for p_end in ("weight", "bias"):
                                src_k = f"direct_pocket_bilinear.shared_linear_energy.{p_end}"
                                dst_k = (
                                    f"unified_pocket_bilinear.task_readouts.affinity"
                                    f".shared_linear.{p_end}"
                                )
                                current[dst_k] = (
                                    prev_sd[src_k].to(dtype=current[dst_k].dtype) * aff_mult
                                )
                        for c in classes_avail:
                            for p_end in ("weight", "bias"):
                                src_k = f"direct_pocket_bilinear.by_class.{c}.linear_energy.{p_end}"
                                dst_k = (
                                    f"unified_pocket_bilinear.task_readouts.affinity"
                                    f".by_class.{c}.linear.{p_end}"
                                )
                                if src_k in prev_sd and dst_k in current:
                                    current[dst_k] = (
                                        prev_sd[src_k].to(dtype=current[dst_k].dtype) * aff_mult
                                    )
                        current["unified_pocket_bilinear.task_bias_scale.affinity"] = torch.tensor(
                            aff_mult,
                            dtype=current["unified_pocket_bilinear.task_bias_scale.affinity"].dtype,
                            device=current[
                                "unified_pocket_bilinear.task_bias_scale.affinity"
                            ].device,
                        )
                        current["unified_pocket_bilinear.task_len_scale.affinity"] = torch.tensor(
                            aff_mult,
                            dtype=current["unified_pocket_bilinear.task_len_scale.affinity"].dtype,
                            device=current[
                                "unified_pocket_bilinear.task_len_scale.affinity"
                            ].device,
                        )
                        current["unified_pocket_bilinear.task_len_scale.elution"] = torch.tensor(
                            0.0,
                            dtype=current["unified_pocket_bilinear.task_len_scale.elution"].dtype,
                            device=current["unified_pocket_bilinear.task_len_scale.elution"].device,
                        )
                        v50_warm_transferred.append(
                            "unified_pocket_bilinear<-direct_pocket_bilinear"
                        )
    model.load_state_dict(current, strict=True)
    model.assay_support = {key: previous.assay_support.get(key, 0) for key in model.assay_support}
    model.tcell_support = {
        key: previous.tcell_support.get(key, {"binary": 0, "conditional_ordinal": 0})
        for key in model.tcell_support
    }
    model.trained_parameters.update(previous.trained_parameters & set(inherited))
    for name in inherited:
        if name not in model.trained_elements:
            continue
        if name not in previous.element_history_complete:
            model.element_history_complete.discard(name)
        old_mask = previous.trained_elements[name].to(model.device)
        if name in projected:
            model.trained_elements[name] = model.trained_elements[name].to(model.device)
            axis, old_labels = previous.feature_layout[name]
            new_positions = {label: i for i, label in enumerate(model.feature_layout[name][1])}
            for i, label in enumerate(old_labels):
                if label not in new_positions:
                    continue
                j = new_positions[label]
                if axis == 1:
                    model.trained_elements[name][:, j] = old_mask[:, i]
                else:
                    model.trained_elements[name][j] = old_mask[i]
        elif (
            allow_apc_vocab_expansion
            and name in ("apm_state.tpm_mono_raw", "apm_state.discrete_mono_raw")
            and hasattr(previous, "apm_state")
            and hasattr(model, "apm_state")
            and old_mask.shape != model.trained_elements[name].shape
        ):
            model.trained_elements[name] = model.trained_elements[name].to(model.device)
            model.trained_elements[name].zero_()
            prev_cols = cast(Sequence[Any], previous.apm_state.columns)
            cur_cols = cast(Sequence[Any], model.apm_state.columns)
            old_cols = {col[0]: idx for idx, col in enumerate(prev_cols)}
            for j, col in enumerate(cur_cols):
                if col[0] in old_cols:
                    model.trained_elements[name][j] = old_mask[old_cols[col[0]]]
        elif (
            allow_apc_vocab_expansion
            and name
            in (
                "tcell_staged_head.context_proj.weight",
                "tcell_assay_layer.intensity_decoder.0.weight",
                "tcell_assay_layer.positivity_decoder.0.weight",
            )
            and old_mask.shape != model.trained_elements[name].shape
        ):
            from ..models.modular_support import tcell_context_feature_names

            d_m = model.config.d_model
            old_ctx = tcell_context_feature_names(previous)
            new_ctx = tcell_context_feature_names(model)
            old_pos = {lbl: idx for idx, lbl in enumerate(old_ctx)}
            model.trained_elements[name] = model.trained_elements[name].to(model.device)
            model.trained_elements[name].zero_()
            if name == "tcell_staged_head.context_proj.weight":
                for j, lbl in enumerate(new_ctx):
                    if lbl in old_pos:
                        model.trained_elements[name][:, j] = old_mask[:, old_pos[lbl]]
            else:
                tail_w = old_mask.shape[1] - d_m - len(old_ctx)
                model.trained_elements[name][:, :d_m] = old_mask[:, :d_m]
                for j, lbl in enumerate(new_ctx):
                    if lbl in old_pos:
                        model.trained_elements[name][:, d_m + j] = old_mask[:, d_m + old_pos[lbl]]
                if tail_w > 0:
                    model.trained_elements[name][:, -tail_w:] = old_mask[:, -tail_w:]
        elif (
            allow_apc_vocab_expansion
            and name == "elution_shared.yield_theta"
            and old_mask.shape != model.trained_elements[name].shape
        ):
            model.trained_elements[name] = model.trained_elements[name].to(model.device)
            old_pan = {col[0]: idx for idx, col in enumerate(previous.elution_shared.pan_columns)}
            for j, col in enumerate(model.elution_shared.pan_columns):
                if col[0] in old_pan:
                    model.trained_elements[name][j] = old_mask[old_pan[col[0]]]
        elif (
            allow_apc_vocab_expansion
            and name
            in (
                "elution_shared.hla_locus_gain",
                "elution_shared.hla_locus_router.weight",
                "elution_shared.hla_locus_router.bias",
            )
            and hasattr(previous, "elution_shared")
            and hasattr(model, "elution_shared")
            and old_mask.shape != model.trained_elements[name].shape
        ):
            old_hla = {col[0]: idx for idx, col in enumerate(previous.elution_shared.hla_columns)}
            model.trained_elements[name] = model.trained_elements[name].to(model.device)
            model.trained_elements[name].zero_()
            for j, col in enumerate(model.elution_shared.hla_columns):
                if col[0] in old_hla:
                    model.trained_elements[name][j] = old_mask[old_hla[col[0]]]
        elif (
            allow_interaction_expansion
            and name == "interaction_anchor_proj.weight"
            and old_mask.shape != model.trained_elements[name].shape
        ):
            d = model.config.d_model
            model.trained_elements[name] = model.trained_elements[name].to(model.device)
            model.trained_elements[name].zero_()
            for old_slot, new_slot in ((0, 0), (1, 1), (2, 4), (3, 7), (4, 8)):
                model.trained_elements[name][:, new_slot * d : (new_slot + 1) * d] = old_mask[
                    :, old_slot * d : (old_slot + 1) * d
                ]
        elif (
            allow_interaction_expansion
            and pocket_scheme_upgraded
            and name.startswith(dpb_prefixes)
            and (
                name.endswith(".mhc_v")
                or name.endswith(".mhc_bias")
                or name.endswith(".shared_mhc_v")
                or name.endswith(".shared_mhc_bias")
            )
            and old_mask.shape != model.trained_elements[name].shape
        ):
            model.trained_elements[name] = model.trained_elements[name].to(model.device)
            model.trained_elements[name].zero_()
            for old_s, new_s in pocket_overlap:
                model.trained_elements[name][new_s] = old_mask[old_s]
        elif (
            allow_interaction_expansion
            and pocket_scheme_upgraded
            and name.startswith(dpb_prefixes)
            and (
                name.endswith(".linear_energy.weight")
                or name.endswith(".shared_linear_energy.weight")
                or name.endswith(".mlp.0.weight")
            )
            and old_mask.shape != model.trained_elements[name].shape
        ):
            model.trained_elements[name] = model.trained_elements[name].to(model.device)
            model.trained_elements[name].zero_()
            for p in range(9):
                for old_s, new_s in pocket_overlap:
                    model.trained_elements[name][:, p * new_n_pockets + new_s] = old_mask[
                        :, p * old_n_pockets + old_s
                    ]
            model.trained_elements[name][:, -3:] = old_mask[:, -3:]
        elif (
            allow_interaction_expansion
            and pocket_scheme_upgraded
            and name.startswith(dpb_prefixes)
            and (name.endswith(".len_linear.weight") or name.endswith(".len_cont_linear.weight"))
            and old_mask.shape != model.trained_elements[name].shape
        ):
            model.trained_elements[name] = model.trained_elements[name].to(model.device)
            model.trained_elements[name].zero_()
            for old_s, new_s in pocket_overlap:
                model.trained_elements[name][:, new_s] = old_mask[:, old_s]
        elif (
            allow_interaction_expansion
            and pocket_scheme_upgraded
            and pocket_scheme_superset
            and old_mask.shape != model.trained_elements[name].shape
            and any(
                name.startswith(pfx) and name[len(pfx) :] in ("0.weight", "0.bias", "1.weight")
                for pfx, _, _ in ln_pocket_mlp_specs
            )
        ):
            model.trained_elements[name] = model.trained_elements[name].to(model.device)
            for pfx, pref_slots, d_aa in ln_pocket_mlp_specs:
                if name.startswith(pfx):
                    _migrate_ln_pocket_tensor(
                        model.trained_elements[name], old_mask, pref_slots, d_aa
                    )
                    break
        elif (
            allow_interaction_expansion
            and assay_head_upgraded
            and name == "assay_layer.decoder.0.weight"
            and old_mask.shape != model.trained_elements[name].shape
        ):
            w_cols = model.trained_elements[name].shape[1]
            model.trained_elements[name] = old_mask[:, :w_cols].clone()
        else:
            model.trained_elements[name] = old_mask.clone()
    for pname, param in model.named_parameters():
        if pname in model.trained_elements and model.trained_elements[pname].shape != param.shape:
            raise RuntimeError(
                f"trained_elements shape mismatch after warm-start for {pname}: "
                f"{tuple(model.trained_elements[pname].shape)} != {tuple(param.shape)}"
            )
    for suffix in shared_dpb_decomposed:
        k_i = f"direct_pocket_bilinear.by_class.I.{suffix}"
        k_ii = f"direct_pocket_bilinear.by_class.II.{suffix}"
        k_s = f"direct_pocket_bilinear.shared_{suffix}"
        if (
            k_s in model.trained_elements
            and k_i in model.trained_elements
            and k_ii in model.trained_elements
        ):
            model.trained_elements[k_s] = model.trained_elements[k_i].to(
                model.device
            ) | model.trained_elements[k_ii].to(model.device)
            if k_i in model.trained_parameters or k_ii in model.trained_parameters:
                model.trained_parameters.add(k_s)
    for category, values in previous.source_label_support.items():
        if category in model.source_label_support:
            model.source_label_support[category] = set(values)
    for name in previous.feature_layout:
        if name not in model.feature_layout:
            continue
        old_labels = previous.feature_layout[name][1]
        new_positions = {label: index for index, label in enumerate(model.feature_layout[name][1])}
        for attribute in ("trained_features", "exposed_features"):
            getattr(model, attribute)[name] = {
                new_positions[old_labels[i]]
                for i in getattr(previous, attribute)[name]
                if old_labels[i] in new_positions
            }
    for name, support in previous.support.items():
        if name in model.support:
            model.support[name] = {
                **support,
                "status": "directly_supervised"
                if support["status"] == "pretrained_frozen"
                else support["status"],
                "validation": "requires_requalification_after_finetuning",
            }
    return {
        "inherited_parameters": inherited,
        "removed_tasks": sorted(removed_tasks),
        "added_assay_tracks": sorted(track.key for track in new_tracks - old_tracks),
        "removed_assay_tracks": sorted(track.key for track in removed_tracks),
        "added_tcell_tracks": sorted(track.key for track in new_tcell_tracks - old_tcell_tracks),
        "removed_tcell_tracks": sorted(track.key for track in removed_tcell_tracks),
        "feature_projection": projected,
        "v50_warm_transferred": v50_warm_transferred,
        "scales": {name: scale for name, scale in scales.items() if name in model.config.endpoints},
        "metadata": payload["metadata"],
    }
