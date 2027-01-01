"""Contrastive objectives (APC, binding, coreceptor, TCR, enzyme, DIA/DDA) & structural evals."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import math
from typing import Any, Sequence

import torch
from torch.nn import functional as F

from .validation import evaluation_mode
from ..data.ectodomain import ReceptorInput, resolve_receptor
from ..data.modular import Observation
from ..models.config import resolve_row_immune_species
from ..models.presto import Presto as PrestoV8
from .allele_swap import AlleleSwapGroup, flatten_allele_swap_pairs
from .helpers import (
    QUANT_CONTRAST_KEY,
    _make_control_observation,
    observation_target,
)
from .losses import _finalize_aux_metrics, _row_is_class_ii, heteroscedastic_tobit_loss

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

    preds_all: list[float] = []
    tgts_all: list[float] = []
    censors_all: list[str] = []
    ds_all: list[str] = []
    p2_all: list[str] = []
    with evaluation_mode(model):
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


def _score_allele_swap_kd(
    kd: torch.Tensor,
    spans: Sequence[tuple[str, int, int]],
    *,
    temperature: float,
    margin: float,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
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
    return loss, met


def _score_nested_consistency_kd(
    kd: torch.Tensor,
    reg_info: Any,
    *,
    pep_lens: Sequence[int],
    deltas: Sequence[int],
    pair_ids: Sequence[int] | None = None,
    kd_weight: float = 1.0,
    register_kl_weight: float = 1.0,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    dev, dt = kd.device, kd.dtype
    parts: list[torch.Tensor] = []
    met: dict[str, Any] = {}
    if float(kd_weight) > 0.0:
        kd_loss = F.smooth_l1_loss(kd[1::2], kd[0::2].detach(), beta=0.25)
        parts.append(float(kd_weight) * kd_loss)
        met["loss_nested_kd"] = kd_loss.detach()

    if float(register_kl_weight) > 0.0 and isinstance(reg_info, Mapping):
        role_m = reg_info.get("role_marginals")
        if isinstance(role_m, torch.Tensor) and role_m.ndim == 3 and role_m.size(2) >= 2:
            if pair_ids is not None:
                role_m = role_m.index_select(
                    0, torch.tensor(pair_ids, dtype=torch.long, device=dev)
                )
            p1_all = role_m[:, :, 1].float().clamp_min(1e-8)
            max_l = int(p1_all.size(1))
            lens_t = torch.tensor(pep_lens, dtype=torch.long, device=dev)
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
            deltas_t = torch.tensor(deltas, dtype=torch.long, device=dev)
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
            parts.append(reg_kl_loss * float(register_kl_weight))
            met["loss_nested_reg_kl"] = reg_kl_loss.detach()
            met["nested_reg_kl_pairs"] = n_valid.detach()
        else:
            cand_probs: torch.Tensor = reg_info["cand_probs"]
            cand_log_probs: torch.Tensor = reg_info["cand_log_probs"]
            c_pi_t: torch.Tensor = reg_info["cand_pair_ids"]
            by_pair: dict[int, list[tuple[int, int, int]]] = {}
            exact_idx: dict[tuple[int, int, int], int] = {}
            if pair_ids is not None:
                target_pis_t = torch.tensor(sorted(set(pair_ids)), dtype=torch.long, device=dev)
                sel_ci_t = torch.nonzero(torch.isin(c_pi_t, target_pis_t), as_tuple=False).squeeze(
                    -1
                )
                if sel_ci_t.numel() > 0:
                    ri_meta = (
                        torch.stack(
                            [
                                sel_ci_t,
                                c_pi_t.index_select(0, sel_ci_t),
                                reg_info["cand_starts"].index_select(0, sel_ci_t),
                                reg_info["cand_lens"].index_select(0, sel_ci_t),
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
            else:
                rp_l = c_pi_t.detach().cpu().tolist()
                rs_l = reg_info["cand_starts"].detach().cpu().tolist()
                rl_l = reg_info["cand_lens"].detach().cpu().tolist()
                for ci, (pi_v, st_v, ln_v) in enumerate(zip(rp_l, rs_l, rl_l, strict=True)):
                    by_pair.setdefault(int(pi_v), []).append((int(st_v), int(ln_v), ci))
                    exact_idx[(int(pi_v), int(st_v), int(ln_v))] = ci

            kl_terms: list[torch.Tensor] = []
            kl_masks: list[torch.Tensor] = []
            for j, delta in enumerate(deltas):
                if delta < 0:
                    continue
                s_pi = pair_ids[2 * j] if pair_ids is not None else 2 * j
                l_pi = pair_ids[2 * j + 1] if pair_ids is not None else 2 * j + 1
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
    return loss, met


def _score_quant_allele_diff_kd(
    kd: torch.Tensor,
    target_diffs: Sequence[float],
    cls_tags: Sequence[str],
    *,
    huber_beta: float = 0.5,
    rank_weight: float = 0.30,
    rank_margin: float = 0.25,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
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
    return loss, met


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
        aux_seqs.extend((mhc.groove1, mhc.groove2))
        pair_tuples.append((pep, mhc.groove1, mhc.groove2, mhc.grooves_on_same_chain))
    enc_pooled, enc_states = (
        preencoded if preencoded is not None else model._encode_all(pep_seqs, aux_seqs=aux_seqs)
    )
    q0 = model._encode_binding_pairs(pair_tuples, enc_pooled, enc_states)
    kd, _ = model.canonical_kd_from_q0(q0)
    loss, met = _score_allele_swap_kd(kd, spans, temperature=temperature, margin=margin)
    if loss is None:
        return None, {}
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
    """Asymmetric stop-grad nested-set ``Kd`` + shifted-register KL consistency."""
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
        aux_seqs.extend((ms.groove1, ms.groove2, ml.groove1, ml.groove2))
        pair_tuples.append((short_obs.peptide, ms.groove1, ms.groove2, ms.grooves_on_same_chain))
        pair_tuples.append((long_obs.peptide, ml.groove1, ml.groove2, ml.grooves_on_same_chain))
        deltas.append(long_obs.peptide.find(short_obs.peptide))
    if not pair_tuples:
        return None, {}
    enc_pooled, enc_states = (
        preencoded if preencoded is not None else model._encode_all(pep_seqs, aux_seqs=aux_seqs)
    )
    q0 = model._encode_binding_pairs(pair_tuples, enc_pooled, enc_states)
    kd, _ = model.canonical_kd_from_q0(q0)
    loss, met = _score_nested_consistency_kd(
        kd,
        q0.get("reg_info"),
        pep_lens=[len(p[0]) for p in pair_tuples],
        deltas=deltas,
        kd_weight=kd_weight,
        register_kl_weight=register_kl_weight,
    )
    if loss is None:
        return None, {}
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
    """Direct cross-allele quantitative Δlog10(Kd) supervision on shared peptides."""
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
        aux_seqs.extend((ma.groove1, ma.groove2, mb.groove1, mb.groove2))
        pair_tuples.append((obs_a.peptide, ma.groove1, ma.groove2, ma.grooves_on_same_chain))
        pair_tuples.append((obs_b.peptide, mb.groove1, mb.groove2, mb.grooves_on_same_chain))
        target_diffs.append(float(ya - yb))
        cls_tags.append("II" if _row_is_class_ii(obs_a) else "I")
    if not pair_tuples:
        return None, {}
    enc_pooled, enc_states = (
        preencoded if preencoded is not None else model._encode_all(pep_seqs, aux_seqs=aux_seqs)
    )
    q0 = model._encode_binding_pairs(pair_tuples, enc_pooled, enc_states)
    kd, _ = model.canonical_kd_from_q0(q0)
    loss, met = _score_quant_allele_diff_kd(
        kd,
        target_diffs,
        cls_tags,
        huber_beta=huber_beta,
        rank_weight=rank_weight,
        rank_margin=rank_margin,
    )
    if loss is None:
        return None, {}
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
    """Fuse QAD, nested-set consistency, and allele-swap into ONE collated binding pass."""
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

    weighted_losses: list[torch.Tensor] = []
    metrics_list: list[dict[str, Any]] = []

    if qad_uids:
        kd_q = kd_u.index_select(0, torch.tensor(qad_uids, dtype=torch.long, device=dev))
        qdl, met_q = _score_quant_allele_diff_kd(
            kd_q,
            qad_target_diffs,
            qad_cls_tags,
            huber_beta=quant_allele_diff_beta,
            rank_weight=quant_allele_diff_rank_weight,
        )
        if qdl is not None:
            weighted_losses.append((float(quant_allele_diff_weight) * qdl).float())
            metrics_list.append(_finalize_aux_metrics(met_q, defer_metric_sync=defer_metric_sync))

    if nest_uids:
        kd_n = kd_u.index_select(0, torch.tensor(nest_uids, dtype=torch.long, device=dev))
        nl, met_n = _score_nested_consistency_kd(
            kd_n,
            q0.get("reg_info"),
            pep_lens=nest_pep_lens,
            deltas=nest_deltas,
            pair_ids=nest_uids,
            kd_weight=nested_kd_weight,
            register_kl_weight=nested_register_kl_weight,
        )
        if nl is not None:
            weighted_losses.append((float(nested_consistency_weight) * nl).float())
            metrics_list.append(_finalize_aux_metrics(met_n, defer_metric_sync=defer_metric_sync))

    if aswap_uids:
        kd_a = kd_u.index_select(0, torch.tensor(aswap_uids, dtype=torch.long, device=dev))
        al, met_a = _score_allele_swap_kd(
            kd_a,
            aswap_spans,
            temperature=allele_swap_temperature,
            margin=allele_swap_margin,
        )
        if al is not None:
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
    rows: Sequence[Observation],
    *,
    max_pairs: int = 32,
) -> tuple[list[Observation], list[str], list[str], dict[str, ReceptorInput]]:
    selected, _indices, seq_bag, aux_bag, resolved_recs = _select_tcr_infonce_inputs_with_indices(
        rows, max_pairs=max_pairs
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
        _select_tcr_infonce_inputs_with_indices(rows, max_pairs=max_pairs)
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
        pair_ids_m = [cand_pair_ids[row_cand_spans[ri][0]] for ri in selected_indices]
        pi_t = torch.tensor(
            pair_ids_m,
            dtype=torch.long,
            device=dev,
        )
        mi_t = torch.tensor(
            [cand_mhc4d_ids[row_cand_spans[ri][0]] for ri in selected_indices],
            dtype=torch.long,
            device=dev,
        )
        q0_use: Mapping[str, Any] = q0_main
        z_bind = z_bind_all.index_select(0, pi_t)
        m_n, d = z_bind.shape
        zb_in = z_bind.detach()
        z_tp_u = q0_main.get("z_tcr_pep_surf")
        if isinstance(z_tp_u, torch.Tensor):
            zb_in = zb_in + z_tp_u.index_select(0, pi_t)
        elif model.tcr_core_surf_proj is not None and isinstance(
            q0_main.get("expected_core_rel_slots"), torch.Tensor
        ):
            zb_in = zb_in + model._encode_core_rel_tcr_surface(
                [r.peptide for r in selected],
                enc_states,
                q0_main["expected_core_rel_slots"].index_select(0, pi_t),
                device=dev,
                dtype=dt,
            )
        z_mhc_q5_u = precomputed_main_out.get("z_mhc_q5_u")
        if isinstance(z_mhc_q5_u, torch.Tensor):
            zm_in = z_mhc_q5_u.index_select(0, mi_t)
        else:
            zm_in = precomputed_main_out["z_mhc_u"].index_select(0, mi_t).detach()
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
        q0 = model._encode_binding_pairs(
            pair_tuples,
            enc_pooled,
            enc_states,
            compute_core_rel_recog=True,
        )
        q0_use = q0
        z_bind = q0["z_bind"]  # (M, d)
        dev, dt = z_bind.device, z_bind.dtype
        m_n, d = z_bind.shape
        pair_ids_m = list(range(m_n))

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
        zb_in = z_bind.detach()
        if model.tcr_core_surf_proj is not None and isinstance(
            q0.get("expected_core_rel_slots"), torch.Tensor
        ):
            zb_in = zb_in + model._encode_core_rel_tcr_surface(
                [r.peptide for r in selected],
                enc_states,
                q0["expected_core_rel_slots"],
                device=dev,
                dtype=dt,
            )
        zm_in = z_mhc.detach()
        rim_sum_m, rim_bank_m, rim_pad_m = model.q5_rim_encoder.encode_mhc_rim(
            [(r.mhc[0].groove1, r.mhc[0].groove2) for r in selected],
            enc_states,
            detach_encoder=True,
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
    peps_e = [selected[i].peptide for i in range(m_n) for _ in range(m_n)]
    pair_ids_e = [pair_ids_m[i] for i in range(m_n) for _ in range(m_n)]
    zb_e = model._apply_tcr_pep_attn(
        zb_e,
        zt_e,
        zcr_e,
        peps_e,
        pair_ids_e,
        enc_states,
        q0_use,
        device=dev,
        dtype=dt,
    )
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


def group_dia_dda_assays(
    n: int,
    *,
    dia_assays: Sequence[Mapping[str, str] | None] | None = None,
    dda_assays: Sequence[Mapping[str, str] | None] | None = None,
    dia_assay: Mapping[str, str] | None = None,
    dda_assay: Mapping[str, str] | None = None,
) -> list[tuple[dict[str, str], dict[str, str], list[int]]]:
    """Use the same defaults and exact assay pair identities for loss and validation."""
    default_dia_m: dict[str, str] = dict(
        dia_assay
        or {
            "acquisition_scheme": "dia",
            "analyzer_family": "orbitrap_high_res",
            "ion_mobility": "none",
            "fragmentation_mode": "hcd",
            "search_mode": "spectral_library_dia",
        }
    )
    default_dda_m: dict[str, str] = dict(
        dda_assay
        or {
            "acquisition_scheme": "dda",
            "analyzer_family": "orbitrap_high_res",
            "ion_mobility": "none",
            "fragmentation_mode": "hcd",
            "search_mode": "hybrid",
        }
    )

    if dia_assays is None and dda_assays is None:
        return [(default_dia_m, default_dda_m, list(range(n)))]
    if (dia_assays is not None and len(dia_assays) != n) or (
        dda_assays is not None and len(dda_assays) != n
    ):
        raise ValueError(
            "dia_assays/dda_assays length must match peptides length "
            f"(got n={n}, dia={None if dia_assays is None else len(dia_assays)}, "
            f"dda={None if dda_assays is None else len(dda_assays)})"
        )
    # Group indices by exact (dia_key, dda_key) modality pair so each instrument/DIA
    # modality gets batched inference and independent within-modality mean-centering!
    groups: dict[tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]], list[int]] = {}
    for idx in range(n):
        dm_raw = dia_assays[idx] if dia_assays is not None else None
        am_raw = dda_assays[idx] if dda_assays is not None else None
        dm = dict(dm_raw) if dm_raw else default_dia_m
        am = dict(am_raw) if am_raw else default_dda_m
        k = (tuple(sorted(dm.items())), tuple(sorted(am.items())))
        groups.setdefault(k, []).append(idx)

    return [(dict(dia), dict(dda), indices) for (dia, dda), indices in groups.items()]


def compute_v8_dia_dda_contrast_loss(
    model: PrestoV8,
    peptides: Sequence[str],
    target_deltas: Sequence[float],
    *,
    dia_assay: Mapping[str, str] | None = None,
    dda_assay: Mapping[str, str] | None = None,
    dia_assays: Sequence[Mapping[str, str] | None] | None = None,
    dda_assays: Sequence[Mapping[str, str] | None] | None = None,
    defer_metric_sync: bool = False,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Paired within-sample DIA-vs-DDA MS intensity contrast (biological abundance cancels!).

    Supervises ``elution_quantity_dia(z_ms, e_dia) - elution_quantity_dda(z_ms, e_dda)``
    against centered ``log10(DIA) - log10(DDA)`` via Smooth-L1 + Pearson correlation,
    supervising BOTH the distinct DIA vs. DDA intensity heads AND the exact per-pair
    ``MS_ASSAY_VOCAB`` covariates (e.g. Astral ``narrow_window_dia``, ZenoTOF ``zenotof``,
    Orbitrap ``dia``, ``library_free_dia``) without touching Q0/Q3!
    """
    n = len(peptides)
    if n < 3:
        return None, {}
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    tgt_d = torch.tensor(target_deltas, device=dev, dtype=torch.float32)

    groups = group_dia_dda_assays(
        n, dia_assays=dia_assays, dda_assays=dda_assays, dia_assay=dia_assay, dda_assay=dda_assay
    )
    if len(groups) == 1:
        dia, dda, _ = groups[0]
        mu_dia, _ = model.predict_ms_intensity_component(peptides, paradigm="dia", ms_assay=dia)
        mu_dda, _ = model.predict_ms_intensity_component(peptides, paradigm="dda", ms_assay=dda)
        pred_d = (mu_dia - mu_dda).float()
        pred_c = pred_d - pred_d.mean()
        tgt_c = tgt_d - tgt_d.mean()
    else:
        pred_c_parts: list[torch.Tensor] = []
        tgt_c_parts: list[torch.Tensor] = []
        use_per_group_center = any(len(indices) >= 2 for _, _, indices in groups)
        for dia, dda, idxs in groups:
            if use_per_group_center and len(idxs) < 2:
                continue
            sub_peps = [peptides[i] for i in idxs]
            mu_dia_g, _ = model.predict_ms_intensity_component(
                sub_peps, paradigm="dia", ms_assay=dia
            )
            mu_dda_g, _ = model.predict_ms_intensity_component(
                sub_peps, paradigm="dda", ms_assay=dda
            )
            pd_g = (mu_dia_g - mu_dda_g).float()
            idx_t = torch.tensor(idxs, device=dev, dtype=torch.long)
            td_g = tgt_d.index_select(0, idx_t)
            if use_per_group_center:
                pd_g = pd_g - pd_g.mean()
                td_g = td_g - td_g.mean()
            pred_c_parts.append(pd_g)
            tgt_c_parts.append(td_g)
        if not pred_c_parts:
            return None, {}
        pred_c = torch.cat(pred_c_parts, dim=0)
        tgt_c = torch.cat(tgt_c_parts, dim=0)
        if not use_per_group_center:
            pred_c = pred_c - pred_c.mean()
            tgt_c = tgt_c - tgt_c.mean()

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
    from ..models.presto import _extract_reg_info_cpu, decode_binding_register
    import numpy as np

    if not records:
        return {"n_total": 0}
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
    with evaluation_mode(model):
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

    bs = max(1, int(batch_size))

    def _score_proto(ms_dict: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
        pres_l: list[np.ndarray] = []
        obs_l: list[np.ndarray] = []
        with evaluation_mode(model):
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
