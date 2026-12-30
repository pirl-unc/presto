"""Strict-compatibility multi-seed ensemble wrapper for ``PrestoV8`` checkpoints.

Honors Codex #214 (strict checkpoint compatibility, zero silent ``strict=False`` loads)
and computes calibrated, member-order-invariant heteroscedastic ensemble predictions via
the Law of Total Variance:
  ``mu_ens = mean_m(mu_m)``
  ``var_ens = mean_m(exp(log_var_m)) + var_m(mu_m)``

Exposes a clean, member-order-invariant ``forward_batch`` and ``predict_panel`` contract
so ``evaluate_v6_suites``, ``run_v6_mechanistic_audit``, ``evaluate_q1_direct_cleavage``,
and ``evaluate_cross_species_suite`` work natively on any 1-to-N seed ensemble without
leaking member-0 predictions or non-identifiable member-specific latent vectors.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

from ..data.ectodomain import STANDARD_RECEPTOR_BUNDLE, ReceptorInput
from ..data.modular import Observation
from .binding_interfaces import BINDING_ROLE_NAMES
from .presto_v8 import (
    PrestoV8,
    PrestoV8Config,
    _add_allele_panel,
    _aggregate_allele_bag_logits,
    _extract_reg_info_cpu,
    decode_binding_register,
)

_Q0_POINT_TENSOR_KEYS: tuple[str, ...] = (
    "pos_w",
    "boltzmann_fe",
    "pair_open_prob",
    "role_marginals",
    "tcr_surface_w",
    "contact_logits",
    "sinkhorn_plan",
    "dp_log_z",
)


def _acc_dtype(t: torch.Tensor) -> torch.dtype:
    """Use float64 accumulation on CPU/CUDA (float32 on MPS) for permutation-invariant sums."""
    return torch.float32 if t.device.type == "mps" else torch.float64


def _ensemble_mean(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    """Order-invariant arithmetic mean over member tensors."""
    if len(tensors) == 1:
        return tensors[0]
    acc_dt = _acc_dtype(tensors[0])
    return (
        torch.stack([t.to(dtype=acc_dt) for t in tensors], dim=0)
        .mean(dim=0)
        .to(dtype=tensors[0].dtype)
    )


def load_v8_checkpoint_strict(
    ckpt_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    use_ema: bool = True,
) -> tuple[PrestoV8, dict[str, Any]]:
    """Load a ``PrestoV8`` checkpoint with ``strict=True`` architecture verification."""
    p = Path(ckpt_path)
    payload = torch.load(p, map_location=device, weights_only=False)
    raw_cfg = payload.get("model_config")
    if not isinstance(raw_cfg, dict):
        raise ValueError(f"Checkpoint {p} missing 'model_config' dict")
    valid_fields = set(PrestoV8Config.__dataclass_fields__.keys())
    cfg_kwargs = {k: v for k, v in raw_cfg.items() if k in valid_fields}
    # Normalize list->tuple fields serialized via dataclasses.asdict / JSON
    for tup_k in ("core_kernels", "species_vocab"):
        if tup_k in cfg_kwargs and isinstance(cfg_kwargs[tup_k], list):
            cfg_kwargs[tup_k] = tuple(cfg_kwargs[tup_k])
    cfg = PrestoV8Config(**cfg_kwargs)
    model = PrestoV8(cfg).to(device)
    state = (
        payload["ema_shadow"]
        if (use_ema and isinstance(payload.get("ema_shadow"), dict))
        else payload["model_state"]
    )
    model.load_state_dict(state, strict=True)
    model.eval()
    meta = {
        "path": str(p),
        "step": payload.get("step"),
        "run_id": payload.get("run_id"),
        "run_name": payload.get("run_name"),
        "size_preset": payload.get("size_preset"),
        "q0_arch": cfg.q0_arch,
        "used_ema": bool(use_ema and isinstance(payload.get("ema_shadow"), dict)),
    }
    return model, meta


def _ensemble_moments(
    mus: Sequence[torch.Tensor],
    log_vars: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Combine member ``(mu, log_var)`` via exact Law of Total Variance."""
    if len(mus) == 1:
        return mus[0], log_vars[0]
    acc_dt = _acc_dtype(mus[0])
    mu_stack = torch.stack([m.to(dtype=acc_dt) for m in mus], dim=0)
    lv_stack = torch.stack([lv.to(dtype=acc_dt) for lv in log_vars], dim=0)
    mu_ens = mu_stack.mean(dim=0)
    aleatoric = torch.exp(lv_stack.clamp(-12.0, 12.0)).mean(dim=0)
    epistemic = mu_stack.var(dim=0, unbiased=False)
    lv_ens = torch.log((aleatoric + epistemic).clamp_min(1e-6))
    return mu_ens.to(dtype=mus[0].dtype), lv_ens.to(dtype=log_vars[0].dtype)


def _ensemble_reg_info(
    reg_infos: Sequence[Mapping[str, Any]],
    *,
    n_pairs: int,
) -> dict[str, torch.Tensor]:
    """Order-invariant mixture aggregation of per-member register posteriors."""
    ri0 = reg_infos[0]
    if len(reg_infos) == 1:
        return {k: v for k, v in ri0.items() if isinstance(v, torch.Tensor)}

    same_grid = all(
        ri["cand_pair_ids"].shape == ri0["cand_pair_ids"].shape
        and torch.equal(ri["cand_pair_ids"], ri0["cand_pair_ids"])
        and torch.equal(ri["cand_starts"], ri0["cand_starts"])
        and torch.equal(ri["cand_lens"], ri0["cand_lens"])
        for ri in reg_infos[1:]
    )
    if same_grid:
        pair_ids = ri0["cand_pair_ids"]
        starts = ri0["cand_starts"]
        lens = ri0["cand_lens"]
        cand_probs = _ensemble_mean([ri["cand_probs"] for ri in reg_infos])
        cand_energies = _ensemble_mean([ri["cand_energies"] for ri in reg_infos])
        cand_counts = ri0["cand_counts"]
    else:
        dev = ri0["cand_probs"].device
        dt_p = ri0["cand_probs"].dtype
        dt_e = ri0["cand_energies"].dtype
        prob_sum: dict[tuple[int, int, int], float] = {}
        w_energy_sum: dict[tuple[int, int, int], float] = {}
        energy_sum: dict[tuple[int, int, int], float] = {}
        energy_cnt: dict[tuple[int, int, int], int] = {}
        for ri in reg_infos:
            p_l = ri["cand_pair_ids"].detach().cpu().tolist()
            s_l = ri["cand_starts"].detach().cpu().tolist()
            l_l = ri["cand_lens"].detach().cpu().tolist()
            pr_l = ri["cand_probs"].detach().float().cpu().tolist()
            en_l = ri["cand_energies"].detach().float().cpu().tolist()
            for pi, st, ln, pr, en in zip(p_l, s_l, l_l, pr_l, en_l, strict=True):
                key = (int(pi), int(st), int(ln))
                pf = float(pr)
                ef = float(en)
                prob_sum[key] = prob_sum.get(key, 0.0) + pf
                w_energy_sum[key] = w_energy_sum.get(key, 0.0) + pf * ef
                energy_sum[key] = energy_sum.get(key, 0.0) + ef
                energy_cnt[key] = energy_cnt.get(key, 0) + 1
        sorted_keys = sorted(prob_sum.keys())
        inv_m = 1.0 / float(len(reg_infos))
        cnt_by_pair = [0] * n_pairs
        p_out: list[int] = []
        s_out: list[int] = []
        l_out: list[int] = []
        pr_out: list[float] = []
        en_out: list[float] = []
        for key in sorted_keys:
            pi, st, ln = key
            p_out.append(pi)
            s_out.append(st)
            l_out.append(ln)
            if 0 <= pi < n_pairs:
                cnt_by_pair[pi] += 1
            ps = prob_sum[key]
            pr_out.append(ps * inv_m)
            en_out.append(
                (w_energy_sum[key] / ps) if ps > 1e-12 else (energy_sum[key] / energy_cnt[key])
            )
        pair_ids = torch.tensor(p_out, device=dev, dtype=ri0["cand_pair_ids"].dtype)
        starts = torch.tensor(s_out, device=dev, dtype=ri0["cand_starts"].dtype)
        lens = torch.tensor(l_out, device=dev, dtype=ri0["cand_lens"].dtype)
        cand_probs = torch.tensor(pr_out, device=dev, dtype=dt_p)
        cand_energies = torch.tensor(en_out, device=dev, dtype=dt_e)
        cand_counts = torch.tensor(cnt_by_pair, device=dev, dtype=ri0["cand_counts"].dtype)

    dev = cand_probs.device
    cand_log_probs = torch.log(cand_probs.float().clamp_min(1e-12)).to(dtype=cand_probs.dtype)
    ent_contrib = -(cand_probs.float() * cand_log_probs.float())
    reg_entropy = torch.zeros((n_pairs,), device=dev, dtype=torch.float32).index_add_(
        0, pair_ids.long(), ent_contrib
    )
    denom = torch.log(cand_counts.float().clamp_min(1.0)).clamp_min(1e-6)
    reg_norm_entropy = torch.where(
        cand_counts > 1, reg_entropy / denom, torch.zeros_like(reg_entropy)
    )
    return {
        "cand_pair_ids": pair_ids,
        "cand_starts": starts,
        "cand_lens": lens,
        "cand_energies": cand_energies,
        "cand_log_probs": cand_log_probs,
        "cand_probs": cand_probs,
        "reg_entropy": reg_entropy,
        "reg_norm_entropy": reg_norm_entropy,
        "cand_counts": cand_counts,
    }


def _ensemble_q0(q0_list: Sequence[Mapping[str, Any] | None]) -> dict[str, Any] | None:
    """Aggregate Q0 predictions, moments, geometry, and register posteriors cleanly.

    Intentionally omits member-specific non-identifiable latent vectors (``z_bind``,
    ``z_tcr_pep_surf``) so no single-member latent leaks into the ensemble contract.
    """
    if not q0_list or any(not isinstance(q, Mapping) for q in q0_list):
        return None
    qs: list[Mapping[str, Any]] = [q for q in q0_list if isinstance(q, Mapping)]
    q0_ens: dict[str, Any] = {}

    for mk, lvk in (
        ("log10_kd", "log10_kd_logvar"),
        ("log10_half_life", "log10_half_life_logvar"),
    ):
        if all(isinstance(q.get(mk), torch.Tensor) for q in qs):
            if all(isinstance(q.get(lvk), torch.Tensor) for q in qs):
                q0_ens[mk], q0_ens[lvk] = _ensemble_moments(
                    [q[mk] for q in qs], [q[lvk] for q in qs]
                )
            else:
                q0_ens[mk] = _ensemble_mean([q[mk] for q in qs])

    for k_t in _Q0_POINT_TENSOR_KEYS:
        if all(isinstance(q.get(k_t), torch.Tensor) for q in qs):
            q0_ens[k_t] = _ensemble_mean([q[k_t] for q in qs])

    if all(isinstance(q.get("geom"), Mapping) for q in qs):
        g_ens: dict[str, torch.Tensor] = {}
        for gk in qs[0]["geom"]:
            if all(isinstance(q["geom"].get(gk), torch.Tensor) for q in qs):
                g_ens[gk] = _ensemble_mean([q["geom"][gk] for q in qs])
        q0_ens["geom"] = g_ens

    if all(isinstance(q.get("reg_info"), Mapping) for q in qs):
        if "log10_kd" in q0_ens:
            n_pairs = int(q0_ens["log10_kd"].size(0))
        else:
            n_pairs = int(qs[0]["reg_info"]["reg_entropy"].size(0))
        q0_ens["reg_info"] = _ensemble_reg_info([q["reg_info"] for q in qs], n_pairs=n_pairs)

    return q0_ens


def _recompute_best_candidates(
    row_cand_spans: Sequence[tuple[int, int]],
    cand_pair_ids: Sequence[int],
    q0_ens: Mapping[str, Any] | None,
    c_pres_mu: torch.Tensor | None,
) -> tuple[list[int], list[int]]:
    """Compute member-order-invariant per-row best candidate indices from ensembled scores."""
    n = len(row_cand_spans)
    best_q0 = [-1] * n
    best_sf = [-1] * n
    if n == 0:
        return best_q0, best_sf
    has_multi = any((s1 - s0) > 1 for s0, s1 in row_cand_spans)
    if not has_multi:
        for r_i, (s0, s1) in enumerate(row_cand_spans):
            if s1 > s0:
                best_q0[r_i] = s0
                best_sf[r_i] = s0
        return best_q0, best_sf

    kd_np = (
        q0_ens["log10_kd"].detach().float().cpu().numpy()
        if (isinstance(q0_ens, Mapping) and isinstance(q0_ens.get("log10_kd"), torch.Tensor))
        else None
    )
    sf_np = (
        c_pres_mu.detach().float().cpu().numpy() if isinstance(c_pres_mu, torch.Tensor) else None
    )
    for r_i, (s0, s1) in enumerate(row_cand_spans):
        if s1 <= s0:
            continue
        if s1 - s0 == 1:
            best_q0[r_i] = s0
            best_sf[r_i] = s0
            continue
        if kd_np is not None:
            cand_kds = [float(kd_np[cand_pair_ids[c]]) for c in range(s0, s1)]
            best_q0[r_i] = s0 + int(np.argmin(cand_kds))
        else:
            best_q0[r_i] = s0
        if sf_np is not None:
            best_sf[r_i] = s0 + int(np.argmax(sf_np[s0:s1]))
        else:
            best_sf[r_i] = best_q0[r_i]
    return best_q0, best_sf


def _ensemble_binding_register_dicts(
    peptide: str,
    reg_dicts: Sequence[Mapping[str, Any] | None],
    *,
    top_k: int = 5,
) -> dict[str, Any] | None:
    """Fallback order-invariant aggregation of decoded ``binding_register`` dicts."""
    valid = [r for r in reg_dicts if isinstance(r, Mapping)]
    if not valid:
        return None
    if len(valid) == 1:
        return dict(valid[0])
    lp = len(peptide)
    inv_m = 1.0 / float(len(valid))

    pos_occ: list[float] = []
    if all(
        isinstance(r.get("pos_occupancy"), list) and len(r["pos_occupancy"]) == lp for r in valid
    ):
        pos_occ = [
            round(sum(float(r["pos_occupancy"][j]) for r in valid) * inv_m, 6) for j in range(lp)
        ]

    bfes = [float(r["boltzmann_fe"]) for r in valid if r.get("boltzmann_fe") is not None]
    bfe_val = round(sum(bfes) / len(bfes), 6) if len(bfes) == len(valid) else None

    prob_sum: dict[tuple[int, int], float] = {}
    w_en_sum: dict[tuple[int, int], float] = {}
    en_sum: dict[tuple[int, int], float] = {}
    en_cnt: dict[tuple[int, int], int] = {}
    has_energy = False
    for r in valid:
        for cand in r.get("candidates") or ():
            key = (int(cand["start"]), int(cand["end"]))
            pf = float(cand["prob"])
            prob_sum[key] = prob_sum.get(key, 0.0) + pf
            if cand.get("energy") is not None:
                has_energy = True
                ef = float(cand["energy"])
                w_en_sum[key] = w_en_sum.get(key, 0.0) + pf * ef
                en_sum[key] = en_sum.get(key, 0.0) + ef
                en_cnt[key] = en_cnt.get(key, 0) + 1

    merged: list[tuple[int, int, float, float | None]] = []
    for (s0, s1), ps in sorted(prob_sum.items()):
        pr = ps * inv_m
        en: float | None = None
        if has_energy and en_cnt.get((s0, s1), 0) > 0:
            en = (w_en_sum[(s0, s1)] / ps) if ps > 1e-12 else (en_sum[(s0, s1)] / en_cnt[(s0, s1)])
        merged.append((s0, s1, pr, en))
    merged.sort(key=lambda item: (-item[2], item[0], item[1]))
    best_s, best_e, best_p, best_en = merged[0]

    probs_all = [m[2] for m in merged if m[2] > 0.0]
    ent: float | None = None
    nent: float | None = None
    if has_energy and probs_all:
        ent_f = -sum(p * math.log(max(p, 1e-12)) for p in probs_all)
        ent = round(ent_f, 6)
        nent = round(ent_f / math.log(len(merged)), 6) if len(merged) > 1 else 0.0

    cands_out = [
        {
            "core": peptide[s0:s1],
            "start": s0,
            "end": s1,
            "len": s1 - s0,
            "prob": round(pr, 6),
            "energy": round(en, 6) if en is not None else None,
        }
        for s0, s1, pr, en in merged[: max(1, int(top_k))]
    ]
    out_reg: dict[str, Any] = {
        "core": peptide[best_s:best_e],
        "core_start": best_s,
        "core_end": best_e,
        "core_len": best_e - best_s,
        "core_prob": round(best_p, 6),
        "core_energy": round(best_en, 6) if best_en is not None else None,
        "boltzmann_fe": bfe_val,
        "register_entropy": ent,
        "register_norm_entropy": nent,
        "n_flank": peptide[:best_s],
        "c_flank": peptide[best_e:],
        "pos_occupancy": pos_occ,
        "candidates": cands_out,
    }
    if all(isinstance(r.get("role_marginals"), Mapping) for r in valid):
        rm_out: dict[str, list[float]] = {}
        for rname in BINDING_ROLE_NAMES:
            if all(rname in r["role_marginals"] for r in valid):
                rm_out[rname] = [
                    round(sum(float(r["role_marginals"][rname][j]) for r in valid) * inv_m, 5)
                    for j in range(lp)
                ]
        if len(rm_out) == len(BINDING_ROLE_NAMES):
            out_reg["role_marginals"] = rm_out
            out_reg["top_roles"] = [
                BINDING_ROLE_NAMES[
                    max(
                        range(len(BINDING_ROLE_NAMES)),
                        key=lambda ri: rm_out[BINDING_ROLE_NAMES[ri]][j],
                    )
                ]
                for j in range(lp)
            ]
    return out_reg


def _ensemble_candidates(
    batches: Sequence[dict[str, Any]],
    mode: str,
) -> dict[str, Any]:
    """Combine aligned candidate scores before choosing alleles or computing nonlinear summaries."""
    first = batches[0]
    for field in ("row_cand_spans", "cand_pair_ids", "cand_mhc4d_ids"):
        if any(b[field] != first[field] for b in batches[1:]):
            raise ValueError(f"Ensemble candidate alignment differs for {field}")
    spans = first["row_cand_spans"]
    result = {
        k: _ensemble_mean([b[k] for b in batches]) if first[k] is not None else None
        for k in ("c_pres_mu", "c_pres_phys", "c_obs_mu")
    }
    locus_b = (
        _ensemble_mean([b["c_pres_locus_bias"] for b in batches])
        if first.get("c_pres_locus_bias") is not None
        else None
    )
    scores = result["c_pres_mu"]
    weights = None
    if scores is not None and scores.numel():
        counts = torch.tensor([end - start for start, end in spans], device=scores.device)
        segments = torch.repeat_interleave(counts, output_size=scores.numel())
        agg_scores = scores + locus_b if locus_b is not None else scores
        _, weights = _aggregate_allele_bag_logits(agg_scores, segments, len(spans), counts, mode)
        weights = weights.to(scores.dtype)
    return {**result, "c_pres_locus_bias": locus_b, "c_pres_weights": weights}


class PrestoV8Ensemble(nn.Module):
    """Drop-in multi-seed ensemble over ``PrestoV8`` models for inference & release eval."""

    def __init__(self, models: Sequence[PrestoV8]) -> None:
        super().__init__()
        if not models:
            raise ValueError("PrestoV8Ensemble requires at least one PrestoV8 member")
        self.bag_agg_mode = models[0].config.bag_agg_mode
        if any(m.config.bag_agg_mode != self.bag_agg_mode for m in models):
            raise ValueError("All ensemble members must share bag_agg_mode")
        self.members = nn.ModuleList(list(models))
        self.eval()

    @property
    def n_members(self) -> int:
        return len(self.members)

    @property
    def q0_geom_attn(self) -> Any | None:
        return getattr(self.members[0], "q0_geom_attn", None)

    @torch.no_grad()
    def forward_batch(
        self,
        rows: Sequence[Observation],
        *,
        receptors: Sequence[str | ReceptorInput] = STANDARD_RECEPTOR_BUNDLE,
        compute_receptors: bool = True,
    ) -> dict[str, Any]:
        outs: list[dict[str, Any]] = []
        for m in self.members:
            assert isinstance(m, PrestoV8)
            outs.append(
                m.forward_batch(rows, receptors=receptors, compute_receptors=compute_receptors)
            )
        b0 = outs[0]
        n = int(b0.get("n", 0))
        if n == 0:
            return {
                "n": 0,
                "primary_mu": b0["primary_mu"],
                "primary_values": b0["primary_mu"],
                "primary_log_var": b0["primary_log_var"],
                "n_ensemble_members": len(outs),
            }

        prim_mu, prim_lv = _ensemble_moments(
            [o["primary_mu"] for o in outs],
            [o["primary_log_var"] for o in outs],
        )
        pres_mu, pres_lv = _ensemble_moments(
            [o["row_pres_mu"] for o in outs],
            [o["row_pres_log_var"] for o in outs],
        )
        pres_phys_mu = _ensemble_mean([o["row_log_n_surface_physics"] for o in outs]).to(
            dtype=pres_mu.dtype
        )
        obs_mu, obs_lv = _ensemble_moments(
            [o["row_obs_mu"] for o in outs],
            [o["row_obs_log_var"] for o in outs],
        )
        ms_mu, ms_lv = _ensemble_moments(
            [o["ms_det_mu"] for o in outs],
            [o["ms_det_log_var"] for o in outs],
        )
        q1_mu, q1_lv = _ensemble_moments(
            [o["q1_mu"] for o in outs],
            [o["q1_log_var"] for o in outs],
        )
        q1_n_mu, q1_n_lv = _ensemble_moments(
            [o["q1_n_mu"] for o in outs],
            [o["q1_n_log_var"] for o in outs],
        )
        q1_c_mu, q1_c_lv = _ensemble_moments(
            [o["q1_c_mu"] for o in outs],
            [o["q1_c_log_var"] for o in outs],
        )
        c_delta_wt_ens = (
            _ensemble_mean([o["c_delta_wt"] for o in outs])
            if all(isinstance(o.get("c_delta_wt"), torch.Tensor) for o in outs)
            else None
        )
        candidates = _ensemble_candidates(outs, self.bag_agg_mode)

        # Aggregate Q0 pair-level predictions, log_vars, geometry, and register posteriors
        q0_ens = _ensemble_q0([o.get("q0") for o in outs])

        # Aggregate Q5 candidate-level predictions across members
        q5_ens: dict[str, Any] | None = None
        if all(isinstance(o.get("q5_cands"), Mapping) for o in outs):
            q5_ens = {
                "tcell_multimer_binding": _ensemble_mean(
                    [o["q5_cands"]["tcell_multimer_binding"] for o in outs]
                ),
                "tcell_functional_endogenous": _ensemble_mean(
                    [o["q5_cands"]["tcell_functional_endogenous"] for o in outs]
                ),
                "tcell_values": {
                    fk: _ensemble_mean([o["q5_cands"]["tcell_values"][fk] for o in outs])
                    for fk in b0["q5_cands"]["tcell_values"]
                },
            }

        dock_ens: dict[str, torch.Tensor] = {}
        if all(isinstance(o.get("dock_unique"), Mapping) for o in outs):
            for rk in b0["dock_unique"]:
                if all(isinstance(o["dock_unique"].get(rk), torch.Tensor) for o in outs):
                    dock_ens[rk] = _ensemble_mean([o["dock_unique"][rk] for o in outs])

        tcell_ord_ens: dict[int, torch.Tensor] = {}
        if all(isinstance(o.get("tcell_ord_logits"), Mapping) for o in outs):
            for ri in b0["tcell_ord_logits"]:
                if all(isinstance(o["tcell_ord_logits"].get(ri), torch.Tensor) for o in outs):
                    tcell_ord_ens[ri] = _ensemble_mean([o["tcell_ord_logits"][ri] for o in outs])

        row_cand_spans = list(b0["row_cand_spans"])
        cand_pair_ids = list(b0["cand_pair_ids"])
        cand_mhc4d_ids = list(b0["cand_mhc4d_ids"])
        row_best_q0, row_best_sf = _recompute_best_candidates(
            row_cand_spans, cand_pair_ids, q0_ens, candidates["c_pres_mu"]
        )

        # Explicitly construct the ensemble contract (never copying member-0 private latents)
        return {
            "n": n,
            "primary_mu": prim_mu,
            "primary_values": prim_mu,
            "primary_log_var": prim_lv,
            "q0": q0_ens,
            "q0_pairs": q0_ens,
            "binding": q0_ens,
            "q1_mu": q1_mu,
            "q1_log_var": q1_lv,
            "processing_score": q1_mu,
            "q1_n_mu": q1_n_mu,
            "q1_n_log_var": q1_n_lv,
            "processing_cleavage_n_score": q1_n_mu,
            "q1_c_mu": q1_c_mu,
            "q1_c_log_var": q1_c_lv,
            "processing_cleavage_c_score": q1_c_mu,
            "row_pres_mu": pres_mu,
            "row_log_n_surface": pres_mu,
            "presentation_score": pres_mu,
            "row_log_n_surface_physics": pres_phys_mu,
            "c_delta_wt": c_delta_wt_ens,
            "wildtype_loading_residual": c_delta_wt_ens,
            "row_pres_log_var": pres_lv,
            **candidates,
            "row_obs_mu": obs_mu,
            "ms_elution_score": obs_mu,
            "row_obs_log_var": obs_lv,
            "ms_det_mu": ms_mu,
            "ms_det_log_var": ms_lv,
            "q4": {"ms_observation": obs_mu, "ms_detectability": ms_mu},
            "q5_cands": q5_ens,
            "dock_unique": dock_ens,
            "tcell_ord_logits": tcell_ord_ens,
            "row_best_q0": row_best_q0,
            "row_best_q0_cand": row_best_q0,
            "row_best_sf": row_best_sf,
            "row_best_cand": row_best_sf,
            "cand_pair_ids": cand_pair_ids,
            "cand_mhc4d_ids": cand_mhc4d_ids,
            "row_cand_spans": row_cand_spans,
            "n_ensemble_members": len(outs),
        }

    @torch.no_grad()
    def predict_panel(
        self,
        rows: Sequence[Observation],
        *,
        receptors: Sequence[str | ReceptorInput] = STANDARD_RECEPTOR_BUNDLE,
    ) -> list[dict[str, Any]]:
        """Ensemble full simultaneous panel via exact Law of Total Variance.

        Member-order invariant across all prediction moments, geometry tensors, receptor
        docking scores, and decoded ``binding_register`` metadata (matching ``forward_batch``).
        """
        if not rows:
            return []
        all_panels: list[list[dict[str, Any]]] = []
        all_batches: list[dict[str, Any]] = []
        have_batches = all(hasattr(m, "_predict_panel_with_batch") for m in self.members)
        for m in self.members:
            assert isinstance(m, PrestoV8)
            if have_batches:
                p_m, b_m = m._predict_panel_with_batch(rows, receptors=receptors)
                all_panels.append(p_m)
                all_batches.append(b_m)
            else:
                all_panels.append(m.predict_panel(rows, receptors=receptors))
        if len(all_panels) == 1:
            return all_panels[0]

        q0_ens: dict[str, Any] | None = None
        reg_cpu: dict[str, Any] | None = None
        ensemble: dict[str, Any] = {}
        if have_batches:
            q0_ens = _ensemble_q0([b.get("q0") for b in all_batches])
            candidates = _ensemble_candidates(all_batches, self.bag_agg_mode)
            spans = all_batches[0]["row_cand_spans"]
            pair_ids = all_batches[0]["cand_pair_ids"]
            best_binding, best_pres = _recompute_best_candidates(
                spans, pair_ids, q0_ens, candidates["c_pres_mu"]
            )
            ensemble = dict(
                candidates,
                q0=q0_ens,
                row_best_q0=best_binding,
                row_best_sf=best_pres,
                cand_pair_ids=pair_ids,
                row_cand_spans=spans,
            )
            reg_cpu = _extract_reg_info_cpu(q0_ens)

        def _combine_node(nodes: Sequence[Any]) -> Any:
            first = nodes[0]
            if first is None and all(n is None for n in nodes[1:]):
                return None
            if (
                isinstance(first, tuple)
                and len(first) == 2
                and isinstance(first[0], torch.Tensor)
                and isinstance(first[1], torch.Tensor)
            ):
                return _ensemble_moments([n[0] for n in nodes], [n[1] for n in nodes])
            if isinstance(first, torch.Tensor):
                return _ensemble_mean(list(nodes))
            if isinstance(first, dict):
                return {k: _combine_node([n[k] for n in nodes]) for k in first}
            if all(n == first for n in nodes[1:]):
                return first
            raise TypeError(
                f"PrestoV8Ensemble.predict_panel cannot safely combine non-identical "
                f"non-tensor panel entries of type {type(first).__name__}"
            )

        out_panels: list[dict[str, Any]] = []
        for i, row in enumerate(rows):
            member_row_panels = [mp[i] for mp in all_panels]
            combined: dict[str, Any] = {}
            for k in member_row_panels[0]:
                if have_batches and k in ("alleles", "deconvolution"):
                    continue
                if k == "binding_register":
                    if have_batches:
                        bc_q0 = ensemble["row_best_q0"][i]
                        if bc_q0 >= 0 and q0_ens is not None:
                            combined[k] = decode_binding_register(
                                row.peptide,
                                q0_ens,
                                ensemble["cand_pair_ids"][bc_q0],
                                cached_cpu=reg_cpu,
                            )
                        else:
                            combined[k] = None
                    else:
                        combined[k] = _ensemble_binding_register_dicts(
                            row.peptide, [mp[k] for mp in member_row_panels]
                        )
                else:
                    combined[k] = _combine_node([mp[k] for mp in member_row_panels])
            if have_batches and "alleles" in member_row_panels[0]:
                _add_allele_panel(combined, row, i, ensemble, reg_cpu, self.bag_agg_mode)
            out_panels.append(combined)
        return out_panels


__all__ = ["PrestoV8Ensemble", "load_v8_checkpoint_strict"]
