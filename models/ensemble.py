"""Strict-compatibility multi-seed ensemble wrapper for ``Presto`` checkpoints.

Honors Codex #214 (strict checkpoint compatibility, zero silent ``strict=False`` loads)
and computes calibrated, member-order-invariant heteroscedastic ensemble predictions via
the Law of Total Variance:
  ``mu_ens = mean_m(mu_m)``
  ``var_ens = mean_m(exp(log_var_m)) + var_m(mu_m)``

Exposes a clean, member-order-invariant ``forward_batch`` and ``predict_panel`` contract
so ``evaluate_suites``, ``run_mechanistic_audit``, ``evaluate_q1_direct_cleavage``,
and ``evaluate_cross_species_suite`` work natively on any 1-to-N seed ensemble without
leaking member-0 predictions or non-identifiable member-specific latent vectors.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import tarfile
import tempfile
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

from ..data.ectodomain import STANDARD_RECEPTOR_BUNDLE, ReceptorInput
from ..data.modular import Observation
from .presto import (
    Presto,
    PrestoConfig,
    _add_allele_panel,
    _aggregate_allele_bag_logits,
    _extract_reg_info_cpu,
    clean_state_dict,
    decode_binding_register,
)

_Q0_POINT_TENSOR_KEYS: tuple[str, ...] = (
    "pos_w",
    "boltzmann_fe",
    "pair_open_prob",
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


def _select_archive_checkpoint_member(
    members: Sequence[str],
    *,
    use_ema: bool,
    archive_path: Path,
) -> str:
    """Resolve an archive checkpoint member strictly by basename and ``use_ema`` mode (#340).

    - ``use_ema=True`` prefers ``ema.pt``, falling back to ``last.pt``, then a unique ``*.pt``.
    - ``use_ema=False`` prefers ``last.pt``, falling back to ``ema.pt`` only if ``last.pt`` is
      absent, then a unique ``*.pt``.
    - Rejects ambiguous multiple candidates with the same preferred basename.
    """
    pt_members = [m for m in members if Path(m).name.endswith(".pt")]
    if not pt_members:
        raise RuntimeError(f"No .pt checkpoint found inside {archive_path}: {list(members)}")
    pref_order = ("ema.pt", "last.pt") if use_ema else ("last.pt", "ema.pt")
    for target_name in pref_order:
        matches = [m for m in pt_members if Path(m).name == target_name]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous archive {archive_path}: multiple '{target_name}' members: {matches}"
            )
    if len(pt_members) == 1:
        return pt_members[0]
    raise ValueError(
        f"Ambiguous archive {archive_path}: multiple '.pt' members without canonical "
        f"'last.pt'/'ema.pt': {pt_members}"
    )


def load_checkpoint_strict(
    ckpt_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    use_ema: bool = True,
) -> tuple[Presto, dict[str, Any]]:
    """Single canonical ``strict=True`` loader for ``Presto`` ``.pt`` or snapshot ``.tar``."""
    p = Path(ckpt_path)
    raw_pt = p
    selected_member: str | None = None
    tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    if p.suffix == ".tar" or p.name.endswith(".tar.gz"):
        tmp_dir = tempfile.TemporaryDirectory()
        with tarfile.open(p, "r:*") as tf:
            members = [m.name for m in tf.getmembers() if m.isfile()]
            pick = _select_archive_checkpoint_member(members, use_ema=bool(use_ema), archive_path=p)
            selected_member = pick
            tf.extract(pick, path=tmp_dir.name, filter="data")
            raw_pt = Path(tmp_dir.name) / pick
    try:
        payload = torch.load(raw_pt, map_location="cpu", weights_only=False)
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()

    from ..training.checkpoints import validate_checkpoint_payload_schema

    validate_checkpoint_payload_schema(payload, path=p)
    raw_cfg = payload.get("model_config") or payload.get("config")
    if not isinstance(raw_cfg, dict):
        raise ValueError(f"Checkpoint {p} missing 'model_config' dict")
    cfg = PrestoConfig.from_dict(raw_cfg)
    model = Presto(cfg)

    base_sd = (
        payload.get("model_state_dict") or payload.get("model_state") or payload.get("state_dict")
    )
    ema_shadow: Mapping[str, Any] | None = None
    if use_ema:
        ema_raw = payload.get("ema_state_dict")
        if isinstance(ema_raw, Mapping) and isinstance(ema_raw.get("shadow"), Mapping):
            ema_shadow = ema_raw["shadow"]
        elif isinstance(ema_raw, Mapping) and "updates" not in ema_raw and len(ema_raw) > 20:
            ema_shadow = ema_raw
        elif isinstance(payload.get("ema_shadow"), Mapping):
            ema_shadow = payload["ema_shadow"]

    ema_overlay_count = 0
    if isinstance(base_sd, Mapping):
        clean_sd = clean_state_dict(base_sd)
        if ema_shadow is not None:
            for k, v in clean_state_dict(ema_shadow).items():
                if k in clean_sd:
                    clean_sd[k] = v
                    ema_overlay_count += 1
    elif ema_shadow is not None and len(ema_shadow) > 0:
        clean_sd = clean_state_dict(ema_shadow)
        ema_overlay_count = len(clean_sd)
    else:
        raise ValueError(f"Checkpoint {p} missing model weights ('model_state_dict'/'model_state')")

    selected_is_ema_file = (
        Path(selected_member).name == "ema.pt"
        if selected_member is not None
        else p.name == "ema.pt"
    )
    used_ema_actual = bool(ema_overlay_count > 0 or selected_is_ema_file)

    model.load_state_dict(clean_sd, strict=True)
    model.to(device).eval()
    meta = {
        "path": str(p),
        "selected_member": selected_member,
        "step": payload.get("step"),
        "run_id": payload.get("run_id"),
        "run_name": payload.get("run_name"),
        "size_preset": payload.get("size_preset"),
        "used_ema": used_ema_actual,
        "ema_overlay_count": int(ema_overlay_count),
        "pos_encoding": cfg.backbone.pos_encoding,
        "sequence_pos_encoding": cfg.backbone.pos_encoding,
        "pfr_pos_mode": cfg.binding.pfr_pos_mode,
        "bag_agg_mode": cfg.presentation.bag_agg_mode,
        "kd_residual_bound": cfg.binding.kd_residual_bound,
        "boltzmann_kd_residual_bound": cfg.binding.kd_residual_bound,
        "register_preserving_presentation": cfg.presentation.register_preserving,
        "core_relative_recognition": cfg.recognition.core_relative,
        "ms_encoder_mode": cfg.mass_spec.encoder_mode,
        "tcr_surface_mode": cfg.recognition.tcr_surface_mode,
        "groove_grid_mode": cfg.binding.groove_grid_mode,
        "n_grid_slots": (
            len(cfg.groove_grid_slots) if cfg.groove_grid_slots else model._n_grid_total
        ),
        "params": sum(param.numel() for param in model.parameters()),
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


class PrestoEnsemble(nn.Module):
    """Drop-in multi-seed ensemble over ``Presto`` models for inference & release eval."""

    def __init__(self, models: Sequence[Presto]) -> None:
        super().__init__()
        if not models:
            raise ValueError("PrestoEnsemble requires at least one Presto member")
        self.bag_agg_mode = models[0].config.bag_agg_mode
        if any(m.config.bag_agg_mode != self.bag_agg_mode for m in models):
            raise ValueError("All ensemble members must share bag_agg_mode")
        self.members = nn.ModuleList(list(models))
        self.eval()

    @property
    def n_members(self) -> int:
        return len(self.members)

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
            assert isinstance(m, Presto)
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
        for m in self.members:
            assert isinstance(m, Presto)
            p_m, b_m = m._predict_panel_with_batch(rows, receptors=receptors)
            all_panels.append(p_m)
            all_batches.append(b_m)
        if len(all_panels) == 1:
            return all_panels[0]

        q0_ens = _ensemble_q0([b.get("q0") for b in all_batches])
        candidates = _ensemble_candidates(all_batches, self.bag_agg_mode)
        spans = all_batches[0]["row_cand_spans"]
        pair_ids = all_batches[0]["cand_pair_ids"]
        best_binding, best_pres = _recompute_best_candidates(
            spans, pair_ids, q0_ens, candidates["c_pres_mu"]
        )
        ensemble: dict[str, Any] = dict(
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
                if k in ("alleles", "deconvolution"):
                    continue
                if k == "binding_register":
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
                    combined[k] = _combine_node([mp[k] for mp in member_row_panels])
            if "alleles" in member_row_panels[0]:
                _add_allele_panel(combined, row, i, ensemble, reg_cpu, self.bag_agg_mode)
            out_panels.append(combined)
        return out_panels


PrestoV8Ensemble = PrestoEnsemble
load_v8_checkpoint_strict = load_checkpoint_strict

__all__ = [
    "PrestoEnsemble",
    "PrestoV8Ensemble",
    "load_checkpoint_strict",
    "load_v8_checkpoint_strict",
]
