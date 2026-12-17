"""Strict-compatibility multi-seed ensemble wrapper for ``PrestoV8`` checkpoints.

Honors Codex #214 (strict checkpoint compatibility, zero silent ``strict=False`` loads)
and computes calibrated heteroscedastic ensemble predictions via the Law of Total Variance:
  ``mu_ens = mean_m(mu_m)``
  ``var_ens = mean_m(exp(log_var_m)) + var_m(mu_m)``

Exposes the exact ``forward_batch`` dict contract so ``evaluate_v6_suites``,
``run_v6_mechanistic_audit``, ``evaluate_q1_direct_cleavage``, and
``evaluate_cross_species_suite`` work natively on any 3-5 seed ensemble.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn

from ..data.ectodomain import STANDARD_RECEPTOR_BUNDLE, ReceptorInput
from ..data.modular import Observation
from .presto_v8 import PrestoV8, PrestoV8Config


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
    mu_stack = torch.stack([m.float() for m in mus], dim=0)
    lv_stack = torch.stack([lv.float() for lv in log_vars], dim=0)
    mu_ens = mu_stack.mean(dim=0)
    aleatoric = torch.exp(lv_stack.clamp(-12.0, 12.0)).mean(dim=0)
    epistemic = mu_stack.var(dim=0, unbiased=False)
    lv_ens = torch.log((aleatoric + epistemic).clamp_min(1e-6))
    return mu_ens.to(dtype=mus[0].dtype), lv_ens.to(dtype=log_vars[0].dtype)


class PrestoV8Ensemble(nn.Module):
    """Drop-in multi-seed ensemble over ``PrestoV8`` models for inference & release eval."""

    def __init__(self, models: Sequence[PrestoV8]) -> None:
        super().__init__()
        if not models:
            raise ValueError("PrestoV8Ensemble requires at least one PrestoV8 member")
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
        if len(outs) == 1 or b0.get("n", 0) == 0:
            return b0

        prim_mu, prim_lv = _ensemble_moments(
            [o["primary_mu"] for o in outs],
            [o["primary_log_var"] for o in outs],
        )
        pres_mu, pres_lv = _ensemble_moments(
            [o["row_pres_mu"] for o in outs],
            [o["row_pres_log_var"] for o in outs],
        )
        pres_phys_mu = torch.stack(
            [o["row_log_n_surface_physics"].float() for o in outs], dim=0
        ).mean(dim=0)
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

        # Aggregate Q0 pair-level predictions & learned groove geometry across members
        q0_ens: dict[str, Any] | None = None
        if b0.get("q0") is not None:
            q0_ens = dict(b0["q0"])
            for k_t in ("log10_kd", "log10_half_life", "pos_w"):
                if k_t in b0["q0"] and all(
                    o.get("q0") is not None and k_t in o["q0"] for o in outs
                ):
                    q0_ens[k_t] = torch.stack([o["q0"][k_t].float() for o in outs], dim=0).mean(
                        dim=0
                    )
            if isinstance(b0["q0"].get("geom"), dict):
                g_ens: dict[str, Any] = {}
                for gk, gv in b0["q0"]["geom"].items():
                    if isinstance(gv, torch.Tensor) and all(
                        isinstance((o.get("q0") or {}).get("geom", {}).get(gk), torch.Tensor)
                        for o in outs
                    ):
                        g_ens[gk] = torch.stack(
                            [o["q0"]["geom"][gk].float() for o in outs], dim=0
                        ).mean(dim=0)
                q0_ens["geom"] = g_ens

        # Aggregate Q5 candidate-level predictions across members
        q5_ens: dict[str, Any] | None = None
        if isinstance(b0.get("q5_cands"), dict):
            q5_ens = {
                "tcell_multimer_binding": torch.stack(
                    [o["q5_cands"]["tcell_multimer_binding"].float() for o in outs], dim=0
                ).mean(dim=0),
                "tcell_functional_endogenous": torch.stack(
                    [o["q5_cands"]["tcell_functional_endogenous"].float() for o in outs], dim=0
                ).mean(dim=0),
                "tcell_values": {
                    fk: torch.stack(
                        [o["q5_cands"]["tcell_values"][fk].float() for o in outs], dim=0
                    ).mean(dim=0)
                    for fk in b0["q5_cands"]["tcell_values"]
                },
            }

        res = dict(b0)
        res.update(
            {
                "primary_mu": prim_mu,
                "primary_values": prim_mu,
                "primary_log_var": prim_lv,
                "q0": q0_ens,
                "q0_pairs": q0_ens,
                "q1_mu": q1_mu,
                "q1_log_var": q1_lv,
                "row_pres_mu": pres_mu,
                "row_log_n_surface": pres_mu,
                "row_log_n_surface_physics": pres_phys_mu.to(dtype=pres_mu.dtype),
                "row_pres_log_var": pres_lv,
                "row_obs_mu": obs_mu,
                "row_obs_log_var": obs_lv,
                "ms_det_mu": ms_mu,
                "ms_det_log_var": ms_lv,
                "q4": {"ms_observation": obs_mu, "ms_detectability": ms_mu},
                "q5_cands": q5_ens,
                "n_ensemble_members": len(outs),
            }
        )
        return res

    @torch.no_grad()
    def predict_panel(
        self,
        rows: Sequence[Observation],
        *,
        receptors: Sequence[str | ReceptorInput] = STANDARD_RECEPTOR_BUNDLE,
    ) -> list[dict[str, Any]]:
        """Ensemble full simultaneous panel via exact Law of Total Variance."""
        if not rows:
            return []
        all_panels: list[list[dict[str, Any]]] = []
        for m in self.members:
            assert isinstance(m, PrestoV8)
            all_panels.append(m.predict_panel(rows, receptors=receptors))
        if len(all_panels) == 1:
            return all_panels[0]

        def _combine_node(nodes: Sequence[Any]) -> Any:
            first = nodes[0]
            if first is None:
                return None
            if (
                isinstance(first, tuple)
                and len(first) == 2
                and isinstance(first[0], torch.Tensor)
                and isinstance(first[1], torch.Tensor)
            ):
                return _ensemble_moments([n[0] for n in nodes], [n[1] for n in nodes])
            if isinstance(first, torch.Tensor):
                return torch.stack([n.float() for n in nodes], dim=0).mean(dim=0).to(first.dtype)
            if isinstance(first, dict):
                return {k: _combine_node([n[k] for n in nodes]) for k in first}
            return first

        return [_combine_node([mp[i] for mp in all_panels]) for i in range(len(rows))]


__all__ = ["PrestoV8Ensemble", "load_v8_checkpoint_strict"]
