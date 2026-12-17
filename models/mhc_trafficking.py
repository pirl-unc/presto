"""Continuous MHC trafficking & loading-route module (replaces binary Class I/II APC masks).

Answers *"where does an MHC molecule like this live and how does it get loaded?"* directly
from its 4-domain ectodomain ``(groove1, groove2, stalk1, stalk2)``, cellular APC state,
active pathway gates, and optional source-protein localization:

  Routes (continuous simplex summing to 1.0):
    0. ``er_plc``            — Proteasome -> TAP1/2 -> ERAP1/2 -> ER PLC (TAPBP/CALR/PDIA3)
    1. ``tap_independent_er`` — ER signal peptidase / SPP / TEIPP loading (survives TAP1/2 KO)
    2. ``non_er_tapbpr``     — Post-ER / Golgi / surface TAPBPR kinetic editing (Morozov-style)
    3. ``endosomal_miic``    — Internalized/membrane -> cathepsins / CD74 / HLA-DM/DO (cross-pres)
    4. ``autophagy_ii``      — Cytosolic/nuclear -> macroautophagy/CMA -> MHC-II loading
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

TRAFFICKING_ROUTES: tuple[str, ...] = (
    "er_plc",
    "tap_independent_er",
    "non_er_tapbpr",
    "endosomal_miic",
    "autophagy_ii",
)
NUM_TRAFFICKING_ROUTES = len(TRAFFICKING_ROUTES)


class MHCTraffickingModule(nn.Module):
    """Predict continuous 5-route loading weights from MHC ectodomain + cell/pathway state."""

    def __init__(
        self,
        d_model: int,
        *,
        d_context: int = 0,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_context = int(d_context)
        self.missing_stalk1 = nn.Parameter(torch.zeros(self.d_model))
        self.missing_stalk2 = nn.Parameter(torch.zeros(self.d_model))

        # Inputs: [g1, g2, s1, s2, has_stalk(1), pathway_gates(5), optional context(d_context)]
        in_dim = 4 * self.d_model + 1 + 5 + self.d_context
        out_proj = nn.Linear(hidden_dim, NUM_TRAFFICKING_ROUTES)
        nn.init.zeros_(out_proj.weight)
        # Mild physical initial prior across routes (fully learned from data!)
        with torch.no_grad():
            out_proj.bias.copy_(torch.tensor([0.3, -0.5, -0.4, 0.3, -0.5]))
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            out_proj,
        )
        # Learnable log-penalty applied when an explicit pathway gate is turned OFF (0.0)
        self.pathway_suppress_scale = nn.Parameter(torch.tensor(3.0))

    def forward(
        self,
        enc_g1: torch.Tensor,
        enc_g2: torch.Tensor,
        enc_s1: torch.Tensor | None = None,
        enc_s2: torch.Tensor | None = None,
        *,
        has_stalk: torch.Tensor | None = None,
        has_s1: torch.Tensor | None = None,
        has_s2: torch.Tensor | None = None,
        pathway_gates: torch.Tensor | None = None,
        context_vec: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Return continuous route probabilities & log-weights for `(..., d_model)` inputs.

        ``pathway_gates`` (optional, shape ``(..., 5)`` in ``[0, 1]``):
          ``[cytosolic_proteasome, tap_transport, erap_trimming, plc_tapasin, tapbpr]``.
          Defaults to all-1.0 (unperturbed cell). When explicit pathways are absent (e.g.
          Morozov non-ER TAPBPR loading: TAP=0, ERAP=0, PLC=0, TAPBPR=1), ``er_plc`` is
          smoothly suppressed and weight shifts onto ``non_er_tapbpr`` / ``tap_independent_er``.
        """
        lead = enc_g1.shape[:-1]
        dev, dt = enc_g1.device, enc_g1.dtype
        miss1 = self.missing_stalk1.to(device=dev, dtype=dt).expand(*lead, -1)
        miss2 = self.missing_stalk2.to(device=dev, dtype=dt).expand(*lead, -1)
        if enc_s1 is None:
            s1 = miss1
        else:
            s1_raw = enc_s1.to(device=dev, dtype=dt)
            if has_s1 is not None:
                m1 = has_s1.to(device=dev, dtype=dt).reshape(*lead, 1) > 0.5
                s1 = torch.where(m1, s1_raw, miss1)
            else:
                s1 = s1_raw
        if enc_s2 is None:
            s2 = miss2
        else:
            s2_raw = enc_s2.to(device=dev, dtype=dt)
            if has_s2 is not None:
                m2 = has_s2.to(device=dev, dtype=dt).reshape(*lead, 1) > 0.5
                s2 = torch.where(m2, s2_raw, miss2)
            else:
                s2 = s2_raw
        if has_stalk is not None:
            hs = has_stalk.to(device=dev, dtype=dt).reshape(*lead, 1)
        elif has_s1 is not None or has_s2 is not None:
            h1 = (
                has_s1.to(device=dev, dtype=dt).reshape(*lead, 1)
                if has_s1 is not None
                else enc_g1.new_full((*lead, 1), 1.0 if enc_s1 is not None else 0.0)
            )
            h2 = (
                has_s2.to(device=dev, dtype=dt).reshape(*lead, 1)
                if has_s2 is not None
                else enc_g1.new_full((*lead, 1), 1.0 if enc_s2 is not None else 0.0)
            )
            hs = ((h1 > 0.5) | (h2 > 0.5)).to(dtype=dt)
        else:
            hs = enc_g1.new_full(
                (*lead, 1), 1.0 if (enc_s1 is not None or enc_s2 is not None) else 0.0
            )
        if pathway_gates is None:
            pg = enc_g1.new_ones((*lead, 5))
        else:
            pg = pathway_gates.to(device=dev, dtype=dt).clamp(0.0, 1.0)

        parts = [enc_g1, enc_g2, s1, s2, hs, pg]
        if self.d_context > 0:
            if context_vec is None:
                parts.append(enc_g1.new_zeros((*lead, self.d_context)))
            else:
                parts.append(context_vec.to(device=dev, dtype=dt))
        logits = self.net(torch.cat(parts, dim=-1))

        # Apply physical pathway availability suppression:
        #   - er_plc requires proteasome * tap * plc
        #   - tap_independent_er still requires ER / non-blocked state (bypassing TAP)
        #   - non_er_tapbpr requires tapbpr
        suppress = F.softplus(self.pathway_suppress_scale)
        avail_er_plc = (pg[..., 0] * pg[..., 1] * pg[..., 3]).clamp(0.0, 1.0)
        avail_tapbpr = pg[..., 4].clamp(0.0, 1.0)
        route_pen = torch.stack(
            [
                -suppress * (1.0 - avail_er_plc),
                torch.zeros_like(avail_er_plc),
                -suppress * (1.0 - avail_tapbpr),
                torch.zeros_like(avail_er_plc),
                torch.zeros_like(avail_er_plc),
            ],
            dim=-1,
        )
        logits = logits + route_pen
        weights = F.softmax(logits, dim=-1)
        return {
            "logits": logits,
            "weights": weights,
            "by_route": {name: weights[..., idx] for idx, name in enumerate(TRAFFICKING_ROUTES)},
        }
