"""Species- and receptor-agnostic sequence-conditioned MHC-effector docking module.

Replaces fixed mammalian ``[CD8, CD4]`` enums with a physical docking interface over the
4-domain MHC ectodomain ``(groove1, groove2, stalk1, stalk2)`` and any sequence-encoded
effector receptor ``(receptor_chain1, receptor_chain2)``:
  - Stalk-docking pathway: ``(stalk1, stalk2) × (r1, r2)`` captures membrane-proximal
    coreceptor engagement (CD8αβ ↔ α3/β2m, CD4 ↔ α2/β2, chimeric AAD stalks, shark/cod).
  - Groove-docking pathway: ``(groove1, groove2) × (r1, r2)`` captures α1/α2-helix
    engagement (CD94/NKG2A/C ↔ HLA-E, KIR ↔ HLA-C/Bw4, LILRB1 ↔ α3/β2m, plus graceful
    fallback when a legacy 2-domain ``MHCInput`` lacks explicit stalk sequences).
  - Coreceptor-independent pathway (``r1=None, r2=None``): scores compatibility for
    DN / γδ / MAIT / iNKT / Atlantic-cod coreceptor-independent recognition.
"""

from __future__ import annotations

import math
import torch
from torch import nn


class ReceptorDockingModule(nn.Module):
    """Score sequence-conditioned compatibility between any 4-domain MHC and any receptor."""

    def __init__(self, d_model: int, *, d_dock: int = 64) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_dock = int(d_dock)

        # Learned fallback embeddings when a receptor is monomeric (r2=None),
        # coreceptor-independent (r1=r2=None), or a legacy 2-domain MHC lacks stalk1/stalk2.
        self.missing_stalk1 = nn.Parameter(torch.zeros(self.d_model))
        self.missing_stalk2 = nn.Parameter(torch.zeros(self.d_model))
        self.missing_rec1 = nn.Parameter(torch.zeros(self.d_model))
        self.missing_rec2 = nn.Parameter(torch.zeros(self.d_model))

        # Separate membrane-proximal stalk interface & groove-helix interface projections
        self.mhc_stalk_proj = nn.Sequential(
            nn.LayerNorm(2 * self.d_model + 1),
            nn.Linear(2 * self.d_model + 1, self.d_dock),
            nn.GELU(),
            nn.Linear(self.d_dock, self.d_dock),
        )
        self.mhc_groove_proj = nn.Sequential(
            nn.LayerNorm(2 * self.d_model),
            nn.Linear(2 * self.d_model, self.d_dock),
            nn.GELU(),
            nn.Linear(self.d_dock, self.d_dock),
        )
        self.rec_stalk_proj = nn.Sequential(
            nn.LayerNorm(2 * self.d_model + 2),
            nn.Linear(2 * self.d_model + 2, self.d_dock),
            nn.GELU(),
            nn.Linear(self.d_dock, self.d_dock),
        )
        self.rec_groove_proj = nn.Sequential(
            nn.LayerNorm(2 * self.d_model + 2),
            nn.Linear(2 * self.d_model + 2, self.d_dock),
            nn.GELU(),
            nn.Linear(self.d_dock, self.d_dock),
        )
        # Joint interaction MLP combining stalk bilinear, groove bilinear, and summary features
        out_proj = nn.Linear(self.d_dock, 1)
        nn.init.zeros_(out_proj.weight)
        nn.init.zeros_(out_proj.bias)
        self.joint_mlp = nn.Sequential(
            nn.LayerNorm(2 * self.d_dock + 2),
            nn.Linear(2 * self.d_dock + 2, self.d_dock),
            nn.GELU(),
            out_proj,
        )
        self.scale_stalk = nn.Parameter(torch.tensor(0.5))
        self.scale_groove = nn.Parameter(torch.tensor(0.5))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        enc_g1: torch.Tensor,
        enc_g2: torch.Tensor,
        enc_s1: torch.Tensor | None,
        enc_s2: torch.Tensor | None,
        enc_r1: torch.Tensor | None,
        enc_r2: torch.Tensor | None,
        *,
        has_stalk: torch.Tensor | None = None,
        has_s1: torch.Tensor | None = None,
        has_s2: torch.Tensor | None = None,
        has_r1: torch.Tensor | None = None,
        has_r2: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute docking compatibility logit & probability for `(..., d_model)` inputs."""
        lead = enc_g1.shape[:-1]
        dev, dt = enc_g1.device, enc_g1.dtype

        miss1 = self.missing_stalk1.to(device=dev, dtype=dt).expand(*lead, -1)
        miss2 = self.missing_stalk2.to(device=dev, dtype=dt).expand(*lead, -1)
        if enc_s1 is None:
            s1 = miss1
        else:
            s1_raw = enc_s1.to(device=dev, dtype=dt)
            if has_s1 is not None:
                s1 = torch.where(
                    has_s1.to(device=dev, dtype=dt).reshape(*lead, 1) > 0.5, s1_raw, miss1
                )
            else:
                s1 = s1_raw
        if enc_s2 is None:
            s2 = miss2
        else:
            s2_raw = enc_s2.to(device=dev, dtype=dt)
            if has_s2 is not None:
                s2 = torch.where(
                    has_s2.to(device=dev, dtype=dt).reshape(*lead, 1) > 0.5, s2_raw, miss2
                )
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

        if enc_r1 is None:
            r1 = self.missing_rec1.to(device=dev, dtype=dt).expand(*lead, -1)
            hr1_default = 0.0
        else:
            r1 = enc_r1.to(device=dev, dtype=dt)
            hr1_default = 1.0
        if enc_r2 is None:
            r2 = self.missing_rec2.to(device=dev, dtype=dt).expand(*lead, -1)
            hr2_default = 0.0
        else:
            r2 = enc_r2.to(device=dev, dtype=dt)
            hr2_default = 1.0
        hr1 = (
            enc_g1.new_full((*lead, 1), hr1_default)
            if has_r1 is None
            else has_r1.to(device=dev, dtype=dt).reshape(*lead, 1)
        )
        hr2 = (
            enc_g1.new_full((*lead, 1), hr2_default)
            if has_r2 is None
            else has_r2.to(device=dev, dtype=dt).reshape(*lead, 1)
        )

        m_stalk = self.mhc_stalk_proj(torch.cat([s1, s2, hs], dim=-1))
        m_groove = self.mhc_groove_proj(torch.cat([enc_g1, enc_g2], dim=-1))
        rec_in = torch.cat([r1, r2, hr1, hr2], dim=-1)
        r_stalk = self.rec_stalk_proj(rec_in)
        r_groove = self.rec_groove_proj(rec_in)

        inv_s = 1.0 / math.sqrt(self.d_dock)
        stalk_prod = m_stalk * r_stalk
        groove_prod = m_groove * r_groove
        stalk_score = stalk_prod.sum(dim=-1) * inv_s
        groove_score = groove_prod.sum(dim=-1) * inv_s

        joint_in = torch.cat(
            [stalk_prod, groove_prod, stalk_score.unsqueeze(-1), groove_score.unsqueeze(-1)],
            dim=-1,
        )
        delta = self.joint_mlp(joint_in).squeeze(-1)
        logit = (
            self.bias + self.scale_stalk * stalk_score + self.scale_groove * groove_score + delta
        )
        return {
            "logit": logit,
            "prob": torch.sigmoid(logit),
            "stalk_score": stalk_score,
            "groove_score": groove_score,
        }
