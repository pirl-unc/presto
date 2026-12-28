"""Measurement resolution and stability. Protocol parameters never enter presentation."""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
from torch import nn
from torch.nn import functional as F


def binding_scale(method: Any) -> str:
    """Choose a quantitative measurement only when the recorded mechanism supports it."""
    if method is None or method.review_status == "protocol_citation_conflict":
        return "reference"
    if method.mechanism == "competitive":
        return "ic50"
    if method.mechanism == "direct":
        return "ec50" if method.preparation == "cellular" else "kd"
    return "reference"


class BindingCalls(nn.Module):
    """Ordered logistic readout of log10 nM with method-only cutoffs and noise."""

    def __init__(self, width: int, *, ordinal: bool) -> None:
        super().__init__()
        # 500 nM is an initialization, never a relabeling rule.
        self.threshold = nn.Parameter(torch.tensor(math.log10(500.0)))
        self.raw_width = nn.Parameter(torch.zeros(()))
        self.method = nn.Linear(width, 2, bias=False)
        self.affinity_offset = nn.Linear(width, 1, bias=False)
        self.grade_gaps = nn.Parameter(torch.zeros(2)) if ordinal else None

    def condition_affinity(
        self, affinity: torch.Tensor, conditions: torch.Tensor, bound: float
    ) -> torch.Tensor:
        """Apply one protocol shift before observing either precision."""
        return affinity + bound * torch.tanh(self.affinity_offset(conditions).squeeze(-1))

    def forward(self, affinity: torch.Tensor, method: torch.Tensor) -> torch.Tensor:
        shift, spread = self.method(method).unbind(-1)
        width = 0.05 + F.softplus(self.raw_width + spread)
        return (self.threshold + shift - affinity) / width

    def grade_log_probabilities(self, detection: torch.Tensor) -> torch.Tensor:
        """Log P(negative, low, intermediate, high). The last three sum to P(detected)."""
        if self.grade_gaps is None:
            raise ValueError("Ordinal binding requires graded supervision")
        gaps = F.softplus(self.grade_gaps.float()) + 0.05
        first = detection.float()
        later = first.unsqueeze(-1) - gaps.cumsum(0)
        # log(sigmoid(a) - sigmoid(b)) with b < a, stable even in saturated tails.
        earlier = torch.stack((first, later[..., 0]), -1)
        middle = F.logsigmoid(earlier) + F.logsigmoid(-later) + torch.log(-torch.expm1(-gaps))
        return torch.cat(
            (F.logsigmoid(-first).unsqueeze(-1), middle, F.logsigmoid(later[..., 1:])), -1
        )

    def loss(
        self, detection: torch.Tensor, targets: torch.Tensor, grades: Sequence[str | None]
    ) -> torch.Tensor:
        binary = F.binary_cross_entropy_with_logits(detection, targets, reduction="none")
        if self.grade_gaps is None or not any(grades):
            return binary
        levels = {None: 0, "low": 1, "intermediate": 2, "high": 3}
        indices = torch.tensor([levels[g] for g in grades], device=detection.device)
        ordinal = -self.grade_log_probabilities(detection).gather(1, indices[:, None]).squeeze(-1)
        # A graded positive replaces its binary loss, avoiding a second positive vote.
        return torch.where(indices > 0, ordinal, binary)


STABILITY_ENDPOINTS = ("half_life", "koff", "kon", "tm", "td50")
LOG_HALF_LIFE_FACTOR = math.log10(math.log(2.0) / 60.0)


class StabilityReadouts(nn.Module):
    """One kinetic component and one thermal reference per unique peptide–groove pair."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.kinetics = nn.Linear(width, 1)
        self.thermal = nn.Linear(width, 1)
        self.protocol = nn.Linear(width, len(STABILITY_ENDPOINTS), bias=False)
        self.log_noise_variance = nn.Parameter(torch.zeros(len(STABILITY_ENDPOINTS)))
        self.td50_offset = nn.Parameter(torch.zeros(()))

    def reference(
        self,
        binding: torch.Tensor,
        baseline_duration: torch.Tensor,
        bound: float,
        *,
        surface_only: bool,
    ) -> dict[str, torch.Tensor]:
        residual = self.kinetics(binding).squeeze(-1)
        if bound > 0:
            residual = bound * torch.tanh(residual / bound)
        duration = baseline_duration + residual
        states = {
            "kinetic_residual": residual,
            "log10_koff": LOG_HALF_LIFE_FACTOR - duration,
            "log10_half_life": duration,
        }
        if not surface_only:
            states["thermal_reference_celsius"] = 50.0 + 25.0 * self.thermal(binding).squeeze(-1)
            states["log10_half_life_logvar"] = self.log_noise_variance[0].expand_as(duration)
        return states

    def forward(
        self, endpoints: Sequence[str], states: dict[str, torch.Tensor], protocol: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Read each assay directly from the reference states, in the reported units."""
        off_rate = states["log10_koff"]
        temperature = states["thermal_reference_celsius"]
        # Kd in nM, koff in 1/s, kon in 1/(M*s). Single effective kinetic component.
        predictions = torch.stack(
            (
                LOG_HALF_LIFE_FACTOR - off_rate,
                off_rate,
                off_rate - states["log10_kd"] + 9.0,
                temperature,
                temperature + self.td50_offset,
            ),
            -1,
        )
        indices = torch.tensor(
            [STABILITY_ENDPOINTS.index(ep) for ep in endpoints], device=protocol.device
        )
        adjustment = torch.tanh(self.protocol(protocol))
        # log10 kinetic units and degrees C have different correction scales.
        limits = adjustment.new_tensor([0.5, 0.5, 0.5, 10.0, 10.0])
        measured = (predictions + limits * adjustment).gather(1, indices[:, None]).squeeze(-1)
        log_variance = self.log_noise_variance.index_select(0, indices)
        return measured, log_variance
