"""Shared result fields and row ordering for grouped batch readouts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple, TypedDict

import torch


class PrimaryFields(TypedDict):
    n: int
    primary_mu: torch.Tensor
    primary_values: torch.Tensor
    primary_log_var: torch.Tensor


def primary_fields(n: int, mu: torch.Tensor, log_var: torch.Tensor) -> PrimaryFields:
    """Keep the historical primary_values alias on every full batch."""
    return {"n": n, "primary_mu": mu, "primary_values": mu, "primary_log_var": log_var}


class Readout(NamedTuple):
    rows: Sequence[int]
    mu: torch.Tensor
    log_var: torch.Tensor


class GroupedReadouts:
    """Keep predictions and uncertainty bound to the same input row IDs."""

    def __init__(self) -> None:
        self.groups: list[Readout] = []

    def add(self, rows: Sequence[int], mu: torch.Tensor, log_var: torch.Tensor) -> None:
        self.groups.append(Readout(rows, mu, log_var))

    def gather(
        self,
        rows: Sequence[int],
        index: torch.Tensor | None,
        mu: torch.Tensor,
        log_var: torch.Tensor,
    ) -> None:
        if rows:
            if index is None:
                raise ValueError("Missing readout indices")
            self.add(rows, mu.index_select(0, index), log_var.index_select(0, index))

    def finish(self, n: int, *, dtype: torch.dtype) -> PrimaryFields:
        """Restore original order once and require exact coverage."""
        if not self.groups:
            raise ValueError("Grouped readouts require at least one tensor")
        inverse = [-1] * n
        position = 0
        for group, mu, log_var in self.groups:
            if mu.shape != (len(group),) or log_var.shape != mu.shape:
                raise ValueError("Grouped readout lengths disagree")
            for row in group:
                if not 0 <= row < n or inverse[row] != -1:
                    raise ValueError(f"Invalid or repeated readout index {row} in a batch of {n}")
                inverse[row] = position
                position += 1
        if position != n:
            raise ValueError(f"Grouped readouts cover {position} of {n} rows")
        index = torch.tensor(inverse, dtype=torch.long, device=self.groups[0].mu.device)
        return primary_fields(
            n,
            torch.cat([g.mu for g in self.groups], dim=0).to(dtype=dtype).index_select(0, index),
            torch.cat([g.log_var for g in self.groups], dim=0)
            .to(dtype=dtype)
            .index_select(0, index),
        )


def grouped_primary_fields(
    n: int,
    groups: Sequence[Sequence[int]],
    means: list[torch.Tensor],
    log_vars: list[torch.Tensor],
    *,
    dtype: torch.dtype,
) -> PrimaryFields:
    """Restore input order once for both outputs. Each row must be covered exactly once."""
    readouts = GroupedReadouts()
    for rows, mu, log_var in zip(groups, means, log_vars, strict=True):
        readouts.add(rows, mu, log_var)
    return readouts.finish(n, dtype=dtype)
