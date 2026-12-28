"""Ragged binding-register expansion and reduction for the presentation layer."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .presto_v6 import _segment_logsumexp_and_softmax


@dataclass(frozen=True)
class PresentationRegisters:
    """One contiguous group of registers per observation–allele candidate.

    Binding is cached by unique peptide–groove pair. Loading is conditional on
    the observation, so two occurrences of the same pair need separate groups.
    """

    candidate_ids: torch.Tensor
    states: torch.Tensor
    log_weights: torch.Tensor
    n_candidates: int

    @classmethod
    def expand(
        cls,
        *,
        states: torch.Tensor,
        pair_ids: torch.Tensor,
        log_weights: torch.Tensor,
        counts: torch.Tensor,
        candidate_pairs: torch.Tensor,
        n_registers: int,
    ) -> PresentationRegisters:
        """Expand only repeated pairs. Pair IDs are assigned in first-seen order."""
        n_candidates = candidate_pairs.numel()
        if n_candidates == counts.numel():
            return cls(pair_ids, states, log_weights, n_candidates)

        # Map each destination register to its offset within the source pair.
        # output_size is known from the sequence lengths, avoiding a GPU sync.
        sizes = counts.long()
        lengths = sizes.index_select(0, candidate_pairs)
        device = states.device
        owners = torch.repeat_interleave(
            torch.arange(n_candidates, device=device), lengths, output_size=n_registers
        )
        source_starts = (sizes.cumsum(0) - sizes).index_select(0, candidate_pairs)
        target_starts = lengths.cumsum(0) - lengths
        indices = torch.arange(n_registers, device=device) + (
            source_starts - target_starts
        ).index_select(0, owners)
        return cls(
            owners,
            states.index_select(0, indices),
            log_weights.index_select(0, indices),
            n_candidates,
        )

    def gather(self, per_candidate: torch.Tensor) -> torch.Tensor:
        return per_candidate.index_select(0, self.candidate_ids)

    def pool_score(self, loading: torch.Tensor) -> torch.Tensor:
        """The same log partition ratio for score-only callers, without pooling vectors."""
        ids, n = self.candidate_ids, self.n_candidates
        prior = self.log_weights.float()
        base, _ = _segment_logsumexp_and_softmax(prior, ids, n)
        total, _ = _segment_logsumexp_and_softmax(prior + loading.float(), ids, n)
        return (total - base).to(loading.dtype)

    def pool(
        self,
        loading: torch.Tensor,
        wildtype: torch.Tensor,
        state: torch.Tensor,
        log_variance: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Return one loading score, WT penalty input, state and noise estimate per candidate.

        The log partition ratio preserves changes in the total score even when
        conditional weights are unchanged. Subtracting the original partition
        also makes zero loading a no-op independent of the number of registers.
        """
        ids, n = self.candidate_ids, self.n_candidates
        prior = self.log_weights.float()
        base, binding = _segment_logsumexp_and_softmax(prior, ids, n)
        total, weights = _segment_logsumexp_and_softmax(prior + loading.float(), ids, n)
        wildtype_total, _ = _segment_logsumexp_and_softmax(prior + wildtype.float(), ids, n)
        # Match the existing allele aggregation convention for log variance.
        pooled_state = weights.new_zeros((n, state.shape[-1])).index_add_(
            0, ids, weights[:, None] * state.float()
        )
        pooled_log_variance = weights.new_zeros(n).index_add_(
            0, ids, weights * log_variance.float()
        )
        return (
            (total - base).to(loading.dtype),
            (wildtype_total - base).to(wildtype.dtype),
            pooled_state.to(state.dtype),
            pooled_log_variance.to(log_variance.dtype),
            {
                "binding_weights": binding,
                "presentation_weights": weights,
                "loading_residual": loading,
            },
        )
