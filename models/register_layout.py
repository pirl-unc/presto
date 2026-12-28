"""Score all contiguous binding registers without repeating whole peptides per register."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from .groove_geometry import unified_candidates_v2_cached


@lru_cache(maxsize=128)
def spans_for_length(length: int) -> tuple[tuple[int, int], ...]:
    if length < 5:
        return ((0, length),)
    return tuple(
        (start, len(core)) for start, core, _ in unified_candidates_v2_cached("A" * length)
    )


@dataclass(frozen=True)
class RegisterLayout:
    """A small set of interpolation templates shared by pairs of equal length.

    The model consumes candidates in input pair order. Only the linear projections
    run in length order, before any allele-specific scoring or dropout.
    """

    groups: tuple[tuple[int, int, int], ...]  # length, pairs, registers per pair
    pair_order: torch.Tensor
    restore_order: torch.Tensor
    pair_ids: torch.Tensor
    template_ids: torch.Tensor
    starts: torch.Tensor
    lengths: torch.Tensor
    peptide_lengths: torch.Tensor
    core_lengths: tuple[int, ...]

    @classmethod
    def build(cls, peptides: Sequence[str], device: torch.device) -> RegisterLayout:
        lengths = np.fromiter(map(len, peptides), dtype=np.int64, count=len(peptides))
        sizes, inverse, counts = np.unique(lengths, return_inverse=True, return_counts=True)
        groups = []
        templates = []
        for length, count in zip(sizes.tolist(), counts.tolist(), strict=True):
            spans = spans_for_length(length)
            groups.append((length, count, len(spans)))
            templates.extend((start, width, length) for start, width in spans)

        # Compute both permutations on the host without inspecting device tensors.
        sorted_input = bool(np.all(lengths[:-1] <= lengths[1:]))
        per_size = np.array([group[2] for group in groups], dtype=np.int64)
        per_pair = per_size[inverse]
        pairs = np.repeat(np.arange(len(peptides)), per_pair)
        offset = np.arange(len(pairs)) - (np.cumsum(per_pair) - per_pair)[pairs]
        template_ids = (np.cumsum(per_size) - per_size)[inverse[pairs]] + offset
        if sorted_input:
            # Shared banks are usually length-sorted before pair chunking.
            order = restore = np.empty(0, dtype=np.int64)
        else:
            order = np.argsort(lengths, kind="stable")
            sorted_counts = per_pair[order]
            sorted_starts = np.empty_like(per_pair)
            sorted_starts[order] = np.cumsum(sorted_counts) - sorted_counts
            restore = sorted_starts[pairs] + offset
        # One transfer for all indexing metadata including the ragged offsets.
        indices = np.concatenate(
            (order, restore, pairs, template_ids, np.asarray(templates).T.ravel())
        )
        meta = torch.from_numpy(indices).to(device=device, non_blocking=True)
        perm, undo, ids, tids, starts, widths, lens = meta.split(
            [len(order), len(restore), len(pairs), len(pairs)] + [len(templates)] * 3
        )
        return cls(
            tuple(groups),
            perm,
            undo,
            ids,
            tids,
            starts,
            widths,
            lens,
            tuple(width for _, width, _ in templates),
        )

    def expand(self, template_values: torch.Tensor) -> torch.Tensor:
        return template_values.index_select(0, self.template_ids)

    def project(self, states: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Contract [template, slot, position] with each [pair, position, feature].

        One strided batched product per distinct length. No register-by-length-by-
        feature tensor is built, including in backward. Only projected slots move
        back into the original candidate order.
        """
        slots, features = weights.size(1), states.size(2)
        ordered = states.index_select(0, self.pair_order) if self.pair_order.numel() else states
        parts = []
        template = 0
        blocks = ordered.split([group[1] for group in self.groups], dim=0)
        for (length, count, registers), block in zip(self.groups, blocks, strict=True):
            matrix = weights[template : template + registers, :, :length].flatten(0, 1)
            tokens = block[:, :length]
            if count >= 4:
                # Single dense 2D GEMM (count * features, length) @ (length, registers * slots)
                # avoids broadcasting `matrix` across `count` small bmm slabs + broadcast backward!
                out = torch.nn.functional.linear(tokens.transpose(1, 2), matrix).transpose(1, 2)
            else:
                out = torch.bmm(matrix.expand(count, -1, -1), tokens)
            parts.append(out.reshape(count * registers, slots, features))
            template += registers
        result = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        return result.index_select(0, self.restore_order) if self.restore_order.numel() else result
