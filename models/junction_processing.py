"""Shared, cut-aligned source-boundary correction to presentation supply.

The same ordered residue representation and MLP serve class I/II and N/C
boundaries. Missing reference context contributes zero; a known protein end is
a valid boundary with an empty exterior. This score is not a cleavage rate.
"""

import torch
from torch import nn


class JunctionProcessing(nn.Module):
    radius = 6

    def __init__(self, d_model, state_width=0):
        super().__init__()
        self.d_model = d_model
        self.state_width = state_width
        width = 2 * self.radius * (d_model + 1) + 6 + state_width
        self.input = nn.Linear(width, d_model)
        self.activation = nn.GELU()
        self.readout = nn.Linear(d_model, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def feature_names(self):
        positions = list(range(-self.radius, 0)) + list(range(1, self.radius + 1))
        return (
            [f"junction:{p}:representation:{i}" for p in positions for i in range(self.d_model)]
            + [f"junction:{p}:present" for p in positions]
            + [
                "junction:class:I",
                "junction:class:II",
                "junction:side:N",
                "junction:side:C",
                "junction:protein_terminus:value",
                "junction:protein_terminus:known",
            ]
            + [f"junction:apc_state:{i}" for i in range(self.state_width)]
        )

    def boundary_features(self, row, states, mhc_class, side, state=None):
        if mhc_class not in ("I", "II") or side not in ("N", "C"):
            raise ValueError("resolved MHC class and N/C boundary required")
        context = row.context
        flank = context.source_n if side == "N" else context.source_c
        if flank is None:
            return None
        peptide = states[row.peptide]
        empty = peptide.new_zeros((0, self.d_model))
        flank_states = states[flank] if flank else empty
        left, right = (flank_states, peptide) if side == "N" else (peptide, flank_states)
        left, right = left[-self.radius :], right[: self.radius]

        def padding(n):
            return peptide.new_zeros((n, self.d_model))

        ordered = torch.cat(
            [padding(self.radius - len(left)), left, right, padding(self.radius - len(right))], 0
        )
        present = (
            [0.0] * (self.radius - len(left))
            + [1.0] * (len(left) + len(right))
            + [0.0] * (self.radius - len(right))
        )
        terminus = context.n_terminus if side == "N" else context.c_terminus
        flags = peptide.new_tensor(
            present
            + [
                float(mhc_class == "I"),
                float(mhc_class == "II"),
                float(side == "N"),
                float(side == "C"),
                float(terminus or False),
                float(terminus is not None),
            ]
        )
        values = [ordered.flatten(), flags]
        if self.state_width:
            if state is None or state.shape != (self.state_width,):
                raise ValueError("junction correction requires the declared shared APC state")
            values.append(state)
        return torch.cat(values)

    def forward(self, row, states, mhc_class, state=None):
        corrections = {}
        for side in ("N", "C"):
            features = self.boundary_features(row, states, mhc_class, side, state)
            corrections[side] = (
                self.readout(self.activation(self.input(features))).squeeze(-1)
                if features is not None
                else self.readout.weight.new_zeros(())
            )
        return sum(corrections.values()), corrections

    def forward_batch(
        self,
        items: list[tuple[object, str, torch.Tensor | None]],
        states: dict[str, torch.Tensor],
    ) -> list[tuple[torch.Tensor, dict[str, torch.Tensor]]]:
        """Batched equivalent of ``forward`` across multiple `(row, mhc_class, apc_state)` items."""
        if not items:
            return []
        zero = self.readout.weight.new_zeros(())
        ref = next(iter(states.values()))
        pad_cache: dict[int, torch.Tensor] = {}

        def _pad(n: int) -> torch.Tensor:
            if n not in pad_cache:
                pad_cache[n] = ref.new_zeros((n, self.d_model))
            return pad_cache[n]

        empty_seq = _pad(0)
        ordered_list: list[torch.Tensor] = []
        flag_rows: list[list[float]] = []
        state_list: list[torch.Tensor] = []
        slot_map: list[tuple[int, str]] = []

        for idx, (row, mhc_class, apc_state) in enumerate(items):
            if mhc_class not in ("I", "II"):
                raise ValueError("resolved MHC class and N/C boundary required")
            context = row.context
            peptide = states[row.peptide]
            for side in ("N", "C"):
                flank = context.source_n if side == "N" else context.source_c
                if flank is None:
                    continue
                flank_states = states[flank] if flank else empty_seq
                left, right = (flank_states, peptide) if side == "N" else (peptide, flank_states)
                left, right = left[-self.radius :], right[: self.radius]
                ordered = torch.cat(
                    [_pad(self.radius - len(left)), left, right, _pad(self.radius - len(right))], 0
                )
                present = (
                    [0.0] * (self.radius - len(left))
                    + [1.0] * (len(left) + len(right))
                    + [0.0] * (self.radius - len(right))
                )
                terminus = context.n_terminus if side == "N" else context.c_terminus
                flag_rows.append(
                    present
                    + [
                        float(mhc_class == "I"),
                        float(mhc_class == "II"),
                        float(side == "N"),
                        float(side == "C"),
                        float(terminus or False),
                        float(terminus is not None),
                    ]
                )
                ordered_list.append(ordered.flatten())
                if self.state_width:
                    if apc_state is None or apc_state.shape != (self.state_width,):
                        raise ValueError(
                            "junction correction requires the declared shared APC state"
                        )
                    state_list.append(apc_state)
                slot_map.append((idx, side))

        per_item: list[dict[str, torch.Tensor]] = [{"N": zero, "C": zero} for _ in items]
        if ordered_list:
            parts = [
                torch.stack(ordered_list, dim=0),
                ref.new_tensor(flag_rows),
            ]
            if self.state_width:
                parts.append(torch.stack(state_list, dim=0))
            feats = torch.cat(parts, dim=-1)
            scores_u = self.readout(self.activation(self.input(feats))).squeeze(-1).unbind(0)
            for pos, (idx, side) in enumerate(slot_map):
                per_item[idx][side] = scores_u[pos]
        return [(c["N"] + c["C"], c) for c in per_item]
