"""Shared, cut-aligned source-boundary correction to presentation supply.

The same ordered residue representation and MLP serve class I/II and N/C
boundaries. Missing reference context contributes zero; a known protein end is
a valid boundary with an empty exterior. This score is not a cleavage rate.
"""

from typing import Any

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
        items: list[tuple[Any, str, torch.Tensor | None]],
        states: dict[str, torch.Tensor],
    ) -> list[tuple[torch.Tensor, dict[str, torch.Tensor]]]:
        """Batched equivalent of ``forward`` across multiple `(row, mhc_class, apc_state)` items."""
        if not items:
            return []
        zero = self.readout.weight.new_zeros(())
        ref = next(iter(states.values()))
        dev, dtype = ref.device, ref.dtype
        r = self.radius

        seq_off: dict[str, int] = {}
        buf_parts: list[torch.Tensor] = [torch.zeros((1, self.d_model), device=dev, dtype=dtype)]
        buf_len = 1

        def _reg(seq: str) -> tuple[int, int]:
            nonlocal buf_len
            if not seq:
                return 0, 0
            off = seq_off.get(seq)
            if off is None:
                off = buf_len
                st = states[seq]
                seq_off[seq] = off
                buf_parts.append(st)
                buf_len += st.size(0)
            return off, len(seq)

        gather_idxs: list[int] = []
        flag_rows: list[list[float]] = []
        state_list: list[torch.Tensor] = []
        slot_map: list[tuple[int, str]] = []

        for idx, (row, mhc_class, apc_state) in enumerate(items):
            if mhc_class not in ("I", "II"):
                raise ValueError("resolved MHC class and N/C boundary required")
            context = row.context
            p_off, p_len = _reg(row.peptide)
            for side in ("N", "C"):
                flank = context.source_n if side == "N" else context.source_c
                if flank is None:
                    continue
                f_off, f_len = _reg(flank)
                if side == "N":
                    l_off, l_len = f_off, f_len
                    r_off, r_len = p_off, p_len
                else:
                    l_off, l_len = p_off, p_len
                    r_off, r_len = f_off, f_len
                l_take = min(r, l_len)
                r_take = min(r, r_len)
                l_pad = r - l_take
                r_pad = r - r_take
                # [pad(l_pad), left[-l_take:], right[:r_take], pad(r_pad)]
                if l_pad:
                    gather_idxs.extend([0] * l_pad)
                if l_take:
                    l_start = l_off + l_len - l_take
                    gather_idxs.extend(range(l_start, l_start + l_take))
                if r_take:
                    gather_idxs.extend(range(r_off, r_off + r_take))
                if r_pad:
                    gather_idxs.extend([0] * r_pad)
                present = [0.0] * l_pad + [1.0] * (l_take + r_take) + [0.0] * r_pad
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
                if self.state_width:
                    if apc_state is None or apc_state.shape != (self.state_width,):
                        raise ValueError(
                            "junction correction requires the declared shared APC state"
                        )
                    state_list.append(apc_state)
                slot_map.append((idx, side))

        per_item: list[dict[str, torch.Tensor]] = [{"N": zero, "C": zero} for _ in items]
        if slot_map:
            flat_buf = torch.cat(buf_parts, dim=0)
            m_cnt = len(slot_map)
            idx_t = torch.tensor(gather_idxs, dtype=torch.long, device=dev)
            ordered_mat = flat_buf.index_select(0, idx_t).view(m_cnt, 2 * r * self.d_model)
            parts = [ordered_mat, ref.new_tensor(flag_rows)]
            if self.state_width:
                parts.append(torch.stack(state_list, dim=0))
            feats = torch.cat(parts, dim=-1)
            scores_u = self.readout(self.activation(self.input(feats))).squeeze(-1).unbind(0)
            for pos, (idx, side) in enumerate(slot_map):
                per_item[idx][side] = scores_u[pos]
        return [(c["N"] + c["C"], c) for c in per_item]

    def forward_flat(
        self,
        items: list[tuple[Any, str]],
        apc_states: torch.Tensor | None,
        token_states: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Flat-tensor equivalent of ``forward_batch`` returning `(N,)` sum of N+C corrections."""
        n_items = len(items)
        ref = self.input.weight
        dev, dt = ref.device, ref.dtype
        if n_items == 0:
            return ref.new_zeros((0,))
        r = self.radius
        d = self.d_model
        buf_parts: list[torch.Tensor] = [torch.zeros((1, d), device=dev, dtype=dt)]
        seq_offsets: dict[str, int] = {}
        cur_off = 1

        def _intern(seq: str) -> int:
            off = seq_offsets.get(seq)
            if off is not None:
                return off
            nonlocal cur_off
            st = token_states[seq]
            seq_offsets[seq] = cur_off
            buf_parts.append(st)
            off = cur_off
            cur_off += st.size(0)
            return off

        gather_idxs: list[int] = []
        flag_rows: list[list[float]] = []
        slot_item_idxs: list[int] = []

        for idx, (row, mhc_class) in enumerate(items):
            context = row.context
            pep = row.peptide
            pep_len = len(pep)
            for side, flank in (("N", context.source_n), ("C", context.source_c)):
                if not flank:
                    continue
                if side == "N":
                    left_off = _intern(flank)
                    left_len = len(flank)
                    right_off = _intern(pep)
                    right_len = pep_len
                else:
                    left_off = _intern(pep)
                    left_len = pep_len
                    right_off = _intern(flank)
                    right_len = len(flank)
                l_take = min(r, left_len)
                l_pad = r - l_take
                r_take = min(r, right_len)
                r_pad = r - r_take
                if l_pad:
                    gather_idxs.extend([0] * l_pad)
                if l_take:
                    l_start = left_off + (left_len - l_take)
                    gather_idxs.extend(range(l_start, l_start + l_take))
                if r_take:
                    gather_idxs.extend(range(right_off, right_off + r_take))
                if r_pad:
                    gather_idxs.extend([0] * r_pad)
                present = [0.0] * l_pad + [1.0] * (l_take + r_take) + [0.0] * r_pad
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
                slot_item_idxs.append(idx)

        if not slot_item_idxs:
            return ref.new_zeros((n_items,))
        flat_buf = torch.cat(buf_parts, dim=0)
        m_cnt = len(slot_item_idxs)
        idx_t = torch.tensor(gather_idxs, dtype=torch.long, device=dev)
        ordered_mat = flat_buf.index_select(0, idx_t).view(m_cnt, 2 * r * d)
        parts = [ordered_mat, ref.new_tensor(flag_rows)]
        slot_idx_t = torch.tensor(slot_item_idxs, dtype=torch.long, device=dev)
        if self.state_width:
            if apc_states is None:
                raise ValueError("junction correction requires the declared shared APC state")
            parts.append(apc_states.index_select(0, slot_idx_t))
        feats = torch.cat(parts, dim=-1)
        scores = self.readout(self.activation(self.input(feats))).squeeze(-1)
        return scores.new_zeros((n_items,)).index_add(0, slot_idx_t, scores)
