"""Shared Class-I/II processing, overhang geometry, and signed APC perturbation module.

Unifies antigen processing and presentation across MHC Class I and Class II via:
1. Always-active interior/exterior cut-aligned N- and C-boundary windows plus a
   continuous/RBF peptide-length basis (preserving interior P1/P2/P-omega motifs
   even when exterior flanking sequences are absent).
2. Per-register N/C peptide-flanking-region (PFR) overhang geometry for Class-II
   register pooling alongside Class-I full-length candidates.
3. Signed host gene perturbation axes (KO < KD < WT < KO+rescue < OE/transduction/
   transfection) and signed cytokine exposure axes with:
   - strict separation of pan-APM factors from HLA-A/B/C heavy-chain locus gates,
   - sequence-routed simplex HLA locus compatibility (preventing cross-locus KO bleed),
   - zero-mean multiplicative FiLM modulation + calibrated bounded yield gates,
   - direct detached-pMHC x APC candidate selectivity and chaperone editing.

Intrinsic pMHC binding endpoints never invoke this module and remain strictly
invariant to cellular/APC context and flanking sequence context.
"""

from __future__ import annotations

import math
from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as F

from ..data.modular import SOURCE_LOCALIZATIONS
from ..data.modular_context import (
    HLA_LOCUS_GENES,
    PERTURBATION_KINDS,
    canonical_perturbation_gene,
    is_supported_gene_perturbation,
    parse_gene_perturbation,
    supported_perturbation_genes,
)
from .apc_state import factor_classes
from .imgt_groove import CONTINUOUS_LENGTH_FEAT_DIM, continuous_length_features

__all__ = [
    "HLA_LOCUS_GENES",
    "PERTURBATION_KINDS",
    "SharedProcessingModule",
    "build_shared_apc_columns",
    "canonical_perturbation_gene",
    "is_supported_gene_perturbation",
    "nonneg_bounded",
    "parse_gene_perturbation",
    "supported_perturbation_genes",
]

_HYDROPHOBIC = frozenset("LIVMFYW")
_BASIC = frozenset("KR")
_ACIDIC = frozenset("DE")
_LENGTH_RBF_BASIS = (
    (8.0, 1.2),
    (9.0, 1.0),
    (10.0, 1.2),
    (11.5, 1.5),
    (14.0, 2.0),
    (17.0, 2.5),
    (21.0, 3.5),
)


def nonneg_bounded(theta: torch.Tensor, cap: float = 1.0) -> torch.Tensor:
    """Zero at theta<=0, strictly in [0, cap) forward, full straight-through gradient."""
    raw = F.softplus(theta) - math.log(2.0)
    pos = raw.clamp_min(0.0)
    ste = pos + (raw - pos) - (raw - pos).detach()
    return cap * torch.tanh(ste)


def build_shared_apc_columns(config) -> tuple[tuple[str, str, str, tuple[str, ...]], ...]:
    """Ordered signed APC columns `(feature_name, family, target, classes)`."""
    columns = []
    for gene in supported_perturbation_genes(config.interventions):
        columns.append((f"shared_apc:gene:{gene}:signed", "gene", gene, factor_classes(gene)))
    for cytokine in config.cytokines:
        columns.append(
            (f"shared_apc:cytokine:{cytokine}:signed", "cytokine", cytokine, ("I", "II"))
        )
    return tuple(columns)


def resolve_composable_pathway_gates(context) -> tuple[float, float, float, float, float]:
    """Resolve `(cleavage_gate, tap_gate, length_gate, plc_gate, tapbpr_level)` from Context.

    Unifies cellular presentation, Morozov-style partial-processing TAPBPR loading,
    and exogenous/cell-free peptide loading using `Context.processing_pathways`
    (with `Context.pathway_overrides` taking precedence):
      - `cytosolic_proteasome`: gates boundary/junction cleavage (`scale` in evidence allowed)
      - `tap_transport`: gates ER transport/TAP pathway
      - `erap_trimming`: gates ERAP length narrowing (absent -> intrinsic broad length)
      - `plc_tapasin`: gates peptide loading complex / tapasin
      - `tapbpr`: activates TAPBPR kinetic proofreading (`1.0` when `present`)
    When `processing_pathways` & `pathway_overrides` are both empty:
      - `delivery in ("peptide", "preformed_pmhc")` -> `(0.0, 0.0, 0.0, 0.0, 0.0)`
      - otherwise (standard cellular) -> `(1.0, 1.0, 1.0, 1.0, 0.0)` (exact WT invariance).
    """
    pws = getattr(context, "processing_pathways", None) or {}
    ov = getattr(context, "pathway_overrides", None) or {}
    merged = {**pws, **ov} if (pws or ov) else {}
    is_exo = getattr(context, "delivery", "unknown") in ("peptide", "preformed_pmhc")
    if not merged:
        if is_exo:
            return (0.0, 0.0, 0.0, 0.0, 0.0)
        return (1.0, 1.0, 1.0, 1.0, 0.0)

    def _gate(name: str, default: float) -> float:
        a = merged.get(name)
        if a is None or a.state == "unknown":
            return default
        if a.state == "absent":
            return 0.0
        ev_scale = (a.evidence or {}).get("scale")
        if isinstance(ev_scale, (int, float)) and not isinstance(ev_scale, bool):
            return max(0.0, min(1.0, float(ev_scale)))
        return 1.0

    default_cell = 0.0 if is_exo else 1.0
    cleavage_g = _gate("cytosolic_proteasome", default_cell)
    tap_g = _gate("tap_transport", default_cell)
    length_g = _gate("erap_trimming", default_cell)
    plc_g = _gate("plc_tapasin", default_cell)
    tapbpr_a = merged.get("tapbpr")
    if tapbpr_a is not None and tapbpr_a.state == "present":
        ev_s = (tapbpr_a.evidence or {}).get("scale")
        tapbpr_lvl = (
            max(0.0, min(2.0, float(ev_s)))
            if isinstance(ev_s, (int, float)) and not isinstance(ev_s, bool)
            else 1.0
        )
    else:
        tapbpr_lvl = 0.0
    return (cleavage_g, tap_g, length_g, plc_g, tapbpr_lvl)


class SharedProcessingModule(nn.Module):
    """Unified Class-I/II boundary/length supply, register overhang, and signed APC module."""

    apc_mask_i: torch.Tensor
    apc_mask_ii: torch.Tensor
    pan_yield_caps: torch.Tensor

    radius = 6
    pfr_window = 2
    apc_dim = 32
    reg_dim = 64
    edit_dim = 16

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.v2 = bool(getattr(config, "shared_processing_v2", False))
        self.expressive_asinh = bool(getattr(config, "apc_expressive_asinh", False))
        self.adaln_swiglu = bool(getattr(config, "apc_adaln_swiglu", False))
        self.continuous_length_encoder = bool(getattr(config, "continuous_length_encoder", False))
        self.composable_pathways = bool(getattr(config, "composable_processing_pathways", False))
        self.source_context_abundance = bool(getattr(config, "source_context_abundance", False))
        self.state_width = config.state_bottleneck if config.state_mode == "harmonized" else 0
        all_columns = build_shared_apc_columns(config)
        self.pan_columns = tuple(
            col for col in all_columns if not (col[1] == "gene" and col[2] in HLA_LOCUS_GENES)
        )
        self.hla_columns = tuple(
            col for col in all_columns if col[1] == "gene" and col[2] in HLA_LOCUS_GENES
        )
        # Exposed APC encoder columns (pan-APM & cytokines; HLA locus gates route separately)
        self.apc_columns = self.pan_columns

        # Boundary: 6 interior + 6 exterior residue vectors + 6 exterior masks + 14 cut flags
        self.boundary_width = 2 * self.radius * self.d_model + self.radius + 14
        self.length_width = len(_LENGTH_RBF_BASIS) + 5
        self.register_width = 2 * self.d_model + 8

        self.boundary_input = nn.Linear(self.boundary_width, self.d_model)
        self.length_input = nn.Linear(self.length_width, self.d_model)
        if self.continuous_length_encoder:
            # Zero-init continuous Fourier/log-length residual (exact 0.0 step-0 shift;
            # removes the 21-mer RBF ceiling for unconstrained 5..50+mer ERAP/length curves).
            self.length_cont_mlp = nn.Sequential(
                nn.Linear(CONTINUOUS_LENGTH_FEAT_DIM + 2, 64),
                nn.GELU(),
                nn.Linear(64, self.d_model),
            )
            length_cont_out = cast(nn.Linear, self.length_cont_mlp[-1])
            nn.init.zeros_(length_cont_out.weight)
            nn.init.zeros_(length_cont_out.bias)
        if self.v2:
            half_d = self.d_model // 2
            self.junction_conv3 = nn.Conv1d(self.d_model, half_d, kernel_size=3, padding=1)
            self.junction_conv5 = nn.Conv1d(
                self.d_model, self.d_model - half_d, kernel_size=5, padding=2
            )
            self.junction_conv_proj = nn.Linear(2 * self.d_model, self.d_model)
            self.boundary_mlp = nn.Sequential(
                nn.Linear(self.d_model, self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, self.d_model),
            )
        self.supply_norm = nn.LayerNorm(self.d_model, elementwise_affine=False)
        self.supply_readout = nn.Linear(self.d_model, 1, bias=False)
        nn.init.zeros_(self.supply_readout.weight)

        self.register_input = nn.Linear(self.register_width, self.reg_dim)
        self.register_norm = nn.LayerNorm(self.reg_dim, elementwise_affine=False)
        self.register_readout = nn.Linear(self.reg_dim, 1, bias=False)
        nn.init.zeros_(self.register_readout.weight)
        self.logit_temp = nn.Parameter(torch.zeros(2))

        if self.state_width:
            self.state_film = nn.Linear(self.state_width, self.d_model, bias=False)

        if self.pan_columns:
            for cls, key in (("I", "apc_mask_i"), ("II", "apc_mask_ii")):
                self.register_buffer(
                    key, torch.tensor([float(cls in col[3]) for col in self.pan_columns])
                )
            self.apc_encoder = nn.Linear(len(self.pan_columns), self.apc_dim, bias=False)
            self.apc_film = nn.Linear(self.apc_dim, self.d_model, bias=False)
            self.register_apc_film = nn.Linear(self.apc_dim, self.reg_dim, bias=False)

            self.yield_theta = nn.Parameter(torch.zeros(len(self.pan_columns)))
            pan_caps = []
            for _, family, name, _ in self.pan_columns:
                if family == "gene" and name in {"B2M", "CIITA"}:
                    pan_caps.append(0.80)
                elif family == "cytokine" or name in {"TAP1", "TAP2", "TAPBP", "HLA-DM"}:
                    pan_caps.append(0.65)
                else:
                    pan_caps.append(0.65)
            self.register_buffer("pan_yield_caps", torch.tensor(pan_caps))

            self.pmhc_proj = nn.Linear(self.d_model, self.apc_dim, bias=False)
            self.pmhc_apc_proj = nn.Linear(self.apc_dim, self.apc_dim, bias=False)
            nn.init.zeros_(self.pmhc_apc_proj.weight)
            if self.adaln_swiglu:
                # DiT AdaLN-Zero + LLaMA-3 SwiGLU peptide-MHC x APC conditioning:
                # RMSNorm(h) -> SiLU(W_gate(h_norm)) * W_up(apc_vec) -> W_down scaled by
                # zero-init residual gate alpha (exact 0 at WT or step 0, zero saturation).
                self.pmhc_swiglu_gate = nn.Linear(self.d_model, self.apc_dim, bias=False)
                self.pmhc_swiglu_up = nn.Linear(self.apc_dim, self.apc_dim, bias=False)
                self.pmhc_swiglu_down = nn.Linear(self.apc_dim, 1, bias=False)
                self.pmhc_adaln_alpha = nn.Parameter(torch.zeros(()))

            self.groove_proj = nn.Linear(2 * self.d_model, self.apc_dim, bias=False)
            self.groove_apc_proj = nn.Linear(self.apc_dim, self.apc_dim, bias=False)
            nn.init.zeros_(self.groove_apc_proj.weight)

            self.edit_groove = nn.Linear(2 * self.d_model, self.edit_dim, bias=False)
            self.edit_apc = nn.Linear(self.apc_dim, self.edit_dim, bias=False)
            nn.init.zeros_(self.edit_apc.weight)

        if self.composable_pathways:
            # Zero-init allele-specific TAPBPR kinetic proofreading head (exact 0 at step 0
            # or whenever pathway `tapbpr` is not explicitly asserted `present`).
            self.tapbpr_edit_groove = nn.Linear(2 * self.d_model, 1, bias=True)
            nn.init.zeros_(self.tapbpr_edit_groove.weight)
            nn.init.zeros_(self.tapbpr_edit_groove.bias)

        if self.source_context_abundance:
            # Zero-init missing-masked optional source protein expression & subcellular
            # localization heads (identically 0.0 when source_expression/localization are None).
            self.source_expr_mlp = nn.Sequential(
                nn.Linear(3, 16),
                nn.GELU(),
                nn.Linear(16, 1),
            )
            source_expr_out = cast(nn.Linear, self.source_expr_mlp[-1])
            nn.init.zeros_(source_expr_out.weight)
            nn.init.zeros_(source_expr_out.bias)
            self.source_loc_table = nn.Parameter(torch.zeros(len(SOURCE_LOCALIZATIONS), 2))
            self.source_loc_tap_escape = nn.Parameter(torch.zeros(len(SOURCE_LOCALIZATIONS)))

        if self.hla_columns:
            self.hla_locus_router = nn.Linear(2 * self.d_model, len(self.hla_columns), bias=True)
            nn.init.zeros_(self.hla_locus_router.weight)
            nn.init.zeros_(self.hla_locus_router.bias)
            self.hla_locus_gain = nn.Parameter(torch.zeros(len(self.hla_columns)))

    def boundary_feature_names(self) -> list[str]:
        interior = [
            f"shared_boundary:interior:{pos}:rep:{i}"
            for pos in range(self.radius)
            for i in range(self.d_model)
        ]
        exterior = [
            f"shared_boundary:exterior:{pos}:rep:{i}"
            for pos in range(self.radius)
            for i in range(self.d_model)
        ]
        ext_present = [f"shared_boundary:exterior:{pos}:present" for pos in range(self.radius)]
        flags = [
            "shared_boundary:term_hydrophobic",
            "shared_boundary:term_basic",
            "shared_boundary:term_acidic",
            "shared_boundary:term_proline",
            "shared_boundary:penult_proline",
            "shared_boundary:penult_acidic",
            "shared_boundary:penult_hydrophobic",
            "shared_boundary:flank_known",
            "shared_boundary:side_N",
            "shared_boundary:side_C",
            "shared_boundary:protein_terminus_value",
            "shared_boundary:protein_terminus_known",
            "shared_boundary:class_I",
            "shared_boundary:class_II",
        ]
        return interior + exterior + ext_present + flags

    def length_feature_names(self) -> list[str]:
        return [
            "shared_length:log_ratio_9",
            "shared_length:centered_12",
            "shared_length:inv_ratio_9",
            *[f"shared_length:rbf_{int(center * 10)}" for center, _ in _LENGTH_RBF_BASIS],
            "shared_length:class_I",
            "shared_length:class_II",
        ]

    def register_feature_names(self) -> list[str]:
        return (
            [f"shared_register:left_pfr:rep:{i}" for i in range(self.d_model)]
            + [f"shared_register:right_pfr:rep:{i}" for i in range(self.d_model)]
            + [
                "shared_register:log1p_left_len",
                "shared_register:log1p_right_len",
                "shared_register:min_overhang",
                "shared_register:abs_overhang_diff",
                "shared_register:left_pfr_proline",
                "shared_register:right_pfr_proline",
                "shared_register:class_I",
                "shared_register:class_II",
            ]
        )

    def apc_feature_names(self) -> list[str]:
        return [col[0] for col in self.pan_columns]

    def _effective_interventions(self, cell) -> dict[str, str]:
        merged: dict[str, str] = {}
        for source in (
            cell.interventions,
            cell.supplied_interventions,
            cell.intervention_overrides,
        ):
            for key, assertion in source.items():
                merged[key] = assertion.state
        return merged

    def _encode_apc_values(
        self, cell, columns: tuple[tuple[str, str, str, tuple[str, ...]], ...]
    ) -> list[float]:
        if not columns:
            return []
        claims = self._effective_interventions(cell)
        by_gene: dict[str, list[tuple[str, str]]] = {}
        for key, state in claims.items():
            parsed = parse_gene_perturbation(key)
            if parsed is not None:
                by_gene.setdefault(parsed[1], []).append((parsed[0], state))

        values: list[float] = []
        for _, family, name, _ in columns:
            if family == "gene":
                loss = 0.0
                gain = 0.0
                for kind, state in by_gene.get(name, ()):
                    if state != "present":
                        continue
                    if kind == "knockout":
                        loss = min(loss, -1.0)
                    elif kind in ("knockdown", "inhibitor"):
                        loss = min(loss, -0.5) if loss < 0 else -0.5
                    elif kind in ("overexpression", "transduction", "transfection"):
                        gain = max(gain, 1.0)
                if loss < 0.0 and gain > 0.0:
                    # Endogenous KO + exogenous rescue/transduction restores active expression
                    values.append(0.6)
                elif loss < 0.0:
                    values.append(loss)
                else:
                    values.append(gain)
            else:
                exposure = cell.cytokines[name]
                if exposure.state == "present":
                    values.append(1.0 + 0.1 * math.log1p(exposure.dose or 0.0))
                elif exposure.state == "absent":
                    values.append(-0.35)
                else:
                    values.append(0.0)
        return values

    def _encode_apc_columns(
        self, cell, columns: tuple[tuple[str, str, str, tuple[str, ...]], ...]
    ) -> torch.Tensor:
        if not columns:
            return self.supply_readout.weight.new_zeros(0)
        return self.supply_readout.weight.new_tensor(self._encode_apc_values(cell, columns))

    def apc_features(self, cell) -> torch.Tensor:
        return self._encode_apc_columns(cell, self.pan_columns)

    def _length_features(self, pep_len: int, mhc_class: str, ref: torch.Tensor) -> torch.Tensor:
        vals = [
            math.log(pep_len / 9.0),
            (pep_len - 12.0) / 8.0,
            9.0 / pep_len,
            *[
                math.exp(-0.5 * ((pep_len - center) / sigma) ** 2)
                for center, sigma in _LENGTH_RBF_BASIS
            ],
            float(mhc_class == "I"),
            float(mhc_class == "II"),
        ]
        return ref.new_tensor(vals)

    def _boundary_features(
        self, row, token_states: dict[str, torch.Tensor], mhc_class: str, side: str
    ) -> torch.Tensor:
        pep = row.peptide
        pep_states = token_states[pep]
        context = row.context
        flank = context.source_n if side == "N" else context.source_c

        if side == "N":
            interior = pep_states[: self.radius]
            term_aa = pep[0]
            penult_aa = pep[1] if len(pep) > 1 else pep[0]
        else:
            interior = pep_states[-self.radius :]
            term_aa = pep[-1]
            penult_aa = pep[-2] if len(pep) > 1 else pep[-1]
        if len(interior) < self.radius:
            interior = torch.cat(
                [interior, pep_states.new_zeros((self.radius - len(interior), self.d_model))], 0
            )

        if flank:
            f_states = token_states[flank]
            ext_raw = f_states[-self.radius :] if side == "N" else f_states[: self.radius]
            pad_len = self.radius - len(ext_raw)
            if side == "N":
                exterior = torch.cat([pep_states.new_zeros((pad_len, self.d_model)), ext_raw], 0)
                ext_present = [0.0] * pad_len + [1.0] * len(ext_raw)
            else:
                exterior = torch.cat([ext_raw, pep_states.new_zeros((pad_len, self.d_model))], 0)
                ext_present = [1.0] * len(ext_raw) + [0.0] * pad_len
        else:
            exterior = pep_states.new_zeros((self.radius, self.d_model))
            ext_present = [0.0] * self.radius

        terminus = context.n_terminus if side == "N" else context.c_terminus
        flags = pep_states.new_tensor(
            [
                *ext_present,
                float(term_aa in _HYDROPHOBIC),
                float(term_aa in _BASIC),
                float(term_aa in _ACIDIC),
                float(term_aa == "P"),
                float(penult_aa == "P"),
                float(penult_aa in _ACIDIC),
                float(penult_aa in _HYDROPHOBIC),
                float(flank is not None),
                float(side == "N"),
                float(side == "C"),
                float(terminus or False),
                float(terminus is not None),
                float(mhc_class == "I"),
                float(mhc_class == "II"),
            ]
        )
        return torch.cat([interior.flatten(), exterior.flatten(), flags])

    def _register_features(
        self,
        peptide: str,
        pep_states: torch.Tensor,
        register_candidates: list[tuple[int, str, list[float]]],
        mhc_class: str,
    ) -> torch.Tensor:
        pep_len = len(peptide)
        rows = []
        zero_vec = pep_states.new_zeros(self.d_model)
        for start, core, _ in register_candidates:
            end = start + len(core)
            left_len = start
            right_len = pep_len - end
            left_pfr = (
                pep_states[max(0, start - self.pfr_window) : start].mean(0)
                if left_len > 0
                else zero_vec
            )
            right_pfr = (
                pep_states[end : min(pep_len, end + self.pfr_window)].mean(0)
                if right_len > 0
                else zero_vec
            )
            left_seq = peptide[max(0, start - self.pfr_window) : start]
            right_seq = peptide[end : min(pep_len, end + self.pfr_window)]
            scalars = pep_states.new_tensor(
                [
                    math.log1p(left_len),
                    math.log1p(right_len),
                    min(left_len, right_len) / 6.0,
                    abs(left_len - right_len) / 8.0,
                    float("P" in left_seq),
                    float("P" in right_seq),
                    float(mhc_class == "I"),
                    float(mhc_class == "II"),
                ]
            )
            rows.append(torch.cat([left_pfr, right_pfr, scalars]))
        return torch.stack(rows)

    def _junction_sequence(
        self, row, token_states: dict[str, torch.Tensor], side: str
    ) -> torch.Tensor:
        """Contiguous `[2*radius, d_model]` sequence crossing the cleavage cut."""
        pep = row.peptide
        pep_states = token_states[pep]
        flank = row.context.source_n if side == "N" else row.context.source_c
        interior = pep_states[: self.radius] if side == "N" else pep_states[-self.radius :]
        if len(interior) < self.radius:
            pad = pep_states.new_zeros((self.radius - len(interior), self.d_model))
            interior = (
                torch.cat([interior, pad], 0) if side == "N" else torch.cat([pad, interior], 0)
            )
        if flank:
            f_states = token_states[flank]
            ext_raw = f_states[-self.radius :] if side == "N" else f_states[: self.radius]
            pad_len = self.radius - len(ext_raw)
            pad = pep_states.new_zeros((pad_len, self.d_model))
            exterior = torch.cat([pad, ext_raw], 0) if side == "N" else torch.cat([ext_raw, pad], 0)
        else:
            exterior = pep_states.new_zeros((self.radius, self.d_model))
        return (
            torch.cat([exterior, interior], 0)
            if side == "N"
            else torch.cat([interior, exterior], 0)
        )

    def _base_supply_hidden(
        self, row, token_states: dict[str, torch.Tensor], mhc_class: str
    ) -> torch.Tensor:
        pep_states = token_states[row.peptide]
        feat_n = self._boundary_features(row, token_states, mhc_class, "N")
        feat_c = self._boundary_features(row, token_states, mhc_class, "C")
        feat_len = self._length_features(len(row.peptide), mhc_class, pep_states)

        # Stack N and C through boundary_input in one call so feature_inputs sees both sides
        b_hidden = self.boundary_input(torch.stack([feat_n, feat_c])).sum(0)
        l_hidden = self.length_input(feat_len)
        if self.continuous_length_encoder:
            c_len = continuous_length_features(pep_states.new_tensor(float(len(row.peptide)))).to(
                dtype=l_hidden.dtype
            )
            c_oh = pep_states.new_tensor([float(mhc_class == "I"), float(mhc_class == "II")]).to(
                dtype=l_hidden.dtype
            )
            l_hidden = l_hidden + self.length_cont_mlp(torch.cat([c_len, c_oh], dim=-1))
        cleav_g = 1.0
        len_g = 1.0
        if self.composable_pathways:
            cleav_g, _tap_g, len_g, _plc_g, _tb_lvl = resolve_composable_pathway_gates(row.context)
            if cleav_g != 1.0:
                b_hidden = b_hidden * cleav_g
            if len_g != 1.0:
                l_hidden = l_hidden * len_g
        if self.v2:
            j_seq = torch.stack(
                [
                    self._junction_sequence(row, token_states, "N"),
                    self._junction_sequence(row, token_states, "C"),
                ]
            ).transpose(1, 2)  # [2, d_model, 2*radius]
            conv_feat = torch.cat(
                [F.gelu(self.junction_conv3(j_seq)), F.gelu(self.junction_conv5(j_seq))], dim=1
            )
            cut_pool = conv_feat[:, :, self.radius - 2 : self.radius + 2].mean(-1)
            all_pool = conv_feat.mean(-1)
            conv_hidden = self.junction_conv_proj(torch.cat([cut_pool, all_pool], dim=-1)).sum(0)
            if self.composable_pathways and cleav_g != 1.0:
                conv_hidden = conv_hidden * cleav_g
            base_in = F.gelu(b_hidden + l_hidden + conv_hidden)
            return self.supply_norm(base_in + self.boundary_mlp(base_in))
        return self.supply_norm(F.gelu(b_hidden + l_hidden))

    def supply_core_only(
        self, row, token_states: dict[str, torch.Tensor], mhc_class: str
    ) -> torch.Tensor:
        """Pure peptide+flank processing supply (zero MHC/APC dependency)."""
        base_hidden = self._base_supply_hidden(row, token_states, mhc_class)
        supply_cap = 2.25 if self.v2 else 1.35
        raw_s = self.supply_readout(base_hidden).squeeze(-1)
        return (
            supply_cap * torch.asinh(raw_s)
            if self.expressive_asinh
            else supply_cap * torch.tanh(raw_s)
        )

    def compute_allele_invariant(
        self,
        row,
        token_states: dict[str, torch.Tensor],
        register_candidates: list[tuple[int, str, list[float]]],
        mhc_class: str,
        cell,
        apc_state: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Compute all MHC-allele-independent supply and register-overhang terms once per row."""
        pep_states = token_states[row.peptide]
        base_hidden = self._base_supply_hidden(row, token_states, mhc_class)

        gamma = pep_states.new_zeros(self.d_model)
        if self.state_width and apc_state is not None:
            gamma = gamma + (
                0.60 * torch.asinh(self.state_film(apc_state))
                if self.expressive_asinh
                else 0.35 * torch.tanh(self.state_film(apc_state))
            )

        yield_shift = pep_states.new_zeros(())
        apc_vec = None
        masked_pan = None
        if self.pan_columns:
            raw_pan = self.apc_features(cell)
            mask = self.apc_mask_i if mhc_class == "I" else self.apc_mask_ii
            masked_pan = raw_pan * mask
            apc_vec = (
                torch.asinh(self.apc_encoder(masked_pan))
                if self.expressive_asinh
                else torch.tanh(self.apc_encoder(masked_pan))
            )
            gamma = gamma + (
                0.50 * torch.asinh(self.apc_film(apc_vec))
                if self.expressive_asinh
                else 0.15 * torch.tanh(self.apc_film(apc_vec))
            )
            pan_weights = nonneg_bounded(self.yield_theta, cap=1.0) * self.pan_yield_caps
            yield_shift = (pan_weights * masked_pan).sum()

        supply_cap = 2.25 if self.v2 else 1.35
        supply_raw = self.supply_readout((1.0 + gamma) * base_hidden).squeeze(-1)
        supply_core = (
            supply_cap * torch.asinh(supply_raw)
            if self.expressive_asinh
            else supply_cap * torch.tanh(supply_raw)
        )
        source_shift = (
            self._source_context_shift(row.context, mhc_class, pep_states)
            if self.source_context_abundance
            else pep_states.new_zeros(())
        )
        supply_shift = supply_core + yield_shift + source_shift

        reg_feats = self._register_features(row.peptide, pep_states, register_candidates, mhc_class)
        reg_hidden = self.register_norm(F.gelu(self.register_input(reg_feats)))
        if apc_vec is not None:
            reg_hidden = (
                1.0
                + (
                    0.60 * torch.asinh(self.register_apc_film(apc_vec))
                    if self.expressive_asinh
                    else 0.30 * torch.tanh(self.register_apc_film(apc_vec))
                )
            ) * reg_hidden
        reg_raw = self.register_readout(reg_hidden).squeeze(-1)
        reg_scores = (
            1.25 * torch.asinh(reg_raw) if self.expressive_asinh else 0.65 * torch.tanh(reg_raw)
        )

        raw_hla = (
            self._encode_apc_columns(cell, self.hla_columns)
            if (self.hla_columns and mhc_class == "I")
            else None
        )
        pmhc_apc_vec = self.pmhc_apc_proj(apc_vec) if apc_vec is not None else None
        groove_apc_vec = self.groove_apc_proj(apc_vec) if apc_vec is not None else None
        edit_apc_vec = self.edit_apc(apc_vec) if apc_vec is not None else None
        tapbpr_lvl = (
            resolve_composable_pathway_gates(row.context)[4] if self.composable_pathways else 0.0
        )
        return {
            "supply_core": supply_core,
            "yield_shift": yield_shift,
            "supply_shift": supply_shift,
            "apc_vec": apc_vec,
            "pmhc_apc_vec": pmhc_apc_vec,
            "groove_apc_vec": groove_apc_vec,
            "edit_apc_vec": edit_apc_vec,
            "masked_pan": masked_pan,
            "reg_scores": reg_scores,
            "raw_hla": raw_hla,
            "tapbpr_level": tapbpr_lvl,
            "zero": pep_states.new_zeros(()),
        }

    def compute_allele_invariant_batch(
        self,
        items: list[tuple[Any, list[tuple[int, str, list[float]]], str, Any, torch.Tensor | None]],
        token_states: dict[str, torch.Tensor],
        *,
        apc_states_mat: torch.Tensor | None = None,
        return_flat: bool = False,
    ) -> list[dict[str, Any]] | dict[str, Any]:
        """Batched equivalent of ``compute_allele_invariant`` across multiple rows.

        Collapses per-row boundary/length/conv/APC/register MLPs and hundreds of per-register
        `new_tensor` CPU->GPU transfers into single batched tensor operations.
        """
        if not items:
            return {} if return_flat else []
        bsz = len(items)
        bucket_states: Any = getattr(token_states, "bucket_states", None)
        ref: torch.Tensor = (
            bucket_states[0] if bucket_states is not None else next(iter(token_states.values()))
        )
        dev, dtype = ref.device, ref.dtype
        zero_scalar = ref.new_zeros(())
        r = self.radius

        # 1. Flat token buffer gather for ALL N & C boundary + v2 junction features!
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
                st = token_states[seq]
                seq_off[seq] = off
                buf_parts.append(st)
                buf_len += st.size(0)
            return off, len(seq)

        b_gather_idxs: list[int] = []
        j_gather_idxs: list[int] = []
        b_flag_rows: list[list[float]] = []
        len_rows: list[list[float]] = []

        for row, _rc, mhc_class, _cell, _apc_s in items:
            pep = row.peptide
            pep_len = len(pep)
            p_off, _ = _reg(pep)
            context = row.context
            len_rows.append(
                [
                    math.log(pep_len / 9.0),
                    (pep_len - 12.0) / 8.0,
                    9.0 / pep_len,
                    *[
                        math.exp(-0.5 * ((pep_len - center) / sigma) ** 2)
                        for center, sigma in _LENGTH_RBF_BASIS
                    ],
                    float(mhc_class == "I"),
                    float(mhc_class == "II"),
                ]
            )
            int_take = min(r, pep_len)
            int_pad = r - int_take
            for side in ("N", "C"):
                flank = context.source_n if side == "N" else context.source_c
                if side == "N":
                    int_b = list(range(p_off, p_off + int_take)) + [0] * int_pad
                    int_j = int_b
                    term_aa = pep[0]
                    penult_aa = pep[1] if pep_len > 1 else pep[0]
                else:
                    c_start = p_off + pep_len - int_take
                    int_raw = list(range(c_start, c_start + int_take))
                    int_b = int_raw + [0] * int_pad
                    int_j = ([0] * int_pad + int_raw) if int_pad else int_raw
                    term_aa = pep[-1]
                    penult_aa = pep[-2] if pep_len > 1 else pep[-1]
                if flank:
                    f_off, f_len = _reg(flank)
                    ext_take = min(r, f_len)
                    pad_len = r - ext_take
                    if side == "N":
                        ext_idx = [0] * pad_len + list(
                            range(f_off + f_len - ext_take, f_off + f_len)
                        )
                        ext_present = [0.0] * pad_len + [1.0] * ext_take
                    else:
                        ext_idx = list(range(f_off, f_off + ext_take)) + [0] * pad_len
                        ext_present = [1.0] * ext_take + [0.0] * pad_len
                else:
                    ext_idx = [0] * r
                    ext_present = [0.0] * r
                terminus = context.n_terminus if side == "N" else context.c_terminus
                b_gather_idxs.extend(int_b)
                b_gather_idxs.extend(ext_idx)
                b_flag_rows.append(
                    [
                        *ext_present,
                        float(term_aa in _HYDROPHOBIC),
                        float(term_aa in _BASIC),
                        float(term_aa in _ACIDIC),
                        float(term_aa == "P"),
                        float(penult_aa == "P"),
                        float(penult_aa in _ACIDIC),
                        float(penult_aa in _HYDROPHOBIC),
                        float(flank is not None),
                        float(side == "N"),
                        float(side == "C"),
                        float(terminus or False),
                        float(terminus is not None),
                        float(mhc_class == "I"),
                        float(mhc_class == "II"),
                    ]
                )
                if self.v2:
                    if side == "N":
                        j_gather_idxs.extend(ext_idx)
                        j_gather_idxs.extend(int_j)
                    else:
                        j_gather_idxs.extend(int_j)
                        j_gather_idxs.extend(ext_idx)

        flat_buf = torch.cat(buf_parts, dim=0)
        b_idx_t = torch.tensor(b_gather_idxs, dtype=torch.long, device=dev)
        b_int_ext_mat = flat_buf.index_select(0, b_idx_t).view(2 * bsz, 2 * r * self.d_model)
        b_feats = torch.cat([b_int_ext_mat, ref.new_tensor(b_flag_rows)], dim=-1)
        b_hidden = self.boundary_input(b_feats).view(bsz, 2, -1).sum(dim=1)
        l_hidden = self.length_input(ref.new_tensor(len_rows))
        if self.continuous_length_encoder:
            lens_t = torch.tensor(
                [float(len(row.peptide)) for row, *_ in items], device=dev, dtype=torch.float32
            )
            c_len = continuous_length_features(lens_t).to(dtype=l_hidden.dtype)
            c_oh = ref.new_tensor(
                [[float(mc == "I"), float(mc == "II")] for _, _, mc, _, _ in items]
            ).to(dtype=l_hidden.dtype)
            l_hidden = l_hidden + self.length_cont_mlp(torch.cat([c_len, c_oh], dim=-1))
        cleav_vec: torch.Tensor | None = None
        tapbpr_levels_list: list[float] | None = None
        if self.composable_pathways:
            pw_tuples = [resolve_composable_pathway_gates(row.context) for row, *_ in items]
            cleav_list = [p[0] for p in pw_tuples]
            len_list = [p[2] for p in pw_tuples]
            tapbpr_levels_list = [p[4] for p in pw_tuples]
            if any(g != 1.0 for g in cleav_list):
                cleav_vec = b_hidden.new_tensor(cleav_list).unsqueeze(-1)
                b_hidden = b_hidden * cleav_vec
            if any(g != 1.0 for g in len_list):
                l_hidden = l_hidden * l_hidden.new_tensor(len_list).unsqueeze(-1)
        if self.v2:
            j_idx_t = torch.tensor(j_gather_idxs, dtype=torch.long, device=dev)
            j_seq = (
                flat_buf.index_select(0, j_idx_t).view(2 * bsz, 2 * r, self.d_model).transpose(1, 2)
            )
            conv_feat = torch.cat(
                [F.gelu(self.junction_conv3(j_seq)), F.gelu(self.junction_conv5(j_seq))], dim=1
            )
            cut_pool = conv_feat[:, :, self.radius - 2 : self.radius + 2].mean(-1)
            all_pool = conv_feat.mean(-1)
            conv_hidden = (
                self.junction_conv_proj(torch.cat([cut_pool, all_pool], dim=-1))
                .view(bsz, 2, -1)
                .sum(dim=1)
            )
            if cleav_vec is not None:
                conv_hidden = conv_hidden * cleav_vec
            base_in = F.gelu(b_hidden + l_hidden + conv_hidden)
            base_hidden = self.supply_norm(base_in + self.boundary_mlp(base_in))
        else:
            base_hidden = self.supply_norm(F.gelu(b_hidden + l_hidden))

        # 2. Batched APC state FiLM + pan-APC yield & projections
        gamma = base_hidden.new_zeros((bsz, self.d_model))
        if self.state_width:
            if apc_states_mat is not None:
                gamma = gamma + (
                    0.60 * torch.asinh(self.state_film(apc_states_mat))
                    if self.expressive_asinh
                    else 0.35 * torch.tanh(self.state_film(apc_states_mat))
                )
            else:
                state_pairs = [(i, it[4]) for i, it in enumerate(items) if it[4] is not None]
                if state_pairs:
                    has_state_idx = [i for i, _ in state_pairs]
                    st_stack = torch.stack([st for _, st in state_pairs], dim=0)
                    st_film = (
                        0.60 * torch.asinh(self.state_film(st_stack))
                        if self.expressive_asinh
                        else 0.35 * torch.tanh(self.state_film(st_stack))
                    )
                    if len(has_state_idx) == bsz:
                        gamma = gamma + st_film
                    else:
                        idx_t = torch.tensor(has_state_idx, dtype=torch.long, device=gamma.device)
                        gamma = gamma.index_add(0, idx_t, st_film.to(dtype=gamma.dtype))

        yield_shifts = base_hidden.new_zeros(bsz)
        apc_vecs = None
        masked_pans = None
        pmhc_apc_vecs = None
        groove_apc_vecs = None
        edit_apc_vecs = None
        if self.pan_columns:
            pan_rows = [
                self._encode_apc_values(cell, self.pan_columns) for _, _, _, cell, _ in items
            ]
            raw_pans = self.supply_readout.weight.new_tensor(pan_rows)
            pan_masks = torch.stack(
                [self.apc_mask_i if mc == "I" else self.apc_mask_ii for _, _, mc, _, _ in items],
                dim=0,
            )
            masked_pans = raw_pans * pan_masks
            apc_vecs = (
                torch.asinh(self.apc_encoder(masked_pans))
                if self.expressive_asinh
                else torch.tanh(self.apc_encoder(masked_pans))
            )
            gamma = gamma + (
                0.50 * torch.asinh(self.apc_film(apc_vecs))
                if self.expressive_asinh
                else 0.15 * torch.tanh(self.apc_film(apc_vecs))
            )
            pan_weights = nonneg_bounded(self.yield_theta, cap=1.0) * self.pan_yield_caps
            yield_shifts = (masked_pans * pan_weights.unsqueeze(0)).sum(dim=-1)
            pmhc_apc_vecs = self.pmhc_apc_proj(apc_vecs)
            groove_apc_vecs = self.groove_apc_proj(apc_vecs)
            edit_apc_vecs = self.edit_apc(apc_vecs)

        supply_cap = 2.25 if self.v2 else 1.35
        supply_raws = self.supply_readout((1.0 + gamma) * base_hidden).squeeze(-1)
        supply_cores = (
            supply_cap * torch.asinh(supply_raws)
            if self.expressive_asinh
            else supply_cap * torch.tanh(supply_raws)
        )
        source_shifts = (
            self._source_context_shifts_batch(items, ref)
            if self.source_context_abundance
            else base_hidden.new_zeros(bsz)
        )
        supply_shifts = supply_cores + yield_shifts + source_shifts

        # 3. Batched register overhang features (1 flat token buffer across all items!)
        w = self.pfr_window
        pfr_dev = ref.device
        pfr_dtype = ref.dtype
        pep_buf_off: dict[str, int] = {}
        pep_buf_parts: list[torch.Tensor] = [
            torch.zeros((1, self.d_model), device=pfr_dev, dtype=pfr_dtype)
        ]
        buf_off = 1
        left_idxs: list[list[int]] = [[] for _ in range(w)]
        right_idxs: list[list[int]] = [[] for _ in range(w)]
        left_cnts: list[float] = []
        right_cnts: list[float] = []
        reg_scalar_rows: list[list[float]] = []
        reg_spans: list[tuple[int, int]] = []
        reg_item_idx: list[int] = []
        r_off = 0
        for i, (row, register_candidates, mhc_class, _cell, _apc_s) in enumerate(items):
            pep = row.peptide
            pep_len = len(pep)
            p_off = pep_buf_off.get(pep)
            if p_off is None:
                p_off = buf_off
                pep_buf_off[pep] = p_off
                pep_buf_parts.append(token_states[pep])
                buf_off += pep_len
            n_rc = len(register_candidates)
            is_i = float(mhc_class == "I")
            is_ii = float(mhc_class == "II")
            for start, core, _ in register_candidates:
                end = start + len(core)
                left_len = start
                right_len = pep_len - end
                for k_w in range(w):
                    l_pos = start - w + k_w
                    left_idxs[k_w].append(p_off + l_pos if l_pos >= 0 else 0)
                    r_pos = end + k_w
                    right_idxs[k_w].append(p_off + r_pos if r_pos < pep_len else 0)
                left_cnts.append(float(max(1, min(w, left_len))))
                right_cnts.append(float(max(1, min(w, right_len))))
                left_seq = pep[max(0, start - w) : start]
                right_seq = pep[end : min(pep_len, end + w)]
                reg_scalar_rows.append(
                    [
                        math.log1p(left_len),
                        math.log1p(right_len),
                        min(left_len, right_len) / 6.0,
                        abs(left_len - right_len) / 8.0,
                        float("P" in left_seq),
                        float("P" in right_seq),
                        is_i,
                        is_ii,
                    ]
                )
                reg_item_idx.append(i)
            reg_spans.append((r_off, r_off + n_rc))
            r_off += n_rc

        flat_pep_buf = torch.cat(pep_buf_parts, dim=0)
        # Pack all 2*w left/right index lists into ONE H2D transfer (vs 6 separate transfers!)
        lr_idx_mat = torch.tensor([*left_idxs, *right_idxs], dtype=torch.long, device=pfr_dev)
        left_sum = flat_pep_buf.index_select(0, lr_idx_mat[0])
        for k_w in range(1, w):
            left_sum = left_sum + flat_pep_buf.index_select(0, lr_idx_mat[k_w])
        right_sum = flat_pep_buf.index_select(0, lr_idx_mat[w])
        for k_w in range(1, w):
            right_sum = right_sum + flat_pep_buf.index_select(0, lr_idx_mat[w + k_w])
        cnt_mat = torch.tensor([left_cnts, right_cnts], dtype=pfr_dtype, device=pfr_dev)
        left_pfr_all = left_sum / cnt_mat[0].unsqueeze(-1)
        right_pfr_all = right_sum / cnt_mat[1].unsqueeze(-1)

        reg_feats_all = torch.cat(
            [left_pfr_all, right_pfr_all, ref.new_tensor(reg_scalar_rows)], dim=-1
        )
        reg_hidden_all = self.register_norm(F.gelu(self.register_input(reg_feats_all)))
        if apc_vecs is not None:
            reg_film_per_item = 1.0 + (
                0.60 * torch.asinh(self.register_apc_film(apc_vecs))
                if self.expressive_asinh
                else 0.30 * torch.tanh(self.register_apc_film(apc_vecs))
            )
            reg_idx_t = torch.tensor(reg_item_idx, dtype=torch.long, device=reg_hidden_all.device)
            reg_hidden_all = reg_hidden_all * reg_film_per_item.index_select(0, reg_idx_t)
        reg_raw_all = self.register_readout(reg_hidden_all).squeeze(-1)
        reg_scores_all = (
            1.25 * torch.asinh(reg_raw_all)
            if self.expressive_asinh
            else 0.65 * torch.tanh(reg_raw_all)
        )

        # 4. Optional Class I HLA columns (batched)
        raw_hlas: list[torch.Tensor | None] = [None] * bsz
        raw_hla_flat_t: torch.Tensor | None = None
        raw_hla_item_to_pos: dict[int, int] = {}
        if self.hla_columns:
            cls1_idxs = [i for i, it in enumerate(items) if it[2] == "I"]
            if cls1_idxs:
                hla_rows = [
                    self._encode_apc_values(items[i][3], self.hla_columns) for i in cls1_idxs
                ]
                raw_hla_flat_t = self.supply_readout.weight.new_tensor(hla_rows)
                for pos, i in enumerate(cls1_idxs):
                    raw_hla_item_to_pos[i] = pos
                    if not return_flat:
                        raw_hlas[i] = raw_hla_flat_t[pos]

        if return_flat:
            return {
                "supply_shifts": supply_shifts,
                "apc_vecs": apc_vecs,
                "pmhc_apc_vecs": pmhc_apc_vecs,
                "groove_apc_vecs": groove_apc_vecs,
                "edit_apc_vecs": edit_apc_vecs,
                "reg_scores_all": reg_scores_all,
                "reg_spans": reg_spans,
                "raw_hla_flat": raw_hla_flat_t,
                "raw_hla_item_to_pos": raw_hla_item_to_pos,
                "tapbpr_levels": tapbpr_levels_list,
            }

        sc_u = supply_cores.unbind(0)
        ys_u = yield_shifts.unbind(0)
        ss_u = supply_shifts.unbind(0)
        av_u = apc_vecs.unbind(0) if apc_vecs is not None else None
        pav_u = pmhc_apc_vecs.unbind(0) if pmhc_apc_vecs is not None else None
        gav_u = groove_apc_vecs.unbind(0) if groove_apc_vecs is not None else None
        eav_u = edit_apc_vecs.unbind(0) if edit_apc_vecs is not None else None
        mp_u = masked_pans.unbind(0) if masked_pans is not None else None
        reg_splits = torch.split(reg_scores_all, [e - s for s, e in reg_spans], dim=0)
        return [
            {
                "supply_core": sc_u[i],
                "yield_shift": ys_u[i],
                "supply_shift": ss_u[i],
                "apc_vec": av_u[i] if av_u is not None else None,
                "pmhc_apc_vec": pav_u[i] if pav_u is not None else None,
                "groove_apc_vec": gav_u[i] if gav_u is not None else None,
                "edit_apc_vec": eav_u[i] if eav_u is not None else None,
                "masked_pan": mp_u[i] if mp_u is not None else None,
                "reg_scores": reg_splits[i],
                "raw_hla": raw_hlas[i],
                "tapbpr_level": tapbpr_levels_list[i] if tapbpr_levels_list is not None else 0.0,
                "zero": zero_scalar,
            }
            for i in range(bsz)
        ]

    @staticmethod
    def _is_tap_deficient(context) -> bool:
        ints = getattr(context, "interventions", None) or {}
        ovs = getattr(context, "intervention_overrides", None) or {}
        merged_i = {**ints, **ovs}
        for k in ("knockout:TAP1", "knockout:TAP2", "knockdown:TAP1", "knockdown:TAP2"):
            a = merged_i.get(k)
            if a is not None and a.state == "present":
                return True
        pws = getattr(context, "processing_pathways", None) or {}
        pw_ov = getattr(context, "pathway_overrides", None) or {}
        tap_a = pw_ov.get("tap_transport") or pws.get("tap_transport")
        return tap_a is not None and tap_a.state == "absent"

    @staticmethod
    def _norm_source_expr(context) -> tuple[float, float]:
        val = getattr(context, "source_expression", None)
        if val is None:
            return 0.0, 0.0
        unit = getattr(context, "source_expression_unit", None) or "tpm"
        log_v = float(val) if unit == "log1p_tpm" else math.log1p(max(0.0, float(val)))
        return (log_v - 3.0) / 3.0, 1.0

    def _source_context_shift(self, context, mhc_class: str, ref: torch.Tensor) -> torch.Tensor:
        out = ref.new_zeros(())
        expr_norm, has_expr = self._norm_source_expr(context)
        if has_expr > 0.0:
            x = ref.new_tensor([expr_norm, float(mhc_class == "I"), float(mhc_class == "II")])
            out = out + 1.0 * torch.asinh(self.source_expr_mlp(x).squeeze(-1))
        loc = getattr(context, "source_localization", None)
        if loc is not None and loc in SOURCE_LOCALIZATIONS:
            loc_i = SOURCE_LOCALIZATIONS.index(loc)
            cls_i = 0 if mhc_class == "I" else 1
            out = out + 1.0 * torch.asinh(self.source_loc_table[loc_i, cls_i])
            if mhc_class == "I" and self._is_tap_deficient(context):
                out = out + 1.25 * torch.asinh(self.source_loc_tap_escape[loc_i])
        return out

    def _source_context_shifts_batch(self, items: list[Any], ref: torch.Tensor) -> torch.Tensor:
        bsz = len(items)
        out = ref.new_zeros(bsz)
        expr_idxs: list[int] = []
        expr_feats: list[list[float]] = []
        loc_idxs: list[int] = []
        loc_rows: list[int] = []
        loc_cls: list[int] = []
        tap_idxs: list[int] = []
        tap_locs: list[int] = []
        for i, (row, _rc, mc, _cell, _apc_s) in enumerate(items):
            ctx = row.context
            en, he = self._norm_source_expr(ctx)
            if he > 0.0:
                expr_idxs.append(i)
                expr_feats.append([en, float(mc == "I"), float(mc == "II")])
            loc = getattr(ctx, "source_localization", None)
            if loc is not None and loc in SOURCE_LOCALIZATIONS:
                li = SOURCE_LOCALIZATIONS.index(loc)
                loc_idxs.append(i)
                loc_rows.append(li)
                loc_cls.append(0 if mc == "I" else 1)
                if mc == "I" and self._is_tap_deficient(ctx):
                    tap_idxs.append(i)
                    tap_locs.append(li)
        if expr_idxs:
            e_t = ref.new_tensor(expr_feats)
            e_vals = 1.0 * torch.asinh(self.source_expr_mlp(e_t).squeeze(-1)).to(dtype=out.dtype)
            out = out.index_add(
                0, torch.tensor(expr_idxs, dtype=torch.long, device=ref.device), e_vals
            )
        if loc_idxs:
            l_vals = 1.0 * torch.asinh(
                self.source_loc_table[
                    torch.tensor(loc_rows, dtype=torch.long, device=ref.device),
                    torch.tensor(loc_cls, dtype=torch.long, device=ref.device),
                ]
            ).to(dtype=out.dtype)
            out = out.index_add(
                0, torch.tensor(loc_idxs, dtype=torch.long, device=ref.device), l_vals
            )
        if tap_idxs:
            t_vals = 1.25 * torch.asinh(
                self.source_loc_tap_escape[
                    torch.tensor(tap_locs, dtype=torch.long, device=ref.device)
                ]
            ).to(dtype=out.dtype)
            out = out.index_add(
                0, torch.tensor(tap_idxs, dtype=torch.long, device=ref.device), t_vals
            )
        return out

    def compute_adaln_swiglu_pmhc(
        self, pmhc_hidden: torch.Tensor, apc_vec: torch.Tensor
    ) -> torch.Tensor:
        """AdaLN-Zero + SwiGLU peptide-MHC x APC interaction (exact 0 at WT or step 0)."""
        h_det = pmhc_hidden.detach()
        rms = h_det.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
        h_norm = h_det * rms
        gate = F.silu(self.pmhc_swiglu_gate(h_norm))
        up = self.pmhc_swiglu_up(apc_vec)
        return self.pmhc_adaln_alpha.to(dtype=h_norm.dtype) * self.pmhc_swiglu_down(
            gate * up
        ).squeeze(-1)

    def compute_allele_specific(
        self,
        mhc,
        encoded: dict[str, torch.Tensor],
        mhc_class: str,
        affinity_scores: torch.Tensor,
        affinity_direction: int,
        invariant: dict[str, Any],
        pmhc_hidden: torch.Tensor | None = None,
        allele_groove_cache: dict[tuple[str, str], dict[str, torch.Tensor | None]] | None = None,
        stability_scores: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Combine cached row-level supply with MHC-candidate-specific selection terms."""
        reg_scores = invariant["reg_scores"]
        apc_vec = invariant["apc_vec"]
        zero = invariant["zero"]

        g_key = (mhc.groove1, mhc.groove2)
        g_cached = allele_groove_cache.get(g_key) if allele_groove_cache is not None else None
        if g_cached is None:
            groove_repr = torch.cat(
                [encoded[mhc.groove1].detach(), encoded[mhc.groove2].detach()], -1
            )
            groove_centered = F.layer_norm(groove_repr, (2 * self.d_model,))
            g_cached = {
                "groove_proj": self.groove_proj(groove_centered) if self.pan_columns else None,
                "edit_groove": self.edit_groove(groove_centered) if self.pan_columns else None,
                "tapbpr_edit": (
                    0.60 * torch.asinh(self.tapbpr_edit_groove(groove_centered).squeeze(-1))
                    if self.composable_pathways
                    else None
                ),
                "locus_gates": (
                    torch.sigmoid(self.hla_locus_router(groove_centered))
                    if self.hla_columns
                    else None
                ),
            }
            if allele_groove_cache is not None:
                allele_groove_cache[g_key] = g_cached

        pmhc_apc_scores = reg_scores.new_zeros(reg_scores.shape)
        groove_shift = zero
        edit_alpha = zero
        if apc_vec is not None:
            if pmhc_hidden is not None:
                pmhc_centered = F.layer_norm(pmhc_hidden.detach(), (self.d_model,))
                raw_pa = (self.pmhc_proj(pmhc_centered) * invariant["pmhc_apc_vec"]).sum(-1)
                pmhc_apc_scores = (
                    1.00 * torch.asinh(raw_pa)
                    if self.expressive_asinh
                    else 0.25 * torch.tanh(raw_pa)
                )
                if self.adaln_swiglu:
                    pmhc_apc_scores = pmhc_apc_scores + self.compute_adaln_swiglu_pmhc(
                        pmhc_hidden, apc_vec
                    )
            groove_proj = g_cached["groove_proj"]
            edit_groove = g_cached["edit_groove"]
            assert groove_proj is not None and edit_groove is not None
            raw_gs = (groove_proj * invariant["groove_apc_vec"]).sum(-1)
            groove_shift = (
                0.75 * torch.asinh(raw_gs) if self.expressive_asinh else 0.15 * torch.tanh(raw_gs)
            )
            raw_ea = (edit_groove * invariant["edit_apc_vec"]).sum(-1)
            edit_alpha = (
                0.60 * torch.asinh(raw_ea) if self.expressive_asinh else 0.25 * torch.tanh(raw_ea)
            )
        tb_lvl = float(invariant.get("tapbpr_level", 0.0))
        tapbpr_edit = g_cached.get("tapbpr_edit")
        if self.composable_pathways and tb_lvl > 0.0 and tapbpr_edit is not None:
            edit_alpha = edit_alpha + tb_lvl * tapbpr_edit

        locus_shift = zero
        raw_hla = invariant["raw_hla"]
        if raw_hla is not None and mhc_class == "I":
            locus_gates = g_cached["locus_gates"]
            assert locus_gates is not None
            locus_gains = nonneg_bounded(self.hla_locus_gain, cap=0.60)
            locus_shift = (locus_gates * locus_gains * raw_hla).sum(-1)

        edit_signal = affinity_direction * affinity_scores.detach()
        if self.expressive_asinh and stability_scores is not None:
            edit_signal = 0.5 * edit_signal + 0.5 * stability_scores.detach()
        edit_scores = edit_alpha * edit_signal
        total_selection = reg_scores + pmhc_apc_scores + groove_shift + locus_shift + edit_scores

        diagnostics = {
            "supply_core": invariant["supply_core"],
            "apc_yield_shift": invariant["yield_shift"],
            "register_overhang_scores": reg_scores,
            "pmhc_apc_scores": pmhc_apc_scores,
            "groove_apc_shift": groove_shift,
            "hla_locus_shift": locus_shift,
            "chaperone_edit_alpha": edit_alpha,
        }
        masked_pan = invariant["masked_pan"]
        if masked_pan is not None:
            diagnostics["signed_apc_features"] = masked_pan
        return invariant["supply_shift"], total_selection, diagnostics

    def forward(
        self,
        row,
        mhc,
        encoded: dict[str, torch.Tensor],
        token_states: dict[str, torch.Tensor],
        register_candidates: list[tuple[int, str, list[float]]],
        mhc_class: str,
        cell,
        affinity_scores: torch.Tensor,
        affinity_direction: int,
        apc_state: torch.Tensor | None = None,
        pmhc_hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Return `(supply_shift, register_selection, diagnostics)`.

        `supply_shift` is strictly MHC-candidate-independent; `register_selection`
        carries register overhang/PFR scores, pMHC-specific APC compatibility,
        sequence-routed HLA locus gating, and chaperone editing selectivity.
        """
        invariant = self.compute_allele_invariant(
            row, token_states, register_candidates, mhc_class, cell, apc_state=apc_state
        )
        return self.compute_allele_specific(
            mhc,
            encoded,
            mhc_class,
            affinity_scores,
            affinity_direction,
            invariant,
            pmhc_hidden=pmhc_hidden,
        )

    def calibrate_presentation(self, score: torch.Tensor, p_i: float, p_ii: float) -> torch.Tensor:
        """Per-class rank-preserving temperature (`1.0` at zero init, strictly positive)."""
        scales = 1.0 + 0.50 * torch.tanh(self.logit_temp)
        return (p_i * scales[0] + p_ii * scales[1]) * score
