"""Factorized fixed-panel T-cell outputs downstream of cellular pMHC biology."""

from __future__ import annotations

from typing import cast

import torch
from torch import nn
from torch.nn import functional as F

from ..data.modular import (
    CORECEPTORS,
    TCELL_APC_CONTEXTS,
    TCELL_CULTURE_PROTOCOLS,
    TCELL_EXPOSURE_CONTEXTS,
)
from ..data.tcell_assay import AXES
from .shared_processing import nonneg_bounded
from .thymic_tolerance import THYMIC_FEATURE_DIM

# Kyte-Doolittle hydropathy and Zamyatnin side-chain volume (A^3) for TCR-facing bulge priors.
_KD_HYDRO: dict[str, float] = {
    "A": 1.8,
    "R": -4.5,
    "N": -3.5,
    "D": -3.5,
    "C": 2.5,
    "Q": -3.5,
    "E": -3.5,
    "G": -0.4,
    "H": -3.2,
    "I": 4.5,
    "L": 3.8,
    "K": -3.9,
    "M": 1.9,
    "F": 2.8,
    "P": -1.6,
    "S": -0.8,
    "T": -0.7,
    "W": -0.9,
    "Y": -1.3,
    "V": 4.2,
}
_VOLUME: dict[str, float] = {
    "A": 88.6,
    "R": 173.4,
    "N": 114.1,
    "D": 111.1,
    "C": 108.5,
    "Q": 143.8,
    "E": 138.4,
    "G": 60.1,
    "H": 153.2,
    "I": 166.7,
    "L": 166.7,
    "K": 168.6,
    "M": 162.9,
    "F": 189.9,
    "P": 112.7,
    "S": 89.0,
    "T": 116.1,
    "W": 227.8,
    "Y": 193.6,
    "V": 140.0,
}
_AROMATIC = frozenset("FWY")
_LARGE_HYDRO = frozenset("ILVMFWY")
_POS_CHARGE = frozenset("KRH")
_NEG_CHARGE = frozenset("DE")
_POLAR = frozenset("STNQC")
_PRO_GLY = frozenset("PG")


def tcr_facing_indices(core_length: int, mhc_class: str) -> tuple[int, ...]:
    """Return 0-based positions within a core sequence that face the TCR.

    - Class I: central solvent-exposed bulge P4..P(Omega-2) (indices 3..L-2),
      mirroring structural TCR-pMHC-I contacts and PRIME 2.0 / Calis 2013.
    - Class II: upward-pointing non-anchor core positions P2, P3, P5, P8
      (indices 1, 2, 4, 7 of the 9-mer binding core).
    """
    if mhc_class == "II":
        idxs = tuple(i for i in (1, 2, 4, 7) if i < core_length)
        return idxs or (0,)
    if core_length >= 6:
        return tuple(range(3, core_length - 1))
    if core_length >= 4:
        return tuple(range(2, core_length - 1))
    return tuple(range(core_length))


def tcr_bulge_physicochem(
    register_candidates: list[tuple[int, str, list[float]]],
    mhc_class: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Compute an 8-dim deterministic physicochemical summary of TCR-facing bulge residues."""
    rows = []
    for _, core, _ in register_candidates:
        idxs = tcr_facing_indices(len(core), mhc_class)
        aas = [core[i] for i in idxs]
        n = float(max(1, len(aas)))
        arom = sum(1.0 for a in aas if a in _AROMATIC) / n
        lhyd = sum(1.0 for a in aas if a in _LARGE_HYDRO) / n
        kd = sum(_KD_HYDRO.get(a, 0.0) for a in aas) / (n * 4.5)
        vol = sum((_VOLUME.get(a, 140.0) - 140.0) / 60.0 for a in aas) / n
        pos = sum(1.0 for a in aas if a in _POS_CHARGE) / n
        neg = sum(1.0 for a in aas if a in _NEG_CHARGE) / n
        pol = sum(1.0 for a in aas if a in _POLAR) / n
        pg = sum(1.0 for a in aas if a in _PRO_GLY) / n
        rows.append([arom, lhyd, kd, vol, pos, neg, pol, pg])
    return torch.tensor(rows, device=device, dtype=dtype)


class TCellAssayLayer(nn.Module):
    """Emit positivity and conditional ordered intensity for every declared track."""

    def __init__(
        self,
        input_width,
        tracks,
        embedding_dim=16,
        hidden_width=None,
        *,
        include_positivity: bool = True,
    ):
        super().__init__()
        self.tracks = tracks
        self.embedding_dim = embedding_dim
        self.include_positivity = bool(include_positivity)
        hidden_width = hidden_width or input_width
        self.vocabulary = {
            axis: tuple(sorted({getattr(track, axis) for track in tracks})) for axis in AXES
        }
        self.factors = nn.ModuleDict(
            {
                axis: nn.ParameterDict(
                    {value: nn.Parameter(torch.randn(embedding_dim) * 0.02) for value in values}
                )
                for axis, values in self.vocabulary.items()
            }
        )
        decoder_width = input_width + len(AXES) * embedding_dim
        if self.include_positivity:
            self.positivity_decoder = nn.Sequential(
                nn.Linear(decoder_width, hidden_width),
                nn.GELU(),
                nn.Linear(hidden_width, 1),
            )
        self.intensity_decoder = nn.Sequential(
            nn.Linear(decoder_width, hidden_width),
            nn.GELU(),
            nn.Linear(hidden_width, 1),
        )
        # threshold[1] is strictly greater than threshold[0] by construction.
        self.ordinal_threshold_base = nn.Parameter(torch.tensor(-0.5))
        self.ordinal_threshold_delta = nn.Parameter(torch.tensor(0.541324854612918))

    @property
    def ordinal_thresholds(self):
        first = self.ordinal_threshold_base
        return torch.stack(
            (
                first,
                first + torch.nn.functional.softplus(self.ordinal_threshold_delta) + 1e-4,
            )
        )

    def _features(self, hidden, track):
        vectors = [hidden]
        for axis in AXES:
            factor = cast(nn.ParameterDict, self.factors[axis])[getattr(track, axis)]
            vectors.append(factor.expand(*hidden.shape[:-1], self.embedding_dim))
        return torch.cat(vectors, dim=-1)

    def score(self, hidden, track):
        if not self.include_positivity:
            raise RuntimeError("positivity_decoder is disabled when tcell_staged=True")
        return self.positivity_decoder(self._features(hidden, track)).squeeze(-1)

    def intensity_logits(self, hidden, track):
        location = self.intensity_decoder(self._features(hidden, track)).squeeze(-1)
        return location.unsqueeze(-1) - self.ordinal_thresholds

    def forward(self, hidden):
        return {
            track.key: {
                **({"positivity": self.score(hidden, track)} if self.include_positivity else {}),
                "conditional_intensity": self.intensity_logits(hidden, track),
            }
            for track in self.tracks
        }

    def dependencies(self, track=None, *, ordinal=True):
        selected = self.tracks if track is None else (track,)
        names: set[str] = set()
        if self.include_positivity:
            names.update(
                f"tcell_assay_layer.positivity_decoder.{name}"
                for name, _ in self.positivity_decoder.named_parameters()
            )
        if ordinal:
            names.update(
                f"tcell_assay_layer.intensity_decoder.{name}"
                for name, _ in self.intensity_decoder.named_parameters()
            )
            names.update(
                {
                    "tcell_assay_layer.ordinal_threshold_base",
                    "tcell_assay_layer.ordinal_threshold_delta",
                }
            )
        if self.include_positivity or ordinal:
            for candidate in selected:
                names.update(
                    f"tcell_assay_layer.factors.{axis}.{getattr(candidate, axis)}" for axis in AXES
                )
        return names

    def trained(self, track, evidence, *, ordinal=False):
        names = self.dependencies(track, ordinal=ordinal)
        return all(name in evidence and bool(evidence[name].any()) for name in names)


_EXPOSURE_TO_IDX: dict[str, int] = {k: i for i, k in enumerate(TCELL_EXPOSURE_CONTEXTS)}
_CULTURE_TO_IDX: dict[str, int] = {k: i for i, k in enumerate(TCELL_CULTURE_PROTOCOLS)}
_APC_CTX_TO_IDX: dict[str, int] = {k: i for i, k in enumerate(TCELL_APC_CONTEXTS)}


def resolve_tcell_pres_gate(row_context, row_track=None) -> float:
    """Gate endogenous APC processing supply in T-cell assays by antigen delivery.

    Returns ``0.0`` for physical pMHC multimers (``pmhc_multimer`` / ``preformed_pmhc``) and
    exogenous synthetic peptide pulsing (``delivery="peptide"`` or TAP-deficient ``T2`` APCs),
    so endogenous antigen-processing penalties never suppress preformed/pulsed pMHC assays, and
    ``1.0`` for endogenous protein/virus/mRNA or unannotated legacy assays.
    """
    if row_track is not None and getattr(row_track, "family", None) == "pmhc_multimer":
        return 0.0
    if row_context is None:
        return 1.0
    if getattr(row_context, "delivery", "unknown") in ("preformed_pmhc", "peptide"):
        return 0.0
    if getattr(row_context, "apc_context", None) in ("none_multimer", "t2_tap_deficient"):
        return 0.0
    return 1.0


class TCellStagedHead(nn.Module):
    """PRIME-inspired staged T-cell immunogenicity head for Class I and Class II.

    Decomposes T-cell assay positivity into:
      1. Detached pMHC presentation/binding + stability supply (class-gated),
      2. Track-free TCR-facing bulge recognition (`P4..P(Omega-2)` for Class I,
         `P2, P3, P5, P8` for Class II) combining post-encoder residue embeddings
         with 8 deterministic physicochemical descriptors, and
      3. Factorized additive assay-track intercepts (+ small context residual) so
         cross-track prevalence differences cannot invert biological ranking.
    """

    def __init__(
        self,
        d_model: int,
        context_width: int,
        tracks,
        *,
        mhc_classes: tuple[str, ...] = ("I", "II"),
        dropout: float = 0.1,
        has_affinity: bool = True,
        has_stability: bool = True,
        has_presentation: bool = True,
        class_specific_tcr: bool = False,
        shared_tcr_trunk: bool = False,
        thymic_tolerance: bool = False,
        class_bias: bool = False,
        coreceptor_start: int | None = None,
        bio_context: bool = False,
    ):
        super().__init__()
        self.tracks = tracks
        self.mhc_classes = tuple(mhc_classes)
        self.has_affinity = bool(has_affinity)
        self.has_stability = bool(has_stability)
        self.has_presentation = bool(has_presentation)
        self.class_specific_tcr = bool(class_specific_tcr)
        self.shared_tcr_trunk = bool(shared_tcr_trunk)
        self.thymic_tolerance = bool(thymic_tolerance)
        self.class_bias = bool(class_bias)
        self.bio_context = bool(bio_context)
        self.vocabulary = {
            axis: tuple(sorted({getattr(track, axis) for track in tracks})) for axis in AXES
        }
        # PRIME-style orthogonality: TCR bulge MLP sees ONLY peptide-intrinsic TCR-facing
        # bulge features [bulge_mean, bulge_max, phys8, cls_oh] (NO pmhc_hidden!), preventing
        # collinear anti-correlation against pMHC supply.
        in_width = 2 * d_model + 8 + 2
        self.tcr_norm = nn.LayerNorm(in_width)
        self.tcr_mlp = nn.Sequential(
            nn.Linear(in_width, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1),
        )
        # Zero-init final linear only (exact 0.0 step-0 residual over calibrated 3-supply
        # floor, with full aligned O(1) step-1 gradient and zero scalar-gate saddle point).
        tcr_out = cast(nn.Linear, self.tcr_mlp[-1])
        nn.init.zeros_(tcr_out.weight)
        nn.init.zeros_(tcr_out.bias)
        if self.class_specific_tcr and "II" in self.mhc_classes:
            self.tcr_norm_ii = nn.LayerNorm(in_width)
            self.tcr_mlp_ii = nn.Sequential(
                nn.Linear(in_width, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.LayerNorm(d_model),
                nn.Linear(d_model, 1),
            )
            tcr_ii_out = cast(nn.Linear, self.tcr_mlp_ii[-1])
            nn.init.zeros_(tcr_ii_out.weight)
            nn.init.zeros_(tcr_ii_out.bias)
        # Strictly non-negative (softplus) class-specific biological cascade supply weights:
        # calibrated logistic slopes (~0.37 bind + ~0.37 stab + ~0.26 no-flank presentation).
        # Under class_specific_tcr=True, Class II omits unsupervised half_life so Class II
        # pmhc_supply relies cleanly on supervised Binding + No-Flank Presentation.
        if self.has_affinity:
            self.bind_weight_raw = nn.ParameterDict(
                {cls: nn.Parameter(torch.tensor(-0.8)) for cls in self.mhc_classes}
            )
        stab_classes = (
            tuple(cls for cls in self.mhc_classes if cls == "I")
            if self.class_specific_tcr
            else self.mhc_classes
        )
        self.stab_classes = stab_classes
        if self.has_stability and stab_classes:
            self.stab_weight_raw = nn.ParameterDict(
                {cls: nn.Parameter(torch.tensor(-0.8)) for cls in stab_classes}
            )
        if self.has_presentation:
            self.elut_weight_raw = nn.ParameterDict(
                {cls: nn.Parameter(torch.tensor(-1.2)) for cls in self.mhc_classes}
            )
        if self.thymic_tolerance:
            # Strictly non-negative (STE) monotonic negative-selection foreignness weights:
            # exact 0.0 forward at theta=0 (zero step-0 warm-start perturbation) + full O(1) grad.
            self.thymic_theta_raw = nn.ParameterDict(
                {cls: nn.Parameter(torch.zeros(THYMIC_FEATURE_DIM)) for cls in self.mhc_classes}
            )
        self.global_bias = nn.Parameter(torch.zeros(1))
        if self.class_bias:
            # Per-class intercept OUTSIDE tanh so class-specific positivity priors (e.g.
            # Class II 77.5% positive rate) never saturate `2*tanh(0.5*raw_tcr)`.
            self.class_biases = nn.ParameterDict(
                {cls: nn.Parameter(torch.zeros(1)) for cls in self.mhc_classes}
            )
        self.track_biases = nn.ModuleDict(
            {
                axis: nn.ParameterDict({value: nn.Parameter(torch.zeros(1)) for value in values})
                for axis, values in self.vocabulary.items()
            }
        )
        self.context_proj = nn.Linear(context_width, 1, bias=False) if context_width > 0 else None
        if self.context_proj is not None:
            nn.init.zeros_(self.context_proj.weight)

        self.coreceptor_slice = None
        if coreceptor_start is not None:
            self.coreceptor_slice = slice(coreceptor_start, coreceptor_start + len(CORECEPTORS))
            self.coreceptor_offsets = nn.ParameterDict(
                {cls: nn.Parameter(torch.zeros(len(CORECEPTORS))) for cls in self.mhc_classes}
            )
        if self.bio_context:
            # Zero-init biological observation-layer conditioning (exact 0.0 when absent or at
            # warm-start step 0, preserving clean neutral intrinsic `tcell_recognition`).
            self.exposure_offsets = nn.ParameterDict(
                {
                    cls: nn.Parameter(torch.zeros(len(TCELL_EXPOSURE_CONTEXTS)))
                    for cls in self.mhc_classes
                }
            )
            self.exposure_thymic_scale = nn.ParameterDict(
                {
                    cls: nn.Parameter(torch.zeros(len(TCELL_EXPOSURE_CONTEXTS)))
                    for cls in self.mhc_classes
                }
            )
            self.culture_offsets = nn.ParameterDict(
                {
                    cls: nn.Parameter(torch.zeros(len(TCELL_CULTURE_PROTOCOLS)))
                    for cls in self.mhc_classes
                }
            )
            self.apc_ctx_offsets = nn.ParameterDict(
                {
                    cls: nn.Parameter(torch.zeros(len(TCELL_APC_CONTEXTS)))
                    for cls in self.mhc_classes
                }
            )
            self.multimer_offset = nn.ParameterDict(
                {cls: nn.Parameter(torch.zeros(1)) for cls in self.mhc_classes}
            )

    def _bio_context_deltas(
        self,
        row_context,
        mhc_class: str,
        thymic_delta: torch.Tensor,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        """Compute zero-when-absent exposure/culture/APC observation-layer shift."""
        if not self.bio_context or row_context is None:
            return reference.new_zeros(())
        delta = reference.new_zeros(())
        exp = getattr(row_context, "in_vivo_exposure", None)
        if exp is not None and exp in _EXPOSURE_TO_IDX:
            eidx = _EXPOSURE_TO_IDX[exp]
            delta = delta + self.exposure_offsets[mhc_class][eidx]
            delta = delta + (
                0.5 * torch.asinh(self.exposure_thymic_scale[mhc_class][eidx]) * thymic_delta
            )
        cult = getattr(row_context, "culture_protocol", None)
        if cult is not None and cult in _CULTURE_TO_IDX:
            delta = delta + self.culture_offsets[mhc_class][_CULTURE_TO_IDX[cult]]
        apc = getattr(row_context, "apc_context", None)
        if apc is not None and apc in _APC_CTX_TO_IDX:
            delta = delta + self.apc_ctx_offsets[mhc_class][_APC_CTX_TO_IDX[apc]]
        return delta

    def _context_offset(self, context, mhc_class, reference):
        if self.context_proj is None or context is None:
            return reference.new_zeros(())
        delta = self.context_proj(context).squeeze(-1)
        if self.coreceptor_slice is not None:
            delta = delta + context[..., self.coreceptor_slice] @ self.coreceptor_offsets[mhc_class]
        return delta

    def swapped_coreceptor_logit(self, measured_logit, mhc_class, observed, swapped):
        """Score a swapped assay with gradients only to its class-specific coreceptor offset."""
        source = CORECEPTORS.index(observed)
        target = CORECEPTORS.index(swapped)
        assert self.context_proj is not None
        shared = self.context_proj.weight[0, self.coreceptor_slice]
        offsets = self.coreceptor_offsets[mhc_class]
        baseline = measured_logit.float() - offsets[source] + shared[target] - shared[source]
        return baseline.detach() + offsets[target]

    def track_offset(self, track, *, allow_unknown: bool = False) -> torch.Tensor:
        total = self.global_bias.squeeze(0)
        for axis in AXES:
            val = getattr(track, axis)
            axis_dict = cast(nn.ParameterDict, self.track_biases[axis])
            if val in axis_dict:
                total = total + axis_dict[val].squeeze(0)
            elif not allow_unknown:
                raise KeyError(f"Unknown T-cell track {axis}={val!r}")
        return total

    def track_bias_l2(self) -> torch.Tensor:
        """Mean squared magnitude of factorized track intercepts (shrinks prevalence drift)."""
        sq = [
            param.squeeze(0).pow(2)
            for axis in AXES
            for param in cast(nn.ParameterDict, self.track_biases[axis]).values()
        ]
        if not sq:
            return self.global_bias.new_zeros(())
        return torch.stack(sq).mean()

    def _thymic_term(
        self,
        mhc_class: str,
        thymic_features: torch.Tensor | None,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        if (
            self.thymic_tolerance
            and thymic_features is not None
            and hasattr(self, "thymic_theta_raw")
            and mhc_class in self.thymic_theta_raw
        ):
            w = nonneg_bounded(self.thymic_theta_raw[mhc_class], cap=1.5)
            return (w * thymic_features.to(dtype=dtype, device=device)).sum()
        return torch.zeros((), dtype=dtype, device=device)

    def score_registers(
        self,
        hidden: torch.Tensor,
        bulge_mean: torch.Tensor,
        bulge_max: torch.Tensor,
        physicochem: torch.Tensor,
        *,
        mhc_class: str,
        detached_affinity: torch.Tensor | None,
        detached_stability: torch.Tensor | None,
        detached_presentation: torch.Tensor | None = None,
        context: torch.Tensor | None,
        thymic_features: torch.Tensor | None = None,
        tcr_drop_prob: float = 0.0,
        return_raw: bool = False,
        only_track=None,
        extra_track=None,
        allow_unknown_track: bool = False,
        row_context=None,
        row_track=None,
    ):
        """Return (per_track_positivity, recognition, tcr_propensity, supply[, tcr_raw])."""
        cls_idx = 0 if mhc_class == "I" else 1
        cls_oh = hidden.new_zeros((len(hidden), 2))
        cls_oh[:, cls_idx] = 1.0
        feats = torch.cat([bulge_mean, bulge_max, physicochem, cls_oh], dim=-1)
        if self.class_specific_tcr and mhc_class == "II" and hasattr(self, "tcr_mlp_ii"):
            if self.shared_tcr_trunk:
                raw_tcr = self.tcr_mlp(self.tcr_norm(feats)).squeeze(-1) + self.tcr_mlp_ii(
                    self.tcr_norm_ii(feats)
                ).squeeze(-1)
            else:
                raw_tcr = self.tcr_mlp_ii(self.tcr_norm_ii(feats)).squeeze(-1)
        else:
            raw_tcr = self.tcr_mlp(self.tcr_norm(feats)).squeeze(-1)
        tcr_propensity = 2.0 * torch.tanh(0.5 * raw_tcr)

        supply_intrinsic = hidden.new_zeros(len(hidden))
        if self.has_affinity and detached_affinity is not None:
            bind_w = F.softplus(self.bind_weight_raw[mhc_class])
            supply_intrinsic = supply_intrinsic + bind_w * (-detached_affinity)
        if (
            self.has_stability
            and detached_stability is not None
            and hasattr(self, "stab_weight_raw")
            and mhc_class in self.stab_weight_raw
        ):
            stab_w = F.softplus(self.stab_weight_raw[mhc_class])
            supply_intrinsic = supply_intrinsic + stab_w * detached_stability
        pres_term = hidden.new_zeros(len(hidden))
        if self.has_presentation and detached_presentation is not None:
            elut_w = F.softplus(self.elut_weight_raw[mhc_class])
            pres_term = elut_w * detached_presentation
        pres_gate = resolve_tcell_pres_gate(row_context, row_track) if self.bio_context else 1.0
        supply = supply_intrinsic + pres_gate * pres_term

        thymic_delta = self._thymic_term(
            mhc_class, thymic_features, dtype=supply.dtype, device=supply.device
        )
        drop_tcr = (
            self.training
            and tcr_drop_prob > 0.0
            and float(torch.rand(()).item()) < float(tcr_drop_prob)
        )
        tcr_active = hidden.new_zeros(len(hidden)) if drop_tcr else tcr_propensity
        recognition = supply + tcr_active + thymic_delta
        cls_bias = (
            self.class_biases[mhc_class].squeeze(0)
            if (
                self.class_bias and hasattr(self, "class_biases") and mhc_class in self.class_biases
            )
            else hidden.new_zeros(())
        )
        ctx_delta = self._context_offset(context, mhc_class, hidden)
        bio_delta = self._bio_context_deltas(row_context, mhc_class, thymic_delta, hidden)
        iter_tracks = (only_track,) if only_track is not None else self.tracks
        if extra_track is not None and all(t.key != extra_track.key for t in iter_tracks):
            iter_tracks = (*iter_tracks, extra_track)
        per_track = {}
        for track in iter_tracks:
            if self.bio_context and track.family == "pmhc_multimer":
                base = (
                    supply_intrinsic
                    + tcr_active
                    + thymic_delta
                    + self.multimer_offset[mhc_class].squeeze(0)
                )
            else:
                base = recognition
            per_track[track.key] = (
                base
                + cls_bias
                + self.track_offset(track, allow_unknown=allow_unknown_track)
                + ctx_delta
                + bio_delta
            )
        if return_raw:
            return per_track, recognition, tcr_propensity, supply, raw_tcr
        return per_track, recognition, tcr_propensity, supply

    def score_aligned(
        self,
        bulge_mean: torch.Tensor,
        bulge_max: torch.Tensor,
        physicochem: torch.Tensor,
        register_attention: torch.Tensor,
        *,
        mhc_class: str,
        pooled_affinity: torch.Tensor | None,
        pooled_stability: torch.Tensor | None,
        pooled_presentation: torch.Tensor | None,
        context: torch.Tensor | None,
        thymic_features: torch.Tensor | None = None,
        tcr_drop_prob: float = 0.0,
        return_raw: bool = False,
        only_track=None,
        extra_track=None,
        allow_unknown_track: bool = False,
        row_context=None,
        row_track=None,
    ):
        """Register-aligned peptide-MHC-level T-cell scoring (zero `log(K)` length artifact).

        Pools each detached biophysical supply (`-ic50`, Class I `half_life`, full no-flank
        `elution_presentation`) at its own calibrated scale BEFORE linear combination, and
        weights per-register `tcr_propensity` strictly by the thermodynamic binding-register
        probability `register_attention = softmax(-det_aff)`.
        """
        cls_idx = 0 if mhc_class == "I" else 1
        cls_oh = bulge_mean.new_zeros((len(bulge_mean), 2))
        cls_oh[:, cls_idx] = 1.0
        feats = torch.cat([bulge_mean, bulge_max, physicochem, cls_oh], dim=-1)
        if self.class_specific_tcr and mhc_class == "II" and hasattr(self, "tcr_mlp_ii"):
            if self.shared_tcr_trunk:
                raw_tcr = self.tcr_mlp(self.tcr_norm(feats)).squeeze(-1) + self.tcr_mlp_ii(
                    self.tcr_norm_ii(feats)
                ).squeeze(-1)
            else:
                raw_tcr = self.tcr_mlp_ii(self.tcr_norm_ii(feats)).squeeze(-1)
        else:
            raw_tcr = self.tcr_mlp(self.tcr_norm(feats)).squeeze(-1)
        tcr_per_reg = 2.0 * torch.tanh(0.5 * raw_tcr)
        attn = register_attention.detach().to(dtype=tcr_per_reg.dtype)
        tcr_propensity = (attn * tcr_per_reg).sum()
        tcr_raw = (attn * raw_tcr).sum()

        supply_intrinsic = bulge_mean.new_zeros(())
        if self.has_affinity and pooled_affinity is not None:
            bind_w = F.softplus(self.bind_weight_raw[mhc_class])
            supply_intrinsic = supply_intrinsic + bind_w * (-pooled_affinity)
        if (
            self.has_stability
            and pooled_stability is not None
            and hasattr(self, "stab_weight_raw")
            and mhc_class in self.stab_weight_raw
        ):
            stab_w = F.softplus(self.stab_weight_raw[mhc_class])
            supply_intrinsic = supply_intrinsic + stab_w * pooled_stability
        pres_term = bulge_mean.new_zeros(())
        if self.has_presentation and pooled_presentation is not None:
            elut_w = F.softplus(self.elut_weight_raw[mhc_class])
            pres_term = elut_w * pooled_presentation
        pres_gate = resolve_tcell_pres_gate(row_context, row_track) if self.bio_context else 1.0
        supply = supply_intrinsic + pres_gate * pres_term

        thymic_delta = self._thymic_term(
            mhc_class, thymic_features, dtype=supply.dtype, device=supply.device
        )
        drop_tcr = (
            self.training
            and tcr_drop_prob > 0.0
            and float(torch.rand(()).item()) < float(tcr_drop_prob)
        )
        tcr_active = bulge_mean.new_zeros(()) if drop_tcr else tcr_propensity
        recognition = supply + tcr_active + thymic_delta
        cls_bias = (
            self.class_biases[mhc_class].squeeze(0)
            if (
                self.class_bias and hasattr(self, "class_biases") and mhc_class in self.class_biases
            )
            else bulge_mean.new_zeros(())
        )
        ctx_delta = self._context_offset(context, mhc_class, bulge_mean)
        bio_delta = self._bio_context_deltas(row_context, mhc_class, thymic_delta, bulge_mean)
        multimer_score = (
            supply_intrinsic
            + tcr_active
            + thymic_delta
            + (
                self.multimer_offset[mhc_class].squeeze(0)
                if self.bio_context
                else bulge_mean.new_zeros(())
            )
        )
        functional_score = supply_intrinsic + pres_term + tcr_active + thymic_delta + bio_delta
        iter_tracks = (only_track,) if only_track is not None else self.tracks
        if extra_track is not None and all(t.key != extra_track.key for t in iter_tracks):
            iter_tracks = (*iter_tracks, extra_track)
        per_track = {}
        for track in iter_tracks:
            base = (
                multimer_score
                if (self.bio_context and track.family == "pmhc_multimer")
                else recognition
            )
            per_track[track.key] = (
                base
                + cls_bias
                + self.track_offset(track, allow_unknown=allow_unknown_track)
                + ctx_delta
                + bio_delta
            )
        if self.bio_context:
            per_track["__tcell_multimer_binding__"] = multimer_score
            per_track["__tcell_functional_response__"] = functional_score
        if return_raw:
            return per_track, recognition, tcr_propensity, supply, tcr_raw
        return per_track, recognition, tcr_propensity, supply

    def dependencies(self, track=None) -> set[str]:
        selected = self.tracks if track is None else (track,)
        _optional_prefixes = (
            "track_biases.",
            "exposure_offsets.",
            "exposure_thymic_scale.",
            "culture_offsets.",
            "apc_ctx_offsets.",
            "multimer_offset.",
        )
        names = {
            f"tcell_staged_head.{name}"
            for name, _ in self.named_parameters()
            if not name.startswith(_optional_prefixes)
        }
        for candidate in selected:
            names.update(
                f"tcell_staged_head.track_biases.{axis}.{getattr(candidate, axis)}" for axis in AXES
            )
        return names

    def trained(self, track, evidence) -> bool:
        names = self.dependencies(track)
        return all(name in evidence and bool(evidence[name].any()) for name in names)
