"""Measurement head over biology and separate categorical assay axes.

Supports three modes:
  - ``"nonlinear"`` (legacy default): 2-layer MLP over ``[hidden, assay_axis_embeddings]``.
  - ``"monotone_scalar"``: strictly monotone positive affine map over one shared scalar
    thermodynamic free energy ``dg(p, m)``.
  - ``"monotone_calibrated"`` (#186): strictly monotone shared thermodynamic free energy
    ``dg(p, m)`` plus:
      1. per-axis strictly positive scale and additive bias,
      2. Cheng-Prusoff allele × method tracer offset (zero within-(allele, assay) rank distortion),
      3. bounded, zero-init L2-regularized 25-dim peptide-physicochem × assay artifact residual.
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

from .ms_assay import PEP_BIOPHYS_DIM, peptide_biophys_25

AFFINITY_ENDPOINTS = frozenset(("ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50"))
TRACKED_ENDPOINTS = AFFINITY_ENDPOINTS | {"qualitative_binding"}
AXES = ("endpoint", "preparation", "mechanism", "detector")
OUTPUT_POLARITY = {"qualitative_binding": -1}
ASSAY_HEAD_MODES = ("nonlinear", "monotone_scalar", "monotone_calibrated")


class AssayMeasurementLayer(nn.Module):
    def __init__(
        self,
        width,
        endpoints,
        tracks,
        embedding_dim=16,
        *,
        head_mode="nonlinear",
        direct_dg_polarity_aligned=False,
        allele_width=None,
        external_dg=False,
    ):
        super().__init__()
        if head_mode not in ASSAY_HEAD_MODES:
            raise ValueError(
                f"assay head_mode must be one of {ASSAY_HEAD_MODES}; got {head_mode!r}"
            )
        if external_dg and head_mode not in ("monotone_scalar", "monotone_calibrated"):
            raise ValueError(
                "external_dg requires monotone_scalar or monotone_calibrated head_mode"
            )
        self.tracks = tracks
        self.embedding_dim = embedding_dim
        self.head_mode = head_mode
        self.direct_dg_polarity_aligned = bool(direct_dg_polarity_aligned)
        self.allele_width = int(allele_width) if allele_width is not None else int(width)
        self.external_dg = bool(external_dg)
        self.vocabulary = {
            axis: tuple(
                sorted(
                    set(endpoints)
                    if axis == "endpoint"
                    else {getattr(track, axis) for track in tracks}
                )
            )
            for axis in AXES
        }
        if head_mode in ("monotone_scalar", "monotone_calibrated"):
            self.decoder = (
                None
                if self.external_dg
                else nn.Sequential(
                    nn.Linear(width, width),
                    nn.GELU(),
                    nn.Linear(width, 1),
                )
            )
            self.scale_factors = nn.ModuleDict(
                {
                    axis: nn.ParameterDict(
                        {value: nn.Parameter(torch.zeros(())) for value in values}
                    )
                    for axis, values in self.vocabulary.items()
                }
            )
            self.bias_factors = nn.ModuleDict(
                {
                    axis: nn.ParameterDict(
                        {value: nn.Parameter(torch.zeros(())) for value in values}
                    )
                    for axis, values in self.vocabulary.items()
                }
            )
            if head_mode == "monotone_calibrated":
                # Zero-init Cheng-Prusoff allele x method tracer offset (linear over allele repr;
                # strictly independent of peptide so zero within-(allele, assay) rank distortion).
                self.allele_method_weights = nn.ModuleDict(
                    {
                        axis: nn.ParameterDict(
                            {
                                value: nn.Parameter(torch.zeros(self.allele_width))
                                for value in values
                            }
                        )
                        for axis, values in self.vocabulary.items()
                        if axis in ("mechanism", "detector")
                    }
                )
                # Zero-init 25-dim peptide-physicochem x assay artifact residual (e.g. fluorescence
                # quenching / solubility / cellular incubation effects), regularized by L2.
                self.pep_artifact_weights = nn.ModuleDict(
                    {
                        axis: nn.ParameterDict(
                            {value: nn.Parameter(torch.zeros(PEP_BIOPHYS_DIM)) for value in values}
                        )
                        for axis, values in self.vocabulary.items()
                        if axis != "endpoint"
                    }
                )
        else:
            self.factors = nn.ModuleDict(
                {
                    axis: nn.ParameterDict(
                        {value: nn.Parameter(torch.randn(embedding_dim) * 0.02) for value in values}
                    )
                    for axis, values in self.vocabulary.items()
                }
            )
            self.decoder = nn.Sequential(
                nn.Linear(width + len(AXES) * embedding_dim, width),
                nn.GELU(),
                nn.Linear(width, 1),
            )

    def _log_scale_and_bias(self, endpoint, track=None):
        ep_scale = cast(nn.ParameterDict, self.scale_factors["endpoint"])
        ep_bias = cast(nn.ParameterDict, self.bias_factors["endpoint"])
        log_s = ep_scale[endpoint]
        bias = ep_bias[endpoint]
        if track is not None:
            for axis in AXES[1:]:
                val = getattr(track, axis, None)
                axis_scale = cast(nn.ParameterDict, self.scale_factors[axis])
                if val is not None and val in axis_scale:
                    axis_bias = cast(nn.ParameterDict, self.bias_factors[axis])
                    log_s = log_s + axis_scale[val]
                    bias = bias + axis_bias[val]
        return log_s, bias

    def signed_scale(self, endpoint, track=None):
        """Multiplier applied to additive thermodynamic free-energy terms (`direct_dg`)."""
        if self.head_mode == "nonlinear":
            if self.direct_dg_polarity_aligned:
                return float(OUTPUT_POLARITY.get(endpoint, 1))
            return 1.0
        log_s, _ = self._log_scale_and_bias(endpoint, track)
        return OUTPUT_POLARITY.get(endpoint, 1) * torch.exp(log_s.clamp(-1.5, 1.5))

    def _calibrated_offset(
        self,
        dg: torch.Tensor,
        track=None,
        *,
        allele_repr: torch.Tensor | None = None,
        peptide: str | None = None,
    ) -> torch.Tensor:
        extra = torch.zeros((), device=dg.device, dtype=dg.dtype)
        if self.head_mode != "monotone_calibrated" or track is None:
            return extra
        if allele_repr is not None and hasattr(self, "allele_method_weights"):
            ar = allele_repr.to(device=dg.device, dtype=dg.dtype)
            for axis in ("mechanism", "detector"):
                val = getattr(track, axis, None)
                axis_weights = cast(nn.ParameterDict, self.allele_method_weights[axis])
                if val is not None and val in axis_weights:
                    w = axis_weights[val].to(device=dg.device, dtype=dg.dtype)
                    extra = extra + torch.dot(w, ar)
        if peptide and hasattr(self, "pep_artifact_weights"):
            phi = torch.tensor(peptide_biophys_25(peptide), device=dg.device, dtype=dg.dtype)
            for axis in AXES[1:]:
                val = getattr(track, axis, None)
                axis_weights = cast(nn.ParameterDict, self.pep_artifact_weights[axis])
                if val is not None and val in axis_weights:
                    w = axis_weights[val].to(device=dg.device, dtype=dg.dtype)
                    extra = extra + torch.dot(w, phi)
        return extra

    def _monotone_affine(
        self,
        dg: torch.Tensor,
        endpoint: str,
        track=None,
        *,
        allele_repr: torch.Tensor | None = None,
        peptide: str | None = None,
    ) -> torch.Tensor:
        log_s, bias = self._log_scale_and_bias(endpoint, track)
        scale = torch.exp(log_s.clamp(-1.5, 1.5))
        extra = self._calibrated_offset(dg, track, allele_repr=allele_repr, peptide=peptide)
        return OUTPUT_POLARITY.get(endpoint, 1) * (scale * dg + bias + extra)

    def artifact_l2_penalty(self) -> torch.Tensor:
        """L2 regularization penalty on peptide x assay artifact & allele-method weights."""
        if self.head_mode != "monotone_calibrated":
            return torch.zeros(())
        terms = [
            p.square().sum()
            for group in (self.pep_artifact_weights, self.allele_method_weights)
            for axis_dict in group.values()
            for p in cast(nn.ParameterDict, axis_dict).values()
        ]
        if not terms:
            return torch.zeros(())
        return torch.stack(terms).sum()

    def score(
        self,
        hidden,
        endpoint,
        track=None,
        *,
        direct_dg=None,
        allele_repr=None,
        peptide=None,
    ):
        if self.head_mode in ("monotone_scalar", "monotone_calibrated"):
            assert self.decoder is not None
            dg = self.decoder(hidden).squeeze(-1)
            if direct_dg is not None:
                dg = dg + direct_dg.to(dtype=dg.dtype)
            return self._monotone_affine(
                dg,
                endpoint,
                track,
                allele_repr=allele_repr,
                peptide=peptide,
            )
        vectors = [hidden]
        for axis in AXES:
            value = endpoint if axis == "endpoint" else getattr(track, axis, None)
            vector = (
                cast(nn.ParameterDict, self.factors[axis])[value]
                if value is not None
                else hidden.new_zeros(self.embedding_dim)
            )
            vectors.append(vector.expand(*hidden.shape[:-1], self.embedding_dim))
        assert self.decoder is not None
        value = self.decoder(torch.cat(vectors, dim=-1)).squeeze(-1)
        out = OUTPUT_POLARITY.get(endpoint, 1) * value
        if direct_dg is not None:
            dg_sign = (
                float(OUTPUT_POLARITY.get(endpoint, 1)) if self.direct_dg_polarity_aligned else 1.0
            )
            out = out + dg_sign * direct_dg.to(dtype=out.dtype)
        return out

    def forward(
        self,
        hidden,
        endpoint,
        *,
        direct_dg=None,
        allele_repr=None,
        peptide=None,
        only_track=None,
    ):
        endpoint_tracks = (
            [only_track]
            if only_track is not None
            else [track for track in self.tracks if track.endpoint == endpoint]
        )
        if not endpoint_tracks:
            return {}
        if self.head_mode in ("monotone_scalar", "monotone_calibrated"):
            assert self.decoder is not None
            dg = self.decoder(hidden).squeeze(-1)
            if direct_dg is not None:
                dg = dg + direct_dg.to(dtype=dg.dtype)
            return {
                track.key: self._monotone_affine(
                    dg,
                    endpoint,
                    track,
                    allele_repr=allele_repr,
                    peptide=peptide,
                )
                for track in endpoint_tracks
            }
        if torch.is_grad_enabled() or len(endpoint_tracks) == 1:
            return {
                track.key: self.score(hidden, endpoint, track, direct_dg=direct_dg)
                for track in endpoint_tracks
            }
        ep_vec = cast(nn.ParameterDict, self.factors["endpoint"])[endpoint]
        prep_factors = cast(nn.ParameterDict, self.factors["preparation"])
        mech_factors = cast(nn.ParameterDict, self.factors["mechanism"])
        det_factors = cast(nn.ParameterDict, self.factors["detector"])
        track_vecs = torch.stack(
            [
                torch.cat(
                    [
                        ep_vec,
                        prep_factors[track.preparation],
                        mech_factors[track.mechanism],
                        det_factors[track.detector],
                    ],
                    dim=-1,
                )
                for track in endpoint_tracks
            ],
            dim=0,
        )
        t_count = len(endpoint_tracks)
        h_exp = hidden.unsqueeze(0).expand(t_count, *hidden.shape)
        tv_exp = track_vecs.view(t_count, *((1,) * (hidden.ndim - 1)), track_vecs.shape[-1]).expand(
            t_count, *hidden.shape[:-1], track_vecs.shape[-1]
        )
        assert self.decoder is not None
        values = self.decoder(torch.cat([h_exp, tv_exp], dim=-1)).squeeze(-1)
        polarity = OUTPUT_POLARITY.get(endpoint, 1)
        if polarity != 1:
            values = polarity * values
        if direct_dg is not None:
            dg_sign = float(polarity) if self.direct_dg_polarity_aligned else 1.0
            values = values + dg_sign * direct_dg.to(dtype=values.dtype).unsqueeze(0)
        return {track.key: values[idx] for idx, track in enumerate(endpoint_tracks)}

    def score_from_dg(
        self,
        dg: torch.Tensor,
        endpoint: str,
        track=None,
        *,
        allele_repr=None,
        peptide=None,
    ) -> torch.Tensor:
        """Map an externally computed physical free-energy latent `dg` to an assay readout."""
        return self._monotone_affine(
            dg,
            endpoint,
            track,
            allele_repr=allele_repr,
            peptide=peptide,
        )

    def forward_from_dg(
        self,
        dg: torch.Tensor,
        endpoint: str,
        *,
        allele_repr=None,
        peptide=None,
        only_track=None,
    ) -> dict[str, torch.Tensor]:
        endpoint_tracks = (
            [only_track]
            if only_track is not None
            else [track for track in self.tracks if track.endpoint == endpoint]
        )
        if not endpoint_tracks:
            return {}
        return {
            track.key: self._monotone_affine(
                dg,
                endpoint,
                track,
                allele_repr=allele_repr,
                peptide=peptide,
            )
            for track in endpoint_tracks
        }

    def dependencies(self, endpoint):
        names = (
            {f"assay_layer.decoder.{name}" for name, _ in self.decoder.named_parameters()}
            if self.decoder is not None
            else set()
        )
        if self.head_mode in ("monotone_scalar", "monotone_calibrated"):
            names.add(f"assay_layer.scale_factors.endpoint.{endpoint}")
            names.add(f"assay_layer.bias_factors.endpoint.{endpoint}")
            for track in self.tracks:
                if track.endpoint == endpoint:
                    for axis in AXES:
                        names.add(f"assay_layer.scale_factors.{axis}.{getattr(track, axis)}")
                        names.add(f"assay_layer.bias_factors.{axis}.{getattr(track, axis)}")
                    if self.head_mode == "monotone_calibrated":
                        for axis in ("mechanism", "detector"):
                            names.add(
                                f"assay_layer.allele_method_weights.{axis}.{getattr(track, axis)}"
                            )
                        for axis in AXES[1:]:
                            names.add(
                                f"assay_layer.pep_artifact_weights.{axis}.{getattr(track, axis)}"
                            )
            return names
        names.add(f"assay_layer.factors.endpoint.{endpoint}")
        for track in self.tracks:
            if track.endpoint == endpoint:
                names.update(f"assay_layer.factors.{axis}.{getattr(track, axis)}" for axis in AXES)
        return names

    def trained(self, track, evidence):
        names = (
            {f"assay_layer.decoder.{name}" for name, _ in self.decoder.named_parameters()}
            if self.decoder is not None
            else set()
        )
        if self.head_mode in ("monotone_scalar", "monotone_calibrated"):
            for axis in AXES:
                names.add(f"assay_layer.scale_factors.{axis}.{getattr(track, axis)}")
                names.add(f"assay_layer.bias_factors.{axis}.{getattr(track, axis)}")
        else:
            names.update(f"assay_layer.factors.{axis}.{getattr(track, axis)}" for axis in AXES)
        return all(name in evidence and bool(evidence[name].any()) for name in names)
