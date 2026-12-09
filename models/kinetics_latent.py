"""Physics-coupled pMHC thermodynamic & kinetic core (Presto v5.0).

Replaces independent unconstrained linear heads (`kon`, `koff`, `half_life`, `td50`) and
one-way detached `stability_dg_coupling` with a single bidirectional physical core over
two assay-free intrinsic latents per register:

  1. Intrinsic dissociation rate ``log10_koff`` (in ``1/s``, centered at ``-3.5``),
  2. Diffusion-bounded association rate ``log10_kon`` (in ``1/(M*s)``, smoothly bounded
     inside ``[1.5, 7.5]`` around ``4.0`` with weak quadratic anchor penalty).

From those two scalars, all five physical pMHC measurements derive analytically before
assay/method/study offsets:

  - Equilibrium affinity (nM):   ``log10_kd = log10_koff - log10_kon + 9.0 (+ delta_coop)``
  - Kinetic half-life (min):     ``log10_hl = log10(ln(2) / 60) - log10_koff``
                                 ``         = -1.9373059 - log10_koff``
  - Thermal melting (Td50, C):   ``td50 = Tm0(allele) - softplus(alpha_T) * log10_kd``
                                 ``                   + softplus(beta_T)  * log10_hl``

Persistent `(mean, std)` buffers mirror training `TargetScale` statistics so outputs remain
100% compatible with existing standardized losses and `TargetScale.decode()` (exact physical
identities hold to floating-point precision after decoding).
"""

from __future__ import annotations

import hashlib
import math
from typing import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.assay_measurement import AXES as ASSAY_AXES, observation_method
from ..data.modular import Observation, TargetScale
from .imgt_groove import IMGTPocketScalarOffset, POCKET_SLOT_SCHEME_UNION46

LOG10_LN2_OVER_60 = math.log10(math.log(2.0) / 60.0)  # -1.937305917...

BIOPHYSICS_ENDPOINTS: tuple[str, ...] = (
    "ic50",
    "kd",
    "ec50",
    "kd_via_ic50",
    "kd_via_ec50",
    "koff",
    "kon",
    "half_life",
    "td50",
)

KINETIC_ENDPOINTS: frozenset[str] = frozenset({"koff", "kon", "half_life", "td50"})

# Canonical physiological (mean, std) defaults used prior to `set_target_scales(scales)`.
DEFAULT_PHYS_SCALES: dict[str, tuple[float, float]] = {
    "ic50": (2.5, 1.5),
    "kd": (2.5, 1.5),
    "ec50": (2.5, 1.5),
    "kd_via_ic50": (2.5, 1.5),
    "kd_via_ec50": (2.5, 1.5),
    "koff": (-3.5, 1.2),
    "kon": (4.0, 1.0),
    "half_life": (2.0, 1.0),
    "td50": (52.0, 10.0),
}


def _study_bucket(study_id: str | None, n_buckets: int = 256) -> int:
    if not study_id:
        return 0
    digest = hashlib.blake2b(str(study_id).encode("utf-8"), digest_size=4).digest()
    return 1 + (int.from_bytes(digest, "little") % (n_buckets - 1))


class PMHCBiophysicsCore(nn.Module):
    """Bidirectional physics-coupled kinetic/thermodynamic latent head for pMHC registers."""

    def __init__(
        self,
        d_model: int,
        *,
        mhc_classes: tuple[str, ...] = ("I", "II"),
        pocket_slot_scheme: str = POCKET_SLOT_SCHEME_UNION46,
        soft_coop: bool = False,
        mlp_koff_head: bool = False,
        kon_center: float = 4.0,
        kon_half_range: float = 3.0,
        koff_center: float = -3.5,
        use_study_offset: bool = True,
        study_buckets: int = 256,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.mhc_classes = tuple(mhc_classes)
        self.soft_coop = bool(soft_coop)
        self.mlp_koff_head = bool(mlp_koff_head)
        self.kon_center = float(kon_center)
        self.kon_half_range = float(kon_half_range)
        self.koff_center = float(koff_center)
        self.use_study_offset = bool(use_study_offset)
        self.study_buckets = int(study_buckets)

        # Primary intrinsic rate predictors over post-interaction register representation h_r.
        self.koff_head: nn.Module = (
            nn.Sequential(
                nn.Linear(self.d_model, self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, 1),
            )
            if self.mlp_koff_head
            else nn.Linear(self.d_model, 1)
        )
        self.kon_head = nn.Linear(self.d_model, 1)
        nn.init.zeros_(self.kon_head.weight)
        nn.init.zeros_(self.kon_head.bias)

        # Zero-init pocket-to-kon residual coupling (allows slow/fast association conformers).
        self.kon_pocket_scale = nn.Parameter(torch.zeros(()))

        # Optional L2-shrunk cooperative slack between (koff - kon + 9) and equilibrium log10_kd.
        if self.soft_coop:
            self.coop_head = nn.Linear(self.d_model, 1)
            nn.init.zeros_(self.coop_head.weight)
            nn.init.zeros_(self.coop_head.bias)

        # Td50 = Tm0(allele) - softplus(alpha_T)*log10_kd + softplus(beta_T)*log10_hl
        self.tm0_base = nn.ParameterDict(
            {
                cls: nn.Parameter(torch.tensor(52.0 if cls == "I" else 65.0))
                for cls in self.mhc_classes
            }
        )
        self.tm0_pocket = IMGTPocketScalarOffset(
            pocket_slot_scheme=pocket_slot_scheme,
        )
        # softplus(0.5) ~= 0.97 C per log10 unit; small positive initial coupling.
        self.td50_alpha_raw = nn.Parameter(torch.tensor(0.5))
        self.td50_beta_raw = nn.Parameter(torch.tensor(0.5))

        # Unified assay-method offsets & softly pinned physical slopes for kinetics.
        method_keys = [
            f"{axis}_{val}"
            for axis, vocab in ASSAY_AXES.items()
            for val in vocab
            if val != "unknown"
        ]
        self.kinetic_method_offset = nn.ModuleDict(
            {
                ep: nn.ParameterDict({k: nn.Parameter(torch.zeros(())) for k in method_keys})
                for ep in ("half_life", "koff", "kon", "td50")
            }
        )
        self.kinetic_endpoint_bias = nn.ParameterDict(
            {ep: nn.Parameter(torch.zeros(())) for ep in ("half_life", "koff", "kon", "td50")}
        )
        self.kinetic_log_scale = nn.ParameterDict(
            {ep: nn.Parameter(torch.zeros(())) for ep in ("half_life", "koff", "kon", "td50")}
        )
        self.kinetic_class_offset = nn.ParameterDict(
            {
                f"{ep}__{cls}": nn.Parameter(torch.zeros(()))
                for ep in ("half_life", "koff", "kon", "td50")
                for cls in self.mhc_classes
            }
        )

        # Training-only L2-regularized study offset (exact 0.0 at inference) to absorb unannotated
        # 25 C vs 37 C Arrhenius study shifts without polluting intrinsic log10_koff.
        if self.use_study_offset:
            self.study_offset = nn.Embedding(self.study_buckets, 1)
            nn.init.zeros_(self.study_offset.weight)

        # Persistent TargetScale mirrors so decode(encode(phys)) == phys identically.
        self._ep_to_idx = {ep: i for i, ep in enumerate(BIOPHYSICS_ENDPOINTS)}
        init_means = torch.tensor(
            [DEFAULT_PHYS_SCALES[ep][0] for ep in BIOPHYSICS_ENDPOINTS], dtype=torch.float32
        )
        init_stds = torch.tensor(
            [DEFAULT_PHYS_SCALES[ep][1] for ep in BIOPHYSICS_ENDPOINTS], dtype=torch.float32
        )
        self.scale_means: torch.Tensor
        self.scale_stds: torch.Tensor
        self.register_buffer("scale_means", init_means, persistent=True)
        self.register_buffer("scale_stds", init_stds, persistent=True)

    def set_target_scales(self, scales: Mapping[str, TargetScale]) -> None:
        """Synchronize persistent standardization buffers from fitted training TargetScales."""
        with torch.no_grad():
            for ep, idx in self._ep_to_idx.items():
                sc = scales.get(ep)
                if sc is not None:
                    self.scale_means[idx] = float(sc.mean)
                    self.scale_stds[idx] = max(1e-6, float(sc.scale))

    def encode_physical(self, endpoint: str, phys: torch.Tensor) -> torch.Tensor:
        """Convert physical-unit prediction into standardized TargetScale space."""
        idx = self._ep_to_idx.get(endpoint)
        if idx is None:
            return phys
        mean = self.scale_means[idx].to(device=phys.device, dtype=phys.dtype)
        std = self.scale_stds[idx].to(device=phys.device, dtype=phys.dtype)
        return (phys - mean) / std

    def intrinsic_latents(
        self,
        hidden: torch.Tensor,
        *,
        direct_dg: torch.Tensor | None = None,
        stability_pb: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute assay-free intrinsic physical latents per register.

        Args:
            hidden: ``(..., d_model)`` post-interaction register representation.
            direct_dg: optional ``(...,)`` pocket free-energy contact term (lower = tighter).
            stability_pb: optional ``(...,)`` kinetic barrier pocket residual (lower = slower koff).

        Returns:
            Dict with keys ``log10_koff`` (1/s), ``log10_kon`` (1/(M*s)), ``log10_kd`` (nM),
            ``log10_half_life`` (min), and optional ``delta_coop`` slack tensor.
        """
        koff = self.koff_center + self.koff_head(hidden).squeeze(-1)
        if direct_dg is not None:
            koff = koff + direct_dg.to(dtype=koff.dtype)
        if stability_pb is not None:
            koff = koff + stability_pb.to(dtype=koff.dtype)

        kon_raw = self.kon_head(hidden).squeeze(-1)
        if stability_pb is not None:
            kon_raw = kon_raw + self.kon_pocket_scale.to(dtype=kon_raw.dtype) * stability_pb.to(
                dtype=kon_raw.dtype
            )
        kon = self.kon_center + self.kon_half_range * torch.tanh(kon_raw / self.kon_half_range)

        log10_kd = koff - kon + 9.0
        log10_hl = LOG10_LN2_OVER_60 - koff
        out: dict[str, torch.Tensor] = {
            "log10_koff": koff,
            "log10_kon": kon,
            "log10_kd": log10_kd,
            "log10_half_life": log10_hl,
        }
        if self.soft_coop:
            delta_coop = self.coop_head(hidden).squeeze(-1)
            out["log10_kd"] = log10_kd + delta_coop
            out["delta_coop"] = delta_coop
        return out

    def intrinsic_td50(
        self,
        latents: Mapping[str, torch.Tensor],
        mhc_class: str,
        tm0_allele_offset: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute assay-free thermal denaturation midpoint Td50 (in C)."""
        log10_kd = latents["log10_kd"]
        log10_hl = latents["log10_half_life"]
        base = self.tm0_base[mhc_class].to(device=log10_kd.device, dtype=log10_kd.dtype)
        if tm0_allele_offset is not None:
            base = base + tm0_allele_offset.to(device=log10_kd.device, dtype=log10_kd.dtype)
        alpha = F.softplus(self.td50_alpha_raw).to(dtype=log10_kd.dtype)
        beta = F.softplus(self.td50_beta_raw).to(dtype=log10_kd.dtype)
        return base - alpha * log10_kd + beta * log10_hl

    def kinetic_method_bias(
        self,
        endpoint: str,
        row: Observation | None,
        mhc_class: str,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Additive assay-method + class + (training-only) study offset in physical units."""
        bias = self.kinetic_endpoint_bias[endpoint].to(device=device, dtype=dtype)
        cls_key = f"{endpoint}__{mhc_class}"
        if cls_key in self.kinetic_class_offset:
            bias = bias + self.kinetic_class_offset[cls_key].to(device=device, dtype=dtype)
        if row is not None:
            method = observation_method(row)
            ep_dict = self.kinetic_method_offset[endpoint]
            assert isinstance(ep_dict, nn.ParameterDict)
            for axis in ASSAY_AXES:
                val = getattr(method, axis, "unknown")
                if val != "unknown":
                    key = f"{axis}_{val}"
                    if key in ep_dict:
                        bias = bias + ep_dict[key].to(device=device, dtype=dtype)
            if self.use_study_offset and self.training:
                prov = row.provenance or {}
                sid = getattr(row, "study_id", None) or prov.get("study_id") or prov.get("pmid")
                b_idx = _study_bucket(sid, self.study_buckets)
                if b_idx > 0:
                    idx_t = torch.tensor(b_idx, dtype=torch.long, device=device)
                    bias = bias + self.study_offset(idx_t).squeeze(-1).to(dtype=dtype)
        return bias

    def predict_kinetic_encoded(
        self,
        endpoint: str,
        latents: Mapping[str, torch.Tensor],
        mhc_class: str,
        *,
        row: Observation | None = None,
        tm0_allele_offset: torch.Tensor | None = None,
        include_assay_offset: bool = True,
    ) -> torch.Tensor:
        """Return TargetScale-encoded prediction for kinetic/thermal endpoints."""
        if endpoint == "half_life":
            phys = latents["log10_half_life"]
        elif endpoint == "koff":
            phys = latents["log10_koff"]
        elif endpoint == "kon":
            phys = latents["log10_kon"]
        elif endpoint == "td50":
            phys = self.intrinsic_td50(latents, mhc_class, tm0_allele_offset=tm0_allele_offset)
        else:
            raise ValueError(f"unsupported kinetic endpoint: {endpoint!r}")
        if include_assay_offset:
            scale = torch.exp(self.kinetic_log_scale[endpoint].clamp(-0.5, 0.5)).to(
                dtype=phys.dtype
            )
            bias = self.kinetic_method_bias(endpoint, row, mhc_class, phys.device, phys.dtype)
            phys = scale * phys + bias
        return self.encode_physical(endpoint, phys)

    def regularization_penalty(
        self,
        latents: Mapping[str, torch.Tensor] | None = None,
        *,
        kon_anchor_weight: float = 1e-3,
        coop_l2_weight: float = 0.05,
        scale_l2_weight: float = 0.05,
        study_l2_weight: float = 0.05,
    ) -> torch.Tensor:
        """Biophysical regularization keeping `kon` bounded & study/coop offsets small."""
        dev = self.scale_means.device
        reg = torch.zeros([], device=dev, dtype=torch.float32)
        if latents is not None and "log10_kon" in latents and kon_anchor_weight > 0:
            reg = reg + float(kon_anchor_weight) * (
                (latents["log10_kon"].float() - self.kon_center).square().mean()
            )
        if latents is not None and latents.get("delta_coop") is not None and coop_l2_weight > 0:
            reg = reg + float(coop_l2_weight) * latents["delta_coop"].float().square().mean()
        if scale_l2_weight > 0:
            scale_terms = [p.float().square() for p in self.kinetic_log_scale.values()]
            if scale_terms:
                reg = reg + float(scale_l2_weight) * torch.stack(scale_terms).sum()
        if self.use_study_offset and study_l2_weight > 0:
            reg = reg + float(study_l2_weight) * self.study_offset.weight.float().square().mean()
        return reg
