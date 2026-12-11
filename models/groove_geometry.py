"""Continuous allele-conditioned groove geometry & unified register enumeration.

Replaces the brittle binary Class I / Class II register split with a continuous physical
model learned directly from the MHC groove sequence `(groove1, groove2)`:
  - `open_n` in (0, 1): N-terminal groove openness (closed A-pocket vs. open HLA-F / Class II)
  - `open_c` in (0, 1): C-terminal groove openness (closed F-pocket vs Tyr84-swing C-ext / Class II)
  - `pref_core_len` in [8, 12]: allele-preferred binding core length
  - `bulge_stiffness` > 0: energetic penalty per residue of core-length deviation from preferred len
  - `reg_beta_scale` in [0.5, 4.0]: learned allele-conditioned thermodynamic pooling sharpness

For any candidate register `r = (start, core)` with N-overhang `n_ext = start` and
C-overhang `c_ext = L - start - len(core)`:
  1. Closed-end steric clash energy penalizes slide-through proportional to `(1 - open_n)`
     on the N-side and `(1 - open_c)` on the C-side (additive in physical `log10(nM)` ΔG units).
  2. PFR sequence features on the N-side are gated by `open_n`, and C-side PFR features are
     gated by `open_c`, so PFR sequence plays a role ONLY when the groove is open enough on
     that side to admit a protruding flanking residue.
"""

from __future__ import annotations

from functools import lru_cache
import math

import torch
from torch import nn
from torch.nn import functional as F


@lru_cache(maxsize=65536)
def unified_candidates_cached(
    peptide: str,
) -> tuple[tuple[int, str, tuple[float, float, float]], ...]:
    """Enumerate unified (anchored/bulged + N/C overhang + sliding 9-mer) registers.

    Class-agnostic hypothesis space:
      - `8 <= L <= 15`: includes full-span anchored/bulged register `(0, peptide)`
      - `L >= 9`: includes all sliding 9-mer registers `(s, peptide[s:s+9])`
      - `11 <= L <= 15`: also includes terminal-anchored 10-mer overhang registers
        `(0, peptide[:10])` and `(L-10, peptide[L-10:])`
      - `L < 8`: singleton `(0, peptide)` fallback
    """
    L = len(peptide)
    lp = math.log1p(L)
    if L <= 8:
        return ((0, peptide, (0.0, 0.0, lp)),)
    if L == 9:
        return ((0, peptide, (0.0, 0.0, lp)),)

    out: list[tuple[int, str, tuple[float, float, float]]] = []
    seen: set[tuple[int, int]] = set()

    def _add(start: int, core_len: int) -> None:
        key = (start, core_len)
        if key in seen:
            return
        seen.add(key)
        right = L - start - core_len
        out.append(
            (start, peptide[start : start + core_len], (math.log1p(start), math.log1p(right), lp))
        )

    if L <= 15:
        _add(0, L)
    for s in range(L - 8):
        _add(s, 9)
    if 11 <= L <= 15:
        _add(0, 10)
        _add(L - 10, 10)
    return tuple(out)


def unified_candidates(peptide: str) -> list[tuple[int, str, list[float]]]:
    """Return mutable list of unified candidate registers `(start, core, pfr_features)`."""
    return [(s, c, list(pfr)) for s, c, pfr in unified_candidates_cached(peptide)]


@lru_cache(maxsize=65536)
def unified_candidates_v2_cached(
    peptide: str,
) -> tuple[tuple[int, str, tuple[float, float, float]], ...]:
    """Wave 8B unified variable-core candidate enumeration (class-agnostic, no size splits).

    - Rejects physically invalid oligopeptides (`L < 5`).
    - For `5 <= L <= 15`: includes full-span anchored/bulged core `(0, peptide)`.
    - For `L >= 9`: includes all sliding 9-mer cores `(s, peptide[s:s+9])`.
    - For `9 <= L <= 12`: also includes sliding 8-mer cores `(s, peptide[s:s+8])` so
      8-mer-preferring alleles/species (H-2K^b, HLA-B*18, chicken BF2*04:01) can use an
      8-mer core + overhang on 9-12mers.
    - For `11 <= L <= 15`: also includes terminal-anchored 10-mer overhang cores.
    """
    L = len(peptide)
    if L < 5:
        raise ValueError(f"peptide length must be >= 5 for MHC binding/presentation (got {L})")
    lp = math.log1p(L)
    if L <= 8:
        return ((0, peptide, (0.0, 0.0, lp)),)

    out: list[tuple[int, str, tuple[float, float, float]]] = []
    seen: set[tuple[int, int]] = set()

    def _add(start: int, core_len: int) -> None:
        key = (start, core_len)
        if key in seen:
            return
        seen.add(key)
        right = L - start - core_len
        out.append(
            (start, peptide[start : start + core_len], (math.log1p(start), math.log1p(right), lp))
        )

    if L <= 15:
        _add(0, L)
    for s in range(L - 8):
        _add(s, 9)
    if L <= 12:
        for s in range(L - 7):
            _add(s, 8)
    if 11 <= L <= 15:
        _add(0, 10)
        _add(L - 10, 10)
    return tuple(out)


def unified_candidates_v2(peptide: str) -> list[tuple[int, str, list[float]]]:
    """Return mutable list of Wave 8B unified variable-core registers."""
    return [(s, c, list(pfr)) for s, c, pfr in unified_candidates_v2_cached(peptide)]


class GrooveGeometryModule(nn.Module):
    """Predict per-allele groove openness, core length, stretch/bulge stiffness & sharpness."""

    def __init__(
        self,
        d_model: int,
        *,
        use_topology_hint: bool = True,
        hidden_dim: int = 64,
        asymmetric_stretch_bulge: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.use_topology_hint = bool(use_topology_hint)
        self.asymmetric_stretch_bulge = bool(asymmetric_stretch_bulge)
        in_dim = 2 * self.d_model + (1 if self.use_topology_hint else 0)
        out_proj = nn.Linear(hidden_dim, 5)
        # Near-zero init on readout so warm-start begins smoothly and learns allele specialization
        nn.init.zeros_(out_proj.weight)
        # Initial biases: [open_n_logit, open_c_logit, pref_len_logit, bulge_raw, beta_raw]
        # pref_len = 8 + 4 * sigmoid(logit); sigmoid(-1.0986) = 0.25 -> 9.0 aa
        with torch.no_grad():
            out_proj.bias.copy_(torch.tensor([0.0, 0.0, -1.0986, -1.5, 0.0]))
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            out_proj,
        )
        if self.use_topology_hint:
            # Gentle learnable topology prior on (open_n, open_c, bulge) from same_chain (1=I, 0=II)
            # Initialized so same_chain=1 starts closed-ish (-1.8 -> open~0.14) and same_chain=0
            # starts open-ish (+1.8 -> open~0.86); fully trainable from data!
            self.topo_open_n = nn.Parameter(torch.tensor(-1.8))
            self.topo_open_c = nn.Parameter(torch.tensor(-1.8))
            self.topo_open_bias = nn.Parameter(torch.tensor(1.8))
            self.topo_bulge_shift = nn.Parameter(torch.tensor(-0.6))
            self.topo_beta_shift = nn.Parameter(torch.tensor(0.4))
        # Physical steric clash & bulge energy scales (positive via softplus)
        self.clash_scale_n_raw = nn.Parameter(torch.tensor(-0.85))  # softplus ~ 0.35 log10(nM)
        self.clash_scale_c_raw = nn.Parameter(torch.tensor(-0.85))
        self.clash_step_raw = nn.Parameter(
            torch.tensor(-0.55)
        )  # softplus ~ 0.45 step cost at ext>0
        self.bulge_scale_raw = nn.Parameter(torch.tensor(-1.8))  # softplus ~ 0.15
        if self.asymmetric_stretch_bulge:
            # Separate allele-conditioned stretch stiffness for short cores (L_core < pref_len).
            # Pulling a backbone taut across the groove is stiffer than bulging into solvent.
            stretch_proj = nn.Linear(hidden_dim, 1)
            nn.init.zeros_(stretch_proj.weight)
            with torch.no_grad():
                stretch_proj.bias.fill_(-0.5)
            self.stretch_head = stretch_proj
            self.stretch_scale_raw = nn.Parameter(torch.tensor(-0.7))  # softplus ~ 0.40 (> bulge)

    def predict_allele_params(
        self,
        enc_g1: torch.Tensor,
        enc_g2: torch.Tensor,
        same_chain: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Predict per-allele geometry tensors for `(..., d_model)` groove embeddings.

        `same_chain`: float tensor `(..., 1)` with `1.0` for single-chain Class I and `0.0`
        for heterodimer Class II (only used when `use_topology_hint=True`).
        """
        if self.use_topology_hint:
            if same_chain is None:
                sc = enc_g1.new_full((*enc_g1.shape[:-1], 1), 0.5)
            else:
                sc = same_chain.to(device=enc_g1.device, dtype=enc_g1.dtype)
                if sc.ndim == enc_g1.ndim - 1:
                    sc = sc.unsqueeze(-1)
            feats = torch.cat([enc_g1, enc_g2, sc], dim=-1)
        else:
            sc = None
            feats = torch.cat([enc_g1, enc_g2], dim=-1)

        # Share trunk hidden representation cleanly between base readout & optional v2 stretch head
        h = self.net[2](self.net[1](self.net[0](feats)))
        raw = self.net[3](h)
        open_n_logit = raw[..., 0]
        open_c_logit = raw[..., 1]
        pref_len_logit = raw[..., 2]
        bulge_raw = raw[..., 3]
        beta_raw = raw[..., 4]

        if self.use_topology_hint and sc is not None:
            sc_s = sc.squeeze(-1)
            open_n_logit = open_n_logit + self.topo_open_bias + sc_s * (2.0 * self.topo_open_n)
            open_c_logit = open_c_logit + self.topo_open_bias + sc_s * (2.0 * self.topo_open_c)
            bulge_raw = bulge_raw + (1.0 - sc_s) * (-self.topo_bulge_shift)
            beta_raw = beta_raw + (1.0 - sc_s) * self.topo_beta_shift

        open_n = torch.sigmoid(open_n_logit)
        open_c = torch.sigmoid(open_c_logit)
        pref_core_len = 8.0 + 4.0 * torch.sigmoid(pref_len_logit)
        bulge_stiffness = F.softplus(self.bulge_scale_raw) * F.softplus(bulge_raw)
        # reg_beta_scale in (0.5, 4.0), centered near 1.0 at beta_raw=0 (Class II starts ~1.3-1.5x)
        reg_beta_scale = 0.5 + 3.5 * torch.sigmoid(beta_raw - 1.7918)
        out: dict[str, torch.Tensor] = {
            "open_n": open_n,
            "open_c": open_c,
            "pref_core_len": pref_core_len,
            "bulge_stiffness": bulge_stiffness,
            "reg_beta_scale": reg_beta_scale,
        }
        if self.asymmetric_stretch_bulge:
            stretch_raw = self.stretch_head(h).squeeze(-1)
            out["stretch_stiffness"] = F.softplus(self.stretch_scale_raw) * F.softplus(stretch_raw)
        else:
            out["stretch_stiffness"] = bulge_stiffness
        return out

    def register_energy_delta(
        self,
        params: dict[str, torch.Tensor],
        n_ext: torch.Tensor,
        c_ext: torch.Tensor,
        core_len: torch.Tensor,
    ) -> torch.Tensor:
        """Compute additive ΔG penalty (positive = weaker binding, log10 nM units) per register.

        All inputs are broadcastable tensors (`[R]` or `[M]`).
        - Strictly 0 clash when `n_ext == 0` / `c_ext == 0`, or when `open_n == 1` / `open_c == 1`.
        - Strictly 0 stretch/bulge penalty when `core_len == pref_core_len`.
        - When `asymmetric_stretch_bulge=True`, applies distinct stiffness to taut stretching
          (`core_len < pref_core_len`) vs. solvent bulging (`core_len > pref_core_len`).
        """
        alpha_n = F.softplus(self.clash_scale_n_raw)
        alpha_c = F.softplus(self.clash_scale_c_raw)
        w_step = F.softplus(self.clash_step_raw)

        has_n = (n_ext > 0).to(dtype=n_ext.dtype)
        has_c = (c_ext > 0).to(dtype=c_ext.dtype)
        phi_n = has_n * w_step + torch.log1p(n_ext.clamp_min(0.0))
        phi_c = has_c * w_step + torch.log1p(c_ext.clamp_min(0.0))

        clash_n = alpha_n * (1.0 - params["open_n"]) * phi_n
        clash_c = alpha_c * (1.0 - params["open_c"]) * phi_c

        base_sp = math.log1p(math.exp(-0.5))
        if self.asymmetric_stretch_bulge:
            diff_bulge = (core_len - params["pref_core_len"]).clamp_min(0.0)
            diff_stretch = (params["pref_core_len"] - core_len).clamp_min(0.0)
            psi_bulge = (F.softplus(diff_bulge - 0.5) - base_sp).clamp_min(0.0)
            psi_stretch = (F.softplus(diff_stretch - 0.5) - base_sp).clamp_min(0.0)
            geom_pen = (
                params["bulge_stiffness"] * psi_bulge + params["stretch_stiffness"] * psi_stretch
            )
        else:
            diff = (core_len - params["pref_core_len"]).abs()
            psi_bulge = (F.softplus(diff - 0.5) - base_sp).clamp_min(0.0)
            geom_pen = params["bulge_stiffness"] * psi_bulge
        return clash_n + clash_c + geom_pen
