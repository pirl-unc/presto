"""Dedicated in-vitro laboratory enzymatic digestion head (isolated from cellular processing).

Separates laboratory proteomics cleavage (trypsin, chymotrypsin, Lys-C, Glu-C, Asp-N, Arg-C)
from endogenous cellular antigen processing (cytosolic 20S proteasome/TAP/ERAP and
endolysosomal cathepsins/legumain).

Biophysical motivation:
  - Bulk LC-MS/MS proteomics datasets (e.g. Bekker-Jensen 2017: 2.05M rows across
    Trypsin/P, Chymotrypsin, Lys-C, Glu-C) provide massive MHC-free supervision for
    peptide LC-MS/MS detectability and ionization (`ms_flyability_logit`).
  - However, their cleavage probabilities reflect in-vitro laboratory proteases (e.g.
    C-terminal K/R for trypsin, K for Lys-C, E/D for Glu-C), NOT endogenous cellular
    proteasome or endolysosomal processing.
  - Giving laboratory digestion its own lightweight scissile-boundary module (~31k params)
    lets bulk proteomics scale 30x to >1.0 full epoch without leaking tryptic K/R cleavage
    gradients into cellular proteasome, TAP, ERAP, or MHC binding modules.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..data.modular import Observation

# Canonical standard 20-AA vocabulary (0..19) + pad/unknown slot (20)
_AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
_PAD_AA_IDX = 20
_LAB_AA_LUT = np.full(256, _PAD_AA_IDX, dtype=np.int64)
for _aa_i, _aa_ch in enumerate(_AA_ORDER):
    _LAB_AA_LUT[ord(_aa_ch)] = _aa_i
    _LAB_AA_LUT[ord(_aa_ch.lower())] = _aa_i

LAB_DIGESTION_ENZYMES: tuple[str, ...] = (
    "unknown",
    "trypsin",
    "chymotrypsin",
    "lysc",
    "gluc",
    "aspn",
    "argc",
)
LAB_DIGESTION_ENZYME_TO_IDX: dict[str, int] = {
    name: idx for idx, name in enumerate(LAB_DIGESTION_ENZYMES)
}
_BOUNDARY_HALF_WINDOW = 4  # P4..P1 | P1'..P4' (8 residues per scissile bond)


def canonicalize_lab_digestion_enzyme(raw: str | None) -> str:
    """Normalize arbitrary laboratory protease strings into ``LAB_DIGESTION_ENZYMES``."""
    if not raw:
        return "unknown"
    s = str(raw).strip().lower()
    if not s or s in ("none", "unknown", "na", "n/a", "null"):
        return "unknown"
    compact = "".join(ch for ch in s if ch.isalnum())
    if "chymotrypsin" in compact:
        return "chymotrypsin"
    if "trypsin" in compact:
        return "trypsin"
    if "lysc" in compact:
        return "lysc"
    if "gluc" in compact or compact in ("v8", "v8protease", "staphylococcalv8"):
        return "gluc"
    if "aspn" in compact:
        return "aspn"
    if "argc" in compact or "clostripain" in compact:
        return "argc"
    return "unknown"


def is_mapp_proteasome_observation(row: Observation) -> bool:
    """True if a bulk/proteomics observation comes from endogenous MAPP proteasome IP."""
    if row.endpoint == "elution_processing_observation":
        return True
    ms = row.context.ms_assay
    if isinstance(ms, Mapping):
        if str(ms.get("prep_protocol") or "").strip().lower() == "mapp_proteasome_ip":
            return True
    elif ms is not None:
        if str(getattr(ms, "prep_protocol", "") or "").strip().lower() == "mapp_proteasome_ip":
            return True
    prov = row.provenance or {}
    raw_prep = str(prov.get("ms_prep_protocol") or "").strip().lower()
    return raw_prep in ("mapp", "mapp_proteasome_ip")


@dataclass(frozen=True)
class CollatedLabDigestionInputs:
    """Pre-tokenized scissile-boundary and missed-cleavage tensors for ``LabDigestionHead``."""

    n_window: torch.Tensor  # (N, 8) int64
    c_window: torch.Tensor  # (N, 8) int64
    internal_tokens: torch.Tensor  # (N, L_int) int64
    internal_lens: torch.Tensor  # (N,) int64
    boundary_flags: torch.Tensor  # (N, 4) float32: [n_term, has_n_flank, c_term, has_c_flank]
    length_feats: torch.Tensor  # (N, 2) float32: [(L-12)/8, log(L)-2.4]
    enzyme_ids: torch.Tensor  # (N,) int64

    def to(
        self,
        device: torch.device | str,
        *,
        non_blocking: bool = False,
    ) -> CollatedLabDigestionInputs:
        return CollatedLabDigestionInputs(
            n_window=self.n_window.to(device=device, non_blocking=non_blocking),
            c_window=self.c_window.to(device=device, non_blocking=non_blocking),
            internal_tokens=self.internal_tokens.to(device=device, non_blocking=non_blocking),
            internal_lens=self.internal_lens.to(device=device, non_blocking=non_blocking),
            boundary_flags=self.boundary_flags.to(device=device, non_blocking=non_blocking),
            length_feats=self.length_feats.to(device=device, non_blocking=non_blocking),
            enzyme_ids=self.enzyme_ids.to(device=device, non_blocking=non_blocking),
        )


def collate_lab_digestion_observations(
    rows: Sequence[Observation],
    *,
    enzyme_override: str | None = None,
    pin_memory: bool = False,
) -> CollatedLabDigestionInputs:
    """Pack laboratory protease cleavage inputs for ``rows`` into contiguous numeric tensors."""
    n = len(rows)
    w = _BOUNDARY_HALF_WINDOW
    n_win = np.full((n, 2 * w), _PAD_AA_IDX, dtype=np.int64)
    c_win = np.full((n, 2 * w), _PAD_AA_IDX, dtype=np.int64)
    flags = np.zeros((n, 4), dtype=np.float32)
    len_feats = np.zeros((n, 2), dtype=np.float32)
    enz_ids = np.zeros((n,), dtype=np.int64)
    int_lens = np.zeros((n,), dtype=np.int64)

    max_int = 1
    for row in rows:
        li = max(0, len(row.peptide) - 2)
        if li > max_int:
            max_int = li
    int_toks = np.full((n, max_int), _PAD_AA_IDX, dtype=np.int64)

    ov_id = (
        LAB_DIGESTION_ENZYME_TO_IDX[canonicalize_lab_digestion_enzyme(enzyme_override)]
        if enzyme_override is not None
        else None
    )

    for i, row in enumerate(rows):
        pep = row.peptide
        lp = len(pep)
        ctx = row.context
        if ctx.candidate_junctions:
            j0 = ctx.candidate_junctions[0]
            sn = (j0.source_n or "")[-w:]
            sc = (j0.source_c or "")[:w]
            nt = bool(j0.n_terminus)
            ct = bool(j0.c_terminus)
        else:
            sn = (ctx.source_n or "")[-w:]
            sc = (ctx.source_c or "")[:w]
            nt = bool(ctx.n_terminus)
            ct = bool(ctx.c_terminus)

        if sn:
            b_sn = np.frombuffer(sn.encode("ascii"), dtype=np.uint8)
            n_win[i, w - b_sn.size : w] = _LAB_AA_LUT[b_sn]
        if lp > 0:
            b_pep = np.frombuffer(pep.encode("ascii"), dtype=np.uint8)
            k_n = min(w, lp)
            n_win[i, w : w + k_n] = _LAB_AA_LUT[b_pep[:k_n]]
            k_c = min(w, lp)
            c_win[i, w - k_c : w] = _LAB_AA_LUT[b_pep[lp - k_c :]]
            if lp > 2:
                li = lp - 2
                int_toks[i, :li] = _LAB_AA_LUT[b_pep[1 : lp - 1]]
                int_lens[i] = li
        if sc:
            b_sc = np.frombuffer(sc.encode("ascii"), dtype=np.uint8)
            c_win[i, w : w + b_sc.size] = _LAB_AA_LUT[b_sc]

        flags[i, 0] = 1.0 if nt else 0.0
        flags[i, 1] = 1.0 if sn else 0.0
        flags[i, 2] = 1.0 if ct else 0.0
        flags[i, 3] = 1.0 if sc else 0.0
        len_feats[i, 0] = (float(lp) - 12.0) / 8.0
        len_feats[i, 1] = math.log(max(float(lp), 1.0)) - 2.4

        if ov_id is not None:
            enz_ids[i] = ov_id
        else:
            enz_ids[i] = LAB_DIGESTION_ENZYME_TO_IDX[canonicalize_lab_digestion_enzyme(ctx.enzyme)]

    out = CollatedLabDigestionInputs(
        n_window=torch.from_numpy(n_win),
        c_window=torch.from_numpy(c_win),
        internal_tokens=torch.from_numpy(int_toks),
        internal_lens=torch.from_numpy(int_lens),
        boundary_flags=torch.from_numpy(flags),
        length_feats=torch.from_numpy(len_feats),
        enzyme_ids=torch.from_numpy(enz_ids),
    )
    if pin_memory and torch.cuda.is_available():
        out = CollatedLabDigestionInputs(
            n_window=out.n_window.pin_memory(),
            c_window=out.c_window.pin_memory(),
            internal_tokens=out.internal_tokens.pin_memory(),
            internal_lens=out.internal_lens.pin_memory(),
            boundary_flags=out.boundary_flags.pin_memory(),
            length_feats=out.length_feats.pin_memory(),
            enzyme_ids=out.enzyme_ids.pin_memory(),
        )
    return out


class LabDigestionHead(nn.Module):
    """Lightweight enzyme-conditioned laboratory protease cleavage predictor (~31k params).

    Predicts ``(lab_digest_mu, lab_digest_logvar)`` solely from N/C scissile-bond windows
    (``P4..P1 | P1'..P4'``), internal missed-cleavage motifs, peptide length, and laboratory
    protease identity — with zero shared weights with cellular antigen processing or MHC binding.
    """

    def __init__(
        self,
        *,
        d_aa: int = 16,
        d_enzyme: int = 32,
        d_hidden: int = 64,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_aa = int(d_aa)
        self.d_enzyme = int(d_enzyme)
        self.d_hidden = int(d_hidden)

        self.aa_emb = nn.Embedding(21, self.d_aa, padding_idx=_PAD_AA_IDX)
        self.enzyme_emb = nn.Embedding(len(LAB_DIGESTION_ENZYMES), self.d_enzyme)
        self.internal_conv = nn.Conv1d(self.d_aa, 32, kernel_size=3, padding=1)

        in_dim = (2 * _BOUNDARY_HALF_WINDOW * self.d_aa) * 2 + 64 + 4 + 2
        self.feat_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, self.d_hidden),
            nn.GELU(),
        )
        self.enz_gamma = nn.Linear(self.d_enzyme, self.d_hidden)
        self.enz_beta = nn.Linear(self.d_enzyme, self.d_hidden)
        self.out_mlp = nn.Sequential(
            nn.LayerNorm(self.d_hidden),
            nn.Dropout(float(dropout)),
            nn.Linear(self.d_hidden, self.d_hidden),
            nn.GELU(),
            nn.Linear(self.d_hidden, 2),
        )
        # Initialize log_var output row near zero for calm initial uncertainty
        out_lin = self.out_mlp[-1]
        if isinstance(out_lin, nn.Linear):
            nn.init.zeros_(out_lin.weight[1])
            nn.init.zeros_(out_lin.bias)

    def encode_sequence_features(
        self,
        inputs: CollatedLabDigestionInputs,
        *,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Compute enzyme-independent boundary + missed-cleavage hidden vector ``(N, H)``."""
        n_e = self.aa_emb(inputs.n_window).to(dtype=dtype).flatten(1)
        c_e = self.aa_emb(inputs.c_window).to(dtype=dtype).flatten(1)

        int_e = self.aa_emb(inputs.internal_tokens).to(dtype=dtype).transpose(1, 2)
        int_h = F.gelu(self.internal_conv(int_e)).transpose(1, 2)  # (N, L_int, 32)
        l_int = int_h.size(1)
        pos = torch.arange(l_int, device=int_h.device).unsqueeze(0)
        int_mask = pos < inputs.internal_lens.unsqueeze(1)
        int_mask_f = int_mask.to(dtype=dtype).unsqueeze(-1)
        int_mean = (int_h * int_mask_f).sum(dim=1) / inputs.internal_lens.clamp_min(1).to(
            dtype=dtype
        ).unsqueeze(-1)
        int_max = int_h.masked_fill(~int_mask.unsqueeze(-1), -1e4).max(dim=1).values
        int_max = int_max * (inputs.internal_lens > 0).to(dtype=dtype).unsqueeze(-1)

        feats = torch.cat(
            [
                n_e,
                c_e,
                int_mean,
                int_max,
                inputs.boundary_flags.to(dtype=dtype),
                inputs.length_feats.to(dtype=dtype),
            ],
            dim=-1,
        )
        return self.feat_proj(feats)

    def readout_for_enzyme_ids(
        self,
        seq_hidden: torch.Tensor,
        enzyme_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply enzyme FiLM modulation and return ``(mu, log_var)``."""
        dt = seq_hidden.dtype
        ez = self.enzyme_emb(enzyme_ids).to(dtype=dt)
        gamma = torch.tanh(self.enz_gamma(ez))
        beta = self.enz_beta(ez)
        h = seq_hidden * (1.0 + gamma) + beta
        raw = self.out_mlp(h)
        mu = raw[..., 0]
        log_var = 2.0 * torch.tanh(raw[..., 1] / 2.0)
        return mu, log_var

    def forward_tensors(
        self,
        inputs: CollatedLabDigestionInputs,
        *,
        dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure-tensor forward pass (zero Python per-row overhead on GPU thread)."""
        dt = dtype if dtype is not None else self.aa_emb.weight.dtype
        seq_h = self.encode_sequence_features(inputs, dtype=dt)
        return self.readout_for_enzyme_ids(seq_h, inputs.enzyme_ids)

    def forward_observations(
        self,
        rows: Sequence[Observation],
        *,
        device: torch.device,
        dtype: torch.dtype,
        enzyme_override: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convenience wrapper for ``Observation`` sequences (eval / ``forward_batch``)."""
        if not rows:
            z0 = torch.zeros((0,), device=device, dtype=dtype)
            return z0, z0
        coll = collate_lab_digestion_observations(rows, enzyme_override=enzyme_override).to(
            device=device, non_blocking=True
        )
        return self.forward_tensors(coll, dtype=dtype)

    def score_all_enzymes(
        self,
        rows: Sequence[Observation],
        enzyme_names: Sequence[str],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return ``(N, E)`` cleavage logits across ``enzyme_names`` for enzyme-contrast loss."""
        coll = collate_lab_digestion_observations(rows).to(device=device, non_blocking=True)
        seq_h = self.encode_sequence_features(coll, dtype=dtype)  # (N, H)
        n_rows = seq_h.size(0)
        n_enz = len(enzyme_names)
        ez_ids = torch.tensor(
            [
                LAB_DIGESTION_ENZYME_TO_IDX[canonicalize_lab_digestion_enzyme(e)]
                for e in enzyme_names
            ],
            dtype=torch.long,
            device=device,
        )
        seq_exp = seq_h.unsqueeze(1).expand(n_rows, n_enz, self.d_hidden)
        ez_exp = ez_ids.unsqueeze(0).expand(n_rows, n_enz)
        mu, _ = self.readout_for_enzyme_ids(seq_exp, ez_exp)
        return mu


__all__ = [
    "CollatedLabDigestionInputs",
    "LAB_DIGESTION_ENZYMES",
    "LAB_DIGESTION_ENZYME_TO_IDX",
    "LabDigestionHead",
    "canonicalize_lab_digestion_enzyme",
    "collate_lab_digestion_observations",
    "is_mapp_proteasome_observation",
]
