"""Multi-scale 12-AA junction cleavage CNN, elution MS alkylation delta, and cut-boundary digest.

Designed from local mechanistic probes & focal experiments (Presto-Omni v3.2):
  1. `JunctionCleavageCNN`: Multi-scale (k=3, 5, 7) 1D CNN over 12 exterior flank + 6 interior
     peptide residues at both N- and C-cleavage junctions, with separate Class I (proteasome /
     TAP / ERAP) and Class II (cathepsin / legumain / endosomal) zero-init readouts. Structurally
     focused on cleavage/trimming boundaries rather than whole-peptide LC-MS composition.
  2. `ElutionMSAlkylationHead`: Separates universal LC-MS/MS peptide flyability (`ms_biophys`,
     shared by Bulk Proteomics and HLA Elution) from un-alkylated HLA-elution MS bias
     (`elution_delta`, active ONLY on `elution_observation`). Bulk proteomics (Bekker-Jensen)
     reduces/alkylates Cys with DTT+IAA so Cys flies cleanly, whereas HLA elution leaves Cys
     un-alkylated (oxidizing/disulfide-bridging). Modeling `elution_delta` on peptide AA
     composition absorbs the free-Cys MS drop-off cleanly out of `processing` without stealing
     flank cleavage or fighting Bulk MS.
  3. `BoundaryDigestHead`: Restricts `bulk_observation.digest` to enzyme identity, preparation
     covariates, terminus flags, and the 4 exact cleavage-boundary residues (`N-1, P1, P_last,
     C+1`), preventing `digest` from absorbing enzyme-invariant peptide MS flyability that
     belongs in `ms_response`.
"""

from __future__ import annotations

from functools import lru_cache
import math
from typing import cast

import torch
from torch import nn
from torch.nn import functional as F

_AA20 = "ACDEFGHIKLMNPQRSTVWY"
_AA_TO_ID: dict[str, int] = {aa: idx for idx, aa in enumerate(_AA20)}
_PAD_ID = 20
_UNK_ID = 21
_VOCAB = 22

FLANK_W = 12
INT_W = 6
JUNC_LEN = FLANK_W + INT_W  # 18 tokens per cleavage junction
MS_COMP_DIM = 25
_LENGTH_RBFS = (
    (8.0, 1.2),
    (9.0, 1.0),
    (10.0, 1.2),
    (11.5, 1.5),
    (14.0, 2.0),
    (17.0, 2.5),
    (21.0, 3.5),
)


@lru_cache(maxsize=65536)
def _encode_junction_windows_cached(
    peptide: str,
    source_n: str | None,
    source_c: str | None,
    n_terminus: bool | None,
    c_terminus: bool | None,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]:
    pep = str(peptide).upper()
    n = len(pep)
    sn = str(source_n or "").upper()
    sc = str(source_c or "").upper()

    sn_tail = sn[-FLANK_W:]
    n_ext = [_PAD_ID] * (FLANK_W - len(sn_tail)) + [_AA_TO_ID.get(c, _UNK_ID) for c in sn_tail]
    n_int = [_AA_TO_ID.get(c, _UNK_ID) for c in pep[:INT_W]] + [_PAD_ID] * max(0, INT_W - n)
    n_junc = tuple(n_ext + n_int[:INT_W])

    c_int = [_PAD_ID] * max(0, INT_W - n) + [_AA_TO_ID.get(c, _UNK_ID) for c in pep[-INT_W:]]
    sc_head = sc[:FLANK_W]
    c_ext = [_AA_TO_ID.get(c, _UNK_ID) for c in sc_head] + [_PAD_ID] * (FLANK_W - len(sc_head))
    c_junc = tuple(c_int[-INT_W:] + c_ext)

    rbfs = [math.exp(-0.5 * ((n - center) / sigma) ** 2) for center, sigma in _LENGTH_RBFS]
    j_meta = (
        float(len(sn) > 0),
        float(len(sc) > 0),
        float(bool(n_terminus)),
        float(bool(c_terminus)),
        math.log1p(n) / 3.5,
        *rbfs,
    )
    return n_junc, c_junc, j_meta


def encode_junction_windows(
    peptide: str,
    source_n: str | None,
    source_c: str | None,
    n_terminus: bool | None,
    c_terminus: bool | None,
) -> tuple[list[int], list[int], list[float]]:
    """Encode `(n_junc[18], c_junc[18], j_meta[12])` for one peptide + flanking context."""
    nj, cj, jm = _encode_junction_windows_cached(
        peptide, source_n, source_c, n_terminus, c_terminus
    )
    return list(nj), list(cj), list(jm)


def peptide_ms_composition_features(peptide: str) -> list[float]:
    """Deterministic 25-dim peptide AA composition + oxidation/charge/length LC-MS descriptor."""
    pep = str(peptide).upper()
    n = len(pep)
    counts = [0.0] * 20
    for ch in pep:
        idx = _AA_TO_ID.get(ch)
        if idx is not None:
            counts[idx] += 1.0
    inv_n = 1.0 / max(1, n)
    fracs = [c * inv_n for c in counts]
    n_cys = counts[_AA_TO_ID["C"]]
    n_met = counts[_AA_TO_ID["M"]]
    n_trp = counts[_AA_TO_ID["W"]]
    net_pos = (
        counts[_AA_TO_ID["K"]]
        + counts[_AA_TO_ID["R"]]
        + 0.5 * counts[_AA_TO_ID["H"]]
        - counts[_AA_TO_ID["D"]]
        - counts[_AA_TO_ID["E"]]
    ) * inv_n
    return fracs + [
        min(n_cys, 4.0) / 2.0,
        min(n_met, 4.0) / 2.0,
        min(n_trp, 4.0) / 2.0,
        net_pos,
        math.log1p(n) / 3.5,
    ]


class JunctionCleavageCNN(nn.Module):
    """Multi-scale 1D CNN over 12+6 N- and C-cleavage junctions with zero-init class readouts."""

    def __init__(
        self,
        mhc_classes: tuple[str, ...] = ("I", "II"),
        *,
        d_emb: int = 24,
        d_ch: int = 48,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.mhc_classes = tuple(mhc_classes)
        self.aa_emb = nn.Embedding(_VOCAB, d_emb)
        self.n_pos = nn.Embedding(JUNC_LEN, d_emb)
        self.c_pos = nn.Embedding(JUNC_LEN, d_emb)
        self.n_c3 = nn.Conv1d(d_emb, d_ch, kernel_size=3, padding=1)
        self.n_c5 = nn.Conv1d(d_emb, d_ch, kernel_size=5, padding=2)
        self.n_c7 = nn.Conv1d(d_emb, d_ch // 2, kernel_size=7, padding=3)
        self.c_c3 = nn.Conv1d(d_emb, d_ch, kernel_size=3, padding=1)
        self.c_c5 = nn.Conv1d(d_emb, d_ch, kernel_size=5, padding=2)
        self.c_c7 = nn.Conv1d(d_emb, d_ch // 2, kernel_size=7, padding=3)
        ch_tot = d_ch + d_ch + d_ch // 2
        in_dim = 4 * ch_tot + 12
        self.readout = nn.ModuleDict()
        for cls in self.mhc_classes:
            mlp = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, 128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            out_linear = cast(nn.Linear, mlp[-1])
            nn.init.zeros_(out_linear.weight)
            nn.init.zeros_(out_linear.bias)
            self.readout[cls] = mlp

    def score_tensors(
        self,
        n_junc: torch.Tensor,
        c_junc: torch.Tensor,
        j_meta: torch.Tensor,
        mhc_class: str,
    ) -> torch.Tensor:
        """Vectorized forward on `(B, 18)`, `(B, 18)`, `(B, 12)` -> `(B,)`."""
        pos = torch.arange(JUNC_LEN, device=n_junc.device).unsqueeze(0)
        xn = (self.aa_emb(n_junc) + self.n_pos(pos)).transpose(1, 2)
        xc = (self.aa_emb(c_junc) + self.c_pos(pos)).transpose(1, 2)
        hn = torch.cat([F.gelu(self.n_c3(xn)), F.gelu(self.n_c5(xn)), F.gelu(self.n_c7(xn))], dim=1)
        hc = torch.cat([F.gelu(self.c_c3(xc)), F.gelu(self.c_c5(xc)), F.gelu(self.c_c7(xc))], dim=1)
        n_cut = hn[:, :, FLANK_W - 2 : FLANK_W + 3].mean(dim=2)
        n_max = hn.max(dim=2).values
        c_cut = hc[:, :, INT_W - 3 : INT_W + 2].mean(dim=2)
        c_max = hc.max(dim=2).values
        feat = torch.cat([n_cut, n_max, c_cut, c_max, j_meta], dim=-1)
        return self.readout[mhc_class](feat).squeeze(-1)

    def forward(
        self,
        peptide: str,
        source_n: str | None,
        source_c: str | None,
        n_terminus: bool | None,
        c_terminus: bool | None,
        mhc_class: str,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        nj, cj, jm = encode_junction_windows(peptide, source_n, source_c, n_terminus, c_terminus)
        nj_t = torch.tensor([nj], dtype=torch.long, device=device)
        cj_t = torch.tensor([cj], dtype=torch.long, device=device)
        jm_t = torch.tensor([jm], dtype=dtype, device=device)
        return self.score_tensors(nj_t, cj_t, jm_t, mhc_class).squeeze(0)


class ElutionMSAlkylationHead(nn.Module):
    """Composition-only LC-MS biophysical residual + un-alkylated HLA-elution MS delta.

    Both final linear layers are zero-initialized -> exact `0.0` step-0 warm-start perturbation.
    `elution_delta` is added ONLY on `elution_observation` (not IAA-alkylated `bulk_observation`).
    """

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.biophys = nn.Sequential(
            nn.LayerNorm(MS_COMP_DIM),
            nn.Linear(MS_COMP_DIM, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        self.elution_delta = nn.Sequential(
            nn.LayerNorm(MS_COMP_DIM),
            nn.Linear(MS_COMP_DIM, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        biophys_out = cast(nn.Linear, self.biophys[-1])
        elution_delta_out = cast(nn.Linear, self.elution_delta[-1])
        nn.init.zeros_(biophys_out.weight)
        nn.init.zeros_(biophys_out.bias)
        nn.init.zeros_(elution_delta_out.weight)
        nn.init.zeros_(elution_delta_out.bias)

    def forward(
        self,
        peptide: str,
        *,
        is_elution: bool,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(total_ms_delta, elution_only_delta)` scalars."""
        comp = torch.tensor(peptide_ms_composition_features(peptide), dtype=dtype, device=device)
        bio = self.biophys(comp).squeeze(-1)
        if is_elution:
            elut_d = self.elution_delta(comp).squeeze(-1)
            return bio + elut_d, elut_d
        return bio, bio.new_zeros(())

    def forward_batch(
        self,
        peptides: list[str],
        *,
        is_elution: bool,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Batched equivalent of ``forward`` over a list of peptides."""
        if not peptides:
            empty = torch.empty(0, dtype=dtype, device=device)
            return empty, empty
        feats = [peptide_ms_composition_features(p) for p in peptides]
        comp = torch.tensor(feats, dtype=dtype, device=device)
        bio = self.biophys(comp).squeeze(-1)
        if is_elution:
            elut_d = self.elution_delta(comp).squeeze(-1)
            return bio + elut_d, elut_d
        return bio, bio.new_zeros(bio.shape)


def _protease_missed_cleavage_counts(peptide: str) -> list[float]:
    """Return 4 strictly protease-specific internal cleavage counts (zero Cys, zero composition).

    Counts internal residues (`pep[:-1]`) matching the 4 canonical bulk proteases:
      0. Trypsin (`K/R` not followed by `P`)
      1. Lys-C (`K` not followed by `P`)
      2. Chymotrypsin (`F/Y/W/L`)
      3. Glu-C (`E/D`)
    """
    pep = str(peptide).upper()
    if len(pep) < 2:
        return [0.0, 0.0, 0.0, 0.0]
    n_kr = n_k = n_fywl = n_ed = 0.0
    last = len(pep) - 1
    for i in range(last):
        ch = pep[i]
        nxt = pep[i + 1]
        if ch == "K":
            if nxt != "P":
                n_kr += 1.0
                n_k += 1.0
        elif ch == "R":
            if nxt != "P":
                n_kr += 1.0
        elif ch in "FYWL":
            n_fywl += 1.0
        elif ch in "ED":
            n_ed += 1.0
    return [math.log1p(n_kr), math.log1p(n_k), math.log1p(n_fywl), math.log1p(n_ed)]


class BoundaryDigestHead(nn.Module):
    """Restricted enzyme cleavage head seeing ONLY enzyme + 4 cut residues (`N-1, P1, P_last, C+1`)
    plus optional enzyme-interacted internal missed-cleavage counts (zero Cys / zero composition).

    Prevents `bulk_observation.digest` from absorbing enzyme-invariant peptide MS flyability,
    forcing `ms_response` to learn clean universal LC-MS detectability from 4-protease Bulk MS.
    """

    def __init__(
        self,
        n_enzymes: int,
        prep_width: int,
        d_model: int,
        d_term: int = 16,
        *,
        include_missed_cleavage: bool = False,
    ):
        super().__init__()
        self.term_emb = nn.Embedding(_VOCAB, d_term)
        self.include_missed_cleavage = bool(include_missed_cleavage)
        in_dim = 4 * d_term + 4 + n_enzymes + 1 + prep_width
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d_model),
            nn.GELU(),
        )
        if self.include_missed_cleavage:
            # Zero-init outer product of 4 protease-specific missed-cleavage counts with enzyme_oh:
            # exact 0.0 step-0 warm-start perturbation + full per-enzyme cleavage physics.
            self.missed_proj = nn.Linear(4 * (n_enzymes + 1), d_model, bias=False)
            nn.init.zeros_(self.missed_proj.weight)

    def forward(
        self,
        peptide: str,
        source_n: str | None,
        source_c: str | None,
        n_terminus: bool | None,
        c_terminus: bool | None,
        enzyme_oh: torch.Tensor,
        prep_cov: torch.Tensor,
    ) -> torch.Tensor:
        pep = str(peptide).upper()
        sn = str(source_n or "").upper()
        sc = str(source_c or "").upper()
        id_n1 = _AA_TO_ID.get(sn[-1], _UNK_ID) if sn else _PAD_ID
        id_p1 = _AA_TO_ID.get(pep[0], _UNK_ID) if pep else _PAD_ID
        id_pl = _AA_TO_ID.get(pep[-1], _UNK_ID) if pep else _PAD_ID
        id_c1 = _AA_TO_ID.get(sc[0], _UNK_ID) if sc else _PAD_ID
        ids = torch.tensor([id_n1, id_p1, id_pl, id_c1], dtype=torch.long, device=enzyme_oh.device)
        term_vec = self.term_emb(ids).reshape(-1)
        flags = enzyme_oh.new_tensor(
            [
                float(bool(sn)),
                float(bool(sc)),
                float(bool(n_terminus)),
                float(bool(c_terminus)),
            ]
        )
        out = self.net(torch.cat([term_vec, flags, enzyme_oh, prep_cov], dim=-1))
        if self.include_missed_cleavage and hasattr(self, "missed_proj"):
            mc = enzyme_oh.new_tensor(_protease_missed_cleavage_counts(pep))
            mc_enz = torch.outer(enzyme_oh, mc).reshape(-1)
            out = out + self.missed_proj(mc_enz)
        return out
