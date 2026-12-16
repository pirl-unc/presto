"""Parameterized categorical MS assay measurement layer (#185).

Models peptide-dependent LC-MS/MS detection bias across distinct immunopeptidomics
and proteomics assay protocols using a factorized low-rank bilinear model over a
deterministic 25-dim peptide biophysical descriptor:

    ms_bias(p, ms_assay) = sum_{a in MS_ASSAY_AXES}
        1[val_a != "unknown"] * (w_a(val_a)^T phi_25(p) + b_a(val_a))

Properties:
  - Exact 0.0 when all axes are ``"unknown"`` (clean biological inference).
  - Zero-initialized weights and biases (exact 0.0 step-0 warm-start shift).
  - Compact (26 parameters per categorical protocol value) + L2 penalty helper.
  - Aligned with Hitlist v2.59+ (#1037) prep/search/MS1-resolution vocabularies.
"""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Mapping

import torch
from torch import nn

_AA20 = "ACDEFGHIKLMNPQRSTVWY"
_AA_TO_ID: dict[str, int] = {aa: idx for idx, aa in enumerate(_AA20)}
PEP_BIOPHYS_DIM = 25

#: Canonical categorical MS protocol axes that dramatically alter peptide MS detectability
#: and intensity across sample prep, instrument hardware, and computational pipelines.
MS_ASSAY_VOCAB: dict[str, tuple[str, ...]] = {
    # --- 1. Assay & Sample Prep Conditions ---
    "alkylation_state": (
        "unalkylated",
        "alkylated",
        "open_cysteinylation",
        "unknown",
    ),
    "labeling_chemistry": (
        "label_free",
        "tmt_itraq",
        "dimethyl_silac",
        "unknown",
    ),
    "fragmentation_mode": (
        "hcd",
        "cid",
        "ethcd_etd",
        "uvpd",
        "unknown",
    ),
    "prep_protocol": (
        "acid_elution_ip",
        "mild_acid_surface",
        "soluble_mhc",
        "enzymatic_digest",
        "strep_tag_ip",
        "mapp_proteasome_ip",
        "ultrafiltration",
        "synthetic_assay",
        "unknown",
    ),
    "extraction_method": (
        "whole_cell_ip",
        "whole_cell_lysate",
        "proteasome_mapp_ip",
        "biofluid_native",
        "synthetic_pool",
        "unknown",
    ),
    "pulldown_antibody": (
        "w632_pan_hla1",
        "l243_dr",
        "spvl3_dq",
        "b721_dp",
        "strep_tactin",
        "ila88_bola",
        "y3p_mouse",
        "y3_28_14_8s_mouse",
        "b22_249_mouse",
        "anti_20s_mapp",
        "pan_mixed",
        "none",
        "unknown",
    ),
    "mhc_construct": (
        "endogenous_wildtype",
        "monoallelic_transduced",
        "strep_tagged_soluble",
        "hipmhc_internal_std",
        "unknown",
    ),
    # --- 2. Acquisition Paradigm & Instrument Hardware ---
    "acquisition_mode": (
        "dda_orbitrap",
        "dda_timstof_pasef",
        "dia_orbitrap",
        "dia_timstof",
        "low_res_iontrap",
        "targeted_ms",
        "unknown",
    ),
    "acquisition_scheme": (
        "dda",
        "dda_pasef",
        "dia",
        "dia_pasef",
        "surequant",
        "tomahaq_ms3",
        "prm",
        "mrm",
        "unknown",
    ),
    "instrument_family": (
        "orbitrap_qe_hf_hfx",
        "orbitrap_qe_classic",
        "orbitrap_exploris_480",
        "orbitrap_fusion_lumos_eclipse",
        "orbitrap_ltq_elite_velos_ft",
        "timstof_pro_flex",
        "qtof_tripletof",
        "triple_quad",
        "mixed_orbitrap",
        "unknown",
    ),
    "ion_mobility": (
        "none",
        "tims_pasef",
        "faims",
        "unknown",
    ),
    "ms1_resolution_tier": (
        "high_res",
        "medium_res",
        "low_res",
        "unknown",
    ),
    # --- 3. Computational & Bioinformatic Pipeline ---
    "search_engine": (
        "diann",
        "spectronaut",
        "maxquant_andromeda",
        "fragpipe_msfragger",
        "ionquant",
        "spectrum_mill",
        "peaks_db",
        "mascot",
        "sequest_pd",
        "multi_engine",
        "unknown",
    ),
    "search_mode": (
        "database_search",
        "de_novo",
        "hybrid",
        "spectral_library_dia",
        "library_free_dia",
        "unknown",
    ),
    "rescoring_method": (
        "none",
        "ms2rescore_ml",
        "percolator_mokapot",
        "diann_nn",
        "prosit_ml",
        "unknown",
    ),
    "quant_normalization": (
        "raw_unnormalized",
        "maxlfq",
        "diann_precursor_norm",
        "hipmhc_internal_std",
        "tmt_reporter",
        "percent_total_intensity",
        "unknown",
    ),
    "id_evidence": (
        "msms_direct",
        "match_between_runs",
        "unknown",
    ),
    "quantification_level": (
        "precursor",
        "peptide",
        "peptidoform",
        "unknown",
    ),
}

MS_ASSAY_AXES: tuple[str, ...] = tuple(MS_ASSAY_VOCAB.keys())


def infer_ms_acquisition_paradigm(
    endpoint: str = "",
    ms_assay: Mapping[str, str] | None = None,
) -> str:
    """Resolve MS acquisition paradigm: ``'dia'``, ``'dda'``, ``'targeted'``, or ``'unknown'``.

    Checks explicit endpoint domain prefix first (e.g. ``elution_quantity:dia_*``),
    then ``acquisition_scheme``, then ``acquisition_mode`` and ``search_mode``.
    """
    ep = str(endpoint or "").strip().lower()
    if ":" in ep:
        dom = ep.split(":", 1)[1]
        if dom.startswith("dia_") or dom == "dia":
            return "dia"
        if dom.startswith("dda_") or dom == "dda":
            return "dda"
        if dom.startswith(("targeted_", "surequant", "tomahaq", "prm", "mrm")):
            return "targeted"
    if ms_assay:
        sch = str(ms_assay.get("acquisition_scheme", "") or "").strip().lower()
        if sch in ("dia", "dia_pasef"):
            return "dia"
        if sch in ("dda", "dda_pasef"):
            return "dda"
        if sch in ("surequant", "tomahaq_ms3", "prm", "mrm"):
            return "targeted"
        am = str(ms_assay.get("acquisition_mode", "") or "").strip().lower()
        if am.startswith("dia"):
            return "dia"
        if am.startswith("dda") or am == "low_res_iontrap":
            return "dda"
        if am == "targeted_ms":
            return "targeted"
        sm = str(ms_assay.get("search_mode", "") or "").strip().lower()
        if "dia" in sm:
            return "dia"
    return "unknown"


@lru_cache(maxsize=65536)
def _peptide_biophys_25_cached(peptide: str) -> tuple[float, ...]:
    pep = str(peptide or "").strip().upper()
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
    return tuple(
        fracs
        + [
            min(n_cys, 4.0) / 2.0,
            min(n_met, 4.0) / 2.0,
            min(n_trp, 4.0) / 2.0,
            net_pos,
            math.log1p(n) / 3.5,
        ]
    )


def peptide_biophys_25(peptide: str) -> list[float]:
    """Deterministic 25-dim peptide composition, Cys/Met/Trp, charge, and length descriptor."""
    return list(_peptide_biophys_25_cached(peptide))


def validate_ms_assay_context(ms_assay: Mapping[str, str]) -> None:
    """Validate optional categorical MS protocol metadata against ``MS_ASSAY_VOCAB``."""
    for axis, value in ms_assay.items():
        if axis not in MS_ASSAY_VOCAB:
            raise ValueError(f"unknown ms_assay axis {axis!r}; expected one of {MS_ASSAY_AXES}")
        if not isinstance(value, str) or value not in MS_ASSAY_VOCAB[axis]:
            raise ValueError(
                f"invalid ms_assay[{axis!r}]={value!r}; expected one of {MS_ASSAY_VOCAB[axis]}"
            )


class MSAssayLayer(nn.Module):
    """Factorized categorical LC-MS protocol bias over 25-dim peptide biophysics (#185)."""

    def __init__(self, vocab: Mapping[str, tuple[str, ...]] | None = None):
        super().__init__()
        self.vocab: dict[str, tuple[str, ...]] = {
            axis: tuple(v for v in values if v != "unknown")
            for axis, values in (vocab or MS_ASSAY_VOCAB).items()
        }
        self.weights = nn.ModuleDict(
            {
                axis: nn.ParameterDict(
                    {val: nn.Parameter(torch.zeros(PEP_BIOPHYS_DIM)) for val in values}
                )
                for axis, values in self.vocab.items()
            }
        )
        self.biases = nn.ModuleDict(
            {
                axis: nn.ParameterDict({val: nn.Parameter(torch.zeros(())) for val in values})
                for axis, values in self.vocab.items()
            }
        )

    def forward(
        self,
        peptide: str,
        ms_assay: Mapping[str, str] | None,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return scalar protocol bias delta (`exact 0.0` when all axes are absent or unknown)."""
        if not ms_assay:
            return torch.zeros((), device=device, dtype=dtype)
        active: list[tuple[str, str]] = []
        for axis, val in ms_assay.items():
            if not val or val == "unknown":
                continue
            if axis in self.weights and val in self.weights[axis]:
                active.append((axis, val))
        if not active:
            return torch.zeros((), device=device, dtype=dtype)
        phi = torch.tensor(peptide_biophys_25(peptide), device=device, dtype=dtype)
        total = torch.zeros((), device=device, dtype=dtype)
        for axis, val in active:
            w = self.weights[axis][val].to(device=device, dtype=dtype)
            b = self.biases[axis][val].to(device=device, dtype=dtype)
            total = total + torch.dot(w, phi) + b
        return total

    def forward_batch(
        self,
        items: list[tuple[str, Mapping[str, str] | None]],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> list[torch.Tensor]:
        """Exact batched MSAssayLayer across a batch of `(peptide, ms_assay)` items."""
        n = len(items)
        if n == 0:
            return []
        active_key_to_idx: dict[tuple[str, str], int] = {}
        active_keys: list[tuple[str, str]] = []
        row_active_idxs: list[list[int]] = []
        active_row_positions: list[int] = []
        for idx, (_pep, ms_assay) in enumerate(items):
            if not ms_assay:
                continue
            r_idxs: list[int] = []
            for axis, val in ms_assay.items():
                if not val or val == "unknown":
                    continue
                if axis in self.weights and val in self.weights[axis]:
                    ak = (axis, val)
                    ki = active_key_to_idx.get(ak)
                    if ki is None:
                        ki = len(active_keys)
                        active_key_to_idx[ak] = ki
                        active_keys.append(ak)
                    r_idxs.append(ki)
            if r_idxs:
                active_row_positions.append(idx)
                row_active_idxs.append(r_idxs)

        zero_scalar = torch.zeros((), device=device, dtype=dtype)
        out: list[torch.Tensor] = [zero_scalar] * n
        if not active_row_positions:
            return out

        k_cnt = len(active_keys)
        m_cnt = len(active_row_positions)
        w_mat = torch.stack(
            [self.weights[a][v].to(device=device, dtype=dtype) for a, v in active_keys], dim=0
        )  # (K, 25)
        b_vec = torch.stack(
            [self.biases[a][v].to(device=device, dtype=dtype) for a, v in active_keys], dim=0
        )  # (K,)
        phi_rows = [peptide_biophys_25(items[pos][0]) for pos in active_row_positions]
        act_rows = [[0.0] * k_cnt for _ in range(m_cnt)]
        for r_i, r_idxs in enumerate(row_active_idxs):
            row_a = act_rows[r_i]
            for ki in r_idxs:
                row_a[ki] += 1.0
        phi_t = torch.tensor(phi_rows, device=device, dtype=dtype)  # (M, 25)
        act_t = torch.tensor(act_rows, device=device, dtype=dtype)  # (M, K)
        w_sum = torch.matmul(act_t, w_mat)  # (M, 25)
        b_sum = torch.matmul(act_t, b_vec)  # (M,)
        deltas = ((phi_t * w_sum).sum(-1) + b_sum).unbind(0)
        for pos, d_val in zip(active_row_positions, deltas, strict=True):
            out[pos] = d_val
        return out

    def forward_batch_flat(
        self,
        items: list[tuple[str, Mapping[str, str] | None]],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Exact batched MSAssayLayer returning a single `(N,)` tensor (zero unbind)."""
        n = len(items)
        if n == 0:
            return torch.zeros((0,), device=device, dtype=dtype)
        active_key_to_idx: dict[tuple[str, str], int] = {}
        active_keys: list[tuple[str, str]] = []
        row_active_idxs: list[list[int]] = []
        active_row_positions: list[int] = []
        for idx, (_pep, ms_assay) in enumerate(items):
            if not ms_assay:
                continue
            r_idxs: list[int] = []
            for axis, val in ms_assay.items():
                if not val or val == "unknown":
                    continue
                if axis in self.weights and val in self.weights[axis]:
                    ak = (axis, val)
                    ki = active_key_to_idx.get(ak)
                    if ki is None:
                        ki = len(active_keys)
                        active_key_to_idx[ak] = ki
                        active_keys.append(ak)
                    r_idxs.append(ki)
            if r_idxs:
                active_row_positions.append(idx)
                row_active_idxs.append(r_idxs)

        out = torch.zeros((n,), device=device, dtype=dtype)
        if not active_row_positions:
            return out
        k_cnt = len(active_keys)
        m_cnt = len(active_row_positions)
        w_mat = torch.stack(
            [self.weights[a][v].to(device=device, dtype=dtype) for a, v in active_keys], dim=0
        )
        b_vec = torch.stack(
            [self.biases[a][v].to(device=device, dtype=dtype) for a, v in active_keys], dim=0
        )
        phi_rows = [_peptide_biophys_25_cached(items[pos][0]) for pos in active_row_positions]
        act_rows = [[0.0] * k_cnt for _ in range(m_cnt)]
        for r_i, r_idxs in enumerate(row_active_idxs):
            row_a = act_rows[r_i]
            for ki in r_idxs:
                row_a[ki] += 1.0
        phi_t = torch.tensor(phi_rows, device=device, dtype=dtype)
        act_t = torch.tensor(act_rows, device=device, dtype=dtype)
        w_sum = torch.matmul(act_t, w_mat)
        b_sum = torch.matmul(act_t, b_vec)
        active_deltas = (phi_t * w_sum).sum(-1) + b_sum
        if m_cnt == n:
            return active_deltas
        pos_t = torch.tensor(active_row_positions, dtype=torch.long, device=device)
        return active_deltas.new_zeros((n,)).index_copy(0, pos_t, active_deltas)

    def l2_penalty(self) -> torch.Tensor:
        """Sum of squared protocol weights (excludes scalar intercepts) for L2 regularization."""
        terms = [
            p.square().sum() for axis_dict in self.weights.values() for p in axis_dict.values()
        ]
        if not terms:
            return torch.zeros(())
        return torch.stack(terms).sum()


__all__ = [
    "MSAssayLayer",
    "MS_ASSAY_AXES",
    "MS_ASSAY_VOCAB",
    "PEP_BIOPHYS_DIM",
    "infer_ms_acquisition_paradigm",
    "peptide_biophys_25",
    "validate_ms_assay_context",
]
