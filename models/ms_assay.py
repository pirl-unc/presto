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

from collections.abc import Mapping, Sequence
from functools import lru_cache
import math
from typing import cast

import torch
from torch import nn

_AA20 = "ACDEFGHIKLMNPQRSTVWY"
_AA_TO_ID: dict[str, int] = {aa: idx for idx, aa in enumerate(_AA20)}
PEP_BIOPHYS_DIM = 25

#: Canonical orthogonal MS protocol axes (10 physical/algorithmic axes; exact 0.0 at "unknown").
#: Legacy keys (acquisition_mode, instrument_family, ms1_resolution_tier, extraction_method,
#: pulldown_antibody, mhc_construct, search_engine, quant_normalization, quantification_level)
#: are transparently mapped via ``canonicalize_ms_assay_context()`` for full shard compatibility.
MS_ASSAY_VOCAB: dict[str, tuple[str, ...]] = {
    # --- 1. Sample Prep & Chemistry (6 axes; Hitlist v16 SCHEMA_VERSION=8 / presto#282) ---
    "alkylation_state": (
        "unalkylated",
        "alkylated",
        "open_cysteinylation",
        "mixed",
        "unknown",
    ),
    "reduction_reagent": (
        "none",
        "tcep",
        "dtt",
        "unknown",
    ),
    "alkylation_timing": (
        "none",
        "lysis_only",
        "post_elution",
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
        "unknown",
    ),
    "prep_protocol": (
        "acid_elution_ip",
        "mild_acid_surface",
        "soluble_mhc",
        "strep_tag_ip",
        "mapp_proteasome_ip",
        "enzymatic_digest",
        "ultrafiltration",
        "whole_cell_lysate",
        "synthetic_assay",
        "unknown",
    ),
    # --- 2. Acquisition Paradigm & Analyzer Physics (3 axes) ---
    "acquisition_scheme": (
        "dda",
        "dda_pasef",
        "dia",
        "dia_pasef",
        "targeted_ms2",
        "targeted_ms3",
        "unknown",
    ),
    "analyzer_family": (
        "orbitrap_high_res",
        "timstof",
        "qtof_medium_res",
        "ion_trap_low_res",
        "triple_quad",
        "unknown",
    ),
    "ion_mobility": (
        "none",
        "tims_pasef",
        "faims",
        "unknown",
    ),
    # --- 3. Computational Pipeline & Rescoring (3 axes) ---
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
        "ml_percolator",
        "dl_neural_rescore",
        "unknown",
    ),
    "id_evidence": (
        "msms_direct",
        "match_between_runs",
        "unknown",
    ),
}

MS_ASSAY_AXES: tuple[str, ...] = tuple(MS_ASSAY_VOCAB.keys())

#: Legacy value aliases accepted on canonical axes for backward compatibility with older shards.
_LEGACY_VALUE_ALIASES: dict[str, dict[str, str]] = {
    "fragmentation_mode": {"uvpd": "unknown"},
    "acquisition_scheme": {
        "surequant": "targeted_ms2",
        "prm": "targeted_ms2",
        "mrm": "targeted_ms2",
        "tomahaq_ms3": "targeted_ms3",
        "swath": "dia",
        "swath_dia": "dia",
        "zenoswath": "dia",
        "zenoswath_dia": "dia",
    },
    "analyzer_family": {
        "zenotof": "qtof_medium_res",
        "zenotof_7600": "qtof_medium_res",
        "sciex_zenotof": "qtof_medium_res",
        "qtof_zeno": "qtof_medium_res",
    },
    "rescoring_method": {
        "percolator_mokapot": "ml_percolator",
        "ms2rescore_ml": "dl_neural_rescore",
        "diann_nn": "dl_neural_rescore",
        "prosit_ml": "dl_neural_rescore",
    },
}

#: Legacy axes retained for validation & deterministic canonicalization of older Parquet shards.
MS_ASSAY_LEGACY_VOCAB: dict[str, tuple[str, ...]] = {
    "acquisition_mode": (
        "dda_orbitrap",
        "dda_timstof_pasef",
        "dia_orbitrap",
        "dia_timstof",
        "low_res_iontrap",
        "targeted_ms",
        "unknown",
    ),
    "ms1_resolution_tier": ("high_res", "medium_res", "low_res", "unknown"),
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
    "quant_normalization": (
        "raw_unnormalized",
        "maxlfq",
        "diann_precursor_norm",
        "hipmhc_internal_std",
        "tmt_reporter",
        "percent_total_intensity",
        "unknown",
    ),
    "quantification_level": ("precursor", "peptide", "peptidoform", "unknown"),
}


def canonicalize_ms_assay_context(
    ms_assay: Mapping[str, str] | None,
) -> dict[str, str]:
    """Deterministically normalize any canonical or legacy MS assay dict into the 10 canonical axes.

    Omits ``"unknown"`` entries so an empty/all-unknown context returns ``{}``.
    """
    if not ms_assay:
        return {}
    out: dict[str, str] = {}

    # 1. Direct canonical axes (with legacy value alias folding)
    for axis in MS_ASSAY_AXES:
        raw = ms_assay.get(axis)
        if not isinstance(raw, str):
            continue
        v = raw.strip().lower()
        if not v or v == "unknown":
            continue
        v = _LEGACY_VALUE_ALIASES.get(axis, {}).get(v, v)
        if v != "unknown" and v in MS_ASSAY_VOCAB[axis]:
            out[axis] = v

    # 2. Fold legacy acquisition_mode -> acquisition_scheme + analyzer_family + ion_mobility
    am = str(ms_assay.get("acquisition_mode", "") or "").strip().lower()
    if am and am != "unknown":
        if am == "dda_orbitrap":
            out.setdefault("acquisition_scheme", "dda")
            out.setdefault("analyzer_family", "orbitrap_high_res")
        elif am == "dda_timstof_pasef":
            out.setdefault("acquisition_scheme", "dda_pasef")
            out.setdefault("analyzer_family", "timstof")
            out.setdefault("ion_mobility", "tims_pasef")
        elif am == "dia_orbitrap":
            out.setdefault("acquisition_scheme", "dia")
            out.setdefault("analyzer_family", "orbitrap_high_res")
        elif am == "dia_timstof":
            out.setdefault("acquisition_scheme", "dia_pasef")
            out.setdefault("analyzer_family", "timstof")
            out.setdefault("ion_mobility", "tims_pasef")
        elif am == "low_res_iontrap":
            out.setdefault("acquisition_scheme", "dda")
            out.setdefault("analyzer_family", "ion_trap_low_res")
        elif am == "targeted_ms":
            out.setdefault("acquisition_scheme", "targeted_ms2")

    # 3. Fold legacy instrument_family & ms1_resolution_tier -> analyzer_family
    if "analyzer_family" not in out:
        inst_f = str(ms_assay.get("instrument_family", "") or "").strip().lower()
        if inst_f == "timstof_pro_flex":
            out["analyzer_family"] = "timstof"
        elif inst_f in ("qtof_tripletof", "zenotof", "zenotof_7600", "sciex_zenotof", "qtof_zeno"):
            out["analyzer_family"] = "qtof_medium_res"
        elif inst_f == "triple_quad":
            out["analyzer_family"] = "triple_quad"
        elif inst_f.startswith("orbitrap_") or inst_f == "mixed_orbitrap":
            out["analyzer_family"] = "orbitrap_high_res"
    if "analyzer_family" not in out:
        tier = str(ms_assay.get("ms1_resolution_tier", "") or "").strip().lower()
        if tier == "high_res":
            out["analyzer_family"] = "orbitrap_high_res"
        elif tier == "medium_res":
            out["analyzer_family"] = "qtof_medium_res"
        elif tier == "low_res":
            out["analyzer_family"] = "ion_trap_low_res"

    # 4. Fold legacy extraction_method / pulldown_antibody / mhc_construct -> prep_protocol
    if "prep_protocol" not in out:
        ext = str(ms_assay.get("extraction_method", "") or "").strip().lower()
        ab = str(ms_assay.get("pulldown_antibody", "") or "").strip().lower()
        mc = str(ms_assay.get("mhc_construct", "") or "").strip().lower()
        if ext == "whole_cell_lysate":
            out["prep_protocol"] = "whole_cell_lysate"
        elif ext == "proteasome_mapp_ip" or ab == "anti_20s_mapp":
            out["prep_protocol"] = "mapp_proteasome_ip"
        elif ext == "synthetic_pool":
            out["prep_protocol"] = "synthetic_assay"
        elif ab == "strep_tactin" or mc == "strep_tagged_soluble":
            out["prep_protocol"] = "strep_tag_ip"
        elif ext == "whole_cell_ip":
            out["prep_protocol"] = "acid_elution_ip"

    return out


def infer_ms_acquisition_paradigm(
    endpoint: str = "",
    ms_assay: Mapping[str, str] | None = None,
) -> str:
    """Resolve MS acquisition paradigm: ``'dia'``, ``'dda'``, ``'targeted'``, or ``'unknown'``.

    Checks explicit endpoint domain prefix first (e.g. ``elution_quantity:dia_*``),
    then canonicalized ``acquisition_scheme`` and ``search_mode``.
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
        canon = canonicalize_ms_assay_context(ms_assay)
        sch = canon.get("acquisition_scheme", "")
        if sch in ("dia", "dia_pasef"):
            return "dia"
        if sch in ("dda", "dda_pasef"):
            return "dda"
        if sch in ("targeted_ms2", "targeted_ms3"):
            return "targeted"
        sm = canon.get("search_mode", "")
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
    """Validate optional MS protocol metadata against ``MS_ASSAY_VOCAB`` (and legacy aliases)."""
    for axis, value in ms_assay.items():
        if axis in MS_ASSAY_VOCAB:
            valid_vals = MS_ASSAY_VOCAB[axis]
            legacy_vals = _LEGACY_VALUE_ALIASES.get(axis, {})
            if not isinstance(value, str) or (value not in valid_vals and value not in legacy_vals):
                raise ValueError(
                    f"invalid ms_assay[{axis!r}]={value!r}; expected one of {valid_vals}"
                )
        elif axis in MS_ASSAY_LEGACY_VOCAB:
            valid_legacy = MS_ASSAY_LEGACY_VOCAB[axis]
            if not isinstance(value, str) or value not in valid_legacy:
                raise ValueError(
                    f"invalid ms_assay[{axis!r}]={value!r}; expected one of {valid_legacy}"
                )
        else:
            raise ValueError(f"unknown ms_assay axis {axis!r}; expected one of {MS_ASSAY_AXES}")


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

    def _weight_dict(self, axis: str) -> nn.ParameterDict:
        return cast(nn.ParameterDict, self.weights[axis])

    def _bias_dict(self, axis: str) -> nn.ParameterDict:
        return cast(nn.ParameterDict, self.biases[axis])

    def _load_from_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        local_metadata: dict[str, object],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        # Backward-compatible zero-fill for newly added MS protocol axes/values
        # (e.g. alkylation_state="mixed", reduction_reagent, alkylation_timing -> exact 0.0!).
        ref_t = next(self.parameters())
        for axis, values in self.vocab.items():
            for val in values:
                wk = f"{prefix}weights.{axis}.{val}"
                bk = f"{prefix}biases.{axis}.{val}"
                if wk not in state_dict:
                    state_dict[wk] = torch.zeros(
                        PEP_BIOPHYS_DIM, device=ref_t.device, dtype=ref_t.dtype
                    )
                if bk not in state_dict:
                    state_dict[bk] = torch.zeros((), device=ref_t.device, dtype=ref_t.dtype)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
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
        canon = canonicalize_ms_assay_context(ms_assay)
        if not canon:
            return torch.zeros((), device=device, dtype=dtype)
        active: list[tuple[str, str]] = [
            (axis, val)
            for axis, val in canon.items()
            if axis in self.weights and val in self._weight_dict(axis)
        ]
        if not active:
            return torch.zeros((), device=device, dtype=dtype)
        phi = torch.tensor(peptide_biophys_25(peptide), device=device, dtype=dtype)
        total = torch.zeros((), device=device, dtype=dtype)
        for axis, val in active:
            w = self._weight_dict(axis)[val].to(device=device, dtype=dtype)
            b = self._bias_dict(axis)[val].to(device=device, dtype=dtype)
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
            canon = canonicalize_ms_assay_context(ms_assay)
            if not canon:
                continue
            r_idxs: list[int] = []
            for axis, val in canon.items():
                if axis in self.weights and val in self._weight_dict(axis):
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
            [self._weight_dict(a)[v].to(device=device, dtype=dtype) for a, v in active_keys],
            dim=0,
        )  # (K, 25)
        b_vec = torch.stack(
            [self._bias_dict(a)[v].to(device=device, dtype=dtype) for a, v in active_keys],
            dim=0,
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
            canon = canonicalize_ms_assay_context(ms_assay)
            if not canon:
                continue
            r_idxs: list[int] = []
            for axis, val in canon.items():
                if axis in self.weights and val in self._weight_dict(axis):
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
            [self._weight_dict(a)[v].to(device=device, dtype=dtype) for a, v in active_keys],
            dim=0,
        )
        b_vec = torch.stack(
            [self._bias_dict(a)[v].to(device=device, dtype=dtype) for a, v in active_keys],
            dim=0,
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

    def forward_collated(
        self,
        peptides: Sequence[str],
        uniq_keys: Sequence[tuple[tuple[str, str], ...]],
        row_ids: torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Fast deduplicated MS protocol bias from pre-canonicalized keys & row IDs."""
        n = len(peptides)
        if n == 0 or (len(uniq_keys) == 1 and not uniq_keys[0]):
            return torch.zeros((n,), device=device, dtype=dtype)
        u_cnt = len(uniq_keys)
        zero_w = torch.zeros((PEP_BIOPHYS_DIM,), device=device, dtype=dtype)
        zero_b = torch.zeros((), device=device, dtype=dtype)
        w_list: list[torch.Tensor] = []
        b_list: list[torch.Tensor] = []
        any_active = False
        for key in uniq_keys:
            if not key:
                w_list.append(zero_w)
                b_list.append(zero_b)
                continue
            w_acc = zero_w
            b_acc = zero_b
            for axis, val in key:
                if axis in self.weights and val in self._weight_dict(axis):
                    w_acc = w_acc + self._weight_dict(axis)[val].to(device=device, dtype=dtype)
                    b_acc = b_acc + self._bias_dict(axis)[val].to(device=device, dtype=dtype)
                    any_active = True
            w_list.append(w_acc)
            b_list.append(b_acc)
        if not any_active or u_cnt == 0:
            return torch.zeros((n,), device=device, dtype=dtype)
        w_tbl = torch.stack(w_list, dim=0)  # (U, 25)
        b_tbl = torch.stack(b_list, dim=0)  # (U,)
        # Deduplicate peptides -> phi_25 table once per unique peptide
        pep_to_i: dict[str, int] = {}
        uniq_phi: list[tuple[float, ...]] = []
        p_ids: list[int] = []
        for pep in peptides:
            pi = pep_to_i.get(pep)
            if pi is None:
                pi = len(uniq_phi)
                pep_to_i[pep] = pi
                uniq_phi.append(_peptide_biophys_25_cached(pep))
            p_ids.append(pi)
        phi_tbl = torch.tensor(uniq_phi, device=device, dtype=dtype)
        phi_rows = phi_tbl.index_select(0, torch.tensor(p_ids, dtype=torch.long, device=device))
        r_ids = row_ids if row_ids.device == device else row_ids.to(device=device)
        w_rows = w_tbl.index_select(0, r_ids)
        b_rows = b_tbl.index_select(0, r_ids)
        return (phi_rows * w_rows).sum(dim=-1) + b_rows

    def l2_penalty(self) -> torch.Tensor:
        """Sum of squared protocol weights (excludes scalar intercepts) for L2 regularization."""
        terms = [
            p.square().sum()
            for axis in self.weights.keys()
            for p in self._weight_dict(axis).values()
        ]
        if not terms:
            return torch.zeros(())
        return torch.stack(terms).sum()


__all__ = [
    "MSAssayLayer",
    "MS_ASSAY_AXES",
    "MS_ASSAY_LEGACY_VOCAB",
    "MS_ASSAY_VOCAB",
    "PEP_BIOPHYS_DIM",
    "canonicalize_ms_assay_context",
    "infer_ms_acquisition_paradigm",
    "peptide_biophys_25",
    "validate_ms_assay_context",
]
