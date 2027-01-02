"""Differentiable mechanistic Class-I ERAP1 / ERAP2 (+ IRAP) trimming & MHC-I capture module (#280).

Models endoplasmic-reticulum N-terminal peptide trimming biophysically instead of via static PWMs:
  1. Per-step enzymatic trimming rates ``lambda_e(s_k)`` for ``e in {ERAP1, ERAP2, IRAP}`` over
     every N-terminally extended trimming intermediate ``s_k = f_{-k}..f_{-1} + p`` (``k = 0..K``),
     incorporating:
       - An explicit biophysical ``X-Pro`` stop gate (``P2 == 'P'`` suppresses trimming by 10,000x,
         both blocking upstream ``X-Pro`` precursor trimming and protecting mature ``P2-Pro``
         epitopes from over-trimming),
       - Separate enzyme-specific learnable length-ruler curves (ERAP1 conformational ruler
         shutoff at ``|s| <= 9`` vs. ERAP2 short-peptide / basic ``Arg/Lys`` activity),
       - C-terminal anchor coupling (``P_{n-1}, P_n``) and internal peptide composition, and
       - Sequence-grounded ERAP1 allotype conditioning directly from the 9 polymorphic coding
         positions (``56, 127, 276, 346, 349, 528, 575, 725, 730``) of the actual ERAP1 protein
         sequence (zero closed-world haplotype ID lookup tables).
  2. Two-sided kinetic balance:
       - **Epitope generation** (``P_gen``): sequential trimming survival through upstream
         N-extensions weighted by proteasome/TAP precursor length supply (or exact synthetic
         precursor length on cell-free digests).
       - **Over-trimming survival** (``P_survive``): kinetic race between MHC-I capture rate
         ``k_bind(p, m)`` (monotone decreasing in ``log10 Kd``) and mature epitope cleavage
         ``c_ERAP1 * lambda_ERAP1(p) + c_ERAP2 * lambda_ERAP2(p)``.
  3. **Strict Class-I / endogenous scope:** cellular presentation shifts are multiplied by
     ``(1 - open_gate) * c_endog``, guaranteeing exact ``0.0`` ERAP effect on MHC-II
     endolysosomal presentation and exogenous-peptide assays.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.biology_sequences import (
    ERAP1_POLYMORPHIC_POSITIONS,
    extract_erap1_haplotype_token,
    extract_erap1_polymorphic_residues,
    resolve_erap1_haplotype_sequence,
)
from ..data.modular import AA, Observation

_PAD_IDX = 20
_PRO_IDX = AA.index("P")
_AA_LUT = np.full(128, _PAD_IDX, dtype=np.int64)
for _aa_i, _aa_c in enumerate(AA):
    _AA_LUT[ord(_aa_c)] = _aa_i
    _AA_LUT[ord(_aa_c.lower())] = _aa_i

_MAX_LEN_BUCKET = 28
_N_POLY_SITES = len(ERAP1_POLYMORPHIC_POSITIONS)


@dataclass(frozen=True)
class ResolvedERAPState:
    """Per-observation ERAP1/ERAP2/IRAP activity regime from biological context."""

    # Activity mode codes: 0=absent/KO, 1=WT(1.0), 2=inhibitor, 3=knockdown, 4=overexpression
    erap1_mode: int
    erap2_mode: int
    irap_mode: int
    conc_scale: float  # Continuous enzyme concentration multiplier (1.0 at baseline)
    erap1_poly_residues: str  # 9-char residue string from actual ERAP1 protein sequence
    is_cell_free_erap: bool  # True for purified cell-free ERAP/IRAP digests & contrasts


def _is_mouse_host(row: Observation) -> bool:
    sp = row.context.species or {}
    for key in ("apc", "mhc1", "mhc2", "host"):
        val = str(sp.get(key) or "").strip().lower()
        if val and ("mus" in val or "mouse" in val):
            return True
    for m in row.mhc:
        for ms in (m.species1, m.species2):
            val = str(ms or "").strip().lower()
            if val and ("mus" in val or "mouse" in val):
                return True
    return False


def _resolve_gene_activity_mode(
    row: Observation,
    gene: str,
    *,
    default_mode: int,
    extra_inhibitor_tokens: tuple[str, ...] = (),
) -> int:
    """Resolve ``0=absent/KO, 1=WT, 2=inhibitor, 3=knockdown, 4=overexpression`` for ``gene``."""
    g_up = gene.upper()
    g_low = gene.lower()
    mode = default_mode

    # 1. Explicit Components (state: lost / reduced / elevated / intact)
    for cname, comp in (row.context.components or {}).items():
        if str(cname or "").strip().upper() == g_up:
            st = str(getattr(comp, "state", "") or "").strip().lower()
            if st == "lost":
                mode = 0
            elif st == "reduced":
                mode = 3
            elif st in ("elevated", "overexpressed", "increased", "high"):
                mode = 4
            elif st == "intact":
                mode = 1

    # 2. Explicit Interventions (knockout / knockdown / inhibitor / transfection / OE)
    for iname, ass in (row.context.interventions or {}).items():
        st = str(getattr(ass, "state", "") or "").strip().lower()
        if st != "present":
            continue
        ilow = str(iname or "").strip().lower().replace("-", "_")
        matches_gene = (
            ilow == g_low
            or ilow.endswith(f":{g_low}")
            or f"{g_low}_" in ilow
            or any(tok in ilow for tok in extra_inhibitor_tokens)
        )
        if not matches_gene:
            continue
        if ilow.startswith(("knockout:", "ko:", "loss_of_function:", "lof:", "depletion:")):
            return 0
        if ilow.startswith(("knockdown:", "kd:")):
            return 3
        if ilow.startswith(("inhibitor:", "inhibition:", "antagonist:", "drug:")) or any(
            tok in ilow for tok in extra_inhibitor_tokens
        ):
            return 2
        if ilow.startswith(("transfection:", "transduction:", "overexpression:", "oe:", "rescue:")):
            return 4
    return mode


def resolve_erap_state(row: Observation) -> ResolvedERAPState:
    """Extract ERAP1/ERAP2/IRAP activity modes & ERAP1 sequence residues from ``Observation``."""
    ctx = row.context
    enz_raw = str(ctx.enzyme or "").strip().lower().replace("-", "_")
    prov = row.provenance or {}
    ds_low = str(row.source or prov.get("dataset_id") or "").strip().lower()
    rg_low = str(prov.get("run_group_id") or "").strip().lower()
    stage_low = str(prov.get("processing_stage") or "").strip().lower()

    hap_tok = (
        extract_erap1_haplotype_token(enz_raw)
        or extract_erap1_haplotype_token(rg_low)
        or extract_erap1_haplotype_token(ds_low)
    )
    erap1_seq = resolve_erap1_haplotype_sequence(hap_tok or "erap1_hap2") or ""
    poly_res = extract_erap1_polymorphic_residues(erap1_seq)

    # Enzyme concentration scaling (baseline 0.2 uM = 200 nM for Stamatakis 100/300 nM digests)
    conc_scale = 1.0
    prep = ctx.preparation or {}
    if "concentration_uM" in prep:
        try:
            c_um = float(prep["concentration_uM"])
            if math.isfinite(c_um) and c_um > 0.0:
                conc_scale = max(0.05, min(10.0, c_um / 0.2))
        except (TypeError, ValueError):
            pass

    is_erap_enz = enz_raw in (
        "erap1",
        "erap2",
        "erap1_erap2",
        "irap",
        "lnpep",
    ) or enz_raw.startswith("erap1_hap")
    is_mhc_free_digest = (not row.mhc) and (
        row.endpoint == "digest_observation" or row.endpoint.startswith("digest_quantity:")
    )
    is_cell_free_erap = is_mhc_free_digest and (
        is_erap_enz or "erap" in stage_low or "stamatakis" in ds_low or "maben_2021_erap1" in ds_low
    )

    if is_cell_free_erap:
        # Purified cell-free ERAP/IRAP assay: only explicitly present enzyme(s) are active;
        # no_enzyme_control -> (0, 0, 0).
        e1_m = (
            1
            if (enz_raw == "erap1" or enz_raw == "erap1_erap2" or enz_raw.startswith("erap1_hap"))
            else 0
        )
        e2_m = 1 if enz_raw in ("erap2", "erap1_erap2") else 0
        ir_m = 1 if enz_raw in ("irap", "lnpep") else 0
        # Also honor explicit transfection/component presence on enzyme-addition contrast arms
        e1_comp = _resolve_gene_activity_mode(row, "ERAP1", default_mode=e1_m)
        e2_comp = _resolve_gene_activity_mode(row, "ERAP2", default_mode=e2_m)
        ir_comp = _resolve_gene_activity_mode(row, "LNPEP", default_mode=ir_m)
        # In cell-free enzyme-addition contrasts, transfection:ERAP1 with enz="erap1" is normal 1.0
        e1_eff = 1 if (e1_m == 1 or e1_comp in (1, 4)) else 0
        e2_eff = 1 if (e2_m == 1 or e2_comp in (1, 4)) else 0
        ir_eff = 1 if (ir_m == 1 or ir_comp in (1, 4)) else 0
        # Explicit no_enzyme_control has enz=none and lost components -> all 0
        if enz_raw in ("", "none") and e1_comp == 0:
            e1_eff = 0
        if enz_raw in ("", "none") and e2_comp == 0:
            e2_eff = 0
        if enz_raw in ("", "none") and ir_comp == 0:
            ir_eff = 0
        return ResolvedERAPState(
            erap1_mode=e1_eff,
            erap2_mode=e2_eff,
            irap_mode=ir_eff,
            conc_scale=conc_scale,
            erap1_poly_residues=poly_res,
            is_cell_free_erap=True,
        )

    # Cellular endogenous presentation: mice natively lack ERAP2 (c_ERAP2 = 0.0)!
    default_e2 = 0 if _is_mouse_host(row) else 1
    e1_mode = _resolve_gene_activity_mode(
        row, "ERAP1", default_mode=1, extra_inhibitor_tokens=("erap1_inhibitor", "compound_3")
    )
    e2_mode = _resolve_gene_activity_mode(
        row, "ERAP2", default_mode=default_e2, extra_inhibitor_tokens=("erap2_inhibitor", "dg011a")
    )
    ir_mode = _resolve_gene_activity_mode(row, "LNPEP", default_mode=0)
    return ResolvedERAPState(
        erap1_mode=e1_mode,
        erap2_mode=e2_mode,
        irap_mode=ir_mode,
        conc_scale=conc_scale,
        erap1_poly_residues=poly_res,
        is_cell_free_erap=False,
    )


def _encode_erap1_length_prior() -> torch.Tensor:
    """Gentle biophysical prior for ERAP1 molecular ruler (shutoff at <=8-9 aa, active >=10)."""
    vals = []
    for length in range(_MAX_LEN_BUCKET + 1):
        if length <= 8:
            vals.append(-2.0)
        elif length == 9:
            vals.append(-1.1)
        elif length == 10:
            vals.append(0.35)
        elif length <= 16:
            vals.append(0.75)
        else:
            vals.append(0.25)
    return torch.tensor(vals, dtype=torch.float32)


def _encode_erap2_length_prior() -> torch.Tensor:
    """Biophysical prior for ERAP2 (flatter short-peptide activity without sharp 9-mer cliff)."""
    vals = []
    for length in range(_MAX_LEN_BUCKET + 1):
        if length <= 7:
            vals.append(-1.2)
        elif length == 8:
            vals.append(-0.15)
        elif length <= 14:
            vals.append(0.25)
        else:
            vals.append(0.05)
    return torch.tensor(vals, dtype=torch.float32)


def _encode_irap_length_prior() -> torch.Tensor:
    """Gentle biophysical prior for endosomal IRAP (LNPEP) cross-presentation trimming."""
    vals = []
    for length in range(_MAX_LEN_BUCKET + 1):
        if length <= 8:
            vals.append(-1.3)
        elif length == 9:
            vals.append(-0.3)
        elif length <= 16:
            vals.append(0.35)
        else:
            vals.append(0.10)
    return torch.tensor(vals, dtype=torch.float32)


class MechanisticERAPModule(nn.Module):
    """Differentiable Class-I ERAP1 / ERAP2 (+ IRAP) sequential trimming & MHC-I capture module.

    All tensor steps across ``k = 0..max_precursor_ext`` are fully vectorized (zero Python loops
    in forward/backward). Biologist-friendly plain-English output names throughout.
    """

    def __init__(
        self,
        *,
        max_precursor_ext: int = 8,
        d_aa: int = 16,
        d_hidden: int = 64,
        xpro_residual: float = 1e-4,
    ) -> None:
        super().__init__()
        self.max_precursor_ext = max(1, int(max_precursor_ext))
        self.d_aa = int(d_aa)
        self.d_hidden = int(d_hidden)
        self.xpro_residual = float(xpro_residual)

        # Shared AA embedding across step positions (P1, P2, P3, Pn-1, Pn, body) & ERAP1 sites
        self.aa_emb = nn.Embedding(21, self.d_aa, padding_idx=_PAD_IDX)
        self.poly_site_proj = nn.Sequential(
            nn.Linear(_N_POLY_SITES * self.d_aa, self.d_hidden),
            nn.GELU(),
            nn.Linear(self.d_hidden, self.d_aa),
        )
        self.poly_rate_scale = nn.Linear(self.d_aa, 1)
        nn.init.zeros_(self.poly_rate_scale.weight)
        nn.init.zeros_(self.poly_rate_scale.bias)

        # Per-step sequence feature dimension:
        # [P1, P2, P3, Pn-1, Pn, body_mean] (6 * d_aa) + [len_norm, len_short_flag] (2)
        in_step = 6 * self.d_aa + 2
        self.erap1_step_net = nn.Sequential(
            nn.LayerNorm(in_step + self.d_aa),
            nn.Linear(in_step + self.d_aa, self.d_hidden),
            nn.GELU(),
            nn.Linear(self.d_hidden, 1),
        )
        self.erap2_step_net = nn.Sequential(
            nn.LayerNorm(in_step),
            nn.Linear(in_step, self.d_hidden),
            nn.GELU(),
            nn.Linear(self.d_hidden, 1),
        )
        self.irap_step_net = nn.Sequential(
            nn.LayerNorm(in_step),
            nn.Linear(in_step, self.d_hidden),
            nn.GELU(),
            nn.Linear(self.d_hidden, 1),
        )

        # Explicit learnable enzyme-specific length-ruler curves (lengths 0..28)
        self.erap1_length_curve = nn.Parameter(_encode_erap1_length_prior())
        self.erap2_length_curve = nn.Parameter(_encode_erap2_length_prior())
        self.irap_length_curve = nn.Parameter(_encode_irap_length_prior())

        # Learned proteasome/TAP precursor extension supply logits over k = 0..K
        init_supply = torch.tensor(
            [-0.2 * float(k) for k in range(self.max_precursor_ext + 1)], dtype=torch.float32
        )
        self.precursor_supply_logits = nn.Parameter(init_supply)

        # Competing ER clearance rate (gamma_clear) & cell-free over-trimming stop scale
        self.log_gamma_clear = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.log_cell_free_stop = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        # Monotone MHC-I capture rate: log k_bind = softplus(a) * (kd_center - log10_kd) + b
        self.mhc_capture_slope_raw = nn.Parameter(torch.tensor(0.55, dtype=torch.float32))
        self.mhc_capture_bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        # Learnable positive residual scale into Class-I c_pres_phys (starts gentle so baseline
        # calibration stays undisturbed at Step 0)
        self.pres_scale_raw = nn.Parameter(torch.tensor(-0.5, dtype=torch.float32))
        self.cell_free_logit_scale_raw = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.cell_free_logit_bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        # Learnable partial-activity retention for pharmacological inhibitor / shRNA KD / OE
        self.inh_retention_logit = nn.Parameter(torch.tensor(-2.5, dtype=torch.float32))  # ~0.076
        self.kd_retention_logit = nn.Parameter(torch.tensor(-1.1, dtype=torch.float32))  # ~0.25
        self.oe_boost_raw = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))  # 1 + ~0.97

        # Running baseline E[log(p_gen)] over known-flank peptides for zero-shortcut missing-flank
        # marginalization (true protein N-termini keep exact k=0 -> log(1.0) = 0.0!).
        self.register_buffer("known_flank_log_pgen_ema", torch.tensor(-0.35, dtype=torch.float32))

    def _activity_table(self, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Map mode codes ``{0: absent/KO, 1: WT, 2: inh, 3: KD, 4: OE}`` to continuous rates."""
        zero = torch.zeros((), device=device, dtype=torch.float32)
        one = torch.ones((), device=device, dtype=torch.float32)
        inh = torch.sigmoid(self.inh_retention_logit.float())
        kd = torch.sigmoid(self.kd_retention_logit.float())
        oe = 1.0 + F.softplus(self.oe_boost_raw.float())
        return torch.stack([zero, one, inh, kd, oe], dim=0).to(dtype=dtype)

    def prepare_batch_arrays_cpu(
        self,
        rows: Sequence[Observation],
        *,
        pin_memory: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Vectorized CPU NumPy extraction of trimming steps ``k = 0..K`` (prefetch-thread safe)."""
        n = len(rows)
        kmax = self.max_precursor_ext
        k1 = kmax + 1

        p1 = np.full((n, k1), _PAD_IDX, dtype=np.int64)
        p2 = np.full((n, k1), _PAD_IDX, dtype=np.int64)
        p3 = np.full((n, k1), _PAD_IDX, dtype=np.int64)
        pn1 = np.full(n, _PAD_IDX, dtype=np.int64)
        pn = np.full(n, _PAD_IDX, dtype=np.int64)
        len_k = np.zeros((n, k1), dtype=np.int64)
        avail_mask = np.zeros((n, k1), dtype=np.bool_)
        exact_k = np.full(n, -1, dtype=np.int64)
        poly_idx = np.full((n, _N_POLY_SITES), _PAD_IDX, dtype=np.int64)
        e1_mode = np.zeros(n, dtype=np.int64)
        e2_mode = np.zeros(n, dtype=np.int64)
        ir_mode = np.zeros(n, dtype=np.int64)
        conc_s = np.ones(n, dtype=np.float32)
        is_cf = np.zeros(n, dtype=np.bool_)
        n_flank_unknown = np.zeros(n, dtype=np.bool_)

        # Build padded full sequence window [f_{-K}..f_{-1}, peptide] for exact body means
        max_pep = max((len(r.peptide) for r in rows), default=1)
        seq_buf = np.full((n, kmax + max_pep), _PAD_IDX, dtype=np.int64)
        pep_lens = np.zeros(n, dtype=np.int64)

        for i, row in enumerate(rows):
            pep = row.peptide
            lp = len(pep)
            pep_lens[i] = lp
            if lp > 0:
                pb = np.frombuffer(pep.encode("ascii", errors="ignore"), dtype=np.uint8)
                pb = np.minimum(pb, 127)
                p_ids = _AA_LUT[pb]
                seq_buf[i, kmax : kmax + lp] = p_ids
                pn[i] = p_ids[lp - 1]
                pn1[i] = p_ids[lp - 2] if lp >= 2 else _PAD_IDX

            ctx = row.context
            is_nterm = bool(ctx.n_terminus)
            sn_raw = "" if is_nterm else (ctx.source_n or "")
            sn = sn_raw[-kmax:]
            lsn = len(sn)
            if lsn > 0:
                sb = np.frombuffer(sn.encode("ascii", errors="ignore"), dtype=np.uint8)
                sb = np.minimum(sb, 127)
                seq_buf[i, kmax - lsn : kmax] = _AA_LUT[sb]

            avail_mask[i, : lsn + 1] = True
            for k in range(lsn + 1):
                start = kmax - k
                tot_l = lp + k
                len_k[i, k] = min(tot_l, _MAX_LEN_BUCKET)
                if tot_l >= 1:
                    p1[i, k] = seq_buf[i, start]
                if tot_l >= 2:
                    p2[i, k] = seq_buf[i, start + 1]
                if tot_l >= 3:
                    p3[i, k] = seq_buf[i, start + 2]

            st = resolve_erap_state(row)
            e1_mode[i] = st.erap1_mode
            e2_mode[i] = st.erap2_mode
            ir_mode[i] = st.irap_mode
            conc_s[i] = st.conc_scale
            is_cf[i] = st.is_cell_free_erap
            n_flank_unknown[i] = (not is_nterm) and (lsn == 0) and (not st.is_cell_free_erap)
            if st.is_cell_free_erap:
                exact_k[i] = lsn
            if len(st.erap1_poly_residues) == _N_POLY_SITES:
                rb = np.frombuffer(st.erap1_poly_residues.encode("ascii"), dtype=np.uint8)
                poly_idx[i] = _AA_LUT[np.minimum(rb, 127)]

        def _t(arr: np.ndarray) -> torch.Tensor:
            t = torch.from_numpy(arr)
            return t.pin_memory() if pin_memory else t

        return {
            "p1": _t(p1),
            "p2": _t(p2),
            "p3": _t(p3),
            "pn1": _t(pn1),
            "pn": _t(pn),
            "seq_buf": _t(seq_buf),
            "pep_lens": _t(pep_lens),
            "len_k": _t(len_k),
            "avail_mask": _t(avail_mask),
            "exact_k": _t(exact_k),
            "poly_idx": _t(poly_idx),
            "e1_mode": _t(e1_mode),
            "e2_mode": _t(e2_mode),
            "ir_mode": _t(ir_mode),
            "conc_scale": _t(conc_s),
            "is_cell_free": _t(is_cf),
            "n_flank_unknown": _t(n_flank_unknown),
        }

    def _prepare_batch_arrays(
        self,
        rows: Sequence[Observation],
        *,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Vectorized NumPy extraction of intermediate trimming steps ``k = 0..K``."""
        cpu_arrs = self.prepare_batch_arrays_cpu(rows, pin_memory=False)
        return {k: v.to(device=device) for k, v in cpu_arrs.items()}

    def compute_row_kinetics(
        self,
        rows: Sequence[Observation] | Mapping[str, torch.Tensor],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> dict[str, torch.Tensor]:
        """Compute per-step trimming rates, epitope generation, and cell-free digest logits.

        Accepts either ``Sequence[Observation]`` or pre-collated tensor dicts produced on a
        background CPU prefetch thread via ``prepare_batch_arrays_cpu()`` (0 ms GPU Python).
        """
        if isinstance(rows, Mapping):
            arrs = {
                k: (v if v.device == device else v.to(device=device, non_blocking=True))
                for k, v in rows.items()
            }
            n = int(arrs["pep_lens"].size(0))
        else:
            arrs = self._prepare_batch_arrays(rows, device=device)
            n = len(rows)
        kmax = self.max_precursor_ext
        k1 = kmax + 1

        # Embed sequence buffer & compute exact per-step body mean over [kmax-k .. kmax+L)
        seq_e = self.aa_emb(arrs["seq_buf"]).to(dtype=dtype)  # (N, K+max_pep, d_aa)
        valid_pos = (arrs["seq_buf"] != _PAD_IDX).to(dtype=dtype)  # (N, K+max_pep)
        # Prefix sums over positions for exact O(1) slice mean for every k = 0..K
        csum_e = torch.cat(
            [
                torch.zeros((n, 1, self.d_aa), device=device, dtype=dtype),
                torch.cumsum(seq_e * valid_pos.unsqueeze(-1), dim=1),
            ],
            dim=1,
        )
        csum_c = torch.cat(
            [
                torch.zeros((n, 1), device=device, dtype=dtype),
                torch.cumsum(valid_pos, dim=1),
            ],
            dim=1,
        )
        k_steps = torch.arange(k1, device=device)  # 0..K
        starts = (kmax - k_steps).unsqueeze(0).expand(n, k1)  # (N, K+1)
        ends = (kmax + arrs["pep_lens"]).unsqueeze(1).expand(n, k1)  # (N, K+1)
        e_start = torch.gather(csum_e, 1, starts.unsqueeze(-1).expand(n, k1, self.d_aa))
        e_end = torch.gather(csum_e, 1, ends.unsqueeze(-1).expand(n, k1, self.d_aa))
        c_start = torch.gather(csum_c, 1, starts)
        c_end = torch.gather(csum_c, 1, ends)
        body_mean = (e_end - e_start) / (c_end - c_start).clamp_min(1.0).unsqueeze(-1)

        e_p1 = self.aa_emb(arrs["p1"]).to(dtype=dtype)
        e_p2 = self.aa_emb(arrs["p2"]).to(dtype=dtype)
        e_p3 = self.aa_emb(arrs["p3"]).to(dtype=dtype)
        e_pn1 = self.aa_emb(arrs["pn1"]).to(dtype=dtype).unsqueeze(1).expand(n, k1, self.d_aa)
        e_pn = self.aa_emb(arrs["pn"]).to(dtype=dtype).unsqueeze(1).expand(n, k1, self.d_aa)

        len_f = arrs["len_k"].to(dtype=dtype)
        len_norm = ((len_f - 9.0) / 5.0).unsqueeze(-1)
        len_short = (arrs["len_k"] <= 9).to(dtype=dtype).unsqueeze(-1)
        base_feat = torch.cat(
            [e_p1, e_p2, e_p3, e_pn1, e_pn, body_mean, len_norm, len_short], dim=-1
        )

        # ERAP1 sequence-grounded allotype conditioning (9 polymorphic sites -> d_aa)
        poly_flat = (
            self.aa_emb(arrs["poly_idx"]).to(dtype=dtype).reshape(n, _N_POLY_SITES * self.d_aa)
        )
        z_erap1_poly = self.poly_site_proj(poly_flat)  # (N, d_aa)
        poly_scale = self.poly_rate_scale(z_erap1_poly)  # (N, 1)
        e1_feat = torch.cat([base_feat, z_erap1_poly.unsqueeze(1).expand(n, k1, self.d_aa)], dim=-1)

        # Per-step raw logits + explicit enzyme-specific length-ruler curves
        l_idx = arrs["len_k"]
        raw_e1 = (
            self.erap1_step_net(e1_feat).squeeze(-1)
            + self.erap1_length_curve.to(dtype=dtype)[l_idx]
            + poly_scale
        )
        raw_e2 = (
            self.erap2_step_net(base_feat).squeeze(-1)
            + self.erap2_length_curve.to(dtype=dtype)[l_idx]
        )
        raw_ir = (
            self.irap_step_net(base_feat).squeeze(-1)
            + self.irap_length_curve.to(dtype=dtype)[l_idx]
        )

        # Hard biophysical X-Pro stop gate: P2 == 'P' suppresses trimming by 10,000x
        is_xpro = arrs["p2"] == _PRO_IDX
        xpro_gate = torch.where(
            is_xpro,
            torch.full_like(raw_e1, self.xpro_residual),
            torch.ones_like(raw_e1),
        )
        avail_f = arrs["avail_mask"].to(dtype=dtype)
        lam_e1 = xpro_gate * F.softplus(raw_e1) * avail_f
        lam_e2 = xpro_gate * F.softplus(raw_e2) * avail_f
        lam_ir = xpro_gate * F.softplus(raw_ir) * avail_f

        # Resolve per-row enzyme activities (c_ERAP1, c_ERAP2, c_IRAP)
        act_tbl = self._activity_table(device=device, dtype=dtype)
        c_scale = arrs["conc_scale"].to(dtype=dtype)
        c_e1 = act_tbl[arrs["e1_mode"]] * c_scale
        c_e2 = act_tbl[arrs["e2_mode"]] * c_scale
        c_ir = act_tbl[arrs["ir_mode"]] * c_scale

        # Precursor supply weights w_k over valid upstream flank lengths (0..K_avail)
        sup_logits = (
            self.precursor_supply_logits.to(device=device, dtype=dtype).unsqueeze(0).expand(n, k1)
        )
        sup_masked = sup_logits.masked_fill(~arrs["avail_mask"], -1e4)
        w_cellular = torch.softmax(sup_masked.float(), dim=-1).to(dtype=dtype)

        # For synthetic cell-free digests with known precursor_peptide length k_exact,
        # place probability mass 1.0 at k_exact.
        has_exact = arrs["exact_k"] >= 0
        exact_oh = F.one_hot(arrs["exact_k"].clamp(0, kmax), num_classes=k1).to(dtype=dtype)
        w_supply = torch.where(has_exact.unsqueeze(-1), exact_oh, w_cellular)

        gamma_clear = (
            F.softplus(self.log_gamma_clear).to(device=device, dtype=dtype).clamp_min(1e-4)
        )
        p_gen = self._compute_epitope_generation(
            lam_e1=lam_e1,
            lam_e2=lam_e2,
            lam_ir=lam_ir,
            c_e1=c_e1,
            c_e2=c_e2,
            c_ir=c_ir,
            w_supply=w_supply,
            gamma_clear=gamma_clear,
        )

        # Cell-free digest survival probability (generation * non-destruction of mature s_0)
        lam_tot_0 = c_e1 * lam_e1[:, 0] + c_e2 * lam_e2[:, 0] + c_ir * lam_ir[:, 0]
        gamma_stop = (
            F.softplus(self.log_cell_free_stop).to(device=device, dtype=dtype).clamp_min(1e-4)
        )
        p_cf_survive = gamma_stop / (gamma_stop + lam_tot_0)
        p_cf_net = (p_gen * p_cf_survive).clamp(1e-5, 1.0 - 1e-5)
        cf_scale = F.softplus(self.cell_free_logit_scale_raw).to(device=device, dtype=dtype)
        cf_logit = cf_scale * torch.logit(p_cf_net.float()).to(
            dtype=dtype
        ) + self.cell_free_logit_bias.to(device=device, dtype=dtype)

        if self.training and "n_flank_unknown" in arrs:
            known_cellular = (~arrs["n_flank_unknown"]) & (~arrs["is_cell_free"])
            if bool(known_cellular.any()):
                with torch.no_grad():
                    cur_mean = torch.log(p_gen.detach().float()[known_cellular]).mean()
                    ema_buf = self.known_flank_log_pgen_ema
                    assert isinstance(ema_buf, torch.Tensor)
                    ema_buf.mul_(0.95).add_(cur_mean.to(device=ema_buf.device) * 0.05)

        return {
            "lam_erap1": lam_e1,  # (N, K+1)
            "lam_erap2": lam_e2,  # (N, K+1)
            "lam_irap": lam_ir,  # (N, K+1)
            "c_erap1": c_e1,  # (N,)
            "c_erap2": c_e2,  # (N,)
            "c_irap": c_ir,  # (N,)
            "w_supply": w_supply,  # (N, K+1)
            "gamma_clear": gamma_clear,
            "epitope_generation": p_gen,  # (N,)
            "cell_free_logit": cf_logit,  # (N,)
            "is_cell_free_erap": arrs["is_cell_free"],  # (N,) bool
            "n_flank_unknown": arrs["n_flank_unknown"],  # (N,) bool
        }

    @staticmethod
    def _compute_epitope_generation(
        *,
        lam_e1: torch.Tensor,
        lam_e2: torch.Tensor,
        lam_ir: torch.Tensor,
        c_e1: torch.Tensor,
        c_e2: torch.Tensor,
        c_ir: torch.Tensor,
        w_supply: torch.Tensor,
        gamma_clear: torch.Tensor,
    ) -> torch.Tensor:
        """Compute sequential precursor-to-mature trimming probability ``P_gen`` in O(K) ops."""
        lam_tot = (
            c_e1.unsqueeze(-1) * lam_e1 + c_e2.unsqueeze(-1) * lam_e2 + c_ir.unsqueeze(-1) * lam_ir
        )
        # Steps j = 1..K must trim sequentially to reach mature epitope s_0
        q_steps = lam_tot[:, 1:] / (lam_tot[:, 1:] + gamma_clear)
        s_cum = torch.cumprod(q_steps, dim=1)  # (N, K)
        s_all = torch.cat([torch.ones_like(s_cum[:, :1]), s_cum], dim=1)  # (N, K+1), S_0 = 1
        return (w_supply * s_all).sum(dim=1).clamp(1e-5, 1.0)

    def score_candidates(
        self,
        row_kinetics: dict[str, torch.Tensor],
        *,
        cand_row_t: torch.Tensor,
        c_kd: torch.Tensor,
        kd_center: torch.Tensor,
        c_endog: torch.Tensor,
        c_open_gate: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        """Compute Class-I over-trimming survival & strictly Class-I presentation delta."""
        dt = c_kd.dtype
        dev = c_kd.device
        a_bind = F.softplus(self.mhc_capture_slope_raw).to(device=dev, dtype=dt)
        b_bind = self.mhc_capture_bias.to(device=dev, dtype=dt)
        log_k_bind = (a_bind * (kd_center - c_kd) + b_bind).clamp(-12.0, 12.0)
        k_bind = torch.exp(log_k_bind.float()).to(dtype=dt)

        c_lam_e1_0 = row_kinetics["lam_erap1"][:, 0].index_select(0, cand_row_t)
        c_lam_e2_0 = row_kinetics["lam_erap2"][:, 0].index_select(0, cand_row_t)
        c_e1 = row_kinetics["c_erap1"].index_select(0, cand_row_t)
        c_e2 = row_kinetics["c_erap2"].index_select(0, cand_row_t)
        c_p_gen = row_kinetics["epitope_generation"].index_select(0, cand_row_t)

        lam_mature = c_e1 * c_lam_e1_0 + c_e2 * c_lam_e2_0
        p_survive = (k_bind / (k_bind + lam_mature)).clamp(1e-5, 1.0)

        # Strict Class-I / closed-groove AND endogenous delivery gate (exact 0.0 on Class II!)
        if c_open_gate is not None:
            class1_gate = (1.0 - c_open_gate.to(dtype=dt)).clamp(0.0, 1.0)
        else:
            class1_gate = torch.ones_like(c_endog)
        eff_gate = class1_gate * c_endog.to(dtype=dt)

        alpha = F.softplus(self.pres_scale_raw).to(device=dev, dtype=dt)
        log_p_gen = torch.log(c_p_gen.float()).to(dtype=dt)
        n_flk_unk = row_kinetics.get("n_flank_unknown")
        if isinstance(n_flk_unk, torch.Tensor):
            c_unk = n_flk_unk.index_select(0, cand_row_t)
            ema_buf = self.known_flank_log_pgen_ema
            assert isinstance(ema_buf, torch.Tensor)
            base_lp = ema_buf.to(device=dev, dtype=dt).expand_as(log_p_gen)
            log_p_gen = torch.where(c_unk, base_lp, log_p_gen)
        log_net = log_p_gen + torch.log(p_survive.float()).to(dtype=dt)
        delta_pres = eff_gate * alpha * log_net
        return {
            "delta_pres": delta_pres,
            "overtrimming_survival": p_survive,
            "epitope_generation": c_p_gen,
            "k_bind": k_bind,
            "class1_gate": eff_gate,
        }

    def compute_panel_readouts(
        self,
        row_kinetics: dict[str, torch.Tensor],
        *,
        best_cand_kd: torch.Tensor | None = None,
        kd_center: torch.Tensor | None = None,
        best_open_gate: torch.Tensor | None = None,
        row_endog: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute biologist-friendly ERAP1/ERAP2 readouts & analytical KO deltas in O(1) ops."""
        lam_e1 = row_kinetics["lam_erap1"]
        lam_e2 = row_kinetics["lam_erap2"]
        lam_ir = row_kinetics["lam_irap"]
        w_sup = row_kinetics["w_supply"]
        gamma = row_kinetics["gamma_clear"]
        n = lam_e1.size(0)
        dev = lam_e1.device
        dt = lam_e1.dtype

        ones = torch.ones((n,), device=dev, dtype=dt)
        zeros = torch.zeros((n,), device=dev, dtype=dt)
        p_gen_e1 = self._compute_epitope_generation(
            lam_e1=lam_e1,
            lam_e2=lam_e2,
            lam_ir=lam_ir,
            c_e1=ones,
            c_e2=zeros,
            c_ir=zeros,
            w_supply=w_sup,
            gamma_clear=gamma,
        )
        p_gen_e2 = self._compute_epitope_generation(
            lam_e1=lam_e1,
            lam_e2=lam_e2,
            lam_ir=lam_ir,
            c_e1=zeros,
            c_e2=ones,
            c_ir=zeros,
            w_supply=w_sup,
            gamma_clear=gamma,
        )
        p_gen_both = self._compute_epitope_generation(
            lam_e1=lam_e1,
            lam_e2=lam_e2,
            lam_ir=lam_ir,
            c_e1=ones,
            c_e2=ones,
            c_ir=zeros,
            w_supply=w_sup,
            gamma_clear=gamma,
        )
        out: dict[str, torch.Tensor] = {
            "erap1_trimming_rate": lam_e1[:, 0],
            "erap2_trimming_rate": lam_e2[:, 0],
            "erap1_epitope_generation": p_gen_e1,
            "erap2_epitope_generation": p_gen_e2,
            "erap_epitope_generation": p_gen_both,
        }
        if best_cand_kd is not None and kd_center is not None:
            a_bind = F.softplus(self.mhc_capture_slope_raw).to(device=dev, dtype=dt)
            b_bind = self.mhc_capture_bias.to(device=dev, dtype=dt)
            k_bind = torch.exp(
                (a_bind * (kd_center.to(device=dev, dtype=dt) - best_cand_kd.to(dtype=dt)) + b_bind)
                .clamp(-12.0, 12.0)
                .float()
            ).to(dtype=dt)
            c_e1_act = row_kinetics["c_erap1"]
            c_e2_act = row_kinetics["c_erap2"]
            p_surv_act = (
                k_bind / (k_bind + c_e1_act * lam_e1[:, 0] + c_e2_act * lam_e2[:, 0])
            ).clamp(1e-5, 1.0)
            p_surv_e1ko = (k_bind / (k_bind + c_e2_act * lam_e2[:, 0])).clamp(1e-5, 1.0)
            p_surv_e2ko = (k_bind / (k_bind + c_e1_act * lam_e1[:, 0])).clamp(1e-5, 1.0)

            p_gen_act = row_kinetics["epitope_generation"]
            p_gen_e1ko = self._compute_epitope_generation(
                lam_e1=lam_e1,
                lam_e2=lam_e2,
                lam_ir=lam_ir,
                c_e1=zeros,
                c_e2=c_e2_act,
                c_ir=zeros,
                w_supply=w_sup,
                gamma_clear=gamma,
            )
            p_gen_e2ko = self._compute_epitope_generation(
                lam_e1=lam_e1,
                lam_e2=lam_e2,
                lam_ir=lam_ir,
                c_e1=c_e1_act,
                c_e2=zeros,
                c_ir=zeros,
                w_supply=w_sup,
                gamma_clear=gamma,
            )

            alpha = F.softplus(self.pres_scale_raw).to(device=dev, dtype=dt)
            c1_gate = (
                (1.0 - best_open_gate.to(dtype=dt)).clamp(0.0, 1.0)
                if best_open_gate is not None
                else ones
            )
            endog = row_endog.to(dtype=dt) if row_endog is not None else ones
            eff = c1_gate * endog
            log_act = torch.log(p_gen_act.float()) + torch.log(p_surv_act.float())
            log_e1ko = torch.log(p_gen_e1ko.float()) + torch.log(p_surv_e1ko.float())
            log_e2ko = torch.log(p_gen_e2ko.float()) + torch.log(p_surv_e2ko.float())

            out["erap_overtrimming_survival"] = p_surv_act
            out["erap1_ko_presentation_delta"] = eff * alpha * (log_e1ko - log_act).to(dtype=dt)
            out["erap2_ko_presentation_delta"] = eff * alpha * (log_e2ko - log_act).to(dtype=dt)
        return out


__all__ = [
    "MechanisticERAPModule",
    "ResolvedERAPState",
    "resolve_erap_state",
]
