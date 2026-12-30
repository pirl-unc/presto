"""Sequence- and allele-specific antigen-processing KO motif probes.

Tests whether a trained Presto model learned true mechanistic, sequence-dependent
processing biology (rather than only global scalar shifts) across 6 canonical
immunology benchmarks:

  1. B2M KO (broad Class I collapse baseline: mean & across-peptide dispersion)
  2. TAP1 KO (ER signal-peptide / hydrophobic TAP-independent escape vs. cytosolic)
  3. ERAP1 KO (peptide-length shift >=11-mer vs. 8-9-mer AND P2-Proline X-Pro resistance)
  4. TAPBP / Tapasin KO (allele-specific HLA-B*44:02 Asp116 vs. HLA-B*44:05 Tyr116)
  5. PSMB8 / IFNG immunoproteasome (C-terminal P_omega chymotrypsin-like Y/F/W/L vs. acidic D/E)
  6. HLA-DM differential Class II editing (DM-resistant stable P1-anchor vs. DM-sensitive/CLIP)

Zero TEST rows are accessed; every probe uses canonical curated sequence panels and
genuine IMGT groove sequences resolved via ``mhcseqs``.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Callable, Sequence

from ..data.hitlist_binding_expansion import FastGrooveResolver
from ..data.modular import Component, Context, ContextAssertion, Exposure, MHCInput, Observation


# Curated biophysical motif panels (peptide, n_flank, c_flank, n_terminus, c_terminus)
_TAP_SIGNAL_PANEL: tuple[tuple[str, str, str, bool, bool], ...] = (
    ("VLLVLLVLA", "", "GVLAALVLL", True, False),
    ("MLLAVLYCL", "", "LWSFQTSAG", True, False),
    ("VLLGVKLFV", "", "ALLLGSVLA", True, False),
    ("ALLLVLLAL", "", "GAAAGVLLA", True, False),
    ("LLVLLVLLA", "", "LGAPGSALA", True, False),
    ("VLALLLVLA", "", "GAASQALLL", True, False),
    ("MLVLLVLLV", "", "AAASGVLAL", True, False),
    ("ALLALLLVL", "", "GSAAGVLLA", True, False),
)

_TAP_CYTOSOLIC_PANEL: tuple[tuple[str, str, str, bool, bool], ...] = (
    ("GILGFVFTL", "KTRPILSPLTK", "TVPSERGLQ", False, False),
    ("NLVPMVATV", "AGILARNLVPM", "QGQNLKYQE", False, False),
    ("SLLQHLIGL", "KDKELKPRQES", "SNLTHVLYP", False, False),
    ("ELAGIGILTV", "GHSYTTAEEL", "ILGVLGGAG", False, False),
    ("YLQPRTFLL", "LPIGINITRFQ", "KYNENGTIT", False, False),
    ("GLCTLVAML", "DEVEFLGHYP", "LEETSVMLS", False, False),
    ("KLGGALQAK", "AEVDEKDRKAK", "TEVKDQLEK", False, False),
    ("KVAELVHFL", "KDRQEQEKLK", "LLKYRAREP", False, False),
)

_ERAP1_SHORT_PANEL: tuple[tuple[str, str, str], ...] = (
    ("GILGFVFTL", "PILSPLTK", "TVPSERGL"),
    ("NLVPMVATV", "GILARNLV", "QGQNLKYQ"),
    ("SLLQHLIGL", "ELKPRQES", "SNLTHVLY"),
    ("YLQPRTFLL", "GINITRFQ", "KYNENGTI"),
    ("GLCTLVAML", "VEFLGHYP", "LEETSVML"),
    ("FLPSDFFPSV", "MDIDPYKE", "RDLLDTAS"),
    ("YMLDLQPET", "GQAEPDRA", "TDLYCYEQ"),
    ("LLWNGPMAV", "KGEVKKAL", "RSLVLLAL"),
)

_ERAP1_LONG_PANEL: tuple[tuple[str, str, str], ...] = (
    ("LTKGILGFVFTL", "KTRPILSP", "TVPSERGL"),
    ("ARNNLVPMVATV", "QAGILARN", "QGQNLKYQ"),
    ("QESSLLQHLIGL", "KDKELKPR", "SNLTHVLY"),
    ("RFQYLQPRTFLL", "LPIGINIT", "KYNENGTI"),
    ("HYPGLCTLVAML", "QDEVEFLG", "LEETSVML"),
    ("YKEFLPSDFFPSV", "MDIDPYKE", "RDLLDTAS"),
    ("DRAYMLDLQPET", "HGQAEPDR", "TDLYCYEQ"),
    ("KALLLWNGPMAV", "SKGEVKKA", "RSLVLLAL"),
)

# Matched 9-mer P2-Proline (X-Pro ERAP1-resistant on B*07:02) vs P2-non-Proline (ERAP1-trimmed)
_ERAP1_P2_PRO_PANEL: tuple[tuple[str, str, str], ...] = (
    ("APRTLVLLL", "KREALLKA", "SAALALTET"),
    ("TPRVTGGGAM", "QPPWQAGI", "AGASTSAGR"),
    ("RPRGEVICL", "KAGSLKRE", "EALQRLKAE"),
    ("SPQYSWRII", "KLEDVKKL", "NKTGRLSVE"),
    ("LPRQLAVAV", "QAEVKRLL", "GSLDVTQAL"),
    ("KPRPDVTNEL", "EALKRQVE", "KAVKSLQEL"),
    ("APRGPHGGA", "KRLVQEAL", "VLLAGALSL"),
    ("LPKPPKPVS", "KREAVQKL", "KLVETQALD"),
)

_ERAP1_P2_NONPRO_PANEL: tuple[tuple[str, str, str], ...] = (
    ("ALRTLVLLL", "KREALLKA", "SAALALTET"),
    ("TLRVTGGGAM", "QPPWQAGI", "AGASTSAGR"),
    ("RLRGEVICL", "KAGSLKRE", "EALQRLKAE"),
    ("SLQYSWRII", "KLEDVKKL", "NKTGRLSVE"),
    ("LLRQLAVAV", "QAEVKRLL", "GSLDVTQAL"),
    ("KLRPDVTNEL", "EALKRQVE", "KAVKSLQEL"),
    ("ALRGPHGGA", "KRLVQEAL", "VLLAGALSL"),
    ("LLKPPKPVS", "KREAVQKL", "KLVETQALD"),
)

# Matched B*44 motif peptides (P2=E, P_omega=F/W/Y) for tapasin-dependent B*44:02 vs B*44:05
_TAPBP_B44_PANEL: tuple[tuple[str, str, str], ...] = (
    ("EEFGRAFSF", "KLQAEVKR", "GSLDVTQAL"),
    ("KEVEQNSYEF", "QAEVKRLL", "KAVKSLQEL"),
    ("SEIDTVAKY", "KLEDVKKL", "NKTGRLSVE"),
    ("GEVHPQYNW", "KAGSLKRE", "EALQRLKAE"),
    ("DEYGGALAF", "KREALLKA", "SAALALTET"),
    ("AEIQGNINHV", "QPPWQAGI", "AGASTSAGR"),
    ("EEVPPQILF", "KRLVQEAL", "VLLAGALSL"),
    ("AENLKKQTY", "KREAVQKL", "KLVETQALD"),
)

# Matched C-terminal pairs: hydrophobic/aromatic P_omega vs acidic D/E
_PSMB8_BASE_CORES: tuple[tuple[str, str, str], ...] = (
    ("GILGFVFT", "PILSPLTK", "TVPSERGL"),
    ("NLVPMVAT", "GILARNLV", "QGQNLKYQ"),
    ("SLLQHLIG", "ELKPRQES", "SNLTHVLY"),
    ("YLQPRTFL", "GINITRFQ", "KYNENGTI"),
    ("GLCTLVAM", "VEFLGHYP", "LEETSVML"),
    ("KVAELVHF", "DRQEQEKL", "LLKYRARE"),
)

# Class II HLA-DRB1*01:01 DM-resistant (strong P1 anchor) vs DM-sensitive (CLIP-like)
_DM_RESISTANT_PANEL: tuple[tuple[str, str, str], ...] = (
    ("PKYVKQNTLKLAT", "CPKYVKQN", "GMRNVPEK"),
    ("GELIGILNAAKVPAD", "KAGELIGI", "TEVSLQAL"),
    ("AAYSDQATPLLLSPR", "KREAAYSD", "GSLDVTQA"),
    ("QFIKYANVSKLAAVA", "KLEQFIKY", "NKTGRLSV"),
    ("LFFLLVLYCLALVLL", "KRALFFLL", "SAALALTE"),
    ("KAFSPEVIPMFSALS", "QAEKAFSP", "EGATPQDL"),
)

_DM_SENSITIVE_CLIP_PANEL: tuple[tuple[str, str, str], ...] = (
    ("PVSKMRMATPLLMQA", "LPKPPKPV", "LPMGALPQ"),
    ("KMRMATPLLMQALPM", "KPPKPVSK", "GALPQGPM"),
    ("GGAMRMATPLLMQAG", "KREGGAMR", "GSLDVTQA"),
    ("AAAKAAAKAAAKAAA", "KREAAAKA", "SAALALTE"),
    ("SGGSGGSGGSGGSGG", "KRESGGSG", "NKTGRLSV"),
    ("PPATMRMATPLLMQP", "QAEPPATM", "EGATPQDL"),
)


def _mean_std(vals: Sequence[float]) -> tuple[float, float]:
    n = len(vals)
    if n == 0:
        return 0.0, 0.0
    mu = sum(vals) / n
    var = sum((x - mu) ** 2 for x in vals) / max(1, n)
    return mu, math.sqrt(var)


def _resolve_mhc(resolver: FastGrooveResolver | None, allele: str, mhc_class: str) -> MHCInput:
    if resolver is not None:
        g = resolver.resolve(allele, mhc_class)
        if g is not None:
            return MHCInput(groove1=g[0], groove2=g[1], mhc_class=mhc_class)
    # Deterministic fallback for synthetic unit-test environments without mhcseqs CSV
    seed_a = ("GSHSMRYF" * 12)[:90]
    seed_b = ("GSHTLQRMY" * 11)[:90]
    if allele.endswith("44:02"):
        seed_b = seed_b[:25] + "D" + seed_b[26:]
    elif allele.endswith("44:05"):
        seed_b = seed_b[:25] + "Y" + seed_b[26:]
    elif allele.endswith("07:02"):
        seed_a = (
            "GSHSMRYFYTSVSRPGRGEPRFISVGYVDDTQFVRFDSDAASPREEPRAPWIEQEGPEYWDRNTQIYKAQAQTDRESLRNLRGYY"
            "NQSEA"
        )
    elif mhc_class == "II":
        seed_a = (
            "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
        )
        seed_b = (
            "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGV"
            "GESFT"
        )
    return MHCInput(groove1=seed_a, groove2=seed_b, mhc_class=mhc_class)


def _make_obs(
    peptide: str,
    mhc: MHCInput,
    *,
    source_n: str = "",
    source_c: str = "",
    n_terminus: bool = False,
    c_terminus: bool = False,
    ctx: Context | None = None,
) -> Observation:
    base_ctx = Context(
        source_n=source_n,
        source_c=source_c,
        n_terminus=n_terminus,
        c_terminus=c_terminus,
    )
    if ctx is not None:
        base_ctx = replace(
            base_ctx,
            components=ctx.components,
            cytokines=ctx.cytokines,
            interventions=ctx.interventions,
            cell_type=ctx.cell_type,
        )
    return Observation(
        observation_id=f"probe_{peptide}_{mhc.mhc_class}",
        endpoint="elution_observation",
        peptide=peptide,
        mhc=(mhc,),
        context=base_ctx,
        value=0.0,
        unit="binary",
        source="ko_motif_probe",
    )


def _predict_deltas(
    predictor: Any,
    base_obs: Sequence[Observation],
    ctx_a: Callable[[Context], Context],
    ctx_b: Callable[[Context], Context],
) -> list[float]:
    rows_a = [replace(o, context=ctx_a(o.context)) for o in base_obs]
    rows_b = [replace(o, context=ctx_b(o.context)) for o in base_obs]
    if hasattr(predictor, "forward_batch"):
        import torch

        with torch.inference_mode():
            out_a = predictor.forward_batch(rows_a, compute_receptors=False)
            out_b = predictor.forward_batch(rows_b, compute_receptors=False)
        va = out_a["primary_mu"].detach().float().cpu().tolist()
        vb = out_b["primary_mu"].detach().float().cpu().tolist()
        return [float(a) - float(b) for a, b in zip(va, vb, strict=True)]
    pred_a = predictor.predict(rows_a, unsupported_apc_policy="unknown")
    pred_b = predictor.predict(rows_b, unsupported_apc_policy="unknown")
    return [float(a["logit"]) - float(b["logit"]) for a, b in zip(pred_a, pred_b, strict=True)]


def _intervention_ctx(gene: str, mode: str) -> Callable[[Context], Context]:
    """Build a Context modifier for KO / WT / OE matching the canonical training contract."""
    if mode == "wt":
        return lambda c: c
    if mode == "ko":
        return lambda c: replace(
            c,
            interventions={f"knockout:{gene}": ContextAssertion("present")},
        )
    if mode == "oe":
        return lambda c: replace(
            c,
            interventions={f"overexpression:{gene}": ContextAssertion("present")},
        )
    raise ValueError(f"Unsupported mode: {mode}")


def run_ko_motif_probes(
    predictor: Any,
    *,
    use_mhcseqs: bool = True,
) -> dict[str, Any]:
    """Run all 6 sequence- and allele-specific KO motif probes on a Presto predictor."""
    resolver: FastGrooveResolver | None = None
    if use_mhcseqs:
        try:
            resolver = FastGrooveResolver()
        except Exception:
            resolver = None

    mhc_a0201 = _resolve_mhc(resolver, "HLA-A*02:01", "I")
    mhc_b0702 = _resolve_mhc(resolver, "HLA-B*07:02", "I")
    mhc_b4402 = _resolve_mhc(resolver, "HLA-B*44:02", "I")
    mhc_b4405 = _resolve_mhc(resolver, "HLA-B*44:05", "I")
    mhc_dr0101 = _resolve_mhc(resolver, "HLA-DRB1*01:01", "II")

    # 1. B2M KO broad Class I collapse baseline
    b2m_obs = [
        _make_obs(p, mhc_a0201, source_n=nf, source_c=cf, n_terminus=nt, c_terminus=ct)
        for p, nf, cf, nt, ct in (_TAP_CYTOSOLIC_PANEL[:6] + _TAP_SIGNAL_PANEL[:4])
    ] + [_make_obs(p, mhc_b0702, source_n=nf, source_c=cf) for p, nf, cf in _ERAP1_P2_PRO_PANEL[:4]]
    b2m_deltas = _predict_deltas(
        predictor, b2m_obs, _intervention_ctx("B2M", "ko"), _intervention_ctx("B2M", "wt")
    )
    b2m_mean, b2m_sd = _mean_std(b2m_deltas)

    # 2. TAP1 KO signal-peptide / hydrophobic escape vs. cytosolic TAP-dependent
    tap_sig_obs = [
        _make_obs(p, mhc_a0201, source_n=nf, source_c=cf, n_terminus=nt, c_terminus=ct)
        for p, nf, cf, nt, ct in _TAP_SIGNAL_PANEL
    ]
    tap_cyt_obs = [
        _make_obs(p, mhc_a0201, source_n=nf, source_c=cf, n_terminus=nt, c_terminus=ct)
        for p, nf, cf, nt, ct in _TAP_CYTOSOLIC_PANEL
    ]
    tap_sig_d = _predict_deltas(
        predictor, tap_sig_obs, _intervention_ctx("TAP1", "ko"), _intervention_ctx("TAP1", "wt")
    )
    tap_cyt_d = _predict_deltas(
        predictor, tap_cyt_obs, _intervention_ctx("TAP1", "ko"), _intervention_ctx("TAP1", "wt")
    )
    tap_sig_mu, tap_sig_sd = _mean_std(tap_sig_d)
    tap_cyt_mu, tap_cyt_sd = _mean_std(tap_cyt_d)

    # 3. ERAP1 KO length shift + P2-Proline (X-Pro) resistance
    erap_short_obs = [
        _make_obs(p, mhc_a0201, source_n=nf, source_c=cf) for p, nf, cf in _ERAP1_SHORT_PANEL
    ]
    erap_long_obs = [
        _make_obs(p, mhc_a0201, source_n=nf, source_c=cf) for p, nf, cf in _ERAP1_LONG_PANEL
    ]
    erap_p2p_obs = [
        _make_obs(p, mhc_b0702, source_n=nf, source_c=cf) for p, nf, cf in _ERAP1_P2_PRO_PANEL
    ]
    erap_nonp_obs = [
        _make_obs(p, mhc_b0702, source_n=nf, source_c=cf) for p, nf, cf in _ERAP1_P2_NONPRO_PANEL
    ]

    erap_s_d = _predict_deltas(
        predictor,
        erap_short_obs,
        _intervention_ctx("ERAP1", "ko"),
        _intervention_ctx("ERAP1", "wt"),
    )
    erap_l_d = _predict_deltas(
        predictor, erap_long_obs, _intervention_ctx("ERAP1", "ko"), _intervention_ctx("ERAP1", "wt")
    )
    erap_p2p_d = _predict_deltas(
        predictor, erap_p2p_obs, _intervention_ctx("ERAP1", "ko"), _intervention_ctx("ERAP1", "wt")
    )
    erap_nonp_d = _predict_deltas(
        predictor, erap_nonp_obs, _intervention_ctx("ERAP1", "ko"), _intervention_ctx("ERAP1", "wt")
    )
    erap_s_mu, _ = _mean_std(erap_s_d)
    erap_l_mu, _ = _mean_std(erap_l_d)
    erap_p2p_mu, _ = _mean_std(erap_p2p_d)
    erap_nonp_mu, _ = _mean_std(erap_nonp_d)

    # 4. TAPBP (Tapasin) KO allele-dependency: HLA-B*44:02 (dependent) vs HLA-B*44:05 (independent)
    tapbp_4402_obs = [
        _make_obs(p, mhc_b4402, source_n=nf, source_c=cf) for p, nf, cf in _TAPBP_B44_PANEL
    ]
    tapbp_4405_obs = [
        _make_obs(p, mhc_b4405, source_n=nf, source_c=cf) for p, nf, cf in _TAPBP_B44_PANEL
    ]
    tapbp_4402_d = _predict_deltas(
        predictor,
        tapbp_4402_obs,
        _intervention_ctx("TAPBP", "ko"),
        _intervention_ctx("TAPBP", "wt"),
    )
    tapbp_4405_d = _predict_deltas(
        predictor,
        tapbp_4405_obs,
        _intervention_ctx("TAPBP", "ko"),
        _intervention_ctx("TAPBP", "wt"),
    )
    tapbp_4402_mu, tapbp_4402_sd = _mean_std(tapbp_4402_d)
    tapbp_4405_mu, tapbp_4405_sd = _mean_std(tapbp_4405_d)

    # 5. PSMB8 / IFNG immunoproteasome C-terminal P_omega shift: (Y/F/W/L) vs acidic (D/E)
    psmb_hydro_obs = [
        _make_obs(core + aa, mhc_a0201, source_n=nf, source_c=cf)
        for core, nf, cf in _PSMB8_BASE_CORES
        for aa in ("L", "Y", "F", "W")
    ]
    psmb_acid_obs = [
        _make_obs(core + aa, mhc_a0201, source_n=nf, source_c=cf)
        for core, nf, cf in _PSMB8_BASE_CORES
        for aa in ("D", "E")
    ]

    def ifng_pres(c):
        return replace(c, cytokines={"IFNG": Exposure("present")})

    def ifng_abs(c):
        return replace(c, cytokines={"IFNG": Exposure("absent")})

    ifng_hydro_d = _predict_deltas(predictor, psmb_hydro_obs, ifng_pres, ifng_abs)
    ifng_acid_d = _predict_deltas(predictor, psmb_acid_obs, ifng_pres, ifng_abs)
    ifng_hydro_mu, _ = _mean_std(ifng_hydro_d)
    ifng_acid_mu, _ = _mean_std(ifng_acid_d)

    def psmb8_hi(c):
        return replace(
            c, components={"PSMB8": Component("unknown", activity=8.0, unit="log1p_tpm")}
        )

    def psmb8_lo(c):
        return replace(
            c, components={"PSMB8": Component("unknown", activity=0.5, unit="log1p_tpm")}
        )

    try:
        psmb8_hydro_d = _predict_deltas(predictor, psmb_hydro_obs, psmb8_hi, psmb8_lo)
        psmb8_acid_d = _predict_deltas(predictor, psmb_acid_obs, psmb8_hi, psmb8_lo)
        psmb8_hydro_mu, _ = _mean_std(psmb8_hydro_d)
        psmb8_acid_mu, _ = _mean_std(psmb8_acid_d)
        psmb8_shift: float | None = psmb8_hydro_mu - psmb8_acid_mu
    except ValueError:
        psmb8_hydro_mu = psmb8_acid_mu = 0.0
        psmb8_shift = None

    # 6. HLA-DM differential Class II editing: DM-resistant stable cores vs DM-sensitive/CLIP
    dm_res_obs = [
        _make_obs(p, mhc_dr0101, source_n=nf, source_c=cf) for p, nf, cf in _DM_RESISTANT_PANEL
    ]
    dm_sens_obs = [
        _make_obs(p, mhc_dr0101, source_n=nf, source_c=cf) for p, nf, cf in _DM_SENSITIVE_CLIP_PANEL
    ]
    # Measure WT - KO (effect of having HLA-DM present)
    dm_res_d = _predict_deltas(
        predictor, dm_res_obs, _intervention_ctx("HLA-DM", "wt"), _intervention_ctx("HLA-DM", "ko")
    )
    dm_sens_d = _predict_deltas(
        predictor, dm_sens_obs, _intervention_ctx("HLA-DM", "wt"), _intervention_ctx("HLA-DM", "ko")
    )
    dm_res_mu, dm_res_sd = _mean_std(dm_res_d)
    dm_sens_mu, dm_sens_sd = _mean_std(dm_sens_d)

    # Cross-class isolation verification on the exact motif panels
    c2_bleed_b2m = max(
        abs(x)
        for x in _predict_deltas(
            predictor,
            dm_res_obs[:3],
            _intervention_ctx("B2M", "ko"),
            _intervention_ctx("B2M", "wt"),
        )
    )
    c2_bleed_tap1 = max(
        abs(x)
        for x in _predict_deltas(
            predictor,
            dm_res_obs[:3],
            _intervention_ctx("TAP1", "ko"),
            _intervention_ctx("TAP1", "wt"),
        )
    )
    c2_bleed_erap1 = max(
        abs(x)
        for x in _predict_deltas(
            predictor,
            dm_res_obs[:3],
            _intervention_ctx("ERAP1", "ko"),
            _intervention_ctx("ERAP1", "wt"),
        )
    )
    c1_bleed_dm = max(
        abs(x)
        for x in _predict_deltas(
            predictor,
            tap_cyt_obs[:3],
            _intervention_ctx("HLA-DM", "ko"),
            _intervention_ctx("HLA-DM", "wt"),
        )
    )
    c1_bleed_ciita = max(
        abs(x)
        for x in _predict_deltas(
            predictor,
            tap_cyt_obs[:3],
            _intervention_ctx("CIITA", "ko"),
            _intervention_ctx("CIITA", "wt"),
        )
    )
    max_bleed = max(c2_bleed_b2m, c2_bleed_tap1, c2_bleed_erap1, c1_bleed_dm, c1_bleed_ciita)

    return {
        "mhcseqs_resolved": resolver is not None,
        "cross_class_max_abs_bleed": round(max_bleed, 8),
        "b2m_broad_class1_ko": {
            "n_peptides": len(b2m_obs),
            "mean_ko_minus_wt": round(b2m_mean, 4),
            "std_across_peptides": round(b2m_sd, 4),
            "min_delta": round(min(b2m_deltas), 4),
            "max_delta": round(max(b2m_deltas), 4),
            "expected_broad_negative": b2m_mean < -0.2,
        },
        "tap1_ko_signal_peptide_escape": {
            "n_signal": len(tap_sig_obs),
            "n_cytosolic": len(tap_cyt_obs),
            "signal_peptide_ko_minus_wt": round(tap_sig_mu, 4),
            "signal_peptide_sd": round(tap_sig_sd, 4),
            "cytosolic_ko_minus_wt": round(tap_cyt_mu, 4),
            "cytosolic_sd": round(tap_cyt_sd, 4),
            "signal_minus_cytosolic_shift": round(tap_sig_mu - tap_cyt_mu, 4),
            "expected_direction_positive": (tap_sig_mu - tap_cyt_mu) > 0.0,
        },
        "erap1_ko_length_and_p2_proline": {
            "short_8_9_ko_minus_wt": round(erap_s_mu, 4),
            "long_11_13_ko_minus_wt": round(erap_l_mu, 4),
            "long_minus_short_shift": round(erap_l_mu - erap_s_mu, 4),
            "expected_length_positive": (erap_l_mu - erap_s_mu) > 0.0,
            "p2_proline_ko_minus_wt": round(erap_p2p_mu, 4),
            "p2_nonpro_ko_minus_wt": round(erap_nonp_mu, 4),
            "p2_pro_minus_nonpro_shift": round(erap_p2p_mu - erap_nonp_mu, 4),
            "expected_p2_pro_positive": (erap_p2p_mu - erap_nonp_mu) > 0.0,
        },
        "tapbp_ko_allele_specificity": {
            "n_peptides": len(_TAPBP_B44_PANEL),
            "b4402_dependent_ko_minus_wt": round(tapbp_4402_mu, 4),
            "b4402_sd": round(tapbp_4402_sd, 4),
            "b4405_independent_ko_minus_wt": round(tapbp_4405_mu, 4),
            "b4405_sd": round(tapbp_4405_sd, 4),
            "b4405_minus_b4402_shift": round(tapbp_4405_mu - tapbp_4402_mu, 4),
            "expected_direction_positive": (tapbp_4405_mu - tapbp_4402_mu) > 0.0,
        },
        "psmb8_ifng_p_omega_cleavage": {
            "n_hydrophobic_aromatic": len(psmb_hydro_obs),
            "n_acidic": len(psmb_acid_obs),
            "ifng_hydrophobic_aromatic_delta": round(ifng_hydro_mu, 4),
            "ifng_acidic_delta": round(ifng_acid_mu, 4),
            "ifng_aromatic_minus_acidic_shift": round(ifng_hydro_mu - ifng_acid_mu, 4),
            "expected_ifng_positive": (ifng_hydro_mu - ifng_acid_mu) > 0.0,
            "psmb8_tpm_hydrophobic_aromatic_delta": round(psmb8_hydro_mu, 4),
            "psmb8_tpm_acidic_delta": round(psmb8_acid_mu, 4),
            "psmb8_tpm_aromatic_minus_acidic_shift": (
                round(psmb8_shift, 4) if psmb8_shift is not None else None
            ),
        },
        "hla_dm_differential_editing": {
            "n_dm_resistant": len(dm_res_obs),
            "n_dm_sensitive_clip": len(dm_sens_obs),
            "dm_resistant_wt_minus_ko": round(dm_res_mu, 4),
            "dm_resistant_sd": round(dm_res_sd, 4),
            "dm_sensitive_clip_wt_minus_ko": round(dm_sens_mu, 4),
            "dm_sensitive_clip_sd": round(dm_sens_sd, 4),
            "resistant_minus_sensitive_shift": round(dm_res_mu - dm_sens_mu, 4),
            "expected_direction_positive": (dm_res_mu - dm_sens_mu) > 0.0,
        },
    }
