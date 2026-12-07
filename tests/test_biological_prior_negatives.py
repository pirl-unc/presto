"""Tests for cross-class MHC swap negatives, biological KO/OE counterfactuals, and APM polarity."""

from __future__ import annotations

from dataclasses import replace
import random

import torch

from presto.data.assay_measurement import AssayMethod, AssayTrack
from presto.data.biological_prior_negatives import (
    BIOLOGICAL_PERTURBATION_PRIORS,
    NON_ABLATION_REPERTOIRE_SHIFT_GENES,
    CrossClassSwapConfig,
    generate_apc_perturbation_counterfactuals,
    generate_cross_class_mhc_swaps,
)
from presto.data.modular import (
    Context,
    ContextAssertion,
    Exposure,
    MHCInput,
    Observation,
    TargetScale,
)
from presto.data.tcell_assay import TCellTrack
from presto.models.apc_state import apm_gene_direction
from presto.models.presto import Presto, PrestoConfig
from presto.training.apc_contrasts import APCContrastPool
from presto.training.modular import train_step

_G1_A02 = (
    "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
)
_G2_A02 = (
    "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQR"
)
_G1_B07 = (
    "GSHSMRYFYTSVSRPGRGEPRFISVGYVDDTQFVRFDSDAASPREEPRAPWIEQEGPEYWDRNTQIYKAQAQTDRESLRNLRGYYNQSEA"
)
_G2_B07 = (
    "GSHTLQSMYGCDVGPDGRLLRGHDQYAYDGKDYIALNEDLRSWTAADTAAQITQRKWEAAREAEQRRAYLEGECVEWLRRYLENGKDKLER"
)
_G1_DR1 = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPIT"
_G2_DR1 = (
    "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQR"
)

_MHC_A02 = MHCInput(
    groove1=_G1_A02,
    groove2=_G2_A02,
    mhc_class="I",
    provenance={"catalog_alleles": ["HLA-A*02:01"]},
)
_MHC_B07 = MHCInput(
    groove1=_G1_B07,
    groove2=_G2_B07,
    mhc_class="I",
    provenance={"catalog_alleles": ["HLA-B*07:02"]},
)
_MHC_HLA_E = MHCInput(
    groove1=_G1_A02,
    groove2=_G2_A02,
    mhc_class="I",
    provenance={"catalog_alleles": ["HLA-E*01:01"]},
)
_MHC_HLA_F = MHCInput(
    groove1=_G1_A02,
    groove2=_G2_A02,
    mhc_class="I",
    provenance={"catalog_alleles": ["HLA-F*01:01"]},
)
_MHC_DR1 = MHCInput(
    groove1=_G1_DR1,
    groove2=_G2_DR1,
    mhc_class="II",
    provenance={"catalog_alleles": ["HLA-DRB1*01:01"]},
)

_TCELL_TRACK = TCellTrack(
    family="soluble_factor_release", response="ifng_release", method="elispot"
)
_IC50_TRACK = AssayTrack(
    endpoint="ic50",
    preparation="purified",
    mechanism="competitive",
    detector="fluorescence",
)
_IC50_METHOD = AssayMethod(
    preparation="purified",
    mechanism="competitive",
    detector="fluorescence",
)


def _elut(
    oid: str,
    pep: str,
    mhc: MHCInput,
    *,
    val: float = 1.0,
    split: str = "train",
    ctx: Context | None = None,
    prov: dict | None = None,
) -> Observation:
    return Observation(
        observation_id=oid,
        endpoint="elution_observation",
        source="test_ms",
        peptide=pep,
        mhc=(mhc,),
        context=ctx or Context(source_n="KTRPILSP", source_c="TVPSERGL"),
        value=val,
        unit="binary",
        split=split,
        provenance=prov or {},
    )


def _tcell(
    oid: str,
    pep: str,
    mhc: MHCInput,
    coreceptor: str,
    *,
    val: float = 1.0,
    delivery: str = "endogenous",
    tcell_intensity: int | None = None,
    split: str = "train",
) -> Observation:
    return Observation(
        observation_id=oid,
        endpoint="tcell_response",
        source="test_tcell",
        peptide=pep,
        mhc=(mhc,),
        context=Context(coreceptor=coreceptor, delivery=delivery),
        value=val,
        unit="binary",
        tcell_track=_TCELL_TRACK,
        tcell_intensity=tcell_intensity,
        split=split,
    )


def _ic50(
    oid: str,
    pep: str,
    mhc: MHCInput,
    val: float,
    *,
    qualifier: str = "=",
    split: str = "train",
) -> Observation:
    return Observation(
        observation_id=oid,
        endpoint="ic50",
        source="test_bind",
        peptide=pep,
        mhc=(mhc,),
        value=val,
        qualifier=qualifier,
        unit="nM",
        assay_method=_IC50_METHOD,
        split=split,
    )


def test_cross_class_mhc_swaps_bidirectional_tcell_and_binding():
    rows = [
        _tcell("tc_i_cd8", "GILGFVFTL", _MHC_A02, "CD8", val=1.0, tcell_intensity=2),
        _tcell("tc_i_8mer", "SIINFEKL", _MHC_A02, "CD8", val=1.0),
        _tcell("tc_ii_cd4", "PKYVKQNTLKLAT", _MHC_DR1, "CD4", val=1.0, tcell_intensity=0),
        # Discordant T-cell positive should be skipped by default
        _tcell("tc_i_cd4_disc", "NLVPMVATV", _MHC_A02, "CD4", val=1.0),
        # Negative T-cell row should never be flipped
        _tcell("tc_i_neg", "SLLQHLIGL", _MHC_A02, "CD8", val=0.0),
        # Validation row must never be used
        _tcell("tc_val", "YLQPRTFLL", _MHC_A02, "CD8", val=1.0, split="validation"),
        # Strong Class I & II IC50 binders + weak binder (skipped) + ambiguous 12-mer (skipped)
        _ic50("b_i_strong", "GILGFVFTL", _MHC_A02, 25.0),
        _ic50("b_ii_strong", "PKYVKQNTLKLATAA", _MHC_DR1, 80.0),
        _ic50("b_i_weak", "AAAAAAAAA", _MHC_A02, 5000.0),
        _ic50("b_ambig_12", "GILGFVFTLAAA", _MHC_A02, 40.0),
        # Elution positives
        _elut("e_i", "GLCTLVAML", _MHC_A02, val=1.0),
        _elut("e_ii", "GELIGILNAAKVPAD", _MHC_DR1, val=1.0),
    ]

    swaps, stats = generate_cross_class_mhc_swaps(rows, random.Random(42))
    assert stats["generated_total"] == 6
    assert stats["skipped_too_short_for_class_ii"] == 1
    assert stats["skipped_discordant_tcell_parent"] == 1
    assert stats["skipped_non_train"] == 1
    assert stats["skipped_ambiguous_length"] == 1
    assert stats["dir:I_to_II"] == 3
    assert stats["dir:II_to_I"] == 3

    by_parent = {r.provenance["parent_observation_id"]: r for r in swaps}

    # Class I / CD8+ positive -> real Class II MHC negative, preserving CD8 coreceptor
    tc_i_swap = by_parent["tc_i_cd8"]
    assert tc_i_swap.mhc[0].mhc_class == "II"
    assert tc_i_swap.mhc[0].groove1 == _G1_DR1
    assert tc_i_swap.context.coreceptor == "CD8"
    assert tc_i_swap.value == 0.0
    assert tc_i_swap.provenance["swap_direction"] == "I_to_II"

    # Class II / CD4+ positive -> real Class I MHC negative, preserving CD4 coreceptor
    tc_ii_swap = by_parent["tc_ii_cd4"]
    assert tc_ii_swap.mhc[0].mhc_class == "I"
    assert tc_ii_swap.context.coreceptor == "CD4"
    assert tc_ii_swap.value == 0.0
    assert tc_ii_swap.provenance["swap_direction"] == "II_to_I"

    # Quantitative binding swaps are right-censored non-binders (> 20,000-50,000 nM)
    b_i_swap = by_parent["b_i_strong"]
    assert b_i_swap.mhc[0].mhc_class == "II"
    assert b_i_swap.qualifier == ">"
    assert 20000.0 <= b_i_swap.value <= 50000.0

    b_ii_swap = by_parent["b_ii_strong"]
    assert b_ii_swap.mhc[0].mhc_class == "I"
    assert b_ii_swap.qualifier == ">"
    assert 20000.0 <= b_ii_swap.value <= 50000.0

    # Elution swaps are binary 0.0
    assert by_parent["e_i"].mhc[0].mhc_class == "II" and by_parent["e_i"].value == 0.0
    assert by_parent["e_ii"].mhc[0].mhc_class == "I" and by_parent["e_ii"].value == 0.0


def test_cross_class_mhc_swaps_avoid_known_positive_collisions():
    # If the same peptide is genuinely positive on BOTH Class I and Class II, do not emit collision!
    shared_pep = "GILGFVFTLAAA"
    rows = [
        _tcell("tc_i", shared_pep, _MHC_A02, "CD8", val=1.0),
        _tcell("tc_ii", shared_pep, _MHC_DR1, "CD4", val=1.0),
    ]
    swaps, stats = generate_cross_class_mhc_swaps(
        rows,
        random.Random(7),
        config=CrossClassSwapConfig(endpoints=("tcell_response",)),
    )
    assert swaps == []
    assert stats["skipped_collision"] == 2


def test_biological_ko_priors_and_exception_guards():
    rows = [
        # Canonical cytosolic Class I (HLA-A*02:01) & HLA-B*07:02 elution + CD8+ T-cell
        _elut("e_a02", "GILGFVFTL", _MHC_A02, prov={"source_offset": 120}),
        _elut("e_b07", "TPRVTGGGAM", _MHC_B07, prov={"source_offset": 85}),
        _tcell("tc_cd8", "NLVPMVATV", _MHC_A02, "CD8", delivery="endogenous", tcell_intensity=2),
        # Exogenous preformed pMHC (must be spared by B2M/CIITA/TAP/HLA KO!)
        _tcell("tc_preformed", "SLLQHLIGL", _MHC_A02, "CD8", delivery="preformed_pmhc"),
        # Exogenous peptide-pulsed CD8+ (ablated by B2M KO, SPARED by TAP1/2 KO!)
        _tcell("tc_pulsed", "YLQPRTFLL", _MHC_A02, "CD8", delivery="peptide"),
        # HLA-F open conformer (must be spared by B2M KO!)
        _elut("e_hlaf", "KVAELVHFL", _MHC_HLA_F, prov={"source_offset": 90}),
        # TEIPP / ER signal-peptide & HLA-E (must be spared by TAP1/2 KO!)
        _elut(
            "e_sig_nterm",
            "KLMNPQRST",
            _MHC_A02,
            ctx=Context(source_n="", source_c="TVPSERGL", n_terminus=True),
        ),
        _elut("e_sig_off", "KLMNPQRSW", _MHC_A02, prov={"source_offset": 12}),
        _elut("e_sig_hyd", "VLLVLLVLA", _MHC_A02, prov={"source_offset": 100}),
        _elut("e_hlae", "VMAPRTLVL", _MHC_HLA_E, prov={"source_offset": 30}),
        # IFNG-stimulated Class I (must be spared by NLRC5 KO!)
        _elut(
            "e_ifng",
            "GLCTLVAML",
            _MHC_A02,
            ctx=Context(cytokines={"IFNG": Exposure("present")}),
            prov={"source_offset": 150},
        ),
        # Canonical Class II elution & CD4+ T-cell
        _elut("e_dr1", "PKYVKQNTLKLAT", _MHC_DR1, prov={"source_offset": 200}),
        _tcell("tc_cd4", "GELIGILNAAKVPAD", _MHC_DR1, "CD4", delivery="endogenous"),
        # CLIP peptide (must be spared by CD74 KO, HLA-DM KO, HLA-DO OE!)
        _elut("e_clip", "PVSKMRMATPLLMQA", _MHC_DR1, prov={"gene_name": "CD74"}),
        # Validation row (never touched)
        _elut("e_val", "KLGGALQAK", _MHC_A02, split="validation"),
    ]

    cfs, stats = generate_apc_perturbation_counterfactuals(
        rows,
        random.Random(13),
        include_conditional=True,
        include_invariance=True,
    )
    assert stats["skipped_non_train"] == 1

    by_prior: dict[str, dict[str, Observation]] = {}
    for cf in cfs:
        pname = cf.provenance["negative_prior"].split(":", 1)[1]
        by_prior.setdefault(pname, {})[cf.provenance["parent_observation_id"]] = cf

    # 1. B2M KO ablates Class I / CD8+ (including peptide-pulsed), skips HLA-F & preformed_pmhc
    b2m_abl = by_prior["b2m_ko_class_i_ablation"]
    assert {"e_a02", "e_b07", "tc_cd8", "tc_pulsed"} <= set(b2m_abl)
    assert "e_hlaf" not in b2m_abl
    assert "tc_preformed" not in b2m_abl
    assert all(r.value == 0.0 for r in b2m_abl.values())
    assert all(r.context.interventions["knockout:B2M"].state == "present" for r in b2m_abl.values())

    # 2. B2M KO SPARES Class II / CD4+ (value == 1.0 invariance control!)
    b2m_spared = by_prior["b2m_ko_class_ii_spared"]
    assert {"e_dr1", "tc_cd4", "e_clip"} <= set(b2m_spared)
    assert all(r.value == 1.0 for r in b2m_spared.values())

    # 3. CIITA KO ablates Class II / CD4+ and SPARES Class I / CD8+
    assert {"e_dr1", "tc_cd4"} <= set(by_prior["ciita_ko_class_ii_ablation"])
    assert all(r.value == 0.0 for r in by_prior["ciita_ko_class_ii_ablation"].values())
    assert {"e_a02", "tc_cd8"} <= set(by_prior["ciita_ko_class_i_spared"])
    assert all(r.value == 1.0 for r in by_prior["ciita_ko_class_i_spared"].values())

    # 4. HLA-A KO ablates HLA-A*02:01 (0.0) and SPARES HLA-B*07:02 (1.0)
    assert "e_a02" in by_prior["hla_a_ko_matched_ablation"]
    assert "e_b07" not in by_prior["hla_a_ko_matched_ablation"]
    assert "e_b07" in by_prior["hla_a_ko_unmatched_spared"]
    assert "e_a02" not in by_prior["hla_a_ko_unmatched_spared"]

    # 5. TAP1 / TAP2 KO ablates cytosolic Class I, skips ALL TEIPP/signal/HLA-E/peptide-pulsed!
    for key in ("tap1_ko_cytosolic_class_i_ablation", "tap2_ko_cytosolic_class_i_ablation"):
        tap_abl = by_prior[key]
        assert {"e_a02", "e_b07", "tc_cd8"} <= set(tap_abl)
        for guarded in (
            "e_sig_nterm",
            "e_sig_off",
            "e_sig_hyd",
            "e_hlae",
            "tc_pulsed",
            "tc_preformed",
        ):
            assert guarded not in tap_abl, f"{guarded} should be guarded in {key}"

    # 6. NLRC5 KO skips IFNG-present row
    assert "e_a02" in by_prior["nlrc5_ko_class_i_ablation"]
    assert "e_ifng" not in by_prior["nlrc5_ko_class_i_ablation"]

    # 7. CD74 KO, HLA-DM KO, and inhibitory HLA-DO OE ablate endogenous Class II and skip CLIP!
    for key in (
        "cd74_ko_class_ii_ablation",
        "hla_dm_ko_class_ii_editing_ablation",
        "hla_do_oe_class_ii_editing_ablation",
    ):
        assert {"e_dr1", "tc_cd4"} <= set(by_prior[key])
        assert "e_clip" not in by_prior[key]
    assert (
        by_prior["hla_do_oe_class_ii_editing_ablation"]["e_dr1"]
        .context.interventions["overexpression:HLA-DO"]
        .state
        == "present"
    )

    # Confirm non-ablation repertoire-shift genes are documented and NOT hard ablation priors
    assert "ERAP1" in NON_ABLATION_REPERTOIRE_SHIFT_GENES
    assert "USP7" in NON_ABLATION_REPERTOIRE_SHIFT_GENES
    assert "CALR" in NON_ABLATION_REPERTOIRE_SHIFT_GENES
    for spec in BIOLOGICAL_PERTURBATION_PRIORS.values():
        for k in spec.interventions:
            gene = k.split(":", 1)[-1]
            assert gene not in ("ERAP1", "CALR", "CANX", "USP7")


def test_checkpoint_vocabulary_gating_and_inhibitory_apm_polarity():
    assert apm_gene_direction("B2M") == 1.0
    assert apm_gene_direction("HLA-DM") == 1.0
    assert apm_gene_direction("HLA-DO") == -1.0
    assert apm_gene_direction("HLA_DOB") == -1.0
    assert apm_gene_direction("USP7") == -1.0

    # Allowed vocabulary only includes knockout:B2M -> CIITA/HLA-A/etc. are cleanly skipped
    rows = [_elut("e_i", "GILGFVFTL", _MHC_A02), _elut("e_ii", "PKYVKQNTLKLAT", _MHC_DR1)]
    cfs, stats = generate_apc_perturbation_counterfactuals(
        rows,
        random.Random(1),
        allowed_interventions=("knockout:B2M",),
    )
    assert len(cfs) == 2
    assert {r.provenance["negative_prior"] for r in cfs} == {
        "apc_perturbation:b2m_ko_class_i_ablation",
        "apc_perturbation:b2m_ko_class_ii_spared",
    }
    assert stats["unsupported_vocab:ciita_ko_class_ii_ablation"] == 1

    # APCContrastPool assigns inverted sign to inhibitory HLA-DO vs positive HLA-DM
    cfg = PrestoConfig(
        endpoints=("ic50", "elution_observation"),
        assay_tracks=(_IC50_TRACK,),
        mhc_classes=("I", "II"),
        d_model=24,
        n_layers=1,
        n_heads=4,
        d_ff=48,
        dropout=0.0,
        elution_staging="affinity_downstream",
        elution_affinity_endpoint="ic50",
        elution_shared_processing=True,
        source_context=True,
        state_bottleneck=8,
        state_mode="harmonized",
        interventions=("knockout:HLA-DM", "overexpression:HLA-DO", "knockout:HLA-DO"),
    )
    pool = APCContrastPool(rows, cfg)
    dm_signs = [
        s
        for _, pi, _, ri, _, s in pool.yield_buckets["gene:HLA-DM"]
        if pi == {"knockout:HLA-DM": "present"} and not ri
    ]
    do_ko_signs = [
        s
        for _, pi, _, ri, _, s in pool.yield_buckets["gene:HLA-DO"]
        if pi == {"knockout:HLA-DO": "present"} and not ri
    ]
    do_oe_signs = [
        s
        for _, pi, _, ri, _, s in pool.yield_buckets["gene:HLA-DO"]
        if pi == {"overexpression:HLA-DO": "present"} and not ri
    ]
    assert dm_signs and all(s < 0 for s in dm_signs)
    assert do_ko_signs and all(s > 0 for s in do_ko_signs)
    assert do_oe_signs and all(s < 0 for s in do_oe_signs)


def test_end_to_end_presto_training_with_cross_class_and_b2m_ko_counterfactuals():
    torch.manual_seed(17)
    cfg = PrestoConfig(
        endpoints=("ic50", "elution_observation", "tcell_response"),
        assay_tracks=(_IC50_TRACK,),
        tcell_tracks=(_TCELL_TRACK,),
        tcell_staged=True,
        tcell_register_aligned_supply=True,
        tcell_class_coreceptor=True,
        mhc_classes=("I", "II"),
        d_model=24,
        n_layers=1,
        n_heads=4,
        d_ff=48,
        dropout=0.0,
        interaction_mode="anchor_v3",
        elution_staging="affinity_downstream",
        elution_affinity_endpoint="ic50",
        elution_detach_affinity=True,
        elution_shared_processing=True,
        source_context=True,
        state_bottleneck=8,
        state_mode="harmonized",
        interventions=("knockout:B2M", "knockout:CIITA"),
    )
    model = Presto(cfg)
    scales = {"ic50": TargetScale(0.0, 1.0, 10)}

    base_rows = [
        _elut("e_i", "GILGFVFTL", _MHC_A02),
        _elut("e_ii", "GELIGILNAAKVPAD", _MHC_DR1),
        _tcell("tc_i", "GILGFVFTL", _MHC_A02, "CD8"),
        _tcell("tc_ii", "PKYVKQNTLKLAT", _MHC_DR1, "CD4"),
    ]
    swaps, _ = generate_cross_class_mhc_swaps(base_rows, random.Random(3))
    ko_cfs, _ = generate_apc_perturbation_counterfactuals(
        base_rows,
        random.Random(3),
        allowed_interventions=cfg.interventions,
    )
    assert len(swaps) == 4
    assert len(ko_cfs) == 8  # 4 B2M (2 I=0, 2 II=1) + 4 CIITA (2 II=0, 2 I=1)

    # 1. Verify APC KO counterfactuals alone produce exact 0.0 gradient into ic50 assay_layer
    model.zero_grad(set_to_none=True)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    ko_only_elut = [r for r in ko_cfs if r.endpoint == "elution_observation"]
    res_ko = train_step(model, opt, ko_only_elut, scales)
    assert res_ko["loss"] > 0.0
    for name, p in model.named_parameters():
        if name.startswith("assay_layer.") and p.grad is not None:
            assert float(p.grad.abs().max()) == 0.0, f"unexpected grad leak into {name}"

    # 2. Train on base + swaps + KO counterfactuals and check B2M KO lowers Class I
    batch = [*base_rows, *swaps, *ko_cfs]
    opt_full = torch.optim.AdamW(model.parameters(), lr=0.03)
    for _ in range(15):
        out = train_step(model, opt_full, batch, scales)
        assert out["loss"] > 0.0

    model.eval()
    with torch.no_grad():
        wt_i = _elut("p_wt_i", "GILGFVFTL", _MHC_A02)
        ko_i = replace(
            wt_i,
            context=replace(
                wt_i.context, interventions={"knockout:B2M": ContextAssertion("present")}
            ),
        )
        wt_ii = _elut("p_wt_ii", "GELIGILNAAKVPAD", _MHC_DR1)
        ko_ii = replace(
            wt_ii,
            context=replace(
                wt_ii.context, interventions={"knockout:B2M": ContextAssertion("present")}
            ),
        )
        p_wt_i, p_ko_i, p_wt_ii, p_ko_ii = model([wt_i, ko_i, wt_ii, ko_ii])

    # B2M KO drops Class I presentation logit while keeping Class II intact (higher than Class I KO)
    assert float(p_ko_i.value) < float(p_wt_i.value)
    assert float(p_ko_ii.value) > float(p_ko_i.value)
