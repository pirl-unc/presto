"""Tests for cross-class MHC swap negatives and PrestoV8 end-to-end training."""

from __future__ import annotations

import random

import torch

from presto.data.assay_measurement import AssayMethod
from presto.data.modular import Context, MHCInput, Observation, TCellTrack
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.batch_negatives import (
    CrossClassSwapConfig,
    generate_cross_class_mhc_swaps,
)
from presto.training.train_v8 import train_step_v8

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
_MHC_DR1 = MHCInput(
    groove1=_G1_DR1,
    groove2=_G2_DR1,
    mhc_class="II",
    provenance={"catalog_alleles": ["HLA-DRB1*01:01"]},
)

_TCELL_TRACK = TCellTrack(
    family="soluble_factor_release", response="ifng_release", method="elispot"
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


def test_end_to_end_presto_v8_training_with_cross_class_swaps():
    torch.manual_seed(17)
    cfg = PrestoV8Config(
        d_model=24,
        n_layers=1,
        n_heads=4,
        d_ff=48,
        dropout=0.0,
        openness_gated_pres_ctx=True,
    )
    model = PrestoV8(cfg)

    base_rows = [
        _elut("e_i", "GILGFVFTL", _MHC_A02),
        _elut("e_ii", "GELIGILNAAKVPAD", _MHC_DR1),
        _tcell("tc_i", "GILGFVFTL", _MHC_A02, "CD8"),
        _tcell("tc_ii", "PKYVKQNTLKLAT", _MHC_DR1, "CD4"),
    ]
    swaps, _ = generate_cross_class_mhc_swaps(base_rows, random.Random(3))
    assert len(swaps) == 4

    batch = [*base_rows, *swaps]
    opt_full = torch.optim.AdamW(model.parameters(), lr=0.01)
    for _ in range(5):
        out = train_step_v8(model, opt_full, batch)
        assert out["loss_total"] > 0.0
