"""Unit tests for Presto v5.0 Wave 6 PR 1-3 features."""

from __future__ import annotations

import pytest
import torch

from presto.data.assay_measurement import AssayMethod
from presto.data.modular import MHCInput, Observation
from presto.models.defaults import default_model_config
from presto.models.presto import Presto, PrestoConfig


def _sample_mhc(cls: str = "I") -> MHCInput:
    if cls == "I":
        return MHCInput(
            groove1="GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA",
            groove2="GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQR",
            mhc_class="I",
        )
    return MHCInput(
        groove1="IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN",
        groove2="PRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQRRV",
        mhc_class="II",
    )


def test_wave6_pr1_same_assay_scoped_ic50_ranking_preserves_halflife():
    """PR 1: IC50 pairwise ranking scopes by (detector, study) while half_life stays cross-study."""
    from presto.training.modular_controls import (
        quant_allele_pairwise_ranking_loss,
        validate_controls,
    )

    torch.manual_seed(601)
    mhc_i = _sample_mhc("I")
    cfg = PrestoConfig.from_dict(
        default_model_config(d_model=32, n_layers=1, n_heads=4, d_ff=64, dropout=0.0)
    )
    model = Presto(cfg)

    radio = AssayMethod(preparation="purified", mechanism="competitive", detector="radioactivity")
    fluor = AssayMethod(preparation="purified", mechanism="competitive", detector="fluorescence")

    # Two IC50 rows on the SAME allele but DIFFERENT detectors/studies -> must NOT pair when scoped!
    cross_det_rows = [
        Observation(
            "ic_radio",
            "iedb",
            "ic50",
            "NLVPMVATV",
            (mhc_i,),
            value=10.0,
            qualifier="=",
            unit="nM",
            split="train",
            assay_method=radio,
            provenance={"study_id": "S_radio"},
        ),
        Observation(
            "ic_fluor",
            "iedb",
            "ic50",
            "GGGGGGGGG",
            (mhc_i,),
            value=8000.0,
            qualifier="=",
            unit="nM",
            split="train",
            assay_method=fluor,
            provenance={"study_id": "S_fluor"},
        ),
    ]
    outs_cd = model(cross_det_rows)
    loss_scoped, pairs_scoped = quant_allele_pairwise_ranking_loss(
        cross_det_rows, outs_cd, min_diff=0.5, same_assay_for_affinity=True
    )
    assert loss_scoped is None and pairs_scoped == 0
    loss_unscoped, pairs_unscoped = quant_allele_pairwise_ranking_loss(
        cross_det_rows, outs_cd, min_diff=0.5, same_assay_for_affinity=False
    )
    assert loss_unscoped is not None and pairs_unscoped == 1

    # Same-detector same-study IC50 + cross-study half_life -> BOTH pair cleanly!
    mixed_rows = [
        cross_det_rows[0],
        Observation(
            "ic_radio_weak",
            "iedb",
            "ic50",
            "AAAAAAAAA",
            (mhc_i,),
            value=5000.0,
            qualifier=">",
            unit="nM",
            split="train",
            assay_method=radio,
            provenance={"study_id": "S_radio"},
        ),
        Observation(
            "hl_s1",
            "iedb",
            "half_life",
            "AAAAAAAAA",
            (mhc_i,),
            value=2.0,
            qualifier="=",
            unit="min",
            split="train",
            provenance={"study_id": "HL_S1"},
        ),
        Observation(
            "hl_s2",
            "iedb",
            "half_life",
            "GILGFVFTL",
            (mhc_i,),
            value=600.0,
            qualifier="=",
            unit="min",
            split="train",
            provenance={"study_id": "HL_S2"},
        ),
    ]
    outs_m = model(mixed_rows)
    loss_m, pairs_m = quant_allele_pairwise_ranking_loss(
        mixed_rows, outs_m, min_diff=0.5, same_assay_for_affinity=True
    )
    assert loss_m is not None and pairs_m == 2 and float(loss_m.detach()) > 0.0

    # validate_controls accepts boolean quant_pairwise_same_assay and rejects non-bool
    validate_controls({"quant_pairwise_same_assay": True}, cfg, ["endpoint", "mhc_class"])
    with pytest.raises(ValueError, match="quant_pairwise_same_assay"):
        validate_controls({"quant_pairwise_same_assay": "yes"}, cfg, ["endpoint", "mhc_class"])
