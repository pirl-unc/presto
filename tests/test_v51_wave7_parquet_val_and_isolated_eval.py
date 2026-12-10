"""Unit tests for Wave 7 PR 2: Parquet validation round-trip and isolated per-assay evaluation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from presto.data.assay_measurement import AssayMethod
from presto.data.modular import MHCInput, Observation, TCellTrack
from presto.data.modular_sources import (
    load_observations_file,
    read_observations_parquet,
    write_observations_parquet,
)
from presto.training.isolated_assay_eval import (
    compute_isolated_affinity_metrics,
    compute_isolated_half_life_metrics,
    compute_isolated_tcell_metrics,
)


def _mhc(cls: str = "I") -> MHCInput:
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


def test_wave7_pr2_parquet_roundtrip_and_legacy_string_lineage(tmp_path):
    """ZSTD Parquet round-trips Observations identically, including legacy string lineage."""
    m1 = _mhc("I")
    obs = [
        Observation(
            "tc_1",
            "iedb_cedar_tcell_v3",
            "tcell_response",
            "NLVPMVATV",
            (m1,),
            value=1.0,
            unit="binary",
            split="validation",
            tcell_track=TCellTrack("pmhc_multimer", "qualitative_binding", "multimer_tetramer"),
            provenance={"measurement_lineage": "iedb_tcell:507", "study_id": "15496958"},
        ),
        Observation(
            "aff_1",
            "iedb",
            "ic50",
            "GILGFVFTL",
            (m1,),
            value=25.0,
            qualifier="=",
            unit="nM",
            split="validation",
            assay_method=AssayMethod("purified", "competitive", "fluorescence"),
        ),
    ]
    pq_path = tmp_path / "val.parquet"
    write_observations_parquet(pq_path, obs, compact_mhc_catalog=True, overwrite=True)

    rt = read_observations_parquet(pq_path)
    assert len(rt) == 2
    assert rt[0].observation_id == "tc_1"
    assert rt[0].tcell_track == obs[0].tcell_track
    assert rt[0].provenance["measurement_lineage"] == "iedb_tcell:507"
    assert rt[1].assay_method == obs[1].assay_method
    assert rt[1].mhc[0].groove1 == m1.groove1

    # load_observations_file automatically prefers sibling .parquet over missing .jsonl
    rt2 = load_observations_file(tmp_path / "val.jsonl")
    assert [o.observation_id for o in rt2] == ["tc_1", "aff_1"]


def test_wave7_pr2_isolated_per_assay_eval_matrix():
    """Isolated eval separates affinity detectors/endpoints, stability cohorts, & T-cell tracks."""
    m1, m2 = _mhc("I"), _mhc("II")
    rad = AssayMethod("purified", "competitive", "radioactivity")
    flu = AssayMethod("purified", "competitive", "fluorescence")

    aff_rows = [
        Observation(
            "r1",
            "s",
            "ic50",
            "NLVPMVATV",
            (m1,),
            value=10.0,
            qualifier="=",
            unit="nM",
            split="validation",
            assay_method=rad,
        ),
        Observation(
            "r2",
            "s",
            "ic50",
            "GILGFVFTL",
            (m1,),
            value=100.0,
            qualifier="=",
            unit="nM",
            split="validation",
            assay_method=rad,
        ),
        Observation(
            "r3",
            "s",
            "ic50",
            "YLQPRTFLL",
            (m1,),
            value=400.0,
            qualifier="=",
            unit="nM",
            split="validation",
            assay_method=rad,
        ),
        Observation(
            "f1",
            "s",
            "ic50",
            "AAAAAAAAA",
            (m1,),
            value=50.0,
            qualifier="=",
            unit="nM",
            split="validation",
            assay_method=flu,
        ),
        Observation(
            "f2",
            "s",
            "ic50",
            "GGGGGGGGG",
            (m1,),
            value=2000.0,
            qualifier="=",
            unit="nM",
            split="validation",
            assay_method=flu,
        ),
        Observation(
            "f3",
            "s",
            "ic50",
            "SSSSSSSSS",
            (m1,),
            value=10000.0,
            qualifier=">=",
            unit="nM",
            split="validation",
            assay_method=flu,
        ),
    ]
    aff_preds = np.array(
        [
            math.log10(15.0),
            math.log10(120.0),
            math.log10(450.0),
            math.log10(40.0),
            math.log10(1800.0),
            math.log10(9000.0),
        ]
    )
    aff_m = compute_isolated_affinity_metrics(aff_rows, aff_preds)
    assert "I__ic50__competitive__radioactivity" in aff_m
    assert "I__ic50__competitive__fluorescence" in aff_m
    assert aff_m["I__ic50__competitive__radioactivity"]["spearman"] == pytest.approx(1.0)
    assert aff_m["I__ic50__competitive__fluorescence"]["n_exact"] == 2
    assert aff_m["I__ic50__competitive__fluorescence"]["n_all_500nm"] == 3
    assert aff_m["I__ic50__competitive__fluorescence"]["auroc_500nm_all"] == pytest.approx(1.0)

    hl_rows = [
        Observation(
            "h1",
            "s",
            "half_life",
            "NLVPMVATV",
            (m1,),
            value=10.0,
            qualifier="=",
            unit="min",
            split="validation",
            assay_method=flu,
            provenance={"study_id": "23555576"},
        ),
        Observation(
            "h2",
            "s",
            "half_life",
            "GILGFVFTL",
            (m1,),
            value=50.0,
            qualifier="=",
            unit="min",
            split="validation",
            assay_method=flu,
            provenance={"study_id": "23555576"},
        ),
        Observation(
            "h3",
            "s",
            "half_life",
            "YLQPRTFLL",
            (m1,),
            value=200.0,
            qualifier="=",
            unit="min",
            split="validation",
            assay_method=flu,
            provenance={"study_id": "23555576"},
        ),
        Observation(
            "hs1",
            "s",
            "half_life",
            "KLGGALQAK",
            (m1,),
            value=1.0,
            qualifier="=",
            unit="min",
            split="validation",
            assay_method=flu,
            provenance={"study_id": "http://www.iedb.org/reference/1014192"},
        ),
        Observation(
            "hs2",
            "s",
            "half_life",
            "AAAAAAAAA",
            (m1,),
            value=2.0,
            qualifier="=",
            unit="min",
            split="validation",
            assay_method=flu,
            provenance={"study_id": "http://www.iedb.org/reference/1014192"},
        ),
        Observation(
            "hs3",
            "s",
            "half_life",
            "GGGGGGGGG",
            (m1,),
            value=5.0,
            qualifier="=",
            unit="min",
            split="validation",
            assay_method=flu,
            provenance={"study_id": "http://www.iedb.org/reference/1014192"},
        ),
    ]
    hl_preds = np.array([1.0, 1.7, 2.3, 0.2, 0.1, 0.0])
    hl_m = compute_isolated_half_life_metrics(hl_rows, hl_preds)
    assert hl_m["I__fluorescence__clean"]["spearman"] == pytest.approx(1.0)
    assert hl_m["I__fluorescence__suspect_hrs_1014192_194"]["spearman"] == pytest.approx(-1.0)

    tc_rows = [
        Observation(
            "t1",
            "s",
            "tcell_response",
            "NLVPMVATV",
            (m1,),
            value=1.0,
            unit="binary",
            split="validation",
            tcell_track=TCellTrack("pmhc_multimer", "qualitative_binding", "multimer_tetramer"),
        ),
        Observation(
            "t2",
            "s",
            "tcell_response",
            "AAAAAAAAA",
            (m1,),
            value=0.0,
            unit="binary",
            split="validation",
            tcell_track=TCellTrack("pmhc_multimer", "qualitative_binding", "multimer_tetramer"),
        ),
        Observation(
            "t3",
            "s",
            "tcell_response",
            "PKYVKQNTLKLAT",
            (m2,),
            value=1.0,
            unit="binary",
            split="validation",
            tcell_track=TCellTrack("soluble_factor_release", "ifng_release", "elispot"),
        ),
        Observation(
            "t4",
            "s",
            "tcell_response",
            "GGGGGGGGGGGGG",
            (m2,),
            value=0.0,
            unit="binary",
            split="validation",
            tcell_track=TCellTrack("soluble_factor_release", "ifng_release", "elispot"),
        ),
    ]
    tc_m = compute_isolated_tcell_metrics(
        tc_rows, np.array([2.0, -1.0, 0.5, 1.0]), np.array([1.5, -0.5, 2.0, -1.0])
    )
    assert tc_m["I__pmhc_multimer"]["recog_auroc"] == pytest.approx(1.0)
    assert tc_m["II__soluble_factor_release"]["recog_auroc"] == pytest.approx(0.0)
    assert tc_m["II__soluble_factor_release"]["track_auroc"] == pytest.approx(1.0)
