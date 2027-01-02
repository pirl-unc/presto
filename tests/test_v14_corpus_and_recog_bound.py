"""Unit tests for v14 corpus enrichments (#1708/#1709/#1718/#1242/#1243)."""

from __future__ import annotations

from presto.data.embargo import ClassSeparatedProtectedIndex
from presto.data.modular import MHCInput, Observation
from presto.training.v8_helpers import is_unit_suspect_stability_row


def test_is_unit_suspect_stability_row_covers_1243_half_life_and_koff() -> None:
    m1 = MHCInput(groove1="A" * 90, groove2="C" * 90, mhc_class="I")
    r_koff_bad = Observation(
        observation_id="k1",
        source="test",
        endpoint="koff",
        peptide="NLVPMVATV",
        mhc=(m1,),
        value=0.002,
        provenance={"unit_review_status": "unit_suspect_rate_scale_conflict"},
    )
    r_hl_bad = Observation(
        observation_id="h1",
        source="test",
        endpoint="half_life",
        peptide="GELIGILNAAKVPAD",
        mhc=(m1,),
        value=12.0,
        provenance={"unit_review_status": "unit_suspect_header_vs_deposit_conflict"},
    )
    r_hl_ok = Observation(
        observation_id="h2",
        source="test",
        endpoint="half_life",
        peptide="GILGFVFTL",
        mhc=(m1,),
        value=120.0,
        provenance={"unit_review_status": "verified_ok"},
    )
    r_tm_bad = Observation(
        observation_id="t1_bad",
        source="test",
        endpoint="td50",
        peptide="GILGFVFTL",
        mhc=(m1,),
        value=336.5,
        provenance={"unit_review_status": "unit_suspect_kelvin_vs_celsius"},
    )
    r_tm_ok = Observation(
        observation_id="t1",
        source="test",
        endpoint="td50",
        peptide="GILGFVFTL",
        mhc=(m1,),
        value=63.4,
        provenance={"unit_review_status": "verified_ok"},
    )
    r_ic50_non_stab = Observation(
        observation_id="b1",
        source="test",
        endpoint="ic50",
        peptide="GILGFVFTL",
        mhc=(m1,),
        value=50.0,
        provenance={"unit_review_status": "unit_suspect_irrelevant"},
    )
    assert is_unit_suspect_stability_row(r_koff_bad) is True
    assert is_unit_suspect_stability_row(r_hl_bad) is True
    assert is_unit_suspect_stability_row(r_hl_ok) is False
    assert is_unit_suspect_stability_row(r_tm_bad) is True
    assert is_unit_suspect_stability_row(r_tm_ok) is False
    assert is_unit_suspect_stability_row(r_ic50_non_stab) is False


def test_class_separated_protected_index_blocks_exact_and_hamming1() -> None:
    idx = ClassSeparatedProtectedIndex(
        cls1_peptides={"GILGFVFTL"},
        cls2_peptides={"PKYVKQNTLKLAT"},
    )
    assert idx.is_protected("GILGFVFTL", "I") is True
    assert idx.is_protected("GILGFVFTA", "I") is True  # Hamming-1
    assert idx.is_protected("PKYVKQNTLKLAT", "II") is True
    assert idx.is_protected("AAAAAAAAA", "I") is False
