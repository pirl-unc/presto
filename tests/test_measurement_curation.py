"""Tests for assay method provenance parsing and Hitlist v2 panel censoring."""

from __future__ import annotations

import pyarrow as pa
import pytest

from presto.data.measurement_curation import (
    CensorScreenPolicy,
    assay_method_context,
    screen_v2_pmhc_censoring,
)


def test_quantity_does_not_establish_direct_method() -> None:
    raw = {
        "response_measured": "dissociation constant KD",
        "assay_method": "purified MHC/competitive/fluorescence",
        "assay_comments": "See PMID:12135423",
    }
    context = assay_method_context(raw)
    assert not context["quantity_establishes_direct_method"]
    assert context["review_status"] == "protocol_citation_conflict"
    assert context["mechanism"] == "competitive"


def test_censor_screen_policy_validation() -> None:
    pol = CensorScreenPolicy.lab_assay_default()
    assert pol.scope == "lab_and_study"
    assert pol.min_distinct_values == 8
    with pytest.raises(ValueError, match="unsupported censor screen scope"):
        CensorScreenPolicy(scope="global")
    with pytest.raises(ValueError, match="max_beyond_fraction"):
        CensorScreenPolicy(max_beyond_fraction=0.5)


def test_screen_v2_pmhc_censoring_catches_floor_ceiling_and_rejects_coarse_grid() -> None:
    # Continuous study panel with floor at 1.0 nM (8 rows) and ceiling at 50000 nM (8 rows)
    vals = [1.0] * 8 + [10.0 * (i + 1) for i in range(14)] + [50000.0] * 8
    n = len(vals)
    tbl = pa.table(
        {
            "endpoint": ["ic50"] * n,
            "value": vals,
            "unit": ["nM"] * n,
            "qualifier": ["="] * n,
            "peptide": ["AAAAAAAAA"] * n,
            "mhc_ids": pa.array([[1]] * n, type=pa.list_(pa.int32())),
            "study_id": ["study:buus"] * n,
            "mhc_class": ["I"] * n,
            "assay_preparation": ["purified"] * n,
            "assay_mechanism": ["competitive"] * n,
            "assay_detector": ["fluorescence"] * n,
        }
    )
    updated, summary = screen_v2_pmhc_censoring(tbl)
    assert summary["upgraded_floors"] == 8
    assert summary["upgraded_ceilings"] == 8
    quals = updated["qualifier"].to_pylist()
    assert quals[:8] == ["<="] * 8
    assert quals[8:22] == ["="] * 14
    assert quals[22:] == [">="] * 8
    assert updated["raw_qualifier"].to_pylist() == ["="] * n

    # Coarse 4-bucket discrete dilution grid must NOT be misclassified as floor/ceiling
    grid_vals = [1000.0] * 10 + [10000.0] * 10 + [50000.0] * 10 + [100000.0] * 10
    ng = len(grid_vals)
    grid_tbl = pa.table(
        {
            "endpoint": ["ic50"] * ng,
            "value": grid_vals,
            "unit": ["nM"] * ng,
            "qualifier": ["="] * ng,
            "peptide": ["AAAAAAAAA"] * ng,
            "mhc_ids": pa.array([[1]] * ng, type=pa.list_(pa.int32())),
            "study_id": ["study:grid"] * ng,
            "mhc_class": ["I"] * ng,
            "assay_preparation": ["purified"] * ng,
            "assay_mechanism": ["competitive"] * ng,
            "assay_detector": ["fluorescence"] * ng,
        }
    )
    _, grid_summary = screen_v2_pmhc_censoring(grid_tbl)
    assert grid_summary["upgraded_rows"] == 0
