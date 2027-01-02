"""Exercise the final accounting using only small synthetic counters."""

import pytest

from presto.training.stream_coverage import reconcile_streams, summarize_coverage


def counts(rows, draws, distinct):
    return dict(total_rows=rows, total_draws=draws, unique_rows_seen=distinct)


def test_sibling_views_use_union_and_components_do_not_repeat_in_totals():
    pools = {
        "class1_elution_ms_mono": counts(3, 4, 3),
        "class1_elution_ms_multi": counts(2, 1, 1),
        "class2_elution_ms": counts(8, 0, 0),
        "class2_elution_ms_mono_short": counts(4, 4, 3),
        "class2_elution_ms_all_short": counts(6, 6, 5),
        "cross_allele_affinity_pairs_i": counts(4, 3, 2),
        "cross_allele_affinity_pairs_ii": counts(3, 2, 2),
        "quantitative_ms_abundance": counts(5, 4, 4),
    }
    components, streams = summarize_coverage(pools, run_decks=counts(5, 6, 3), shared_unique=6)
    assert len(streams) == 4
    assert components["cross_allele_affinity_pairs_i"]["total_draws"] == 3
    assert streams["cross_allele_affinity_pairs"]["total_draws"] == 5
    assert streams["quantitative_ms_abundance"]["unique_coverage_pct"] == 70
    assert pools["quantitative_ms_abundance"]["total_rows"] == 5
    assert streams["class1_elution_ms"]["unique_coverage_pct"] == 80
    assert streams["class2_elution_ms"] == dict(
        pool_rows=8,
        total_draws=10,
        unique_rows_seen=6,
        overall_epochs=1.25,
        unique_coverage_pct=75.0,
    )
    _, missing = summarize_coverage(pools, run_decks={}, shared_unique=None)
    assert missing["class2_elution_ms"]["total_draws"] == 10
    assert missing["class2_elution_ms"]["unique_rows_seen"] is None
    assert missing["class2_elution_ms"]["unique_coverage_pct"] is None


def test_committed_rows_override_unused_sampler_and_missing_evidence_is_unknown():
    _, streams = summarize_coverage(
        {"class2_elution_ms": counts(10, 0, 0), "idle": counts(3, 0, 0)},
        run_decks={},
        shared_unique=None,
        committed={"class2_elution_ms": {"pool_rows": 10, "total_draws": 5}},
    )
    result = reconcile_streams(
        {"missing": 6, "empty": 0, "idle": 3, "class2_elution_ms": 10}, streams
    )
    assert result["missing"]["drawn_rows"] is None
    assert result["missing"]["status"] == "draws_unmeasured"
    assert result["empty"]["status"] == "empty"
    assert result["idle"]["status"] == "staged_not_drawn"
    assert result["class2_elution_ms"]["drawn_rows"] == 5
    assert result["class2_elution_ms"]["supervised_rows"] is None


def test_impossible_union_is_rejected():
    with pytest.raises(ValueError, match="Inconsistent"):
        summarize_coverage({"class2_elution_ms": counts(10, 2, 2)}, run_decks={}, shared_unique=3)
