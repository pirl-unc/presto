"""Unit tests for canonical PPV@k & per-allele percentile-rank MS benchmark (#184)."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest

from presto.evaluation.ppv_benchmark import (
    PercentileRankCalibrator,
    compute_ppv_metrics,
    evaluate_at_decoy_ratios,
    evaluate_ms_ppv_suite,
    flatten_ppv_suite_rows,
    il_key,
    sample_proteome_decoys,
    tie_aware_ppv_at_k,
)


def test_percentile_rank_calibrator_directions_and_roundtrip():
    cal = PercentileRankCalibrator()
    bg = np.linspace(0.0, 9.9, 100)
    cal.add_background("HLA-A*02:01", "presentation", bg)
    cal.add_background("HLA-A*02:01", "affinity", bg)

    # Higher is better for presentation logit: value > max(bg) -> smallest %Rank
    top_pres = cal.percentile_rank("HLA-A*02:01", "presentation", [20.0], higher_is_better=True)[0]
    bot_pres = cal.percentile_rank("HLA-A*02:01", "presentation", [-5.0], higher_is_better=True)[0]
    assert top_pres < 1.0
    assert bot_pres > 99.0

    # Lower is better for log10(IC50 nM): value < min(bg) -> smallest %Rank
    top_aff = cal.percentile_rank("HLA-A*02:01", "affinity", [-1.0], higher_is_better=False)[0]
    bot_aff = cal.percentile_rank("HLA-A*02:01", "affinity", [20.0], higher_is_better=False)[0]
    assert top_aff < 1.0
    assert bot_aff > 99.0

    # Multi-allele bag min percentile rank picks the best-presenting allele
    cal.add_background("HLA-B*07:02", "presentation", bg + 5.0)
    bag_rank = cal.bag_min_percentile_rank(
        ["HLA-A*02:01", "HLA-B*07:02"],
        "presentation",
        {"HLA-A*02:01": 9.8, "HLA-B*07:02": 5.0},
        higher_is_better=True,
    )
    assert bag_rank < 3.0

    # Serialization roundtrip
    cal2 = PercentileRankCalibrator.from_dict(cal.to_dict())
    np.testing.assert_allclose(
        cal2.percentile_rank("HLA-A*02:01", "presentation", [5.0]),
        cal.percentile_rank("HLA-A*02:01", "presentation", [5.0]),
    )


def test_tie_aware_ppv_at_k_eliminates_order_bias():
    # 2 items strictly above tie (both pos), then 4 tied items (2 pos, 2 neg)
    y = np.array([1, 1, 1, 1, 0, 0])
    s = np.array([10.0, 9.0, 5.0, 5.0, 5.0, 5.0])
    # Top-4 must include the 2 strict pos + 2 slots from the 50% pos tie group => 3.0 / 4 = 0.75
    ppv4, rec4 = tie_aware_ppv_at_k(y, s, k=4, higher_is_better=True)
    assert ppv4 == pytest.approx(0.75)
    assert rec4 == pytest.approx(0.75)

    # Reversing tied order produces identical result
    y_rev = np.array([1, 1, 0, 0, 1, 1])
    ppv4_rev, rec4_rev = tie_aware_ppv_at_k(y_rev, s, k=4, higher_is_better=True)
    assert ppv4_rev == pytest.approx(0.75)
    assert rec4_rev == pytest.approx(0.75)


def test_percentile_rank_beats_uncalibrated_raw_scores_across_alleles():
    # Allele A has shifted raw logits (+3.0) compared to Allele B.
    # True positives sit at top of each allele's distribution, negatives at the bottom.
    rng = np.random.default_rng(7)
    bg_a = rng.normal(loc=3.0, scale=1.0, size=2000)
    bg_b = rng.normal(loc=0.0, scale=1.0, size=2000)
    cal = PercentileRankCalibrator()
    cal.add_background("A", "pres", bg_a)
    cal.add_background("B", "pres", bg_b)

    # 20 positives on B (score ~2.0, top 2% of B) vs 100 negatives on A (score ~3.0, median of A)
    raw_pos_b = rng.normal(loc=2.2, scale=0.2, size=20)
    raw_neg_a = rng.normal(loc=3.0, scale=0.3, size=100)
    y = np.concatenate([np.ones(20, dtype=np.int32), np.zeros(100, dtype=np.int32)])
    raw = np.concatenate([raw_pos_b, raw_neg_a])
    ranks = np.concatenate(
        [
            cal.percentile_rank("B", "pres", raw_pos_b, higher_is_better=True),
            cal.percentile_rank("A", "pres", raw_neg_a, higher_is_better=True),
        ]
    )

    m_raw = compute_ppv_metrics(y, raw, ks=(10, 20), higher_is_better=True)
    m_rank = compute_ppv_metrics(y, ranks, ks=(10, 20), higher_is_better=False)
    assert m_raw["ppv_at_20"] < 0.25
    assert m_rank["ppv_at_20"] > 0.90


def test_evaluate_at_decoy_ratios_modes_and_never_duplicates_negatives():
    rng = np.random.default_rng(123)
    # 50 pos, 450 neg => exact 1:9, downsampled 1:1, subsampled 1:19, insufficient 1:99
    pos_s = rng.normal(loc=2.5, scale=0.7, size=50)
    neg_s = rng.normal(loc=0.0, scale=1.0, size=450)
    y = np.concatenate([np.ones(50, dtype=np.int32), np.zeros(450, dtype=np.int32)])
    s = np.concatenate([pos_s, neg_s])

    res = evaluate_at_decoy_ratios(
        y, s, ratios=(1, 9, 19, 99), ks=(10, 25, 100), n_resamples=30, seed=42
    )
    assert res["1:1"]["sampling_mode"] == "neg_downsampled"
    assert res["1:9"]["sampling_mode"] == "exact_pool"
    assert res["1:19"]["sampling_mode"] == "pos_subsampled"
    assert res["1:19"]["n_pos"] == 450 // 19
    assert res["1:99"]["sampling_mode"] == "insufficient_negatives"
    assert res["1:1"]["ppv_at_10"] >= res["1:9"]["ppv_at_10"]


def test_sample_proteome_decoys_excludes_exact_and_il_twins(tmp_path: Path):
    fasta = tmp_path / "mini.fa.gz"
    # Build two simple proteins containing SIINFEKL and SLLNFEKL plus clean flanking peptides
    seq1 = "ACDEFGHIKLMNPQRSTVWYSIINFEKLACDEFGHIKLMNPQRSTVWY"
    seq2 = "MNPQRSTVWYACDEFGHIKLSLLNFEKLMNPQRSTVWYACDEFGHIKL"
    with gzip.open(fasta, "wt", encoding="utf-8") as fh:
        fh.write(f">P1\n{seq1}\n>P2\n{seq2}\n")

    decoys = sample_proteome_decoys(
        fasta,
        lengths=(8,),
        n_per_length=15,
        excluded_peptides=["SIINFEKL"],
        excluded_il_keys=["SIINFEKL"],
        flank_width=6,
        seed=99,
    )
    assert len(decoys) > 0
    for d in decoys:
        assert len(d.peptide) == 8
        assert d.peptide != "SIINFEKL"
        assert il_key(d.peptide) != il_key("SIINFEKL")
        assert len(d.source_n) <= 6
        assert len(d.source_c) <= 6


def test_evaluate_ms_ppv_suite_and_flatten():
    y = np.array([1] * 20 + [0] * 180, dtype=np.int32)
    pres_rank = np.concatenate([np.linspace(0.1, 2.0, 20), np.linspace(1.5, 99.0, 180)])
    aff_rank = np.concatenate([np.linspace(0.5, 10.0, 20), np.linspace(2.0, 99.0, 180)])
    report = evaluate_ms_ppv_suite(
        {
            "apc_I": {
                "labels": y,
                "negative_type": "apc_cell_line",
                "scores": {
                    "presto_pres_rank": {"values": pres_rank, "higher_is_better": False},
                    "presto_aff_rank": {"values": aff_rank, "higher_is_better": False},
                },
            }
        },
        ratios=(1, 9),
        ks=(10, 25),
        n_resamples=10,
    )
    assert report["test_accessed"] is False
    rows = flatten_ppv_suite_rows(report, ks=(10, 25))
    assert len(rows) == 4
    pres_1_9 = [r for r in rows if r["ranking_axis"] == "presto_pres_rank" and r["ratio"] == "1:9"][
        0
    ]
    aff_1_9 = [r for r in rows if r["ranking_axis"] == "presto_aff_rank" and r["ratio"] == "1:9"][0]
    assert pres_1_9["ppv_at_10"] >= aff_1_9["ppv_at_10"]
    assert pres_1_9["auc01"] is not None and 0.0 <= pres_1_9["auc01"] <= 1.0
    assert pres_1_9["ppv_at_095_n_pos"] is not None
    assert pres_1_9["ppv_at_095_n_pos"] >= aff_1_9["ppv_at_095_n_pos"]


def test_partial_auroc_exact_perfect_and_random():
    from presto.evaluation.ppv_benchmark import partial_auroc

    # Perfect separation -> AUC0.1 == 1.0
    y = np.array([1] * 20 + [0] * 200, dtype=np.int32)
    s_perf = np.concatenate([np.ones(20), np.zeros(200)])
    assert partial_auroc(y, s_perf, max_fpr=0.1) == pytest.approx(1.0)

    # Constant (random tie) -> AUC0.1 == 0.05 (area of triangle FPR in [0, 0.1] / 0.1 = 0.05)
    s_tie = np.zeros(220)
    assert partial_auroc(y, s_tie, max_fpr=0.1) == pytest.approx(0.05)

    # Top-0.1% metric populated when n >= 1000
    y_big = np.array([1] * 10 + [0] * 9990, dtype=np.int32)
    s_big = np.concatenate([np.linspace(10.0, 1.0, 10), np.zeros(9990)])
    m = compute_ppv_metrics(y_big, s_big, ks=(10, 100))
    assert m["ppv_at_top_01pct"] == pytest.approx(1.0)
    assert m["ppv_at_095_n_pos"] == pytest.approx(1.0)
    assert m["auc01"] == pytest.approx(1.0)
