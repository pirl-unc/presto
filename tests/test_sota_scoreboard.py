"""Keep denominators matched to the output, aggregation and panel."""

from presto.training.sota_scoreboard import (
    clean_hl74_correlation,
    compute_sota_scoreboard,
    format_sota_summary_line,
    tcell_family_macro_auc,
)


def test_pooled_auc_never_substitutes_for_macro_and_optional_scores_stay_separate():
    pooled = {"cd8_auc": 0.7013, "cd4_auc": 0.6524}
    result = compute_sota_scoreboard(pooled)
    assert set(result["metrics"]) == set(pooled)
    assert result["metrics"]["cd8_auc"]["pct_of_sota"] == 100.0
    assert result["metrics"]["cd4_auc"]["pct_of_sota"] is None
    assert result["tcell_avg_pct"] is None
    assert result["matched_6metric_avg_pct"] is None
    assert result["overall_7metric_avg_pct"] is None
    assert "All7=n/a" in format_sota_summary_line(result)
    full = compute_sota_scoreboard(
        {
            "cd8_auc": 0.2,
            "cd4_auc": 0.1,
            "cd8_macro_auc": 0.6735,
            "cd4_macro_auc": 0.6454,
            "ppv_1to99_I_pres": 0.555,
            "ppv_1to99_II_pres": 0.4333,
            "ppv_1to999_II_pres": 0.12085,
            "ppv_1to999_I_pres": 0.0,
            "ic50_i": 0.7584,
            "ic50_ii": 0.7779,
            "hl_clean74_rho": 0.2903,
        }
    )
    assert full["metrics"]["ppv_1to999_II_pres"]["pct_of_sota"] == 50.0
    assert full["tcell_avg_pct"] == full["matched_6metric_avg_pct"] == 100.0
    assert full["overall_7metric_avg_pct"] is None
    assert "Matched6=100.0%" in format_sota_summary_line(full)
    assert "CD4_AUROC=0.6454" in format_sota_summary_line(full)


def test_selected_affinity_stability_and_unmatched_cd4():
    result = compute_sota_scoreboard(
        {"ic50_i": 0.7794, "hl_clean74_rho": 0.2903, "cd4_macro_auc": 0.51, "cd4_auc": 0.6}
    )
    metrics = result["metrics"]
    ba = metrics["ic50_i"]
    assert (ba["ref_tool"], ba["ref_score"]) == ("NetMHCpan_4.2_BA", 0.7584)
    assert ba["pct_of_sota"] == 102.8
    assert (ba["alt_tool"], ba["pct_of_alt"]) == ("MHCflurry_2.5_BA", 100.0)
    hl = metrics["hl_clean74_rho"]
    assert (hl["ref_tool"], hl["ref_score"]) == ("NetMHCstabpan_1.0", 0.2903)
    assert hl["presentation_proxy"] == {"tool": "BigMHC_EL", "score": 0.4100}
    for key, raw, proxy in (("cd4_macro_auc", 0.51, 0.6454), ("cd4_auc", 0.6, 0.6524)):
        assert metrics[key]["raw"] == raw
        assert metrics[key]["ref_tool"] is metrics[key]["pct_of_sota"] is None
        assert metrics[key]["presentation_proxy"] == {"tool": "NetMHCIIpan_4.3_EL", "score": proxy}
    assert result["tcell_avg_pct"] is None
    assert result["matched_6metric_avg_pct"] is None


def test_missing_families_and_partial_stability_are_not_canonical_scores():
    tc = {
        f"{c}__{name}": {"track_auroc": 0.5}
        for c in ("I", "II")
        for name in ("pmhc_multimer", "soluble_factor_release", "activation_or_proliferation")
    }
    assert tcell_family_macro_auc(tc, "I") is None
    assert tcell_family_macro_auc(tc, "II") == 0.5
    tc["I__cytotoxicity"] = {"track_auroc": 0.9}
    assert tcell_family_macro_auc(tc, "I") == 0.6
    hl = {
        "I__fluorescence__clean": {"n": 39, "spearman": 0.3447},
        "I__radioactivity__clean": {"n": 35, "spearman": -0.2208},
    }
    assert clean_hl74_correlation(hl, "spearman") == 0.0772
    assert clean_hl74_correlation(hl, "pearson") is None
    hl["I__radioactivity__clean"]["n"] = 34
    assert clean_hl74_correlation(hl, "spearman") is None
