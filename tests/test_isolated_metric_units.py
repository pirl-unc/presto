"""Reporting regressions for Presto #205. All predictions are fixed numbers."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from presto.data.modular import MHCInput, Observation
from presto.training.isolated_assay_eval import (
    compute_isolated_affinity_metrics,
    compute_isolated_half_life_metrics,
    compute_ms_bias_audit,
)


def _measurement(endpoint, value, unit, qualifier="="):
    return Observation("test", "unit-test", endpoint, value=value, unit=unit, qualifier=qualifier)


def test_affinity_reporting_is_unit_invariant_for_exact_and_bounded_values():
    rows = [
        _measurement("ic50", 100, "nM"),
        _measurement("ic50", 500, "nM"),
        _measurement("ic50", 1000, "nM"),
        _measurement("ic50", 400, "nM", "<="),
        _measurement("ic50", 800, "nM", ">="),
    ]
    mixed = [
        replace(r, value=r.value / 1000, unit="uM") if i % 2 == 0 else r for i, r in enumerate(rows)
    ]
    predictions = np.log10([100, 500, 1000, 400, 800])
    base = compute_isolated_affinity_metrics(rows, predictions)
    assert compute_isolated_affinity_metrics(mixed, predictions) == base
    result = next(iter(base.values()))
    assert result["n_exact"] == 3 and result["n_exact_pos500"] == 2
    assert result["n_all_500nm"] == 5 and result["n_all_pos500"] == 3
    assert result["rmse_log10_nm"] == pytest.approx(0)


def test_equal_lower_bound_cannot_decide_an_inclusive_cutoff():
    rows = [_measurement("kd", 500, "nM", q) for q in ("=", "<", "<=", ">", ">=")]
    result = next(iter(compute_isolated_affinity_metrics(rows, np.zeros(5)).values()))
    assert result["n_exact"] == 1
    assert result["n_all_500nm"] == 4
    assert result["n_all_pos500"] == 3


def test_stability_reporting_uses_minutes_and_excludes_bounds():
    rows = [_measurement("half_life", t, "min") for t in (30, 60, 120)]
    mixed = [rows[0], replace(rows[1], value=1, unit="h"), replace(rows[2], value=7200, unit="s")]
    mixed.append(_measurement("half_life", 1, "h", ">="))
    base = compute_isolated_half_life_metrics(rows, np.log10([30, 60, 120]))
    assert compute_isolated_half_life_metrics(mixed, np.log10([30, 60, 120, 5])) == base
    result = next(iter(base.values()))
    assert result["n"] == 3 and result["rmse_log10_min"] == pytest.approx(0)


def test_isolated_reports_exclude_nonmatching_endpoints_and_reject_unknown_units():
    binary = _measurement("qualitative_binding", 1, "binary")
    assert compute_isolated_affinity_metrics([binary], np.zeros(1)) == {}
    assert compute_isolated_half_life_metrics([binary], np.zeros(1)) == {}
    with pytest.raises(ValueError, match="unsupported unit"):
        compute_isolated_affinity_metrics([_measurement("ic50", 1, "unknown")], np.zeros(1))


def test_independence_report_also_uses_canonical_concentrations():
    import torch

    class FixedReadings:
        def eval(self):
            return self

        def __call__(self, rows):
            return [
                SimpleNamespace(
                    value=torch.tensor(0.0), components={"ms_response": torch.tensor(i)}
                )
                for i in range(len(rows))
            ]

    rows = [
        replace(_measurement("ic50", value, "nM"), mhc=(MHCInput("A", "C"),))
        for value in (10, 100, 1000)
    ]
    mixed = [*rows[:2], replace(rows[2], value=1, unit="uM")]
    assert compute_ms_bias_audit(FixedReadings(), aff_rows=mixed) == compute_ms_bias_audit(
        FixedReadings(), aff_rows=rows
    )
