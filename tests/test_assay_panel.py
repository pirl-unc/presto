from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from presto.inference.percentiles import PercentileReference
from presto.inference.v9_unified import (
    DEFAULT_PANEL,
    Measurement,
    PrestoV9Unified,
    Question,
    Sample,
)
from presto.models.presto_v8 import PrestoV8
from presto.tests.test_register_presentation import observation, small_model


def sample() -> Sample:
    row = observation()
    return Sample("panel", row.peptide, row.mhc)


def test_percentiles_use_native_logits_midrank_and_tails() -> None:
    reference = PercentileReference.fit([20.0, 21.0, 21.0, 22.0], background="test")
    assert reference.evaluate(21.0)[0] == pytest.approx(50.0)
    assert reference.evaluate(22.0)[0] == pytest.approx(12.5)
    assert reference.evaluate(21.5)[2] is False
    assert reference.evaluate(60.0)[2] is True
    assert reference.evaluate(60.0)[0] < reference.evaluate(59.0)[0] < reference.evaluate(22.0)[0]
    assert math.isfinite(reference.evaluate(1e4)[1])
    compressed = PercentileReference.fit(list(range(10000)), background="large", max_knots=32)
    assert len(compressed.logits) <= 32
    assert compressed.evaluate(9999.0)[0] == pytest.approx(0.005)
    with pytest.raises(ValueError, match="distinct"):
        PercentileReference.fit([1.0, 1.0], background="bad")
    with pytest.raises(ValueError, match="finite"):
        PercentileReference.fit([1.0, math.nan], background="bad")


def test_panel_one_forward_and_reference_matching() -> None:
    model = small_model()
    predictor = PrestoV9Unified(model, checkpoint_id="test-weights")
    query = sample()
    dia = Measurement(acquisition_scheme="dia")
    before = predictor.panel(query, measurement=dia)
    assert before["tm"].status == "unavailable"
    assert before["presentation_percentile"].status == "unavailable"
    for ep, raw in (
        ("presentation_percentile", "presentation_logit"),
        ("ms_observation_percentile", "ms_observation_logit"),
    ):
        logit = before[raw].value
        assert logit is not None
        predictor.fit_percentile_reference(
            query, Question(ep, dia), [logit - 1, logit, logit + 1], background="fixed"
        )
    data = json.loads(json.dumps(predictor.export_percentile_references()))
    restored = PrestoV9Unified(model, checkpoint_id="test-weights")
    restored.load_percentile_references(data)
    with patch.object(model, "forward_batch", wraps=model.forward_batch) as call:
        answers = restored.panel(query, measurement=dia)
        assert call.call_count == 1
    assert tuple(answers) == DEFAULT_PANEL
    assert all(
        a.status in ("ok", "calibrated") and a.value is not None
        for k, a in answers.items()
        if k != "tm"
    )
    for ep in ("presentation_percentile", "ms_observation_percentile"):
        assert answers[ep].value == pytest.approx(50.0)
        assert answers[ep].metadata["background"] == "fixed"
    placements = answers["binding_register_distribution"].metadata["by_allele"]
    assert len(placements) == len(query.mhc)
    for allele in placements:
        assert sum(r["binding_weight"] for r in allele) == pytest.approx(1)
        assert sum(r["presentation_weight"] for r in allele) == pytest.approx(1)
        assert all(r["n_pfr"] + r["core"] + r["c_pfr"] == query.peptide for r in allele)
        assert any(r["n_pfr"] and r["c_pfr"] for r in allele)
    changed = restored.panel(query, measurement=Measurement(acquisition_scheme="dda"))
    assert changed["presentation_percentile"].value == pytest.approx(50.0)
    assert changed["ms_observation_percentile"].status == "unavailable"
    shortened = replace(query, mhc=query.mhc[:1])
    assert restored.answer(shortened, Question("presentation_percentile")).status == "unavailable"
    different = PrestoV9Unified(model, checkpoint_id="other")
    different.load_percentile_references(data)
    assert different.answer(query, Question("presentation_percentile")).value is None


def test_named_assays_and_absolute_amounts(tmp_path: Path) -> None:
    model = small_model()
    with torch.no_grad():
        model.ms_amount_heads["log10_copies_per_cell"].intercept.fill_(2.0)
        model.ms_amount_heads["log10_fmol"].intercept.fill_(-1.0)
        model.ms_int_pres_slope_raw["dda"].fill_(1.0)
        model.ms_int_pres_slope_raw["dia"].fill_(2.0)
    checkpoint = tmp_path / "test.pt"
    torch.save(
        {"model_config": asdict(model.config), "model_state_dict": model.state_dict()}, checkpoint
    )
    predictor = PrestoV9Unified.from_checkpoint(checkpoint)
    query = sample()
    questions = (
        [
            Question("ic50", Measurement("purified", "competitive", d), name=d)
            for d in ("radioactivity", "fluorescence")
        ]
        + [
            Question("elution_amount", Measurement(amount_unit=u), name=u)
            for u in ("copies_per_cell", "fmol")
        ]
        + [
            Question("elution_intensity", Measurement(acquisition_scheme=p), name=p)
            for p in ("dda", "dia")
        ]
    )
    answers = predictor.panel(query, questions)
    for q in questions:
        assert q.name is not None
        assert answers[q.name].value == pytest.approx(predictor.answer(query, q).value, abs=1e-5)
    assert answers["fmol"].unit == "log10_fmol"
    assert answers["copies_per_cell"].unit == "log10_copies_per_cell"
    assert float(answers["copies_per_cell"].value or 0.0) - float(
        answers["fmol"].value or 0.0
    ) == pytest.approx(3.0)
    assert answers["dda"].value != answers["dia"].value
    with pytest.raises(ValueError, match="unique"):
        predictor.panel(query, [Question("ic50"), Question("ic50")])
    uncalibrated = PrestoV9Unified(PrestoV8(replace(model.config, calibrated_ms_units=())))
    assert uncalibrated.answer(query, Question("elution_amount")).status == "unavailable"
