"""Measurement-resolution tests using small models with no fitted weights."""

from dataclasses import asdict, replace
import math
from pathlib import Path

import pyarrow as pa
import pytest
import torch
from torch.nn import functional as F

from presto.data.arrow_pool import _ColumnarArrowRowStore
from presto.data.assay_measurement import AssayMethod
from presto.inference.v9_unified import Measurement, PrestoV9Unified, Question, Sample
from presto.models.physical_readouts import BindingCalls
from presto.models.presto_v8 import PrestoV8, _OUT_TYPE_TO_IDX
from presto.tests.test_register_presentation import observation, small_model
from presto.training.train_v8 import _build_v8_plan, _compute_v8_chunk


def shared_model(**options) -> PrestoV8:
    config = replace(
        small_model().config,
        coarse_binding=True,
        shared_stability=True,
        kinetic_presentation=True,
        thermodynamic_half_life_anchor=True,
        half_life_kinetic_residual_bound=0.45,
    )
    return PrestoV8(replace(config, **options)).eval()


def binary_row():
    row = observation()
    return replace(row, mhc=row.mhc[:1], endpoint="qualitative_binding", unit="binary")


@pytest.mark.parametrize("distinct", [False, True])
def test_binding_calls_are_coarsened_quantitative_assays(distinct: bool) -> None:
    model = shared_model(distinct_binding_assay_heads=distinct)
    row = binary_row()
    methods = [
        (None, "reference"),
        (AssayMethod("purified"), "reference"),
        (AssayMethod("purified", "direct", "fluorescence"), "kd"),
        (AssayMethod("purified", "competitive", "fluorescence"), "ic50"),
        (AssayMethod("cellular", "direct", "fluorescence"), "ec50"),
        (AssayMethod("cellular", "competitive", "fluorescence"), "ic50"),
        (AssayMethod("purified", "competitive", "radioactivity"), "ic50"),
    ]
    with torch.no_grad():
        for parameter in model.output_types.assay_axis_emb.values():
            parameter.normal_(0.0, 0.2)
        if distinct:
            for i, head in enumerate(model.aff_assay_offset.values()):
                head[-1].bias[0] = 0.1 * (i + 1)
    for m in observation().mhc:
        rows = []
        for method, scale in methods:
            call = replace(row, mhc=(m,), assay_method=method)
            rows.extend(
                [call, replace(call, endpoint="kd" if scale == "reference" else scale, unit="nM")]
            )
        out = model.forward_batch(rows, compute_receptors=False)
        scores = out["primary_mu"]
        reference = out["q0"]["log10_kd"]
        assert reference.numel() == 1
        for i, (method, scale) in enumerate(methods):
            measured = scores[2 * i + 1] if scale != "reference" else reference[0]
            conditions = model.output_types.embed_assay_method(
                method, device=scores.device, dtype=scores.dtype
            )
            expected = model.binding_calls(measured, conditions)
            torch.testing.assert_close(scores[2 * i], expected)
            grad = torch.autograd.grad(scores[2 * i], reference, retain_graph=True)[0]
            assert grad.item() < 0
        # The qualitative path has no free peptide classifier.
        binary_loss = F.softplus(-scores[::2]).mean()
        binary_loss.backward()
        assert model.binding_calls.threshold.grad.abs() > 0
        emb = model.output_types.type_emb.weight.grad
        assert emb[_OUT_TYPE_TO_IDX["qualitative_binding"]].abs().sum() == 0
        assert emb[_OUT_TYPE_TO_IDX["dissociation_constant"]].abs().sum() > 0
        if distinct:
            assert model.aff_assay_offset["ic50_fluor_purified"][-1].bias.grad[0].abs() > 0
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            panel = model.predict_panel(rows[:4])[2]["binding"]
            torch.testing.assert_close(panel["qualitative_binding"][0], scores[2])
            torch.testing.assert_close(panel["kd"][0], scores[3])


def test_graded_binding_is_an_ordered_partition_of_detection() -> None:
    calls = BindingCalls(12, ordinal=True)
    scores = torch.tensor([-1000.0, -2.0, 0.0, 2.0, 1000.0], requires_grad=True)
    log_probs = calls.grade_log_probabilities(scores)
    assert torch.isfinite(log_probs).all()
    probs = log_probs.exp()
    torch.testing.assert_close(probs.sum(-1), torch.ones_like(scores))
    torch.testing.assert_close(probs[:, 1:].sum(-1), scores.sigmoid())
    assert (probs[1:, 3] >= probs[:-1, 3]).all()
    targets = torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0])
    losses = calls.loss(scores, targets, [None, "low", "intermediate", "high", None])
    torch.testing.assert_close(losses[1:4], -log_probs[1:4, 1:].diagonal())
    torch.testing.assert_close(losses[-1], F.softplus(-scores[-1]))
    losses.sum().backward()
    assert torch.isfinite(scores.grad).all()


def test_binary_and_ordinal_labels_train_the_same_affinity() -> None:
    model = shared_model(ordinal_binding=True)
    row = binary_row()
    for level in (None, "low", "intermediate", "high"):
        example = replace(row, provenance={"binding_strength": level} if level else {})
        model.zero_grad(set_to_none=True)
        loss, _ = _compute_v8_chunk(model, [example], _build_v8_plan([example]))
        loss.backward()
        grad = model.binding_calls.grade_gaps.grad
        assert (grad is not None and grad.abs().sum().item() > 0) == (level is not None)
        assert model.binding_calls.threshold.grad.abs() > 0
    bad = replace(example, value=0.0)
    with pytest.raises(ValueError, match="graded positive"):
        _compute_v8_chunk(model, [bad], _build_v8_plan([bad]))


def test_binding_grade_hydration_is_explicit() -> None:
    data = [
        dict(
            observation_id=str(i),
            study_id="s",
            endpoint="qualitative_binding",
            unit="binary",
            value=1.0,
            qualifier=qual,
            is_below_lod=qual == ">",
            peptide="ACDEFGHIK",
            mhc_ids=[1],
            qualitative_measurement=label,
        )
        for i, (label, qual) in enumerate(
            [("Positive-High", "="), ("Positive", "="), ("Positive", ">")]
        )
    ]
    store = _ColumnarArrowRowStore(pa.Table.from_pylist(data))
    assert store.get_dict(0)["provenance"]["binding_strength"] == "high"
    assert "binding_strength" not in store.get_dict(1)["provenance"]
    assert store.get_dict(2)["value"] == 1.0


def test_method_aliases_resolve_equally_at_both_precisions() -> None:
    rows = [
        dict(
            observation_id=f"{endpoint}-{mech}",
            study_id="s",
            endpoint=endpoint,
            unit="binary" if endpoint == "qualitative_binding" else "nM",
            value=1.0,
            peptide="ACDEFGHIK",
            mhc_ids=[1],
            assay_preparation="purified",
            assay_mechanism=mech,
            assay_detector=det,
        )
        for mech, det, quant in (
            ("competitive_binding", "radiometric", "ic50"),
            ("direct_biophysical_binding", "fluorescence_or_luminescence", "kd"),
        )
        for endpoint in ("qualitative_binding", quant)
    ]
    store = _ColumnarArrowRowStore(pa.Table.from_pylist(rows))
    methods = [AssayMethod(**store.get_dict(i)["assay_method"]) for i in range(len(rows))]
    assert methods[0] == methods[1] == AssayMethod("purified", "competitive", "radioactivity")
    assert methods[2] == methods[3] == AssayMethod("purified", "direct", "unknown")


def test_reference_kinetics_and_protocol_isolation() -> None:
    model = shared_model()
    row = binary_row()
    endpoints = ["half_life", "koff", "kon", "tm", "td50", "kd", "ic50", "qualitative_binding"]
    rows = [replace(row, endpoint=ep) for ep in endpoints]
    output = model.forward_batch(rows, compute_receptors=False)
    reference = output["q0"]
    values = output["primary_mu"]
    torch.testing.assert_close(
        values[0] + values[1], values.new_tensor(math.log10(math.log(2.0) / 60))
    )
    torch.testing.assert_close(values[2], values[1] - reference["log10_kd"][0] + 9.0)
    assert abs(reference["kinetic_residual"].item()) <= 0.45
    for i in range(5):
        kinetic, thermal = torch.autograd.grad(
            values[i],
            (reference["log10_koff"], reference["thermal_reference_celsius"]),
            retain_graph=True,
        )
        assert (kinetic.abs().sum().item() > 0) == (i < 3)
        assert (thermal.abs().sum().item() > 0) == (i >= 3)
    detector = AssayMethod("purified", "direct", "fluorescence")
    with torch.no_grad():
        model.output_types.assay_axis_emb["detector__fluorescence"].fill_(0.5)
        model.stability_readouts.protocol.weight.zero_()
        model.stability_readouts.protocol.weight[0].fill_(0.25)
        model.stability_readouts.td50_offset.fill_(3.0)
        changed = [replace(r, assay_method=detector) for r in rows]
        new = model.forward_batch(changed, compute_receptors=False)
        assert new["primary_mu"][0] > values[0]
        torch.testing.assert_close(new["primary_mu"][1:4], values[1:4])
        torch.testing.assert_close(new["primary_mu"][4], values[4] + 3.0)
        torch.testing.assert_close(new["row_pres_mu"], output["row_pres_mu"])
        panel = model.predict_panel([changed[0]])[0]["stability"]
        for i, ep in enumerate(endpoints[:5]):
            torch.testing.assert_close(panel[ep][0], new["primary_mu"][i])


def test_presentation_uses_only_reference_kinetics_once() -> None:
    model = shared_model()
    no_direct = PrestoV8(replace(model.config, kinetic_presentation=False)).eval()
    missing, extra = no_direct.load_state_dict(model.state_dict(), strict=False)
    assert not missing and extra == ["kinetic_presentation_scale"]
    rows = [replace(observation(), mhc=(m,)) for m in observation().mhc]
    output = model.forward_batch(rows, compute_receptors=False)
    fast = model.forward_batch(rows, surface_only=True)
    baseline = no_direct.forward_batch(rows, surface_only=True)
    torch.testing.assert_close(fast["row_pres_mu"], output["row_pres_mu"])
    torch.testing.assert_close(
        output["row_pres_mu"] - baseline["row_pres_mu"], output["q0"]["kinetic_residual"]
    )
    output["row_pres_mu"].sum().backward()
    assert model.stability_readouts.kinetics.weight.grad.abs().sum() > 0
    for layer in (
        model.stability_readouts.thermal,
        model.stability_readouts.protocol,
        model.binding_calls.method,
    ):
        assert layer.weight.grad is None or layer.weight.grad.abs().sum() == 0


def test_checkpoint_reports_only_verified_thermal_and_ordinal_endpoints(tmp_path: Path) -> None:
    model = shared_model(ordinal_binding=True)
    row = binary_row()
    sample = Sample("x", row.peptide, row.mhc)
    before = PrestoV9Unified(model).panel(sample)
    assert before["tm"].value is None and before["td50"].value is None
    assert "strength_probabilities" not in before["qualitative_binding"].metadata
    path = tmp_path / "trained.pt"
    torch.save(
        dict(
            model_config=asdict(model.config),
            model_state_dict=model.state_dict(),
            verified_endpoints=["tm", "binding_strength"],
        ),
        path,
    )
    predictor = PrestoV9Unified.from_checkpoint(path)
    measurement = Measurement("purified", "competitive", "fluorescence")
    panel = predictor.panel(sample, measurement=measurement)
    assert panel["tm"].status == "ok" and panel["td50"].status == "unavailable"
    call = panel["qualitative_binding"]
    assert call.metadata["binding_scale"] == "ic50"
    assert call.log_variance is None
    probs = call.metadata["strength_probabilities"]
    assert sum(probs.values()) == pytest.approx(1.0)
    assert 1 - probs["negative"] == pytest.approx(call.metadata["positive_probability"], abs=1e-6)
    for ep in ("ic50", "half_life", "tm", "kon", "koff", "qualitative_binding"):
        assert predictor.answer(sample, Question(ep, measurement)).value == pytest.approx(
            panel[ep].value, abs=1e-5
        )
