"""Structural and gradient tests with synthetic observations, no fitted checkpoint."""

from dataclasses import asdict, replace
import math

import pyarrow as pa
import pytest
import torch

from presto.data.arrow_pool import _ColumnarArrowRowStore
from presto.data.modular import Context, Observation
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.models.register_presentation import PresentationRegisters
from presto.tests.test_register_output_and_teacher_heads import _mhc_c1, _mhc_c2
from presto.training.train_v8 import _build_v8_plan, _compute_v8_chunk


def small_model() -> PrestoV8:
    return PrestoV8(
        PrestoV8Config(
            d_model=32,
            n_heads=4,
            n_layers=1,
            d_ff=64,
            d_ctx=32,
            dropout=0.0,
            q0_arch="sliding_softpocket_fixed",
            register_presentation=True,
            use_dual_processing=True,
            openness_gated_pres_ctx=True,
            unified_register_priors=True,
            register_free_energy_mode="occupancy_weighted_pocket_energy",
            boltzmann_kd_residual_bound=0.0,
            dedicated_ms_encoder=True,
            distinct_binding_assay_heads=True,
            detach_q5_upstream=True,
            pres_wt_delta_bound=2.0,
            pres_wt_delta_bound_open=1.0,
            calibrated_ms_units=("log10_fmol", "log10_copies_per_cell"),
        )
    ).eval()


def observation() -> Observation:
    return Observation(
        observation_id="a",
        source="unit",
        endpoint="elution_observation",
        value=1.0,
        peptide="ACDEFGHIKLMNP",
        mhc=(_mhc_c1(), _mhc_c2()),
    )


def test_register_aggregation_and_repeated_pairs() -> None:
    log_weights = torch.tensor([0.25, 0.75, 1.0]).log().requires_grad_()
    registers = PresentationRegisters.expand(
        states=torch.eye(3),
        pair_ids=torch.tensor([0, 0, 1]),
        log_weights=log_weights,
        counts=torch.tensor([2, 1]),
        candidate_pairs=torch.tensor([0, 1, 0]),
        n_registers=5,
    )
    assert registers.candidate_ids.tolist() == [0, 0, 1, 2, 2]
    torch.testing.assert_close(registers.states, torch.eye(3)[[0, 1, 2, 0, 1]])
    loading = torch.tensor([math.log(3), 0.0, -3.0, 4.0, 4.0], requires_grad=True)
    total, wildtype, state, _, details = registers.pool(
        loading, torch.zeros(5), registers.states, torch.zeros(5)
    )
    torch.testing.assert_close(total, torch.tensor([math.log(1.5), -3.0, 4.0]))
    torch.testing.assert_close(wildtype, torch.zeros(3), atol=0, rtol=0)
    torch.testing.assert_close(
        state, torch.tensor([[0.5, 0.5, 0.0], [0.0, 0.0, 1.0], [0.25, 0.75, 0.0]])
    )
    grad, prior_grad = torch.autograd.grad(total.sum(), (loading, log_weights))
    torch.testing.assert_close(grad, details["presentation_weights"])
    torch.testing.assert_close(prior_grad, torch.tensor([0.25, -0.25, 0.0]))


def test_registers_learn_from_presentation_without_core_labels() -> None:
    model = small_model()
    row = observation()
    output = model.forward_batch([row], compute_receptors=False)
    info = output["q0"]["reg_info"]
    # No register labels or crystal data. The supervised scalar is MS detection.
    loss = torch.nn.functional.softplus(-output["primary_mu"]).sum()
    energy_grad = torch.autograd.grad(loss, info["cand_energies"], retain_graph=True)[0]
    weight_grad = torch.autograd.grad(loss, info["cand_log_probs"])[0]
    for pair in (0, 1):
        mask = info["cand_pair_ids"] == pair
        assert torch.isfinite(energy_grad[mask]).all()
        assert energy_grad[mask].abs().sum() > 0
        assert weight_grad[mask].abs().sum() > 0
        starts = info["cand_starts"][mask]
        ends = starts + info["cand_lens"][mask]
        assert (starts > 0).any() and (ends < len(row.peptide)).any()
    # Relabeling the same groove must not change its forward path.
    swapped = replace(
        row, mhc=tuple(replace(m, mhc_class="II" if i == 0 else "I") for i, m in enumerate(row.mhc))
    )
    other = model.forward_batch([swapped], compute_receptors=False)
    for name in ("binding_weights", "presentation_weights"):
        torch.testing.assert_close(
            output["presentation_registers"][name], other["presentation_registers"][name]
        )
    torch.testing.assert_close(output["row_pres_mu"], other["row_pres_mu"])


def test_mixed_rows_fast_path_conditions_and_panel() -> None:
    model = small_model()
    row = observation()
    rows = [
        row,
        replace(row, peptide="ACDEFGHI", mhc=row.mhc[:1]),
        replace(row, mhc=row.mhc[::-1], context=Context(delivery="peptide")),
        replace(row, endpoint="ms_response", mhc=()),
        replace(row, context=Context(ms_assay={"acquisition_scheme": "dia"})),
    ]
    with torch.no_grad():
        batch = model.forward_batch(rows, compute_receptors=False)
        fast = model.forward_batch(rows, surface_only=True)
        torch.testing.assert_close(batch["row_pres_mu"], fast["row_pres_mu"])
        torch.testing.assert_close(batch["row_obs_mu"], batch["row_pres_mu"] + batch["ms_det_mu"])
        torch.testing.assert_close(batch["row_pres_mu"][0], batch["row_pres_mu"][-1])
        for i, r in enumerate(rows):
            single = model.forward_batch([r], compute_receptors=False)
            torch.testing.assert_close(
                batch["row_pres_mu"][i], single["row_pres_mu"][0], atol=2e-5, rtol=1e-5
            )
        panels = model.predict_panel(rows)
        assert panels[3]["presentation_registers"] is None
        assert batch["z_pres_c"].shape == (7, 32)
        for panel, r in zip(panels, rows, strict=True):
            if not r.mhc:
                continue
            details = panel["presentation_registers"]
            assert details["binding_weights"].shape == (len(r.mhc), len(details["spans"]))
            for name in ("binding_weights", "presentation_weights"):
                torch.testing.assert_close(details[name].sum(-1), torch.ones(len(r.mhc)))
        supplied = panels[2]["presentation_registers"]
        torch.testing.assert_close(supplied["binding_weights"], supplied["presentation_weights"])
        torch.testing.assert_close(
            supplied["binding_weights"].flip(0),
            panels[0]["presentation_registers"]["binding_weights"],
        )
        torch.testing.assert_close(batch["c_delta_wt"][3:5], torch.zeros(2), atol=0, rtol=0)


def test_old_checkpoint_and_single_register_equivalence() -> None:
    config = asdict(small_model().config)
    del config["register_presentation"], config["calibrated_ms_units"]
    original = PrestoV8(PrestoV8Config(**config)).eval()
    new = PrestoV8(replace(original.config, register_presentation=True)).eval()
    new.load_state_dict(original.state_dict(), strict=True)
    row = observation()
    rows = [replace(row, peptide="ACDEFGHI"), row]
    before = original.forward_batch(rows, compute_receptors=False)
    after = new.forward_batch(rows, compute_receptors=False)
    assert "presentation_registers" not in before
    for name in ("log10_kd", "log10_half_life", "z_bind"):
        torch.testing.assert_close(before["q0"][name], after["q0"][name])
    for name in ("row_pres_mu", "row_pres_log_var", "primary_mu", "primary_log_var"):
        torch.testing.assert_close(before[name][0], after[name][0])
    with pytest.raises(ValueError, match="sliding"):
        PrestoV8Config(register_presentation=True, q0_arch="pairformer_monotone_dp")


def test_ms_scales_and_gradients() -> None:
    model = small_model()
    row = observation()
    amount = replace(row, endpoint="elution_quantity:intensity", unit="log10_fmol", value=1.4)
    intensity = replace(amount, unit="log10_intensity")
    rows = [row, amount, replace(amount, unit="log10_copies_per_cell"), intensity]
    batch = model.forward_batch(rows, compute_receptors=False)
    predicted = batch["primary_mu"]
    assert predicted[0] == batch["row_obs_mu"][0]
    parameter = model.ms_int_pres_slope_raw["unknown"]
    for i in range(4):
        model.zero_grad(set_to_none=True)
        predicted[i].backward(retain_graph=True)
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in model.pres_interact.parameters()
        )
        for j, unit in enumerate(("log10_fmol", "log10_copies_per_cell"), start=1):
            grad = model.ms_amount_heads[unit].intercept.grad
            assert (grad is not None and bool(grad.abs() > 0)) == (i == j)
        assert (parameter.grad is not None and bool(parameter.grad.abs() > 0)) == (i == 3)
        ms_gradient = any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in model.ms_backbone.parameters()
        )
        assert ms_gradient == (i in (0, 3))
    censored = replace(amount, value=0.3, qualifier="<")
    plan = _build_v8_plan([censored], calibrated_ms_units=model.config.calibrated_ms_units)
    assert plan.qabund_cal_w == 1 and plan.qabund_rank_groups == 0
    model.zero_grad(set_to_none=True)
    loss, _ = _compute_v8_chunk(model, [censored], plan)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.ms_amount_heads["log10_fmol"].intercept.grad > 0


def test_hydrate_physical_ms_units_and_bounds() -> None:
    rows = [
        dict(
            observation_id=str(i),
            study_id="s",
            peptide="ACDEFGHIK",
            endpoint="elution_quantity:intensity",
            unit=unit,
            value=value,
            qualifier=qualifier,
            value_status="observed" if qualifier == "=" else "below_lloq",
            lod_value=value if qualifier == "<" else None,
            mhc_ids=[1],
        )
        for i, (unit, value, qualifier) in enumerate(
            (
                ("copies_per_cell", 100.0, "="),
                ("fmol", 0.1, "<"),
                ("peak_area", 1000.0, "="),
                ("fmol", 0.0, "="),
            )
        )
    ]
    store = _ColumnarArrowRowStore(pa.Table.from_pylist(rows))
    for i, (unit, target) in enumerate(
        (("log10_copies_per_cell", 2.0), ("log10_fmol", -1.0), ("log10_intensity", 3.0))
    ):
        hydrated = store.get_dict(i)
        assert hydrated["unit"] == unit and hydrated["value"] == pytest.approx(target)
        assert hydrated["qualifier"] == rows[i]["qualifier"]
        assert (hydrated["quantity_contract"]["normalization"] == "none") == (i < 2)
    with pytest.raises(ValueError, match="positive|nonpositive|invalid|non-positive"):
        store.get_dict(3)


def test_mixed_alkylation_changes_only_ms_path() -> None:
    from presto.data.arrow_pool import canonicalize_hitlist_ms_assay_value

    assert canonicalize_hitlist_ms_assay_value("alkylation_state", "mixed") == "mixed"
    model = PrestoV8(replace(small_model().config, learn_mixed_alkylation=True)).eval()
    row = observation()
    mixed = replace(row, context=Context(ms_assay={"alkylation_state": "mixed"}))
    parameter = model.output_types.ms_axis_emb["alkylation_state__mixed"]
    with torch.no_grad():
        parameter.fill_(0.5)
    result = model.forward_batch([row, mixed], compute_receptors=False)
    assert torch.count_nonzero(result["e_ms_mod"][0]) == 0
    assert torch.count_nonzero(result["e_ms_mod"][1]) > 0
    torch.testing.assert_close(result["row_pres_mu"][0], result["row_pres_mu"][1])
    assert torch.autograd.grad(result["row_pres_mu"].sum(), parameter, allow_unused=True)[0] is None
    assert torch.autograd.grad(result["row_obs_mu"][1], parameter)[0].abs().sum() > 0


def test_relative_ms_loss_is_scoped_to_sample_and_signal_unit() -> None:
    row = replace(
        observation(),
        endpoint="elution_quantity:intensity",
        unit="log10_intensity",
        provenance={"sample_id": 1, "signal_unit": "peak_area"},
    )
    other = replace(row, peptide="ACDEFGHIKL", value=3.0)
    assert _build_v8_plan([row, other]).qabund_rank_groups == 1
    for sample, unit in ((2, "peak_area"), (1, "tmt_reporter_intensity")):
        mismatched = replace(other, provenance={"sample_id": sample, "signal_unit": unit})
        assert _build_v8_plan([row, mismatched]).qabund_rank_groups == 0
    censored = replace(other, qualifier="<")
    plan = _build_v8_plan([row, censored])
    assert plan.qabund_cal_w == 0 and plan.qabund_lod_groups == 1


def test_binary_ms_labels_and_presence_only_rows() -> None:
    rows = [
        dict(
            observation_id=str(i),
            study_id="s",
            peptide="ACDEFGHIK",
            endpoint=endpoint,
            unit=unit,
            value=value,
            mhc_ids=[1],
        )
        for i, (unit, value) in enumerate((("binary", 0.0), ("binary", 1.0), ("", None)))
        for endpoint in ("elution_observation", "untyped_mhc_ms_observation", "bulk_observation")
    ]
    store = _ColumnarArrowRowStore(pa.Table.from_pylist(rows))
    assert [store.get_dict(i)["value"] for i in range(len(rows))] == [0.0] * 3 + [1.0] * 6
