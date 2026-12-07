"""Tests for monotone_scalar AssayMeasurementLayer and elution_affinity_grad_scale."""

from __future__ import annotations

import pytest
import torch

from presto.data.assay_measurement import AssayTrack
from presto.data.modular import MHCInput, Observation
from presto.models.assay_measurement import AssayMeasurementLayer
from presto.models.presto import Presto, PrestoConfig

_G1 = "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSE"
_G2 = "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETL"


def test_monotone_scalar_assay_layer_exact_rank_invariance_across_tracks():
    tracks = (
        AssayTrack("ic50", "purified", "competitive", "fluorescence"),
        AssayTrack("ic50", "purified", "competitive", "radioactivity"),
        AssayTrack("kd_via_ic50", "purified", "competitive", "radioactivity"),
        AssayTrack("qualitative_binding", "purified", "direct", "fluorescence"),
    )
    layer = AssayMeasurementLayer(
        width=16,
        endpoints=("ic50", "kd_via_ic50", "qualitative_binding"),
        tracks=tracks,
        head_mode="monotone_scalar",
    )
    with torch.no_grad():
        layer.scale_factors["detector"]["fluorescence"].fill_(0.4)
        layer.scale_factors["detector"]["radioactivity"].fill_(-0.3)
        layer.bias_factors["detector"]["fluorescence"].fill_(-0.8)
        layer.bias_factors["detector"]["radioactivity"].fill_(0.5)
        layer.bias_factors["endpoint"]["kd_via_ic50"].fill_(0.25)

    torch.manual_seed(0)
    hidden = torch.randn(32, 16)
    out_ic50 = layer(hidden, "ic50")
    s_flu = out_ic50["ic50/purified/competitive/fluorescence"]
    s_rad = out_ic50["ic50/purified/competitive/radioactivity"]
    s_kd = layer(hidden, "kd_via_ic50")["kd_via_ic50/purified/competitive/radioactivity"]
    s_qb = layer(hidden, "qualitative_binding")["qualitative_binding/purified/direct/fluorescence"]
    s_ref = layer.score(hidden, "ic50", track=None)

    # Exact identical ordering across all affinity tracks & reference
    # (and exact reverse ordering for qualitative_binding).
    order_ref = torch.argsort(s_ref)
    assert torch.equal(torch.argsort(s_flu), order_ref)
    assert torch.equal(torch.argsort(s_rad), order_ref)
    assert torch.equal(torch.argsort(s_kd), order_ref)
    assert torch.equal(torch.argsort(-s_qb), order_ref)
    # Different tracks still retain distinct learned scale/bias calibration.
    assert not torch.allclose(s_flu, s_rad)


def test_elution_affinity_grad_scale_scales_gradients_and_preserves_default_config():
    cfg_default = PrestoConfig(
        endpoints=("ic50", "elution_observation"),
        mhc_classes=("I",),
        elution_staging="affinity_downstream",
        elution_affinity_endpoint="ic50",
        elution_detach_affinity=True,
    )
    d = cfg_default.to_dict()
    assert "assay_head_mode" not in d
    assert "elution_affinity_grad_scale" not in d

    def _grad_norm(grad_scale: float) -> float:
        torch.manual_seed(7)
        cfg = PrestoConfig(
            d_model=16,
            n_layers=1,
            n_heads=2,
            d_ff=32,
            dropout=0.0,
            endpoints=("ic50", "elution_observation"),
            mhc_classes=("I",),
            elution_staging="affinity_downstream",
            elution_affinity_endpoint="ic50",
            elution_detach_affinity=True,
            assay_head_mode="monotone_scalar",
            elution_affinity_grad_scale=grad_scale,
        )
        model = Presto(cfg)
        row = Observation(
            "e1",
            "fixture",
            "elution_observation",
            "GILGFVFTL",
            (MHCInput(_G1, _G2, "I"),),
            value=1.0,
            unit="binary",
            split="train",
            group_id="g1",
        )
        pred = model([row])[0].value
        pred.backward()
        g = model.assay_layer.decoder[0].weight.grad
        return 0.0 if g is None else float(g.norm().item())

    g0 = _grad_norm(0.0)
    g25 = _grad_norm(0.25)
    g100 = _grad_norm(1.0)
    assert g0 == 0.0
    assert g100 > 0.0
    assert g25 == pytest.approx(0.25 * g100, rel=1e-4)


def test_monotone_scalar_direct_dg_aligns_ic50_and_qualitative_binding_polarity():
    """ic50 (lower=stronger) and qualitative_binding (higher=stronger) must agree on direct_dg."""
    torch.manual_seed(11)
    tracks = (
        AssayTrack("ic50", "purified", "competitive", "radioactivity"),
        AssayTrack("ic50", "purified", "competitive", "fluorescence"),
        AssayTrack("qualitative_binding", "purified", "direct", "fluorescence"),
    )
    cfg = PrestoConfig(
        d_model=16,
        n_layers=1,
        n_heads=2,
        d_ff=32,
        dropout=0.0,
        endpoints=("ic50", "qualitative_binding"),
        mhc_classes=("I",),
        assay_tracks=tracks,
        assay_head_mode="monotone_scalar",
        direct_pocket_bilinear=True,
        direct_pocket_bilinear_shared=True,
    )
    model = Presto(cfg)
    model.eval()
    # Give direct_pocket_bilinear non-zero readout weight so gradient flows cleanly.
    with torch.no_grad():
        model.direct_pocket_bilinear.shared_linear_energy.weight.fill_(0.05)

    row_ic50 = Observation(
        "b1",
        "fixture",
        "ic50",
        "GILGFVFTL",
        (MHCInput(_G1, _G2, "I"),),
        value=10.0,
        unit="nM",
        split="train",
        group_id="g1",
    )
    row_qb = Observation(
        "q1",
        "fixture",
        "qualitative_binding",
        "GILGFVFTL",
        (MHCInput(_G1, _G2, "I"),),
        value=1.0,
        unit="binary",
        split="train",
        group_id="g1",
    )
    # Pushing IC50 DOWN (stronger binding) must move direct_pocket_bilinear in the EXACT
    # same direction as pushing qualitative_binding UP (stronger binding).
    model.zero_grad()
    out_ic = model([row_ic50])[0].value
    out_ic.backward()  # d(ic50)/d(theta) -> lowering ic50 moves along -grad
    g_ic = model.direct_pocket_bilinear.shared_linear_energy.bias.grad.item()

    model.zero_grad()
    out_qb = model([row_qb])[0].value
    (-out_qb).backward()  # raising qual_binding moves along -grad
    g_qb = model.direct_pocket_bilinear.shared_linear_energy.bias.grad.item()

    assert g_ic > 0.0
    assert g_qb > 0.0
    assert g_ic == pytest.approx(g_qb, rel=1e-4)


def test_warm_start_nonlinear_to_monotone_scalar_checkpoint(tmp_path):
    from presto.training.modular import TargetScale, initialize_from_checkpoint, save_checkpoint

    tracks = (
        AssayTrack("ic50", "purified", "competitive", "radioactivity"),
        AssayTrack("ic50", "purified", "competitive", "fluorescence"),
        AssayTrack("qualitative_binding", "purified", "direct", "fluorescence"),
    )
    old_cfg = PrestoConfig(
        d_model=16,
        n_layers=1,
        n_heads=2,
        d_ff=32,
        dropout=0.0,
        endpoints=("ic50", "qualitative_binding", "elution_observation"),
        mhc_classes=("I",),
        assay_tracks=tracks,
        elution_staging="affinity_downstream",
        elution_affinity_endpoint="ic50",
        elution_detach_affinity=True,
        assay_head_mode="nonlinear",
    )
    old_model = Presto(old_cfg)
    ckpt = tmp_path / "parent.pt"
    save_checkpoint(ckpt, old_model, {"ic50": TargetScale(mean=2.5, scale=1.0, exact_count=10)})

    new_cfg = PrestoConfig(
        d_model=16,
        n_layers=1,
        n_heads=2,
        d_ff=32,
        dropout=0.0,
        endpoints=("ic50", "qualitative_binding", "elution_observation"),
        mhc_classes=("I",),
        assay_tracks=tracks,
        elution_staging="affinity_downstream",
        elution_affinity_endpoint="ic50",
        elution_detach_affinity=True,
        assay_head_mode="monotone_scalar",
        elution_affinity_grad_scale=0.20,
    )
    new_model = Presto(new_cfg)
    initialize_from_checkpoint(new_model, ckpt, allow_interaction_expansion=True)
    assert torch.allclose(
        new_model.assay_layer.decoder[0].weight,
        old_model.assay_layer.decoder[0].weight[:, :16],
    )
    assert torch.allclose(
        new_model.assay_layer.decoder[2].weight,
        old_model.assay_layer.decoder[2].weight,
    )
    assert new_model.trained_elements["assay_layer.decoder.0.weight"].shape == (16, 16)
    # Run an actual train_step to prove trained_elements & backward work end-to-end.
    from presto.training.modular import train_step

    opt = torch.optim.AdamW(new_model.parameters(), lr=1e-3)
    row_ic = Observation(
        "b1",
        "fixture",
        "ic50",
        "GILGFVFTL",
        (MHCInput(_G1, _G2, "I"),),
        value=50.0,
        unit="nM",
        split="train",
        group_id="g1",
    )
    train_step(
        new_model,
        opt,
        [row_ic],
        {"ic50": TargetScale(mean=2.5, scale=1.0, exact_count=10)},
    )
