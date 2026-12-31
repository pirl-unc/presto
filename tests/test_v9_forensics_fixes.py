"""Unit tests for Forensics Smoking Gun #1 (CleanFluor) and #2 (TopoPres) fixes."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn as nn

from presto.data.modular import AssayMethod, Context, MHCInput, Observation
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.train_v8 import train_step_v8

_HLA_A0201 = MHCInput(
    groove1="GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA",
    groove2="GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQR",
    mhc_class="I",
    grooves_on_same_chain=True,
)
_HLA_DRB1_0401 = MHCInput(
    groove1="IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN",
    groove2="GDTRPRFLEQVKHECHFFNGTERVRFLDRYFYHQEEYVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQKRAAVDTYCRHNYGVGESFTVQRRV",
    mhc_class="II",
    grooves_on_same_chain=False,
)


def _base_cfg(**overrides: Any) -> PrestoV8Config:
    kw: dict[str, Any] = {
        "d_model": 32,
        "n_layers": 1,
        "n_heads": 2,
        "d_ff": 64,
        "q0_arch": "sliding_softpocket",
        "groove_grid_mode": "imgt_surface100",
        "unified_register_priors": True,
        "anchor_pinned_bulge": True,
        "distinct_binding_assay_heads": True,
        "pres_wt_delta_bound": 2.0,
    }
    kw.update(overrides)
    return PrestoV8Config.from_dict(kw)


def _last_linear(mod: nn.Module) -> nn.Linear:
    assert isinstance(mod, nn.Sequential)
    last = mod[-1]
    assert isinstance(last, nn.Linear)
    return last


def _patch_crisp_open_prob(monkeypatch: pytest.MonkeyPatch, model: PrestoV8) -> None:
    sl = model.q0_sliding_head
    assert sl is not None
    orig_geom_fn: Any = sl.groove_geometry

    def _mock_geom(
        g_ctx_u: torch.Tensor, g_grid: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        out = orig_geom_fn(g_ctx_u, g_grid)
        # kappa_raw=7.0 -> open~0.0009 (closed); kappa_raw=-7.0 -> open~0.9991 (open)
        kap_raw = torch.tensor([7.0, -7.0], device=g_ctx_u.device, dtype=out["kappa_n_raw"].dtype)
        out["kappa_n_raw"] = kap_raw
        out["kappa_c_raw"] = kap_raw
        out["kappa_n"] = torch.nn.functional.softplus(kap_raw)
        out["kappa_c"] = torch.nn.functional.softplus(kap_raw)
        return out

    monkeypatch.setattr(sl, "groove_geometry", _mock_geom)


def test_cleanfluor_open_offset_always_active_and_retired_topopres_removed() -> None:
    m = PrestoV8(_base_cfg())
    assert not hasattr(m, "pres_kd_slope_open_raw")
    assert not hasattr(m, "pres_kd_center_open")
    assert not hasattr(m, "pres_proc_scale_open_raw")
    assert m.aff_assay_offset_open is not None


def test_pres_wt_delta_bound_caps_presentation_residual(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    m = PrestoV8(_base_cfg(pres_wt_delta_bound=1.25)).eval()

    obs = [
        Observation(
            observation_id="c1",
            source="unit",
            endpoint="elution_observation",
            peptide="NLVPMVATV",
            mhc=(_HLA_A0201,),
            context=Context(delivery="endogenous"),
            value=1.0,
            unit="binary",
        ),
        Observation(
            observation_id="c2",
            source="unit",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLAT",
            mhc=(_HLA_DRB1_0401,),
            context=Context(delivery="endogenous"),
            value=1.0,
            unit="binary",
        ),
    ]
    with torch.no_grad():
        m.readout.to_b_mu.bias.fill_(5.0)

    _patch_crisp_open_prob(monkeypatch, m)
    with torch.inference_mode():
        b = m.forward_batch(obs, compute_receptors=False)

    dw = b["c_delta_wt"].float()
    assert 1.15 < abs(float(dw[0])) <= 1.26, f"Expected ~1.25 bound, got {float(dw[0])}"
    assert 1.15 < abs(float(dw[1])) <= 1.26, f"Expected ~1.25 bound, got {float(dw[1])}"


def test_cleanfluor_isolates_open_groove_from_closed_fitc_offset_and_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    m = PrestoV8(
        _base_cfg(
            topology_gated_aff_offset=True,
            aff_fluor_open_bound=0.5,
        )
    ).eval()
    assert m.aff_assay_offset is not None and m.aff_assay_offset_open is not None

    fl_closed = _last_linear(m.aff_assay_offset["ic50_fluor_purified"])
    fl_open = _last_linear(m.aff_assay_offset_open["ic50_fluor_purified"])
    with torch.no_grad():
        fl_closed.bias[0].fill_(5.0)
        fl_open.bias[0].fill_(0.0)
        if m.aff_assay_pep_offset is not None:
            _last_linear(m.aff_assay_pep_offset["ic50_fluor_purified"]).bias.zero_()

    _patch_crisp_open_prob(monkeypatch, m)

    fluor_am = AssayMethod(preparation="purified", mechanism="competitive", detector="fluorescence")
    obs = [
        Observation(
            observation_id="fl_i",
            source="unit",
            endpoint="ic50",
            peptide="NLVPMVATV",
            mhc=(_HLA_A0201,),
            assay_method=fluor_am,
            value=100.0,
            unit="nM",
        ),
        Observation(
            observation_id="fl_ii",
            source="unit",
            endpoint="ic50",
            peptide="PKYVKQNTLKLAT",
            mhc=(_HLA_DRB1_0401,),
            assay_method=fluor_am,
            value=100.0,
            unit="nM",
        ),
    ]
    with torch.inference_mode():
        b = m.forward_batch(obs, compute_receptors=False)
        panels = m.predict_panel(obs)

    kd = b["q0"]["log10_kd"].float()
    prim = b["primary_values"].float()
    shift_c1 = float(prim[0] - kd[0])
    shift_c2 = float(prim[1] - kd[1])
    assert shift_c1 > 1.85, f"Closed Class I FITC should allow ~+2.0 shift, got {shift_c1}"
    assert abs(shift_c2) < 0.08, (
        f"Open Class II DELFIA must be isolated from MHC-I FITC shift, got {shift_c2}"
    )
    for i in range(2):
        assert abs(float(panels[i]["binding"]["ic50"][0]) - float(prim[i])) < 1e-5

    with torch.no_grad():
        fl_open.bias[0].fill_(5.0)
    with torch.inference_mode():
        b_cap = m.forward_batch(obs, compute_receptors=False)
    shift_c2_cap = float(b_cap["primary_values"][1] - b_cap["q0"]["log10_kd"][1])
    assert shift_c2_cap <= 0.55, f"Open Class II fluor shift exceeded 0.5 cap: {shift_c2_cap}"


def test_aff_offset_l2_regularizes_assay_offset_mlps() -> None:
    m = PrestoV8(_base_cfg(topology_gated_aff_offset=True))
    assert m.aff_assay_offset is not None and m.aff_assay_offset_open is not None
    with torch.no_grad():
        for p in m.aff_assay_offset.parameters():
            p.fill_(0.4)
        for p in m.aff_assay_offset_open.parameters():
            p.fill_(0.4)
    before = float(
        sum(p.pow(2).sum().item() for p in m.aff_assay_offset.parameters())
        + sum(p.pow(2).sum().item() for p in m.aff_assay_offset_open.parameters())
    )
    obs = [
        Observation(
            observation_id="b1",
            source="unit",
            endpoint="ic50",
            peptide="NLVPMVATV",
            mhc=(_HLA_A0201,),
            assay_method=AssayMethod(
                preparation="purified", mechanism="competitive", detector="fluorescence"
            ),
            value=100.0,
            unit="nM",
        )
    ]
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    metrics = train_step_v8(m, opt, obs, aff_offset_l2_weight=0.2)
    after = float(
        sum(p.pow(2).sum().item() for p in m.aff_assay_offset.parameters())
        + sum(p.pow(2).sum().item() for p in m.aff_assay_offset_open.parameters())
    )
    assert metrics["loss_aff_offset_l2"] > 0.1
    assert after < before
