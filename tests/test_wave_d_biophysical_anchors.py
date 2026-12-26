"""Unit tests for Wave D biophysical anchors, optimizer bucket fix, and all-15 % SoTA scoreboard."""

from __future__ import annotations

from typing import Any

import torch

from presto.data.assay_measurement import AssayMethod
from presto.data.modular import Context, MHCInput, Observation, TCellTrack
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.sota_scoreboard import EXTENDED_EXTERNAL_SOTA, compute_sota_scoreboard
from presto.training.train_v8 import _classify_v8_param, compute_v8_tcr_infonce_loss

_G1_C1 = (
    "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
)
_G2_C1 = (
    "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQ"
)
_G1_C2 = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
_G2_C2 = (
    "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEY"
    "RAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQRRV"
)


def _mhc_i() -> MHCInput:
    return MHCInput(groove1=_G1_C1, groove2=_G2_C1, grooves_on_same_chain=True, mhc_class="I")


def _mhc_ii() -> MHCInput:
    return MHCInput(groove1=_G1_C2, groove2=_G2_C2, grooves_on_same_chain=False, mhc_class="II")


def _tiny_cfg(**overrides: Any) -> PrestoV8Config:
    base: dict[str, Any] = {
        "d_model": 32,
        "n_heads": 4,
        "d_ff": 64,
        "n_layers": 1,
        "n_q0_layers": 1,
        "dropout": 0.0,
        "q0_arch": "sliding_softpocket",
        "groove_grid_mode": "binding_groove",
        "q5_tcr_kir_rim": True,
        "direct_pocket_bilinear": True,
        "anchor_pinned_bulge": True,
        "unified_register_priors": True,
        "distinct_binding_assay_heads": True,
        "topology_gated_aff_offset": True,
        "dedicated_ms_encoder": True,
        "detach_q5_upstream": True,
        "register_free_energy_mode": "occupancy_weighted_pocket_energy",
    }
    base.update(overrides)
    return PrestoV8Config(**base)


def test_thermodynamic_half_life_anchor_coupling_parity_and_gradients() -> None:
    torch.manual_seed(7)
    cfg = _tiny_cfg(thermodynamic_half_life_anchor=True, half_life_kinetic_residual_bound=1.5)
    model = PrestoV8(cfg).eval()
    assert model.hl_kd_slope_raw is not None and model.hl_kd_center is not None

    rows = [
        Observation(
            observation_id="hl_fl",
            source="test",
            endpoint="half_life",
            peptide="GILGFVFTL",
            mhc=(_mhc_i(),),
            assay_method=AssayMethod(detector="fluorescence"),
            context=Context(),
            value=120.0,
        ),
        Observation(
            observation_id="hl_ra",
            source="test",
            endpoint="half_life",
            peptide="PKYVKQNTLKLAT",
            mhc=(_mhc_ii(),),
            assay_method=AssayMethod(detector="radioactivity"),
            context=Context(),
            value=60.0,
        ),
        Observation(
            observation_id="ko_1",
            source="test",
            endpoint="koff",
            peptide="GILGFVFTL",
            mhc=(_mhc_i(),),
            assay_method=AssayMethod(detector="fluorescence"),
            context=Context(),
            value=0.001,
        ),
    ]
    with torch.inference_mode():
        fb = model.forward_batch(rows, compute_receptors=False)
        panels = model.predict_panel(rows)
    assert abs(float(fb["primary_mu"][0]) - float(panels[0]["stability"]["half_life"][0])) < 1e-5
    assert abs(float(fb["primary_mu"][1]) - float(panels[1]["stability"]["half_life"][0])) < 1e-5
    assert abs(float(fb["primary_mu"][2]) - float(panels[2]["stability"]["koff"][0])) < 1e-5
    assert (
        abs(float(fb["primary_mu"][0]) - float(panels[0]["stability"]["half_life_fluor"][0])) < 1e-5
    )

    z_b = torch.zeros((2, cfg.d_model))
    b_hl = torch.tensor(2.0)
    hl_raw = torch.tensor([2.0, 2.0])
    kd_pair = torch.tensor([1.0, 4.0])
    anchored = model._apply_thermodynamic_half_life(hl_raw, z_b, b_hl, kd_canon_mu=kd_pair)
    expected_delta = float(torch.nn.functional.softplus(model.hl_kd_slope_raw).item()) * 3.0
    assert abs(float((anchored[0] - anchored[1]).detach()) - expected_delta) < 1e-5

    model.train()
    model.zero_grad()
    out = model.forward_batch(rows[:2], compute_receptors=False)
    loss = out["primary_mu"].pow(2).mean()
    loss.backward()
    assert model.hl_kd_slope_raw.grad is not None and float(model.hl_kd_slope_raw.grad.abs()) > 0.0
    assert model.hl_kd_center.grad is not None and float(model.hl_kd_center.grad.abs()) > 0.0
    bilin_grads = [
        float(p.grad.abs().sum())
        for n, p in model.named_parameters()
        if "direct_bilinear" in n and p.grad is not None
    ]
    assert sum(bilin_grads) > 0.0


def test_recog_supply_anchor_and_peptide_tcr_surface_causality_and_parity() -> None:
    torch.manual_seed(11)
    cfg = _tiny_cfg(recog_supply_anchor=True, recog_peptide_tcr_surface=True)
    model = PrestoV8(cfg).eval()
    assert model.effector_interact is None
    assert model.recog_kd_slope_raw is not None
    assert model.recog_proc_lift_scale_raw is not None
    assert model.recog_pep_aa_emb is not None and model.recog_pep_proj is not None

    out_lin = model.recog_pep_proj[-1]
    assert isinstance(out_lin, torch.nn.Linear)
    with torch.no_grad():
        torch.nn.init.normal_(out_lin.weight, std=0.2)

    m1 = _mhc_i()
    cyto_trk = TCellTrack(family="cytotoxicity", response="cytotoxicity", method="chromium_release")
    mm_trk = TCellTrack(family="pmhc_multimer", response="multimer_binding", method="multimer")
    obs_exog_a = Observation(
        observation_id="cyto_exog_a",
        source="test",
        endpoint="tcell_response",
        peptide="GILGFVFTL",
        mhc=(m1,),
        tcell_track=cyto_trk,
        context=Context(delivery="peptide", source_n="AAAA", source_c="CCCC"),
        value=1.0,
    )
    obs_exog_b = Observation(
        observation_id="cyto_exog_b",
        source="test",
        endpoint="tcell_response",
        peptide="GILGFVFTL",
        mhc=(m1,),
        tcell_track=cyto_trk,
        context=Context(delivery="peptide", source_n="WWWW", source_c="YYYY"),
        value=1.0,
    )
    obs_endog = Observation(
        observation_id="cyto_endog",
        source="test",
        endpoint="tcell_response",
        peptide="GILGFVFTL",
        mhc=(m1,),
        tcell_track=cyto_trk,
        context=Context(delivery="unknown", source_n="AAAA", source_c="CCCC"),
        value=1.0,
    )
    obs_mm = Observation(
        observation_id="mm_1",
        source="test",
        endpoint="tcell_response",
        peptide="GILGFVFTL",
        mhc=(m1,),
        tcell_track=mm_trk,
        context=Context(delivery="preformed_pmhc"),
        value=1.0,
    )
    obs_mut = Observation(
        observation_id="mm_mut",
        source="test",
        endpoint="tcell_response",
        peptide="GILWWDFTL",
        mhc=(m1,),
        tcell_track=mm_trk,
        context=Context(delivery="preformed_pmhc"),
        value=1.0,
    )

    with torch.inference_mode():
        fb = model.forward_batch(
            [obs_exog_a, obs_exog_b, obs_endog, obs_mm, obs_mut], compute_receptors=False
        )
        panels = model.predict_panel([obs_exog_a, obs_exog_b, obs_endog, obs_mm, obs_mut])

    assert abs(float(fb["primary_mu"][0]) - float(fb["primary_mu"][1])) < 1e-6
    assert (
        abs(
            float(fb["primary_mu"][0])
            - float(panels[0]["receptors"]["innate_immunogenicity"]["cytotoxicity"][0])
        )
        < 1e-5
    )
    assert (
        abs(
            float(fb["primary_mu"][2])
            - float(panels[2]["receptors"]["innate_immunogenicity"]["cytotoxicity"][0])
        )
        < 1e-5
    )
    assert (
        abs(
            float(fb["primary_mu"][3])
            - float(panels[3]["receptors"]["innate_immunogenicity"]["pmhc_multimer"][0])
        )
        < 1e-5
    )
    assert abs(float(fb["primary_mu"][3]) - float(fb["primary_mu"][4])) > 1e-4

    model.train()
    model.zero_grad()
    out_t = model.forward_batch([obs_exog_a, obs_endog, obs_mm], compute_receptors=False)
    loss_t = out_t["primary_mu"].pow(2).mean()
    loss_t.backward()
    for name, p in model.named_parameters():
        if name.startswith(("encoder.", "q0_", "pres_interact.")) or "direct_bilinear" in name:
            assert p.grad is None or float(p.grad.abs().sum()) == 0.0, (
                f"Upstream grad leaked to {name}!"
            )
    g_kd = model.recog_kd_slope_raw.grad
    g_pr = model.recog_proc_lift_scale_raw.grad
    g_aa = model.recog_pep_aa_emb.weight.grad
    assert g_kd is not None and float(g_kd.abs()) > 0.0
    assert g_pr is not None and float(g_pr.abs()) > 0.0
    assert g_aa is not None and float(g_aa.abs().sum()) > 0.0

    tcr_rows = [
        Observation(
            observation_id="t1",
            source="test",
            endpoint="tcr_binding",
            peptide="GILGFVFTL",
            mhc=(m1,),
            tcr_a="CASSIRSSYEQYF",
            tcr_b="CASSLGQAYEQYF",
            value=1.0,
        ),
        Observation(
            observation_id="t2",
            source="test",
            endpoint="tcr_binding",
            peptide="NLVPMVATV",
            mhc=(m1,),
            tcr_a="CAVNTGNQFYF",
            tcr_b="CASSLAPGATNEKLFF",
            value=1.0,
        ),
    ]
    model.zero_grad()
    l_tcr, _ = compute_v8_tcr_infonce_loss(model, tcr_rows, max_pairs=4)
    assert l_tcr is not None and torch.isfinite(l_tcr)
    l_tcr.backward()
    g_aa2 = model.recog_pep_aa_emb.weight.grad
    assert g_aa2 is not None and float(g_aa2.abs().sum()) > 0.0

    sd = model.state_dict()
    model2 = PrestoV8(cfg).eval()
    model2.load_state_dict(sd, strict=True)


def test_groove_surface_encoder_and_wave_d_scalar_optimizer_buckets() -> None:
    cfg = _tiny_cfg(
        use_streamlined_groove_surface=True,
        thermodynamic_half_life_anchor=True,
        recog_supply_anchor=True,
        recog_peptide_tcr_surface=True,
    )
    model = PrestoV8(cfg)
    surf_buckets = {
        _classify_v8_param(model, n, p)[0]
        for n, p in model.named_parameters()
        if n.startswith("groove_surface_encoder.")
    }
    assert surf_buckets == {"core"}, f"Expected groove_surface_encoder in core, got {surf_buckets}"

    params_by_name = dict(model.named_parameters())
    for sname in (
        "hl_kd_slope_raw",
        "hl_kd_center",
        "recog_kd_slope_raw",
        "recog_kd_center",
        "recog_proc_lift_scale_raw",
    ):
        bkt, no_wd = _classify_v8_param(model, sname, params_by_name[sname])
        assert bkt == "scalar" and no_wd is True


def test_extended_all15_sota_scoreboard() -> None:
    rec = {
        "ppv_1to99_I_pres": 0.5550,
        "ppv_1to999_I_pres": 0.2321,
        "ppv_1to99_II_pres": 0.4333,
        "ppv_1to999_II_pres": 0.2417,
        "ic50_i": 0.7584,
        "ic50_ii": 0.7779,
        "hl_clean74_rho": 0.2903,
        "half_life_class_ii": 0.5413,
        "cd8_macro_auc": 0.6735,
        "cd4_macro_auc": 0.6454,
        "cross_species_val": {
            "cattle_clsI_BoLA_6_013_01": {"auroc_pres_zero_flank": 0.9455},
            "chicken_clsII_BLB_02_01": {"auroc_pres_zero_flank": 0.6029},
            "pig_clsI_SLA_1_04_01_bag15": {"auroc_pres_zero_flank": 0.8922},
        },
        "wave11_probes": {
            "rt_unseen_study_val_spearman": 0.9211,
            "im_val_within_run_spearman": 0.9529,
        },
    }
    sb = compute_sota_scoreboard(rec)
    ext = sb["extended_pct_sota"]
    assert set(ext.keys()) == set(EXTENDED_EXTERNAL_SOTA.keys())
    assert len(ext) == 15
    for k, entry in ext.items():
        assert entry["pct_of_sota"] == 100.0, f"{k}: {entry}"
    assert sb["half_life_class_ii_pct_sota"] == 100.0
    assert sb["cross_species_zero_flank_mean_pct_sota"] == 100.0
    assert sb["metrics"]["cd4_macro_auc"]["ref_tool"] is None
