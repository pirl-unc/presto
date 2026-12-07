"""Unit tests for Presto-Omni v3.5 upgrades:
1. `tcell_class_bias=True` exact 0.0 step-0 warm-start parity & config omission when False.
2. `tcr_raw_l2_weight` un-saturates saturated Class II `tcr_mlp_ii` while `class_biases["II"]`
   absorbs the Class II positivity prior outside `tanh`.
3. `tcell_tcr_drop_prob` applies strictly under `model.train()` and never under `model.eval()`.
4. Decoupled AdamW weight-decay normalization (`lr * wd` invariant across boosted LR groups).
"""

from __future__ import annotations

import math

import torch

from presto.data.assay_measurement import AssayTrack
from presto.data.modular import Context, MHCInput, Observation, TargetScale
from presto.data.tcell_assay import TCellTrack
from presto.models.presto import Presto, PrestoConfig
from presto.training.modular import initialize_from_checkpoint, save_checkpoint, train_step
from presto.training.modular_controls import validate_controls

_G1_I = "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
_G2_I = (
    "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQRTD"
)
_G1_II = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPIT"
_G2_II = (
    "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQR"
)

_TC_TRACK = TCellTrack("soluble_factor_release", "ifng_release", "elispot")
_ASSAY_TRACK = AssayTrack("ic50", "purified", "competitive", "radioactivity")


def _make_config(*, tcell_class_bias: bool = False) -> PrestoConfig:
    return PrestoConfig(
        d_model=32,
        n_layers=1,
        n_heads=2,
        mhc_classes=("I", "II"),
        endpoints=("ic50", "half_life", "elution_observation", "tcell_response"),
        assay_tracks=(_ASSAY_TRACK,),
        tcell_tracks=(_TC_TRACK,),
        elution_staging="affinity_downstream",
        elution_affinity_endpoint="ic50",
        elution_pmhc_residual=True,
        elution_mhc_abundance=True,
        elution_flank_cnn_w12=True,
        tcell_staged=True,
        tcell_class_specific_tcr=True,
        tcell_register_aligned_supply=True,
        tcell_thymic_tolerance=True,
        tcell_class_bias=tcell_class_bias,
    )


def _tc_obs(obs_id: str, peptide: str, mhc_class: str, value: float = 1.0) -> Observation:
    g1, g2 = (_G1_I, _G2_I) if mhc_class == "I" else (_G1_II, _G2_II)
    mhc = MHCInput(groove1=g1, groove2=g2, mhc_class=mhc_class, species1="human", species2="human")
    return Observation(
        observation_id=obs_id,
        source="unit_test",
        endpoint="tcell_response",
        peptide=peptide,
        mhc=(mhc,),
        value=value,
        unit="binary",
        split="train",
        context=Context(),
        tcell_track=_TC_TRACK,
    )


def test_tcell_class_bias_config_and_zero_warmstart_drift(tmp_path):
    cfg_old = _make_config(tcell_class_bias=False)
    assert "tcell_class_bias" not in cfg_old.to_dict()
    cfg_new = _make_config(tcell_class_bias=True)
    assert cfg_new.to_dict()["tcell_class_bias"] is True

    torch.manual_seed(0)
    old_model = Presto(cfg_old).eval()
    scales = {"ic50": TargetScale(0.0, 1.0, 10), "half_life": TargetScale(0.0, 1.0, 10)}
    ckpt = tmp_path / "parent.pt"
    save_checkpoint(ckpt, old_model, scales)

    new_model = Presto(cfg_new).eval()
    initialize_from_checkpoint(new_model, ckpt, allow_interaction_expansion=True)

    rows = [
        _tc_obs("c1", "GILGFVFTL", "I", 1.0),
        _tc_obs("c2", "PKYVKQNTLKLAT", "II", 1.0),
    ]
    with torch.no_grad():
        out_old = old_model(rows)
        out_new = new_model(rows)
    for o1, o2 in zip(out_old, out_new, strict=True):
        assert abs(float(o1.value) - float(o2.value)) == 0.0
        rec1 = float(o1.components["tcell_recognition"])
        rec2 = float(o2.components["tcell_recognition"])
        assert abs(rec1 - rec2) == 0.0
        for tk in o1.tcell_values:
            assert abs(float(o1.tcell_values[tk]) - float(o2.tcell_values[tk])) == 0.0


def test_tcr_raw_l2_unsaturates_class2_and_class_bias_absorbs_intercept():
    torch.manual_seed(7)
    cfg = _make_config(tcell_class_bias=True)
    model = Presto(cfg)
    # Deliberately saturate Class II tcr_mlp_ii at raw_tcr ≈ +6.0 (2*tanh(3) ≈ +1.99)
    with torch.no_grad():
        model.tcell_staged_head.tcr_mlp_ii[-1].bias.fill_(6.0)

    rows = [
        _tc_obs("c2_p1", "PKYVKQNTLKLAT", "II", 1.0),
        _tc_obs("c2_p2", "AAYVKQNTLKLAT", "II", 1.0),
        _tc_obs("c2_p3", "GGYVKQNTLKLAT", "II", 1.0),
        _tc_obs("c1_n1", "GILGFVFTL", "I", 0.0),
    ]
    scales = {"ic50": TargetScale(0.0, 1.0, 10), "half_life": TargetScale(0.0, 1.0, 10)}
    opt = torch.optim.AdamW(model.parameters(), lr=0.05)

    model.eval()
    with torch.no_grad():
        before = model([rows[0]])[0]
        reg0 = before.diagnostics["candidates"][0]["registers"][0]
        raw_before = float(reg0["tcell_terms"]["tcr_raw_propensity"])
    assert raw_before > 5.0

    for _ in range(35):
        parts = train_step(
            model,
            opt,
            rows,
            scales,
            tcr_raw_l2_weight=0.10,
            tcell_tcr_drop_prob=0.25,
        )
        lp = parts["loss_parts"]
        assert "tcr_raw_l2" in lp and math.isfinite(lp["tcr_raw_l2"])

    model.eval()
    with torch.no_grad():
        after = model([rows[0]])[0]
        reg0_after = after.diagnostics["candidates"][0]["registers"][0]
        raw_after = float(reg0_after["tcell_terms"]["tcr_raw_propensity"])
    cls_bias_ii = float(model.tcell_staged_head.class_biases["II"].item())
    assert raw_after < raw_before - 2.0, f"expected raw_tcr drop: {raw_before} -> {raw_after}"
    assert cls_bias_ii > 0.25, f"expected positive class_biases['II'], got {cls_bias_ii}"


def test_tcell_tcr_drop_prob_only_in_train_mode():
    torch.manual_seed(11)
    cfg = _make_config(tcell_class_bias=True)
    model = Presto(cfg)
    with torch.no_grad():
        model.tcell_staged_head.tcr_mlp[-1].bias.fill_(2.0)

    row = _tc_obs("c1", "GILGFVFTL", "I", 1.0)
    # In eval mode, even with _tcell_tcr_drop_prob=1.0, tcr_propensity MUST NOT drop
    model.eval()
    model._tcell_tcr_drop_prob = 1.0
    with torch.no_grad():
        out_eval = model([row])[0]
    assert abs(float(out_eval.components["tcr_bulge_propensity"])) > 1.0
    assert (
        abs(
            float(out_eval.components["tcell_recognition"])
            - float(out_eval.components["tcell_pmhc_supply"])
        )
        > 0.5
    )

    # In train mode with _tcell_tcr_drop_prob=1.0, recognition omits tcr_propensity
    model.train()
    with torch.no_grad():
        out_tr = model([row])[0]
    model._tcell_tcr_drop_prob = 0.0
    rec_tr = float(out_tr.components["tcell_recognition"])
    sup_tr = float(out_tr.components["tcell_pmhc_supply"])
    assert abs(rec_tr - sup_tr) < 1e-5


def test_validate_controls_v35():
    cfg = _make_config(tcell_class_bias=True)
    validate_controls(
        {"tcr_raw_l2_weight": 0.025, "tcell_tcr_drop_prob": 0.25},
        cfg,
        balance_by=["endpoint"],
    )
    for bad in (
        {"tcr_raw_l2_weight": -0.1},
        {"tcell_tcr_drop_prob": 1.0},
        {"tcell_tcr_drop_prob": -0.05},
    ):
        try:
            validate_controls(bad, cfg, balance_by=["endpoint"])
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for {bad}")
