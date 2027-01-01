"""Unit tests for pMHC Boltzmann thermal survival, DIA melts, and Td50<->half_life<->Kd coupling."""

from __future__ import annotations

import math

import torch

from presto.data.modular import Context, MHCInput, Observation
from presto.data.tensor_batch import collate_observations_to_v8_batch
from presto.models.ms_assay import canonicalize_ms_assay_context
from presto.models.presto_v8 import ContinuousAssayModulator, PrestoV8, PrestoV8Config
from presto.training.v8_helpers import QUANT_CONTRAST_KEY, _make_control_observation
from presto.training.train_v8 import (
    _build_v8_plan,
    _compute_v8_chunk,
    _row_precision_weight,
    build_v8_optimizer,
    compute_v8_apc_contrast_loss,
)

# Mouse H-2Db and H-2Kb groove1/groove2 fragments (realistic diploid DC2.4 bag)
_H2_DB_G1 = (
    "GPHSMRYFETAVSRPGLEEPRYISVGYVDNKEFVRFDSDAENPRYEPRAPWMEQEGPEYWERETQKAKGQEQWFRVSLRNLLGYYNQSAG"
)
_H2_DB_G2 = (
    "GSHTLQQMSGCDLGSDWRLLRGYLQFAYEGRDYIALNEDLKTWTAADMAAQITRRKWEQSGAAEHYKAYLEGECVEWLHRYLKNGNATLLR"
)
_H2_KB_G1 = (
    "GPHSLRYFVTAVSRPGLGEPRYMEVGYVDDTEFVRFDSDAENPRYEPRARWMEQEGPEYWERETQKAKGNEQSFRVDLRTLLGYYNQSKG"
)
_H2_KB_G2 = (
    "GSHTIQVISGCEVGSDGRLLRGYQQYAYDGCDYIALNEDLKTWTAADMAALITKHKWEQAGEAERLRAYLEGTCVEWLRRYLKNGNATLLR"
)

_MHC_DB = MHCInput(
    groove1=_H2_DB_G1,
    groove2=_H2_DB_G2,
    mhc_class="I",
    grooves_on_same_chain=True,
    species1="mouse",
    species2="mouse",
)
_MHC_KB = MHCInput(
    groove1=_H2_KB_G1,
    groove2=_H2_KB_G2,
    mhc_class="I",
    grooves_on_same_chain=True,
    species1="mouse",
    species2="mouse",
)


def _cfg(**overrides: object) -> PrestoV8Config:
    kw: dict[str, object] = {
        "d_model": 64,
        "n_layers": 2,
        "n_heads": 4,
        "d_ff": 128,
        "dropout": 0.0,
        "q0_arch": "sliding_softpocket_fixed",
        "groove_grid_mode": "binding_groove",
        "unified_register_priors": True,
        "direct_pocket_bilinear": True,
        "direct_bilinear_rank": 8,
        "dedicated_ms_encoder": True,
        "detach_q5_upstream": True,
        "physical_mz_im": True,
        "sequence_pos_encoding": "rope",
        "distinct_binding_assay_heads": True,
        "thermodynamic_half_life_anchor": True,
        "half_life_kinetic_residual_bound": 0.45,
        "thermodynamic_thermal_anchor": True,
        "thermal_residual_bound": 15.0,
        "presentation_binding_model": "langmuir_occupancy",
        "bag_agg_mode": "logsumexp",
    }
    kw.update(overrides)
    return PrestoV8Config.from_dict(kw)  # type: ignore[arg-type]


def _dia_obs(
    obs_id: str,
    peptide: str,
    mhcs: tuple[MHCInput, ...],
    *,
    temp_c: float | None = None,
    endpoint: str = "elution_quantity:precursor_quantity",
    value: float | None = 10.0,
    qualifier: str = "=",
    provenance: dict[str, object] | None = None,
) -> Observation:
    prep = {"temp_c": float(temp_c)} if temp_c is not None else {}
    ctx = Context(
        preparation=prep,
        ms_assay={
            "acquisition_scheme": "zenoswath_dia",
            "analyzer_family": "zenotof_7600",
            "search_mode": "library_free_dia",
            "rescoring_method": "diann_nn",
        },
    )
    return Observation(
        observation_id=obs_id,
        source="pxd057919_dc24_thermostab",
        endpoint=endpoint,
        peptide=peptide,
        mhc=mhcs,
        value=value,
        qualifier=qualifier,
        context=ctx,
        provenance=dict(provenance or {}),
    )


def test_zenoswath_dia_canonicalization_and_temperature_extraction() -> None:
    canon = canonicalize_ms_assay_context(
        {
            "acquisition_scheme": "zenoswath_dia",
            "analyzer_family": "zenotof_7600",
            "rescoring_method": "diann_nn",
            "search_mode": "library_free_dia",
        }
    )
    assert canon["acquisition_scheme"] == "dia"
    assert canon["analyzer_family"] == "zenotof"
    assert canon["rescoring_method"] == "dl_neural_rescore"
    assert canon["search_mode"] == "library_free_dia"

    ctx_c = Context(preparation={"temp_c": 57.5})
    ctx_k = Context(preparation={"temperature": 330.65}, preparation_units={"temperature": "K"})
    assert ContinuousAssayModulator.extract_temperature_c(ctx_c) == 57.5
    assert abs((ContinuousAssayModulator.extract_temperature_c(ctx_k) or 0.0) - 57.5) < 1e-4
    v_full = ContinuousAssayModulator.extract_normalized_vector(ctx_c, strip_temperature=False)
    v_strip = ContinuousAssayModulator.extract_normalized_vector(ctx_c, strip_temperature=True)
    assert v_full[1] > 2.0 and v_strip[1] == 0.0


def test_temperature_never_leaks_into_stage4_ms_flyability_and_melts_stage3_monotonically() -> None:
    torch.manual_seed(7)
    model = PrestoV8(_cfg())
    model.eval()
    # Give non-zero weights to continuous_mod so any temperature leak into Stage 4 would show up!
    with torch.no_grad():
        model.output_types.continuous_mod.w_lin.weight.fill_(0.25)
        model.output_types.continuous_mod.w_out.weight.fill_(0.15)

    temps = [None, 37.0, 45.0, 55.0, 65.0, 73.0]
    rows = [
        _dia_obs(f"t_{i}", "SIINFEKL", (_MHC_DB, _MHC_KB), temp_c=t, value=10.0)
        for i, t in enumerate(temps)
    ]

    with torch.no_grad():
        out_eager = model.forward_batch(rows)
        coll = collate_observations_to_v8_batch(rows, model)
        out_coll = model.forward_collated(coll)

    # 1. Exact collated-vs-eager parity across Stage 3, Stage 4, and DIA elution intensity!
    for key in (
        "row_pres_mu",
        "row_obs_mu",
        "ms_flyability_score",
        "primary_mu",
        "row_thermal_log_survival",
    ):
        assert torch.allclose(out_eager[key], out_coll[key], atol=1e-5), f"Mismatch in {key}"

    # 2. ZERO temperature leakage into Stage 4 MHC-free MS flyability on elution rows!
    ms_mu = out_eager["ms_flyability_score"]
    assert torch.allclose(ms_mu, ms_mu[0].expand_as(ms_mu), atol=1e-6)

    # 3. Exact 0.0 shift between untagged (None) and physiological 37 C
    assert abs(float(out_eager["row_pres_mu"][0] - out_eager["row_pres_mu"][1])) < 1e-6
    assert abs(float(out_eager["row_thermal_log_survival"][0])) < 1e-6
    assert abs(float(out_eager["row_thermal_log_survival"][1])) < 1e-6

    # 4. Strictly monotone Boltzmann thermal melt across 37 -> 45 -> 55 -> 65 -> 73 C
    #    on BOTH presentation logit and elution_quantity_dia!
    pres_vals = out_eager["row_pres_mu"].tolist()
    dia_vals = out_eager["primary_mu"].tolist()
    surv_vals = out_eager["row_thermal_log_survival"].tolist()
    for a, b in zip(pres_vals[1:-1], pres_vals[2:], strict=True):
        assert a > b, f"Presentation did not melt monotonically: {pres_vals}"
    for a, b in zip(dia_vals[1:-1], dia_vals[2:], strict=True):
        assert a > b, f"DIA elution quantity did not melt monotonically: {dia_vals}"
    assert surv_vals[-1] < -2.5, f"Expected steep thermal melt at 73 C, got {surv_vals}"

    # 5. Pure MHC-free ms_quantity:retention_time keeps d_temp (column temp affects LC-RT)
    rt_37 = _dia_obs("rt37", "SIINFEKL", (), temp_c=37.0, endpoint="ms_quantity:retention_time")
    rt_65 = _dia_obs("rt65", "SIINFEKL", (), temp_c=65.0, endpoint="ms_quantity:retention_time")
    with torch.no_grad():
        rt_out = model.forward_batch([rt_37, rt_65])
        rt_coll = model.forward_collated(collate_observations_to_v8_batch([rt_37, rt_65], model))
    assert torch.allclose(rt_out["primary_mu"], rt_coll["primary_mu"], atol=1e-5)
    assert abs(float(rt_out["primary_mu"][0] - rt_out["primary_mu"][1])) > 1e-4

    # 6. predict_panel exposes thermal_log_survival & keeps intrinsic Tm invariant to heating temp
    panels = model.predict_panel([rows[1], rows[-1]])
    assert abs(float(panels[0]["presentation"]["thermal_log_survival"].detach())) < 1e-6
    assert float(panels[1]["presentation"]["thermal_log_survival"].detach()) < -2.5
    assert (
        abs(
            float(
                panels[0]["stability"]["tm"][0].detach() - panels[1]["stability"]["tm"][0].detach()
            )
        )
        < 1e-5
    )


def test_thermodynamic_thermal_anchor_couples_kd_half_life_td50_tm_and_survival() -> None:
    torch.manual_seed(11)
    model = PrestoV8(_cfg(thermodynamic_thermal_anchor=True))
    model.eval()
    zb = torch.randn(2, 64)
    zm = torch.randn(2, 64)
    # Peptide 0: tight binder (Kd = 10 nM -> log10_kd = 1.0); Peptide 1: weak (10 uM -> 4.0)
    kd_pair = torch.tensor([1.0, 4.0])
    with torch.no_grad():
        hl, _ = model._predict_binding_or_stability_batch(
            ["half_life", "half_life"],
            zb,
            zm,
            assay_methods=[None, None],
            contexts=[None, None],
            kd_canon_mu=kd_pair,
        )
        td, _ = model._predict_binding_or_stability_batch(
            ["td50", "td50"],
            zb,
            zm,
            assay_methods=[None, None],
            contexts=[None, None],
            kd_canon_mu=kd_pair,
        )
        tm, _ = model._predict_binding_or_stability_batch(
            ["tm", "tm"],
            zb,
            zm,
            assay_methods=[None, None],
            contexts=[None, None],
            kd_canon_mu=kd_pair,
        )
    # Tighter Kd -> longer half-life -> higher Td50 -> higher Tm (physical stability chain!)
    assert float(hl[0]) > float(hl[1]) + 1.0
    assert float(td[0]) > float(td[1]) + 5.0
    assert float(tm[0]) > float(tm[1]) + 5.0

    # Verify scalar parameters are routed to AdamW (never Muon)
    opt = build_v8_optimizer(model, optimizer_type="muon_adamw", lr=5e-4)
    muon_ids = {id(p) for g in opt.muon.param_groups for p in g["params"]}
    assert id(model.td50_hl_slope_raw) not in muon_ids
    assert id(model.td50_hl_center) not in muon_ids
    assert id(model.thermal_melt_tau_raw) not in muon_ids


def test_paired_thermal_melt_contrast_tobit_backprops_to_stability_and_kd() -> None:
    torch.manual_seed(19)
    model = PrestoV8(_cfg(thermodynamic_thermal_anchor=True))
    model.train()

    # Exact melt measurement at 55 C vs 37 C + left-censored melted dropout at 73 C vs 37 C
    r_exact = _dia_obs(
        "melt_55",
        "SIINFEKL",
        (_MHC_DB, _MHC_KB),
        temp_c=55.0,
        endpoint="elution_observation",
        value=1.0,
        provenance={
            QUANT_CONTRAST_KEY: {
                "target_log2_fc": -1.0,
                "fc_censor_status": "exact",
                "calibration_mode": "thermal_melt_survival",
                "control_temp_c": 37.0,
                "weight": 0.99,
            }
        },
    )
    r_drop = _dia_obs(
        "melt_73_drop",
        "ASNENMETM",
        (_MHC_DB, _MHC_KB),
        temp_c=73.0,
        endpoint="elution_observation",
        value=0.0,
        provenance={
            QUANT_CONTRAST_KEY: {
                "target_log2_fc": -4.0,
                "fc_censor_status": "left_censored_loss",
                "calibration_mode": "thermal_melt_survival",
                "control_temp_c": 37.0,
                "weight": 0.95,
            }
        },
    )
    # Control construction resets temp_c -> 37.0 cleanly
    ctrl = _make_control_observation(r_exact, r_exact.provenance[QUANT_CONTRAST_KEY])
    assert ContinuousAssayModulator.extract_temperature_c(ctrl.context) == 37.0

    # Verify exact cancellation of baseline pres + MS flyability in paired contrast:
    loss, metrics = compute_v8_apc_contrast_loss(model, [r_exact, r_drop])
    assert loss is not None and torch.isfinite(loss)
    assert metrics["apc_contrast_pairs"] == 2.0
    loss.backward()

    # Gradients MUST flow into melt width, Td50<->HL slope, HL<->Kd slope, and z_bind!
    assert model.thermal_melt_tau_raw is not None and model.thermal_melt_tau_raw.grad is not None
    assert float(model.thermal_melt_tau_raw.grad.abs()) > 0.0
    assert model.td50_hl_slope_raw is not None and model.td50_hl_slope_raw.grad is not None
    assert float(model.td50_hl_slope_raw.grad.abs()) > 0.0
    assert model.hl_kd_slope_raw is not None and model.hl_kd_slope_raw.grad is not None
    assert float(model.hl_kd_slope_raw.grad.abs()) > 0.0
    # Zero gradient into MHC-free MS backbone from paired thermal melt contrast!
    assert model.ms_backbone is not None
    ms_grad_sum = sum(
        float(p.grad.abs().sum()) for p in model.ms_backbone.parameters() if p.grad is not None
    )
    assert ms_grad_sum == 0.0


def test_pep_confidence_weighting_and_calibrated_left_censored_elution_quantity() -> None:
    r_high = _dia_obs(
        "q1",
        "SIINFEKL",
        (_MHC_DB, _MHC_KB),
        temp_c=37.0,
        value=2.0,
        qualifier="=",
        provenance={"pep": 0.001, "calibrated_tobit": True, "run_group_id": "pxd_rep1"},
    )
    r_unc = _dia_obs(
        "q2",
        "ASNENMETM",
        (_MHC_DB, _MHC_KB),
        temp_c=65.0,
        value=-3.0,
        qualifier="<",
        provenance={"pep": 0.25, "calibrated_tobit": True, "run_group_id": "pxd_rep1"},
    )
    assert abs(_row_precision_weight(r_high) - 0.999) < 1e-6
    assert abs(_row_precision_weight(r_unc) - 0.75) < 1e-6

    torch.manual_seed(23)
    model = PrestoV8(_cfg(thermodynamic_thermal_anchor=True))
    rows = [r_high, r_unc]
    plan = _build_v8_plan(rows)
    assert plan.qabund_cal_w > 0.0 and plan.qabund_lod_groups == 1
    loss, metrics = _compute_v8_chunk(model, rows, plan)
    assert torch.isfinite(loss) and math.isfinite(metrics["loss_quant_abundance"])
    loss.backward()
    assert model.td50_hl_slope_raw is not None and model.td50_hl_slope_raw.grad is not None
    assert float(model.td50_hl_slope_raw.grad.abs()) > 0.0


def test_legacy_checkpoint_strict_load_unchanged() -> None:
    """Existing checkpoints without thermodynamic_thermal_anchor load with strict=True."""
    legacy = PrestoV8(_cfg(thermodynamic_thermal_anchor=False))
    sd = legacy.state_dict()
    assert not any("td50_hl_" in k or "thermal_melt_tau" in k for k in sd)
    reloaded = PrestoV8(_cfg(thermodynamic_thermal_anchor=False))
    reloaded.load_state_dict(sd, strict=True)
    # Even legacy checkpoints immediately apply fixed tau=4.0 C Boltzmann melt at T > 37 C
    r37 = _dia_obs("l37", "SIINFEKL", (_MHC_DB,), temp_c=37.0)
    r70 = _dia_obs("l70", "SIINFEKL", (_MHC_DB,), temp_c=70.0)
    with torch.no_grad():
        out = reloaded.forward_batch([r37, r70])
    assert float(out["row_pres_mu"][0]) > float(out["row_pres_mu"][1]) + 1.0


def test_v9_unified_thermostability_and_thermal_survival_outputs() -> None:
    from presto.inference.v9_unified import Measurement, PrestoV9Unified, Question, Sample

    torch.manual_seed(31)
    model = PrestoV8(_cfg(thermodynamic_thermal_anchor=True)).eval()
    v9 = PrestoV9Unified(model, checkpoint_id="test_thermo")
    sample = Sample("s_kb", peptide="SIINFEKL", mhc=(_MHC_DB, _MHC_KB))

    # Direct tm, thermostability alias, td50, and monotone survival curve across 37 -> 73 C
    ans_tm = v9.answer(sample, Question("tm"))
    ans_alias = v9.answer(sample, Question("thermostability"))
    ans_td50 = v9.answer(sample, Question("td50"))
    assert ans_tm.status == "ok" and ans_tm.unit == "C" and ans_tm.value is not None
    assert ans_alias.status == "ok" and ans_alias.value == ans_tm.value
    assert ans_td50.status == "ok" and ans_td50.unit == "C" and ans_td50.value is not None

    curve = v9.predict_thermostability(sample, temperatures_c=(37.0, 45.0, 55.0, 65.0, 73.0))
    assert curve["tm"].value is not None
    assert abs(float(curve["tm"].value) - float(ans_tm.value)) < 1e-4
    fracs = [float(curve["survival_curve"][t].value) for t in (37.0, 45.0, 55.0, 65.0, 73.0)]
    assert all(0.0 < f < 1.0 for f in fracs)
    for a, b in zip(fracs[:-1], fracs[1:], strict=True):
        assert a > b, f"Thermal survival curve not monotone decreasing: {fracs}"
    assert curve["survival_curve"][73.0].metadata["relative_to_37c"] < 0.2

    # Measurement(temperature_c=...) also drives surface_presentation cleanly
    p37 = v9.answer(sample, Question("surface_presentation", Measurement(temperature_c=37.0)))
    p73 = v9.answer(sample, Question("surface_presentation", Measurement(temperature_c=73.0)))
    assert p37.value is not None and p73.value is not None and p37.value > p73.value + 1.0


def test_always_on_arrhenius_kinetic_temperature_law_on_half_life_and_koff() -> None:
    """Unpaired 4-37 C half_life/koff obeys physical Arrhenius kinetics even on legacy configs."""
    torch.manual_seed(41)
    # Works always-on even with thermodynamic_thermal_anchor=False (zero CLI flags!)
    model = PrestoV8(_cfg(thermodynamic_thermal_anchor=False)).eval()
    zb = torch.randn(4, 64)
    zm = torch.randn(4, 64)
    zb[:] = zb[0]
    zm[:] = zm[0]
    ctxs = [
        Context(),
        Context(preparation={"temperature_c": 37.0}),
        Context(preparation={"temperature_c": 25.0}),
        Context(preparation={"temperature_c": 4.0}),
    ]
    with torch.no_grad():
        hl, _ = model._predict_binding_or_stability_batch(
            ["half_life"] * 4, zb, zm, assay_methods=[None] * 4, contexts=ctxs
        )
        ko, _ = model._predict_binding_or_stability_batch(
            ["koff"] * 4, zb, zm, assay_methods=[None] * 4, contexts=ctxs
        )
    # Exact 0.0 difference between untagged and 37 C
    assert abs(float(hl[0] - hl[1])) < 1e-6
    assert abs(float(ko[0] - ko[1])) < 1e-6
    # Cooling 37 -> 25 C lengthens half_life by ~+0.78 log10 (6x) and slows k_off by -0.78 log10
    assert abs(float(hl[2] - hl[1]) - 0.78) < 0.05
    assert abs(float(ko[2] - ko[1]) + 0.78) < 0.05
    # Cooling 37 -> 4 C lengthens half_life by ~+2.31 log10 (~200x) and slows k_off by -2.31 log10
    assert abs(float(hl[3] - hl[1]) - 2.31) < 0.05
    assert abs(float(ko[3] - ko[1]) + 2.31) < 0.05


def test_aimd_oom_ceiling_alignment_avoids_tiny_third_microbatch() -> None:
    from presto.training.v8_helpers import AdaptiveMicrobatchController

    # With skip_ckpt active, first single-chunk OOM disables skip_ckpt BEFORE splitting micro_cap!
    ctrl = AdaptiveMicrobatchController(
        12192, min_cap=64, max_cap=16384, step_align=32, sb_skip_ckpt_budget=65536
    )
    cap1 = ctrl.on_oom(batch_rows=11472)
    assert cap1 == 12192 and ctrl.sb_skip_ckpt_budget == 0
    # Second OOM (with skip_ckpt=0) halves with ceiling alignment -> 5760 (2*5760=11520 >= 11472!)
    cap2 = ctrl.on_oom(batch_rows=11472)
    assert cap2 == 5760 and cap2 * 2 >= 11472


def test_tm_scalar_offset_prevents_td50_ranking_siphoning_and_preserves_offset() -> None:
    """Training on DSF Tm-only rows transfers peptide thermal ranking to SPA/untagged Td50."""
    from scipy.stats import spearmanr

    from presto.data.batch_recipe import BatchRecipe
    from presto.data.modular import AssayMethod

    torch.manual_seed(73)
    model = PrestoV8(_cfg(thermodynamic_thermal_anchor=False))
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-2)

    zb = torch.randn(24, 64)
    zm = torch.randn(24, 64)
    true_td = torch.linspace(38.0, 68.0, 24)
    true_tm = true_td + 6.0
    am_dsf = [AssayMethod(preparation="purified", mechanism="direct", detector="fluorescence")] * 24
    am_spa = [
        AssayMethod(preparation="purified", mechanism="direct", detector="radioactivity")
    ] * 24
    am_none = [None] * 24

    # Train ONLY on DSF tm (0 td50 rows — exact Hitlist v19/v20/v21 training regime)
    for _ in range(80):
        opt.zero_grad()
        tm_pred, _ = model._predict_binding_or_stability_batch(
            ["tm"] * 24, zb, zm, assay_methods=am_dsf, contexts=[None] * 24
        )
        loss = torch.nn.functional.smooth_l1_loss(tm_pred, true_tm)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        tm_out, _ = model._predict_binding_or_stability_batch(
            ["tm"] * 24, zb, zm, assay_methods=am_dsf, contexts=[None] * 24
        )
        td_dsf, _ = model._predict_binding_or_stability_batch(
            ["td50"] * 24, zb, zm, assay_methods=am_dsf, contexts=[None] * 24
        )
        td_spa, _ = model._predict_binding_or_stability_batch(
            ["td50"] * 24, zb, zm, assay_methods=am_spa, contexts=[None] * 24
        )
        td_none, _ = model._predict_binding_or_stability_batch(
            ["td50"] * 24, zb, zm, assay_methods=am_none, contexts=[None] * 24
        )

    # Matching assay_method: exact peptide-independent scalar shift (std == 0, |shift| <= 10 C)
    diffs = tm_out - td_dsf
    assert float(diffs.std().item()) < 1e-5
    assert float(diffs.abs().max().item()) <= 10.0 + 1e-4
    rho_tm = float(spearmanr(tm_out.numpy(), true_td.numpy()).statistic)  # type: ignore[union-attr]
    rho_td_dsf = float(spearmanr(td_dsf.numpy(), true_td.numpy()).statistic)  # type: ignore[union-attr]
    rho_td_spa = float(spearmanr(td_spa.numpy(), true_td.numpy()).statistic)  # type: ignore[union-attr]
    rho_td_none = float(spearmanr(td_none.numpy(), true_td.numpy()).statistic)  # type: ignore[union-attr]
    assert abs(rho_tm - rho_td_dsf) < 1e-6
    # Cross-detector transfer (DSF Tm -> SPA / untagged Td50): +/-2 C modulator prevents siphoning
    assert rho_td_spa > 0.90
    assert rho_td_none > 0.90

    # Mixed Tm + Td50 training learns positive constant assay offset while preserving rank parity
    model.train()
    for _ in range(40):
        opt.zero_grad()
        tm_p, _ = model._predict_binding_or_stability_batch(
            ["tm"] * 24, zb, zm, assay_methods=am_none, contexts=[None] * 24
        )
        td_p, _ = model._predict_binding_or_stability_batch(
            ["td50"] * 24, zb, zm, assay_methods=am_none, contexts=[None] * 24
        )
        loss = torch.nn.functional.smooth_l1_loss(
            tm_p, true_tm
        ) + torch.nn.functional.smooth_l1_loss(td_p, true_td)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        tm_m, _ = model._predict_binding_or_stability_batch(
            ["tm"] * 24, zb, zm, assay_methods=am_none, contexts=[None] * 24
        )
        td_m, _ = model._predict_binding_or_stability_batch(
            ["td50"] * 24, zb, zm, assay_methods=am_none, contexts=[None] * 24
        )
    mixed_diffs = tm_m - td_m
    assert float(mixed_diffs.std().item()) < 1e-5
    assert float(mixed_diffs.mean().item()) > 0.5

    # Full-epoch BatchRecipe caps stability & quantitative BA to <= 6.0 epochs
    recipe = BatchRecipe.default_multipass_recipe()
    proj = {
        r["stream_name"]: r
        for r in recipe.project_epoch_coverage(
            {
                "peptide_mhc_stability": 17_648,
                "class1_quantitative_affinity": 219_581,
                "class2_quantitative_affinity": 107_108,
            },
            batch_size=4096,
            total_steps=2400,
        )
    }
    assert proj["peptide_mhc_stability"]["projected_epochs"] <= 6.0
    assert proj["class2_quantitative_affinity"]["projected_epochs"] <= 6.0
    assert proj["class1_quantitative_affinity"]["projected_epochs"] <= 6.0
