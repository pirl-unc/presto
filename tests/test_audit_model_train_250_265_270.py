"""Regression tests for Presto audit issues #250, #265, #266, #267, #268, #269, and #270 (model)."""

from __future__ import annotations

from dataclasses import replace
import inspect
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from presto.data.modular import Context, MHCInput, Observation
from presto.data.modular_quantitative import QuantitativeDomain
from presto.models import presto_v8 as v8_mod
from presto.models.presto_v8 import (
    _OUT_TYPE_TO_IDX,
    PrestoV8,
    PrestoV8Config,
    _DirectPocketBilinearModule,
    decode_binding_register,
)
from presto.models.presto_v8_ensemble import PrestoV8Ensemble
from presto.training.apc_contrasts import (
    QUANT_CONTRAST_KEY,
    APCContrastPool,
    apc_contrast_loss,
)
from presto.training.train_v8 import _score_apc_contrast_from_batch, train_step_v8


def _tiny_cfg(**overrides: Any) -> PrestoV8Config:
    base: dict[str, Any] = dict(d_model=32, n_layers=1, n_heads=4, d_ff=64, dropout=0.0)
    base.update(overrides)
    return PrestoV8Config(**base)


def _dummy_mhc(tag: str = "A") -> MHCInput:
    g1 = (tag * 85)[:85]
    g2 = ("C" if tag != "C" else "D") * 85
    return MHCInput(mhc_class="I", groove1=g1, groove2=g2, grooves_on_same_chain=True)


def _dummy_mhc_alt() -> MHCInput:
    return MHCInput(
        mhc_class="I",
        groove1="DEFGHIKLMNPQRSTVWY" * 4 + "DEFGHIKLMNPQR",
        groove2="WVYTSRQPNMLKIHGFED" * 4 + "WVYTSRQPNMLKI",
        grooves_on_same_chain=True,
    )


def _elution_intensity_row(scheme: str, charge: int | None) -> Observation:
    row = Observation(
        observation_id=f"r_{scheme}_{charge}",
        source="unit",
        endpoint="elution_quantity:intensity",
        peptide="ACDEFGHIK",
        mhc=(_dummy_mhc(),),
        value=1.0,
        unit="log10_intensity",
        quantity_contract=QuantitativeDomain(
            "ms_int", "log10_intensity", "identity", "within_run", "test"
        ),
        context=Context(
            delivery="endogenous",
            ms_assay={
                "acquisition_scheme": scheme,
                "analyzer_family": "orbitrap_high_res",
                "fragmentation_mode": "hcd",
            },
        ),
        provenance={"precursor_charge": charge},
    )
    row.validate()
    return row


# ---------------------------------------------------------------------------
# #250: Shared MS intensity & detectability readout contract (charge + prior)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("acq_scheme", "paradigm"),
    [("dda", "dda"), ("dia", "dia"), ("targeted_ms2", "targeted")],
)
def test_audit_250_elution_intensity_precursor_charge_and_prior_parity(
    acq_scheme: str, paradigm: str
) -> None:
    """forward_batch, predict_panel, and predict_ms_intensity_component share one MS contract."""
    torch.manual_seed(71)
    model = PrestoV8(_tiny_cfg()).eval()
    with torch.no_grad():
        # Activate zero-initialized charge, MS-assay, and prior-bias paths so no mismatch hides
        charge_out = model.output_types.charge_mod[-1]
        assert isinstance(charge_out, torch.nn.Linear)
        charge_out.weight.fill_(0.25)
        for p in model.output_types.ms_axis_emb.values():
            p.fill_(0.15)
        model.output_types.type_prior_bias[_OUT_TYPE_TO_IDX[f"elution_quantity_{paradigm}"]] = 1.75
        model.output_types.type_prior_bias[_OUT_TYPE_TO_IDX[f"ms_detectability_{paradigm}"]] = -0.65

    rows = [_elution_intensity_row(acq_scheme, q) for q in (None, 2, 4)]
    with torch.inference_mode():
        fb = model.forward_batch(rows, receptors=())
        panels = model.predict_panel(rows, receptors=())
        comp_mu, comp_lv = model.predict_ms_intensity_component(
            [r.peptide for r in rows],
            paradigm=paradigm,
            ms_assay=rows[0].context.ms_assay,
            precursor_charges=[None, 2, 4],
        )

    panel_key = f"elution_intensity_{paradigm}"
    panel_mu = torch.stack([p["presentation"][panel_key][0] for p in panels])
    panel_lv = torch.stack([p["presentation"][panel_key][1] for p in panels])
    assert torch.allclose(fb["primary_mu"], panel_mu, atol=1e-6)
    assert torch.allclose(fb["primary_log_var"], panel_lv, atol=1e-6)

    # Precursor charge modulates the primary intensity readout, while surface pres stays fixed
    assert not torch.allclose(fb["primary_mu"][0], fb["primary_mu"][1], atol=1e-4)
    assert not torch.allclose(fb["primary_mu"][1], fb["primary_mu"][2], atol=1e-4)
    assert torch.allclose(fb["row_pres_mu"][0], fb["row_pres_mu"][1], atol=1e-6)
    assert torch.allclose(fb["row_pres_mu"][1], fb["row_pres_mu"][2], atol=1e-6)

    # Detectability head also honors non-zero prior_bias identically across both paths
    det_key = f"detectability_{paradigm}"
    det_mu_panel = torch.stack([p["ms"][det_key][0] for p in panels])
    det_lv_panel = torch.stack([p["ms"][det_key][1] for p in panels])
    assert torch.allclose(fb["ms_det_mu"], det_mu_panel, atol=1e-6)
    assert torch.allclose(fb["ms_det_log_var"], det_lv_panel, atol=1e-6)

    # Standalone intensity component helper matches panel ms["intensity_bias_*"] exactly
    ib_key = f"intensity_bias_{paradigm}"
    ib_mu_panel = torch.stack([p["ms"][ib_key][0] for p in panels])
    ib_lv_panel = torch.stack([p["ms"][ib_key][1] for p in panels])
    assert torch.allclose(comp_mu, ib_mu_panel, atol=1e-6)
    assert torch.allclose(comp_lv, ib_lv_panel, atol=1e-6)


# ---------------------------------------------------------------------------
# #265: Explicit endpoint dispatch independent of optional MHC candidates
# ---------------------------------------------------------------------------


def test_audit_265_processing_and_bulk_routing_independent_of_optional_mhc() -> None:
    """Optional single MHC must NEVER reroute processing/bulk/MS endpoints to elution output."""
    torch.manual_seed(71)
    model = PrestoV8(_tiny_cfg()).eval()
    dummy = _dummy_mhc()
    q_dig = QuantitativeDomain("cleave_yield", "zscore", "identity", "within_run", "unit")
    q_bulk = QuantitativeDomain("bulk_int", "zscore", "identity", "within_run", "unit")
    q_rt = QuantitativeDomain("retention_time", "irt", "identity", "within_run", "unit")

    cases: list[tuple[Observation, str]] = [
        (
            Observation(
                "tap_ic50",
                "dummy",
                "tap_ic50",
                peptide="ACDEFGHIK",
                value=10.0,
                unit="nM",
                context=Context(enzyme="tap"),
            ),
            "q1",
        ),
        (
            Observation(
                "tap_transport",
                "dummy",
                "tap_transport",
                peptide="ACDEFGHIK",
                value=1.0,
                unit="binary",
                context=Context(enzyme="tap"),
            ),
            "q1",
        ),
        (
            Observation(
                "digest_obs",
                "dummy",
                "digest_observation",
                peptide="ACDEFGHIK",
                value=1.0,
                unit="binary",
                context=Context(enzyme="trypsin"),
            ),
            "q1",
        ),
        (
            Observation(
                "digest_qty",
                "dummy",
                "digest_quantity:cleavage",
                peptide="ACDEFGHIK",
                value=0.5,
                unit="zscore",
                quantity_contract=q_dig,
                context=Context(enzyme="trypsin"),
            ),
            "q1",
        ),
        (
            Observation(
                "prot_obs_enz",
                "dummy",
                "proteasome_observation",
                peptide="ACDEFGHIK",
                value=1.0,
                unit="binary",
                context=Context(enzyme="proteasome_20s"),
            ),
            "q1",
        ),
        (
            Observation(
                "prot_obs_none",
                "dummy",
                "proteasome_observation",
                peptide="ACDEFGHIK",
                value=1.0,
                unit="binary",
                context=Context(),
            ),
            "q1",
        ),
        (
            Observation(
                "bulk_obs",
                "dummy",
                "bulk_observation",
                peptide="ACDEFGHIK",
                value=1.0,
                unit="binary",
                context=Context(enzyme="trypsin"),
            ),
            "bulk",
        ),
        (
            Observation(
                "bulk_qty",
                "dummy",
                "bulk_quantity:abundance",
                peptide="ACDEFGHIK",
                value=0.5,
                unit="zscore",
                quantity_contract=q_bulk,
                context=Context(enzyme="trypsin"),
            ),
            "bulk",
        ),
        (
            Observation(
                "ms_resp",
                "dummy",
                "ms_response",
                peptide="ACDEFGHIK",
                value=1.0,
                unit="binary",
            ),
            "ms_det",
        ),
        (
            Observation(
                "ms_rt",
                "dummy",
                "ms_quantity:retention_time",
                peptide="ACDEFGHIK",
                value=0.2,
                unit="irt",
                quantity_contract=q_rt,
            ),
            "ms_qty",
        ),
    ]

    for row_no_mhc, expected_route in cases:
        row_with_mhc = replace(
            row_no_mhc, observation_id=f"{row_no_mhc.observation_id}_mhc", mhc=(dummy,)
        )
        row_no_mhc.validate()
        row_with_mhc.validate()
        with torch.inference_mode():
            out = model.forward_batch([row_no_mhc, row_with_mhc], receptors=())
        assert torch.allclose(out["primary_mu"][0], out["primary_mu"][1], atol=1e-6), (
            f"{row_no_mhc.endpoint} primary_mu changed when optional MHC supplied"
        )
        assert torch.allclose(out["primary_log_var"][0], out["primary_log_var"][1], atol=1e-6), (
            f"{row_no_mhc.endpoint} primary_log_var changed when optional MHC supplied"
        )
        if expected_route == "q1":
            assert torch.allclose(out["primary_mu"], out["q1_mu"], atol=1e-6)
            assert torch.allclose(out["primary_log_var"], out["q1_log_var"], atol=1e-6)
            assert not torch.allclose(out["primary_mu"][1], out["row_obs_mu"][1], atol=1e-4)
        elif expected_route == "bulk":
            exp_mu = out["q1_mu"] + out["ms_det_mu"]
            exp_lv = 0.5 * (out["q1_log_var"] + out["ms_det_log_var"])
            assert torch.allclose(out["primary_mu"], exp_mu, atol=1e-6)
            assert torch.allclose(out["primary_log_var"], exp_lv, atol=1e-6)
        elif expected_route == "ms_det":
            assert torch.allclose(out["primary_mu"], out["ms_det_mu"], atol=1e-6)
            assert torch.allclose(out["primary_log_var"], out["ms_det_log_var"], atol=1e-6)

    # Verify loss path & exact zero binding/MHC gradient on tap_ic50 with optional MHC
    torch.manual_seed(71)
    m_a = PrestoV8(_tiny_cfg())
    m_b = PrestoV8(_tiny_cfg())
    m_b.load_state_dict(m_a.state_dict())
    opt_a = torch.optim.SGD(m_a.parameters(), lr=1e-2)
    opt_b = torch.optim.SGD(m_b.parameters(), lr=1e-2)

    tap_no = Observation(
        "t1",
        "dummy",
        "tap_ic50",
        peptide="ACDEFGHIK",
        value=50.0,
        unit="nM",
        context=Context(enzyme="tap"),
    )
    tap_mhc = replace(tap_no, mhc=(dummy,))
    met_a = train_step_v8(m_a, opt_a, [tap_no], coreceptor_swap_weight=0.0, tcr_infonce_weight=0.0)
    met_b = train_step_v8(m_b, opt_b, [tap_mhc], coreceptor_swap_weight=0.0, tcr_infonce_weight=0.0)
    assert met_a["loss_processing"] == pytest.approx(met_b["loss_processing"], abs=1e-6)
    assert met_b["grad_binding"] == 0.0
    assert met_b["grad_presentation"] == 0.0


def test_audit_265_invalid_endpoint_mhc_combinations_raise() -> None:
    """Allele-less endpoints forbid MHC, MHC endpoints require MHC, unknown endpoints fail."""
    torch.manual_seed(71)
    model = PrestoV8(_tiny_cfg()).eval()
    dummy = _dummy_mhc()

    # Allele-less endpoints with MHC must fail clearly
    for ep in ("elution_processing_observation", "untyped_mhc_ms_observation"):
        bad = Observation(
            "bad",
            "dummy",
            ep,
            peptide="ACDEFGHIK",
            mhc=(dummy,),
            value=1.0,
            unit="binary",
            provenance={"processing_mhc_class": "I"},
        )
        with pytest.raises(ValueError, match="forbids MHC grooves"):
            bad.validate()
        with pytest.raises(ValueError, match="forbids MHC grooves"):
            model.forward_batch([bad], receptors=())

    # MHC-requiring endpoints without MHC must fail clearly
    for ep in ("ic50", "elution_observation", "elution_quantity:intensity", "tcell_response"):
        bad = Observation("bad", "dummy", ep, peptide="ACDEFGHIK", mhc=())
        with pytest.raises(ValueError, match="requires resolved MHC grooves"):
            model.forward_batch([bad], receptors=())

    # Unknown endpoint must fail clearly (both with and without MHC)
    for mhc_val in ((), (dummy,)):
        bad = Observation("bad", "dummy", "not_a_real_endpoint", peptide="ACDEFGHIK", mhc=mhc_val)
        with pytest.raises(ValueError, match="unsupported endpoint"):
            model.forward_batch([bad], receptors=())


# ---------------------------------------------------------------------------
# #266: predict_panel eval contract and per-submodule mode preservation
# ---------------------------------------------------------------------------


def test_audit_266_predict_panel_eval_contract_and_mode_restoration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """predict_panel runs deterministically in eval mode and restores exact per-module modes."""
    torch.manual_seed(71)
    model = PrestoV8(_tiny_cfg(dropout=0.5))
    row = _elution_intensity_row("dda", 2)

    # Reference pure-eval prediction
    model.eval()
    with torch.inference_mode():
        ref_panel = model.predict_panel([row], receptors=())[0]
    assert all(not mod.training for mod in model.modules())

    # 1. Ordinary train() model: deterministic eval output matching pure-eval, modes stay True
    model.train()
    with torch.inference_mode():
        p_tr1 = model.predict_panel([row], receptors=())[0]
        p_tr2 = model.predict_panel([row], receptors=())[0]
    assert torch.allclose(
        p_tr1["presentation"]["elution_intensity_dda"][0],
        ref_panel["presentation"]["elution_intensity_dda"][0],
        atol=1e-6,
    )
    assert torch.allclose(
        p_tr1["presentation"]["elution_intensity_dda"][0],
        p_tr2["presentation"]["elution_intensity_dda"][0],
        atol=1e-6,
    )
    assert all(mod.training for mod in model.modules())

    # 2. Mixed mode (exact #266 repro): parent train, output_types eval -> preserved!
    model.train()
    model.output_types.eval()
    snap_mixed_1 = {name: mod.training for name, mod in model.named_modules()}
    assert model.training is True and model.output_types.training is False
    with torch.inference_mode():
        model.predict_panel([row], receptors=())
    assert {name: mod.training for name, mod in model.named_modules()} == snap_mixed_1

    # 3. Reverse mixed mode: parent eval, output_types train -> preserved!
    model.eval()
    model.output_types.train()
    snap_mixed_2 = {name: mod.training for name, mod in model.named_modules()}
    assert model.training is False and model.output_types.training is True
    with torch.inference_mode():
        model.predict_panel([row], receptors=())
    assert {name: mod.training for name, mod in model.named_modules()} == snap_mixed_2

    # 4. Exception safety: raising inside forward_batch still restores exact mixed modes!
    model.train()
    model.output_types.eval()
    snap_exc = {name: mod.training for name, mod in model.named_modules()}

    def _boom(*args, **kwargs):
        # Verify we actually entered eval mode before raising
        assert not model.training
        assert not model.output_types.training
        raise RuntimeError("injected panel failure")

    monkeypatch.setattr(model, "forward_batch", _boom)
    with pytest.raises(RuntimeError, match="injected panel failure"):
        model.predict_panel([row], receptors=())
    assert {name: mod.training for name, mod in model.named_modules()} == snap_exc


# ---------------------------------------------------------------------------
# #267: PrestoV8Ensemble order invariance and batch <-> panel parity
# ---------------------------------------------------------------------------


def _assert_nested_equal(a, b, *, path: str = "root", atol: float = 1e-5) -> None:
    if a is None or b is None:
        assert a is b, f"{path}: {a!r} != {b!r}"
        return
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor), f"{path}: tensor vs {type(b)}"
        assert a.shape == b.shape, f"{path}: shape {a.shape} != {b.shape}"
        assert torch.allclose(a.float(), b.float(), atol=atol), (
            f"{path}: max_diff={(a.float() - b.float()).abs().max().item()}"
        )
        return
    if isinstance(a, tuple):
        assert isinstance(b, tuple) and len(a) == len(b), f"{path}: tuple mismatch"
        for idx, (xa, xb) in enumerate(zip(a, b, strict=True)):
            _assert_nested_equal(xa, xb, path=f"{path}[{idx}]", atol=atol)
        return
    if isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), f"{path}: list length mismatch"
        for idx, (xa, xb) in enumerate(zip(a, b, strict=True)):
            _assert_nested_equal(xa, xb, path=f"{path}[{idx}]", atol=atol)
        return
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a.keys()) == set(b.keys()), (
            f"{path}: keys {set(a.keys())} != {set(b.keys())}"
        )
        for k in a:
            _assert_nested_equal(a[k], b[k], path=f"{path}.{k}", atol=atol)
        return
    if isinstance(a, float):
        assert isinstance(b, float) and a == pytest.approx(b, abs=atol), f"{path}: {a} != {b}"
        return
    assert a == b, f"{path}: {a!r} != {b!r}"


@pytest.mark.parametrize("q0_arch", ["sliding_softpocket", "sliding_softpocket_fixed"])
def test_audit_267_ensemble_order_invariance_and_batch_panel_parity(q0_arch: str) -> None:
    """Ensemble forward_batch and predict_panel are order-invariant and mutually consistent."""
    cfg = _tiny_cfg(q0_arch=q0_arch, n_q0_layers=1, n_core_candidates=4)
    members = []
    for seed in (71, 17, 93):
        torch.manual_seed(seed)
        members.append(PrestoV8(cfg).eval())

    m1 = _dummy_mhc("A")
    m2 = _dummy_mhc_alt()
    rows = [
        _elution_intensity_row("dda", 2),
        Observation(
            observation_id="elut_15mer",
            source="unit",
            endpoint="elution_observation",
            peptide="AAAPKYVKQNTLKLA",
            mhc=(m1,),
            value=1.0,
            unit="binary",
            context=Context(delivery="endogenous", source_n="GGG", source_c="KKK"),
        ),
        Observation(
            observation_id="poly_elut",
            source="unit",
            endpoint="elution_observation",
            peptide="NLVPMVATV",
            mhc=(m1, m2),
            value=1.0,
            unit="binary",
            context=Context(delivery="endogenous"),
        ),
        Observation(
            observation_id="bulk_row",
            source="unit",
            endpoint="bulk_observation",
            peptide="GILGFVFTL",
            mhc=(),
            value=1.0,
            unit="binary",
            context=Context(enzyme="trypsin"),
        ),
    ]

    # 2-member reversal (exact #267 repro) AND 3-member cyclic permutation
    ens_ab = PrestoV8Ensemble([members[0], members[1]])
    ens_ba = PrestoV8Ensemble([members[1], members[0]])
    ens_123 = PrestoV8Ensemble([members[0], members[1], members[2]])
    ens_312 = PrestoV8Ensemble([members[2], members[0], members[1]])

    for ea, eb in ((ens_ab, ens_ba), (ens_123, ens_312)):
        fb_a = ea.forward_batch(rows, receptors=("CD8", "CD4"))
        fb_b = eb.forward_batch(rows, receptors=("CD8", "CD4"))
        _assert_nested_equal(fb_a, fb_b, path="forward_batch", atol=1e-5)

        # Member-specific non-identifiable latents must be omitted from the ensemble contract
        for latent_k in (
            "z_proc_ctx",
            "z_proc_n_ctx",
            "z_proc_c_ctx",
            "z_ctx",
            "z_ms",
            "e_ms_mod",
            "e_ms_charge",
            "enc_pooled",
            "enc_states",
            "z_mhc_u",
            "z_mhc_q5_u",
            "z_pres_c",
            "row_cr_vecs",
            "mhc_latent",
            "processing_latent",
            "ms_latent",
        ):
            assert latent_k not in fb_a
        assert "z_bind" not in fb_a["q0"]

        # Panel predictions (including binding_register) must also be member-order invariant
        p_a = ea.predict_panel(rows, receptors=("CD8", "CD4"))
        p_b = eb.predict_panel(rows, receptors=("CD8", "CD4"))
        _assert_nested_equal(p_a, p_b, path="predict_panel", atol=1e-5)

        # Exact agreement between corresponding forward_batch and predict_panel moments + metadata
        for i, row in enumerate(rows):
            pi_panel = p_a[i]
            assert torch.allclose(
                fb_a["q1_mu"][i], pi_panel["processing"]["cleavage"][0], atol=1e-5
            )
            assert torch.allclose(
                fb_a["q1_log_var"][i], pi_panel["processing"]["cleavage"][1], atol=1e-5
            )
            assert torch.allclose(
                fb_a["q1_n_mu"][i], pi_panel["processing"]["cleavage_n_term"][0], atol=1e-5
            )
            assert torch.allclose(
                fb_a["q1_n_log_var"][i], pi_panel["processing"]["cleavage_n_term"][1], atol=1e-5
            )
            assert torch.allclose(
                fb_a["q1_c_mu"][i], pi_panel["processing"]["cleavage_c_term"][0], atol=1e-5
            )
            assert torch.allclose(
                fb_a["q1_c_log_var"][i], pi_panel["processing"]["cleavage_c_term"][1], atol=1e-5
            )
            assert torch.allclose(
                fb_a["ms_det_mu"][i], pi_panel["ms"]["peptide_detectability"][0], atol=1e-5
            )
            assert torch.allclose(
                fb_a["ms_det_log_var"][i], pi_panel["ms"]["peptide_detectability"][1], atol=1e-5
            )

            bc_q0 = fb_a["row_best_q0"][i]
            if bc_q0 < 0:
                assert pi_panel["binding"] is None
                assert pi_panel["binding_register"] is None
                continue

            pair_idx = fb_a["cand_pair_ids"][bc_q0]
            assert torch.allclose(
                fb_a["row_pres_mu"][i],
                pi_panel["presentation"]["surface_presentation"][0],
                atol=1e-5,
            )
            assert torch.allclose(
                fb_a["row_pres_log_var"][i],
                pi_panel["presentation"]["surface_presentation"][1],
                atol=1e-5,
            )
            assert torch.allclose(
                fb_a["row_obs_mu"][i],
                pi_panel["presentation"]["apc_ms_observation"][0],
                atol=1e-5,
            )
            assert torch.allclose(
                fb_a["row_obs_log_var"][i],
                pi_panel["presentation"]["apc_ms_observation"][1],
                atol=1e-5,
            )
            if len(row.mhc) == 1:
                assert torch.allclose(
                    fb_a["q0"]["log10_kd"][pair_idx],
                    pi_panel["binding"]["canonical_kd"][0],
                    atol=1e-5,
                )
                assert torch.allclose(
                    fb_a["q0"]["log10_kd_logvar"][pair_idx],
                    pi_panel["binding"]["canonical_kd"][1],
                    atol=1e-5,
                )
                if row.endpoint == "elution_quantity:intensity":
                    assert torch.allclose(
                        fb_a["primary_mu"][i],
                        pi_panel["presentation"]["elution_intensity_dda"][0],
                        atol=1e-5,
                    )
                    assert torch.allclose(
                        fb_a["primary_log_var"][i],
                        pi_panel["presentation"]["elution_intensity_dda"][1],
                        atol=1e-5,
                    )
                if pi_panel["groove_geometry"] is not None:
                    for gk, gv in pi_panel["groove_geometry"].items():
                        assert torch.allclose(fb_a["q0"]["geom"][gk][pair_idx], gv, atol=1e-5)

            # Decoded binding_register from forward_batch["q0"] matches predict_panel exactly
            decoded_from_fb = decode_binding_register(row.peptide, fb_a["q0"], pair_idx)
            _assert_nested_equal(
                decoded_from_fb, pi_panel["binding_register"], path=f"reg[{i}]", atol=1e-5
            )


@pytest.mark.parametrize("mode", ["logmeanexp", "logsumexp", "noisy_or"])
def test_ensemble_allele_panel_matches_aggregate_candidates(mode: str) -> None:
    torch.manual_seed(101)
    cfg = _tiny_cfg(q0_arch="sliding_softpocket", bag_agg_mode=mode)
    members = [PrestoV8(cfg).eval() for _ in range(2)]
    row = _elution_intensity_row("dda", 2)
    # A repeated pair in a later bag must use its own presentation and the shared affinity.
    rows = [row, replace(row, observation_id="two", mhc=(_dummy_mhc_alt(), row.mhc[0]))]
    ensemble = PrestoV8Ensemble(members)
    batch = ensemble.forward_batch(rows, receptors=())
    panel = ensemble.predict_panel(rows, receptors=())[1]
    info = panel["deconvolution"]
    assert info["n_alleles"] == 2 and info["bag_agg_mode"] == mode
    first, stop = batch["row_cand_spans"][1]
    scores = batch["c_pres_mu"][first:stop]
    if mode == "noisy_or":
        mass = torch.nn.functional.softplus(scores)
        probs = mass / mass.sum()
    else:
        probs = scores.softmax(0)
    assert info["best_presentation_allele_index"] == int(scores.argmax(dim=0))
    assert info["best_binding_allele_index"] == batch["row_best_q0"][1] - first
    torch.testing.assert_close(info["responsibility_entropy"], -(probs * probs.log()).sum())
    for local, entry in enumerate(panel["alleles"]):
        cand = first + local
        pair = batch["cand_pair_ids"][cand]
        assert entry["allele_index"] == local
        torch.testing.assert_close(entry["presentation_responsibility"], probs[local])
        torch.testing.assert_close(entry["surface_presentation_logit"], scores[local])
        torch.testing.assert_close(entry["ms_observation_logit"], batch["c_obs_mu"][cand])
        for j, name in enumerate(("log10_kd", "log10_kd_logvar")):
            torch.testing.assert_close(entry["canonical_log10_kd"][j], batch["q0"][name][pair])
        assert entry["binding_register"] == decode_binding_register(row.peptide, batch["q0"], pair)
    chosen = panel["alleles"][info["best_binding_allele_index"]]
    torch.testing.assert_close(panel["binding"]["canonical_kd"], chosen["canonical_log10_kd"])
    assert chosen["binding_register"] == panel["binding_register"]


# ---------------------------------------------------------------------------
# #268: Dataset/study/calibration-scoped APC relative centering
# ---------------------------------------------------------------------------


def test_audit_268_apc_contrast_dataset_and_mode_scoping() -> None:
    """Colliding local plex IDs across datasets/studies/modes are never centered together."""

    def _run(
        datasets: tuple[str, ...],
        plexes: tuple[str, ...],
        *,
        cal_modes: tuple[str, ...] | None = None,
        studies: tuple[str, ...] | None = None,
        targets: tuple[float, ...] = (2.0, 2.0),
    ) -> float:
        n = len(datasets)
        modes = cal_modes or ("dia_lfq_relative",) * n
        sts = studies or ("",) * n
        rows = [
            Observation(
                str(i),
                datasets[i],
                "elution_observation",
                peptide="AAAAAAA",
                provenance={"study_id": sts[i]} if sts[i] else {},
            )
            for i in range(n)
        ]
        data = {
            k: torch.zeros(2 * n)
            for k in ("row_pres_mu", "row_pres_log_var", "q1_mu", "q1_log_var")
        }
        meta = [
            dict(
                dataset_id=datasets[i],
                study_id=sts[i],
                plex_id=plexes[i],
                calibration_mode=modes[i],
                target_log2_fc=targets[i],
                weight=1.0,
            )
            for i in range(n)
        ]
        loss, _ = _score_apc_contrast_from_batch(data, rows, meta)
        assert loss is not None
        return float(loss.item())

    # Exact #268 repro: distinct datasets sharing plex_id="1" must match distinct names ["a1", "b1"]
    l_colliding = _run(("ds0", "ds1"), ("1", "1"))
    l_distinct = _run(("ds0", "ds1"), ("a1", "b1"))
    assert l_colliding == pytest.approx(l_distinct, abs=1e-6)
    assert l_colliding == pytest.approx(1.375, abs=1e-6)

    # Independent renaming of ds1's local plex cannot affect ds0's centered group
    l_grp_a = _run(("ds0", "ds0", "ds1"), ("1", "1", "1"), targets=(2.0, 2.0, -3.0))
    l_grp_b = _run(("ds0", "ds0", "ds1"), ("p_alpha", "p_alpha", "1"), targets=(2.0, 2.0, -3.0))
    assert l_grp_a == pytest.approx(l_grp_b, abs=1e-6)

    # Different studies or calibration_modes with same dataset+plex are NOT centered together
    l_diff_study = _run(("ds0", "ds0"), ("1", "1"), studies=("st_a", "st_b"))
    assert l_diff_study == pytest.approx(1.375, abs=1e-6)
    l_diff_cal = _run(("ds0", "ds0"), ("1", "1"), cal_modes=("lfq_relative", "dia_lfq_relative"))
    assert l_diff_cal == pytest.approx(1.375, abs=1e-6)

    # Same (dataset, study, calibration_mode, plex_id) DOES center together (targets 2, 2 -> 0, 0)
    l_same_group = _run(("ds0", "ds0"), ("1", "1"), studies=("st_a", "st_a"))
    assert l_same_group == pytest.approx(0.5, abs=1e-6)

    # APCPerturbationContrastIndex also scopes quant_buckets by dataset/study/calibration_mode
    idx_rows = [
        Observation(
            observation_id=f"c{i}",
            source=f"ds{i}",
            endpoint="elution_observation",
            peptide="NLVPMVATV",
            mhc=(_dummy_mhc(),),
            value=1.0,
            unit="binary",
            split="train",
            provenance={
                QUANT_CONTRAST_KEY: {
                    "dataset_id": f"ds{i}",
                    "plex_id": "1",
                    "calibration_mode": "dia_lfq_relative",
                    "target_log2_fc": 2.0,
                }
            },
        )
        for i in range(2)
    ]
    pool = APCContrastPool(
        idx_rows, SimpleNamespace(mhc_classes=("I", "II"), interventions=(), cytokines=())
    )
    assert len(pool.quant_buckets) == 2


# ---------------------------------------------------------------------------
# #269: Zero-weight exclusion, zero gradient, and fractional weight policy
# ---------------------------------------------------------------------------


def test_audit_269_apc_contrast_zero_weight_exclusion_and_fractional_policy() -> None:
    """Zero-weight rows have zero effect on stats/counts/loss and exact zero gradient."""

    def _build(
        weights: tuple[float, ...],
        targets: tuple[float, ...],
        preds: tuple[float, ...] | None = None,
    ):
        n = len(weights)
        rows = [
            Observation(str(i), "same", "elution_observation", peptide="AAAAAAA") for i in range(n)
        ]
        # Make row_pres_mu / q1_mu leaf tensors with requires_grad=True to inspect per-row grads
        q1_mu = torch.zeros(2 * n, requires_grad=True)
        if preds is not None:
            with torch.no_grad():
                for i, p in enumerate(preds):
                    q1_mu[i] = p * torch.log(torch.tensor(2.0))
        q1_lv = torch.zeros(2 * n, requires_grad=True)
        pres_mu = torch.zeros(2 * n, requires_grad=True)
        pres_lv = torch.zeros(2 * n, requires_grad=True)
        data = {
            "row_pres_mu": pres_mu,
            "row_pres_log_var": pres_lv,
            "q1_mu": q1_mu,
            "q1_log_var": q1_lv,
        }
        meta = [
            dict(
                dataset_id="same",
                plex_id="1",
                calibration_mode="dia_lfq_relative",
                target_log2_fc=targets[i],
                weight=weights[i],
            )
            for i in range(n)
        ]
        return data, rows, meta

    # 1. Exact #269 repro: editing a zero-weight row's target or prediction cannot change loss
    d1, r1, m1 = _build((1.0, 0.0), (2.0, 2.0), (0.0, 0.0))
    d2, r2, m2 = _build((1.0, 0.0), (2.0, -2.0), (0.0, 5.0))
    d_only, r_only, m_only = _build((1.0,), (2.0,), (0.0,))
    l1, met1 = _score_apc_contrast_from_batch(d1, r1, m1)
    l2, met2 = _score_apc_contrast_from_batch(d2, r2, m2)
    l_only, met_only = _score_apc_contrast_from_batch(d_only, r_only, m_only)
    assert l1 is not None and l2 is not None and l_only is not None
    assert float(l1.item()) == pytest.approx(float(l2.item()), abs=1e-6)
    assert float(l1.item()) == pytest.approx(float(l_only.item()), abs=1e-6)
    assert met1["apc_contrast_pairs"] == 1.0
    assert met2["apc_contrast_pairs"] == 1.0
    assert met_only["apc_contrast_pairs"] == 1.0

    # 2. Exact zero gradient w.r.t. zero-weight row predictions in BOTH 1-active and 2-active groups
    d_two, r_two, m_two = _build((1.0, 1.0), (2.0, -1.0), (0.3, -0.4))
    d_two_plus_zero, r_tpz, m_tpz = _build((1.0, 1.0, 0.0), (2.0, -1.0, 5.0), (0.3, -0.4, 9.0))
    l_two, met_two = _score_apc_contrast_from_batch(d_two, r_two, m_two)
    l_tpz, met_tpz = _score_apc_contrast_from_batch(d_two_plus_zero, r_tpz, m_tpz)
    assert l_two is not None and l_tpz is not None
    assert float(l_two.item()) == pytest.approx(float(l_tpz.item()), abs=1e-6)
    assert met_tpz["apc_contrast_pairs"] == met_two["apc_contrast_pairs"] == 2.0

    l_tpz.backward()
    q1_grad = d_two_plus_zero["q1_mu"].grad
    q1_lv_grad = d_two_plus_zero["q1_log_var"].grad
    assert q1_grad is not None and q1_lv_grad is not None
    # Active indices 0, 1 (pert) and 3, 4 (ctrl) have non-zero grad; ignored idx 2 and 5 are 0.0!
    assert float(q1_grad[0].abs()) > 0.0
    assert float(q1_grad[1].abs()) > 0.0
    assert float(q1_grad[2].abs()) == 0.0
    assert float(q1_grad[5].abs()) == 0.0
    assert float(q1_lv_grad[2].abs()) == 0.0
    assert float(q1_lv_grad[5].abs()) == 0.0

    # Also verify exact zero gradient on row_pres_mu / row_pres_log_var when rows carry MHC
    dummy_mhc = _dummy_mhc()
    rows_mhc = [
        Observation(str(i), "same", "elution_observation", peptide="AAAAAAA", mhc=(dummy_mhc,))
        for i in range(3)
    ]
    pres_mu_m = torch.tensor([0.2, -0.3, 4.0, 0.0, 0.0, 0.0], requires_grad=True)
    pres_lv_m = torch.zeros(6, requires_grad=True)
    data_mhc = {
        "row_pres_mu": pres_mu_m,
        "row_pres_log_var": pres_lv_m,
        "q1_mu": torch.zeros(6),
        "q1_log_var": torch.zeros(6),
    }
    meta_mhc = [
        dict(
            dataset_id="same",
            plex_id="1",
            calibration_mode="dia_lfq_relative",
            target_log2_fc=t,
            weight=w,
        )
        for t, w in ((2.0, 1.0), (-1.0, 1.0), (5.0, 0.0))
    ]
    l_mhc, _ = _score_apc_contrast_from_batch(data_mhc, rows_mhc, meta_mhc)
    assert l_mhc is not None
    l_mhc.backward()
    assert pres_mu_m.grad is not None and pres_lv_m.grad is not None
    assert float(pres_mu_m.grad[0].abs()) > 0.0
    assert float(pres_mu_m.grad[1].abs()) > 0.0
    assert float(pres_mu_m.grad[2].abs()) == 0.0
    assert float(pres_mu_m.grad[5].abs()) == 0.0
    assert float(pres_lv_m.grad[2].abs()) == 0.0
    assert float(pres_lv_m.grad[5].abs()) == 0.0

    # 3. All-zero-weight batch returns (None, {}) cleanly
    d_zero, r_zero, m_zero = _build((0.0, 0.0), (2.0, -2.0))
    l_zero, met_zero = _score_apc_contrast_from_batch(d_zero, r_zero, m_zero)
    assert l_zero is None and met_zero == {}

    # 4. Explicit fractional-weight policy: scale invariance & smooth continuity as w -> 0+
    df1, rf1, mf1 = _build((1.0, 0.25), (2.0, -2.0), (0.5, -0.5))
    df2, rf2, mf2 = _build((4.0, 1.0), (2.0, -2.0), (0.5, -0.5))
    lf1, _ = _score_apc_contrast_from_batch(df1, rf1, mf1)
    lf2, _ = _score_apc_contrast_from_batch(df2, rf2, mf2)
    assert lf1 is not None and lf2 is not None
    assert float(lf1.item()) == pytest.approx(float(lf2.item()), abs=1e-6)

    # Smoothness: as w1 -> 0+, weighted-mean centered loss converges to single-row weighted loss
    # (note: with 2 active rows of target (2, -2) and pred (0, 0), weighted mean -> 2.0, so row 0
    # centered target approaches 0 while row 1 has weight 1e-6; verify smooth finite transition)
    d_eps, r_eps, m_eps = _build((1.0, 1e-6), (2.0, -2.0), (0.0, 0.0))
    d_eps2, r_eps2, m_eps2 = _build((1.0, 1e-7), (2.0, -2.0), (0.0, 0.0))
    le1, _ = _score_apc_contrast_from_batch(d_eps, r_eps, m_eps)
    le2, _ = _score_apc_contrast_from_batch(d_eps2, r_eps2, m_eps2)
    assert le1 is not None and le2 is not None
    assert abs(float(le1.item()) - float(le2.item())) < 1e-4

    # 5. Also verify apc_contrast_loss in training/apc_contrasts.py excludes zero-weight entries
    dummy_row = Observation("r", "same", "elution_observation", peptide="AAAAAAA")

    def _run_apc_loss(w_zero_fc: float):
        vals = torch.tensor([0.5, 0.0, -0.5, 0.0, 3.0, 0.0], requires_grad=True)

        def _fake_model(batch):
            return [SimpleNamespace(value=vals[i]) for i in range(len(batch))]

        q_draws = [
            (
                dummy_row,
                dummy_row,
                2.0,
                "1",
                {
                    "dataset_id": "same",
                    "calibration_mode": "dia_lfq_relative",
                    "weight": 1.0,
                },
            ),
            (
                dummy_row,
                dummy_row,
                -1.0,
                "1",
                {
                    "dataset_id": "same",
                    "calibration_mode": "dia_lfq_relative",
                    "weight": 1.0,
                },
            ),
            (
                dummy_row,
                dummy_row,
                w_zero_fc,
                "1",
                {
                    "dataset_id": "same",
                    "calibration_mode": "dia_lfq_relative",
                    "weight": 0.0,
                },
            ),
        ]
        loss, _ = apc_contrast_loss(
            _fake_model,
            (),
            (),
            quant_draws=q_draws,
            quant_weight=1.0,
            quant_rank_weight=0.5,
        )
        assert loss is not None
        loss.backward()
        assert vals.grad is not None
        return float(loss.item()), vals.grad.detach().clone()

    la, ga = _run_apc_loss(2.0)
    lb, gb = _run_apc_loss(-4.0)
    assert la == pytest.approx(lb, abs=1e-6)
    assert float(ga[4].abs()) == 0.0 and float(ga[5].abs()) == 0.0
    assert float(gb[4].abs()) == 0.0 and float(gb[5].abs()) == 0.0


# ---------------------------------------------------------------------------
# #270 (models/presto_v8.py portion): retired args and dead private wrappers
# ---------------------------------------------------------------------------


def test_audit_270_retired_permutation_args_and_private_wrappers_removed() -> None:
    """Retired permutation kwargs and unreferenced private wrappers are removed from presto_v8."""
    assert not hasattr(v8_mod, "_align_groove_mode_arrays")
    assert not hasattr(v8_mod, "_compute_groove_slot_entropy")
    assert hasattr(v8_mod, "_compute_groove_slot_entropy_split")

    sig = inspect.signature(_DirectPocketBilinearModule.forward)
    for retired in ("al_perm", "al_inv_perm", "al_counts"):
        assert retired not in sig.parameters

    # Direct bilinear forward/backward path still executes cleanly without retired args
    torch.manual_seed(71)
    model = PrestoV8(
        _tiny_cfg(
            q0_arch="sliding_softpocket",
            groove_grid_mode="binding_groove",
            direct_pocket_bilinear=True,
        )
    )
    row = Observation(
        observation_id="db_row",
        source="unit",
        endpoint="ic50",
        peptide="NLVPMVATV",
        mhc=(_dummy_mhc(),),
        value=50.0,
        unit="nM",
        qualifier="=",
    )
    out = model.forward_batch([row], receptors=())
    assert torch.isfinite(out["primary_mu"]).all()
    out["primary_mu"].sum().backward()
    assert model.q0_sliding_head is not None
    assert model.q0_sliding_head.direct_bilinear is not None
    assert model.q0_sliding_head.direct_bilinear.slot_w.grad is not None
