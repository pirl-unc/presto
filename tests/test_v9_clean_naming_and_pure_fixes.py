"""Tests for V9 plain-English naming hygiene, EM Boltzmann register energy, and lean encoder."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from presto.data.modular import Context, MHCInput, Observation
from presto.inference.v9_unified import (
    CellState,
    PrestoV9Unified,
    Question,
    Sample,
    resolve_v9_endpoint,
)
from presto.models.imgt_groove import (
    align_groove_pan193_seqonly,
    align_mhc_groove_seqonly,
    mhc_groove_grid_specs,
    pan193_grid_specs,
)
from presto.models.presto_v8 import (
    PrestoV8,
    PrestoV8Config,
    initialize_v8_structural_priors,
)
from presto.training.allele_swap import AlleleSwapGroup
from presto.training.sota_scoreboard import compute_sota_scoreboard
from presto.training.train_v8 import (
    build_v8_optimizer,
    compute_v8_allele_swap_loss,
    compute_v8_enzyme_contrast_loss,
    compute_v8_mhc_pretrain_loss,
    compute_v8_nested_consistency_loss,
    compute_v8_tcr_infonce_loss,
    train_step_v8,
    v8_stage_grad_norms,
)

# Real HLA groove sequences (length >= 85) for IMGT alignment & ridge-init tests
_A0201_G1 = (
    "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
)
_A0201_G2 = (
    "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQRT"
)
_B0702_G1 = (
    "GSHSMRYFYTSVSRPGRGEPRFISVGYVDDTQFVRFDSDAASPREEPRAPWIEQEGPEYWDRNTQIYKAQAQTDRESLRNLRGYYNQSEA"
)
_B0702_G2 = (
    "GSHTLQSMYGCDVGPDGRLLRGHDQYAYDGKDYIALNEDLRSWTAADTAAQITQRKWEAAREAEQRRAYLEGECVEWLRRYLENGKDKLERA"
)
_DRB1_0101_G1 = (
    "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
)
_DRB1_0101_G2 = (
    "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQRR"
)
_DRB1_0401_G2 = (
    "GDTRPRFLEQVKHECHFFNGTERVRFLDRYFYHQEEYVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQKRAAVDTYCRHNYGVGESFTVQRR"
)

_TCR_A = "CAVRGGSYIPTF"
_TCR_B = "CASSIRSSYEQYF"
_TCR_A2 = "CAASDNQGGKLIF"
_TCR_B2 = "CASSLGETQYF"


def _mhc_a2() -> MHCInput:
    return MHCInput(
        mhc_class="I",
        groove1=_A0201_G1,
        groove2=_A0201_G2,
        grooves_on_same_chain=True,
        species1="Homo sapiens",
        species2="Homo sapiens",
    )


def _mhc_b7() -> MHCInput:
    return MHCInput(
        mhc_class="I",
        groove1=_B0702_G1,
        groove2=_B0702_G2,
        grooves_on_same_chain=True,
        species1="Homo sapiens",
        species2="Homo sapiens",
    )


def _mhc_dr1() -> MHCInput:
    return MHCInput(
        mhc_class="II",
        groove1=_DRB1_0101_G1,
        groove2=_DRB1_0101_G2,
        grooves_on_same_chain=False,
        species1="Homo sapiens",
        species2="Homo sapiens",
    )


def _mhc_dr4() -> MHCInput:
    return MHCInput(
        mhc_class="II",
        groove1=_DRB1_0101_G1,
        groove2=_DRB1_0401_G2,
        grooves_on_same_chain=False,
        species1="Homo sapiens",
        species2="Homo sapiens",
    )


def _base_v9_cfg(
    *,
    d_model: int = 64,
    n_layers: int = 4,
    n_heads: int = 4,
    d_ff: int = 256,
    groove_grid_mode: str = "binding_groove",
    q5_tcr_kir_rim: bool = True,
    coupled_boltzmann_kd: bool = True,
    boltzmann_em_energy: bool = False,
    use_lean_aligned_encoder: bool = False,
) -> PrestoV8Config:
    return PrestoV8Config(
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        dropout=0.0,
        q0_arch="sliding_softpocket",
        groove_grid_mode=groove_grid_mode,
        q5_tcr_kir_rim=q5_tcr_kir_rim,
        anchor_pinned_bulge=True,
        unified_register_priors=True,
        direct_pocket_bilinear=True,
        use_dual_processing=True,
        dedicated_ms_encoder=True,
        detach_q5_upstream=True,
        distinct_binding_assay_heads=True,
        physical_mz_im=True,
        topology_split_presentation=True,
        topology_gated_aff_offset=True,
        coupled_boltzmann_kd=coupled_boltzmann_kd,
        boltzmann_em_energy=boltzmann_em_energy,
        use_lean_aligned_encoder=use_lean_aligned_encoder,
        enable_identity_heads=True,
    )


def test_plain_english_naming_hygiene_and_backward_compatibility() -> None:
    # 1. IMGT groove helper aliases
    assert mhc_groove_grid_specs("binding_groove") == pan193_grid_specs("binding_groove")
    assert align_mhc_groove_seqonly(_A0201_G1, _A0201_G2) == align_groove_pan193_seqonly(
        _A0201_G1, _A0201_G2
    )

    # 2. Scoreboard plain-English Half-Life label + mean/min 6-metric keys
    sb = compute_sota_scoreboard(
        {
            "ppv_1to99_I_pres": 0.5550,
            "ppv_1to99_II_pres": 0.4333,
            "ic50_i": 0.7584,
            "ic50_ii": 0.62232,  # 80.0%
            "hl_clean74_rho": 0.34836,  # 120.0%
            "cd8_macro_auc": 0.6735,
        }
    )
    assert sb["metrics"]["hl_clean74_rho"]["label"] == "MHC-I Half-Life (within detector)"
    assert sb["mean_6_pct_sota"] == sb["matched_6metric_avg_pct"] == 100.0
    assert sb["min_6_pct_sota"] == 80.0

    # 3. Sample plain-English fields + conflict checking + V9 endpoint aliases
    a2 = _mhc_a2()
    s_plain = Sample(
        "s_plain",
        peptide="GILGFVFTL",
        mhc=(a2,),
        n_flank="AAAAA",
        c_flank="GGGGG",
        coreceptor="CD8",
        tcr_alpha=_TCR_A,
        tcr_beta=_TCR_B,
        cell_state=CellState(delivery="endogenous"),
    )
    assert s_plain.source_n == "AAAAA" and s_plain.n_flank == "AAAAA"
    assert s_plain.source_c == "GGGGG" and s_plain.c_flank == "GGGGG"
    assert s_plain.tcr_a == _TCR_A and s_plain.tcr_alpha == _TCR_A
    assert s_plain.tcr_b == _TCR_B and s_plain.tcr_beta == _TCR_B

    with pytest.raises(ValueError, match="Conflicting n_flank"):
        Sample("bad", peptide="GILGFVFTL", source_n="AAA", n_flank="BBB")
    with pytest.raises(ValueError, match="Conflicting tcr_alpha"):
        Sample("bad2", peptide="GILGFVFTL", tcr_a=_TCR_A, tcr_alpha=_TCR_A2)

    assert resolve_v9_endpoint("cleavage") == "processing_cleavage"
    assert resolve_v9_endpoint("transport") == "processing_transport"
    assert resolve_v9_endpoint("ms_elution") == "apc_ms_observation"
    assert resolve_v9_endpoint("tcr_response") == "individual_response"

    model = PrestoV8(_base_v9_cfg(boltzmann_em_energy=True)).eval()
    assert model.binding_head is model.q0_sliding_head
    assert model.tcr_kir_rim_encoder is model.q5_rim_encoder
    assert model.ms_encoder is model.ms_backbone
    assert model.protein_encoder is None

    v9 = PrestoV9Unified(model, checkpoint_id="naming_test")
    s_no_tcr = Sample("s_no_tcr", peptide="GILGFVFTL", mhc=(a2,), coreceptor="CD8")
    ans_missing = v9.answer(s_no_tcr, Question("tcr_response"))
    assert ans_missing.status == "missing_context" and ans_missing.endpoint == "tcr_response"

    for alias, legacy in (
        ("cleavage", "processing_cleavage"),
        ("transport", "processing_transport"),
        ("ms_elution", "apc_ms_observation"),
        ("tcr_response", "individual_response"),
    ):
        a_new = v9.answer(s_plain, Question(alias))
        a_old = v9.answer(s_plain, Question(legacy))
        assert a_new.status == "ok" and a_new.endpoint == alias
        assert a_new.value is not None and a_old.value is not None
        assert math.isclose(a_new.value, a_old.value, abs_tol=1e-6)
        assert a_new.log_variance == a_new.uncertainty_log_var

    # 4. PrestoV8 forward_batch & V8Prediction plain-English aliases
    obs = Observation(
        observation_id="o1",
        source="test",
        endpoint="elution_observation",
        peptide="GILGFVFTL",
        mhc=(a2,),
        tcr_a=_TCR_A,
        tcr_b=_TCR_B,
        context=Context(coreceptor="CD8"),
    )
    fb = model.forward_batch([obs], compute_receptors=True)
    assert fb["binding"] is fb["q0"]
    assert fb["processing_score"] is fb["q1_mu"]
    assert fb["presentation_score"] is fb["row_pres_mu"]
    assert fb["wildtype_loading_residual"] is fb["c_delta_wt"]
    assert fb["ms_elution_score"] is fb["row_obs_mu"]
    assert fb["mhc_latent"] is fb["z_mhc_u"]
    assert fb["mhc_recognition_latent"] is fb["z_mhc_q5_u"]
    assert fb["processing_latent"] is fb["z_proc_ctx"]
    assert fb["ms_latent"] is fb["z_ms"]

    pred = model([obs])[0]
    assert pred.binding is pred.q0_biophysics
    assert pred.processing is pred.q1_processing
    assert pred.presentation is pred.q3_presentation
    assert pred.mass_spec is pred.q4_ms
    assert pred.recognition is pred.q5_recognition


def test_boltzmann_em_energy_fixes_openness_cap_entropy_bias_and_beta_leak(
    tmp_path: Path,
) -> None:
    torch.manual_seed(7)
    cfg = _base_v9_cfg(boltzmann_em_energy=True)
    model = PrestoV8(cfg)
    catalog = [_mhc_a2(), _mhc_b7(), _mhc_dr1(), _mhc_dr4()]
    receipt = initialize_v8_structural_priors(model, catalog)
    assert receipt["blosum_applied"] and receipt["geom_ridge_applied"]

    obs_list = [
        Observation(
            observation_id="c1_10mer",
            source="test",
            endpoint="ic50",
            peptide="NLVPMVATVK",
            mhc=(_mhc_a2(),),
            value=1.5,
        ),
        Observation(
            observation_id="c2_15mer",
            source="test",
            endpoint="ic50",
            peptide="AAAPKYVKQNTLKLA",
            mhc=(_mhc_dr1(),),
            value=2.0,
        ),
    ]
    model.eval()
    fb = model.forward_batch(obs_list)
    geom = fb["binding"]["geom"]
    # 1. Uncapped openness: Class I closed (<0.08), Class II truly open (>0.90, not capped 0.818)
    open_c1 = float((0.5 * (geom["open_n_u"][0] + geom["open_c_u"][0])).detach().item())
    open_c2 = float((0.5 * (geom["open_n_u"][1] + geom["open_c_u"][1])).detach().item())
    assert open_c1 < 0.08, f"Expected closed Class I groove, got open_p={open_c1:.4f}"
    assert open_c2 > 0.90, f"Expected uncapped open Class II groove (>0.90), got {open_c2:.4f}"

    # 2. Exact zero gradient leak from boltzmann_fe into beta_p (groove_beta_mlp), while pocket
    #    chemistry (cand_energy_head & direct_bilinear) gets clean non-zero EM gradients!
    model.train()
    model.zero_grad(set_to_none=True)
    fb_tr = model.forward_batch(obs_list)
    bfe = fb_tr["binding"]["boltzmann_fe"]
    bfe.sum().backward()
    beta_grads = [
        p.grad.abs().max().item() for p in model.groove_beta_mlp.parameters() if p.grad is not None
    ]
    assert not beta_grads or max(beta_grads) == 0.0
    sl = model.q0_sliding_head
    assert sl is not None and sl.direct_bilinear is not None
    assert sl.cand_energy_head.weight.grad is not None
    assert sl.cand_energy_head.weight.grad.abs().max().item() > 0.0
    assert any(
        p.grad is not None and p.grad.abs().max().item() > 0.0
        for p in sl.direct_bilinear.parameters()
    )

    # 3. Zero -(1/beta)*H(w) decoy entropy bias: when all candidate pocket energies equal +2.5,
    #    EM boltzmann_fe MUST equal exactly +2.5 regardless of how many sliding registers exist!
    with torch.no_grad():
        sl.cand_energy_head.weight.zero_()
        sl.cand_energy_head.bias.fill_(2.5)
        for p in sl.direct_bilinear.parameters():
            p.zero_()
    model.eval()
    fb_flat = model.forward_batch(obs_list)
    bfe_flat = fb_flat["binding"]["boltzmann_fe"]
    assert torch.allclose(bfe_flat, torch.full_like(bfe_flat, 2.5), atol=1e-5)

    # 4. forward_batch <-> forward / predict_panel parity & checkpoint round-trip
    preds = model(obs_list)
    panels = model.predict_panel(obs_list)
    for i, (pr, pan) in enumerate(zip(preds, panels, strict=True)):
        fb_v = float(fb_flat["primary_mu"][i].detach().item())
        assert math.isclose(float(pr.primary_mu.detach().item()), fb_v, abs_tol=1e-5)
        assert math.isclose(float(pan["binding"]["ic50"][0].detach().item()), fb_v, abs_tol=1e-5)
    ckpt_p = tmp_path / "em_boltz.pt"
    torch.save(
        {
            "run_id": "em_boltz_unit",
            "model_config": cfg.__dict__,
            "model_state_dict": model.state_dict(),
        },
        ckpt_p,
    )
    loaded = PrestoV9Unified.from_checkpoint(ckpt_p)
    ans = loaded.answer(
        Sample("q1", peptide="AAAPKYVKQNTLKLA", mhc=(_mhc_dr1(),)), Question("ic50")
    )
    assert ans.status == "ok" and ans.value is not None
    assert math.isclose(ans.value, float(fb_flat["primary_mu"][1].item()), abs_tol=1e-5)


def test_lean_aligned_encoder_param_savings_and_full_training_loop(tmp_path: Path) -> None:
    # 1. Config validation rejects incompatible q0_arch or non-IMGT grid mode
    with pytest.raises(ValueError, match="use_lean_aligned_encoder=True requires"):
        PrestoV8Config(
            q0_arch="sliding_softpocket_fixed",
            groove_grid_mode="binding_groove",
            use_lean_aligned_encoder=True,
        )
    with pytest.raises(ValueError, match="use_lean_aligned_encoder=True requires"):
        PrestoV8Config(
            q0_arch="sliding_softpocket",
            groove_grid_mode="resample",
            use_lean_aligned_encoder=True,
        )

    # 2. Parameter reduction check at real M_5.3M scale (d=256, n_layers=4, d_ff=1024)
    full_m = PrestoV8(
        _base_v9_cfg(
            d_model=256,
            n_layers=4,
            n_heads=8,
            d_ff=1024,
            boltzmann_em_energy=True,
            use_lean_aligned_encoder=False,
        )
    )
    lean_m = PrestoV8(
        _base_v9_cfg(
            d_model=256,
            n_layers=4,
            n_heads=8,
            d_ff=1024,
            boltzmann_em_energy=True,
            use_lean_aligned_encoder=True,
        )
    )
    n_full = sum(p.numel() for p in full_m.parameters())
    n_lean = sum(p.numel() for p in lean_m.parameters())
    assert n_full - n_lean > 1_800_000, f"Expected >1.8M param reduction, got {n_full - n_lean:,}"
    assert lean_m.protein_encoder is lean_m.aux_protein_encoder
    assert lean_m.protein_encoder is not None

    # 3. Full small-d end-to-end training + aux losses + Muon-AdamW + parity + checkpoint round-trip
    torch.manual_seed(11)
    cfg = _base_v9_cfg(
        d_model=64,
        n_layers=4,
        n_heads=4,
        d_ff=256,
        groove_grid_mode="binding_groove",
        q5_tcr_kir_rim=True,
        boltzmann_em_energy=True,
        use_lean_aligned_encoder=True,
    )
    model = PrestoV8(cfg)
    catalog = [_mhc_a2(), _mhc_b7(), _mhc_dr1(), _mhc_dr4()]
    receipt = initialize_v8_structural_priors(model, catalog)
    assert receipt["blosum_applied"] and receipt["geom_ridge_applied"]

    a2, b7, dr1, dr4 = _mhc_a2(), _mhc_b7(), _mhc_dr1(), _mhc_dr4()
    rows = [
        Observation(
            observation_id="ic1",
            source="test",
            endpoint="ic50",
            peptide="GILGFVFTL",
            mhc=(a2,),
            value=25.0,
            unit="nM",
        ),
        Observation(
            observation_id="el1",
            source="test",
            endpoint="elution_observation",
            peptide="GILGFVFTL",
            mhc=(a2,),
            value=1.0,
            unit="binary",
            context=Context(source_n="AAAAA", source_c="GGGGG", delivery="endogenous"),
        ),
        Observation(
            observation_id="el2",
            source="test",
            endpoint="elution_observation",
            peptide="AAAPKYVKQNTLKLA",
            mhc=(dr1,),
            value=1.0,
            unit="binary",
            context=Context(delivery="endogenous"),
        ),
        Observation(
            observation_id="tc1",
            source="test",
            endpoint="tcr_binding",
            peptide="GILGFVFTL",
            mhc=(a2,),
            tcr_a=_TCR_A,
            tcr_b=_TCR_B,
            value=1.0,
            unit="binary",
            context=Context(coreceptor="CD8"),
        ),
        Observation(
            observation_id="tc2",
            source="test",
            endpoint="tcr_binding",
            peptide="AAAPKYVKQNTLKLA",
            mhc=(dr1,),
            tcr_a=_TCR_A2,
            tcr_b=_TCR_B2,
            value=1.0,
            unit="binary",
            context=Context(coreceptor="CD4"),
        ),
        Observation(
            observation_id="dig1",
            source="test",
            endpoint="digest_observation",
            peptide="GILGFVFTL",
            mhc=(),
            value=1.0,
            unit="binary",
            context=Context(source_n="AAAAA", source_c="GGGGG", enzyme="immunoproteasome"),
        ),
        Observation(
            observation_id="dig2",
            source="test",
            endpoint="digest_observation",
            peptide="NLVPMVATV",
            mhc=(),
            value=1.0,
            unit="binary",
            context=Context(source_n="KKKKK", source_c="DDDDD", enzyme="cathepsin_s"),
        ),
    ]

    # Verify ridge init holds through lean aux_protein_encoder
    model.eval()
    fb0 = model.forward_batch(rows[:3], compute_receptors=True)
    geom0 = fb0["binding"]["geom"]
    assert float((0.5 * (geom0["open_n_u"][0] + geom0["open_c_u"][0])).detach().item()) < 0.12
    assert float((0.5 * (geom0["open_n_u"][1] + geom0["open_c_u"][1])).detach().item()) > 0.84

    # Verify forward_batch <-> forward / predict_panel parity on lean encoder
    preds0 = model(rows[:5])
    panels0 = model.predict_panel(rows[:5])
    fb_all = model.forward_batch(rows[:5], compute_receptors=True)
    for i, (pr, pan) in enumerate(zip(preds0, panels0, strict=True)):
        fb_v = float(fb_all["primary_mu"][i].detach().item())
        assert math.isclose(float(pr.primary_mu.detach().item()), fb_v, abs_tol=1e-5)
        ep = rows[i].endpoint
        if ep == "ic50":
            pan_v = float(pan["binding"]["ic50"][0].detach().item())
        elif ep == "elution_observation":
            pan_v = float(pan["presentation"]["ms_elution"][0].detach().item())
        else:
            pan_v = float(pan["receptors"]["pmhc_tcr_binding"][0].detach().item())
        assert math.isclose(pan_v, fb_v, abs_tol=1e-5)

    # Verify all auxiliary losses + CompositeMuonAdamW training step run cleanly with finite grads
    model.train()
    opt = build_v8_optimizer(model, optimizer_type="muon_adamw", lr=3e-4, fused_adamw=False)
    opt.zero_grad(set_to_none=True)

    l_swap, _ = compute_v8_allele_swap_loss(
        model,
        [
            AlleleSwapGroup(
                mhc_class="I",
                mhc=a2,
                positive_peptide="GILGFVFTL",
                negative_peptides=("NLVPMVATV",),
            )
        ],
    )
    l_nest, _ = compute_v8_nested_consistency_loss(
        model,
        [
            (
                Observation("ns", "test", "elution_observation", "PKYVKQNTLKLA", (dr1,), value=1.0),
                Observation(
                    "nl", "test", "elution_observation", "AAAPKYVKQNTLKLAGGG", (dr1,), value=1.0
                ),
            )
        ],
    )
    l_tcr, _ = compute_v8_tcr_infonce_loss(model, [rows[3], rows[4]])
    l_enz, _ = compute_v8_enzyme_contrast_loss(model, [rows[5], rows[6]])
    l_mhc, _ = compute_v8_mhc_pretrain_loss(model, [a2, b7, dr1, dr4])
    for loss_t in (l_swap, l_nest, l_tcr, l_enz, l_mhc):
        assert loss_t is not None and torch.isfinite(loss_t)
    assert (
        l_swap is not None
        and l_nest is not None
        and l_tcr is not None
        and l_enz is not None
        and l_mhc is not None
    )
    (l_swap + l_nest + l_tcr + l_enz + l_mhc).backward()
    gnorms = v8_stage_grad_norms(model)
    assert gnorms["grad_encoder"] > 0.0 and gnorms["grad_binding"] > 0.0
    assert model.aux_protein_encoder is not None
    assert any(
        p.grad is not None and p.grad.abs().max().item() > 0.0
        for p in model.aux_protein_encoder.parameters()
    )
    assert model.q5_rim_encoder is not None
    assert any(
        p.grad is not None and p.grad.abs().max().item() > 0.0
        for p in model.q5_rim_encoder.parameters()
    )
    opt.step()

    # Full train_step_v8 with nested pairs + binder entropy + Muon-AdamW
    met = train_step_v8(
        model,
        opt,
        rows,
        binder_reg_entropy_weight=0.025,
        nested_sister_pairs=[
            (
                Observation(
                    "ns2", "test", "elution_observation", "PKYVKQNTLKLA", (dr1,), value=1.0
                ),
                Observation(
                    "nl2", "test", "elution_observation", "AAAPKYVKQNTLKLAGGG", (dr1,), value=1.0
                ),
            )
        ],
        nested_consistency_weight=0.15,
        tcr_infonce_weight=0.10,
        enzyme_contrast_weight=0.10,
    )
    assert math.isfinite(met["loss_total"])

    # Checkpoint round-trip via PrestoV9Unified
    model.eval()
    ckpt_p = tmp_path / "lean_v9.pt"
    torch.save(
        {
            "run_id": "lean_v9_unit",
            "model_config": cfg.__dict__,
            "model_state_dict": model.state_dict(),
        },
        ckpt_p,
    )
    v9 = PrestoV9Unified.from_checkpoint(ckpt_p)
    ans_c1 = v9.answer(Sample("q1", peptide="GILGFVFTL", mhc=(a2,)), Question("ic50"))
    ans_reg = v9.predict_register(Sample("q2", peptide="AAAPKYVKQNTLKLA", mhc=(dr1,)))
    assert ans_c1.status == "ok" and ans_c1.value is not None and math.isfinite(ans_c1.value)
    assert ans_reg.status == "ok" and ans_reg.metadata["core_len"] == 9


def test_shared_kv_cross_attn_exact_parity_and_fused_ema() -> None:
    from presto.models.presto_v8 import _PreLNCrossAttnBlock
    from presto.training.modular_controls import EMA

    torch.manual_seed(17)
    blk = _PreLNCrossAttnBlock(d_model=64, n_heads=4, d_ff=128, dropout=0.0).eval()
    g_grid = torch.randn(3, 21, 64)
    al_idx = torch.tensor([0, 2, 0, 1, 2, 0])
    q = torch.randn(6, 9, 64)
    q_mask = torch.zeros((6, 9), dtype=torch.bool)
    kv_mask = torch.zeros((6, 21), dtype=torch.bool)

    with torch.no_grad():
        ref = blk(q, g_grid.index_select(0, al_idx), q_mask, kv_mask)
        k_al, v_al = blk.precompute_kv(g_grid)
        parts: list[torch.Tensor] = []
        for i in range(6):
            ai = int(al_idx[i].item())
            h = blk.forward_xattn_shared_kv(q[i : i + 1], k_al[ai : ai + 1], v_al[ai : ai + 1])
            parts.append(blk.forward_sattn_ffn(h))
        fast = torch.cat(parts, dim=0)
    assert torch.allclose(ref, fast, atol=1e-5, rtol=1e-5)

    # Verify fused _foreach_lerp_ EMA matches manual scalar formula exactly
    lin = torch.nn.Linear(16, 8)
    ema = EMA(lin, decay=0.99)
    w0 = lin.weight.detach().clone()
    with torch.no_grad():
        lin.weight.add_(1.5)
    ema.update(lin)
    decay = min(0.99, 2.0 / 11.0)
    expected = w0 * decay + lin.weight.detach() * (1.0 - decay)
    assert torch.allclose(ema.shadow["weight"], expected, atol=1e-6)
