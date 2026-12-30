"""Unit tests for the streamlined 100-slot GrooveSurfaceTransformer Presto V9 variant (#223)."""

from __future__ import annotations

from dataclasses import asdict, replace

import pytest
import torch

from presto.data.ectodomain import resolve_mhc
from presto.data.modular import Context, Observation
from presto.models.presto_v8 import (
    PrestoV8,
    PrestoV8Config,
    initialize_v8_structural_priors,
)
from presto.training.allele_swap import AlleleSwapGroup
from presto.training.train_v8 import (
    build_v8_optimizer,
    compute_v8_allele_swap_loss,
    compute_v8_nested_consistency_loss,
    compute_v8_quant_allele_diff_loss,
    compute_v8_tcr_infonce_loss,
)
from presto.training.v6_release_gates import run_v6_mechanistic_audit


def _streamlined_cfg(*, d_model: int = 64, n_layers: int = 4, d_ff: int = 256) -> PrestoV8Config:
    return PrestoV8Config(
        d_model=d_model,
        n_layers=n_layers,
        n_heads=4,
        d_ff=d_ff,
        dropout=0.0,
        q0_arch="sliding_softpocket",
        groove_grid_mode="binding_groove",
        q5_tcr_kir_rim=True,
        direct_pocket_bilinear=True,
        direct_bilinear_rank=16,
        openness_gated_direct_bilinear=True,
        anchor_pinned_bulge=True,
        unified_register_priors=True,
        use_dual_processing=True,
        distinct_binding_assay_heads=True,
        topology_gated_aff_offset=True,
        dedicated_ms_encoder=True,
        detach_q5_upstream=True,
        physical_mz_im=True,
        register_free_energy_mode="occupancy_weighted_pocket_energy",
        use_streamlined_groove_surface=True,
        enable_identity_heads=False,
    )


def test_streamlined_groove_surface_saves_params_and_validates_config() -> None:
    cfg_str = _streamlined_cfg(d_model=128, n_layers=4, d_ff=512)
    cfg_std = replace(
        cfg_str,
        use_streamlined_groove_surface=False,
        enable_identity_heads=True,
    )
    m_std = PrestoV8(cfg_std)
    m_str = PrestoV8(cfg_str)

    n_std = sum(p.numel() for p in m_std.parameters())
    n_str = sum(p.numel() for p in m_str.parameters())
    assert n_str < n_std
    assert m_str.groove_surface_encoder is not None
    assert m_str.groove_surface_encoder.n_bind == 87
    assert m_str.groove_surface_encoder.n_rim == 13
    assert m_str.groove_surface_encoder.n_surface == 100
    assert m_str.groove_cross_sa is None
    assert m_str.q0_imgt_aa_emb is None
    assert m_str.q5_rim_encoder is not None
    assert m_str.q5_rim_encoder.use_surface_states_only is True
    assert m_str.q5_rim_encoder.rim_aa_emb is None

    with pytest.raises(ValueError, match="use_streamlined_groove_surface=True"):
        PrestoV8Config(
            q0_arch="sliding_softpocket_fixed",
            groove_grid_mode="resample",
            use_streamlined_groove_surface=True,
        )


def test_streamlined_contextual_cross_chain_attention_invariance_and_panel_parity() -> None:
    torch.manual_seed(19)
    model = PrestoV8(_streamlined_cfg()).eval()
    a02 = resolve_mhc("HLA-A*02:01")
    dr1 = resolve_mhc("HLA-DRB1*01:01")
    b07 = resolve_mhc("HLA-B*07:02")

    # 1. Contextual cross-chain attention: mutating groove1 MUST shift groove2 contextual states!
    assert model.groove_surface_encoder is not None
    with torch.no_grad():
        sf = model.groove_surface_encoder(
            [(a02.groove1, a02.groove2, True), (b07.groove1, a02.groove2, True)],
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
    h1_n = model.groove_surface_encoder.bind_half1_count
    g2_diff = float((sf["g_bind"][0, h1_n:] - sf["g_bind"][1, h1_n:]).abs().max().item())
    assert g2_diff > 1e-4, "Expected cross-chain contextual attention from HALF1 into HALF2!"

    # 2. Strict sequence-only class invariance & Gate 4 mechanistic audit
    mech = run_v6_mechanistic_audit(model, mhc_cls1=a02, mhc_cls2=dr1, chunk_size=16)
    assert mech["seqonly_class_invariance_pass"] is True
    assert mech["seqonly_class_invariance_max_diff"] < 1e-6

    # 3. forward_batch vs predict_panel parity & checkpoint strict round-trip
    rows = [
        Observation(
            observation_id="p0",
            source="test",
            endpoint="ic50",
            peptide="NLVPMVATV",
            mhc=(a02,),
            context=Context(delivery="endogenous"),
        ),
        Observation(
            observation_id="p1",
            source="test",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLAT",
            mhc=(dr1,),
            context=Context(delivery="endogenous"),
        ),
        Observation(
            observation_id="p2",
            source="test",
            endpoint="tcr_binding",
            peptide="NLVPMVATV",
            mhc=(a02,),
            tcr_a="CAVRGSNYQLIW",
            tcr_b="CASSLAPGATNEKLFF",
            context=Context(delivery="peptide", coreceptor="CD8"),
        ),
    ]
    with torch.no_grad():
        fb = model.forward_batch(rows, compute_receptors=True)
        panels = model.predict_panel(rows)
    assert torch.allclose(fb["primary_mu"][0], panels[0]["binding"]["ic50"][0], atol=1e-5)
    assert torch.allclose(
        fb["primary_mu"][1], panels[1]["presentation"]["apc_ms_observation"][0], atol=1e-5
    )
    assert torch.allclose(
        fb["primary_mu"][2], panels[2]["receptors"]["pmhc_tcr_binding"][0], atol=1e-5
    )

    reloaded = PrestoV8(PrestoV8Config(**asdict(model.config))).eval()
    reloaded.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        fb2 = reloaded.forward_batch(rows, compute_receptors=True)
    assert torch.allclose(fb["primary_mu"], fb2["primary_mu"], atol=1e-6)


def test_streamlined_priors_detach_isolation_aux_losses_and_optimizer() -> None:
    torch.manual_seed(23)
    model = PrestoV8(_streamlined_cfg()).train()
    a02 = resolve_mhc("HLA-A*02:01")
    b07 = resolve_mhc("HLA-B*07:02")
    dr1 = resolve_mhc("HLA-DRB1*01:01")
    dr4 = resolve_mhc("HLA-DRB1*04:01")

    # 1. Structural priors (BLOSUM + entropy + 5-param ridge) work cleanly
    receipt = initialize_v8_structural_priors(model, [a02, b07, dr1, dr4])
    assert receipt["blosum_applied"] is True
    assert receipt["groove_surface_slots"] == 100
    assert receipt["geom_ridge_applied"] is True
    assert receipt["init_kappa_c_cls1_mean"] > receipt["init_kappa_c_cls2_mean"]

    # 2. Strict detach_q5_upstream=True: ZERO recognition gradient leak into groove_surface_encoder!
    tcr_row = Observation(
        observation_id="tcr:0",
        source="vdjdb",
        endpoint="tcr_binding",
        peptide="NLVPMVATV",
        mhc=(a02,),
        tcr_a="CAVRGSNYQLIW",
        tcr_b="CASSLAPGATNEKLFF",
        value=1.0,
        context=Context(delivery="peptide", coreceptor="CD8"),
    )
    model.zero_grad(set_to_none=True)
    out = model.forward_batch([tcr_row], compute_receptors=False)
    out["primary_mu"].sum().backward()
    assert model.groove_surface_encoder is not None
    assert model.q5_rim_encoder is not None
    gs_grad = sum(
        float(p.grad.abs().sum().item())
        for p in model.groove_surface_encoder.parameters()
        if p.grad is not None
    )
    rim_grad = sum(
        float(p.grad.abs().sum().item())
        for p in model.q5_rim_encoder.parameters()
        if p.grad is not None
    )
    assert gs_grad == 0.0
    assert rim_grad > 0.0

    # 3. All binding & TCR auxiliary losses + Muon/AdamW step run cleanly with finite grads
    model.zero_grad(set_to_none=True)
    opt = build_v8_optimizer(
        model, optimizer_type="adamw", lr=3e-4, bilinear_lr_mult=2.5, fused_adamw=False
    )
    l_as, _ = compute_v8_allele_swap_loss(
        model,
        [
            AlleleSwapGroup(
                mhc=a02,
                positive_peptide="NLVPMVATV",
                negative_peptides=("GILGFVFTL",),
                mhc_class="I",
            )
        ],
    )
    o_short = Observation(
        observation_id="ns:s",
        source="ms",
        endpoint="elution_observation",
        peptide="PKYVKQNTLKLA",
        mhc=(dr1,),
        value=1.0,
        context=Context(delivery="endogenous"),
    )
    o_long = replace(o_short, observation_id="ns:l", peptide="AAPKYVKQNTLKLAT")
    l_ns, _ = compute_v8_nested_consistency_loss(model, [(o_short, o_long)])
    o_q1 = Observation(
        observation_id="q:1",
        source="iedb",
        endpoint="ic50",
        peptide="PKYVKQNTLKLAT",
        mhc=(dr1,),
        value=50.0,
        unit="nM",
        qualifier="=",
        context=Context(delivery="peptide"),
    )
    o_q2 = replace(o_q1, observation_id="q:2", mhc=(dr4,), value=5000.0)
    l_qad, _ = compute_v8_quant_allele_diff_loss(model, [(o_q1, o_q2)])
    tcr_row2 = replace(
        tcr_row,
        observation_id="tcr:1",
        peptide="GILGFVFTL",
        mhc=(b07,),
        tcr_a="CAASGYSTLTF",
        tcr_b="CASSIRSSYEQYF",
    )
    l_tcr, _ = compute_v8_tcr_infonce_loss(model, [tcr_row, tcr_row2])

    assert l_as is not None and l_ns is not None and l_qad is not None and l_tcr is not None
    tot = l_as + l_ns + l_qad + l_tcr
    assert torch.isfinite(tot)
    tot.backward()
    opt.step()
    assert any(
        p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
        for p in model.groove_surface_encoder.parameters()
    )
