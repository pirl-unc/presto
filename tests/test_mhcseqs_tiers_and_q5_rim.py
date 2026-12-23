"""Tests for canonical mhcseqs tier nomenclature and partitioned Q5 TCR/KIR rim encoder."""

from __future__ import annotations

from dataclasses import asdict

import torch

from presto.data.modular import Context, MHCInput, Observation
from presto.data.tcell_assay import TCellTrack
from presto.models.imgt_groove import (
    CANONICAL_MHCSEQS_GRID_MODES,
    VALID_V8_IMGT_GRID_MODES,
    canonicalize_groove_grid_mode,
    pan193_grid_specs,
    tcr_kir_rim_grid_specs,
)
from presto.models.presto_v8 import (
    PrestoV8,
    PrestoV8Config,
    Q5RimEncoder,
    initialize_v8_structural_priors,
)
from presto.training.train_v8 import (
    build_v8_optimizer,
    compute_v8_tcr_infonce_loss,
    v8_stage_grad_norms,
)


def _sample_rows() -> list[Observation]:
    # HLA-A*02:01 (Bw6-like α79-83 GTLRG), HLA-B*57:01-like (Bw4 α79-83 RIALR), HLA-DRB1*04:01
    m_a02 = MHCInput(
        mhc_class="I",
        groove1="GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA",
        groove2="GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQ",
        grooves_on_same_chain=True,
    )
    m_b57 = MHCInput(
        mhc_class="I",
        groove1="GSHSMRYFYTAMSRPGRGEPRFIAVGYVDDTQFVRFDSDAASPRMAPRAPWIEQEGPEYWDGETRNMKASAQTYRENLRIALRYYNQSEA",
        groove2="GSHIIQVMYGCDVGPDGRLLRGHDQSAYDGKDYIALNEDLSSWTAADTAAQITQRKWEAARVAEQLRAYLEGLCVEWLRRYLENGKETLQ",
        grooves_on_same_chain=True,
    )
    m_dr4 = MHCInput(
        mhc_class="II",
        groove1="IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN",
        groove2="GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQRRV",
        grooves_on_same_chain=False,
    )
    tcr_a1 = "CAVSDLEPNSSASKIIFGSGTRLSIRPN"
    tcr_b1 = "CASSIRSSYEQYFGPGTRLTVT"
    tcr_a2 = "CAASDNARLMFGDGTQLVVKP"
    tcr_b2 = "CASSLGETQYFGPGTLLVLE"
    return [
        Observation(
            observation_id="bind_c1",
            source="test",
            endpoint="ic50",
            peptide="GILGFVFTL",
            mhc=(m_a02,),
            value=1.2,
        ),
        Observation(
            observation_id="elut_c2",
            source="test",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLAT",
            mhc=(m_dr4,),
            value=1.0,
        ),
        Observation(
            observation_id="nk_kir",
            source="test",
            endpoint="pmhc_quantity:nk_kir3dl1",
            peptide="KAFSPEVIPMF",
            mhc=(m_b57,),
            value=1.0,
        ),
        Observation(
            observation_id="nk_nkg2a",
            source="test",
            endpoint="pmhc_quantity:nk_nkg2a",
            peptide="GILGFVFTL",
            mhc=(m_a02,),
            value=0.0,
        ),
        Observation(
            observation_id="tc_mm",
            source="test",
            endpoint="tcell_response",
            peptide="GILGFVFTL",
            mhc=(m_a02,),
            value=1.0,
            context=Context(coreceptor="CD8", delivery="preformed_pmhc"),
            tcell_track=TCellTrack(
                family="pmhc_multimer", response="binding", method="multimer_tetramer"
            ),
        ),
        Observation(
            observation_id="tc_endog",
            source="test",
            endpoint="tcell_response",
            peptide="PKYVKQNTLKLAT",
            mhc=(m_dr4,),
            value=1.0,
            context=Context(coreceptor="CD4", delivery="endogenous"),
            tcell_track=TCellTrack(
                family="soluble_factor_release", response="ifng", method="elispot"
            ),
        ),
        Observation(
            observation_id="tcr_bind_1",
            source="test",
            endpoint="tcr_binding",
            peptide="GILGFVFTL",
            mhc=(m_a02,),
            tcr_a=tcr_a1,
            tcr_b=tcr_b1,
            value=1.0,
            context=Context(coreceptor="CD8", delivery="preformed_pmhc"),
        ),
        Observation(
            observation_id="tcr_resp_2",
            source="test",
            endpoint="tcr_response",
            peptide="KAFSPEVIPMF",
            mhc=(m_b57,),
            tcr_a=tcr_a2,
            tcr_b=tcr_b2,
            value=1.0,
            context=Context(coreceptor="CD8", delivery="endogenous"),
        ),
    ]


def _make_cfg(
    *,
    grid_mode: str = "binding_groove",
    q5_rim: bool = False,
    detach_q5: bool = True,
) -> PrestoV8Config:
    return PrestoV8Config(
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        dropout=0.0,
        q0_arch="sliding_softpocket",
        groove_grid_mode=grid_mode,
        q5_tcr_kir_rim=q5_rim,
        direct_pocket_bilinear=True,
        anchor_pinned_bulge=True,
        unified_register_priors=True,
        detach_q5_upstream=detach_q5,
        dedicated_ms_encoder=True,
    )


def test_canonical_mhcseqs_tier_nomenclature_and_partition() -> None:
    expected = (
        ("pocket", "imgt_pocket46", 46),
        ("groove_core", "imgt_core72", 72),
        ("binding_groove", "imgt_groove87", 87),
        ("groove_surface", "imgt_surface100", 100),
        ("groove", "imgt_full201", 201),
    )
    assert CANONICAL_MHCSEQS_GRID_MODES == tuple(c for c, _, _ in expected)
    prev_set: set[tuple[str, str]] = set()
    tier_sets: dict[str, set[tuple[str, str]]] = {}

    for canon, legacy, expected_n in expected:
        assert canon in VALID_V8_IMGT_GRID_MODES
        assert legacy in VALID_V8_IMGT_GRID_MODES
        assert canonicalize_groove_grid_mode(legacy) == canon
        assert canonicalize_groove_grid_mode(canon) == canon

        c_slots, c_idxs, _ = pan193_grid_specs(canon)
        l_slots, l_idxs, _ = pan193_grid_specs(legacy)
        assert c_slots == l_slots
        assert c_idxs == l_idxs
        assert len(c_slots) == expected_n
        s = set(c_slots)
        assert prev_set.issubset(s)
        prev_set = s
        tier_sets[canon] = s

    # Exact disjoint partition: groove_surface (100) == binding_groove (87) ⊔ tcr_kir_rim (13)
    rim_slots, rim_idxs, _ = tcr_kir_rim_grid_specs()
    assert len(rim_slots) == 13
    assert len(rim_idxs) == 13
    assert all(i >= 0 for i in rim_idxs)
    rim_set = set(rim_slots)
    assert rim_set.isdisjoint(tier_sets["binding_groove"])
    assert rim_set.isdisjoint(tier_sets["groove_core"])
    assert (tier_sets["binding_groove"] | rim_set) == tier_sets["groove_surface"]
    # Verify key biological Bw4 & TCR-clamp rim positions are present
    for key_slot in (("HALF1", "65"), ("HALF1", "79"), ("HALF1", "82"), ("HALF1", "83")):
        assert key_slot in rim_set


def test_q5_rim_zero_init_parity_and_causal_isolation() -> None:
    torch.manual_seed(17)
    rows = _sample_rows()
    m_base = PrestoV8(_make_cfg(grid_mode="binding_groove", q5_rim=False)).eval()
    m_rim = PrestoV8(_make_cfg(grid_mode="binding_groove", q5_rim=True)).eval()

    assert m_base.q5_rim_encoder is None
    assert isinstance(m_rim.q5_rim_encoder, Q5RimEncoder)
    assert len(m_rim.config.groove_grid_slots) == 87
    assert len(m_rim.config.q5_rim_slots) == 13

    # Load identical shared weights into m_rim -> exact step-0 parity across ALL endpoints!
    missing, unexpected = m_rim.load_state_dict(m_base.state_dict(), strict=False)
    assert not unexpected
    assert all(k.startswith("q5_rim_encoder.") for k in missing)

    with torch.no_grad():
        out_base = m_base.forward_batch(rows, compute_receptors=True)
        out_rim = m_rim.forward_batch(rows, compute_receptors=True)
        assert torch.allclose(out_base["primary_mu"], out_rim["primary_mu"], atol=1e-6)
        assert torch.allclose(out_base["primary_log_var"], out_rim["primary_log_var"], atol=1e-6)
        for rk in out_base["dock_unique"]:
            assert torch.allclose(
                out_base["dock_unique"][rk], out_rim["dock_unique"][rk], atol=1e-6
            )

    # Perturb Q5 rim output projections -> Q5 changes while Q0 & Q3 stay EXACTLY invariant!
    with torch.no_grad():
        torch.manual_seed(99)
        summary_out = m_rim.q5_rim_encoder.summary_mlp[-1]
        assert isinstance(summary_out, torch.nn.Linear)
        summary_out.weight.normal_(0.0, 0.25)
        m_rim.q5_rim_encoder.attn_out.weight.normal_(0.0, 0.25)

        out_after = m_rim.forward_batch(rows, compute_receptors=True)
        out_single_tcr_resp = m_rim.forward_batch([rows[7]], compute_receptors=False)
        panels = m_rim.predict_panel(rows)
        panels_base = m_base.predict_panel(rows)

    # Q0 binding (row 0) and Q3 elution (row 1) MUST have 0.0 perturbation from Q5 rim!
    assert torch.allclose(out_base["primary_mu"][:2], out_after["primary_mu"][:2], atol=1e-6)
    assert torch.allclose(out_base["q0"]["log10_kd"], out_after["q0"]["log10_kd"], atol=1e-6)
    assert torch.allclose(out_base["row_pres_mu"], out_after["row_pres_mu"], atol=1e-6)

    # Q5 endpoints (NK, T-cell, TCR, dock_unique) MUST reflect the rim perturbation!
    assert not torch.allclose(out_base["primary_mu"][2:], out_after["primary_mu"][2:], atol=1e-4)
    assert any(
        not torch.allclose(out_base["dock_unique"][rk], out_after["dock_unique"][rk], atol=1e-4)
        for rk in out_base["dock_unique"]
    )

    # Exact forward_batch <-> predict_panel <-> q5_cands numerical parity with active Q5 rim!
    assert torch.allclose(out_after["primary_mu"][0], panels[0]["binding"]["ic50"][0], atol=1e-5)
    assert torch.allclose(
        out_after["primary_mu"][1], panels[1]["presentation"]["apc_ms_observation"][0], atol=1e-5
    )
    assert torch.allclose(
        out_after["primary_mu"][4],
        panels[4]["receptors"]["innate_immunogenicity"]["pmhc_multimer"][0],
        atol=1e-5,
    )
    assert torch.allclose(
        out_after["primary_mu"][5],
        panels[5]["receptors"]["innate_immunogenicity"]["soluble_factor_release"][0],
        atol=1e-5,
    )
    assert torch.allclose(
        out_after["primary_mu"][6], panels[6]["receptors"]["pmhc_tcr_binding"][0], atol=1e-5
    )
    assert torch.allclose(
        out_after["primary_mu"][7], out_single_tcr_resp["primary_mu"][0], atol=1e-5
    )
    assert not torch.allclose(
        panels[7]["receptors"]["pmhc_tcr_response"][0],
        panels_base[7]["receptors"]["pmhc_tcr_response"][0],
        atol=1e-4,
    )
    # Protocol-free q5_cands matches predict_panel on default-context rows (e_tc_mod == 0)
    # and reflects active Q5 rim perturbation cleanly!
    q5_c = out_after["q5_cands"]
    q5_c_base = out_base["q5_cands"]
    assert q5_c is not None and q5_c_base is not None
    assert not torch.allclose(
        q5_c["tcell_multimer_binding"], q5_c_base["tcell_multimer_binding"], atol=1e-4
    )
    assert torch.allclose(
        q5_c["tcell_multimer_binding"][0],
        panels[0]["receptors"]["innate_immunogenicity"]["pmhc_multimer"][0],
        atol=1e-5,
    )
    assert torch.allclose(
        q5_c["tcell_functional_endogenous"][0],
        panels[0]["receptors"]["innate_immunogenicity"]["soluble_factor_release"][0],
        atol=1e-5,
    )


def test_q5_rim_gradients_detach_isolation_and_checkpoint_roundtrip() -> None:
    torch.manual_seed(23)
    rows = _sample_rows()
    model = PrestoV8(_make_cfg(grid_mode="binding_groove", q5_rim=True, detach_q5=True))
    assert model.q5_rim_encoder is not None

    # Structural priors init works cleanly on canonical binding_groove + q5_rim
    mhcs = [r.mhc[0] for r in rows]
    receipt = initialize_v8_structural_priors(model, mhcs)
    assert receipt["groove_grid_mode"] == "binding_groove"
    assert receipt["n_grid_total"] == 87
    assert receipt["q5_rim_slots"] == 13

    # Perturb zero-init layers slightly so downstream rim attention & summary get O(1) grads
    with torch.no_grad():
        summary_out = model.q5_rim_encoder.summary_mlp[-1]
        assert isinstance(summary_out, torch.nn.Linear)
        summary_out.weight.normal_(0.0, 0.05)
        model.q5_rim_encoder.attn_out.weight.normal_(0.0, 0.05)

    # Backprop ONLY Q5 rows (NK + T-cell + TCR) + symmetric TCR InfoNCE
    model.train()
    model.zero_grad()
    q5_rows = rows[2:]
    out = model.forward_batch(q5_rows, compute_receptors=True)
    loss_q5 = out["primary_mu"].pow(2).mean()
    loss_dock = sum(v.pow(2).mean() for v in out["dock_unique"].values())
    loss_infonce, met_infonce = compute_v8_tcr_infonce_loss(model, q5_rows)
    assert loss_infonce is not None and met_infonce["tcr_infonce_pairs"] == 2.0
    (loss_q5 + loss_dock + loss_infonce).backward()

    # Every q5_rim_encoder component receives finite non-zero gradients
    for pname in (
        "rim_aa_emb.weight",
        "rim_slot_emb.weight",
        "summary_mlp.4.weight",
        "to_q.weight",
        "attn_out.weight",
    ):
        p = dict(model.q5_rim_encoder.named_parameters())[pname]
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert float(p.grad.abs().max().item()) > 0.0, f"zero grad on q5_rim_encoder.{pname}"

    gn = v8_stage_grad_norms(model)
    assert gn["grad_recognition"] > 0.0

    # Strict detach_q5_upstream=True: EXACT 0.0 gradient leak into Q0 binding & MHC/Pres!
    for name, p in model.named_parameters():
        if name.startswith(("q0_", "mhc_", "pres_")):
            if p.grad is not None:
                assert float(p.grad.abs().max().item()) == 0.0, (
                    f"Q5 leaked gradient into upstream parameter {name}!"
                )

    # Optimizer construction works cleanly with both AdamW and CompositeMuonAdamW
    opt = build_v8_optimizer(model, optimizer_type="adamw", lr=3e-4)
    opt.step()
    opt.zero_grad()
    opt_muon = build_v8_optimizer(model, optimizer_type="muon_adamw", lr=3e-4)
    assert opt_muon is not None

    # Checkpoint config + state_dict round-trip preserves 87-slot groove & 13-slot rim exactly
    cfg_dict = asdict(model.config)
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    reloaded = PrestoV8(PrestoV8Config(**cfg_dict)).eval()
    reloaded.load_state_dict(sd, strict=True)
    model.eval()
    with torch.no_grad():
        a = model.forward_batch(rows, compute_receptors=True)["primary_mu"]
        b = reloaded.forward_batch(rows, compute_receptors=True)["primary_mu"]
        assert torch.allclose(a, b, atol=1e-6)
    assert reloaded.config.groove_grid_slots == model.config.groove_grid_slots
    assert reloaded.config.q5_rim_slots == model.config.q5_rim_slots
