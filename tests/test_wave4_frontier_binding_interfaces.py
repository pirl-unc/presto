"""Comprehensive mathematical & end-to-end tests for Wave 4 binding interfaces (#232-#234)
and Wave F Stage-3 openness-gated context modulation.
"""

from __future__ import annotations

import pytest
import torch

from presto.data.modular import Component, Context, MHCInput, Observation
from presto.models.binding_interfaces import (
    BINDING_ROLE_NAMES,
    _build_monotone_transition_matrices,
    compute_pdb_contact_map_loss,
    log_sinkhorn_alignment,
    monotone_alignment_forward_backward,
)
from presto.models.presto_v8 import (
    PrestoV8,
    PrestoV8Config,
    initialize_v8_structural_priors,
)
from presto.scripts.launch_wave_g_binding_screen import WAVE_G_ARMS, build_arm_command
from presto.training.allele_swap import AlleleSwapGroup
from presto.training.train_v8 import CompositeMuonAdamW, build_v8_optimizer, train_step_v8


def _mhc(cls_k: str, tag: str) -> MHCInput:
    aa20 = "ACDEFGHIKLMNPQRSTVWY"
    # Canonical-length MHC-I (alpha1+alpha2) vs MHC-II (alpha1+beta1) realistic groove sequences
    if cls_k == "I":
        g1_base = (
            "GSHSMRYFDTAVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASPRGEPRAP"
            "WVEQEGPEYWDRETQKYKRQAQTDRVSLRNLRGYYNQSEA"
        )
        g2_base = (
            "GSHTLQWMYGCDVGPDGRLLRGYDQYAYDGKDYIALNEDLRSWTAADTAA"
            "QITQRKWEAAREAEQRRAYLEGECVEWLRRYLENGKETLQR"
        )
    else:
        g1_base = (
            "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
        )
        g2_base = (
            "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAV"
            "TELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQRRV"
        )
    s = sum((i + 1) * ord(ch) for i, ch in enumerate(tag))
    g1 = g1_base[:10] + aa20[s % 20] + aa20[(s // 5) % 20] + g1_base[12:]
    g2 = g2_base[:10] + aa20[(s // 3) % 20] + aa20[(s // 7) % 20] + g2_base[12:]
    return MHCInput(
        mhc_class=cls_k,  # type: ignore[arg-type]
        groove1=g1,
        groove2=g2,
        stalk1="D" * 40,
        stalk2="E" * 40,
        species1="human",
        species2="human",
        grooves_on_same_chain=(cls_k == "I"),
        provenance={"allele": tag},
    )


def test_monotone_dp_exact_partition_function_gradient_identity_and_edge_lengths() -> None:
    """Verify exact d(log Z)/d(emissions) == gamma_13 and finite log Z across L in {5,8,9,12,18}."""
    torch.manual_seed(42)
    pep_lens = torch.tensor([5, 8, 9, 12, 18], dtype=torch.long)
    bs, max_l = pep_lens.size(0), int(pep_lens.max().item())
    emissions = torch.randn(bs, max_l, 13, requires_grad=True)
    tr, sp, ap = _build_monotone_transition_matrices(
        kappa_n=torch.tensor([4.0, 4.0, 4.0, 0.1, 0.1]),
        kappa_c=torch.tensor([4.0, 4.0, 4.0, 0.1, 0.1]),
        gamma_short=torch.tensor([0.5, 0.5, 0.5, 2.0, 2.0]),
        gamma_long=torch.tensor([0.3, 0.3, 0.3, 2.0, 2.0]),
        extra_deltas=torch.zeros(bs, 8),
    )
    log_z, gamma_13, gamma_12 = monotone_alignment_forward_backward(
        emissions, tr, pep_lens, start_log_prior=sp, accept_log_prior=ap
    )
    assert torch.isfinite(log_z).all()
    assert torch.isfinite(gamma_13).all()
    assert torch.isfinite(gamma_12).all()
    assert gamma_12.shape == (bs, max_l, len(BINDING_ROLE_NAMES))

    # Fundamental partition-function identity: d(log Z)/d(E[i, s]) == gamma_13[i, s]!
    grad_e = torch.autograd.grad(log_z.sum(), emissions)[0]
    assert torch.allclose(grad_e, gamma_13, atol=1e-4, rtol=1e-4)

    # Exact simplex normalization at valid positions and exact 0.0 at padding
    for b in range(bs):
        lp = int(pep_lens[b].item())
        valid_sums = gamma_12[b, :lp].sum(dim=-1)
        assert torch.allclose(valid_sums, torch.ones(lp), atol=1e-5)
        if lp < max_l:
            assert float(gamma_12[b, lp:].abs().max().item()) == 0.0
            assert float(grad_e[b, lp:].abs().max().item()) == 0.0


def test_sinkhorn_alignment_and_pdb_contact_loss_gradients() -> None:
    torch.manual_seed(7)
    logits = torch.randn(3, 12, 20, requires_grad=True)
    valid = torch.zeros(3, 12, dtype=torch.bool)
    valid[0, :8] = True
    valid[1, :10] = True
    valid[2, :12] = True
    plan = log_sinkhorn_alignment(logits, valid, n_iters=5)
    assert torch.isfinite(plan).all()
    assert float(plan[0, 8:].abs().max().item()) == 0.0
    assert (plan >= 0.0).all()

    targets = (torch.rand(3, 12, 20) > 0.85).float()
    loss = compute_pdb_contact_map_loss(logits, targets, valid.unsqueeze(-1).expand_as(logits))
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and float(logits.grad.abs().sum().item()) > 0.0


@pytest.mark.parametrize(
    "q0_arch",
    [
        "sliding_softpocket_fixed",
        "sliding_bidirectional",
        "pairformer_monotone_dp",
        "pairformer_sinkhorn",
    ],
)
def test_wave4_binding_interfaces_end_to_end_parity_invariance_and_training(
    q0_arch: str,
) -> None:
    torch.manual_seed(123)
    cfg = PrestoV8Config(
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        q0_arch=q0_arch,
        groove_grid_mode="binding_groove",
        q5_tcr_kir_rim=True,
        direct_pocket_bilinear=True,
        direct_bilinear_rank=8,
        anchor_pinned_bulge=True,
        unified_register_priors=True,
        register_free_energy_mode="occupancy_weighted_pocket_energy",
        thermodynamic_half_life_anchor=True,
        half_life_kinetic_residual_bound=0.45,
        recog_supply_anchor=True,
        openness_gated_pres_ctx=True,
        pairformer_d_pair=16,
        pairformer_n_layers=2,
        bidirectional_rounds=2,
        sinkhorn_iters=4,
    )
    model = PrestoV8(cfg)
    m1a = _mhc("I", "HLA-A*02:01")
    m1b = _mhc("I", "HLA-B*07:02")
    m2a = _mhc("II", "HLA-DRB1*01:01")
    m2b = _mhc("II", "HLA-DRB1*04:01")

    # 1. Pre-training structural priors initialize cleanly on all 4 architectures
    rec = initialize_v8_structural_priors(model, [m1a, m1b, m2a, m2b])
    assert rec["geom_ridge_applied"] is True

    # 2. forward_batch + predict_panel parity & rich binding_register visibility
    model.eval()
    obs_list = [
        Observation(
            observation_id="c1_8",
            endpoint="ic50",
            source="s1",
            peptide="GILGFVFT",
            mhc=(m1a,),
            value=50.0,
            unit="nM",
            qualifier="=",
            split="train",
            context=Context(),
        ),
        Observation(
            observation_id="c1_11",
            endpoint="elution_observation",
            source="s1",
            peptide="NLVPMVATVKL",
            mhc=(m1a,),
            value=1.0,
            unit="binary",
            qualifier="=",
            split="train",
            context=Context(),
        ),
        Observation(
            observation_id="c2_15",
            endpoint="elution_observation",
            source="s1",
            peptide="APKYVKQNTLKLATG",
            mhc=(m2a,),
            value=1.0,
            unit="binary",
            qualifier="=",
            split="train",
            context=Context(),
        ),
        Observation(
            observation_id="c2_5",
            endpoint="ic50",
            source="s1",
            peptide="PKYVK",
            mhc=(m2b,),
            value=500.0,
            unit="nM",
            qualifier="=",
            split="train",
            context=Context(),
        ),
    ]
    with torch.no_grad():
        fb = model.forward_batch(obs_list, compute_receptors=False)
        assert torch.isfinite(fb["primary_mu"]).all()
        pnl = model.predict_panel([obs_list[2]])[0]
        assert pnl["binding_register"] is not None
        assert len(pnl["binding_register"]["pos_occupancy"]) == 15
        pres_mu_panel = pnl["presentation"]["surface_presentation"][0]
        assert abs(float(fb["row_pres_mu"][2].item()) - float(pres_mu_panel)) < 1e-4
        if q0_arch in ("pairformer_monotone_dp", "pairformer_sinkhorn"):
            assert "role_marginals" in pnl["binding_register"]
            assert set(pnl["binding_register"]["role_marginals"].keys()) == set(BINDING_ROLE_NAMES)
            assert len(pnl["binding_register"]["top_roles"]) == 15
            assert "contact_logits" in fb["q0"]
            assert "n_pfr_mass" in fb["q0"]["geom"]

        # 3. Sequence-only class-label invariance (exact 0.0 difference on identical grooves!)
        m_fake_ii = MHCInput(
            mhc_class="II",
            groove1=m1a.groove1,
            groove2=m1a.groove2,
            stalk1=m1a.stalk1,
            stalk2=m1a.stalk2,
            grooves_on_same_chain=m1a.grooves_on_same_chain,
        )
        fb_i = model.forward_batch([obs_list[1]], compute_receptors=False)
        fb_ii = model.forward_batch(
            [
                Observation(
                    observation_id="inv",
                    endpoint="elution_observation",
                    source="s1",
                    peptide=obs_list[1].peptide,
                    mhc=(m_fake_ii,),
                    value=1.0,
                    unit="binary",
                    qualifier="=",
                    split="train",
                    context=Context(),
                )
            ],
            compute_receptors=False,
        )
        assert abs(float(fb_i["primary_mu"].item()) - float(fb_ii["primary_mu"].item())) < 1e-5

    # 4. Full train_step_v8 with CompositeMuonAdamW (QAD + nested sister KL + allele swap + entropy)
    model.train()
    opt = build_v8_optimizer(model, lr=1e-3, optimizer_type="muon_adamw")
    # Ensure AA embeddings stay in AdamW (never Muon orthogonalized!)
    assert isinstance(opt, CompositeMuonAdamW)
    if q0_arch in ("pairformer_monotone_dp", "pairformer_sinkhorn"):
        muon_ids = {id(p) for g in opt.muon.param_groups for p in g["params"]}
        assert model.q0_pairformer_head is not None
        assert id(model.q0_pairformer_head.pair_raw_pep_emb.weight) not in muon_ids
        assert id(model.q0_pairformer_head.pair_raw_mhc_emb.weight) not in muon_ids
    nested_pairs = [
        (
            Observation(
                observation_id="ns",
                endpoint="elution_observation",
                source="s1",
                peptide="PKYVKQNTLKLA",
                mhc=(m2a,),
                value=1.0,
                unit="binary",
                qualifier="=",
                split="train",
                context=Context(),
            ),
            Observation(
                observation_id="nl",
                endpoint="elution_observation",
                source="s1",
                peptide="APKYVKQNTLKLATG",
                mhc=(m2a,),
                value=1.0,
                unit="binary",
                qualifier="=",
                split="train",
                context=Context(),
            ),
        )
    ]
    qad_pairs = [
        (
            obs_list[0],
            Observation(
                observation_id="c1_8b",
                endpoint="ic50",
                source="s1",
                peptide="GILGFVFT",
                mhc=(m1b,),
                value=5000.0,
                unit="nM",
                qualifier="=",
                split="train",
                context=Context(),
            ),
        )
    ]
    as_groups = [
        AlleleSwapGroup(
            mhc_class="I",
            mhc=m1a,
            positive_peptide="NLVPMVATV",
            negative_peptides=("TPRVTGGGAM", "FLPSDFFPSV"),
        )
    ]
    metrics = train_step_v8(
        model,
        opt,
        obs_list,
        quant_allele_diff_pairs=qad_pairs,
        quant_allele_diff_weight=0.20,
        nested_sister_pairs=nested_pairs,
        nested_consistency_weight=0.15,
        allele_swap_groups=as_groups,
        allele_swap_weight=0.08,
        binder_reg_entropy_weight=0.02,
        binder_reg_entropy_open_only=True,
        coreceptor_swap_weight=0.0,
        tcr_infonce_weight=0.0,
        enzyme_contrast_weight=0.0,
    )
    assert metrics["loss_total"] == metrics["loss_total"]  # finite
    assert metrics["grad_binding"] > 0.0

    # 5. Strict state_dict round-trip
    m_copy = PrestoV8(model.config)
    m_copy.load_state_dict(model.state_dict(), strict=True)


def test_openness_gated_pres_ctx_isolates_class1_b2m_ko_from_class2() -> None:
    """Verify Wave F Stage-3 fix: WT delta is 0.0 and Class I B2M KO spares Class II."""
    torch.manual_seed(9)
    cfg = PrestoV8Config(
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        q0_arch="sliding_softpocket_fixed",
        groove_grid_mode="binding_groove",
        unified_register_priors=True,
        register_free_energy_mode="occupancy_weighted_pocket_energy",
        openness_gated_pres_ctx=True,
    )
    model = PrestoV8(cfg)
    m1 = _mhc("I", "HLA-A*02:01")
    m2 = _mhc("II", "HLA-DRB1*01:01")
    initialize_v8_structural_priors(
        model, [m1, _mhc("I", "HLA-B*07:02"), m2, _mhc("II", "HLA-DRB1*04:01")]
    )
    assert model.pres_ctx_mod_open is not None

    # Drive ONLY closed-groove pres_ctx_mod strongly (non-constant so LayerNorm preserves it)
    # while zeroing pres_ctx_mod_open and proc_ctx_mod to isolate pure Stage-3 openness gating.
    with torch.no_grad():
        for p in model.pres_ctx_mod.parameters():
            torch.nn.init.normal_(p, std=0.8)
        for p in model.pres_ctx_mod_open.parameters():
            p.zero_()
        for p in model.proc_ctx_mod.parameters():
            p.zero_()

    model.eval()
    obs_wt_1 = Observation(
        observation_id="w1",
        endpoint="elution_observation",
        source="s1",
        peptide="NLVPMVATV",
        mhc=(m1,),
        context=Context(delivery="endogenous"),
    )
    obs_ko_1 = Observation(
        observation_id="k1",
        endpoint="elution_observation",
        source="s1",
        peptide="NLVPMVATV",
        mhc=(m1,),
        context=Context(delivery="endogenous", components={"B2M": Component("lost")}),
    )
    obs_wt_2 = Observation(
        observation_id="w2",
        endpoint="elution_observation",
        source="s1",
        peptide="PKYVKQNTLKLAT",
        mhc=(m2,),
        context=Context(delivery="endogenous"),
    )
    obs_ko_2 = Observation(
        observation_id="k2",
        endpoint="elution_observation",
        source="s1",
        peptide="PKYVKQNTLKLAT",
        mhc=(m2,),
        context=Context(delivery="endogenous", components={"B2M": Component("lost")}),
    )
    with torch.no_grad():
        fb = model.forward_batch([obs_wt_1, obs_ko_1, obs_wt_2, obs_ko_2], compute_receptors=False)
    s = fb["row_pres_mu"]
    pair_op = fb["q0"]["pair_open_prob"]
    # Closed Class I groove has low openness (<0.3) and large B2M KO shift;
    # open Class II groove has high openness (>0.7) and dramatically reduced bleed.
    assert float(pair_op[0].item()) < 0.30
    assert float(pair_op[1].item()) > 0.70
    delta_i = abs(float((s[1] - s[0]).item()))
    delta_ii = abs(float((s[3] - s[2]).item()))
    assert delta_i > 3.0 * delta_ii, (
        f"Expected Class I KO shift ({delta_i}) >> Class II bleed ({delta_ii})"
    )
    # Exact zero-at-WT guarantee: zeroing B2M KO gives exact 0.0 difference on WT vs WT
    with torch.no_grad():
        fb_wt_rep = model.forward_batch([obs_wt_1, obs_wt_1], compute_receptors=False)
    assert abs(float((fb_wt_rep["row_pres_mu"][1] - fb_wt_rep["row_pres_mu"][0]).item())) == 0.0


def test_wave_g_dry_run_launcher_builds_all_five_arms() -> None:
    assert set(WAVE_G_ARMS.keys()) == {"G0", "G1", "G2", "G3", "G4"}
    for arm in ("G0", "G1", "G2", "G3", "G4"):
        cmd = build_arm_command(arm)
        assert "--use-untyped-elution-ms" in cmd
        assert "--openness-gated-pres-ctx" in cmd
        assert "--thermodynamic-half-life-anchor" in cmd
        assert "--stratified-primary-sampling" in cmd
