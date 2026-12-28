"""Comprehensive mathematical & end-to-end tests for Wave 4 binding interfaces (#232-#234)
and Wave F Stage-3 openness-gated context modulation.
"""

from __future__ import annotations

import inspect

import pytest
import torch

from presto.data.modular import Component, Context, MHCInput, Observation
from presto.models.binding_interfaces import (
    BINDING_ROLE_NAMES,
    PairformerMonotoneDPBindingHead,
    PairformerSinkhornBindingHead,
    _build_monotone_transition_matrices,
    _build_reg_info_from_p1_probs,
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
    import ast
    import textwrap

    from presto.scripts.runplz_presto_v6 import main as runplz_main

    raw_main = getattr(runplz_main, "raw_f", runplz_main)
    valid_params = set(inspect.signature(raw_main).parameters.keys())
    runplz_flags = {"--detach", "--gpu", "--outputs-dir", "--log-file"}
    assert set(WAVE_G_ARMS.keys()) == {"G0", "G1", "G2", "G3", "G4"}
    for arm in ("G0", "G1", "G2", "G3", "G4"):
        cmd = build_arm_command(arm)
        assert "--use-untyped-elution-ms" in cmd
        assert "--openness-gated-pres-ctx" in cmd
        assert "--thermodynamic-half-life-anchor" in cmd
        assert "--stratified-primary-sampling" in cmd
        # Every Presto CLI flag emitted by build_arm_command must match a runplz_presto_v6 param.
        for tok in cmd:
            if tok.startswith("--") and tok not in runplz_flags:
                pname = tok[2:].replace("-", "_")
                assert pname in valid_params, f"Unknown Wave G CLI flag {tok!r} in arm {arm}"

    # AST guard: _build_reg_info_from_p1_probs must stay 100% vectorized (zero Python loops!)
    tree = ast.parse(textwrap.dedent(inspect.getsource(_build_reg_info_from_p1_probs)))
    for node in ast.walk(tree):
        assert not isinstance(node, ast.For), "Found forbidden Python for-loop in reg_info builder"
    # Verify exact vectorized math on mixed peptide lengths (8, 9, 15, 22)
    p1 = torch.rand(4, 22)
    ri = _build_reg_info_from_p1_probs(p1, [8, 9, 15, 22])
    assert ri["cand_counts"].tolist() == [1.0, 1.0, 7.0, 14.0]
    assert int(ri["cand_probs"].numel()) == 1 + 1 + 7 + 14
    assert float(ri["reg_norm_entropy"][0].item()) == 0.0
    assert float(ri["reg_norm_entropy"][1].item()) == 0.0
    assert 0.0 < float(ri["reg_norm_entropy"][2].item()) <= 1.0001

    # Verify joint (P1, P9) span decoding recovers bulged Class I >=10-mer spans (e.g. 11-mer)
    # and canonical 9-mer Class II cores inside a 15-mer (fixes G3 9-residue span cap!).
    p1_b = torch.full((2, 15), 1e-4)
    p9_b = torch.full((2, 15), 1e-4)
    p1_b[0, 0] = 0.99
    p9_b[0, 10] = 0.99  # bulged 11-mer Class I: span [0..10], len=11
    p1_b[1, 3] = 0.99
    p9_b[1, 11] = 0.99  # 15-mer Class II: canonical 9-mer core [3..11], len=9
    ri_se = _build_reg_info_from_p1_probs(p1_b, [11, 15], p9_probs=p9_b)
    for pi_idx, (exp_s, exp_l) in enumerate(((0, 11), (3, 9))):
        mask_p = ri_se["cand_pair_ids"] == pi_idx
        best_i = int(ri_se["cand_probs"][mask_p].argmax().item())
        assert int(ri_se["cand_starts"][mask_p][best_i].item()) == exp_s
        assert int(ri_se["cand_lens"][mask_p][best_i].item()) == exp_l


def test_wave4_bf16_zero_dead_params_and_pairformer_bucket_chunk_parity() -> None:
    """Audit guarantees: BF16 finite grads, zero dead params on G3/G4, zero legacy PFR dead
    modules on G1/G2, exact length-bucketed/chunked parity, and length-invariant G3 boltzmann_fe.
    """
    m1 = _mhc("I", "HLA-A*02:01")
    m2 = _mhc("II", "HLA-DRB1*01:01")

    # 1. G1/G2 omit legacy dead PFR submodules when frontier representation fixes are enabled
    for arch in ("sliding_softpocket_fixed", "sliding_bidirectional"):
        m_sl = PrestoV8(
            PrestoV8Config(
                d_model=64,
                n_layers=1,
                n_heads=4,
                d_ff=128,
                q0_arch=arch,
                groove_grid_mode="binding_groove",
            )
        )
        assert m_sl.q0_sliding_head is not None
        for legacy_attr in (
            "groove_n_rim",
            "groove_c_rim",
            "n_pfr_proj",
            "c_pfr_proj",
            "n_pfr_len_proj",
            "c_pfr_len_proj",
        ):
            assert getattr(m_sl.q0_sliding_head, legacy_attr) is None

    # 2. G3 & G4: BF16 autocast finite grads + ZERO dead parameters inside q0_pairformer_head
    obs_mix = [
        Observation(
            observation_id="m_8",
            endpoint="ic50",
            source="s1",
            peptide="GILGFVFT",
            mhc=(m1,),
            value=20.0,
            unit="nM",
            qualifier="=",
            split="train",
            context=Context(),
        ),
        Observation(
            observation_id="m_9",
            endpoint="elution_observation",
            source="s1",
            peptide="NLVPMVATV",
            mhc=(m1,),
            value=1.0,
            unit="binary",
            qualifier="=",
            split="train",
            context=Context(),
        ),
        Observation(
            observation_id="m_15",
            endpoint="ic50",
            source="s1",
            peptide="APKYVKQNTLKLATG",
            mhc=(m2,),
            value=100.0,
            unit="nM",
            qualifier="=",
            split="train",
            context=Context(),
        ),
        Observation(
            observation_id="m_22",
            endpoint="elution_observation",
            source="s1",
            peptide="AAAPKYVKQNTLKLATGAAAAA",
            mhc=(m2,),
            value=1.0,
            unit="binary",
            qualifier="=",
            split="train",
            context=Context(),
        ),
    ]
    for arch in ("pairformer_monotone_dp", "pairformer_sinkhorn"):
        torch.manual_seed(17)
        model = PrestoV8(
            PrestoV8Config(
                d_model=64,
                n_layers=1,
                n_heads=4,
                d_ff=128,
                q0_arch=arch,
                groove_grid_mode="binding_groove",
                register_free_energy_mode="occupancy_weighted_pocket_energy",
                pairformer_d_pair=16,
                pairformer_n_layers=2,
                sinkhorn_iters=4,
            )
        )
        model.train()
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            out = model.forward_batch(obs_mix, compute_receptors=False)
            loss = out["primary_mu"].float().pow(2).mean()
        loss.backward()
        assert model.q0_pairformer_head is not None
        dead = [
            n
            for n, p in model.q0_pairformer_head.named_parameters()
            if p.requires_grad and (p.grad is None or float(p.grad.abs().sum().item()) == 0.0)
        ]
        nonfinite = [
            n
            for n, p in model.named_parameters()
            if p.grad is not None and not torch.isfinite(p.grad).all()
        ]
        assert dead == [], f"{arch} had dead params in q0_pairformer_head: {dead}"
        assert nonfinite == [], f"{arch} had non-finite BF16 grads: {nonfinite}"

        # G3 length invariance: boltzmann_fe should NOT drift linearly with L/9 on 9-mer vs 22-mer
        if arch == "pairformer_monotone_dp":
            bfe = out["q0"]["boltzmann_fe"].detach().float()
            assert abs(float(bfe[3].item()) - float(bfe[1].item())) < 1.5

    # 3. Exact FP32 parity between unchunked single-call vs length-bucketed + chunked (chunk=2)
    torch.manual_seed(29)
    peps_mix = [
        "GILGFVFT",
        "AAAPKYVKQNTLKLATGAAAAA",
        "PKYVKQNTLKLA",
        "NLVPMVATV",
        "AAPKYVKQNTLKLATGAA",
        "APKYVKQNTLKLATG",
    ]
    n_p, max_l, k_g, d_m = len(peps_mix), max(len(p) for p in peps_mix), 20, 64
    p_tok = torch.randn(n_p, max_l, d_m)
    p_raw = torch.randint(1, 21, (n_p, max_l))
    g_ctx = torch.randn(2, 2 * d_m)
    g_grid = torch.randn(2, k_g, d_m)
    g_raw = torch.randint(1, 21, (2, k_g))
    a_idx = torch.tensor([0, 1, 1, 0, 1, 1], dtype=torch.long)
    beta_p = torch.ones(n_p)

    heads: tuple[PairformerMonotoneDPBindingHead | PairformerSinkhornBindingHead, ...] = (
        PairformerMonotoneDPBindingHead(d_model=d_m, n_grid=k_g, d_pair=16, n_layers=2, n_heads=4),
        PairformerSinkhornBindingHead(
            d_model=d_m, n_grid=k_g, d_pair=16, n_layers=2, n_heads=4, sinkhorn_iters=4
        ),
    )
    for head in heads:
        head.eval()
        with torch.no_grad():
            o_chunk = head(
                peps_mix,
                p_tok,
                g_ctx,
                g_grid,
                a_idx,
                beta_p,
                p_raw_ids=p_raw,
                g_aa_ids=g_raw,
                pair_chunk_override=2,
            )
            o_full = head(
                peps_mix,
                p_tok,
                g_ctx,
                g_grid,
                a_idx,
                beta_p,
                p_raw_ids=p_raw,
                g_aa_ids=g_raw,
                pair_chunk_override=0,
            )
        for key in ("z_bind", "boltzmann_fe", "pos_w", "tcr_surface_w"):
            assert torch.allclose(o_chunk[key], o_full[key], atol=1e-4, rtol=1e-4), (
                f"Chunk/bucket mismatch on {type(head).__name__}.{key}"
            )
        assert torch.allclose(
            o_chunk["reg_info"]["role_marginals"],
            o_full["reg_info"]["role_marginals"],
            atol=1e-4,
            rtol=1e-4,
        )


def test_wave4_dual_processing_b2m_ko_isolation_and_openness_hl_anchor() -> None:
    """Verify full Pass-B fixes:
    1. With use_dual_processing=True + openness_gated_pres_ctx=True and NON-ZERO proc_ctx_mod
       AND pres_ctx_mod, Class I B2M KO still leaves Class II presentation strongly isolated.
    2. With thermodynamic_half_life_anchor=True + openness_gated_pres_ctx=True, hl_kd_center_open
       receives Class II half-life gradients and matches predict_panel to <1e-4.
    """
    torch.manual_seed(11)
    cfg = PrestoV8Config(
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        q0_arch="sliding_softpocket_fixed",
        groove_grid_mode="binding_groove",
        use_dual_processing=True,
        openness_gated_pres_ctx=True,
        thermodynamic_half_life_anchor=True,
        half_life_kinetic_residual_bound=0.45,
        unified_register_priors=True,
        register_free_energy_mode="occupancy_weighted_pocket_energy",
    )
    model = PrestoV8(cfg)
    m1 = _mhc("I", "HLA-A*02:01")
    m2 = _mhc("II", "HLA-DRB1*01:01")
    initialize_v8_structural_priors(
        model, [m1, _mhc("I", "HLA-B*07:02"), m2, _mhc("II", "HLA-DRB1*04:01")]
    )
    assert model.hl_kd_center_open is not None
    assert model.pres_ctx_mod_open is not None

    # Drive BOTH cytosolic proc_ctx_mod AND closed pres_ctx_mod strongly (real Stage-3 regime!)
    with torch.no_grad():
        for p in model.pres_ctx_mod.parameters():
            torch.nn.init.normal_(p, std=0.8)
        for p in model.proc_ctx_mod.parameters():
            torch.nn.init.normal_(p, std=0.8)
        for p in model.pres_ctx_mod_open.parameters():
            p.zero_()
        assert isinstance(model.proc_endo_ctx_mod, torch.nn.Module)
        for p in model.proc_endo_ctx_mod.parameters():
            p.zero_()

    model.eval()
    obs = [
        Observation(
            observation_id="w1",
            endpoint="elution_observation",
            source="s1",
            peptide="NLVPMVATV",
            mhc=(m1,),
            context=Context(delivery="endogenous"),
        ),
        Observation(
            observation_id="k1",
            endpoint="elution_observation",
            source="s1",
            peptide="NLVPMVATV",
            mhc=(m1,),
            context=Context(delivery="endogenous", components={"B2M": Component("lost")}),
        ),
        Observation(
            observation_id="w2",
            endpoint="elution_observation",
            source="s1",
            peptide="PKYVKQNTLKLAT",
            mhc=(m2,),
            context=Context(delivery="endogenous"),
        ),
        Observation(
            observation_id="k2",
            endpoint="elution_observation",
            source="s1",
            peptide="PKYVKQNTLKLAT",
            mhc=(m2,),
            context=Context(delivery="endogenous", components={"B2M": Component("lost")}),
        ),
    ]
    with torch.no_grad():
        fb = model.forward_batch(obs, compute_receptors=False)
    s = fb["row_pres_mu"]
    delta_i = abs(float((s[1] - s[0]).item()))
    delta_ii = abs(float((s[3] - s[2]).item()))
    assert delta_i > 3.5 * delta_ii, (
        f"Dual-processing Class I KO shift ({delta_i:.3f}) must dominate "
        f"Class II bleed ({delta_ii:.3f})"
    )

    # Half-life openness-gated center parity & live gradient
    hl_obs = [
        Observation(
            observation_id="hl1",
            endpoint="half_life",
            source="s1",
            peptide="NLVPMVATV",
            mhc=(m1,),
            value=120.0,
            unit="min",
            qualifier="=",
            split="train",
            context=Context(),
        ),
        Observation(
            observation_id="hl2",
            endpoint="half_life",
            source="s1",
            peptide="PKYVKQNTLKLAT",
            mhc=(m2,),
            value=360.0,
            unit="min",
            qualifier="=",
            split="train",
            context=Context(),
        ),
    ]
    model.eval()
    with torch.no_grad():
        fb_hl = model.forward_batch(hl_obs, compute_receptors=False)
        pnl_hl = model.predict_panel(hl_obs)
        hl0_pred = float(pnl_hl[0]["stability"]["half_life"][0])
        hl1_pred = float(pnl_hl[1]["stability"]["half_life"][0])
        assert abs(float(fb_hl["primary_mu"][0].item()) - hl0_pred) < 1e-4
        assert abs(float(fb_hl["primary_mu"][1].item()) - hl1_pred) < 1e-4

    model.train()
    model.zero_grad(set_to_none=True)
    fb_hl_tr = model.forward_batch(hl_obs, compute_receptors=False)
    fb_hl_tr["primary_mu"].pow(2).mean().backward()
    assert model.hl_kd_center_open.grad is not None
    assert float(model.hl_kd_center_open.grad.abs().item()) > 0.0

    # Live Adam training guard: training strictly on Class I B2M KO rows MUST keep
    # open(I) <= 0.15, open(II) >= 0.85, zero gradient into pres_ctx_mod_open on Class I,
    # and prevent scale-invariant Adam from bleeding B2M KO onto Class II!
    torch.manual_seed(19)
    model_tr = PrestoV8(cfg)
    initialize_v8_structural_priors(
        model_tr,
        [m1, _mhc("I", "HLA-B*07:02"), m2, _mhc("II", "HLA-DRB1*04:01")],
    )
    assert model_tr.pres_ctx_mod_open is not None
    opt = build_v8_optimizer(model_tr, lr=1e-3, optimizer_type="adamw")
    c1_wt = Observation(
        observation_id="tr_w1",
        endpoint="elution_observation",
        source="s1",
        peptide="NLVPMVATV",
        mhc=(m1,),
        value=1.0,
        unit="binary",
        qualifier="=",
        split="train",
        context=Context(delivery="endogenous"),
    )
    c1_ko = Observation(
        observation_id="tr_k1",
        endpoint="elution_observation",
        source="s1",
        peptide="NLVPMVATV",
        mhc=(m1,),
        value=0.0,
        unit="binary",
        qualifier="=",
        split="train",
        context=Context(delivery="endogenous", components={"B2M": Component("lost")}),
    )
    c2_wt = Observation(
        observation_id="tr_w2",
        endpoint="elution_observation",
        source="s1",
        peptide="PKYVKQNTLKLAT",
        mhc=(m2,),
        value=1.0,
        unit="binary",
        qualifier="=",
        split="train",
        context=Context(delivery="endogenous"),
    )
    # 1. Exact 0.0 gradient into pres_ctx_mod_open on closed Class I rows (deadzone gate!)
    model_tr.train()
    model_tr.zero_grad(set_to_none=True)
    fb_c1 = model_tr.forward_batch([c1_wt, c1_ko], compute_receptors=False)
    fb_c1["row_pres_mu"].pow(2).mean().backward()
    open_mod_grad = sum(
        float(p.grad.abs().sum().item())
        for p in model_tr.pres_ctx_mod_open.parameters()
        if p.grad is not None
    )
    assert open_mod_grad == 0.0, (
        f"Closed Class I B2M KO leaked non-zero grad ({open_mod_grad}) into pres_ctx_mod_open!"
    )

    # 2. Five live AdamW steps on Class I B2M KO preserve open(I/II) separation & spare Class II
    for _ in range(5):
        train_step_v8(
            model_tr,
            opt,
            [c1_wt, c1_ko, c2_wt],
            coreceptor_swap_weight=0.0,
            tcr_infonce_weight=0.0,
            enzyme_contrast_weight=0.0,
        )
    model_tr.eval()
    with torch.no_grad():
        fb_after = model_tr.forward_batch(obs, compute_receptors=False)
    op_after = fb_after["q0"]["pair_open_prob"]
    assert float(op_after[0].item()) < 0.20
    assert float(op_after[1].item()) > 0.80
    s_after = fb_after["row_pres_mu"]
    d_i_tr = float((s_after[1] - s_after[0]).item())
    d_ii_tr = float((s_after[3] - s_after[2]).item())
    assert d_i_tr < -0.5 and abs(d_ii_tr) < 0.35 * abs(d_i_tr), (
        f"After live AdamW Class I B2M KO training: d_i={d_i_tr:+.3f}, d_ii={d_ii_tr:+.3f}"
    )


def test_sliding_bidirectional_per_chunk_grid_matches_precompute_exactly() -> None:
    """Chunked unique-grid path for G2 (sliding_bidirectional) matches precompute to FP32 1e-5."""
    torch.manual_seed(17)
    cfg = PrestoV8Config(
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        dropout=0.0,
        q0_arch="sliding_bidirectional",
        bidirectional_rounds=2,
        groove_grid_mode="binding_groove",
        unified_register_priors=True,
        direct_pocket_bilinear=True,
        direct_bilinear_rank=8,
        register_free_energy_mode="occupancy_weighted_pocket_energy",
    )
    model = PrestoV8(cfg)
    head = model.q0_sliding_head
    assert head is not None and head.pfr_rim_attn is not None

    m1a = _mhc("I", "HLA-A*02:01")
    m1b = _mhc("I", "HLA-B*07:02")
    m2a = _mhc("II", "HLA-DRB1*01:01")
    obs = [
        Observation(
            observation_id=f"c1_{i}",
            endpoint="elution_observation",
            source="s1",
            peptide=pep,
            mhc=(m1a, m1b),
            value=1.0,
            unit="binary",
            qualifier="=",
            split="train",
            context=Context(),
        )
        for i, pep in enumerate(["NLVPMVATV", "GILGFVFTL", "FLPSDFFPSV"])
    ] + [
        Observation(
            observation_id=f"c2_{i}",
            endpoint="elution_observation",
            source="s1",
            peptide=pep,
            mhc=(m2a,),
            value=1.0,
            unit="binary",
            qualifier="=",
            split="train",
            context=Context(),
        )
        for i, pep in enumerate(["PKYVKQNTLKLAT", "AAKXVAAWTLKAAA"])
    ]

    # 1. Exact eval/inference_mode forward parity (select_hard_decoys path!)
    model.eval()
    head._per_chunk_grid_threshold = 99999
    head.pfr_rim_attn._precompute_grid_threshold = 99999
    with torch.inference_mode():
        fb_ref = model.forward_batch(obs, compute_receptors=False, surface_only=True)

    head._per_chunk_grid_threshold = 2
    head.pfr_rim_attn._precompute_grid_threshold = 2
    with torch.inference_mode():
        fb_chk = model.forward_batch(obs, compute_receptors=False, surface_only=True)

    assert torch.allclose(
        fb_ref["row_log_n_surface"], fb_chk["row_log_n_surface"], atol=1e-5, rtol=1e-5
    )

    # 2. Exact train forward + backward gradient parity (dropout=0)
    model.train()
    head._per_chunk_grid_threshold = 99999
    head.pfr_rim_attn._precompute_grid_threshold = 99999
    model.zero_grad(set_to_none=True)
    out_ref = model.forward_batch(obs, compute_receptors=False)
    loss_ref = out_ref["row_pres_mu"].pow(2).mean() + out_ref["q0"]["boltzmann_fe"].pow(2).mean()
    loss_ref.backward()
    grads_ref = {
        n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None
    }

    head._per_chunk_grid_threshold = 2
    head.pfr_rim_attn._precompute_grid_threshold = 2
    model.zero_grad(set_to_none=True)
    out_chk = model.forward_batch(obs, compute_receptors=False)
    loss_chk = out_chk["row_pres_mu"].pow(2).mean() + out_chk["q0"]["boltzmann_fe"].pow(2).mean()
    loss_chk.backward()
    grads_chk = {
        n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None
    }

    assert torch.allclose(out_ref["row_pres_mu"], out_chk["row_pres_mu"], atol=1e-5, rtol=1e-5)
    assert set(grads_ref.keys()) == set(grads_chk.keys())
    for n, g_ref in grads_ref.items():
        assert torch.allclose(g_ref, grads_chk[n], atol=1e-4, rtol=1e-4), f"Grad mismatch on {n}"


@pytest.mark.parametrize(
    "q0_arch",
    [
        "sliding_softpocket",
        "sliding_softpocket_fixed",
        "sliding_bidirectional",
        "pairformer_monotone_dp",
        "pairformer_sinkhorn",
    ],
)
def test_compile_v8_submodules_covers_binding_heads_and_clean_state_dict(q0_arch: str) -> None:
    """compile_v8_submodules wraps hot binding blocks across G0-G4 with strict checkpoint parity."""
    from presto.models.presto_v8 import clean_v8_state_dict, compile_v8_submodules

    cfg = PrestoV8Config(
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        q0_arch=q0_arch,
        bidirectional_rounds=2,
        pairformer_d_pair=16,
        pairformer_n_layers=2,
        groove_grid_mode="binding_groove",
        unified_register_priors=True,
        direct_pocket_bilinear=True,
        direct_bilinear_rank=8,
        register_free_energy_mode="occupancy_weighted_pocket_energy",
    )
    model = PrestoV8(cfg)
    compiled = compile_v8_submodules(model, mode="default", dynamic=True)
    assert "encoder" in compiled
    assert "readout._core" in compiled
    if q0_arch.startswith("sliding_"):
        assert any("xattn_blocks" in name for name in compiled)
        assert "q0_sliding_head.cand_fuse" in compiled
        assert any(name.startswith("q0_sliding_head.direct_bilinear.") for name in compiled)
    if q0_arch == "sliding_bidirectional":
        assert any("bidir_blocks" in name for name in compiled)
    if q0_arch.startswith("pairformer_"):
        assert any("q0_pairformer_head.layers" in name for name in compiled)
    if q0_arch == "pairformer_monotone_dp":
        assert "q0_pairformer_head.monotone_dp.log_matmul" in compiled

    cleaned = clean_v8_state_dict(model.state_dict())
    assert not any("_orig_mod." in k for k in cleaned)
    fresh = PrestoV8(cfg)
    fresh.load_state_dict(cleaned, strict=True)
