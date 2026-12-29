"""Unit & gradient-flow tests for Wave L unified register-affinity, MS biophys, & Large-N eval."""

from __future__ import annotations

import math

import torch

from presto.data.modular import Context, MHCInput, Observation, TCellTrack
from presto.models.erap_kinetics import MechanisticERAPModule
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.isolated_assay_eval import (
    build_v16_largen_elution_suite,
    evaluate_largen_elution_suite,
    evaluate_native_tcell_panel,
)


_G1_DEFAULT = (
    "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
)
_G2_DEFAULT = (
    "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETL"
)


def _dummy_mhc(
    allele: str = "HLA-A*02:01",
    mhc_class: str | None = "I",
    g1: str = _G1_DEFAULT,
    g2: str = _G2_DEFAULT,
) -> MHCInput:
    return MHCInput(
        mhc_class=mhc_class,
        groove1=g1,
        groove2=g2,
        provenance={"allele": allele},
    )


def _make_v8(
    *,
    q0_arch: str = "sliding_softpocket_fixed",
    rfe_mode: str = "exact_equilibrium_partition",
    readout_mode: str = "split_linear",
    use_ms_biophys_protocol: bool = False,
    use_mechanistic_erap_module: bool = False,
) -> PrestoV8:
    cfg = PrestoV8Config(
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        q0_arch=q0_arch,
        readout_mode=readout_mode,
        register_free_energy_mode=rfe_mode,
        groove_grid_mode="binding_groove",
        direct_pocket_bilinear=True,
        direct_bilinear_rank=16,
        anchor_pinned_bulge=True,
        unified_register_priors=True,
        distinct_binding_assay_heads=True,
        dedicated_ms_encoder=True,
        use_ms_biophys_protocol=use_ms_biophys_protocol,
        use_mechanistic_erap_module=use_mechanistic_erap_module,
        pairformer_d_pair=16,
        pairformer_n_layers=1,
    )
    return PrestoV8(cfg)


def test_exact_equilibrium_partition_g1_math_invariance_and_zero_wall_grad() -> None:
    """Verify exact logsumexp Kd identity, class invariance, and zero open-groove wall grad."""
    torch.manual_seed(0)
    model = _make_v8(q0_arch="sliding_softpocket_fixed", rfe_mode="exact_equilibrium_partition")
    model.eval()

    # Force open groove (kappa_raw = -3.0 -> relu == 0.0) on groove_geom_mlp output bias
    sl = model.q0_sliding_head
    assert sl is not None
    with torch.no_grad():
        out_lin = sl.groove_geom_mlp[-1]
        assert isinstance(out_lin, torch.nn.Linear)
        out_lin.weight.zero_()
        out_lin.bias.copy_(torch.tensor([-3.0, -3.0, 0.0, 1.0, 1.0, 0.0, 0.0]))

    m_i = _dummy_mhc(allele="TEST-MHC", mhc_class="I")
    m_ii = _dummy_mhc(allele="TEST-MHC", mhc_class="II")
    m_none = _dummy_mhc(allele="TEST-MHC", mhc_class=None)

    rows_i = [
        Observation(
            observation_id="p1",
            source="test",
            endpoint="ic50",
            peptide="PKYVKQNTLKLAT",
            mhc=(m_i,),
            value=50000.0,
            qualifier="=",
            context=Context(),
        )
    ]
    rows_ii = [
        Observation(
            observation_id="p1",
            source="test",
            endpoint="ic50",
            peptide="PKYVKQNTLKLAT",
            mhc=(m_ii,),
            value=50000.0,
            qualifier="=",
            context=Context(),
        )
    ]
    rows_none = [
        Observation(
            observation_id="p1",
            source="test",
            endpoint="ic50",
            peptide="PKYVKQNTLKLAT",
            mhc=(m_none,),
            value=50000.0,
            qualifier="=",
            context=Context(),
        )
    ]

    with torch.no_grad():
        out_i = model.forward_batch(rows_i, compute_receptors=False)
        out_ii = model.forward_batch(rows_ii, compute_receptors=False)
        out_none = model.forward_batch(rows_none, compute_receptors=False)

    # 1. Exact sequence-only invariance across mhc_class in {"I", "II", None}
    for key in ("log10_kd", "boltzmann_fe", "z_bind"):
        assert torch.allclose(out_i["binding"][key], out_ii["binding"][key], atol=1e-6)
        assert torch.allclose(out_i["binding"][key], out_none["binding"][key], atol=1e-6)

    # 2. Exact mathematical identity: canonical_kd == b_kd - (1/ln10) logsumexp(-ln10 * e_cand)
    ri = out_i["binding"]["reg_info"]
    beta_phys = math.log(10.0)
    e_cand = ri["cand_energies"].float()
    expected_fe = -torch.logsumexp(-beta_phys * e_cand, dim=0) / beta_phys
    b_kd = model.output_types.prior_bias("ic50", device=e_cand.device, dtype=torch.float32)
    assert torch.allclose(out_i["binding"]["boltzmann_fe"][0].float(), expected_fe, atol=1e-4)
    assert torch.allclose(out_i["binding"]["log10_kd"][0].float(), b_kd + expected_fe, atol=1e-4)

    # 3. Verify exact steric wall == 0.0 & steric gradient == 0.0 on open grooves, AND
    # exact responsibility focusing: d(log10_kd)/d(e_cand) == reg_w (softmax(-ln10 * e_cand))!
    model.train()
    model.zero_grad()
    out_tr = model.forward_batch(rows_ii, compute_receptors=False)
    e_cand_tr = out_tr["binding"]["reg_info"]["cand_energies"]
    reg_w_tr = out_tr["binding"]["reg_info"]["cand_probs"]
    e_cand_tr.retain_grad()
    kd_pred = out_tr["binding"]["log10_kd"]
    kd_pred.sum().backward()
    assert e_cand_tr.grad is not None
    assert torch.allclose(e_cand_tr.grad.float(), reg_w_tr.detach().float(), atol=1e-4)

    # Verify kappa_n / kappa_c on open groove are exact 0.0 (zero steric wall on sliding 9-mers!)
    g_u_check = out_tr["binding"]["geom"]
    assert float(g_u_check["kappa_n_u"].max().item()) == 0.0
    assert float(g_u_check["kappa_c_u"].max().item()) == 0.0
    # Cooperative pocket energy + nonlinear cand_energy_head MUST receive nonzero gradients!
    assert sl.direct_bilinear is not None and sl.direct_bilinear.energy_coop_mlp is not None
    coop_g = sum(
        p.grad.abs().sum().item()
        for p in sl.direct_bilinear.energy_coop_mlp.parameters()
        if p.grad is not None
    )
    cand_g = sum(
        p.grad.abs().sum().item() for p in sl.cand_energy_head.parameters() if p.grad is not None
    )
    assert coop_g > 0.0
    assert cand_g > 0.0


def test_exact_equilibrium_partition_g3_pairformer_dp_gradients_and_invariance() -> None:
    """Verify G3 Pairformer + Monotone DP exact -log_Z / ln(10) partition function & gradients."""
    torch.manual_seed(1)
    model = _make_v8(q0_arch="pairformer_monotone_dp", rfe_mode="exact_equilibrium_partition")
    pf = model.q0_pairformer_head
    assert pf is not None
    # Force open groove (kappa_raw = -3.0)
    with torch.no_grad():
        out_lin = pf.groove_geom_mlp[-1]
        assert isinstance(out_lin, torch.nn.Linear)
        out_lin.weight.zero_()
        out_lin.bias.copy_(torch.tensor([-3.0, -3.0, 0.0, 1.0, 1.0, 0.0, 0.0]))

    m = _dummy_mhc(allele="DR1", mhc_class=None)
    rows = [
        Observation(
            observation_id="p9",
            source="test",
            endpoint="ic50",
            peptide="PKYVKQNTL",
            mhc=(m,),
            value=100.0,
            qualifier="=",
            context=Context(),
        ),
        Observation(
            observation_id="p17",
            source="test",
            endpoint="ic50",
            peptide="AAAGPKYVKQNTLKLAT",
            mhc=(m,),
            value=50000.0,
            qualifier="=",
            context=Context(),
        ),
    ]
    model.train()
    model.zero_grad()
    out = model.forward_batch(rows, compute_receptors=False)
    kd_pred = out["binding"]["log10_kd"]
    b_kd = model.output_types.prior_bias("ic50", device=kd_pred.device, dtype=kd_pred.dtype)
    assert torch.allclose(kd_pred, b_kd + out["binding"]["boltzmann_fe"], atol=1e-4)
    loss = (kd_pred - torch.tensor([2.0, 4.7])).pow(2).mean()
    loss.backward()
    # Open-groove kappa_n / kappa_c are exact 0.0 (zero steric wall on PFRs) while DP emissions
    # receive full un-detached partition-function gradients!
    g_u_pf = out["binding"]["geom"]
    assert float(g_u_pf["kappa_n_u"].max().item()) == 0.0
    assert float(g_u_pf["kappa_c_u"].max().item()) == 0.0
    assert isinstance(pf.emission_head, torch.nn.Module)
    em_g = sum(
        p.grad.abs().sum().item() for p in pf.emission_head.parameters() if p.grad is not None
    )
    assert em_g > 0.0


def test_binding_mlp_readout_mode_no_double_decode_and_step0_parity() -> None:
    """Verify binding_mlp starts equal to split_linear and trains cleanly across all heads."""
    torch.manual_seed(2)
    m_lin = _make_v8(rfe_mode="occupancy_weighted_pocket_energy", readout_mode="split_linear")
    torch.manual_seed(2)
    m_mlp = _make_v8(rfe_mode="occupancy_weighted_pocket_energy", readout_mode="binding_mlp")
    m_mlp.load_state_dict(m_lin.state_dict(), strict=False)
    m_lin.eval()
    m_mlp.eval()

    m = _dummy_mhc()
    rows = [
        Observation(
            observation_id=f"r_{ep}",
            source="test",
            endpoint=ep,
            peptide="NLVPMVATV",
            mhc=(m,),
            value=10.0,
            qualifier="=",
            context=Context(),
        )
        for ep in ("ic50", "half_life", "tm", "koff", "kon")
    ]
    with torch.no_grad():
        o1 = m_lin.forward_batch(rows, compute_receptors=False)
        o2 = m_mlp.forward_batch(rows, compute_receptors=False)
    assert torch.allclose(o1["primary_values"], o2["primary_values"], atol=1e-5)

    m_mlp.train()
    m_mlp.zero_grad()
    o_tr = m_mlp.forward_batch(rows, compute_receptors=False)
    o_tr["primary_values"].pow(2).mean().backward()
    assert m_mlp.binding_readout_mlp is not None
    grad_sum = sum(
        p.grad.abs().sum().item()
        for p in m_mlp.binding_readout_mlp.parameters()
        if p.grad is not None
    )
    assert grad_sum > 0.0


def test_ms_biophys_protocol_pres_invariance_and_step1_cys_gradient() -> None:
    """Verify MSAssayLayer preserves exact Pres invariance while giving Step-1 Cys gradients."""
    torch.manual_seed(3)
    model = _make_v8(
        rfe_mode="occupancy_weighted_pocket_energy",
        use_ms_biophys_protocol=True,
    )
    m = _dummy_mhc()
    r_unalk = Observation(
        observation_id="c1",
        source="test",
        endpoint="elution_observation",
        peptide="CLGGLLTMV",
        mhc=(m,),
        value=1.0,
        context=Context(ms_assay={"alkylation_state": "unalkylated", "reduction_reagent": "none"}),
    )
    r_alk = Observation(
        observation_id="c2",
        source="test",
        endpoint="elution_observation",
        peptide="CLGGLLTMV",
        mhc=(m,),
        value=1.0,
        context=Context(
            ms_assay={
                "alkylation_state": "alkylated",
                "reduction_reagent": "tcep",
                "alkylation_timing": "post_elution",
            }
        ),
    )

    # 1. Exact Pres protocol invariance
    model.eval()
    with torch.no_grad():
        o_u = model.forward_batch([r_unalk], compute_receptors=False)
        o_a = model.forward_batch([r_alk], compute_receptors=False)
    assert torch.allclose(o_u["row_pres_mu"], o_a["row_pres_mu"], atol=1e-6)

    # 2. Direct non-zero Step-1 gradient into alkylation_state.unalkylated & reduction_reagent.tcep!
    model.train()
    model.zero_grad()
    out = model.forward_batch([r_unalk, r_alk], compute_receptors=False)
    loss = (out["row_obs_mu"][0] - (-1.0)).pow(2) + (out["row_obs_mu"][1] - 1.0).pow(2)
    loss.backward()
    assert model.ms_biophys_layer is not None
    w_unalk = model.ms_biophys_layer._weight_dict("alkylation_state")["unalkylated"]
    w_tcep = model.ms_biophys_layer._weight_dict("reduction_reagent")["tcep"]
    assert w_unalk.grad is not None and float(w_unalk.grad.abs().sum().item()) > 0.0
    assert w_tcep.grad is not None and float(w_tcep.grad.abs().sum().item()) > 0.0


def test_erap_precollation_parity_and_missing_flank_neutralization() -> None:
    """Verify CPU-precollated ERAP matches raw rows and neutralizes missing-flank shortcut."""
    torch.manual_seed(4)
    erap = MechanisticERAPModule()
    erap.eval()
    r_known = Observation(
        observation_id="k1",
        source="test",
        endpoint="elution_observation",
        peptide="NLVPMVATV",
        mhc=(),
        context=Context(source_n="KLMNPQ", source_c="RTVW"),
    )
    r_missing = Observation(
        observation_id="m1",
        source="test",
        endpoint="elution_observation",
        peptide="NLVPMVATV",
        mhc=(),
        context=Context(source_n="", n_terminus=False),
    )
    r_nterm = Observation(
        observation_id="n1",
        source="test",
        endpoint="elution_observation",
        peptide="NLVPMVATV",
        mhc=(),
        context=Context(source_n="", n_terminus=True),
    )
    rows = [r_known, r_missing, r_nterm]
    prepped = erap.prepare_batch_arrays_cpu(rows, pin_memory=False)
    k_raw = erap.compute_row_kinetics(rows, device=torch.device("cpu"), dtype=torch.float32)
    k_pre = erap.compute_row_kinetics(prepped, device=torch.device("cpu"), dtype=torch.float32)
    assert torch.allclose(k_raw["epitope_generation"], k_pre["epitope_generation"], atol=1e-6)
    assert k_pre["n_flank_unknown"].tolist() == [False, True, False]

    # Missing flank must use known_flank_log_pgen_ema (not 0.0!), while n_terminus keeps 0.0
    sc = erap.score_candidates(
        k_pre,
        cand_row_t=torch.tensor([0, 1, 2]),
        c_kd=torch.tensor([2.0, 2.0, 2.0]),
        kd_center=torch.tensor(3.0),
        c_endog=torch.tensor([1.0, 1.0, 1.0]),
        c_open_gate=torch.tensor([0.0, 0.0, 0.0]),
    )
    # Row 2 (true N-terminus, log(1)=0) > Row 1 (missing flank, ema=-0.35)!
    assert float(sc["delta_pres"][2].item()) > float(sc["delta_pres"][1].item()) + 0.05


def test_largen_v16_tcell_and_elution_evaluators() -> None:
    """Verify Large-N native T-cell macro-AUROC and unseen-study 1:99 elution evaluators."""
    torch.manual_seed(5)
    model = _make_v8(rfe_mode="exact_equilibrium_partition")
    m = _dummy_mhc()

    # 1. Native T-cell panel across 2 families
    tc_rows = []
    for fam in ("th1_cytokine", "tcr_binding"):
        for i in range(12):
            tc_rows.append(
                Observation(
                    observation_id=f"tc_{fam}_{i}",
                    source="test",
                    endpoint="tcell_response",
                    peptide=f"NLVPMVA{chr(65 + (i % 10))}V",
                    mhc=(m,),
                    value=1.0 if i < 6 else 0.0,
                    tcell_track=TCellTrack(family=fam, response="ifng", method="elispot"),
                    context=Context(),
                )
            )
    tc_res = evaluate_native_tcell_panel(model, tc_rows, batch_size=16)
    assert tc_res["n_families"] == 2
    assert tc_res["macro_auroc"] is not None
    assert set(tc_res["by_family"].keys()) == {"tcr_binding", "th1_cytokine"}

    # 2. Large-N unseen-study elution suite builder + evaluator
    elut_pos = [
        Observation(
            observation_id=f"el_{i}",
            source="test",
            endpoint="elution_observation",
            peptide=f"GL{chr(65 + (i % 20))}PMVATV",
            mhc=(m,),
            value=1.0,
            context=Context(),
        )
        for i in range(20)
    ]

    class _FakeOTF:
        default_proteome = "human"

        def _sample_uniform_proteome(
            self, _pk: str, lengths: tuple[int, ...], rng: object
        ) -> tuple:
            import random as _r

            assert isinstance(rng, _r.Random)
            aas = "ACDEFGHIKLMNPQRSTVWY"
            pep = "".join(rng.choice(aas) for _ in range(lengths[0]))
            return ("P0", pep, "", "", False, False)

    suite = build_v16_largen_elution_suite(
        elut_pos, _FakeOTF(), max_alleles=5, max_pos_per_allele=16, min_pos_per_allele=10, k_neg=15
    )
    assert len(suite) == 1
    assert len(suite[0]["positives"]) == 16
    assert len(suite[0]["decoys"]) == 16 * 15
    el_res = evaluate_largen_elution_suite(model, suite, batch_size=64)
    assert el_res["n_alleles"] == 1
    assert el_res["n_pos"] == 16
    assert el_res["ppv_1to99_pres"] is not None
    assert el_res["auroc_pres"] is not None


def test_multiallele_bag_agg_logsumexp_monotonicity_and_deconvolution_panel() -> None:
    """Verify physical additive logsumexp bag aggregation, Noisy-OR stability, and predict_panel."""
    import random as _r

    from presto.models.presto_v8 import _aggregate_allele_bag_logits
    from presto.training.isolated_assay_eval import (
        build_v16_multiallele_elution_suite,
        evaluate_multiallele_elution_suite,
    )

    # 1. Exact unit-level math on _aggregate_allele_bag_logits
    scores = torch.tensor([4.0, -6.0, -6.0, -6.0, -6.0, -6.0], requires_grad=True)
    seg = torch.zeros(6, dtype=torch.long)
    cnt = torch.tensor([6.0])

    bag_lme, _ = _aggregate_allele_bag_logits(scores, seg, 1, cnt, "logmeanexp")
    bag_lse, w_lse = _aggregate_allele_bag_logits(scores, seg, 1, cnt, "logsumexp")
    bag_nor, w_nor = _aggregate_allele_bag_logits(scores, seg, 1, cnt, "noisy_or")

    # logmeanexp suffers -log(6) = -1.7918 penalty; logsumexp & noisy_or preserve ~+4.00!
    assert abs(float(bag_lme.item()) - (4.0 - math.log(6.0))) < 1e-3
    assert abs(float(bag_lse.item()) - 4.0) < 1e-3
    assert float(bag_nor.item()) > 4.0 and math.isfinite(float(bag_nor.item()))
    assert float(w_lse[0].item()) > 0.999 and abs(float(w_lse.sum().item()) - 1.0) < 1e-5
    assert float(w_nor[0].item()) > 0.99

    # Exact gradient check: d(logsumexp)/d(s_a) == w_a
    bag_lse.sum().backward()
    assert scores.grad is not None
    assert torch.allclose(scores.grad, w_lse.detach(), atol=1e-5)

    # Noisy-OR numerical stability at extremes [-20, +20]
    for extreme_v in (-20.0, -5.0, 0.0, 5.0, 20.0):
        ex_s = torch.tensor([extreme_v, extreme_v - 2.0])
        ex_b, ex_w = _aggregate_allele_bag_logits(
            ex_s, torch.zeros(2, dtype=torch.long), 1, torch.tensor([2.0]), "noisy_or"
        )
        assert torch.isfinite(ex_b).all() and torch.isfinite(ex_w).all()
        assert abs(float(ex_w.sum().item()) - 1.0) < 1e-5

    # 2. End-to-end PrestoV8 monotonicity & predict_panel per-allele deconvolution
    torch.manual_seed(7)
    cfg = PrestoV8Config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        q0_arch="sliding_softpocket_fixed",
        register_free_energy_mode="exact_equilibrium_partition",
        bag_agg_mode="logsumexp",
        direct_pocket_bilinear=True,
        direct_bilinear_rank=8,
        use_dual_processing=True,
        dedicated_ms_encoder=True,
        groove_grid_mode="binding_groove",
        use_streamlined_groove_surface=True,
    )
    model = PrestoV8(cfg)
    model.eval()
    m1 = _dummy_mhc()
    m2 = MHCInput(
        mhc_class="I",
        groove1="GSHSMRYFYTAVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASPRMAPRAPWIEQEGPEYWDRNTQIFKTNTQTYRESLRNLRGYYNQSEA",
        groove2="GSHTLQSMYGCDVGPDGRLLRGHDQYAYDGKDYIALNEDLRSWTAADTAAQITQRKWEAAREAEQRRAYLEGECVEWLRRYLENGKDKLE",
        grooves_on_same_chain=True,
        provenance={"allele": "HLA-B*07:02"},
    )
    m3 = MHCInput(
        mhc_class="I",
        groove1="GSHSMRYFDTAVSRPGRGEPRFISVGYVDDTQFVRFDSDAASPRGEPRAPWVEQEGPEYWDRETQKYKRQAQADRVSLRNLRGYYNQSED",
        groove2="GSHTLQWMYGCDLGPDGRLLRGYDQSAYDGKDYIALNEDLRSWTAADTAAQITQRKWEAAREAEQWRAYLEGTCVEWLRRYLENGKETLQ",
        grooves_on_same_chain=True,
        provenance={"allele": "HLA-C*07:02"},
    )
    r_single = Observation(
        observation_id="s1",
        source="test",
        endpoint="elution_observation",
        peptide="NLVPMVATV",
        mhc=(m1,),
        value=1.0,
        context=Context(),
    )
    r_multi = Observation(
        observation_id="m3",
        source="test",
        endpoint="elution_observation",
        peptide="NLVPMVATV",
        mhc=(m1, m2, m3),
        value=1.0,
        context=Context(),
    )
    with torch.no_grad():
        out = model.forward_batch([r_single, r_multi], compute_receptors=False)
        # Strict monotonicity: adding m2 & m3 can NEVER reduce presentation under logsumexp!
        assert float(out["row_pres_mu"][1].item()) >= float(out["row_pres_mu"][0].item()) - 1e-5
        # Exact post-IP additive MS factorization
        assert torch.allclose(out["row_obs_mu"], out["row_pres_mu"] + out["ms_det_mu"], atol=1e-5)
        panels = model.predict_panel([r_multi])
    p0 = panels[0]
    assert "alleles" in p0 and len(p0["alleles"]) == 3
    assert "deconvolution" in p0 and p0["deconvolution"]["n_alleles"] == 3
    assert p0["deconvolution"]["bag_agg_mode"] == "logsumexp"
    w_sum = sum(float(a["presentation_responsibility"].item()) for a in p0["alleles"])
    assert abs(w_sum - 1.0) < 1e-5
    kds = torch.stack([a["canonical_log10_kd"][0].float() for a in p0["alleles"]])
    ln10 = math.log(10.0)
    expected_bag_kd = float((-torch.logsumexp(-ln10 * kds, dim=0) / ln10).item())
    assert abs(float(p0["deconvolution"]["bag_log10_kd"].item()) - expected_bag_kd) < 1e-4

    # 3. Multi-allele v16 elution suite builder & evaluator
    ma_pos = [
        Observation(
            observation_id=f"ma_{i}",
            source="test",
            endpoint="elution_observation",
            peptide=f"GL{chr(65 + (i % 20))}PMVATV",
            mhc=(m1, m2, m3),
            value=1.0,
            context=Context(),
        )
        for i in range(18)
    ]

    class _FakeOTFMA:
        default_proteome = "human"

        def _sample_uniform_proteome(
            self, _pk: str, lengths: tuple[int, ...], rng: _r.Random
        ) -> tuple:
            aas = "ACDEFGHIKLMNPQRSTVWY"
            pep = "".join(rng.choice(aas) for _ in range(lengths[0]))
            return ("P0", pep, "", "", False, False)

    ma_suite = build_v16_multiallele_elution_suite(
        ma_pos, _FakeOTFMA(), max_bags=4, max_pos_per_bag=15, min_pos_per_bag=10, k_neg=15
    )
    assert len(ma_suite) == 1
    ma_res = evaluate_multiallele_elution_suite(model, ma_suite, batch_size=32)
    assert ma_res["n_bags"] == 1
    assert ma_res["ppv_1to99_pres"] is not None
    assert ma_res["mean_top1_allele_resp"] is not None
    assert "HLA-B" in ma_res["locus_resp_share"] and "HLA-C" in ma_res["locus_resp_share"]


def test_shared_bank_round_robin_multiallele_hard_decoys_and_logsumexp_parity() -> None:
    """Verify round-robin hard-decoy allocation across ALL bag alleles + exact logsumexp parity."""
    import random as _r

    from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler
    from presto.training.shared_bank_negatives import BankDecoyEntry, SharedBankNegativeEngine

    torch.manual_seed(9)
    cfg = PrestoV8Config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        q0_arch="sliding_softpocket_fixed",
        bag_agg_mode="logsumexp",
        dedicated_ms_encoder=True,
        groove_grid_mode="binding_groove",
        use_streamlined_groove_surface=True,
    )
    model = PrestoV8(cfg)
    model.eval()

    # Build tiny in-memory OTF sampler
    otf = OnTheFlyElutionDecoySampler(
        proteins_by_id={
            f"P{k}": (
                "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"
                f"M{chr(65 + (k % 20))}KLVQSTPRVWYACDEFGHIKLMNPQ"
            )
            for k in range(40)
        },
        k_uniform=4,
        k_same_protein=0,
        k_hard=0,
        class1_lengths=(9,),
        mirror_parent_flank_missingness=True,
        apply_to_all_elution_positives=True,
    )
    eng = SharedBankNegativeEngine(
        otf, k_neg=12, k_hard=8, bank_size_per_class=24, n_disjoint_sets=4
    )

    # 4 distinct Class I alleles in one bag
    alleles = [
        MHCInput(
            mhc_class="I",
            groove1=f"{chr(65 + k)}{_G1_DEFAULT[1:]}",
            groove2=_G2_DEFAULT,
            grooves_on_same_chain=True,
        )
        for k in range(4)
    ]
    # Populate 6 distinct hard decoys per allele (prefixed by allele index!)
    updates = {}
    for k, m in enumerate(alleles):
        ak = (m.groove1, m.groove2, m.grooves_on_same_chain)
        updates[ak] = [
            BankDecoyEntry(
                peptide=f"{'ACDF'[k]}{'GHKMNP'[j]}LVPMVAT",
                il_key=f"{'ACDF'[k]}{'GHKMNP'[j]}LVPMVAT".replace("I", "L"),
                source_n="AAA",
                source_c="DDD",
                n_terminus=False,
                c_terminus=False,
                protein_id=f"H{k}_{j}",
                species="human",
            )
            for j in range(6)
        ]
    eng.hard_cache.push_allele_hits(updates)

    pos_row = Observation(
        observation_id="ma_pos",
        source="test",
        endpoint="elution_observation",
        peptide="NLVPMVATV",
        mhc=tuple(alleles),
        value=1.0,
        context=Context(source_n="AAA", source_c="DDD"),
    )
    sb = eng.build_collated_bank([pos_row], model, _r.Random(42), step=1, training=False)
    assert sb is not None
    # Check that all 4 alleles contributed hard decoys (2 each -> 8 total, NOT 8 from allele 0!)
    hard_mask = sb.pos_neg_is_hard[0].tolist()
    assert sum(1 for x in hard_mask if x) == 8
    # Identify which allele-prefixed hard decoys made it into unique_decoys
    hard_prefixes = {e.peptide[0] for e in sb.unique_decoys if e.peptide.endswith("LVPMVAT")}
    assert hard_prefixes == {"A", "C", "D", "F"}, (
        f"Expected balanced round-robin hard decoys across all 4 alleles, got {hard_prefixes}"
    )

    # Check exact forward_shared_bank_decoys vs. forward_batch parity under logsumexp!
    with torch.no_grad():
        main_out = model.forward_batch(
            [pos_row], compute_receptors=False, return_shared_bank_cache=True
        )
        sb_out = model.forward_shared_bank_decoys(sb, main_out=main_out)
        # Reconstruct the first 3 negative rows explicitly and compare!
        for j in range(3):
            dms_i = int(sb.pos_neg_dms_idx[0, j].item())
            dec_e = sb.unique_decoys[int(sb.dms_decoy_idx[dms_i].item())]
            neg_obs = Observation(
                observation_id=f"ref_neg_{j}",
                source="test",
                endpoint="elution_observation",
                peptide=dec_e.peptide,
                mhc=tuple(alleles),
                value=0.0,
                context=Context(
                    source_n=dec_e.source_n,
                    source_c=dec_e.source_c,
                    n_terminus=dec_e.n_terminus,
                    c_terminus=dec_e.c_terminus,
                ),
            )
            ref_out = model.forward_batch([neg_obs], compute_receptors=False)
            assert (
                abs(
                    float(sb_out["neg_pres_logits"][0, j].item())
                    - float(ref_out["row_pres_mu"][0].item())
                )
                < 1e-4
            )
            assert (
                abs(
                    float(sb_out["neg_obs_logits"][0, j].item())
                    - float(ref_out["row_obs_mu"][0].item())
                )
                < 1e-4
            )


def test_aimd_latches_max_safe_cap_on_high_vram_shrink() -> None:
    """AIMD must latch max_safe_cap when shrinking micro_cap on high VRAM to prevent ping-pong."""
    from presto.training.train_v6 import AdaptiveMicrobatchController

    ctrl = AdaptiveMicrobatchController(
        initial_cap=11776,
        min_cap=256,
        max_cap=16384,
        step_align=32,
        target_low=0.78,
        target_high=0.92,
        probe_interval=2,
        sb_skip_ckpt_budget=0,
        sb_skip_ckpt_max=0,
    )
    # Single-chunk step exceeds 92% VRAM -> shrinks micro_cap & latches max_safe_cap
    cap1 = ctrl.on_step_ok(peak_vram_gb=75.0, total_vram_gb=79.2, batch_rows=11460, micro_batches=1)
    assert cap1 < 11776
    assert ctrl.max_safe_cap == cap1
    # Subsequent low-VRAM 2-chunk steps must NOT ping-pong back to 11776!
    for _ in range(10):
        cap_next = ctrl.on_step_ok(
            peak_vram_gb=46.0, total_vram_gb=79.2, batch_rows=11460, micro_batches=2
        )
        assert cap_next == cap1


def test_cached_groove_coords_support_training_after_inference() -> None:
    from unittest.mock import patch

    from presto.models import binding_interfaces

    slots = (("HALF1", 5), ("HALF2", 70))
    device = torch.device("cpu")
    coords = binding_interfaces.build_imgt_groove_coords
    with patch.dict(binding_interfaces._GROOVE_COORDS_TENSOR_CACHE, clear=True):
        for dtype in (torch.float32, torch.float64):
            with torch.inference_mode():
                first = coords(2, slots, device=device, dtype=dtype)
            cached = coords(2, slots, device=device, dtype=dtype)
            assert first is cached
            weight = torch.ones(5, 1, dtype=dtype, requires_grad=True)
            (cached @ weight).sum().backward()
            torch.testing.assert_close(weight.grad, cached.sum(0).unsqueeze(1))


def test_pres_kd_nonbinder_cap_and_separate_nk_peptide_attention_and_cached_coords() -> None:
    """Verify non-binder Kd saturation, peptide-sensitive NK head, and cached IMGT coords."""
    from presto.models.binding_interfaces import build_imgt_groove_coords

    # 1. Cached IMGT groove coords return identical cached tensor without re-allocating
    slots = (("HALF1", "5"), ("HALF1", "65"), ("HALF2", "10"), ("HALF2", "70"))
    c1 = build_imgt_groove_coords(4, slots, device=torch.device("cpu"), dtype=torch.float32)
    c2 = build_imgt_groove_coords(4, slots, device=torch.device("cpu"), dtype=torch.float32)
    assert c1 is c2 and c1.shape == (4, 5)

    # 2. Smooth non-binder Kd cap (5.0) keeps >99% live slope on binders while saturating >5.0
    kd_test = torch.tensor([1.0, 2.7, 3.7, 5.0, 6.5], requires_grad=True)
    kd_eff = 5.0 - 0.5 * torch.nn.functional.softplus(2.0 * (5.0 - kd_test))
    kd_eff.sum().backward()
    assert kd_test.grad is not None
    assert float(kd_test.grad[0].item()) > 0.999  # 10 nM binder
    assert float(kd_test.grad[1].item()) > 0.985  # 500 nM binder
    assert float(kd_test.grad[4].item()) < 0.06  # 3 mM non-binder saturated!

    # 3. Separate NK head reads peptide P5/P6/P8 residues while respecting detach_q5_upstream!
    torch.manual_seed(11)
    cfg = PrestoV8Config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        q0_arch="sliding_softpocket_fixed",
        register_free_energy_mode="exact_equilibrium_partition",
        bag_agg_mode="logsumexp",
        pres_kd_nonbinder_cap=5.0,
        separate_nk_head=True,
        detach_q5_upstream=True,
        dedicated_ms_encoder=True,
        groove_grid_mode="binding_groove",
        use_streamlined_groove_surface=True,
    )
    model = PrestoV8(cfg)
    model.train()
    m = _dummy_mhc(allele="HLA-E*01:03")
    r1 = Observation(
        observation_id="nk1",
        source="test",
        endpoint="pmhc_quantity:nk_klrc1_klrd1",
        peptide="VMAPRTLVL",
        mhc=(m,),
        value=10.0,
        context=Context(),
    )
    r2 = Observation(
        observation_id="nk2",
        source="test",
        endpoint="pmhc_quantity:nk_klrc1_klrd1",
        peptide="VMAPRTLLL",
        mhc=(m,),
        value=1.0,
        context=Context(),
    )
    out = model.forward_batch([r1, r2], compute_receptors=True)
    assert out["primary_values"].shape == (2,)
    assert (
        abs(float(out["primary_values"][0].item()) - float(out["primary_values"][1].item())) > 1e-6
    )
    model.zero_grad()
    (out["primary_values"][0] - out["primary_values"][1]).pow(2).backward()
    assert model.nk_pep_proj is not None and model.nk_pep_proj.weight.grad is not None
    assert float(model.nk_pep_proj.weight.grad.abs().sum().item()) > 0.0
    assert model.nk_binding_out_emb is not None and model.nk_binding_out_emb.grad is not None
    assert float(model.nk_binding_out_emb.grad.abs().sum().item()) > 0.0
    # Verify detach_q5_upstream: binding head receives ZERO grad from NK loss!
    assert model.q0_sliding_head is not None
    bind_grad = sum(
        float(p.grad.abs().sum().item())
        for p in model.q0_sliding_head.parameters()
        if p.grad is not None
    )
    assert bind_grad == 0.0


def test_langmuir_occupancy_presentation_physics_and_param_groups() -> None:
    """Verify competitive Langmuir/Hill occupancy + learnable background floor in nM space."""
    from presto.training.train_v8 import build_v8_param_groups

    torch.manual_seed(17)
    cfg = PrestoV8Config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        q0_arch="sliding_softpocket_fixed",
        register_free_energy_mode="exact_equilibrium_partition",
        bag_agg_mode="logsumexp",
        presentation_binding_model="langmuir_occupancy",
        loading_half_max_kd_nm_init=500.0,
        separate_nk_head=True,
        detach_q5_upstream=True,
        dedicated_ms_encoder=True,
        groove_grid_mode="binding_groove",
        use_streamlined_groove_surface=True,
        recog_supply_anchor=True,
    )
    model = PrestoV8(cfg)
    assert model.presentation_background_floor_logit is not None
    assert model.presentation_basal_logit is not None

    # Check exact biophysical limits in nM space across 1 nM -> 1,000,000 nM
    kd_nm = torch.tensor([1.0, 10.0, 500.0, 5000.0, 500000.0], dtype=torch.float32)
    log10_kd = torch.log10(kd_nm).detach().requires_grad_(True)
    logits, kd_center, _ = model._compute_binding_loading_logit(log10_kd, dtype=torch.float32)
    assert abs(10.0 ** float(kd_center.item()) - 500.0) < 1e-2
    # Monotonically decreasing with Kd
    assert bool((logits[:-1] > logits[1:]).all().item())
    logits.sum().backward()
    assert log10_kd.grad is not None
    g = log10_kd.grad.abs()
    # Live slope at 500 nM & 5,000 nM; naturally attenuated at 1 nM (occ->1) and 500k nM (bg floor)
    assert float(g[2].item()) > 1.0
    assert float(g[3].item()) > 1.0
    assert float(g[0].item()) < 0.05 * float(g[2].item())
    assert float(g[4].item()) < 0.40 * float(g[2].item())

    # Verify gradients reach all 4 learnable biophysical scalars during forward_batch
    model.zero_grad()
    m = _dummy_mhc(allele="HLA-A*02:01")
    obs = [
        Observation(
            observation_id="el1",
            source="test",
            endpoint="elution_observation",
            peptide="GILGFVFTL",
            mhc=(m,),
            value=1.0,
            context=Context(),
        ),
        Observation(
            observation_id="el2",
            source="test",
            endpoint="elution_observation",
            peptide="DDDDDDDDD",
            mhc=(m,),
            value=0.0,
            context=Context(),
        ),
    ]
    out = model.forward_batch(obs, compute_receptors=False)
    loss = (out["row_pres_mu"][0] - 1.0).pow(2) + (out["row_pres_mu"][1] + 4.0).pow(2)
    loss.backward()
    for pname in (
        "pres_kd_center",
        "pres_kd_slope_raw",
        "presentation_background_floor_logit",
        "presentation_basal_logit",
    ):
        p = getattr(model, pname)
        assert p is not None and p.grad is not None and torch.isfinite(p.grad).all()
        assert float(p.grad.abs().item()) > 0.0

    # Verify plain-English nM summary & scalar optimizer group routing
    phys = model.presentation_physics_summary()
    assert phys["presentation_binding_model"] == "langmuir_occupancy"
    assert abs(float(phys["loading_half_max_kd_nm"]) - 500.0) < 1.0
    assert abs(float(phys["loading_hill_exponent"]) - 1.0) < 0.05
    assert 0.001 < float(phys["presentation_background_floor"]) < 0.02
    assert float(phys["implied_background_transition_kd_nm"]) > 10_000.0

    groups = build_v8_param_groups(model, lr=1e-3, scalar_lr_mult=4.0)
    by_id = {id(p): grp for grp in groups for p in grp["params"]}
    for pname in ("presentation_background_floor_logit", "presentation_basal_logit"):
        grp = by_id[id(getattr(model, pname))]
        assert grp["group_tag"] == "scalar"
        assert grp["weight_decay"] == 0.0
        assert abs(float(grp["lr"]) - 4e-3) < 1e-9

    # Also verify exact two-state nonspecific_binding_kd_nm in nM on linear mode
    cfg_ns = PrestoV8Config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        q0_arch="sliding_softpocket_fixed",
        presentation_binding_model="linear",
        nonspecific_binding_kd_nm=100_000.0,
        groove_grid_mode="binding_groove",
        use_streamlined_groove_surface=True,
    )
    m_ns = PrestoV8(cfg_ns)
    lk = torch.tensor([1.0, 2.7, 6.5], requires_grad=True)
    lo, _, _ = m_ns._compute_binding_loading_logit(lk, dtype=torch.float32)
    lo.sum().backward()
    assert lk.grad is not None
    assert float(lk.grad[0].abs().item()) > 1.4
    assert float(lk.grad[2].abs().item()) < 0.08


def test_cached_rope_and_arange_support_training_after_inference() -> None:
    """Verify cached RoPE (cos, sin) and arange tensors work cleanly in training after eval."""
    from unittest.mock import patch

    from presto.models import binding_interfaces

    device = torch.device("cpu")
    with (
        patch.dict(binding_interfaces._ROPE_COS_SIN_CACHE, clear=True),
        patch.dict(binding_interfaces._ARANGE_CACHE, clear=True),
    ):
        for dtype in (torch.float32, torch.bfloat16):
            x_inf = torch.randn(2, 4, 15, 16, device=device, dtype=dtype)
            lens = torch.tensor([9, 15], device=device, dtype=torch.long)
            with torch.inference_mode():
                y_inf = binding_interfaces.apply_rope_1d(x_inf)
                f_inf = binding_interfaces.compute_dual_terminus_features(lens, 15, dtype=dtype)
            assert y_inf.shape == x_inf.shape and f_inf.shape == (2, 15, 7)

            # Reuse same cached entries in training with real trainable weights
            x_tr = torch.randn(2, 4, 15, 16, device=device, dtype=dtype, requires_grad=True)
            w_rope = torch.ones(16, 1, device=device, dtype=dtype, requires_grad=True)
            y_tr = binding_interfaces.apply_rope_1d(x_tr)
            (y_tr @ w_rope).sum().backward()
            assert x_tr.grad is not None and torch.isfinite(x_tr.grad).all()
            assert w_rope.grad is not None and torch.isfinite(w_rope.grad).all()

            w_dt = torch.ones(7, 1, device=device, dtype=dtype, requires_grad=True)
            f_tr = binding_interfaces.compute_dual_terminus_features(lens, 15, dtype=dtype)
            (f_tr @ w_dt).sum().backward()
            assert w_dt.grad is not None and torch.isfinite(w_dt.grad).all()

            # Verify numerical parity with explicit uncached RoPE formula (fp32)
            if dtype == torch.float32:
                inv_freq = torch.exp(
                    -math.log(10000.0) * torch.arange(8, dtype=torch.float32) / 8.0
                )
                ang = torch.arange(15, dtype=torch.float32).unsqueeze(1) * inv_freq.unsqueeze(0)
                cos_ref = ang.cos().view(1, 1, 15, 8)
                sin_ref = ang.sin().view(1, 1, 15, 8)
                xe, xo = x_inf[..., 0::2], x_inf[..., 1::2]
                ref = torch.stack((xe * cos_ref - xo * sin_ref, xe * sin_ref + xo * cos_ref), -1)
                torch.testing.assert_close(y_inf, ref.flatten(-2), atol=1e-6, rtol=1e-6)


def test_v2_pmhc_recurring_threshold_censoring_and_cache_key(tmp_path) -> None:
    """Verify scale-invariant v2 panel censoring catches spikes, rejects grids, and bumps cache."""
    import pyarrow as pa

    from presto.data.hitlist_v2_cache import compute_hitlist_v2_cache_key
    from presto.data.hitlist_v2_loader import HitlistV2LoadPolicy
    from presto.data.measurement_curation import screen_v2_pmhc_censoring

    # Panel A (continuous): 10 exact rows clamped at 77,830 nM ceiling + 10 clamped at 1.0 nM floor
    # + 20 unique continuous binders + 2 explicit '>' at 77,830 nM (must stay '>')
    # Panel B (quantized grid): 10 rows at each of 8 rounded values (must NOT be censored!)
    rows: list[tuple[str, str, list[int], str, float, str, str, str, str, str, str]] = []
    for _ in range(10):
        rows.append(
            ("stA", "I", [1], "ic50", 77830.0, "=", "nM", "AAAAAAAAA", "purified", "comp", "radio")
        )
    for _ in range(2):
        rows.append(
            ("stA", "I", [1], "ic50", 77830.0, ">", "nM", "AAAAAAAAA", "purified", "comp", "radio")
        )
    for _ in range(10):
        rows.append(
            ("stA", "I", [1], "ic50", 1.0, "=", "nM", "AAAAAAAAA", "purified", "comp", "radio")
        )
    for i in range(20):
        rows.append(
            (
                "stA",
                "I",
                [1],
                "ic50",
                5.3 + i * 113.7,
                "=",
                "nM",
                "AAAAAAAAA",
                "purified",
                "comp",
                "radio",
            )
        )
    for v_grid in (100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0, 50000.0):
        for _ in range(8):
            rows.append(
                (
                    "stGrid",
                    "II",
                    [2],
                    "ic50",
                    v_grid,
                    "=",
                    "nM",
                    "AAAAAAAAAAAAAAA",
                    "purified",
                    "comp",
                    "fluor",
                )
            )
    tbl = pa.table(
        {
            "study_id": [r[0] for r in rows],
            "mhc_class": [r[1] for r in rows],
            "mhc_ids": [r[2] for r in rows],
            "endpoint": [r[3] for r in rows],
            "value": [r[4] for r in rows],
            "qualifier": [r[5] for r in rows],
            "unit": [r[6] for r in rows],
            "peptide": [r[7] for r in rows],
            "assay_preparation": [r[8] for r in rows],
            "assay_mechanism": [r[9] for r in rows],
            "assay_detector": [r[10] for r in rows],
        }
    )
    updated, summary = screen_v2_pmhc_censoring(tbl)
    assert summary["upgraded_ceilings"] == 10
    assert summary["upgraded_floors"] == 10
    assert summary["conflicts_skipped"] == 0
    quals = updated["qualifier"].to_pylist()
    raw_quals = updated["raw_qualifier"].to_pylist()
    # Panel A ceilings -> '>=', explicit '>' unchanged, floors -> '<=', binders -> '='
    assert all(q == ">=" for q in quals[0:10])
    assert all(q == "=" for q in raw_quals[0:10])
    assert all(q == ">" for q in quals[10:12])
    assert all(q == "<=" for q in quals[12:22])
    assert all(q == "=" for q in quals[22:42])
    # Quantized Panel B completely untouched
    assert all(q == "=" for q in quals[42:])

    # Cache key distinguishes infer_panel_censoring=True vs False
    (tmp_path / "manifest.json").write_text('{"schema_version": 8}', encoding="utf-8")
    k_on = compute_hitlist_v2_cache_key(
        tmp_path, HitlistV2LoadPolicy(splits=("train",), infer_panel_censoring=True)
    )
    k_off = compute_hitlist_v2_cache_key(
        tmp_path, HitlistV2LoadPolicy(splits=("train",), infer_panel_censoring=False)
    )
    assert k_on is not None and k_off is not None and k_on != k_off


def test_nk_il_holdout_zero_overlap_between_primary_and_indirect_samplers() -> None:
    """Verify I/L-collapsed NK train/val holdout has exact 0 overlap across loaders."""
    import pyarrow as pa

    from presto.data.hitlist_v2_loader import HitlistV2LoadPolicy, _apply_v2_il_holdout_filter

    peps = [f"VMAPRTL{a}{b}" for a in "ACDEFGHIKLMNPQRSTVWY" for b in "ACDEFGHIKLMNPQRSTVWY"]
    tbl = pa.table({"peptide": peps, "split": ["train"] * len(peps)})
    pol = HitlistV2LoadPolicy(il_holdout_modalities=("nk_receptor_binding",), il_holdout_val_mod=10)
    tr = _apply_v2_il_holdout_filter(
        tbl, modality="nk_receptor_binding", canon_splits={"train"}, policy=pol
    )
    va = _apply_v2_il_holdout_filter(
        tbl, modality="nk_receptor_binding", canon_splits={"validation"}, policy=pol
    )
    tr_raw = set(tr["peptide"].to_pylist())
    va_raw = set(va["peptide"].to_pylist())
    tr_il = {p.upper().replace("I", "L") for p in tr_raw}
    va_il = {p.upper().replace("I", "L") for p in va_raw}
    assert len(tr_il) > 0 and len(va_il) > 0
    assert len(tr_il & va_il) == 0
    # Equivalent I/L peptides must land in the exact same split
    assert ({"VMAPRTLIL", "VMAPRTLLL"} <= tr_raw) or ({"VMAPRTLIL", "VMAPRTLLL"} <= va_raw)
    assert len(tr) + len(va) == len(tbl)
