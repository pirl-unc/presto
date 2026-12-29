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
