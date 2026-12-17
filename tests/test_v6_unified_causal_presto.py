"""Comprehensive verification for PrestoV6: zero-sidecar 6-module pan-class pan-species DAG."""

from __future__ import annotations

import math

import pytest
import torch

from presto.data.ectodomain import ReceptorInput, resolve_mhc
from presto.data.hitlist_v6_adapter import (
    adapt_curated_tcell_rows,
    adapt_multispecies_elution_rows,
    adapt_proteasome_or_mapp_rows,
    adapt_proteometools_ms1_rows,
)
from presto.data.modular import (
    Component,
    Context,
    ContextAssertion,
    Exposure,
    MHCInput,
    Observation,
)
from presto.models.mhc_trafficking import TRAFFICKING_ROUTES
from presto.models.presto_v6 import PrestoV6, PrestoV6Config
from presto.training.famo import FAMOBalancer
from presto.training.train_v6 import train_step_v6

_LN2_OVER_60_LOG10 = math.log10(math.log(2.0) / 60.0)


def _mini_v6_cfg() -> PrestoV6Config:
    return PrestoV6Config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        pocket_rank=8,
        pocket_hidden=32,
        apc_dim=16,
    )


def test_v6_zero_sidecar_architecture_and_param_budget():
    m = PrestoV6(PrestoV6Config())  # full production d_model=256, n_layers=4!
    top_names = [name for name, _ in m.named_children()]
    assert top_names == [
        "encoder",
        "groove_physics",
        "processing_flux",
        "loading_surface",
        "ms_observation",
        "effector_tcell",
    ]
    n_params = sum(p.numel() for p in m.parameters())
    # Dramatically cleaner than legacy Presto's 13.08M params across 57 top-level modules
    assert 4_000_000 < n_params < 8_500_000


def test_v6_strict_causal_isolation_q0_q1_q2_q3_q4_q5():
    torch.manual_seed(7)
    model = PrestoV6(_mini_v6_cfg()).eval()
    a02 = resolve_mhc("HLA-A*02:01")

    row_wt = Observation(
        observation_id="wt",
        endpoint="elution_observation",
        source="ms",
        peptide="NLVPMVATV",
        mhc=(a02,),
        context=Context(
            source_n="ACDEFGH",
            source_c="IKLMNPQ",
            delivery="endogenous",
            ms_assay={"alkylation_state": "alkylated"},
        ),
        provenance={"disease": "melanoma"},
        split="validation",
    )
    row_morozov = Observation(
        observation_id="morozov_perturbed",
        endpoint="elution_observation",
        source="ms",
        peptide="NLVPMVATV",
        mhc=(a02,),
        context=Context(
            source_n="WWWWWWW",
            source_c="YYYYYYY",
            delivery="peptide",
            source_expression=500.0,
            source_expression_unit="tpm",
            source_localization="er_lumen_signal",
            components={"TAP1": Component(state="lost")},
            cytokines={"IFNG": Exposure(state="present")},
            processing_pathways={
                "cytosolic_proteasome": ContextAssertion("absent"),
                "tap_transport": ContextAssertion("absent"),
                "erap_trimming": ContextAssertion("absent"),
                "plc_tapasin": ContextAssertion("absent"),
                "tapbpr": ContextAssertion("present"),
            },
            ms_assay={"alkylation_state": "unalkylated"},
        ),
        provenance={"disease": "healthy"},
        split="validation",
    )
    row_wt_clean = Observation(
        observation_id="wt_clean",
        endpoint="elution_observation",
        source="ms",
        peptide="NLVPMVATV",
        mhc=(a02,),
        context=Context(),
        provenance={"disease": "totally_different_provenance"},
        split="validation",
    )

    with torch.no_grad():
        p_wt, p_mor, p_clean = model(
            [row_wt, row_morozov, row_wt_clean],
            receptors=("CD8", "CD4", "coreceptor_independent"),
        )

    assert p_wt.q0_biophysics is not None and p_mor.q0_biophysics is not None
    # 1. Q0 strict causal isolation: identical across flanks, APC KO, cytokines, delivery, MS!
    for key in ("log10_kd", "log10_koff", "log10_kon", "log10_half_life", "tm", "td50"):
        assert abs(float(p_wt.q0_biophysics[key]) - float(p_mor.q0_biophysics[key])) < 1e-6
    for ep, val in p_wt.q0_biophysics["binding_assays"].items():
        assert abs(float(val) - float(p_mor.q0_biophysics["binding_assays"][ep])) < 1e-6

    # 2. Exact physical kinetic coupling: K_d = k_off / k_on and t_1/2 = ln(2) / k_off
    kd_calc = float(p_wt.q0_biophysics["log10_koff"]) - float(p_wt.q0_biophysics["log10_kon"]) + 9.0
    assert float(p_wt.q0_biophysics["log10_kd"]) == pytest.approx(kd_calc, abs=1e-5)
    hl_calc = _LN2_OVER_60_LOG10 - float(p_wt.q0_biophysics["log10_koff"])
    assert float(p_wt.q0_biophysics["log10_half_life"]) == pytest.approx(hl_calc, abs=1e-5)

    # 3. Q1 exogenous bypass (exact 0.0) & WT zero-invariance (asinh(0) == 0)
    assert p_mor.q1_peptide_availability is not None
    assert float(p_mor.q1_peptide_availability["log_j_avail"]) == pytest.approx(0.0, abs=1e-6)
    assert p_clean.q1_peptide_availability is not None
    assert float(p_clean.q1_peptide_availability["apc_state"].abs().max()) == pytest.approx(
        0.0, abs=1e-6
    )

    # 4. Q2 trafficking simplex sums to 1.0 & shifts off er_plc under Morozov TAP/PLC absence
    assert p_wt.q2_loading_trafficking is not None and p_mor.q2_loading_trafficking is not None
    tr_wt = p_wt.q2_loading_trafficking["trafficking_routes"]
    tr_mor = p_mor.q2_loading_trafficking["trafficking_routes"]
    assert set(tr_wt.keys()) == set(TRAFFICKING_ROUTES)
    assert sum(float(v) for v in tr_wt.values()) == pytest.approx(1.0, abs=1e-5)
    assert sum(float(v) for v in tr_mor.values()) == pytest.approx(1.0, abs=1e-5)
    assert float(tr_mor["er_plc"]) < float(tr_wt["er_plc"])
    assert float(tr_mor["non_er_tapbpr"]) > float(tr_wt["non_er_tapbpr"])

    # 5. Q3/Q4 exact additive decomposition: MS_Obs = Pres + ms_response
    assert p_wt.q3_surface_abundance is not None and p_wt.q4_ms_observation is not None
    pres = float(p_wt.q3_surface_abundance["elution_presentation"])
    ms_r = float(p_wt.q4_ms_observation["ms_response"])
    ms_o = float(p_wt.q4_ms_observation["ms_observation"])
    assert ms_o == pytest.approx(pres + ms_r, abs=1e-5)

    # 6. Q5 pmhc_multimer strictly invariant to flanks, APC KO, cytokines & MS!
    assert p_wt.q5_effector_and_tcell is not None and p_mor.q5_effector_and_tcell is not None
    assert (
        abs(
            float(p_wt.q5_effector_and_tcell["tcell_multimer_binding"])
            - float(p_mor.q5_effector_and_tcell["tcell_multimer_binding"])
        )
        < 1e-6
    )


def test_v6_pan_class_pan_species_and_variable_lengths():
    torch.manual_seed(13)
    model = PrestoV6(_mini_v6_cfg()).eval()
    a02 = resolve_mhc("HLA-A*02:01")
    dr1 = resolve_mhc("HLA-DRB1*01:01")
    h2kb = resolve_mhc("H2-K*b")
    # Chimeric AAD-like stalk: HLA-A*02:01 groove + mouse H2-K*b stalk!
    aad = MHCInput(
        groove1=a02.groove1,
        groove2=a02.groove2,
        mhc_class="I",
        stalk1=h2kb.stalk1,
        stalk2=h2kb.stalk2,
    )
    cod_cd8 = ReceptorInput(
        name="cod_CD8",
        chain1="ACDEFGHIKLMNPQRSTVWY" * 5,
        chain2="YVWTSRQPNMLKIHGFEDCA" * 5,
        species="Gadus morhua",
    )
    rows = [
        Observation(
            observation_id="i_7",
            source="ms",
            endpoint="elution_observation",
            peptide="NLVPMVA",
            mhc=(a02,),
            split="validation",
        ),
        Observation(
            observation_id="i_8_tax",
            source="iedb",
            endpoint="ic50",
            peptide="LFGYPVYV",
            mhc=(a02,),
            split="validation",
        ),
        Observation(
            observation_id="i_15",
            source="ms",
            endpoint="elution_observation",
            peptide="FLNKDLEVDGHFVTM",
            mhc=(a02,),
            split="validation",
        ),
        Observation(
            observation_id="ii_11",
            source="ms",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKL",
            mhc=(dr1,),
            split="validation",
        ),
        Observation(
            observation_id="mouse_kb",
            source="iedb",
            endpoint="ic50",
            peptide="SIINFEKL",
            mhc=(h2kb,),
            split="validation",
        ),
        Observation(
            observation_id="aad_chimera",
            source="ms",
            endpoint="elution_observation",
            peptide="NLVPMVATV",
            mhc=(aad,),
            split="validation",
        ),
        Observation(
            observation_id="mil_bag",
            source="ms",
            endpoint="elution_observation",
            peptide="NLVPMVATV",
            mhc=(a02, dr1),
            split="validation",
        ),
    ]
    with torch.no_grad():
        preds = model(
            rows,
            receptors=("CD8", "CD4", "mouse_CD8", "coreceptor_independent", cod_cd8),
        )
    assert len(preds) == len(rows)
    for pred in preds:
        assert pred.primary_value is not None and torch.isfinite(pred.primary_value)
        assert pred.q0_biophysics is not None and pred.q5_effector_and_tcell is not None
        assert "cod_CD8" in pred.q5_effector_and_tcell["receptor_docking"]
    # Swapping human stalk -> mouse stalk (AAD chimera) changes receptor docking on same groove!
    d_a02 = float(preds[0].q5_effector_and_tcell["receptor_docking"]["human_CD8"]["logit"])
    d_aad = float(preds[5].q5_effector_and_tcell["receptor_docking"]["human_CD8"]["logit"])
    assert abs(d_a02 - d_aad) > 1e-4


def test_v6_all_hitlist_modalities_and_full_gradient_flow():
    torch.manual_seed(21)
    model = PrestoV6(_mini_v6_cfg())
    a02 = resolve_mhc("HLA-A*02:01")
    dr1 = resolve_mhc("HLA-DRB1*01:01")

    pt_rows = adapt_proteometools_ms1_rows(
        [
            {"peptide": "NLVPMVATV", "detected": 1, "alkylation_state": "alkylated"},
            {"peptide": "CCCCCCCCC", "detected": 0, "alkylation_state": "unalkylated"},
        ]
    )
    soh_rows = adapt_proteasome_or_mapp_rows(
        [
            {
                "peptide": "GILGFVFTL",
                "source_n": "ACDEF",
                "source_c": "GHIKL",
                "enzyme": "proteasome_20s",
                "detected": 1,
            }
        ],
        modality="soh2024_digestion",
    )
    mapp_rows = adapt_proteasome_or_mapp_rows(
        [
            {
                "peptide": "SIINFEKL",
                "source_n": "LEQLE",
                "source_c": "TEWTS",
                "epoxomicin": True,
                "detected": 0,
            }
        ],
        modality="goldberg_2025_mapp",
    )
    elut_rows = adapt_multispecies_elution_rows(
        [
            {
                "peptide": "NLVPMVATV",
                "alleles": ["HLA-A*02:01"],
                "source_n": "ACDEF",
                "source_c": "GHIKL",
                "source_expression": 120.0,
                "source_expression_unit": "tpm",
                "source_localization": "cytosolic",
                "value": 1,
            },
            {
                "peptide": "PKYVKQNTLKL",
                "alleles": ["HLA-DRB1*01:01"],
                "source_n": "QRSTV",
                "source_c": "WYACD",
                "value": 1,
            },
            {
                "peptide": "AAAAA",
                "alleles": ["HLA-A*02:01"],
                "value": 0,
            },
        ],
        source="multi_elution",
    )
    tc_rows = adapt_curated_tcell_rows(
        [
            {
                "peptide": "NLVPMVATV",
                "mhc_allele": "HLA-A*02:01",
                "coreceptor": "CD8",
                "tcell_family": "pmhc_multimer",
                "disease": "melanoma",
                "value": 1,
            },
            {
                "peptide": "PKYVKQNTLKLAT",
                "mhc_allele": "HLA-DRB1*01:01",
                "coreceptor": "CD4",
                "tcell_family": "soluble_factor_release",
                "disease": "influenza",
                "value": 1,
            },
        ]
    )
    bind_rows = [
        Observation(
            observation_id="ic1",
            source="iedb",
            endpoint="ic50",
            peptide="NLVPMVATV",
            mhc=(a02,),
            split="train",
            value=25.0,
            unit="nM",
        ),
        Observation(
            observation_id="ic2",
            source="iedb",
            endpoint="ic50",
            peptide="AAAAAAAAA",
            mhc=(a02,),
            split="train",
            value=50000.0,
            qualifier=">",
            unit="nM",
        ),
        Observation(
            observation_id="hl1",
            source="iedb",
            endpoint="half_life",
            peptide="NLVPMVATV",
            mhc=(a02,),
            split="train",
            value=180.0,
            unit="min",
        ),
        Observation(
            observation_id="qb1",
            source="iedb",
            endpoint="qualitative_binding",
            peptide="PKYVKQNTLKL",
            mhc=(dr1,),
            split="train",
            value=1,
            unit="binary",
        ),
    ]

    batch = pt_rows + soh_rows + mapp_rows + elut_rows + tc_rows + bind_rows
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    famo = FAMOBalancer()
    metrics = train_step_v6(model, opt, batch, famo_balancer=famo)

    assert math.isfinite(metrics["loss_total"]) and metrics["gnorm"] > 0.0
    for fam in (
        "loss_elution",
        "loss_affinity",
        "loss_stability",
        "loss_processing",
        "loss_tcell",
        "loss_docking",
    ):
        assert fam in metrics and math.isfinite(metrics[fam])

    # Prove EVERY ONE of the 6 top-level modules actually moved (ZERO dead/starved modules!)
    for mod_name, _ in model.named_children():
        moved = any(
            float((p.detach() - before[f"{mod_name}.{pn}"]).abs().max()) > 0.0
            for pn, p in getattr(model, mod_name).named_parameters()
        )
        assert moved, f"Module {mod_name} received ZERO gradient updates!"


def test_v6_batched_vs_single_row_parity_and_microbatching():
    """Verify exact <1e-4 numerical parity between mixed-length batched forward and 1-row calls."""
    torch.manual_seed(99)
    model = PrestoV6(_mini_v6_cfg()).eval()
    a02 = resolve_mhc("HLA-A*02:01")
    dr1 = resolve_mhc("HLA-DRB1*01:01")
    h2kb = resolve_mhc("H2-K*b")

    rows = [
        Observation(
            observation_id="p5",
            source="ms",
            endpoint="elution_observation",
            peptide="NLVPM",
            mhc=(a02,),
            context=Context(source_n="ACDEF", source_c="GHIKL"),
            split="validation",
            value=0,
            unit="binary",
        ),
        Observation(
            observation_id="p7",
            source="ms",
            endpoint="elution_observation",
            peptide="NLVPMVA",
            mhc=(a02,),
            context=Context(source_n="ACDEF", source_c="GHIKL"),
            split="validation",
            value=1,
            unit="binary",
        ),
        Observation(
            observation_id="p8",
            source="iedb",
            endpoint="ic50",
            peptide="SIINFEKL",
            mhc=(h2kb,),
            split="validation",
            value=20.0,
            unit="nM",
        ),
        Observation(
            observation_id="p9",
            source="ms",
            endpoint="elution_observation",
            peptide="NLVPMVATV",
            mhc=(a02,),
            context=Context(
                source_n="ACDEF",
                source_c="GHIKL",
                ms_assay={"alkylation_state": "alkylated"},
            ),
            split="validation",
            value=1,
            unit="binary",
        ),
        Observation(
            observation_id="p15_ii",
            source="ms",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLATGR",
            mhc=(dr1,),
            context=Context(source_n="QRSTV", source_c="WYACD"),
            split="validation",
            value=1,
            unit="binary",
        ),
        Observation(
            observation_id="p_mil",
            source="ms",
            endpoint="elution_observation",
            peptide="NLVPMVATVKA",
            mhc=(a02, dr1),
            split="validation",
            value=1,
            unit="binary",
        ),
        Observation(
            observation_id="p_pt",
            source="proteometools",
            endpoint="ms_response",
            peptide="GILGFVFTL",
            mhc=(),
            context=Context(ms_assay={"alkylation_state": "unalkylated"}),
            split="validation",
            value=1,
            unit="binary",
        ),
    ]

    with torch.no_grad():
        batched = model(rows, receptors=("CD8", "CD4", "coreceptor_independent"))
        singles = [model([r], receptors=("CD8", "CD4", "coreceptor_independent"))[0] for r in rows]

    for bo, so in zip(batched, singles, strict=True):
        assert bo.primary_value is not None and so.primary_value is not None
        assert abs(float(bo.primary_value) - float(so.primary_value)) < 1e-4, (
            f"Parity mismatch on {bo.observation_id}: "
            f"{float(bo.primary_value)} vs {float(so.primary_value)}"
        )
        if bo.q0_biophysics is not None and so.q0_biophysics is not None:
            assert (
                abs(float(bo.q0_biophysics["log10_kd"]) - float(so.q0_biophysics["log10_kd"]))
                < 1e-4
            )
        if bo.q3_surface_abundance is not None and so.q3_surface_abundance is not None:
            assert (
                abs(
                    float(bo.q3_surface_abundance["log_n_surface"])
                    - float(so.q3_surface_abundance["log_n_surface"])
                )
                < 1e-4
            )

    # Also verify microbatching runs cleanly on train_step_v6
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    m_res = train_step_v6(
        model,
        opt,
        rows,
        micro_batch_max_rows=3,
        famo_balancer=FAMOBalancer(),
    )
    assert m_res["micro_batches"] == 3.0 and math.isfinite(m_res["loss_total"])


def test_v7_holistic_learned_zero_sidecars_gradient_flow_and_gates() -> None:
    """Verify v7_holistic_learned has zero sidecars, exact Gate 4 invariance,
    unblocked chaperone->log10_hl & stability->log10_kd gradients, and exact Gate 1 parity
    across all 11 unified FAMO families including Wave 10 continuous modalities."""
    from presto.data.modular import Component
    from presto.data.modular_quantitative import QuantitativeDomain
    from presto.training.apc_contrasts import QUANT_CONTRAST_KEY
    from presto.training.train_v6 import (
        UNIFIED_FAMO_FAMILIES,
        compute_v6_apc_contrast_loss,
        compute_v6_batch_loss,
    )

    torch.manual_seed(17)
    cfg = PrestoV6Config(
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        dropout=0.0,
        arch_variant="v7_holistic_learned",
    )
    model = PrestoV6(cfg)

    # 1. Zero sidecars verified
    assert model.groove_physics.pocket_basis is None
    assert model.groove_physics.imgt_slot_emb is None
    assert model.groove_physics.geometry is None
    assert model.ms_observation.ms_assay is None
    assert model.ms_observation.pure_seq_ms is True
    assert model.config.use_thymic_tolerance is False

    a02 = resolve_mhc("HLA-A*02:01")
    b44 = resolve_mhc("HLA-B*44:02")
    dr1 = resolve_mhc("HLA-DRB1*01:01")
    hlae = resolve_mhc("HLA-E*01:03")

    # 2. Exact Gate 4 causal invariance (Q0 context/MS/flank, Q4 MHC, Q5 multimer APC)
    model.eval()
    r_wt = Observation(
        observation_id="v7_wt",
        source="test",
        endpoint="elution_observation",
        peptide="GILGFVFTL",
        mhc=(a02,),
        context=Context(delivery="endogenous"),
        split="validation",
        value=1,
        unit="binary",
    )
    r_pert = Observation(
        observation_id="v7_pert",
        source="test",
        endpoint="elution_observation",
        peptide="GILGFVFTL",
        mhc=(a02,),
        context=Context(
            delivery="endogenous",
            source_n="AAAAAAAA",
            source_c="VVVVVVVV",
            components={"TAP1": Component(state="lost"), "TAPBP": Component(state="lost")},
            ms_assay={"alkylation_state": "alkylated", "acquisition_mode": "dda_orbitrap"},
        ),
        split="validation",
        value=1,
        unit="binary",
    )
    r_mhc2 = Observation(
        observation_id="v7_mhc2",
        source="test",
        endpoint="elution_observation",
        peptide="GILGFVFTL",
        mhc=(dr1,),
        context=Context(delivery="endogenous"),
        split="validation",
        value=1,
        unit="binary",
    )
    with torch.no_grad():
        out = model([r_wt, r_pert, r_mhc2], receptors=("CD8", "CD4"))
    assert (
        abs(float(out[0].q0_biophysics["log10_kd"]) - float(out[1].q0_biophysics["log10_kd"]))
        == 0.0
    )
    assert (
        abs(
            float(out[0].q0_biophysics["log10_half_life"])
            - float(out[1].q0_biophysics["log10_half_life"])
        )
        == 0.0
    )
    assert (
        abs(
            float(out[0].q4_ms_observation["ms_detectability"])
            - float(out[2].q4_ms_observation["ms_detectability"])
        )
        == 0.0
    )
    assert (
        abs(
            float(out[0].q5_effector_and_tcell["tcell_values"]["pmhc_multimer"])
            - float(out[1].q5_effector_and_tcell["tcell_values"]["pmhc_multimer"])
        )
        == 0.0
    )

    # 3. Firewall #1 FIXED: Chaperone kinetic-editing sends UN-DETACHED gradients to koff_head!
    model.train()
    # Non-zero init on ctx_hl_direct (simulating step > 0) so grad flows through product
    with torch.no_grad():
        model.loading_surface.ctx_hl_direct.weight.fill_(0.25)
    model.zero_grad(set_to_none=True)
    chap_row = Observation(
        observation_id="chap_tapbp_ko",
        source="kaur_2023_b44_tapasin",
        endpoint="elution_observation",
        peptide="EEFGRAFSF",
        mhc=(b44,),
        context=Context(
            delivery="endogenous",
            components={"TAPBP": Component(state="lost")},
        ),
        split="train",
        value=1.0,
        unit="binary",
        provenance={
            QUANT_CONTRAST_KEY: {
                "dataset_id": "kaur_2023_b44_tapasin",
                "target_log2_fc": -3.2,
                "weight": 1.0,
                "fc_censor_status": "exact",
                "control_components": {"TAPBP": "intact"},
            }
        },
    )
    c_loss, _ = compute_v6_apc_contrast_loss(model, [chap_row])
    assert c_loss is not None
    c_loss.backward()
    koff_g = model.groove_physics.koff_head.weight.grad
    assert koff_g is not None and float(koff_g.abs().sum().item()) > 0.0

    # 4. Firewall #2 FIXED: Clean half_life sends soft-scaled gradients into pocket_extractor!
    model.zero_grad(set_to_none=True)
    hl_row = Observation(
        observation_id="hl_clean",
        source="stab",
        endpoint="half_life",
        peptide="GILGFVFTL",
        mhc=(a02,),
        split="train",
        value=180.0,
        unit="min",
    )
    hl_loss, _ = compute_v6_batch_loss(model, [hl_row])
    hl_loss.backward()
    pk_g = model.groove_physics.pocket_extractor.pocket_queries.grad
    assert pk_g is not None and float(pk_g.abs().sum().item()) > 0.0

    # 5. All Wave 10 continuous modalities + cross-allele + cross-receptor + exact Gate 1 parity!
    qdom_y = QuantitativeDomain("yeast_z", "z_score", "identity", "train_z", "huisman")
    qdom_nk = QuantitativeDomain("nk_z", "z_score", "identity", "train_z", "huisman_nk")
    qdom_ab = QuantitativeDomain("ab_z", "z_score", "identity", "train_z", "bergseng")
    w10_batch = [
        Observation(
            observation_id="w10_aff1",
            source="iedb",
            endpoint="ic50",
            peptide="GILGFVFTL",
            mhc=(a02,),
            split="train",
            value=12.0,
            unit="nM",
            provenance={"study_id": "s1"},
        ),
        Observation(
            observation_id="w10_aff2",
            source="iedb",
            endpoint="ic50",
            peptide="GILGFVFTL",
            mhc=(b44,),
            split="train",
            value=9500.0,
            unit="nM",
            provenance={"study_id": "s1"},
        ),
        Observation(
            observation_id="w10_y1",
            source="huisman_2023_peptide_display_mhc2",
            endpoint="pmhc_quantity:huisman_2023_peptide_display_mhc2",
            peptide="PKYVKQNTLKLAT",
            mhc=(dr1,),
            context=Context(delivery="preformed_pmhc"),
            split="train",
            value=1.8,
            unit="z_score",
            quantity_contract=qdom_y,
        ),
        Observation(
            observation_id="w10_y2",
            source="huisman_2022_pathogen_scmhc2",
            endpoint="pmhc_quantity:huisman_2022_pathogen_scmhc2",
            peptide="AAAFVFTLKLAT",
            mhc=(dr1,),
            context=Context(delivery="preformed_pmhc"),
            split="train",
            value=-1.5,
            unit="z_score",
            qualifier="<",
            quantity_contract=qdom_y,
        ),
        Observation(
            observation_id="w10_ms1_p",
            source="proteometools_ms1",
            endpoint="ms_response",
            peptide="GILGFVFTL",
            mhc=(),
            context=Context(ms_assay={"acquisition_mode": "dda_orbitrap"}),
            split="train",
            value=1.0,
            unit="binary",
            provenance={"ms1_intensity_z": 1.2},
        ),
        Observation(
            observation_id="w10_ms1_n",
            source="proteometools_ms1",
            endpoint="ms_response",
            peptide="CCCCCCCCCC",
            mhc=(),
            context=Context(ms_assay={"acquisition_mode": "dda_orbitrap"}),
            split="train",
            value=0.0,
            unit="binary",
        ),
        Observation(
            observation_id="w10_nk_a",
            source="huisman_2023_hlae_nkg2x",
            endpoint="pmhc_quantity:nk_nkg2a_cd94",
            peptide="VMAPRTLIL",
            mhc=(hlae,),
            context=Context(delivery="preformed_pmhc"),
            split="train",
            value=1.9,
            unit="z_score",
            quantity_contract=qdom_nk,
        ),
        Observation(
            observation_id="w10_nk_c",
            source="huisman_2023_hlae_nkg2x",
            endpoint="pmhc_quantity:nk_nkg2c_cd94",
            peptide="VMAPRTLIL",
            mhc=(hlae,),
            context=Context(delivery="preformed_pmhc"),
            split="train",
            value=-0.8,
            unit="z_score",
            quantity_contract=qdom_nk,
        ),
        Observation(
            observation_id="w10_q1",
            source="soh2024_digestion",
            endpoint="digest_observation",
            peptide="GILGFVFTL",
            mhc=(),
            context=Context(
                source_n="MAAA", source_c="KKKK", enzyme="proteasome_20s", delivery="endogenous"
            ),
            split="train",
            value=1.0,
            unit="binary",
            provenance={"yield_z": 0.7},
        ),
        Observation(
            observation_id="w10_ab",
            source="bergseng_2015_dq",
            endpoint="elution_quantity:bergseng_2015_dq",
            peptide="PKYVKQNTLKLAT",
            mhc=(dr1,),
            context=Context(delivery="endogenous"),
            split="train",
            value=0.9,
            unit="z_score",
            quantity_contract=qdom_ab,
        ),
    ]

    famo_u = FAMOBalancer(
        prior_weights={f: 1.0 / len(UNIFIED_FAMO_FAMILIES) for f in UNIFIED_FAMO_FAMILIES},
        min_weight=0.015,
        max_weight=0.45,
    )
    # Gate 1 exact parity: single pass vs microbatch=3 with unified FAMO!
    model.zero_grad(set_to_none=True)
    l_full, m_full = compute_v6_batch_loss(model, w10_batch, famo_balancer=None)
    l_full.backward()
    g_full = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}
    assert "loss_yeast_continuous" in m_full
    assert "loss_nk_receptor" in m_full
    assert "loss_quant_abundance" in m_full
    assert "loss_ms_detect" in m_full
    assert "loss_processing" in m_full
    assert m_full.get("aff_xal_groups", 0.0) == 1.0

    # Microbatched gradient parity check
    from presto.training.train_v6 import (
        _build_batch_plan,
        _compute_chunk_contribution,
        _pack_atomic_microbatches,
    )

    model.zero_grad(set_to_none=True)
    plan = _build_batch_plan(w10_batch, famo_balancer=None)
    chunks = _pack_atomic_microbatches(w10_batch, 3)
    assert len(chunks) >= 2
    for ch in chunks:
        lc, _ = _compute_chunk_contribution(model, ch, plan)
        lc.backward()
    max_diff = 0.0
    for k, gf in g_full.items():
        gm = dict(model.named_parameters())[k].grad
        assert gm is not None, f"Missing microbatch grad on {k}"
        max_diff = max(max_diff, float((gf - gm).abs().max().item()))
    assert max_diff < 1e-4, f"Gate 1 microbatch parity failed on v7: max_diff={max_diff}"

    # Full train_step_v6 with unified 11-family FAMO + chaperone contrasts + bf16-safe step
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    step_m = train_step_v6(
        model,
        opt,
        w10_batch,
        apc_contrast_rows=[chap_row],
        micro_batch_max_rows=4,
        famo_balancer=famo_u,
    )
    assert math.isfinite(step_m["loss_total"])
    assert step_m.get("loss_apc_contrast", 0.0) >= 0.0


def test_famo_infers_11_families_and_aimd_microbatch_controller() -> None:
    """Verify FAMOBalancer honors all 11 prior_weights keys and AIMD micro_cap controller."""
    from presto.training.train_v6 import UNIFIED_FAMO_FAMILIES, AdaptiveMicrobatchController

    # 1. FAMOBalancer infers all 11 families from prior_weights even if families=None
    priors = {f: 1.0 / len(UNIFIED_FAMO_FAMILIES) for f in UNIFIED_FAMO_FAMILIES}
    famo = FAMOBalancer(prior_weights=priors, min_weight=0.015, max_weight=0.45)
    assert famo.families == UNIFIED_FAMO_FAMILIES
    w0 = famo.weights()
    assert set(w0.keys()) == set(UNIFIED_FAMO_FAMILIES)
    assert abs(sum(w0.values()) - 1.0) < 1e-6
    famo.update({f: 1.0 for f in UNIFIED_FAMO_FAMILIES})
    w1 = famo.update({f: (0.2 if f == "elution" else 1.0) for f in UNIFIED_FAMO_FAMILIES})
    assert w1["elution"] < w1["stability"]

    # 2. AIMD controller grows when under-utilized, shrinks near ceiling, and latches on OOM
    ctrl = AdaptiveMicrobatchController(512, min_cap=64, max_cap=4096, probe_interval=2)
    assert ctrl.micro_cap == 512
    # Step 1: still waiting probe_interval
    assert (
        ctrl.on_step_ok(peak_vram_gb=4.2, total_vram_gb=22.0, batch_rows=1828, micro_batches=4)
        == 512
    )
    # Step 2: grows 512 -> 768
    c1 = ctrl.on_step_ok(peak_vram_gb=4.2, total_vram_gb=22.0, batch_rows=1828, micro_batches=4)
    assert c1 == 768
    # OOM halves 768 -> 384 and latches max_safe_cap = 384
    c_oom = ctrl.on_oom()
    assert c_oom == 384 and ctrl.max_safe_cap == 384 and ctrl.oom_count == 1
    # Subsequent low-VRAM steps must NOT grow past latched max_safe_cap
    for _ in range(5):
        assert (
            ctrl.on_step_ok(peak_vram_gb=2.0, total_vram_gb=22.0, batch_rows=1828, micro_batches=5)
            <= 384
        )
    # High VRAM (> 86%) shrinks gently
    c_hi = ctrl.on_step_ok(peak_vram_gb=20.0, total_vram_gb=22.0, batch_rows=1828, micro_batches=5)
    assert c_hi < 384
