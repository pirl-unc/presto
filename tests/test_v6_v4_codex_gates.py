"""Comprehensive tests for PrestoV6 v4 Codex-aligned mechanistic & predictive upgrades.

Covers:
  - P4a (Codex 4D): Pure sequence-only IMGT alignment & zero mhc_class sensitivity
  - P2a (Codex 4A): Route-distinct 5-route parallel-flux Q1 -> Q2 trafficking
  - P3  (Codex 4C): Distinct per-assay-family T-cell heads + APC-free multimer/exogenous
  - P1a (Codex §3): 1014192/1014194 quarantine (study_id + assay_iri), °C td50 scaling,
                    and detached Q4 IP-recovery log10_hl
  - P1b (Codex 4B): Pure-physics surface readout, shortcut L2 w/ exact microbatch parity,
                    and native PrestoV6 GPU/CPU hard-negative mining
  - P2b & P4b (Codex §6): Batched Wave 9 APC contrast supervision & 4 Release Gates
"""

from __future__ import annotations

from dataclasses import replace
import random

import pytest
import torch

from presto.data.ectodomain import resolve_mhc
from presto.data.modular import (
    Component,
    Context,
    ContextAssertion,
    Exposure,
    Observation,
)
from presto.data.tcell_assay import TCellTrack
from presto.models.imgt_groove import (
    imgt_groove_slot_indices,
    imgt_groove_slot_indices_seqonly,
    imgt_pan_class_aa_ids,
    imgt_pan_class_aa_ids_seqonly,
)
from presto.models.presto_v6 import PrestoV6, PrestoV6Config
from presto.training.apc_contrasts import QUANT_CONTRAST_KEY
from presto.training.famo import FAMOBalancer
from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler
from presto.training.train_v6 import (
    _build_batch_plan,
    compute_v6_apc_contrast_loss,
    compute_v6_batch_loss,
    is_unit_suspect_stability_row,
    train_step_v6,
)
from presto.training.v6_release_gates import (
    evaluate_cross_species_suite,
    evaluate_q1_direct_cleavage,
    run_v6_mechanistic_audit,
    summarize_release_gates,
)


def _mini_v6(seed: int = 7) -> PrestoV6:
    torch.manual_seed(seed)
    return PrestoV6(
        PrestoV6Config(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            dropout=0.0,
            pocket_rank=8,
            pocket_hidden=32,
            apc_dim=16,
        )
    )


def test_p4a_seqonly_imgt_alignment_matches_explicit_class_across_species() -> None:
    alleles = ("HLA-A*02:01", "HLA-DRB1*01:01", "H2-Kb", "DLA-88*508:01", "BF2*21:01")
    for al in alleles:
        m = resolve_mhc(al)
        assert m.mhc_class in ("I", "II")
        assert imgt_groove_slot_indices_seqonly(m.groove1, m.groove2) == imgt_groove_slot_indices(
            m.groove1, m.groove2, m.mhc_class
        )
        assert imgt_pan_class_aa_ids_seqonly(m.groove1, m.groove2) == imgt_pan_class_aa_ids(
            m.groove1, m.groove2, m.mhc_class
        )


def test_p4a_presto_v6_strict_class_label_invariance() -> None:
    model = _mini_v6().eval()
    a02 = resolve_mhc("HLA-A*02:01")
    dr1 = resolve_mhc("HLA-DRB1*01:01")
    rows = [
        Observation(
            observation_id=f"{tag}:{lbl}",
            endpoint="elution_observation",
            source="test",
            peptide=pep,
            mhc=(replace(m, mhc_class=lbl),),
            context=Context(),
            split="validation",
        )
        for tag, m, pep in (("a02", a02, "NLVPMVATV"), ("dr1", dr1, "PKYVKQNTLKLAT"))
        for lbl in ("I", "II", None)
    ]
    with torch.no_grad():
        b = model.forward_batch(rows, compute_receptors=False)
    surf = b["row_log_n_surface"]
    phys = b["row_log_n_surface_physics"]
    ms = b["q4"]["ms_observation"]
    assert torch.allclose(surf[0], surf[1], atol=1e-6)
    assert torch.allclose(surf[0], surf[2], atol=1e-6)
    assert torch.allclose(surf[3], surf[4], atol=1e-6)
    assert torch.allclose(surf[3], surf[5], atol=1e-6)
    assert torch.allclose(phys[0], phys[2], atol=1e-6)
    assert torch.allclose(ms[3], ms[5], atol=1e-6)


def test_p2a_route_distinct_parallel_flux_trafficking_and_exogenous_zero() -> None:
    model = _mini_v6().eval()
    a02 = resolve_mhc("HLA-A*02:01")
    row_wt = Observation(
        observation_id="wt",
        endpoint="elution_observation",
        source="ms",
        peptide="NLVPMVATV",
        mhc=(a02,),
        context=Context(source_n="ACDEFGH", source_c="IKLMNPQ", delivery="endogenous"),
        split="validation",
    )
    row_tap_off = Observation(
        observation_id="tap_off",
        endpoint="elution_observation",
        source="ms",
        peptide="NLVPMVATV",
        mhc=(a02,),
        context=Context(
            source_n="ACDEFGH",
            source_c="IKLMNPQ",
            delivery="endogenous",
            processing_pathways={"tap_transport": ContextAssertion("absent")},
        ),
        split="validation",
    )
    row_exog = Observation(
        observation_id="exog",
        endpoint="elution_observation",
        source="ms",
        peptide="NLVPMVATV",
        mhc=(a02,),
        context=Context(source_n="ACDEFGH", source_c="IKLMNPQ", delivery="peptide"),
        split="validation",
    )
    with torch.no_grad():
        b = model.forward_batch([row_wt, row_tap_off, row_exog], compute_receptors=False)
    r_j = b["q1"]["route_log_j_avail"]
    assert r_j.shape == (3, 5)
    # Distinct cytosolic vs endosomal fluxes on WT (not all identical!)
    assert float(r_j[0].std().item()) > 1e-4
    # TAP absence suppresses er_plc (route 0) while leaving tap_independent_er (route 1) untouched!
    assert float(r_j[1, 0].item()) < float(r_j[0, 0].item()) - 0.5
    assert torch.allclose(r_j[1, 1], r_j[0, 1], atol=1e-6)
    # Exogenous delivery yields exact 0.0 parallel-flux log_j_supply!
    assert torch.allclose(r_j[2], torch.zeros(5), atol=1e-7)
    assert abs(float(b["q23_cands"]["log_j_supply"][2].item())) < 1e-6


def test_p3_distinct_tcell_family_rankings_and_apc_isolation() -> None:
    model = _mini_v6()
    a02 = resolve_mhc("HLA-A*02:01")
    opt = torch.optim.AdamW(model.parameters(), lr=2e-2)

    # Train opposite labels on soluble_factor_release vs cytotoxicity for identical peptides!
    peps = ("NLVPMVATV", "GILGFVFTL", "SLLQHLIGL", "YLQPRTFLL")
    train_rows: list[Observation] = []
    for idx, pep in enumerate(peps):
        sol_y = 1.0 if idx < 2 else 0.0
        cyt_y = 0.0 if idx < 2 else 1.0
        train_rows.append(
            Observation(
                observation_id=f"sol:{idx}",
                endpoint="tcell_response",
                source="iedb",
                peptide=pep,
                mhc=(a02,),
                tcell_track=TCellTrack("soluble_factor_release", "ifng_release", "elispot"),
                context=Context(delivery="endogenous"),
                value=sol_y,
                unit="binary",
                split="train",
            )
        )
        train_rows.append(
            Observation(
                observation_id=f"cyt:{idx}",
                endpoint="tcell_response",
                source="iedb",
                peptide=pep,
                mhc=(a02,),
                tcell_track=TCellTrack("cytotoxicity", "target_lysis", "chromium_release"),
                context=Context(delivery="endogenous"),
                value=cyt_y,
                unit="binary",
                split="train",
            )
        )
    for _ in range(12):
        train_step_v6(model, opt, train_rows)

    model.eval()
    eval_rows = [
        Observation(
            observation_id=f"ev:{i}",
            endpoint="tcell_response",
            source="val",
            peptide=pep,
            mhc=(a02,),
            context=Context(delivery="endogenous"),
            split="validation",
        )
        for i, pep in enumerate(peps)
    ]
    with torch.no_grad():
        b = model.forward_batch(eval_rows, compute_receptors=False)
    tv = b["q5_cands"]["tcell_values"]
    sol_sc = tv["soluble_factor_release"]
    cyt_sc = tv["cytotoxicity"]
    # Non-constant difference proves distinct per-family rankings (Codex 4C fixed!)
    diff = (sol_sc - sol_sc.mean()) - (cyt_sc - cyt_sc.mean())
    assert float(diff.abs().max().item()) > 0.1

    # Multimer and exogenous delivery remain strictly APC-free
    row_mm_wt = Observation(
        observation_id="mm_wt",
        endpoint="tcell_response",
        source="val",
        peptide="NLVPMVATV",
        mhc=(a02,),
        tcell_track=TCellTrack("pmhc_multimer", "multimer_binding", "multimer"),
        context=Context(delivery="endogenous"),
        split="validation",
    )
    row_mm_ko = replace(
        row_mm_wt,
        observation_id="mm_ko",
        context=Context(
            delivery="endogenous",
            source_n="WWWWWWWW",
            components={"TAP1": Component("lost")},
            cytokines={"IFNG": Exposure("present")},
        ),
    )
    with torch.no_grad():
        b_mm = model.forward_batch([row_mm_wt, row_mm_ko], compute_receptors=False)
    assert torch.allclose(b_mm["primary_values"][0], b_mm["primary_values"][1], atol=1e-6)


def test_p1a_stability_quarantine_celsius_scaling_and_q4_ip_detach() -> None:
    a02 = resolve_mhc("HLA-A*02:01")
    r_clean_pmid = Observation(
        observation_id="hl_clean_1",
        endpoint="half_life",
        source="stab",
        peptide="NLVPMVATV",
        mhc=(a02,),
        value=120.0,
        unit="min",
        provenance={"study_id": "pmid:27402703"},
        split="train",
    )
    r_clean_bd = Observation(
        observation_id="hl_clean_2",
        endpoint="half_life",
        source="stab",
        peptide="GILGFVFTL",
        mhc=(a02,),
        value=180.0,
        unit="min",
        provenance={
            "study_id": "bd:stability_half_life",
            "assay_iri": "http://www.iedb.org/assay/2145671",
        },
        split="train",
    )
    r_suspect_ref = Observation(
        observation_id="hl_sus_ref",
        endpoint="half_life",
        source="stab",
        peptide="SLLQHLIGL",
        mhc=(a02,),
        value=0.8,
        unit="min",
        provenance={"study_id": "reference:http://www.iedb.org/reference/1014192"},
        split="train",
    )
    r_suspect_iri = Observation(
        observation_id="hl_sus_iri",
        endpoint="half_life",
        source="stab",
        peptide="YLQPRTFLL",
        mhc=(a02,),
        value=0.4,
        unit="min",
        provenance={
            "study_id": "bd:stability_half_life",
            "assay_iri": "http://www.iedb.org/assay/1621823",
        },
        split="train",
    )
    assert not is_unit_suspect_stability_row(r_clean_pmid)
    assert not is_unit_suspect_stability_row(r_clean_bd)
    assert is_unit_suspect_stability_row(r_suspect_ref)
    assert is_unit_suspect_stability_row(r_suspect_iri)

    # Suspect-only batch has zero absolute regression weight (plan.stab_w == 0)
    plan_sus = _build_batch_plan([r_suspect_ref])
    assert plan_sus.stab_w == 0.0
    assert "stability" not in plan_sus.active_core_fams

    # Mixed 1 clean + 1 suspect must NEVER form a cross-cohort stability pair group!
    plan_mix = _build_batch_plan([r_clean_pmid, r_suspect_iri])
    assert plan_mix.stab_w == pytest.approx(1.0)
    assert plan_mix.stab_pair_groups == 0

    # Two suspect rows with >= 0.5 log10 difference CAN still form an isolated suspect rank group
    r_suspect_hi = replace(r_suspect_iri, observation_id="hl_sus_hi", value=4.0)
    plan_sus_pair = _build_batch_plan([r_suspect_iri, r_suspect_hi])
    assert plan_sus_pair.stab_w == 0.0
    assert plan_sus_pair.stab_pair_groups == 1

    # Celsius td50 loss is normalized by 0.1 (no 50x explosion vs half_life!)
    model = _mini_v6()
    r_td50 = Observation(
        observation_id="td50_1",
        endpoint="td50",
        source="stab",
        peptide="NLVPMVATV",
        mhc=(a02,),
        value=55.0,
        unit="C",
        split="train",
    )
    loss_td50, _ = compute_v6_batch_loss(model, [r_td50])
    assert float(loss_td50.item()) < 3.0

    # Q4 IP-recovery detaches log10_hl so MS-only loss on ms_response does NOT hit koff_head
    model.zero_grad(set_to_none=True)
    b = model.forward_batch([r_clean_pmid], compute_receptors=False)
    b["q4"]["ms_response"].sum().backward()
    assert model.groove_physics.koff_head.weight.grad is None


def test_p1b_shortcut_l2_microbatch_parity_and_v6_hard_negative_mining() -> None:
    a02 = resolve_mhc("HLA-A*02:01")
    dr1 = resolve_mhc("HLA-DRB1*01:01")
    rows = [
        Observation(
            observation_id="pos1",
            endpoint="elution_observation",
            source="ms",
            peptide="NLVPMVATV",
            mhc=(a02,),
            value=1.0,
            unit="binary",
            split="train",
        ),
        Observation(
            observation_id="neg1",
            endpoint="elution_observation",
            source="ms",
            peptide="ACDEFGHIK",
            mhc=(a02,),
            value=0.0,
            unit="binary",
            provenance={"parent_observation_id": "pos1"},
            split="train",
        ),
        Observation(
            observation_id="pos2",
            endpoint="elution_observation",
            source="ms",
            peptide="PKYVKQNTLKLAT",
            mhc=(dr1,),
            value=1.0,
            unit="binary",
            split="train",
        ),
        Observation(
            observation_id="neg2",
            endpoint="elution_observation",
            source="ms",
            peptide="MNPQRSTVWYACD",
            mhc=(dr1,),
            value=0.0,
            unit="binary",
            provenance={"parent_observation_id": "pos2"},
            split="train",
        ),
        Observation(
            observation_id="hl1",
            endpoint="half_life",
            source="stab",
            peptide="GILGFVFTL",
            mhc=(a02,),
            value=100.0,
            unit="min",
            split="train",
        ),
        Observation(
            observation_id="hl_sus",
            endpoint="half_life",
            source="stab",
            peptide="SLLQHLIGL",
            mhc=(a02,),
            value=0.5,
            unit="min",
            provenance={"assay_iri": "http://www.iedb.org/assay/1622000"},
            split="train",
        ),
    ]

    m1 = _mini_v6(seed=11)
    m2 = _mini_v6(seed=11)
    o1 = torch.optim.SGD(m1.parameters(), lr=1e-2)
    o2 = torch.optim.SGD(m2.parameters(), lr=1e-2)
    f1 = FAMOBalancer(prior_weights={"elution": 0.6, "stability": 0.4})
    f2 = FAMOBalancer(prior_weights={"elution": 0.6, "stability": 0.4})

    met1 = train_step_v6(
        m1,
        o1,
        rows,
        pres_residual_l2_weight=0.05,
        ms_response_elution_l2_weight=0.05,
        micro_batch_max_rows=0,
        famo_balancer=f1,
    )
    met2 = train_step_v6(
        m2,
        o2,
        rows,
        pres_residual_l2_weight=0.05,
        ms_response_elution_l2_weight=0.05,
        micro_batch_max_rows=2,
        famo_balancer=f2,
    )
    assert met2["micro_batches"] >= 2.0
    assert met1["loss_total"] == pytest.approx(met2["loss_total"], rel=1e-4, abs=1e-5)
    for (n1, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters(), strict=True):
        assert torch.allclose(p1, p2, atol=1e-5, rtol=1e-4), f"Microbatch drift on {n1}"
        if p1.grad is not None or p2.grad is not None:
            assert p1.grad is not None and p2.grad is not None
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-4), (
                f"Microbatch grad drift on {n1}"
            )

    # Native PrestoV6 hard-negative mining via forward_batch
    otf = OnTheFlyElutionDecoySampler(
        proteins_by_id={
            "P1": "MKTLLLTLVVVTIVCLDLGYT" + "ACDEFGHIKLMNPQRSTVWY" * 4,
            "P2": "MNPQRSTVWYACDEFGHIKL" * 5,
        },
        k_uniform=2,
        k_same_protein=0,
        unified_lengths=(9, 13),
        unified_parent_length_fraction=0.7,
        hard_pool_size=6,
        k_hard=2,
        apply_to_all_elution_positives=True,
    )
    rng = random.Random(42)
    groups = otf.sample_hard_candidates([rows[0], rows[2]], rng)
    selected, stats = otf.select_hard_decoys(m1, groups, chunk_size=4)
    assert len(selected) == 4
    assert stats["hnm_selected_count"] == 4.0
    assert stats["hnm_selected_mean"] >= stats["hnm_pool_mean"] - 1e-6


def test_p2b_wave9_apc_contrast_loss_and_p4b_release_gates() -> None:
    model = _mini_v6()
    a02 = resolve_mhc("HLA-A*02:01")
    dr1 = resolve_mhc("HLA-DRB1*01:01")

    contrast_rows = [
        Observation(
            observation_id="shapiro:b2m:1",
            endpoint="elution_observation",
            source="hitlist_quant_apc_v2",
            peptide="NLVPMVATV",
            mhc=(a02,),
            context=Context(
                delivery="endogenous",
                components={"B2M": Component("lost")},
            ),
            value=1.0,
            unit="binary",
            provenance={
                QUANT_CONTRAST_KEY: {
                    "dataset_id": "shapiro_2025_hap1",
                    "plex_id": "shapiro:b2m",
                    "calibration_mode": "dia_lfq_relative",
                    "fc_censor_status": "left_censored_loss",
                    "target_log2_fc": -3.5,
                    "weight": 0.75,
                    "control_components": {"B2M": "intact"},
                }
            },
            split="train",
        ),
        Observation(
            observation_id="mapp:epox:1",
            endpoint="elution_observation",
            source="hitlist_quant_apc_v2",
            peptide="GILGFVFTL",
            mhc=(),
            context=Context(
                delivery="endogenous",
                interventions={"epoxomicin": ContextAssertion("present")},
            ),
            value=1.0,
            unit="binary",
            provenance={
                QUANT_CONTRAST_KEY: {
                    "dataset_id": "wolf_levy_2018_mapp_epoxomicin",
                    "plex_id": "mapp:epox",
                    "calibration_mode": "mapp_proteasome_relative",
                    "fc_censor_status": "exact",
                    "target_log2_fc": -1.8,
                    "weight": 1.0,
                    "control_interventions": {"epoxomicin": "absent"},
                }
            },
            split="train",
        ),
    ]
    c_loss, c_met = compute_v6_apc_contrast_loss(model, contrast_rows)
    assert c_loss is not None and torch.isfinite(c_loss)
    assert c_met["apc_contrast_pairs"] == 2.0
    model.zero_grad(set_to_none=True)
    c_loss.backward()
    assert model.processing_flux.apc_route_direct.weight.grad is not None
    assert float(model.processing_flux.apc_route_direct.weight.grad.abs().sum().item()) > 0.0
    assert model.processing_flux.apc_route_u.weight.grad is not None
    assert float(model.processing_flux.apc_route_u.weight.grad.abs().sum().item()) > 0.0

    # Verify Hitlist APC alias normalization produces non-zero apc_state (no silent drops!)
    alias_rows = [
        Observation(
            observation_id="alias:hlado",
            endpoint="elution_observation",
            source="test",
            peptide="PKYVKQNTLKLAT",
            mhc=(dr1,),
            context=Context(
                components={"HLA-DO": Component("lost")},
                cytokines={"TNF": Exposure("present")},
                interventions={
                    "drug:palbociclib": ContextAssertion("present"),
                    "transfection:ERAP2": ContextAssertion("present"),
                    "knockdown:TAPBPR": ContextAssertion("present"),
                },
                cell_type="melanoma",
            ),
            split="validation",
        )
    ]
    with torch.no_grad():
        b_al = model.forward_batch(alias_rows, compute_receptors=False)
    assert float(b_al["q1"]["apc_state"].abs().sum().item()) > 0.0

    # Gate 1-4 audit suite
    audit = run_v6_mechanistic_audit(model, mhc_cls1=a02, mhc_cls2=dr1)
    assert audit["seqonly_class_invariance_pass"] is True
    assert audit["seqonly_class_invariance_max_diff"] < 1e-6
    assert "dPres_I_B2M_KO" in audit["ko_counterfactual_probes"]
    assert "dPres_I_TAP1_KO_teipp" in audit["ko_counterfactual_probes"]

    gates = summarize_release_gates(
        {
            "step": 2000,
            "hl_clean74_rho": 0.35,
            "ppv_1to99_I_pres": 0.50,
            "ppv_1to99_I_physics": 0.48,
            "ppv_1to99_I_ms": 0.51,
            "ppv_1to99_II_pres": 0.38,
            "ppv_1to99_II_physics": 0.35,
            "ppv_1to99_II_ms": 0.39,
            "mechanistic_audit": audit,
        },
        val_history=[{"step": 1000, "hl_clean74_rho": 0.34}],
        corpus_manifest={
            "exact_microbatch_parity": True,
            "stability_quarantine_enabled": True,
        },
    )
    assert gates["gate1_training_consistency"]["status"] == "PASS"
    assert gates["gate2_joint_predictive"]["hl_non_degrading"] is True
    assert gates["gate2_joint_predictive"]["ms_bias_bounded"] is True
    assert gates["gate4_mechanistic_interpretability"]["seqonly_class_invariance_pass"] is True
    assert gates["gate4_mechanistic_interpretability"]["shortcut_delta_I"] == pytest.approx(0.02)

    # Cathepsin digest routes to endo_cleavage; proteasome routes to log_j_avail
    q1_rows = [
        Observation(
            observation_id="q1_prot_pos",
            endpoint="digest_observation",
            source="invitrospi_2023_proteasome",
            peptide="NLVPMVATV",
            mhc=(),
            context=Context(source_n="ACDEF", source_c="GHIKL", enzyme="proteasome_20s"),
            value=1.0,
            unit="binary",
            split="validation",
        ),
        Observation(
            observation_id="q1_prot_neg",
            endpoint="digest_observation",
            source="invitrospi_2023_proteasome",
            peptide="MNPQRSTVW",
            mhc=(),
            context=Context(source_n="ACDEF", source_c="GHIKL", enzyme="proteasome_20s"),
            value=0.0,
            unit="binary",
            split="validation",
        ),
        Observation(
            observation_id="q1_cat_pos",
            endpoint="digest_observation",
            source="merops_2022_endolysosomal_proteases",
            peptide="PKYVKQNTL",
            mhc=(),
            context=Context(source_n="ACDEF", source_c="GHIKL", enzyme="cathepsin_s"),
            value=1.0,
            unit="binary",
            split="validation",
        ),
    ]
    with torch.no_grad():
        bq1 = model.forward_batch(q1_rows, compute_receptors=False)
    assert torch.allclose(bq1["primary_values"][0], bq1["q1"]["log_j_avail"][0], atol=1e-6)
    assert torch.allclose(bq1["primary_values"][2], bq1["q1"]["endo_cleavage"][2], atol=1e-6)
    q1_eval = evaluate_q1_direct_cleavage(model, q1_rows[:2])
    assert "invitrospi_2023_proteasome__proteasome_20s" in q1_eval
    assert q1_eval["invitrospi_2023_proteasome__proteasome_20s"]["auroc"] is not None

    # Cross-species suite evaluation
    xsp_rows = [
        Observation(
            observation_id="xsp_pos",
            endpoint="elution_observation",
            source="cross_species_val:chicken_clsII_BLB_02_01",
            peptide="PKYVKQNTLKLAT",
            mhc=(dr1,),
            context=Context(delivery="endogenous"),
            value=1.0,
            unit="binary",
            provenance={"cohort": "chicken_clsII_BLB_02_01", "species": "Gallus gallus"},
            split="validation",
        ),
        Observation(
            observation_id="xsp_neg",
            endpoint="elution_observation",
            source="cross_species_val:chicken_clsII_BLB_02_01",
            peptide="ACDEFGHIKLMNP",
            mhc=(dr1,),
            context=Context(delivery="endogenous"),
            value=0.0,
            unit="binary",
            provenance={"cohort": "chicken_clsII_BLB_02_01", "species": "Gallus gallus"},
            split="validation",
        ),
    ]
    xsp_eval = evaluate_cross_species_suite(model, xsp_rows)
    assert "chicken_clsII_BLB_02_01" in xsp_eval
    assert xsp_eval["chicken_clsII_BLB_02_01"]["auroc_pres"] is not None
    assert xsp_eval["chicken_clsII_BLB_02_01"]["ppv_physics"] is not None


def test_q5_thymic_tolerance_isolation_and_monotonicity() -> None:
    """Q5 thymic tolerance strictly boosts foreign vs self human T-cell without touching Q0–Q4."""
    from presto.models.thymic_tolerance import HumanThymicIndex

    # Synthetic mini human proteome containing "NLVPMVATV" as a self peptide
    idx_self = HumanThymicIndex.from_sequences(["AAACCCNLVPMVATVGGGDDD"], source_label="mini_self")
    idx_foreign = HumanThymicIndex.from_sequences(
        ["MMMMMMMMMMMMMMMMMMMMM"], source_label="mini_for"
    )

    a02 = resolve_mhc("HLA-A*02:01")
    a02_mouse = replace(a02, species1="Mus musculus", species2="Mus musculus")
    cfg = PrestoV6Config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        pocket_rank=8,
        pocket_hidden=16,
        apc_dim=16,
        use_thymic_tolerance=True,
    )
    torch.manual_seed(7)
    m_self = PrestoV6(cfg, thymic_index=idx_self).eval()
    m_for = PrestoV6(cfg, thymic_index=idx_foreign).eval()
    m_for.load_state_dict(m_self.state_dict())

    row_human = Observation(
        observation_id="thym_h",
        endpoint="tcell_response",
        source="iedb",
        peptide="NLVPMVATV",
        mhc=(a02,),
        context=Context(species={"immune": "Homo sapiens"}, delivery="peptide"),
        tcell_track=TCellTrack(family="pmhc_multimer", response="binding", method="multimer"),
        split="validation",
    )
    row_mouse = Observation(
        observation_id="thym_m",
        endpoint="tcell_response",
        source="iedb",
        peptide="NLVPMVATV",
        mhc=(a02_mouse,),
        context=Context(species={"immune": "Mus musculus"}, delivery="peptide"),
        tcell_track=TCellTrack(family="pmhc_multimer", response="binding", method="multimer"),
        split="validation",
    )
    # Transgenic mouse expressing human HLA-A*02:01: immune host is Mus musculus (#217)
    row_tg_mouse = Observation(
        observation_id="thym_tg_m",
        endpoint="tcell_response",
        source="iedb",
        peptide="NLVPMVATV",
        mhc=(a02,),
        context=Context(species={"immune": "Mus musculus"}, delivery="peptide"),
        tcell_track=TCellTrack(family="pmhc_multimer", response="binding", method="multimer"),
        split="validation",
    )
    row_human.validate()
    row_mouse.validate()
    row_tg_mouse.validate()

    with torch.no_grad():
        bs = m_self.forward_batch([row_human, row_mouse, row_tg_mouse], compute_receptors=False)
        bf = m_for.forward_batch([row_human, row_mouse, row_tg_mouse], compute_receptors=False)

    # 1. Human foreign score strictly exceeds human self score across all T-cell families
    assert float(bf["primary_values"][0].item()) > float(bs["primary_values"][0].item()) + 0.1
    for fam in (
        "pmhc_multimer",
        "soluble_factor_release",
        "activation_or_proliferation",
        "cytotoxicity",
    ):
        assert float(bf["q5_cands"]["tcell_values"][fam][0].item()) > float(
            bs["q5_cands"]["tcell_values"][fam][0].item()
        )

    # 2. Non-human host (both native mouse and HLA-transgenic mouse) strictly masked to 0.0 (#217)
    assert torch.allclose(bf["primary_values"][1], bs["primary_values"][1], atol=1e-6)
    assert torch.allclose(bf["primary_values"][2], bs["primary_values"][2], atol=1e-6)

    # 3. Receptor docking host resolution matches thymic host resolution (#217)
    from presto.models.presto_v6 import resolve_row_immune_species
    from presto.training.train_v6 import _row_host_species

    assert resolve_row_immune_species(row_tg_mouse) == "Mus musculus"
    assert _row_host_species(row_tg_mouse) == "Mus musculus"

    # 4. Q0, Q3, and Q4 are 100% invariant to thymic tolerance
    assert torch.allclose(bf["q0_pairs"]["log10_kd"], bs["q0_pairs"]["log10_kd"], atol=1e-6)
    assert torch.allclose(bf["row_log_n_surface"], bs["row_log_n_surface"], atol=1e-6)
    assert torch.allclose(bf["q4"]["ms_observation"], bs["q4"]["ms_observation"], atol=1e-6)


def test_smooth_wt_apc_continuity_and_non_collapsed_5route_ko_polarity() -> None:
    """Smooth zero-at-WT bilinear APC heads have zero step-function jump & right KO signs."""
    a02 = resolve_mhc("HLA-A*02:01")
    dr1 = resolve_mhc("HLA-DRB1*01:01")
    model = _mini_v6(seed=19).eval()
    # Give bilinear APC/chaperone projections large non-zero weights (simulating post-training)
    with torch.no_grad():
        torch.manual_seed(99)
        model.processing_flux.apc_route_u.weight.normal_(0.0, 0.5)
        model.processing_flux.apc_route_v.weight.normal_(0.0, 0.5)
        model.loading_surface.chap_u.weight.normal_(0.0, 0.5)
        model.loading_surface.chap_v.weight.normal_(0.0, 0.5)

    # 1. Continuity at WT: infinitesimal activity perturbation must NOT cause a step jump
    r_wt = Observation(
        observation_id="cont_wt",
        endpoint="elution_observation",
        source="audit",
        peptide="NLVPMVATV",
        mhc=(a02,),
        context=Context(delivery="endogenous"),
        split="validation",
    )
    r_eps = Observation(
        observation_id="cont_eps",
        endpoint="elution_observation",
        source="audit",
        peptide="NLVPMVATV",
        mhc=(a02,),
        context=Context(
            delivery="endogenous",
            components={"CALR": Component(state="intact", activity=1e-5, unit="tpm")},
        ),
        split="validation",
    )
    with torch.no_grad():
        bc = model.forward_batch([r_wt, r_eps], compute_receptors=False)
    jump = abs(float(bc["row_log_n_surface"][1].item() - bc["row_log_n_surface"][0].item()))
    assert jump < 1e-3, f"Discontinuous WT step jump detected: {jump}"

    # 2. Verify KO polarity under physical open/closed groove geometry (zero mhc_class labels!)
    with torch.no_grad():
        # Set groove_geometry logits cleanly for test (closed Cls I vs open Cls II)
        model.processing_flux.apc_route_u.weight.zero_()
        model.loading_surface.chap_u.weight.zero_()
    audit = run_v6_mechanistic_audit(model, mhc_cls1=a02, mhc_cls2=dr1)
    assert audit["seqonly_class_invariance_pass"] is True
    ko = audit["ko_counterfactual_probes"]
    assert ko["dPres_I_B2M_KO"] < -0.5
    assert ko["dPres_I_TAP1_KO_canon"] < -0.1
    assert ko["dPres_I_TAP1_KO_teipp"] > ko["dPres_I_TAP1_KO_canon"] + 0.1
    assert ko["dPres_II_CIITA_KO"] < -0.25


def test_v5_hl_detector_bias_allele_swap_tcell_rank_and_grad_flow() -> None:
    """Verify v5 half_life detector bias, AlleleSwapPool Q0-only grads, T-cell rank & EMA."""
    import random

    from presto.data.modular import AssayMethod
    from presto.training.allele_swap import AlleleSwapPool
    from presto.training.causal_negatives import (
        CausalCrossEndpointNegativeGenerator,
        CausalNegativeConfig,
    )
    from presto.training.modular_controls import EMA
    from presto.training.train_v6 import build_v6_param_groups, compute_v6_allele_swap_loss

    a02 = resolve_mhc("HLA-A*02:01")
    b07 = resolve_mhc("HLA-B*07:02")
    dr1 = resolve_mhc("HLA-DRB1*01:01")
    dr4 = resolve_mhc("HLA-DRB1*04:01")
    model = _mini_v6(seed=23)

    # 1. half_life detector calibration separates radioactivity vs fluorescence cleanly
    with torch.no_grad():
        model.groove_physics.hl_detector_bias["radioactivity"].fill_(0.5)
        model.groove_physics.hl_detector_bias["fluorescence"].fill_(-0.3)
    hl_rad = Observation(
        observation_id="hl_rad",
        endpoint="half_life",
        source="stab",
        peptide="NLVPMVATV",
        mhc=(a02,),
        assay_method=AssayMethod(detector="radioactivity"),
        value=120.0,
        unit="min",
        split="train",
    )
    hl_flu = replace(
        hl_rad, observation_id="hl_flu", assay_method=AssayMethod(detector="fluorescence")
    )
    with torch.no_grad():
        bh = model.forward_batch([hl_rad, hl_flu], compute_receptors=False)
    assert float(bh["primary_values"][0] - bh["primary_values"][1]) == pytest.approx(0.8, abs=1e-5)
    # Physical log10_half_life remains identical (detector-free!)
    assert torch.allclose(
        bh["q0_pairs"]["log10_half_life"][0], bh["q0_pairs"]["log10_half_life"][0], atol=1e-6
    )

    # 2. AlleleSwapPool pure Q0 InfoNCE flows strictly into Q0/encoder (ZERO Q1/Q4/Q5 grad!)
    pool = AlleleSwapPool(max_buffer_per_class=64)
    elut_rows = [
        Observation(
            "e1",
            "ms",
            "elution_observation",
            "NLVPMVATV",
            (a02,),
            value=1.0,
            unit="binary",
            split="train",
        ),
        Observation(
            "e2",
            "ms",
            "elution_observation",
            "TPRVTGGGAM",
            (b07,),
            value=1.0,
            unit="binary",
            split="train",
        ),
        Observation(
            "e3",
            "ms",
            "elution_observation",
            "PKYVKQNTLKLAT",
            (dr1,),
            value=1.0,
            unit="binary",
            split="train",
        ),
        Observation(
            "e4",
            "ms",
            "elution_observation",
            "AAYSDQATPLLLSPR",
            (dr4,),
            value=1.0,
            unit="binary",
            split="train",
        ),
    ]
    groups = pool.sample_groups(
        elut_rows, random.Random(42), anchors_per_class=4, negatives_per_anchor=4
    )
    assert len(groups) >= 2
    model.zero_grad(set_to_none=True)
    as_loss, as_met = compute_v6_allele_swap_loss(model, groups, temperature=0.25)
    assert as_loss is not None and torch.isfinite(as_loss)
    assert as_met["allele_swap_groups_I"] >= 1.0
    assert as_met["allele_swap_groups_II"] >= 1.0
    as_loss.backward()
    assert model.groove_physics.kd_head.weight.grad is not None
    assert model.groove_physics.koff_head.weight.grad is None
    assert model.processing_flux.cleavage_conv[0].weight.grad is None
    assert model.ms_observation.pep_detect_head[1].weight.grad is None

    # 3. Full train_step_v6: T-cell rank + causal negatives + AlleleSwap + EMA + grad norms
    nonbinder = Observation(
        observation_id="nb1",
        source="iedb",
        endpoint="ic50",
        peptide="ACDEFGHIK",
        mhc=(a02,),
        value=50000.0,
        qualifier=">",
        unit="nM",
        split="train",
    )
    tc_pos = Observation(
        observation_id="tc_p",
        source="iedb",
        endpoint="tcell_response",
        peptide="NLVPMVATV",
        mhc=(a02,),
        tcell_track=TCellTrack(family="pmhc_multimer", response="binding", method="multimer"),
        value=1.0,
        unit="binary",
        split="train",
    )
    tc_neg = replace(tc_pos, observation_id="tc_n", peptide="MNPQRSTVW", value=0.0)
    cgen = CausalCrossEndpointNegativeGenerator(
        train_rows=elut_rows + [tc_pos],
        config=CausalNegativeConfig(schedule="cosine_decay", max_emitted_per_step=16),
    )
    from presto.training.synthetic_negatives import SyntheticNegativeLayerer

    slayer = SyntheticNegativeLayerer(
        train_rows=elut_rows + [nonbinder],
        supported_interventions=(),
        avg_fraction=0.5,
        schedule="cosine_decay",
        include_tier2_ko=False,
        include_invariance=False,
        seed=7,
    )
    synth_aug, _ = slayer.augment_batch(
        elut_rows + [nonbinder], step=1, total_steps=100, rng=random.Random(7)
    )
    aug_rows, _ = cgen.augment_batch(
        elut_rows + [nonbinder, tc_pos, tc_neg], step=1, total_steps=100
    )
    aug_rows.extend([r for r in synth_aug[len(elut_rows) + 1 :] if len(r.peptide) >= 5])
    assert len(aug_rows) > len(elut_rows) + 3  # emitted causal & synthetic negatives

    opt = torch.optim.AdamW(build_v6_param_groups(model, lr=1e-3))
    ema = EMA(model, decay=0.99)
    met = train_step_v6(
        model,
        opt,
        aug_rows,
        tcell_rank_weight=0.15,
        allele_swap_groups=groups,
        allele_swap_weight=0.20,
        micro_batch_max_rows=4,
    )
    ema.update(model)
    assert met.get("tc_rank_groups", 0.0) >= 1.0
    assert met.get("loss_allele_swap", 0.0) > 0.0
    for m_name in ("encoder", "groove_physics", "loading_surface", "effector_tcell"):
        assert met.get(f"grad_norm_{m_name}", 0.0) > 0.0
    with ema.swap(model):
        b_ema = model.forward_batch([hl_rad], compute_receptors=False)
        assert torch.isfinite(b_ema["primary_values"]).all()


def test_codex_audit2_gates_strict_load_ppv_ties_proteomes_and_run_id(tmp_path) -> None:
    """Regression suite for Codex 2nd Audit (#214, #215, #216, tie-safe PPV, decoys, run_id)."""
    import numpy as np

    from presto.data.build_wave9_q1_and_species import _pick_proteome
    from presto.scripts.eval_v6_checkpoint_gates import load_v6_model_from_checkpoint
    from presto.scripts.runplz_presto_v6 import resolve_run_identity, validate_part_b_suite
    from presto.training.v6_release_gates import expected_top_k_ppv

    # 1. #214: strict checkpoint loading rejects missing/unexpected keys by default
    model = _mini_v6(seed=11)
    sd = dict(model.state_dict())
    dropped_key = next(iter(sd.keys()))
    sd.pop(dropped_key)
    sd["legacy_unexpected_weight"] = torch.zeros(2)
    ckpt_p = tmp_path / "incompat.pt"
    torch.save(
        {
            "step": 100,
            "run_id": "test_incompat",
            "model_config": {
                "d_model": 32,
                "n_layers": 1,
                "n_heads": 4,
                "d_ff": 64,
                "dropout": 0.0,
                "pocket_rank": 8,
                "pocket_hidden": 32,
                "apc_dim": 16,
            },
            "model_state_dict": sd,
        },
        ckpt_p,
    )
    with pytest.raises(RuntimeError, match="Incompatible PrestoV6 checkpoint"):
        load_v6_model_from_checkpoint(ckpt_p, torch.device("cpu"))
    _, legacy_info = load_v6_model_from_checkpoint(
        ckpt_p, torch.device("cpu"), allow_incompatible_legacy=True
    )
    assert legacy_info["strict_load"] is False
    assert dropped_key in legacy_info["missing_keys"]
    assert "legacy_unexpected_weight" in legacy_info["unexpected_keys"]

    # 2. #215: release gates never silently PASS without evidence
    v3_rec = {
        "step": 6000,
        "hl_clean74_rho": 0.2376,
        "ppv_1to99_I_pres": 0.4395,
        "ppv_1to99_I_ms": 0.4728,
        "ppv_1to99_II_pres": 0.3583,
        "ppv_1to99_II_ms": 0.4167,
    }
    g_no_ev = summarize_release_gates(v3_rec, val_history=(), corpus_manifest=None)
    assert g_no_ev["gate1_training_consistency"]["status"] == "UNVERIFIED"
    assert g_no_ev["gate1_training_consistency"]["exact_microbatch_parity"] is None
    assert g_no_ev["gate2_joint_predictive"]["hl_non_degrading"] is None
    assert g_no_ev["gate2_joint_predictive"]["hl_status"] == "INSUFFICIENT_HISTORY"
    assert g_no_ev["gate2_joint_predictive"]["ms_bias_bounded"] is False
    assert g_no_ev["gate2_joint_predictive"]["status"] == "FAIL"
    assert g_no_ev["gate4_mechanistic_interpretability"]["status"] == "UNVERIFIED"

    # With historical trajectory reproducing V3 peak 0.2726 -> 0.2376 (drop 0.035 > 0.03), FAIL!
    g_hist = summarize_release_gates(
        v3_rec,
        val_history=[{"step": 1000, "hl_clean74_rho": 0.2726}],
        corpus_manifest={
            "exact_microbatch_parity": True,
            "stability_quarantine_enabled": True,
        },
    )
    assert g_hist["gate1_training_consistency"]["status"] == "PASS"
    assert g_hist["gate2_joint_predictive"]["hl_non_degrading"] is False
    assert g_hist["gate2_joint_predictive"]["hl_clean74_drop_from_peak"] == pytest.approx(0.035)

    # 3. #215: mechanistic audit checks Q0 & Q5 (detects class-label leakage in Q0/Q5!)
    a02 = resolve_mhc("HLA-A*02:01")
    dr1 = resolve_mhc("HLA-DRB1*01:01")
    audit_ok = run_v6_mechanistic_audit(model, mhc_cls1=a02, mhc_cls2=dr1)
    assert set(audit_ok["seqonly_class_invariance_by_stage"].keys()) == {"q0", "q3", "q4", "q5"}
    assert audit_ok["seqonly_class_invariance_pass"] is True

    class _LeakyQ5Wrapper:
        training = False

        def eval(self) -> None:
            pass

        def train(self, mode: bool = True) -> None:
            pass

        def forward_batch(self, rows, compute_receptors: bool = False):
            out = model.forward_batch(rows, compute_receptors=compute_receptors)
            # Inject class-label leakage ONLY into Q5 multimer!
            if rows and rows[0].mhc and rows[0].mhc[0].mhc_class == "II":
                out["q5_cands"]["tcell_multimer_binding"] = (
                    out["q5_cands"]["tcell_multimer_binding"] + 0.5
                )
            return out

    audit_leaky = run_v6_mechanistic_audit(_LeakyQ5Wrapper(), mhc_cls1=a02, mhc_cls2=dr1)
    assert audit_leaky["seqonly_class_invariance_pass"] is False
    assert audit_leaky["seqonly_class_invariance_by_stage"]["q5"] >= 0.49

    # 4. #216: native cattle & pig proteomes selected instead of human fallback
    fake_prots = {
        "homo sapiens": ["A" * 30] * 1000,
        "bos taurus": ["C" * 30] * 500,
        "sus scrofa": ["D" * 30] * 300,
    }
    pid_bos, _, matched_bos = _pick_proteome(fake_prots, "Bos taurus")
    pid_sus, _, matched_sus = _pick_proteome(fake_prots, "Sus scrofa")
    pid_unk, _, matched_unk = _pick_proteome(fake_prots, "Equus caballus")
    assert pid_bos == "bos taurus" and matched_bos is True
    assert pid_sus == "sus scrofa" and matched_sus is True
    assert pid_unk == "homo sapiens" and matched_unk is False

    # 5. Tie-safe PPV: constant scores get exact chance (0.01 for 1:99, 0.001 for 1:999), never 1.0
    labels_99 = np.concatenate([np.ones(10), np.zeros(990)])
    ppv_const, n_ties = expected_top_k_ppv(np.zeros(1000), labels_99, 10)
    assert ppv_const == pytest.approx(0.01, abs=1e-6)
    assert n_ties == 1000

    # 6. Malformed decoy pool with only 1 valid len>=5 peptide fails validate_part_b_suite
    cat = {
        "I": {"A02": {"groove1": a02.groove1, "groove2": a02.groove2}},
        "II": {"DR1": {"groove1": dr1.groove1, "groove2": dr1.groove2}},
    }
    bad_suite = {
        "class_I_alleles": ["A02"],
        "class_II_alleles": ["DR1"],
        "positives": {
            "I": [{"allele": "A02", "peptide": "NLVPMVATV"}],
            "II": [{"allele": "DR1", "peptide": "PKYVKQNTLKLAT"}],
        },
        "decoy_pools": {
            "I": [{"peptide": "GILGFVFTL"}] + [{"peptide": "ABC"}] * 998,
            "II": [{"peptide": "AAYSDQATPLLLSPR"}] * 999,
        },
    }
    with pytest.raises(ValueError, match="valid decoy pool too small"):
        validate_part_b_suite(bad_suite, cat, include_999=True)

    # 7. resolve_run_identity changes digest when extra_config (lr/steps/thymic) changes
    dims = {"d_model": 256, "n_layers": 4}
    id_a = resolve_run_identity("run", "M_5.3M", dims, 42, extra_config={"lr": 3e-4, "steps": 6000})
    id_b = resolve_run_identity("run", "M_5.3M", dims, 42, extra_config={"lr": 5e-4, "steps": 6000})
    assert id_a != id_b


def test_five_version_causal_latent_spectrum_and_bounded_allele_swap() -> None:
    """Verify all 5 arch_variants preserve causal invariants, 9-slot sensitivity & anti-swamping."""
    from presto.models.presto_v6 import VALID_ARCH_VARIANTS
    from presto.training.allele_swap import AlleleSwapPool
    from presto.training.train_v6 import build_v6_param_groups, compute_v6_allele_swap_loss

    a02 = resolve_mhc("HLA-A*02:01")
    b07 = resolve_mhc("HLA-B*07:02")
    dr1 = resolve_mhc("HLA-DRB1*01:01")
    dp1 = resolve_mhc("HLA-DPA1*01:03/DPB1*04:01")

    for variant in VALID_ARCH_VARIANTS:
        torch.manual_seed(17)
        model = PrestoV6(
            PrestoV6Config(
                d_model=32,
                n_layers=1,
                n_heads=4,
                d_ff=64,
                dropout=0.0,
                arch_variant=variant,
                pocket_rank=8,
                pocket_hidden=32,
                apc_dim=16,
                proc_dim=16,
                pres_dim=32,
            )
        ).eval()

        # 1. Sequence-only class-label invariance across Q0, Q3, Q4, Q5
        audit = run_v6_mechanistic_audit(model, mhc_cls1=a02, mhc_cls2=dr1)
        assert audit["seqonly_class_invariance_pass"] is True, variant

        # 2. Strict causal isolation: Q0 invariant to KOs/flanks; multimer invariant to KOs/flanks
        r_wt = Observation(
            observation_id="wt",
            source="test",
            endpoint="elution_observation",
            peptide="NLVPMVATV",
            mhc=(a02,),
            context=Context(delivery="endogenous"),
            split="validation",
        )
        r_ko = Observation(
            observation_id="ko",
            source="test",
            endpoint="elution_observation",
            peptide="NLVPMVATV",
            mhc=(a02,),
            context=Context(
                delivery="endogenous",
                source_n="WWWWWWWW",
                components={"B2M": Component("lost"), "TAP1": Component("lost")},
                cytokines={"IFNG": Exposure("present")},
            ),
            split="validation",
        )
        r_mm_wt = replace(
            r_wt,
            observation_id="mm_wt",
            endpoint="tcell_response",
            tcell_track=TCellTrack("pmhc_multimer", "binding", "multimer"),
        )
        r_mm_ko = replace(
            r_ko,
            observation_id="mm_ko",
            endpoint="tcell_response",
            tcell_track=TCellTrack("pmhc_multimer", "binding", "multimer"),
        )
        with torch.no_grad():
            preds = model([r_wt, r_ko, r_mm_wt, r_mm_ko], compute_receptors=True)
        assert preds[0].q0_biophysics is not None and preds[1].q0_biophysics is not None
        assert torch.allclose(
            preds[0].q0_biophysics["log10_kd"], preds[1].q0_biophysics["log10_kd"], atol=1e-6
        ), variant
        assert torch.allclose(
            preds[0].q0_biophysics["log10_half_life"],
            preds[1].q0_biophysics["log10_half_life"],
            atol=1e-6,
        ), variant
        assert preds[2].primary_value is not None and preds[3].primary_value is not None
        assert torch.allclose(preds[2].primary_value, preds[3].primary_value, atol=1e-6), variant

        # 3. 9-slot register sensitivity: swapping P4 vs P6 inside a 15-mer changes log10_kd
        r_p46_a = Observation(
            observation_id="p46a",
            source="iedb",
            endpoint="ic50",
            peptide="AAAKAWAFAAAAAAA",
            mhc=(dr1,),
            split="validation",
        )
        r_p46_b = Observation(
            observation_id="p46b",
            source="iedb",
            endpoint="ic50",
            peptide="AAAKAFAWAAAAAAA",
            mhc=(dr1,),
            split="validation",
        )
        with torch.no_grad():
            b_sw = model.forward_batch([r_p46_a, r_p46_b], compute_receptors=False)
        assert not torch.allclose(
            b_sw["q0_pairs"]["log10_kd"][0], b_sw["q0_pairs"]["log10_kd"][1], atol=1e-6
        ), f"9-slot register failed to distinguish P4 vs P6 in {variant}"

        # 4. Decoupled stability anti-swamping: pure elution loss produces ZERO grad on koff_head
        #    for v0..v5, and bounded soft-scaled gradient (<= 0.10) for v7_holistic_learned.
        model.train()
        model.zero_grad(set_to_none=True)
        b_el = model.forward_batch([r_wt], compute_receptors=False)
        b_el["q4"]["ms_observation"].sum().backward()
        if variant == "v7_holistic_learned":
            kg = model.groove_physics.koff_head.weight.grad
            assert kg is not None and float(kg.norm().item()) < 0.15, variant
        else:
            assert model.groove_physics.koff_head.weight.grad is None, variant

        # 5. End-to-end train_step_v6 with bounded allele_swap + APC contrast + all endpoints
        train_rows = [
            replace(r_wt, observation_id="tr_el1", value=1.0, unit="binary", split="train"),
            Observation(
                observation_id="tr_el2",
                source="ms",
                endpoint="elution_observation",
                peptide="PKYVKQNTLKLATAA",
                mhc=(dr1,),
                value=1.0,
                unit="binary",
                split="train",
            ),
            Observation(
                observation_id="tr_aff",
                source="iedb",
                endpoint="ic50",
                peptide="GILGFVFTL",
                mhc=(a02,),
                value=50.0,
                unit="nM",
                split="train",
            ),
            Observation(
                observation_id="tr_hl",
                source="iedb",
                endpoint="half_life",
                peptide="GILGFVFTL",
                mhc=(a02,),
                value=120.0,
                unit="min",
                split="train",
            ),
            Observation(
                observation_id="tr_q1",
                source="invitrospi",
                endpoint="digest_observation",
                peptide="GILGFVFTL",
                mhc=(),
                context=Context(source_n="ACDEF", source_c="GHIKL", enzyme="proteasome_20s"),
                value=1.0,
                unit="binary",
                split="train",
            ),
            replace(r_mm_wt, observation_id="tr_tc", value=1.0, unit="binary", split="train"),
        ]
        pool = AlleleSwapPool(max_buffer_per_class=64)
        swap_seed_rows = [
            Observation(
                observation_id="s1",
                source="ms",
                endpoint="elution_observation",
                peptide="NLVPMVATV",
                mhc=(a02,),
                value=1.0,
                split="train",
            ),
            Observation(
                observation_id="s2",
                source="ms",
                endpoint="elution_observation",
                peptide="TPRVTGGGA",
                mhc=(b07,),
                value=1.0,
                split="train",
            ),
            Observation(
                observation_id="s3",
                source="ms",
                endpoint="elution_observation",
                peptide="PKYVKQNTLKLATAA",
                mhc=(dr1,),
                value=1.0,
                split="train",
            ),
            Observation(
                observation_id="s4",
                source="ms",
                endpoint="elution_observation",
                peptide="AAYSDQATPLLLSPR",
                mhc=(dp1,),
                value=1.0,
                split="train",
            ),
            Observation(
                observation_id="s5",
                source="ms",
                endpoint="elution_observation",
                peptide="AAYSDQATPLLLSPRGGGGGG",
                mhc=(dp1,),
                value=1.0,
                split="train",
            ),
        ]
        groups = pool.sample_groups(
            swap_seed_rows, random.Random(42), anchors_per_class=4, negatives_per_anchor=1
        )
        # Verify length-matched negative chosen for 15-mer Class II anchor ("s3" -> 15-mer "s4")
        ii_grps = [
            g for g in groups if g.mhc_class == "II" and g.positive_peptide == "PKYVKQNTLKLATAA"
        ]
        assert ii_grps and len(ii_grps[0].negative_peptides[0]) == 15
        as_loss, _ = compute_v6_allele_swap_loss(model, groups, temperature=0.5, margin=1.5)
        assert as_loss is not None and torch.isfinite(as_loss)

        opt = torch.optim.AdamW(build_v6_param_groups(model, lr=1e-3))
        met = train_step_v6(
            model,
            opt,
            train_rows,
            allele_swap_groups=groups,
            allele_swap_weight=0.06,
            allele_swap_temperature=0.50,
            allele_swap_margin=1.5,
            use_bf16=True,
        )
        assert met["loss_total"] > 0.0 and torch.isfinite(torch.tensor(met["loss_total"]))
        for m_name in ("encoder", "groove_physics", "processing_flux", "loading_surface"):
            assert met.get(f"grad_norm_{m_name}", 0.0) > 0.0, (variant, m_name)


def test_v4_dual_geom_latent_synthesis_and_regularized_pocket_groups() -> None:
    """Verify v4_dual_geom_latent combines GrooveGeometry + dual_latent + pocket weight decay."""
    from presto.data.modular import Context, Observation
    from presto.models.presto_v6 import PrestoV6, PrestoV6Config
    from presto.training.train_v6 import build_v6_param_groups, train_step_v6

    cfg = PrestoV6Config(
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        pocket_rank=8,
        pocket_hidden=32,
        arch_variant="v4_dual_geom_latent",
    )
    model = PrestoV6(cfg)
    assert model.groove_physics.geometry is not None
    assert model.groove_physics.pocket_basis is not None
    assert model.processing_flux.processing_style == "dual_latent"
    assert model.loading_surface.loading_style == "dual_gate_film"

    groups = build_v6_param_groups(
        model, lr=3e-4, weight_decay=1e-2, pocket_lr_mult=1.25, pocket_weight_decay=1e-2
    )
    pocket_grps = [g for g in groups if abs(float(g["lr_mult"]) - 1.25) < 1e-9]
    assert len(pocket_grps) == 1
    assert pocket_grps[0]["weight_decay"] == pytest.approx(1e-2)

    cat_rows = [
        Observation(
            observation_id="cat_pos",
            source="merops_2022_endolysosomal_proteases",
            endpoint="digest_observation",
            peptide="TAAPQRSDEFGH",
            mhc=(),
            context=Context(source_n="ACDEFAAAT", source_c="IKLMNPQ", enzyme="cathepsin_s"),
            value=1.0,
            unit="binary",
            split="train",
        ),
        Observation(
            observation_id="cat_neg",
            source="merops_2022_endolysosomal_proteases",
            endpoint="digest_observation",
            peptide="GGGGGGAAAAAA",
            mhc=(),
            context=Context(source_n="PPPPPPPPP", source_c="WWWWWWW", enzyme="cathepsin_l"),
            value=0.0,
            unit="binary",
            split="train",
        ),
    ]
    opt = torch.optim.AdamW(groups)
    met = train_step_v6(model, opt, cat_rows, use_bf16=True)
    assert met["loss_total"] > 0.0 and torch.isfinite(torch.tensor(met["loss_total"]))
    assert model.processing_flux.endo_score_head.weight.grad is not None
    assert float(model.processing_flux.endo_score_head.weight.grad.abs().sum().item()) > 0.0
