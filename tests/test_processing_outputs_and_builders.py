"""Tests for builder recovery, species/APC/assay context tagging, & split processing outputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch

from presto.data.build_wave9_q1_and_species import _map_cleavage_enzyme
from presto.data.build_wave10_holistic_hitlist import (
    build_wave10_q1_processing_full,
    build_wave10_yeast_continuous,
)
from presto.data.ectodomain import resolve_mhc
from presto.data.modular import Context, Observation
from presto.data.modular_sources import read_observations_parquet
from presto.data.quantitative_processing_ingestion import resolve_mhc_tuple
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.train_v8 import (
    _build_v8_plan,
    _compute_v8_chunk,
    compute_v8_enzyme_contrast_loss,
)
from presto.training.v6_release_gates import evaluate_q1_direct_cleavage


def _tiny_v8_cfg() -> PrestoV8Config:
    return PrestoV8Config(
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        dropout=0.0,
        d_ctx=32,
        q0_arch="poly_grid_geom_attn",
        groove_grid_mode="binding_groove",
        use_dual_processing=True,
        direct_pocket_bilinear=True,
        q5_tcr_kir_rim=True,
        distinct_binding_assay_heads=True,
        dedicated_ms_encoder=True,
        detach_q5_upstream=True,
    )


def test_canonical_mhc_fallback_resolves_sla_hla_e_and_h2_pairs() -> None:
    sla = resolve_mhc("SLA-1*07")
    assert sla.mhc_class == "I"
    assert len(sla.groove1) >= 75 and len(sla.groove2) >= 75
    assert sla.provenance.get("resolution_note") == "one_field_canonical_01_fallback"

    hla_e = resolve_mhc("HLA-E")
    assert hla_e.mhc_class == "I"
    assert hla_e.provenance.get("resolved_allele") == "HLA-E*01:01"

    h2_ab = resolve_mhc("H2-AA*b/AB*b")
    assert h2_ab.mhc_class == "II"
    assert h2_ab.grooves_on_same_chain is False
    assert h2_ab.provenance.get("resolved_allele") == "H2-IAb"

    class _NoopResolver:
        def resolve(self, _al: str, _cls: str) -> None:
            return None

    from typing import Any, cast

    motz = resolve_mhc_tuple(
        ["SLA-1*07", "SLA-1*08", "SLA-2*06", "SLA-3*04"],
        cast(Any, _NoopResolver()),
        mhc_class="I",
    )
    assert len(motz) == 4
    assert all(m.species1 and "sus" in m.species1.lower() for m in motz)


def test_merops_cleavage_enzyme_mapper_preserves_distinct_proteases() -> None:
    expected = {
        "CTSB": "cathepsin_b",
        "CTSD": "cathepsin_d",
        "CTSE": "cathepsin_e",
        "CTSG": "cathepsin_g",
        "CTSK": "cathepsin_k",
        "CTSL": "cathepsin_l",
        "CTSS": "cathepsin_s",
        "LGMN": "legumain",
    }
    for iso, want in expected.items():
        assert _map_cleavage_enzyme("merops_2022_endolysosomal_proteases", iso) == want


def test_wave10_q1_builder_keeps_peters_tap_ic50_and_context_metadata(tmp_path: Path) -> None:
    sub_seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQ"
    pep_tap = "SLYNTVATL"
    pep_c20 = sub_seq[10:19]
    pa_df = pd.DataFrame(
        [
            {
                "dataset_id": "deeptap_2023_tap_classification",
                "eligibility_status": "admitted",
                "peptide": pep_tap,
                "quant_value": 1.0,
                "endpoint": "tap_affinity",
                "processing_species": "Homo sapiens",
                "organism_name": "Homo sapiens",
                "source_organism": "Human immunodeficiency virus 1",
                "processing_pathway": "purified_tap_transport",
                "active_machinery": "TAP1;TAP2",
                "absent_machinery": "B2M;ERAP1;ERAP2;MHC;TAPBP;proteasome",
                "extraction_method": "microsomal_membrane",
                "prep_protocol": "biochemical_assay",
                "assay_method": "competitive radioactivity",
                "temperature_c": 25.0,
                "ph": 7.4,
            },
            {
                "dataset_id": "peters_2003_tap_affinity",
                "eligibility_status": "admitted",
                "peptide": pep_tap,  # Exact same peptide as DeepTAP! Must NOT be dropped!
                "quant_value": 180.0,
                "measurement_inequality": "=",
                "endpoint": "tap_ic50",
                "processing_species": "Homo sapiens",
                "organism_name": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "processing_pathway": "purified_tap_transport",
                "active_machinery": "TAP1;TAP2",
                "absent_machinery": "B2M;ERAP1;ERAP2;MHC;TAPBP;proteasome",
                "extraction_method": "microsomal_membrane",
                "prep_protocol": "biochemical_assay",
                "assay_method": "competitive radioactivity",
                "temperature_c": 25.0,
                "ph": 7.4,
            },
            {
                "dataset_id": "soh2024_digestion",
                "eligibility_status": "admitted",
                "is_spliced": False,
                "peptide": pep_c20,
                "substrate_sequence": sub_seq,
                "enzyme_isoform": "c20S",
                "quant_value": 5e7,
                "endpoint": "proteasome_cleavage",
                "processing_species": "Homo sapiens",
                "organism_name": "Homo sapiens",
                "source_organism": "Escherichia coli",
                "processing_pathway": "cell_free_proteasome_digest",
                "active_machinery": "PSMB5;PSMB6;PSMB7;proteasome",
                "absent_machinery": "B2M;ERAP1;ERAP2;MHC;TAP1;TAP2;TAPBP",
                "extraction_method": "purified_in_vitro",
                "prep_protocol": "enzymatic_digest",
                "temperature_c": 37.0,
                "ph": 7.5,
            },
            {
                "dataset_id": "maben_2021_erap1_kinetics",
                "eligibility_status": "admitted",
                "peptide": "VAFKARKF",
                "precursor_sequence": "LVAFKARKF",
                "quant_value": 12.5,
                "endpoint": "erap_trimming_rate",
                "processing_species": "Homo sapiens",
                "organism_name": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "processing_pathway": "cell_free_erap_digest",
                "active_machinery": "ERAP1",
                "absent_machinery": "B2M;ERAP2;MHC;TAP1;TAP2;TAPBP;proteasome",
                "extraction_method": "purified_in_vitro",
                "prep_protocol": "biochemical_assay",
                "temperature_c": 37.0,
            },
        ]
    )

    out_pq = tmp_path / "q1.parquet"
    build_wave10_q1_processing_full(
        out_pq,
        pa_df,
        is_protected=lambda _p: False,
        prot_meta={},
        proteome_parquet=None,
    )
    rows = read_observations_parquet(out_pq)
    by_ep = {r.endpoint: r for r in rows}
    assert "tap_ic50" in by_ep
    assert "tap_transport" in by_ep
    assert "digest_observation" in by_ep

    r_ic50 = by_ep["tap_ic50"]
    assert r_ic50.peptide == pep_tap
    assert r_ic50.value == pytest.approx(180.0)
    assert r_ic50.unit == "nM"
    assert r_ic50.context.enzyme == "tap"
    assert r_ic50.context.delivery == "peptide"
    assert r_ic50.context.species["apc"] == "Homo sapiens"
    assert r_ic50.context.components["TAP1"].state == "intact"
    assert r_ic50.context.components["ERAP1"].state == "lost"
    assert r_ic50.context.processing_pathways["tap_transport"].state == "present"
    assert r_ic50.context.processing_pathways["cytosolic_proteasome"].state == "absent"
    assert r_ic50.context.preparation["temperature_c"] == pytest.approx(25.0)
    assert r_ic50.assay_method is not None
    assert r_ic50.assay_method.preparation == "lysate"
    assert r_ic50.assay_method.detector == "radioactivity"

    r_bin = by_ep["tap_transport"]
    assert r_bin.peptide == pep_tap
    assert r_bin.context.enzyme == "tap"
    assert r_bin.context.species["antigen"] == "Human immunodeficiency virus 1"

    r_c20 = next(r for r in rows if r.source == "soh2024_digestion" and r.value == 1.0)
    assert r_c20.context.delivery == "protein"
    assert r_c20.provenance["cut_boundary"] == "both"
    assert r_c20.context.species["apc"] == "Homo sapiens"
    assert r_c20.context.species["antigen"] == "Escherichia coli"
    assert r_c20.context.components["PSMB5"].state == "intact"
    assert r_c20.context.components["TAP1"].state == "lost"

    r_erap = next(r for r in rows if r.source == "maben_2021_erap1_kinetics")
    assert r_erap.context.enzyme == "erap1"
    assert r_erap.context.source_n == "L"
    assert r_erap.provenance["cut_boundary"] == "n_term"


def test_wave10_yeast_recovers_allotype_and_dm_arms_while_guarding_deletions(
    tmp_path: Path,
) -> None:
    pa_df = pd.DataFrame(
        [
            # WT allotype_variant -> MUST be recovered
            {
                "dataset_id": "holec_2025_sct_class1_yeast",
                "eligibility_status": "admitted",
                "arm_id": "sct_a0201_twist_ladder",
                "perturbation_mode": "allotype_variant",
                "mhc_allele_set": "HLA-A*02:01",
                "mhc_species": "Homo sapiens",
                "active_machinery": "B2M;HLA-A*02:01",
                "absent_machinery": "",
                "peptide": "GILGFVFTL",
                "value_status": "observed",
                "display_enrichment_score": 2.4,
            },
            # ±HLA-DM absent_vs_present -> MUST be recovered with HLA-DM context!
            {
                "dataset_id": "rappazzo_2020_scmhc2_yeast",
                "eligibility_status": "admitted",
                "arm_id": "dr401_9mer_minus_dm",
                "perturbation_mode": "absent_vs_present",
                "mhc_allele_set": "HLA-DRB1*04:01",
                "mhc_species": "Homo sapiens",
                "active_machinery": "HLA-DRA*01:01;HLA-DRB1*04:01",
                "absent_machinery": "HLA-DM",
                "peptide": "PKYVKQNTLKLAT",
                "value_status": "observed",
                "display_enrichment_score": 1.1,
            },
            {
                "dataset_id": "rappazzo_2020_scmhc2_yeast",
                "eligibility_status": "admitted",
                "arm_id": "dr401_9mer_plus_dm",
                "perturbation_mode": "absent_vs_present",
                "mhc_allele_set": "HLA-DRB1*04:01",
                "mhc_species": "Homo sapiens",
                "active_machinery": "HLA-DM;HLA-DRA*01:01;HLA-DRB1*04:01",
                "absent_machinery": "",
                "peptide": "PKYVKQNTLKLAT",
                "value_status": "observed",
                "display_enrichment_score": 2.9,
            },
            # Unresolved MHC groove deletion -> MUST still be skipped (#221)
            {
                "dataset_id": "wang_2024_bat_mhci_rpld",
                "eligibility_status": "admitted",
                "arm_id": "mylu_b67_01_dmqqpw",
                "perturbation_mode": "loss_of_function",
                "mhc_allele_set": "MyotisLucifugus-B*67:01",
                "mhc_species": "Myotis lucifugus",
                "active_machinery": "B2M;MyotisLucifugus-B*67:01",
                "absent_machinery": "ERAP1;TAP1;TAP2;proteasome",
                "peptide": "NLVPMVATV",
                "value_status": "observed",
                "display_enrichment_score": 1.5,
            },
        ]
    )
    out_pq = tmp_path / "yeast.parquet"
    rec = build_wave10_yeast_continuous(
        out_pq,
        pa_df,
        is_protected=lambda _p: False,
        prot_meta={},
        mhc_cache={},
    )
    assert rec["stats"].get("skipped_unresolved_construct_total", 0) == 1
    rows = read_observations_parquet(out_pq)
    arms = {(r.provenance or {}).get("arm_id"): r for r in rows}
    assert "sct_a0201_twist_ladder" in arms
    assert "dr401_9mer_minus_dm" in arms
    assert "dr401_9mer_plus_dm" in arms
    assert "mylu_b67_01_dmqqpw" not in arms
    assert arms["dr401_9mer_minus_dm"].context.components["HLA-DM"].state == "lost"
    assert (
        arms["dr401_9mer_minus_dm"].context.processing_pathways["class2_dm_editing"].state
        == "absent"
    )
    assert arms["dr401_9mer_plus_dm"].context.components["HLA-DM"].state == "intact"
    assert (
        arms["dr401_9mer_plus_dm"].context.processing_pathways["class2_dm_editing"].state
        == "present"
    )


def test_processing_panel_outputs_mhc_ms_invariance_and_boundary_gradients() -> None:
    torch.manual_seed(7)
    model = PrestoV8(_tiny_v8_cfg())
    model.eval()
    mhc_i = resolve_mhc("HLA-A*02:01")
    mhc_ii = resolve_mhc("HLA-DRB1*01:01")

    r_base = Observation(
        observation_id="p0",
        source="test",
        endpoint="elution_observation",
        peptide="GILGFVFTL",
        mhc=(mhc_i,),
        context=Context(
            source_n="LLTEVETPIRNE",
            source_c="TVPSERGLQRRR",
            enzyme="proteasome_20s",
            delivery="endogenous",
        ),
    )
    r_diff_mhc_ms = Observation(
        observation_id="p1",
        source="test",
        endpoint="elution_observation",
        peptide="GILGFVFTL",
        mhc=(mhc_ii,),
        context=Context(
            source_n="LLTEVETPIRNE",
            source_c="TVPSERGLQRRR",
            enzyme="proteasome_20s",
            delivery="endogenous",
            ms_assay={"acquisition_scheme": "dia", "fragmentation_mode": "hcd"},
        ),
    )
    r_diff_n = Observation(
        observation_id="p2",
        source="test",
        endpoint="elution_observation",
        peptide="GILGFVFTL",
        mhc=(mhc_i,),
        context=Context(
            source_n="PPPPPPPPPPPP",
            source_c="TVPSERGLQRRR",
            enzyme="proteasome_20s",
            delivery="endogenous",
        ),
    )
    r_diff_c = Observation(
        observation_id="p3",
        source="test",
        endpoint="elution_observation",
        peptide="GILGFVFTL",
        mhc=(mhc_i,),
        context=Context(
            source_n="LLTEVETPIRNE",
            source_c="DDDDDDDDDDDD",
            enzyme="proteasome_20s",
            delivery="endogenous",
        ),
    )

    with torch.no_grad():
        panels = model.predict_panel([r_base, r_diff_mhc_ms, r_diff_n, r_diff_c])

    expected_keys = {
        "cleavage",
        "cleavage_n_term",
        "cleavage_c_term",
        "proteasome_20s",
        "proteasome_20s_n_term",
        "proteasome_20s_c_term",
        "immunoproteasome_20s",
        "immunoproteasome_20s_n_term",
        "immunoproteasome_20s_c_term",
        "erap1_trimming",
        "erap2_trimming",
        "transport",
        "tap_transport",
        "tap_ic50",
        "endogenous_processing_score",
    }
    p0, p1, p2, p3 = [p["processing"] for p in panels]
    assert expected_keys.issubset(set(p0.keys()))

    # Strict MHC-freedom & MS-assay-freedom invariant across ALL processing outputs!
    for k in expected_keys:
        v0 = float(p0[k][0].item())
        v1 = float(p1[k][0].item())
        assert abs(v0 - v1) < 1e-6, f"Processing output {k} leaked MHC/MS: {v0} vs {v1}"

    # Step-0 tap_ic50 starts near physical prior_bias=3.0 (1000 nM)
    assert 1.5 < float(p0["tap_ic50"][0].item()) < 4.5

    # N-flank perturbation moves N-boundary; C-flank perturbation moves C-boundary
    assert (
        abs(float(p0["cleavage_n_term"][0].item()) - float(p2["cleavage_n_term"][0].item())) > 1e-5
    )
    assert (
        abs(float(p0["cleavage_c_term"][0].item()) - float(p3["cleavage_c_term"][0].item())) > 1e-5
    )

    # Train-step gradients flow cleanly to split boundary projections & tap_ic50
    model.train()
    train_rows = [
        Observation(
            observation_id="t0",
            source="soh2024_digestion",
            endpoint="digest_observation",
            peptide="GILGFVFTL",
            context=Context(
                source_n="LLTEVETP",
                source_c="TVPSERGL",
                n_terminus=False,
                c_terminus=False,
                enzyme="proteasome_20s",
                delivery="protein",
            ),
            value=1.0,
            unit="binary",
            provenance={"cut_boundary": "both"},
        ),
        Observation(
            observation_id="t1",
            source="soh2024_digestion",
            endpoint="digest_observation",
            peptide="NLVPMVATV",
            context=Context(
                source_n="AAAAAAAA",
                source_c="GGGGGGGG",
                n_terminus=False,
                c_terminus=False,
                enzyme="proteasome_20s",
                delivery="protein",
            ),
            value=0.0,
            unit="binary",
            provenance={"cut_boundary": "both"},
        ),
        Observation(
            observation_id="t2",
            source="peters_2003_tap_affinity",
            endpoint="tap_ic50",
            peptide="SLYNTVATL",
            context=Context(enzyme="tap", delivery="peptide"),
            value=150.0,
            unit="nM",
            qualifier="=",
        ),
        Observation(
            observation_id="t3",
            source="peters_2003_tap_affinity",
            endpoint="tap_ic50",
            peptide="AAAAAAAAA",
            context=Context(enzyme="tap", delivery="peptide"),
            value=45000.0,
            unit="nM",
            qualifier="=",
        ),
        Observation(
            observation_id="t4",
            source="deeptap_2023_tap_classification",
            endpoint="tap_transport",
            peptide="SLYNTVATL",
            context=Context(enzyme="tap", delivery="peptide"),
            value=1.0,
            unit="binary",
        ),
    ]
    plan = _build_v8_plan(train_rows)
    assert plan.tap_reg_w > 0.0
    assert plan.tap_pair_groups == 1
    assert plan.proc_bn_w > 0.0 and plan.proc_bc_w > 0.0
    loss, metrics = _compute_v8_chunk(model, train_rows, plan)
    assert torch.isfinite(loss)
    assert metrics["loss_processing"] > 0.0
    loss.backward()

    n_grad = sum(
        float(p.grad.abs().sum().item())
        for p in model.proc_n_boundary_proj.parameters()
        if p.grad is not None
    )
    c_grad = sum(
        float(p.grad.abs().sum().item())
        for p in model.proc_c_boundary_proj.parameters()
        if p.grad is not None
    )
    assert n_grad > 0.0 and c_grad > 0.0

    # Enzyme contrast loss cleanly excludes TAP (not a protease)
    ec_loss, _ = compute_v8_enzyme_contrast_loss(model, train_rows)
    assert ec_loss is None

    # evaluate_q1_direct_cleavage reports spearman/rmse for tap_ic50 and auroc for binary rows
    q1_eval = evaluate_q1_direct_cleavage(model, train_rows)
    assert "peters_2003_tap_affinity__tap__tap_ic50" in q1_eval
    assert "rmse_log10" in q1_eval["peters_2003_tap_affinity__tap__tap_ic50"]
    assert "soh2024_digestion__proteasome_20s" in q1_eval
    assert "auroc" in q1_eval["soh2024_digestion__proteasome_20s"]


def test_legacy_30_head_wave_cd_checkpoint_loads_strictly_with_zero_drift() -> None:
    torch.manual_seed(11)
    cfg = _tiny_v8_cfg()
    model_a = PrestoV8(cfg)
    model_a.eval()

    row = Observation(
        observation_id="leg0",
        source="test",
        endpoint="elution_observation",
        peptide="GILGFVFTL",
        mhc=(resolve_mhc("HLA-A*02:01"),),
        context=Context(
            source_n="LLTEVETP",
            source_c="TVPSERGL",
            enzyme="proteasome_20s",
            delivery="endogenous",
        ),
    )
    with torch.no_grad():
        pa = model_a.predict_panel([row])[0]

    # Simulate an older Wave C / Wave D checkpoint (30 canonical outputs, no split boundary heads)
    legacy_sd = {
        k: v.clone()
        for k, v in model_a.state_dict().items()
        if not k.startswith(
            (
                "proc_n_boundary_proj.",
                "proc_c_boundary_proj.",
                "endog_proc_weights_raw",
                "endog_proc_res_scale",
            )
        )
    }
    legacy_sd["output_types.type_emb.weight"] = legacy_sd["output_types.type_emb.weight"][
        :30
    ].clone()
    legacy_sd["output_types.type_prior_bias"] = legacy_sd["output_types.type_prior_bias"][
        :30
    ].clone()

    model_b = PrestoV8(cfg)
    model_b.load_state_dict(legacy_sd, strict=True)
    model_b.eval()

    with torch.no_grad():
        pb = model_b.predict_panel([row])[0]

    assert (
        abs(
            float(pa["binding"]["canonical_kd"][0].item())
            - float(pb["binding"]["canonical_kd"][0].item())
        )
        < 1e-6
    )
    assert (
        abs(
            float(pa["presentation"]["surface_presentation"][0].item())
            - float(pb["presentation"]["surface_presentation"][0].item())
        )
        < 1e-6
    )
    assert (
        abs(
            float(pa["processing"]["cleavage"][0].item())
            - float(pb["processing"]["cleavage"][0].item())
        )
        < 1e-6
    )
    assert (
        abs(
            float(pa["processing"]["transport"][0].item())
            - float(pb["processing"]["transport"][0].item())
        )
        < 1e-6
    )
