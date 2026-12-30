"""Tests for builder recovery, species/APC/assay context tagging, & split processing outputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch

from presto.data.build_wave9_q1_and_species import _map_cleavage_enzyme
from presto.data.build_wave10_holistic_hitlist import (
    build_wave10_q1_processing_full,
    build_wave10_q3_quant_abundance,
    build_wave10_q4_ms1_detect,
    build_wave10_q5_nk_receptors,
    build_wave10_yeast_continuous,
)
from presto.data.ectodomain import resolve_mhc
from presto.data.modular import Context, Observation
from presto.data.modular_sources import read_observations_parquet
from presto.data.quantitative_processing_ingestion import resolve_mhc_tuple
from presto.models.ms_assay import validate_ms_assay_context
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.train_v8 import (
    _build_v8_plan,
    _compute_v8_chunk,
    _yeast_arm_group_key,
    _yeast_xal_group_key,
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
        q0_arch="sliding_softpocket_fixed",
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
    # Cell-free absent machinery MUST stay in processing_pathways, NEVER as Component(state="lost")
    # so purified assays keep exact z_ctx == 0.0 and never contaminate cellular CRISPR KO vectors.
    assert "ERAP1" not in r_ic50.context.components
    assert r_ic50.context.processing_pathways["tap_transport"].state == "present"
    assert r_ic50.context.processing_pathways["erap_trimming"].state == "absent"
    assert r_ic50.context.processing_pathways["cytosolic_proteasome"].state == "absent"
    assert r_ic50.context.preparation["temperature_c"] == pytest.approx(25.0)
    assert r_ic50.assay_method is not None
    assert r_ic50.assay_method.preparation == "lysate"
    assert r_ic50.assay_method.mechanism == "competitive"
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
    assert "TAP1" not in r_c20.context.components
    assert r_c20.context.processing_pathways["tap_transport"].state == "absent"
    assert r_c20.assay_method is not None
    assert r_c20.assay_method.preparation == "purified"
    assert r_c20.assay_method.mechanism == "direct"

    r_erap = next(r for r in rows if r.source == "maben_2021_erap1_kinetics")
    assert r_erap.context.enzyme == "erap1"
    assert r_erap.context.source_n == "L"
    assert r_erap.provenance["cut_boundary"] == "n_term"

    # End-to-end causal check: ALL cell-free processing rows produce exact z_ctx == 0.0!
    model = PrestoV8(_tiny_v8_cfg())
    model.eval()
    with torch.no_grad():
        aux_seqs = model.ctx_encoder.collect_context_sequences(rows)
        enc_pooled, _ = model._encode_all([], aux_seqs=aux_seqs)
        z_ctx = model.ctx_encoder.forward_batch(
            rows, enc_pooled, device=torch.device("cpu"), dtype=torch.float32
        )
    assert torch.allclose(z_ctx, torch.zeros_like(z_ctx), atol=1e-7)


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
            # ±HLA-DM absent_vs_present -> recovered with HLA-DM context & cellular yeast prep
            {
                "dataset_id": "rappazzo_2020_scmhc2_yeast",
                "eligibility_status": "admitted",
                "arm_id": "dr401_9mer_minus_dm",
                "perturbation_mode": "absent_vs_present",
                "perturbation_target": "HLA-DM",
                "mhc_allele_set": "HLA-DRB1*04:01",
                "mhc_species": "Homo sapiens",
                "active_machinery": "HLA-DRA*01:01;HLA-DRB1*04:01",
                "absent_machinery": "HLA-DM",
                "extraction_method": "purified_in_vitro",
                "prep_protocol": "yeast_display_scmhc2_3c_cleavage_hla_dm_exchange",
                "assay_method": "yeast_display_scmhc2_3c_cleavage_selection",
                "peptide": "PKYVKQNTLKLAT",
                "value_status": "observed",
                "display_enrichment_score": 1.1,
            },
            {
                "dataset_id": "rappazzo_2020_scmhc2_yeast",
                "eligibility_status": "admitted",
                "arm_id": "dr401_9mer_plus_dm",
                "perturbation_mode": "absent_vs_present",
                "perturbation_target": "HLA-DM",
                "mhc_allele_set": "HLA-DRB1*04:01",
                "mhc_species": "Homo sapiens",
                "active_machinery": "HLA-DM;HLA-DRA*01:01;HLA-DRB1*04:01",
                "absent_machinery": "",
                "extraction_method": "purified_in_vitro",
                "prep_protocol": "yeast_display_scmhc2_3c_cleavage_hla_dm_exchange",
                "assay_method": "yeast_display_scmhc2_3c_cleavage_selection",
                "peptide": "PKYVKQNTLKLAT",
                "value_status": "observed",
                "display_enrichment_score": 2.9,
            },
            # Soluble FP IC50 validation (perturbation_mode="none") -> purified + z_ctx == 0.0
            {
                "dataset_id": "rappazzo_2020_scmhc2_yeast",
                "eligibility_status": "admitted",
                "arm_id": "dr401_soluble_ic50_fig3b",
                "perturbation_mode": "none",
                "perturbation_target": "",
                "endpoint": "mhc_binding_ic50",
                "mhc_allele_set": "HLA-DRB1*04:01",
                "mhc_species": "Homo sapiens",
                "active_machinery": "HLA-DRA*01:01;HLA-DRB1*04:01",
                "absent_machinery": "HLA-DM",
                "extraction_method": "purified_in_vitro",
                "prep_protocol": "soluble_mhc2_fp_competition",
                "assay_method": "fluorescence_polarization_competition_ic50",
                "peptide": "PKYVKQNTLKLAT",
                "value_status": "observed",
                "quant_value": 125.0,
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
    assert "dr401_soluble_ic50_fig3b" in arms
    assert "mylu_b67_01_dmqqpw" not in arms

    r_minus = arms["dr401_9mer_minus_dm"]
    r_plus = arms["dr401_9mer_plus_dm"]
    r_sol = arms["dr401_soluble_ic50_fig3b"]
    assert r_minus.context.components["HLA-DM"].state == "lost"
    assert r_minus.context.processing_pathways["class2_dm_editing"].state == "absent"
    assert r_minus.assay_method is not None and r_minus.assay_method.preparation == "cellular"
    assert r_plus.context.components["HLA-DM"].state == "intact"
    assert r_plus.context.processing_pathways["class2_dm_editing"].state == "present"
    assert "HLA-DM" not in r_sol.context.components
    assert r_sol.context.processing_pathways["class2_dm_editing"].state == "absent"
    assert r_sol.assay_method is not None
    assert r_sol.assay_method.preparation == "purified"
    assert r_sol.assay_method.mechanism == "competitive"

    # Cross-arm z-score isolation: -HLA-DM and +HLA-DM NEVER collide in the same ranking group!
    assert _yeast_arm_group_key(r_minus) != _yeast_arm_group_key(r_plus)
    assert _yeast_xal_group_key(r_minus) != _yeast_xal_group_key(r_plus)

    # Causal z_ctx check: -HLA-DM perturbation has non-zero z_ctx, while +HLA-DM & soluble are 0.0
    model = PrestoV8(_tiny_v8_cfg())
    model.eval()
    check_rows = [r_minus, r_plus, r_sol]
    with torch.no_grad():
        aux_seqs = model.ctx_encoder.collect_context_sequences(check_rows)
        enc_pooled, _ = model._encode_all([], aux_seqs=aux_seqs)
        z_ctx = model.ctx_encoder.forward_batch(
            check_rows, enc_pooled, device=torch.device("cpu"), dtype=torch.float32
        )
    assert float(z_ctx[0].abs().sum().item()) > 1e-6
    assert torch.allclose(z_ctx[1:], torch.zeros_like(z_ctx[1:]), atol=1e-7)


def test_wave10_q3_q4_q5_metadata_and_z_ctx_purity(tmp_path: Path) -> None:
    pa_q4 = pd.DataFrame(
        [
            {
                "dataset_id": "proteometools_ms1",
                "eligibility_status": "admitted",
                "peptide": "GILGFVFTL",
                "quant_value": 1.2e8,
            },
            {
                "dataset_id": "proteometools_ms1",
                "eligibility_status": "planned_unobserved_synthesis_or_ms",
                "peptide": "WWWWWWWWW",
                "quant_value": None,
            },
        ]
    )
    q4_pq = tmp_path / "q4.parquet"
    build_wave10_q4_ms1_detect(q4_pq, pa_q4, is_protected=lambda _p: False, prot_meta={})
    q4_rows = read_observations_parquet(q4_pq)
    assert len(q4_rows) == 2
    for r in q4_rows:
        assert r.context.delivery == "peptide"
        assert r.context.species["antigen"] == "synthetic_library"
        assert r.context.processing_pathways["cytosolic_proteasome"].state == "absent"
        assert r.assay_method is not None and r.assay_method.preparation == "purified"
        validate_ms_assay_context(r.context.ms_assay)

    pa_q5 = pd.DataFrame(
        [
            {
                "dataset_id": "huisman_2023_hlae_nkg2x",
                "eligibility_status": "admitted",
                "peptide": "VMAPRTLVL",
                "mhc_allele_set": "HLA-E*01:03",
                "effector_receptor_family": "nkg2a_cd94",
                "quant_value": 5000.0,
                "organism_name": "Homo sapiens",
                "mhc_species": "Homo sapiens",
                "b2m_species": "Homo sapiens",
                "effector_species": "Homo sapiens",
                "source_organism": "synthetic",
                "active_machinery": "B2M;HLA-E;KLRC1;KLRD1",
                "absent_machinery": "ERAP1;TAP1;TAP2;proteasome",
                "extraction_method": "synthetic_pool",
                "prep_protocol": "yeast_display_single_chain_trimer",
                "assay_method": "yeast_display_nkg2x_tetramer_selection_ngs",
            },
            {
                "dataset_id": "lin_2023_hlae_sp_nkg2",
                "eligibility_status": "admitted",
                "peptide": "VMAPRTLIL",
                "mhc_allele_set": "HLA-E*01:03",
                "effector_receptor_family": "nkg2c_cd94",
                "quant_value": 42.0,
                "organism_name": "Homo sapiens",
                "mhc_species": "Homo sapiens",
                "effector_species": "Homo sapiens",
                "source_organism": "Homo sapiens",
                "active_machinery": "B2M;HLA-E;KLRC2;KLRD1;SPP",
                "absent_machinery": "",
                "extraction_method": "whole_cell_lysate",
                "prep_protocol": "endogenous_signal_peptide_transfection",
                "assay_method": "jurkat_cd94_nkg2x_cd69_flow_cytometry",
            },
        ]
    )
    q5_pq = tmp_path / "q5.parquet"
    build_wave10_q5_nk_receptors(
        q5_pq, pa_q5, is_protected=lambda _p: False, prot_meta={}, mhc_cache={}
    )
    q5_rows = read_observations_parquet(q5_pq)
    by_src = {r.source: r for r in q5_rows}
    assert by_src["huisman_2023_hlae_nkg2x"].context.delivery == "preformed_pmhc"
    assert by_src["huisman_2023_hlae_nkg2x"].context.coreceptor == "neither"
    assert by_src["huisman_2023_hlae_nkg2x"].context.species["immune"] == "Homo sapiens"
    assert "TAP1" not in by_src["huisman_2023_hlae_nkg2x"].context.components
    assert by_src["lin_2023_hlae_sp_nkg2"].context.delivery == "endogenous"

    qm_q3 = pd.DataFrame(
        [
            {
                "dataset_id": "pollock_2021_tomahaq",
                "eligibility_status": "admitted",
                "peptide": pep_p,
                "mhc_allele_set": "H2-Kb",
                "quantitative_value": 15000.0 + idx * 1000.0,
                "organism_name": "Mus musculus",
                "source_organism": "Mus musculus",
                "mhc_species": "Mus musculus",
                "cell_line_name": "MC38",
                "quantification_method": "TOMAHAQ",
                "instrument": "Orbitrap Fusion Lumos",
                "acquisition_mode": "TOMAHAQ",
                "fragmentation": "HCD",
                "prep_protocol": "acid_elution_ip",
            }
            for idx, pep_p in enumerate(("SIINFEKL", "KSPWFTTL", "RGYVYQGL"))
        ]
        + [
            {
                "dataset_id": "wu_2019_lc_mrm",
                "eligibility_status": "admitted",
                "peptide": "ASNENMETM",
                "mhc_allele_set": "H2-Db",
                "quantitative_value": 420.0,
                "organism_name": "Mus musculus",
                "source_organism": "Influenza A virus",
                "mhc_species": "Mus musculus",
                "quantification_method": "LC_MRM",
                "instrument": "QTRAP 5500",
                "acquisition_mode": "MRM",
                "fragmentation": "CID",
                "prep_protocol": "acid_elution_ip",
            },
        ]
    )
    pa_q3 = pd.DataFrame(
        [
            {
                "dataset_id": "morales_2025_hlag_hcmv",
                "eligibility_status": "admitted",
                "peptide": "RIIPRHLQL",
                "mhc_allele_set": "HLA-G*01:01",
                "organism_name": "Mus musculus",
                "mhc_species": "Homo sapiens",
                "source_organism": "Human cytomegalovirus",
                "extraction_method": "synthetic_pool",
                "prep_protocol": "rma_s_peptide_pulsing",
                "assay_method": "rma_s_surface_stabilization_flow_cytometry",
            },
            {
                "dataset_id": "morales_2025_hlag_hcmv",
                "eligibility_status": "admitted",
                "peptide": "RIIPRHLQL",
                "mhc_allele_set": "HLA-G*01:01",
                "organism_name": "Homo sapiens",
                "mhc_species": "Homo sapiens",
                "source_organism": "Human cytomegalovirus",
                "extraction_method": "whole_cell_ip",
                "prep_protocol": "hla_g_ip_elution",
                "assay_method": "hla_g_immunopeptidomics_lc_msms",
            },
        ]
    )
    q3_pq = tmp_path / "q3.parquet"
    build_wave10_q3_quant_abundance(
        q3_pq, qm_q3, pa_q3, is_protected=lambda _p: False, prot_meta={}, mhc_cache={}
    )
    q3_rows = read_observations_parquet(q3_pq)
    r_pol = next(r for r in q3_rows if r.source == "pollock_2021_tomahaq")
    assert r_pol.context.species["apc"] == "Mus musculus"
    assert r_pol.context.cell_type == "MC38"
    assert r_pol.context.ms_assay["acquisition_scheme"] == "targeted_ms3"
    assert r_pol.context.ms_assay["labeling_chemistry"] == "tmt_itraq"
    validate_ms_assay_context(r_pol.context.ms_assay)

    r_wu = next(r for r in q3_rows if r.source == "wu_2019_lc_mrm")
    assert r_wu.context.species["antigen"] == "Influenza A virus"
    assert r_wu.context.ms_assay["acquisition_scheme"] == "targeted_ms2"
    assert r_wu.context.ms_assay["analyzer_family"] == "triple_quad"
    validate_ms_assay_context(r_wu.context.ms_assay)

    mor_delivs = {r.context.delivery: r for r in q3_rows if r.source == "morales_2025_hlag_hcmv"}
    assert set(mor_delivs) == {"peptide", "endogenous"}
    assert mor_delivs["endogenous"].context.ms_assay["acquisition_scheme"] == "dda"
    assert mor_delivs["peptide"].context.ms_assay == {}
    assert mor_delivs["peptide"].assay_method is not None
    assert mor_delivs["peptide"].assay_method.mechanism == "stabilization"

    # Cell-free Q4 & Q5 rows produce exact z_ctx == 0.0!
    model = PrestoV8(_tiny_v8_cfg())
    model.eval()
    cf_rows = q4_rows + q5_rows
    with torch.no_grad():
        aux_seqs = model.ctx_encoder.collect_context_sequences(cf_rows)
        enc_pooled, _ = model._encode_all([], aux_seqs=aux_seqs)
        z_cf = model.ctx_encoder.forward_batch(
            cf_rows, enc_pooled, device=torch.device("cpu"), dtype=torch.float32
        )
    assert torch.allclose(z_cf, torch.zeros_like(z_cf), atol=1e-7)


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
