"""Unit tests for Wave 7 PR 1: Hitlist 2.109+ full quant MS (v2) + mechanistic processing (v1)."""

from __future__ import annotations

import pandas as pd
import pytest

from presto.data.hitlist_binding_expansion import FastGrooveResolver
from presto.data.modular_sources import (
    MANIFEST_VERSION,
    ObservationIndex,
    discover_corpus_sources,
)
from presto.data.quantitative_processing_ingestion import (
    build_hitlist_quant_ms_generic_contrasts,
    build_mapp_proteasome_contrasts,
    build_mechanistic_processing_v1,
)
from presto.models.defaults import default_model_config
from presto.models.presto import Presto, PrestoConfig
from presto.training.apc_contrasts import (
    APCContrastPool,
    apc_contrast_loss,
    flatten_apc_contrast_rows,
)


def test_wave7_pr1_generic_quant_ms_and_mapp_and_embargo(tmp_path):
    """Generic builder handles Class I/II/mouse/HLA-E/MAPP contrasts & drops embargo leaks."""
    quant_pq = tmp_path / "quantitative_ms.parquet"
    rows = [
        # Class II HLA-DM transfection (olsson_2022) - exact + right-censored gain + embargoed leak
        dict(
            dataset_id="olsson_2022_dodm_ratio",
            pmid="35000000",
            mhc_class="II",
            mhc_allele_set="HLA-DRA*01:01/DRB1*04:01",
            cell_line_name="T2",
            condition_id="t2_dr4_dm_only",
            control_condition_id="t2_dr4_no_dm_do",
            perturbation_target="HLA-DM",
            perturbation_mode="transfection",
            peptide="PKYVKQNTLKLAT",
            parent_protein_raw="sp|P03452|HEMA",
            measured_pool="hla_class_ii_elution",
            quantity_kind="intensity",
            quantitative_value=400.0,
            value_status="observed",
            log2_fc_vs_control=None,
            eligibility_status="admitted",
        ),
        dict(
            dataset_id="olsson_2022_dodm_ratio",
            pmid="35000000",
            mhc_class="II",
            mhc_allele_set="HLA-DRA*01:01/DRB1*04:01",
            cell_line_name="T2",
            condition_id="t2_dr4_no_dm_do",
            control_condition_id="",
            perturbation_target="",
            perturbation_mode="none",
            peptide="PKYVKQNTLKLAT",
            parent_protein_raw="sp|P03452|HEMA",
            measured_pool="hla_class_ii_elution",
            quantity_kind="intensity",
            quantitative_value=100.0,
            value_status="observed",
            log2_fc_vs_control=None,
            eligibility_status="admitted",
        ),
        # Embargoed leak peptide (must be dropped!)
        dict(
            dataset_id="olsson_2022_dodm_ratio",
            pmid="35000000",
            mhc_class="II",
            mhc_allele_set="HLA-DRA*01:01/DRB1*04:01",
            cell_line_name="T2",
            condition_id="t2_dr4_dm_only",
            control_condition_id="t2_dr4_no_dm_do",
            perturbation_target="HLA-DM",
            perturbation_mode="transfection",
            peptide="LEAKPEPTIDEAA",
            parent_protein_raw="",
            measured_pool="hla_class_ii_elution",
            quantity_kind="intensity",
            quantitative_value=500.0,
            value_status="observed",
            log2_fc_vs_control=None,
            eligibility_status="admitted",
        ),
        dict(
            dataset_id="olsson_2022_dodm_ratio",
            pmid="35000000",
            mhc_class="II",
            mhc_allele_set="HLA-DRA*01:01/DRB1*04:01",
            cell_line_name="T2",
            condition_id="t2_dr4_no_dm_do",
            control_condition_id="",
            perturbation_target="",
            perturbation_mode="none",
            peptide="LEAKPEPTIDEAA",
            parent_protein_raw="",
            measured_pool="hla_class_ii_elution",
            quantity_kind="intensity",
            quantitative_value=100.0,
            value_status="observed",
            log2_fc_vs_control=None,
            eligibility_status="admitted",
        ),
        # Targeted AQUA-PRM HLA-E (tsao_2024)
        dict(
            dataset_id="tsao_2024_erap_hlae",
            pmid="38000000",
            mhc_class="I",
            mhc_allele_set="HLA-E",
            cell_line_name="HCT116",
            condition_id="hct116_erap1_ko",
            control_condition_id="hct116_ntc",
            perturbation_target="ERAP1",
            perturbation_mode="knockout",
            peptide="VMAPRTLIL",
            parent_protein_raw="",
            measured_pool="hla_e_elution",
            quantity_kind="abundance",
            quantitative_value=25.0,
            value_status="observed",
            log2_fc_vs_control=None,
            eligibility_status="admitted",
        ),
        dict(
            dataset_id="tsao_2024_erap_hlae",
            pmid="38000000",
            mhc_class="I",
            mhc_allele_set="HLA-E",
            cell_line_name="HCT116",
            condition_id="hct116_ntc",
            control_condition_id="",
            perturbation_target="",
            perturbation_mode="none",
            peptide="VMAPRTLIL",
            parent_protein_raw="",
            measured_pool="hla_e_elution",
            quantity_kind="abundance",
            quantitative_value=100.0,
            value_status="observed",
            log2_fc_vs_control=None,
            eligibility_status="admitted",
        ),
        # MAPP proteasome epoxomicin contrast (admitted + capture_control_iso must be dropped!)
        dict(
            dataset_id="wolf_levy_2018_mapp_epoxomicin",
            pmid="30200000",
            mhc_class="",
            mhc_allele_set="",
            cell_line_name="HEK293",
            condition_id="hek293_mapp_alpha6_epoxo",
            control_condition_id="hek293_mapp_alpha6_ut",
            perturbation_target="proteasome",
            perturbation_mode="inhibitor",
            peptide="NLVPMVATV",
            parent_protein_raw="",
            measured_pool="proteasome_associated_peptides",
            quantity_kind="intensity",
            quantitative_value=20.0,
            value_status="observed",
            log2_fc_vs_control=None,
            eligibility_status="admitted",
        ),
        dict(
            dataset_id="wolf_levy_2018_mapp_epoxomicin",
            pmid="30200000",
            mhc_class="",
            mhc_allele_set="",
            cell_line_name="HEK293",
            condition_id="hek293_mapp_alpha6_ut",
            control_condition_id="",
            perturbation_target="",
            perturbation_mode="none",
            peptide="NLVPMVATV",
            parent_protein_raw="",
            measured_pool="proteasome_associated_peptides",
            quantity_kind="intensity",
            quantitative_value=160.0,
            value_status="observed",
            log2_fc_vs_control=None,
            eligibility_status="admitted",
        ),
    ]
    pd.DataFrame(rows).to_parquet(quant_pq, index=False)

    resolver = FastGrooveResolver()
    excl = {"LEAKPEPTLDEAA"}  # I->L normalized matches LEAKPEPTIDEAA!
    obs_gen, rec_gen = build_hitlist_quant_ms_generic_contrasts(
        quant_pq, resolver, excluded_il_keys=excl
    )
    assert len(obs_gen) == 2
    assert rec_gen["olsson_2022_dodm_ratio"]["filter_stats"]["dropped_val_test_leak"] == 1
    by_ds = {o.provenance["study_id"]: o for o in obs_gen}
    dm_obs = by_ds["olsson_2022_dodm_ratio"]
    assert dm_obs.mhc[0].mhc_class == "II"
    assert dm_obs.provenance["apc_quantitative_contrast"]["target_log2_fc"] == pytest.approx(2.0)
    assert dm_obs.provenance["apc_quantitative_contrast"]["control_components"] == {
        "HLA-DM": "lost"
    }
    hlae_obs = by_ds["tsao_2024_erap_hlae"]
    assert hlae_obs.mhc[0].mhc_class == "I"
    assert (
        hlae_obs.provenance["apc_quantitative_contrast"]["calibration_mode"] == "targeted_absolute"
    )
    assert hlae_obs.provenance["apc_quantitative_contrast"]["target_log2_fc"] == pytest.approx(-2.0)

    obs_mapp, rec_mapp = build_mapp_proteasome_contrasts(quant_pq, resolver, excluded_il_keys=excl)
    assert len(obs_mapp) == 1
    m_obs = obs_mapp[0]
    assert (
        m_obs.provenance["apc_quantitative_contrast"]["calibration_mode"]
        == "mapp_proteasome_relative"
    )
    assert m_obs.provenance["apc_quantitative_contrast"]["target_log2_fc"] == pytest.approx(-3.0)
    assert m_obs.context.processing_pathways["cytosolic_proteasome"].state == "present"
    assert m_obs.context.processing_pathways["tap_transport"].state == "absent"


def test_wave7_pr1_mechanistic_processing_and_apc_pool_grad_flow(tmp_path):
    """Morozov TAPBPR + Marijt TEIPP build cleanly and flow gradients into PR #194/#195 modules."""
    proc_pq = tmp_path / "processing_assays.parquet"
    rows = [
        dict(
            dataset_id="mcshan_morozov_2021_tapbpr",
            mhc_class="I",
            mhc_allele_set="HLA-A*02:01",
            endpoint="mhc_capture_intensity",
            quant_value=120.0,
            quant_unit="mP",
            qualifier="=",
            tapbpr_present=True,
            perturbation_target="",
            perturbation_mode="none",
            peptide="KLLEIPDPDKNWATL",
            substrate_uniprot="",
            eligibility_status="admitted",
        ),
        dict(
            dataset_id="mcshan_morozov_2021_tapbpr",
            mhc_class="I",
            mhc_allele_set="HLA-A*02:01",
            endpoint="mhc_capture_intensity",
            quant_value=15.0,
            quant_unit="mP",
            qualifier="=",
            tapbpr_present=True,
            perturbation_target="TAPBPR",
            perturbation_mode="loss_of_function",
            peptide="KLLEIPDPDKNWATL",
            substrate_uniprot="",
            eligibility_status="admitted",
        ),
        dict(
            dataset_id="mcshan_morozov_2021_tapbpr",
            mhc_class="I",
            mhc_allele_set="HLA-A*02:01",
            endpoint="mhc_capture_intensity",
            quant_value=80.0,
            quant_unit="mP",
            qualifier="=",
            tapbpr_present=True,
            perturbation_target="",
            perturbation_mode="none",
            peptide="GILGFVFTL",
            substrate_uniprot="",
            eligibility_status="admitted",
        ),
        dict(
            dataset_id="mcshan_morozov_2021_tapbpr",
            mhc_class="I",
            mhc_allele_set="HLA-A*02:01",
            endpoint="mhc_capture_intensity",
            quant_value=40.0,
            quant_unit="mP",
            qualifier="=",
            tapbpr_present=True,
            perturbation_target="TAPBPR",
            perturbation_mode="loss_of_function",
            peptide="GILGFVFTL",
            substrate_uniprot="",
            eligibility_status="admitted",
        ),
        dict(
            dataset_id="marijt_2018_teipp_panel",
            mhc_class="I",
            mhc_allele_set="HLA-A*02:01",
            endpoint="mhc_capture_detection",
            quant_value=10.0,
            quant_unit="nM",
            qualifier="=",
            tapbpr_present=None,
            perturbation_target="TAP1",
            perturbation_mode="knockout",
            peptide="ALFSFVTAL",
            substrate_uniprot="",
            eligibility_status="admitted",
        ),
    ]
    pd.DataFrame(rows).to_parquet(proc_pq, index=False)

    out_pq = tmp_path / "mechanistic_processing_v1.parquet"
    rec = build_mechanistic_processing_v1(out_parquet=out_pq, proc_assays_parquet=proc_pq)
    assert rec["total_observations"] == 3
    assert rec["datasets"]["mcshan_morozov_2021_tapbpr"]["n_observations"] == 2
    assert rec["datasets"]["marijt_2018_teipp_panel"]["n_observations"] == 1

    # Verify discover_corpus_sources picks up mechanistic_processing_v1.parquet cleanly
    (tmp_path / "quantitative_apc_contrasts_v2.parquet").write_bytes(out_pq.read_bytes())
    sources, _ = discover_corpus_sources(
        tmp_path, include_quant_apc=True, include_mechanistic_processing=True
    )
    src_names = [s["source"] for s in sources]
    assert "hitlist_quant_apc_v2" in src_names
    assert "hitlist_mech_proc_v1" in src_names

    # Verify APCContrastPool loads control_pathways & flows grads into tapbpr + tap_escape
    import json

    man_path = tmp_path / "manifest.json"
    man_path.write_text(
        json.dumps(
            {
                "schema": MANIFEST_VERSION,
                "sources": [s for s in sources if s["source"] == "hitlist_mech_proc_v1"],
            }
        )
    )
    idx = ObservationIndex(man_path)
    cfg_d = default_model_config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        apc_expressive_asinh=True,
        apc_adaln_swiglu=True,
        continuous_length_encoder=True,
        composable_processing_pathways=True,
        source_context_abundance=True,
        imgt_pocket_slot_scheme="mhcseqs_union58",
    )
    cfg_d["interventions"] = ["knockout:TAP1"]
    model = Presto(PrestoConfig.from_dict(cfg_d))
    pool = APCContrastPool(idx, model.config)
    assert len(pool.quant_buckets) == 2

    import random

    _, _, q_draws = pool.draw(
        idx, random.Random(7), selectivity_per_step=0, yield_per_step=0, quant_per_step=6
    )
    assert len(q_draws) == 6
    flat_rows = flatten_apc_contrast_rows([], [], q_draws)
    model.train()
    model.zero_grad()
    outs = model(flat_rows)
    loss, parts = apc_contrast_loss(model, [], [], quant_draws=q_draws, precomputed_outputs=outs)
    assert loss is not None and float(loss.detach()) > 0.0
    loss.backward()
    assert float(model.elution_shared.tapbpr_edit_groove.weight.grad.abs().sum()) > 0.0
    assert float(model.elution_shared.source_loc_tap_escape.grad.abs().sum()) > 0.0
