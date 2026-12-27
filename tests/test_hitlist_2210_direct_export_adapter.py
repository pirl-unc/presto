"""End-to-end tests for Hitlist 2.210.0 (#1730) 4-table direct adapter & PrestoV8 parity."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from presto.data.corpus_builder import ClassSeparatedProtectedIndex
from presto.data.corpus_loader import (
    build_apc_contrast_pool_from_contrasts,
    extract_dia_vs_dda_pairs_from_contrasts,
    is_hitlist_unified_export_dir,
    load_hitlist_unified_export,
    load_protected_embargo_sidecar,
    save_protected_embargo_sidecar,
)
from presto.data.modular import MHCInput
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.apc_contrasts import QUANT_CONTRAST_KEY
from presto.training.train_v8 import train_step_v8

_G1 = "GSHSMRYFDTAVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASPRGEPRAPWVEQEGPEYWDRETQKYKRQAQTDRVSLRNLRGYYNQSEA"
_G2 = "GSHTLQWMYGCDVGPDGRLLRGYDQYAYDGKDYIALNEDLRSWTAADTAAQITQRKWEAAREAEQRRAYLEGECVEWLRRYLENGKETLQR"
_G1_II = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
_G2_II = (
    "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQ"
)


def _write_hitlist_2210_fixture(root: Path) -> Path:
    obs_dir = root / "observations"
    obs_dir.mkdir(parents=True, exist_ok=True)

    pq.write_table(
        pa.table(
            {
                "mhc_id": pa.array([0, 1], type=pa.int32()),
                "canonical_allele": ["HLA-A*02:01", "HLA-DRB1*01:01"],
                "mhc_class": ["I", "II"],
                "gene": ["HLA-A", "HLA-DRB1"],
                "species": ["human", "human"],
                "species_category": ["human", "human"],
                "is_mutant": [False, False],
                "groove1": [_G1, _G1_II],
                "groove2": [_G2, _G2_II],
                "stalk1": ["D" * 40, "D" * 40],
                "stalk2": ["E" * 40, "E" * 40],
                "binding_groove": ["A" * 87, "A" * 87],
                "groove_surface": ["B" * 40, "B" * 40],
                "aliases": ["A2", "DR1"],
            }
        ),
        root / "mhc_catalog.parquet",
    )

    pq.write_table(
        pa.table(
            {
                "proteome_id": ["human_r112"],
                "protein_id": ["P00001"],
                "species": ["human"],
                "gene_id": ["ENSG00000000001"],
                "gene_name": ["TEST1"],
                "sequence": ["MAAACDEFGHIKLMNPQRSTVWYAAAGILGFVFTLAAAPKYVKQNTLKLATAAA"],
                "sequence_length": pa.array([54], type=pa.int32()),
                "subcellular_localization": ["cytosolic"],
                "primary_subcellular_localization": ["cytosolic"],
            }
        ),
        root / "proteomes.parquet",
    )

    def _w(mod: str, cols: dict[str, object]) -> int:
        tbl = pa.table(cols)
        pq.write_table(tbl, obs_dir / f"{mod}.parquet")
        return int(tbl.num_rows)

    tot = 0
    # 1. Class I elution MS (includes one Class I embargo peptide + one valid peptide)
    tot += _w(
        "class1_elution_ms",
        {
            "observation_id": ["e1_ok", "e1_leak"],
            "modality": ["class1_elution_ms", "class1_elution_ms"],
            "endpoint": ["elution_ms", "elution_ms"],
            "dataset_id": ["ds_ms1", "ds_ms1"],
            "study_id": ["pmid:1001", "pmid:1001"],
            "pmid": pa.array([1001, 1001], type=pa.int64()),
            "split": ["train", "train"],
            "peptide": ["GILGFVFTL", "SIINFEKL"],
            "mhc_ids": pa.array([[0], [0]], type=pa.list_(pa.int32())),
            "mhc_class": ["I", "I"],
            "value": pa.array([1.0, 1.0], type=pa.float64()),
            "qualifier": ["=", "="],
            "unit": ["binary", "binary"],
            "source_log2_tpm": pa.array([3.0, 2.0], type=pa.float32()),
            "ms_acquisition_scheme": ["dia_pasef", "dda"],
        },
    )
    # 2. Class II elution MS (reusing SIINFEKL-like Class I embargoed pep MUST NOT block Class II!)
    tot += _w(
        "class2_elution_ms",
        {
            "observation_id": ["e2_ok", "e2_c1pep"],
            "modality": ["class2_elution_ms", "class2_elution_ms"],
            "endpoint": ["elution_ms", "elution_ms"],
            "dataset_id": ["ds_ms2", "ds_ms2"],
            "study_id": ["pmid:1002", "pmid:1002"],
            "pmid": pa.array([1002, 1002], type=pa.int64()),
            "split": ["train", "train"],
            "peptide": ["PKYVKQNTLKLAT", "AAASIINFEKLAAA"],
            "mhc_ids": pa.array([[1], [1]], type=pa.list_(pa.int32())),
            "mhc_class": ["II", "II"],
            "value": pa.array([1.0, 1.0], type=pa.float64()),
            "qualifier": ["=", "="],
            "unit": ["binary", "binary"],
        },
    )
    # 3. Untyped elution MS
    tot += _w(
        "untyped_elution_ms",
        {
            "observation_id": ["eu_1"],
            "modality": ["untyped_elution_ms"],
            "endpoint": ["elution_ms"],
            "dataset_id": ["ds_untyped"],
            "study_id": ["pmid:1003"],
            "split": ["train"],
            "peptide": ["NLVPMVATV"],
            "mhc_ids": pa.array([[]], type=pa.list_(pa.int32())),
            "mhc_class": [""],
            "value": pa.array([1.0], type=pa.float64()),
            "qualifier": ["="],
            "unit": ["binary"],
        },
    )
    # 4. Binding & stability with Hitlist 2.210.0 measurement_kind + measurement_unit tokens
    tot += _w(
        "binding_and_stability",
        {
            "observation_id": ["b_ic50", "b_kd", "s_hl", "s_koff", "s_tm"],
            "modality": ["binding_and_stability"] * 5,
            "endpoint": [
                "ic50",
                "kd_approx_ic50",
                "half_life",
                "off_rate",
                "thermal_stability",
            ],
            "dataset_id": ["iedb_ba", "netmhciipan43", "harndahl", "harndahl", "jappe_tm"],
            "study_id": ["pmid:2001"] * 5,
            "split": ["train"] * 5,
            "peptide": [
                "GILGFVFTL",
                "PKYVKQNTLKLAT",
                "GILGFVFTL",
                "NLVPMVATV",
                "ELAGIGILTV",
            ],
            "mhc_ids": pa.array([[0], [1], [0], [0], [0]], type=pa.list_(pa.int32())),
            "mhc_class": ["I", "II", "I", "I", "I"],
            "value": pa.array([15.0, 40.0, 120.0, 0.001, 58.5], type=pa.float64()),
            "qualifier": ["=", "=", "=", "=", "="],
            "unit": ["nM", "nM", "min", "s^-1", "celsius"],
            "assay_preparation": ["purified"] * 5,
            "assay_mechanism": ["competitive", "competitive", "direct", "direct", "direct"],
            "assay_detector": [
                "fluorescence",
                "radioactivity",
                "fluorescence",
                "fluorescence",
                "fluorescence",
            ],
            "unit_review_status": ["verified"] * 5,
        },
    )
    # 5. T-cell immunogenicity with clone name "OT-I" in tcr_beta (must NOT become AA tcr_b!)
    tot += _w(
        "tcell_and_tcr",
        {
            "observation_id": ["tc_1", "tc_2"],
            "modality": ["tcell_and_tcr", "tcell_and_tcr"],
            "endpoint": ["th1_cytokine", "pmhc_multimer"],
            "tcell_assay_family": ["th1_cytokine", "pmhc_multimer"],
            "dataset_id": ["iedb_tc", "improve_2024"],
            "study_id": ["pmid:3001", "pmid:3002"],
            "split": ["train", "train"],
            "peptide": ["GILGFVFTL", "PKYVKQNTLKLAT"],
            "mhc_ids": pa.array([[0], [1]], type=pa.list_(pa.int32())),
            "mhc_class": ["I", "II"],
            "value": pa.array([1.0, 0.0], type=pa.float64()),
            "qualifier": ["=", "="],
            "unit": ["binary", "binary"],
            "tcr_alpha": ["", ""],
            "tcr_beta": ["OT-I", "DMF5"],
            "delivery_mode": ["peptide", "preformed_pmhc"],
            "coreceptor": ["CD8", "CD4"],
        },
    )
    # 6. Antigen processing (i20S proteasome, ERAP1, TAP IC50, synthetic MS1)
    tot += _w(
        "antigen_processing",
        {
            "observation_id": ["p_i20s", "p_erap", "p_tap", "p_ms1"],
            "modality": ["antigen_processing"] * 4,
            "endpoint": [
                "proteasome_cleavage",
                "erap_endpoint_fraction",
                "tap_ic50",
                "synthetic_ms1_response",
            ],
            "dataset_id": [
                "soh2024_digestion",
                "stamatakis_2020_erap1_erap2_irap",
                "peters_2003_tap_affinity",
                "proteometools_ms1",
            ],
            "study_id": ["pmid:4001", "pmid:4002", "pmid:4003", "pmid:4004"],
            "run_group_id": ["soh:i20s", "stam:erap1", "peters:tap", "pt:ms1"],
            "split": ["train"] * 4,
            "peptide": ["GILGFVFTL", "NLVPMVATV", "ELAGIGILTV", "FLPSDFFPSV"],
            "mhc_ids": pa.array([[], [], [], []], type=pa.list_(pa.int32())),
            "mhc_class": ["", "", "", ""],
            "value": pa.array([1.0, 1.0, 250.0, 1.0], type=pa.float64()),
            "qualifier": ["=", "=", "=", "="],
            "unit": ["binary", "fraction", "nM", "binary"],
            "active_machinery": ["PSMB8;PSMB9", "ERAP1", "TAP1;TAP2", ""],
            "processing_pathway": [
                "cell_free_proteasome_digest",
                "cell_free_erap_digest",
                "purified_tap_transport",
                "synthetic_ms_library",
            ],
            "source_n": ["AAA", "GGG", "", ""],
            "source_c": ["TTT", "CCC", "", ""],
        },
    )
    # 7. Bulk proteomics (includes an empty-peptide protein_group row that must be skipped)
    tot += _w(
        "bulk_proteomics",
        {
            "observation_id": ["bp_pep", "bp_prot"],
            "modality": ["bulk_proteomics", "bulk_proteomics"],
            "endpoint": ["bulk_peptide_detection", "bulk_protein_abundance"],
            "dataset_id": ["bekker_jensen", "ccle"],
            "study_id": ["pmid:5001", "pmid:5002"],
            "split": ["train", "train"],
            "peptide": ["GILGFVFTL", ""],
            "mhc_ids": pa.array([[], []], type=pa.list_(pa.int32())),
            "mhc_class": ["", ""],
            "value": pa.array([1.0, 5.2], type=pa.float64()),
            "qualifier": ["=", "="],
            "unit": ["binary", "intensity"],
        },
    )
    # 8. Yeast display & 9. NK receptor
    tot += _w(
        "yeast_display_binding",
        {
            "observation_id": ["y_1"],
            "modality": ["yeast_display_binding"],
            "endpoint": ["yeast_display_mhc_binding"],
            "dataset_id": ["rappazzo_2020_scmhc2_yeast"],
            "study_id": ["pmid:6001"],
            "run_group_id": ["dr1_round3"],
            "split": ["train"],
            "peptide": ["PKYVKQNTLKLAT"],
            "mhc_ids": pa.array([[1]], type=pa.list_(pa.int32())),
            "mhc_class": ["II"],
            "value": pa.array([2.5], type=pa.float64()),
            "qualifier": ["="],
            "unit": ["enrichment"],
        },
    )
    tot += _w(
        "nk_receptor_binding",
        {
            "observation_id": ["nk_1"],
            "modality": ["nk_receptor_binding"],
            "endpoint": ["nkg2_cd94_binding"],
            "dataset_id": ["huisman_2023_hlae_nkg2x"],
            "study_id": ["pmid:6002"],
            "run_group_id": ["nkg2a_sort"],
            "split": ["train"],
            "peptide": ["VMAPRTLVL"],
            "mhc_ids": pa.array([[0]], type=pa.list_(pa.int32())),
            "mhc_class": ["I"],
            "receptor_gene": ["NKG2A"],
            "value": pa.array([1.8], type=pa.float64()),
            "qualifier": ["="],
            "unit": ["enrichment"],
        },
    )
    # 10. Quantitative MS abundance (linear/log2 -> log10; below-LOD & missing -> "<")
    tot += _w(
        "quantitative_ms_abundance",
        {
            "observation_id": ["q_obs", "q_lod", "q_log2", "q_miss"],
            "modality": ["quantitative_ms_abundance"] * 4,
            "endpoint": ["peak_area"] * 4,
            "dataset_id": ["ds_qms"] * 4,
            "study_id": ["pmid:7001"] * 4,
            "run_group_id": ["runA"] * 4,
            "split": ["train"] * 4,
            "peptide": ["GILGFVFTL", "NLVPMVATV", "GLCTLVAML", "FLKEKGGL"],
            "mhc_ids": pa.array([[0], [0], [0], [0]], type=pa.list_(pa.int32())),
            "mhc_class": ["I"] * 4,
            "value": pa.array([10000.0, None, 20.0, None], type=pa.float64()),
            "qualifier": ["="] * 4,
            "unit": ["peak_area", "peak_area", "log2_intensity", "peak_area"],
            "value_status": ["observed", "below_lod", "observed", "missing"],
            "is_below_lod": [False, True, False, False],
            "lod_value": pa.array([100.0, 100.0, None, None], type=pa.float64()),
        },
    )
    # 11. LC Retention Time & 12. TIMS Ion Mobility
    tot += _w(
        "ms_retention_time",
        {
            "observation_id": ["rt_1"],
            "modality": ["ms_retention_time"],
            "endpoint": ["retention_time_min"],
            "dataset_id": ["ds_rt"],
            "study_id": ["pmid:7002"],
            "run_group_id": ["lc1"],
            "split": ["train"],
            "peptide": ["GILGFVFTL"],
            "peptide_proforma": ["GILGFVFTL"],
            "mhc_ids": pa.array([[]], type=pa.list_(pa.int32())),
            "mhc_class": [""],
            "value": pa.array([45.2], type=pa.float64()),
            "qualifier": ["="],
            "unit": ["min"],
        },
    )
    tot += _w(
        "ms_ion_mobility",
        {
            "observation_id": ["im_1"],
            "modality": ["ms_ion_mobility"],
            "endpoint": ["ion_mobility_inv_k0"],
            "dataset_id": ["ds_tims"],
            "study_id": ["pmid:7003"],
            "run_group_id": ["tims1"],
            "split": ["train"],
            "peptide": ["GILGFVFTL"],
            "peptide_proforma": ["GILGFVFTL"],
            "mhc_ids": pa.array([[]], type=pa.list_(pa.int32())),
            "mhc_class": [""],
            "value": pa.array([0.92], type=pa.float64()),
            "qualifier": ["="],
            "unit": ["1/K0"],
            "precursor_charge": pa.array([2], type=pa.int16()),
        },
    )

    # Table 4: Contrasts (APC KO + IFNG + yeast enrichment_delta skipped + DIA vs DDA log2->log10)
    pq.write_table(
        pa.table(
            {
                "contrast_id": ["c_tap1", "c_ifng", "c_yeast_skip", "c_diadda"],
                "contrast_type": [
                    "apc_perturbation",
                    "cytokine_stimulation",
                    "dm_editing",
                    "dia_vs_dda",
                ],
                "obs_id_a": ["q_obs", "q_obs", "q_obs", "q_obs"],
                "obs_id_b": ["q_lod", "q_lod", "q_lod", "q_lod"],
                "peptide": ["GILGFVFTL", "NLVPMVATV", "PKYVKQNTLKLAT", "GILGFVFTL"],
                "mhc_ids": pa.array([[0], [0], [1], [0]], type=pa.list_(pa.int32())),
                "dataset_id": [
                    "shapiro_2025_hap1",
                    "stopfer_2020_hipmhc_tmt",
                    "rappazzo_2020_scmhc2_yeast",
                    "ds_diadda",
                ],
                "study_id": ["pmid:40113210", "pmid:32488085", "pmid:6001", "pmid:8001"],
                "sample_group_id": ["hap1_tap1", "skmel5_ifng", "yeast_dm", "run_pair1"],
                "perturbation_target": ["TAP1", "IFNG", "HLA-DM", "acquisition_dia_vs_dda"],
                "condition_a": ["TAP1_KO", "IFNG_24h", "plus_dm", "s1_dia"],
                "condition_b": ["WT", "DMSO", "minus_dm", "s1_dda"],
                "delta_value": pa.array([-3.2, 2.1, 1.5, 1.0], type=pa.float32()),
                "delta_unit": [
                    "log2_fold_change",
                    "log2_fold_change",
                    "enrichment_delta",
                    "median_centered_log2_delta",
                ],
                "split": ["train", "train", "train", "train"],
                "ms_acquisition_scheme": ["dda", "dda", "unknown", "mixed"],
                "ms_analyzer_family": ["orbitrap_high_res"] * 4,
            }
        ),
        root / "contrasts.parquet",
    )

    (root / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "format": "hitlist-training-export-v1",
                "zero_export_caps": True,
                "n_total_observations": tot,
            }
        ),
        encoding="utf-8",
    )
    return root


def test_hitlist_2210_all_12_modalities_contrasts_embargo_and_v8_step(tmp_path: Path) -> None:
    exp_dir = _write_hitlist_2210_fixture(tmp_path / "hl2210")
    assert is_hitlist_unified_export_dir(exp_dir)

    # Save & reload class-separated embargo sidecar: block SIINFEKL strictly in Class I only!
    emb = ClassSeparatedProtectedIndex(cls1_peptides={"SIINFEKL"}, cls2_peptides=set())
    sidecar_p = save_protected_embargo_sidecar(emb, tmp_path / "protected_embargo.json.gz")
    emb_rt = load_protected_embargo_sidecar(sidecar_p)

    loaded = load_hitlist_unified_export(exp_dir, split="train", protected=emb_rt)
    assert set(loaded.streams.keys()) == {
        "class1_elution_ms",
        "class2_elution_ms",
        "untyped_elution_ms",
        "class1_quantitative_affinity",
        "class2_quantitative_affinity",
        "peptide_mhc_stability",
        "class1_tcell_response",
        "class2_tcell_response",
        "antigen_processing_cleavage",
        "ms1_detectability",
        "bulk_proteomics_digests",
        "yeast_display_binding",
        "nk_receptor_binding",
        "quantitative_ms_abundance",
        "ms_retention_time",
        "ms_ion_mobility",
    }

    # Class I embargo blocked SIINFEKL in Class I, but DID NOT block AAASIINFEKLAAA in Class II!
    assert [r.peptide for r in loaded.streams["class1_elution_ms"]] == ["GILGFVFTL"]
    assert len(loaded.streams["class2_elution_ms"]) == 2
    assert loaded.streams["class1_elution_ms"][0].endpoint == "elution_observation"
    assert loaded.streams["untyped_elution_ms"][0].endpoint == "untyped_mhc_ms_observation"

    # Binding & stability canonicalization
    assert loaded.streams["class1_quantitative_affinity"][0].endpoint == "ic50"
    assert loaded.streams["class2_quantitative_affinity"][0].endpoint == "kd_via_ic50"
    stab_eps = {r.endpoint: (r.value, r.unit) for r in loaded.streams["peptide_mhc_stability"]}
    assert stab_eps["half_life"] == (120.0, "min")
    assert stab_eps["koff"] == (pytest.approx(0.001), "1/s")
    assert stab_eps["tm"] == (pytest.approx(58.5), "C")

    # T-cell non-AA clone names guarded out of tcr_b and preserved in provenance
    tc1 = loaded.streams["class1_tcell_response"][0]
    tc2 = loaded.streams["class2_tcell_response"][0]
    assert tc1.endpoint == "tcell_response"
    assert tc1.tcr_b == "" and tc1.provenance["effector_tcr_name"] == "OT-I"
    assert tc1.tcell_track is not None and tc1.tcell_track.family == "soluble_factor_release"
    assert tc2.tcell_track is not None and tc2.tcell_track.family == "pmhc_multimer"

    # Processing endpoints + enzyme inference
    proc_by_id = {r.observation_id: r for r in loaded.streams["antigen_processing_cleavage"]}
    assert proc_by_id["p_i20s"].endpoint == "proteasome_observation"
    assert proc_by_id["p_i20s"].context.enzyme == "i20s"
    assert proc_by_id["p_erap"].endpoint == "digest_observation"
    assert proc_by_id["p_erap"].context.enzyme == "erap1"
    assert proc_by_id["p_tap"].endpoint == "tap_ic50"
    assert proc_by_id["p_tap"].context.enzyme == "tap"
    assert loaded.streams["ms1_detectability"][0].endpoint == "ms_response"

    # Bulk empty-peptide protein row skipped
    assert len(loaded.streams["bulk_proteomics_digests"]) == 1
    assert loaded.streams["bulk_proteomics_digests"][0].endpoint == "bulk_observation"

    # Quantitative MS log10, log2->log10, below-LOD & missing->"<" handling, RT, IM, Yeast, NK
    qms_pool = loaded.streams["quantitative_ms_abundance"]
    qms_quals = qms_pool.column_pylist("qualifier")
    assert qms_quals == ["=", "<", "=", "<"]
    qms = list(qms_pool)
    assert qms[0].endpoint == "elution_quantity:intensity"
    assert qms[0].qualifier == "=" and qms[0].value == pytest.approx(4.0)
    assert qms[1].qualifier == "<" and qms[1].value == pytest.approx(2.0)
    assert qms[2].qualifier == "=" and qms[2].value == pytest.approx(20.0 * math.log10(2.0))
    assert qms[3].qualifier == "<" and qms[3].value == pytest.approx(0.0)
    assert loaded.streams["ms_retention_time"][0].endpoint == "ms_quantity:retention_time"
    assert loaded.streams["ms_retention_time"][0].provenance["peptide_proforma"] == "GILGFVFTL"
    assert loaded.streams["ms_ion_mobility"][0].endpoint == "ms_quantity:ion_mobility"
    assert loaded.streams["yeast_display_binding"][0].endpoint == "pmhc_quantity:yeast_display"
    assert loaded.streams["nk_receptor_binding"][0].endpoint == "pmhc_quantity:nk_nkg2a"

    # Contrasts: DIA-vs-DDA log2->log10 conversion + APC contrast pool (skipping enrichment_delta)
    diadda = extract_dia_vs_dda_pairs_from_contrasts(
        loaded.contrasts_table, split="train", protected=emb_rt
    )
    assert diadda == [("GILGFVFTL", pytest.approx(math.log10(2.0)))]
    apc_pool = build_apc_contrast_pool_from_contrasts(
        loaded.contrasts_table,
        mhc_by_id=loaded.mhc_catalog,
        mhc_tuple=loaded.mhc_tuple,
        id_to_slot=loaded.mhc_id_to_slot,
        split="train",
        protected=emb_rt,
    )
    assert apc_pool is not None and len(apc_pool) == 2
    apc_obs = list(apc_pool)
    assert QUANT_CONTRAST_KEY in apc_obs[0].provenance
    assert apc_obs[0].provenance[QUANT_CONTRAST_KEY]["target_log2_fc"] == pytest.approx(-3.2)

    # Every single materialized Observation passes strict Observation.validate() AND trains in V8!
    all_rows = [r for pool in loaded.streams.values() for r in pool]
    for r in all_rows:
        r.validate()
    model = PrestoV8(
        PrestoV8Config(
            d_model=32,
            n_layers=1,
            n_heads=2,
            d_ff=64,
            q0_arch="sliding_softpocket_fixed",
            openness_gated_pres_ctx=True,
            thermodynamic_half_life_anchor=True,
        )
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    metrics = train_step_v8(
        model,
        opt,
        all_rows,
        apc_contrast_rows=apc_obs,
        dia_dda_pairs=diadda,
    )
    assert math.isfinite(float(metrics["loss_total"]))
    assert float(metrics["loss_total"]) > 0.0
    assert isinstance(MHCInput, type)


def test_wave_h_launcher_flags_match_runplz_main() -> None:
    import inspect

    from presto.scripts.launch_wave_h_tier2_head_to_head import (
        WAVE_H_ARMS,
        build_wave_h_arm_command,
    )
    from presto.scripts.runplz_presto_v6 import main as runplz_main

    valid_params = set(inspect.signature(runplz_main).parameters.keys())
    for arm in WAVE_H_ARMS:
        cmd = build_wave_h_arm_command(
            arm,
            hitlist_export_dir="2026-12-26_hitlist-2210-training-export",
            supplement_corpus_dir="2026-12-25_presto-v14b-uncapped",
            steps_override=2000,
            batch_size_override=512,
        )
        # Skip `runplz modal --detach scripts/runplz_presto_v6.py` prefix
        idx = cmd.index("scripts/runplz_presto_v6.py") + 1
        flags = [tok[2:].replace("-", "_") for tok in cmd[idx:] if tok.startswith("--")]
        unknown = [f for f in flags if f not in valid_params]
        assert not unknown, f"Wave H arm {arm} emitted unknown flags: {unknown}"
        assert cmd.count("--steps") == 1 and cmd[cmd.index("--steps") + 1] == "2000"
        assert cmd.count("--batch-size") == 1 and cmd[cmd.index("--batch-size") + 1] == "512"


def test_hitlist_2210_nan_value_filter_and_class_separated_pmid_embargo(tmp_path: Path) -> None:
    root = tmp_path / "hl_edge"
    (root / "observations").mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "mhc_id": pa.array([0, 1], type=pa.int32()),
                "canonical_allele": ["HLA-A*02:01", "HLA-DRB1*01:01"],
                "mhc_class": ["I", "II"],
                "species": ["Homo sapiens", "Homo sapiens"],
                "groove1": ["G" * 90, "A" * 84],
                "groove2": ["S" * 92, "V" * 94],
                "stalk1": ["T" * 92, "C" * 90],
                "stalk2": ["K" * 99, "D" * 94],
            }
        ),
        root / "mhc_catalog.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "observation_id": ["b_ok", "b_nan", "b_c1_pmid", "b_c2_same_pmid"],
                "modality": ["binding_and_stability"] * 4,
                "endpoint": ["ic50"] * 4,
                "dataset_id": ["iedb"] * 4,
                "study_id": ["pmid:999"] * 4,
                "pmid": pa.array([111, 111, 999, 999], type=pa.int64()),
                "split": ["train"] * 4,
                "peptide": ["GILGFVFTL", "NLVPMVATV", "GLCTLVAML", "PKYVKQNTLKLAT"],
                "mhc_ids": pa.array([[0], [0], [0], [1]], type=pa.list_(pa.int32())),
                "mhc_class": ["I", "I", "I", "II"],
                "value": pa.array([50.0, None, 25.0, 30.0], type=pa.float64()),
                "qualifier": ["="] * 4,
                "unit": ["nM"] * 4,
            }
        ),
        root / "observations" / "binding_and_stability.parquet",
    )
    (root / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "zero_export_caps": True, "n_total_observations": 4}),
        encoding="utf-8",
    )
    emb = ClassSeparatedProtectedIndex(
        cls1_peptides=set(),
        cls2_peptides=set(),
        exclude_pmids_cls1={"999"},
        exclude_pmids_cls2=set(),
    )
    loaded = load_hitlist_unified_export(root, split="train", protected=emb)
    # b_nan dropped (NaN value never coerced to 1.0 nM), b_c1_pmid dropped (cls1 PMID=999),
    # b_c2_same_pmid KEPT (cls1 PMID embargo does not over-block Class II!)
    assert [r.observation_id for r in loaded.streams["class1_quantitative_affinity"]] == ["b_ok"]
    assert [r.observation_id for r in loaded.streams["class2_quantitative_affinity"]] == [
        "b_c2_same_pmid"
    ]


def test_resolve_b2m_uses_mhcseqs_curated_vertebrate_table() -> None:
    from presto.data.ectodomain import resolve_b2m_sequence

    human = resolve_b2m_sequence("Homo sapiens")
    pig = resolve_b2m_sequence("Sus scrofa")
    cattle = resolve_b2m_sequence("Bos taurus")
    dog = resolve_b2m_sequence("Canis lupus familiaris")
    assert len(human) == 99
    assert len(pig) == 98 and pig != human
    assert len(cattle) == 98 and cattle != human
    assert len(dog) == 98 and dog != human


def test_hitlist_2211_canonical_embargo_holdout_species_ms_vocab_and_qc(tmp_path: Path) -> None:
    from presto.data.arrow_pool import canonicalize_hitlist_ms_assay_value

    assert canonicalize_hitlist_ms_assay_value("analyzer_family", "orbitrap") == "orbitrap_high_res"
    assert canonicalize_hitlist_ms_assay_value("ion_mobility", "tims") == "tims_pasef"
    assert canonicalize_hitlist_ms_assay_value("labeling_chemistry", "tmt") == "tmt_itraq"
    assert canonicalize_hitlist_ms_assay_value("rescoring_method", "percolator") == "ml_percolator"
    assert canonicalize_hitlist_ms_assay_value("acquisition_scheme", "mixed") is None

    root = tmp_path / "hl2211_hygiene"
    (root / "observations").mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "mhc_id": pa.array([0, 1], type=pa.int32()),
                "canonical_allele": ["HLA-A*02:01", "Gaga-BF2*21:01"],
                "mhc_class": ["I", "I"],
                "species": ["Homo sapiens", "Gallus gallus"],
                "groove1": ["G" * 90, "A" * 88],
                "groove2": ["S" * 92, "V" * 92],
                "stalk1": ["T" * 92, "C" * 94],
                "stalk2": ["K" * 99, "D" * 98],
            }
        ),
        root / "mhc_catalog.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "observation_id": ["e_ok", "e_chicken", "e_bad_aa", "e_untyped"],
                "modality": ["class1_elution_ms"] * 4,
                "endpoint": ["elution_ms"] * 4,
                "dataset_id": ["ds1"] * 4,
                "study_id": ["pmid:1"] * 4,
                "split": ["train", "train", "train", "validation"],
                "peptide": ["GILGFVFTL", "NLVPMVATV", "GILGFVXTL", "GLCTLVAML"],
                "mhc_ids": pa.array([[0], [1], [0], []], type=pa.list_(pa.int32())),
                "mhc_class": ["I"] * 4,
                "species_mhc": ["Homo sapiens", "Gallus gallus", "Homo sapiens", ""],
                "value": pa.array([1.0] * 4, type=pa.float64()),
                "qualifier": ["="] * 4,
                "unit": ["binary"] * 4,
                "value_status": ["observed"] * 4,
                "ms_analyzer_family": ["orbitrap"] * 4,
            }
        ),
        root / "observations" / "class1_elution_ms.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "observation_id": ["im_tr", "im_val"],
                "modality": ["ms_ion_mobility"] * 2,
                "endpoint": ["ion_mobility_inv_k0"] * 2,
                "dataset_id": ["gomez_zepeda_2024_pasef", "hofer_2023_tofims_pasef"],
                "study_id": ["pmid:2", "pmid:3"],
                "split": ["train", "train"],
                "peptide": ["GILGFVFTL", "NLVPMVATV"],
                "mhc_ids": pa.array([[0, 1], [0]], type=pa.list_(pa.int32())),
                "mhc_class": ["I", "I"],
                "species_mhc": ["", ""],
                "value": pa.array([0.91, 0.95], type=pa.float64()),
                "qualifier": ["="] * 2,
                "unit": ["inv_k0"] * 2,
                "value_status": ["observed"] * 2,
                "ms_ion_mobility": ["tims", "tims"],
            }
        ),
        root / "observations" / "ms_ion_mobility.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "observation_id": ["p_pos", "p_zero", "p_pred"],
                "modality": ["antigen_processing"] * 3,
                "endpoint": ["proteasome_cleavage"] * 3,
                "dataset_id": ["soh2024_digestion"] * 3,
                "study_id": ["pmid:4"] * 3,
                "split": ["validation"] * 3,
                "peptide": ["GILGFVFTL", "NLVPMVATV", "GLCTLVAML"],
                "mhc_ids": pa.array([[], [], []], type=pa.list_(pa.int32())),
                "mhc_class": ["I"] * 3,
                "value": pa.array([25000.0, 0.0, 1.0], type=pa.float64()),
                "qualifier": ["="] * 3,
                "unit": ["peak_area", "peak_area", "peak_area"],
                "value_status": ["observed", "zero_reported", "predicted_not_measured"],
                "ms_analyzer_family": ["orbitrap"] * 3,
            }
        ),
        root / "observations" / "antigen_processing.parquet",
    )
    (root / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "zero_export_caps": True, "n_total_observations": 9}),
        encoding="utf-8",
    )
    emb = ClassSeparatedProtectedIndex(cls1_peptides=set(), cls2_peptides=set())
    tr = load_hitlist_unified_export(
        root,
        split="train",
        protected=emb,
        split_policy="presto_canonical_embargo",
        exclude_mhc_species=("Gallus", "Canis"),
    )
    va = load_hitlist_unified_export(
        root,
        split="validation",
        split_policy="presto_canonical_embargo",
    )
    # Chicken + bad_aa excluded; empty-mhc elution routed to untyped_elution_ms!
    assert [r.observation_id for r in tr.streams["class1_elution_ms"]] == ["e_ok"]
    assert [r.observation_id for r in tr.streams["untyped_elution_ms"]] == ["e_untyped"]
    assert tr.streams["class1_elution_ms"][0].context.ms_assay["analyzer_family"] == (
        "orbitrap_high_res"
    )
    # IM study holdout: hofer_2023 strictly in validation, gomez_zepeda in train (with empty mhc!)
    assert [r.observation_id for r in va.streams["ms_ion_mobility"]] == ["im_val"]
    assert va.streams["ms_ion_mobility"][0].mhc == ()
    # Processing: predicted_not_measured dropped; peak_area binarized with raw_value preserved
    proc_all = list(tr.streams.get("antigen_processing_cleavage") or ()) + list(
        va.streams.get("antigen_processing_cleavage") or ()
    )
    assert {r.observation_id for r in proc_all} == {"p_pos", "p_zero"}
    by_pid = {r.observation_id: r for r in proc_all}
    assert by_pid["p_pos"].value == 1.0 and by_pid["p_pos"].provenance["raw_value"] == 25000.0
    assert by_pid["p_zero"].value == 0.0
    for pool in [*tr.streams.values(), *va.streams.values()]:
        for obs in pool:
            obs.validate()

    # HGNC NK lectin heterodimer aliases (KLRC1/KLRD1 = NKG2A/CD94, KLRC2/KLRD1 = NKG2C/CD94)
    from presto.data.ectodomain import resolve_receptor

    assert resolve_receptor("klrc1_klrd1").name == "human_NKG2A_CD94"
    assert resolve_receptor("klrc2_klrd1").name == "human_NKG2C_CD94"
