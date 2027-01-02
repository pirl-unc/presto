"""Adversarial tests for fail-closed integrity gates, v15 bug fixes, and SCHEMA_VERSION=6."""

from __future__ import annotations

import json
from pathlib import Path
import random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from presto.data.hitlist_v2_loader import (
    HitlistV2LoadPolicy,
    load_hitlist_v2_release,
)
from presto.data.integrity_gates import (
    audit_assembled_batch_integrity,
    audit_pool_label_parity,
    audit_within_sample_groups,
    format_step0_endpoint_truth_table,
    resolve_target_fail_closed,
)
from presto.data.modular import Context, MHCInput, Observation
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler
from presto.training.train_v8 import (
    compute_v8_enzyme_contrast_loss,
    compute_v8_tcr_infonce_loss,
    train_step_v8,
)

_A02_G1 = (
    "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
)
_A02_G2 = (
    "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQR"
)
_HLAE_G1 = (
    "GSHSLKYFHTSVSRPGRGEPRFISVGYVDDTQFVRFDNDAASPRMVPRAPWMEQEGSEYWDRETRSARDTAQIFRVNLRTLRGYYNQSEA"
)
_HLAE_G2 = (
    "GSHTLQWMHGCELGPDRRFLRGYEQFAYDGKDYLTLNEDLRSWTAVDTAAQISEQKSNDASEAEHQRAYLEDTCVEWLHKYLEKGKETLL"
)
_HLA_C_G1 = (
    "CSHSMRYFDTAVSRPGRGEPRFISVGYVDDTQFVRFDSDAASPRGEPRAPWVEQEGPEYWDRETQKYKRQAQADRVSLRNLRGYYNQSED"
)
_HLA_C_G2 = (
    "GSHTLQRMYGCDLGPDGRLLRGYDQSAYDGKDYIALNEDLRSWTAADTAAQITQRKLEAARAAEQLRAYLEGTCVEWLRRYLENGKETLQ"
)
_MHC1 = MHCInput(
    groove1=_A02_G1, groove2=_A02_G2, mhc_class="I", species1="human", species2="human"
)

# Realistic full-length (~112 aa) IMGT-reconstructed V-domain sequences (FR1-CDR3-FR4)
_FULL_VA_1 = (
    "QKEVEQNSGPLSVPEGAIASLNCTYSDRGSQSFFWYRQYSGKSPELIMFIYSNGDKEDGRFTAQLNKASQYVSLLIRDSQPSDSATYL"
    "CAVNFGNEKLTFGTGTRLTIIP"
)
_FULL_VB_1 = (
    "NAGVTQTPKFQVLKTGQSMTLQCAQDMNHEYMSWYRQDPGMGLRLIHYSVGAGITDQGEVPNGYNVSRSTTEDFPLRLLSAAPSQTSV"
    "YFCASSIRSSYEQYFGPGTRLTVT"
)
_FULL_VA_2 = (
    "AQSVSQHNHHVILSEAASLELGCNYSYGGTVNLFWYVQYPGQHLQLLLKYFSGDPLVKGIKGFEAEFIKSKFSFNLRKPSVQWSDTAE"
    "YFCAVNDYKLSFGAGTTVTVRA"
)
_FULL_VB_2 = (
    "DGGITQSPKYLFRKEGQNVTLSCEQNLNHDAMYWYRQDPGQGLRLIYYSQIVNDFQKGDIAEGYSVSREKKESFPLTVTSAQKNPTAF"
    "YLCASSLGQAYEQYFGPGTRLTVT"
)


def _tiny_v8(*, q0_arch: str = "sliding_softpocket_fixed") -> PrestoV8:
    return PrestoV8(
        PrestoV8Config.from_flat(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            groove_grid_mode="binding_groove",
            dedicated_ms_encoder=True,
        )
    )


def test_fail_closed_target_resolution_bans_null_to_one_flips() -> None:
    """NULL or is_below_lod values must NEVER silently coerce to positive 1.0."""
    # 1. Yeast display below-LoD (Holec 2025 pattern: value=None, is_below_lod=True, qualifier='=')
    t_yd = resolve_target_fail_closed(
        endpoint="pmhc_quantity:yeast_display",
        raw_value=None,
        raw_unit="log2_enrichment",
        qualifier="=",
        is_below_lod=True,
    )
    assert t_yd.qualifier == "<"
    assert t_yd.value == 0.0

    # 2. Yeast display NULL WITHOUT is_below_lod -> fail closed!
    with pytest.raises(ValueError, match="refusing to coerce to 1.0"):
        resolve_target_fail_closed(
            endpoint="pmhc_quantity:yeast_display",
            raw_value=None,
            raw_unit="log2_enrichment",
            qualifier="=",
            is_below_lod=False,
        )

    # 3. ERAP / proteasome undetected (value=None, is_below_lod=True) -> binary 0.0 (NOT 1.0!)
    t_proc = resolve_target_fail_closed(
        endpoint="digest_observation",
        raw_value=None,
        raw_unit="lfq_intensity",
        qualifier="=",
        is_below_lod=True,
    )
    assert t_proc.value == 0.0
    assert t_proc.qualifier == "="

    # 4. Binary endpoint with NULL value & is_below_lod=False -> fail closed!
    with pytest.raises(ValueError, match="without is_below_lod=True"):
        resolve_target_fail_closed(
            endpoint="proteasome_observation",
            raw_value=None,
            raw_unit="peak_area",
            qualifier="=",
            is_below_lod=False,
        )

    # 5. Presence-only endpoint with detected=False -> fail closed!
    with pytest.raises(ValueError, match="refusing to coerce to 1.0"):
        resolve_target_fail_closed(
            endpoint="elution_observation",
            raw_value=1.0,
            raw_unit="binary",
            qualifier="=",
            detected=False,
        )


def _write_schema_v6_and_edgecase_release(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "mhc_id": pa.array([1, 2, 3], type=pa.int32()),
                "canonical_allele": ["HLA-A*02:01", "HLA-E*01:01", "HLA-C*03:04"],
                "mhc_class": ["I", "I", "I"],
                "gene": ["HLA-A", "HLA-E", "HLA-C"],
                "species": ["Homo sapiens", "Homo sapiens", "Homo sapiens"],
                "species_category": ["human", "human", "human"],
                "is_mutant": [False, False, False],
                "groove1": [_A02_G1, _HLAE_G1, _HLA_C_G1],
                "groove2": [_A02_G2, _HLAE_G2, _HLA_C_G2],
                "stalk1": ["", "", ""],
                "stalk2": ["", "", ""],
            }
        ),
        root / "mhc.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "protein_id": pa.array([101, 102], type=pa.int32()),
                "species": ["Homo sapiens", "Homo sapiens"],
                "sequence": [
                    "SAGEQEGAMVAATQGAAAAAGSGAGTGGGTASGGTEGGKLMNPQRSTVWYACDEFGHIK",
                    "MGGGGAAAYYVGYLQPRTFKKKKDDDDDEEEEEFFFFFWWWWWWLLLLLVVVVVPPPP",
                ],
                "gene_name": ["PROT1", "PROT2"],
                "gene_id": ["ENSG1", "ENSG2"],
                "is_default_background": [True, True],
                "primary_subcellular_localization": ["endosome_lysosome", "plasma_membrane"],
            }
        ),
        root / "proteins.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "peptide": ["AAAAAGSG", "AAAYYVGYLQPRTF", "GILGFVFTL", "NLVPMVATV"],
                "protein_id": pa.array([101, 102, 101, 102], type=pa.int32()),
                "start_pos": pa.array([15, 5, 2, 2], type=pa.int32()),
                "n_flank": ["SAGEQEGAMVAATQG", "MGGGG", "SAGEQ", "MGGGG"],
                "c_flank": ["AGTGGGTASGGTEGG", "KKKKD", "KLMNP", "LLLLL"],
                "n_terminus": [False, False, False, False],
                "c_terminus": [False, False, False, False],
                "is_primary": [True, True, True, True],
            }
        ),
        root / "peptide_mappings.parquet",
    )

    samples = [
        # 1: Holec yeast display (SCHEMA_VERSION=6 covalent_sct_display + single_chain_trimer)
        (
            1,
            "holec_2025",
            "holec_2025",
            "train",
            [1],
            "I",
            "covalent_sct_display",
            "single_chain_trimer",
            "yeast_display",
            "",
            "",
            "",
            "none",
            "",
            "",
        ),
        # 2: ERAP in-vitro digest
        (
            2,
            "stamatakis_2020",
            "stamatakis_2020",
            "train",
            [],
            "I",
            "cell_free_erap_digest",
            "synthetic_peptide_library",
            "cell_free",
            "",
            "",
            "ERAP1",
            "none",
            "",
            "",
        ),
        # 3: MEROPS endolysosomal cathepsin S
        (
            3,
            "merops_2022",
            "merops_2022",
            "train",
            [],
            "II",
            "cell_free_endolysosomal_proteolysis",
            "synthetic_peptide_library",
            "cell_free",
            "",
            "",
            "CTSS",
            "none",
            "",
            "",
        ),
        # 4: TAPBPR kinetic timecourse (mcshan_morozov_2021_tapbpr) -> must be quarantined!
        (
            4,
            "mcshan_morozov_2021_tapbpr",
            "mcshan_morozov_2021_tapbpr",
            "train",
            [1],
            "I",
            "tapbpr_bound_intermediate",
            "recombinant_pmhc",
            "purified",
            "fluorescence_polarization_competition",
            "",
            "TAPBPR",
            "none",
            "",
            "",
        ),
        # 5: Mutant KIR2DL2_K44A -> must be quarantined (unmutated_receptor_variant)!
        (
            5,
            "sim_2021_kir",
            "sim_2021_kir",
            "train",
            [3],
            "I",
            "none_preformed_pmhc",
            "recombinant_pmhc",
            "purified",
            "flow_cytometry",
            "",
            "KIR2DL2",
            "allotype_variant",
            "KIR2DL2_K44A",
            "",
        ),
        # 6: Wild-type KIR2DL2_WT -> kept!
        (
            6,
            "sim_2021_kir",
            "sim_2021_kir",
            "train",
            [3],
            "I",
            "none_preformed_pmhc",
            "recombinant_pmhc",
            "purified",
            "flow_cytometry",
            "",
            "KIR2DL2",
            "none",
            "KIR2DL2_WT",
            "",
        ),
        # 7: SCHEMA_VERSION=6 VDJdb paired TCR + IEDB polyclonal tcr_binding
        (
            7,
            "vdjdb_v6",
            "vdjdb_v6",
            "train",
            [1],
            "I",
            "none_preformed_pmhc",
            "preformed_pmhc_multimer",
            "cellular",
            "flow_cytometry",
            "",
            "",
            "none",
            "",
            "",
        ),
        # 8: Whole-cell endogenous MS (SCHEMA_VERSION=6 endogenous_mhc_presentation)
        (
            8,
            "elut_v6",
            "elut_v6",
            "train",
            [1],
            "I",
            "endogenous_mhc_presentation",
            "endogenous",
            "cellular",
            "lc_ms_ms",
            "dda",
            "",
            "none",
            "",
            "",
        ),
        # 9: Proteasome cleavage (no enzyme tag -> must NOT route to TAP)
        (
            9,
            "soh2024",
            "soh2024",
            "train",
            [],
            "I",
            "cell_free_proteasome_digest",
            "synthetic_peptide_library",
            "cell_free",
            "lc_ms_ms",
            "dda",
            "",
            "none",
            "",
            "",
        ),
    ]
    pq.write_table(
        pa.table(
            {
                "sample_id": pa.array([s[0] for s in samples], type=pa.int32()),
                "study_id": [s[1] for s in samples],
                "dataset_id": [s[2] for s in samples],
                "split": [s[3] for s in samples],
                "mhc_ids": pa.array([s[4] for s in samples], type=pa.list_(pa.int32())),
                "mhc_class": [s[5] for s in samples],
                "processing_pathway": [s[6] for s in samples],
                "delivery_mode": [s[7] for s in samples],
                "assay_preparation": [s[8] for s in samples],
                "assay_detector": [s[9] for s in samples],
                "ms_acquisition_scheme": [s[10] for s in samples],
                "active_machinery": [s[11] for s in samples],
                "perturbation_mode": [s[12] for s in samples],
                "perturbation_target": [s[13] for s in samples],
                "digestion_enzyme": [s[14] for s in samples],
            }
        ),
        root / "samples.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "obs_id": ["ms1"],
                "sample_id": pa.array([8], type=pa.int32()),
                "peptide": ["GILGFVFTL"],
                "mhc_ids": pa.array([[1]], type=pa.list_(pa.int32())),
                "is_primary_precursor": [True],
                "detected": [True],
                "intensity": [1000.0],
                "intensity_unit": ["peak_area"],
                "lod_basis": [""],
            }
        ),
        root / "mhc_ms_peptides.parquet",
    )
    # pmhc_assays: yeast display with positive, is_below_lod=True NULL, & non-LoD NULL
    pq.write_table(
        pa.table(
            {
                "obs_id": ["y1", "y2", "y3", "y_bad_null"],
                "sample_id": pa.array([1, 1, 1, 1], type=pa.int32()),
                "peptide": ["GILGFVFTL", "NLVPMVATV", "GLCTLVAML", "ELAGIGILTV"],
                "mhc_ids": pa.array([[1], [1], [1], [1]], type=pa.list_(pa.int32())),
                "endpoint": ["yeast_display_mhc_binding"] * 4,
                "value": pa.array([2.5, 0.8, None, None], type=pa.float64()),
                "qualifier": ["=", "=", "=", "="],
                "unit": ["log2_enrichment"] * 4,
                "is_below_lod": [False, False, True, False],
                "lod_value": pa.array([None, None, None, None], type=pa.float64()),
            }
        ),
        root / "pmhc_assays.parquet",
    )
    # processing_assays: ERAP (+precursor_peptide & LoD), MEROPS 8-mer, TAPBPR, proteasome
    pq.write_table(
        pa.table(
            {
                "obs_id": ["er1", "er2_lod", "er3_bad", "me1", "pr1", "tp1", "tp2"],
                "sample_id": pa.array([2, 2, 2, 3, 9, 4, 4], type=pa.int32()),
                "peptide": [
                    "AAAYYVGYLQPRTF",
                    "AAAYYVGYLQPRTF",
                    "AAAYYVGYLQPRTF",
                    "AAAAAGSG",
                    "GILGFVFTL",
                    "KLLEIPDPDKNWATL",
                    "KLLEIPDPDKNWATL",
                ],
                "precursor_peptide": [
                    "GAAAYYVGYLQPRTF",
                    "GAAAYYVGYLQPRTF",
                    "GAAAYYVGYLQPRTF",
                    "",
                    "KKGILGFVFTLRR",
                    "",
                    "",
                ],
                "substrate_protein_id": pa.array(
                    [102, 102, 102, 101, 101, None, None], type=pa.int32()
                ),
                "mhc_ids": pa.array([[], [], [], [], [], [1], [1]], type=pa.list_(pa.int32())),
                "endpoint": [
                    "erap_endpoint_fraction",
                    "erap_endpoint_fraction",
                    "erap_endpoint_fraction",
                    "endolysosomal_cleavage",
                    "proteasome_cleavage",
                    "mhc_capture_intensity",
                    "mhc_capture_intensity",
                ],
                "value": pa.array([1e6, None, None, 1.0, 50.0, 91.0, 5.0], type=pa.float64()),
                "qualifier": ["="] * 7,
                "unit": [
                    "lfq_intensity",
                    "lfq_intensity",
                    "lfq_intensity",
                    "cleavage_detected",
                    "peak_area",
                    "mP",
                    "mP",
                ],
                "is_below_lod": [False, True, False, False, False, False, False],
                "lod_value": pa.array([None] * 7, type=pa.float64()),
            }
        ),
        root / "processing_assays.parquet",
    )
    # receptor_assays (SCHEMA_VERSION=6): KIR, polyclonal tcr_binding, full-V TCR, QC/phage
    pq.write_table(
        pa.table(
            {
                "obs_id": [
                    "kir_mut",
                    "kir_wt1",
                    "kir_wt2",
                    "poly_mm_pos",
                    "poly_mm_neg",
                    "tcr_full1",
                    "tcr_full2",
                    "tcr_bad_cdr3",
                    "tcr_phage",
                ],
                "sample_id": pa.array([5, 6, 6, 7, 7, 7, 7, 7, 7], type=pa.int32()),
                "peptide": [
                    "GILGFVFTL",
                    "GILGFVFTL",
                    "NLVPMVATV",
                    "GILGFVFTL",
                    "NLVPMVATV",
                    "GILGFVFTL",
                    "NLVPMVATV",
                    "GLCTLVAML",
                    "ELAGIGILTV",
                ],
                "mhc_ids": pa.array(
                    [[3], [3], [3], [1], [1], [1], [1], [1], [1]], type=pa.list_(pa.int32())
                ),
                "receptor_family": [
                    "kir",
                    "kir",
                    "kir",
                    "tcr_cd8",
                    "tcr_cd8",
                    "tcr_cd8",
                    "tcr_cd8",
                    "tcr_cd8",
                    "tcr_cd8",
                ],
                "coreceptor": ["", "", "", "CD8", "CD8", "CD8", "CD8", "CD8", "CD8"],
                "receptor_gene": [
                    "KIR2DL2",
                    "KIR2DL2",
                    "KIR2DL2",
                    "",
                    "",
                    "TRAV21*01;TRBV9*01",
                    "TRAV12*01;TRBV6*01",
                    "TRAV1*01;TRBV1*01",
                    "TRAV2*01;TRBV2*01",
                ],
                "assay_family": [
                    "kir_binding",
                    "kir_binding",
                    "kir_binding",
                    "pmhc_multimer",
                    "pmhc_multimer",
                    "pmhc_multimer",
                    "pmhc_multimer",
                    "pmhc_multimer",
                    "pmhc_multimer",
                ],
                "tcr_alpha": [
                    "",
                    "",
                    "",
                    "",
                    "",
                    _FULL_VA_1,
                    _FULL_VA_2,
                    _FULL_VA_1,
                    _FULL_VA_2,
                ],
                "tcr_beta": [
                    "",
                    "",
                    "",
                    "",
                    "",
                    _FULL_VB_1,
                    _FULL_VB_2,
                    _FULL_VB_1,
                    _FULL_VB_2,
                ],
                "tcr_cdr3_alpha": [
                    "",
                    "",
                    "",
                    "",
                    "",
                    "CAVNFGNEKLTF",
                    "CAVNDYKLSF",
                    "CAVBAD",
                    "CAVPHAGE",
                ],
                "tcr_cdr3_beta": [
                    "",
                    "",
                    "",
                    "",
                    "",
                    "CASSIRSSYEQYF",
                    "CASSLGQAYEQYF",
                    "CASSBAD",
                    "CASSPHAGE",
                ],
                "receptor_origin": [
                    "unspecified",
                    "unspecified",
                    "unspecified",
                    "polyclonal_repertoire",
                    "polyclonal_repertoire",
                    "endogenous_single_cell_paired",
                    "endogenous_single_cell_paired",
                    "endogenous_single_cell_paired",
                    "phage_display_mutagenesis_library",
                ],
                "pmhc_presentation_format": [
                    "pmhc_monomer",
                    "pmhc_monomer",
                    "pmhc_monomer",
                    "pmhc_tetramer",
                    "pmhc_tetramer",
                    "pmhc_dextramer",
                    "pmhc_dextramer",
                    "pmhc_tetramer",
                    "immobilized_recombinant_pmhc",
                ],
                "evidence_criteria": [
                    [],
                    [],
                    [],
                    ["primary:tetramer_sort"],
                    ["primary:tetramer_sort"],
                    ["pairing:single_cell", "cross_study_replicated"],
                    ["pairing:single_cell", "confirmed:functional_endogenous_targets"],
                    ["qc:cdr3fix_failed"],
                    ["primary:phage_bead_panning"],
                ],
                "clonal_frequency": pa.array(
                    [None, None, None, None, None, 0.12, 0.05, None, None], type=pa.float32()
                ),
                "tcr_sequence_provenance": [
                    "missing",
                    "missing",
                    "missing",
                    "missing",
                    "missing",
                    "reconstructed_from_vj_cdr3",
                    "reconstructed_from_vj_cdr3",
                    "reconstructed_from_vj_cdr3",
                    "experimentally_observed_full_length",
                ],
                "endpoint": [
                    "kir_binding",
                    "kir_binding",
                    "kir_binding",
                    "tcr_binding",
                    "tcr_binding",
                    "tcr_binding",
                    "tcr_binding",
                    "tcr_binding",
                    "tcr_binding",
                ],
                "value": pa.array([0.2, 1.0, 0.4, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0], type=pa.float64()),
                "qualifier": ["="] * 9,
                "unit": [
                    "normalized_binding_vs_wt",
                    "mfi",
                    "mfi",
                    "binary",
                    "binary",
                    "binary",
                    "binary",
                    "binary",
                    "binary",
                ],
            }
        ),
        root / "receptor_assays.parquet",
    )
    (root / "manifest.json").write_text(
        json.dumps({"schema_version": 6, "release": "synthetic_v6_test"}), encoding="utf-8"
    )
    return root


def test_schema_v6_loader_integrity_precursor_flanks_merops_and_quarantines(
    tmp_path: Path,
) -> None:
    rel = _write_schema_v6_and_edgecase_release(tmp_path / "v6_rel")
    exp = load_hitlist_v2_release(
        rel,
        policy=HitlistV2LoadPolicy(
            splits=("train",),
            exclude_mhc_species=(),
            load_bulk_ms=False,
            load_contrasts=False,
            verify_integrity=True,
        ),
    )
    q = exp.normalization_receipt["quarantined_rows"]
    assert q["deferred_kinetic_timecourse"] == 2
    assert q["unmutated_receptor_variant"] == 1
    assert q["null_value_not_below_lod"] == 2  # y_bad_null + er3_bad
    assert q["cdr3fix_qc_failed"] == 1
    assert q["synthetic_phage_tcr_library"] == 1
    assert exp.normalization_receipt["integrity_audit"]["label_parity"]["status"] == "ok"

    # Yeast display: 2 observed + 1 below-LoD with qualifier="<" (NOT value=1.0, qualifier="=")
    yd_pool = exp.streams["yeast_display_binding"]
    assert yd_pool.has_column("unit")
    assert (
        len(yd_pool.group_views_by_columns(("source", "run_group_id", "unit", "first_mhc_id"))) >= 1
    )
    yd_rows = list(yd_pool)
    assert len(yd_rows) == 3
    yd_by_id = {r.observation_id: r for r in yd_rows}
    assert yd_by_id["pmhc:y3"].qualifier == "<"
    assert yd_by_id["pmhc:y3"].value == 0.0
    assert yd_by_id["pmhc:y1"].provenance["run_group_id"] == "sample_1"
    assert yd_by_id["pmhc:y1"].context.delivery == "peptide"

    # SCHEMA_VERSION=6 cell_free_pmhc_loading + preformed_pmhc capture routing
    from presto.data.assay_routing import resolve_assay_route

    cf_dec = resolve_assay_route(
        "pmhc_assays",
        "mhc_capture_intensity",
        assay_detector="lc_ms_ms",
        processing_pathway="cell_free_pmhc_loading",
        value=1234.0,
        has_mhc=True,
    )
    assert cf_dec.canonical_endpoint == "elution_observation"
    assert cf_dec.delivery_override == "peptide"
    assert cf_dec.includes_ms_flyability is True
    assert cf_dec.includes_processing is False

    # Processing: ERAP below-LoD -> value=0.0 + exact synthetic precursor_peptide flank 'G'
    pr_rows = list(exp.streams["antigen_processing_cleavage"])
    pr_by_id = {r.observation_id: r for r in pr_rows}
    assert pr_by_id["proc:er1"].value == 1.0
    assert pr_by_id["proc:er1"].context.source_n == "G"
    assert pr_by_id["proc:er1"].provenance["cut_boundary"] == "n_term"
    assert pr_by_id["proc:er2_lod"].value == 0.0
    # MEROPS 8-mer AAAAAGSG shifted so scissile bond AAAA|AGSG sits at N-term junction!
    me1 = pr_by_id["proc:me1"]
    assert me1.peptide == "AGSGAGTGGGTA"
    assert me1.context.source_n == "QEGAMVAATQGAAAA"
    assert me1.context.source_c == "SGGTEGG"
    assert me1.context.source_localization == "endosomal"
    assert me1.provenance["cut_boundary"] == "n_term"
    # Proteasome with precursor_peptide flanks + cut_boundary="both"
    pr1 = pr_by_id["proc:pr1"]
    assert pr1.context.source_n == "KK"
    assert pr1.context.source_c == "RR"
    assert pr1.provenance["cut_boundary"] == "both"

    # Receptor assays: WT KIR kept, mutant KIR quarantined; polyclonal tcr_binding -> tcell;
    # full ~112 aa V-domain paired TCRs loaded with SCHEMA_VERSION=6 metadata!
    nk_rows = list(exp.streams["nk_receptor_binding"])
    assert len(nk_rows) == 2
    tc_rows = list(exp.streams["class1_tcell_response"])
    assert len(tc_rows) == 2
    assert all(r.endpoint == "tcell_response" for r in tc_rows)
    assert all(
        r.tcell_track is not None and r.tcell_track.family == "pmhc_multimer" for r in tc_rows
    )
    tcr_rows = list(exp.streams["paired_tcr_recognition"])
    assert len(tcr_rows) == 2
    assert all(len(r.tcr_a) > 100 and len(r.tcr_b) > 100 for r in tcr_rows)
    assert tcr_rows[0].provenance["tcr_sequence_provenance"] == "reconstructed_from_vj_cdr3"
    assert {r.context.source_localization for r in tcr_rows} == {"endosomal", "transmembrane"}

    # Full-V TCRs flow cleanly through _LocalizedTCRAttention + compute_v8_tcr_infonce_loss on G1!
    model_g1 = _tiny_v8(q0_arch="sliding_softpocket_fixed")
    loss_ti, met_ti = compute_v8_tcr_infonce_loss(model_g1, tcr_rows)
    assert (
        loss_ti is not None and torch.isfinite(loss_ti) and float(met_ti["tcr_infonce_pairs"]) == 2
    )
    loss_ti.backward()
    tcr_grad = sum(
        float(p.grad.norm().item()) for p in model_g1.tcr_attn.parameters() if p.grad is not None
    )
    assert tcr_grad > 0.0


def test_adversarial_gates_reject_corrupted_pools_and_all_positive_batches() -> None:
    """Integrity gates must fail loudly on injected label flips, timecourses, & all-pos BCE."""

    class _FakePool:
        def __init__(self, tbl: pa.Table, obs_list: list[Observation]) -> None:
            class _RS:
                _table = tbl

            self._row_store = _RS()
            self._obs = obs_list

        def __len__(self) -> int:
            return len(self._obs)

        def __getitem__(self, i: int) -> Observation:
            return self._obs[i]

    # 1. Injected is_below_lod=True flipped to value=1.0, qualifier='=' -> MUST RAISE!
    bad_tbl = pa.table(
        {
            "endpoint": ["yeast_display_mhc_binding"],
            "unit": ["log2_enrichment"],
            "value": pa.array([None], type=pa.float64()),
            "is_below_lod": [True],
        }
    )
    bad_obs = [
        Observation(
            observation_id="bad_flip",
            source="ds",
            endpoint="pmhc_quantity:yeast_display",
            peptide="GILGFVFTL",
            mhc=(_MHC1,),
            value=1.0,
            unit="log2_enrichment",
            qualifier="=",
        )
    ]
    with pytest.raises(ValueError, match="LABEL FLIP"):
        audit_pool_label_parity({"yeast_display_binding": _FakePool(bad_tbl, bad_obs)})

    # 2. Injected single-peptide 10-row kinetic timecourse -> MUST RAISE!
    tc_tbl = pa.table(
        {
            "run_group_id": ["sample_4"] * 10,
            "peptide": ["KLLEIPDPDKNWATL"] * 10,
            "unit": ["mP"] * 10,
        }
    )
    with pytest.raises(ValueError, match="kinetic time-course"):
        audit_within_sample_groups({"yeast_display_binding": _FakePool(tc_tbl, bad_obs * 10)})

    # 3. Injected all-positive bulk_observation batch (no decoys) -> MUST RAISE!
    bulk_pos = [
        Observation(
            observation_id=f"b{i}",
            source="bulk_ds",
            endpoint="bulk_observation",
            peptide="GILGFVFTL",
            mhc=(),
            value=1.0,
            unit="binary",
            context=Context(enzyme="trypsin"),
        )
        for i in range(10)
    ]
    with pytest.raises(RuntimeError, match="ALL-POSITIVE BCE COLLAPSE"):
        audit_assembled_batch_integrity(bulk_pos, strict_bce_negatives=True)


def test_otf_bulk_and_endolysosomal_decoys_boundary_grads_tcr_infonce_and_enzyme_contrast() -> None:
    """Verify OTF decoys cure all-positive BCE, boundary heads get grads, & tcr skips BCE."""
    prot_seq = (
        "MAAAAACDEFGHIKLMNPQRSTVWYAAALLLLLVVKKAACDEFGHIKLMNPQRSTVWYGGGGGG"
        "SAGEQEGAMVAATQGAAAAAGSGAGTGGGTASGGTEGGKLMNPQRSTVWYACDEFGHIK"
    )
    otf = OnTheFlyElutionDecoySampler(
        proteins_by_id={"101": prot_seq},
        k_uniform=2,
        k_same_protein=1,
        apply_to_all_elution_positives=True,
    )
    bulk_rows = [
        Observation(
            observation_id=f"bk_{i}",
            source="bulk_ds",
            endpoint="bulk_observation",
            peptide=prot_seq[5 + i : 14 + i],
            mhc=(),
            value=1.0,
            unit="binary",
            context=Context(
                enzyme="trypsin",
                source_n=prot_seq[max(0, i) : 5 + i],
                source_c=prot_seq[14 + i : 20 + i],
                ms_assay={"acquisition_scheme": "dda"},
            ),
            provenance={"source_protein": "101"},
        )
        for i in range(8)
    ]
    endo_rows = [
        Observation(
            observation_id=f"en_{i}",
            source="merops_2022",
            endpoint="digest_observation",
            peptide=prot_seq[70 + i : 82 + i],
            mhc=(),
            value=1.0,
            unit="binary",
            context=Context(
                enzyme="ctss",
                source_n=prot_seq[60 + i : 70 + i],
                source_c=prot_seq[82 + i : 90 + i],
            ),
            provenance={"source_protein": "101", "cut_boundary": "n_term"},
        )
        for i in range(6)
    ]
    cyto_proc_rows = [
        Observation(
            observation_id=f"cp_{i}",
            source="soh2024",
            endpoint="proteasome_observation",
            peptide=prot_seq[10 + i : 19 + i],
            mhc=(),
            value=1.0 if i % 2 == 0 else 0.0,
            unit="binary",
            context=Context(
                enzyme="none",
                source_n=prot_seq[2 + i : 10 + i],
                source_c=prot_seq[19 + i : 27 + i],
            ),
            provenance={"cut_boundary": "both"},
        )
        for i in range(8)
    ]
    tcr_pos_only = [
        Observation(
            observation_id="tb_1",
            source="vdjdb",
            endpoint="tcr_binding",
            peptide="GILGFVFTL",
            mhc=(_MHC1,),
            tcr_a=_FULL_VA_1,
            tcr_b=_FULL_VB_1,
            value=1.0,
            unit="binary",
        ),
        Observation(
            observation_id="tb_2",
            source="vdjdb",
            endpoint="tcr_binding",
            peptide="NLVPMVATV",
            mhc=(_MHC1,),
            tcr_a=_FULL_VA_2,
            tcr_b=_FULL_VB_2,
            value=1.0,
            unit="binary",
        ),
    ]

    aug = otf.augment_batch(bulk_rows + endo_rows + cyto_proc_rows + tcr_pos_only, random.Random(7))
    # Bulk & endolysosomal rows now have matched value=0.0 same-protein decoys!
    audit = audit_assembled_batch_integrity(aug, has_tcr_infonce=True, strict_bce_negatives=True)
    assert audit["endpoints"]["bulk_observation"]["n_neg"] >= 8
    assert audit["endpoints"]["digest_observation[endolysosomal]"]["n_neg"] >= 6
    assert "Step-0 Endpoint Label Integrity Truth Table" in format_step0_endpoint_truth_table(audit)

    # Full train_step_v8: positive-only tcr_binding skips BCE (uses InfoNCE only),
    # proteasome_observation + cut_boundary trains proc_n_boundary_proj & proc_c_boundary_proj,
    # and enzyme_contrast routes cathepsin through endolysosomal_flank_projector!
    model = _tiny_v8()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    met = train_step_v8(
        model,
        opt,
        aug,
        tcr_infonce_weight=0.15,
        enzyme_contrast_weight=0.10,
    )
    assert "loss_tcell" not in met  # skipped all-positive tcr_binding BCE!
    assert met.get("loss_tcr_infonce", 0.0) > 0.0
    assert met.get("loss_enzyme_contrast", 0.0) > 0.0

    # Verify boundary projections & endolysosomal projector receive strictly positive gradients
    # from cellular protease contrast (proteasome vs cathepsin S; lab bulk_rows route separately!)
    model.zero_grad(set_to_none=True)
    loss_ez, _ = compute_v8_enzyme_contrast_loss(model, cyto_proc_rows[:4] + endo_rows[:3])
    assert loss_ez is not None and torch.isfinite(loss_ez)
    loss_ez.backward()
    assert model.proc_proj_endo is not None
    endo_g = sum(
        float(p.grad.norm().item()) for p in model.proc_proj_endo.parameters() if p.grad is not None
    )
    cyto_g = sum(
        float(p.grad.norm().item()) for p in model.proc_proj.parameters() if p.grad is not None
    )
    assert endo_g > 0.0 and cyto_g > 0.0
