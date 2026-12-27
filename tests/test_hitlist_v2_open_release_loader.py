"""Unit & live-contract tests for Hitlist v2 (open_release) star-schema loader (#242)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from presto.data.corpus_loader import (
    build_apc_contrast_pool_from_contrasts,
    extract_dia_vs_dda_pairs_from_contrasts,
    is_hitlist_unified_export_dir,
    load_hitlist_unified_export,
)
from presto.data.hitlist_v2_loader import (
    HitlistV2LoadPolicy,
    is_hitlist_v2_release_dir,
    load_hitlist_v2_expression_index,
    load_hitlist_v2_proteome_dict,
    load_hitlist_v2_release,
)
from presto.training.apc_contrasts import QUANT_CONTRAST_KEY


def _make_synthetic_v2_release(root: Path, *, include_v3_cols: bool = True) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    g1_a = (
        "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
    )
    g2_a = (
        "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLEN"
        "GKETLQR"
    )
    g1_dr = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
    g2_dr = (
        "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESF"
        "TVQRRV"
    )

    mhc_tbl = pa.table(
        {
            "mhc_id": pa.array([1, 2, 3], type=pa.int32()),
            "canonical_allele": ["HLA-A*02:01", "HLA-DRB1*01:01", "Gaga-BF2*04:01"],
            "mhc_class": ["I", "II", "I"],
            "gene": ["A", "DRB1", "BF2"],
            "species": ["Homo sapiens", "Homo sapiens", "Gallus gallus"],
            "species_category": ["human", "human", "bird"],
            "is_mutant": [False, False, False],
            "groove1": [g1_a, g1_dr, g1_a],
            "groove2": [g2_a, g2_dr, g2_a],
            "stalk1": ["", "", ""],
            "stalk2": ["", "", ""],
            "binding_groove": ["", "", ""],
            "groove_surface": ["", "", ""],
            "aliases": ["", "", ""],
        }
    )
    pq.write_table(mhc_tbl, root / "mhc.parquet")

    samp_dict: dict[str, object] = {
        "sample_id": pa.array([10, 11, 12, 13, 14, 15, 16, 17, 18], type=pa.int32()),
        "sample_key": [f"s{i}" for i in range(10, 19)],
        "study_id": [
            "pmid:1001",
            "pmid:1001",  # same study -> triggers 77.1% MS overlap dedup!
            "pmid:1002",
            "pmid:22394599",  # non-pMHC stability quarantine (#1718)
            "pmid:1004",  # year 2026 -> filtered when max_reference_year=2024
            "pmid:1005",  # unknown year -> filtered when include_unknown_reference_year=False
            "pmid:1006",  # test split -> strictly sealed!
            "pmid:1007",  # receptor / T-cell with delivery_mode="exogenous_peptide"
            "pmid:1008",  # bulk shotgun MS
        ],
        "dataset_id": [
            "ds_ms1",
            "ds_qms1",
            "ds_c2",
            "ds_bad_stab",
            "ds_future",
            "ds_unk_yr",
            "ds_test",
            "ds_tcell",
            "ds_bulk",
        ],
        "pmid": pa.array(
            [1001, 1001, 1002, 22394599, 1004, 1005, 1006, 1007, 1008], type=pa.int64()
        ),
        "reference_year": pa.array(
            [2022, 2022, 2023, 2012, 2026, None, 2021, 2023, 2022], type=pa.int32()
        ),
        "benchmark_partition": ["", "", "", "", "", "", "", "", ""],
        "split": ["train", "train", "train", "train", "train", "train", "test", "train", "train"],
        "unseen_study_val": [False] * 9,
        "species_apc": ["Homo sapiens"] * 9,
        "species_mhc": ["Homo sapiens"] * 9,
        "species_antigen": ["Homo sapiens"] * 9,
        "cell_line_name": ["A375"] * 9,
        "expression_profile_id": ["a375"] * 9,
        "mhc_ids": pa.array(
            [[1], [1], [2], [2], [1], [1], [1], [1], []], type=pa.list_(pa.int32())
        ),
        "mhc_class": ["I", "I", "II", "II", "I", "I", "I", "I", ""],
        "mhc_resolution_status": ["resolved"] * 8 + ["untyped"],
        "processing_pathway": ["endogenous_mhc_presentation"] * 9,
        "active_machinery": [""] * 9,
        "absent_machinery": [""] * 9,
        "cytokines": [""] * 9,
        "perturbation_target": [""] * 9,
        "perturbation_mode": [""] * 9,
        "ms_scope": [
            "mhc_elution",
            "mhc_elution",
            "mhc_elution",
            "",
            "mhc_elution",
            "mhc_elution",
            "mhc_elution",
            "",
            "bulk_shotgun",
        ],
        "ms_acquisition_scheme": ["dda"] * 9,
        "ms_analyzer_family": ["orbitrap"] * 9,
        "ms_ion_mobility": ["unknown"] * 9,
        "ms_fragmentation_mode": ["hcd"] * 9,
        # 0 unalkylated -> triggers self-retiring HitlistMSProtocolNormalizer!
        "ms_alkylation_state": ["open_cysteinylation"] * 9,
        "ms_labeling_chemistry": ["label_free"] * 9,
        "ms_prep_protocol": ["acid_elution_ip"] * 8 + ["enzymatic_digest"],
        "ms_search_mode": ["unknown"] * 9,
        "ms_rescoring_method": ["none"] * 9,
        "ms_id_evidence": ["msms_direct"] * 9,
        "digestion_enzyme": [""] * 8 + ["trypsin"],
        "assay_preparation": ["cellular"] * 9,
        "assay_mechanism": ["mass_spectrometry"] * 9,
        "assay_detector": ["lc_ms_ms"] * 9,
        "delivery_mode": [
            "endogenous",
            "endogenous",
            "endogenous",
            "endogenous",
            "endogenous",
            "endogenous",
            "endogenous",
            "exogenous_peptide",
            "",
        ],
        "temperature_c": pa.array([None] * 9, type=pa.float32()),
        "ph": pa.array([None] * 9, type=pa.float32()),
        "incubation_time_min": pa.array([None] * 9, type=pa.float32()),
    }
    if include_v3_cols:
        samp_dict["is_monoallelic"] = [True, True, True, True, True, True, True, True, False]
        samp_dict["has_predicted_restriction"] = [False] * 9
        samp_dict["mhc_allele_set_completeness"] = [
            "complete",
            "complete",
            "partial_subset",
            "complete",
            "complete",
            "complete",
            "complete",
            "complete",
            "untyped",
        ]
        samp_dict["allele_pairing_status"] = ["paired"] * 9
        samp_dict["mhc_capture_locus"] = ["pan_class1"] * 9
        samp_dict["fdr_tier"] = ["strict_le_1pct"] * 9
    pq.write_table(pa.table(samp_dict), root / "samples.parquet")

    # peptide_mappings (primary flanks + protein_id)
    pq.write_table(
        pa.table(
            {
                "peptide": ["GILGFVFTL", "NLVPMVATV", "PKYVKQNTLKLAT", "SIINFEKL", "ELAGIGILTV"],
                "protein_id": pa.array([101, 101, 102, 103, 104], type=pa.int32()),
                "start_pos": pa.array([10, 40, 20, 5, 15], type=pa.int32()),
                "n_flank": ["AAA", "CCC", "DDD", "EEE", "FFF"],
                "c_flank": ["GGG", "HHH", "KKK", "LLL", "MMM"],
                "n_terminus": [False, False, True, False, False],
                "c_terminus": [False, False, False, True, False],
                "is_primary": [True, True, True, True, True],
            }
        ),
        root / "peptide_mappings.parquet",
    )

    # mhc_ms_peptides covering ALL #242 rules:
    # 0: detected primary C1 (GILGFVFTL, sample 10)
    # 1: DUPLICATE of row 0 in sample 11 (same study/allele/pep) -> deduped in presence, kept in qMS
    # 2: detected non-primary charge +3 (has IM/RT) -> excluded from presence/qMS, kept in IM/RT!
    # 3: UNDETECTED empirical_run_min -> MUST NOT enter presence OR abundance!
    # 4: UNDETECTED reported_lloq -> MUST NOT enter presence, MUST enter abundance as qualifier='<'!
    # 5: detected primary C2 (PKYVKQNTLKLAT, sample 12)
    # 6: detected primary Gallus holdout (allele [3]) -> excluded on train!
    # 7: predicted_restriction row -> excluded when exclude_predicted_restriction=True!
    # 8: potential contaminant -> excluded when exclude_contaminants=True!
    # 9: test-split sample 16 -> NEVER loaded!
    ms_dict: dict[str, object] = {
        "obs_id": pa.array(list(range(10)), type=pa.int64()),
        "sample_id": pa.array([10, 11, 10, 11, 11, 12, 10, 10, 10, 16], type=pa.int32()),
        "peptide": [
            "GILGFVFTL",
            "GILGFVFTL",
            "GILGFVFTL",
            "NLVPMVATV",
            "SIINFEKL",
            "PKYVKQNTLKLAT",
            "ELAGIGILTV",
            "FLPSDFFPSV",
            "YLQPRTFLL",
            "KTFPPTEPK",
        ],
        "peptide_proforma": [
            "GILGFVFTL",
            "GILGFVFTL",
            "GILGFVFTL",
            "NLVPMVATV",
            "SIINFEKL",
            "PKYVKQNTLKLAT",
            "ELAGIGILTV",
            "FLPSDFFPSV",
            "YLQPRTFLL",
            "KTFPPTEPK",
        ],
        "wt_peptide": [""] * 10,
        "mhc_ids": pa.array(
            [[1], [1], [1], [1], [1], [2], [3], [1], [1], [1]], type=pa.list_(pa.int32())
        ),
        "source_record_id": [f"r{i}" for i in range(10)],
        "external_overlap_flags": pa.array([[]] * 10, type=pa.list_(pa.string())),
        "is_primary_precursor": [True, True, False, True, True, True, True, True, True, True],
        "detected": [True, True, True, False, False, True, True, True, True, True],
        "ms_confidence_tier": ["strict"] * 10,
        "n_psms": pa.array([5] * 10, type=pa.int32()),
        "qvalue": pa.array([0.001] * 10, type=pa.float32()),
        "pep": pa.array([0.001] * 10, type=pa.float32()),
        "n_replicates_detected": pa.array([2] * 10, type=pa.int16()),
        "n_replicates_total": pa.array([2] * 10, type=pa.int16()),
        "intensity": pa.array(
            [1e6, 2e6, 5e5, None, None, 3e6, 1e5, 1e5, 1e5, 9e6], type=pa.float64()
        ),
        "intensity_unit": ["peak_area"] * 10,
        "is_below_lod": [False, False, False, True, True, False, False, False, False, False],
        "lod_value": pa.array(
            [None, None, None, 100.0, 50.0, None, None, None, None, None], type=pa.float64()
        ),
        "lod_basis": [
            "empirical_run_min",
            "empirical_run_min",
            "empirical_run_min",
            "empirical_run_min",
            "reported_lloq",
            "empirical_run_min",
            "empirical_run_min",
            "empirical_run_min",
            "empirical_run_min",
            "empirical_run_min",
        ],
        "precursor_charge": pa.array([2, 2, 3, 2, 2, 2, 2, 2, 2, 2], type=pa.int8()),
        "retention_time_min": pa.array(
            [42.5, 43.0, 42.6, None, None, 55.1, None, None, None, None], type=pa.float32()
        ),
        "irt": pa.array([None] * 10, type=pa.float32()),
        "ion_mobility_inv_k0": pa.array(
            [0.85, None, 0.72, None, None, 1.05, None, None, None, None], type=pa.float32()
        ),
        "ccs_a2": pa.array([None] * 10, type=pa.float32()),
    }
    if include_v3_cols:
        ms_dict["is_predicted_restriction"] = [
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            True,
            False,
            False,
        ]
        ms_dict["is_potential_contaminant"] = [
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            True,
            False,
        ]
    pq.write_table(pa.table(ms_dict), root / "mhc_ms_peptides.parquet")

    # bulk_ms_peptides (strictly MHC-free)
    pq.write_table(
        pa.table(
            {
                "obs_id": pa.array([100, 101], type=pa.int64()),
                "sample_id": pa.array([18, 18], type=pa.int32()),
                "peptide": ["GILGFVFTL", "NLVPMVATV"],
                "peptide_proforma": ["GILGFVFTL", "NLVPMVATV"],
                "wt_peptide": ["", ""],
                "mhc_ids": pa.array([[], []], type=pa.list_(pa.int32())),
                "source_record_id": ["b0", "b1"],
                "external_overlap_flags": pa.array([[], []], type=pa.list_(pa.string())),
                "is_primary_precursor": [True, True],
                "detected": [True, True],
                "intensity": pa.array([1e6, 4e6], type=pa.float64()),
                "intensity_unit": ["arbitrary_intensity", "arbitrary_intensity"],
                "is_below_lod": [False, False],
                "lod_value": pa.array([None, None], type=pa.float64()),
                "lod_basis": ["empirical_run_min", "empirical_run_min"],
            }
        ),
        root / "bulk_ms_peptides.parquet",
    )

    # pmhc_assays (quant IC50 + quarantined PMID 22394599 stability + valid stability + future year)
    pq.write_table(
        pa.table(
            {
                "obs_id": pa.array([200, 201, 202, 203], type=pa.int64()),
                "sample_id": pa.array([10, 13, 12, 14], type=pa.int32()),
                "peptide": ["GILGFVFTL", "PKYVKQNTLKLAT", "PKYVKQNTLKLAT", "SIINFEKL"],
                "mhc_ids": pa.array([[1], [2], [2], [1]], type=pa.list_(pa.int32())),
                "endpoint": ["ic50", "t_half", "t_half", "ic50"],
                "value": pa.array([12.5, 4.0, 8.0, 50.0], type=pa.float64()),
                "qualifier": ["=", "=", "=", "="],
                "unit": ["nM", "hours", "hours", "nM"],
            }
        ),
        root / "pmhc_assays.parquet",
    )

    # processing_assays
    pq.write_table(
        pa.table(
            {
                "obs_id": pa.array([300], type=pa.int64()),
                "sample_id": pa.array([10], type=pa.int32()),
                "peptide": ["GILGFVFTL"],
                "mhc_ids": pa.array([[]], type=pa.list_(pa.int32())),
                "processing_stage": ["tap"],
                "endpoint": ["tap_ic50"],
                "value": pa.array([150.0], type=pa.float64()),
                "qualifier": ["="],
                "unit": ["nM"],
            }
        ),
        root / "processing_assays.parquet",
    )

    # receptor_assays (delivery_mode="exogenous_peptide" -> normalized to "peptide"!)
    pq.write_table(
        pa.table(
            {
                "obs_id": pa.array([400], type=pa.int64()),
                "sample_id": pa.array([17], type=pa.int32()),
                "peptide": ["GILGFVFTL"],
                "mhc_ids": pa.array([[1]], type=pa.list_(pa.int32())),
                "receptor_family": ["tcr_cd8"],
                "coreceptor": ["CD8"],
                "receptor_gene": ["TRB"],
                "assay_family": ["pmhc_multimer"],
                "in_vivo_exposure": ["unknown"],
                "apc_context": ["unknown"],
                "antigen_origin": ["viral"],
                "effector_tcr_name": ["cloneA"],
                "tcr_alpha": [""],
                "tcr_beta": [""],
                "endpoint": ["pmhc_multimer"],
                "value": pa.array([1.0], type=pa.float64()),
                "qualifier": ["="],
                "unit": ["binary"],
            }
        ),
        root / "receptor_assays.parquet",
    )

    # contrasts (presence_delta with delta_value=None + dia_vs_dda)
    pq.write_table(
        pa.table(
            {
                "contrast_id": pa.array([500, 501], type=pa.int64()),
                "contrast_type": ["apc_perturbation", "dia_vs_dda"],
                "sample_id_a": pa.array([10, 10], type=pa.int32()),
                "sample_id_b": pa.array([11, 11], type=pa.int32()),
                "peptide": ["GILGFVFTL", "NLVPMVATV"],
                "mhc_ids": pa.array([[1], [1]], type=pa.list_(pa.int32())),
                "perturbation_target": ["B2M", "acquisition_dia_vs_dda"],
                "condition_a": ["hap1_b2m_ko", "dia"],
                "condition_b": ["hap1_wt", "dda"],
                "value_a": pa.array([None, 2e6], type=pa.float64()),
                "value_b": pa.array([5e6, 1e6], type=pa.float64()),
                "delta_value": pa.array([None, 1.0], type=pa.float32()),
                "delta_unit": ["presence_delta", "log2_fold_change"],
            }
        ),
        root / "contrasts.parquet",
    )

    # proteins & expression
    pq.write_table(
        pa.table(
            {
                "protein_id": pa.array([101, 102], type=pa.int32()),
                "species": ["Homo sapiens", "Mus musculus"],
                "sequence": ["MAAAGILGFVFTLGGGNLVPMVATVHHH", "MPKYVKQNTLKLATKKK"],
                "is_default_background": [True, False],
            }
        ),
        root / "proteins.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "expression_profile_id": ["a375", "a375"],
                "gene_name": ["TP53", "ACTB"],
                "gene_id": ["ENSG00000141510", "ENSG00000075624"],
                "tpm": pa.array([25.0, 800.0], type=pa.float32()),
            }
        ),
        root / "expression.parquet",
    )
    (root / "manifest.json").write_text(
        json.dumps({"schema_version": 3 if include_v3_cols else 2, "files": {}}),
        encoding="utf-8",
    )
    return root


def test_hitlist_v2_loader_enforces_all_five_issue_242_rules(tmp_path: Path) -> None:
    rel_dir = _make_synthetic_v2_release(tmp_path / "v15_synth", include_v3_cols=True)
    assert is_hitlist_v2_release_dir(rel_dir)
    assert is_hitlist_unified_export_dir(rel_dir)

    # Strict test_accessed=False guard & invalid split rejection (#244)
    with pytest.raises(PermissionError, match="test_accessed=False"):
        load_hitlist_v2_release(rel_dir, policy=HitlistV2LoadPolicy(splits=("test",)))
    with pytest.raises(ValueError, match="Unsupported split"):
        load_hitlist_v2_release(rel_dir, policy=HitlistV2LoadPolicy(splits=("trian",)))

    # Strict year embargo (include_unknown_reference_year=False drops sample 14 [2026] & 15 [None])
    pol = HitlistV2LoadPolicy(
        splits=("train",),
        max_reference_year=2024,
        include_unknown_reference_year=False,
        exclude_mhc_species=("gallus", "canis"),
        exclude_predicted_restriction=True,
        exclude_contaminants=True,
        deduplicate_ms_presence=True,
        include_reported_lloq_censored=True,
        compute_rank_gauss_scores=True,
    )
    exp = load_hitlist_v2_release(rel_dir, policy=pol)
    rec = exp.normalization_receipt
    assert rec["test_accessed"] is False
    assert rec["alkylation_remapped_samples"] >= 1
    assert rec["dedup_dropped_ms_presence_rows"] == 1  # row 1 deduped against row 0!
    assert rec["dda_empirical_missing_excluded_from_presence"] == 1  # row 3 excluded!
    assert rec["reported_lloq_censored_kept"] == 1  # row 4 kept in abundance as '<'
    assert rec["predicted_restriction_dropped"] == 1  # row 7 dropped!
    assert rec["contaminants_dropped"] == 1  # row 8 dropped!

    # Presence Class I: only GILGFVFTL once (deduped; holdout/pred_restr/contam/test excluded)
    c1_elut = exp.streams["class1_elution_ms"]
    assert len(c1_elut) == 1
    o0 = c1_elut[0]
    assert o0.peptide == "GILGFVFTL"
    assert o0.context.source_n == "AAA" and o0.context.source_c == "GGG"
    assert o0.context.ms_assay.get("alkylation_state") == "unalkylated"

    # Presence Class II: PKYVKQNTLKLAT with primary flanks + n_terminus=True
    c2_elut = exp.streams["class2_elution_ms"]
    assert len(c2_elut) == 1
    assert c2_elut[0].peptide == "PKYVKQNTLKLAT"
    assert c2_elut[0].context.n_terminus is True

    # Quantitative abundance: rows 0, 1, 5 (detected) + row 4 (reported_lloq '<'), NOT row 3!
    qms = exp.streams["quantitative_ms_abundance"]
    q_obs = [qms[i] for i in range(len(qms))]
    q_peps = {o.peptide for o in q_obs}
    assert q_peps == {"GILGFVFTL", "PKYVKQNTLKLAT", "SIINFEKL"}
    lloq_obs = [o for o in q_obs if o.peptide == "SIINFEKL"][0]
    assert lloq_obs.qualifier == "<"
    assert lloq_obs.value == pytest.approx(math.log10(50.0), abs=1e-5)

    # RT & IM keep ALL charge states (including non-primary row 2 with charge +3 & IM=0.72!)
    im_pool = exp.streams["ms_ion_mobility"]
    im_vals = sorted(float(v) for i in range(len(im_pool)) if (v := im_pool[i].value) is not None)
    assert len(im_vals) == 3
    assert im_vals[0] == pytest.approx(0.72, abs=1e-4)

    # Stability quarantined PMID 22394599 (sample 13) while keeping sample 12!
    stab = exp.streams["peptide_mhc_stability"]
    assert len(stab) == 1
    assert stab[0].value == pytest.approx(480.0)  # 8.0 hours -> 480 min

    # Year embargo dropped sample 14 (year 2026) from quant affinity!
    aff1 = exp.streams["class1_quantitative_affinity"]
    assert len(aff1) == 1 and aff1[0].peptide == "GILGFVFTL"

    # T-cell delivery_mode="exogenous_peptide" normalized cleanly to canonical "peptide"!
    tc1 = exp.streams["class1_tcell_response"]
    assert len(tc1) == 1
    assert tc1[0].context.delivery == "peptide"

    # Contrasts: presence_delta B2M loss recovered + dia_vs_dda log2->log10 extracted
    apc = build_apc_contrast_pool_from_contrasts(
        exp.contrasts_table,
        mhc_by_id=exp.mhc_catalog,
        mhc_tuple=exp.mhc_tuple,
        id_to_slot=exp.mhc_id_to_slot,
        split="train",
        flank_hydrator=exp.flank_hydrator,
    )
    assert apc is not None and len(apc) == 1
    meta = apc[0].provenance[QUANT_CONTRAST_KEY]
    assert meta["fc_censor_status"] == "left_censored_loss"
    assert meta["target_log2_fc"] == pytest.approx(-3.0)
    assert apc[0].context.source_n == "AAA"

    dia = extract_dia_vs_dda_pairs_from_contrasts(exp.contrasts_table, split="train")
    assert len(dia) == 1 and dia[0][0] == "NLVPMVATV"
    assert dia[0][1] == pytest.approx(math.log10(2.0), abs=1e-5)

    # Auto-delegation through load_hitlist_unified_export works identically
    exp2 = load_hitlist_unified_export(rel_dir, split="train", max_reference_year=2024)
    assert len(exp2.streams["class1_elution_ms"]) == 1

    # Proteome & expression helpers
    prots = load_hitlist_v2_proteome_dict(rel_dir, default_background_only=True)
    assert prots == {"101": "MAAAGILGFVFTLGGGNLVPMVATVHHH"}
    eidx = load_hitlist_v2_expression_index(rel_dir)
    assert eidx.lookup_tpm("a375", gene_name="TP53") == pytest.approx(25.0)


def test_hitlist_v2_loader_enforces_audit_invariants(tmp_path: Path) -> None:
    rel_dir = _make_synthetic_v2_release(tmp_path / "v15_audit", include_v3_cols=True)

    # #244: empty splits with allow_test_split=False still excludes sealed test sample
    all_dev = load_hitlist_v2_release(
        rel_dir, policy=HitlistV2LoadPolicy(splits=(), allow_test_split=False)
    )
    assert all_dev.test_accessed is False
    assert all_dev.normalization_receipt["test_accessed"] is False

    # #247: duplicate mhc_id in mhc.parquet raises ValueError
    mhc_tbl = pq.read_table(rel_dir / "mhc.parquet")
    pq.write_table(pa.concat_tables([mhc_tbl, mhc_tbl.slice(0, 1)]), rel_dir / "mhc.parquet")
    with pytest.raises(ValueError, match="Duplicate mhc_id"):
        load_hitlist_v2_release(rel_dir)
    pq.write_table(mhc_tbl, rel_dir / "mhc.parquet")

    # #259/#260/#262: unrecognized endpoint, unsupported unit, & unsupported qualifier quarantined
    pmhc_orig = pq.read_table(rel_dir / "pmhc_assays.parquet")
    bad_rows = pa.Table.from_pylist(
        [
            {
                "obs_id": 9001,
                "sample_id": 10,
                "peptide": "AAAAAAAAA",
                "mhc_ids": [1],
                "endpoint": "binding_affinity",
                "value": 50.0,
                "unit": "nM",
                "qualifier": "=",
                "is_predicted_restriction": False,
            },
            {
                "obs_id": 9002,
                "sample_id": 10,
                "peptide": "AAAAAAAAA",
                "mhc_ids": [1],
                "endpoint": "ic50",
                "value": 50.0,
                "unit": "AU",
                "qualifier": "=",
                "is_predicted_restriction": False,
            },
            {
                "obs_id": 9003,
                "sample_id": 10,
                "peptide": "AAAAAAAAA",
                "mhc_ids": [1],
                "endpoint": "ic50",
                "value": 50.0,
                "unit": "nM",
                "qualifier": "~",
                "is_predicted_restriction": False,
            },
        ],
        schema=pmhc_orig.schema,
    )
    pq.write_table(pa.concat_tables([pmhc_orig, bad_rows]), rel_dir / "pmhc_assays.parquet")
    exp_q = load_hitlist_v2_release(rel_dir)
    q_counts = exp_q.normalization_receipt["quarantined_rows"]
    assert q_counts["unsupported_endpoint"] == 1
    assert q_counts["unsupported_unit"] == 1
    assert q_counts["unsupported_qualifier"] == 1
    aff_peps = exp_q.streams["class1_quantitative_affinity"].column_pylist("peptide")
    assert "AAAAAAAAA" not in aff_peps
    assert len(aff_peps) == 2
