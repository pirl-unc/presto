"""Adversarial unit tests for #289 peptide-family validation panel recovery & family-aware eval."""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

from presto.data.peptide_family_validation import (
    CandidateMeasurement,
    ProvenanceProtectedIndex,
    assign_peptide_families,
    evaluate_peptide_family_panel,
    recover_peptide_family_validation_panel,
)


def _cand(
    rid: str,
    pep: str,
    *,
    val: float | None = 120.0,
    qualifier: str = "=",
    mhc_class: str = "II",
    c1: str = "DRA_ALPHA",
    c2: str = "DRB1_0101_BETA",
    study: str = "study_a",
    pmid: str = "11111111",
    overlap: str = "",
    proforma: str = "",
    gen_neg: bool = False,
    qual_rej: str = "",
) -> CandidateMeasurement:
    return CandidateMeasurement(
        record_id=rid,
        peptide=pep,
        mhc_class=mhc_class,
        mhc_chain1=c1,
        mhc_chain2=c2,
        mhc_label="HLA-DRB1*01:01",
        endpoint="ic50",
        value=val,
        qualifier=qualifier,
        unit="nM",
        assay_method="purified/competitive/radioactivity",
        study_id=study,
        pmid=pmid,
        peptide_proforma=proforma or pep,
        training_set_overlap=overlap,
        is_generated_negative=gen_neg,
        quality_rejection_reason=qual_rej,
    )


def test_abc_bridge_dual_sealed_missing_provenance_and_replicates(tmp_path: Path) -> None:
    """Verify #289: A-B-C bridge, val-only, dual val/TEST, replicates, and fail-closed."""
    # Val peptide A (len 15): shares 8-mer "ACDEFGHI" with B1 (val-only) & B_bridge (A-B-C)
    pep_a_val = "KKACDEFGHIMNPQR"
    # Validation-only candidate B1 (shares 8-mer with A, disjoint from retained train)
    pep_b1_ok = "WWACDEFGHISTVWY"
    # A-B-C bridge candidate: shares 8-mer "ACDEFGHI" with val A AND "QWRTYPLK" with train C
    # -> MUST BE REJECTED!
    pep_b_bridge = "ACDEFGHIQWRTYPLK"
    pep_c_train = "MMQWRTYPLKNNNN"
    # Dual validation + sealed TEST peptide: matches val A and sealed S -> SEALED WINS!
    pep_s_sealed = "MMMMYYYYWWWWVVV"
    pep_dual = "ACDEFGHIMMMMYYYY"
    # Unknown provenance peptide (ambiguous) -> FAIL CLOSED!
    pep_unknown_ref = "GGGGHHHHIIIIKKK"
    pep_unknown_cand = "AAGGGHHHHILLLKK"  # I/L-collapsed shares 8-mer with unknown_ref!

    prov = ProvenanceProtectedIndex(
        validation_cls2=[pep_a_val],
        sealed_cls2=[pep_s_sealed],
        unknown_cls2=[pep_unknown_ref],
    )

    existing_val = [
        _cand("val_a", pep_a_val, val=50.0, study="val_study"),
    ]
    train_cands = [
        # 1. Eligible validation-only match (external-predictor disjoint)
        _cand("cand_b1_s1", pep_b1_ok, val=80.0, study="st1", overlap="none"),
        # 2. Exact duplicate of cand_b1_s1 -> deduplicated
        _cand("cand_b1_s1_dup", pep_b1_ok, val=80.0, study="st1", overlap="none"),
        # 3. Independent replicate of pep_b1_ok in a second study -> preserved!
        _cand("cand_b1_s2", pep_b1_ok, val=95.0, study="st2", overlap="netmhciipan43_ba"),
        # 4. Exact duplicate of existing validation record -> deduplicated
        _cand("cand_val_dup", pep_a_val, val=50.0, study="val_study"),
        # 5. A-B-C bridge -> MUST BE REJECTED
        _cand("cand_abc", pep_b_bridge, val=150.0, study="st3"),
        # 6. Dual validation + sealed match -> SEALED WINS -> MUST BE REJECTED
        _cand("cand_dual", pep_dual, val=200.0, study="st4"),
        # 7. Missing/unknown provenance -> FAIL CLOSED -> MUST BE REJECTED
        _cand("cand_unk", pep_unknown_cand, val=300.0, study="st5"),
        # 8. Generated negative -> MUST BE REJECTED
        _cand("cand_gen", pep_b1_ok, val=50000.0, study="st6", gen_neg=True),
        # 9. Quality-rejected row -> MUST BE REJECTED
        _cand("cand_qbad", pep_b1_ok, val=100.0, study="st7", qual_rej="predicted_restriction"),
        # 10. Missing MHC-II beta chain -> MUST BE REJECTED
        _cand("cand_nobeta", pep_b1_ok, val=100.0, study="st8", c2=""),
    ]

    res = recover_peptide_family_validation_panel(
        train_candidates=train_cands,
        existing_validation=existing_val,
        provenance_index=prov,
        retained_training_peptides_cls2=[pep_c_train],
        target_mhc_classes=("II",),
    )

    # Canonical validation membership strictly unchanged
    assert [r.record_id for r in res.canonical_records] == ["val_a"]
    # ONLY the two non-duplicate validation-only replicates survive
    assert [r.record_id for r in res.recovered_records] == ["cand_b1_s1", "cand_b1_s2"]
    assert res.manifest["test_accessed"] is False
    assert res.manifest["canonical_membership_unchanged"] is True
    assert res.manifest["zero_prohibited_train_overlap"] is True
    assert res.manifest["recovered_added"]["rows"] == 2
    assert res.manifest["recovered_added"]["distinct_peptide_mhc_pairs"] == 1
    assert res.manifest["recovered_added"]["studies"] == 2
    assert res.manifest["external_predictor_disjoint_recovered"]["rows"] == 1

    excl = res.manifest["excluded_by_reason"]
    assert excl["abc_train_bridge:shared8mer"] == 1
    assert excl["dual_validation_and_sealed"] == 1
    assert excl["unknown_ambiguous_provenance"] == 1
    assert excl["duplicate_of_existing_validation"] == 1
    assert excl["duplicate_within_recovered"] == 1
    assert excl["generated_negative"] == 1
    assert excl["quality_rejected:predicted_restriction"] == 1
    assert excl["quality_rejected:missing_mhc2_beta_chain"] == 1

    # Verify legacy v1 combined sidecar (without provenance separation) ALWAYS fails closed!
    legacy_p = tmp_path / "legacy_embargo.json.gz"
    with gzip.open(legacy_p, "wt", encoding="utf-8") as fh:
        json.dump(
            {
                "schema": "presto.protected_embargo_sidecar.v1",
                "test_accessed": False,
                "cls1_peptides": [],
                "cls2_peptides": [pep_a_val],
            },
            fh,
        )
    legacy_prov = ProvenanceProtectedIndex.from_sidecar(legacy_p)
    res_legacy = recover_peptide_family_validation_panel(
        train_candidates=[_cand("c1", pep_b1_ok, val=80.0)],
        existing_validation=existing_val,
        provenance_index=legacy_prov,
        target_mhc_classes=("II",),
    )
    assert len(res_legacy.recovered_records) == 0
    assert res_legacy.manifest["excluded_by_reason"]["unknown_ambiguous_provenance"] == 1

    # Verify v2 provenance sidecar round-trip keeps sealed winning over validation
    v2_p = tmp_path / "prov_v2.json.gz"
    prov.save_sidecar_v2(v2_p)
    v2_prov = ProvenanceProtectedIndex.from_sidecar(v2_p)
    assert v2_prov.classify_exclusion(pep_b1_ok, mhc_class="II").status == "validation_only"
    assert v2_prov.classify_exclusion(pep_dual, mhc_class="II").status == "sealed"
    assert (
        v2_prov.classify_exclusion(pep_unknown_cand, mhc_class="II").status == "unknown_ambiguous"
    )

    # Verify split_v2_dir loader reads label-free sealed files with sealed winning over val
    sdir = tmp_path / "split_v2"
    sdir.mkdir()
    with gzip.open(sdir / "t1.txt.gz", "wt", encoding="utf-8") as fh:
        fh.write("GILGFVFTL\n")
    with gzip.open(sdir / "t2.txt.gz", "wt", encoding="utf-8") as fh:
        fh.write(f"{pep_s_sealed}\n")
    (sdir / "split_manifest.json").write_text(
        json.dumps(
            {
                "schema": "presto.clean_disjoint_split.v2",
                "test_accessed": False,
                "class_I_test": {"pmids": ["40466865"], "peptides_file": "t1.txt.gz"},
                "class_II_test": {"pmids": ["42797554"], "peptides_file": "t2.txt.gz"},
            }
        ),
        encoding="utf-8",
    )
    sp_prov = ProvenanceProtectedIndex.from_split_v2_and_validation(
        sdir, validation_cls2=[pep_a_val]
    )
    assert sp_prov.classify_exclusion(pep_dual, mhc_class="II").status == "sealed"
    assert sp_prov.classify_exclusion(pep_b1_ok, mhc_class="II").status == "validation_only"
    assert (
        sp_prov.classify_exclusion("QQQQQQQQQ", mhc_class="II", pmid="42797554").status == "sealed"
    )


def test_family_balanced_and_external_disjoint_evaluation() -> None:
    """Verify family clustering, family-balanced vs obs-weighted metrics, and CIs."""
    # Family 1 (5 related peptides) vs Family 2 (1 peptide) vs Family 3 (1 peptide)
    f1 = [
        _cand(f"f1_{i}", f"{'A' * i}ACDEFGHIKLM{'G' * (4 - i)}", val=10.0 * (i + 1), overlap="none")
        for i in range(5)
    ]
    f2 = [_cand("f2_0", "PPPPQQQQRRRRSSS", val=2000.0, overlap="none")]
    f3 = [_cand("f3_0", "WWWWYYYYFFFFVVV", val=20000.0, overlap="netmhciipan43_ba")]
    canonical = [f1[0], f2[0], f3[0]]
    recovered = f1[1:]
    combined = canonical + recovered
    fmap = assign_peptide_families([r.peptide for r in combined])
    assert len({fmap[r.peptide] for r in f1}) == 1
    assert len({fmap[r.peptide] for r in combined}) == 3

    from presto.data.peptide_family_validation import PeptideFamilyPanelResult

    panel = PeptideFamilyPanelResult(
        canonical_records=tuple(canonical),
        recovered_records=tuple(recovered),
        combined_records=tuple(combined),
        family_map=fmap,
        manifest={"test_accessed": False},
    )
    preds = {r.record_id: math.log10(float(r.value or 100.0)) + 0.05 for r in combined}
    report = evaluate_peptide_family_panel(panel, preds, n_boot=200, seed=7)
    assert report["test_accessed"] is False
    assert report["canonical_existing"]["n_rows"] == 3
    assert report["combined_expanded"]["n_rows"] == 7
    assert report["combined_expanded"]["n_families"] == 3
    assert report["combined_expanded"]["observation_weighted"]["spearman"] > 0.99
    assert report["combined_expanded"]["family_balanced"]["spearman"] > 0.99
    assert len(report["combined_expanded"]["family_balanced_spearman_ci95"]) == 2
    assert report["external_predictor_disjoint_combined"]["n_rows"] == 6
    assert report["combined_expanded"]["threshold_500nm"]["family_balanced_auroc"] == 1.0


def test_build_v2_pmhc_peptide_family_panel_end_to_end(tmp_path: Path) -> None:
    """End-to-end Hitlist v2 test: elution/contrast A-B-C bridges, uM->nM, PTMs & unknown guard."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from presto.data.peptide_family_validation import (
        build_v2_pmhc_peptide_family_panel,
        load_canonical_validation_measurements,
    )

    rel_dir = tmp_path / "hitlist_v2"
    rel_dir.mkdir()
    g1 = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPIT"
    g2 = (
        "GDTRPRFLEQVKHECHFFNGTERVRFLDRYFYHQEEYVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQKRAAVDTYCRHNYGV"
        "GESFTVQR"
    )

    # Minimal valid Hitlist v2 release tables
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "mhc_id": 1,
                    "canonical_allele": "HLA-DRB1*01:01",
                    "mhc_class": "II",
                    "gene": "DRB1",
                    "species": "Homo sapiens",
                    "species_category": "human",
                    "is_mutant": False,
                    "groove1": g1,
                    "groove2": g2,
                    "stalk1": "",
                    "stalk2": "",
                }
            ]
        ),
        rel_dir / "mhc.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "sample_id": 10,
                    "study_id": "study_train_ba",
                    "dataset_id": "ds1",
                    "pmid": "22222222",
                    "reference_year": 2022,
                    "split": "train",
                    "mhc_class": "II",
                    "assay_preparation": "purified",
                    "assay_mechanism": "competitive",
                    "assay_detector": "radioactivity",
                },
                {
                    "sample_id": 11,
                    "study_id": "study_train_ms",
                    "dataset_id": "ds2",
                    "pmid": "33333333",
                    "reference_year": 2022,
                    "split": "train",
                    "mhc_class": "II",
                },
                {
                    "sample_id": 12,
                    "study_id": "study_val_ba",
                    "dataset_id": "ds3",
                    "pmid": "44444444",
                    "reference_year": 2023,
                    "split": "validation",
                    "mhc_class": "II",
                    "assay_preparation": "purified",
                    "assay_mechanism": "competitive",
                    "assay_detector": "radioactivity",
                },
                {
                    "sample_id": 13,
                    "study_id": "study_sealed_test",
                    "dataset_id": "ds4",
                    "pmid": "42797554",
                    "reference_year": 2026,
                    "split": "test",
                    "mhc_class": "II",
                },
            ]
        ),
        rel_dir / "samples.parquet",
    )

    pep_val = "KKACDEFGHIMNPQR"  # Validation anchor (8-mer ACDEFGHI)
    pep_ok = "WWACDEFGHISTVWY"  # Eligible validation-only candidate (PTM + uM unit)
    pep_elut_bridge = "ACDEFGHINNNNNPPP"  # Bridges to retained elution C1 (NNNNNPPP)
    pep_elut_c1 = "QQNNNNNPPPRRRSS"
    pep_ctr_bridge = "ACDEFGHIKKKKWWWW"  # Bridges to retained paired contrast C2 (KKKKWWWW)
    pep_ctr_c2 = "TTKKKKWWWWVVVAA"
    pep_sealed = "MMMMYYYYFFFFVVV"  # Sealed TEST
    pep_dual = "ACDEFGHIMMMMYYYY"  # Dual val + sealed -> SEALED WINS
    pep_unacc = "DDDDDDDDGGGGGGG"  # Unaccounted in legacy sidecar -> UNKNOWN -> FAIL CLOSED
    pep_unacc_cand = "AADDDDDDDDGGGGG"

    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "obs_id": "ms1",
                    "sample_id": 11,
                    "peptide": pep_elut_c1,
                    "peptide_proforma": pep_elut_c1,
                    "mhc_ids": [1],
                    "detected": True,
                    "is_primary_precursor": True,
                }
            ]
        ),
        rel_dir / "mhc_ms_peptides.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "comparison_id": "cmp1",
                    "comparison_type": "apc_perturbation",
                    "sample_id_a": 11,
                    "sample_id_b": 11,
                    "peptide": pep_ctr_c2,
                    "mhc_ids": [1],
                    "perturbation_target": "HLA-DM",
                    "condition_a": "wt",
                    "condition_b": "ko",
                    "target_log2_fc": 1.2,
                }
            ]
        ),
        rel_dir / "paired_comparisons.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "obs_id": "ba_ok",
                    "sample_id": 10,
                    "peptide": pep_ok,
                    "peptide_proforma": "WWAC[Carbamidomethyl]DEFGHISTVWY",
                    "mhc_ids": [1],
                    "training_set_overlap": "none",
                    "endpoint": "ic50",
                    "value": 0.25,  # 0.25 uM = 250.0 nM
                    "qualifier": ">=",
                    "unit": "uM",
                    "is_below_lod": False,
                    "lod_value": None,
                },
                {
                    "obs_id": "ba_elut_bridge",
                    "sample_id": 10,
                    "peptide": pep_elut_bridge,
                    "peptide_proforma": pep_elut_bridge,
                    "mhc_ids": [1],
                    "training_set_overlap": "none",
                    "endpoint": "ic50",
                    "value": 100.0,
                    "qualifier": "=",
                    "unit": "nM",
                    "is_below_lod": False,
                    "lod_value": None,
                },
                {
                    "obs_id": "ba_ctr_bridge",
                    "sample_id": 10,
                    "peptide": pep_ctr_bridge,
                    "peptide_proforma": pep_ctr_bridge,
                    "mhc_ids": [1],
                    "training_set_overlap": "none",
                    "endpoint": "ic50",
                    "value": 120.0,
                    "qualifier": "=",
                    "unit": "nM",
                    "is_below_lod": False,
                    "lod_value": None,
                },
                {
                    "obs_id": "ba_dual",
                    "sample_id": 10,
                    "peptide": pep_dual,
                    "peptide_proforma": pep_dual,
                    "mhc_ids": [1],
                    "training_set_overlap": "none",
                    "endpoint": "ic50",
                    "value": 90.0,
                    "qualifier": "=",
                    "unit": "nM",
                    "is_below_lod": False,
                    "lod_value": None,
                },
                {
                    "obs_id": "ba_unacc",
                    "sample_id": 10,
                    "peptide": pep_unacc_cand,
                    "peptide_proforma": pep_unacc_cand,
                    "mhc_ids": [1],
                    "training_set_overlap": "none",
                    "endpoint": "ic50",
                    "value": 80.0,
                    "qualifier": "=",
                    "unit": "nM",
                    "is_below_lod": False,
                    "lod_value": None,
                },
                {
                    "obs_id": "ba_val",
                    "sample_id": 12,
                    "peptide": pep_val,
                    "peptide_proforma": pep_val,
                    "mhc_ids": [1],
                    "training_set_overlap": "none",
                    "endpoint": "ic50",
                    "value": 50.0,
                    "qualifier": "=",
                    "unit": "nM",
                    "is_below_lod": False,
                    "lod_value": None,
                },
            ]
        ),
        rel_dir / "pmhc_assays.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "peptide": pep_elut_c1,
                    "protein_id": 1,
                    "n_flank": "AAA",
                    "c_flank": "GGG",
                    "is_primary": True,
                }
            ]
        ),
        rel_dir / "peptide_mappings.parquet",
    )
    (rel_dir / "manifest.json").write_text(json.dumps({"release_version": "test_v16"}))

    # Build provenance via from_validation_panels_and_split_v2 with legacy sidecar unknown check
    val_dir = tmp_path / "val_panels"
    val_dir.mkdir()
    canon_jsonl = val_dir / "affinity-validation.jsonl"
    canon_jsonl.write_text(
        json.dumps(
            {
                "observation_id": "canon_val_1",
                "peptide": pep_val,
                "endpoint": "ic50",
                "value": 50.0,
                "unit": "nM",
                "qualifier": "=",
                "mhc": [
                    {
                        "groove1": g1,
                        "groove2": g2,
                        "mhc_class": "II",
                        "provenance": {"reported_restriction": "HLA-DRB1*01:01"},
                    }
                ],
                "assay_method": {
                    "preparation": "purified",
                    "mechanism": "competitive",
                    "detector": "radioactivity",
                },
                "provenance": {"study_id": "study_val_ba", "raw_record": {"pmid": 44444444}},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    sdir = tmp_path / "split_v2"
    sdir.mkdir()
    with gzip.open(sdir / "t1.txt.gz", "wt", encoding="utf-8") as fh:
        fh.write("GILGFVFTL\n")
    with gzip.open(sdir / "t2.txt.gz", "wt", encoding="utf-8") as fh:
        fh.write(f"{pep_sealed}\n")
    (sdir / "split_manifest.json").write_text(
        json.dumps(
            {
                "schema": "presto.clean_disjoint_split.v2",
                "test_accessed": False,
                "class_I_test": {"pmids": ["40466865"], "peptides_file": "t1.txt.gz"},
                "class_II_test": {"pmids": ["42797554"], "peptides_file": "t2.txt.gz"},
            }
        ),
        encoding="utf-8",
    )
    leg_p = tmp_path / "legacy_v1.json.gz"
    with gzip.open(leg_p, "wt", encoding="utf-8") as fh:
        json.dump(
            {
                "schema": "presto.protected_embargo_sidecar.v1",
                "cls1_peptides": ["GILGFVFTL"],
                "cls2_peptides": [pep_val, pep_sealed, pep_unacc],
                "exclude_pmids_cls1": ["40466865"],
                "exclude_pmids_cls2": ["42797554"],
            },
            fh,
        )

    prov = ProvenanceProtectedIndex.from_validation_panels_and_split_v2(
        sdir,
        validation_jsonl_dirs=[val_dir],
        legacy_sidecar_path=leg_p,
    )
    assert prov.unknown_cls2.exact == {pep_unacc}

    canon_recs = load_canonical_validation_measurements(canon_jsonl, target_mhc_classes=("II",))
    out_dir = tmp_path / "out_panel"
    res = build_v2_pmhc_peptide_family_panel(
        rel_dir,
        prov,
        target_mhc_classes=("II",),
        extra_existing_validation=canon_recs,
        out_dir=out_dir,
    )

    assert len(res.recovered_records) == 1
    rec0 = res.recovered_records[0]
    assert rec0.peptide == pep_ok
    assert rec0.peptide_proforma == "WWAC[Carbamidomethyl]DEFGHISTVWY"
    assert rec0.mhc_chain1 == g1
    assert rec0.mhc_chain2 == g2
    assert rec0.qualifier == ">="
    assert math.isclose(float(rec0.value or 0.0), 250.0, rel_tol=1e-6)
    assert rec0.unit == "nM"
    assert res.manifest["test_accessed"] is False
    assert res.manifest["excluded_by_reason"]["abc_train_bridge:shared8mer"] == 2
    assert res.manifest["excluded_by_reason"]["dual_validation_and_sealed"] == 1
    assert res.manifest["excluded_by_reason"]["unknown_ambiguous_provenance"] == 1

    saved_tbl = pq.read_table(out_dir / "peptide_family_val_panel.parquet")
    assert "panel_role" in saved_tbl.schema.names
    assert (out_dir / "expansion_manifest.json").is_file()

    # Untagged legacy canonical rows MUST fail closed, while audited Hitlist v2 rows verify disjoint
    by_id = {
        row["record_id"]: row["is_external_predictor_disjoint"] for row in saved_tbl.to_pylist()
    }
    assert by_id["canon_val_1"] is False
    # Audited Hitlist v2 row with empty training_set_overlap MUST be verified disjoint!
    rec_rows = [row for row in saved_tbl.to_pylist() if row["panel_role"] == "recovered"]
    assert len(rec_rows) == 1 and rec_rows[0]["is_external_predictor_disjoint"] is True


def test_fail_closed_external_overlap_and_schema_sanity_guards(tmp_path: Path) -> None:
    """Verify Presto fails closed on unaudited overlap sources, missing columns & n<=100 panels."""
    import pyarrow as pa
    import pytest

    from presto.data.hitlist_v2_loader import (
        extract_nonoverlapping_val_observations,
        verify_loaded_overlap_sources,
    )
    from presto.data.peptide_family_validation import (
        CandidateMeasurement,
        _format_overlap_provenance,
    )
    from presto.training.isolated_assay_eval import (
        require_parquet_columns,
        validate_headline_disjoint_panel,
    )

    # 1. Tri-state overlap provenance fails closed on unchecked/empty strings
    assert _format_overlap_provenance(None, audited=False) == "unknown_unchecked"
    assert _format_overlap_provenance([], audited=False) == "unknown_unchecked"
    assert _format_overlap_provenance([], audited=True) == "none"
    assert _format_overlap_provenance(["netmhciipan_4_3"], audited=True) == "netmhciipan_4_3"

    c_unchecked = CandidateMeasurement(
        record_id="legacy_1",
        peptide="PKYVKQNTLKLAT",
        mhc_class="II",
        mhc_chain1="G1",
        mhc_chain2="G2",
        mhc_label="HLA-DRB1*01:01",
        endpoint="ic50",
        value=50.0,
        qualifier="=",
        unit="nM",
        assay_method="purified/competitive/radioactivity",
        study_id="pmid:1",
        training_set_overlap="",
    )
    assert c_unchecked.is_external_predictor_disjoint() is False

    c_verified = CandidateMeasurement(
        record_id="v16_1",
        peptide="PKYVKQNTLKLAT",
        mhc_class="II",
        mhc_chain1="G1",
        mhc_chain2="G2",
        mhc_label="HLA-DRB1*01:01",
        endpoint="ic50",
        value=50.0,
        qualifier="=",
        unit="nM",
        assay_method="purified/competitive/radioactivity",
        study_id="pmid:2",
        training_set_overlap="none",
    )
    assert c_verified.is_external_predictor_disjoint() is True

    # 2. Manifest overlap-source verifier fails closed on unfetched/unknown/zero-peptide tools
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "training_set_overlap_sources": {
                    "netmhcpan_4_2": {"status": "loaded", "n_unique_peptides": 456928},
                    "mhcprime": {"status": "not_fetched", "n_unique_peptides": 0},
                    "broken_empty": {"status": "loaded", "n_unique_peptides": 0},
                }
            }
        ),
        encoding="utf-8",
    )
    verified = verify_loaded_overlap_sources(tmp_path, ["netmhcpan_4_2"])
    assert "netmhcpan_4_2" in verified
    with pytest.raises(ValueError, match="mhcprime"):
        verify_loaded_overlap_sources(tmp_path, ["netmhcpan_4_2", "mhcprime"])
    with pytest.raises(ValueError, match="bigmhc_im"):
        verify_loaded_overlap_sources(tmp_path, ["bigmhc_im"])
    with pytest.raises(ValueError, match="broken_empty"):
        verify_loaded_overlap_sources(tmp_path, ["broken_empty"])

    # 3. extract_nonoverlapping_val_observations fails closed when table lacks training_set_overlap
    class _StubPool:
        def __init__(self, tbl: pa.Table) -> None:
            self._row_store = type("S", (), {"_table": tbl})()
            self._indices = None

        def __len__(self) -> int:
            return self._row_store._table.num_rows

    stub_no_ov = _StubPool(pa.table({"peptide": ["GILGFVFTL"]}))
    with pytest.raises(ValueError, match="training_set_overlap"):
        extract_nonoverlapping_val_observations(stub_no_ov, excluded_tool_tags=("netmhcpan_4_2",))

    # 4. Schema guard catches misspelled columns (e.g. value vs value_nm) immediately
    tbl_pf = pa.table({"value_nm": [100.0], "is_external_predictor_disjoint": [True]})
    require_parquet_columns(tbl_pf, ["value_nm", "is_external_predictor_disjoint"])
    with pytest.raises(ValueError, match="missing required column"):
        require_parquet_columns(tbl_pf, ["value", "is_external_predictor_disjoint"])

    # 5. Headline gate strictly enforces >100 samples AND verified external disjointness
    ok_h, _ = validate_headline_disjoint_panel(
        "cls2_radio", n_samples=404, external_disjoint_verified=True
    )
    assert ok_h is True
    bad_n, msg_n = validate_headline_disjoint_panel(
        "hl74", n_samples=74, external_disjoint_verified=True
    )
    assert bad_n is False and ">100" in msg_n
    bad_100, _ = validate_headline_disjoint_panel(
        "exact100", n_samples=100, external_disjoint_verified=True
    )
    assert bad_100 is False
    bad_ov, msg_ov = validate_headline_disjoint_panel(
        "canon_ic50", n_samples=1170, external_disjoint_verified=False
    )
    assert bad_ov is False and "disjoint" in msg_ov

    # 6. ArrowObservationPool & ArrowPoolView expose _row_store._table columns (mhc_ids,
    # training_set_overlap) accurately under arbitrary index slices so disjoint elution suites
    # NEVER silently fall back to Observation.provenance!
    import numpy as np

    from presto.data.arrow_pool import ArrowObservationPool

    tbl_el = pa.table(
        {
            "peptide": ["GILGFVFTL", "NLVPMVATV", "GLCTLVAML"],
            "mhc_ids": [[1], [1], [2]],
            "training_set_overlap": [["netmhcpan_4_2"], [], ["mhcflurry_2_3"]],
        }
    )
    rs = type("RS", (), {"_table": tbl_el})()
    pool = ArrowObservationPool(
        row_store=rs,  # type: ignore[arg-type]
        indices=np.asarray([2, 1], dtype=np.int32),
        columns={"peptide": pa.array(["GLCTLVAML", "NLVPMVATV"])},
        mhc_catalog_objs=None,
        mhc_catalog_dicts=None,
    )
    assert pool.has_column("mhc_ids") is True
    assert pool.has_column("training_set_overlap") is True
    assert pool.column_pylist("mhc_ids") == [[2], [1]]
    assert pool.column_pylist("training_set_overlap") == [["mhcflurry_2_3"], []]
    view = pool.view([1])
    assert view.has_column("mhc_ids") is True
    assert view.column_pylist("mhc_ids") == [[1]]
    assert view.column_pylist("training_set_overlap") == [[]]
