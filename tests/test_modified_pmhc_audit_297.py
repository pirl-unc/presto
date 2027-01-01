"""Regression tests for #297: modified affinity observation audit & unmodified-only control."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from presto.data.hitlist_v2_loader import (
    HitlistV2LoadPolicy,
    audit_modified_pmhc_observations,
    load_hitlist_v2_release,
)
from presto.data.tensor_batch import collate_observations_to_v8_batch
from presto.models.presto import Presto, PrestoConfig

_G1_I = "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRG"
_G2_I = "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLE"
_G1_II = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
_G2_II = "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYG"


def _write_schema12_modified_fixture(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    tables = {
        "mhc.parquet": pa.table(
            {
                "mhc_id": pa.array([1, 2], type=pa.int64()),
                "allele": pa.array(["HLA-A*02:01", "HLA-DRB1*01:01"]),
                "mhc_class": pa.array(["I", "II"]),
                "species": pa.array(["human", "human"]),
                "groove1": pa.array([_G1_I, _G1_II]),
                "groove2": pa.array([_G2_I, _G2_II]),
            }
        ),
        "samples.parquet": pa.table(
            {
                "sample_id": pa.array([1, 2], type=pa.int64()),
                "split": pa.array(["train", "validation"]),
                "study_id": pa.array(["st_mod_tr", "st_mod_val"]),
                "dataset_id": pa.array(["ds_tr", "ds_val"]),
                "mhc_ids": pa.array([[1], [2]], type=pa.list_(pa.int64())),
                "assay_preparation": pa.array(["purified", "purified"]),
                "assay_mechanism": pa.array(["competitive", "competitive"]),
                "assay_detector": pa.array(["radioactivity", "fluorescence"]),
            }
        ),
        "mhc_ms_peptides.parquet": pa.table(
            {
                "obs_id": pa.array([], type=pa.string()),
                "sample_id": pa.array([], type=pa.int64()),
                "peptide": pa.array([], type=pa.string()),
                "detected": pa.array([], type=pa.bool_()),
                "is_primary_precursor": pa.array([], type=pa.bool_()),
                "eligibility_status": pa.array([], type=pa.string()),
            }
        ),
        "pmhc_assays.parquet": pa.table(
            {
                "obs_id": pa.array(["p1", "p2", "p3", "p4", "p5"]),
                "sample_id": pa.array([1, 1, 1, 2, 2], type=pa.int64()),
                "peptide": pa.array(
                    [
                        "GILGFVFTL",
                        "GILGFVFTL",  # phospho form colliding with unmodified p1 (>100x shift)
                        "NLVPMVATV",  # unmodified control
                        "PKYVKQNTLKLAT",
                        "PKYVKQNTLKLAT",  # citrullinated Class II form colliding with p4
                    ]
                ),
                "peptide_proforma": pa.array(
                    [
                        "GILGFVFTL",
                        "GILGFVFT[Phospho]L",
                        "NLVPMVATV",
                        "PKYVKQNTLKLAT",
                        "PKYVKQNT[Citrullination]LKLAT",
                    ]
                ),
                "mhc_ids": pa.array([[1], [1], [1], [2], [2]], type=pa.list_(pa.int64())),
                "endpoint": pa.array(["ic50", "ic50", "ic50", "ic50", "ic50"]),
                "value": pa.array([10.0, 5000.0, 50.0, 20.0, 2500.0], type=pa.float64()),
                "qualifier": pa.array(["=", "=", "=", "=", "="]),
                "unit": pa.array(["nM", "nM", "nM", "nM", "nM"]),
            }
        ),
    }
    files_meta = {}
    for fname, tbl in tables.items():
        fp = root / fname
        pq.write_table(tbl, fp)
        files_meta[fname] = {
            "n_rows": int(tbl.num_rows),
            "size_bytes": int(fp.stat().st_size),
            "sha256": hashlib.sha256(fp.read_bytes()).hexdigest(),
        }
    (root / "manifest.json").write_text(
        json.dumps({"format": "hitlist-release-v2", "schema_version": 12, "files": files_meta}),
        encoding="utf-8",
    )
    return root


def test_modified_pmhc_audit_reports_collisions_preserves_proforma_and_supports_clean_control(
    tmp_path: Path,
) -> None:
    rel_dir = _write_schema12_modified_fixture(tmp_path / "rel")
    cache_dir = tmp_path / "cache"

    # 1. Default policy (exclude_modified_pmhc_assays=False) preserves historical coverage
    #    while exposing exact collision & discordant-concentration counts in receipt (#297).
    tr_all = load_hitlist_v2_release(
        rel_dir,
        policy=HitlistV2LoadPolicy(
            splits=("train",),
            allow_test_split=False,
            load_contrasts=False,
            load_bulk_ms=False,
            infer_panel_censoring=False,
        ),
        cache_dir=cache_dir,
    )
    assert tr_all.test_accessed is False
    aud_tr = tr_all.normalization_receipt["modified_pmhc_audit"]
    assert aud_tr["total_rows"] == 3
    assert aud_tr["modified_rows"] == 1
    assert aud_tr["excluded_modified_rows"] == 0
    assert aud_tr["modified_by_endpoint"] == {"ic50": 1}
    assert aud_tr["modified_by_class"] == {"I": 1}
    assert aud_tr["colliding_base_keys"] == 1
    assert aud_tr["discordant_collision_keys"] == 1
    assert len(aud_tr["sample_collisions"]) == 1
    assert aud_tr["sample_collisions"][0]["peptide"] == "GILGFVFTL"
    assert aud_tr["sample_collisions"][0]["discordant"] is True

    c1_rows = list(tr_all.streams["class1_quantitative_affinity"])
    assert len(c1_rows) == 3
    by_id = {r.observation_id: r for r in c1_rows}
    assert by_id["pmhc:p2"].provenance["peptide_proforma"] == "GILGFVFT[Phospho]L"
    assert by_id["pmhc:p2"].provenance["has_ptm"] is True
    assert by_id["pmhc:p1"].provenance["has_ptm"] is False

    # 2. Unmodified-only policy (exclude_modified_pmhc_assays=True) cleanly drops modified rows
    #    on BOTH classes and isolates the disk cache key from the default load!
    tr_clean = load_hitlist_v2_release(
        rel_dir,
        policy=HitlistV2LoadPolicy(
            splits=("train",),
            allow_test_split=False,
            load_contrasts=False,
            load_bulk_ms=False,
            infer_panel_censoring=False,
            exclude_modified_pmhc_assays=True,
        ),
        cache_dir=cache_dir,
    )
    assert tr_clean.normalization_receipt["modified_pmhc_audit"]["excluded_modified_rows"] == 1
    assert tr_clean.normalization_receipt["quarantined_rows"]["modified_pmhc_excluded"] == 1
    assert len(tr_clean.streams["class1_quantitative_affinity"]) == 2
    assert all(
        not r.provenance.get("has_ptm") for r in tr_clean.streams["class1_quantitative_affinity"]
    )

    val_clean = load_hitlist_v2_release(
        rel_dir,
        policy=HitlistV2LoadPolicy(
            splits=("validation",),
            allow_test_split=False,
            load_contrasts=False,
            load_bulk_ms=False,
            infer_panel_censoring=False,
            exclude_modified_pmhc_assays=True,
        ),
        cache_dir=cache_dir,
    )
    assert val_clean.normalization_receipt["modified_pmhc_audit"]["modified_by_class"] == {"II": 1}
    assert val_clean.normalization_receipt["modified_pmhc_audit"]["discordant_collision_keys"] == 1
    assert len(val_clean.streams["class2_quantitative_affinity"]) == 1

    # 3. Eager vs collated forward_batch parity is 100% preserved for modified & unmodified rows
    torch.manual_seed(0)
    model = Presto(PrestoConfig.preset("XS")).eval()
    with torch.no_grad():
        eager = model.forward_batch(c1_rows, compute_receptors=False)
        coll = collate_observations_to_v8_batch(c1_rows, model, compute_receptors=False)
        batched = model.forward_batch(c1_rows, compute_receptors=False, collated=coll)
    assert torch.allclose(eager["primary_mu"], batched["primary_mu"], atol=1e-5)


def test_audit_modified_pmhc_handles_missing_proforma_and_opposing_binary() -> None:
    tbl_plain = pa.table({"peptide": ["GILGFVFTL"], "value": [10.0]})
    out_t, aud = audit_modified_pmhc_observations(tbl_plain)
    assert "has_ptm" in out_t.schema.names
    assert aud["modified_rows"] == 0

    tbl_bin = pa.table(
        {
            "peptide": ["GILGFVFTL", "GILGFVFTL"],
            "peptide_proforma": ["GILGFVFTL", "GILGFVFT[Phospho]L"],
            "mhc_ids": [[1], [1]],
            "endpoint": ["qualitative_binding", "qualitative_binding"],
            "value": [1.0, 0.0],
            "qualifier": ["=", "="],
        }
    )
    _, aud_b = audit_modified_pmhc_observations(tbl_bin)
    assert aud_b["colliding_base_keys"] == 1
    assert aud_b["discordant_collision_keys"] == 1
    assert aud_b["sample_collisions"][0]["reason"] == "opposing_binary_calls"
