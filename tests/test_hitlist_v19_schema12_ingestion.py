"""Tests for Hitlist v18 (schema=11) & v19 (schema=12) loader ingestion contracts.

Verifies:
  1. Schema-12 ``eligibility_status`` filtering on ``mhc_ms_peptides.parquet`` admits
     ``"admitted"`` rows while excluding ``technical_standard_irt``, ``background_control``,
     ``exceeds_methods_pep_0_1``, ``deferred_noncanonical_replay``, and
     ``source_evidence_not_training_admitted`` (while keeping ``unobserved_in_run`` solely on
     ``reported_lloq`` censored rows).
  2. Schema-11 native ``measurement_relation`` / ``value_lower`` / ``value_upper`` on
     ``pmhc_assays.parquet`` admits reviewed ``interval`` (including ``[0, hi]`` left-open
     concentration bands) and ``ordinal`` rows cleanly into interval-censored Tobit NLL while
     quarantining ``conflict`` rows fail-closed.
  3. ``peptide_microarray_fluorescence`` (Østerbye 2020) routes exact spots to MS-free,
     processing-free ``pmhc_quantity:peptide_microarray`` while quarantining ``unavailable``
     failed-QC sentinels.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from presto.data.hitlist_v2_loader import HitlistV2LoadPolicy, load_hitlist_v2_release
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.train_v8 import train_step_v8

_A2_G1 = (
    "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
)
_A2_G2 = (
    "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQR"
)
_DR1_A = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
_DR1_B = (
    "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGV"
    "GESFTVQRRV"
)


def _write_minimal_v19_release(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    mhc_tbl = pa.table(
        {
            "mhc_id": pa.array([1, 2], type=pa.int32()),
            "canonical_allele": ["HLA-A*02:01", "HLA-DRB1*01:01"],
            "mhc_class": ["I", "II"],
            "species": ["Homo sapiens", "Homo sapiens"],
            "groove1": [_A2_G1, _DR1_A],
            "groove2": [_A2_G2, _DR1_B],
            "stalk1": ["D" * 40, "F" * 40],
            "stalk2": ["E" * 40, "G" * 40],
            "grooves_on_same_chain": [True, False],
        }
    )
    samples_tbl = pa.table(
        {
            "sample_id": pa.array([10, 11, 12], type=pa.int32()),
            "sample_key": ["ms_s1", "ba_s2", "microarray_s3"],
            "study_id": ["pmid:40866359", "pmid:30828331", "pmid:32482711"],
            "dataset_id": [
                "melanoma_2026_astral_shla",
                "iedb_curated_bands",
                "osterbye_2020_class2_microarray",
            ],
            "pmid": pa.array([40866359, 30828331, 32482711], type=pa.int64()),
            "split": ["train", "train", "train"],
            "mhc_ids": [[1], [2], [2]],
            "mhc_class": ["I", "II", "II"],
            "assay_preparation": ["", "purified", "purified"],
            "assay_mechanism": ["", "competitive", "peptide_microarray"],
            "assay_detector": ["", "fluorescence_or_luminescence", "fluorescence_or_luminescence"],
            "ms_acquisition_scheme": ["dia", "", ""],
        }
    )
    mhc_ms_tbl = pa.table(
        {
            "obs_id": ["ms1", "ms2", "ms3", "ms4", "ms5", "ms6"],
            "sample_id": pa.array([10, 10, 10, 10, 10, 10], type=pa.int32()),
            "peptide": [
                "GILGFVFTL",
                "NLVPMVATV",
                "YMLDLQPET",
                "SLLMWITQV",
                "FLPSDFFPSV",
                "KLQCVDLHV",
            ],
            "mhc_ids": [[1], [1], [1], [1], [1], [1]],
            "is_primary_precursor": [True, True, True, True, True, True],
            "detected": [True, True, True, True, True, False],
            "eligibility_status": [
                "admitted",
                "technical_standard_irt",
                "background_control",
                "deferred_noncanonical_replay",
                "exceeds_methods_pep_0_1",
                "unobserved_in_run",
            ],
            "intensity": pa.array(
                [1000.0, 2000.0, 3000.0, 4000.0, 5000.0, None], type=pa.float64()
            ),
            "intensity_unit": ["area", "area", "area", "area", "area", "area"],
            "is_below_lod": [False, False, False, False, False, True],
            "lod_value": pa.array([None, None, None, None, None, 10.0], type=pa.float64()),
            "lod_basis": ["", "", "", "", "", "reported_lloq"],
            "retention_time_min": pa.array([35.0, 40.0, 41.0, 42.0, 43.0, None], type=pa.float64()),
            "ion_mobility_inv_k0": pa.array(
                [0.92, 0.95, 0.96, 0.97, 0.98, None], type=pa.float64()
            ),
        }
    )
    pmhc_tbl = pa.table(
        {
            "obs_id": ["p1", "p2", "p3", "p4", "p5", "m1", "m2", "m3"],
            "sample_id": pa.array([11, 11, 11, 11, 11, 12, 12, 12], type=pa.int32()),
            "peptide": [
                "PKYVKQNTLKLAT",
                "AAYAAAKAAAAAA",
                "GELIGILNAAKVPAD",
                "KPVSKMRMATPLLMQ",
                "VVHFFKNIVTPRTP",
                "PKYVKQNTLKLAT",
                "AAYAAAKAAAAAA",
                "GELIGILNAAKVPAD",
            ],
            "mhc_ids": [[2], [2], [2], [2], [2], [2], [2], [2]],
            "endpoint": [
                "kd_ic50",
                "ic50",
                "kd_ic50",
                "t_half",
                "kd_ic50",
                "peptide_microarray_fluorescence",
                "peptide_microarray_fluorescence",
                "peptide_microarray_fluorescence",
            ],
            "value": pa.array([None, None, None, None, 250.0, 128.0, 4.0, None], type=pa.float64()),
            "qualifier": ["interval", "interval", "ordinal", "conflict", "=", "=", "=", ""],
            "unit": [
                "nM",
                "nM",
                "nM",
                "hours",
                "nM",
                "au_8bit_fluorescence",
                "au_8bit_fluorescence",
                "au_8bit_fluorescence",
            ],
            "is_below_lod": [False, False, False, False, False, False, False, False],
            "lod_value": pa.array([None] * 8, type=pa.float64()),
            "measurement_relation": [
                "interval",
                "interval",
                "ordinal",
                "conflict",
                "exact",
                "exact",
                "exact",
                "unavailable",
            ],
            "value_lower": pa.array(
                [5000.0, 0.0, 1000000.0, 1.0, None, None, None, None], type=pa.float64()
            ),
            "value_upper": pa.array(
                [50000.0, 100.0, None, 2.0, None, None, None, None], type=pa.float64()
            ),
            "lower_inclusive": [False, True, False, True, None, None, None, None],
            "upper_inclusive": [True, True, False, True, None, None, None, None],
            "operator_review_status": [
                "reviewed",
                "reviewed",
                "reviewed",
                "conflict",
                "unreviewed",
                "unreviewed",
                "unreviewed",
                "unreviewed",
            ],
        }
    )
    pq.write_table(mhc_tbl, root / "mhc.parquet")
    pq.write_table(samples_tbl, root / "samples.parquet")
    pq.write_table(mhc_ms_tbl, root / "mhc_ms_peptides.parquet")
    pq.write_table(pmhc_tbl, root / "pmhc_assays.parquet")
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 12,
                "files": {
                    "mhc.parquet": {"rows": 2},
                    "samples.parquet": {"rows": 3},
                    "mhc_ms_peptides.parquet": {"rows": 6},
                    "pmhc_assays.parquet": {"rows": 8},
                },
            }
        ),
        encoding="utf-8",
    )
    return root


def test_hitlist_v19_eligibility_native_intervals_and_microarray_e2e(tmp_path: Path) -> None:
    rel_dir = _write_minimal_v19_release(tmp_path / "v19_fixture")
    exp = load_hitlist_v2_release(
        rel_dir,
        policy=HitlistV2LoadPolicy(splits=("train",), verify_integrity=True),
    )

    # 1. Schema-12 eligibility_status blocks all 4 non-admitted detected MS rows + keeps admitted
    c1_elut = [
        exp.streams["class1_elution_ms"][i] for i in range(len(exp.streams["class1_elution_ms"]))
    ]
    assert [r.peptide for r in c1_elut] == ["GILGFVFTL"]
    rt_rows = [
        exp.streams["ms_retention_time"][i] for i in range(len(exp.streams["ms_retention_time"]))
    ]
    assert [r.peptide for r in rt_rows] == ["GILGFVFTL"]
    im_rows = [
        exp.streams["ms_ion_mobility"][i] for i in range(len(exp.streams["ms_ion_mobility"]))
    ]
    assert [r.peptide for r in im_rows] == ["GILGFVFTL"]
    # Quantitative abundance admits the admitted detected row + the reported_lloq unobserved row
    qms_rows = [
        exp.streams["quantitative_ms_abundance"][i]
        for i in range(len(exp.streams["quantitative_ms_abundance"]))
    ]
    assert {r.peptide for r in qms_rows} == {"GILGFVFTL", "KLQCVDLHV"}
    assert exp.normalization_receipt["eligibility_status_filtered"] == 5

    # 2. Schema-11 native intervals & ordinals admitted, conflict quarantined
    assert exp.normalization_receipt["quarantined_rows"]["operator_conflict"] == 1
    assert exp.normalization_receipt["native_interval_ordinal_admitted"] == 3
    ba2_rows = [
        exp.streams["class2_quantitative_affinity"][i]
        for i in range(len(exp.streams["class2_quantitative_affinity"]))
    ]
    by_pep = {r.peptide: r for r in ba2_rows}
    assert set(by_pep) == {
        "PKYVKQNTLKLAT",
        "AAYAAAKAAAAAA",
        "GELIGILNAAKVPAD",
        "VVHFFKNIVTPRTP",
    }
    # Bounded interval [5000, 50000]
    assert by_pep["PKYVKQNTLKLAT"].provenance["value_low"] == 5000.0
    assert by_pep["PKYVKQNTLKLAT"].provenance["value_high"] == 50000.0
    # Left-open [0, 100] -> value_low omitted, value_high=100, qualifier="<="
    assert "value_low" not in by_pep["AAYAAAKAAAAAA"].provenance
    assert by_pep["AAYAAAKAAAAAA"].provenance["value_high"] == 100.0
    assert by_pep["AAYAAAKAAAAAA"].qualifier == "<="
    # Right-open ordinal >= 1,000,000
    assert by_pep["GELIGILNAAKVPAD"].provenance["value_low"] == 1000000.0
    assert "value_high" not in by_pep["GELIGILNAAKVPAD"].provenance
    assert by_pep["GELIGILNAAKVPAD"].qualifier == ">="

    # 3. peptide_microarray_fluorescence routes exact spots & quarantines unavailable sentinel
    ma_rows = [
        exp.streams["yeast_display_binding"][i]
        for i in range(len(exp.streams["yeast_display_binding"]))
    ]
    assert len(ma_rows) == 2
    assert all(r.endpoint == "pmhc_quantity:peptide_microarray" for r in ma_rows)
    assert all(r.context.delivery == "peptide" for r in ma_rows)
    assert exp.normalization_receipt["quarantined_rows"]["null_value_not_below_lod"] == 1

    # 4. End-to-end training & causal isolation on hydrated v19 rows (microarray -> binding only!)
    torch.manual_seed(5)
    model = PrestoV8(
        PrestoV8Config.from_flat(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            dropout=0.0,
            groove_grid_mode="binding_groove",
            direct_bilinear_rank=8,
            dedicated_ms_encoder=True,
            sequence_pos_encoding="rope",
            pfr_pos_mode="exp_decay_hbond",
        )
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    metrics = train_step_v8(model, opt, ba2_rows + ma_rows, use_bf16=False)
    assert math.isfinite(metrics["loss_total"]) and metrics["loss_total"] > 0.0

    # Microarray-only step must train Stage-1 binding and send ZERO grad to MS or processing!
    model.zero_grad()
    train_step_v8(model, opt, ma_rows, use_bf16=False)
    q0_gn = sum(
        float(p.grad.abs().sum()) for p in model.q0_sliding_head.parameters() if p.grad is not None
    )
    ms_gn = sum(
        float(p.grad.abs().sum()) for p in model.ms_backbone.parameters() if p.grad is not None
    )
    proc_gn = sum(
        float(p.grad.abs().sum()) for p in model.proc_proj.parameters() if p.grad is not None
    )
    assert q0_gn > 0.0
    assert ms_gn == 0.0
    assert proc_gn == 0.0


def test_issue_299_ms_role_eligibility_before_dedup_and_bulk_mapp_guards(tmp_path: Path) -> None:
    """Issue #299: synthetic standards, fold-change summaries, decoys & controls cannot leak.

    Verifies BOTH:
      1. Pre-schema-12 (v18-style, no ``eligibility_status`` column): ``ms_scope=synthetic_library``
         and ``intensity_unit=log2_fold_change`` are excluded from elution presence BEFORE
         deduplication, unverifiable counts are surfaced in ``ms_eligibility_audit``, and an
         identical-sequence rejected row appearing BEFORE an eligible row cannot shadow it.
      2. Schema-12 (v19-style) ``bulk_ms_peptides`` & ``IndirectMSIntensitySampler``:
         ``reverse_decoy_flagged``, ``contaminant_flagged``, ``capture_control_iso/gap``,
         ``deferred_endpoint_recipe``, ``source_evidence_not_training_admitted``, and
         ``mapp_capture_control`` are blocked while admitted MAPP, bulk, and pos/neg synthetic
         MS1 rows pass cleanly.
    """
    from numpy.testing import assert_array_equal

    from presto.data.ms_intensity_pairs import IndirectMSIntensitySampler

    mhc_tbl = pa.table(
        {
            "mhc_id": pa.array([1, 2], type=pa.int32()),
            "canonical_allele": ["HLA-A*02:01", "HLA-DRB1*01:01"],
            "mhc_class": ["I", "II"],
            "species": ["Homo sapiens", "Homo sapiens"],
            "groove1": [_A2_G1, _DR1_A],
            "groove2": [_A2_G2, _DR1_B],
            "stalk1": ["D" * 40, "F" * 40],
            "stalk2": ["E" * 40, "G" * 40],
            "grooves_on_same_chain": [True, False],
        }
    )

    # --- Part A: Pre-schema-12 (v18-style, NO eligibility_status column!) ---
    v18_dir = tmp_path / "v18_issue299"
    v18_dir.mkdir(parents=True, exist_ok=True)
    v18_samples = pa.table(
        {
            "sample_id": pa.array([1, 2, 3], type=pa.int32()),
            "sample_key": ["synth_cal", "diff_s", "real_elut"],
            "study_id": ["st_shared", "st_shared", "st_shared"],
            "dataset_id": ["ds_cal", "ds_diff", "ds_real"],
            "split": ["train", "train", "train"],
            "mhc_ids": [[], [1], [1]],
            "mhc_class": ["", "I", "I"],
            "ms_scope": ["synthetic_library", "mhc_elution", "mhc_elution"],
            "ms_prep_protocol": ["synthetic_library", "acid_elution_ip", "acid_elution_ip"],
        }
    )
    # Row 0 & Row 1 (rejected!) share the EXACT SAME (study_id, mhc_ids, peptide) as Row 3
    # (eligible!) and appear EARLIER — dedup MUST keep eligible Row 3 ("ok_c1")!
    v18_mhc_ms = pa.table(
        {
            "obs_id": ["bad_diff_first", "bad_cal_untyped", "bad_diff_c2", "ok_c1"],
            "sample_id": pa.array([2, 1, 2, 3], type=pa.int32()),
            "peptide": ["GILGFVFTL", "SIINFEKL", "PKYVKQNTLKLAT", "GILGFVFTL"],
            "mhc_ids": [[1], [], [2], [1]],
            "is_primary_precursor": [True, True, True, True],
            "detected": [True, True, True, True],
            "intensity": pa.array([1.5, 5000.0, -0.8, 1200.0], type=pa.float64()),
            "intensity_unit": [
                "log2_fold_change",
                "arbitrary_intensity",
                "log2_fold_change",
                "peak_area",
            ],
            "retention_time_min": pa.array([25.0, 30.0, 35.0, 40.0], type=pa.float64()),
        }
    )
    pq.write_table(mhc_tbl, v18_dir / "mhc.parquet")
    pq.write_table(v18_samples, v18_dir / "samples.parquet")
    pq.write_table(v18_mhc_ms, v18_dir / "mhc_ms_peptides.parquet")
    (v18_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 11,
                "files": {
                    "mhc.parquet": {"rows": 2},
                    "samples.parquet": {"rows": 3},
                    "mhc_ms_peptides.parquet": {"rows": 4},
                },
            }
        ),
        encoding="utf-8",
    )

    exp18 = load_hitlist_v2_release(
        v18_dir, policy=HitlistV2LoadPolicy(splits=("train",), verify_integrity=True)
    )
    assert "untyped_elution_ms" not in exp18.streams  # synthetic_library blocked!
    assert "class2_elution_ms" not in exp18.streams  # log2_fold_change blocked!
    c1_rows = [
        exp18.streams["class1_elution_ms"][i]
        for i in range(len(exp18.streams["class1_elution_ms"]))
    ]
    assert len(c1_rows) == 1
    assert c1_rows[0].peptide == "GILGFVFTL"
    assert (
        c1_rows[0].observation_id == "mhc_ms:ok_c1"
    )  # dedup kept eligible row, NOT earlier rejected!
    qms18 = [
        exp18.streams["quantitative_ms_abundance"][i]
        for i in range(len(exp18.streams["quantitative_ms_abundance"]))
    ]
    assert [r.observation_id for r in qms18] == ["mhc_ms:ok_c1"]
    ms_aud18 = exp18.normalization_receipt["ms_eligibility_audit"]["mhc_ms_peptides"]
    assert ms_aud18["eligibility_column_present"] is False
    assert ms_aud18["unverifiable_rows"] == 4
    assert ms_aud18["synthetic_calibration_excluded"] == 1
    assert ms_aud18["differential_summary_excluded"] == 2

    # --- Part B: Schema-12 (v19-style) mhc_ms + bulk_ms + MAPP + IndirectMSIntensitySampler ---
    v19_dir = tmp_path / "v19_issue299"
    v19_dir.mkdir(parents=True, exist_ok=True)
    v19_samples = pa.table(
        {
            "sample_id": pa.array([10, 20, 30, 40], type=pa.int32()),
            "sample_key": ["elut_s", "mapp_s", "bulk_s", "synth_ms1_s"],
            "study_id": ["st_e", "st_m", "st_b", "st_s"],
            "dataset_id": ["ds_e", "ds_m", "ds_b", "ds_s"],
            "split": ["train", "train", "train", "train"],
            "mhc_ids": [[1], [], [], []],
            "mhc_class": ["I", "", "", ""],
            "ms_scope": ["mhc_elution", "bulk_shotgun", "bulk_shotgun", "synthetic_library"],
            "ms_prep_protocol": [
                "acid_elution_ip",
                "mapp",
                "enzymatic_digest",
                "synthetic_library",
            ],
        }
    )
    # Rejected identical peptide appears BEFORE admitted peptide in mhc_ms
    v19_mhc_ms = pa.table(
        {
            "obs_id": ["rej_kaur", "rej_bg", "ok_elut", "ok_elut_2"],
            "sample_id": pa.array([10, 10, 10, 10], type=pa.int32()),
            "peptide": ["NLVPMVATV", "NLVPMVATV", "NLVPMVATV", "GLCTLVAML"],
            "mhc_ids": [[1], [1], [1], [1]],
            "is_primary_precursor": [True, True, True, True],
            "detected": [True, True, True, True],
            "eligibility_status": [
                "excluded_batch_per_author_legend",
                "background_control",
                "admitted",
                "admitted",
            ],
            "measured_pool": [
                "hla_class_i_elution",
                "background_control",
                "hla_class_i_elution",
                "hla_class_i_elution",
            ],
            "intensity": pa.array([999.0, 888.0, 1500.0, 2500.0], type=pa.float64()),
            "intensity_unit": ["peak_area"] * 4,
        }
    )
    v19_bulk = pa.table(
        {
            "obs_id": [
                "mapp_decoy",
                "mapp_contam",
                "mapp_iso",
                "mapp_gap",
                "mapp_ok",
                "bulk_deferred",
                "bulk_not_admit",
                "bulk_ok",
                "synth_pos_ok",
                "synth_neg_ok",
                "synth_decoy",
            ],
            "sample_id": pa.array([20, 20, 20, 20, 20, 30, 30, 30, 40, 40, 40], type=pa.int32()),
            "peptide": [
                "AAAAAAAAA",
                "CCCCCCCCC",
                "DDDDDDDDD",
                "EEEEEEEEE",
                "GILGFVFTL",
                "FFFFFFFFF",
                "GGGGGGGGG",
                "NLVPMVATV",
                "SIINFEKL",
                "YMLDLQPET",
                "KKKKKKKKK",
            ],
            "is_primary_precursor": [True] * 11,
            "detected": [True, True, True, True, True, True, True, True, True, False, True],
            "eligibility_status": [
                "reverse_decoy_flagged",
                "contaminant_flagged",
                "capture_control_iso",
                "capture_control_gap",
                "admitted",
                "deferred_endpoint_recipe",
                "source_evidence_not_training_admitted",
                "admitted",
                "admitted",
                "admitted",
                "reverse_decoy_flagged",
            ],
            "measured_pool": [
                "proteasome_associated_peptides",
                "proteasome_associated_peptides",
                "mapp_capture_control",
                "mapp_capture_control",
                "proteasome_associated_peptides",
                "matched_bulk_proteomics",
                "native_extracellular_lymph_peptides",
                "bulk_proteomics",
                "processing_assay_synthetic_ms",
                "processing_assay_synthetic_ms",
                "processing_assay_synthetic_ms",
            ],
            "intensity": pa.array([100.0 + i * 50.0 for i in range(11)], type=pa.float64()),
            "intensity_unit": ["arbitrary_intensity"] * 11,
        }
    )
    pq.write_table(mhc_tbl, v19_dir / "mhc.parquet")
    pq.write_table(v19_samples, v19_dir / "samples.parquet")
    pq.write_table(v19_mhc_ms, v19_dir / "mhc_ms_peptides.parquet")
    pq.write_table(v19_bulk, v19_dir / "bulk_ms_peptides.parquet")
    (v19_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 12,
                "files": {
                    "mhc.parquet": {"rows": 2},
                    "samples.parquet": {"rows": 4},
                    "mhc_ms_peptides.parquet": {"rows": 4},
                    "bulk_ms_peptides.parquet": {"rows": 11},
                },
            }
        ),
        encoding="utf-8",
    )

    exp19 = load_hitlist_v2_release(
        v19_dir, policy=HitlistV2LoadPolicy(splits=("train",), verify_integrity=True)
    )
    c1_19 = [
        exp19.streams["class1_elution_ms"][i]
        for i in range(len(exp19.streams["class1_elution_ms"]))
    ]
    assert [r.observation_id for r in c1_19] == ["mhc_ms:ok_elut", "mhc_ms:ok_elut_2"]

    mapp_19 = [
        exp19.streams["mapp_proteasome_ms"][i]
        for i in range(len(exp19.streams["mapp_proteasome_ms"]))
    ]
    assert [r.observation_id for r in mapp_19] == ["bulk_ms:mapp_ok"]

    bulk_19 = [
        exp19.streams["bulk_proteomics_digests"][i]
        for i in range(len(exp19.streams["bulk_proteomics_digests"]))
    ]
    assert [r.observation_id for r in bulk_19] == ["bulk_ms:bulk_ok"]

    ms1_19 = [
        exp19.streams["ms1_detectability"][i]
        for i in range(len(exp19.streams["ms1_detectability"]))
    ]
    assert [(r.observation_id, r.value) for r in ms1_19] == [
        ("bulk_ms:synth_pos_ok", 1.0),
        ("bulk_ms:synth_neg_ok", 0.0),
    ]

    blk_aud = exp19.normalization_receipt["ms_eligibility_audit"]["bulk_ms_peptides"]
    assert blk_aud["eligibility_column_present"] is True
    assert blk_aud["unverifiable_rows"] == 0
    assert blk_aud["non_admitted_excluded"] == 7
    assert blk_aud["control_or_negative_excluded"] == 2

    # IndirectMSIntensitySampler must ALSO exclude all non-admitted rows from both tables!
    sampler = IndirectMSIntensitySampler.from_tables(
        mhc_table=mhc_tbl,
        samples_table=v19_samples,
        mhc_ms_table=v19_mhc_ms,
        bulk_ms_table=v19_bulk,
        policy=HitlistV2LoadPolicy(splits=("train",)),
    )
    assert set(sampler.mhc_index.peptides) == {"NLVPMVATV", "GLCTLVAML"}
    assert len(sampler.mhc_index.peptides) == 2
    assert set(sampler.bulk_index.peptides) == {"GILGFVFTL", "NLVPMVATV", "SIINFEKL"}
    assert len(sampler.bulk_index.peptides) == 3

    # #303 invariance: adding excluded rows must leave admitted IDs, ranks, and eligible pairs
    # completely unchanged compared to a clean-only table!
    v19_mhc_clean = v19_mhc_ms.slice(2, 2)
    v19_bulk_clean = v19_bulk.take(pa.array([4, 7, 8, 9], type=pa.int32()))
    sampler_clean = IndirectMSIntensitySampler.from_tables(
        mhc_table=mhc_tbl,
        samples_table=v19_samples,
        mhc_ms_table=v19_mhc_clean,
        bulk_ms_table=v19_bulk_clean,
        policy=HitlistV2LoadPolicy(splits=("train",)),
    )
    assert sampler.mhc_index.peptides == sampler_clean.mhc_index.peptides
    assert_array_equal(sampler.mhc_index.log10_intensity, sampler_clean.mhc_index.log10_intensity)
    assert_array_equal(sampler.mhc_index.rank_gauss, sampler_clean.mhc_index.rank_gauss)
    assert sampler.bulk_index.peptides == sampler_clean.bulk_index.peptides
    assert_array_equal(sampler.bulk_index.log10_intensity, sampler_clean.bulk_index.log10_intensity)
    assert_array_equal(sampler.bulk_index.rank_gauss, sampler_clean.bulk_index.rank_gauss)
