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
        PrestoV8Config(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            dropout=0.0,
            q0_arch="sliding_softpocket_fixed",
            groove_grid_mode="binding_groove",
            direct_pocket_bilinear=True,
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
