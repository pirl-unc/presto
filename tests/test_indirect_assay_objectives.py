"""Tests for #278 generalized indirect objectives (processing, yeast display, NK receptors)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from presto.data.hitlist_v2_loader import HitlistV2LoadPolicy
from presto.data.indirect_assay_pairs import (
    IndirectAssaySampler,
    default_deadband_for_unit,
    is_rank_only_assay_unit,
    transform_assay_value,
)
from presto.data.modular import Context, MHCInput, Observation
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.indirect_assay_objectives import (
    IndirectAssayObjectivesConfig,
    compute_v8_indirect_assay_loss,
)
from presto.training.train_v8 import train_step_v8


def _make_synthetic_v2_non_elution_release(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    g1_a = (
        "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
    )
    g2_a = (
        "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLEN"
        "GKETLQR"
    )
    g1_e = (
        "GSHSLKYFHTSVSRPGRGEPRFISVGYVDDTQFVRFDNDAASPRMVPRAPWMEQEGSEYWDRETRSARDTAQIFRVNLRTLRGYYNQSEA"
    )
    g1_dr1 = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
    g2_dr1 = (
        "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESF"
        "TVQRRV"
    )
    g2_dr4 = (
        "GDTRPRFLEQVKHECHFFNGTERVRFLDRYFYHQEEYVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQKRAAVDTYCRHNYGVGESF"
        "TVQRRV"
    )
    pq.write_table(
        pa.table(
            {
                "mhc_id": pa.array([1, 2, 3, 4], type=pa.int32()),
                "canonical_allele": [
                    "HLA-A*02:01",
                    "HLA-DRB1*01:01",
                    "HLA-DRB1*04:01",
                    "HLA-E*01:01",
                ],
                "mhc_class": ["I", "II", "II", "I"],
                "gene": ["A", "DRB1", "DRB1", "E"],
                "species": ["Homo sapiens"] * 4,
                "species_category": ["human"] * 4,
                "is_mutant": [False] * 4,
                "groove1": [g1_a, g1_dr1, g1_dr1, g1_e],
                "groove2": [g2_a, g2_dr1, g2_dr4, g2_a],
                "stalk1": [""] * 4,
                "stalk2": [""] * 4,
                "binding_groove": [""] * 4,
                "groove_surface": [""] * 4,
            }
        ),
        root / "mhc.parquet",
    )

    # Samples:
    # 10: c20S proteasome (peak_area)
    # 11: i20S proteasome (peak_area, same study -> cross-enzyme 2x2 double-diff!)
    # 12: ERAP1 (lfq_intensity)
    # 13: ERAP2 (lfq_intensity, same study -> cross-enzyme 2x2 double-diff!)
    # 20: Yeast DRB1*01:01 (log2_enrichment)
    # 21: Yeast DRB1*04:01 (log2_enrichment, same study -> cross-allele 2x2 double-diff!)
    # 22: Yeast DRB1*01:01 (selection_round)
    # 30: NK NKG2A/CD94 on HLA-E (ngs_read_count)
    # 31: NK NKG2C/CD94 on HLA-E (ngs_read_count, same study -> NKG2A vs NKG2C 2x2 double-diff!)
    # 99: sealed test sample (MUST be excluded on train!)
    sids = [10, 11, 12, 13, 20, 21, 22, 30, 31, 99]
    pq.write_table(
        pa.table(
            {
                "sample_id": pa.array(sids, type=pa.int32()),
                "sample_key": [f"s{i}" for i in sids],
                "study_id": [
                    "st_prot",
                    "st_prot",
                    "st_erap",
                    "st_erap",
                    "st_yeast_l2",
                    "st_yeast_l2",
                    "st_yeast_rnd",
                    "st_nk",
                    "st_nk",
                    "st_test",
                ],
                "dataset_id": [f"ds_{i}" for i in sids],
                "pmid": pa.array([1000 + i for i in sids], type=pa.int64()),
                "reference_year": pa.array([2023] * len(sids), type=pa.int32()),
                "split": ["train"] * 9 + ["test"],
                "mhc_ids": pa.array(
                    [[], [], [], [], [2], [3], [2], [4], [4], [2]],
                    type=pa.list_(pa.int32()),
                ),
                "mhc_class": ["", "", "", "", "II", "II", "II", "I", "I", "II"],
                "active_machinery": [
                    "PSMB5;PSMB6;PSMB7",
                    "PSMB8;PSMB9;PSMB10",
                    "ERAP1",
                    "ERAP2",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                ],
                "digestion_enzyme": [""] * len(sids),
                "processing_pathway": [
                    "proteasome",
                    "proteasome",
                    "erap",
                    "erap",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                ],
                "ms_acquisition_scheme": ["dda"] * len(sids),
                "ms_analyzer_family": ["orbitrap"] * len(sids),
                "ms_alkylation_state": ["unalkylated"] * len(sids),
            }
        ),
        root / "samples.parquet",
    )

    peps5 = ["GILGFVFTL", "NLVPMVATV", "SIINFEKL", "YLQPRTFLL", "FLPSDFFPSV"]
    pq.write_table(
        pa.table(
            {
                "peptide": peps5,
                "protein_id": pa.array([501, 501, 501, 502, 502], type=pa.int32()),
                "n_flank": ["AAA"] * 5,
                "c_flank": ["GGG"] * 5,
                "n_terminus": [False] * 5,
                "c_terminus": [False] * 5,
                "is_primary": [True] * 5,
            }
        ),
        root / "peptide_mappings.parquet",
    )

    # Empty mhc_ms_peptides (required file marker for v2 dir)
    pq.write_table(
        pa.table(
            {
                "obs_id": pa.array([], type=pa.int64()),
                "sample_id": pa.array([], type=pa.int32()),
                "peptide": pa.array([], type=pa.string()),
                "mhc_ids": pa.array([], type=pa.list_(pa.int32())),
                "intensity": pa.array([], type=pa.float64()),
            }
        ),
        root / "mhc_ms_peptides.parquet",
    )

    # 1. processing_assays: 5 peps each in c20S (10), i20S (11), ERAP1 (12), ERAP2 (13)
    proc_rows = []
    oid = 1
    for sid, ep, unit, vals in (
        (10, "proteasome_cleavage", "peak_area", [1e8, 2e7, 5e6, 1e6, 2e5]),
        (11, "proteasome_cleavage", "peak_area", [2e6, 5e7, 1e7, 8e6, 1e5]),
        (12, "erap_endpoint_fraction", "lfq_intensity", [5e7, 8e6, 2e6, 4e5, 9e4]),
        (13, "erap_endpoint_fraction", "lfq_intensity", [4e6, 3e7, 9e6, 6e5, 8e4]),
    ):
        for p, v, sub_id in zip(peps5, vals, [501, 501, 501, 502, 502], strict=True):
            proc_rows.append(
                {
                    "obs_id": oid,
                    "sample_id": sid,
                    "peptide": p,
                    "substrate_protein_id": sub_id,
                    "endpoint": ep,
                    "value": float(v),
                    "unit": unit,
                }
            )
            oid += 1
    pq.write_table(pa.Table.from_pylist(proc_rows), root / "processing_assays.parquet")

    # 2. pmhc_assays: yeast display log2_enrichment (20, 21), selection_round (22), sealed test (99)
    yd_peps = ["PKYVKQNTLKLAT", "AAYVKQNTLKLAT", "GGYVKQNTLKLAT", "DDYVKQNTLKLAT", "KKYVKQNTLKLAT"]
    pmhc_rows = []
    oid = 100
    for sid, unit, vals in (
        (20, "log2_enrichment", [4.2, 1.5, -0.5, -3.1, 2.8]),
        (21, "log2_enrichment", [-1.2, 3.8, 0.2, 2.4, -2.5]),
        (22, "selection_round", [5.0, 5.0, 4.0, 4.0, 5.0]),
        (99, "log2_enrichment", [5.0, 4.0, 3.0, 2.0, 1.0]),
    ):
        for p, v in zip(yd_peps, vals, strict=True):
            pmhc_rows.append(
                {
                    "obs_id": oid,
                    "sample_id": sid,
                    "peptide": p,
                    "mhc_ids": [],  # falls back to samples.mhc_ids just like Hitlist v15!
                    "endpoint": "yeast_display_mhc_binding",
                    "value": float(v),
                    "unit": unit,
                }
            )
            oid += 1
    pq.write_table(pa.Table.from_pylist(pmhc_rows), root / "pmhc_assays.parquet")

    # 3. receptor_assays.parquet: NKG2A (30) vs NKG2C (31) sharing 5 HLA-E peptides
    nk_peps = ["VMAPRTLFL", "VMAPRTLVL", "VMAPRTLLL", "VMAPRTVLL", "VMAPRTLIL"]
    rec_rows = []
    oid = 200
    for sid, rf, vals in (
        (30, "nkg2a_cd94", [1e5, 2e4, 3e3, 4e2, 50.0]),
        (31, "nkg2c_cd94", [5e2, 8e4, 1e4, 2e3, 1e5]),
    ):
        for p, v in zip(nk_peps, vals, strict=True):
            rec_rows.append(
                {
                    "obs_id": oid,
                    "sample_id": sid,
                    "peptide": p,
                    "mhc_ids": [],  # falls back to samples.mhc_ids (HLA-E)
                    "receptor_family": rf,
                    "endpoint": "nkg2_cd94_binding",
                    "value": float(v),
                    "unit": "ngs_read_count",
                }
            )
            oid += 1
    pq.write_table(pa.Table.from_pylist(rec_rows), root / "receptor_assays.parquet")
    (root / "manifest.json").write_text(json.dumps({"schema_version": 3}), encoding="utf-8")
    return root


def test_value_transforms_and_unit_policies() -> None:
    assert transform_assay_value(1000.0, "peak_area") == pytest.approx(3.0)
    assert transform_assay_value(0.0, "peak_area") is None
    assert transform_assay_value(-2.0, "log2_enrichment") == pytest.approx(-2.0 * math.log10(2.0))
    assert transform_assay_value(5.0, "selection_round") == pytest.approx(5.0)
    assert is_rank_only_assay_unit("psm_count") is True
    assert is_rank_only_assay_unit("read_count") is True
    assert is_rank_only_assay_unit("selection_round") is True
    assert is_rank_only_assay_unit("ngs_read_count") is True
    assert is_rank_only_assay_unit("peak_area") is False
    assert is_rank_only_assay_unit("log2_enrichment") is False
    assert default_deadband_for_unit("selection_round") == pytest.approx(0.50)
    assert default_deadband_for_unit("peak_area") == pytest.approx(0.30)


def test_indirect_assay_sampler_and_presto_v8_end_to_end(tmp_path: Path) -> None:
    rel_dir = _make_synthetic_v2_non_elution_release(tmp_path / "v2_non_elut")

    # Strict #244 test_accessed=False guard
    with pytest.raises(PermissionError, match="test_accessed=False"):
        IndirectAssaySampler.from_hitlist_v2_release(
            rel_dir, policy=HitlistV2LoadPolicy(splits=("test",))
        )

    sampler = IndirectAssaySampler.from_hitlist_v2_release(
        rel_dir, policy=HitlistV2LoadPolicy(splits=("train",))
    )
    summ = sampler.summary()
    assert summ["processing_rows"] == 20
    assert summ["processing_same_substrate_groups"] == 8  # 4 samples x 2 substrates (501, 502)
    assert summ["processing_double_diff_arm_pairs"] == 2  # c20S vs i20S, ERAP1 vs ERAP2
    assert summ["yeast_rows"] == 15  # test sample 99 strictly excluded!
    assert summ["yeast_double_diff_arm_pairs"] == 1  # DRB1*01:01 vs DRB1*04:01
    assert summ["nk_rows"] == 10
    assert summ["nk_double_diff_arm_pairs"] == 1  # NKG2A vs NKG2C

    rng = random.Random(13)
    bundle = sampler.sample_bundle(
        rng,
        n_groups_per_family=2,
        n_processing_same_substrate=4,
        n_pairs_per_family=4,
        n_quads_per_family=2,
    )
    assert not bundle.is_empty
    assert len(bundle.processing_same_substrate_pairs) == 4
    assert len(bundle.processing_double_diff_quads) == 2
    assert len(bundle.yeast_double_diff_quads) == 2
    assert len(bundle.nk_double_diff_quads) == 2

    # 1. Verify processing 2x2 double-diff uses pure q1_mu (ZERO gradient into ms_backbone!)
    torch.manual_seed(11)
    model = PrestoV8(PrestoV8Config(d_model=32, n_layers=1, n_heads=4, d_ff=64))
    pdd_cfg = IndirectAssayObjectivesConfig(processing_double_diff_weight=0.5)
    l_pdd, m_pdd = compute_v8_indirect_assay_loss(model, bundle, pdd_cfg)
    assert l_pdd is not None and torch.isfinite(l_pdd)
    assert "loss_proc_double_diff" in m_pdd
    model.zero_grad(set_to_none=True)
    l_pdd.backward()
    ms_grads = [
        p.grad.abs().sum().item()
        for n, p in model.named_parameters()
        if "ms_backbone" in n and p.grad is not None
    ]
    assert sum(ms_grads) == 0.0

    # 2. Verify ALL 3 families enabled together inside train_step_v8
    all_cfg = IndirectAssayObjectivesConfig(
        processing_same_substrate_weight=0.10,
        processing_rank_weight=0.10,
        processing_rank_gauss_weight=0.10,
        processing_double_diff_weight=0.10,
        yeast_offset_weight=0.10,
        yeast_rank_weight=0.10,
        yeast_rank_gauss_weight=0.10,
        yeast_double_diff_weight=0.10,
        nk_rank_weight=0.10,
        nk_rank_gauss_weight=0.10,
        nk_double_diff_weight=0.10,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    mhc_obj = MHCInput(
        mhc_class="I",
        groove1="GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA",
        groove2="GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQR",
    )
    base_obs = [
        Observation(
            observation_id="o1",
            source="unit",
            endpoint="elution_observation",
            peptide="GILGFVFTL",
            mhc=(mhc_obj,),
            context=Context(delivery="endogenous"),
            value=1.0,
            unit="binary",
        ),
        Observation(
            observation_id="o2",
            source="unit",
            endpoint="elution_observation",
            peptide="NLVPMVATV",
            mhc=(mhc_obj,),
            context=Context(delivery="endogenous"),
            value=0.0,
            unit="binary",
        ),
    ]
    met = train_step_v8(
        model,
        opt,
        base_obs,
        indirect_assay_batch=bundle,
        indirect_assay_config=all_cfg,
    )
    for k in (
        "loss_proc_same_substrate",
        "loss_proc_within_sample_rank",
        "loss_proc_rank_gauss",
        "loss_proc_double_diff",
        "loss_yeast_offset",
        "loss_yeast_within_sample_rank",
        "loss_yeast_rank_gauss",
        "loss_yeast_double_diff",
        "loss_nk_within_sample_rank",
        "loss_nk_rank_gauss",
        "loss_nk_double_diff",
        "loss_indirect_assay_total",
    ):
        assert k in met and math.isfinite(met[k]), f"Missing or non-finite metric {k}: {met}"


def test_runner_wave11_elif_not_detached_from_hitlist_4table() -> None:
    """Guard against attaching `elif use_wave11_shards:` to an indirect-sampler `if`."""
    import ast

    src = (Path(__file__).resolve().parents[1] / "scripts" / "runplz_presto_v6.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(src)
    matched = False
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.If)
            and len(node.orelse) == 1
            and isinstance(node.orelse[0], ast.If)
        ):
            elif_test = node.orelse[0].test
            if isinstance(elif_test, ast.Name) and elif_test.id == "use_wave11_shards":
                test_src = ast.unparse(node.test)
                assert "use_hitlist_4table" in test_src, (
                    f"elif use_wave11_shards is attached to `{test_src}` "
                    "instead of `use_hitlist_4table`!"
                )
                matched = True
    assert matched, "Expected `if use_hitlist_4table ... elif use_wave11_shards:` in runner"
