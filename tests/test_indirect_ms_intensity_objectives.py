"""Tests for #243 indirect MS intensity learning objectives, sampler & 4-metric suite."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from presto.data.hitlist_v2_loader import HitlistV2LoadPolicy
from presto.data.modular import Context, MHCInput, Observation
from presto.data.ms_intensity_pairs import (
    IndirectMSIntensitySampler,
    compute_within_sample_rank_gauss,
)
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.indirect_ms_intensity import (
    IndirectMSIntensityConfig,
    asymmetric_lod_margin_loss,
    closed_form_sample_offset_tobit_loss,
    compute_v8_indirect_ms_intensity_loss,
    deadbanded_pairwise_rank_loss,
    double_difference_loss,
    evaluate_indirect_ms_intensity_suite,
    pairwise_huber_log_ratio_loss,
    unit_compression_slope,
    within_sample_rank_gauss_loss,
)
from presto.training.train_v8 import train_step_v8


def _make_synthetic_v2_ms_release(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    g1 = (
        "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
    )
    g2 = (
        "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLEN"
        "GKETLQR"
    )
    pq.write_table(
        pa.table(
            {
                "mhc_id": pa.array([1], type=pa.int32()),
                "canonical_allele": ["HLA-A*02:01"],
                "mhc_class": ["I"],
                "gene": ["A"],
                "species": ["Homo sapiens"],
                "species_category": ["human"],
                "is_mutant": [False],
                "groove1": [g1],
                "groove2": [g2],
                "stalk1": [""],
                "stalk2": [""],
                "binding_groove": [""],
                "groove_surface": [""],
            }
        ),
        root / "mhc.parquet",
    )
    # 4 samples: 10 (MHC arm A, DDA), 11 (MHC arm B, DDA), 12 (bulk shotgun), 13 (sealed test!)
    pq.write_table(
        pa.table(
            {
                "sample_id": pa.array([10, 11, 12, 13], type=pa.int32()),
                "sample_key": ["s10", "s11", "s12", "s13"],
                "study_id": ["study_ab", "study_ab", "study_bulk", "study_test"],
                "dataset_id": ["ds_ab", "ds_ab", "ds_bulk", "ds_test"],
                "pmid": pa.array([1001, 1001, 1002, 1003], type=pa.int64()),
                "reference_year": pa.array([2023, 2023, 2023, 2023], type=pa.int32()),
                "split": ["train", "train", "train", "test"],
                "mhc_ids": pa.array([[1], [1], [], [1]], type=pa.list_(pa.int32())),
                "mhc_class": ["I", "I", "", "I"],
                "ms_acquisition_scheme": ["dda", "dda", "dda", "dda"],
                "ms_analyzer_family": ["orbitrap", "orbitrap", "orbitrap", "orbitrap"],
                "ms_alkylation_state": ["unalkylated"] * 4,
                "perturbation_mode": ["knockout", "none", "none", "none"],
                "perturbation_target": ["ERAP1", "", "", ""],
            }
        ),
        root / "samples.parquet",
    )
    # Primary peptide -> protein mappings: 2 peptides on 101, 2 on 102, 2 bulk on 201
    pq.write_table(
        pa.table(
            {
                "peptide": [
                    "GILGFVFTL",
                    "NLVPMVATV",
                    "SIINFEKL",
                    "YLQPRTFLL",
                    "FLPSDFFPSV",
                    "LLDFVRFMGV",
                    "KVAEVAAAK",
                    "GAAEVAAAR",
                ],
                "protein_id": pa.array([101, 101, 102, 102, 101, 102, 201, 201], type=pa.int32()),
                "n_flank": ["AAA"] * 8,
                "c_flank": ["GGG"] * 8,
                "n_terminus": [False] * 8,
                "c_terminus": [False] * 8,
                "is_primary": [True] * 8,
            }
        ),
        root / "peptide_mappings.parquet",
    )
    # MHC MS table:
    # - Sample 10 (arm A): 5 detected + 1 reported_lloq + 1 empirical_run_min + 1 log2_fold_change
    # - Sample 11 (arm B): 4 detected overlapping Sample 10 (enables 2x2 double-differences!)
    # - Sample 13 (test): 1 detected (MUST be excluded when split="train")
    pq.write_table(
        pa.table(
            {
                "obs_id": pa.array(list(range(1, 14)), type=pa.int64()),
                "sample_id": pa.array(
                    [10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 13], type=pa.int32()
                ),
                "peptide": [
                    "GILGFVFTL",
                    "NLVPMVATV",
                    "SIINFEKL",
                    "YLQPRTFLL",
                    "FLPSDFFPSV",
                    "LLDFVRFMGV",
                    "GLCTLVAML",
                    "ELAGIGILTV",
                    "GILGFVFTL",
                    "NLVPMVATV",
                    "SIINFEKL",
                    "YLQPRTFLL",
                    "TESTPEPTD",
                ],
                "mhc_ids": pa.array([[1]] * 13, type=pa.list_(pa.int32())),
                "is_primary_precursor": [True] * 13,
                "detected": [
                    True,
                    True,
                    True,
                    True,
                    True,
                    False,
                    False,
                    True,
                    True,
                    True,
                    True,
                    True,
                    True,
                ],
                "is_predicted_restriction": [False] * 13,
                "is_potential_contaminant": [False] * 13,
                "intensity": pa.array(
                    [
                        1e7,
                        1e5,
                        5e6,
                        2e4,
                        8e5,
                        0.0,
                        0.0,
                        2.5,
                        2e6,
                        5e5,
                        5e6,
                        1e5,
                        9e6,
                    ],
                    type=pa.float64(),
                ),
                "intensity_unit": [
                    "peak_area",
                    "peak_area",
                    "peak_area",
                    "peak_area",
                    "peak_area",
                    "peak_area",
                    "peak_area",
                    "log2_fold_change",  # excluded!
                    "peak_area",
                    "peak_area",
                    "peak_area",
                    "peak_area",
                    "peak_area",
                ],
                "lod_value": pa.array(
                    [None, None, None, None, None, 1e3, 2e3, None, None, None, None, None, None],
                    type=pa.float64(),
                ),
                "lod_basis": [
                    "empirical_run_min",
                    "empirical_run_min",
                    "empirical_run_min",
                    "empirical_run_min",
                    "empirical_run_min",
                    "reported_lloq",
                    "empirical_run_min",
                    "",
                    "empirical_run_min",
                    "empirical_run_min",
                    "empirical_run_min",
                    "empirical_run_min",
                    "empirical_run_min",
                ],
                "precursor_charge": pa.array([2] * 13, type=pa.int32()),
            }
        ),
        root / "mhc_ms_peptides.parquet",
    )
    # Bulk MS table: 2 detected peptides on same protein 201 in sample 12
    pq.write_table(
        pa.table(
            {
                "obs_id": pa.array([101, 102], type=pa.int64()),
                "sample_id": pa.array([12, 12], type=pa.int32()),
                "peptide": ["KVAEVAAAK", "GAAEVAAAR"],
                "mhc_ids": pa.array([[], []], type=pa.list_(pa.int32())),
                "is_primary_precursor": [True, True],
                "detected": [True, True],
                "is_predicted_restriction": [False, False],
                "is_potential_contaminant": [False, False],
                "intensity": pa.array([4e7, 2e6], type=pa.float64()),
                "intensity_unit": ["arbitrary_intensity", "arbitrary_intensity"],
                "lod_value": pa.array([None, None], type=pa.float64()),
                "lod_basis": ["empirical_run_min", "empirical_run_min"],
                "precursor_charge": pa.array([2, 2], type=pa.int32()),
            }
        ),
        root / "bulk_ms_peptides.parquet",
    )
    # Contrasts table linking sample 10 <-> sample 11
    pq.write_table(
        pa.table(
            {
                "contrast_id": ["c1"],
                "contrast_type": ["apc_perturbation"],
                "sample_id_a": pa.array([10], type=pa.int32()),
                "sample_id_b": pa.array([11], type=pa.int32()),
                "peptide": ["GILGFVFTL"],
                "delta_value": pa.array([2.32], type=pa.float32()),
                "delta_unit": ["log2_fold_change"],
            }
        ),
        root / "contrasts.parquet",
    )
    (root / "manifest.json").write_text(json.dumps({"schema_version": 3}), encoding="utf-8")
    return root


# ---------------------------------------------------------------------------
# Exact Mathematical Nuisance-Cancellation & Invariance Tests
# ---------------------------------------------------------------------------


def test_obj1_closed_form_offset_and_tobit_invariant_to_arbitrary_run_gain() -> None:
    pred_det = torch.tensor([1.2, 0.4, -0.5, 2.0], requires_grad=True)
    tgt_det = torch.tensor([6.5, 5.1, 4.3, 7.2])
    pred_ll = torch.tensor([-0.2, 0.8], requires_grad=True)
    tgt_ll = torch.tensor([3.8, 3.8])

    loss1, b1 = closed_form_sample_offset_tobit_loss(
        pred_det, tgt_det, pred_lloq=pred_ll, target_lloq_bound=tgt_ll, unit_slope=1.0
    )
    assert loss1 is not None and torch.isfinite(loss1)

    # Shift ENTIRE run (detected + LLOQ bound) by arbitrary run gain +5.7 log10!
    gain_shift = 5.7
    loss2, b2 = closed_form_sample_offset_tobit_loss(
        pred_det,
        tgt_det + gain_shift,
        pred_lloq=pred_ll,
        target_lloq_bound=tgt_ll + gain_shift,
        unit_slope=1.0,
    )
    assert loss2 is not None
    assert float(b2 - b1) == pytest.approx(gain_shift, abs=1e-5)
    assert float(loss2.detach()) == pytest.approx(float(loss1.detach()), abs=1e-6)

    # Rank-only unit (psm_count) cleanly returns None for continuous offset loss
    l_none, _ = closed_form_sample_offset_tobit_loss(pred_det, tgt_det, rank_only=True)
    assert l_none is None

    # Unit compression slopes anchor linear MS1 at 1.0 and compress TMT
    assert float(unit_compression_slope("peak_area")) == pytest.approx(1.0)
    assert float(unit_compression_slope("tmt_reporter_intensity", tmt_slope=0.65)) == pytest.approx(
        0.65
    )


def test_obj3_deadbanded_rank_and_monotone_invariance() -> None:
    p_i = torch.tensor([2.0, 0.1, 1.0], requires_grad=True)
    p_j = torch.tensor([0.5, 0.2, -0.4], requires_grad=True)
    # Pair 1 has |dy| = 0.15 <= deadband=0.30 -> ignored!
    dy = torch.tensor([1.0, 0.15, -0.8])
    l1 = deadbanded_pairwise_rank_loss(p_i, p_j, dy, deadband=0.30, temperature=2.0)
    assert l1 is not None
    # Strictly monotone rescaling of large diffs preserves exact rank loss
    dy_scaled = torch.tensor([4.5, 0.05, -2.9])
    l2 = deadbanded_pairwise_rank_loss(p_i, p_j, dy_scaled, deadband=0.30, temperature=2.0)
    assert l2 is not None
    assert float(l2.detach()) == pytest.approx(float(l1.detach()), abs=1e-6)

    # All pairs inside deadband -> returns None
    assert (
        deadbanded_pairwise_rank_loss(p_i, p_j, torch.tensor([0.1, -0.2, 0.0]), deadband=0.3)
        is None
    )

    # Huber log-ratio respects active_mask (excluding psm_count)
    l_hb = pairwise_huber_log_ratio_loss(
        p_i,
        p_j,
        dy,
        unit_slopes=torch.tensor([1.0, 0.7, 1.0]),
        active_mask=torch.tensor([True, False, True]),
    )
    assert l_hb is not None and torch.isfinite(l_hb)


def test_obj4_rank_gauss_monotone_invariance_and_ties() -> None:
    sids = np.array([1, 1, 1, 1, 1, 2, 2, 2])  # group 2 has < 5 rows -> NaN
    vals = np.array([10.0, 100.0, 100.0, 1000.0, 1e5, 5.0, 50.0, 500.0])
    rg1 = compute_within_sample_rank_gauss(sids, vals, min_group_size=5)
    # Monotone nonlinear distortion I -> 3.5 * I^2.2 gives IDENTICAL Rank-Gauss scores!
    rg2 = compute_within_sample_rank_gauss(sids, 3.5 * (vals**2.2), min_group_size=5)
    np.testing.assert_allclose(rg1[:5], rg2[:5], atol=1e-6)
    # Tied middle values get exact equal rank (0.0 for symmetric 5-element tie at ranks 2 & 3)
    assert rg1[1] == pytest.approx(rg1[2], abs=1e-6)
    assert rg1[0] < rg1[1] < rg1[3] < rg1[4]
    assert np.all(np.isnan(rg1[5:]))

    # Loss invariant to affine shift+scale of predictions
    p = torch.tensor([-1.5, -0.2, 0.0, 0.8, 1.9], requires_grad=True)
    rg_t = torch.tensor(rg1[:5])
    l_a = within_sample_rank_gauss_loss(p, rg_t)
    l_b = within_sample_rank_gauss_loss(3.2 * p + 7.1, rg_t)
    assert l_a is not None and l_b is not None
    assert float(l_a.detach()) == pytest.approx(float(l_b.detach()), abs=1e-5)


def test_obj5_double_difference_cancels_both_flyability_and_arm_gains() -> None:
    # True latent biological abundance f(pep, arm)
    f_ia, f_ib = torch.tensor([2.5, 1.0]), torch.tensor([1.2, 1.8])
    f_ja, f_jb = torch.tensor([0.7, 0.4]), torch.tensor([0.9, 0.3])
    # Arbitrary peptide flyabilities g_i, g_j AND arbitrary arm run gains b_a, b_b
    g_i, g_j = torch.tensor([3.1, -2.4]), torch.tensor([-1.7, 4.2])
    b_a, b_b = torch.tensor([5.0, 6.2]), torch.tensor([3.3, 4.1])

    tgt_dd = ((f_ia + g_i + b_a) - (f_ib + g_i + b_b)) - ((f_ja + g_j + b_a) - (f_jb + g_j + b_b))
    tgt_dd_pure = (f_ia - f_ib) - (f_ja - f_jb)
    torch.testing.assert_close(tgt_dd, tgt_dd_pure, atol=1e-5, rtol=0.0)

    # Prediction also strictly invariant to arbitrary g_i, g_j, b_a, b_b!
    l_pure = double_difference_loss(f_ia, f_ib, f_ja, f_jb, tgt_dd_pure)
    l_nuis = double_difference_loss(
        f_ia + g_i + b_a,
        f_ib + g_i + b_b,
        f_ja + g_j + b_a,
        f_jb + g_j + b_b,
        tgt_dd,
    )
    assert l_pure is not None and l_nuis is not None
    assert float(l_pure) == pytest.approx(0.0, abs=1e-6)
    assert float(l_nuis) == pytest.approx(0.0, abs=1e-6)


def test_obj5_asymmetric_lod_margin_respects_basis_weights() -> None:
    p_det = torch.tensor([1.0, 1.0], requires_grad=True)
    p_lod = torch.tensor([0.8, 0.8], requires_grad=True)  # diff=0.2 < margin=2.0 -> violated!
    margins = torch.tensor([2.0, 2.0])
    # Zero weight on all items -> returns None
    assert asymmetric_lod_margin_loss(p_det, p_lod, margins, torch.tensor([0.0, 0.0])) is None
    # Positive weight yields positive loss & correct gradient direction (push det up, lod down)
    loss = asymmetric_lod_margin_loss(p_det, p_lod, margins, torch.tensor([1.0, 0.15]))
    assert loss is not None and float(loss.detach()) > 1.0
    loss.backward()
    assert p_det.grad is not None and bool((p_det.grad < 0).all())
    assert p_lod.grad is not None and bool((p_lod.grad > 0).all())


# ---------------------------------------------------------------------------
# End-to-End Sampler + PrestoV8 + train_step_v8 Integration Tests
# ---------------------------------------------------------------------------


def test_sampler_and_end_to_end_presto_v8_indirect_ms_objectives(tmp_path: Path) -> None:
    rel_dir = _make_synthetic_v2_ms_release(tmp_path / "v2_ms_synth")

    # Strict #244 test_accessed=False guard enforced on sampler too
    with pytest.raises(PermissionError, match="test_accessed=False"):
        IndirectMSIntensitySampler.from_hitlist_v2_release(
            rel_dir, policy=HitlistV2LoadPolicy(splits=("test",))
        )

    sampler = IndirectMSIntensitySampler.from_hitlist_v2_release(
        rel_dir, policy=HitlistV2LoadPolicy(splits=("train",))
    )
    summ = sampler.summary()
    # Test sample 13 & log2_fold_change excluded -> 11 MHC rows (7 in s10 + 4 in s11), 2 bulk rows
    assert summ["mhc_rows"] == 11
    assert summ["bulk_rows"] == 2
    assert summ["bulk_same_protein_groups"] == 1
    assert summ["mhc_same_protein_groups"] >= 2
    assert summ["within_sample_offset_samples"] == 2
    assert summ["double_difference_arm_pairs"] == 1
    assert summ["asymmetric_lod_groups"] == 2  # reported_lloq AND empirical_run_min!

    rng = random.Random(42)
    bundle = sampler.sample_bundle(
        rng,
        n_groups=2,
        n_bulk_same_protein_pairs=2,
        n_mhc_same_protein_pairs=2,
        n_within_sample_pairs=4,
        n_double_diff_quads=2,
        n_asymmetric_lod_pairs=4,
    )
    assert not bundle.is_empty
    assert len(bundle.bulk_same_protein_pairs) == 2
    assert len(bundle.mhc_same_protein_pairs) == 2
    assert len(bundle.double_diff_quads) == 2
    assert len(bundle.asymmetric_lod_pairs) >= 2
    bases_seen = {p.lod_basis for p in bundle.asymmetric_lod_pairs}
    assert "reported_lloq" in bases_seen

    # 1. Verify bulk same-protein loss routes STRICTLY through MHC-free flyability (zero Q0 grad!)
    torch.manual_seed(7)
    model = PrestoV8(PrestoV8Config.from_flat(d_model=32, n_layers=1, n_heads=4, d_ff=64))
    bulk_only_cfg = IndirectMSIntensityConfig(bulk_same_protein_weight=0.5)
    loss_bulk, met_bulk = compute_v8_indirect_ms_intensity_loss(model, bundle, bulk_only_cfg)
    assert loss_bulk is not None and torch.isfinite(loss_bulk)
    assert "loss_ms_bulk_same_protein" in met_bulk
    model.zero_grad(set_to_none=True)
    loss_bulk.backward()
    q0_grads = [
        p.grad.abs().sum().item()
        for n, p in model.named_parameters()
        if "binding" in n and p.grad is not None
    ]
    assert sum(q0_grads) == 0.0

    # 2. Verify ALL 5 objectives enabled together inside train_step_v8
    all_cfg = IndirectMSIntensityConfig(
        offset_tobit_weight=0.10,
        bulk_same_protein_weight=0.10,
        mhc_same_protein_weight=0.10,
        within_sample_rank_weight=0.10,
        within_sample_huber_weight=0.10,
        rank_gauss_weight=0.10,
        double_diff_weight=0.10,
        asymmetric_lod_weight=0.10,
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
        indirect_ms_batch=bundle,
        indirect_ms_config=all_cfg,
    )
    for k in (
        "loss_ms_offset_tobit",
        "loss_ms_bulk_same_protein",
        "loss_ms_mhc_same_protein",
        "loss_ms_within_sample_rank",
        "loss_ms_within_sample_huber",
        "loss_ms_rank_gauss",
        "loss_ms_double_diff",
        "loss_ms_asymmetric_lod",
        "loss_indirect_ms_total",
    ):
        assert k in met and math.isfinite(met[k]), f"Missing or non-finite metric {k}: {met}"


def test_obj6_four_metric_unseen_study_evaluation_suite() -> None:
    res = evaluate_indirect_ms_intensity_suite(
        within_sample_records=[
            ("s1", 1.0, 0.1),
            ("s1", 2.0, 0.5),
            ("s1", 3.0, 1.2),
            ("s1", 4.0, 2.0),
            ("s1", 5.0, 3.1),
            ("s2", 2.0, -1.0),
            ("s2", 4.0, 0.0),
            ("s2", 6.0, 1.0),
            ("s2", 8.0, 2.0),
            ("s2", 10.0, 3.0),
        ],
        perturbation_deltas=[(-2.0, -1.8), (-1.0, -0.9), (0.0, 0.1), (1.5, 1.4), (3.0, 2.7)],
        absolute_calibration_records=[(0.5, 1.5), (1.0, 2.0), (1.5, 2.5), (2.0, 3.0)],
        monoallelic_presentation_records=[(1, 0.9), (1, 0.8), (0, 0.2), (0, 0.1)],
    )
    assert res["within_sample"]["n_samples"] == 2
    assert res["within_sample"]["median_spearman"] == pytest.approx(1.0, abs=1e-6)
    assert res["within_sample"]["median_ndcg@20"] == pytest.approx(1.0, abs=1e-6)
    assert res["perturbation_delta"]["spearman"] == pytest.approx(1.0, abs=1e-6)
    assert res["absolute_calibration"]["slope"] == pytest.approx(1.0, abs=1e-6)
    assert res["absolute_calibration"]["offset_adjusted_rmse_log10"] == pytest.approx(0.0, abs=1e-6)
    assert res["monoallelic_presentation"]["auroc"] == pytest.approx(1.0, abs=1e-6)
    assert res["monoallelic_presentation"]["auprc"] == pytest.approx(1.0, abs=1e-6)
