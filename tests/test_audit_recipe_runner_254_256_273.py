"""Regression tests for Presto audit issues #254, #255, #256, and #273.

Covers:
  - #254: Exact unique-row tracking vs exposure telemetry in ``StratifiedCyclicPool``
    (noncyclic repeated draws, k > n draws, uneven strata, wraparound, and empty pools).
  - #255: Run-wide ``max_target_epochs`` enforcement in ``BatchRecipe`` with step-indexed
    integer Bresenham scheduling (sub-one, fractional, exact-boundary, zero-pool) and
    explicit ``min_rows_per_step`` conflict reporting.
  - #256: Shared effective allocation between Step-0 projections and actual sampler draws
    via ``RunnerBatchAllocator`` and ``sample_auxiliary_streams_for_step`` (including CLI
    overrides like ``apc_batch_size``, progressive stage gates with disabled auxiliaries,
    and explicit unprojectable markers).
  - #273: Complete record & candidate identity deduplication and exclusion receipts in
    ``merge_stability_supplements`` (differing second chains, multiple candidates, distinct
    sources, repeated studies, true duplicates, unit equivalence, and row-order invariance).
"""

from __future__ import annotations

import random
from types import SimpleNamespace
from typing import Any

import pytest

from presto.data.assay_measurement import AssayMethod
from presto.data.batch_recipe import (
    BatchRecipe,
    BatchStreamConfig,
    StratifiedCyclicPool,
    scheduled_draws_for_step,
)
from presto.data.modular import Context, MHCInput, Observation
from presto.scripts.runplz_presto_v6 import (
    RunnerBatchAllocationConfig,
    RunnerBatchAllocator,
    merge_stability_supplements,
    sample_auxiliary_streams_for_step,
)


def _mhc(cls_k: str, g1: str, g2: str, *, s1: str = "S" * 10, s2: str = "T" * 10) -> MHCInput:
    return MHCInput(
        mhc_class=cls_k,  # type: ignore[arg-type]
        groove1=g1,
        groove2=g2,
        stalk1=s1,
        stalk2=s2,
    )


def _stab_obs(
    obs_id: str,
    *,
    peptide: str = "GILGFVFTL",
    endpoint: str = "half_life",
    mhc: tuple[MHCInput, ...],
    source: str = "iedb",
    value: float = 60.0,
    unit: str = "min",
    qualifier: str = "=",
    provenance: dict[str, Any] | None = None,
    assay_method: AssayMethod | None = None,
) -> Observation:
    return Observation(
        observation_id=obs_id,
        source=source,
        endpoint=endpoint,
        peptide=peptide,
        mhc=mhc,
        value=value,
        unit=unit,
        qualifier=qualifier,
        split="train",
        context=Context(),
        provenance=dict(provenance or {}),
        assay_method=assay_method,
    )


class _RecordingPool:
    """Minimal recording pool that logs every requested draw count."""

    def __init__(self, size: int, name: str) -> None:
        self._size = int(size)
        self.name = name
        self.requests: list[int] = []

    def __len__(self) -> int:
        return self._size

    def sample(self, rng: random.Random, n: int, **_kwargs: Any) -> list[str]:
        n_i = int(n)
        self.requests.append(n_i)
        return [f"{self.name}:{i}" for i in range(n_i)]

    @property
    def total_requested(self) -> int:
        return sum(self.requests)


# =============================================================================
# Issue #254: StratifiedCyclicPool noncyclic distinct coverage vs exposure
# =============================================================================


def test_issue_254_noncyclic_reproduction_reports_exact_80pct_coverage() -> None:
    """Exact #254 reproduction: 5 noncyclic draws hitting 4 distinct rows report 80%, not 100%."""
    pool = StratifiedCyclicPool.from_flat(
        list(range(5)),
        stream_name="class1_elution_ms",
        cyclic_without_replacement=False,
    )
    rng = random.Random(0)
    seen = [pool.sample(rng, 1)[0] for _ in range(5)]
    assert seen == [3, 4, 2, 2, 1]
    assert len(set(seen)) == 4

    tel = pool.coverage_telemetry()
    assert tel["total_rows"] == 5
    assert tel["total_draws"] == 5
    assert tel["overall_epochs"] == 1.0
    assert tel["unique_rows_seen"] == 4
    assert tel["unique_coverage_pct"] == 80.0


def test_issue_254_noncyclic_k_greater_than_n_and_mask_release() -> None:
    """Noncyclic k > n deduplicates within-draw repeats and releases mask at 100%."""
    pool = StratifiedCyclicPool.from_flat(
        list(range(6)),
        stream_name="peptide_mhc_stability",
        cyclic_without_replacement=False,
    )
    rng = random.Random(123)
    batch = pool.sample(rng, 10)
    assert len(batch) == 10
    tel = pool.coverage_telemetry()
    assert tel["total_draws"] == 10
    assert tel["unique_rows_seen"] == len(set(batch))
    assert tel["unique_coverage_pct"] == round(100.0 * len(set(batch)) / 6.0, 2)
    assert float(tel["overall_epochs"]) == round(10.0 / 6.0, 4)

    # Keep drawing until every row has been visited; mask is freed and coverage caps at 100%.
    seen_all = set(batch)
    for _ in range(30):
        seen_all.update(pool.sample(rng, 3))
    assert len(seen_all) == 6
    tel_final = pool.coverage_telemetry()
    assert tel_final["unique_rows_seen"] == 6
    assert tel_final["unique_coverage_pct"] == 100.0
    assert int(tel_final["total_draws"]) == 100
    assert pool._seen_masks[0] is None


def test_issue_254_uneven_strata_wraparound_and_exposure_vs_coverage() -> None:
    """Uneven strata & wraparound keep exposure epochs distinct from unique row coverage."""
    stratum_small = ["s0", "s1"]
    stratum_large = [f"l{i}" for i in range(8)]

    for cyclic in (False, True):
        pool = StratifiedCyclicPool(
            [stratum_small, stratum_large],
            stream_name="class2_elution_ms",
            stratum_temperature=0.0,  # uniform across strata -> small stratum wraps rapidly
            cyclic_without_replacement=cyclic,
            seed=19,
        )
        rng = random.Random(19)
        drawn_all: list[str] = []
        for _ in range(10):
            drawn_all.extend(pool.sample(rng, 1))

        tel = pool.coverage_telemetry()
        distinct_actual = len(set(drawn_all))
        assert tel["total_rows"] == 10
        assert tel["total_draws"] == 10
        assert tel["overall_epochs"] == 1.0
        assert tel["unique_rows_seen"] == distinct_actual
        assert tel["unique_coverage_pct"] == round(100.0 * distinct_actual / 10.0, 2)
        # Small stratum wrapped while large stratum remained incomplete -> exposure != coverage
        assert float(tel["max_stratum_epochs"]) > 1.0
        assert float(tel["min_stratum_epochs"]) < 1.0
        assert distinct_actual < 10

    empty_pool: StratifiedCyclicPool[int] = StratifiedCyclicPool(
        [], stream_name="class1_elution_ms"
    )
    empty_tel = empty_pool.coverage_telemetry()
    assert empty_tel["unique_rows_seen"] == 0
    assert empty_tel["unique_coverage_pct"] == 0.0
    assert empty_tel["total_draws"] == 0

    # Block sampling (examples_per_stratum_block > 1) in noncyclic mode also tracks exact distincts
    blk_pool = StratifiedCyclicPool(
        [[f"a{i}" for i in range(4)], [f"b{i}" for i in range(4)]],
        stream_name="class2_quantitative_affinity",
        stratum_temperature=0.5,
        examples_per_stratum_block=3,
        cyclic_without_replacement=False,
        seed=5,
    )
    blk_rng = random.Random(5)
    blk_seen: list[str] = []
    for _ in range(3):
        blk_seen.extend(blk_pool.sample(blk_rng, 4))
    blk_tel = blk_pool.coverage_telemetry()
    assert blk_tel["total_draws"] == 12
    assert blk_tel["unique_rows_seen"] == len(set(blk_seen))
    assert blk_tel["unique_coverage_pct"] == round(100.0 * len(set(blk_seen)) / 8.0, 2)


# =============================================================================
# Issue #255: BatchRecipe run-wide max_target_epochs & conflict reporting
# =============================================================================


def test_issue_255_default_recipe_reproduction_respects_max_target_epochs() -> None:
    """Exact #255 reproduction: 3-row stream capped at 15 epochs gets 45 draws over 100 steps."""
    recipe = BatchRecipe.default_multipass_recipe()
    stream = "class1_tcell_response"
    assert recipe.get(stream).max_target_epochs == 15.0

    proj_list = [
        x
        for x in recipe.project_epoch_coverage({stream: 3}, batch_size=512, total_steps=100)
        if x["stream_name"] == stream
    ]
    assert len(proj_list) == 1
    row = proj_list[0]
    assert row["projected_total_draws"] == 45
    assert row["projected_epochs"] == 15.0
    assert row["draws_per_step"] == 0.45
    assert row["status"] == "ok"
    assert row["min_rows_conflict"] is False

    realized_per_step = [
        recipe.compute_step_counts(512, available_streams={stream: 3}, total_steps=100, step=s)[
            stream
        ]
        for s in range(1, 101)
    ]
    assert sum(realized_per_step) == 45
    assert realized_per_step.count(1) == 45
    assert realized_per_step.count(0) == 55
    # Beyond total_steps, capped stream draws 0 so total never exceeds budget
    assert (
        recipe.compute_step_counts(512, available_streams={stream: 3}, total_steps=100, step=101)[
            stream
        ]
        == 0
    )


@pytest.mark.parametrize(
    ("pool_rows", "max_epochs", "total_steps", "expected_total", "expected_step_set"),
    [
        # Zero-pool schedule
        (0, 15.0, 100, 0, {0}),
        # Sub-one total budget that floors to zero (< 1 draw permitted across whole run)
        (1, 0.5, 20, 0, {0}),
        # Sub-one per-step rate (0.45 draws/step -> 0 or 1 per step)
        (3, 15.0, 100, 45, {0, 1}),
        # Exact boundary: 1.0 draw/step
        (10, 10.0, 100, 100, {1}),
        # Exact boundary: 2.0 draws/step
        (10, 10.0, 50, 100, {2}),
        # Fractional > 1 rate (2.5 draws/step -> 2 or 3 per step)
        (10, 2.5, 10, 25, {2, 3}),
    ],
)
def test_issue_255_sub_one_fractional_exact_boundary_and_zero_pool_schedules(
    pool_rows: int,
    max_epochs: float,
    total_steps: int,
    expected_total: int,
    expected_step_set: set[int],
) -> None:
    """Verify exact realized-draw conservation across sub-one, fractional, boundary, zero pools."""
    stream = "class1_tcell_response"
    recipe = BatchRecipe(
        streams=(
            BatchStreamConfig(
                stream_name=stream,
                batch_fraction=0.50,
                min_rows_per_step=0,
                max_target_epochs=max_epochs,
            ),
        )
    )
    proj = recipe.project_epoch_coverage(
        {stream: pool_rows}, batch_size=512, total_steps=total_steps
    )
    assert proj[0]["projected_total_draws"] == expected_total
    if pool_rows > 0:
        assert float(proj[0]["projected_epochs"]) <= max_epochs + 1e-9

    realized = [
        recipe.compute_step_counts(
            512, available_streams={stream: pool_rows}, total_steps=total_steps, step=s
        )[stream]
        for s in range(1, total_steps + 1)
    ]
    assert sum(realized) == expected_total
    assert set(realized) == expected_step_set


def test_issue_255_explicit_minimum_conflict_reporting_and_cap_enforcement() -> None:
    """Conflicts between min_rows_per_step and max_target_epochs are reported and cap enforced."""
    stream = "apc_perturbation_contrasts"
    recipe = BatchRecipe(
        streams=(
            BatchStreamConfig(
                stream_name=stream,
                batch_fraction=0.0625,
                min_rows_per_step=4,
                max_target_epochs=2.0,
            ),
        )
    )
    # 4 * 100 = 400 minimum draws conflicts with floor(10 * 2.0) = 20 max draws
    conflicts = recipe.find_budget_conflicts({stream: 10}, batch_size=512, total_steps=100)
    assert len(conflicts) == 1
    assert conflicts[0]["stream_name"] == stream
    assert conflicts[0]["min_rows_per_step"] == 4
    assert conflicts[0]["max_total_draws"] == 20
    assert "exceeds" in str(conflicts[0]["conflict_reason"])

    proj = recipe.project_epoch_coverage({stream: 10}, batch_size=512, total_steps=100)[0]
    assert proj["min_rows_conflict"] is True
    assert proj["status"] == "min_rows_cap_conflict"
    assert proj["projected_total_draws"] == 20
    assert proj["projected_epochs"] == 2.0
    assert proj["conflict_reason"] is not None

    table = recipe.format_projected_epoch_table({stream: 10}, batch_size=512, total_steps=100)
    assert "[conflict]" in table
    assert "min_rows_cap_conflict" in table

    realized = [
        recipe.compute_step_counts(512, available_streams={stream: 10}, total_steps=100, step=s)[
            stream
        ]
        for s in range(1, 101)
    ]
    assert sum(realized) == 20

    # No conflict when pool is large enough to satisfy min_rows_per_step under max_target_epochs
    assert recipe.find_budget_conflicts({stream: 1000}, batch_size=512, total_steps=100) == []

    # Invalid step / total_steps fail fast
    with pytest.raises(ValueError, match="step must be >= 1"):
        recipe.compute_step_counts(512, available_streams={stream: 10}, total_steps=100, step=0)
    with pytest.raises(ValueError, match="total_steps must be >= 1"):
        scheduled_draws_for_step(10, 0, 1)


def test_issue_255_runner_allocator_enforces_epoch_cap_across_steps() -> None:
    """RunnerBatchAllocator honors sub-one max_target_epochs across steps instead of repeating 1."""
    recipe = BatchRecipe.default_multipass_recipe()
    pool_sizes = {
        "class1_elution_ms": 100_000,
        "class2_elution_ms": 100_000,
        "class1_tcell_response": 3,
        "peptide_mhc_stability": 2,
        "bulk_proteomics_digests": 10_000,
    }
    alloc = RunnerBatchAllocator(
        recipe,
        pool_sizes,
        RunnerBatchAllocationConfig(batch_size=512, total_steps=100, use_multipass_recipe=True),
    )
    proj_by = {r["stream_name"]: r for r in alloc.project_epoch_coverage()}
    assert proj_by["class1_tcell_response"]["projected_total_draws"] == 45
    assert proj_by["class1_tcell_response"]["projected_epochs"] == 15.0
    assert proj_by["peptide_mhc_stability"]["projected_total_draws"] == 40
    assert proj_by["peptide_mhc_stability"]["projected_epochs"] == 20.0

    tc1_steps = [alloc.step_allocation(s).counts["class1_tcell_response"] for s in range(1, 101)]
    stab_steps = [alloc.step_allocation(s).counts["peptide_mhc_stability"] for s in range(1, 101)]
    assert sum(tc1_steps) == 45
    assert sum(stab_steps) == 40
    assert 0 in tc1_steps and 0 in stab_steps


# =============================================================================
# Issue #256: Shared effective allocation for projections & recording-pool draws
# =============================================================================


def _make_full_pool_sizes() -> dict[str, int]:
    return {
        "class1_elution_ms": 200_000,
        "class2_elution_ms": 150_000,
        "untyped_elution_ms": 50_000,
        "class1_quantitative_affinity": 40_000,
        "class1_qualitative_binding": 20_000,
        "class2_quantitative_affinity": 35_000,
        "class2_qualitative_binding": 25_000,
        "peptide_mhc_stability": 5_000,
        "class1_tcell_response": 4_000,
        "class2_tcell_response": 3_000,
        "paired_tcr_recognition": 2_000,
        "antigen_processing_cleavage": 25_000,
        "bulk_proteomics_digests": 30_000,
        "apc_perturbation_contrasts": 50_000,
        "yeast_display_binding": 80_000,
        "nk_receptor_binding": 5_000,
        "quantitative_ms_abundance": 10_000,
        "ms_retention_time": 40_000,
        "ms_ion_mobility": 40_000,
        "paired_dia_vs_dda_ms": 15_000,
        "class2_nested_set_pairs": 12_000,
        "cross_allele_affinity_pairs": 18_000,
        "pdb_crystal_registers": 400,
    }


def _make_recording_aux_pools(pool_sizes: dict[str, int]) -> dict[str, _RecordingPool]:
    return {
        "paired_tcr_recognition": _RecordingPool(
            pool_sizes["paired_tcr_recognition"], "paired_tcr_recognition"
        ),
        "yeast_display_binding": _RecordingPool(
            pool_sizes["yeast_display_binding"], "yeast_display_binding"
        ),
        "nk_receptor_binding": _RecordingPool(
            pool_sizes["nk_receptor_binding"], "nk_receptor_binding"
        ),
        "quantitative_ms_abundance": _RecordingPool(
            pool_sizes["quantitative_ms_abundance"], "quantitative_ms_abundance"
        ),
        "ms_retention_time": _RecordingPool(pool_sizes["ms_retention_time"], "ms_retention_time"),
        "ms_ion_mobility": _RecordingPool(pool_sizes["ms_ion_mobility"], "ms_ion_mobility"),
        "pdb_crystal_registers": _RecordingPool(
            pool_sizes["pdb_crystal_registers"], "pdb_crystal_registers"
        ),
        "apc_perturbation_contrasts": _RecordingPool(
            pool_sizes["apc_perturbation_contrasts"], "apc_perturbation_contrasts"
        ),
        "paired_dia_vs_dda_ms": _RecordingPool(
            pool_sizes["paired_dia_vs_dda_ms"], "paired_dia_vs_dda_ms"
        ),
        "class2_nested_set_pairs": _RecordingPool(
            pool_sizes["class2_nested_set_pairs"], "class2_nested_set_pairs"
        ),
        "qad_i": _RecordingPool(6_000, "qad_i"),
        "qad_ii": _RecordingPool(12_000, "qad_ii"),
    }


def test_issue_256_apc_override_and_joint_step_recording_pool_parity() -> None:
    """Changing apc_batch_size & aux flags updates BOTH projections and actual sampler draws."""
    # Default recipe count at bs=512 aligns with runner default (32)
    default_recipe = BatchRecipe.default_multipass_recipe(
        protected_core_famo=True,
        include_wave10=True,
        include_wave11=True,
    )
    assert (
        default_recipe.compute_step_counts(
            512, available_streams={"apc_perturbation_contrasts": 50_000}, total_steps=100
        )["apc_perturbation_contrasts"]
        == 32
    )

    pool_sizes = _make_full_pool_sizes()
    for apc_bs, bs, scale_aux, expected_apc in [
        (32, 512, True, 32),
        (8, 512, True, 8),
        (8, 1024, True, 16),
        (8, 1024, False, 8),
    ]:
        cfg = RunnerBatchAllocationConfig(
            batch_size=bs,
            total_steps=20,
            use_multipass_recipe=True,
            protected_core_famo=True,
            use_wave10_shards=True,
            use_wave11_shards=True,
            balanced_wave11_phys=True,
            scale_aux_with_batch_size=scale_aux,
            progressive_curriculum=False,
            apc_batch_size=apc_bs,
            tcr_paired_batch_size=12,
            nested_consistency_weight=0.1,
            nested_batch_pairs=18,
            quant_allele_diff_weight=0.2,
            quant_allele_diff_pairs_i=10,
            quant_allele_diff_pairs_ii=20,
            qabund_w10_rows=pool_sizes["quantitative_ms_abundance"],
            w11_run_count=0,
            qad_i_rows=6_000,
            qad_ii_rows=12_000,
        )
        allocator = RunnerBatchAllocator(default_recipe, pool_sizes, cfg)
        proj_by = {r["stream_name"]: r for r in allocator.project_epoch_coverage()}
        assert proj_by["apc_perturbation_contrasts"]["draws_per_step"] == expected_apc
        assert proj_by["apc_perturbation_contrasts"]["projected_total_draws"] == expected_apc * 20

        rec = _make_recording_aux_pools(pool_sizes)
        rng = random.Random(7)
        for s in range(1, 21):
            sample_auxiliary_streams_for_step(
                allocator.step_allocation(s),
                rng=rng,
                tc_paired_pool=rec["paired_tcr_recognition"],
                yeast_pool=rec["yeast_display_binding"],
                nk_pool=rec["nk_receptor_binding"],
                qabund_pool=rec["quantitative_ms_abundance"],
                w11_rt_pool=rec["ms_retention_time"],
                w11_im_pool=rec["ms_ion_mobility"],
                crystal_pool=rec["pdb_crystal_registers"],
                apc_pool=rec["apc_perturbation_contrasts"],
                w11_diadda_pool=rec["paired_dia_vs_dda_ms"],
                nested_sampler=rec["class2_nested_set_pairs"],
                qad_sampler_i=rec["qad_i"],
                qad_sampler_ii=rec["qad_ii"],
            )

        assert rec["apc_perturbation_contrasts"].total_requested == expected_apc * 20
        for stream in (
            "paired_tcr_recognition",
            "yeast_display_binding",
            "nk_receptor_binding",
            "quantitative_ms_abundance",
            "ms_retention_time",
            "ms_ion_mobility",
            "pdb_crystal_registers",
            "apc_perturbation_contrasts",
            "paired_dia_vs_dda_ms",
            "class2_nested_set_pairs",
        ):
            assert proj_by[stream]["projectable"] is True
            assert rec[stream].total_requested == proj_by[stream]["projected_total_draws"]
        assert (
            rec["qad_i"].total_requested + rec["qad_ii"].total_requested
            == proj_by["cross_allele_affinity_pairs"]["projected_total_draws"]
        )


def test_issue_256_progressive_stage_disabled_auxiliaries_and_full_run_parity() -> None:
    """Progressive curriculum stages disable gated auxiliaries and match Step-0 projections."""
    recipe = BatchRecipe.default_multipass_recipe(
        protected_core_famo=True,
        include_wave10=True,
        include_wave11=True,
    )
    pool_sizes = _make_full_pool_sizes()
    # 100 steps with (0.10, 0.20, 0.40, 0.15, 0.15):
    # Stage 1: 1..10, Stage 2: 11..30, Stage 3: 31..70, Stage 4: 71..85, Stage 5: 86..100
    cfg = RunnerBatchAllocationConfig(
        batch_size=512,
        total_steps=100,
        use_multipass_recipe=True,
        protected_core_famo=True,
        is_v8=True,
        use_wave10_shards=True,
        use_wave11_shards=True,
        balanced_wave11_phys=True,
        progressive_curriculum=True,
        stage_fracs=(0.10, 0.20, 0.40, 0.15, 0.15),
        apc_batch_size=10,
        tcr_paired_batch_size=14,
        nested_consistency_weight=0.1,
        nested_batch_pairs=20,
        quant_allele_diff_weight=0.2,
        quant_allele_diff_pairs_i=8,
        quant_allele_diff_pairs_ii=16,
        qabund_w10_rows=pool_sizes["quantitative_ms_abundance"],
        w11_run_count=0,
        w11_phys_bucket_count=0,
        qad_i_rows=6_000,
        qad_ii_rows=12_000,
    )
    allocator = RunnerBatchAllocator(recipe, pool_sizes, cfg)
    proj_by = {r["stream_name"]: r for r in allocator.project_epoch_coverage()}

    # Inspect a Stage 2 step (step=15): elution/APC/NK/TCR/nested/RT/IM/qabund MUST be disabled!
    rec_s2 = _make_recording_aux_pools(pool_sizes)
    alloc_s2 = allocator.step_allocation(15)
    assert alloc_s2.stage["stage_id"] == 2
    sample_auxiliary_streams_for_step(
        alloc_s2,
        rng=random.Random(1),
        tc_paired_pool=rec_s2["paired_tcr_recognition"],
        yeast_pool=rec_s2["yeast_display_binding"],
        nk_pool=rec_s2["nk_receptor_binding"],
        qabund_pool=rec_s2["quantitative_ms_abundance"],
        w11_rt_pool=rec_s2["ms_retention_time"],
        w11_im_pool=rec_s2["ms_ion_mobility"],
        crystal_pool=rec_s2["pdb_crystal_registers"],
        apc_pool=rec_s2["apc_perturbation_contrasts"],
        w11_diadda_pool=rec_s2["paired_dia_vs_dda_ms"],
        nested_sampler=rec_s2["class2_nested_set_pairs"],
        qad_sampler_i=rec_s2["qad_i"],
        qad_sampler_ii=rec_s2["qad_ii"],
    )
    for disabled in (
        "apc_perturbation_contrasts",
        "nk_receptor_binding",
        "paired_tcr_recognition",
        "quantitative_ms_abundance",
        "ms_retention_time",
        "ms_ion_mobility",
        "class2_nested_set_pairs",
    ):
        assert alloc_s2.counts[disabled] == 0
        assert rec_s2[disabled].requests == []
    assert rec_s2["yeast_display_binding"].requests == [48]
    assert rec_s2["pdb_crystal_registers"].requests == [16]
    assert rec_s2["qad_i"].requests == [8]
    assert rec_s2["qad_ii"].requests == [16]

    # Full 100-step progressive run: every single projectable auxiliary stream matches Step-0!
    rec_all = _make_recording_aux_pools(pool_sizes)
    rng = random.Random(2)
    for s in range(1, 101):
        sample_auxiliary_streams_for_step(
            allocator.step_allocation(s),
            rng=rng,
            tc_paired_pool=rec_all["paired_tcr_recognition"],
            yeast_pool=rec_all["yeast_display_binding"],
            nk_pool=rec_all["nk_receptor_binding"],
            qabund_pool=rec_all["quantitative_ms_abundance"],
            w11_rt_pool=rec_all["ms_retention_time"],
            w11_im_pool=rec_all["ms_ion_mobility"],
            crystal_pool=rec_all["pdb_crystal_registers"],
            apc_pool=rec_all["apc_perturbation_contrasts"],
            w11_diadda_pool=rec_all["paired_dia_vs_dda_ms"],
            nested_sampler=rec_all["class2_nested_set_pairs"],
            qad_sampler_i=rec_all["qad_i"],
            qad_sampler_ii=rec_all["qad_ii"],
        )

    # Exact stage-gated totals: APC active Stages 3-5 (70 steps * 10 = 700),
    # NK active Stages 4-5 (30 steps * 24 = 720), paired_tcr active Stage 5 (15 steps * 14 = 210)
    assert rec_all["apc_perturbation_contrasts"].total_requested == 700
    assert rec_all["nk_receptor_binding"].total_requested == 720
    assert rec_all["paired_tcr_recognition"].total_requested == 210
    for stream in (
        "paired_tcr_recognition",
        "yeast_display_binding",
        "nk_receptor_binding",
        "quantitative_ms_abundance",
        "ms_retention_time",
        "ms_ion_mobility",
        "pdb_crystal_registers",
        "apc_perturbation_contrasts",
        "paired_dia_vs_dda_ms",
        "class2_nested_set_pairs",
    ):
        assert proj_by[stream]["projectable"] is True
        assert rec_all[stream].total_requested == proj_by[stream]["projected_total_draws"]
    assert (
        rec_all["qad_i"].total_requested + rec_all["qad_ii"].total_requested
        == proj_by["cross_allele_affinity_pairs"]["projected_total_draws"]
    )


def test_issue_256_unprojectable_streams_marked_explicitly() -> None:
    """Stochastic run-length and unbalanced combined RT/IM streams are marked unprojectable."""
    recipe = BatchRecipe.default_multipass_recipe(include_wave10=True, include_wave11=True)
    pool_sizes = _make_full_pool_sizes()
    cfg = RunnerBatchAllocationConfig(
        batch_size=512,
        total_steps=50,
        use_wave10_shards=True,
        use_wave11_shards=True,
        balanced_wave11_phys=False,
        w11_run_count=2,
        w11_run_row_lengths=(8, 24),  # capped lengths (8, 16) -> heterogeneous
    )
    allocator = RunnerBatchAllocator(recipe, pool_sizes, cfg)
    proj_by = {r["stream_name"]: r for r in allocator.project_epoch_coverage()}
    for stream in ("quantitative_ms_abundance", "ms_retention_time", "ms_ion_mobility"):
        assert proj_by[stream]["projectable"] is False
        assert proj_by[stream]["status"] == "unprojectable"
        assert proj_by[stream]["draws_per_step"] is None
        assert proj_by[stream]["projected_total_draws"] is None
        assert proj_by[stream]["projected_epochs"] is None
        assert proj_by[stream]["unprojectable_reason"]

    table = allocator.format_projected_epoch_table()
    assert "[unprojectable]" in table
    assert "n/a" in table


# =============================================================================
# Issue #273: Stability supplement merge complete identity & receipts
# =============================================================================


def test_issue_273_reproduction_differing_second_chain_and_order_invariance() -> None:
    """Exact #273 reproduction: differing second chain (groove2) preserves both in either order."""

    def _rec(rid: str, right: str) -> Any:
        return SimpleNamespace(
            peptide="AAAAA",
            endpoint="half_life",
            mhc=(SimpleNamespace(groove1="L", groove2=right),),
            source=rid,
            observation_id=rid,
        )

    rows = [_rec("a", "R1"), _rec("b", "R2")]
    merged_fwd, rec_fwd = merge_stability_supplements([], rows)
    merged_rev, rec_rev = merge_stability_supplements([], list(reversed(rows)))

    assert [r.observation_id for r in merged_fwd] == ["a", "b"]
    assert [r.observation_id for r in merged_rev] == ["a", "b"]
    assert rec_fwd == rec_rev
    assert rec_fwd["supplement_kept_rows"] == 2
    assert rec_fwd["supplement_duplicates_dropped"] == 0


def test_issue_273_preserves_distinct_evidence_and_deduplicates_true_repeats() -> None:
    """Covers second chains, multi-candidates, distinct sources, repeated studies, true dups."""
    c_dra_drb1_01 = _mhc("II", "DRA_GROOVE1", "DRB1_0101_GROOVE2")
    c_dra_drb1_04 = _mhc("II", "DRA_GROOVE1", "DRB1_0401_GROOVE2")
    c_dra_drb1_07 = _mhc("II", "DRA_GROOVE1", "DRB1_0701_GROOVE2")

    native = [
        # Base native record (with upstream assay_iri)
        _stab_obs(
            "hl_native_1",
            mhc=(c_dra_drb1_01,),
            source="iedb",
            value=60.0,
            unit="min",
            provenance={"study_id": "pmid:111", "assay_iri": "http://iedb.org/assay/500"},
        ),
        # Native record without assay_iri
        _stab_obs(
            "hl_native_2",
            mhc=(c_dra_drb1_01, c_dra_drb1_04),
            source="iedb",
            value=30.0,
            unit="min",
            provenance={"study_id": "pmid:222"},
        ),
    ]

    supplements = [
        # 1. Differing second chain (same groove1, same source/study/value) -> MUST KEEP
        _stab_obs(
            "supp_diff_chain2",
            mhc=(c_dra_drb1_04,),
            source="iedb",
            value=60.0,
            unit="min",
            provenance={"study_id": "pmid:111"},
        ),
        # 2. Multiple candidates differing from single & other pair -> MUST KEEP
        _stab_obs(
            "supp_multi_cand_pair_07",
            mhc=(c_dra_drb1_01, c_dra_drb1_07),
            source="iedb",
            value=30.0,
            unit="min",
            provenance={"study_id": "pmid:222"},
        ),
        # 3. Different source on identical molecule + value -> MUST KEEP
        _stab_obs(
            "supp_diff_source",
            mhc=(c_dra_drb1_01,),
            source="jappe_2020_thermostability",
            value=60.0,
            unit="min",
            provenance={"study_id": "pmid:111"},
        ),
        # 4a. Repeated study, same molecule, DIFFERENT measurement value -> MUST KEEP
        _stab_obs(
            "supp_same_study_diff_val",
            mhc=(c_dra_drb1_01,),
            source="iedb",
            value=120.0,
            unit="min",
            provenance={"study_id": "pmid:111"},
        ),
        # 4b. Repeated study, same molecule & value, distinct record ID (replicate) -> MUST KEEP
        _stab_obs(
            "supp_same_study_rep2",
            mhc=(c_dra_drb1_01,),
            source="iedb",
            value=60.0,
            unit="min",
            provenance={"study_id": "pmid:111"},
        ),
        # 5a. Known repeated evidence via canonical upstream assay_iri (1.0 h == 60.0 min) -> DROP
        _stab_obs(
            "supp_dup_by_iri",
            mhc=(c_dra_drb1_01,),
            source="iedb",
            value=1.0,
            unit="h",
            provenance={"study_id": "pmid:111", "assay_iri": "http://iedb.org/assay/500"},
        ),
        # 5b. True duplicate matching native multi-candidate record (reversed order) -> DROP
        _stab_obs(
            "hl_native_2",
            mhc=(c_dra_drb1_04, c_dra_drb1_01),
            source="iedb",
            value=30.0,
            unit="min",
            provenance={"study_id": "pmid:222"},
        ),
        # 5c. Distinct assay method on otherwise identical molecule + study -> MUST KEEP
        _stab_obs(
            "supp_diff_method",
            mhc=(c_dra_drb1_01,),
            source="iedb",
            value=60.0,
            unit="min",
            provenance={"study_id": "pmid:111"},
            assay_method=AssayMethod(
                preparation="purified",
                mechanism="direct",
                detector="fluorescence",
                review_status="verified",
            ),
        ),
        # 5d. True duplicate within supplements themselves -> keep 1, drop 1
        _stab_obs(
            "supp_diff_source",
            mhc=(c_dra_drb1_01,),
            source="jappe_2020_thermostability",
            value=60.0,
            unit="min",
            provenance={"study_id": "pmid:111"},
        ),
    ]

    merged_fwd, rec_fwd = merge_stability_supplements(native, supplements)
    merged_rev, rec_rev = merge_stability_supplements(native, list(reversed(supplements)))

    # Complete row-order invariance across reversed supplemental rows
    assert [r.observation_id for r in merged_fwd] == [r.observation_id for r in merged_rev]
    assert rec_fwd == rec_rev

    kept_ids = {r.observation_id for r in merged_fwd}
    assert kept_ids == {
        "hl_native_1",
        "hl_native_2",
        "supp_diff_chain2",
        "supp_multi_cand_pair_07",
        "supp_diff_source",
        "supp_same_study_diff_val",
        "supp_same_study_rep2",
        "supp_diff_method",
    }

    # Receipt accounts for every input and exclusion accurately
    assert rec_fwd["native_input_rows"] == 2
    assert rec_fwd["supplement_input_rows"] == 9
    assert rec_fwd["supplement_kept_rows"] == 6
    assert rec_fwd["supplement_duplicates_dropped"] == 3
    assert rec_fwd["duplicates_dropped_by_reason"] == {
        "exact_record_identity": 2,
        "canonical_assay_iri": 1,
    }
    assert rec_fwd["merged_before_quarantine_rows"] == 8
    assert (
        rec_fwd["native_input_rows"] + rec_fwd["supplement_kept_rows"]
        == rec_fwd["merged_before_quarantine_rows"]
    )
    assert (
        rec_fwd["supplement_kept_rows"] + rec_fwd["supplement_duplicates_dropped"]
        == rec_fwd["supplement_input_rows"]
    )
    assert set(rec_fwd["dropped_observation_ids_sample"]) == {
        "supp_dup_by_iri",
        "hl_native_2",
        "supp_diff_source",
    }
