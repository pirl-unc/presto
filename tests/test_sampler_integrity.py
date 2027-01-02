"""Behavioral checks for sampling, checkpoints, and exact exposure budgets."""

from dataclasses import replace
import random
from typing import Any
import numpy as np
import pytest
from presto.data.arrow_pool import CyclicDeckRegistry, SqrtStratifiedSampler
from presto.data.batch_recipe import BatchRecipe, StratifiedCyclicPool
from presto.training.preflight import format_stream_supervision_status
from presto.training.runner_allocation import (
    RunRowSampler,
    RunnerBatchAllocationConfig,
    RunnerBatchAllocator,
    sample_auxiliary_streams_for_step,
)


def test_resume_reversed_and_resave_before_second_access():
    decks = CyclicDeckRegistry(seed=11)
    rows = [list(range(40)), list(range(40))]
    first = [decks.draw(r, 16, name=f"run/{i}") for i, r in enumerate(rows)]
    resumed = CyclicDeckRegistry()
    resumed.load_state_dict(decks.state_dict())
    for i in (1, 0):
        got = resumed.draw(list(rows[i]), 16, name=f"run/{i}")
        assert got == decks.draw(rows[i], 16, name=f"run/{i}")
        assert set(first[i]).isdisjoint(got)
        state = resumed.state_dict()
        assert len(state["decks_by_tag"]) == 2
        resumed.load_state_dict(state)
    with pytest.raises(ValueError, match="size mismatch"):
        resumed.draw([1, 2], 1, name="run/0")
    wrong = CyclicDeckRegistry()
    for r in rows:
        wrong.draw(r, 16, name="same")
    with pytest.raises(ValueError, match="Duplicate"):
        wrong.state_dict()


@pytest.mark.parametrize("cyclic", [True, False])
@pytest.mark.parametrize("kind", ["stratum", "bucket"])
def test_sampler_snapshot_rejects_corruption_before_mutation(cyclic, kind):
    def build() -> Any:
        if kind == "bucket":
            return SqrtStratifiedSampler([list(range(8))], cyclic=cyclic)
        return StratifiedCyclicPool.from_flat(
            list(range(8)), stream_name="class1_elution_ms", cyclic_without_replacement=cyclic
        )

    a, b = build(), build()
    rng = random.Random(12)
    a.sample(rng, 3)
    b.load_state_dict(a.state_dict())
    state = b.state_dict()
    corruptions: list[dict[str, Any]] = [{"seen_masks": []}, {"seen_unique_counts": [99]}]
    if kind == "stratum":
        corruptions.extend(
            [
                {"cyclic_without_replacement": not cyclic},
                {"stream_name": "wrong"},
                {"cursors": []},
                {"cursors": [9]},
                {"perms": [np.zeros(8, dtype=int)]},
            ]
        )
    else:
        corruptions.extend([{"cyclic": not cyclic}, {"bucket_draws": [-1]}])
    for patch in corruptions:
        with pytest.raises(ValueError, match="(?i)sampler|cyclic|stream"):
            b.load_state_dict({**state, **patch})
    with pytest.raises(ValueError, match="(?i)sampler|cyclic|stream"):
        b.load_state_dict({"stratum_sizes": [8]})
    other = random.Random()
    other.setstate(rng.getstate())
    assert a.sample(rng, 19) == b.sample(other, 19)
    assert a.coverage_telemetry() == b.coverage_telemetry()


@pytest.mark.parametrize(
    "subsets,expected",
    [
        ([(1, 19)], 5),
        ([(15, 5)], 16),
        ([(20, 0)], 16),
        ([(0, 20)], 16),
        ([(2, 1)], 3),
        ([(1, 19), (15, 5)], None),
    ],
)
def test_ms_run_projection_matches_materialized_rows(subsets, expected):
    key = "quantitative_ms_abundance"
    runs = [(list(range(a + b)), list(range(a)), list(range(a, a + b))) for a, b in subsets]
    rng = random.Random(7)
    decks = CyclicDeckRegistry()
    sampler = RunRowSampler(runs, decks, rng, seed=9)
    cfg = RunnerBatchAllocationConfig(
        batch_size=512,
        total_steps=4,
        use_wave11_shards=True,
        w11_run_count=len(runs),
        w11_run_subset_sizes=sampler.sizes,
    )
    alloc = RunnerBatchAllocator(
        BatchRecipe.default_multipass_recipe(), {key: sum(a + b for a, b in subsets)}, cfg
    )
    proj = next(r for r in alloc.project_epoch_coverage() if r["stream_name"] == key)
    step = alloc.step_allocation(1)
    rows = sample_auxiliary_streams_for_step(step, rng=rng, w11_run_sampler=sampler)["raw_aux"]
    if expected is None:
        assert not proj["projectable"] and len(rows) == 21
    else:
        assert proj["projected_total_draws"] == expected * 4
        assert step.counts[key] == len(rows) == expected
    assert sampler.coverage_telemetry()["total_draws"] == len(rows)
    clone = CyclicDeckRegistry()
    clone.load_state_dict(decks.state_dict())
    restored = RunRowSampler(runs, clone, random.Random(), seed=9)
    restored.rng.setstate(rng.getstate())
    restored.load_state_dict(sampler.state_dict())
    assert restored() == sampler()
    assert sampler.coverage_telemetry() == restored.coverage_telemetry()


@pytest.mark.parametrize(
    "stream,cap",
    [
        ("class1_quantitative_affinity", 5),
        ("class2_quantitative_affinity", 5),
        ("peptide_mhc_stability", 5),
        ("class1_tcell_response", 4),
        ("class2_tcell_response", 4),
        ("paired_tcr_recognition", 6),
        ("nk_receptor_binding", 5),
        ("pdb_crystal_registers", 25),
    ],
)
def test_exact_stream_budget_and_uncapped_control(stream, cap):
    recipe = BatchRecipe.default_multipass_recipe(include_wave10=True, include_wave11=True)
    unlimited = replace(
        recipe,
        streams=tuple(
            replace(s, max_target_epochs=None) if s.stream_name == stream else s
            for s in recipe.streams
        ),
    )

    def total(r, steps):
        cfg = RunnerBatchAllocationConfig(
            batch_size=4096, total_steps=steps, use_wave10_shards=True, use_wave11_shards=True
        )
        alloc = RunnerBatchAllocator(r, {stream: 2}, cfg)
        n = sum(alloc.step_allocation(i).counts[stream] for i in range(1, steps + 1))
        assert n == next(
            x["projected_total_draws"]
            for x in alloc.project_epoch_coverage()
            if x["stream_name"] == stream
        )
        return n

    assert total(recipe, 100) == 2 * cap
    assert total(unlimited, 100) == 200
    assert total(recipe, 2) == total(unlimited, 2) == 4


def test_full_epoch_projection_for_realistic_pool_sizes() -> None:
    recipe = BatchRecipe.default_multipass_recipe()
    draws = {
        r["stream_name"]: r["projected_total_draws"]
        for r in recipe.project_epoch_coverage(
            {
                "peptide_mhc_stability": 17_648,
                "class1_quantitative_affinity": 219_581,
                "class2_quantitative_affinity": 107_108,
            },
            batch_size=4096,
            total_steps=2400,
        )
    }
    assert draws["peptide_mhc_stability"] == 5 * 17_648
    assert draws["class2_quantitative_affinity"] == 5 * 107_108
    # The ordinary Class I budget is already below the cap at this pool size.
    assert draws["class1_quantitative_affinity"] == 451 * 2400


def test_zero_auxiliary_requests_and_unknown_supervision():
    sizes = dict(
        paired_tcr_recognition=100, apc_perturbation_contrasts=100, class2_nested_set_pairs=100
    )
    cfg = RunnerBatchAllocationConfig(
        batch_size=4096,
        total_steps=10,
        tcr_paired_batch_size=0,
        apc_batch_size=0,
        nested_batch_pairs=0,
        nested_consistency_weight=1.0,
    )
    alloc = RunnerBatchAllocator(BatchRecipe.default_multipass_recipe(), sizes, cfg)
    assert all(alloc.step_allocation(1).counts[k] == 0 for k in sizes)
    assert (
        format_stream_supervision_status(staged_rows=100, drawn_rows=12, supervised_rows=None)[
            "status"
        ]
        == "drawn_supervision_unmeasured"
    )


@pytest.mark.parametrize("enabled,balanced", [(False, False), (True, False), (True, True)])
def test_joint_schedule_live_pools_and_cadence(enabled, balanced):
    class Pool:
        def __init__(self, tag):
            self.tag = tag

        def sample(self, rng, n):
            return [self.tag] * n

    cfg = RunnerBatchAllocationConfig(
        batch_size=4096,
        total_steps=10,
        aux_every_k_steps=2,
        use_wave11_shards=enabled,
        balanced_wave11_phys=balanced,
        scale_aux_with_batch_size=False,
    )
    alloc = RunnerBatchAllocator(
        BatchRecipe.default_multipass_recipe(),
        {
            "ms_retention_time": 100,
            "ms_ion_mobility": 100,
            "paired_dia_vs_dda_ms": 100,
        },
        cfg,
    )
    for step in (1, 5, 10):
        plan = alloc.step_allocation(step)
        assert plan.stage == alloc.stage_for_step(1)
        assert plan.stage["stage_name"] == alloc.stage_name == "joint"
        assert alloc.dia_dda_weight == (0.10 if enabled else 0.0)
        pools = sample_auxiliary_streams_for_step(
            plan,
            rng=random.Random(5),
            w11_phys_all_pool=Pool("all"),
            w11_rt_pool=Pool("rt"),
            w11_im_pool=Pool("im"),
            w11_diadda_pool=Pool("paired"),
        )
        expected = ["rt"] * 32 + ["im"] * 32 if balanced else ["all"] * 24
        assert pools["raw_aux"] == (expected if enabled else [])
        assert bool(pools["dia_dda_batch"]) == bool(enabled and step % 2)


def test_primary_recipe_selection_and_warmup():
    from presto.training.runner_allocation import class2_warmup_draws

    recipe = BatchRecipe.default_multipass_recipe()
    sizes = dict.fromkeys(recipe.primary_streams, 10000)
    cfg = RunnerBatchAllocationConfig(batch_size=256, total_steps=1000)
    for names in ((), ("class1_elution_ms",), ("class2_elution_ms",)):
        selected = replace(recipe, primary_streams=names)
        requests = selected.compute_step_counts(256, available_streams=sizes)
        assert {k for k, v in requests.items() if v} == set(names)
        a = RunnerBatchAllocator(selected, sizes, cfg)
        assert {name: n for name, n in a.step_allocation(1).counts.items() if n} == dict.fromkeys(
            names, 256
        )
    with pytest.raises(ValueError, match="primary_streams"):
        replace(recipe, primary_streams=("ms_retention_time",))
    assert [
        class2_warmup_draws(step=i, steps=2400, fraction=0.3, requested=100, available=500)
        for i in (1, 150, 299, 300)
    ] == [80, 65, 50, 0]


def test_capture_route_requires_a_capture_endpoint():
    from presto.data.assay_routing import resolve_capture_route

    assert resolve_capture_route("mhc_capture_detection") == resolve_capture_route(
        "mhc_capture_intensity"
    )
    with pytest.raises(ValueError, match="capture endpoint"):
        resolve_capture_route("unrelated")
