"""Unit tests for Wave F full-data engine: uncapped pools, cyclic epoch decks, and aux scaling."""

from __future__ import annotations

import random

import pytest

from presto.data.arrow_pool import CyclicDeckRegistry, SqrtStratifiedSampler
from presto.data.modular import Observation
from presto.scripts.runplz_presto_v6 import (
    compute_aux_batch_scale,
    resolve_pool_cap_limits,
)
from presto.training.class2_core_bootstrap import sample_class2_curriculum


def _mk_obs(i: int, plen: int = 9) -> Observation:
    aa = "ACDEFGHIKLMNPQRSTVWY"
    pep = "".join(aa[(i + j) % len(aa)] for j in range(plen))
    return Observation(
        observation_id=f"obs_{i}",
        source="test",
        endpoint="elution_observation",
        peptide=pep,
        split="train",
    )


def test_cyclic_deck_100pct_coverage_before_repeat_and_wrap() -> None:
    pool = [_mk_obs(i) for i in range(100)]
    decks = CyclicDeckRegistry(seed=42)

    seen_epoch1: list[str] = []
    for _ in range(10):
        batch = decks.draw(pool, 10, name="elut_i")
        assert len(batch) == 10
        seen_epoch1.extend(r.observation_id for r in batch)

    # Every single row seen exactly once in 100 draws (zero repeats!)
    assert len(seen_epoch1) == 100
    assert len(set(seen_epoch1)) == 100

    # Epoch 2 reshuffles and again covers all 100 items cleanly (including cross-wrap draws)
    seen_epoch2: list[str] = []
    for _ in range(4):
        seen_epoch2.extend(r.observation_id for r in decks.draw(pool, 25, name="elut_i"))
    assert len(set(seen_epoch2)) == 100
    assert seen_epoch1 != seen_epoch2

    # Drawing more than pool length spans wraps cleanly
    big = decks.draw(pool, 230, name="elut_i")
    assert len(big) == 230

    summ = decks.summary()["elut_i"]
    assert summ["pool_rows"] == 100
    assert summ["total_draws"] == 430
    assert summ["epochs"] == 4.3
    assert summ["unique_coverage_pct"] == 100.0


def test_cyclic_deck_summary_deduplicates_shared_tags() -> None:
    p1 = [_mk_obs(i) for i in range(12)]
    p2 = [_mk_obs(100 + i) for i in range(20)]
    decks = CyclicDeckRegistry(seed=7)
    decks.draw(p1, 6, name="shared")
    decks.draw(p2, 10, name="shared")
    summ = decks.summary()
    assert "shared" in summ and "shared#1" in summ
    assert summ["shared"]["unique_coverage_pct"] == 50.0
    assert summ["shared#1"]["unique_coverage_pct"] == 50.0


def test_sqrt_stratified_sampler_cyclic_vs_legacy_parity() -> None:
    b0 = [_mk_obs(i) for i in range(30)]
    b1 = [_mk_obs(100 + i) for i in range(30)]

    # Cyclic mode visits 100% of both equal buckets within ~60-90 draws (vs ~63% with replacement)
    s_cyc = SqrtStratifiedSampler([b0, b1], power=0.70, cyclic=True, seed=123)
    rng = random.Random(42)
    seen_ids: set[str] = set()
    for _ in range(15):
        seen_ids.update(r.observation_id for r in s_cyc.sample(rng, 8))
    assert len(seen_ids) == 60

    # sample_blocks also works cleanly under cyclic mode
    blk = s_cyc.sample_blocks(rng, 16, block_size=4)
    assert len(blk) == 16

    # Legacy cyclic=False remains deterministic and functional
    s_leg_a = SqrtStratifiedSampler([b0, b1], power=0.70, cyclic=False)
    s_leg_b = SqrtStratifiedSampler([b0, b1], power=0.70, cyclic=False)
    out_a = [r.observation_id for r in s_leg_a.sample(random.Random(99), 12)]
    out_b = [r.observation_id for r in s_leg_b.sample(random.Random(99), 12)]
    assert out_a == out_b


def test_sample_class2_curriculum_supports_cyclic_draw_fn() -> None:
    short = [_mk_obs(i, plen=12) for i in range(20)]
    long_p = [_mk_obs(100 + i, plen=16) for i in range(20)]
    decks = CyclicDeckRegistry(seed=11)
    rng = random.Random(11)
    seen_s: set[str] = set()
    seen_l: set[str] = set()
    for step in range(4):
        batch = sample_class2_curriculum(
            short,
            long_p,
            10,
            rng,
            step=step,
            warmup_steps=10,
            start_short_frac=0.5,
            draw_fn=lambda s, k: decks.draw(s, k, name="curric"),
        )
        for r in batch:
            if len(r.peptide) == 12:
                seen_s.add(r.observation_id)
            else:
                seen_l.add(r.observation_id)
    assert len(seen_s) == 20
    assert len(seen_l) == 20


def test_pool_cap_limits_and_aux_batch_scale() -> None:
    for mode in ("full", "full_corpus", "uncapped", "full_uncapped"):
        assert resolve_pool_cap_limits(mode, 8.0) == {"quant_apc": None}
    assert resolve_pool_cap_limits("auto", 10.0) == {"quant_apc": 100_000}
    assert resolve_pool_cap_limits("auto", 16.0) == {"quant_apc": None}
    with pytest.raises(ValueError, match="host RAM"):
        resolve_pool_cap_limits("auto", float("nan"))
    uncapped = resolve_pool_cap_limits("uncapped", sys_ram_gb=64.0)
    assert uncapped == {"quant_apc": None}

    tight = resolve_pool_cap_limits("auto", sys_ram_gb=12.0)
    assert tight == {"quant_apc": 100_000}
    very_tight = resolve_pool_cap_limits("auto", sys_ram_gb=8.0)
    assert very_tight == {"quant_apc": 35_000}
    high_ram = resolve_pool_cap_limits("auto", sys_ram_gb=64.0)
    assert high_ram == {"quant_apc": None}

    assert compute_aux_batch_scale(512, False) == 1.0
    assert compute_aux_batch_scale(1024, False) == 1.0
    assert compute_aux_batch_scale(512, True) == 1.0
    assert compute_aux_batch_scale(1024, True) == 2.0
    assert compute_aux_batch_scale(256, True) == 1.0
