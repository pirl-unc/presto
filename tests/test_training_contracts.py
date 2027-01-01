"""Deterministic parity at the sampler, forward and chunk boundaries."""

import random
from typing import Any

import pytest
import torch

from presto.data.arrow_pool import CyclicDeckRegistry, SqrtStratifiedSampler
from presto.data.modular import Observation
from presto.models.batch_outputs import GroupedReadouts
from presto.training.losses import (
    _build_v8_plan,
    _pack_v8_atomic_microbatches,
    compute_training_chunk,
    compute_v8_fast_peptide_ms_loss,
)
from presto.training.runner_allocation import AffinityStream, Class2Cohort


def test_grouped_readouts_reorder_both_fields_and_preserve_gradients():
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    output = GroupedReadouts()
    output.add([2, 0], x[:2], -x[:2])
    output.add([1], x[2:], -x[2:])
    fields = output.finish(3, dtype=x.dtype)
    assert fields["primary_mu"].tolist() == [2, 3, 1]
    assert fields["primary_log_var"].tolist() == [-2, -3, -1]
    weights = torch.tensor([1.0, 2.0, 3.0])
    (fields["primary_mu"] * weights + fields["primary_log_var"]).sum().backward()
    assert x.grad is not None and x.grad.tolist() == [2, 0, 1]
    broken = GroupedReadouts()
    broken.add([0, 1, 2], x[:, None], x)
    with pytest.raises(ValueError, match="lengths"):
        broken.finish(3, dtype=x.dtype)


def test_draw_order_and_resumed_curriculum_decks():
    short: Any = [1, 2]
    long: Any = [3, 4, 5, 6, 7, 8]
    both = short + long
    pool = Class2Cohort("mono", both, short, long, None)
    rng = random.Random(191)
    ref = random.Random(191)

    def draw(step, decks=None):
        return pool.draw(rng, 8, curriculum=True, step=step, steps=100, decks=decks)

    for step, count in [(0, 5), (40, 2), (99, 2)]:
        assert draw(step) == [ref.choice(short if i < count else long) for i in range(8)]
    decks = CyclicDeckRegistry(seed=23)
    draw(15, decks)
    saved = decks.state_dict()
    resumed = CyclicDeckRegistry()
    resumed.load_state_dict(saved)
    expected = decks.draw(short, 4, name="elut_ii_curric/mono_short")
    expected += decks.draw(long, 4, name="elut_ii_curric/mono_long")
    assert draw(15, resumed) == expected
    samplers = {
        f"all_{key}": SqrtStratifiedSampler([v], seed=2)
        for key, v in (("short", short), ("long", long), ("any", both))
    }
    stratified = Class2Cohort("all", both, short, long, samplers)
    observed = stratified.draw(rng, 8, curriculum=True, step=40, steps=100, decks=None)
    assert sorted(observed[:2]) == short and sorted(observed[2:]) == long
    stream = AffinityStream("a", "test", both, None)
    assert stream.draw(rng, 0, None) == []
    assert sorted(stream.draw(rng, 100, None)) == both


class FixedScores:
    """Expose logits directly to isolate normalization and gradient paths."""

    def __init__(self):
        self.scores = torch.tensor([0.5, 2.5, -0.5, 3.0, 4.0, 6.0], requires_grad=True)

    def forward_batch(self, rows, **kwargs):
        mu = self.scores[[int(row.observation_id) for row in rows]]
        return {
            "primary_mu": mu,
            "primary_log_var": torch.zeros_like(mu),
            "dock_unique": {},
            "row_best_q0": [-1] * len(rows),
            "cand_mhc4d_ids": [],
        }

    forward_peptide_ms_batch = forward_batch


def _ms_rows(targets, endpoint="ms_quantity:retention_time"):
    return [
        Observation(
            observation_id=str(i),
            source=f"run{i // 3}",
            peptide="AAAA",
            mhc=(),
            endpoint=endpoint,
            value=v,
            unit="binary" if endpoint == "ms_response" else "min",
        )
        for i, v in enumerate(targets)
    ]


def test_two_rt_rows_do_not_dilute_other_losses():
    assert "ms_detect" not in _build_v8_plan(_ms_rows([1.0, 2.0])).family_weights


def test_constant_group_changes_neither_ms_loss_nor_gradient():
    model: Any = FixedScores()
    rows = _ms_rows([1.0, 3.0, 2.0, 5.0, 5.0, 5.0])
    plan = _build_v8_plan(rows)
    expected = compute_training_chunk(model, rows[:3], _build_v8_plan(rows[:3])).loss
    full = compute_training_chunk(model, rows, plan).loss
    fast, _ = compute_v8_fast_peptide_ms_loss(model, rows)
    assert fast is not None
    chunks = _pack_v8_atomic_microbatches(rows, max_rows=3)
    assert len(chunks) == 2
    split = torch.stack([compute_training_chunk(model, chunk, plan).loss for chunk in chunks]).sum()
    grad = torch.autograd.grad(expected, model.scores)[0]
    for actual in (full, fast, split):
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, model.scores)[0], grad)


def test_prepared_inputs_reject_stale_labels_or_different_row_order():
    from dataclasses import replace
    from presto.data.tensor_batch import collate_observations_to_v8_batch
    from presto.models.presto import Presto, PrestoConfig

    model = Presto(PrestoConfig.from_flat(d_model=48, n_heads=4, d_ff=96, n_layers=1)).eval()
    rows = _ms_rows([1.0, 2.0, 3.0])
    packed = collate_observations_to_v8_batch(rows, model, training=False)
    packed.require_rows(list(rows))
    for bad in (rows[::-1], rows[:1], [], [replace(rows[0], value=7.0), *rows[1:]]):
        for forward in (model.forward_batch, model.forward_peptide_ms_batch):
            with pytest.raises(ValueError, match="input rows"):
                forward(bad, collated=packed)


def test_shared_weights_normalize_only_active_tasks():
    from presto.training.losses import _family_weights

    assert _family_weights([], None) == {}
    assert _family_weights(["a", "b"], None) == {"a": 0.5, "b": 0.5}
    assert _family_weights(["a", "b", "c", "d"], {"a": 1, "b": 3, "extra": 8}) == {
        "a": 0.25,
        "b": 0.75,
        "c": 0.125,
        "d": 0.125,
    }


def test_ms_intensity_supervision_is_the_same_in_fast_and_main_batches():
    from dataclasses import replace

    model: Any = FixedScores()
    rows = _ms_rows([1.0, 0.0, 1.0], "ms_response")
    annotated = [
        replace(row, provenance={"ms1_intensity_z": v})
        for row, v in zip(rows, [0.2, 0.1, 0.8], strict=True)
    ]
    full = compute_training_chunk(model, annotated, _build_v8_plan(annotated)).loss
    fast, _ = compute_v8_fast_peptide_ms_loss(model, annotated)
    detect_only, _ = compute_v8_fast_peptide_ms_loss(model, rows)
    assert fast is not None and detect_only is not None
    assert fast > detect_only
    torch.testing.assert_close(fast, full)
    torch.testing.assert_close(
        torch.autograd.grad(fast, model.scores)[0], torch.autograd.grad(full, model.scores)[0]
    )
