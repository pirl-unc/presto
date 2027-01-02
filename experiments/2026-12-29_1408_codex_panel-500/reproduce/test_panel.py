"""Algebra, schedule, uncertainty and numerical regression tests for the matched panel study."""

import sys
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import pytest
from scipy.stats import spearmanr
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import direct_loss, paired_rank, data, resample_weights, macro, interaction
from settings import RESULT
from audit import components
from array_check import metrics
from design import ARMS, STEPS, BLOCK, contrast, cost, loss


@pytest.mark.parametrize('arm', ['C2', 'C3'])
def test_quartets_cancel_additive_effects_and_respect_order(arm):
    values = torch.arange(16, dtype=torch.float64).reshape(2, 4, 2) ** 2
    a = torch.tensor([1.5, -0.75])
    b = torch.tensor([4, -2, 1, 3]).reshape(4, 1)
    out = contrast(values.flatten(), arm)
    torch.testing.assert_close(out, contrast((values + a + b).flatten(), arm))
    torch.testing.assert_close(-out, contrast(values.flip(-1).flatten(), arm))
    assert cost(out, out) < cost(-out, out)
    if arm == 'C3':
        other = contrast(values[:, [2, 0, 3, 1]].flatten(), arm)
        torch.testing.assert_close(cost(out * 2, out), cost(other * 2, other))
        assert out.shape == (2, 6)
    else:
        assert out.shape == (2, 2)


def test_contrast_gradients_reject_additive_bias():
    vals = torch.randn(16, requires_grad=True)
    for arm in ['C2', 'C3']:
        d = torch.autograd.grad(contrast(vals, arm).square().mean(), vals)[0].reshape(2, 4, 2)
        assert d.abs().max() > 0
        torch.testing.assert_close(d.sum(1), torch.zeros(2, 2), atol=1e-6, rtol=0)
        torch.testing.assert_close(d.sum(2), torch.zeros(2, 4), atol=1e-6, rtol=0)


def test_actual_draw_schedule():
    z = np.load(RESULT / 'schedule.npz')
    a, b = z['dispersed'], z['grouped']
    assert len(a) == len(b) == STEPS == 500
    assert len(np.unique(b[:, :24])) == 5241 and len(np.unique(b[:, 24:])) == 3495
    np.testing.assert_array_equal(a[:, 16:], b[:, 16:])
    assert not np.array_equal(a, b)
    for start in range(0, STEPS, BLOCK):
        for k in [0, 8]:
            ix = np.s_[start : start + BLOCK, k : k + 8]
            assert Counter(map(tuple, a[ix].reshape(-1, 2))) == Counter(
                map(tuple, b[ix].reshape(-1, 2))
            )


@pytest.mark.parametrize('arm', ARMS)
def test_prediction_paths(arm):
    y = torch.cat(
        [torch.linspace(0.3, 4.5, 24), torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0])]
    )
    pred = torch.zeros(32, requires_grad=True)
    lv = torch.zeros_like(pred, requires_grad=True)
    kd = torch.full_like(pred, 2.5, requires_grad=True)
    params = torch.zeros(2, requires_grad=True)
    total, parts = loss(arm, pred, lv, kd, y, params)
    total.backward()
    assert total.isfinite() and parts.isfinite().all()
    assert pred.grad is not None and lv.grad is not None and kd.grad is not None
    assert pred.grad[:24].abs().sum() > 0
    assert lv.grad[24:].count_nonzero() == 0
    if arm in ('C4', 'C5'):
        assert pred.grad[24:].count_nonzero() == 0
        assert torch.all((y[24:] - 0.5) * kd.grad[24:] > 0)
        assert params.grad is not None
        assert params.grad.abs().sum() > 0
    else:
        assert pred.grad[24:].count_nonzero() == 8
        assert kd.grad[24:].count_nonzero() == 0
        assert params.grad is None


def test_conditional_binary_orientation():
    y = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0])
    target = torch.cat([torch.ones(24), y])
    kd = 4 - 2 * target
    params = torch.zeros(2)
    _, parts = loss('C5', kd, kd, kd, target, params)
    p = 1 / (0.2 + F.softplus(params[1]))
    torch.testing.assert_close(parts[-1], 0.75 * F.softplus(-p) + 0.25 * F.softplus(-4 * p))
    _, rev = loss('C5', kd, kd, 6 - kd, target, params)
    assert parts[-1] < rev[-1]


def test_direct_metric_matches_production():
    from presto.training.train_v8 import heteroscedastic_tobit_loss

    x = torch.linspace(-1, 1, 10)
    lv = 4 * x
    y = 0.5 - x
    expected = heteroscedastic_tobit_loss(x, lv, y, torch.zeros_like(x)).mean()
    assert np.isclose(direct_loss(y.numpy(), x.numpy(), lv.numpy()), expected.item())


def test_family_bootstrap_midrank_and_duplicates():
    w = np.array([[1, 1, 1, 1, 1], [3, 1, 0, 3, 0], [1, 2, 3, 0, 2]], dtype=float)
    vals = np.array([[1, 5, 2], [1, 2, 2], [2, 2, 3], [3, 4, 4], [4, 5, 2]])
    r = paired_rank(vals, w)
    for row, est in zip(w, r, strict=True):
        expanded = np.repeat(vals, row.astype(int), axis=0)
        for col in (1, 2):
            assert np.isclose(est[col - 1], spearmanr(expanded[:, 0], expanded[:, col]).statistic)
    weights = resample_weights(np.array([3, 3, 7, 8]))
    np.testing.assert_array_equal(weights[:, 0], weights[:, 1])
    assert weights.shape == (4001, 4)


def test_transitive_family_membership():
    comp = components(['012345678', '123456789', '234567890', 'abcdefgh'])
    assert comp[0] == comp[1] == comp[2] != comp[3]


def test_array_order_convention():
    y = np.array([[1, 0, 1, 0], [0, 0, 1, 0]])
    assert metrics(y, y)['preference'] == 1
    assert metrics(1 - y, y)['preference'] == 0
    assert metrics(np.zeros_like(y), y)['preference'] == 0.5


def test_prior_diagnostics_match():
    a = data()
    values = np.column_stack([a['target'], a['old_g1']])
    assert abs(interaction(a, values)[0]['interaction'] - 0.59479809) < 1e-6
    sel = a['group'] == 'filtered_II'
    s = {k: v[sel] for k, v in a.items()}
    result, n = macro(s, values[sel], np.ones((1, sum(sel))))
    assert n == 13 and np.isclose(result[0, 0], 0.46874938)
    assert len(set(s['family'])) == 98


def test_opposing_binary_panels_reject_additive_effects():
    from summarize import array_auc

    calls = np.eye(4)
    offsets = np.arange(4)[None, :] * 20 + np.arange(4)[:, None] * 10
    assert array_auc(calls, calls + offsets) == 1
    assert array_auc(calls, offsets) == 0.5
    assert array_auc(calls, offsets - calls) == 0
