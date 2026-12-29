"""Family-paired uncertainty and IC50 and interaction metrics on frozen predictions."""

import runpy
import json
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from settings import BASE, RESULT, sha

PREVIOUS = BASE.parent / '2026-12-29_1237_codex_register-and-affinity-learning' / 'reproduce'
REFERENCE = (
    BASE.parent / '2026-12-28_0907_codex_longer-register-comparison/results/learning-audit.npz'
)
RESAMPLES = 4000
CONTRASTS = [('C1', 'C0'), ('C2', 'C1'), ('C3', 'C1'), ('C4', 'C1'), ('C5', 'C4')]


def data():
    a = dict(np.load(RESULT / 'validation.npz'))
    a.update(np.load(RESULT / 'families.npz'))
    old = np.load(BASE / 'results/placement-02972.npz')
    ref = np.load(BASE / 'results/class2-reference.npz')
    keep = (
        ref['novel_public']
        & old['novel_ninemer']
        & np.isfinite(ref['reference_log10_nm'])
        & old['novel_ic50']
    )
    assert sha(REFERENCE) == json.loads((PREVIOUS / 'launch.json').read_text())['reference_sha256']
    orig = np.load(REFERENCE)
    np.testing.assert_allclose(a['target'], np.r_[orig['measured_log10_nm'], old['native_y'][keep]])
    np.testing.assert_array_equal(a['group'][:1339], np.char.add('historical_', orig['class_id']))
    external = np.full(len(a['target']), np.nan)
    for tag, name in [
        ('historical_I', 'MHCflurry25_BA_neglog10'),
        ('historical_II', 'NetMHCIIpan43_BA'),
    ]:
        external[a['group'] == tag] = orig[name]
    external[a['group'] == 'filtered_II'] = ref['reference_log10_nm'][keep]
    assert np.isfinite(external).all()
    earlier = np.load(BASE / 'results/placement-00500.npz')
    compare = np.load(BASE / 'results/external-00500.npz')
    np.testing.assert_array_equal(compare['row_index'], orig['row_index'])
    np.testing.assert_allclose(earlier['native_y'], old['native_y'])
    a['g1_at_500'] = np.r_[compare['assay'], earlier['native_pred'][keep]]
    a['reference'] = external
    return a


def direct_loss(y, pred, lv):
    # Same beta=.5, beta_nll=.5 and clipping as heteroscedastic_tobit_loss on exact measurements.
    lv = lv.clip(-2, 2)
    gap = np.abs(y - pred)
    error = np.where(gap < 0.5, gap**2, gap - 0.25)
    return np.mean(np.exp(0.5 * lv) * (0.5 * np.exp(-lv) * error + 0.5 * lv + 0.5))


def score(y, x):
    y_bin = y <= np.log10(500)
    x_bin = x <= np.log10(500)
    return dict(
        n=len(x),
        positive=int(y_bin.sum()),
        rho=float(spearmanr(y, x).statistic),
        pearson=float(np.corrcoef(y, x)[0, 1]),
        rmse=float(np.mean((x - y) ** 2) ** 0.5),
        bias=float(np.mean(x - y)),
        accuracy=float(accuracy_score(y_bin, x_bin)),
        balanced_accuracy=float(balanced_accuracy_score(y_bin, x_bin)),
        precision=float(precision_score(y_bin, x_bin, zero_division=0)),
        recall=float(recall_score(y_bin, x_bin, zero_division=0)),
        f1=float(f1_score(y_bin, x_bin, zero_division=0)),
        auroc=float(roc_auc_score(y_bin, -x)),
        auprc=float(average_precision_score(y_bin, -x)),
    )


def resample_weights(family):
    names, idx = np.unique(family, return_inverse=True)
    n = len(names)
    w = np.random.default_rng(42).multinomial(n, np.ones(n) / n, RESAMPLES)
    return np.vstack([np.ones(n), w])[:, idx]


def cells(a, values):
    # Keep independent studies and detectors distinct. Duplicate measurements share family weights.
    keys = np.stack(
        [a['allele'], a['cluster'], a['study'], np.unique(a['method'], return_inverse=True)[1]],
        axis=1,
    )
    _, ix, group, count = np.unique(
        keys, axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    reduced = values[ix].copy()
    for i in np.flatnonzero(count > 1):
        rows = group == i
        assert len(set(a['family'][rows])) == 1
        reduced[i] = np.median(values[rows], axis=0)
    return ix, reduced


def weighted_ranks(x, w):
    """Centered midranks of the actually resampled rows including tie multiplicity."""
    unique, inv = np.unique(x, return_inverse=True)
    order = np.argsort(inv)
    starts = np.searchsorted(inv[order], np.arange(len(unique)))
    counts = np.add.reduceat(w[:, order], starts, axis=1)
    mid = np.cumsum(counts, axis=1) - 0.5 * counts
    return mid[:, inv] - 0.5 * w.sum(axis=1, keepdims=True)


def paired_rank(values, w):
    """Return weighted Spearman against column zero for each resample and prediction."""
    y = weighted_ranks(values[:, 0], w)
    wy = w * y
    vy = (wy * y).sum(axis=1)
    out = []
    for x in values[:, 1:].T:
        r = weighted_ranks(x, w)
        with np.errstate(invalid='ignore', divide='ignore'):
            out.append((wy * r).sum(axis=1) / np.sqrt(vy * (w * r * r).sum(axis=1)))
    return np.stack(out, axis=1)


def macro(a, values, w):
    ix, reduced = cells(a, values)
    groups = a['allele'][ix]
    rhos = []
    for allele in np.unique(groups):
        mask = groups == allele
        chosen = ix[mask]
        if len(np.unique(a['cluster'][chosen])) < 10 or np.ptp(reduced[mask, 0]) == 0:
            continue
        rhos.append(paired_rank(reduced[mask], w[:, chosen]))
    stack = np.stack(rhos, axis=0)
    # A degenerate draw should never change the predeclared list of alleles.
    return np.mean(stack, axis=0), len(stack)


def bounds(delta):
    valid = delta[1:][np.isfinite(delta[1:])]
    assert len(valid) >= 0.95 * RESAMPLES and np.isfinite(delta[0])
    lo99, lo, hi, hi99 = np.quantile(valid, [0.005, 0.025, 0.975, 0.995])
    return dict(
        delta=float(delta[0]),
        lo95=float(lo),
        hi95=float(hi),
        lo99=float(lo99),
        hi99=float(hi99),
        valid=len(valid),
    )


def interaction(a, values):
    """Identical four-cell support to the preceding historical diagnostic."""
    ops = runpy.run_path(str(PREVIOUS / 'compare.py'))
    original = np.load(REFERENCE)
    panels = np.load(PREVIOUS / 'study.npz')
    np.testing.assert_array_equal(panels['row'], original['row_index'])
    np.testing.assert_allclose(values[:1339, 0], a['target'][:1339])
    sel = panels['study'] == 'pmid:15749848'
    grid = ops['panels'](values[:1339][sel], panels['peptide'][sel], original['allele'][sel])
    d, i, j, _ = ops['rectangles'](grid)
    assert len(d) == 164298 and len(set(i) | set(j)) == 120
    ok = np.abs(d[:, 0]) > 1e-10
    return [
        dict(
            interaction=ops['pcor'](d[:, 0], p),
            sign=float(np.mean((p[ok] * d[ok, 0] > 0) + 0.5 * (p[ok] == 0))),
        )
        for p in d[:, 1:].T
    ]
