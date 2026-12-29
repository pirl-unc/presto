"""Generate ledgers from complete matched trajectories. No checkpoint selection."""

import csv
from itertools import combinations
from sklearn.metrics import roc_auc_score
import json
import numpy as np
from scipy.stats import spearmanr
from settings import RESULT, HERE, save, sha
from metrics import (
    data,
    macro,
    interaction,
    score,
    direct_loss,
    paired_rank,
    bounds,
    resample_weights,
    CONTRASTS,
)

ARMS = json.loads((HERE / 'launch.json').read_text())['arms']
STEPS = (250, 400, 450, 500)


def table(name, rows):
    with (RESULT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def verify():
    audit = json.loads((RESULT / 'audit.json').read_text())
    schedule = np.load(RESULT / 'schedule.npz')
    logs = {}
    array = np.load(RESULT / 'C0-array.npz')
    for arm in ARMS:
        rec = json.loads((RESULT / f'{arm}.json').read_text())
        logs[arm] = rec
        which = 'dispersed' if arm == 'C0' else 'grouped'
        assert rec['arm'] == arm and rec['device'] == logs['C0']['device'] and rec['seed'] == 42
        assert (
            rec['step'] == 500 and rec['draws'] == audit[which] and rec['inputs'] == audit['inputs']
        )
        assert rec['initialization'] == logs['C0']['initialization']
        if RESULT.name in ('scratch', 'warm'):
            assert rec['device'] == 'cuda'
            warm = json.loads((HERE / 'gpu-package.json').read_text())['file_hashes']['ema.pt']
            assert rec['initialization'] == ('scratch' if RESULT.name == 'scratch' else warm)
        np.testing.assert_allclose(rec['init'], logs['C0']['init'], rtol=1e-6, atol=1e-6)
        assert rec['params'] == logs['C0']['params']
        assert rec['draws']['multiset'] == logs['C0']['draws']['multiset']
        history = np.array(rec['history'])
        assert np.isfinite(history).all() and history.shape == (500, 7)
        np.testing.assert_array_equal(history[:, 0], np.arange(1, 501))
        np.testing.assert_array_equal(history[:, 1], np.array(logs['C0']['history'])[:, 1])
        np.testing.assert_allclose(
            history[:, 2], history[:, 3:6] @ np.array([1, 0.20, 0.15]), rtol=1e-6
        )
        assert schedule[which].shape == (500, 32)
        for step in STEPS:
            with np.load(RESULT / f'{arm}-{step:03}.npz') as recorded:
                for key in ['assay', 'log_variance', 'canonical']:
                    assert recorded[key].shape == (2015,) and np.isfinite(recorded[key]).all()
        hold = np.load(RESULT / f'{arm}-array.npz')
        for key in ('ids', 'target'):
            np.testing.assert_array_equal(hold[key], array[key])
        assert len(np.intersect1d(hold['ids'], schedule[which])) == 0
    return logs


def deltas(which, values):
    pairs = []
    for new, ctrl in CONTRASTS:
        out = bounds(values[:, ARMS.index(new)] - values[:, ARMS.index(ctrl)])
        pairs.append(dict(metric=which, arm=new, control=ctrl, **out))
    return pairs


def comparisons(a, pred):
    vals = []
    parent = []

    def paired(name, vectors):
        vals.extend(deltas(name, vectors))
        if RESULT.name == 'warm':
            for idx, arm in enumerate(ARMS):
                stats = bounds(vectors[:, idx] - vectors[:, -1])
                parent.append(dict(metric=name, arm=arm, control='frozen_G1_500', **stats))

    for tag in ('filtered_II', 'historical_I'):
        m = a['group'] == tag
        sub = {k: t[m] for k, t in a.items()}
        values = np.column_stack([sub['target'], pred[m], sub['g1_at_500']])
        w = resample_weights(sub['family'])
        if tag == 'filtered_II':
            est, n = macro(sub, values, w)
            assert n == 13
            paired('primary_macro_II', est)
            err2 = (values[:, 1:] - values[:, :1]) ** 2
            paired('filtered_rmse_II', np.sqrt(w @ err2 / w.sum(axis=1, keepdims=True)))
        else:
            paired('historical_pooled_I', paired_rank(values, w))
    if parent:
        table('vs-initial.csv', parent)
    table('contrasts.csv', vals)
    return vals


def evaluate(a, predictions, labels, logs):
    values = np.column_stack([a['target'], *[p['assay'] for p in predictions]])
    diagnostic = interaction(a, values)
    estimates = []
    for tag in np.unique(a['group']):
        ix = a['group'] == tag
        sub = {k: t[ix] for k, t in a.items()}
        macros, n = macro(sub, values[ix], np.ones((1, int(ix.sum()))))
        for i, ((arm, step), p) in enumerate(zip(labels, predictions, strict=True)):
            y = sub['target']
            x = p['assay'][ix]
            stats = score(y, x)
            if arm in logs:
                assert abs(stats['rho'] - logs[arm]['validation'][str(step)][tag]) < 1e-8
                loss = float(direct_loss(y, x, p['log_variance'][ix]))
                canonical = float(spearmanr(y, p['canonical'][ix]).statistic)
            else:
                loss = canonical = None
            estimates.append(
                dict(
                    arm=arm,
                    step=step,
                    group=str(tag),
                    macro=float(macros[0, i]),
                    alleles=n,
                    loss=loss,
                    canonical_rho=canonical,
                    **stats,
                )
            )
    return estimates, diagnostic


def array_auc(target, scores):
    """Equal weight per allele pair. Constant allele and peptide effects cancel."""
    values = []
    for i, j in combinations(range(target.shape[1]), 2):
        discordant = target[:, i] != target[:, j]
        sign = target[discordant, i]
        gap = scores[discordant, i] - scores[discordant, j]
        assert len(np.unique(sign)) == 2
        values.append(float(roc_auc_score(sign, gap)))
    return float(np.mean(values))


def main():
    logs = verify()
    a = data()
    labels = [(arm, step) for arm in ARMS for step in STEPS] + [
        ('external', 0),
        ('joint_G1', 500),
        ('historical_G1', 2972),
    ]
    predictions = [dict(np.load(RESULT / f'{arm}-{step:03}.npz')) for arm, step in labels[:-3]]
    predictions.extend(
        [{'assay': a['reference']}, {'assay': a['g1_at_500']}, {'assay': a['old_g1']}]
    )
    if RESULT.name == 'warm':
        g1 = a['g1_at_500']
        np.testing.assert_allclose(logs['C0']['init'], np.r_[g1[:3], g1[-3:]], atol=1e-4, rtol=1e-5)
    estimates, diagnostic = evaluate(a, predictions, labels, logs)
    table('metrics.csv', estimates)
    table(
        'interactions.csv',
        [dict(arm=arm, step=step, **d) for (arm, step), d in zip(labels, diagnostic, strict=True)],
    )
    final = np.column_stack([predictions[labels.index((arm, 500))]['assay'] for arm in ARMS])
    changes = comparisons(a, final)
    summary = []
    course = []
    for arm in ARMS:
        hist = np.array(logs[arm]['history'])
        arr = json.loads((RESULT / f'{arm}-array.json').read_text())
        held = np.load(RESULT / f'{arm}-array.npz')
        fit = json.loads((RESULT / f'{arm}-fit.json').read_text())
        for step in STEPS:
            by_tag = {v['group']: v for v in estimates if v['arm'] == arm and v['step'] == step}
            sub = by_tag['filtered_II']
            course.append(
                dict(
                    arm=arm,
                    step=step,
                    draws=step * 32,
                    macro=sub['macro'],
                    pooled=sub['rho'],
                    rmse=sub['rmse'],
                    historical_I=by_tag['historical_I']['rho'],
                    historical_II=by_tag['historical_II']['rho'],
                    **diagnostic[labels.index((arm, step))],
                )
            )
        late = [x for x in course if x['arm'] == arm and x['step'] >= 400]
        last = late[-1]
        summary.append(
            dict(
                **last,
                median_macro=float(np.median([x['macro'] for x in late])),
                median_II=float(np.median([x['historical_II'] for x in late])),
                median_I=float(np.median([x['historical_I'] for x in late])),
                train_I=fit['I']['rho'],
                train_II=fit['II']['rho'],
                replay_error=fit['max_abs_error'],
                array_pair_auc=array_auc(held['target'], held['score']),
                canonical_pair_auc=array_auc(held['target'], -held['canonical']),
                preference=arr['call']['preference'],
                canonical_preference=arr['canonical_preference'],
                auprc_array=arr['call']['auprc'],
                brier_array=arr['call']['brier'],
                elapsed_seconds=logs[arm]['seconds'],
                training_seconds=logs[arm]['train_seconds'],
                peak_reserved_bytes=logs[arm].get('peak_reserved_bytes'),
                peak_allocated_bytes=logs[arm].get('peak_allocated_bytes'),
                mean_first50_direct=float(hist[:50, 3].mean()),
                mean_last50_direct=float(hist[-50:, 3].mean()),
                median_preclip_norm=float(np.median(hist[:, 6])),
                clipped_fraction=float((hist[:, 6] > 1).mean()),
            )
        )
    table('step500.csv', summary)
    table('trajectory.csv', course)
    save(
        RESULT / 'summary.json',
        dict(
            step500=summary,
            contrasts=changes,
            reference=[x for x in estimates if x['arm'] not in ARMS],
            test_accessed=False,
            blind_accessed=False,
            device=logs['C0']['device'],
            initialization=logs['C0']['initialization'],
            seconds=sum(r['elapsed_seconds'] for r in summary),
            seed=42,
        ),
    )
    save(RESULT / 'hashes.json', {p.name: sha(p) for p in sorted(RESULT.glob('*.npz'))})
    for r in summary:
        print(
            r['arm'],
            *[
                round(float(r[k]), 4)
                for k in (
                    'macro',
                    'median_macro',
                    'pooled',
                    'rmse',
                    'historical_I',
                    'interaction',
                    'preference',
                )
            ],
        )


if __name__ == '__main__':
    main()
