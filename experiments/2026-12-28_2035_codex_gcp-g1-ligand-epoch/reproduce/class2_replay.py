"""Compare validation rank, posterior starts and energetic readouts across G1 checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from class2_coverage import HOME, TAG, affinity_pool, require, verify
from compare_external import RESULTS, load_checkpoint, panel, rho, stats
from presto.data.hitlist_v2_loader import extract_nonoverlapping_val_observations
from presto.data.modular import observation_target
from presto.models.presto_v8 import PrestoV8, PrestoV8Config


def ranks(y, pred, groups):
    """Within-group Spearman analogue with centered fractional ranks, pooled over groups."""
    blocks = []
    for k in np.unique(groups):
        mask = groups == k
        if mask.sum() >= 3 and np.ptp(y[mask]) > 0:
            blocks.append([(rankdata(v[mask]) - 0.5) / mask.sum() - 0.5 for v in (y, pred)])
    if not blocks:
        return None
    return float(np.corrcoef(np.concatenate(blocks, axis=1))[0, 1])


def read_panel(root):
    verify(root, 9)
    cur = affinity_pool(root, 'validation')
    flags = json.loads((RESULTS / 'class2-flags.json').read_text())
    filtered = extract_nonoverlapping_val_observations(cur, excluded_tool_tags=(TAG,))
    require([r.observation_id for r in filtered] == [r['id'] for r in flags], 'Panel drift')
    keep = np.array([r.qualifier == '=' for r in filtered])
    masks = {k: np.array([r[k] for r in flags])[keep] for k in ('pair', 'peptide', 'shared9')}
    rows = [r for r in filtered if r.qualifier == '=']
    ic50 = np.array([r.endpoint == 'ic50' for r in rows])
    return rows, dict(
        all=np.ones(len(rows), bool),
        novel_pair=~masks['pair'],
        novel_peptide=~masks['peptide'],
        novel_ninemer=~masks['shared9'],
        novel_ic50=ic50 & ~masks['peptide'],
    )


@torch.inference_mode()
def predict(model, rows):
    result = []
    for offset in range(0, len(rows), 64):
        batch = rows[offset : offset + 64]
        b = model.forward_batch(batch, compute_receptors=False)
        require(min(b['row_best_q0']) >= 0, 'Missing binding output')
        q = b['q0']
        ri = q['reg_info']
        for i, choice in enumerate(b['row_best_q0']):
            ix = b['cand_pair_ids'][choice]
            mask = ri['cand_pair_ids'] == ix
            prob = ri['cand_probs'][mask].float().numpy()
            start = ri['cand_starts'][mask].numpy()
            require(abs(prob.sum() - 1) < 1e-5, 'Invalid register posterior')
            marginal = np.bincount(start, weights=prob)
            result.append(
                [
                    float(b['primary_values'][i]),
                    float(q['log10_kd'][ix]),
                    float(q['boltzmann_fe'][ix]),
                    start[np.argmax(prob)],
                    np.argmax(marginal),
                    marginal.max(),
                    float(ri['reg_norm_entropy'][ix]),
                ]
            )
    values = np.array(result)
    require(np.isfinite(values).all(), 'Nonfinite replay')
    return values.T


def replay(path, canonical, native, data, masks):
    ck, sha = load_checkpoint(path)
    step = ck['step']
    model = PrestoV8(PrestoV8Config(**ck['model_config']))
    model.load_state_dict(ck['model_state_dict'], strict=True)
    loading = model.load_state_dict(ck['ema_state_dict']['shadow'], strict=False)
    require(
        not loading.unexpected_keys
        and not set(loading.missing_keys)
        & {k for k, p in model.named_parameters() if p.requires_grad},
        'EMA mismatch',
    )
    model.eval()
    assay, kd, energy, top, start, mass, entropy = predict(model, canonical)
    y = np.array([observation_target(r) for r in canonical])
    sel = data['class_id'] == 'II'
    cache = np.load(RESULTS / f'external-{step:05d}.npz', allow_pickle=False)
    np.testing.assert_allclose(y, cache['measured_log10_nm'][sel])
    np.testing.assert_allclose(assay, cache['assay'][sel], atol=1e-5)
    native_y = np.array([observation_target(r) for r in native])
    native_pred = predict(model, native)[0]
    doc: dict = dict(
        step=step,
        sha256=sha,
        test_accessed=False,
        coupled=model.config.coupled_boltzmann_kd,
        bound=model.config.boltzmann_kd_residual_bound,
        native={k: stats(native_y[m], native_pred[m]) for k, m in masks.items()},
        canonical={},
        median_start_mass=float(np.median(mass)),
        median_entropy=float(np.median(entropy)),
        top_vs_marginal=float(np.mean(top == start)),
    )
    pep = data['peptide_cluster'][sel]
    allele = data['allele'][sel]
    scores = dict(assay=assay, kd=kd, reference=data['NetMHCIIpan43_BA'], energy=energy)
    if model.config.coupled_boltzmann_kd and model.config.boltzmann_kd_residual_bound == 0:
        scores['readout'] = kd - energy
    for key, x in scores.items():
        doc['canonical'][key] = dict(
            rho=rho(y, x),
            within_allele=ranks(y, x, allele),
            within_peptide=ranks(y, x, pep),
            sd=float(x.std()),
        )
    doc['mass_quartiles'] = []
    for idx in np.array_split(np.argsort(mass), 4):
        doc['mass_quartiles'].append(
            dict(
                n=len(idx),
                mass=float(mass[idx].mean()),
                error=float(np.mean(abs(y[idx] - assay[idx]))),
                rho=rho(y[idx], assay[idx]),
            )
        )
    np.savez_compressed(
        RESULTS / f'placement-{step:05d}.npz',
        row_index=data['row_index'][sel],
        top=top,
        start=start,
        mass=mass,
        entropy=entropy,
        energy=energy,
        native_y=native_y,
        native_pred=native_pred,
        **masks,
    )
    for prev in sorted(RESULTS.glob('placement-*.npz')):
        n = int(prev.stem.split('-')[1])
        if n >= step:
            continue
        with np.load(prev, allow_pickle=False) as z:
            np.testing.assert_array_equal(z['row_index'], data['row_index'][sel])
            np.testing.assert_allclose(z['native_y'], native_y)
            doc.setdefault('vs_previous', {})[str(n)] = dict(
                start_agreement=float(np.mean(start == z['start'])),
                top_agreement=float(np.mean(top == z['top'])),
            )
    (RESULTS / f'placement-{step:05d}.json').write_text(
        json.dumps(doc, indent=2, allow_nan=False) + '\n'
    )
    print(step, doc['canonical'], flush=True)
    print(
        {k: (v['n'], round(v['spearman'], 3)) for k, v in doc['native'].items()},
        doc.get('vs_previous'),
        flush=True,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--current', type=Path, default=HOME / 'releases/v16')
    parser.add_argument('snapshots', nargs='+', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    entries, ref = panel()
    subset = [r for r in entries if r.mhc[0].mhc_class == 'II']
    valid, masks = read_panel(args.current)
    for file in sorted(args.snapshots):
        replay(file, subset, valid, ref, masks)
