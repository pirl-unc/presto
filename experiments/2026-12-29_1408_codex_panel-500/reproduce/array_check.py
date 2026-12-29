"""Same-array diagnostic on undrawn, family-disjoint discordant peptides."""

import argparse
from collections import defaultdict
import hashlib
import json
import pickle
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from design import ARMS
from binding import model, predict
from settings import RESULT, WORK, save, sha


def holdback(rows, drawn):
    by_peptide = defaultdict(list)
    train = {rows[int(i)].peptide.replace("I", "L") for i in np.unique(drawn)}
    seen = {p[j : j + 8] for p in train for j in range(len(p) - 7)}
    for i, row in enumerate(rows):
        if row.endpoint == 'qualitative_binding':
            by_peptide[row.peptide].append(i)
    ids = []
    selected = set()
    for p in sorted(by_peptide, key=lambda p: hashlib.sha256(p.encode()).digest()):
        seq = p.replace('I', 'L')
        if (
            seq in train
            or seq in selected
            or any(seq[j : j + 8] in seen for j in range(len(seq) - 7))
        ):
            continue
        cell = by_peptide[p]
        assert len(cell) == 4 and 0 < sum(rows[i].value for i in cell) < 4
        ids.extend(cell)
        selected.add(seq)
        if len(selected) == 512:
            break
    assert ids and not set(ids).intersection(drawn.ravel())
    return np.array(ids)


def metrics(score, target):
    assert target.shape == score.shape
    score = score.astype(np.float64)
    p = 1 / (1 + np.exp(-score))
    valid = target[:, :, None] > target[:, None, :]
    diff = score[:, :, None] - score[:, None, :]
    fraction = (((diff > 0) + 0.5 * (diff == 0)) * valid).sum((1, 2)) / valid.sum((1, 2))
    return dict(
        peptides=len(score),
        positive=int(target.sum()),
        rows=int(target.size),
        preference=float(fraction.mean()),
        auroc=float(roc_auc_score(target.ravel(), score.ravel())),
        auprc=float(average_precision_score(target.ravel(), score.ravel())),
        brier=float(((p - target) ** 2).mean()),
        log_loss=float((np.logaddexp(0, score) - score * target).mean()),
    )


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=('cpu', 'cuda'), default='cpu')
    ap.add_argument('--arms', nargs='+', choices=ARMS, default=ARMS)
    ap.add_argument('--inventory', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(2)
    with (WORK / 'inputs.pickle').open('rb') as f:
        _, rows, _, _ = pickle.load(f)
    ids = holdback(rows, np.load(RESULT / 'schedule.npz')['grouped'])
    cells = [rows[i] for i in ids]
    y = np.array([x.value for x in cells]).reshape(-1, 4)
    print('array', y.shape, 'positive', y.sum())
    if args.inventory:
        return
    if args.device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.enable_cudnn_sdp(False)
    net = model().to(args.device).eval()
    for arm in args.arms:
        result = RESULT / f'{arm}-array.npz'
        ck = torch.load(WORK / arm / 'latest.pt', map_location='cpu', weights_only=False)
        meta = ck['manifest']
        assert (
            meta['arm'] == arm
            and meta['step'] == 500
            and meta['inputs'] == sha(WORK / 'inputs.pickle')
        )
        assert meta['draws'] == json.loads((RESULT / f'{arm}.json').read_text())['draws']
        net.load_state_dict(ck['state'], strict=True)
        threshold, rawnoise = ck['threshold'].to(args.device)
        outs = []
        for i in range(0, len(cells), 64):
            logits, _, kd = predict(net, cells[i : i + 64])
            if arm in ('C4', 'C5'):
                logits = (3 + 2 * threshold.tanh() - kd) / (
                    0.2 + torch.nn.functional.softplus(rawnoise)
                )
            outs.append(torch.stack([logits, kd]).cpu().numpy())
        score, kd = np.concatenate(outs, axis=1).reshape(2, -1, 4)
        assert np.isfinite(score).all()
        np.savez_compressed(result, target=y, score=score, canonical=kd, ids=ids)
        summary = dict(call=metrics(score, y), canonical_preference=metrics(-kd, y)['preference'])
        save(RESULT / f'{arm}-array.json', summary)
        print(arm, summary, flush=True)


if __name__ == '__main__':
    main()
