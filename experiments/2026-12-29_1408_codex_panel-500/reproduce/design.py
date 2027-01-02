"""Generate identical parent draws per block. Comparison arms never change source eligibility."""

from collections import defaultdict
import hashlib
import math
import numpy as np
import torch
from torch.nn import functional as F

ARMS = ('C0', 'C1', 'C2', 'C3', 'C4', 'C5')
STEPS = 500
BLOCK = 50


def schedule(rows, groups, binary):
    rng = np.random.default_rng(42)
    panels = []
    direct = []
    for cls in ['I', 'II']:
        studies = defaultdict(list)
        for sid, pairs in groups[cls]:
            if len(pairs) >= 4:
                studies[sid].append(pairs)
        menus = list(studies.values())
        weights = np.sqrt([len({i for p in m for pair in p for i in pair}) for m in menus])
        out = []
        for sid in rng.choice(len(menus), STEPS, p=weights / weights.sum()):
            menu = menus[sid]
            group = menu[rng.integers(len(menu))]
            out.append([group[i] for i in rng.choice(len(group), 4, replace=False)])
        panels.append(np.asarray(out))
        ids = [i for i, r in enumerate(rows) if r.endpoint == 'ic50' and r.mhc[0].mhc_class == cls]
        direct.append(
            np.concatenate([rng.permutation(ids) for _ in range(1 + 4 * STEPS // len(ids))])[
                : 4 * STEPS
            ].reshape(STEPS, 4)
        )
    calls = []
    for _ in range(STEPS):
        arm = []
        for idx in rng.choice(len(binary), 2, replace=False):
            for direction in rng.permutation(2):
                choices = binary[idx][direction]
                arm.extend(choices[rng.integers(len(choices))])
        calls.append(arm)
    data = np.concatenate(
        [p.reshape(STEPS, 8) for p in panels] + direct + [np.array(calls)], axis=1
    )
    dispersed = data.copy()
    for block in range(0, STEPS, BLOCK):
        for j in (0, 8):
            sl = np.s_[block : block + BLOCK, j : j + 8]
            dispersed[sl] = rng.permutation(data[sl].reshape(-1, 2)).reshape(BLOCK, -1)
        assert np.array_equal(
            np.sort(dispersed[block : block + BLOCK], axis=None),
            np.sort(data[block : block + BLOCK], axis=None),
        )
    return dispersed, data


def receipt(data):
    return dict(
        sequence=hashlib.sha256(data.astype('<i8').tobytes()).hexdigest(),
        multiset=hashlib.sha256(np.sort(data.ravel()).astype('<i8').tobytes()).hexdigest(),
        unique_exact=int(np.unique(data[:, :24]).size),
        unique_call=int(np.unique(data[:, 24:]).size),
    )


def contrast(x, arm):
    diff = x[:16].reshape(2, 4, 2)
    gap = diff[:, :, 0] - diff[:, :, 1]
    if arm == 'C2':
        return (gap[:, ::2] - gap[:, 1::2]) / math.sqrt(2)
    if arm == 'C3':
        return torch.stack(
            [gap[:, i] - gap[:, j] for i in range(4) for j in range(i + 1, 4)], dim=1
        ) / math.sqrt(2)
    return gap


def cost(x, y):
    return (
        F.smooth_l1_loss(x, y, beta=0.5, reduction='none') + 0.30 * F.softplus(0.25 - y.sign() * x)
    ).mean()


def loss(arm, pred, lv, kd, target, params):
    from presto.training.train_v8 import heteroscedastic_tobit_loss

    q = heteroscedastic_tobit_loss(
        pred[:24], lv[:24], target[:24], torch.zeros_like(target[:24])
    ).mean()
    aux = cost(contrast(kd, arm), contrast(target, arm))
    score = pred[24:]
    if arm in ('C4', 'C5'):
        threshold = 3.0 + 2.0 * params[0].tanh()
        noise = 0.2 + F.softplus(params[1])
        score = (threshold - kd[24:]) / noise
    call = F.binary_cross_entropy_with_logits(score, target[24:])
    if arm == 'C5':

        def dd(v):
            u = v.reshape(-1, 2, 2)
            return u[:, 0, 0] - u[:, 0, 1] - u[:, 1, 0] + u[:, 1, 1]

        ranking = F.binary_cross_entropy_with_logits(dd(score), (dd(target[24:]) > 0).float())
        call = 0.75 * call + 0.25 * ranking
    return q + 0.2 * aux + 0.15 * call, torch.stack((q, aux, call)).detach()
