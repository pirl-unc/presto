"""Separate train-fit problems from failed transfer. Check production prediction parity at 500."""

import argparse
import pickle
import numpy as np
from scipy.stats import spearmanr
from settings import RESULT, WORK, save, sha
import torch
from design import ARMS
from check import reference
from binding import model, predict
from presto.data.modular import observation_target


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=('cpu', 'cuda'), default='cpu')
    ap.add_argument('--arms', nargs='+', choices=ARMS, default=ARMS)
    args = ap.parse_args()
    torch.set_num_threads(2)
    with (WORK / 'inputs.pickle').open('rb') as f:
        v, rows, _, _ = pickle.load(f)
    trained = np.unique(np.load(RESULT / 'schedule.npz')['grouped'][:, :24])
    subsets = {}
    for tag in ('I', 'II'):
        options = [i for i in trained if rows[i].mhc[0].mhc_class == tag]
        subsets[tag] = np.sort(np.random.default_rng(42).choice(options, 512, replace=False))
    if args.device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.enable_cudnn_sdp(False)
    net = model().to(args.device).eval()
    for arm in args.arms:
        ck = torch.load(WORK / arm / 'latest.pt', map_location='cpu', weights_only=False)
        assert ck['manifest']['step'] == 500 and ck['manifest']['arm'] == arm
        assert ck['manifest']['inputs'] == sha(WORK / 'inputs.pickle')
        net.load_state_dict(ck['state'], strict=True)
        expected = np.load(RESULT / f'{arm}-500.npz')
        report = {}
        err = 0.0
        for start in (0, 1280, 1920):
            batch = v[start : start + 64]
            out = reference(net, batch)
            fast = predict(net, batch)
            for i, k in enumerate(('assay', 'log_variance', 'canonical')):
                target = expected[k][start : start + 64]
                np.testing.assert_allclose(out[i].cpu().numpy(), target, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(out[i], fast[i], atol=1e-5, rtol=1e-5)
                err = max(err, float(np.max(np.abs(out[i].cpu().numpy() - target))))
        report['max_abs_error'] = err
        for tag, ids in subsets.items():
            sample = [rows[i] for i in ids]
            y = np.array([observation_target(x) for x in sample])
            np.testing.assert_allclose(y, np.log10([x.value for x in sample]), rtol=1e-6)
            preds = np.concatenate(
                [predict(net, sample[i : i + 64])[0].cpu().numpy() for i in range(0, len(ids), 64)]
            )
            report[tag] = dict(
                n=len(ids),
                rho=float(spearmanr(y, preds).statistic),
                rmse=float(np.mean((y - preds) ** 2) ** 0.5),
            )
        print(arm, report, flush=True)
        save(RESULT / f'{arm}-fit.json', report)


if __name__ == '__main__':
    main()
