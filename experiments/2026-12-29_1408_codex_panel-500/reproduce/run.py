"""Single-device matched binding runs. Snapshots never overwrite existing deployed models."""

import argparse
import os
from pathlib import Path
import math
import pickle
import random
import shutil
import time
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr
from settings import WORK, RESULT, save, sha
from binding import model, predict
from design import schedule, receipt, loss, ARMS, STEPS
from presto.data.modular import observation_target


def seed_all():
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)


@torch.no_grad()
def evaluate(net, rows, step, arm):
    net.eval()
    vals = []
    for i in range(0, len(rows), 64):
        vals.append(torch.stack(predict(net, rows[i : i + 64])).cpu().numpy())
    a = np.concatenate(vals, axis=1)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite evaluation")
    np.savez_compressed(
        RESULT / f'{arm}-{step:03}.npz', assay=a[0], log_variance=a[1], canonical=a[2]
    )
    val = np.load(RESULT / 'validation.npz')
    out = {}
    for group in np.unique(val["group"]):
        k = val['group'] == group
        out[group] = float(spearmanr(a[0, k], val['target'][k]).statistic)
    print(arm, step, 'eval', out, flush=True)
    net.train()
    return out


def train(arm, data, rows, v, device, smoke):
    seed_all()
    model_g1 = model()
    warm_path = os.environ.get("PANEL_EMA")
    if warm_path:
        model_g1.load_state_dict(
            torch.load(warm_path, map_location="cpu", weights_only=True), strict=True
        )
    model_g1.to(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    model_g1.train()
    p = torch.nn.Parameter(torch.zeros(2, device=device))
    parameters = [*model_g1.parameters(), p]
    opt = torch.optim.AdamW(parameters, lr=0.0003, weight_decay=0.01, foreach=False)
    y = np.array([observation_target(row) for row in rows], dtype=np.float32)
    with torch.no_grad():
        model_g1.eval()
        before = predict(model_g1, v[:3] + v[-3:])[0].cpu().numpy()
        model_g1.train()
    print('start', arm, before.tolist(), flush=True)
    if not np.isfinite(before).all():
        raise ValueError("nonfinite initial weights")
    manifest: dict[str, Any] = dict(
        arm=arm,
        initialization=sha(Path(warm_path)) if warm_path else "scratch",
        device=device,
        seed=42,
        params=sum(x.numel() for x in parameters),
        draws=receipt(data),
        init=before.tolist(),
        validation={},
        inputs=sha(WORK / 'inputs.pickle'),
    )
    root = WORK / arm
    root.mkdir(exist_ok=True)
    history = []
    begin = time.monotonic()
    train_time = 0.0
    path = RESULT / f'{arm}.json'
    resume = root / "latest.pt"
    start = 0
    if not smoke and resume.exists():
        ck = torch.load(resume, map_location='cpu', weights_only=False)
        assert (
            ck['manifest'].get("initialization", "scratch") == manifest['initialization']
            and ck['manifest']['draws'] == manifest['draws']
            and ck['manifest']['inputs'] == manifest['inputs']
            and ck['manifest']['device'] == device
        )
        model_g1.load_state_dict(ck['state'])
        p.data.copy_(ck['threshold'])
        if ck['opt'] is not None:
            opt.load_state_dict(ck['opt'])
        manifest = ck['manifest']
        history = manifest['history']
        start = manifest['step']
        train_time = manifest['train_seconds']
        begin -= manifest['seconds']
        print('resuming', arm, start, flush=True)
    for i in range(start, 5 if smoke else STEPS):
        if not smoke and i % 10 == 0 and shutil.disk_usage(WORK).free < 1_000_000_000:
            raise RuntimeError('Low local disk space. Resume when available.')
        # Step seeds remain aligned even when panel regrouping changes the dropout draw count.
        torch.manual_seed(100000 + i)
        random.seed(100000 + i)
        np.random.seed(100000 + i)
        tic = time.monotonic()
        lr = (
            0.0003
            * min((i + 1) / 50, 1)
            * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * max(0, (i - 350) / 149))))
        )
        opt.param_groups[0]['lr'] = lr
        batch = [rows[j] for j in data[i]]
        target = torch.from_numpy(y[data[i]]).to(device)
        opt.zero_grad(set_to_none=True)
        pred, lv, kd = predict(model_g1, batch)
        cost, parts = loss(arm, pred, lv, kd, target, p)
        cost.backward()
        gn = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True, foreach=False)
        opt.step()
        stats = torch.cat((cost.detach().view(1), parts, gn.view(1))).cpu().numpy()
        if not np.isfinite(stats).all():
            raise ValueError(f"{arm} nonfinite {i}")
        train_time += time.monotonic() - tic
        step = i + 1
        history.append([step, lr, *stats.tolist()])
        if step in (1, 5, 10) or step % 25 == 0:
            print(
                arm,
                step,
                'loss',
                stats.round(4).tolist(),
                's/step',
                round(train_time / step, 3),
                'elapsed',
                round(time.monotonic() - begin, 1),
                flush=True,
            )
        if smoke:
            continue
        if step in (250, 400, 450, 500):
            manifest['validation'][str(step)] = evaluate(model_g1, v, step, arm)
        if step % 50 == 0:
            manifest.update(
                step=step,
                history=history,
                train_seconds=train_time,
                seconds=time.monotonic() - begin,
                threshold_params=p.detach().cpu().tolist(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated()
                if device == 'cuda'
                else None,
                peak_reserved_bytes=torch.cuda.max_memory_reserved() if device == 'cuda' else None,
            )
            torch.save(
                dict(
                    state=model_g1.state_dict(),
                    threshold=p.detach(),
                    manifest=manifest,
                    opt=opt.state_dict() if step < STEPS else None,
                ),
                root / 'next.pt',
            )
            (root / 'next.pt').replace(resume)
            save(path, manifest)
    if not smoke:
        print('finished', arm, manifest["seconds"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=['mps', 'cpu', 'cuda'], default='mps')
    parser.add_argument("--arms", nargs='+', choices=ARMS, default=ARMS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.enable_cudnn_sdp(False)
        assert torch.cuda.device_count() == 1
        print(
            "GPU",
            torch.cuda.get_device_name(),
            torch.cuda.get_device_properties(0).total_memory,
            flush=True,
        )
    with (WORK / 'inputs.pickle').open('rb') as f:
        valid, rows, groups, binary = pickle.load(f)
    dispersed, data = schedule(rows, groups, binary)
    assert receipt(data)['multiset'] == receipt(dispersed)['multiset']
    if (RESULT / 'audit.json').exists():
        import json

        expected = json.loads((RESULT / 'audit.json').read_text())
        assert receipt(data) == expected['grouped'] and receipt(dispersed) == expected['dispersed']
    print('torch', torch.__version__, args.device, 'sample', receipt(data), flush=True)
    if not args.smoke:
        np.savez_compressed(RESULT / 'schedule.npz', dispersed=dispersed, grouped=data)
    for arm in args.arms:
        train(arm, dispersed if arm == 'C0' else data, rows, valid, args.device, args.smoke)
        if args.device == 'mps':
            torch.mps.empty_cache()


if __name__ == '__main__':
    main()
