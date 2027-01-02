import pickle
import time
import torch
from settings import WORK
from binding import model, predict


def reference(net, rows):
    out = net.forward_batch(rows, compute_receptors=False, compute_tcell_candidates=False)
    assert len(out['row_best_q0']) == len(rows) and min(out['row_best_q0']) >= 0
    idx = torch.as_tensor(
        [out['cand_pair_ids'][c] for c in out['row_best_q0']], device=out['primary_values'].device
    )
    return out['primary_values'], out['primary_log_var'], out['q0']['log10_kd'].index_select(0, idx)


if __name__ == '__main__':
    torch.set_num_threads(3)
    with (WORK / 'inputs.pickle').open('rb') as f:
        v, r, g, b = pickle.load(f)
    n = model()
    print('param', sum(p.numel() for p in n.parameters()))
    n.eval()
    with torch.no_grad():
        mini = v[:3] + v[-3:] + [r[-1], r[0]]
        ra = reference(n, mini)
        rb = predict(n, mini)
        for x, y in zip(ra, rb, strict=True):
            print('difference', (x - y).abs().max().item())
            torch.testing.assert_close(x, y, atol=1e-5, rtol=1e-5)
    n.train()
    for threads in [3, 1, 4]:
        torch.set_num_threads(threads)
        for count in (32, 64, 32):
            x = [r[z] for k in ['I', 'II'] for w in g[k][: count // 8] for p in w[1][:2] for z in p]
            n.zero_grad(set_to_none=True)
            start = time.perf_counter()
            y, logvar, d = predict(n, x)
            t = time.perf_counter()
            (y + logvar + d).mean().backward()
            print(threads, len(x), t - start, time.perf_counter() - t, y.mean().item())
