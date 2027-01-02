"""Local invariants plus a real CPU forward and backward on the staged frozen G1."""

import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import joint
import torch
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.train_v8 import compute_v8_quant_allele_diff_loss
from torch.nn import functional as F
from worker import predict


def cost(x, y):
    return F.smooth_l1_loss(x, y, reduction="none", beta=0.5) + 0.3 * F.softplus(
        0.25 - y.sign() * x
    )


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    temp = Path(sys.argv[1])
    cohort = Path(sys.argv[2])
    model = PrestoV8(PrestoV8Config(**json.loads((cohort / "results/g1_config.json").read_text())))
    model.eval()
    val = pickle.loads((temp / "package/val.pickle").read_bytes())
    assert predict(model, val[:6] + val[-6:]).shape == (12, 3)
    total = 0
    for cls in (1, 2):
        src = pickle.loads((temp / f"deck-{cls}.pkl").read_bytes())
        arranged, info = joint.plan(src, cls, round(48 * cls * 0.65))
        for a, b in zip(src, arranged, strict=True):

            def signatures(row, cls=cls):
                return Counter(
                    (t < round(48 * cls * 0.65), l.endpoint, l.assay_method)
                    for t, (l, _) in enumerate(row)
                )

            assert signatures(a) == signatures(b)
        panels = sum(r["assigned_panels"] for r in info)
        assert panels == [69, 146][cls - 1]
        total += panels
        batch = next(r for r in arranged if list(joint.groups(r)))
        _, ids = next(joint.groups(batch))
        rows = [tuple(sorted(batch[i], key=joint.allele)) for i in ids] + [
            next(pair for pair in batch if joint.panel_key(pair) != joint.panel_key(batch[ids[0]]))
        ]
        assert not list(joint.groups([rows[0]] * 4))
        x = torch.tensor([0.9, 0.4, -1.0, 1.4, 2.0], requires_grad=True)
        y = torch.tensor([0.5, -0.2, -0.7, 1.3, 1.0])

        def evaluate(rows, x, y, arm="C3"):
            return joint.counterfactual(rows, x, y, cost(x, y), arm)

        assert torch.equal(evaluate(rows, x, y, "C1"), cost(x, y))
        assert torch.equal(evaluate(rows[:3], x[:3], y[:3]), cost(x, y)[:3])
        loss = evaluate(rows, x, y)
        direct = torch.stack(
            [
                cost((x[i] - x[j]) / 2**0.5, (y[i] - y[j]) / 2**0.5)
                for i in range(4)
                for j in range(i + 1, 4)
            ]
        ).mean()
        torch.testing.assert_close(loss[:4], direct.expand(4))
        torch.testing.assert_close(loss[-1], cost(x, y)[-1])
        signs = x.new_tensor([-1, 1, -1, 1, 1])
        swap = [(a, b) if s > 0 else (b, a) for (a, b), s in zip(rows, signs, strict=True)]
        torch.testing.assert_close(evaluate(swap, x * signs, y * signs), loss)
        torch.testing.assert_close(evaluate(rows, x + 3, y - 4)[:4], loss[:4])
        dx = torch.autograd.grad(loss.sum(), x)[0]
        assert abs(dx[:4].sum()) < 1e-5 and dx.abs().max() > 0
        vals = []
        for arm in ("C1", "C3"):
            joint.ARM = arm
            model.zero_grad(set_to_none=True)
            v, _ = compute_v8_quant_allele_diff_loss(model, rows)
            v.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
            assert torch.isfinite(norm) and norm > 0
            vals.append(float(v.detach()))
        assert vals[0] != vals[1]
        print(cls, panels, vals)
    print("PASS", total)


if __name__ == "__main__":
    main()
