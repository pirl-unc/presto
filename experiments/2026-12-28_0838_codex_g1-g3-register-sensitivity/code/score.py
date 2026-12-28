"""Frozen-model analysis of alignment endpoints and stability under extra context."""

from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

from presto.models.binding_interfaces import _build_monotone_transition_matrices
from presto.models.register_layout import spans_for_length
from presto.models.presto_v8 import _extract_reg_info_cpu

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT.parent / "2026-12-28_0818_codex_register-decoding-and-precision"
sys.path.insert(0, str(PREVIOUS / "code"))
from evaluate import BANK, LEGACY, V16, _load_model, digest, get_rows, git, save  # noqa: E402

OUT = ROOT / "results"
SIZES = (1, 3, 5, 10)
REPS = 32


def joint_endpoints(em, tr, start, stop):
    """Sum paths grouped by the two terminal roles. No length or class prior added."""
    b, length, _ = em.shape
    em, tr, start, stop = [
        x.double().masked_fill(x < -1e8, -torch.inf) for x in (em, tr, start, stop)
    ]
    # Only state 0 can precede P1. Only state 12 can follow P9.
    prefix = (
        torch.cumsum(em[:, :, 0] + tr[:, None, 0, 0], 1)
        + (start[:, 0] + tr[:, 0, 1] - tr[:, 0, 0])[:, None]
    )
    suffix = (em[:, :, 12] + tr[:, None, 12, 12]).flip(1).cumsum(1).flip(1) + (
        stop[:, 12] + tr[:, 11, 12] - tr[:, 12, 12]
    )[:, None]
    entry = torch.cat([start[:, 1:2], prefix[:, :-1]], 1)
    exit_score = torch.cat([suffix[:, 1:], stop[:, 11:12]], 1)
    scores = em.new_full((b, length, length), -torch.inf)
    active = em.new_empty((b, 0, 11))
    for i in range(length):
        # Each row tracks a different start, and columns are states P1..P9
        # including both possible sites for a bulge.
        if i:
            active = torch.logsumexp(active.unsqueeze(-1) + tr[:, None, 1:12, 1:12], dim=2)
        first = em.new_full((b, 1, 11), -torch.inf)
        first[:, 0, 0] = entry[:, i]
        active = torch.cat([active, first], 1) + em[:, None, i, 1:12]
        scores[:, : i + 1, i] = active[:, :, 10] + exit_score[:, i, None]
    log_z = torch.logsumexp(scores.flatten(1), dim=1)
    return torch.exp(scores - log_z[:, None, None]), log_z


def check_enumeration():
    """Independent, exhaustive path check with real 13-state transitions."""
    x = torch.rand(1)
    tr, start, stop = _build_monotone_transition_matrices(x, 2 * x, 3 * x, 4 * x, torch.randn(1, 8))
    em = torch.randn(1, 12, 13)
    joint, log_z = joint_endpoints(em, tr, start, stop)
    weights = torch.zeros_like(joint)
    count = 0
    transitions = [torch.where(row > -1e8)[0].tolist() for row in tr[0]]

    def visit(path, score):
        nonlocal count
        prev = path[-1]
        if len(path) == em.size(1):
            if stop[0, prev] > -1e8:
                count += 1
                weights[0, path.index(1), path.index(11)] += np.exp(score + stop[0, prev].item())
            return
        for s in transitions[prev]:
            visit(path + [s], score + tr[0, prev, s].item() + em[0, len(path), s].item())

    for s in (0, 1):
        visit([s], start[0, s].item() + em[0, 0, s].item())
    torch.testing.assert_close(weights.sum().log(), log_z[0], atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(weights / weights.sum(), joint, atol=1e-10, rtol=1e-10)
    return count


def examples():
    rows, meta = get_rows()
    data = []
    for obs, m in zip(rows, meta, strict=True):
        data.append((obs, dict(m, side="native", added=0, draw=-1)))
        if m["mhc"] != "II" or not m["filtered"]:
            continue
        for side in ("N", "C"):
            for rep in range(REPS):
                rng = np.random.default_rng([42, int(m["cluster"], 16), int(side == "C"), rep])
                extra = "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), max(SIZES)))
                for k in SIZES:
                    pep = extra[:k][::-1] + obs.peptide if side == "N" else obs.peptide + extra[:k]
                    example = replace(
                        obs, peptide=pep, observation_id=f"{m['id']}_{side}_{k}_{rep}"
                    )
                    data.append(
                        (
                            example,
                            dict(
                                m,
                                length=len(pep),
                                side=side,
                                added=k,
                                draw=rep,
                                start=m["start"] + (k if side == "N" else 0),
                            ),
                        )
                    )
    return data


def summarize(matrix, m, order=None):
    # Coordinates are zero-based and the final column is inclusive.
    mass = matrix.sum()
    assert np.isfinite(mass) and abs(mass - 1) < 1e-4
    a = matrix / mass
    s = m["start"]
    end = s + m["width"] - 1
    if order is None:
        order = np.argwhere(a > 0)
    rank = np.argsort(-a[tuple(order.T)], kind="stable")
    spans = order[rank[:3]]
    lo, hi = map(int, spans[0])
    p = a.sum(1)
    return dict(
        start=lo,
        width=hi - lo + 1,
        top3=bool(((spans == [s, end]).all(1)).any()),
        target=float(a[s, end]),
        start_mass=float(p[s]),
        peak=float(a[lo, hi]),
        marginal=int(p.argmax()),
        median=int(np.searchsorted(p.cumsum(), 0.5)),
    )


@torch.inference_mode()
def run(model, head, data, diagnostics):
    batches = defaultdict(list)
    for i, (obs, _) in enumerate(data):
        batches[len(obs.peptide)].append(i)
    calls = [None] * len(data)
    captured = []

    def record(_model, inputs, outputs):
        em, tr, lengths, sp, ap = inputs
        assert torch.all(lengths == lengths[0])
        joint, log_z = joint_endpoints(em[:, : int(lengths[0])], tr, sp, ap)
        for name, x, y in (
            ("log_z", log_z, outputs[0]),
            ("P1", joint.sum(2), outputs[1][:, : joint.size(1), 1]),
            ("P9", joint.sum(1), outputs[1][:, : joint.size(1), 11]),
        ):
            err = float((x - y).abs().max())
            diagnostics[name] = max(diagnostics.get(name, 0), err)
            assert err < 0.001, (name, err)
        captured.append(joint.numpy())

    hook = (
        model.q0_pairformer_head.monotone_dp.register_forward_hook(record) if head == "G3" else None
    )
    try:
        for length, indices in sorted(batches.items()):
            allowed = np.array([(s, s + w - 1) for s, w in spans_for_length(length)])
            for off in range(0, len(indices), 16):
                idx = indices[off : off + 16]
                captured.clear()
                out = model.forward_batch([data[i][0] for i in idx], compute_receptors=False)
                q = out["q0"]
                pool = _extract_reg_info_cpu(q)["by_pair"]
                if hook:
                    joint = np.concatenate(captured)
                    role = q["role_marginals"][:, :length].numpy()
                    np.testing.assert_allclose(role[:, :, 1], joint.sum(2), atol=1e-4)
                    np.testing.assert_allclose(role[:, :, 9], joint.sum(1), atol=1e-4)
                for i, bc in zip(idx, out["row_best_q0"], strict=True):
                    assert bc >= 0
                    j = out["cand_pair_ids"][bc]
                    m = data[i][1]
                    posterior = np.zeros((length, length))
                    order = []
                    for s, w, p, _ in pool[j]:
                        posterior[s, s + w - 1] += p
                        order.append((s, s + w - 1))
                    result = {head: summarize(posterior, m, np.array(order))}
                    if hook:
                        result["joint"] = summarize(joint[j], m)
                        for key, source in (
                            ("restricted", joint[j]),
                            ("product", np.outer(role[j, :, 1], role[j, :, 9])),
                        ):
                            scores = np.zeros_like(posterior)
                            scores[tuple(allowed.T)] = source[tuple(allowed.T)]
                            kept = scores.sum()
                            assert kept > 0
                            result[key] = summarize(scores / kept, m, allowed)
                            result[key]["kept"] = float(kept)
                    calls[i] = result
    finally:
        if hook:
            hook.remove()
    assert all(calls)
    return calls


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    meta = dict(
        agent="Codex GPT-6",
        revision=git("rev-parse", "HEAD"),
        dirty=bool(git("status", "--porcelain")),
        device=platform.machine() + " CPU",
        pytorch=torch.__version__,
        python=platform.python_version(),
        numpy=np.__version__,
        argv="reproduce/launch.sh",
        env={
            "OMP_NUM_THREADS": "1",
            "MPLBACKEND": "Agg",
            "PYTHONPATH": "<parent of repository>:${PYTHONPATH:-}",
        },
        previous=str(PREVIOUS.relative_to(ROOT.parent)),
        test_accessed=False,
        split="validation",
        enumerated=check_enumeration(),
        draws=REPS,
        lengths=SIZES,
        seed=42,
        checkpoint={},
        errors={},
    )
    old = json.loads((PREVIOUS / "reproduce/launch.json").read_text())
    previous = json.loads((PREVIOUS / "results/predictions.json").read_text())
    files = (LEGACY, V16 / "structural_registers.parquet")
    meta["inputs"] = {str(path): digest(path) for path in files}
    expected = {Path(p).name: sha for p, sha in old["inputs"].items()}
    assert {Path(p).name: sha for p, sha in meta["inputs"].items()} == expected
    OUT.mkdir(exist_ok=True)
    data = examples()
    print("Paired examples", len(data), "enumerated paths", meta["enumerated"], flush=True)
    rows = [dict(r) for _, r in data]
    for head in ("G1", "G3"):
        path = BANK / head / "last.pt"
        sha = digest(path)
        assert sha == old["variants"][head]["sha256"]
        model = _load_model(path)
        start = time.monotonic()
        pred = run(model, head, data, meta["errors"])
        elapsed = time.monotonic() - start
        meta["checkpoint"][head] = dict(
            file=str(path), sha256=sha, elapsed_s=elapsed, arch=model.q0_arch
        )
        for row, calls in zip(rows, pred, strict=True):
            row.update(calls)
        original = [r for r in rows if r["side"] == "native"]
        for r, old_r, old_m in zip(
            original, previous["models"][head]["fp32"], previous["validation"], strict=True
        ):
            assert old_m["id"] == r["id"]
            assert (r[head]["start"], r[head]["width"]) == (old_r["native"], old_r["span"])
        save(ROOT / "reproduce/launch.json", meta)
        print(head, round(elapsed, 2), "checks", meta["errors"], flush=True)
        del model
    import gzip

    with gzip.open(OUT / "paired.jsonl.gz", "wt") as stream:
        for r in rows:
            stream.write(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
