"""Controlled auxiliary treatment, referenced only by the staged runner."""

import functools
import hashlib
import json
import math
import operator
import os
import random
from collections import Counter, defaultdict, deque
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

ARM = os.environ.get("JOINT_ARM", "C0")
assert ARM in ("C0", "C1", "C3")
BLOCK = 25
STEPS = 500
INTERVAL = 4


def digest(items):
    return hashlib.sha256(repr(items).encode()).hexdigest()


def pair_id(pair):
    return tuple((r.observation_id, r.peptide, r.endpoint, r.value, r.qualifier) for r in pair)


def allele(r):
    (m,) = r.mhc
    return m.mhc_class, m.groove1, m.groove2


@functools.cache
def reference_groups():
    path = (
        Path(os.environ.get("JOINT_WORK", Path(__file__).resolve().parent))
        / "reference-groups.json"
    )
    return json.loads(path.read_text())


def panel_key(pair):
    a, b = pair
    assert a.peptide == b.peptide and a.split == b.split == "train"
    assert a.qualifier == b.qualifier == "=" and a.endpoint == b.endpoint
    if any(r.provenance.get("has_ptm") for r in pair):
        return None

    def identity(r):
        m = r.assay_method
        ref = reference_groups().get(r.provenance.get("source_record_id"))
        if (
            ref is None
            or not m
            or m.detector == "unknown"
            or m.preparation == "unknown"
            or m.review_status != "verified"
            or r.provenance.get("sample_id") is None
            or not r.provenance.get("study_id")
            or r.provenance.get("dataset_id") != "iedb"
            or r.provenance.get("mhc_resolution_status") != "resolved"
        ):
            return None
        return (
            (r.provenance.get("study_id"), ref),
            r.provenance["sample_id"],
            r.endpoint,
            r.unit,
            m.preparation,
            m.mechanism,
            m.detector,
        )

    condition = identity(a)
    if condition is None or condition != identity(b) or allele(a) == allele(b):
        return None
    return condition, tuple(sorted((allele(a), allele(b))))


def groups(pairs):
    """Block repeated peptides (including I/L-equivalent strings) inside a panel."""
    pools = defaultdict(lambda: defaultdict(list))
    for i, pair in enumerate(pairs):
        k = panel_key(pair)
        if k is not None:
            pools[k][pair[0].peptide.replace("I", "L")].append(i)
    for k, pool in pools.items():
        while len(pool) >= 4:
            names = sorted(pool, key=lambda p: -len(pool[p]))[:4]
            yield k, [pool[p].pop() for p in names]
            for p in names:
                if not pool[p]:
                    del pool[p]


def organize(block, hard):
    """Permute only within the two original decks. Leave fallback positions alone where possible."""
    width = len(block[0])
    assert all(len(row) == width for row in block)
    src = functools.reduce(operator.iadd, block, [])
    order = list(range(len(src)))
    used = []
    for lo, hi in [(0, hard), (hard, width)]:
        slots = defaultdict(lambda: defaultdict(list))
        for i, pair in enumerate(src):
            if lo <= i % width < hi:
                key = panel_key(pair)
                if key is not None:
                    slots[key[0][2:]][i // width].append(i)
        for per_step in slots.values():
            which = functools.reduce(operator.iadd, per_step.values(), [])
            candidates = [src[i] for i in which]
            sets = [[which[i] for i in panel] for _, panel in groups(candidates)]
            random.Random(273).shuffle(sets)
            quads = [
                ids[i : i + 4]
                for i in range(0, width - 3, 4)
                for ids in per_step.values()
                if i + 4 <= len(ids)
            ]
            random.Random(622).shuffle(quads)
            sets = sets[: len(quads)]
            assigned = {}
            for dest, panel in zip(quads, sets, strict=False):
                assigned.update(zip(dest, panel, strict=True))
            free = sorted(set(assigned.values()) - set(assigned))
            displaced = sorted(set(assigned) - set(assigned.values()))
            assigned.update(zip(free, displaced, strict=True))
            for ix, old in assigned.items():
                order[ix] = old
            used.extend(sets)
    assert sorted(order) == list(range(len(src)))
    result = [[src[i] for i in order[j : j + width]] for j in range(0, len(src), width)]
    assert Counter(map(pair_id, src)) == Counter(
        map(pair_id, functools.reduce(operator.iadd, result, []))
    )
    return result, len(used)


def plan(source, cls, hard):
    reports = []
    arranged = []
    for pos in range(0, len(source), BLOCK):
        block = source[pos : pos + BLOCK]
        result, n = organize(block, hard)

        def count(data):
            return sum(1 for row in data for _ in groups(row))

        pairs = functools.reduce(operator.iadd, block, [])
        reports.append(
            {
                "cls": cls,
                "through": (pos + len(block)) * INTERVAL,
                "eligible_panels": n,
                "assigned_panels": count(result),
                "natural_panels": count(block),
                "pairs": len(pairs),
                "unique_pairs": len(set(map(pair_id, pairs))),
                "multiset": digest(sorted(map(pair_id, pairs))),
                "order": digest(list(map(pair_id, pairs))),
                "grouped_order": digest(
                    list(map(pair_id, functools.reduce(operator.iadd, result, [])))
                ),
                "treated_by_endpoint": dict(
                    Counter(k[0][2] for row in result for k, _ in groups(row))
                ),
            }
        )
        arranged += result
    return arranged, reports


applied = []


def counterfactual(pairs, pred, target, standard, arm=None):
    if arm is None:
        arm = ARM
    assert len(pairs) == len(pred)
    if arm != "C3":
        return standard
    selected = [ix for _, ix in groups(pairs)]
    if not selected:
        return standard
    applied.append(len(selected))
    index = torch.tensor(selected, device=pred.device, dtype=torch.long)
    sign = pred.new_tensor(
        [[1 if allele(pairs[i][0]) < allele(pairs[i][1]) else -1 for i in row] for row in selected]
    )

    def contrasts(x):
        aligned = x[index] * sign
        return (aligned[:, [0, 0, 0, 1, 1, 2]] - aligned[:, [1, 2, 3, 2, 3, 3]]) / math.sqrt(2)

    x, y = contrasts(pred), contrasts(target)
    terms = F.smooth_l1_loss(x, y, beta=0.5, reduction="none") + 0.30 * F.softplus(
        0.25 - y.sign() * x
    )
    panel = terms.mean(dim=1, keepdim=True).expand(-1, 4)
    return standard.index_copy(0, index.flatten(), panel.reshape(-1))


def install():
    from presto.data.arrow_pool import ArrowQuantAlleleDiffSampler as Sampler

    sample = Sampler.sample
    streams = {}

    def draw(self, rng, n, *, hard_close_fraction=0.65):
        cls = n // 48
        assert cls in (1, 2) and n == 48 * cls and self._cyclic and hard_close_fraction == 0.65
        if cls not in streams:
            proxy = SimpleNamespace(materialize_many_sorted=lambda flat: flat)
            shadow = Sampler(proxy, self._hard, self._general, cyclic=True, seed=643 + cls)
            draws = []
            for t in range(STEPS):
                indices = sample(shadow, random.Random(0), n)
                if t % INTERVAL == 0:
                    raw = [i for pair in indices for i in pair]
                    rows = self._pool.materialize_many_sorted(raw)
                    draws.append(list(zip(rows[::2], rows[1::2], strict=True)))
            hard = 0 if not len(self._hard) else round(n * 0.65) if len(self._general) else n
            ordered, report = plan(draws, cls, hard)
            Path(f"deck-{cls}.json").write_text(json.dumps(report, indent=2) + "\n")
            print("PANEL_SUPPORT", cls, [r["assigned_panels"] for r in report], flush=True)
            streams[cls] = (deque(zip(draws, ordered, strict=True)), 0)
        series, index = streams[cls]
        streams[cls] = (series, index + 1)
        actual = sample(self, rng, n, hard_close_fraction=hard_close_fraction)
        if index % INTERVAL == 0:
            original, arranged = series.popleft()
            if list(map(pair_id, original)) != list(map(pair_id, actual)):
                raise RuntimeError(f"Changed quantitative deck at {index + 1}")
            if ARM != "C0":
                return arranged
        return actual

    Sampler.sample = draw


candidate_banks = []


def record_bank(bank):
    candidate_banks.append(digest(bank))


def row_hash(rows):
    return digest([(r.observation_id, r.peptide, r.endpoint, r.value, r.qualifier) for r in rows])


def receipt(step, batch, fast, apc, nested, paired_ms, pairs, before, metrics, seconds, vram):
    main = batch[:before]
    counts = Counter(r.endpoint for r in main)
    fast_counts = Counter(r.endpoint for r in fast)

    def signature(o):
        if hasattr(o, "observation_id"):
            return o.observation_id, o.endpoint, o.peptide, o.value
        if isinstance(o, (list, tuple)):
            return [signature(x) for x in o]
        return repr(o)

    d = {
        "step": step,
        "rows": len(main),
        "main": row_hash(main),
        "fast": row_hash(fast),
        "fast_rows": len(fast),
        "apc": digest(signature(apc)),
        "nested": digest(signature(nested)),
        "paired_ms": digest(signature(paired_ms)),
        "counts": counts,
        "fast_counts": fast_counts,
        "qad": digest(list(map(pair_id, pairs))),
        "qad_counts": dict(
            Counter(f"{a.mhc[0].mhc_class}/{a.endpoint}/{a.assay_method}" for a, b in pairs)
        ),
        "panels": dict(Counter(k[1][0][0] for k, _ in groups(pairs))),
        "hard": row_hash(batch[before:]),
        "hard_count": len(batch) - before,
        "candidate": digest(candidate_banks),
        "n_banks": len(candidate_banks),
        "seconds": seconds,
        "vram": vram,
        "metrics": {
            k: float(v)
            for k, v in metrics.items()
            if k in {"loss_total", "gnorm", "micro_batches"} or "quant_allele_diff" in k
        },
    }
    d["applied_panels"] = applied[-1] if applied else 0
    expected = sum(d["panels"].values()) if ARM == "C3" else 0
    if d["applied_panels"] != expected:
        raise RuntimeError(f"Missing training contrast at step {step}")
    applied.clear()
    candidate_banks.clear()
    with Path("exposure.jsonl").open("a") as f:
        f.write(json.dumps(d, allow_nan=False) + "\n")
