"""CPU replay on the byte-verified canonical IC50 validation panel. No other splits."""

import argparse
import hashlib
import io
import json
import sys
import tarfile
import tempfile
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.stats import spearmanr
from sklearn import metrics

from prepare import HERE, PIN, ROOT, VARIANTS, git, package, save

RESULTS = HERE.parent / "results"
AFFINITY = ROOT / "artifacts/2026-12-10_canonical-val-parquet/parquet/affinity-validation.parquet"
SHA = "00de6ca8c87eed3e0643bcac6afb46479121adeb967d51329fd55aa45a33bf54"


def stats(y, pred):
    cutoff = np.log10(500)
    truth, calls = y <= cutoff, pred <= cutoff
    return dict(
        n=len(y),
        positive=int(truth.sum()),
        spearman=float(spearmanr(y, pred).statistic),
        pearson=float(np.corrcoef(y, pred)[0, 1]),
        rmse=float(np.sqrt(np.mean((y - pred) ** 2))),
        bias=float((pred - y).mean()),
        accuracy=metrics.accuracy_score(truth, calls),
        balanced_accuracy=metrics.balanced_accuracy_score(truth, calls),
        precision=metrics.precision_score(truth, calls, zero_division=0),
        recall=metrics.recall_score(truth, calls, zero_division=0),
        f1=metrics.f1_score(truth, calls, zero_division=0),
        auroc=metrics.roc_auc_score(truth, -pred),
        auprc=metrics.average_precision_score(truth, -pred),
        confusion_tn_fp_fn_tp=metrics.confusion_matrix(truth, calls).ravel().tolist(),
    )


def intervals(y, predictions, clusters, alleles):
    rng = np.random.default_rng(42)
    blocks = [np.flatnonzero(clusters == k) for k in np.unique(clusters)]
    n = len(blocks)
    a, b = predictions
    gaps = []
    for ix in rng.integers(0, n, (4000, n)):
        rows = np.concatenate([blocks[i] for i in ix])
        first = spearmanr(y[rows], a[rows]).statistic
        second = spearmanr(y[rows], b[rows]).statistic
        gaps.append(first - second)
    ids = sorted(alleles[0])
    assert ids == sorted(alleles[1])
    diff = np.array([alleles[0][i] - alleles[1][i] for i in ids])
    draws = rng.choice(diff, (4000, len(ids)), replace=True).mean(axis=1)
    return dict(
        peptide_clusters=n,
        allele_count=len(ids),
        rank_gap=spearmanr(y, a).statistic - spearmanr(y, b).statistic,
        rank_ci=np.percentile(gaps, [2.5, 97.5]).tolist(),
        ppv_gap=diff.mean(),
        ppv_ci=np.percentile(draws, [2.5, 97.5]).tolist(),
        ppv_by_allele=dict(zip(ids, diff.tolist(), strict=True)),
    )


def replay(step):
    import torch
    from presto.data.modular import observation_target
    from presto.data.modular_sources import read_observations_parquet
    from presto.scripts.eval_register_accuracy import _load_model

    torch.set_num_threads(1)
    torch.manual_seed(42)
    start = monotonic()
    if hashlib.sha256(AFFINITY.read_bytes()).hexdigest() != SHA:
        raise RuntimeError("Expected the same affinity-validation file as the pinned trainer")
    rows = read_observations_parquet(AFFINITY)
    assert all(r.split == "validation" for r in rows)
    items = [
        (i, r)
        for i, r in enumerate(rows)
        if r.mhc
        and len(r.peptide) >= 5
        and r.endpoint == "ic50"
        and r.qualifier == "="
        and r.value is not None
    ]
    y = np.array([observation_target(r) for _, r in items])
    keys = [r.peptide.replace("I", "L") for _, r in items]
    _, clusters = np.unique(keys, return_inverse=True)
    codes = np.array([r.mhc[0].mhc_class for _, r in items])
    arrays = dict(
        row_index=np.array([i for i, _ in items]),
        class_id=codes,
        peptide_cluster=clusters,
        measured_log10_nm=y,
    )
    models = {}
    gaps = {}
    result = dict(
        step=step, source=SHA, revision=PIN, test_accessed=False, models=models, g1_minus_g3=gaps
    )
    progress = json.loads((RESULTS / "progress.json").read_text())
    val = {}
    for arm, variant in VARIANTS.items():
        folder = RESULTS / "runs" / arm
        path = folder / f"step-{step:05d}.pt"
        if not path.exists():
            continue
        ck = torch.load(path, map_location="cpu", weights_only=False)
        assert (ck["run_id"], ck["step"], ck["model_config"]["q0_arch"]) == (
            progress["arms"][arm]["run_id"],
            step,
            variant[3:].split("__")[0],
        )
        rec = ck["val_history"][-1]
        assert rec["seed"] == 42 and rec["eval_ema"] and rec["step"] == step
        assert ck["ema_state_dict"]["shadow"]
        del ck
        model = _load_model(path, use_ema=True)
        preds = []
        with torch.inference_mode():
            for off in range(0, len(items), 64):
                group = [r for _, r in items[off : off + 64]]
                out = model.forward_batch(group, compute_receptors=False)
                preds.append(out["primary_values"].float().numpy().ravel())
        pred = np.concatenate(preds).astype(float)
        assert pred.shape == y.shape and np.isfinite(pred).all()
        arrays[arm] = pred
        val[arm] = rec
        block = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), run_id=rec["run_id"])
        for cls, n in [("I", 169), ("II", 1170)]:
            mask = codes == cls
            scores = stats(y[mask], pred[mask])
            saved = rec[f"ic50_{cls.lower()}"]
            print(arm, cls, scores["n"], "rho", scores["spearman"], "saved", saved, flush=True)
            assert scores["n"] == n and abs(scores["spearman"] - saved) < 0.002
            block[cls] = scores
        models[arm] = block
    assert models
    if set(val) == set(VARIANTS):
        for cls in ["I", "II"]:
            mask = codes == cls
            gaps[cls] = intervals(
                y[mask],
                [arrays[a][mask] for a in VARIANTS],
                clusters[mask],
                [val[a][f"ppv_1to99_{cls}_per_allele"] for a in VARIANTS],
            )
    result["cpu_seconds"] = monotonic() - start
    stem = RESULTS / f"affinity-{step:05d}"
    np.savez_compressed(stem.with_suffix(".npz"), allow_pickle=False, **arrays)
    save(stem.with_suffix(".json"), result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", type=int, choices=range(500, 3001, 500))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        with tarfile.open(fileobj=io.BytesIO(package()[0])) as src:
            src.extractall(temp, filter="data")
        helper = "scripts/eval_register_accuracy.py"
        (Path(temp) / "presto" / helper).write_bytes(git("show", f"{PIN}:{helper}"))
        sys.path.insert(0, temp)
        replay(args.step)
