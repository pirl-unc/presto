"""Reproduce the learning-path handoff on saved, validation-only EMA snapshots."""

import gzip
import hashlib
import importlib
import importlib.util
import io
import json
from pathlib import Path
from statistics import median
import sys
import tarfile
import tempfile

import numpy as np
from scipy.stats import rankdata, spearmanr

from affinity_audit import AFFINITY, RESULTS, SHA
from prepare import HERE, PIN, ROOT, VARIANTS, git, package, save

CACHE = (
    ROOT / "experiments/2026-12-14_1630_antigravity_comprehensive-external-sota-matrix/predictions"
)
REFERENCES = {
    "MHCflurry25_BA_neglog10": (
        "I",
        0.7794,
        "5f39bbedf3e368f61073c989ac63388d7a8e556b2cf28057c77fd196b8ce952e",
    ),
    "NetMHCpan42_BA": (
        "I",
        0.7584,
        "ac8c86da5d41662bd6c9e496a589ff37dfbd8bb44d458ca593cd524624fbac5a",
    ),
    "NetMHCIIpan43_BA": (
        "II",
        0.7779,
        "d579b0a5b9f441cb1389ad36777f098eec36648956ea9c3d4bcc14f5d75d5e24",
    ),
}
STEPS = range(500, 3001, 500)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def catalog_check(base):
    module = base / "data/biology_sequences.py"
    asset = "data/biology_sequences.json"
    data = git("show", f"{PIN}:{asset}")
    assert not (base / asset).exists()
    check = {"sha256": digest(data), "bytes": len(data)}
    for label in ("deployed", "with_catalog"):
        if label == "with_catalog":
            (base / asset).write_bytes(data)
        spec = importlib.util.spec_from_file_location(label, module)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        check[label] = {
            "entries": len(mod._load_catalog()),
            "resolved": {
                g: len(mod.resolve_gene_sequences_offline(g))
                for g in ("B2M", "TAP1", "IFNG", "CIITA", "HLA_DOA", "HLA_DM")
            },
        }
    # The second copy was only a control. Replay the original bundle.
    (base / asset).unlink()
    return check


def rho(y, p):
    return float(spearmanr(y, p).statistic)


def paired(y, scores, cluster):
    """4,000 paired draws over I/L-collapsed peptide clusters, including tied targets."""
    rng = np.random.default_rng(42)
    mat = np.column_stack([y, *scores.values()])
    blocks = [np.flatnonzero(cluster == key) for key in np.unique(cluster)]
    n = len(blocks)
    gaps = []
    for ids in rng.integers(0, n, (4000, n)):
        r = rankdata(mat[np.concatenate([blocks[i] for i in ids])], axis=0)
        corr = np.corrcoef(r, rowvar=False)[0, 1:]
        gaps.append(corr[0] - corr[1:])
    intervals = np.percentile(gaps, [2.5, 97.5], axis=0)
    return dict(
        n_clusters=n,
        comparisons={
            key: dict(
                delta=rho(y, scores["assay"]) - rho(y, scores[key]), ci95=intervals[:, i].tolist()
            )
            for i, key in enumerate(list(scores)[1:])
        },
    )


def strata(y, scores, labels):
    out = {}
    for key in sorted(np.unique(labels)):
        s = labels == key
        if s.sum() >= 10 and len(np.unique(y[s])) >= 2:
            out[str(key)] = {"n": int(s.sum()), **{k: rho(y[s], p[s]) for k, p in scores.items()}}
    return out


def window(folder, run_id):
    records = [json.loads(s) for s in (folder / "telemetry.jsonl").read_text().splitlines()]
    assert all(r["run_id"] == run_id for r in records)
    result = {}
    for step in STEPS:
        w = [r for r in records if step - 500 < r["step"] <= step]
        if not w or w[-1]["step"] != step:
            continue
        result[step] = dict(
            n_logged=len(w),
            **{
                key: median(r[key] for r in w if key in r)
                for key in sorted(set().union(*(r.keys() for r in w)))
                if key.startswith(("grad_", "loss_"))
            },
        )
    return result


def replay():
    import torch
    from presto.data.modular import observation_target
    from presto.data.modular_sources import read_observations_parquet
    from presto.scripts.eval_register_accuracy import _load_model

    # Only this pure helper is staged from the pinned benchmark script.
    _extract_allele = importlib.import_module("presto.scripts.allele_name")._extract_allele

    torch.set_num_threads(1)
    torch.manual_seed(42)
    assert digest(AFFINITY.read_bytes()) == SHA
    rows = read_observations_parquet(AFFINITY)
    assert all(r.split == "validation" for r in rows)
    ids = [
        i
        for i, r in enumerate(rows)
        if r.mhc
        and len(r.peptide) >= 5
        and r.endpoint == "ic50"
        and r.qualifier == "="
        and r.value is not None
    ]
    items = [rows[i] for i in ids]
    y = np.array([observation_target(r) for r in items])
    allele = np.array([_extract_allele(r) for r in items])
    codes = np.array([r.mhc[0].mhc_class for r in items])
    detector = np.array([r.assay_method.detector if r.assay_method else "unknown" for r in items])
    assert set(detector) == {"radioactivity", "fluorescence"}
    _, cluster = np.unique([r.peptide.replace("I", "L") for r in items], return_inverse=True)
    arrays = dict(
        row_index=np.array(ids),
        allele=allele,
        detector=detector,
        class_id=codes,
        peptide_cluster=cluster,
        measured_log10_nm=y,
    )
    for name, (cls, expected, sha) in REFERENCES.items():
        raw = (CACHE / f"{name}.json.gz").read_bytes()
        assert digest(raw) == sha
        ref = json.loads(gzip.decompress(raw))
        idx = np.flatnonzero(codes == cls)
        a = np.array([-ref[f"{allele[i]}|{items[i].peptide}"] for i in idx])
        assert np.isfinite(a).all() and abs(rho(y[idx], a) - expected) < 0.0001
        arrays[name] = a
    progress = json.loads((RESULTS / "progress.json").read_text())
    audited = {}
    for arm in VARIANTS:
        folder = RESULTS / "runs" / arm
        run_id = progress["arms"][arm]["run_id"]
        assert not progress["arms"][arm]["test_accessed"]
        info = {"windows": window(folder, run_id), "checkpoints": {}, "run_id": run_id}
        first = {}
        for step in STEPS if arm == "G1" else [500]:
            path = folder / f"step-{step:05d}.pt"
            ck = torch.load(path, map_location="cpu", weights_only=False)
            rec = ck["val_history"][-1]
            assert ck["run_id"] == run_id and ck["step"] == rec["step"] == step and rec["eval_ema"]
            assert rec["arch_variant"] == VARIANTS[arm] and rec["seed"] == 42
            block = {"sha256": digest(path.read_bytes()), "context": {}}
            for k, a in ck["model_state_dict"].items():
                if "ctx_encoder." in k:
                    w = a.detach().float().numpy()
                    first.setdefault(k, w.copy())
                    block["context"][k] = dict(
                        norm=float(np.linalg.norm(w)),
                        max_change_from_500=float(np.abs(w - first[k]).max()),
                    )
            del ck
            model = _load_model(path, use_ema=True)
            preds = []
            with torch.inference_mode():
                for off in range(0, len(items), 64):
                    group = items[off : off + 64]
                    out = model.forward_batch(group, compute_receptors=False)
                    assert min(out["row_best_q0"]) >= 0
                    ix = [out["cand_pair_ids"][i] for i in out["row_best_q0"]]
                    kd = out["q0"]["log10_kd"][ix]
                    preds.append(
                        np.column_stack(
                            [q.float().numpy().ravel() for q in (out["primary_values"], kd)]
                        )
                    )
            assay, kd = np.vstack(preds).astype(float).T
            name = f"{arm}_{step}"
            arrays[name + "_assay"] = assay
            arrays[name + "_canonical"] = kd
            for cls, n in (("I", 169), ("II", 1170)):
                s = codes == cls
                scores = {"assay": assay[s], "canonical": kd[s]}
                scores.update({k: arrays[k] for k, r in REFERENCES.items() if r[0] == cls})
                assert s.sum() == n and all(np.isfinite(p).all() for p in scores.values())
                ranks = {k: rho(y[s], p) for k, p in scores.items()}
                assert abs(ranks["assay"] - rec["ic50_" + cls.lower()]) < 0.002
                print(name, cls, ranks, flush=True)
                block[cls] = dict(
                    n=n,
                    rank=ranks,
                    readout_agreement=rho(assay[s], kd[s]),
                    detector=strata(y[s], scores, detector[s]),
                    allele=strata(y[s], scores, allele[s]),
                )
                if step == 3000:
                    scores["assay_2000"] = arrays["G1_2000_assay"][s]
                    block[cls]["paired"] = paired(y[s], scores, cluster[s])
            info["checkpoints"][step] = block
        audited[arm] = info
    np.savez_compressed(RESULTS / "learning-audit.npz", allow_pickle=False, **arrays)
    return audited


def main():
    blob, files = package()
    cfg = json.loads((HERE / "launch.json").read_text())
    assert digest(blob) == cfg["source_sha256"] and "data/biology_sequences.json" not in files
    summary = dict(
        revision=PIN,
        test_accessed=False,
        source_sha256=digest(blob),
        validation_sha256=SHA,
        references=REFERENCES,
    )
    with tempfile.TemporaryDirectory() as folder:
        with tarfile.open(fileobj=io.BytesIO(blob)) as src:
            src.extractall(folder, filter="data")
        base = Path(folder) / "presto"
        summary["catalog"] = catalog_check(base)
        helper = "scripts/eval_register_accuracy.py"
        (base / helper).write_bytes(git("show", f"{PIN}:{helper}"))
        source = git("show", f"{PIN}:scripts/run_comprehensive_sota_benchmark.py").decode()
        fn = source[source.index("def _extract_allele(") : source.index("def _cache_load(")]
        (base / "scripts/allele_name.py").write_text("from __future__ import annotations\n" + fn)
        sys.path.insert(0, folder)
        summary["runs"] = replay()
    save(RESULTS / "learning-audit.json", summary)


if __name__ == "__main__":
    main()
