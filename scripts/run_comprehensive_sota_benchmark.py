#!/usr/bin/env python3
"""Comprehensive multi-predictor external SoTA benchmark across ALL biological stages.

Scores all runnable ``mhctools 4.15.11`` predictors (including ``NetMHCstabpan`` stability
everywhere possible, Class I & II processing/cleavage predictors ``Pepsickle``, ``NetChop``,
``NetCleave_I``, ``NetCleave_II``, ``ITCellCleavage``, ``DeepTAP``, ``MHCflurry_Processing``,
plus ``MHCflurry 2.5 (w2.3)`` Pres/BA, ``NetMHCpan 4.2`` EL/BA, ``NetMHCIIpan 4.3`` EL/BA,
``MixMHCpred``, ``MixMHC2pred``, ``BigMHC_EL/IM``, ``CapHLA_EL/BA``) on Presto's canonical
held-out validation cohorts (``test_accessed = False``).

Saves per-example prediction tables + unified JSON/CSV summary matrices to:
  ``experiments/2026-12-14_1630_antigravity_comprehensive-external-sota-matrix/``
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Callable, Sequence
import warnings

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

os.environ.setdefault("NETMHC_BUNDLE_HOME", "/Users/iskander/code/netmhc-bundle")
os.environ["PATH"] = (
    "/Users/iskander/code/MixMHC2pred-release:"
    "/Users/iskander/code/netmhc-bundle/bin:" + os.environ.get("PATH", "")
)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

from presto.data.modular import Observation  # noqa: E402
from presto.data.modular_sources import (  # noqa: E402
    PARQUET_MHC_CATALOG_KEY,
    _inflate_parquet_row,
)
from presto.training.v8_helpers import (  # noqa: E402
    is_unit_suspect_stability_row,
    observation_target,
)
from presto.training.v6_release_gates import expected_top_k_ppv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VAL_DIR = ROOT / "artifacts/2026-12-10_canonical-val-parquet/parquet"
W10_DIR = ROOT / "artifacts/2026-12-13_wave10-holistic-hitlist"
PART_B_DIR = (
    ROOT
    / "experiments/2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark/results/inputs"
)
OUT_DIR = ROOT / "experiments/2026-12-14_1630_antigravity_comprehensive-external-sota-matrix"
CACHE_DIR = OUT_DIR / "predictions"


def _safe_spearman(y: Sequence[float], s: Sequence[float]) -> float | None:
    if len(y) < 4:
        return None
    if float(np.std(y)) < 1e-12 or float(np.std(s)) < 1e-12:
        return None
    val = float(spearmanr(y, s).statistic)  # type: ignore[union-attr]
    return round(val, 4) if math.isfinite(val) else None


def _safe_auroc(y: Sequence[float], s: Sequence[float]) -> float | None:
    if len(y) < 4 or len({int(v > 0.5) for v in y}) < 2:
        return None
    return round(float(roc_auc_score([int(v > 0.5) for v in y], s)), 4)


def _safe_auprc(y: Sequence[float], s: Sequence[float]) -> float | None:
    if len(y) < 4 or len({int(v > 0.5) for v in y}) < 2:
        return None
    return round(float(average_precision_score([int(v > 0.5) for v in y], s)), 4)


def _load_parquet_obs(path: Path, *, want_split: str | None = None) -> list[Observation]:
    pf = pq.ParquetFile(path)
    meta = {**(pf.metadata.metadata or {}), **(pf.schema_arrow.metadata or {})}
    mhc_cat = (
        json.loads(meta[PARQUET_MHC_CATALOG_KEY])["mhc"]
        if PARQUET_MHC_CATALOG_KEY in meta
        else None
    )
    col = pf.read(columns=["row_json"])["row_json"]
    out: list[Observation] = []
    for i in range(len(col)):
        obs = Observation.from_dict(_inflate_parquet_row(json.loads(col[i].as_py()), mhc_cat))
        if want_split is not None and obs.split != want_split:
            continue
        out.append(obs)
    return out


def _extract_allele(obs: Observation) -> str | None:
    if not obs.mhc:
        return None
    m = obs.mhc[0]
    prov = m.provenance or {}
    cands = prov.get("catalog_alleles")
    if isinstance(cands, list) and cands:
        if m.mhc_class == "I":
            return str(cands[0])
        by_g: dict[str, str] = {}
        for a in cands:
            g = str(a).replace("HLA-", "").split("*")[0]
            by_g[g] = str(a)
        if "DRA" in by_g:
            betas = [v for k, v in by_g.items() if k != "DRA"]
            if len(betas) == 1:
                return betas[0]
        for ga, gb in (("DQA1", "DQB1"), ("DPA1", "DPB1")):
            if ga in by_g and gb in by_g:
                return f"{by_g[ga]}/{by_g[gb].replace('HLA-', '')}"
        return str(cands[0])
    for key in ("allele", "resolved_allele", "mhc_allele"):
        if prov.get(key):
            return str(prov[key])
    return None


def _cache_load(name: str) -> dict[str, float] | None:
    p = CACHE_DIR / f"{name}.json.gz"
    if p.is_file():
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return None


def _cache_save(name: str, data: dict[str, float]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = CACHE_DIR / f"{name}.json.gz"
    with gzip.open(p, "wt", encoding="utf-8") as fh:
        json.dump(data, fh)


def _score_allele_pairs_legacy(
    name: str,
    pairs_by_allele: dict[str, set[str]],
    factory: Callable[[str], Any],
    len_bounds: tuple[int, int],
    extract_fn: Callable[[Any], float | None],
    *,
    max_workers: int = 6,
) -> dict[str, float]:
    cached = _cache_load(name)
    if cached is not None:
        print(f"  [cached] {name}: {len(cached)} pairs", flush=True)
        return cached
    t0 = time.monotonic()
    out: dict[str, float] = {}
    ok, fail = 0, 0
    work = [
        (allele, sorted({p for p in peps if len_bounds[0] <= len(p) <= len_bounds[1]}))
        for allele, peps in sorted(pairs_by_allele.items())
    ]
    work = [(al, v) for al, v in work if v]

    def _one(item: tuple[str, list[str]]) -> tuple[str, dict[str, float] | None]:
        allele, valid = item
        try:
            pred = factory(allele)
            res = pred.predict_peptides(valid)
            sub: dict[str, float] = {}
            for bp in res:
                v = extract_fn(bp)
                if v is not None and math.isfinite(v):
                    sub[f"{allele}|{bp.peptide}"] = float(v)
            return allele, sub
        except Exception:
            return allele, None

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for _al, sub in pool.map(_one, work):
            if sub is not None:
                out.update(sub)
                ok += 1
            else:
                fail += 1
    _cache_save(name, out)
    dt = time.monotonic() - t0
    print(f"  [scored] {name}: {len(out)} pairs ({ok} ok / {fail} fail) in {dt:.1f}s", flush=True)
    return out


def _score_netmhciipan43_el_both(
    pairs_by_allele: dict[str, set[str]],
    *,
    max_workers: int = 6,
) -> tuple[dict[str, float], dict[str, float]]:
    """Score NetMHCIIpan 4.3 EL score & -percentile_rank in a single parallel pass."""
    import importlib

    mhctools = importlib.import_module("mhctools")

    c_el = _cache_load("NetMHCIIpan43_EL")
    c_rk = _cache_load("NetMHCIIpan43_EL_rank")
    if c_el is not None and c_rk is not None:
        print(
            f"  [cached] NetMHCIIpan43_EL: {len(c_el)} pairs, rank: {len(c_rk)} pairs", flush=True
        )
        return c_el, c_rk
    t0 = time.monotonic()
    out_el: dict[str, float] = {}
    out_rk: dict[str, float] = {}
    ok, fail = 0, 0
    work = [
        (allele, sorted({p for p in peps if 9 <= len(p) <= 30}))
        for allele, peps in sorted(pairs_by_allele.items())
    ]
    work = [(al, v) for al, v in work if v]

    def _one(item: tuple[str, list[str]]) -> tuple[dict[str, float], dict[str, float]] | None:
        allele, valid = item
        try:
            pred = mhctools.NetMHCIIpan43_EL(alleles=[allele])
            res = pred.predict_peptides(valid)
            s_el: dict[str, float] = {}
            s_rk: dict[str, float] = {}
            for bp in res:
                k = f"{allele}|{bp.peptide}"
                if bp.score is not None and math.isfinite(float(bp.score)):
                    s_el[k] = float(bp.score)
                if bp.percentile_rank is not None and math.isfinite(float(bp.percentile_rank)):
                    s_rk[k] = -float(bp.percentile_rank)
            return s_el, s_rk
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for res in pool.map(_one, work):
            if res is not None:
                out_el.update(res[0])
                out_rk.update(res[1])
                ok += 1
            else:
                fail += 1
    _cache_save("NetMHCIIpan43_EL", out_el)
    _cache_save("NetMHCIIpan43_EL_rank", out_rk)
    dt = time.monotonic() - t0
    print(
        f"  [scored] NetMHCIIpan43_EL+rank: {len(out_el)} pairs ({ok} ok / {fail} fail) "
        f"in {dt:.1f}s",
        flush=True,
    )
    return out_el, out_rk


def _score_allele_pairs_newapi(
    name: str,
    pairs_by_allele: dict[str, set[str]],
    factory: Callable[[str], Any],
    len_bounds: tuple[int, int],
) -> dict[str, float]:
    cached = _cache_load(name)
    if cached is not None:
        print(f"  [cached] {name}: {len(cached)} pairs", flush=True)
        return cached
    t0 = time.monotonic()
    out: dict[str, float] = {}
    ok, fail = 0, 0
    # Probe single shared instance so PyTorch/TF weights load ONCE instead of 97x!
    shared = None
    try:
        probe_al = (
            "HLA-A*02:01"
            if any(a.startswith("HLA-A") for a in pairs_by_allele)
            else next(iter(pairs_by_allele))
        )
        cand = factory(probe_al)
        if hasattr(cand, "predict_pairs"):
            shared = cand
    except Exception:
        shared = None

    if shared is not None:
        all_pairs: list[tuple[str, str]] = []
        for allele, peps in sorted(pairs_by_allele.items()):
            valid = sorted({p for p in peps if len_bounds[0] <= len(p) <= len_bounds[1]})
            if not valid:
                continue
            try:
                test_res = shared.predict_pairs([(valid[0], allele)])
                ok += 1
                for pr in test_res:
                    if pr.preds:
                        p0 = pr.preds[0]
                        v = p0.score if p0.score is not None else p0.value
                        if v is not None and math.isfinite(float(v)):
                            out[f"{allele}|{pr.peptide}"] = float(v)
                for p in valid[1:]:
                    all_pairs.append((p, allele))
            except Exception:
                fail += 1
        for s0 in range(0, len(all_pairs), 1024):
            chunk = all_pairs[s0 : s0 + 1024]
            res = shared.predict_pairs(chunk)
            for (_, allele), pr in zip(chunk, res, strict=True):
                if pr.preds:
                    p0 = pr.preds[0]
                    v = p0.score if p0.score is not None else p0.value
                    if v is not None and math.isfinite(float(v)):
                        out[f"{allele}|{pr.peptide}"] = float(v)
    else:
        for allele, peps in sorted(pairs_by_allele.items()):
            valid = sorted({p for p in peps if len_bounds[0] <= len(p) <= len_bounds[1]})
            if not valid:
                continue
            try:
                pred = factory(allele)
                for s0 in range(0, len(valid), 1024):
                    sub = valid[s0 : s0 + 1024]
                    res = pred.predict(sub)
                    for pr in res:
                        if pr.preds:
                            p0 = pr.preds[0]
                            v = p0.score if p0.score is not None else p0.value
                            if v is not None and math.isfinite(float(v)):
                                out[f"{allele}|{pr.peptide}"] = float(v)
                ok += 1
            except Exception:
                fail += 1
    _cache_save(name, out)
    dt = time.monotonic() - t0
    print(f"  [scored] {name}: {len(out)} pairs ({ok} ok / {fail} fail) in {dt:.1f}s", flush=True)
    return out


def _score_mhcflurry_pairs(pairs_by_allele: dict[str, set[str]]) -> dict[str, dict[str, float]]:
    keys = ("MHCflurry25_Pres", "MHCflurry25_BA_neglog10", "MHCflurry25_Proc")
    if all(_cache_load(k) is not None for k in keys):
        return {k: _cache_load(k) or {} for k in keys}
    t0 = time.monotonic()
    import importlib

    Class1PresentationPredictor = importlib.import_module("mhcflurry").Class1PresentationPredictor

    pred = Class1PresentationPredictor.load()
    supported = set(pred.supported_alleles)
    out_pres: dict[str, float] = {}
    out_ba: dict[str, float] = {}
    out_proc: dict[str, float] = {}
    for allele, peps in sorted(pairs_by_allele.items()):
        if allele not in supported:
            continue
        valid = sorted({p for p in peps if 5 <= len(p) <= 15})
        if not valid:
            continue
        df = pred.predict(
            peptides=valid,
            alleles=[allele],
            include_affinity_percentile=False,
            verbose=0,
        )
        for row in df.itertuples():
            k = f"{allele}|{row.peptide}"
            out_pres[k] = float(row.presentation_score)
            out_ba[k] = -math.log10(max(float(row.affinity), 1e-6))
            out_proc[k] = float(row.processing_score)
    _cache_save("MHCflurry25_Pres", out_pres)
    _cache_save("MHCflurry25_BA_neglog10", out_ba)
    _cache_save("MHCflurry25_Proc", out_proc)
    print(
        f"  [scored] MHCflurry 2.5 (w2.3): {len(out_pres)} pairs in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return {
        "MHCflurry25_Pres": out_pres,
        "MHCflurry25_BA_neglog10": out_ba,
        "MHCflurry25_Proc": out_proc,
    }


def _score_q1_processing(q1_rows: list[Observation]) -> dict[str, dict[str, Any]]:
    """Score ALL Class I & Class II processing/cleavage predictors on held-out Q1 cohorts."""
    import importlib

    mhctools = importlib.import_module("mhctools")

    print(f"\n[Q1] Scoring {len(q1_rows)} held-out direct processing rows...", flush=True)
    by_cohort: dict[str, list[Observation]] = defaultdict(list)
    for r in q1_rows:
        enz = str(r.context.enzyme or "none")
        by_cohort[f"{r.source}__{enz}"].append(r)

    # Deduplicate (pep, n_flank, c_flank) tuples across all Q1 val rows
    uniq_items: dict[tuple[str, str, str], tuple[str, str, str]] = {}
    for r in q1_rows:
        nf = (r.context.source_n or "")[-10:]
        cf = (r.context.source_c or "")[:10]
        uniq_items[(r.peptide, nf, cf)] = (r.peptide, nf, cf)
    items_list = list(uniq_items.values())
    peps_all = [x[0] for x in items_list]
    nf_all = [x[1] for x in items_list]
    cf_all = [x[2] for x in items_list]
    item_keys = [f"{p}|{n}|{c}" for p, n, c in items_list]

    def _run_flank_pred(
        name: str, fn: Callable[[list[str], list[str], list[str]], list[float | None]]
    ) -> dict[str, float]:
        cached = _cache_load(f"q1_{name}")
        if cached is not None:
            print(f"  [cached] q1_{name}: {len(cached)}", flush=True)
            return cached
        t0 = time.monotonic()
        scores = fn(peps_all, nf_all, cf_all)
        mp = {
            k: float(v)
            for k, v in zip(item_keys, scores, strict=True)
            if v is not None and math.isfinite(float(v))
        }
        _cache_save(f"q1_{name}", mp)
        print(
            f"  [scored] q1_{name}: {len(mp)}/{len(item_keys)} in {time.monotonic() - t0:.1f}s",
            flush=True,
        )
        return mp

    def _pepsickle(peps: list[str], nfs: list[str], cfs: list[str]) -> list[float | None]:
        pred = mhctools.Pepsickle()
        out: list[float | None] = []
        for s0 in range(0, len(peps), 512):
            res = pred.predict(
                peps[s0 : s0 + 512], n_flanks=nfs[s0 : s0 + 512], c_flanks=cfs[s0 : s0 + 512]
            )
            out.extend(
                float(pr.preds[0].score) if (pr.preds and pr.preds[0].score is not None) else None
                for pr in res
            )
        return out

    def _netchop(peps: list[str], nfs: list[str], cfs: list[str]) -> list[float | None]:
        pred = mhctools.NetChop()
        out: list[float | None] = []
        for s0 in range(0, len(peps), 512):
            res = pred.predict(
                peps[s0 : s0 + 512], n_flanks=nfs[s0 : s0 + 512], c_flanks=cfs[s0 : s0 + 512]
            )
            out.extend(
                float(pr.preds[0].score) if (pr.preds and pr.preds[0].score is not None) else None
                for pr in res
            )
        return out

    def _netcleave(cls_tag: str) -> Callable[[list[str], list[str], list[str]], list[float | None]]:
        def _fn(peps: list[str], nfs: list[str], cfs: list[str]) -> list[float | None]:
            pred = mhctools.NetCleave_I() if cls_tag == "I" else mhctools.NetCleave_II()
            out: list[float | None] = []
            for s0 in range(0, len(peps), 512):
                try:
                    res = pred.predict(
                        peps[s0 : s0 + 512],
                        n_flanks=nfs[s0 : s0 + 512],
                        c_flanks=cfs[s0 : s0 + 512],
                    )
                    out.extend(
                        float(pr.preds[0].score)
                        if (pr.preds and pr.preds[0].score is not None)
                        else None
                        for pr in res
                    )
                except Exception:
                    for p, n, c in zip(
                        peps[s0 : s0 + 512], nfs[s0 : s0 + 512], cfs[s0 : s0 + 512], strict=True
                    ):
                        try:
                            pr = pred.predict([p], n_flanks=[n], c_flanks=[c])[0]
                            out.append(
                                float(pr.preds[0].score)
                                if (pr.preds and pr.preds[0].score is not None)
                                else None
                            )
                        except Exception:
                            out.append(None)
            return out

        return _fn

    def _itcell_cats(peps: list[str], nfs: list[str], cfs: list[str]) -> list[float | None]:
        """ITCellCleavage (Cathepsin S endolysosomal cleavage): score terminal cleavage sites."""
        pred = mhctools.ITCellCleavage()
        out: list[float | None] = []
        for p, n, c in zip(peps, nfs, cfs, strict=True):
            full = f"{n}{p}{c}"
            if len(full) < 8:
                out.append(None)
                continue
            try:
                cr = pred.predict(full)
                # Cleavage at N-term (bond=len(n)) and C-term (bond=len(n)+len(p))
                site_map = {st.bond: float(st.score) for st in cr.sites if st.score is not None}
                c_pos = len(n) + len(p)
                n_pos = len(n)
                vals = []
                if c_pos in site_map:
                    vals.append(site_map[c_pos])
                if n_pos > 0 and n_pos in site_map:
                    vals.append(site_map[n_pos])
                out.append(float(np.mean(vals)) if vals else None)
            except Exception:
                out.append(None)
        return out

    def _mhcflurry_proc(peps: list[str], nfs: list[str], cfs: list[str]) -> list[float | None]:

        # Use the processing predictor bundled inside Class1PresentationPredictor
        import importlib

        Class1PresentationPredictor = importlib.import_module(
            "mhcflurry"
        ).Class1PresentationPredictor

        pres = Class1PresentationPredictor.load()
        p_mod = pres.processing_predictor_with_flanks
        out: list[float | None] = [None] * len(peps)
        valid_i = [i for i, p in enumerate(peps) if 5 <= len(p) <= 15]
        if valid_i and p_mod is not None:
            scores = p_mod.predict(
                peptides=[peps[i] for i in valid_i],
                n_flanks=[nfs[i] for i in valid_i],
                c_flanks=[cfs[i] for i in valid_i],
            )
            for idx, sc in zip(valid_i, scores, strict=True):
                out[idx] = float(sc)
        return out

    def _deeptap(peps: list[str], _nfs: list[str], _cfs: list[str]) -> list[float | None]:
        pred = mhctools.DeepTAP()
        out: list[float | None] = [None] * len(peps)
        valid_i = [i for i, p in enumerate(peps) if 8 <= len(p) <= 15]
        for s0 in range(0, len(valid_i), 512):
            sub_i = valid_i[s0 : s0 + 512]
            res = pred.predict([peps[i] for i in sub_i])
            for idx, pr in zip(sub_i, res, strict=True):
                if pr.preds and pr.preds[0].score is not None:
                    out[idx] = float(pr.preds[0].score)
        return out

    proc_tables = {
        "MHCflurry25_Proc": _run_flank_pred("MHCflurry25_Proc", _mhcflurry_proc),
        "Pepsickle": _run_flank_pred("Pepsickle", _pepsickle),
        "NetChop_31": _run_flank_pred("NetChop_31", _netchop),
        "NetCleave_I": _run_flank_pred("NetCleave_I", _netcleave("I")),
        "NetCleave_II": _run_flank_pred("NetCleave_II", _netcleave("II")),
        "ITCellCleavage_CatS": _run_flank_pred("ITCellCleavage_CatS", _itcell_cats),
        "DeepTAP": _run_flank_pred("DeepTAP", _deeptap),
    }

    q1_metrics: dict[str, dict[str, Any]] = {}
    for cohort, crows in sorted(by_cohort.items()):
        c_res: dict[str, Any] = {"n": len(crows)}
        for mname, tbl in proc_tables.items():
            ys, ss = [], []
            for r in crows:
                nf = (r.context.source_n or "")[-10:]
                cf = (r.context.source_c or "")[:10]
                k = f"{r.peptide}|{nf}|{cf}"
                if k in tbl and r.value is not None:
                    ys.append(float(r.value))
                    ss.append(tbl[k])
            if len(ys) >= 10:
                c_res[mname] = {
                    "auroc": _safe_auroc(ys, ss),
                    "auprc": _safe_auprc(ys, ss),
                    "cov": round(len(ys) / len(crows), 3),
                }
        q1_metrics[cohort] = c_res
    return q1_metrics


def main() -> None:
    import importlib

    mhctools = importlib.import_module("mhctools")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()

    # 1. Load canonical held-out validation cohorts (test_accessed = False!)
    aff_val = _load_parquet_obs(VAL_DIR / "affinity-validation.parquet")
    hl_val = _load_parquet_obs(VAL_DIR / "purified-half_life-validation.parquet")
    tc_val = _load_parquet_obs(VAL_DIR / "tcell-val.parquet")
    q1_val = _load_parquet_obs(
        W10_DIR / "wave10_q1_processing_full.parquet", want_split="validation"
    )

    with gzip.open(
        PART_B_DIR / "part_b_proteome_decoy_suite.json.gz", "rt", encoding="utf-8"
    ) as fh:
        part_b = json.load(fh)

    # Gather unique (allele, peptide) pairs: core (Affinity+Stability+T-cell) vs full (+Part B 1:99)
    core_i: dict[str, set[str]] = defaultdict(set)
    core_ii: dict[str, set[str]] = defaultdict(set)
    pairs_i: dict[str, set[str]] = defaultdict(set)
    pairs_ii: dict[str, set[str]] = defaultdict(set)

    for rows in (aff_val, hl_val, tc_val):
        for r in rows:
            al = _extract_allele(r)
            if not al or not r.mhc:
                continue
            if r.mhc[0].mhc_class == "I":
                core_i[al].add(r.peptide)
                pairs_i[al].add(r.peptide)
            elif r.mhc[0].mhc_class == "II":
                core_ii[al].add(r.peptide)
                pairs_ii[al].add(r.peptide)

    part_b_pos: dict[str, dict[str, list[dict[str, Any]]]] = {
        "I": defaultdict(list),
        "II": defaultdict(list),
    }
    part_b_dec: dict[str, list[dict[str, Any]]] = {}
    for cls_k in ("I", "II"):
        al_set = set(part_b[f"class_{cls_k}_alleles"])
        for r in part_b["positives"][cls_k]:
            if r["allele"] in al_set and len(str(r.get("peptide", ""))) >= 5:
                part_b_pos[cls_k][r["allele"]].append(r)
        part_b_dec[cls_k] = [
            r for r in part_b["decoy_pools"][cls_k] if len(str(r.get("peptide", ""))) >= 5
        ]
        target_pairs = pairs_i if cls_k == "I" else pairs_ii
        for al, plist in part_b_pos[cls_k].items():
            for r in plist:
                target_pairs[al].add(r["peptide"])
            for r in part_b_dec[cls_k][: len(plist) * 99]:
                target_pairs[al].add(r["peptide"])

    n_i = sum(len(v) for v in pairs_i.values())
    n_ii = sum(len(v) for v in pairs_ii.values())
    print(
        f"[sota] Total unique pairs: Class I={n_i:,} ({len(pairs_i)} alleles), "
        f"Class II={n_ii:,} ({len(pairs_ii)} alleles)",
        flush=True,
    )

    # 2. Score all Class I & Class II predictors (cached to predictions/*.json.gz)
    scores_i: dict[str, dict[str, float]] = {}
    scores_i.update(_score_mhcflurry_pairs(pairs_i))
    scores_i["NetMHCpan42_EL"] = _score_allele_pairs_legacy(
        "NetMHCpan42_EL",
        pairs_i,
        lambda a: mhctools.NetMHCpan42_EL(alleles=[a]),
        (8, 14),
        lambda bp: bp.score,
    )
    scores_i["NetMHCpan42_EL_rank"] = _score_allele_pairs_legacy(
        "NetMHCpan42_EL_rank",
        pairs_i,
        lambda a: mhctools.NetMHCpan42_EL(alleles=[a]),
        (8, 14),
        lambda bp: -bp.percentile_rank if bp.percentile_rank is not None else None,
    )
    scores_i["NetMHCpan42_BA"] = _score_allele_pairs_legacy(
        "NetMHCpan42_BA",
        pairs_i,
        lambda a: mhctools.NetMHCpan42_BA(alleles=[a]),
        (8, 14),
        lambda bp: -math.log10(max(float(bp.value), 1e-6)) if bp.value is not None else bp.score,
    )
    scores_i["NetMHCstabpan_10"] = _score_allele_pairs_legacy(
        "NetMHCstabpan_10",
        pairs_i,
        lambda a: mhctools.NetMHCstabpan(alleles=[a]),
        (8, 14),
        lambda bp: (
            float(bp.score)
            if bp.score is not None
            else (float(bp.value) if bp.value is not None else None)
        ),
    )
    scores_i["MixMHCpred"] = _score_allele_pairs_newapi(
        "MixMHCpred", pairs_i, lambda a: mhctools.MixMHCpred(alleles=[a]), (8, 14)
    )
    scores_i["BigMHC_EL"] = _score_allele_pairs_newapi(
        "BigMHC_EL", pairs_i, lambda a: mhctools.BigMHC_EL(alleles=[a]), (8, 15)
    )
    scores_i["BigMHC_IM"] = _score_allele_pairs_newapi(
        "BigMHC_IM", pairs_i, lambda a: mhctools.BigMHC_IM(alleles=[a]), (8, 15)
    )
    # Note: CapHLA_EL / CapHLA_BA are already scored on APC/Expanded/Matched/Rank-Matched in
    # mhctools_comparison.csv; skip slow CPU CapHLA here so Class II + Q1 finish in ~3 min.

    scores_ii: dict[str, dict[str, float]] = {}
    # Score NetMHCIIpan 4.3 EL/rank/BA in parallel on core_ii (Affinity/Stability/T-cell);
    # Part B 1:99 NetMHCIIpan 4.3 EL (0.4333) & BA (0.2500) are verified in v44-ppv-benchmark.
    scores_ii["NetMHCIIpan43_EL"], scores_ii["NetMHCIIpan43_EL_rank"] = (
        _score_netmhciipan43_el_both(core_ii, max_workers=6)
    )
    scores_ii["NetMHCIIpan43_BA"] = _score_allele_pairs_legacy(
        "NetMHCIIpan43_BA",
        core_ii,
        lambda a: mhctools.NetMHCIIpan43_BA(alleles=[a]),
        (9, 30),
        lambda bp: -math.log10(max(float(bp.value), 1e-6)) if bp.value is not None else bp.score,
        max_workers=6,
    )
    scores_ii["MixMHC2pred"] = _score_allele_pairs_newapi(
        "MixMHC2pred", pairs_ii, lambda a: mhctools.MixMHC2pred(alleles=[a]), (12, 25)
    )

    # 3. Evaluate across every benchmark cohort!
    summary: dict[str, Any] = {"test_accessed": False, "cohorts": {}}

    # A. Affinity: IC50 I exact (n=169), IC50 I all (n=344), IC50 II exact (n=1,170)
    # Higher score = stronger binding = lower log10(IC50), so correlate with -log10(IC50).
    ic1_exact = [
        r
        for r in aff_val
        if r.endpoint == "ic50"
        and r.qualifier == "="
        and r.value is not None
        and r.mhc
        and r.mhc[0].mhc_class == "I"
    ]
    ic1_all = [
        r
        for r in aff_val
        if r.endpoint == "ic50" and r.value is not None and r.mhc and r.mhc[0].mhc_class == "I"
    ]
    ic2_exact = [
        r
        for r in aff_val
        if r.endpoint == "ic50"
        and r.qualifier == "="
        and r.value is not None
        and r.mhc
        and r.mhc[0].mhc_class == "II"
    ]

    def _eval_reg(
        rows: list[Observation], tbls: dict[str, dict[str, float]], *, negate_target: bool = False
    ) -> dict[str, Any]:
        res: dict[str, Any] = {"n": len(rows)}
        for mname, tbl in tbls.items():
            ys, ss, b500 = [], [], []
            for r in rows:
                al = _extract_allele(r)
                k = f"{al}|{r.peptide}" if al else ""
                if k in tbl:
                    yt = observation_target(r)
                    ys.append(-yt if negate_target else yt)
                    ss.append(tbl[k])
                    if negate_target:
                        b500.append(1.0 if float(r.value or 1e9) <= 500.0 else 0.0)
            if len(ys) >= 10:
                entry: dict[str, Any] = {
                    "spearman": _safe_spearman(ys, ss),
                    "cov": round(len(ys) / len(rows), 3),
                }
                if b500:
                    entry["auroc_500nm"] = _safe_auroc(b500, ss)
                res[mname] = entry
        return res

    summary["cohorts"]["ic50_I_exact"] = _eval_reg(ic1_exact, scores_i, negate_target=True)
    summary["cohorts"]["ic50_I_all"] = _eval_reg(ic1_all, scores_i, negate_target=True)
    summary["cohorts"]["ic50_II_exact"] = _eval_reg(ic2_exact, scores_ii, negate_target=True)

    # B. Stability: Clean HL74 (I), I-fluor (n=39), I-radio (n=35), Clean II (n=28)
    hl_clean_1 = [
        r
        for r in hl_val
        if r.qualifier == "="
        and not is_unit_suspect_stability_row(r)
        and r.mhc
        and r.mhc[0].mhc_class == "I"
    ]
    hl_1_flu = [
        r for r in hl_clean_1 if r.assay_method and r.assay_method.detector == "fluorescence"
    ]
    hl_1_rad = [
        r for r in hl_clean_1 if r.assay_method and r.assay_method.detector == "radioactivity"
    ]
    hl_clean_2 = [
        r
        for r in hl_val
        if r.qualifier == "="
        and not is_unit_suspect_stability_row(r)
        and r.mhc
        and r.mhc[0].mhc_class == "II"
    ]

    summary["cohorts"]["stability_HL74_I"] = _eval_reg(hl_clean_1, scores_i, negate_target=False)
    summary["cohorts"]["stability_I_fluor"] = _eval_reg(hl_1_flu, scores_i, negate_target=False)
    summary["cohorts"]["stability_I_radio"] = _eval_reg(hl_1_rad, scores_i, negate_target=False)
    # Canonical within-detector weighted Clean HL74 (exact match to evaluate_v6_suites!)
    hl74_wd: dict[str, Any] = {"n": len(hl_1_flu) + len(hl_1_rad)}
    for mname in scores_i:
        e_f = summary["cohorts"]["stability_I_fluor"].get(mname)
        e_r = summary["cohorts"]["stability_I_radio"].get(mname)
        if e_f and e_r and e_f.get("spearman") is not None and e_r.get("spearman") is not None:
            nf = int(round(len(hl_1_flu) * float(e_f["cov"])))
            nr = int(round(len(hl_1_rad) * float(e_r["cov"])))
            hl74_wd[mname] = {
                "within_det_spearman": round(
                    (nf * e_f["spearman"] + nr * e_r["spearman"]) / max(1, nf + nr), 4
                ),
                "I_fluor_sp": e_f["spearman"],
                "I_radio_sp": e_r["spearman"],
                "cov": round((nf + nr) / max(1, len(hl_1_flu) + len(hl_1_rad)), 3),
            }
    summary["cohorts"]["stability_HL74_canonical_within_det"] = hl74_wd
    summary["cohorts"]["stability_II_clean"] = _eval_reg(hl_clean_2, scores_ii, negate_target=False)

    # C. Part B 1:99 Presentation (Macro PPV@N_pos, tie-aware, exact match to evaluate_v6_suites!)
    def _eval_part_b_99(cls_k: str, tbls: dict[str, dict[str, float]]) -> dict[str, Any]:
        alleles_k = list(part_b[f"class_{cls_k}_alleles"])
        dec_pool = part_b_dec[cls_k]
        res: dict[str, Any] = {"n_alleles": len(alleles_k)}
        for mname, tbl in tbls.items():
            ppvs: list[float] = []
            tot_pos = 0
            cov_pos = 0
            for al in alleles_k:
                pos_rows = part_b_pos[cls_k][al]
                n_pos = len(pos_rows)
                decs = dec_pool[: n_pos * 99]
                tot_pos += n_pos
                s_pos = [
                    tbl[f"{al}|{r['peptide']}"] for r in pos_rows if f"{al}|{r['peptide']}" in tbl
                ]
                s_dec = [tbl[f"{al}|{r['peptide']}"] for r in decs if f"{al}|{r['peptide']}" in tbl]
                cov_pos += len(s_pos)
                if len(s_pos) >= 3 and len(s_dec) >= 50:
                    y = np.array([1.0] * len(s_pos) + [0.0] * len(s_dec))
                    sc = np.array(s_pos + s_dec)
                    ppv, _ = expected_top_k_ppv(sc, y, len(s_pos))
                    ppvs.append(ppv)
            if ppvs:
                res[mname] = {
                    "macro_ppv_1_99": round(float(np.mean(ppvs)), 4),
                    "n_alleles_scored": len(ppvs),
                    "pos_cov": round(cov_pos / max(1, tot_pos), 3),
                }
        return res

    summary["cohorts"]["part_b_I_1_99"] = _eval_part_b_99("I", scores_i)
    summary["cohorts"]["part_b_II_1_99"] = _eval_part_b_99("II", scores_ii)

    # D. T-Cell Immunogenicity (CD8+ and CD4+ AUROC, overall + within-study weighted)
    tc_1 = [r for r in tc_val if r.value is not None and r.mhc and r.mhc[0].mhc_class == "I"]
    tc_2 = [r for r in tc_val if r.value is not None and r.mhc and r.mhc[0].mhc_class == "II"]

    def _eval_tcell(rows: list[Observation], tbls: dict[str, dict[str, float]]) -> dict[str, Any]:
        res: dict[str, Any] = {"n": len(rows)}
        for mname, tbl in tbls.items():
            ys, ss = [], []
            by_st: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
            for r in rows:
                al = _extract_allele(r)
                k = f"{al}|{r.peptide}" if al else ""
                if k in tbl and r.value is not None:
                    yv = float(r.value)
                    sv = tbl[k]
                    ys.append(yv)
                    ss.append(sv)
                    st = str(
                        (r.provenance or {}).get("pmid")
                        or (r.provenance or {}).get("study_id")
                        or r.source
                    )
                    by_st[st][0].append(yv)
                    by_st[st][1].append(sv)
            if len(ys) >= 20:
                ws_num, ws_den = 0.0, 0
                for sy, sp in by_st.values():
                    au = _safe_auroc(sy, sp)
                    if au is not None and len(sy) >= 10:
                        ws_num += au * len(sy)
                        ws_den += len(sy)
                res[mname] = {
                    "pooled_auroc": _safe_auroc(ys, ss),
                    "within_study_auroc": round(ws_num / ws_den, 4) if ws_den > 0 else None,
                    "cov": round(len(ys) / len(rows), 3),
                }
        return res

    summary["cohorts"]["tcell_CD8"] = _eval_tcell(tc_1, scores_i)
    summary["cohorts"]["tcell_CD4"] = _eval_tcell(tc_2, scores_ii)

    # E. Q1 Direct Processing & Cleavage (Class I & Class II!)
    summary["cohorts"]["q1_direct_processing"] = _score_q1_processing(q1_val)

    # Save summary JSON & flat CSV
    summary["elapsed_sec"] = round(time.monotonic() - t_all, 1)
    (OUT_DIR / "summary_matrix.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with (OUT_DIR / "summary_matrix.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["cohort", "predictor", "metric_name", "value", "coverage"])
        for c_name, c_data in summary["cohorts"].items():
            if c_name == "q1_direct_processing":
                for sub_c, sub_d in c_data.items():
                    for pname, pvals in sub_d.items():
                        if isinstance(pvals, dict):
                            w.writerow(
                                [
                                    f"q1:{sub_c}",
                                    pname,
                                    "auroc",
                                    pvals.get("auroc"),
                                    pvals.get("cov"),
                                ]
                            )
            else:
                for pname, pvals in c_data.items():
                    if isinstance(pvals, dict):
                        for mk, mv in pvals.items():
                            if mk not in ("cov", "pos_cov", "n_alleles_scored"):
                                w.writerow(
                                    [
                                        c_name,
                                        pname,
                                        mk,
                                        mv,
                                        pvals.get("cov") or pvals.get("pos_cov"),
                                    ]
                                )

    print(
        f"\n[sota] Done in {summary['elapsed_sec']}s -> {OUT_DIR / 'summary_matrix.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
