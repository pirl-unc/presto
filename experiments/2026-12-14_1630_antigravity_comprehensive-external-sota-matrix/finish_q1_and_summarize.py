#!/usr/bin/env python3
"""Fast parallel Q1 scoring + unified summary_matrix.{json,csv} builder.

Reads all cached prediction tables in ``predictions/*.json.gz``, finishes scoring
``NetCleave_I``, ``NetCleave_II``, ``DeepTAP``, ``ITCellCleavage_CatS``, and
6-worker parallel ``NetChop_31`` on held-out Q1 direct processing cohorts,
and writes ``summary_matrix.json`` + ``summary_matrix.csv``.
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
    "/Users/iskander/code/netmhc-bundle/bin:"
    + os.environ.get("PATH", "")
)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

from presto.data.modular import Observation  # noqa: E402
from presto.data.modular_sources import (  # noqa: E402
    PARQUET_MHC_CATALOG_KEY,
    _inflate_parquet_row,
)
from presto.training.train_v6 import (  # noqa: E402
    is_unit_suspect_stability_row,
    observation_target,
)
from presto.training.v6_release_gates import expected_top_k_ppv  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
VAL_DIR = ROOT / "artifacts/2026-12-10_canonical-val-parquet/parquet"
W10_DIR = ROOT / "artifacts/2026-12-13_wave10-holistic-hitlist"
PART_B_DIR = (
    ROOT
    / "experiments/2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark/results/inputs"
)
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "predictions"


def _safe_spearman(y: Sequence[float], s: Sequence[float]) -> float | None:
    if len(y) < 4 or float(np.std(y)) < 1e-12 or float(np.std(s)) < 1e-12:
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
    with gzip.open(CACHE_DIR / f"{name}.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(data, fh)


def _score_q1(q1_rows: list[Observation]) -> dict[str, dict[str, Any]]:
    import mhctools

    print(f"[Q1] Scoring {len(q1_rows)} held-out direct processing rows...", flush=True)
    by_cohort: dict[str, list[Observation]] = defaultdict(list)
    for r in q1_rows:
        enz = str(r.context.enzyme or "none")
        by_cohort[f"{r.source}__{enz}"].append(r)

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

    def _run(
        name: str,
        fn: Callable[[list[str], list[str], list[str]], list[float | None]],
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
        print(f"  [scored] q1_{name}: {len(mp)}/{len(item_keys)} in {time.monotonic() - t0:.1f}s", flush=True)
        return mp

    def _netcleave(cls_tag: str) -> Callable[[list[str], list[str], list[str]], list[float | None]]:
        def _fn(peps: list[str], nfs: list[str], cfs: list[str]) -> list[float | None]:
            pred = mhctools.NetCleave_I() if cls_tag == "I" else mhctools.NetCleave_II()
            out: list[float | None] = []
            for s0 in range(0, len(peps), 1024):
                p_sub, n_sub, c_sub = peps[s0 : s0 + 1024], nfs[s0 : s0 + 1024], cfs[s0 : s0 + 1024]
                try:
                    res = pred.predict(p_sub, n_flanks=n_sub, c_flanks=c_sub)
                    out.extend(
                        float(pr.preds[0].score)
                        if (pr.preds and pr.preds[0].score is not None)
                        else None
                        for pr in res
                    )
                except Exception:
                    for p, n, c in zip(p_sub, n_sub, c_sub, strict=True):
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

    def _deeptap(peps: list[str], _nfs: list[str], _cfs: list[str]) -> list[float | None]:
        pred = mhctools.DeepTAP()
        out: list[float | None] = [None] * len(peps)
        valid_i = [i for i, p in enumerate(peps) if 8 <= len(p) <= 15]
        for s0 in range(0, len(valid_i), 1024):
            sub_i = valid_i[s0 : s0 + 1024]
            res = pred.predict([peps[i] for i in sub_i])
            for idx, pr in zip(sub_i, res, strict=True):
                if pr.preds and pr.preds[0].score is not None:
                    out[idx] = float(pr.preds[0].score)
        return out

    def _itcell_cats(peps: list[str], nfs: list[str], cfs: list[str]) -> list[float | None]:
        pred = mhctools.ITCellCleavage()
        out: list[float | None] = []
        for p, n, c in zip(peps, nfs, cfs, strict=True):
            full = f"{n}{p}{c}"
            if len(full) < 8:
                out.append(None)
                continue
            try:
                cr = pred.predict(full)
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

    # Proteasome-only keys for NetChop 3.1 (32-bit QEMU binary; proteasome cleavage specialist)
    prot_keys = {
        f"{r.peptide}|{(r.context.source_n or '')[-10:]}|{(r.context.source_c or '')[:10]}"
        for r in q1_rows
        if "proteasome" in str(r.source).lower() or "soh2024" in str(r.source).lower()
    }

    def _netchop_parallel(peps: list[str], nfs: list[str], cfs: list[str]) -> list[float | None]:
        sel_idx = [i for i, k in enumerate(item_keys) if k in prot_keys]
        chunks = [
            (
                sel_idx[s0 : s0 + 512],
                [peps[i] for i in sel_idx[s0 : s0 + 512]],
                [nfs[i] for i in sel_idx[s0 : s0 + 512]],
                [cfs[i] for i in sel_idx[s0 : s0 + 512]],
            )
            for s0 in range(0, len(sel_idx), 512)
        ]

        def _one(ch: tuple[list[int], list[str], list[str], list[str]]) -> tuple[list[int], list[float | None]]:
            idxs, ps, ns, cs = ch
            pred = mhctools.NetChop()
            try:
                res = pred.predict(ps, n_flanks=ns, c_flanks=cs)
                return idxs, [
                    float(pr.preds[0].score)
                    if (pr.preds and pr.preds[0].score is not None)
                    else None
                    for pr in res
                ]
            except Exception:
                return idxs, [None] * len(ps)

        out: list[float | None] = [None] * len(peps)
        with ThreadPoolExecutor(max_workers=6) as pool:
            for idxs, vals in pool.map(_one, chunks):
                for idx, v in zip(idxs, vals, strict=True):
                    out[idx] = v
        return out

    proc_tables = {
        "MHCflurry25_Proc": _cache_load("q1_MHCflurry25_Proc") or {},
        "Pepsickle": _cache_load("q1_Pepsickle") or {},
        "NetCleave_I": _run("NetCleave_I", _netcleave("I")),
        "NetCleave_II": _run("NetCleave_II", _netcleave("II")),
        "DeepTAP": _run("DeepTAP", _deeptap),
        "ITCellCleavage_CatS": _run("ITCellCleavage_CatS", _itcell_cats),
        "NetChop_31": _run("NetChop_31", _netchop_parallel),
    }

    q1_metrics: dict[str, dict[str, Any]] = {}
    for cohort, crows in sorted(by_cohort.items()):
        c_res: dict[str, Any] = {"n": len(crows)}
        for mname, tbl in proc_tables.items():
            ys, ss = [], []
            for r in crows:
                k = f"{r.peptide}|{(r.context.source_n or '')[-10:]}|{(r.context.source_c or '')[:10]}"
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
    t0 = time.monotonic()
    aff_val = _load_parquet_obs(VAL_DIR / "affinity-validation.parquet")
    hl_val = _load_parquet_obs(VAL_DIR / "purified-half_life-validation.parquet")
    tc_val = _load_parquet_obs(VAL_DIR / "tcell-val.parquet")
    q1_val = _load_parquet_obs(W10_DIR / "wave10_q1_processing_full.parquet", want_split="validation")

    with gzip.open(PART_B_DIR / "part_b_proteome_decoy_suite.json.gz", "rt", encoding="utf-8") as fh:
        part_b = json.load(fh)

    part_b_pos: dict[str, dict[str, list[dict[str, Any]]]] = {"I": defaultdict(list), "II": defaultdict(list)}
    part_b_dec: dict[str, list[dict[str, Any]]] = {}
    for cls_k in ("I", "II"):
        al_set = set(part_b[f"class_{cls_k}_alleles"])
        for r in part_b["positives"][cls_k]:
            if r["allele"] in al_set and len(str(r.get("peptide", ""))) >= 5:
                part_b_pos[cls_k][r["allele"]].append(r)
        part_b_dec[cls_k] = [r for r in part_b["decoy_pools"][cls_k] if len(str(r.get("peptide", ""))) >= 5]

    scores_i = {
        k: (_cache_load(k) or {})
        for k in (
            "MHCflurry25_Pres",
            "MHCflurry25_BA_neglog10",
            "MHCflurry25_Proc",
            "NetMHCpan42_EL",
            "NetMHCpan42_EL_rank",
            "NetMHCpan42_BA",
            "NetMHCstabpan_10",
            "MixMHCpred",
            "BigMHC_EL",
            "BigMHC_IM",
        )
    }
    scores_ii = {
        k: (_cache_load(k) or {})
        for k in (
            "NetMHCIIpan43_EL",
            "NetMHCIIpan43_EL_rank",
            "NetMHCIIpan43_BA",
            "MixMHC2pred",
        )
    }

    summary: dict[str, Any] = {"test_accessed": False, "cohorts": {}}

    ic1_exact = [r for r in aff_val if r.endpoint == "ic50" and r.qualifier == "=" and r.value is not None and r.mhc and r.mhc[0].mhc_class == "I"]
    ic1_all = [r for r in aff_val if r.endpoint == "ic50" and r.value is not None and r.mhc and r.mhc[0].mhc_class == "I"]
    ic2_exact = [r for r in aff_val if r.endpoint == "ic50" and r.qualifier == "=" and r.value is not None and r.mhc and r.mhc[0].mhc_class == "II"]

    def _eval_reg(rows: list[Observation], tbls: dict[str, dict[str, float]], *, negate_target: bool = False) -> dict[str, Any]:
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
                entry: dict[str, Any] = {"spearman": _safe_spearman(ys, ss), "cov": round(len(ys) / len(rows), 3)}
                if b500:
                    entry["auroc_500nm"] = _safe_auroc(b500, ss)
                res[mname] = entry
        return res

    summary["cohorts"]["ic50_I_exact"] = _eval_reg(ic1_exact, scores_i, negate_target=True)
    summary["cohorts"]["ic50_I_all"] = _eval_reg(ic1_all, scores_i, negate_target=True)
    summary["cohorts"]["ic50_II_exact"] = _eval_reg(ic2_exact, scores_ii, negate_target=True)

    hl_clean_1 = [r for r in hl_val if r.qualifier == "=" and not is_unit_suspect_stability_row(r) and r.mhc and r.mhc[0].mhc_class == "I"]
    hl_1_flu = [r for r in hl_clean_1 if r.assay_method and r.assay_method.detector == "fluorescence"]
    hl_1_rad = [r for r in hl_clean_1 if r.assay_method and r.assay_method.detector == "radioactivity"]
    hl_clean_2 = [r for r in hl_val if r.qualifier == "=" and not is_unit_suspect_stability_row(r) and r.mhc and r.mhc[0].mhc_class == "II"]

    summary["cohorts"]["stability_HL74_I"] = _eval_reg(hl_clean_1, scores_i, negate_target=False)
    summary["cohorts"]["stability_I_fluor"] = _eval_reg(hl_1_flu, scores_i, negate_target=False)
    summary["cohorts"]["stability_I_radio"] = _eval_reg(hl_1_rad, scores_i, negate_target=False)
    hl74_wd: dict[str, Any] = {"n": len(hl_1_flu) + len(hl_1_rad)}
    for mname in scores_i:
        e_f = summary["cohorts"]["stability_I_fluor"].get(mname)
        e_r = summary["cohorts"]["stability_I_radio"].get(mname)
        if e_f and e_r and e_f.get("spearman") is not None and e_r.get("spearman") is not None:
            nf = int(round(len(hl_1_flu) * float(e_f["cov"])))
            nr = int(round(len(hl_1_rad) * float(e_r["cov"])))
            hl74_wd[mname] = {
                "within_det_spearman": round((nf * e_f["spearman"] + nr * e_r["spearman"]) / max(1, nf + nr), 4),
                "I_fluor_sp": e_f["spearman"],
                "I_radio_sp": e_r["spearman"],
                "cov": round((nf + nr) / max(1, len(hl_1_flu) + len(hl_1_rad)), 3),
            }
    summary["cohorts"]["stability_HL74_canonical_within_det"] = hl74_wd
    summary["cohorts"]["stability_II_clean"] = _eval_reg(hl_clean_2, scores_ii, negate_target=False)

    def _eval_part_b_99(cls_k: str, tbls: dict[str, dict[str, float]]) -> dict[str, Any]:
        alleles_k = list(part_b[f"class_{cls_k}_alleles"])
        dec_pool = part_b_dec[cls_k]
        res: dict[str, Any] = {"n_alleles": len(alleles_k)}
        for mname, tbl in tbls.items():
            ppvs: list[float] = []
            tot_pos, cov_pos = 0, 0
            for al in alleles_k:
                pos_rows = part_b_pos[cls_k][al]
                n_pos = len(pos_rows)
                decs = dec_pool[: n_pos * 99]
                tot_pos += n_pos
                s_pos = [tbl[f"{al}|{r['peptide']}"] for r in pos_rows if f"{al}|{r['peptide']}" in tbl]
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
                    yv, sv = float(r.value), tbl[k]
                    ys.append(yv)
                    ss.append(sv)
                    st = str((r.provenance or {}).get("pmid") or (r.provenance or {}).get("study_id") or r.source)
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
    summary["cohorts"]["q1_direct_processing"] = _score_q1(q1_val)

    summary["elapsed_sec"] = round(time.monotonic() - t0, 1)
    (OUT_DIR / "summary_matrix.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with (OUT_DIR / "summary_matrix.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["cohort", "predictor", "metric_name", "value", "coverage"])
        for c_name, c_data in summary["cohorts"].items():
            if c_name == "q1_direct_processing":
                for sub_c, sub_d in c_data.items():
                    for pname, pvals in sub_d.items():
                        if isinstance(pvals, dict):
                            w.writerow([f"q1:{sub_c}", pname, "auroc", pvals.get("auroc"), pvals.get("cov")])
            else:
                for pname, pvals in c_data.items():
                    if isinstance(pvals, dict):
                        for mk, mv in pvals.items():
                            if mk not in ("cov", "pos_cov", "n_alleles_scored"):
                                w.writerow([c_name, pname, mk, mv, pvals.get("cov") or pvals.get("pos_cov")])

    print(f"\n[sota] Done in {summary['elapsed_sec']}s -> {OUT_DIR / 'summary_matrix.json'}", flush=True)


if __name__ == "__main__":
    main()
