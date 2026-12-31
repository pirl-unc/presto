#!/usr/bin/env python3
"""Pin external SoTA baselines on strictly mutually-disjoint Hitlist v16 validation panels.

Constructs the EXACT same deterministic validation suites used by ``scripts/runplz_presto_v6.py``
against Hitlist ``v16`` (``split="validation"``, ``allow_test_split=False``, ``test_accessed=False``
enforced) with external-predictor training-set overlap excluded via ``training_set_overlap``:

  1. Disjoint Class II BA (``0% NetMHCIIpan 4.3``) — evaluated separately per assay
     (``by_assay``: competitive radioactivity IC50, competitive fluorescence IC50, etc.)
  2. ``#289`` Expanded Disjoint Class II Peptide-Family Panel (``3,596`` rows, ``289`` families,
     ``66`` studies) — both observation-weighted and family-balanced metrics per assay
  3. Disjoint Class I SA & MA Diploid Elution (``0% NetMHCpan 4.2 / MHCflurry / HLApollo``)
     — scored with ``BigMHC_EL``, ``MHCflurry 2.5 Pres``, and ``NetMHCpan 4.2 EL``
  4. Disjoint Class II SA & MA Diploid Elution (``0% NetMHCIIpan 4.3``)
     — scored with ``NetMHCIIpan 4.3 EL``
  5. Disjoint CD8+ & CD4+ T-cell Immunogenicity — evaluated separately per assay family
     — scored with ``BigMHC_IM``, ``NetMHCpan 4.2 EL``, and ``NetMHCIIpan 4.3 EL / BA``

Writes the canonical pinned external SoTA registry to:
  ``experiments/reports/verified_external_sota_v16_disjoint_2026-12-29.json``
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Sequence
import warnings

import numpy as np
import pyarrow.parquet as pq
from presto.training.metrics import safe_auprc, safe_auroc, safe_pearson, safe_spearman
from sklearn.metrics import average_precision_score, roc_auc_score

os.environ.setdefault("NETMHC_BUNDLE_HOME", "/Users/iskander/code/netmhc-bundle")
os.environ["PATH"] = (
    "/Users/iskander/code/MixMHC2pred-release:"
    "/Users/iskander/code/netmhc-bundle/bin:" + os.environ.get("PATH", "")
)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT.parent))

from presto.data.hitlist_v2_loader import (  # noqa: E402
    HitlistV2LoadPolicy,
    extract_nonoverlapping_val_observations,
    load_hitlist_v2_release,
    verify_loaded_overlap_sources,
)
from presto.data.modular import observation_target  # noqa: E402
from presto.data.peptide_family_validation import (  # noqa: E402
    _weighted_pearson,
    _weighted_spearman,
)
from presto.training.isolated_assay_eval import (  # noqa: E402
    DISJOINT_CLASS1_ELUTION_EXCL,
    DISJOINT_CLASS1_TCELL_EXCL,
    DISJOINT_CLASS2_BA_EXCL,
    DISJOINT_CLASS2_ELUTION_EXCL,
    DISJOINT_CLASS2_TCELL_EXCL,
    DISJOINT_ELUTION_SEEDS,
    DISJOINT_ELUTION_SUITE_SPECS,
    build_v16_largen_elution_suite,
    build_v16_multiallele_elution_suite,
    require_parquet_columns,
)
from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler  # noqa: E402
from presto.training.v6_release_gates import expected_top_k_ppv  # noqa: E402

V16_DIR = Path.home() / ".hitlist" / "releases" / "v16"
PF289_PATH = (
    REPO_ROOT
    / "artifacts"
    / "2026-12-29_peptide-family-validation-v16"
    / "peptide_family_val_panel.parquet"
)
STAB_SOTA_PATH = (
    REPO_ROOT / "experiments" / "reports" / "verified_external_sota_v14_stability_2026-12-25.json"
)
CACHE_DIR = REPO_ROOT / "artifacts" / "cache" / "v16_disjoint_external_sota_preds"
OUT_PATH = (
    REPO_ROOT / "experiments" / "reports" / "verified_external_sota_v16_disjoint_2026-12-29.json"
)


def _safe_spearman(y: Any, s: Any) -> float | None:
    return safe_spearman(y, s, min_n=5, decimals=4)


def _safe_pearson(y: Any, s: Any) -> float | None:
    return safe_pearson(y, s, min_n=5, decimals=4)


def _safe_auroc(y: Sequence[int], s: Sequence[float]) -> float | None:
    return safe_auroc(y, s, min_n=5, decimals=4)


def _safe_auprc(y: Sequence[int], s: Sequence[float]) -> float | None:
    return safe_auprc(y, s, min_n=5, decimals=4)


_HUMAN_CLASS1_PREFIXES = ("A*", "B*", "C*", "E*", "F*", "G*")
_HUMAN_CLASS2_PREFIXES = ("DRA", "DRB", "DQA", "DQB", "DPA", "DPB")


def _maybe_prefix_hla(token: str, *, prefixes: tuple[str, ...]) -> str:
    s = str(token or "").strip()
    if not s:
        return s
    su = s.upper()
    if su.startswith("HLA-"):
        return s
    if su.startswith(prefixes):
        return f"HLA-{s}"
    return s


def _normalize_allele_for_mhctools(allele: str, *, mhc_class: str) -> str | None:
    s = str(allele or "").strip()
    if not s:
        return None
    if mhc_class == "I":
        if "/" in s:
            parts = [p.strip() for p in s.split("/") if p.strip()]
            s = next((p for p in parts if "B2M" not in p.upper()), parts[0])
        return _maybe_prefix_hla(s, prefixes=_HUMAN_CLASS1_PREFIXES)
    # Class II: NetMHCIIpan expects DRB1*01:02 (without DRA) or HLA-DQA1*01:01/DQB1*05:01,
    # and non-human alleles like BoLA-DRB3*011:01 or H2-IA*b WITHOUT an HLA- prefix!
    if "/" in s:
        p1, p2 = [p.strip() for p in s.split("/", 1)]
        if "DRA" in p1.upper() and (
            p1.upper().startswith(("HLA-DRA", "DRA")) or p2.upper().startswith(("HLA-DRB", "DRB"))
        ):
            return _maybe_prefix_hla(p2, prefixes=_HUMAN_CLASS2_PREFIXES)
        if "DRA" in p2.upper() and (
            p2.upper().startswith(("HLA-DRA", "DRA")) or p1.upper().startswith(("HLA-DRB", "DRB"))
        ):
            return _maybe_prefix_hla(p1, prefixes=_HUMAN_CLASS2_PREFIXES)
        p1_c = _maybe_prefix_hla(p1, prefixes=_HUMAN_CLASS2_PREFIXES)
        p2_c = p2.replace("HLA-", "").replace("hla-", "") if p1_c.upper().startswith("HLA-") else p2
        return f"{p1_c}/{p2_c}"
    return _maybe_prefix_hla(s, prefixes=_HUMAN_CLASS2_PREFIXES)


def _extract_mhc_allele_str(mhc_obj: Any) -> str | None:
    prov = getattr(mhc_obj, "provenance", None) or {}
    raw = (
        prov.get("allele")
        or prov.get("mhc_name")
        or prov.get("canonical_allele")
        or getattr(mhc_obj, "name", None)
    )
    if not raw:
        cands = prov.get("catalog_alleles")
        if isinstance(cands, list) and cands:
            raw = "/".join(str(x) for x in cands[:2])
    if not raw:
        return None
    return _normalize_allele_for_mhctools(
        str(raw), mhc_class=str(getattr(mhc_obj, "mhc_class", "I"))
    )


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


def _score_legacy_parallel(
    name: str,
    pairs_by_allele: dict[str, set[str]],
    factory: Callable[[str], Any],
    len_bounds: tuple[int, int],
    extract_fn: Callable[[Any], float | None],
    *,
    max_workers: int = 4,
) -> dict[str, float]:
    cached = _cache_load(name) or {}
    work = [
        (
            al,
            sorted(
                {
                    p
                    for p in peps
                    if len_bounds[0] <= len(p) <= len_bounds[1] and f"{al}|{p}" not in cached
                }
            ),
        )
        for al, peps in sorted(pairs_by_allele.items())
    ]
    work = [(al, v) for al, v in work if v]
    if not work:
        print(f"  [cached] {name}: {len(cached):,} pairs (100% cache hit)", flush=True)
        return cached
    t0 = time.monotonic()
    out = dict(cached)
    ok, fail = 0, 0

    def _one(item: tuple[str, list[str]]) -> tuple[str, dict[str, float] | None]:
        al, valid = item
        try:
            pred = factory(al)
            sub: dict[str, float] = {}
            # Chunk large lists to avoid overly huge temp files
            for i0 in range(0, len(valid), 10_000):
                res = pred.predict_peptides(valid[i0 : i0 + 10_000])
                for bp in res:
                    v = extract_fn(bp)
                    if v is not None and math.isfinite(float(v)):
                        sub[f"{al}|{bp.peptide}"] = float(v)
            return al, sub
        except Exception as exc:
            print(f"    [warn] {name} failed on {al}: {exc}", flush=True)
            return al, None

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for _al, sub in pool.map(_one, work):
            if sub is not None:
                out.update(sub)
                ok += 1
            else:
                fail += 1
    _cache_save(name, out)
    print(
        f"  [scored] {name}: {len(out):,} pairs "
        f"(+{len(out) - len(cached):,} new, {ok} ok / {fail} fail) "
        f"in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return out


def _score_predict_api(
    name: str,
    pairs_by_allele: dict[str, set[str]],
    factory: Callable[[str], Any],
    len_bounds: tuple[int, int],
    *,
    allele_independent: bool = False,
) -> dict[str, float]:
    """Score mhctools new-API predictors exposing ``.predict(peptides)`` -> ``PeptideResult``."""
    cached = _cache_load(name) or {}
    missing_by_al: dict[str, list[str]] = {}
    for al, peps in sorted(pairs_by_allele.items()):
        valid = sorted(
            {
                p
                for p in peps
                if len_bounds[0] <= len(p) <= len_bounds[1] and f"{al}|{p}" not in cached
            }
        )
        if valid:
            missing_by_al[al] = valid
    if not missing_by_al:
        print(f"  [cached] {name}: {len(cached):,} pairs (100% cache hit)", flush=True)
        return cached
    t0 = time.monotonic()
    out = dict(cached)
    ok, fail = 0, 0
    if allele_independent:
        uniq_peps = sorted({p for vs in missing_by_al.values() for p in vs})
        pep_score: dict[str, float] = {}
        try:
            pred = factory("")
            res = pred.predict(uniq_peps)
            for pr in res:
                if pr.preds:
                    p0 = pr.preds[0]
                    v = p0.score if p0.score is not None else p0.value
                    if v is not None and math.isfinite(float(v)):
                        pep_score[str(pr.peptide)] = float(v)
            for al, valid in missing_by_al.items():
                for p in valid:
                    if p in pep_score:
                        out[f"{al}|{p}"] = pep_score[p]
                ok += 1
        except Exception as exc:
            print(f"    [warn] {name} failed: {exc}", flush=True)
            fail += 1
    else:
        for al, valid in sorted(missing_by_al.items()):
            try:
                pred = factory(al)
                res = pred.predict(valid)
                for pr in res:
                    if pr.preds:
                        p0 = pr.preds[0]
                        v = p0.score if p0.score is not None else p0.value
                        if v is not None and math.isfinite(float(v)):
                            out[f"{al}|{pr.peptide}"] = float(v)
                ok += 1
            except Exception:
                fail += 1
    _cache_save(name, out)
    print(
        f"  [scored] {name}: {len(out):,} pairs "
        f"(+{len(out) - len(cached):,} new, {ok} ok / {fail} fail) "
        f"in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return out


def _score_newapi(
    name: str,
    pairs_by_allele: dict[str, set[str]],
    factory: Callable[[str], Any],
    len_bounds: tuple[int, int],
    *,
    chunk_size: int = 8192,
) -> dict[str, float]:
    cached = _cache_load(name) or {}
    missing_by_al: dict[str, list[str]] = {}
    for al, peps in sorted(pairs_by_allele.items()):
        valid = sorted(
            {
                p
                for p in peps
                if len_bounds[0] <= len(p) <= len_bounds[1] and f"{al}|{p}" not in cached
            }
        )
        if valid:
            missing_by_al[al] = valid
    if not missing_by_al:
        print(f"  [cached] {name}: {len(cached):,} pairs (100% cache hit)", flush=True)
        return cached
    t0 = time.monotonic()
    out = dict(cached)
    ok, fail = 0, 0
    probe_al = "HLA-A*02:01"
    shared = factory(probe_al)
    all_pairs: list[tuple[str, str]] = []
    for al, valid in sorted(missing_by_al.items()):
        try:
            test_res = shared.predict_pairs([(valid[0], al)])
            ok += 1
            for pr in test_res:
                if pr.preds:
                    p0 = pr.preds[0]
                    v = p0.score if p0.score is not None else p0.value
                    if v is not None and math.isfinite(float(v)):
                        out[f"{al}|{pr.peptide}"] = float(v)
            for p in valid[1:]:
                all_pairs.append((p, al))
        except Exception:
            fail += 1
    tot_new = len(all_pairs)
    for s0 in range(0, tot_new, int(chunk_size)):
        ch = all_pairs[s0 : s0 + int(chunk_size)]
        res = shared.predict_pairs(ch)
        for (_, al), pr in zip(ch, res, strict=True):
            if pr.preds:
                p0 = pr.preds[0]
                v = p0.score if p0.score is not None else p0.value
                if v is not None and math.isfinite(float(v)):
                    out[f"{al}|{pr.peptide}"] = float(v)
        done = min(tot_new, s0 + int(chunk_size))
        if done == tot_new or (done % (int(chunk_size) * 4) == 0):
            dt = max(time.monotonic() - t0, 1e-6)
            print(
                f"    [{name}] {done:,}/{tot_new:,} new pairs ({done / dt:.0f} pairs/s)",
                flush=True,
            )
    _cache_save(name, out)
    print(
        f"  [scored] {name}: {len(out):,} pairs ({ok} ok / {fail} fail) "
        f"in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return out


def _score_mhcflurry_pres(pairs_by_allele: dict[str, set[str]]) -> dict[str, float]:
    cached = _cache_load("MHCflurry25_Pres") or {}
    missing_by_al: dict[str, list[str]] = {}
    for al, peps in sorted(pairs_by_allele.items()):
        valid = sorted({p for p in peps if 5 <= len(p) <= 15 and f"{al}|{p}" not in cached})
        if valid:
            missing_by_al[al] = valid
    if not missing_by_al:
        print(f"  [cached] MHCflurry25_Pres: {len(cached):,} pairs (100% cache hit)", flush=True)
        return cached
    t0 = time.monotonic()
    Class1PresentationPredictor = importlib.import_module("mhcflurry").Class1PresentationPredictor
    pred = Class1PresentationPredictor.load()
    supported = set(pred.supported_alleles)
    out = dict(cached)
    ok, fail = 0, 0
    for al, valid in sorted(missing_by_al.items()):
        if al not in supported:
            fail += 1
            continue
        df = pred.predict(
            peptides=valid, alleles=[al], include_affinity_percentile=False, verbose=0
        )
        for row in df.itertuples():
            out[f"{al}|{row.peptide}"] = float(row.presentation_score)
        ok += 1
    _cache_save("MHCflurry25_Pres", out)
    print(
        f"  [scored] MHCflurry25_Pres: {len(out):,} pairs ({ok} ok / {fail} fail) "
        f"in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return out


def _eval_sa_elution_external(
    suite: Sequence[dict[str, Any]],
    score_tbl: dict[str, float],
    *,
    mhc_class: str,
) -> dict[str, Any]:
    ppv99_l, top01_l, auroc_l, auprc_l = [], [], [], []
    per_al: dict[str, dict[str, Any]] = {}
    tot_pos, tot_dec, scored_pos, scored_dec = 0, 0, 0, 0
    for entry in suite:
        al_norm = _extract_mhc_allele_str(entry["mhc"])
        if not al_norm:
            continue
        pos = entry["positives"]
        dec = entry["decoys"]
        tot_pos += len(pos)
        tot_dec += len(dec)
        p_scores = [score_tbl.get(f"{al_norm}|{p}") for p in pos]
        d_scores = [score_tbl.get(f"{al_norm}|{d}") for d in dec]
        # Keep scored pairs (report exact coverage)
        p_ok = [float(x) for x in p_scores if x is not None and math.isfinite(float(x))]
        d_ok = [float(x) for x in d_scores if x is not None and math.isfinite(float(x))]
        if len(p_ok) < 5 or len(d_ok) < 50:
            continue
        scored_pos += len(p_ok)
        scored_dec += len(d_ok)
        y = np.concatenate([np.ones(len(p_ok), dtype=int), np.zeros(len(d_ok), dtype=int)])
        s = np.asarray(p_ok + d_ok, dtype=np.float64)
        ppv99 = float(expected_top_k_ppv(s, y, k=len(p_ok))[0])
        k01 = max(1, int(round(0.001 * len(y))))
        top01 = float(expected_top_k_ppv(s, y, k=k01)[0])
        au = float(roc_auc_score(y, s))
        ap = float(average_precision_score(y, s))
        ppv99_l.append(ppv99)
        top01_l.append(top01)
        auroc_l.append(au)
        auprc_l.append(ap)
        per_al[al_norm] = {
            "n_pos_scored": len(p_ok),
            "n_pos_total": len(pos),
            "ppv_1to99": round(ppv99, 4),
            "ppv_top0_1pct": round(top01, 4),
            "auprc": round(ap, 4),
            "auroc": round(au, 4),
        }
    if not ppv99_l:
        return {}
    return {
        "n_alleles_scored": len(ppv99_l),
        "n_alleles_total": len(suite),
        "n_pos_scored": scored_pos,
        "n_pos_total": tot_pos,
        "coverage_pos": round(scored_pos / max(1, tot_pos), 4),
        "ppv_1to99": round(float(np.mean(ppv99_l)), 4),
        "ppv_top0_1pct": round(float(np.mean(top01_l)), 4),
        "auprc": round(float(np.mean(auprc_l)), 4),
        "auroc": round(float(np.mean(auroc_l)), 4),
        "per_allele": per_al,
    }


def _eval_ma_elution_external(
    suite: Sequence[dict[str, Any]],
    score_tbl: dict[str, float],
    *,
    mhc_class: str,
) -> dict[str, Any]:
    ppv99_l, top01_l, auroc_l, auprc_l = [], [], [], []
    per_bag: dict[str, dict[str, Any]] = {}
    tot_pos, scored_pos = 0, 0
    for entry in suite:
        als = [_extract_mhc_allele_str(m) for m in entry["mhc"]]
        als_ok = [a for a in als if a]
        if not als_ok:
            continue
        pos = entry["positives"]
        dec = entry["decoys"]
        tot_pos += len(pos)

        def _bag_max(p: str, _als: list[str] = als_ok) -> float | None:
            vals = [score_tbl[f"{a}|{p}"] for a in _als if f"{a}|{p}" in score_tbl]
            return max(vals) if vals else None

        p_ok = [x for x in (_bag_max(p) for p in pos) if x is not None]
        d_ok = [x for x in (_bag_max(d) for d in dec) if x is not None]
        if len(p_ok) < 5 or len(d_ok) < 50:
            continue
        scored_pos += len(p_ok)
        y = np.concatenate([np.ones(len(p_ok), dtype=int), np.zeros(len(d_ok), dtype=int)])
        s = np.asarray(p_ok + d_ok, dtype=np.float64)
        ppv99 = float(expected_top_k_ppv(s, y, k=len(p_ok))[0])
        k01 = max(1, int(round(0.001 * len(y))))
        top01 = float(expected_top_k_ppv(s, y, k=k01)[0])
        au = float(roc_auc_score(y, s))
        ap = float(average_precision_score(y, s))
        ppv99_l.append(ppv99)
        top01_l.append(top01)
        auroc_l.append(au)
        auprc_l.append(ap)
        per_bag[str(entry["bag_id"])] = {
            "alleles": als_ok,
            "n_pos_scored": len(p_ok),
            "n_pos_total": len(pos),
            "ppv_1to99": round(ppv99, 4),
            "ppv_top0_1pct": round(top01, 4),
            "auprc": round(ap, 4),
            "auroc": round(au, 4),
        }
    if not ppv99_l:
        return {}
    return {
        "n_bags_scored": len(ppv99_l),
        "n_bags_total": len(suite),
        "n_pos_scored": scored_pos,
        "n_pos_total": tot_pos,
        "coverage_pos": round(scored_pos / max(1, tot_pos), 4),
        "ppv_1to99": round(float(np.mean(ppv99_l)), 4),
        "ppv_top0_1pct": round(float(np.mean(top01_l)), 4),
        "auprc": round(float(np.mean(auprc_l)), 4),
        "auroc": round(float(np.mean(auroc_l)), 4),
        "per_bag": per_bag,
    }


def _eval_ba_by_assay_external(
    rows: Sequence[Any],
    pred_log10_kd: dict[str, float],
) -> dict[str, Any]:
    cutoff = math.log10(500.0)
    by_assay: dict[str, list[tuple[float, float, str, str]]] = defaultdict(list)
    all_ex: list[tuple[float, float, str, str]] = []
    all_500_y: list[int] = []
    all_500_s: list[float] = []
    by_assay_500: dict[str, tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))

    for r in rows:
        if not getattr(r, "mhc", ()) or getattr(r, "value", None) is None:
            continue
        al = _extract_mhc_allele_str(r.mhc[0])
        if not al:
            continue
        k = f"{al}|{str(r.peptide).strip().upper()}"
        if k not in pred_log10_kd:
            continue
        p_l10 = float(pred_log10_kd[k])
        y_l10 = float(observation_target(r))
        if not (math.isfinite(p_l10) and math.isfinite(y_l10)):
            continue
        q = str(getattr(r, "qualifier", "=") or "=")
        ep = str(getattr(r, "endpoint", None) or "unknown").strip().lower()
        am = getattr(r, "assay_method", None)
        meth = str(getattr(am, "mechanism", None) or "unknown").strip().lower()
        det = str(getattr(am, "detector", None) or "unknown").strip().lower()
        a_key = f"{ep}__{meth}__{det}"

        if q == "=":
            item = (y_l10, p_l10, str(r.peptide).upper(), al)
            all_ex.append(item)
            by_assay[a_key].append(item)
            all_500_y.append(1 if y_l10 <= cutoff else 0)
            all_500_s.append(-p_l10)
            by_assay_500[a_key][0].append(1 if y_l10 <= cutoff else 0)
            by_assay_500[a_key][1].append(-p_l10)
        elif q in ("<", "<=") and y_l10 <= cutoff:
            all_500_y.append(1)
            all_500_s.append(-p_l10)
            by_assay_500[a_key][0].append(1)
            by_assay_500[a_key][1].append(-p_l10)
        elif q in (">", ">=") and y_l10 >= cutoff:
            all_500_y.append(0)
            all_500_s.append(-p_l10)
            by_assay_500[a_key][0].append(0)
            by_assay_500[a_key][1].append(-p_l10)

    def _summarize(
        items: list[tuple[float, float, str, str]],
        c500: tuple[list[int], list[float]],
    ) -> dict[str, Any]:
        ys = np.asarray([x[0] for x in items], dtype=np.float64)
        ps = np.asarray([x[1] for x in items], dtype=np.float64)
        out: dict[str, Any] = {
            "n_exact_scored": len(items),
            "n_unique_peptides": len({x[2] for x in items}),
            "n_unique_alleles": len({x[3] for x in items}),
            "spearman": _safe_spearman(ys, ps),
            "pearson": _safe_pearson(ys, ps),
            "rmse_log10_nm": round(float(np.sqrt(np.mean((ps - ys) ** 2))), 4)
            if len(items)
            else None,
            "bias_log10_nm": round(float(np.mean(ps - ys)), 4) if len(items) else None,
        }
        if c500[0]:
            out["n_500nm"] = len(c500[0])
            out["n_pos_500nm"] = int(sum(c500[0]))
            out["auroc_500nm"] = _safe_auroc(c500[0], c500[1])
            out["auprc_500nm"] = _safe_auprc(c500[0], c500[1])
        return out

    res = _summarize(all_ex, (all_500_y, all_500_s))
    res["by_assay"] = {
        ak: _summarize(items, by_assay_500[ak])
        for ak, items in sorted(by_assay.items())
        if len(items) >= 10
    }
    return res


def _eval_tcell_by_family_external(
    rows: Sequence[Any],
    score_tbl: dict[str, float],
) -> dict[str, Any]:
    by_fam: dict[str, tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))
    n_scored = 0
    for r in rows:
        if not getattr(r, "mhc", ()) or getattr(r, "value", None) is None:
            continue
        al = _extract_mhc_allele_str(r.mhc[0])
        if not al:
            continue
        k = f"{al}|{str(r.peptide).strip().upper()}"
        if k not in score_tbl:
            continue
        sc = float(score_tbl[k])
        if not math.isfinite(sc):
            continue
        n_scored += 1
        y = 1 if float(r.value) >= 0.5 else 0
        tt = getattr(r, "tcell_track", None)
        fam = (
            str(getattr(tt, "family", None) or "")
            if tt is not None
            else str(getattr(r, "endpoint", None) or "unknown")
        ) or str(getattr(r, "endpoint", None) or "unknown")
        by_fam[fam][0].append(y)
        by_fam[fam][1].append(sc)
    fams: dict[str, dict[str, Any]] = {}
    aucs, auprcs = [], []
    for fam, (ys, ss) in sorted(by_fam.items()):
        n_pos = int(sum(ys))
        n_neg = len(ys) - n_pos
        if n_pos >= 5 and n_neg >= 5:
            au = _safe_auroc(ys, ss)
            ap = _safe_auprc(ys, ss)
            fams[fam] = {"n": len(ys), "n_pos": n_pos, "auroc": au, "auprc": ap}
            if au is not None:
                aucs.append(au)
            if ap is not None:
                auprcs.append(ap)
    if not fams:
        return {}
    return {
        "n_scored": n_scored,
        "n_total": len(rows),
        "n_families": len(fams),
        "macro_auroc": round(float(np.mean(aucs)), 4) if aucs else None,
        "macro_auprc": round(float(np.mean(auprcs)), 4) if auprcs else None,
        "by_family": fams,
    }


def main() -> None:
    mhctools = importlib.import_module("mhctools")
    verify_loaded_overlap_sources(
        V16_DIR,
        (
            *DISJOINT_CLASS1_ELUTION_EXCL,
            *DISJOINT_CLASS2_ELUTION_EXCL,
            *DISJOINT_CLASS2_BA_EXCL,
            *DISJOINT_CLASS1_TCELL_EXCL,
            *DISJOINT_CLASS2_TCELL_EXCL,
        ),
    )
    print("[pin] Loading Hitlist v16 validation split (test_accessed=False)...", flush=True)
    hl_val = load_hitlist_v2_release(
        V16_DIR,
        policy=HitlistV2LoadPolicy(
            splits=("validation",),
            allow_test_split=False,
            load_contrasts=False,
            load_bulk_ms=False,
        ),
    )
    otf = OnTheFlyElutionDecoySampler(
        proteome_parquet=V16_DIR / "proteins.parquet",
        k_uniform=6,
        k_same_protein=2,
        unified_lengths=tuple(range(5, 41)),
        apply_to_all_elution_positives=True,
    )

    # 1. Build EXACT mutually-disjoint validation panels
    no_cls2_ba = extract_nonoverlapping_val_observations(
        hl_val.streams.get("class2_quantitative_affinity"),
        excluded_tool_tags=DISJOINT_CLASS2_BA_EXCL,
        max_rows=4_096,
    )
    disj_tcell_i = extract_nonoverlapping_val_observations(
        hl_val.streams.get("class1_tcell_response"),
        excluded_tool_tags=DISJOINT_CLASS1_TCELL_EXCL,
        max_rows=4_096,
    )
    disj_tcell_ii = extract_nonoverlapping_val_observations(
        hl_val.streams.get("class2_tcell_response"),
        excluded_tool_tags=DISJOINT_CLASS2_TCELL_EXCL,
        max_rows=8_192,
    )
    sa_i = build_v16_largen_elution_suite(
        hl_val.streams.get("class1_elution_ms"), otf, **DISJOINT_ELUTION_SUITE_SPECS["sa_i"]
    )
    sa_ii = build_v16_largen_elution_suite(
        hl_val.streams.get("class2_elution_ms"), otf, **DISJOINT_ELUTION_SUITE_SPECS["sa_ii"]
    )
    ma_i = build_v16_multiallele_elution_suite(
        hl_val.streams.get("class1_elution_ms"), otf, **DISJOINT_ELUTION_SUITE_SPECS["ma_i"]
    )
    ma_ii = build_v16_multiallele_elution_suite(
        hl_val.streams.get("class2_elution_ms"), otf, **DISJOINT_ELUTION_SUITE_SPECS["ma_ii"]
    )
    print(
        f"[pin] Panels built: no_cls2_ba={len(no_cls2_ba)}, "
        f"SA_I={len(sa_i)}al/{sum(len(x['positives']) for x in sa_i)}pos, "
        f"SA_II={len(sa_ii)}al/{sum(len(x['positives']) for x in sa_ii)}pos, "
        f"MA_I={len(ma_i)}bags/{sum(len(x['positives']) for x in ma_i)}pos, "
        f"MA_II={len(ma_ii)}bags/{sum(len(x['positives']) for x in ma_ii)}pos, "
        f"TC_I={len(disj_tcell_i)}, TC_II={len(disj_tcell_ii)}",
        flush=True,
    )

    # Also load #289 externally-disjoint Class II peptide-family panel (Hitlist v16 rows only —
    # excludes untagged legacy temporal:binding.parquet rows that overlap NetMHCIIpan 4.3!)
    pf289_rows: list[dict[str, Any]] = []
    if PF289_PATH.is_file():
        t289 = pq.read_table(PF289_PATH)
        require_parquet_columns(
            t289,
            (
                "record_id",
                "peptide",
                "peptide_family_id",
                "mhc_label",
                "endpoint",
                "value_nm",
                "qualifier",
                "assay_method",
                "is_external_predictor_disjoint",
            ),
            context=str(PF289_PATH),
        )
        for row in t289.to_pylist():
            if (
                row.get("is_external_predictor_disjoint")
                and not str(row.get("record_id") or "").startswith("temporal:")
                and row.get("qualifier") == "="
                and row.get("value_nm") is not None
                and float(row["value_nm"]) > 0.0
            ):
                pf289_rows.append(row)
        if not pf289_rows:
            raise RuntimeError(f"Expected >0 verified externally-disjoint rows in {PF289_PATH}")
        print(
            f"[pin] Loaded #289 verified externally-disjoint exact rows: {len(pf289_rows):,}",
            flush=True,
        )

    # 2. Collect unique (allele, peptide) pairs per class
    pairs_i: dict[str, set[str]] = defaultdict(set)
    pairs_i_tc: dict[str, set[str]] = defaultdict(set)
    pairs_ii_ba: dict[str, set[str]] = defaultdict(set)
    pairs_ii_el: dict[str, set[str]] = defaultdict(set)
    pairs_ii_tc: dict[str, set[str]] = defaultdict(set)

    for entry in sa_i:
        al = _extract_mhc_allele_str(entry["mhc"])
        if al:
            pairs_i[al].update(entry["positives"])
            pairs_i[al].update(entry["decoys"])
    for entry in ma_i:
        for m in entry["mhc"]:
            al = _extract_mhc_allele_str(m)
            if al:
                pairs_i[al].update(entry["positives"])
                pairs_i[al].update(entry["decoys"])
    for r in disj_tcell_i:
        if r.mhc:
            al = _extract_mhc_allele_str(r.mhc[0])
            if al:
                p = str(r.peptide).strip().upper()
                pairs_i[al].add(p)
                pairs_i_tc[al].add(p)

    for r in no_cls2_ba:
        if r.mhc:
            al = _extract_mhc_allele_str(r.mhc[0])
            if al:
                pairs_ii_ba[al].add(str(r.peptide).strip().upper())
    for row in pf289_rows:
        al = _normalize_allele_for_mhctools(str(row.get("mhc_label") or ""), mhc_class="II")
        if al:
            pairs_ii_ba[al].add(str(row["peptide"]).strip().upper())
    for r in disj_tcell_ii:
        if r.mhc:
            al = _extract_mhc_allele_str(r.mhc[0])
            if al:
                p = str(r.peptide).strip().upper()
                pairs_ii_ba[al].add(p)
                pairs_ii_el[al].add(p)
                pairs_ii_tc[al].add(p)
    for entry in sa_ii:
        al = _extract_mhc_allele_str(entry["mhc"])
        if al:
            pairs_ii_el[al].update(entry["positives"])
            pairs_ii_el[al].update(entry["decoys"])
    for entry in ma_ii:
        for m in entry["mhc"]:
            al = _extract_mhc_allele_str(m)
            if al:
                pairs_ii_el[al].update(entry["positives"])
                pairs_ii_el[al].update(entry["decoys"])

    print(
        f"[pin] Unique pairs: Class I={sum(len(v) for v in pairs_i.values()):,} "
        f"({len(pairs_i)} al), "
        f"Class II BA={sum(len(v) for v in pairs_ii_ba.values()):,} ({len(pairs_ii_ba)} al), "
        f"Class II EL={sum(len(v) for v in pairs_ii_el.values()):,} ({len(pairs_ii_el)} al)",
        flush=True,
    )

    # 3. Score external SoTA models
    mhcflurry_pres = _score_mhcflurry_pres(pairs_i)
    bigmhc_el = _score_newapi(
        "BigMHC_EL",
        pairs_i,
        lambda a: mhctools.BigMHC_EL(alleles=[a], device="mps", batch_size=4096),
        (8, 15),
        chunk_size=16384,
    )
    bigmhc_im = _score_newapi(
        "BigMHC_IM",
        pairs_i_tc,
        lambda a: mhctools.BigMHC_IM(alleles=[a], device="mps", batch_size=4096),
        (8, 15),
        chunk_size=4096,
    )
    deepimmuno = _score_predict_api(
        "DeepImmuno",
        pairs_i_tc,
        lambda a: mhctools.DeepImmuno(alleles=[a]),
        (9, 10),
    )
    calis = _score_predict_api(
        "Calis_Class1",
        pairs_i_tc,
        lambda _a: mhctools.Calis(),
        (8, 11),
        allele_independent=True,
    )
    deepmhciipro_epi = _score_predict_api(
        "DeepMHCIIpro_Epi",
        pairs_ii_tc,
        lambda a: mhctools.DeepMHCIIpro(alleles=[a], mode="epi"),
        (9, 30),
    )
    nmp42_el = _score_legacy_parallel(
        "NetMHCpan42_EL",
        pairs_i,
        lambda a: mhctools.NetMHCpan42_EL(alleles=[a]),
        (8, 14),
        lambda bp: bp.score,
        max_workers=4,
    )
    nmpii43_ba_log10 = _score_legacy_parallel(
        "NetMHCIIpan43_BA_log10kd",
        pairs_ii_ba,
        lambda a: mhctools.NetMHCIIpan43_BA(alleles=[a]),
        (9, 30),
        lambda bp: math.log10(max(float(bp.value), 1e-6)) if bp.value is not None else None,
        max_workers=4,
    )
    nmpii43_el = _score_legacy_parallel(
        "NetMHCIIpan43_EL",
        pairs_ii_el,
        lambda a: mhctools.NetMHCIIpan43_EL(alleles=[a]),
        (9, 30),
        lambda bp: bp.score,
        max_workers=4,
    )

    # 4. Evaluate every panel cleanly
    out: dict[str, Any] = {
        "generated_at": "2026-12-29",
        "release": "hitlist_v16",
        "test_accessed": False,
        "exclusions": {
            "class1_elution": list(DISJOINT_CLASS1_ELUTION_EXCL),
            "class2_elution": list(DISJOINT_CLASS2_ELUTION_EXCL),
            "class2_ba": list(DISJOINT_CLASS2_BA_EXCL),
            "class1_tcell": list(DISJOINT_CLASS1_TCELL_EXCL),
            "class2_tcell": list(DISJOINT_CLASS2_TCELL_EXCL),
        },
        "seeds": dict(DISJOINT_ELUTION_SEEDS),
        "panels": {},
    }

    out["panels"]["v16_nonoverlap_cls2_ba_val"] = {
        "NetMHCIIpan_4_3_BA": _eval_ba_by_assay_external(no_cls2_ba, nmpii43_ba_log10),
    }

    # #289 externally-disjoint Class II peptide-family panel (by assay + family-balanced)
    if pf289_rows:
        pf_by_assay: dict[str, list[dict[str, Any]]] = defaultdict(list)
        pf_all: list[dict[str, Any]] = []
        for row in pf289_rows:
            al = _normalize_allele_for_mhctools(str(row.get("mhc_label") or ""), mhc_class="II")
            if not al:
                continue
            k = f"{al}|{str(row['peptide']).strip().upper()}"
            if k not in nmpii43_ba_log10:
                continue
            val = float(row["value_nm"])
            if val <= 0.0:
                continue
            item = {
                "y": math.log10(val),
                "p": float(nmpii43_ba_log10[k]),
                "fam": str(row.get("peptide_family_id") or row["peptide"]),
                "ep": str(row.get("endpoint") or "unknown").lower(),
                "am": str(row.get("assay_method") or "unknown").lower(),
            }
            pf_all.append(item)
            pf_by_assay[f"{item['ep']}__{item['am']}"].append(item)

        def _summ_pf(items: list[dict[str, Any]]) -> dict[str, Any]:
            if len(items) < 10:
                return {}
            ys = np.asarray([x["y"] for x in items], dtype=np.float64)
            ps = np.asarray([x["p"] for x in items], dtype=np.float64)
            fams = [x["fam"] for x in items]
            fam_cnt: dict[str, int] = defaultdict(int)
            for f in fams:
                fam_cnt[f] += 1
            w_fam = np.asarray([1.0 / fam_cnt[f] for f in fams], dtype=np.float64)
            wn = w_fam / max(float(w_fam.sum()), 1e-12)
            diff = ps - ys
            # Family-cluster bootstrap 95% CI on family-balanced Spearman
            uniq_fams = sorted(fam_cnt.keys())
            by_f: dict[str, list[int]] = defaultdict(list)
            for idx_i, f in enumerate(fams):
                by_f[f].append(idx_i)
            rng_b = np.random.default_rng(42)
            boot_rhos: list[float] = []
            if len(uniq_fams) >= 5:
                for _ in range(400):
                    draw = rng_b.integers(0, len(uniq_fams), size=len(uniq_fams))
                    b_idx: list[int] = []
                    b_w: list[float] = []
                    for d_i in draw:
                        idxs_f = by_f[uniq_fams[int(d_i)]]
                        w_each = 1.0 / len(idxs_f)
                        b_idx.extend(idxs_f)
                        b_w.extend([w_each] * len(idxs_f))
                    r_b = _weighted_spearman(ys[b_idx], ps[b_idx], np.asarray(b_w))
                    if math.isfinite(r_b):
                        boot_rhos.append(float(r_b))
            ci = (
                [
                    round(float(np.percentile(boot_rhos, 2.5)), 4),
                    round(float(np.percentile(boot_rhos, 97.5)), 4),
                ]
                if len(boot_rhos) >= 20
                else None
            )
            return {
                "n_exact_scored": len(items),
                "n_families": len(uniq_fams),
                "obs_spearman": _safe_spearman(ys, ps),
                "obs_pearson": _safe_pearson(ys, ps),
                "obs_rmse": round(float(np.sqrt(np.mean(diff * diff))), 4),
                "obs_bias": round(float(np.mean(diff)), 4),
                "fam_balanced_spearman": round(float(_weighted_spearman(ys, ps, w_fam)), 4),
                "fam_balanced_spearman_ci95": ci,
                "fam_balanced_pearson": round(float(_weighted_pearson(ys, ps, w_fam)), 4),
                "fam_balanced_rmse": round(float(math.sqrt(float((wn * diff * diff).sum()))), 4),
                "fam_balanced_bias": round(float((wn * diff).sum()), 4),
            }

        out["panels"]["v16_peptide_family_289_disjoint_cls2"] = {
            "NetMHCIIpan_4_3_BA": {
                **_summ_pf(pf_all),
                "by_assay": {
                    ak: _summ_pf(its) for ak, its in sorted(pf_by_assay.items()) if len(its) >= 15
                },
            }
        }

    out["panels"]["v16_disjoint_elution_i_val"] = {
        "BigMHC_EL": _eval_sa_elution_external(sa_i, bigmhc_el, mhc_class="I"),
        "MHCflurry_2_5_Pres": _eval_sa_elution_external(sa_i, mhcflurry_pres, mhc_class="I"),
        "NetMHCpan_4_2_EL": _eval_sa_elution_external(sa_i, nmp42_el, mhc_class="I"),
    }
    out["panels"]["v16_disjoint_elution_ii_val"] = {
        "NetMHCIIpan_4_3_EL": _eval_sa_elution_external(sa_ii, nmpii43_el, mhc_class="II"),
    }
    out["panels"]["v16_disjoint_multiallele_elution_i_val"] = {
        "NetMHCpan_4_2_EL": _eval_ma_elution_external(ma_i, nmp42_el, mhc_class="I"),
        "MHCflurry_2_5_Pres": _eval_ma_elution_external(ma_i, mhcflurry_pres, mhc_class="I"),
        "BigMHC_EL": _eval_ma_elution_external(ma_i, bigmhc_el, mhc_class="I"),
    }
    out["panels"]["v16_disjoint_multiallele_elution_ii_val"] = {
        "NetMHCIIpan_4_3_EL": _eval_ma_elution_external(ma_ii, nmpii43_el, mhc_class="II"),
    }
    disj_tcell_i_human_8_15 = [
        r
        for r in disj_tcell_i
        if r.mhc
        and str(getattr(r.mhc[0], "species1", "") or "") == "Homo sapiens"
        and 8 <= len(str(r.peptide or "").strip()) <= 15
    ]
    out["panels"]["v16_disjoint_tcell_i_val"] = {
        "BigMHC_IM": _eval_tcell_by_family_external(disj_tcell_i, bigmhc_im),
        "DeepImmuno": _eval_tcell_by_family_external(disj_tcell_i, deepimmuno),
        "Calis": _eval_tcell_by_family_external(disj_tcell_i, calis),
        "NetMHCpan_4_2_EL_proxy": _eval_tcell_by_family_external(disj_tcell_i, nmp42_el),
    }
    out["panels"]["v16_disjoint_tcell_i_human_8_15_val"] = {
        "BigMHC_IM": _eval_tcell_by_family_external(disj_tcell_i_human_8_15, bigmhc_im),
        "DeepImmuno": _eval_tcell_by_family_external(disj_tcell_i_human_8_15, deepimmuno),
        "Calis": _eval_tcell_by_family_external(disj_tcell_i_human_8_15, calis),
        "NetMHCpan_4_2_EL_proxy": _eval_tcell_by_family_external(disj_tcell_i_human_8_15, nmp42_el),
    }
    nmpii43_neg_log10 = {k: -v for k, v in nmpii43_ba_log10.items()}
    out["panels"]["v16_disjoint_tcell_ii_val"] = {
        "DeepMHCIIpro_Epi": _eval_tcell_by_family_external(disj_tcell_ii, deepmhciipro_epi),
        "NetMHCIIpan_4_3_EL_proxy": _eval_tcell_by_family_external(disj_tcell_ii, nmpii43_el),
        "NetMHCIIpan_4_3_BA_proxy": _eval_tcell_by_family_external(
            disj_tcell_ii, nmpii43_neg_log10
        ),
    }

    # Include already-pinned strictly OOS stability / MS physics / zero-shot references
    if STAB_SOTA_PATH.is_file():
        stab_ref = json.loads(STAB_SOTA_PATH.read_text(encoding="utf-8"))
        out["panels"]["oos_class1_stability"] = {
            "non_rasmussen_half_life_n354": stab_ref["expanded_half_life_class_i_n1214"][
                "non_rasmussen_subset"
            ],
            "jappe_2020_td50_n400": stab_ref["expanded_jappe_tm_class_i_n400"],
        }
    out["panels"]["oos_ms_physics_and_zeroshot"] = {
        "rt_unseen_study": {"tool": "AlphaPeptDeep_1.5.1", "spearman": 0.9211},
        "im_within_run": {"tool": "AlphaPeptDeep_1.5.1", "spearman": 0.9529},
        "chicken_clsII_zero_flank": {"tool": "NetMHCIIpan_4.3_BA", "auroc": 0.6029},
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\n[pin] Saved canonical mutually-disjoint SoTA registry to {OUT_PATH}", flush=True)

    # Print crisp summary
    print("\n=== PINNED MUTUALLY-DISJOINT EXTERNAL SoTA SUMMARY ===")
    for pname, pval in out["panels"].items():
        print(f"\n[{pname}]")
        for tname, tres in pval.items():
            if not isinstance(tres, dict):
                continue
            brief = {k: v for k, v in tres.items() if not isinstance(v, dict)}
            print(f"  {tname:26s}: {brief}")
            for subk in ("by_assay", "by_family"):
                if subk in tres and isinstance(tres[subk], dict):
                    for sk, sv in tres[subk].items():
                        sb = {k: v for k, v in sv.items() if not isinstance(v, dict)}
                        print(f"    {subk}.{sk:40s}: {sb}")


if __name__ == "__main__":
    main()
