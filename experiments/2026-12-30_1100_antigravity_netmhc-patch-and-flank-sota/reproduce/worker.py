"""Remote 60-vCPU GCP worker: benchmark NetMHCpan 4.2c/e/f and NetMHCIIpan 4.3b/h/k (+/- flanks).

Evaluates every patch release with and without source-protein flanking context across all
strictly mutually-disjoint Hitlist v16/v17 validation panels (`test_accessed = False`),
including:
  - Class I SA & MA Diploid Elution (both all positives and 100%-flank-mapped slice; Score_EL
    and -%Rank_EL multi-allele aggregation)
  - Class II SA & MA Diploid Elution (both all positives and 100%-flank-mapped slice; Score_EL
    and -%Rank_EL multi-allele aggregation)
  - Disjoint Class II Quantitative BA (Radio IC50 & Fluor IC50 separately)
  - #289 Expanded Disjoint Class II Peptide-Family Panel (obs + family-balanced with 95% CIs)
  - Codex 676-Row Mutually-Filtered Class II Panel (within-allele, pooled, optical, radiometric)
  - Disjoint CD8+ (all + human 8-15) & CD4+ T-cell Immunogenicity by assay family
  - Exact pairwise prediction correlation / delta audit across releases and flank modes
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time
from typing import Any, Sequence
import warnings

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "vendor") not in sys.path:
    sys.path.insert(0, str(ROOT / "vendor"))

from mhctools import (  # noqa: E402
    NetMHCIIpan43_BA,
    NetMHCIIpan43_EL,
    NetMHCpan42_EL,
)
from mhctools.netmhc_pan_base import netmhc_context  # noqa: E402
from mhctools.pred import Kind  # noqa: E402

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
    DISJOINT_ELUTION_SUITE_SPECS,
    build_v16_largen_elution_suite,
    build_v16_multiallele_elution_suite,
    require_parquet_columns,
)
from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler  # noqa: E402
from presto.training.v6_release_gates import expected_top_k_ppv  # noqa: E402

CANON_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")
HUMAN_C1_PREFIXES = ("A*", "B*", "C*", "E*", "F*", "G*")
HUMAN_C2_PREFIXES = ("DRA", "DRB", "DQA", "DQB", "DPA", "DPB")


def _cp(src: Path, dst: str) -> None:
    for pause in (0, 5, 20):
        if pause:
            time.sleep(pause)
        if (
            subprocess.run(["gcloud", "storage", "cp", "--quiet", str(src), str(dst)]).returncode
            == 0
        ):
            return
    raise RuntimeError(f"Failed to upload {src} -> {dst}")


def _clean_flank(seq: str) -> str:
    s = str(seq or "").strip().upper()
    if not s:
        return ""
    return "".join(ch if ch in CANON_AA else "X" for ch in s)


def _clean_pep(seq: str) -> str:
    return str(seq or "").strip().upper()


def _is_canonical_pep(seq: str) -> bool:
    return bool(seq) and all(ch in CANON_AA for ch in seq)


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


def _normalize_allele(allele: str, *, mhc_class: str) -> str | None:
    s = str(allele or "").strip()
    if not s:
        return None
    if mhc_class == "I":
        if "/" in s:
            parts = [p.strip() for p in s.split("/") if p.strip()]
            s = next((p for p in parts if "B2M" not in p.upper()), parts[0])
        return _maybe_prefix_hla(s, prefixes=HUMAN_C1_PREFIXES)
    if "/" in s:
        p1, p2 = [p.strip() for p in s.split("/", 1)]
        if "DRA" in p1.upper() and (
            p1.upper().startswith(("HLA-DRA", "DRA")) or p2.upper().startswith(("HLA-DRB", "DRB"))
        ):
            return _maybe_prefix_hla(p2, prefixes=HUMAN_C2_PREFIXES)
        if "DRA" in p2.upper() and (
            p2.upper().startswith(("HLA-DRA", "DRA")) or p1.upper().startswith(("HLA-DRB", "DRB"))
        ):
            return _maybe_prefix_hla(p1, prefixes=HUMAN_C2_PREFIXES)
        p1_c = _maybe_prefix_hla(p1, prefixes=HUMAN_C2_PREFIXES)
        p2_c = p2.replace("HLA-", "").replace("hla-", "") if p1_c.upper().startswith("HLA-") else p2
        return f"{p1_c}/{p2_c}"
    return _maybe_prefix_hla(s, prefixes=HUMAN_C2_PREFIXES)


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
    return _normalize_allele(str(raw), mhc_class=str(getattr(mhc_obj, "mhc_class", "I")))


def _safe_spearman(y: Any, s: Any) -> float | None:
    if len(y) < 5 or float(np.std(y)) < 1e-12 or float(np.std(s)) < 1e-12:
        return None
    v = float(spearmanr(y, s).statistic)  # type: ignore[union-attr]
    return round(v, 4) if math.isfinite(v) else None


def _safe_pearson(y: Any, s: Any) -> float | None:
    if len(y) < 5 or float(np.std(y)) < 1e-12 or float(np.std(s)) < 1e-12:
        return None
    v = float(pearsonr(y, s).statistic)  # type: ignore[union-attr]
    return round(v, 4) if math.isfinite(v) else None


def _safe_auroc(y: Sequence[int], s: Sequence[float]) -> float | None:
    if len(y) < 5 or len(set(y)) < 2:
        return None
    return round(float(roc_auc_score(y, s)), 4)


def _safe_auprc(y: Sequence[int], s: Sequence[float]) -> float | None:
    if len(y) < 5 or len(set(y)) < 2:
        return None
    return round(float(average_precision_score(y, s)), 4)


def _worker_score_chunk(
    task: tuple[str, str, bool, str, list[tuple[str, str, str]]],
) -> tuple[str, dict[str, tuple[float | None, float | None, float | None]] | None, str | None]:
    """Score one (program, mode, use_flanks, allele, [(pep, nf, cf), ...]) chunk in isolation.

    Returns ``(allele, {key: (el_score, el_rank, ba_log10_nm)}, error_msg)``.
    Key is ``f"{allele}|{pep}"`` when ``use_flanks=False`` and
    ``f"{allele}|{pep}|{ctx12}"`` when ``use_flanks=True``.
    """
    program_name, mode, use_flanks, allele, items = task
    try:
        if mode == "c1_el":
            pred = NetMHCpan42_EL(
                alleles=[allele],
                program_name=program_name,
                num_workers=1,
                max_peptides_per_file=10_000,
            )
        elif mode == "c2_el":
            pred = NetMHCIIpan43_EL(
                alleles=[allele],
                program_name=program_name,
                num_workers=1,
            )
        elif mode == "c2_ba":
            pred = NetMHCIIpan43_BA(
                alleles=[allele],
                program_name=program_name,
                num_workers=1,
            )
        else:
            raise ValueError(f"Unknown mode {mode!r}")

        peps = [x[0] for x in items]
        if use_flanks:
            nfs = [x[1] for x in items]
            cfs = [x[2] for x in items]
            results = pred.predict_with_flanks(peps, nfs, cfs)
        else:
            results = pred.predict(peps)

        out: dict[str, tuple[float | None, float | None, float | None]] = {}
        for (pep, nf, cf), pr in zip(items, results, strict=True):
            el_sc: float | None = None
            el_rk: float | None = None
            ba_l10: float | None = None
            for p_obj in pr.preds:
                if p_obj.kind == Kind.pMHC_presentation:
                    if p_obj.score is not None and math.isfinite(float(p_obj.score)):
                        el_sc = float(p_obj.score)
                    if (
                        p_obj.percentile_rank is not None
                        and math.isfinite(float(p_obj.percentile_rank))
                    ):
                        el_rk = float(p_obj.percentile_rank)
                elif p_obj.kind == Kind.pMHC_affinity:
                    if p_obj.value is not None and float(p_obj.value) > 0.0:
                        ba_l10 = math.log10(float(p_obj.value))
            if use_flanks:
                ctx12 = netmhc_context(pep, nf, cf)
                key = f"{allele}|{pep}|{ctx12}"
            else:
                key = f"{allele}|{pep}"
            out[key] = (el_sc, el_rk, ba_l10)
        return allele, out, None
    except Exception as exc:
        return allele, None, f"{type(exc).__name__}: {exc}"


def _score_parallel(
    label: str,
    program_name: str,
    mode: str,
    use_flanks: bool,
    items_by_allele: dict[str, list[tuple[str, str, str]]],
    len_bounds: tuple[int, int],
    *,
    max_workers: int = 52,
    chunk_size: int = 2500,
) -> dict[str, tuple[float | None, float | None, float | None]]:
    """Score deduplicated (allele, peptide[, ctx12]) records in parallel across CPU cores."""
    t0 = time.monotonic()
    tasks: list[tuple[str, str, bool, str, list[tuple[str, str, str]]]] = []
    for al, raw_items in sorted(items_by_allele.items()):
        seen: dict[str, tuple[str, str, str]] = {}
        for pep, nf, cf in raw_items:
            if not (len_bounds[0] <= len(pep) <= len_bounds[1]) or not _is_canonical_pep(pep):
                continue
            nf_c = _clean_flank(nf)
            cf_c = _clean_flank(cf)
            dedup_k = f"{pep}|{netmhc_context(pep, nf_c, cf_c)}" if use_flanks else pep
            if dedup_k not in seen:
                seen[dedup_k] = (pep, nf_c, cf_c)
        uniq = list(seen.values())
        for i0 in range(0, len(uniq), chunk_size):
            tasks.append((program_name, mode, use_flanks, al, uniq[i0 : i0 + chunk_size]))

    tot_items = sum(len(t[4]) for t in tasks)
    print(
        f"[score] {label}: {tot_items:,} unique items across {len(items_by_allele)} alleles "
        f"({len(tasks)} chunks, workers={max_workers})...",
        flush=True,
    )
    merged: dict[str, tuple[float | None, float | None, float | None]] = {}
    failed_alleles: dict[str, str] = {}
    done_chunks = 0
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_worker_score_chunk, t) for t in tasks]
        for fut in as_completed(futs):
            al, sub, err = fut.result()
            done_chunks += 1
            if sub is not None:
                merged.update(sub)
            elif err is not None:
                failed_alleles[al] = err
    elapsed = time.monotonic() - t0
    print(
        f"  [done] {label}: {len(merged):,}/{tot_items:,} scored in {elapsed:.1f}s "
        f"(failed_alleles={len(failed_alleles)})",
        flush=True,
    )
    if failed_alleles:
        sample_errs = list(failed_alleles.items())[:5]
        print(f"    [warn] {label} failed alleles sample: {sample_errs}", flush=True)
    if tot_items > 0 and len(merged) == 0:
        raise RuntimeError(f"{label} scored 0/{tot_items} items! Sample errors: {list(failed_alleles.items())[:5]}")
    return merged


def _lookup_key(allele: str, pep: str, nf: str, cf: str, use_flanks: bool) -> str:
    if not use_flanks:
        return f"{allele}|{pep}"
    return f"{allele}|{pep}|{netmhc_context(pep, _clean_flank(nf), _clean_flank(cf))}"


def _eval_sa_elution(
    suite: Sequence[dict[str, Any]],
    tbl: dict[str, tuple[float | None, float | None, float | None]],
    *,
    use_flanks: bool,
    mapped_only: bool = False,
    use_rank: bool = False,
) -> dict[str, Any]:
    per_al: dict[str, dict[str, Any]] = {}
    ppv99_l, top01_l, auroc_l, auprc_l = [], [], [], []
    tot_pos, scored_pos = 0, 0
    for entry in suite:
        al = _extract_mhc_allele_str(entry["mhc"])
        if not al:
            continue
        pos = entry["positives"]
        dec = entry["decoys"]
        p_fl = entry.get("pos_flanks") or (("", ""),) * len(pos)
        d_fl = entry.get("dec_flanks") or (("", ""),) * len(dec)
        p_ok: list[float] = []
        n_pos_elig = 0
        for p, (nf, cf) in zip(pos, p_fl, strict=True):
            if mapped_only and not (nf or cf):
                continue
            n_pos_elig += 1
            if not _is_canonical_pep(p) or len(p) < 6:
                continue
            rec = tbl.get(_lookup_key(al, p, nf, cf, use_flanks))
            if rec is None:
                continue
            val = (-rec[1] if rec[1] is not None else None) if use_rank else rec[0]
            if val is not None and math.isfinite(val):
                p_ok.append(val)
        d_ok: list[float] = []
        for d, (nf, cf) in zip(dec, d_fl, strict=True):
            if not _is_canonical_pep(d) or len(d) < 6:
                continue
            rec = tbl.get(_lookup_key(al, d, nf, cf, use_flanks))
            if rec is None:
                continue
            val = (-rec[1] if rec[1] is not None else None) if use_rank else rec[0]
            if val is not None and math.isfinite(val):
                d_ok.append(val)
        tot_pos += n_pos_elig
        if len(p_ok) < 5 or len(d_ok) < 50:
            continue
        scored_pos += len(p_ok)
        y = np.concatenate([np.ones(len(p_ok), dtype=int), np.zeros(len(d_ok), dtype=int)])
        s = np.asarray(p_ok + d_ok, dtype=np.float64)
        # Keep exact 1:99 proportion when mapped_only drops unmapped positives
        k_99 = len(p_ok) if not mapped_only else max(1, int(round(len(y) / 100.0)))
        ppv99 = float(expected_top_k_ppv(s, y, k=k_99)[0])
        k01 = max(1, int(round(0.001 * len(y))))
        top01 = float(expected_top_k_ppv(s, y, k=k01)[0])
        au = float(roc_auc_score(y, s))
        ap = float(average_precision_score(y, s))
        ppv99_l.append(ppv99)
        top01_l.append(top01)
        auroc_l.append(au)
        auprc_l.append(ap)
        per_al[al] = {
            "n_pos_scored": len(p_ok),
            "n_pos_elig": n_pos_elig,
            "ppv_1to99": round(ppv99, 4),
            "ppv_top0_1pct": round(top01, 4),
            "auprc": round(ap, 4),
            "auroc": round(au, 4),
        }
    if not ppv99_l:
        return {}
    return {
        "n_alleles_scored": len(ppv99_l),
        "n_pos_scored": scored_pos,
        "n_pos_elig": tot_pos,
        "ppv_1to99": round(float(np.mean(ppv99_l)), 4),
        "ppv_top0_1pct": round(float(np.mean(top01_l)), 4),
        "auprc": round(float(np.mean(auprc_l)), 4),
        "auroc": round(float(np.mean(auroc_l)), 4),
        "per_allele": per_al,
    }


def _eval_ma_elution(
    suite: Sequence[dict[str, Any]],
    tbl: dict[str, tuple[float | None, float | None, float | None]],
    *,
    use_flanks: bool,
    mapped_only: bool = False,
    use_rank: bool = False,
) -> dict[str, Any]:
    per_bag: dict[str, dict[str, Any]] = {}
    ppv99_l, top01_l, auroc_l, auprc_l = [], [], [], []
    tot_pos, scored_pos = 0, 0
    for entry in suite:
        als = [a for a in (_extract_mhc_allele_str(m) for m in entry["mhc"]) if a]
        if not als:
            continue
        pos = entry["positives"]
        dec = entry["decoys"]
        p_fl = entry.get("pos_flanks") or (("", ""),) * len(pos)
        d_fl = entry.get("dec_flanks") or (("", ""),) * len(dec)

        def _bag_best(pep: str, nf: str, cf: str, _als: list[str] = als) -> float | None:
            if not _is_canonical_pep(pep) or len(pep) < 6:
                return None
            vals: list[float] = []
            for a in _als:
                rec = tbl.get(_lookup_key(a, pep, nf, cf, use_flanks))
                if rec is None:
                    continue
                v = (-rec[1] if rec[1] is not None else None) if use_rank else rec[0]
                if v is not None and math.isfinite(v):
                    vals.append(v)
            return max(vals) if vals else None

        p_ok: list[float] = []
        n_pos_elig = 0
        for p, (nf, cf) in zip(pos, p_fl, strict=True):
            if mapped_only and not (nf or cf):
                continue
            n_pos_elig += 1
            v = _bag_best(p, nf, cf)
            if v is not None:
                p_ok.append(v)
        d_ok: list[float] = []
        for d, (nf, cf) in zip(dec, d_fl, strict=True):
            v = _bag_best(d, nf, cf)
            if v is not None:
                d_ok.append(v)
        tot_pos += n_pos_elig
        if len(p_ok) < 5 or len(d_ok) < 50:
            continue
        scored_pos += len(p_ok)
        y = np.concatenate([np.ones(len(p_ok), dtype=int), np.zeros(len(d_ok), dtype=int)])
        s = np.asarray(p_ok + d_ok, dtype=np.float64)
        k_99 = len(p_ok) if not mapped_only else max(1, int(round(len(y) / 100.0)))
        ppv99 = float(expected_top_k_ppv(s, y, k=k_99)[0])
        k01 = max(1, int(round(0.001 * len(y))))
        top01 = float(expected_top_k_ppv(s, y, k=k01)[0])
        au = float(roc_auc_score(y, s))
        ap = float(average_precision_score(y, s))
        ppv99_l.append(ppv99)
        top01_l.append(top01)
        auroc_l.append(au)
        auprc_l.append(ap)
        per_bag[str(entry["bag_id"])] = {
            "alleles": als,
            "n_pos_scored": len(p_ok),
            "n_pos_elig": n_pos_elig,
            "ppv_1to99": round(ppv99, 4),
            "ppv_top0_1pct": round(top01, 4),
            "auprc": round(ap, 4),
            "auroc": round(au, 4),
        }
    if not ppv99_l:
        return {}
    return {
        "n_bags_scored": len(ppv99_l),
        "n_pos_scored": scored_pos,
        "n_pos_elig": tot_pos,
        "ppv_1to99": round(float(np.mean(ppv99_l)), 4),
        "ppv_top0_1pct": round(float(np.mean(top01_l)), 4),
        "auprc": round(float(np.mean(auprc_l)), 4),
        "auroc": round(float(np.mean(auroc_l)), 4),
        "per_bag": per_bag,
    }


def _eval_ba_by_assay(
    rows: Sequence[Any],
    tbl: dict[str, tuple[float | None, float | None, float | None]],
    flank_map: dict[str, tuple[str, str]],
    *,
    use_flanks: bool,
    score_kind: str = "ba",  # "ba" -> log10_nm (lower=stronger); "el" -> -Score_EL (lower=stronger)
    mapped_only: bool = False,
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
        pep = _clean_pep(r.peptide)
        nf, cf = flank_map.get(pep, ("", ""))
        if mapped_only and not (nf or cf):
            continue
        if not _is_canonical_pep(pep) or len(pep) < 6:
            continue
        rec = tbl.get(_lookup_key(al, pep, nf, cf, use_flanks))
        if rec is None:
            continue
        if score_kind == "ba":
            if rec[2] is None:
                continue
            p_val = float(rec[2])
        else:
            if rec[0] is None:
                continue
            p_val = -float(rec[0])
        y_l10 = float(observation_target(r))
        if not (math.isfinite(p_val) and math.isfinite(y_l10)):
            continue
        q = str(getattr(r, "qualifier", "=") or "=")
        ep = str(getattr(r, "endpoint", None) or "unknown").strip().lower()
        am = getattr(r, "assay_method", None)
        meth = str(getattr(am, "mechanism", None) or "unknown").strip().lower()
        det = str(getattr(am, "detector", None) or "unknown").strip().lower()
        a_key = f"{ep}__{meth}__{det}"

        if q == "=":
            item = (y_l10, p_val, pep, al)
            all_ex.append(item)
            by_assay[a_key].append(item)
            all_500_y.append(1 if y_l10 <= cutoff else 0)
            all_500_s.append(-p_val)
            by_assay_500[a_key][0].append(1 if y_l10 <= cutoff else 0)
            by_assay_500[a_key][1].append(-p_val)
        elif q in ("<", "<=") and y_l10 <= cutoff:
            all_500_y.append(1)
            all_500_s.append(-p_val)
            by_assay_500[a_key][0].append(1)
            by_assay_500[a_key][1].append(-p_val)
        elif q in (">", ">=") and y_l10 >= cutoff:
            all_500_y.append(0)
            all_500_s.append(-p_val)
            by_assay_500[a_key][0].append(0)
            by_assay_500[a_key][1].append(-p_val)

    def _summ(
        items: list[tuple[float, float, str, str]],
        c500: tuple[list[int], list[float]],
    ) -> dict[str, Any]:
        ys = np.asarray([x[0] for x in items], dtype=np.float64)
        ps = np.asarray([x[1] for x in items], dtype=np.float64)
        out: dict[str, Any] = {
            "n_exact_scored": len(items),
            "spearman": _safe_spearman(ys, ps),
            "pearson": _safe_pearson(ys, ps),
        }
        if score_kind == "ba" and len(items):
            out["rmse_log10_nm"] = round(float(np.sqrt(np.mean((ps - ys) ** 2))), 4)
            out["bias_log10_nm"] = round(float(np.mean(ps - ys)), 4)
        if c500[0]:
            out["auroc_500nm"] = _safe_auroc(c500[0], c500[1])
            out["auprc_500nm"] = _safe_auprc(c500[0], c500[1])
        return out

    res = _summ(all_ex, (all_500_y, all_500_s))
    res["by_assay"] = {
        ak: _summ(items, by_assay_500[ak])
        for ak, items in sorted(by_assay.items())
        if len(items) >= 10
    }
    return res


def _eval_pf289(
    pf289_rows: list[dict[str, Any]],
    tbl: dict[str, tuple[float | None, float | None, float | None]],
    flank_map: dict[str, tuple[str, str]],
    *,
    use_flanks: bool,
    score_kind: str = "ba",
) -> dict[str, Any]:
    pf_by_assay: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pf_all: list[dict[str, Any]] = []
    for row in pf289_rows:
        al = _normalize_allele(str(row.get("mhc_label") or ""), mhc_class="II")
        if not al:
            continue
        pep = _clean_pep(row["peptide"])
        nf, cf = flank_map.get(pep, ("", ""))
        if not _is_canonical_pep(pep) or len(pep) < 6:
            continue
        rec = tbl.get(_lookup_key(al, pep, nf, cf, use_flanks))
        if rec is None:
            continue
        p_val = rec[2] if score_kind == "ba" else (-rec[0] if rec[0] is not None else None)
        if p_val is None or not math.isfinite(p_val):
            continue
        val = float(row["value_nm"])
        if val <= 0.0:
            continue
        item = {
            "y": math.log10(val),
            "p": float(p_val),
            "fam": str(row.get("peptide_family_id") or pep),
            "ep": str(row.get("endpoint") or "unknown").lower(),
            "am": str(row.get("assay_method") or "unknown").lower(),
        }
        pf_all.append(item)
        pf_by_assay[f"{item['ep']}__{item['am']}"].append(item)

    def _summ(items: list[dict[str, Any]]) -> dict[str, Any]:
        if len(items) < 10:
            return {}
        ys = np.asarray([x["y"] for x in items], dtype=np.float64)
        ps = np.asarray([x["p"] for x in items], dtype=np.float64)
        fams = [x["fam"] for x in items]
        fcnt: dict[str, int] = defaultdict(int)
        for f in fams:
            fcnt[f] += 1
        w_fam = np.asarray([1.0 / fcnt[f] for f in fams], dtype=np.float64)
        wn = w_fam / max(float(w_fam.sum()), 1e-12)
        diff = ps - ys
        res: dict[str, Any] = {
            "n_exact_scored": len(items),
            "n_families": len(fcnt),
            "obs_spearman": _safe_spearman(ys, ps),
            "fam_balanced_spearman": round(float(_weighted_spearman(ys, ps, w_fam)), 4),
            "fam_balanced_pearson": round(float(_weighted_pearson(ys, ps, w_fam)), 4),
        }
        if score_kind == "ba":
            res["obs_rmse"] = round(float(np.sqrt(np.mean(diff * diff))), 4)
            res["obs_bias"] = round(float(np.mean(diff)), 4)
            res["fam_balanced_rmse"] = round(float(math.sqrt(float((wn * diff * diff).sum()))), 4)
            res["fam_balanced_bias"] = round(float((wn * diff).sum()), 4)
        return res

    return {
        **_summ(pf_all),
        "by_assay": {ak: _summ(its) for ak, its in sorted(pf_by_assay.items()) if len(its) >= 15},
    }


def _eval_codex_676(
    codex_obs: list[Any],
    codex_replay: dict[str, Any],
    tbl: dict[str, tuple[float | None, float | None, float | None]],
    flank_map: dict[str, tuple[str, str]],
    *,
    use_flanks: bool,
    score_kind: str = "ba",
) -> dict[str, Any]:
    y_all = np.asarray(codex_replay["target"], dtype=np.float64)
    alleles = np.asarray(codex_replay["allele"])
    clusters = np.asarray(codex_replay["cluster"])
    heads = np.asarray(codex_replay["head"])
    methods = np.asarray(codex_replay["method"])
    p_arr = np.full(len(codex_obs), np.nan, dtype=np.float64)
    for i, r in enumerate(codex_obs):
        if not r.mhc:
            continue
        al = _extract_mhc_allele_str(r.mhc[0])
        if not al:
            continue
        pep = _clean_pep(r.peptide)
        nf, cf = flank_map.get(pep, ("", ""))
        if not _is_canonical_pep(pep) or len(pep) < 6:
            continue
        rec = tbl.get(_lookup_key(al, pep, nf, cf, use_flanks))
        if rec is None:
            continue
        val = rec[2] if score_kind == "ba" else (-rec[0] if rec[0] is not None else None)
        if val is not None and math.isfinite(val):
            p_arr[i] = float(val)
    ok = np.isfinite(p_arr)
    if int(ok.sum()) < 20:
        return {}
    by_al: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(y_all)):
        if ok[idx]:
            by_al[int(alleles[idx])].append(idx)
    wa_rhos: list[float] = []
    for _al, idxs in sorted(by_al.items()):
        if len({int(clusters[i]) for i in idxs}) < 10:
            continue
        by_pep: dict[str, list[int]] = defaultdict(list)
        for i in idxs:
            by_pep[codex_obs[i].peptide].append(i)
        ys = np.array([float(np.median([y_all[i] for i in ii])) for ii in by_pep.values()])
        ps = np.array([float(np.median([p_arr[i] for i in ii])) for ii in by_pep.values()])
        if np.std(ys) == 0.0 or np.std(ps) == 0.0:
            continue
        wa_rhos.append(float(spearmanr(ys, ps).statistic))  # type: ignore[union-attr]
    is_opt = ok & np.array(
        ["fluor" in str(h).lower() or "fluor" in str(m).lower() for h, m in zip(heads, methods)]
    )
    is_rad = ok & np.array(
        ["radio" in str(h).lower() or "radio" in str(m).lower() for h, m in zip(heads, methods)]
    )
    out: dict[str, Any] = {
        "n_scored": int(ok.sum()),
        "n_eligible_alleles": int(len(wa_rhos)),
        "within_allele_spearman": round(float(np.mean(wa_rhos)), 4) if wa_rhos else None,
        "pooled_spearman": _safe_spearman(y_all[ok], p_arr[ok]),
        "optical_n": int(is_opt.sum()),
        "optical_spearman": _safe_spearman(y_all[is_opt], p_arr[is_opt]),
        "radiometric_n": int(is_rad.sum()),
        "radiometric_spearman": _safe_spearman(y_all[is_rad], p_arr[is_rad]),
    }
    if score_kind == "ba":
        out["rmse_log10_nm"] = round(float(np.sqrt(np.mean((p_arr[ok] - y_all[ok]) ** 2))), 4)
        out["bias_log10_nm"] = round(float(np.mean(p_arr[ok] - y_all[ok])), 4)
    return out


def _eval_tcell(
    rows: Sequence[Any],
    tbl: dict[str, tuple[float | None, float | None, float | None]],
    flank_map: dict[str, tuple[str, str]],
    *,
    use_flanks: bool,
    score_kind: str = "el",  # "el" -> Score_EL; "ba" -> -log10_nm
    mapped_only: bool = False,
) -> dict[str, Any]:
    by_fam: dict[str, tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))
    n_scored = 0
    for r in rows:
        if not getattr(r, "mhc", ()) or getattr(r, "value", None) is None:
            continue
        al = _extract_mhc_allele_str(r.mhc[0])
        if not al:
            continue
        pep = _clean_pep(r.peptide)
        nf, cf = flank_map.get(pep, ("", ""))
        if mapped_only and not (nf or cf):
            continue
        if not _is_canonical_pep(pep) or len(pep) < 6:
            continue
        rec = tbl.get(_lookup_key(al, pep, nf, cf, use_flanks))
        if rec is None:
            continue
        sc = rec[0] if score_kind == "el" else (-rec[2] if rec[2] is not None else None)
        if sc is None or not math.isfinite(sc):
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
        by_fam[fam][1].append(float(sc))
    fams: dict[str, dict[str, Any]] = {}
    aucs: list[float] = []
    for fam, (ys, ss) in sorted(by_fam.items()):
        n_pos = int(sum(ys))
        n_neg = len(ys) - n_pos
        if n_pos >= 5 and n_neg >= 5:
            au = _safe_auroc(ys, ss)
            ap = _safe_auprc(ys, ss)
            fams[fam] = {
                "n": len(ys),
                "n_pos": n_pos,
                "auroc": au,
                "auprc": ap,
            }
            if au is not None:
                aucs.append(au)
    return {
        "n_scored": n_scored,
        "macro_auroc": round(float(np.mean(aucs)), 4) if aucs else None,
        "by_family": fams,
    }


def _pairwise_diff(
    tbl_a: dict[str, tuple[float | None, float | None, float | None]],
    tbl_b: dict[str, tuple[float | None, float | None, float | None]],
    idx: int,
) -> dict[str, Any]:
    common = [
        (float(tbl_a[k][idx]), float(tbl_b[k][idx]))  # type: ignore[arg-type]
        for k in tbl_a
        if k in tbl_b and tbl_a[k][idx] is not None and tbl_b[k][idx] is not None
    ]
    if len(common) < 10:
        return {"n_common": len(common)}
    a = np.asarray([x[0] for x in common], dtype=np.float64)
    b = np.asarray([x[1] for x in common], dtype=np.float64)
    diff = np.abs(b - a)
    return {
        "n_common": len(common),
        "spearman": _safe_spearman(a, b),
        "pearson": _safe_pearson(a, b),
        "mean_abs_diff": round(float(diff.mean()), 6),
        "p95_abs_diff": round(float(np.percentile(diff, 95)), 6),
        "max_abs_diff": round(float(diff.max()), 6),
        "frac_gt_1e-4": round(float((diff > 1e-4).mean()), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-class", choices=("all", "I", "II"), default="all")
    cli_args = ap.parse_args()
    only_cls = str(cli_args.only_class)
    t_start = time.monotonic()
    cfg = json.loads((ROOT / "launch.json").read_text(encoding="utf-8"))
    run_prefix = str(cfg["run_prefix_uri"]).rstrip("/")
    v17_dir = ROOT / "inputs" / str(cfg["hitlist_release"])
    eval_assets = ROOT / "eval_assets"
    n_workers = min(56, max(4, (os.cpu_count() or 8) - 2))
    out_name = (
        f"netmhc_patch_flank_sota_class{only_cls}.json"
        if only_cls in ("I", "II")
        else "netmhc_patch_flank_sota_results.json"
    )
    out_p = ROOT / out_name

    # 1. Verify v17 input SHA-256 + overlap sources (test_accessed = False)
    for rel_path, expected in json.loads((ROOT / "input-sha256.json").read_text()).items():
        with (ROOT / "inputs" / rel_path).open("rb") as fh:
            if hashlib.file_digest(fh, "sha256").hexdigest() != expected:
                raise RuntimeError(f"Input SHA-256 mismatch: {rel_path}")
    verify_loaded_overlap_sources(
        v17_dir,
        (
            *DISJOINT_CLASS1_ELUTION_EXCL,
            *DISJOINT_CLASS2_ELUTION_EXCL,
            *DISJOINT_CLASS2_BA_EXCL,
            *DISJOINT_CLASS1_TCELL_EXCL,
            *DISJOINT_CLASS2_TCELL_EXCL,
        ),
    )
    print(f"[netmhc-sota] Verified v17 inputs & overlap sources cleanly (workers={n_workers}).", flush=True)

    # 2. Build primary peptide -> (n_flank, c_flank) map from peptide_mappings.parquet
    pm = pq.read_table(
        v17_dir / "peptide_mappings.parquet",
        columns=["peptide", "n_flank", "c_flank", "is_primary"],
    )
    pm_p = pm.filter(pc.equal(pm["is_primary"], True))
    flank_map: dict[str, tuple[str, str]] = {}
    for pep, nf, cf in zip(
        pm_p["peptide"].to_pylist(),
        pm_p["n_flank"].to_pylist(),
        pm_p["c_flank"].to_pylist(),
    ):
        flank_map[str(pep).upper()] = (_clean_flank(str(nf or "")), _clean_flank(str(cf or "")))
    print(f"[netmhc-sota] Loaded primary flank map: {len(flank_map):,} peptides.", flush=True)

    # 3. Load v17 validation split & construct exact deterministic disjoint suites
    hl_val = load_hitlist_v2_release(
        v17_dir,
        policy=HitlistV2LoadPolicy(
            splits=("validation",),
            allow_test_split=False,
            load_contrasts=False,
            load_bulk_ms=False,
        ),
    )
    otf = OnTheFlyElutionDecoySampler(
        proteome_parquet=v17_dir / "proteins.parquet",
        k_uniform=6,
        k_same_protein=2,
        unified_lengths=tuple(range(5, 41)),
        apply_to_all_elution_positives=True,
    )
    no_cls2_ba = extract_nonoverlapping_val_observations(
        hl_val.streams.get("class2_quantitative_affinity"),
        excluded_tool_tags=DISJOINT_CLASS2_BA_EXCL,
        max_rows=4_096,
    )
    disj_tc1 = extract_nonoverlapping_val_observations(
        hl_val.streams.get("class1_tcell_response"),
        excluded_tool_tags=DISJOINT_CLASS1_TCELL_EXCL,
        max_rows=4_096,
    )
    disj_tc2 = extract_nonoverlapping_val_observations(
        hl_val.streams.get("class2_tcell_response"),
        excluded_tool_tags=DISJOINT_CLASS2_TCELL_EXCL,
        max_rows=8_192,
    )
    disj_tc1_human = [
        r
        for r in disj_tc1
        if r.mhc
        and str(getattr(r.mhc[0], "species1", "") or "") == "Homo sapiens"
        and 8 <= len(str(r.peptide or "").strip()) <= 15
    ]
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
    # Fill missing positive flanks in suites from flank_map if Observation.context lacked them
    for suite in (sa_i, sa_ii, ma_i, ma_ii):
        for entry in suite:
            p_fl = list(entry.get("pos_flanks") or (("", ""),) * len(entry["positives"]))
            fixed_fl = []
            for p, (nf, cf) in zip(entry["positives"], p_fl, strict=True):
                if nf or cf:
                    fixed_fl.append((_clean_flank(nf), _clean_flank(cf)))
                else:
                    fixed_fl.append(flank_map.get(p, ("", "")))
            entry["pos_flanks"] = tuple(fixed_fl)

    # Load #289 and Codex 676
    t289 = pq.read_table(eval_assets / "peptide_family_val_panel.parquet")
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
        context="pf289",
    )
    pf289_rows = [
        r
        for r in t289.to_pylist()
        if r.get("is_external_predictor_disjoint")
        and not str(r.get("record_id") or "").startswith("temporal:")
        and r.get("qualifier") == "="
        and r.get("value_nm") is not None
        and float(r["value_nm"]) > 0.0
    ]
    with (eval_assets / "codex_676_val.pickle").open("rb") as fh:
        codex_obs = list(pickle.load(fh))
    with np.load(eval_assets / "codex_676_replay.npz", allow_pickle=True) as rz:
        codex_replay = {
            k: rz[k] for k in ("target", "allele", "cluster", "head", "method", "reference")
        }

    # Audit exact flank coverage across every panel!
    def _flank_cov_suite(suite: Sequence[dict[str, Any]]) -> dict[str, Any]:
        p_tot = sum(len(e["positives"]) for e in suite)
        p_map = sum(sum(1 for nf, cf in e["pos_flanks"] if nf or cf) for e in suite)
        d_tot = sum(len(e["decoys"]) for e in suite)
        d_map = sum(sum(1 for nf, cf in e["dec_flanks"] if nf or cf) for e in suite)
        return {
            "pos_total": p_tot,
            "pos_with_flank": p_map,
            "pos_pct": round(100.0 * p_map / max(1, p_tot), 1),
            "dec_total": d_tot,
            "dec_with_flank": d_map,
            "dec_pct": round(100.0 * d_map / max(1, d_tot), 1),
        }

    flank_audit = {
        "sa_i": _flank_cov_suite(sa_i),
        "ma_i": _flank_cov_suite(ma_i),
        "sa_ii": _flank_cov_suite(sa_ii),
        "ma_ii": _flank_cov_suite(ma_ii),
        "no_cls2_ba": {
            "total": len(no_cls2_ba),
            "mapped": sum(1 for r in no_cls2_ba if any(flank_map.get(_clean_pep(r.peptide), ("", "")))),
        },
        "pf289": {
            "total": len(pf289_rows),
            "mapped": sum(1 for r in pf289_rows if any(flank_map.get(_clean_pep(r["peptide"]), ("", "")))),
        },
        "codex_676": {
            "total": len(codex_obs),
            "mapped": sum(1 for r in codex_obs if any(flank_map.get(_clean_pep(r.peptide), ("", "")))),
        },
        "tc1": {
            "total": len(disj_tc1),
            "mapped": sum(1 for r in disj_tc1 if any(flank_map.get(_clean_pep(r.peptide), ("", "")))),
        },
        "tc2": {
            "total": len(disj_tc2),
            "mapped": sum(1 for r in disj_tc2 if any(flank_map.get(_clean_pep(r.peptide), ("", "")))),
        },
    }
    print(f"[netmhc-sota] Flank coverage audit: {json.dumps(flank_audit)}", flush=True)

    # 4. Collect (allele -> [(pep, nf, cf)]) worklists
    c1_items: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for entry in sa_i:
        al = _extract_mhc_allele_str(entry["mhc"])
        if al:
            for p, (nf, cf) in zip(entry["positives"], entry["pos_flanks"], strict=True):
                c1_items[al].append((p, nf, cf))
            for d, (nf, cf) in zip(entry["decoys"], entry["dec_flanks"], strict=True):
                c1_items[al].append((d, nf, cf))
    for entry in ma_i:
        als = [a for a in (_extract_mhc_allele_str(m) for m in entry["mhc"]) if a]
        for al in als:
            for p, (nf, cf) in zip(entry["positives"], entry["pos_flanks"], strict=True):
                c1_items[al].append((p, nf, cf))
            for d, (nf, cf) in zip(entry["decoys"], entry["dec_flanks"], strict=True):
                c1_items[al].append((d, nf, cf))
    for r in disj_tc1:
        if r.mhc:
            al = _extract_mhc_allele_str(r.mhc[0])
            if al:
                pep = _clean_pep(r.peptide)
                nf, cf = flank_map.get(pep, ("", ""))
                c1_items[al].append((pep, nf, cf))

    c2_el_items: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for entry in sa_ii:
        al = _extract_mhc_allele_str(entry["mhc"])
        if al:
            for p, (nf, cf) in zip(entry["positives"], entry["pos_flanks"], strict=True):
                c2_el_items[al].append((p, nf, cf))
            for d, (nf, cf) in zip(entry["decoys"], entry["dec_flanks"], strict=True):
                c2_el_items[al].append((d, nf, cf))
    for entry in ma_ii:
        als = [a for a in (_extract_mhc_allele_str(m) for m in entry["mhc"]) if a]
        for al in als:
            for p, (nf, cf) in zip(entry["positives"], entry["pos_flanks"], strict=True):
                c2_el_items[al].append((p, nf, cf))
            for d, (nf, cf) in zip(entry["decoys"], entry["dec_flanks"], strict=True):
                c2_el_items[al].append((d, nf, cf))

    c2_ba_items: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for r in no_cls2_ba:
        if r.mhc:
            al = _extract_mhc_allele_str(r.mhc[0])
            if al:
                pep = _clean_pep(r.peptide)
                nf, cf = flank_map.get(pep, ("", ""))
                c2_ba_items[al].append((pep, nf, cf))
    for row in pf289_rows:
        al = _normalize_allele(str(row.get("mhc_label") or ""), mhc_class="II")
        if al:
            pep = _clean_pep(row["peptide"])
            nf, cf = flank_map.get(pep, ("", ""))
            c2_ba_items[al].append((pep, nf, cf))
    for r in codex_obs:
        if r.mhc:
            al = _extract_mhc_allele_str(r.mhc[0])
            if al:
                pep = _clean_pep(r.peptide)
                nf, cf = flank_map.get(pep, ("", ""))
                c2_ba_items[al].append((pep, nf, cf))
    for r in disj_tc2:
        if r.mhc:
            al = _extract_mhc_allele_str(r.mhc[0])
            if al:
                pep = _clean_pep(r.peptide)
                nf, cf = flank_map.get(pep, ("", ""))
                c2_ba_items[al].append((pep, nf, cf))

    def _flush_results(
        c1_res: dict[str, Any],
        c1_d: dict[str, Any],
        c2_res: dict[str, Any],
        c2_d: dict[str, Any],
        *,
        complete: bool,
    ) -> None:
        pl = {
            "experiment_id": cfg["experiment_id"],
            "only_class": only_cls,
            "complete": complete,
            "hitlist_release": cfg["hitlist_release"],
            "test_accessed": False,
            "elapsed_sec": round(time.monotonic() - t_start, 1),
            "n_workers": n_workers,
            "flank_coverage_audit": flank_audit,
            "class1_netmhcpan": c1_res,
            "class1_pairwise_diffs": c1_d,
            "class2_netmhciipan": c2_res,
            "class2_pairwise_diffs": c2_d,
        }
        out_p.write_text(json.dumps(pl, indent=2) + "\n", encoding="utf-8")
        _cp(out_p, f"{run_prefix}/result/{out_name}")

    # 5. Run all Class I NetMHCpan 4.2 patch releases (+/- flanks)
    c1_results: dict[str, Any] = {}
    c1_diffs: dict[str, Any] = {}
    c1_tables: dict[str, dict[str, tuple[float | None, float | None, float | None]]] = {}
    if only_cls in ("all", "I"):
        for prog in ("netMHCpan-4.2c", "netMHCpan-4.2e", "netMHCpan-4.2f"):
            for use_fl in (False, True):
                tag = f"{prog}__{'flanks' if use_fl else 'no_flanks'}"
                tbl = _score_parallel(
                    tag, prog, "c1_el", use_fl, c1_items, (8, 14), max_workers=n_workers
                )
                c1_tables[tag] = tbl
                c1_results[tag] = {
                    "sa_i_all": _eval_sa_elution(sa_i, tbl, use_flanks=use_fl, mapped_only=False),
                    "sa_i_mapped": _eval_sa_elution(sa_i, tbl, use_flanks=use_fl, mapped_only=True),
                    "ma_i_all_score": _eval_ma_elution(
                        ma_i, tbl, use_flanks=use_fl, mapped_only=False, use_rank=False
                    ),
                    "ma_i_all_rank": _eval_ma_elution(
                        ma_i, tbl, use_flanks=use_fl, mapped_only=False, use_rank=True
                    ),
                    "ma_i_mapped_score": _eval_ma_elution(
                        ma_i, tbl, use_flanks=use_fl, mapped_only=True, use_rank=False
                    ),
                    "ma_i_mapped_rank": _eval_ma_elution(
                        ma_i, tbl, use_flanks=use_fl, mapped_only=True, use_rank=True
                    ),
                    "tc1_all": _eval_tcell(
                        disj_tc1, tbl, flank_map, use_flanks=use_fl, score_kind="el", mapped_only=False
                    ),
                    "tc1_mapped": _eval_tcell(
                        disj_tc1, tbl, flank_map, use_flanks=use_fl, score_kind="el", mapped_only=True
                    ),
                    "tc1_human_8_15": _eval_tcell(
                        disj_tc1_human,
                        tbl,
                        flank_map,
                        use_flanks=use_fl,
                        score_kind="el",
                        mapped_only=False,
                    ),
                }
                _flush_results(c1_results, c1_diffs, {}, {}, complete=False)

        c1_diffs = {
            "4.2c_vs_4.2e__no_flanks": _pairwise_diff(
                c1_tables["netMHCpan-4.2c__no_flanks"], c1_tables["netMHCpan-4.2e__no_flanks"], 0
            ),
            "4.2c_vs_4.2f__no_flanks": _pairwise_diff(
                c1_tables["netMHCpan-4.2c__no_flanks"], c1_tables["netMHCpan-4.2f__no_flanks"], 0
            ),
            "4.2e_vs_4.2f__no_flanks": _pairwise_diff(
                c1_tables["netMHCpan-4.2e__no_flanks"], c1_tables["netMHCpan-4.2f__no_flanks"], 0
            ),
            "4.2c_vs_4.2e__flanks": _pairwise_diff(
                c1_tables["netMHCpan-4.2c__flanks"], c1_tables["netMHCpan-4.2e__flanks"], 0
            ),
            "4.2c_vs_4.2f__flanks": _pairwise_diff(
                c1_tables["netMHCpan-4.2c__flanks"], c1_tables["netMHCpan-4.2f__flanks"], 0
            ),
            "4.2e_vs_4.2f__flanks": _pairwise_diff(
                c1_tables["netMHCpan-4.2e__flanks"], c1_tables["netMHCpan-4.2f__flanks"], 0
            ),
        }
        del c1_tables

    # 6. Run all Class II NetMHCIIpan 4.3 patch releases (+/- flanks)
    c2_results: dict[str, Any] = {}
    c2_diffs: dict[str, Any] = {}
    c2_el_tables: dict[str, dict[str, tuple[float | None, float | None, float | None]]] = {}
    c2_ba_tables: dict[str, dict[str, tuple[float | None, float | None, float | None]]] = {}
    if only_cls in ("all", "II"):
        for prog in ("netMHCIIpan-4.3b", "netMHCIIpan-4.3h", "netMHCIIpan-4.3k"):
            for use_fl in (False, True):
                tag = f"{prog}__{'flanks' if use_fl else 'no_flanks'}"
                tbl_el = _score_parallel(
                    f"{tag}[EL]", prog, "c2_el", use_fl, c2_el_items, (9, 30), max_workers=n_workers
                )
                tbl_ba = _score_parallel(
                    f"{tag}[BA+EL]", prog, "c2_ba", use_fl, c2_ba_items, (9, 30), max_workers=n_workers
                )
                c2_el_tables[tag] = tbl_el
                c2_ba_tables[tag] = tbl_ba
                c2_results[tag] = {
                    "sa_ii_all": _eval_sa_elution(sa_ii, tbl_el, use_flanks=use_fl, mapped_only=False),
                    "sa_ii_mapped": _eval_sa_elution(
                        sa_ii, tbl_el, use_flanks=use_fl, mapped_only=True
                    ),
                    "ma_ii_all_score": _eval_ma_elution(
                        ma_ii, tbl_el, use_flanks=use_fl, mapped_only=False, use_rank=False
                    ),
                    "ma_ii_all_rank": _eval_ma_elution(
                        ma_ii, tbl_el, use_flanks=use_fl, mapped_only=False, use_rank=True
                    ),
                    "ma_ii_mapped_score": _eval_ma_elution(
                        ma_ii, tbl_el, use_flanks=use_fl, mapped_only=True, use_rank=False
                    ),
                    "ma_ii_mapped_rank": _eval_ma_elution(
                        ma_ii, tbl_el, use_flanks=use_fl, mapped_only=True, use_rank=True
                    ),
                    "disjoint_cls2_ba_BA": _eval_ba_by_assay(
                        no_cls2_ba, tbl_ba, flank_map, use_flanks=use_fl, score_kind="ba"
                    ),
                    "disjoint_cls2_ba_EL": _eval_ba_by_assay(
                        no_cls2_ba, tbl_ba, flank_map, use_flanks=use_fl, score_kind="el"
                    ),
                    "pf289_BA": _eval_pf289(
                        pf289_rows, tbl_ba, flank_map, use_flanks=use_fl, score_kind="ba"
                    ),
                    "pf289_EL": _eval_pf289(
                        pf289_rows, tbl_ba, flank_map, use_flanks=use_fl, score_kind="el"
                    ),
                    "codex_676_BA": _eval_codex_676(
                        codex_obs, codex_replay, tbl_ba, flank_map, use_flanks=use_fl, score_kind="ba"
                    ),
                    "codex_676_EL": _eval_codex_676(
                        codex_obs, codex_replay, tbl_ba, flank_map, use_flanks=use_fl, score_kind="el"
                    ),
                    "tc2_EL_all": _eval_tcell(
                        disj_tc2, tbl_ba, flank_map, use_flanks=use_fl, score_kind="el", mapped_only=False
                    ),
                    "tc2_EL_mapped": _eval_tcell(
                        disj_tc2, tbl_ba, flank_map, use_flanks=use_fl, score_kind="el", mapped_only=True
                    ),
                    "tc2_BA_all": _eval_tcell(
                        disj_tc2, tbl_ba, flank_map, use_flanks=use_fl, score_kind="ba", mapped_only=False
                    ),
                }
                _flush_results(c1_results, c1_diffs, c2_results, c2_diffs, complete=False)

        c2_diffs = {
            "EL_4.3b_vs_4.3h__no_flanks": _pairwise_diff(
                c2_el_tables["netMHCIIpan-4.3b__no_flanks"],
                c2_el_tables["netMHCIIpan-4.3h__no_flanks"],
                0,
            ),
            "EL_4.3b_vs_4.3k__no_flanks": _pairwise_diff(
                c2_el_tables["netMHCIIpan-4.3b__no_flanks"],
                c2_el_tables["netMHCIIpan-4.3k__no_flanks"],
                0,
            ),
            "EL_4.3h_vs_4.3k__no_flanks": _pairwise_diff(
                c2_el_tables["netMHCIIpan-4.3h__no_flanks"],
                c2_el_tables["netMHCIIpan-4.3k__no_flanks"],
                0,
            ),
            "EL_4.3b_vs_4.3k__flanks": _pairwise_diff(
                c2_el_tables["netMHCIIpan-4.3b__flanks"],
                c2_el_tables["netMHCIIpan-4.3k__flanks"],
                0,
            ),
            "EL_4.3h_vs_4.3k__flanks": _pairwise_diff(
                c2_el_tables["netMHCIIpan-4.3h__flanks"],
                c2_el_tables["netMHCIIpan-4.3k__flanks"],
                0,
            ),
            "BA_4.3b_vs_4.3h__no_flanks": _pairwise_diff(
                c2_ba_tables["netMHCIIpan-4.3b__no_flanks"],
                c2_ba_tables["netMHCIIpan-4.3h__no_flanks"],
                2,
            ),
            "BA_4.3b_vs_4.3k__no_flanks": _pairwise_diff(
                c2_ba_tables["netMHCIIpan-4.3b__no_flanks"],
                c2_ba_tables["netMHCIIpan-4.3k__no_flanks"],
                2,
            ),
            "BA_4.3h_vs_4.3k__no_flanks": _pairwise_diff(
                c2_ba_tables["netMHCIIpan-4.3h__no_flanks"],
                c2_ba_tables["netMHCIIpan-4.3k__no_flanks"],
                2,
            ),
            "BA_4.3h_vs_4.3k__flanks": _pairwise_diff(
                c2_ba_tables["netMHCIIpan-4.3h__flanks"],
                c2_ba_tables["netMHCIIpan-4.3k__flanks"],
                2,
            ),
        }

    _flush_results(c1_results, c1_diffs, c2_results, c2_diffs, complete=True)
    print(
        f"[netmhc-sota] COMPLETE ({only_cls}) in {round(time.monotonic() - t_start, 1)}s -> "
        f"{run_prefix}/result/{out_name}",
        flush=True,
    )


if __name__ == "__main__":
    main()
