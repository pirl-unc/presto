"""Per-example validation prediction dumper & CPU error forensics (V9_C/A6/A8 vs B1/B2).

Loads saved Presto V8/V9 checkpoints (`EMA` weights when present), evaluates canonical held-out
validation suites (`test_accessed = False`) using the exact `runplz_presto_v6.py` protocol,
dumps per-example `.npz` prediction archives into each experiment's `results/` directory, and
runs stratified per-allele, per-length, per-assay, cross-allele delta, and paired bootstrap
(4,000 resamples) error forensics against Track 1 (`B1`/`B2`) `.npz` archives.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import torch

from presto.data.curate_tcell_context import curate_tcell_observation
from presto.data.modular import Context, MHCInput, Observation, observation_target
from presto.data.modular_sources import read_observations_parquet
from presto.data.tcell_context_mapping import enrich_tcell_observation_context
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.isolated_assay_eval import (
    compute_isolated_half_life_metrics,
    compute_isolated_tcell_metrics,
)
from presto.training.sota_scoreboard import clean_hl74_correlation, tcell_family_macro_auc
from presto.training.v6_release_gates import expected_top_k_ppv

VAL_DIR = Path("artifacts/2026-12-10_canonical-val-parquet/parquet")
PART_B_DIR = Path(
    "artifacts/2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark/inputs"
)
B1_NPZ = Path(
    "experiments/2026-12-20_1905_antigravity_v9-anchor-bulge-physim-and-a1plus/"
    "results/B1_a1plus_trackreg_cls2_khard/B1_a1plus_trackreg_cls2_khard_scores.npz"
)
B2_NPZ = Path(
    "experiments/2026-12-20_1905_antigravity_v9-anchor-bulge-physim-and-a1plus/"
    "results/B2_a1plus_trackreg_cls2_khard_alleleswap/B2_a1plus_trackreg_cls2_khard_alleleswap_scores.npz"
)

SOTA_REFS = {
    "ppv_1to99_I": 0.5550,
    "ppv_1to99_II": 0.4333,
    "ic50_I": 0.7584,
    "ic50_II": 0.7779,
    "hl74": 0.2903,
    "cd8_macro": 0.6735,
    "cd4_macro_proxy": 0.6454,
}


def load_v8_checkpoint(ckpt_path: Path, *, use_ema: bool = True) -> tuple[PrestoV8, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = ckpt.get("model_config") or {}
    valid = set(PrestoV8Config.__dataclass_fields__.keys())
    cfg = PrestoV8Config(**{k: v for k, v in cfg_dict.items() if k in valid})
    model = PrestoV8(cfg).eval()
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    used_ema = False
    if use_ema and ckpt.get("ema_state_dict") is not None:
        ema_sd = ckpt["ema_state_dict"]
        shadow = (
            ema_sd.get("shadow")
            if isinstance(ema_sd, dict) and isinstance(ema_sd.get("shadow"), dict)
            else (ema_sd if isinstance(ema_sd, dict) else {})
        )
        if shadow:
            model.load_state_dict(shadow, strict=False)
            used_ema = True
    meta = {
        "step": int(ckpt.get("step", -1)),
        "run_id": str(ckpt.get("run_id") or ckpt_path.stem),
        "used_ema": used_ema,
        "groove_grid_mode": cfg.groove_grid_mode,
        "n_grid_slots": len(cfg.groove_grid_slots)
        if cfg.groove_grid_slots
        else model._n_grid_total,
        "direct_pocket_bilinear": bool(cfg.direct_pocket_bilinear),
        "params": sum(p.numel() for p in model.parameters()),
    }
    return model, meta


def _catalog_mhc(allele_cat: dict[str, Any], cls_k: str, allele: str) -> MHCInput:
    from presto.data.ectodomain import ensure_4domain_mhc

    entry = allele_cat[cls_k][allele]
    mhc = MHCInput(
        groove1=str(entry["groove1"]),
        groove2=str(entry["groove2"]),
        stalk1=entry.get("stalk1"),
        stalk2=entry.get("stalk2"),
        grooves_on_same_chain=entry.get("grooves_on_same_chain"),
        mhc_class=cls_k,
        provenance={"allele": allele},
    )
    return ensure_4domain_mhc(mhc)


@torch.inference_mode()
def score_v8_observations(
    model: PrestoV8, obs_list: Sequence[Observation], *, chunk_size: int = 512
) -> dict[str, np.ndarray]:
    pres_l, phys_l, ms_l, prim_l, neg_kd_l, mm_l = [], [], [], [], [], []
    for i in range(0, len(obs_list), chunk_size):
        sub = obs_list[i : i + chunk_size]
        b = model.forward_batch(sub, compute_receptors=False)
        pres_l.append(b["row_log_n_surface"].float().cpu().numpy())
        phys_l.append(
            b.get("row_log_n_surface_physics", b["row_log_n_surface"]).float().cpu().numpy()
        )
        ms_l.append(b["q4"]["ms_observation"].float().cpu().numpy())
        prim_l.append(b["primary_values"].float().cpu().numpy())
        q5_c = b.get("q5_cands")
        rb = b.get("row_best_q0_cand") or b.get("row_best_cand")
        if q5_c is not None and rb is not None:
            mm_t = q5_c["tcell_multimer_binding"].float().cpu().numpy()
            mm_l.append(
                np.array([float(mm_t[bc]) if bc >= 0 else 0.0 for bc in rb], dtype=np.float32)
            )
        else:
            mm_l.append(np.zeros((len(sub),), dtype=np.float32))
        q0 = b.get("q0")
        cp = b.get("cand_pair_ids")
        if q0 is not None and "log10_kd" in q0 and rb is not None and cp is not None:
            kd_all = q0["log10_kd"].float().cpu().numpy()
            # Store -log10(Kd) so higher = stronger binding (matching B1 col 2 convention)
            neg_kd_l.append(
                np.array(
                    [float(-kd_all[cp[bc]]) if bc >= 0 else np.nan for bc in rb],
                    dtype=np.float32,
                )
            )
        else:
            neg_kd_l.append(np.full((len(sub),), np.nan, dtype=np.float32))
    return {
        "pres": np.concatenate(pres_l).astype(np.float32) if pres_l else np.zeros((0,), np.float32),
        "phys": np.concatenate(phys_l).astype(np.float32) if phys_l else np.zeros((0,), np.float32),
        "ms": np.concatenate(ms_l).astype(np.float32) if ms_l else np.zeros((0,), np.float32),
        "prim": np.concatenate(prim_l).astype(np.float32) if prim_l else np.zeros((0,), np.float32),
        "neg_kd": (
            np.concatenate(neg_kd_l).astype(np.float32) if neg_kd_l else np.zeros((0,), np.float32)
        ),
        "mm": np.concatenate(mm_l).astype(np.float32) if mm_l else np.zeros((0,), np.float32),
    }


def dump_v8_validation_npz(
    name: str,
    ckpt_path: Path,
    out_npz: Path,
    aff_val: list[Observation],
    hl_val: list[Observation],
    tc_val: list[Observation],
    part_b: dict[str, Any],
    allele_cat: dict[str, Any],
    *,
    force: bool = False,
) -> dict[str, Any]:
    if out_npz.exists() and not force:
        print(f"[forensics] Reusing cached {out_npz}", flush=True)
        z = np.load(out_npz, allow_pickle=True)
        return json.loads(str(z["meta_json"]))

    t0 = time.monotonic()
    model, meta = load_v8_checkpoint(ckpt_path)
    print(
        f"[forensics] Loaded {name} (step={meta['step']}, mode={meta['groove_grid_mode']}, "
        f"grid={meta['n_grid_slots']}, params={meta['params'] / 1e6:.2f}M) in "
        f"{time.monotonic() - t0:.1f}s",
        flush=True,
    )

    arrays: dict[str, np.ndarray] = {"meta_json": np.array(json.dumps(meta))}
    # 1. Affinity (all 2,536 rows in exact canonical parquet order: prim + pure q0 log10_kd)
    t1 = time.monotonic()
    s_aff = score_v8_observations(model, aff_val, chunk_size=512)
    arrays["aff_phys"] = s_aff["prim"]
    arrays["aff_q0_kd"] = -s_aff["neg_kd"]
    print(f"  [aff] {len(aff_val)} rows in {time.monotonic() - t1:.1f}s", flush=True)

    # 2. Half-life (all 501 rows in exact canonical parquet order)
    t1 = time.monotonic()
    s_hl = score_v8_observations(model, hl_val, chunk_size=512)
    arrays["hl_phys"] = s_hl["prim"]
    print(f"  [hl] {len(hl_val)} rows in {time.monotonic() - t1:.1f}s", flush=True)

    # 3. T-cell (all 7,437 rows in exact canonical parquet order, matching B1 [mm, track])
    t1 = time.monotonic()
    s_tc = score_v8_observations(model, tc_val, chunk_size=512)
    arrays["tcell_scores"] = np.stack([s_tc["mm"], s_tc["prim"]], axis=1)
    arrays["tcell_pres"] = s_tc["pres"]
    print(f"  [tcell] {len(tc_val)} rows in {time.monotonic() - t1:.1f}s", flush=True)

    # 4. Part B 1:99 (exact canonical order matching runplz_presto_v6 & B1/B2)
    for cls_k in ("I", "II"):
        t1 = time.monotonic()
        alleles_k = list(part_b[f"class_{cls_k}_alleles"])
        pos_list_k = [r for r in part_b["positives"][cls_k] if len(str(r.get("peptide", ""))) >= 5]
        dec_pool_k = [
            r for r in part_b["decoy_pools"][cls_k] if len(str(r.get("peptide", ""))) >= 5
        ]
        mhc_map = {al: _catalog_mhc(allele_cat, cls_k, al) for al in alleles_k}

        pos_obs = [
            Observation(
                observation_id=f"p:{cls_k}:{j}",
                source="val",
                endpoint="elution_observation",
                peptide=str(r["peptide"]),
                mhc=(mhc_map[r["allele"]],),
                context=Context(
                    source_n=r.get("source_n"),
                    source_c=r.get("source_c"),
                ),
                split="validation",
            )
            for j, r in enumerate(pos_list_k)
        ]
        sp = score_v8_observations(model, pos_obs, chunk_size=512)
        arrays[f"pos_{cls_k}"] = np.stack([sp["ms"], sp["pres"], sp["phys"], sp["neg_kd"]], axis=1)

        pos_by_a: dict[str, list[int]] = defaultdict(list)
        for j, r in enumerate(pos_list_k):
            pos_by_a[str(r["allele"])].append(j)
        for al in alleles_k:
            n_dec = len(pos_by_a[al]) * 99
            mhc_a = mhc_map[al]
            dec_obs = [
                Observation(
                    observation_id=f"d:1to99:{al}:{j}",
                    source="val",
                    endpoint="elution_observation",
                    peptide=str(dec_pool_k[j]["peptide"]),
                    mhc=(mhc_a,),
                    context=Context(
                        source_n=dec_pool_k[j].get("source_n"),
                        source_c=dec_pool_k[j].get("source_c"),
                    ),
                    split="validation",
                )
                for j in range(n_dec)
            ]
            sd = score_v8_observations(model, dec_obs, chunk_size=512)
            arrays[f"dec__{cls_k}||{al}"] = np.stack(
                [sd["ms"], sd["pres"], sd["phys"], sd["neg_kd"]], axis=1
            )
        print(
            f"  [part_b cls {cls_k}] {len(pos_obs)} pos + {len(alleles_k)} alleles (1:99) "
            f"in {time.monotonic() - t1:.1f}s",
            flush=True,
        )

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    save_fn: Any = np.savez_compressed
    save_fn(out_npz, **arrays)
    print(f"[forensics] Saved {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB)", flush=True)
    return meta


def paired_bootstrap_spearman(
    y: np.ndarray, a: np.ndarray, b: np.ndarray, *, n_boot: int = 4000, seed: int = 42
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(y)
    ra = float(spearmanr(y, a).statistic)
    rb = float(spearmanr(y, b).statistic)
    diffs = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[k] = float(spearmanr(y[idx], a[idx]).statistic) - float(
            spearmanr(y[idx], b[idx]).statistic
        )
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "a": round(ra, 4),
        "b": round(rb, 4),
        "diff": round(ra - rb, 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
    }


def _top_k_ppv(pos_scores: np.ndarray, dec_scores: np.ndarray) -> float:
    n_pos = int(len(pos_scores))
    scores = np.concatenate([pos_scores, dec_scores]).astype(np.float64)
    labels = np.concatenate(
        [np.ones(n_pos, dtype=np.float64), np.zeros(len(dec_scores), dtype=np.float64)]
    )
    val_ppv, _ = expected_top_k_ppv(scores, labels, n_pos)
    return float(val_ppv)


def _allele_label(row: Observation) -> str:
    if not row.mhc:
        return "unknown"
    m = row.mhc[0]
    prov = m.provenance or {}
    if prov.get("allele"):
        return str(prov["allele"])
    if prov.get("reported_restriction"):
        return str(prov["reported_restriction"])
    cats = prov.get("catalog_alleles")
    if isinstance(cats, (list, tuple)) and cats:
        return "/".join(str(x) for x in cats)
    return f"{m.groove1[:8]}_{m.groove2[:8]}"


def _locus_group(allele: str) -> str:
    al = allele.upper()
    if "DRB" in al or "DRA" in al:
        return "HLA-DR"
    if "DQB" in al or "DQA" in al:
        return "HLA-DQ"
    if "DPB" in al or "DPA" in al:
        return "HLA-DP"
    if al.startswith("H2-") or al.startswith("H-2"):
        return "Mouse-H2"
    return "Other"


def run_forensics(
    model_npzs: dict[str, Path],
    aff_val: list[Observation],
    hl_val: list[Observation],
    tc_val: list[Observation],
    part_b: dict[str, Any],
    out_json: Path,
) -> dict[str, Any]:
    loaded = {k: np.load(p, allow_pickle=True) for k, p in model_npzs.items()}
    names = list(model_npzs.keys())

    # Exact IC50 indices (matching canonical evaluator)
    ic_idx: dict[str, list[int]] = {"I": [], "II": []}
    for i, r in enumerate(aff_val):
        if r.endpoint == "ic50" and r.qualifier == "=" and r.value is not None and r.mhc:
            cls_k = r.mhc[0].mhc_class
            if cls_k in ic_idx:
                ic_idx[cls_k].append(i)
    y_aff = np.array(
        [
            float(observation_target(r)) if (r.value is not None and r.value > 0) else np.nan
            for r in aff_val
        ],
        dtype=np.float64,
    )

    report: dict[str, Any] = {"models": names, "headline": {}, "paired_bootstrap": {}}

    # 1. Headline & isolated metrics for each model
    hl_ex_idx = [
        i
        for i, r in enumerate(hl_val)
        if r.qualifier == "=" and r.value is not None and r.value > 0 and r.mhc
    ]
    hl_ex_rows = [hl_val[i] for i in hl_ex_idx]

    for mname in names:
        z = loaded[mname]
        aff_p = z["aff_phys"].astype(np.float64)
        hl_p = z["hl_phys"].astype(np.float64)
        ic1 = float(spearmanr(y_aff[ic_idx["I"]], aff_p[ic_idx["I"]]).statistic)
        ic2 = float(spearmanr(y_aff[ic_idx["II"]], aff_p[ic_idx["II"]]).statistic)
        iso_hl = compute_isolated_half_life_metrics(hl_ex_rows, hl_p[hl_ex_idx])
        hl74 = float(clean_hl74_correlation(iso_hl, "spearman") or 0.0)

        # Part B 1:99 PPV (MS_Obs=col 0, Pres=col 1, Phys/Aff=col 2, NegKd/Proc=col 3)
        ppv_summary: dict[str, dict[str, float]] = {}
        for cls_k in ("I", "II"):
            alleles_k = list(part_b[f"class_{cls_k}_alleles"])
            pos_list_k = [
                r for r in part_b["positives"][cls_k] if len(str(r.get("peptide", ""))) >= 5
            ]
            pos_by_a: dict[str, list[int]] = defaultdict(list)
            for j, r in enumerate(pos_list_k):
                pos_by_a[str(r["allele"])].append(j)
            pos_arr = z[f"pos_{cls_k}"]
            p_pres, p_ms, p_phys, p_c3 = [], [], [], []
            for al in alleles_k:
                pidx = pos_by_a[al]
                n_pos = len(pidx)
                dec_arr = z[f"dec__{cls_k}||{al}"][: n_pos * 99]
                p_ms.append(_top_k_ppv(pos_arr[pidx, 0], dec_arr[:, 0]))
                p_pres.append(_top_k_ppv(pos_arr[pidx, 1], dec_arr[:, 1]))
                p_phys.append(_top_k_ppv(pos_arr[pidx, 2], dec_arr[:, 2]))
                if np.all(np.isfinite(pos_arr[pidx, 3])) and np.all(np.isfinite(dec_arr[:, 3])):
                    p_c3.append(_top_k_ppv(pos_arr[pidx, 3], dec_arr[:, 3]))
            ppv_summary[cls_k] = {
                "pres": round(float(np.mean(p_pres)), 4),
                "ms_obs": round(float(np.mean(p_ms)), 4),
                "phys_or_aff": round(float(np.mean(p_phys)), 4),
                "neg_kd_or_proc": round(float(np.mean(p_c3)), 4) if p_c3 else float("nan"),
            }

        # T-cell macro AUROC (CD8+ and CD4+, exact parity with runplz_presto_v6)
        tc_mm = z["tcell_scores"][:, 0].astype(np.float64)
        tc_tr = z["tcell_scores"][:, 1].astype(np.float64)
        iso_tc = compute_isolated_tcell_metrics(tc_val, tc_mm, tc_tr)
        cd8_mac = float(tcell_family_macro_auc(iso_tc, "I") or 0.0)
        cd4_mac = float(tcell_family_macro_auc(iso_tc, "II") or 0.0)

        pcts = {
            "ppv_1to99_I": round(100.0 * ppv_summary["I"]["pres"] / SOTA_REFS["ppv_1to99_I"], 1),
            "ppv_1to99_II": round(100.0 * ppv_summary["II"]["pres"] / SOTA_REFS["ppv_1to99_II"], 1),
            "ic50_I": round(100.0 * ic1 / SOTA_REFS["ic50_I"], 1),
            "ic50_II": round(100.0 * ic2 / SOTA_REFS["ic50_II"], 1),
            "hl74": round(100.0 * hl74 / SOTA_REFS["hl74"], 1),
            "cd8_macro": round(100.0 * cd8_mac / SOTA_REFS["cd8_macro"], 1),
            "cd4_macro_proxy": round(100.0 * cd4_mac / SOTA_REFS["cd4_macro_proxy"], 1),
        }
        m6 = round(
            float(
                np.mean(
                    [
                        pcts["ppv_1to99_I"],
                        pcts["ppv_1to99_II"],
                        pcts["ic50_I"],
                        pcts["ic50_II"],
                        pcts["hl74"],
                        pcts["cd8_macro"],
                    ]
                )
            ),
            1,
        )
        report["headline"][mname] = {
            "matched6_pct": m6,
            "pct_sota": pcts,
            "raw": {
                "ppv_1to99_I": ppv_summary["I"],
                "ppv_1to99_II": ppv_summary["II"],
                "ic50_I": round(ic1, 4),
                "ic50_II": round(ic2, 4),
                "hl74": round(hl74, 4),
                "cd8_macro": round(cd8_mac, 4),
                "cd4_macro": round(cd4_mac, 4),
            },
            "isolated_tcell": {
                k: {
                    "n": int(v["n"]),
                    "track_auroc": round(float(v["track_auroc"]), 4),
                    "recog_auroc": (
                        round(float(v["recog_auroc"]), 4)
                        if v.get("recog_auroc") is not None
                        else None
                    ),
                }
                for k, v in iso_tc.items()
                if v.get("track_auroc") is not None
            },
            "isolated_hl": {
                k: {
                    "n": int(v.get("n", v.get("n_exact", 0))),
                    "spearman": round(float(v["spearman"]), 4),
                    "bias": round(float(v.get("bias_log10_min", 0.0)), 3),
                }
                for k, v in iso_hl.items()
                if v.get("spearman") is not None
            },
        }

    # 2. Paired bootstrap 95% CIs for key head-to-head comparisons on IC50 I/II
    for a_name, b_name in (("V9_C", "B1"), ("V9_C", "A6"), ("V9_C", "A8"), ("A6", "B1")):
        if a_name in loaded and b_name in loaded:
            key = f"{a_name}_vs_{b_name}"
            report["paired_bootstrap"][key] = {
                "ic50_I": paired_bootstrap_spearman(
                    y_aff[ic_idx["I"]],
                    loaded[a_name]["aff_phys"][ic_idx["I"]],
                    loaded[b_name]["aff_phys"][ic_idx["I"]],
                ),
                "ic50_II": paired_bootstrap_spearman(
                    y_aff[ic_idx["II"]],
                    loaded[a_name]["aff_phys"][ic_idx["II"]],
                    loaded[b_name]["aff_phys"][ic_idx["II"]],
                ),
            }

    # 3. Deep Class II IC50 Forensics: per-allele, per-length, per-detector, cross-allele delta
    c2_by_al: dict[str, list[int]] = defaultdict(list)
    c2_by_len: dict[str, list[int]] = defaultdict(list)
    c2_by_det: dict[str, list[int]] = defaultdict(list)
    c2_by_pep: dict[str, list[int]] = defaultdict(list)
    for idx in ic_idx["II"]:
        r = aff_val[idx]
        c2_by_al[_allele_label(r)].append(idx)
        lp = len(r.peptide)
        lb = (
            "<=13"
            if lp <= 13
            else ("14" if lp == 14 else ("15" if lp == 15 else ("16-18" if lp <= 18 else ">=19")))
        )
        c2_by_len[lb].append(idx)
        am = getattr(r, "assay_method", None)
        det = str(getattr(am, "detector", None) or "unknown")
        c2_by_det[det].append(idx)
        c2_by_pep[r.peptide].append(idx)

    per_allele_ic2: list[dict[str, Any]] = []
    for al, idxs in sorted(c2_by_al.items(), key=lambda kv: -len(kv[1])):
        if len(idxs) < 10:
            continue
        yt = y_aff[idxs]
        rec: dict[str, Any] = {
            "allele": al,
            "n": len(idxs),
            "true_mean": round(float(yt.mean()), 3),
        }
        for mname in names:
            yp = loaded[mname]["aff_phys"][idxs].astype(np.float64)
            rho = float(spearmanr(yt, yp).statistic)
            rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
            bias = float(np.mean(yp - yt))
            rec[mname] = {"rho": round(rho, 4), "rmse": round(rmse, 3), "bias": round(bias, 3)}
        if "V9_C" in rec and "B1" in rec:
            rec["v9c_minus_b1"] = round(rec["V9_C"]["rho"] - rec["B1"]["rho"], 4)
        per_allele_ic2.append(rec)
    per_allele_ic2.sort(key=lambda x: x.get("v9c_minus_b1", 0.0))

    # Same-peptide cross-allele delta Spearman (does model distinguish alleles on the SAME peptide?)
    shared_pairs: list[tuple[int, int]] = []
    for _pep, idxs in c2_by_pep.items():
        if len(idxs) < 2:
            continue
        for a_i in range(len(idxs)):
            for b_i in range(a_i + 1, len(idxs)):
                if _allele_label(aff_val[idxs[a_i]]) != _allele_label(aff_val[idxs[b_i]]):
                    shared_pairs.append((idxs[a_i], idxs[b_i]))
    delta_ic2: dict[str, Any] = {"n_pairs": len(shared_pairs)}
    if shared_pairs:
        pa = np.array([p[0] for p in shared_pairs])
        pb = np.array([p[1] for p in shared_pairs])
        dy_true = y_aff[pa] - y_aff[pb]
        for mname in names:
            yp = loaded[mname]["aff_phys"].astype(np.float64)
            dy_pred = yp[pa] - yp[pb]
            delta_ic2[mname] = {
                "delta_spearman": round(float(spearmanr(dy_true, dy_pred).statistic), 4),
                "delta_rmse": round(float(np.sqrt(np.mean((dy_pred - dy_true) ** 2))), 3),
                "pred_std": round(float(np.std(dy_pred)), 3),
                "true_std": round(float(np.std(dy_true)), 3),
            }

    # Per-length & per-detector Class II IC50
    per_len_ic2: dict[str, dict[str, Any]] = {}
    for lb in ("<=13", "14", "15", "16-18", ">=19"):
        idxs = c2_by_len.get(lb, [])
        if len(idxs) < 5:
            continue
        yt = y_aff[idxs]
        per_len_ic2[lb] = {"n": len(idxs)}
        for mname in names:
            yp = loaded[mname]["aff_phys"][idxs].astype(np.float64)
            per_len_ic2[lb][mname] = {
                "rho": round(float(spearmanr(yt, yp).statistic), 4),
                "bias": round(float(np.mean(yp - yt)), 3),
            }

    per_det_ic2: dict[str, dict[str, Any]] = {}
    for det, idxs in sorted(c2_by_det.items(), key=lambda kv: -len(kv[1])):
        if len(idxs) < 5:
            continue
        yt = y_aff[idxs]
        per_det_ic2[det] = {"n": len(idxs)}
        for mname in names:
            yp = loaded[mname]["aff_phys"][idxs].astype(np.float64)
            per_det_ic2[det][mname] = {
                "rho": round(float(spearmanr(yt, yp).statistic), 4),
                "bias": round(float(np.mean(yp - yt)), 3),
            }

    # Per-locus Class II IC50 (HLA-DR vs HLA-DQ vs HLA-DP vs Mouse-H2)
    c2_by_loc: dict[str, list[int]] = defaultdict(list)
    for idx in ic_idx["II"]:
        c2_by_loc[_locus_group(_allele_label(aff_val[idx]))].append(idx)
    per_locus_ic2: dict[str, dict[str, Any]] = {}
    for loc, idxs in sorted(c2_by_loc.items(), key=lambda kv: -len(kv[1])):
        yt = y_aff[idxs]
        per_locus_ic2[loc] = {"n": len(idxs)}
        for mname in names:
            yp = loaded[mname]["aff_phys"][idxs].astype(np.float64)
            per_locus_ic2[loc][mname] = {
                "rho": round(float(spearmanr(yt, yp).statistic), 4),
                "rmse": round(float(np.sqrt(np.mean((yp - yt) ** 2))), 3),
                "bias": round(float(np.mean(yp - yt)), 3),
            }

    # 4b. Pure Q0 Kd vs primary_mu comparison on Class II IC50 (exposes fluorescence assay offset!)
    q0_vs_prim: dict[str, Any] = {}
    for mname in names:
        z = loaded[mname]
        if "aff_q0_kd" in z.files:
            yt = y_aff[ic_idx["II"]]
            yp = z["aff_phys"][ic_idx["II"]].astype(np.float64)
            yk = z["aff_q0_kd"][ic_idx["II"]].astype(np.float64)
            fl_sub = [
                i
                for i in ic_idx["II"]
                if getattr(getattr(aff_val[i], "assay_method", None), "detector", None)
                == "fluorescence"
            ]
            q0_vs_prim[mname] = {
                "primary_rho": round(float(spearmanr(yt, yp).statistic), 4),
                "primary_pct_sota": round(
                    100.0 * float(spearmanr(yt, yp).statistic) / SOTA_REFS["ic50_II"], 1
                ),
                "primary_rmse": round(float(np.sqrt(np.mean((yp - yt) ** 2))), 3),
                "q0_kd_rho": round(float(spearmanr(yt, yk).statistic), 4),
                "q0_kd_pct_sota": round(
                    100.0 * float(spearmanr(yt, yk).statistic) / SOTA_REFS["ic50_II"], 1
                ),
                "q0_kd_rmse": round(float(np.sqrt(np.mean((yk - yt) ** 2))), 3),
                "fluor_primary_bias": round(
                    float(np.mean(z["aff_phys"][fl_sub] - y_aff[fl_sub])), 3
                )
                if fl_sub
                else None,
                "fluor_q0_kd_bias": round(float(np.mean(z["aff_q0_kd"][fl_sub] - y_aff[fl_sub])), 3)
                if fl_sub
                else None,
            }

    report["cls2_ic50_forensics"] = {
        "n_total": len(ic_idx["II"]),
        "q0_kd_vs_primary": q0_vs_prim,
        "per_locus": per_locus_ic2,
        "per_allele": per_allele_ic2,
        "same_peptide_cross_allele_delta": delta_ic2,
        "per_length": per_len_ic2,
        "per_detector": per_det_ic2,
    }

    # 4. Deep Class II 1:99 Elution Forensics (all 8 alleles: Pres vs Phys/Aff vs NegKd vs MS_Obs)
    alleles_ii = list(part_b["class_II_alleles"])
    pos_ii = [r for r in part_b["positives"]["II"] if len(str(r.get("peptide", ""))) >= 5]
    dec_ii_pool = [r for r in part_b["decoy_pools"]["II"] if len(str(r.get("peptide", ""))) >= 5]
    pos_ii_by_a: dict[str, list[int]] = defaultdict(list)
    for j, r in enumerate(pos_ii):
        pos_ii_by_a[str(r["allele"])].append(j)

    per_allele_ppv2: list[dict[str, Any]] = []
    for al in alleles_ii:
        pidx = pos_ii_by_a[al]
        n_pos = len(pidx)
        rec = {"allele": al, "locus": _locus_group(al), "n_pos": n_pos, "n_dec": n_pos * 99}
        for mname in names:
            z = loaded[mname]
            pa = z["pos_II"][pidx]
            da = z[f"dec__II||{al}"][: n_pos * 99]
            y_bin = np.concatenate([np.ones(n_pos), np.zeros(n_pos * 99)])
            c3_ppv = (
                round(_top_k_ppv(pa[:, 3], da[:, 3]), 4)
                if (np.all(np.isfinite(pa[:, 3])) and np.all(np.isfinite(da[:, 3])))
                else None
            )
            rec[mname] = {
                "ppv_pres": round(_top_k_ppv(pa[:, 1], da[:, 1]), 4),
                "ppv_ms": round(_top_k_ppv(pa[:, 0], da[:, 0]), 4),
                "ppv_phys_or_aff": round(_top_k_ppv(pa[:, 2], da[:, 2]), 4),
                "ppv_neg_kd_or_proc": c3_ppv,
                "auroc_pres": round(
                    float(roc_auc_score(y_bin, np.concatenate([pa[:, 1], da[:, 1]]))), 4
                ),
                "pos_mean_pres": round(float(pa[:, 1].mean()), 3),
                "dec_top1pct_pres": round(float(np.percentile(da[:, 1], 99)), 3),
            }
        if "V9_C" in rec and "B1" in rec:
            rec["v9c_minus_b1_ppv"] = round(rec["V9_C"]["ppv_pres"] - rec["B1"]["ppv_pres"], 4)
        per_allele_ppv2.append(rec)

    # Paired bootstrap on Class II 1:99 PPV (stratified within each allele, 2000 resamples)
    rng_b = np.random.default_rng(123)
    ppv2_boot: dict[str, dict[str, float]] = {}
    for a_name, b_name in (("V9_C", "B1"), ("V9_C", "A6"), ("V9_C", "A8"), ("A6", "B1")):
        if a_name not in loaded or b_name not in loaded:
            continue
        za, zb = loaded[a_name], loaded[b_name]
        # Precompute per-positive rank indicator against the 1,485 decoys for exact top-k bootstrap
        # Resample positives within each allele (15 pos/allele -> exact 1:99 top-k)
        diffs = np.empty(2000, dtype=np.float64)
        allele_arrays = []
        for al in alleles_ii:
            pidx = pos_ii_by_a[al]
            n_pos = len(pidx)
            allele_arrays.append(
                (
                    n_pos,
                    za["pos_II"][pidx, 1].astype(np.float64),
                    za[f"dec__II||{al}"][: n_pos * 99, 1].astype(np.float64),
                    zb["pos_II"][pidx, 1].astype(np.float64),
                    zb[f"dec__II||{al}"][: n_pos * 99, 1].astype(np.float64),
                )
            )
        obs_a = float(np.mean([_top_k_ppv(pa, da) for _, pa, da, _, _ in allele_arrays]))
        obs_b = float(np.mean([_top_k_ppv(pb, db) for _, _, _, pb, db in allele_arrays]))
        for bi in range(2000):
            sa_l, sb_l = [], []
            for n_pos, pa, da, pb, db in allele_arrays:
                idx = rng_b.integers(0, n_pos, size=n_pos)
                sa_l.append(_top_k_ppv(pa[idx], da))
                sb_l.append(_top_k_ppv(pb[idx], db))
            diffs[bi] = float(np.mean(sa_l) - np.mean(sb_l))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        ppv2_boot[f"{a_name}_vs_{b_name}"] = {
            "a": round(obs_a, 4),
            "b": round(obs_b, 4),
            "diff": round(obs_a - obs_b, 4),
            "ci95_lo": round(float(lo), 4),
            "ci95_hi": round(float(hi), 4),
        }
    report["paired_bootstrap_ppv_ii"] = ppv2_boot

    # Compare false-positive decoy lengths vs true positive lengths on Class II
    pos_lens_ii = np.array([len(str(r["peptide"])) for r in pos_ii])
    dec_lens_ii = np.array([len(str(r["peptide"])) for r in dec_ii_pool[: 15 * 99]])
    fp_len_diag: dict[str, Any] = {
        "true_pos_len_mean": round(float(pos_lens_ii.mean()), 2),
        "true_pos_len_p10_p90": [
            int(np.percentile(pos_lens_ii, 10)),
            int(np.percentile(pos_lens_ii, 90)),
        ],
        "decoy_pool_len_mean": round(float(dec_lens_ii.mean()), 2),
    }
    for mname in names:
        top_fp_lens: list[int] = []
        missed_pos_lens: list[int] = []
        z = loaded[mname]
        for al in alleles_ii:
            pidx = pos_ii_by_a[al]
            n_pos = len(pidx)
            p_sc = z["pos_II"][pidx, 1]
            d_sc = z[f"dec__II||{al}"][: n_pos * 99, 1]
            # Threshold at n_pos-th highest combined score
            comb = np.concatenate([p_sc, d_sc])
            thr = float(np.partition(comb, -n_pos)[-n_pos])
            for k_i, sc in enumerate(d_sc):
                if sc >= thr:
                    top_fp_lens.append(len(str(dec_ii_pool[k_i]["peptide"])))
            for j_i, sc in enumerate(p_sc):
                if sc < thr:
                    missed_pos_lens.append(len(str(pos_ii[pidx[j_i]]["peptide"])))
        fp_len_diag[mname] = {
            "n_top_fp": len(top_fp_lens),
            "top_fp_len_mean": round(float(np.mean(top_fp_lens)), 2) if top_fp_lens else 0.0,
            "top_fp_pct_le12": round(
                100.0 * sum(plen <= 12 for plen in top_fp_lens) / max(1, len(top_fp_lens)), 1
            ),
            "top_fp_pct_ge19": round(
                100.0 * sum(plen >= 19 for plen in top_fp_lens) / max(1, len(top_fp_lens)), 1
            ),
            "missed_pos_len_mean": round(float(np.mean(missed_pos_lens)), 2)
            if missed_pos_lens
            else 0.0,
        }

    report["cls2_elution_forensics"] = {
        "per_allele": per_allele_ppv2,
        "false_positive_length_diagnostics": fp_len_diag,
    }

    # 5. Class I 1:99 per-allele + IC50 per-length breakdown
    alleles_i = list(part_b["class_I_alleles"])
    pos_i = [r for r in part_b["positives"]["I"] if len(str(r.get("peptide", ""))) >= 5]
    pos_i_by_a: dict[str, list[int]] = defaultdict(list)
    for j, r in enumerate(pos_i):
        pos_i_by_a[str(r["allele"])].append(j)
    per_allele_ppv1 = []
    for al in alleles_i:
        pidx = pos_i_by_a[al]
        n_pos = len(pidx)
        rec = {"allele": al, "n_pos": n_pos}
        for mname in names:
            z = loaded[mname]
            pa = z["pos_I"][pidx]
            da = z[f"dec__I||{al}"][: n_pos * 99]
            rec[mname] = {
                "ppv_pres": round(_top_k_ppv(pa[:, 1], da[:, 1]), 4),
                "ppv_ms": round(_top_k_ppv(pa[:, 0], da[:, 0]), 4),
                "ppv_phys_or_aff": round(_top_k_ppv(pa[:, 2], da[:, 2]), 4),
            }
        per_allele_ppv1.append(rec)
    report["cls1_elution_forensics"] = {"per_allele": per_allele_ppv1}

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-dir", default="/tmp/presto_forensics_ckpts")
    p.add_argument("--out-json", default="experiments/reports/v9_forensics_2026-12-22.json")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    torch.set_num_threads(min(8, torch.get_num_threads()))
    aff_val = read_observations_parquet(VAL_DIR / "affinity-validation.parquet")
    hl_val = read_observations_parquet(VAL_DIR / "purified-half_life-validation.parquet")
    tc_val = [
        enrich_tcell_observation_context(curate_tcell_observation(r))
        for r in read_observations_parquet(VAL_DIR / "tcell-val.parquet")
    ]
    with gzip.open(
        PART_B_DIR / "part_b_proteome_decoy_suite.json.gz", "rt", encoding="utf-8"
    ) as fh:
        part_b = json.load(fh)
    allele_cat = json.loads((PART_B_DIR / "allele_catalog.json").read_text(encoding="utf-8"))

    ckpt_dir = Path(args.ckpt_dir)
    v8_targets = {
        "V9_C": (
            ckpt_dir / "V9_C_last.pt",
            Path(
                "experiments/2026-12-21_1815_antigravity_v9-unified-synthesis-bakeoff/"
                "results/V9_C_surface98_L18M_direct_bilinear/val_predictions.npz"
            ),
        ),
        "A6": (
            ckpt_dir / "A6_last.pt",
            Path(
                "experiments/2026-12-20_1905_antigravity_v9-anchor-bulge-physim-and-a1plus/"
                "results/A6_v9_anchor_bulge_L18M_physIM/val_predictions.npz"
            ),
        ),
        "A8": (
            ckpt_dir / "A8_last.pt",
            Path(
                "experiments/2026-12-21_1110_antigravity_mhcseqs258-groove-repr-bakeoff/"
                "results/A8_v9_mhcseqs_groove97/val_predictions.npz"
            ),
        ),
    }

    model_npzs: dict[str, Path] = {"B1": B1_NPZ, "B2": B2_NPZ}
    for name, (ckpt_p, npz_p) in v8_targets.items():
        if ckpt_p.exists() or npz_p.exists():
            dump_v8_validation_npz(
                name, ckpt_p, npz_p, aff_val, hl_val, tc_val, part_b, allele_cat, force=args.force
            )
            model_npzs[name] = npz_p

    rep = run_forensics(model_npzs, aff_val, hl_val, tc_val, part_b, Path(args.out_json))
    print("\n=== FORENSICS SUMMARY ===", flush=True)
    for m, h in rep["headline"].items():
        print(f"{m:6s} M6={h['matched6_pct']:5.1f}% | {h['pct_sota']}", flush=True)
    print("\n=== PAIRED BOOTSTRAP 95% CIs (IC50 I/II + PPV II) ===", flush=True)
    print("IC50:", json.dumps(rep["paired_bootstrap"], indent=2))
    print("PPV II:", json.dumps(rep["paired_bootstrap_ppv_ii"], indent=2))
    print("\n=== CLASS II IC50 BY LOCUS ===", flush=True)
    print(json.dumps(rep["cls2_ic50_forensics"]["per_locus"], indent=2))
    print("\n=== CLASS II CROSS-ALLELE DELTA SPEARMAN (SAME PEPTIDE) ===", flush=True)
    print(json.dumps(rep["cls2_ic50_forensics"]["same_peptide_cross_allele_delta"], indent=2))
    print("\n=== CLASS II IC50 WORST ALLELES (V9_C - B1) ===", flush=True)
    for row in rep["cls2_ic50_forensics"]["per_allele"][:12]:
        print(
            f"  {row['allele']:28s} n={row['n']:3d} | "
            f"B1={row['B1']['rho']:+.3f} (b={row['B1']['bias']:+.2f}) | "
            f"V9_C={row['V9_C']['rho']:+.3f} (b={row['V9_C']['bias']:+.2f}) | "
            f"A6={row['A6']['rho']:+.3f} | A8={row['A8']['rho']:+.3f} | "
            f"Δ(V9C-B1)={row.get('v9c_minus_b1', 0):+.3f}"
        )
    print(
        "\n=== CLASS II 1:99 PART-B PER ALLELE (Pres / Phys-or-Aff / NegKd / MS_Obs) ===",
        flush=True,
    )
    for row in rep["cls2_elution_forensics"]["per_allele"]:
        b1_r, v9_r = row["B1"], row["V9_C"]
        print(
            f"  {row['allele']:32s} | "
            f"B1 Pres={b1_r['ppv_pres']:.3f} Aff={b1_r['ppv_phys_or_aff']:.3f} "
            f"(AUC={b1_r['auroc_pres']:.3f}) | "
            f"V9_C Pres={v9_r['ppv_pres']:.3f} Phys={v9_r['ppv_phys_or_aff']:.3f} "
            f"Kd={v9_r['ppv_neg_kd_or_proc']} MS={v9_r['ppv_ms']:.3f} "
            f"(AUC={v9_r['auroc_pres']:.3f}) | "
            f"A6={row['A6']['ppv_pres']:.3f} (Kd={row['A6']['ppv_neg_kd_or_proc']}) | "
            f"A8={row['A8']['ppv_pres']:.3f}"
        )
    print("\n=== HL74 ISOLATED BREAKDOWN ===", flush=True)
    for m in rep["models"]:
        print(f"  {m:6s}:", rep["headline"][m]["isolated_hl"])
    print("\n=== T-CELL ISOLATED BREAKDOWN ===", flush=True)
    for m in rep["models"]:
        print(
            f"  {m:6s}:",
            {k: v["track_auroc"] for k, v in rep["headline"][m]["isolated_tcell"].items()},
        )
    print("\n=== CLASS II FALSE POSITIVE LENGTH DIAGNOSTICS ===", flush=True)
    print(json.dumps(rep["cls2_elution_forensics"]["false_positive_length_diagnostics"], indent=2))
    print("\n=== CLASS II IC50 BY LENGTH & DETECTOR ===", flush=True)
    print("By length:", json.dumps(rep["cls2_ic50_forensics"]["per_length"]))
    print("By detector:", json.dumps(rep["cls2_ic50_forensics"]["per_detector"]))


if __name__ == "__main__":
    main()
