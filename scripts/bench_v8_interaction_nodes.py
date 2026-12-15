#!/usr/bin/env python3
"""Controlled 4-way InteractionNode gradient-flow & convergence benchmark for Presto V8.

Benchmarks ``concat_ffn``, ``add_proj``, ``hadamard_proj``, and ``gated_add_hadamard``
under 100% identical seed, hyperparameters, 11-family FAMO, and deterministic real
Wave 10 + Hitlist multi-modality batches (``test_accessed = False``).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Sequence

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import torch

from presto.data.modular_sources import PARQUET_MHC_CATALOG_KEY, _inflate_parquet_row
from presto.data.curate_tcell_context import curate_tcell_observation
from presto.data.ectodomain import ensure_4domain_mhc
from presto.data.modular import MHCInput, Observation
from presto.models.presto_v8 import VALID_INTERACTION_MODES, PrestoV8, PrestoV8Config
from presto.training.apc_contrasts import QUANT_CONTRAST_KEY
from presto.training.famo import FAMOBalancer
from presto.training.train_v6 import (
    UNIFIED_FAMO_FAMILIES,
    _make_control_observation,
    is_unit_suspect_stability_row,
    observation_target,
)
from presto.training.train_v8 import train_step_v8

_ROOT = Path(__file__).resolve().parents[1]
_W10_DIR = _ROOT / "artifacts/2026-12-13_wave10-holistic-hitlist"
_H281_DIR = _ROOT / "artifacts/2026-12-06_full-hitlist281-maxdata-parquet"
_VAL_DIR = _ROOT / "artifacts/2026-12-10_canonical-val-parquet/parquet"
_APC_DIR = _ROOT / "artifacts/2026-12-10_hitlist2109-quant-and-mech"


def _safe_spearman(
    y_true: Sequence[float] | np.ndarray, y_pred: Sequence[float] | np.ndarray
) -> float:
    if len(y_true) < 4:
        return float("nan")
    if float(np.std(y_true)) < 1e-9 or float(np.std(y_pred)) < 1e-9:
        return float("nan")
    res = spearmanr(y_true, y_pred)
    return float(res.statistic)  # type: ignore[union-attr]


def _safe_auroc(
    y_true: Sequence[float] | np.ndarray, y_pred: Sequence[float] | np.ndarray
) -> float:
    if len(y_true) < 4 or len({int(v > 0.5) for v in y_true}) < 2:
        return float("nan")
    return float(roc_auc_score([int(v > 0.5) for v in y_true], y_pred))


def _load_parquet_split(
    path: Path,
    *,
    want_split: str | None,
    max_rows: int,
    rng: random.Random,
    curate_tc: bool = False,
    mhc_cache: dict[tuple[Any, ...], MHCInput],
) -> list[Observation]:
    pf = pq.ParquetFile(path)
    meta = {**(pf.metadata.metadata or {}), **(pf.schema_arrow.metadata or {})}
    mhc_cat = (
        json.loads(meta[PARQUET_MHC_CATALOG_KEY])["mhc"]
        if PARQUET_MHC_CATALOG_KEY in meta
        else None
    )

    def _enrich(m: MHCInput) -> MHCInput:
        if m.stalk1 and m.stalk2:
            return m
        prov_al = (
            m.provenance.get("allele")
            or m.provenance.get("resolved_allele")
            or m.provenance.get("mhc_allele")
        )
        ck = (m.groove1, m.groove2, m.mhc_class, m.species1, str(prov_al or ""))
        hit = mhc_cache.get(ck)
        if hit is None:
            hit = ensure_4domain_mhc(m)
            mhc_cache[ck] = hit
        return hit

    if mhc_cat is not None:
        mhc_cat = [asdict(_enrich(MHCInput(**e))) for e in mhc_cat]

    # Fast path for huge shards (>50k rows): read only 2 sampled row groups (~6s vs 160s!)
    if pf.num_row_groups > 3 and pf.metadata.num_rows > 50_000:
        rg_ids = sorted(rng.sample(range(pf.num_row_groups), min(2, pf.num_row_groups)))
        raw_col = pf.read_row_groups(rg_ids, columns=["row_json"])["row_json"]
    else:
        raw_col = pf.read(columns=["row_json"])["row_json"]
    n_tot = len(raw_col)
    # Sample up to 3x max_rows indices to filter cleanly by split without scanning huge shards
    sample_cap = min(n_tot, max_rows * 4 if want_split is not None else max_rows)
    idxs = (
        sorted(rng.sample(range(n_tot), sample_cap)) if n_tot > sample_cap else list(range(n_tot))
    )
    rows: list[Observation] = []
    for idx in idxs:
        d = _inflate_parquet_row(json.loads(raw_col[idx].as_py()), mhc_cat)
        obs = Observation.from_dict(d)
        if want_split is not None and obs.split != want_split:
            continue
        if len(obs.peptide) < 5 or obs.value is None:
            continue
        if mhc_cat is None and obs.mhc:
            obs = replace(obs, mhc=tuple(_enrich(m) for m in obs.mhc))
        if curate_tc:
            obs = curate_tcell_observation(obs)
        rows.append(obs)
        if len(rows) >= max_rows:
            break
    return rows


@torch.no_grad()
def _predict_mu(model: PrestoV8, rows: Sequence[Observation], batch_size: int = 128) -> np.ndarray:
    model.eval()
    preds: list[float] = []
    for s0 in range(0, len(rows), batch_size):
        chunk = rows[s0 : s0 + batch_size]
        b = model.forward_batch(chunk, compute_receptors=False)
        preds.extend(b["primary_mu"].detach().float().cpu().tolist())
    return np.asarray(preds, dtype=np.float64)


@torch.no_grad()
def _eval_apc_ko(
    model: PrestoV8, rows: Sequence[Observation], batch_size: int = 64
) -> dict[str, float]:
    model.eval()
    pred_fc: list[float] = []
    tgt_fc: list[float] = []
    for s0 in range(0, len(rows), batch_size):
        chunk = rows[s0 : s0 + batch_size]
        pert, ctrl, metas = [], [], []
        for r in chunk:
            c = (r.provenance or {}).get(QUANT_CONTRAST_KEY)
            if not isinstance(c, dict) or c.get("target_log2_fc") is None:
                continue
            if str(c.get("fc_censor_status") or "exact") != "exact":
                continue
            pert.append(r)
            ctrl.append(_make_control_observation(r, c))
            metas.append(c)
        if not pert:
            continue
        m = len(pert)
        b = model.forward_batch(pert + ctrl, compute_receptors=False)
        sp = b["row_pres_mu"][:m].detach().float().cpu().numpy()
        sc = b["row_pres_mu"][m:].detach().float().cpu().numpy()
        pfc = (sp - sc) / math.log(2.0)
        for p, c in zip(pfc, metas, strict=True):
            pred_fc.append(float(p))
            tgt_fc.append(float(c["target_log2_fc"]))
    if len(tgt_fc) < 4:
        return {"apc_ko_spearman": float("nan"), "apc_ko_sign_acc": float("nan")}
    sign_acc = float(
        np.mean([(p > 0) == (t > 0) for p, t in zip(pred_fc, tgt_fc, strict=True) if abs(t) >= 0.5])
    )
    return {"apc_ko_spearman": _safe_spearman(tgt_fc, pred_fc), "apc_ko_sign_acc": sign_acc}


def _evaluate_all(model: PrestoV8, val_sets: dict[str, list[Observation]]) -> dict[str, float]:
    out: dict[str, float] = {}

    # 1. Exact IC50 (Class I + II)
    for k in ("ic50_cls1", "ic50_cls2"):
        rows = val_sets[k]
        preds = _predict_mu(model, rows)
        tgts = [observation_target(r) for r in rows]
        out[f"{k}_spearman"] = _safe_spearman(tgts, preds)

    # 2. Clean HL74 stability
    hl_rows = val_sets["hl_clean"]
    out["hl_clean_spearman"] = _safe_spearman(
        [observation_target(r) for r in hl_rows], _predict_mu(model, hl_rows)
    )

    # 3. Wave 10 Yeast display (observed Spearman + observed-vs-below_lod AUROC!)
    y_rows = val_sets["yeast"]
    y_preds = _predict_mu(model, y_rows)
    obs_y, obs_p = [], []
    lod_y, lod_p = [], []
    for r, p in zip(y_rows, y_preds, strict=True):
        if r.qualifier == "=" and r.value is not None:
            obs_y.append(float(r.value))
            obs_p.append(float(p))
            lod_y.append(1.0)
            lod_p.append(float(p))
        elif r.qualifier == "<":
            lod_y.append(0.0)
            lod_p.append(float(p))
    out["yeast_obs_spearman"] = _safe_spearman(obs_y, obs_p)
    out["yeast_lod_auroc"] = _safe_auroc(lod_y, lod_p)

    # 4. Wave 10 Q1 Direct Processing (c20S + CatS/L + DeepTAP)
    q1_rows = val_sets["q1_proc"]
    out["q1_proc_auroc"] = _safe_auroc(
        [observation_target(r) for r in q1_rows], _predict_mu(model, q1_rows)
    )

    # 5. Wave 10 Q3 Quantitative Abundance (Bergseng/Pollock)
    q3_rows = val_sets["q3_abund"]
    out["q3_abund_spearman"] = _safe_spearman(
        [float(r.value or 0.0) for r in q3_rows], _predict_mu(model, q3_rows)
    )

    # 6. Wave 10 Q4 MS1 Detectability + Continuous Intensity
    q4_rows = val_sets["q4_ms1"]
    q4_preds = _predict_mu(model, q4_rows)
    out["q4_ms1_auroc"] = _safe_auroc([observation_target(r) for r in q4_rows], q4_preds)
    ms_iy, ms_ip = [], []
    for r, p in zip(q4_rows, q4_preds, strict=True):
        iz = (r.provenance or {}).get("ms1_intensity_z")
        if iz is not None and float(r.value or 0.0) > 0.5:
            ms_iy.append(float(iz))
            ms_ip.append(float(p))
    out["q4_ms1_int_spearman"] = _safe_spearman(ms_iy, ms_ip)

    # 7. Wave 10 Q5 NK Receptors (NKG2A + NKG2C + cross-receptor NKG2A - NKG2C diff!)
    nk_rows = val_sets["q5_nk"]
    nk_preds = _predict_mu(model, nk_rows)
    by_rec: dict[str, tuple[list[float], list[float]]] = {}
    by_pep: dict[str, dict[str, tuple[float, float]]] = {}
    for r, p in zip(nk_rows, nk_preds, strict=True):
        rk = r.endpoint.split("pmhc_quantity:nk_", 1)[1]
        ys, ps = by_rec.setdefault(rk, ([], []))
        ys.append(float(r.value or 0.0))
        ps.append(float(p))
        by_pep.setdefault(r.peptide, {})[rk] = (float(r.value or 0.0), float(p))
    rec_sps = [_safe_spearman(ys, ps) for ys, ps in by_rec.values()]
    out["q5_nk_mean_spearman"] = float(np.nanmean(rec_sps)) if rec_sps else float("nan")
    diff_y, diff_p = [], []
    for rec_map in by_pep.values():
        if "nkg2a_cd94" in rec_map and "nkg2c_cd94" in rec_map:
            diff_y.append(rec_map["nkg2a_cd94"][0] - rec_map["nkg2c_cd94"][0])
            diff_p.append(rec_map["nkg2a_cd94"][1] - rec_map["nkg2c_cd94"][1])
    out["q5_nk_a_minus_c_spearman"] = _safe_spearman(diff_y, diff_p)

    # 8. T-cell CD8+ & CD4+
    tc_rows = val_sets["tcell"]
    out["tcell_val_auroc"] = _safe_auroc(
        [observation_target(r) for r in tc_rows], _predict_mu(model, tc_rows)
    )

    # 9. APC KO Contrasts (paired perturbation - WT)
    out.update(_eval_apc_ko(model, val_sets["apc_ko"]))

    # Composite multi-modality score (mean across all finite normalized metrics)
    core_keys = [
        "ic50_cls1_spearman",
        "ic50_cls2_spearman",
        "hl_clean_spearman",
        "yeast_obs_spearman",
        "yeast_lod_auroc",
        "q1_proc_auroc",
        "q3_abund_spearman",
        "q4_ms1_auroc",
        "q5_nk_mean_spearman",
        "tcell_val_auroc",
        "apc_ko_spearman",
    ]
    vals = [out[k] for k in core_keys if k in out and math.isfinite(out[k])]
    out["composite_mean"] = float(np.mean(vals)) if vals else float("nan")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "mps"))
    ap.add_argument("--modes", type=str, default=",".join(VALID_INTERACTION_MODES))
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=_ROOT
        / "experiments/2026-12-14_1740_antigravity_presto-v8-interaction-node-benchmark",
    )
    args = ap.parse_args()

    device = (
        torch.device("mps")
        if (args.device == "mps" or (args.device == "auto" and torch.backends.mps.is_available()))
        else torch.device("cpu")
    )
    print(
        f"[v8-bench] device={device} steps={args.steps} d_model={args.d_model} lr={args.lr}",
        flush=True,
    )

    t0 = time.monotonic()
    rng = random.Random(args.seed)
    mhc_cache: dict[tuple[Any, ...], MHCInput] = {}

    # Load fast stratified train & held-out val pools (test_accessed = False!)
    bs1 = _load_parquet_split(
        _H281_DIR / "binding_and_stability_cls1.parquet",
        want_split="train",
        max_rows=2500,
        rng=rng,
        mhc_cache=mhc_cache,
    )
    bs2 = _load_parquet_split(
        _H281_DIR / "binding_and_stability_cls2.parquet",
        want_split="train",
        max_rows=2500,
        rng=rng,
        mhc_cache=mhc_cache,
    )
    aff_eps = ("ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50", "qualitative_binding")
    aff_train = [r for r in bs1 + bs2 if r.endpoint in aff_eps]
    stab_train = [r for r in bs1 + bs2 if r.endpoint in ("half_life", "koff", "tm", "td50")]
    elut1 = _load_parquet_split(
        _H281_DIR / "elution_ms_positives_cls1.parquet",
        want_split="train",
        max_rows=1000,
        rng=rng,
        mhc_cache=mhc_cache,
    )
    elut2 = _load_parquet_split(
        _H281_DIR / "elution_ms_positives_cls2.parquet",
        want_split="train",
        max_rows=1000,
        rng=rng,
        mhc_cache=mhc_cache,
    )
    elut_train = elut1 + elut2
    decoy_aa = "ACDEFGHIKLMNPQRSTVWY"
    yeast_train = _load_parquet_split(
        _W10_DIR / "wave10_yeast_continuous.parquet",
        want_split="train",
        max_rows=2500,
        rng=rng,
        mhc_cache=mhc_cache,
    )
    q1_train = _load_parquet_split(
        _W10_DIR / "wave10_q1_processing_full.parquet",
        want_split="train",
        max_rows=2500,
        rng=rng,
        mhc_cache=mhc_cache,
    )
    q3_train = _load_parquet_split(
        _W10_DIR / "wave10_q3_quant_abundance.parquet",
        want_split="train",
        max_rows=1500,
        rng=rng,
        mhc_cache=mhc_cache,
    )
    q4_train = _load_parquet_split(
        _W10_DIR / "wave10_q4_ms1_detect.parquet",
        want_split="train",
        max_rows=2000,
        rng=rng,
        mhc_cache=mhc_cache,
    )
    q5_train = _load_parquet_split(
        _W10_DIR / "wave10_q5_nk_receptors.parquet",
        want_split="train",
        max_rows=2000,
        rng=rng,
        mhc_cache=mhc_cache,
    )
    tc1_train = _load_parquet_split(
        _H281_DIR / "tcell_and_tcr_cls1.parquet",
        want_split="train",
        max_rows=1500,
        rng=rng,
        curate_tc=True,
        mhc_cache=mhc_cache,
    )
    tc2_train = _load_parquet_split(
        _H281_DIR / "tcell_and_tcr_cls2.parquet",
        want_split="train",
        max_rows=1000,
        rng=rng,
        curate_tc=True,
        mhc_cache=mhc_cache,
    )
    tc_train = tc1_train + tc2_train
    apc_all = _load_parquet_split(
        _APC_DIR / "quantitative_apc_contrasts_v2.parquet",
        want_split="train",
        max_rows=2000,
        rng=rng,
        mhc_cache=mhc_cache,
    )
    # Peptide-disjoint 80/20 split of APC contrasts for val
    apc_peps = sorted({r.peptide for r in apc_all})
    rng.shuffle(apc_peps)
    apc_val_peps = set(apc_peps[: max(40, len(apc_peps) // 5)])
    apc_train = [r for r in apc_all if r.peptide not in apc_val_peps]
    apc_val = [r for r in apc_all if r.peptide in apc_val_peps][:300]

    # Held-out validation pools (strictly validation splits; test_accessed = False!)
    aff_val_all = _load_parquet_split(
        _VAL_DIR / "affinity-validation.parquet",
        want_split=None,
        max_rows=1500,
        rng=rng,
        mhc_cache=mhc_cache,
    )
    ic50_val_1 = [
        r
        for r in aff_val_all
        if r.endpoint in ("ic50", "kd", "ec50")
        and r.qualifier == "="
        and r.mhc
        and r.mhc[0].mhc_class == "I"
    ][:250]
    ic50_val_2 = [
        r
        for r in aff_val_all
        if r.endpoint in ("ic50", "kd", "ec50")
        and r.qualifier == "="
        and r.mhc
        and r.mhc[0].mhc_class == "II"
    ][:250]
    hl_val_all = _load_parquet_split(
        _VAL_DIR / "purified-half_life-validation.parquet",
        want_split=None,
        max_rows=500,
        rng=rng,
        mhc_cache=mhc_cache,
    )
    hl_val = [r for r in hl_val_all if r.qualifier == "=" and not is_unit_suspect_stability_row(r)][
        :200
    ]
    yeast_val = _load_parquet_split(
        _W10_DIR / "wave10_yeast_continuous.parquet",
        want_split="validation",
        max_rows=400,
        rng=rng,
        mhc_cache=mhc_cache,
    )
    q1_val = _load_parquet_split(
        _W10_DIR / "wave10_q1_processing_full.parquet",
        want_split="validation",
        max_rows=400,
        rng=rng,
        mhc_cache=mhc_cache,
    )
    q3_val = _load_parquet_split(
        _W10_DIR / "wave10_q3_quant_abundance.parquet",
        want_split="validation",
        max_rows=300,
        rng=rng,
        mhc_cache=mhc_cache,
    )
    q4_val = _load_parquet_split(
        _W10_DIR / "wave10_q4_ms1_detect.parquet",
        want_split="validation",
        max_rows=400,
        rng=rng,
        mhc_cache=mhc_cache,
    )
    q5_val = _load_parquet_split(
        _W10_DIR / "wave10_q5_nk_receptors.parquet",
        want_split="validation",
        max_rows=400,
        rng=rng,
        mhc_cache=mhc_cache,
    )
    tc_val = _load_parquet_split(
        _VAL_DIR / "tcell-val.parquet",
        want_split=None,
        max_rows=400,
        rng=rng,
        curate_tc=True,
        mhc_cache=mhc_cache,
    )
    val_sets = {
        "ic50_cls1": ic50_val_1,
        "ic50_cls2": ic50_val_2,
        "hl_clean": hl_val,
        "yeast": yeast_val,
        "q1_proc": q1_val,
        "q3_abund": q3_val,
        "q4_ms1": q4_val,
        "q5_nk": q5_val,
        "tcell": tc_val,
        "apc_ko": apc_val,
    }
    print(
        f"[v8-bench] Loaded pools in {time.monotonic() - t0:.1f}s | "
        f"train: aff={len(aff_train)} stab={len(stab_train)} yeast={len(yeast_train)} "
        f"q1={len(q1_train)} q3={len(q3_train)} q4={len(q4_train)} q5={len(q5_train)} "
        f"tc={len(tc_train)} apc={len(apc_train)} | "
        f"val: { {k: len(v) for k, v in val_sets.items()} }",
        flush=True,
    )

    # Pre-construct the EXACT same sequence of deterministic multi-modality batches for all 4 modes!
    batch_rng = random.Random(args.seed + 1000)

    def _pick(pool: list[Observation], k: int) -> list[Observation]:
        return [pool[batch_rng.randrange(len(pool))] for _ in range(k)] if pool else []

    def _elut_with_decoys(k_pos: int, k_neg_per_pos: int = 2) -> list[Observation]:
        out_e: list[Observation] = []
        for pos in _pick(elut_train, k_pos):
            out_e.append(pos)
            for j in range(k_neg_per_pos):
                d_pep = "".join(decoy_aa[batch_rng.randrange(20)] for _ in range(len(pos.peptide)))
                out_e.append(
                    replace(
                        pos,
                        observation_id=f"{pos.observation_id}:d{j}",
                        peptide=d_pep,
                        value=0.0,
                        provenance={"parent_observation_id": pos.observation_id},
                    )
                )
        return out_e

    batches: list[tuple[list[Observation], list[Observation]]] = []
    for _ in range(args.steps):
        rows = (
            _pick(aff_train, 16)
            + _pick(stab_train, 10)
            + _elut_with_decoys(8, k_neg_per_pos=2)
            + _pick(yeast_train, 16)
            + _pick(q1_train, 12)
            + _pick(q3_train, 10)
            + _pick(q4_train, 12)
            + _pick(q5_train, 12)
            + _pick(tc_train, 12)
        )
        contrasts = _pick(apc_train, 12)
        batches.append((rows, contrasts))

    results: dict[str, dict[str, Any]] = {}
    stage_keys = [
        "grad_encoder",
        "grad_binding",
        "grad_processing",
        "grad_presentation",
        "grad_ms_obs",
        "grad_recognition",
        "grad_readout",
    ]

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for mode in modes:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        cfg = PrestoV8Config(
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=4,
            d_ff=args.d_model * 2,
            dropout=0.1,
            interaction_mode=mode,
            n_pockets=16,
            n_pool_queries=2,
            d_ctx=64,
        )
        model = PrestoV8(cfg).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
        famo = FAMOBalancer(prior_weights={f: 1.0 for f in UNIFIED_FAMO_FAMILIES})

        step_logs: list[dict[str, float]] = []
        t_mode = time.monotonic()
        for step_idx, (rows, contrasts) in enumerate(batches, start=1):
            ts = time.monotonic()
            m = train_step_v8(
                model,
                opt,
                rows,
                apc_contrast_rows=contrasts,
                famo_balancer=famo,
                max_grad_norm=5.0,
                use_bf16=False,
            )
            m["step_ms"] = (time.monotonic() - ts) * 1000.0
            step_logs.append(m)
            if step_idx in (1, args.steps // 2, args.steps):
                print(
                    f"  [{mode:18s}] step={step_idx:3d}/{args.steps} "
                    f"loss={m['loss_total']:.3f} gnorm={m['gnorm']:.2f} "
                    f"ms={m['step_ms']:.0f} "
                    f"grads=(enc={m['grad_encoder']:.2f} bind={m['grad_binding']:.2f} "
                    f"proc={m['grad_processing']:.2f} pres={m['grad_presentation']:.2f} "
                    f"ms={m['grad_ms_obs']:.2f} rec={m['grad_recognition']:.2f} "
                    f"ro={m['grad_readout']:.2f})",
                    flush=True,
                )
        train_sec = time.monotonic() - t_mode
        val_metrics = _evaluate_all(model, val_sets)

        # Aggregate gradient flow statistics over second half of training (steady state)
        tail = step_logs[len(step_logs) // 2 :]
        stage_means = {k: float(np.mean([s[k] for s in tail])) for k in stage_keys}
        stage_min = min(stage_means.values())
        stage_max = max(stage_means.values())
        balance_ratio = stage_min / max(stage_max, 1e-8)
        gnorm_cv = float(
            np.std([s["gnorm"] for s in tail]) / max(np.mean([s["gnorm"] for s in tail]), 1e-8)
        )

        results[mode] = {
            "interaction_mode": mode,
            "n_params": n_params,
            "train_sec": round(train_sec, 2),
            "ms_per_step": round(float(np.mean([s["step_ms"] for s in tail])), 1),
            "final_loss": round(float(np.mean([s["loss_total"] for s in step_logs[-10:]])), 4),
            "stage_grad_means": {k: round(v, 4) for k, v in stage_means.items()},
            "grad_balance_min_over_max": round(balance_ratio, 4),
            "gnorm_cv": round(gnorm_cv, 4),
            "val_metrics": {
                k: (round(v, 4) if math.isfinite(v) else None) for k, v in val_metrics.items()
            },
            "loss_curve": [round(s["loss_total"], 4) for s in step_logs],
        }
        print(
            f"==> [{mode:18s}] params={n_params:,} {results[mode]['ms_per_step']}ms/step | "
            f"composite={val_metrics['composite_mean']:.4f} | "
            f"IC50_I={val_metrics['ic50_cls1_spearman']:.3f} "
            f"IC50_II={val_metrics['ic50_cls2_spearman']:.3f} "
            f"HL={val_metrics['hl_clean_spearman']:.3f} "
            f"Yeast={val_metrics['yeast_obs_spearman']:.3f}/"
            f"LoD={val_metrics['yeast_lod_auroc']:.3f} "
            f"Q1={val_metrics['q1_proc_auroc']:.3f} Q3={val_metrics['q3_abund_spearman']:.3f} "
            f"MS1={val_metrics['q4_ms1_auroc']:.3f} NK={val_metrics['q5_nk_mean_spearman']:.3f} "
            f"TC={val_metrics['tcell_val_auroc']:.3f} KO={val_metrics['apc_ko_spearman']:.3f} "
            f"| grad_bal={balance_ratio:.3f}",
            flush=True,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "config": {
                    "steps": args.steps,
                    "d_model": args.d_model,
                    "n_layers": args.n_layers,
                    "lr": args.lr,
                    "seed": args.seed,
                    "device": str(device),
                    "test_accessed": False,
                    "val_sizes": {k: len(v) for k, v in val_sets.items()},
                },
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[v8-bench] Saved summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
