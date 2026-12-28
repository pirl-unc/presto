"""Modal H100 GPU Evaluation Engine for Wave J (`J0`-`J7`, Hitlist v16 `SCHEMA_VERSION=8`).

Mounts Modal Volumes directly on GPU so zero multi-GB checkpoints need local download:
  - ``/ckpt``  <- ``presto-checkpoints`` (Wave J ``last.pt``, canonical VAL suites,
                  Hitlist ``v16`` ``2026-12-28_hitlist-v16-open-release`` held-out VAL splits:
                  unseen-study RT/IM, 102 experimental PDB structural registers,
                  ``chen_2020_b51_erap1_kd`` ERAP1-KD contrasts, curated cysteine chemistry)
  - ``/bench`` <- ``proteome-abundance-bench`` (unlabeled ``ref_10k_human_8_12mers.parquet``
                  for calibration std / Guo T ONLY — zero external blind labels touched!)

Saves canonical row-aligned ``val_predictions.npz`` for every arm ``J0``-``J7`` so
``scripts/closeout_wave_j.py`` can compute single-model metrics AND untuned multi-model
ensemble combinations (AUROC, AUPRC, PPV, exact regression, <=500 nM, RT/IM, ERAP1-KD,
and probability-averaged PDB register voting) directly on CPU in seconds.

Canonical TEST and unpublished UNC NUT carcinoma remain strictly sealed
(``test_accessed = False``).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace as dc_replace
import gzip
import importlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

modal: Any = importlib.import_module("modal")

GPU = os.environ.get("PRESTO_MODAL_GPU", "H100!")
CKPT_VOL_NAME = os.environ.get("PRESTO_MODAL_VOLUME", "presto-checkpoints")
BENCH_VOL_NAME = "proteome-abundance-bench"

REPO_ROOT = Path(__file__).resolve().parent.parent
EXP_J_REL = "experiments/2026-12-28_1430_antigravity_v9-wave-j-v16-500step-screen"
HIST_PDB_LOCAL = (
    REPO_ROOT / "artifacts/2026-12-13_wave10-holistic-hitlist/crystal-registers-v41.jsonl.gz"
)
VAL_CORES_LOCAL = (
    REPO_ROOT
    / "experiments/2026-12-27_1845_antigravity_v9-wave-i-v15-tier1-screen"
    / "reproduce/val_teacher_cores_244.json"
)

ckpt_vol = modal.Volume.from_name(CKPT_VOL_NAME)
bench_vol = modal.Volume.from_name(BENCH_VOL_NAME)

app = modal.App("presto-wave-j-eval")

image = (
    modal.Image.from_registry("pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime")
    .apt_install("g++")
    .pip_install(
        "pyyaml",
        "orjson",
        "pyarrow",
        "pandas",
        "mhcgnomes>=3.107.2",
        "mhcseqs>=2.63.0",
        "scipy",
        "scikit-learn",
        "psutil",
    )
    .run_commands("mhcseqs data install catalog")
    .env({"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "PYTHONDONTWRITEBYTECODE": "1"})
)

if modal.is_local():
    for subdir in ("data", "models", "training", "scripts", "inference"):
        if (REPO_ROOT / subdir).is_dir():
            image = image.add_local_dir(
                REPO_ROOT / subdir,
                remote_path=f"/workspace/presto/{subdir}",
                ignore=["**/__pycache__/**", "**/*.pyc"],
            )
    for top_file in ("__init__.py", "pyproject.toml"):
        if (REPO_ROOT / top_file).is_file():
            image = image.add_local_file(
                REPO_ROOT / top_file,
                remote_path=f"/workspace/presto/{top_file}",
            )
    if HIST_PDB_LOCAL.is_file():
        image = image.add_local_file(
            HIST_PDB_LOCAL, remote_path="/eval_assets/crystal-registers-v41.jsonl.gz"
        )
    if VAL_CORES_LOCAL.is_file():
        image = image.add_local_file(
            VAL_CORES_LOCAL, remote_path="/eval_assets/val_teacher_cores_244.json"
        )


TSAMERGE_INVRANK_LOG_STD = 1.1582931930736717
MAX_REG_STARTS = 32

CYS_PROTOCOL_PRESETS: dict[str, dict[str, str]] = {
    "unknown": {},
    "unalkylated_none": {
        "alkylation_state": "unalkylated",
        "reduction_reagent": "none",
        "alkylation_timing": "none",
    },
    "alkylated_lysis": {
        "alkylation_state": "alkylated",
        "reduction_reagent": "none",
        "alkylation_timing": "lysis_only",
    },
    "alkylated_tcep": {
        "alkylation_state": "alkylated",
        "reduction_reagent": "tcep",
        "alkylation_timing": "post_elution",
    },
    "alkylated_dtt": {
        "alkylation_state": "alkylated",
        "reduction_reagent": "dtt",
        "alkylation_timing": "post_elution",
    },
    "open_cysteinylation": {
        "alkylation_state": "open_cysteinylation",
        "reduction_reagent": "none",
        "alkylation_timing": "none",
    },
    "mixed": {
        "alkylation_state": "mixed",
    },
}


def _setup_sys_path() -> None:
    import sys

    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")


def _safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    from scipy.stats import spearmanr

    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if int(m.sum()) < 3:
        return None
    yt, yp = y_true[m], y_pred[m]
    if float(np.std(yt)) <= 1e-12 or float(np.std(yp)) <= 1e-12:
        return None
    v = float(spearmanr(yt, yp).statistic)
    return v if math.isfinite(v) else None


def _fit_guo_temperature(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    fit_intercept: bool = False,
) -> dict[str, float]:
    from scipy.optimize import minimize

    z = logits.astype(np.float64)
    y = labels.astype(np.float64)
    eps = 1e-12

    def _nll(z_scaled: np.ndarray) -> float:
        return float(np.mean(np.logaddexp(0.0, z_scaled) - y * z_scaled))

    def _ece(probs: np.ndarray, n_bins: int = 15) -> float:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        n = len(probs)
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            mask = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
            cnt = int(mask.sum())
            if cnt > 0:
                ece += (cnt / max(1, n)) * abs(
                    float(np.mean(probs[mask])) - float(np.mean(y[mask]))
                )
        return float(ece)

    raw_nll = _nll(z)
    raw_p = 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
    raw_ece = _ece(raw_p)

    if fit_intercept:
        res = minimize(
            lambda p: _nll(z / max(eps, math.exp(p[0])) + p[1]),
            x0=np.array([0.0, 0.0], dtype=np.float64),
            method="BFGS",
        )
        t_opt = float(math.exp(float(res.x[0])))
        b_opt = float(res.x[1])
    else:
        res = minimize(
            lambda p: _nll(z / max(eps, math.exp(p[0]))),
            x0=np.array([0.0], dtype=np.float64),
            method="BFGS",
        )
        t_opt = float(math.exp(float(res.x[0])))
        b_opt = 0.0

    z_cal = z / max(eps, t_opt) + b_opt
    cal_nll = _nll(z_cal)
    cal_p = 1.0 / (1.0 + np.exp(-np.clip(z_cal, -40.0, 40.0)))
    cal_ece = _ece(cal_p)
    return {
        "T": round(t_opt, 4),
        "intercept": round(b_opt, 4),
        "raw_nll": round(raw_nll, 5),
        "cal_nll": round(cal_nll, 5),
        "raw_ece": round(raw_ece, 5),
        "cal_ece": round(cal_ece, 5),
    }


def _locus_of(allele: str) -> str:
    s = str(allele).upper()
    if "HLA-A" in s or s.startswith("A*"):
        return "HLA-A"
    if "HLA-B" in s or s.startswith("B*"):
        return "HLA-B"
    if "HLA-C" in s or s.startswith("C*"):
        return "HLA-C"
    return "OTHER"


def _score_surface_only_gpu(
    model: Any,
    peptides: Sequence[str],
    mhc_input: Any,
    *,
    chunk_size: int = 2048,
) -> np.ndarray:
    import torch
    from presto.data.modular import Context, Observation

    n = len(peptides)
    out = np.empty((n,), dtype=np.float32)
    with torch.inference_mode():
        for i0 in range(0, n, chunk_size):
            i1 = min(n, i0 + chunk_size)
            obs_batch = [
                Observation(
                    observation_id=f"ref:{j}",
                    source="eval",
                    endpoint="elution_observation",
                    peptide=peptides[j],
                    mhc=(mhc_input,),
                    context=Context(),
                    split="validation",
                )
                for j in range(i0, i1)
            ]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                fb = model.forward_batch(obs_batch, compute_receptors=False, surface_only=True)
            out[i0:i1] = fb["row_log_n_surface"].float().cpu().numpy()
    return out


def _select_stratified_phys_rows(
    rows: list[Any],
    *,
    max_runs: int = 24,
    max_per_run: int = 256,
) -> tuple[list[Any], np.ndarray, np.ndarray]:
    """Deterministically select balanced validation RT/IM rows across runs."""
    by_r: dict[str, list[Any]] = {}
    for xr in rows:
        prov_x = xr.provenance or {}
        rg_k = str(prov_x.get("run_group_id") or xr.source)
        by_r.setdefault(rg_k, []).append(xr)
    kept_obs: list[Any] = []
    run_ids: list[int] = []
    y_true: list[float] = []
    r_idx = 0
    for rg_k in sorted(by_r.keys()):
        r_rows = by_r[rg_k]
        if len(r_rows) < 10:
            continue
        r_sub = r_rows[:max_per_run]
        kept_obs.extend(r_sub)
        run_ids.extend([r_idx] * len(r_sub))
        y_true.extend(float(x.value or 0.0) for x in r_sub)
        r_idx += 1
        if r_idx >= max_runs:
            break
    return kept_obs, np.asarray(y_true, dtype=np.float32), np.asarray(run_ids, dtype=np.int32)


def _score_phys_rows_gpu(
    model: Any,
    rows: list[Any],
    *,
    drop_charge: bool = False,
    chunk_size: int = 512,
) -> np.ndarray:
    import torch

    n = len(rows)
    out = np.empty((n,), dtype=np.float32)
    with torch.inference_mode():
        for i0 in range(0, n, chunk_size):
            ch = rows[i0 : min(n, i0 + chunk_size)]
            if drop_charge:
                ch = [
                    dc_replace(
                        x,
                        provenance={
                            k: v for k, v in (x.provenance or {}).items() if k != "precursor_charge"
                        },
                    )
                    for x in ch
                ]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                fb = model.forward_batch(ch, compute_receptors=False)
            out[i0 : i0 + len(ch)] = fb["primary_mu"].detach().float().cpu().numpy()
    return out


def _eval_v16_cys_audit_gpu(
    model: Any,
    cys_obs: list[Any],
    noncys_obs: list[Any],
) -> dict[str, Any]:
    """Audit BOTH Pres invariance AND MS_Obs protocol shift across Hitlist v16 Cys chemistries."""
    import torch

    def _run_proto(obs_list: list[Any], proto: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
        mod_obs = [
            dc_replace(
                o,
                context=dc_replace(o.context, ms_assay=dict(proto)),
            )
            for o in obs_list
        ]
        pres_l: list[np.ndarray] = []
        ms_l: list[np.ndarray] = []
        with torch.inference_mode():
            for i0 in range(0, len(mod_obs), 256):
                ch = mod_obs[i0 : i0 + 256]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    fb = model.forward_batch(ch, compute_receptors=False)
                pres_l.append(fb["row_log_n_surface"].detach().float().cpu().numpy())
                ms_l.append(fb["row_obs_mu"].detach().float().cpu().numpy())
        return np.concatenate(pres_l), np.concatenate(ms_l)

    by_proto: dict[str, dict[str, np.ndarray]] = {}
    for pname, pdict in CYS_PROTOCOL_PRESETS.items():
        pc, mc = _run_proto(cys_obs, pdict)
        pn, mn = _run_proto(noncys_obs, pdict)
        by_proto[pname] = {"pres_cys": pc, "ms_cys": mc, "pres_non": pn, "ms_non": mn}

    base_pc = by_proto["unknown"]["pres_cys"]
    base_pn = by_proto["unknown"]["pres_non"]
    max_pres_drift = 0.0
    proto_means: dict[str, dict[str, float]] = {}
    for pname, d in by_proto.items():
        drift_c = float(np.max(np.abs(d["pres_cys"] - base_pc)))
        drift_n = float(np.max(np.abs(d["pres_non"] - base_pn)))
        max_pres_drift = max(max_pres_drift, drift_c, drift_n)
        proto_means[pname] = {
            "pres_cys_mean": round(float(np.mean(d["pres_cys"])), 4),
            "pres_non_mean": round(float(np.mean(d["pres_non"])), 4),
            "ms_cys_mean": round(float(np.mean(d["ms_cys"])), 4),
            "ms_non_mean": round(float(np.mean(d["ms_non"])), 4),
            "ms_cys_minus_non": round(float(np.mean(d["ms_cys"]) - np.mean(d["ms_non"])), 4),
            "pres_max_abs_drift_vs_unknown": round(max(drift_c, drift_n), 6),
        }

    def _dd(p_a: str, p_b: str) -> dict[str, float]:
        # Double-difference: [MS(p_a) - MS(p_b)]_Cys - [MS(p_a) - MS(p_b)]_NonCys
        dc = float(np.mean(by_proto[p_a]["ms_cys"] - by_proto[p_b]["ms_cys"]))
        dn = float(np.mean(by_proto[p_a]["ms_non"] - by_proto[p_b]["ms_non"]))
        return {
            "cys_diff": round(dc, 4),
            "noncys_diff": round(dn, 4),
            "cys_specific_dd": round(dc - dn, 4),
        }

    unalk_vs_alk = _dd("unalkylated_none", "alkylated_lysis")
    open_vs_unalk = _dd("open_cysteinylation", "unalkylated_none")
    tcep_vs_unalk = _dd("alkylated_tcep", "unalkylated_none")
    dtt_vs_unalk = _dd("alkylated_dtt", "unalkylated_none")
    return {
        "n_cys": len(cys_obs),
        "n_noncys": len(noncys_obs),
        "pres_protocol_invariant": bool(max_pres_drift < 1e-4),
        "max_pres_abs_drift": round(max_pres_drift, 6),
        "unalk_minus_alk_lysis": unalk_vs_alk,
        "open_cys_minus_unalk": open_vs_unalk,
        "tcep_minus_unalk": tcep_vs_unalk,
        "dtt_minus_unalk": dtt_vs_unalk,
        "passed_cys_dissoc": bool(unalk_vs_alk["cys_specific_dd"] < -0.05),
        "by_protocol": proto_means,
    }


def _score_v8_obs_gpu(
    model: Any,
    obs_list: Sequence[Any],
    *,
    compute_receptors: bool = False,
    chunk_size: int = 512,
) -> dict[str, np.ndarray]:
    """Score observations on CUDA with BF16 autocast and explicit receptor gating."""
    import torch

    pres_l, phys_l, ms_l, prim_l, neg_kd_l, mm_l = [], [], [], [], [], []
    with torch.inference_mode():
        for i in range(0, len(obs_list), chunk_size):
            sub = obs_list[i : i + chunk_size]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                b = model.forward_batch(sub, compute_receptors=bool(compute_receptors))
            pres_l.append(b["row_log_n_surface"].float().cpu().numpy())
            phys_l.append(
                b.get("row_log_n_surface_physics", b["row_log_n_surface"]).float().cpu().numpy()
            )
            ms_l.append(b["row_obs_mu"].float().cpu().numpy())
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


def _eval_v16_pdb_val_registers_gpu(
    model: Any,
    val_records: list[Any],
    hist_pdb_keys: set[tuple[str, str]],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Evaluate strictly held-out 102 Hitlist v16 validation PDB crystal structures.

    Also saves per-structure start-marginal probability arrays ``(N, MAX_REG_STARTS)``
    so multi-model ensemble register voting can be computed directly on CPU.
    """
    from presto.data.modular import Context, Observation
    from presto.scripts.eval_register_accuracy import _predict_registers

    n = len(val_records)
    start_probs = np.zeros((n, MAX_REG_STARTS), dtype=np.float32)
    true_starts = np.zeros((n,), dtype=np.int32)
    true_lens = np.zeros((n,), dtype=np.int32)
    pred_starts = np.full((n,), -1, dtype=np.int32)
    pred_lens = np.full((n,), -1, dtype=np.int32)
    top3_hits = np.zeros((n,), dtype=np.int8)
    cls_flags = np.zeros((n,), dtype=np.int8)  # 1 = Class I, 2 = Class II
    unseen_flags = np.zeros((n,), dtype=np.int8)  # 1 = zero overlap with historical v41 PDBs
    tethered_flags = np.zeros((n,), dtype=np.int8)

    obs_rows = [
        Observation(
            observation_id=f"v16_pdb_val:{i}:{rec.pdb_id}",
            source="hitlist_v16_structural_registers",
            endpoint="qualitative_binding",
            peptide=str(rec.peptide),
            mhc=(rec.mhc,),
            value=1.0,
            unit="binary",
            split="validation",
            context=Context(delivery="peptide"),
        )
        for i, rec in enumerate(val_records)
    ]
    regs = _predict_registers(model, obs_rows) if obs_rows else []
    for i, (rec, reg) in enumerate(zip(val_records, regs, strict=True)):
        pep = str(rec.peptide)
        c_cls = 1 if str(rec.mhc_class).upper() == "I" else 2
        cls_flags[i] = c_cls
        tethered_flags[i] = 1 if bool(rec.is_tethered) else 0
        core_s = str(rec.core_9mer or rec.binding_span or "")
        true_starts[i] = int(rec.core_start)
        true_lens[i] = len(core_s) if core_s else min(9, len(pep))
        il_pep = pep.upper().replace("I", "L")
        il_core = core_s.upper().replace("I", "L")
        if (il_pep, il_core) not in hist_pdb_keys and (
            rec.pdb_id.upper(),
            il_pep,
        ) not in hist_pdb_keys:
            unseen_flags[i] = 1

        if isinstance(reg, dict):
            ps = int(reg.get("core_start", -1))
            pl = int(reg.get("core_len", -1))
            pred_starts[i] = ps
            pred_lens[i] = pl
            cands = reg.get("candidates") or []
            for cand in cands:
                cs = int(cand.get("start", -1))
                cp = float(cand.get("prob", 0.0))
                if 0 <= cs < MAX_REG_STARTS and math.isfinite(cp):
                    start_probs[i, cs] += cp
            tot_p = float(start_probs[i].sum())
            if tot_p > 1e-8:
                start_probs[i] /= tot_p
            elif 0 <= ps < MAX_REG_STARTS:
                start_probs[i, ps] = 1.0
            top3_s = {int(c.get("start", -1)) for c in cands[:3]}
            if ps >= 0:
                top3_s.add(ps)
            top3_hits[i] = 1 if int(true_starts[i]) in top3_s else 0

    def _slice_stats(mask: np.ndarray) -> dict[str, Any]:
        cnt = int(mask.sum())
        if cnt == 0:
            return {"n": 0, "top1_exact": None, "within_1": None, "top3_exact": None}
        ex = (pred_starts[mask] == true_starts[mask]).astype(np.float64)
        w1 = (np.abs(pred_starts[mask] - true_starts[mask]) <= 1).astype(np.float64)
        t3 = top3_hits[mask].astype(np.float64)
        return {
            "n": cnt,
            "top1_exact": round(float(np.mean(ex)), 4),
            "within_1": round(float(np.mean(w1)), 4),
            "top3_exact": round(float(np.mean(t3)), 4),
        }

    c1_m = cls_flags == 1
    c2_m = cls_flags == 2
    c2_unseen_m = (cls_flags == 2) & (unseen_flags == 1)
    c2_nonteth_m = (cls_flags == 2) & (tethered_flags == 0)
    summary = {
        "all_val_102": _slice_stats(np.ones(n, dtype=bool)),
        "class_I_val": _slice_stats(c1_m),
        "class_II_val": _slice_stats(c2_m),
        "class_II_val_nontethered": _slice_stats(c2_nonteth_m),
        "class_II_val_strictly_unseen_vs_v41": _slice_stats(c2_unseen_m),
    }
    arrays = {
        "v16_pdb_start_probs": start_probs,
        "v16_pdb_true_starts": true_starts,
        "v16_pdb_true_lens": true_lens,
        "v16_pdb_pred_starts": pred_starts,
        "v16_pdb_cls": cls_flags,
        "v16_pdb_unseen": unseen_flags,
        "v16_pdb_tethered": tethered_flags,
    }
    return summary, arrays


def _eval_chen_b51_with_arrays_gpu(
    model: Any,
    apc_val_rows: list[Any],
    *,
    batch_size: int = 512,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Evaluate held-out v16 chen_2020_b51 contrasts AND return per-pair predictions."""
    import torch
    from presto.training.train_v8 import (
        _prepare_apc_contrast_pairs,
        evaluate_v8_apc_contrast_suite,
    )

    summary = evaluate_v8_apc_contrast_suite(
        model, apc_val_rows, max_rows=0, batch_size=int(batch_size)
    )
    valid_pert, valid_ctrl, metas = _prepare_apc_contrast_pairs(apc_val_rows)
    if not valid_pert:
        return summary, {}
    n = len(valid_pert)
    preds = np.empty((n,), dtype=np.float32)
    tgts = np.empty((n,), dtype=np.float32)
    is_p2_pro = np.zeros((n,), dtype=np.int8)
    is_p2_ala = np.zeros((n,), dtype=np.int8)
    is_exact = np.zeros((n,), dtype=np.int8)
    with torch.inference_mode():
        for i0 in range(0, n, int(batch_size)):
            p_ch = valid_pert[i0 : i0 + int(batch_size)]
            c_ch = valid_ctrl[i0 : i0 + int(batch_size)]
            m_ch = metas[i0 : i0 + int(batch_size)]
            m = len(p_ch)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                fb = model.forward_batch(list(p_ch) + list(c_ch), compute_receptors=False)
            surf_mu = fb["row_pres_mu"].float()
            q1_mu = fb["q1_mu"].float()
            use_q1 = torch.tensor(
                [
                    (not r.mhc)
                    or str(cm.get("calibration_mode") or "") == "mapp_proteasome_relative"
                    for r, cm in zip(p_ch, m_ch, strict=True)
                ],
                device=surf_mu.device,
                dtype=torch.bool,
            )
            sc_p = torch.where(use_q1, q1_mu[:m], surf_mu[:m])
            sc_c = torch.where(use_q1, q1_mu[m : 2 * m], surf_mu[m : 2 * m])
            p_fc = ((sc_p - sc_c) / math.log(2.0)).detach().cpu().numpy()
            preds[i0 : i0 + m] = p_fc
            for j, (obs_p, cm) in enumerate(zip(p_ch, m_ch, strict=True)):
                tgts[i0 + j] = float(cm["target_log2_fc"])
                is_exact[i0 + j] = 1 if str(cm.get("censor") or "exact") == "exact" else 0
                if len(obs_p.peptide) >= 2:
                    p2 = obs_p.peptide[1].upper()
                    is_p2_pro[i0 + j] = 1 if p2 == "P" else 0
                    is_p2_ala[i0 + j] = 1 if p2 == "A" else 0
    return summary, {
        "chen_b51_pred_delta": preds,
        "chen_b51_true_delta": tgts,
        "chen_b51_is_exact": is_exact,
        "chen_b51_is_p2_pro": is_p2_pro,
        "chen_b51_is_p2_ala": is_p2_ala,
    }


@app.function(
    image=image,
    gpu=GPU,
    cpu=8,
    memory=65536,
    timeout=3600,
    volumes={"/ckpt": ckpt_vol, "/bench": bench_vol},
    retries=0,
)
def eval_wave_j_closeout_gpu(
    arm_ckpt_map: dict[str, str],
    force: bool = False,
) -> dict[str, Any]:
    """Run complete Hitlist v16 GPU closeout across all Wave J arms on a single Modal H100."""
    _setup_sys_path()
    import pyarrow.parquet as pq
    import torch

    from presto.data.corpus_loader import build_apc_contrast_pool_from_contrasts
    from presto.data.curate_tcell_context import curate_tcell_observation
    from presto.data.ectodomain import ensure_4domain_mhc, resolve_mhc
    from presto.data.hitlist_v2_loader import (
        HitlistV2LoadPolicy,
        load_hitlist_v2_release,
        load_hitlist_v2_structural_registers,
    )
    from presto.data.modular import Context, Observation
    from presto.data.modular_sources import read_observations_parquet
    from presto.data.tcell_context_mapping import enrich_tcell_observation_context
    from presto.scripts.eval_register_accuracy import _predict_registers
    from presto.scripts.run_v9_error_forensics import (
        _catalog_mhc,
        load_v8_checkpoint,
    )
    from presto.training.class2_core_bootstrap import load_crystal_register_observations

    ckpt_vol.reload()
    bench_vol.reload()

    t_start = time.monotonic()
    gpu_name = torch.cuda.get_device_name(0)
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(
        f"[wave-j-gpu] Starting v16 closeout on {gpu_name} ({gpu_gb:.2f} GB) "
        f"for {list(arm_ckpt_map)}",
        flush=True,
    )

    # 1. Load canonical VAL suites ONCE
    val_dir = Path("/ckpt/2026-12-10_canonical-val-parquet")
    part_b_dir = Path(
        "/ckpt/2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark/inputs"
    )
    exp_stab_path = Path("/ckpt/2026-12-25_presto-v14b-uncapped/expanded_stability_val.parquet")
    v16_dir = Path("/ckpt/2026-12-28_hitlist-v16-open-release")

    aff_val = read_observations_parquet(val_dir / "affinity-validation.parquet")
    hl_val = read_observations_parquet(val_dir / "purified-half_life-validation.parquet")
    exp_stab_val = [
        r
        for r in read_observations_parquet(exp_stab_path)
        if r.qualifier == "=" and r.value is not None and r.mhc and len(r.peptide) >= 5
    ]
    tc_val = [
        enrich_tcell_observation_context(curate_tcell_observation(r))
        for r in read_observations_parquet(val_dir / "tcell-val.parquet")
    ]
    with gzip.open(
        part_b_dir / "part_b_proteome_decoy_suite.json.gz", "rt", encoding="utf-8"
    ) as fh:
        part_b = json.load(fh)
    allele_cat = json.loads((part_b_dir / "allele_catalog.json").read_text(encoding="utf-8"))

    # Pre-build Part B Observation lists once (reused across all 8 arms)
    part_b_pos_obs: dict[str, list[Observation]] = {}
    part_b_dec999_obs: dict[str, dict[str, list[Observation]]] = {"I": {}, "II": {}}
    part_b_n_dec99: dict[str, dict[str, int]] = {"I": {}, "II": {}}
    part_b_pos_alleles: dict[str, list[str]] = {}
    for cls_k in ("I", "II"):
        alleles_k = list(part_b[f"class_{cls_k}_alleles"])
        pos_list_k = [r for r in part_b["positives"][cls_k] if len(str(r.get("peptide", ""))) >= 5]
        dec_pool_k = [
            r for r in part_b["decoy_pools"][cls_k] if len(str(r.get("peptide", ""))) >= 5
        ]
        mhc_map = {al: _catalog_mhc(allele_cat, cls_k, al) for al in alleles_k}
        part_b_pos_alleles[cls_k] = [str(r["allele"]) for r in pos_list_k]
        part_b_pos_obs[cls_k] = [
            Observation(
                observation_id=f"p:{cls_k}:{j}",
                source="val",
                endpoint="elution_observation",
                peptide=str(r["peptide"]),
                mhc=(mhc_map[r["allele"]],),
                context=Context(source_n=r.get("source_n"), source_c=r.get("source_c")),
                split="validation",
            )
            for j, r in enumerate(pos_list_k)
        ]
        pos_by_a: dict[str, list[int]] = defaultdict(list)
        for j, r in enumerate(pos_list_k):
            pos_by_a[str(r["allele"])].append(j)
        for al in alleles_k:
            n_dec99 = min(len(pos_by_a[al]) * 99, len(dec_pool_k))
            n_dec999 = min(len(pos_by_a[al]) * 999, len(dec_pool_k))
            part_b_n_dec99[cls_k][al] = n_dec99
            mhc_a = mhc_map[al]
            part_b_dec999_obs[cls_k][al] = [
                Observation(
                    observation_id=f"d:1to999:{al}:{j}",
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
                for j in range(n_dec999)
            ]

    # Build balanced Cys vs Non-Cys panel (n=200 each) from Part B Class I positives
    cys_panel = [o for o in part_b_pos_obs["I"] if "C" in o.peptide][:200]
    noncys_panel = [o for o in part_b_pos_obs["I"] if "C" not in o.peptide][:200]

    # 2. Load Hitlist v16 validation release (test_accessed = False!)
    hl_val_v16 = load_hitlist_v2_release(
        v16_dir,
        policy=HitlistV2LoadPolicy(
            splits=("validation",),
            load_contrasts=True,
            load_bulk_ms=False,
            allow_test_split=False,
            verify_integrity=False,
        ),
    )
    mhc_cat = {mid: ensure_4domain_mhc(mhc_obj) for mid, mhc_obj in hl_val_v16.mhc_catalog.items()}
    mhc_ids_sorted = sorted(mhc_cat.keys())
    mhc_tuple = tuple(mhc_cat[mid] for mid in mhc_ids_sorted)
    id_to_slot = {mid: idx for idx, mid in enumerate(mhc_ids_sorted)}

    # 2a. Held-out v16 unseen-study RT & TIMS IM validation slices
    rt_pool = hl_val_v16.streams.get("ms_retention_time")
    im_pool = hl_val_v16.streams.get("ms_ion_mobility")
    rt_raw = list(rt_pool)[:48_000] if rt_pool is not None else []
    im_raw = list(im_pool)[:48_000] if im_pool is not None else []
    rt_obs, rt_true, rt_run_idx = _select_stratified_phys_rows(rt_raw, max_runs=24, max_per_run=256)
    im_obs, im_true, im_run_idx = _select_stratified_phys_rows(im_raw, max_runs=24, max_per_run=256)
    print(
        f"[wave-j-gpu] Loaded Hitlist v16 unseen-study physics VAL: "
        f"RT={len(rt_obs):,} ({int(rt_run_idx.max()) + 1 if len(rt_run_idx) else 0} runs), "
        f"IM={len(im_obs):,} ({int(im_run_idx.max()) + 1 if len(im_run_idx) else 0} runs)",
        flush=True,
    )

    # 2b. Held-out v16 chen_2020_b51_erap1_kd validation contrasts
    apc_val_pool = (
        build_apc_contrast_pool_from_contrasts(
            hl_val_v16.contrasts_table,
            mhc_by_id=mhc_cat,
            mhc_tuple=mhc_tuple,
            id_to_slot=id_to_slot,
            split="validation",
            max_rows=None,
            split_policy="hitlist_native",
            flank_hydrator=hl_val_v16.flank_hydrator,
            allow_test_split=False,
        )
        if hl_val_v16.contrasts_table is not None
        else None
    )
    apc_val_rows = list(apc_val_pool) if apc_val_pool is not None else []
    print(
        f"[wave-j-gpu] Loaded held-out v16 APC contrast val rows: {len(apc_val_rows):,}",
        flush=True,
    )

    # 2c. Strictly held-out 102 experimental PDB structural registers (v16 split='validation')
    hist_pdb_keys: set[tuple[str, str]] = set()
    hist_p = Path("/eval_assets/crystal-registers-v41.jsonl.gz")
    if hist_p.is_file():
        for hr in load_crystal_register_observations(hist_p):
            cr = (hr.provenance or {}).get("crystal_register") or {}
            il_p = str(hr.peptide).upper().replace("I", "L")
            il_c = str(cr.get("core_9mer") or cr.get("core") or "").upper().replace("I", "L")
            pdb_id = str(cr.get("pdb_id") or "").upper()
            hist_pdb_keys.add((il_p, il_c))
            if pdb_id:
                hist_pdb_keys.add((pdb_id, il_p))
    v16_val_sregs = load_hitlist_v2_structural_registers(
        v16_dir,
        splits=("validation",),
        allow_test_split=False,
        shared_ctx=None,
    )
    v16_val_sregs = [
        dc_replace(
            r,
            mhc=mhc_cat[r.mhc_id]
            if (r.mhc_id is not None and r.mhc_id in mhc_cat)
            else ensure_4domain_mhc(r.mhc),
        )
        for r in v16_val_sregs
        if len(r.peptide) >= 5
    ]
    print(
        f"[wave-j-gpu] Loaded {len(v16_val_sregs)} strictly held-out v16 VAL PDB crystal registers",
        flush=True,
    )

    # 2d. Optional VAL-244 teacher register agreement
    val_reg_items: list[tuple[Observation, str, int]] = []
    vc_p = Path("/eval_assets/val_teacher_cores_244.json")
    if vc_p.is_file():
        val_cores_meta = json.loads(vc_p.read_text(encoding="utf-8"))
        aff_by_id = {r.observation_id: r for r in aff_val}
        for it in val_cores_meta:
            obs = aff_by_id.get(str(it["obs_id"]))
            if obs is not None:
                val_reg_items.append((obs, str(it["allele"]), int(it["teacher_offset"])))

    # 3. Load unlabeled ref_10k_human_8_12mers.parquet for Class I calibration stats ONLY
    ref10k_tbl = pq.read_table("/bench/nut_blind_v1/ref_10k_human_8_12mers.parquet")
    ref10k_peps = [str(p) for p in ref10k_tbl["peptide"].to_pylist()]
    cal_alleles = sorted(set(part_b["class_I_alleles"]))
    cal_mhc_map: dict[str, Any] = {}
    for al in cal_alleles:
        if al in allele_cat.get("I", {}):
            cal_mhc_map[al] = _catalog_mhc(allele_cat, "I", al)
        else:
            resolved = resolve_mhc(al)
            if resolved is not None:
                cal_mhc_map[al] = ensure_4domain_mhc(resolved)

    out_root = Path("/ckpt/wave_j_closeout")
    out_root.mkdir(parents=True, exist_ok=True)
    summary_path = out_root / "wave_j_gpu_eval_all8.json"
    all_results: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if (summary_path.exists() and not force)
        else {
            "observed_gpu": f"{gpu_name} ({gpu_gb:.2f} GB)",
            "requested_gpu": GPU,
            "schema_version": 8,
            "hitlist_release": "2026-12-28_hitlist-v16-open-release",
            "test_accessed": False,
            "n_apc_contrast_val": len(apc_val_rows),
            "n_v16_rt_val_eval": len(rt_obs),
            "n_v16_im_val_eval": len(im_obs),
            "n_v16_pdb_val_registers": len(v16_val_sregs),
            "n_ref10k_peps": len(ref10k_peps),
            "arms": {},
        }
    )

    for arm, rel_ckpt in arm_ckpt_map.items():
        ckpt_path = Path("/ckpt") / rel_ckpt.lstrip("/")
        if not ckpt_path.is_file():
            print(f"[wave-j-gpu] SKIP {arm}: missing {ckpt_path}", flush=True)
            continue
        arm_dir = out_root / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        npz_path = arm_dir / "val_predictions.npz"
        if not force and arm in all_results.get("arms", {}) and npz_path.is_file():
            print(f"[wave-j-gpu] Reusing cached GPU eval for {arm}", flush=True)
            continue

        t0 = time.monotonic()
        model, meta = load_v8_checkpoint(ckpt_path, use_ema=True)
        model = model.to("cuda").eval()
        print(
            f"[wave-j-gpu] {arm}: step={meta['step']} params={meta['params'] / 1e6:.2f}M "
            f"loaded in {time.monotonic() - t0:.1f}s",
            flush=True,
        )

        # A. Canonical row-aligned val_predictions.npz
        arrays: dict[str, np.ndarray] = {"meta_json": np.array(json.dumps(meta))}
        s_aff = _score_v8_obs_gpu(model, aff_val, compute_receptors=False, chunk_size=512)
        arrays["aff_phys"] = s_aff["prim"]
        arrays["aff_q0_kd"] = -s_aff["neg_kd"]

        s_hl = _score_v8_obs_gpu(model, hl_val, compute_receptors=False, chunk_size=512)
        arrays["hl_phys"] = s_hl["prim"]
        arrays["hl_neg_kd"] = s_hl["neg_kd"]

        s_exp = _score_v8_obs_gpu(model, exp_stab_val, compute_receptors=False, chunk_size=512)
        arrays["exp_stab_phys"] = s_exp["prim"]
        arrays["exp_stab_neg_kd"] = s_exp["neg_kd"]

        # IMPORTANT: compute_receptors=True for T-cell validation so q5_cands multimer scores run!
        s_tc = _score_v8_obs_gpu(model, tc_val, compute_receptors=True, chunk_size=512)
        arrays["tcell_scores"] = np.stack([s_tc["mm"], s_tc["prim"]], axis=1)
        arrays["tcell_pres"] = s_tc["pres"]

        guo_logits: list[np.ndarray] = []
        guo_labels: list[np.ndarray] = []
        for cls_k in ("I", "II"):
            sp = _score_v8_obs_gpu(
                model, part_b_pos_obs[cls_k], compute_receptors=False, chunk_size=512
            )
            arrays[f"pos_{cls_k}"] = np.stack(
                [sp["ms"], sp["pres"], sp["phys"], sp["neg_kd"]], axis=1
            )
            if cls_k == "I":
                guo_logits.append(sp["pres"])
                guo_labels.append(np.ones(len(sp["pres"]), dtype=np.float32))
            for al, dec_obs in part_b_dec999_obs[cls_k].items():
                n99 = part_b_n_dec99[cls_k][al]
                sd = _score_v8_obs_gpu(model, dec_obs, compute_receptors=False, chunk_size=1024)
                arrays[f"dec__{cls_k}||{al}"] = np.stack(
                    [sd["ms"][:n99], sd["pres"][:n99], sd["phys"][:n99], sd["neg_kd"][:n99]],
                    axis=1,
                )
                arrays[f"dec999__{cls_k}||{al}"] = np.stack([sd["ms"], sd["pres"]], axis=1).astype(
                    np.float32
                )
                if cls_k == "I":
                    guo_logits.append(sd["pres"][:n99])
                    guo_labels.append(np.zeros(n99, dtype=np.float32))

        # B. Hitlist v16 unseen-study RT & IM physics arrays
        v16_phys_res: dict[str, Any] = {}
        if rt_obs:
            rt_pred = _score_phys_rows_gpu(model, rt_obs, chunk_size=512)
            arrays["v16_rt_pred"] = rt_pred
            arrays["v16_rt_true"] = rt_true
            arrays["v16_rt_run_idx"] = rt_run_idx
            rt_sps = [
                sp
                for r_i in np.unique(rt_run_idx)
                if (sp := _safe_spearman(rt_true[rt_run_idx == r_i], rt_pred[rt_run_idx == r_i]))
                is not None
            ]
            v16_phys_res["rt_unseen_study_val_spearman"] = (
                round(float(np.mean(rt_sps)), 4) if rt_sps else None
            )
            v16_phys_res["rt_val_n"] = len(rt_obs)
        if im_obs:
            im_pred = _score_phys_rows_gpu(model, im_obs, chunk_size=512)
            im_pred_nc = _score_phys_rows_gpu(model, im_obs, drop_charge=True, chunk_size=512)
            arrays["v16_im_pred"] = im_pred
            arrays["v16_im_pred_no_charge"] = im_pred_nc
            arrays["v16_im_true"] = im_true
            arrays["v16_im_run_idx"] = im_run_idx
            im_sps = [
                sp
                for r_i in np.unique(im_run_idx)
                if (sp := _safe_spearman(im_true[im_run_idx == r_i], im_pred[im_run_idx == r_i]))
                is not None
            ]
            im_nc_sps = [
                sp
                for r_i in np.unique(im_run_idx)
                if (sp := _safe_spearman(im_true[im_run_idx == r_i], im_pred_nc[im_run_idx == r_i]))
                is not None
            ]
            v16_phys_res["im_val_within_run_spearman"] = (
                round(float(np.mean(im_sps)), 4) if im_sps else None
            )
            v16_phys_res["im_val_rmse_inv_k0"] = round(
                float(np.sqrt(np.mean((im_pred - im_true) ** 2))), 4
            )
            v16_phys_res["im_val_no_charge_spearman"] = (
                round(float(np.mean(im_nc_sps)), 4) if im_nc_sps else None
            )
            v16_phys_res["im_val_n"] = len(im_obs)

        # C. Held-out v16 chen_2020_b51 ERAP1-KD contrasts (+ per-pair arrays for ensembling)
        apc_res, chen_arrays = _eval_chen_b51_with_arrays_gpu(model, apc_val_rows, batch_size=512)
        arrays.update(chen_arrays)

        # D. Strictly held-out 102 Hitlist v16 experimental PDB registers (+ start probs)
        pdb_val_res, pdb_arrays = _eval_v16_pdb_val_registers_gpu(
            model, v16_val_sregs, hist_pdb_keys
        )
        arrays.update(pdb_arrays)

        # E. VAL-244 teacher agreement (diagnostic)
        val_teach_res: dict[str, Any] = {}
        if val_reg_items:
            v_regs = _predict_registers(model, [x[0] for x in val_reg_items])
            ex = w1 = n_reg = 0
            for (_, _, t_of), reg in zip(val_reg_items, v_regs, strict=True):
                if reg is None:
                    continue
                ex += int(reg["core_start"] == t_of and reg["core_len"] == 9)
                w1 += int(abs(reg["core_start"] - t_of) <= 1)
                n_reg += 1
            val_teach_res = {
                "n": n_reg,
                "agree_exact": round(ex / max(1, n_reg), 4),
                "within_1": round(w1 / max(1, n_reg), 4),
            }

        # F. Hitlist v16 cysteine Pres-invariance & MS_Obs protocol dissociation audit
        cys_audit = _eval_v16_cys_audit_gpu(model, cys_panel, noncys_panel)

        # G. Unlabeled ref_10k calibration & Guo T (no external labels)
        all_guo_z = np.concatenate(guo_logits).astype(np.float64)
        all_guo_y = np.concatenate(guo_labels).astype(np.float64)
        guo_fixed = _fit_guo_temperature(all_guo_z, all_guo_y, fit_intercept=False)
        all_ref_vals = [
            _score_surface_only_gpu(model, ref10k_peps, mhc_in, chunk_size=2048)
            for mhc_in in cal_mhc_map.values()
        ]
        pooled_ref = np.concatenate(all_ref_vals)
        pooled_std = float(np.std(pooled_ref))
        cal_res = {
            "unlabeled_pooled_mean": round(float(np.mean(pooled_ref)), 4),
            "unlabeled_pooled_std": round(pooled_std, 4),
            "tsamerge_unlabeled_gamma": round(TSAMERGE_INVRANK_LOG_STD / max(1e-6, pooled_std), 4),
            "guo_val_part_b_I_fixed_b0": guo_fixed,
        }

        save_fn: Any = np.savez_compressed
        save_fn(npz_path, **arrays)

        elapsed = time.monotonic() - t0
        all_results["arms"][arm] = {
            "ckpt_rel_path": rel_ckpt,
            "meta": meta,
            "elapsed_sec": round(elapsed, 1),
            "v16_rt_im_val": v16_phys_res,
            "apc_contrast_val": apc_res,
            "v16_pdb_val_registers": pdb_val_res,
            "val244_teacher_agreement": val_teach_res,
            "v16_cys_audit": cys_audit,
            "calibration": cal_res,
        }
        summary_path.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
        ckpt_vol.commit()
        print(
            f"[wave-j-gpu] DONE {arm} in {elapsed:.1f}s | "
            f"RTu={v16_phys_res.get('rt_unseen_study_val_spearman')} "
            f"IM={v16_phys_res.get('im_val_within_run_spearman')} "
            f"PDB_val_I={pdb_val_res['class_I_val']['top1_exact']} "
            f"PDB_val_II={pdb_val_res['class_II_val']['top1_exact']} "
            f"(unseen12={pdb_val_res['class_II_val_strictly_unseen_vs_v41']['top1_exact']}) | "
            f"cys_dd={cys_audit['unalk_minus_alk_lysis']['cys_specific_dd']:+.3f} "
            f"(pres_inv={cys_audit['pres_protocol_invariant']}) | "
            f"chen_p2={apc_res.get('p2_pro_vs_ala_auroc')} std={pooled_std:.3f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    all_results["total_elapsed_sec"] = round(time.monotonic() - t_start, 1)
    summary_path.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
    ckpt_vol.commit()
    return all_results


@app.local_entrypoint()
def main(
    ckpt_map_path: str = f"{EXP_J_REL}/results/arm_ckpt_map.json",
    force: bool = False,
) -> None:
    p = Path(ckpt_map_path)
    if not p.is_file():
        raise FileNotFoundError(
            f"Missing {p}; run `python scripts/closeout_wave_j.py --phase discover` first."
        )
    arm_ckpt_map: dict[str, str] = json.loads(p.read_text(encoding="utf-8"))
    print(f"[wave-j-eval] Launching Modal GPU closeout for {len(arm_ckpt_map)} arms...", flush=True)
    res = eval_wave_j_closeout_gpu.remote(arm_ckpt_map, force=force)
    out_local = REPO_ROOT / EXP_J_REL / "results/wave_j_gpu_eval_all8.json"
    out_local.parent.mkdir(parents=True, exist_ok=True)
    out_local.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[wave-j-eval] Saved local GPU eval summary to {out_local}", flush=True)
