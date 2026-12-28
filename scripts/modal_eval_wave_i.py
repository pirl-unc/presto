"""Modal H100 GPU Evaluation Engine for Wave I (`I0`-`I12`) Closeout & Blind External Benchmarks.

Mounts both Modal Volumes directly on GPU so zero multi-GB checkpoints need to be
downloaded locally:
  - ``/ckpt``  <- ``presto-checkpoints`` (Wave I ``last.pt``, canonical VAL suites,
                  Hitlist ``v15`` held-out ``chen_2020_b51_erap1_kd``, Wave 11 RT/IM physics)
  - ``/bench`` <- ``proteome-abundance-bench`` (``ref_10k_human_8_12mers.parquet``,
                  ``COLO829``/``HCC1395`` non-CTA 300-gene panels, and unpublished UNC NUT
                  carcinoma ``TC-797``/``10-15``/``14169``/``PER403`` CTA, 300-gene & PRM)

Two modes:
  - ``--mode closeout``: Evaluates all completed Wave I arms (``val_predictions.npz``,
    full held-out ``chen_2020_b51_erap1_kd`` P2-Pro vs P2-Ala, canonical Wave 11 RT/IM,
    PDB 151 + unseen VAL 244 binding registers, and ``ref_10k`` unlabeled ``std(logit)`` +
    Guo temperature ``T`` + per-locus ``HLA-A/B/C`` calibration + ``%Rank`` lookup tables).
  - ``--mode external``: Runs zero-leakage external evaluation on ``COLO829``, ``HCC1395``,
    and all 4 unpublished UNC NUT carcinoma cell lines (CTA, 300-gene, Targeted PRM
    copies/cell) head-to-head against MHCflurry, CapHLA, MHCprime, and Topiary Preset 1 /
    1c / 3.

Canonical TEST remains strictly sealed (``test_accessed = False``).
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
EXP_I_REL = "experiments/2026-12-27_1845_antigravity_v9-wave-i-v15-tier1-screen"
PDB_LOCAL = (
    REPO_ROOT / "artifacts/2026-12-13_wave10-holistic-hitlist/crystal-registers-v41.jsonl.gz"
)
VAL_CORES_LOCAL = REPO_ROOT / EXP_I_REL / "reproduce/val_teacher_cores_244.json"

ckpt_vol = modal.Volume.from_name(CKPT_VOL_NAME)
bench_vol = modal.Volume.from_name(BENCH_VOL_NAME)

app = modal.App("presto-wave-i-eval")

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
    # Selectively mount only Presto source code & tiny eval assets (never 67 GB artifacts/)
    for subdir in ("data", "models", "training", "scripts"):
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
    if PDB_LOCAL.is_file():
        image = image.add_local_file(
            PDB_LOCAL, remote_path="/eval_assets/crystal-registers-v41.jsonl.gz"
        )
    if VAL_CORES_LOCAL.is_file():
        image = image.add_local_file(
            VAL_CORES_LOCAL, remote_path="/eval_assets/val_teacher_cores_244.json"
        )


CELL_LINE_ALLELES: dict[str, list[str]] = {
    "COLO829": ["HLA-A*01:01", "HLA-B*08:01", "HLA-B*40:02", "HLA-C*03:04", "HLA-C*07:06"],
    "HCC1395": ["HLA-A*29:02", "HLA-B*08:01", "HLA-B*45:01", "HLA-C*06:02", "HLA-C*07:01"],
    "TC-797": ["HLA-A*02:01", "HLA-B*07:06", "HLA-B*18:01", "HLA-C*05:01", "HLA-C*07:02"],
    "10-15": [
        "HLA-A*02:01",
        "HLA-A*03:01",
        "HLA-B*27:02",
        "HLA-B*35:01",
        "HLA-C*02:02",
        "HLA-C*03:03",
    ],
    "14169": [
        "HLA-A*02:01",
        "HLA-A*29:02",
        "HLA-B*07:02",
        "HLA-B*44:02",
        "HLA-C*05:01",
        "HLA-C*07:02",
    ],
    "PER403": [
        "HLA-A*02:01",
        "HLA-A*24:02",
        "HLA-B*08:01",
        "HLA-B*35:01",
        "HLA-C*04:01",
        "HLA-C*07:01",
    ],
}

TSAMERGE_INVRANK_LOG_STD = 1.1582931930736717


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


def _safe_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if int(m.sum()) < 3:
        return None
    yt, yp = y_true[m], y_pred[m]
    if float(np.std(yt)) <= 1e-12 or float(np.std(yp)) <= 1e-12:
        return None
    v = float(np.corrcoef(yt, yp)[0, 1])
    return v if math.isfinite(v) else None


def _fit_guo_temperature(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    fit_intercept: bool = False,
) -> dict[str, float]:
    """Fit Guo et al. (2017) temperature T minimizing binary cross-entropy NLL."""
    from scipy.optimize import minimize

    z = logits.astype(np.float64)
    y = labels.astype(np.float64)
    eps = 1e-12

    def _nll(z_scaled: np.ndarray) -> float:
        # Stable softplus BCE: log(1 + exp(z)) - y*z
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


def _locus_weight(allele: str, w_c: float = 0.35) -> float:
    return float(w_c) if _locus_of(allele) == "HLA-C" else 1.0


def _score_surface_only_gpu(
    model: Any,
    peptides: Sequence[str],
    mhc_input: Any,
    *,
    n_flanks: Sequence[str | None] | None = None,
    c_flanks: Sequence[str | None] | None = None,
    source_tpms: Sequence[float | None] | None = None,
    chunk_size: int = 2048,
) -> np.ndarray:
    """Fast GPU ``surface_only=True`` presentation logit scoring for one allele."""
    import torch
    from presto.data.modular import Context, Observation

    n = len(peptides)
    out = np.empty((n,), dtype=np.float32)
    with torch.inference_mode():
        for i0 in range(0, n, chunk_size):
            i1 = min(n, i0 + chunk_size)
            obs_batch: list[Observation] = []
            for j in range(i0, i1):
                sn = n_flanks[j] if n_flanks is not None else None
                sc = c_flanks[j] if c_flanks is not None else None
                se = source_tpms[j] if source_tpms is not None else None
                if se is not None and math.isfinite(float(se)) and float(se) >= 0.0:
                    ctx = Context(
                        source_n=sn,
                        source_c=sc,
                        source_expression=round(float(se), 4),
                        source_expression_unit="tpm",
                    )
                else:
                    ctx = Context(source_n=sn, source_c=sc)
                obs_batch.append(
                    Observation(
                        observation_id=f"s:{j}",
                        source="eval",
                        endpoint="elution_observation",
                        peptide=peptides[j],
                        mhc=(mhc_input,),
                        context=ctx,
                        split="validation",
                    )
                )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                fb = model.forward_batch(obs_batch, compute_receptors=False, surface_only=True)
            out[i0:i1] = fb["row_log_n_surface"].float().cpu().numpy()
    return out


def _eval_wave11_rt_im_gpu(model: Any, w11_phys_val: list[Any]) -> dict[str, Any]:
    """Evaluate canonical Wave 11 RT (unseen study + within-run) & IM validation."""
    import torch

    probes: dict[str, Any] = {}
    with torch.inference_mode():
        for ep_p, tag_p in (
            ("ms_quantity:retention_time", "rt_val_within_run_spearman"),
            ("ms_quantity:ion_mobility", "im_val_within_run_spearman"),
        ):
            by_r: dict[str, list[Any]] = {}
            by_r_unseen: dict[str, list[Any]] = {}
            for xr in w11_phys_val:
                if xr.endpoint == ep_p:
                    prov_x = xr.provenance or {}
                    rg_k = str(prov_x.get("run_group_id") or xr.source)
                    by_r.setdefault(rg_k, []).append(xr)
                    if prov_x.get("unseen_study_val"):
                        by_r_unseen.setdefault(rg_k, []).append(xr)
            run_sps: list[float] = []
            im_sq_errs: list[float] = []
            im_nc_sps: list[float] = []
            im_nc_sq_errs: list[float] = []
            for r_rows in list(by_r.values())[:24]:
                if len(r_rows) < 10:
                    continue
                r_sub = r_rows[:256]
                fb_p = model.forward_batch(r_sub, compute_receptors=False)
                pv = fb_p["primary_mu"].detach().float().cpu().numpy()
                yv = np.asarray([float(x.value or 0.0) for x in r_sub], dtype=np.float64)
                sp_r = _safe_spearman(yv, pv)
                if sp_r is not None:
                    run_sps.append(sp_r)
                if ep_p == "ms_quantity:ion_mobility":
                    im_sq_errs.extend(((pv - yv) ** 2).tolist())
                    r_nc = [
                        dc_replace(
                            x,
                            provenance={
                                k: v
                                for k, v in (x.provenance or {}).items()
                                if k != "precursor_charge"
                            },
                        )
                        for x in r_sub
                    ]
                    pv_nc = (
                        model.forward_batch(r_nc, compute_receptors=False)["primary_mu"]
                        .detach()
                        .float()
                        .cpu()
                        .numpy()
                    )
                    sp_nc = _safe_spearman(yv, pv_nc)
                    if sp_nc is not None:
                        im_nc_sps.append(sp_nc)
                    im_nc_sq_errs.extend(((pv_nc - yv) ** 2).tolist())
            if run_sps:
                probes[tag_p] = round(float(np.mean(run_sps)), 4)
            if im_sq_errs:
                probes["im_val_rmse_inv_k0"] = round(float(np.sqrt(np.mean(im_sq_errs))), 4)
            if im_nc_sps:
                probes["im_val_no_charge_spearman"] = round(float(np.mean(im_nc_sps)), 4)
            if im_nc_sq_errs:
                probes["im_val_no_charge_rmse_inv_k0"] = round(
                    float(np.sqrt(np.mean(im_nc_sq_errs))), 4
                )
            if ep_p == "ms_quantity:retention_time" and by_r_unseen:
                uns_sps: list[float] = []
                for r_rows in list(by_r_unseen.values())[:24]:
                    if len(r_rows) < 10:
                        continue
                    r_sub = r_rows[:256]
                    pv = (
                        model.forward_batch(r_sub, compute_receptors=False)["primary_mu"]
                        .detach()
                        .float()
                        .cpu()
                        .numpy()
                    )
                    yv = np.asarray([float(x.value or 0.0) for x in r_sub], dtype=np.float64)
                    sp_u = _safe_spearman(yv, pv)
                    if sp_u is not None:
                        uns_sps.append(sp_u)
                if uns_sps:
                    probes["rt_unseen_study_val_spearman"] = round(float(np.mean(uns_sps)), 4)
    return probes


@app.function(
    image=image,
    gpu=GPU,
    cpu=8,
    memory=65536,
    timeout=3600,
    volumes={"/ckpt": ckpt_vol, "/bench": bench_vol},
    retries=0,
)
def eval_wave_i_closeout_gpu(
    arm_ckpt_map: dict[str, str],
    force: bool = False,
) -> dict[str, Any]:
    """Run complete GPU closeout across all Wave I arms on a single Modal H100."""
    _setup_sys_path()
    import pyarrow.parquet as pq
    import torch

    from presto.data.corpus_loader import build_apc_contrast_pool_from_contrasts
    from presto.data.curate_tcell_context import curate_tcell_observation
    from presto.data.ectodomain import ensure_4domain_mhc, resolve_mhc
    from presto.data.hitlist_v2_loader import HitlistV2LoadPolicy, load_hitlist_v2_release
    from presto.data.modular import Context, Observation
    from presto.data.modular_sources import read_observations_parquet
    from presto.data.tcell_context_mapping import enrich_tcell_observation_context
    from presto.scripts.eval_register_accuracy import _eval_pdb_suite, _predict_registers
    from presto.scripts.run_v9_error_forensics import (
        _catalog_mhc,
        load_v8_checkpoint,
        score_v8_observations,
    )
    from presto.training.class2_core_bootstrap import load_crystal_register_observations
    from presto.training.train_v8 import evaluate_v8_apc_contrast_suite

    ckpt_vol.reload()
    bench_vol.reload()

    t_start = time.monotonic()
    gpu_name = torch.cuda.get_device_name(0)
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(
        f"[wave-i-gpu] Starting closeout on {gpu_name} ({gpu_gb:.2f} GB) for {list(arm_ckpt_map)}",
        flush=True,
    )

    # 1. Load canonical VAL suites ONCE
    val_dir = Path("/ckpt/2026-12-10_canonical-val-parquet")
    part_b_dir = Path(
        "/ckpt/2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark/inputs"
    )
    exp_stab_path = Path("/ckpt/2026-12-25_presto-v14b-uncapped/expanded_stability_val.parquet")
    w11_phys_path = Path(
        "/ckpt/2026-12-16_wave11-dia-dda-intensity/wave11_ms_physics_observations.parquet"
    )
    v15_dir = Path("/ckpt/2026-12-27_hitlist-v15-open-release")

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

    # Pre-build Part B Observation lists once (reused across all 13 arms!)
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

    # 2. Load canonical Wave 11 RT/IM validation observations
    w11_phys_val = [
        r
        for r in read_observations_parquet(w11_phys_path)
        if str(r.split or "").lower() == "validation" and len(r.peptide) >= 5
    ]
    print(f"[wave-i-gpu] Loaded Wave 11 RT/IM val rows: {len(w11_phys_val):,}", flush=True)

    # 3. Load held-out v15 chen_2020_b51_erap1_kd validation contrasts (test_accessed = False!)
    hl_val_v15 = load_hitlist_v2_release(
        v15_dir,
        policy=HitlistV2LoadPolicy(
            splits=("validation",),
            load_contrasts=True,
            load_bulk_ms=False,
            allow_test_split=False,
            verify_integrity=False,
        ),
    )
    mhc_cat = {mid: ensure_4domain_mhc(mhc_obj) for mid, mhc_obj in hl_val_v15.mhc_catalog.items()}
    mhc_ids_sorted = sorted(mhc_cat.keys())
    mhc_tuple = tuple(mhc_cat[mid] for mid in mhc_ids_sorted)
    id_to_slot = {mid: idx for idx, mid in enumerate(mhc_ids_sorted)}
    apc_val_pool = (
        build_apc_contrast_pool_from_contrasts(
            hl_val_v15.contrasts_table,
            mhc_by_id=mhc_cat,
            mhc_tuple=mhc_tuple,
            id_to_slot=id_to_slot,
            split="validation",
            max_rows=None,
            split_policy="hitlist_native",
            flank_hydrator=hl_val_v15.flank_hydrator,
            allow_test_split=False,
        )
        if hl_val_v15.contrasts_table is not None
        else None
    )
    apc_val_rows = list(apc_val_pool) if apc_val_pool is not None else []
    print(
        f"[wave-i-gpu] Loaded held-out v15 APC contrast val rows: {len(apc_val_rows):,}", flush=True
    )

    # 4. Load PDB 151 + VAL 244 register evaluation rows
    pdb_rows = [
        r
        for r in load_crystal_register_observations(
            Path("/eval_assets/crystal-registers-v41.jsonl.gz")
        )
        if len(r.peptide) > 9 and r.mhc
    ]
    val_cores_meta = json.loads(
        Path("/eval_assets/val_teacher_cores_244.json").read_text(encoding="utf-8")
    )
    aff_by_id = {r.observation_id: r for r in aff_val}
    val_reg_items: list[tuple[Observation, str, int]] = []
    for it in val_cores_meta:
        obs = aff_by_id.get(str(it["obs_id"]))
        if obs is not None:
            val_reg_items.append((obs, str(it["allele"]), int(it["teacher_offset"])))
    print(
        f"[wave-i-gpu] Loaded register eval: PDB={len(pdb_rows)}, VAL={len(val_reg_items)}",
        flush=True,
    )

    # 5. Load ref_10k_human_8_12mers.parquet + resolve all Class I calibration alleles
    ref10k_tbl = pq.read_table("/bench/nut_blind_v1/ref_10k_human_8_12mers.parquet")
    ref10k_peps = [str(p) for p in ref10k_tbl["peptide"].to_pylist()]
    cal_alleles_set: set[str] = set(part_b["class_I_alleles"])
    for als in CELL_LINE_ALLELES.values():
        cal_alleles_set.update(als)
    cal_alleles = sorted(cal_alleles_set)
    cal_mhc_map: dict[str, Any] = {}
    for al in cal_alleles:
        if al in allele_cat.get("I", {}):
            cal_mhc_map[al] = _catalog_mhc(allele_cat, "I", al)
        else:
            resolved = resolve_mhc(al)
            if resolved is not None:
                cal_mhc_map[al] = ensure_4domain_mhc(resolved)
    print(
        f"[wave-i-gpu] Loaded ref_10k ({len(ref10k_peps):,} peps) "
        f"x {len(cal_mhc_map)} Class I alleles",
        flush=True,
    )

    out_root = Path("/ckpt/wave_i_closeout")
    out_root.mkdir(parents=True, exist_ok=True)
    summary_path = out_root / "wave_i_gpu_eval_all13.json"
    all_results: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if (summary_path.exists() and not force)
        else {
            "observed_gpu": f"{gpu_name} ({gpu_gb:.2f} GB)",
            "requested_gpu": GPU,
            "test_accessed": False,
            "n_apc_contrast_val": len(apc_val_rows),
            "n_w11_phys_val": len(w11_phys_val),
            "n_ref10k_peps": len(ref10k_peps),
            "cal_alleles": sorted(cal_mhc_map.keys()),
            "arms": {},
        }
    )

    for arm, rel_ckpt in arm_ckpt_map.items():
        ckpt_path = Path("/ckpt") / rel_ckpt.lstrip("/")
        if not ckpt_path.is_file():
            print(f"[wave-i-gpu] SKIP {arm}: missing {ckpt_path}", flush=True)
            continue
        arm_dir = out_root / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        npz_path = arm_dir / "val_predictions.npz"
        cal_npz_path = arm_dir / "ref10k_calibration.npz"
        if (
            not force
            and arm in all_results.get("arms", {})
            and npz_path.is_file()
            and cal_npz_path.is_file()
        ):
            print(f"[wave-i-gpu] Reusing cached GPU eval for {arm}", flush=True)
            continue

        t0 = time.monotonic()
        model, meta = load_v8_checkpoint(ckpt_path, use_ema=True)
        model = model.to("cuda").eval()
        print(
            f"[wave-i-gpu] {arm}: step={meta['step']} params={meta['params'] / 1e6:.2f}M "
            f"loaded in {time.monotonic() - t0:.1f}s",
            flush=True,
        )

        # A. Dump canonical val_predictions.npz (exact Wave E / G schema)
        arrays: dict[str, np.ndarray] = {"meta_json": np.array(json.dumps(meta))}
        s_aff = score_v8_observations(model, aff_val, chunk_size=512)
        arrays["aff_phys"] = s_aff["prim"]
        arrays["aff_q0_kd"] = -s_aff["neg_kd"]

        s_hl = score_v8_observations(model, hl_val, chunk_size=512)
        arrays["hl_phys"] = s_hl["prim"]
        arrays["hl_neg_kd"] = s_hl["neg_kd"]

        s_exp = score_v8_observations(model, exp_stab_val, chunk_size=512)
        arrays["exp_stab_phys"] = s_exp["prim"]
        arrays["exp_stab_neg_kd"] = s_exp["neg_kd"]

        s_tc = score_v8_observations(model, tc_val, chunk_size=512)
        arrays["tcell_scores"] = np.stack([s_tc["mm"], s_tc["prim"]], axis=1)
        arrays["tcell_pres"] = s_tc["pres"]

        # Collect Part B 1:99 Class I logits + labels + locus for Guo T calibration
        guo_logits: list[np.ndarray] = []
        guo_labels: list[np.ndarray] = []
        guo_loci: list[str] = []
        for cls_k in ("I", "II"):
            sp = score_v8_observations(model, part_b_pos_obs[cls_k], chunk_size=512)
            arrays[f"pos_{cls_k}"] = np.stack(
                [sp["ms"], sp["pres"], sp["phys"], sp["neg_kd"]], axis=1
            )
            if cls_k == "I":
                guo_logits.append(sp["pres"])
                guo_labels.append(np.ones(len(sp["pres"]), dtype=np.float32))
                guo_loci.extend(_locus_of(al) for al in part_b_pos_alleles["I"])
            for al, dec_obs in part_b_dec999_obs[cls_k].items():
                n99 = part_b_n_dec99[cls_k][al]
                sd = score_v8_observations(model, dec_obs, chunk_size=1024)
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
                    guo_loci.extend([_locus_of(al)] * n99)

        save_fn: Any = np.savez_compressed
        save_fn(npz_path, **arrays)

        # B. Full held-out v15 chen_2020_b51_erap1_kd contrast eval (19,281 pairs!)
        apc_res = evaluate_v8_apc_contrast_suite(model, apc_val_rows, max_rows=0, batch_size=512)

        # C. Canonical Wave 11 RT / IM physics validation
        w11_res = _eval_wave11_rt_im_gpu(model, w11_phys_val)

        # D. PDB 151 + VAL 244 binding-register accuracy
        pdb_res = _eval_pdb_suite(model, pdb_rows)
        v_regs = _predict_registers(model, [x[0] for x in val_reg_items])
        ex = w1 = n_reg = 0
        nent_s = p1_s = 0.0
        by_loc_reg: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for (_, al, t_of), reg in zip(val_reg_items, v_regs, strict=True):
            if reg is None:
                continue
            ok = int(reg["core_start"] == t_of and reg["core_len"] == 9)
            ex += ok
            w1 += int(abs(reg["core_start"] - t_of) <= 1)
            n_reg += 1
            nent_s += float(reg.get("register_norm_entropy") or 0.0)
            p1_s += float(reg.get("core_prob") or 0.0)
            loc = "DRB345" if any(x in al for x in ("DRB3", "DRB4", "DRB5")) else "DRB1"
            by_loc_reg[loc][0] += ok
            by_loc_reg[loc][1] += 1
        reg_res = {
            "pdb151_train_fit_diagnostic": {
                **pdb_res,
                "split_warning": (
                    "151/151 crystal records in crystal-registers-v41.jsonl.gz are labeled "
                    "split='train' and supervised by --use-crystal-registers; training-fit "
                    "diagnostic ONLY, not held-out structural generalization."
                ),
            },
            "val244_teacher_agreement": {
                "note": (
                    "Held-out validation peptides compared against NetMHCIIpan 4.3 teacher "
                    "cores (not experimental crystal structures)."
                ),
                "n": n_reg,
                "agree_exact": round(ex / max(1, n_reg), 4),
                "within_1": round(w1 / max(1, n_reg), 4),
                "mean_norm_entropy": round(nent_s / max(1, n_reg), 4),
                "mean_top1_p": round(p1_s / max(1, n_reg), 4),
                "by_locus": {
                    k: round(v[0] / max(1, v[1]), 4) for k, v in sorted(by_loc_reg.items())
                },
            },
        }

        # E. Unlabeled ref_10k std(pres_logit), Guo T, per-locus calibration & %Rank tables
        all_guo_z = np.concatenate(guo_logits).astype(np.float64)
        all_guo_y = np.concatenate(guo_labels).astype(np.float64)
        guo_fixed = _fit_guo_temperature(all_guo_z, all_guo_y, fit_intercept=False)
        guo_free = _fit_guo_temperature(all_guo_z, all_guo_y, fit_intercept=True)
        guo_by_locus: dict[str, Any] = {}
        loci_arr = np.asarray(guo_loci)
        for loc in ("HLA-A", "HLA-B", "HLA-C"):
            lm = loci_arr == loc
            if int(lm.sum()) >= 50 and float(all_guo_y[lm].sum()) >= 5:
                guo_by_locus[loc] = {
                    "n": int(lm.sum()),
                    "n_pos": int(all_guo_y[lm].sum()),
                    "fixed_b0": _fit_guo_temperature(
                        all_guo_z[lm], all_guo_y[lm], fit_intercept=False
                    ),
                    "free_b": _fit_guo_temperature(
                        all_guo_z[lm], all_guo_y[lm], fit_intercept=True
                    ),
                }

        ref_sorted_arrays: dict[str, np.ndarray] = {}
        ref_allele_stats: dict[str, dict[str, float]] = {}
        ref_by_locus_vals: dict[str, list[np.ndarray]] = defaultdict(list)
        all_ref_vals: list[np.ndarray] = []
        for al, mhc_in in cal_mhc_map.items():
            sc = _score_surface_only_gpu(model, ref10k_peps, mhc_in, chunk_size=2048)
            sc_sorted = np.sort(sc)
            ref_sorted_arrays[f"sorted__{al}"] = sc_sorted
            ref_allele_stats[al] = {
                "mean": round(float(np.mean(sc)), 4),
                "std": round(float(np.std(sc)), 4),
                "p50": round(float(np.percentile(sc, 50)), 4),
                "p98": round(float(np.percentile(sc, 98)), 4),
                "p99": round(float(np.percentile(sc, 99)), 4),
                "p99_5": round(float(np.percentile(sc, 99.5)), 4),
            }
            ref_by_locus_vals[_locus_of(al)].append(sc)
            all_ref_vals.append(sc)
        save_fn(cal_npz_path, **ref_sorted_arrays)

        pooled_ref = np.concatenate(all_ref_vals)
        pooled_std = float(np.std(pooled_ref))
        locus_ref_stats = {
            loc: {
                "n_alleles": len(vs),
                "mean": round(float(np.mean(np.concatenate(vs))), 4),
                "std": round(float(np.std(np.concatenate(vs))), 4),
                "p98": round(float(np.percentile(np.concatenate(vs), 98)), 4),
                "p99": round(float(np.percentile(np.concatenate(vs), 99)), 4),
            }
            for loc, vs in sorted(ref_by_locus_vals.items())
        }
        cal_res = {
            "unlabeled_pooled_mean": round(float(np.mean(pooled_ref)), 4),
            "unlabeled_pooled_std": round(pooled_std, 4),
            "tsamerge_unlabeled_gamma": round(TSAMERGE_INVRANK_LOG_STD / max(1e-6, pooled_std), 4),
            "ref_mhcflurry_std": 1.34,
            "ref_bigmhc_std": 2.50,
            "unlabeled_by_locus": locus_ref_stats,
            "guo_val_part_b_I_fixed_b0": guo_fixed,
            "guo_val_part_b_I_free_b": guo_free,
            "guo_val_part_b_I_by_locus": guo_by_locus,
            "per_allele_ref10k": ref_allele_stats,
        }

        elapsed = time.monotonic() - t0
        all_results["arms"][arm] = {
            "ckpt_rel_path": rel_ckpt,
            "meta": meta,
            "elapsed_sec": round(elapsed, 1),
            "apc_contrast_val": apc_res,
            "wave11_rt_im_val": w11_res,
            "register_accuracy": reg_res,
            "calibration": cal_res,
        }
        summary_path.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
        ckpt_vol.commit()
        im_sp = w11_res.get("im_val_within_run_spearman")
        im_rmse_v = w11_res.get("im_val_rmse_inv_k0")
        val_reg_acc = reg_res["val244_teacher_agreement"]["agree_exact"]
        print(
            f"[wave-i-gpu] DONE {arm} in {elapsed:.1f}s | "
            f"chen_b51 rho={apc_res.get('spearman')} p2_auc={apc_res.get('p2_pro_vs_ala_auroc')} "
            f"p2_gap={apc_res.get('p2_ala_minus_pro_pred_gap')} | "
            f"RTu={w11_res.get('rt_unseen_study_val_spearman')} "
            f"IM={im_sp} (RMSE={im_rmse_v}) | "
            f"PDB_trainfit={pdb_res['orig']['top1_exact']:.1%} VAL_teacher={val_reg_acc:.1%} | "
            f"std(logit)={pooled_std:.3f} Guo_T={guo_fixed['T']:.3f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    all_results["total_elapsed_sec"] = round(time.monotonic() - t_start, 1)
    summary_path.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
    ckpt_vol.commit()
    return all_results


def _binary_ranking_metrics(
    y_true: np.ndarray,
    score: np.ndarray,
    ks: tuple[int, ...] = (20, 50, 100, 200, 500),
) -> dict[str, float | None]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    m = np.isfinite(score) & np.isfinite(y_true)
    yt = (y_true[m] > 0).astype(np.int32)
    sc = score[m].astype(np.float64)
    n_pos = int(yt.sum())
    if n_pos == 0 or n_pos == len(yt):
        return {"n": int(len(yt)), "n_pos": n_pos, "auroc": None, "auprc": None}
    order = np.argsort(-sc, kind="mergesort")
    yt_ord = yt[order]
    res: dict[str, float | None] = {
        "n": int(len(yt)),
        "n_pos": n_pos,
        "auroc": round(float(roc_auc_score(yt, sc)), 4),
        "auprc": round(float(average_precision_score(yt, sc)), 4),
    }
    for k in ks:
        kk = min(k, len(yt_ord))
        hits = int(yt_ord[:kk].sum())
        res[f"p@{k}"] = round(100.0 * hits / max(1, kk), 2)
        res[f"rec@{k}"] = round(100.0 * hits / max(1, n_pos), 2)
    return res


def _pct_rank_from_sorted(scores: np.ndarray, ref_sorted: np.ndarray) -> np.ndarray:
    """Exact empirical %Rank in (0, 100]: fraction of reference peptides scoring >= score."""
    idx = np.searchsorted(ref_sorted, scores, side="left")
    n_ref = float(len(ref_sorted))
    return np.clip(100.0 * (n_ref - idx + 0.5) / (n_ref + 1.0), 0.005, 100.0)


@app.function(
    image=image,
    gpu=GPU,
    cpu=8,
    memory=65536,
    timeout=3600,
    volumes={"/ckpt": ckpt_vol, "/bench": bench_vol},
    retries=0,
)
def eval_wave_i_external_blind_gpu(
    arm_ckpt_map: dict[str, str],
    include_nut_blind: bool = False,
) -> dict[str, Any]:
    """Zero-leakage external evaluation (public COLO829/HCC1395 dev; opt-in sealed UNC NUT)."""
    _setup_sys_path()
    import pandas as pd
    import pyarrow.compute as _pc_mod
    import pyarrow.parquet as pq
    import torch

    pc: Any = _pc_mod

    from presto.data.ectodomain import ensure_4domain_mhc, resolve_mhc
    from presto.scripts.run_v9_error_forensics import load_v8_checkpoint

    ckpt_vol.reload()
    bench_vol.reload()

    t_start = time.monotonic()
    gpu_name = torch.cuda.get_device_name(0)
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(
        f"[wave-i-ext] External blind eval on {gpu_name} ({gpu_gb:.2f} GB) "
        f"for {list(arm_ckpt_map)}",
        flush=True,
    )

    # 1. Build v15 training positive peptide set (I/L-exact & exact) for zero-leakage stratification
    v15_dir = Path("/ckpt/2026-12-27_hitlist-v15-open-release")
    s_tbl = pq.read_table(v15_dir / "samples.parquet", columns=["sample_id", "split"])
    train_sids = s_tbl.filter(pc.equal(s_tbl["split"], "train"))["sample_id"]
    ms_tbl = pq.read_table(
        v15_dir / "mhc_ms_peptides.parquet", columns=["sample_id", "peptide", "detected"]
    )
    ms_tr = ms_tbl.filter(
        pc.and_(
            pc.is_in(ms_tbl["sample_id"], value_set=train_sids),
            pc.fill_null(ms_tbl["detected"], True),
        )
    )
    v15_train_peps: set[str] = set(str(p).upper() for p in ms_tr["peptide"].to_pylist() if p)
    print(
        f"[wave-i-ext] Loaded v15 train MS positive set: {len(v15_train_peps):,} unique peptides",
        flush=True,
    )

    # 2. Load calibration metadata from Phase 1 closeout
    out_root = Path("/ckpt/wave_i_closeout")
    closeout_json = json.loads(
        (out_root / "wave_i_gpu_eval_all13.json").read_text(encoding="utf-8")
    )

    # 3. Resolve all 23 patient alleles
    mhc_by_allele: dict[str, Any] = {}
    for als in CELL_LINE_ALLELES.values():
        for al in als:
            if al not in mhc_by_allele:
                res = resolve_mhc(al)
                assert res is not None, f"Failed to resolve {al}"
                mhc_by_allele[al] = ensure_4domain_mhc(res)

    # 4. Load external cohorts into memory once
    cohorts: dict[str, dict[str, Any]] = {}

    # 4a. COLO829 & HCC1395 non-CTA 300-gene panels
    for cell in ("COLO829", "HCC1395"):
        base = pd.read_parquet(f"/bench/noncta_300g/{cell}_noncta_300g_base.parquet")
        cap = pd.read_parquet(f"/bench/noncta_300g/{cell}_noncta_caphla.parquet")
        mp = pd.read_parquet(f"/bench/noncta_300g/{cell}_noncta_mhcprime.parquet")
        df = base.merge(cap, on="peptide", how="left").merge(mp, on="peptide", how="left")
        cohorts[f"{cell}_noncta_300g"] = {
            "cell": cell,
            "panel": "noncta_300g",
            "alleles": CELL_LINE_ALLELES[cell],
            "df": df,
            "targets": [("is_ms_hit", None)],
        }

    # 4b. Unpublished UNC NUT Carcinoma (STRICTLY SEALED unless include_nut_blind=True!)
    nut_cells = [
        ("TC-797", "TC_797"),
        ("10-15", "10_15"),
        ("14169", "14169"),
        ("PER403", "PER403"),
    ]
    prm_all: pd.DataFrame | None = None
    if include_nut_blind:
        for cell, stem in nut_cells:
            cap = pd.read_parquet(f"/bench/nut_blind_v1/{stem}_caphla.parquet")
            mp = pd.read_parquet(f"/bench/nut_blind_v1/{stem}_mhcprime.parquet")
            for panel_k, suffix in (("nut_cta", "cta_tierB_base"), ("nut_300g", "300g_tierB_base")):
                base = pd.read_parquet(f"/bench/nut_blind_v1/{stem}_{suffix}.parquet")
                df = base.merge(cap, on="peptide", how="left").merge(mp, on="peptide", how="left")
                cohorts[f"{cell}_{panel_k}"] = {
                    "cell": cell,
                    "panel": panel_k,
                    "alleles": CELL_LINE_ALLELES[cell],
                    "df": df,
                    "targets": [
                        ("is_ms_msb", "msb_int"),
                        ("is_ms_bgs", "bgs_int"),
                        ("is_ms_both", None),
                    ],
                }

        # 4c. Targeted PRM (40 rows across 4 NUT cell lines, with copy_number_per_cell)
        prm_dfs: list[pd.DataFrame] = []
        for cell, stem in nut_cells:
            p_df = pd.read_parquet(f"/bench/nut_blind_v1/{stem}_prm_base.parquet")
            cap = pd.read_parquet(f"/bench/nut_blind_v1/{stem}_caphla.parquet")
            mp = pd.read_parquet(f"/bench/nut_blind_v1/{stem}_mhcprime.parquet")
            p_df = p_df.merge(cap, on="peptide", how="left").merge(mp, on="peptide", how="left")
            p_df["cell_key"] = cell
            prm_dfs.append(p_df)
        prm_all = pd.concat(prm_dfs, ignore_index=True)
    else:
        print(
            "[wave-i-ext] UNC NUT blind confirmation cohorts remain SEALED "
            "(pass --include-nut-blind only for final Hero confirmation).",
            flush=True,
        )

    # Helper: compute baseline Topiary Preset 1 / 1c / 3 scores on any cohort dataframe
    def _eval_baselines_on_df(
        df: pd.DataFrame, targets: list[tuple[str, str | None]]
    ) -> dict[str, Any]:
        eps = 1e-4
        mf_p = np.clip(df["mf_flank_pres"].to_numpy(dtype=np.float64), eps, 1.0 - eps)
        mf_odds = mf_p / (1.0 - mf_p)
        mf_pct = np.clip(df["mf_flank_pres_pct"].to_numpy(dtype=np.float64), 0.005, 100.0)
        mf_inv_r = 1.0 / (mf_pct + 0.01)
        mf_temp_odds = np.power(mf_odds, 0.7196)
        mf_geo = np.sqrt(mf_inv_r * mf_temp_odds)
        mf_al = df["mf_flank_best_allele"].astype(str).tolist()
        mf_loc = np.asarray([_locus_weight(a) for a in mf_al], dtype=np.float64)

        gene_tpm = np.clip(
            np.nan_to_num(df["gene_tpm"].to_numpy(dtype=np.float64), nan=0.0), 0.0, None
        )
        psyn = np.clip(
            np.nan_to_num(df["protein_synthesis_a10"].to_numpy(dtype=np.float64), nan=0.0),
            0.0,
            None,
        )
        log_tpm = np.log2(1.0 + gene_tpm)
        log_psyn = np.log2(1.0 + psyn)

        # CapHLA & MHCprime
        cap_p = np.clip(
            np.nan_to_num(df["caphla_el"].to_numpy(dtype=np.float64), nan=0.01), eps, 1.0 - eps
        )
        cap_odds = cap_p / (1.0 - cap_p)
        cap_al = df["caphla_el_best_allele"].fillna("HLA-A*02:01").astype(str).tolist()
        cap_loc = np.asarray([_locus_weight(a) for a in cap_al], dtype=np.float64)

        mp_pct = np.clip(
            np.nan_to_num(df["mhcprime_pct"].to_numpy(dtype=np.float64), nan=50.0), 0.005, 100.0
        )
        mp_inv_r = 1.0 / (mp_pct + 0.01)
        mp_al = df["mhcprime_best_allele"].fillna("HLA-A*02:01").astype(str).tolist()
        mp_loc = np.asarray([_locus_weight(a) for a in mp_al], dtype=np.float64)

        ens3_zero = np.cbrt(
            np.maximum(mf_geo * mf_loc, 1e-12)
            * np.maximum(cap_odds * cap_loc, 1e-12)
            * np.maximum(mp_inv_r * mp_loc, 1e-12)
        )

        score_map = {
            "mhcflurry_zero_rna": mf_p,
            "mhcflurry_locus_zero_rna": mf_geo * mf_loc,
            "caphla_zero_rna": cap_p,
            "mhcprime_zero_rna": mp_inv_r,
            "topiary_preset_1": mf_odds * log_tpm * mf_loc,
            "topiary_preset_1c": mf_geo * log_psyn * mf_loc,
            "topiary_preset_3": ens3_zero * log_psyn,
        }
        peps_u = [str(p).upper() for p in df["peptide"].tolist()]
        unseen_mask = np.asarray([p not in v15_train_peps for p in peps_u], dtype=bool)
        out_b: dict[str, Any] = {
            "n_total": len(peps_u),
            "n_unseen_in_v15": int(unseen_mask.sum()),
            "frac_unseen_in_v15": round(float(unseen_mask.mean()), 4),
            "targets": {},
        }
        for tgt_col, int_col in targets:
            yt = np.nan_to_num(df[tgt_col].to_numpy(dtype=np.float64), nan=0.0)
            t_dict: dict[str, Any] = {"all": {}, "unseen_in_v15": {}}
            for mname, sc in score_map.items():
                t_dict["all"][mname] = _binary_ranking_metrics(yt, sc)
                t_dict["unseen_in_v15"][mname] = _binary_ranking_metrics(
                    yt[unseen_mask], sc[unseen_mask]
                )
                if int_col is not None and int_col in df.columns:
                    iv = df[int_col].to_numpy(dtype=np.float64)
                    pm = (yt > 0) & np.isfinite(iv) & (iv > 0)
                    if int(pm.sum()) >= 5:
                        sp_i = _safe_spearman(np.log10(iv[pm]), sc[pm])
                        t_dict["all"][mname]["intensity_spearman"] = (
                            round(sp_i, 4) if sp_i is not None else None
                        )
            out_b["targets"][tgt_col] = t_dict
        return out_b

    ext_out: dict[str, Any] = {
        "observed_gpu": f"{gpu_name} ({gpu_gb:.2f} GB)",
        "requested_gpu": GPU,
        "test_accessed": False,
        "include_nut_blind": bool(include_nut_blind),
        "baselines": {
            ck: _eval_baselines_on_df(c["df"], c["targets"]) for ck, c in cohorts.items()
        },
        "prm_baselines": {},
        "arms": {},
    }

    # Baselines on Targeted PRM (40 rows)
    def _eval_prm_scores(scores: np.ndarray, df_p: pd.DataFrame) -> dict[str, float | None]:
        cn = np.nan_to_num(df_p["copy_number_per_cell"].to_numpy(dtype=np.float64), nan=0.0)
        det = (cn > 0).astype(np.float64)
        res = _binary_ranking_metrics(det, scores, ks=(5, 10, 15, 20))
        sp_all = _safe_spearman(cn, scores)
        pr_log = _safe_pearson(np.log1p(cn), np.log1p(np.maximum(scores, 0.0)))
        pos_m = cn > 0
        sp_pos = _safe_spearman(cn[pos_m], scores[pos_m]) if int(pos_m.sum()) >= 5 else None
        res["copy_num_spearman_all40"] = round(sp_all, 4) if sp_all is not None else None
        res["copy_num_log1p_pearson_all40"] = round(pr_log, 4) if pr_log is not None else None
        res["copy_num_spearman_detected13"] = round(sp_pos, 4) if sp_pos is not None else None
        return res

    # Compute baseline PRM scores (only when include_nut_blind=True)
    eps = 1e-4
    if prm_all is not None:
        _mf_p = np.clip(prm_all["mf_flank_pres"].to_numpy(dtype=np.float64), eps, 1.0 - eps)
        _mf_o = _mf_p / (1.0 - _mf_p)
        _mf_ir = 1.0 / (
            np.clip(prm_all["mf_flank_pres_pct"].to_numpy(dtype=np.float64), 0.005, 100.0) + 0.01
        )
        _mf_geo = np.sqrt(_mf_ir * np.power(_mf_o, 0.7196))
        _mf_loc = np.asarray(
            [_locus_weight(a) for a in prm_all["mf_flank_best_allele"].astype(str)],
            dtype=np.float64,
        )
        _gtpm = np.log2(
            1.0
            + np.clip(
                np.nan_to_num(prm_all["gene_tpm"].to_numpy(dtype=np.float64), nan=0.0), 0.0, None
            )
        )
        _psyn = np.log2(
            1.0
            + np.clip(
                np.nan_to_num(prm_all["protein_synthesis_a10"].to_numpy(dtype=np.float64), nan=0.0),
                0.0,
                None,
            )
        )
        _cap_p = np.clip(
            np.nan_to_num(prm_all["caphla_el"].to_numpy(dtype=np.float64), nan=0.01),
            eps,
            1.0 - eps,
        )
        _cap_o = _cap_p / (1.0 - _cap_p)
        _cap_loc = np.asarray(
            [
                _locus_weight(a)
                for a in prm_all["caphla_el_best_allele"].fillna("HLA-A*02:01").astype(str)
            ],
            dtype=np.float64,
        )
        _mp_ir = 1.0 / (
            np.clip(
                np.nan_to_num(prm_all["mhcprime_pct"].to_numpy(dtype=np.float64), nan=50.0),
                0.005,
                100.0,
            )
            + 0.01
        )
        _mp_loc = np.asarray(
            [
                _locus_weight(a)
                for a in prm_all["mhcprime_best_allele"].fillna("HLA-A*02:01").astype(str)
            ],
            dtype=np.float64,
        )
        _ens3 = np.cbrt(
            np.maximum(_mf_geo * _mf_loc, 1e-12)
            * np.maximum(_cap_o * _cap_loc, 1e-12)
            * np.maximum(_mp_ir * _mp_loc, 1e-12)
        )
        ext_out["prm_baselines"] = {
            "mhcflurry_zero_rna": _eval_prm_scores(_mf_p, prm_all),
            "topiary_preset_1": _eval_prm_scores(_mf_o * _gtpm * _mf_loc, prm_all),
            "topiary_preset_1c": _eval_prm_scores(_mf_geo * _psyn * _mf_loc, prm_all),
            "topiary_preset_3": _eval_prm_scores(_ens3 * _psyn, prm_all),
        }

    # 5. Evaluate each selected Presto Wave I arm on all cohorts + PRM
    for arm, rel_ckpt in arm_ckpt_map.items():
        ckpt_path = Path("/ckpt") / rel_ckpt.lstrip("/")
        cal_npz_path = out_root / arm / "ref10k_calibration.npz"
        if not ckpt_path.is_file() or not cal_npz_path.is_file():
            print(f"[wave-i-ext] SKIP {arm}: missing ckpt or calibration npz", flush=True)
            continue

        t0 = time.monotonic()
        model, meta = load_v8_checkpoint(ckpt_path, use_ema=True)
        model = model.to("cuda").eval()
        cal_npz = np.load(cal_npz_path)
        cal_info = closeout_json["arms"][arm]["calibration"]
        t_guo = float(cal_info["guo_val_part_b_I_fixed_b0"]["T"])
        gamma_unlab = float(cal_info["tsamerge_unlabeled_gamma"])
        uses_expr = bool(getattr(model.config, "use_source_expression", False))

        arm_res: dict[str, Any] = {
            "meta": meta,
            "t_guo": t_guo,
            "gamma_unlabeled": gamma_unlab,
            "use_source_expression": uses_expr,
            "cohorts": {},
            "prm": {},
        }

        def _aggregate_presto_scores(
            df: pd.DataFrame,
            alleles: list[str],
            *,
            use_tpm_input: bool = False,
            _model: Any = model,
            _cal_npz: Any = cal_npz,
            _t_guo: float = t_guo,
            _gamma_unlab: float = gamma_unlab,
        ) -> dict[str, np.ndarray]:
            peps = [str(p) for p in df["peptide"].tolist()]
            nfl = [str(x) if pd.notna(x) and str(x) else None for x in df["n_flank"].tolist()]
            cfl = [str(x) if pd.notna(x) and str(x) else None for x in df["c_flank"].tolist()]
            tpms = (
                [float(x) if pd.notna(x) else 0.0 for x in df["peptide_tpm"].tolist()]
                if use_tpm_input
                else None
            )
            n = len(peps)
            n_al = len(alleles)
            logits_mat = np.empty((n, n_al), dtype=np.float64)
            pct_mat = np.empty((n, n_al), dtype=np.float64)
            loc_w = np.asarray([_locus_weight(a) for a in alleles], dtype=np.float64)

            for a_i, al in enumerate(alleles):
                z = _score_surface_only_gpu(
                    _model, peps, mhc_by_allele[al], n_flanks=nfl, c_flanks=cfl, source_tpms=tpms
                ).astype(np.float64)
                logits_mat[:, a_i] = z
                pct_mat[:, a_i] = _pct_rank_from_sorted(
                    z, _cal_npz[f"sorted__{al}"].astype(np.float64)
                )

            # Per-allele calibrated scores
            odds_raw = np.exp(np.clip(logits_mat, -30.0, 30.0))
            odds_guo = np.exp(np.clip(logits_mat / max(1e-4, _t_guo), -30.0, 30.0))
            odds_temp = np.exp(np.clip(logits_mat * _gamma_unlab, -30.0, 30.0))
            inv_rank = 1.0 / (pct_mat + 0.01)
            geo_cal = np.sqrt(inv_rank * odds_temp)

            best_idx = np.argmax(logits_mat, axis=1)
            best_logit = logits_mat[np.arange(n), best_idx]
            best_prob = 1.0 / (1.0 + np.exp(-np.clip(best_logit, -30.0, 30.0)))
            best_inv_rank = np.max(inv_rank, axis=1)
            sum_odds_guo_loc = np.sum(odds_guo * loc_w[None, :], axis=1)
            sum_inv_rank_loc = np.sum(inv_rank * loc_w[None, :], axis=1)
            max_geo_loc = np.max(geo_cal * loc_w[None, :], axis=1)
            sum_geo_loc = np.sum(geo_cal * loc_w[None, :], axis=1)

            gene_tpm = np.clip(
                np.nan_to_num(df["gene_tpm"].to_numpy(dtype=np.float64), nan=0.0), 0.0, None
            )
            psyn = np.clip(
                np.nan_to_num(df["protein_synthesis_a10"].to_numpy(dtype=np.float64), nan=0.0),
                0.0,
                None,
            )
            log_tpm = np.log2(1.0 + gene_tpm)
            log_psyn = np.log2(1.0 + psyn)

            # Preset 3 + Presto 4-way ensemble
            mf_p = np.clip(df["mf_flank_pres"].to_numpy(dtype=np.float64), eps, 1.0 - eps)
            mf_geo = np.sqrt(
                (
                    1.0
                    / (
                        np.clip(df["mf_flank_pres_pct"].to_numpy(dtype=np.float64), 0.005, 100.0)
                        + 0.01
                    )
                )
                * np.power(mf_p / (1.0 - mf_p), 0.7196)
            )
            mf_loc = np.asarray(
                [_locus_weight(a) for a in df["mf_flank_best_allele"].astype(str)], dtype=np.float64
            )
            cap_p = np.clip(
                np.nan_to_num(df["caphla_el"].to_numpy(dtype=np.float64), nan=0.01), eps, 1.0 - eps
            )
            cap_o = cap_p / (1.0 - cap_p)
            cap_loc = np.asarray(
                [
                    _locus_weight(a)
                    for a in df["caphla_el_best_allele"].fillna("HLA-A*02:01").astype(str)
                ],
                dtype=np.float64,
            )
            mp_ir = 1.0 / (
                np.clip(
                    np.nan_to_num(df["mhcprime_pct"].to_numpy(dtype=np.float64), nan=50.0),
                    0.005,
                    100.0,
                )
                + 0.01
            )
            mp_loc = np.asarray(
                [
                    _locus_weight(a)
                    for a in df["mhcprime_best_allele"].fillna("HLA-A*02:01").astype(str)
                ],
                dtype=np.float64,
            )
            ens4 = np.power(
                np.maximum(max_geo_loc, 1e-12)
                * np.maximum(mf_geo * mf_loc, 1e-12)
                * np.maximum(cap_o * cap_loc, 1e-12)
                * np.maximum(mp_ir * mp_loc, 1e-12),
                0.25,
            )
            ens2_mf_presto = np.sqrt(
                np.maximum(max_geo_loc, 1e-12) * np.maximum(mf_geo * mf_loc, 1e-12)
            )

            return {
                "presto_raw_prob_zero_rna": best_prob,
                "presto_inv_rank_zero_rna": best_inv_rank,
                "presto_inv_rank_locus_zero_rna": sum_inv_rank_loc,
                "presto_guo_odds_locus_zero_rna": sum_odds_guo_loc,
                "presto_geo_cal_locus_zero_rna": max_geo_loc,
                "presto_preset_1_tpm": np.max(odds_raw * loc_w[None, :], axis=1) * log_tpm,
                "presto_preset_1c_guo": sum_odds_guo_loc * log_psyn,
                "presto_preset_1c_inv_rank": sum_inv_rank_loc * log_psyn,
                "presto_preset_1c_geomean_max": max_geo_loc * log_psyn,
                "presto_preset_1c_geomean_sum": sum_geo_loc * log_psyn,
                "presto_plus_mhcflurry_1c": ens2_mf_presto * log_psyn,
                "presto_plus_preset_3_ens4": ens4 * log_psyn,
            }

        for ck, cinfo in cohorts.items():
            df = cinfo["df"]
            sc_map = _aggregate_presto_scores(df, cinfo["alleles"], use_tpm_input=False)
            if uses_expr:
                sc_expr = _aggregate_presto_scores(df, cinfo["alleles"], use_tpm_input=True)
                sc_map["presto_native_expr_raw_prob"] = sc_expr["presto_raw_prob_zero_rna"]
                sc_map["presto_native_expr_geo_locus"] = sc_expr["presto_geo_cal_locus_zero_rna"]

            peps_u = [str(p).upper() for p in df["peptide"].tolist()]
            unseen_mask = np.asarray([p not in v15_train_peps for p in peps_u], dtype=bool)
            c_out: dict[str, Any] = {}
            for tgt_col, int_col in cinfo["targets"]:
                yt = np.nan_to_num(df[tgt_col].to_numpy(dtype=np.float64), nan=0.0)
                t_dict: dict[str, Any] = {"all": {}, "unseen_in_v15": {}}
                for mname, sc in sc_map.items():
                    t_dict["all"][mname] = _binary_ranking_metrics(yt, sc)
                    t_dict["unseen_in_v15"][mname] = _binary_ranking_metrics(
                        yt[unseen_mask], sc[unseen_mask]
                    )
                    if int_col is not None and int_col in df.columns:
                        iv = df[int_col].to_numpy(dtype=np.float64)
                        pm = (yt > 0) & np.isfinite(iv) & (iv > 0)
                        if int(pm.sum()) >= 5:
                            sp_i = _safe_spearman(np.log10(iv[pm]), sc[pm])
                            t_dict["all"][mname]["intensity_spearman"] = (
                                round(sp_i, 4) if sp_i is not None else None
                            )
                c_out[tgt_col] = t_dict
            arm_res["cohorts"][ck] = c_out

        # PRM (40 rows across 4 cell lines — only when include_nut_blind=True)
        prm_rho = None
        if prm_all is not None:
            prm_sc_parts: dict[str, list[np.ndarray]] = defaultdict(list)
            prm_ordered_dfs: list[pd.DataFrame] = []
            for cell, _stem in nut_cells:
                sub_p = prm_all[prm_all["cell_key"] == cell].reset_index(drop=True)
                prm_ordered_dfs.append(sub_p)
                sm = _aggregate_presto_scores(sub_p, CELL_LINE_ALLELES[cell], use_tpm_input=False)
                if uses_expr:
                    sm_e = _aggregate_presto_scores(
                        sub_p, CELL_LINE_ALLELES[cell], use_tpm_input=True
                    )
                    sm["presto_native_expr_raw_prob"] = sm_e["presto_raw_prob_zero_rna"]
                    sm["presto_native_expr_geo_locus"] = sm_e["presto_geo_cal_locus_zero_rna"]
                for k, arr in sm.items():
                    prm_sc_parts[k].append(arr)
            prm_ord_df = pd.concat(prm_ordered_dfs, ignore_index=True)
            for k, parts in prm_sc_parts.items():
                arm_res["prm"][k] = _eval_prm_scores(np.concatenate(parts), prm_ord_df)
            prm_rho = arm_res["prm"]["presto_preset_1c_geomean_max"]["copy_num_spearman_all40"]

        arm_res["elapsed_sec"] = round(time.monotonic() - t0, 1)
        ext_out["arms"][arm] = arm_res
        colo_ap = arm_res["cohorts"]["COLO829_noncta_300g"]["is_ms_hit"]["all"][
            "presto_preset_1c_geomean_max"
        ]["auprc"]
        hcc_ap = arm_res["cohorts"]["HCC1395_noncta_300g"]["is_ms_hit"]["all"][
            "presto_preset_1c_geomean_max"
        ]["auprc"]
        print(
            f"[wave-i-ext] DONE {arm} in {arm_res['elapsed_sec']:.1f}s | "
            f"COLO 1c AP={colo_ap} HCC 1c AP={hcc_ap} | PRM rho={prm_rho}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    ext_out["total_elapsed_sec"] = round(time.monotonic() - t_start, 1)
    ext_path = out_root / "wave_i_external_blind_eval.json"
    ext_path.write_text(json.dumps(ext_out, indent=2) + "\n", encoding="utf-8")
    ckpt_vol.commit()
    return ext_out


@app.local_entrypoint()
def main(
    mode: str = "closeout",
    ckpt_map_json: str = "",
    force: bool = False,
    include_nut_blind: bool = False,
) -> None:
    """Invoke GPU closeout or external evaluation from a JSON arm->ckpt map."""
    if not ckpt_map_json:
        raise SystemExit("Pass --ckpt-map-json path/to/arm_ckpt_map.json")
    arm_ckpt_map = json.loads(Path(ckpt_map_json).read_text(encoding="utf-8"))
    if mode == "closeout":
        res = eval_wave_i_closeout_gpu.remote(arm_ckpt_map, force=force)
        n_a = len(res.get("arms", {}))
        print(f"Closeout complete for {n_a} arms in {res.get('total_elapsed_sec')}s")
    elif mode == "external":
        res = eval_wave_i_external_blind_gpu.remote(
            arm_ckpt_map, include_nut_blind=include_nut_blind
        )
        n_a = len(res.get("arms", {}))
        print(f"External eval complete for {n_a} arms in {res.get('total_elapsed_sec')}s")
    else:
        raise SystemExit(f"Unknown mode: {mode!r}")
