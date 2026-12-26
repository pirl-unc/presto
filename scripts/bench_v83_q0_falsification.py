#!/usr/bin/env python3
"""Controlled 4-architecture Q0/Q3 local falsification benchmark for Presto V8.3.

Directly tests the exact H100! failure modes (fixed-allele Part B 1:99 Class I & II,
fixed-peptide allele_swap_I & allele_swap_II, canonical IC50 I & II with fluor/radio
bias, and Clean HL74) across 4 clean architectures under identical data, seed, and LR,
reporting every metric in ``% of Best External Specialist SoTA`` (``test_accessed=False``):

  A. ``v82_pocket_shared``  : legacy 32-query pocket_extractor + shared_film readout
  B. ``direct_xattn_shared``: direct full-groove cross-attn + Step-0 Fourier PE + shared_film
  C. ``direct_xattn_split`` : direct full-groove cross-attn + Step-0 Fourier PE + split_linear
  D. ``joint_tfm_split``    : pure [CLS, pep, g1, g2] joint transformer + split_linear
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import gzip
import json
from pathlib import Path
import random
import time
from typing import Any, Sequence

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import spearmanr
import torch

from presto.data.ectodomain import ensure_4domain_mhc
from presto.data.modular import Context, MHCInput, Observation
from presto.data.modular_sources import PARQUET_MHC_CATALOG_KEY, _inflate_parquet_row
from presto.models.presto_v6 import PrestoV6, PrestoV6Config
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.allele_swap import AlleleSwapGroup, AlleleSwapPool
from presto.training.famo import FAMOBalancer
from presto.training.train_v6 import (
    build_v6_param_groups,
    is_unit_suspect_stability_row,
    observation_target,
    train_step_v6,
)
from presto.training.train_v8 import build_v8_param_groups, train_step_v8
from presto.training.v6_release_gates import expected_top_k_ppv

_ROOT = Path(__file__).resolve().parents[1]
_H281_DIR = _ROOT / "artifacts/2026-12-06_full-hitlist281-maxdata-parquet"
_VAL_DIR = _ROOT / "artifacts/2026-12-10_canonical-val-parquet/parquet"
_W10_DIR = _ROOT / "artifacts/2026-12-13_wave10-holistic-hitlist"
_PART_B_DIR = (
    _ROOT
    / "experiments/2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark/results/inputs"
)
_PART_B_PATH = _PART_B_DIR / "part_b_proteome_decoy_suite.json.gz"
_ALLELE_CAT_PATH = _PART_B_DIR / "allele_catalog.json"

_SOTA = {
    "ic50_i": 0.7794,  # MHCflurry 2.5 (w2.3) BA
    "ic50_ii": 0.7779,  # NetMHCIIpan 4.3 BA
    "hl74_bigmhc": 0.4100,  # BigMHC_EL within-det
    "hl74_nmpstab": 0.2903,  # NetMHCstabpan 1.0 within-det
    "ppv_i_99": 0.5550,  # BigMHC_EL (NMP 4.2 EL = 0.5162)
    "ppv_ii_99": 0.4333,  # NetMHCIIpan 4.3 EL
}


def _safe_spearman(y: Sequence[float], p: Sequence[float]) -> float:
    if len(y) < 4 or float(np.std(y)) < 1e-9 or float(np.std(p)) < 1e-9:
        return float("nan")
    return float(spearmanr(y, p).statistic)  # type: ignore[union-attr]


def _load_obs(
    path: Path,
    *,
    max_rows: int,
    rng: random.Random,
    want_split: str | None = None,
    mhc_cache: dict[tuple[Any, ...], MHCInput],
) -> list[Observation]:
    pf = pq.ParquetFile(path)
    meta = {**(pf.metadata.metadata or {}), **(pf.schema_arrow.metadata or {})}
    mhc_cat = (
        json.loads(meta[PARQUET_MHC_CATALOG_KEY])["mhc"]
        if PARQUET_MHC_CATALOG_KEY in meta
        else None
    )
    n_tot = pf.metadata.num_rows
    idxs = (
        sorted(rng.sample(range(n_tot), max_rows))
        if (max_rows > 0 and n_tot > max_rows)
        else list(range(n_tot))
    )
    out: list[Observation] = []
    # Read row groups cleanly
    row_offset = 0
    idx_ptr = 0
    for rg in range(pf.num_row_groups):
        if idx_ptr >= len(idxs):
            break
        rg_len = pf.metadata.row_group(rg).num_rows
        rg_end = row_offset + rg_len
        wanted_local: list[int] = []
        while idx_ptr < len(idxs) and idxs[idx_ptr] < rg_end:
            wanted_local.append(idxs[idx_ptr] - row_offset)
            idx_ptr += 1
        if wanted_local:
            col = pf.read_row_group(rg, columns=["row_json"])["row_json"]
            for li in wanted_local:
                obs = Observation.from_dict(
                    _inflate_parquet_row(json.loads(col[li].as_py()), mhc_cat)
                )
                if want_split is not None and obs.split != want_split:
                    continue
                if obs.mhc:
                    obs = replace(obs, mhc=tuple(ensure_4domain_mhc(m) for m in obs.mhc))
                out.append(obs)
        row_offset = rg_end
    return out


@torch.no_grad()
def _eval_part_b_99(
    model: PrestoV6 | PrestoV8,
    part_b: dict[str, Any],
    allele_mhc_map: dict[str, MHCInput],
    cls_k: str,
    *,
    max_decoys_per_pos: int = 99,
) -> dict[str, float]:
    model.eval()
    alleles = list(part_b[f"class_{cls_k}_alleles"])
    pos_by_al: dict[str, list[dict[str, Any]]] = {a: [] for a in alleles}
    for r in part_b["positives"][cls_k]:
        al = r["allele"]
        if al in pos_by_al and len(str(r.get("peptide", ""))) >= 5:
            pos_by_al[al].append(r)
    dec_pool = [r for r in part_b["decoy_pools"][cls_k] if len(str(r.get("peptide", ""))) >= 5]

    ppv_phys: list[float] = []
    ppv_pres: list[float] = []
    ppv_ms: list[float] = []
    for al in alleles:
        mhc = allele_mhc_map.get(al)
        plist = pos_by_al[al]
        if mhc is None or len(plist) < 3:
            continue
        decs = dec_pool[: len(plist) * max_decoys_per_pos]
        obs_rows: list[Observation] = []
        ys: list[float] = []
        for idx, r in enumerate(plist):
            obs_rows.append(
                Observation(
                    observation_id=f"p_{idx}",
                    source="part_b",
                    endpoint="elution_observation",
                    peptide=str(r["peptide"]),
                    mhc=(mhc,),
                    context=Context(
                        source_n=str(r.get("source_n") or "") or None,
                        source_c=str(r.get("source_c") or "") or None,
                    ),
                )
            )
            ys.append(1.0)
        for idx, r in enumerate(decs):
            obs_rows.append(
                Observation(
                    observation_id=f"d_{idx}",
                    source="part_b",
                    endpoint="elution_observation",
                    peptide=str(r["peptide"]),
                    mhc=(mhc,),
                    context=Context(
                        source_n=str(r.get("source_n") or "") or None,
                        source_c=str(r.get("source_c") or "") or None,
                    ),
                )
            )
            ys.append(0.0)
        s_phys, s_pres, s_ms = [], [], []
        for s0 in range(0, len(obs_rows), 256):
            out = model.forward_batch(obs_rows[s0 : s0 + 256], compute_receptors=False)
            if "row_pres_mu" in out:
                s_phys.extend(out["row_log_n_surface_physics"].float().cpu().tolist())
                s_pres.extend(out["row_pres_mu"].float().cpu().tolist())
                s_ms.extend(out["row_obs_mu"].float().cpu().tolist())
            else:
                s_phys.extend(
                    out.get("row_log_n_surface_physics", out["row_log_n_surface"])
                    .float()
                    .cpu()
                    .tolist()
                )
                s_pres.extend(out["row_log_n_surface"].float().cpu().tolist())
                s_ms.extend(out["q4"]["ms_observation"].float().cpu().tolist())
        y_arr = np.asarray(ys, dtype=np.float64)
        k = len(plist)
        ppv_phys.append(expected_top_k_ppv(np.asarray(s_phys), y_arr, k)[0])
        ppv_pres.append(expected_top_k_ppv(np.asarray(s_pres), y_arr, k)[0])
        ppv_ms.append(expected_top_k_ppv(np.asarray(s_ms), y_arr, k)[0])
    return {
        "phys": round(float(np.mean(ppv_phys)), 4) if ppv_phys else 0.0,
        "pres": round(float(np.mean(ppv_pres)), 4) if ppv_pres else 0.0,
        "ms": round(float(np.mean(ppv_ms)), 4) if ppv_ms else 0.0,
        "n_al": len(ppv_pres),
    }


@torch.no_grad()
def _predict_primary(model: Any, rows: Sequence[Observation], bs: int = 256) -> list[float]:
    model.eval()
    out: list[float] = []
    for s0 in range(0, len(rows), bs):
        b = model.forward_batch(rows[s0 : s0 + bs], compute_receptors=False)
        prim = b["primary_mu"] if "primary_mu" in b else b["primary_values"]
        out.extend(prim.float().cpu().tolist())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--part-b-ratio", type=int, default=99)
    ap.add_argument(
        "--candidates",
        type=str,
        default="G_poly_grid_v84,REF_v6_pocket",
        help="Comma-separated candidate names to run",
    )
    ap.add_argument("--out-json", type=Path, default=Path("/tmp/v83_falsification.json"))
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(
        f"[v83-falsify] device={device} steps={args.steps} d={args.d_model} lr={args.lr}",
        flush=True,
    )

    rng = random.Random(args.seed)
    mhc_cache: dict[tuple[Any, ...], MHCInput] = {}
    t0 = time.monotonic()

    # Load realistic training pools (Class I & II elution, affinity, stability, Q1)
    elut_i = _load_obs(
        _H281_DIR / "elution_ms_positives_cls1.parquet",
        max_rows=12000,
        rng=rng,
        mhc_cache=mhc_cache,
    )
    elut_ii = _load_obs(
        _H281_DIR / "elution_ms_positives_cls2.parquet",
        max_rows=12000,
        rng=rng,
        mhc_cache=mhc_cache,
    )
    bind_i = _load_obs(
        _H281_DIR / "binding_and_stability_cls1.parquet",
        max_rows=8000,
        rng=rng,
        mhc_cache=mhc_cache,
    )
    bind_ii = _load_obs(
        _H281_DIR / "binding_and_stability_cls2.parquet",
        max_rows=8000,
        rng=rng,
        mhc_cache=mhc_cache,
    )
    aff_i = [
        r for r in bind_i if r.endpoint in ("ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50")
    ]
    aff_ii = [
        r for r in bind_ii if r.endpoint in ("ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50")
    ]
    stab = [
        r
        for r in (bind_i + bind_ii)
        if r.endpoint in ("half_life", "tm", "td50") and not is_unit_suspect_stability_row(r)
    ]
    q1_tr = _load_obs(
        _W10_DIR / "wave10_q1_processing_full.parquet",
        max_rows=4000,
        rng=rng,
        want_split="train",
        mhc_cache=mhc_cache,
    )

    # Load FULL canonical val cohorts + Part B suite
    aff_val = _load_obs(
        _VAL_DIR / "affinity-validation.parquet", max_rows=0, rng=rng, mhc_cache=mhc_cache
    )
    ic1_val = [
        r
        for r in aff_val
        if r.endpoint == "ic50" and r.qualifier == "=" and r.mhc and r.mhc[0].mhc_class == "I"
    ]
    ic2_val = [
        r
        for r in aff_val
        if r.endpoint == "ic50" and r.qualifier == "=" and r.mhc and r.mhc[0].mhc_class == "II"
    ]
    hl_val_all = _load_obs(
        _VAL_DIR / "purified-half_life-validation.parquet", max_rows=0, rng=rng, mhc_cache=mhc_cache
    )
    hl_1_flu = [
        r
        for r in hl_val_all
        if r.qualifier == "="
        and not is_unit_suspect_stability_row(r)
        and r.mhc
        and r.mhc[0].mhc_class == "I"
        and r.assay_method
        and r.assay_method.detector == "fluorescence"
    ]
    hl_1_rad = [
        r
        for r in hl_val_all
        if r.qualifier == "="
        and not is_unit_suspect_stability_row(r)
        and r.mhc
        and r.mhc[0].mhc_class == "I"
        and r.assay_method
        and r.assay_method.detector == "radioactivity"
    ]

    with gzip.open(_PART_B_PATH, "rt", encoding="utf-8") as fh:
        part_b = json.load(fh)
    allele_cat = json.loads(_ALLELE_CAT_PATH.read_text(encoding="utf-8"))
    allele_mhc_map: dict[str, MHCInput] = {}
    for cls_k in ("I", "II"):
        for al in part_b[f"class_{cls_k}_alleles"]:
            info = (allele_cat.get(cls_k) or {}).get(al)
            if info and info.get("groove1") and info.get("groove2"):
                allele_mhc_map[al] = ensure_4domain_mhc(
                    MHCInput(
                        groove1=str(info["groove1"]),
                        groove2=str(info["groove2"]),
                        mhc_class=cls_k,
                        grooves_on_same_chain=(cls_k == "I"),
                        species1="Homo sapiens",
                        species2="Homo sapiens",
                        provenance={"allele": al},
                    )
                )
    assert len(allele_mhc_map) == (
        len(part_b["class_I_alleles"]) + len(part_b["class_II_alleles"])
    ), f"Expected all Part B alleles resolved, got {len(allele_mhc_map)}"

    # Allele-swap pool for pure Q0 cross-allele specificity
    as_pool = AlleleSwapPool(max_buffer_per_class=1024)
    as_pool.observe_batch(
        rng.sample(elut_i, min(1024, len(elut_i))) + rng.sample(elut_ii, min(1024, len(elut_ii)))
    )

    # Pre-build deterministic batches with real human proteome decoys (no AA-freq shortcut!)
    brng = random.Random(args.seed + 777)
    prot_pf = pq.ParquetFile(_H281_DIR / "host_protein_sequences.parquet")
    prot_tbl = prot_pf.read_row_group(0, columns=["sequence"])
    prot_seqs = [
        str(s) for s in prot_tbl["sequence"].to_pylist() if isinstance(s, str) and len(s) >= 45
    ]

    def _pick(pool: list[Observation], k: int) -> list[Observation]:
        return [pool[brng.randrange(len(pool))] for _ in range(k)] if pool else []

    def _sample_proteome_decoy(length: int) -> tuple[str, str, str]:
        pseq = prot_seqs[brng.randrange(len(prot_seqs))]
        if len(pseq) <= length:
            return pseq[:length], "", ""
        st = brng.randrange(len(pseq) - length)
        pep = pseq[st : st + length]
        sn = pseq[max(0, st - 10) : st]
        sc = pseq[st + length : st + length + 10]
        return pep, sn, sc

    def _elut_bag(pool: list[Observation], n_pos: int, k_neg: int = 4) -> list[Observation]:
        out: list[Observation] = []
        for pos in _pick(pool, n_pos):
            out.append(pos)
            for j in range(k_neg):
                d_pep, d_sn, d_sc = _sample_proteome_decoy(len(pos.peptide))
                out.append(
                    replace(
                        pos,
                        observation_id=f"{pos.observation_id}:d{j}",
                        peptide=d_pep,
                        value=0.0,
                        context=replace(
                            pos.context or Context(),
                            source_n=d_sn or None,
                            source_c=d_sc or None,
                        ),
                        provenance={"parent_observation_id": pos.observation_id},
                    )
                )
        return out

    batches: list[tuple[list[Observation], list[AlleleSwapGroup]]] = []
    for _ in range(args.steps):
        rows = (
            _elut_bag(elut_i, 16, k_neg=4)
            + _elut_bag(elut_ii, 16, k_neg=4)
            + _pick(aff_i, 20)
            + _pick(aff_ii, 24)
            + _pick(stab, 12)
            + _pick(q1_tr, 16)
        )
        as_grps = as_pool.sample_groups(rows, brng, anchors_per_class=8, negatives_per_anchor=8)
        batches.append((rows, as_grps))

    print(
        f"[v83-falsify] Loaded pools in {time.monotonic() - t0:.1f}s | "
        f"val: ic1={len(ic1_val)} ic2={len(ic2_val)} hl={len(hl_1_flu)}+{len(hl_1_rad)} "
        f"partB_al={len(allele_mhc_map)} | batch_rows={len(batches[0][0])}",
        flush=True,
    )

    all_candidates = [
        ("A_v82_pocket_shared", "pocket_extractor", "shared_film"),
        ("B_direct_xattn_shared", "direct_xattn", "shared_film"),
        ("C_direct_xattn_split", "direct_xattn", "split_linear"),
        ("D_joint_tfm_split", "joint_transformer", "split_linear"),
        ("E_pair_contact_v84", "pair_contact", "split_linear"),
        ("F_direct_xattn_v84", "direct_xattn", "split_linear"),
        ("G_poly_grid_v84", "poly_grid", "split_linear"),
        ("REF_v6_pocket", "v6_ref", "v6_ref"),
    ]
    wanted = {s.strip() for s in args.candidates.split(",") if s.strip()}
    candidates = [c for c in all_candidates if c[0] in wanted]

    summary: dict[str, Any] = {}
    for name, q0_arch, ro_mode in candidates:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        is_v6 = q0_arch == "v6_ref"
        model: PrestoV6 | PrestoV8
        if is_v6:
            v6_cfg = PrestoV6Config(
                d_model=args.d_model,
                n_layers=args.n_layers,
                n_heads=4,
                d_ff=args.d_model * 2,
                dropout=0.1,
                arch_variant="v3_pocket_latent",
                use_thymic_tolerance=False,
            )
            model = PrestoV6(v6_cfg).to(device)
            opt = torch.optim.AdamW(build_v6_param_groups(model, lr=args.lr, weight_decay=1e-2))
        else:
            cfg = PrestoV8Config(
                d_model=args.d_model,
                n_layers=args.n_layers,
                n_heads=4,
                d_ff=args.d_model * 2,
                dropout=0.1,
                interaction_mode="add_proj",
                q0_arch=q0_arch,
                readout_mode=ro_mode,
                n_q0_layers=2,
                n_pockets=16,
                n_pool_queries=2,
                d_ctx=64,
            )
            model = PrestoV8(cfg).to(device)
            opt = torch.optim.AdamW(
                build_v8_param_groups(
                    model,
                    lr=args.lr,
                    weight_decay=1e-2,
                    q0_lr_mult=1.5,
                    scalar_lr_mult=4.0,
                )
            )
        base_lrs = [float(pg["lr"]) for pg in opt.param_groups]
        n_params = sum(p.numel() for p in model.parameters())
        famo = FAMOBalancer(
            prior_weights={
                "elution": 0.35,
                "affinity": 0.35,
                "stability": 0.15,
                "processing": 0.15,
            }
        )

        t_c = time.monotonic()
        last_m: dict[str, float] = {}
        first_m: dict[str, float] = {}
        for si, (rows, as_grps) in enumerate(batches, start=1):
            w_scale = min(1.0, float(si) / float(max(1, args.warmup)))
            for pg, blr in zip(opt.param_groups, base_lrs, strict=True):
                pg["lr"] = blr * w_scale
            if isinstance(model, PrestoV6):
                m = train_step_v6(
                    model,
                    opt,
                    rows,
                    neg_focal_gamma=0.0,
                    elution_listwise_weight=0.25,
                    quant_pairwise_weight=0.35,
                    allele_swap_groups=as_grps,
                    allele_swap_weight=0.15,
                    max_grad_norm=5.0,
                    use_bf16=False,
                    famo_balancer=famo,
                )
            else:
                m = train_step_v8(
                    model,
                    opt,
                    rows,
                    neg_focal_gamma=0.0,
                    elution_listwise_weight=0.25,
                    quant_pairwise_weight=0.35,
                    allele_swap_groups=as_grps,
                    allele_swap_weight=0.15,
                    max_grad_norm=5.0,
                    use_bf16=False,
                    famo_balancer=famo,
                )
            if si == 1:
                first_m = m
            last_m = m
            if si == 1 or si % 20 == 0 or si == args.steps:
                print(
                    f"  [{name:22s}] step={si:3d}/{args.steps} "
                    f"elut={m.get('loss_elution', 0):.3f} aff={m.get('loss_affinity', 0):.3f} "
                    f"asI={m.get('loss_allele_swap_I', 0):.3f} "
                    f"asII={m.get('loss_allele_swap_II', 0):.3f} "
                    f"g=(bind:{m.get('grad_binding', 0):.2f} "
                    f"pres:{m.get('grad_presentation', 0):.2f} "
                    f"ro:{m.get('grad_readout', 0):.2f})",
                    flush=True,
                )
        train_sec = time.monotonic() - t_c

        # Evaluate on full canonical val cohorts (pooled + within-detector + no-mod) & Part B 1:99
        p_ic1 = _predict_primary(model, ic1_val)
        y_ic1 = [observation_target(r) for r in ic1_val]
        ic1_sp = _safe_spearman(y_ic1, p_ic1)
        ic1_canon_sp = _safe_spearman(
            y_ic1, _predict_primary(model, [replace(r, assay_method=None) for r in ic1_val])
        )
        rad_idx = [
            i
            for i, r in enumerate(ic1_val)
            if r.assay_method and r.assay_method.detector == "radioactivity"
        ]
        ic1_rad_sp = _safe_spearman([y_ic1[i] for i in rad_idx], [p_ic1[i] for i in rad_idx])
        ic1_flu_bias = float(
            np.mean(
                [
                    p - y
                    for r, p, y in zip(ic1_val, p_ic1, y_ic1)
                    if r.assay_method and r.assay_method.detector == "fluorescence"
                ]
            )
        )
        ic1_rad_bias = float(
            np.mean(
                [
                    p - y
                    for r, p, y in zip(ic1_val, p_ic1, y_ic1)
                    if r.assay_method and r.assay_method.detector == "radioactivity"
                ]
            )
        )

        p_ic2 = _predict_primary(model, ic2_val)
        y_ic2 = [observation_target(r) for r in ic2_val]
        ic2_sp = _safe_spearman(y_ic2, p_ic2)

        hl_f_sp = _safe_spearman(
            [observation_target(r) for r in hl_1_flu], _predict_primary(model, hl_1_flu)
        )
        hl_r_sp = _safe_spearman(
            [observation_target(r) for r in hl_1_rad], _predict_primary(model, hl_1_rad)
        )
        hl74_sp = (len(hl_1_flu) * hl_f_sp + len(hl_1_rad) * hl_r_sp) / (
            len(hl_1_flu) + len(hl_1_rad)
        )

        pb1 = _eval_part_b_99(
            model, part_b, allele_mhc_map, "I", max_decoys_per_pos=args.part_b_ratio
        )
        pb2 = _eval_part_b_99(
            model, part_b, allele_mhc_map, "II", max_decoys_per_pos=args.part_b_ratio
        )

        res = {
            "params": n_params,
            "ms_per_step": round(1000.0 * train_sec / args.steps, 1),
            "loss_elut_start": round(first_m.get("loss_elution", 0.0), 4),
            "loss_elut_end": round(last_m.get("loss_elution", 0.0), 4),
            "loss_asI_end": round(last_m.get("loss_allele_swap_I", 0.0), 4),
            "loss_asII_end": round(last_m.get("loss_allele_swap_II", 0.0), 4),
            "ic50_i_sp": round(ic1_sp, 4),
            "ic50_i_canon_sp": round(ic1_canon_sp, 4),
            "ic50_i_rad_sp": round(ic1_rad_sp, 4),
            "ic50_i_pct": round(100.0 * ic1_sp / _SOTA["ic50_i"], 1),
            "ic50_i_canon_pct": round(100.0 * ic1_canon_sp / _SOTA["ic50_i"], 1),
            "ic50_i_flu_bias": round(ic1_flu_bias, 2),
            "ic50_i_rad_bias": round(ic1_rad_bias, 2),
            "ic50_ii_sp": round(ic2_sp, 4),
            "ic50_ii_pct": round(100.0 * ic2_sp / _SOTA["ic50_ii"], 1),
            "hl74_sp": round(hl74_sp, 4),
            "hl74_pct_bigmhc": round(100.0 * hl74_sp / _SOTA["hl74_bigmhc"], 1),
            "hl74_pct_nmpstab": round(100.0 * hl74_sp / _SOTA["hl74_nmpstab"], 1),
            "part_b_i": pb1,
            "part_b_i_pres_pct": round(100.0 * pb1["pres"] / _SOTA["ppv_i_99"], 1),
            "part_b_i_phys_pct": round(100.0 * pb1["phys"] / _SOTA["ppv_i_99"], 1),
            "part_b_ii": pb2,
            "part_b_ii_pres_pct": round(100.0 * pb2["pres"] / _SOTA["ppv_ii_99"], 1),
            "part_b_ii_phys_pct": round(100.0 * pb2["phys"] / _SOTA["ppv_ii_99"], 1),
        }
        summary[name] = res
        print(
            f"==> [{name:22s}] {res['ms_per_step']:6.1f}ms/st | "
            f"1:99 I Pres={pb1['pres']:.3f} ({res['part_b_i_pres_pct']:4.1f}%, "
            f"Phys={pb1['phys']:.3f}/{res['part_b_i_phys_pct']:4.1f}%) | "
            f"1:99 II Pres={pb2['pres']:.3f} ({res['part_b_ii_pres_pct']:4.1f}%, "
            f"Phys={pb2['phys']:.3f}/{res['part_b_ii_phys_pct']:4.1f}%) | "
            f"IC50_I={res['ic50_i_sp']:.3f}/canon={res['ic50_i_canon_sp']:.3f}/"
            f"rad={res['ic50_i_rad_sp']:.3f} ({res['ic50_i_canon_pct']:4.1f}%) | "
            f"IC50_II={res['ic50_ii_sp']:.3f} ({res['ic50_ii_pct']:4.1f}%) | "
            f"HL74={res['hl74_sp']:.3f} "
            f"({res['hl74_pct_bigmhc']:4.1f}%/{res['hl74_pct_nmpstab']:4.1f}%)",
            flush=True,
        )

    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[v83-falsify] Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
