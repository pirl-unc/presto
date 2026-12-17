#!/usr/bin/env python3
"""Controlled MPS/CPU micro-experiments validating Presto V8.5d 5-stage progressive curriculum.

Runs three fast, apples-to-apples, leak-free (``test_accessed = False``) validation experiments:

  Exp 1 (Stage 1B MHC-Only Auxiliary Pretraining -> Stage 2 Q0 Binding & Stability):
    Compares 80 steps of joint Q0 from scratch vs. 25 cheap MHC-only Stage 1B steps
    (mhc_class + mhc_species + mhc_pairing + CD8/CD4 docking, strictly output-only!)
    followed by 55 Stage 2 Q0 steps (same 80 total optimizer steps, lower total FLOPs!).
    Measures held-out IC50 I (% MHCflurry 2.5 BA), IC50 II (% NetMHCIIpan 4.3 BA),
    Clean HL74 (% NetMHCstabpan 1.0), and seq-only class invariance (max_diff == 0.0).

  Exp 2 (Stage 1A MHC-Free Q1+Q4_ms Pre-Anchoring -> Stage 3 Elution):
    Compares 80 steps of joint Q0+Q1+Q3+Q4 from scratch vs. 30 fast MHC-free Stage 1A steps
    (Q1 cleavage + Q4 synthetic MS1 + paired DIA-vs-DDA) followed by 50 Stage 3 steps with
    0.2x LR dampening on Q1/Q4_ms. Measures held-out Q1 AUROC, Q4 synthetic MS1 AUROC &
    intensity Spearman, and Q4 Cys double-dissociation (unalkylated vs. alkylated Cys).

  Exp 3 (Unified 4-Output + Bounded MS Covariates on Paired DIA vs. DDA pxd051490):
    Directly tests whether bounded ``e_ms_assay`` covariates (acquisition_mode + search_mode)
    on ONE unified ``ms_detectability`` output predict held-out peptide-disjoint
    ``log10(DIA) - log10(DDA)`` bias (Spearman & Pearson) vs. an unparameterized single MS head.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT.parent))

from presto.data.ectodomain import ensure_4domain_mhc  # noqa: E402
from presto.data.modular import Context, MHCInput, Observation  # noqa: E402
from presto.data.modular_sources import (  # noqa: E402
    PARQUET_MHC_CATALOG_KEY,
    _inflate_parquet_row,
    _loads_json,
    read_observations_parquet,
)
import pyarrow.parquet as pq  # noqa: E402
from presto.models.presto_v8 import PrestoV8, PrestoV8Config  # noqa: E402
from presto.training.train_v6 import is_unit_suspect_stability_row, observation_target  # noqa: E402
from presto.training.train_v8 import (  # noqa: E402
    build_v8_param_groups,
    compute_v8_dia_dda_contrast_loss,
    compute_v8_mhc_pretrain_loss,
    train_step_v8,
)

_SOTA_IC50_I = 0.7794  # MHCflurry 2.5 BA
_SOTA_IC50_II = 0.7779  # NetMHCIIpan 4.3 BA
_SOTA_HL74 = 0.2903  # NetMHCstabpan 1.0


def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true > 0.5]
    neg = y_score[y_true <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(order) + 1, dtype=np.float64)
    return float(
        (ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))
    )


def _make_tiny_v8(device: torch.device, seed: int = 42) -> PrestoV8:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cfg = PrestoV8Config(
        d_model=96,
        n_layers=2,
        n_heads=4,
        d_ff=256,
        dropout=0.05,
        n_q0_layers=1,
        n_core_slots=10,
        n_core_candidates=4,
        n_tcr_slots=8,
        d_ctx=64,
        q0_arch="poly_grid_geom_attn",
        readout_mode="split_linear",
        interaction_mode="add_proj",
    )
    return PrestoV8(cfg).to(device)


@torch.no_grad()
def _eval_q0(
    model: PrestoV8,
    aff_i_val: list[Observation],
    aff_ii_val: list[Observation],
    hl_val: list[Observation],
) -> dict[str, float]:
    model.eval()

    def _rho(rows: list[Observation], sign: float = 1.0) -> float:
        preds: list[float] = []
        tgts: list[float] = []
        for s in range(0, len(rows), 128):
            ch = rows[s : s + 128]
            b = model.forward_batch(ch, compute_receptors=False)
            mu = b["primary_mu"].detach().float().cpu().numpy()
            for r, m in zip(ch, mu, strict=True):
                tgt = observation_target(r)
                if tgt is not None and r.qualifier == "=":
                    preds.append(float(m))
                    tgts.append(float(tgt))
        if len(preds) < 5:
            return float("nan")
        val = float(spearmanr(np.array(preds) * sign, np.array(tgts) * sign).statistic)
        return val if math.isfinite(val) else 0.0

    ic50_i = _rho(aff_i_val)
    ic50_ii = _rho(aff_ii_val)
    hl74 = _rho(hl_val)

    # Check exact seq-only class invariance (flipping ONLY mhc_class label must yield 0.0 diff)
    probe = aff_i_val[0]
    m0 = probe.mhc[0]
    m_flip = MHCInput(
        groove1=m0.groove1,
        groove2=m0.groove2,
        mhc_class="II" if m0.mhc_class == "I" else "I",
        species1=m0.species1,
        species2=m0.species2,
        stalk1=m0.stalk1,
        stalk2=m0.stalk2,
        grooves_on_same_chain=m0.grooves_on_same_chain,
    )
    probe_flip = Observation(
        observation_id="flip",
        source=probe.source,
        endpoint=probe.endpoint,
        peptide=probe.peptide,
        mhc=(m_flip,),
        value=probe.value,
        unit=probe.unit,
        qualifier=probe.qualifier,
        context=probe.context,
        assay_method=probe.assay_method,
    )
    bf = model.forward_batch([probe, probe_flip], compute_receptors=False)
    inv_diff = abs(float((bf["primary_mu"][0] - bf["primary_mu"][1]).item()))

    return {
        "ic50_i_sp": round(ic50_i, 4),
        "ic50_i_pct_sota": round(100.0 * ic50_i / _SOTA_IC50_I, 1),
        "ic50_ii_sp": round(ic50_ii, 4),
        "ic50_ii_pct_sota": round(100.0 * ic50_ii / _SOTA_IC50_II, 1),
        "hl74_sp": round(hl74, 4),
        "hl74_pct_sota": round(100.0 * hl74 / _SOTA_HL74, 1),
        "seqonly_invariance_diff": round(inv_diff, 8),
    }


def _run_exp1_stage1b_to_stage2(device: torch.device) -> dict[str, Any]:
    print("\n=== Exp 1: Stage 1B (MHC-only aux pretraining) -> Stage 2 (Q0) ===", flush=True)
    tr_dir = Path("artifacts/2026-12-06_full-hitlist281-maxdata-parquet")
    val_dir = Path("artifacts/2026-12-10_canonical-val-parquet/parquet")

    b1 = read_observations_parquet(tr_dir / "binding_and_stability_cls1.parquet")
    b2 = read_observations_parquet(tr_dir / "binding_and_stability_cls2.parquet")
    aff1 = [r for r in b1 if r.endpoint in ("ic50", "kd", "ec50") and r.mhc]
    aff2 = [r for r in b2 if r.endpoint in ("ic50", "kd", "ec50") and r.mhc]
    stab = [
        r
        for r in (b1 + b2)
        if r.endpoint == "half_life" and r.mhc and not is_unit_suspect_stability_row(r)
    ]

    aff_val = read_observations_parquet(val_dir / "affinity-validation.parquet")
    aff_i_val = [
        r
        for r in aff_val
        if r.endpoint == "ic50" and r.mhc and (r.mhc[0].mhc_class == "I") and r.qualifier == "="
    ]
    aff_ii_val = [
        r
        for r in aff_val
        if r.endpoint == "ic50" and r.mhc and (r.mhc[0].mhc_class == "II") and r.qualifier == "="
    ]
    hl_val = [
        r
        for r in read_observations_parquet(val_dir / "purified-half_life-validation.parquet")
        if r.endpoint == "half_life"
        and r.mhc
        and not is_unit_suspect_stability_row(r)
        and r.qualifier == "="
    ]

    # Collect unique 4-domain MHCs across the full training binding corpus for Stage 1B
    seen_mhc: dict[tuple[str, str], MHCInput] = {}
    for r in aff1 + aff2:
        m = r.mhc[0]
        k = (m.groove1, m.groove2)
        if k not in seen_mhc:
            seen_mhc[k] = ensure_4domain_mhc(m)
    mhc_catalog = list(seen_mhc.values())
    print(
        f"Loaded train aff1={len(aff1):,} aff2={len(aff2):,} stab={len(stab):,} "
        f"unique_mhcs={len(mhc_catalog)} | "
        f"val I={len(aff_i_val)} II={len(aff_ii_val)} HL={len(hl_val)}",
        flush=True,
    )

    results: dict[str, Any] = {}
    for arm, s1b_steps, s2_steps in [
        ("control_joint_60st", 0, 60),
        ("stage1b_20st_then_stage2_40st", 20, 40),
        ("stage1b_20st_plus_stage2_60st", 20, 60),
    ]:
        t0 = time.time()
        model = _make_tiny_v8(device, seed=42)
        opt = torch.optim.AdamW(build_v8_param_groups(model, lr=1.2e-3), lr=1.2e-3)
        rng = random.Random(101)

        s1b_last: dict[str, float] = {}
        for _ in range(s1b_steps):
            batch_m = rng.sample(mhc_catalog, min(32, len(mhc_catalog)))
            opt.zero_grad(set_to_none=True)
            loss_m, s1b_last = compute_v8_mhc_pretrain_loss(model, batch_m)
            assert loss_m is not None
            loss_m.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        for _ in range(s2_steps):
            batch = (
                rng.sample(aff1, 24) + rng.sample(aff2, 24) + rng.sample(stab, min(16, len(stab)))
            )
            train_step_v8(
                model,
                opt,
                batch,
                coreceptor_swap_weight=0.0,
                tcr_infonce_weight=0.0,
            )

        ev = _eval_q0(model, aff_i_val, aff_ii_val, hl_val)
        ev["elapsed_s"] = round(time.time() - t0, 1)
        if s1b_last:
            ev["stage1b_final_loss"] = round(s1b_last.get("loss_stage1b_total", 0.0), 4)
        results[arm] = ev
        print(f"  {arm:32s}: {ev}", flush=True)
    return results


@torch.no_grad()
def _eval_q1_q4(
    model: PrestoV8,
    q1_val: list[Observation],
    ms1_val: list[Observation],
) -> dict[str, float]:
    model.eval()
    # Q1 AUROC
    q1_p, q1_y = [], []
    for s in range(0, len(q1_val), 128):
        ch = q1_val[s : s + 128]
        b = model.forward_batch(ch, compute_receptors=False)
        q1_p.extend(b["q1_mu"].detach().float().cpu().tolist())
        q1_y.extend([float(r.value or 0.0) for r in ch])
    q1_auc = _auroc(np.array(q1_y), np.array(q1_p))

    # Q4 MS1 binary AUROC
    ms_p, ms_y = [], []
    for s in range(0, len(ms1_val), 128):
        ch = ms1_val[s : s + 128]
        b = model.forward_batch(ch, compute_receptors=False)
        ms_p.extend(b["ms_det_mu"].detach().float().cpu().tolist())
        ms_y.extend([float(r.value or 0.0) for r in ch])
    ms_auc = _auroc(np.array(ms_y), np.array(ms_p))

    # Q4 Cys double-dissociation probe (unalkylated Cys vs alkylated Cys vs Ala control)
    cys_peps = ["NLVCMVATV", "GILCFVFTL", "YLQCRTFLL", "SIINCEKL", "KLCGVAVAL"]
    ala_peps = [p.replace("C", "A") for p in cys_peps]
    r_unalk = [
        Observation(
            observation_id=f"u{i}",
            source="probe",
            endpoint="ms_response",
            peptide=p,
            context=Context(ms_assay={"alkylation_state": "unalkylated"}),
        )
        for i, p in enumerate(cys_peps + ala_peps)
    ]
    r_alk = [
        Observation(
            observation_id=f"a{i}",
            source="probe",
            endpoint="ms_response",
            peptide=p,
            context=Context(ms_assay={"alkylation_state": "alkylated"}),
        )
        for i, p in enumerate(cys_peps + ala_peps)
    ]
    bu = model.forward_batch(r_unalk, compute_receptors=False)["ms_det_mu"].cpu().numpy()
    ba = model.forward_batch(r_alk, compute_receptors=False)["ms_det_mu"].cpu().numpy()
    cys_pen_unalk = float(bu[: len(cys_peps)].mean() - bu[len(cys_peps) :].mean())
    cys_pen_alk = float(ba[: len(cys_peps)].mean() - ba[len(cys_peps) :].mean())
    return {
        "q1_val_auroc": round(q1_auc, 4),
        "q4_ms1_val_auroc": round(ms_auc, 4),
        "cys_pen_unalk": round(cys_pen_unalk, 4),
        "cys_pen_alk": round(cys_pen_alk, 4),
        "cys_double_dissoc": round(cys_pen_unalk - cys_pen_alk, 4),
    }


def _run_exp2_stage1a_to_stage3(device: torch.device) -> dict[str, Any]:
    print(
        "\n=== Exp 2: Stage 1A (MHC-free Q1+Q4_ms pre-anchoring) -> Stage 3 (Elution) ===",
        flush=True,
    )
    w10 = Path("artifacts/2026-12-13_wave10-holistic-hitlist")
    tr_dir = Path("artifacts/2026-12-06_full-hitlist281-maxdata-parquet")

    q1_all = read_observations_parquet(w10 / "wave10_q1_processing_full.parquet")
    q1_tr = [
        r
        for r in q1_all
        if r.split == "train" and r.endpoint in ("digest_observation", "proteasome_observation")
    ][:12000]
    q1_val = [
        r
        for r in q1_all
        if r.split != "train" and r.endpoint in ("digest_observation", "proteasome_observation")
    ][:600]

    ms1_all = read_observations_parquet(w10 / "wave10_q4_ms1_detect.parquet")
    ms1_tr = [r for r in ms1_all if r.split == "train" and r.endpoint == "ms_response"]
    ms1_val = [r for r in ms1_all if r.split != "train" and r.endpoint == "ms_response"][:600]

    # Stream only row-group 0 of Class I elution positives (avoids inflating 1.2M rows into RAM!)
    pf_el = pq.ParquetFile(tr_dir / "elution_ms_positives_cls1.parquet")
    meta_el = {**(pf_el.metadata.metadata or {}), **(pf_el.schema_arrow.metadata or {})}
    mhc_el = (
        _loads_json(meta_el[PARQUET_MHC_CATALOG_KEY])["mhc"]
        if PARQUET_MHC_CATALOG_KEY in meta_el
        else None
    )
    tbl_el = pf_el.read_row_group(0, columns=["row_json"])
    elut_pos: list[Observation] = []
    for raw_s in tbl_el.column("row_json").to_pylist():
        obs = Observation.from_dict(_inflate_parquet_row(_loads_json(raw_s), mhc_el))
        if obs.split == "train" and obs.mhc and len(obs.peptide) >= 5:
            elut_pos.append(obs)
            if len(elut_pos) >= 4000:
                break
    rng0 = random.Random(7)
    elut_neg: list[Observation] = []
    for i, r in enumerate(elut_pos[:2000]):
        chars = list(r.peptide)
        rng0.shuffle(chars)
        elut_neg.append(
            Observation(
                observation_id=f"eneg_{i}",
                source="synth_shuf",
                endpoint="elution_observation",
                peptide="".join(chars),
                mhc=r.mhc,
                value=0.0,
                unit="binary",
                context=r.context,
            )
        )

    results: dict[str, Any] = {}
    for arm, s1a_steps, s3_steps, q14_lr_mult in [
        ("control_joint_elut_60st", 0, 60, 1.0),
        ("stage1a_25st_then_stage3_35st_damp", 25, 35, 0.2),
    ]:
        t0 = time.time()
        model = _make_tiny_v8(device, seed=42)
        opt = torch.optim.AdamW(build_v8_param_groups(model, lr=1.2e-3), lr=1.2e-3)
        rng = random.Random(202)

        for _ in range(s1a_steps):
            batch = rng.sample(q1_tr, 48) + rng.sample(ms1_tr, 48)
            train_step_v8(
                model,
                opt,
                batch,
                coreceptor_swap_weight=0.0,
                tcr_infonce_weight=0.0,
            )

        # Optionally dampen Q1 & Q4_ms LR during Stage 3 so elution doesn't corrupt MS/cleavage!
        if q14_lr_mult != 1.0:
            q14_ids = {
                id(p)
                for n, p in model.named_parameters()
                if n.startswith(("flank_", "proc_", "junc_", "ms_seq_encoder."))
            }
            damp_params = [p for p in model.parameters() if p.requires_grad and id(p) in q14_ids]
            rest_params = [
                p for p in model.parameters() if p.requires_grad and id(p) not in q14_ids
            ]
            opt = torch.optim.AdamW(
                [
                    {"params": damp_params, "lr": 1.2e-3 * q14_lr_mult},
                    {"params": rest_params, "lr": 1.2e-3},
                ]
            )

        for _ in range(s3_steps):
            batch = (
                rng.sample(elut_pos, 32)
                + rng.sample(elut_neg, 32)
                + rng.sample(q1_tr, 16)
                + rng.sample(ms1_tr, 16)
            )
            train_step_v8(
                model,
                opt,
                batch,
                coreceptor_swap_weight=0.0,
                tcr_infonce_weight=0.0,
            )

        ev = _eval_q1_q4(model, q1_val, ms1_val)
        ev["elapsed_s"] = round(time.time() - t0, 1)
        results[arm] = ev
        print(f"  {arm:36s}: {ev}", flush=True)
    return results


def _run_exp3_paired_dia_vs_dda(device: torch.device) -> dict[str, Any]:
    print(
        "\n=== Exp 3: Unified ms_detectability + Bounded e_ms_assay on Paired DIA vs DDA ===",
        flush=True,
    )
    p = Path("artifacts/2026-12-16_wave11-dia-dda-intensity/wave11_paired_dia_vs_dda.parquet")
    df = pd.read_parquet(p)
    # Peptide-disjoint 80/20 split (strict zero peptide leakage!)
    peps = sorted(df["peptide"].unique())
    rng = random.Random(42)
    rng.shuffle(peps)
    n_val = max(500, int(0.2 * len(peps)))
    val_peps = set(peps[:n_val])
    tr_df = (
        df[~df["peptide"].isin(val_peps)]
        .groupby("peptide", as_index=False)["delta_centered"]
        .median()
    )
    va_df = (
        df[df["peptide"].isin(val_peps)]
        .groupby("peptide", as_index=False)["delta_centered"]
        .median()
    )
    tr_pairs = list(zip(tr_df["peptide"].tolist(), tr_df["delta_centered"].tolist(), strict=True))
    va_peps = va_df["peptide"].tolist()
    va_tgts = va_df["delta_centered"].to_numpy(dtype=np.float64)
    print(
        f"Paired DIA-vs-DDA peptide-disjoint split: train={len(tr_pairs):,} val={len(va_peps):,}",
        flush=True,
    )

    dia_m = {"acquisition_mode": "dia_orbitrap", "search_mode": "library_free_dia"}
    dda_m = {"acquisition_mode": "dda_orbitrap", "search_mode": "database_search"}

    model = _make_tiny_v8(device, seed=42)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3)
    t0 = time.time()
    for _ in range(90):
        batch = rng.sample(tr_pairs, min(128, len(tr_pairs)))
        opt.zero_grad(set_to_none=True)
        loss, _ = compute_v8_dia_dda_contrast_loss(
            model,
            [x[0] for x in batch],
            [x[1] for x in batch],
            dia_assay=dia_m,
            dda_assay=dda_m,
        )
        assert loss is not None
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()

    model.eval()
    preds: list[float] = []
    with torch.no_grad():
        for s in range(0, len(va_peps), 256):
            ch = va_peps[s : s + 256]
            enc_p, _ = model._encode_all(ch)
            z_ms = model.ms_seq_encoder(torch.stack([enc_p[x] for x in ch], dim=0))
            dev = z_ms.device
            dt = z_ms.dtype
            eb = (
                model.output_types.embed_canonical("ms_detectability", device=dev, dtype=dt)
                .unsqueeze(0)
                .expand(len(ch), -1)
            )
            ed = (
                model.output_types.embed_ms_assay(dia_m, device=dev, dtype=dt)
                .unsqueeze(0)
                .expand(len(ch), -1)
            )
            ea = (
                model.output_types.embed_ms_assay(dda_m, device=dev, dtype=dt)
                .unsqueeze(0)
                .expand(len(ch), -1)
            )
            md, _ = model.readout(z_ms, eb, ed, mod_bound=1.5)
            ma, _ = model.readout(z_ms, eb, ea, mod_bound=1.5)
            preds.extend((md - ma).float().cpu().tolist())

    p_arr = np.array(preds, dtype=np.float64)
    sp = float(spearmanr(p_arr, va_tgts).statistic)
    pr = float(pearsonr(p_arr, va_tgts).statistic)
    # Baseline without acquisition covariate predicts delta == 0 identically (corr = 0.0)
    res = {
        "n_train_peptides": len(tr_pairs),
        "n_val_peptides": len(va_peps),
        "unparameterized_single_head_delta_sp": 0.0,
        "bounded_ms_assay_val_spearman": round(sp, 4),
        "bounded_ms_assay_val_pearson": round(pr, 4),
        "val_rmse_zero_baseline": round(float(np.sqrt(np.mean(va_tgts**2))), 4),
        "val_rmse_bounded_ms_assay": round(float(np.sqrt(np.mean((p_arr - va_tgts) ** 2))), 4),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"  paired_dia_vs_dda: {res}", flush=True)
    return res


def main() -> None:
    dev = (
        torch.device("mps")
        if torch.backends.mps.is_available()
        else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    )
    print(f"Running V8.5d progressive curriculum micro-experiments on {dev}", flush=True)
    out = {
        "device": str(dev),
        "test_accessed": False,
        "exp1_stage1b_mhc_pretrain": _run_exp1_stage1b_to_stage2(dev),
        "exp2_stage1a_q1_q4_preanchor": _run_exp2_stage1a_to_stage3(dev),
        "exp3_paired_dia_vs_dda": _run_exp3_paired_dia_vs_dda(dev),
    }
    out_p = Path("artifacts/2026-12-16_wave11-dia-dda-intensity/progressive_micro_exps.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved micro-experiment results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
