"""Complete Wave E (v14 D2/D3/D5 Decomposition & Synthesis) Closeout Engine (#223).

Supports three composable phases so completed arms can be processed immediately while
remaining arms finish:
  - ``dump``:      Dump per-example validation predictions (``val_predictions.npz``),
                   including canonical VAL + ``expanded_stability_val.parquet`` (1,614 rows)
                   + pure binding ``-log10(Kd)`` on stability rows.
  - ``register``:  Run PDB (n=151, orig/+5N/+5C) and unseen VAL (n=244 vs NetMHCIIpan-4.3)
                   binding-register accuracy via native ``decode_binding_register()``.
  - ``summarize``: Aggregate all 6 arms strictly in % SoTA against pinned external baselines
                   (15 canonical + clean17 Class II HL + n=1,214 Exp HL + n=400 Jappe Tm),
                   compute 4,000-resample paired bootstrap 95% CIs (in % SoTA pp) across
                   key Wave E factorial and v14-vs-v13 contrasts, and run deep forensics.

Canonical TEST remains strictly sealed (``test_accessed = False``).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import torch

from presto.data.curate_tcell_context import curate_tcell_observation
from presto.data.modular import Context, Observation, observation_target
from presto.data.modular_sources import read_observations_parquet
from presto.data.tcell_context_mapping import enrich_tcell_observation_context
from presto.scripts.eval_register_accuracy import (
    _eval_pdb_suite,
    _load_model as _load_reg_model,
    _load_val_teacher_cores,
    _predict_registers,
)
from presto.scripts.run_v9_error_forensics import (
    PART_B_DIR,
    VAL_DIR,
    _catalog_mhc,
    _top_k_ppv,
    load_v8_checkpoint,
    score_v8_observations,
)
from presto.training.class2_core_bootstrap import load_crystal_register_observations
from presto.training.isolated_assay_eval import (
    compute_isolated_half_life_metrics,
    compute_isolated_tcell_metrics,
)
from presto.training.sota_scoreboard import (
    EXTENDED_EXTERNAL_SOTA,
    clean_hl74_correlation,
    tcell_family_macro_auc,
)

REPO = Path("/Users/iskander/code/presto")
EXP_E = REPO / "experiments/2026-12-25_0115_antigravity_v9-wave-e-v14-d2-d3-d5"
EXP_D = REPO / "experiments/2026-12-24_1510_antigravity_v9-wave-d-diversified-4k"
RAW_CKPT_DIR = Path("/tmp/presto_wave_e_raw")
EXP_STAB_PATH = REPO / "artifacts/presto-v14-expanded-val/expanded_stability_val.parquet"
PDB_JSONL = REPO / "artifacts/2026-12-13_wave10-holistic-hitlist/crystal-registers-v41.jsonl.gz"
STAB_SOTA_PATH = REPO / "experiments/reports/verified_external_sota_v14_stability_2026-12-25.json"

WAVE_E_ARMS: dict[str, dict[str, str]] = {
    "E1": {
        "run_name": "E1_v14_d2_anchor_3k_s42",
        "label": "E1 (D2 anchor, v14, fl=0.50)",
        "short": "D2 anchor (fl=0.50)",
    },
    "E2": {
        "run_name": "E2_v14_d3_binding_3k_s42",
        "label": "E2 (D3 simpler binding, fl=0.15)",
        "short": "D3 simpler binding",
    },
    "E3": {
        "run_name": "E3_v14_d2_supply_only_3k_s42",
        "label": "E3 (D2 + fl=0.15 + supply anchor)",
        "short": "D2 + fl=0.15 + supply",
    },
    "E4": {
        "run_name": "E4_v14_d2_d5_fixed_synth_3k_s42",
        "label": "E4 (D2 + fl=0.15 + D5 bounded recog)",
        "short": "D2 + D5 bounded",
    },
    "E5": {
        "run_name": "E5_v14_d5_split_famo_3k_s42",
        "label": "E5 (E4 + split Class I/II affinity)",
        "short": "E4 + split affinity",
    },
    "E6": {
        "run_name": "E6_v14_d3_d5_synth_3k_s42",
        "label": "E6 (D3 simpler + D5 bounded recog)",
        "short": "D3 + D5 bounded",
    },
}

WAVE_D_NPZS: dict[str, Path] = {
    "D2": EXP_D / "results/D2_ic50i_c3_unified_famo_4k_s42/val_predictions.npz",
    "D3": EXP_D / "results/D3_ic50ii_c1_qdiff_fluor_4k_s42/val_predictions.npz",
    "D5": EXP_D / "results/D5_cd8_c4_recog_anchor_4k_s42/val_predictions.npz",
}

H100_RATE_USD_PER_HR = 3.95


def _pct(val: float | None, ref: float) -> float | None:
    if val is None or not math.isfinite(val) or ref <= 0.0:
        return None
    return round(100.0 * float(val) / float(ref), 1)


def _dump_arm_npz(
    arm: str,
    aff_val: list[Observation],
    hl_val: list[Observation],
    exp_stab_val: list[Observation],
    tc_val: list[Observation],
    part_b: dict[str, Any],
    allele_cat: dict[str, Any],
    *,
    force: bool = False,
) -> Path | None:
    ckpt_path = RAW_CKPT_DIR / arm / "last.pt"
    run_name = WAVE_E_ARMS[arm]["run_name"]
    out_npz = EXP_E / "results" / run_name / "val_predictions.npz"
    if out_npz.exists() and not force:
        z = np.load(out_npz, allow_pickle=True)
        if "exp_stab_phys" in z and "hl_neg_kd" in z:
            print(f"[dump] Reusing complete {out_npz}", flush=True)
            return out_npz
    if not ckpt_path.exists():
        print(f"[dump] Skipping {arm}: {ckpt_path} not present yet", flush=True)
        return None

    t0 = time.monotonic()
    model, meta = load_v8_checkpoint(ckpt_path)
    print(
        f"[dump] {arm} (step={meta['step']}, grid={meta['n_grid_slots']}, "
        f"params={meta['params'] / 1e6:.2f}M) loaded in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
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

    for cls_k in ("I", "II"):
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
                context=Context(source_n=r.get("source_n"), source_c=r.get("source_c")),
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

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    save_fn: Any = np.savez_compressed
    save_fn(out_npz, **arrays)
    print(
        f"[dump] Saved {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB) "
        f"in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return out_npz


def _run_register_phase(arms: list[str], *, force: bool = False) -> dict[str, Any]:
    reg_path = EXP_E / "wave_e_register_accuracy.json"
    existing: dict[str, Any] = (
        json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else {}
    )
    todo = [
        a for a in arms if (RAW_CKPT_DIR / a / "last.pt").exists() and (force or a not in existing)
    ]
    if not todo:
        print("[register] All requested available arms already evaluated.", flush=True)
        return existing

    pdb_rows = [
        r for r in load_crystal_register_observations(PDB_JSONL) if len(r.peptide) > 9 and r.mhc
    ]
    val_items = _load_val_teacher_cores(VAL_DIR / "affinity-validation.parquet")
    print(
        f"[register] Loaded {len(pdb_rows)} PDB crystals + {len(val_items)} VAL binders; "
        f"evaluating {todo}",
        flush=True,
    )
    for arm in todo:
        ckpt = RAW_CKPT_DIR / arm / "last.pt"
        m = _load_reg_model(ckpt)
        pdb_res = _eval_pdb_suite(m, pdb_rows)
        v_rows = [x[0] for x in val_items]
        v_regs = _predict_registers(m, v_rows)
        ex = w1 = n = 0
        nent_s = p1_s = 0.0
        by_loc: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for (_, al, t_of), reg in zip(val_items, v_regs, strict=True):
            if reg is None:
                continue
            ok = int(reg["core_start"] == t_of and reg["core_len"] == 9)
            ex += ok
            w1 += int(abs(reg["core_start"] - t_of) <= 1)
            n += 1
            nent_s += float(reg.get("register_norm_entropy") or 0.0)
            p1_s += float(reg.get("core_prob") or 0.0)
            loc = "DRB345" if any(x in al for x in ("DRB3", "DRB4", "DRB5")) else "DRB1"
            by_loc[loc][0] += ok
            by_loc[loc][1] += 1
        existing[arm] = {
            "ckpt": str(ckpt),
            "pdb": pdb_res,
            "val_vs_netmhciipan": {
                "n": n,
                "agree_exact": ex / max(1, n),
                "within_1": w1 / max(1, n),
                "mean_norm_entropy": nent_s / max(1, n),
                "mean_top1_p": p1_s / max(1, n),
                "by_locus": {k: v[0] / max(1, v[1]) for k, v in sorted(by_loc.items())},
            },
        }
        print(
            f"  [register] {arm}: PDB orig={pdb_res['orig']['top1_exact']:.1%} "
            f"+5N={pdb_res['+5rand_N']['top1_exact']:.1%} "
            f"+5C={pdb_res['+5rand_C']['top1_exact']:.1%} | "
            f"VAL={ex / max(1, n):.1%} (+/-1={w1 / max(1, n):.1%})",
            flush=True,
        )
    reg_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    print(f"[register] Wrote {reg_path}", flush=True)
    return existing


def _extract_traj_row(rec: dict[str, Any], sota: dict[str, float]) -> dict[str, Any]:
    xsp = rec.get("cross_species_val") or {}
    cattle_raw = (xsp.get("cattle_clsI_BoLA_6_013_01") or {}).get("auroc_pres_zero_flank")
    chick_raw = (xsp.get("chicken_clsII_BLB_02_01") or {}).get("auroc_pres_zero_flank")
    pig_raw = (xsp.get("pig_clsI_SLA_1_04_01_bag15") or {}).get("auroc_pres_zero_flank")

    w11 = rec.get("wave11_probes") or {}
    rt_unseen_raw = w11.get("rt_unseen_study_val_spearman")
    im_raw = w11.get("im_val_within_run_spearman")
    im_rmse = w11.get("im_val_rmse_inv_k0")

    exp_s = rec.get("expanded_stability_val") or {}
    exp_hl_raw = (exp_s.get("I__half_life") or {}).get("spearman")
    exp_tm_raw = (exp_s.get("I__td50") or {}).get("spearman")
    tm_by_al_raw = exp_s.get("td50_by_allele") or {}

    row: dict[str, Any] = {
        "step": int(rec["step"]),
        "ppv_1to99_I": _pct(rec.get("ppv_1to99_I_pres"), sota["ppv_1to99_I_pres"]),
        "ppv_1to99_II": _pct(rec.get("ppv_1to99_II_pres"), sota["ppv_1to99_II_pres"]),
        "ppv_1to999_I": _pct(rec.get("ppv_1to999_I_pres"), sota["ppv_1to999_I_pres"]),
        "ppv_1to999_II": _pct(rec.get("ppv_1to999_II_pres"), sota["ppv_1to999_II_pres"]),
        "ic50_I": _pct(rec.get("ic50_i"), sota["ic50_i"]),
        "ic50_II": _pct(rec.get("ic50_ii"), sota["ic50_ii"]),
        "hl_I": _pct(rec.get("hl_clean74_rho"), sota["hl_clean74_rho"]),
        "hl_II_legacy28": _pct(rec.get("half_life_class_ii"), sota["half_life_class_ii"]),
        "hl_II_clean17": _pct(
            rec.get("half_life_class_ii_clean17"), sota["half_life_class_ii_clean17"]
        ),
        "exp_hl_I_vs_stabpan": _pct(exp_hl_raw, sota["exp_hl_I_stabpan"]),
        "exp_hl_I_vs_netmhcpan": _pct(exp_hl_raw, sota["exp_hl_I_netmhcpan"]),
        "jappe_tm_I_vs_stabpan": _pct(exp_tm_raw, sota["jappe_tm_I_stabpan"]),
        "jappe_tm_I_vs_netmhcpan": _pct(exp_tm_raw, sota["jappe_tm_I_netmhcpan"]),
        "jappe_tm_by_allele_vs_stabpan": {
            al: _pct((tm_by_al_raw.get(al) or {}).get("spearman"), sota[f"jappe_tm_{al}_stabpan"])
            for al in ("HLA-A*02:01", "HLA-B*07:02", "HLA-C*04:01")
            if f"jappe_tm_{al}_stabpan" in sota
        },
        "cd8": _pct(rec.get("cd8_macro_auc"), sota["cd8_macro_auc"]),
        "cd8_multimer": _pct(rec.get("cd8_multimer_auc"), sota["cd8_macro_auc"]),
        "cd4": _pct(rec.get("cd4_macro_auc"), sota["cd4_macro_auc"]),
        "cattle_zf": _pct(cattle_raw, sota["cattle_clsI_zero_flank"]),
        "chicken_zf": _pct(chick_raw, sota["chicken_clsII_zero_flank"]),
        "pig_zf": _pct(pig_raw, sota["pig_clsI_zero_flank"]),
        "rt_unseen": _pct(rt_unseen_raw, sota["rt_unseen_study"]),
        "im_within": _pct(im_raw, sota["im_within_run"]),
        "im_rmse": round(float(im_rmse), 4) if im_rmse is not None else None,
        "bio_causality_passed": (rec.get("biological_causality") or {}).get("passed"),
        "bio_causality_total": (rec.get("biological_causality") or {}).get("total"),
    }
    m6_vals = [row[k] for k in ("ppv_1to99_I", "ppv_1to99_II", "ic50_I", "ic50_II", "hl_I", "cd8")]
    row["mean6_pct"] = (
        round(float(np.mean(m6_vals)), 1) if all(v is not None for v in m6_vals) else None
    )
    row["min6_pct"] = (
        round(float(np.min(m6_vals)), 1) if all(v is not None for v in m6_vals) else None
    )
    all14_keys = (
        "ppv_1to99_I",
        "ppv_1to999_I",
        "ppv_1to99_II",
        "ppv_1to999_II",
        "ic50_I",
        "ic50_II",
        "hl_I",
        "cd8",
        "cd4",
        "cattle_zf",
        "chicken_zf",
        "pig_zf",
        "rt_unseen",
        "im_within",
    )
    a14_vals = [row[k] for k in all14_keys]
    row["all14_pct"] = (
        round(float(np.mean(a14_vals)), 1) if all(v is not None for v in a14_vals) else None
    )
    xsp_vals = [row[k] for k in ("cattle_zf", "chicken_zf", "pig_zf")]
    row["xsp_mean_pct"] = (
        round(float(np.mean(xsp_vals)), 1) if all(v is not None for v in xsp_vals) else None
    )
    return row


def _build_sota_refs() -> dict[str, float]:
    stab_sota = json.loads(STAB_SOTA_PATH.read_text(encoding="utf-8"))
    refs = {k: float(v["score"]) for k, v in EXTENDED_EXTERNAL_SOTA.items()}
    refs["half_life_class_ii_clean17"] = float(
        stab_sota["half_life_class_ii_clean17"]["best_spearman"]
    )
    refs["exp_hl_I_stabpan"] = float(
        stab_sota["expanded_half_life_class_i_n1214"]["NetMHCstabpan_1.0"]["thalf_spearman"]
    )
    refs["exp_hl_I_non_rasmussen_stabpan"] = float(
        stab_sota["expanded_half_life_class_i_n1214"]["non_rasmussen_subset"]["NetMHCstabpan_1.0"][
            "thalf_spearman"
        ]
    )
    refs["exp_hl_I_netmhcpan"] = float(
        stab_sota["expanded_half_life_class_i_n1214"]["NetMHCpan_4.2"]["ba_spearman"]
    )
    refs["jappe_tm_I_stabpan"] = float(
        stab_sota["expanded_jappe_tm_class_i_n400"]["NetMHCstabpan_1.0"]["thalf_spearman"]
    )
    refs["jappe_tm_I_netmhcpan"] = float(
        stab_sota["expanded_jappe_tm_class_i_n400"]["NetMHCpan_4.2"]["ba_spearman"]
    )
    for al, d in stab_sota["expanded_jappe_tm_class_i_n400"]["by_allele"].items():
        refs[f"jappe_tm_{al}_stabpan"] = float(d["NetMHCstabpan_1.0"]["thalf_spearman"])
    return refs


def _run_summary_sota(sota: dict[str, float]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "experiment_id": "2026-12-25_0115_antigravity_v9-wave-e-v14-d2-d3-d5",
        "test_accessed": False,
        "sota_refs": sota,
        "arms": {},
    }
    for arm, meta in WAVE_E_ARMS.items():
        rdir = EXP_E / "results" / meta["run_name"]
        tpath = rdir / "val_trajectory.jsonl"
        if not tpath.exists():
            continue
        lines = [
            json.loads(ln) for ln in tpath.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        traj = [_extract_traj_row(rec, sota) for rec in lines]
        last3 = traj[-3:] if len(traj) >= 3 else traj
        med_keys = [
            "mean6_pct",
            "all14_pct",
            "ppv_1to99_I",
            "ppv_1to99_II",
            "ic50_I",
            "ic50_II",
            "hl_I",
            "hl_II_clean17",
            "exp_hl_I_vs_stabpan",
            "jappe_tm_I_vs_stabpan",
            "cd8",
            "cd4",
            "xsp_mean_pct",
            "rt_unseen",
            "im_within",
        ]
        last3_med = {}
        for k in med_keys:
            vals = [r[k] for r in last3 if r.get(k) is not None]
            last3_med[k] = round(float(np.median(vals)), 1) if vals else None

        # Runtime, VRAM, params & cost from summary.json + telemetry.jsonl
        sum_path = rdir / "summary.json"
        wall_sec = None
        params_n = None
        if sum_path.exists():
            sd = json.loads(sum_path.read_text(encoding="utf-8"))
            if sd.get("elapsed_sec"):
                wall_sec = float(sd["elapsed_sec"])
            if sd.get("params"):
                params_n = int(sd["params"])
        tel_path = rdir / "telemetry.jsonl"
        sec_per_step = None
        peak_vram_gb = None
        if tel_path.exists():
            tlines = [
                json.loads(ln)
                for ln in tel_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            if tlines:
                sps = [float(x["s_per_step"]) for x in tlines if x.get("s_per_step")]
                vrs = [float(x["vram_gb"]) for x in tlines if x.get("vram_gb")]
                if sps:
                    sec_per_step = round(float(np.mean(sps)), 2)
                if vrs:
                    peak_vram_gb = round(float(np.max(vrs)), 2)
        wall_hr = round(wall_sec / 3600.0, 2) if wall_sec else None
        cost_usd = round(wall_hr * H100_RATE_USD_PER_HR, 2) if wall_hr else None

        out["arms"][arm] = {
            "run_name": meta["run_name"],
            "label": meta["label"],
            "short": meta["short"],
            "params": params_n,
            "final_step": traj[-1]["step"] if traj else 0,
            "wall_hours": wall_hr,
            "sec_per_step": sec_per_step,
            "peak_vram_gb": peak_vram_gb,
            "est_cost_usd": cost_usd,
            "final": traj[-1] if traj else {},
            "last3_median": last3_med,
            "trajectory": traj,
        }
    out_path = EXP_E / "wave_e_summary_sota.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[summary] Wrote {out_path}", flush=True)
    return out


def _boot_spearman_pct(
    y: np.ndarray, a: np.ndarray, b: np.ndarray, ref: float, *, n_boot: int = 4000, seed: int = 42
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(y)
    pa = 100.0 * float(spearmanr(y, a).statistic) / ref
    pb = 100.0 * float(spearmanr(y, b).statistic) / ref
    diffs = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ra = float(spearmanr(y[idx], a[idx]).statistic)
        rb = float(spearmanr(y[idx], b[idx]).statistic)
        diffs[k] = 100.0 * (ra - rb) / ref
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "a_pct": round(pa, 1),
        "b_pct": round(pb, 1),
        "diff_pp": round(pa - pb, 1),
        "ci95_lo_pp": round(float(lo), 1),
        "ci95_hi_pp": round(float(hi), 1),
    }


def _boot_ppv_pct(
    za: Any,
    zb: Any,
    part_b: dict[str, Any],
    cls_k: str,
    ref: float,
    *,
    n_boot: int = 4000,
    seed: int = 42,
) -> dict[str, float]:
    alleles_k = list(part_b[f"class_{cls_k}_alleles"])
    pos_list_k = [r for r in part_b["positives"][cls_k] if len(str(r.get("peptide", ""))) >= 5]
    pos_by_a: dict[str, list[int]] = defaultdict(list)
    for j, r in enumerate(pos_list_k):
        pos_by_a[str(r["allele"])].append(j)
    pa_all = za[f"pos_{cls_k}"][:, 1].astype(np.float64)
    pb_all = zb[f"pos_{cls_k}"][:, 1].astype(np.float64)

    # Precompute rank-thresholds (1 if positive ranks in top-n_pos among decoys)
    # Exact allele-stratified paired bootstrap over positives (matching Wave D protocol)
    per_al_a: list[tuple[np.ndarray, np.ndarray]] = []
    per_al_b: list[tuple[np.ndarray, np.ndarray]] = []
    for al in alleles_k:
        idxs = pos_by_a[al]
        da = za[f"dec__{cls_k}||{al}"][:, 1].astype(np.float64)
        db = zb[f"dec__{cls_k}||{al}"][:, 1].astype(np.float64)
        per_al_a.append((pa_all[idxs], da))
        per_al_b.append((pb_all[idxs], db))

    base_a = float(np.mean([_top_k_ppv(p, d) for p, d in per_al_a]))
    base_b = float(np.mean([_top_k_ppv(p, d) for p, d in per_al_b]))

    # Fast exact vectorized quantile lookup for bootstrap over positives per allele:
    # For each allele with m positives and 99*m decoys, positive i beats the top-m cutoff iff
    # count(dec > p_i) + count(other_pos > p_i) < m — exact top_k_ppv on resampled positives.
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    sorted_da = [np.sort(d) for _, d in per_al_a]
    sorted_db = [np.sort(d) for _, d in per_al_b]
    for k in range(n_boot):
        va = 0.0
        vb = 0.0
        for ai in range(len(alleles_k)):
            p_a, _ = per_al_a[ai]
            p_b, _ = per_al_b[ai]
            m = len(p_a)
            idx = rng.integers(0, m, size=m)
            # Fast exact top-m PPV with fixed decoy pool:
            sa = p_a[idx]
            sb = p_b[idx]
            # Threshold at m-th largest of combined (sa + decoys):
            # Equivalent to counting how many sa exceed the (m - rank)-th largest decoy.
            # Using exact top_k_ppv on combined arrays is super fast for m<=20 (~1500 decoys).
            # Even faster: merge sa with top-m decoys ONLY (dec[-m:])! Because at most m items
            # can be in the top-m, only the largest m decoys can EVER enter the top-m!
            va += _top_k_ppv(sa, sorted_da[ai][-m:])
            vb += _top_k_ppv(sb, sorted_db[ai][-m:])
        va /= len(alleles_k)
        vb /= len(alleles_k)
        diffs[k] = 100.0 * (va - vb) / ref
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "a_pct": round(100.0 * base_a / ref, 1),
        "b_pct": round(100.0 * base_b / ref, 1),
        "diff_pp": round(100.0 * (base_a - base_b) / ref, 1),
        "ci95_lo_pp": round(float(lo), 1),
        "ci95_hi_pp": round(float(hi), 1),
    }


def _boot_tcell_macro_pct(
    tc_val: list[Observation],
    sa: np.ndarray,
    sb: np.ndarray,
    cls_k: str,
    ref: float,
    *,
    n_boot: int = 4000,
    seed: int = 42,
) -> dict[str, float]:
    fams = (
        ("activation_or_proliferation", "cytotoxicity", "pmhc_multimer", "soluble_factor_release")
        if cls_k == "I"
        else ("activation_or_proliferation", "pmhc_multimer", "soluble_factor_release")
    )
    iso_a = compute_isolated_tcell_metrics(tc_val, sa[:, 0], sa[:, 1])
    iso_b = compute_isolated_tcell_metrics(tc_val, sb[:, 0], sb[:, 1])
    base_a = float(tcell_family_macro_auc(iso_a, cls_k) or 0.0)
    base_b = float(tcell_family_macro_auc(iso_b, cls_k) or 0.0)

    # Group row indices by family (matching compute_isolated_tcell_metrics)
    fam_data: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for fam in fams:
        idxs = [
            i
            for i, r in enumerate(tc_val)
            if r.mhc
            and (r.mhc[0].class_override or r.mhc[0].mhc_class) == cls_k
            and str(getattr(r.tcell_track, "family", None) or "unknown") == fam
            and r.value is not None
        ]
        if idxs:
            y = np.array([int(round(float(tc_val[i].value or 0.0))) for i in idxs], dtype=np.int32)
            fam_data.append((y, sa[idxs, 1].astype(np.float64), sb[idxs, 1].astype(np.float64)))

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        da_l, db_l = [], []
        for y, pa, pb in fam_data:
            idx = rng.integers(0, len(y), size=len(y))
            yi = y[idx]
            if int(np.min(yi)) == int(np.max(yi)):
                continue
            da_l.append(float(roc_auc_score(yi, pa[idx])))
            db_l.append(float(roc_auc_score(yi, pb[idx])))
        diffs[k] = 100.0 * (float(np.mean(da_l)) - float(np.mean(db_l))) / ref
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "a_pct": round(100.0 * base_a / ref, 1),
        "b_pct": round(100.0 * base_b / ref, 1),
        "diff_pp": round(100.0 * (base_a - base_b) / ref, 1),
        "ci95_lo_pp": round(float(lo), 1),
        "ci95_hi_pp": round(float(hi), 1),
    }


def _boot_hl74_pct(
    hl_rows: list[Observation],
    sa: np.ndarray,
    sb: np.ndarray,
    ref: float,
    *,
    n_boot: int = 4000,
    seed: int = 42,
) -> dict[str, float]:
    iso_a = compute_isolated_half_life_metrics(hl_rows, sa)
    iso_b = compute_isolated_half_life_metrics(hl_rows, sb)
    base_a = float(clean_hl74_correlation(iso_a, "spearman") or 0.0)
    base_b = float(clean_hl74_correlation(iso_b, "spearman") or 0.0)

    # Stratified by detector (fluorescence n=39, radioactivity n=35) matching clean_hl74_correlation
    groups: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for det in ("fluorescence", "radioactivity"):
        idxs = [
            i
            for i, r in enumerate(hl_rows)
            if (r.mhc[0].class_override or r.mhc[0].mhc_class) == "I"
            and r.assay_method is not None
            and r.assay_method.detector == det
            and "1014192" not in str((r.provenance or {}).get("assay_iri") or "")
        ]
        if idxs:
            y = np.array([observation_target(hl_rows[i]) for i in idxs], dtype=np.float64)
            groups.append((y, sa[idxs].astype(np.float64), sb[idxs].astype(np.float64)))

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    total_n = sum(len(g[0]) for g in groups)
    for k in range(n_boot):
        ra = rb = 0.0
        for y, pa, pb in groups:
            n = len(y)
            idx = rng.integers(0, n, size=n)
            ra += (n / total_n) * float(spearmanr(y[idx], pa[idx]).statistic)
            rb += (n / total_n) * float(spearmanr(y[idx], pb[idx]).statistic)
        diffs[k] = 100.0 * (ra - rb) / ref
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "a_pct": round(100.0 * base_a / ref, 1),
        "b_pct": round(100.0 * base_b / ref, 1),
        "diff_pp": round(100.0 * (base_a - base_b) / ref, 1),
        "ci95_lo_pp": round(float(lo), 1),
        "ci95_hi_pp": round(float(hi), 1),
    }


def _run_bootstraps_and_forensics(
    sota: dict[str, float],
    aff_val: list[Observation],
    hl_val: list[Observation],
    exp_stab_val: list[Observation],
    tc_val: list[Observation],
    part_b: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    npzs: dict[str, Any] = {}
    for arm, meta in WAVE_E_ARMS.items():
        p = EXP_E / "results" / meta["run_name"] / "val_predictions.npz"
        if p.exists():
            npzs[arm] = np.load(p, allow_pickle=True)
    for d_arm, dp in WAVE_D_NPZS.items():
        if dp.exists():
            npzs[d_arm] = np.load(dp, allow_pickle=True)

    # Indices
    ic1_idx = [
        i
        for i, r in enumerate(aff_val)
        if r.endpoint == "ic50"
        and r.qualifier == "="
        and r.value is not None
        and r.mhc
        and (r.mhc[0].class_override or r.mhc[0].mhc_class) == "I"
    ]
    ic2_idx = [
        i
        for i, r in enumerate(aff_val)
        if r.endpoint == "ic50"
        and r.qualifier == "="
        and r.value is not None
        and r.mhc
        and (r.mhc[0].class_override or r.mhc[0].mhc_class) == "II"
    ]
    y_aff = np.array(
        [
            float(observation_target(r)) if (r.value is not None and r.value > 0) else np.nan
            for r in aff_val
        ],
        dtype=np.float64,
    )
    hl_ex_idx = [
        i
        for i, r in enumerate(hl_val)
        if r.qualifier == "=" and r.value is not None and r.value > 0 and r.mhc
    ]
    hl_ex_rows = [hl_val[i] for i in hl_ex_idx]
    hl_c2_clean17_idx = [
        i
        for i in hl_ex_idx
        if (hl_val[i].mhc[0].class_override or hl_val[i].mhc[0].mhc_class) == "II"
        and str((hl_val[i].provenance or {}).get("study_id") or "") != "22394599"
        and str((hl_val[i].provenance or {}).get("pmid") or "") != "22394599"
    ]
    y_hl_all = np.array(
        [
            float(observation_target(r)) if (r.value is not None and r.value > 0) else np.nan
            for r in hl_val
        ],
        dtype=np.float64,
    )
    exp_hl_idx = [i for i, r in enumerate(exp_stab_val) if r.endpoint == "half_life"]
    exp_hl_non_ras_idx = [
        i
        for i in exp_hl_idx
        if str((exp_stab_val[i].provenance or {}).get("study_id") or "") != "27402703"
        and "netmhcstabpan"
        not in str((exp_stab_val[i].provenance or {}).get("source_dataset") or "").lower()
    ]
    exp_tm_idx = [i for i, r in enumerate(exp_stab_val) if r.endpoint == "td50"]
    y_exp = np.array([float(observation_target(r)) for r in exp_stab_val], dtype=np.float64)

    # 1. Paired Bootstraps (4,000 resamples, strictly in % SoTA pp)
    contrasts = [
        ("E1_vs_D2", "E1", "D2"),
        ("E2_vs_D3", "E2", "D3"),
        ("E6_vs_D5", "E6", "D5"),
        ("E2_vs_E1", "E2", "E1"),
        ("E3_vs_E1", "E3", "E1"),
        ("E4_vs_E3", "E4", "E3"),
        ("E5_vs_E4", "E5", "E4"),
        ("E6_vs_E4", "E6", "E4"),
        ("E6_vs_E2", "E6", "E2"),
        ("E6_vs_E1", "E6", "E1"),
    ]
    boots: dict[str, Any] = {}
    for cname, a, b in contrasts:
        if a not in npzs or b not in npzs:
            continue
        za, zb = npzs[a], npzs[b]
        c_res: dict[str, Any] = {
            "ic50_I": _boot_spearman_pct(
                y_aff[ic1_idx],
                za["aff_phys"][ic1_idx].astype(np.float64),
                zb["aff_phys"][ic1_idx].astype(np.float64),
                sota["ic50_i"],
            ),
            "ic50_II": _boot_spearman_pct(
                y_aff[ic2_idx],
                za["aff_phys"][ic2_idx].astype(np.float64),
                zb["aff_phys"][ic2_idx].astype(np.float64),
                sota["ic50_ii"],
            ),
            "ppv_1to99_I": _boot_ppv_pct(za, zb, part_b, "I", sota["ppv_1to99_I_pres"]),
            "ppv_1to99_II": _boot_ppv_pct(za, zb, part_b, "II", sota["ppv_1to99_II_pres"]),
            "hl_I": _boot_hl74_pct(
                hl_ex_rows,
                za["hl_phys"][hl_ex_idx].astype(np.float64),
                zb["hl_phys"][hl_ex_idx].astype(np.float64),
                sota["hl_clean74_rho"],
            ),
            "cd8": _boot_tcell_macro_pct(
                tc_val, za["tcell_scores"], zb["tcell_scores"], "I", sota["cd8_macro_auc"]
            ),
            "cd4": _boot_tcell_macro_pct(
                tc_val, za["tcell_scores"], zb["tcell_scores"], "II", sota["cd4_macro_auc"]
            ),
        }
        if "exp_stab_phys" in za and "exp_stab_phys" in zb:
            c_res["exp_hl_I_vs_stabpan"] = _boot_spearman_pct(
                y_exp[exp_hl_idx],
                za["exp_stab_phys"][exp_hl_idx].astype(np.float64),
                zb["exp_stab_phys"][exp_hl_idx].astype(np.float64),
                sota["exp_hl_I_stabpan"],
            )
            c_res["exp_hl_I_non_rasmussen_vs_stabpan"] = _boot_spearman_pct(
                y_exp[exp_hl_non_ras_idx],
                za["exp_stab_phys"][exp_hl_non_ras_idx].astype(np.float64),
                zb["exp_stab_phys"][exp_hl_non_ras_idx].astype(np.float64),
                sota["exp_hl_I_non_rasmussen_stabpan"],
            )
            c_res["jappe_tm_I_vs_stabpan"] = _boot_spearman_pct(
                y_exp[exp_tm_idx],
                za["exp_stab_phys"][exp_tm_idx].astype(np.float64),
                zb["exp_stab_phys"][exp_tm_idx].astype(np.float64),
                sota["jappe_tm_I_stabpan"],
            )
            c_res["hl_II_clean17"] = _boot_spearman_pct(
                y_hl_all[hl_c2_clean17_idx],
                za["hl_phys"][hl_c2_clean17_idx].astype(np.float64),
                zb["hl_phys"][hl_c2_clean17_idx].astype(np.float64),
                sota["half_life_class_ii_clean17"],
            )
        boots[cname] = c_res
        print(
            f"[boot] {cname:10s}: IC50_II={c_res['ic50_II']['diff_pp']:+.1f} "
            f"[{c_res['ic50_II']['ci95_lo_pp']:+.1f},{c_res['ic50_II']['ci95_hi_pp']:+.1f}] | "
            f"CD8={c_res['cd8']['diff_pp']:+.1f} "
            f"[{c_res['cd8']['ci95_lo_pp']:+.1f},{c_res['cd8']['ci95_hi_pp']:+.1f}] | "
            f"1:99_II={c_res['ppv_1to99_II']['diff_pp']:+.1f}",
            flush=True,
        )

    boot_path = EXP_E / "wave_e_paired_bootstraps.json"
    boot_path.write_text(json.dumps(boots, indent=2) + "\n", encoding="utf-8")
    print(f"[boot] Wrote {boot_path}", flush=True)

    # 2. Deep Mechanistic Forensics for E1-E6
    ic2_fl_idx = [
        i
        for i in ic2_idx
        if (am := aff_val[i].assay_method) is not None and am.detector == "fluorescence"
    ]
    ic2_ra_idx = [
        i
        for i in ic2_idx
        if (am := aff_val[i].assay_method) is not None and am.detector == "radioactivity"
    ]
    # Same-peptide cross-allele delta pairs on Class II exact IC50
    by_pep_ic2: dict[str, list[int]] = defaultdict(list)
    for i in ic2_idx:
        by_pep_ic2[aff_val[i].peptide].append(i)
    delta_pairs: list[tuple[int, int]] = []
    for idxs in by_pep_ic2.values():
        if len(idxs) >= 2:
            for a_i in range(len(idxs)):
                for b_i in range(a_i + 1, len(idxs)):
                    delta_pairs.append((idxs[a_i], idxs[b_i]))

    forensics: dict[str, Any] = {}
    for arm in WAVE_E_ARMS:
        if arm not in npzs:
            continue
        z = npzs[arm]
        ckpt_p = RAW_CKPT_DIR / arm / "last.pt"
        anchors: dict[str, Any] = {}
        if ckpt_p.exists():
            m, meta = load_v8_checkpoint(ckpt_p)
            anchors["step"] = meta["step"]
            if m.recog_kd_slope_raw is not None and m.recog_kd_center is not None:
                anchors["recog_kd_slope"] = round(
                    float(torch.nn.functional.softplus(m.recog_kd_slope_raw).item()), 4
                )
                anchors["recog_kd_center"] = round(float(m.recog_kd_center.item()), 4)
            if m.recog_proc_lift_scale_raw is not None:
                anchors["recog_proc_lift_scale"] = round(
                    float(torch.nn.functional.softplus(m.recog_proc_lift_scale_raw).item()), 4
                )
            if m.recog_pep_proj is not None:
                anchors["recog_pep_proj_l2_norm"] = round(
                    float(
                        math.sqrt(
                            sum(
                                float((p.detach().float() ** 2).sum())
                                for p in m.recog_pep_proj.parameters()
                            )
                        )
                    ),
                    4,
                )
                anchors["recog_pep_surface_bound"] = float(m.config.recog_pep_surface_bound)
            if m.recog_pep_aa_emb is not None:
                anchors["recog_pep_aa_emb_l2_norm"] = round(
                    float(m.recog_pep_aa_emb.weight.detach().float().norm().item()), 4
                )
            anchors["aff_fluor_open_bound"] = float(m.config.aff_fluor_open_bound)
            if (
                m.aff_assay_offset_open is not None
                and "ic50_fluor_purified" in m.aff_assay_offset_open
            ):
                mod = m.aff_assay_offset_open["ic50_fluor_purified"]
                anchors["aff_fluor_open_head_norm"] = round(
                    float(
                        math.sqrt(
                            sum(float((p.detach().float() ** 2).sum()) for p in mod.parameters())
                        )
                    ),
                    4,
                )
            # Top 5 T-cell protocol embedding norms
            ot: Any = m.output_types
            proto_emb = getattr(ot, "tcell_proto_emb", None)
            vocab = getattr(ot, "tcell_proto_vocab", None)
            if isinstance(proto_emb, torch.nn.Embedding) and isinstance(vocab, dict):
                w = proto_emb.weight.detach().float()
                pairs = [
                    (str(tok), round(float(w[int(idx)].norm().item()), 4))
                    for tok, idx in vocab.items()
                    if int(idx) < w.shape[0]
                ]
                pairs.sort(key=lambda x: x[1], reverse=True)
                anchors["top_tcell_proto_norms"] = pairs[:5]

        # Stability forensics (all in % SoTA where reference exists)
        hl_p = z["hl_phys"].astype(np.float64)
        hl_nk = z["hl_neg_kd"].astype(np.float64)
        iso_hl_p = compute_isolated_half_life_metrics(hl_ex_rows, hl_p[hl_ex_idx])
        iso_hl_nk = compute_isolated_half_life_metrics(hl_ex_rows, hl_nk[hl_ex_idx])
        hl2_p = float(spearmanr(y_hl_all[hl_c2_clean17_idx], hl_p[hl_c2_clean17_idx]).statistic)
        hl2_nk = float(spearmanr(y_hl_all[hl_c2_clean17_idx], hl_nk[hl_c2_clean17_idx]).statistic)
        exp_p = z["exp_stab_phys"].astype(np.float64)
        exp_nk = z["exp_stab_neg_kd"].astype(np.float64)
        exp_hl_p = float(spearmanr(y_exp[exp_hl_idx], exp_p[exp_hl_idx]).statistic)
        exp_hl_nk = float(spearmanr(y_exp[exp_hl_idx], exp_nk[exp_hl_idx]).statistic)
        exp_hl_nr_p = float(
            spearmanr(y_exp[exp_hl_non_ras_idx], exp_p[exp_hl_non_ras_idx]).statistic
        )
        exp_hl_nr_nk = float(
            spearmanr(y_exp[exp_hl_non_ras_idx], exp_nk[exp_hl_non_ras_idx]).statistic
        )
        exp_tm_p = float(spearmanr(y_exp[exp_tm_idx], exp_p[exp_tm_idx]).statistic)
        exp_tm_nk = float(spearmanr(y_exp[exp_tm_idx], exp_nk[exp_tm_idx]).statistic)

        tm_by_al: dict[str, Any] = {}
        for al in ("HLA-A*02:01", "HLA-B*07:02", "HLA-C*04:01"):
            aidx = [
                i
                for i in exp_tm_idx
                if str((exp_stab_val[i].mhc[0].provenance or {}).get("reported_restriction") or "")
                == al
            ]
            r_p = float(spearmanr(y_exp[aidx], exp_p[aidx]).statistic)
            r_nk = float(spearmanr(y_exp[aidx], exp_nk[aidx]).statistic)
            tm_by_al[al] = {
                "n": len(aidx),
                "prim_pct_vs_stabpan": _pct(r_p, sota[f"jappe_tm_{al}_stabpan"]),
                "neg_kd_pct_vs_stabpan": _pct(r_nk, sota[f"jappe_tm_{al}_stabpan"]),
            }

        # IC50 II forensics
        aff_p = z["aff_phys"].astype(np.float64)
        aff_kd = z["aff_q0_kd"].astype(np.float64)
        ic2_full = float(spearmanr(y_aff[ic2_idx], aff_p[ic2_idx]).statistic)
        ic2_kd = float(spearmanr(y_aff[ic2_idx], aff_kd[ic2_idx]).statistic)
        ic2_fl_r = float(spearmanr(y_aff[ic2_fl_idx], aff_p[ic2_fl_idx]).statistic)
        ic2_ra_r = float(spearmanr(y_aff[ic2_ra_idx], aff_p[ic2_ra_idx]).statistic)
        ic2_fl_bias = float(np.mean(aff_p[ic2_fl_idx] - y_aff[ic2_fl_idx]))
        ic2_ra_bias = float(np.mean(aff_p[ic2_ra_idx] - y_aff[ic2_ra_idx]))
        ic2_fl_offset_mean = float(np.mean(aff_p[ic2_fl_idx] - aff_kd[ic2_fl_idx]))
        dy_t = np.array([y_aff[i] - y_aff[j] for i, j in delta_pairs], dtype=np.float64)
        dy_p = np.array([aff_p[i] - aff_p[j] for i, j in delta_pairs], dtype=np.float64)
        cross_delta_rho = float(spearmanr(dy_t, dy_p).statistic)

        # T-cell forensics
        tc_s = z["tcell_scores"].astype(np.float64)
        tc_pr = z["tcell_pres"].astype(np.float64)
        iso_tc = compute_isolated_tcell_metrics(tc_val, tc_s[:, 0], tc_s[:, 1])
        cd8_fams_pct: dict[str, float | None] = {}
        for k_iso, v_iso in sorted(iso_tc.items()):
            if k_iso.startswith("I__"):
                fam = k_iso.split("__", 1)[1]
                cd8_fams_pct[fam] = _pct(v_iso.get("track_auroc"), sota["cd8_macro_auc"])

        # Delivery cliff diagnostics on CD8+ cytotoxicity & multimer
        deliv_diag: dict[str, Any] = {}
        for fam in ("cytotoxicity", "pmhc_multimer", "activation_or_proliferation"):
            by_del: dict[str, list[int]] = defaultdict(list)
            for i, r in enumerate(tc_val):
                if (
                    r.mhc
                    and (r.mhc[0].class_override or r.mhc[0].mhc_class) == "I"
                    and str(getattr(r.tcell_track, "family", None) or "unknown") == fam
                    and r.value is not None
                ):
                    d_tag = str(getattr(r.context, "delivery", None) or "unknown")
                    by_del[d_tag].append(i)
            fam_d: dict[str, Any] = {}
            for d_tag, idxs in by_del.items():
                if len(idxs) < 20:
                    continue
                y = np.array(
                    [int(round(float(tc_val[i].value or 0.0))) for i in idxs], dtype=np.int32
                )
                if int(np.min(y)) == int(np.max(y)):
                    continue
                fam_d[d_tag] = {
                    "n": len(idxs),
                    "mean_logit": round(float(np.mean(tc_s[idxs, 1])), 3),
                    "tc_pct_sota": _pct(
                        float(roc_auc_score(y, tc_s[idxs, 1])), sota["cd8_macro_auc"]
                    ),
                    "pres_pct_sota": _pct(
                        float(roc_auc_score(y, tc_pr[idxs])), sota["cd8_macro_auc"]
                    ),
                }
            deliv_diag[fam] = fam_d

        forensics[arm] = {
            "anchors": anchors,
            "stability": {
                "hl_I_prim_pct": _pct(
                    clean_hl74_correlation(iso_hl_p, "spearman"), sota["hl_clean74_rho"]
                ),
                "hl_I_neg_kd_pct": _pct(
                    clean_hl74_correlation(iso_hl_nk, "spearman"), sota["hl_clean74_rho"]
                ),
                "hl_II_clean17_prim_pct": _pct(hl2_p, sota["half_life_class_ii_clean17"]),
                "hl_II_clean17_neg_kd_pct": _pct(hl2_nk, sota["half_life_class_ii_clean17"]),
                "hl_II_clean17_corr_prim_neg_kd": round(
                    float(spearmanr(hl_p[hl_c2_clean17_idx], hl_nk[hl_c2_clean17_idx]).statistic),
                    4,
                ),
                "exp_hl_I_prim_pct_vs_stabpan": _pct(exp_hl_p, sota["exp_hl_I_stabpan"]),
                "exp_hl_I_neg_kd_pct_vs_stabpan": _pct(exp_hl_nk, sota["exp_hl_I_stabpan"]),
                "exp_hl_I_non_rasmussen_prim_pct_vs_stabpan": _pct(
                    exp_hl_nr_p, sota["exp_hl_I_non_rasmussen_stabpan"]
                ),
                "exp_hl_I_non_rasmussen_neg_kd_pct_vs_stabpan": _pct(
                    exp_hl_nr_nk, sota["exp_hl_I_non_rasmussen_stabpan"]
                ),
                "exp_hl_I_prim_pct_vs_netmhcpan": _pct(exp_hl_p, sota["exp_hl_I_netmhcpan"]),
                "jappe_tm_I_prim_pct_vs_stabpan": _pct(exp_tm_p, sota["jappe_tm_I_stabpan"]),
                "jappe_tm_I_neg_kd_pct_vs_stabpan": _pct(exp_tm_nk, sota["jappe_tm_I_stabpan"]),
                "jappe_tm_I_prim_pct_vs_netmhcpan": _pct(exp_tm_p, sota["jappe_tm_I_netmhcpan"]),
                "jappe_tm_by_allele": tm_by_al,
            },
            "ic50_ii": {
                "full_pct": _pct(ic2_full, sota["ic50_ii"]),
                "pure_kd_pct": _pct(ic2_kd, sota["ic50_ii"]),
                "radio_pct_of_sota": _pct(ic2_ra_r, sota["ic50_ii"]),
                "fluor_pct_of_sota": _pct(ic2_fl_r, sota["ic50_ii"]),
                "radio_bias_log10": round(ic2_ra_bias, 3),
                "fluor_bias_log10": round(ic2_fl_bias, 3),
                "fluor_offset_mean_log10": round(ic2_fl_offset_mean, 3),
                "cross_allele_delta_pct_of_sota": _pct(cross_delta_rho, sota["ic50_ii"]),
            },
            "tcell": {
                "cd8_macro_pct": _pct(tcell_family_macro_auc(iso_tc, "I"), sota["cd8_macro_auc"]),
                "cd4_macro_pct": _pct(tcell_family_macro_auc(iso_tc, "II"), sota["cd4_macro_auc"]),
                "cd8_families_pct_of_sota": cd8_fams_pct,
                "delivery_diag": deliv_diag,
            },
        }

    # Per-allele Class II 1:99 PPV (% SoTA) across all available Wave E + D2/D3/D5 arms
    alleles_ii = list(part_b["class_II_alleles"])
    pos_list_ii = [r for r in part_b["positives"]["II"] if len(str(r.get("peptide", ""))) >= 5]
    pos_by_a_ii: dict[str, list[int]] = defaultdict(list)
    for j, r in enumerate(pos_list_ii):
        pos_by_a_ii[str(r["allele"])].append(j)
    per_allele_ii: dict[str, dict[str, dict[str, float | None]]] = {}
    for al in alleles_ii:
        per_allele_ii[al] = {}
        idxs = pos_by_a_ii[al]
        for mname, zm in npzs.items():
            pos_m = zm["pos_II"]
            dec_m = zm[f"dec__II||{al}"]
            p_pres = _top_k_ppv(pos_m[idxs, 1].astype(np.float64), dec_m[:, 1].astype(np.float64))
            p_phys = _top_k_ppv(pos_m[idxs, 2].astype(np.float64), dec_m[:, 2].astype(np.float64))
            per_allele_ii[al][mname] = {
                "pres_pct": _pct(p_pres, sota["ppv_1to99_II_pres"]),
                "phys_pct": _pct(p_phys, sota["ppv_1to99_II_pres"]),
            }
    forensics["per_allele_1to99_II"] = per_allele_ii

    for_path = EXP_E / "wave_e_forensics.json"
    for_path.write_text(json.dumps(forensics, indent=2) + "\n", encoding="utf-8")
    print(f"[forensics] Wrote {for_path}", flush=True)
    return boots, forensics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=["dump", "register", "summarize", "all"], default="all")
    ap.add_argument("--arms", type=str, default="E1,E2,E3,E4,E5,E6")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    torch.set_num_threads(min(8, torch.get_num_threads()))

    if args.phase in ("dump", "summarize", "all"):
        aff_val = read_observations_parquet(VAL_DIR / "affinity-validation.parquet")
        hl_val = read_observations_parquet(VAL_DIR / "purified-half_life-validation.parquet")
        exp_stab_val = [
            r
            for r in read_observations_parquet(EXP_STAB_PATH)
            if r.qualifier == "=" and r.value is not None and r.mhc and len(r.peptide) >= 5
        ]
        tc_val = [
            enrich_tcell_observation_context(curate_tcell_observation(r))
            for r in read_observations_parquet(VAL_DIR / "tcell-val.parquet")
        ]
        with gzip.open(
            PART_B_DIR / "part_b_proteome_decoy_suite.json.gz", "rt", encoding="utf-8"
        ) as fh:
            part_b = json.load(fh)
        allele_cat = json.loads((PART_B_DIR / "allele_catalog.json").read_text(encoding="utf-8"))

    if args.phase in ("dump", "all"):
        for arm in arms:
            _dump_arm_npz(
                arm, aff_val, hl_val, exp_stab_val, tc_val, part_b, allele_cat, force=args.force
            )

    if args.phase in ("register", "all"):
        _run_register_phase(arms, force=args.force)

    if args.phase in ("summarize", "all"):
        sota = _build_sota_refs()
        _run_summary_sota(sota)
        _run_bootstraps_and_forensics(sota, aff_val, hl_val, exp_stab_val, tc_val, part_b)


if __name__ == "__main__":
    main()
