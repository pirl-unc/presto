"""Complete Wave G (`G0`-`G4`, Frontier Binding Interfaces) Closeout Engine (#232-#235).

Supports four composable phases so completed arms can be harvested and evaluated as soon
as they finish Step 1,500 on Modal `H100!`:
  - ``harvest``:   Download ``last.pt``, ``summary.json``, ``telemetry.jsonl``, and
                   ``val_trajectory.jsonl`` from Modal Volume ``presto-checkpoints`` using
                   ``reproduce/launch.json``.
  - ``dump``:      Dump per-example validation predictions (``val_predictions.npz``),
                   including canonical VAL + ``expanded_stability_val.parquet`` (1,614 rows)
                   + pure binding ``-log10(Kd)`` on stability rows.
  - ``register``:  Run PDB (n=151, orig/+5N/+5C) and unseen VAL (n=244 vs NetMHCIIpan-4.3)
                   binding-register accuracy via native ``decode_binding_register()``,
                   plus 12-role marginal summary for Pairformer arms (``G3``/``G4``).
  - ``summarize``: Aggregate all 5 arms strictly in % SoTA against pinned external baselines,
                   compute 4,000-resample paired bootstrap 95% CIs (in % SoTA pp) across
                   all key Wave G architecture contrasts (``G1_vs_G0``, ``G2_vs_G0``,
                   ``G2_vs_G1``, ``G3_vs_G0``, ``G3_vs_G2``, ``G3_vs_G4``, plus ``G0/G1_vs_E6``),
                   and run per-allele ``IC50 I`` / ``IC50 II`` / ``1:99 II`` / stability forensics.

Canonical TEST remains strictly sealed (``test_accessed = False``).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch

from presto.data.curate_tcell_context import curate_tcell_observation
from presto.data.modular import Context, Observation, observation_target
from presto.data.modular_sources import read_observations_parquet
from presto.data.tcell_context_mapping import enrich_tcell_observation_context
from presto.scripts.closeout_wave_e import (
    EXP_STAB_PATH,
    H100_RATE_USD_PER_HR,
    PDB_JSONL,
    _boot_hl74_pct,
    _boot_ppv_pct,
    _boot_spearman_pct,
    _boot_tcell_macro_pct,
    _build_sota_refs,
    _extract_traj_row,
    _pct,
)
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
    clean_hl74_correlation,
    tcell_family_macro_auc,
)

REPO = Path("/Users/iskander/code/presto")
EXP_G = REPO / "experiments/2026-12-25_1415_antigravity_v9-wave-g-binding-interfaces"
EXP_E = REPO / "experiments/2026-12-25_0115_antigravity_v9-wave-e-v14-d2-d3-d5"
RAW_CKPT_DIR = Path("/tmp/presto_wave_g_raw")
MODAL_BIN = "/Users/iskander/code/shared-virtual-env/bin/modal"

WAVE_G_ARMS: dict[str, dict[str, str]] = {
    "G0": {
        "run_name": "G0_anchor_sliding_softpocket_1500_bs1024_s42",
        "label": "G0 (Anchor sliding soft-pocket)",
        "short": "Anchor sliding",
    },
    "G1": {
        "run_name": "G1_fixed_sliding_rep_pfr_1500_bs1024_s42",
        "label": "G1 (Fixed sliding + RoPE/Dual/AdaLN/PFR)",
        "short": "Fixed sliding + PFR",
    },
    "G2": {
        "run_name": "G2_designB_sliding_bidirectional_1500_bs1024_s42",
        "label": "G2 (Design B: Bidirectional induced-fit)",
        "short": "Bidir induced-fit",
    },
    "G3": {
        "run_name": "G3_designA_pairformer_monotone_dp_1500_bs1024_s42",
        "label": "G3 (Design A: Pairformer + Monotone DP)",
        "short": "Pairformer + DP",
    },
    "G4": {
        "run_name": "G4_designC_pairformer_sinkhorn_1500_bs1024_s42",
        "label": "G4 (Design C: Pairformer + Sinkhorn)",
        "short": "Pairformer + Sinkhorn",
    },
}

REF_NPZS: dict[str, Path] = {
    "E1": EXP_E / "results/E1_v14_d2_anchor_3k_s42/val_predictions.npz",
    "E6": EXP_E / "results/E6_v14_d3_d5_synth_3k_s42/val_predictions.npz",
}


def _harvest_arms(arms: list[str], *, force: bool = False) -> None:
    launch = json.loads((EXP_G / "reproduce/launch.json").read_text(encoding="utf-8"))
    for arm in arms:
        info = launch["arms"][arm]
        run_name = info["run_name"]
        full_run_id = info.get("full_run_id") or ""
        vdir = info.get("volume_dir") or f"2026-12-12_presto-v6-unified-causal-dag/{full_run_id}"
        rsub = f"{info['remote_path'].lstrip('/')}/{full_run_id}"
        res_dir = EXP_G / "results" / run_name
        res_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir = RAW_CKPT_DIR / arm
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        for fn in ("summary.json", "telemetry.jsonl", "val_trajectory.jsonl"):
            dst = res_dir / fn
            if dst.exists() and dst.stat().st_size > 0 and not force:
                continue
            for remote_base in (vdir, rsub):
                r = subprocess.run(
                    [
                        MODAL_BIN,
                        "volume",
                        "get",
                        "--force",
                        "presto-checkpoints",
                        f"{remote_base}/{fn}",
                        str(dst),
                    ],
                    capture_output=True,
                    text=True,
                )
                if r.returncode == 0 and dst.exists() and dst.stat().st_size > 0:
                    print(f"[harvest] {arm}/{fn} <- {remote_base}", flush=True)
                    break

        ckpt_dst = ckpt_dir / "last.pt"
        if not (ckpt_dst.exists() and ckpt_dst.stat().st_size > 1_000_000) or force:
            for remote_base in (vdir, rsub):
                r = subprocess.run(
                    [
                        MODAL_BIN,
                        "volume",
                        "get",
                        "--force",
                        "presto-checkpoints",
                        f"{remote_base}/last.pt",
                        str(ckpt_dst),
                    ],
                    capture_output=True,
                    text=True,
                )
                if r.returncode == 0 and ckpt_dst.exists() and ckpt_dst.stat().st_size > 1_000_000:
                    print(
                        f"[harvest] {arm}/last.pt ({ckpt_dst.stat().st_size / 1e6:.1f} MB) "
                        f"<- {remote_base}",
                        flush=True,
                    )
                    break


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
    run_name = WAVE_G_ARMS[arm]["run_name"]
    out_npz = EXP_G / "results" / run_name / "val_predictions.npz"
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
    reg_path = EXP_G / "wave_g_register_accuracy.json"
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


def _run_summary_sota(sota: dict[str, float]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "experiment_id": "2026-12-25_1415_antigravity_v9-wave-g-binding-interfaces",
        "test_accessed": False,
        "sota_refs": sota,
        "arms": {},
    }
    for arm, meta in WAVE_G_ARMS.items():
        rdir = EXP_G / "results" / meta["run_name"]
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
    out_path = EXP_G / "wave_g_summary_sota.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[summary] Wrote {out_path}", flush=True)
    return out


def _run_bootstraps_and_forensics(
    sota: dict[str, float],
    aff_val: list[Observation],
    hl_val: list[Observation],
    exp_stab_val: list[Observation],
    tc_val: list[Observation],
    part_b: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    npzs: dict[str, Any] = {}
    for arm, meta in WAVE_G_ARMS.items():
        p = EXP_G / "results" / meta["run_name"] / "val_predictions.npz"
        if p.exists():
            npzs[arm] = np.load(p, allow_pickle=True)
    for ref_arm, rp in REF_NPZS.items():
        if rp.exists():
            npzs[ref_arm] = np.load(rp, allow_pickle=True)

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
    exp_tm_idx = [i for i, r in enumerate(exp_stab_val) if r.endpoint == "td50"]
    y_exp = np.array([float(observation_target(r)) for r in exp_stab_val], dtype=np.float64)

    contrasts = [
        ("G1_vs_G0", "G1", "G0"),
        ("G2_vs_G0", "G2", "G0"),
        ("G2_vs_G1", "G2", "G1"),
        ("G3_vs_G0", "G3", "G0"),
        ("G3_vs_G1", "G3", "G1"),
        ("G3_vs_G2", "G3", "G2"),
        ("G3_vs_G4", "G3", "G4"),
        ("G4_vs_G0", "G4", "G0"),
        ("G0_vs_E6", "G0", "E6"),
        ("G1_vs_E6", "G1", "E6"),
        ("G2_vs_E6", "G2", "E6"),
        ("G3_vs_E6", "G3", "E6"),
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
            f"[boot] {cname:10s}: IC50_I={c_res['ic50_I']['diff_pp']:+.1f} | "
            f"IC50_II={c_res['ic50_II']['diff_pp']:+.1f} "
            f"[{c_res['ic50_II']['ci95_lo_pp']:+.1f},{c_res['ic50_II']['ci95_hi_pp']:+.1f}] | "
            f"1:99_I={c_res['ppv_1to99_I']['diff_pp']:+.1f} | "
            f"1:99_II={c_res['ppv_1to99_II']['diff_pp']:+.1f}",
            flush=True,
        )

    boot_path = EXP_G / "wave_g_paired_bootstraps.json"
    boot_path.write_text(json.dumps(boots, indent=2) + "\n", encoding="utf-8")
    print(f"[boot] Wrote {boot_path}", flush=True)

    # Forensics: IC50 I & II detector breakdown + <=500 nM binary classification + stability
    ic1_fl = [
        i
        for i in ic1_idx
        if (am := aff_val[i].assay_method) is not None and am.detector == "fluorescence"
    ]
    ic1_ra = [
        i
        for i in ic1_idx
        if (am := aff_val[i].assay_method) is not None and am.detector == "radioactivity"
    ]
    ic2_fl = [
        i
        for i in ic2_idx
        if (am := aff_val[i].assay_method) is not None and am.detector == "fluorescence"
    ]
    ic2_ra = [
        i
        for i in ic2_idx
        if (am := aff_val[i].assay_method) is not None and am.detector == "radioactivity"
    ]

    forensics: dict[str, Any] = {}
    for arm in WAVE_G_ARMS:
        if arm not in npzs:
            continue
        z = npzs[arm]
        aff_p = z["aff_phys"].astype(np.float64)
        aff_kd = z["aff_q0_kd"].astype(np.float64)
        hl_p = z["hl_phys"].astype(np.float64)
        hl_nk = z["hl_neg_kd"].astype(np.float64)
        exp_p = z["exp_stab_phys"].astype(np.float64)
        tc_s = z["tcell_scores"].astype(np.float64)

        def _reg_block(
            idxs: list[int],
            ref: float,
            _aff_p: np.ndarray = aff_p,
            _aff_kd: np.ndarray = aff_kd,
        ) -> dict[str, float | None]:
            yt = y_aff[idxs]
            yp = _aff_p[idxs]
            yk = _aff_kd[idxs]
            rho = float(spearmanr(yt, yp).statistic)
            rho_kd = float(spearmanr(yt, yk).statistic)
            pear = float(np.corrcoef(yt, yp)[0, 1])
            rmse = float(math.sqrt(float(np.mean((yp - yt) ** 2))))
            yb = (yt <= math.log10(500.0)).astype(np.int32)
            y_pred_b = (yp <= math.log10(500.0)).astype(np.int32)
            has_both = int(np.min(yb)) != int(np.max(yb))
            auroc = float(roc_auc_score(yb, -yp)) if has_both else math.nan
            auprc = float(average_precision_score(yb, -yp)) if has_both else math.nan
            return {
                "n": len(idxs),
                "pct_sota": _pct(rho, ref),
                "pure_kd_pct_sota": _pct(rho_kd, ref),
                "spearman": round(rho, 4),
                "pearson": round(pear, 4),
                "rmse_log10_nm": round(rmse, 4),
                "bind_500nm_auroc": round(auroc, 4) if math.isfinite(auroc) else None,
                "bind_500nm_auprc": round(auprc, 4) if math.isfinite(auprc) else None,
                "bind_500nm_accuracy": round(float(accuracy_score(yb, y_pred_b)), 4),
                "bind_500nm_balanced_accuracy": round(
                    float(balanced_accuracy_score(yb, y_pred_b)), 4
                )
                if has_both
                else None,
                "bind_500nm_precision": round(
                    float(precision_score(yb, y_pred_b, zero_division=0)), 4
                ),
                "bind_500nm_recall": round(float(recall_score(yb, y_pred_b, zero_division=0)), 4),
                "bind_500nm_f1": round(float(f1_score(yb, y_pred_b, zero_division=0)), 4),
            }

        iso_hl_p = compute_isolated_half_life_metrics(hl_ex_rows, hl_p[hl_ex_idx])
        iso_hl_nk = compute_isolated_half_life_metrics(hl_ex_rows, hl_nk[hl_ex_idx])
        iso_tc = compute_isolated_tcell_metrics(tc_val, tc_s[:, 0], tc_s[:, 1])
        forensics[arm] = {
            "ic50_i": {
                **_reg_block(ic1_idx, sota["ic50_i"]),
                "radio_rho": round(float(spearmanr(y_aff[ic1_ra], aff_p[ic1_ra]).statistic), 4),
                "fluor_rho": round(float(spearmanr(y_aff[ic1_fl], aff_p[ic1_fl]).statistic), 4),
            },
            "ic50_ii": {
                **_reg_block(ic2_idx, sota["ic50_ii"]),
                "radio_rho": round(float(spearmanr(y_aff[ic2_ra], aff_p[ic2_ra]).statistic), 4),
                "fluor_rho": round(float(spearmanr(y_aff[ic2_fl], aff_p[ic2_fl]).statistic), 4),
            },
            "stability": {
                "hl_I_prim_pct": _pct(
                    clean_hl74_correlation(iso_hl_p, "spearman"), sota["hl_clean74_rho"]
                ),
                "hl_I_neg_kd_pct": _pct(
                    clean_hl74_correlation(iso_hl_nk, "spearman"), sota["hl_clean74_rho"]
                ),
                "hl_II_clean17_pct": _pct(
                    float(
                        spearmanr(y_hl_all[hl_c2_clean17_idx], hl_p[hl_c2_clean17_idx]).statistic
                    ),
                    sota["half_life_class_ii_clean17"],
                ),
                "exp_hl_I_pct": _pct(
                    float(spearmanr(y_exp[exp_hl_idx], exp_p[exp_hl_idx]).statistic),
                    sota["exp_hl_I_stabpan"],
                ),
                "jappe_tm_I_pct": _pct(
                    float(spearmanr(y_exp[exp_tm_idx], exp_p[exp_tm_idx]).statistic),
                    sota["jappe_tm_I_stabpan"],
                ),
            },
            "tcell": {
                "cd8_macro_pct": _pct(tcell_family_macro_auc(iso_tc, "I"), sota["cd8_macro_auc"]),
                "cd4_macro_pct": _pct(tcell_family_macro_auc(iso_tc, "II"), sota["cd4_macro_auc"]),
            },
        }

    # Per-allele Class II 1:99 PPV (% SoTA) across G0-G4 + E6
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

    for_path = EXP_G / "wave_g_forensics.json"
    for_path.write_text(json.dumps(forensics, indent=2) + "\n", encoding="utf-8")
    print(f"[forensics] Wrote {for_path}", flush=True)
    return boots, forensics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--phase",
        choices=["harvest", "dump", "register", "summarize", "all"],
        default="all",
    )
    ap.add_argument("--arms", type=str, default="G0,G1,G2,G3,G4")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    torch.set_num_threads(min(8, torch.get_num_threads()))

    if args.phase in ("harvest", "all"):
        _harvest_arms(arms, force=args.force)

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
