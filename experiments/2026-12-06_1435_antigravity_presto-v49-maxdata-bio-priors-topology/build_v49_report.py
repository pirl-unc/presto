"""Presto v4.9 Frontier Report, Ablation Summary & Multi-Arm Ensemble Evaluator.

Reads collected/volume telemetry.jsonl, val_trajectory.jsonl, *_results.json, and *_scores.npz
for all 4 Presto v4.9 r4 arms, evaluates:
  - v4.9-Ens3_nonlin (B1 + B2 + B4)
  - v4.9-Ens2_topo   (B2 + B4)
  - v4.9-Ens4_all    (B1 + B2 + B3 + B4)
on locked held-out VAL suites (`test_accessed=False`):
  - Part B proteome decoy PPV@N_pos (1:99 and 1:999, Class I & II, Pres/MS_Obs/Aff)
  - Exact quantitative IC50 I (n=169) & II (n=1,170) + thresholded <=500 nM metrics
  - Purified Class I half-life stability (n=501)
  - APC / Expanded / Rank-Matched processing cohorts (Class I & II)
  - CD8+ Class I & CD4+ Class II T-cell recognition & track AUROC/AUPRC (100% rows via fallback)
  - Biological-prior intervention probes (B2M/TAP1/TAP2/CIITA/HLA-DOA/IFNG/HLA-DM)
and renders publication-grade trajectory and ablation figures.
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
import shutil
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

MODAL_BIN = "/Users/iskander/code/shared-virtual-env/bin/modal"
VOLUME_NAME = "presto-checkpoints"
EXP_NAME = "2026-12-06_1435_antigravity_presto-v49-maxdata-bio-priors-topology"
EXP_DIR = Path("/Users/iskander/code/presto/experiments") / EXP_NAME
RESULTS_DIR = EXP_DIR / "results"
FIG_DIR = EXP_DIR / "figures"
MODAL_RUNS_DIR = Path("/Users/iskander/code/presto/modal_runs")
CORPUS_LOCAL_DIR = Path("/Users/iskander/code/presto/artifacts/2026-12-06_full-hitlist281-maxdata-parquet")

ARMS = (
    "B1_base_k12_c2core",
    "B2_topo_k12_c2core",
    "B3_topo_monotone186",
    "B4_topo_fromA3_u2",
)
ARM_SHORT = {
    "B1_base_k12_c2core": "B1 (base, topo=F)",
    "B2_topo_k12_c2core": "B2 (topo=T)",
    "B3_topo_monotone186": "B3 (topo=T, #186)",
    "B4_topo_fromA3_u2": "B4 (topo=T, A3+u2)",
}
ARM_COLORS = {
    "B1_base_k12_c2core": "#2563eb",
    "B2_topo_k12_c2core": "#059669",
    "B3_topo_monotone186": "#d97706",
    "B4_topo_fromA3_u2": "#7c3aed",
}

V48_BASE = {
    "clsI_99_pres": 0.5314,
    "clsI_999_pres": 0.1946,
    "clsII_99_pres": 0.3750,
    "clsII_99_best_single": 0.3833,
    "clsII_999_pres": 0.2250,
    "ic50_I_exact": 0.8053,
    "ic50_II_exact": 0.6229,
    "rm_I_proc": 0.7545,
    "rm_II_proc": 0.6663,
    "hl_v47": 0.491,
}

SOTA = {
    "clsI_99_netmhcpan": 0.5162,
    "clsI_99_mhcflurry": 0.5051,
    "clsI_999_mhcflurry": 0.2321,
    "clsI_999_netmhcpan": 0.2288,
    "clsII_99_netmhciipan": 0.4333,
    "clsII_999_netmhciipan": 0.2417,
    "ic50_I_exact_mhcflurry": 0.7794,
    "ic50_I_exact_netmhcpan": 0.7584,
    # DR n=1,154/1,170 from verified_external_sota_2026-11-28.json (pre-2016 in-sample caveat)
    "ic50_II_exact_netmhciipan": 0.7705,
    "rm_I_mhcflurry": 0.7825,
    "rm_I_netmhcpan": 0.6418,
    "rm_II_netmhciipan": 0.5830,
}


def _pull(remote: str, dst: Path) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [MODAL_BIN, "volume", "get", "--force", VOLUME_NAME, remote, str(dst)],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and dst.is_file() and dst.stat().st_size > 0


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def collect_arm_files(*, pull_from_volume: bool = True) -> dict[str, dict]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data: dict[str, dict] = {}
    for arm in ARMS:
        adir = RESULTS_DIR / arm
        adir.mkdir(parents=True, exist_ok=True)
        local_collected = MODAL_RUNS_DIR / f"2026-12-06_presto-v49_r4_{arm}" / EXP_NAME / arm
        remote_dir = f"{EXP_NAME}/fits/{arm}"
        for fn in (
            "telemetry.jsonl",
            "val_trajectory.jsonl",
            f"{arm}_results.json",
            f"{arm}_scores.npz",
            "manifest.json",
            "summary.json",
        ):
            dst = adir / fn
            if dst.is_file() and dst.stat().st_size > 0:
                continue
            src_local = local_collected / fn
            if src_local.is_file() and src_local.stat().st_size > 0:
                shutil.copy2(src_local, dst)
            elif pull_from_volume:
                _pull(f"{remote_dir}/{fn}", dst)

        res_p = adir / f"{arm}_results.json"
        npz_p = adir / f"{arm}_scores.npz"
        data[arm] = {
            "telemetry": _load_jsonl(adir / "telemetry.jsonl"),
            "val_trajectory": _load_jsonl(adir / "val_trajectory.jsonl"),
            "results": json.loads(res_p.read_text(encoding="utf-8")) if res_p.is_file() else None,
            "npz_path": npz_p if npz_p.is_file() else None,
        }
    return data


def _eval_subset_ensemble(
    name: str,
    members: list[str],
    data: dict[str, dict],
    part_b: dict,
    aff_raw: list[dict],
    hl_raw: list[dict],
    tc_raw: list[dict],
    cohort_raw: dict[str, list[dict]],
) -> dict:
    npzs = [np.load(data[a]["npz_path"]) for a in members]
    ens: dict = {
        "name": name,
        "members": members,
        "n_members": len(members),
        "test_accessed": False,
    }

    # 1. Affinity (mean log10 nM)
    phys_aff = np.mean([z["aff_phys"] for z in npzs], axis=0)
    aff_m: dict = {}
    for cls_k in ("I", "II"):
        for subset in ("ic50", "all", "ic50_incl_censored"):
            idxs = [
                i
                for i, r in enumerate(aff_raw)
                if r.get("value") is not None
                and float(r["value"]) > 0
                and ((r.get("mhc") or [{}])[0].get("mhc_class") == cls_k)
                and (
                    (subset == "ic50" and r["endpoint"] == "ic50" and r.get("qualifier") == "=")
                    or (subset == "all" and r.get("qualifier") == "=")
                    or (subset == "ic50_incl_censored" and r["endpoint"] == "ic50")
                )
            ]
            if len(idxs) < 5:
                continue
            if subset == "ic50_incl_censored":
                y_true = np.array([math.log10(min(50000.0, float(aff_raw[i]["value"]))) for i in idxs])
                y_pred = np.array([min(math.log10(50000.0), float(phys_aff[i])) for i in idxs])
            else:
                y_true = np.array([math.log10(float(aff_raw[i]["value"])) for i in idxs])
                y_pred = np.array([float(phys_aff[i]) for i in idxs])
            y_bin = (y_true <= math.log10(500.0)).astype(int)
            p_bin = (y_pred <= math.log10(500.0)).astype(int)
            entry = {
                "n": len(idxs),
                "spearman": float(spearmanr(y_true, y_pred).statistic),
                "pearson": float(pearsonr(y_true, y_pred).statistic),
                "rmse_log10_nm": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
            }
            if len(np.unique(y_bin)) == 2:
                entry.update(
                    {
                        "auroc_500nm": float(roc_auc_score(y_bin, -y_pred)),
                        "auprc_500nm": float(average_precision_score(y_bin, -y_pred)),
                        "accuracy_500nm": float(accuracy_score(y_bin, p_bin)),
                        "balanced_accuracy_500nm": float(balanced_accuracy_score(y_bin, p_bin)),
                        "precision_500nm": float(precision_score(y_bin, p_bin, zero_division=0)),
                        "recall_500nm": float(recall_score(y_bin, p_bin, zero_division=0)),
                        "f1_500nm": float(f1_score(y_bin, p_bin, zero_division=0)),
                    }
                )
            aff_m[f"{subset}_cls{cls_k}"] = entry
    ens["affinity"] = aff_m

    # 2. Purified half-life stability (mean log10 min)
    phys_hl = np.mean([z["hl_phys"] for z in npzs], axis=0)
    hl_idxs = [
        i
        for i, r in enumerate(hl_raw)
        if r.get("value") is not None and float(r["value"]) > 0 and r.get("qualifier") == "="
    ]
    if len(hl_idxs) >= 5:
        y_hl = np.array([math.log10(float(hl_raw[i]["value"])) for i in hl_idxs])
        p_hl = np.array([float(phys_hl[i]) for i in hl_idxs])
        ens["half_life_clsI"] = {
            "n": len(hl_idxs),
            "spearman": float(spearmanr(y_hl, p_hl).statistic),
            "pearson": float(pearsonr(y_hl, p_hl).statistic),
            "rmse_log10_min": float(np.sqrt(np.mean((y_hl - p_hl) ** 2))),
        }

    # 3. APC / Expanded / Rank-Matched MS cohorts
    coh_m: dict = {}
    for cname, crows in cohort_raw.items():
        arr = np.mean([z[f"cohort__{cname}"] for z in npzs], axis=0)
        for cls_k in ("I", "II"):
            idxs = [i for i, r in enumerate(crows) if ((r.get("mhc") or [{}])[0].get("mhc_class") == cls_k)]
            y = np.array([int(float(crows[i]["value"]) >= 0.5) for i in idxs])
            coh_m[f"{cname}_cls{cls_k}"] = {
                "n": len(idxs),
                "ms_obs_auroc": float(roc_auc_score(y, arr[idxs, 0])),
                "pres_auroc": float(roc_auc_score(y, arr[idxs, 1])),
                "aff_auroc": float(roc_auc_score(y, arr[idxs, 2])),
                "proc_auroc": float(roc_auc_score(y, arr[idxs, 3])),
                "pres_auprc": float(average_precision_score(y, arr[idxs, 1])),
            }
    ens["cohorts"] = coh_m

    # 4. Part B 1:99 & 1:999 PPV (mean logits)
    ppv_m: dict = {}
    for cls_k in ("I", "II"):
        alleles_k = part_b[f"class_{cls_k}_alleles"]
        pos_list_k = part_b["positives"][cls_k]
        pos_by_a = {a: [i for i, r in enumerate(pos_list_k) if r["allele"] == a] for a in alleles_k}
        pos_arr = np.mean([z[f"pos_{cls_k}"] for z in npzs], axis=0)
        pa_99, pa_999 = {}, {}
        for a in alleles_k:
            p_idx = pos_by_a[a]
            n_pos = len(p_idx)
            dec_arr = np.mean([z[f"dec__{cls_k}||{a}"] for z in npzs], axis=0)
            p_sub = pos_arr[p_idx]
            for n_d, target_d in ((n_pos * 99, pa_99), (n_pos * 999, pa_999)):
                d_sub = dec_arr[:n_d]
                al_res = {}
                for col_i, col_name in ((0, "ms_obs"), (1, "pres"), (2, "aff")):
                    scores = np.concatenate([p_sub[:, col_i], d_sub[:, col_i]])
                    order = np.argsort(-scores, kind="mergesort")
                    al_res[col_name] = float(np.mean(order[:n_pos] < n_pos))
                target_d[a] = al_res
        for suffix, pa_d in (("1to99", pa_99), ("1to999", pa_999)):
            ppv_m[f"cls{cls_k}_{suffix}"] = {
                "mean_ms_obs": float(np.mean([v["ms_obs"] for v in pa_d.values()])),
                "mean_pres": float(np.mean([v["pres"] for v in pa_d.values()])),
                "mean_aff": float(np.mean([v["aff"] for v in pa_d.values()])),
                "per_allele": pa_d,
            }
    ens["part_b_ppv"] = ppv_m

    # 5. Full T-cell validation (CD8+ Class I & CD4+ Class II, mean logits)
    tc_arr = np.mean([z["tcell_scores"] for z in npzs], axis=0)
    tc_m: dict = {}
    for cls_k in ("I", "II"):
        idxs = [
            i
            for i, r in enumerate(tc_raw)
            if r.get("value") is not None and ((r.get("mhc") or [{}])[0].get("mhc_class") == cls_k)
        ]
        y = np.array([int(float(tc_raw[i]["value"]) >= 0.5) for i in idxs])
        if len(np.unique(y)) == 2:
            tc_m[f"cls{cls_k}"] = {
                "n": len(idxs),
                "n_pos": int(y.sum()),
                "recog_auroc": float(roc_auc_score(y, tc_arr[idxs, 0])),
                "track_auroc": float(roc_auc_score(y, tc_arr[idxs, 1])),
                "recog_auprc": float(average_precision_score(y, tc_arr[idxs, 0])),
            }
    ens["tcell"] = tc_m
    return ens


def evaluate_all_ensembles(data: dict[str, dict]) -> dict[str, dict]:
    eval_in = Path(
        "/Users/iskander/code/presto/experiments/"
        "2026-12-02_1930_antigravity_presto-v45b-beat-sota-hitlist271/results/eval_inputs"
    )
    with gzip.open(eval_in / "part_b_proteome_decoy_suite.json.gz", "rt", encoding="utf-8") as fh:
        part_b = json.load(fh)
    aff_raw = _load_jsonl(eval_in / "affinity-validation.jsonl")
    cohort_raw = {
        "apc": _load_jsonl(eval_in / "apc-validation.jsonl"),
        "expanded": _load_jsonl(eval_in / "expanded-validation.jsonl"),
        "rank-matched": _load_jsonl(eval_in / "rank-matched-validation.jsonl"),
    }
    hl_raw = _load_jsonl(CORPUS_LOCAL_DIR / "val_extras" / "purified-half_life-validation.jsonl")
    tc_raw = _load_jsonl(CORPUS_LOCAL_DIR / "val_extras" / "tcell-val.jsonl")

    combos = {
        "v49_Ens3_nonlin": ["B1_base_k12_c2core", "B2_topo_k12_c2core", "B4_topo_fromA3_u2"],
        "v49_Ens2_topo": ["B2_topo_k12_c2core", "B4_topo_fromA3_u2"],
        "v49_Ens4_all": list(ARMS),
    }
    out: dict[str, dict] = {}
    for cname, members in combos.items():
        if all(data[m]["npz_path"] is not None for m in members):
            out[cname] = _eval_subset_ensemble(
                cname, members, data, part_b, aff_raw, hl_raw, tc_raw, cohort_raw
            )
    if out:
        (RESULTS_DIR / "v49_ensembles_summary.json").write_text(
            json.dumps(out, indent=2, sort_keys=True), encoding="utf-8"
        )
    return out


def plot_v49_trajectories(data: dict[str, dict]) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.6), dpi=160)
    fig.suptitle(
        "Presto v4.9 (Hitlist 2.81 + NetMHCstabpan + 1:12 C2-Core OTF + Bio-Priors + Groove Topology) — Held-Out VAL Trajectories",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )

    # A: Class I 1:99 Pres
    ax = axes[0, 0]
    ax.axhline(SOTA["clsI_99_netmhcpan"], color="#dc2626", ls="--", lw=1.3, label=f"NetMHCpan 4.2 ({SOTA['clsI_99_netmhcpan']:.4f})")
    ax.axhline(SOTA["clsI_99_mhcflurry"], color="#f59e0b", ls="-.", lw=1.3, label=f"MHCflurry 2.3 ({SOTA['clsI_99_mhcflurry']:.4f})")
    ax.axhline(V48_BASE["clsI_99_pres"], color="#64748b", ls=":", lw=1.3, label=f"v4.8-Ens3 ({V48_BASE['clsI_99_pres']:.4f})")
    for arm in ARMS:
        vt = data[arm]["val_trajectory"]
        if not vt:
            continue
        xs = [v["step"] for v in vt]
        ys = [v["metrics"]["part_b_ppv"]["clsI_1to99"]["mean_pres"] for v in vt]
        ax.plot(xs, ys, "-o", color=ARM_COLORS[arm], lw=2.0, label=f"{ARM_SHORT[arm]} ({ys[-1]:.4f})")
    ax.set_title("A. Class I 1:99 PPV@N_pos (Pres)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Step")
    ax.set_ylabel("Macro PPV@N_pos")
    ax.set_xlim(300, 3650)
    ax.set_ylim(0.47, 0.55)
    ax.legend(loc="lower right", fontsize=7.2, frameon=True)

    # B: Class II 1:99 Pres
    ax = axes[0, 1]
    ax.axhline(SOTA["clsII_99_netmhciipan"], color="#dc2626", ls="--", lw=1.3, label=f"NetMHCIIpan 4.3 ({SOTA['clsII_99_netmhciipan']:.4f})")
    ax.axhline(V48_BASE["clsII_99_best_single"], color="#64748b", ls=":", lw=1.3, label=f"v4.8 best single ({V48_BASE['clsII_99_best_single']:.4f})")
    for arm in ARMS:
        vt = data[arm]["val_trajectory"]
        if not vt:
            continue
        xs = [v["step"] for v in vt]
        ys = [v["metrics"]["part_b_ppv"]["clsII_1to99"]["mean_pres"] for v in vt]
        ax.plot(xs, ys, "-o", color=ARM_COLORS[arm], lw=2.0, label=f"{ARM_SHORT[arm]} ({ys[-1]:.4f})")
    ax.set_title("B. Class II 1:99 PPV@N_pos (Pres)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Step")
    ax.set_ylabel("Macro PPV@N_pos")
    ax.set_xlim(300, 3650)
    ax.set_ylim(0.35, 0.45)
    ax.legend(loc="lower right", fontsize=7.2, frameon=True)

    # C: Exact Quantitative IC50 (Class I & II)
    ax = axes[0, 2]
    ax.axhline(SOTA["ic50_I_exact_mhcflurry"], color="#f59e0b", ls="-.", lw=1.2, label=f"MHCflurry 2.3 IC50 I ({SOTA['ic50_I_exact_mhcflurry']:.4f})")
    ax.axhline(SOTA["ic50_II_exact_netmhciipan"], color="#dc2626", ls="--", lw=1.2, label=f"NetMHCIIpan 4.3 BA II* ({SOTA['ic50_II_exact_netmhciipan']:.4f})")
    for arm in ARMS:
        vt = data[arm]["val_trajectory"]
        if not vt:
            continue
        xs = [v["step"] for v in vt]
        y1 = [v["metrics"]["affinity"]["ic50_clsI"]["spearman"] for v in vt]
        y2 = [v["metrics"]["affinity"]["ic50_clsII"]["spearman"] for v in vt]
        ax.plot(xs, y1, "-o", color=ARM_COLORS[arm], lw=1.9, label=f"{ARM_SHORT[arm]} I ({y1[-1]:.4f})")
        ax.plot(xs, y2, "--^", color=ARM_COLORS[arm], lw=1.4, alpha=0.8, label=f"{ARM_SHORT[arm]} II ({y2[-1]:.4f})")
    ax.set_title("C. Exact-Only IC50 Spearman ρ (*pre-2016 DR caveat)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Step")
    ax.set_ylabel("Spearman ρ (exact '=' rows)")
    ax.set_xlim(300, 3650)
    ax.set_ylim(0.54, 0.85)
    ax.legend(loc="center right", fontsize=6.4, ncol=2, frameon=True)

    # D: Purified Half-Life Stability (Class I, n=501)
    ax = axes[1, 0]
    ax.axhline(V48_BASE["hl_v47"], color="#64748b", ls=":", lw=1.3, label=f"v4.7 pre-netmhcstabpan ({V48_BASE['hl_v47']:.3f})")
    for arm in ARMS:
        vt = data[arm]["val_trajectory"]
        if not vt:
            continue
        xs = [v["step"] for v in vt]
        ys = [v["metrics"]["half_life_clsI"]["spearman"] for v in vt]
        ax.plot(xs, ys, "-o", color=ARM_COLORS[arm], lw=2.0, label=f"{ARM_SHORT[arm]} ({ys[-1]:.4f})")
    ax.set_title("D. Purified Class I Half-Life Stability Spearman ρ", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Step")
    ax.set_ylabel("Spearman ρ (n=501)")
    ax.set_xlim(300, 3650)
    ax.set_ylim(0.47, 0.60)
    ax.legend(loc="lower right", fontsize=7.5, frameon=True)

    # E: Rank-Matched Processing AUROC (Class I & II)
    ax = axes[1, 1]
    ax.axhline(SOTA["rm_I_mhcflurry"], color="#f59e0b", ls="-.", lw=1.2, label=f"MHCflurry RM I ({SOTA['rm_I_mhcflurry']:.4f})")
    ax.axhline(SOTA["rm_I_netmhcpan"], color="#dc2626", ls="--", lw=1.2, label=f"NetMHCpan RM I ({SOTA['rm_I_netmhcpan']:.4f})")
    ax.axhline(SOTA["rm_II_netmhciipan"], color="#dc2626", ls=":", lw=1.2, label=f"NetMHCIIpan RM II ({SOTA['rm_II_netmhciipan']:.4f})")
    for arm in ARMS:
        vt = data[arm]["val_trajectory"]
        if not vt:
            continue
        xs = [v["step"] for v in vt]
        r1 = [v["metrics"]["cohorts"]["rank-matched_clsI"]["proc_auroc"] for v in vt]
        r2 = [v["metrics"]["cohorts"]["rank-matched_clsII"]["proc_auroc"] for v in vt]
        ax.plot(xs, r1, "-o", color=ARM_COLORS[arm], lw=1.9, label=f"{ARM_SHORT[arm]} I ({r1[-1]:.4f})")
        ax.plot(xs, r2, "--v", color=ARM_COLORS[arm], lw=1.4, alpha=0.8, label=f"{ARM_SHORT[arm]} II ({r2[-1]:.4f})")
    ax.set_title("E. Rank-Matched Processing AUROC (Class I & II)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Step")
    ax.set_ylabel("AUROC")
    ax.set_xlim(300, 3650)
    ax.set_ylim(0.56, 0.80)
    ax.legend(loc="lower right", fontsize=6.4, ncol=2, frameon=True)

    # F: Training Loss (loss_ma100)
    ax = axes[1, 2]
    for arm in ARMS:
        tel = data[arm]["telemetry"]
        if not tel:
            continue
        xs = [t["step"] for t in tel]
        ys = [t.get("loss_ma100", t["loss"]) for t in tel]
        ax.plot(xs, ys, "-", color=ARM_COLORS[arm], lw=1.8, label=f"{ARM_SHORT[arm]} ({ys[-1]:.4f})")
    ax.set_title("F. Training Loss (100-Step Moving Average)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_xlim(0, 3550)
    ax.legend(loc="upper right", fontsize=7.5, frameon=True)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.945))
    fig.savefig(FIG_DIR / "fig1_v49_val_trajectories.png", dpi=160)
    plt.close(fig)


def plot_v49_ablations_and_sota(data: dict[str, dict], ensembles: dict[str, dict]) -> None:
    if not all(data[a]["results"] is not None for a in ARMS):
        return
    ens_main = ensembles.get("v49_Ens3_nonlin") or next(iter(ensembles.values()), None)
    if ens_main is None:
        return

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )

    models = [
        ("v4.8-Ens3", None, "#94a3b8"),
        ("B1\n(topo=F)", data["B1_base_k12_c2core"]["results"]["metrics"], ARM_COLORS["B1_base_k12_c2core"]),
        ("B2\n(topo=T)", data["B2_topo_k12_c2core"]["results"]["metrics"], ARM_COLORS["B2_topo_k12_c2core"]),
        ("B3\n(#186)", data["B3_topo_monotone186"]["results"]["metrics"], ARM_COLORS["B3_topo_monotone186"]),
        ("B4\n(A3+u2)", data["B4_topo_fromA3_u2"]["results"]["metrics"], ARM_COLORS["B4_topo_fromA3_u2"]),
        ("v4.9-Ens3\n(B1+B2+B4)", ens_main, "#0f172a"),
    ]

    panels = [
        (
            "Cls I 1:99 Pres PPV",
            lambda m: m["part_b_ppv"]["clsI_1to99"]["mean_pres"],
            V48_BASE["clsI_99_pres"],
            [(SOTA["clsI_99_netmhcpan"], "NetMHCpan 4.2", "#dc2626", "--"), (SOTA["clsI_99_mhcflurry"], "MHCflurry 2.3", "#f59e0b", "-.")],
            (0.45, 0.57),
        ),
        (
            "Cls I 1:999 Pres PPV",
            lambda m: m["part_b_ppv"]["clsI_1to999"]["mean_pres"],
            V48_BASE["clsI_999_pres"],
            [(SOTA["clsI_999_mhcflurry"], "MHCflurry 2.3", "#f59e0b", "-."), (SOTA["clsI_999_netmhcpan"], "NetMHCpan 4.2", "#dc2626", "--")],
            (0.16, 0.26),
        ),
        (
            "Cls II 1:99 Pres PPV",
            lambda m: m["part_b_ppv"]["clsII_1to99"]["mean_pres"],
            V48_BASE["clsII_99_pres"],
            [(SOTA["clsII_99_netmhciipan"], "NetMHCIIpan 4.3", "#dc2626", "--")],
            (0.32, 0.46),
        ),
        (
            "Cls II 1:999 Pres PPV",
            lambda m: m["part_b_ppv"]["clsII_1to999"]["mean_pres"],
            V48_BASE["clsII_999_pres"],
            [(SOTA["clsII_999_netmhciipan"], "NetMHCIIpan 4.3", "#dc2626", "--")],
            (0.16, 0.28),
        ),
        (
            "Exact IC50 I Spearman ρ",
            lambda m: m["affinity"]["ic50_clsI"]["spearman"],
            V48_BASE["ic50_I_exact"],
            [(SOTA["ic50_I_exact_mhcflurry"], "MHCflurry 2.3", "#f59e0b", "-."), (SOTA["ic50_I_exact_netmhcpan"], "NetMHCpan 4.2", "#dc2626", "--")],
            (0.70, 0.86),
        ),
        (
            "Exact IC50 II Spearman ρ",
            lambda m: m["affinity"]["ic50_clsII"]["spearman"],
            V48_BASE["ic50_II_exact"],
            [(SOTA["ic50_II_exact_netmhciipan"], "NetMHCIIpan 4.3 BA*", "#dc2626", "--")],
            (0.55, 0.80),
        ),
        (
            "Half-Life Class I ρ (n=501)",
            lambda m: m["half_life_clsI"]["spearman"],
            V48_BASE["hl_v47"],
            [],
            (0.45, 0.62),
        ),
        (
            "RM Proc I / II AUROC (I shown)",
            lambda m: m["cohorts"]["rank-matched_clsI"]["proc_auroc"],
            V48_BASE["rm_I_proc"],
            [(SOTA["rm_I_mhcflurry"], "MHCflurry 2.3", "#f59e0b", "-."), (SOTA["rm_I_netmhcpan"], "NetMHCpan 4.2", "#dc2626", "--")],
            (0.62, 0.81),
        ),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(19.0, 9.0), dpi=160)
    fig.suptitle(
        "Presto v4.9 Final Held-Out Validation — Topology (B1 vs B2) & #186 Monotone (B2 vs B3) Ablations vs External SOTA",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    for ax, (title, getter, v48_val, sota_lines, ylim) in zip(axes.flat, panels):
        vals = [v48_val if m is None else getter(m) for _, m, _ in models]
        labels = [lbl for lbl, _, _ in models]
        colors = [c for _, _, c in models]
        xs = np.arange(len(models))
        bars = ax.bar(xs, vals, color=colors, width=0.66, edgecolor="#1e293b", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + (ylim[1] - ylim[0]) * 0.015,
                f"{v:.4f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
            )
        for sv, slbl, sc, sls in sota_lines:
            ax.axhline(sv, color=sc, ls=sls, lw=1.3, label=f"{slbl} ({sv:.4f})")
        ax.set_title(title, fontsize=10.0, fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=7.2)
        ax.set_ylim(*ylim)
        if sota_lines:
            ax.legend(loc="lower right", fontsize=6.6, frameon=True)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.945))
    fig.savefig(FIG_DIR / "fig2_v49_ablations_and_sota.png", dpi=160)
    plt.close(fig)


def main() -> None:
    data = collect_arm_files(pull_from_volume=True)
    plot_v49_trajectories(data)
    ensembles = evaluate_all_ensembles(data)
    plot_v49_ablations_and_sota(data, ensembles)

    print("=== PRESTO v4.9 SINGLE ARMS ===")
    for arm in ARMS:
        res = data[arm]["results"]
        if res is None:
            print(f"  {arm:22s}: PENDING")
            continue
        m = res["metrics"]
        pb = m["part_b_ppv"]
        af = m["affinity"]
        hl = m["half_life_clsI"]
        co = m["cohorts"]
        tc = m["tcell"]
        print(
            f"  {arm:22s} | 1:99 I={pb['clsI_1to99']['mean_pres']:.4f} 1:999 I={pb['clsI_1to999']['mean_pres']:.4f} | "
            f"1:99 II={pb['clsII_1to99']['mean_pres']:.4f} 1:999 II={pb['clsII_1to999']['mean_pres']:.4f} | "
            f"IC50 I={af['ic50_clsI']['spearman']:.4f} II={af['ic50_clsII']['spearman']:.4f} HL={hl['spearman']:.4f} | "
            f"RM I/II={co['rank-matched_clsI']['proc_auroc']:.4f}/{co['rank-matched_clsII']['proc_auroc']:.4f} | "
            f"CD8={tc['clsI']['recog_auroc']:.4f}/{tc['clsI']['track_auroc']:.4f} "
            f"CD4={tc['clsII']['recog_auroc']:.4f}/{tc['clsII']['track_auroc']:.4f} | "
            f"peak_vram={res['peak_vram_gb']:.2f}GB ({res['sec_per_step']:.2f}s/st)"
        )
    print("\n=== PRESTO v4.9 ENSEMBLES ===")
    for cname, ens in ensembles.items():
        pb = ens["part_b_ppv"]
        af = ens["affinity"]
        hl = ens["half_life_clsI"]
        co = ens["cohorts"]
        tc = ens["tcell"]
        print(
            f"  {cname:22s} | 1:99 I={pb['clsI_1to99']['mean_pres']:.4f} 1:999 I={pb['clsI_1to999']['mean_pres']:.4f} | "
            f"1:99 II={pb['clsII_1to99']['mean_pres']:.4f} 1:999 II={pb['clsII_1to999']['mean_pres']:.4f} | "
            f"IC50 I={af['ic50_clsI']['spearman']:.4f} II={af['ic50_clsII']['spearman']:.4f} HL={hl['spearman']:.4f} | "
            f"RM I/II={co['rank-matched_clsI']['proc_auroc']:.4f}/{co['rank-matched_clsII']['proc_auroc']:.4f} | "
            f"CD8={tc['clsI']['recog_auroc']:.4f}/{tc['clsI']['track_auroc']:.4f} "
            f"CD4={tc['clsII']['recog_auroc']:.4f}/{tc['clsII']['track_auroc']:.4f}"
        )


if __name__ == "__main__":
    main()
