"""Presto v4.8 Frontier Report, Live Progress Monitor & 3-Seed Ensemble Evaluator.

Pulls telemetry.jsonl, val_trajectory.jsonl, *_results.json, and *_scores.npz for all 3 v4.8
arms from Modal Volume `presto-checkpoints`, evaluates 3-seed `Presto v4.8-Ens3` on identical
locked 1:99 & 1:999 proteome decoy suites + exact IC50 / APC / RM cohorts (`test_accessed=False`),
and renders publication-grade comparison figures.
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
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
EXP_NAME = "2026-12-06_0945_antigravity_presto-v48-deep-tail-polish-censoring"
EXP_DIR = Path("/Users/iskander/code/presto/experiments") / EXP_NAME
RESULTS_DIR = EXP_DIR / "results"
FIG_DIR = EXP_DIR / "figures"

ARMS = (
    "A1_k8_f125_msl2",
    "A2_k8_f150_proc065",
    "A3_k8_f150_proc065_untyped2",
)
ARM_LABELS = {
    "A1_k8_f125_msl2": "A1 (1:8, f=1.25, msL2=0.05, no untyped)",
    "A2_k8_f150_proc065": "A2 (1:8, f=1.50, procMax=0.65, no untyped)",
    "A3_k8_f150_proc065_untyped2": "A3 (1:8, f=1.50, procMax=0.65, 2% untyped)",
}
ARM_COLORS = {
    "A1_k8_f125_msl2": "#2563eb",
    "A2_k8_f150_proc065": "#059669",
    "A3_k8_f150_proc065_untyped2": "#7c3aed",
}

V47_BASE = {
    "clsI_99_pres": 0.4587,
    "clsI_99_ms": 0.4762,
    "clsI_999_pres": 0.1638,
    "clsI_999_ms": 0.1727,
    "clsII_99_pres": 0.3417,
    "clsII_99_aff": 0.3833,
    "clsII_999_pres": 0.2083,
    "clsII_999_ms": 0.2167,
    "ic50_I_exact": 0.8089,
    "ic50_II_exact": 0.6220,
    "rm_I_proc": 0.6801,
    "rm_II_proc": 0.6558,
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
    )
    return proc.returncode == 0 and dst.is_file() and dst.stat().st_size > 0


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def pull_all(*, pull_npz: bool = True) -> dict[str, dict]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data: dict[str, dict] = {}
    for arm in ARMS:
        adir = RESULTS_DIR / arm
        adir.mkdir(parents=True, exist_ok=True)
        remote_dir = f"{EXP_NAME}/fits/{arm}"
        if not (adir / f"{arm}_results.json").is_file():
            _pull(f"{remote_dir}/telemetry.jsonl", adir / "telemetry.jsonl")
            _pull(f"{remote_dir}/val_trajectory.jsonl", adir / "val_trajectory.jsonl")
            _pull(f"{remote_dir}/{arm}_results.json", adir / f"{arm}_results.json")
        if pull_npz and (adir / f"{arm}_results.json").is_file() and not (adir / f"{arm}_scores.npz").is_file():
            _pull(f"{remote_dir}/{arm}_scores.npz", adir / f"{arm}_scores.npz")
        data[arm] = {
            "telemetry": _load_jsonl(adir / "telemetry.jsonl"),
            "val_trajectory": _load_jsonl(adir / "val_trajectory.jsonl"),
            "results": (
                json.loads((adir / f"{arm}_results.json").read_text(encoding="utf-8"))
                if (adir / f"{arm}_results.json").is_file()
                else None
            ),
            "npz_path": adir / f"{arm}_scores.npz" if (adir / f"{arm}_scores.npz").is_file() else None,
        }
    return data


def evaluate_ensemble(data: dict[str, dict]) -> dict | None:
    avail = [arm for arm in ARMS if data[arm]["npz_path"] is not None]
    if len(avail) < 2:
        return None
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

    npzs = [np.load(data[a]["npz_path"]) for a in avail]
    ens: dict = {"members": avail, "n_members": len(avail), "test_accessed": False}

    # Affinity ensemble (mean log10 nM)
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

    # Cohorts ensemble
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

    # Part B 1:99 & 1:999 PPV ensemble (mean logits)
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
    (RESULTS_DIR / "v48_ensemble_summary.json").write_text(
        json.dumps(ens, indent=2, sort_keys=True), encoding="utf-8"
    )
    return ens


def plot_v48_trajectories(data: dict[str, dict]) -> None:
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
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2), dpi=160)
    fig.suptitle(
        "Presto v4.8 Deep Tail Polish (1:8 OTF, Focal, ms_response L2, Per-Lab Censoring) — Held-Out VAL Trajectories",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )

    # A: Class I 1:99 Pres & MS_Obs
    ax = axes[0, 0]
    ax.axhline(SOTA["clsI_99_netmhcpan"], color="#dc2626", ls="--", lw=1.4, label=f"NetMHCpan 4.2 ({SOTA['clsI_99_netmhcpan']:.4f})")
    ax.axhline(SOTA["clsI_99_mhcflurry"], color="#f59e0b", ls="-.", lw=1.4, label=f"MHCflurry 2.3 ({SOTA['clsI_99_mhcflurry']:.4f})")
    ax.axhline(V47_BASE["clsI_99_pres"], color="#64748b", ls=":", lw=1.3, label=f"v4.7 Pres ({V47_BASE['clsI_99_pres']:.4f})")
    for arm in ARMS:
        vt = data[arm]["val_trajectory"]
        if not vt:
            continue
        xs = [0] + [v["step"] for v in vt]
        ys = [V47_BASE["clsI_99_pres"]] + [v["metrics"]["part_b_ppv"]["clsI_1to99"]["mean_pres"] for v in vt]
        ax.plot(xs, ys, "-o", color=ARM_COLORS[arm], lw=2.0, label=f"{arm} Pres ({ys[-1]:.4f})")
    ax.set_title("A. Class I 1:99 PPV@N_pos (Pres)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Polish Step (warm-start from v4.7)")
    ax.set_ylabel("Mean Per-Allele PPV@N_pos")
    ax.set_xlim(0, 3150)
    ax.set_ylim(0.38, 0.56)
    ax.legend(loc="lower right", fontsize=7.5, frameon=True)

    # B: Class II 1:99 Pres
    ax = axes[0, 1]
    ax.axhline(SOTA["clsII_99_netmhciipan"], color="#dc2626", ls="--", lw=1.4, label=f"NetMHCIIpan 4.3 ({SOTA['clsII_99_netmhciipan']:.4f})")
    ax.axhline(V47_BASE["clsII_99_pres"], color="#64748b", ls=":", lw=1.3, label=f"v4.7 Pres ({V47_BASE['clsII_99_pres']:.4f})")
    for arm in ARMS:
        vt = data[arm]["val_trajectory"]
        if not vt:
            continue
        xs = [0] + [v["step"] for v in vt]
        ys = [V47_BASE["clsII_99_pres"]] + [v["metrics"]["part_b_ppv"]["clsII_1to99"]["mean_pres"] for v in vt]
        ax.plot(xs, ys, "-o", color=ARM_COLORS[arm], lw=2.0, label=f"{arm} Pres ({ys[-1]:.4f})")
    ax.set_title("B. Class II 1:99 PPV@N_pos (Pres)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Polish Step (warm-start from v4.7)")
    ax.set_ylabel("Mean Per-Allele PPV@N_pos")
    ax.set_xlim(0, 3150)
    ax.set_ylim(0.28, 0.50)
    ax.legend(loc="lower right", fontsize=7.5, frameon=True)

    # C: Exact Quantitative IC50 (Class I exact n=169 & Class II exact n=1,170)
    ax = axes[1, 0]
    ax.axhline(SOTA["ic50_I_exact_mhcflurry"], color="#f59e0b", ls="-.", lw=1.3, label=f"MHCflurry 2.3 IC50 I ({SOTA['ic50_I_exact_mhcflurry']:.4f})")
    ax.axhline(SOTA["ic50_II_exact_netmhciipan"], color="#dc2626", ls="--", lw=1.2, label=f"NetMHCIIpan 4.3 BA II* ({SOTA['ic50_II_exact_netmhciipan']:.4f})")
    ax.axhline(V47_BASE["ic50_I_exact"], color="#64748b", ls=":", lw=1.2, label=f"v4.7 IC50 I ({V47_BASE['ic50_I_exact']:.4f})")
    for arm in ARMS:
        vt = data[arm]["val_trajectory"]
        if not vt:
            continue
        xs = [0] + [v["step"] for v in vt]
        y1 = [V47_BASE["ic50_I_exact"]] + [v["metrics"]["affinity"]["ic50_clsI"]["spearman"] for v in vt]
        y2 = [V47_BASE["ic50_II_exact"]] + [v["metrics"]["affinity"]["ic50_clsII"]["spearman"] for v in vt]
        ax.plot(xs, y1, "-o", color=ARM_COLORS[arm], lw=2.0, label=f"{arm} IC50 I ({y1[-1]:.4f})")
        ax.plot(xs, y2, "--^", color=ARM_COLORS[arm], lw=1.6, alpha=0.8, label=f"{arm} IC50 II ({y2[-1]:.4f})")
    ax.set_title("C. Exact-Only Quantitative IC50 Spearman ρ (No Inequalities)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Polish Step")
    ax.set_ylabel("Spearman ρ (exact '=' rows only)")
    ax.set_xlim(0, 3150)
    ax.set_ylim(0.55, 0.86)
    ax.legend(loc="center right", fontsize=7.0, ncol=2, frameon=True)

    # D: Rank-Matched Processing AUROC (Class I & II)
    ax = axes[1, 1]
    ax.axhline(SOTA["rm_I_mhcflurry"], color="#f59e0b", ls="-.", lw=1.3, label=f"MHCflurry RM I ({SOTA['rm_I_mhcflurry']:.4f})")
    ax.axhline(SOTA["rm_I_netmhcpan"], color="#dc2626", ls="--", lw=1.3, label=f"NetMHCpan RM I ({SOTA['rm_I_netmhcpan']:.4f})")
    ax.axhline(SOTA["rm_II_netmhciipan"], color="#dc2626", ls=":", lw=1.3, label=f"NetMHCIIpan RM II ({SOTA['rm_II_netmhciipan']:.4f})")
    for arm in ARMS:
        vt = data[arm]["val_trajectory"]
        if not vt:
            continue
        xs = [0] + [v["step"] for v in vt]
        r1 = [V47_BASE["rm_I_proc"]] + [v["metrics"]["cohorts"]["rank-matched_clsI"]["proc_auroc"] for v in vt]
        r2 = [V47_BASE["rm_II_proc"]] + [v["metrics"]["cohorts"]["rank-matched_clsII"]["proc_auroc"] for v in vt]
        ax.plot(xs, r1, "-o", color=ARM_COLORS[arm], lw=2.0, label=f"{arm} RM I ({r1[-1]:.4f})")
        ax.plot(xs, r2, "--v", color=ARM_COLORS[arm], lw=1.6, alpha=0.8, label=f"{arm} RM II ({r2[-1]:.4f})")
    ax.set_title("D. Rank-Matched Processing AUROC (Class I & II)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Polish Step")
    ax.set_ylabel("AUROC")
    ax.set_xlim(0, 3150)
    ax.set_ylim(0.55, 0.84)
    ax.legend(loc="lower right", fontsize=7.0, ncol=2, frameon=True)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(FIG_DIR / "fig1_v48_val_trajectories.png", dpi=160)
    plt.close(fig)


def main() -> None:
    data = pull_all(pull_npz=True)
    plot_v48_trajectories(data)
    ens = evaluate_ensemble(data)
    for arm in ARMS:
        t = data[arm]["telemetry"]
        vt = data[arm]["val_trajectory"]
        res = data[arm]["results"]
        last_s = t[-1]["step"] if t else 0
        last_l = t[-1].get("loss_ma100", t[-1]["loss"]) if t else float("nan")
        print(f"  {arm:22s}: step={last_s:4d}/3000 loss_ma100={last_l:.4f} val_ckpts={len(vt)} final={res is not None}")
    if ens is not None:
        pb = ens["part_b_ppv"]
        af = ens["affinity"]
        co = ens["cohorts"]
        print(
            f"  v48-Ens{ens['n_members']}              : "
            f"ClsI 1:99={pb['clsI_1to99']['mean_pres']:.4f}/{pb['clsI_1to99']['mean_ms_obs']:.4f} "
            f"1:999={pb['clsI_1to999']['mean_pres']:.4f}/{pb['clsI_1to999']['mean_ms_obs']:.4f} | "
            f"ClsII 1:99={pb['clsII_1to99']['mean_pres']:.4f} "
            f"1:999={pb['clsII_1to999']['mean_pres']:.4f} | "
            f"IC50 exact I={af['ic50_clsI']['spearman']:.4f} II={af['ic50_clsII']['spearman']:.4f} | "
            f"RM I/II={co['rank-matched_clsI']['proc_auroc']:.4f}/{co['rank-matched_clsII']['proc_auroc']:.4f}"
        )


if __name__ == "__main__":
    main()
