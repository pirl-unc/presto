# Presto V9 2×2 Tier-1 Fast Screen: Primary-Pool Diversity × Muon+WSD Optimizer (`F4`–`F6` vs `F0`)

- **Experiment ID:** `2026-12-22_1315_antigravity_v9-diversity-optimizer-2x2`
- **Date:** 2026-12-22
- **Agent / Model:** Antigravity
- **Tier:** **Tier 1 — Fast Screen** (`M11M`, `1,500` steps × `bs=512`, `lr=3.5e-4`, `seed=42`, `~$6/arm` on GCP Spot `a2-highgpu-1g` A100-40GB, `--auto-resume`, `--max-run-duration=7h`, `--instance-termination-action=DELETE`, `--poweroff-when-done`; zero Modal GPU compute).
- **Dataset & Embargo:** Hitlist `v13` (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), `test_accessed = False`, `mhcseqs==2.63.0`, `imgt_surface100`, zero sidecars, zero `run_id` tables.
- **Code Commit:** `9c511a05` (shared anchor `F0` on `3b353ca8`).
- **Spec & Launcher:** [2026-12-22_v9-diversity-optimizer-2x2.md](../agents/claude/plans/2026-12-22_v9-diversity-optimizer-2x2.md), [code/run_gcp_v9_div_opt_2x2.py](code/run_gcp_v9_div_opt_2x2.py), [reproduce/launch.sh](reproduce/launch.sh), [reproduce/launch.json](reproduce/launch.json).

## Step 1,500 Complete 2×2 Results (`% SoTA` vs Dec 18 & AlphaPeptDeep 1.5.1)

| Arm | Cell | **M6** *(med3)* | **1:99 I / II** | **1:999 I / II** | **IC50 I / II** *(pure `q0`)* | **HL74** | **CD8+** | **CD4+†** | **RTu / IM (`RMSE`)** | **XSp Mean** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`F0_anchor_surface100`** | `(0, 0)` Raw + AdamW | `76.1%` *(75.3%)* | `84.8% / 59.6%` | `92.0% / 31.0%` | `95.8% / 63.4%` *(66.1%)* | `70.5%` | `82.4%` | `78.2%` | `99.6% / 96.5%` (`0.068`) | `0.8634` |
| **`F4_diverse_batch`** | `(1, 0)` Legacy Div + AdamW | `75.5%` *(75.5%)* | `77.2% / 57.7%` | `79.7% / 34.5%` | `90.0% / 62.9%` *(64.4%)* | `84.1%` | `81.3%` | **`92.8%`** | `99.2% / 95.6%` (`0.064`) | `0.8215` |
| **`F5_muon_opt`** | `(0, 1)` Raw + **Muon+WSD** | `85.4%` *(85.4%)* | **`96.4%`** `/ 69.2%` | **`114.7% / 75.8%`** | `98.0% / `**`68.0%`** *(**69.9%**)* | `95.6%` | `85.4%` | `89.4%` | **`100.8% / 100.9%`** (`0.032`) | **`0.8781`** |
| **`F6_diverse_muon`** | `(1, 1)` Legacy Div + **Muon+WSD** | **`89.0%`** *(**86.1%**)* | `89.8% / `**`73.1%`** | `106.7% / 62.1%` | **`99.3%`** `/ 63.1%` *(65.3%)* | **`117.6%`** | **`91.0%`** | `87.6%` | **`100.8%`** `/ 99.8%` (`0.036`) | `0.8769` |

## Paired Bootstrap 95% CIs vs `F0` (`val_predictions.npz`, 4,000 Resamples)
- **`F4 - F0`:** `ΔIC50_I = -0.0423 [-0.0991, +0.0134]`, `ΔIC50_II = -0.0033 [-0.0311, +0.0247]`, `ΔPPV_II = -0.0025 [-0.0583, +0.0500]` (cross-allele `Δ-ρ = 0.3842`).
- **`F5 - F0`:** `ΔIC50_II = +0.0355 [+0.0072, +0.0648]` (**`p < 0.01`**), `ΔPPV_II = +0.0546 [+0.0167, +0.0917]` (**`p < 0.005`**), cross-allele `Δ-ρ = 0.4563` (`+0.088` over `F0`!).
- **`F6 - F0`:** `ΔPPV_II = +0.0642 [+0.0167, +0.1167]` (**`p < 0.005`**), `ΔIC50_I = +0.0266 [-0.0205, +0.0746]`, `ΔIC50_II = -0.0023 [-0.0301, +0.0255]`, cross-allele `Δ-ρ = 0.4054`.
- **2×2 Super-Additive Interaction (`(F6 - F4) - (F5 - F0)`):** **`+4.2 pp` M6** (`+13.5 - +9.3`).

## Forensics Discovery & Actionable Follow-Up (`0deb6651`)
1. **`CompositeMuonAdamW + WSD` is an unambiguous breakthrough** — lifting `M11M` scratch from `76.1% -> 85.4–89.0%` M6, breaking **`114.7%` `1:999 I`**, **`100.8%` `RT_unseen`**, and **`100.9%` `IM` (`0.0319` RMSE, breaking out ~1,000 steps earlier than AdamW because Muon spectral-RMS normalization bypasses the `0.025` FAMO cap on `ms_backbone`/`im_phys_head`)**, while shrinking checkpoints `24%` (`190 MB -> 145 MB`).
2. **Legacy diversity bucketing bug caught:** Stratifying `aff_quant` by `(mk, ep, det, is_exact)` and `elut_i` by `(mk, len_bin)` distorted conditional prevalence (`aff_quant_ii` `Δexact = -15.2 pp`, injecting `+0.71` to `+0.95 log10` Class II bias and collapsing `fluor_rho` `0.840 -> 0.403`; `elut_i` 9-mers `-15.6 to -17.9 pp`, costing `-6.6 to -8.0 pp` on `1:99/1:999 I`). Fixed by defaulting to **`exogenous_only=True`** (`0deb6651`) and launching `D1`–`D3` in `2026-12-22_2325_antigravity_v9-exogenous-diversity-screen`.
- **Saved artifacts:** `results/{F4_diverse_batch,F5_muon_opt,F6_diverse_muon}/{val_trajectory.jsonl,telemetry.jsonl,summary.json,val_predictions.npz}`; Modal raw checkpoints under `presto-checkpoints:/2026-12-12_presto-v6-unified-causal-dag/`.
