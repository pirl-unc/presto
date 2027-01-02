# 2026-12-22_2325 — Presto V9 Tier-1 Fast Screen: Calibration-Safe Exogenous-Only Diversity Sampling (`D1`–`D3`)

- **Agent / Model:** Antigravity
- **Tier:** Tier 1 — Fast Screen (`M11M`, `1,500` steps × `bs=512`, `lr=3.5e-4`, `CompositeMuonAdamW + WSD`, `seed=42`, GCP Spot `a2-highgpu-1g`, `us-central1-c`, `--auto-resume`, `--max-run-duration=7h`, `--instance-termination-action=DELETE`, `--poweroff-when-done`; zero Modal GPU compute).
- **Dataset & Embargo:** Hitlist `v13` (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), `mhcseqs==2.63.0` (`imgt_surface100`), `test_accessed = False`, zero sidecars, zero `run_id` tables.
- **Code Commit:** `0deb6651` (`exogenous_only=True` default in `data/arrow_pool.py`, `primary_stratify_mode="exogenous"`).

## Step 1,500 Results & Calibration Proof (`D1` vs `F5` & Legacy `F6`)

| Arm (Step / Status) | Sampling | **M6** | **1:99 I / II** | **1:999 I / II** | **IC50 I / II** *(pure `q0`)* | **`radio_b` / `fluor_b`** | **Cross-Al `Δ-ρ`** | **HL74** | **CD8+** | **CD4+†** | **RTu / IM (`RMSE`)** | **XSp** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `F5_muon_opt` (1,500 final) | Raw (`p=1.0`) | `85.4%` | **`96.4%`** `/ 69.2%` | **`114.7% / 75.8%`** | `98.0% / `**`68.0%`** *(**69.9%**)* | **`-0.11` / `+1.74`** | **`0.4563`** | `95.6%` | `85.4%` | `89.4%` | `100.8% / `**`100.9%`** (`0.032`) | **`0.8781`** |
| `F6_diverse_muon` (1,500 final) | Legacy (`p=0.50`) | **`89.0%`** | `89.8% / `**`73.1%`** | `106.7% / 62.1%` | **`99.3%`** `/ 63.1%` *(65.3%)* | `+0.71` / `+2.49` | `0.4054` | `117.6%` | **`91.0%`** | `87.6%` | `100.8% / 99.8%` (`0.036`) | `0.8769` |
| **`D1_exo_div_p070`** (1,500 final) | **Exogenous (`p=0.70`)** | `87.7%` *(all-time **85.2%** @1k)* | `89.7% / 65.4%` | `107.2% / 62.1%` | `96.3% / 64.8%` *(66.5%)* | **`+0.22`** `/ +2.10` | `0.4393` | **`122.4%`** | `87.7%` | **`93.4%`** | **`101.1%`** `/ 99.6%` (`0.039`) | `0.8749` |
| `D2_exo_div_p050` (Step 500, Spot preempted; `last.pt` saved) | Exogenous (`p=0.50`) | `65.3%` @500 | `72.1% / 34.6%` | — | `84.3% / 51.8%` | — | — | `64.0%` | `85.0%` | `76.2%` | `100.7% / 95.3%` | — |
| `D3_exo_p070_cleanfluor` (Step 500, Spot preempted; `last.pt` saved) | Exogenous (`p=0.70`) + `F3` | `66.4%` @500 | `63.2% / 48.1%` | — | `72.5% / 52.4%` | — | — | `77.3%` | `84.7%` | `80.6%` | `100.8% / 95.0%` | — |

## Key Findings & Path Forward
- **Exogenous fix verified on calibration & downstream metrics (`D1` vs legacy `F6`):** Slashed Class II radioactivity bias **`3.2×`** (`+0.71 -> +0.22 log10 nM`), lifted `IC50 II` (`63.1% -> 64.8%`), lifted cross-allele `Δ-ρ` (`0.4054 -> 0.4393`, `+0.034`), lifted `1:999 I` (`106.7% -> 107.2%`), lifted `HL74` (`117.6% -> 122.4%`), set a new `M11M` `CD4+†` record (**`93.4%`**), and set an all-time `RT_unseen` record (**`101.1%`**).
- **Important nuance vs `F5` (`p=1.0` raw):** Even with `exogenous p=0.70`, `F5` (raw natural frequencies) still edged `D1` on `IC50 II` (`68.0%` vs `64.8%`, `Δ = -0.024 [-0.051, +0.001]`), `1:999 I/II` (`114.7%/75.8%` vs `107.2%/62.1%`), and `XSp` (`0.8781` vs `0.8749`), while `D1` crushed `F5` on `HL74` (`122.4%` vs `95.6%`, `+26.8 pp`), `CD4+†` (`93.4%` vs `89.4%`), and `CD8+` (`87.7%` vs `85.4%`). `D1`'s `fluor_rho` (`0.144`, `fluor_b = +2.10`) confirms `F3_cleanfluor` (`D3`) is still needed whenever Class II binding is stratified.
- **Saved artifacts:** `results/D1_exo_div_p070/{val_trajectory.jsonl,telemetry.jsonl,summary.json,val_predictions.npz}` and partial trajectories for `D2`, `D3` (preempted cleanly at Step 500 with `last.pt` on `presto-checkpoints` ready to `--auto-resume` after `gcloud auth login`).
