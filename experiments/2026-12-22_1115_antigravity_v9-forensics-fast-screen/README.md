# 2026-12-22 · Presto V9 Forensics-Driven Tier-1 Fast Screen (`mhcseqs==2.63.0`, `F0`–`F3`)

- **Agent / Model:** Antigravity
- **Tier:** Tier 1 — Fast Screen (`M11M`, `1,500` steps × `bs=512`, `lr=3.5e-4` cosine, `seed=42`, `~$6/arm` on GCP Spot `a2-highgpu-1g` A100-40GB, `--auto-resume`, `--max-run-duration=7h`, `--instance-termination-action=DELETE`, `--poweroff-when-done`; zero Modal GPU compute).
- **Dataset & Embargo:** Hitlist `v13` (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), `mhcseqs==2.63.0`, canonical `TEST` strictly sealed (`test_accessed = False`) during model search; zero sidecars, zero `run_id` tables, zero runtime provenance enrichment.
- **Code Commit:** `3b353ca8` (with `9e72ebc2` eval VRAM cleanup on `F1_core72` Step 1,500 eval).
- **Design Spec:** [2026-12-22_v9-forensics-fast-screen.md](../agents/claude/plans/2026-12-22_v9-forensics-fast-screen.md)
- **Runner & Reproducibility:** [code/run_gcp_v9_fast_screen.py](code/run_gcp_v9_fast_screen.py), [reproduce/launch.sh](reproduce/launch.sh), [reproduce/launch.json](reproduce/launch.json)

## Step 1,500 Held-Out Validation Results (`% SoTA` vs Dec 18 & AlphaPeptDeep 1.5.1)

| Arm (Single Factor vs `F0`) | **M6** *(med3)* | **1:99 I / II** | **1:999 I / II** | **IC50 I / II** *(pure `q0`)* | **HL74** | **CD8+** | **CD4+†** | **RTu / IM (`RMSE`)** | **XSp Mean** *(Cow/Chk/Pig)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`F0_anchor_surface100`** (`11.8M`, 100 slots) | `76.1%` *(75.3%)* | `84.8% / 59.6%` | `92.0% / 31.0%` | `95.8% / 63.4%` *(66.1%)* | `70.5%` | `82.4%` | `78.2%` | `99.6% / 96.5%` (`0.068`) | `0.8634` (`0.941/0.816/0.833`) |
| **`F1_core72`** (`11.7M`, **72 `groove_core` slots**) | `77.8%` *(76.3%)* | **`89.0%`** `/ 55.8%` | **`104.3% / 34.5%`** | **`98.5% / 69.3%`** *(**71.4%**)* | `64.5%` | **`89.7%`** | **`90.8%`** | `99.0% / 96.1%` (`0.071`) | **`0.8753`** (**`0.953/0.824/0.849`**) |
| **`F2_topopres`** (`+topology_split_presentation`, `wt_open=0.35`) | `78.0%` *(77.0%)* | `86.9% / 51.9%` | `91.2% / 20.7%` | `94.4% / 63.9%` *(66.6%)* | **`95.5%`** | `75.5%` | `82.9%` | `99.1% / 96.0%` (`0.066`) | `0.8175` (`0.933/`**`0.677`**`/0.843`) |
| **`F3_cleanfluor`** (`+topology_gated_aff_offset`, `l2=0.02`) | `76.6%` *(73.2%)* | `84.8% / 48.1%` | `95.0% / 20.7%` | `93.4% / 66.8%` *(67.8%)* | `84.7%` | `81.8%` | `90.6%` | `99.2% / 95.9%` (`0.066`) | `0.8341` (`0.920/0.779/0.804`) |

## Paired Bootstrap 95% CIs vs `F0` (`val_predictions.npz`, 4,000 Resamples)
- **`F1_core72 - F0`:** `ΔIC50_II = +0.0459 [+0.0206, +0.0735]` (**`p < 0.0005`**!), `ΔIC50_I = +0.0199 [-0.0274, +0.0691]`, `ΔPPV_II = -0.0041 [-0.0667, +0.0583]`, same-peptide cross-allele `Δ-ρ = 0.4357` (vs `F0 0.3688`, `+0.067`).
- **`F2_topopres - F0`:** `ΔIC50_II = +0.0032 [-0.0231, +0.0291]`, `ΔPPV_II = -0.0308 [-0.0750, +0.0167]`, Chicken Class II `BLB` collapsed `-13.9 pp` (`0.8157 -> 0.6769`).
- **`F3_cleanfluor - F0`:** `ΔIC50_II = +0.0256 [-0.0026, +0.0533]` (`fluor_bias` dropped `+2.54 -> +1.75`, `fluor_rho` rose `0.783 -> 0.816`, cross-allele `Δ-ρ = 0.4157`), `ΔPPV_II = -0.0433 [-0.0917, +0.0083]`.

## Decisions & Artifacts
- **PROMOTE `F1_core72` (`imgt_core72`, 72 zero-overflow slots):** Unambiguous winner — statistically significant `+5.9 pp` `IC50 II` (`pure_q0 = 71.4%`), `+12.3 pp` `1:999 I` (`104.3%`), `+7.3 pp` `CD8+`, `+12.6 pp` `CD4+†`, and wins on all 3 cross-species vertebrate cohorts (`0.8753`).
- **REJECT `F2_topopres`:** Hurt Class II `1:99`/`1:999`, `CD8+`, and crashed Chicken Class II `BLB` (`-13.9 pp`).
- **RE-TEST `F3_cleanfluor` ON MUON (`D3`):** Cleanly cut Class II fluorescence bias (`+2.54 -> +1.75`) and lifted `IC50 II` (`+3.4 pp`), tested cleanly atop `D1` in `2026-12-22_2325_antigravity_v9-exogenous-diversity-screen`.
- **Saved per-example `.npz` archives & summaries:** `results/{F0_anchor_surface100,F1_core72,F2_topopres,F3_cleanfluor}/{val_trajectory.jsonl,telemetry.jsonl,summary.json,val_predictions.npz}`; Modal raw checkpoints under `presto-checkpoints:/2026-12-12_presto-v6-unified-causal-dag/`.
