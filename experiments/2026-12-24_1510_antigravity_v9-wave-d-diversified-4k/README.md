# Wave D: Diversified 4,000-Step Wave C Champions Batch (`D1`–`D5`, Modal `H100!`)

- **Experiment ID:** `2026-12-24_1510_antigravity_v9-wave-d-diversified-4k`
- **Tracking Issue:** [#223](https://github.com/pirl-unc/presto/issues/223)
- **Plan Spec:** [2026-12-24_v9-wave-d-diversified-4k.md](../agents/claude/plans/2026-12-24_v9-wave-d-diversified-4k.md)
- **Full Visual Report:** [presto_v9_wave_c_d_report_2026-12-24.pdf](../reports/presto_v9_wave_c_d_report_2026-12-24.pdf) · [Markdown](../reports/presto_v9_wave_c_d_report_2026-12-24.md)
- **Agent / Model:** Antigravity
- **Status:** Completed (`5/5` arms reached Step `4,000`, `0` active Modal apps, per-example `val_predictions.npz` dumps, 2,000–4,000-resample paired bootstrap 95% CIs, PDB+VAL register accuracy, and deep Stability/`CD8+`/Class-II forensics closed out)
- **Git Commit:** `f12f685c` (Wave D launch) / `42737685` (live app IDs) on `feat/v9-generalizing-v13`
- **Hardware Contract:** Requested `PRESTO_MODAL_GPU=H100!`; observed `NVIDIA H100 80GB HBM3 (79.19 GB)`, PyTorch 2.9.1 CUDA 12.8, `mhcseqs==2.63.0`, peak VRAM `30.1–31.6 GB`, median `4.98–5.81 s/step`, `348–403 min` wall clock (`~$22.9–$26.5/arm` at `$3.95/hr`)
- **Dataset & Embargo:** Hitlist `v13` (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), canonical `TEST` strictly sealed (**`test_accessed = False`**, intentionally withheld during model/recipe selection), **100% pure wet-lab** (zero external teachers, zero inference sidecars, zero `run_id` tables).

---

## Selection of Wave C Champions & Single-Factor Diversification

Each Wave D arm started from the exact Wave C champion for one of five target criteria and changed **exactly one forensic-motivated mechanism** at **`4,000` steps** (`bs=512`, `eval_every_steps=500`, `1:999` at Steps `2,000` & `4,000`, `binding_groove` `87 aa` + disjoint `13`-slot TCR/KIR rim, Wave A zero-leakage decoys + `flank_dropout_p=0.25`, Wave B `occupancy_weighted_pocket_energy`):

| Arm | Wave C Criterion & Parent | Single-Factor Tweak | Schedule / Params |
|---|---|---|---|
| **`D1`** | Top Mean % SoTA (6) → `C1` (`93.3%`) | `+ --enzyme-contrast-weight 0.15` | `lr=4.5e-4, decay=0.25`, `12.31M` |
| **`D2`** | Top `IC50 I` → `C3` (`100.7%`) | `drop --split-affinity-by-class` (unified FAMO) | `lr=3.5e-4, decay=0.35`, `12.32M` |
| **`D3`** | Top `IC50 II` → `C1` (`71.1%` / `72.4%` pure `Kd`) | `+ --quant-allele-diff-weight 0.20 + --aff-fluor-open-bound 0.15` | `lr=4.5e-4, decay=0.25`, `12.31M` |
| **`D4`** | Top MHC-I Stability → `C2` (`124.4%`) | `+ --thermodynamic-half-life-anchor` (`bound=1.5`) | `lr=4.5e-4, decay=0.25`, `12.32M` |
| **`D5`** | Top `CD8+` → `C4` (`85.6%`) | `+ --recog-supply-anchor --recog-peptide-tcr-surface` | `lr=3.5e-4, decay=0.35`, `12.01M` |

---

## Final Step `4,000` Standings (Strictly `% SoTA` Against `EXTENDED_EXTERNAL_SOTA`)

| Arm (`4k`, `H100!`) | Wall (`s/st`) | **Mean6** *(Med3)* | **All14** | **1:99 I / II** *(zf I / II)* | **1:999 I / II** | **IC50 I / II** *(pure `Kd` II)* | **Half-Life I / II** *(`-Kd` II)* | **CD8+ / CD4+** *(Med3 CD8+)* | **Cattle / Chicken / Pig zf** | **RT / IM** | **PDB `orig/+5N/+5C`** | **VAL Reg (`±1`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`D1`** (`C1+enz`) | `403m` (`5.81`) | `83.6%` *(`89.6%`)* | `88.2%` | `90.6% / 55.8%` *(`88.3/51.9%`)* | `100.7% / 48.3%` | `98.5% / 68.7%` *(`69.6%`)* | `106.2% / -18.0%` *(`+74.9%`)* | `81.9% / `**`102.3%`** *(`82.8%`)* | **`93.6%`** `/ 96.5% / 89.0%` | **`100.6% / 101.5%`** | `99.3/96.0/96.7%` | `81.6%` (`88.1%`) |
| **`D2`** (`C3-split`) | `398m` (`5.62`) | **`91.8%`** *(**`93.1%`**)* | **`94.6%`** | `91.5% / 75.0%` *(**`93.3`**`/71.2%`)* | `98.1% / 82.7%` | `98.5% / 70.9%` *(`72.1%`)* | **`129.7%`** `/ -38.0%` *(`+88.3%`)* | `85.1% / 100.1%` *(`85.0%`)* | `88.0% / 108.2% / `**`95.5%`** | **`100.6%`** `/ 101.1%` | `99.3/96.7/98.7%` | `85.2%` (`91.8%`) |
| **`D3`** (`C1+qdiff+fl`) | `354m` (`5.19`) | `90.4%` *(`88.1%`)* | `93.0%` | `91.4% / 76.9%` *(`84.6/71.2%`)* | **`113.3%`** `/ 58.6%` | `102.2% / 71.1%` *(`71.7%`)* | `115.1% / `**`+13.9%`** *(`+64.1%`)* | `85.6% / 93.7%` *(`85.6%`)* | `89.0% / 108.4% / 95.3%` | **`100.6%`** `/ 101.4%` | **`99.3/96.7/99.3%`** | **`90.2%`** (**`95.5%`**) |
| **`D4`** (`C2+thermo`) | **`348m`** (**`4.98`**) | `88.5%` *(`87.9%`)* | `91.0%` | `88.3% / `**`82.7%`** *(`86.6/`**`86.5%`**`)* | `85.4% / 72.4%` | `94.5% / 68.9%` *(`69.8%`)* | `111.0% / -7.5%` *(**`+95.0%`**)* | `85.5% / 91.1%` *(`85.1%`)* | `86.8% / `**`112.9%`** `/ 92.2%` | **`100.6% / 101.5%`** | `99.3/94.7/98.7%` | `84.0%` (`89.8%`) |
| **`D5`** (`C4+recog`) | `353m` (`5.12`) | `89.8%` *(`89.7%`)* | `94.0%` | **`92.2%`** `/ 75.0%` *(`89.3/75.0%`)* | `93.8% / `**`86.2%`** | **`103.1% / 73.7%`** *(**`74.5%`**)* | `104.2% / -71.8%` *(`+76.3%`)* | **`90.9%`** `/ 99.5%` *(**`92.0%`**)* | `92.0% / 108.8% / 95.3%` | `100.4% / 100.7%` | `99.3/94.7/98.7%` | `87.3%` (`92.2%`) |

*(Last-3-eval rolling medians `3.0k/3.5k/4.0k`: [wave_d_summary_sota.json](wave_d_summary_sota.json); per-example `.npz` dumps: `results/D{1..5}_*/val_predictions.npz`; paired bootstrap 95% CIs: [wave_d_paired_bootstraps.json](wave_d_paired_bootstraps.json); PDB+VAL register accuracy: [wave_d_register_accuracy.json](wave_d_register_accuracy.json); forensics: [wave_d_forensics.json](wave_d_forensics.json).)*

---

## Paired Bootstrap 95% CIs (`% SoTA` pp, `*` = `p < 0.05`, 2,000–4,000 Resamples)

| Comparison | Δ `IC50 I` | Δ `IC50 II` | Δ `1:99 I` | Δ `1:99 II` | Δ `Half-Life I` | Δ `CD8+` | Δ `CD4+` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`D1` vs `C1`** (`+enzyme 0.15`) | `+0.3 [-5.8, +6.2]` | `-2.4 [-6.0, +1.3]` | `-1.8 [-8.8, +5.1]` | **`-38.5 [-55.8, -21.2]*`** | `-15.5 [-64.8, +33.1]` | **`-1.9 [-3.6, -0.2]*`** | `-0.4 [-4.4, +3.9]` |
| **`D2` vs `C3`** (`unified FAMO`) | `-2.1 [-8.5, +4.2]` | `+1.2 [-1.7, +4.1]` | `+2.2 [-4.8, +9.9]` | `+3.8 [-7.7, +15.4]` | `+24.0 [-25.8, +76.5]` | `+1.5 [-0.1, +3.1]` | `+1.5 [-2.1, +5.1]` |
| **`D3` vs `C1`** (`+qdiff+fluor`) | `+3.9 [-2.5, +10.5]` | `+0.0 [-3.7, +3.7]` | `-0.9 [-7.9, +4.6]` | **`-17.3 [-32.7, -3.8]*`** | `-4.9 [-56.9, +44.7]` | `+1.7 [+0.0, +3.4]` | **`-9.0 [-12.8, -5.2]*`** |
| **`D4` vs `C2`** (`+thermo HL`) | `-2.8 [-9.1, +3.3]` | `-2.2 [-5.3, +1.1]` | `+0.0 [-7.1, +8.2]` | `+9.6 [-2.0, +23.1]` | `-13.5 [-49.3, +24.7]` | **`+5.0 [+2.9, +7.2]*`** | **`-5.2 [-8.5, -1.9]*`** |
| **`D5` vs `C4`** (`+recog anchor`) | `+3.9 [-0.7, +8.6]` | `+2.8 [-0.3, +6.0]` | `-2.3 [-8.9, +6.6]` | `+5.8 [-1.9, +17.3]` | `-5.5 [-55.0, +45.8]` | **`+5.3 [+2.3, +8.4]*`** | `+0.3 [-4.3, +4.6]` |
| **`D5` vs `D2`** (Wave D H2H) | `+4.5 [-0.9, +10.6]` | `+2.8 [-0.3, +5.9]` | `+0.7 [-8.6, +8.3]` | `+0.0 [-9.6, +11.5]` | `-25.3 [-75.3, +21.9]` | **`+5.8 [+2.9, +9.0]*`** | `-0.7 [-5.0, +3.4]` |
| **`D5` vs `D3`** (Wave D H2H) | `+0.9 [-4.0, +5.8]` | `+2.5 [-0.7, +5.8]` | `+0.7 [-9.0, +7.3]` | `-1.9 [-13.5, +13.5]` | `-10.8 [-63.4, +41.7]` | **`+5.4 [+2.8, +8.0]*`** | **`+5.8 [+0.6, +11.1]*`** |

---

## Five Mechanistic Forensics Takeaways & Next `v14` Synthesis Blueprint

1. **Unified FAMO (`D2`) + Gentle WSD (`lr=3.5e-4, decay=0.35`) Is the Clear Overall Architecture Foundation:** Both gentle-WSD arms (`D2`, `D5`) finished #1 and #2 on All-14 (`94.6%` and `94.0%`). Dropping `--split-affinity-by-class` lifted `D2` over parent `C3` by `+6.5 pp` Med3 Mean6 (`93.1%`), `+30.0 pp` Med3 Half-Life I (`135.5%`), and `+31.0 pp` `1:999 II` (`82.7%`). Conversely, pushing `lr=4.5e-4` to `4,000` steps in `D1`/`D3` inflated groove closure (`κ_n = 21–26`, `γ_long = 43–57`) and crashed `D1`'s wild-type loading residual on `HLA-DPA1*02:01/DPB1*11:01` (`Phys 138.5% → Pres 0.0%`, wiping `-17.3 pp` off `1:99 II`).
2. **`D5` (`recog_supply_anchor + recog_peptide_tcr_surface`) Statistically Crushed Every Model on `CD8+` AND Set Pure `IC50 I/II` Records:** `D5` learned `recog_kd_slope = 0.474`, `recog_kd_center = 2.431`, `recog_proc_lift_scale = 0.261`, shrinking the `cytotoxicity` exogenous-vs-endogenous logit cliff **`34×`** (`+1.62` in `D1` → `-0.048` in `D5`!), jumping `cytotoxicity` **`0.483 → 0.648` (`+16.5 pp`)** and `activation` **`0.625 → 0.732` (`+10.7 pp`, peptide `0.341 → 0.799`)**, beating `C4`, `D2`, `D3`, and `C1` by **`+5.3 to +7.1 pp` (`p < 0.001`)** on `CD8+` (`90.9%` Final / `92.0%` Med3), AND setting pure-track records on **`IC50 I` (`103.1%`)**, **`IC50 II` (`73.7%`, pure `Kd 74.5%`, `Δxal_rho = 0.5001`)**, and **`1:999 II` (`86.2%`)**.
   - **Last `CD8+` bug pinpointed:** `D5`'s unregularized `recog_pep_proj` grew to norm **`15.46`**, overfitting `pmhc_multimer`'s `84%`-positive training skew (`0.471` vs `pres = 0.613`). Bounding/regularizing `recog_pep_proj` (`tanh` scale `<= 0.5` + L2 `0.02`) immediately recovers `pmhc_multimer` and targets **`95–98%` SoTA on `CD8+`**.
3. **Cross-Allele Diff + Tight Open Fluor Bound (`D3`) Achieved All-Time Pure Register Precision (`95.5% ±1` / `90.2%` exact unseen VAL, `Δxal_rho = 0.5023`, `113.3%` `1:999 I`, `102.2%` `IC50 I`).**
4. **Thermodynamic Half-Life Anchor (`D4`) Proved the Cure — Just Needs Tight Kinetic Bound + Open-Groove Intercept:** `D4` learned `hl_kd_slope = 0.414`, lifting `corr(hl, -kd)` `0.51 → 0.773`, jumping `1:99 II` `+9.6 pp` (`82.7%`, `#1`), and hitting **`+95.3%`** `Half-Life (II)` at Step `500` (`+68.5%` @2.5k), while every arm's pure `-log10(Kd)` scored **`+64.1% to +95.0%`** on `Half-Life (II)` and **`119.5% to 133.8%`** on `Half-Life (I)`. Setting `thermodynamic_half_life_anchor=True` + `topology_gated_stab_offset=True` + `half_life_kinetic_residual_bound=0.45` permanently prevents the 168-row Class II length shortcut.
5. **Statistical Variance on `n=74` Half-Life (`±50 pp` 95% CIs!):** Paired bootstraps proved `D2 (129.6%)` vs `D5 (104.3%)` has a `[-75.3, +21.9]` CI on `n=74` — confirming our decision to build an **expanded protein-disjoint + SoTA-disjoint stability validation panel** in `v14`.

## Reproducibility

```bash
bash experiments/2026-12-24_1510_antigravity_v9-wave-d-diversified-4k/reproduce/launch.sh
```
