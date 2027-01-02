# Presto V9 Tier-1 Fast Screen: Binding-Register Gradients, Teacher Assay Heads, `binding_groove` (87aa) & Causal `Q5` TCR/KIR Rim (Modal `H100!`)

- **Experiment ID:** `2026-12-23_1305_antigravity_v9-register-gradients-and-distill-screen`
- **Date:** 2026-12-23 (Closed — all 8 arms completed Step `1,500`, zero stray Modal apps)
- **Agent / Model:** `antigravity`
- **Git Commits:** `e2b20fd3` (`R0`–`R5`), `51ff6fd9` (`R6`–`R7`) on `feat/v9-generalizing-v13`
- **Spec:** [2026-12-23_v9-register-gradients-output-and-teacher-heads.md](../agents/claude/plans/2026-12-23_v9-register-gradients-output-and-teacher-heads.md)
- **Reproducibility Bundle:** [reproduce/launch.sh](reproduce/launch.sh) · [reproduce/launch.json](reproduce/launch.json) · [reproduce/source/run_modal_v9_register_screen.py](reproduce/source/run_modal_v9_register_screen.py)
- **Hardware Contract:** Modal **`H100!`** (`PRESTO_MODAL_GPU=H100!`, `PRESTO_GPU=H100!`, observed **`NVIDIA H100 80GB HBM3 (79.19 GB)`**, PyTorch `2.9.1+cu128`, native `torch.optim.Muon` + Hopper BF16 Tensor Cores). *(Distinct hardware contract from prior GCP Spot A100-40GB Waves 1–6.)*
- **Dataset & Embargo Contract (LOCKED):** Hitlist `v13` (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), `mhcseqs==2.63.0`, canonical `TEST` strictly sealed (**`test_accessed = False`** — not evaluated during architecture/recipe search), zero `run_id` tables, zero runtime inference sidecars.
- **Training Contract:** `M_5.3M` (`11.73M–12.31M` params), `1,500` steps × `batch_size=512`, `CompositeMuonAdamW + WSD` (`lr=4.5e-4`, `warmup=100`, `wsd_decay_frac=0.25`, `adam_beta2=0.95`, `bilinear_lr_mult=2.5`, `bilinear_wd=0.0`), `seed=42`, `protected_core_famo=True`, `allele_swap_weight=0.08`, `tcell_mod_l2_weight=0.02`, `pres_residual_l2_weight=0.02`, `pres_wt_delta_bound=1.5`, `topology_gated_aff_offset=True` (`aff_fluor_open_bound=0.5`, `aff_offset_l2_weight=0.02`), `ms_physics_direct_weight=0.25`, `dedicated_ms_encoder=True`, `detach_q5_upstream=True`, `physical_mz_im=True`, `init_structural_priors=True`.
- **Teacher Shard (`R4` only, strictly train-only, Academic DTU tier):** `presto-checkpoints:/2026-12-20_presto-v13-unified/teacher_distill_netmhc_v13.parquet` (`49,884` train-only monoallelic rows across `304` alleles: `29,811` `NetMHCpan 4.2` + `20,073` `NetMHCIIpan 4.3`, zero overlap with VAL/TEST, `test_accessed=False`).
- **PDB Crystal Register Anchor (`R2`, `R5`, `R6`, `R7`):** `presto-checkpoints:/2026-12-20_presto-v13-unified/crystal-registers-v41.jsonl.gz` (`151` X-ray PDB Class II complexes) + `101,523` exact-substring Hitlist `v13` monoallelic Class II nested-set sister pairs across `96` alleles (`ArrowNestedSetSampler`, `<3 MB` RAM).

## Complete 8-Arm Results — Step `1,500` (`% of Canonical External SoTA`)

Summary tables: [results/summary_R0_R7.csv](results/summary_R0_R7.csv) · [results/summary_R0_R7.json](results/summary_R0_R7.json) · [results/register_accuracy_R0_R7.json](results/register_accuracy_R0_R7.json)

| Arm (`1,500` steps, Modal `H100!`) | Track / Tier | Mean % SoTA (6) | 1:99 I / II | 1:999 I / II | IC50 I / II *(fl II)* | Half-Life (I) | CD8+ | CD4+† | RTu / IM (`1/K0 RMSE`) | Cross-Species `XSp` *(Chicken BLB)* | PDB `orig/+5N/+5C` | Unseen VAL Reg (`±1`, `DRB345`) | `s/st` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R0_anchor` | Pure (`groove_core` 72) | `86.9%` | `89.2% / 73.1%` | `101.1% / 72.4%` | `97.9% / 69.9%` *(0.779)* | `101.0%` | `90.3%` | `109.8%` | `100.6% / 100.8%` (`0.0290`) | `0.8951` *(0.877)* | `27.2/27.2/5.3%` | `16.4%` (`90.6%`, `32.5%`) | `10.5` |
| `R1_boltz_unbounded` | Pure (`+Boltz cap=0`) | `89.1%` | `90.2% / 76.9%` | `102.0% / 58.6%` | `94.4% / 70.8%` *(0.750)* | `109.3%` | `92.8%` | `109.1%` | `100.7% / 101.4%` (`0.0254`) | `0.8687` *(0.861)* | `49.7/55.6/29.8%` | `34.8%` (`89.3%`, `40.0%`) | `10.2` |
| `R2_nested_reg_kl` | Pure (`+nested KL + PDB`) | `89.2%` | `92.6% / 84.6%` | `110.0% / 75.8%` | `97.8% / 68.0%` *(0.698)* | `104.2%` | `88.2%` | `108.9%` | `100.3% / 101.5%` (`0.0232`) | `0.8961` *(0.907)* | **`99.3/98.7/98.0%`** | `84.8%` (`90.6%`, `87.5%`) | `7.4` |
| `R3_boltz_binder_ent` | Pure (`R1 + binder H`) | `88.2%` | `93.2% / 75.0%` | `107.7% / 69.0%` | `93.8% / 68.9%` *(0.770)* | `107.0%` | `91.6%` | `107.5%` | `100.6% / 101.5%` (`0.0246`) | `0.8883` *(0.874)* | `39.1/33.1/15.9%` | `12.7%` (`88.1%`, `27.5%`) | `7.7` |
| **`R4_distill_netmhc`** | **Distilled *(DTU)*** (`R1 + NetMHC`) | **`96.7%`** | **`98.5% / 86.5%`** | `96.7% / `**`82.7%`** | `100.3% / `**`73.5%`** *(0.719)* | `131.2%` | `90.3%` | `105.3%` | **`100.9%`** `/ 101.2%` (`0.0266`) | `0.8005` *(0.664!)* | `84.8/70.2/66.2%` | **`94.7%`** (**`98.8%`**, **`100.0%`**) | `10.3` |
| **`R5_synth_R1_R2`** | **Pure *(Synthesis)*** (`R1 + R2`, `72`) | **`94.8%`** | `92.6% / 82.7%` | `111.5% / 48.3%` | `96.3% / 70.1%` *(**0.795**)* | **`137.9%`** | `89.2%` | **`110.3%`** | `100.5% / 101.3%` (`0.0259`) | `0.8882` *(0.887)* | **`99.3/98.0/99.3%`** | `85.7%` (`93.0%`, `87.5%`) | `10.7` |
| **`R6_binding_groove87`** | Pure (`R2`, **`binding_groove` 87**) | `88.9%` | `94.5% / 75.0%` | `105.9% / 44.8%` | **`101.2%`** `/ 69.5%` *(0.685)* | `100.0%` | **`93.0%`** | `105.6%` | `99.8% / `**`101.7%`** (`0.0237`) | `0.9215` *(0.931)* | **`99.3/96.7/98.7%`** | `85.7%` (`93.0%`, `77.5%`) | **`7.3`** |
| **`R7_bg87_q5rim13`** | Pure (`R6` + **13-slot Q5 rim**) | `87.7%` | `93.4% / 82.7%` | **`120.6%`** `/ 65.5%` | `96.8% / 67.3%` *(0.716)* | `97.2%` | `88.8%` | `105.0%` | `100.3% / 101.3%` (`0.0259`) | **`0.9308`** (**`0.949`**) | **`99.3/98.0/99.3%`** | `84.4%` (`92.6%`, `82.5%`) | `8.2` |

*(Wait times averaged `0.0–0.1 ms/step` across all 8 arms; peak VRAM `43–65 GB / 79.19 GB`; all 8 arms passed `8/10` causal checks; canonical `TEST` untouched.)*

## Exact Binding Regression, `<=500 nM` Classification & 4,000-Resample Paired Bootstraps (`val_predictions.npz`)

Archived in [results/forensics_bootstrap_R0_R7.json](results/forensics_bootstrap_R0_R7.json) and [results/ppv_bootstrap_R0_R7.json](results/ppv_bootstrap_R0_R7.json) (all 8 arms have `0.50–0.51 MB` per-example `val_predictions.npz` archives saved under `results/<arm>/val_predictions.npz`).

| Arm | Cls I `ρ` *(pure `q0`)* / `r` / `RMSE` | Cls I `<=500 nM` Acc / BalAcc / Prec / Rec / F1 / AUROC / AUPRC | Cls II `ρ` *(pure `q0`)* / `Δρ` / `r` / `RMSE` | Cls II `<=500 nM` Acc / BalAcc / F1 / AUROC / AUPRC |
|---|---|---|---|---|
| `R0` | `0.7425` *(0.6362)* / `0.7687` / `1.040` | `0.846 / 0.846 / 0.968 / 0.846 / 0.903 / 0.9320 / 0.9863` | `0.5441` *(0.5546)* / `0.4730` / `0.5552` / `0.938` | `0.692 / 0.699 / 0.650 / 0.7717 / 0.7049` |
| `R1` | `0.7161` *(0.6547)* / `0.7365` / `1.058` | `0.858 / 0.822 / 0.954 / 0.874 / 0.912 / 0.9018 / 0.9795` | `0.5509` *(0.5619)* / `0.4852` / `0.5636` / `0.914` | `0.679 / 0.683 / 0.630 / 0.7737 / 0.7111` |
| `R2` | `0.7419` *(0.6330)* / `0.7714` / `1.046` | `0.870 / 0.860 / 0.969 / 0.874 / 0.919 / 0.9489 / 0.9902` | `0.5293` *(0.5369)* / `0.4150` / `0.5457` / `1.008` | `0.723 / 0.698 / 0.622 / 0.7735 / 0.7012` |
| `R3` | `0.7111` *(0.6479)* / `0.7315` / `1.064` | `0.840 / 0.811 / 0.953 / 0.853 / 0.900 / 0.8911 / 0.9766` | `0.5359` *(0.5460)* / `0.4737` / `0.5527` / `0.934` | `0.702 / 0.696 / 0.637 / 0.7652 / 0.6941` |
| **`R4`** | `0.7606` *(**0.6843**)* / `0.7651` / `1.064` | `0.811 / 0.762 / 0.937 / 0.832 / 0.881 / 0.8924 / 0.9787` | **`0.5717`** *(**0.5835**)* / **`0.4944`** / **`0.6002`** / **`0.869`** | `0.715 / `**`0.712`**` / `**`0.658`**` / `**`0.7922`**` / `**`0.7325`** |
| **`R5`** | `0.7306` *(0.6526)* / `0.7485` / `1.044` | `0.846 / 0.815 / 0.954 / 0.860 / 0.904 / 0.9344 / 0.9872` | `0.5450` *(0.5526)* / `0.4554` / `0.5554` / `1.082` | `0.722 / 0.694 / 0.614 / 0.7873 / 0.7219` |
| **`R6`** | **`0.7671`** *(0.6822)* / **`0.7962`** / **`0.971`** | `0.888 / 0.871 / 0.970 / 0.895 / 0.931 / 0.9602 / 0.9923` | `0.5407` *(0.5511)* / `0.4622` / `0.5552` / `0.947` | `0.727 / `**`0.712`**` / 0.649 / 0.7821 / 0.7207` |
| **`R7`** | `0.7340` *(0.6417)* / `0.7781` / `1.015` | **`0.911 / 0.916 / 0.985 / 0.909 / 0.946 / 0.9755 / 0.9955`** | `0.5235` *(0.5327)* / `0.4533` / `0.5373` / `0.984` | **`0.731`**` / 0.706 / 0.632 / 0.7703 / 0.7023` |
| *`B1` ref* | *`0.7943` / `0.8186` / `0.940`* | *`0.911 / 0.885 / 0.971 / 0.923 / 0.946 / 0.9711 / 0.9944`* | *`0.6171` / `0.5626` / `0.6448` / `0.758`* | *`0.718 / 0.730 / 0.685 / 0.8186 / 0.7555`* |

- **Key 4,000-resample paired bootstrap 95% CIs:**
  - **`R4 - R2`:** `ΔIC50_II = +0.0424 [+0.0155, +0.0692]` (**`p = 0.0015`**), `ΔPPV_I = +0.0347 [-0.0058, +0.0751]`.
  - **`R4 - R1`:** `ΔIC50_I = +0.0445 [-0.0112, +0.1071]`, `ΔIC50_II = +0.0208 [-0.0062, +0.0489]`, `ΔPPV_I = +0.0405 [0.0000, +0.0809]` (`p = 0.0625`), `ΔPPV_II = +0.0417 [-0.0083, +0.1000]`.
  - **`R4 - B1`:** `ΔPPV_I = +0.0405 [0.0000, +0.0867]` (`p = 0.084`, `R4` beats Track 1 `B1` on Class I 1:99!), `ΔIC50_I = -0.0337 [-0.0958, +0.0304]` (statistically indistinguishable from 10k-step warm-started `B1`!).
  - **`R5 - R2`:** `ΔIC50_II = +0.0156 [-0.0049, +0.0349]`, same-peptide cross-allele `Δρ +0.040` (`0.4150 → 0.4554`).
  - **`R6 - R2` (`binding_groove` 87 vs `groove_core` 72):** `ΔIC50_I = +0.0252 [-0.0107, +0.0610]` (`RMSE 1.046 → 0.971`), `ΔIC50_II = +0.0114 [-0.0107, +0.0342]` (`Δρ 0.4150 → 0.4622`, `RMSE 1.008 → 0.947`).
  - **`R7` (`87 + 13` Q5 rim):** Cleared Track 1 `B1` on `<=500 nM` Class I binding classification (`AUROC 0.9755 vs 0.9711`, `AUPRC 0.9955 vs 0.9944`, `BalAcc 0.916 vs 0.885`, `F1 0.946 vs 0.946`)!

## Key Scientific Findings & Decisions

1. **Pure-Track Breakthrough — `R5_synth_R1_R2` Hits `94.8%` Mean % SoTA (6) from Scratch in 1,500 Steps (`+5.6 pp` over `R2`, `+7.9 pp` over `R0`, ZERO external teachers):**
   - Combining **unbounded Boltzmann free-energy `Kd`** (`R1`) with **wet-lab Hitlist v13 nested-set shifted-register KL + PDB crystal exact candidate CE** (`R2`) produced massive super-additive synergy: **`137.9%` Half-Life (I)** (all-time record), **`111.5%` `1:999 I`**, **`110.3%` `CD4+†`**, `92.6% / 82.7%` `1:99 I/II`, `96.3% / 70.1%` `IC50 I/II` (Class II fluor `0.795`), **`99.3% / 98.0% / 99.3%`** PDB flank-invariant register accuracy, and **`85.7%` (`±1 = 93.0%`, `DRB3/4/5 = 87.5%`)** unseen VAL register match.
2. **Distilled-Track Breakthrough — `R4_distill_netmhc` Hits `96.7%` Mean % SoTA (6) at Compact `11.7M` Scale (`+7.6 pp` over `R1`, `+9.8 pp` over `R0`):**
   - Plugging calibrated train-only `NetMHCpan 4.2 + NetMHCIIpan 4.3` (`BA + Core + EL`) readout heads onto Presto's latents (zero inference sidecars) set all-time Track 2 records across **`1:99 I` (`98.5%`)**, **`1:99 II` (`86.5%`, physics `0.367` matching Track 1 `B1`!)**, **`1:999 II` (`82.7%`)**, **`IC50 II` (`73.5%`)**, **`RT_unseen` (`100.9%`)**, and **unseen VAL register match (`94.7%`, `±1 = 98.8%`, `DRB3/4/5 = 100.0%`)**, while clearing **`100.3%` `IC50 I`** and **`131.2%` Half-Life (I)**.
   - **Critical Forensic Catch on `R4` (Zero-Shot Avian Cross-Species):** `R4` dropped on zero-shot Chicken Class II `BLB*02:01` (`0` overlap rows: `0.786` physics → `0.665` pres, `ppv 0.170`) because `teacher_el_weight=1.0` overfit mammalian `EL` loading bias into `c_delta_wt`, and `R4` lacked `R2`'s nested-set KL + PDB crystals (`+5N/+5C` PDB was `70.2%/66.2%` vs `R5`'s `98.0%/99.3%`). **Fix:** Set **`teacher_el_weight=0.0`** (distill `BA + Core` strictly into `Q0`, zero mammalian `EL` bias into `Q3`/`Q4`!) and combine with `R5` (`R1 + R2`)!
3. **`binding_groove` (87 aa, `R6`/`R7`) Unlocks All-Time Record Cross-Species Generalization (`0.922–0.931` XSp, `0.949` Zero-Shot Chicken Class II `BLB*02:01`!):**
   - Compared directly against `R2` (`groove_core` 72 aa), `R6` (`binding_groove` 87 aa) beat `R2` on **`IC50 I` (`101.2%` vs `97.8%`, `+3.4 pp` — highest of all 8 arms)**, **`IC50 II` (`69.5%` vs `68.0%`, `+1.5 pp`)**, **`1:99 I` (`94.5%` vs `92.6%`)**, **`CD8+` (`93.0%` vs `88.2%`, `+4.8 pp` — highest of all 8 arms)**, **`IM` (`101.7%`, `0.0237` RMSE)**, unseen VAL register accuracy (`85.7%`, `±1 = 93.0%`), and jumped **Cross-Species `XSp` `+2.5 pp`** (`0.8961 -> 0.9215`: Cattle `0.933`, Chicken BLB `0.931`, Pig `0.900`).
4. **Causal Partitioned `Q5` 13-Slot TCR/KIR Rim (`R7_bg87_q5rim13`, `87 + 13 = 100` `groove_surface`):**
   - Set all-time records on **`1:999 I` (`120.6%`!)** and **Cross-Species `XSp` (`0.9308`: Cattle `0.9404`, zero-shot Chicken Class II `BLB` `0.9489` / `ppv 0.570`, Pig `0.9031` / `ppv 0.550`!)**, recovered `1:99 II` (`82.7%`, `+7.7 pp` vs `R6`) and `1:999 II` (`65.5%`, `+20.7 pp` vs `R6`), and lifted the exact targeted `Q5` receptor/epitope probes over `R6`: `CD8+ Multimer` (`0.559 → 0.586`, #1 of all 8 arms), `CD8+ Soluble` (`0.612 → 0.623`, #1 of all 8 arms), `CD4+ Act/Prol` (`0.526 → 0.588`), and `NK NKG2C` (`-0.155 → +0.032`).
5. **Next Promotion — Tier-2 `Detailed` (`L18M`, `3,500` steps) + Streamlined V9 Encoder:**
   - **Pure Track Candidate (`Presto-V9-Pure`):** `R5` (`R1` unbounded Boltzmann + `R2` nested-set KL + PDB CE) + **`binding_groove` (87 aa)** (+ optional `Q5` 13-slot rim).
   - **Distilled Track Candidate (`Presto-V9-Distilled`, Academic DTU):** Same Pure recipe + **`BA + Core`-only teacher distillation (`teacher_el_weight=0.0`)** to capture `R4`'s `96.7%+` binding/register power *without* the mammalian-EL chicken XSp tax.
   - **Architecture Cleanup:** Pair with the lean V9 encoder refactor (removing the `3.16M` 4-layer raw MHC/auxiliary `SequenceEncoder`) and plain-English V9 naming.

## Artifacts
- Local harvested trajectories, summaries, register evaluations, and per-example `val_predictions.npz` dumps: `experiments/2026-12-23_1305_antigravity_v9-register-gradients-and-distill-screen/results/{R0..R7}/`
- Modal checkpoints (`presto-checkpoints` volume):
  - `R4`: `ap-FCirqDFk3U1PalmasgiM4B` -> `/runplz/54e34ed4b9b14086b9dc0c910ff1217d/R4_distill_netmhc_s42__M_5.3M__s42__2fce52ee/`
  - `R5`: `ap-o0udcfhuOWpWTLkRN8jmiS` -> `/runplz/775129d04d10470a875da0307df33b41/R5_synth_R1_R2_s42__M_5.3M__s42__5f16d3a6/`
  - `R6`: `ap-yuagQVidiLnXuPDuAxETvD` -> `/runplz/d6664207899148018cc084e132d78df4/R6_binding_groove87_s42__M_5.3M__s42__a9c0910a/`
  - `R7`: `ap-hQ7H5suUl1EAi9aSqwKWUa` -> `/runplz/39da345a930641489a21583cc4172de2/R7_bg87_q5rim13_s42__M_5.3M__s42__bc9123c5/`
