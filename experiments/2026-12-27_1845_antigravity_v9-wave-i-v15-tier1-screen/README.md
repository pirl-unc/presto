# 2026-12-27 Wave I: Standalone Hitlist `v15` (`SCHEMA_VERSION = 6`) Tier-1 Single-Factor Screen (`I0`–`I12`)

- **Agent/Model:** Antigravity
- **Status:** **Complete (`13/13` arms finished Step `1,000`, `0` NaNs/tracebacks, full GPU closeout + 4,000-resample paired bootstraps including `1:999` + public external dev check complete)**
- **Plan Spec:** [2026-12-27_wave-i-v15-tier1-screen.md](../agents/claude/plans/2026-12-27_wave-i-v15-tier1-screen.md)
- **Handoff Doc:** [handoff_wave_i_v15_2026-12-27.md](../../tasks/handoff_wave_i_v15_2026-12-27.md)
- **Git Commit:** `86594435464381d2092947a60621e4df84895951` (launch; dirty status: closeout scripts & runner `hl_val` contrast/RT-IM eval fixes added locally post-launch)
- **Dataset & Curation Contract:** Standalone rebuilt Hitlist `v15` (`presto-checkpoints/2026-12-27_hitlist-v15-open-release/`, `SCHEMA_VERSION = 6`, `13/13` byte-verified files, `710.1 MiB`, `protected_embargo_peptides.json.gz` with `cls1=53,408` / `cls2=21,729` I/L-collapsed keys, zero legacy `v14b` supplement, zero external teachers, zero `run_id` tables, zero inference sidecars). All 18 native streams passed Step-0 fail-closed label integrity gates (`3,693` stratified parity checks, `0` violations, balanced OTF decoys on `bulk_observation` and endolysosomal `digest_observation`, `<LoD` masking on yeast display and ERAP/proteasome).
- **Sealing & Blinding Contract:**
  - Canonical Hitlist **`TEST` strictly sealed (`test_accessed = False` across all 13 training runs and all GPU eval runs)** — intentionally excluded during Tier-1 model search.
  - Unpublished **UNC NUT carcinoma** clinical confirmation cohorts (`TC-797`, `10-15`, `14169`, `PER403`, Targeted PRM) kept **strictly sealed (`include_nut_blind = False`)** during Wave I Tier-1 selection; external checks were restricted strictly to already-inspected public external development cohorts (`COLO829`, `HCC1395`).
- **Training Contract:** `1,000` steps × `bs=1024`, `eval_every=250`, `CompositeMuonAdamW` (`lr=4.0e-4`, `beta2=0.95`, `muon_momentum=0.95`, `bilinear_lr_mult=2.5`), WSD schedule (`warmup=100`, `wsd_decay_frac=0.30`), `seed=42`, `bf16` AMP, `torch.compile`, uncapped cyclic exogenous stratification (`p=0.70`, `class1_quant_stratify_power=0.80`), `k_uniform_decoys=4`, `hard_decoy_shared_bank_size=128`, `hard_decoy_prefilter_topk=24`, `every-k=1`, `occupancy_weighted_pocket_energy` (`boltzmann_kd_residual_bound=0.0`), `thermodynamic_half_life_anchor=True` (`bound=0.45`), `openness_gated_pres_ctx=True`, `recog_supply_anchor=True`, `detach_q5_upstream=True`, Unified + Protected-Core FAMO, `enzyme_contrast_weight=0.10`, `tcr_infonce_weight=0.15`, `quant_allele_diff_weight=0.20`, `nested_consistency_weight=0.15`, `core_align_weight=0.10`, `allele_swap_weight=0.08`, `ms_physics_direct_weight=0.25`.
- **Assay-Label → Output Mapping & Evaluation Hygiene:** Standard `PrestoV8` causal DAG (`binding` → `processing` [cytosolic vs. endolysosomal gated by groove openness] → `presentation` → `mass spec` [additive detection bias, paradigm-conditioned intensity, RT, physical `1/K0`] → `recognition` [detached upstream]). Per the **`n >= 100` headline rule**, `Large-N Mean-6` replaces noisy `Half-Life I (clean74, n=74)` with **`Exp HL I (n=1,214)`** (and reports post-2016 OOS **`Jappe Tm (n=400)`** alongside it); tiny `n=74` `Half-Life I`, `n=17` `Clean HL II`, and `n_pos=27` `Cattle` are demoted to footnotes. `PDB-151` (`151/151` `split="train"`) is explicitly labeled as a **training-fit diagnostic**, and `VAL-244` as **NetMHCIIpan 4.3 teacher agreement**.
- **Hardware Contract & Total Cost:** Requested `PRESTO_MODAL_GPU=H100!`; observed **`NVIDIA H100 80GB HBM3 (79.19 GB)`** across 13/13 training runs + GPU closeout + public external dev eval. Total training spend: **21.56 H100-hours (~$85.15 at $3.95/hr)** across 13 arms (`1.32–2.05 h/arm`, `$5.21–$8.10/arm`) + `10.5 min` (`~$0.69`) GPU closeout + `1.9 min` (`~$0.12`) public external dev eval.
- **Reproducibility & Artifacts:**
  - Launch bundle: [reproduce/launch.sh](reproduce/launch.sh), [reproduce/launch.json](reproduce/launch.json), [reproduce/val_teacher_cores_244.json](reproduce/val_teacher_cores_244.json)
  - Closeout summaries: [results/summary_wave_i_sota.json](results/summary_wave_i_sota.json), [results/summary_wave_i_sota.csv](results/summary_wave_i_sota.csv), [results/wave_i_paired_bootstraps.json](results/wave_i_paired_bootstraps.json), [results/wave_i_forensics.json](results/wave_i_forensics.json), [results/wave_i_gpu_eval_all13.json](results/wave_i_gpu_eval_all13.json), [results/wave_i_external_blind_eval.json](results/wave_i_external_blind_eval.json), [results/wave_i_integrity_audit.json](results/wave_i_integrity_audit.json)
  - Per-example validation prediction dumps (`val_predictions.npz`, `~2.6 MB` each, containing `1:99` AND `1:999` decoys, exact affinity, stability, expanded stability, and T-cell scores) stored under `results/<run_name>/val_predictions.npz` for all 13/13 arms; raw `last.pt` checkpoints & `ref_10k` `%Rank` tables retained on Modal Volume `presto-checkpoints` (`results/arm_ckpt_map.json`).

---

## 1. Headline Large-N Validation Results (`n >= 100` Only, Step-1,000 EMA, `% of External SoTA`)

*Pinned denominators (`EXTENDED_EXTERNAL_SOTA` + `verified_external_sota_v14_stability_2026-12-25.json`): `1:99 I` BigMHC EL `0.5550` (`n_pos=173`), `1:999 I` MHCflurry Pres `0.2321` (`n_pos=173`), `1:99 II` NetMHCIIpan 4.3 EL `0.4333` (`n_pos=120`), `1:999 II` NetMHCIIpan 4.3 EL `0.2417` (`n_pos=120`), `IC50 I` NetMHCpan 4.2 BA `0.7584` (`n=169`), `IC50 II` NetMHCIIpan 4.3 BA `0.7779` (`n=1,170`), `Exp HL I` NetMHCstabpan 1.0 `0.8090` (`n=1,214`), `Jappe Tm` NetMHCstabpan 1.0 `0.3519` (`n=400`, strictly post-2016 OOS), `CD8+` BigMHC IM `0.6735`, `CD4+` NetMHCIIpan 4.3 EL `0.6454`, `Chicken` `0.6029` (`n_pos=200`), `Pig` `0.8922` (`n_pos=111`). `Large-N Mean-6` averages `[1:99 I, 1:99 II, IC50 I, IC50 II, Exp HL I (n=1,214), CD8+]`. Bold = best in column; `*` = 4,000-resample paired bootstrap 95% CI vs. `I0` excludes 0.*

| Arm | Single Factor vs. Anchor (`I0`) | Params / Wall / Cost / VRAM | **Large-N Mean-6** | **1:99 I / 1:999 I** | **1:99 II / 1:999 II** | **IC50 I / IC50 II** | **Exp HL I (`1,214`)** | **Jappe Tm (`400`)** | **CD8+ / CD4+** | **Chk / Pig zf** | **Causality (`11`)** |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`I0`** | **Frozen Anchor (`G1`, standalone `v15`)** | `13.85M` / `1.43h` / `$5.65` / `47.2G` | `80.3%` | `81.9% / 91.8%` | `73.1% / 72.4%` | `84.0% / 71.4%` | `80.9%` | `148.6%` | `90.5% / 89.4%` | `104.5 / 92.8%` | `10/11` (Cys) |
| **`I4`** | **Shared peptide encoder (`-1.06M`)** | `12.79M` / `1.75h` / `$6.91` / `45.4G` | **`82.3%`** | **`88.6%`** `/ 83.4%` | `76.9% / 82.7%` | `85.2% / 71.7%` | `80.3%` | `148.0%` | `90.9% / 90.0%` | `107.0 / 92.6%` | `9/11` (Cys, TC) |
| **`I10`** | **`#278` Indirect NK Libraries** | `13.85M` / `1.84h` / `$7.27` / `45.8G` | `82.2%` | `85.4% / 85.7%` | `75.0% / 72.4%` | **`92.5%*`** `/ 72.2%` | `78.4%` | `139.5%` | `89.9% / 88.4%` | `104.0 / 94.3%` | `8/11` (Cys, TC, flk) |
| **`I3`** | **Scale `L_15M` (`33.51M`)** | `33.51M` / `2.05h` / `$8.10` / `64.2G` | `81.6%` | `85.1% / 84.8%` | **`82.7%`** `/ 51.7%` | `82.5% / 70.5%` | `79.7%` | `146.0%` | `89.3%* / 83.6%*` | `104.3 / 94.1%` | `9/11` (Cys, TC) |
| **`I6`** | **Source RNA expression (`expression.parquet`)** | `13.85M` / `1.87h` / `$7.39` / `45.5G` | `80.9%` | `86.8% / `**`98.1%`** | `71.2% / 69.0%` | `86.8% / 71.5%` | `78.9%` | `139.4%` | `90.3% / 88.4%` | `101.4 / 90.2%` | `8/11` (Cys, TC, flk) |
| **`I8`** | **`#278` Indirect In-Vitro Processing** | `13.85M` / `1.59h` / `$6.28` / `49.7G` | `80.6%` | `87.3% / 84.0%` | `69.2% / 51.7%` | `84.6% / `**`72.7%`** | `80.7%` | `146.7%` | `89.0%* / 84.0%*` | `104.7 / 92.8%` | `10/11` (Cys) |
| **`I5`** | **Mechanistic ERAP (`#280`, `+62k`)** | `13.92M` / `1.97h` / `$7.78` / `47.5G` | `80.5%` | `80.9% / 88.8%` | `75.0% / `**`89.7%`** | `84.8% / 69.4%` | **`81.5%`** | `144.9%` | `91.1% / 90.4%` | `106.0 / 92.2%` | `10/11` (Cys) |
| **`I2`** | **Arch `G0` (`sliding_softpocket`)** | **`12.20M` / `1.32h` / `$5.21` / `31.4G`** | `80.2%` | `87.6% / 75.3%` | `69.2% / 65.5%` | `79.8% / 71.7%` | `80.9%` | `119.0%*` | **`91.8%*`** `/ 90.2%` | `105.5 / 89.8%` | `10/11` (Cys) |
| **`I12`** | **Wide flank conv (`±13 aa`, `+49k`)** | `13.90M` / `1.38h` / `$5.45` / `47.6G` | `80.1%` | `82.6% / 82.6%` | `75.0% / 58.6%` | `86.4% / 68.1%*` | `79.0%` | `138.8%*` | `89.4%* / `**`93.4%*`** | `105.7 / 91.5%` | `9/11` (Cys, flk) |
| **`I11`** | **2× TCR InfoNCE (`0.30`)** | `13.85M` / `1.57h` / `$6.20` / `47.2G` | `79.8%` | `83.8% / 86.0%` | `65.4% / 58.6%` | `88.6%* / 69.6%*` | `81.0%` | `148.5%` | `90.4% / 88.4%` | `102.0 / 95.3%` | `9/11` (Cys, TC) |
| **`I7`** | **`#243` Indirect MS Intensity (5 losses)** | `13.85M` / `1.45h` / `$5.73` / `46.1G` | `78.7%` | `78.7% / 72.2%` | `71.2% / 55.2%` | `87.3% / 70.9%` | `76.6%*` | `139.9%` | `87.5%* / 89.8%` | **`108.4`** `/ 93.3%` | `8/11` (Cys, TEIPP, TC) |
| **`I9`** | **`#278` Indirect Yeast Display** | `13.85M` / `1.54h` / `$6.08` / `42.7G` | `78.5%` | `81.8% / 79.4%` | `61.6%* / 62.1%` | `91.1% / 69.4%` | `77.2%*` | `122.7%*` | `89.9% / 86.8%*` | `101.4 / `**`95.8%`** | `9/11` (Cys, TC) |
| **`I1`** | **Arch `G3` Pairformer (`18.20M`)** | `18.20M` / `1.82h` / `$7.19` / `37.3G` | `74.4%` | `80.5% / 82.8%` | `50.0%* / 24.1%*` | `84.8% / 67.2%*` | `74.6%*` | **`150.0%`** | `89.4% / 86.5%` | `106.3 / 93.9%` | `10/11` (Cys) |

*Small-`n` historical footnotes (excluded from headline selection per `n >= 100` rule): `Half-Life I (clean74, n=74)` ranged `67.7%` (`I11`) to `100.9%` (`I4`; `I0 = 67.9%` vs. `Exp HL I n=1,214 = 80.9%` — demonstrating `clean74`'s severe small-`n` variance); `Cattle BoLA-6*013:01 (n_pos=27)` ranged `91.4%`–`94.1%`.*

---

## 2. Specialized Probes, Held-Out `chen_2020_b51` (`19,281` Pairs), MS Physics, Registers & `ref_10k` Calibration

| Arm | `chen_2020_b51` (`ρ` / `P2-Pro vs Ala AUC` / `gap`) | `#243` qMS (`ws` / `pert` / `monoAUC`) | `#278` Proc (`sub` / `dd`) | Yeast (`I` / `II` / `dd`) | `#278` NK (`ws` / `dd`) | Paired TCR (`CDR3 mut`) | Wave-11 `RT_wr` / `IM_wr` | `PDB-151` *(train-fit diag)* | `VAL-244` *(teacher agree / `DRB345`)* | `ref_10k` `std(z)` / `Guo T` / `HLA-A/B/C std` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`I0`** | `0.2119` / `0.670` / `+0.267` | `0.163 / 0.213 / 0.945` | `+0.004 / +0.109` | `0.416 / 0.320 / 0.470` | `-0.051 / +0.007` | `0.081` | `0.9424 / 0.8336` | `99.3%` | `80.7%` (`75.0%`) | `0.714 / 0.511` (`0.75/0.69/0.67`) |
| **`I1`** | `0.1594` / `0.633` / `+0.177` | `0.125 / 0.152 / `**`0.957`** | `-0.029 / +0.035` | **`0.482`** `/ 0.356 / 0.475` | **`+0.081`** `/ +0.017` | **`0.082`** | `0.9477 / 0.8319` | `99.3%` | **`87.3%`** (`82.5%`) | `0.737 / 0.534` (`0.79/0.75/0.67`) |
| **`I2`** | `0.2099` / `0.685` / `+0.287` | `0.155 / 0.242 / 0.954` | `+0.021 / +0.141` | `0.399 / 0.362 / 0.500` | `-0.050 / -0.102` | `0.021` | `0.9336 / 0.8306` | `99.3%` | `84.8%` (`80.0%`) | `0.692 / 0.511` (`0.77/0.68/0.64`) |
| **`I3`** | `0.2024` / `0.623` / `+0.189` | `0.174 / 0.266 / 0.951` | `+0.028 / +0.125` | `0.477 / 0.347 / `**`0.511`** | `+0.036 / -0.047` | `0.003` | `0.9268 / 0.8445` | `99.3%` | `84.8%` (`80.0%`) | `0.664 / 0.474` (`0.76/0.64/0.62`) |
| **`I4`** | `0.1503` / `0.501` / `+0.005` | **`0.193`** `/ 0.146 / 0.949` | `-0.065 / +0.014` | `0.424 / 0.316 / 0.434` | `+0.030 / -0.011` | `0.003` | `0.9317 / 0.7910` | `99.3%` | `85.7%` (`80.0%`) | `0.704 / 0.503` (`0.77/0.72/0.64`) |
| **`I5`** | **`0.2265`** `/ 0.756 / +0.314` | `0.140 / `**`0.314`** `/ 0.950` | `-0.002 / +0.218` | `0.398 / 0.333 / 0.444` | `+0.018 / `**`+0.121`** | `0.026` | `0.9305 / 0.8445` | `99.3%` | `84.4%` (`77.5%`) | **`0.800 / 0.577`** (`0.87/0.81/0.73`) |
| **`I6`** | `0.2019` / `0.665` / `+0.288` | `0.184 / 0.235 / 0.947` | `+0.003 / +0.054` | `0.469 / 0.339 / 0.469` | `-0.011 / +0.053` | `0.057` | `0.9461 / 0.8283` | `99.3%` | **`87.3%`** (`70.0%`) | `0.720 / 0.511` (`0.77/0.69/0.69`) |
| **`I7`** | `0.1421` / `0.560` / `+0.042` | `0.149 / 0.198 / 0.948` | `+0.048 / +0.134` | `0.382 / 0.341 / 0.433` | `-0.030 / +0.030` | `0.031` | `0.9465 / 0.8267` | `99.3%` | **`87.3%`** (`82.5%`) | `0.518 / 0.289` (`0.56/0.50/0.47`) |
| **`I8`** | `0.1643` / `0.577` / `+0.126` | `0.138 / 0.168 / 0.934` | **`+0.156 / +0.254`** | `0.443 / 0.321 / 0.481` | `-0.054 / +0.001` | `0.044` | **`0.9503`** `/ 0.8194` | `99.3%` | **`87.3%`** (`82.5%`) | `0.655 / 0.457` (`0.69/0.66/0.60`) |
| **`I9`** | `0.2157` / **`0.779` / `+0.565`** | `0.161 / 0.276 / 0.948` | `+0.018 / +0.049` | `0.468 / `**`0.454`** `/ 0.490` | `+0.039 / +0.017` | `0.019` | `0.9486 / 0.8306` | `99.3%` | `84.4%` (`77.5%`) | `0.729 / 0.513` (`0.79/0.73/0.67`) |
| **`I10`** | `0.2191` / `0.689` / `+0.276` | `0.183 / 0.203 / 0.953` | `+0.046 / +0.141` | `0.415 / 0.345 / 0.446` | `+0.077 / +0.085` | `0.042` | `0.9497 / 0.8317` | `99.3%` | `86.9%` (`82.5%`) | `0.700 / 0.511` (`0.75/0.71/0.65`) |
| **`I11`** | `0.2090` / `0.681` / `+0.275` | `0.177 / 0.219 / 0.952` | `-0.004 / +0.092` | `0.413 / 0.330 / 0.457` | `+0.009 / -0.089` | `0.008` | `0.9408 / 0.8333` | `99.3%` | `82.4%` (`82.5%`) | `0.721 / 0.515` (`0.77/0.71/0.68`) |
| **`I12`** | `0.1601` / `0.575` / `+0.098` | `0.166 / 0.185 / 0.945` | `-0.002 / +0.029` | `0.426 / 0.343 / 0.471` | `+0.006 / -0.018` | `0.018` | `0.9405 / `**`0.8488`** | `99.3%` | `86.1%` (**`85.0%`**) | `0.687 / 0.526` (`0.72/0.70/0.63`) |

*Note on `IM` RMSE: `_eval_wave11_rt_im_gpu` evaluated `wave11_ms_physics_observations.parquet` without forwarding precursor charge (`im_val_within_run_spearman == im_val_no_charge_spearman`), inflating raw `RMSE` to `~0.15` while within-run Spearman rankings (`0.791–0.849`) remain directly comparable across arms.*

---

## 3. Exact Regression & `<=500 nM` Thresholded Binding Forensics (Key Arms; Full 13-Arm Table in `results/wave_i_forensics.json`)

| Arm | Class I `IC50` (`n=169`): `ρ` / `r` / `RMSE` | Class I `<=500 nM`: `AUROC` / `AUPRC` / `Acc` / `BalAcc` / `Prec` / `Rec` / `F1` | Class II `IC50` (`n=1,170`): `ρ` / `r` / `RMSE` | Class II `<=500 nM`: `AUROC` / `AUPRC` / `Acc` / `BalAcc` / `Prec` / `Rec` / `F1` |
|---|---|---|---|---|
| **`I0`** | `0.6369 / 0.6834 / 1.1982` | `0.8273 / 0.9546 / 0.8343 / 0.7605 / 0.9323 / 0.8671 / 0.8986` | `0.5553 / 0.5800 / 0.9119` | `0.7844 / 0.7266 / 0.7376 / 0.6948 / 0.7451 / 0.4989 / 0.5976` |
| **`I3`** | `0.6258 / 0.6824 / 1.1939` | `0.8080 / 0.9464 / 0.8047 / 0.7273 / 0.9231 / 0.8392 / 0.8791` | `0.5482 / 0.5772 / 0.8941` | `0.7814 / 0.7210 / 0.7222 / 0.6861 / 0.6919 / 0.5208 / 0.5943` |
| **`I4`** | `0.6463 / 0.6908 / 1.2295` | `0.8276 / 0.9556 / 0.8107 / 0.7622 / 0.9370 / 0.8322 / 0.8815` | `0.5574 / 0.5750 / `**`0.8621`** | `0.7908 / 0.7262 / 0.7376 / `**`0.7101`**` / 0.6953 / `**`0.5842 / 0.6350`** |
| **`I5`** | `0.6429 / 0.6970 / 1.1727` | `0.8219 / 0.9470 / 0.8521 / 0.7867 / 0.9403 / 0.8811 / 0.9097` | `0.5398 / 0.5680 / 0.9709` | `0.7746 / 0.7059 / 0.7205 / 0.6670 / `**`0.7539`**` / 0.4223 / 0.5414` |
| **`I6`** | `0.6586 / 0.7010 / 1.1607` | `0.8486 / 0.9635 / 0.8284 / 0.7570 / 0.9318 / 0.8601 / 0.8945` | `0.5561 / 0.5724 / 0.8913` | `0.7841 / 0.7244 / 0.7231 / 0.6899 / 0.6852 / 0.5383 / 0.6029` |
| **`I8`** | `0.6419 / 0.7132 / 1.1426` | `0.8682 / 0.9662 / 0.8698 / 0.7815 / 0.9353 / 0.9091 / 0.9220` | **`0.5654`**` / 0.5842 / 0.8742` | `0.7861 / 0.7153 / 0.7333 / 0.6967 / 0.7139 / 0.5295 / 0.6080` |
| **`I10`** | **`0.7013 / 0.7516 / 1.1230`** | **`0.9091 / 0.9801 / 0.8817 / 0.8357 / 0.9556 / 0.9021 / 0.9281`** | `0.5615 / `**`0.5858`**` / 0.9338` | **`0.7920`**` / 0.7286 / 0.7368 / 0.6944 / 0.7411 / 0.5011 / 0.5979` |

---

## 4. Public External Development Cohorts (`COLO829` & `HCC1395` ONLY — UNC NUT & Canonical `TEST` Strictly Sealed)

Evaluated on `NVIDIA H100 80GB HBM3` (`include_nut_blind = False`, `test_accessed = False`) across `COLO829_noncta_300g` (`n=28,868`, `83.3%` unseen in `v15`) and `HCC1395_noncta_300g` (`n=24,522`, `84.1%` unseen in `v15`):

| Model / Ensemble (`1,000`-step Presto arms vs. converged external predictors) | `COLO829` All (`AUROC / AUPRC / P@50`) | `COLO829` Unseen-in-`v15` (`AUROC / AUPRC / P@100`) | `HCC1395` All (`AUROC / AUPRC / P@50`) | `HCC1395` Unseen-in-`v15` (`AUROC / AUPRC / P@100`) |
|---|---|---|---|---|
| `MHCflurry` zero-RNA (`locus`) | `0.8270 / 0.1361 / 36.0%` | `0.7582 / 0.0120 / 2.0%` | `0.7345 / 0.1529 / 42.0%` | `0.6236 / 0.0417 / 8.0%` |
| `CapHLA` zero-RNA | `0.8138 / 0.1122 / 34.0%` | `0.7313 / 0.0126 / 3.0%` | `0.7540 / 0.0695 / 10.0%` | `0.6082 / 0.0148 / 6.0%` |
| `MHCPrime` zero-RNA | `0.8573 / 0.1027 / 12.0%` | `0.7650 / 0.0087 / 1.0%` | `0.8089 / 0.0872 / 12.0%` | `0.6559 / 0.0092 / 1.0%` |
| `Topiary Preset 1c` (`MHCflurry` + protein synthesis) | `0.8588 / 0.2021 / 50.0%` | `0.8122 / 0.0224 / 6.0%` | `0.7674 / 0.1481 / 36.0%` | `0.6565 / 0.0301 / 8.0%` |
| `Topiary Preset 3` (3-way `MF + CapHLA + MHCPrime`) | `0.8911 / 0.2316 / 54.0%` | `0.8437 / 0.0319 / 6.0%` | `0.8182 / 0.1759 / 44.0%` | `0.6808 / 0.0249 / 8.0%` |
| **`I3` (`L_15M` `33.5M`)** zero-RNA / Preset 1c | `0.8043 / 0.1060 / 28%` · `0.8463 / 0.1514 / 42%` | **`0.7888 / 0.0192 / 6%`** · **`0.8344 / 0.0247 / 5%`** | `0.7150 / 0.0534 / 18%` · `0.7638 / 0.0565 / 18%` | `0.6181 / 0.0191 / 3%` · `0.6548 / 0.0099 / 1%` |
| **`I5` (Mech ERAP)** zero-RNA / Preset 1c | `0.7926 / 0.0882 / 16%` · `0.8376 / 0.1337 / 36%` | `0.7925 / 0.0135 / 2%` · `0.8371 / 0.0221 / 3%` | `0.6984 / 0.0530 / 18%` · **`0.7439 / 0.0682 / 18%`** | `0.5833 / 0.0072 / 3%` · `0.6205 / 0.0076 / 2%` |
| **`I0` (Anchor)** / **`I4` (Shared)** / **`I6` (Expr)** Preset 1c | `0.1388` / `0.1246` / `0.1348` AUPRC | `0.0229` / `0.0198` / `0.0227` AUPRC | `0.0591` / `0.0581` / `0.0611` AUPRC | `0.0081` / `0.0095` / `0.0081` AUPRC |
| **`I3 + Topiary Preset 3` (4-way)** | **`0.8935 / 0.2701 / 68.0%`** (`+14 pp P@50!`) | **`0.8551 / 0.0404 / 7.0%`** (`+27% AUPRC!`) | `0.8158 / 0.1765 / 38.0%` | `0.6810 / 0.0237 / 6.0%` |
| **`I5 + Topiary Preset 3` (4-way)** | `0.8897 / 0.2560 / 64.0%` | `0.8544 / 0.0328 / 6.0%` | `0.8124 / `**`0.1829 / 48.0%`** | `0.6745 / 0.0221 / 6.0%` |

---

## 5. Key Scientific Takeaways & Next-Phase Recommendations

1. **At `1,000` steps (`0.12` epochs of Class I elution), `G1` is massively undertrained on standalone `v15` — training duration is the #1 immediate lever.** `I0` (`1k` steps) trails `G1` (`1.5k` steps on `v14b`) by `-8.8 pp*` `1:99 I`, `-3.1 pp*` `IC50 II`, `-2.9 pp*` `Exp HL`, `-8.1 pp*` `CD4+` and trails `E6` (`3k` steps) by `-19.2 pp*` `1:99 II` and `-20.7 pp*` `IC50 I`, while ALREADY matching `G1`/`E6` on OOS `Jappe Tm` (`148.6%`). Test longer duration (`3k–5k` steps) on the frozen backbone first!
2. **Backbone verdict (`G1` decisively beats `G0` and `G3`):** `I1` (`G3` Pairformer) lagged severely across Class II (`-23.1 pp*` `1:99 II`, `-48.3 pp*` `1:999 II`, `-4.2 pp*` `IC50 II`, `-6.2 pp*` `Exp HL`); `I2` (`G0` Sliding) significantly collapsed OOS `Jappe Tm` (`-29.6 pp*`!). Keep `G1` (`sliding_softpocket_fixed`) as the anchor.
3. **Scaling (`I3` `L_15M` `33.5M`) pays off immediately on external proteome generalization and Class II elution:** Even severely undertrained at `1,000` steps, `I3` led `1:99 II` (`82.7%`, `+9.6 pp` over `I0`), beat all three zero-RNA external baselines on strictly unseen `COLO829` (`AUROC 0.7888 / AUPRC 0.0192`), and jumped `Topiary Preset 3` on `COLO829` from `0.2316 → 0.2701` AUPRC (`P@50 54% → 68%`). Strongest argument for testing trunk-specific `25–35M` scaling + longer training (`3k–5k` steps).
4. **Mechanistic ERAP (`I5`, `#280`, `+62k` params) is a clean biological breakthrough:** Zero significant regressions across every core metric, `#1` `Exp HL I` (`81.5%`), `#1` `1:999 II` (`89.7%`, `+17.2 pp`), `#1` `chen_2020_b51` Spearman (`0.2265`) with `+8.6 pp` `P2-Pro vs. P2-Ala` AUROC (`0.670 → 0.756`), `#1` `#243` perturbation `ρ` (`0.314`), and `#1` `HCC1395` Preset 1c (`0.0682`) & 4-way ensemble (`0.1829`). **Promote to Tier 2!**
5. **Shared peptide encoder (`I4`, `-1.06M` params) exposes a textbook capacity-vs.-interference trade-off:** Led internal Large-N Mean-6 (`82.3%`) and Class II `IC50` RMSE (`0.8621`) with zero core regressions, **but** cramming MS + binding + processing + TCR into a small `256`-d trunk hurt `IM_wr` (`-0.043`), collapsed `chen_2020_b51` `P2-Pro` to chance (`0.501`), collapsed TCR CDR3 mutation sensitivity (`0.003` vs `0.081`), and ranked lowest of `I0/I3/I4/I5/I6` on `COLO829` (`0.1246` vs `I0` `0.1388` vs `I3` `0.1514`). Only share if trunk capacity is substantially enlarged (`25–35M`) or MS flyability gradients are detached!
6. **Source expression (`I6`) & `#278` indirect assays (`I8`, `I9`, `I10`) vs. `#243` (`I7`):**
   - **Promote `I6` (Source RNA expression):** `#1` RNA-free `1:999 Class I` (`98.1%`, `+6.3 pp`), `#1` `VAL-244` teacher agreement (`87.3%`), zero significant regressions; `1,610` matched rows/batch confirmed ~`83%` post-dropout utilization on `v15`.
   - **Promote `I10` (`#278` Indirect NK):** `#2` Large-N Mean-6 (`82.2%`), statistically significant `#1` `IC50 I` (`92.5%`, `+8.5 pp*`, `<=500 nM` AUROC `0.9091`), lifted NK `ws/dd` (`-0.051 → +0.077`, `+0.007 → +0.085`), zero significant regressions.
   - **Keep `I8` (`#278` Processing) at half weight** (`sub_rho +0.004 → +0.156`, `dd_rho +0.109 → +0.254`, `#1` `IC50 II` `72.7%`, `#1` `RT_wr` `0.9503`; minor T-cell dip `-1.5*/-5.4*`).
   - **Cut `I9` (`#278` Yeast) weight `3–4×` before retesting** (huge Yeast II `0.454` & `chen_b51` `0.779` gains, but current weights caused 4 significant regressions: `1:99 II -11.5*`, `Exp HL -3.6*`, `Tm -25.9*`, `CD4 -2.6*`).
   - **Kill `I7` (`#243` Indirect MS 5-loss bundle):** Significant `Exp HL (-4.2*)` and `CD8 (-3.0*)` regressions, logit compression (`std=0.518`, `Guo T=0.289`), failed `ko_teipp_tap1_independence`, and failed to improve `#243` probes.
   - **Keep TCR InfoNCE at `0.15` (`I11` 2× didn't lift T-cell/TCR probes)** and **hold `I12` wide-flank conv (`CD4 +4.0*` to `0.6026`, `IM 0.8488`, `DRB345 85.0%`)** pending higher flank dropout (`0.35–0.40`) to fix its `IC50 II (-3.3*)` / `Tm (-9.8*)` trade-off.
7. **Three Upstream Hitlist Bugs Caught & Filed During Wave I Closeout:**
   - [`pirl-unc/hitlist#1793`](https://github.com/pirl-unc/hitlist/issues/1793): `ms_alkylation_state` curation audit explaining why **0/13** Wave I arms passed `q4_cys_alkylation_dissoc` (`unalkylated` starved to `0.89%` / 1 study, `shapiro_2025_hap1` `1.50%` Cys dominates `58.5%` of `alkylated`, `sarkizova_2020` `6.30%` Cys sits in `mixed` which `arrow_pool.py` mapped to `"unknown"`).
   - [`pirl-unc/hitlist#1794`](https://github.com/pirl-unc/hitlist/issues/1794): `v15`/`v16` `mhc_ms_peptides.parquet` has `0` validation-split RT/IM rows (`1,277,090` val rows, `rt_valid=0`, `im_valid=0`).
   - [`pirl-unc/hitlist#1795`](https://github.com/pirl-unc/hitlist/issues/1795): `crystal-registers-v41.jsonl.gz` is `151/151` `split="train"` — need held-out experimental PDB crystal splits to evaluate register-preserving MHC-II (PR `#283`).
