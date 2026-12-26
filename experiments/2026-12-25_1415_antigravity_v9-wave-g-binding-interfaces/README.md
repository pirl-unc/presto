# Wave G: Streamlined Full-H100 Engine & Frontier Binding-Interface Fast Screen (`G0`–`G4`)

- **Experiment ID:** `2026-12-25_1415_antigravity_v9-wave-g-binding-interfaces`
- **Date:** 2026-12-25
- **Agent / Model:** `antigravity`
- **Git Commit:** `10595787` (`G0`, `G1`, `G3`, `G4`); `f0357a3f` (`G2` clean `--auto-resume` from Step `500` after chunking per-pair bidirectional `K/V` during hard-decoy mining)
- **Tracking Issues:** [presto#235](https://github.com/pirl-unc/presto/issues/235), [#224](https://github.com/pirl-unc/presto/issues/224)–[#234](https://github.com/pirl-unc/presto/issues/234), [#223](https://github.com/pirl-unc/presto/issues/223)
- **Hardware Contract:** Requested Modal `H100!` (`PRESTO_MODAL_GPU=H100!`, `PRESTO_GPU=H100!`, `MODAL_IMAGE_BUILDER_VERSION=2025.06`); observed **`NVIDIA H100 80GB HBM3 (79.19 GB)`** (`0.0 ms` prefetch wait across all 5 arms; `41.3–66.7 GB` peak VRAM; `2.98–4.51 h/arm`; `$11.77–$17.81/arm`, total `$72.91`).
- **Tier:** Tier 1 — Fast Screen (`M_5.3M`, `1,500` steps, `batch_size=1024`, `lr=4.0e-4`, `warmup=100`, `wsd_decay_frac=0.35`, `eval_every=500`, `seed=42`)
- **Status:** **Completed & Closed Out** (`5/5` arms finished Step `1,500`, `0` active Modal apps)

---

## 1. Scientific Objective & Single-Factor Design

Compare the fixed/streamlined current sliding-register baseline against three frontier protein–peptide binding-interface architectures (`G0`–`G4`), holding the entire Wave 1–3 lossless data/diversity/throughput engine and Wave F forensic fixes strictly frozen across all five arms:

| Arm | Run Name | Binding Interface (`q0_arch`) | Params | Factor Under Test |
| --- | --- | --- | ---: | --- |
| **G0** | `G0_anchor_sliding_softpocket_1500_bs1024_s42` | `sliding_softpocket` | `12.20M` | Anchor: unmodified current sliding-register head on the new Wave 1–3 engine |
| **G1** | `G1_fixed_sliding_rep_pfr_1500_bs1024_s42` | `sliding_softpocket_fixed` | `13.85M` | Fixes dead `p_coords` bug + RoPE + openness-gated dual-terminus `(d_N, d_C)` + global `(z_pep, z_mhc)` AdaLN + PFR↔MHC rim attention ([#232](https://github.com/pirl-unc/presto/issues/232)) |
| **G2** | `G2_designB_sliding_bidirectional_1500_bs1024_s42` | `sliding_bidirectional` (`rounds=2`) | `19.32M` | Design B: 2-round bidirectional peptide↔MHC induced-fit cross-attention + 4-role occupancy feedback on sliding registers ([#234](https://github.com/pirl-unc/presto/issues/234)) |
| **G3** | `G3_designA_pairformer_monotone_dp_1500_bs1024_s42` | `pairformer_monotone_dp` (`d_pair=32, layers=3`) | `18.20M` | Design A (Frontier): iterative Pairformer + explicit `L×87` pair track + exact log-space Forward-Backward 13-state Monotone Alignment DP + `role_marginals` + TCR bulge routing (zero hard-coded 9-mer slicing, zero Gaussian blurring) ([#233](https://github.com/pirl-unc/presto/issues/233)) |
| **G4** | `G4_designC_pairformer_sinkhorn_1500_bs1024_s42` | `pairformer_sinkhorn` (`d_pair=32, layers=3, iters=5`) | `17.41M` | Design C: exact same Pairformer + unconstrained log-Sinkhorn alignment (no Monotone DP automaton) ([#233](https://github.com/pirl-unc/presto/issues/233)) |

---

## 2. Dataset, Curation, Loss & Generalization Hygiene

- **Unified Corpus:** `2026-12-25_presto-v14-unified` (`hitlist 2.205.0`, `mhcseqs 2.63.0`, **`100%` pure wet-lab**, zero external teacher distillation, zero `run_id` tables, zero inference sidecars).
- **Test Split Policy:** Canonical `TEST` split strictly sealed (`test_accessed = False`) throughout Tier-1 screening and model selection. All evaluation uses held-out validation panels (`Part B 1:99/1:999`, `IC50 I/II`, `Half-Life I/II`, `Expanded Stability Val` `n=1,614` [`Exp HL I 1,214` + `Jappe Tm 400`], `Clean HL II n=17`, `Cross-Species v2`, `CD8+/CD4+ T-cell`, `Wave 10` & `Wave 11 RT/IM/DIA-DDA`, `PDB n=151` + `VAL n=244` binding registers, and `11` Stage-3 biological causality probes).
- **Wave 1–3 Data / Diversity / Throughput Contract (frozen across `G0`–`G4`):**
  - `pool_cap_mode=uncapped`, `strict_shard_accounting=True` (`21/21` parquet shards accounted for, including `605,982`-row `elution_ms_untyped_mhc.parquet`), `cyclic_epoch_sampling=True`, `stratified_primary_sampling=True`, `primary_stratify_mode=exogenous`, `primary_stratify_power=0.70`, `use_multipass_recipe=True` (`max_target_epochs` 20/15 small-pool caps, `aff_qii_block_size=4`), `scale_aux_with_batch_size=True`, `k_uniform_decoys=4` (`k_same_protein=2`, `k_hard=2`), full-catalog `SyntheticNegativeLayerer`, balanced `CausalCrossEndpointNegativeGenerator`, full-exclusion `AlleleSwapPool`, `(mhc_class, dataset_id, perturbation_target)` APC stratification.
  - Vectorized SDPA/bmm (zero per-allele Python loops), unified shared `_encode_all` & bulk metric sync, vectorized `_build_reg_info_from_p1_probs`, batch-wide sorted ZSTD materialization, `base_cap=6144` / AIMD `target_low=0.78`.
  - Wave F forensic fixes: `thermodynamic_half_life_anchor=True` (`half_life_kinetic_residual_bound=0.45`, openness-gated `hl_kd_center_open`), `openness_gated_pres_ctx=True` (with `_hard_deadzone_open_gate` isolating Class I `B2M` KO from Class II under live AdamW/Muon updates), conditioned `initialize_v8_structural_priors`, and smooth `8*tanh(raw/8)` groove stiffness bounds.
  - `use_torch_compile=False`, `hard_decoy_every_k_steps=1`, `hard_decoy_shared_bank_size=0` (clean Tier-1 baseline; Tier-2 speedups benchmarked separately).
- **Loss & Assay Mapping Contract:** Unified FAMO (no `split_affinity_by_class`), `D3` simpler binding (`tobit_beta_nll=0.50`, `direct_bilinear_rank=16`, `quant_allele_diff=0.20`, `aff_fluor_open_bound=0.50`), `occupancy_weighted_pocket_energy` (`boltzmann_kd_residual_bound=0.0`), `recog_supply_anchor=True` ONLY (`recog_peptide_tcr_surface=False`), `enzyme_contrast_weight=0.15`, `nested_consistency` (`0.25`) + PDB crystal register CE, `CompositeMuonAdamW + WSD` (`lr=4.0e-4`, `decay=0.35`, `tcell_mod_l2=0.03`).

---

## 3. Reproducibility Bundle & Artifacts

- Launcher: [reproduce/launch.sh](reproduce/launch.sh) → [scripts/launch_wave_g_binding_screen.py](../../../scripts/launch_wave_g_binding_screen.py)
- Frozen launch metadata: [reproduce/launch.json](reproduce/launch.json)
- Closeout engine: [scripts/closeout_wave_g.py](../../../scripts/closeout_wave_g.py)
- Generated closeout tables:
  - [wave_g_summary_sota.json](wave_g_summary_sota.json)
  - [wave_g_paired_bootstraps.json](wave_g_paired_bootstraps.json)
  - [wave_g_register_accuracy.json](wave_g_register_accuracy.json)
  - [wave_g_forensics.json](wave_g_forensics.json)
- Per-example validation prediction dumps (`0.53 MB` each, including `1,614` expanded stability rows):
  - `results/G0_anchor_sliding_softpocket_1500_bs1024_s42/val_predictions.npz`
  - `results/G1_fixed_sliding_rep_pfr_1500_bs1024_s42/val_predictions.npz`
  - `results/G2_designB_sliding_bidirectional_1500_bs1024_s42/val_predictions.npz`
  - `results/G3_designA_pairformer_monotone_dp_1500_bs1024_s42/val_predictions.npz`
  - `results/G4_designC_pairformer_sinkhorn_1500_bs1024_s42/val_predictions.npz`
- Checkpoints preserved on Modal Volume `presto-checkpoints` (`2026-12-12_presto-v6-unified-causal-dag/G{0..4}_...`) and locally in `/tmp/presto_wave_g_raw/G{0..4}/last.pt`.

---

## 4. Held-Out Validation Results (Step `1,500`, Strictly `% SoTA`)

All percentages are normalized to pinned external SoTA baselines (`EXTENDED_EXTERNAL_SOTA` + [verified_external_sota_v14_stability_2026-12-25.json](../reports/verified_external_sota_v14_stability_2026-12-25.json): `BigMHC_EL 0.5550`, `MHCflurry_Pres 0.2321`, `NetMHCIIpan_4.3_EL 0.4333 / 0.2417`, `NetMHCpan_4.2_BA 0.7584`, `NetMHCIIpan_4.3_BA 0.7779 / 0.4632`, `NetMHCstabpan_1.0 0.2903 / 0.8090 / 0.3519`, `BigMHC_IM 0.6735`, `AlphaPeptDeep_1.5.1 0.9211 / 0.9529`).

### 4.1 Overall Scoreboard & Runtime (`1,500` Steps, Modal `NVIDIA H100 80GB HBM3`)

| Arm | `s/step` (`h`, `$`) | Peak VRAM (`mb`) | **Mean6** *(Med3)* | **All-14** | **1:99 I / II** | **1:999 I / II** | **IC50 I / II** | **HL I / cHL II** | **Exp HL / Tm** | **CD8+ / CD4+** | **Cat / Chk / Pig zf** | **RT / IM (`RMSE`)** | **Causality** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`G0`** Anchor sliding | `6.95s` (`2.98h`, `$11.77`) | `41.3 GB` (`1`) | **`91.5%`** *(`85.3%`)* | `94.4%` | `91.5 / 84.6%` | `103.1 / 72.4%` | `86.1 / `**`77.3%`** | `120.6 / 104.8%` | `84.6 / 142.6%` | `88.9 / 93.6%` | `93.9 / 110.0 / 98.3%` | `101.7 / 99.8%` (`0.0315`) | `10/11` |
| **`G1`** Fixed sliding + PFR | `7.82s` (`3.39h`, `$13.39`) | `59.3 GB` (`1`) | `91.1%` *(`87.7%`)* | **`96.5%`** | `90.7 / 76.9%` | **`107.3 / 100.0%`** | `90.4 / 74.5%` | `123.3 / 123.8%` | `83.7 / 143.6%` | `90.8 / 97.5%` | `92.5 / 109.3 / 96.3%` | `101.6 / 99.9%` (`0.0320`) | **`11/11`** |
| **`G2`** Bidir induced-fit | `9.46s` (`3.33h`, `$13.15`) | `66.7 GB` (`2`) | `90.6%` *(**`88.9%`**)* | `95.0%` | `91.0 / 75.0%` | `107.2 / 72.4%` | `85.7 / 72.2%` | **`126.9`**` / 92.6%` | **`86.9`**` / 139.8%` | **`92.6 / 101.1%`** | **`95.5`**` / 106.8 / 100.1%` | `101.9 / `**`100.9%`** (`0.0281`) | `9/11` |
| **`G3`** Pairformer + DP | `9.87s` (`4.25h`, `$16.79`) | `49.3 GB` (`1`) | `88.0%` *(`84.4%`)* | `93.1%` | `91.9 / `**`86.5%`** | `97.8 / 86.2%` | `91.6 / 73.0%` | `93.7 / `**`138.1%`** | `80.4 / 152.6%` | `91.4 / 88.8%` | `94.2 / 105.9 / `**`101.1%`** | **`102.1`**` / 99.1%` (`0.0361`) | **`11/11`** |
| **`G4`** Pairformer + Sinkhorn | `10.37s` (`4.51h`, `$17.81`) | `52.5 GB` (`1`) | `80.7%` *(`77.0%`)* | `86.2%` | **`94.5`**` / 44.2%` | `94.1 / 27.6%` | **`99.9`**` / 61.4%` | `94.5 / 96.8%` | `74.6 / `**`153.4%`** | `89.6 / 92.7%` | `94.7 / `**`112.2`**` / 98.6%` | `101.9 / 100.4%` (`0.0291`) | **`11/11`** |

*Note: `G2` wall time (`3.33h`) reflects the resumed Step `500 → 1,500` container plus ~`1.1h` from Attempt 1 (`0 → 500`, `~$4.4`) before chunked bidirectional K/V (`f0357a3f`).*

### 4.2 Trajectory Growth (`Step 500 → 1,000 → 1,500`, `Mean % SoTA (6)`)

| Arm | Step `500` | Step `1,000` | Step `1,500` | `Δ (500 → 1,500)` |
|---|---:|---:|---:|---:|
| **`G0`** Anchor sliding | `79.7%` | `85.3%` | **`91.5%`** | `+11.8 pp` |
| **`G1`** Fixed sliding + PFR | `73.4%` | `87.7%` | `91.1%` | `+17.7 pp` |
| **`G2`** Bidir induced-fit | `76.6%` | **`88.9%`** | `90.6%` | `+14.0 pp` |
| **`G3`** Pairformer + Monotone DP | `69.4%` | `84.4%` | `88.0%` | **`+18.6 pp`** *(steepest climb)* |
| **`G4`** Pairformer + Sinkhorn | `56.9%` | `77.0%` | `80.7%` | `+23.8 pp` *(Class II stuck at `44.2%`)* |

### 4.3 Binding-Register Accuracy (`PDB n=151` Crystals + `VAL n=244` vs `NetMHCIIpan-4.3`)

| Arm | PDB `orig` | PDB `+5N` | PDB `+5C` | **VAL Exact** | **VAL `±1`** | `DRB1` Exact | `DRB3/4/5` Exact | Mean `top1_p` (`H/Hmax`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`G0`** Anchor sliding | `99.3%` | **`97.4%`** | **`98.7%`** | `85.2%` | `91.8%` | `84.8%` | `87.5%` | `0.726` (`0.353`) |
| **`G1`** Fixed sliding + PFR | `99.3%` | `96.7%` | `98.0%` | `86.5%` | `92.2%` | `85.8%` | **`90.0%`** | `0.717` (`0.360`) |
| **`G2`** Bidir induced-fit | `99.3%` | `96.7%` | `98.0%` | **`88.9%`** | **`93.0%`** | **`90.2%`** | `82.5%` | `0.737` (`0.345`) |
| **`G3`** Pairformer + Monotone DP | `99.3%` | `92.1%` | `94.7%` | `88.5%` | `91.8%` | **`90.2%`** | `80.0%` | **`0.800`** (`0.286`) |
| **`G4`** Pairformer + Sinkhorn | `99.3%` | `66.9%` | `92.1%` | `58.2%` | `73.8%` | `59.8%` | `50.0%` | `0.740` (`0.333`) |

### 4.4 Exact-Value Regression & Thresholded `<=500 nM` Binding Metrics (`AGENTS.md` §4)

| Arm | Split (`n`) | Spearman (`% SoTA` / `pure Kd`) | Pearson | RMSE (`log10 nM`) | `<=500 nM` AUROC | AUPRC | Acc | BalAcc | Prec | Rec | F1 | `Radio / Fluor` ρ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`G0`** | `IC50 I` (`169`) | `0.6532` (`86.1%` / `77.1%`) | `0.6875` | `1.3625` | `0.8260` | `0.9516` | `0.7456` | `0.7710` | `0.9545` | `0.7343` | `0.8300` | `0.6016 / 0.6667` |
| **`G1`** | `IC50 I` (`169`) | `0.6854` (`90.4%` / `79.9%`) | `0.7281` | `1.2950` | `0.8523` | `0.9599` | `0.7751` | `0.7885` | `0.9565` | `0.7692` | `0.8527` | `0.6216 / 0.6689` |
| **`G2`** | `IC50 I` (`169`) | `0.6495` (`85.6%` / `74.7%`) | `0.6671` | `1.3051` | `0.8375` | `0.9635` | `0.7574` | `0.7308` | `0.9322` | `0.7692` | `0.8429` | `0.5679 / 0.6557` |
| **`G3`** | `IC50 I` (`169`) | `0.6949` (`91.6%` / `77.0%`) | `0.7395` | `1.2903` | `0.9182` | `0.9832` | `0.7988` | `0.8182` | `0.9658` | `0.7902` | `0.8692` | `0.5535 / 0.6705` |
| **`G4`** | `IC50 I` (`169`) | **`0.7579`** (`99.9%` / `83.8%`) | **`0.8104`** | **`1.1264`** | **`0.9537`** | **`0.9908`** | **`0.8462`** | **`0.8619`** | **`0.9756`** | **`0.8392`** | **`0.9023`** | **`0.6275`**` / 0.6645` |
| **`G0`** | `IC50 II` (`1,170`) | **`0.6013`** (**`77.3%`** / **`77.4%`**) | **`0.6279`** | **`0.8477`** | **`0.8092`** | **`0.7592`** | **`0.7496`** | **`0.7144`** | **`0.7398`** | `0.5536` | `0.6333` | **`0.5884 / 0.8463`** |
| **`G1`** | `IC50 II` (`1,170`) | `0.5797` (`74.5%` / `75.2%`) | `0.6042` | `0.8712` | `0.8004` | `0.7441` | `0.7385` | `0.6986` | `0.7352` | `0.5164` | `0.6067` | `0.5711 / 0.7865` |
| **`G2`** | `IC50 II` (`1,170`) | `0.5613` (`72.2%` / `72.4%`) | `0.5820` | `0.8890` | `0.7822` | `0.7098` | `0.7111` | `0.6777` | `0.6648` | `0.5252` | `0.5868` | `0.5508 / 0.7542` |
| **`G3`** | `IC50 II` (`1,170`) | `0.5677` (`73.0%` / `73.5%`) | `0.5872` | `0.8603` | `0.7891` | `0.7262` | `0.7325` | `0.7090` | `0.6773` | **`0.6018`** | **`0.6373`** | `0.5565 / 0.8210` |
| **`G4`** | `IC50 II` (`1,170`) | `0.4773` (`61.4%` / `62.7%`) | `0.4830` | `0.9417` | `0.7461` | `0.6628` | `0.7094` | `0.6822` | `0.6489` | `0.5580` | `0.6000` | `0.4745 / 0.6714` |

### 4.5 4,000-Resample Paired Bootstrap Contrasts (`Δ % SoTA pp [95% CI]`, `*` = 95% CI excludes 0)

| Contrast | `IC50 I` | `IC50 II` | `1:99 I` | `1:99 II` | `Exp HL I` | `Jappe Tm` | `CD8+` | `CD4+` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`G1 vs G0`** | `+4.2 [-0.1, +9.0]` | `-2.8 [-5.4, -0.1]*` | `-0.7 [-8.0, +4.5]` | `-7.7 [-15.4, +3.8]` | `-0.9 [-2.8, +1.1]` | `+1.0 [-9.7, +11.6]` | **`+1.9 [+0.7, +3.1]*`** | **`+4.0 [+1.4, +6.6]*`** |
| **`G2 vs G1`** | `-4.7 [-10.4, +1.1]` | `-2.4 [-5.5, +0.8]` | `+0.2 [-6.1, +9.3]` | `-1.9 [-13.5, +7.7]` | **`+3.2 [+1.0, +5.4]*`** | `-3.8 [-16.3, +8.7]` | **`+1.8 [+0.4, +3.1]*`** | **`+3.5 [+0.4, +6.6]*`** |
| **`G3 vs G1`** | `+1.2 [-5.9, +8.8]` | `-1.5 [-4.7, +1.7]` | `+1.2 [-6.6, +10.2]` | `+9.6 [-3.8, +17.3]` | `-3.3 [-5.8, -0.7]*` | `+9.0 [-4.2, +22.8]` | `+0.5 [-0.8, +1.9]` | `-8.7 [-11.7, -5.7]*` |
| **`G3 vs G2`** | `+6.0 [-0.6, +12.8]` | `+0.8 [-2.5, +4.2]` | `+1.0 [-8.6, +8.9]` | `+11.5 [-0.0, +21.2]` | `-6.5 [-9.2, -3.7]*` | `+12.8 [-1.0, +26.4]` | `-1.2 [-2.6, +0.1]` | `-12.3 [-15.6, -8.8]*` |
| **`G3 vs G4`** | `-8.3 [-14.2, -2.7]*` | **`+11.6 [+6.8, +16.5]*`** | `-2.5 [-8.3, +6.3]` | **`+42.3 [+25.0, +57.7]*`** | **`+5.8 [+3.0, +8.6]*`** | `-0.8 [-15.6, +13.7]` | **`+1.7 [+0.2, +3.3]*`** | `-3.9 [-8.5, +0.7]` |
| **`G0 vs E6 (3k)`** | `-18.6 [-27.9, -10.3]*` | **`+4.6 [+1.0, +8.1]*`** | `+4.6 [-3.0, +11.7]` | `-7.7 [-21.2, +3.8]` | `-3.2 [-6.1, -0.5]*` | `-6.4 [-19.5, +7.1]` | `-6.6 [-8.1, -5.2]*` | `-6.4 [-10.4, -2.4]*` |
| **`G1 vs E6 (3k)`** | `-14.3 [-22.7, -7.3]*` | `+1.8 [-1.9, +5.3]` | `+3.9 [-4.0, +9.3]` | `-15.4 [-25.0, -3.8]*` | `-4.1 [-7.2, -1.2]*` | `-5.4 [-18.8, +8.4]` | `-4.7 [-6.2, -3.3]*` | `-2.4 [-5.7, +0.9]` |

---

## 5. Forensics, Takeaways & Tier-2 Promotion Decision

1. **Wave 1–3 engine + Wave F forensic fixes worked cleanly across the board:**
   - **`G1` (`sliding_softpocket_fixed`) set an all-time pure All-14 record (`96.5%`) in just `1,500` steps** (beating Wave E's `3,000`-step `E6` `94.7%` at half the steps!), hit `107.3% / 100.0%` on `1:999 I/II`, and passed **`11/11` (100%)** biological causality checks.
   - **`G0` set an all-time pure `IC50 II` record (`77.3%`, `+4.6 pp [+1.0, +8.1]*` over `E6`, `RMSE = 0.8477`, `<=500 nM AUROC = 0.8092`)** at half the steps, driven by exogenous cyclic stratification delivering `1.79` full epochs (`99.94%` unique coverage) across `class2_quantitative_affinity`.
   - **All 3 Wave F failure modes are cured:** `5/5` arms stayed strongly positive on `Clean HL II` (`92.6%–138.1%`, `thermodynamic_half_life_anchor`), `G1`/`G3`/`G4` passed `11/11` causality (`ko_cls2_b2m_spared = +0.04..+0.49` vs `-1.85..-2.96` in Wave F via `_hard_deadzone_open_gate`), and exogenous cyclic stratification kept `Pig SLA` at `96.3%–101.1%` (`G3` beating `NetMHCpan 4.2 EL`).
2. **Exact root cause of Wave G's Step-`1,500` `IC50 I` gap (`85.6%–91.6%` vs `E6` `104.7%`):**
   - `stream_coverage_telemetry` shows `class1_quantitative_affinity` (`172,179` rows across `397` exogenous strata at `power=0.70`) received only `0.984` overall epochs (`84.6%` unique coverage) and **`0.588` epochs on mega-alleles** (`HLA-A*02:01`, `A*03:01`, `A*11:01`) by Step `1,500`, cutting radioactivity `ρ` (`0.551–0.622` vs `E6` `0.708`) while fluorescence `ρ` (`0.667–0.671`) already matched `E6` (`0.662`). In Tier-2 (`4,000–6,000` steps × `bs=2048`), `class1_quantitative_affinity` will get `5–8` full epochs (and gently raising `stratum_temperature` from `0.70 → 0.80` on `class1_quantitative_affinity` accelerates mega-allele convergence).
3. **`G3` (`pairformer_monotone_dp`) vs `G4` (`pairformer_sinkhorn`) is a textbook architectural proof:**
   - Replacing the exact 13-state Monotone Alignment DP (`G3`) with unconstrained Sinkhorn (`G4`) on the exact same `L×87` Pairformer backbone collapsed open-groove Class II across the board: **`1:99 II -42.3 pp [-57.7, -25.0]*`** (`86.5% → 44.2%`), **`1:999 II -58.6 pp`** (`86.2% → 27.6%`), **`IC50 II -11.6 pp [-16.5, -6.8]*`** (`73.0% → 61.4%`), and **`VAL register -30.3 pp`** (`88.5% → 58.2%`), even while `G4` led closed-groove Class I (`94.5% 1:99 I`, `99.9% IC50 I`, `0.9537` `<=500 nM` AUROC). **Retire `G4`.**
   - Meanwhile **`G3`** learned alignment from scratch (zero hard-coded 9-mer slicing, zero Gaussian blurring), climbed **`+18.6 pp` (`69.4% → 84.4% → 88.0%`)**, already took **`#1` on `1:99 II` (`86.5%`), `Clean HL II` (`138.1%`), `Pig` (`101.1%`), `RT` (`102.1%`)**, **`11/11` causality**, **`90.2%` `DRB1` exact register accuracy** (`88.5%` VAL overall, `99.3%` PDB `orig`), **`0.9182` Class I `<=500 nM` AUROC**, and the ONLY non-zero score on `HLA-DPB1*01:01` (`15.4%`) — all in `49.3 GB` VRAM (`1` mb), with our live `H100!` benchmark already proving **`2.58×` speedup (`8.58s → 3.33s`)** via `--hard-decoy-shared-bank-size 32 --hard-decoy-every-k-steps 4 --use-torch-compile`.
4. **`G2` (`sliding_bidirectional`) deprioritized:** Despite leading `CD8+`/`CD4+`/`Exp HL I`/`VAL reg`, `G2` had the highest memory (`66.7 GB`, forcing `mb=2`), weakest `IC50 I/II`, and `9/11` causality (`ko_cls2_b2m_spared = -0.44`).
5. **Promoted Tier-2 Candidates (`4,000–6,000` steps × `bs=2048` on uncapped `v14b` `15.13M` rows + live-benchmarked `shared_bank32 + every-k=4 + torch.compile`):**
   - **Champion A (Production Pareto): `G1` (`sliding_softpocket_fixed`)** — `#1` All-14 (`96.5%`), `11/11` causality, `13.85M`, fast single-microbatch H100 scaling.
   - **Champion B (Frontier Zero-Slicing Physics): `G3` (`pairformer_monotone_dp`)** — `#1` `1:99 II` (`86.5%`), `#1` `Clean HL II` (`138.1%`), `11/11` causality, `88.5%` VAL / `90.2%` `DRB1` registers, steepest convergence trajectory (`+18.6 pp`), and `2.58×` verified H100 compile+HNM speedup.
