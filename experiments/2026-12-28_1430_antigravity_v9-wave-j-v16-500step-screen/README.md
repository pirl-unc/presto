# Wave J — 500-Step Controlled Single-Factor Screen on Hitlist v16 (`SCHEMA_VERSION = 8`)

- **Experiment ID:** `2026-12-28_1430_antigravity_v9-wave-j-v16-500step-screen`
- **Date:** 2026-12-28
- **Agent / Model:** Antigravity
- **Git Commit:** `ef3604bf` (`J1` cache-warming canary) / `c70db312` (`J0, J2–J7`, docs-only audit commit on top of `ef3604bf`; runtime code bit-identical across all 8 arms on `feat/tensor-collation-and-lab-digestion`)
- **Hardware Contract:** `PRESTO_MODAL_GPU=H100!` (80 GB HBM3, SM 9.0, Hopper `grouped_mm`, `torch.compile` with persistent Inductor/Triton volume cache, BF16, `HardwareRuntimePlanner` + dynamic AIMD `sb_skip_ckpt_budget`)
- **Dataset Contract:** Standalone rebuilt `SCHEMA_VERSION = 8` Hitlist `v16` (`2026-12-28_hitlist-v16-open-release`, zero legacy supplement, canonical `TEST` strictly sealed with `test_accessed = False`, 98.01% flanking coverage, unseen-study RT/IM validation splits, 668 PDB structural registers, curated cysteine alkylation/reduction/timing metadata; fail-closed LZ4 Arrow IPC & sampler-index volume cache key `1ef01d3c2c3a2119378d6dbf`).
- **Reproducibility Bundle:**
  - `reproduce/launch.sh`
  - `reproduce/launch.json`
  - `reproduce/source/launch_wave_j_v16_tier1_screen.py`

## 1. Runtime & Correctness Foundation (Verified Before Launch)

Launched on commit `ef3604bf` (runtime identical in `c70db312`) after completing:
1. Unified `HardwareRuntimePlanner` (`models/execution_policy.py`) governing training & inference precision, chunking, shared-bank budgets, pinned memory, `torch.compile`, and geometric OOM backoff across CPU, MPS, T4, L4, A100, H100, and H200.
2. Fused auxiliary passes (`9a4d8de2`) + Hopper `grouped_mm` & sliding-register kernel speedups (`792b1611`), plus tiled `grouped_mm` (`c75b9538`) and strict `CUDA_GROUPED_MM_MAX_GROUPS = 512` cap + boundary probe (`6c62cb16`, fixing PyTorch CUTLASS's strict `< 1024` group check hit in archived Attempts 1–2 under `attempt1_grouped_mm_1024_fail/` and `attempt2_grouped_mm_eq1024_fail/`).
3. All 5 `H100!` throughput speedups + Step-250 evaluation fix (`ef3604bf`, replacing Attempt 3 archived under `attempt3_pre_speedup_q5_eval_bug/`):
   - Exact `(peptide, allele)` binding-pair and `(peptide, ms_context)` deduplication (`Up` halved from `~54k → ~27k` with `<1e-5` parity);
   - Compact `n_sub_banks=1`, long-tail `17..40`-mer length bucketing, and `0.25` `log1p(TPM)` expression binning;
   - Hardware-aware Phase-A fusion sizing + AIMD dynamic `sb_skip_ckpt_budget` ramping into idle VRAM;
   - Async CPU pre-collation of `fast_peptide_ms_rows` and `apc+cswap` auxiliary contrasts + fixed-width `(10,12,16,20,24,32,40)` shared-bank binding slices;
   - Persistent Modal Volume LZ4 Arrow IPC pool/sampler cache (`.cache/hitlist_v2_cache`) and persistent `torch.compile` cache (`.cache/presto_compile/pt2.9.1_cu128_sm90`), plus save-before-eval protection and independent `compute_tcell_candidates` gating fixing `run_v6_mechanistic_audit` at Step 250.
4. End-to-end gradient-flow & causal-isolation audit (`tests/test_gradient_flow_all_outputs_to_inputs.py`, `tests/test_wave_j_speedups_and_cache.py`, `84/84` focused tests passing, `ruff` & `ty --error-on-warning` clean).

## 2. Training Contract

- **Steps / Eval Cadence:** `500` steps × `bs = 2048` (`4096` for `J7`), `--eval-every-steps 250` (matched validation checkpoints at **Step 250** and **Step 500** for all 8 arms).
- **Optimizer & Schedule:** `muon_adamw` (`adam_beta2=0.95`, `bilinear_lr_mult=2.5`, `muon_momentum=0.95`), WSD schedule (`warmup_steps=100`, `wsd_decay_frac=0.30`, `lr=5.6e-4`; `J5`: `lr=3.5e-4`; `J7`: `lr=8.0e-4`).
- **Backbone:** `v8_sliding_softpocket_fixed__add_proj` (`G1`), `M_5.3M` (`d=256, L=4`; `J5` scales to `L_15M` `d=384, L=6`), `separate_lab_digestion=True`, `aux_every_k_steps=4`, `fast_peptide_ms_batch_size=1024` (`2048` for `J7`), `dedicated_ms_encoder=True`, `detach_q5_upstream=True`.
- **Negative Sampling:** `50:1` Async Shared-Bank (`42` fresh + `8` zero-pass hard replay, `500` disjoint proteome sets) for `J1`–`J7`; legacy `10:1` OTF + `hnm_every=4` for `J0`.

## 3. Tested Arms (`J0`–`J7`)

| Arm | Run Name | Single Factor vs. `J1` Anchor | Modal App ID | Status |
|---|---|---|---|---|
| `J0` | `J0_ctrl_10x_G1_v16_500_bs2048_s42` | Legacy `10:1` OTF + `hnm_every=4` control | `ap-2nXx1K7cWxrsiOiskYnIUN` | Running (`H100!`, warm cache) |
| `J1` | `J1_anchor_sb50x_G1_v16_500_bs2048_s42` | Frozen Anchor (`50:1` async Shared-Bank + replay) | `ap-J3mP4gEjT7pDaqnwa2syNY` | Running (`H100!`, cache canary) |
| `J2` | `J2_sb64x_G1_v16_500_bs2048_s42` | `64:1` Shared-Bank (`54` fresh + `10` hard, `bank=70`) | `ap-4ybPJnHlSKfmeatORddXej` | Running (`H100!`, warm cache) |
| `J3` | `J3_conf_k3_sb50x_G1_v16_500_bs2048_s42` | Conformer depthwise conv `k=3` | `ap-UAWzgWMlskjdKSArnEwDHH` | Running (`H100!`, warm cache) |
| `J4` | `J4_conf_k5_sb50x_G1_v16_500_bs2048_s42` | Conformer depthwise conv `k=5` | `ap-DTmYtpE1A32kZhDGd5UWIW` | Running (`H100!`, warm cache) |
| `J5` | `J5_scale_L15M_sb50x_G1_v16_500_bs2048_s42` | `L_15M` (`~33.5M` trunk, `lr=3.5e-4`) | `ap-GI635o8LnqyHZHJZ0Tn7Jn` | Running (`H100!`, warm cache) |
| `J6` | `J6_waveI_bio_synth_sb50x_G1_v16_500_bs2048_s42` | Wave I bio winners (ERAP `#280` + source RNA + `#278` NK) | `ap-r8KYYws2ELeo3UrWigLnl6` | Running (`H100!`, warm cache) |
| `J7` | `J7_full1ep_bs4096_sb50x_G1_v16_500_s42` | `bs=4096`, `lr=8.0e-4`, `pms=2048` (`2×` data throughput) | `ap-TYFKYSGqv9BJAzAfJ7CqyN` | Running (`H100!`, warm cache) |

## 4. Final Step-500 Results & Untuned Multi-Model Ensembles (Closed Out)

All 8/8 arms (`J0`–`J7`) completed `500` steps cleanly (`0` errors, `0` NaNs, `0` stray GPUs; total training `13.41` H100-hours ≈ `$52.96`). Evaluated all 8 EMA Step-500 checkpoints on a single Modal `H100!` (`ap-6hK2TYUjGpj7u8Wtz1vjni`, `NVIDIA H100 80GB HBM3`, `79.19 GB`, `18m11s`, canonical `TEST` and blind UNC NUT strictly sealed with `test_accessed = False`). Saved row-aligned `results/{J0..J7}/val_predictions.npz`, `results/summary_wave_j_500step.{json,csv}`, `results/wave_j_ensemble_combinations.{json,csv}`, `results/wave_j_paired_bootstraps.json`, and `results/wave_j_gpu_eval_all8.json`.

### 4a. Single-Arm Large-N Scoreboard (Step 500 EMA)

| Arm | Factor | Params | Wall / Est. USD | Large-N Mean-6 | `1:99` I PPV / AUROC / AUPRC | `1:999` I PPV / AUPRC | `1:99` II PPV / AUROC / AUPRC | `1:999` II PPV / AUPRC | `IC50` I % / RMSE / `≤500` AUC | `IC50` II % / RMSE / `≤500` AUC | `Exp HL` I (`n=1,214`) % / AUC | `Tm` (`n=400`) | CD8 / CD4 | `v16` RT / IM | PDB-102 (Unseen-12) | `cys_dd` (Unalk−Lys) | Causality |
|---|---|---:|---:|---:|---|---|---|---|---|---|---|---|---|---|---|---|---:|---:|
| `J0` | `10:1` OTF ctrl | `13.89M` | `1.19h` / `$4.70` | `70.67%` | `74.8` / `0.921` / `0.423` | `69.6` / `0.109` | `46.2` / `0.821` / `0.156` | `13.8` / `0.028` | `79.3` / `1.300` / `0.812` | `60.3` / `1.197` / `0.736` | `71.2` / `0.781` | `132.2%` | `92.2` / `82.9` | `0.897` / `0.910` | **`100%`** (`100%`) | `+0.070` | `10/11` |
| `J1` | `50:1` Anchor | `13.89M` | `1.76h` / `$6.95` | `73.93%` | `80.0` / `0.919` / `0.418` | `72.0` / `0.121` | `55.8` / `0.823` / `0.197` | `20.7` / `0.038` | `79.8` / `1.303` / `0.815` | `64.6` / `1.151` / `0.752` | `73.1` / `0.791` | `139.6%` | `90.3` / `76.2` | `0.889` / `0.897` | **`100%`** (`100%`) | `+0.028` | `9/11` |
| `J2` | `64:1` SB | `13.89M` | `1.63h` / `$6.44` | `71.60%` | **`84.2`** / `0.909` / `0.440` | **`82.8`** / **`0.146`** | `50.0` / `0.829` / `0.190` | `31.0` / `0.063` | `71.0` / `1.366` / `0.785` | `60.7` / `1.078` / `0.743` | `73.4` / `0.790` | `138.3%` | `90.3` / `81.6` | `0.914` / `0.918` | **`100%`** (`100%`) | `+0.033` | `9/11` |
| `J3` | Conformer `k=3` | `14.68M` | `1.30h` / `$5.14` | `73.65%` | `76.1` / `0.920` / `0.397` | `71.2` / `0.100` | `55.8` / `0.813` / `0.208` | `37.9` / `0.083` | `82.7` / `1.265` / `0.819` | `63.6` / `1.144` / `0.751` | `72.5` / `0.789` | `134.6%` | `91.2` / `79.3` | `0.895` / `0.911` | `99.0%` (`91.7%`) | **`-0.112`** | `9/11` |
| `J4` | Conformer `k=5` | `14.69M` | `1.90h` / `$7.50` | `71.75%` | `76.7` / `0.915` / `0.373` | `49.3` / `0.085` | `61.5` / **`0.842`** / `0.242` | `58.6` / `0.125` | `73.4` / `1.352` / `0.797` | `61.3` / `1.104` / `0.740` | `67.2` / `0.774` | `133.9%` | `90.4` / `77.5` | `0.908` / `0.931` | `99.0%` (`100%`) | `-0.071` | `8/11` |
| `J5` | `L_15M` (~33.5M) | `33.54M` | `1.59h` / `$6.28` | `71.18%` | `74.6` / `0.919` / `0.414` | `74.3` / `0.120` | `50.0` / `0.824` / `0.194` | `20.7` / `0.049` | `72.4` / `1.372` / `0.812` | `63.1` / `1.066` / `0.748` | `75.0` / `0.799` | `133.4%` | `92.0` / `78.7` | `0.901` / `0.885` | **`100%`** (`100%`) | `-0.040` | `7/11` |
| `J6` | Bio synth | `13.95M` | `1.94h` / `$7.66` | `70.48%` | `74.9` / `0.912` / `0.412` | `75.1` / `0.108` | `53.9` / `0.806` / `0.200` | `24.1` / `0.056` | `62.5` / `1.441` / `0.707` | `63.8` / `1.096` / `0.755` | `75.0` / `0.798` | `129.5%` | `92.8` / `85.6` | `0.895` / `0.924` | **`100%`** (`100%`) | `-0.097` | `9/11` |
| `J7` | **`bs=4096`** | `13.89M` | `2.10h` / `$8.29` | **`78.00%`** | `79.7` / **`0.924`** / **`0.467`** | `79.8` / `0.143` | **`63.5`** / `0.826` / **`0.280`** | **`75.9`** / **`0.146`** | **`86.0`** / **`1.131`** / **`0.851`** | **`66.0`** / **`1.011`** / **`0.758`** | **`79.3`** / **`0.820`** | **`141.8%`** | **`93.5`** / **`88.1`** | **`0.915`** / **`0.935`** | `99.0%` (`100%`) | `+0.023` | **`11/11`** |

### 4b. Untuned Multi-Model Ensembles (CPU on Row-Aligned `.npz`, Zero Weight Tuning)

| Ensemble | Members | Large-N Mean-6 | `1:99` I PPV / AUROC / AUPRC | `1:999` I PPV / AUPRC | `1:99` II PPV / AUROC / AUPRC | `IC50` I / II (`≤500` II AUC) | `Exp HL` I % / AUC / AUPRC | `Tm` | CD8 / CD8 AUPRC | PDB-102 Voting |
|---|---|---:|---|---|---|---|---|---|---|---:|
| `ens_top3_zscore` | `J7+J1+J3` | **`81.80%`** | `86.2` / `0.931` / `0.466` | `79.3` / `0.144` | **`76.9*`** / `0.832` / `0.285` | **`86.3`** / `68.5*` (`0.768`) | `80.3` / `0.822` / `0.840` | `147.8%` | `92.6` / `0.687` | **`100%`** (`100%`) |
| `ens_diverse_zscore` | `J3+J5+J6+J7` | `80.97%` | **`87.9`** / **`0.931`** / **`0.475`** | **`88.0`** / **`0.153`** | `73.1` / `0.831` / `0.271` | `81.0` / **`68.7*`** (**`0.772`**) | **`81.7*`** / **`0.828`** / **`0.851`** | `146.2%` | **`93.5`** / `0.688` | **`100%`** (`100%`) |
| `ens_all_sb_zscore` | `J1..J7` | `79.47%` | `87.0` / `0.929` / `0.465` | `82.9` / `0.152` | `69.2` / **`0.838`** / `0.278` | `79.7` / `68.2` (`0.769`) | `80.0` / `0.821` / `0.841` | `148.6%` | `92.7` / **`0.689`** | **`100%`** (`100%`) |

### 4c. 4,000-Resample Paired Bootstrap Summary (`*` = 95% CI excludes 0)
- **`J7` vs `J1`:** `1:999` II **`+55.2 pp*`**, `IC50` I **`+6.2 pp*`**, `Exp HL` I **`+6.2 pp*`**, `CD8` **`+3.2 pp*`**, `CD4` **`+12.0 pp*`**, zero significant regressions.
- **`J3` (Conformer `k=3`) vs `J1`:** `1:999` II **`+17.2 pp*`**, zero significant regressions (vs. `J4` `k=5`: `1:999` I `-22.7 pp*`, `Exp HL` I `-5.9 pp*` -> promote `k=3`, retire `k=5`).
- **`J0` (`10:1`) vs `J1` (`50:1`):** `IC50` II **`-4.3 pp*`**, `1:99` I `-5.2 pp`, `1:99` II `-9.6 pp`, `1:999` II `-6.9 pp` -> lock in `50:1` Shared-Bank.
- **`J2` (`64:1`) vs `J1` (`50:1`):** `1:999` I `+10.8 pp`, `1:999` II `+10.3 pp`, but `IC50` I **`-8.8 pp*`** & `IC50` II **`-3.9 pp*`** -> retain `50:1` as balanced default.
- **`J6` (Bio synth) vs `J1`:** `CD8` **`+2.5 pp*`**, `CD4` **`+9.4 pp*`**, `Exp HL` I `+1.9 pp`, `1:999` I `+3.1 pp`, but `IC50` I **`-17.3 pp*`** (decompose ERAP+RNA vs. `#278` NK at Tier-2 scale in Wave K).
- **`ens_top3_zscore` vs `J7`:** `1:99` II **`+13.5 pp*`**, `IC50` II **`+2.4 pp*`**, `1:99` I `+6.5 pp` (`+3.80 pp` Large-N Mean-6!).
- **`ens_diverse_J3_J5_J6_J7_zscore` vs `J7`:** `1:99` I `+8.3 pp`, `1:999` I `+8.2 pp`, `1:99` II `+9.6 pp`, `IC50` II **`+2.7 pp*`**, `Exp HL` I **`+2.3 pp*`**.

### 4d. Promotion Decision -> Wave K Tier-2 Synthesis (`1,500` steps × `bs=4096`)
1. Lock in `50:1` Async Shared-Bank (`J1`) and promote `bs=4096, lr=8.0e-4, pms=2048` (`J7`) as the **Wave K Anchor (`K0`)**, alongside two verified bug fixes discovered during Wave J & Codex's ingestion audit: (a) Hitlist `v16` binding/stability detector & mechanism alias routing (`283k+` rows rescued from `"unknown"` to `ic50_fluor_purified` / `half_life_fluor` / `half_life_radio`), and (b) zero-oscillation AIMD VRAM control (`71f0e1ea`).
2. Promote Conformer `k=3` (`K1`), test `ERAP #280 + Source RNA` separately (`K2`) from `#278` NK (`K4`), and scale `L_15M + Conformer k=3` (`K3`) at near-full-epoch (`1,500` steps × `bs=4096`, `6×` Wave J data volume).
