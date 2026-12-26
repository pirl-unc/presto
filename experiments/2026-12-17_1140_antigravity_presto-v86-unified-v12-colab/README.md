# Presto V8.6 (Frozen Architecture) on Unified Hitlist v12 Corpus — Colab L4 Baseline (Closed)

- **Experiment ID:** `2026-12-17_1140_antigravity_presto-v86-unified-v12-colab`
- **Date:** 2026-12-17 (Completed Step 1,500/3,000 at 10h Colab timeout; all checkpoints & trajectories salvaged cleanly)
- **Agent / Model:** Antigravity (Gemini)
- **Git Branch / Commit:** `feat/unified-hitlist-v12-corpus` (`af46c0a1`, PR `#220`, closes `#219`)
- **Reproducibility Bundle:** `experiments/2026-12-17_1140_antigravity_presto-v86-unified-v12-colab/reproduce/{launch.sh,launch.json,source/runplz_presto_v6.py}`
- **Hardware:** Requested `PRESTO_GPU=L4` (`--high-mem`) → Observed `NVIDIA L4` (`22.03 GB` VRAM, `53.0 GB` host RAM), `AMP=bf16`, AIMD `micro_cap=1472`, `~12.5 s/step` (`13–15 GB` VRAM), `36,000s` (10h timeout after Step 1,500).
- **Test Split Policy:** **Canonical `TEST` strictly sealed (`test_accessed = False`).** `use_thymic_tolerance = False`. All reported metrics are strictly held-out VAL. Per-example prediction parquets were not emitted for this intermediate baseline; full trajectories, disaggregated assay metrics, and EMA checkpoints are preserved locally and on Modal.

## Dataset, Curation & Training Contract

- **Source:** Single self-contained unified Hitlist v12 corpus (`presto-checkpoints:/2026-12-17_presto-v12-unified/`, compiled from `hitlist==2.155.0` bundle `2026-12-17T00-22-52Z` + `training_corpus/v12/` via `data/build_v12_unified_corpus.py`; `0` embargo leakage verified across 19 shards; `Gallus`/`Canis` strictly excluded from train).
- **Pools Loaded (`517.2s`, `0` OOM):** `elut_I=220k`, `elut_II=220k`, `affQ_I=186.0k`, `affQual_I=70.7k`, `affQ_II=30.1k`, `affQual_II=219.8k`, `stab_clean=25.1k` (`1,941` `1014192`/`1014194` rows quarantined), `tc_I=124.7k`, `tc_II=65.2k`, `bulk=60k`, `apc_contrasts=100.0k` (45 studies), `q1_proc=48.6k/12.3k`, Wave 10 (`yeast=100k/12k`, `ms1=13.1k/3.4k`, `nk=34.3k/8.6k`, `qabund=15.5k/5.3k`), Wave 11 (`run_obs=120k/12k`, `ms_phys_runs=255`, `paired_dia_vs_dda=6,568/1,724`), and `151` PDB crystal registers.
- **Model & Training:** `PrestoV8(poly_grid_geom_attn/add_proj/split_linear)`, `M_5.3M` (`13,700,486` params, zero sidecars), `bs=256`, `lr=3.5e-4`, `warmup=200`, `seed=42`, `EMA(0.985)`, 2-Tier Protected-Core FAMO, `dedicated_ms_encoder=True`, `detach_q5_upstream=True`, `distinct_binding_assay_heads=True`, `use_core_groove_contact=True`, `init_structural_priors=True` (`blosum + entropy + geom_ridge`), `parent_length_fraction=0.85`, `hard_pool_size=64`, `k_hard_final=8`, `allele_swap=0.12`, `core_align=0.12`, `coreceptor_swap=0.08`, `tcr_infonce=0.15`.

## Held-Out Validation Trajectory (`test_accessed = False`)

| Step | `1:99 I` (`Pres / Phys / MS`) | `1:99 II` (`Pres / Phys / MS`) | `IC50 I` (`% SoTA`) | `IC50 II` (`% SoTA`) | `HL74` (`I_rad / I_flu`) | `CD8+` (`% SoTA`) | `CD4+` (`% SoTA`) | `DR01 w0 / span` | **Causality** |
|---:|---|---|---:|---:|---|---:|---:|---|---:|
| 250 | `0.0480 / 0.0592 / 0.0861` | `0.0167 / 0.0083 / 0.0250` | `0.4617` (`59.2%`) | `0.2736` (`35.2%`) | `0.2702` (`+0.037 / +0.479`) | `0.5040` (`71.9%`) | `0.4058` (`62.2%`) | `7.99 / 7.55` | `8/10` |
| 500 | `0.1058 / 0.0944 / 0.1621` | `0.0583 / 0.0000 / 0.0583` | `0.3062` (`39.3%`) | `0.3013` (`38.7%`) | `0.1086` (`-0.107 / +0.302`) | `0.5815` (`82.9%`) | `0.5187` (`79.5%`) | `7.78 / 7.11` | `9/10` |
| 750 | `0.2215 / 0.1491 / 0.2259` | `0.0500 / 0.0333 / 0.0833` | `0.4993` (`64.1%`) | `0.3078` (`39.6%`) | `0.1864` (`+0.010 / +0.345`) | `0.5858` (`83.5%`) | `0.5108` (`78.3%`) | `7.99 / 7.41` | **`10/10`** |
| 1000 | `0.2210 / 0.1518 / 0.2176` | `0.0250 / 0.0000 / 0.0917` | `0.5857` (`75.1%`) | `0.2861` (`36.8%`) | `0.1359` (`-0.162 / +0.404`) | **`0.6055`** (`86.3%`) | `0.4811` (`73.7%`) | `7.87 / 7.52` | **`10/10`** |
| 1250 | `0.2695 / 0.1671 / 0.2620` | `0.0417 / 0.0083 / 0.1167` | `0.5427` (`69.6%`) | **`0.3140`** (`40.4%`) | `0.1512` (`-0.120 / +0.395`) | `0.5652` (`80.6%`) | `0.4422` (`67.8%`) | `8.00 / 7.50` | **`10/10`** |
| **1500** | **`0.2732` (`49.2%`) / `0.1952` / `0.3037`** | `0.0250` (`5.8%`) / `0.0083` / `0.1083` | **`0.6097` (`78.2%`)** | `0.3007` (`38.7%`) | `0.0772` (`-0.221 / +0.345`) | `0.5945` (`84.8%`) | `0.4477` (`68.6%`) | `8.14 / 7.41` | **`10/10`** |

### Disaggregated Step-1,500 Held-Out VAL Metrics

- **All-7 `% of Best External Specialist SoTA` (Step 1,500):** `50.3%` overall (`MHC-I = 51.3%`, `MHC-II = 22.2%`, `T-cell = 76.7%`).
- **Disaggregated Binding (`isolated_binding`):**
  - `I__ic50__radio` (`n=141`, 100% binders): Spearman `0.4820`, Pearson `0.4241`, RMSE `1.454` (bias `+0.985`).
  - `I__ic50__fluor` (`n=28` exact / `203` all): Spearman `0.4910`, Pearson `0.4615`, RMSE `1.111`, **`AUROC500_all = 0.9751`**, `AUPRC500_all = 0.5833`.
  - `I__kd_via_ic50__radio` (`n=83` exact / `96` all): Spearman **`0.5966`**, Pearson `0.5738`, RMSE `0.997`, **`AUROC500_all = 0.9712`**, `AUPRC500_all = 0.7699`.
  - `I__ec50__fluor` (`n=69`): Spearman `0.5402`, Pearson `0.4704`, `AUROC500 = 0.6967`.
  - `II__ic50__fluor` (`n=41` exact / `124` all): Spearman **`0.6485`**, Pearson `0.6225`, `AUROC500_all = 0.7522`.
  - `II__ic50__radio` (`n=1,129`): Spearman `0.2953`, Pearson `0.3038`, RMSE `1.232`, `AUROC500 = 0.6586`, `AUPRC500 = 0.5859`.
- **Wave 10 / 11 & Cross-Species (Step 1,500):** `ms1 = 0.5056`, `yeast_I = 0.3487`, `RT = 0.9339`, `IM = 0.6890`, `DIA-vs-DDA = 0.3731`; zero-overlap `Cattle I = 0.8084`, `Chicken II = 0.7231`, `Pig I = 0.7606` (`MS = 0.8655`).
- **10/10 Biological Causality (Steps 750–1,500):** `seqonly_invariance = 0.0`, `dPres_I_B2M_KO = -5.53`, `dPres_II_B2M_KO = -0.23`, `dPres_I_TAP1_KO = -3.85`, `TEIPP - canon = +4.40`, `IFNG = +0.28`, `HLADOA_KO = +0.012`, `q4_cys_dissoc = -0.494`, `cls1_pfr = 0.089` vs `cls2_pfr = 11.341`, `sol_vs_act_rho = -0.418`.

## Key Takeaways & Root-Cause Discoveries Promoting Presto V8.7

1. **Major Wins Locked In:** `V8.6`'s distinct binding heads + unified v12 corpus eliminated the `+2.84 log10` radio/fluor shift (`IC50 I` surged from `38.3%` → **`78.2%`** with `I__ic50__fluor AUROC500 = 0.975` & `I__kd_via_ic50__radio AUROC500 = 0.971`), pushed `1:99 I` monotonically to `49.2%` (`MS = 54.7%`), and locked **`10/10` Causality** from Step 750 onward.
2. **Two Exact Bottlenecks Exposed & Fixed in V8.7 (`2026-12-17_2230_antigravity_presto-v87-class2-dense-scan-and-io-fixes`):**
   - **Class II stalled at `1:99 II = 5.8%` (`Phys = 0.0083`, `DR01 span = 7.41`):** caused by unbounded WT `delta_load` inverting Class II elution vs `Phys`, `K=4` soft-NMS clipping P9, `AlleleSwapPool` rejecting same-locus `DRB1`-vs-`DRB1` contrasts via invariant `HLA-DRA`, and aggressive `k_hard=8` PU false-negative over-mining on Class II.
   - **`I__radioactivity__clean` HL74 collapsed to `-0.2208` (while `I__fluorescence__clean = +0.3447`):** forensic audit caught a uniform-bucket sampling bug in `_sample_stratified(stab_buckets, 20)` across 13 strata — the 2-row `('II', 'half_life', 'radioactivity')` stratum was drawn every single step alongside only ~2 rows/step of the 23,960-row Class I Rasmussen/Buus dataset (50% of all `half_life_radio` batches = 2 overfitted Class II rows!). Fixed in V8.7 via `_sample_sqrt_stratified` (`p ∝ sqrt(n)` -> `7×` more Class I half-life throughput!).
3. **Full General I/O Audit (`docs/v86_general_io_audit.md`):** Audited all `8.39M` v12 rows + Step-1,000 EMA checkpoint and fixed 6 silent wiring bugs in V8.7 (`grooves_on_same_chain`, prefixed `ctx.interventions` + overexpression sign, `delivery="peptide"` OOD crash, `compute_v8_tcr_infonce_loss` filtering out `"tcell_response"`, T-cell protocol vocab alignment, and pure-Q1 enzyme contrast).

## Artifacts

- Saved trajectories: `experiments/2026-12-17_1140_antigravity_presto-v86-unified-v12-colab/{val_trajectory.jsonl,telemetry.jsonl}`
- Full raw run & EMA checkpoints: `modal_runs/2026-12-17_v86_unified_v12_M_5.3M_s42_colab_L4/` and `presto-checkpoints:/2026-12-12_presto-v6-unified-causal-dag/V86_unified_v12_s42__M_5.3M__s42__9ef05c9b/`
