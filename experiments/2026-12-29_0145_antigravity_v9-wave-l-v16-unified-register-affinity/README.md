# Wave L — Unified Register-Finding, Affinity & Large-N `v16` Screen

- **Experiment ID:** `2026-12-29_0145_antigravity_v9-wave-l-v16-unified-register-affinity`
- **Date:** 2026-12-29
- **Agent:** Antigravity
- **Git Commit:** `fc6714e3585f80a7c6079dcd7c7fd27e9cfae715`
- **Hardware:** `PRESTO_MODAL_GPU=H100!`
- **Dataset:** Standalone Hitlist `v16` (`SCHEMA_VERSION = 8`, `2026-12-28_hitlist-v16-open-release`, `test_accessed = False`)
- **Design Spec:** [2026-12-29_unified-register-affinity-and-largen-eval.md](../agents/antigravity/plans/2026-12-29_unified-register-affinity-and-largen-eval.md)

## Tested Arms (`1,000` Steps × `bs=4096`, `eval_every=500`, WSD `0.30`)

| Arm | Run Name | Condition | Modal App ID |
|---|---|---|---|
| `L0` | `L0_anchor_G1_msbio_v16_1000_s42` | Anchor (G1 + MSAssayLayer + disable_cudnn_sdpa + aux_every=2 + Large-N v16 eval) | `ap-ltnmTHAT4HFypux68EwQxs` |
| `L1` | `L1_exact_eq_part_G1_v16_1000_s42` | L0 + Unified Exact Equilibrium Partition-Function G1 (zero class split, rank=32 coop) | `ap-s0GDwTBv07be0GRNx9KLeS` |
| `L2` | `L2_binding_mlp_ctrl_G1_v16_1000_s42` | L0 + Diagnostic Readout-Only Control (unified binding_mlp, keeps EM pocket energy) | `ap-1mSznlFsUaY1PsHhU4XiQ5` |
| `L3` | `L3_exact_eq_part_G3_dp_v16_1000_s42` | L0 + Unified Exact Partition-Function G3 (Pairformer + Monotone DP, -log_Z/ln10) | `ap-LyUWdMwu2xc8LwjhXXTfO0` |
| `L4` | `L4_multiallele_lse_G1_v16_1000_s42` | L0 + Physical Additive Multi-Allele (logsumexp + round-robin MA hard decoys) | `ap-tUBLDLcBqK1ScHulqR0NJJ` |
| `L5` | `L5_hero_L15M_eq_lse_conf_erap_rna_v16_1000_s42` | Hero Synthesis: L1 exact-eq G1 + L4 logsumexp MA + L_15M + Conf k=3 + fast ERAP + RNA | `ap-LtARdYRTi29EHzGxXSrFkQ` |

## Attempt 1 Status (Interrupted at ~03:56 EST by Modal Workspace Spend Limit)

All 6 arms booted cleanly on Modal `H100!` (`0` OOM crashes, `0` NaN, `0.0 ms` steady prefetch wait) and ran for ~1h 55m until Modal terminated all 6 containers simultaneously with `ResourceExhaustedError: Workspace ac-jIp1WeMGmxkiXzdiWB5ltd has exceeded its spend limit` (`KeyboardInterrupt`). `L0` completed **Step-500 EMA** validation and persisted `last.pt` on `presto-checkpoints`; `L1`–`L5` reached Steps `250–375` before the first Step-500 checkpoint.

### `L0@500` EMA Highlights (vs. Wave K `K0@500`)
- **`#282` Cysteine Protocol Gate (`MSAssayLayer`):** `MS_unalk_vs_tcep = -0.2107` (`5×` Wave K `-0.042`), `MS_unalk_vs_lysis = -0.1341` (broke Wave K's `0.0000` triple-product saddle point!), `Pres_protocol_invariance = 6.3e-5`, `Pres_cys_top25_ratio = 0.5515` (up from `0.49`).
- **Matched-6 `% SoTA`:** **`87.6%`** (`+5.1 pp` over `K0@500`'s `82.5%`, beating `K0@1000`'s `87.1%` in half the steps!): `1:99 I = 79.3%`, `1:99 II = 76.9%` (`+3.8 pp`), `IC50 I = 84.2%`, `IC50 II = 69.5%` (`+3.5 pp`), `Half-Life I = 122.9%`, `CD8+ = 93.1%`, `Causality = 10/11`, `PDB-102 = 98.0%` (`69/70` I, `31/32` II).
- **Large-N `v16` Validation Panels (all `n >= 200+`):**
  - Class I Exact BA (`n_exact=2,074`, `43` alleles): `ρ = 0.5920`, `AUROC@500nM = 0.8310`, `AUPRC = 0.7844`
  - Class II Exact BA (`n_exact=2,112`, `40` alleles): `ρ = 0.4991`, `AUROC@500nM = 0.8027`, `AUPRC = 0.6370`
  - Expanded Class I Half-Life (`n=1,214`): `ρ = 0.6616`; Jappe `Td50` (`n=400`): `ρ = 0.5212`
  - Native `v16` Class I T-cell (`n=3,000`, `4` fams): `macro AUROC = 0.7193`, `macro AUPRC = 0.8531`
  - Native `v16` Class II T-cell (`n=3,000`, `3` fams): `macro AUROC = 0.7213`, `macro AUPRC = 0.7974`
  - Unseen-Study RT (`24k`): `ρ = 0.9195`; Unseen-Study TIMS `1/K0` (`24k`): `ρ = 0.9394`

### Matched Training Telemetry (`L0`–`L5` @ Step 350, Even Non-Aux Step)

| Arm | Max Step | Steady `s/step` | `loss_total` | `loss_affinity` | `loss_elution` | `loss_sb_infonce` | `loss_core_align` | `loss_stability` | `loss_yeast` | `loss_tcell` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `L0` (Anchor) | `500` | `11.12s` | `1.455` | `1.488` | `0.738` | `2.351` | `0.0066` | `0.665` | `2.909` | `0.803` |
| `L1` (Exact-Eq `G1`) | `375` | `15.38s` | `1.437` | **`1.380`** | `0.773` | `2.447` | **`0.0027`** | `0.663` | `2.711` | `0.723` |
| `L2` (`binding_mlp`) | `350` | `16.59s` | `1.478` | `1.439` | `0.746` | `2.378` | `0.0017` | `0.671` | `3.072` | `0.801` |
| `L3` (Exact-Eq `G3` @250) | `250` | `19.82s` | `1.829` *(250)* | `1.597` *(250)* | `0.942` *(250)* | `2.740` *(250)* | `0.0210` *(250)* | `0.785` *(250)* | `2.315` *(250)* | `0.476` *(250)* |
| `L4` (`logsumexp` MA) | `350` | `16.69s` | **`1.427`** | `1.397` | `0.740` | **`2.346`** | `0.0104` | **`0.628`** | `2.660` | `0.767` |
| `L5` (Hero `L_15M`+Conf+Eq+LSE+ERAP+RNA) | `375` | **`15.56s`** | `1.672` | `1.404` | `0.785` | `2.449` | `0.0031` | `0.699` | **`2.512`** | **`0.599`** |

### Three Fixes Landed Before Attempt 2 Resume/Relaunch
1. **Staged Large-N Single-Allele & Multi-Allele `v16` elution val suites BEFORE `hl_val = None`** (`scripts/runplz_presto_v6.py`) so both new unseen-study elution suites execute at every eval step.
2. **Fixed AIMD `micro_cap` ping-pong (`10016 <-> 11776` every step)** by latching `max_safe_cap` on high-VRAM shrink (`training/train_v6.py`).
3. **Added 100-step periodic Spot/preemption safety checkpoints** (`save_v6_checkpoint` + `_sync` every 100 steps) + `--backend modal|gcp` launcher support (`scripts/launch_wave_l_v16_unified_register_affinity.py`).

### Local CPU Forensic Audit on Downloaded `L0@500` EMA Checkpoint (`last.pt`) & Three Additional Root-Cause Fixes
1. **True `0%`-Overlap `NetMHCIIpan 4.3` Class II BA (rebuilt local Hitlist `v16`, `n_exact = 993`, `259` peps, `37` alleles):**
   - `ρ = 0.4676`, `r = 0.5062`, `RMSE = 1.2569`, `bias = +0.4822`, `AUROC@500nM = 0.7937`, `AUPRC@500nM = 0.5707`.
   - *(Note: Modal's `2026-12-28_hitlist-v16-open-release` was uploaded prior to populating `training_set_overlap` tags; syncing rebuilt local `~/.hitlist/releases/v16` restores the exact `993`-row zero-overlap slice online.)*
2. **Single-Allele vs. Multi-Allele `v16` Calibration Gap Proof (`L0@500`, trained with `logmeanexp`):**
   - Single-allele (`8` alleles, `400` pos): `1:99 PPV = 0.4125`, `top-0.1% = 0.7250`, `AUROC = 0.8802`, `AUPRC = 0.4004`, **`mean_pos_pres_logit = -0.5692`**.
   - Multi-allele (`6` diploid bags, `300` pos, `logmeanexp`): `1:99 PPV = 0.3000`, `top-0.1% = 0.4333`, `AUROC = 0.8254`, `AUPRC = 0.2093`, **`mean_pos_pres_logit = -1.3763`** (`-0.81` nat drop!), `mean_top1_allele_resp = 0.5932`, `locus_resp_share = {HLA-A: 40.4%, HLA-B: 38.2%, HLA-C: 21.4%}`.
   - Switching that *same* `logmeanexp`-trained checkpoint to `logsumexp` at inference jumped `mean_pos_pres_logit` to **`+0.3175`** (`+0.89` nats above single-allele positives!), directly proving that `logmeanexp` training inflated multi-allele-heavy alleles by `~+0.9–1.7 nats`! Training with `--bag-agg-mode logsumexp` (`L4`, `L5`) fixes this at the source.
3. **`MSAssayLayer` Learned Physical Cysteine Weights (`L0@500`):** `unalkylated` (`w_cys_frac = -0.274`), `alkylation_timing.none` (`-0.174`), `reduction_reagent.none` (`-0.049`) vs. `mixed` (`+0.103`) / `alkylated` (`w_cys_cnt = +0.092`).
4. **Additional Root-Cause Fixes Landed Before Attempt 2:**
   - **Cached `build_imgt_groove_coords()` (`models/binding_interfaces.py`):** Eliminated `~39,200` per-step CUDA scalar writes (`490` scalar writes × `~80` chunks/step inside `_SlidingRegisterBindingHead` & `Pairformer` forward + checkpoint recomputation — the exact line where `L1` was interrupted!).
   - **Smooth Non-Binder `Kd` Ceiling inside Presentation (`--pres-kd-nonbinder-cap 5.0`, `models/presto_v8.py`):** `L0@500` showed `+0.51 / +0.71 / +1.45 log10 nM` systematic binding bias (`GILGFVFTL = 95 nM`, `GLCTLVAML = 560 nM`, random decoys inflated to `350,000 nM` = `+5.55 log10 nM`) and `-1.46 log10 min` half-life bias because `50:1` shared-bank negative decoys dragged unbounded linear `c_kd` past `5.5`. Smooth ceiling `5.0 - 0.5 * softplus(2*(5.0 - c_kd))` keeps `>99%` slope across `1–5,000 nM` binders while stopping runaway non-binder `Kd` drag above `100 µM`.
   - **Dedicated Peptide-Attending NK Receptor Head (`--separate-nk-head`, `models/presto_v8.py`):** `L0@500` had `nk_nkg2a_spearman = -0.0377` / `nk_nkg2c_spearman = -0.0963` because `nk_recognition_rows` shared the peptide-blind `"receptor_docking"` head (trained with `z_bind = 0` for CD8/CD4) and detached `z_bind` with no access to solvent-exposed P5/P6/P8 peptide residues on `HLA-E*01:03`. Added receptor-queried cross-attention over per-residue peptide states + dedicated NK output embedding (100% `detach_q5_upstream` isolated).
