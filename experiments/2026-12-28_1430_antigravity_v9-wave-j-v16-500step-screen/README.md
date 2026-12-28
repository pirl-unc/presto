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

## 4. Results & Closeout

_Pending completion of all 8 Modal `H100!` apps (~60–95 min wall clock; 16-min health check armed). Will harvest Step-250 and Step-500 validation trajectories, save canonical row-aligned per-example `val_predictions.npz` dumps for all 8 arms, compute full held-out metrics (exact regression + `<=500 nM` thresholded AUROC/AUPRC/F1/BalAcc, `1:99` & `1:999` elution PPV, cysteine alkylation/reduction dissociation, v16 unseen-study RT/IM physics, 102 held-out PDB structural registers, `chen_2020_b51` ERAP1-KD), evaluate untuned multi-model ensemble combinations (equal-weight logit average & rank/z-score consensus) with 4,000-resample paired bootstrap 95% CIs, and update `experiments/experiment_log.md`._
