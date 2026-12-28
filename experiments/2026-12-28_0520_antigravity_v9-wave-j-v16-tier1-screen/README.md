# Wave J — Single-Factor Tier-1 Comparative Screen on Standalone Hitlist `v16` (`J0`–`J7`)

- **Experiment ID:** `2026-12-28_0520_antigravity_v9-wave-j-v16-tier1-screen`
- **Date:** `2026-12-28`
- **Agent / Model:** Antigravity
- **Git Commit:** `7a470ee6` for `J1`–`J7` (`J0` completed @ `2759b127`, branch `feat/tensor-collation-and-lab-digestion`)
- **H100! Occupancy & Gradient-Flow Diagnostics:** [`h100_diag_v16.json`](h100_diag_v16.json) (`v4` full 4-config + 16-module grad flow) · [`h100_diag_v16_v5.json`](h100_diag_v16_v5.json) (`v5` post-fix verification: `J1` `16.27s → 9.10s → 6.28s/step`, `2.59×` faster, `8,746` sup rows/s, `SM=45.7%`, `35.5 GB` alloc VRAM, `bkt_gather=11/11`, `0/0` NaN/Inf)
- **Design Spec:** [`2026-12-28_wave-j-v16-tier1-screen.md`](../agents/antigravity/plans/2026-12-28_wave-j-v16-tier1-screen.md)
- **Reproducibility Bundle:** [`reproduce/launch.sh`](reproduce/launch.sh) · [`reproduce/launch.json`](reproduce/launch.json) · [`reproduce/source/launch_wave_j_v16_tier1_screen.py`](reproduce/source/launch_wave_j_v16_tier1_screen.py)
- **Handoff Doc:** [`tasks/handoff_wave_j_v16_2026-12-28.md`](../../tasks/handoff_wave_j_v16_2026-12-28.md)

## 1. Dataset, Curation & Blinding Contract

- **Dataset:** Standalone `SCHEMA_VERSION = 8` Hitlist `v16` (`presto-checkpoints/2026-12-28_hitlist-v16-open-release/`, `14/14` files byte-verified, `1,261.5 MB`, zero legacy `v14b` supplement).
- **Integrity Verification (Live `J1` Receipt):** `test_accessed = False`, `3,789` stratified label-parity checks (`status = "ok"`, `0` violations), `0` alkylation remapped samples (native `v16` `HitlistMSProtocolNormalizer` auto-retired), `20` active streams (`2,157,332` Class I elution, `885,043` Class II elution, `301,880` untyped elution, `3,467,424` quantitative MS abundance across `2,184` runs >= 4, `1,838,251` train RT / `755,369` train IM + `48,000` native unseen-study validation RT/IM, `1,873,754` lab enzymatic digests / `164,648` MAPP proteasome MS / `72,177` MS1 [`66,725` pos / `5,452` neg], `1,844,787` APC perturbation contrasts across `194` studies, `342,654` cleavage rows, `19,625` clean stability rows, `728,695` yeast display, `46,493` NK binding, `153,271` T-cell responses, `20,814` paired TCR).
- **Leak-Free Structural Registers:** `463` train PDB complexes loaded strictly from `v16/structural_registers.parquet` (`split == "train"`); `102` held-out validation (`70` Class I + `32` Class II) and `103` sealed TEST complexes have exact `0` I/L-collapsed overlap.
- **12-Axis MS Chemistry:** `alkylation_state` (`mixed` distinct from `unknown` + `19.51%` `unalkylated` + `19.80%` `open_cysteinylation` + `19.97%` `alkylated`), `reduction_reagent`, and `alkylation_timing` active across `MSAssayLayer`.
- **Blinding & Statistical Hygiene:** Canonical Hitlist `TEST` (`test_accessed = False`) and unpublished UNC NUT carcinoma remain **strictly sealed** throughout Wave J Tier-1 selection (`blind-once` rule). Public external dev cohorts (`COLO829`, `HCC1395`) are evaluated only as secondary diagnostics; headline internal metrics enforce `n >= 100`.

## 2. Training, Architecture & Loss Contract

- **Hardware:** `PRESTO_MODAL_GPU=H100!` (`NVIDIA H100 80GB HBM3`, `79.2 GB`, `MODAL_IMAGE_BUILDER_VERSION=2025.06`, `seed=42`).
- **Base Recipe (`J1` Anchor):** `G1` (`v8_sliding_softpocket_fixed__add_proj`, `M_5.3M` = `13,886,537` params, `groove_grid_mode=binding_groove`), `2,000` steps × `bs=2048` (`eval_every=500`, `lr=5.6e-4`, `warmup=150`, WSD `decay=0.30`, `CompositeMuonAdamW` `beta2=0.95`, `bf16` AMP, `torch.compile`, `--use-tensor-collation`, `--separate-lab-digestion`, `--aux-every-k-steps 4`, `--fast-peptide-ms-batch-size 1024`, `--fast-peptide-ms-weight 0.35`, decoupled Phase-B `--use-shared-bank-negatives` with `k_neg=50` [`42` fresh rotating disjoint-shard + `8` zero-pass replayed hard], `bank_size=56`, `disjoint_sets=500`, checkpointed pair/presentation chunking).
- **Loss Weights & Mapping:** Unified protected-core FAMO (`elution`, `affinity`, `stability`, `tcell`, `processing`, `yeast_continuous`, `quant_abundance`, `ms_detect`, `nk_receptor`, `docking=0.25`) + direct MS physics (`0.25`) + core alignment (`0.10`) + nested consistency (`0.15`) + quant allele-diff (`0.20`) + allele-swap (`0.08`) + APC contrast (`0.30`) + enzyme contrast (`0.10`) + TCR InfoNCE (`0.15`) + binder register entropy (`0.020` open-only, ramped from 35%) + WT presentation residual L2 (`0.02`, bound `1.5`) + affinity offset L2 (`0.02`) + T-cell modulator L2 (`0.03`).
- **Canary Verification (`J1`, `ap-ueDUAEovyIVI6j9u31HgCp`):**
  - Passed all 20-stream `v16` fail-closed integrity gates (`3,789` checks, `0` violations, `0` alkylation remaps, `27` active endpoints at Step 0).
  - Step 1: `loss=14.2715`, `elut=11.6514`, `sb=50:1(Up=18,761, Upr=44,170, nce=4.41, h=0)`, `vram=30.5 GB` (`38.5%` H100, zero AIMD backoff).
  - Step 25: `loss=9.5830`, `elut=1.5692`, `sb=50:1(Up=19,874, Upr=43,390, nce=4.32, h=8,040)` (`100%` `8`-hard/positive zero-pass replay), `wait=0ms`, `vram=32.4 GB`, `s/step=8.29s` (heavy 4× aux step).

## 3. Live Wave J Arms (`J0` Completed + `J1`–`J7` Detached on Modal `H100!` @ `7a470ee6`)

| Arm | Modal App ID | Status | Run Name | Single Factor vs. `J1` Anchor | Budget (`bs × steps`) |
|---|---|---|---|---|---|
| **J0** | `ap-YA2i8oWZmXXIf3fideMduB` | **DONE** (`5.01h`) | `J0_ctrl_10x_G1_v16_2k_bs2048_s42` | Legacy `10:1` OTF + `hnm_every=4` (direct `10:1` vs. `50:1` control) | `2048 × 2,000` (`0.53` Cls-I / `0.97` Cls-II ep) |
| **J1** | `ap-LBn3RvZv69RaOhW8GnXcMf` | Running | `J1_anchor_sb50x_G1_v16_2k_bs2048_s42` | **Frozen Anchor** (`50:1` Async Shared-Bank `v5` + Zero-Pass Replay, `500` disjoint sets, `55%/65%` parent-length-matched + shuffled `5..40`-mers, length-sorted cand-budgeted chunks) | `2048 × 2,000` (`~3.5h`) |
| **J2** | `ap-xipZSGywG8orJgPHtYN6sq` | Running | `J2_sb64x_G1_v16_2k_bs2048_s42` | `64:1` Shared-Bank depth (`54` fresh + `10` hard, `bank_size=70`) | `2048 × 2,000` |
| **J3** | `ap-vB2gwvDxnyPi0F4ko1p4Cp` | Running | `J3_conf_k3_sb50x_G1_v16_2k_bs2048_s42` | `--conformer-kernel-size 3` (pad-masked Conformer depthwise conv `k=3`) | `2048 × 2,000` |
| **J4** | `ap-Ybz62ONZmWH3D4WKdNJCge` | Running | `J4_conf_k5_sb50x_G1_v16_2k_bs2048_s42` | `--conformer-kernel-size 5` (pad-masked Conformer depthwise conv `k=5`) | `2048 × 2,000` |
| **J5** | `ap-c6FpIr4mpoydD0mxUC3wf7` | Running | `J5_scale_L15M_sb50x_G1_v16_2k_bs2048_s42` | `--size-preset L_15M` (`~33.5M` shared trunk capacity) | `2048 × 2,000` |
| **J6** | `ap-CvkCFLMMU7zS301o8OPvBf` | Running | `J6_waveI_bio_synth_sb50x_G1_v16_2k_bs2048_s42` | Proven Wave-I zero-regression bio synthesis (`I5` ERAP `#280` + `I6` RNA + `I10` `#278` NK) | `2048 × 2,000` |
| **J7** | `ap-cl8sIoXDmPSw2CoI391lKt` | Running | `J7_full1ep_bs4096_sb50x_G1_v16_2548_s42` | Full `1.00` Class I epoch (`bs=4096 × 2,548`, `lr=8.0e-4`, `pms=2048`, `eval_every=637`) | `4096 × 2,548` (`1.00` Cls-I / `2.47` Cls-II ep) |

## 4. Status & Pending Closeout

- **Status:** Running on Modal `H100!` (ETA `~3.0–3.8h` for `J0`–`J6`, `~4.2–5.0h` for `J7`).
- **Closeout Requirements:** Harvest all 8 `val_trajectory.jsonl` / `summary.json` / `telemetry.jsonl` / Modal logs, dump all 8 `val_predictions.npz`, compute 4,000-resample paired bootstraps (`1:99`, `1:999`, `Exp HL I n=1,214`, `Jappe Tm n=400`, `IC50 I/II`, `CD8/CD4`, `v16` `102`-complex held-out PDB crystal registers, `v16` unseen-study `806k` RT & `558k` TIMS IM, `#282` Cysteine De-Biasing Gate `Pres` vs. 5-protocol `MS_Obs`, `chen_2020_b51` ERAP1-KD), run public dev-only external eval (`COLO829`/`HCC1395` ONLY — keep canonical `TEST` and unpublished UNC NUT strictly sealed), and record final results and promotion decisions here and in [`experiments/experiment_log.md`](../experiment_log.md).
