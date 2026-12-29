# Wave K — Tier-2 Validation & Synthesis on Hitlist `v16` (`1,500` Steps × `bs=4096`)

- **Date:** 2026-12-29
- **Author:** Antigravity
- **Tier:** **Tier 2 — Detailed Validation & Synthesis** (`~0.80` epoch Class I elution, `1.46` epochs Class II elution, `3.1` epochs Class I quantitative affinity, `7.5` epochs Class II quantitative affinity, `12.5` epochs stability; `6×` more examples per run than Wave J `bs=2048 × 500`)
- **Hardware Contract:** `PRESTO_MODAL_GPU=H100!` (80 GB HBM3, SM 9.0, BF16, `torch.compile` with persistent Inductor volume cache, `HardwareRuntimePlanner` + zero-oscillation AIMD `71f0e1ea`; portable `--backend gcp` fallback supported via `runplz gcp`)
- **Dataset Contract:** Standalone rebuilt `SCHEMA_VERSION = 8` Hitlist `v16` (`2026-12-28_hitlist-v16-open-release`, canonical `TEST` strictly sealed with `test_accessed = False`, zero legacy supplement, warm LZ4 Arrow volume cache `1ef01d3c2c3a2119378d6dbf`).

## 1. Evidence & Bug Fixes Promoted from Wave J (`J0`–`J7`) + Codex Audit

Wave J (`500` steps, 8 arms, 4,000-resample paired bootstraps on row-aligned `val_predictions.npz`) and the concurrent Hitlist `v16` ingestion audit established six decisive findings:

1. **Critical Bug Fixed — Hitlist `v16` Binding & Stability Assay-Descriptor Routing (`data/arrow_pool.py`, `data/assay_measurement.py`, `models/presto_v8.py`):**
   - Hitlist `v16` uses `assay_mechanism` ∈ `{competitive_binding, direct_biophysical_binding}` (`283,200` training rows) and `assay_detector` ∈ `{radiometric, fluorescence_or_luminescence}` (`282,976` training rows) plus `assay_preparation="yeast_display"`.
   - Previously, `data/arrow_pool.py` silently dropped all of these to `"unknown"`, leaving `ic50_fluor_purified` and `half_life_fluor` / `half_life_radio` detector heads bitwise zero.
   - Wave K fixes this cleanly (preserving `fluorescence_or_luminescence` as its own combined optical category, mapping unambiguous aliases, zero-filling new `assay_axis_emb` keys for `strict=True` backward compatibility, and verifying live parameter updates in `test_v16_assay_descriptor_routing_and_gradient_update`) and also routes the online enzyme specificity probe through `forward_batch` (`LabDigestionHead`).
2. **Runtime Bug Fixed — AIMD `micro_cap` / `sb_skip_ckpt` Limit-Cycle Oscillation (`71f0e1ea`, `training/train_v6.py`):**
   - Wave J `H100!` logs showed a 3-step oscillation cutting `micro_cap` below `batch_rows` whenever `sb_skip_ckpt` tripped `target_high`, forcing Phase-B double forwards. Wave K shrinks and latches `sb_skip_ckpt` *first* before touching `micro_cap`, keeping `bs=4096` locked in fast single-pass Phase A (`~7–9 s/step`).
3. **`50:1` Async Shared-Bank (`J1`) Beats Legacy `10:1` OTF (`J0`) Cleanly:** `+3.26 pp` Large-N Mean-6 (`73.93%` vs. `70.67%`), `+4.3 pp*` `IC50` II, `+5.2 pp` `1:99` I, `+9.6 pp` `1:99` II, `100%` PDB-102. **Locked in as default.** (`64:1` `J2` boosted `1:999` I `+10.8 pp` but regressed `IC50` I `-8.8 pp*` and `IC50` II `-3.9 pp*` -> defer.)
4. **`bs=4096`, `lr=8.0e-4`, `pms=2048` (`J7`) Is the Clear #1 Single-Factor Winner:** **`78.00%`** Large-N Mean-6 (`+4.07 pp` over `J1`, `+7.33 pp` over `J0`) with **5 statistically significant wins and zero regressions** (`1:999` II `+55.2 pp*`, `IC50` I `+6.2 pp*`, `Exp HL I n=1,214` `+6.2 pp*`, `CD8` `+3.2 pp*`, `CD4` `+12.0 pp*`), `#1` unseen-study RT (`0.9145`) & IM (`0.9351`), and **11/11 (100%) biological causality**. **Promoted to Wave K Anchor (`K0`).**
5. **Conformer `k=3` (`J3`) Beats `k=5` (`J4`) Cleanly:** `J3` delivered `+17.2 pp*` `1:999` II, `#1` `chen_2020_b51` P2-Pro vs. P2-Ala (`0.478`), `#1` `#282` cysteine dissociation (`-0.112`, protocol-invariant), fastest throughput (`6.55 s/step`), and **zero significant regressions** — whereas `k=5` (`J4`) regressed `1:999` I `-22.7 pp*` and `Exp HL I` `-5.9 pp*`. **Promote `k=3` (`K1`); retire `k=5`.**
6. **Untuned Multi-Model Ensembling Is a Massive Multiplier:** Equal-weight untuned ensembling of just 3–4 diverse Wave J models jumped Large-N Mean-6 from `78.00% → 81.80%` (`+3.80 pp`), `1:99` I to `87.9%`, `1:999` I to `88.0%`, `1:99` II to `76.9%` (`+13.5 pp*`), `Exp HL I` to `81.7%` (`+2.3 pp*`), and `PDB-102` to `100.0%`. Wave K's 5 arms are designed both as a strict single-factor attribution ladder AND a maximally diverse 5-model Hero ensemble.

## 2. Wave K Arm Matrix (5 Clean Tier-2 Arms, `1,500` Steps × `bs=4096`, `eval_every=500`)

| Arm | Run Name | Strict Single-Factor Change | Attribution Question Answered | Est. `H100!` Wall / Cost |
|---|---|---|---|---|
| `K0` | `K0_anchor_bs4096_G1_v16_1500_s42` | **Anchor (`J7` + v16 detector fix + AIMD fix):** `G1`, `M_5.3M`, `50:1` Shared-Bank, `bs=4096`, `lr=8.0e-4`, `pms=2048`, `1,500` steps (`warmup=150`, WSD `0.30`) | (a) `K0@500` vs. `J7@500` isolates the 283k `v16` binding/stability detector-routing fix; (b) `500 → 1,000 → 1,500` measures near-full-epoch convergence. | `~3.8h` / `~$15` |
| `K1` | `K1_conf_k3_bs4096_G1_v16_1500_s42` | **vs. `K0`:** `+ --conformer-kernel-size 3` | Does Conformer `k=3` sustain its `1:999` II, `IC50` I, `chen_2020_b51`, and cysteine wins at `bs=4096` × `1,500` steps? | `~3.8h` / `~$15` |
| `K2` | `K2_erap_rna_conf_k3_bs4096_v16_1500_s42` | **vs. `K1`:** `+ --use-mechanistic-erap-module` + `--use-source-expression` | Do mechanistic ERAP (`#280`) + source RNA expression improve `chen_2020_b51`, `1:999`, and stability without `J6`'s 500-step `IC50` I dip? | `~4.2h` / `~$17` |
| `K3` | `K3_scale_L15M_conf_k3_bs4096_v16_1500_s42` | **vs. `K1`:** `M_5.3M` (`14.7M`) → `L_15M` (`~34.7M`, `lr=5.0e-4`) | Does `L_15M` + Conformer `k=3` break past `M_5.3M` once trained at `6×` Wave J data volume (`bs=4096 × 1,500`)? | `~6.0h` / `~$24` |
| `K4` | `K4_bio_nk_conf_k3_bs4096_v16_1500_s42` | **vs. `K2`:** `+ --indirect-nk-rank-weight 0.10 --indirect-nk-rank-gauss-weight 0.08 --indirect-nk-double-diff-weight 0.15` | Isolates whether `#278` indirect NK libraries caused `J6`'s Class I IC50 dip or add clean NK/T-cell wins at Tier-2 scale. | `~4.4h` / `~$18` |

**Total Estimated Wave K Compute:** `~$89` across 5 Tier-2 arms on Modal `H100!` (`+ ~$2` for single-H100 full `.npz` closeout + untuned multi-model ensembles).

## 3. Evaluation, Statistical Rigor & Promotion Criteria

- **Checkpoints:** Matched evaluations at **Step 500**, **Step 1,000**, and **Step 1,500** (`save-before-eval` enabled).
- **Zero Leakage:** Canonical Hitlist `TEST` (`test_accessed = False`) and unpublished UNC NUT carcinoma remain strictly sealed during Wave K model selection.
- **Closeout:** Full GPU `.npz` dump across all 5 arms (`1:99` & `1:999` PPV + AUROC + AUPRC, exact `IC50` I/II Spearman/Pearson/RMSE + `<=500 nM` thresholded metrics, `Exp HL I n=1,214`, `Jappe Tm n=400`, `CD8`/`CD4`, `v16` unseen-study RT/IM, `102` held-out PDB crystal registers + `12` unseen-vs-v41, `chen_2020_b51`, `#282` cysteine audit, `ref_10k` calibration/Guo `T`, optical vs. radiometric IC50 & half-life head weight audit, and 4,000-resample paired bootstraps on both single arms and untuned multi-model ensembles).
- **Hero Promotion Gate:** Top Tier-2 single architecture(s) with clean paired bootstrap evidence and zero severe regressions advance to **Tier 3 Hero (`2–3` seeds, `3,000–5,000` steps)** before unsealing final external/test confirmation once.
