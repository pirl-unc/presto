# PrestoV6 v5 — High-Level Wiring, Smart Negatives, Smart Comparisons, Real Hitlist Stratification & EMA (`V6_v5_smartneg_L15M` & `V6_v5_smartneg_M5M`)

- **Date:** 2026-12-12
- **Agent / Model:** Antigravity (Gemini 4 Neon)
- **Branch:** `feat/v6-unified-causal-presto`
- **Design Principle:** Zero sidecars, **zero hallucinated priors (`use_thymic_tolerance = False`)** — 100% grounded in real Hitlist experimental measurements (KOs, multi-species, multi-cell-type, multi-assay) + biologically valid one-way causal negatives + pocket-level cross-allele comparisons + healthy sub-module gradient flow (`EMA(0.995)` + FAMO floor `0.12` + per-module `grad_norm_*`).
- **Test Split Policy:** Held-out `TEST` remains strictly sealed (`test_accessed = False`).

## Controlled Upgrades Over `V6_v4b`
1. **Q0 `half_life` Detector Calibration (`hl_detector_bias`):** Separates `radioactivity` SPA (`NetMHCstabpan`) vs. `fluorescence` assay offsets while keeping intrinsic physical `k_off` shared (fixes `I__radioactivity__clean` drag on `HL74`), paired with detector-scoped stability pairwise ranking and a `0.12` FAMO floor (`prior=0.16`).
2. **Smart Comparisons Across All Modules:**
   - **Q0 Cross-Allele MS Binding InfoNCE (`AlleleSwapPool`, `16` anchors/class × `16` disjoint-allele MS negatives, `w=0.20`, `temp=0.25`):** Pure `-log10_kd` pocket-motif supervision for BOTH Class I and Class II (zero processing/MS shortcuts).
   - **Q5 Within-`(MHC, assay_family)` T-Cell Pairwise Ranking (`w=0.15`):** Directly optimizes within-allele AUROC across all 4 T-cell assay families independent of `track_offsets`.
   - **Q1/Q2/Q3 Stratified Wave 9A Paired-Control APC Contrasts (`32` pairs/step across all 20 real Hitlist studies, `w=0.30`).**
3. **Rich Biologically Grounded Synthetic Negatives (Cosine-Decayed Ratios):**
   - `OnTheFlyElutionDecoySampler` (`70%` parent-length matched `5..40`, `k_same_protein=2`, gentle same-length HNM `k_hard: 0→2`, `pool=24`, start `20%`).
   - `CausalCrossEndpointNegativeGenerator` (`IC50 >= 20k nM` & `half_life <= 5 min` → soft `elution=0` & `tcell=0`, cosine-decayed `1.0 → 0.20`, `max 48/step`, strictly screened against train positives).
   - `SyntheticNegativeLayerer` (`avg_fraction=0.10`, `cosine_decay` → `0.029` late: empirical column pocket-scrambled binding negatives + AA-matched random binding negatives + cross-class MHC swaps; `supported_interventions=()` so KOs stay 100% real Hitlist!).
4. **Every-Output-in-Every-Batch Data Mix + RAM-Aware Full Pools:**
   - Stratifies every minibatch across stability strata (`cls × endpoint × detector`), all 4 T-cell families (`CD8+` & `CD4+`), all Q1 cleavage/TAP assays, and all 20 APC contrast studies; loads `1.2M` Cls I elut / `800k` Cls II elut / ALL `302k` APC contrasts on `>=45 GB` RAM hosts (Colab A100 / Modal H100).
5. **Improved Gradient Flow & Evaluation:**
   - `EMA(0.995)` evaluated at every checkpoint and persisted in `last.pt` (`ema_state_dict`).
   - Per-module `grad_norm_{encoder,groove_physics,processing_flux,loading_surface,ms_observation,effector_tcell}` logged in `telemetry.jsonl`.
   - Reports per-family macro `cd8_macro_auc` / `cd4_macro_auc` alongside pooled AUROC.

## Runs
- **`V6_v5_smartneg_L15M` (`L_15M`, `15.1M` params, `10,000` steps, Colab A100):** `modal_runs/2026-12-12_presto-v6_colab_A100_v5_smartneg_L15M/`
- **`V6_v5_smartneg_M5M` (`M_5.3M`, `5.4M` params, `8,000` steps, Colab L4):** `modal_runs/2026-12-12_presto-v6_colab_L4_v5_smartneg_M5M/`
