# PrestoV6 v5 Spec — High-Level Wiring, Smart Negatives, Smart Comparisons, Data Mix & Sub-Module Gradient Flow

- **Date:** 2026-12-12
- **Branch:** `feat/v6-unified-causal-presto`
- **Goal:** Push zero-sidecar `PrestoV6` above **100% of Best External SoTA** across binding (`IC50 I/II`), stability (`HL74`), processing (`Q1` direct cleavage/TAP), presentation (`1:99` & `1:999` Cls I & II), MS observation, and T-cell (`CD8+` & `CD4+`) simultaneously, passing all 4 Codex Release Gates with **zero hallucinated priors** (`use_thymic_tolerance = False` by default; 100% real Hitlist experimental parameterization).

## 1. Q0 `half_life` Detector Calibration (`models/presto_v6.py`)
- Root cause of `I__radioactivity__clean` (`-0.12`) vs `I__fluorescence__clean` (`+0.55`): `GroovePhysicsCore` calibrates `ic50`/`kd`/`ec50` with `method_axis_bias`, but `half_life` outputs raw `log10_hl` with zero detector offset.
- Add zero-init `hl_detector_bias` (indexed by `AssayMethod.detector`, 8× scalar LR, zero weight decay) inside `GroovePhysicsCore` so `radioactivity` SPA (`NetMHCstabpan`) and `fluorescence` assays share ONE physical `k_off` while compensating for assay-specific baseline offsets. Backward-compatible with existing checkpoints (`strict=False` or zero-init default).

## 2. Smart Comparisons Across Every Sub-Module (`training/train_v6.py`)
1. **Q0 Cross-Allele Binding InfoNCE (`compute_v6_allele_swap_loss`, `allele_swap_weight=0.20`):**
   - Native `PrestoV6` integration of `training/allele_swap.py:AlleleSwapPool` (`16` anchors/class × `16` disjoint-allele MS-eluted negatives per step).
   - Scores purely through `model.groove_physics.score_pairs_batch` (`-log10_kd` ONLY — zero processing, zero flanks, zero MS bias) using shift-invariant InfoNCE (`temp=0.25`) so pocket motifs sharpen directly for both Class I & Class II (`IC50 II`, `IC50 I`, `1:999`) without shifting `log10(nM)` intercepts.
2. **Q0 Cross-Allele Same-Peptide Pairwise Ranking:**
   - Extend affinity pairwise ranking in `_compute_chunk_contribution` so exact `=` rows also form within-`(peptide, endpoint, detector, study)` cross-allele pairs (teaching pocket discrimination directly from multi-allele binding assays).
3. **Q5 Within-`(MHC, assay_family)` T-Cell Pairwise Ranking (`tcell_rank_weight=0.15`):**
   - Pairwise logistic ranking over positive vs negative T-cell rows sharing the same `(MHC_bag, assay_family)` inside each batch — optimizes within-allele AUROC directly independent of `track_offsets`.
4. **Q1/Q2/Q3 Stratified Wave 9A Paired-Control APC Contrasts (`32` pairs/step, `w=0.30`):**
   - Stratified across dataset families (Shapiro 2025 KOs `B2M`/`TAP1`/`TAP2`/`TAPBP`/`ERAP1`/`CALR`/`PDIA3`, Olsson 2022 `HLA-DM`/`HLA-DO`, MAPP proteasome/epoxomicin, Stopfer `IFNG`/palbo, ERAP1/2, TAPBPR) so EVERY batch hits all 5 trafficking routes & APC components!

## 3. Rich Biologically Grounded Synthetic Negatives at Cosine-Decayed Ratios (`scripts/runplz_presto_v6.py`)
1. **On-The-Fly Proteome Decoys (`OnTheFlyElutionDecoySampler`):**
   - `70%` parent-length matched (`5..40`), `k_same_protein=2`, gentle same-length HNM (`k_hard: 0→2`, `hard_pool_size=24`, start `20%`, `w=0.75`).
2. **Causal Cross-Endpoint Biophysical Negatives (`CausalCrossEndpointNegativeGenerator`):**
   - Real severe non-binders (`IC50/Kd >= 20,000 nM` → soft `elution=0` `w=0.25` + exogenous `tcell=0` `w=0.20`) and real ultra-unstable complexes (`half_life <= 5 min` → `elution=0` `w=0.15` + `tcell=0` `w=0.15`), cosine-decayed `1.0 → 0.20`, `max_emitted_per_step=48`, strictly screened against train positives.
3. **Composition-Resilient Synthetic Negative Layerer (`SyntheticNegativeLayerer`):**
   - `avg_fraction=0.10`, `schedule="cosine_decay"` (decays cleanly to `0.029` in late phase): empirical column **pocket-scrambled binding negatives** + **AA-matched random binding negatives** + **cross-class MHC swaps** (`supported_interventions=()` so KO/perturbation supervision stays 100% real Hitlist!).

## 4. Every-Output-in-Every-Batch Data Mix & Full Hitlist Coverage (`scripts/runplz_presto_v6.py`)
- Lift elution pool caps (`elut_I`: `400k → 1,200k`, `elut_II`: `300k → 800k`; `apc_contrasts`: `150k → ALL 302k`).
- Explicitly stratify every single minibatch across **every output**:
  - `elut_I` + `elut_II` (diverse alleles, species, cell types)
  - `aff_quant_I` (75%) + `aff_qual_I` (25%) + `aff_quant_II` (75%) + `aff_qual_II` (25%)
  - `stab_clean` explicitly stratified across `I_radioactivity`, `I_fluorescence`, `II_fluorescence`, and `td50` (0 suspect `1014192`/`1014194`)
  - `q1_proc_train` (proteasome 20S, immunoproteasome 20S, intact degradomics, DeepTAP)
  - `tcell_I` & `tcell_II` explicitly stratified across `pmhc_multimer`, `soluble_factor_release`, `activation_or_proliferation`, `cytotoxicity`
  - `bulk_rows` (4-enzyme alkylated + unalkylated MS detectability)
  - `apc_contrast_pool` stratified across KO / DM-DO / ERAP / TAPBPR / MAPP / IFNG!

## 5. Improved Gradient Flow & Evaluation (`training/train_v6.py`, `scripts/runplz_presto_v6.py`)
- **`EMA(0.995)`** (`training/modular_controls.py:EMA`): Updated every step, swapped in cleanly for validation evaluation, persisted in `last.pt` (`ema_state_dict`).
- **Per-family FAMO floor protection:** Raise `stability` minimum FAMO weight to `0.14` (via per-family floor / prior) so elution never starves `koff_head`.
- **Per-module gradient norm telemetry:** Log `grad_norm_{encoder,groove_physics,processing_flux,loading_surface,ms_observation,effector_tcell}` in `telemetry.jsonl` to prove healthy gradient flow across all 6 sub-modules.
- **Clean T-cell evaluation:** Report both offset-free `cd8_macro_auc` / `cd4_macro_auc` (mean across assay families) and per-family AUROC so distinct `track_offsets` never distort headline CD8+/CD4+ reporting.

## 6. Verification
- Unit tests covering: `hl_detector_bias` calibration + backward compatibility, `compute_v6_allele_swap_loss` gradient flow strictly into Q0 (zero Q1/Q4 grad), cross-allele same-peptide affinity ranking, within-`(MHC, family)` T-cell ranking, `CausalCrossEndpointNegativeGenerator` + `SyntheticNegativeLayerer` + `EMA` integration, and per-module `grad_norm` telemetry.
- `ruff check`, `ruff format --check`, `ty check --error-on-warning`, and full `pytest` on all PrestoV6 suites.
