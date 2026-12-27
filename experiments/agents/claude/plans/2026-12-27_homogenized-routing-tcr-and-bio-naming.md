# Homogenized Hitlist v15 Full-Data Utilization, Balanced Batching, Unified Routing & Biologist-Friendly Naming Plan

- **Date:** 2026-12-27
- **Branch:** `feat/v15-runner-proteome-expression-and-indirect-eval` (stacked on `dba16a76`)
- **Goal:** Make Presto cleanly use all scientifically valid data in Hitlist `v15` and train off all active inputs and outputs equally well, while collapsing duplicated routing/context code and removing cryptic internal naming (`q0`/`q1`/`q5`/`z_proc_endo_ctx`/`g_*`).

## 1. Live `v15` Audit Findings Addressed by This Plan
1. **Non-MS & mixed-score capture assays (`processing_assays.parquet` + `pmhc_assays.parquet`):**
   - `mcshan_morozov_2021_tapbpr` (`1,149` rows, `mP` fluorescence polarization) currently maps to `elution_quantity:intensity` (wrongly adding MS flyability + cellular processing) → route declaratively to exogenous, MS-free `pmhc_quantity:cell_free_capture` with `TAPBPL` context.
   - Whole-cell IP-MS datasets in `processing_assays.parquet` (`halabi_2021_chicken_blb2`, `harrison_2026_chicken_bf2_2101`, `cagi_2026_cyhv2_mhcii`, `morales_2025_hlag_hcmv`: `22,549` rows) have `processing_pathway="endogenous_whole_cell"` & `assay_detector="lc_ms_ms"`, but spurious `delivery_mode="exogenous_peptide"` and mixed search scores (`peaks_minus10lgp`, `psm_score`) → force `delivery="endogenous"` + binary `elution_observation` (`value=1.0`, `unit="binary"`), routing into `class1_elution_ms` / `class2_elution_ms` (still honoring `Gallus`/`Canis` species embargo).
   - Cell-free RPLD refolding + LC-MS (`wang_2024_bat_mhci_rpld` + `wei_2021_swine_sla1_rpld`, `37,063` rows in `pmhc_assays.parquet`): live `mhc.parquet` check proved `828` (`SLA-1*04:01 R156A`) and `834` (`SLA-1*13:01 F99Y`) have exact single-residue mutant groove sequences (`is_mutant=True`), while only `sample 11263` (`mylu_b67_01_dmqqpw`, `4,702` rows) reuses WT `mhc_id=777` (`is_mutant=False`, `perturbation_mode="loss_of_function"`). Quarantine `11263` (`unmutated_mhc_deletion_construct`) and recover **`~28,308` positive bat + swine WT + swine point-mutant RPLD binders** into `class1_elution_ms` with `delivery="peptide"` (pure intrinsic binding + MS flyability, zero Stage 2 processing) — AND update `training/on_the_fly_decoys.py` so OTF decoys inherit `parent.context.delivery` (zero delivery shortcut!).
   - Keep allele-only `tapasin_dependence_score` (`97` rows, `peptide=""`) and ordinal `mhc_surface_stabilization` (`23` rows, `0..3`) cleanly quarantined in the declarative routing table.
2. **Dead `cell_type` input on `v15` (`0%` → active across thousands of samples):**
   - `v15/samples.parquet` has `cell_line_name` (`12.2%`) and `source_tissue` (`18.7%`), not `cell_type`, so `PhysiologicalContextEncoder.cell_emb` was receiving 0% signal on `v15`. Join `source_tissue` and map `cell_line_name` + `source_tissue` → `_CANONICAL_CELL_TYPES` inside centralized `data/biological_context.py`.
   - Stop building unread `processing_pathways` dicts on every row in the CPU prefetcher.
3. **Endolysosomal direct cleavage (`merops_2022_endolysosomal_proteases`, `15,908` rows):**
   - Route `CTSB/D/E/G/K/L/S/V` and `LGMN` direct cleavage rows through the endolysosomal junction/processing branch in `PrestoV8.forward_batch` instead of the cytosolic proteasome/ERAP branch.
4. **Unified TCR specificity (paired α+β + single-chain β-only / α-only):**
   - Relax `data/modular.py` (`tcr`/`tcr_cellular` routes accept `tcr_a or tcr_b`), route any canonical TCRα or TCRβ row into `paired_tcr_recognition` in `data/hitlist_v2_loader.py` & `data/arrow_pool.py`, and upgrade `compute_v8_tcr_infonce_loss` to stratify by chain-completeness signature `(has_a, has_b)` and mask shared-chain false negatives.
5. **Silent `v15` stream zeroing & batch-balance gaps in `scripts/runplz_presto_v6.py`:**
   - Auto-enable loaded native Hitlist v2 / 4-table streams (`eff_use_wave10` / `eff_use_wave11`) instead of leaving `yeast_display`, `nk_receptor`, `quantitative_ms_abundance`, `ms_retention_time`, `ms_ion_mobility`, and `paired_dia_vs_dda` silently zeroed when legacy `--use-wave10-shards`/`--use-wave11-shards` flags are omitted!
   - Raise `bulk_proteomics_digests` floor from `1` → `>=16` rows/step so MHC-free MS flyability trains cleanly every step.
   - Add `--dedup-indirect-raw-streams` (default `True`): when `#243` or `#278` indirect weights are active for qMS / yeast display / NK, suppress noisy raw single-row regression draws for those uncalibrated streams while keeping calibrated physical assays direct.
   - Emit a Step-0 Input & Output Coverage Receipt logging active stream quotas + input-field coverage.
6. **Checkpoint-safe biologist-friendly internal renaming (`models/presto_v8.py`, `training/train_v8.py`):**
   - Replace cryptic local variables, dispatch groups, and selected module names (`z_proc_endo_ctx`, `q0_out`, `q1_mu`, `z_rc`, `z_eff`, `g_pmhc_q`, `g_tc_exog`, etc.) with explicit plain-English immunology names while preserving 100% backward-compatible checkpoint loading and dict-key aliases.

## 2. Implementation Steps
1. Create `data/assay_routing.py` (single declarative `AssayRouteSpec` registry) and `data/biological_context.py` (single biological context extractor, `cell_type` canonicalizer, arm differ, signature).
2. Wire `data/assay_routing.py` & `data/biological_context.py` across `data/hitlist_v2_loader.py`, `data/arrow_pool.py`, `data/corpus_loader.py`, `data/ms_intensity_pairs.py`, and fix OTF decoy `delivery` inheritance in `training/on_the_fly_decoys.py`.
3. Unify single-chain TCR routing (`data/modular.py`, `data/hitlist_v2_loader.py`, `data/arrow_pool.py`, `training/train_v8.py` stratified InfoNCE) and endolysosomal protease dispatch (`models/presto_v8.py`).
4. Fix `v15` stream auto-activation, `bulk_proteomics` floor, `#243`/`#278` raw-stream deduplication, and Step-0 coverage receipt (`scripts/runplz_presto_v6.py`, `data/batch_recipe.py`).
5. Apply checkpoint-safe biologist-friendly internal renaming in `models/presto_v8.py` & `training/train_v8.py`.
6. Write targeted unit tests, run live `~/.hitlist/releases/v15` end-to-end training smoke test (verifying all active inputs, outputs, and finite gradients), and pass `./lint.sh` + `./test.sh`.
