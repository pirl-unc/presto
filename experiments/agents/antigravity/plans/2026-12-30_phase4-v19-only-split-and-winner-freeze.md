# Phase 4 Spec — v19-Only Data Layer, `train_v8` Split, Negative Consolidation & Wave M/D/F Winner Freeze

- **Date:** 2026-12-30
- **Author:** Antigravity
- **Starting Baseline:** `HEAD = 6a97fb47`, `72` tracked production `.py` files (`72,938` LOC), `./lint.sh` clean (`815` files), `./test.sh` `488 passed, 0 failed`.
- **Target:** Shrink production codebase from `~73k` LOC toward `~40–45k` LOC with cohesive stage modules, zero legacy v12/v14 corpus paths, unified batch-negative pipeline, unified metrics helpers, and frozen Wave M/D/F winners.

## Execution Order (Checkpoint-Safe First, Winner-Freeze Informed by Wave F)

1. **Phase 4.1 — Split `training/train_v8.py` (5,390 LOC) + Centralize `training/metrics.py` (`strict=True` neutral):**
   - Create `training/metrics.py` with canonical `safe_spearman`, `safe_pearson`, `safe_auroc`, `safe_auprc`, `ndcg_at_k` (replacing duplicates in `training/isolated_assay_eval.py`, `training/v6_release_gates.py`, `training/indirect_ms_intensity.py`, `scripts/pin_v16_disjoint_external_sota.py`).
   - Split `training/train_v8.py` into 4 cohesive modules:
     - `training/v8_losses.py` (Tobit/interval NLL, `_V8BatchPlan`, `_build_v8_plan`, `_pack_v8_atomic_microbatches`, `_compute_shared_bank_elution_terms`, `_compute_v8_chunk`, `compute_v8_fast_peptide_ms_loss`).
     - `training/v8_contrasts.py` (APC contrasts + eval, fused/single binding contrasts, coreceptor swap, TCR InfoNCE, enzyme contrast, DIA-vs-DDA contrast, PDB register & Cys debiasing evals).
     - `training/v8_optimizer.py` (`v8_stage_grad_norms`, `compute_v8_lr`, param group builders, `CompositeMuonAdamW`, `build_v8_optimizer`).
     - `training/v8_step.py` (`train_step_v8` + progressive helpers until Phase 4.4).
   - Keep `training/train_v8.py` as a thin re-export facade preserving 100% backward compatibility for all external imports and tests.

2. **Phase 4.2 — Consolidate Overlapping Negative Generators (`strict=True` neutral):**
   - Merge `training/causal_negatives.py`, `training/synthetic_negatives.py`, and `data/binding_negatives.py` into one clean `training/batch_negatives.py` (removing unused `proteome_index` branch and duplicated AA-weight/MHC helpers).
   - Trim unreachable/unused KO counterfactual specs in `data/biological_prior_negatives.py` (retaining active cross-class MHC swaps and active B2M/TAP/CIITA/HLA-DO counterfactual helpers).

3. **Phase 4.3 — Retire Legacy v12/v14 Parquet Shard Paths (`strict=True` neutral):**
   - Slim `data/modular_sources.py` (`1,468 → ~320` LOC): delete unused `ObservationIndex`, `ParquetObservationWriter`, `write_observation_dicts_parquet`, `discover_corpus_sources`, `compute_joint_class_stratum_weights`, `normalized_observation`, legacy shard tuples, and dead `tests/test_parquet_observation_index.py` (keeping `read_observations_parquet`, `write_observations_parquet`, `file_sha256`, `_obs_measurement_key`).
   - Slim `data/measurement_curation.py` (`1,236 → ~650` LOC): remove pre-v2 dict censoring (`screen_censoring`, `summarize_shared_limits`, `reported_measurement`, `curated_measurement`, `infer_lab_key`, `source_fingerprint`) and pre-v2-only tests in `tests/test_measurement_curation.py` while keeping `screen_v2_pmhc_censoring`, `apply_curated_band_intervals`, `CensorScreenPolicy`, `_evaluate_panel_extremes`, `assay_method_context`.
   - Slim `data/corpus_loader.py` (`3,250 → ~1,650` LOC): remove dead `write_corpus_manifest`, legacy v14 shard accounting constants, legacy 4-table `observations.parquet`/`observations/*.parquet` reader branches inside `load_hitlist_unified_export` (dispatching directly to Hitlist v2 `load_hitlist_v2_release`), and unused v12 helpers.
   - Slim `data/source_expression_enrichment.py` (`409 → ~250` LOC): drop legacy v12 `from_hitlist_bundle` (`line_expression.parquet`/`primary_flanks.parquet`) & `enrich_parquet_in_place` once Hitlist v2 `load_hitlist_v2_expression_index` is the sole producer.
   - Remove legacy v12/v14 `else:` / `elif use_wave10_shards:` / `elif use_wave11_shards:` shard-loading branches from `scripts/runplz_presto_v6.py` (~800–1,000 LOC removed) so Hitlist v2/v19+ is the single training corpus path.

4. **Phase 4.4 — Close Out Wave F (`v19`, 8 Arms), Freeze Wave M/D/F Winners & Retire `runplz_presto_v6.py` Naming:**
   - Once Wave F finishes on GCP H100s, pull all 8 `disjoint_14panel_eval.json` + `val_trajectory.jsonl` + `summary.json`, delete all 8 VMs (zero stray VMs), and close out Wave F in `README.md` + `experiments/experiment_log.md`.
   - Freeze empirically confirmed Wave M/D/F winners as clean defaults, delete decisively losing branches (`discrete_terminus`, `groove_cross_layers > 1`, `exact_equilibrium_partition`, retired `use_lean_aligned_encoder`, retired progressive-stage curriculum / `StageAnchorRegularizer` / `compute_v8_mhc_pretrain_loss`, retired `M0b` curated band override), slim `PrestoV8Config`, and slim/rename `scripts/runplz_presto_v6.py` → `scripts/train_presto.py` (with minimal backward-compat shim if external launchers reference it).

## Verification Gates (Every Stage)
- `PYTHON=/Users/iskander/code/shared-virtual-env/bin/python ./lint.sh` (`0` ruff/format/ty diagnostics).
- Targeted `pytest -q` per stage + full `PATH="/Users/iskander/code/shared-virtual-env/bin:$PATH" ./test.sh -q` at completion.
- Keep `TEST`, `zero_shot_ptm_holdout`, and UNC NUT strictly sealed (`test_accessed = False`).
