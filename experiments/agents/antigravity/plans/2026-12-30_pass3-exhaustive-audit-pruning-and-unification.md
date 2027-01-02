# Pass #3 Exhaustive File-by-File Codebase Audit, Pruning & Unification Spec

- **Date:** 2026-12-30
- **Author:** Antigravity
- **Scope:** All **288 tracked non-`experiments/` Python files (`188,070` LOC)** + root packaging/CI configs (`pyproject.toml`, `ruff.toml`, `pytest.ini`, `test.sh`, `lint.sh`, `scripts/check_wheel.py`) + `data/` packaged assets.
- **Trigger:** User requested a file-by-file pass across the entire repository asking three questions of every file:
  1. *Is this used?*
  2. *Is there an alternative better version somewhere else?*
  3. *Can this be merged with something else?*

---

## Summary of Findings & Target Shrinkage

Starting baseline after Phase 1 + Phase 2 + Pass #2 (`-85,001` net LOC): **288 tracked `.py` files (`188,070` LOC)**.

| Stage | Scope | Files Deleted / Merged | Est. Net LOC Saved | Real Bugs Fixed |
|---|---|---:|---:|---|
| **Stage 1** | `legacy/` (`75` files, `0` non-legacy importers), `evaluation/` (`7` files, superseded), `8` obsolete/broken `scripts/`, `tasks/audits/2026-09-07_output-quality/diagnose.py`, orphaned configs/fixtures (`conf/train/default.yaml`, `tests/golden_default_training_trace.json`, `tests/source_probe.py`), `3` unused `data/` assets, `14` strictly dead `tests/`, `pyproject.toml`/`ruff.toml`/`check_wheel.py` | **~110 files** | **~55,000 LOC** | Stops shipping `45.1k` LOC of `legacy/` in wheels & linting it on every CI run; adds missing `imgt_groove_3d_template.json` check to `scripts/check_wheel.py`; removes broken `presto-report`, `modal_workflow.py`, `diagnose.py`, `conftest.py` dead fixture. |
| **Stage 2** | `models/` + `cli/` + `inference/`: delete `models/{defaults,assay_measurement,thymic_tolerance,groove_geometry}.py`; merge `models/register_layout.py` → `models/binding_interfaces.py` and `cli/train.py` → `cli/main.py`; trim `1,102` LOC of 100% unreferenced pre-V8 `nn.Module`s in `models/imgt_groove.py`, dead methods in `models/{v8_context,ms_assay,encoders,execution_policy,presto_v8_ensemble,v8_binding,presto_v8}.py`; unify V8 checkpoint loader into `training/runner_checkpoints.py` | **6 files** | **~3,500–4,100 LOC** | **Fixes `KeyError` bug** in `models/presto_v8_ensemble.py:load_v8_checkpoint_strict()` (`model_state`/`ema_shadow` vs actual `model_state_dict`/`ema_state_dict`); merges multi-ckpt ensemble support into `eval_v16_disjoint_checkpoints.py` (retiring broken `eval_v8_ensemble.py`). |
| **Stage 3** | `data/`: extract `87`-LOC `data/embargo.py` (`ProtectedIdentityIndex`, `ClassSeparatedProtectedIndex`); delete **16** dead pre-v2 builders/wrappers (`build_v12_unified_corpus.py`, `build_wave10_holistic_hitlist.py`, `build_wave9_q1_and_species.py`, `scripts/build_wave11_dia_dda_intensity.py`, `bulk_proteomics_ingestion.py`, `quantitative_processing_ingestion.py`, `corpus_builder.py`, `hitlist_binding_expansion.py`, `allele_recovery.py` + `cell_line_hla_registry.json`, `flank_enrichment.py`, `groove.py`, `multi_prior_negatives.py`, `ms_equivalence.py`, `presentation.py`, `affinity_matching.py`, `curate_tcell_context.py`, `modular_lineage.py`); merge **5** fragmented modules (`modular_context.py` + `tcell_context_mapping.py` → `biological_context.py`; `modular_ordinal.py` + `modular_quantitative.py` + `tcell_assay.py` → `modular.py`); trim legacy blocks in `modular_sources.py`, `measurement_curation.py`, `biological_prior_negatives.py`, `binding_negatives.py`, `hitlist_normalizer.py`, `source_expression_enrichment.py`, `corpus_loader.py`, `hitlist_v2_loader.py`, `arrow_pool.py`, `data/__init__.py` | **~22 prod + ~11 test files** | **~21,000+ LOC** | **Fixes double-call bug** (`enrich_tcell_observation_context(curate_tcell_observation(obs))` ran context inference twice on every T-cell obs); breaks circular imports (`arrow_pool <-> biological_context <-> ms_intensity_pairs`); cuts `data/` in half while keeping Hitlist v2 (`v16–v19`) 100% intact. |
| **Stage 4** | `training/` + `scripts/runplz_presto_v6.py`: delete `allele_diff.py`, `processing_pairs.py`, `apc_contrasts.py` (repointing `QUANT_CONTRAST_KEY` → `v8_helpers.py`), `holdout_eval.py`, `class2_core_bootstrap.py` (inlining 15-LOC crystal loader); merge `famo.py` → `v8_helpers.py` and `causal_negatives.py` + `synthetic_negatives.py` → `batch_negatives.py`; centralize `_safe_spearman`/`_safe_pearson`/`_safe_auroc`/`_safe_auprc`; trim dead v4/v5 audits in `isolated_assay_eval.py` (`-387` LOC), dead `compute_disjoint_sota_scoreboard` in `sota_scoreboard.py` (`-144` LOC), dead `allele_swap_loss` (`-53` LOC), dead `derive_*_lengths` in `on_the_fly_decoys.py` (`-140` LOC), duplicated unfused/fused binding contrasts + Phase-A/B shared-bank + fast-MS + retired progressive/Stage-1B/EWC blocks in `train_v8.py` (`~850` LOC); trim dead `is_v8`/`PrestoV6`/supplement/v14/duplicate-ckpt blocks in `runplz_presto_v6.py` | **~7 prod files** | **~6,500–8,000 LOC** | **Fixes stale-attr coverage bug** in `runner_allocation.py:982-999` (`offset_tobit_samples` / `yeast_samples` / `nk_samples`); **fixes 25-flag `run_id` hash gap** in `runplz_presto_v6.py` `extra_id_cfg`; eliminates 4 duplicate metric implementations & fused/unfused loss drift. |

**Combined Pass #3 reduction:** **~145 files removed/merged, ~86,000–88,000 net LOC removed** (cumulative reduction from pre-Phase-1 `~273k` LOC → `~100k` LOC, **~63% total shrinkage**).

---

## Hard Safety Invariants (Verified Before & After Every Stage)

1. **`strict=True` checkpoint compatibility:** Every saved Wave L / M1 / M2 / D / F checkpoint MUST load cleanly with `strict=True` via `PrestoV8Config.from_dict(...)` and unified `load_v8_checkpoint(...)`. Do NOT delete `PrestoV8.tcell_ordinal_head` or `PrestoV8.identity_heads` tensors (keep parameter keys intact).
2. **Active GCP Wave compatibility:** `training/wave_base_args.py`, `scripts/eval_v16_disjoint_checkpoints.py`, `scripts/runplz_presto_v6.py:run_presto_v6` (all Wave M/D/F CLI args), `scripts/check_wheel.py`, `scripts/restore_experiment.py`, and `training/cpu_budget.py` (invoked by `test.sh:77`) MUST keep working cleanly.
3. **Zero collateral edits:** Never touch `/Users/iskander/code/hitlist`, `experiments/reports/presto_v9_campaign_report_2026-12-22.tex`, `experiments/reports/v9_campaign_ledger.json`, or any running GCP VM.
4. **Full gate verification on EVERY commit:**
   - `PYTHON=/Users/iskander/code/shared-virtual-env/bin/python ./lint.sh` (`0` errors, `0` warnings)
   - `PATH="/Users/iskander/code/shared-virtual-env/bin:$PATH" ./test.sh -q` (`0` failures)
   - Wave F dry-run preflight (`launch_gcp.py`) passes without error.
