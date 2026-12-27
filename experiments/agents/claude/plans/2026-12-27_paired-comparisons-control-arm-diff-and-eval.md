# 2026-12-27 Paired Comparisons Control-Bug Fix, `sample_id_a` vs. `sample_id_b` Arm Diffing, `#243` Context Propagation & Held-Out Contrast Eval

## Motivation (Live Forensic Findings on `~/.hitlist/releases/v15/contrasts.parquet`)

A live audit of all `4,098,498` rows (`4,073,369` train, `21,358` val, `3,771` test) across the 6 contrast types in Hitlist `v15` uncovered two silent `0.0`-delta bugs and several representation/curation bugs:

1. **Critical Bug #1 — `_make_control_observation` leaves KO/KD/inhibitor interventions ON the control arm (`1,683,151` / `2,535,757` kept rows = 66.4%):**
   - `data/quantitative_processing_ingestion.py:_map_perturbation_to_context` sets `interventions={"knockout:<gene>": present}` and returns `ctrl_i = {}`.
   - `training/train_v6.py:_make_control_observation` (imported by `training/train_v8.py`) initializes `ctrl_interv = dict(ctx.interventions)` and only removes keys explicitly set to `"absent"` in `control_interventions`.
   - Result: `ctrl_ctx == pert_ctx` identically for all KO/KD/inhibitor contrasts, forcing `pred_fc == 0.0` (zero context gradient, inflating `log_var`).
2. **Critical Bug #2 — `#243` `IndirectMSIntensitySampler` 2×2 double-difference strips perturbation/cytokine context (`14,669 / 14,884` = 98.6% of contrast arm pairs):**
   - `data/ms_intensity_pairs.py` extracts `(sample_id_a, sample_id_b)` arm pairs from `contrasts.parquet`, but `WithinSampleMSItem` and `training/indirect_ms_intensity.py:_ms_item_to_observation` only attach `source_n/c` and `ms_assay`, dropping `interventions`, `cytokines`, `components`, and `cell_type`.
3. **Arm-A vs. Arm-B metadata ignored (`samples.parquet` diffing, sign inversions, non-perturbation pollution, missing `hap1_b2m_ko` MHC fallback, missing `LNPEP`/`MTOR`):**
   - `build_apc_contrast_pool_from_contrasts` ignores `samples.perturbation_mode`, `active_machinery`/`absent_machinery` diffs, `incubation_time_min`, and `arm_b_mhc_ids`, causing:
     - Sign inversions on `olsson_2022_dodm_ratio` (4/5 arms), `winter_2017` (`i20S` vs `c20S`), `invitrospi_2023`, `stamatakis_2020`, `stamatakis_2021`.
     - Loss of `goldberg_2025_mapp` (`106k` `c20S;i20S` vs `c20S`), `soh2024_digestion` (`213k` incubation-time contrasts), `kaur_2023`/`pxd054743`/`wei_2021` cross-allele contrasts, `strazar_2023` Torin1 (`MTOR`), and `rappazzo_2020` `±HLA-DM` `enrichment_delta` (`30.6k`).
     - `721k` zero-delta non-perturbation rows polluting the pool (`gomez_zepeda` timsTOF/`SARS-CoV-2 Spike`, `chong_2018` cell-input titrations, `pollock_2021` `Adpgk` mis-tagged as cytokine).
     - `hap1_b2m_ko` (`143.6k` rows) lacking `mhc_ids` on `sample_id_a` while `sample_id_b` (`hap1_wildtype`) has HAP1's 3 Class I alleles.
     - Targeted heavy-standard absolute assays (`stopfer_2021_surequant_isomhc`, `tsao_2024_erap_hlae`) downgraded to relative LFQ plex-centering.
     - `tapasin_dependence_score` (`97` rows in `processing_assays.parquet`) kept by `_PROCESSING_KEEP_ENDPOINTS` yet unmapped in `resolve_hitlist_endpoint_strict` (latent crash).
4. **No held-out validation contrast evaluation (`chen_2020_b51_erap1_kd`, `21,358` rows):**
   - `scripts/runplz_presto_v6.py` never builds `apc_contrast_val` from `hl_val.contrasts_table` or evaluates held-out quantitative APC contrast accuracy/Spearman/sign/censor separation.

---

## Implementation Plan

1. **Sequence Catalog & Continuous Time Modulator (`data/biology_sequences.json`, `data/biology_sequences.py`, `models/presto_v8.py`):**
   - Add canonical Ensembl Release 110 human protein sequences for `LNPEP` (IRAP, `ENSG00000113441`, `1,025 aa`) and `MTOR` (`ENSG00000198793`, `2,549 aa`).
   - Add aliases (`IRAP`→`LNPEP`, `I20S`→`PSMB8/9/10`, `C20S`→`PSMB5/6/7`, `torin`/`torin1`→`MTOR`, `loss_of_function:` negative prefix, `irap` enzyme).
   - Add fast offline catalog check `resolve_context_sequence_signature(ctx)` (zero `pyensembl` fallback) so contrast filtering guarantees strictly non-zero model-visible deltas offline and on Modal.
   - Recognize `"incubation_time_min"` (defaulting to minutes) and explicit `0.0` (`t0h` → `1e-3 h`, `d_time = -3.0`) in `ContinuousAssayModulator.extract_normalized_vector` while preserving exact `0.0` when omitted or at `60 min`.
2. **Fix Bug #1 (`training/train_v6.py`, `data/quantitative_processing_ingestion.py`):**
   - Fix `_make_control_observation` so empty `control_interventions={}` clears perturbed-arm interventions (`ctrl_interv = {}`, matching `training/apc_contrasts.py`), while non-empty `control_interventions` selectively pops/sets keys; add optional `control_enzyme`, `control_preparation`/`control_preparation_units`, and `control_mhc` hydration.
   - Update `_map_perturbation_to_context` to explicitly populate `ctrl_i[k] = "absent"` for all added interventions, support `loss_of_function` and `absent_vs_present`, map `LNPEP`/`MTOR`, and reject non-cytokine tokens on `cytokine` mode.
3. **Arm-A + Arm-B Join, Biological Diffing & Curation Policy (`data/hitlist_v2_loader.py`, `data/hitlist_normalizer.py`, `data/corpus_loader.py`):**
   - Support Hitlist `SCHEMA_VERSION=5` `comparison_type` alongside `contrast_type` across `_read_v2_contrasts`, `build_apc_contrast_pool_from_contrasts`, and `extract_dia_vs_dda_pairs_from_contrasts`.
   - Add `_join_contrast_arm_b_columns` in `data/hitlist_v2_loader.py` attaching `arm_b_*` biological columns + `hap1_b2m_ko` MHC-ID inheritance from `sample_id_b` when `mhc_ids` is empty on a genetic-loss arm A.
   - Quarantine `tapasin_dependence_score` cleanly in `data/hitlist_v2_loader.py` (`deferred_chaperone_score`) instead of crashing during batch materialization.
   - Upgrade `ContrastCurationPolicy` to preserve absolute calibration on `stopfer_2021_surequant_isomhc` and `tsao_2024_erap_hlae` alongside `hipmhc`, and allow `enrichment_delta` strictly when `contrast_type == "dm_editing"` (`rappazzo_2020_scmhc2_yeast` `±HLA-DM`).
   - Upgrade `build_apc_contrast_pool_from_contrasts` to construct `(pert_ctx, ctrl_spec)` by diffing `sample_id_a` vs. `sample_id_b` (`perturbation_mode`, `active_machinery`/`absent_machinery`, `cytokines`, `incubation_time_min`, `mhc_ids`) with clean fallback for legacy/synthetic tables, and enforce the offline non-zero-delta invariant with detailed drop telemetry in `pool.stats`.
4. **Fix Bug #2 (`data/ms_intensity_pairs.py`, `training/indirect_ms_intensity.py`):**
   - Add `_extract_bio_context_by_sample` in `data/ms_intensity_pairs.py`, store `bio_ctx_by_sample` on `_CompactMSTableIndex`, and attach `interventions`, `cytokines`, `components`, `cell_type` onto `WithinSampleMSItem`.
   - Propagate those fields onto `Context` in `training/indirect_ms_intensity.py:_ms_item_to_observation`.
   - Filter `IndirectMSIntensitySampler._dd_arm_shared` to retain only arm pairs that differ in MHC alleles, `ms_assay`, or resolvable biological context, reporting `dd_arm_pairs_skipped_identical_context` in `summary()`.
5. **Held-Out Quantitative Contrast Evaluator (`training/train_v8.py`, `scripts/runplz_presto_v6.py`):**
   - Add `evaluate_v8_apc_contrast_suite(model, val_rows, *, max_rows=4096, batch_size=256)` reporting exact-FC Spearman, Pearson, RMSE, sign accuracy (`|target| >= 0.5`), censored-loss/gain separation, `frac_nonzero_pred_delta`, and per-dataset breakdown.
   - Wire `apc_contrast_val` from `hl_val.contrasts_table` into `scripts/runplz_presto_v6.py` before releasing `hl_val`, logging `v_rec["apc_contrast_val"]` on every eval step.
6. **Comprehensive Verification:**
   - Unit tests (`tests/test_paired_comparisons_and_arm_diff.py`) proving:
     - `_make_control_observation` produces non-zero `PrestoV8` `(pert - ctrl)` delta & live `ctx_encoder` gradients for KO/KD/inhibitor/OE/cytokine/enzyme-swap/timecourse/cross-MHC contrasts.
     - Arm-A vs. Arm-B diffing handles all biological patterns (`shapiro_2025` B2M MHC fallback, `olsson_2022` DO/DM signs + dose tiers, `rappazzo_2020` `±HLA-DM` `enrichment_delta`, `winter_2017` i20S vs c20S, `goldberg_2025` i20S induction, `stamatakis_2020/2021` +ERAP/IRAP vs none, `soh2024` timecourse, `kaur_2023` B*44:02 vs B*44:05, `strazar_2023` Torin1→MTOR, `pxd051490` TLR2 vs TLR3, `comparison_type` v5 compat), while cleanly filtering non-perturbation/unresolved pairs (`gomez_zepeda`, `chong_2018` titration, `pollock_2021` `Adpgk`).
     - `#243` `IndirectMSIntensitySampler` propagates perturbation context into `double_difference_loss` with non-zero gradients into `ctx_encoder` and filters truly identical-context arm pairs.
     - `evaluate_v8_apc_contrast_suite` produces finite metrics with `frac_nonzero_pred_delta > 0.99`.
   - Live `~/.hitlist/releases/v15` verification measuring before/after active non-zero-delta row counts across all 6 families + `#243` DD arm pairs + live `PrestoV8` forward/backward + `chen_2020_b51_erap1_kd` val eval.
   - Full repo gates: `ruff format --check`, `ruff check`, `ty check --error-on-warning`, and all relevant `pytest` suites.
