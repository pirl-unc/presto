# 2026-12-27 Fail-Closed Data-Flow & Label-Integrity Gates, Five `v15` Bug Fixes & `SCHEMA_VERSION = 6` Support

## Motivation

Line-by-line audit of Hitlist `v15` Parquet -> Arrow pools -> minibatch/decoy assembly -> `PrestoV8.forward_batch` -> `train_step_v8` uncovered five concrete bugs and a systemic root cause (permissive `else 1.0` default coercion on `NULL`, silent `row.get(...) -> None` schema drift, and no automated source-vs-hydrated or Step-0 minibatch integrity gate):

1. **94,216 inverted `is_below_lod == True` labels** (`62,480` Holec 2025 Class I yeast display non-binders coerced `NULL -> +1.0, qualifier='='`; `26,954` ERAP + `4,782` proteasome undetected rows coerced `NULL -> y = 1.0`).
2. **Missing `run_group_id` / `arm_id` on `v15`** collapsing distinct MS runs, LC gradients, `±HLA-DM` arms, units, and KIR mutants into shared within-run groups, compounded by `examples_per_stratum_block=1` scattering yeast/NK pools.
3. **All-positive (`y = 1.0`, zero-negative) BCE** on `bulk_observation` (3.62M), `endolysosomal_cleavage` (15.9k), and `tcr_binding` (200k VDJdb).
4. **Two biophysical contract mismatches**: `mcshan_morozov_2021_tapbpr` (42-timepoint FP kinetic decay curves of one peptide) routed into `yeast_display_binding`; `sim_2021_kir2dl2_3_hlac` point-mutant KIR receptors (`perturbation_mode == "allotype_variant"`) carrying wild-type `receptor_gene`.
5. **Five gradient/metadata wiring gaps**: synthetic `precursor_peptide` flanks unused (`48.2k` ERAP + `19.5k` proteasome), MEROPS 8-mer `P4..P1 | P1'..P4'` scissile bond offset by 4 aa, missing `cut_boundary` leaving `proc_n_boundary_proj`/`proc_c_boundary_proj` at zero grad, legacy enzyme-less `proteasome_observation -> tap` fallback, `tcr_surface_w` mismatch in `compute_v8_tcr_infonce_loss` on `G3`, and `compute_v8_enzyme_contrast_loss` bypassing `endolysosomal_processing_state`.
6. **Parallel Hitlist `SCHEMA_VERSION = 6` compatibility**: renamed `processing_pathway` / `delivery_mode` enums, polyclonal `endpoint == "tcr_binding"` (empty `tcr_alpha`/`tcr_beta`) -> `tcell_response (pmhc_multimer)`, `qc:cdr3fix_failed` & synthetic `phage_display_mutagenesis_library` quarantine, and full stitched V-domain TCR support.

## Architecture

### 1. Permanent Fail-Closed Gate Module: `data/integrity_gates.py`
- `resolve_target_fail_closed(...)`: single strict target parser banning all `NULL -> 1.0` fallbacks.
- `audit_hitlist_v2_label_parity(...)`: stratified source-vs-hydrated check ensuring `is_below_lod` and `raw == 0` never hydrate to `(value > 0, qualifier == '=')`, non-LoD `NULL` never enters training streams, and continuous strata satisfy `Spearman(raw, hydrated) >= 0.999`.
- `audit_within_sample_groups(...)`: verifies unique `(sample_id, unit)` purity and multi-peptide variance (`>= 2` unique peptides per sample group) across scale-free streams.
- `audit_step_bce_negatives(...)`: Step-0/Step-1 gate raising `RuntimeError` if any BCE-supervised endpoint has `pos_rate > 0.999` or `< 0.001` without matched negatives/decoys.
- `format_step0_endpoint_truth_table(...)`: concise Step-0 receipt logged before Step 1.

### 2. Ingestion & `SCHEMA_VERSION = 6` Updates (`data/assay_routing.py`, `data/biological_context.py`, `data/arrow_pool.py`, `data/hitlist_v2_loader.py`)
- Fail-closed target resolution in `arrow_pool.py` and upstream quarantine of non-LoD `NULL` values in `hitlist_v2_loader.py`.
- Quarantine `tapbpr_bound_intermediate` (`deferred_kinetic_timecourse`) and WT-labeled mutant innate receptors (`unmutated_receptor_variant`, `perturbation_mode == "allotype_variant"`).
- Stamp canonical `run_group_id = f"sample_{sample_id}"` on all v2 tables lacking `run_group_id`.
- Attach experimental substrate flanks from `precursor_peptide` when `peptide` is a proper substring; align MEROPS 8-mer `endolysosomal_cleavage` scissile bonds (`P4..P1 | P1'..P4'`) to N-terminal cut junction (`peptide = pep[4:] + c_flank[:8]`, `source_n = (n_flank + pep[:4])[-15:]`, `source_c = c_flank[8:23]`); populate `cut_boundary` (`n_term` / `both`) and preserve it in `provenance`.
- Add full v5 + v6 `processing_pathway`, `delivery_mode`, polyclonal `tcr_binding`, `evidence_criteria` (`qc:cdr3fix_failed`), and `receptor_origin` (`phage_display_mutagenesis_library`) handling.

### 3. Minibatches, OTF Negatives & Gradient Wiring (`training/on_the_fly_decoys.py`, `models/presto_v8.py`, `training/train_v8.py`, `scripts/runplz_presto_v6.py`)
- Add same-protein/proteome OTF decoys for `bulk_observation` and same-protein shifted-window OTF decoys for `endolysosomal` `digest_observation` positives.
- Skip all-positive BCE on `tcr_binding` when `tcr_bind_neg == 0` and symmetric `tcr_infonce` is active.
- Scope `_yeast_arm_group_key`, `_quant_abund_group_key`, `nk_g`, and `ms_quantity:*` by `(source, run_group_id/sample_id, unit, ...)` and use per-sample block sampling (`examples_per_stratum_block=12`) on `yeast_pool` and `nk_pool`.
- Remove legacy `enz_s == "none" and ep == "proteasome_observation" -> tap` fallback; route `proteasome_observation` into `q1_n_mu`/`q1_c_mu` boundary supervision; use `tcr_surface_w` in `compute_v8_tcr_infonce_loss`; route endolysosomal enzymes through `endolysosomal_processing_state` in `compute_v8_enzyme_contrast_loss`.
- Wire `audit_hitlist_v2_label_parity`, `audit_step_bce_negatives`, `audit_within_sample_groups`, and Step-0 truth table into loader and runner.

## Verification
- Adversarial unit tests proving every gate catches injected label flips, all-positive BCE, single-peptide time-courses, mutant receptors, and v6 schema fixtures.
- `ruff check`, `ruff format --check`, `ty check --error-on-warning` (0 diagnostics).
- Full pytest suites + live `~/.hitlist/releases/v15` load + Step-1 minibatch & `train_step_v8` gradient audit.
