# Spec: Standalone Hitlist v2 (`v15`) Runner Wiring, `expression.parquet`, `#243`/`#278` Held-Out Eval & Modal Staging

- **Date:** 2026-12-27
- **Branch:** `feat/v15-runner-proteome-expression-and-indirect-eval` (stacked on PR `#279` `dc90362a`)
- **Related Issues / PRs:** `#242` (`#275`), `#243` (`#277`), `#278` (`#279`), `#236`
- **Target Corpus:** `~/.hitlist/releases/v15` (`hitlist 2.216.0`, `schema_version=4`, `726 MB`, 11 Parquet tables, `~41.0M` rows)

## 1. Problem Statement & Root Causes Found in Live Audit

1. **Standalone `v15` Proteome Crash (`KeyError: 'proteome'` / `ArrowInvalid`):**
   - `scripts/runplz_presto_v6.py:3330` checks only for `proteomes.parquet` (v1 4-table name), not `proteins.parquet` (Hitlist v2 name). Without `--supplement-corpus-dir`, `paths["proteome"]` is unset and line 4864 crashes.
   - `training/on_the_fly_decoys.py:106` hardcodes `columns=["proteome_id", "protein_id", "sequence"]`, whereas `v15/proteins.parquet` stores `["protein_id", "species", "sequence", "is_default_background", ...]`.
   - In standalone `v15` mode (no `--supplement-corpus-dir`), `paths.get("excl")` is `None`, so `OnTheFlyElutionDecoySampler` must receive `excluded_il_keys` from `hl_protected` (class-separated VAL + sealed-TEST embargo) so OTF decoys can never synthesize a protected peptide.

2. **Unwired `v15` `expression.parquet` (`SourceExpressionIndex`):**
   - `data/hitlist_v2_loader.py:1458` implements `load_hitlist_v2_expression_index`, keying `by_line` by `expression_profile_id` (e.g. `GTEx:Whole Blood`, `HeLa`, `721.221-Cas9-sgNT`).
   - Three breaks prevented it from working:
     1. `data/arrow_pool.py` did not copy `expression_profile_id` into `obs.provenance`.
     2. `data/source_expression_enrichment.py` & `training/on_the_fly_decoys.py` only looked up `line_key` / `cell_line_name`, not `expression_profile_id`, and never populated `source_expression` on-the-fly for normalized `v15` positives before applying `matched_expression_dropout_p`.
     3. `scripts/runplz_presto_v6.py:3460` only searched for legacy `source_expression_index.json.gz`, never calling `load_hitlist_v2_expression_index(hl_staged_dir)`.

3. **Explicit Accounting for `37,086` Cell-Free Capture / Ordinal Stabilization `pmhc_assays` Rows:**
   - Live `v15/pmhc_assays.parquet` contains `mhc_capture_intensity` (`22,875` `wang_2024_bat_mhci_rpld`, `unit=peak_area`), `mhc_capture_detection` (`14,188` `wei_2021_swine_sla1_rpld`, `unit=percent` 0–100 — NOT binary 0/1!), and `mhc_surface_stabilization` (`23` `morales_2025_hlag_hcmv`, `unit=ordinal_stabilization_tier_0_to_3`).
   - Routing continuous percent / ordinal stabilization into binary BCE `elution_observation` would corrupt the binary elution loss. Track them explicitly in `data/hitlist_v2_loader.py` under `quarantined_rows["deferred_cell_free_capture_or_ordinal"]` (separate from unexpected `unsupported_endpoint`) with clear documentation.

4. **Missing Held-Out Evaluation for `#243` (MS Intensity) & `#278` (Processing / Yeast / NK) + Zero-Leakage Split Alignment:**
   - `evaluate_indirect_ms_intensity_suite` (`training/indirect_ms_intensity.py:716`) is not called inside `scripts/runplz_presto_v6.py`.
   - Native `v15` `split="validation"` (`unseen_study_val=True`) provides:
     - `169,402` detected primary MS intensity rows across `20` unseen-study samples (`pmid:42653321`, `pmid:32161166`) → Metric 1 (within-sample Spearman & NDCG@20).
     - `21,358` (`15,584` exact) `ERAP1` shRNA vs control `apc_perturbation` contrasts (`pmid:32161166`) → Metric 2 (perturbation $\Delta\log_2$ Spearman & Pearson).
     - `72,977` monoallelic validation MS rows (+ `Part B`) → Metric 4 (monoallelic presentation AUROC/AUPRC).
     - `copies_per_cell`/`fmol` has `0` validation rows in `v15` (auto-reported cleanly as `n_obs=0`).
   - Native `v15` `split="validation"` has **`0`** quantitative proteasome/ERAP rows, **`0`** yeast display rows, and **`0`** NK library rows (100% live in `split="train"`).
   - **Zero-leakage solution:** Add opt-in `il_holdout_modalities: tuple[str, ...] = ()` and `il_holdout_val_mod: int = 10` on `HitlistV2LoadPolicy` reusing `_il_peptide_is_val_mask` + `_canonical_split_salt_for_modality` (`data/corpus_loader.py:1334`). When enabled for `("antigen_processing", "yeast_display_binding", "nk_receptor_binding")` in `runplz_presto_v6.py`, BOTH `load_hitlist_v2_release` AND `IndirectAssaySampler` enforce the **identical deterministic I/L-collapsed 90/10 peptide-disjoint split**:
     - Train pools & `#278` `IndirectAssaySampler(train)` strictly exclude the 10% validation I/L peptides.
     - Held-out `evaluate_v8_indirect_assay_suite` scores strictly the 10% held-out I/L peptides across within-sample Spearman/NDCG@20, processing same-substrate pairs, and **cross-arm 2×2 double-differences** (c20S/i20S & ERAP1/2/IRAP, cross-allele yeast display, NKG2A vs NKG2C).
   - Both `#243` and `#278` held-out evaluators run on EVERY `eval_every_steps` checkpoint whenever `is_hitlist_v2_release_dir(hl_staged_dir)` (even on Anchor `I0` where all `#243`/`#278` loss weights are `0.0`), writing `v_rec["indirect_ms_val"]` and `v_rec["indirect_assay_val"]` to `val_trajectory.jsonl`.

5. **Modal Volume Staging (`presto-checkpoints/2026-12-27_hitlist-v15-open-release/`):**
   - Stage all 11 `v15` Parquet tables + `manifest.json` (`726 MB`) + verified `protected_embargo_peptides.json.gz` (`test_accessed=False`, `cls1=53,408`, `cls2=21,729`) onto Modal Volume `presto-checkpoints/2026-12-27_hitlist-v15-open-release/`.
   - Keep `--supplement-corpus-dir` strictly opt-in (`""` for pure standalone `v15`, or `2026-12-25_presto-v14b-uncapped` when overlaying Jappe `Tm` + NetMHCIIpan-4.3 Class II BA + paired TCR α/β).

## 2. Verification Plan

1. Unit tests (`tests/test_v15_runner_proteome_expression_and_indirect_eval.py`):
   - `_load_proteome_parquet` on Hitlist v2 `proteins.parquet` (`species`, `is_default_background`, species-aware `_resolve_proteome_key`, `by_pid` retention of non-background proteins).
   - On-the-fly parent+decoy `SourceExpressionIndex` enrichment using `expression_profile_id` + `matched_expression_dropout_p` symmetry + zero missingness shortcut.
   - `HitlistV2LoadPolicy.il_holdout_modalities` exact 0% I/L-peptide overlap between train and validation across both `load_hitlist_v2_release` and `IndirectAssaySampler`.
   - Deferred quarantine accounting for `mhc_capture_intensity`, `mhc_capture_detection`, `mhc_surface_stabilization` (never coerced to binary `elution_observation`).
   - `evaluate_v8_indirect_ms_suite` and `evaluate_v8_indirect_assay_suite` finite outputs, 2×2 double-difference scoring, and `0.0` leak invariants.
   - AST / integration check of `scripts/runplz_presto_v6.py` wiring (`proteins.parquet`, `load_hitlist_v2_expression_index`, `hl_protected` OTF exclusion, `#243`/`#278` eval hooks).
2. Live `~/.hitlist/releases/v15` end-to-end smoke test (real `v15` tables + `PrestoV8` forward/eval).
3. Repo quality gates: `ruff check`, `ruff format --check`, `ty check --error-on-warning`, targeted + regression `pytest`.
4. Remote Modal Volume inventory verification of `presto-checkpoints/2026-12-27_hitlist-v15-open-release/`.
