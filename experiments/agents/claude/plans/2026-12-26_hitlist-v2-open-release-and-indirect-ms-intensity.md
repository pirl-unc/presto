# Spec: Hitlist v2 (`open_release`) Native Loader (`#242`) & Indirect MS Intensity Objectives (`#243`)

- **Date:** 2026-12-26
- **Issues:** `pirl-unc/presto#242`, `pirl-unc/presto#243`, `pirl-unc/presto#235`, `pirl-unc/hitlist#1740`, `pirl-unc/hitlist#1773`
- **Live Verification Corpus:** `~/.hitlist/releases/v15` (`hitlist 2.215.0`, `41.0M` rows across 11 SHA-256 + FK-verified Parquet tables, `677 MB`)
- **PR Stack:**
  1. **PR `#242` (`feat/hitlist-v2-open-release-adapter`, stacked on `#241`):** `data/hitlist_v2_loader.py` + auto-detection in `data/corpus_loader.py` & `scripts/runplz_presto_v6.py` + comprehensive unit & live-`v15` tests (`tests/test_hitlist_v2_open_release_loader.py`).
  2. **PR `#243` (`feat/indirect-ms-intensity-objectives`, stacked on PR `#242`):** `data/ms_intensity_pairs.py` + `training/indirect_ms_intensity.py` + opt-in integration in `training/train_v8.py` & `scripts/runplz_presto_v6.py` + unit/parity/gradient tests (`tests/test_indirect_ms_intensity_objectives.py`).

## Part 1 — PR `#242`: Native `hitlist.open_release` Star-Schema Loader

### Core Invariants (Verified Against Live `~/.hitlist/releases/v15`)
1. **Zero-copy pure-PyArrow star-schema ingestion** (with pure-PyArrow direct fallback when `hitlist` package is absent):
   - Reads `mhc.parquet` (`864` pre-resolved MHC molecules), `samples.parquet` (`38,880` samples), `peptide_mappings.parquet` (`2.47M` unique primary peptide→protein flank mappings), `proteins.parquet` (`283,691` proteins), `expression.parquet` (`6.38M` RNA/protein rows), and the 6 physics-scoped fact tables (`mhc_ms_peptides`, `bulk_ms_peptides`, `pmhc_assays`, `processing_assays`, `receptor_assays`, `contrasts`).
   - Strictly enforces `test_accessed=False` on training loads, `include_unknown_reference_year=False` when `max_reference_year` is set (`hitlist#1750`), `exclude_mhc_species=("gallus", "canis")`, and `PMID 22394599` non-pMHC stability quarantine (`#1718`).
   - Applies self-retiring `HitlistMSProtocolNormalizer` on `samples` (restoring `unalkylated` until upstream emits it) and shared `ContrastCurationPolicy` on `contrasts` (restoring `presence_delta` via `(value_a, value_b)` + B2M contaminant guard, including `shapiro_2025_hap1` which is now in `split="train"` in `v15`!).
2. **Untargeted DDA missingness hygiene (`#242` Rule 2):**
   - `detected == True` + `is_primary_precursor == True` → positive presentation + uncensored quantitative intensity.
   - `detected == False` & `lod_basis == "reported_lloq"` → calibrated left-censored abundance bound (`qualifier = "<"`, `value = lod_value`, `is_below_lod = True`).
   - `detected == False` & `lod_basis == "empirical_run_min"` (`2.12M` train rows in `v15`) → **NEVER** binary `y = 0` non-binding negatives; routed strictly to `contrasts.parquet` and opt-in asymmetric LoD margin pairs (`#243`).
   - All charge states (`primary_precursors_only = False`) retained for `ms_retention_time` (`3.24M` rows) and `ms_ion_mobility` (`1.55M` rows).
3. **77.1% MS presence deduplication (`#242` Rule 3):**
   - Deduplicates `(study_id, mhc_ids, peptide_proforma)` across quantitative + qualitative MS in presence classification (`class1_elution_ms`, `class2_elution_ms`, `untyped_elution_ms`) while preserving all quantitative rows for intensity/RT/IM/contrasts.
4. **Forward-compatible `SCHEMA_VERSION >= 3` metadata hygiene (`#242` Rules 4 & 5):**
   - Uses `exclude_predicted_restriction=True` and `exclude_contaminants=True` when columns exist (`is_predicted_restriction`, `is_potential_contaminant`), preserves `is_monoallelic`, `mhc_allele_set_completeness` (`complete` / `pooled_or_over_diploid` / `partial_subset` / `untyped`), `allele_pairing_status`, `mhc_capture_locus`, `fdr_tier`, and row-level `ms_id_evidence`.

## Part 2 — PR `#243`: Five Complementary Indirect MS Intensity Objectives

All five objectives are modular, opt-in (default weight `0.0`), and independently ablatable:
1. **Within-sample, same-protein pairs** (`ms_same_protein_weight`):
   - Joins `(sample_id, protein_id)` via `peptide_mappings.is_primary == True` (`20,202` multi-peptide groups / `205,647` peptides in `bulk_ms_peptides`; large multi-peptide coverage in `mhc_ms_peptides`).
   - Bulk (`mhc_ids == []`) supervises pure MS1 flyability difference $g_\theta(i) - g_\theta(j)$ via `predict_ms_intensity_component`; MHC-MS supervises processing + binding/stability + flyability difference with source protein abundance cancelled identically.
2. **Within-sample pairwise Bradley-Terry SoftMargin (deadband $\delta = 0.3$) + Huber log-ratio** (`ms_within_sample_rank_weight`):
   - Monotone-invariant ranking on `psm_count` / `tmt_reporter_intensity` + continuous Huber log-ratio on linear intensity units (`arbitrary_intensity`, `peak_area`, `peak_intensity`).
3. **Within-sample Rank-Gauss (normal scores) transform** (`ms_rank_gauss_weight`):
   - Precomputes $z_{i,s} = \Phi^{-1}(\text{rank}(I_{i,s}) / (N_s + 1))$ per `sample_id` in vectorized NumPy/SciPy (zero $O(K^2)$ cost) and trains with scalar Huber loss.
4. **Same-peptide cross-arm & 2×2 double-differences** (`ms_double_diff_weight`):
   - Samples quads $(i, j, a, b)$ co-quantified across two arms $(a, b)$ of the same study (`shapiro_2025_hap1`, `strazar_2023`, `bergseng_2015_dq`, `olsson_2022_dodm_ratio`), supervising $((\hat{y}_{i,a} - \hat{y}_{i,b}) - (\hat{y}_{j,a} - \hat{y}_{j,b}))$ so **both** peptide flyability $g_\theta(i), g_\theta(j)$ and run gains $b_a, b_b$ cancel identically.
5. **Detected vs. below-LoD asymmetric margin pairs** (`ms_asym_lod_weight`):
   - Pairs detected peptide $i$ with below-LoD peptide $j$ in the same `sample_id` (preferring shared `protein_id`) using exact margin $m_{ij} = \log_{10}(I_{i,s} / \text{lod}_s) > 0$, weighted `1.0` for `reported_lloq` and `0.15` (configurable) for `empirical_run_min`.
6. **Orthogonal `#243` Validation Suite (`evaluate_indirect_ms_intensity_suite`):**
   - Evaluates within-sample Spearman $\rho$ & NDCG@20 on unseen studies, perturbation $\Delta\log_2$ correlation, absolute `copies_per_cell`/`fmol` calibration, and clean mono-allelic presentation AUROC/AUPRC.
