# Spec: Builder Recovery, Structured Species/APC/Assay Context Tagging, & Upgraded Processing Outputs

**Date:** 2026-12-24  
**Branch:** `feat/v9-generalizing-v13`  
**Scope:** Presto data builders (`data/`, `scripts/build_wave11_dia_dda_intensity.py`), processing architecture & panel outputs (`models/presto_v8.py`), and training/eval supervision (`training/train_v6.py`, `training/train_v8.py`, `training/v6_release_gates.py`).

## 1. Motivation & Root Causes Found

1. **Silent drop of 100% of Peters 2003 continuous TAP `IC50` rows (`data/build_wave10_holistic_hitlist.py:537-611`):**
   - `deeptap_2023_tap_classification` (`868` binary rows) is a superset of `peters_2003_tap_affinity` (`613` continuous `tap_ic50` rows). Adding DeepTAP peptides to `seen_tap` first skipped every single Peters 2003 row (`0/523` emitted).
   - DeepTAP rows also used fragile `endpoint="proteasome_observation"` + `enzyme="none"` instead of explicit `endpoint="tap_transport"` / `enzyme="tap"`.
2. **Missing species, APC machinery, and assay metadata on Wave 10 processing/yeast assays:**
   - Hitlist `processing_assays.parquet` already provides `processing_species`, `organism_name`, `source_organism`, `mhc_species`, `b2m_species`, `active_machinery`, `absent_machinery`, `processing_pathway`, `extraction_method`, `prep_protocol`, `assay_method`, `temperature_c`, `ph`, and `incubation_time_min` — yet `build_wave10_holistic_hitlist.py` left `species={}`, `components={}`, `processing_pathways={}`, `preparation={}`, and `assay_method=None`, and labeled purified in vitro digests as `delivery="endogenous"`.
   - `_map_cleavage_enzyme` lumped MEROPS `LGMN`, `CTSB`, `CTSD`, `CTSE`, `CTSG`, `CTSK` into `cathepsin_l` instead of their true enzyme names.
3. **Silent drop of `802,652` continuous MHC-I/II yeast-display rows (`data/build_wave10_holistic_hitlist.py:213-220`):**
   - The `#221` deletion guard checked `pert_mode not in ("", "none", "nan")`, which inadvertently rejected `"allotype_variant"` (`holec_2025`, `huisman_2022/2023`, `rappazzo dr402`), `"absent_vs_present"` (`rappazzo ±HLA-DM`), and `"other"` (`multimer_valency`). Only sequence-altering MHC mutations/deletions (`loss_of_function`, `deletion`, `point_mutation`, `mutagenesis`, `truncation`) without an explicit variant descriptor in `mhc_allele_set` (such as `mylu_b67_01_dmqqpw`) should be guarded.
4. **Canonical MHC resolution drops (`~50k+` Wave 11 quantitative MS rows + `motz_2022_pig_sla_class1`):**
   - `resolve_mhc` failed on 1-field allele groups (`SLA-1*07..SLA-3*05`, `HLA-A*01`, `HLA-B*07`, etc.), monomorphic `"HLA-E"`, and mouse shorthand `"H2-AA*b/AB*b"`.
   - `build_wave11_dia_dda_intensity.py` did not apply verified cell-line fallbacks (e.g., `SK-MEL-5` on `stopfer_2021_surequant_isomhc`) when `mhc_allele_set` was blank.
5. **Processing output contract gaps vs Pepsickle, ERAMer, DeepTAP, and MHCflurry:**
   - Presto only emitted one whole-peptide `processing["cleavage"]` logit for the row's single queried enzyme, without separate **N-terminal** vs **C-terminal** cleavage boundaries, quantitative **`tap_ic50`**, side-by-side **`proteasome_20s`** / **`immunoproteasome_20s`** / **`erap1_trimming`** / **`erap2_trimming`**, or a strictly MHC-free & MS-free composite **`endogenous_processing_score`**.

## 2. Implementation Plan

### A. Schema, Sequence Catalog, & Canonical MHC Resolution
- `data/modular.py`: Add `"tap_transport"` (binary) and `"tap_ic50"` (`nM`, `log10=True`) to `ENDPOINTS`.
- `data/ectodomain.py`: Add auditable canonical fallback inside `resolve_mhc` for `"HLA-E"` -> `"HLA-E*01:01"`, `"H2-AA*<h>/AB*<h>"` -> `"H2-IA<h>"`, `"H2-EA*<h>/EB*<h>"` -> `"H2-IE<h>"`, and clean 1-field alleles (`^[A-Za-z0-9-]+[*]\d{1,3}$`) -> `":01"` (recording provenance).
- `data/biology_sequences.py`: Add `cathepsin_d`/`ctsd`, `cathepsin_e`/`ctse`, `cathepsin_g`/`ctsg`, `ctsb`, `ctsk`, `lgmn` aliases to `_ENZYME_TO_GENES`.
- `data/build_wave9_q1_and_species.py`: Preserve exact MEROPS protease identity in `_map_cleavage_enzyme`.

### B. Data Builders (`data/build_wave10_holistic_hitlist.py`, `data/quantitative_processing_ingestion.py`, `scripts/build_wave11_dia_dda_intensity.py`)
- Add `_build_processing_context_and_method(...)` in `data/build_wave10_holistic_hitlist.py` mapping Hitlist's `processing_species`/`organism_name`, `source_organism`, `active_machinery`, `absent_machinery`, `processing_pathway`, `extraction_method`, `prep_protocol`, `assay_method`, `temperature_c`, `ph`, `incubation_time_min` into `Context(species=..., components=..., processing_pathways=..., preparation=..., delivery=...)` and `AssayMethod(...)`.
- Preserve BOTH `peters_2003_tap_affinity` (`endpoint="tap_ic50"`, `unit="nM"`, `enzyme="tap"`) and `deeptap_2023_tap_classification` (`endpoint="tap_transport"`, `unit="binary"`, `enzyme="tap"`).
- Record exact `provenance["cut_boundary"]` (`"both"`, `"n_term"`, `"c_term"`) on proteasome, ERAP1, and MEROPS cleavage rows.
- Restrict the `#221` unresolved-construct guard in `build_wave10_yeast_continuous` strictly to sequence-altering MHC mutation/deletion modes, recovering `802,652` continuous Class I/II binding & `±HLA-DM` rows (with explicit `HLA-DM` component/pathway & species/assay context!).
- Update `data/quantitative_processing_ingestion.py` (`_canonicalize_allele_for_groove`, `_infer_species`, `resolve_mhc_tuple` fallback) to recover `motz_2022_pig_sla_class1` with true `Sus scrofa` species.
- Update `scripts/build_wave11_dia_dda_intensity.py` to use upgraded `resolve_mhc` and verified cell-line fallback (`SK-MEL-5`) without fabricating genotypes for MAPP or untyped donor cohorts.

### C. Model Outputs, Training Losses, & Checkpoint Backward Compatibility
- `models/presto_v8.py`:
  - Append `"processing_cleavage_n"`, `"processing_cleavage_c"`, `"tap_ic50"`, `"endogenous_processing_score"` to the END of `_CANONICAL_OUTPUT_TYPES` (preserving indices `0..29`) with `_CANONICAL_PRIOR_BIAS["tap_ic50"] = 3.0`.
  - Add checkpoint-safe `_load_from_state_dict` upgrade on `CanonicalOutputTypeEmbedder` and `PrestoV8` so older Wave C/D checkpoints (30 output types, no split boundary projections) load cleanly with zero shape errors.
  - Add `proc_n_boundary_proj` and `proc_c_boundary_proj` in `PrestoV8` extracting explicit N-term (`conv[:, w]`) and C-term (`conv[j_idx, c_pos]`) boundary latents (`z_proc_n_ctx`, `z_proc_c_ctx`), enzyme-conditioned into `q1_n_mu`/`q1_c_mu`.
  - Route `endpoint="tap_transport"` -> `("tap", "processing_transport")`, `endpoint="tap_ic50"` -> `("tap", "tap_ic50")`, keeping backward compatibility for legacy `proteasome_observation` + `enzyme="none"`.
  - Add composite strictly MHC-free, MS-free `endogenous_processing_score` (weighted combination of `proteasome_20s_c_term`, `tap_transport`, `erap1_trimming`, plus zero-init residual over `z_proc_ctx`).
  - Expose all new plain-English processing keys in `predict_panel()["processing"]` alongside existing `"cleavage"` and `"transport"`.
- `training/train_v6.py`, `training/train_v8.py`, `training/v6_release_gates.py`:
  - Add `"tap_transport"` to `_PROCESSING_EPS` and `"tap_ic50"` to `_TAP_QUANT_EPS`.
  - Supervise `tap_ic50` with heteroscedastic Tobit regression (`log10 nM`) + pairwise ranking inside the `"processing"` loss family.
  - Supervise `q1_n_mu` and `q1_c_mu` from `provenance["cut_boundary"]` (masking natural protein termini) on direct cleavage rows.
  - Extend `evaluate_q1_direct_cleavage` to report Spearman/Pearson/RMSE on `tap_ic50` rows and AUROC/AUPRC on binary cleavage/transport rows.

## 3. Verification Plan
1. Non-destructive dry-run of Wave 10 (`q1` + `yeast_continuous`) and Wave 11 / `motz_2022` resolution on local `/Users/iskander/.hitlist/training_corpus/v13/` into `/tmp/presto_builder_verify/` (zero writes to active `artifacts/2026-12-20_presto-v13-unified/` while Wave D runs).
2. Dedicated unit test suite `tests/test_processing_outputs_and_builders.py` covering every fix, metadata contract, boundary gradient flow, MHC-free & MS-free invariance, and legacy Wave C/D checkpoint loading.
3. Full `./lint.sh`-equivalent (`ruff format --check`, `ruff check`, `ty check --error-on-warning`) + targeted `pytest` across all V9 suites.
