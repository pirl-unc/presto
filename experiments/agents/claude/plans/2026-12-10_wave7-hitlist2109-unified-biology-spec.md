# Presto v5.1 (Wave 7) — Unified Hitlist 2.109.0 Ingestion, All-Parquet Pipeline & Biologically Factored T-Cell / Processing Graph

- **Date:** 2026-12-10
- **Base Branch:** `feat/v50-wave6-pr3-source-expr-loc` (`28f23445`, PR #195)
- **Compute Policy:** 100% Google Colab GPUs (zero Modal GPU runs); Modal Volume used only for cheap object storage of Parquet shards and checkpoints.
- **Sealed TEST Policy:** `test_accessed = False` strictly preserved; every newly ingested dataset is screened against `excluded_ms_and_protected_il_keys.txt.gz` (exact + 8-mer + Hamming-1 protection).

---

## 1. Streamlined Causal Biological Graph (Zero Sidecars)

Every measurement in `hitlist 2.109.0` maps directly to its exact biological stage, with distinct assay outputs and zero-initialized optional context heads so neutral WT predictions remain 100% invariant:

1. **Stage 1 — Pre-MHC Proteolytic Generation (`s_cleave`):**
   - `elution_shared.supply_core_only` + pathway gate `cytosolic_proteasome=1, tap=0, erap=0, plc=0`
   - Directly supervised by **MAPP** (`goldberg_2025_mapp`, `wolf_levy_2018_mapp`, `wolf_levy_2018_mapp_epoxomicin`, `wolf_levy_2018_mapp_cytokine_timecourse`) + **in-vitro cleavage** (`invitrospi_2023_proteasome`, `zittlau_2025_intact_degradomics`, `merops_2022_endolysosomal_proteases`).
2. **Stage 2 — Transport, Trimming & Source Abundance (`s_supply`):**
   - Directly supervised by **TAP** (`deeptap_2023_tap_classification`, `peters_2003_tap_affinity`), **ERAP1/2** (`chen_2020_b51_erap1_kd`, `temponeras_2022_erap2i`, `a375_2025_erap1_ko_inh`, `sanz_bravo_2018b_erap2_oe`, `tsao_2024_erap_hlae`, `maben_2021_erap1_kinetics`), **TEIPP** (`marijt_2018_teipp_panel`), and **HAP1 11-KO + matched bulk proteomics** (`shapiro_2025_hap1`).
3. **Stage 3 — Intrinsic pMHC Binding & Stability (`Aff`, `HL`):**
   - Isolated assay-typed evaluation across all 9 binding slices (`ic50`, `kd_via_ic50`, `kd_via_ec50`, `ec50` × `radioactivity`/`fluorescence`, exact + censored) and 4 stability slices (`fluorescence`/`radioactivity` × clean/suspect, Class I/II).
4. **Stage 4 — Chaperone Editing & Surface Presentation (`Pres`, `MS_Obs`):**
   - Directly supervised by **Tapasin / TAPBPR** (`kaur_2023_b44_tapasin`, `pxd054743_b44_tapasin_focusing`, `aflalo_2025_b44_tapbpr`, `altenburg_2026_mouse_tapbpr`, `mcshan_morozov_2021_tapbpr`, `bashirova_2020_tapasin_dependence`), **Class II HLA-DM/DO** (`olsson_2022_dodm_ratio`, `alvaro_benito_2018_hla_dm`, `welsh_2020_h2o_ko`, `bergseng_2015_dq`, `nanaware_2024_lymph_dc`, `hartman_2010_cell_free_class2`), **Targeted MS** (`stopfer_2021_surequant_isomhc`, `pollock_2021_tomahaq`, `wu_2019_lc_mrm`), and **hipMHC-TMT** (`stopfer_2020_hipmhc_tmt`).
5. **Stage 5 — Repertoire T-Cell Immunogenicity (`Recog`, `Multimer`, `Functional` — TCRs deferred):**
   - **Delivery-gated pMHC supply:** `preformed_pmhc` (multimer) & `exogenous_peptide` (T2 / synthetic peptide pulse) gate endogenous APC processing to `0` (binding + stability only); `endogenous_antigen` (whole protein / virus / mRNA / tumor) uses full APC presentation.
   - **Clean intrinsic `Recog`:** Track-free, exposure-free TCR-facing bulge + MHC helix + thymic self-tolerance.
   - **Biological context & readout layer:** Factorized `(family, response, method)` + optional `in_vivo_exposure` (`infection`, `vaccination`, `cancer`, `autoimmunity`, `healthy_naive`, `unknown`), `culture_protocol` (`direct_ex_vivo`, `in_vitro_restimulated`, `in_vitro_primed`, `clone_or_hybridoma`, `unknown`), and `apc_context` (`moDC`, `pbmc`, `b_lcl`, `t2_tap_def`, `tumor_target`, `none_multimer`, `unknown`), exposing distinct `tcell_multimer_binding` vs. `tcell_functional_response` outputs.

---

## 2. Stacked Wave 7 PR Plan

- **Wave 7 PR 1 (`feat/v51-wave7-pr1-hitlist2109-quant-proc`):**
  - Upgrade `data/quantitative_processing_ingestion.py` with a **generic, metadata-driven `hitlist 2.109.0` adapter** ingesting ALL 23 `quantitative_ms.parquet` datasets (`quantitative_apc_contrasts_v2.parquet`: paired perturbation contrasts, MAPP proteasome contrasts, Class II HLA-DM/DO titration contrasts, Tapasin/TAPBPR contrasts, Targeted MS abundance ranks) + ALL 10 `processing_assays.parquet` datasets (`mechanistic_processing_v1.parquet`: Morozov TAPBPR, TAP affinity/classification, ERAP1 kinetics, proteasome & endolysosomal cleavage, TEIPP panel, tapasin dependence).
  - Strict embargo screening against `excluded_ms_and_protected_il_keys.txt.gz` (`test_accessed = False`).
  - Wire MAPP / mechanistic supervision cleanly into `training/apc_contrasts.py` & `training/modular.py` with lossless warm-start and full unit tests.
- **Wave 7 PR 2 (`feat/v51-wave7-pr2-parquet-val-isolated-eval`):**
  - Convert all legacy held-out validation `.jsonl` fixtures (`affinity`, `half_life`, `tcell`, `apc`, `expanded`, `broad`) to ZSTD `.parquet` with exact row-count + SHA256 parity (retiring `.jsonl` in runtime loaders while keeping backward-compatible fallback).
  - Add the complete **isolated per-assay-type eval matrix** (all 9 binding slices, 4 stability slices, 7 T-cell assay families) to `evaluate_model()` and `live_dashboard.py`.
- **Wave 7 PR 3 (`feat/v51-wave7-pr3-tcell-bio-context`):**
  - Extend `Context` (`data/modular.py`) with optional missing-safe `in_vivo_exposure`, `culture_protocol`, and `apc_context` + populate `delivery` (`exogenous_peptide`, `preformed_pmhc`, `endogenous_antigen`) from `hitlist 2.109.0` `tcell_training` columns (`antigen_format`, `effector_culture_condition`, `in_vitro_process_type`, `apc_name`, `disease`).
  - Wire delivery-gated pMHC supply + exposure/culture/APC observation conditioning + distinct `tcell_multimer_binding` vs. `tcell_functional_response` outputs in `models/tcell_assay.py` and `models/presto.py` (exact lossless warm-start, exact scalar == vectorized parity, unit tests).
