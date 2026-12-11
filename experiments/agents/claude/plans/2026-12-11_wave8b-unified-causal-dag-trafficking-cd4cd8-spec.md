# Wave 8B Spec: Unified Single-Pass Causal DAG, Learned MHC Subcellular Trafficking, and Simultaneous CD4+/CD8+ Multi-Assay T-Cell Outputs

**Date:** 2026-12-11
**Status:** Design Spec (to implement cleanly after Wave 8A Colab L4 evaluation)
**Builds on:** PR #199 (Wave 7B MS bias & biological priors) + PR #200 (Wave 8A `GrooveGeometryModule`)

---

## 1. Motivation & Core Architectural Thesis

Presto models a single biological causal graph from molecular sequences and cellular state to latent biophysical quantities, and from those latents plus measurement apparatus descriptors to observed assay readouts. Today, `Presto.forward()` still branches per `Observation.endpoint`, duplicating presentation/binding/stability paths across `_pmhc`, `_staged_elution`, `_precompute_staged_elution_batch`, and `_tcell_response`, and relying on hard `if mhc_class == "I" else "II"` routing for antigen-processing machinery and T-cell lineage.

Wave 8B completes the transition to the original unified causal DAG design:

```text
Inputs (All Causal Factors):
  Sequences:   peptide, mhc[(groove1, groove2)], source_n/c (+ termini), optional tcr_a/b
  Cell State:  cell_type, APM components (discrete KO + continuous TPM), cytokines,
               interventions, composable processing_pathways, delivery,
               source_expression, source_localization, species
  T-Cell Ctx:  in_vivo_exposure, culture_protocol, apc_context
  Apparatus:   assay_method (prep/mech/detector), ms_assay (7 LC-MS axes), tcell_track

                           │
                           ▼
Stage 0 — Sequence-Only Trunk & Identity Auxiliaries
  • Independent SequenceEncoder(peptide, groove1, groove2, flanks, optional TCR)
  • Identity heads: mhc_class, mhc_species, mhc_pairing, peptide_source

                           │
                           ▼
Stage 1 — Shared Intrinsic pMHC Biophysics Block (UNIFIED across MHC-I & MHC-II)
  [Strict boundary: NO flanks, NO APC state, NO cytokines, NO MS/T-cell context]
  • GrooveGeometryModule(g1, g2) -> (open_n, open_c, pref_core_len, bulge_stiffness, reg_beta_scale)
  • Unified register scoring + openness-gated PFRs + steric clash / bulge ΔG
  • PMHCBiophysicsCore -> (log10_koff, log10_kon -> log10_kd, log10_half_life, tm, td50)
  • Shared AssayMeasurementLayer -> ALL (endpoint × prep × mechanism × detector) binding tracks

                           │
                           ▼
Stage 2 — Learned MHC Trafficking & Loading Compartment + Cellular Presentation
  • MHCTraffickingModule(g1, g2, apc_state, cell_type, delivery) ->
      continuous compartment / machinery weights:
        w_er_plc         (ER / proteasome / TAP / ERAP / tapasin PLC)
        w_tapbpr         (post-ER / Golgi / surface TAPBPR kinetic editing)
        w_endosomal_miic (MIIC / late endosome / CD74 / cathepsins / HLA-DM / HLA-DO;
                          also supports professional-APC cross-presentation for Class I!)
        w_tap_indep      (ER-lumen signal peptide / TEIPP / non-TAP route)
  • Compartment-gated SharedProcessingModule -> processing_score
  • Combined with Stage 1 (binding + stability) + MHC abundance ->
      elution_presentation ("Pres", MS-free biological presentation)

                           │
         ┌─────────────────┴───────────────────┐
         ▼                                     ▼
Stage 3A — Assay-Disentangled MS       Stage 3B — Simultaneous CD8+ & CD4+ T-Cell Panels
  • ms_response(p, ms_assay)             • Learned coreceptor_compat(g1, g2) -> (compat_cd8, compat_cd4)
    (anchored on 4-protease bulk MS)     • TCR-facing bulge recognition + thymic foreignness
  • ms_observation = Pres + ms_response  • Assay-family-specific causal wiring for BOTH CD8+ and CD4+:
                                           - pmhc_multimer:
                                               f(Stage 1 Kd & t_1/2, recognition, compat_lineage)
                                               [bypasses endogenous APC processing!]
                                           - soluble_factor_release / cytotoxicity / activation:
                                               f(Stage 2 Pres [delivery/APC-gated], recognition,
                                                 compat_lineage, in_vivo_exposure, culture_protocol)
                                           + per-track intercept + conditional ordinal intensity
```

---

## 2. Detailed Component Specifications

### 2.1 Simultaneous Full-DAG Inference (`Presto.predict_all(...)`)
- Single clean API taking `(peptide, mhc, context=Context(), ...)` (or batched `Sequence[Observation]`):
  - Runs Stage 0 $\to$ Stage 1 $\to$ Stage 2 $\to$ Stage 3A & 3B in **one shared pass**.
  - Returns a structured `FullPrediction` containing:
    - `biophysics`: `{log10_kd, log10_koff, log10_kon, log10_half_life, tm, td50}`
    - `binding_tracks`: all `(endpoint, prep, mech, detector)` values (shared block for MHC-I and MHC-II)
    - `groove_geometry`: `{open_n, open_c, pref_core_len, bulge_stiffness, reg_beta_scale, register_weights}`
    - `trafficking`: `{w_er_plc, w_tapbpr, w_endosomal_miic, w_tap_indep}`
    - `processing`: `{cleavage, transport, trimming, chaperone_edit, total_processing}`
    - `presentation`: `{elution_presentation (Pres), ms_response, ms_observation (MS_Obs)}`
    - `tcell`: `{"CD8": {track_key: (logit, intensity_logits), ...}, "CD4": {track_key: (logit, intensity_logits), ...}}` plus `coreceptor_compatibility`
    - `identity`: `{mhc_class, mhc_species, mhc_pairing, peptide_source}`
- **Training compatibility:** During `train()`, the exact same unified DAG runs, skipping ONLY leaf autograd heads whose loss weight is `0` for a given row (e.g., skipping 36 CD4/CD8 T-cell track readouts on 840 synthetic elution decoys) while guaranteeing **100% identical** Stage 1 & Stage 2 math across all endpoints.

### 2.2 `MHCTraffickingModule`: Where an MHC Lives & How It Gets Loaded
- Predicts 4 bounded compartment weights in `[0, 1]` from `(enc_g1, enc_g2)` + APC cell-type/pathway context:
  1. `w_er_plc`: gates `PSMB5/8/9/10`, `TAP1/2`, `ERAP1/2`, `TAPBP`, `CALR`, `CANX`, `PDIA3`, `GANAB`, `B2M`, `NLRC5`. Captures continuous allele-to-allele tapasin dependence (e.g., `HLA-B*44:02` high vs. `HLA-B*27:05` low) instead of a binary Class I flag.
  2. `w_tapbpr`: gates TAPBPR kinetic proofreading (high on TAPBPR-interactive allotypes like `HLA-A*68:02`/`A*02:01`, or explicitly activated via `processing_pathways["tapbpr"]`).
  3. `w_endosomal_miic`: gates `CIITA`, `CD74`, `CTSS/L/B`, `LGMN`, `IFI30`, `HLA_DM`, `HLA_DO`. High for MHC-II heterodimers, and conditioned on APC `cell_type` so professional cross-presenting APCs (`modc`, `cDC1`) can learn nonzero endosomal/vacuolar cross-presentation for Class I!
  4. `w_tap_indep`: gates ER-lumen signal-peptide / TEIPP presentation (boosted when `source_localization == "er_lumen_signal"` and resilient under `TAP1/2 == lost`).
- **Causal invariance preserved:** When a compartment weight approaches `0` (e.g., `w_er_plc -> 0` for Class II, `w_endosomal_miic -> 0` for non-cross-presenting Class I), knockouts in the irrelevant compartment automatically produce `0` effect, recovering our verified `II_B2M = 0.000` and `I_CIITA = 0.000` invariants continuously!

### 2.3 Simultaneous CD4+ and CD8+ T-Cell Outputs with Assay-Specific Causal Logic
- Every `(peptide, mhc, context)` produces BOTH `CD8` and `CD4` predictions across all T-cell assay families:
  - **Coreceptor compatibility head:** `compat_logits = coreceptor_head(enc_g1, enc_g2)` (`2`-dim: `[CD8, CD4]`), supervised by observed T-cell lineage labels plus MHC-class compatibility priors, adding an explicit physical compatibility term to each lineage's outputs (so Class I naturally suppresses `CD4` and Class II naturally suppresses `CD8`, without hardcoding cross-reactive exceptions to $-\infty$).
  - **Assay-family-specific causal wiring:**
    - `pmhc_multimer`: reads `binding_supply` ($K_d$) + `stability_supply` ($t_{1/2}$) + `tcr_recognition` + `compat[lineage]` — **explicitly zero weight on endogenous APC processing** (multimers are preformed in vitro!).
    - `soluble_factor_release`, `cytotoxicity`, `activation_or_proliferation`: read full `elution_presentation` (`Pres`, which already respects `delivery="peptide"` vs. `"endogenous"` and `apc_context="t2_tap_deficient"`!) + `tcr_recognition` + `compat[lineage]` + `bio_context(in_vivo_exposure, culture_protocol, apc_context)`.

---

## 3. Data Readiness & Corpus Backfill Prerequisites

*(Populated directly from exact `6.68M`-row corpus coverage audit — see `scratch/corpus_input_coverage.json`.)*
Before launching Wave 8B, backfill the highest-leverage sparse metadata fields that ALREADY exist in raw Hitlist tables:
1. `tcell_cls1` / `tcell_cls2` flanks (`0% -> ~39%` directly mappable in `peptide_mappings.parquet`), `delivery`, `in_vivo_exposure`, `culture_protocol`, and `apc_context`.
2. `source_expression` & `source_localization` from matched proteomics / UniProt subcellular annotations (especially for Shapiro HAP1 bulk proteomics + TEIPP TAP-KO).
3. `ms_assay` protocol tags (`alkylation_state`, `fragmentation_mode`, `labeling_chemistry`, `acquisition_mode`) from Hitlist 2.109 metadata.

---

## 4. Verification Plan
1. Strict full-DAG consistency test: `model.predict_all(obs)` values match `model.forward([obs_ep])` to `< 1e-5` for every endpoint (`ic50`, `half_life`, `elution_observation`, `tcell_response` CD8 & CD4).
2. Strict causal isolation test: perturbing `source_n/c`, `APC` KOs, `cytokines`, `ms_assay`, or `in_vivo_exposure` causes **exact `0.000000`** change to Stage 1 (`biophysics`, `binding_tracks`, `groove_geometry`).
3. Multimer causal bypass test: perturbing `TAP1 KO` or `source_n/c` causes **exact `0.000000`** change to `tcell["CD8"]["pmhc_multimer"]`, while strongly shifting endogenous `tcell["CD8"]["soluble_factor_release"]`.
4. Controlled Colab L4 ablation (`W8B1_full_dag_trafficking_cd4cd8`) anchored against the Wave 8A winner.
