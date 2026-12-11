# Holistic Pan-MHC-Class, Pan-Species Strategy for Presto + Hitlist 2.116.0

**Core Principle:** **Fewer, universally supported inputs → one identifiable, species-agnostic causal latent DAG (Q0–Q5) → rich simultaneous outputs.** Every dataset in `hitlist 2.116.0` is assigned to the exact causal node whose identifiability degeneracy it breaks, and no mammalian enum, Class I/II hard split, or per-class length bracket is baked into the physics.

---

## 1. Simplified Inputs → Simultaneous Outputs Contract

### Minimal Supported Inputs (4 Clean Blocks)
| Block | Fields | Scope & Fallback |
|---|---|---|
| **1. Molecular** | `peptide` (`L ≥ 5`), `mhc = [(groove1, groove2, stalk1, stalk2)]` | Always present (`resolve_mhc(...)` turns allele strings into 4-domain AA sequences across all jawed vertebrates via `mhcseqs`: `(α1, α2, α3, β2m)` for I, `(α1, β1, α2, β2)` for II). |
| **2. Source & Flanks** | `source_n`, `source_c`, `n_terminus`, `c_terminus` + proteome-backed static features (`source_expression`, residue-level `local_topology_localization`, AlphaFold `pLDDT`/`IDR`) | `82.5%` flanks today; backfill T-cell flanks & static proteome features offline to `>80%` across mapped species (human, mouse, dog, chicken, etc.) — drop any feature that stays sparse. |
| **3. Cell / Pathway State** | `cell_type`, `APM components` (KO + TPM), `cytokines`, `interventions`, `processing_pathways` (5 composable gates) | Defaults cleanly to an intact reference cell (`asinh(0) = 0`); supports partial-machinery & cell-free experiments (e.g. Morozov TAPBPR loading, T2 cells, CRISPR KOs). |
| **4. Apparatus (Stage 4 Only)** | `ms_assay` (7 LC-MS axes), `enzyme` (for digests) | Strictly isolated to observation/digest heads; zero leakage into Q0–Q3. |

### Eliminated Inputs → Simultaneous Outputs
* **Deleted (0% data support or sequence-redundant):** `mhc.class_override`, `mhc.grooves_on_same_chain`, `ordinal_values`, `auxiliary_values`, `candidate_junctions`, empty numeric dicts, and runtime `row.provenance` parsing inside `Presto.forward()`.
* **Converted from sparse input → simultaneous outputs (`Presto.predict_all`):**
  * **Binding assays (`assay_method`)** → One shared MHC-I/II Stage-0 biophysics block emitting `(K_d, k_off, k_on, t_1/2, T_m)` + ALL `(endpoint × prep × mech × detector)` tracks simultaneously.
  * **Coreceptor / effector (`CD8`, `CD4`, `coreceptor_independent`, optional `NKG2A`, `KIR`, `LILRB1`, or any vertebrate receptor)** → Sequence-conditioned `ReceptorDockingModule(mhc_4domain, receptor_seq)` queried ONLY over receptors the host genome actually encodes (e.g., omit `CD4` for Atlantic cod; restrict `CD94/NKG2A` to eutherians!).
  * **T-cell assay & delivery (`tcell_track`, `delivery`, `in_vivo_exposure`, `culture_protocol`)** → Simultaneous counterfactual outputs where `pmhc_multimer` strictly bypasses APC processing (`Q0 + TCR_recog + docking`) while endogenous functional tracks read `Q3 (N_surface) + TCR_recog + docking + regime`.

---

## 2. Identifiability Map: Every `hitlist 2.116.0` Modality → Exact Causal Latent

Eluted-ligand MS alone conflates binding, cleavage, trafficking, protein abundance, and LC-MS detectability. Integrating all `hitlist 2.116.0` modalities breaks every degeneracy cleanly:

| Causal Node | Physical Quantity | `hitlist 2.116.0` Datasets Supervising This Node | Status |
|---|---|---|---|
| **Q0: Intrinsic pMHC Biophysics** | `groove_geometry` (`open_n`, `open_c`, `pref_core_len`, asymmetric `stretch_stiffness` vs. `bulge_stiffness`, `_GAP_ID` Mode A/B/C short cores) + `(k_off, k_on → K_d, t_1/2, T_m)` | `mhc_binding` (IC50, Kd, EC50, qual across radio/fluor/direct/comp) + `netmhcstabpan` / `half_life` / `k_off` / `k_on` / `T_m` across **all species** (HLA, H-2, Mamu, Patr, BoLA, SLA, DLA, chicken BF2) | **Built (W8A/W8B)**; expand non-human 4-domain stalks |
| **Q1: Peptide Generation & Availability Flux (`log J_avail`)** | Precursor-aware cleavage vs. **destructive internal cleavage**, cytosolic survival, TAP transport of N-extended precursors, ERAP1/2 trimming, signal-peptide/endosomal/autophagy generation | **`soh2024_digestion`** (purified 20S/immuno-proteasome time-courses), **`intact_degradomics` (`PXD058121`)**, **`MAPP`** (`goldberg_2025`, `wolf_levy_2018` ± epoxomicin/cytokines, `mapp_pbmc`), **`native_peptidomics` / `nanaware_2024_lymph_dc`**, plus Shapiro/Chen/Sanz-Bravo/Temponeras/A375/Tsao ERAP & TAP perturbations | ERAP/TAP KOs live; **Wave 9A: wire `soh2024_digestion`, `MAPP`, `intact_degradomics`, `native_peptidomics`** |
| **Q2: Trafficking, Loading & Chaperone Editing (`log J_load`)** | Continuous 5-route `MHCTraffickingModule` (`er_plc`, `tap_independent_er`, `non_er_tapbpr`, `endosomal_miic`, `autophagy_ii`) + kinetic proofreading (`0.5 aff + 0.5 stab`) | Shapiro HAP1 PLC KOs (`B2M, TAPBP, CALR, CANX, PDIA3, GANAB, SPPL3, IRF2`), Tapasin (`kaur_2023`, `pxd054743`), TAPBPR (`aflalo_2025`, `altenburg_2026`, Morozov), HLA-DM/DO (`bergseng_2015`, `olsson_2022`, `alvaro_benito_2018`, `welsh_2020`) | Perturbations live; `MHCTraffickingModule` built in PR #201; **Wave 9B: replace binary `apc_mask_i/ii` in live training** |
| **Q3: Steady-State Surface Abundance (`log N_surface`)** | `log N_surface = log J_load + log tau_residence(k_off, cell_state)` + source expression & accessibility | **Calibrated Quant MS (`ms-calibration-evidence`)**: `stopfer_2020_hipmhc_tmt` (fmol), `stopfer_2021_surequant`, `pollock_2021_tomahaq`, `wu_2019_lc_mrm` (copies/cell), `tsao_2024_erap_hlae`; DepMap/GTEx/Shapiro matched expression; multi-species `mhc_positive_ms` + **`canine_ligands`** (DLA) + **`species_evidence`** with ONE unified `5..42` OTF background | Quant contrasts live; unified `5..42` OTF built in PR #201; **Wave 9A: absolute `copies/cell` & `canine_ligands` + proteome-wide expr/loc/pLDDT backfill** |
| **Q4: MS Recovery & Detectability (`P(Y=1 \| N, ms_assay)`)** | `k_off`-aware IP wash recovery `R` + LC-MS/MS peptide detectability `D(p, ms_assay)` + calibrated PU observation likelihood | **`proteometools_ms1` (`PXD021013` synthetic non-tryptic pools — zero MHC/processing confound!)**, 4-protease human **`bulk_ms_peptide`** + **`canine_bulk`**, `mhc_other` negative MS (23,537 rows) | 4-protease bulk live; **Wave 9A: ingest `proteometools_ms1` (`PXD021013`) & `canine_bulk`** |
| **Q5: Effector Docking & Multi-Assay T-Cell Panels** | Sequence-conditioned `ReceptorDockingModule(mhc_4d, receptor_seq)` + coreceptor-independent surface recognition + assay-causal T-cell panels (`pmhc_multimer` strictly APC-free) | Offline-curated `tcell_functional_peptide` & `tcell_multimer_peptide` + multi-species MHC-I/II `CD8`/`CD4` + future chimeric stalk / non-classical HLA-E/NKG2A (`hitlist#1128`) | `ReceptorDockingModule`, `predict_all`, offline curation built in PR #201; **Wave 9B: supervise docking live in training** |

---

## 3. Staged Execution Roadmap (Colab L4, Zero Modal GPU Spend)

1. **Wave 8A (Live on Colab L4 — closing out at step 1,500):** Confirms `GrooveGeometryModule` (`W8A1_topo` vs. `W8A2_seqonly` — at step 500, pure seq-only is already ahead on IC50 I/II & Clean HL74!).
2. **Wave 8B (PR [#201](https://github.com/pirl-unc/presto/pull/201) ready — launches immediately after W8A):** Validates `GrooveGeometry v2` (asymmetric stretch/bulge + `_GAP_ID` Mode A/B/C short cores + sliding 8/9-mer cores) + **single unified `5..42` class-agnostic OTF decoy distribution** (`W8B1` vs. `W8B2`).
3. **Wave 9A (Hitlist 2.116.0 Full Modality Integration + Offline Corpus Rebuild):**
   - Ingest `proteometools_ms1` (`PXD021013`) into Q4 MS detectability (cleanest non-tryptic MS calibration in existence).
   - Ingest `soh2024_digestion`, `MAPP` (`goldberg_2025`, `wolf_levy_2018`), `intact_degradomics`, and `nanaware_2024_lymph_dc` into Q1 (`J_avail` + destructive internal cleavage).
   - Ingest `canine_ligands` + `canine_bulk` + full non-human MHC with 4-domain `(g1, g2, s1, s2)` stalks from `mhcseqs`.
   - Run offline T-cell curation (`data/curate_tcell_context.py`) + proteome-wide static feature backfill (`expression`, `localization`, `pLDDT/IDR`), then delete runtime `provenance` parsing from `Presto.forward()`.
4. **Wave 9B (End-to-End Unified Causal Training & Single-Pass `forward()` Collapse):**
   - Route `SharedProcessingModule` through `MHCTraffickingModule`'s continuous 5-route simplex (removing the last binary `apc_mask_i`/`apc_mask_ii` split).
   - Supervise `ReceptorDockingModule` live on curated `CD8`/`CD4`/multi-species T-cell rows (host-appropriate receptor sequences only).
   - Collapse duplicated endpoint branches in `models/presto.py` into one unified DAG forward pass (training gates leaf heads with zero loss; eval emits Q0–Q5 simultaneously).
   - Add held-out **source-protein, protein-family, species/allele, cell-line, and lab** evaluation splits alongside our strict zero-overlap embargo.
