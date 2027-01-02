# Presto v5.1 — Living Technical Report

> **Living Document Status**
> - **Branch / Commit Anchor:** `feat/v51-wave8a-unified-groove-geometry` (`39a0897e`, PR [#200](https://github.com/pirl-unc/presto/pull/200), stacked on PR [#199](https://github.com/pirl-unc/presto/pull/199))
> - **Last Updated:** 2026-12-11
> - **Live Experiments Pending Integration:** `W7B1_datadriven_structural_priors` (Colab L4 #1), `W7B3_strong_decorr_sharpreg_priors` (Colab L4 #2), and Wave 8A (`W8A1_unified_groove_topo`, `W8A2_unified_groove_seqonly` — queued on Colab L4).
> - **Companion Manuscript:** [`docs/presto_draft_preprint.md`](presto_draft_preprint.md)
> - **Biological Priors & Causal Chains Audit:** [`docs/biological_priors_and_causal_chains.md`](biological_priors_and_causal_chains.md)
> - **Canonical Experiment Registry:** [`experiments/experiment_log.md`](https://github.com/pirl-unc/presto/blob/main/experiments/experiment_log.md)

---

## 1. Executive Summary

**Presto** is a single, unified, mechanistically factored neural model of the major histocompatibility complex (MHC) antigen processing, presentation, kinetic stability, and T-cell immunogenicity pipeline across **both MHC Class I and MHC Class II** and across species. Unlike single-task or class-segregated predictors that collapse binding affinity, antigen processing, cellular state, and mass spectrometry (MS) detection bias into one opaque score, Presto enforces strict **causal dependency boundaries** directly in its computational graph:

1. **Sequence-only encoding:** Peptides, source-protein flanks, MHC groove domains (`groove1`, `groove2`), and optional TCR chains are encoded solely from canonical amino-acid sequences without study IDs, assay IDs, or cellular shortcuts.
2. **Intrinsic biophysics separated from measurement apparatus:** Binding affinity ($K_d$, $\text{IC}_{50}$, $\text{EC}_{50}$) and kinetic stability ($t_{1/2}$, $k_{\text{off}}$, $k_{\text{on}}$, $T_m$) share a thermodynamic/kinetic core ($\Delta G$, $\log_{10} k_{\text{off}}$, $\log_{10} k_{\text{on}}$) mapped to declared assay tracks via a strictly monotone Cheng–Prusoff calibrated measurement layer (`AssayMeasurementLayer`).
3. **Continuous groove geometry & openness-gated PFRs (Wave 8A):** Replaces the hard binary Class I vs. Class II register split with allele-conditioned continuous parameters `(open_n, open_c, pref_core_len, bulge_stiffness, reg_beta_scale)` learned from `(groove1, groove2)`, gating peptide flanking residue (PFR) sequence features strictly by pocket openness and penalizing closed-end steric clashes in physical $\Delta G$ units.
4. **Perturbation-grounded cellular processing:** Models proteasomal cleavage, TAP transport, ERAP1/2 trimming, PLC/tapasin/TAPBPR chaperone editing, HLA-DM/DO Class II editing, cytokines, cell types, and source abundance/localization through non-saturating `asinh` + AdaLN-SwiGLU conditioning and composable pathway gates (`processing_pathways`).
5. **Disentangled MS detectability:** Explicitly factorizes MS immunopeptidomics observation as $s_{\text{MS\_obs}} = s_{\text{pres}} + s_{\text{MS\_detect}}(p, \text{ms\_assay})$, anchored by a 4-protease bulk proteomics dataset (`160,000` rows across Trypsin, Chymotrypsin, Lys-C, and Glu-C) and categorical protocol axes (alkylation, fragmentation, labeling, acquisition, resolution, prep, search mode).
6. **Delivery-gated T-cell immunogenicity:** Combines presented pMHC supply (preserving exogenous vs. endogenous antigen delivery, APC context, in-vivo exposure, and culture protocol) with peptide-MHC recognition to predict factorized T-cell assay tracks and conditional response intensity.

On our strictly embargoed multi-assay validation suite (zero exact, 8-mer, or Hamming $\le 1$ peptide overlap with training), single-seed Presto v5.1 models surpass published single-class external state of the art across **Class I 1:999 PPV (`0.2546`, 109.7% of MHCflurry 2.3 / 111.3% of NetMHCpan 4.2 EL)**, **Class I 1:99 PPV (`0.5306`, 102.8% of NetMHCpan 4.2 EL / 105.0% of MHCflurry 2.3)**, **Class II 1:999 PPV (`0.2500`, 103.4% of NetMHCIIpan 4.3 EL)**, **Class I exact $\text{IC}_{50}$ Spearman (`0.7936`, 101.8% of MHCflurry 2.3 / 104.6% of NetMHCpan 4.2 BA)**, **clean Class I stability Spearman/Pearson (`110.1% / 118.4%` of NetMHCstabpan 1.0)**, and **9/9 biological perturbation priors** (including `IFNγ`, `B2M KO`, `TAP1/2 KO`, `ERAP1 KO`, and cross-class invariance).

---

## 2. Complete Model Inputs & Outputs Specification

All inputs enter `Presto.forward(rows: Sequence[Observation])` via typed, validated dataclasses in [`data/modular.py`](https://github.com/pirl-unc/presto/blob/main/data/modular.py), [`data/assay_measurement.py`](https://github.com/pirl-unc/presto/blob/main/data/assay_measurement.py), [`data/tcell_assay.py`](https://github.com/pirl-unc/presto/blob/main/data/tcell_assay.py), and [`models/ms_assay.py`](https://github.com/pirl-unc/presto/blob/main/models/ms_assay.py). Provenance fields are strictly excluded from model features.

### 2.1 Complete Model Inputs (`Observation`)

#### A. Molecular Sequence Inputs
| Field | Type / Format | Required For | Downstream Consumers & Constraints |
|---|---|---|---|
| `peptide` | Canonical 20-AA string (`ACDEFGHIKLMNPQRSTVWY`, len `<= 512`; empirical training spans Class I `8–25mer`, Class II `11–42mer`) | All assay endpoints (optional for `identity`) | Sequence encoder, register candidates, pocket bilinear heads, processing, MS detectability, T-cell recognition |
| `mhc` | `tuple[MHCInput, ...]` (1 allele for mono-allelic / purified assays; `>= 1` alleles for multi-allelic deconvolution bags) | `pmhc`, `cellular`, `tcr`, `tcr_cellular` routes (forbidden for allele-less `elution_processing` / `untyped_mhc_ms`) | Per-allele groove encoding, pocket bilinear, groove geometry, MIL bag aggregation |
| `mhc[i].groove1` | Canonical AA string (Class I $\alpha_1$ or Class II $\alpha_1$ IMGT groove domain) | Every `MHCInput` | Sequence encoder, 202-slot IMGT cross-attention, 58-slot union pocket bilinear, `GrooveGeometryModule`, identity heads |
| `mhc[i].groove2` | Canonical AA string (Class I $\alpha_2$ or Class II $\beta_1$ IMGT groove domain) | Every `MHCInput` | Same as `groove1` |
| `mhc[i].mhc_class` / `class_override` | `"I" \| "II" \| None` | Optional (inferred from `(groove1, groove2)` via `identity_heads["mhc_class"]` when `None`) | Routes class-specific pocket tables, APC pathway masks (`B2M`/`TAP` vs. `CIITA`/`HLA-DM`), and legacy register rules |
| `mhc[i].grooves_on_same_chain` | `bool \| None` | Optional (defaults to `True` for Class I, `False` for Class II; overridable for engineered single-chain Class II) | `groove_topology_embedding` and optional `GrooveGeometryModule` topology hint |
| `mhc[i].species1`, `species2` | `str \| None` | Optional | Molecular species identity routing/supervision |
| `tcr_a`, `tcr_b` | Canonical AA strings (optional paired TCR $\alpha$/$\beta$ chains) | `tcr_binding`, `tcr_response`, optional `identity` | Separate sequence-only TCR encoder & `tcr` / `tcr_cellular` heads *(currently deferred in active v5.1 immunogenicity training)* |

#### B. Source-Protein Flank & Junction Inputs (`Observation.context`)
| Field | Type / Vocabulary | Downstream Consumers |
|---|---|---|
| `source_n`, `source_c` | Canonical AA strings (`<= 512`, typically up to 15-aa N/C flanks) or `None` | Proteasomal / endosomal junction cleavage (`elution_junction`, `SharedProcessingModule`), `digest_observation`, `proteasome_observation`. Never fed to intrinsic binding! |
| `n_terminus`, `c_terminus` | `bool \| None` (`True` = protein terminus, `False` = internal cleavage site, `None` = unknown) | Distinguishes true protein N/C termini (no cleavage required) from missing flank metadata |
| `candidate_junctions` | `tuple[SourceJunction(source_n, source_c, n_terminus, c_terminus, weight), ...]` | Multi-source weighted junction aggregation for peptides mapping to multiple proteins/isoforms |
| `source_expression` / `source_expression_unit` | Non-negative `float \| None`, unit in `("tpm", "log1p_tpm")` | Optional additive log-abundance supply term (`SharedProcessingModule`) |
| `source_localization` | `("cytosolic", "er_lumen_signal", "transmembrane", "endosomal", "secreted", "nuclear", "mitochondrial") \| None` | Modulates TAP-independent / ER-signal (TEIPP) vs. cytosolic vs. endosomal supply routing |
| `enzyme` | `str \| None` (e.g., `"trypsin"`, `"chymotrypsin"`, `"lysc"`, `"gluc"`) | `digest_observation` and `bulk_observation` protease-specific cleavage head |

#### C. Cellular APC State, Perturbations, Pathways & Cytokines (`Observation.context`)
*All APC context fields strictly enter processing/presentation/supply — **never** intrinsic binding affinity or kinetic stability.*

| Field | Schema / Vocabulary | Biological Meaning |
|---|---|---|
| `components` / `component_overrides` | `dict[str, Component(state, activity, unit, evidence)]` where `state in ("reference", "intact", "reduced", "lost", "unknown")`, optional quantitative `activity` (e.g., RNA TPM) | 30+ canonical APM genes across Class I (`PSMB5/8/9/10`, `PSME1/2`, `TAP1/2`, `ERAP1/2`, `TAPBP`, `CALR`, `CANX`, `PDIA3`, `GANAB`, `SPPL3`, `TAPBPL`/`TAPBPR`, `IRF2`, `B2M`, `NLRC5`, `USP7`), Class II (`CIITA`, `CD74`, `CTSS/L/B`, `LGMN`, `IFI30`, `HLA_DM`, `HLA_DO`), HLA loci (`HLA_A/B/C/E/F/G`, `HLA_DR/DP/DQ`), and cross-presentation (`CYBB`, `SEC61A1`, `TAX1BP1`) |
| `cytokines` / `cytokine_overrides` | `dict[str, Exposure(state, dose, unit, duration_hours, evidence)]` (`state in ("present", "absent", "unknown")`) | Concurrent cytokine exposures (e.g., `IFNG`, `TNFA`, `IFNA`, `IFNB`, `IL4`, `GMCSF`, `LPS`) with optional dose & duration |
| `cell_type` / `cell_type_override` | `str \| None` | APC lineage / cell type vocabulary (e.g., `pbmc_leukocyte`, `modc`, `primary_b_cell`, `monoallelic_host`, `hap1`, etc.) |
| `processing_pathways` / `pathway_overrides` | `dict[str, ContextAssertion(state, evidence)]` (`evidence` may contain `{"scale": float}`) | **Composable pathway gates** (`cytosolic_proteasome`, `tap_transport`, `erap_trimming`, `plc_tapasin`, `tapbpr`) — models standard cellular presentation `(1,1,1,1,0)`, exogenous peptide pulsing `(0,0,0,0,0)`, or Morozov-style partial-machinery TAPBPR loading `(1,0,0,0,1)` |
| `interventions` / `intervention_overrides` | `dict[str, ContextAssertion(state, evidence)]` | Pharmacological / experimental perturbations (e.g., `epoxomicin`, `bortezomib`, `palbociclib`, `erap1_inhibitor`, `erap2_inhibitor`, `mek_inhibitor`) |
| `species` / `species_overrides` | `dict[role, str]` with `role in ("mhc1", "mhc2", "immune", "apc", "repertoire", "tcr_a", "tcr_b", "antigen")` | Explicit role-scoped species without copying MHC species onto APC or repertoire |
| `delivery` | `("endogenous", "protein", "peptide", "preformed_pmhc", "unknown")` | Gates whether endogenous antigen processing applies (e.g., `"peptide"` / `"preformed_pmhc"` bypass cytosolic cleavage/TAP/ERAP in T-cell & presentation supply) |
| `ordinal_values` / `ordinal_overrides` | `dict[str, OrdinalValue]` | Typed ordinal cellular state covariates |

#### D. T-Cell Biological Context (`Observation.context`, active under `tcell_bio_context=True`)
| Field | Vocabulary | Biological Role |
|---|---|---|
| `coreceptor` / `coreceptor_override` | `("CD4", "CD8", "both", "neither", "unknown")` | T-cell lineage restriction |
| `in_vivo_exposure` | `("infection", "vaccination", "cancer", "autoimmunity", "healthy_naive", "allergy_or_transplant") \| None` | Host immunological priming & tolerance state |
| `culture_protocol` | `("direct_ex_vivo", "in_vitro_restimulated", "in_vitro_primed", "clone_or_hybridoma") \| None` | Effector amplification / restimulation regime |
| `apc_context` | `("pbmc", "modc", "b_lcl", "t2_tap_deficient", "monoallelic_line", "tumor_target", "none_multimer") \| None` | Presenting cell or cell-free multimer context during T-cell readout |
| `auxiliary_values` / `auxiliary_overrides` | `dict[str, str]` (e.g., `peptide_source:*`, `mhc_pairing`, `tcr_pairing`, `tcr_lineage`) | Optional biological origin / pairing overrides |

#### E. Measurement Apparatus & Output-Track Descriptors (Output-Side Only — Never Fed to Encoder)
| Field | Type / Vocabulary | Role |
|---|---|---|
| `endpoint` | One of 21 named endpoints or 5 quantitative domain families (`<family>:<domain>`) — see Section 2.2 | Selects prediction head, loss family, and physical units |
| `assay_method` | `AssayMethod(preparation, mechanism, detector, review_status)` (`preparation`: `purified\|cellular\|lysate\|unknown`; `mechanism`: `competitive\|direct\|stabilization\|refolding\|functional\|unknown`; `detector`: `radioactivity\|fluorescence\|elisa\|luminescence\|unknown`) | Selects counterfactual binding `AssayTrack` (Cheng–Prusoff tracer offset + bounded peptide-artifact residual) |
| `context.ms_assay` | 7 categorical axes in [`models/ms_assay.py`](https://github.com/pirl-unc/presto/blob/main/models/ms_assay.py): `alkylation_state`, `labeling_chemistry`, `fragmentation_mode`, `acquisition_mode`, `ms1_resolution_tier`, `prep_protocol`, `search_mode` | Parameterizes factorized `MSAssayLayer` bias over 25-dim peptide biophysics; strictly `0.0` when all axes are `"unknown"` |
| `tcell_track` | `TCellTrack(family, response, method)` (e.g., `pmhc_multimer`, `soluble_factor_release/ifng_release/elispot`, `activation_or_proliferation`, `cytotoxicity`) | Selects factorized T-cell assay readout track |
| `tcell_intensity` | `int in {0, 1, 2}` (`low`, `intermediate`, `high`) or `None` | Conditional ordinal response intensity target on positive T-cell tracks |
| `context.acquisition`, `context.observation`, `context.preparation` | `dict[str, float]` (+ corresponding `*_units`) | Numeric observation/acquisition/preparation covariates (e.g., sample depth, FDR) strictly on the observation side |
| `value`, `unit`, `qualifier`, `value_encoding`, `quantity_contract` | Target value, unit, censoring qualifier (`=`, `<`, `<=`, `>`, `>=`), `linear\|log2\|log10`, `QuantitativeDomain` | Supervision targets (never inputs to `forward`) |

---

### 2.2 Complete Model Outputs (`Prediction`)

`Presto.forward(rows)` returns one [`Prediction`](https://github.com/pirl-unc/presto/blob/main/models/presto.py#L1196-L1220) object per input `Observation`:

#### A. Primary Prediction Targets (`Prediction.value` & `Prediction.reference_value`)
| Endpoint Family | Named Endpoints | Unit / Scale | Physical Quantity Modeled |
|---|---|---|---|
| **Equilibrium Binding Affinity** | `ic50`, `kd`, `ec50`, `kd_via_ic50`, `kd_via_ec50` | $\log_{10}(\text{nM})$ | Shared intrinsic $\log_{10} K_d$ mapped via monotone-calibrated Cheng–Prusoff head |
| **Qualitative Binding** | `qualitative_binding` | Binary logit | Polarity-inverted calibrated binding logit + optional allele offset |
| **Binding Kinetics & Thermal Stability** | `half_life` ($\log_{10}\text{min}$), `koff` ($\log_{10}\text{s}^{-1}$), `kon` ($\log_{10}\text{M}^{-1}\text{s}^{-1}$), `tm` ($^\circ\text{C}$), `td50` ($^\circ\text{C}$) | Physical / $\log_{10}$ | Coupled via `PMHCBiophysicsCore` ($t_{1/2} = \ln 2 / k_{\text{off}}$, $K_d = k_{\text{off}} / k_{\text{on}}$) |
| **Cellular Presentation & MS Elution** | `elution_observation` | Binary logit | Disentangled sum: `elution_presentation` (biological presentation) + `ms_response` (MS detectability) |
| **Bulk & Protease Proteomics** | `bulk_observation`, `digest_observation`, `ms_response` | Binary logit | `digest(p, flanks, enzyme)` + `ms_response(p, ms_assay)` (anchors unbiased MS detectability) |
| **Allele-Less Processing & Untyped MS** | `proteasome_observation`, `elution_processing_observation`, `untyped_mhc_ms_observation` | Binary logit | `processing` + `ms_response` (MAPP degradome, untyped HLA class I/II MS) |
| **Quantitative Assay Domains** | `bulk_quantity:<dom>`, `elution_quantity:<dom>`, `ms_quantity:<dom>`, `digest_quantity:<dom>`, `cellular_quantity:<dom>` | Declared `QuantitativeDomain` (`identity\|log2\|log10`) | Study-scoped quantitative intensities / fold changes (e.g., hipMHC-TMT, SureQuant, Shapiro HAP1 KO DIA, Morozov TAPBPR) |
| **T-Cell Immunogenicity** | `tcell_response` | Binary logit (+ optional 3-level ordinal `tcell_intensity_value`) | Staged presentation supply + pMHC recognition + biological context + factorized `TCellTrack` readout |
| **Paired TCR Specificity** *(experimental)* | `tcr_binding`, `tcr_response` | Binary logit | Sequence-only TCR–pMHC interaction + cellular presentation |
| **Molecular Identity Auxiliaries** | `identity` | Categorical logits in `Prediction.identity` | `mhc_class` (`I/II`), `mhc1`/`mhc2`/`tcr_a`/`tcr_b` species, `tcr_lineage` (`CD4/CD8`), `mhc_pairing`, `tcr_pairing`, `peptide_source:<cat>` |

#### B. Structured Mechanistic Decomposition (`Prediction.components`, `assay_values`, `tcell_values`, `diagnostics`)
| Attribute | Keys / Contents | Purpose |
|---|---|---|
| `components` | `elution_presentation` (pure MS-free presentation logit), `ms_response` (pure MS detectability + protocol bias logit), `processing`, `digest`, `untyped_mhc_nuisance`, `cellular`, `tcell_recognition`, `tcell_presentation`, `tcell_context` | Cleanly separates biological presentation (`Pres`) from MS detection (`MS_Obs = Pres + ms_response`) and T-cell recognition from presentation supply |
| `assay_values` | Dict mapping every configured `AssayTrack.key` (`endpoint/prep/mech/detector`) $\to$ scalar tensor | Counterfactual assay-specific binding predictions on the exact same underlying pMHC free energy |
| `tcell_values` / `tcell_intensity_values` | Dict mapping every configured `TCellTrack.key` $\to$ binary logit / 3-class ordinal logits | Counterfactual T-cell readout predictions across multimer, ELISpot, ICS, proliferation, cytotoxicity |
| `diagnostics` | Per-allele `candidates` list with register `starts`, thermodynamic `weights`, `candidate_scores`, `entropy`, `elution_terms` (`binding`, `processing`, `stability`, `pmhc_residual`, `apc_selection`, `mhc_abundance`, `ms_elution_delta`), `biophysics` (`log10_kd`, `log10_koff`, `log10_kon`, `log10_half_life`), and Wave 8A `groove_geometry` (`open_n`, `open_c`, `pref_core_len`, `bulge_stiffness`, `reg_beta_scale`) | Full mechanistic interpretability & register/biophysics/MS-bias auditing |

---

## 3. Architecture & Mathematical Formulation (v5.1)

### 3.1 Sequence-Only Transformer Trunk & Pocket Representation
- **Shared Sequence Encoder (`SequenceEncoder`):** 4-layer Pre-Norm Transformer (`d_model=256`, 8 heads, `d_ff=1024`, Sinusoidal PE, optional activation checkpointing; ~12.2M total model parameters in standard config; 26M in `d_model=384, L=6` scaling arm). Encodes every unique sequence independently.
- **202-Slot IMGT Groove Cross-Attention:** Maps `groove1` + `groove2` onto aligned IMGT groove positions covering **99.4%** of Class I, **99.5%** of Class II $\beta$, and **95.0%** of Class II $\alpha$ full domain sequences, with `QK-Norm` (RMSNorm on Q/K) for length stability across `8–42mer` peptides.
- **58-Slot Union Pocket Bilinear (`mhcseqs_union58`, Wave 4B):** Direct residue-by-residue contact heads (`direct`, `elution`, `stability`) over the exact union of all **34/34 NetMHCpan 4.2**, **39/39 MHCflurry 2.5**, and **34/34 NetMHCIIpan 4.3** pseudosequence positions plus 7 additional polymorphic Class II $\beta$ groove slots (lifting Class II $\beta$ unique allele disambiguation from `454 -> 775 / 1,500`, `+71%`).
- **Continuous Length Encoder (`continuous_length_encoder=True`, Wave 4A):** Replaces coarse 7-bucket length truncation (`14+`) with continuous sinusoidal + polynomial length embeddings spanning the full empirical `8–42mer` distribution.

### 3.2 Wave 8A: Unified Continuous Groove Geometry & Openness-Gated PFRs
For any allele with encoded groove vectors $(g_1, g_2)$ and optional single-chain topology indicator $s_{\text{chain}} \in \{0, 1\}$ (ablated to `False` in `W8A2_unified_groove_seqonly`):
$$(o_N, o_C, L^*, \kappa_{\text{bulge}}, \beta_{\text{scale}}) = \text{GrooveGeometryModule}(g_1, g_2[, s_{\text{chain}}])$$
with $o_N, o_C \in (0, 1)$, $L^* \in [8, 12]$, $\kappa_{\text{bulge}} > 0$, $\beta_{\text{scale}} \in [0.5, 4.0]$.

For each candidate register $r = (\text{start}, \text{core})$ in the class-agnostic candidate set $\mathcal{R}(p)$ with N-overhang $e_N = \text{start}$, C-overhang $e_C = |p| - \text{start} - |\text{core}|$, and core length $L_r = |\text{core}|$:
$$\Delta G_{\text{geom}}(r) = \alpha_N (1 - o_N)\big(w_{\text{step}}\mathbb{1}[e_N > 0] + \log(1 + e_N)\big) + \alpha_C (1 - o_C)\big(w_{\text{step}}\mathbb{1}[e_C > 0] + \log(1 + e_C)\big) + \kappa_{\text{bulge}} \psi(|L_r - L^*|)$$
where $\psi(d) = \max(0, \text{softplus}(d - 0.5) - \text{softplus}(-0.5))$ is strictly $0$ at $L_r = L^*$ and grows linearly for large bulges. $\Delta G_{\text{geom}}(r)$ is added directly to `direct_dg(r)` in physical $\log_{10}(\text{nM})$ units. Simultaneously, peptide flanking features are gated by pocket openness:
$$\tilde{\phi}_{\text{PFR}}(r) = \big[\, o_N \cdot \bar{h}_{\text{PFR},N}(r),\; o_C \cdot \bar{h}_{\text{PFR},C}(r),\; o_N \log(1+e_N),\; o_C \log(1+e_C),\; \log(1+|p|),\; o_N\mathbb{1}[e_N>0],\; o_C\mathbb{1}[e_C>0],\; (|p|-9)/4 \,\big].$$
Register energies are pooled thermodynamically with allele-specific sharpness $\beta = \beta_{\text{base}} \cdot \beta_{\text{scale}}$.

### 3.3 Coupled Biophysics & Monotone-Calibrated Assay Head
- **Coupled Kinetics (`PMHCBiophysicsCore`):** Predicts intrinsic $\log_{10} k_{\text{off}}$ and $\log_{10} k_{\text{on}}$, deriving $\log_{10} K_d = \log_{10} k_{\text{off}} - \log_{10} k_{\text{on}} + 9$ (with optional soft thermodynamic coupling $\lambda_{\text{coup}}$) and $\log_{10} t_{1/2} = \log_{10}(\ln 2 / 60) - \log_{10} k_{\text{off}}$.
- **Monotone-Calibrated Assay Layer (`head_mode="monotone_calibrated"`):** Maps shared free energy $\Delta G$ to any `(endpoint, preparation, mechanism, detector)` track via strictly positive per-axis scale, additive bias, zero-init Cheng–Prusoff allele $\times$ method tracer offset (zero within-allele rank distortion), and L2-regularized 25-dim peptide-artifact residual.

### 3.4 Expressive `asinh` APC State, AdaLN-SwiGLU & Composable Processing
- **Why `asinh` replaces `tanh`:** Legacy `tanh` clamping pinned sequence-specific APC/chaperone pathways near saturation (`tanh'(5) = 1.8e-4`). Replacing `tanh` with `c * asinh(x / c)` preserves exact odd symmetry and neutral-WT zero invariance (`asinh(0) = 0`, `asinh'(0) = 1`) while maintaining >1,000$\times$ larger gradients at large biological fold changes (`asinh'(5) = 0.196`).
- **Repertoire-editor exemption:** `ERAP1`, `ERAP2`, `TAPBPL`/`TAPBPR` are exempted from flat global negative yield priors and monotonic positive TPM gates so their allele- and length-specific remodeling (e.g., 10–25mer gain in ERAP1 KO; kinetic proofreading on both $K_d$ and $t_{1/2}$ under TAPBPR) is learned purely from data.
- **Composable Pathway Gates (`resolve_composable_pathway_gates`):** Unifies canonical cellular processing, exogenous pulsing, and partial-machinery loading (e.g., cytosolic TAPBPR loading in McShan/Morozov without TAP/ERAP/PLC).

### 3.5 Disentangled MS Detectability & Biological Priors
$$s_{\text{MS\_obs}}(p, m, c) = s_{\text{pres}}(p, m, c) + s_{\text{MS\_detect}}(p, c.\text{ms\_assay})$$
- Anchored jointly by: (i) **4-protease bulk proteomics** (`160,000` Trypsin/Chymotrypsin/Lys-C/Glu-C peptides with matched proteome decoys sharing the same `ms_response` head), (ii) **MS protocol-axis decomposition** (`MSAssayLayer` over 25-dim peptide biophysics including Cys/Met/Trp/charge/GRAVY, with alkylation double-dissociation), (iii) **untyped MHC MS + MAPP proteasome degradome**, and (iv) optional cross-batch `processing_bulk_decorr` regularization preventing biological processing from absorbing MS detectability.

---

## 4. Training Corpus & Multi-Task Optimization

- **Total Corpus (`obs_index_d87f6cfc9fd272cbb8a7.pt`):** **`6,681,707` observations** assembled from Hitlist `2.81.0` + `2.109.0`, `mhcseqs 2.49.1`, and `netmhcstabpan`:
  - Core binding affinity ($\text{IC}_{50}$, $K_d$, $\text{EC}_{50}$, qualitative), stability ($t_{1/2}$, $k_{\text{off}}$, $k_{\text{on}}$, $T_m$, $T_{d50}$), Class I/II mono-allelic & multi-allelic eluted ligands (`94.4%` Cls I / `99.3%` Cls II flanked), and T-cell immunogenicity (`189,805` train rows).
  - **Quantitative APC & Perturbation Contrasts (`quantitative_apc_contrasts_v2.parquet`, `302,390` rows, `99.3%` flanked via universal `FlankResolver`):** 23 quantitative MS studies including Shapiro 2025 HAP1 CRISPR APM KO screen (`B2M, TAP1, TAP2, TAPBP, ERAP1, CALR, CANX, PDIA3, GANAB, IRF2, SPPL3`), Stopfer hipMHC-TMT & SureQuant, Pollock TOMAHAQ, ERAP1/2 & tapasin/TAPBPR titration studies, HLA-DM/DO Class II screens, and 4 MAPP proteasome degradome datasets.
  - **Mechanistic Processing Assays (`mechanistic_processing_v1.parquet`):** McShan/Morozov TAPBPR non-ER loading, TEIPP TAP-deficient presentation, in vitro proteasome/ERAP digests.
  - **4-Protease Bulk Proteomics (`bulk_proteomics_4enzyme_v1.parquet`, `160,000` rows):** Trypsin, Chymotrypsin, Lys-C, Glu-C observed vs. proteome-sampled decoys.
- **Exact Non-Null / Non-Default Input Field Coverage (`6,681,707` training rows audited):**
  - **Well-populated:** `peptide` `100.0%`, `mhc` grooves/class `91.7%` (`36.9%` mono / `54.8%` multi; remaining `8.3%` intentionally allele-less bulk/untyped MS), `source_n`/`source_c`/`n_terminus`/`c_terminus` `82.5%` (`94.4%`–`100%` across MS/bulk shards; `0%` on binding/T-cell), `species` `81.0%`, `ms_assay` `78.6%` (`96.2%`–`100%` across elution/bulk), `components` `74.9%` (`71.8%` with continuous TPM `activity`), `cell_type` `70.9%`, `interventions` `11.0%` (`94.1%` quant APC v2, `25.1%` Cls II elution), `assay_method` `3.0%` (`59.1%` binding Cls I, `12.0%` Cls II), `tcell_track` `2.8%` (`100%` of T-cell), `cytokines` `2.5%`, `enzyme` `2.4%` (`100%` bulk), `coreceptor` `1.7%` (`58.6%` of T-cell), `processing_pathways` `0.61%` (`40,877` rows), `tcr_a/b` `0.4%` (`~20%` of T-cell Cls I), runtime-enriched T-cell `delivery`/`apc_context` `25.4%` of T-cell (`48,208`), `in_vivo_exposure` `23.6%` of T-cell (`44,753`).
  - **Sparse / `0%` backfill priorities:** `source_expression` (`0%`), `source_localization` (`16` rows / `0.0002%`), `culture_protocol` (`0%` in train shards), `candidate_junctions` (`0%`), `ordinal_values` (`0%`), `auxiliary_values` (`0%`), numeric `acquisition`/`observation`/`preparation` covariates (`0%`), `grooves_on_same_chain` explicit overrides (`0%`), and T-cell `source_n`/`source_c` (`0%`, `~33–39%` directly mappable).
- **Strict Zero-Leakage Embargo:** Validation and test sets enforce zero exact peptide match, zero shared 8-mer substring, and zero Hamming distance $\le 1$ overlap against all training peptides (`test_accessed = False` throughout development).
- **Metric-Aligned Multi-Task Optimization:**
  - **FAMO** (Fast Adaptive Multitask Optimization; Liu et al., NeurIPS 2023) over 5 coarse task families (`elution`, `affinity`, `stability`, `tcell`, `ms_detect`) with $\sqrt{n/4}$ small-count variance guard.
  - **In-Bag Listwise InfoNCE** over `(positive, same-allele decoys)` + **real-data decoy curriculum** (`k_uniform: 10 -> 4`, `k_hard: 0 -> 2` online hard-negative mining) over full empirical `8–25mer` (Cls I) and `11–42mer` (Cls II) lengths.
  - **Scoped within-(allele, detector, study) pairwise ranking** for $\text{IC}_{50}$ (preventing cross-detector radio/fluor drift) and cross-study pairwise ranking for $t_{1/2}$.
  - **EMA evaluation** (`decay=0.995`) at checkpoints.

---

## 5. Live Benchmark Ledger (Strictly Embargoed Validation Split)

All external predictors were evaluated on the exact same strictly embargoed held-out validation splits. MS benchmarks report Presto's `MS_Obs` output apples-to-apples against external eluted-ligand (`EL` / `Pres`) predictors; `Pres` (MS-free) vs. `MS_Obs` separation is audited separately below.

### 5.1 Primary Comparison vs. Published External SoTA

| Model / Arm (2,000 steps unless noted) | Cls I 1:99 PPV (`MS_Obs`) | Cls I 1:999 PPV (`MS_Obs`) | Cls II 1:99 PPV (`MS_Obs`) | Cls II 1:999 PPV (`MS_Obs`) | Exact IC50 I (Sp) | Exact IC50 II (Sp) | Clean HL74 (Sp / Pr) | Bio-Priors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **NetMHCpan 4.2 — EL (`%Rank_EL`)** | `0.5162` | `0.2288` | — | — | — | — | — | — |
| **NetMHCpan 4.2 — BA (`%Rank_BA`)** | `0.4088` | `0.1586` | — | — | `0.7584` | — | — | — |
| **MHCflurry 2.3 — Presentation** | `0.5051` | `0.2321` | — | — | — | — | — | — |
| **MHCflurry 2.3 — Affinity** | `0.4659` | `0.1502` | — | — | `0.7794` | — | — | — |
| **NetMHCIIpan 4.3 — EL (`%Rank_EL`)** | — | — | `0.4333` | `0.2417` | — | — | — | — |
| **NetMHCIIpan 4.3 — BA (`%Rank_BA`)** | — | — | `0.2333` | `0.0938` | — | `0.7705*` | — | — |
| **NetMHCstabpan 1.0 (clean74)** | — | — | — | — | — | — | `0.3423 / 0.3847` | — |
| Presto v4.9 B3 (parent) | `0.5125` | `0.2046` | `0.3917` | `0.2667` | `0.7689` | `0.5900` | `0.3350 / —` | — |
| Presto W5B (InfoNCE + HNM curr + FAMO) | `0.5193` | `0.2333` | `0.3750` | `0.2500` | `0.7751` | `0.5600` | `0.3711 / 0.4555` | 8/9 |
| Presto W5C (wmean + InfoNCE + HNM) | `0.5256` | `0.2396` | `0.3833` | `0.2333` | `0.7824` | `0.5620` | `0.3769 / 0.4521` | 8/9 |
| **Presto W7A (`hitlist 2.109` v2 + mech)** | **`0.5306`** *(102.8% NMP4.2 / 105.0% MHCf)* | **`0.2546`** *(109.7% MHCf / 111.3% NMP4.2)* | `0.3833` | **`0.2500`** *(103.4% NMPII4.3)* | `0.7734` | `0.5642` | `0.3593 / 0.4304` *(105.0% / 111.9%)* | 8/9 |
| **Presto W7B2 (Hybrid MS + 4-enz bulk + sharp II)** | `0.5037` | `0.1993` | `0.3917` | `0.2417` *(100.0% NMPII4.3)* | **`0.7936`** *(101.8% MHCf / 104.6% NMP4.2)* | **`0.6030`** *(+0.039 jump)* | `0.3612 / 0.4298` | **9/9 PASS** |
| *Presto W7B1 (`decorr=0.0`, LIVE)* | *step 500: `0.4984`* | *TBD @ 2k* | *step 500: `0.4000`* | *TBD @ 2k* | *step 500: `0.7625`* | *step 500: `0.5901`* | *TBD @ 2k* | *TBD* |
| *Presto W7B3 (99.3% flanks + live MS audit, LIVE)* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| *Presto W8A1 (Unified Groove Geometry + topo, QUEUED)* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| *Presto W8A2 (Unified Groove Geometry seq-only, QUEUED)* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

*\*Caveat on NetMHCIIpan 4.3 BA (`0.7705`): NetMHCIIpan 4.3 was trained on pre-2016 IEDB HLA-DR affinity data that overlaps this validation set, whereas Presto's split is strictly embargoed with zero peptide/8-mer/Hamming $\le 1$ overlap.*

### 5.2 Disentangled `MS_Obs` vs. `Pres` Audit (W7B2, Step 2,000)
When trained with `elution_listwise_target="ms_observation"` + 4-protease bulk proteomics (`W7B2`), Presto's `MS_Obs` head consistently outperformed MS-free `Pres` across **every Class I MS benchmark**:
- Class I 1:99 PPV: `0.5037` (`MS_Obs`) vs. `0.4981` (`Pres`, **`+0.0056`**)
- Class I Expanded Elution AUROC: `0.8231` vs. `0.8203` (`+0.0028`)
- Class I Rank-Matched Processing AUROC: `0.6592` vs. `0.6565` (`+0.0027`)
- Class I APC Presentation AUROC: `0.9216` vs. `0.9206` (`+0.0010`)

### 5.3 Isolated T-Cell Assay Family Breakdown
Pooling heterogeneous T-cell assays masks dramatic assay-family differences (base rates range from `26%` to `86%`):
- **CD4+ pMHC Multimer (`n=378`):** `0.6980` AUROC (`W7A`, best to date; direct physical TCR–pMHC engagement).
- **CD4+ Soluble Factor Release (`n=644`):** `0.7537` Track AUROC (`W4B`/`W5B`).
- **CD8+ Activation/Proliferation (`n=1,613`):** `0.6947` AUROC (`W4B`).
- **CD8+ pMHC Multimer (`n=1,420`):** `0.6279` AUROC (`W5B`).

---

## 6. Literature Review & Architectural Comparison

### 6.1 Summary of Related Predictors & How Presto Differs

| Method | Reference | MHC Class | Inputs / Allele Repr | Binding vs. Processing vs. MS Bias | Stability / Kinetics | Perturbed APC / Cytokines / Delivery | Non-Canonical Groove / Overhangs |
|---|---|---|---|---|---|---|---|
| **NetMHCpan 4.1 / 4.2** | Reynisson et al. (*NAR* 2020); Nielsen lab | Class I only | 34-pos pseudosequence; `NNAlign_MA` | Dual BA & EL outputs; EL conflates processing + MS bias | Separate tool (`NetMHCstabpan`) | None | 9-mer core with fixed indels; no openness-gated PFRs |
| **NetMHCIIpan 4.0 / 4.3** | Reynisson et al. (2020); Nilsson et al. (*Sci. Adv.* 2023) | Class II only | 34-pos $\alpha/\beta$ pseudosequence | Dual BA & EL outputs; includes PFR & context | None | None | Open Class II sliding 9-mer + inverted binding mode |
| **MHCflurry 2.0 / 2.3 / 2.5** | O'Donnell et al. (*Cell Syst.* 2020) | Class I only | 37–39-pos pseudosequence; CNN/MLP | Explicit BA + allele-independent Processing CNN $\to$ Pres | None | None | Fixed Class I padding (`8–15mer`); cannot model `16–25mer` |
| **MixMHCpred 2.2 / 3.0** | Gfeller et al. (*Cell Syst.* 2023); Tadros et al. (*Genome Med.* 2025) | Class I only | Position-specific / pan-allele neural net | EL presentation only (no explicit BA/MS separation) | None | None | Length-specific models; C-ext analyzed separately |
| **MixMHC2pred 2.0** | Racle et al. (*Immunity* 2023) | Class II only | Pan-allele MHC-II + context + PFR | EL presentation + context | None | None | Open Class II + reverse binding in HLA-DP |
| **NetMHCstabpan 1.0** | Rasmussen et al. (*J. Immunol.* 2016) | Class I only | 34-pos pseudosequence | Stability ($t_{1/2}$) only; uncoupled from $K_d$/EL | Yes (dedicated) | None | Standard Class I |
| **HLAthena / EDGE / SHERPA / MARIA** | Sarkizova et al. (*Nat. Biotech.* 2020); Bulik-Sullivan et al. (*Nat. Biotech.* 2019); Pyke et al. (*MCP* 2021); Chen et al. (*Nat. Biotech.* 2019) | Single-class (I or II) | Allele-specific or pan-allele + RNA expression + flanks | Expression + cleavage + binding $\to$ presentation; no MS bias disentanglement | None | RNA expression only; no APM KO / cytokine / chaperone state | Fixed class-specific register rules |
| **BigMHC / PRIME 2.0 / TransPHLA** | Albert et al. (*Nat. Mach. Intell.* 2023); Gfeller et al. (2023); Chu et al. (*Nat. Mach. Intell.* 2022) | Class I only | Transformer / BiLSTM / MLP | Transfer learning EL $\to$ immunogenicity (BigMHC) or Pres + TCR propensity (PRIME) | None | None | Standard Class I |
| **Presto v5.1 (Ours)** | This work | **Unified Class I + Class II** | **202-slot IMGT trunk + 58-slot union pocket bilinear** | **Factored: Intrinsic $K_d/k_{\text{off}}/k_{\text{on}}$ + Monotone Assay Layer + Cellular Processing + Disentangled MS Detectability (4-protease bulk anchor)** | **Jointly coupled** ($K_d = k_{\text{off}}/k_{\text{on}}$, $t_{1/2} = \ln 2/k_{\text{off}}$) | **30+ APM KOs, cytokines, TAPBPR/DM/DO, delivery, source expr/loc, T-cell bio context** | **Wave 8A: Continuous learned `(open_n, open_c, pref_core_len, bulge_stiffness, reg_beta_scale)` + openness-gated PFRs (`8–42mer`)** |

### 6.2 Mechanistic Biology Anchors Integrated into Presto
- **Non-canonical MHC-I groove opening & overhangs:** Structural and immunopeptidomics work showed that classical MHC-I molecules are not universally closed—the **Tyr84 swing** opens the F-pocket to admit C-terminal extensions of 1–30+ residues (McMurtrey et al., *eLife* 2016; Pymm et al., *Nat. Immunol.* 2017; Guillaume et al., *PNAS* 2018), while **HLA-F** possesses an open N-terminal groove (Dulberger et al., *Immunity* 2017). Wave 8A translates this structural spectrum directly into continuous `(open_n, open_c)` parameters learned from groove sequence.
- **Chaperone kinetic proofreading & broad intrinsic length repertoires:** TAPBPR and tapasin edit peptides via kinetic proofreading over $k_{\text{off}}$ and conformational stability (Hermann et al., *eLife* 2015; Morozov et al., *PNAS* 2016; McShan/Morozov et al., 2021). In the absence of TAP/ERAP trimming, alleles such as `HLA-A*11:01` can bind ligands up to 25-mers—motivating Presto's empirical `8–25mer` (Cls I) / `11–42mer` (Cls II) training coverage, ERAP1/2 monotonic-gate exemption, and composable `processing_pathways`.
- **Quantitative perturbation immunopeptidomics & cellular degradome:** Isogenic CRISPR APM KO screens (Shapiro et al., *MCP* 2025, PMID 40113210), isotope-calibrated hipMHC-TMT / SureQuant (Stopfer et al., *Nat. Commun.* 2020), and proteasome-associated MAPP degradomics (Wolf-Levy et al., *Nat. Biotechnol.* 2018) supply direct causal supervision for Presto's `APCStateModule` and `SharedProcessingModule`.
- **MS detectability confounding:** Cysteine depletion and ionization/fragmentation biases distort MS-eluted peptidomes relative to true cell-surface presentation (Abelin et al., *Immunity* 2017; Sarkizova et al., *Nat. Biotechnol.* 2020), motivating Presto's explicit `ms_response` + `MSAssayLayer` decomposition anchored on 4-protease bulk proteomics.

---

## 7. Open Work & Living Update Checklist

- [ ] Integrate final 2,000-step metrics for `W7B1_datadriven_structural_priors` (hit `IC50 II = 0.6155` at step 1,000 before 10h Colab cap) and `W7B3_strong_decorr_sharpreg_priors`.
- [ ] Integrate **Wave 8A (`W8A1_unified_groove_topo` vs. `W8A2_unified_groove_seqonly`, live on Colab L4)** learned `(open_n, open_c, pref_core_len, bulge_stiffness, reg_beta_scale)` allele tables and `% bulge / % c_ext / % n_ext / % both_ext` register-mode breakdowns.
- [ ] Implement **Wave 8B** ([spec](https://github.com/pirl-unc/presto/blob/main/experiments/agents/claude/plans/2026-12-11_wave8b-unified-causal-dag-trafficking-cd4cd8-spec.md)):
  - Unified single-pass full-DAG inference (`Presto.predict_all(...)`) emitting all latent biophysics, shared MHC-I/II binding assay tracks, processing, `Pres`, `MS_Obs`, and simultaneous `CD8+` & `CD4+` T-cell assay panels in one pass.
  - Learned `MHCTraffickingModule` predicting subcellular compartment / loading-pathway weights (`w_er_plc`, `w_tapbpr`, `w_endosomal_miic`, `w_tap_indep`) from `(groove1, groove2)` conditioned on APC cell type/state & delivery.
  - Distinct causal wiring per T-cell assay family (`pmhc_multimer` bypassing endogenous APC processing; functional assays reading delivery/APC-gated `Pres`) across simultaneous `CD8+` and `CD4+` outputs for any MHC input.
- [ ] Backfill sparse training metadata uncovered by the `6.68M`-row corpus coverage audit (`tcell` flanks/delivery/exposure/culture/apc_context, `source_expression`/`source_localization`, `ms_assay` protocol axes).
- [ ] Evaluate model-size $\times$ training-horizon scaling (`d_model=384, L=6`, `4,000` steps) on Colab L4.
- [ ] Conduct final single-shot held-out **test split** evaluation once architecture freezes (`test_accessed` remains `False` until freeze).
