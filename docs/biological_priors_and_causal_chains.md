# Presto Biological Priors & Causal Chains Audit Ledger

> **Purpose:** Single human-auditable registry of every biological prior, causal dependency boundary, physical identity, sign constraint, and learned-vs-hardcoded assumption currently encoded in **Presto v5.1** (`feat/v51-wave8a-unified-groove-geometry`, PR #200), alongside the proposed **Wave 8B Factorized Peptide Supply-Chain** design.
>
> Every entry is classified into one of three audit tiers:
> - **HARD INVARIANT** — structural/physical law enforced by the computational graph (zero leakage / exact symmetry).
> - **SOFT PRIOR / LOSS ANCHOR** — directional or regularization prior that data can override or calibrate.
> - **HEURISTIC TO REPLACE** — legacy class-binary or fixed-form simplification slated for replacement by learned continuous biology in Wave 8B.

---

## 1. End-to-End Causal DAG Boundaries (Hard Structural Invariants)

| # | Causal Rule | Audit Tier | Exact Code Location | Why It Exists / What It Prevents |
|---|---|---|---|---|
| **C1** | **Sequence-only encoding:** `SequenceEncoder` sees ONLY canonical 20-AA sequence tokens — never species, cell type, APC KO, assay method, MS protocol, or study ID. | **HARD INVARIANT** | [`models/presto.py`](../models/presto.py) (`_encode`) | Prevents study-ID / batch-effect shortcuts from polluting residue representations. |
| **C2** | **Intrinsic binding/kinetics isolation:** `ic50`, `kd`, `ec50`, `koff`, `kon`, `half_life`, `tm`, `td50`, `qualitative_binding` depend ONLY on `(peptide, groove1, groove2)` — **strictly zero dependence** on source flanks, APC state, cytokines, interventions, delivery, or MS protocol. | **HARD INVARIANT** | [`models/modular_dependencies.py`](../models/modular_dependencies.py) (`pmhc()`), [`models/presto.py`](../models/presto.py) | Guarantees purified biophysical measurements cannot absorb cellular processing or MS bias. |
| **C3** | **Neutral WT zero invariance:** When all optional context fields (`components`, `cytokines`, `interventions`, `ms_assay`, `source_expression`, `source_localization`) are `unknown` / absent, every residual pathway (`APCStateModule`, `SharedProcessingModule`, `MSAssayLayer`) evaluates to **exact `0.0`** (via odd `asinh(0) = 0` and zero-masked missingness). | **HARD INVARIANT** | [`models/apc_state.py`](../models/apc_state.py), [`models/shared_processing.py`](../models/shared_processing.py), [`models/ms_assay.py`](../models/ms_assay.py) | Prevents "unknown" context from being conflated with WT or KO. |
| **C4** | **Monotone assay measurement calibration:** `AssayMeasurementLayer` (`head_mode="monotone_calibrated"`) maps one shared latent $\Delta G(p, m)$ to `(endpoint, preparation, mechanism, detector)` tracks using strictly positive scales (`softplus`), peptide-independent Cheng–Prusoff allele $\times$ method offsets (zero within-allele rank distortion), and L2-shrunk 25-dim peptide-artifact residuals. | **HARD INVARIANT** (sign) + **SOFT PRIOR** (L2) | [`models/assay_measurement.py`](../models/assay_measurement.py#L66-L118) | Separates competitive/direct & radio/fluor assay shifts from intrinsic $K_d$. |
| **C5** | **Thermodynamic & kinetic coupling (`PMHCBiophysicsCore`):** Derives $\log_{10} K_d = \log_{10} k_{\text{off}} - \log_{10} k_{\text{on}} + 9$ (+ optional L2-shrunk `delta_coop`) and $\log_{10} t_{1/2} = \log_{10}(\ln 2 / 60) - \log_{10} k_{\text{off}}$. | **HARD INVARIANT** (exact mode) / **SOFT PRIOR** (soft coop) | [`models/biophysics_core.py`](../models/biophysics_core.py) | Couples purified binding affinity and complex stability through physical kinetics. |
| **C6** | **Disentangled MS detectability:** `elution_observation` is strictly factored as `MS_Obs = Pres + ms_response(p, ms_assay)`, where `ms_response` is shared with 4-protease bulk proteomics (`Trypsin`, `Chymotrypsin`, `Lys-C`, `Glu-C`) and `MSAssayLayer` vanishes when `ms_assay` is `"unknown"`. | **HARD INVARIANT** | [`models/presto.py`](../models/presto.py), [`models/ms_assay.py`](../models/ms_assay.py) | Prevents MS ionization / cysteine-alkylation bias from corrupting biological presentation (`Pres`). |
| **C7** | **Exogenous delivery bypass:** `delivery in ("peptide", "preformed_pmhc")` zeros endogenous cleavage, TAP, ERAP, and PLC gates `(0, 0, 0, 0, 0)` in `resolve_composable_pathway_gates()` and preserves delivery inside T-cell supply (`_tcell_presentation_row`). | **HARD INVARIANT** | [`models/shared_processing.py`](../models/shared_processing.py#L87-L127), [`models/presto.py`](../models/presto.py) | Prevents synthetic peptide pulsing / T2 / multimer assays from invoking endogenous proteasome/TAP processing. |

---

## 2. Groove Geometry, Register & Length Priors

| # | Biological Prior | Audit Tier | Exact Code Location | Audit Notes |
|---|---|---|---|---|
| **G1** | **Continuous groove openness & clash $\Delta G$ (Wave 8A):** `GrooveGeometryModule` predicts `(open_n, open_c, pref_core_len, bulge_stiffness, reg_beta_scale)` from `(groove1, groove2)`. Closed-end steric clash energy scales strictly with `(1 - open_n)` on N-overhangs and `(1 - open_c)` on C-overhangs (`0` when `ext == 0` or `open -> 1`). | **HARD INVARIANT** (monotonicity) + **LEARNED** (openness) | [`models/groove_geometry.py`](../models/groove_geometry.py#L76-L199) | Tested in `W8A1` (with gentle `same_chain` init prior) vs. `W8A2` (zero topology hint — 100% learned from sequence). |
| **G2** | **Openness-gated PFR features (Wave 8A):** N-side PFR residue embeddings & N-overhang indicators are multiplied by `open_n`; C-side PFR embeddings & C-overhang indicators are multiplied by `open_c`. | **HARD INVARIANT** | [`models/presto.py`](../models/presto.py#L3841-L3868), [`models/presto.py`](../models/presto.py#L4110-L4181) | PFR sequence features can only influence binding when the groove is open on that end. |
| **G3** | **Empirical full length coverage (`8–25mer` Cls I, `11–42mer` Cls II):** OTF decoys and `continuous_length_encoder` cover the full empirical data range instead of hard truncating at 15-mer / 14+ buckets. | **DATA-DRIVEN** | [`models/imgt_groove.py`](../models/imgt_groove.py), [`training/on_the_fly_decoys.py`](../training/on_the_fly_decoys.py) | Allows alleles like `HLA-A*11:01` (e.g., TAP/ERAP-free 25-mers) to learn broad intrinsic length distributions. |
| **G4** | **Legacy binary `grooves_on_same_chain` & Class I vs. II register rules** (`unified_groove_geometry=False`). | **HEURISTIC TO REPLACE** | [`models/presto.py`](../models/presto.py#L1223-L1250) | Being tested for replacement by G1 + G2 in live Wave 8A (`W8A1`/`W8A2`). |

---

## 3. Cellular Processing, APM Perturbation & Cytokine Priors

| # | Biological Prior | Audit Tier | Exact Code Location | Audit Notes |
|---|---|---|---|---|
| **A1** | **Hard Class I vs. Class II APM pathway masks (`apc_mask_i`, `apc_mask_ii`):** `B2M`, `TAP1/2`, `TAPBP`, `ERAP1/2`, `PSMB8/9/10`, `CALR/CANX/PDIA3/GANAB/SPPL3/IRF2/NLRC5` affect Class I only; `CIITA`, `CD74`, `HLA-DM/DO`, `CTSS/L/B`, `LGMN`, `IFI30` affect Class II only (guarantees `II_B2M = 0.000`, `I_CIITA = 0.000`). | **HEURISTIC TO REPLACE** *(generalize in Wave 8B!)* | [`models/apc_state.py`](../models/apc_state.py#L66-L86), [`models/shared_processing.py`](../models/shared_processing.py#L213) | Clean invariant for canonical cells, **but too rigid for professional-APC cross-presentation** (Class I loaded via endosomes/cathepsins in cDC1/moDC) or cytosolic autophagy-to-MHC-II! Wave 8B replaces binary masks with learned `MHCTraffickingModule` compartment weights. |
| **A2** | **Monotonic positive APM supply gate:** Core structural/transport genes (`B2M`, `TAP1`, `TAP2`, `TAPBP`, `CALR`, `CANX`, `PDIA3`, `CIITA`, `HLA_DM`, `CTSS`, `CD74`, `PSMB8/9/10`) have positive sign on bulk presentation (`KO -> negative shift`, `high TPM -> positive shift`). | **SOFT PRIOR** (sign-constrained) | [`models/apc_state.py`](../models/apc_state.py#L24-L45), [`models/apc_state.py`](../models/apc_state.py#L155-L205) | Matches canonical KO biology; note TEIPP exceptions under `TAP1/2 KO` are mediated via `source_localization="er_lumen_signal"` + sequence selectivity. |
| **A3** | **Inhibitory APM regulator sign (`INHIBITORY_APM_GENES`):** `HLA-DO` (`HLA-DOA/B`) and `USP7` carry inverted sign (`-1.0`: overexpression suppresses presentation; KO increases yield, e.g., `USP7 KO` $\approx 132\%$ WT in Shapiro 2025 HAP1). | **SOFT PRIOR** (sign-constrained) | [`models/apc_state.py`](../models/apc_state.py#L57-L63) | Directly grounded in HLA-DO biochemistry & Shapiro 2025. |
| **A4** | **Repertoire-editor exemption (`REPERTOIRE_EDITOR_APM_GENES`):** `ERAP1`, `ERAP2`, `TAPBPL`/`TAPBPR` are **exempted** from flat negative yield priors and monotonic positive TPM gates under `apc_expressive_asinh=True`, so length/motif remodeling is 100% data-driven. | **DATA-DRIVEN** | [`models/apc_state.py`](../models/apc_state.py#L51), [`training/apc_contrasts.py`](../training/apc_contrasts.py#L55) | Allows ERAP1 KO to *increase* 10–25mer ligands and TAPBPR to edit on $(K_d, t_{1/2})$ without fighting flat yield penalties. |
| **A5** | **Chaperone kinetic proofreading (`edit_alpha`):** `TAPBP`, `TAPBPR`, and `HLA-DM` editing terms weight `0.5 * aff + 0.5 * stability` (`pmhc_biophysics_core=True`), modeling kinetic $k_{\text{off}}$ discrimination. | **HARD STRUCTURAL PRIOR** | [`models/presto.py`](../models/presto.py#L7244-L7254) | Matches Hermann (2015) / Morozov (2016) TAPBPR & HLA-DM kinetic editing. |
| **A6** | **Cytokine yield scope (`_CYTOKINE_YIELD_CLASSES`) & `bio_prior_anchor`:** `IFNG -> (I, II)`, `TNFA -> (I,)`, `GMCSF/IL4 -> (II,)` (explicitly excludes `IL2`); soft hinge anchor prevents HNM from collapsing `IFNG` / `B2M` / `TAP1` perturbation directions. | **SOFT PRIOR / LOSS ANCHOR** | [`training/apc_contrasts.py`](../training/apc_contrasts.py#L46-L51), [`training/modular.py`](../training/modular.py#L1245) | Auditable directly via 9/9 `bio_priors` probe at every checkpoint. |
| **A7** | **Composable 5-pathway gates (`resolve_composable_pathway_gates`):** Independently gates `(cytosolic_proteasome, tap_transport, erap_trimming, plc_tapasin, tapbpr)` from `Context.processing_pathways`. | **HARD STRUCTURAL PRIOR** | [`models/shared_processing.py`](../models/shared_processing.py#L87-L127) | Unifies cellular WT `(1,1,1,1,0)`, exogenous `(0,0,0,0,0)`, and Morozov non-ER TAPBPR loading `(1,0,0,0,1)`. |

---

## 4. T-Cell Immunogenicity Priors

| # | Biological Prior | Audit Tier | Exact Code Location | Audit Notes |
|---|---|---|---|---|
| **T1** | **PRIME-style orthogonal TCR bulge recognition:** `TCellStagedHead` splits T-cell positivity into detached pMHC supply (`binding` + `stability` + `Pres`) + peptide-intrinsic TCR-facing bulge MLP (`P4..P(Ω-2)` Cls I, `P2/P3/P5/P8` Cls II) + non-negative thymic foreignness weights + additive assay-track intercepts. | **HARD STRUCTURAL PRIOR** + **HEURISTIC** (fixed bulge positions) | [`models/tcell_assay.py`](../models/tcell_assay.py#L249-L360) | In Wave 8B, assay-family causal wiring separates `pmhc_multimer` (Stage 1 $K_d, t_{1/2}$ + TCR only, bypassing APC processing!) from functional assays (`Pres` + priming context), and emits simultaneous `CD8+` & `CD4+` panels for any MHC. |

---

## 5. Wave 8B Proposal: Articulating the Full Multiplicative Peptide Supply Chain

Your mechanistic supply-chain equation maps cleanly into log-supply space inside Stage 2 of the unified DAG — with **exact graceful degradation (`0.0` contribution when an upstream feature is unknown)** and **bounded per-protein conversion efficiency ($\eta_r \in (0, 1]$)**:

$$\text{Supply}(p, m, \text{cell}) \;=\; \underbrace{\text{mRNA}(g)}_{\text{TPM}} \;\cdot\; \underbrace{\text{TE}(g)}_{\text{UTR / codon / RNA}} \;\cdot\; \underbrace{\sum_{r \in \text{Routes}} P(r \mid m, \text{cell}, \text{loc}, \text{delivery}) \;\cdot\; L_r(\text{loc}) \;\cdot\; A_r(\text{IDR / RSA / pLDDT}) \;\cdot\; \eta_r(p, \text{flanks}, \text{APC})}_{\text{Route-factorized, bounded } \le 1 \text{ generation efficiency per protein molecule}}$$

### Five Explicit Biological Routes $r$ (Learned Mix Conditioned on MHC + Cell Type + Localization + Delivery)
| Route $r$ | Entry Compartment & Active Machinery | Typical Protein Sources | Typical MHC & Cell Type |
|---|---|---|---|
| **1. Canonical Cytosolic $\to$ ER** | Constitutive (`PSMB5/6/7`) vs. Immuno- (`PSMB8/9/10`, `IFNγ`) proteasome + cytosolic peptidases (`TPP2`, `THOP1`) $\to$ `TAP1/2` $\to$ `ERAP1/2` $\to$ PLC (`TAPBP/CALR/PDIA3`) | Cytosolic, nuclear, DRiPs (translation-coupled!) | Classical **MHC-I** across all nucleated cells |
| **2. TAP-Independent ER / Signal-Peptide** | Signal peptidase / SPP in ER lumen $\to$ `ERAP1/2` (bypasses proteasome & TAP!) | `er_lumen_signal`, `transmembrane` (e.g., TEIPP, HLA-E leader peptides) | **MHC-I / HLA-E**, rescued under `TAP1/2 KO` |
| **3. Endosomal / MIIC (Exogenous & Membrane)** | Endocytosis / membrane turnover $\to$ endolysosome $\to$ cathepsins (`CTSS/L/B`) + `LGMN` + `GILT/IFI30` $\to$ `CD74/CLIP` $\to$ `HLA-DM` / `HLA-DO` | Secreted, transmembrane, endosomal, internalized exogenous proteins | **MHC-II** (all APCs) **+ vacuolar cross-presentation to MHC-I in cDC1/moDC** |
| **4. Autophagy (Cytosolic $\to$ MHC-II)** | Macroautophagy / CMA (`LAMP2A/HSC70`) $\to$ autophagolysosome $\to$ cathepsins $\to$ `HLA-DM/DO` | Cytosolic & nuclear proteins (~20–30% of natural MHC-II ligands!) | **MHC-II** (modulated by starvation, `IFNG`, cell type) |
| **5. Non-ER Chaperone / Exogenous Pulsing** | Post-ER/surface `TAPBPR` kinetic editing (Morozov) or direct extracellular peptide binding ($\eta = 1$, bypasses cleavage/TAP/ERAP) | Cytosolic partial-processing peptides or exogenous synthetic peptides | TAPBPR-interactive MHC-I (`A*02`, `A*68`, `A*11`), T2 cells, preformed multimers |

### Why This Factorization Is Auditable & Scientifically Powerful
1. **Every factor is individually inspectable** in `Prediction.diagnostics["supply_chain"]`: you can literally read off $\log \text{mRNA}$, $\log \text{TE}$, route mixture weights $P(r)$, localization retention $L_r$, structural accessibility $A_r$ (e.g., disordered/IDR vs. buried rigid core via AlphaFold2 pLDDT/RSA lookup), and bounded route efficiency $\eta_r \in (0, 1]$ for any `(peptide, protein, MHC, cell_type)`!
2. **Physical conservation (`eff <= 1`):** Modeling $\log \eta_r = \log \sigma(z_r) \le 0$ guarantees processing can only *attenuate* (up to `1.0` per protein molecule), never fabricate abundance beyond `mRNA × TE`.
3. **Graceful missingness:** Any unmeasured factor (e.g., unknown `mRNA` or unknown `TE` or unknown `pLDDT`) contributes exact `0.0` in log space (mean-centered baseline), while remaining fully trainable on the cohorts that DO measure it (e.g., Shapiro HAP1 matched bulk proteomics + UniProt localization + AlphaFoldDB pLDDT/RSA + Ribo-seq TE tables!).
