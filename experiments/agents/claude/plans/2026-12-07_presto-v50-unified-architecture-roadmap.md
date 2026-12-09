# Presto v5.0 — Unified Physics & Shared-Representation Architecture Plan

**Date:** 2026-12-07  
**Author:** Antigravity (Claude)  
**Status:** Prospective Specification (Phased Implementation & Iterative Validation)  
**Hardware Contract:** `PRESTO_MODAL_GPU=H100!` (`NVIDIA H100 80GB HBM3`, `79.19 GB`), `test_accessed = False` throughout all phase ablations  
**Baseline Reference:** `Presto v4.9` (`main @ 13753215`, `13.08M` params) and `Presto v4.10` (`presto-v410 @ fccf695f`, currently running 4 `H100!` arms)  
**Data Baseline:** `hitlist 2.81.0` (`/Users/iskander/.hitlist/dataset/bundles/2026-12-06T19-59-14Z`) + `mhcseqs 2.49.0` (`IMGT-202` = `100 HALF1 + 102 HALF2`; `IMGT-46` = `22 HALF1 + 24 HALF2`)

---

## 0. Executive Goal & Architectural Philosophy

`Presto v4.9 / v4.10` reached `13.08M` parameters across ~35 specialized submodules accumulated across `v2.x → v4.10`. While it now beats SoTA on Class I `1:99` (`0.5367`), Exact `IC50 I` (`0.8116`), and Class II `1:999` (`0.2667`), our structural audit exposed **six concrete information-sharing bottlenecks and unnecessary parameter duplications**:

| # | Problem | Current Footprint / Data Bottleneck | Unified Target | Expected Net Param Delta |
|---|---|---|---|---:|
| **P1** | 3 separate IMGT-46 pocket-bilinear tables (`direct`, `stability`, `elution`) | `767k` params; 4.9M MS alleles don't share pocket embeddings with 21.9k `half_life` or 198k `IC50/Kd` | **1 `SharedPocketBilinearBasis`** (`shared pep_u, mhc_v` + task-specific low-rank heads + `same_chain` topology) | `-420k` (`767k → ~345k`) |
| **P2** | `kon`, `koff`, `td50`, `half_life`, `kd/ic50` uncoupled by physics | `koff=42`, `kon=26`, `td50=528`, `half_life II=178` sit on starved linear heads; `stability_dg_coupling` is 1-way detached | **Unified Kinetic/Thermodynamic Latent** (`log10_kon` bounded + `log10_koff` → `log10_kd`, `half_life`, `td50`) before assay/temp offsets | `~+15k` (replaces 4 linear heads + `stability_dg_coupling`) |
| **P3** | `tcell_staged_head` strips `Context()` when computing `pooled_pres` & lacks delivery gating | `models/presto.py:4792` wipes interventions/cell-type/delivery; peptide-pulsed & endogenous share one supply slope | **Context-Preserving, Delivery-Gated Supply** (preserves APC/KO context; gates endogenous processing vs direct binding by `delivery`) | `+~8k` |
| **P4** | Paired-TCR (`VDJdb`/`McPAS`, `29.7k` rows) collapsed into `tcell_response` or routed to generic linear `heads` | `tcell_staged_head` bulge trunk isn't shared with `tcr_binding`/`tcr_response` | **Shared `TCRBulgeSurface` Encoder** (bulge tokens + `phys8` + thymic index) feeding both repertoire-marginalized `tcell_response` AND CDR3 cross-attention `tcr_binding`/`tcr_response` | `+~180k` (replaces redundant linear heads) |
| **P5** | Processing fragmented across 5 overlapping modules (`2.32M` params = 18% of model) + no non-MS cleavage anchors | `elution_shared` (883k), `elution_junction` (800k), `context_fusion` (469k), `elution_processing` (400k), `elution_flank_cnn` (173k) | **1 Unified `AntigenProcessingBackbone`** (APC-conditioned flank+peptide CNN/local-attention → explicit `N-cleave`, `C-cleave`, `internal-destruct`, `transport/load` sub-scores) + degradomics/proteasome anchors | `-1.3M` (`2.32M → ~0.95M`) |
| **P6** | `ms_response` suppressed to `~0` (`Pres == MS_Obs` to 4 decimals); `bulk_proteomics` (`2.27M` rows) & `specimen_lineage` (`81.52%`) unused | No MHC-free ionization anchor; cross-study pooled reanalyses double-counted; no causal cross-endpoint synthetic negatives | **Real `bulk_observation` supervision** for `ms_response`/`ms_assay` (strictly detached from binding/proc), **`specimen_lineage` group weighting**, and **directional cross-endpoint synthetic negatives** (`non-binder → Pres=0 / T-cell=0`) | `~0` (data + loss contract) |

**Net architectural simplification:** `~13.08M → ~11.5M` parameters (**~12% smaller**), **zero redundant pocket/processing heads**, and **every assay family directly supervises the shared physical intermediates it depends on**.

---

## 1. Strict Iterative Validation & Failure-Diagnosis Methodology

To avoid confounding 6 major refactors at once, we execute **one pillar per phase** (`P1 → P2 → P3 → P4 → P5 → P6`), followed by a final **P7 Integrated `Presto v5.0` Scale-Up**.

### Standard Controlled Ablation Contract (Every Phase)
- **Hardware:** `PRESTO_MODAL_GPU=H100!`, matched batch size (`bs=192`), matched corpus (`hitlist 2.81.0` parquet shards), `test_accessed = False`.
- **Fast Validation Budget per Phase:** `2,000` steps (`~1.5h` wall clock on `H100!`, eval every `500` steps) with **1 matched control arm** (`A0_ctrl`, identical seed, data order, and hyperparameters) against **2–3 focused variant arms** (`A1..A3`) testing the single pillar.
- **Canonical Eval Suite (logged at every 500 steps):**
  - Elution macro PPV (`1:99` and `1:999`) for **Class I** (`Pres` vs `MS_Obs`) and **Class II** (`Pres` vs `MS_Obs`)
  - Exact-only `IC50` Spearman + `<=500 nM` RMSE/AUROC/F1 (Class I & Class II)
  - Purified `half_life` Spearman (Class I `n=501`, plus held-out `td50`/`koff`/`kon` slices where available)
  - Rare/unseen-allele zero-shot slice (`IC50` alleles with `<10` binding rows that appear in MS elution; `half_life` alleles absent from binding)
  - Processing `RM Proc I / II` AUROC + `APC I / II` AUROC
  - T-cell `CD8+` & `CD4+` `Recog` AUROC & `Track` AUROC (split by **endogenous/whole-protein** vs **peptide-pulsed** delivery!)
  - Paired-TCR `tcr_binding` / `tcr_response` AUROC (for P4)
  - 9/9 `bio_priors` sign checks (`B2M_KO`, `TAP1_KO`, `CIITA_KO`, `HLA-DOA_KO`, `HLA-DM`, `IFNG`, `B2M_KO → Cls II = 0`)
- **Mandatory Failure-Followup Rule:** Whenever a variant arm fails its pass gate or shows an unexpected regression (`>0.005` drop on any primary metric), **do NOT abandon or blindly stack the next phase**. Instead:
  1. Run a targeted diagnostic script on the saved `.npz` validation predictions + per-module gradient norms + parameter cosine similarities.
  2. Identify the root mechanism (gradient dominance, scale mismatch, warm-start shock, label noise, unit outlier, or missing offset).
  3. Run a focused `1–2` arm followup ablation fixing that exact root cause before deciding to keep, revise, or drop the change.

---

## 2. Detailed Pillar-by-Pillar Technical Designs & Failure Playbooks

### Phase 1 (`P1`): Unified `SharedPocketBilinearBasis` (with `grooves_on_same_chain`)

#### Current Problem
- `models/imgt_groove.py:DirectPocketBilinearHead` is instantiated **three separate times** in `models/presto.py`:
  1. `self.direct_pocket_bilinear` (`290k` params, affinity `ΔG`)
  2. `self.stability_pocket_bilinear` (`290k` params, `half_life`)
  3. `self.elution_pocket_bilinear` (`187k` params, MS chaperone/DM/tapasin editing residual)
- Total: `767k` params with **zero shared `pep_u` or `mhc_v` weights** across the three tasks.
- Additionally, `DirectPocketBilinearHead` conditions on `mhc_class` (`I` vs `II`) rather than explicit `grooves_on_same_chain` (`1 = same chain`, `0 = separate chains`), whereas our `v4.9` `B2 > B1` win showed explicit topology conditioning transfers cleanly across groove halves (`22 HALF1 + 24 HALF2 = 46` slots).

#### Target Design (`models/imgt_groove.py:UnifiedPocketBilinearBasis`)
- **One shared contact factorizer** over `(pep_9_aa, imgt_46_aa, same_chain)`:
  - Shared `pep_emb: [9, 22, R]` (`R = 32`, up from 24 to hold multi-task factors cleanly)
  - Shared `mhc_emb: [46, 22, R]` (one pan-class residue table across all 46 3D-verified IMGT slots!)
  - Additive topology modulation `topo_mhc: [2, 46, R]` (zero-init, indexed by `same_chain ∈ {0, 1}` so Class I single-chain vs Class II heterodimer geometry shifts pocket geometry without duplicating the AA chemistry table!)
  - Interaction tensor per `(p, s)` contact: `z[b, p, s, r] = pep_u[b, p, r] * mhc_v[b, s, r]`, summed across `46` pocket slots with a learned `9 × 46` structural contact mask `W_contact[cls, p, s]` → compact `9 × R` (`288`-dim) contact representation `c_contact`.
- **Three lightweight task projections on the exact same `pep_u, mhc_v` basis:**
  - `head_affinity(c_contact, pfr, same_chain)` → `direct_dg` (binding free energy)
  - `head_stability(c_contact, pfr, same_chain)` → `direct_dk_off` (dissociation barrier residual)
  - `head_elution(c_contact, pfr, same_chain)` → `direct_elut_res` (tapasin/DM/chaperone editing residual)
- **Gradient-isolation knob (`elution_basis_grad_scale ∈ {0.0, 0.25, 1.0}`):**
  - Critical nuance: MS elution has `4.9M` rows (25× `IC50` and 220× `half_life`). Letting unthrottled MS gradients dominate `mhc_emb` could shift `IC50` calibration unless balanced by `elution_basis_grad_scale`!
- **Param count:** `~345k` (saves `~422k` params immediately).

#### Phase 1 Validation Experiment (`2,000` steps from scratch OR warm-start projection on `H100!`)
- `P1_A0`: Current 3 separate pocket bilinears (`v4.10` architecture control, `topo=True`).
- `P1_A1`: `UnifiedPocketBilinearBasis` with `elution_basis_grad_scale = 0.25`, `stability_basis_grad_scale = 1.0`.
- `P1_A2`: `UnifiedPocketBilinearBasis` with `elution_basis_grad_scale = 1.0` (full MS→binding/stability sharing) + small private residual (`R_priv = 8` per task) to absorb task-specific pocket nuance without distorting shared factors.
- **Pass Gate:** Match or beat `P1_A0` on Class I/II `1:99`, `1:999`, and exact `IC50`, AND improve **rare-allele `IC50` / `half_life` Spearman** (alleles rich in MS but rare in binding/stability) by `≥ +0.010`.
- **Failure-Diagnosis Followup:**
  - *If `IC50` Spearman drops under `P1_A2`:* measure gradient norm ratio `||∇_MS mhc_emb|| / ||∇_IC50 mhc_emb||` and per-allele error correlation with MS row count → test gradient clipping/scaling (`0.10`) or shared-basis + private-residual (`R_shared=24, R_priv=8`).
  - *If `half_life` drops:* check whether `half_life` needs a separate `W_contact` (e.g., P1/P2/PΩ anchor exit dynamics vs P4–P6 internal binding) rather than shared `W_contact`.

---

### Phase 2 (`P2`): Physics-Coupled Thermodynamic & Kinetic Latent (`kon`, `koff`, `half_life`, `kd`, `td50`)

#### Current Problem
- Real `hitlist 2.81.0` corpus counts: `IC50/Kd/EC50 = 198,000` rows, `half_life = 22,073` (`21,895` I / `178` II), `td50 = 528` (`520` I / `8` II), `koff = 42` (`39` I / `3` II), `kon = 26` (`25` I / `1` II).
- Today `kon`, `koff`, `td50` are independent unconstrained linear heads (`models/presto.py:1527`); `half_life` reads `direct_dg.detach()` one-way with unconstrained sign. Zero bidirectional sharing exists between kinetics, stability, thermal denaturation, and binding affinity.

#### Target Design (`models/kinetics_latent.py:ThermodynamicKineticCore`)
Compute **intrinsic, assay-free biophysical latents per register** *before* any assay/temperature/tracer offsets:

1. **Bounded association rate $\log_{10} k_{\text{on}}$ (in $\text{M}^{-1}\text{s}^{-1}$):**
   - Biophysical prior: pMHC association is diffusion-/conformational-limited within $[10^{1.5}, 10^{7.5}]\ \text{M}^{-1}\text{s}^{-1}$ (centered near $10^{4.0}$):
     $$\log_{10} k_{\text{on}}^{\text{int}} = 4.0 + 3.0 \cdot \tanh\!\left(\frac{f_{\text{on}}(h_r, c_{\text{contact}})}{3.0}\right)$$
   - Plus weak Gaussian prior penalty $\lambda_{\text{on}} (\log_{10} k_{\text{on}}^{\text{int}} - 4.0)^2$ (`λ_on = 1e-3`) so when `kon` is unobserved, `koff` absorbs the primary $K_d$ signal rather than inventing unphysical $k_{\text{on}} = 10^{12}$!
2. **Intrinsic dissociation rate $\log_{10} k_{\text{off}}$ (in $\text{s}^{-1}$):**
   - Driven by shared `h_r` + `UnifiedPocketBilinearBasis` dissociation head:
     $$\log_{10} k_{\text{off}}^{\text{int}} = f_{\text{off}}(h_r, c_{\text{contact}})$$
3. **Exact physical identities (before assay biases):**
   - **Equilibrium affinity (in nM):**
     $$\log_{10} K_d^{\text{int}}(\text{nM}) = \log_{10} k_{\text{off}}^{\text{int}} - \log_{10} k_{\text{on}}^{\text{int}} + 9.0$$
     Fed directly into `AssayMeasurementLayer` (`ic50`, `kd`, `ec50`, `kd_via_ic50`, `kd_via_ec50`, `qualitative_binding`)! (Note: under `monotone_calibrated` `#186`, this *is* the shared scalar `dg`!)
   - **Kinetic half-life (in min):**
     $$\log_{10} t_{1/2}^{\text{int}}(\text{min}) = \log_{10}\!\left(\frac{\ln 2}{60}\right) - \log_{10} k_{\text{off}}^{\text{int}} = -1.9373 - \log_{10} k_{\text{off}}^{\text{int}}$$
     Followed by `kinetic_assay_offset(method, temperature_bucket, mhc_class)` (replacing `_half_life_method_offset`, adding explicit temperature/method intercepts so 25 °C vs 37 °C SPA vs fluorescence dissociation assays don't fight the intrinsic `koff` latent!).
   - **Thermal melting stability ($T_{d50}$ / $T_m$ in °C):**
     $$T_{d50}^{\text{int}} = T_{m,0}(\text{allele}, \text{same\_chain}) - \text{softplus}(\alpha_T) \cdot \log_{10} K_d^{\text{int}} + \text{softplus}(\beta_T) \cdot \log_{10} t_{1/2}^{\text{int}} + \delta_T(h_r)$$
     where $T_{m,0}(\text{allele})$ is an allele-dependent empty-MHC melting baseline (from `mhc_emb` / `pocket_vec`) and `δ_T` is an L2-regularized residual.
4. **Soft vs Hard Coupling Ablation:**
   - Test **hard exact identity** (`log10_kd = log10_koff - log10_kon + 9`) vs **soft residual-anchored identity** (`log10_kd = log10_koff - log10_kon + 9 + δ_coop`, where `δ_coop` has strong L2 shrinkage `λ = 0.05` to accommodate non-two-state induced-fit / peptide-receptive intermediates without breaking coupling!).

#### Phase 2 Validation Experiment
- `P2_A0`: Control (best P1 model, decoupled `half_life`/`kon`/`koff`/`td50`).
- `P2_A1`: Hard physics identity (`ThermodynamicKineticCore`, exact `Kd = koff/kon`, `t1/2 = ln(2)/koff`, `Td50` coupled).
- `P2_A2`: Soft-anchored physics identity (`δ_coop` with L2=`0.05` + `kinetic_assay_offset` with temperature/method intercepts).
- **Pass Gate:** `half_life` Class I Spearman `≥` control (`0.565+`), Class II `half_life` & `td50` / `koff` held-out Spearman **strongly improved**, AND zero regression (`≤0.003`) on exact `IC50` I/II Spearman or `1:99 / 1:999` PPV.
- **Failure-Diagnosis Followup:**
  - *If `IC50` regresses under `P2_A1` (hard identity):* audit scatter of `log10(IC50)` vs `-log10(half_life)` on paired `(peptide, allele)` measurements in `hitlist 2.81.0`! If SPA `half_life` has assay-specific compression or non-linear temperature slope (e.g., 37 °C SPA vs 25 °C competitive IC50), check whether adding a learnable `scale_hl` (monotone positive) or soft `δ_coop` recovers `IC50` completely.
  - *If `koff` or `kon` loss spikes:* audit the 42 `koff` and 26 `kon` rows in `binding_and_stability_cls{1,2}.parquet` for unit/order-of-magnitude curation errors (`1/min` mislabeled as `1/s`, etc.) before letting them pull gradients!

---

### Phase 3 (`P3`): Context-Preserving, Delivery-Gated Presentation Supply for T-Cell Immunogenicity

#### Current Problem (Verified Live Bug!)
- In `models/presto.py:4789-4793`, when `tcell_register_aligned_supply=True` computes `pooled_pres` for `tcell_staged_head`, it executes:
  ```python
  nf_row = replace(row, endpoint="elution_observation", context=Context())
  ```
  **wiping out `row.context` completely!**
  - Result 1: APC perturbations on T-cell assays (`B2M KO`, `CIITA KO`, `TAP1/2 KO`, `IFNG`) are erased from `pooled_pres`.
  - Result 2: Antigen **delivery** (`peptide` pulsing vs `endogenous` / `whole_protein` / `mRNA` / `viral` / `preformed_pmhc`) is ignored — synthetic peptide-pulsed assays (which completely bypass endogenous cleavage/TAP/cathepsin processing!) get the exact same `elut_weight` on `pooled_pres` as endogenous/whole-protein assays!
  - Result 3: `TCellStagedHead` splits `pmhc_supply` into `[bind, stab, full_pres]` where `full_pres` already includes `bind + stab`, creating collinearity between `bind` and `full_pres`.

#### Target Design (`models/presto.py` + `models/tcell_assay.py`)
1. **Preserve biological APC context** when evaluating `pooled_pres` for T-cell rows (`nf_row = replace(row, endpoint="elution_observation")` — keep `interventions`, `cell_type`, `cytokines`, `expression`, `species`, strip only T-cell-only track metadata!).
2. **Decompose supply cleanly into orthogonal components** (zero collinearity):
   - `pooled_aff` (detached binding free energy)
   - `pooled_stab` (detached kinetic stability `half_life`)
   - `pooled_proc_and_edit` (detached **pure processing + APC + chaperone editing** = `Pres - aff_term - stab_term`, NOT redundant `Pres`!)
3. **Delivery-gated supply routing (`TCellStagedHead`):**
   - Parse `delivery` from `TCellTrack.delivery` / `Context` into 3 biological modes:
     - `preformed_pmhc` (multimer/tetramer): `g_proc = 0` (exact zero processing weight, pure `aff + stab + TCR`!).
     - `exogenous_peptide` (peptide-pulsed PBMC/APC): `g_proc = small learnable gate ∈ [0, 1]` (reflecting exogenous exchange / serum stability, bypassing cytosolic proteasome/TAP).
     - `endogenous_or_protein` (whole protein, lysate, viral, mRNA, tumor/neoantigen, unknown-endogenous): `g_proc = full learnable positive weight` (processing + APC state directly modulates T-cell supply!).
4. **Verify T-cell `bio_priors`:** Under `B2M KO` on endogenous `CD8+` T-cell assay, `pooled_proc_and_edit` now drops cleanly — while `preformed_pmhc` tetramer binding is automatically spared!

#### Phase 3 Validation Experiment
- `P3_A0`: Control (`Context()`-stripped `pooled_pres`, single delivery-agnostic slope).
- `P3_A1`: Context-preserving orthogonal supply (`pooled_aff`, `pooled_stab`, `pooled_proc_and_edit`) + delivery-gated `g_proc`.
- **Pass Gate:** Improve `CD8+` and `CD4+` `Recog` AUROC on **endogenous/whole-protein** T-cell val slice (`≥ +0.010`), maintain or improve overall `CD8+`/`CD4+` `Recog` & `Track` AUROC, and verify `B2M KO` / `CIITA KO` / `TAP1 KO` T-cell biological probes pass with `preformed_pmhc` properly spared.
- **Failure-Diagnosis Followup:**
  - *If peptide-pulsed T-cell AUROC drops:* audit how `delivery` is populated across IEDB/CEDAR `tcell_response` rows (how many are `"unknown"` vs `"peptide"` vs `"whole_protein"`?) — if `"unknown"` is heavily mixed, give `"unknown"` its own learned gate rather than lumping it with `"endogenous"`.

---

### Phase 4 (`P4`): Unified `TCRBulgeSurface` Shared Between `tcell_response` and Paired `tcr_binding` / `tcr_response`

#### Current Problem
- `corpus_receipt.json` revealed that **`29,725` VDJdb + McPAS rows** (`24,348 + 3,150` Cls I, `2,174 + 53` Cls II) are currently ingested as `tcell_response` without exploiting their paired `CDR3α` / `CDR3β` sequences!
- Meanwhile, `tcr_binding` and `tcr_response` in `models/presto.py` bypass `tcell_staged_head` and route through generic linear `self.heads` on concatenated `[h_r, tcr_a, tcr_b]` — sharing **nothing** with `tcell_staged_head`'s TCR-facing bulge representation (`P4..PΩ-2` Cls I, `P2,P3,P5,P8` Cls II + `phys8` + `human_thymic_index_v1.npz`).

#### Target Design (`models/tcr_surface.py:SharedTCRBulgeSurface`)
1. **Shared per-position bulge representation** (from register-aligned peptide tokens + groove helix context):
   - Extract TCR-facing peptide residue tokens `B ∈ R^{L_bulge × d_model}` (`P4..PΩ-2` for Cls I; `P2, P3, P5, P8` for Cls II) + MHC α1/α2 (or α1/β1) TCR-contacting helix tokens (`IMGT` solvent-facing helix top positions) + `phys8` + `thymic_vec`.
   - Shared `bulge_trunk` produces per-position bulge descriptors `Z_bulge ∈ R^{L_bulge × d_tcr}` and pooled `z_bulge_pool ∈ R^{d_tcr}`.
2. **Two heads reading the exact same `Z_bulge`:**
   - **Repertoire-marginalized head (`tcell_response`, no TCR sequence):** `z_bulge_pool + thymic_vec → tcr_bulge_propensity` (exactly `TCellStagedHead`'s repertoire integral, now enriched by paired-TCR supervision on `Z_bulge`!).
   - **Paired-TCR cross-attention head (`tcr_binding` / `tcr_response`, with `CDR3α` and/or `CDR3β`):**
     - `CDR3α` and `CDR3β` token sequences (encoded by the shared sequence encoder + chain-segment embedding) cross-attend directly to `Z_bulge` (peptide bulge + MHC helix top)!
     - For `tcr_binding` (multimer/SPR): `score = pmhc_supply(aff, stab) + tcr_pmhc_match(CDR3α/β, Z_bulge)`.
     - For `tcr_response` (cellular activation with known TCR): adds delivery-gated `proc_and_edit` + coreceptor + assay track offset.
3. **Data ingestion upgrade (`data/corpus_builder.py`):**
   - Preserve paired `tcr_a`/`tcr_b` from `hitlist 2.81.0` `vdjdb` / `mcpas` as `tcr_binding` (with epitope-matched & TCR-shuffled negatives using strict embargo!), while keeping peptide-level `tcell_response` for IEDB/CEDAR.

#### Phase 4 Validation Experiment
- `P4_A0`: Control (VDJdb/McPAS as peptide-level `tcell_response`, no paired TCR).
- `P4_A1`: `SharedTCRBulgeSurface` with paired `tcr_binding` (with TCR-swap + peptide-swap negatives) co-trained alongside `tcell_response`.
- **Pass Gate:** Strong held-out paired `tcr_binding` AUROC (both seen-epitope unseen-TCR AND unseen-epitope splits!) AND neutral-to-positive transfer (`≥ 0.0`) onto `CD8+`/`CD4+` `tcell_response` `Recog` AUROC.
- **Failure-Diagnosis Followup:**
  - *If VDJdb epitope skew (e.g., GILGFVFTL / NLVPMVATV / YLQPRTFLL dominating 50%+ of rows) distorts `Z_bulge`:* apply inverse-sqrt per-epitope sampling cap (`max_weight ∝ 1/sqrt(n_epitope)`) and verify `CD8+` `Recog` on unseen epitopes!

---

### Phase 5 (`P5`): Consolidated `AntigenProcessingBackbone` + Non-MS Cleavage Anchors

#### Current Problem
- `2.32M` parameters (`18%` of Presto!) sit across **5 overlapping processing modules** that all ingest peptide + 15-aa flanks + `APCState` and sum additive logits:
  - `elution_shared` (`883k`)
  - `elution_junction` (`800k`)
  - `context_fusion` (`469k`)
  - `elution_processing` (`400k`)
  - `elution_flank_cnn` (`173k`)
- Splitting processing across 5 parallel modules fragments gradients, inflates memory/compute during 1:12 OTF & HNM scoring, and makes it impossible to inspect *why* a peptide failed processing (N-terminal cleavage vs C-terminal cleavage vs internal destruction vs TAP/ERAP/DM loading).

#### Target Design (`models/processing_backbone.py:UnifiedAntigenProcessing`)
Replace all 5 modules with **one clean, mechanistic, `~950k`-param backbone** (saving `~1.37M` params and cutting OTF/HNM forward latency!):
1. **Input window:** `[flank_n (up to 15 aa), peptide, flank_c (up to 15 aa)]` with exact boundary positional indicators (`rel_to_N`, `rel_to_C`, `is_protein_Nterm`, `is_protein_Cterm`, `flank_known_mask`).
2. **APC-conditioned FiLM Conv/Local-Attention Trunk (`d=128`, 3 dilated depthwise-separable Conv1d blocks, receptive field `±15 aa`):**
   - Modulated via FiLM `(γ, β)` from `HarmonizedAPCState` (capturing `PSMB8/9/10` immunoproteasome, `ERAP1/2`, `CTSS/L`, `TAP1/2`, `B2M`, `CIITA`, `HLA-DM/DO`, `IFNG` cleanly in one place!).
   - Preserves **exact `0.0` gradient bleed** from `APCState` / `processing` into `encoder` and pMHC binding heads!
3. **Explicit mechanistic sub-heads (class-specific I vs II):**
   - `s_n_cleave`: N-terminal junction (`flank_n[-6:] | pep[:4]`) — proteasome/ERAP (Cls I) or endosomal cathepsin (Cls II); automatically uses `is_protein_Nterm` shortcut.
   - `s_c_cleave`: C-terminal junction (`pep[-4:] | flank_c[:6]`) — proteasome chymotrypsin/trypsin/caspase-like cleavage (Cls I) or cathepsin (Cls II).
   - `s_internal_survive`: negative pooled internal-cleavage hazard across interior peptide residues.
   - `s_transport_load`: TAP/PLC/HLA-DM transport & length-compatibility conditioned on `APCState` + `source_abundance` (strictly monotone via `softplus` on expression!).
   - Total processing score: `s_proc = s_n_cleave + s_c_cleave + s_internal_survive + s_transport_load + apc_yield_shift`.
4. **Non-MS Cleavage Anchors:**
   - Wire `proteasome_observation` (in vitro 20S constitutive/immunoproteasome digestion & MAPP/degradomics from `hitlist 2.81.0` `other_assays.parquet`) directly into `s_n_cleave + s_c_cleave + s_internal_survive` (bypassing `s_transport_load`, binding, and `ms_response`!).

#### Phase 5 Validation Experiment
- `P5_A0`: Control (legacy 5-module processing, `2.32M` params).
- `P5_A1`: `UnifiedAntigenProcessing` (`~950k` params, MS elution only).
- `P5_A2`: `UnifiedAntigenProcessing` + non-MS proteasome/degradomics supervision on `s_n_cleave + s_c_cleave + s_internal_survive`.
- **Pass Gate:** Match or beat `P5_A0` on `RM Proc I / II` AUROC (`≥ 0.755` I / `≥ 0.795` II), `APC I / II` AUROC, and Class I/II `1:99` & `1:999` PPV — while **cutting processing params by >55% and speeding up `s/step` by ≥15%**, and keeping 9/9 `bio_priors` passing!
- **Failure-Diagnosis Followup:**
  - *If `RM Proc I` or `APC I` drops:* check whether `elution_shared`'s global sequence-level `source_protein` / `cell_type` features were lost in local-window Conv1d → restore explicit global peptide composition + `HarmonizedAPCState` residual skip into `s_transport_load`.
  - *If `1:999` tail drops:* inspect cleavage-boundary AUROC on `N-term` vs `C-term` vs `flank-masked` subsets separately to see which sub-head underfit.

---

### Phase 6 (`P6`): Real `bulk_proteomics` MS-Flyability Anchor + `specimen_lineage` Weighting + Causal Cross-Endpoint Synthetic Negatives

#### Current Problem
- `ms_response_elution_l2 = 0.05` shrinks `ms_response` to `~0`, leaving `Pres == MS_Obs` to 4 decimal places — so `ms_response` cannot subtract real LC-MS/MS ionization, Cys-alkylation, hydrophobicity, or fragmentation bias out of MS elution positives!
- `hitlist 2.81.0` already ships `bulk_proteomics.parquet` (**2.27M MHC-free peptides**) AND `specimen_lineage` covering **81.52% (`4.84M / 5.94M`)** of human MS rows (so cross-study pooled reanalyses like `PASS01473 ↔ PXD004023 & PXD006939` can stop double-counting the exact same donor!).
- Furthermore, we do **not** yet generate **causally supported cross-endpoint synthetic negatives** (verified non-binders `IC50 > 50,000 nM` or `qualitative_binding = 0` on single-allele assays → `Pres = 0` and allele-restricted `tcell_response = 0`).

#### Target Design
1. **MHC-Free MS-Flyability Supervision (`bulk_observation`):**
   - Ingest `hitlist 2.81.0`'s `bulk_proteomics.parquet` (embargo-filtered against VAL/sealed TEST, paired with same-protein tryptic/non-detected decoy peptides!) as `endpoint = "bulk_observation"` (routes strictly through `digest + ms_response + ms_assay`, **exact `0.0` gradient** into binding, stability, or MHC processing!).
   - Relax `ms_response_elution_l2` from `0.05` → `0.005` once `bulk_observation` anchors `ms_response` — verify that `Pres` and `MS_Obs` **now meaningfully diverge** (with `Pres` ranking non-flyable Cysteine-rich / low-charge peptides *higher* than `MS_Obs` and matching purified `IC50`/`half_life` better!).
2. **`specimen_lineage` Donor Deduplication / Weighting:**
   - Propagate `specimen_lineage` entity/context IDs from `hitlist 2.81.0` into MS parquet shards; downweight duplicate `(peptide, lineage_entity, mhc_class)` observations across pooled reanalyses (`w = 1 / n_reanalyses`) so over-reanalyzed cell lines (e.g., JY, B721.221, HeLa) don't drown rare tissue/donor cohorts.
3. **Causally Supported Cross-Endpoint Synthetic Negatives (Opt-in Ablation):**
   - Strictly one-way, biologically valid implications ONLY:
     - Single-allele severe non-binder (`IC50/Kd > 20,000 nM` or `qualitative_binding = 0`, single resolved allele) → soft negative (`y=0`, weight `0.25`) for `elution_observation` (`Pres`) and allele-restricted `tcell_response` (strictly skipping `preformed_pmhc` and any `(pep, allele)` observed as positive in MS or T-cell).
   - **Never** impute `tcell=0 → non-binder` or `MS=0 → non-binder`.

#### Phase 6 Validation Experiment
- `P6_A0`: Control (`ms_response_elution_l2=0.05`, no `bulk_proteomics`, no lineage reweighting, no cross-endpoint negatives).
- `P6_A1`: `+ bulk_proteomics` (`bulk_observation`, `ms_response_elution_l2=0.005`) + `specimen_lineage` reweighting.
- `P6_A2`: `P6_A1` + causal cross-endpoint negatives (`non-binder → Pres=0 / T-cell=0`, `w=0.25`) + `SyntheticNegativeLayerer` (`B3` pocket-scrambled + `X1` cross-class swap on `cosine_decay` `avg_fraction=0.10`).
- **Pass Gate:**
  - `bulk_observation` held-out flyability AUROC `> 0.80`;
  - `Pres` vs `MS_Obs` gap on Cys-containing / low-flyability peptides matches biophysical expectation (higher `Pres` relative to `MS_Obs` on Cys peptides, **and** `MS_Obs` improves on MS `1:99 / 1:999` while `Pres` improves correlation with non-MS purified `IC50`/`T-cell`!);
  - Zero regression on exact `IC50` RMSE / Spearman.
- **Failure-Diagnosis Followup:**
  - *If `bulk_proteomics` (tryptic peptides ending in `K/R`!) teaches `ms_response` a spurious `C-term K/R` bias that hurts HLA-A*03 / A*11 / B*27 elution:* inspect `ms_response` score by C-terminal AA (`K/R` vs `L/V/Y/F`)! Fix by explicitly routing `C-term K/R` tryptic cleavage into the **`digest` sub-head** (active ONLY on `bulk_observation` with `enzyme=trypsin`), keeping `ms_response` strictly for enzyme-independent LC-MS/MS ionization & fragmentation! *(Classic catch — worth building into the `bulk_observation` contract from day 1!)*

---

## 2.5 Explicit SoTA Gap-Closure Matrix & Added Plan Items (Updated 2026-12-08)

Auditing the per-allele and per-metric held-out validation errors of `Presto v4.9 / v4.10` and `v5.0 V0 @ step 500` against **NetMHCpan 4.2**, **NetMHCIIpan 4.3**, **MHCflurry 2.3**, and **NetMHCstabpan 1.0** shows that Phases `P1–P6` already address *part* of the four remaining SoTA gaps, but **concrete items were missing** and are now added explicitly to the roadmap (`P2.5`, `P5.5`, `P6.5`, and `P7`):

| # | SoTA Gap (Matched Held-Out Panel) | Empirical Root Cause (Per-Allele / Metric Audit) | Already Covered in `P1–P7` | **NEW Additions Added to Plan** |
|---|---|---|---|---|
| **G1** | **Class II `1:99` PPV** (`0.400–0.408` best Presto vs `0.4333` NetMHCIIpan 4.3; `-0.025`) | Presto already **beats** NetMHCIIpan 4.3 on 3/5 `HLA-DR` alleles (`DRB1*01:02 +0.133`, `DRB1*12:01 +0.133`, `DRB4*01:03 +0.133`). The entire deficit comes from **(a) HLA-DP/DQ under-learning** (`DPA1*02:01/DPB1*01:01`: `0.000` vs `0.200`, `Aff=0.067`; `DQA1*02:01/DQB1*02:02`: `0.267` vs `0.400`, `Aff=0.067`; `DPA1*02:01/DPB1*11:01`: `0.733` vs `0.800`) and **(b) `Pres` override on `HLA-DRB3*02:02`** (`Aff=0.933` ties NetMHCIIpan `0.933`, but `Pres` drops `-0.133` to `0.800`). | `P1` (`UnifiedPocketBilinearBasis` shares 1.2M MS DP/DQ pocket factors into `Aff`, active in `V1–V4`); `P5` (`UnifiedAntigenProcessing`). | **`G1a` (`P2.5`):** Class II **locus-balanced sampling** (`HLA-DP` / `HLA-DQ` / `DRB3/4/5` upsampling in elution + binding so `DRB1` doesn't starve `DP`/`DQ`).<br>**`G1b` (`P2.5`):** Tighten **Class II `Pres` binding-gate coupling** (audit & cap processing/residual override when `Aff` is decisive so `DRB3*02:02` keeps `0.933` inside `Pres`).<br>**`G1c` (`P2.5`):** Explicit **Class II PFR (`P-2, P-1, P10, P11`) pocket-flank contacts** into `UnifiedPocketBilinearBasis` (matching NetMHCIIpan 4.3's PFR + context encoding). |
| **G2** | **Class I `1:999` PPV** (`0.2166` `C4` vs `0.2288` NetMHCpan 4.2 / `0.2321` MHCflurry 2.3; `-0.012` to `-0.015`) | `C4` already **ties or beats NetMHCpan 4.2 on 8/10 alleles** (wins `B*57:01 +0.056`, exact ties on 7 alleles). 100% of the gap to NetMHCpan is **2 alleles**: `HLA-B*13:01` (`0.222` vs `0.333`, `Aff=0.056`) and `HLA-A*33:01` (`0.400` vs `0.467` / Flurry `0.600`). Remaining gap to 20-net MHCflurry 2.3 reflects `1:12` OTF decoy depth vs `1:999` eval, no extreme-tail ranking loss, and naive logit-space ensembling (`v4.10-Ens3` dropped `0.2166 → 0.1924` by mixing `#186` and nonlinear logit scales). | `P1` (`UnifiedPocketBilinearBasis` MS→binding transfer for `B*13:01`); `V3`/`P6` (**causal non-binders** `C1a`/`C2` replacing PU-poisoned blind HNM); `P7` multi-seed ensemble. | **`G2a` (`P5.5`):** **Deeper OTF decoy ratio (`1:24–1:48`) + per-allele extreme-tail ranking loss** (`TopPush` / `ListNet` over OTF decoys), made cheap by `P5` (`-55%` processing cost) + VRAM-aware microbatching.<br>**`G2b` (`P5.5`):** **Inverse-power per-allele sampling (`1 / n_allele^α`, `α ∈ [0.3, 0.5]`)** in Class I elution so dominant `A*02:01` doesn't crowd out `B*13:01` / `A*33:01`.<br>**`G2c` (`P7`):** **Per-allele proteome-`%Rank` calibrated ensembling** (50k–100k proteome calibration background + rank/probability averaging across 3–5 clean seeds instead of raw logit averaging). |
| **G3** | **Exact `IC50` Class II ρ** (`0.590` `#186` / `0.622` nonlin vs `0.7705*` NetMHCIIpan 4.3) | Part of `0.7705*` reflects NetMHCIIpan 4.3 training overlap on pre-2016 `HLA-DR` (`n=1,154`), whereas Presto's VAL is strictly embargoed (`0` exact/8-mer/Hamming≤1). Real Presto gaps: (i) `#186` rigid 1D calibration trades `-0.026` to `-0.031` ρ vs nonlinear (`0.591` vs `0.622`); (ii) Class II 15-mer register-alignment ambiguity across 7+ sliding 9-mer cores; (iii) low Class II binding weight vs 4.9M MS rows + weak DP/DQ binding transfer. | `P1` (`UnifiedPocketBilinearBasis` MS→binding transfer); `P2` (`PMHCBiophysicsCore` `kon`/`koff` coupling). | **`G3a` (`P2.5`):** Run **Class II `IC50` error-decomposition diagnostic** on saved `.npz` (within-allele vs pooled ρ, DR vs DP/DQ, register entropy vs residual, length buckets) + construct a **post-2016 comparator-clean Class II IC50 slice**.<br>**`G3b` (`P2.5`):** **Assay-aware calibrated `#186` monotone head** (small positive per-assay-family slope/offset on shared physical `ΔG`, recovering the `-0.03` Spearman loss without losing `#186`'s `1:999` & RMSE gains).<br>**`G3c` (`P2.5`):** **Class II register-sharpening & PFR-coupled binding** (temperature-annealed register pooling + `P-2..P11` flank contacts + higher Class II binding stratum weight & within-allele ranking loss). |
| **G4** | **Purified `half_life` Class I ρ** (`0.548` `V0@500`, `0.580` `C2`; **`Pearson = 0.712`** already matches NetMHCstabpan 1.0's `~0.65–0.70` 5-fold CV PCC!) | `Pearson = 0.712` vs `Spearman = 0.580` proves global dynamic range is already strong, while **mid-range (`5–120 min`) within-allele rank ordering** lags because `half_life` currently uses MSE/Huber only (no pairwise ranking loss!), represents only `0.37%` (`21.9k`) of corpus rows, and previously lacked `kon`/`koff` coupling + temperature/method offsets. | `P1` (shared pocket basis); `P2` (`PMHCBiophysicsCore` `t1/2 = ln 2 / koff`, `Kd = koff / kon`, soft vs hard cooperativity, temperature/method offsets — active in `V1–V4`!); `V3` (`C2` causal `half_life <= 5 min` negatives). | **`G4a` (`P2.5`):** Add **within-allele pairwise ranking loss on `half_life`** (matching `IC50`'s `ranking_weight=0.55`) to lift mid-range Spearman (`5–120 min`) directly.<br>**`G4b` (`P2.5`):** Upweight **`half_life` sampling stratum** (`2–3×` vs current `0.37%` share) alongside `PMHCBiophysicsCore` temperature/method assay offsets.<br>**`G4c` (Reporting):** Report **both `Pearson` (`0.712`) and `Spearman` (`0.580`) + within-allele mean ρ + `>=60 min` AUROC** on the embargoed split. |

> **v5.1 Biophysical & Systems Upgrades (Added 2026-12-09):**
> 1. **Data-Driven Full-Spectrum Peptide Length Modeling (Zero Arbitrary Length Cutoffs):**
>    - Keep **all valid peptide lengths present in the data** (`data/corpus_builder.py` remove `<=25`/`<=40` drops; sanity guard `5..60` AA only).
>    - Replace hardcoded OTF decoy ranges (`8..15`, `13..19`, `11..30`) with a **data-derived 3-component mixture** computed automatically from the loaded training corpus: **~35% exact parent-length ($L = L_{\text{pos}}$)** + **~45% tempered empirical distribution $q_\tau(L \mid c) \propto (P_{\text{data}}(L \mid c) + \epsilon)^\tau$ ($\tau \approx 0.5$)** + **~20% union-support cross-length negatives** ($[L_{\min}^{\text{all}}, L_{\max}^{\text{all}}]$).
>    - Replace the hardcoded 7-bin `len_u` clamp `(pep_len - 8).clamp(0, 6)` in `models/imgt_groove.py` with a **continuous RBF/spline basis in $\log L$**, add **dual bulge + N/C overhang Class I registers** (separating broad intrinsic MHC-I binding like `HLA-A*11:01` up to 25-mer from `ERAP1/2`/`TAP` length narrowing), and score Class II `< 9`-mer smoothly as structural non-binders instead of raising `ValueError`.
> 2. **Non-Equilibrium PLC Kinetic Proofreading (Separate $k_{\text{on}}$ vs $k_{\text{off}}$ in Elution):**
>    - Feed physics-coupled intrinsic $-\log_{10} k_{\text{off}}^{\text{int}}$ into **Class II elution** (currently Class I only in `models/presto.py`) so HLA-DM kinetic editing has a direct stability channel.
>    - Modulate $-\log_{10} k_{\text{off}}$ vs $\log_{10} k_{\text{on}}$ weighting inside elution by `APCState` chaperone state (`tapasin`, `TAPBPR`, `HLA-DM`, `HLA-DO`) and allele dependence, directly capturing non-equilibrium editing vs. unedited capture under KO.
> 3. **Training Throughput & Startup Systems Upgrades:**
>    - **Already landed (`356c2ed4`+):** continuous register-work-budgeted bucketed microbatching (`pack_microbatch_indices`), 1-step worst-case VRAM probe (`probe_micro_batch_max_rows`), `0.75×` OOM backoff, per-window VRAM peak logging, CPU/RAM/OpenMP auto-budgeting, and exact step-0 v4→v5 warm-start weight transfer (`assay_layer.decoder -> biophysics_core.koff_head` + `direct_pocket_bilinear -> unified_pocket_bilinear`).
>    - **Next systems wave:** **`#2` `torch.compile`** on hot submodules (`encoder` + `UnifiedPocketBilinearBasis` + `UnifiedAntigenProcessing`) with coarse length-bucket padding (`16, 24, 32, 48, 64, 80`) or `dynamic=True`; **`#4` optional encoder activation checkpointing** for `<=24 GB` GPUs; **`#7` cached serialized `ObservationIndex` + pool index arrays** on Modal Volume (cutting cold start from ~10 min to ~20 s).

---

## 3. Execution Schedule & Dependency Graph

```mermaid
flowchart LR
    V50P12["v5.0 Phase 1+2 Running Now (V0..V4: P1 + P2 + Causal Negs + Quant APC)"] --> P25
    P25["Phase 2.5 (SoTA Gap Closure): G1a-c Class II DP/DQ & PFR + G3a-c Calibrated #186/IC50 II + G4a-b half_life Ranking"] --> P3
    P3["Phase 3: Context-Preserving Delivery-Gated T-Cell Supply"] --> P4["Phase 4: Shared TCRBulgeSurface (tcell + paired VDJdb/McPAS)"]
    P4 --> P5["Phase 5: Consolidated AntigenProcessingBackbone + Degradomics"]
    P5 --> P55["Phase 5.5 (Class I 1:999 Closure): G2a-b 1:24-48 OTF + Top-Tail Ranking + Allele Balancing"]
    P55 --> P6["Phase 6: bulk_proteomics (digest vs ms_response) + lineage + v5.1 Long Cls I"]
    P6 --> V50["Phase 7: Integrated Presto v5.0 Full Scale-Up & G2c %Rank Multi-Seed Ensemble"]
```

### Immediate Next Actions (While `v5.0 Phase 1+2` Trains on Colab A100)
1. **Monitor `v5.0 Phase 1+2` (`V0..V4`)** through completion and measure how much of **G1–G4** closes directly from `P1` (`UnifiedPocketBilinearBasis`), `P2` (`PMHCBiophysicsCore` hard vs soft), `V3` (causal non-binders), and `V4` (quant APC contrasts).
2. **Run `G3a` Class II `IC50` + `G4` `half_life` offline error-decomposition diagnostic** on existing `v4.9 / v4.10` `.npz` predictions (zero GPU cost) so `Phase 2.5` targets the exact bottleneck.
3. **Implement `Phase 2.5` (`G1a–c`, `G3b–c`, `G4a–b`)** once `V0..V4` identifies the winning `P1+P2` base arm, then proceed cleanly through `P3 → P4 → P5 → P5.5 → P6 → P7`.
