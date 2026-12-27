# Mechanistic Class-I ERAP1/ERAP2 Sequential Trimming & MHC-Capture Module (`#280`)

**Date:** 2026-12-27  
**Issue:** [pirl-unc/presto#280](https://github.com/pirl-unc/presto/issues/280)  
**Branch:** `feat/v15-runner-proteome-expression-and-indirect-eval`  
**Activation Contract:** Strictly opt-in single-factor flag `PrestoV8Config.use_mechanistic_erap_module: bool = False` (`--use-mechanistic-erap-module` in `scripts/runplz_presto_v6.py`) so baseline Anchor `I0` remains 100% invariant and `#280` can be cleanly Tier-1 ablated.

---

## 1. Live `v15` (`SCHEMA_VERSION = 6`) ERAP Data Verified Before Coding

Direct inspection of `~/.hitlist/releases/v15`:
- `stamatakis_2021_erap1_allotypes`: `39,024` exact `log2_fold_change` pairs across **all 10 human ERAP1 coding haplotypes (`hap1`..`hap10`)** at two enzyme concentrations (`low_100nm` = `0.1 uM`, `high_300nm` = `0.3 uM`) vs. `no_enzyme_control`.
- `stamatakis_2020_erap1_erap2_irap`: `18,890` pairs across purified `ERAP1`, `ERAP2`, `ERAP1+ERAP2`, and `IRAP` (`LNPEP`) vs. `no_enzyme_control`.
- `a375_2025_erap1_ko_inh` (`235,944`), `shapiro_2025_hap1` (`201,573`), `chen_2020_b51_erap1_kd` (`21,358` held-out validation `HLA-B*51:01` `P2-Pro` vs. `P2-Ala`), `temponeras_2022_erap2i` (`14,760` DG011A), `sanz_bravo_2018b_erap2_oe` (`16,506` `HLA-A*29:02` ±ERAP2), `tsao_2024_erap_hlae` (PRM AQUA ERAP1/ERAP2/double KO), and `75,514` direct in-vitro ERAP processing rows (`48,170` with exact synthetic `precursor_peptide` N-flanks).
- Verified `data/biology_sequences.json["ERAP1"]` (`len=948`) matches canonical **Hap2** (`56:E, 127:R, 276:I, 346:G, 349:M, 528:K, 575:D, 725:R, 730:Q`) and `_segment_sequence(..., max_len=512)` preserves all 948 aa in 2 non-truncating chunks `(0..474, 474..948)`.

---

## 2. Implementation Plan

### Step 2 — Sequence-Resolved ERAP1 Haplotypes (`Hap1–Hap10`) & Context Extraction
- **`data/biology_sequences.py`:**
  - Add Ombrello (2015) / Hutchinson & Stamatakis (2021) 9-site coding haplotype definitions (`ERAP1_POLYMORPHIC_POSITIONS = (56, 127, 276, 346, 349, 528, 575, 725, 730)`) for `erap1_hap1`..`erap1_hap10` relative to verified 948-aa `ERAP1` (`Hap2`), plus `resolve_erap1_haplotype_sequence(token)` and `extract_erap1_polymorphic_residues(seq)`.
  - Support `erap1_hap1`..`erap1_hap10` and `erap1_erap2` in `resolve_enzyme_sequences` and `resolve_gene_sequences_offline`.
- **`data/biological_context.py`:**
  - Detect `erap1_hap1`..`erap1_hap10`, `erap1_erap2`, and enzyme concentrations (`100nm`/`300nm`) in `infer_processing_enzyme` / `extract_sample_biology`.
- **`data/corpus_loader.py`:**
  - Preserve distinct `erap1_hap1`..`erap1_hap10` enzyme identities and `100nm`/`300nm` concentration on `stamatakis_2021_erap1_allotypes` contrasts (`erap_allotype`), and `erap1_erap2` on `stamatakis2020_erap1_erap2`.

### Step 3 — Differentiable `MechanisticERAPModule` (`models/erap_kinetics.py`)
Plain-English biologist-friendly naming throughout (never `"flux"`):
- **Per-step trimming rate $\lambda_e(s_k)$** across $k = 0 \dots K_{\max}$ ($K_{\max}=8$, reading full upstream `source_n[-8:] + peptide` in parallel):
  - Inputs per step: $(P_1, P_2, P_3, P_{n-1}, P_n, \text{body summary}, |s_k|, z_e)$ where $z_e$ combines enzyme sequence embedding + the 9 ERAP1 active-site/hinge/cavity residues extracted directly from the actual protein sequence (zero haplotype-ID lookup table!).
  - **Hard biophysical $X\text{–Pro}$ stop gate:** $P_2(s_k) = \text{Pro} \Rightarrow \text{gate} = 10^{-4}$ (halting upstream trimming at $X\text{–Pro}$ and shielding mature $P_2=\text{Pro}$ epitopes from over-trimming).
  - **Separate learnable enzyme-specific length-ruler curves $g_e(|s_k|)$** (ERAP1 initialized with sharp shutoff at $|s| \le 9$; ERAP2 distinct curve for short & basic `Arg/Lys` substrates; IRAP separate curve).
- **Two-sided kinetics:**
  - **Epitope generation ($P_{\text{gen}}$):** Vectorized `torch.cumprod` over upstream steps $j = 1 \dots k$ with competing clearance $\gamma_{\text{clear}}$, weighted over available precursor extension lengths ($k_{\text{exact}}$ on synthetic cell-free digests; learned supply distribution $w_k$ on cellular peptides; $k=0$ only when `n_terminus=True`).
  - **Over-trimming survival against MHC-I capture ($P_{\text{survive}}$):**
    $$P_{\text{survive}}(p, m, c) = \frac{k_{\text{bind}}(p, m)}{k_{\text{bind}}(p, m) + c_{\text{ERAP1}}\lambda_{\text{ERAP1}}(p) + c_{\text{ERAP2}}\lambda_{\text{ERAP2}}(p)}$$
    with $\log k_{\text{bind}}(p, m) = a_{\text{bind}}(\text{kd\_center} - \log_{10} K_d) + b_{\text{bind}}$ ($a_{\text{bind}} > 0$).
  - **Cellular activity resolution (`resolve_erap_activities`):** Automatically sets `c_erap2 = 0.0` on mouse host APC/MHC (`Mus musculus`), `0.0` on `ERAP1`/`ERAP2` KO or absent machinery, learned partial knockdown/inhibitor retention on `KD`/`inhibitor`, and `>1.0` on `overexpression`.
  - **Strict Class-I / closed-groove gating:** Cellular presentation delta multiplied by `(1 - open_gate) * c_endog` $\Rightarrow$ **exact `0.0`** on Class II alleles (`open_gate == 1`) and exogenous-peptide assays.

### Step 4 — Wire into `PrestoV8`, `predict_panel()` & Runner CLI
- **`models/presto_v8.py`:**
  - Add `use_mechanistic_erap_module: bool = False` and `erap_max_precursor_ext: int = 8` to `PrestoV8Config`.
  - Wire `self.erap_kinetics` into Stage 2 (cell-free ERAP/IRAP digest readout) and Stage 3 (`c_pres_phys` strictly gated by `(1 - c_open_gate) * c_endog`).
  - Expose **all already-trained processing enzymes** in `predict_panel()["processing"]` (`irap_trimming`, plus when `use_dual_processing=True`: `cathepsin_s_cleavage`, `cathepsin_l_cleavage`, `cathepsin_b_cleavage`, `cathepsin_d_cleavage`, `legumain_cleavage`) AND when `use_mechanistic_erap_module=True`: `erap1_trimming_rate`, `erap2_trimming_rate`, `erap1_epitope_generation`, `erap2_epitope_generation`, `erap_epitope_generation`, `erap_overtrimming_survival`, `erap1_ko_presentation_delta`, `erap2_ko_presentation_delta`.
- **`scripts/runplz_presto_v6.py`:** Add `--use-mechanistic-erap-module` CLI flag wired cleanly into `PrestoV8Config`.

### Step 5 & 6 — Biophysical Invariant Tests, Live `v15` ERAP Contrast Verification & Clean Commit
- Add `tests/test_mechanistic_erap_module.py` proving:
  1. All 10 ERAP1 haplotypes (`Hap1..Hap10`) resolve to distinct 948-aa sequences with exact 9-position residues.
  2. $X\text{–Pro}$ gate suppresses trimming rate by `~10,000×` (blocks upstream `X-Pro` precursor generation AND shields mature `P2-Pro` peptides).
  3. **Exact `0.0`** ERAP1/ERAP2 KO presentation delta on Class II alleles and exogenous-peptide assays, vs. non-zero allele- & affinity-dependent delta on endogenous Class I.
  4. Stronger MHC-I affinity monotonically increases `erap_overtrimming_survival`.
  5. Mouse host natively sets `c_erap2 = 0.0` (exact zero `erap2_ko` delta vs. non-zero on human).
  6. Positive finite gradients into `erap_kinetics` from cellular ERAP1/ERAP2 KO contrasts, `stamatakis_2021_erap1_allotypes`, and in-vitro digests; 100% invariance when `use_mechanistic_erap_module=False`.
  7. Live `v15` end-to-end check on real `chen_2020_b51_erap1_kd`, `stamatakis_2021_erap1_allotypes`, `stamatakis_2020_erap1_erap2_irap`, `sanz_bravo_2018b_erap2_oe`, and `temponeras_2022_erap2i` rows.
