# Synthetic Negative Controls & Biological Counterfactuals

Presto supervises four distinct immunological assay families inside one shared model:
purified pMHC binding (`ic50`, `kd`, `ec50`, `qualitative_binding`), mass-spectrometry
immunopeptidomics (`elution_observation`, `elution_processing_observation`), cellular
T-cell immunogenicity (`tcell_response`, `CD8+` and `CD4+`), and host antigen-processing
perturbation states (`Context.interventions`).

Because each assay observes a different slice of the presentation and recognition cascade,
**there is no single "one-size-fits-all" negative generator.** A background peptide that
teaches proteolytic processing in MS elution (e.g. an affinity-matched non-eluted peptide)
will actively corrupt the binding head if fed into joint BCE without detaching affinity,
and a gene knockout that ablates Class I (`B2M` KO) is a *positive invariance control* for
Class II / `CD4+` recognition.

This document specifies every synthetic negative and biological counterfactual family in
Presto, its gradient-isolation contract, its built-in biological exception guards, and
empirically validated fractions and training schedules.

---

## 1. Universal Safety & Zero-Leakage Rules

Every generator in `data/multi_prior_negatives.py`, `data/binding_negatives.py`,
`data/netmhc_pair_miner.py`, and `data/biological_prior_negatives.py` enforces six
non-negotiable invariants:

1. **Strict TRAIN-only sourcing (`split == "train"`):** Held-out validation and sealed
   canonical test records are never used as parents, pools, or allele/AA distributions.
2. **Upfront embargo filtering (`ProtectedIdentityIndex`):** Every sampled background
   sequence is checked against all held-out validation panels and the sealed test-identity
   list (exact match, shared 8-mer substring, equal-length Hamming-1; `test_accessed = False`).
3. **Positive-overlap exclusion:** Same-protein MS backgrounds are strictly disjoint from
   *all* occurrences of positive peptides on that protein (`|start - pos| >= length`), and
   MHC-swap / binding negatives reject any `(endpoint, peptide, groove)` pair observed as
   positive in training.
4. **Flank, terminus & junction symmetry:** Whenever a positive's flanking sequences are
   unknown, ambiguous, or contain non-canonical residues (`J`/`U`/`X`), its paired
   backgrounds are symmetrically masked so the model cannot cheat on flank-knownness
   metadata.
5. **Gradient-path isolation:**
   - Affinity-matched MS negatives (`PairPool`), cleavage-shift decoys (`N4`), composition
     decoys (`N9`), and allele-less MS rows (`elution_processing_observation`, `N10`) never
     backpropagate into intrinsic pMHC binding (`assay_layer`, `heads.half_life`, pocket
     bilinears).
   - APC KO/OE counterfactuals operate strictly through `HarmonizedAPCState` /
     `SharedProcessingModule` / `TCellStagedHead`, with exact `0.0` gradient bleed into
     `ic50`.
6. **Auditable provenance (never predictive input):** Every synthetic observation stamps
   `provenance={"synthetic": True, "negative_prior": ..., "parent_observation_id": ...}`
   and passes `Observation.validate()`.

---

## 2. Master Taxonomy Across Assay Families

| Assay Family | Prior ID | Name & Code | Target / Label | Supervision Path | What Biological Prior It Encodes |
|---|---|---|---|---|---|
| **MS Elution** | `N1` | Whole-protein disjoint (`multi_prior_negatives.py`) | `0.0` | Joint BCE (`K=6`) | Within-protein positional selection (controls for source protein abundance) |
| **MS Elution** | `N2` | Local disjoint `±150 aa` (`multi_prior_negatives.py`) | `0.0` | Joint BCE (`K=6`) | Local domain/region processing & binding contrast without overlapping positives |
| **MS Elution** | `N3` | Expression-matched proteome (`multi_prior_negatives.py`) | `0.0` | Joint BCE (`K=6`) | Cross-protein proteome background matched on RNA expression decile & species |
| **MS Elution** | `N6` | Length-prior decoy (`multi_prior_negatives.py`) | `0.0` | Joint BCE (`K=6`) | Restores true MHC-I (8–14mer) & MHC-II (11–25mer) peptide-length distributions |
| **MS Elution** | `N8` | MS-detectable non-eluted (`multi_prior_negatives.py`) | `0.0` | Joint BCE (`K=6`) | Real peptides detected in `bulk_proteomics.parquet` (high MS flyability, not MHC-presented) — decorrelates processing from MS detectability |
| **MS Elution** | `N10` | Allele-less processing route (`hitlist_elution_v42_full.py`) | `0.0` / `1.0` | Detached `elution_processing_observation` | Extracts Class I/II cleavage + MS signal from untyped MS datasets (`0.0` binding grad) |
| **MS Elution** | `N4` / `N9` | Cleavage-shift (`±1..3 aa`) & composition-matched decoys | `0.0` | Detached `PairPool` only | Sharpens proteasome/ERAP/cathepsin boundaries & removes AA-composition shortcuts |
| **MS Elution** | `P1`–`P3` | NetMHCpan/IIpan within-2× affinity-matched pairs (`netmhc_pair_miner.py`) | Pairwise (`pos > bg`) | Detached `PairPool` only | Isolates pure processing/loading signal across same-protein (`P1`), cleavage-shift (`P2`), and same-expression-decile (`P3`) binders |
| **MS Elution** | `AS` | Within-class allele swap (`training/allele_swap.py`) | InfoNCE | `allele_swap_loss` | Isolates allele-specific binding motif (`0.0` processing/MS grad) |
| **Purified Binding** | `B1` | Same-species proteome random (`binding_negatives.py`) | `> 20–50k nM` or `0.0` | Right-censored / BCE | MHCflurry-style real-proteome background non-binder floor |
| **Purified Binding** | `B2` | Uniform / empirical AA-dist random (`binding_negatives.py`) | `> 20–50k nM` or `0.0` | Right-censored / BCE | Off-manifold sequence space coverage without distorting exact IC50 slopes |
| **Purified Binding** | `B3` | **IMGT pocket-only scrambled MHC** (`binding_negatives.py`) | `> 20–50k nM` or `0.0` | Right-censored / BCE | Permutes/resamples ONLY the 34 3D peptide-contacting pocket slots while keeping 100% of α-helix/β-sheet framework intact — prevents memorizing "popular" peptides |
| **Purified Binding** | `B4` | Distant real-MHC mismatch (`binding_negatives.py`) | `> 20–50k nM` or `0.0` | Right-censored / BCE | Stays 100% on real MHC manifold by pairing strong binders with low-pocket-identity same-class alleles |
| **Binding / Elution / T-Cell** | `X1` | **Cross-class MHC swap** (`biological_prior_negatives.py`) | `> 20–50k nM` or `0.0` | Right-censored / BCE | Swaps real Class I MHC ↔ real Class II MHC (preserving `CD8`/`CD4` coreceptor on `tcell_response`) |
| **T-Cell (`CD8+`/`CD4+`)** | `CR` | Coreceptor-label swap (`tcell_class_coreceptor`) | `0.0` | Offset-only BCE | Flips `CD8 <-> CD4` on the same MHC (caveat: see Section 5 discordant assay audit) |
| **Elution & T-Cell** | `KO-T1` | **Tier-1 hard pathway ablations** (`biological_prior_negatives.py`) | `0.0` | Cellular / APC route | `B2M` KO → Class I / `CD8+`; `CIITA` KO → Class II / `CD4+`; matched `HLA-A/B/C` KO |
| **Elution & T-Cell** | `KO-T2` | **Tier-2 exception-guarded ablations** (`biological_prior_negatives.py`) | `0.0` (soft weight) | Cellular / APC route | `TAP1/2` KO (TEIPP/signal/HLA-E/pulsed guarded), `NLRC5` KO (`IFNG` guarded), `CD74`/`HLA-DM` KO & inhibitory **`HLA-DO` OE** (`CLIP`/pulsed guarded) |
| **Elution & T-Cell** | `KO-T3` | **Tier-3 invariance / sparing controls** (`biological_prior_negatives.py`) | `1.0` | Cellular / APC route | `B2M` KO spares Class II / `CD4+`; `CIITA` KO spares Class I / `CD8+`; unmatched `HLA` locus spared |

---

## 3. Mass-Spec Elution Negatives (`elution_observation` & `elution_processing_observation`)

### 3.1 Multi-Prior Joint BCE Backgrounds (`K_bce = 6` Uniform Contract)

In the v4.2 full MS corpus (`artifacts/2026-12-01_v42-full-elution/`, built from all
`6,110,210` rows of `hitlist 2.17.0` with `1,705,779` allele-resolved elution positives and
`163,490` allele-less positives), every positive carries an **exact uniform `K = 6`
background group** (`10,234,674` backgrounds) across all 11 subgroups — preventing
subgroup-dependent prior-odds leakage:

- **`N1` (`whole_protein_disjoint`, 2,828,160 rows):** Length-matched non-overlapping
  peptides sampled anywhere else in the same source protein. Controls for source-protein
  expression and subcellular localization.
- **`N2` (`local_disjoint`, 1,404,291 rows):** Length-matched non-overlapping peptides
  within `±150 aa` of the observed site. Controls for local folding domain / disordered
  region biases.
- **`N3` (`expr_matched_proteome`, 3,053,553 rows):** Length-matched peptides drawn from
  other proteins in the same species matched by RNA expression decile (across `60,561`
  expression-indexed genes and `63` loaded proteomes). Forces cross-protein discrimination.
- **`N6` (`length_prior_decoy`, 1,705,779 rows):** Drawn from an off-peak length
  distribution (e.g. 11–14mers / 8mers against 9mer Class I positives) so the model learns
  realistic MHC-I and MHC-II length preferences rather than treating length as uniform.
- **`N8` (`ms_detectable_non_eluted`, 1,242,891 rows):** Drawn from `394,206` verified-flank
  peptides detected in human bulk proteomics (`bulk_proteomics.parquet`) that were never
  observed in MHC elution. Because these peptides are *already* MS-flyable, they prevent
  the processing head from conflating LC-MS/MS ionizability with biological antigen
  processing.

### 3.2 Why Affinity-Matched & Cleavage-Shift Negatives Must Stay in Detached `PairPool`

When a background peptide has predicted binding affinity within `2×` (`|Δ log10 IC50| <= 0.301`)
of the eluted positive (`data/netmhc_pair_miner.py` using live `netMHCpan-4.2` and
`netMHCIIpan-4.3`):
- `same_protein_affinity_2x`: same protein, disjoint, within `2×` predicted IC50 for the
  same allele.
- `cleavage_shift_affinity_2x`: shifted `±1..3 aa` around the positive, within `2×` IC50.
- `expr_matched_affinity_2x`: different protein in the same RNA expression decile, within
  `2×` IC50.

Because both peptides genuinely bind the MHC allele, labeling the background `y = 0` in
**joint elution BCE** would fight the intrinsic affinity head. Instead, these rows carry
`PAIR_KEY = "processing_pair_positive_id"` and train exclusively through `PairPool` +
`pair_loss` with affinity detached — isolating pure processing, cleavage, and loading
selectivity.

### 3.3 Allele-Less MS Observations (`N10`, `elution_processing_observation`)

For the `163,490` MS positives (`101,414` Class I + `62,076` Class II) whose MHC alleles
remain unresolvable even after 5-tier recovery, Presto routes them through
`elution_processing_observation` (`K = 4` backgrounds: `N1`/`N2`/`N3`/`N6`/`N8`), which
supervises the class-specific processing and MS detectability heads with **exact `0.0`
gradient** into `encoder.`, `pmhc_fusion.`, `assay_layer.`, `heads.half_life.`, and pocket
bilinears.

---

## 4. Purified MHC Binding Negatives (`ic50`, `kd`, `ec50`, `qualitative_binding`)

Purified biochemical binding datasets are heavily biased toward tested candidate binders,
leaving vast regions of random sequence space and mismatched MHC-pocket space
unconstrained. `data/binding_negatives.py` provides four complementary non-MS priors:

1. **`B1` (`proteome_random_peptide`):** Random peptides sampled from the same-species
   proteome paired with real MHC alleles (matching MHCflurry 2.0's random-peptide negative
   strategy).
2. **`B2` (`uniform_random_peptide` / `aa_dist_random_peptide`):** Random peptides drawn
   from uniform 20-AA or empirical training amino-acid frequencies across realistic class
   length ranges (Class I: 8–15 aa; Class II: 11–21 aa).
3. **`B3` (`pocket_scrambled_mhc`):** Takes a real strong-binding peptide (`<= 500 nM`) and
   scrambles **only the 34 Class I / 34 Class II 3D IMGT peptide-contacting pocket slots**
   (`canonical_class_pocket_slot_indices`), leaving **100% of conserved α-helix/β-sheet
   framework residues untouched** so `models/imgt_groove.py`'s 202-slot structural alignment
   remains completely intact. Supports three modes:
   - `permute_pockets`: permutes the allele's own pocket residues (preserves AA composition,
     destroys 3D pocket geometry).
   - `empirical_column` *(recommended)*: resamples each pocket slot independently from the
     empirical amino-acid distribution observed at that exact IMGT position across real
     alleles of the same class (stays closest to realistic MHC chemistry).
   - `uniform_pockets`: uniform 20-AA pocket replacement.
4. **`B4` (`distant_mhc_mismatch`):** Pairs a real strong binder with a real same-class MHC
   allele having high pocket Hamming distance (`>= 12` differing contact slots) — stays 100%
   on the real MHC manifold.

### Crucial Target Formulation: Right-Censored `> 20,000–50,000 nM`

For quantitative endpoints (`ic50`, `kd`, `ec50`), synthetic binding negatives MUST use
**right-censored** `qualifier=">"` with a randomized threshold in `[20,000, 50,000] nM`
(never exact `= 50,000 nM`) and be **resampled freshly every epoch/step**. Right-censoring
applies zero gradient once the model predicts weaker than the non-binder floor, preventing
synthetic negatives from flattening calibrated mid-range regression slopes (`10–5,000 nM`).

---

## 5. Cross-Class MHC Swaps (`Class I / CD8+ ↔ Class II / CD4+`)

Implemented in `data/biological_prior_negatives.py` (`generate_cross_class_mhc_swaps`):

- **Class I → Class II (`I_to_II`):** Takes a measured positive Class I observation
  (`ic50 <= 500 nM`, `qualitative_binding = 1`, `elution_observation = 1`, or concordant
  `CD8+` / unknown `tcell_response = 1`), swaps `row.mhc` to a real Class II heterodimer,
  preserves the peptide (and `coreceptor="CD8"` on `tcell_response`), and flips the label
  to negative (`> 20–50k nM` for quantitative binding, `0.0` for binary endpoints).
- **Class II → Class I (`II_to_I`):** Takes a measured positive Class II observation (or
  concordant `CD4+` / unknown `tcell_response = 1`), swaps `row.mhc` to a real Class I
  heavy chain, preserves `coreceptor="CD4"` on `tcell_response`, and flips the label to
  negative.
- **Length-overlap guardrail:** For pure binding and elution endpoints, peptides in the
  `11–13 aa` overlap window (where long Class I overhang ligands and short Class II cores
  can occasionally cross-bind) are skipped by default. For `tcell_response`, MHC-class ×
  coreceptor restriction holds across all lengths, so no length exclusion is needed.
- **Empirical calibration caveat for `tcell_response`:** In Codex's `2026-11-30` coreceptor
  calibration study (`experiments/2026-11-30_1930_codex_coreceptor-assay-calibration/`),
  `43 / 55` measured discordant validation assays (`Class I + CD4` or `Class II + CD8`)
  were positive due to selection/bulk-PBMC curation artifacts, and an aggressive 10%
  coreceptor-only swap degraded discordant log-loss from `0.4936 → 2.0154`. Unlike pure
  coreceptor swaps, cross-class **MHC** swaps also break the peptide–groove interaction,
  but their fraction on `tcell_response` should still be kept moderate (`5%–15%`) and
  monitored on both concordant and measured-discordant validation slices.

---

## 6. Biological KO / Overexpression Counterfactuals & Real Data Reality Check

Before encoding any knockout or overexpression prior as a training control, we audited
actual Hitlist `2.17.0` perturbation immunopeptidomics — specifically the **Shapiro 2025
HAP1 12-line CRISPR KO panel (`PMID 40113210`)** and `55A3`/`51AL` melanoma `B2M`/`CIITA`
KO records:

### 6.1 Empirical Ground Truth in Hitlist `2.17.0` (`PMID 40113210` HAP1 CRISPR KO Panel)

| HAP1 CRISPR Line | Unique Peptides | % of WT | WT Retention | Novel % | 9-mer % | `≥11-mer` % | N-term `pos<25` % | Hydrophobic C-term % | Mechanistic Classification |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`HAP1 USP7 KO`** | **24,593** | **132.1%** | 93.3% | 29.3% | 60.5% | 12.6% | 11.0% | 93.0% | **Negative regulator KO (GAIN!)** |
| `HAP1 wildtype` | 18,624 | 100.0% | 100.0% | 0.0% | 63.1% | 13.3% | 10.4% | 96.0% | Reference WT |
| `HAP1 CALR KO` | 17,331 | 93.1% | 87.9% | 5.5% | 64.8% | 11.5% | 10.6% | 96.2% | Redundant chaperone (NOT ablation) |
| `HAP1 CANX KO` | 16,252 | 87.3% | 84.4% | 3.3% | 66.4% | 10.1% | 10.3% | 96.9% | Redundant chaperone (NOT ablation) |
| `HAP1 SPPL3 KO` | 14,906 | 80.0% | 78.0% | 2.5% | 66.7% | 10.2% | 10.5% | 96.7% | Surface shielding modulator |
| `HAP1 GANAB KO` | 11,449 | 61.5% | 59.6% | 3.1% | 72.3% | 6.7% | 11.0% | 96.2% | Partial depletion |
| `HAP1 ERAP1 KO` | 9,283 | 49.8% | 47.2% | 5.2% | 58.2% | **15.9%** | 10.3% | 97.1% | **Trimming length shift** (`≥11-mer` up) |
| `HAP1 TAP1 KO` | 9,048 | 48.6% | 44.3% | 8.8% | 68.1% | 9.3% | **13.4%** | 92.3% | Partial depletion + signal escape |
| `HAP1 PDIA3 KO` | 7,237 | 38.9% | 37.7% | 3.0% | 71.6% | 6.7% | 12.1% | 95.2% | PLC chaperone depletion |
| `HAP1 IRF2 KO` | 5,314 | 28.5% | 28.1% | 1.4% | 73.2% | 6.1% | 11.2% | 96.3% | Transcriptional APM depletion |
| `HAP1 TAPBP KO` | 4,498 | 24.2% | 23.4% | 3.0% | 72.8% | 5.8% | 13.4% | 93.4% | **Allele-specific tapasin loss** |
| **`HAP1 TAP2 KO`** | **3,193** | **17.1%** | **14.7%** | **14.2%** | 62.4% | 12.9% | **19.7%** | 86.9% | **Strong depletion + TEIPP signal escape** |
| **`HAP1 B2M KO`** | **520** | **2.8%** | **2.1%** | 24.2% | **25.6%** | **49.2%** | **29.1%** | **32.5%** | **Near-complete Class I ablation (`97.9%` lost!)** |

**Key answer on real `B2M` KO exceptions:**
1. **Within Class I (`HAP1 B2M KO`):** `97.9%` of WT peptides vanish. Even the `520`
   surviving rows are largely *non-canonical* background/co-IP/free-heavy-chain noise:
   canonical hydrophobic C-terminal PΩ anchors collapse from `96.0% → 32.5%`, 9-mers drop
   from `63.1% → 25.6%`, and `≥11-mers` surge from `13.3% → 49.2%`. Fewer than `1%` of
   canonical WT Class I ligands survive (trace open heavy chains / `HLA-F` open conformers
   or trace FBS-derived soluble bovine β2m rescue).
2. **Across classes (`55A3` / `51AL` melanoma lines):** `303` Class II MS peptides survive
   intact under `B2M` KO because **MHC Class II (`HLA-DR/DQ/DP`) is completely
   β2m-independent** — the classic clinical mechanism of tumor escape from `CD8+` CTLs
   while retaining `CD4+` vulnerability.
3. **In T-cell assays (`other_assays.parquet`):** Zero real `B2M` KO positive `CD8+` T-cell
   exceptions exist.

### 6.2 Four-Tier Perturbation Prior Architecture (`data/biological_prior_negatives.py`)

Based on this empirical evidence, biological KO/OE priors are strictly stratified into four
tiers:

- **Tier 1 — Hard Pathway-Ablation Negatives (`target=0.0`, default ON):**
  - `b2m_ko_class_i_ablation` (`knockout:B2M`): ablates Class I `elution_observation` &
    `CD8+ tcell_response`. *Guards:* skips `HLA-F` open conformers and exogenous
    `delivery="preformed_pmhc"`.
  - `ciita_ko_class_ii_ablation` (`knockout:CIITA`): ablates Class II `elution_observation`
    & `CD4+ tcell_response`. *Guards:* skips `delivery="preformed_pmhc"`.
  - `hla_{a,b,c}_ko_matched_ablation` (`knockout:HLA-A/B/C`): ablates mono-locus matching
    Class I rows.
- **Tier 3 — Mandatory Cross-Class & Cross-Locus Invariance Controls (`target=1.0`, default ON):**
  - `b2m_ko_class_ii_spared`: Class II elution & `CD4+` T-cell positives stay `1.0` under
    `knockout:B2M`.
  - `ciita_ko_class_i_spared`: Class I elution & `CD8+` T-cell positives stay `1.0` under
    `knockout:CIITA`.
  - `hla_{a,b,c}_ko_unmatched_spared`: mono-locus Class I rows from a *different* locus
    stay `1.0`.
- **Tier 2 — Conditional Exception-Guarded Ablation Priors (`target=0.0`, opt-in soft weight `0.35–0.50`):**
  - `tap1_ko_cytosolic_class_i_ablation` & `tap2_ko_cytosolic_class_i_ablation`:
    *Strict TEIPP & delivery guards* — skips `n_terminus=True`, `source_offset < 25`,
    ER signal-peptide hydrophobic cores (`≥78%` `AILMFWV` or `≥5`-aa uninterrupted
    hydrophobic h-region), `HLA-E`, and exogenous `delivery="peptide"` (T2-cell peptide
    pulsing bypasses TAP!).
  - `nlrc5_ko_class_i_ablation`: skips `IFNG=present` (IRF1/NF-κB bypass).
  - `cd74_ko_class_ii_ablation`, `hla_dm_ko_class_ii_editing_ablation`, and **inhibitory
    `hla_do_oe_class_ii_editing_ablation` (`overexpression:HLA-DO`)**: skips `CLIP`
    (`RMATPLLMQ` / `CD74`) and exogenous `delivery="peptide"`.
- **Tier 4 — Repertoire-Shift, Redundant Chaperone & Inhibitory Gain Genes (Pairwise Contrasts ONLY, NEVER flat `y=0`):**
  - `ERAP1/2`, `TAPBP`, `PSMB8/9/10`, `CALR`, `CANX`, `PDIA3`, `GANAB`, `SPPL3`, `IRF2`,
    `CTSS/L`, `USP7`, and `IFNG`. Supervised through `APCContrastPool`
    (`training/apc_contrasts.py`), where `models/apc_state.py:apm_gene_direction()`
    explicitly assigns **inverted polarity (`-1.0`)** to inhibitory regulators (`HLA-DO`,
    `USP7`) so `OE < WT < KO` rather than the positive-APM ladder `KO < KD < WT < OE`.

---

## 7. Layering Into Training: Fractions, Schedules & Empirical Ablation Results

To establish concrete production guidance for mixing synthetic negative controls across
`ic50`, `elution_observation`, and `tcell_response`, we ran a controlled **8-arm `H100!`
ablation** ([`2026-12-01_1420_antigravity_synthetic-negative-layering-ablation`](https://github.com/pirl-unc/presto/blob/main/experiments/2026-12-01_1420_antigravity_synthetic-negative-layering-ablation/README.md),
Modal App `ap-ceQPH2LIwAhCAsuuWiqWzT`, observed `NVIDIA H100 80GB HBM3`, `test_accessed = False`).
All 8 arms received the **exact same `76,800` real training draws** (`600` steps × `bs=128`,
`seed=42`, `d=128/L=3` `Presto`, `anchor_v3`, `imgt_groove_embedding`, `harmonized` APC state,
`tcell_staged + tcell_class_coreceptor`), varying only the synthetic fraction (`0% → 30%`),
temporal schedule at matched `~15%` average budget (constant, delayed warmup ramp,
3-stage easy→hard curriculum, early-high cosine decay), and presence/absence of Tier-3
biological sparing controls.

### 7.1 Verified 8-Arm Held-Out Validation & Probe Summary

| Arm | Schedule (`Eff. Synth Ratio`) | `IC50` Val Loss | `IC50` Sp All (I / II) | `IC50` `log10` RMSE | `IC50 ≤500nM` AUC / F1 | `Elut` AUC (I / II) | `T-Cell` Disc LL | Rand / Scram / XBind / XTcell Rej | `B2M` Elut I/II & `CIITA` II/I | `B2M` TC `CD8`/`CD4` | `TAP2` I / `HLA-DO` OE II |
| --- | --- | ---: | --- | ---: | --- | --- | ---: | --- | --- | --- | --- |
| `S0_baseline` | Real only (`0.0%`) | **0.4921** | 0.471 (0.600 / 0.407) | **0.933** | 0.751 / **0.637** | **0.821** (0.837 / **0.724**) | **0.661** | 0.43 / 0.36 / 0.53 / 0.41 | +0.03/0.00 & -0.10/0.00 | -0.01/-0.01 | -0.24 / -0.01 |
| `S1_frac05_const` | Constant (`4.7%`) | 0.5074 | 0.459 (0.553 / **0.433**) | 0.944 | 0.741 / 0.618 | 0.806 (0.824 / 0.690) | 0.663 | 0.61 / 0.47 / 0.92 / 0.58 | -2.31/0.00 & -3.12/0.00 | -0.02/-0.02 | -1.80 / -3.37 |
| `S2_frac15_const` | Constant (`14.8%`) | 0.5138 | 0.491 (0.594 / 0.380) | 0.966 | 0.758 / 0.529 | 0.813 (0.828 / 0.713) | 0.712 | 0.86 / 0.88 / 0.99 / 0.87 | -4.32/0.00 & -5.90/0.00 | -0.02/-0.02 | -3.10 / -5.82 |
| `S3_frac30_const` | Constant (`29.7%`) | 0.5523 | 0.488 (0.612 / 0.369) | 1.007 | 0.759 / 0.346 | 0.806 (0.822 / 0.702) | 0.717 | **0.96 / 0.96 / 1.00 / 0.94** | -5.03/0.00 & -6.76/0.00 | +0.03/+0.03 | -3.67 / -6.55 |
| `S4_frac15_warmup` | Ramp `0→23%` (`15.2%`) | 0.5688 | **0.512** (0.550 / 0.412) | 1.011 | **0.769** / 0.413 | 0.804 (0.818 / 0.708) | 0.719 | 0.91 / 0.93 / 1.00 / 0.90 | -4.14/0.00 & -5.74/0.00 | -0.00/-0.00 | -3.59 / -5.85 |
| `S5_frac15_curriculum` | 3-stage easy→hard (`14.8%`) | 0.5657 | 0.442 (0.541 / 0.365) | 1.007 | 0.730 / 0.456 | 0.817 (0.835 / 0.705) | 0.678 | 0.87 / 0.81 / 1.00 / 0.84 | -3.67/0.00 & -6.19/0.00 | -0.00/-0.00 | -1.33 / -3.24 |
| **`S6_frac15_cosine_decay`** | **Cosine `21→4%` (`14.9%`)** | **0.4930** | 0.465 (**0.614** / 0.373) | **0.938** | 0.746 / **0.608** | 0.812 (0.829 / 0.714) | **0.670** | 0.73 / 0.66 / 0.99 / 0.84 | -4.16/0.00 & -5.81/0.00 | -0.01/-0.01 | -2.91 / -5.61 |
| `S7_frac15_ko_no_invar` | Constant `15%`, **no Tier-3** | 0.5179 | 0.475 (0.578 / 0.376) | 0.972 | 0.752 / 0.549 | 0.807 (0.822 / 0.712) | 0.735 | 0.85 / 0.81 / 0.99 / 0.91 | -4.77/0.00 & -7.02/0.00 | **-0.15/-0.15** | -3.59 / -6.83 |

*Full 4-panel figure: [`experiments/2026-12-01_1420_antigravity_synthetic-negative-layering-ablation/results/layering_pareto_and_schedules.png`](https://github.com/pirl-unc/presto/blob/main/experiments/2026-12-01_1420_antigravity_synthetic-negative-layering-ablation/results/layering_pareto_and_schedules.png). Exact `aff_ko_bleed = 0.0` across all 8 arms.*

### 7.2 Five Key Findings & Concrete Layering Playbook

1. **Use Early-High → Late-Low Cosine Decay (`S6`, `~20–25%` early → `~4–5%` late, `~15%` average):**
   - `S6_frac15_cosine_decay` is the unambiguous Pareto winner. Heavy synthetic pressure near the **end** of training (`S3 30%`, `S4` warmup `0→23%`) shifts borderline real binders past `500 nM`, inflating `IC50 log10 RMSE` (`0.933 → 1.011`) and dropping `F1@500` (`0.637 → 0.346 / 0.413`) even when AUROC rises (`0.769`). Starting strong (`~21%` for the first 25% of steps) and cosine-decaying to `~4%` lets the model carve out sharp off-manifold & KO boundaries early, then **recalibrate cleanly on real data** during the final low-LR phase (`IC50 val_loss 0.4930` vs `0.4921`, `RMSE 0.938`, `F1@500 0.608`, `#1` Class I `IC50 Sp = 0.614`, `T-Cell Disc LL 0.670`).
2. **Introduce Hard Structural Negatives (`B3` pocket-scrambled, `TAP2`, `HLA-DO OE`) Early, NOT Late:**
   - The 3-stage easy→hard curriculum (`S5`) performed worst on `IC50 Sp` (`0.442`) and pocket-scramble margin (`+0.295` vs `+0.699/+0.798` in `S6`/`S2`) because introducing hard structural negatives only in the final third simultaneously under-trained them and shocked late-stage calibration.
3. **Always Pair Tier-1/2 KO Ablations with Tier-3 Invariance Controls (`S7` vs. `S2`/`S6`):**
   - In `elution_observation`, `HarmonizedAPCState`'s static `mask_i`/`mask_ii` pathway masks enforce exact `0.00` cross-class bleed even without Tier-3 sparing.
   - In `tcell_response`, however, `TCellStagedHead.context_proj` is shared across classes: dropping Tier-3 sparing (`S7`) caused `B2M KO` to leak `-0.154` logit equally into **both** `CD8+` and `CD4+` T-cell predictions and degraded `Measured Discordant T-Cell Loss` to the worst value of all 8 arms (`0.735`). Restoring Tier-3 sparing (`S2`/`S6`) suppressed this bleed by `10–25×` (`-0.006`).
4. **Keep T-Cell Cross-Class Swaps Conservative (or Cosine-Decayed) When Measured Discordant Assays Matter:**
   - Constant `15–30%` cross-class swaps (`S2`/`S3`/`S4`) pushed `Measured Discordant T-Cell Loss` (`n=55`, `43+ / 12-` real cross-class assays) up from `0.661` to `0.712–0.719`, whereas `5%` (`S1`: `0.663`) and cosine-decayed (`S6`: `0.670`) preserved measured calibration while still achieving `83.8%` synthetic cross-class rejection (`S6`).
5. **Known Architectural Follow-Up Discovered by This Ablation:**
   - While `B2M KO` collapsed Class I elution by `-4.16` to `-5.03` logits, `B2M KO` shifted `CD8+` T-cell logits by only `-0.006` to `-0.015` because `tcell_response` reads `pooled_pres` through a detached, near-zero-initialized supply gate. Future `Presto-Omni v4.2` should class-mask `TCellStagedHead.context_proj` with `mask_i`/`mask_ii` and tie `B2M`/`CIITA` presentation collapse directly into `CD8+`/`CD4+` T-cell supply.

### 7.3 Canonical Training Recipe (`synthetic_negative_training`)

The winning `S6_frac15_cosine_decay` recipe is wired directly into the modular trainer (`training/synthetic_negatives.py`, `training/modular_controls.py`, `training/modular_run.py`) as an opt-in manifest control with only **4 scale-invariant knobs** — intentionally avoiding fine per-assay magic quotas or brittle thresholds that could break as corpus composition or batch sizes change:

```json
"synthetic_negative_training": {
  "avg_fraction": 0.15,
  "schedule": "cosine_decay",
  "include_tier2_ko": true,
  "include_invariance": true
}
```

- **`avg_fraction` (`0.15` recommended):** Target mean synthetic-to-real batch ratio across the run. With `schedule: "cosine_decay"`, the active ratio starts at `avg_fraction / 0.70` (`~21.4%`) for the first 25% of steps and cosine-decays to `20%` of that floor (`~4.3%`) by the final step, preserving exact mean `avg_fraction`.
- **Self-adapting batch allocation:** On every step, `SyntheticNegativeLayerer` computes `n_budget = round(len(real_rows) * active_frac)` and splits it evenly across whichever of the three core families apply to the current real batch (`binding` AA-matched random + pocket-scrambled, `cross_class_swap` when both MHC classes are present, and `ko_prior` gated strictly to `config.interventions`).
- **Default backward compatibility:** Leaving `synthetic_negative_training` unset (`None`) keeps all existing manifests, resolved configs, and resume contracts completely unchanged.

### Recommended Production Defaults

| Synthetic Control Family | Target Avg Fraction | Schedule | Per-Row Weight | Mandatory Companion Guard |
| --- | :---: | --- | :---: | --- |
| **MS Elution Multi-Prior (`N1–N8`, `N10`)** | Exact uniform `K=6` (`14.3%` pos) | Static corpus (`K=6` every epoch) | `1.0` | Upfront embargo + symmetric flank/junction masking |
| **Within-2× Affinity-Matched `PairPool` (`N9`)** | `16–24` pairs/class/step | Steady (or after step `200`) | `pair_loss` (`0.25–0.50`, binding detached) | Same winning allele + `|Δlog10 IC50| ≤ 0.30` |
| **Binding `B1/B2` Random + `B3` Pocket-Scrambled** | `~5–6%` avg (`8% → 1.5%`) | **Early-high cosine decay (`S6`)** | `1.0` (right-censored `>50k nM`) | Empirical-column pocket scramble; preserve conserved framework |
| **Cross-Class Swaps (`X1`: `I/CD8+ ↔ II/CD4+`)** | `~4–5%` avg (`6% → 1%`) | **Early-high cosine decay (`S6`)** | `1.0` (binding/elut), `0.5` (T-cell) | Skip `<9`-mer `I→II`; skip `11–13`-mer overlap for binding/elut; clear `tcell_intensity` |
| **Biological KO/OE (`K1–K3`)** | `~5%` avg (`7% → 1.5%`) | **Early-high cosine decay (`S6`)** | `1.0` (Tier 1 & 3), `0.5` (Tier 2) | **Always** pair Tier-1/2 with Tier-3 sparing; TEIPP/HLA-F/CLIP/delivery/IFNG guards; checkpoint vocab gate |
