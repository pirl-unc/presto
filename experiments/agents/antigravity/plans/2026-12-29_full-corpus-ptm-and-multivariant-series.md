# Presto V9 Experimental Series — Full Hitlist `v17` Utilization, All-Atom PTMs (`#281`), and Multi-Variant Ablation Program

- **Date:** 2026-12-29 (updated 2026-12-30 for Hitlist `v17`, schema 10, `hitlist 2.236.0`)
- **Author / Agent:** Antigravity
- **Canonical GCS Bucket:** `gs://pirl-presto/runs/YYYY-MM-DD_HHMM_antigravity_<slug>/`
- **Dataset Contract:** **Hitlist `v17` (`schema_version = 10`, `hitlist 2.236.0`)** with Presto's v17 loader fixes verified end-to-end (`affinity_mixed` first-class admission of `186,932` train rows [`97,720` Class I + `47,943` Class II post-embargo], zero quarantines, `qualifier_provenance` preserved, exact migration-control gradient parity vs. `v16`, opt-in `--mixed-affinity-dispersion` nuisance variance, exact Gaussian/Tobit interval-censored likelihood + `--apply-curated-band-intervals` covering all `377` primary-source-verified band rows [`311` `PMID 30828331` + `66` `PMID 26090577`], and `#284`–`#288` fail-closed loader guards).
- **Hardware Contract:** `1× NVIDIA H100 80GB HBM3` (`a3-highgpu-1g`, GCP `FLEX_START`, `us-central1`, BF16, `torch.compile`, `--disable-cudnn-sdpa`, 100-step GCS auto-resume, hard `--max-run-duration` + `DELETE`). Multi-GPU `4× H100 DDP` reserved for Tier-3 Hero (`Wave Q`).
- **Evaluation & Blinding Contract (Non-Negotiable Across All Waves):**
  - Canonical Hitlist `TEST`, `peptide_properties` `zero_shot_ptm_holdout` (`45,253` test rows), and UNC NUT remain **strictly sealed (`test_accessed = False`)** through Waves M–P and are touched **once** at final Wave Q confirmation.
  - Every checkpoint is scored with strict EMA (`missing=0, unexpected=0`) and reported in **`% of External SoTA`** across all **14 strictly mutually-disjoint (`0%` external overlap AND `n > 100`) Hitlist `v16/v17` validation panels** (canonical `8–14` aa Class I & `9–30` aa Class II elution, assay-separated Class II radiometric vs. fluorescence IC50, `#289` family-balanced Class II with 400-draw family-cluster 95% CIs, Codex's `676`-row mutually-filtered Class II within-study/within-allele panel, Jappe 2020 `Td50`, CD8+/CD4+ T-cell families), PLUS online `PDB-102`, `11/11` Biological Causality, unseen-study RT & TIMS IM, `NKG2A−NKG2C` selectivity, `chen_2020_b51` ERAP1-KD, `#282` Cysteine gate, and (from Wave O onward) `peptide_properties` validation (`299,055` rows, `24,124` matched `±PTM` `ΔiRT` pairs) + Leave-One-PTM-Out (LOPO) zero-shot holdouts.
- **Core Methodological Rule:** **Strict single-factor comparisons with at least 2 genuinely distinct algorithmic variants of EVERY idea** pitted head-to-head against a frozen anchor arm. No bundling untested mechanisms; promote only proven winners (paired bootstrap CI / multi-metric lift without regression) into the next wave's anchor.

---

## 0. Starting Point (Verified Baseline as of 2026-12-29)

From our 12-checkpoint head-to-head ([presto_v16_disjoint_head2head_2026-12-29.pdf](../../../reports/presto_v16_disjoint_head2head_2026-12-29.pdf)):
- **`G1@2972` (1.0 typed elution epoch, 10:1 decoys):** **`99.6%` Mean-14 `% of SoTA`**, `100%` `PDB-102`, `11/11` Causality, `183.0%` on overall `#289` family-balanced Class II (`0.502` vs `0.274` NetMHCIIpan 4.3 BA).
- **`L0@1000` (2/3 typed elution epoch, `bs=4096`, `50:1` Shared-Bank, competitive Langmuir/Hill):** **`97.3%` Mean-14 `% of SoTA`** in 1/3 the updates — *but* drifted to `7/11` Causality at `lr=8e-4` because `apc_perturbation_contrasts` saw only `6.9%` of its `1.84M` rows (`128/step`).
- **Proven 250-Step Single-Factor Winners (Locked into Wave M Anchor):**
  - **`P3` (Register-Preserving Stage-3 Presentation):** `+6.1 pp` Mean-14 (`88.3%` vs `82.2%`), `#1` overall at 250 steps, halves Class II BA bias, zero trade-off.
  - **`P4` (Core-Relative Recognition Frame):** `+4.7 pp` Mean-14 (`86.9%`), unlocks `NKG2A−NKG2C` peptide selectivity (`ρ = +0.242` / `64.9%` sign acc, `3.4×` `L0@1000`), `100%` `PDB-102`, fastest (`11.86 s/step`).
- **Verified Unused/Under-Used Hitlist `v16` Reservoirs (on disk today):**
  - `monomer_chemistry.parquet` (`52` monomers: 20 AAs + 32 PTMs with SMILES, pH 7.4 charge, exact mass, RDKit descriptors) + `peptide_properties.parquet` (`1,042,693` train `iRT`, **`84,883`** pre-linked `±PTM` `ΔiRT` pairs, `299,055` val with `24,124` matched pairs, `45,253` sealed zero-shot PTM holdout) → currently **`0%` ingested**.
  - Endogenous `±PTM` pairs already in `v16` train: `139,343` paired bare peptides in `mhc_ms_peptides` (`33,723` RT pairs, `5,924` TIMS `1/K0` pairs), `9,232` in `paired_comparisons`, `2,759` in `processing_assays`, `693` in `pmhc_assays`.
  - Over-filtered / un-wired train rows: `~558k` experimentally typed elution rows lost to sample-level `has_predicted_restriction`; `1.08M` secondary charge-state precursors & `648k` `detected=False` in `bulk_ms_peptides`; `91.3k` ERAP (`75.4k`) + endolysosomal (`15.9k`) in `processing_assays`; `278k` untyped-MHC polyclonal T-cell + `~116k` embargo-blocked non-phage paired αβ TCRs in `receptor_assays`.
  - Sampling-starved loaded pools (at `L0@1000`): `apc_contrasts` (`6.9%`), `bulk_proteomics` (`21.6%`), `cleavage` (`31.7%`), `ms_retention_time` (`37.8%`).

---

## Wave M — Hitlist `v17` Measurement Likelihoods & Canonical Architecture Consolidation (`1,000` Steps × `bs=4096`)

**Goal:** First validate our **Hitlist `v17` measurement-likelihood fixes** (Idea 0: regularized nuisance dispersion for `affinity_mixed` vs. exact Tobit interval-censored likelihood on the `377` primary-source-verified band rows vs. compatible control — matching Codex's 3-arm causal test!), fix `L0@1000`'s high-LR causality drift, and resolve the 4 remaining canonical architectural bets (`Positional Encoding`, `Core-Relative PFR`, `Multi-Allele Aggregation`, `Register Free Energy`) at 1,000 steps before touching data recovery or PTM representations.

**Frozen Anchor `M0` (`v17` Compatible Control — `Sinusoidal G1 + P3 + P4`):** `G1` (`sliding_softpocket_fixed`, `M_5.3M`), Hitlist `v17` (`schema=10`), `bs=4096`, `50:1` Shared-Bank, `langmuir_occupancy`, `MSAssayLayer`, v2 inferred censoring, `--separate-nk-head`, `--register-preserving-presentation` (`P3`), `--core-relative-recognition` (`P4`), **`lr = 5.5e-4`** (WSD decay `0.35`), **`aux_every_k_steps = 1`** (`2×` APC contrasts = `256/step`, `eval_every = 500`, `~3.5h/arm` on H100).

### Wave M-Part 1 (`7` Arms — `v17` Measurement Likelihoods, Positional Frame & Multi-Allele Deconvolution)

| Idea | Arm | Variant Description (Single Factor vs. `M0`) | Hypothesis / What Separates Variant A vs. B |
|---|---|---|---|
| Anchor | **`M0`** | `v17` Compatible Control (`affinity_mixed` at reference likelihood, point targets for band studies, `Sinusoidal G1 + P3 + P4`, `logmeanexp`, `lr=5.5e-4`, `2×` APC) | Migration control matching `v16` reference likelihoods byte-for-byte on `affinity_mixed`, verifying `P3+P4` + `lr=5.5e-4` + `2×` APC holds `11/11` Causality at Step 1,000. |
| **Idea 0: `v17` Mixed-Assay & Interval-Censored Affinity Likelihoods** | **`M0a`** | **`--mixed-affinity-dispersion`** — keeps `affinity_mixed` (`145.7k` train rows across I/II) on the shared canonical affinity latent with zero detector claim, adding ONE regularized nuisance log-variance parameter (`logaddexp(lv_base, lv_nuis)`) absorbing unknown-assay/transform dispersion. | Tests whether decoupling unknown-method DTU/Kim variance from purified radiometric IC50 improves unseen Class II within-study/within-allele ranking & log10 RMSE without dropping 45,267 distinct pairs. |
| *(2 variants)* | **`M0b`** | **`--apply-curated-band-intervals`** — converts the `377` primary-source-verified ordinal band rows (`311` `PMID 30828331` Fig 1 + `66` `PMID 26090577` Fig S1 = `9.5%` of purified fluorescence point targets!) from fake upper-edge point targets into exact Gaussian/Tobit interval-censored likelihoods (`log(Φ(z_hi) − Φ(z_lo))` / one-sided outer bounds). | Tests whether removing false point-penalty bias on coarsened fluorescence bands improves purified optical transfer (`II-BA Fluor` RMSE/bias/within-allele ρ) across unseen studies. |
| **Idea 1: Shift-Equivariant Positional Encoding** | **`M1a`** | **`1D RoPE + Closed-Only/MS Terminus` (`P1`)** — pure 1D RoPE in `SequenceEncoder`; `DualTerminusEncoder` injected ONLY at closed Class I binding & `ms_backbone` (exact `0.0` on open Class II). | Tests whether `P1` (`149.5%` Fluor IC50, `11/11` Causality at 250 steps) recovers its early Class I elution dip (`SA-I 67.4%` @250) by Step 1,000. |
| *(2 variants)* | **`M1b`** | **`1D RoPE + Class-Gated Early Terminus Residual`** — keeps Class II 100% shift-equivariant pure RoPE, while injecting a lightweight closed-groove-only (`(1 - open_gate)`) `(d_N, d_C, is_N, is_C)` residual into Layer 1 of `SequenceEncoder` for Class I only. | Directly fixes `P1`'s early Class I convergence lag by giving closed-groove Class I peptides terminus awareness before self-attention while keeping open Class II strictly shift-equivariant. |
| **Idea 2: Multi-Allele Deconvolution** | **`M2a`** | **`Exact Additive LogSumExp` (`L4`)** — `logsumexp_a(pres_logit_a)` + round-robin multi-allele hard decoys. | Eliminates `logmeanexp`'s `−ln(K)` dilution on diploid 6-allele bags (`MA-I` `84.7%`, `MA-II` `50–61%`). |
| *(2 variants)* | **`M2b`** | **`Locus-Expression-Weighted LogSumExp` (`L4-Locus`)** — `logsumexp_a(pres_logit_a + b_locus(a))` with learnable per-locus surface-expression priors (`HLA-A`, `HLA-B`, `HLA-C`, `HLA-E/F/G`, `HLA-DR`, `HLA-DQ`, `HLA-DP`, non-human fallback `0`). | Models real biology: HLA-C is expressed `~5–10×` lower than HLA-A/B, and HLA-DR `~5–10×` higher than HLA-DP/DQ — prevents low-expression loci from stealing attribution in diploid bags. |

### Wave M-Part 2 (`5` Arms — Core-Relative Flank Geometry & Register Free Energy, on Frozen `M-Part 1` Winner `M*`)

| Idea | Arm | Variant Description (Single Factor vs. `M*`) | Hypothesis / What Separates Variant A vs. B |
|---|---|---|---|
| Anchor | **`M*`** | Proven synthesis of `M-Part 1` winners (`M0` + winning Idea 1 + winning Idea 2) | Clean single-factor baseline for Ideas 3 & 4. |
| **Idea 3: Core-Relative PFR Flank Geometry** | **`M3a`** | **`Discrete Core-Relative Flank Slots` (`P2`)** — explicit `P-1, P-2, P-3+, P10, P11, P12+` learned embeddings inside `PFRGrooveRimAttention`. | Tests whether discrete flank slots stack positively once shift-equivariant RoPE & `P3` are present. |
| *(2 variants)* | **`M3b`** | **`Continuous Exponential-Decay Rim Kernel + Explicit P-1/P10 H-Bond Readout`** — replaces discrete buckets with smooth learned decay `exp(-dist / lambda_head)` per head plus dedicated `P-1` & `P10` backbone-contact projections into groove rim & HLA-DM. | Smooth distance decay generalizes cleanly to long Class II flanks (`15–30`-mers) and explicitly isolates the conserved `P-1`/`P10` H-bond contacts that drive HLA-DM sensitivity. |
| **Idea 4: Register-to-Affinity Free Energy** | **`M4a`** | **`Exact Equilibrium Partition` (`L1`)** — `log10_kd = -logsumexp_r(E_r) / ln(10)` with rank-32 cooperative pocket energy, pinned $\beta = \ln 10$, zero class split. | Pure statistical-mechanics binding free energy; tests pushing unseen Radiometric Class II IC50 past `100%` SoTA (`>0.694`). |
| *(2 variants)* | **`M4b`** | **`Exact Partition + Bounded Non-Additive Cooperativity Residual` (`L1-Coop`)** — `M4a` plus a `±0.5 log10 nM` `tanh`-bounded residual MLP from the Boltzmann-weighted core state (capturing anchor-bulge backbone strain without breaking thermodynamic monotonicity). | Tests whether strict additive register energies underfit cooperative Class I bulge strain or Class II P4–P6 coupling. |

**Wave M Decision Gates:**
- **Causality Gate:** Anchor `M0` & winner `M_final` must hold **`≥10/11` (target `11/11`) Biological Causality** at Step 1,000 (fixing `L0@1000`'s `7/11` drift).
- **Promotion Gate:** Each idea advances its winning variant only if it beats the wave anchor on Mean-14 `% of SoTA` (or delivers a targeted `≥+2.0 pp` gain on its target panel — e.g., `MA-I`/`MA-II` for Idea 2, `II-BA Radio` for Idea 4 — with zero `>1.5 pp` regression elsewhere).

---

## Wave N — Full Hitlist `v17` Corpus Recovery & Balanced Multi-Stream Sampling (`1,000` Steps × `bs=4096`)

**Goal:** Stop starving `60–93%` of Hitlist `v17` (`schema=10`, including `+33.4M` new `expression.parquet` rows and `897` MHC alleles) and cleanly test every data-recovery & sampling-rebalancing lever with **2 variants per idea** on top of the frozen Wave M winner (`N0 = M_final`).

### Wave N-Part 1 (`5` Arms — Data Recovery for Elution/Contrasts & Balanced Multi-Stream Sampling)

| Idea | Arm | Variant Description (Single Factor vs. `N0`) | Target Data Unlocked |
|---|---|---|---|
| Anchor | **`N0`** | Frozen Wave M winner (`M_final`) on current `v16` loader & sampling recipe | Baseline for pure data/sampling attribution. |
| **Idea 5: Mixed-Sample Predicted-Restriction Recovery** | **`N1a`** | **`Row-Level Predicted-Restriction Filter`** — remove sample-level `has_predicted_restriction` drop in `_filter_samples_table`; filter strictly row-by-row on `is_predicted_restriction == False`. | Recovers **`+~558k`** real experimentally HLA-typed elution positives + mixed-sample APC contrasts (`0` NetMHCpan-predicted rows admitted). |
| *(2 variants)* | **`N1b`** | **`Row-Level Filter + 0.5× Mixed-Sample Uncertainty Weight`** — same `+~558k` recovered rows, weighted `0.5×` on samples flagged `has_predicted_restriction == True`. | Guards against residual sample-level curation noise in partially predicted studies. |
| **Idea 6: Balanced Multi-Stream Sampling & High-Throughput Peptide-Only Branch** | **`N2a`** | **`Decoupled Fast-Peptide (4,096/step) + 512/step APC + Active ERAP/Endo`** — run MHC-free peptide-only branch (`RT`, `IM`, `bulk_digests`, `proteasome/cathepsin cleavage`) at `4,096/step` (`<+0.5 s/step`), bump `apc_contrasts` to `512/step` every step, enable CPU-precollated `#280` ERAP (`75.4k`) & `endolysosomal_cleavage` (`15.9k`). | Lifts `APC` coverage `6.9% → 28%`, `RT`/`bulk`/`cleavage` `22–38% → 100%`, and activates `+91.3k` ERAP/cathepsin rows. |
| *(2 variants)* | **`N2b`** | **`Full Coverage-Equalized 1.0× Budget (1,024/step APC + Over-Sample Caps)`** — `N2a` with `apc_contrasts = 1,024/step` every step (`55%` by 1k, `100%` by 2k) and repeat dampening on `35×` PDB / `8.4×` stability so all streams converge in sync. | Tests whether aggressive coverage equalization eliminates late-stage multi-task drift and lifts APC/ERAP/processing without diluting elution/BA. |

### Wave N-Part 2 (`5` Arms — Bulk MS Multi-Charge/Non-Detections & Receptor Assay Recovery, on Frozen `N-Part 1` Winner `N*`)

| Idea | Arm | Variant Description (Single Factor vs. `N*`) | Target Data Unlocked |
|---|---|---|---|
| Anchor | **`N*`** | Frozen `N-Part 1` winner | Clean baseline for Ideas 7 & 8. |
| **Idea 7: Bulk MS Secondary Charge States & Flyability Negatives** | **`N3a`** | **`Multi-Charge Secondary Precursors → TIMS 1/K0 Physics Only`** — admit all `+1/+2/+3/+4` charge states of `bulk_ms_peptides` & `mhc_ms_peptides` into `_PhysicalIonMobilityHead` (still excluded from binary elution presence). | Unlocks **`+1.08M` bulk + `+96k` MHC-MS** multi-charge precursors teaching exact charge-state CCS scaling. |
| *(2 variants)* | **`N3b`** | **`Multi-Charge TIMS + Verified Non-DDA Bulk Flyability Negatives`** — `N3a` + verified synthetic/targeted `detected == False` rows in `bulk_ms_peptides` (strictly excluding `empirical_run_min` DDA missingness) supervising MS1 detectability. | Adds clean MS1 flyability negatives alongside multi-charge gas-phase physics. |
| **Idea 8: Receptor Assay Recovery (`278k` Untyped T-Cell & `~116k` Paired TCRs)** | **`N4a`** | **`Untyped-MHC Population-Prior T-Cell Head`** — route the `278,118` HLA-untyped polyclonal CD8+/CD4+ rows in `receptor_assays.parquet` through a species/population-marginalized immunogenicity head (mirroring `untyped_elution_ms`). | Unlocks **`+278k`** human/mouse T-cell immunogenicity observations currently dropped as `untyped_mhc_skipped`. |
| *(2 variants)* | **`N4b`** | **`Untyped-MHC T-Cell + Task-Scoped Paired-TCR Embargo`** — `N4a` + scope paired-TCR training embargo strictly to T-cell/TCR holdout panels + sealed `TEST` (recovering non-leaking VDJdb/10x viral αβ TCRs previously blocked solely by unrelated elution/BA embargo peptides; verified `0%` exact/8-mer overlap with ALL T-cell/TCR validation & `TEST`). | Recovers up to **`+~100k` real paired αβ TCR rows** (`5×` larger paired-TCR training set) with zero evaluation leakage. |

**Wave N Decision Gates:**
- **Zero-Leakage Audit (Mandatory Preflight before `N4b`):** Automated assertion verifying `0` exact / I/L-collapsed / 8-mer collisions between recovered train rows and EVERY held-out validation panel + sealed `TEST` sidecar.
- **Target Wins:** `N2a/N2b` must hold `11/11` Causality AND lift `chen_2020_b51` P2-Pro AUROC (`0.50 → >0.75`) and `apc_contrast_val`; `N3a/N3b` must lift unseen-study TIMS IM (`>104%` AlphaPeptDeep) & RT without hurting elution; `N4a/N4b` must lift the 5 disjoint CD8+/CD4+ T-cell panels & paired TCR retrieval.

---

## Wave O — All-Atom Monomer Graph PTM Representation (`#281`) & Matched `±PTM` Supervision (`1,000` Steps × `bs=4096`)

**Goal:** Unblock the final `1.04M`-row Hitlist `v16` table (`peptide_properties.parquet` + `monomer_chemistry.parquet`) AND supervise all **>280,000 matched `±PTM` pairs** across PROSPECT `ΔiRT`, endogenous `ΔRT`/`Δ(1/K0)`, processing, APC contrasts, and pMHC binding — rigorously benchmarking **3 architectural variants**, **3 cross-modality sharing tiers**, and **3 `±PTM` loss regimes** on **matched-step AND matched-dollar** H100 budgets.

**Mandatory Pre-Launch Invariant Gate (Unit + Eval Hard Assert):**
- Adding `post_elution_prep` modifications (`Carbamidomethyl`/IAA, `TMT*`, `iTRAQ*`, `SILAC`) MUST produce **exact `0.0` delta** on MHC binding (`Kd`), stability (`t_half`, `Tm`), processing, presentation, and TCR/NK outputs, while shifting Stage-4 `iRT`, TIMS `1/K0`, and exact monoisotopic `m/z`.
- Leave-One-PTM-Out (LOPO) validation split held strictly out of training (`pThr` while keeping `pSer`/`pTyr`; `Arg-Citrullination` while keeping `Asn-Deamidation` & `Arg-Methyl`; `Tyr-Nitration`; `Lys-Crotonylation` while keeping `Lys-Acetyl`/`Lys-Propionyl`) — keeping `peptide_properties` `zero_shot_ptm_holdout` (`45,253` test rows) strictly sealed!

### Wave O-Part 1 (`4` Arms — PTM Monomer Chemistry Architecture, on Frozen Wave N Winner)

| Idea | Arm | Variant Description (Single Factor) | Hypothesis / Matched-Dollar Trade-off |
|---|---|---|---|
| Control | **`O0`** | **`Discrete Expanded PTM Vocab` (`nn.Embedding(53, d)`)** | Upper bound on *seen* PTMs; guaranteed `0` zero-shot generalization on LOPO held-out PTMs. |
| **Idea 9: Unified Monomer Chemistry Architecture** | **`O1a`** | **`Compositional AA + RDKit/pH74 Descriptor Delta`** — `e_AA + MLP(monomer_chemistry.parquet descriptors: ΔC..ΔP, formal_charge_ph74, logP, TPSA, HBD/HBA, heavy_atoms, rot_bonds, mass_delta)`. | Ultra-fast baseline (`<0.05 ms/step`); tests whether tabular descriptors suffice or fail on structural/chiral isomers (`ADMA` vs `SDMA`, `N-term Ac` vs `K-Ac`). |
| *(3 variants)* | **`O1b`** | **`AllAtomResidueEncoder` (`G_mono`)** — 3-layer heavy-atom graph transformer (covalent edges + 3D ETKDG reference `d_ij` + 4-zone backbone/proximal/distal/global readout) over ONLY the `U ≈ 20–60` unique monomers per batch (`<0.3 ms/step`). | True atomic-graph generalization across canonical AAs, seen PTMs, and unseen LOPO PTMs at virtually zero H100 latency overhead. |
| | **`O1c`** | **`LocalAllAtomPeptideEncoder` (`G_local_atom`)** — per-peptide heavy-atom sequence with `C_i—N_{i+1}` peptide-bond edges + `±2`-residue windowed atom attention before 4-zone residue pooling. | Explicitly models cross-residue intramolecular chemistry (`pS–R/K` salt-bridge compaction in TIMS `1/K0`, `X–Pro` cis/trans, N-term `[Acetyl]`+P1); promoted ONLY if it beats `O1b` on **matched-dollar** accuracy. |

### Wave O-Part 2 (`3` Arms — Cross-Modality Sharing Axis A, on Winning `O1*` Encoder)

| Idea | Arm | Variant Description (Single Factor vs. `O1*`) | Hypothesis |
|---|---|---|---|
| **Idea 10: Cross-Modality Chemistry Sharing (Axis A)** | **`O2a`** | **`Shared Monomer Encoder Only`** — single shared `O1*` monomer encoder feeding *independent* biological `encoder` and Stage-4 `ms_backbone`. | Pure monomer-chemistry transfer from `1.04M` PROSPECT PTM `iRT` into biological MHC/TCR pockets with zero MS flyability trunk interference. |
| *(3 variants)* | **`O2b`** | **`Shared Peptide Trunk with Flyability Detached`** — shared higher-capacity `SequenceEncoder` across Binding/TCR + MS, detaching bulk/elution flyability losses before the shared trunk so ONLY clean physical `RT`/`IM`/`ΔiRT`/`ΔIM` gradients flow. | Tests whether sequence-level biophysical representations transfer from `3.7M` RT/IM/PROSPECT rows into rare alleles & stability without repeating Wave I `I4`'s flyability interference. |
| | **`O2c`** | **`Universal Macromolecule All-Atom Encoder`** — extend shared `O1*` monomer encoder to MHC groove slots, TCR chains, and processing flanks. | Places peptide + MHC pockets + TCR CDR3 in one unified atomic-chemistry space; specifically tests cross-species (`Chicken`/`Cattle`/`Pig`) & unseen-allele zero-shot transfer. |

### Wave O-Part 3 (`3` Arms — Matched `±PTM` Pairwise Supervision, on Winning `O1* + O2*`)

| Idea | Arm | Variant Description (Single Factor vs. `O2*`) | Supervision Source |
|---|---|---|---|
| **Idea 11: Matched `±PTM` Pairwise Supervision** | **`O3a`** | **`Single-Row PTM Supervision Only` (Control)** — standard per-row losses on `1.04M` PROSPECT `iRT` + `655k` endogenous PTM MS + `5.4k` PTM BA (no explicit pairwise delta loss). | Establishes how much single-row PTM data alone gives. |
| *(3 variants)* | **`O3b`** | **`Matched Physical ΔiRT + Δ(1/K0) Delta Loss`** — adds Huber + deadbanded sign loss on `(pred(pep_ptm) − pred(pep_base))` across `84,883` PROSPECT `ΔiRT` pairs + `33,723` endogenous `ΔRT` pairs + `5,924` endogenous `Δ(1/K0)` pairs. | Analytically cancels base hydrophobicity & chromatographic gradient offset to isolate exact PTM physicochemical shifts. |
| | **`O3c`** | **`Full Cross-Modality ±PTM Delta Supervision`** — `O3b` + matched biological `±PTM` delta losses on `693` pMHC BA pairs (`Δlog10_kd`), `2,759` cleavage/ERAP pairs, and `9,232` APC perturbation pairs. | Directly supervises PTM shifts inside MHC pockets and antigen processing alongside MS physics. |

**Wave O Decision Gates:**
1. **Zero Canonical Regression:** Must stay within `±0.5 pp` (or beat) Wave N winner across all 14 unmodified mutually-disjoint panels.
2. **Causal Post-Elution Gate:** Exact `0.0` biological delta under `Carbamidomethyl`/`TMT`.
3. **LOPO Zero-Shot Gate:** Must achieve strong positive `ΔiRT` & `Δ(1/K0)` Spearman on held-out LOPO PTM families (decisively beating `O0`), plus verified electrostatic separation of `Arg-Citrullination` (`0`) vs. `Asn-Deamidation` (`-1`).

---

## Wave P — Frontier Sliding-Binding Laws & Capacity Scaling (`1,000` Steps × `bs=4096`)

**Goal:** Test the remaining high-leverage biological/retrieval laws (`Qualitative→nM`, `Semi-Hard/RNA Negatives`, `Evolutionary MHC Priors`, `Coupled Kinetics`, `Capacity/Conformer`) on the frozen Wave O winner (`P0_w = O_final`), strictly **2 variants per idea**.

### Wave P-Part 1 (`5` Arms — Qualitative Binding Coupling & Extreme-Tail Negative Mining)

| Idea | Arm | Variant Description (Single Factor vs. `P0_w`) | Target Bottleneck |
|---|---|---|---|
| Anchor | **`P0_w`** | Frozen Wave O winner (`O_final`) | Baseline. |
| **Idea 12: Qualitative Binding → Quantitative `nM` Coupling** | **`P1a`** | **`Ordered-Probit Cumulative Thresholds on canonical_kd`** — map `458k` Class II + `45k` Class I qualitative tiers (`Pos-High < Pos-Int < Pos-Low < Neg`) onto shared `log10_kd` with monotonic cutpoints + per-study threshold offsets. | Transfers `503k` qualitative observations directly into calibrated `nM` binding (targeting unseen Radiometric Class II IC50 `>100%` SoTA). |
| *(2 variants)* | **`P1b`** | **`Soft Censored Biological Intervals + Study Calibration Scale`** — soft `nM` intervals (`<50`, `50–500`, `500–5,000`, `>5,000 nM`) with per-study midpoint shift and learned probit noise $\sigma_{\text{study}}$ (explicitly absorbing noisy microarray variance). | Prevents noisy 418k peptide microarrays from corrupting purified competitive IC50 calibration (addressing Codex's C4/C5 finding!). |
| **Idea 13: Extreme-Tail `1:999` Negative Mining** | **`P2a`** | **`Semi-Hard Capped Shared-Bank`** — mask out the top `0.5%` highest-scoring random proteome decoys from hard replay. | Stops unexpressed true high-affinity binders from poisoning `1:999` tail calibration. |
| *(2 variants)* | **`P2b`** | **`RNA Expression-Matched Proteome Negatives + Semi-Hard Cap`** — on the `5,735/6,060` samples with matched `expression.parquet` profiles, sample hard negatives preferentially from **expressed transcripts (`TPM > 1`) in that cell line that were NOT eluted**. | Turns noisy proteome decoys into genuine biological negatives for `SA-I/II` & `MA-I/II` `1:99` / `1:999`. |

### Wave P-Part 2 (`7` Arms — Evolutionary MHC Priors, Coupled Kinetics & Capacity, on Frozen `P-Part 1` Winner `P*`)

| Idea | Arm | Variant Description (Single Factor vs. `P*`) | Target Bottleneck |
|---|---|---|---|
| Anchor | **`P*`** | Frozen `P-Part 1` winner | Baseline. |
| **Idea 14: Evolutionary MHC Groove Priors** | **`P3a`** | **`40k-Allele Vertebrate MHC Groove MLM Pretraining`** — self-supervised MLM pretraining of `GrooveSurfaceTransformer` over all `~40,000` IPD-IMGT/HLA + IPD-MHC sequences in `mhcseqs` (zero label/test leakage) before supervised training. | Zero-shot rare HLA-DP/DQ & cross-species (`Chicken`, `Cattle`, `Pig`, `Dog`) generalization. |
| *(2 variants)* | **`P3b`** | **`Frozen ESM-C / ESM-2 Pocket Distillation Adapter`** — offline precomputed protein-LM residue embeddings for the `886` `v16` MHC catalog injected via zero-init gated residual into `GrooveSurfaceTransformer` (zero runtime LM overhead). | Compares domain-specific 40k-allele MHC MLM vs. general-protein evolutionary embeddings on unseen alleles. |
| **Idea 15: Coupled Physical Kinetics (`k_on`, `k_off`, `Kd`, `t_1/2`, `Tm`)** | **`P4a`** | **`Exact Thermodynamic Identity`** — predict `(log10_kon, log10_koff)` directly and derive `log10_kd = log10_koff - log10_kon` and `log10_thalf = log10(ln 2) - log10_koff` + monotone `Tm`. | Enforces exact thermodynamic consistency across affinity, half-life, and thermal stability. |
| *(2 variants)* | **`P4b`** | **`Primary Partition Kd + Bounded Kinetic Residual to k_off / t_1/2 / Tm`** — keep equilibrium partition `log10_kd` primary, predict bounded `±1.0` `log10_kon_res` so `log10_koff = log10_kd + log10_kon_res` drives `t_half` & `Tm`. | Preserves clean partition-function gradients on `Kd` while coupling `t_half` & `Tm` cleanly through `k_off`. |
| **Idea 16: Model Capacity & Local Sequence Convolutions** | **`P5a`** | **`L_15M` Width Scale (`34M` params, `d=384`) + `Conformer k=3`** (`lr=4.5e-4`). | Previously matched `M_5.3M` throughput (`14.8 s/step` on H100) while boosting Class II `1:999` and cross-species. |
| *(2 variants)* | **`P5b`** | **`Deep-256` Depth Scale (`6` layers @ `d=256`, `~20M` params) + `Conformer k=3`** (`lr=5.0e-4`). | Tests depth vs. width on matched-dollar H100 curves with lower activation VRAM. |

---

## Wave Q — Tier-3 Multi-Epoch Full-Corpus Hero Confirmation (`2,500–3,500` Steps, `2–3` Seeds)

**Goal:** Combine ONLY the proven winners from Waves M–P into the release candidate achieving **`≥1.0×` unique exposure across virtually ALL of Hitlist `v16`** (elution, PROSPECT PTM iRT, endogenous RT/IM, bulk digests, cleavage/ERAP, APC contrasts, BA, stability, yeast, T-cell, TCR, NK, and PDB).

| Idea | Arm | Variant Description | Duration / Budget |
|---|---|---|---|
| **Idea 17: Multi-Epoch Full-Corpus Training Schedule** | **`Q1a`** | **`Single-Phase WSD Full-Corpus Run`** — `3,000` steps × `bs=4096` (`~1.6` typed elution epochs, `≥1.0×` across every major auxiliary pool), `35%` WSD cooldown, `1×` or `4× H100 DDP`. | `~10h` (`1× H100`) or `~3h` (`4× H100 DDP`). |
| *(2 variants)* | **`Q1b`** | **`Two-Phase EM/CTC Alignment Schedule`** — Phase 1 (`1,500` steps): register/motif exploration (healthy register entropy, balanced uniform/50:1 negatives, monoallelic + PDB + nested anchors); Phase 2 (`1,500` steps): sharpening & WSD cooldown with semi-hard/expression-matched `50:1` negatives. | Same total step & dollar budget (`3,000` steps); directly tests whether explicit explore → sharpen beats single-phase WSD on register refinement & `1:999` tail PPV. |

**Final Release Confirmation (Winning `Q1*` Only):**
1. Replicate winning `Q1*` across **`3` seeds (`42, 43, 44`)** (also evaluating untuned 3-seed ensemble, which added `+3.8 pp` Mean-6 and `+13.5 pp` `1:99 II` in Wave J!).
2. Fit native smooth percentile ranks on both biological `Pres` and `MS_Obs`, consolidate into clean V9 with Codex PR `#283`'s condition-aware `predict_panel()` + automated gradient-routing tests.
3. **One-shot final evaluation** on strictly sealed Hitlist `v16` `TEST`, `peptide_properties` `zero_shot_ptm_holdout` (`45,253` rows), and blind clinical cohorts (UNC NUT), published as the final V9 PDF report.

---

## Summary Ledger — Every Idea & Its ≥2 Variants

| Wave | # | Idea | Variants (`≥2` Each) | Steps | Est. H100-hrs |
|---|---:|---|---|---:|---:|
| **M-1** | 0 | `v17` Mixed-Assay & Interval-Censored Likelihoods | `M0a` (`--mixed-affinity-dispersion`) vs. `M0b` (`--apply-curated-band-intervals`) vs. `M0` control | `1,000` | `24.5h` (7 arms) |
| **M-1** | 1 | Shift-Equivariant Positional Encoding | `M1a` (RoPE closed-only) vs. `M1b` (RoPE + Class-I-only early terminus residual) | `1,000` | *(incl. above)* |
| **M-1** | 2 | Multi-Allele Deconvolution | `M2a` (`logsumexp`) vs. `M2b` (Locus-expression-weighted `logsumexp`) | `1,000` | *(incl. above)* |
| **M-2** | 3 | Core-Relative Flank Geometry | `M3a` (Discrete `P-1..P-3+`/`P10..P12+`) vs. `M3b` (Exp-decay rim + `P-1`/`P10` H-bond) | `1,000` | `17.5h` (5 arms) |
| **M-2** | 4 | Register-to-Affinity Free Energy | `M4a` (Exact partition) vs. `M4b` (Exact partition + bounded `±0.5` strain residual) | `1,000` | *(incl. above)* |
| **N-1** | 5 | Mixed-Sample Data Recovery (`+558k`) | `N1a` (Row-level filter) vs. `N1b` (Row-level + `0.5×` mixed-sample weight) | `1,000` | `17.5h` (5 arms) |
| **N-1** | 6 | Balanced Multi-Stream Coverage | `N2a` (`4k` pep-only + `512` APC + ERAP/Endo) vs. `N2b` (`1024` APC + repeat caps) | `1,000` | *(incl. above)* |
| **N-2** | 7 | Bulk MS Multi-Charge & Non-Detections | `N3a` (Multi-charge TIMS only) vs. `N3b` (+ verified non-DDA flyability negatives) | `1,000` | `17.5h` (5 arms) |
| **N-2** | 8 | Receptor Assay Recovery (`+278k`/`+100k`) | `N4a` (Untyped T-cell head) vs. `N4b` (+ task-scoped paired-TCR embargo) | `1,000` | *(incl. above)* |
| **O-1** | 9 | All-Atom PTM Architecture (`#281`) | `O1a` (AA+RDKit delta) vs. `O1b` (`G_mono`) vs. `O1c` (`G_local_atom`) vs. `O0` (discrete) | `1,000` | `15h` (4 arms) |
| **O-2** | 10 | Cross-Modality Sharing (Axis A) | `O2a` (Shared monomer) vs. `O2b` (Shared trunk, flyability detached) vs. `O2c` (Universal) | `1,000` | `11h` (3 arms) |
| **O-3** | 11 | Matched `±PTM` Pairwise Supervision | `O3a` (Single-row) vs. `O3b` (`ΔiRT`+`ΔIM` pairs) vs. `O3c` (Full bio+MS `±PTM` pairs) | `1,000` | `11h` (3 arms) |
| **P-1** | 12 | Qualitative → Quantitative Binding | `P1a` (Ordered-probit cutpoints) vs. `P1b` (Soft biological intervals + study $\sigma$) | `1,000` | `17.5h` (5 arms) |
| **P-1** | 13 | Extreme-Tail `1:999` Negative Mining | `P2a` (Semi-hard cap `0.5%`) vs. `P2b` (RNA expression-matched + semi-hard cap) | `1,000` | *(incl. above)* |
| **P-2** | 14 | Evolutionary MHC Groove Priors | `P3a` (40k vertebrate MHC MLM) vs. `P3b` (Frozen ESM-C/ESM-2 pocket adapter) | `1,000` | `26h` (7 arms) |
| **P-2** | 15 | Coupled Physical Kinetics | `P4a` (Exact `k_on`/`k_off` identity) vs. `P4b` (Partition `Kd` + bounded `k_on` res) | `1,000` | *(incl. above)* |
| **P-2** | 16 | Capacity & Conformer Architecture | `P5a` (`L_15M` wide `d=384` + Conf `k=3`) vs. `P5b` (`Deep-256` 6L + Conf `k=3`) | `1,000` | *(incl. above)* |
| **Q** | 17 | Multi-Epoch Hero Schedule (`3k` steps) | `Q1a` (Single-phase WSD) vs. `Q1b` (Two-phase explore → sharpen) + `3`-seed lock | `3,000` | `~40–50h` |

*Total series spans **22 distinct scientific ideas** (every single one tested with **2–3 distinct variants**) across **Hitlist `v17`/`v18`** (`schema=10/11`), cleanly modularized so each wave finishes in `~3.5–4h` wall clock when fanned out in parallel on GCP Flex-Start `H100`s and immediately produces an automated mutually-disjoint `% of SoTA` PDF report.*

---

## Addendum (2026-12-30) — Audit-Driven Directions (`Ideas 18–21`) & Explicit Cross-Direction Interaction Matrix

Prompted by our 2026-12-30 architectural audit (after `M1a` RoPE exposed how legacy `SinusoidalPE` broke Class II shift-equivariance), four high-leverage directions with **non-trivial cross-interactions** are tracked explicitly here so we screen each as a clean `≥2`-variant single-factor test AND verify their pairwise interactions before Hero scaling:

| # | Direction | Concrete Code Oversight Diagnosed | `≥2` Variants to Test | Where It Slots |
|---:|---|---|---|---|
| **18** | **Direction A: Head-Scoped Discrete `d_N` / `d_C` / `len` Embeddings** *(strictly outside shared `SequenceEncoder`)* | `M1a` only uses a 7-dim continuous MLP in `DualTerminusEncoder`; `M1b` bundled discrete `closed_n/c_slot_emb` (`nn.Embedding(7, d)`) WITH an extra Class I SA block (`pep_closed_early_sa`), gaining `+10.4 pp` `Td50`, `11/11` Causality, `+11.1 pp` `SA-II` while hurting `SA-I` (`-15.3 pp`). | **`D_A1`**: Isolated discrete `d_N (0..5, 6+)` + `d_C (0..5, 6+)` + `len` lookup tables in **closed-groove Class I binding ONLY** (NO extra SA block).<br>**`D_A2`**: Discrete `d_N` + `d_C` + `len` tables in **both Class I binding AND `ms_backbone`** (`b1..b6+`, `y1..y6+`), plus optional `d_N(0..2)`/`d_C(0)` into TAP/ERAP. | Wave N/P architecture screen (post Wave M-Part 2) |
| **19** | **Direction B: Width-Scaled Shared Pure-RoPE Peptide Stem → Branched `DualTerminus` MS Adapter** | Wave I `I4` tested sharing at cramped `d = 256` (`-1.06M` params, `SinusoidalPE`), hitting `#1` Large-N Mean-6 (`82.3%`) while suffering capacity/gradient collision on `IM`, `ERAP`, `TCR`, `COLO829`. Never tested at **`d = 384/512`** with pure 1D RoPE + downstream MS `DualTerminus` adapter! | **`D_B1`**: `d=384` (`L_15M`) dedicated `SequenceEncoder` + separate `ms_backbone` (pure capacity control).<br>**`D_B2`**: `d=384` **shared pure-RoPE peptide stem** → 1–2 layer `DualTerminus` MS adapter (all gradients live).<br>**`D_B3`**: `D_B2` with **MS flyability/detection gradients detached** before the shared stem (only clean physical `RT`/`IM`/`ΔiRT`/`ΔIM` gradients flow). | Crossed directly with Wave O (`#281` PTMs) & Wave P-2 (`P5a`) |
| **20** | **Direction C: 3D PDB Pocket Contact Bias + Transformer Hygiene (`QK-Norm` / `RMSNorm` / `Conformer k=3` / Low Dropout)** | (1) `build_imgt_groove_coords` uses a 1D synthetic `x_g` heuristic instead of conserved 3D Cβ–pocket distances from PDB templates; (2) `RoPESelfAttentionBlock` lacks `QK-Norm` & `RMSNorm` under high-LR `Muon` + `BF16`; (3) `conformer_kernel_size = 0` in Wave M; (4) `dropout = 0.1` wastes ~10% capacity in `<1`-epoch regime. | **`D_C1a`**: Static 3D Cβ–pocket contact distance RBF attention bias in `softpocket` + `PFRGrooveRimAttention`.<br>**`D_C1b`**: `D_C1a` + 2-layer α–β cross-chain groove self-attention (targeting Class II `DQA/DQB` & `DPA/DPB`).<br>**`D_C2a`**: `QK-Norm + RMSNorm + backbone dropout=0.02` (keeping modality dropouts).<br>**`D_C2b`**: `D_C2a + Conformer k=3` (gold-standard shift-equivariant RoPE + local conv). | Wave P-0 / early Wave P architecture screen |
| **21** | **Direction D: Unpaired T-Cell Surface Exposure (`tcr_pep_proj` Init Fix + Core-Relative `P4–P8`/Bulge Surface)** | `tcr_pep_proj` is initialized to **exact `0.0`** (`models/presto_v8.py:6532-6534`, saddle-point gradient starvation), and `recog_peptide_tcr_surface = False` with detached `z_bind` leaves unpaired `CD8+`/`CD4+` immunogenicity (`67%–72%` SoTA) nearly blind to solvent-exposed central `P4–P8` / bulge residues. | **`D_D1`**: Non-zero init (`std=0.05`) on `tcr_pep_proj` + core-relative `P4–P8`/bulge peptide surface readout directly into unpaired T-cell heads (`100%` `detach_q5_upstream`-isolated).<br>**`D_D2`**: `D_D1` + explicit physicochemical surface descriptors at `P4–P8`/bulge (aromaticity, hydrophobicity, charge, volume — capturing the biophysical Calis/PRIME TCR-contact signal). | Ahead of / paired with Wave N-2 (`N4a/N4b` `+378k` T-cell/TCR recovery) |

### Explicit Cross-Direction Interaction Matrix (Must Test Before Locking Hero!)

Because these directions modify coupled representations, we explicitly track which pairs can **synergize**, **collide**, or **mask** each other and design targeted `2×2` confirmation cells for every high-risk interaction:

| Interaction Pair | Expected Sign | Mechanism & Required Verification |
|---|---|---|
| **Dir A (`d_N`/`d_C` discrete) × Dir B (Wider Shared Stem)** | **Constraint (CRITICAL)** | Discrete `d_N`/`d_C` **MUST** live strictly downstream of the shared pure-RoPE stem (in the Class I binding head & MS adapter branch), NEVER inside the shared stem — otherwise Class II shift-equivariance breaks immediately. |
| **Dir A (`d_N`/`d_C` discrete) × Dir C (`Conformer k=3`)** | **Possible partial overlap** | Pad-zeroed `Conformer k=3` already gives implicit `±1` edge context on `P1`/`PΩ`. Confirm `D_A1` still adds `Td50`/Class I lift *on top of* `Conformer k=3` before keeping both. |
| **Dir B (Wider Shared Stem `d=384`) × Wave O (`#281` PTMs + `1.54M` PROSPECT iRT)** | **Strong positive synergy** | Without a shared monomer/peptide stem (`O2a`/`D_B2`/`D_B3`), `1.54M` PROSPECT PTM `iRT` rows cannot transfer sequence-level PTM chemistry into MHC binding/recognition. Run explicit `2×2` (`dedicated vs. shared d=384` × `canonical vs. #281 PTM`). |
| **Dir B (Wider Shared Stem) × Dir C (`QK-Norm` + low dropout)** | **Positive stabilizing synergy** | Multi-task MS + immune gradients in a wider shared trunk amplify attention-logit variance under `Muon`; test `D_B2`/`D_B3` with `QK-Norm + RMSNorm` enabled so instability isn't misattributed to sharing. |
| **Dir C (`3D PDB Pocket Bias`) × Wave M-2 (`M3b` PFR & `M4` Exact Partition)** | **Strong positive synergy** | Exact 3D Cβ–pocket distance priors directly sharpen pocket-to-slot alignment in `exact_equilibrium_partition` and `P-1`/`P10` rim contacts in `M3b`. |
| **Dir C (`3D PDB Pocket Bias`) × Wave P (`P3a/P3b` 40k MHC MLM / ESM)** | **Complementary vs. redundant (test `2×2`)** | 3D template bias encodes *spatial geometry* (where pockets sit); MLM/ESM encodes *evolutionary side-chain co-variation*. Test individually first, then `D_C1 + P3*` to verify additivity on rare HLA-DP/DQ & Chicken/Cattle/Pig. |
| **Dir D (`P4–P8` TCR Surface + `tcr_pep_proj` fix) × Wave N-2 (`N4a/N4b` `+378k` T-cell/TCR)** | **Strong positive synergy** | Fixing the zero-init saddle point and giving unpaired T-cell heads direct `P4–P8`/bulge access *before* adding `+278k` untyped T-cell & `+100k` paired TCR rows ensures the new data actually trains TCR-facing peptide recognition rather than collapsing onto binding supply. |
| **Flank-Aware Elution Eval (`Presto + source flanks`) × Wave M-2 (`M3a/M3b`, `M2a_bag/M2b_bag`)** | **Direct benchmark parity** | `NetMHCpan 4.2f` (`A`-pad) and `NetMHCIIpan 4.3k` (`A`-pad) gained `+2–3.3 pp` on `MA-I`/`SA-II`/`MA-II` with source flanks; score Wave M-Part 2 winner **both zero-flank AND flanked** head-to-head on remote H100 so elution gaps are measured apples-to-apples. |
