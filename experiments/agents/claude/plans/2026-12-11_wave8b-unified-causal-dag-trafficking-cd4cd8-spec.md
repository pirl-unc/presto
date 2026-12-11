# Wave 8B Redesign Spec: Fewer Supported Inputs → Causal Flux Latents → Rich Simultaneous Outputs

**Date:** 2026-12-11
**Status:** Architectural Redesign Spec (builds directly on Wave 8A `GrooveGeometryModule`, PR #200)
**Core Design Principle:** **Fewer inputs with high real-data support; more simultaneous, mechanistically interpretable outputs along a single generative causal chain** — eliminating dead/0% inputs, eliminating runtime `provenance` injection inside `forward()`, and reframing Presto from an endpoint-routed classifier into a **generative flux model of the immunopeptidome and T-cell response**.

---

## 1. Input Audit Decisions: Delete vs. Convert-to-Output vs. Keep/Backfill

### A. DELETE (Zero Data Support or Redundant)
| Field | Train Coverage | Decision & Rationale |
|---|---:|---|
| `mhc.class_override` | `0.00%` | **DELETE.** `(groove1, groove2)` predicts MHC class to `>99.9%` accuracy and Wave 8A `GrooveGeometryModule` + Wave 8B `MHCTraffickingModule` remove hard class branching. |
| `mhc.grooves_on_same_chain` | `0.00%` explicit | **DELETE as input** (pending Wave 8A `W8A2_seqonly` confirmation). Zero single-chain MHC-II training examples exist; sequence alone encodes chain architecture. |
| `ordinal_values` | `0.00%` | **DELETE.** Unused dead schema surface. |
| `auxiliary_values` | `0.00%` | **DELETE.** Unused dead schema surface. |
| `candidate_junctions` | `0.00%` | **DELETE** (use single resolved `source_n` / `source_c` + precursor enumeration). |
| `acquisition` / `observation` / `preparation` numeric dicts | `0.00%` | **DELETE.** Unused dead schema surface. |
| Runtime `provenance` enrichment inside `Presto.forward()` | bridge hack | **DELETE from model.** All metadata parsing belongs strictly in offline data curation, never inside `forward()`. |

### B. CONVERT FROM INPUT $\to$ SIMULTANEOUS OUTPUTS (Eliminate Sparse Conditioning!)
| Formerly an Input | Now Emitted Simultaneously as Outputs |
|---|---|
| `coreceptor` (`CD4` / `CD8`) | **Species- & receptor-agnostic sequence docking** `receptor_compat(mhc_ectodomain, receptor_seq)` taking required 4-domain MHC `(groove1, groove2, stalk1, stalk2)` (`α1, α2, α3, β2m` for Class I; `α1, β1, α2, β2` for Class II) and any effector receptor `(receptor_chain1, receptor_chain2)` — with friendly category → sequence API lookups (`resolve_mhc`, `resolve_receptor`) emitting standard `[human_CD8, human_CD4, coreceptor_independent, NKG2A/C, KIR]` simultaneously or any vertebrate receptor (mouse, chicken, cod, shark) without a mammalian enum! |
| `tcell_track` (`pmhc_multimer`, `soluble_factor_release`, `activation_or_proliferation`, `cytotoxicity`) | **All T-cell assay families emitted simultaneously** with distinct causal wiring (`pmhc_multimer` = Stage 2 intrinsic $K_d, t_{1/2}$ + TCR recognition, bypassing APC processing; functional assays = Stage 3 `N_surface` + TCR recognition + assay calibration). |
| `delivery` (`preformed_pmhc` vs. `peptide` vs. `endogenous`), `in_vivo_exposure`, `culture_protocol`, `apc_context` | **`preformed_pmhc`** is already the `pmhc_multimer` output; **`exogenous_peptide`** vs. **`endogenous_presented`** and **`exposure_regime`** (`infection/vaccine`, `cancer`, `naive/autoimmune`) become **distinct counterfactual output branches** (sharing one recognition latent + regime intercept) supervised wherever training labels exist — zero missing-input ambiguity at inference! |
| `assay_method` (`prep × mech × detector`) | **One shared Stage-1 intrinsic binding & kinetics block** across MHC-I and MHC-II emitting latent $(K_d, k_{\text{off}}, k_{\text{on}}, t_{1/2}, T_m)$ plus all calibrated assay-track readouts simultaneously. |

### C. KEEP (High Data Support) & BACKFILL-OR-DROP RULE
Every kept input must either already have strong corpus support OR be backfilled to broad coverage from public proteome resources before entering the model (no `0.0002%` orphan features!):

| Input Tier | Field | Current Support | Wave 8B Rule |
|---|---|---:|---|
| **Core Molecular (Always Present)** | `peptide`, `mhc[(groove1, groove2, stalk1, stalk2)]` | `100%` / `91.7%` *(96.3% direct 4-domain `mhcseqs 2.49.1` coverage; 100% with locus/species `B2M` fallback; friendly `resolve_mhc("HLA-A*02:01")` API)* | Required 4-domain MHC ectodomain across all jawed vertebrates; zero metadata shortcuts. *(Optional `tcr_a`/`tcr_b` stays isolated in a separate receptor wrapper until paired-TCR phase.)* |
| **Flanks & Precursor Context** | `source_n`, `source_c`, `n_terminus`, `c_terminus` | **`82.5%`** (`94–100%` MS/bulk; backfill T-cell `0% -> ~39%`) | Drives **precursor-aware** N-extension enumeration `q = source_n[-k:] + p` (`k = 0..4`) AND **destructive internal cleavage** avoidance! |
| **Cellular / Perturbation State** | `cell_type` (`70.9%`), `components` (`74.9%`, `71.8%` TPM), `interventions` (`11.0%`), `cytokines` (`2.5%`), `processing_pathways` (`0.6%`), `enzyme` (`100%` bulk) | Strong & perturbation-grounded | Unified conditioning for Stage 1–3 cellular reaction network & `MHCTraffickingModule`. |
| **Proteome-Backed Source Context** *(Backfill to >80% or Drop!)* | `source_expression` (ORF/gene TPM / matched proteomics), `source_degradation_flux` (SILAC half-life / rapid-DRiP pool), **residue-level** `local_topology_localization` (SignalP / DeepTMHMM / UniProt: cytosolic vs. ER-lumen vs. TM vs. extracellular), `local_structure` (AlphaFoldDB pLDDT, RSA, distance to IDR initiation site) | Currently `0%` / `0.0002%` | **Backfill automatically via UniProt + AlphaFoldDB + PaxDb/GTEx/Shapiro matched proteomics (same pattern as `FlankResolver`), OR remove unused slots if not backfilled!** |
| **Observation Apparatus** *(Stage 4 Only)* | `ms_assay` (7 LC-MS axes) | **`78.6%`** (`96–100%` elution/bulk) | Strictly confined to Stage 4 MS recovery & detectability model. |

---

## 2. Generative Causal Flux Architecture (4 + 1 Interpretable Quantities)

Instead of a binary eluted-ligand classifier, Presto computes a **single top-to-bottom causal DAG** emitting **five distinct, physically interpretable latent quantities** simultaneously for any input:

```text
Inputs (Minimal Supported Causal Set):
  Molecular:   peptide, mhc[(groove1, groove2)], source_n/c (+ termini)
  Source*:     [backfilled proteome context: ORF expr, deg flux, residue-level topology/loc, IDR/pLDDT]
  Cell State:  cell_type, APM components (KO + TPM), cytokines, interventions, pathways
  Apparatus:   ms_assay (Stage 4 observation model only)

─────────────────────────────────────────────────────────────────────────────────────────
QUANTITY 0 — Intrinsic pMHC Biophysics (Shared MHC-I & MHC-II Block)
  [Strict isolation: depends ONLY on (peptide, groove1, groove2); NO size-splitting heuristics]
  • GrooveGeometryModule v2 -> (open_n, open_c, pref_core_len, stretch_stiffness,
      bulge_stiffness, empty_a_pocket_cost, empty_f_pocket_cost, reg_beta_scale)
      - Single class-agnostic, length-agnostic physical scoring rule (size slices are strictly
        for post-hoc analysis, never baked into architecture or per-class decoy ranges!)
      - Asymmetric stretch (L_core < pref_core_len) vs. bulge (L_core > pref_core_len)
      - Uniform `_GAP_ID=20` vacant-pocket alignment whenever `core_len < 9` (no residue duplication)
      - One shared empirical background OTF decoy length distribution across ALL MHC (`5..42`,
        extending slightly below the shortest observed ligand) so both lower (Class I <7, Class II <11)
        and upper length cliffs emerge purely from data without per-class length splitting
  • PMHCBiophysicsCore   -> (log10_koff, log10_kon -> log10_kd, log10_half_life, tm, td50)
  • Shared AssayMeasurementLayer -> ALL (endpoint × prep × mech × detector) binding outputs

─────────────────────────────────────────────────────────────────────────────────────────
QUANTITY 1 — Intracellular Peptide Generation & Availability Flux:  log J_avail(p | source, cell)
  • Two-pool source degradation flux:  J_deg = f_rapid * J_transl + k_deg * P_mature
    (modulates by localization/topology + IDR/proteasome initiation accessibility)
  • Precursor-aware competing reaction network over N-extensions q in {source_n[-k:] + p}:
      J_avail(p) = sum_{q >= p} J_gen(q) * P_survive_internal(q) * P_route_transport(q) * P_trim(q -> p)
    explicitly scoring:
      (a) productive C/N terminal cleavage vs. DESTRUCTIVE internal cleavage inside p,
      (b) cytosolic survival vs. TAP transport of N-extended precursors (rescues P2-Pro!),
      (c) ERAP1/2 sequential trimming & over-trimming protection,
      (d) alternative routes: signal-peptide / TEIPP (ER-lumen), endosomal cathepsins, autophagy.
  • Direct supervision: MAPP proteasome degradome, in vitro digests, Shapiro TAP1/2/ERAP1/PSMB KOs,
    ERAP1/2 KD/OE/inhibitors, TEIPP/Morozov mechanistic datasets.

─────────────────────────────────────────────────────────────────────────────────────────
QUANTITY 2 — Mature pMHC Loading & Editing Rate:  log J_load(p, a | J_avail, Q0, trafficking, cell)
  • MHCTraffickingModule(g1, g2, cell_type, pathways) -> continuous route weights:
      (w_er_plc, w_tapbpr, w_endosomal_miic, w_autophagy_ii, w_tap_indep)
    ("where does this MHC live and how does it get loaded?")
  • Combines route-matched J_avail(p) + available receptive HLA capacity (B2M, NLRC5, IRF2, locus TPM)
    + association/affinity (k_on, K_d) + chaperone kinetic editing (tapasin/TAPBPR/HLA-DM/DO on k_off)
    + cell-state competition intercept (e.g., IFNγ global competing pool shift!).
  • Direct supervision: TAPBP/CALR/CANX/PDIA3/GANAB/SPPL3/TAPBPR/HLA-DM/HLA-DO KOs & titrations.

─────────────────────────────────────────────────────────────────────────────────────────
QUANTITY 3 — Steady-State pMHC Abundance (Surface & Intracellular):  log N_surface(p, a, c)
  • Physical steady-state balance:
      log N_surface(p, a, c) = log J_load(p, a, c) + log tau_residence(k_off, cell_state)
    separating high-flux loading from long-persistence surface accumulation, with an optional
    intracellular-retention offset for whole-cell lysate IP vs. intact-cell surface mild acid elution.
  • Direct supervision: isotope-calibrated quantitative MS (hipMHC-TMT, SureQuant, TOMAHAQ, LC-MRM,
    AQUA-PRM copies/cell & fmol), mild-acid surface vs. whole-cell IP, and functional T-cell assays.

─────────────────────────────────────────────────────────────────────────────────────────
QUANTITY 4 — Conditional MS Recovery & Identification Probability:  P(Y_{p,e}=1 | N, R, D)
  • Independent observation model (never leaks back into Q0–Q3!):
      - IP / wash recovery R(k_off, prep_protocol)
      - LC-MS/MS peptide detectability D(p, ms_assay) anchored on 4-protease bulk proteomics
        (+ ProteomeTools synthetic non-tryptic spectra when ingested)
      - Positive-unlabeled (PU) / calibrated observation likelihood:
          P(Y=1) = sigmoid(alpha_e + beta_e * log(1 + D * R * sum_a N_{p,a,c}))
        treating unobserved peptides as unlabeled evidence rather than hard biological zeros!

─────────────────────────────────────────────────────────────────────────────────────────
QUANTITY 5 — Sequence-Conditioned Effector Receptor Docking & Multi-Assay T-Cell Panels
  • Species- & receptor-agnostic docking:
      receptor_compat(mhc[(groove1, groove2, stalk1, stalk2)], receptor_seq)
    (friendly API maps `"CD8"`, `"CD4"`, `"NKG2A"`, `"KIR"`, `"mouse_CD8"`, `"shark_CD4"`, etc.
     to canonical amino-acid sequences via `resolve_receptor`; emits standard bundle simultaneously)
  • Peptide-intrinsic TCR-facing recognition + thymic foreignness
  • Emits all effector/assay tracks simultaneously for ANY MHC input:
      - pmhc_multimer:      f(Q0 [Kd, t_1/2], TCR_recog, compat)        [NO APC processing!]
      - functional_exog:    f(Q0 [Kd, t_1/2], TCR_recog, compat, regime) [exogenous peptide pulse]
      - functional_endog:   f(Q3 [N_surface], TCR_recog, compat, regime) [endogenous processing]
      - per-track readouts (ELISpot, ICS, proliferation, cytotoxicity) + ordinal intensity (low/med/high)
```

---

## 3. Phased Execution Plan (No Big-Bang Risk)

1. **Wave 8A (LIVE NOW on Colab L4):** Validate `GrooveGeometryModule` (`W8A1_topo` vs. `W8A2_seqonly`) — proves whether `(groove1, groove2)` sequence alone discovers continuous N/C openness and eliminates `grooves_on_same_chain` + `class_override`.
2. **Wave 8B-1 — Clean Corpus & Input Pruning:**
   - Materialize T-cell biological metadata + flanks directly into `tcell_cls1/2.parquet` and delete runtime `provenance` injection from `models/presto.py`.
   - Backfill **Tier-1/2 proteome-wide static features** (`local_topology_localization` via UniProt/SignalP/TM, `local_structure` via AlphaFoldDB pLDDT/IDR, `source_expression` / `degradation_flux` from PaxDb/Shapiro/SILAC) to `>80%` coverage across mapped human/mouse rows (dropping any field that stays sparse!).
   - Prune dead `0%` input fields (`class_override`, `ordinal_values`, `auxiliary_values`, `candidate_junctions`, empty numeric dicts).
3. **Wave 8B-2 — Unified Single-Pass Full-DAG & 4-Quantity Flux Factorization:**
   - Implement `Presto.predict_all(...)` emitting Q0–Q5 simultaneously from one shared forward pass.
   - Add precursor-aware N-extension & internal-cleavage scoring (`Q1`), `MHCTraffickingModule` (`Q2`), explicit `log J_load + log tau_res` steady-state abundance (`Q3`), `k_off`-aware IP recovery + PU MS observation (`Q4`), and simultaneous `CD8+` & `CD4+` assay-causal T-cell panels (`Q5`).
4. **Wave 8B-3 — Disambiguating Evaluation & Ablations:**
   - Hold out entire **source proteins, protein families, cell lines, HLA alleles, and laboratories** separately alongside our existing strict zero-overlap embargo, so every new source/flux feature must prove genuine out-of-protein & out-of-lab lift!
