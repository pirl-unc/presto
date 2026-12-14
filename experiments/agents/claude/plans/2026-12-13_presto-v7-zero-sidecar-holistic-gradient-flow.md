# Presto V7 Architecture & Data-Flow Spec: Zero-Sidecar Holistic Gradient Flow

- **Date:** 2026-12-13
- **Branch:** `feat/v6-unified-causal-presto`
- **Status:** Proposed Spec (Pre-Implementation)
- **Trigger:** User directive — *"Be critical of sidecars and hardcoded constants, make a structure to make gradients/information holistically flow from all hitlist data, esp interesting data."*

---

## 1. Ruthless Audit: Sidecars, Hardcoded Constants, and Severed Gradients

### A. Sidecars & Hardcoded Biological Scaffolding (2,788 lines outside `presto_v6.py`)

| Module / Location | Lines / Constant | Why It Hurts Generalization & Elegance | Replacement in V7 |
|---|---:|---|---|
| `models/imgt_groove.py` (`POCKET_SLOT_SCHEME_UNION58`) + `_UnifiedPocketBasis` (`presto_v6.py:292-433`) | 1,636 lines; hardcoded `9` core positions × `58` IMGT slots; unconditioned `pep_u` | (1) Fails or degrades on divergent MHC/non-classical/fish/avian sequences lacking canonical IMGT anchors. (2) Unconditioned `pep_u` causes **Class I (`P2/P9`) vs. Class II (`P1/P4/P6/P9`) pocket collision**. (3) Hardcodes a 9-mer core assumption. | **Learned Soft Structural Pocket Alignment**: `S=32` learned pocket query vectors attend directly over raw `(groove1, groove2)` encoder states → `M ∈ R^{S×d}` pocket bank + **groove-conditioned** `L_p × S` bilinear peptide×pocket contact tensor (ZERO IMGT table, ZERO 9-mer assumption). |
| `models/groove_geometry.py` (`unified_candidates_v2_cached`) | 284 lines; hardcoded `8/9/10/15`-mer core slicing, `_GAP_ID=20`, bulge/overhang rules | 21.3% of Class II 15-mers picked bogus full-span 15-mer bulged cores in our `v4` forensic audit; arbitrary lengths (`5..40`) forced into hand-enumerated registers. | **Continuous Multi-Scale Core Pooling (`k ∈ {3, 5, 7, 9, 11}`)** over the `L_p × S` peptide-pocket representation with a **learned groove-conditioned sharpness `β(g1, g2)`** (soft partition function over continuous sequence spans, zero discrete candidate enumeration!). |
| `models/thymic_tolerance.py` (`HumanThymicIndex`) | 362 lines; external human proteome k-mer lookup | Species-biased heuristic sidecar; Codex #217 flagged host mismatch; user explicitly skeptical of hallucinated priors. | **Delete from V7 forward path** (keep disabled / deprecated). Learn self/foreign & T-cell propensities strictly from data + MHC/peptide/receptor representations. |
| `models/ms_assay.py` (`peptide_biophys_25`) | 322 lines; 25 hand-engineered AA physicochemical scalars (GRAVY, charge, etc.) | Redundant hand-crafted feature sidecar duplicating what the shared sequence encoder learns far better when supervised directly by `77,787` synthetic non-tryptic MS1 rows (`proteometools_ms1`). | Keep **only** the `MSAssayLayer` experimental metadata conditioning (instrument, fragmentation, alkylation/modification bias); drop `peptide_biophys_25` from V7 `pep_detect_head` and supervise directly on `proteometools_ms1`. |
| Hardcoded scalar constants in `presto_v6.py` | `2.6`, `2.7`, `9.0`, `15.0`, `1.5`, `-0.5`, `c_val=-0.5/-1.0`, `pathway_flux_suppress_raw=1.5`, `ciita_class2_suppress_raw=1.5` (`:687, 989, 1006, 1381-1590`) | Forces fixed midpoints, class-era length knots (`9`, `15`), and arbitrary perturbation magnitudes instead of learning them from data. | Replace length knots with continuous positional/log-length Fourier features; replace hardcoded `c_val` magnitudes with learned per-state (`lost`, `reduced`, `overexpressed`, `inhibited`, `stimulated`) embeddings; initialize affine centers smoothly from data statistics. |
| Manual loss-weight constants outside FAMO (`train_v6.py:867-911`) | `0.25`, `docking_loss_weight`, `apc_contrast_weight`, `allele_swap_weight`, `pres_residual_l2`, `ms_response_l2` | Unbalanced gradient norms across heterogeneous modalities; newly added datasets (`processing`, `ms_detect`, `apc_contrast`, `docking`) bypass FAMO completely. | **Unified All-Family FAMO** covering ALL active supervised task families in every step, with explicit bounded regularization. |

---

### B. Severed Gradient Firewalls Blocking Biological Information Flow

| Severed Wire | Exact Location | What Information Is Lost | V7 Holistic Fix |
|---|---|---|---|
| **Firewall 1:** `hl_det = log10_hl.detach()` in Q2/Q3 | `models/presto_v6.py:1953` | **536,000+ rows of chaperone kinetic-editing contrasts** (`olsson_2022_dodm_ratio` 381k, `kaur_2023_b44_tapasin` 63k, `altenburg_2026_mouse_tapbpr` 32k, `pxd054743_b44_tapasin_focusing` 19k, `aflalo_2025_b44_tapbpr` 17k, `alvaro_benito_2018_hla_dm` 5.2k, `mcshan_morozov_2021_tapbpr` 1.1k, `bashirova_2020_tapasin_dependence` 97) — which biologically **directly assay `k_off` / kinetic stability** — send **ZERO gradient** to `log10_hl`! | **Split gradient routing by supervision type:** (a) Chaperone editing & `apc_contrast` rows flow **100% un-detached** gradients into `log10_hl` through a bounded kinetic-editing interaction; (b) Bulk MS elution / Q4 IP-wash / Q5 T-cell use a **soft gradient scaler** (`_grad_scale(x, λ)` with `λ = 0.05–0.10`) so kinetic stability receives weak consistent signal without ever being swamped by 2M elution rows! |
| **Firewall 2:** `log10_kd.detach()` in `log10_hl` | `models/presto_v6.py:989, 1197` | Clean `half_life`, `Tm`, and `Td50` measurements cannot refine `log10_kd` or shared pocket geometry. | Replace hard `.detach()` with `_grad_scale(log10_kd, 0.25)` so stability measurements gently regularize equilibrium binding without distorting `IC50` calibration. |
| **Firewall 3:** Linear `aff_drive = s * (c - log10_kd)` in Q2/Q3 | `models/presto_v6.py:1952` | Unbounded linear gradient from easy non-binding elution decoys (`>50 µM`) causes massive **cross-allele `IC50` calibration drift** (`+0.75..+1.05 log10 nM` on low-MS-depth alleles; same-peptide cross-allele Class II Spearman = `0.2239`!). | **Langmuir saturation** (`-lin_w * log10_kd + sat_g * sigmoid(-sat_s * (log10_kd - sat_c))`) — physically models fractional MHC occupancy `θ = [P]/(K_d + [P])` AND automatically zeroes elution decoy gradients once a peptide is clearly non-binding! |
| **Firewall 4:** Within-allele-only pairwise ranking | `training/train_v6.py:741` | `IC50` pairwise loss never compares the **same peptide across different alleles**, leaving allele baselines uncalibrated. | Add **cross-allele (same-peptide) pairwise ranking** alongside within-allele ranking for `IC50`, continuous yeast-display enrichment, and stability. |
| **Firewall 5:** `elut_contact` bypass & `pmhc_pres_res` shortcut | `models/presto_v6.py:1019, 1994` | Lets presentation bypass Q0 intrinsic binding (`Pure-Physics` lags `Pres`). | Remove `elut_contact` completely (already `0` in `v0`); route all intrinsic pMHC recognition through `z_bind` + calibrated `(log10_kd, log10_hl)`. |

---

## 2. Full `hitlist 2.126.0` Goldmine Integration Plan (6.07M Specialized Rows)

Every modality maps into ONE clean **Causal Node → Assay Adapter** contract, with strict `ClassSeparatedProtectedIndex` decontamination (`test_accessed=False`):

| Causal Stage | `hitlist 2.126.0` Datasets | Rows | Currently Used? | How V7 Connects It (Gradients & Readout) |
|---|---|---:|---|---|
| **Q0: Binding (Continuous Yeast Display)** | `rappazzo_2020_scmhc2_yeast` (457k), `huisman_2023_peptide_display_mhc2` (216k), `huisman_2022_pathogen_scmhc2` (102k), `holec_2025_sct_class1_yeast` (68k) | **842,827** | Crushed into binary `qual_binding` | **Dedicated continuous monotone assay head** (`slope_d * (-log10_kd) + bias_d + z_bind_adapter`) with per-dataset Huber + within-allele & cross-allele rank loss. Zero processing/MS confound → massive Class II & Class I binding lift! |
| **Q0: Non-Mammalian & Non-Classical MHC** | `halabi_2021_chicken_blb2` (18.4k), `harrison_2026_chicken_bf2_2101` (3.8k), `cagi_2026_cyhv2_mhcii` (276, **fish!**), `morales_2025_hlag_hcmv` (45, HLA-G), `bergseng_2015_dq` (**686k HLA-DQ!**) | **708,998** | Mostly unused / eval-only | Ingest non-heldout species/alleles (strictly keeping held-out zero-overlap evaluation species/alleles sealed!) directly into Q0/Q3 via sequence-only soft pocket alignment (no IMGT failure on fish/chicken/HLA-G!). |
| **Q1: Direct Processing & Trimming** | `soh2024_digestion` (**280.7k**), `invitrospi_2023_proteasome` (30.1k), `merops_2022_endolysosomal_proteases` (15.9k), `zittlau_2025_intact_degradomics` (8.1k), `deeptap` (868), `peters_2003_tap_affinity` (613), **`maben_2021_erap1_kinetics` (108)** | **336,361** | Only 33.6k used | Conditioned enzyme/transporter readout over the learned `K=4` latent processing channels (`z_proc_k`), including continuous regression for `peters_2003_tap_affinity` (`tap_ic50`) and `maben_2021_erap1_kinetics` (`erap_trimming_rate`). |
| **Q1/Q2/Q3: Perturbation & Chaperone Contrasts** | `shapiro_2025_hap1` (2.39M), `olsson_2022_dodm_ratio` (381k), `a375_2025_erap1_ko_inh` (355k), `goldberg_2025_mapp` (253k), `wolf_levy_2018_mapp*` (159k), `kaur_2023_b44_tapasin` (63k), `chen_2020_b51_erap1_kd` (43k), `sanz_bravo_2018b_erap2_oe` (33k), `nanaware_2024_lymph_dc` (33k), `altenburg_2026_mouse_tapbpr` (32k), `temponeras_2022_erap2i` (30k), `pxd054743_b44_tapasin_focusing` (19k), `aflalo_2025_b44_tapbpr` (17k), `alvaro_benito_2018_hla_dm` (5.2k), `mcshan_morozov_2021_tapbpr` (1.1k), `bashirova_2020_tapasin_dependence` (97), `welsh_2020_h2o_ko` (314) | **3,814,915** | Partial (`v2` contrasts; `log10_hl` detached!) | Stratified sampling across ALL perturbation targets (`TAP1/2`, `TAPBP`, `TAPBPR`, `ERAP1/2`, `HLA-DM/DO`, `PSMB8/9/10`, `B2M`, `CIITA`, `IFNG`, `DC vs B-cell`) with **UN-DETACHED chaperone → `log10_hl` gradient flow** and **un-detached protease/ERAP/MAPP → `z_proc` gradient flow**. |
| **Q3: Quantitative Surface Copy Numbers** | `stopfer_2020_hipmhc_tmt` (165k), `stopfer_2021_surequant_isomhc` (30k), `pollock_2021_tomahaq` (18k), `wu_2019_lc_mrm` (273) | **213,370** | Unused for absolute scale | Continuous log-abundance readout on `log_n_surface` with per-study scale/offset calibration (Huber + within-sample rank loss) → pins quantitative surface copy number! |
| **Q4: Pure Synthetic MS1 Detectability** | `proteometools_ms1` (**77,787** synthetic non-tryptic MS1 rows!) | **77,787** | **Unused!** | Direct continuous + detection supervision on `Q4.ms_detectability` with ZERO MHC/processing input → isolates MS ionization/fragmentation cleanly from biological `Q3` presentation! |
| **Q5: Sequence-Conditioned Receptor Recognition** | `huisman_2023_hlae_nkg2x` (**51,471**), `lin_2023_hlae_sp_nkg2` (264), `sim_2021_kir2dl2_3_hlac` (206), `murakoshi_2025_kir2dl2_hlac12` (132), `nk_degranulation_ifng` (72) + existing CD8+/CD4+ T-cell | **52,145+** | **Unused!** | Feed actual **receptor extracellular sequence** (`NKG2A`, `NKG2C`, `CD94`, `KIR2DL2`, `KIR2DL3`, `CD8α/β`, `CD4`) through the shared sequence encoder → **pMHC (`z_bind`, `mhc_4d`) × Receptor (`z_rec`)** bilinear/cross-attention docking head! |

---

## 3. Presto V7 (`v7_holistic_learned`) Architecture Specification

High-level causal DAG preserved strictly (zero sidecars, zero hardcoded `9`-mers / `58`-slots / IMGT / class flags):

```
[Shared Sequence Encoder] (peptide, N/C flanks, MHC groove1/2, stalk1/2, immune receptor)
        │
        ├─────────────────────────────────────────────┐
        ▼                                             ▼
[Q0: Soft-Pocket Binding & Kinetic Stability]   [Q1: Multi-Channel Processing]
  • Learned Soft Pocket Extractor:                • Flank+Peptide multi-scale Conv/Attn
    S=32 learned pocket queries attend over         → K=4 unlabeled latent channels z_proc [N, K, d]
    raw (groove1, groove2) → M_pockets [S, d]     • Learned perturbation/cell-state encoder
  • Groove-Conditioned Peptide×Pocket Contact:      (zero-at-WT residual, learned state embeds)
    C[i, s] = <f_pep(p_i, g_ctx), f_mhc(M_s)>       → shifts z_proc (supervises MAPP/ERAP/proteasome!)
    + 2x Pair-Biased Cross-Attn + Peptide SA      • Enzyme/transporter-conditioned Q1 readouts
  • Multi-Scale Continuous Core Pooling:            (20S/i20S, CatS/L, TAP, ERAP1, degradomics)
    conv kernels k∈{3,5,7,9,11} + groove-cond β
    → z_bind [N, d], log10_kd, log10_hl, Tm/Td50
  • Soft-gradient coupling:
    log10_hl ← _grad_scale(log10_kd, 0.25) + f(z_bind)
  • Assay adapters: IC50/Kd/EC50, qual, continuous
    yeast display (per-dataset affine + rank)
        │                                             │
        └──────────────────────┬──────────────────────┘
                               ▼
                 [Q2/Q3: Surface Presentation]
                   • Langmuir saturation on log10_kd:
                     aff_occ = -w_lin*kd + g*sigmoid(-s*(kd - c))
                   • Chaperone kinetic-editing interaction:
                     UN-DETACHED log10_hl for KO/chaperone contrasts;
                     _grad_scale(log10_hl, 0.08) for bulk elution!
                   • Learned MHC-gated mixture over K=4 z_proc channels
                   • Zero-at-WT FiLM + bilinear context modulation (z_ctx)
                   • Outputs: z_pres [N, d_pres], log_n_surface (pure causal, ZERO elut_contact shortcut!)
                   • Continuous TMT/SureQuant abundance readout
                       ┌───────┴───────┐
                       ▼               ▼
              [Q4: MS Observation]  [Q5: Receptor & T-Cell]
              • Pure seq encoder      • Sequence-conditioned pMHC × Receptor
                + MSAssayLayer          (CD8, CD4, NKG2A/C-CD94, KIR2DL2/3)
                (NO biophys25!)       • Per-assay-family T-cell heads
              • Supervised by 78k       (multimer/exog strictly APC-free!)
                proteometools_ms1     • _grad_scale(log10_hl, 0.08)
```

### Hard Causal Invariants (Verified by Unit Tests & Gate 4)
1. **Intrinsic Q0 invariance:** Changing flanks, cell type, KOs, cytokines, or MS instrument yields `max |Δlog10_kd| == 0.0`, `max |Δlog10_hl| == 0.0`.
2. **Q4 MHC invariance:** Changing MHC groove/stalk yields `max |Δms_detectability| == 0.0`.
3. **Q5 multimer / exogenous APC invariance:** Changing flanks, cell type, or KOs yields `max |Δpmhc_multimer| == 0.0` and `max |Δexogenous_tcell| == 0.0`.
4. **Zero-at-WT exactness:** Wild-type unperturbed context produces exact `0.0` perturbation delta in Q1 and Q2/Q3.
5. **Zero sidecars / zero class flags:** `v7_holistic_learned` never imports or calls `imgt_groove`, `groove_geometry.unified_candidates_v2`, `thymic_tolerance`, or `peptide_biophys_25`.

---

## 4. Every-Batch Multi-Modality Sampling, Smart Negatives & Unified Optimization

1. **Every-Batch Coverage:** Every logical optimizer step contains real supervision across ALL 9 biological families:
   - `elution` (Class I + Class II + multi-species + `bergseng_2015_dq`)
   - `affinity` (exact/censored IC50/Kd + cross-allele & within-allele ranking)
   - `yeast_continuous` (`843k` continuous yeast-display enrichment curves)
   - `stability` (`half_life`, `Tm`, `Td50`, unit-suspect studies strictly rank-only)
   - `processing` (`soh2024_digestion` 281k, `invitrospi`, `merops` CatS/L, `zittlau`, `deeptap`, `peters_2003_tap`, `maben_2021_erap1`)
   - `apc_contrast` (stratified across all 40+ KO/chaperone/cytokine/cell-type perturbation buckets — un-detached into `log10_hl` and `z_proc`!)
   - `quant_abundance` (`stopfer` TMT/SureQuant, `pollock`, `wu` calibrated copy numbers)
   - `ms_detect` (`proteometools_ms1` 78k synthetic non-tryptic MS1!)
   - `tcell_and_receptor` (CD8+/CD4+ 4 assay families + `52k` `NKG2A/C` & `KIR` sequence-conditioned receptor binding!)
2. **Smart Negatives (Calibrated Real:Synthetic Ratios Preserving Signal):**
   - **Length-matched proteome decoys (`parent_length_fraction = 0.85`):** Matches the 100% length-matched Class I/II Part B evaluation distribution instead of wasting 45% of Class II decoys on trivial 5–10mers!
   - **Online same-length hard-negative mining (`40 → 4`):** Focuses Class I & Class II pocket learning on near-miss motif decoys.
   - **Bounded length-matched `allele_swap` (`w=0.05`, `margin=1.5`, `T=0.50`):** Equal coverage for Class I and Class II, teaching cross-allele specificity without collapsing multi-allelic binders.
   - **Enzyme-specificity negatives for Q1:** Real non-cleavage sites from the same source proteins + enzyme-mismatched positive sites (e.g., 20S cleavage sites as context-distinct from Cathepsin S sites).
   - **Real paired biological controls for Q2/Q3:** WT vs KO / inhibitor / cytokine pairs (not synthetic perturbations!).
3. **Unified All-Family FAMO:** Single FAMO balancer across all active task families (eliminating ad-hoc manual loss weights) + full-batch microbatch-invariant normalization (Gate 1 exact parity!).

---

## 5. Phased Execution & Verification Plan

1. **Phase 1 — Build Wave 10 Holistic Hitlist `2.126.0` Shards (Local, leak-free `test_accessed=False`):**
   - New builder `data/build_wave10_holistic_hitlist.py` producing leak-free parquet shards (all filtered through `ClassSeparatedProtectedIndex` + receipt JSON) and uploaded to Modal Volume `presto-checkpoints:/2026-12-13_wave10-holistic-hitlist/`:
     - `wave10_yeast_continuous.parquet` (`rappazzo`, `huisman`, `holec` continuous enrichment)
     - `wave10_q1_processing_full.parquet` (`soh2024_digestion`, `invitrospi`, `merops`, `zittlau`, `deeptap`, `peters_2003_tap`, `maben_2021_erap1`)
     - `wave10_q4_ms1_detect.parquet` (`proteometools_ms1` 78k synthetic non-tryptic MS1)
     - `wave10_q5_nk_receptors.parquet` (`huisman_2023_hlae_nkg2x`, `lin_2023`, `sim_2021`, `murakoshi_2025` with exact receptor sequences!)
     - `wave10_q3_quant_abundance.parquet` (`stopfer_2020`, `stopfer_2021`, `pollock_2021`, `wu_2019`, `bergseng_2015_dq`)
     - `wave10_nonmammalian_mhc.parquet` (training-eligible non-heldout avian/fish/HLA-G rows, strictly excluding all held-out eval species/alleles!)
2. **Phase 2 — Implement `v7_holistic_learned` + Holistic Gradient Wiring:**
   - Implement `v7_holistic_learned` in `models/presto_v6.py` (Soft Structural Pocket Alignment `S=32`, groove-conditioned `L_p × S` contact, continuous multi-scale core pooling `k={3,5,7,9,11}`, Langmuir occupancy, `_grad_scale` soft gradient routing, un-detached chaperone → `log10_hl`, zero `biophys_25`, zero IMGT/9-mer/thymic sidecars, sequence-conditioned multi-receptor Q5).
   - Implement unified all-family FAMO, cross-allele + within-allele pairwise ranking, continuous yeast/abundance/MS1/ERAP/NK-receptor losses in `training/train_v6.py`.
   - Wire Wave 10 shards + `0.85` length-matched `40→4` HNM + every-batch multi-modality sampler in `scripts/runplz_presto_v6.py`.
3. **Phase 3 — Unit & Gate Verification:**
   - Add dedicated tests in `tests/test_presto_v6.py` proving:
     - Zero sidecar calls in `v7_holistic_learned`
     - Exact non-zero gradient flow from chaperone contrasts → `log10_hl`, from stability → `log10_kd`, from `proteometools_ms1` → `Q4`, from `NKG2A/KIR` → `Q5` receptor docking, and from `soh2024`/ERAP → `Q1`
     - Exact causal invariance (`diff == 0.0` for Q0 context/flank/MS invariance, Q4 MHC invariance, Q5 multimer/exogenous APC invariance, zero-at-WT exactness)
     - Exact microbatch parity (Gate 1) under unified all-family FAMO
   - Run `pytest`, `ruff check`, `ruff format --check`, `ty check --error-on-warning`.
4. **Phase 4 — Controlled Ablation & Scale-Up (Colab L4 → G4 → A100):**
   - Run controlled `M_5.3M` 3,000-step benchmark on the free Colab `L4` slot directly comparable to the 5-version sweep (`v0..v5`), verifying simultaneous gains on `IC50 I`, `IC50 II`, `1:999 II`, `HL74`, `1:999 I`, `CD8+`, `Chicken II (0 overlap)`, and `MS1`/`NK-receptor`/`Chaperone KO` probes.
   - Promote to `L_15M` full-corpus run on Colab `A100`/`G4` once `M` proves clear lift across all 4 Codex Release Gates.
