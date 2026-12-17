# Presto V7 (`v7_holistic_learned`): Zero-Sidecar Holistic Gradient Flow + Wave 10 Multi-Modality Hitlist 2.127.0

- **Date:** 2026-12-13
- **Agent / Model:** Antigravity / Claude
- **Branch:** `feat/v6-unified-causal-presto`
- **Status:** Launching (Controlled `M` 3k on Colab L4 + Full-Corpus `L` 6k on Colab G4/A100)
- **Sealed Test Status:** `test_accessed = False` (strictly enforced across all Wave 10 shards via `ClassSeparatedProtectedIndex`)
- **Reference Spec:** [2026-12-13_presto-v7-zero-sidecar-holistic-gradient-flow.md](../../experiments/agents/claude/plans/2026-12-13_presto-v7-zero-sidecar-holistic-gradient-flow.md)

---

## 1. Architectural & Gradient-Flow Breakthroughs (`v7_holistic_learned`)

1. **Zero Sidecars / Zero Hardcoded Biological Scaffolding:**
   - **Q0 (`GroovePhysicsCore`):** Replaces `imgt_groove.py` (1,636 lines, `9×58` pocket table) and `groove_geometry.py` (`unified_candidates_v2` 8/9/10/15-mer slicing) with a **Learned Soft Structural Pocket Extractor** (`S = 32` learned pocket queries over raw `(groove1, groove2)` encoder states) + **groove-conditioned `L_p × S` bilinear peptide×pocket contact** (eliminating Class I `P2/P9` vs Class II `P1/P4/P6/P9` pocket collision) + **multi-scale continuous 1D core convolutions (`k ∈ {3, 5, 7, 9, 11}`)** + **learned groove-conditioned sharpness `β(g1, g2)`**.
   - **Q1 (`UnifiedProcessingAndFlux`):** `K = 4` unlabeled latent processing channels + enzyme-conditioned readouts (incl. native `erap1`) + zero-at-WT `apc_proc_shift` & `apc_proc_direct` + continuous yield calibration (`proc_yield_z`).
   - **Q2/Q3 (`UnifiedLoadingAndSurface`):** **Langmuir occupancy saturation** on `log10_kd` (eliminating cross-allele calibration drift from non-binding elution decoys) + zero `elut_contact` shortcut + calibrated quantitative abundance adapters.
   - **Q4 (`UnifiedMSObservationHead`):** **ZERO `peptide_biophys_25` sidecar** — pure sequence encoder + learned latent MS assay conditioning (exact `0.0` at `"unknown"`) + continuous MS1 intensity calibration.
   - **Q5 (`UnifiedEffectorAndTCellHead`):** **ZERO `HumanThymicIndex` sidecar** (`use_thymic_tolerance = False`) + **sequence-conditioned pMHC × Receptor recognition head** (`score_pmhc_receptor_pair`) enabling peptide-selective `NKG2A_CD94` vs `NKG2C_CD94` recognition on `HLA-E`.

2. **Holistic Gradient Flow (5 Severed Firewalls Fixed):**
   - **Firewall #1 (`log10_hl.detach()` in Q2/Q3):** Paired chaperone/KO contrasts (`compute_v6_apc_contrast_loss(..., unblock_hl_grad=True)`) flow **100% UN-DETACHED** gradients from `HLA-DM/DO`, `tapasin`, and `TAPBPR` contrasts directly into `log10_hl` through a zero-at-WT bounded kinetic-editing gate; bulk elution / Q4 IP-wash / Q5 T-cell use soft gradient scaling (`_grad_scale(..., 0.05–0.08)`).
   - **Firewall #2 (`log10_kd.detach()` in `log10_hl`):** Replaced with `_grad_scale(log10_kd, 0.25)` so stability data gently refines equilibrium binding.
   - **Firewall #3 (Cross-allele calibration):** Added **cross-allele (same-peptide)** pairwise ranking alongside within-allele ranking for `IC50`/`Kd` and continuous yeast display, plus **cross-receptor (same-peptide `NKG2A` vs `NKG2C`)** differential ranking!
   - **Firewall #4 (Unified All-Family FAMO):** Single FAMO balancer over ALL 11 supervised task families (`elution`, `affinity`, `yeast_continuous`, `stability`, `processing`, `quant_abundance`, `ms_detect`, `nk_receptor`, `tcell`, `docking`, `apc_contrast`) with exact Gate 1 microbatch parity.
   - **Firewall #5 (Decoy length mismatch):** Raised `parent_length_fraction` from `0.55` to `0.85` with `40 → 4` same-length online hard-negative mining.

---

## 2. Wave 10 Leak-Free Hitlist `2.127.0` Shards (`923,656` Specialized Rows)

Built by `data/build_wave10_holistic_hitlist.py` and uploaded to Modal Volume `presto-checkpoints:/2026-12-13_wave10-holistic-hitlist/` (all screened against `ClassSeparatedProtectedIndex`, `test_accessed=False`):

| Shard | Causal Stage | Datasets Included | Deduplicated Rows |
|---|---|---|---:|
| `wave10_yeast_continuous.parquet` | Q0 | `huisman_2023_mhc2`, `huisman_2022_pathogen_mhc2` (incl. `below_lod`), `holec_2025_class1` (incl. `below_lod`), `rappazzo_2020_scmhc2` (+119 exact IC50) | **777,900** |
| `wave10_q1_processing_full.parquet` | Q1 | `soh2024_digestion` (c20S + yield), `invitrospi`, `zittlau`, `merops` CatS/L, `deeptap`, `peters_2003_tap` (continuous), `maben_2021_erap1_kinetics` | **60,888** |
| `wave10_q4_ms1_detect.parquet` | Q4 | `proteometools_ms1` (synthetic non-tryptic MS1 observed + continuous intensity + `planned_unobserved` negatives) | **21,184** |
| `wave10_q5_nk_receptors.parquet` | Q5 | `huisman_2023_hlae_nkg2x` (`HLA-E*01:03` × `NKG2A_CD94`/`NKG2C_CD94`), `lin_2023_hlae_sp_nkg2` | **42,955** |
| `wave10_q3_quant_abundance.parquet` | Q3 | `bergseng_2015_dq` (HLA-DQ), `pollock_2021_tomahaq`, `wu_2019_lc_mrm` (`copies_per_cell`), `morales_2025_hlag_hcmv` | **20,729** |

---

## 3. Tested Conditions

| Arm | Variant | Preset / Params | Corpus | Steps | GPU | Launch Command |
|---|---|---|---|---:|---|---|
| `v7_m_3k` | `v7_holistic_learned` | `M_5.3M` (`8.25M`) | `uniform_450k` + Wave 10 | 3,000 | Colab `L4` | `PRESTO_GPU=L4 reproduce/launch.sh v7_m_3k` |
| `v7_l_full` | `v7_holistic_learned` | `L_15M` (`21.43M`) | `full` uncapped + Wave 10 | 6,000 | Colab `G4` | `PRESTO_GPU=G4 reproduce/launch.sh v7_l_full` |

*(Results table to be populated upon completion of validation checkpoints.)*
