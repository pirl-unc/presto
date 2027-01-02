# PrestoV6.5 Synthesis & Scale-Up Spec (`v4_dual_geom_latent` + Full-Batch Perturbation Stratification + MEROPS Cathepsin Q1 + `L_15M` Full-Corpus Scaling)

Date: 2026-12-13  
Branch: `feat/v6-unified-causal-presto`  
Status: Prospective design derived directly from the controlled 5-version causal latent architecture spectrum (`experiments/2026-12-13_0105_antigravity_presto-v6-5version-causal-latent-spectrum/`).

---

## 1. Evidence Summary from the Controlled 5-Version Sweep (`uniform_450k`, `M_5.3M`, `bs=256`, `lr=3.5e-4`, `seed=42`, `use_thymic_tolerance=False`)

| Axis | Winner in 5-Version Sweep | Quantitative Evidence (Held-Out Val) | Root Cause / Mechanistic Takeaway |
|---|---|---|---|
| **Q1/Q2/Q3 Presentation, Class II & T-Cell** | **`v4_dual_proc_latent`** | Already @ Step 2k: **1:999 I `0.2246` (`96.8%` MHCf 2.3)**, **1:99 II `0.2750`/`0.2917` (`63.5%`/`67.3%` NMPII 4.3, `+8.3pp` over `v5`!)**, **1:999 II `0.0917`/`0.1083` (`~2×` `v1`/`v3`/`v5`)**, **`CD8+ = 0.656` (`100.8%` MHCf 2.3!)**, **`CD4+ = 0.560` (`MM 0.587`)**, ZERO shortcut gap (`Phys == Pres`), Gates 1/2/4 `PASS`. | Dual-compartment latent vectors (`z_cyto, z_endo`) + learned 2-way MHC+`z_ctx` soft compartment gate + general FiLM/bilinear `z_pres` (exact 0 at WT) removes `v5`'s rigid 5-route mass-action scalar bottleneck while preserving clean cytosolic vs. endosomal pathway separation. |
| **Q0 Kinetic Stability (`Clean HL74`)** | **`v5_biophys_fixed`** | @ Step 3k: **`Clean HL74 = 0.2638` (`77.1%` NMPstab 1.0)**, **`I__fluorescence__clean = 0.628` (`183.5%`!)**, monotonically improving (`0.146 -> 0.240 -> 0.264`), Gate 2 `PASS`. | `GrooveGeometryModule` (detached from Q2–Q5, `beta >= 1.0`) provides crisp closed-end Class I overhang penalties + PFR gating on non-9-mer peptides (`I__radioactivity__clean` is 89% 8/10/11-mers), improving register pooling for decoupled `koff_head`. |
| **Unseen Cross-Species & Direct Q1 Processing** | **`v1_minimal_latent`** | **`chicken_clsII_BLB_02_01` (`0` overlap rows!) = `0.8356` AUROC (`0.405` PPV)** vs `v3` `0.807` / `v5` `0.711`; **`pig_clsI_SLA` = `0.9020`** vs `0.760`/`0.752`; **Q1 `DeepTAP = 0.8772`, `i20S = 0.7531`** vs `v5` `0.6532`. | (1) Latent Conv1d+MLP `z_proc` beats hand-coded `n_cut + c_cut - destructive` cleavage formulas by `+10pp` on `i20S`. (2) `pocket_basis` had `pocket_lr_mult=2.5` + **`weight_decay=0.0`**, causing slight human-allele overfitting vs. shared cross-attention on unseen chicken/pig alleles. |
| **Zero-Shot KO Counterfactuals (`B2M_KO`, `CIITA_KO`, `TAP1_KO`)** | `v5` (hardcoded) vs `v4` (learned) | `v4` learned `TAP1_KO_canon = -0.081`, `TAP1_KO_teipp = +0.233`, `IFNG = +0.614 / +0.080` purely from data, but `B2M_KO` was only `+0.015` because `apc_buckets` grouped all 11 `shapiro_2025_hap1` KOs (`201,573` `hap1_b2m_ko` rows!) into 1 bucket (`0.13` `B2M_KO` rows/batch!). | Stratifying `apc_buckets` by `(dataset_id, perturbation_target)` and bumping `apc_batch: 32 -> 64` puts EVERY real experimental KO (`B2M`, `TAP1`, `TAP2`, `TAPBP`, `ERAP1`, `CALR`, `CANX`, `PDIA3`, `HLA-DM`, `HLA-DO`, `IFNG`, `epoxomicin`) into EVERY training batch — zero hardcoded KO barriers needed! |

---

## 2. Synthesized Architecture: `v4_dual_geom_latent`

Keep the exact minimal 4-block `Observation` contract, zero sidecars, strictly sequence-only (`0.0` class-label diff across Q0/Q3/Q4/Q5), and `use_thymic_tolerance=False` default:

1. **Q0 (`GroovePhysicsCore`):**
   - `v4_dual_proc_latent`'s explicit 9-slot `[R, 9, d]` register extraction + sequence-only IMGT groove slot embeddings + unblurred 9×58 `pocket_basis` **WITH proper regularization** (`pocket_lr_mult=1.25`, normal `weight_decay=0.01` on `pocket_basis` factors, `dropout=0.15`) so cross-attention preserves `v1`'s `0.836+` unseen Chicken II / `0.902` Pig I generalization while `pocket_basis` sharpens human Class I/II anchor pockets!
   - **ADD `v5`'s clean detached `GrooveGeometryModule`** (`use_topology_hint=False`, `asymmetric_stretch_bulge=True`, `reg_beta_scale >= 1.0`, closed-end `open_n`/`open_c` strictly inside Q0 for register energy & PFR gating — NEVER feeding Q2–Q5!) + **decoupled kinetic stability head** (`log10_hl = hl_bias + slope*(2.6 - log10_kd.detach()) + koff_head(z_bind)`).
2. **Q1 (`UnifiedProcessingAndFlux`):**
   - `v4_dual_proc_latent`'s **dual-compartment latent processing** (`z_proc` cytosolic, `z_endo` endosomal — NO rigid cut-site flux equations) + exact-zero-at-WT `apc_vec`.
   - Upgrade direct Q1 supervision (`wave9c_q1_direct_cleavage_v2.parquet`) to add **15,380 real MEROPS human endolysosomal cathepsin/legumain cleavage sites (`CTSS`, `CTSL`, `LGMN`, `CTSK`, `CTSV`, `CTSE`, `CTSD`, `CTSB`)** directly supervising `z_endo` (`endo_cleavage`), plus **`peters_2003_tap_affinity` (`613` TAP binding rows)** supervising `z_proc`!
3. **Q2/Q3 (`UnifiedLoadingAndSurface`):**
   - `v4_dual_proc_latent`'s **learned 2-way MHC+`z_ctx` soft compartment gate** + **general FiLM/bilinear `z_pres`** (exact 0 at WT, ZERO rigid 5-route scalar bottlenecks or hardcoded KO barriers).
4. **Q4 (`UnifiedMSObservationHead`) & Q5 (`UnifiedEffectorAndTCellHead`):**
   - Preserve exact Q4 MHC-independent `ms_detectability` + Q5 delivery-gated exogenous/multimer isolation + 4 distinct per-family T-cell heads (`pmhc_multimer`, `soluble_factor_release`, `activation_or_proliferation`, `cytotoxicity`) + 4-domain MHC × CD8/CD4 docking.

---

## 3. Data Mix, Batch Stratification & Scaling Strategy (Path to >100% SoTA on Every Metric)

1. **Full-Batch Real Experimental Gene-KO Stratification (`scripts/runplz_presto_v6.py`):**
   - Group `apc_buckets` by `(dataset_id, perturbation_target)` (instead of `dataset_id` alone) so all 11 `shapiro_2025_hap1` CRISPR KOs (`B2M_KO`, `TAP1_KO`, `TAP2_KO`, `TAPBP_KO`, `ERAP1_KO`, `CALR_KO`, `CANX_KO`, `PDIA3_KO`, `IRF2_KO`, `GANAB_KO`, `SPPL3_KO`), `olsson_2022_dodm_ratio`, `alvaro_benito_2018_hla_dm`, `a375_2025_erap1_ko_inh`, `kaur_2023_b44_tapasin`, `altenburg_2026_mouse_tapbpr`, `goldberg_2025_mapp`, `wolf_levy_2018_mapp_epoxomicin`, and `wolf_levy_2018_mapp_cytokine_timecourse` get balanced per-perturbation sampling (`apc_batch=64`) in EVERY step.
2. **Direct Endosomal (`z_endo`) & Cytosolic (`z_cyto`) Q1 Supervision in Every Batch:**
   - Stage `wave9c_q1_direct_cleavage_v2.parquet` (adding MEROPS cathepsins + Peters TAP on top of InVitroSPI + Zittlau + DeepTAP, protein-disjoint 80/20 split, screened against `ClassSeparatedProtectedIndex`, `test_accessed=False`).
   - Stratify `q1_buckets` by `(source, enzyme)` so proteasome 20S/i20S, TAP, AND cathepsins (`CTSS`/`CTSL`/`LGMN`/...) all appear in every batch (`n_proc = 16`).
3. **Class II & Affinity Throughput on Full Uncapped Corpus (`L_15M`, 10,000 steps):**
   - At `M_5.3M` / `3k` steps / `uniform_450k`, `affQ_II` (`63k`) saw only `1.3` epochs and `elut_II` (`350k`) saw only `0.43` epochs.
   - Stage 1 (Controlled Validation): Run `v4_dual_geom_latent` at `M_5.3M`, `3,000` steps, `uniform_450k` to verify apples-to-apples superiority over `v1..v5` across HL74, Class I/II, CD8+/CD4+, Cross-Species, Q1, and KO counterfactuals.
   - Stage 2 (SoTA Scale-Up): Run `v4_dual_geom_latent` at **`L_15M`** on the **full uncapped corpus** (`pool_cap_mode="auto"` on high-RAM GPU: `2.0M` elut_I + full `elut_II` + full `affQ_I/II` + `302k` APC contrasts + `wave9c_q1_direct_cleavage_v2`) for **10,000 steps** with `n_elut_ii = 22%`, `n_aff_qii = 13%`, `n_stab = 9%`, `apc_batch = 64`, bounded equal Class I/II `allele_swap(w=0.06, margin=1.5, T=0.50)`, and same-length HNM (`k_hard=0 -> 3`).

---

## 4. Verification & Release Criteria

- Unit & regression tests (`pytest`): add `v4_dual_geom_latent` to `tests/test_v6_v4_codex_gates.py` (including `bf16` forward+backward, zero class-label invariance across Q0/Q3/Q4/Q5, exogenous delivery isolation, and `apc_buckets` perturbation stratification test).
- Code quality: `ruff check`, `ruff format --check`, `ty check --error-on-warning` clean on all modified modules.
- Held-out `TEST` remains strictly sealed (`test_accessed = False`).
- Promotion requires **ALL 4 evidence-backed Codex Release Gates `PASS`** and explicit `% of Best External SoTA` reporting on `Pure-Physics`, `Pres`, and `MS_Obs`.
