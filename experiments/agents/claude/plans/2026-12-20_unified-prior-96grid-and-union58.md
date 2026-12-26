# Spec: `A7_v9_unified_prior_96grid` + `B3_a1plus_union58_allelediff`

**Date:** 2026-12-20  
**Corpus:** `2026-12-20_presto-v13-unified` (`hitlist==2.172.0`, `test_accessed=False`)  
**Compute:** GCP Spot `a2-highgpu-1g` (NVIDIA A100-SXM4-40GB), zero Modal GPU compute  
**Motivating Evidence (A1 Step 3,500 `.npz` Forensic Autopsy):**
- `A1_v4_adapted_v13` finished Step 3,500 at **96.5% Matched-6** (Peak **97.4%** at Step 2,500; `MHC-II 1:999 = 100.0%`, `MHC-II 1:99 = 96.2%`, `IC50 I = 106.3%`, `HL74 = 114.2%`, `9/9` bio-priors).
- Per-allele autopsy on `A1_v4_adapted_v13_scores.npz` (`ic50_clsII`, `n=1,170`) proved:
  1. **3 of the 5 worst Class II alleles are non-Asp57 (`β57 = Val57/Ser57`) alleles whose P9-pocket salt-bridge residue `β57` was dropped by `mhcseqs_union46`**: `HLA-DRB1*09:01` (`Val57`, `rho=0.1634`), `HLA-DRB3*01:01` (`Val57`, `rho=0.4435`), `HLA-DRB1*04:05` (`Ser57`, `rho=0.5692`). Standard Asp57 alleles already approach SoTA (`DRB1*15:01 = 0.7559`, `DRB1*11:01 = 0.7366`, `DRB1*01:01 = 0.7252`).
  2. **Same-peptide cross-allele delta Spearman is only `0.5577`** (`147` peptides, `1,193` rows) vs cross-allele mean Spearman `0.8871`.
  3. **CD8+ T-cell `track_auroc` (`0.5690`) drops `-8.9` AUROC pts below `recog_auroc` (`0.6578`)** due to unregularized `tcell_track_bias`.

## Arm `B3_a1plus_union58_allelediff` (Track 1 — Direct `β57/β82` Fix on `A1+`)
- Exact `B2` recipe (`2,500 × 192`, `lr=5e-5`, `ema=0.995`, `2×` Cls II quant BA, `3×` T-cell, `tcell_track_bias_l2=0.50`, `elution_listwise=0.25`, `quant_pairwise_rank=0.30`, `tcell_ranking=0.25`, `k_hard=2`, `allele_diff=0.25`, `allele_swap=0.12`)
- **+ 1 structural upgrade:** `imgt_pocket_slot_scheme = "mhcseqs_union58"` (`allow_interaction_expansion=True`), which triggers `training/modular.py`'s exact zero-shift `union46 -> union58` weight migration, restoring `β57`, `β82`, `β33/34`, `β56`, `α54`, `β4` while preserving 100% of `A1`'s trained weights at Step 0.

## Arm `A7_v9_unified_prior_96grid` (Track 2 — Unified Zero-IMGT Full-Spectrum Register Head)
- Built on `A5` (`sliding_softpocket`, `M_5.3M` `d=256, L=4`, `anchor_pinned_bulge=True`, `physical_mz_im=True`, `balanced_wave11_phys=True`, `use_dual_processing=True`, `3,000 × 512`, `lr=4.5e-4`), adding:
  1. **`groove_grid_per_chain = 48` (`96`-slot groove grid, `~1.85 aa/slot`)**: eliminates `2.8 aa/slot` blur over `β57` and `β82` with zero IMGT tables.
  2. **`unified_register_priors = True` (strictly sequence-only, `seqonly_class_invariance == 0.0`)**:
     - **Strong 5-parameter Step-0 ridge init** on `groove_geom_mlp`: closed grooves (`κ_N≈3.5, κ_C≈3.5, w_0≈8.0, γ_short≈0.58, γ_long≈0.36`) vs open grooves (`κ_N≈0.05, κ_C≈0.05, w_0≈8.0, γ_short≈2.49, γ_long≈2.49`), strictly from `(groove1, groove2)` (`same_chain=None`).
     - **Openness-coupled PFR gating**: `open_n = sigmoid(1.5 - κ_N)`, `open_c = sigmoid(1.5 - κ_C)` + zero-init per-allele `pfr_open_delta(g_ctx_u)`, routing strong PFR signal (`~0.81×`) for open Class II while suppressing overhang noise (`~0.12×`) for closed Class I, yet allowing per-allele Class I C-terminal overhangs.
     - **Openness-conditioned dual pocket-contact basis + low-rank per-allele specialization**: `gate_al = (1 - open_avg)*G_closed + open_avg*G_open + delta_G_allele(g_ctx)` (rank-8, zero-init) + openness-conditioned anchor salience (`P2/P9` for closed; `P1/P4/P6/P7/P9` for open).
     - **Class-stratified polymorphism entropy init**: Class I entropy biases `G_closed`; Class II entropy (peaking at `β57, β70/71/74, β86`) biases `G_open`.

## Verification Plan
1. Unit test `test_v9_unified_prior_96grid_invariants` in `tests/test_presto_v8.py`:
   - Verifies `n_grid == 96`, strong Step-0 separation (`κ_cls1 > 2.5`, `κ_cls2 < 0.25`, `γ_long_cls1 < 0.8`, `γ_long_cls2 > 1.8`, `open_cls1 < 0.25`, `open_cls2 > 0.70`),
   - Verifies exact `0.0` `seqonly_class_invariance` when toggling `mhc_class` / `grooves_on_same_chain`,
   - Verifies finite BF16 forward/backward & zero-NaN gradients on both short 8–11mer Class I and 15–20mer Class II batches.
2. Smoke-verify `B3` preset config via `validate_controls`.
3. Run `ruff check`, `ruff format --check`, `ty check --error-on-warning`, and focused `pytest`.
