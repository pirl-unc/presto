# Wave C: Clean Pure-Track Presto V9 Synthesis + Streamlined Variant (`C1`–`C5`, 3,000 Steps, Modal `H100!`)

- **Experiment ID:** `2026-12-24_0815_antigravity_v9-wave-c-clean-pure-synthesis`
- **Tracking Issue:** [#223](https://github.com/pirl-unc/presto/issues/223)
- **Plan Spec:** [2026-12-24_v9-broad-cleanup-and-fix-waves.md](../agents/claude/plans/2026-12-24_v9-broad-cleanup-and-fix-waves.md)
- **Agent / Model:** Antigravity
- **Status:** Launching (`C1`–`C5`, 3,000-step Tier-2 apples-to-apples comparison on Modal `H100!`)
- **Hardware Contract:** `PRESTO_MODAL_GPU=H100!` (`NVIDIA H100 80GB HBM3`, PyTorch 2.9.1 CUDA 12.8, `mhcseqs==2.63.0`)
- **Dataset & Embargo:** Hitlist `v13` (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), canonical `TEST` strictly sealed (`test_accessed = False`), 100% pure wet-lab (zero external teachers, zero inference sidecars, zero `run_id` tables).

## Purpose & Wave A/B + Streamlined Architecture Fixes Under Test

1. **Wave A Zero-Leakage Flank Hygiene:** Mirrors unmapped parent flank missingness onto all uniform, same-protein, and hard-mined decoys (preserving genuine annotated protein termini per `#179`, clearing copied `candidate_junctions`), plus matched symmetric parent+decoy flank dropout (`flank_dropout_p = 0.25`). Evaluates headline matched zero-flank cross-species cohorts (`evaluate_cross_species_suite`), `Part B` zero-flank `1:99` diagnostics, and the Gate 4 `flank_missingness_shortcut` canary.
2. **Wave B Clean Register Free-Energy & Plain-English API:** Standardizes on `register_free_energy_mode="occupancy_weighted_pocket_energy"` (eliminating `T1`–`T4`'s retired `frozen_steric_free_energy` steric-wall runaway and `-10 to -20 pp` tax), and excludes the harmful `topology_gated_stab_offset` (`Half-Life II` sign inversion) and `topology_split_presentation`.
3. **Streamlined Architecture Variant (`C5_streamlined` vs `C3`, `-1.19M` / `-9.6%` params, `11.13M` vs `12.32M`):** Replaces the heavy 4-layer raw full-length MHC `SequenceEncoder` + `groove_cross_sa` + duplicate `Q5RimEncoder` residue embeddings + unused `enable_identity_heads` with **ONE unified 2-layer contextual 100-slot `GrooveSurfaceTransformer`** (`0:87` `binding_groove` → Binding, `87:100` `tcr_kir_rim` → Recognition) + compact 2-layer Peptide/TCR encoder + $O(L)$ `ProteinPoolCNN` for auxiliary APM/cytokine/stalk/receptor proteins.

## Arms (`C1`–`C5`, Seed 42, `3,000` Steps, `eval_every_steps=500`)

| Arm | Run Name | Params | Difference vs Reference Arm | Target Hypothesis |
|---|---|---:|---|---|
| **`C1`** | `C1_clean_anchor_3k_s42` | `12.1M` | Clean Wave A (`flank_dropout_p=0.25`) + Wave B (`occupancy_weighted_pocket_energy`) + `binding_groove` (87aa) + 13-slot `TCR/KIR` rim + open-only binder entropy (`0.020 @35%`), `lr=4.5e-4`, `wsd_decay_frac=0.25`, `tcell_mod_l2=0.02` | Honest leak-free, bug-free pure anchor (`flank_shift < 0.25`, bounded `κ_n`, `Half-Life (I) >= 120%`, honest matched zero-flank Cattle/Chicken/Pig & `Part B`). |
| **`C2`** | `C2_ic50ii_open_bilinear_3k_s42` | `12.32M` | `C1` + proven `T3`/`T4` pure binding winners ONLY (`split_affinity_by_class`, `tobit_beta_nll=0.85`, `quant_allele_diff=0.25`, `aff_qii_block_size=4`, `direct_bilinear_rank=32`, `openness_gated_direct_bilinear`) | Captures `T3`/`T4`'s `+15 pp` `IC50 II` & autonomous `P1/P4/P9` discovery through Step 3,000 WITHOUT the `-10 to -20 pp` detached-steric tax or `Half-Life (II)` inversion. |
| **`C3`** | `C3_gentle_lr_tcell_3k_s42` | `12.32M` | `C2` + stabilized 3k LR/decay & T-cell regularization (`lr=3.5e-4`, `wsd_decay_frac=0.35`, `tcell_mod_l2=0.03`) | Eliminates late plateau drift on `1:99 II`, `IC50 II`, and `CD8+` recognition over 3,000 steps. |
| **`C4`** | `C4_enzyme_contrast_3k_s42` | `12.32M` | `C3` + `enzyme_contrast_weight=0.15` | Fixes inverted trypsin (`K/R - L`) and Glu-C (`E - K`) cleavage specificity probes and tests whether sharper processing improves presentation & zero-flank cross-species generalization. |
| **`C5`** | `C5_streamlined_surface_3k_s42` | **`11.13M`** | **`C3` + `--use-streamlined-groove-surface`** (unified 2L 100-slot `GrooveSurfaceTransformer` + 2L Peptide/TCR encoder + $O(L)$ `ProteinPoolCNN` aux, `enable_identity_heads=False`) | Directly tests whether eliminating full-length raw MHC encoding & duplicate rim embeddings matches or beats `C3` at 3,000 steps while simplifying MHC inputs to the single 100-aa `groove_surface`! |

## Reproducibility

```bash
bash experiments/2026-12-24_0815_antigravity_v9-wave-c-clean-pure-synthesis/reproduce/launch.sh
```
