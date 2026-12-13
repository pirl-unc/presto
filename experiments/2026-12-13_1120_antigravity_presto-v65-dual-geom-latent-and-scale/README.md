# PrestoV6.5 Synthesis & Scale-Up (`v4_dual_geom_latent`)

- **Date:** 2026-12-13
- **Agent:** `antigravity`
- **Branch:** `feat/v6-unified-causal-presto`
- **Spec:** [2026-12-13_presto-v65-synthesis-and-scale.md](../agents/claude/plans/2026-12-13_presto-v65-synthesis-and-scale.md)
- **Reproducibility bundle:** [reproduce/launch.sh](reproduce/launch.sh), [reproduce/launch.json](reproduce/launch.json), [reproduce/source/runplz_presto_v6.py](reproduce/source/runplz_presto_v6.py)
- **Held-out TEST status:** Sealed (`test_accessed = False`). All reported metrics are held-out `validation` only.

## Motivation & Architectural Synthesis

Directly synthesizes the empirical winners of the controlled 5-version causal latent architecture sweep ([2026-12-13_0105_antigravity_presto-v6-5version-causal-latent-spectrum](../2026-12-13_0105_antigravity_presto-v6-5version-causal-latent-spectrum/README.md)):

1. **Q1/Q2/Q3 (`v4_dual_proc_latent` winner):** Dual-compartment latent processing (`z_cyto, z_endo`) + learned 2-way MHC+`z_ctx` soft compartment gate + general FiLM/bilinear `z_pres` (exact 0 at WT; zero rigid 5-route mass-action bottlenecks or hardcoded KO barriers).
2. **Q0 Geometry & Stability (`v5_biophys_fixed` winner):** Clean sequence-only `GrooveGeometryModule` (`beta >= 1.0`, closed-end overhang penalty & PFR gating strictly inside Q0, NEVER leaking to Q2–Q5) + decoupled kinetic stability head (`log10_kd.detach()` + `koff_head`) to combine `v5`'s `HL74 = 0.264 / I-flu = 0.628` with `v4`'s Class I/II presentation and T-cell wins.
3. **Cross-Species Generalization (`v1_minimal_latent` lesson):** Regularize `pocket_basis` (`pocket_lr_mult = 1.25`, `pocket_weight_decay = 0.01`) so shared cross-attention preserves unseen Chicken Class II (`0` overlap rows) and Pig Class I generalization while `pocket_basis` sharpens human pocket anchors.
4. **Full-Batch Real Experimental Supervision (zero hallucinated priors, `use_thymic_tolerance = False`):**
   - Stratify `apc_buckets` by `(dataset_id, perturbation_target)` with `apc_batch_size = 64` so all 11 `shapiro_2025_hap1` CRISPR KOs (`B2M`, `TAP1`, `TAP2`, `TAPBP`, `ERAP1`, `CALR`, `CANX`, `PDIA3`, `IRF2`, `GANAB`, `SPPL3`), HLA-DM/DO (`olsson_2022_dodm_ratio`, `alvaro_benito_2018_hla_dm`), ERAP1/2, TAPBPR, IFN-γ, and MAPP proteasome contrasts appear in every batch.
   - Stage `wave9c_q1_direct_cleavage_v2.parquet` (`33,597` leak-free protein-disjoint rows, adding `21,834` MEROPS human endolysosomal cathepsin `CTSS/CTSL/LGMN/...` cleavage sites directly supervising `z_endo` alongside proteasome 20S/i20S + Zittlau + DeepTAP supervising `z_cyto`).

## Conditions

1. **`m_ctrl` (`M_5.3M`, `uniform_450k`, `3,000` steps):** Apples-to-apples controlled comparison against `v1..v5`.
2. **`l_scale` (`L_15M`, full uncapped corpus, `10,000` steps):** Capacity & data-scale push toward >100% of Best External SoTA across all metrics while passing all 4 Codex Release Gates.

## Results

*Pending completion of `m_ctrl` and `l_scale` runs.*
