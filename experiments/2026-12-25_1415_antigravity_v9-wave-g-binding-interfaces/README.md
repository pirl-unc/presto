# Wave G: Streamlined Full-H100 Engine & Frontier Binding-Interface Fast Screen (`G0`–`G4`)

- **Experiment ID:** `2026-12-25_1415_antigravity_v9-wave-g-binding-interfaces`
- **Date:** 2026-12-25
- **Agent / Model:** `antigravity`
- **Tracking Issues:** [presto#235](https://github.com/pirl-unc/presto/issues/235), [#224](https://github.com/pirl-unc/presto/issues/224)–[#234](https://github.com/pirl-unc/presto/issues/234), [#223](https://github.com/pirl-unc/presto/issues/223)
- **Hardware Contract:** Modal `H100!` (`PRESTO_MODAL_GPU=H100!`, `PRESTO_GPU=H100!`, `MODAL_IMAGE_BUILDER_VERSION=2025.06`)
- **Tier:** Tier 1 — Fast Screen (`M_5.3M`, `1,500` steps, `batch_size=1024`, `lr=4.0e-4`, `warmup=100`, `eval_every=500`, `seed=42`)
- **Status:** Launching (in progress)

## 1. Scientific Objective & Single-Factor Design

Compare the fixed/streamlined current sliding-register baseline against three frontier protein–peptide binding-interface architectures (`G0`–`G4`), holding the entire Wave 1–3 lossless data/diversity/throughput engine and Wave F forensic fixes strictly frozen across all five arms:

| Arm | Run Name | Binding Interface (`q0_arch`) | Factor Under Test |
| --- | --- | --- | --- |
| **G0** | `G0_anchor_sliding_softpocket_1500_bs1024_s42` | `sliding_softpocket` | Anchor: unmodified current sliding-register head on the new Wave 1–3 engine |
| **G1** | `G1_fixed_sliding_rep_pfr_1500_bs1024_s42` | `sliding_softpocket_fixed` | Fixes dead `p_coords` bug + RoPE + openness-gated dual-terminus + global `(z_pep, z_mhc)` AdaLN + PFR↔MHC rim attention (#232) |
| **G2** | `G2_designB_sliding_bidirectional_1500_bs1024_s42` | `sliding_bidirectional` (`rounds=2`) | Design B: multi-round bidirectional peptide↔MHC induced-fit cross-attention + 4-role occupancy feedback (#234) |
| **G3** | `G3_designA_pairformer_monotone_dp_1500_bs1024_s42` | `pairformer_monotone_dp` (`d_pair=32, layers=3`) | Design A (Recommended Frontier): iterative Pairformer + explicit `L×87` pair track + exact log-space Forward-Backward 13-state Monotone Alignment DP + `role_marginals` + TCR bulge routing (#233) |
| **G4** | `G4_designC_pairformer_sinkhorn_1500_bs1024_s42` | `pairformer_sinkhorn` (`d_pair=32, layers=3, iters=5`) | Design C: unconstrained Contact-Map Pairformer + log-Sinkhorn alignment (no DP automaton) (#233) |

## 2. Dataset, Curation & Generalization Hygiene

- **Unified Corpus:** `2026-12-25_presto-v14-unified` (`hitlist 2.205.0`, `mhcseqs 2.63.0`, `100%` pure wet-lab, zero external teacher distillation).
- **Test Split Policy:** Canonical `TEST` split strictly sealed (`test_accessed = False`) throughout Tier-1 screening and model selection. All evaluation uses held-out validation panels (`Part B 1:99/1:999`, `IC50 I/II`, `Half-Life I/II`, `Expanded Stability Val` `n=1,614` [`Exp HL I 1,214` + `Jappe Tm 400`], `Clean HL II n=17`, `Cross-Species v2`, `CD8+/CD4+ T-cell`, `Wave 10` & `Wave 11 RT/IM/DIA-DDA`, and Stage-3 KO/causality probes).
- **Wave 1–3 Data/Diversity/Throughput Contract (frozen across `G0`–`G4`):**
  - `pool_cap_mode=uncapped`, `strict_shard_accounting=True` (all 21 parquet shards accounted for, including `605,982`-row `elution_ms_untyped_mhc.parquet`), `cyclic_epoch_sampling=True`, `stratified_primary_sampling=True`, `primary_stratify_mode=exogenous`, `primary_stratify_power=0.70`, `use_multipass_recipe=True` (with `max_target_epochs` 20/15 small-pool caps and `aff_qii_block_size=4`), `scale_aux_with_batch_size=True`, `k_uniform_decoys=4` (`k_same_protein=2`, `k_hard=2`), full-catalog `SyntheticNegativeLayerer`, balanced `CausalCrossEndpointNegativeGenerator`, full-exclusion `AlleleSwapPool`, `(mhc_class, dataset_id, perturbation_target)` APC stratification.
  - Vectorized SDPA/bmm (zero per-allele Python loops), unified shared `_encode_all` & bulk metric sync, vectorized `_build_reg_info_from_p1_probs`, batch-wide sorted ZSTD materialization, `base_cap=6144` / AIMD `target_low=0.78`.
  - Wave F forensic fixes: `thermodynamic_half_life_anchor=True` (`half_life_kinetic_residual_bound=0.45`, openness-gated `hl_kd_center_open`), `openness_gated_pres_ctx=True` (with `_hard_deadzone_open_gate` isolating Class I `B2M` KO from Class II under live AdamW/Muon updates), conditioned `initialize_v8_structural_priors`, and smooth `8*tanh(raw/8)` groove stiffness bounds.

## 3. Reproducibility Bundle

- Launcher: [reproduce/launch.sh](reproduce/launch.sh) -> [scripts/launch_wave_g_binding_screen.py](../../../scripts/launch_wave_g_binding_screen.py)
- Frozen launch metadata: [reproduce/launch.json](reproduce/launch.json) (populated immediately upon launch with exact git commit, Modal app IDs, call IDs, and remote volume paths).

## 4. Results & Closeout

*(Populated upon completion of all 5 arms at Step `1,500`, including matched-step learning curves, per-example `val_predictions.npz` dumps, PDB/VAL register accuracy, and 4,000-resample paired bootstrap 95% CIs in `% SoTA`.)*
