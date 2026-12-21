# Experiment: Presto V9 Unified Synthesis & Open-Decision Bakeoff (`mhcseqs==2.61.0`, High-Occupancy Engine)

- **Experiment ID:** `2026-12-21_1815_antigravity_v9-unified-synthesis-bakeoff`
- **Date:** 2026-12-21
- **Agent / Model:** Antigravity (Claude)
- **Branch / Base Commit:** `feat/v9-generalizing-v13` (`856c913d` + this experiment bundle commit)
- **Status:** Launching on 4× GCP Spot `a2-highgpu-1g` (NVIDIA A100-SXM4-40GB) VMs (`us-central1-b/c/f`)
- **Dataset / Curation Contract:** Hitlist v13 (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), full unified corpus (`elution_ms_positives_cls1/2`, `binding_and_stability_cls1/2`, `tcell_and_tcr_cls1/2`, `bulk_proteomics_4enzyme_v1`, `quantitative_apc_contrasts_v2`, `mechanistic_processing_v1`, Wave 10 Q1/yeast/Q4/NK/Q3, Wave 11 DIA/DDA/MS-physics with `sarkizova_2020_monoallelic_hla1` held out strictly in VAL for unseen-study RT). Canonical held-out validation only; `TEST` strictly sealed (`test_accessed = False`).
- **Pretraining / Training Contract:** From-scratch unified zero-class-label `PrestoV8`/`PrestoV9` models (`d_model=320, n_layers=5, n_heads=8, d_ff=1280`, `18.79M`–`23.78M` params, matching `A6` backbone capacity), `3,500` steps × `batch_size=512` (~`3,500–3,760` effective rows/step with OTF decoys + causal negatives + Wave 10/11 + APC contrasts + paired TCR InfoNCE), AdamW (`fused=True`), `lr=3.5e-4` cosine with `200`-step warmup, BF16 autocast, TF32 matmul, `ArrowObservationPool` + deterministic `StepPrefetcher`, zero-sync vectorized `train_v8.py` + `PrestoV8.forward_batch()`, `seed=42`, `eval_every_steps=250`, EMA (`0.995`), `mhcseqs==2.61.0`, zero sidecars, zero `run_id` tables, zero runtime provenance enrichment.
- **Assay Families, Censor Policy, Synthetic Contract, Loss Weights & Output Mapping:**
  - Exact same Hitlist v13 assay families, censored Gaussian NLL (left/right inequality censoring on IC50/EC50/Kd/half-life/TD50), distinct binding assay heads (`distinct_binding_assay_heads=True`), dual-path processing (`use_dual_processing=True`), dedicated Q4 MS encoder (`dedicated_ms_encoder=True`, physical Mason–Schamp `m/z` + charge-FiLM `1/K0` IM + iRT standardized RT with 25% missing-charge dropout), detached Q5 upstream (`detach_q5_upstream=True`), and `PrestoV9Unified` 23-endpoint honest output catalog (`tm` explicitly unavailable; `tcr_binding`/`individual_response` strictly gated on paired `tcr_a`+`tcr_b`).
  - Synthetic-data contract: `parent_length_fraction=0.85`, `class2_parent_length_fraction=1.0`, `hard_pool_size=64`, `k_hard_final=8`, `k_hard_cls2_max=2`, `monoallelic_cls2_warmup_frac=0.35`, `use_class2_short_curriculum=True`, `use_crystal_registers=True`, `groove_topology_dropout_p=0.15`, `CausalCrossEndpointNegativeGenerator` (`avg_fraction=0.05` under `protected_core_famo=True`, cosine decay).
  - Loss terms & weights: `unified_famo=True`, `protected_core_famo=True`, `allele_swap_weight=0.12`, `coreceptor_swap_weight=0.08`, `tcr_infonce_weight=0.15`, `core_align_weight=0.12`, `enzyme_contrast_weight=0.15`, `pres_wt_delta_bound=2.0`, `pres_residual_l2_weight=0.02`, `tcell_mod_l2_weight=0.02`, `quant_pairwise_weight=0.35` (`0.45` on `V9_C`/`V9_D`).
- **Hardware Contract:** GCP Spot `a2-highgpu-1g` (`1 × NVIDIA A100-SXM4-40GB`, `12 vCPU`, `85 GB RAM`, `16h` max-run-duration auto-delete). Zero Modal GPU compute; Modal Volume `presto-checkpoints` used strictly for passive corpus/checkpoint artifact storage.
- **Reproducibility Bundle:** [`reproduce/launch.sh`](file:///Users/iskander/code/presto/experiments/2026-12-21_1815_antigravity_v9-unified-synthesis-bakeoff/reproduce/launch.sh), [`reproduce/launch.json`](file:///Users/iskander/code/presto/experiments/2026-12-21_1815_antigravity_v9-unified-synthesis-bakeoff/reproduce/launch.json), [`code/run_gcp_v9_synthesis.py`](file:///Users/iskander/code/presto/experiments/2026-12-21_1815_antigravity_v9-unified-synthesis-bakeoff/code/run_gcp_v9_synthesis.py), [`reproduce/source/run_gcp_v9_synthesis.py`](file:///Users/iskander/code/presto/experiments/2026-12-21_1815_antigravity_v9-unified-synthesis-bakeoff/reproduce/source/run_gcp_v9_synthesis.py).
- **Design Spec:** [`experiments/agents/claude/plans/2026-12-21_v9-unified-synthesis-design.md`](file:///Users/iskander/code/presto/experiments/agents/claude/plans/2026-12-21_v9-unified-synthesis-design.md).

## Motivation & Empirical Basis
Synthesizes all Waves 1–3 empirical findings into a single clean, generalizing V9 architecture on `mhcseqs==2.61.0` and the new high-occupancy engine:
1. **`A6` (`18.74M`, unaligned 64-grid) crossed `90.4%` Matched-6 at Step 2,500** (`IC50 I = 104.9%`, `HL74 = 117.7%`, `Grp I = 103.8%`, `RT_unseen = 100.1%`, `IM = 101.1%` with zero `run_id` tables), leaving `IC50 II` (`68.4%`), `1:99 II` (`73.1%`), and `CD4+†` (`85.3%`) as the primary remaining gaps.
2. **`A8` (`imgt_binding97`) vs `A7` (unaligned 96-grid)** proved pan-class IMGT alignment yields `+13.5 pp` `1:99 I`, `+11.5 pp` `1:99 II`, `+8.2 pp` `IC50 II`, `+7.2 pp` `IC50 I`, and `+6.2 pp` `CD4+†` at Step 750.
3. **`B1` (`97.7%` M6) vs `B2` (`100.5%` `1:999 I`, `100.0%` `1:999 II`)** proved `allele_swap=0.12` boosts elution PPV sharply while `allele_diff` drags IC50, and confirmed Track 1's unblurred `9 × G` direct pocket bilinear contact head is the key Class II IC50/elution driver.
4. **`mhcseqs==2.61.0`** fixed vertebrate PSSM/gap-jitter zigzags, eliminated pan-class indel overflow across vertebrate clades, and introduced 5 clean monotonic tiers (`pocket` 46 ⊂ `groove_core` 61 ⊂ `binding_groove` 85 ⊂ `groove_surface` 98 ⊂ `groove` 197).
5. **High-occupancy engine (`cbbfbc23` + `99194e9e` + `856c913d`)** verified live on `A9`: `16.8×` faster startup (`85.0s`), `11.8×` lower host RAM (`6.1 GB` RSS), `wait=0ms`, and `~2.4×` faster step time (`7.17–7.42 s/step` on `193` slots).

## Tested Conditions (4 Controlled Open-Decision Arms)

| Arm | Params | `mhcseqs 2.61` Tier (Slots) | Register Head | Direct Bilinear + Cls II BA Boost | Isolates |
|---|---:|---|---|---|---|
| **`V9_A_surface98_L18M`** | `18.87M` | `groove_surface` (`98`) | `sliding_softpocket` + anchor bulge + unified priors | `False` (`quant_pw=0.35`) | **V9 Reference Baseline** (`A6` width + `mhcseqs 2.61` `groove_surface` + `tcell_mod_l2=0.02` + fixed `_PolyGridBlock`) |
| **`V9_B_core61_L18M`** | `18.79M` | `groove_core` (`61`) | `sliding_softpocket` + anchor bulge + unified priors | `False` (`quant_pw=0.35`) | **Decision 1 (Groove Tier):** Tight `groove_core` (`61`) vs full groove+TCR/KIR rim `groove_surface` (`98`) |
| **`V9_C_surface98_L18M_direct_bilinear`** | `19.17M` | `groove_surface` (`98`) | `sliding_softpocket` + **Direct `9 × 98` Bilinear** | **`True`** (`boost_cls2_ba=True`, `quant_pw=0.45`) | **Decision 2 (Class II Sharpness):** Adding zero-class-label unblurred `9 × 98` AA×IMGT bilinear energy + boosted Class II quant BA |
| **`V9_D_surface98_L18M_dense_scan`** | `23.78M` | `groove_surface` (`98`) | **`poly_grid_geom_attn` (`dense_shift_scan`)** + **Direct `9 × 98` Bilinear** | **`True`** (`boost_cls2_ba=True`, `quant_pw=0.45`) | **Decision 3 (Register Architecture):** Dense 1-aa shift scan (bug-fixed `_PolyGridBlock` + IMGT-aligned) vs `sliding_softpocket` |

## Control Baselines (Same Corpus, Same Eval Contract)
- **`A6_v9_anchor_bulge_L18M_physIM`** (`18.74M`, unaligned 64-grid, `3,500 × 512`, `lr=3.5e-4`): `90.4%` Matched-6 at Step 2,500 (`IC50 I=104.9%`, `HL74=117.7%`, `RT_unseen=100.1%`, `IM=101.1%`).
- **`B1_a1plus_trackreg_cls2_khard`** (`12.18M`, Track 1 warm-start): `97.7%` Matched-6 (`1:99 II=100.0%`, `IC50 I=104.7%`, `HL74=118.9%`).
- **`B2_a1plus_trackreg_cls2_khard_alleleswap`**: `96.1%` Matched-6 (`1:999 I=100.5%`, `1:999 II=100.0%`).

## Results
*(Pending completion; trajectories, held-out validation metrics as `% SoTA`, and per-example validation prediction dumps will be harvested here upon completion.)*
