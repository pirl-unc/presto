# Presto V8 — Controlled 4-Way `InteractionNode` Gradient-Flow & Multi-Modality Benchmark

- **Experiment ID:** `2026-12-14_1740_antigravity_presto-v8-interaction-node-benchmark`
- **Date:** 2026-12-14
- **Agent / Model:** Antigravity
- **Branch:** `feat/v6-unified-causal-presto`
- **Hardware:** Local Apple Silicon MPS (`d_model=128`, `n_layers=2`, `n_heads=4`, `d_ff=256`, `n_pockets=16`, `d_ctx=64`, ~`2.12M–2.20M` params, `60` steps, `lr=1e-3`, `seed=42`)
- **Held-Out TEST Status:** Strictly sealed (`test_accessed = False`). Evaluated only on held-out validation splits from `artifacts/2026-12-10_canonical-val-parquet/parquet/`, `artifacts/2026-12-13_wave10-holistic-hitlist/` (`split == "validation"`), and peptide-disjoint 20% validation split of `quantitative_apc_contrasts_v2.parquet`.

## 1. Architecture & Supervision Contract (`PrestoV8`)

- **Zero sidecars, zero closed-world gene/enzyme vocabularies, zero string hashing:** All macromolecules (peptides, flanks, 4D MHC, paired `TCRα/β`, `CD8`/`CD4`/`NKG2A`/`NKG2C`, and all 45 Ensembl Release 110 perturbed APM genes, proteases, cytokines, and pharmacological drug targets in `data/biology_sequences.json`) are encoded through one shared `SequenceEncoder`.
- **Three universal primitives:**
  1. `InteractionNode(inputs..., mode)` across all 4 tested operators (`concat_ffn`, `add_proj`, `hadamard_proj`, `gated_add_hadamard`).
  2. `ZeroAtWTContextModulator(z_base, z_ctx)` (`bias=False` with `std=0.02` init → exact `0.0` delta at WT `z_ctx == 0` AND live Step-1 Jacobian into `ctx_encoder` and `pocket_extractor`).
  3. `HeteroscedasticAssayReadout(z_latent, e_out) -> (mu, log_var)` with FiLM conditioning + dynamic output-conditioned linear projection `w(e_out) · h + b(e_out)` and a shared physical `dissociation_constant` (`log10 K_d`) base embedding across `ic50`/`kd`/`ec50`/`kd_via_ic50`/`kd_via_ec50` plus zero-init assay-method deltas.
- **Physics-matched loss supervision (zero study-ID inputs or study nuisance params):**
  - Physically calibrated units (`ic50`/`kd`/`ec50`, clean `half_life`/`tm`/`td50`, calibrated KOs): Heteroscedastic Smooth-L1 + exact Gaussian Tobit censoring NLL (`_safe_log_ndtr`, MPS/CUDA/CPU native) + within-allele/cross-allele rank — **never mean-centered**.
  - Arbitrary/uncalibrated study units (yeast display, Bergseng/Pollock relative elution quantity, ProteomeTools MS1 intensity, NK `NKG2A`/`NKG2C`, quarantined `1014192`/`1014194`): affine-invariant within-study Pearson + pairwise rank + implied-LoD (`observed > below_lod`) margin.
  - Paired perturbation contrasts: un-detached `(mu_pert - mu_ctrl) / ln(2)` with plex-centering strictly restricted to TIC-normalized `lfq_relative`/`mapp_proteasome_relative`.
- **Unified 11-family FAMO** with exact Gate 1 microbatch parity (`tests/test_presto_v8.py`: 10/10 passing, including official Codex `run_v6_mechanistic_audit` `seqonly_class_invariance_max_diff == 0.0`).

## 2. Diagnostic Discovery (Before vs. After Shared `K_d` Base + FiLM Hyper-Readout)

An initial 60-step diagnostic with purely additive `z + e_out -> shared mu_head` and 5 separate random embeddings for `ic50`/`kd`/`ec50`/`kd_via_ic50`/`kd_via_ec50` showed severe sign/scale collision (`IC50 I = -0.312` to `-0.383`, `composite = 0.137–0.198`) because 85% of Class I training rows were `kd_via_ic50`/`kd_via_ec50` while `ic50` had its own orthogonal random vector, and opposite-sign endpoints (`log10 K_d` lower=better vs. `log10 half_life`/yeast higher=better) fought over the single `mu_head`. Switching to the FiLM Hyper-Readout + shared `dissociation_constant` physical base immediately resolved both collisions across all 4 modes (+51% composite jump!).

## 3. Controlled 4-Way Results (`60` Steps From Scratch, `2.1M` Params, All 11 FAMO Families)

| `InteractionNode` Mode | Params | `ms/step` | Final Loss | Composite | `IC50 I` (`n=133`) | `IC50 II` (`n=250`) | Clean `HL74` (`n=102`) | `Q1 Proc` AUROC | `Q3 Abund` Sp | `Q4 MS1` AUROC | `T-cell` AUROC | `APC KO` Sp | Stage Grad Balance (`min/max`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`add_proj`** | 2,119,373 | **1,704.5** | **1.115** | **0.2960** | **0.799** | 0.122 | **0.222** | **0.539** | **0.079** | **0.698** | 0.423 | 0.068 | 0.065 |
| **`hadamard_proj`** | 2,119,373 | 2,361.3 | 1.164 | 0.2947 | 0.743 | **0.197** | **0.223** | 0.499 | 0.039 | 0.663 | 0.433 | **0.280** | **0.131** |
| **`concat_ffn`** | 2,149,325 | 2,327.4 | 1.147 | 0.2912 | 0.791 | 0.115 | 0.204 | 0.507 | 0.058 | 0.630 | **0.438** | 0.090 | 0.099 |
| **`gated_add_hadamard`** | 2,201,933 | 2,324.5 | 1.140 | 0.2549 | 0.790 | -0.034 | 0.199 | 0.471 | 0.037 | 0.576 | 0.406 | 0.087 | 0.073 |

*Note: `yeast_lod_auroc` was `NaN` in this row-group-sampled micro-benchmark because the 2 sampled row groups of `wave10_yeast_continuous.parquet` contained only `=` rows (`rappazzo`); full Colab runs load all 22 yeast strata including `<` below-LoD rows.*

## 4. Figure & Decision

![4-Way InteractionNode Benchmark](./figures/01_interaction_node_comparison.png)

- **Takeaway:** **`add_proj`** is the fastest (`1.70 s/step`, 28% faster than `concat_ffn`/`gated_add_hadamard`), lowest-loss (`1.115`), and #1 composite (`0.2960`, `IC50 I = 0.799`, `HL74 = 0.222`, `MS1 = 0.698`), while **`hadamard_proj`** achieves **2× better stage gradient balance (`0.131` vs `0.065`)** and **3–4× stronger paired APC KO contrast transfer (`0.280` vs `0.068–0.090`)** plus top `IC50 II` (`0.197`) via multiplicative AND-gate interaction over `(z_bind, z_proc, z_mhc)`.
- **Next step:** Launch full-scale `M_5.3M` (`3,000` steps) Colab head-to-head runs of **`v8_add_proj`** and **`v8_hadamard_proj`** via `scripts/runplz_presto_v6.py --arch-variant v8_add_proj` / `v8_hadamard_proj` (with AIMD adaptive `micro_cap`, full Wave 10 shards, Part B 1:99/1:999, and Codex Gates 1–4) against `v7_holistic_learned`.
