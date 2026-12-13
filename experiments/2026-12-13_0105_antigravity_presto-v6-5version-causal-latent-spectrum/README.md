# PrestoV6 5-Version Causal Latent Architecture Spectrum (`v1`–`v5`)

- **Experiment ID:** `2026-12-13_0105_antigravity_presto-v6-5version-causal-latent-spectrum`
- **Date:** 2026-12-13
- **Agent / Model:** Antigravity (`claude`)
- **Branch:** `feat/v6-unified-causal-presto`
- **Status:** Launching controlled 5-version sweep (`test_accessed = False`, sealed `TEST` untouched)

## 1. Scientific Objective
Test 5 levels of internal module structure / biological prior encoding inside one unified, zero-sidecar causal DAG while holding **inputs**, **assay outputs**, **parameter budget (`5.60M–5.87M`)**, **training dataset (`pool_cap_mode=uniform_450k`, 100% 4-domain stalks)**, **loss weights**, **seed (`42`)**, and **exact microbatch parity (`#204`)** strictly identical:

| Variant | Params | Prior Level | Binding & Register Core (`z_bind`) | Stability (`t½ / Tm`) | Processing & Context (`z_proc, z_ctx`) | Presentation (`z_pres`) |
|---|---:|---|---|---|---|---|
| `v1_minimal_latent` | `5,597,908` | Minimal | Cross-attn + 9-slot `[R,9,d]` + learned register MLP | Decoupled latent head (`z_bind` + `kd.detach()`) | Single shared flank Conv1d → `z_proc` + zero-at-WT `z_ctx` | General FiLM + bilinear `z_ctx` residual |
| `v2_imgt_latent` | `5,649,876` | Light | + Sequence-only IMGT groove slot embeddings | Same as `v1` | Same as `v1` | Same as `v1` |
| `v3_pocket_latent` | `5,844,933` | Balanced | + Unblurred 9×58 IMGT pocket basis fused into `z_bind` | Same (+ `pocket_koff` residual) | Same as `v1` | Same as `v1` |
| `v4_dual_proc_latent` | `5,867,532` | Moderate | Same as `v3` | Same as `v3` | Dual latent (`z_cyto`, `z_endo`) + zero-at-WT `z_ctx` | Learned 2-way MHC+ctx soft gate + FiLM |
| `v5_biophys_fixed` | `5,812,396` | Strongest | + Fixed `GrooveGeometry` (`β >= 1.0`, detached from Q2–Q5) | Decoupled kinetic residual (no `+0.5*dg_geom`!) | Full 5-route processing + structural B2M/TAP/CIITA gates | Full 5-route `MHCTraffickingModule` + chaperone editing |

## 2. Shared Training & Data Contract (Identical Across All 5 Variants)
- **Dataset (`pool_cap_mode=uniform_450k`):** `450k` Cls I elut + `350k` Cls II elut + `134.4k` quant / `70.7k` qual Cls I bind + `63.3k` quant / `461.8k` qual Cls II bind + `20,728` clean stability (`1,941` unit-suspect `1014192/1014194` quarantined) + `124.6k` CD8+ / `65.2k` CD4+ T-cell + `120k` bulk 4-enzyme proteomics + `200k` APC KO/cytokine contrasts + `8,118` Q1 direct cleavage/TAP train (`3,645` val). All MHC entries enriched with 4-domain stalks via `ensure_4domain_mhc`.
- **Validation (`test_accessed = False`):** Part B `1:99` & `1:999` (tie-safe `expected_top_k_ppv`), isolated binding (`<=500 nM` metrics), Clean `HL74` (`flu` + `rad`), 4-family T-cell, Q1 out-of-protein cleavage/TAP, `wave9b_cross_species_val_v2.parquet` (native `Gallus gallus` / `Bos taurus` / `Sus scrofa` proteomes with explicit `holdout_type`), and evidence-backed Codex Gates 1–4.
- **Optimization:** `steps=3000`, `batch_size=256`, `lr=3.5e-4`, `warmup_steps=300`, `eval_every_steps=1000`, `EMA(0.995)`, `FAMO` floor `0.12`, `unified_parent_length_fraction=0.55`, HNM `k_hard: 0 -> 2` @ 20%, `use_thymic_tolerance=False`, and **lighter equal-class bounded `allele_swap`** (`weight=0.06`, `margin=1.5`, `temperature=0.50`, length-matched `|ΔL| <= 1`, groove-dissimilar `< 0.85`).

## 3. Reproducibility Bundle
- `reproduce/launch.sh`
- `reproduce/launch.json`
- `reproduce/source/runplz_presto_v6.py`

## 4. Results (Populated as Runs Complete)
*(In progress — running controlled 5-version sweep on Google Colab A100 + L4.)*
