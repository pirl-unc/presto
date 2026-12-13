# PrestoV6 5-Version Causal Latent Architecture Spectrum (`v1`–`v5`)

- **Experiment ID:** `2026-12-13_0105_antigravity_presto-v6-5version-causal-latent-spectrum`
- **Date:** 2026-12-13
- **Agent / Model:** Antigravity (`claude`)
- **Branch:** `feat/v6-unified-causal-presto`
- **Status:** 4/5 arms complete at Step 3,000 (`v1`, `v3`, `v4`, `v5`); `v2_imgt_latent` in progress on Colab L4 (`Step 1k` synced). Sealed `TEST` untouched (`test_accessed = False`).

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

## 4. Results (`test_accessed = False`, Held-Out Val EMA, % of Best External SoTA)

Canonical Best External SoTA denominators (`experiments/experiment_log.md`): `1:99 I = 0.5162` (NMP 4.2), `1:999 I = 0.2321` (MHCf 2.3; NMP 4.2 = `0.2288`), `1:99 II = 0.4333` (NMPII 4.3), `1:999 II = 0.2417` (NMPII 4.3), `IC50 I = 0.7794` (MHCf 2.3), `IC50 II = 0.7705*` (NMPII 4.3), `HL74 = 0.3423` (NMPstab 1.0), `CD8+ = 0.6508` (MHCf 2.3).

| Variant (`#params`) | Step (GPU) | `1:99 I` (`Phys / Pres / MS`) | `1:999 I` (`Phys / Pres / MS`) | `1:99 II` (`Phys / Pres / MS`) | `1:999 II` (`Phys / Pres / MS`) | `IC50 I` / `IC50 II` | `Clean HL74` (`II-flu / I-flu / I-rad`) | `CD8+` (`all / sol / act`) & `CD4+` (`all / MM`) | Unseen `Chicken II` (`0` overlap) / `Pig I` | Q1 (`DeepTAP / i20S / 20S`) | Codex Gates (`1 / 2 / 4`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v1_minimal_latent` (`5.60M`) | 3k (L4) | `0.382 / 0.382 / 0.411` (`74.0%`) | `0.104 / 0.104 / 0.110` (`44.7%`) | `0.233 / 0.242 / 0.258` (`55.8%`) | `0.058 / 0.058 / 0.067` | `0.607 (77.8%)` / `0.377 (48.9%)` | `0.071 (20.7%)` (`0.102 / 0.357 / -0.248`) | `0.634 (97.4%)` · CD4 `0.499 / 0.505` | **`0.836`** / **`0.902`** | **`0.877 / 0.753 / 0.658`** | `PASS / PASS / PASS` |
| `v2_imgt_latent` (`5.65M`) | 1k* (L4 live) | `0.192 / 0.192 / 0.208` (`37.3%`) | *pending 3k* | `0.117 / 0.125 / 0.133` (`28.8%`) | *pending 3k* | `0.379 (48.7%)` / `0.344 (44.7%)` | `0.004 (1.3%)` | `0.596 (91.6%)` · CD4 `0.570 / 0.615` | `0.691` / `0.838` | `0.759 / 0.668 / 0.613` | `PASS / INSUFF / PASS` |
| `v3_pocket_latent` (`5.84M`) | 3k (G4) | `0.474 / 0.474 / 0.470` (`91.9%`) | `0.219 / 0.219 / 0.223` (`94.5%`) | `0.225 / 0.200 / 0.242` (`46.2%`) | `0.058 / 0.058 / 0.092` | `0.664 (85.2%)` / **`0.422 (54.8%)`** | `0.151 (44.0%)` (`0.051 / 0.408 / -0.137`) | `0.638 (98.0%)` · CD4 `0.539 / 0.567` | `0.807` / `0.760` | `0.845 / 0.669 / 0.649` | `PASS / FAIL / PASS` |
| **`v4_dual_proc_latent`** (`5.87M`) | **3k (G4→A100)** | **`0.469 / 0.469 / 0.482`** (`90.8% / 93.3%`) | **`0.2382 / 0.2382 / 0.2213`** (**`102.6%` MHCf / `104.1%` NMP!**) | **`0.308 / 0.308 / 0.308`** (**`71.2%`**, `0.0` shortcut!) | **`0.108 / 0.100 / 0.108`** (**`44.8%`**) | **`0.677 (86.9%)`** / `0.420 (54.5%)` | `0.185 (54.0%)` (`0.407 / 0.371 / -0.023`) | **`0.655 (100.6%)` / `0.649` / `0.717`** · **`CD4 0.587 / 0.613`** | `0.785` / `0.717` | `0.839 / 0.615 / 0.640` | **`PASS / PASS / PASS`** |
| `v5_biophys_fixed` (`5.81M`) | 3k (G4) | **`0.476 / 0.476 / 0.475`** (`92.3%`) | `0.209 / 0.209 / 0.215` (`90.2%`) | `0.150 / 0.192 / 0.208` (`44.2%`) | `0.058 / 0.058 / 0.075` | `0.660 (84.7%)` / `0.391 (50.7%)` | **`0.264 (77.1%)`** (**`I-flu 0.628 = 183%`!**) | `0.525 (80.7%)` · CD4 `0.524 / 0.535` | `0.711` / `0.752` | `0.838 / 0.653 / 0.615` | `PASS / PASS / PASS` |

### Summary Artifacts & Plots
- [summary_table.json](summary_table.json) / [summary_table.csv](summary_table.csv)
- [figures/01_spectrum_sota_pct.png](figures/01_spectrum_sota_pct.png)
- [figures/02_generalization_and_ko_probes.png](figures/02_generalization_and_ko_probes.png)
- Raw artifacts: `modal_runs/2026-12-13_presto-v6_5ver_v{1..5}_*/` and Modal Volume `presto-checkpoints:/2026-12-12_presto-v6-unified-causal-dag/`.

### Winner & Synthesis Decision
- **Decisive Winner:** **`v4_dual_proc_latent`** — beats both MHCflurry 2.3 (`102.6%`) and NetMHCpan 4.2 (`104.1%`) on Class I `1:999` using pure biological presentation (`0.0` shortcut gap), beats MHCflurry 2.3 on `CD8+` (`100.6%`, Activation `110.2%`), leads Class II `1:99` by `+11.7pp` over `v5`, leads `IC50 I` (`86.9%`) and `CD4+`, and passes all 3 Codex Release Gates.
- **Follow-Up Synthesis (`2026-12-13_1120_antigravity_presto-v65-dual-geom-latent-and-scale`):** Combine `v4_dual_proc_latent`'s winning dual-latent Q1/Q2/Q3 with `v5`'s detached `GrooveGeometryModule` (`HL74 = 0.264 / I-flu = 0.628`), regularized `pocket_basis` (to retain `v1`'s unseen `Chicken II` `0.836` generalization), MEROPS cathepsin Q1 v2, and 39-target gene-KO stratification (`v4_dual_geom_latent`, scaled to `L_15M` full uncapped corpus), benchmarked head-to-head against zero-hardcoding `v0_pure_learned`.
