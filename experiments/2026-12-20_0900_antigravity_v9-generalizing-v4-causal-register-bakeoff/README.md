# Presto V9 Generalizing Full-Model Bakeoff on Hitlist v13 (V4 Adapted vs Causal + Register Priors)

- **Experiment ID:** `2026-12-20_0900_antigravity_v9-generalizing-v4-causal-register-bakeoff`
- **Date:** 2026-12-20
- **Agent / Model:** Antigravity
- **Git Branch:** `feat/v9-generalizing-v13` (`c75ee3a4`)
- **Status:** Running on Google Colab `T4 --high-mem` (15 GB VRAM / 51 GB RAM, native FP16 Tensor Cores)
- **Hardware / Backend Contract:** Attempted Modal `PRESTO_MODAL_GPU=H100!` first (blocked by Modal workspace spend limit `Workspace ac-jIp1WeMGmxkiXzdiWB5ltd has exceeded its spend limit`), then Colab `A100` & `L4` (HTTP 503 capacity unavailable at launch time). Launched cleanly on Google Colab `T4 --high-mem` (`PRESTO_BACKEND=colab PRESTO_GPU=T4`, 1 concurrent high-mem GPU runtime, 2,693.5 compute units available), staging `2026-12-20_presto-v13-unified` from Modal Volume `presto-checkpoints` and syncing durable checkpoints/logs back to `presto-checkpoints`. Per `AGENTS.md` Rule 10, Colab `T4 --high-mem` is recorded as a distinct hardware contract from Modal `H100!`.
- **Canonical TEST status:** Strictly sealed (`test_accessed = False` across every shard and evaluation panel; 2,547,438 Hitlist `split_partition == "test"` rows explicitly dropped from Wave 11 quantitative MS).

---

## 1. Objective

1. **Eliminate all generalization killers** uncovered by our exhaustive audit across V9 (`inference/v9.py`, `training/v9_ms.py`), Wave 10/11 ingestion, V8.7 (`models/presto_v8.py`, `training/train_v8.py`, `data/ectodomain.py`), and V4 (`models/presto.py`).
2. **Compile & verify the latest Hitlist v13 unified corpus** (`hitlist==2.172.0`, bundle `2026-12-17T21-04-53Z` + `training_corpus/v13`) with zero `TEST` leakage and held-out unseen-study RT validation (`sarkizova_2020_monoallelic_hla1`, 19,442 rows).
3. **Run 4 full end-to-end model trains (zero sidecars)** on Modal `H100!` comparing:
   - **Adapting our previous best single checkpoint (`V4.9 B2`, 93.8% of Dec 18 selected references)** onto Hitlist v13 with its non-generalizing sidecars stripped (`A1_v4_adapted_v13`), vs
   - **Three controlled 1-change zero-IMGT binding register priors** (`A2` dense 1-aa shift scan vs `A3` explicit sliding-core cross-attention vs `A4` explicit sliding-core unblurred `9x64` soft-pocket bilinear basis), all paired with V6 v4's dual-path processing (`z_cyto`/`z_endo` + MHC/ctx gate), bounded WT `delta_load=2.0`, dedicated MS encoder, detached Q5 upstream, and all Dec 20 generalization fixes.

---

## 2. Dataset & Curation Contract (`2026-12-20_presto-v13-unified`)

- **Local artifact:** `artifacts/2026-12-20_presto-v13-unified`
- **Modal Volume:** `presto-checkpoints:/2026-12-20_presto-v13-unified`
- **Hitlist version:** `2.172.0` (`2026-12-17T21-04-53Z` bundle + `~/.hitlist/training_corpus/v13`)
- **Embargo:** 64,189 unique protected peptides (15 VAL panels + sealed TEST; `test_accessed = False`), 1,828,372 excluded MS+protected I/L keys, 208,987 protected 8-mers.

| Shard | Rows | Size | Notes |
|---|---:|---:|---|
| `elution_ms_positives_cls1.parquet` | 3,857,581 | 426.0 MB | +179k Cls I MS positives vs v4.9 |
| `elution_ms_positives_cls2.parquet` | 1,206,097 | 134.4 MB | Full Hitlist v13 Cls II MS |
| `binding_and_stability_cls1.parquet` | 283,701 | 25.2 MB | Exact + censored bounds + stability QC |
| `binding_and_stability_cls2.parquet` | 525,277 | 48.6 MB | Exact + censored bounds + stability QC |
| `tcell_and_tcr_cls1.parquet` | 124,689 | 10.0 MB | Reused verified v12 T-cell/TCR shard |
| `tcell_and_tcr_cls2.parquet` | 65,164 | 5.4 MB | Reused verified v12 T-cell/TCR shard |
| `bulk_proteomics_4enzyme_v1.parquet` | 160,000 | 16.5 MB | 4-enzyme proteolytic specificity |
| `quantitative_apc_contrasts_v2.parquet` | 399,331 | 44.6 MB | CRISPR KO / cytokine / chaperone contrasts |
| `wave10_yeast_continuous.parquet` | 71,805 | 2.3 MB | Yeast continuous binding |
| `wave10_q1_processing_full.parquet` | 60,888 | 2.7 MB | Direct cleavage / processing |
| `wave10_q4_ms1_detect.parquet` | 21,184 | 0.9 MB | ProteomeTools MS1 detectability |
| `wave10_q5_nk_receptors.parquet` | 42,983 | 1.2 MB | Fixed per-dataset z-score (preserves NKG2A vs NKG2C ordering) + `coreceptor="neither"` |
| `wave10_q3_quant_abundance.parquet` | 20,729 | 1.2 MB | Preserves physical `log10(copies/cell)` on `wu_2019_lc_mrm` (`cellular_quantity:copies_per_cell`) |
| `wave11_dia_dda_observations.parquet` | 139,345 | 5.1 MB | 718 runs, 31 datasets; 2,547,438 Hitlist TEST rows dropped |
| `wave11_paired_dia_vs_dda.parquet` | 21,266 | 0.7 MB | Paired DIA vs DDA peptides (`rho=0.7026`) |
| `wave11_ms_physics_observations.parquet` | 121,611 | 3.8 MB | 99,880 RT (**19,442 unseen-study Sarkizova VAL**) + 21,731 IM (**100% with physical `precursor_charge`**) |

---

## 3. Tested Conditions (Full-Model H100! Arms)

| Arm | Base Architecture | Params | Steps × BS | LR | Register Prior | Causal / Generalization Upgrades |
|---|---|---:|---:|---:|---|---|
| `A1_v4_adapted_v13` | V4 (`Presto`), warm-started from `V4.9 B2` (`last.pt`) | ~14.7M | 3,500 × 192 | 1.0e-4 | IMGT 46-slot direct pocket bilinear + `groove_topology_embedding` | Strips `tcell_thymic_tolerance=False` (human-only `.npz` sidecar removed), `allow_runtime_provenance_enrichment=False`, `bio_prior_anchor_weight=0.10`, clean 1:12 OTF (`k_hard=0`), Hitlist v13 |
| `A2_v9_dense_scan_dualproc` | `PrestoV8` (`v8_poly_grid_geom_attn__add_proj`, `M_5.3M`) | 7.84M | 3,000 × 512 | 4.5e-4 | Dense 1-aa contiguous shift scan (`max_scan_shifts=24`) + groove-conditioned contact | Dual-path processing (`z_cyto`/`z_endo` + MHC/ctx gate), `pres_wt_delta_bound=2.0`, `pres_residual_l2=0.02`, `groove_topology_dropout_p=0.15`, dedicated MS encoder, detached Q5 upstream, charge-aware physical IM/RT, exact-0 WT/continuous modulators, exogenous flank gating, `kon` coupling, full cell-type vocab |
| `A3_v9_sliding_xattn_dualproc` | `PrestoV8` (`v8_sliding_xattn__add_proj`, `M_5.3M`) | 6.68M | 3,000 × 512 | 4.5e-4 | Explicit sliding cores (`unified_candidates_v2_cached`, zero IMGT) + 2-layer raw-groove cross-attention + groove geometric prior | Identical to `A2` (pure 1-change register prior ablation) |
| `A4_v9_sliding_softpocket_dualproc` | `PrestoV8` (`v8_sliding_softpocket__add_proj`, `M_5.3M`) | 6.14M | 3,000 × 512 | 4.5e-4 | Explicit sliding cores (`unified_candidates_v2_cached`, zero IMGT) + unblurred `9×64` core×groove-grid soft-pocket bilinear (PDB/entropy init) + 1-layer cross-attn + groove geometric prior | Identical to `A2` (pure 1-change register prior ablation) |

---

## 4. Run Tracking & Results (In Progress)

- Launch commands:
  - Colab A100: `PRESTO_BACKEND=colab PRESTO_GPU=A100 bash experiments/2026-12-20_0900_antigravity_v9-generalizing-v4-causal-register-bakeoff/reproduce/launch.sh <ARM>`
  - Modal H100! (once spend limit raised): `PRESTO_BACKEND=modal PRESTO_GPU=H100! bash experiments/2026-12-20_0900_antigravity_v9-generalizing-v4-causal-register-bakeoff/reproduce/launch.sh all`
- Observed GPU/VRAM, held-out validation scoreboards (Dec 18 selected references), unseen-study Sarkizova RT Spearman, charge-aware IM RMSE (`1/K0`), and per-example validation prediction dumps will be populated upon run completion.
