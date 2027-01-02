# Presto V9 Generalizing Full-Model Bakeoff — Adapted V4 vs Causal DAG & Binding Register Priors (Hitlist v13)

- **Date:** 2026-12-20
- **Branch:** `feat/v9-generalizing-v13` (cleanly separated from `feat/presto-v87-dense-scan-io` and `archive/codex-v9-ms-and-hybrid-20261219`)
- **Hardware:** Modal `PRESTO_MODAL_GPU=H100!` (4 parallel arms, matched hardware contract)
- **Dataset:** Latest Hitlist v13 (`hitlist==2.171.0`, bundle `2026-12-17T21-04-53Z` + `training_corpus/v13`, compiled to `2026-12-20_presto-v13-unified` under strict `ClassSeparatedProtectedIndex` embargo, `test_accessed = False`)

## 1. Generalization-Killer Remediation (Zero Memorization, Zero Unseen-Run Abstention)

Before training, fix every generalization killer uncovered in our Dec 20 audit:

1. **Instrument Physics (Q4 MS — Zero `run_id` / Study-ID Lookup):**
   - `scripts/build_wave11_dia_dda_intensity.py`:
     - Upgrade default source to Hitlist `v13` (`samples.parquet` + `quantitative_ms.parquet`).
     - Respect `split_partition`: strictly exclude `split_partition == "test"` from Wave 11 train/val; keep `sarkizova_2020_monoallelic_hla1` strictly in `val` as a **100% unseen-lab / unseen-run** RT generalization holdout (zero Sarkizova rows in train!).
     - Preserve `precursor_charge` on all RT, IM, and intensity observations; raise per-dataset RT/IM caps keeping whole runs intact.
   - `models/presto_v8.py` + `training/train_v8.py`:
     - Add continuous physical `precursor_charge` encoder (`[z/3, 1/z, log(z), has_charge]`, exact `0.0` when unknown) entering ONLY Q4 MS readout (zero Q0/Q1/Q3/Q5 leak).
     - Train `ms_quantity:retention_time` with within-run Pearson + pairwise rank + unit-variance standardization anchor -> outputs a universal standardized **iRT** coordinate for ANY unseen run/lab.
     - Train `ms_quantity:ion_mobility` directly in physical `1/K0` units (`SmoothL1` + within-run Pearson) with 25% missing-charge training dropout so BOTH recorded-charge and missing-charge generalize to unseen runs.
     - Remove `max_len=64` crash on `ms_backbone` (use full `config.max_length`).
2. **V8.7 Silent Generalization & Data-Wiring Fixes:**
   - `PhysiologicalContextEncoder`: normalize `cell_type` case-insensitively and map all 14 canonical corpus cell types + aliases (instead of dropping 11/14 to `0`); avoid double-`log1p` when `comp.unit == "log1p_tpm"`; support `"elevated"`/`"overexpressed"`/`"increased"` component states; keep `z_ctx == 0.0` at unperturbed WT.
   - `ContinuousAssayModulator`: zero-init `w_lin` and `w_out` (so 0-row axes `time/salt/conc` inject exact `0.0` instead of random noise on OOD inputs); gate `e_ms_mod` continuous context to MS/digest rows only.
   - Exogenous delivery causal hygiene: gate endogenous processing-only `c_delta_ctx` cleanly on `delivery in ("peptide", "preformed_pmhc")` and unify `predict_panel()` T-cell delivery routing with `forward_batch()`.
   - Anchor `kon` physically to `koff - log10_kd + 9.0` (consistent with `Kd [nM]`, `koff [1/s]`, `kon [1/(M*s)]`), restrict competitive binding assay head shifts (`aff_assay_offset`) from distorting within-allele peptide ranks (`±0.5` peptide residual cap on top of allele-level shift), and preserve `mechanism` distinction (`competitive` vs `direct`).
   - `data/ectodomain.py` + `models/presto_v8.py`: stop `ensure_4domain_mhc()` from forcing unknown-class MHCs to Class I `HLA-A*02:01 + human B2M` with `grooves_on_same_chain=True`; add `groove_topology_dropout_p=0.15` so `grooves_on_same_chain=None` is in-distribution; align `PrestoV8Config.species_vocab` with common+Latin species names.
   - `data/build_wave10_holistic_hitlist.py`: preserve physical `log10(copies/cell)` on `wu_2019_lc_mrm` (`cellular_quantity:copies_per_cell`) and z-score NK assays per dataset (not per receptor) so cross-receptor ordering (`NKG2A` vs `NKG2C`) is preserved.

## 2. Four-Arm Full-Model Bakeoff on Hitlist v13 (H100!, Not Sidecars)

All 4 arms train full end-to-end models on the exact same Hitlist v13 corpus (`test_accessed = False`) and are evaluated on the exact same held-out validation suites (canonical 6-metric matched reference scoreboard + `CD4+` + `1:999 I/II` + unseen-species `Chicken II`/`Pig I`/`Cattle I` + unseen-lab `Sarkizova` RT + charge/no-charge `IM 1/K0` + `10/10` causality + `Q1` cleavage + `paired TCR` + per-example VAL prediction dumps):

| Arm | Model Family | Register Prior / Binding Core | Causal / Processing Structure | Budget (`H100!`) |
|---|---|---|---|---|
| `A1_v4_adapted_v13` | Adapted `V4.9 B2` (`models/presto.py`) | V4 explicit registers + 2-round cross-attn + pocket features (`topo=True`) | Stripped of `ThymicIndex`, runtime provenance parsing, and `study_offset`; `tcell_unknown_track_fallback=True`; causal `B2M`/`IFNG` monotone hardening; retrained on Hitlist v13 | `3,500` steps × `bs=192` |
| `A2_v9_dense_scan_dualproc` | Streamlined Causal V9 (`PrestoV8` scratch) | **Prior 1 (Dense Continuous Window Scan):** 64-slot groove grid + dense 1-residue contiguous scan + groove-conditioned contact + PDB/entropy init (zero IMGT, zero 9-mer) | Full streamlined causal DAG + **V6 `v4` dual-path processing (`z_cyto`/`z_endo` + learned MHC+ctx gate)** + bounded WT `delta_load=2.0` + `dedicated_ms_encoder` (iRT + charge-conditioned `1/K0`) + `detach_q5_upstream` + `sqrt`-stability | `3,000` steps × `bs=512` |
| `A3_v9_sliding_xattn_dualproc` | Streamlined Causal V9 (`PrestoV8` scratch) | **Prior 2 (Explicit Sliding Contiguous Cores + Cross-Attn, Zero IMGT):** `unified_candidates_v2` (full-span + sliding 9-mers + PFRs, zero `mhc_class` branch) + 2-layer core-to-raw-groove cross-attention + learned groove geometric energy prior + Boltzmann pooling | Identical streamlined causal DAG & Hitlist v13 pools as `A2` | `3,000` steps × `bs=512` |
| `A4_v9_sliding_softpocket_dualproc` | Streamlined Causal V9 (`PrestoV8` scratch) | **Prior 3 (Explicit Sliding Contiguous Cores + Learned `9 × 64` Soft-Pocket Bilinear Basis, Zero IMGT):** Same `unified_candidates_v2` cores + unblurred `9 × 64` core×groove-grid bilinear energy basis (entropy + PDB contact init, zero IMGT sidecar!) + geometric register prior + Boltzmann pooling | Identical streamlined causal DAG & Hitlist v13 pools as `A2`/`A3` | `3,000` steps × `bs=512` |

## 3. Promotion & Next-Step Gate

- Compare all 4 arms on matched validation rows (6-metric selected reference mean, per-task scores, `1:999`, unseen-species, unseen-lab `Sarkizova` RT, charge/no-charge `IM 1/K0`, and `10/10` causality).
- Take the winning streamlined causal register architecture (or hybrid winner) to full V4-scale compute (`8k–10k` steps on `H100!`, multi-seed) and wrap it natively in V9's `Sample`/`Question`/`Measurement`/`Answer` public API while keeping `TEST` sealed until final selection.
