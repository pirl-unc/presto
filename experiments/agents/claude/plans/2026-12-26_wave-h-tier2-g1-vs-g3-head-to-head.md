# Wave H — Tier-2 Head-to-Head (`G1` vs `G3`) + Single-Factor Fast-HNM Parity Spec

**Date:** 2026-12-26  
**Author:** Antigravity  
**Status:** Ready to launch — Hitlist `2.211.0` (`mhcseqs 2.63.0`, `mhcgnomes 3.107.2`) verified 4-table `training_export` (`25,876,540` obs + `4,098,498` contrasts, `zero_export_caps=true`, `n_excluded_rows=0`) built, forensically audited, and verified with `test_accessed = False` + `Gallus`/`Canis` holdout exclusion.  
**Parent Roadmap:** `pirl-unc/presto#235`, `pirl-unc/presto#236`  
**Previous Wave:** Wave G (`experiments/2026-12-25_1415_antigravity_v9-wave-g-binding-interfaces/`)  

---

## 1. Forensics Motivation From Wave G (`1,500` Steps × `bs=1024`)

Wave G cleanly narrowed our frontier binding interfaces from 5 candidates (`G0`–`G4`) down to **2 Tier-2 finalists** while retiring `G4` (`pairformer_sinkhorn`, `-42.3 pp*` 1:99 II / `-11.6 pp*` IC50 II / `-30.3 pp` VAL registers vs `G3`) and deprioritizing `G2` (`sliding_bidirectional`, `15.1 s/step` without beating `G1`):

1. **`G1` (`sliding_softpocket_fixed`, `13.85M` params):** New all-time pure record (**96.5%** All-14, **90.8%** CD8+ `+1.9 pp*`, **97.5%** CD4+ `+4.0 pp*`, **100.0%** 1:999 II `+27.6 pp`, **123.8%** Clean Class II Half-Life, **11/11** biological causality, **86.5%** VAL / **99.3%** PDB registers).
2. **`G3` (`pairformer_monotone_dp`, `13.89M` params, zero hard-coded 9-mer slicing):** Steepest trajectory (+18.6 pp in 1,000 steps), #1 on `1:99 II` (**86.5%**), #1 on `Clean Class II Half-Life` (**138.1%**), #1 on `Pig SLA` (**101.1%**), #1 on `Retention Time` (**102.1%**), #1 on VAL Register Accuracy (**88.5%**, DRB1 **90.2%**), **11/11** biological causality, and **49.3 GB** VRAM (single micro-batch) — with live H100! benchmarks already confirming **2.58×** faster steps via `--hard-decoy-shared-bank-size 32 --hard-decoy-every-k-steps 4 --use-torch-compile`.
3. **Forensic gap targeted in Wave H:** In Wave G, `stream_coverage_telemetry` showed `class1_quantitative_affinity` (`172k` rows across `397` exogenous strata at `power=0.70`) gave mega-alleles (`HLA-A*02:01`, `A*03:01`, `A*11:01`) only **0.588 epochs** by Step 1,500 (`IC50 I = 85.6%–91.6%` vs `E6 104.7%`), while `class2_quantitative_affinity` got **1.794 epochs** (`99.94%` coverage) and set a new pure record (**77.3%**). Scaling to `4,000–6,000` steps × `bs=2048` + gentle `--class1-quant-stratify-power 0.80` gives Class I affinity `5–8` full epochs while preserving rare/non-human allele coverage!

---

## 2. Corpus Options (Zero Leakage, `test_accessed = False`)

| Option | Corpus | Total Train/Val Rows | Key New Wet-Lab Signal vs Wave G `v14` | Readiness |
|---|---|---|---|---|
| **Option A (`v14b` uncapped)** | `artifacts/2026-12-25_presto-v14b-uncapped/` (Hitlist `2.208.0` shards) | **15.13M** (+6.64M vs `v14`) | Uncapped Wave 11 (`3.74M` intensity, `2.42M` RT/IM), uncapped 4-enzyme bulk (`901k`), `606k` untyped MS, 100% 10-axis `ms_assay` on `395k` APC contrasts | **Built & verified on disk right now** (`~1.1 GB` upload to Modal Volume) |
| **Option B (SELECTED — Hitlist `2.211.0` 4-table + `v14b` supplement)** | `artifacts/2026-12-26_hitlist-2211-training-export/` (`925 MB`) + `v14b` supplement (`supp_bind2`, `supp_bind1`, `supp_bulk`) | **25.88M** raw (`18.89M` zero-leak train + `1.10M` APC contrasts + `1.38M` aux val) | Native columnar Arrow (`4.12M` Cls I MS, `1.29M` Cls II MS, `515k` untyped MS, `215k` Cls I quant + `69k` Cls I qual, `111k` Cls II quant + `462k` Cls II qual, `190k` neg-controlled T-cell, `343k` processing [i20S/c20S/ERAP/MEROPS/TAP], `680k` yeast, `47k` NK [KIR+NKG2A/C], `66k` MS1, `5.13M` qMS, `2.49M` RT, `1.34M` IM, `902k` 4-enzyme digests, `1.10M` APC contrasts, `7.2k` DIA-vs-DDA) | **Verified on disk & audited (`0` validation errors, `0` species/embargo leaks)** |

---

## 3. Strict Single-Factor Experimental Matrix (Tier-1 Parity Gate -> Tier-2 Head-to-Head)

### Stage 1 — Fast Single-Factor Speedup Accuracy-Parity Check (`1,500` steps × `bs=1024`, ~40–50 min, `~$5`)
Before committing Tier-2 budget to fast hard-negative mining (`--hard-decoy-shared-bank-size 32 --hard-decoy-every-k-steps 4`), verify strict single-factor accuracy parity against `G3` (`every-k=1`, `shared-bank=0`) on the exact same corpus (`v14` or chosen Tier-2 corpus):

| Arm | Single Factor Varied | Steps × BS | Expected Wall / Cost (Modal `H100!`) | Pass Gate |
|---|---|---|---|---|
| **H0_parity** | `G3` + `--hard-decoy-shared-bank-size 32 --hard-decoy-every-k-steps 4 --use-torch-compile` | `1,500 × 1024` | `~1.0 h` / `~$4.50` | Within `[-1.0 pp, +inf)` of Wave G `G3` on Mean % SoTA (6), `1:99 I/II`, `1:999 I/II`, and `11/11` causality, with `>=2.0×` speedup |

### Stage 2 — Tier-2 Head-to-Head (`4,000`–`6,000` steps × `bs=2048` on Modal `H100!`)
Exact matched compute, corpus, optimizer (Muon + AdamW WSD), seed (`42`), `--class1-quant-stratify-power 0.80`, `--thermodynamic-half-life-anchor --half-life-kinetic-residual-bound 0.45`, `--openness-gated-pres-ctx`, and `--use-torch-compile` (plus `shared_bank32 + every-k=4` if `H0_parity` passes; otherwise `every-k=1`):

| Arm | Binding Interface | Params | Steps × BS | Eval Cadence | Expected Wall / Cost (`H100!`) |
|---|---|---|---|---|---|
| **H1_G1_tier2** | `sliding_softpocket_fixed` (Wave G Pareto winner) | `~13.85M` | `5,000 × 2048` | Every `500` steps + full `1:999` + `.npz` dumps | `~4.5–5.5 h` / `~$20–$24` |
| **H2_G3_tier2** | `pairformer_monotone_dp` (Design A frontier winner) | `~13.89M` | `5,000 × 2048` | Every `500` steps + full `1:999` + `.npz` dumps | `~5.0–6.0 h` / `~$22–$26` |
| **H3_G3_L15M_tier2** | `pairformer_monotone_dp` scaled (`L_15M`, `~30M` params — exact 1-factor scale-up of `H2`) | `~30M` | `5,000 × 2048` | Every `500` steps + full `1:999` + `.npz` dumps | `~7.5 h` / `~$33` |

---

## 4. Verification & Closeout Contract (`AGENTS.md`)

- **Requested GPU:** `PRESTO_MODAL_GPU=H100!` (record observed `NVIDIA H100 80GB HBM3` from logs).
- **Per-example dumps:** Save `val_predictions.npz` at final checkpoint for 4,000-resample paired bootstrap 95% CIs (`H2 - H1`) across all 14 benchmarks, including exact regression (`Spearman`, `Pearson`, `RMSE` in `log10(nM)`) and `<=500 nM` thresholded metrics (`accuracy`, `balanced_accuracy`, `precision`, `recall`, `F1`, `AUROC`, `AUPRC`), plus PDB (`n=151`) and VAL (`n=244`) register accuracy and 11/11 biological causality probes.
- **Anti-noise:** Report last-3-eval rolling median alongside final checkpoint, plus full `stream_coverage_telemetry` (now including all 4 `class2_elution_ms` sub-samplers).
- **Generalization hygiene:** Canonical `TEST` remains strictly sealed (`test_accessed = False`).
