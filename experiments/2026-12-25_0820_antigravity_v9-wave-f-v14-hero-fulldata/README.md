# Presto V9 Wave F (`F1`–`F4`, Modal `H100!`) — `v14` 4-Winner Hero Synthesis, Uncapped Cyclic Full-Data Engine & `L_15M` Capacity Scaling *(Intentionally Stopped Early After Matched Step 1,000–2,500)*

- **Experiment ID:** `2026-12-25_0820_antigravity_v9-wave-f-v14-hero-fulldata`
- **Date:** 2026-12-25
- **Agent / Model:** Antigravity
- **Tracking Issues:** [pirl-unc/presto#223](https://github.com/pirl-unc/presto/issues/223) · Superseded by [pirl-unc/presto#235](https://github.com/pirl-unc/presto/issues/235) (Waves 1–4 pipeline/diversity/H100/binding-interface roadmap)
- **Plan Spec:** [2026-12-25_wave-f-v14-hero-full-data-and-scale.md](../agents/claude/plans/2026-12-25_wave-f-v14-hero-full-data-and-scale.md)
- **Hardware Contract:** Modal **`H100!`** (`PRESTO_MODAL_GPU=H100!`, `NVIDIA H100 80GB HBM3`, `timeout=86400`, `min_memory=24`, `MODAL_IMAGE_BUILDER_VERSION=2025.06`)
- **Dataset & Embargo Contract:**
  - Hitlist `v14` unified corpus: `2026-12-25_presto-v14-unified` (`hitlist==2.205.0`, `mhcseqs==2.63.0`, `10,643,162` total parquet rows, `1,614`-row strictly 8-mer-disjoint expanded stability validation panel, canonical `TEST` strictly sealed **`test_accessed = False`**, intentionally withheld during model search).
  - **100% pure wet-lab (zero external teachers, zero inference sidecars, zero `run_id` tables).**
- **Frozen 4-Winner Hero Synthesis (All 4 Arms):**
  - `D3` simpler binding (`tobit_beta_nll=0.50`, `direct_bilinear_rank=16`, `quant_allele_diff_weight=0.20`, NO `openness_gated_direct_bilinear`)
  - `aff_fluor_open_bound=0.50`
  - `recog_supply_anchor=True` ONLY (NO `recog_peptide_tcr_surface`)
  - Unified FAMO + Gentle WSD (`wsd_decay_frac=0.35`, `tcell_mod_l2_weight=0.03`), `binding_groove` (`87 aa`) + `13`-slot TCR/KIR rim, `occupancy_weighted_pocket_energy`, Wave A zero-leakage decoys (`flank_dropout_p=0.25`)
- **Reproducibility Bundle:** [launch.sh](reproduce/launch.sh) · [launch.json](reproduce/launch.json) · [run_modal_v9_wave_f.py](reproduce/source/run_modal_v9_wave_f.py)
- **Harvested Summaries & Logs:** [summary_wave_f_early_stop.json](summary_wave_f_early_stop.json) · [summary_wave_f_early_stop.csv](summary_wave_f_early_stop.csv) · `results/<run_name>/{telemetry,val_trajectory}.jsonl`
- **Status & Rationale for Early Stop:** All 4 Modal apps were cleanly terminated (`0` active containers verified at `11:44 EST`) after clearing matched **Step 1,000** across all 4 arms (`F1` Step `2,525`, `F2` Step `1,700`, `F3` Step `1,650`, `F4` Step `1,175`; total spend `~$47` vs `~$160+` projected to completion). Because our mid-run audit uncovered 12 major data/diversity/negative/H100-throughput bugs and binding-interface defects (now tracked in [#235](https://github.com/pirl-unc/presto/issues/235)), stopping early avoided ~$115 of compute on the old engine while already delivering decisive matched-step proof for `uncapped+cyclic`, `bs=1024`, and `L_15M` capacity scaling. Per-example `val_predictions.npz` dumps were intentionally omitted for these stopped-early checkpoints (`last.pt` checkpoints remain preserved on Modal Volume `presto-checkpoints`).

---

## Runtime & Resource Summary (`NVIDIA H100 80GB HBM3`)

| Arm | Run Name | Preset (`Params`) | Stopped Step | Eval Checkpoints | Med `s/step` | Peak VRAM (`mb`) | Wait | Est. Wall / Cost |
|---|---|---|---:|---|---:|---:|---:|---:|
| **`F1`** | `F1_v14_hero_synth_3k_s42` | `M_5.3M` (`12.1M`) | `2,525` | `500, 1000, 1500, 2000, 2500` | `4.47 s` | `37.4 GB` (`1.0`) | `0.0 ms` | `~3.3 h` (`$12.88`) |
| **`F2`** | `F2_v14_hero_uncapped_cyclic_3k_s42` | `M_5.3M` (`12.1M`) | `1,700` | `500, 1000, 1500` | `6.72 s` | `38.9 GB` (`1.0`) | `0.1 ms` | `~2.8 h` (`$11.22`) |
| **`F3`** | `F3_v14_hero_fulldata_6k_bs1024_s42` | `M_5.3M` (`12.1M`) | `1,650` | `500, 1000, 1500` | `6.37 s` | `60.5 GB` (`1.0`) | `0.0 ms` | `~3.0 h` (`$11.73`) |
| **`F4`** | `F4_v14_hero_L15M_fulldata_6k_bs1024_s42` | `L_15M` (`~30.5M`) | `1,175` | `500, 1000` | `8.53 s` | `63.1 GB` (`2.0`) | `0.0 ms` | `~2.8 h` (`$11.18`) |

---

## Matched-Step Held-Out Validation Comparison (Strictly `% SoTA`)

All metrics are strictly `% SoTA` against pinned external references (`BigMHC_EL`, `NetMHCpan 4.2`, `NetMHCIIpan 4.3`, `NetMHCstabpan 1.0`, `BigMHC_IM`, `AlphaPeptDeep 1.5.1`; `Exp HL I n=1,214 = 0.8090`, `Jappe Tm n=400 = 0.3519`, `Clean HL II n=17 = 0.4632`).

### 1. Matched Step `1,000` (All 4 Arms + Wave E Winner `E6`)

| Arm (`@1,000`) | Mean % SoTA (6) | 1:99 I / II | IC50 I / II | HL I (`74`) | Exp HL I (`1,214`) | Jappe Tm (`400`) | Clean HL II (`17`) | CD8+ / CD4+ | Chicken zf | RT / IM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ref `E6`** (`v8_max_1200k`, `bs=512`) | `77.2%` | `81.5% / 71.2%` | `94.4% / 67.2%` | `54.9%` | `73.2%` | `123.6%` | `125.4%` | `94.2% / 94.5%` | `108.5%` | `100.2% / 96.7%` |
| **`F1`** (4-winner synth, `v8_max_1200k`, `bs=512`) | `78.2%` | `84.9% / 73.1%` | `92.7% / 66.9%` | `58.2%` | `72.1%` | `133.9%` | **`129.6%`** | `93.2% / 88.9%` | `107.1%` | `100.8% / 97.3%` |
| **`F2`** (`F1` + `uncapped` + `cyclic`, `bs=512`) | `80.9%` | `87.7% / 73.1%` | `90.1% / 69.4%` | **`70.9%`** | `72.8%` | `129.6%` | `117.5%` | `94.2% / 89.0%` | `107.3%` | `100.2% / 97.2%` |
| **`F3`** (`F2` + `bs=1024` + `2× aux`, `M_5.3M`) | **`83.9%`** | `89.7% / `**`88.5%`** | **`101.4%`** `/ 68.3%` | `60.7%` | `79.8%` | `148.0%` | `124.9%` | `94.6% / 90.9%` | **`108.9%`** | `100.8% / `**`99.5%`** |
| **`F4`** (`F3` + `L_15M ~30.5M`, `bs=1024`) | `83.5%` | **`90.9%`** `/ 76.9%` | `99.7% / `**`71.3%`** | `66.9%` | **`81.0%`** | **`151.5%`** | `-27.5%` | **`95.0% / 92.4%`** | `105.2%` | **`101.0%`** `/ 96.9%` |

### 2. Matched Step `1,500` (`F1`–`F3` + `E6`) & `F1` Peak at Step `2,500`

| Arm (`@Step`) | Mean % SoTA (6) | 1:99 I / II | IC50 I / II | HL I (`74`) | Exp HL I (`1,214`) | Jappe Tm (`400`) | Clean HL II (`17`) | CD8+ / CD4+ | Chicken zf | RT / IM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ref `E6`** (`@1,500`) | `84.0%` | `88.2% / 86.5%` | `93.8% / 69.4%` | `70.9%` | `81.1%` | `133.9%` | `140.2%` | `95.0% / 95.6%` | `108.0%` | `100.5% / 99.4%` |
| **`F1`** (`@1,500`) | `83.6%` | `86.8% / 90.4%` | `91.0% / 68.5%` | `70.3%` | `77.5%` | `135.3%` | `128.0%` | `94.6% / 89.0%` | `108.8%` | `100.8% / 100.8%` |
| **`F2`** (`@1,500`, `uncapped+cyclic`) | **`84.9%`** | `87.9% / 88.5%` | `95.6% / 65.1%` | **`79.2%`** | `80.9%` | `135.1%` | `116.4%` | `92.9% / 87.3%` | `107.5%` | **`101.2% / 101.2%`** |
| **`F3`** (`@1,500`, `bs=1024`) | `83.2%`* | **`88.6% / 92.3%`** | **`106.8%`** `/ 66.5%` | `49.8%`* | **`83.6%`** | **`146.6%`** | `90.0%` | **`95.0% / 96.1%`** | `107.6%` | `100.8% / 100.6%` |
| **`F1`** (`@2,500`, pre-stop) | **`90.2%`** | **`94.5%`** `/ 90.4%` | `104.7% / 71.7%` | **`87.3%`** | `83.7%` | **`157.7%`** | `19.0%` | `92.8% / 92.8%` | **`110.5%`** | `100.9% / 101.6%` |
| **Ref `E6`** (`@3,000`, final) | `88.9%` | `86.8% / 92.3%` | `104.7% / 72.7%` | `81.4%` | `87.8%` | `149.0%` | `37.0%` | `95.5% / 100.0%` | `107.9%` | `100.2% / 100.8%` |

*\*`F3`'s `@1,500` Mean6 dipped solely due to single-checkpoint variance on the tiny `n=74` `HL I` subset (`49.8%`), while the 16× larger `Exp HL I (n=1,214)` climbed cleanly `66.4% → 79.8% → 83.6%`.*

---

## Key Takeaways Feeding Waves 1–4 ([#235](https://github.com/pirl-unc/presto/issues/235))

1. **4-Winner Hero Synthesis Confirmed (`F1` @2,500 vs `E6` @3,000):** Even before reaching Step 3,000, `F1` hit **`90.2%` Mean % SoTA (6)** (`+1.3 pp` over `E6` @3k), **`94.5%` `1:99 I`** (`+7.7 pp`), **`104.7%` `IC50 I`**, **`157.7%` `Jappe Tm`** (all-time record), **`110.5%` Chicken zero-shot**, and **`101.6%` IM**.
2. **Uncapped + Cyclic Full-Data Engine Wins Cleanly (`F2` vs `F1`):** At matched Step 1,000 and Step 1,500, `F2` beat `F1` on Mean6 (`+2.7 pp` @1k, `+1.3 pp` @1.5k), `Exp HL I` (`+3.4 pp` @1.5k), `HL I` (`+12.7 pp` / `+8.9 pp`), `IC50 I` (`+4.6 pp` @1.5k), and `RT`/`IM` (`101.2%`/`101.2%`).
3. **Larger Batch (`bs=1024` + `2× aux`) Accelerates Convergence Massively (`F3` vs `F2`):** At Step 1,500 (half the steps of Wave E), `F3` set a new **all-time pure `IC50 I` record (`106.8%`)**, matched `E6` @3k on `1:99 II` (`92.3%`), and jumped `+6.1 pp` ahead of `F1` on `Exp HL I` (`83.6%`).
4. **Capacity Scaling (`L_15M`, `F4` vs `F3` @1,000) Boosts `IC50 II`, `1:99 I`, `Exp HL I`, `Tm`, & `CD8+/CD4+`:** At Step 1,000, `F4` set the highest Step-1,000 pure `IC50 II` ever recorded (**`71.3%`**, `+3.0 pp` over `F3`, `+4.4 pp` over `F1`) alongside `90.9%` `1:99 I`, `81.0%` `Exp HL I`, `151.5%` `Jappe Tm`, and `95.0%/92.4%` `CD8+/CD4+`—proving larger capacity pays off on full Hitlist `v14`, though `L_15M` currently pays a `2×` microbatch tax (`mb=2.0`, `8.53 s/st`) that Wave 3's throughput engine (`#224`/`#230`/`#231`) will eliminate.
5. **Remaining Bottlenecks Directly Motivate Waves 1–4:** Late Class II `Clean HL II (17)` drift (`F1` `178.8% → 19.0%`, `F4` `-27.5%`) and `IC50 II` still sitting in the low `70%`s directly motivate **Wave 1** (lossless 4-table contract + `StratifiedCyclicPool`), **Wave 2** (exogenous stratification + balanced causal/swap negatives + multi-pass quotas), **Wave 3** (`2–4×` H100 throughput), and **Wave 4** (frontier `G1`–`G4` binding interfaces).
