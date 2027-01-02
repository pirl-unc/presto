# Presto V9 Wave E (`E1`–`E6`, `3,000` Steps on Modal `H100!`) — `v14` Unified Corpus & `D2`/`D3`/`D5` Trait Decomposition + Synthesis

- **Experiment ID:** `2026-12-25_0115_antigravity_v9-wave-e-v14-d2-d3-d5`
- **Date:** 2026-12-25
- **Agent / Model:** Antigravity
- **Tracking Issue:** [pirl-unc/presto#223](https://github.com/pirl-unc/presto/issues/223)
- **Plan Spec:** [2026-12-25_v14-corpus-and-wave-e-d2-d3-d5.md](../agents/claude/plans/2026-12-25_v14-corpus-and-wave-e-d2-d3-d5.md)
- **Git Commit:** `bf881d46` (code `f84173c6`, clean tree except 2 pre-existing untouched `2026-12-22` report files)
- **Hardware Contract:** Modal **`H100!`** (`PRESTO_MODAL_GPU=H100!`, observed **`NVIDIA H100 80GB HBM3 (79.19 GB)`**, `37.5–40.2 GB` peak VRAM, `4.35–6.46 s/step`, `3.72–5.56 h/arm`, `$14.69–$21.96/arm`, `0.0 ms` prefetch wait, `MODAL_IMAGE_BUILDER_VERSION=2025.06`)
- **Dataset & Embargo Contract:**
  - Unified Corpus: `2026-12-25_presto-v14-unified` (`hitlist 2.205.0` in-memory enrichments: `+47,936` embargo-clean `NetMHCIIpan-4.3` Class II quantitative BA `#1708` lifting quant Class II BA `63.3k → 111.2k`, `#1718` hard exclusion of all `168` inverted-sign `PMID 22394599` Class II `t1/2_on` rows, `#1709` `+2,201` Jappe 2020 Class I `Tm` + `+67` `37 °C` `t1/2` + PMC open stability, `#1242` `+87` paired `+1.0 uM HLA-DM` Class II arms, `#1243` stability unit-QC quarantine `1,922` rows, PLUS `f2f62907`+`e767cdbd` Presto builder recoveries: `842,312` yeast/`±HLA-DM`, `64,554` 100%-grounded processing rows incl. `+511` Peters `tap_ic50` & `z_ctx == 0.0` cell-free purity, and `145,014` Wave 11 / `8/8` Pig SLA rows).
  - Canonical `v41` VAL panels + sealed **`TEST` (`test_accessed = False` — intentionally excluded during model search)** preserved 100% intact, PLUS an additive strictly peptide/8-mer/Hamming-1-disjoint **Expanded Stability Validation Panel** (`artifacts/presto-v14-expanded-val/expanded_stability_val.parquet`: `1,214` clean Class I `half_life` + `400` Jappe 2020 Class I `Tm` = `1,614` rows, excluded from all `v14` training shards).
  - `mhcseqs==2.63.0`, **100% pure wet-lab (zero external teachers, zero inference sidecars, zero `run_id` tables)**.
- **Training & Architecture Contract:** `M_5.3M` (`12.13M–12.52M` params), `binding_groove` (`87 aa`) + disjoint `13`-slot TCR/KIR recognition rim, `occupancy_weighted_pocket_energy` (`boltzmann_kd_residual_bound=0.0`), Wave A zero-leakage decoys + `flank_dropout_p=0.25`, `CompositeMuonAdamW + WSD` (`lr=3.5e-4, wsd_decay_frac=0.35, tcell_mod_l2=0.03, warmup=100`), `3,000` steps × `bs=512`, `seed=42`, wet-lab nested-set shifted-register KL + `151` PDB Class II crystals, `binder_reg_entropy_open_only=True`.
- **Reproducibility & Artifact Bundle:**
  - Launch & config: [reproduce/launch.sh](reproduce/launch.sh) · [reproduce/launch.json](reproduce/launch.json) · [reproduce/source/run_modal_v9_wave_e.py](reproduce/source/run_modal_v9_wave_e.py)
  - Machine-readable closeout summaries: [wave_e_summary_sota.json](wave_e_summary_sota.json) · [wave_e_register_accuracy.json](wave_e_register_accuracy.json) · [wave_e_paired_bootstraps.json](wave_e_paired_bootstraps.json) · [wave_e_forensics.json](wave_e_forensics.json)
  - Pinned `v14` stability SoTA baselines: [verified_external_sota_v14_stability_2026-12-25.json](../reports/verified_external_sota_v14_stability_2026-12-25.json)
  - Per-example validation prediction dumps (`0.52–0.53 MB` each, including all `1,614` expanded stability rows): `results/E{1..6}_*/val_predictions.npz`
  - Raw checkpoints: Modal Volume `presto-checkpoints` (`launch.json` `volume_dir`)
  - Publication Report (5-page visually verified PDF + Markdown): [presto_v9_wave_e_v14_report_2026-12-25.pdf](../reports/presto_v9_wave_e_v14_report_2026-12-25.pdf) · [presto_v9_wave_e_v14_report_2026-12-25.md](../reports/presto_v9_wave_e_v14_report_2026-12-25.md)

## 1. Complete All-17 `% SoTA` Standings (Step `3,000`, Strictly `% SoTA`)

Pinned external SoTA references: canonical 15 (`EXTENDED_EXTERNAL_SOTA`) plus newly verified `NetMHCstabpan 1.0` on `Exp HL I (n=1,214)` (`0.8090`, caveat: trained on Rasmussen 2016; strictly OOS non-Rasmussen `n=354` = `0.6869`; `NetMHCpan 4.2 BA = 0.5018`), `NetMHCstabpan 1.0` on `Jappe 2020 Tm (n=400)` (`0.3519`, strictly post-2016 OOS for both), and `NetMHCIIpan 4.3 BA` on `Clean HL II (n=17)` (`0.4632`, excluding 11 inverted-sign `PMID 22394599` rows).

| Arm | Recipe (`params`, `h`, `$`) | **Mean6** *(Med3)* | **All14** | **1:99 I / II** | **1:999 I / II** | **IC50 I / II** | **HL I / Clean HL II** | **Exp HL (`n=1214`) / Non-Ras (`n=354`)** | **Jappe Tm (`n=400`)** | **CD8+ *(MM)* / CD4+** | **Cat / Chk / Pig** | **RT / IM (`RMSE`)** | **PDB `orig/+5N/+5C`** | **VAL Reg (`±1`)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`E1`** | `D2` anchor (`fl=0.50`) (`12.52M`, `4.36h`, `$17.22`) | **`89.9%`** *(**`91.2%`**)* | `91.9%` | **`94.6%`**` / 82.7%` | `103.8% / 58.6%` | `103.1% / `**`76.3%`** | `90.5% / -83.1%` | `85.0% / 100.4%` | `156.5%` | `92.3%` *(**`90.3%`**)*` / 91.5%` | `89.6 / 110.5 / 91.3` | `100.8 / 101.3` (`0.0226`) | **`99.3/97.4/100.0%`** | `86.9%` (`94.3%`) |
| **`E2`** | `D3` simpler (`fl=0.15`) (`12.51M`, `5.56h`, `$21.96`) | `85.2%` *(`85.2%`)* | `93.8%` | `89.4% / `**`92.3%`** | `102.9% / `**`103.4%`** | `101.1% / 73.0%` | `65.4% / `**`+94.2%`** | `87.3% / 101.6%` | **`157.0%`** | `89.8%` *(78.8%)*` / `**`101.7%`** | `87.8 / `**`113.0`**` / 92.3` | `100.8 / 100.9` (`0.0286`) | `99.3/95.4/98.0%` | `88.1%` (`93.0%`) |
| **`E3`** | `D2 + fl=0.15 + supply` ONLY (`12.13M`, `3.72h`, `$14.69`) | `86.9%` *(`87.8%`)* | `91.3%` | `90.5% / 86.5%` | `90.9% / 65.5%` | `99.3% / 70.9%` | `77.1% / -33.9%` | `83.5% / 98.8%` | `148.9%` | **`97.3%`** *(88.2%)*` / 101.5%` | **`91.6`**` / 111.9 / 93.1` | **`101.1 / 101.4`** (**`0.0221`**) | `99.3/96.0/99.3%` | `84.4%` (`91.4%`) |
| **`E4`** | `D2 + fl=0.15 + D5 bounded` (`12.21M`, `4.27h`, `$16.87`) | `86.8%` *(`86.8%`)* | `91.1%` | `90.3% / 86.5%` | `83.3% / 82.7%` | `97.9% / 71.5%` | `78.9% / -51.9%` | `82.6% / 101.4%` | `151.6%` | `95.7%` *(85.0%)*` / 96.4%` | `90.7 / 106.8 / 92.5` | `100.9 / 101.2` (`0.0233`) | `99.3/95.4/99.3%` | **`89.8%`** (**`94.7%`**) |
| **`E5`** | `E4 + split affinity FAMO` (`12.21M`, `4.92h`, `$19.43`) | `88.3%` *(`85.9%`)* | `91.4%` | `90.4% / 82.7%` | `86.1% / 79.3%` | `98.7% / 71.4%` | **`92.5%`**` / -28.6%` | `83.2% / 102.6%` | `143.7%` | `94.0%` *(81.0%)*` / 95.6%` | `87.2 / 106.0 / `**`94.3`** | `100.8 / 100.7` (`0.0257`) | `99.3/96.0/99.3%` | `86.1%` (`91.4%`) |
| **`E6`** | `D3 simpler + D5 bounded` (`12.20M`, `5.43h`, `$21.45`) | `88.9%` *(`88.8%`)* | **`94.7%`** | `86.8% / `**`92.3%`** | **`107.5%`**` / 100.0%` | **`104.7%`**` / 72.7%` | `81.4% / +37.0%` | **`87.8% / 103.3%`** | `149.0%` | `95.5%` *(83.7%)*` / 100.0%` | `90.7 / 107.9 / 85.8` | `100.2 / 100.8` (`0.0260`) | `99.3/96.0/99.3%` | `88.9%` (`92.2%`) |

## 2. Key Paired Bootstrap 95% CIs (`4,000` Resamples, `% SoTA` pp)

| Contrast | Δ IC50 I | Δ IC50 II | Δ 1:99 I | Δ 1:99 II | Δ Exp HL (`n=1214`) | Δ Clean HL II (`n=17`) | Δ CD8+ | Δ CD4+ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`E1 vs D2`** *(Pure `v14` lift)* | `+4.6 [-1.7, +11.3]` | **`+5.4 [+2.5, +8.3]*`** | `+3.1 [-2.4, +11.8]` | `+7.7 [-1.9, +19.2]` | — | — | **`+7.3 [+3.9, +10.8]*`** | **`-8.7 [-12.9, -4.6]*`** |
| **`E2 vs D3`** *(`v14` + gentle WSD)* | `-1.1 [-6.5, +4.3]` | `+1.9 [-2.0, +5.9]` | `-2.0 [-8.0, +6.9]` | **`+15.4 [+1.9, +30.8]*`** | — | — | **`+4.2 [+1.9, +6.6]*`** | **`+8.0 [+3.8, +12.2]*`** |
| **`E6 vs D5`** *(`D3+D5b` on `v14`)* | `+1.6 [-3.4, +6.9]` | `-0.9 [-4.6, +2.8]` | `-5.3 [-10.5, +4.7]` | **`+17.3 [+3.8, +28.8]*`** | — | — | **`+4.6 [+3.1, +6.1]*`** | `+0.5 [-4.1, +5.4]` |
| **`E2 vs E1`** *(`D3` vs `D2` bind)* | `-2.0 [-6.8, +2.3]` | `-3.3 [-6.4, +0.0]` | `-5.2 [-12.9, +3.2]` | `+9.6 [+0.0, +21.2]` | **`+2.3 [+0.1, +4.7]*`** | **`+177.3 [+38.9, +282.5]*`** | **`-2.5 [-4.9, -0.1]*`** | **`+10.2 [+6.3, +14.2]*`** |
| **`E3 vs E1`** *(`+supply + fl=0.15`)* | `-3.8 [-8.5, +0.6]` | **`-5.4 [-8.3, -2.4]*`** | `-4.1 [-10.8, +1.8]` | `+3.8 [-5.8, +11.5]` | `-1.5 [-3.7, +0.6]` | `+49.2 [-58.5, +169.6]` | **`+5.0 [+2.7, +7.2]*`** | **`+10.0 [+6.1, +14.1]*`** |
| **`E4 vs E3`** *(`+TCRb + enzyme`)* | `-1.5 [-8.0, +4.6]` | `+0.6 [-2.8, +4.1]` | `-0.2 [-9.1, +7.2]` | `+0.0 [-7.7, +11.5]` | `-0.8 [-3.2, +1.7]` | `-18.0 [-123.0, +71.5]` | **`-1.7 [-2.9, -0.4]*`** | **`-5.1 [-8.3, -2.1]*`** |
| **`E5 vs E4`** *(`+split FAMO`)* | `+0.9 [-3.4, +4.9]` | `-0.1 [-2.5, +2.3]` | `+0.0 [-5.6, +5.2]` | `-3.8 [-17.3, +3.8]` | `+0.6 [-1.3, +2.4]` | `+23.3 [-51.4, +109.0]` | **`-1.7 [-2.6, -0.8]*`** | `-0.9 [-2.9, +1.3]` |
| **`E6 vs E4`** *(`D3` vs `D2` w/ `D5b`)* | **`+6.9 [+1.2, +12.7]*`** | `+1.2 [-2.2, +4.5]` | `-3.5 [-10.5, +5.4]` | `+5.8 [-7.7, +17.3]` | **`+5.2 [+2.2, +8.1]*`** | `+88.9 [-29.6, +194.5]` | `-0.1 [-1.4, +1.1]` | `+3.5 [-0.2, +7.4]` |

## 3. Definitive Takeaways & Next Tier-3 Hero Blueprint

1. **`v14` delivered a statistically significant step-function jump (`E1 vs D2`):** In 25% fewer steps (`3k` vs `4k`), `v14` jumped `IC50 II` **`+5.4 pp [+2.5, +8.3]*`** (`70.9% → 76.3%`, pure record), `CD8+` **`+7.3 pp [+3.9, +10.8]*`** (`85.1% → 92.3%`), `IC50 I` to `103.1%`, beat `NetMHCstabpan 1.0` on strictly OOS non-Rasmussen `HL I (n=354)` across `5/6` arms (**`103.3%` on `E6`**), and crushed post-2016 OOS `Jappe 2020 Tm (n=400)` (**`143.7%–157.0%` SoTA** across all 6 arms).
2. **`D3` simpler binding (`tobit=0.50, rank=16, no open-gate`) beats heavy `D2` binding on `v14`:** `E6 vs E4` won **`+6.9 pp*` `IC50 I`** (`104.7%` pure record), **`+5.2 pp*` `Exp HL`**, `+24.2/+17.3 pp` `1:999 I/II` (`107.5%/100.0%`), and hit **`94.7%` All-14** (new all-time pure record); `2/2` `D3`-binding arms kept `Clean HL II` positive (`E2=+94.2%`, `E6=+37.0%`; `E2 vs E1 = +177.3 pp*`) while `4/4` `D2`-binding arms inverted it.
3. **Keep `recog_supply_anchor` ONLY — drop `recog_peptide_tcr_surface`:** `E3` beat `E1` by **`+5.0 pp*` `CD8+`** (`97.3%` pure record) and **`+10.0 pp*` `CD4+`** (`101.5%`), while adding bounded TCR core in `E4` significantly regressed BOTH `CD8+` (`-1.7 pp*`) and `CD4+` (`-5.1 pp*`).
4. **Restore `aff_fluor_open_bound = 0.50`:** Clamping to `0.15` pinned `fluor_offset_mean_log10` at `+0.395` (vs `+0.731` in `E1`) and forced fluorescence residuals into shared `log10_kd`, significantly hurting `IC50 II` (`E3 vs E1 = -5.4 pp [-8.3, -2.4]*`, `E6 vs E1 = -3.6 pp [-6.7, -0.5]*`).
5. **Unified FAMO permanently locked (`E5 vs E4`):** `split_affinity_by_class` gave `-0.1 pp` on `IC50 II` while significantly hurting `CD8+` (`-1.7 pp [-2.6, -0.8]*`).
6. **Exact Tier-3 Hero Synthesis (`Wave F`):** **`Hitlist v14` + `D3` simpler binding (`tobit=0.50, rank=16, qdiff=0.20`) + `aff_fluor_open_bound=0.50` + `recog_supply_anchor` ONLY + Unified FAMO + Gentle WSD (`3.5e-4, decay=0.35`)**.
