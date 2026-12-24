# Wave C: Clean Pure-Track Presto V9 Synthesis + Streamlined Variant (`C1`–`C5`, 3,000 Steps, Modal `H100!`)

- **Experiment ID:** `2026-12-24_0815_antigravity_v9-wave-c-clean-pure-synthesis`
- **Tracking Issue:** [#223](https://github.com/pirl-unc/presto/issues/223)
- **Plan Spec:** [2026-12-24_v9-broad-cleanup-and-fix-waves.md](../agents/claude/plans/2026-12-24_v9-broad-cleanup-and-fix-waves.md)
- **Agent / Model:** Antigravity
- **Status:** Completed (`5/5` arms reached Step `3,000`, `0` active Modal apps, per-example `.npz` dumps, paired bootstrap 95% CIs, and PDB+VAL register accuracy closed out)
- **Commit:** `d68291e3` (clean code commit `ccdb073e` on `feat/v9-generalizing-v13`)
- **Hardware Contract:** Requested `PRESTO_MODAL_GPU=H100!`; observed `NVIDIA H100 80GB HBM3 (79.19 GB)`, PyTorch 2.9.1 CUDA 12.8, `mhcseqs==2.63.0`, peak VRAM `24–31 GB`, median `4.30–6.25 s/step`
- **Dataset & Embargo:** Hitlist `v13` (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), canonical `TEST` strictly sealed (**`test_accessed = False`**, intentionally withheld during model/recipe selection), **100% pure wet-lab** (zero external teachers, zero inference sidecars, zero `run_id` tables).

---

## Pinned External SoTA Reference Models (All Metrics Reported Strictly as `% SoTA`)

Every metric below is expressed as `% SoTA` against a directly re-verified external benchmark on the exact held-out validation splits ([verified_external_sota_xsp_hlii_2026-12-24.json](../reports/verified_external_sota_xsp_hlii_2026-12-24.json), `training/sota_scoreboard.py`):

| Metric | Pinned External SoTA Model | Reference Score |
|---|---|---:|
| MHC-I `1:99` Presentation (PPV) | `BigMHC_EL` *(alt: `NetMHCpan 4.2 EL = 0.5162`)* | `0.5550` |
| MHC-I `1:999` Presentation (PPV) | `MHCflurry 2.x Pres` | `0.2321` |
| MHC-II `1:99` Presentation (PPV) | `NetMHCIIpan 4.3 EL` | `0.4333` |
| MHC-II `1:999` Presentation (PPV) | `NetMHCIIpan 4.3 EL` | `0.2417` |
| MHC-I Exact `IC50` (Spearman) | `NetMHCpan 4.2 BA` *(alt: `MHCflurry 2.5 BA = 0.7794`)* | `0.7584` |
| MHC-II Exact `IC50` (Spearman) | `NetMHCIIpan 4.3 BA` | `0.7779` |
| MHC-I Half-Life (within-detector ρ, `n=74`) | `NetMHCstabpan 1.0` | `0.2903` |
| MHC-II Half-Life (fluorescence ρ, `n=28`) | `NetMHCIIpan 4.3 BA` | `0.5413` |
| `CD8+` Immunogenicity (4-family Macro AUROC) | `BigMHC_IM` | `0.6735` |
| `CD4+` Immunogenicity (3-family Macro AUROC) | `NetMHCIIpan 4.3 EL` *(pres. proxy)* | `0.6454` |
| Cattle MHC-I (`BoLA-6*013:01`, zero-flank AUROC) | `NetMHCpan 4.2 EL` | `0.9455` |
| Zero-Shot Chicken MHC-II (`BLB*02:01`, zero-flank AUROC) | `NetMHCIIpan 4.3 BA` *(EL = `0.5591`)* | `0.6029` |
| Pig 15-Allele MHC-I (`SLA`, zero-flank AUROC) | `NetMHCpan 4.2 EL` | `0.8922` |
| Retention Time (unseen study Spearman) | `AlphaPeptDeep 1.5.1` | `0.9211` |
| Ion Mobility (within-run Spearman) | `AlphaPeptDeep 1.5.1` | `0.9529` |

---

## Final Step `3,000` Results (All Metrics in `% SoTA`, Pure Wet-Lab)

| Arm (`3k`, `H100!`) | Params | `s/st` | **Mean6** *(Med3)* | **1:99 I / II** *(zf I / II)* | **1:999 I / II** | **IC50 I / II** *(Med3 II)* | **Half-Life I / II** | **CD8+ / CD4+** | **Cattle / Chicken / Pig zf** | **RT / IM** | **PDB (`orig/+5N/+5C`)** | **VAL Reg (`±1`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`C1`** (`clean_anchor`) | `12.31M` | `6.25` | **`93.3%`** *(`92.0%`)* | `92.3% / `**`94.2%`** *(`88.2 / 90.4%`)* | **`111.5% / 100.0%`** | `98.2% / `**`71.1%`** *(`71.1%`)* | `120.0% / -24.1%` | `83.8% / `**`102.7%`** | `90.0% / 110.4% / 93.2%` | `100.4% / `**`101.1%`** | `99.3/96.7/99.3%` | `90.2%` (`93.4%`) |
| **`C2`** (`+open_bilinear + split_cls2`) | `12.32M` | `4.75` | `89.1%` *(`86.4%`)* | `88.3% / 73.1%` *(`88.0 / 71.2%`)* | `100.7% / 79.3%` | `97.4% / 71.0%` *(**`71.8%`**)* | **`124.4%`** `/ -74.1%` | `80.5% / 96.3%` | `89.0% / `**`112.8%`** `/ 93.8%` | `100.0% / `**`101.1%`** | `99.3/95.4/98.7%` | `85.7%` (`92.6%`) |
| **`C3`** (`+gentle_lr_tcell`) | `12.32M` | `5.16` | `86.6%` *(`86.6%`)* | `89.2% / 71.2%` *(`91.3 / 73.1%`)* | `100.7% / 51.7%` | **`100.7%`** `/ 69.7%` *(`70.9%`)* | `105.5% / -61.6%` | `83.6% / 98.7%` | `89.4% / 112.0% / `**`94.3%`** | `100.4% / 100.9%` | **`99.3/97.4/99.3%`** | `89.8%` (**`94.3%`**) |
| **`C4`** (`+enzyme_contrast=0.15`) | `12.32M` | `6.24` | `88.2%` *(`88.2%`)* | **`94.5%`** `/ 69.2%` *(`89.3 / 57.7%`)* | `84.8% / 55.2%` | `99.2% / 70.9%` *(`70.9%`)* | `109.8% / -76.4%` | **`85.6%`** `/ 99.2%` | **`93.5%`** `/ 106.6% / 92.8%` | **`101.1%`** `/ 101.0%` | `99.3/96.7/99.3%` | **`90.6%`** (`93.9%`) |
| **`C5`** (`streamlined 100-slot`) | **`11.13M`** | **`4.30`** | `84.6%` *(`84.6%`)* | `87.5% / 75.0%` *(`85.7 / 76.9%`)* | `95.8% / 75.8%` | `93.8% / 70.4%` *(`70.4%`)* | `95.7% / -22.4%` | `85.4% / 93.2%` | `87.6% / 111.5% / 74.9%` | `101.0% / 101.0%` | `99.3/96.0/98.7%` | `86.1%` (`93.4%`) |

*(Note: Last-3-eval rolling medians `2k/2.5k/3k` are archived in [wave_c_summary_sota.json](wave_c_summary_sota.json); per-example `.npz` archives in `results/*/val_predictions.npz`; paired bootstrap 95% CIs in [wave_c_paired_bootstraps.json](wave_c_paired_bootstraps.json); PDB+VAL register accuracy in [wave_c_register_accuracy.json](wave_c_register_accuracy.json).)*

---

## Paired Bootstrap 95% CIs (All Deltas in `% SoTA` Percentage Points, `*` = `p < 0.05`)

- **`C1` vs `C2`:** `1:99 II = +21.2 pp [+7.7, +34.7]*`, `CD8+ = +3.3 pp [+0.7, +6.0]*`, `CD4+ = +6.4 pp [+2.6, +10.3]*`, `IC50 I = +0.9 pp`, `IC50 II = +0.1 pp`
- **`C1` vs `C3`:** `1:99 II = +23.1 pp [+9.6, +38.5]*`, `CD4+ = +4.1 pp [-0.0, +8.1]`, `IC50 I = -2.4 pp [-8.5, +3.4]`
- **`C1` vs `C4`:** `1:99 II = +25.0 pp [+13.5, +40.4]*`
- **`C1` vs `C5`:** `1:99 II = +19.2 pp [+3.8, +34.6]*`, `CD4+ = +9.6 pp [+5.1, +13.9]*`, `IC50 I = +4.5 pp [-2.2, +11.6]`
- **`C4` vs `C3` (`enzyme_contrast=0.15` 1-factor):** **`CD8+ = +2.0 pp [+0.4, +3.6]*`**, `1:99 I = +5.3 pp [-3.1, +10.3]`, `IC50 II = +1.2 pp`
- **`C5` vs `C3` (`streamlined` 1-factor):** `IC50 I = -6.9 pp [-11.5, -2.2]*`, `CD4+ = -5.5 pp [-10.0, -1.2]*`, `1:99 II = +3.8 pp`, `CD8+ = +1.8 pp`

---

## Key Forensics, Root Causes & Wave D Champions

1. **Wave A & Wave B fixes 100% verified:** `C1`–`C4` all pass `flank_missingness_no_shortcut` (`flank_delta = 0.0008..0.0395`), zero-flank `Part B 1:99` closely matches flanked `1:99` (`C1`: `88.2/90.4%` vs `92.3/94.2%`), and groove stiffness stays bounded (`A02 κ_n = 13.0–21.3`, `DR1 γ_long = 27.1–49.5`).
2. **Clean anchor `C1` is the runaway Wave C overall winner (`93.3% Mean6`, `100.0% 1:999 II`, `111.5% 1:999 I`, `102.7% CD4+`, `90.2%` VAL reg):** Bundling `BINDING_SYNTH_ARGS` (`--split-affinity-by-class` + `--quant-allele-diff-weight 0.25` + `--tobit-beta-nll 0.85` + `--openness-gated-direct-bilinear`) in `C2`–`C5` cost `-19 to -25 pp` on `1:99 II` (`p < 0.05`) and `-21 to -48 pp` on `1:999 II` by doubling FAMO's affinity budget at the expense of Class II elution.
3. **Root cause of Stability vs `IC50` trade-off & negative `Half-Life (II)`:** `half_life` reads ONLY `z_bind` with zero coupling to `log10_kd` or `occupancy_weighted_pocket_energy` (which carries `80–100%` of binding signal!). Across all 5 checkpoints, `-log10_kd` / `-pocket_energy` beats `half_life` on `Half-Life (I)` (`0.5*hl + 0.5*(-kd)` hits `139.1%` in `C2`, `131.0%` in `C3`, `130.5%` in `C1`) and flips `Half-Life (II)` from `-22%..-76%` to **`90.7%–104.4%` of `NetMHCIIpan 4.3 BA`**!
4. **Root cause of `CD8+` lag (`80.5–85.6%`) vs `CD4+` (`93.2–102.7%`):** (a) Harder denominator (`BigMHC_IM` vs `NetMHCIIpan 4.3 EL`), (b) Stage 5 Recognition is blind to `log10_kd`/`pres_logit` (each checkpoint's own `-log10_kd` ALREADY scores `91.0%–92.6%` on `CD8+`!), and (c) routing exogenous vs endogenous rows through two mismatched latent spaces (`z_rc` vs `effector_interact(z_rc, z_pres)`) creates a `+1.2 to +2.5` logit cliff between `delivery=peptide` and `delivery=unknown` that Simpson's-paradox collapses `CD8+ cytotoxicity` across all 5 arms (`C4`: `0.635 / 0.694 → 0.467`; `C1`: `0.618 / 0.706 → 0.528`).
5. **`C5_streamlined` root cause:** `groove_surface_encoder.` matched `q0_prefixes=("groove_",)` and received `1.5×` Muon LR instead of `1.0×` `"core"`, collapsing `HLA-A*02:01 κ_n` to `0.0012` and driving the `-6.9 pp IC50 I` and Pig gap despite `-9.6%` params and `31%` faster speed (`4.30 s/step`).
6. **Five Wave C Champions Promoted to 4,000-Step Wave D (`D1`–`D5`):**
   - **Top Mean % SoTA (6):** `C1` (`93.3%`) → `D1` (`+ --enzyme-contrast-weight 0.15`)
   - **Top `IC50 I`:** `C3` (`100.7%`) → `D2` (`drop --split-affinity-by-class`)
   - **Top `IC50 II`:** `C1` (`71.1%` Final / `72.4%` pure `Kd`) → `D3` (`+ --quant-allele-diff-weight 0.20 + --aff-fluor-open-bound 0.15`)
   - **Top MHC-I Stability:** `C2` (`124.4%`) → `D4` (`+ --thermodynamic-half-life-anchor`)
   - **Top `CD8+` Immunogenicity:** `C4` (`85.6%`) → `D5` (`+ --recog-supply-anchor --recog-peptide-tcr-surface`)

## Reproducibility & Artifacts

- Launch script: `bash experiments/2026-12-24_0815_antigravity_v9-wave-c-clean-pure-synthesis/reproduce/launch.sh`
- Frozen source & App IDs: `reproduce/launch.json`, `reproduce/source/run_modal_v9_wave_c.py`
- Per-arm trajectories, summaries & `.npz` prediction dumps: `results/C{1..5}_*/{val_trajectory.jsonl,telemetry.jsonl,summary.json,val_predictions.npz}`
- Aggregated tables & bootstraps: `wave_c_summary_sota.json`, `wave_c_register_accuracy.json`, `wave_c_paired_bootstraps.json`
