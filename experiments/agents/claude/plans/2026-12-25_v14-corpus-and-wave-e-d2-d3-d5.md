# 2026-12-25 Plan Spec — `v14` Unified Corpus + Wave E (`D2`/`D3`/`D5` Trait Decomposition & Synthesis)

- **Tracking Issue:** [pirl-unc/presto#223](https://github.com/pirl-unc/presto/issues/223)
- **Date:** 2026-12-25
- **Target Hardware:** Modal `H100!` (`PRESTO_MODAL_GPU=H100!`, `NVIDIA H100 80GB HBM3`)
- **Tier:** Tier-2 `Detailed` (`6 × 3,000` steps, `~3.5–4h`, `~$17–$19/arm`, `~$108` total, full `1:999` + per-example `.npz` + paired bootstrap 95% CIs)
- **Embargo & Purity Contract:** 100% pure wet-lab (zero external teachers, zero inference sidecars, zero `run_id` tables); canonical `v41` VAL + sealed `TEST` (`test_accessed = False`) preserved 100% intact, PLUS an additive peptide/cluster-disjoint **Expanded Stability Validation Panel** strictly excluded from all `v14` training shards.

---

## 1. Motivation & Forensic Ground Truth

### 1.1 Wave D (`D1`–`D5`, 4,000 steps) Verdict
- **Dropped:**
  - `D1` (`C1 + enzyme_contrast=0.15` at `lr=4.5e-4`): dead last (`#5`) on 9/18 axes (`83.6%` Mean6, `88.2%` All-14, collapsed `DPB1*11:01` `1:99 II -38.5 pp*`); `enzyme_contrast=0.15` works far better at gentle `lr=3.5e-4` (`D5`: `Tryp=+1.56, GluC=+1.11`).
  - `D4` (`C2 + thermo_half_life_anchor`): `#4` standalone (`88.5%` Mean6, `91.0%` All-14, `#5` on Class I elution/IC50 & `CD4+`) because of `C2`'s split-FAMO + `lr=4.5e-4` base.
- **Retained Pareto Frontier Champions (`D2`, `D3`, `D5`):**
  - **`D2`** (Unified FAMO + gentle WSD `3.5e-4, decay=0.35`, `BINDING_SYNTH_NO_SPLIT`): `#1` Mean6 (`91.8%` Final / `93.1%` Med3), `#1` All-14 (`94.6%`), `#1` Half-Life I (`129.7%` / `135.5%` Med3), `0` last-place finishes.
  - **`D3`** (`C1` simpler binding `tobit=0.50, rank=16, no open-gate, no strat` + `qdiff=0.20, fluor_b=0.15`): `#1` mean rank across 18 axes (`2.28`), `#1` `1:999 I` (`113.3%`), `#1` VAL register agreement (`95.5% ±1` / `90.2%` exact), `#1` cross-allele Δ binding (`0.5023`), `102.2%` `IC50 I`, `0` last-place finishes.
  - **`D5`** (Gentle WSD + `BINDING_SYNTH_FULL` + `enzyme_contrast=0.15` + `recog_supply_anchor` + `recog_peptide_tcr_surface`): `#1` `CD8+` (`90.9%` / `92.0%` Med3, `+5.3 pp [+2.3, +8.4]*` vs `C4`, `+5.8 pp [+2.9, +9.0]*` vs `D2`, cytotoxicity cliff shrunk `34×` `+1.62 → -0.05`), `#1` `IC50 I` (`103.1%`), `#1` `IC50 II` (`73.7%`; `74.5%` pure `Kd`), `#1` `1:999 II` (`86.2%`), `#2` All-14 (`94.0%`).
  - **One forensic catch on `D5`:** unregularized `recog_pep_proj` grew to norm `15.46` and overfit `pmhc_multimer`'s 84%-positive training skew (`69.9%` vs `91.0%` presentation).

### 1.2 Why Upgrading `v13 → v14` Right Now Is High-Leverage
1. **Hitlist `2.204.0` (`#1708` / PR `#1715`)**: Adds **`+71,164` novel quantitative MHC Class II binding rows** from `NetMHCIIpan-4.3` BA (`80` alleles: HLA-DR/DQ/DP + H-2; `+5,827` `>=50,000 nM` right-censored non-binders, `+581` `<=1.0 nM` left-censored tight binders, `+64,756` interior — more than DOUBLING quantitative Class II BA from `63k → ~134k`!).
2. **Hitlist `2.205.0` (`#1718` + `#1709` + `#1242` + `#1243` / PR `#1719`)**:
   - **Root-cause cure for negative Class II Half-Life (`#1718`)**: `148 / 178` (`83.1%`) of `v13`'s Class II `half_life` training rows (and `11 / 28 = 39.3%` of `v41` Class II `half_life` VAL!) were `PMID 22394599` ProImmune REVEAL association **on-rate** half-times (`t1/2_on`, inverted sign: tight binders `322 min` vs non-binders `15,000 min`!). Hard-excluding `target_review_status == "non_pmhc_stability_target_excluded"` restores 100% true dissociation sign!
   - Adds **`+87` paired `+1.0 uM HLA-DM` (`pH 5.5, 37 °C`) Class II `half_life` rows** (`PMID 22966084`) with disambiguated intrinsic (`-HLA-DM`) vs `+HLA-DM` arms + `assay_ph` (`230/313`) / `assay_temperature_c` (`233/313`) covariates + `#1243` unit-QC flags.
   - Adds **`+2,720` Jappe 2020 `Tm` (`HLA-A*02:01`, `B*07:02`, `C*04:01`) + `+96` paired `37 °C` `t1/2` rows** + `PMC3471970` `I-Ad pH 7.4` `t1/2` + `PMC10552778` `HLA-E` `nanoDSF Tm`.
3. **Already-committed Presto builder recoveries (`f2f62907` + `e767cdbd`, never yet in `v13`):**
   - `+773,011` recovered continuous yeast / `±HLA-DM` Class I & II binding rows (`844,816` total, fixed cross-arm z-score grouping),
   - `+511` recovered Peters 2003 continuous `tap_ic50` rows + `727` `tap_transport` + 9 distinct MEROPS endolysosomal proteases + 100% grounded species/APC/`AssayMethod` tagging,
   - `+52,802` recovered Wave 11 DIA/DDA & `motz_2022_pig_sla_class1` (`8/8` Pig SLA alleles) rows,
   - Strict cell-free `z_ctx == 0.0` purity (eliminating CRISPR KO contamination).
4. **Expanded Peptide-Disjoint Stability Validation Panel (`expanded_stability_val.parquet`):**
   - Canonical `v41` `Half-Life (I)` has only `n=74` rows (`±50 pp` paired bootstrap CIs!), and `Half-Life (II)` has `n=28` (`17` clean dissociation + `11` inverted-sign `PMID 22394599`).
   - In `v14`, we keep canonical `v41` VAL 100% intact, add `half_life_class_ii_clean17` telemetry (excluding the 11 inverted-sign rows), AND carve an **expanded peptide-disjoint stability validation panel** (`~1,200` clean Class I `half_life` + `~400` Jappe 2020 `Tm`, strictly embargoed from all `v14` training shards!) evaluated right inside `evaluate_v6_suites`!

---

## 2. Exact Code Changes (Minimal, Surgical, 100% Backward Compatible)

1. **`data/corpus_builder.py` & `data/build_v12_unified_corpus.py`**:
   - Add `_enrich_binding_df_v14(df)` (opt-in via `--enrich-v14-binding` on `build_v12_unified_corpus.py`) applying `hitlist>=2.205.0`'s pure in-memory enrichment (`netmhciipan43_ba`, `jappe_2020_thermostability`, `pmc_open_stability_tables`, `expand_stability_comparator_arms`, `refresh_binding_targets`, `refresh_binding_units`, and study-scope `stability_context` `pH`/`temperature`/`catalyst_context`) without mutating `~/.hitlist/`.
   - Hard-skip `target_review_status == "non_pmhc_stability_target_excluded"` or `measured_complex_target in ("pmhc_association_on_rate_half_time", "tcr_pmhc_avidity_pentamer_staining")` (permanently excising `PMID 22394599` & `PMID 22737070`!).
   - Tag `netmhciipan43_ba` rows cleanly (`sub_cohort = "netmhciipan43_ba_mixed_affinity"`, skip overlapping rows if `iedb_overlap_status` indicates overlap, preserve `benchmark_partition` & `censoring_evidence_status`).
   - Tag `jappe_2020_thermostability` (`sub_cohort = "jappe_2020_tm"` / `"jappe_2020_half_life"`) and propagate `catalyst_context` (`hla_dm` → `Context.components["HLA-DM"]="present"` + `class2_dm_editing="present"`; intrinsic Class II `none` → `"lost"`/`"absent"`), `assay_temperature_c`, `assay_ph`, and `unit_review_status` (`#1243`).
   - Add optional `--extra-embargo-peptides` (txt/gz file of extra held-out peptides) merged cleanly into `protected` + filtered out of reused MS shards so the expanded stability validation panel has **0.0% leakage** across EVERY `v14` shard!
2. **`training/train_v6.py`**:
   - Extend `is_unit_suspect_stability_row` to cover `endpoint in ("half_life", "koff")` and any `unit_review_status` / `unit_qc_flag` starting with `"unit_suspect_"` (catching all `#1142` AND `#1243` unit conflicts).
3. **`models/presto_v8.py`, `training/train_v8.py`, `scripts/runplz_presto_v6.py`**:
   - Add `recog_pep_surface_bound: float = 0.0` (CLI `--recog-pep-surface-bound`): when `> 0`, bounds `_encode_recog_peptide_tcr_surface` output via `bound * torch.tanh(out / bound)` AND adds `recog_pep_proj` + `recog_pep_aa_emb` into `tcell_mod_l2` regularization (preventing norm-`15.46` `pmhc_multimer` overfitting while keeping `0.0` default 100% backward-compatible with Wave D checkpoints).
   - Add `half_life_class_ii_clean17` (excluding `study_id == "22394599"`) and optional `expanded_stability_val.parquet` (`exp_hl_i_rho`, `exp_tm_i_rho`, per-allele Jappe `Tm` Spearman) into `evaluate_v6_suites`.

---

## 3. Wave E Experimental Matrix (`E1`–`E6`, `3,000` Steps Each on Modal `H100!`, `v14` Unified Corpus)

All 6 arms share the frozen gentle WSD schedule (`lr=3.5e-4, wsd_decay_frac=0.35, tcell_mod_l2=0.03`), `M_5.3M` (`12.0–12.3M` params), `binding_groove` (87) + 13 TCR/KIR rim, `occupancy_weighted_pocket_energy`, `nested_consistency + crystal_registers`, `muon_adamw`, `seed=42`, `v14` unified corpus (`2026-12-25_presto-v14-unified`):

| Arm | Run Name | Binding Recipe | FAMO Affinity | Recognition & Enzyme Traits | Isolated Causal Contrast |
|---|---|---|---|---|---|
| **`E1`** | `E1_v14_d2_anchor_3k_s42` | `D2` (`BINDING_SYNTH_NO_SPLIT`, `fluor_b=0.50`) | Unified | Baseline recog (`enzyme=0.0`) | **`E1 (v14) vs D2 (v13)`**: pure `v14` dataset gain! |
| **`E2`** | `E2_v14_d3_binding_3k_s42` | **`D3` simpler binding** (`tobit=0.50, rank=16, no open-gate/strat, qdiff=0.20, fluor_b=0.15`) | Unified | Baseline recog (`enzyme=0.0`) | **`E2 vs E1`**: `D3` simpler binding vs `D2` heavy binding at matched gentle WSD! |
| **`E3`** | `E3_v14_d2_supply_only_3k_s42` | `D2` + **`fluor_b=0.15`** | Unified | **`+ recog_supply_anchor` ONLY** (no TCR core, `enzyme=0.0`) | **`E3 vs E1`**: isolates `D5` supply anchor + `D3` tight fluor bound cleanly! |
| **`E4`** | `E4_v14_d2_d5_fixed_synth_3k_s42` | `D2` + **`fluor_b=0.15`** | Unified | **`+ recog_supply_anchor + bounded TCR core (0.5) + enzyme=0.15`** | **`E4 vs E3`**: isolates bounded TCR core + enzyme contrast on top of `E3` (`D2+D3f+D5` synthesis)! |
| **`E5`** | `E5_v14_d5_split_famo_3k_s42` | `D2` + **`fluor_b=0.15`** | **Split (`--split-affinity-by-class`)** | `+ recog_supply_anchor + bounded TCR core (0.5) + enzyme=0.15` | **`E5 vs E4`**: tests `D5` split-class FAMO vs `D2` unified FAMO on doubled Class II BA `v14`! |
| **`E6`** | `E6_v14_d3_d5_synth_3k_s42` | **`D3` simpler binding** (`tobit=0.50, rank=16, qdiff=0.20, fluor_b=0.15`) | Unified | **`+ recog_supply_anchor + bounded TCR core (0.5) + enzyme=0.15`** | **`E6 vs E4` & `E6 vs E2`**: completes exact 2×2 `{D2, D3 binding} × {base, D5 fixed recog}`! |

## 4. Verification Criteria
- Unit tests (`tests/test_v14_corpus_and_recog_bound.py`), `ruff format --check`, `ruff check`, and `ty check --error-on-warning` 100% green before building `v14` or launching Modal.
- Zero `PMID 22394599` rows in `v14` training shards; `0` overlap between `expanded_stability_val.parquet` and any `v14` training shard; canonical `TEST` untouched (`test_accessed = False`).
- All 6 Wave E Modal `H100!` apps verified running live past Step 1 with zero OOMs, full `v14` shard counts logged, and hourly monitor cron scheduled.
