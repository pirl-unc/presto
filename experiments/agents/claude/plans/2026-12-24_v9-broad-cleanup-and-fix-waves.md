# Presto V9 Broad Cleanup & Fix Waves Plan (2026-12-24)

**Status:** Upfront spec & tracking issue roadmap (branch `feat/v9-generalizing-v13`, base commit `d42e2a46`).
**Dataset & Hardware Contract:** Hitlist `v13` (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), `mhcseqs==2.63.0`, canonical `TEST` strictly sealed (`test_accessed = False`), 100% pure wet-lab priority (zero external teachers, zero inference sidecars, zero `run_id` lookup tables), Modal `H100!` (`PRESTO_MODAL_GPU=H100!`).

---

## 1. Verified Weaknesses Uncovered by Forensics & Deep Architectural Audit

Every wave below targets a concrete, quantitatively verified failure mode from Waves 1–11 (`P1`–`P4` and `T1`–`T4` forensics + deep architecture & generalization audit):

| # | Weakness | Root Cause (Exact Code Location) | Verified Quantitative Impact | Fix Wave |
|---|---|---|---|---|
| **W1** | **Training & Eval Flank-Missingness Shortcut Leak** (related to `#179`, `#216`) | `OnTheFlyElutionDecoySampler._make_decoy_obs` (`training/on_the_fly_decoys.py:530-536`) always fills `source_n`/`source_c` from FASTA on 100% of proteome decoys even when parent MS positive has `source_n=None`/`source_c=None` (and fails to clear `candidate_junctions`). `flank_conv` (`models/presto_v8.py:4717-4770`) pads missing flanks with token `20` right at the cleavage boundary, teaching processing `z_proc` *"pad token 20 = positive!"*. Meanwhile `wave9b_cross_species_val_v2.parquet` has `0.0%` flanks on Chicken `BLB*02:01` positives vs `99.8%` on decoys (`63.0%/59.3%` Cattle vs `100%`; `91.9%/85.6%` Pig vs `99.7%`; `Part B` `91–94%` vs `99.8%`). | Inflated zero-shot Chicken Class II from true zero-flank `0.598–0.678` (`0.085–0.175` PPV) to fake `0.927–0.985` (`0.58–0.75` PPV); inflated Cattle/Pig and corrupted processing `z_proc` on every flankless positive in `Part B` & training! | **Wave A** |
| **W2** | **Retired `frozen_steric_free_energy` (`boltzmann_detached_geom`) Steric-Wall Runaway & `log10 Kd` Corruption** | Detaching `e_geom` inside `-(1/sg(β)) logsumexp(-sg(β)*(e_pocket - 0.25*sg(e_geom)))` (`models/presto_v8.py:1939-1946`) removed energy feedback bounding groove closure/stiffness (`kappa_n` exploded `9.9 -> 278–460` or collapsed `-> 0.0`, `gamma_long` exploded `20 -> 113–229`) and injected unregulated `-0.25*sg(e_geom) - (1/β)H(w)` offsets into `log10 Kd`. | Doubled `loss_affinity` (`2.04` vs `1.05`), spiked binding grad norms to `11.8–361.3`, dropped `Half-Life (I)` `-64 pp` at Step 500 (`47.7%` vs `112.1%` in `P1`), and dragged `T1`–`T3` `-10 to -20 pp` overall. | **Wave B** |
| **W3** | **Class II `Half-Life (II, n=28)` Inversion from `topology_gated_stab_offset` & Zero-Shot Avian Dip from `topology_split_presentation`** | Separate open-groove fluorescence stability offset (`models/presto_v8.py:4506, 6731`) overfit the tiny Class II fluorescence stability subset (`T4`: `-0.351` vs `T3`: `+0.415` peak / `P3`: `+0.308`), and zeroing open-groove wild-type loading residual (`topology_split_presentation`) dipped zero-shot avian & `1:99 II` when bundled. | Flipped `Half-Life (II)` sign (`+0.415 -> -0.351`) in `T4`. | **Wave B / C** |
| **W4** | **Cryptic Internal Naming & Config Sprawl (`boltzmann_*`, `q0_*`/`q5_*`, `c_delta_wt`, `hl74`, `m6`)** | Legacy boolean flags (`coupled_boltzmann_kd` + `boltzmann_em_energy` + `boltzmann_detached_geom` = 8 combinations, several invalid/buggy!) and obscure stage jargon (`Q0`/`Q1`/`Q3`/`Q4`/`Q5`, `c_delta_wt`, `HL74`, `M6`) remain across configs, CLI args, telemetry, and reports. | Error-prone experiments (e.g., accidentally enabling buggy detached steric mode), unreadable logs/configs, and extra maintenance friction. | **Wave B** |
| **W5** | **Long-Horizon `3,000`-Step High-LR WSD Drift (`lr=4.5e-4`, 75% flat plateau)** | Holding peak `lr=4.5e-4` flat for `2,250` steps caused `T1`–`T3` to peak at Step `1,500–2,000` on `1:99 II`, `IC50 II`, and `CD8+` (`CD8+` drifted from `92.9%` in `T1` down to `79.6–87.9%` in `T3`/`T4`), then degrade over Steps `2,250–3,000`. | Cost `5–12 pp` at final Step 3,000 vs mid-run peaks. | **Wave C** |
| **W6** | **Remaining Pure-Track Performance Gaps vs `100%` SoTA (`IC50 II`, `1:99 II`, `1:999 II`, `CD8+`, Enzyme Specificity)** | `T3` + `T4` already proved massive pure binding gains (`T4 − T3` `IC50 II +0.1502`, `p<0.0001`; `IC50 II` peaked `76.2%` / `0.821` RMSE; `Δρ = 0.4968` beating distilled `R4`!; autonomous `P1/P4/P9` discovery), but those gains have NEVER been tested cleanly WITHOUT `frozen_steric_free_energy` and WITHOUT flank-missingness shortcutting! Additionally, `enzyme_contrast_weight` has been `0.0` (leaving trypsin/Glu-C specificity probes inverted) and `CD8+` cytokine/multimer still lags `B1`. | Pure track needs clean synthesis without the `-10 to -20 pp` detached-steric tax and without flank shortcuts stealing gradient from peptide–MHC binding & processing. | **Wave C & D** |
| **W7** | **Architecture Maintainability & Dead Legacy Branches (`models/presto_v8.py` is 8,010 lines)** | 6+ retired `q0_arch` branches (`pocket_extractor`, `direct_xattn`, `pair_contact`, `poly_grid`, `poly_grid_equiv`, `joint_transformer`) and unused `use_lean_aligned_encoder` remain inline inside an 8,010-line monolith. | Slows audits, bloats cognitive load, and obscures the clean V9 causal DAG (`SequenceEncoder` + `binding_groove` 87aa + `sliding_softpocket` + 13-slot `tcr_kir_rim` + dedicated MS encoder). | **Wave B (deprecate) & Wave D (modularize)** |

---

## 2. Ordered Wave Roadmap

### Wave A — Zero-Leakage Data, Flank-Missingness & Evaluation Integrity (Code + Unit Tests)
1. **Fix `OnTheFlyElutionDecoySampler` (`training/on_the_fly_decoys.py`):**
   - **Mirror parent flank missingness** (`mirror_parent_flank_missingness: bool = True`):
     - When parent N-flank is unknown (`not p_ctx.source_n and not bool(p_ctx.n_terminus)`), set decoy `source_n = None`, `n_terminus = False`.
     - When parent C-flank is unknown (`not p_ctx.source_c and not bool(p_ctx.c_terminus)`), set decoy `source_c = None`, `c_terminus = False`.
     - Preserve genuine annotated protein termini (`p_ctx.n_terminus == True` with `source_n == ""`, per `#179`) — those are biological termini, NOT missing mappings.
   - **Clear parent `candidate_junctions`** on every decoy (`ctx_d["candidate_junctions"] = ()`) so multi-mapping parent flanks can never bleed onto proteome decoys!
   - **Matched symmetric flank dropout** (`matched_flank_dropout_p: float = 0.25`, configurable):
     - Add `apply_matched_flank_dropout(rows, rng)` (also called seamlessly inside `augment_batch` on shallow clones of positive rows, NEVER mutating the in-memory corpus!) so with probability `p`, BOTH the positive row AND every uniform, same-protein, and hard-mined decoy derived from it drop flanks identically (`(source_n, n_terminus)` and/or `(source_c, c_terminus)`).
     - Pass the matched-dropout parent rows from `augment_batch` (`batch[:len(raw_batch)]`) directly into `sample_hard_candidates` in `scripts/runplz_presto_v6.py` so hard-mined decoys match their parent's exact flank mask!
2. **Fix Cross-Species & Part B Evaluation + Add Gate 4 Flank-Shortcut Canary (`training/v6_release_gates.py`, `scripts/runplz_presto_v6.py`):**
   - In `evaluate_cross_species_suite`:
     - Measure exact `pos_n_flank_rate`, `pos_c_flank_rate`, `neg_n_flank_rate`, `neg_c_flank_rate`, and `flank_rate_gap` per cohort.
     - Always run a **matched zero-flank** pass (`source_n=None, source_c=None, n_terminus=False, c_terminus=False, candidate_junctions=()` on BOTH positives and decoys) alongside the raw pass.
     - Whenever `flank_rate_gap > 0.02`, report **matched zero-flank** as the canonical `auroc_pres`, `auprc_pres`, `ppv_pres`, `auroc_ms`, `ppv_ms` (setting `flank_eval_mode = "matched_zero_flank"`), while still logging `auroc_pres_raw_flank`, `ppv_pres_raw_flank`, and `flank_shortcut_delta = raw - zero_flank` transparently!
   - In `run_v6_mechanistic_audit` (Gate 4):
     - Add `flank_missingness_shortcut` canary measuring `mean(pres_no_flank - pres_with_flank)` for Class I and Class II canonical binders (`|shift|` should stay near `0.0` on leak-free models, flagging any positive spike immediately!).
   - In `evaluate_v6_suites` (`Part B` `1:99` Class I & II):
     - Log `ppv_1to99_I_pres_zero_flank` and `ppv_1to99_II_pres_zero_flank` alongside raw `Part B` `1:99` PPV so any residual flank-missingness gap on `Part B`'s `6–10%` flankless positives is immediately visible at every eval step!
3. **Unit Tests (`tests/test_wave_a_flank_leakage_hygiene.py`):**
   - Verify parent missingness mirroring (missing N, missing C, missing both, genuine N/C terminus preservation, `candidate_junctions` cleared on decoys).
   - Verify matched symmetric flank dropout keeps exact `0.0` flank-rate gap across uniform, same-protein, and hard-mined decoys without mutating original positive objects.
   - Verify `evaluate_cross_species_suite` detects asymmetric flank rates, headlines `matched_zero_flank`, and reports exact `flank_shortcut_delta`.
   - Verify Gate 4 `flank_missingness_shortcut` canary runs cleanly on `PrestoV8`.

### Wave B — Binding Register Free-Energy Cleanup & Plain-English Config/API Hygiene (Code + Unit Tests)
1. **Replace cryptic Boltzmann boolean flags with explicit `register_free_energy_mode` (`models/presto_v8.py`, `scripts/runplz_presto_v6.py`):**
   - Introduce `VALID_REGISTER_FREE_ENERGY_MODES = ("none", "occupancy_weighted_pocket_energy", "full_register_free_energy", "frozen_steric_free_energy")`.
   - Default to `"occupancy_weighted_pocket_energy"` whenever `coupled_boltzmann_kd=True` (or explicit `register_free_energy_mode="occupancy_weighted_pocket_energy"`), deprecate/warn loudly if retired `"frozen_steric_free_energy"` (`boltzmann_detached_geom=True`) is requested, and maintain 100% lossless backward compatibility loading every legacy `P1`–`P4` / `T1`–`T4` / `R0`–`R7` checkpoint!
2. **Plain-English Stage & Output Naming Cleanup (`models/presto_v8.py`, `training/sota_scoreboard.py`, `scripts/runplz_presto_v6.py`):**
   - Add clean plain-English aliases on `PrestoV8Config` / CLI / telemetry where missing (`binding_groove_tier`, `enable_tcr_kir_rim`, `detach_recognition_upstream`, `wildtype_loading_residual_bound`, `register_free_energy_mode`, `flank_dropout_p`) while keeping 100% backward compatibility with all existing tests and checkpoints.
   - Ensure `sota_scoreboard.py` & `evaluate_v6_suites` summaries always expose clean plain-English metric keys (`mean_6_pct_sota`, `half_life_class_i`, `half_life_class_ii`, `cross_species_zero_flank_mean_auroc`).
   - Add explicit deprecation notices on retired legacy `q0_arch` paths and `use_lean_aligned_encoder` (without breaking legacy regression tests yet; full code removal/modularization in Wave D).
3. **Unit Tests (`tests/test_wave_b_register_mode_and_clean_config.py`):**
   - Verify `register_free_energy_mode` mapping, exact equivalence between plain-English config and legacy flags, checkpoint round-trip compatibility on both new and legacy `model_config` dicts, and deprecation warning on `frozen_steric_free_energy`.

### Wave C — Clean Pure-Track Synthesis Validation on Modal `H100!` (Tier-1 `1,500` → Tier-2 `3,000`)
All arms run on the exact same frozen commit, Hitlist `v13`, `mhcseqs==2.63.0`, Modal `H100!`, **zero flank leak (Wave A)**, **`occupancy_weighted_pocket_energy` (Wave B)**, **`binding_groove` (87 aa) + 13-slot `TCR/KIR` recognition rim**, **NO `frozen_steric_free_energy`**, **NO `topology_gated_stab_offset`**, **NO `topology_split_presentation`**:

| Arm | Single-Factor Difference vs Anchor | Hypothesis & Target Failure Mode |
|---|---|---|
| **`C1_clean_anchor`** | Wave A zero-leak decoys (`matched_flank_dropout_p=0.25`) + Wave B `occupancy_weighted_pocket_energy` + `binding_groove` (87aa) + 13-slot rim + open-only binder entropy (`0.020 @35%`) + `CompositeMuonAdamW` (`lr=4.5e-4`, WSD) | Clean, leak-free, bug-free anchor (`P3` without flank shortcuts!). Sets honest matched zero-flank Cattle/Chicken/Pig & `Part B` baselines. |
| **`C2_ic50ii_open_bilinear`** | `C1` + proven `T3`/`T4` pure binding winners ONLY: balanced Class I/II affinity (`split_affinity_by_class` + `tobit_beta_nll=0.85` + `ArrowQuantAlleleDiff` + Class II allele-block=4) + separate closed/open `rank=32` direct peptide–pocket contact table & open-groove PFR energy | Tests the full `T3`+`T4` binding breakthrough (`+15 pp` `IC50 II`, autonomous `P1/P4/P9`, `Δρ=0.50`) WITHOUT the `-10 to -20 pp` `frozen_steric_free_energy` tax and WITHOUT `Half-Life (II)` inversion! |
| **`C3_gentle_lr_3k`** | `C2` + stabilized long-horizon schedule (`lr=3.5e-4`, `wsd_decay_frac=0.35`, `tcell_mod_l2_weight=0.03`) | Fixes late-stage W5 high-LR drift on `1:99 II`, `IC50 II`, and `CD8+` over 3,000 steps. |
| **`C4_enzyme_contrast`** | `C3` + `enzyme_contrast_weight=0.15` (pure processing protease specificity contrast across trypsin/chymotrypsin/Lys-C/Glu-C/proteasome/cathepsins) | Fixes inverted trypsin (`K/R - L`) and Glu-C (`E - K`) cleavage specificity probes while checking whether sharper processing improves `1:99` / `1:999` and zero-flank cross-species presentation! |

- Launch at Tier-1 Fast Screen (`1,500` steps, `~2–2.5h` on `H100!`, `~$8–10/arm`) first to verify every Wave A/B/C mechanism cleanly (`flank_missingness_shortcut ≈ 0.0`, `kappa_n` flat `10–20`, `Half-Life (I) >= 120%`, `Half-Life (II) > 0`, `IC50 II >= 76–82%`, clean zero-flank cross-species!).
- Immediately promote top 1–2 winners to Tier-2 (`3,000` steps, `L18M` capacity check) and close out with `.npz` paired bootstraps + PDB/VAL register accuracy + updated campaign atlas.

### Wave D — Push Remaining Gaps Past `100%` SoTA, Modularize V9 Architecture & Multi-Seed Hero Scale
1. **Post-Wave-C Forensics (CPU `.npz` paired bootstraps):** Inspect per-allele Class II DR/DQ/DP `IC50` and `1:99` / `1:999`, `CD8+` cytokine/multimer, and clean zero-flank Cattle/Chicken/Pig errors on `C1`–`C4`.
2. **Targeted Architecture/Training Wave (guided by Wave C forensics):**
   - Class II presentation `1:99` / `1:999` push toward `100%` (e.g., whether clean `z_proc` + `C2`/`C3` already closes the gap, or whether endosomal/cytosolic dual processing gate + peptide-length calibration in `z_pres` is needed).
   - Modularize `models/presto_v8.py` into clean stage modules (`binding`, `processing`, `presentation`, `mass_spec`, `recognition`) and retire dead legacy `q0_arch` code paths (`models/presto_v9.py` / submodule split).
   - Multi-seed `Hero` (`L18M`, `5,000` steps, `2–3` seeds) on the proven pure synthesis + optional clean `BA+Core`-only (`teacher_el_weight=0.0`) distilled track comparison.
