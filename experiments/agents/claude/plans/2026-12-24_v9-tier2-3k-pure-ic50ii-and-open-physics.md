# Presto V9 Tier-2 Detailed Validation (`4 × 3,000` Steps, Modal `H100!`): Pure-Track Synthesis, Class II IC50 Gradient-Flow & Open-Groove Physics

- **Date:** 2026-12-24
- **Branch:** `feat/v9-generalizing-v13` (built on `4.5×–5×` `H100!` profiling speedup commit `192d541f`)
- **Tier:** Tier 2 — Detailed Validation (`M_5.3M` `11.7–12.8M` params, **`3,000` steps**, `bs=512`, `seed=42`, Modal **`H100!`**, `~1.5–2h/arm`, `~$6–$8/arm`)
- **Dataset & Embargo Contract (LOCKED):** Hitlist `v13` (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), `mhcseqs==2.63.0`, **100% pure wet-lab (ZERO external teachers, ZERO inference sidecars, ZERO `run_id` tables)**, canonical `TEST` strictly sealed (`test_accessed = False`).

## 1. Evidence & Forensics Motivating This 4-Arm Ladder

From Waves 6 (`R0`–`R7`) and 7 (`P1`–`P4`):
1. **Groove closure fixed (`open_p = 0.000` Class I vs `1.000` Class II across `P1`–`P4`),** vs `R5`'s inverted `0.547` Class I / `0.21` Class II. However, completely dropping `e_geom` from `boltzmann_fe` and replacing `logsumexp` with `sum_r sg(w_r) e_pocket_r` let Class I bulge stiffness (`gamma_long`) decay to `~0.000` and slightly diluted multi-register `logsumexp`.
   - **Clean synthesis (`boltzmann_detached_geom=True`):** Compute true thermodynamic free energy with detached geometry and inverse temperature:
     $$F_{\text{boltz}} = -\frac{1}{\text{sg}(\beta)} \operatorname{logsumexp}_r\!\big(-\text{sg}(\beta)\,(e_{\text{pocket}, r} - 0.25\,\text{sg}(e_{\text{geom}, r}))\big)$$
     Preserves `R5`'s exact thermodynamic minimum + Class I bulge penalty **and** exact `0.0` gradient leak into `beta`/`kappa`/`gamma` (keeping `open_p = 0.000 / 1.000` via uncapped `sigmoid(-kappa_raw)`).
2. **Pinned binder register entropy (`P2`) boosted `1:99 II` `+9.6 pp` (`75.0% → 84.6%`), `1:999 II` `+6.9 pp` (`51.7% → 58.6%`), and unseen VAL register match (`86.1% → 87.7%`),** but slightly taxed Class I (`1:99 I` `96.8% → 91.5%`, `IC50 I` `98.8% → 92.7%`) because it also penalized 10–14-mer Class I peptides.
   - **Clean fix (`binder_reg_entropy_open_only=True`):** Gate binder register entropy strictly by `open_prob >= 0.5` (sequence-derived groove openness, zero class labels) so only open-groove peptides sharpen.
3. **`binding_groove` (87 aa) + 13-slot recognition rim (`P3`/`R7`) vs `groove_core` (72 aa) (`P1`/`P2`/`R5`):**
   - `P3` set new all-time pure-track records on `IC50 II` (`71.8%`, `RMSE 0.911`), `Half-Life (II, n=28)` (`+0.308 / Pearson 0.556`), Cattle (`0.959`), Zero-Shot Chicken Class II (`PPV 0.615`), and `CD8+ Multimer` (`0.611`), while `P1`/`R5` (`72 aa`) converged faster on early Class I `1:99` & `IC50 I`.
   - `P4` (`use_lean_aligned_encoder=True`) lost `-8.3 pp` on zero-shot Chicken Class II (`0.927 → 0.844`), `-11.9 pp` on `CD8+ Multimer`, `-10.6 pp` on `Half-Life (I)`, and `-4.0 pp` on `IC50 II` -> **discarded**; retain full contextual MHC groove encoder.
4. **Why `IC50 II` still lags Track 1 `B1` (`71.8%` vs `79.3%`, cross-allele `Δρ` `~0.46` vs `0.563`):**
   - Class I & II share one `affinity` FAMO bucket + `beta_nll=0.5` heteroscedastic weighting (tilting gradients `3–4×` toward easier Class I 9-mers).
   - Uniform sampling of `aff_quant_ii` (`~82` rows, ~half right-censored) yields near-zero same-peptide cross-allele pairs and starves `DQ`/`DP`/`DRB3-5`/`Val57` alleles.
   - `_DirectPocketBilinearModule` uses one shared `Linear(9, 1)` (`rank=16`) across Class I (P2/P9) and Class II (P1/P4/P6/P7/P9), and `pres_kd_slope`/`half_life_fluor` remain shared across closed and open grooves.

## 2. Exact 4-Arm `3,000`-Step Ladder (`T1` → `T2` → `T3` → `T4`, 100% Pure Wet-Lab)

| Arm | Run Name | Groove Tier | Single-Step Attribution |
|---|---|---|---|
| **`T1`** | `T1_pure_core72_detgeom_3k_s42` | `groove_core` (72 aa) | Top-2 Proven Baseline #1: `R5` + `boltzmann_detached_geom=True` + open-only pinned binder entropy (`0.020`, `start_frac=0.40`) |
| **`T2`** | `T2_pure_bg87_rim13_detgeom_3k_s42` | `binding_groove` (87 aa) + 13-slot rim | Top-2 Proven Baseline #2: Exact 1-factor `87 + 13 rim` vs `T1` |
| **`T3`** | `T3_ic50ii_gradflow_allelediff_3k_s42` | `binding_groove` (87 aa) + 13-slot rim | **Novel Direction 1 (Supervision vs `T2`):** Split `affinity_I`/`affinity_II` FAMO + `tobit_beta_nll=0.85` + zero-RAM `ArrowQuantAlleleDiffSampler` (`24` Cls II + `12` Cls I exact same-peptide cross-allele pairs/step, `w=0.25`) + exogenous allele-block Class II sampling (`block=4`, `power=0.70`) |
| **`T4`** | `T4_full_synth_open_physics_3k_s42` | `binding_groove` (87 aa) + 13-slot rim | **Novel Direction 2 (Open-Groove Physics vs `T3`):** `T3` + openness-gated `direct_pocket_bilinear` (`rank=32`, closed vs open `Linear(9, 1)` + direct N/C PFR length/flank energy) + `topology_split_presentation=True` + openness-gated `half_life_fluor` offset |

## 3. Implementation & Verification Plan

1. **`models/presto_v8.py`:**
   - Add config fields (all default `False` / legacy values for 100% checkpoint compatibility):
     - `boltzmann_detached_geom: bool = False`
     - `direct_bilinear_rank: int = 16`
     - `openness_gated_direct_bilinear: bool = False`
     - `topology_gated_stab_offset: bool = False`
   - Implement exact detached-geometry Boltzmann free energy + uncapped `sigmoid(-kappa_raw)`.
   - Implement openness-gated closed/open `energy_head` + zero-at-overhang-0 direct PFR energy residual in `_DirectPocketBilinearModule` / `_SlidingSoftPocketModule`.
   - Implement openness-gated `stab_head_emb_open` / `stab_head_bias_open` on `half_life_fluor` (exact `0` delta at init).
2. **`data/arrow_pool.py`:**
   - Add `SqrtStratifiedSampler.sample_blocks(rng, n_req, block_size=4)` preserving per-bucket empirical censoring/target distributions while guaranteeing within-allele exact pairs every step.
   - Add `ArrowQuantAlleleDiffSampler` + `build_quant_allele_diff_sampler(bind_pool)` indexing exact (`qualifier == "="`) same-peptide same-head quantitative cross-allele pairs (`|y_A - y_B| >= 0.15`, split into close same-locus `>= 0.78` groove identity vs general pairs, `< 2 MB` RAM).
3. **`training/train_v8.py` & `scripts/runplz_presto_v6.py`:**
   - Add `split_affinity_by_class: bool = False`, `tobit_beta_nll: float = 0.5`, `binder_reg_entropy_open_only: bool = False`, and `compute_v8_quant_allele_diff_loss(...)` (`Huber(beta=0.5) + 0.3 * softplus_rank` on `q0_kd` with zero elution theft).
   - Wire CLI flags cleanly into `scripts/runplz_presto_v6.py`.
4. **Tests & Lint:**
   - Add thorough unit tests covering exact gradient zero-leak in `boltzmann_detached_geom`, open-only binder entropy gating, `ArrowQuantAlleleDiffSampler` + loss gradient flow into polymorphic groove slots, `split_affinity_by_class` exact microbatch parity, openness-gated `direct_pocket_bilinear` & `half_life_fluor`, and checkpoint round-trip.
   - Run `pytest`, `ruff check`, `ruff format --check`, and `ty check --error-on-warning`.
