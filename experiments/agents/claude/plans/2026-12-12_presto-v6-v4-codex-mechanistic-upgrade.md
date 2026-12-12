# PrestoV6 v4 — Codex-Aligned Mechanistic & Predictive Upgrade Spec

**Date:** 2026-12-12  
**Branch:** `feat/v6-unified-causal-presto`  
**Baseline in flight:** `V6_v3_audited` (`M_5.3M`, Colab A100, step 1,200/6,000; step-1k: `1:99 I=0.3892 / II=0.1583 (MS=0.2250)`, `IC50 I=0.6154 / II=0.2851`, `HL74=0.2531`).  
**Reference to beat before retiring v5.2:** `W8B2_groovev2_seqonly_dag` (`1:99 I=0.5214 / II=0.4000`, `IC50 I=0.7801 / II=0.5916`, `HL=0.4247`) and external SoTA (`NetMHCpan 4.2`, `NetMHCIIpan 4.3`, `MHCflurry 2.3`, `NetMHCstabpan 1.0`, `Pepsickle`, `PRIME`).

---

## Root Causes Diagnosed from Data & Code Audit

1. **Clean HL74 degradation (`0.334 -> 0.216` in v2, `0.253` at 1k in v3) & `stab=2.11` loss spikes:**
   - **Hidden `1014192`/`1014194` corruption in `bind1_konfixed.parquet`:** `1,941` rows with `median=0.80 min` (60× hours-as-minutes shift, IEDB `assay_iri` numeric IDs in `[1621688, 1630645]`) had `pmid=""` so `corpus_builder.py` collapsed their `study_id` to `bd:stability_half_life`, mixing them with `4,925` clean `bd:stability_half_life` rows (`assay_id >= 2145671`, `median=174.0 min`, `0` overlap). Mixing both in cross-study stability ranking inverted clean pairs and corrupted `koff_head`.
   - **Unscaled °C `td50` loss (`520` rows):** `observation_target()` returns raw `°C` (`22–80 °C`, `std ~ 11 °C`) while `half_life`/`koff`/`kon` are in `log10` (`std ~ 0.6`). One `td50` row produced ~50× larger SmoothL1 gradients into `koff_head`, driving the `stab=2.11` spikes.
   - **Q4 MS IP-recovery backprop into Q0 `koff_head`:** `ip_koff_recovery_raw * log10_half_life` allowed `~1,000` elution rows/batch to pull `koff_head` via Q4 apparatus recovery.

2. **Class II 1:99 PPV lag (`0.1583 Pres` vs `0.2250 MS_Obs`) & shortcutting (Codex 4B):**
   - `pep_detect_head` (Q4) had zero L2 regularization on elution rows, absorbing `+6.7pp` of biological Class II presentation signal into `ms_response` instead of `Pres` (`Q3`).
   - `pmhc_pres_head` and `elut_contact` had zero regularization, allowing shortcuts around Q0 `log10_kd`/`log10_hl`.
   - `unified_parent_length_fraction=0.40` with `k_hard=0` left ~60% of Class II decoys at non-matching lengths (`5–11` or `26–40`), letting `allele_len_head` minimize elution loss without sharpening Class II P1/P4/P6/P9 pocket motifs.

3. **Mechanistic identifiability & architectural gaps (Codex 4A, 4C, 4D):**
   - **4A (Underdetermined 5-route trafficking):** `UnifiedLoadingAndSurface` multiplied a single scalar `log_j_avail` by `route_gain = sum_r w_r * scale_r`.
   - **4C (Identical T-cell functional rankings):** `soluble_factor_release`, `activation_or_proliferation`, and `cytotoxicity` shared one `func_endog` tensor plus constant offsets.
   - **4D (Alignment class hint):** `GroovePhysicsCore` still read `m.mhc_class` (`hint`) and `len(g1) >= 86` for IMGT alignment.

---

## Concrete Implementation Plan (P1–P4)

### 1. Pure Sequence-Only IMGT Alignment (`models/imgt_groove.py`, `models/presto_v6.py`) — Codex 4D
- Add `imgt_groove_slot_indices_seqonly(g1, g2)` and `imgt_pan_class_aa_ids_seqonly(g1, g2)` using `mhcseqs.imgt.map_groove_positions` profile alignment scores (Class I vs Class II score margin is `+900..+1,200` across human, mouse, dog DLA, chicken BF2 with zero `mhc_class` metadata or length heuristics).
- Remove `m.mhc_class` (`hint`) completely from `PrestoV6` `unique_pairs` and `GroovePhysicsCore.score_pairs_batch`.

### 2. Mechanistically Distinct Parallel-Flux 5-Route Trafficking (`models/presto_v6.py`) — Codex 4A
- `UnifiedProcessingAndFlux` (Q1) emits 5 route-specific log-availability fluxes `route_log_j_avail` `(N, 5)` over `[er_plc, tap_independent_er, non_er_tapbpr, endosomal_miic, autophagy_ii]` using distinct cytosolic vs endosomal cleavage projections, route-specific APC/localization projections, and pathway availability gates (`pw_prot * pw_tap * pw_erap` on `er_plc`, TAP-bypass on `tap_independent_er`, `pw_tapbpr` on `non_er_tapbpr`).
- `UnifiedLoadingAndSurface` (Q2) combines parallel routes via exact mass-action parallel flux:
  $$\log J_{\text{supply}} = \operatorname{logsumexp}_r\big(\log w_r + s_r \cdot \log J_{\text{avail}, r}\big)$$
- Expose `log_n_surface_physics` (pure mechanistic `pres_bias + log_j_supply + aff_drive + chaperone_edit + mhc_abund + tau_scale * log10_hl`, zero `pmhc_pres_res` / `elut_contact` shortcuts) alongside full `log_n_surface`.

### 3. Distinct Per-Assay-Family T-Cell Heads & Honest Q5 Scope (`models/presto_v6.py`) — Codex 4C
- Give each of the 4 T-cell assay families (`pmhc_multimer`, `soluble_factor_release`, `activation_or_proliferation`, `cytotoxicity`) its own zero-init residual recognition head + independent supply weights `(aff_w, stab_w, pres_w, exog_aff_w, bias)` while keeping `pmhc_multimer` and exogenous delivery strictly APC-free (`zero` gradient from `Q1/Q2/Q3`).
- Document Q5 explicitly as population-level assay response propensities.

### 4. Stability Quarantine, °C Normalization, Shortcut L2, Hard-Negative Mining & Wave 9 Contrasts (`training/train_v6.py`, `training/on_the_fly_decoys.py`) — Codex 3, 4A, 4B, 4E
- Quarantine `1014192`/`1014194` (by `study_id`/`reference_id` AND exact IEDB `assay_iri` ID range `[1621688, 1630645]`) from absolute regression and cross-study stability ranking.
- Scale `td50`/`tm` °C SmoothL1 residuals by `0.1` (matching `log10` scale).
- Detach `log10_half_life` inside `UnifiedMSObservationHead` (`ip_koff_recovery`) so Q4 wash artifacts cannot distort Q0 `koff_head`.
- Add configurable `pres_residual_l2_weight` (on `pmhc_pres_res` + `elut_contact`) and `ms_response_elution_l2_weight` (on Q4 `ms_detect` for elution rows only), preserving exact microbatch parity.
- Add native `PrestoV6.forward_batch()` support to `OnTheFlyElutionDecoySampler.select_hard_decoys()`.
- Add batched `apc_quantitative_contrast` loss support in `train_v6.py` (exact & censored `log2 FC` on paired `(perturbed, control)` Q3 `log_n_surface` / Q1 `log_j_avail` for MAPP, Shapiro 2025 CRISPR KOs, HLA-DM/DO, ERAP, TAPBPR, Stopfer IFNG/palbo).

### 5. Wave 9 Data Wiring & Codex's 4 Release Gates (`scripts/runplz_presto_v6.py`, `training/v6_release_gates.py`) — Codex Section 6
- Wire `quantitative_apc_contrasts_v2.parquet` and `mechanistic_processing_v1.parquet` (already staged on Modal Volume `2026-12-10_hitlist2109-quant-and-mech`) into `runplz_presto_v6.py` alongside `unified_parent_length_fraction=0.70`, gentle HNM (`k_hard=0 -> 2`, `hard_pool_size=16`, start at 25%), clean stability pool, and shortcut L2.
- Implement `training/v6_release_gates.py` and run it at every eval checkpoint:
  - **Gate 1 (Training Consistency):** microbatch parity flag, deterministic `run_id`, corpus manifest with clean vs quarantined stability counts.
  - **Gate 2 (Joint Predictive Quality):** all 8 headline metrics + `HL74` trajectory non-degradation + `|MS_Obs - Pres|` gap check.
  - **Gate 3 (Generalization):** per-allele breakdowns, distinct per-family T-cell AUROCs, and cross-species readiness telemetry.
  - **Gate 4 (Mechanistic Interpretability):**
    1. Pure-physics `ppv_1to99_{I,II}_physics` vs full `Pres` vs `MS_Obs` (quantifying shortcut reliance).
    2. Q4 Cys alkylated/unalkylated double-dissociation + purified IC50 independence (`ms_response` AUROC on IC50 <= 500 nM near 0.50).
    3. Sequence-only class-label invariance (`mhc_class="I"` vs `"II"` diff == 0.0) + mechanistic KO counterfactual probes (`B2M KO`, `TAP1 KO` canonical vs signal-peptide TEIPP, `CIITA KO`, `HLA-DOA KO`).
