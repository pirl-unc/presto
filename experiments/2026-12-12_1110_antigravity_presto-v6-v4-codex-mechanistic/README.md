# PrestoV6 v4 — Codex-Aligned Mechanistic & Predictive Upgrade (`V6_v4_codex_mechanistic`)

- **Date:** 2026-12-12
- **Agent / Model:** Antigravity (Gemini 4 Neon)
- **Branch:** `feat/v6-unified-causal-presto`
- **Hardware:** Google Colab `A100` (`NVIDIA A100-SXM4-40GB`, `39.49 GB`; `0` Modal GPU spend)
- **Matched Baseline Comparator:** `V6_v3_audited` (`M_5.3M`, `6,000` steps, `bs=256`, `lr=4e-4`, `warmup=300`, `seed=42`, Colab A100)
- **Reference Model to Beat Before Retiring v5.2:** `W8B2_groovev2_seqonly_dag` (`1:99 I=0.5214 / II=0.4000`, `IC50 I=0.7801 / II=0.5916`, `HL=0.4247`)
- **Test Split Policy:** Held-out `TEST` remains strictly sealed (`test_accessed = False`); all metrics are held-out validation only.

## Controlled Changes Over `V6_v3_audited`
1. **Stability Interference Fixed (Codex §3):**
   - Quarantined `1,941` disguised `1014192`/`1014194` rows (`bd:stability_half_life`, IEDB `assay_iri` `1621688..1630645`, ~60× hrs-as-min offset) from absolute regression & cross-study ranking.
   - Normalized `td50`/`tm` °C SmoothL1 residuals by `0.1×` (eliminating ~50× `stab=2.11` gradient spikes).
   - Detached `log10_half_life` inside Q4 `UnifiedMSObservationHead` IP-wash recovery so MS elution cannot distort Q0 `koff_head`.
2. **Class II Shortcut & `MS_Obs` vs `Pres` Gap Fixed (Codex 4B):**
   - Raised `unified_parent_length_fraction: 0.40 -> 0.70` and enabled gentle same-length online hard-negative mining (`k_hard: 0 -> 2`, `hard_pool_size=16`, start 25%, `hard_negative_weight=0.75`).
   - Added exact-microbatch-parity shortcut L2 (`pres_residual_l2_weight=0.02`, `ms_response_elution_l2_weight=0.02`).
   - Exposed pure-physics `log_n_surface_physics` (`ppv_1to99_{I,II}_physics`) alongside full `Pres` and `MS_Obs`.
3. **Mechanistic Identifiability & Wave 9 Supervision (Codex 4A):**
   - Replaced scalar `route_gain * log_j_avail` with 5 route-distinct parallel fluxes $\log J_{\text{supply}} = \operatorname{logsumexp}_r(\log w_r + s_r \log J_{\text{avail},r})$.
   - Wired staged `quantitative_apc_contrasts_v2.parquet` (`150k` sampled from `302k` Shapiro 2025 KOs, HLA-DM/DO, ERAP1/2, TAPBPR, Stopfer IFNG/palbo, MAPP) + `mechanistic_processing_v1.parquet` (Morozov TAPBPR, Marijt TEIPP) with batched paired-control `apc_contrast_weight=0.15` and normalized Hitlist APC aliases.
4. **Distinct Per-Assay-Family T-Cell Heads (Codex 4C):**
   - Separate zero-init family recognition residuals + independent supply weights across `pmhc_multimer`, `soluble_factor_release`, `activation_or_proliferation`, and `cytotoxicity`.
5. **Pure Sequence-Only IMGT Alignment & 4 Release Gates (Codex 4D & §6):**
   - Removed `m.mhc_class` (`hint`) and `len(g1) >= 86` completely; IMGT alignment scores Class I vs Class II profiles purely from sequence (`max_diff == 0.0`).
   - Evaluates Gates 1–4 at every checkpoint (`val_trajectory.jsonl`).

## Artifacts
- Live log & local outputs: `modal_runs/2026-12-12_presto-v6_colab_A100_v4_M/`
- Modal Volume sync prefix: `presto-checkpoints:/2026-12-12_presto-v6-unified-causal-dag/V6_v4_codex_mechanistic__M_5.3M__s42__*/`
- Reproducibility bundle: `reproduce/launch.sh`, `reproduce/launch.json`
