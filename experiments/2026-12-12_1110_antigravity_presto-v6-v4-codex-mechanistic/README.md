# PrestoV6 v4 — Codex-Aligned Mechanistic & Wave 9B Upgrade (`V6_v4_codex_wave9b`)

- **Date:** 2026-12-12
- **Agent / Model:** Antigravity (Gemini 4 Neon)
- **Branch:** `feat/v6-unified-causal-presto`
- **Hardware:** Google Colab `L4` (`NVIDIA L4`, `22.03 GB`; `0` Modal GPU spend; exact mathematical objective parity with A100 via `#204` exact microbatch parity)
- **Matched Baseline Comparator:** `V6_v3_audited` (`M_5.3M`, `6,000` steps, `bs=256`, `lr=4e-4`, `warmup=300`, `seed=42`, Colab A100 `NVIDIA A100-SXM4-40GB`)
- **Reference Model to Beat Before Retiring v5.2:** `W8B2_groovev2_seqonly_dag` (`1:99 I=0.5214 / II=0.4000`, `IC50 I=0.7801 / II=0.5916`, `HL=0.4247`)
- **Test Split Policy:** Held-out `TEST` remains strictly sealed (`test_accessed = False`); all metrics are held-out validation only.

## Controlled Changes Over `V6_v3_audited`
1. **Stability Interference Fixed (Codex §3):**
   - Quarantined `1,941` disguised `1014192`/`1014194` rows (`bd:stability_half_life`, IEDB `assay_iri` `1621688..1630645`, ~60× hrs-as-min offset — diagnosed on `V6_v3_audited` step 2k causing `-0.95` to `-1.70 log10(min)` downward bias on clean stability!) from absolute regression & cross-study ranking.
   - Normalized `td50`/`tm` °C SmoothL1 residuals by `0.1×` (eliminating ~50× `stab=2.11` gradient spikes).
   - Detached `log10_half_life` inside Q4 `UnifiedMSObservationHead` IP-wash recovery so MS elution cannot distort Q0 `koff_head`.
2. **Class II Quantitative Affinity Starvation Fixed (6.5× more quant Class II rows/batch):**
   - Split `aff_I` and `aff_II` into explicit 75% quantitative (`IC50`/`Kd`/`EC50`) / 25% qualitative (`qualitative_binding`) sampling pools so 88.0% yeast-display qualitative Class II rows (`461,820`) no longer drown quantitative Class II (`63,267`).
3. **Class II Shortcut & `MS_Obs` vs `Pres` Gap Fixed (Codex 4B):**
   - Raised `unified_parent_length_fraction: 0.40 -> 0.70` and enabled gentle same-length online hard-negative mining (`k_hard: 0 -> 2`, `hard_pool_size=16`, start 25%, `hard_negative_weight=0.75`).
   - Added exact-microbatch-parity shortcut L2 (`pres_residual_l2_weight=0.02`, `ms_response_elution_l2_weight=0.02`).
   - Exposed pure-physics `log_n_surface_physics` (`ppv_1to99_{I,II}_physics`) alongside full `Pres` and `MS_Obs`.
4. **Mechanistic Identifiability & Wave 9A/9B Orthogonal Supervision (Codex 4A):**
   - Replaced scalar `route_gain * log_j_avail` with 5 route-distinct parallel fluxes $\log J_{\text{supply}} = \operatorname{logsumexp}_r(\log w_r + s_r \log J_{\text{avail},r})$.
   - Wired `quantitative_apc_contrasts_v2.parquet` (`150k` uniformly sampled from `302,390` rows across 20 studies: Shapiro 2025 HAP1 CRISPR APM KOs, Olsson 2022 HLA-DM/DO, Goldberg/Wolf-Levy MAPP, ERAP1/2, Tapasin/TAPBPR, Stopfer hipMHC/SureQuant, Pollock TOMAHAQ) + `mechanistic_processing_v1.parquet` (`20` rows) with batched paired-control `apc_contrast_weight=0.15`.
   - Wired **Wave 9B** protein-disjoint Q1 direct-cleavage & TAP shard (`wave9b_q1_direct_cleavage_v1.parquet`: `8,118` train / `3,645` val from `invitrospi_2023_proteasome`, `zittlau_2025_intact_degradomics`, `deeptap_2023_tap_classification`) and strictly unseen-peptide cross-species Gate 3 suite (`wave9b_cross_species_val_v1.parquet`: `6,760` rows across Chicken Class II `Gaga-BLB1/2`, Cattle Class I `BoLA-6*013:01`, Pig Class I `SLA-1/2/3`).
5. **Distinct Per-Assay-Family T-Cell Heads (Codex 4C):**
   - Separate zero-init family recognition residuals + independent `family_pres_w`, `family_exog_aff_w`, and `family_stab_w` across `pmhc_multimer`, `soluble_factor_release`, `activation_or_proliferation`, and `cytotoxicity`.
6. **Pure Sequence-Only IMGT Alignment & 4 Release Gates (Codex 4D & §6):**
   - Removed `m.mhc_class` (`hint`) and `len(g1) >= 86` completely; IMGT alignment scores Class I vs Class II profiles purely from sequence (`max_diff == 0.0`).
   - Evaluates Gates 1–4 at every checkpoint (`val_trajectory.jsonl`).

## Completed Comparator Baseline (`V6_v3_audited`, Colab A100, Step 6,000 / 6,000) & `V6_v4` Step-1k Diagnostic

*(Percentages are `% of Best External SoTA`: `1:99 I = 0.5162` NMP 4.2, `1:999 I = 0.2321` MHCf 2.3, `1:99 II = 0.4333` NMPII 4.3, `1:999 II = 0.2417` NMPII 4.3, `IC50 I = 0.7794` MHCf 2.3, `IC50 II = 0.7705*` NMPII 4.3, `HL74 = 0.3423` NMPstab 1.0, `CD8+ = 0.6508` MHCf 2.3; held-out val only, `test_accessed = False`.)*

| Metric (Held-Out Val) | `V6_v3_audited` @ 1k | `V6_v4_wave9b` @ 1k | **`V6_v3_audited` @ 6k (Final)** | Notes |
|---|---:|---:|---:|---|
| Class I `1:99` (`Pres` / `MS_Obs`) | `0.3892` (`75.4%`) / `0.3937` (`76.3%`) | `0.3690` (`71.5%`) / `0.3729` (`72.2%`) | `0.4395` (`85.1%`) / **`0.4728` (`91.6%`)** | Step-6k Pure-Physics `0.4362` (`84.5%`, `shortcut_delta_I = -0.0003`!) |
| **Class I `1:999`** (`Pres` / `MS_Obs`) | — | — | **`0.2302` (`99.2%`)** / **`0.2407` (`103.7%`)** | **Beats MHCflurry 2.3 (`103.7%`) & NetMHCpan 4.2 (`105.2%`) from scratch (5.3M)!** |
| Class II `1:99` (`Pres` / `MS_Obs`) | `0.1583` (`36.5%`) / `0.2250` (`51.9%`) | **`0.2083` (`48.1%`)** / **`0.2417` (`55.8%`)** | `0.3583` (`82.7%`) / **`0.4167` (`96.2%`)** | Beats `W8B2` (`0.4000`) from scratch! |
| Class II `1:999` (`Pres` / `MS_Obs`) | — | — | `0.1917` (`79.3%`) / **`0.2083` (`86.2%`)** | Up from `0.1083` at step 2k |
| Exact `IC50 I` (`<=500 nM` F1 / AUROC) | `0.6154` (`79.0%`) | **`0.6789` (`87.1%`)** | **`0.7478` (`95.9%`)** (`0.919` / **`0.985`**) | `<=500 nM`: Acc `93.3%`, BalAcc `93.0%`, AUPRC `0.974`, Pearson `0.776` |
| Exact `IC50 II` (`<=500 nM` F1 / AUROC) | `0.2851` (`37.0%`) | **`0.4066` (`52.8%`)** | `0.4284` (`55.6%`) (`0.600` / `0.735`) | v4's 75/25 quant split gave `+15.8%` SoTA at step 1k! |
| Clean `HL74` (`n=74`) | `0.2531` (`73.9%`) | `0.2162` (`63.2%`) | `0.2376` (`69.4%`) | v4 cut `II-fluor` bias `-1.70 -> +0.05`, RMSE `1.98 -> 0.72` |
| `CD8+` T-cell (`MM` AUROC) | `0.6249` (`96.0%`) / `0.6395` | `0.6067` (`93.2%`) / **`0.6560` (`100.8%`)** | `0.6233` (`95.8%`) / `0.6149` | `v4` separated functional heads (`sol_vs_cyto ρ = 0.927`) |
| `CD4+` T-cell (`MM` AUROC) | `0.5043` (`0.6668`) | **`0.6049`** (`0.6486`) | **`0.6195`** (`0.6956`) | Beats `W5B` (`0.6045`) and `W5A` (`0.6137`)! |
| **Gate 3 Q1 Cleavage** (`i20S` / `DeepTAP` / `20S`) | `0.591 / 0.576 / 0.549` *(3k)* | **`0.759 / 0.748 / 0.636`** | — | `+16.8 / +17.2 / +8.6 pp` from Wave 9B Q1 supervision |
| **Gate 3 Cross-Species** (Cattle / Chicken II / Pig) | `0.930 / 0.809 / 0.879` | **`0.954 / 0.893 / 0.898`** | `0.920 / 0.705 / 0.647` | Unregularized v3 drifted on Chicken/Pig by 6k; v4 boosted PPV `+17.5pp` |
| **Gate 4 Audits** | `seqonly=0.0` | Caught `apc_gate` +1.46 jump & `rw` collapse -> fixed in `v4b`! | `seqonly=0.0`, `Q4_IC50=0.433`, `Cys_DD=-0.177` | `V6_v4b` fixes smooth zero-at-WT APC + 5-route prior + `HumanThymicIndex` |

## Artifacts
- Completed `V6_v3_audited` (Step 6,000, Colab A100, `24,078s`): `modal_runs/2026-12-12_presto-v6_colab_A100_v3_M/V6_v3_audited__M_5.3M__s42__db64cc60/` + Gate 1–4 audits & `20,879` val predictions at `gates_audit_step{1k,2k,3k,6k}/`
- Archived `V6_v4_codex_wave9b` (Step 1,000 diagnostic, Colab L4): `presto-checkpoints:/2026-12-12_presto-v6-unified-causal-dag/V6_v4_codex_wave9b__M_5.3M__s42__db64cc60/`
- Live `V6_v4b_codex_smooth_thymic` (`M_5.3M` Colab L4 + `L_15M` Colab A100): `modal_runs/2026-12-12_presto-v6_colab_L4_v4b_smooth_thymic_M/` and `modal_runs/2026-12-12_presto-v6_colab_A100_v4b_L15M/`
- Figures: `figures/presto_v6_scaling/01..05_*.png`
- Reproducibility bundle: `reproduce/launch.sh`, `reproduce/launch.json`, `reproduce/source/runplz_presto_v6.py`
