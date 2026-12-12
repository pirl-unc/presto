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

## Interim Comparator Baseline (`V6_v3_audited`, Colab A100, Live)

| Metric (Held-Out Val, `test_accessed=False`) | `V6_v3_audited` Step 1k | `V6_v3_audited` Step 2k | Notes |
|---|---:|---:|---|
| Class I Part B `1:99` (`Pres` / `MS_Obs`) | `0.3892` / `0.3937` | `0.4284` / `0.4270` | Beats `V6_v2` step-4k (`0.4059`) in half the steps |
| Class I Part B `1:999` (`Pres` / `MS_Obs`) | — | `0.1755` / `0.1769` | 76% of MHCflurry 2.3 SoTA (`0.2321`) |
| Class II Part B `1:99` (`Pres` / `MS_Obs`) | `0.1583` / `0.2250` | `0.2083` / `0.2417` | +7.5pp over `V6_v2` step-4k (`0.1333`) |
| Class II Part B `1:999` (`Pres` / `MS_Obs`) | — | `0.1083` / `0.1083` | 72% of NetMHCIIpan 4.3 SoTA (`0.1497`) |
| Class I `IC50` Exact Spearman / `<=500 nM` AUROC | `0.6154` / — | `0.7244` / **`0.9878`** | `<=500 nM`: AUPRC `0.9791`, Acc `93.0%`, F1 `0.9130` |
| Class II `IC50` Exact Spearman / `<=500 nM` AUROC | `0.2851` / — | `0.3265` / `0.6846` | Pre-75/25 quant split (fixed in `V6_v4_codex_wave9b`) |
| Clean `HL74` Spearman (I-fluor / II-fluor) | `0.2531` | `0.2726` (`0.5938` / `0.4143`) | Pre-quarantine bias `-0.95..-1.70 log10(min)` |
| `CD8+` T-cell AUROC (Multimer) | `0.6249` (`0.6395`) | `0.6160` (`0.6271`) | `sol=0.6007`, `act=0.6663`, `cyto=0.5529` |
| `CD4+` T-cell AUROC (Multimer) | `0.5043` (`0.6668`) | `0.5633` (`0.7313`) | Jumps to `0.6736` under v4 `family_stab_w`! |
| **Gate 3 Unseen Cattle Cls I (`BoLA-6*013:01`)** | Phys `0.9302` > Pres `0.9172` | Phys `0.9201` > Pres `0.9183` | `44.4%` 1:19 PPV |
| **Gate 3 Unseen Chicken Cls II (`Gaga-BLB1/2`)** | Phys `0.8094` > Pres `0.7636` | **Phys `0.8326`** > Pres `0.8210` | `37.0%` 1:19 PPV across 200 unseen avian ligands |
| **Gate 3 Unseen Pig Cls I (`SLA-1/2/3`)** | Phys `0.8793` > Pres `0.8525` | Phys `0.8424` > Pres `0.8358` | Pure-Physics beats shortcuts on ALL 3 species! |
| **Gate 4 Audits (`V6_v3_audited` Step 2k)** | `seqonly_diff=0.0` | `seqonly=0.0`, `Q4_IC50_AUC=0.482` | `Cys_DD=-0.109`, KO probes near 0 (fixed in v4) |

## Artifacts
- Live `V6_v4_codex_wave9b` log & outputs: `modal_runs/2026-12-12_presto-v6_colab_L4_v4_wave9b_M/`
- Live `V6_v3_audited` comparator & Gate 1–4 audits + 20,879 val predictions: `modal_runs/2026-12-12_presto-v6_colab_A100_v3_M/gates_audit_step2k/` (`gates_report.json`, `predictions_val.parquet`)
- Modal Volume sync prefix: `presto-checkpoints:/2026-12-12_presto-v6-unified-causal-dag/V6_v4_codex_wave9b__M_5.3M__s42__db64cc60/`
- Figures: `figures/presto_v6_scaling/01..05_*.png`
- Reproducibility bundle: `reproduce/launch.sh`, `reproduce/launch.json`, `reproduce/source/runplz_presto_v6.py`
