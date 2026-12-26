# Presto V9 Pure-Track EM-Boltzmann Register & Lean-Encoder Fast Screen (`P1`–`P4`)

- **Experiment ID:** `2026-12-23_2000_antigravity_v9-pure-em-register-and-lean-encoder`
- **Date:** 2026-12-23 / 2026-12-24 (Closed — all 4 arms completed Step `1,500`, zero active Modal apps)
- **Agent / Model:** Antigravity (`claude`)
- **Branch / Commit:** `feat/v9-generalizing-v13` @ `ded5a595` (after zero-math plain-English naming hygiene `2e7d5912`)
- **Spec:** [2026-12-23_v9-clean-naming-and-pure-register-screen.md](../agents/claude/plans/2026-12-23_v9-clean-naming-and-pure-register-screen.md)
- **Tier:** Tier 1 — Fast Screen (`M_5.3M`, `10.34M–12.31M` params, `1,500` steps × `bs=512`, `seed=42`, Modal `H100!`)
- **Hardware Contract:** Requested `PRESTO_MODAL_GPU=H100!` (`PRESTO_GPU=H100!`); observed **`NVIDIA H100 80GB HBM3 (79.19 GB)`** (`pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime` + `mhcseqs data install catalog`). *(Note: launched before our `4.5×–5×` H100 profiling optimization `192d541f`.)*
- **Dataset & Embargo Contract (LOCKED):**
  - Hitlist `v13` (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), `mhcseqs==2.63.0`
  - **100% Pure wet-lab track (ZERO external teachers, ZERO inference sidecars, ZERO `run_id` tables)**
  - Canonical `TEST` strictly sealed (**`test_accessed = False`** — intentionally not evaluated during architecture/training recipe selection); held-out `VAL` + unseen-study RT (`sarkizova_2020_monoallelic_hla1`) + cross-species (Cattle, Zero-shot Chicken Class II `BLB*02:01`, Pig) + `151` PDB Class II crystal register controls (`orig/+5N/+5C`)
- **Training & Supervision Contract:** `CompositeMuonAdamW + WSD` (`lr=4.5e-4`, `warmup=100`, `wsd_decay_frac=0.25`, `adam_beta2=0.95`, `bilinear_lr_mult=2.5`, `bilinear_wd=0.0`), `protected_core_famo=True`, censored heteroscedastic Tobit NLL on inequality-qualified binding/stability endpoints, `allele_swap_weight=0.08`, `nested_consistency_weight=0.30` (`101,523` monoallelic Class II exact-substring sister pairs across `96` alleles) + `151` PDB crystal registers (`core_align_weight=0.20`), `tcell_mod_l2_weight=0.02`, `pres_residual_l2_weight=0.02`, `pres_wt_delta_bound=1.5`, `topology_gated_aff_offset=True` (`aff_fluor_open_bound=0.5`, `aff_offset_l2_weight=0.02`), `ms_physics_direct_weight=0.25`, `dedicated_ms_encoder=True`, `detach_q5_upstream=True`, `physical_mz_im=True`, `init_structural_priors=True`.
- **Reproducibility Bundle:** [reproduce/launch.sh](reproduce/launch.sh) · [reproduce/launch.json](reproduce/launch.json) · [reproduce/source/run_modal_v9_pure_screen.py](reproduce/source/run_modal_v9_pure_screen.py)

## 1. Scientific Motivation (Forensics on Wave-6 Pure Anchor `R5`)

CPU forensics on `R5_synth_R1_R2` (`94.8%` Mean % SoTA (6)) exposed two bugs in raw `coupled_boltzmann_kd`:
1. **Groove-openness hijack & `0.818` ceiling:** Raw `boltzmann_fe = -logsumexp(-beta * (e_pocket - 0.25 * e_geom)) / beta` leaked gradients into overhang stiffness (`kappa`) and inverse temperature (`beta`), pulling Class I groove openness from `0.000 → 0.547` (`2.7` aa overhang leak) while capping Class II at `0.818`.
2. **Multi-register decoy entropy bonus (`1:999 II = 48.3%`):** Raw `F = E_w[e] - (1/beta) H(w)` gave flat multi-register Class II decoys a free entropy bonus.
3. **Tested levers:**
   - `boltzmann_em_energy=True` (`P1`–`P4`): EM expected pocket energy `sum_r sg(w_r) * e_pocket_r` + uncapped `open_n = sigmoid(-kappa_n_raw)`.
   - `binder_reg_entropy_weight=0.025, start_frac=0.35` (`P2` vs `P1`): Delayed register sharpening after `0`-shift frame pinning.
   - `binding_groove` (87 aa) + 13-slot recognition rim (`P3` vs `P1`).
   - `use_lean_aligned_encoder=True` (`P4` vs `P3`, `-1.97M` params: 2-layer peptide/TCR Transformer + $O(L)$ `ProteinPoolCNN` for MHC/receptors/context).

## 2. Complete 4-Arm Results — Step `1,500` (`% of Canonical External SoTA`)

Summary tables: [results/summary_P1_P4.csv](results/summary_P1_P4.csv) · [results/summary_P1_P4.json](results/summary_P1_P4.json) · [results/register_accuracy_P1_P4.json](results/register_accuracy_P1_P4.json) · [results/forensics_bootstrap_P1_P4.json](results/forensics_bootstrap_P1_P4.json)

| Arm (`100% Pure`, `1,500` steps, `H100!`) | Groove Tier / Delta | Params | **Mean % SoTA (6)** | **1:99 I / II** *(II phys)* | **1:999 I / II** | **IC50 I / II** *(fl II)* | **Half-Life (I) / (II, n=28)** | **CD8+** *(Multimer)* | **CD4+†** | **Cross-Species *(Ca / ChBLB [PPV] / Pg)*** | **RTu / IM (`RMSE`)** | **PDB `orig/+5N/+5C`** | **VAL Reg (`±1`, `DRB345`)** | Wall (`s/st`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`P1_em_boltz_core72`** | `groove_core` (72) + EM energy | `11.73M` | **`90.8%`** | **`96.8%`** / `75.0%` *(0.158)* | **`109.3%`** / `51.7%` | **`98.8%`** / `67.7%` *(0.796)* | `116.2%` / `+0.001` | **`90.1%`** *(0.515)* | `96.1%` | `0.9077` *(0.934 / 0.901 [0.495] / 0.888)* | `100.0% / 101.1%` (`0.0295`) | `99.3/96.7/99.3%` | `86.1%` (`92.6%`, `87.5%`) | `4.3h` (`10.4s`) |
| **`P2_em_boltz_pinned_ent`** | `P1` + pinned binder entropy (`0.025`, `@35%`) | `11.73M` | `89.9%` | `91.5%` / **`84.6%`** *(0.208)* | `104.2%` / `58.6%` | `92.7%` / `66.4%` *(0.842)* | `114.6%` / `+0.128` | `89.3%` *(0.548)* | **`99.3%`** | `0.9073` *(0.938 / 0.909 [0.525] / 0.875)* | `100.1% / 101.0%` (`0.0269`) | **`99.3/98.0/98.0%`** | `87.7%` (`92.2%`, `87.5%`) | `3.3h` (`7.5s`) |
| **`P3_em_boltz_bg87_rim13`** | `binding_groove` (87) + 13-slot rim + EM | `12.31M` | `88.8%` | `91.8%` / `69.2%` *(0.200)* | `101.7%` / `55.2%` | `94.2%` / **`71.8%`** *(**0.843**)* | **`117.9%`** / **`+0.308`** *(r=0.556)* | `87.7%` *(**0.611**)* | `93.5%` | **`0.9270`** *(**0.959** / **0.927 [0.615]** / **0.895**)* | `100.1% / `**`101.5%`** (`0.0253`) | `99.3/94.7/99.3%` | `84.8%` (`92.6%`, `87.5%`) | **`3.1h`** (`7.4s`) |
| **`P4_lean_encoder_bg87`** | `P3` + lean encoder (`-1.97M`) | `10.34M` | `86.6%` | `88.4%` / `73.1%` *(0.208)* | `100.7%` / **`65.5%`** | `96.0%` / `67.8%` *(0.684)* | `107.3%` / `+0.271` | `87.0%` *(0.492)* | `96.9%` | `0.8844` *(0.927 / 0.844 [0.460] / 0.882)* | **`100.2%`** `/ 101.4%` (**`0.0250`**) | `99.3/96.0/98.0%` | **`89.3%`** (**`93.4%`**, `82.5%`) | `4.1h` (`9.8s`) |
| *`R5` pure ref (Wave 6)* | *`groove_core` (72), raw logsumexp* | *`11.73M`* | *`94.8%`* | *`92.6%` / `82.7%`* | *`111.5%` / `48.3%`* | *`96.3%` / `70.1%` (0.795)* | *`137.9%` / `+0.201`* | *`89.2%`* | *`110.3%`* | *`0.8882` (0.93 / 0.887 / 0.86)* | *`100.5% / 101.3%` (0.0259)* | *`99.3/98.0/99.3%`* | *`85.7%` (93.0%, 87.5%)* | *`4.5h` (`10.7s`)* |

*(All 4 arms passed `8/10` biological causality checks, observed peak VRAM `64.4–69.6 GB / 79.19 GB`, and achieved exact sequence-only groove openness **`open_p = 0.0000`** on `HLA-A*02:01`, `B*57:01`, `A*11:01` and **`1.0000`** on `HLA-DRB1*04:01`, `DQ2.2`, `DPB1*11:01`.)*

## 3. Exact Binding Regression, `<=500 nM` Classification & 4,000-Resample Paired Bootstraps (`val_predictions.npz`)

All 4 arms saved `0.51 MB` per-example validation prediction archives under `results/<arm>/val_predictions.npz`.

| Arm | Cls I `ρ` *(pure)* / `r` / `RMSE` | Cls I `<=500 nM` Acc / BalAcc / Prec / Rec / F1 / AUROC / AUPRC | Cls II `ρ` *(pure)* / `Δρ` / `r` / `RMSE` | Cls II `<=500 nM` Acc / BalAcc / Prec / Rec / F1 / AUROC / AUPRC |
|---|---|---|---|---|
| **`P1`** | **`0.7495`** *(0.6363)* / `0.7661` / **`1.010`** | **`0.888`** / `0.855` / `0.963` / **`0.902`** / **`0.931`** / `0.9392` / `0.9883` | `0.5268` *(0.5286)* / `0.4117` / `0.5391` / `1.041` | `0.712 / 0.683 / 0.657 / 0.549 / 0.598 / 0.7687 / 0.6865` |
| **`P2`** | `0.7030` *(0.5981)* / `0.7302` / `1.070` | `0.840 / 0.827 / 0.960 / 0.846 / 0.900 / 0.9080 / 0.9805` | `0.5166` *(0.5210)* / `0.4248` / `0.5381` / `1.005` | `0.715 / 0.694 / 0.645 / 0.600 / 0.621 / 0.7681 / 0.6968` |
| **`P3`** | `0.7145` *(0.6140)* / `0.7519` / `1.041` | `0.882 / 0.867 / 0.970 / 0.888 / 0.927 / 0.9473 / 0.9899` | **`0.5582`** *(**0.5593**)* / **`0.4488`** / **`0.5789`** / **`0.921`** | **`0.729 / 0.704 / 0.675`** / `0.591 / 0.630 / `**`0.7859 / 0.7262`** |
| **`P4`** | `0.7281` *(0.6306)* / **`0.7719`** / `1.052` | `0.876 / `**`0.879 / 0.977`** / `0.874 / 0.923 / `**`0.9551 / 0.9915`** | `0.5277` *(0.5377)* / `0.4216` / `0.5408` / `0.922` | `0.715 / 0.700 / 0.638 / `**`0.628 / 0.633`** / `0.7765 / 0.7108` |

- **Statistically significant 4,000-resample paired bootstrap 95% CIs:**
  - **`P3 - P1` (`binding_groove` 87 + 13 rim vs `groove_core` 72):** **`ΔIC50_II = +0.0315 [+0.0090, +0.0548]` (`p = 0.0045`)**, cutting Class II `RMSE` by `-0.120` (`1.041 → 0.921`) and lifting cross-species `+1.93 pp` (`0.9077 → 0.9270`).
  - **`P3 - R7` (EM energy on `87 + 13 rim`):** **`ΔIC50_II = +0.0348 [+0.0147, +0.0555]` (`p = 0.0005`)**, lifting `Half-Life (II)` `+0.114 → +0.308` (`Pearson 0.556`) and `Half-Life (I)` `97.2% → 117.9%`.
  - **`P4 - P3` (lean encoder vs full contextual MHC encoder):** **`ΔIC50_II = -0.0306 [-0.0554, -0.0067]` (`p = 0.0160`)**, alongside `-8.3 pp` on zero-shot Chicken Class II (`0.927 → 0.844`), `-11.9 pp` on `CD8+ Multimer` (`0.611 → 0.492`), and `-10.6 pp` on `Half-Life (I)` (`117.9% → 107.3%`).
  - **`P2 - P1` (pinned binder entropy on BOTH classes):** **`ΔIC50_I = -0.0465 [-0.0780, -0.0179]` (`p < 0.0005`)** while jumping Class II `1:99` (`75.0% → 84.6%`), `1:999 II` (`51.7% → 58.6%`), and unseen VAL register agreement (`86.1% → 87.7%`, `top1_p 0.693 → 0.781`).

## 4. Key Scientific Takeaways & Next Decision (Tier-2 `4 × 3,000` Steps)

1. **`open_p` & groove-closure collapse 100% solved (`0.0000` Class I vs `1.0000` Class II across all 4 arms):** Every arm locked Class I `kappa = 14–33` (`0.00–0.03` aa overhang vs `R5`'s `2.7` aa leak) and Class II `kappa = 0.0` (exact 9-mer core, `11.0` open flanks). However, dropping `e_geom` completely from `boltzmann_fe` let Class I bulge stiffness (`gamma_long`) decay to `~0.000`; **fix for Tier 2:** use **detached-geometry Boltzmann free energy** (`-(1/sg(β)) logsumexp(-sg(β) * (e_pocket - 0.25 * sg(e_geom)))`), keeping both `R5`'s exact thermodynamic minimum + Class I bulge penalty AND exact `0.0` gradient leak into `kappa`/`beta`.
2. **`binding_groove` (87 aa) + 13-slot recognition rim (`P3`) wins on Class II binding, Class II stability, Multimer, and Cross-Species (`p = 0.0045` vs `P1`, `p = 0.0005` vs `R7`):** Set new all-time pure-track records on `IC50 II` (`71.8%`, `RMSE 0.921`, `fluor 0.843`), `Half-Life (II, n=28)` (`+0.308 / Pearson 0.556`), Cattle (`0.959`), Zero-Shot Chicken Class II (`PPV 0.615`), and `CD8+ Multimer` (`0.611`).
3. **Gate pinned binder register entropy strictly to open grooves (`open_prob >= 0.5`):** Captures `P2`'s `+9.6 pp` `1:99 II` / `+6.9 pp` `1:999 II` / `87.7%` register gain with zero Class I `IC50` tax (`p < 0.0005` in `P2 - P1`).
4. **Discard `use_lean_aligned_encoder=True` (`P4`):** Removing contextual MHC groove states hurt `IC50 II` (`p = 0.016`), zero-shot avian generalization (`-8.3 pp`), `CD8+ Multimer` (`-11.9 pp`), and `Half-Life (I)` (`-10.6 pp`).
5. **Promote to Tier-2 `Detailed` (`4 × 3,000` steps on Modal `H100!` using our `4.5×–5×` speedup `192d541f`):** See [2026-12-24_v9-tier2-3k-pure-ic50ii-and-open-physics.md](../agents/claude/plans/2026-12-24_v9-tier2-3k-pure-ic50ii-and-open-physics.md).

## 5. Artifacts
- Harvested results, `summary_P1_P4.{csv,json}`, `register_accuracy_P1_P4.json`, `forensics_bootstrap_P1_P4.json`, and `0.51 MB` per-example `val_predictions.npz` archives: `experiments/2026-12-23_2000_antigravity_v9-pure-em-register-and-lean-encoder/results/`
- Modal checkpoints (`presto-checkpoints` volume):
  - `P1`: `ap-GudqYO6lusEyNLPh0hlh5h` -> `/runplz/b49d90f4886748229579ef320811dd66/P1_em_boltz_core72_s42__M_5.3M__s42__e7a95498/`
  - `P2`: `ap-8aLiQS19naroFT5oaounZn` -> `/runplz/ce53e3cc28f4444184f17ddb628eb5e5/P2_em_boltz_pinned_ent_s42__M_5.3M__s42__f4113f7a/`
  - `P3`: `ap-NonApplZAbP0E9ych6LPQy` -> `/runplz/a3f664aa37e34d33bbeab281955c15be/P3_em_boltz_bg87_rim13_s42__M_5.3M__s42__ed9bd494/`
  - `P4`: `ap-CsArjHHYqv9YY5CYTdV8Cx` -> `/runplz/7f6a484c5bd44eb28afd62c2dfc9e4b9/P4_lean_encoder_bg87_s42__M_5.3M__s42__16f30812/`
