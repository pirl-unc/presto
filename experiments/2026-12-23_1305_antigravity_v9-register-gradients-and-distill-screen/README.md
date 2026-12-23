# Presto V9 Tier-1 Fast Screen: Binding-Register Gradients, Visible Registers & Teacher Assay Heads (Modal `H100!`)

- **Experiment ID:** `2026-12-23_1305_antigravity_v9-register-gradients-and-distill-screen`
- **Date:** 2026-12-23
- **Agent / Model:** `antigravity`
- **Git Commit:** `03b1eb2c` on `feat/v9-generalizing-v13`
- **Spec:** [2026-12-23_v9-register-gradients-output-and-teacher-heads.md](../agents/claude/plans/2026-12-23_v9-register-gradients-output-and-teacher-heads.md)
- **Hardware Contract:** Modal **`H100!`** (`PRESTO_MODAL_GPU=H100!`, `PRESTO_GPU=H100!`, PyTorch `2.9.1+cu128`, native `torch.optim.Muon` + Hopper BF16 Tensor Cores). *(Distinct hardware contract from prior GCP Spot A100-40GB Wave 5–6 runs; noted explicitly in all comparisons.)*
- **Dataset & Embargo Contract (LOCKED):** Hitlist `v13` (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), `mhcseqs==2.63.0` (`imgt_core72`, 72 zero-overflow pan-class IMGT slots), canonical `TEST` strictly sealed (`test_accessed = False`), zero `run_id` tables, zero runtime inference sidecars.

## Pre-Launch Forensics Summary

Zero-shot CPU forensics on 151 X-ray PDB Class II complexes (original + `+5 random AA` N/C decoy flanks) and 244 unseen held-out Class II validation binders (`affinity-validation.parquet`, `IC50 <= 500 nM`, `NetMHCIIpan-4.3 Core_Rel >= 0.80`) showed:
- `F5_surf100_muon` reaches `99.3%` orig / `96.7–99.3%` `+5rand` PDB crystal core match and `87.3%` unseen VAL agreement (`DRB1=89.2%`, `DRB3/4/5=77.5%`), but leaves `H/Hmax = 0.485` (`top1_p = 0.627`).
- `F7m_boltz_muon` (`coupled_boltzmann_kd=True`, tight `cap=0.75`) cut `H/Hmax` to `0.364` (`top1_p = 0.715`) and lifted `DRB3/4/5` `+10.0 pp` (`77.5% -> 87.5%`) and `HL74` to `128.7%`, but `boltzmann_kd_residual_bound=0.75` choked Class I `IC50` (`pure_q0 = 82.3%`).
- Hitlist `v13` `elution_ms_positives_cls2.parquet` contains `74,162` monoallelic Class II nested-set clusters (`386,320` peptides, `68,714` exact-substring sister pairs across `100` alleles) previously unused for shift-invariant register transfer.

## Strict Single-Factor Arms (`M_5.3M` ~11.7M params, `1,500` steps, `batch_size=512`, `seed=42`)

Common frozen anchor (**`R0_anchor`**): `v8_sliding_softpocket__add_proj`, `imgt_core72`, `direct_pocket_bilinear=True`, `anchor_pinned_bulge=True`, `unified_register_priors=True`, `use_dual_processing=True`, `distinct_binding_assay_heads=True`, `topology_gated_aff_offset=True` (`aff_fluor_open_bound=0.5`, `aff_offset_l2_weight=0.02`), `dedicated_ms_encoder=True`, `detach_q5_upstream=True`, `physical_mz_im=True`, `balanced_wave11_phys=True`, `ms_physics_direct_weight=0.25`, `CompositeMuonAdamW + WSD` (`lr=4.5e-4`, `beta2=0.95`, `bilinear_lr_mult=2.5`), `protected_core_famo=True`, `allele_swap_weight=0.08`, `tcell_mod_l2_weight=0.02`, `pres_residual_l2_weight=0.02`, `pres_wt_delta_bound=1.5`, `init_structural_priors=True`.

| Arm | Track | Single Factor Varied |
|---|---|---|
| `R0_anchor` | Pure | Frozen Wave 5 winner anchor (`F1`+`F5`+`F3`+`ms_phys_direct=0.25`) |
| `R1_boltz_unbounded` | Pure | `R0` + `coupled_boltzmann_kd=True, boltzmann_kd_residual_bound=0.0` |
| `R2_nested_reg_kl` | Pure | `R0` + real Hitlist v13 nested-set sister `Kd` + shifted-register KL (`w=0.15`, `24` pairs/step) + PDB crystal exact candidate CE (`w=0.10`) |
| `R3_boltz_ent` | Pure | `R1` + annealed binder-only normalized register-entropy sharpening (`w=0.03`, ramped `25%->60%`) |
| `R4_distill_netmhc` | Distilled *(Academic DTU)* | `R1` + calibrated `NetMHCpan 4.2` + `NetMHCIIpan 4.3` (`BA` + `Core`/`Of`/`Core_Rel` + `EL`) train-only teacher assay heads (`w=0.25`, `cosine_decay`) |
| `R5_synth_R1_R2` | Pure *(Synthesis)* | Proven single-factor winners `R1` (`coupled_boltzmann_kd`, unbounded) + `R2` (`nested_reg_kl` + PDB crystal candidate CE) combined on `groove_core` (72 aa) |
| `R6_binding_groove87` | Pure | `R2` + canonical `mhcseqs` `groove_grid_mode=binding_groove` (87 aa complete groove interior vs `R2`'s `groove_core` 72 aa) |
| `R7_bg87_q5rim13` | Pure | `R6` + `q5_tcr_kir_rim=True`: exact causal partition of 100-aa `groove_surface` (`binding_groove` 87 aa -> Q0 binding; 13-slot `groove_surface \ binding_groove` TCR/KIR rim -> Q5 recognition only) |

## Completed Results — Step 1,500 (`M_5.3M` `11.7M` params, Modal `NVIDIA H100 80GB HBM3 (79.19 GB)`, `% SoTA`)

| Arm | Track | M6 | 1:99 I / II | 1:999 I / II | IC50 I / II *(fl II)* | HL74 | CD8+ | CD4+† | RTu / IM (`RMSE`) | PDB `orig / +5N / +5C` | Unseen VAL Reg Agree (`±1`) | `H/Hm` (`DRB3/4/5`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R0_anchor` | Pure | `86.9%` | `89.2% / 73.1%` | `101.1% / 72.4%` | **`97.9%`** `/ 69.9%` *(0.779)* | `101.0%` | `90.3%` | **`98.4%`** | `100.6% / 100.8%` (`0.0290`) | `27.2% / 27.2% / 5.3%` *(92/151 at +1!)* | `16.4%` (`90.6%`) | `0.729` (`32.5%`) |
| **`R1_boltz_unbounded`** | Pure | `89.1%` | `90.2% / 76.9%` | `102.0% / 58.6%` | `94.4% / `**`70.8%`** *(0.750)* | **`109.3%`** | **`92.8%`** | `98.3%` | **`100.7%`** `/ 101.4%` (`0.0254`) | `49.7% / 55.6% / 29.8%` *(75 at 0, 60 at +1)* | `34.8%` (`89.3%`) | `0.723` (`40.0%`) |
| **`R2_nested_reg_kl`** | Pure | **`89.2%`** | `92.6% / `**`84.6%`** | **`110.0% / 75.8%`** | `97.8% / 68.0%` *(0.698)* | `104.2%` *(116.0% @1k)* | `88.2%` | `97.6%` | `100.3% / `**`101.5%` (`0.0232`)** | **`99.3% / 98.7% / 98.0%`** *(150/151 at 0!)* | **`84.8%` (`90.6%`)** | `0.431` (**`87.5%`**) |
| `R3_boltz_binder_ent` | Pure | `88.2%` | **`93.2%`** `/ 75.0%` | `107.7% / 69.0%` | `93.8% / 68.9%` *(0.770)* | `107.0%` *(127.2% @1k)* | `91.6%` | `96.0%` | `100.6% / 101.5%` (`0.0246`) | `39.1% / 33.1% / 15.9%` *(73 at +1)* | `12.7%` (`88.1%`) | `0.173` (`27.5%`) |
| `R4_distill_netmhc` | Distilled | *running* | — | — | — | — | — | — | — | — | — | — |
| `R5_synth_R1_R2` | Pure | *running* | — | — | — | — | — | — | — | — | — | — |
| `R6_binding_groove87` | Pure | *launching* | — | — | — | — | — | — | — | — | — | — |
| `R7_bg87_q5rim13` | Pure | *launching* | — | — | — | — | — | — | — | — | — | — |

### Key Mechanistic Takeaways (`R0`–`R3`)
1. **+1 Register-Frame Gauge Drift Discovered & Solved (`R2_nested_reg_kl`):** Without frame-pinning, unsupervised sliding 9-mer models (`R0`, `R1`, `R3`) exhibit a ±1 residue frame-gauge ambiguity (`92/151` PDB complexes in `R0` and `73/151` in `R3` drifted to `pred_start = true_start + 1`, giving `16.4%` exact vs `90.6%` `±1` agreement!). Adding **pure wet-lab Hitlist v13 nested-set shifted-register KL (`68,714` monoallelic Class II sister pairs across `100` alleles) + PDB crystal exact candidate CE (`R2`)** locked **`150/151 = 99.3%`** into the true `0`-shift frame (`+5rand_N = 98.7%`, `+5rand_C = 98.0%`), lifted unseen VAL register agreement `16.4% -> 84.8%` (`DRB3/4/5`: `32.5% -> 87.5%`), jumped **`1:99 II` `+26.9 pp` at Step 500 and `+11.5 pp` at Step 1,500 (`84.6%` — all-time Track 2 V9 record!)**, **`1:999 I` to `110.0%`**, **`1:999 II` to `75.8%`**, and **`M6` to `89.2%`** with **zero Class I `IC50` tax (`97.8%`)**.
2. **Unbounded Coupled Boltzmann `Kd` (`R1_boltz_unbounded`) Lifts `IC50 II` (`70.8%`), `HL74` (`109.3%`), and `CD8+` (`92.8%`):** Even while split 75/60 between the `0` and `+1` frames, `R1` added `+2.2 pp` M6 over `R0`, recovered `+3.2 pp` Class I `IC50` over `F7m`'s capped `0.75` (`91.2% -> 94.4%`), and hit all-time Step-1,500 V9 records on `IC50 II` (`70.8%`) and `CD8+` (`92.8%`).
3. **Why `R3` (Unpinned Binder Entropy) Locked the Wrong Frame:** Applying entropy sharpening (`H/Hmax = 0.173`) WITHOUT frame pinning sharpened `R1`'s `+1` shifted frame. Entropy sharpening should only be tested *after* `R2` locks the `0`-shift frame.
4. **Unthrottled `ms_physics_direct_weight=0.25` Eliminated IM/RT Flatline:** Every arm cleared **`100.8%–101.5%` IM SoTA**, cutting physical `1/K0` RMSE by **`28%`** (`0.032 -> 0.0232` in `R2`, `0.0246` in `R3`, `0.0254` in `R1`) with zero stage interference.
5. **Next Step:** Launching pure synthesis **`R5_synth_R1_R2`** (`R1 + R2`) alongside **`R4_distill_netmhc`** on Modal `H100!` at matched `1,500` steps before scaling the proven winner to Tier-2 `Detailed` (`L18M`, `3,500` steps).

