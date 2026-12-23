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

## Status
- Launched on Modal `H100!`. Metrics, per-example `.npz` prediction dumps, paired bootstrap 95% CIs, PDB/unseen-VAL register accuracy, and observed H100 VRAM/runtime will be populated upon completion.
