# Presto V9 Tier-2 Detailed Validation (`4 × 3,000` Steps, Modal `H100!`): Pure Synthesis, Class II IC50 Gradient-Flow & Open-Groove Physics (`T1`–`T4`)

- **Experiment ID:** `2026-12-24_0105_antigravity_v9-tier2-3k-pure-ic50ii-and-open-physics`
- **Date:** 2026-12-24
- **Agent / Model:** Antigravity (`claude`)
- **Spec:** [2026-12-24_v9-tier2-3k-pure-ic50ii-and-open-physics.md](../agents/claude/plans/2026-12-24_v9-tier2-3k-pure-ic50ii-and-open-physics.md)
- **Tier:** Tier 2 — Detailed Validation (`M_5.3M` `11.73M–12.70M` params, **`3,000` steps**, `eval_every_steps=500`, `bs=512`, `seed=42`, Modal **`H100!`**, running on our `4.5×–5×` `H100!` accelerated engine `192d541f+`)
- **Hardware Contract:** Requested `PRESTO_MODAL_GPU=H100!` (`NVIDIA H100 80GB HBM3`, `79.19 GB`)
- **Dataset & Embargo Contract (LOCKED):**
  - Hitlist `v13` (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), `mhcseqs==2.63.0`
  - **100% pure wet-lab (ZERO external teachers, ZERO inference sidecars, ZERO `run_id` tables)**
  - Canonical `TEST` strictly sealed (**`test_accessed = False`**); held-out `VAL` (`500..3000` every `500` steps + rolling-3 median `2000/2500/3000`) + `1:999` + unseen-study RT + cross-species (Cattle, Zero-shot Chicken Class II `BLB`, Pig) + PDB/VAL register accuracy + per-example `val_predictions.npz` + 4,000-resample paired bootstrap 95% CIs.
- **Reproducibility Bundle:** [reproduce/launch.sh](reproduce/launch.sh) · [reproduce/launch.json](reproduce/launch.json) · [reproduce/source/run_modal_v9_tier2_3k.py](reproduce/source/run_modal_v9_tier2_3k.py)

## Tested 4-Arm Ladder (`T1` → `T2` → `T3` → `T4`, `3,000` Steps, `seed=42`)

| Arm | Run Name | Groove Tier | Single-Step Attribution |
|---|---|---|---|
| **`T1`** | `T1_pure_core72_detgeom_3k_s42` | `groove_core` (72 aa) | Top-2 proven pure baseline #1: detached-geom Boltzmann free energy + open-only pinned binder entropy (`0.020`, `@35%`) |
| **`T2`** | `T2_pure_bg87_rim13_detgeom_3k_s42` | `binding_groove` (87 aa) + 13-slot rim | Top-2 proven pure baseline #2: exact 1-factor `binding_groove` 87 + 13-slot recognition rim vs `T1` |
| **`T3`** | `T3_ic50ii_gradflow_allelediff_3k_s42` | `binding_groove` (87 aa) + 13-slot rim | **Novel Direction 1 vs `T2` (Supervision):** Split `affinity_i`/`affinity_ii` FAMO + `tobit_beta_nll=0.85` + zero-RAM `ArrowQuantAlleleDiffSampler` (`24` Cls II + `12` Cls I exact same-peptide cross-allele pairs/step, `w=0.25`) + exogenous Class II allele-block sampling (`block=4`, `p=0.70`) |
| **`T4`** | `T4_full_synth_open_physics_3k_s42` | `binding_groove` (87 aa) + 13-slot rim | **Novel Direction 2 vs `T3` (Open-Groove Physics):** `T3` + openness-gated `direct_pocket_bilinear` (`rank=32`, closed vs open 9-slot energy weights + zero-at-overhang-0 direct PFR energy) + `topology_split_presentation=True` + openness-gated `half_life_fluor` (`topology_gated_stab_offset=True`) |

## Results

*Status: All 4 arms LIVE on Modal `H100!` (`NVIDIA H100 80GB HBM3`, `79.19 GB`, commit `1d18f2f9`): `T1` (`ap-w4gd3FDrAXqvREqS1tTlTs`, `3.48 s/step` @150, `25.6 GB` VRAM, `micro_batches=1`, `wait=0.0ms`), `T2` (`ap-LxYg3WvceERGR9YPYUyniJ`, `4.19 s/step` @75, `26.7 GB` VRAM), `T3` (`ap-38t18TNkGTWnmUHDxuQCMc`, `5.11 s/step` @25, `25.2 GB` VRAM, `36` cross-allele diff pairs/step), and `T4` (`ap-3gHJ4tegh4EL72tBTLrMWt`, `12.32M` params, `31,619` Class II / `107,399` Class I cross-allele pairs indexed, Step 1 active). Step `500..3000` trajectories, last-3 rolling medians, `Half-Life (I & II)`, PDB/VAL register accuracy, cross-species, per-example `.npz`, and 4,000-resample paired bootstrap CIs will be populated on closeout.*
