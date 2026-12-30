# Wave D — Audit-Driven Architectural Directions (`A–D`) on `M1a` Baseline (`12` Arms × `1,000` Steps, Hitlist `v17`, GCP `H100`)

- **Experiment ID:** `2026-12-30_1400_antigravity_v9-wave-d-m1a-directions-abcd-gcp`
- **Date:** 2026-12-30
- **Agent / Model:** Antigravity
- **Spec:** [2026-12-30_wave-d-m1a-directions-abcd-screen.md](../agents/antigravity/plans/2026-12-30_wave-d-m1a-directions-abcd-screen.md)
- **Dataset Contract:** Hitlist `v17` (`schema_version = 10`, `hitlist 2.236.0`, `gs://pirl-presto/shared/inputs/2026-12-30_v17-schema10/inputs.tar`, `sha256 = f4f242e8...`), `test_accessed = False` (canonical `TEST`, `zero_shot_ptm_holdout`, and UNC NUT strictly sealed).
- **Hardware & Remote Eval Contract:** `12 × (1× NVIDIA H100 80GB HBM3)` (`a3-highgpu-1g`, GCP `FLEX_START`, `us-central1-c/a/b`, `max-run-duration = 25200s` / 7h, `DELETE` on termination). Every VM automatically runs `scripts/eval_v16_disjoint_checkpoints.py --device cuda` (~15s) right after Step 1,000 using `gs://pirl-presto/shared/eval_assets/2026-12-30_disjoint-eval-assets.tar.gz` and uploads `disjoint_14panel_eval.json` straight to `gs://pirl-presto` (**ZERO local Mac inference**).

## Anchor (`D0` = Exact `M1a`) & Single-Factor Arms (`12` Arms × `1,000` Steps × `bs=4096`)

| Arm | Direction | Exact Diff vs. `D0` (`M1a`) |
|---|---|---|
| **`D0`** | Anchor (`M1a`) | *(none — exact `M1a` baseline: `G1 + P3 + P4 + RoPE`, `M_5.3M`, `lr=5.5e-4`, `aux_every=1`, `dropout=0.10`)* |
| **`D_A1`** | Dir A (Idea 18) | `--discrete-terminus-mode class1` (isolated discrete `d_N`/`d_C`/`len` tables in Class I binding ONLY, no `M1b` extra SA) |
| **`D_A2`** | Dir A (Idea 18) | `--discrete-terminus-mode class1_and_ms` (`D_A1` + discrete `b/y`-offset tables in `ms_backbone` + `P1..P3`/`PΩ-2..PΩ` processing slots) |
| **`D_B1`** | Dir B (Idea 19) | `--size-preset L_15M --lr 4.5e-4` (`d=384`, 6L width control with dedicated `ms_backbone`) |
| **`D_B2`** | Dir B (Idea 19) | `--size-preset L_15M --lr 4.5e-4 --ms-encoder-mode shared_rope_adapter` (`d=384` shared pure-RoPE stem → 2L `DualTerminus` MS adapter, all grads live) |
| **`D_B3`** | Dir B (Idea 19) | `--size-preset L_15M --lr 4.5e-4 --ms-encoder-mode shared_rope_adapter_detach_fly` (`D_B2` with flyability/intensity/bulk grads detached before shared stem; only `RT`/`IM` flow into shared stem) |
| **`D_C1a`** | Dir C (Idea 20) | `--groove-3d-contact-bias` (static PDB 3D Cβ coordinates & Cβ–pocket RBF distance bias across 7 Class I/II complexes in `softpocket` & `PFRGrooveRimAttention`) |
| **`D_C1b`** | Dir C (Idea 20) | `--groove-3d-contact-bias --groove-cross-layers 2` (`D_C1a` + 2-layer Pre-LN QK-Norm 3D-distance-biased cross-chain groove Transformer) |
| **`D_C2a`** | Dir C (Idea 20) | `--use-qk-norm --use-rmsnorm --dropout 0.02` (per-head QK-Norm + RMSNorm + low backbone dropout keeping modality dropouts intact) |
| **`D_C2b`** | Dir C (Idea 20) | `--use-qk-norm --use-rmsnorm --dropout 0.02 --conformer-kernel-size 3` (`D_C2a` + pad-masked `Conformer k=3`) |
| **`D_D1`** | Dir D (Idea 21) | `--tcr-pep-surface-mode core_rel_surface` (`tcr_pep_proj` non-zero `std=0.05` init + Stage-5 core-relative `P4–P8`/bulge surface into unpaired T-cell heads, `100%` detached upstream) |
| **`D_D2`** | Dir D (Idea 21) | `--tcr-pep-surface-mode core_rel_surface_physchem` (`D_D1` + 12-dim biophysical descriptors pooled over TCR bulge, core, and flanking rims) |

## Reproducibility
- Dry-run preflight: `./reproduce/launch.sh`
- Launch all 12 arms on GCP Flex-Start H100s: `./reproduce/launch.sh --launch`
- Status: **LAUNCHING** (results & 14-panel `% of External SoTA` comparison will be filled here upon completion).
