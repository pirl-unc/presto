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
- Status: **COMPLETED (`12/12` arms finished on GCP H100s, `0` stray VMs remaining, `test_accessed = False`)**

## Held-Out Results (`1,000` Steps, Mutually-Disjoint 12-Panel `% of External SoTA` + Codex 676 Class II)

| Arm | Params | Mean-12 %SoTA | Med %SoTA | Elut-4 | SA-I | MA-I | SA-II | MA-II | Radio BA | Fluor BA | Td50 | TC-5 | `#289` ρ | Codex-676 WA / Pool / Opt | PDB-102 | Causality | Wall (h) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **`D_B2`** (shared RoPE stem → MS adapter, all grads) | 39.7M | **96.3%** | 93.4% | **76.6%** | 91.3% | 76.3% | 88.9% | **50.0%** | 99.1% | 142.0% | **150.4%** | 91.6% | 0.4943 | 0.4311 / 0.4816 / 0.3847 | 99.0% | 8/11 | 5.47 |
| **`D_C2b`** (QK-Norm+RMSNorm+drop=0.02+Conformer k=3) | 17.0M | **96.2%** | 88.9% | 74.4% | 86.2% | **86.5%** | 80.5% | 44.4% | 102.8% | **164.2%** | 139.4% | 90.0% | **0.5300** | 0.4882 / 0.4990 / **0.4456** | 99.0% | 9/11 | **4.51** |
| **`D_C2a`** (QK-Norm+RMSNorm+drop=0.02) | 16.2M | **94.7%** | 93.0% | 71.3% | 91.6% | 79.7% | 86.1% | 27.8% | 100.3% | 148.7% | 141.8% | **92.1%** | 0.4991 | 0.4737 / 0.4747 / 0.3976 | **100.0%** | 8/11 | 4.53 |
| **`D_C1a`** (3D PDB Cβ contact distance bias) | 16.2M | **93.5%** | 93.5% | 71.5% | 80.5% | 69.5% | **91.7%** | 44.4% | 100.5% | 144.8% | 135.6% | 91.1% | 0.4994 | 0.4663 / 0.4787 / 0.3931 | 97.1% | **11/11** | 4.53 |
| **`D0`** (`M1a` anchor) | 16.2M | 92.9% | 91.1% | 68.9% | 89.0% | 72.9% | 80.5% | 33.3% | **104.8%** | 158.0% | 130.2% | 89.2% | 0.5205 | 0.4574 / 0.4967 / 0.4230 | **100.0%** | 10/11 | 4.82 |
| **`D_D1`** (`core_rel_surface`) | 16.3M | 92.8% | 90.7% | 68.5% | 89.8% | 72.9% | 77.8% | 33.3% | 101.5% | 145.4% | 140.8% | 90.4% | 0.5134 | 0.4854 / 0.4869 / 0.3940 | 98.0% | 8/11 | 4.63 |
| **`D_D2`** (`core_rel_surface_physchem`) | 16.3M | 92.7% | 87.2% | 67.3% | 84.9% | 67.8% | 83.3% | 33.3% | 102.3% | 150.3% | 140.5% | 89.9% | 0.4710 | 0.4439 / 0.4932 / 0.4036 | 98.0% | 9/11 | 5.49 |
| **`D_C1b`** (`D_C1a` + 2L groove cross-SA) | 18.0M | 92.5% | 91.0% | 67.6% | 84.1% | 69.5% | 77.8% | 38.9% | 103.9% | 138.3% | 142.9% | 90.9% | 0.5045 | 0.4703 / 0.4792 / 0.3764 | **100.0%** | 10/11 | 4.54 |
| **`D_B1`** (`L_15M` `d=384` dedicated MS control) | 39.8M | 92.3% | **96.3%** | 66.6% | **94.1%** | 69.5% | 80.5% | 22.2% | 101.8% | 143.4% | 135.4% | 92.0% | 0.4909 | 0.4807 / 0.4803 / 0.3857 | 97.1% | 10/11 | 5.62 |
| **`D_A1`** (`discrete_terminus=class1`) | 16.2M | 92.0% | 90.3% | 69.3% | 81.9% | 72.9% | 83.3% | 38.9% | 104.5% | 148.2% | 125.6% | 89.7% | 0.4789 | 0.4871 / 0.4975 / 0.3971 | 99.0% | 10/11 | 4.65 |
| **`D_A2`** (`discrete_terminus=class1_and_ms`) | 16.4M | 91.9% | 87.4% | 63.4% | 86.2% | 64.4% | 69.5% | 33.3% | 103.9% | 161.8% | 142.1% | 88.3% | 0.5276 | 0.4577 / 0.5000 / 0.4252 | 97.1% | 10/11 | 4.68 |
| **`D_B3`** (`D_B2`, flyability grads detached) | 39.7M | 91.6% | 89.3% | 67.5% | 83.6% | 78.0% | 80.5% | 27.8% | 99.1% | 145.4% | 134.8% | 90.0% | 0.4880 | **0.5071 / 0.5081** / 0.3963 | 99.0% | 10/11 | 5.78 |

### Key Takeaways & Decisions
1. **Direction C (`D_C2b`: `QK-Norm + RMSNorm + dropout=0.02 + Conformer k=3`) is the cleanest compact breakout winner (`+3.3 pp` Mean-12, faster than anchor!):** Both `QK-Norm/RMSNorm/low-drop` (`D_C2a`: `92.9% → 94.7%`, `+1.8 pp`) and `Conformer k=3` (`94.7% → 96.2%`, `+1.5 pp` more) stack additively while sweeping MA-I (`86.5%`, `+13.6 pp`), Fluor BA (`164.2%`), `#289` (`0.5300`), and Codex Optical (`0.4456`) in only `4.51h`.
2. **Direction B (`D_B2` vs `D_B1`): Width-scaled (`d=384`) shared pure-RoPE peptide stem → branched MS adapter decisively beats a dedicated `d=384` MS encoder (`96.3%` vs `92.3%` Mean, `+4.0 pp`; `76.6%` vs `66.6%` Elut-4, `+10.0 pp`; `150.4%` Td50 `#1`).** Detaching flyability (`D_B3`) lifts Codex-676 WA to `#1` (`0.5071`) and fixes `flank_missingness_no_shortcut` (`10/11` vs `8/11`), trading off Elut-4 (`67.5%` vs `76.6%`); testing `D_B2` (un-detached) alongside `D_B3` on `v19` + `F3` (`M3b+M2b_bag`) + `D_C2b` is a clear high-ROI follow-up.
3. **Direction C (`D_C1a`: static 3D PDB Cβ contact distance bias) wins Class II SA elution (`91.7%`, `+11.2 pp`) and is the ONLY arm passing `11/11` Biological Causality (`+0.6 pp` Mean).** Adding 2-layer cross-chain groove SA (`D_C1b`) reverted Elut-4 (`67.6%`), so keep `D_C1a` (`groove_cross_layers=1`).
4. **Directions A (`D_A1`/`D_A2`) and D (`D_D1`/`D_D2`) are neutral overall (`91.9–92.8%`)** despite localized lifts (`D_D1` Codex WA `0.4854`, `D_A2` Td50 `142.1%`) — not worth default promotion on their own.
5. **Artifacts:** Local results in `results/<arm>/{disjoint_14panel_eval.json,summary.json,val_trajectory.jsonl}`; full checkpoints in `gs://pirl-presto/runs/2026-12-30_1400_antigravity_v9-wave-d-m1a-directions-abcd-gcp/arms/`.
