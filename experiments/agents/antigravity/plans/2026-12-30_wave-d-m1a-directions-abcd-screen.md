# Wave D — Audit-Driven Architectural Directions (`A–D`) on `M1a` Baseline (`12` Arms × `1,000` Steps, Hitlist `v17`, GCP `H100`)

- **Date:** 2026-12-30
- **Author / Agent:** Antigravity
- **Experiment ID (Target):** `2026-12-30_1400_antigravity_v9-wave-d-m1a-directions-abcd-gcp`
- **Dataset Contract:** **Hitlist `v17` (`schema_version = 10`, `hitlist 2.236.0`)** staged at `gs://pirl-presto/shared/inputs/2026-12-30_v17-schema10/inputs.tar` (`sha256 = f4f242e8...`), `test_accessed = False` (canonical `TEST`, `zero_shot_ptm_holdout`, and UNC NUT strictly sealed).
- **Hardware & Remote Eval Contract:** `1× NVIDIA H100 80GB HBM3` (`a3-highgpu-1g`, GCP `FLEX_START`, `us-central1-c/a/b`, BF16, `torch.compile`, `--disable-cudnn-sdpa`, 100-step GCS auto-resume, hard `max-run-duration` + `DELETE`). Every VM automatically runs `scripts/eval_v16_disjoint_checkpoints.py --device cuda` (~15s) right after Step 1,000 using `gs://pirl-presto/shared/eval_assets/2026-12-30_disjoint-eval-assets.tar.gz` and uploads `disjoint_14panel_eval.json` straight to `gs://pirl-presto` (**ZERO local Mac inference**).

---

## 1. Anchor (`D0` = Exact `M1a`) & Single-Factor Arm Matrix (`12` Arms)

**Anchor `D0` (`M1a` Exact Baseline):**
`G1` (`sliding_softpocket_fixed`, `M_5.3M`, `d=256`, `n_layers=4`, `d_ff=1024`), `--sequence-pos-encoding rope`, `--register-preserving-presentation`, `--core-relative-recognition`, `bs=4096`, `50:1` Shared-Bank, `langmuir_occupancy`, `MSAssayLayer`, `--separate-nk-head`, `lr=5.5e-4`, `wsd_decay_frac=0.35`, `aux_every_k_steps=1`, `dropout=0.10`, `1,000` steps on `v17`.

| Direction | Arm | Exact Single-Factor Diff vs. `D0` (`M1a`) | Code Mechanism & Invariance Guarantee |
|---|---|---|---|
| Anchor | **`D0`** | *(none — exact `M1a` baseline)* | Same-commit reproducibility anchor (`99.4%` 0-flank / `97.8%` +flank Mean-14, `101.1%` Median-14). |
| **Dir A (Idea 18):** Head-Scoped Discrete `d_N`/`d_C`/`len` Tables | **`D_A1`** | `--discrete-terminus-mode class1` | Enables `discrete_closed_slots=True` (`d_N 0..5,6+`, `d_C 0..5,6+`, `len <8..15+`) strictly inside `q0_sliding_head.dual_term_enc` (exact `0.0` on open Class II) **WITHOUT** `M1b`'s extra `pep_closed_early_sa` block. |
| *(2 variants)* | **`D_A2`** | `--discrete-terminus-mode class1_and_ms` | `D_A1` + enables `discrete_closed_slots=True` inside `ms_backbone.dual_term_enc` (`b1..b6+`, `y1..y6+`, length) + lightweight discrete `d_N(0..2)` / `d_C(0..2)` AA terminus embeddings in processing boundary projections. |
| **Dir B (Idea 19):** Width-Scaled (`d=384`) Shared Pure-RoPE Stem → Branched `DualTerminus` MS Adapter | **`D_B1`** | `--size-preset L_15M --lr 4.5e-4` | Pure capacity control (`d=384`, `n_layers=6`, `d_ff=1536`) with **dedicated** `ms_backbone`. |
| *(3 variants)* | **`D_B2`** | `--size-preset L_15M --lr 4.5e-4 --ms-encoder-mode shared_rope_adapter` | Shared 6-layer `d=384` **pure-RoPE** `self.encoder` (100% shift-equivariant for Class II) → branches into a 2-layer `DualTerminus` MS adapter (`ms_adapter`); all MS + immune gradients flow into the shared stem. |
| | **`D_B3`** | `--size-preset L_15M --lr 4.5e-4 --ms-encoder-mode shared_rope_adapter_detach_fly` | Identical to `D_B2`, except MS flyability/detection/intensity/bulk-digest paths call `ms_adapter(states.detach())` while clean physical **RT** & **TIMS IM** call `ms_adapter(states)` (exact `0.0` flyability gradient into shared immune stem!). |
| **Dir C (Idea 20):** 3D PDB Pocket Contact Bias + Transformer Hygiene | **`D_C1a`** | `--groove-3d-contact-bias` | Loads verified static 3D PDB Cβ coordinates & Cβ–pocket distances (`data/imgt_groove_3d_template.json`, 7 high-res Class I/II complexes across HLA-A/B/DR/DQ/DP); injects 8-center Gaussian RBF (`3.5–18 Å`) bias into `softpocket` `core_groove_gate` (closed Class I `P1..P9`, open Class II `P1..P9`) and `PFRGrooveRimAttention` (`P-2/P-1`, `P10/P11`), and upgrades `build_imgt_groove_coords` to real 3D PDB coordinates. |
| *(4 variants)* | **`D_C1b`** | `--groove-3d-contact-bias --groove-cross-layers 2` | `D_C1a` + upgrades single bare `groove_cross_sa` to a **2-layer Pre-LN 3D-Distance-Biased Cross-Chain Groove Transformer** (QK-Norm + SwiGLU FFN + pairwise inter-slot 3D distance RBF attention bias `D_groove[k1, k2]`). |
| | **`D_C2a`** | `--use-qk-norm --use-rmsnorm --dropout 0.02` | Per-head `RMSNorm` on `q`/`k` + `RMSNorm` layer norms across `RoPESelfAttentionBlock` & `PFRGrooveRimAttention`, with low backbone dropout (`0.02`, keeping `flank_dropout=0.25` & `groove_topology_dropout=0.15` intact). |
| | **`D_C2b`** | `--use-qk-norm --use-rmsnorm --dropout 0.02 --conformer-kernel-size 3` | `D_C2a` + pad-masked `ConformerConvModule(k=3)` inside `SequenceEncoder` (RoPE + QK-Norm + RMSNorm + SwiGLU + Conformer `k=3`). |
| **Dir D (Idea 21):** Unpaired T-Cell Surface Exposure | **`D_D1`** | `--tcr-pep-surface-mode core_rel_surface` | Fixes `tcr_pep_proj` exact zero-init (`std=0.05`) + adds core-relative `P4–P8`/bulge TCR-facing peptide surface pooling over detached `h_pep` + dedicated Stage-5 AA embeddings directly into exogenous & endogenous unpaired T-cell heads (`100%` `detach_q5_upstream`-isolated). |
| *(2 variants)* | **`D_D2`** | `--tcr-pep-surface-mode core_rel_surface_physchem` | `D_D1` + explicit 12-dim biophysical amino-acid descriptors (hydropathy, aromaticity, volume, polarity, HBD/HBA, charge pH 7.4/5.5, Pro, Gly, Cys, bulky hydrophobic) pooled over TCR-facing bulge (`P4–P8`+Bulge), core (`P1–P9`), and flanking rims (`P-2..P-1, P10..P11`). |

---

## 2. Mandatory Unit Tests & Verification Gates (Before Any GCP Launch)

1. **Exact backward-compatibility:** Every new flag defaults to off (`discrete_terminus_mode="none"`, `ms_encoder_mode="default"`, `groove_3d_contact_bias=False`, `groove_cross_layers=1`, `use_qk_norm=False`, `use_rmsnorm=False`, `tcr_pep_surface_mode="default"`), leaving `D0` (`M1a`) and all existing checkpoints 100% bit-compatible.
2. **Invariance & gradient-routing unit tests (`tests/test_wave_d_directions_abcd.py`):**
   - **Dir A:** Exact `0.0` Class II terminus shift under `D_A1`/`D_A2`, non-zero Class I `d_N`/`d_C`/`len` sensitivity, non-zero `ms_backbone` `d_N`/`d_C` sensitivity under `D_A2`.
   - **Dir B:** Exact `<1e-5` collated-vs-uncollated parity across BOTH `forward_batch` and `forward_peptide_ms_batch`; `D_B2` propagates both `rt`/`im` and `ms_det` gradients into `self.encoder`; **`D_B3` propagates `rt`/`im` into `self.encoder` while producing EXACT `0.0` `ms_det`/`bulk_observation` gradient in `self.encoder` and non-zero gradients in `self.ms_adapter`**!
   - **Dir C:** Exact 3D PDB JSON loading + `87/87` `binding_groove` coverage + finite gradients into 3D RBF bias & 2-layer 3D groove transformer + `QK-Norm`/`RMSNorm`/`Conformer` padding invariance (`<1e-5`) and training-after-inference gradient safety.
   - **Dir D:** Non-zero Step-1 gradient into `tcr_pep_attn` (proving zero-init deadlock is broken!) + **EXACT `0.0` gradient leak into Stage 0/1 binding/sequence encoders under `detach_q5_upstream=True`** + non-zero physicochemical sensitivity under `D_D2`.
3. **Full Repo Quality Gates:** `./lint.sh` (`ruff check`, `ruff format --check`, `ty check --error-on-warning`), `tests/test_packaging.py`, targeted + existing regression tests, and dry-run preflight of all 12 arm CLI flags before launching GCP H100s.
