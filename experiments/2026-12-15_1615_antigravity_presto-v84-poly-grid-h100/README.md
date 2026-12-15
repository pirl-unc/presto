# Presto V8.4 (`poly_grid`) — Local Q0/Q3 Falsification & Full-Scale Modal `H100!` Launch

- **Experiment ID:** `2026-12-15_1615_antigravity_presto-v84-poly-grid-h100`
- **Date:** 2026-12-15
- **Agent / Model:** Antigravity
- **Branch:** `feat/v6-unified-causal-presto`
- **Test Split Policy:** **Canonical `TEST` strictly sealed (`test_accessed = False`).** `use_thymic_tolerance = False`.
- **Reproducibility Bundle:** `reproduce/launch.sh`, `reproduce/launch.json`, `summary.json`, `scripts/bench_v83_q0_falsification.py`.

## 1. Root-Cause Diagnosis Proven Locally

1. **Conserved-Residue `1/180` Softmax Dilution:** Across `pocket_extractor` (`V8.0–V8.2`), `direct_xattn` (`V8.3`), and `pair_contact`, Step-0 within-Class-I allele sensitivity (`z_al_std = 0.0021–0.0050`) was **30–60× smaller** than peptide sensitivity (`0.126–0.139`, ratio `1.6%–3.6%`), because ~85% of MHC groove residues are conserved and get softmax-averaged while the peptide had an additive `p +` residual bypass.
2. **Step-0 `c_pres_phys` Saturation & `shared_film` Gradient Collapse:** Initializing `log10(Kd)` at `0.0` (`1 nM`) inside `F.logsigmoid(-1.5 * (c_kd - 2.70))` attenuated elution gradients into `Q0` by `~60×` at Step 0, while `shared_film`'s `hid_norm(z_n*(1+gamma) + film_beta(e_n))` crushed `grad_binding` and `grad_presentation` by `>100×`.

## 2. Presto V8.4 (`poly_grid`) Architecture Contract (Zero Sidecars, Zero IMGT Tables, Zero Hardcoded 9-Mers)

- **`q0_arch="poly_grid"`:** Continuously resamples any-length `(groove1, groove2)` onto `64` localized continuous structural coordinates (`32` per chain, `σ ≈ 1.5` residues) with unblurred raw-AA residuals, computes direct multi-channel `L_p × 64` bilinear contact energies with **zero peptide-only bypass on Layer 1** (`20×` boost in within-Class-I `kd_al_std`: `0.0050 → 0.0991`, allele/peptide ratio `0.036 → 0.208`), refines across peptide length via Pre-LN self-attention + lightweight local convs `(3, 5, 7)`, and pools with a **pure sequence-only groove-conditioned terminal-anchor gate** (`groove_term_gate_mlp`) + Boltzmann/attention/max sliding-core pooling.
- **`readout_mode="split_linear"` + Calibrated Physical Priors:** Removes shared FiLM FFN cross-endpoint interference; initializes `dissociation_constant` at `2.70` (`500 nM`), `half_life` at `1.50` (`~32 min`), `koff` at `-3.50`, `kon` at `5.00`; keeps bounded `±0.5 tanh` canonical-zero physical & assay modulators.
- **Unsaturated Boltzmann Presentation Anchor:** `c_pres_phys = -kd_slope * (c_kd - kd_center) + c_endog * proc_scale * F.logsigmoid(c_q1)` (full `-1.5` live elution gradient into `Q0` across strong and weak binders alike) + exact additive MS log-odds `c_obs_mu = c_pres_mu + c_ms_mu`.
- **Optimizer (`build_v8_param_groups`):** Zero weight decay on norms/biases/scalars/embeddings, `q0_lr_mult = 1.5`, `scalar_lr_mult = 4.0`.

## 3. Controlled 100-Step Local MPS Falsification (`% of Best External Specialist SoTA`)

Identical real human proteome decoy batches (`bs=16/cls`, `d=128`, `lr=3e-4`, 15-step warmup, seed 42):

| Model | Params | Speed (`ms/st`) | Elut Loss | Part B `1:99` I (`Pres` / `Phys`) | Part B `1:99` II (`Pres`) | `IC50 I radio` (`n=141`) | `IC50 II` (`n=1,170`) | Clean `HL74` (% BigMHC / NMPstab) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`REF_v6_pocket`** (58-slot IMGT + 9-mer) | 1.19M | 4,315 | 0.840 | `0.000` (`0.0%`) / `0.000` | `0.000` (`0.0%`) | `0.195` (`25.0%`) | **`0.343` (`44.1%`)** | `0.278` (`67.8%` / `95.7%`) |
| **`V8.4 poly_grid` (clean)** | 1.89M | **3,586** | **0.686** | **`0.038` (`6.8%`) / `0.025`** | `0.000` (`0.0%`) | **`0.252` (`32.3%`)** | `0.180` (`23.1%`) | **`0.377` (`92.0%` / `130.0%`!)** |
| **`V8.4 poly_grid` (+term gate + `3..13` conv)** | 1.93M | 4,110 | 0.785 | `0.022` (`3.9%`) / `0.020` | **`0.017` (`3.9%`)** | `0.200` (`25.6%`) | `0.241` (`31.0%`) | `0.308` (`75.1%` / `106.1%`) |

**Decision:** Keep the clean, fast `poly_grid` + sequence-only `groove_term_gate_mlp` (dropping the redundant `q0_core_convs` bank and trimming `core_kernels` to `(3, 5, 7)`), and launch full-scale detached Modal `H100!` training (`M_5.3M` 4k steps + `L_15M` 6k steps, Wave 10 full 5 shards + 4-enzyme bulk proteomics + 11-family unified FAMO + AIMD adaptive `micro_cap`).

## 4. Live Detached Modal `H100!` Runs

- **Requested GPU:** `PRESTO_MODAL_GPU=H100!`, `PRESTO_MOUNT_VOLUME=1`, `MODAL_IMAGE_BUILDER_VERSION=2025.06`.
- **Observed Hardware:** `NVIDIA H100 80GB HBM3 (79.19 GB)` on both apps (`Tasks=1`, staged all shards & val suites in `0.5s`, verified Part B `10` Cls I / `8` Cls II alleles).
- **Submitted Arms (commit `9ad8a4ab`):**
  - **`V84_poly_grid_wave10_M`** (`M_5.3M`, `v8_poly_grid__add_proj`, `uniform_450k`, 4,000 steps, `lr=3.5e-4`, `warmup=200`): App `ap-QJWzWe987brm0dBpId8mgZ`, Call `fc-01M9XS7B01BM7XN3YKF8BDN1YR`, run_id `V84_poly_grid_wave10_M__M_5.3M__s42__fdf7e3d0` -> `modal_runs/2026-12-15_presto-v84_poly_grid_M_4k_h100`
  - **`V84_poly_grid_wave10_L`** (`L_15M`, `v8_poly_grid__add_proj`, `full_corpus`, 6,000 steps, `lr=2.5e-4`, `warmup=300`): App `ap-6V6RdC0lwdOKUyeGdsy9jS`, Call `fc-01M9XS7583J2C72S3CT6ZFHQ1V`, run_id `V84_poly_grid_wave10_L__L_15M__s42__b8cfbc0c` -> `modal_runs/2026-12-15_presto-v84_poly_grid_L_6k_h100`
