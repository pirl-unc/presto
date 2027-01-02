# Presto V8 Full-Scale Wave 10 Training on Modal `H100!` (`v8_add_proj` vs `v8_hadamard_proj`)

- **Experiment ID:** `2026-12-14_1625_antigravity_presto-v8-fullscale-wave10`
- **Date:** 2026-12-14
- **Agent / Model:** Antigravity
- **Status:** **CLOSED / SUPERSEDED by `V8.4 poly_grid` (`2026-12-15_1615_antigravity_presto-v84-poly-grid-h100`)** — early cross-attention Q0 showed `20×` lower within-class allele sensitivity than `poly_grid`.
- **Test Split Policy:** **Canonical `TEST` strictly sealed (`test_accessed = False`).** `use_thymic_tolerance = False`.

## 1. Hardware & Reproducibility Contract

- **Launcher:** [`reproduce/launch.sh`](./reproduce/launch.sh), [`reproduce/launch.json`](./reproduce/launch.json)
- **Requested GPU:** `PRESTO_MODAL_GPU=H100!` (`PRESTO_BACKEND=modal --detach`, `PRESTO_MOUNT_VOLUME=1`, `MODAL_IMAGE_BUILDER_VERSION=2025.06`)
- **Observed GPU:** `NVIDIA H100 80GB HBM3 (79.19 GB)`
- **Live Detached Arms (`M_5.3M`, `3,000` steps, `bs=256`, `lr=3.5e-4`, `warmup=200`, `seed=42`, Wave 10 shards, unified 11-family FAMO, AIMD adaptive `micro_cap`, `parent_length_fraction=0.85`, `k_hard_final=4`):**
  1. **`V8_add_proj_wave10_M`** (`v8_add_proj`):
     - Modal App: `ap-e7NtZpam17uX28WBmw02qa` | Call: `fc-01M9VMJW1P8XCCMSCWZZHJ7TN6`
     - Collect: `runplz collect --outputs-dir modal_runs/2026-12-14_presto-v8_add_proj_M_3k_h100`
  2. **`V8_hadamard_proj_wave10_M`** (`v8_hadamard_proj`, V8.0 — **COMPLETED 3,000 steps**):
     - Modal App: `ap-TWOLz5owH6AkIVBwiTS2wJ` | Call: `fc-01M9VMJV2HX6H99AC1S9NXPH3Z`
     - Collect: `runplz collect --outputs-dir modal_runs/2026-12-14_presto-v8_hadamard_proj_M_3k_h100`

### Live `Presto V8.2` Detached Modal `H100!` Arms (Commit `75978e63` — **RUNNING NOW**)

Includes all `V8.1` + `V8.2` fixes: additive `ms_obs = pres + ms_det`, causal joint log-prob presentation anchor (`log σ(bind) + α·log σ(proc) + Δ_load`), Seitzer `β-NLL`, canonical-zero `ContinuousAssayModulator` (`ΔpH`/`ΔT`/`Δt`/`Δsalt`/`Δconc`), bounded `±0.5 tanh` assay-modulator residual on binding/stability, and verified UniProt **`Lys-C`/`Glu-C`/`Asp-N`/`Arg-C`** enzyme sequences (`49` proteins total).

  3. **`V82_add_proj_wave10_M`** (`v8_add_proj`, `M_5.3M`, `uniform_450k`, `4,000` steps, `lr=3.5e-4`):
     - Modal App: `ap-TVVJqmXAF1VzeiIMb0lTlq` | Call: `fc-01M9WVYWE7ZK6V98H2GFAMPKF4`
     - Observed GPU: `NVIDIA H100 80GB HBM3 (79.19 GB)`
     - Collect: `runplz collect --outputs-dir modal_runs/2026-12-15_presto-v82_add_proj_M_4k_h100`
  4. **`V82_add_proj_wave10_L`** (`v8_add_proj`, `L_15M`, `full_corpus`, `6,000` steps, `lr=2.5e-4`):
     - Modal App: `ap-wSxcAvAnh3yPyTDFlsguKC` | Call: `fc-01M9WVYV9EM6WH6Z8RK8CSNAKH`
     - Observed GPU: `NVIDIA H100 80GB HBM3 (79.19 GB)`
     - Collect: `runplz collect --outputs-dir modal_runs/2026-12-15_presto-v82_add_proj_L_6k_h100`

## 2. Key `>100%` Upgrades Included in This Run

1. **Zero sidecars, zero hashing:** Sequence-grounded 45-gene human biology dictionary (`data/biology_sequences.json`) encoded by the shared `SequenceEncoder`, `S=32` Soft Structural Pocket Extractor, 6-scale core pooling `(3, 5, 7, 9, 11, 13)`.
2. **FiLM + dynamic output-conditioned `HeteroscedasticAssayReadout`** (`w(e_out)·h + b(e_out)`) sharing one physical `dissociation_constant` base across `ic50`/`kd`/`ec50`/`kd_via_*` + zero-init assay-method deltas (fixing cross-endpoint sign/scale collisions).
3. **Physics-matched supervision (`training/train_v8.py`):** Heteroscedastic Smooth-L1 + Tobit censoring NLL preserving physical units on calibrated assays; affine-invariant within-study Pearson + pairwise rank + implied-LoD margin on uncalibrated assays; plex-centering restricted strictly to TIC-normalized LFQ/MAPP; study-scoped T-cell pairwise ranking; bidirectional `allele_swap` (`weight=0.05`).
4. **Rebalanced FAMO + data mix targeting the two remaining sub-SoTA gaps (`Clean HL74` & `IC50 II`):**
   - Clean stability boosted (`10%` binding mix, FAMO prior `0.13`, 1014192/1014194 quarantined).
   - Class II quantitative `IC50` boosted (`14%`), Class II elution (`22%`), Wave 10 yeast display (`80`/batch, FAMO prior `0.11`), and same-length online hard-negative mining (`parent_length_fraction=0.85`, `hard_pool_size=40`, `k_hard_final=4`).
   - AIMD adaptive `micro_cap` with OOM retry + exact Gate 1 microbatch parity.
