# Presto V8.5 Full-Scale (`poly_grid_geom_attn` + Wave 10 + Class II Bootstrap, `H100!`)

- **Experiment ID:** `2026-12-15_2005_antigravity_presto-v85-geom-attn-wave10-h100`
- **Date:** 2026-12-15
- **Agent:** `antigravity`
- **Requested Modal GPU:** `H100!` (`NVIDIA H100 80GB HBM3`)
- **Controlled Comparison Against:** `2026-12-15_1615_antigravity_presto-v84-poly-grid-h100` (`V84_poly_grid_wave10_M`, identical `M_5.3M`, `uniform_450k`, `batch_size=256`, `steps=4000`, Wave 10 shards, 11-family unified FAMO, `seed=42`, `use_thymic_tolerance=False`, `test_accessed=False`).
- **Upgrades Promoted from `H100!` Ablation Evidence:**
  1. **`q0_arch="poly_grid_geom_attn"` (`V8.5b`)**: Sequence-only localized 64-slot `g_grid` predicts 7 smooth groove geometry parameters (`kappa_n`, `kappa_c`, `w0`, `gamma_short`, `gamma_long`, `bulge_center`, `bulge_flex` at `4x` scalar LR), driving `K=4` shift-equivariant contiguous core + bulge-warped `M=10` ordered slots (with contiguous `h_span_mean` residual skip) + symmetric exact-zero-at-pinned N/C-PFR windows. Pure-data `G_geom_attn_base` delivered `2.6x` higher Class II 1:99 PPV (`25.0%` NMPII 4.3 EL in 500 steps) and `#1 IC50 II` (`43.6%`) while running fastest (`2.50 s/step`).
  2. **Short-Class-II Warmup Curriculum** (`--use-class2-short-curriculum`, 65% `11–14mers` -> natural over first 40% steps; Arm `C` hit `asII=0.599` & `104.5%` NMPstab HL74 in 500 steps).
  3. **151 Embargo-Clean X-Ray PDB Crystal Registers** (`--use-crystal-registers --core-align-weight 0.12`, supervising both contiguous `pos_w` and exact continuous `(eff_t0, eff_t1)`; Arm `E` hit `#1 IC50 I = 61.0%` & `loss_elut = 0.383`).
  4. **Native Codex Gate 4 Mechanistic Audit + Groove Geometry Interpretability Audit** enabled at every 1k validation checkpoint.
- **Live `H100!` Runs (`NVIDIA H100 80GB HBM3`, `79.19 GB`):**
  1. **`V85_geom_attn_wave10_M`** (`M_5.3M`, `uniform_450k`, 4,000 steps, `lr=3.5e-4`, `warmup=250`): App `ap-OzZBCTpwuesu6uPHHtq52Y`, Call `fc-01M9Y68NAMP4F2276EY1MAVFV1`, Run ID `V85_geom_attn_wave10_M__M_5.3M__s42__a444460b`, Volume `presto-checkpoints:runplz/60b6922af12d4aa3b8577336c281b8a1/V85_geom_attn_wave10_M__M_5.3M__s42__a444460b/`.
  2. **`V85_geom_attn_wave10_L`** (`L_15M`, `full_corpus`, 6,000 steps, `lr=2.5e-4`, `warmup=300`, `parent_length_fraction=0.85`, `hard_pool_size=40`, `k_hard_final=4`, `apc_batch_size=64`): App `ap-Ut5INff23RM2OtBTd7P5Gl`, Call `fc-01M9Y7TDRPFAW21P37TSWJPNSE`, Run ID `V85_geom_attn_wave10_L__L_15M__s42__aebd9dcf`, Volume `presto-checkpoints:runplz/af6a44b8a4864be9a48d80fd0aea5ef3/V85_geom_attn_wave10_L__L_15M__s42__aebd9dcf/` (`reproduce/launch_L.sh`, commit `fd83ccd9`/`c48361b8`).
