# Presto V8.5 Groove-Parameterized Contiguous Core + Bulge + PFR Attention (`H100!` Head-to-Head)

- **Experiment ID:** `2026-12-15_1925_antigravity_v85-groove-geom-attn-h100`
- **Date:** 2026-12-15
- **Agent:** `antigravity`
- **Requested Modal GPU:** `H100!` (`NVIDIA H100 80GB HBM3`)
- **Dataset & Curation Contract:** Exact apples-to-apples match to `2026-12-15_1735_antigravity_v84-class2-core-speedup-h100` (`seed=42`, 60k Class I MS, 200k contiguous Class II MS yielding 53,419 11–14mers + 10,109 nested-set core spans + 4,589 nested sister pairs, 40k/60k Class I/II affinity, clean stability with `1014192`/`1014194` quarantined, 151 embargo-clean PDB Class II crystal registers). **TEST strictly sealed (`test_accessed = False`).**
- **Architecture (`q0_arch="poly_grid_geom_attn"`):**
  - Sequence-only MHC groove `(g1, g2)` predicts 7 smooth structural geometry parameters: independent N/C closure stiffnesses (`kappa_n`, `kappa_c`), preferred unstrained core span (`w0 in (3, 13)`), asymmetric stretch/bulge stiffnesses (`gamma_short`, `gamma_long`), and monotonic bulge-warp locus & flexibility (`bulge_center`, `bulge_flex`).
  - Global shift-equivariant `poly_grid_equiv` scan + differentiable sequential soft-NMS proposes `K=4` distinct contiguous windows `(t0_k, t1_k)` across arbitrary `5..42mers` (zero class flags, zero IMGT tables, zero hardcoded 9-mers).
  - Resamples `M=10` ordered bulge-warped core slots + bulge-apex vector + symmetric `R=3` ordered N-PFR & C-PFR slots + far tails (**exact `0.0` when end is pinned!**) interacting with groove N-rim, C-rim, and bulge roof representations, combined via Boltzmann partition function.
- **Tested Arms (matched 500-step budget, eval @ 250 & 500 + full Groove Geometry Interpretability Audit):**
  1. `G_geom_attn_base`: pure data (`use_curr=False, use_nested=False, use_crys=False`) — head-to-head against `A_poly_grid_base` & `B_equiv_reg_conv`.
  2. `H_geom_attn_bootstrap`: combined with short-Class-II curriculum + nested sets + 151 PDB crystal registers (with exact continuous `(eff_t0, eff_t1)` boundary supervision) — head-to-head against `F_all_three_combined`.
- **Status:** Running detached on Modal `H100!` — App ID: `ap-iYFawas3gzWgbj58PhQfUC`, Call ID: `fc-01M9Y4ESJ5GHR43BQTSP9A3JAJ`, Volume path: `presto-checkpoints:runplz/dcadbe161eb1426298999e9bf38c8a1e/summary.json` (commit `974dc620`, `--outputs-dir modal_runs/2026-12-15_v85_groove_geom_attn_2arm_v2_h100`). Full metrics table & groove geometry interpretability audit will be populated on completion.
