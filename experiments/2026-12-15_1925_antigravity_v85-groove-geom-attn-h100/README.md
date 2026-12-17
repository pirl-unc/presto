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
- **Status:** **COMPLETE (2/2 arms)** on Modal `H100!` (`NVIDIA H100 80GB HBM3`, `79.19 GB`) — App ID: `ap-iYFawas3gzWgbj58PhQfUC`, Call ID: `fc-01M9Y4ESJ5GHR43BQTSP9A3JAJ`, commit `974dc620`. Local artifact: `summary.json` (copied from `presto-checkpoints:runplz/dcadbe161eb1426298999e9bf38c8a1e/summary.json`).

## Results (Step-500 Held-Out Validation, `% of Best External Specialist SoTA`, `test_accessed = False`)

| Arm (`d=192, L=3`, 500 steps) | Params | Speed | `asII` ↓ | `IC50 II` (`% NMPII BA`) | **`1:99 II`** (`% NMPII EL`) | `IC50 I` (`canon` / `radio %`) | `1:99 I` (`% BigMHC`) | `HL74` (`% NMPstab`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_poly_grid_base` *(baseline)* | `5.43M` | `2.75s` | `1.016` | `35.2%` | `9.6%` | `0.419` / `54.4%` | `60.1%` | `51.5%` |
| `B_equiv_reg_conv` *(baseline)* | `5.85M` | `2.63s` | `0.685` | `41.4%` | `13.5%` | `0.366` / `56.1%` | `58.7%` | `68.0%` |
| `REF_v6_pocket` *(IMGT+9mer)* | `3.07M` | `1.19s` | `0.801` | `50.3%` | `26.9%` | `0.596` / `66.0%` | `66.7%` | `35.8%` |
| **`G_geom_attn_base` (pure data!)** | `6.33M` | **`2.50s`** | `0.930` | **`43.6%`** | **`25.0%`** | `0.339` / `55.1%` | `31.5%` | **`73.4%`** |
| `H_geom_attn_bootstrap` *(pre-stopgrad)* | `6.33M` | `2.83s` | `1.527` *(nested collapse)* | `27.2%` | `13.5%` | `0.120` / `32.5%` | `27.7%` | `67.1%` |

## Groove Geometry Interpretability Audit (Pure Sequence-Only)
- **`G_geom_attn_base` (Step 500, zero class labels):**
  - **Zero-overlap Class I vs. Class II C-terminal openness (`kappa_c`):** Class I `[0.442..0.585]` (mean `0.503`; tightest `HLA-C*08:02 = 0.585`, `HLA-B*27:05 = 0.567`; most C-open `HLA-A*02:01 = 0.442`) vs. Class II `[0.387..0.415]` (mean `0.402`; `HLA-DRB1*04:01 = 0.387`).
  - **Probe geometry:** `I_9mer` (`span=8.00, pfr=0/0, bulge=0.00`), `I_12mer` (`span=10.59, bulge=0.91, pfr=0.22/0.19`), `II_20mer` (`span=13.83, pfr=2.77/2.40`).
- **`H_geom_attn_bootstrap` (with 151 PDB crystal boundary supervision):**
  - Learned exact physical Class II core width & PFR balance on 20-mers (`span=9.11`, `n_pfr=6.07`, `c_pfr=3.82`, `I_12mer bulge=1.41`), while confirming symmetric `nested_consistency` collapsed `asII` (`1.527`).

## Decision & Promotion
Promoted **`V8.5b`** (`poly_grid_geom_attn` with localized 64-slot `g_grid` geometry input + `4x` geometry LR + contiguous `h_span_mean` residual skip + short-Class-II curriculum + 151 PDB crystal boundaries, **without** symmetric `nested_consistency`) directly to full-scale `H100!` training in `2026-12-15_2005_antigravity_presto-v85-geom-attn-wave10-h100` (`ap-OzZBCTpwuesu6uPHHtq52Y`).
