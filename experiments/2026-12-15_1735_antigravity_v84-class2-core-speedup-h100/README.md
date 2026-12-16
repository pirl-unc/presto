# Presto V8.4 — 7-Arm Modal `H100!` Class II Binding-Core Speedup Ablation

- **Experiment ID:** `2026-12-15_1735_antigravity_v84-class2-core-speedup-h100`
- **Date:** 2026-12-15
- **Agent / Model:** Antigravity
- **Branch:** `feat/v6-unified-causal-presto`
- **Test Split Policy:** **Canonical `TEST` strictly sealed (`test_accessed = False`).** `use_thymic_tolerance = False`.
- **Requested Modal GPU:** `H100!` (`PRESTO_MOUNT_VOLUME=1`, `MODAL_IMAGE_BUILDER_VERSION=2025.06`).
- **Runner & Reproducibility Bundle:** `scripts/runplz_v84_class2_ablation.py`, `reproduce/launch.sh`, `reproduce/launch.json`.

## 1. Scientific Question

Live `H100!` `V84_poly_grid_wave10_M` crushed Class I pure-Q0 allele specificity (`asI: 1.599 -> 0.517` by Step 575), while open-ended Class II (11–42mers) moved much more slowly (`asII: 1.582 -> 1.428`). This controlled 7-arm `H100!` ablation tests **all three experimental, zero-competitor Class II core-bootstrap mechanisms** individually and combined (`500` steps, `d=192, L=3`, `lr=3.5e-4`, `warmup=50`, evaluated at Steps `250` and `500` in `% of Best External Specialist SoTA`):

1. **`A_poly_grid_base`**: Live `H100!` V8.4 `poly_grid` baseline.
2. **`B_equiv_reg_conv`**: Shift-equivariant `poly_grid_equiv` (no absolute peptide `f_n/f_c/i/20`, dilated `d=1 + d=2` multi-pocket register conv over `E[b, i, k*h]`, separate `LayerNorm` on `groove1` & `groove2`).
3. **`C_equiv_short_curr`**: `B` + `11–14mer` Class II length warm-up curriculum (`65% -> natural` over first 250 steps).
4. **`D_equiv_nested_sets`**: `B` + nested-set MS core intersection masks (`core_align_weight=0.30`) & sister `log10_kd` consistency (`nested_consistency_weight=0.15`), built from `200,000` contiguous Class II training MS ligands (zero external predictors!).
5. **`E_equiv_pdb_crystals`**: `B` + `151` embargo-clean X-ray PDB Class II crystal registers (`crystal-registers-v41.jsonl.gz`, `core_align_weight=0.30`).
6. **`F_all_three_combined`**: `B` + all three mechanisms combined.
7. **`REF_v6_pocket`**: IMGT-58-slot + 9-mer register `PrestoV6 v3_pocket_latent` reference.

## 2. Results & Live Modal App Metadata

- **Modal App ID:** `ap-1D2KBbzRNBTwi4hUd55pqa` (`Call ID: fc-01M9XYMNQWPH41MTXPF1EXNMD4`, commit `8a8d030e`)
- **Volume Output Path:** `presto-checkpoints:/runplz/39a1b1dd8a5a4ba8a03296314326a51f/summary.json` (committed after every arm!)
- **Observed GPU & Full Step-250 / Step-500 `% of Best External Specialist SoTA` table:** Pending completion (~15–18 min on `H100!`).
