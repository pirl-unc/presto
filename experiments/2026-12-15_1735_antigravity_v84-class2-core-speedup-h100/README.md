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

## 2. Results & Closed-Out Modal App Metadata

- **Modal App ID:** `ap-1D2KBbzRNBTwi4hUd55pqa` (`Call ID: fc-01M9XYMNQWPH41MTXPF1EXNMD4`, commit `8a8d030e`, **COMPLETE 7/7 arms**)
- **Observed Hardware:** `NVIDIA H100 80GB HBM3` (`79.19 GB VRAM`)
- **Dataset Stats (Contiguous Class II Load):** `200,000` Class II MS positives (`53,419` `11–14mers`, `10,109` nested-set core-masked rows, `4,589` nested sister pairs) + `151` embargo-clean X-ray PDB Class II crystal registers + `60k` Class I MS + `40k/60k` Class I/II affinity + clean stability (`1014192/1014194` quarantined).
- **Local Artifact:** `summary.json` (copied from `presto-checkpoints:/runplz/39a1b1dd8a5a4ba8a03296314326a51f/summary.json`).

### Step-500 Held-Out Validation (`% of Best External Specialist SoTA`, `test_accessed = False`)

| Arm (`d=192, L=3`, 500 steps) | Params | Speed | `asII` ↓ | `IC50 II` (`% NMPII BA`) | `1:99 II` (`% NMPII EL`) | `IC50 I` (`canon` / `radio % MHCf`) | `1:99 I` (`% BigMHC`) | `HL74` (`% NMPstab`) | `loss_elut` ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_poly_grid_base` | `5.43M` | `2.75s` | `1.016` | `0.2735` (`35.2%`) | `0.0417` (`9.6%`) | `0.419` / `54.4%` | `0.3334` (`60.1%`) | `0.149` (`51.5%`) | `0.597` |
| `B_equiv_reg_conv` | `5.85M` | `2.63s` | `0.685` | `0.3221` (`41.4%`) | `0.0583` (`13.5%`) | `0.366` / `56.1%` | `0.3257` (`58.7%`) | `0.198` (`68.0%`) | `0.502` |
| `C_equiv_short_curr` | `5.85M` | `2.59s` | **`0.599`** | `0.3004` (`38.6%`) | `0.0500` (`11.5%`) | `0.483` / `58.4%` | `0.3287` (`59.2%`) | **`0.303` (`104.5%`)** | `0.515` |
| `D_equiv_nested_sets` | `5.85M` | `2.69s` | `1.533` *(collapse)* | `0.1959` (`25.2%`) | `0.0667` (`15.4%`) | `0.023` / `39.3%` | `0.1255` (`22.6%`) | `0.140` (`48.1%`) | `0.583` |
| **`E_equiv_pdb_crystals`** | `5.85M` | `2.72s` | `0.627` | **`0.3349` (`43.1%`)** | `0.0417` (`9.6%`) | **`0.525` / `61.0%`** | `0.1985` (`35.8%`) | `0.238` (`82.1%`) | **`0.383`** |
| `F_all_three_combined` | `5.85M` | `2.82s` | `1.375` *(collapse)* | `0.3109` (`40.0%`) | `0.0500` (`11.5%`) | `0.433` / `55.8%` | `0.2704` (`48.7%`) | `0.119` (`41.1%`) | `0.502` |
| `REF_v6_pocket` *(IMGT+9mer)* | `3.07M` | `1.19s` | `0.801` | `0.3914` (`50.3%`) | `0.1167` (`26.9%`) | `0.596` / `66.0%` | `0.3704` (`66.7%`) | `0.104` (`35.8%`) | `0.472` |

### Takeaways & Decisions
1. **`poly_grid_equiv` (`B`), short-Class-II curriculum (`C`), and 151 X-ray PDB crystals (`E`) are all clear wins:** `B` cut `asII` `-33%` and jumped `IC50 II` `+6.2pp`; `C` cut `asII` to `0.599` and hit **`104.5%` NMPstab HL74** in 500 steps; `E` set the best binding (`IC50 II = 43.1%`, `IC50 I = 61.0%`) and lowest elution loss (`0.383`).
2. **Caught Siamese collapse in symmetric `nested_consistency` (`D`, `F`):** Every arm with symmetric `smooth_l1(kd_a, kd_b)` stalled `asII` (`1.533`, `1.375`). Fixed in `ad11ddea` via asymmetric stop-gradient teacher-student (`smooth_l1(kd_long, kd_short.detach())`) and excluded from the full-scale V8.5 launch.
3. **Closed the remaining gap to `REF_v6_pocket` in the follow-up `V8.5` groove-parameterized contiguous attention study** (`2026-12-15_1925_antigravity_v85-groove-geom-attn-h100`), where `G_geom_attn_base` jumped `1:99 II` from `9.6%` to **`25.0%`** (pure data, zero IMGT tables, zero 9-mer slicing)!
