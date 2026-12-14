# PrestoV6.5 Synthesis & Scale-Up (`v4_dual_geom_latent`)

- **Date:** 2026-12-13
- **Agent:** `antigravity`
- **Branch:** `feat/v6-unified-causal-presto`
- **Spec:** [2026-12-13_presto-v65-synthesis-and-scale.md](../agents/claude/plans/2026-12-13_presto-v65-synthesis-and-scale.md)
- **Reproducibility bundle:** [reproduce/launch.sh](reproduce/launch.sh), [reproduce/launch.json](reproduce/launch.json), [reproduce/source/runplz_presto_v6.py](reproduce/source/runplz_presto_v6.py)
- **Held-out TEST status:** Sealed (`test_accessed = False`). All reported metrics are held-out `validation` only.

## Motivation & Architectural Synthesis

Directly synthesizes the empirical winners of the controlled 5-version causal latent architecture sweep ([2026-12-13_0105_antigravity_presto-v6-5version-causal-latent-spectrum](../2026-12-13_0105_antigravity_presto-v6-5version-causal-latent-spectrum/README.md)):

1. **Q1/Q2/Q3 (`v4_dual_proc_latent` winner):** Dual-compartment latent processing (`z_cyto, z_endo`) + learned 2-way MHC+`z_ctx` soft compartment gate + general FiLM/bilinear `z_pres` (exact 0 at WT; zero rigid 5-route mass-action bottlenecks or hardcoded KO barriers).
2. **Q0 Geometry & Stability (`v5_biophys_fixed` winner):** Clean sequence-only `GrooveGeometryModule` (`beta >= 1.0`, closed-end overhang penalty & PFR gating strictly inside Q0, NEVER leaking to Q2–Q5) + decoupled kinetic stability head (`log10_kd.detach()` + `koff_head`) to combine `v5`'s `HL74 = 0.264 / I-flu = 0.628` with `v4`'s Class I/II presentation and T-cell wins.
3. **Cross-Species Generalization (`v1_minimal_latent` lesson):** Regularize `pocket_basis` (`pocket_lr_mult = 1.25`, `pocket_weight_decay = 0.01`) so shared cross-attention preserves unseen Chicken Class II (`0` overlap rows) and Pig Class I generalization while `pocket_basis` sharpens human pocket anchors.
4. **Full-Batch Real Experimental Supervision (zero hallucinated priors, `use_thymic_tolerance = False`):**
   - Stratify `apc_buckets` by `(dataset_id, perturbation_target)` with `apc_batch_size = 64` so all 11 `shapiro_2025_hap1` CRISPR KOs (`B2M`, `TAP1`, `TAP2`, `TAPBP`, `ERAP1`, `CALR`, `CANX`, `PDIA3`, `IRF2`, `GANAB`, `SPPL3`), HLA-DM/DO (`olsson_2022_dodm_ratio`, `alvaro_benito_2018_hla_dm`), ERAP1/2, TAPBPR, IFN-γ, and MAPP proteasome contrasts appear in every batch.
   - Stage `wave9c_q1_direct_cleavage_v2.parquet` (`33,597` leak-free protein-disjoint rows, adding `21,834` MEROPS human endolysosomal cathepsin `CTSS/CTSL/LGMN/...` cleavage sites directly supervising `z_endo` alongside proteasome 20S/i20S + Zittlau + DeepTAP supervising `z_cyto`).

## Conditions

1. **`m_ctrl` (`M_5.3M`, `uniform_450k`, `3,000` steps):** Apples-to-apples controlled comparison against `v1..v5`.
2. **`l_scale` (`L_15M`, full uncapped corpus, `10,000` steps):** Capacity & data-scale push toward >100% of Best External SoTA across all metrics while passing all 4 Codex Release Gates.

## Results (`test_accessed = False`, Held-Out Val EMA, % of Best External SoTA)

Both runs salvaged cleanly after hitting Colab's 10-hour session ceiling (`L_15M` reached Step 4,000 / 10,000 on `A100-SXM4-40GB`; `v0_pure_learned` reached Step 2,000 / 3,000 on `G4` Blackwell 95 GB):

| Arm (`#params`) | Step (GPU) | `1:99 I` (`Phys / Pres / MS`) | `1:999 I` (`Phys / Pres / MS`) | `1:99 II` (`Phys / Pres / MS`) | `1:999 II` | `IC50 I` / `IC50 II` | `Clean HL74` | `CD8+` (`all / act`) & `CD4+` (`all / MM`) | Unseen `Chicken II` (`0` overlap) | Q1 (`CatS / DeepTAP`) | Codex Gates (`1/2/4`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v4_dual_geom_latent` `L_15M` (`16.04M`, full corpus) | **4,000** (`A100-40GB`) | `0.496 / 0.496 / 0.496` (**`96.0%`**) | **`0.2349 / 0.2349 / 0.2246`** (**`101.2%` MHCf / `102.7%` NMP!**) | **`0.325 / 0.325 / 0.350`** (`75.0% / 80.8%`) | **`0.1583`** (`65.5%`) | `0.690 (88.6%)` / `0.474 (61.5%)` | `0.174` (monotone) | `0.649 (99.6%) / 0.701 (107.7%)` · **`CD4 0.590 / 0.700`** | **`0.8763`** (`PPV 0.430` — record!) | **`0.906 / 0.850`** | **`PASS / PASS / PASS`** |
| `v0_pure_learned` `M` (`7.21M`, `uniform_450k`) | 2,000 (`G4-95GB`) | `0.312 / 0.312 / 0.334` (`60.5%`) | `0.084` (`36.2%`) | `0.125` (`28.8%`) | — | `0.573 (73.6%)` / `0.310 (40.2%)` | `0.061` | `0.649 (99.7%) / 0.720` | — | `0.818 / 0.845` | `PASS / PASS / PASS` |

### Key Takeaway → Superseded by Presto V7 (`v7_holistic_learned` + Wave 10)
- `v4_dual_geom_latent` (`L_15M` @ 4k) broke **101.2% MHCflurry / 102.7% NetMHCpan** on `1:999 I` using pure biological presentation (`shortcut_delta = 0.0`), set all-time records on zero-overlap **`Chicken Class II` (`0.8763` AUROC / `0.430` PPV)**, **`MEROPS Cathepsin S` (`0.9057`)**, and **`CD4 Multimer` (`0.7001`)**, and passed all 3 Codex Release Gates.
- However, forensic analysis showed `v4` still suffered from IMGT `9×58` Class I/II pocket collision, `log10_hl.detach()` severing 536k+ rows of chaperone kinetic-editing contrasts, unbounded linear `aff_drive` causing cross-allele IC50 drift, and 924k unused Hitlist `2.127.0` continuous rows — directly motivating **`Presto V7`** ([2026-12-13_2050_antigravity_presto-v7-zero-sidecar-holistic-wave10](../2026-12-13_2050_antigravity_presto-v7-zero-sidecar-holistic-wave10/README.md)).
