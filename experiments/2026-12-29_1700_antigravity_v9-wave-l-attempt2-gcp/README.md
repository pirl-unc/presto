# Wave L Attempt 2 — Unified Register-Affinity, Competitive Langmuir Loading & Large-N `v16` Screen (GCP Flex-Start `H100`)

- **Experiment ID:** `2026-12-29_1700_antigravity_v9-wave-l-attempt2-gcp`
- **Date:** 2026-12-29
- **Agent:** Antigravity
- **Code Commit:** `2c890984f7acded0fa6299b3407e6de79b37040a` (dirty workspace; frozen package SHA-256 `d9022143294e60050e0445677956e915df31fe1b5df283686221751d50a222f3`)
- **Requested / Observed Hardware:** `1× NVIDIA H100 80GB HBM3` (`a3-highgpu-1g`, GCP `FLEX_START`, `us-central1`, `79.18 GiB` observed, `--max-run-duration=21600s` = `6h` auto-delete cap; `L0` completed in `4.09h` wall clock, `13.40 s/step` median, `46.4 GB` median / `70.4 GB` peak VRAM, VM `presto-wave-l-l0-20261229` cleanly deleted).
- **Consolidated GCS Artifacts:** `gs://pirl-presto/runs/2026-12-29_1700_antigravity_v9-wave-l-attempt2-gcp/arms/` *(all 17 `L0` artifacts = `1,753,498,580` bytes migrated with exact byte parity from `gs://presto-wave-l-357760984037-20261229`, which was then deleted so `gs://pirl-presto` is the sole Presto bucket)*.
- **Dataset:** Rebuilt Hitlist `v16` (`SCHEMA_VERSION = 8`, `2.223.0`, containing `training_set_overlap` tags + `infer_panel_censoring=True` on train `pmhc_assays`) + `expanded_stability_val.parquet` (`1,214` Class I HL + `400` Jappe `Td50`) + canonical & strictly mutually-disjoint (`0%` external overlap, `n > 100`) validation panels; `test_accessed = False`, UNC NUT strictly sealed.
- **Design Specs:**
  - [2026-12-29_wave-l-attempt2-gcp-and-prelaunch-fixes.md](../agents/antigravity/plans/2026-12-29_wave-l-attempt2-gcp-and-prelaunch-fixes.md)
  - [2026-12-29_unified-register-affinity-and-largen-eval.md](../agents/antigravity/plans/2026-12-29_unified-register-affinity-and-largen-eval.md)

## Key Improvements Over Wave L Attempt 1 (Modal Spend-Cap Interrupted)

1. **First-Principles Competitive Langmuir/Hill Occupancy Presentation Physics (`--presentation-binding-model langmuir_occupancy`):**
   Replaces both the unbounded linear logit (which let 50:1 decoys drag `Kd` upward) and the ad-hoc `100,000 nM` (`5.0`) cap (which simulation proved induces `-0.27` to `-0.55 log10` negative bias at convergence!) with exact competitive binding occupancy + a data-learned background/FDR floor:
   $$\theta_{\text{bind}}(K_d) = \frac{1}{1 + (K_d / K_{d,50})^h}, \qquad \text{binding\_loading\_logit}(K_d) = \ln(\theta_{\text{bind}}(K_d) + \pi_{\text{bg}}) + b_{\text{surface}}$$
   All physical parameters (`loading_half_max_kd_nm`, `loading_hill_exponent`, `presentation_background_floor`, `presentation_basal_logit`) are learned directly from data and logged in nanomolar (`nM`).
2. **Scale-Invariant Recurring-Threshold Censoring in Hitlist v2 Loader (`infer_panel_censoring=True`):**
   Upgrades `4,296` unflagged exact training ceiling/floor spikes (`2,947 >=` ceilings + `1,349 <=` floors across `292` panels on `v16` train, `0` conflicts, quantized grids cleanly rejected) while leaving validation labels untouched.
3. **Peptide-Attending NK Recognition Head (`--separate-nk-head`):**
   Receptor-queried cross-attention over per-residue peptide states (`P5/P6/P8` on `HLA-E*01:03`, `detach_q5_upstream`-isolated, verified `0` I/L-collapsed peptide overlap across `33,891` train vs. `3,635` val peptides).
4. **Cached Constant Tensors (`inference_mode(False)`-Safe) & H100 Throughput:**
   Cached IMGT groove coordinates, RoPE `(cos, sin)` tables, and `arange` index grids; aligned `sb_d.binding` outer slice multiples of `256`; `--disable-cudnn-sdpa`; `MSAssayLayer`; CPU-precollated ERAP `#280`; 100-step atomic GCS safety snapshots with automatic resume.

## Execution Status & Pivoted Consolidation

| Arm | Run Name | Single Factor vs. `L0` | Status & Outcome |
|---|---|---|---|
| `L0` | `L0_anchor_G1_msbio_v16_1000_s42` | Clean `G1` anchor (`langmuir_occupancy`, `--separate-nk-head`, `MSAssayLayer`, v2 censoring) | **COMPLETED** (`1,000` steps, `4.09h`, `52.6%` Class I / `72.9%` Class II elution coverage, `100%` BA/stability/T-cell/NK coverage). Saved locally in `results/L0/` and archived in `gs://pirl-presto`. |
| `L1`–`L5` | `L1`–`L5` | `exact_equilibrium_partition`, `binding_mlp`, `G3`, `logsumexp`, Hero synthesis | **SUPERSEDED BEFORE LAUNCH** by the `P0`–`P4` positional/core-relative ablation wins (`+6.1 pp` `P3`, `+5.8 pp` `P1`, `+4.7 pp` `P4`); `L1` and `L4` are folded directly into the consolidated 4-arm 1,000-step campaign (`Base-Syn`, `RoPE-Syn`, `Full-CR-Syn`, `EqPart-Syn`). |

## `L0` Anchor Learning Curve on Strictly Mutually-Disjoint `v16` Panels (`% of SoTA`, `n > 100`)

Evaluated strictly on EMA checkpoints (`missing=0, unexpected=0`) via `scripts/eval_v16_disjoint_checkpoints.py` (full 12-checkpoint comparison in [`experiments/reports/presto_v16_disjoint_head2head_2026-12-29.pdf`](../reports/presto_v16_disjoint_head2head_2026-12-29.pdf)):

| Checkpoint | Typed Elution Pos | **Mean-14 `% SoTA`** | `SA-I` / `MA-I` `1:99` | `SA-II` / `MA-II` `1:99` | `II-BA` Radio / Fluor | `#289` Radio / Fluor | `Jappe Td50` | `CD8` Sol / Hum | `CD4` Sol / Act / Mult | PDB-102 | Causality | `v16` RT / IM | NK `DD ρ` / Sign |
|---|---:|---:|---|---|---|---|---:|---|---|---:|---:|---|---|
| `L0@200` | `0.40M` | `81.7%` | `74.9%` / `59.3%` | `63.9%` / `50.0%` | `74.7%` / `104.2%` | `67.9%` / `94.8%` | `113.9%` | `89.2%` / `68.4%` | `103.3%` / `89.0%` / `90.0%` | — | — | — | — |
| `L0@300` | `0.60M` | `87.4%` | `86.1%` / `67.8%` | `63.9%` / `44.4%` | `83.2%` / `117.7%` | `79.5%` / `104.5%` | `138.1%` | `96.1%` / `72.6%` | `105.7%` / `68.8%` / `95.5%` | — | — | — | — |
| `L0@500` | `1.00M` | `92.7%` | `85.5%` / `74.6%` | `72.2%` / `55.6%` | `90.7%` / `128.7%` | `94.1%` / `110.0%` | `140.6%` | `99.6%` / `72.2%` | `109.1%` / `68.1%` / `96.4%` | `98.0%` | `9/11` | `.926` / `.936` | `+.100` / `57.2%` |
| **`L0@1000`** | `2.01M` | **`97.3%`** | **`92.1%` / `84.7%`** | `80.5%` / `50.0%` | `92.2%` / `145.8%` | **`94.4%`** / `125.0%` | `143.6%` | `104.7%` / `68.3%` | **`113.0%`** / `70.4%` / **`98.1%`** | `98.0%` | `7/11` | **`.934` / `.985`** | `+.071` / `55.8%` |

## Key Forensic Finding — High-LR Causality Drift at `L0@1000`

While `L0@1000` reached **`97.3%` Mean-14 `% of SoTA`** in 1/3 the updates of 1-epoch `G1@2972` (`99.6%`), online Biological Causality degraded monotonically (`10/11` @250 → `9/11` @500 → **`7/11` @1,000**), failing `ko_cls2_b2m_spared` (`-0.445`), `ko_cls2_hladoa_lift` (`-0.113`), `q4_cys_alkylation_dissoc` (`+0.063`), and `flank_missingness_no_shortcut` (`0.278`) while `loading_half_max_kd_nm` drifted down from `618 nM` (`@250`) → `299 nM` (`@500`) → `173 nM` (`@1000`, Hill `0.76 → 0.55`). Root cause: peak `lr=8.0e-4` with `50:1` decoys overwhelmed the small `128`-row/step APC perturbation stream (`6.9%` coverage by Step 1,000). **Fix for next campaign:** reduce peak LR to `5.5e-4` (WSD decay `0.30–0.35`) and double APC/processing contrast draws (`2×` cadence).

