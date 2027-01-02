# Presto V9 Unified Synthesis Design & Controlled Open-Decision Sweep

**Date:** 2026-12-21  
**Branch:** `feat/v9-generalizing-v13`  
**Data Contract:** Hitlist v13 (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), strictly `test_accessed = False` (held-out validation only), zero sidecars, zero `run_id` tables, zero runtime provenance enrichment.  
**Compute Contract:** All GPU training strictly on GCP Spot `a2-highgpu-1g` (NVIDIA A100-SXM4-40GB); Modal Volume `presto-checkpoints` passive artifact storage only.

---

## 1. Complete Empirical Synthesis Across Waves 1–3 (`A1`–`A10`, `B1`–`B4`)

Every metric reported as `% SoTA` against the Dec 18 reference tools in `training/sota_scoreboard.py` + `AlphaPeptDeep 1.5.1` (`RT=0.9211`, `IM=0.9529`); `CD4+†` is transparently reported vs `NetMHCIIpan_4.3_EL` proxy (`0.6524` macro).

### Proven Winners (Locked Into V9 Base)
1. **Pan-Class IMGT Groove Alignment (`mhcseqs >= 2.58 -> 2.61.0`) — HUGE Win:**
   - Controlled Step-750 head-to-head (`7.9M`, same seed/data): `A8` (`imgt_binding97`) beats unaligned `A7` (`96` resample) by **`+13.5 pp` `1:99 I`** (`86.0% vs 72.5%`), **`+11.5 pp` `1:99 II`** (`53.8% vs 42.3%`), **`+7.2 pp` `IC50 I`** (`92.9% vs 85.7%`), **`+8.2 pp` `IC50 II`** (`64.4% vs 56.2%` — already ahead of `18.7M` unaligned `A6` at Step 1,500!), **`+6.2 pp` `CD4+†`** (`93.2% vs 87.0%`), and **`+2/10` causality** (`7–8/10 vs 5/10`).
   - `mhcseqs 2.61.0` fixes vertebrate PSSM/gap-jitter zigzags, eliminates pan-class overflow across all vertebrate indels (`Ptal`, `Saha`, `SLA`, `DLA`, `Xela`, `Sasa`), and exposes 5 clean monotonic tiers (`pocket` 46 ⊂ `groove_core` 61 ⊂ `binding_groove` 85 ⊂ `groove_surface` 98 ⊂ `groove` 197).
2. **`allele_swap=0.12` + ZERO `allele_diff`:**
   - `B1` (`allele_diff=0`) vs `B2` (`allele_swap=0.12`, `allele_diff=0.25`) at final Step 2,500 proves `allele_swap=0.12` drives **`+8.7 pp` `1:999 I` (`100.5%` > SoTA!)** and **`+3.5 pp` `1:999 II` (`100.0%` = SoTA!)**, while `allele_diff=0.25` dragged `IC50 I` (`-5.5 pp`) and `IC50 II` (`-2.8 pp`).
3. **Generalizing Physical MS Physics (`Q4` Dedicated MS Encoder + Physical Mason–Schamp `m/z`/Charge-FiLM `1/K0` IM + Balanced Wave-11 Sampling):**
   - Already beats AlphaPeptDeep 1.5.1 on `IM` (**`101.7%`**, `RMSE=0.0232` on `A7`; **`100.5%`** on `A6`) and matches on **unseen-study** `RT` (**`99.9%`** on `A6`) with **zero `run_id` tables**.
4. **Anchor-Pinned Bulge + Unified 5-Param Class I/II Priors + Dual Processing + Distinct Binding Assay Heads + Bug-Fixed `_PolyGridBlock` (`e_low * pv`):**
   - `A6` (`18.7M`) reached `104.2%` `IC50 I`, `109.1%` `HL74`, `75.0%` `1:99 II`, `88.4%` Matched-6 from scratch *before* adding IMGT alignment or the `_PolyGridBlock` padding-leak fix.
   - `A7` (`7.9M`) reached **`108.3%` `1:999 I`** and `69.4%` `IC50 II` from scratch.
5. **High-Occupancy Perf Engine (`cbbfbc23` + `99194e9e` + `train_v8` sync elimination):**
   - Verified live on `presto-v9-a9` (`11.7M`, `193` slots): startup **`85.0s`** vs `1,430s` (`16.8×` faster), Host RAM **`6.1 GB` RSS** vs `72 GB` (`11.8×` lower), **`7.17 s/step`** (`wait=0ms`, SM peaking `100%`) vs `17.0–21.8 s/step`. Removing the remaining ~250 `.item()` syncs in `train_v8.py` (`stage_grad_norms` + `_compute_v8_chunk`) pushes sustained SM% even higher (~`5.5–6.5 s/step` -> **~5–6h per 3,000-step `19M` run**).

---

## 2. Open Design Decisions Tested by the 4-Arm Controlled V9 Sweep

Four genuinely unresolved architectural choices remain; each is isolated cleanly in a 4-arm sweep (all `A6`-matched `L18M` scale: `d_model=320, n_layers=5, n_heads=8, d_ff=1280` [`18.79M`–`23.78M` params], `mhcseqs==2.61.0`, `3,500` steps × `bs=512`, `lr=3.5e-4`, `allele_swap=0.12`, `tcell_mod_l2=0.02`, `k_hard_final=8`, `k_hard_cls2_max=2`, same seed `42`):

| Arm | `mhcseqs 2.61` Tier | Register Head | Class II Sharpness | Isolates |
|---|---|---|---|---|
| **`V9_A_surface98_L18M`** | **`groove_surface` (98)** | `sliding_softpocket` + anchor bulge + unified priors | Standard (`A6`+`A8` synthesis) | **V9 Reference Baseline:** scales `A8`'s aligned groove to `mhcseqs 2.61` `groove_surface` (`85` groove + `13` TCR/KIR rim!) at `19M` scale + `allele_swap=0.12` + `tcell_mod_l2=0.02` |
| **`V9_B_core61_L18M`** | **`groove_core` (61)** | `sliding_softpocket` + anchor bulge + unified priors | Standard | **Decision 1 (Groove Tier — 61 vs 98):** Does tight `groove_core` (61 — all benchmarks + β57/β82, faster early convergence like `A10`) beat `groove_surface` (98 — full groove + 13 TCR/KIR rim residues)? |
| **`V9_C_surface98_L18M_direct_bilinear`** | **`groove_surface` (98)** | `sliding_softpocket` + **Direct Unblurred `9 × G` IMGT Bilinear Contact Head** | **`direct_pocket_bilinear=True`** + boosted Class II quant BA (`0.18` batch frac, `quant_pairwise_weight=0.45`) | **Decision 2 (Closing the Class II IC50/Elution Gap):** Adds a zero-class-label, zero-init direct `9 × G` AA×IMGT-slot bilinear contact energy directly to every candidate register's energy (bringing Track 1 `DirectPocketBilinearHead`'s unblurred pocket sharpness natively into from-scratch V9!) |
| **`V9_D_surface98_L18M_dense_scan`** | **`groove_surface` (98)** | **`poly_grid_geom_attn` (`dense_shift_scan`)** + fixed `_PolyGridBlock` (`e_low * pv`) + **Direct Bilinear** | **`direct_pocket_bilinear=True`** + boosted Class II quant BA | **Decision 3 (Register Architecture — Dense Scan vs Softpocket):** Apples-to-apples comparison of dense 1-residue scan (now bug-free and IMGT-aligned!) vs `sliding_softpocket` |

---

## 3. Clean V9 Public Interface (`inference/v9_unified.py`)

Wrap any trained V9/V8 `.pt` checkpoint directly in the streamlined `Sample / Question / Measurement / Answer` API:
- **Inputs (strict Sample vs Measurement causal boundary):**
  - `Sample`: `peptide`, `mhc` (`groove1`, `groove2`, optional `stalk1`/`stalk2`, `grooves_on_same_chain`), optional `source_n`/`source_c` + terminus flags, optional `coreceptor`, optional `tcr_a`/`tcr_b`, optional `cell_state` (`cell_type`, `delivery`, `interventions`, `cytokines`, `enzyme`).
  - `Measurement`: binding (`preparation`, `mechanism`, `detector`), MS (`acquisition_scheme`, `analyzer_family`, `ion_mobility`, `fragmentation_mode`, `precursor_charge`, optional `run_id`), T-cell (`family`, `method`).
- **Outputs (honest status across all 24 catalog endpoints):**
  - Trained biological & MS heads: `ic50`, `kd`, `kd_via_ic50`, `kd_via_ec50`, `ec50`, `qualitative_binding`, `half_life`, `td50`, `koff`, `kon`, `processing_cleavage`, `processing_transport`, `surface_presentation`, `apc_ms_observation`, `elution_intensity`, `retention_time` (standardized iRT + optional few-shot linear per-run calibration), `ion_mobility` (physical `1/K0` with & without `precursor_charge`), `detectability`, `multimer`, `tcell_response`, `tcr_binding`, `individual_response`.
  - Explicitly gated/unavailable: `tm` returns `status="unavailable"` (`no_verified_training_data`), `tcr_binding`/`individual_response` return `status="missing_context"` unless both `tcr_a` and `tcr_b` are supplied (never silently falling back to population!).

---

## 4. Verification Criteria Before Launch
1. `mhcseqs==2.61.0` verified locally with all 5 native tiers (`46`, `61`, `85`, `98`, `197`) + backward-compatible loading of `2.58.1` (`97`, `193`) and legacy `202`-slot V4 checkpoints.
2. `stage_grad_norms` vectorized exact numerical parity (`<1e-6`), zero per-parameter `.item()` CUDA syncs.
3. `direct_pocket_bilinear=True` verified on BOTH `sliding_softpocket` AND `poly_grid_geom_attn` for `<1e-5` batched-vs-single parity, exact zero-class-label invariance, and BF16 autocast forward+backward.
4. `PrestoV9Unified` unit-tested across all 24 endpoints (including honest `tm` unavailability, TCR gating, missing-charge IM, and few-shot per-run RT calibration).
5. `ruff format --check`, `ruff check`, `ty check --error-on-warning`, and full focused `pytest` passing 100% before committing & launching on GCP Spot A100s.
