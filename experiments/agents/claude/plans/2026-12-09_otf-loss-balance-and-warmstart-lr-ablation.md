# Focused Ablation Spec: OTF Decoy Loss Balance & Warm-Start LR Schedule (v5.0 Phase 2b)

- **Date:** 2026-12-09
- **Triggering observation:** In `V0_ctrl_monotone_legacy` (`bs=128`, `1:12` OTF, `lr=1.5e-4` cosine from 16k-step `v4.9 B3`), step-500 batch counts were `910 / 968` (`94.0%`) `elution_observation` vs only `58 / 968` (`6.0%`) across ALL quantitative binding, stability, and T-cell endpoints (`12` `ic50`, `4` `half_life`, `7` `tcell`). Under `loss_normalization="observation_mean"`, expanding elution positives by `13x` (`1 + 12` OTF decoys) silently shrank `IC50` / `half_life` / `T-cell` gradient share by ~3x, while re-heating a converged `lr=7.5e-6` checkpoint to `lr=1.5e-4` caused a steps 200–600 dip (`1:99 II: 0.3917 -> 0.3500`, `IC50 II: 0.590 -> 0.569`).

## Hypotheses
1. **H1 (OTF decoy weight normalization):** Scaling each OTF decoy's per-row weight so the `(1 positive + k decoys)` bag sums to constant weight (e.g. `decoy_weight = 1.0 / k` or `2.0 / (1 + k)`, preserving exact `1:k` tail calibration while restoring the intended `53% elution / 27% quant / 6% stability / 5% T-cell` gradient budget) will lift **Exact `IC50 I/II`**, **purified `half_life I`**, and **Class II `1:99`** without hurting Class I `1:999` tail PPV.
2. **H2 (Easy-decoy focal weighting):** Combining OTF weight normalization with `elution_neg_focal_gamma=1.0` (already supported natively in `training/modular.py:165`!) suppresses the ~840 easy `p ≈ 0.001` proteome decoys so elution gradients concentrate on the top 1%–0.1% hard tail (`1:999 PPV`).
3. **H3 (Differential warm-start LR):** Lowering backbone LR from `1.5e-4` → `6e-5` while keeping `new_module_lr_scale=4.0` (`2.4e-4` on new v5.0 modules `biophysics_core` + `unified_pocket_bilinear`) prevents transient degradation of converged `v4.9 B3` Class II & `IC50 II` representations during steps 150–600 and yields steadier monotonic improvement across all 2,000 steps.

## Controlled 4-Arm Matrix (starting from the winning `V1_warm..V4_warm` architecture)
All arms: 2,000 steps × `bs=128`, `1:12` OTF, `warmup_steps=150`, same seed (`42`), same corpus (`hitlist 2.81` + `kon`-fixed binding), `test_accessed=False`.

| Arm | Backbone LR | `new_module_lr_scale` | OTF Decoy Weighting | `elution_neg_focal_gamma` | Isolates |
|---|---|---|---|---|---|
| **L0_ref** | `1.5e-4` | `2.5` | Unweighted (`1.0` / decoy) | `0.0` | Winning `V1_warm..V4_warm` baseline |
| **L1_low_lr** | `6.0e-5` | `4.0` | Unweighted (`1.0` / decoy) | `0.0` | **H3** alone (gentler trunk LR) |
| **L2_otf_norm** | `6.0e-5` | `4.0` | Normalized (`2.0 / (1+k)` per decoy, restoring 53/27/6/5 balance) | `0.0` | **H1 + H3** (restored quant/stability/T-cell share) |
| **L3_otf_norm_focal** | `6.0e-5` | `4.0` | Normalized (`2.0 / (1+k)`) | `1.0` | **H1 + H2 + H3** (tail-focused elution + balanced quant) |

## Implementation Notes (when approved)
- Add `decoy_loss_weight: float = 1.0` (default `1.0` for 100% backward compatibility) to `OnTheFlyElutionDecoySampler` (`training/on_the_fly_decoys.py`) setting `provenance["sample_weight"]` on emitted decoys (already honored in `training/modular.py` `batch_loss` — verify exact wiring + add unit test!).
- Evaluate on full held-out VAL (`1:99`, `1:999`, exact `IC50 I/II`, `half_life I` Spearman & Pearson, `CD8+`/`CD4+` T-cell, 9/9 `bio_priors`, 6/6 KO probes).
- **Success criterion:** Beat `L0_ref` on BOTH `IC50 II` (`+0.015+`) and `half_life I` (`+0.015+`) AND hold/improve `1:999 I/II` PPV with monotonic VAL progression across steps `500 → 1000 → 1500 → 2000`.
