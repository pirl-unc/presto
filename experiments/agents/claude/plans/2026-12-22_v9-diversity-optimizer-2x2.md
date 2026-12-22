# Spec: Presto V9 2×2 Factorial Tier-1 Fast Screen — Primary-Pool Diversity × Muon+WSD Optimizer (`F4`–`F6` vs `F0`)

- **Date:** 2026-12-22
- **Experiment ID:** `2026-12-22_1315_antigravity_v9-diversity-optimizer-2x2`
- **Tier:** **Tier 1 — Fast Screen** (`M11M`, `d=256, L=4, h=8, ff=1024`, `1,500` steps × `bs=512`, `~$6–$7/arm` on GCP Spot A100-40GB)
- **Dataset & Embargo:** Hitlist v13 (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), `test_accessed = False`, zero sidecars, zero `run_id` tables, zero runtime provenance enrichment, `mhcseqs==2.63.0`.
- **Shared Control Anchor:** `F0_anchor_surface100` (`experiments/2026-12-22_1115_antigravity_v9-forensics-fast-screen`, exact same seed=42, `M11M`, `imgt_surface100`, `mhcseqs==2.63.0`, Hitlist v13, `1,500` steps).

## Motivation
1. **Minibatch Diversity Audit (`scripts/runplz_presto_v6.py:2841-2848`):**
   While auxiliary/smaller pools (stability, T-cell, Q1, bulk, APC, Wave 10/11) are already stratified, all 6 primary pools (`elut_i`, `elut_ii`, `aff_quant_i`, `aff_qual_i`, `aff_quant_ii`, `aff_qual_ii`) use raw uniform `rng.sample`. Auditing the actual Hitlist v13 shards confirmed severe skew:
   - `binding_and_stability_cls2` (`63,267` quant rows → `658` `(mhc, endpoint, detector, is_exact)` buckets): top-5 buckets take `16.0%` raw vs `4.9%` sqrt; exact fluorescence IC50 lifts `8.2% → 11.7%`; censored bounds lift `7.8% → 14.5%`; non-human doubles `3.5% → 7.1%`.
   - `binding_and_stability_cls1` (`186,027` quant rows → `866` buckets): top-5 concentration drops `8.7% → 3.1%`.
   - `elution_ms_positives_cls1`: raw sampling is `75.6%` multi-allelic / `24.4%` monoallelic and `53.2%` 9-mer dominated (`top5 = 14.1%`). Splitting `elut_i` into `35%` monoallelic + `65%` multi-allelic and sqrt-stratifying by `(mhc_key, len_bin)` cuts top-5 dominance to `5.4%`, lifts unambiguous monoallelic Class I MS to `35%`, and balances `8 / 9 / 10 / 11+mer` lengths (`14.6 / 41.4 / 21.2 / 22.8%`).
   - `elution_ms_positives_cls2`: preserves the existing monoallelic warmup (`80% → 50%`) and short/long length curriculum (`65% → natural`) while sqrt-stratifying by `mhc_key` inside each view (cutting top-5 dominance from `23.4% → 11.9%` and lifting `HLA-DQ`, `HLA-DP`, `DRB3/4/5`, and non-human alleles every step).
2. **Optimizer & Schedule (`CompositeMuonAdamW` + WSD):**
   - `PrestoV8` mixes 2D Transformer/MLP hidden matrices, sparse embeddings, 3D bilinear pocket contact tensors (`direct_bilinear.slot_w`, currently hit with `wd=1e-2` and only `1.5×` LR vs Track 1's `wd=0.0` / `2.5×` LR), and biophysical scalars.
   - `torch.optim.Muon` (native in PyTorch 2.9 on our A100 VMs, `momentum=0.95`, `nesterov=True`, `ns_steps=5`, `adjust_lr_fn="match_rms_adamw"` per Moonlight `arXiv:2502.16982`) orthogonalizes 2D hidden updates (`ndim == 2`, `min(shape) >= 8`, non-embedding/non-output-table), preventing dominant `elution` directions from drowning out subtler `IC50 II` / rare-allele subspaces.
   - Non-Muon params run fused `AdamW(betas=(0.9, 0.95))` for fast adaptation across curriculum shifts (`focal_g` at 30%, `k_hard` ramp, monoallelic warmup), with decoupled `direct_bilinear` (`lr_mult=2.5, wd=0.0`) and fixed `scalar_keys` matching open-groove presentation scalars.
   - WSD schedule (`150`-step warmup, flat peak through `75%` = Step `1,125`, cosine decay `1.0 → 0.05` over final `25%`) boosts early convergence and enables seamless continuation into Tier-2/Tier-3.
3. **2×2 Interaction Hypothesis:**
   Muon's spectral orthogonalization is hypothesized to interact positively with diverse minibatches: when every step spans diverse alleles, species, detectors, and lengths, the gradient matrix has higher effective rank across biological subspaces for Newton–Schulz to equalize.

## 2×2 Factorial Matrix (All `M11M`, `imgt_surface100`, `1,500` steps × `bs=512`, `seed=42`, `mhcseqs==2.63.0`, Hitlist `v13`)

| Arm | `stratified_primary_sampling` | `optimizer_type` / `lr_schedule` | Design Cell |
|---|---|---|---|
| **`F0_anchor_surface100`** *(shared control)* | `False` | `adamw` (`beta2=0.999`, `cosine`) | `(0, 0)` Anchor |
| **`F4_diverse_batch`** | **`True`** | `adamw` (`beta2=0.999`, `cosine`) | `(1, 0)` Diversity only |
| **`F5_muon_opt`** | `False` | **`muon_adamw`** (`beta2=0.95`, `bilinear 2.5×/wd=0`, **`wsd`**) | `(0, 1)` Optimizer + WSD only |
| **`F6_diverse_muon`** | **`True`** | **`muon_adamw`** (`beta2=0.95`, `bilinear 2.5×/wd=0`, **`wsd`**) | `(1, 1)` Interaction |

## Evaluation & Promotion Criteria
- Compare matched-step learning curves at Steps `250, 500, 750, 1000, 1250, 1500` (early convergence speed + final rolling last-3 median `% SoTA`), per-example `.npz` paired bootstrap 95% CIs vs `F0`, `XSp` cross-species generalization, rare-allele Class II (`DQ`/`DP`/`DRB3`/`DRB4`) & fluorescence calibration, `RT_unseen`, `IM`, and `biological_causality`.
- Combine proven winners from `F0`–`F3` (groove tier + `TopoPres` + `CleanFluor`) and `F4`–`F6` (diversity + `Muon+WSD`) into the Tier-2 `Detailed` (`L18M`, `3,500` steps) synthesis.
