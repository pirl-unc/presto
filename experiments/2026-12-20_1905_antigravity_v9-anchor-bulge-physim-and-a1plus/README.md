# 2026-12-20 Follow-Up: V9 Anchor-Pinned Bulge + Physical `m/z` IM (`A5`, `A6`) & `A1+` (`B1`, `B2`)

- **Date:** 2026-12-20
- **Agent / Model:** Antigravity (`Gemini Neon XHigh`)
- **Branch / Commit:** `feat/v9-generalizing-v13` (follow-up building directly on `experiments/2026-12-20_0900_antigravity_v9-generalizing-v4-causal-register-bakeoff`)
- **Spec:** [2026-12-20_v9-anchor-bulge-physim-and-a1plus.md](../agents/claude/plans/2026-12-20_v9-anchor-bulge-physim-and-a1plus.md), [2026-12-20_unified-prior-96grid-and-union58.md](../agents/claude/plans/2026-12-20_unified-prior-96grid-and-union58.md)
- **Dataset / Curation Contract:** `2026-12-20_presto-v13-unified` (`hitlist==2.172.0`, `2,547,438` canonical `TEST` rows strictly dropped at compile time; **`test_accessed = False`**; held-out validation only).
- **Hardware Contract:** Dedicated GCP Spot `a2-highgpu-1g` (`NVIDIA A100-SXM4-40GB`, `12 vCPU`, `85 GB RAM`, `150 GB pd-balanced`, `us-central1`), zero Modal GPU compute (Modal Volume `presto-checkpoints` used purely for passive artifact storage).
- **Status:** `A5`, `A6`, `B1`, `B2` live on GCP Spot A100s; launching `A7` (unified strongly-prior-initialized 96-slot zero-IMGT register head) and `B3` (`mhcseqs_union58` restoring `β57`/`β82` on `A1+`).

## Tested Conditions (All Full-Model End-to-End Trains, Zero Sidecars)

1. **`A5_v9_anchor_bulge_softpocket_physIM`** (`PrestoV8`, `M_5.3M` `11.42M` params, `3,000 × 512`, `lr=4.5e-4`): exact 1-to-1 upgrade over `A4_v9_sliding_softpocket_dualproc` adding **anchor-pinned bulge register mapping** (`anchor_pinned_bulge=True`, zero `mhc_class` branch) and **physical Mason–Schamp `m/z` + charge-FiLM IM head** (`physical_mz_im=True`) + **guaranteed `32 RT + 32 IM` per step** (`balanced_wave11_phys=True`).
2. **`A6_v9_anchor_bulge_L18M_physIM`** (`PrestoV8`, `d_model=320, n_layers=5, n_heads=8, d_ff=1280`, `18.74M` params, `3,500 × 512`, `lr=3.5e-4`): scaled capacity + compute test of the exact `A5` zero-IMGT causal DAG + MS physics architecture.
3. **`A7_v9_unified_prior_96grid`** (`PrestoV8`, `M_5.3M` `~11.6M` params, `3,000 × 512`, `lr=4.5e-4`): exact 1-to-1 upgrade over `A5` adding a **96-slot (`48+48`, `~1.85 aa/slot`) high-res groove grid** (resolving `β57`/`β82` without IMGT tables) + **`unified_register_priors=True`** (strong 5-parameter sequence-only Step-0 ridge init `κ_N/κ_C/w_0/γ_short/γ_long`, openness-coupled PFR gating with per-allele rim residual, openness-conditioned dual pocket contact basis `G_closed(P2/PΩ) ↔ G_open(P1/P4/P6/P7/P9)` + rank-8 per-allele delta + class-stratified polymorphism entropy init; exact `seqonly_class_invariance == 0.0`).
4. **`B1_a1plus_trackreg_cls2_khard`** (warm-started from converged `A1_v4_adapted_v13` Step 3,500 `last.pt`, `12.18M`, `2,500 × 192`, `lr=5e-5` cosine, `ema_decay=0.995`): unlocks all 3 task-aligned ranking losses (`elution_listwise_weight=0.25`, `quant_pairwise_rank_weight=0.30`, `tcell_ranking_weight=0.25`), raises `tcell_track_bias_l2_weight` (`0.02 → 0.50`), rebalances Class II quantitative BA (`2.0×`) and T-cell (`3.0×`, `2.6% → 6.3%` per class), and adds gentle hard-decoy mining (`k_hard=2, hard_pool_size=64, k_uniform=8, k_same=2`).
5. **`B2_a1plus_trackreg_cls2_khard_alleleswap`** (exact controlled ablation on `B1`, same `A1` Step 3,500 parent, `2,500 × 192`, `lr=5e-5` cosine, `ema_decay=0.995`): adds BOTH native cross-allele contrastive engines — `allele_diff_training` (`weight=0.25, pairs_per_class=24, hard_close_fraction=0.60`, directly supervising cross-allele `Δlog10(IC50)` for Class II!) and `allele_swap_training` (`weight=0.12, anchors_per_class=12, negatives_per_anchor=16`).
6. **`B3_a1plus_union58_allelediff`** (exact controlled ablation on `B2`, same `A1` Step 3,500 parent, `2,500 × 192`, `lr=5e-5` cosine, `ema_decay=0.995`): upgrades `imgt_pocket_slot_scheme` from `mhcseqs_union46` → `mhcseqs_union58` via exact zero-shift `allow_interaction_expansion=True` migration, restoring the 12 dropped Class II rim/pocket slots (**including `β57` and `β82`**, directly motivated by `A1` `.npz` autopsy showing 3 of the bottom 5 Class II IC50 alleles are non-Asp57 alleles `DRB1*09:01`, `DRB3*01:01`, `DRB1*04:05`).

## Results

*(Live training in progress; will be populated with full `% SoTA` tables, per-example validation prediction dumps, and plots upon completion.)*
