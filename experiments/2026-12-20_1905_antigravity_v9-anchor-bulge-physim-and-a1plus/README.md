# 2026-12-20 Follow-Up: V9 Anchor-Pinned Bulge + Physical `m/z` IM (`A5`, `A6`) & `A1+` (`B1`, `B2`)

- **Date:** 2026-12-20
- **Agent / Model:** Antigravity (`Gemini Neon XHigh`)
- **Branch / Commit:** `feat/v9-generalizing-v13` (follow-up building directly on `experiments/2026-12-20_0900_antigravity_v9-generalizing-v4-causal-register-bakeoff`)
- **Spec:** [2026-12-20_v9-anchor-bulge-physim-and-a1plus.md](../agents/claude/plans/2026-12-20_v9-anchor-bulge-physim-and-a1plus.md)
- **Dataset / Curation Contract:** `2026-12-20_presto-v13-unified` (`hitlist==2.172.0`, `2,547,438` canonical `TEST` rows strictly dropped at compile time; **`test_accessed = False`**; held-out validation only).
- **Hardware Contract:** Dedicated GCP `a2-highgpu-1g` (`NVIDIA A100-SXM4-40GB`, `12 vCPU`, `85 GB RAM`, `150 GB pd-ssd`, `us-central1`), zero Modal GPU compute (Modal Volume `presto-checkpoints` used purely for passive artifact storage).
- **Status:** Launching Track 2 (`A5`, `A6`) immediately; launching Track 1 (`B1`, `B2`) immediately upon `A1` Step 3,500 completion (`~01:35Z`).

## Tested Conditions (All Full-Model End-to-End Trains, Zero Sidecars)

1. **`A5_v9_anchor_bulge_softpocket_physIM`** (`PrestoV8`, `M_5.3M` ~`11.4M` params, `3,000 × 512`, `lr=4.5e-4`): exact 1-to-1 upgrade over `A4_v9_sliding_softpocket_dualproc` adding **anchor-pinned bulge register mapping** (`anchor_pinned_bulge=True`, zero `mhc_class` branch) and **physical Mason–Schamp `m/z` + charge-FiLM IM head** (`physical_mz_im=True`) + **guaranteed `32 RT + 32 IM` per step** (`balanced_wave11_phys=True`).
2. **`A6_v9_anchor_bulge_L18M_physIM`** (`PrestoV8`, `d_model=320, n_layers=5, n_heads=8, d_ff=1280`, ~`18M` params, `3,500 × 512`, `lr=3.5e-4`): scaled capacity + compute test of the exact `A5` zero-IMGT causal DAG + MS physics architecture.
3. **`B1_a1plus_trackreg_cls2_khard`** (warm-started from converged `A1_v4_adapted_v13` Step 3,500 `last.pt`, `12.18M`, `2,500 × 192`, `lr=5e-5` cosine, `ema_decay=0.995`): unlocks all 3 task-aligned ranking losses (`elution_listwise_weight=0.25`, `quant_pairwise_rank_weight=0.30`, `tcell_ranking_weight=0.25`), raises `tcell_track_bias_l2_weight` (`0.02 → 0.50`), rebalances Class II quantitative BA (`2.0×`) and T-cell (`3.0×`, `2.6% → 6.3%` per class), and adds gentle hard-decoy mining (`k_hard=2, hard_pool_size=64, k_uniform=8, k_same=2`).
4. **`B2_a1plus_trackreg_cls2_khard_alleleswap`** (exact controlled ablation on `B1`, same `A1` Step 3,500 parent, `2,500 × 192`, `lr=5e-5` cosine, `ema_decay=0.995`): adds BOTH native cross-allele contrastive engines — `allele_diff_training` (`weight=0.25, pairs_per_class=24, hard_close_fraction=0.60`, directly supervising cross-allele `Δlog10(IC50)` for Class II!) and `allele_swap_training` (`weight=0.12, anchors_per_class=12, negatives_per_anchor=16`).

## Results

*(Live training in progress; will be populated with full `% SoTA` tables, per-example validation prediction dumps, and plots upon completion.)*
