# Wave L Attempt 2 — Unified Register-Affinity, Competitive Langmuir Loading & Large-N `v16` Screen (GCP Flex-Start `H100`)

- **Experiment ID:** `2026-12-29_1700_antigravity_v9-wave-l-attempt2-gcp`
- **Date:** 2026-12-29
- **Agent:** Antigravity
- **Hardware:** `1× NVIDIA H100 80GB HBM3` (`a3-highgpu-1g`, GCP `FLEX_START`, `us-central1-c/a/b`, `--max-run-duration=21600s` = `6h` auto-delete cap)
- **Private Bucket:** `gs://presto-wave-l-357760984037-20261229/` (isolated service account `presto-wave-l-20261229@lccc-rubinsteyn-vincent-labs.iam.gserviceaccount.com`)
- **Dataset:** Rebuilt Hitlist `v16` (`SCHEMA_VERSION = 8`, `2.223.0`, containing `training_set_overlap` tags for the `993`-row `0%`-overlap Class II BA validation panel) + `expanded_stability_val.parquet` (`1,214` Class I HL + `400` Jappe `Td50`) + canonical validation panels; `test_accessed = False`, UNC NUT strictly sealed.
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

## Tested Arms (`1,000` Steps × `bs=4096`, `50:1` Shared-Bank, `eval_every=500`, WSD `0.30`)

| Arm | Run Name | Single Factor vs. `L0` | Status |
|---|---|---|---|
| `L0` | `L0_anchor_G1_msbio_v16_1000_s42` | Clean `G1` anchor (`langmuir_occupancy`, `--separate-nk-head`, `MSAssayLayer`, v2 censoring) | Canary first |
| `L1` | `L1_exact_eq_part_G1_v16_1000_s42` | `exact_equilibrium_partition` `G1` (`rank=32` cooperative pocket energy, pinned $\beta=\ln 10$, zero class split) | Pending canary |
| `L2` | `L2_binding_mlp_ctrl_G1_v16_1000_s42` | Diagnostic readout-only control (`--readout-mode binding_mlp`) | Pending canary |
| `L3` | `L3_exact_eq_part_G3_dp_v16_1000_s42` | `exact_equilibrium_partition` `G3` (`PairformerMonotoneDP`, `-log_Z / ln(10)`, fixed `(P1, P9)` span) — final shootout vs. `L1` | Pending canary |
| `L4` | `L4_multiallele_lse_G1_v16_1000_s42` | Physical additive multi-allele (`--bag-agg-mode logsumexp` + round-robin MA hard decoys) | Pending canary |
| `L5` | `L5_hero_L15M_eq_lse_conf_erap_rna_v16_1000_s42` | Hero synthesis (`L_15M` 34.7M + Conformer `k=3` + `L1` + `L4` + fast ERAP + Source RNA, `lr=5.0e-4`) | Pending canary |
