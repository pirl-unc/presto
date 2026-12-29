# Wave L — Unified Register-Finding, Affinity & Large-N `v16` Screen

- **Experiment ID:** `2026-12-29_0145_antigravity_v9-wave-l-v16-unified-register-affinity`
- **Date:** 2026-12-29
- **Agent:** Antigravity
- **Git Commit:** `fc6714e3585f80a7c6079dcd7c7fd27e9cfae715`
- **Hardware:** `PRESTO_MODAL_GPU=H100!`
- **Dataset:** Standalone Hitlist `v16` (`SCHEMA_VERSION = 8`, `2026-12-28_hitlist-v16-open-release`, `test_accessed = False`)
- **Design Spec:** [2026-12-29_unified-register-affinity-and-largen-eval.md](../agents/antigravity/plans/2026-12-29_unified-register-affinity-and-largen-eval.md)

## Tested Arms (`1,000` Steps × `bs=4096`, `eval_every=500`, WSD `0.30`)

| Arm | Run Name | Condition | Modal App ID |
|---|---|---|---|
| `L0` | `L0_anchor_G1_msbio_v16_1000_s42` | Anchor (G1 + MSAssayLayer + disable_cudnn_sdpa + aux_every=2 + Large-N v16 eval) | `ap-ltnmTHAT4HFypux68EwQxs` |
| `L1` | `L1_exact_eq_part_G1_v16_1000_s42` | L0 + Unified Exact Equilibrium Partition-Function G1 (zero class split, rank=32 coop) | `ap-s0GDwTBv07be0GRNx9KLeS` |
| `L2` | `L2_binding_mlp_ctrl_G1_v16_1000_s42` | L0 + Diagnostic Readout-Only Control (unified binding_mlp, keeps EM pocket energy) | `ap-1mSznlFsUaY1PsHhU4XiQ5` |
| `L3` | `L3_exact_eq_part_G3_dp_v16_1000_s42` | L0 + Unified Exact Partition-Function G3 (Pairformer + Monotone DP, -log_Z/ln10) | `ap-LyUWdMwu2xc8LwjhXXTfO0` |
| `L4` | `L4_multiallele_lse_G1_v16_1000_s42` | L0 + Physical Additive Multi-Allele (logsumexp + round-robin MA hard decoys) | `ap-tUBLDLcBqK1ScHulqR0NJJ` |
| `L5` | `L5_hero_L15M_eq_lse_conf_erap_rna_v16_1000_s42` | Hero Synthesis: L1 exact-eq G1 + L4 logsumexp MA + L_15M + Conf k=3 + fast ERAP + RNA | `ap-LtARdYRTi29EHzGxXSrFkQ` |
