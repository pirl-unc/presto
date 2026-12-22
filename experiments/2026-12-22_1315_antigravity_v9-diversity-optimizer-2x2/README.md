# Presto V9 2×2 Tier-1 Fast Screen: Primary-Pool Diversity × Muon+WSD Optimizer (`F4`–`F6` vs `F0`)

- **Experiment ID:** `2026-12-22_1315_antigravity_v9-diversity-optimizer-2x2`
- **Date:** 2026-12-22
- **Agent / Model:** Antigravity
- **Tier:** **Tier 1 — Fast Screen** (`M11M`, `1,500` steps × `bs=512`, `lr=3.5e-4`, `seed=42`, `~$6–$7/arm` on GCP Spot A100-40GB)
- **Dataset & Embargo:** Hitlist v13 (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), `test_accessed = False`, `mhcseqs==2.63.0`, zero sidecars, zero `run_id` tables, zero runtime provenance enrichment.
- **Hardware:** Dedicated GCP Spot `a2-highgpu-1g` (`NVIDIA A100-SXM4-40GB`, `pytorch-2-9-cu129-ubuntu-2404-nvidia-580`, `--auto-resume`, `--max-run-duration=7h`, `--instance-termination-action=DELETE`, `--poweroff-when-done`). Zero Modal GPU compute.
- **Spec:** [2026-12-22_v9-diversity-optimizer-2x2.md](../agents/claude/plans/2026-12-22_v9-diversity-optimizer-2x2.md)
- **Shared Control Anchor (`(0, 0)`):** `F0_anchor_surface100` in [2026-12-22_1115_antigravity_v9-forensics-fast-screen](../2026-12-22_1115_antigravity_v9-forensics-fast-screen/README.md).

## 2×2 Factorial Arms

| Arm | Cell | `stratified_primary_sampling` | Optimizer & Schedule | Status |
|---|---|---|---|---|
| **`F0_anchor_surface100`** | `(0, 0)` | `False` (raw `rng.sample`) | `AdamW(beta2=0.999)` + `cosine` | Running (shared anchor) |
| **`F4_diverse_batch`** | `(1, 0)` | **`True`** (6-pool zero-RAM sqrt diversity: allele/species/detector/qualifier/length + 35% Class I mono) | `AdamW(beta2=0.999)` + `cosine` | Launching |
| **`F5_muon_opt`** | `(0, 1)` | `False` | **`CompositeMuonAdamW`** (`Muon` `match_rms_adamw` on 2D hidden matrices + `AdamW(beta2=0.95)` + `direct_bilinear` `2.5×/wd=0`) + **`WSD`** (`75%` flat + `25%` cosine decay) | Launching |
| **`F6_diverse_muon`** | `(1, 1)` | **`True`** | **`CompositeMuonAdamW`** + **`WSD`** | Launching |

## Status
Pending Step 1,500 completion, per-example `.npz` prediction dump + paired bootstrap 95% CIs vs `F0`, and full interaction analysis (`F4 - F0`, `F5 - F0`, `(F6 - F4) - (F5 - F0)`).
