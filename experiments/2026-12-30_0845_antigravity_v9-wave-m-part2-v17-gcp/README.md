# Wave M-Part 2 — Core-Relative PFR, Exact Equilibrium Register Partition & Bag-Level Multi-Allele Langmuir (`v17`, `1,000` Steps, GCP `H100`)

- **Experiment ID:** `2026-12-30_0845_antigravity_v9-wave-m-part2-v17-gcp`
- **Date:** 2026-12-30
- **Agent / Model:** Antigravity
- **Dataset Contract:** Hitlist `v17` (`schema_version = 10`, `hitlist 2.236.0`, `gs://pirl-presto/shared/inputs/2026-12-30_v17-schema10/inputs.tar`, `sha256 = f4f242e87f307ff33e60aee18a8b25b7affa6074c6b436fec79be5fa61eba4d8`), `test_accessed = False` (canonical `TEST`, `zero_shot_ptm_holdout`, and UNC NUT strictly sealed).
- **Hardware Contract:** `7 × (1× NVIDIA H100 80GB HBM3)` (`a3-highgpu-1g`, GCP `FLEX_START`, `us-central1-c` / `us-central1-a` preferred, `max-run-duration = 21600s`, `DELETE` on termination).
- **Remote Evaluation Contract:** Zero local laptop compute — every H100 VM automatically runs `scripts/eval_v16_disjoint_checkpoints.py --device cuda` (~15s) right after Step 1,000 using `gs://pirl-presto/shared/eval_assets/2026-12-30_disjoint-eval-assets.tar.gz` (`sha256 = eb316a4b...`) and uploads `disjoint_14panel_eval.json` (all 14 strictly mutually-disjoint `% of External SoTA` panels + Codex `676`-row Class II panel) straight to `gs://pirl-presto/runs/2026-12-30_0845_antigravity_v9-wave-m-part2-v17-gcp/arms/<arm>/result/`.

## Frozen Anchor & Strict Single-Factor Arms (`7` Arms × `1,000` Steps × `bs=4096`)

**Frozen Anchor (`M_star`)** promotes the two proven Wave M-Part 1 winners onto the `v17` `G1 + P3 + P4` anchor (`lr=5.5e-4`, `wsd_decay_frac=0.35`, `aux_every_k_steps=1`, `50:1` Shared-Bank, `langmuir_occupancy`, `MSAssayLayer`, `--separate-nk-head`):
- `--sequence-pos-encoding rope` (`M1a`, `99.4%` Mean-14 / `101.1%` Median-14 External SoTA in Wave M-Part 1)
- `--apply-curated-band-intervals` (`M0b`, `+0.034` Codex optical ρ, `102/102` PDB)

| Arm | Idea | Single Factor vs. `M_star` | Hypothesis |
|---|---|---|---|
| **`M_star`** | Anchor | *(none — frozen synthesis `M0 + M1a + M0b`)* | Confirms clean stacking of `RoPE` + `377` curated band intervals (`>100%` Mean-14 target). |
| **`M3a`** | Idea 3A (Core-Rel PFR) | `--pfr-pos-mode discrete_slots` | Explicit `{P-1, P-2, P-3+}` and `{P10, P11, P12+}` flank slots fused into `PFRGrooveRimAttention`. |
| **`M3b`** | Idea 3B (Core-Rel PFR) | `--pfr-pos-mode exp_decay_hbond` | Continuous 3-scale learnable exponential decay kernels (`[0.15, 0.50, 1.50]`) + explicit `P-1`/`P10` groove-rim H-bond contact readout. |
| **`M4a`** | Idea 4A (Register FE) | `--register-free-energy-mode exact_equilibrium_partition --boltzmann-kd-residual-bound 0.0` | Pure grand-canonical register partition function `log10_kd = prior_bias + F_reg` (0 readout residual). |
| **`M4b`** | Idea 4B (Register FE) | `--register-free-energy-mode exact_equilibrium_partition --boltzmann-kd-residual-bound 0.5` | Exact register equilibrium partition + bounded `±0.5 log10 nM` cooperativity residual. |
| **`M2a_bag`** | Idea 2A-Rev (Multi-Allele) | `--bag-agg-mode bag_langmuir_logsumexp` | Fixes Wave M-Part 1's `6× pi_bg` non-binder inflation by applying `pi_bg` & `basal_logit` ONCE per peptide bag after `logsumexp`. |
| **`M2b_bag`** | Idea 2B-Rev (Multi-Allele) | `--bag-agg-mode bag_locus_logsumexp` | Bag-level Langmuir `pi_bg` + sequence-grounded bag-centered locus expression prior with `0.05` zero-mean centering reg (prevents `-2.5` `tanh` saturation). |

## Reproducibility
- Dry-run preflight: `./reproduce/launch.sh`
- Launch all 7 arms on GCP Flex-Start H100s: `./reproduce/launch.sh --launch`
- Status: **PREFLIGHT / LAUNCHING** (results will be written here upon completion).
