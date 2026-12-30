# Wave F — Unified-Harness Frontrunner Verification & Synthesis on Hitlist `v19` (`schema=12`)

- **Experiment ID:** `2026-12-30_1800_antigravity_v9-wave-f-v19-frontrunners-gcp`
- **Agent / Model:** Antigravity
- **Status:** RUNNING (`8/8` arms live on GCP Flex-Start `1× NVIDIA H100 80GB HBM3`, `a3-highgpu-1g`, `us-central1-a/c`, `1,000` steps × `bs=4096`, `7.0h` cap)
- **Dataset Contract:** **Hitlist `v19` (`schema_version = 12`)** staged at `gs://pirl-presto/shared/inputs/2026-12-30_v19-schema12/inputs.tar` (`test_accessed = False`; canonical `TEST`, `zero_shot_ptm_holdout`, and UNC NUT strictly sealed).
  - Enforces schema-12 `eligibility_status == "admitted"` on `mhc_ms_peptides` (blocking 651k non-admitted / `technical_standard_irt` / `background_control` rows while admitting `+340k` Orbitrap Astral / FAIMS-DIA / diaPASEF rows).
  - Admits schema-11 native reviewed `interval`/`ordinal` affinity bounds (`437` train + `127` val) while quarantining `conflict` (`1`) fail-closed, with `--apply-curated-band-intervals` OFF (`M0b` retired).
  - Admits `382,784` exact Østerbye 2020 Class II `peptide_microarray_fluorescence` binding spots as pure Stage-1 `pmhc_quantity:peptide_microarray` (zero MS/processing gradient) while quarantining `28` `unavailable` QC sentinels.
- **Purpose:** Verify end-to-end parity & improvement of our favorite proven architectures on the refactored, unified codebase (`-85k LOC` Phase 1 + Phase 2 cleanup, unified Stage 1→3 kernels, fixed `tcr_pep_proj` `std=0.05` init, always-on Arrhenius `4–37°C` kinetics, and Boltzmann thermal survival) and test clean synthesis combinations without `M0b`.

## Arms (`8` × `1,000` Steps, Remote H100 14-Panel + Codex 676 Auto-Eval)

| Arm | Variant vs. `F0` | Hypothesis |
|---|---|---|
| **`F0`** | Pure `M1a` (`G1 + RoPE + P3 + P4`, `M_5.3M`, `lr=5.5e-4`, no `M0b`) | Regression & parity anchor on refactored unified codebase + `v19`. |
| **`F1`** | `F0 + M3b` (`--pfr-pos-mode exp_decay_hbond`) | Wave M2 `#1` winner freed from `M0b`'s `-3 pp` handicap. |
| **`F2`** | `F0 + M2b_bag` (`--bag-agg-mode bag_locus_logsumexp`) | Wave M2 `#2` winner (`126.5%` BA-4, `0.513/0.497` Codex 676) freed from `M0b`. |
| **`F3`** | `F0 + M3b + M2b_bag` | Core synthesis stacking both orthogonal Wave M2 winners. |
| **`F4`** | `F3 + --thermodynamic-thermal-anchor` | Single-factor test of `Td50 ↔ half_life ↔ Kd` coupling + learnable `tau_m` Boltzmann melt. |
| **`F5`** | `F3 + D_C2b` (`--use-qk-norm --use-rmsnorm --dropout 0.02 --conformer-kernel-size 3`) | Single-cluster test of Wave D's `#1` `M_5.3M` Step-500 breakout (`89.0%` M6, `0.573` noC2, `0.346` SA1, `0.500` Tm, `11/11` causality) stacked on `F3`. |
| **`F6`** | `F3 + D_B3` (`L_15M (d=384, lr=4.5e-4) + --ms-encoder-mode shared_rope_adapter_detach_fly`) | Single-cluster test of Wave D's `#1` `L_15M` Step-500 breakout (`0.167` SA2, `0.581` TC2, `0.931` RT, `100%` PDB, `11/11` causality) stacked on `F3`, accelerated by our 800× `index_select` MS gather & compiled `ms_adapter`. |
| **`F7`** | **Grand `11/11`-Causality Synthesis:** `F3 + D_B3 + D_C2b + D_D2` (`--tcr-pep-surface-mode core_rel_surface_physchem`) `+ --thermodynamic-thermal-anchor` | Combines all five orthogonal `11/11`-causality winners from Waves M1/M2/D (`M1a + M3b + M2b_bag + D_B3 + D_C2b + D_D2 + thermal anchor`) on `v19`. |

## Reproducibility
- Launcher: `reproduce/launch_gcp.py` / `reproduce/launch.sh`
- Worker & startup: `reproduce/worker.py`, `reproduce/startup.sh`
- Input manifests: `results/inputs-tar.json`, `results/input-sha256.json`
- GCS bucket prefix: `gs://pirl-presto/runs/2026-12-30_1800_antigravity_v9-wave-f-v19-frontrunners-gcp/`
