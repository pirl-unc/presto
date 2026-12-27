# 2026-12-27 Wave I: Standalone Hitlist `v15` (`SCHEMA_VERSION = 6`) Tier-1 Single-Factor Screen (`I0`–`I12`)

- **Agent/Model:** Antigravity
- **Status:** Launching (`13` single-factor arms × `1,000` steps × `bs=1024` on Modal `H100!`)
- **Plan Spec:** [2026-12-27_wave-i-v15-tier1-screen.md](../agents/claude/plans/2026-12-27_wave-i-v15-tier1-screen.md)
- **Dataset Contract:** Standalone `presto-checkpoints/2026-12-27_hitlist-v15-open-release/` (`SCHEMA_VERSION = 6`, `13/13` byte-verified files, `710.1 MiB`, `protected_embargo_peptides.json.gz`, `test_accessed = False`, zero `v14b` supplement, zero external teachers, zero `run_id` tables).
- **Hardware Contract:** Requested `PRESTO_MODAL_GPU=H100!`; observed hardware to be recorded from container logs on closeout.
- **Reproducibility Bundle:** `reproduce/launch.sh`, `reproduce/launch.json`, `reproduce/source/launch_wave_i_v15_tier1_screen.py`.

## Tested Conditions (`I0`–`I12`)
See `reproduce/launch.json` for exact commands, commit SHA, and Modal App IDs.

## Results & Closeout
*Pending completion (~2h wall clock). Closeout checklist:*
1. Pull `val_trajectory.jsonl` + `val_predictions.npz` + `last.pt` from `presto-checkpoints`.
2. Generate summary tables (`summary_wave_i_sota.json` / `.csv`), 4,000-resample paired bootstraps, `#243`/`#278`/`chen_2020_b51` `P2-Pro` vs. `P2-Ala` breakdown, and unlabeled background `std(logit)` / Guo `T` / per-locus `HLA-A/B/C` calibration diagnostics.
3. Update this README and register the completed table in `experiments/experiment_log.md`.
