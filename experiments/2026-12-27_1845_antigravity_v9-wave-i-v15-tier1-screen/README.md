# 2026-12-27 Wave I: Standalone Hitlist `v15` (`SCHEMA_VERSION = 6`) Tier-1 Single-Factor Screen (`I0`–`I12`)

- **Agent/Model:** Antigravity
- **Status:** Active (`13/13` single-factor arms running on `NVIDIA H100 80GB HBM3 (79.19 GB)`, commit `86594435`)
- **Plan Spec:** [2026-12-27_wave-i-v15-tier1-screen.md](../agents/claude/plans/2026-12-27_wave-i-v15-tier1-screen.md)
- **Handoff Doc:** [handoff_wave_i_v15_2026-12-27.md](../../tasks/handoff_wave_i_v15_2026-12-27.md)
- **Dataset Contract:** Standalone `presto-checkpoints/2026-12-27_hitlist-v15-open-release/` (`SCHEMA_VERSION = 6`, `13/13` byte-verified files, `710.1 MiB`, `protected_embargo_peptides.json.gz`, `test_accessed = False`, zero `v14b` supplement, zero external teachers, zero `run_id` tables).
- **Hardware Contract:** Requested `PRESTO_MODAL_GPU=H100!`; observed `NVIDIA H100 80GB HBM3 (79.19 GB)`.
- **Reproducibility Bundle:** `reproduce/launch.sh`, `reproduce/launch.json`, `reproduce/source/launch_wave_i_v15_tier1_screen.py`.

## Tested Conditions & Live Modal Apps (`I0`–`I12`)
| Arm | Modal App ID | Run Name | Single Factor vs. `I0` |
|---|---|---|---|
| `I0` | `ap-U6fpGoPHhcH6cgZtb3Gc7M` | `I0_anchor_G1_v15_1k_bs1024_s42` | Frozen Anchor (`G1`, standalone `v15`) |
| `I1` | `ap-PtqZwPxI8yYaGZYNV24OJ0` | `I1_arch_G3_pairformer_v15_1k_bs1024_s42` | `G1 → G3` (`pairformer_monotone_dp`) |
| `I2` | `ap-K0aRe7XKLjW1NoryyWhXrx` | `I2_arch_G0_sliding_v15_1k_bs1024_s42` | `G1 → G0` (`sliding_softpocket`) |
| `I3` | `ap-UbgXUyVFvdx4LU8tdAAeNp` | `I3_scale_L15M_G1_v15_1k_bs1024_s42` | `M_5.3M → L_15M` (`~30M`) |
| `I4` | `ap-jzQKe1swAzrC7TN7Expqm9` | `I4_shared_enc_G1_v15_1k_bs1024_s42` | `--dedicated-ms-encoder` OFF |
| `I5` | `ap-0Kr0QEUwnq3fg4Kj8zPuLB` | `I5_mech_erap_G1_v15_1k_bs1024_s42` | `--use-mechanistic-erap-module` (`#280`) |
| `I6` | `ap-YriLDd3oJsTtd8wzczDuUw` | `I6_src_expr_G1_v15_1k_bs1024_s42` | `--use-source-expression` |
| `I7` | `ap-OtIdXUh2FVO0cAl0Dxi2da` | `I7_ind_ms_243_G1_v15_1k_bs1024_s42` | `#243` Indirect Elution & Bulk MS Intensity |
| `I8` | `ap-wlZRg1HlnBFcSoRlmPxKtW` | `I8_ind_proc_278_G1_v15_1k_bs1024_s42` | `#278` Indirect In-Vitro Processing |
| `I9` | `ap-oeT0YWsnu53yfbR2r6CikT` | `I9_ind_yeast_278_G1_v15_1k_bs1024_s42` | `#278` Indirect Yeast Display Binding |
| `I10` | `ap-YzvTIWPb5Y2gEH6iLPHjnl` | `I10_ind_nk_278_G1_v15_1k_bs1024_s42` | `#278` Indirect NK Libraries |
| `I11` | `ap-44i6UgF36qJHhmPTATChcF` | `I11_tcr_2x_G1_v15_1k_bs1024_s42` | `--tcr-infonce-weight 0.30` (2×) |
| `I12` | `ap-MVtUega15NF7trCFKgrpb3` | `I12_wide_flank_G1_v15_1k_bs1024_s42` | `--wide-flank-conv` (`±13 aa` full `flank_window=12`) |

## Results & Closeout
*Pending completion (~2h wall clock). Closeout checklist:*
1. Pull `val_trajectory.jsonl` + `val_predictions.npz` + `last.pt` from `presto-checkpoints`.
2. Generate summary tables (`summary_wave_i_sota.json` / `.csv`), 4,000-resample paired bootstraps, `#243`/`#278`/`chen_2020_b51` `P2-Pro` vs. `P2-Ala` breakdown, and unlabeled background `std(logit)` / Guo `T` / per-locus `HLA-A/B/C` calibration diagnostics.
3. Update this README and register the completed table in `experiments/experiment_log.md`.
