# Wave M-Part 2 — Core-Relative PFR, Exact Equilibrium Register Partition & Bag-Level Multi-Allele Langmuir (`v17`, `1,000` Steps, GCP `H100`)

- **Experiment ID:** `2026-12-30_0845_antigravity_v9-wave-m-part2-v17-gcp`
- **Date:** 2026-12-30
- **Agent / Model:** Antigravity
- **Status:** **COMPLETE (`7/7` arms finished `1,000` steps + remote H100 14-panel eval; `0` stray VMs)**
- **Dataset Contract:** Hitlist `v17` (`schema_version = 10`, `hitlist 2.236.0`, `gs://pirl-presto/shared/inputs/2026-12-30_v17-schema10/inputs.tar`, `sha256 = f4f242e87f307ff33e60aee18a8b25b7affa6074c6b436fec79be5fa61eba4d8`), `test_accessed = False` (canonical `TEST`, `zero_shot_ptm_holdout`, and UNC NUT strictly sealed).
- **Hardware Contract:** `7 × (1× NVIDIA H100 80GB HBM3)` (`a3-highgpu-1g`, GCP `FLEX_START`, `us-central1-c` / `us-central1-a`, `max-run-duration = 21600s`, `DELETE` on termination; all 7 VMs deleted cleanly upon completion). Runtime `3.24h–5.08h` per arm.
- **Remote Evaluation Contract:** Zero local laptop compute — every H100 VM automatically ran `scripts/eval_v16_disjoint_checkpoints.py --device cuda` right after Step 1,000 using `gs://pirl-presto/shared/eval_assets/2026-12-30_disjoint-eval-assets.tar.gz` (`sha256 = eb316a4b...`) and uploaded `disjoint_14panel_eval.json`, `summary.json`, `telemetry.jsonl`, and `val_trajectory.jsonl` to `gs://pirl-presto/runs/2026-12-30_0845_antigravity_v9-wave-m-part2-v17-gcp/arms/<arm>/result/` (mirrored locally under `results/arms/` and summarized in `results/wave_m_part2_complete_summary.json`).

## Frozen Anchor & Strict Single-Factor Arms (`7` Arms × `1,000` Steps × `bs=4096`)

**Frozen Anchor (`M_star`)** promoted Wave M-Part 1's `M1a` (`--sequence-pos-encoding rope`) + `M0b` (`--apply-curated-band-intervals`) onto the `v17` `G1 + P3 + P4` anchor (`lr=5.5e-4`, `wsd_decay_frac=0.35`, `aux_every_k_steps=1`, `50:1` Shared-Bank, `langmuir_occupancy`, `MSAssayLayer`, `--separate-nk-head`). Each arm varied strictly one factor vs. `M_star`:

| Arm | Single Factor vs. `M_star` | Mean-14 | Med-14 | Elut-4 | BA-4 | TC-5 | Matched-6 | Causality | PDB-102 | Codex 676 (`ρ` pool / WA, bias) | Hrs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`M_star`** | Anchor (`M1a + M0b`) | `96.7%` | `97.0%` | `75.0%` | `121.0%` | `88.9%` | `87.9%` | `10/11` | `97.1%` | `.470 / .463` (`+.007`) | `4.33` |
| **`M3b`** | `--pfr-pos-mode exp_decay_hbond` | **`99.2%`** | `98.0%` | **`76.2%`** | `123.0%` | `91.3%` | **`93.7%`** | **`11/11`** | `99.0%` | `.496 / .457` (`+.002`) | `4.40` |
| **`M2b_bag`** | `--bag-agg-mode bag_locus_logsumexp` | `97.9%` | `98.3%` | `70.7%` | **`126.5%`** | `89.0%` | `91.9%` | `9/11` | **`100.0%`** | **`.513 / .497`** (`-.100`) | **`3.24`** |
| **`M3a`** | `--pfr-pos-mode discrete_slots` | `97.9%` | `98.7%` | `66.6%` | `122.4%` | **`93.7%`** | `84.4%` | `9/11` | `97.1%` | `.461 / .463` (`-.041`) | `5.08` |
| **`M2a_bag`** | `--bag-agg-mode bag_langmuir_logsumexp` | `97.4%` | `97.5%` | `71.5%` | `123.1%` | `91.1%` | `86.8%` | `9/11` | **`100.0%`** | `.473 / .465` (`+.040`) | `4.74` |
| **`M4b`** | `exact_equilibrium_partition` (`±0.5` res) | `96.2%` | **`102.0%`** | `69.2%` | `119.1%` | `91.9%` | `81.3%` | `8/11` | **`100.0%`** | `.482 / .461` (`-.047`) | `4.36` |
| **`M4a`** | `exact_equilibrium_partition` (`0.0` res) | `95.1%` | `100.6%` | `68.8%` | `117.3%` | `90.8%` | `82.5%` | `9/11` | **`100.0%`** | `.478 / .473` (`-.046`) | `4.59` |

### Per-Panel Mutually-Disjoint `% of External SoTA` (`14` Panels, `0%` Presto & `0%` External-SoTA Overlap)

| Panel | External SoTA Ref | `M_star` | `M2a_bag` | `M2b_bag` | `M3a` | **`M3b`** | `M4a` | `M4b` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `sa_i` (Class I SA 1:99) | BigMHC_EL (`0.3818`) | `91.3%` | `94.1%` | **`94.9%`** | `89.7%` | `91.6%` | `78.9%` | `82.9%` |
| `ma_i` (Class I MA 1:99) | BigMHC_EL (`0.2458`) | `78.0%` | `69.5%` | **`79.7%`** | `71.2%` | **`79.7%`** | `71.2%` | `74.6%` |
| `sa_ii` (Class II SA 1:99) | NetMHCIIpan 4.3 EL (`0.1500`) | `86.1%` | `83.3%` | `75.0%` | `77.8%` | **`88.9%`** | `80.5%` | `75.0%` |
| `ma_ii` (Class II MA 1:99) | NetMHCIIpan 4.3 EL (`0.1200`) | **`44.4%`** | `38.9%` | `33.3%` | `27.8%` | **`44.4%`** | **`44.4%`** | **`44.4%`** |
| `ba2_radio` (Class II Radio) | NetMHCIIpan 4.3 BA (`0.6936`) | **`102.7%`** | `101.0%` | `101.7%` | `99.7%` | `101.8%` | `101.8%` | `100.2%` |
| `ba2_fluor` (Class II Fluor) | NetMHCIIpan 4.3 BA (`0.2677`) | `148.1%` | `151.7%` | **`156.9%`** | `150.2%` | `147.3%` | `153.9%` | `153.8%` |
| `ba2_289_obs` (#289 Obs) | NetMHCIIpan 4.3 BA (`0.4275`) | `113.2%` | `113.1%` | **`119.6%`** | `115.0%` | `118.8%` | `110.0%` | `114.9%` |
| `ba2_289_fam` (#289 Fam) | NetMHCIIpan 4.3 BA (`0.4090`) | `120.2%` | `126.8%` | **`128.0%`** | `124.8%` | `124.3%` | `103.5%` | `107.5%` |
| `td50` (Jappe 2020 Td50) | NetMHCstabpan (`0.3519`) | `125.6%` | `129.8%` | `136.3%` | **`145.9%`** | `136.0%` | `133.1%` | `134.4%` |
| `tc1_sf` (CD8 Sol. Factor) | NetMHCpan 4.2 EL (`0.6324`) | `108.1%` | `113.7%` | `107.6%` | **`116.6%`** | `110.5%` | `105.2%` | `104.4%` |
| `tc1_human` (CD8 Human 8-15) | NetMHCpan 4.2 EL (`0.6542`) | `66.4%` | `67.2%` | `61.7%` | **`69.6%`** | `68.9%` | `67.9%` | `68.3%` |
| `tc2_sf` (CD4 Sol. Factor) | NetMHCIIpan 4.3 BA (`0.6945`) | `111.9%` | `112.8%` | `112.8%` | **`114.1%`** | `112.4%` | `113.2%` | `112.7%` |
| `tc2_act` (CD4 Activation) | NetMHCIIpan 4.3 EL (`0.6263`) | `70.0%` | `69.0%` | **`72.4%`** | `70.5%` | `70.4%` | `68.4%` | `70.2%` |
| `tc2_mult` (CD4 Multimer) | NetMHCIIpan 4.3 BA (`0.7691`) | `88.0%` | `92.8%` | `90.8%` | `97.7%` | `94.2%` | `99.5%` | **`103.8%`** |

## Key Takeaways & Promotion Decisions
1. **Promote `M3b` (`--pfr-pos-mode exp_decay_hbond`) unconditionally:** `#1` Mean-14 (`99.2%`, `+2.5 pp` over `M_star`), `#1` Elution-4 (`76.2%`, lifting `sa_ii` to `88.9%` and `ma_i` to `79.7%`), `#1` Matched-6 (`93.7%`, `+5.8 pp`), **only arm passing `11/11` Biological Causality**, and zero-bias Codex 676 (`0.496`, `+0.002`).
2. **Promote `M2b_bag` (`--bag-agg-mode bag_locus_logsumexp`) into synthesis testing alongside `M3b`:** `#1` Class I SA Elution (`94.9%`), tied `#1` Class I MA Diploid (`79.7%`, `+10.2 pp` over `M2a_bag` `69.5%` proving the sequence-grounded locus prior resolves `HLA-A/B > HLA-C` diploid deconvolution!), `#1` BA-4 (`126.5%`), `#1` Codex 676 (`0.513` pooled / `0.497` within-allele), `100.0%` PDB-102, and `#2` Matched-6 (`91.9%`, canonical MHC-I 1:999 `101.5%` of MHCflurry 2.5 Pres). Test `M3b + M2b_bag` stacking (and whether restricting locus prior to Class I or keeping it pan-class preserves `M3b`'s `88.9%` `sa_ii`).
3. **Drop `M0b` (`--apply-curated-band-intervals`):** `M_star` (`M1a + M0b`, `96.7%` Mean-14) trailed standalone Wave M-Part 1 `M1a` (`99.4%` Mean-14); Wave D already reverted to clean `M1a` without `M0b`!
4. **Retire `M4a`/`M4b` (`exact_equilibrium_partition`):** Confirmed regression on Elution-4 (`68.8%–69.2%`), BA-4 (`117.3%–119.1%`), and Matched-6 (`81.3%–82.5%`); retain `occupancy_weighted_pocket_energy`.

## Reproducibility
- Launch bundle: `reproduce/launch.sh`, `reproduce/launch.json`, `reproduce/launch_gcp.py`
- Summary JSON: `results/wave_m_part2_complete_summary.json`
- Per-arm artifacts: `results/arms/<arm>/result/{disjoint_14panel_eval.json,summary.json,telemetry.jsonl,val_trajectory.jsonl}`
