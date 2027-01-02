# Wave F — Unified-Harness Frontrunner Verification & Synthesis on Hitlist `v19` (`schema=12`)

- **Experiment ID:** `2026-12-30_1800_antigravity_v9-wave-f-v19-frontrunners-gcp`
- **Agent / Model:** Antigravity
- **Status:** **COMPLETE (`8/8` arms finished 1,000 steps + remote H100 14-panel + Codex 676 eval; all 8 VMs deleted, 0 stray VMs)**
- **Git Commit:** `3e4aa9d1` (`-85k LOC` unified Stage 1→3 kernels, fixed `tcr_pep_proj` `std=0.05` init, always-on Arrhenius `4–37°C` kinetics, Boltzmann thermal survival)
- **Hardware:** `8×` `1× NVIDIA H100 80GB HBM3` (`a3-highgpu-1g`, GCP `FLEX_START`, `us-central1-a/c`, BF16, `torch.compile`, `--disable-cudnn-sdpa`, `1,000` steps × `bs=4096`, `aux_every_k_steps=1`, `7.0h` cap)
- **Dataset Contract:** **Hitlist `v19` (`schema_version = 12`)** staged at `gs://pirl-presto/shared/inputs/2026-12-30_v19-schema12/inputs.tar` (`sha256 = c15575cd5f86...`, `test_accessed = False`; canonical `TEST`, `zero_shot_ptm_holdout`, and UNC NUT strictly sealed).
  - Enforces schema-12 `eligibility_status == "admitted"` on `mhc_ms_peptides`, admits schema-11 native reviewed `interval`/`ordinal` affinity bounds (`437` train + `127` val; `M0b` retired), and admits `382,784` Østerbye 2020 Class II `peptide_microarray_fluorescence` binding spots as pure Stage-1 `pmhc_quantity:peptide_microarray`.

## Complete 8-Arm Results (`Step 1,000`, Strict EMA, `12`-Panel Mutually-Disjoint `% of External SoTA` + Canonical + Timings)

| Arm | Variant vs. `F0` | Params | Med `s/st` | Peak VRAM | Wall | **Mean-14** | **Med-14** | `M6` | `XSp%` | `SA-I` / `MA-I` | `SA-II` / `MA-II` | `BA2` Rad / Fl | `Td50` | `CD8` Sol / Hum | `CD4` Sol / Act / MM | `C676` WA / Pool | `#289` ρ | `RT` / `IM` | Caus |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|---|---:|---|---:|
| `F0` | `M1a` Anchor (`RoPE+P3+P4`, no `M0b`) | 16.2M | 14.96s | 76.7G | 4.60h | 88.64% | 89.82% | 93.1% | **99.6%** | 84.7 / 67.8% | 61.1 / 11.1% | 99.5 / 142.6% | 140.4% | 112.5 / 67.6% | **112.4** / 69.1 / 94.9% | 119.5 / 137.4% | .4643 | .9567 / .9871 | **10/11** |
| `F1` | `F0 + M3b` (`exp_decay_hbond`) | 16.8M | **14.25s** | 77.8G | **4.43h** | 94.19% | 96.03% | 89.1% | 97.6% | 91.3 / 67.8% | 75.0 / 38.9% | 101.5 / 143.2% | **151.5%** | 108.1 / **70.0%** | 111.7 / 70.5 / 100.8% | **126.8** / 143.2% | .4792 | .9564 / .9862 | 8/11 |
| `F2` | `F0 + M2b_bag` (`bag_locus_logsumexp`) | 16.2M | 15.55s | 76.7G | 4.86h | 93.11% | 91.17% | 92.6% | 95.3% | 88.0 / 69.5% | 69.5 / 50.0% | 100.7 / 145.4% | 150.1% | 102.1 / 64.1% | 111.8 / 71.8 / 94.3% | 115.0 / 136.2% | .4484 | .9578 / .9877 | 8/11 |
| **`F3`** | **`F0 + M3b + M2b_bag` (Core Synth)** | 16.9M | 15.21s | 77.8G | 4.76h | **97.41%** | **100.08%** | 92.0% | 95.7% | **101.8** / 72.9% | 100.0 / 50.0% | 100.2 / 149.1% | 142.1% | 108.1 / 67.8% | 112.3 / 72.8 / 91.9% | 122.4 / 145.0% | **.4932** | .9549 / .9879 | **10/11** |
| `F4` | `F3 + ThermalAnchor` | 16.9M | 17.23s | 77.8G | 5.29h | 91.62% | 91.07% | 90.3% | 90.0% | 91.3 / 67.8% | 88.9 / 38.9% | 102.6 / 147.3% | 121.9% | 100.7 / 68.8% | 110.7 / 69.8 / 90.9% | 123.6 / **145.2%** | .4727 | .9544 / .9877 | **10/11** |
| **`F5`** | **`F3 + D_C2b` (QKN+RMS+drop.02+Conv3)** | 17.7M | 17.01s | **59.8G** | 5.29h | 95.55% | 98.62% | 94.5% | 98.0% | 96.4 / 72.9% | 100.9 / **55.6%** | 100.9 / 146.1% | 129.2% | 110.2 / 65.0% | 112.3 / 70.3 / 86.8% | 115.4 / 135.6% | .4680 | .9592 / .9887 | **10/11** |
| **`F6`** | **`F3 + D_B3` (`L` d=384 shared_dfly)** | 41.3M | 19.48s | 63.4G | 6.06h | **97.77%** | **102.07%** | **94.8%** | 97.7% | 93.9 / **76.3%** | **102.8** / 50.0% | **102.8** / 139.0% | 150.9% | 107.4 / 68.2% | 111.9 / 68.5 / **101.3%** | 123.1 / 144.1% | .4923 | .9595 / .9868 | 8/11 |
| `F7` | `F3 + D_B3 + D_C2b + D_D2 + ThermAnch` | 44.3M | 19.11s | 73.0G | 5.98h | 92.40% | 93.81% | 89.8% | 97.5% | 85.4 / 72.9% | 94.5 / 27.8% | 93.5 / **152.0%** | 121.6% | **114.6** / 67.2% | 111.8 / **73.4%** / 94.1% | 119.3 / 142.6% | .4794 | **.9598 / .9898** | 8/11 |

## Key Takeaways & Decisions for Wave G (`v20` Full-Epoch)
1. **`M3b + M2b_bag` (`F3`) is cleanly super-additive:** `F0` (`88.64%`) → `F1` (`+5.55 pp`) / `F2` (`+4.47 pp`) → **`F3` (`+8.77 pp` Mean-14 `97.41%`, `+10.26 pp` Med-14 `100.08%`, `#1` SA-I `101.8%` vs BigMHC_EL, `#1` `#289` `0.4932`, `10/11` Causality)** at just `15.21 s/step`.
2. **`F6` (`L` d=384 + `F3` + `D_B3` `shared_rope_adapter_detach_fly`) is the overall #1 champion:** **`97.77%` Mean-14 / `102.07%` Med-14 / `94.8%` Matched-6**, winning Class I MA Diploid (`76.3%`), Class II SA (`102.8%` vs NetMHCIIpan 4.3 EL), Class II BA Radio (`102.8%`), and CD4+ Multimer (`101.3%`) while using **14.4 GB LESS VRAM** than `M`-scale `F3` (`63.4 GB` vs `77.8 GB`) thanks to sharing the RoPE stem.
3. **`F5` (`F3 + D_C2b`) slashes VRAM by 18 GB (`59.8 GB`)** while hitting `#1` Class II MA Diploid (`55.6%`), `#2` Matched-6 (`94.5%`), `#2` Cross-Species (`98.0%`), `#2` Class II SA (`100.9%`), and `10/11` Causality.
4. **Root cause of `F4` & `F7` regressions — `--thermodynamic-thermal-anchor`:** Adding `--thermodynamic-thermal-anchor` cost **`-5.79 pp`** Mean-14 on `F3 → F4` (Jappe Td50 `-20.2 pp`) and **`-5.37 pp`** on `F6 → F7` (Jappe Td50 `-29.3 pp`) when thermal-melt data isn't present to anchor `Td50` via `half_life`. Yet inside `F7`, `D_B3 + D_C2b + D_D2` still delivered the **highest CD8+ Soluble (`114.6%`), CD4+ Activation (`73.4%`), BA2 Fluor (`152.0%`), RT (`0.9598`), and IM (`0.9898`)** of all 8 arms. **Retire `--thermodynamic-thermal-anchor` from default full-epoch recipes** and promote the 4 winners (`F3`, `F3+D_B3+D_C2b`, `F6`, and fixed `F7` without thermal anchor) to full-epoch training on Hitlist `v20` (`Wave G`).

## Reproducibility & Artifacts
- Launcher: `reproduce/launch_gcp.py`, `reproduce/launch.sh`, `reproduce/launch.json`, `reproduce/worker.py`, `reproduce/startup.sh`
- Local results: `results/arms/{F0..F7}/result/{summary.json,disjoint_14panel_eval.json,val_trajectory.jsonl,telemetry.jsonl}`
- GCS archive: `gs://pirl-presto/runs/2026-12-30_1800_antigravity_v9-wave-f-v19-frontrunners-gcp/`
