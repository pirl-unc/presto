# Wave J (`v16` + `#282` + Async Shared-Bank `50:1`) Handoff — 2026-12-28

## 1. Live Status (8/8 Detached on Modal `H100!`)

- **Branch / Commit:** `feat/tensor-collation-and-lab-digestion` @ `b0baa936` (`59/59` pytest across 4 suites, `ruff` + `ty --error-on-warning` clean).
- **Dataset:** Standalone `SCHEMA_VERSION = 8` Hitlist `v16` staged & byte-verified (`14/14`, `1,261.5 MB`) at `presto-checkpoints/2026-12-28_hitlist-v16-open-release/` (`test_accessed = False`, canonical `TEST` and unpublished UNC NUT carcinoma strictly sealed).
- **Canary (`J1`) Verified Live on `NVIDIA H100 80GB HBM3`:**
  - `3,789` parity checks (`0` violations), `0` alkylation remaps, `463` leak-free train PDB registers (`102` val / `103` TEST strictly held out), `48,000` native unseen-study val RT/IM, `27` active endpoints at Step 0.
  - Decoupled Phase-A/Phase-B + checkpointed pair/presentation chunking cut peak VRAM from `76.8 GB → 30.5–32.4 GB` (`40.9%` of H100, zero AIMD backoff).
  - Step 25 verified `sb=50:1(Up=19,874, Upr=43,390, nce=4.32, h=8,040)` (`100%` `8`-hard/positive zero-pass replay, `wait=0ms`, `s/step=8.29s` on a heavy 4× aux step).

| Arm | Modal App ID | Run Name | Single Factor vs. `J1` |
|---|---|---|---|
| **J0** | `ap-YA2i8oWZmXXIf3fideMduB` | `J0_ctrl_10x_G1_v16_2k_bs2048_s42` | Legacy `10:1` OTF + `hnm_every=4` control |
| **J1** | `ap-ueDUAEovyIVI6j9u31HgCp` | `J1_anchor_sb50x_G1_v16_2k_bs2048_s42` | Frozen Anchor (`50:1` Shared-Bank, `500` disjoint sets) |
| **J2** | `ap-JAXwzC7JSMOKes8KrVTYr5` | `J2_sb64x_G1_v16_2k_bs2048_s42` | `64:1` Shared-Bank (`54` fresh + `10` hard, `bank=70`) |
| **J3** | `ap-tNh8yOCtLWwkNgj6uwVcOY` | `J3_conf_k3_sb50x_G1_v16_2k_bs2048_s42` | Conformer depthwise conv `k=3` |
| **J4** | `ap-lTUzKKbmB2rz500pW4fIJK` | `J4_conf_k5_sb50x_G1_v16_2k_bs2048_s42` | Conformer depthwise conv `k=5` |
| **J5** | `ap-TFKiuBlHCG2Swi5p2Boxfo` | `J5_scale_L15M_sb50x_G1_v16_2k_bs2048_s42` | `L_15M` (`~33.5M` trunk scaling) |
| **J6** | `ap-Pi75QrNKk2Ri083YbqCQJY` | `J6_waveI_bio_synth_sb50x_G1_v16_2k_bs2048_s42` | Proven Wave-I bio synthesis (`I5` ERAP + `I6` RNA + `I10` NK; `@ f7656ee7`) |
| **J7** | `ap-6mi55eDYJqoOYoZKPFrxnu` | `J7_full1ep_bs4096_sb50x_G1_v16_2548_s42` | Full `1.00` Class I epoch (`bs=4096 × 2,548`, `lr=8.0e-4`) |

## 2. Key Links

- **Experiment Registry Dir:** [`experiments/2026-12-28_0520_antigravity_v9-wave-j-v16-tier1-screen/README.md`](../experiments/2026-12-28_0520_antigravity_v9-wave-j-v16-tier1-screen/README.md)
- **Frozen Launch Bundle:** [`reproduce/launch.json`](../experiments/2026-12-28_0520_antigravity_v9-wave-j-v16-tier1-screen/reproduce/launch.json) · [`reproduce/launch.sh`](../experiments/2026-12-28_0520_antigravity_v9-wave-j-v16-tier1-screen/reproduce/launch.sh)
- **Design Spec:** [`experiments/agents/antigravity/plans/2026-12-28_wave-j-v16-tier1-screen.md`](../experiments/agents/antigravity/plans/2026-12-28_wave-j-v16-tier1-screen.md)
- **Launcher:** [`scripts/launch_wave_j_v16_tier1_screen.py`](../scripts/launch_wave_j_v16_tier1_screen.py)

## 3. Monitoring & Closeout Checklist

1. **Startup Check (`T+12m`):** Inspect `J0, J2–J7` Modal logs (`modal app list` + bounded `modal app logs <app_id>`) to verify `J5` (`L_15M`), `J2` (`64:1`), and `J7` (`bs=4096`) clear Step 1 + Step 25 with `vram < 65 GB` and active `sb=50:1`/`64:1` (`h > 0`).
2. **Collect Remote Artifacts (`T+3.5–5.0h`):**
   - Pull `val_trajectory.jsonl`, `summary.json`, `telemetry.jsonl`, and `best.pt` paths from Modal Volume `presto-checkpoints/2026-12-12_presto-v6-unified-causal-dag/J*` into `experiments/2026-12-28_0520_antigravity_v9-wave-j-v16-tier1-screen/results/`.
3. **Full Evaluation & Paired Bootstrap Closeout (Blind-Once Hygiene!):**
   - Dump per-example `val_predictions.npz` (`1:99` + `1:999`) for all 8 arms on Modal `H100!`.
   - Compute 4,000-resample paired bootstraps vs. `J1` (and `J1` vs. `J0`) on all `n >= 100` headline metrics: `1:99` & `1:999` Class I/II PPV, `IC50 I/II` (Spearman, Pearson, RMSE, `<=500 nM` AUROC/AUPRC/F1/BalAcc), `Exp HL I (n=1,214)`, `Jappe Tm (n=400)`, `CD8/CD4`, `v16` `102`-complex held-out PDB crystal registers, `v16` unseen-study RT (`806k`) & TIMS IM (`558k`), `chen_2020_b51` ERAP1-KD (`P2-Pro vs. P2-Ala`), and `#282` Cysteine De-Biasing Gate (`Pres` protocol invariance vs. 5-protocol `MS_Obs`).
   - Run **public dev-only** external eval (`COLO829`, `HCC1395`); keep canonical Hitlist `TEST` (`test_accessed = False`) and unpublished UNC NUT carcinoma **strictly sealed**.
4. **Update Registry & Open PR:** Update `experiments/2026-12-28_0520_antigravity_v9-wave-j-v16-tier1-screen/README.md` and `experiments/experiment_log.md`, then synthesize proven Wave J winners into Tier-2 / Hero runs (and merge cleanly with Codex PR `#283` smooth percentile transforms!).
