# Wave K — Tier-2 Validation & Synthesis on Hitlist `v16` (`bs=4096`, Early Closeout at Matched Step 500 + `K0@1000`)

- **Experiment ID:** `2026-12-29_0115_antigravity_v9-wave-k-v16-tier2-synthesis`
- **Date:** 2026-12-29
- **Agent / Model:** Antigravity
- **Git Commit:** `3ce4457c` (`feat/tensor-collation-and-lab-digestion`, includes `71f0e1ea` zero-oscillation AIMD, `5ea89333` Hitlist `v16` binding/stability detector routing & `LabDigestionHead` probe fix, `deac8ac0` `8,866` DIA/DDA val pairs + fail-closed `biology_sequences.json` receipt + off-cadence aux skip + distinct-row coverage + `1.15×` Conformer memory scale, `c43a870a` exact traversal coverage integration, and `3ce4457c` mounted-volume `volume.commit()` deadlock fix)
- **Design Plan:** [2026-12-29_wave-k-v16-tier2-synthesis-bs4096.md](../agents/antigravity/plans/2026-12-29_wave-k-v16-tier2-synthesis-bs4096.md)
- **Hardware Contract:** `PRESTO_MODAL_GPU=H100!` (`NVIDIA H100 80GB HBM3`, `79.19 GB`, SM 9.0, BF16, `torch.compile`, persistent Modal Volume Hitlist `v16` Arrow IPC + Inductor caches, zero-oscillation AIMD `71f0e1ea`, `volume.commit()` cache sync `3ce4457c`)
- **Dataset Contract:** Standalone rebuilt `SCHEMA_VERSION = 8` Hitlist `v16` (`2026-12-28_hitlist-v16-open-release`, canonical `TEST` and blind UNC NUT strictly sealed with `test_accessed = False`, zero legacy supplement).
- **Termination Decision:** Cut early per user instruction after ~`4.3h` wall clock once all 5 arms completed matched **Step-500 EMA** validation (`K0` also completed **Step-1,000 EMA** and reached Step 1,250; `K1` reached 925, `K3` 950, `K2` 800, `K4` 850; all 5 Modal apps cleanly stopped via `modal app stop --yes`; EMA `last.pt` checkpoints preserved on `presto-checkpoints`). No per-example `.npz` dump was extracted because we cut early to immediately address the 5 bottlenecks/bugs diagnosed below and relaunch with upgraded Large-N `v16` validation sets and unified register-finding/affinity fixes (Wave L).
- **Reproducibility Bundle:**
  - `reproduce/launch.sh`
  - `reproduce/launch.json`
  - `reproduce/source/launch_wave_k_v16_tier2_synthesis.py`
  - `attempt1_hung_cache_upload/launch.json` (archived Attempt 1 on `5ea89333` — stopped after diagnosing the `_sync_cache_dir` mounted-volume `batch_upload` RPC deadlock at Step 1)
  - Raw trajectories & telemetry harvested under `results/{K0..K4}/val_trajectory.jsonl` and `results/{K0..K4}/telemetry.jsonl`.

## 1. Tested Arms & Runtime Telemetry (Modal `H100!`, `bs=4096`, `50:1` Shared-Bank)

| Arm | Single Factor vs. Parent | Params | Max Step | Steady `s/step` | VRAM med / max | `Up` / `Upr` | Prefetch Wait | Modal App ID (Stopped) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `K0` | Tier-2 Anchor (`J7` + `v16` detector fix + AIMD/cache fixes) | `13.89M` | `1,250` | **`11.17s`** | `45.9 / 69.8 GB` | `48.1k / 213k` | `0.0 ms` | `ap-7esDAXY4AM8wWzVA4mssEh` |
| `K1` | `K0` + Conformer depthwise conv `k=3` | `14.23M` | `925` | `14.84s` | `48.2 / 50.2 GB` | `47.8k / 210k` | `0.1 ms` | `ap-cbnq4uICfNqnsIVh7tRIXx` |
| `K2` | `K1` + Mechanistic ERAP (`#280`) + Source RNA | `14.75M` | `800` | `18.33s` | `47.9 / 50.5 GB` | `47.1k / 235k` | `0.1 ms` | `ap-l8tmTAkuXhjWqx4T3Z4oTj` |
| `K3` | `K1` + `L_15M` (`34.7M` trunk, `lr=5.0e-4`) | `34.73M` | `950` | **`14.81s`** | `61.1 / 67.0 GB` | `47.8k / 210k` | `0.0 ms` | `ap-cKf5GijlUUB6cJ1e1RMfwf` |
| `K4` | `K2` + `#278` Indirect NK libraries | `14.75M` | `850` | `19.13s` | `48.0 / 51.6 GB` | `47.2k / 236k` | `0.0 ms` | `ap-pqt9KEfYL1Y4FLUvJrByOb` |

## 2. Matched Step-500 (+ `K0@1000`) Validation Results (All Headline Columns `% of SoTA`)

| Arm @ Step | Matched-6 | `1:99` I | `1:99` II | `IC50` I | `IC50` II | `HL74` *(fn)* | `HL28` *(fn)* | `CD8+` | `CD4+` | `XSp` zf | `v16` RT | `v16` IM | `PDB-102` | `chen` `ρ` / `P2 AUC` | `Causality` | `Cys DD` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **`K0@500`** | `82.5%` | **`89.7%`** | `73.1%` | `90.6%` | `66.0%` | `85.7%` | `100.7%` | `89.8%` | **`86.7%`** | `99.3%` | **`99.7%`** | `97.9%` | `99.0%` (`31/32` II) | `0.102 / 0.617` | **`10/11`** | `-0.042` |
| **`K1@500`** | `81.2%` | `82.9%` | `69.2%` | `94.4%` | **`69.7%`** | `78.5%` | `75.1%` | `92.3%` | `82.0%` | `98.6%` | `99.6%` | **`100.3%`** | `99.0%` (`32/32` II) | `0.067 / 0.514` | **`10/11`** | `+0.000` |
| **`K2@500`** | `85.1%` | `77.7%` | `75.0%` | `92.2%` | `68.7%` | **`104.5%`** | **`103.4%`** | `92.7%` | `82.4%` | `95.3%` | `97.9%` | `98.9%` | `98.0%` (`31/32` II) | **`0.154 / 0.782`** | `9/11` | `-0.038` |
| **`K3@500`** | `81.8%` | `80.3%` | **`78.9%`** | `93.0%` | `67.0%` | `79.2%` | `74.3%` | `92.7%` | `79.1%` | **`101.1%`** | `98.4%` | `97.1%` | **`100.0%`** (`32/32` II) | `0.133 / 0.659` | **`10/11`** | `+0.026` |
| **`K4@500`** | **`86.1%`** | `81.3%` | `73.1%` | **`99.0%`** | `65.5%` | `104.2%` | `83.9%` | **`93.3%`** | `79.2%` | `98.1%` | `97.8%` | `98.8%` | **`100.0%`** (`32/32` II) | `0.098 / 0.592` | `9/11` | **`-0.062`** |
| **`K0@1000`** *(peak LR)* | **`87.1%`** | `86.7%` | **`84.6%`** | `86.5%` | **`72.0%`** | `103.4%` | **`116.6%`** | `89.1%` | `83.1%` | `99.0%` | `99.1%` | **`103.5%`** | **`100.0%`** (`32/32` II) | `0.142 / 0.710` | `8/11` | `+0.086` |

## 3. Conclusions & Five Concrete Problems Identified for Immediate Fix in Wave L

### What Worked (Promote)
1. **Mounted-volume `volume.commit()` cache fix (`3ce4457c`) & AIMD stability:** Eliminated the 40-min Step-1 hang (`0.6–1.0s` cache commit), eliminated Step-1 Conformer OOMs, and kept `0.0–0.1 ms` prefetch wait across all 5 arms.
2. **`v16` Binding/Stability detector-routing fix (`5ea89333`):** `K0@500` vs `J7@500` lifted `Matched-6` `+3.1 pp` (`79.4% → 82.5%`), `1:99 I` `+10.0 pp` (`79.7% → 89.7%`), `1:99 II` `+9.6 pp` (`63.5% → 73.1%`), `IC50 I` `+4.7 pp` (`85.9% → 90.6%`), and slashed `II__kd_via_ec50__direct__fluorescence` RMSE `-1.054 log10` (`2.610 → 1.556`).
3. **`L_15M` (34.7M params) runs at the EXACT SAME wall-clock speed (`14.81 s/step`) as `M_5.3M` Conformer (`14.84 s/step`) on `H100!`**, filling `61.1 GB` of H100 VRAM productively while hitting **`100.0%` `PDB-102`**, **`101.1%` Cross-Species**, and **`+9.7 pp` `1:99 II`** over `K1`.
4. **Conformer `k=3` (`K1` vs `K0` @500)** improved `IC50 I` (`+3.8 pp`), `IC50 II` (`+3.7 pp`), `CD8+` (`+2.5 pp`), `IM` (`+2.4 pp` → `100.3%`), and reduced biological `Pres` Cysteine depletion (`-0.70 → -0.47`).
5. **Mechanistic ERAP + Source RNA (`K2` vs `K1` @500)** produced a massive **`+26.8 pp` jump in `chen_2020_b51` P2-Pro vs. P2-Ala AUROC (`0.514 → 0.782`)**, `2.3×` `chen` Spearman (`0.067 → 0.154`), `+5.8 pp` `1:99 II`, and `+3.9 pp` `Matched-6`.
6. **Training duration (`K0@500 → K0@1000`, still at peak LR):** `+4.6 pp` `Matched-6` (`82.5% → 87.1%`), `+11.5 pp` `1:99 II` (`73.1% → 84.6%`), `+6.0 pp` `IC50 II` (`66.0% → 72.0%`), **`100.0%` `PDB-102`**, and **`103.5%` unseen-study IM (`0.9859`)**.

### Five Concrete Bugs / Bottlenecks Identified & Fixed Before Wave L
1. **ERAP GPU-thread CPU stall (`+3.5–4.0 s/step` on `K2`/`K4`) + missing-flank shortcut (`0.383` FAIL on `K2`):** `models/presto_v8.py:9717` ran `erap_kinetics.compute_row_kinetics(sb_d.dctx_erap_obs)` on `~25,000` Python `Observation` objects synchronously on the GPU main thread every step, AND `models/erap_kinetics.py:424` treated missing flanks (`source_n == ""` and `n_terminus == False`) as `k = 0` (`p_gen = 1.0`), creating a `+0.38` missing-flank shortcut. **Fix:** Pre-collate deduplicated ERAP arrays on the background CPU prefetch thread (`0 ms` GPU-thread Python) and neutralize `p_gen` when N-flank is *missing* (not a true protein N-terminus).
2. **Cysteine protocol modulator triple-product saddle point (`unalkylated == alkylated_lysis_only` to `0.0000` on `K0`, `q4_cys_alkylation_dissoc` failed on 4/5 arms):** `PrestoV8` relied solely on zero-initialized `ms_axis_emb` (`0.0`) × `ms_axis_proj` (`0.17`) × `mod_w_mu` (`0.05`) without wiring `MSAssayBiophysLayer` (`25`-dim explicit biophysical descriptor including Cysteine count!), trapping protocol-specific Cys shifts near zero while dumping `-1.27` Cys penalty into shared `mu_canon` and `-0.70` into biological `Pres`. **Fix:** Wire `MSAssayBiophysLayer` directly into `PrestoV8` MS detection (exact `0.0` at Step 0 and `unknown`, direct first-order gradient onto Cysteine/hydrophobicity/charge per MS protocol axis!).
3. **`MHC-II Exact IC50` (`65.5–69.7%` @500, `72.0%` @1000) & multi-register binding bottleneck:** Split-brain linear `readout_mu(z_bind)` (`split_linear`) + `reg_w.detach()` in `occupancy_weighted_pocket_energy` + linear per-register energy heads strand `+11 pp` inside `z_bind` and deprive multi-register peptides of `IC50` register-competition gradients. **Fix:** Unified Exact Equilibrium Partition-Function Binding (`E_cand_mlp` + cooperative `E_pocket_coop` + pinned $\beta_{\text{phys}} = \ln(10)$ `logsumexp` + exact-zero-floor bounded $\Delta G_{\text{steric}} \in [0, 5]$, zero class splitting) — tested in Wave L alongside a `binding_mlp` control and unified exact-partition `G3` (Pairformer + Monotone DP).
4. **Tiny / Reference-Memorized Legacy Validation Sets:** Legacy Part B (`173` I / `120` II), `ic50_i` (`169`), `ic50_ii` (`159` peps, `99.3%` `NetMHCIIpan 4.3` in-sample), and `HL74`/`HL28` are too small or distorted. **Fix:** Upgrade online validation in Wave L with Large-N Hitlist `v16` unseen-study panels (`2,068` Class I exact BA, `2,114` Class II exact BA + `940–993` strictly `0%` `NetMHCIIpan 4.3` overlap, `1,214` Exp HL I + `400` Td50 + `213` native `v16` stability, `17,331` Class I + `17,257` Class II `v16` `receptor_assays` within-family macro AUROC, and Large-N `v16` unseen-study monoallelic/single-allele elution PPV suites!).
5. **High-LR late drift on `aux_every_k_steps=4` (`K0@1000` `ifng` drifted `-0.072`):** At `lr=8.0e-4` with APC/cytokine contrasts stepping only every 4 steps (`aux_every_k_steps=4`), `ifng` and `flank_missingness` drifted by Step 1,000. **Fix:** Tighten `aux_every_k_steps=2` (or keep APC contrasts at higher cadence) and verify `cytokine_ifng_cls1_lift` stays solidly positive.
