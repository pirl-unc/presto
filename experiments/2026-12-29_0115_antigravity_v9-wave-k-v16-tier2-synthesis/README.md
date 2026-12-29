# Wave K — Tier-2 Validation & Synthesis on Hitlist `v16` (`1,500` Steps × `bs=4096`)

- **Experiment ID:** `2026-12-29_0115_antigravity_v9-wave-k-v16-tier2-synthesis`
- **Date:** 2026-12-29
- **Agent / Model:** Antigravity
- **Git Commit:** `5ea89333` (`feat/tensor-collation-and-lab-digestion`, includes `71f0e1ea` zero-oscillation AIMD + `5ea89333` Hitlist `v16` binding/stability detector routing fix & `LabDigestionHead` probe fix)
- **Design Plan:** [2026-12-29_wave-k-v16-tier2-synthesis-bs4096.md](../agents/antigravity/plans/2026-12-29_wave-k-v16-tier2-synthesis-bs4096.md)
- **Hardware Contract:** `PRESTO_MODAL_GPU=H100!` (80 GB HBM3, SM 9.0, BF16, `torch.compile`, persistent Modal Volume Hitlist `v16` Arrow IPC + Inductor caches, zero-oscillation AIMD `71f0e1ea`)
- **Dataset Contract:** Standalone rebuilt `SCHEMA_VERSION = 8` Hitlist `v16` (`2026-12-28_hitlist-v16-open-release`, canonical `TEST` and blind UNC NUT strictly sealed with `test_accessed = False`, zero legacy supplement).
- **Reproducibility Bundle:**
  - `reproduce/launch.sh`
  - `reproduce/launch.json`
  - `reproduce/source/launch_wave_k_v16_tier2_synthesis.py`

## 1. Key Fixes & Lessons Promoted from Wave J (`J0`–`J7`)

1. **Hitlist `v16` Binding & Stability Assay-Descriptor Routing Fix** (`data/arrow_pool.py`, `data/assay_measurement.py`, `models/presto_v8.py`): Rescues `283,200` mechanism rows (`competitive_binding`, `direct_biophysical_binding`) and `282,976` detector rows (`radiometric`, `fluorescence_or_luminescence`) plus `yeast_display` preparation from silent `"unknown"` collapse, activating `ic50_fluor_purified`, `half_life_fluor`, `half_life_radio`, and combined optical detector embeddings while maintaining `strict=True` backward compatibility. Also routes the online trypsin/chymotrypsin/LysC/GluC specificity probe through `LabDigestionHead`.
2. **Zero-Oscillation AIMD VRAM Controller** (`71f0e1ea`, `training/train_v6.py`): Shrinks and latches `sb_skip_ckpt` before touching `micro_cap` and pads single-chunk `micro_cap` growth to `512`-row boundaries, eliminating Wave J's 3-step `micro_cap ↔ sb_skip_ckpt` limit cycle.
3. **Proven Wave J Winners:** `50:1` Async Shared-Bank (`J1`) + `bs=4096, lr=8.0e-4, pms=2048` (`J7`, `#1` `78.00%`, `11/11` causality) as Tier-2 anchor `K0`; Conformer `k=3` (`K1`, `+17.2 pp*` `1:999` II, `#1` `chen_2020_b51`, `#1` cysteine); `ERAP #280 + Source RNA` (`K2`) cleanly decomposed from `#278` indirect NK (`K4`); and `L_15M + Conformer k=3` (`K3`) trained at `6×` Wave J data volume (`~0.80` epoch Class I elution, `1.46` epochs Class II elution, `3.1` epochs Class I IC50, `7.5` epochs Class II IC50, `12.5` epochs stability).

## 2. Tested Arms (`K0`–`K4`, `1,500` Steps × `bs=4096`, `eval_every=500`)

| Arm | Run Name | Strict Single-Factor Change | Modal App ID | Status |
|---|---|---|---|---|
| `K0` | `K0_anchor_bs4096_G1_v16_1500_s42` | Tier-2 Anchor (`J7` + v16 detector routing fix + AIMD fix) | `ap-T9x3ptjLVomrfoL1LOakKt` | Running (`H100!`, warm cache) |
| `K1` | `K1_conf_k3_bs4096_G1_v16_1500_s42` | `K0` + Conformer depthwise conv `k=3` | `ap-jSZJsqcQzLKVAgOOSTXpuE` | Running (`H100!`, warm cache) |
| `K2` | `K2_erap_rna_conf_k3_bs4096_v16_1500_s42` | `K1` + Mechanistic ERAP (`#280`) + Source RNA | `ap-JstYqpDCfTBxURLkWqk3lE` | Running (`H100!`, warm cache) |
| `K3` | `K3_scale_L15M_conf_k3_bs4096_v16_1500_s42` | `K1` + `L_15M` (`~34.7M` trunk, `lr=5.0e-4`, `warmup=200`) | `ap-kx9lf8IVkhLFPrQaFU4e6D` | Running (`H100!`, warm cache) |
| `K4` | `K4_bio_nk_conf_k3_bs4096_v16_1500_s42` | `K2` + `#278` Indirect NK libraries | `ap-Xqxt711DiLAw49sH3sGe0L` | Running (`H100!`, warm cache) |

## 3. Results & Closeout

_Pending launch and completion (~3.8–6.0h wall clock on Modal `H100!`, matched checkpoints at Steps 500, 1,000, and 1,500). Will compare `K0@500` directly against `J7@500` to verify the v16 binding/stability detector-routing fix, track Step 500 -> 1,000 -> 1,500 convergence, dump row-aligned `val_predictions.npz` for all 5 arms, and evaluate single-arm & untuned 5-model Hero ensembles with 4,000-resample paired bootstraps._
