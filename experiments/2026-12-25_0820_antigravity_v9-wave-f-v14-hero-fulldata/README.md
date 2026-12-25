# Presto V9 Wave F (`F1`–`F4`, Modal `H100!`) — `v14` 4-Winner Hero Synthesis, Uncapped Cyclic Full-Data Engine & `L_15M` Capacity Scaling

- **Experiment ID:** `2026-12-25_0820_antigravity_v9-wave-f-v14-hero-fulldata`
- **Date:** 2026-12-25
- **Agent / Model:** Antigravity
- **Tracking Issue:** [pirl-unc/presto#223](https://github.com/pirl-unc/presto/issues/223)
- **Plan Spec:** [2026-12-25_wave-f-v14-hero-full-data-and-scale.md](../agents/claude/plans/2026-12-25_wave-f-v14-hero-full-data-and-scale.md)
- **Hardware Contract:** Modal **`H100!`** (`PRESTO_MODAL_GPU=H100!`, `NVIDIA H100 80GB HBM3`, `timeout=86400`, `min_memory=24`, `MODAL_IMAGE_BUILDER_VERSION=2025.06`)
- **Dataset & Embargo Contract:**
  - Latest Hitlist `v14` unified corpus: `2026-12-25_presto-v14-unified` (`hitlist==2.205.0`, `mhcseqs==2.63.0`, `10,643,162` total parquet rows, `1,614`-row strictly 8-mer-disjoint expanded stability val panel, canonical `TEST` strictly sealed **`test_accessed = False`**).
  - **100% pure wet-lab (zero external teachers, zero inference sidecars, zero `run_id` tables).**
- **Frozen 4-Winner Hero Synthesis (All 4 Arms):**
  - `D3` simpler binding (`tobit_beta_nll=0.50`, `direct_bilinear_rank=16`, `quant_allele_diff_weight=0.20`, NO `openness_gated_direct_bilinear`)
  - `aff_fluor_open_bound=0.50`
  - `recog_supply_anchor=True` ONLY (NO `recog_peptide_tcr_surface`)
  - Unified FAMO + Gentle WSD (`wsd_decay_frac=0.35`, `tcell_mod_l2_weight=0.03`), `binding_groove` (`87 aa`) + `13`-slot TCR/KIR rim, `occupancy_weighted_pocket_energy`, Wave A zero-leakage decoys (`flank_dropout_p=0.25`)
- **Reproducibility Bundle:** [launch.sh](reproduce/launch.sh) · [launch.json](reproduce/launch.json) · [run_modal_v9_wave_f.py](reproduce/source/run_modal_v9_wave_f.py)

## Tested Conditions (`F1`–`F4`)

| Arm | Run Name | Preset (`Params`) | Steps × `bs` | Pool Cap & Sampling | LR | Exact Causal Contrast |
|---|---|---|---:|---|---:|---|
| **`F1`** | `F1_v14_hero_synth_3k_s42` | `M_5.3M` (`12.1M`) | `3,000 × 512` | `v8_max_1200k` + random | `3.5e-4` | Exact 4-winner synthesis at matched Wave E budget vs `E1/E2/E3/E6` |
| **`F2`** | `F2_v14_hero_uncapped_cyclic_3k_s42` | `M_5.3M` (`12.1M`) | `3,000 × 512` | **`uncapped` (`100%` `v14`) + cyclic deck** | `3.5e-4` | Strict 1-factor data-engine ablation (`+3.07M` extra MS/bulk rows + without-replacement decks: `F2 vs F1`) |
| **`F3`** | `F3_v14_hero_fulldata_6k_bs1024_s42` | `M_5.3M` (`12.1M`) | **`6,000 × 1024`** (`2×` aux) | **`uncapped` + cyclic deck** | `4.2e-4` | Tier-3 Full-Data Hero (`4×` total examples; `100%` unique peptides across all 16 pools, `1.2–28×` row epochs on 14/16 pools) |
| **`F4`** | `F4_v14_hero_L15M_fulldata_6k_bs1024_s42` | **`L_15M` (`~30.5M`)** | **`6,000 × 1024`** (`2×` aux) | **`uncapped` + cyclic deck** | `3.5e-4` | Strict 1-factor capacity scaling (`2.5×` params) on full Hitlist `v14` data (`F4 vs F3`) |

## Status
- **LIVE on Modal `H100!`** (`f4ec1ff2`, `NVIDIA H100 80GB HBM3`, `4` active apps: `F1` `ap-LbmwaeBpqdtYy6hpF1hoKh`, `F2` `ap-6ZPNJpTd4W1MaQQocpAc8P`, `F3` `ap-GRwIMMjXklj7WdYkH6cA9M`, `F4` `ap-naW2bf9jh496wUJxyTfTvo`). `F1`/`F2` (`3k × 512`) finish in `~3.5–4 h`; `F3`/`F4` (`6k × 1024`) finish in `~13–20 h`.
