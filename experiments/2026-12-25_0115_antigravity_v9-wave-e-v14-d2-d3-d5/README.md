# Presto V9 Wave E (`E1`–`E6`, `3,000` Steps on Modal `H100!`) — `v14` Unified Corpus & `D2`/`D3`/`D5` Trait Decomposition + Synthesis

- **Experiment ID:** `2026-12-25_0115_antigravity_v9-wave-e-v14-d2-d3-d5`
- **Date:** 2026-12-25
- **Agent / Model:** Antigravity
- **Tracking Issue:** [pirl-unc/presto#223](https://github.com/pirl-unc/presto/issues/223)
- **Plan Spec:** [2026-12-25_v14-corpus-and-wave-e-d2-d3-d5.md](../agents/claude/plans/2026-12-25_v14-corpus-and-wave-e-d2-d3-d5.md)
- **Hardware Contract:** Modal **`H100!`** (`PRESTO_MODAL_GPU=H100!`, `NVIDIA H100 80GB HBM3`, `MODAL_IMAGE_BUILDER_VERSION=2025.06`)
- **Dataset & Embargo Contract:**
  - Unified Corpus: `2026-12-25_presto-v14-unified` (Hitlist `2.205` in-memory enrichments: `+71k` `NetMHCIIpan-4.3` Class II quantitative BA `#1708`, `#1718` hard exclusion of inverted-sign `PMID 22394599` `t1/2_on`, `#1709` Jappe 2020 `Tm`/`t1/2` + PMC open stability, `#1242` `+87` paired `+1.0 uM HLA-DM` Class II arms, `#1243` stability unit-QC quarantine, PLUS `f2f62907`+`e767cdbd` Presto builder recoveries: `+773k` yeast/`±HLA-DM`, `+511` Peters `tap_ic50`, `+52.8k` Wave 11 / Pig SLA, strict cell-free `z_ctx == 0.0` purity).
  - Canonical `v41` VAL panels + sealed `TEST` (`test_accessed = False`) preserved 100% intact, PLUS an additive peptide/8-mer-disjoint **Expanded Stability Validation Panel** (`expanded_stability_val.parquet`) excluded from all `v14` training shards.
  - 100% pure wet-lab (zero external teachers, zero inference sidecars, zero `run_id` tables).
- **Reproducibility Bundle:** [launch.sh](reproduce/launch.sh) · [launch.json](reproduce/launch.json) · [run_modal_v9_wave_e.py](reproduce/source/run_modal_v9_wave_e.py)

## Tested Conditions (`E1`–`E6`, Frozen Gentle WSD `lr=3.5e-4, decay=0.35, tcell_mod_l2=0.03`)

| Arm | Run Name | Binding Recipe | FAMO Affinity | Recognition & Enzyme | Primary Causal Contrast |
|---|---|---|---|---|---|
| **`E1`** | `E1_v14_d2_anchor_3k_s42` | `D2` (`tobit=0.85, rank=32, open-gate, strat=0.70, qii_block=4, qdiff=0.25, fluor_b=0.50`) | Unified | Baseline (`enzyme=0.0`) | Pure `v14` vs `v13` data gain (`E1` vs `D2`) |
| **`E2`** | `E2_v14_d3_binding_3k_s42` | `D3` simpler (`tobit=0.50, rank=16, qdiff=0.20, fluor_b=0.15`) | Unified | Baseline (`enzyme=0.0`) | `D3` simpler binding vs `D2` heavy binding (`E2` vs `E1`) |
| **`E3`** | `E3_v14_d2_supply_only_3k_s42` | `D2` + `fluor_b=0.15` | Unified | `+ recog_supply_anchor` ONLY | Isolates `D5` supply anchor + `D3` fluor bound (`E3` vs `E1`) |
| **`E4`** | `E4_v14_d2_d5_fixed_synth_3k_s42` | `D2` + `fluor_b=0.15` | Unified | `+ recog_supply_anchor + bounded TCR core (0.5) + enzyme=0.15` | Isolates bounded TCR core + enzyme (`E4` vs `E3`) |
| **`E5`** | `E5_v14_d5_split_famo_3k_s42` | `D2` + `fluor_b=0.15` | **Split** (`--split-affinity-by-class`) | `+ recog_supply_anchor + bounded TCR core (0.5) + enzyme=0.15` | Isolates `D5` split FAMO vs `D2` unified FAMO (`E5` vs `E4`) |
| **`E6`** | `E6_v14_d3_d5_synth_3k_s42` | `D3` simpler (`tobit=0.50, rank=16, qdiff=0.20, fluor_b=0.15`) | Unified | `+ recog_supply_anchor + bounded TCR core (0.5) + enzyme=0.15` | Full `D3 + D5(fixed)` synthesis (`E6` vs `E4` & `E2`) |

## Status
- Building `2026-12-25_presto-v14-unified` and launching `E1`–`E6` on Modal `H100!`.
