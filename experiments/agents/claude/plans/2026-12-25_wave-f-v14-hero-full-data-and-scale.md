# 2026-12-25 Wave F Spec: `v14` 4-Winner Hero Synthesis, Uncapped Cyclic Full-Data Engine & `L_15M` Capacity Scaling (`F1`–`F4`)

- **Tracking Issue:** [pirl-unc/presto#223](https://github.com/pirl-unc/presto/issues/223)
- **Dataset:** `2026-12-25_presto-v14-unified` (`hitlist 2.205.0`, `mhcseqs 2.63.0`, `10,643,162` total parquet rows, `1,614`-row strictly 8-mer-disjoint expanded stability val panel, canonical `TEST` strictly sealed `test_accessed = False`)
- **Track:** 100% pure wet-lab (zero external teachers, zero inference sidecars, zero `run_id` tables)
- **Hardware:** Modal **`H100!`** (`PRESTO_MODAL_GPU=H100!`, `NVIDIA H100 80GB HBM3`, `timeout=86400`, `min_memory=24`)

## 1. Data-Coverage Audit (Why 4,000 Steps @ `bs=512` Missed 65–88% of Hitlist `v14`)

Auditing `2026-12-25_presto-v14-unified` (`E1` `summary.json` + `scripts/runplz_presto_v6.py`) exposed three data-utilization bottlenecks:
1. **Legacy hard RAM caps still dropped `3.07M` rows before training started:** `elut_i` capped at `1.2M / 3.82M` (`68.6%` dropped), `elut_ii` at `800k / 1.21M` (`33.7%` dropped), and `bulk` at `120k / 160k` (`25%` dropped), even though Zstd `ArrowObservationPool` holds **100% of all `v14` shards in `~1.1 GB` RAM**.
2. **With-replacement sampling loses `36.8%` unique coverage per epoch (`1 - 1/e = 63.2%`),** requiring `2.30×` draws to reach `90%` coverage instead of `0.90×` under per-bucket cyclic without-replacement decks.
3. **At `bs=512` × `4,000` steps with fixed auxiliary draw counts**, `elut_i` saw `0.13×` row epochs (`39%` unique peptides), `elut_ii` saw `0.42×`, `wave10_yeast` (`668k` train / `536k` unique `±HLA-DM`) saw `0.29×`, `quant_apc` (`396k`) saw `0.32×`, `tcell_i` (`122k`) saw `0.66×`, and H100 80GB VRAM sat half-idle (`37–40 / 79.2 GB`).

## 2. Minimal, Backwards-Compatible Engine Upgrades (`data/arrow_pool.py`, `scripts/runplz_presto_v6.py`)

1. **`--pool-cap-mode uncapped`:** Sets `max_rows=None` across every pool (`elut_i`, `elut_ii`, `bulk`, `bind_i/ii`, `tcell_i/ii`, `quant_apc`), loading `100.0%` of `v14` (`+3.07M` extra MS/bulk rows). Legacy modes (`auto`, `full`, `v8_max_1200k`) unchanged.
2. **`--cyclic-epoch-sampling` (`CyclicDeckRegistry` + `SqrtStratifiedSampler(..., cyclic=True)`):** Lazily allocates one shuffled `np.int32` index permutation + integer cursor per pool/bucket (~15 MB total across 5M rows), guaranteeing **`100.0%` unique row coverage before any repeat** while keeping exact power-law exogenous bucket weights and logging per-pool pass counts.
3. **`--scale-aux-with-batch-size` + `timeout=86400` / `min_memory=24`:** Scales fixed auxiliary draws (`yeast`, `quant_apc`, `w10_ms1/nk/qabund`, `w11_dia_dda/rt/im`, `tcr_paired`, `dia_dda_contrast`, `nested_pairs`, `qad_pairs`) by `max(1.0, batch_size / 512.0)` so `bs=1024` doubles throughput across every modality cleanly, and raises Modal timeout to `24h` (with `--auto-resume`).

## 3. Clean 4-Arm Wave F Factorial + Scaling Matrix

All 4 arms lock the **proven 4-winner Wave E synthesis** (never previously run together):
- **`D3` simpler binding** (`tobit_beta_nll=0.50`, `direct_bilinear_rank=16`, `quant_allele_diff_weight=0.20`, NO `openness_gated_direct_bilinear`),
- **`aff_fluor_open_bound=0.50`** (recovering `E1`'s `76.3%` `IC50 II`, `+3.6–5.4 pp*` over `0.15`),
- **`recog_supply_anchor` ONLY** (NO `recog_peptide_tcr_surface` MLP — locking `E3`'s `97.3%` `CD8+` & `101.5%` `CD4+`, `+1.7/+5.1 pp*` over `E4`),
- **Unified FAMO + Gentle WSD (`decay=0.35`, `tcell_mod_l2=0.03`)**, `binding_groove` (87) + `13`-slot rim, `occupancy_weighted_pocket_energy`, Wave A zero-leakage decoys (`flank_dropout_p=0.25`).

| Arm | Run Name | Preset (`Params`) | Steps × `bs` | Data Engine | LR | Causal Role |
|---|---|---|---:|---|---:|---|
| **`F1`** | `F1_v14_hero_synth_3k_s42` | `M_5.3M` (`12.1M`) | `3,000 × 512` | `v8_max_1200k` + random | `3.5e-4` | Apples-to-apples 4-winner synthesis vs Wave E (`E1/E2/E3/E6`) |
| **`F2`** | `F2_v14_hero_uncapped_cyclic_3k_s42` | `M_5.3M` (`12.1M`) | `3,000 × 512` | **`uncapped` + cyclic** | `3.5e-4` | Strict 1-factor test of uncapped `100%` corpus + cyclic epoch-deck (`F2 vs F1`) |
| **`F3`** | `F3_v14_hero_fulldata_6k_bs1024_s42` | `M_5.3M` (`12.1M`) | **`6,000 × 1024`** (`2×` aux) | **`uncapped` + cyclic** | `4.2e-4` | Tier-3 Full-Data Hero (`4×` data seen; `100%` unique peptides across all 16 pools, `1.2–28×` row epochs on 14/16 pools) |
| **`F4`** | `F4_v14_hero_L15M_fulldata_6k_bs1024_s42` | **`L_15M` (`~30.5M`)** | **`6,000 × 1024`** (`2×` aux) | **`uncapped` + cyclic** | `3.5e-4` | Strict 1-factor capacity scaling (`2.5×` params) on full Hitlist `v14` data (`F4 vs F3`) |

## 4. Verification Plan
- Unit tests (`tests/test_wave_f_uncapped_cyclic_sampling.py`): `CyclicDeckRegistry` 100% unique-coverage-before-repeat, wrap-around reshuffle, `SqrtStratifiedSampler(cyclic=True)` parity for `sample` & `sample_blocks`, `cyclic=False` legacy parity, `pool_cap_mode="uncapped"` & `aux_scale` math.
- `ruff format --check`, `ruff check`, `ty check --error-on-warning`, and `pytest`.
- Launch all 4 arms on Modal `H100!`, verify live `uncapped` row counts (`3,824,135` `elut_i`, `1,206,097` `elut_ii`), `cyclic` sampler activation, `bs=1024` scaling, `L_15M` params, `wait=0ms`, and healthy VRAM before handing back status + scheduled monitor.
