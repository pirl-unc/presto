# Modular H100 Execution, Length-Bucketed Fast HNM & Hitlist 2.211 Export Normalizer Spec

- **Date:** 2026-12-26
- **Branch:** `feat/hitlist-2210-direct-export-adapter` (PR `#241` / follow-up perf & normalization PR)
- **Upstream Issue:** `pirl-unc/hitlist#1771`
- **Tracking:** `pirl-unc/presto#235`, `#236`

## 1. Empirical H100 Micro-Profiler Findings (`NVIDIA H100 80GB HBM3`, `PyTorch 2.9.1+cu128`)

Profiled a full realistic Wave H `bs=2048` step (`9,228` rows, `~24,400` unique `(pep, allele)` pairs, all 7 aux losses, `CompositeMuonAdamW`, `EMA`):

| Component | `G3` (`pairformer_monotone_dp`, `mb=1`, `60.2 GB`) | `G1` (`sliding_softpocket_fixed`, `mb=2`, `31.2 GB`) | Key Finding |
|---|---:|---:|---|
| `main_fwd_total` | **`3,076 ms`** | **`1,633 ms`** | `92%` of `G3` fwd (`2,837 ms`) is `PairformerMonotoneDPBindingHead` (`2,179 ms` layers + `445 ms` eager DP) |
| `main_bwd_total` | **`2,508 ms`** | **`2,429 ms`** | Inflated by per-layer checkpointing (`G3`), eager DP autograd tape (`~25 GB`), & `G1` `use_chunk_ckpt` |
| `aux_total` (7 passes) | **`1,090 ms`** | **`756 ms`** | 6 separate `_encode_all`/`forward_batch` + `.backward()` sweeps |
| `opt + clip + grad_norm + ema` | `63 ms` (`0.9%`) | `49 ms` (`1.0%`) | Negligible — leave untouched |
| **Dynamo Recompiles** | **`+26.7 s` spike on Step 5** (`[2/5]`) | **`recompile_limit (8)` hit on `readout` (`e_mod=None` vs Tensor) & `dtype`** | Dynamic unpadded `l_c` + optional `None` args in `readout` break compilation |
| **SDPA Alignment Bug** | `K = 87` (odd!) + unaligned `L` | — | Forces Cutlass/Flash SDPA fallback to unfused math SDPA on 4D float `bias_p2m`/`bias_m2p` |

## 2. Four Cohesive Modular Abstractions

### Module A: `models/execution_policy.py`
1. `FixedBucketPadder`: Canonical TensorCore-aligned bucket widths (`PEPTIDE_BUCKETS = (16, 24, 32, 40)`, `AUX_SEQ_BUCKETS = (16, 32, 64, 96, 128, 256, 512)`) + `pad_to_multiple(t, dim, mult=8)` for SDPA groove alignment (`K=87 -> 88`). Used uniformly across `_encode_all`, `_encode_ms_peptides`, `PairformerMonotoneDPBindingHead`, and `_SlidingRegisterBindingHead`.
2. `BindingComputePolicy`: Typed compute/memory policy (`pair_chunk`, `xattn_chunk`, `ffn_chunk`, `checkpoint_scope`, `pad_sdpa_multiple`) auto-selected from device VRAM (H100 80GB: `pair_chunk=2048`, `checkpoint_scope="full_chunk"` on `G3` cutting peak VRAM `60 GB -> ~20 GB` so even `L_15M` fits `mb=1`; `xattn_chunk=4096`, relaxed checkpointing on `G1`).
3. `V8CompileRegistry` (backing `compile_v8_submodules`): Compiles `encoder`, `ms_backbone`, `pres_interact`, `recog_interact`, `readout._compiled_core` (invariant tensor signature eliminating `[1/8] recompile_limit`), `PairformerMonotoneDPBindingHead.layers` + `MonotoneAlignmentDP`, and `_SlidingRegisterBindingHead.xattn_blocks` + `bidir_blocks` + `pep_rope_sa` + `cand_fuse` + `pocket_energy_proj` + `core_ordered_proj` + `direct_bilinear.out_proj`. Sets `torch._dynamo.config.cache_size_limit = 32` and `triton.coalesce_tiling_analysis = False`.

### Module B: Unified Auxiliary Execution in `training/train_v8.py`
1. Extend the shared `_encode_all` + single `.backward()` coordinator to include `tcr_infonce`, `tcell_mod_l2`, and `aff_offset_l2`.
2. Coalesce `apc_contrast` + `coreceptor_swap` into a single `forward_batch` + single `.backward()` when both are active.
3. Vectorize `compute_v8_nested_consistency_loss` register alignment to avoid mid-forward `.cpu().tolist()` stalls.

### Module C: Length-Bucketed Bilinear-Prefiltered Fast HNM in `training/on_the_fly_decoys.py`
1. Partition batch positives by `(mhc_class, proteome_key, length_bucket)` (exact lengths `8,9,10,11,12` for Class I, compact bins for Class II).
2. Draw deep length-matched fresh banks (`bank_size = 128..256` per length bucket).
3. Run `<2 ms` Stage-1 `score_fast_bilinear_proxy` per unique allele to select top `prefilter_topk = 24` allele-specific near-binders, then score ONLY those with `surface_only=True` full model + exact `logmeanexp` polyallelic bag aggregation.
4. Assign distinct top-ranked length-matched negatives per positive every step (`every-k=1` default, zero 16-peptide collapse).

### Module D: `data/hitlist_normalizer.py`
1. `HitlistMSProtocolNormalizer`: Canonical 10-axis mapping; detects `0` `"unalkylated"` rows in Hitlist `2.211` exports and maps `open_cysteinylation` on `acid_elution_ip` to `"unalkylated"` (auto-retiring once Hitlist `#1771` emits explicit `"unalkylated"`).
2. `PeptideFlankHydrator`: Builds a single compact `{peptide -> (source_n, source_c, n_term, c_term)}` index from already-loaded elution/processing Arrow pools (zero extra disk I/O) and hydrates missing flanks on `quantitative_ms_abundance`, `contrasts`, and `tcell_and_tcr`.
3. `ContrastCurationPolicy`: Shared contrast policy mapping `presence_delta < 0 -> left_censored_loss (-3.0, w=0.75)` and `presence_delta > 0 -> right_censored_gain (+3.0, w=0.75)`, enforcing the B2M-KO non-specific IP background guard (dropping positive B2M gains and `raw_lfc > 0.5` survivors), preserving `hipmhc_absolute` calibration, and hydrating flanks.
4. Schema-driven T-cell supplement fallback: Auto-overlays curated `v14b` `tcell_and_tcr_cls1/cls2` when Hitlist's `tcell_and_tcr.parquet` lacks `delivery`/`source_n` (auto-retiring once Hitlist `#1771` populates them).

## 3. Verification Gates
1. Unit tests covering every new module + bit-level math parity (`FixedBucketPadder`, `MonotoneAlignmentDP`, `BindingComputePolicy`, `HitlistMSProtocolNormalizer`, `PeptideFlankHydrator`, `ContrastCurationPolicy`, `LengthBucketedHardMiner`).
2. `./lint.sh` (`ruff check`, `ruff format --check`, `ty check --error-on-warning`) + `pytest`.
3. Re-run Modal `H100!` micro-profiler proving `~2.5–3.5×` steady-state speedup, `0` Dynamo recompiles after Step 0, and `~20–30 GB` peak VRAM on `G3`.
4. Quick `H0b` (`1,500 × bs=1024`) parity screen confirming **`11/11` biological causality**, restored `1:99 I/II` (`>= 90% / 85%`), restored `CD4+`/`CD8+`, AND keeping all Hitlist `2.211` wins (`99%+ IC50 I`, `104%+ RT/IM`, `147%+ Tm`) before launching clean fast Wave H2 (`H1`–`H3`, `5,000 × bs=2048`).
