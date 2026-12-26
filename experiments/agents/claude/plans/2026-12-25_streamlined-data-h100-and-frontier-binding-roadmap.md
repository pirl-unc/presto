# Multi-Wave Plan: Streamlined Hitlist↔Presto Data Contract, Batch Diversity, Full-H100 Occupancy, and Frontier Binding Interfaces

**Date:** 2026-12-25  
**Owner:** Antigravity  
**Status:** Active Implementation (Wave F stopped cleanly after matched Step `1,000`–`2,500`; Waves 1–4 implementation underway; **zero training runs until all of Waves 1–4 are complete**)  
**Parent Presto Tracking:** [pirl-unc/presto#235](https://github.com/pirl-unc/presto/issues/235) *(linked from [#223](https://github.com/pirl-unc/presto/issues/223))*

---

## 0.5. Wave F Empirical Forensics & Actionable Plan Refinements (Post-Early-Stop Analysis)

Stopping Wave F (`F1`–`F4`) cleanly at Step `1,000`–`2,500` saved `~$115` while yielding **five decisive empirical insights** that directly validate and sharpen Waves 1–4:

1. **Empirical Proof of `#224`/`#230` Serial Allele-Loop Latency (`F2` vs `F1` vs `F3`):** At identical `bs=512` (`3,165` rows, `mb=1`), uncapped `F2` ran **1.5× slower** than capped `F1` (`5.4–6.97 s/step` vs `3.6–4.76 s/step`), whereas `F3` (`bs=1024`, `6,815` rows = `2×` rows + `2×` aux pairs) ran at `6.0–6.4 s/step` — actually *faster* than `F2` at Steps `1,250–1,500`! Uncapped shards draw from all `392+146` studies → more unique alleles per batch → more serial Python `for al_i in range(n_al)` GPU launches (`#224`). Eliminating `#224` + `#230` + enabling `torch.compile` + `k_uniform: 8 → 4` (`#226`) will also eliminate `F4`'s `mb=2.0` split (`L_15M`), unlocking **single-microbatch `L_15M` training on one H100**.
2. **Rare-Allele Starvation, Cross-Species `Pig` Decay, and `CD8+ Multimer` Over-Epoching Validate Wave 2 (`#228`, `#229`, `#226`):**
   - Rare Class II alleles stayed starved (`DPB1*01:01 = 0.00–0.13`, `DQB1*02:02 = 0.13–0.33`, `DRB1*12:01 = 0.13–0.20`) while mega-alleles hit `0.73–0.80` (`DPB1*11:01`, `DRB3*02:02`).
   - Non-human `Pig SLA-1*04:01` decayed **−10 to −12 pp** late in training (`F1`: `99.6% → 86.1%`, `E6`: `97.5% → 85.8%`, `F4`: `88.4% → 84.9%`) as unstratified human mega-alleles overwhelmed minority species.
   - `CD8+ Multimer` decayed on `F1` (`0.589 → 0.500` by Step 2,500) while `CD8+ Activation` soared (`0.662 → 0.761`), showing that `BatchRecipe` (`#227`/`#226`) must explicitly track and flag small-pool over-epoching and stratify T-cell pools by `tcell_assay_family`.
3. **Stability Head Overfitting on `L_15M` & Multi-Pass Runs (`Clean HL II n=17` Monotonic Decay):** Every Wave F `M_5.3M` arm started at `+108%`–`+179%` SoTA on `Clean HL II (17)` at Step `500` then decayed monotonically (`F1`: `178.8% → 19.0%`; `E6`: `152.9% → 37.0%`), while higher-capacity `F4` (`L_15M`) collapsed *immediately* (`-18.0%` @500, `-27.5%` @1,000) even while hitting `#1` on `Exp HL I (1,214)` (`81.0%`) and `Jappe Tm (400)` (`151.5%`). **Root cause:** `thermodynamic_half_life_anchor` was OFF in Wave F, letting the unconstrained kinetic head memorize the ~30 clean Class II stability rows. **Plan update:** Wire `thermodynamic_half_life_anchor=True` + tight `half_life_kinetic_residual_bound=0.45` into the Wave 4 clean anchor & Tier-2 `L_15M` recipe (and monitor `Clean HL II` + `I__radioactivity__clean`).
4. **Stage-3 Biological Causality Failure (`ko_cls2_b2m_spared = -2.0..-2.96`, `ko_cls2_hladoa_lift = -1.1..-2.06`):** Every arm (`E6`, `F1`–`F4`) failed both Class II KO causality checks and worsened over training because `ZeroAtWTContextModulator` applies an unconditional class-agnostic `beta = self.shift(z_ctx)` inside `pres_ctx_mod`, so overwhelmingly Class I `B2M` KO contrasts bleed a massive `-2.8` shift directly onto Class II. **Plan update:** Stratify `apc_perturbation_contrasts` cleanly in `BatchRecipe` (`#227`) AND add an opt-in openness/class-aware context modulation gate in `pres_ctx_mod` (zero-at-WT preserved, zero sequence-only class leakage because it routes through the sequence-derived groove openness `open_prob` / `z_pres_base`!).
5. **Class II Physics Ceiling & `L_15M` Capacity Signal Validate Wave 4 (`G0`–`G4`):** `F4` (`L_15M`) jumped pure Class II binding physics `+5.0 pp` (`0.250 → 0.300`) and `IC50 II` `+3.0 pp` (`68.3% → 71.3%`, highest Step-1,000 pure `IC50 II` ever), yet pure Class II physics still lags presentation by `10–14 pp`. Screening `G0`–`G4` at `M_5.3M` in Tier 1 and scaling the winning binding architecture to single-microbatch `L_15M` in Tier 2 directly attacks this ceiling.

---

---

## 0. Executive Summary & Sequencing Discipline

A full end-to-end audit of Hitlist↔Presto ingestion, batch sampling, negative generation, H100 kernel dispatch, and our binding head revealed **three distinct structural bottlenecks**:

1. **Excess surface area across Hitlist ↔ Presto (~9,500+ LOC of adapter & sampler glue):** Split Hitlist export layouts (`bundle_dir` + `training_corpus/v12+` + separate T-cell/raw exports) feed 7 bespoke Presto compilers producing 21 shards consumed by 6 overlapping samplers. That excess surface area directly caused silent drops (`605,982` untyped MS rows never loaded; `79%–92.5%` of Wave 11 RT/IM/intensity rows dropped at build time) and sampler drift (non-cyclic auxiliary pools, off-by-default exogenous stratification, `[:20_000]` 1–2 study slices).
2. **Batch diversity, negative-generation, and H100 occupancy bugs (#4–#12):** Fixing exogenous stratification, `SyntheticNegativeLayerer`, `CausalCrossEndpointNegativeGenerator`, `AlleleSwapPool`, decoy ratio (`k_uniform: 8 → 4`), serial per-allele Python loops (`~500–750` tiny CUDA launches/forward), 9 separate auxiliary passes + ~25 `.item()` syncs/step, `torch.compile`, AIMD VRAM packing, and `_REPO_EXCLUDES` unlocks **`2–4×` faster H100 steps** and **`1.5×–12×` clean multi-pass cyclic coverage** across 100% of Hitlist `v14`.
3. **Binding-interface structural limitations (`models/presto_v8.py:1310-2060, 5525-5795`):** Our current binding head drops `p_coords` in `sliding_softpocket` (blind to C-terminal distance `d_C`), pre-enumerates rigid 9-mer Gaussian slices before attention, performs 1-way 1-layer peptide→MHC attention with zero induced fit (MHC groove slots never update), maintains no explicit `L × 87` residue-pair track, and never lets peptide flanking regions (PFRs) attend to the MHC groove rim.

### Strict Wave Ordering (PR-by-PR across both repositories)

1. **Wave 0 (Both Repos — This Spec):** File crisp, evidence-backed issues on `pirl-unc/hitlist` (3 issues) and `pirl-unc/presto` (1 master roadmap + 11 wave sub-issues).
2. **Wave 1 (Hitlist + Presto — Lossless Unified Data Contract & Plain-English Loader):** Land Hitlist's canonical 4-table lossless export PRs AND Presto's manifest-driven `StratifiedCyclicPool` + plain-English `BatchRecipe` PRs so data loading is rock-solid, zero-cap, and 100% accounted for before modeling sweeps.
3. **Wave 2 (Presto — Batch Diversity & Negative-Generation Fixes, Bugs #4–#8):** Turn on calibration-safe exogenous cyclic stratification, fix `SyntheticNegativeLayerer` / `CausalCrossEndpointNegativeGenerator` / `AlleleSwapPool`, and rebalance stream fractions + decoy ratio for multi-pass coverage.
4. **Wave 3 (Presto — Full-H100 Occupancy & Throughput Engine, Bugs #9–#12):** Vectorize out all per-allele Python loops, unify shared sequence encoding + bulk metric sync in `train_step_v8`, enable `torch.compile` + aggressive 80 GB AIMD + block-sorted ZSTD reads, and fix `_REPO_EXCLUDES`.
5. **Wave 4 (Presto — Binding-Interface Head-to-Head Ablation, `G0`–`G4`):** On the exact same streamlined full-H100 engine, run a controlled **Tier-1 Fast Screen (`1,500` steps)** comparing:
   - **`G0`:** Unmodified current sliding-register binding head (clean anchor on the Wave 1–3 engine),
   - **`G1`:** Current binding head with representation fixes (`p_coords` dual-terminus bugfix + RoPE + global summaries + PFR↔MHC rim attention),
   - **`G2` (Design B):** Multi-round bidirectional sliding-register binding head with iterative induced-fit register feedback,
   - **`G3` (Design A — Recommended Frontier):** Iterative residue-level Pairformer (`L × 87` pair track + global summaries + RoPE + dual-terminus + 12-role feedback) + Differentiable Monotone Alignment Forward-Backward DP head (+ optional PDB `Cβ–Cβ` contact auxiliary loss),
   - **`G4` (Design C):** Unconstrained contact-map Pairformer + Sinkhorn doubly-stochastic alignment + PDB `Cβ–Cβ` contact supervision.
   Promote Tier-1 winner(s) to **Tier-2 Detailed Validation (`4,000–6,000` steps, full multi-pass Hitlist `v14`)** strictly in `% SoTA` with 4,000-resample paired bootstrap 95% CIs and PDB/VAL register accuracy.

---

## 1. Hitlist Upstream Streamlining Spec (`pirl-unc/hitlist`)

### What Presto Found Auditing Hitlist Ingestion
- Presto currently has to read **three disconnected Hitlist export surfaces** (`training_bundle` + `training_corpus/v12+` + separate T-cell bundles & raw `~/.hitlist/sanz_bravo_...` files), requiring ~4,500 LOC across 7 compiler scripts (`corpus_builder.py`, `build_v12_unified_corpus.py`, `build_wave10_holistic_hitlist.py`, `scripts/build_wave11_dia_dda_intensity.py`, `bulk_proteomics_ingestion.py`, `quantitative_processing_ingestion.py`, `hitlist_binding_expansion.py`).
- Presto re-implements allele parsing/resolution (`FastGrooveResolver`, `ensure_4domain_mhc`, `_CELL_LINE_ALLELE_FALLBACKS`), `ms_sample_id`/PMID metadata backfills (`_load_v12_sample_metadata`), column renamers (`normalize_v12_processing_df`, `normalize_v12_quant_ms_df`), and brittle `_dia`/`_dda` condition-string stripping.
- Because new modalities entered via bespoke "Wave" adapters, `605,982` untyped MS rows (`elution_ms_untyped_mhc.parquet`) were omitted from the trainer's required-shard list, and `79%–92.5%` of `quantitative_ms.parquet`'s intensity (`1,926,949 → 145,014`), retention time (`582,702 → 98,575`), and ion mobility (`99,321 → 20,789`) rows were silently dropped by adapter-local caps.

### Target Canonical Hitlist Export Contract (4 Lossless Tables + `manifest.json`)
1. **`observations.parquet`** *(partitioned cleanly by plain-English `modality`: `class1_elution_ms`, `class2_elution_ms`, `untyped_elution_ms`, `binding_and_stability`, `tcell_and_tcr`, `antigen_processing`, `bulk_proteomics`, `yeast_display_binding`, `nk_receptor_binding`, `quantitative_ms_abundance`, `ms_retention_time`, `ms_ion_mobility`)*:
   - Flat, self-describing columns: `observation_id`, `modality`, `endpoint`, `study_id`, `dataset_id`, `run_group_id`, `split` (`train`/`validation`/`test`), `unseen_study_val`, `peptide`, `source_n`, `source_c`, `n_terminus`, `c_terminus`, `proteome_id`, `source_protein`, `mhc_ids: list<int32>` (empty `[]` for untyped MS / MHC-free processing / MS physics), `value`, `qualifier`, `unit`, `precursor_charge`, `tcr_alpha`, `tcr_beta`, `coreceptor`, plus canonical pre-joined `species_*`, `assay_method_*`, `ms_assay_*` (10-axis), `apc_context_*` (machinery, cytokines, delivery, pH, temperature, time).
   - **Invariant:** Zero arbitrary export-time row caps; 100% row conservation (`accepted + excluded == total`) documented in `manifest.json`.
2. **`mhc_catalog.parquet`**:
   - Single deduplicated allele table resolved via `mhcseqs >= 2.63.0` (`mhc_id`, `canonical_allele`, `mhc_class`, `gene`, `species`, `species_category`, `is_mutant`, `groove1`, `groove2`, `stalk1`, `stalk2`, `binding_groove`, `groove_surface`, `aliases`).
3. **`proteomes.parquet`**:
   - Unified host + pathogen protein table (`proteome_id`, `protein_id`, `species`, `gene_name`, `sequence`).
4. **`contrasts.parquet`**:
   - First-class paired within-sample / within-condition contrasts (`contrast_id`, `contrast_type` [`apc_perturbation`, `dia_vs_dda`], `obs_id_a`, `obs_id_b`, `peptide`, `perturbation_target`, `condition_a`, `condition_b`, `delta_value`, `study_id`, `split`).
5. **`manifest.json`**:
   - Schema version, `hitlist` & `mhcseqs` versions, exact per-table & per-modality row counts by split, SHA-256 checksums, and explicit `test_accessed` / `excluded_summary` accounting.

### Hitlist Issues to File
- **Hitlist Issue A:** Unified lossless 4-table `training_export` format (`observations`, `mhc_catalog`, `proteomes`, `contrasts` + `manifest.json`) with zero export-time caps.
- **Hitlist Issue B:** Pre-joined `mhc_catalog.parquet` (`mhc_ids` integer FKs) and normalized sample/assay/APC/T-cell covariates across all modalities (cross-referencing `#1722` & `#1615`).
- **Hitlist Issue C:** First-class `contrasts.parquet` (within-sample APC KO/OE & DIA-vs-DDA pairs) and lossless export of untyped MS, LC retention time, and TIMS ion mobility.

---

## 2. Presto Multi-Wave Plan (`pirl-unc/presto`)

### Wave 1 — Streamlined Lossless Corpus & Plain-English `StratifiedCyclicPool` / `BatchRecipe`

#### Plain-English Stream Names & Configuration Schema (Zero Cryptic Abbreviations!)
Every training stream—primary, auxiliary, MS physics, or pair sampler—is defined through one declarative `BatchStreamConfig` dataclass:

```python
@dataclass(frozen=True)
class BatchStreamConfig:
    stream_name: str                            # Plain-English canonical stream name
    stratify_by: str | tuple[str, ...] | None   # Exogenous grouping key (NEVER targets/qualifiers/lengths!)
    stratum_temperature: float = 0.70           # 1.0 = natural proportion, 0.70 = boosted rare strata, 0.0 = uniform
    examples_per_stratum_block: int = 1         # >1 guarantees dense within-allele / within-run ranking pairs
    batch_fraction: float = 0.0                 # Share of base batch_size (scales automatically with batch_size!)
    cyclic_without_replacement: bool = True     # 100% unique row coverage before any repeat within every stratum
```

Canonical plain-English stream names (replacing `elut_i`, `aff_quant_ii`, `w11_rt`, `nested_ii`, `qad`, `q1_proc`, `w10_qabund`, etc.):

| Stream Name (`stream_name`) | Modality / Purpose | Exogenous `stratify_by` | `stratum_temperature` | `examples_per_stratum_block` |
|---|---|---|---:|---:|
| `class1_elution_ms` | Typed Class I MS elution ligands | `"mhc_allele"` *(mono/multi split)* | `0.70` | `1` |
| `class2_elution_ms` | Typed Class II MS elution ligands | `"mhc_allele"` *(mono/length curriculum)* | `0.70` | `1` |
| `untyped_elution_ms` | Untyped-MHC MS ligands (`605,982` rows) | `"study_id"` | `0.70` | `1` |
| `class1_quantitative_affinity` | Class I IC50 / Kd / EC50 | `("mhc_allele", "endpoint")` | `0.70` | `1` |
| `class2_quantitative_affinity` | Class II IC50 / Kd / EC50 | `("mhc_allele", "endpoint")` | `0.70` | `4` |
| `class1_qualitative_binding` | Class I qualitative binding | `"mhc_allele"` | `0.70` | `1` |
| `class2_qualitative_binding` | Class II qualitative binding (`462k` rows) | `"mhc_allele"` | `0.70` | `1` |
| `peptide_mhc_stability` | Half-life / `koff` / `Tm` / `Td50` | `("mhc_class", "endpoint", "detector")` | `0.50` | `1` |
| `class1_tcell_response` | CD8+ T-cell functional & multimer assays | `"tcell_assay_family"` | `0.50` | `1` |
| `class2_tcell_response` | CD4+ T-cell functional & multimer assays | `"tcell_assay_family"` | `0.50` | `1` |
| `paired_tcr_recognition` | Paired TCRα/β–pMHC recognition | `None` | `1.00` | `1` |
| `antigen_processing_cleavage` | 20S/i20S, ERAP1, TAP, MEROPS proteases | `("source", "enzyme")` | `0.50` | `1` |
| `bulk_proteomics_digests` | 4-enzyme MHC-free bulk digests | `"enzyme"` | `0.50` | `1` |
| `apc_perturbation_contrasts` | Paired KO/OE/cytokine APC contrasts | `("dataset_id", "perturbation_target")` | `0.50` | `1` |
| `yeast_display_binding` | Continuous yeast display & `±HLA-DM` | `("source", "mhc_allele")` | `0.50` | `1` |
| `nk_receptor_binding` | HLA-E/NKG2A/NKG2C & KIR recognition | `("source", "endpoint")` | `0.50` | `1` |
| `quantitative_ms_abundance` | Quantitative MS intensity runs (`1.93M` raw) | `"ms_run_group"` | `0.50` | `16` |
| `ms_retention_time` | LC retention time (`583k` raw observed) | `"ms_run_group"` | `0.50` | `16` |
| `ms_ion_mobility` | TIMS `1/K0` ion mobility (`99k` raw) | `"ms_run_group"` | `0.50` | `16` |
| `paired_dia_vs_dda_ms` | Within-sample DIA − DDA deltas | `None` | `1.00` | `1` |
| `class2_nested_set_pairs` | Monoallelic Class II substring sisters | `"mhc_allele"` | `0.50` | `1` |
| `cross_allele_affinity_pairs` | Exact same-peptide cross-allele pairs | `"pair_difficulty"` | `0.65` | `1` |
| `pdb_crystal_registers` | PDB X-ray binding-core registers | `None` | `1.00` | `1` |

#### Wave 1 Hard Invariants (Unit-Tested & Enforced at Startup)
- **100% Shard Accounting:** Every `.parquet` file in the corpus directory MUST map to an active `BatchStreamConfig`, a validation panel, a reference table (`host_protein_sequences`, `mhc_catalog`), or an explicit `ignored_shards` allowlist with a written reason—otherwise fail fast at Step 0.
- **Zero Silent Truncation:** Remove hardcoded build caps in `scripts/build_wave11_dia_dda_intensity.py` (`max_per_dataset`, `max_obs_per_dataset`, `20k` RT cap, `30k` IM cap) and fail fast if `loaded_train_rows != shard_train_rows` unless an explicit `--max-rows-override` flag is supplied.
- **Complete Partition Conservation:** Any curriculum split (`length <= 14` vs `length >= 15`, monoallelic vs multiallelic) asserts `sum(len(part) for part in parts) == len(parent)`.
- **Hitlist Unified-Export Reader:** Add direct reader for Hitlist's 4-table unified export (`observations.parquet`, `mhc_catalog.parquet`, `proteomes.parquet`, `contrasts.parquet`) once Hitlist Wave 1 PRs merge, retiring ~3,000+ LOC of legacy Wave 9/10/11 glue.

### Wave 2 — Batch Diversity & Negative-Generation Bugfixes (#4–#8)
- **#4 Exogenous Cyclic Stratification Default ON:** Enable `stratify_by="mhc_allele"` / `("mhc_allele", "endpoint")`, `stratum_temperature=0.70`, `cyclic_without_replacement=True` across all primary streams (strictly exogenous—never conditioning on target, qualifier, or peptide length); log per-stream `min / median / max` stratum epoch counts.
- **#5 `SyntheticNegativeLayerer` Full Catalog:** Initialize `mhc_pools` directly from `pool.unique_mhc_catalog()` across all loaded pools (`0.1 ms`, `0 MB`, 100% of all alleles across all 392/146 studies) instead of slicing `[:20_000]` (which only covered 1–2 studies starting with `Bos taurus` and inflated 80k eager `Observation` objects).
- **#6 Balanced & Scaled `CausalCrossEndpointNegativeGenerator`:** Partition emission budget across `{class1_quant_nonbinder, class2_quant_nonbinder, unstable_half_life}` with shuffled traversal (preventing Class I non-binders from exhausting the cap before Class II or stability rows are ever reached!) and scale `max_emitted_per_step` proportionally with `batch_size`.
- **#7 `AlleleSwapPool` Full-Corpus Exclusion & Balanced Reservoir:** Pass the full corpus `_elut_pos_pairs` set into `AlleleSwapPool` (eliminating false-negative contrasts on promiscuous Class II ligands) and maintain a per-allele capped reservoir so mega-alleles cannot flush rare alleles from the contrast pool.
- **#8 Multi-Pass Batch Quota & Decoy Ratio Rebalance:** Reduce `k_uniform` (`8 → 4`, keeping `k_same_protein=2` + `k_hard=2`) to lower decoy share from `62% → ~45%` and double real training rows per GPU step at identical VRAM; rebalance starved streams (`class2_qualitative_binding`, `class1_elution_ms`, `untyped_elution_ms`, `yeast_display_binding`) so full Hitlist `v14` achieves `1.5×–12×` cyclic passes in a `6,000–8,000`-step H100 run.

### Wave 3 — Full-H100 Occupancy & Throughput Engine (#9–#12)
- **#9 Eliminate Per-Allele Python Loops & `.cpu().tolist()` Syncs:** Replace all 3 `for al_i, cnt in enumerate(al_counts):` loops + `.bincount(...).cpu().tolist()` stalls in `_SlidingRegisterBindingHead` (`models/presto_v8.py:1834-1890`) and `_DirectPocketBilinearModule` (`models/presto_v8.py:661-695`) with fully batched/bucketed GPU TensorCore ops (eliminating `500–750` tiny serial CUDA launches per forward pass).
- **#10 Unified Sequence Encoding & Deferred Metric Sync in `train_step_v8`:** Share one `_encode_all` cache across the main batch and auxiliary binding contrasts (`cross_allele_affinity_pairs`, `class2_nested_set_pairs`, `allele_swap`, `apc_perturbation_contrasts`, etc.) and replace ~25 sequential `.item()` CUDA sync stalls (`training/train_v8.py:2834-3045`) with one single bulk `torch.stack(...).cpu().tolist()` at step end.
- **#11 `torch.compile`, Full-80GB AIMD & Block-Sorted ZSTD Reads:** Enable `torch.compile` on sequence/groove/binding blocks; raise `AdaptiveMicrobatchController` `target_low: 0.65 → 0.78` (`target_high: 0.88`) to pack 70–75 GB VRAM in 1 micro-batch on H100; sort drawn indices before `materialize_many()` inside `StratifiedCyclicPool` so ZSTD blocks are decompressed once per block.
- **#12 Fix Modal Launch Upload Stall:** Add `"output"` to `_REPO_EXCLUDES` in `scripts/runplz_presto_v6.py:132-169`.

### Wave 4 — Binding-Interface Diagnosis Fixes & Frontier Architecture Comparison (`G0`–`G4`)

#### Diagnosis Summary (`models/presto_v8.py:1310-2060, 5525-5795`)
1. `p_coords` is computed at L5534 and **never passed into `sliding_softpocket`** (peptide encoder is blind to C-terminal distance `d_C = L − 1 − i`).
2. Rigid 9-mer slicing + fixed Gaussian blurring (`anchor_pinned_bulge`) collapses non-canonical Class I bulges/extensions and kinked Class II cores before any cross-attention.
3. 1-way 1-layer attention gives zero peptide→MHC induced-fit feedback.
4. No explicit 2D `L × 87` residue-pair representation `Z_ij`.
5. PFRs (`z_n_pfr`, `z_c_pfr`) never attend to MHC groove-rim residues.
6. Local residues never receive global `(peptide_summary, mhc_summary)` conditioning.

#### Exact 5-Arm Head-to-Head Matrix (Controlled Single-Factor Progression on the Streamlined Wave 1–3 Engine)

| Arm | Architecture | What Changes vs Previous Arm | Key Capabilities & Inductive Bias |
|---|---|---|---|
| **`G0`** | **Clean Current Baseline** | Wave F winner on the new Wave 1–3 streamlined full-H100 engine | Exact reference anchor (`_SlidingRegisterBindingHead`, zero binding math changes) |
| **`G1`** | **Fixed Current Baseline** | Fixes `p_coords` dead code + adds **RoPE**, bounded **dual-terminus distances** (`dist_from_n_term`, `dist_from_c_term`, `log_peptide_length`), **global `(z_pep, z_mhc)` AdaLN conditioning**, and **PFR↔MHC rim cross-attention** | Isolates pure representation & PFR-attention fixes on current sliding head |
| **`G2`** | **Design B: Multi-Round Bidirectional Sliding-Register** | Adds **2–3 rounds of bidirectional peptide ↔ MHC cross-attention** before candidate scoring, feeding Round `t` register/PFR/bulge occupancy back into the 87 `binding_groove` residues before Round `t+1` (fully vectorized, zero per-allele Python loops) | Isolates true induced fit + iterative register feedback while keeping explicit sliding spans |
| **`G3`** | **Design A: Iterative Residue-Level Pairformer + Differentiable Monotone Alignment DP** *(Recommended Frontier)* | Replaces rigid 9-mer slicing & Gaussian blurring with: (1) explicit **`L × 87` pair track `Z_ij`** (`d_pair=32`) + global summaries + RoPE + dual-terminus + canonical MHC groove coords; (2) **3–4 Pairformer layers** (bidirectional pair-biased attention + outer-product + axial/diagonal 2D conv pair updates + 12-role `{N_PFR, P1..P9, Bulge, C_PFR}` feedback); (3) **exact log-space Forward-Backward Monotone DP** (`<0.3 ms` GPU) emitting exact `log Z`, exact per-residue marginals `γ(i, state)` exposed in `predict_panel()`, exact TCR-facing bulge routing into Recognition, and optional PDB `L × 87` `Cβ–Cβ < 8 Å` contact supervision! | Unifies arbitrary Class I bulges/extensions & Class II sliding registers/PFRs in one differentiable physics engine (`~300–450 MB` pair activations on H100, `torch.compile`-native) |
| **`G4`** | **Design C: Unconstrained Contact-Map Pairformer + Sinkhorn** | Same Pairformer + triangular/axial updates on `Z_ij`, decoding `log10_kd` directly via Sinkhorn doubly-stochastic alignment + PDB `Cβ–Cβ` contact supervision (no 12-state DP automaton) | Tests whether removing the monotone 9-pocket automaton helps or hurts weak-label MS elution generalization |

#### Evaluation & Statistical Rigor Contract (`AGENTS.md`)
- **Tier-1 Fast Screen:** `1,500` steps each on Modal `H100!` (`bs=1024–2048` on the Wave 3 fast engine, `~1.5–2h/arm`, `~$6–$8/arm`), strictly 100% pure wet-lab, `test_accessed=False`.
- **Tier-2 Detailed Validation:** Top 2–3 Tier-1 architectures scaled to `4,000–6,000` steps (`multi-pass full Hitlist v14`) with full `1:999` PPV, `val_predictions.npz` dumps, 4,000-resample paired bootstrap 95% CIs strictly in `% SoTA`, PDB (`orig/+5N/+5C`) + unseen VAL register accuracy, and per-allele / per-length forensics.
- **Tier-3 Hero Candidate:** Multi-seed (`2–3` seeds) confirmation strictly on the proven Tier-2 winner.

---

## 3. Registered Issue Map

### Upstream `pirl-unc/hitlist` (3 Issues)
- [pirl-unc/hitlist#1723](https://github.com/pirl-unc/hitlist/issues/1723) — Unified lossless 4-table `training_export` contract (`observations`, `mhc_catalog`, `proteomes`, `contrasts` + `manifest.json`, zero export-time caps)
- [pirl-unc/hitlist#1724](https://github.com/pirl-unc/hitlist/issues/1724) — Pre-resolved `mhc_catalog.parquet` (`mhc_ids` FKs via `mhcseqs >= 2.63.0`) and unified sample/assay/APC/T-cell covariates across all modalities
- [pirl-unc/hitlist#1725](https://github.com/pirl-unc/hitlist/issues/1725) — First-class `contrasts.parquet` (within-sample APC perturbations & DIA-vs-DDA pairs) and lossless untyped MS / RT / TIMS ion mobility export

### Downstream `pirl-unc/presto` (Master Roadmap + 11 Wave Sub-Issues)
- **Master Roadmap:** [pirl-unc/presto#235](https://github.com/pirl-unc/presto/issues/235) *(linked from [#223](https://github.com/pirl-unc/presto/issues/223))*
- **Wave 1 (Lossless Data Contract & Plain-English Loader):**
  - [#225](https://github.com/pirl-unc/presto/issues/225) — Manifest-driven lossless corpus loader, 100% shard accounting, zero Wave 11 caps, untyped-MHC MS (`605,982` rows), complete length partitions, Hitlist 4-table bridge
  - [#227](https://github.com/pirl-unc/presto/issues/227) — Unified `StratifiedCyclicPool` + plain-English declarative `BatchRecipe` (zero cryptic abbreviations, cyclic decks across all primary/aux/pair streams)
- **Wave 2 (Batch Diversity & Negative-Generation Fixes, Bugs #4–#8):**
  - [#228](https://github.com/pirl-unc/presto/issues/228) — Enable calibration-safe exogenous allele/species/assay cyclic stratification by default (`#4`)
  - [#229](https://github.com/pirl-unc/presto/issues/229) — Fix `SyntheticNegativeLayerer` full catalog (`#5`), balanced/scaled `CausalCrossEndpointNegativeGenerator` (`#6`), `AlleleSwapPool` full exclusion & reservoir (`#7`)
  - [#226](https://github.com/pirl-unc/presto/issues/226) — Rebalance batch stream fractions & OTF decoy ratio (`k_uniform: 8 → 4`) for multi-pass full-Hitlist coverage (`#8`)
- **Wave 3 (Full-H100 Occupancy & Throughput Engine, Bugs #9–#12):**
  - [#224](https://github.com/pirl-unc/presto/issues/224) — Eliminate serial per-allele Python loops & `.cpu().tolist()` sync stalls inside binding forward passes (`#9`)
  - [#230](https://github.com/pirl-unc/presto/issues/230) — Unify shared sequence encoding & eliminate ~25 `.item()` CUDA sync stalls in `train_step_v8` (`#10`)
  - [#231](https://github.com/pirl-unc/presto/issues/231) — Enable `torch.compile`, full-80GB H100 AIMD packing, block-sorted ZSTD reads, fix `_REPO_EXCLUDES` (`#11` & `#12`)
- **Wave 4 (Binding-Interface Fixes & Frontier Protein:Protein Architecture Screen, `G0`–`G4`):**
  - [#232](https://github.com/pirl-unc/presto/issues/232) — `G1` (Fixed Current Baseline): `p_coords` dead-code fix, RoPE + dual-terminus distances, global summaries, PFR↔MHC rim cross-attention
  - [#234](https://github.com/pirl-unc/presto/issues/234) — `G2` (Design B): Multi-round bidirectional sliding-register binding head with iterative induced-fit register feedback
  - [#233](https://github.com/pirl-unc/presto/issues/233) — `G3` (Design A: Iterative Pairformer + Differentiable Monotone Alignment DP + optional PDB `Cβ–Cβ` contacts) & `G4` (Design C: Contact-Map Pairformer + Sinkhorn) + Controlled Tier-1/Tier-2 Head-to-Head Screen vs `G0`/`G1`/`G2`
