# Wave L Attempt 2 (GCP Flex-Start `H100`) & Pre-Launch Fixes Spec

**Date:** 2026-12-29  
**Author:** Antigravity  
**Branch / Base:** `feat/tensor-collation-and-lab-digestion` @ `16eace3c`  
**Handoff Reference:** [handoff_wave_l_next_agent_2026-12-29.md](../../../../tasks/handoff_wave_l_next_agent_2026-12-29.md)  
**Design Baseline:** [2026-12-29_unified-register-affinity-and-largen-eval.md](./2026-12-29_unified-register-affinity-and-largen-eval.md)

> **Multi-Agent Hygiene:** Never modify, reset, or stage Codex's untracked/dirty files or write to Codex's private bucket `gs://presto-g1-357760984037-20261228-ce8f/`. Use a dedicated Antigravity GCS bucket (`gs://presto-wave-l-357760984037-20261229/`).  
> **Strict Blinding:** Canonical Hitlist `TEST` (`test_accessed = False`) and unpublished UNC NUT carcinoma (`nut_blind_v1/`, `noncta_300g/`) remain strictly sealed throughout Wave L.

---

## 1. Ground-Truth Audit Findings (Verified Against `16eace3c` & Live `~/.hitlist/releases/v16`)

1. **Three commits landed on top of `214b6b9f`:**
   - `f5f3d63f`: Full 1-epoch GCP `G1` closeout (`2,972` steps, `3,042,375` ligand rows).
   - `b73b24ae`: Wrapped cached `build_imgt_groove_coords()` tensor creation in `with torch.inference_mode(False):` so tensors cached during eval remain safe for trainable projections in backward (captured in `tasks/lessons.md`). **All new cached constant tensors (`apply_rope_1d`, `arange` grids) MUST follow this exact pattern and include an inference-before-training backward unit test.**
   - `16eace3c`: Refined `AdaptiveMicrobatchController` so `max_safe_cap` latches on high-VRAM shrink only when `micro_batches == 1`, allowing split batches to recover from transient warmup spikes.
2. **NK (`pmid:37558657`) Train/Val Peptide Disjointness — ALREADY VERIFIED `0` OVERLAP:**
   - Audited live `~/.hitlist/releases/v16` through `IndirectAssaySampler` with the runner's `il_holdout_modalities=("antigen_processing", "yeast_display_binding", "nk_receptor_binding")`:
     - Train: `46,518` NK rows (`33,891` unique I/L-collapsed peptides, `7` samples, `9` double-diff arm pairs).
     - Val: `4,953` NK rows (`3,635` unique I/L-collapsed peptides, `7` samples, `9` double-diff arm pairs).
     - **I/L-collapsed peptide overlap = `0`!**
   - Both `load_hitlist_v2_release` (`data/hitlist_v2_loader.py:2483`) and `IndirectAssaySampler` (`data/indirect_assay_pairs.py:926`) invoke the identical `_apply_v2_il_holdout_filter(..., modality="nk_receptor_binding")`. We will lock this invariant with an automated regression test.
3. **Live `v16/pmhc_assays.parquet` Recurring-Threshold Censoring Audit:**
   - `v16/pmhc_assays.parquet` (`1,916,975` rows) has columns `obs_id, sample_id, peptide, mhc_ids, endpoint, value, qualifier, unit, is_below_lod, lod_value` (joined with `samples.parquet`: `study_id, dataset_id, pmid, mhc_class, assay_preparation, assay_mechanism, assay_detector`) — it does **not** carry legacy `qualitative_measurement` strings or `reference_authors`.
   - In `data/measurement_curation.py:456-462`, `spike_support` already anticipated absent qualitative labels (`or not any(r["qualitative"] for r in exact)`), except line 459 checked `agree >= policy.min_spike_qualitative_agreement` unconditionally instead of `(agree >= policy.min_spike_qualitative_agreement if has_qual else True)` (which `explicit_support` at line 465 already does).
   - Live audit of `423,753` train quantitative binding rows (`3,160` `(study, class, allele, method, endpoint)` panels) confirmed **thousands of unflagged exact ceiling/floor heaps**, e.g.:
     - Explicit-bound-supported extremes: `528` floor + `270` ceiling exact rows sharing an exact value with explicit `<`/`<=`/`>`/`>=` bounds in the same panel.
     - Pure-spike extremes (`>= 5` rows, `>= 5%` of panel, `>= 5x` neighbor spike, `>= 8` distinct values, `0` opposite bounds): `821` floor (`1.0 nM` in `pmid:25017736`, `0.1 nM` in `pmhc:iedb`) + `472` ceiling (`77,830 nM` in `pmid:42048449`, `20,000 nM` in `pmid:22039500`), before even enabling `max_beyond_fraction=0.02`, peptide-length stratification (`study_len`), or study-assay grouping (`pmhc:iedb` `50k`/`70k` ceilings).
4. **GCP Flex-Start `a3-highgpu-1g` Operational Contract:**
   - Currently `0` Presto VMs are running in `lccc-rubinsteyn-vincent-labs` (`Modal` is at its `$4,200` spend cap).
   - `scripts/runplz_presto_v6.py`'s `_fetch`/`_sync` target Modal Volumes unless `--local-data-dir` is supplied. On GCP `a3-highgpu-1g` Flex-Start (`us-central1-c`, `--no-address`, subnet `parakeet-bench-us-central1`, `--scopes=storage-rw`), the proven pattern from `g1_v16_exact_ce8f` uses:
     - Private GCS bucket staging for inputs (`v16` + `expanded_stability_val.parquet` + canonical val parquets) and offline wheels + Ubuntu `libpython3.12-dev` + `g++`/`libgomp1` headers for Triton/Inductor.
     - Atomic GCS checkpoint + trajectory sync (`last.pt`, `val_trajectory.jsonl`, `telemetry.jsonl`) at every 100-step safety save & eval step, with automatic `--auto-resume` on preemption/restart.
     - Strict `--instance-termination-action=DELETE`, `--boot-disk-auto-delete`, and `--max-run-duration` cap (`<= 6h` per 1,000-step Tier-1 arm) so zero stray VMs or disks ever idle.

---

## 2. Implementation Plan

### Part A — Pre-Launch Code Fixes & Verification (Local CPU, `$0` Cloud Spend)

1. **Wire Scale-Invariant Recurring-Threshold Censoring into Hitlist v2 Loader:**
   - `data/measurement_curation.py`: Guard `spike_support`'s qualitative agreement check with `if has_qual else True` (matching `explicit_support` at line 465 and line 461's existing `not any(r["qualitative"] ...)` check) while keeping `min_distinct_values >= 8`, `min_heap_rows >= 5`, `min_heap_fraction >= 0.05`, `min_heap_spike_ratio >= 5.0`, `opposite_bounds == 0`, and requiring `gap >= 1.5` or `len(exact) >= 10` (or explicit same-direction bound) when `has_qual` is False so discrete rounded numbers are never misclassified.
   - `data/hitlist_v2_loader.py`: Add `infer_panel_censoring: bool = True` to `HitlistV2LoadPolicy` and run a fast vectorized/grouped `screen_censoring_v2_pmhc(...)` pre-pass over quantitative affinity rows in `pmhc_assays` (`study_len`, `study`, and study-assay scopes with `CensorScreenPolicy.lab_assay_default()`), upgrading confirmed ceiling spikes `=` → `>=` and floor spikes `=` → `<=` in the Arrow table (never overriding explicit bounds, preserving raw qualifiers in a companion audit receipt `receipt["inferred_censoring"]`).
   - `data/hitlist_v2_cache.py`: Include `infer_panel_censoring` in `compute_hitlist_v2_cache_key` and bump `CACHE_SCHEMA_VERSION` to `"hitlist_v2_ipc_cache_v2"` so stale un-censored caches rebuild cleanly.
   - **Live `v16` Audit Gate:** Run the new pass on `~/.hitlist/releases/v16` and inspect EVERY triggered panel (value, study, method, count, spike ratio, neighbor value) to confirm `0` false positives.
2. **Optional Smooth Non-Binder Cap Jitter (`--pres-kd-nonbinder-cap-jitter`):**
   - Add `pres_kd_nonbinder_cap_jitter: float = 0.0` to `PrestoV8Config` (`models/presto_v8.py`) and `--pres-kd-nonbinder-cap-jitter` to `scripts/runplz_presto_v6.py`.
   - When `> 0` and `self.training`, sample per-candidate cap `tau ~ Uniform(cap - jitter, cap + jitter)` (e.g., `cap=4.80, jitter=0.50` → `[4.30, 5.30] = [20k, 200k] nM`, or `cap=5.0, jitter=0.0` deterministic by default); always fixed `cap` during eval/inference.
3. **Precompute & Vectorize Remaining Hot Paths (`inference_mode(False)`-Safe):**
   - `models/binding_interfaces.py`:
     - Cache `(cos, sin)` tables in `apply_rope_1d()` per `(device, dtype, dh)` up to `max_len=512` (growing cleanly if `l_len > 512`), created under `with torch.inference_mode(False):`.
     - Cache `arange(max_p)` float/long tensors per `(device, dtype)` for `compute_dual_terminus_features()` and `_SlidingRegisterBindingHead` under `with torch.inference_mode(False):`.
   - `models/presto_v8.py`:
     - Align `sb_d.binding` outer pair-slice boundaries cleanly (`forward_shared_bank_decoys`) to multiples of `256` (when not hitting `n_pairs_total`) to minimize late `torch.compile` symbolic-shape guards.
     - Audit whether `fast_peptide_ms_rows` or auxiliary contrast Python loops contribute materially to step time before changing collation; only refactor loops that show measurable CPU overhead.
4. **Unit Tests & Full Repo Gates:**
   - Add tests covering:
     - `v2` recurring-threshold censoring (explicit-bound transfer, pure ceiling/floor spike detection without qualitative labels, coarse discrete-grid rejection, explicit-inequality preservation, cache-key invalidation).
     - `apply_rope_1d()` and `compute_dual_terminus_features()` / `_SlidingRegisterBindingHead` cached-tensor parity AND inference-before-training backward gradient safety (per 2026-12-29 lesson).
     - `pres_kd_nonbinder_cap_jitter` training-only stochasticity & deterministic eval parity.
     - NK `pmid:37558657` I/L-collapsed `0`-overlap invariant across `load_hitlist_v2_release` and `IndirectAssaySampler`.
   - Run `./lint.sh` (`ruff check`, `ruff format --check`, `ty check --error-on-warning`) and targeted + full `./test.sh`.

### Part B — Private GCS Staging & Wave L Attempt 2 GCP Flex-Start Launcher

1. **Dedicated Antigravity Bucket (`gs://presto-wave-l-357760984037-20261229/`, `us-central1`):**
   - Stage rebuilt local `~/.hitlist/releases/v16` (`1,261.5 MB`, containing `training_set_overlap` tags for the `993`-row `0%`-overlap Class II BA slice) + `artifacts/presto-v14-expanded-val/expanded_stability_val.parquet` + canonical validation assets (`allele_catalog.json`, `part_b_proteome_decoy_suite.json.gz`, `affinity-validation.parquet`, `purified-half_life-validation.parquet`, `tcell-val.parquet`, `wave9b_cross_species_val_v2.parquet`, `protected_embargo_peptides.json.gz`) + SHA-256 verified offline wheel/compiler bundle.
2. **Self-Contained Wave L Attempt 2 GCP Flex-Start Launcher (`experiments/2026-12-29_XXXX_antigravity_v9-wave-l-attempt2-gcp/`):**
   - Clean, reproducible `reproduce/{launch.sh, launch.json, stage.py, startup.sh, worker.py, source/}` supporting all 6 Wave L arms (`L0`–`L5`, `1,000` steps × `bs=4096`, `eval_every=500`, 100-step atomic GCS safety snapshots, auto-resume, `--disable-cudnn-sdpa`, `--pres-kd-nonbinder-cap 5.0`, `--separate-nk-head`, `--use-ms-biophys-protocol`, `--instance-termination-action=DELETE`, `--max-run-duration=21600s` = `6h` cap).
   - **Canary-First Option:** Launch `L0` first (or all 6 `L0`–`L5` once `L0` passes Step 25 / confirms `~10–14 s/step` & `0` OOM) so we never waste 6× VM startup overhead if a container/config quirk appears.

### Part C — `pirl-unc/presto#289` (Peptide-Family Validation Panel)

- Implement label-free separation of validation-only vs. sealed/unknown embargo provenance, A–B–C bridge non-transitivity filtering against retained training streams, deduplication against canonical validation, versioned expansion manifest, and observation-weighted + family-balanced bootstrap evaluation — without modifying canonical validation scores or sealed `TEST`.
- Best scheduled right after Wave L Attempt 2 GCP jobs launch (running CPU work in parallel with H100 training) so all 6 Wave L checkpoints are immediately evaluated on the new peptide-family validation panel on closeout.

---

## 3. Acceptance & Promotion Criteria (Wave L Attempt 2)

| Arm | Single Factor vs. `L0` | Pass / Promote Criterion (Step 500 & Step 1,000) |
|---|---|---|
| `L0` | Clean `G1` anchor (`+ --pres-kd-nonbinder-cap 5.0`, `--separate-nk-head`, `MSAssayLayer`, inferred panel censoring, cached IMGT/RoPE) | BA fluor bias collapses `+1.0–1.5 → <±0.35`, HL I bias `-1.4 → <±0.35`, `GILGFVFTL ~15–40 nM`; `NKG2A`/`NKG2C` Spearman `~0.0 → >= +0.40`; `11/11` Causality; Cys `-0.20+`. |
| `L1` | `exact_equilibrium_partition` `G1` (`rank=32` coop, pinned $\beta=\ln 10$, zero class split) | Beats `L0` & `L2` on `0%`-overlap Class II BA (`n=993`) & Full Class I/II BA with zero regression on `PDB-102` and Large-N `1:99`/`1:999` elution. |
| `L2` | `--readout-mode binding_mlp` control | Separates `L2 - L0` (readout nonlinearity) from `L1 - L2` (true per-register partition-function coupling). |
| `L3` | `exact_equilibrium_partition` `G3` (`PairformerMonotoneDP`, `-log_Z / ln(10)`, fixed `(P1, P9)` span) | Final head-to-head vs. `L1`: keep the winner per GPU-dollar, permanently retire the loser. |
| `L4` | `--bag-agg-mode logsumexp` + round-robin MA hard decoys | Closes `-0.81` nat SA-vs-MA calibration gap while matching/beating MA `1:99` & top-`0.1%` PPV + balanced HLA-A/B/C deconvolution. |
| `L5` | Hero synthesis (`L_15M` + Conf `k=3` + `L1` + `L4` + fast ERAP + Source RNA) | Additive gain at `~14–16 s/step`, `0` OOM, `11/11` Causality, `chen_2020_b51` P2-Pro `>= 0.75`, `#1` `0%`-overlap Class II BA, NK `>= +0.40`. |
