# Spec: Async Shared-Bank 50:1 Negative Engine, Zero-Overhead Hard-Decoy Replay & Hitlist `v16` (`SCHEMA_VERSION = 8`) / `#282` Integration

- **Date:** 2026-12-28
- **Branch:** `feat/tensor-collation-and-lab-digestion` (stacked on `5887fb14`)
- **Related Issues / PRs:** `pirl-unc/presto#282`, `pirl-unc/hitlist#1792`, `#1793`, `#1794`, `#1795`, Codex Draft PR `#283` (`codex/register-presentation`)
- **Design Constraint:** 100% opt-in behind explicit flags defaulting to `False`, 100% backward `strict=True` checkpoint compatibility for all Wave I and earlier checkpoints, zero overlap with Codex PR `#283` (`models/register_presentation.py` / `CompactPercentRankTransform`), and canonical `TEST` + unpublished UNC NUT strictly sealed (`test_accessed = False`).

---

## 1. Motivation & Empirical Context (`pirl-unc/presto#282`)

Across the 6-cell-line multi-vendor immunopeptidomics audit (`#282`), two design axes stood out alongside Presto's unique MS-free biological factorization:

1. **Deep Rotating Negative Pools (`50:1` / `32:1–64:1`) + Negative-Set Switching:**
   - Naive per-positive `50:1` OTF negatives at `bs=2048` (`~980` MS hits/step) materialize `~49,000` independent decoy `Observation` rows (`~88,000` `(peptide, allele)` pairs) → OOM and `5×` slower.
   - Synchronous hard-negative mining (`select_hard_decoys_shared_bank`) still runs an inline GPU forward pass and forces `StepPrefetcher` to stall CPU pre-collation on mining steps.
   - **Solution:** Shared-Bank Deduplicated `50:1` Decoys (100% async on CPU with HLApollo-style rotating disjoint negative sets) + Zero-Extra-Forward-Pass Hard-Decoy Replay (`0 ms` synchronous GPU mining).
2. **Hitlist `v16` (`SCHEMA_VERSION = 8`, `1,261.5 MB`) & Cysteine Chemistry (`#1792`/`#1793`, `#282` Items 3–4):**
   - `v16` fixes the cysteine alkylation dilution (`unalkylated`: `0.89% → 19.51%`, `open_cysteinylation`: `19.80%`, `alkylated`: `19.97%`, `mixed`: `728` samples), adds `ms_reduction_reagent` + `ms_alkylation_timing`, adds unseen-study validation RT (`806,965`) + TIMS IM (`558,387`), reaches `98.01%` proteome flank coverage, and introduces `structural_registers.parquet` (`668` experimental PDB complexes with true held-out `validation`: `70` Class I + `32` Class II = `102` complexes, `0` I/L leakage).

---

## 2. Architecture & Data Contracts

### Part A — Async Shared-Bank `50:1` Negative Engine (`training/shared_bank_negatives.py`)

#### A.1 Rotating Disjoint Negative Sets (HLApollo-style)
- Deterministic `N_sets = 500` disjoint partition of background proteome `(protein_id, start, length)` tuples via fast 64-bit hash of `(protein_id, il_key)` modulo `N_sets` (zero extra RAM — checked on the fly when drawing from the proteome index, or pre-indexed by `(species, length)`).
- Step `t` samples fresh decoys exclusively from disjoint shard `set_idx = (step - 1) % N_sets` (rotating through all 500 disjoint sets without repeating false-negative candidates across adjacent epochs), strictly excluding protected VAL/TEST embargo I/L keys + protected 8-mers + batch-positive I/L keys.

#### A.2 Lock-Free `HardDecoyReplayCache` (Zero-Extra-Forward-Pass Hard Mining)
- Thread-safe ring buffer keyed by `(mhc_class, allele_key)` (single allele `(groove1, groove2, grooves_on_same_chain)`) with LRU eviction (`max_alleles = 4096`, `ring_size = 64` per allele).
- **Write path (end of GPU step, `0 ms` extra forward pass):** After `forward_shared_bank_decoys` produces detached binding+presentation scores `pres_bank[decoy_j, allele_a].detach()`, take `topk` (e.g. top-8) highest-scoring non-positive decoys per unique allele present in the batch, transfer only small integer indices to CPU (`<0.5 ms`), and append `(peptide, source_n, source_c, n_term, c_term, protein_id)` into `HardDecoyReplayCache`.
- **Read path (100% async inside `StepPrefetcher`):** On step `t+1`, CPU worker draws `k_hard` (default `8`) replayed hard decoys per positive's allele bag from `HardDecoyReplayCache` (deduplicated against batch positives and fresh bank, falling back cleanly to fresh rotating bank on step 1) and mixes them with `k_fresh = k_neg - k_hard` (default `42`) fresh rotating proteome bank decoys = **`50:1`** (configurable `32:1`–`64:1`).

#### A.3 Deduplicated GPU Scoring (`PrestoV8.forward_shared_bank_decoys`)
- **Compact `CollatedSharedBankDecoys` dataclass (pinned CPU tensors built asynchronously in `StepPrefetcher`):**
  - Unique decoy peptides across all `(class, species)` banks + replayed hard decoys in this step: typically `~250–450` unique peptides total (vs. `~49,000` naive `50:1`!).
  - Tokenized peptide buckets, flank junction tensors (`n_flank`, `c_flank`, `n_term`, `c_term`), MS biophysical `phi_25` features, and optional `source_expression` log1p TPM aligned to each positive's `expression_profile_id`.
  - Sparse unique `(unique_decoy_idx, unique_allele_idx)` binding table covering every `(decoy, allele)` needed by all monoallelic & polyallelic elution positives in the batch: at `bs=2048` (`~35–80` unique alleles × `50`–`64` decoys = `~3,500–6,500` unique pairs — **2.5×–4× FEWER** than today's `10:1` independent decoys!).
  - Gather index maps `[N_pos, K_neg]` mapping each elution positive `i` and negative slot `j ∈ [0, K_neg)` to:
    - its allele-bag pairs `(decoy_j, allele_a)` for exact `logmeanexp_{a in bag_i}` over `Pres(decoy_j, a, ctx_i)`,
    - its `ms_det(decoy_j, ms_assay_i)` additive bias, and
    - a boolean `valid_mask[i, j]` masking any accidental I/L positive collision for that sample/allele bag.
- **Exact Loss & Gradient Flow (`training/train_v8.py`):**
  - Exact **`(K_neg + 1)`-way in-bag ListNet / InfoNCE** over `[pos_logit[i], neg_logits[i, 0..K_neg-1]]` (51-way softmax at `50:1`!).
  - Exact **weighted / focal BCE** over `neg_logits` normalized so total positive/negative BCE balance is controlled cleanly without gradient explosion (`--shared-bank-bce-neg-scale` or exact `1:K` calibrated prevalence).
  - Private `k_same_protein = 2` decoys remain supported per positive for fine-grained within-protein cleavage/flank contrast.
  - Full exact gradients flow through `shared_encoder`, `binding_head`, `processing_head`, `presentation_head`, `ms_encoder`, and `ms_assay_layer` — zero `.detach()` on loss paths!

---

### Part B — Hitlist `v16` (`SCHEMA_VERSION = 8`) & `#282` Items 3–4

#### B.1 MS Assay Chemistry Axes (`models/ms_assay.py`, `data/arrow_pool.py`, `data/hitlist_v2_loader.py`, `data/biological_context.py`, `models/presto_v8.py`)
- Update `MS_ASSAY_VOCAB`:
  - `alkylation_state`: `("unalkylated", "alkylated", "open_cysteinylation", "mixed", "unknown")` — stop collapsing `"mixed"` → `"unknown"` in `data/arrow_pool.py`!
  - `reduction_reagent`: `("none", "tcep", "dtt", "unknown")` (mapped from `ms_reduction_reagent`).
  - `alkylation_timing`: `("none", "lysis_only", "post_elution", "unknown")` (mapped from `ms_alkylation_timing`).
- Add `"ms_reduction_reagent"` and `"ms_alkylation_timing"` to `_SAMPLE_JOIN_COLS` (`data/hitlist_v2_loader.py`), `extract_ms_assay_from_row` (`data/biological_context.py`), and `ArrowObservationPool` (`data/arrow_pool.py`).
- Add zero-initialized backward-compatible `_load_from_state_dict` fill in BOTH `MSAssayLayer` (`models/ms_assay.py`) and `OutputTypeEmbedder` (`models/presto_v8.py`) so every existing Wave I / earlier checkpoint loads with `strict=True` and `0.0` numerical shift!

#### B.2 True Held-Out Crystal Register Validation (`structural_registers.parquet`, `hitlist#1795`)
- Add `load_hitlist_v2_structural_registers(release_dir, splits=("validation",), allow_test_split=False)` in `data/hitlist_v2_loader.py` supporting `SCHEMA_VERSION >= 8` (`668` complexes: Class I `315 train / 70 val / 71 test`; Class II `148 train / 32 val / 32 test`, `0` I/L overlap; `102` combined held-out validation complexes).
- Wire into validation evaluation (`training/train_v8.py` / `scripts/runplz_presto_v6.py`) reporting Class I anchor/bulge accuracy (`n=70`), Class II non-tethered core-register accuracy (`n=27` / all `n=32`), and combined `n=102` register accuracy — clearly separated from `pdb151_train_fit_diagnostic`!

#### B.3 Cysteine De-Biasing Validation Gate (`#282` Item 4)
- Add `evaluate_v8_cysteine_debiasing_gate(model, val_ba_binders, ...)` evaluating held-out in-vitro binding-affinity binders (`Kd/IC50 <= 500 nM`):
  1. **Architectural invariance:** `max |Pres(unalkylated) - Pres(alkylated)| == 0.0` (exact).
  2. **Biological Cysteine neutrality (`Pres`, MS-free):** top-rank enrichment ratio of Cysteine-containing binders vs. non-Cysteine binders (target `~0.85x–1.0x`, vs. MS-trained external predictors at `0.12x–0.30x`).
  3. **Learned protocol sensitivity (`MS_Obs`):** predicted Cys-vs-non-Cys shift across `unalkylated`, `alkylated + lysis_only`, `alkylated + post_elution + tcep`, `open_cysteinylation`, and `mixed`.

#### B.4 Sync Hitlist `v16` to Modal Volume
- Upload `~/.hitlist/releases/v16` (`13` files incl. `structural_registers.parquet`, `1,261.5 MB`) + verified embargo sidecar (`test_accessed = False`) to `presto-checkpoints/2026-12-28_hitlist-v16-open-release/` with exact byte-parity check.

---

## 3. Verification & Benchmarking Plan

1. **Exact Numerical Parity Unit Tests (`tests/test_shared_bank_50x_negatives.py`):**
   - `forward_shared_bank_decoys` logits vs. independent `forward_batch` on identical monoallelic + polyallelic `(decoy, bag, ctx, ms_assay)` inputs: `max_abs_err < 1e-5`.
   - Rotating disjoint sets: `N_sets` buckets produce `0` peptide overlap between consecutive sets.
   - `HardDecoyReplayCache`: zero-extra-forward-pass top-K update populates cache, excludes known positives, and feeds next-step async CPU batch deterministically.
   - Backward gradient test: finite, strictly positive gradients on `binding_head`, `processing_head`, `presentation_head`, `ms_backbone`, and `ms_assay_layer`.
2. **Hitlist `v16` & `#282` Chemistry / Register / Cysteine Gate Tests (`tests/test_v16_chemistry_registers_and_cys_gate.py`):**
   - `MSAssayLayer` + `OutputTypeEmbedder` `strict=True` backward checkpoint loading from legacy 10-axis state dict (`0.0` numerical diff).
   - Live `~/.hitlist/releases/v16` load (`verify_integrity=True`, `test_accessed=False`): verifies `"mixed"`, `ms_reduction_reagent`, `ms_alkylation_timing`, `806k` val RT + `558k` val TIMS IM, and `structural_registers.parquet` (`70` Class I + `32` Class II val, `0` I/L overlap with train).
   - Cysteine De-Biasing Gate test verifying `Pres` exact protocol invariance (`0.0` diff) + protocol-conditioned `MS_Obs` separation.
3. **Live Modal `H100!` Profiling (`scripts/modal_profile_v15_step.py`):**
   - Add `optD_shared_bank_50x_bs2048` and `optD_shared_bank_50x_bs4096` (`50:1` negatives, `0 ms` HNM, `100%` async CPU collation) alongside the current `10:1` conditions and verify `H100!` `s/step`, VRAM, Dynamo recompiles (`0`), and 1-epoch cost!
4. **Lint, Types & Regression Gates:** `ruff format --check`, `ruff check`, `ty check --extra-search-path /Users/iskander/code --error-on-warning`, and full pytest regression (`-n 2`).
5. **Single-Factor Tier-1 GPU Follow-Up (Strict Isolation, AFTER engineering verification):**
   - Screen (a) `50:1` Shared-Bank Async + Zero-Overhead HNM vs. `10:1` baseline, (b) training duration (`3k–5k` steps), (c) `25–35M` shared trunk scaling, and (d) Conformer depthwise conv (`k=3`, `k=5`) as **independent single-factor arms** on `v16`!
