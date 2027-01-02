# Lab Digestion Separation, H100 Step Acceleration & Tensor-Native Collation Spec

**Date:** 2026-12-27  
**Branch:** `feat/tensor-collation-and-lab-digestion` (cut from `e1346ffb`)  
**Coordination:** Parallel track alongside Codex Draft PR `#283` (`codex/register-presentation`). All new logic is isolated into modular new files (`models/lab_digestion.py`, `data/tensor_batch.py`, `scripts/modal_profile_v15_step.py`) behind opt-in config/CLI flags defaulting `False`, preserving 100% backward checkpoint compatibility and avoiding broad refactors inside `PrestoV8.forward_batch`'s presentation register pooling or `inference/`.

---

## 1. Motivation & Live Evidence

1. **Wave I throughput bottleneck (`4.12 s/step` on H100 80 GB at `bs=1024`, `39.9 / 79.2 GB` VRAM):**
   - `1,000` steps covers only `~0.12` epochs of Class I elution (`2.42M` rows), `~0.25` epochs of Class II elution (`885k` rows), and `~0.01` epochs of bulk proteomics (`2.05M` rows).
   - Live Wave I logs (`I0`, `I6`) confirmed `torch._dynamo hit config.recompile_limit (32)` on `HeteroscedasticAssayReadout._forward_tensor_core` (`prior_bias_t` `requires_grad` mismatch: `nn.Parameter` vs. constant `0.0`) and `pad_mm`, causing Dynamo to fall back to eager mode mid-run.
   - Inside each GPU step, `PrestoV8.forward_batch` executes thousands of Python object/string/dict loops (`~5,868` `Observation` objects per step), plus `hard_decoy_every_k_steps = 1` and 8 small aux passes every single step.
2. **Bulk proteomics vs. cellular processing contamination (live `v15` `bulk_ms_peptides.parquet` audit, `3,621,907` rows):**
   - `ms_prep_protocol == "enzymatic_digest"` (`2,047,120` detected primary rows: `Bekker-Jensen_2017` `Trypsin/P` `1,770,279`, `Chymotrypsin` `99,980`, `LysC` `90,835`, `GluC` `85,909`, plus `117` whole-cell lysates; plus `1,017` `unknown` `nanaware_2024_lymph_dc`): **in-vitro laboratory protease digests**, NOT endogenous cellular proteasome cleavage. Currently `PrestoV8.forward_batch` sums `cytosolic_processing_logit + ms_flyability_logit`, so scaling bulk proteomics `30×` to reach 1+ epoch would flood the endogenous proteasome trunk with tryptic K/R gradients.
   - `ms_prep_protocol == "mapp"` (`209,132` detected primary rows: `goldberg_2025_mapp` `162,414`, `wolf_levy_2018_mapp_cytokine_timecourse` `20,940`, `wolf_levy_2018_mapp_epoxomicin` `15,484`, `wolf_levy_2018_mapp` `10,294`): **endogenous cellular 20S proteasome IP** (MAPP) — true cellular proteasome + MS flyability observations that were mislabeled as `bulk_observation`.
   - `ms_prep_protocol == "synthetic_library"` (`72,852` detected + `6,111` NOT-detected primary rows: `proteometools_ms1` `71,677 / 6,110` + `stopfer_2021_surequant_isomhc` `1,175 / 1`): **chemically synthesized peptides injected directly into the mass spec** — zero digestion and zero cellular processing. Currently `hitlist_v2_loader.py` drops all `detected=False` rows and stamps positives as `bulk_observation`, leaving `hl_train.streams["ms1_detectability"]` empty on standalone `v15`!

---

## 2. Design

### Part A — Dedicated `LabDigestionHead` & 3-Way `bulk_ms_peptides` Biological Routing

1. **New module [`models/lab_digestion.py`](file:///Users/iskander/code/presto/models/lab_digestion.py) (`~28k` params):**
   - Canonical enzyme vocabulary: `LAB_DIGESTION_ENZYMES = ("unknown", "trypsin", "chymotrypsin", "lysc", "gluc", "aspn", "argc")` with deterministic `canonicalize_lab_digestion_enzyme(raw)`.
   - Scissile-boundary representation strictly isolated from `flank_aa_emb` / `flank_conv` / `proc_proj` / `proc_proj_endo` / `encoder`:
     - N-terminal cut window (`P4..P1 | P1'..P4'`, length `8`) + `n_terminus` indicator (protein N-terminus needs no upstream cleavage).
     - C-terminal cut window (`P4..P1 | P1'..P4'`, length `8`) + `c_terminus` indicator (protein C-terminus needs no downstream cleavage).
     - Internal missed-cleavage summary: small `1D-Conv(16 -> 32, k=3)` mean + max pooled over `peptide[1:-1]` + normalized peptide length features (`(L - 12)/8`, `log(L)`).
     - Enzyme embedding (`nn.Embedding(len(LAB_DIGESTION_ENZYMES), 32)`) modulating the boundary + internal representation via FiLM + MLP → `(lab_digest_mu, lab_digest_logvar)` (with `log_var = 2 * tanh(lv_raw / 2)`).
   - Dual interface: `forward_observations(rows, device=..., dtype=...)` and `forward_tensors(...)` (for zero-Python `CollatedV8Batch`).
2. **Opt-in `PrestoV8` wiring (`PrestoV8Config.separate_lab_digestion: bool = False`, CLI `--separate-lab-digestion`):**
   - When `False`: 100% bit-identical to existing checkpoints and forward/backward math.
   - When `True`:
     - `bulk_observation` and `bulk_quantity:*` (except `ms_assay.prep_protocol == "mapp_proteasome_ip"`): compute `lab_digest_mu + ms_flyability_logit`, `lv = 0.5 * (lab_digest_lv + ms_flyability_lv)`. Zero gradient reaches cellular `cytosolic_processing`, `endolysosomal_processing`, `ctx_encoder`, or `binding_head`.
     - `elution_processing_observation` (and any `bulk_observation` with `prep_protocol == "mapp_proteasome_ip"`): route through `cytosolic_processing_logit(enzyme="proteasome") + ms_flyability_logit` with **exact `0.0` gradient** on `lab_digestion_head` and `binding_head`.
     - `ms_response`: route through `ms_flyability_logit` only with **exact `0.0` gradient** on `lab_digestion_head`, `cytosolic_processing`, `endolysosomal_processing`, and `binding_head`.
     - `compute_v8_enzyme_contrast_loss`: when `model.lab_digestion_head is not None`, run lab protease contrast (`bulk_observation` with non-MAPP lab enzymes) strictly inside `LabDigestionHead`, and cellular protease contrast (`digest_observation`, `proteasome_observation`, `elution_processing_observation`) strictly inside `cytosolic`/`endolysosomal` processing!
     - `predict_panel()` exposes `"lab_digestion"` in `panel["processing"]` and uses `lab_digestion + ms_flyability` for `panel["ms"]["bulk_observation"]` when enabled.
     - `v8_stage_grad_norms` tracks `lab_digestion_head.*` as `grad_lab_digestion`.
3. **3-Way Biological Split in [`data/hitlist_v2_loader.py`](file:///Users/iskander/code/presto/data/hitlist_v2_loader.py):**
   - `ms_prep_protocol == "synthetic_library"` (primary precursors, both `detected=True` and `detected=False`): emit to stream **`ms1_detectability`** with `endpoint="ms_response"`, `value = 1.0 if detected else 0.0`, `is_below_lod=False` (unlocks `72,852` pos + `6,111` neg synthetic MS1 observations on standalone `v15`!).
   - `ms_prep_protocol == "mapp"` (detected primary precursors, `209,132` rows): emit to stream **`mapp_proteasome_ms`** with `endpoint="elution_processing_observation"`, `digestion_enzyme="proteasome"` (balanced by OTF proteome decoys, zero dilution of direct cleavage assays in `antigen_processing_cleavage`!).
   - `ms_prep_protocol` in `("enzymatic_digest", "unknown", "")` (`2,048,137` detected primary rows): emit to stream **`bulk_proteomics_digests`** with `endpoint="bulk_observation"` (balanced by OTF proteome decoys).

### Part B — Live `H100!` Step Profiler, Dynamo Recompile Fix & Full-Epoch Cadence (`Option B`)

1. **Fix `HeteroscedasticAssayReadout` Dynamo Recompile Limit (`models/presto_v8.py`):**
   - Flatten leading dims `(..., d) -> (-1, d)` before compiled kernels and reshape back.
   - Add `prior_bias` **outside** `_compiled_core` (eliminating `nn.Parameter` vs. constant `0.0` `requires_grad` mismatch).
   - Split `_compiled_core_nomod(z_2d, e_out_2d)` and `_compiled_core_mod(z_2d, e_out_2d, e_mod_2d, mb_t)` so `e_mod=None` vs. `Tensor` never triggers `requires_grad` recompiles.
   - Target: **`0` Dynamo recompiles** after Step 2 across the full training loop.
2. **Live `H100!` Profiler (`scripts/modal_profile_v15_step.py`):**
   - Selective Modal image mount (only `presto/` + `scripts/` — never full repo!), loading standalone `v15` (`presto-checkpoints/2026-12-27_hitlist-v15-open-release/`), running warmup + timed steps at `bs=1024`, `bs=2048`, `bs=4096` with per-phase CUDA-synced latency breakdown, VRAM peak, and `torch._dynamo.utils.counters["frames"]["total"]`.
3. **Aux Cadence & Fast Peptide-Only MS Sub-Batching (`training/train_v8.py`, `scripts/runplz_presto_v6.py`):**
   - `--aux-every-k-steps K` (default `1`): executes Phase-1 + Phase-2 small auxiliary contrast passes every `K` steps with `K×` effective weight (same expected gradient per step, `-75%` aux launch overhead at `K=4`).
   - `--fast-peptide-ms-batch-size N` (default `0`): runs a dedicated lightweight MHC-free sub-step (`RT` + `IM` + `bulk_observation` with OTF decoys + `ms_response`, touching ONLY `ms_backbone`, `lab_digestion_head`, `im_phys_head`, `readout`) at `1,024–2,048` rows/step (~15 ms on H100!) so `6.2M+` peptide-only MS rows easily reach `1.0+` full epoch without bloating the MHC binding pass.

### Part C — Tensor-Native Collation (`data/tensor_batch.py` + `PrestoV8.forward_collated`, `Option C`)

1. **New module [`data/tensor_batch.py`](file:///Users/iskander/code/presto/data/tensor_batch.py):**
   - Frozen `CollatedV8Batch` dataclass holding pinned CPU tensors (`.to(device, non_blocking=True)`):
     - Pre-bucketed unique main/aux/MS sequence token tensors (`FixedBucketPadder.AUX_SEQ_BUCKETS`) + flat integer index tables (zero Python string dicts on the GPU thread!).
     - Pre-tokenized processing junction tensors (`junc_tokens`, `junc_pep_lens`, `junc_nt`, `junc_ct`, `junc_row_ids`, `row_is_endo_proc`) and optional `LabDigestionHead` boundary tensors.
     - Pre-indexed `PhysiologicalContextEncoder` tensors (`cell_ids`, `loc_ids`, `expr_vals`, perturbation row/aux/state-feat tensors).
     - LRU-cached pre-aligned IMGT groove slot arrays per unique `(g1, g2, same_chain)` so IMGT alignment runs ONCE per unique allele across the entire run rather than per batch!
     - Pre-deduplicated `(cand_row_ids, cand_pair_ids, cand_mhc4d_ids, cand_is_endog, row_cand_spans)` + pre-indexed MS assay axes/paradigms/charges/continuous features/IM physics features + endpoint dispatch index tensors.
   - `collate_observations_to_v8_batch(...)` runs inside the background `StepPrefetcher` CPU thread (`pin_memory=True` when CUDA is available).
2. **`PrestoV8.forward_collated(batch: CollatedV8Batch, ...)`:**
   - Reuses the exact same neural submodules as `forward_batch` with zero per-row Python object/string/dict loops on the GPU thread.
   - Leaves `forward_batch(list[Observation])` completely untouched for evals, `predict_panel()`, Codex's `panel()`, and all existing tests.
   - Wired into `train_step_v8` and `scripts/runplz_presto_v6.py` behind `--use-tensor-collation` (default `False`).

---

## 3. Verification Gates

1. **Gradient Routing & 3-Way Bulk Split Unit Tests (`tests/test_lab_digestion_and_mapp_routing.py`):**
   - `separate_lab_digestion=False` matches legacy forward/backward bit-for-bit.
   - `separate_lab_digestion=True`:
     - `bulk_observation` (`trypsin`, `chymotrypsin`, `lysc`, `gluc`): strictly positive grad on `lab_digestion_head` and `ms_backbone`; **exact `0.0` grad** on `cytosolic_processing`, `endolysosomal_processing`, `ctx_encoder`, and `binding_head`.
     - MAPP (`elution_processing_observation` / `mapp_proteasome_ip`): strictly positive grad on `cytosolic_processing` and `ms_backbone`; **exact `0.0` grad** on `lab_digestion_head` and `binding_head`.
     - Synthetic `ms_response`: strictly positive grad on `ms_backbone`; **exact `0.0` grad** on `lab_digestion_head`, `cytosolic_processing`, `endolysosomal_processing`, and `binding_head`.
     - `enzyme_contrast_loss` keeps lab enzymes vs. cellular enzymes strictly isolated.
   - Live `~/.hitlist/releases/v15` verification of 3-way split counts (`bulk_proteomics_digests`, `mapp_proteasome_ms`, `ms1_detectability`).
2. **Dynamo Zero-Recompile & Strict Tensor-Collation Parity Gate (`tests/test_tensor_collation_parity.py`):**
   - `HeteroscedasticAssayReadout` compiled graph count `<= 4` across mixed `prior_bias` (`Parameter` vs `0.0`), `e_mod` (`None` vs `Tensor`), and 1D/2D/3D ranks.
   - `max |forward_collated - forward_batch| < 1e-5` on `primary_mu`, `primary_log_var`, `row_pres_mu`, `row_obs_mu`, AND every parameter gradient across all 22 active endpoints (polyallelic bags, exogenous/endogenous delivery, perturbations/cytokines, ERAP kinetics, `LabDigestionHead`, RT/IM, yeast, NK, single-chain & paired TCR).
3. **Live Modal `H100!` Throughput & Parity Benchmark:**
   - Head-to-head timing & Step-1 loss parity comparing Baseline `I0` (`bs=1024`) vs. `Option B` (`bs=2048`, Dynamo fixed, `every_k=4`, `aux_every_k=4`, `separate_lab_digestion`, fast peptide-only MS `1,024`/step) vs. `Option C` (`CollatedV8Batch` at `bs=2048` and `bs=4096`), registered in `experiments/` and `experiments/experiment_log.md` (`test_accessed = False`).
4. **Repository Quality Gates:** `ruff check`, `ruff format --check`, `ty check --extra-search-path /Users/iskander/code --error-on-warning`, and `pytest` 100% green.
