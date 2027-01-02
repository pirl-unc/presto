# 2026-12-31 Streamline Checkpoint Resume, OOM Controller, Wave G2 Resume & De-Version Refactor

- [x] **Part 1.1 — Bulletproof Name-Keyed Optimizer & EMA Resume (`training/runner_checkpoints.py`, `training/v8_helpers.py`):** Persisted `optimizer_param_names` on save; restored `EMA` (`EMA.load_state`) and `CompositeMuonAdamW`/`AdamW` (`_restore_optimizer_state_by_name`) by canonical parameter name via native remapped `load_state_dict`, preserving 100% of existing EMA shadow weights & Adam/Muon moments across additive vocab upgrades (like resuming `step-00800.tar` onto `5b0ff71c`).
- [x] **Part 1.2 — Streamline `AdaptiveMicrobatchController` & `backoff_for_oom` (`training/v8_helpers.py`, `models/execution_policy.py`, `scripts/runplz_presto_v6.py`):** Preserved Phase-A shared-bank fusion at `backoff=1` (disable only at `level >= 2`); reset `oom_backoff_level = 0` when Stage 3 splits `micro_cap`; allowed `on_step_ok` to recover `oom_backoff_level` under low VRAM; single-sourced `eff_backoff = micro_ctrl.oom_backoff_level` in runner retry loop.
- [x] **Part 1.3 — Regression Tests, `./lint.sh`, `./test.sh` & Wave G2 Resume + Immediate Step-800 Eval:** Added `tests/test_checkpoint_resume_and_oom_controller.py`, verified `./lint.sh` + full `./test.sh -q` (`469 passed`), committed `cceccb52`, updated Wave G2 `worker.py` to run mid-epoch 14-panel + Codex-676 eval on resumed snapshots, and relaunched all 4 Flex-Start H100 VMs (`G0`/`G1`/`G3` from Step `800`, `G2` from Step `700`). All 4 mid-epoch 14-panel evals uploaded cleanly to GCS (`G3 @ Step 800`: **96.36% Mean-12 / 97.96% Med-12**, **123.1% SA-II**; `G2 @ Step 700`: **66.7% MA-II**, **120.5% Codex-676**).
- [x] **Part 2.1 — Add Explicit `model_version="9.0"` & De-Version Codebase Cleanly:** Added `PRESTO_MODEL_VERSION = "9.0"` to `PrestoConfig` (`models/config.py`) and `CHECKPOINT_SCHEMA_VERSION = 2` + `model_version` to `training/checkpoints.py` (with legacy continuation-fingerprint tolerance); promoted canonical version-free modules (`models/{presto,config,binding,context,panel,priors,ensemble}.py`, `training/{step,losses,contrasts,optimizer,helpers,checkpoints,eval_suites,release_gates}.py`, `inference/predictor.py`, `scripts/train_presto.py`) with single-module-identity backward-compat shims for old `_v6`/`_v8`/`v9_unified` paths and `"runplz>=5.0.0"` (#222) + CLI `#300` compatibility verified.
- [x] **Part 2.2 — Full Verification (`./lint.sh` + `./test.sh` + Wave G2 Step-800/700 `% SoTA` Table):** Verified `./lint.sh` clean across all `838` files (`0` errors/warnings) and full `./test.sh -q` **`473 passed, 0 failed`** in `83.79s`; collected Wave G2 mid-epoch `% SoTA` results from GCS.

**Review (2026-12-31 Streamline Resume, OOM Controller, Wave G2 Resume & De-Version Refactor):**
- **Part 1 (`cceccb52`):** Name-keyed `EMA.load_state()` and native remapped `CompositeMuonAdamW`/`AdamW` restore across additive MS/assay vocab expansions; `AdaptiveMicrobatchController` resets `oom_backoff_level=0` on microbatch split, preserves Phase-A shared-bank fusion at `backoff=1`, and recovers `oom_backoff_level` under low VRAM; all 4 Wave G2 H100 VMs resumed and uploaded mid-epoch 14-panel + Codex-676 evals.
- **Part 2:** Clean version-free canonical modules (`Presto`, `PrestoConfig(model_version="9.0")`, `PrestoEnsemble`, `PrestoPredictor`, `train_step`, `save_checkpoint`/`restore_checkpoint`, `evaluate_suites`, `run_mechanistic_audit`, `scripts/train_presto.py` with `runplz>=5.0.0`) + zero-duplication single-module-identity compat shims; `./lint.sh` (`838` files clean) and `./test.sh -q` (`473 passed, 0 failed`).

---

# 2026-12-31 MS/DIA Modality Vocab Parity, Fail-Loud Drift Audit, Per-Pair DIA-vs-DDA Context & Step-800 Eval Fix

- [x] **Step 1 — File Upstream DIA Schema Enhancement Issue on `pirl-unc/hitlist`:** Filed [`pirl-unc/hitlist#1881`](https://github.com/pirl-unc/hitlist/issues/1881) requesting frozen `MS_*_VALUES` enums + `ms_acquisition_paradigm`, separated `ms_quant_ion_source` & `ms_dia_window_width_th`/tier axes, and paired `dia_pasef` vs `dda_pasef` + `direct_dia` vs `spectral_library` contrasts.
- [x] **Step 2 — Promote DIA Physics Axes & Fix Silent Drops in `models/ms_assay.py`, `data/arrow_pool.py`, `data/ms_intensity_pairs.py`, `data/hitlist_v2_loader.py`:** Promoted `"narrow_window_dia"`, `"orbitrap_astral"`, `"zenotof"`, `"excid"` into `MS_ASSAY_VOCAB` (zero-filled for `strict=True` legacy checkpoint compat); unified `MS_ASSAY_VALUE_ALIASES` across `models/ms_assay.py` and `data/arrow_pool.py` covering every Hitlist `v20`/`v21` token; routed all DIA schemes & `direct_dia` to coarse `"dia"` paradigm; added fail-loud vectorized `audit_unmapped_hitlist_ms_assay_tokens` in `load_hitlist_v2_release` (`normalization_receipt["unmapped_ms_assay_tokens"]` + warning).
- [x] **Step 3 — Wire Per-Pair `(ms_assay_a, ms_assay_b)` Conditioning into `dia_vs_dda` Contrasts:** Joined all 12 Arm-B `ms_*` columns onto `contrasts_table` (`_CONTRAST_ARM_B_JOIN_COLS`, bumped `CACHE_SCHEMA_VERSION` to `hitlist_v2_ipc_cache_v6`), added `include_ms_assay: bool = False` to `extract_dia_vs_dda_pairs_from_contrasts`, extended `compute_v8_dia_dda_contrast_loss` with per-modality batched scoring + independent within-modality centering, and wired into `training/v8_step.py` + `scripts/runplz_presto_v6.py` (train & val).
- [x] **Step 4 — Fix Step-800 `runner_eval.py` `inference_mode` + `autocast` Crash:** Wrapped `evaluate_v6_suites` (`training/runner_eval.py`) and the `runplz_presto_v6.py` eval block in `torch.no_grad()` + `cache_enabled=False` on BF16 eval `autocast`, replacing `@torch.inference_mode()` on `_score_batches` with `@torch.no_grad()` so nested `isolated_assay_eval` `inference_mode` calls can never poison an outer autocast weight cache.
- [x] **Step 5 — Add Regression Tests & Run `./lint.sh`, `./test.sh`, and Live `v21` Zero-Unmapped Audit:** Added `tests/test_ms_dia_vocab_and_contrasts.py` (`6/6` passed), verified `./lint.sh` clean (`820` files, `0` errors/warnings), full `./test.sh -q` **`466 passed, 0 failed`**, and live Hitlist `v21` non-test audit (`40,297` samples, `0` unmapped tokens, `test_accessed=False`, distinct Astral directDIA/library nDIA vs Orbitrap DDA `4,713` train pairs + Orbitrap/ZenoTOF `13,342` val pairs).

**Review (2026-12-31 MS/DIA Modality Parity + Step-800 Eval Fix):**
- **Upstream Hitlist:** Filed [`pirl-unc/hitlist#1881`](https://github.com/pirl-unc/hitlist/issues/1881).
- **Presto Verification:** `./lint.sh` (`ruff check`, `ruff format --check`, `ty check --error-on-warning`) clean across all `820` files; full `./test.sh -q` **`466 passed, 0 failed`** in `100.21s` (`6/6` new tests in `tests/test_ms_dia_vocab_and_contrasts.py`); live Hitlist `v21` non-test check (`test_accessed=False`) verified `0` unmapped MS tokens across `40,297` samples and clean separation of Astral nDIA (`narrow_window_dia`/`orbitrap_astral`/`library_free_dia` + `spectral_library_dia`), Orbitrap DIA, and ZenoTOF DIA paired contrasts.

---

# 2026-12-31 Wave G Pre-Relaunch P0/P1 Code Audit Fixes & Clean Full-Epoch Hitlist v20 Relaunch

Spec: [2026-12-31_wave-g-p0-p1-fixes-and-relaunch.md](../experiments/agents/antigravity/plans/2026-12-31_wave-g-p0-p1-fixes-and-relaunch.md)

- [x] **Step 1 — Delete Running Wave G H100 VMs (`presto-wg-g0..g3-20261231`):** Cleanly deleted all 4 running Flex-Start H100 VMs (~45 min spent, saving ~40 H100-hours).
- [x] **Step 2 — Adversarial Code Verification & Upfront Spec:** Verified every line of all 10 P0/P1 bugs + 4 P2/P3 fixes against live Hitlist `v20` and `PrestoV8` parameter/compile audits; authored upfront spec.
- [x] **Step 3 — Fix P0 Model, Loss & Data Bugs (#1–#8):** Fix `aux_every_k_steps=2` VDJdb BCE leak / `0.5×` APC / FAMO absent drift / `allele_swap_pool`; fix `D_D2` + `tcr_pep_attn` train/eval parity & T-cell pair scoping; fix `M2b_bag` copy-number conservation + decoy locus detach + unattenuated KO shift + diploid hard-neg scaling + register calibration; fix Østerbye microarray `log10(1+x)` transform + FAMO cap; remove `state_mod` Class II KO constant collapse (`F.layer_norm` gene-grounded) + fix causality checks; fix `D_B3` `ms_physics_direct_weight` + `ms_adapter.` routing + DIA-DDA stem detach; exclude PDB priors & 11 zero-init 2D gates from Muon.
- [x] **Step 4 — Fix P1 Throughput, Compile, Crash & Resume Bugs (#9–#10):** Fix OOM peak-VRAM reset inside retry loop + 3-stage OOM ladder (`sb_skip_ckpt → oom_backoff_level → micro_cap`) + wire `BindingComputePolicy` into `q0_sliding_head`/`pfr_rim_attn` + H100 M+Conformer `mb=1` knot; isolate 8 compiled `nn.Sequential` Frame-1 code objects + raise Dynamo limits to `128` + run in-loop eval under BF16 autocast + add fused `FastRMSNorm`; fix Phase-B thermal OOB guard, volatile `continuation_fingerprint` keys, thread-safe `charge_dropout_p`, `nonms_cap_idxs` I/L holdout, and `v8_stage_grad_norms`.
- [x] **Step 5 — Add Regression Tests & Run `./lint.sh` + `./test.sh`:** Added `tests/test_wave_g_p0_p1_fixes.py` (`9/9` passed), verified `./lint.sh` (`819` files, `0` warnings/errors), and full `./test.sh -q` (`460 passed, 0 failed` in `95.03s`).
- [x] **Step 6 — Commit & Relaunch Clean Wave G2 (`G0`–`G3`, 2,400 Steps, Hitlist v20, GCP H100s):** Committed verified fixes at `5552eeee`, closed out aborted `0800` README, registered fresh `experiments/2026-12-31_1015_antigravity_v9-wave-g2-v20-full-epoch-gcp/` (`gs://pirl-presto/runs/2026-12-31_1015_antigravity_v9-wave-g2-v20-full-epoch-gcp`, `package_sha=e02b7981a491...`), and provisioned all 4 Flex-Start H100 VMs (`presto-wg2-g{0..3}-20261231` in `us-central1-a`).

**Review (2026-12-31 Wave G Pre-Relaunch P0/P1 Audit Fixes):**
- **Verified Fixes (`5552eeee`):** Fixed all 10 P0/P1 bugs + 4 P2/P3 fixes (`aux_every_k=2` VDJdb BCE skip + `apc_contrast` scaling + FAMO present-only re-centering + `allele_swap_pool` observation; `D_D2` + `tcr_pep_attn` full train/eval parity & T-cell pair scoping; copy-number-conserving `bag_locus_logsumexp` + unattenuated KO shift + detached decoy locus prior + diploid `bag_k_hard` scaling + aligned `reg_cand_log_kd`; Østerbye microarray `log10(1+x)` compression + `0.08` FAMO cap; gene-grounded `F.layer_norm` `PhysiologicalContextEncoder` with detached `pv_t` + one-sided flank & `n=30` T-cell scorecard; `D_B3` `ms_physics_direct_weight` + `ms_adapter.` routing + DIA-DDA detach; deterministic name-based Muon exclusions for PDB priors & 11 zero-init 2D gates; OOM retry peak reset + opt-in 3-stage OOM ladder + live `BindingComputePolicy` threading + H100 M+Conformer `mb=1` knot; 8-way isolated `nn.Sequential` Dynamo compile + `recompile_limit=128` + BF16 eval autocast + fused `FastRMSNorm`; Phase-B thermal OOB guard, volatile `continuation_fingerprint` stripping, thread-safe `charge_dropout_p`, `nonms_cap_idxs` I/L holdout, and `v8_stage_grad_norms`).
- **Verification:** `./lint.sh` clean across all `819` files (`0` errors/warnings); full `./test.sh -q` **`460 passed, 0 failed`** in `95.03s` (including `9/9` new regression tests in `tests/test_wave_g_p0_p1_fixes.py`).

---

# 2026-12-30 Phase 4 — v19-Only Data Layer, `train_v8` Split, Negative Consolidation & Wave M/D/F Winner Freeze

Spec: [2026-12-30_phase4-v19-only-split-and-winner-freeze.md](../experiments/agents/antigravity/plans/2026-12-30_phase4-v19-only-split-and-winner-freeze.md)

- [x] **Phase 4.1 (`b5c04bd4`) — Split `training/train_v8.py` (5,390 → 91 LOC facade) into `v8_losses`, `v8_contrasts`, `v8_optimizer`, `v8_step` + Centralize `training/metrics.py` (`./lint.sh` 820 files clean, 48/48 tests).**
- [x] **Phase 4.2 (`2d90e10c`) — Consolidate `causal_negatives`, `synthetic_negatives`, `binding_negatives`, `biological_prior_negatives` into `training/batch_negatives.py` & Trim Unreachable KO Counterfactuals + Dead Perturbation Helpers (`./lint.sh` 817 files clean, 29/29 tests).**
- [x] **Phase 4.3 — Retire Legacy v12/v14 Parquet Shard Paths (`modular_sources.py`, `measurement_curation.py`, `corpus_loader.py`, `source_expression_enrichment.py`, `runner_checkpoints.py`, `runplz_presto_v6.py`; `-5,900+ net LOC`, `./lint.sh` 816 files clean, `86/86` tests).**
- [ ] **Phase 4.4 — Close Out Wave F (`v19`, `8` Arms, GCP H100s), Freeze Proven Wave M/D/F Winners, Drop Losing Branches & Slim/Rename `runplz_presto_v6.py` → `scripts/train_presto.py`.**
- [ ] **Phase 4.5 — Full Verification (`./lint.sh` + full `./test.sh` + Review Summary).**

---

# 2026-12-30 Presto Phase-1 Unification & Phase-2 Legacy Pruning

Spec: [2026-12-30_phase1-phase2-architecture-unification-and-pruning.md](../experiments/agents/antigravity/plans/2026-12-30_phase1-phase2-architecture-unification-and-pruning.md)

- [x] **Phase 1.1 — Parity Harness (`tests/test_v8_stage13_unification_and_collation.py`):** Locked exact numerical, gradient, and `strict=True` `state_dict` parity across `forward_batch`, `forward_shared_bank_decoys`, `forward_peptide_ms_batch`, `predict_panel`, `surface_only=True`, and auto-collated vs pre-collated calls (`9/9` passing).
- [x] **Phase 1.2 — Centralize Stage 1→3 & MS Physics inside `PrestoV8`:** Extracted single-source-of-truth `_calibrate_register_kds`, `_build_mhc_ectodomain_state`, `_score_stage3_candidates`, `_aggregate_stage3_bags`, and `_score_ms_flyability` shared by positives, shared-bank decoys, panel eval, and fast peptide MS (`-535 net LOC` eliminated in Stage 1→4).
- [x] **Phase 1.3 — Auto-Collate at Entry & Eliminate All 22 `collated is not None / else` Branches:** Routed `forward_batch` and `forward_peptide_ms_batch` cleanly through `collate_observations_to_v8_batch` when `collated is None`, deleting all 22 redundant non-collated branches (`grep` confirms strictly 2 entry guards).
- [x] **Phase 1.4 — Split `models/presto_v8.py` (14,173 → 6,566 LOC) into Stage Modules:** Extracted `models/v8_config.py` (666), `models/v8_binding.py` (3,356), `models/v8_context.py` (1,913), `models/v8_priors.py` (625), and `models/v8_panel.py` (801) with 100% re-exports and `strict=True` `state_dict` compatibility.
- [x] **Phase 1.5 — Split `scripts/runplz_presto_v6.py` (8,770 → 6,204 LOC) into Runner Modules:** Extracted `training/runner_allocation.py` (1,150), `training/runner_eval.py` (1,157), and `training/runner_checkpoints.py` (340), preserving exact `run_presto_v6` signature and re-exports.
- [x] **Phase 1.6 — Verify Phase 1 (`./lint.sh` + `173 passed, 0 failed` across 14 core suites) & Commit.**
- [x] **Phase 2.1 — Retire 11 Dead `VALID_Q0_ARCHS` Binding Heads (`f7c960eb`):** Narrowed `VALID_Q0_ARCHS` to `("sliding_softpocket", "sliding_softpocket_fixed")`, removed `PairformerMonotoneDP`, `PairformerSinkhorn`, `BidirectionalInducedFit`, `PairContact`, `PolyGrid`, `JointTransformer`, and `_GrooveParameterizedCoreAttention` (`-3,977 net LOC`).
- [x] **Phase 2.2 — Delete Fossilized Pre-V8/V6 Stack & Centralize Helpers (`de108701`):** Extracted active helpers into `models/v8_config.py` + `training/v8_helpers.py`, trimmed `training/holdout_eval.py` (`1,291 → 277` LOC), updated package entrypoints + `cli/main.py`, fixed a latent `z_tcr_pep_surf` parity bug when `compute_receptors=False` on T-cell batches, and deleted 104 dead pre-V8/V6 models, trainers, inference facades, scripts, and legacy tests (`-59,943 net LOC`).
- [x] **Phase 2.3 — Extract `training/wave_base_args.py` & Prune 23 Obsolete Historical Scripts (`102ab6db`):** Centralized `WAVE_L_BASE_ARGS` + `_apply_overrides` into `training/wave_base_args.py`, updated active GCP launchers, and deleted 23 one-off historical `launch_wave_*`, `closeout_wave_*`, `modal_*`, and `plot_*` scripts (`-19,229 net LOC`).
- [x] **Phase 2.4 — Collapse 12 Dead `PrestoV8Config` Flags & Centralize Checkpoint Loading on `PrestoV8Config.from_dict()` (`a744c5ae`):** Removed 12 strictly zero-reference config fields (`97 → 85`; keeping all active Wave M2/D knobs until Wave D closes out), routed all 5 checkpoint loaders (`models/presto_v8_ensemble.py`, `inference/v9_unified.py`, `scripts/eval_register_accuracy.py`, `scripts/eval_v16_disjoint_checkpoints.py`, `scripts/run_v9_error_forensics.py`) through `PrestoV8Config.from_dict()`, added legacy-key `strict=True` roundtrip test, and verified `./lint.sh` (`964` files, `0` warnings) + full `./test.sh` (**`766 passed, 0 failed`**).
- [x] **Phase 2.5 — Pass #2 Deep Audit, Full Output→Input Gradient-Flow Verification & Hitlist `v19` (`schema=12`) Support (`3e4aa9d1`):** Deleted 6 more zero-reference dead modules (`-2,159` LOC → **`-85,001` cumulative net LOC, `122` dead files removed**), fixed `tcr_pep_proj` exact-zero init (`std=0.05`) so `P4` gets immediate Step-1 gradients, added full 2-step `train_step_v8` gradient-flow & causal-isolation audit covering all 27 active frontrunner modules (`tests/test_gradient_flow_all_outputs_to_inputs.py`), and implemented Hitlist `v18`/`v19` (`schema=11/12`) ingestion (`eligibility_status` filter blocking 651k non-admitted rows & admitting `+340k` Astral/FAIMS-DIA/diaPASEF rows, `564` native reviewed `interval`/`ordinal` affinity bounds with `[0, hi]` log-scale safety & `conflict` quarantine, and `+382,784` Østerbye Class II microarray spots routed to pure Stage-1 `pmhc_quantity:peptide_microarray`). Verified `./lint.sh` (`959` files, `0` warnings) + full `./test.sh` (**`768 passed, 0 failed`**) + live `v19` validation & non-MS train loads (`test_accessed = False`).
- [ ] **Phase 2.6 — Wave F (`F0`–`F7`, `8` Unified-Harness Frontrunner & Synthesis Arms × `1,000` Steps on Hitlist `v19`, GCP Flex-Start `H100`s):** Staged `v19` (`1.71 GiB`, `sha256=c15575cd...`) to `gs://pirl-presto/shared/inputs/2026-12-30_v19-schema12/inputs.tar` and launched `F0` (`M1a` anchor, no `M0b`), `F1` (`+M3b`), `F2` (`+M2b_bag`), `F3` (`+M3b+M2b_bag`), `F4` (`F3+thermal_anchor`), `F5` (`F3+D_C2b`), `F6` (`F3+D_B3`), and `F7` (`Grand 11/11-Causality Synthesis: F3+D_B3+D_C2b+D_D2+thermal_anchor`) under `experiments/2026-12-30_1800_antigravity_v9-wave-f-v19-frontrunners-gcp/` with remote H100 14-panel + Codex 676 auto-eval. All `8/8` past Step-1 warmup cleanly (`F6/F7` 0 OOMs at 60–67 GB VRAM).

# 2026-12-30 Pass #3 Exhaustive File-by-File Pruning, Consolidation & Bugfix Sweep

Spec: [2026-12-30_pass3-exhaustive-audit-pruning-and-unification.md](../experiments/agents/antigravity/plans/2026-12-30_pass3-exhaustive-audit-pruning-and-unification.md)

- [x] **Pass 3.0 — Exhaustive 288-File Audit Across All Directories:** Read every tracked non-experiment `.py` file (`188,070` LOC) across `models/`, `inference/`, `cli/`, `data/`, `training/`, `evaluation/`, `scripts/`, `legacy/`, `tests/`, and root configs; identified `~86–88k` additional removable LOC + 6 real bugs.
- [x] **Pass 3.1 (Stage 1, `15ec86b4`, `-55,088` net LOC) — Delete `legacy/` (`75` files, `45.1k` LOC), `evaluation/` (`7` files), `7` Obsolete/Broken Scripts, Orphaned Configs/Assets & `10` Strictly Dead Tests + Fix `pyproject.toml`/`ruff.toml`/`check_wheel.py` (added missing `imgt_groove_3d_template.json` CI gate).**
- [x] **Pass 3.2 (Stage 2, `9f22e22a`, `-3,400` net LOC) — Clean `models/` & `cli/`, Delete `7` Dead/Merged Files & `1,102` LOC Dead `imgt_groove.py` Modules, Merge `register_layout.py` & `cli/train.py`, Fix `PrestoV8Ensemble` Checkpoint `KeyError` Bug & Unify All 4 Strict V8 Checkpoint Loaders.**
- [x] **Pass 3.3 (Stage 3, `34599f0c`, `-18,820` net LOC) — Extract `data/embargo.py`, Delete `31` Dead Pre-v2 Builders/Wrappers & Builder Tests, Merge `5` Micro-Modules into `modular.py` & `biological_context.py`, Fix Double T-Cell Context Call Bug & Trim Legacy `hitlist_v2_loader.py` Paths.**
- [x] **Pass 3.4 (Stage 4, `188bb0a9`, `-3,172` net LOC) — Delete `5` Dead `training/`/`data/` Files (`allele_diff`, `processing_pairs`, `affinity_matching`, `apc_contrasts` + test), Trim Dead Audit/Length/Scoreboard Functions, Deduplicate Shared-Bank Elution & Binding-Contrast Losses in `train_v8.py`, Fix `runner_allocation.py` Indirect-Batch Telemetry Bug & Replace `runplz_presto_v6.py` Manual `extra_id_cfg` Cascade with Auto Signature-Diff Hashing.**
- [x] **Pass 3.5 — Final Verification (`./lint.sh` 815 files 0 warnings/errors, full `./test.sh` `488 passed, 0 failed` in `2m37s`, Wave F Dry-Run PASSED, `strict=True` Checkpoint Parity) & Wave D 12-Arm Closeout.**

**Review (Pass #3 Exhaustive 288-File Audit, Pruning & Bugfix Sweep):**
- **Pass #3 shrinkage (`6291a1ed..HEAD`):** **`-80,480 net LOC`** (`151` dead files deleted); **cumulative Phase 1 + Phase 2 + Pass #3 (`b66bc0ac~1..HEAD`):** **`-162,228 net LOC`** (`72` tracked production `.py` files / `72,938` LOC remaining, `0` dead/unreachable production files).
- **Six real bugs found & fixed:** `PrestoV8Ensemble` `load_v8_checkpoint_strict()` checkpoint `KeyError` (+ 3-format loader unification across all 4 entrypoints), missing `imgt_groove_3d_template.json` wheel CI check in `scripts/check_wheel.py`, double T-cell context curation call in `runplz_presto_v6.py` & `run_v9_error_forensics.py`, stale indirect-batch attribute names in `runner_allocation.py:summarize_batch_input_output_coverage`, ~25 omitted hyperparameters in `runplz_presto_v6.py` `extra_id_cfg` (replaced with automatic signature-diff hashing `build_run_id_extra_config`), and legacy string `measurement_lineage` guard in `data/modular_sources.py`.
- **Verification:** `./lint.sh` (`ruff check`, `ruff format --check`, `ty check --error-on-warning`) clean across all `815` files; full `./test.sh -q` **`488 passed, 0 failed`** (`2m37s`); Wave F `v19` launcher dry-run preflight PASSED.

**Review (Phase 1 + Phase 2 Architecture Unification & Pruning):**
- **Cumulative shrinkage (`b66bc0ac~1..HEAD`):** **`-82,842 net LOC` (`-45.3%`)** across `models/` (`43,366 → 22,243`), `training/` (`30,808 → 22,271`), `inference/` (`2,276 → 1,045`), `scripts/` (`40,526 → 13,575`), and `tests/` (`65,616 → 40,605`), deleting **116 dead files** while keeping `100%` `strict=True` checkpoint compatibility and `766/766` passing tests.
- **Single-source-of-truth centralization:** Unified Stage 1→3 + MS physics across positives, shared-bank decoys, panel eval, and fast peptide MS; eliminated all 22 non-collated branches via entry auto-collation; split `models/presto_v8.py` (`14,173 → 5,806` LOC) and `scripts/runplz_presto_v6.py` (`8,770 → 6,096` LOC); and centralized checkpoint deserialization on `PrestoV8Config.from_dict()`.
- **Real bug caught & fixed:** Full `./test.sh` caught that `z_tcr_pep_surf` was previously gated on `compute_receptors=True`, silently skipping peptide TCR surface features when `forward_batch(tcell_rows, compute_receptors=False)` was called; now gated on `compute_receptors or any(r.endpoint in ("tcell_response", "tcr_binding") for r in rows)` with exact `< 1e-5` `predict_panel` parity.

---

# 2026-12-29 Full Hitlist `v17` Utilization, All-Atom PTMs (`#281`) & Multi-Variant Experimental Series (`Waves M → N → O → P → Q`)

Spec: [2026-12-29_full-corpus-ptm-and-multivariant-series.md](../experiments/agents/antigravity/plans/2026-12-29_full-corpus-ptm-and-multivariant-series.md) · Report Baseline: [presto_v16_disjoint_head2head_2026-12-29.pdf](../experiments/reports/presto_v16_disjoint_head2head_2026-12-29.pdf)

- [x] **Step 0 — Close Out `P0`–`P4` & `L0@1000`, Consolidate `gs://pirl-presto`, Pin 14 Strictly Disjoint Panels & Author Multi-Variant Series Plan:** Audited every `v16` table (`14.65M → 3.14M` exact integer reconciliation, `52` monomers + `1.04M` PROSPECT PTM `iRT` + `>280k` matched `±PTM` pairs, `~2.9M` recoverable train rows), published 5-page PDF, verified `./lint.sh` (`1,079` files, `0` warnings), and specced **18 ideas × ≥2 variants each** across Waves M–Q.
- [x] **Step 0b — Hitlist `v17` (`schema=10`) Pre-Migration Fixes (`affinity_mixed`, Interval-Censored Tobit NLL & `#284`–`#288` Guards):** Restored first-class admission of `v17`'s `affinity_mixed` (`97,720` Class I + `47,943` Class II post-embargo train rows, `0` quarantined, `qualifier_provenance` preserved, FAMO/negative-sampler/collation parity, exact migration-control gradient parity vs. `v16`, excluded from literal IC50/Kd metrics & method-matched contrasts, plus opt-in `--mixed-affinity-dispersion` regularized nuisance variance); implemented tail-stable Gaussian/Tobit interval-censored likelihood (`value_low`, `value_high`, `measurement_resolution`) + opt-in `--apply-curated-band-intervals` (verified live on `v17`: exact `377` rows = `311` `PMID 30828331` + `66` `PMID 26090577`, `0` conflicts with inferred panel censoring, strict no-op when native bounds exist); fixed `#284`–`#288` v2 loader guards (preserving `51,444` `nk_receptor_binding` NULL-fallback rows); verified live `v17`, `./lint.sh`, and `./test.sh`.
- [x] **Step 1 — Wave M-Part 1 (`M0, M0a, M0b, M1a, M1b, M2a, M2b`, `1,000` steps, GCP H100 on `v17`):** Staged Hitlist `v17` (`schema=10`, `1.61 GiB`) to `gs://pirl-presto/shared/inputs/2026-12-30_v17-schema10/`, implemented `M1b` (`rope_closed_early_term`) & `M2b` (`locus_weighted_logsumexp`), ran all `7/7` arms cleanly on GCP Flex-Start `H100`s (`4.13–4.86h`, `0` stray VMs), and scored on all 14 strictly mutually-disjoint panels + Codex 676-row Class II panel. **Breakout winner: `M1a` (`--sequence-pos-encoding rope`)** (`99.4%` Mean-14 / **`101.1%` Median-14 External SoTA** — `#1` SA-I `94.6%`, `#1` Radio IC50 `105.9%`, `#1` Fluor IC50 `160.2%`, `#1` `#289` `0.535`, `#1` Codex 676 WA ρ `0.480` / RMSE `1.038` / Optical ρ `0.436`, beating 1-epoch `G1@2972` in 1/3 steps!) + **`M0b` (`--apply-curated-band-intervals`)** (`+0.034` Codex optical ρ, `+6.5 pp` Fluor IC50, `100%` PDB-102). Ditched `M0a` & `M1b`; deferred `logsumexp`/`M2b` pending bag-level `pi_bg` fix.
- [x] **Step 2 — Wave M-Part 2 (`M_star, M3a, M3b, M4a, M4b, M2a_bag, M2b_bag`, `1,000` steps, GCP H100 on `v17`):** Completed `7/7` arms on GCP Flex-Start `H100`s (`0` VMs remaining), auto-evaluated remotely on H100 across all 14 strictly mutually-disjoint panels + Codex 676 (`0fcd9e9b`), and closed out in `experiments/2026-12-30_0845_antigravity_v9-wave-m-part2-v17-gcp/README.md` + `experiments/experiment_log.md`. **Two clear orthogonal winners:** **`M3b`** (`--pfr-pos-mode exp_decay_hbond`: **`99.2%` Mean-14 `#1`**, `76.2%` Elut-4 `#1` [`sa_ii = 88.9%`, `ma_i = 79.7%`], `93.7%` Matched-6 `#1`, only arm passing `11/11` Causality, `0.002` Codex bias) and **`M2b_bag`** (`--bag-agg-mode bag_locus_logsumexp`: **`97.9%` Mean-14 `#2`**, **`126.5%` BA-4 `#1`**, `#1` SA-I `94.9%`, tied `#1` MA-I `79.7%`, **`0.513 / 0.497` Codex 676 `#1`**, `100.0%` PDB-102, fastest `3.24h`). Confirmed `M0b` (`--apply-curated-band-intervals`) was a slight drag (`M_star` `96.7%` vs `M1a` `99.4%`) and retired `M4a`/`M4b` (`exact_equilibrium_partition`, `95.1%`/`96.2%`).
- [x] **Step 2b — Wave D: Audit-Driven Architectural Directions & Cross-Interaction Screen (`12` arms `D0`, `D_A1/A2`, `D_B1/B2/B3`, `D_C1a/C1b/C2a/C2b`, `D_D1/D2`, `1,000` steps on `M1a` anchor, GCP H100 on `v17`) — COMPLETED (`12/12` finished, `0` stray VMs, closed out in `README.md` & `experiment_log.md`; Breakout winners: `D_B2` `96.3%` Mean / `76.6%` Elut-4 / `150.4%` Td50 `#1` [+4.0 pp Mean / +10.0 pp Elut-4 over dedicated `d=384` `D_B1`], `D_C2b` `96.2%` Mean / `86.5%` MA-I / `164.2%` Fluor BA / `0.5300` `#289` / `0.4882` Codex-676 WA in `4.51h`, `D_C1a` `93.5%` / `91.7%` SA-II / `11/11` Causality):**
  - **Direction A (`D_A1`/`D_A2`):** Isolated head-scoped discrete `d_N`/`d_C`/`len` lookup tables in closed-groove Class I binding (without `M1b`'s extra SA block) ± `ms_backbone` (`b/y` offsets) — strictly outside shared `SequenceEncoder`; test interaction with `Conformer k=3` & Direction B.
  - **Direction B (`D_B1`/`D_B2`/`D_B3`):** Width-scaled `d=384` shared pure-RoPE peptide stem → branched `DualTerminus` MS adapter (all grads vs. flyability-detached vs. dedicated `d=384` control); test `2×2` interaction with Wave O `#281` PTMs (`1.54M` PROSPECT `iRT`) & `QK-Norm`.
  - **Direction C (`D_C1a`/`D_C1b`, `D_C2a`/`D_C2b`):** Static 3D PDB Cβ–pocket contact distance bias in `softpocket`/PFR (± 2-layer α–β cross-chain groove SA) + `QK-Norm` / `RMSNorm` / low backbone dropout (`0.02`) ± `Conformer k=3`; test interaction with Wave M-2 (`M3b`/`M4`) & Wave P (`40k` MHC MLM / ESM).
  - **Direction D (`D_D1`/`D_D2`):** Fix `tcr_pep_proj` exact zero-init (`models/presto_v8.py:6532`) + core-relative `P4–P8`/bulge peptide surface readout (± physicochemical descriptors) into unpaired CD8+/CD4+ T-cell heads (`detach_q5_upstream`-isolated); test synergy with Wave N-2 (`+378k` T-cell/TCR recovery).
- [ ] **Step 3 — Wave N (`Hitlist v18 schema=11` Loader Upgrade + `N-Part 1` & `N-Part 2`, `1,000` steps each):** Wire native `v18` schema-11 interval/ordinal/protocol columns, Østerbye 2020 Class II peptide microarray (`382.8k` spots), `+44.8k` SysteMHC MS, `+26.3k` `other_assays`, and `rappazzo_2020`/`huisman_2023` splits; stage `v18` to `gs://pirl-presto/shared/inputs/2026-12-30_v18-schema11/`; screen **Idea 5** (`+558k` row-level predicted-restriction: `N1a`/`N1b`), **Idea 6** (balanced `4k` pep-only + `512`/`1024` APC + ERAP/Endo: `N2a`/`N2b`), **Idea 7** (multi-charge TIMS `+1.18M` + non-DDA bulk negatives: `N3a`/`N3b`), and **Idea 8** (untyped T-cell `+278k` + audited task-scoped paired-TCR embargo: `N4a`/`N4b`).
- [ ] **Step 4 — Wave O (`#281` All-Atom PTMs & Matched `±PTM` Pairs, `O-Part 1/2/3`):** Implement `monomer_chemistry.parquet` & `peptide_properties.parquet` ingestion, LOPO PTM holdout, strict post-elution `0.0` causal invariance tests, and screen **Idea 9** (`O0` vs `O1a` AA+RDKit vs `O1b` `G_mono` vs `O1c` `G_local_atom`), **Idea 10** (`O2a`/`O2b`/`O2c` Axis-A sharing), and **Idea 11** (`O3a`/`O3b`/`O3c` matched `±PTM` deltas).
- [ ] **Step 5 — Wave P (`P-Part 1` & `P-Part 2`, `1,000` steps each):** Implement & screen **Idea 12** (ordered-probit vs soft-interval qualitative→`nM`), **Idea 13** (semi-hard vs RNA-expression-matched negatives), **Idea 14** (40k MHC MLM vs frozen ESM pocket adapter), **Idea 15** (exact `k_on`/`k_off` vs partition `Kd` + bounded `k_on` res), and **Idea 16** (`L_15M` wide vs `Deep-256` 6L + `Conformer k=3`).
- [ ] **Step 6 — Wave Q (`Q1a` vs `Q1b`, `3,000` steps × `3` seeds):** Compare single-phase WSD vs two-phase explore→sharpen across `≥1.0×` full Hitlist `v16` corpus, fit smooth percentile ranks, integrate PR `#283` `predict_panel()`, and run one-shot sealed `TEST` + `zero_shot_ptm_holdout` + UNC NUT confirmation.

---

# 2026-12-29 Wave L Attempt 2 Pre-Launch Fixes, Private GCS Staging & GCP Flex-Start `H100` Screen (`L0`–`L5`)

Spec: [2026-12-29_wave-l-attempt2-gcp-and-prelaunch-fixes.md](../experiments/agents/antigravity/plans/2026-12-29_wave-l-attempt2-gcp-and-prelaunch-fixes.md) · Handoff: [handoff_wave_l_next_agent_2026-12-29.md](handoff_wave_l_next_agent_2026-12-29.md)

- [x] **Step 1 — Wire Recurring-Threshold Censoring (`CensorScreenPolicy.lab_assay_default()`) into Hitlist v2 Loader:** Supported qualitative-absent extreme-spike detection with interior-multiplicity quantized-grid rejection in `data/measurement_curation.py`, wired `infer_panel_censoring` into `data/hitlist_v2_loader.py` + `data/hitlist_v2_cache.py` (`hitlist_v2_ipc_cache_v2`), and audited live `~/.hitlist/releases/v16` (`417,429` train rows in `3.91s` → `4,296` upgraded: `2,947 >=` ceilings + `1,349 <=` floors across `292` panels, `0` conflicts, `pmid:8778027` quantized grid cleanly rejected).
- [x] **Step 2 — First-Principles Competitive Langmuir/Hill Occupancy Presentation Physics & Safe Constant Caching (`inference_mode(False)`-Protected):** Replaced ad-hoc `log10` `5.0` cap with `--presentation-binding-model langmuir_occupancy` (`theta_bind = 1 / (1 + (Kd / loading_half_max_kd_nm)^h)`, `binding_loading_logit = log(theta_bind + pi_bg) + basal_logit`, all physical parameters learned & logged in `nM`); cached RoPE `(cos, sin)` in `apply_rope_1d()` and `arange` buffers in `compute_dual_terminus_features()` / `_SlidingRegisterBindingHead` under `torch.inference_mode(False)` with inference-before-training backward gradient tests; aligned `sb_d.binding` outer slices to multiples of `256`.
- [x] **Step 3 — Lock NK (`pmid:37558657`) `0`-Overlap Disjointness & Run Full Repo Gates:** Added unit tests for v2 censoring, Langmuir/Hill presentation physics & scalar param-group routing, cached RoPE/`arange` training-after-inference gradients, and NK I/L-collapsed `0`-overlap parity (verified live on `v16`: `33,891` train vs. `3,635` val, `0` overlap); verified `./lint.sh` (`1,070` files, `0` warnings) and full `./test.sh` (`1,327 passed, 0 failed`).
- [x] **Step 4 — Stage Rebuilt `v16` + Consolidate Presto GCP Storage into `gs://presto-experiments-357760984037`:** Staged `v16` + `expanded_stability_val.parquet` + canonical val assets + offline toolchain (`inputs.tar` `1.418 GB`, `deps.tar`, `cpp-tools.tar`, `python-headers.deb`, `openmp.deb`); created ONE canonical regional bucket `gs://presto-experiments-357760984037` (`us-central1`, uniform bucket-level access, public-access-prevention); byte-for-byte migrated Codex's finished `gs://presto-g1-357760984037-20261228-ce8f` (`41/41` files, `2,683,443,640` bytes) into `runs/2026-12-28_1800_codex_g1-v16-exact-1epoch/` and deleted the obsolete bucket; migrated `shared/toolchain/` and `shared/inputs/2026-12-29_v16-rebuilt/`. (`gs://presto-wave-l-357760984037-20261229` will be migrated and deleted as soon as live `L0` finishes.)
- [ ] **Step 5 — Launch Wave L Attempt 2 (`L0`–`L5`) & 250-Step Positional-Encoding / Core-Relative Ablations (`P0`–`P4`) on GCP Flex-Start `a3-highgpu-1g` `H100`s:** `L0` canary live and cruising cleanly past Step 75 (`11.1–14.4 s/step`, `0 ms` wait, `63–69 GB` VRAM, `mb=1`, `sb=50:1`, `loss_core_align 1.96 -> 0.68`); implement & test 4 opt-in positional-encoding / core-relative options (`--sequence-pos-encoding rope`, `--core-relative-pfr-pos`, `--register-preserving-presentation`, `--core-relative-recognition`), run fast 250-step single-factor screen (`P0`–`P4`, ~50 min) in `gs://presto-experiments-357760984037/runs/2026-12-29_1745_antigravity_pos-enc-core-rel-250step/`, then fan out `L1`–`L5` into `gs://presto-experiments-357760984037/runs/2026-12-29_1700_antigravity_v9-wave-l-attempt2-gcp/` and close out both campaigns.
- [x] **Step 6 — Implement `pirl-unc/presto#289` (Peptide-Family Validation Panel):** Implemented provenance-separated `ProvenanceProtectedIndex` (sealed wins incl. dual matches, legacy v1 fails closed, unaccounted legacy peptides fail closed into `unknown`), full 20-stream + paired-contrast A–B–C bridge guard, canonical deduplication, family-clustered bootstrap CIs, and `build_v2_pmhc_peptide_family_panel` in `data/peptide_family_validation.py` + `tests/test_peptide_family_validation.py`; built live `v16` MHC-II panel (`artifacts/2026-12-29_peptide-family-validation-v16/`: **`25,879` recovered rows**, `19,657` distinct peptide–MHC pairs, `244` families, `107` studies, `533` external-predictor-disjoint rows; blocked `14,981` A–B–C bridges, `5,376` sealed incl. `4` dual val/TEST, `1,387` canonical duplicates; `test_accessed = False`, `zero_prohibited_train_overlap = True`, `canonical_membership_unchanged = True`).

---

# 2026-12-28 Wave J Single-Factor Tier-1 Comparative Screen (`J0`–`J7`) on Standalone Hitlist `v16`

Spec: [2026-12-28_wave-j-v16-tier1-screen.md](../experiments/agents/antigravity/plans/2026-12-28_wave-j-v16-tier1-screen.md) · Handoff: [handoff_wave_j_v16_2026-12-28.md](handoff_wave_j_v16_2026-12-28.md)

- [x] **Step 1 — Fix `v16` Indirect MS Val Bundle (`"overexpressed"`) & Canary VRAM/Multi-Chunk Bug (`2759b127`, `b0baa936`):** Fixed `training/indirect_ms_intensity.py` canonical perturbation states, decoupled Phase-A main batch from Phase-B `50:1` Shared-Bank (always active regardless of `len(chunks)` with exact FAMO/Bayes scaling), added checkpointed pair/presentation chunking (cutting `J1` H100 peak VRAM from `76.8 GB → 30.5–32.4 GB`), and verified `59/59` pytest + `ruff` + `ty --error-on-warning` clean.
- [x] **Step 2 — Verify `J1` Canary & Launch All 8 Wave J Arms (`J0`–`J7`) on Modal `H100!`:** Verified `J1` (`ap-ueDUAEovyIVI6j9u31HgCp`) through Step 25 (`3,789` parity checks `0` violations, `463` leak-free PDB train registers, `sb=50:1`, `h=8,040` = 100% hard replay, `wait=0ms`, `vram=32.4 GB`), then fanned out `J0, J2–J7` in parallel (`8/8` live on `H100!`, frozen in `reproduce/launch.json`). `J0` (`10:1` control, `ap-YA2i8oWZmXXIf3fideMduB`) completed all 2,000 steps (`5.01h`, `101.1%` unseen-study RT, `103.9%` unseen-study TIMS IM, `99–100%` leak-free PDB registers, `q4_cys_alkylation_dissoc=-0.4218`, `1:999 I=0.2183`, `1:999 II=0.1750`).
- [x] **Step 2b — Fix Shared-Bank `id(enc_states)` Bucket-Gather Bug, Parent-Length-Matched/Sorted Bank & H100! VRAM Saturation (`7c719b8f`, `f525e549`, `c17409da`):** Fixed double flank/expr drop, `5×` negative BCE odds blowup, missing `source_localization` (`loc==0` shortcut), Codex's `enc_states_all` `id()` bucket-gather fallback + redundant chunked `groove_surface_encoder` recomputation in `models/presto_v8.py`, `unified_lengths=5..40` uniform-length mismatch + length-sorted binding chunks in `training/shared_bank_negatives.py`, `AdaptiveMicrobatchController` transient warmup `max_safe_cap` latch in `training/train_v6.py`, and 80 GB H100 `base_cap=10240` / `pair_chunk=8192` / `pres_chunk=24576`. Stopped obsolete `J1_v3` (`ap-ektt5KKhZ8F7nUi5JXAlXN`, archived Step-500 logs) & purged stale remote `J1` checkpoint; `18/18` pytest + `ruff` + `ty --error-on-warning` clean.
- [ ] **Step 3 — Re-launch Clean `J1`–`J7` on Commit `c17409da` & Close Out Wave J Once Complete:** Confirm `J1` Step-25/500 H100! speedup + `1:99 II` / `flank_shift` recovery, run `J2`–`J7`, pull all 8 trajectories & checkpoints, run full paired bootstrap + `102`-complex held-out PDB + unseen-study RT/IM + `#282` Cysteine De-Biasing Gate + public dev (`COLO829`/`HCC1395`, keeping `TEST` & UNC NUT strictly sealed); update experiment `README.md` & `experiments/experiment_log.md`.

---

# 2026-12-28 Async Shared-Bank 50:1 Negative Engine, Zero-Overhead Hard-Decoy Replay & Hitlist `v16` (`SCHEMA_VERSION = 8`) / `#282` Integration

Spec: [2026-12-28_async-shared-bank-50x-negatives-and-v16.md](../experiments/agents/antigravity/plans/2026-12-28_async-shared-bank-50x-negatives-and-v16.md)

- [x] **Step 1 — Close Live Modal `H100!` Profiler (`ap-Ae7A2xqysUsawmxGmz7gG3`):** Harvested `h100_live_benchmark.json` across all 6 `10:1` Baseline/Option B/Option C conditions (`22.87h/$90.34 → 6.92h/$27.35`, `3.30×` faster, `0` post-warmup Dynamo recompiles, `1.19e-6` parity; diagnosed `4.93s` sync HNM = `61%` of baseline step).
- [x] **Step 2 — Async Shared-Bank `50:1` Negative Engine + Zero-Extra-Forward-Pass Hard-Decoy Replay (`#282` Item 1):** Implemented `training/shared_bank_negatives.py` (HLApollo-style 500 rotating disjoint negative sets + lock-free `HardDecoyReplayCache` + shared-prefix `bank_size=56` + step-shared per-allele `k_hard=8`), `PrestoV8.forward_shared_bank_decoys`, exact 51-way InfoNCE + Bayes-calibrated BCE in `training/train_v8.py`, and `--use-shared-bank-negatives` in `scripts/runplz_presto_v6.py` (`0 ms` sync GPU HNM, 100% async `StepPrefetcher`).
- [x] **Step 3 — Hitlist `v16` (`SCHEMA_VERSION = 8`) + `#282` Items 2–4 (MS Chemistry, `structural_registers.parquet`, Cysteine De-Biasing Gate, Conformer):** Added `"mixed"` alkylation + `reduction_reagent` + `alkylation_timing` (`MS_ASSAY_AXES` `10 → 12`) with zero-init `strict=True` checkpoint compat, wired leak-free `v16/structural_registers.parquet` (`463` train / `102` held-out val, `0` I/L overlap, sealed TEST guard) for both train & eval, added `evaluate_v8_cysteine_debiasing_gate` (`0.0` `Pres` protocol invariance + 5-protocol `MS_Obs`), added pad-masked `ConformerConvModule` (`k=3/5`, `<1e-5` bucket invariance), and added native Arrow `"digestion_enzyme"` summary column (eliminating 65s startup stall).
- [x] **Step 4 — Verification, Live `H100!` `50:1` Benchmark & `v16` Modal Sync:** Verified `91/91` pytest passing across 9 suites (incl. live `~/.hitlist/releases/v16`) + `ruff` & `ty --error-on-warning` clean; profiled tightened `50:1` live on `NVIDIA H100 80GB HBM3` (`ap-OG1YWR86PPyyldwCLNLDc2` → **`3.30h / $13.04`** per full Class I epoch at `bs=4096` single-pass `41.45 GB` VRAM, **`6.93×` faster & cheaper than `I0`** with `5×` deeper negatives and `8.34e-7` parity!); byte-verified `14/14` `v16` files (`1,261.5 MB`) on Modal Volume `presto-checkpoints/2026-12-28_hitlist-v16-open-release/`; updated `README.md` + `experiments/experiment_log.md`.

**Review:**
- **Live `H100!` `50:1` Breakthrough:** Tightening `shared_bank_size` from `128 → 56` with shared-prefix rotating disjoint shards + step-shared per-allele hard replay cut unique `(decoy, allele)` pairs `>2×` (`25,852 → 12,463` at `bs=1024`; only `17,697` at `bs=4096` for `~98,300` effective negatives/step), eliminating `bs=4096` OOM splitting and hitting **`3.30h ($13.04)` per full Class I epoch (`6.93×` vs. `22.87h / $90.34`)**.

---

# 2026-12-27 Dedicated Lab Digestion Head, MAPP Routing, H100 Acceleration & Tensor-Native Collation (`feat/tensor-collation-and-lab-digestion`)

Spec: [2026-12-27_lab-digestion-and-tensor-collation.md](../experiments/agents/claude/plans/2026-12-27_lab-digestion-and-tensor-collation.md)

- [x] **Step 1 — Upfront Audit & Spec:** Audited live `v15` `bulk_ms_peptides.parquet` (`2.05M` `enzymatic_digest` Bekker-Jensen 4-protease, `209k` endogenous `mapp` proteasome IP, `72.9k / 6.1k` `synthetic_library` ProteomeTools MS1), diagnosed `HeteroscedasticAssayReadout` Dynamo `recompile_limit=32` root cause (`prior_bias` `requires_grad` + `e_mod=None` mismatch), and wrote spec.
- [x] **Step 2 — `LabDigestionHead` + 3-Way Bulk MS Split (`models/lab_digestion.py`, `data/hitlist_v2_loader.py`, `models/presto_v8.py`, `training/train_v8.py`, `scripts/runplz_presto_v6.py`):** Implemented isolated `32,350`-param scissile-boundary `LabDigestionHead`, opt-in `--separate-lab-digestion`, 3-way `bulk_ms_peptides` split (`bulk_proteomics_digests`: `2,048,019` / `mapp_proteasome_ms`: `209,132` / `ms1_detectability`: `78,963` [`72,852` pos + `6,111` neg]), isolated enzyme-contrast loss, and strict gradient-routing tests (`7/7` passing incl. live `v15` `verify_integrity=True`).
- [x] **Step 3 — Dynamo Zero-Recompile Fix + Cadence & Fast Peptide-Only MS + `H100!` Profiler (`Option B`):** Fixed `HeteroscedasticAssayReadout` compiled cores (`<= 4` graphs, `0` post-warmup recompiles), implemented `PrestoV8.forward_peptide_ms_batch` (`2.89×` speedup, `0.0` max error) + `compute_v8_fast_peptide_ms_loss`, wired `--aux-every-k-steps` & `--fast-peptide-ms-batch-size`, and created `scripts/modal_profile_v15_step.py` (live Modal `H100!` run blocked by workspace spend limit `ac-jIp1WeMGmxkiXzdiWB5ltd`).
- [x] **Step 4 — Tensor-Native Collation (`data/tensor_batch.py` + `PrestoV8.forward_collated`, `Option C`):** Implemented pinned `CollatedV8Batch` async CPU pre-collation in `StepPrefetcher` + LRU-cached IMGT surface alignment + `--use-tensor-collation`, passing strict `<1e-5` output, parameter-gradient, and post-`AdamW.step()` weight parity tests across all 22 endpoints (`2/2` passing).
- [x] **Step 5 — Local MPS/CPU Benchmark, Registry Closure & Final Verification:** Measured `1.17×` (`bs=128`, `9.54e-7` err) and `1.37×` (`bs=256`, `-380.8 ms` GPU-thread saved vs `58.2 ms` async CPU collation) MPS forward speedups plus `278.6 / 436.8 / 1,013.8 ms` async CPU pre-collation at `bs=1024/2048/4096` and `2.89×` fast peptide-MS speedup (`0.0` err); registered under `experiments/2026-12-28_0410_antigravity_v15-tensor-collation-and-lab-digestion/` + `experiments/experiment_log.md` (`test_accessed = False`); verified `15/15` files clean on `ruff` & `ty --error-on-warning` and `85/85` pytest passing across 7 suites.

**Review:**
- **Zero-overlap parallel track with Codex PR `#283`:** All new logic lives in standalone modules (`models/lab_digestion.py`, `data/tensor_batch.py`) behind opt-in flags defaulting to `False` (`--separate-lab-digestion`, `--use-tensor-collation`, `--aux-every-k-steps`, `--fast-peptide-ms-batch-size`), keeping `forward_batch`, `predict_panel()`, and legacy checkpoints 100% compatible.
- **Action needed for live `H100!` profiling:** Raise Modal spend limit on workspace `ac-jIp1WeMGmxkiXzdiWB5ltd` and run `MODAL_IMAGE_BUILDER_VERSION=2025.06 PRESTO_MODAL_GPU=H100! modal run scripts/modal_profile_v15_step.py --include-collated`.

---

# 2026-12-27 Wave I Standalone `v15` (`SCHEMA_VERSION = 6`) Tier-1 Screen (`I0`–`I12`) & Post-`v15` All-Atom PTM Plan (`#281`)

Specs: [2026-12-27_wave-i-v15-tier1-screen.md](../experiments/agents/claude/plans/2026-12-27_wave-i-v15-tier1-screen.md) · [2026-12-27_all-atom-ptm-and-shared-capacity-plan.md](../experiments/agents/claude/plans/2026-12-27_all-atom-ptm-and-shared-capacity-plan.md) · Handoff: [handoff_wave_i_v15_2026-12-27.md](handoff_wave_i_v15_2026-12-27.md)

- [x] **Re-Sync Rebuilt `SCHEMA_VERSION = 6` `v15` to Modal Volume:** Deleted stale `contrasts.parquet`, batch-uploaded all 12 rebuilt files (`698.6 MB`) into `presto-checkpoints/2026-12-27_hitlist-v15-open-release/`, and verified `13/13` exact remote byte parity (`710.1 MiB`, `protected_embargo_peptides.json.gz` intact).
- [x] **File Post-`v15` All-Atom PTM & Shared-Capacity Plan (`pirl-unc/presto#281`):** Documented `AllAtomResidueEncoder` (`G_mono` vs. `G_local_atom`), pre-elution vs. post-elution causal boundary, exact monoisotopic PTM `m/z`, Axis-A sharing (`P0`–`P3`), and matched ±PTM `ΔiRT`/`ΔCCS` evaluation plan.
- [x] **Fix Standalone `v15` Supplement Fallback & Add `--wide-flank-conv` (`e50d61a6`):** Removed silent `v14b` fallback on `eff_supp_dir`, added residual multi-scale dilated `_WideFlankConv` (`±13 aa` reaching full `flank_window = 12`), added unit test + preflight check validating all 13 `Wave I` arm CLI flags against `runner.main()` (`ruff` / `ty --error-on-warning` / `pytest` 100% green).
- [x] **Launch Wave I (`I0`–`I12`, 13 Single-Factor Arms × `1,000` Steps × `bs=1024`, Modal `H100!`):** Submitted all 13 detached runs & recorded App IDs in `reproduce/launch.json` + handoff doc.
- [x] **Close Out Wave I (`13/13` Arms, Modal `H100!`, `test_accessed = False`, UNC NUT Sealed):** Harvested all 13 `val_trajectory.jsonl` / `summary.json` / `telemetry.jsonl` / Modal logs; dumped all 13 `val_predictions.npz` (`1:99` + `1:999` decoys); evaluated full `19,281`-pair `chen_2020_b51`, Wave-11 RT/IM, `pdb151_train_fit_diagnostic` + `val244_teacher_agreement`, `ref_10k` calibration + Guo `T` + per-locus `HLA-A/B/C`; computed 4,000-resample paired bootstraps (`1:99` + `1:999` + `Exp HL I n=1,214` + `Jappe Tm n=400` + `IC50 I/II` + `CD8`/`CD4`) & exact/≤500 nM forensics; ran public dev external eval (`COLO829`/`HCC1395` ONLY, UNC NUT & `TEST` strictly sealed); filed upstream Hitlist issues `#1793`/`#1794`/`#1795`; fixed runner `hl_val` contrast & Wave-11 val-only RT/IM fallbacks (`12/12` tests passing); and updated experiment `README.md` + `experiments/experiment_log.md`.

**Review (Wave I Closeout):**
- **Top Large-N & Biological Winners (promote to Tier 2):** `I3` (`L_15M` `33.5M`: `#1` `1:99 II 82.7%`, beats MHCflurry/CapHLA/MHCPrime on strictly-unseen `COLO829` zero-RNA, lifts `Topiary Preset 3` `COLO829` AUPRC `0.2316 → 0.2701` / `P@50 54% → 68%`), `I5` (Mechanistic ERAP `#280`: zero regressions, `#1` `Exp HL I 81.5%`, `#1` `1:999 II 89.7%`, `chen_b51 P2-Pro AUC 0.756`, `#1` `pert_rho 0.314`, `#1` `HCC1395` Preset 1c & `ens4 0.1829`), `I6` (Source RNA expression: `#1` RNA-free `1:999 I 98.1%`, `VALreg 87.3%`, zero regressions), `I10` (`#278` NK: `#1` `IC50 I 92.5%*`, `<=500 nM` AUC `0.909`, lifted NK probes, zero regressions), and `I8` (`#278` Proc, half weight).
- **Critical Lessons Captured:** (1) `1k` steps (`0.12` Class I elution epochs) severely undertrains `G1` on standalone `v15` — test `3k–5k` duration before major trunk changes; (2) `G1` decisively beats `G0` (`Jappe Tm -29.6*`) and `G3` (`1:99 II -23.1*`, `1:999 II -48.3*`); (3) `I4` shared `256`-d encoder boosted internal Large-N Mean-6 (`82.3%`) with `-1.06M` params but suffered interference on `IM` (`-0.043`), `chen_b51` (`0.501`), TCR CDR3 (`0.003`), and `COLO829` (`0.1246`); (4) kill `I7` (`#243` MS 5-loss bundle) and reduce `I9` yeast weights `3–4×`; (5) replace noisy `n=74` `Half-Life I` with `n >= 100` `Exp HL I (n=1,214)` + `Jappe Tm (n=400)`; and (6) root-caused 0/13 Cys alkylation dissociation in Hitlist `v15`/`v16` (`#1793`).

---

# 2026-12-27 Mechanistic Class-I ERAP1/ERAP2 Module (`#280`), Sequence-Resolved ERAP1 Haplotypes (`Hap1–Hap10`) & Full Processing Panel Readouts

Spec: [2026-12-27_mechanistic-class1-erap-module-280.md](../experiments/agents/claude/plans/2026-12-27_mechanistic-class1-erap-module-280.md)

- [x] **Step 1 — Forensics & Upfront Spec:** Audited live `SCHEMA_VERSION = 6` `v15` ERAP studies (`stamatakis_2021_erap1_allotypes` `hap1`..`hap10` at `100/300 nM`, `stamatakis_2020_erap1_erap2_irap`, `a375`, `shapiro`, `chen_2020_b51`, `temponeras_2022`, `sanz_bravo_2018b`), verified `ERAP1` canonical 948-aa `Hap2` sequence in `data/biology_sequences.json`, filed `pirl-unc/presto#280` + upstream `aalokaily/ERAMER#1`, and wrote spec.
- [x] **Step 2 — ERAP1 Allotype Sequences & Concentration Resolution (`data/biology_sequences.py`, `data/biological_context.py`, `data/corpus_loader.py`):** Added Ombrello/Hutchinson/Stamatakis 9-site coding haplotype sequences (`erap1_hap1`..`erap1_hap10`, exact 948-aa mutated sequences), full-sequence SHA-256 enzyme signatures in `offline_context_signature`, `erap1_erap2` co-digest routing, and nanomolar concentration extraction (`0.1 / 0.3 uM`).
- [x] **Step 3 — Differentiable `MechanisticERAPModule` (`models/erap_kinetics.py`):** Implemented vectorized $O(K_{\max})$ sequential N-terminal trimming rates (`lambda_erap1`, `lambda_erap2`, `lambda_irap`) with a `10,000x` biophysical `X–Pro` stop gate, enzyme-specific learnable length-ruler curves, 9-site sequence-grounded ERAP1 allotype conditioning, epitope generation (`P_gen`), mature over-trimming survival against MHC-I capture (`k_bind`), native mouse `ERAP2`-null (`c_erap2 = 0`), and strict `(1 - open_gate) * c_endog` Class-I gating (exact `0.0` on MHC-II and exogenous peptides).
- [x] **Step 4 — Wire into `PrestoV8`, `predict_panel()` & CLI (`models/presto_v8.py`, `scripts/runplz_presto_v6.py`):** Wired behind single-factor opt-in `--use-mechanistic-erap-module` (default `False` for clean Anchor `I0` ablation); exposed `irap_trimming` and Class II endolysosomal `cathepsin_{s,l,b,d}_cleavage` + `legumain_cleavage` in `predict_panel()["processing"]` for all checkpoints plus plain-English ERAP1/ERAP2 readouts (`erap1/2_trimming_rate`, `erap1/2_epitope_generation`, `erap_epitope_generation`, `erap_overtrimming_survival`, `erap1/2_ko_presentation_delta`) when enabled.
- [x] **Step 5 — Biophysical Invariant Tests, Lint & Type Checks (`tests/test_mechanistic_erap_module.py`):** Verified `ruff check`, `ruff format --check`, exact CI `ty check --error-on-warning` (`0` issues across all 7 production/new files), and `72/72` pytest passing across 5 suites (including `PrestoV8Ensemble` parity).
- [x] **Step 6 — Live `SCHEMA_VERSION = 6` `v15` ERAP Contrast Verification & Clean Commit:** Verified live `v15` ERAP contrast pools (`89,544` train + `19,281` `chen_2020_b51` val, all `24/24` distinct enzyme/haplotype/concentration arms extracted, `frac_nonzero_pred_delta = 1.0` across all 6 ERAP studies, and live `train_step_v8` gradients finite & strictly positive: `erap1_step=0.1082`, `erap2_step=0.0084`, `irap_step=0.5233`, `poly_site=0.0135`, `mhc_capture_slope=0.0007`, `loss_apc=4.5799`).
- [x] **Step 7 — `P2-Pro` vs. `P2-Ala` Subpeptidome Eval Instrumentation & Stage-Grad Attribution:** Added `p2_pro_vs_ala_auroc`, `p2_ala_minus_pro_pred_gap`, and exact target gap breakdown inside `evaluate_v8_apc_contrast_suite` (`training/train_v8.py`), attributed `erap_kinetics.*` gradients into `"grad_processing"` in `v8_stage_grad_norms`, surfaced `p2_a_vs_p_auroc` / `p2_gap` in `scripts/runplz_presto_v6.py` eval logs, and added unit + live `v15` `chen_2020_b51_erap1_kd` validation checks.

---

# 2026-12-27 Fail-Closed Label & Batch Integrity Gates, 5 Live-Audit Bug Fixes & Hitlist `SCHEMA_VERSION = 6` Support

Spec: [2026-12-27_fail-closed-data-integrity-and-schema-v6.md](../experiments/agents/claude/plans/2026-12-27_fail-closed-data-integrity-and-schema-v6.md)

- [x] **Step 1 — Upfront Spec & Permanent Lessons:** Wrote spec and updated `tasks/lessons.md` banning silent `NULL -> 1.0` coercions and requiring fail-closed parity/BCE/within-sample group integrity gates.
- [x] **Step 2 — Vectorized Fail-Closed Integrity Gates (`data/integrity_gates.py`):** Added `resolve_target_fail_closed` (eliminating all silent `NULL -> 1.0` coercions across `data/arrow_pool.py`), pure-C++ PyArrow/NumPy `audit_pool_label_parity` (sub-second 100%-row stratification across all streams), `audit_within_sample_groups` (catching empty `run_group_id`, mixed units, and single-peptide kinetic time-courses), and `audit_assembled_batch_integrity` + `format_step0_endpoint_truth_table` (enforced at Step 1 in `scripts/runplz_presto_v6.py` before backward).
- [x] **Step 3 — Fix All 5 Live-Audit Bug Groups + `SCHEMA_VERSION = 6` Wiring:**
  - **94,216 inverted `<LoD` labels fixed:** `62,480` Holec yeast display `is_below_lod=True` rows now hydrate to `qualifier="<"` (feeding `_implied_lod_margin_terms`) and `31,736` ERAP/proteasome `is_below_lod=True` rows hydrate to `value=0.0`; non-LoD `NULL` rows (`733` on live `v15`) are quarantined upfront.
  - **Sample-scoped grouping & blocked sampling:** Stamped `sample_<id>` (and unit-scoped `sample_<id>:<unit>` on `quantitative_ms_abundance` + Rank-Gauss, catching 6 mixed-unit `nanaware_2024_lymph_dc` samples), scoped yeast/NK/qMS groups in `training/train_v8.py`, and bucketed `w10_yeast_buckets`/`w10_nk_buckets` with `examples_per_stratum_block=12`.
  - **Balanced BCE on all active streams:** Added proteome/same-protein length-matched OTF decoys (`k=2`) for `bulk_observation` and endolysosomal `digest_observation` (`training/on_the_fly_decoys.py`), skipped positive-only BCE on `tcr_binding` when symmetric `tcr_infonce` is active (`training/train_v8.py`), and enabled `enzyme_contrast_weight=0.10` by default in runner CLI.
  - **Biophysical quarantines & live `v15` gate catches:** Quarantined `mcshan_morozov_2021_tapbpr` kinetic dissociation curves (`deferred_kinetic_timecourse`), `sim_2021_kir2dl2_3_hlac` mutant KIRs & constant-`1.0` WT reference controls (`unmutated_receptor_variant`, `506`), `qc:cdr3fix_failed` (`cdr3fix_qc_failed`), and `phage_display_library` (`synthetic_phage_tcr_library`, `36,795`); required `detected == True` and cleared MS1 `is_below_lod` on `ms_retention_time`/`ms_ion_mobility` and binary presence slices.
  - **Flanks, boundaries, `G3` TCR surface weights & `SCHEMA_VERSION = 6`:** Hydrated experimental `precursor_peptide` flanks (`48.2k` ERAP + `19.5k` proteasome) in `data/hitlist_v2_loader.py` & `data/indirect_assay_pairs.py`, aligned MEROPS 8-mer scissile bond to N-terminal junction (`cut_boundary="n_term"`), fixed `proc_n_boundary_proj`/`proc_c_boundary_proj`, removed legacy `enz=="none"` proteasome→TAP fallback (`models/presto_v8.py`), aligned `compute_v8_tcr_infonce_loss` to `tcr_surface_w` and `compute_v8_enzyme_contrast_loss` to `endolysosomal_processing_state`, aligned `corpus_loader.py` single-chain TCR parity (`#264`), added `SCHEMA_VERSION = 6` `cell_free_pmhc_loading`/`preformed_pmhc`/`endogenous_mhc_presentation`/polyclonal `tcr_binding` routing, and wired HPA/UniProt `primary_subcellular_localization` from `proteins.parquet` into `ctx_encoder.loc_emb`.
- [x] **Step 4 — Adversarial Unit Tests, Lint & Type Checks:** Added `tests/test_fail_closed_integrity_and_schema_v6.py`; verified `ruff check`, `ruff format --check`, and exact CI `ty check --error-on-warning` (`0` issues across all 14 modified Python files) plus `167/167` pytest passing across 17 suites.
- [x] **Step 5 — Live `SCHEMA_VERSION = 6` `~/.hitlist/releases/v15` Integrity & Gradient Audit:** Full `train` load (`verify_integrity=True`, `test_accessed=False`, `18/18` active streams, `3,817` stratified parity rows verified with `0` violations, `0` mixed-unit or single-peptide time-course groups, `261/442` batch rows with HPA/UniProt `source_localization`, full `108–114 aa` reconstructed Vα/Vβ TCRs, all BCE endpoints balanced in Step-0 truth table, all 13 losses finite, and **10/10** checked biological modules receiving strictly positive finite gradients: `binding=3.5454`, `cyto_proc=0.3179`, `n_bound=0.0479`, `c_bound=0.0287`, `endo_proc=0.2210`, `cell_emb=0.0074`, `loc_emb=0.0049`, `ms_back=3.3779`, `tcr_attn=0.4193`, `recog=0.9582`).
- [x] **Step 6 — Follow-Up Issue (`pirl-unc/presto#280`) & Clean Commit:** Filed mechanistic Class-I ERAP1/ERAP2 sequential trimming & MHC-capture issue `#280` (with verbatim `aalokaily/ERAMER` verification) and committed all changes cleanly on `feat/v15-runner-proteome-expression-and-indirect-eval`.

---

# 2026-12-27 Active-Path Centralization & Simplification (Single Sources of Truth)

- [x] **Step 1 — Audit Active-Path Duplicates & Vestigial Code:** Identified 7 concrete active-path duplications across `data/`, `models/`, `training/`, and `scripts/` without disturbing legacy test/checkpoint compatibility.
- [x] **Step 2 — Centralize Perturbation Mapping, 10-Axis MS Assay Parsing & Rank-Gauss:** Moved `GENE_CANON_MAP`, `map_perturbation_to_context`, `extract_ms_assay_from_row`, and `extract_ms_assay_by_sample` into `data/biological_context.py` (removing runtime dependency of active `v15` code on legacy `data/quantitative_processing_ingestion.py` and removing duplicate loops in `data/arrow_pool.py` / `data/ms_intensity_pairs.py`); unified Rank-Gauss onto `compute_within_sample_rank_gauss(..., allow_nonpositive=True)` across `data/ms_intensity_pairs.py` and `data/indirect_assay_pairs.py`.
- [x] **Step 3 — Collapse Duplicate Binding/Stability Readout & Delete Dead Maps:** Collapsed 176-LOC single-row `PrestoV8._predict_binding_or_stability` into a thin wrapper calling `_predict_binding_or_stability_batch` (now supporting `override_heads` + vectorized `tm`/`koff`/`kon`), delegated `models/presto_v8.py:_normalize_cell_type` to `data.biological_context.canonicalize_cell_type`, and deleted unused `_HITLIST_BINDING_ENDPOINT_MAP` / `_KO_PERTURBATION_MODES` from `data/arrow_pool.py`.
- [x] **Step 4 — Single-Open `HitlistV2SharedContext` & Unified qMS Bucketing:** Added `HitlistV2SharedContext` (`data/hitlist_v2_loader.py`) so `mhc.parquet`, `samples.parquet`, and the `2.47M`-row `_PrimaryMappingIndex` are opened & indexed **once** and reused across `load_hitlist_v2_release`, `load_hitlist_unified_export`, `load_hitlist_v2_proteome_dict`, `load_hitlist_v2_expression_index`, `IndirectMSIntensitySampler`, `IndirectAssaySampler`, `build_indirect_ms_val_bundle`, `build_indirect_assay_val_bundle`, and `scripts/runplz_presto_v6.py` (eliminating 7× redundant startup loads & re-indexes); eliminated duplicate `w10_qabund_buckets` vs `w11_run_buckets` double-bucketing and double-counted epoch projections on Hitlist 4-table/v2 runs.
- [x] **Step 5 — Parity Tests, Lint/Type Checks, Live `v15` Verification & Clean Commit:** Added exact `<1e-6` single-vs-batched binding/stability parity, centralized `biological_context`/Rank-Gauss, and monkeypatched zero-reopen `HitlistV2SharedContext` parity tests; verified `ruff check`, `ruff format --check`, `ty check --error-on-warning` (`0` issues across all 13 modified files), `160/160` pytest passing across 16 suites, and live `~/.hitlist/releases/v15` single-open verification (`ctx_open=1.68s`, `2.47M` peptide mappings indexed once, `1.05M` val rows + `#243`/`#278` held-out bundles built in `27.55s`, `test_accessed=False`).

---

# 2026-12-27 Homogenized Hitlist `v15` Full-Data Utilization, Unified Routing, Balanced Batching & Biologist-Friendly Naming

Spec: [2026-12-27_homogenized-routing-tcr-and-bio-naming.md](../experiments/agents/claude/plans/2026-12-27_homogenized-routing-tcr-and-bio-naming.md)

- [x] **Step 1 — Update Spec & Live `v15` Coverage Audit:** Verified RPLD point-mutant MHC sequences (`SLA-1*04:01 R156A`, `SLA-1*13:01 F99Y`) vs unmutated deletion (`mylu_b67_01_dmqqpw`), `cell_type` gap (`cell_line_name`/`source_tissue`), silent `wave10`/`wave11` `False` defaults on `v15`, `n_bulk=1` starvation, and OTF decoy `delivery` inheritance.
- [x] **Step 2 — Centralize Assay Routing (`data/assay_routing.py`) & Biological Context (`data/biological_context.py`):** Declarative `AssayRouteSpec` (non-MS TAPBPR FP → MS-free `pmhc_quantity:cell_free_capture`, whole-cell LC-MS capture → endogenous binary `elution_observation`, WT + sequence-verified point-mutant Bat/Swine RPLD → exogenous `delivery="peptide"` `elution_observation` with `#221` deletion guard `4,702` & zero-intensity `4,053` quarantine, semicolon NK heterodimer normalization `KLRC1;KLRD1 → nk_klrc1_klrd1`, subthreshold `t_half == 0.0 h` left-censoring `< 6.0 min`, untyped-MHC guarding across `pmhc_assays`/`receptor_assays`/`quantitative_ms_abundance`), canonical `cell_type` extraction from `cell_line_name`/`source_tissue`, arm-diff centralization (`ms_intensity_pairs.py`), and OTF shared-HNM `delivery` inheritance (`training/on_the_fly_decoys.py`).
- [x] **Step 3 — Unified Single-Chain TCR Specificity & Endolysosomal Protease Routing:** Relaxed `data/modular.py` to `tcr_a or tcr_b`, routed single-chain + paired TCR into unified specificity stream (`data/hitlist_v2_loader.py`, `data/arrow_pool.py`), stratified `compute_v8_tcr_infonce_loss` by chain availability + shared-chain FN masking (`training/train_v8.py`), and dispatched endolysosomal enzymes (`CTSB/D/E/G/K/L/S/V`, `LGMN`) through `endolysosomal_processing_state` in `models/presto_v8.py`.
- [x] **Step 4 — Auto-Enable `v15` Streams, Balance Minibatches & Emit Step-0 Coverage Receipt:** Auto-activated native Hitlist v2 / 4-table streams (`use_wave10_shards`/`use_wave11_shards`/`balanced_wave11_phys`), raised `bulk_proteomics_digests` floor (`1 → 16`), added `--dedup-indirect-raw-streams` (`suppress_raw_yeast`/`suppress_raw_nk`/`suppress_raw_qms`) when `#243`/`#278` are enabled, and added `summarize_batch_input_output_coverage` Step-1 receipt (`scripts/runplz_presto_v6.py`, `data/batch_recipe.py`).
- [x] **Step 5 — Biologist-Friendly Internal Renaming (`models/presto_v8.py`):** Replaced cryptic local tensors & dispatch groups (`z_proc_endo_ctx`, `z_proc_ctx`, `z_ctx`, `q0_out`, `q1_mu`, `ms_det_mu`, `row_pres_mu`, `row_obs_mu`, `g_obs`..`g_tc_endog`, `z_rc`, `z_eff`) in `PrestoV8.forward_batch` with explicit plain-English immunology names and added zero-copy output-dict & `@property` aliases with 100% checkpoint compatibility.
- [x] **Step 6 — Tests, Live `v15` End-to-End Verification, Lint & Type Checks:** Added `tests/test_homogenized_v15_routing_tcr_and_batching.py`; verified `ruff check`, `ruff format --check`, and `ty check --error-on-warning` (`0` issues across all 13 Python files), `157/157` pytest passing across 16 suites, and a live `~/.hitlist/releases/v15` full-data `train_step_v8` smoke test (`18/18` active streams, `2.11M` active contrasts, `75/312` rows with canonical `cell_type`, `4/4` subthreshold `t_half < 6.0 min`, `0` NaNs, **11/11** biological modules receiving strictly positive finite gradients: `binding_head=237.24`, `cytosolic_flank_projector=59.34`, `endolysosomal_flank_projector=22.01`, `cell_emb=0.189`, `pert_prot_proj=1.475`, `pres_interact=29.29`, `ms_backbone=15.16`, `im_phys_head=3.51`, `recog_interact=24.06`, `tcr_attn=6.96`, `readout=91.78`).

**Review:**
- **Three real Step-1 live-`v15` crashes caught and fixed before any GPU spend:** (1) `5,766` subthreshold `t_half == 0.0 h` stability rows (`netmhcstabpan`/`iedb`) would have crashed `log10(0.0)` and are now left-censored `< 6.0 min` matching `corpus_builder.py`; (2) semicolon heterodimer NK receptor tokens (`KLRC1;KLRD1`, `KLRC2;KLRD1`) are now normalized to `pmhc_quantity:nk_klrc1_klrd1` / `nk_klrc2_klrd1`; (3) `1,130,658` untyped-MHC rows across `receptor_assays` (`331.8k`), `pmhc_assays` (`16.7k`), and `quantitative_ms_abundance` (`782k`) are now cleanly quarantined under `untyped_mhc_skipped` instead of crashing MHC-requiring heads.
- **Full `v15` data utilization unlocked:** Recovered `~28.3k` positive Bat + Swine WT + sequence-verified Swine point-mutant (`SLA-1*04:01 R156A`, `SLA-1*13:01 F99Y`) exogenous RPLD binders (`delivery="peptide"` matched on OTF HNM probes) while quarantining `4,702` unmutated MHC deletions (`mylu_b67_01_dmqqpw`) & `4,053` zero-intensity rows; woke up `cell_emb` across `v15` via `cell_line_name`/`source_tissue` canonicalization; auto-enabled all native `v15` streams without legacy `wave10`/`wave11` flags; and note local `~/.hitlist/releases/v15` now includes `200,063` paired VDJdb TCR rows (re-sync to Modal Volume before launching H100!).

---

# 2026-12-27 Paired Comparisons Control-Bug Fix, Arm-B Diffing, `#243` Context Propagation & Held-Out Contrast Eval

Spec: [2026-12-27_paired-comparisons-control-arm-diff-and-eval.md](../experiments/agents/claude/plans/2026-12-27_paired-comparisons-control-arm-diff-and-eval.md)

- [x] **Step 1 — Spec, Sequence Catalog & `ContinuousAssayModulator`:** Added Ensembl Release 110 sequences for `LNPEP` (IRAP, `ENSG00000113441`, `1,025 aa`) & `MTOR` (`ENSG00000198793`, `2,549 aa`), aliases (`IRAP`, `I20S`, `C20S`, `H2-DM`, `H2-O`, `torin`/`torin1`, `dg011a`, `binimetinib`, `loss_of_function:`), and fast zero-`pyensembl` `offline_context_signature` / `is_canonical_cytokine_token` (`data/biology_sequences.json`, `data/biology_sequences.py`); added `incubation_time_min` & explicit `0.0` support (`-3.0`) in `ContinuousAssayModulator` (`models/presto_v8.py`).
- [x] **Step 2 — Fix Bug #1 (`_make_control_observation` & `_map_perturbation_to_context`):** Fixed silent `pert_ctx == ctrl_ctx` zero-delta bug on `1.68M` KO/KD/inhibitor rows (clearing interventions when `control_interventions={}` and emitting explicit `"absent"` entries in `_map_perturbation_to_context`) + added optional `control_enzyme`, `control_preparation`, and `control_mhc` hydration (`training/train_v6.py`, `data/quantitative_processing_ingestion.py`).
- [x] **Step 3 — Arm-A vs. Arm-B Join, Biological Diffing, `SCHEMA_VERSION=5` Compat & Curation Policy:** Added vectorized `_join_contrast_arm_b_columns` + `hap1_b2m_ko` MHC inheritance + `SCHEMA_VERSION=5` `comparison_type`/`comparison_id` + `paired_comparisons.parquet` fallback + `tapasin_dependence_score` quarantine (`data/hitlist_v2_loader.py`); preserved `"targeted_absolute"` on `stopfer_2021_surequant_isomhc` & `tsao_2024_erap_hlae` while keeping ordinal/read-count `enrichment_delta` excluded (`data/hitlist_normalizer.py`); upgraded `build_apc_contrast_pool_from_contrasts` with cached arm-A vs. arm-B biological diffing + offline non-zero-delta invariant (`data/corpus_loader.py`).
- [x] **Step 4 — Fix Bug #2 (`#243` Perturbation Context & Active-Pair Filtering):** Extracted per-sample biological context (`_extract_bio_context_by_sample`), propagated `interventions`/`cytokines`/`components`/`cell_type` into `WithinSampleMSItem` & `_ms_item_to_observation`, and filtered truly identical-context DD arm pairs (`data/ms_intensity_pairs.py`, `training/indirect_ms_intensity.py`).
- [x] **Step 5 — Held-Out Quantitative Contrast Evaluation (`chen_2020_b51_erap1_kd` + v15 val):** Added `evaluate_v8_apc_contrast_suite` (Spearman, Pearson, RMSE, sign accuracy, censored gain-vs-loss AUROC, `frac_nonzero_pred_delta` canary, per-dataset breakdown) in `training/train_v8.py` and wired `apc_contrast_val` from `hl_val.contrasts_table` into `scripts/runplz_presto_v6.py`.
- [x] **Step 6 — Unit Tests, Live `v15` Audit & Repo Gates:** Added `tests/test_paired_comparisons_and_arm_diff.py`; verified `ruff check` + `ruff format --check` + `ty check --error-on-warning` (`0` issues across all 13 Python files), `55/55` pytest passing across 9 suites, and live `~/.hitlist/releases/v15` end-to-end verification (`120,441 → 2,109,088` active non-zero-delta train contrast rows = `17.5×` recovery, `frac_nonzero_pred_delta = 1.0` across all 5 contrast types, `19,281` held-out `chen_2020_b51_erap1_kd` val rows, `#243` active DD arm pairs `215 → 842` with `14,042` identical-context pairs filtered).

**Review:**
- **Active contrast recovery on live `v15`:** `apc_perturbation` `14.2k → ~1.49M`, `proteasome_isoform` `0 → ~344k`, `dm_editing` `0 → ~113k`, `erap_allotype` `0 → ~53.9k`, `cytokine_stimulation` `106.2k → ~106.3k` (dropping `10.7k` mis-mapped `ADPGK` rows); `428,815` zero-delta noise/non-perturbation/B2M-contaminant rows cleanly excluded; live `PrestoV8` backward finite (`ctx_encoder_grad = 38.52`).
- **`#243` DD arm pairs on live `v15`:** Increased active pairs `3.9×` (`215 → 842`: `627` biological perturbations + `143` cross-MHC + `72` cross-MS-protocol) and filtered `14,042` zero-delta identical-context pairs (`gomez_zepeda`, `chong_2018`, etc.).
- **Data-verified decision on `enrichment_delta`:** Live check confirmed `rappazzo_2020` `enrichment_delta` is ordinal selection-round difference `{-1, 0, +1}` (rounds 4 vs 5) and `huisman_2023` is raw read-count difference `[-132, 1941]`, so keeping `enrichment_delta` out of continuous `log2_fc` Tobit regression preserves physical calibration.

---

# 2026-12-27 Pre-Launch Hitlist v2 (`v15`) Runner Wiring, `expression.parquet`, `#243`/`#278` Held-Out Eval & Modal Staging

Spec: [2026-12-27_v15-runner-wiring-staging-and-indirect-eval.md](../experiments/agents/claude/plans/2026-12-27_v15-runner-wiring-staging-and-indirect-eval.md)

- [x] **Step 1 — Branch & Upfront Spec:** Created `feat/v15-runner-proteome-expression-and-indirect-eval` stacked on `#279` (`dc90362a`) and wrote detailed spec after live `v15` audit.
- [x] **Step 2 — Standalone `v15` Proteome, `expression.parquet` & Capture Accounting:** Added Hitlist v2 `proteins.parquet` (`species` + `is_default_background` + species-aware decoy resolution + `by_pid` retention of viral/non-background proteins) and `hl_protected` OTF decoy exclusion (`training/on_the_fly_decoys.py`, `scripts/runplz_presto_v6.py`); wired `expression_profile_id` + zero-RAM on-the-fly parent/decoy `SourceExpressionIndex` lookup + `load_hitlist_v2_expression_index` (`data/arrow_pool.py`, `data/source_expression_enrichment.py`, `training/on_the_fly_decoys.py`, `scripts/runplz_presto_v6.py`); added explicit `deferred_cell_free_capture_or_ordinal` quarantine accounting for `37,086` cell-free capture/ordinal stabilization rows (`data/hitlist_v2_loader.py`); and fixed `hitlist 2.216.0` `HitlistRelease` compatibility (`_read_v2_contrasts` / `_read_v2_fact` bridging `contrasts.parquet` vs `paired_comparisons.parquet`).
- [x] **Step 3 — Leak-Free `#243` & `#278` Held-Out Evaluators, Critical `primary_mu` Routing Fix & Runner Hooks:** Caught and fixed critical `out["row_obs_mu"]` → `out["primary_mu"]` routing bugs in both `#243` (`training/indirect_ms_intensity.py`, Group-3 `elution_quantity:intensity`) and `#278` (`training/indirect_assay_objectives.py`, Group-5 `yeast_display` & `nk_nkg2a/c`, where `row_obs_mu` had given exact `0.0` NKG2A-vs-NKG2C separation & `0.0` `recog_interact` grad!); added deterministic I/L-collapsed `il_holdout_modalities` split alignment across `HitlistV2LoadPolicy`, `load_hitlist_v2_release`, `load_hitlist_unified_export`, and `IndirectAssaySampler`; added `build_indirect_ms_val_bundle` + `evaluate_v8_indirect_ms_suite` and `build_indirect_assay_val_bundle` + `evaluate_indirect_assay_suite` + `evaluate_v8_indirect_assay_suite`; wired both into `scripts/runplz_presto_v6.py` for every eval step on Hitlist v2 releases (including Anchor `I0` with all `#243`/`#278` weights `0.0`).
- [x] **Step 4 — Unit Tests, Live `v15` Smoke Test & Repo Gates:** Added `tests/test_v15_runner_proteome_expression_and_indirect_eval.py`; verified `ruff format --check`, `ruff check`, `ty check --error-on-warning` (`0` issues across all 11 files), `57/57` pytest passing across 7 suites, plus live `~/.hitlist/releases/v15` end-to-end verification (`274,604` proteins / `166` species / `214` expression profiles / `65,762` embargo I/L keys, `0%` IL-peptide train/val overlap across processing/yeast/NK, full `PrestoV8` `#243` + `#278` evaluation finite in `13.4s` CPU).
- [x] **Step 5 — Stage Hitlist `v15` + Embargo Sidecar on Modal Volume & Close Out:** Uploaded all 11 `~/.hitlist/releases/v15` Parquet tables + `manifest.json` + verified `protected_embargo_peptides.json.gz` (`test_accessed=False`, `cls1=53,408`, `cls2=21,729`) to `presto-checkpoints/2026-12-27_hitlist-v15-open-release/` (13/13 remote files verified) and captured lessons in `tasks/lessons.md`.

**Review:**
- **Two real silent bugs caught and fixed before any GPU spend:** (1) `training/indirect_assay_objectives.py` & `training/indirect_ms_intensity.py` previously read `out["row_obs_mu"]` (binary elution logit) instead of `out["primary_mu"]`, which bypassed `recog_interact` completely on NKG2A-vs-NKG2C quads (`p_ia - p_ib == 0.0`) and leaked processing/MS gradients into yeast display; now unit-tested with positive target-module gradients and exact `0.0` leak into `ms_backbone`/`proc_proj`. (2) Live `hitlist 2.216.0` `HitlistRelease` lacks `.contrasts()` and its `.paired_comparisons()` looks for `paired_comparisons.parquet` while `v15` writes `contrasts.parquet`; `_read_v2_contrasts` now resolves both cleanly and is verified against live `hitlist.open_release(~/.hitlist/releases/v15)`.
- **Supplement policy left cleanly toggleable at launch time:** Both `2026-12-27_hitlist-v15-open-release` (standalone `v15`) and `2026-12-25_presto-v14b-uncapped` (optional Jappe `Tm` + NetMHCIIpan-4.3 Class II BA + paired TCR α/β overlay) are staged on `presto-checkpoints`.

---

# 2026-12-26 Wave H Tier-2 (`G1` vs `G3`) & Native Hitlist `2.210.0` 4-Table Direct Adapter

Spec: [2026-12-26_wave-h-tier2-g1-vs-g3-head-to-head.md](../experiments/agents/claude/plans/2026-12-26_wave-h-tier2-g1-vs-g3-head-to-head.md)

- [x] **Turn All 4 Stacked Presto PRs (`#240`, `#238`, `#237`, `#239`) 100% Green in CI:** Fixed all `ty check --error-on-warning` diagnostics repo-wide, declared `scikit-learn` & package data in `pyproject.toml`, restored `mhcseqs data install catalog` in `.github/workflows/ci.yml`, fixed all 54 `mkdocs --strict` link warnings, fixed `scripts/check_wheel.py` & `scripts/workflow_smoke.py`, and verified 16/16 CI checks passing across all 4 PRs (`OPEN (CLEAN)`).
- [x] **Audit Hitlist `2.210.0` `training_export.py` & File Follow-Up Issue (`pirl-unc/hitlist#1733`):** Verified `pirl-unc/hitlist#1730` merged into `hitlist/main` and documented 3 small v1 follow-ups (qualitative binding, bulk digestion enzyme, non-AA TCR clone name separation).
- [x] **Land PR #5 (`#241`, `feat/hitlist-2210-direct-export-adapter` stacked on `#239`):** Direct native Arrow 4-table ingestion (`data/arrow_pool.py`, `data/corpus_loader.py`, `scripts/runplz_presto_v6.py`), Hitlist `2.210.0` + `2.211.0` (`peptide_proforma`, `digestion_enzyme`, `effector_tcr_name`, `qualitative_binding`) support, unit-exact DIA-vs-DDA `log2→log10` & qMS `missing`/`log2` handling, class-separated PMID/peptide embargo sidecar (`471.7 KB`, `test_accessed=False`), pre-staged `v14b` supplemental shards on Modal Volume, prepared dry-run `scripts/launch_wave_h_tier2_head_to_head.py`, and **4/4 CI green** (20/20 across all 5 stacked PRs `#240`/`#238`/`#237`/`#239`/`#241`).
- [x] **Generate, Verify & Forensically Audit Live Hitlist `2.211.0` `training_export` (`25.88M` obs + `4.10M` contrasts):** Built verified lossless export (`hitlist 2.211.0`, `mhcseqs 2.63.0`, `mhcgnomes 3.107.2`, `zero_export_caps=true`, `n_excluded_rows=0`), audited every modality & contrast field, fixed 10+ real-data edge cases (`ms_assay` vocab canonicalization, `presto_canonical_embargo` + `Gallus`/`Canis` exclusion, HGNC `klrc1_klrd1`/`klrc2_klrd1` NK aliases, `aff_li_div` qualitative stratification, lossless C++ Arrow compaction `28+ GB → 3.03 GB` RSS, zero-dict `iter_mhc_bucket_keys` diversity bucketing `60s → 4.75s`), proved `0` validation errors + live `G1`/`G3` `train_step_v8` pass, and pushed `dbaf89c0` to PR `#241`.
- [x] **Stage Verified Export to Modal Volume & Launch Wave H (`H0`–`H3`) on `H100!`:** Uploaded all 17 files (`925 MB` + `protected_embargo_peptides.json.gz`) to `presto-checkpoints/2026-12-26_hitlist-2211-training-export/`, registered `experiments/2026-12-26_1744_antigravity_v9-wave-h-tier2-g1-vs-g3/`, and launched `H0`–`H3` on `NVIDIA H100 80GB HBM3 (79.19 GB)`.
- [x] **Wave H `H0` Parity Gate Audit, Early Stop of `H1`–`H3`, `pirl-unc/hitlist#1771` & Live H100 Micro-Profiler:** `H0 @1500` proved massive Hitlist `2.211` gains (`IC50 I = 98.9%`, `Exp HL I = 88.6%`, `Tm = 147.1%`, `RT = 104.6%`, `IM = 104.0% / RMSE=0.0196`) AND caught 5 regressions (`shared_bank=32` HNM collapse, `0` unalkylated MS rows, `0%`-flank qMS/contrasts shortcut, dropped `presence_delta` APC KOs, `0%`-flank/missing-delivery T-cell). Stopped `H1`–`H3` early, filed `pirl-unc/hitlist#1771`, and profiled `G3`/`G1` on Modal `H100!`.
- [x] **Modular Perf, Fast-HNM & Hitlist Normalizer Refactor** ([spec](../experiments/agents/claude/plans/2026-12-26_modular-h100-perf-hnm-and-hitlist-normalizer.md)):
  - [x] `models/execution_policy.py` + `models/binding_interfaces.py` + `models/presto_v8.py`: `FixedBucketPadder`, static `n_grid`-aligned SDPA padding, `BindingComputePolicy` (`full_chunk` checkpointing + H100 chunk tiers), `V8CompileRegistry` (invariant `readout._core`, compiled `sl_head.xattn_blocks`, and exact $O(\log L)$ parallel log-semiring prefix/suffix scan `MonotoneAlignmentDP` with compiled `LogSemiringMatmul`, `<3.8e-6` fwd / `<1.1e-6` bwd parity).
  - [x] `training/train_v8.py`: Coalesced auxiliary loss phases (`_encode_all` + combined `apc+coreceptor` `forward_batch` + vectorized nested KL on `role_marginals`).
  - [x] `training/on_the_fly_decoys.py`: Length-bucketed bilinear-prefiltered fast hard-negative miner (`bank_size=128`, `prefilter_topk=24`, `every-k=1`) + symmetric `matched_flank_dropout_p` on `elution_quantity:*`.
  - [x] `data/hitlist_normalizer.py` + `data/corpus_loader.py` + `scripts/runplz_presto_v6.py`: Self-retiring `HitlistMSProtocolNormalizer` (`+1.74M` `unalkylated` MS rows), `PeptideFlankHydrator` (`0% → 77.9%` qMS / `73.7%` contrasts flanks), `ContrastCurationPolicy` (`presence_delta` `(value_a, value_b)` recovery `+75k` train rows + B2M contaminant guard), and schema-driven T-cell supplement overlay.
  - [x] Verified `101/101` unit/parity tests, `ruff`, `ty --error-on-warning`, live Hitlist `2.211` smoke test, and live Modal `H100!` before/after micro-profiler (`G3` binding fwd `2.26×` faster `2,837→1,258 ms`, peak VRAM `-15.4 GB` `60.2→44.8 GB`, `G1` `mb=1` `5.07 s/st` vs `9.06 s/st` in Wave H, `0` mid-run Dynamo recompiles across `G3`/`G1`, and `HNM(bank=128, pf=24)` = `1.16–1.50 s` for `1,017` positives).
- [ ] **Launch `H0b` Parity Gate (`1,500 × bs=1024`, `~1.4h`, Modal `H100!`)** & monitor through completion.
- [ ] **PR `#242` (`feat/hitlist-v2-open-release-adapter`):** Native `hitlist.open_release(path)` pure-PyArrow loader (`data/hitlist_v2_loader.py`) on `~/.hitlist/releases/v15` (`41.0M` rows, `677 MB`) with DDA `empirical_run_min` vs `reported_lloq` routing, `77.1%` MS deduplication, `is_predicted_restriction` & `SCHEMA_VERSION=3` metadata hygiene, and `shapiro_2025_hap1` + T-cell `delivery_mode` native support.
- [ ] **PR `#243` (`feat/indirect-ms-intensity-objectives`):** Five modular, independently ablatable indirect MS intensity objectives (`data/ms_intensity_pairs.py`, `training/indirect_ms_intensity.py`): (1) within-sample same-protein pairs (bulk flyability + MHC presentation+flyability), (2) deadband Bradley-Terry ranking + Huber log-ratio, (3) within-sample Rank-Gauss normal scores, (4) same-peptide cross-arm & 2×2 double-differences, and (5) detected vs. below-LoD asymmetric margin pairs (`reported_lloq` vs `empirical_run_min`).

---

# 2026-12-25 Master Roadmap: Streamlined Hitlist↔Presto Data Contract, Batch Diversity, Full-H100 Throughput, and Frontier Binding Interfaces ([presto#235](https://github.com/pirl-unc/presto/issues/235))

Spec: [2026-12-25_streamlined-data-h100-and-frontier-binding-roadmap.md](../experiments/agents/claude/plans/2026-12-25_streamlined-data-h100-and-frontier-binding-roadmap.md)

- [x] **Wave 0 — Upfront Spec, Cross-Repo Issue Registration & Wave F Reflection:** Audited entire Hitlist↔Presto ingestion, batch sampling, negative generation, H100 kernel dispatch, and binding interface; filed 3 upstream issues on `pirl-unc/hitlist` ([#1723](https://github.com/pirl-unc/hitlist/issues/1723)–[#1725](https://github.com/pirl-unc/hitlist/issues/1725)) + 1 master roadmap ([#235](https://github.com/pirl-unc/presto/issues/235)) and 11 wave sub-issues ([#224](https://github.com/pirl-unc/presto/issues/224)–[#234](https://github.com/pirl-unc/presto/issues/234)) on `pirl-unc/presto`; analyzed Wave F early-stop forensics and updated the roadmap spec + `tasks/lessons.md` with 5 actionable refinements (confirming `#224`/`#230` allele-loop dominance, `#228` rare-allele/`Pig` decay, small-pool T-cell over-epoching guard, `thermodynamic_half_life_anchor` for `L_15M` `Clean HL II`, and openness-gated `pres_ctx_mod` for `ko_cls2_b2m_spared`/`ko_cls2_hladoa_lift`).
- [x] **Wave 1 (Presto, `#225` + `#227`) — Streamlined Lossless Corpus Loader & Plain-English `StratifiedCyclicPool`/`BatchRecipe`:** Removed Wave 11 20k/30k/max_obs build caps (`scripts/build_wave11_dia_dda_intensity.py`), wired `untyped_elution_ms` (`605,982` rows + fixed `untyped_mhc_ms_observation` routing through processing + MS detectability in `models/presto_v8.py`), enforced fail-fast 100% shard accounting & complete length-partition conservation (`<=14` vs `>=15`) in `data/corpus_loader.py` / `data/arrow_pool.py`, added canonical Hitlist 4-table unified-export reader (`observations`/`mhc_catalog`/`proteomes`/`contrasts` + `manifest.json`), and unified all pools & pair samplers onto plain-English `StratifiedCyclicPool` + `BatchRecipe` (`data/batch_recipe.py`). *(Upstream Hitlist PRs `#1723`–`#1725` live in `/Users/iskander/code/hitlist`, outside this workspace.)*
- [x] **Wave 2 (Presto, `#228` + `#229` + `#226`) — Batch Diversity & Negative-Generation Bugfixes (#4–#8):** Enabled calibration-safe exogenous cyclic stratification (`stratum_temperature=0.70`) by default with exogenous-only guard (`BatchStreamConfig`), fixed `SyntheticNegativeLayerer` full `unique_mhc_catalog()` init (`training/synthetic_negatives.py`), balanced & scaled `CausalCrossEndpointNegativeGenerator` across `{class1_quant, class2_quant, unstable_hl, qual}` (`training/causal_negatives.py`), upgraded `AlleleSwapPool` to full-corpus positive exclusion + per-allele capped reservoir (`training/allele_swap.py`), rebalanced stream fractions + `k_uniform: 8 → 4` decoy ratio, and emitted Step-0 projected epoch tables (with small-pool over-epoch warnings).
- [x] **Wave 3 (Presto, `#224` + `#230` + `#231`) — Full-H100 Occupancy & Throughput Engine (#9–#12):** Eliminated all serial `for al_i in range(n_al)` Python loops & `.bincount().cpu().tolist()` sync stalls inside `_SlidingRegisterBindingHead` & `_DirectPocketBilinearModule` (`models/presto_v8.py`), unified shared `_encode_all` encoding + one bulk metric sync in `train_step_v8` (`training/train_v8.py`), added `torch.compile` submodule support with `_orig_mod.`-stripped checkpoint key parity (`clean_v8_state_dict`, `compile_v8_submodules`), raised AIMD `target_low` (`0.65 → 0.78`, `target_high=0.88`, `max_cap=16384` in `training/train_v6.py`), added block-sorted ZSTD `materialize_many_sorted()`, and added `"output"` to `_REPO_EXCLUDES`.
- [x] **Wave 4 (Presto, `#232` + `#234` + `#233`) — Binding-Interface Fixes, Frontier Architectures (`G1`–`G4`) & Stage-3/Stability Refinements:** Implemented `models/binding_interfaces.py` + wired all 4 new `VALID_Q0_ARCHS` in `models/presto_v8.py`: `G1` (`sliding_softpocket_fixed`: `p_coords` fix + RoPE + openness-gated dual-terminus + global AdaLN + PFR↔MHC rim attention), `G2` (`sliding_bidirectional`: multi-round bidirectional induced-fit + 4-role occupancy feedback), `G3` (`pairformer_monotone_dp`: iterative Pairformer + explicit `L×K` pair track + exact log-space Forward-Backward 13-state Monotone Alignment DP + `role_marginals`/`top_roles` + TCR bulge routing + PDB contact loss), `G4` (`pairformer_sinkhorn`: Pairformer + unconstrained Sinkhorn), plus openness-gated `pres_ctx_mod_open` (`ko_cls2_b2m_spared`), and prepared dry-run `scripts/launch_wave_g_binding_screen.py` (**zero training runs launched**).
- [x] **Deep Real-`v14` Audit & Hardening Pass (Zero Remote Training):** Audited all Waves 1–4 code against live Hitlist `v14` shards (`21/21` parquet accounting verified) and 25-step CPU mini-training across `G0`–`G4`, catching and fixing 14 subtle bugs before any GPU spend: (1) `EMA` + `torch.compile` (`_orig_mod.`) `KeyError` on `--auto-resume` (`training/modular_controls.py`, `scripts/runplz_presto_v6.py`); (2) native Arrow `study_id` grouping (`1.3 ms` vs 606k JSON parses) + batch-wide shared-pool `materialize_many_sorted` in `StratifiedCyclicPool` & `SqrtStratifiedSampler` (`data/arrow_pool.py`, `data/batch_recipe.py`); (3) remaining `.item()` CUDA syncs in `models/presto_v8.py` & `training/train_v8.py`; (4) BF16 zero-dead-param init (`0` dead params on `G3`/`G4`), dead legacy PFR module removal on `G1`/`G2`, length-bucketed + chunked Pairformer gradient checkpointing (`<1e-4` FP32 parity), and `G3`/`G4` length-invariant `boltzmann_fe`; (5) Class II `untyped_mhc_ms_observation` routing into `proc_proj_endo`, openness-gated `hl_kd_center_open`, `(mhc_class, dataset_id, target)` APC stratification, and `BatchStreamConfig.max_target_epochs` auto-capping (`20` epochs stability / `15` epochs T-cell); (6) `initialize_v8_structural_priors` sequence-only `±u_x` hidden-unit conditioning + smooth `8*tanh(raw/8)` `kappa` bounds fixing Step-1 `groove_geom_mlp` Adam explosion; and (7) `_hard_deadzone_open_gate` (`clamp((open-0.15)/0.70, 0, 1)`) eliminating scale-invariant Adam's `0.001` softmax-tail sign leak onto Class II (`dB2M(I/II) = -1.91..-3.62 / -0.11..+0.40`, `open(I/II) = 0.02..0.05 / 0.99..1.00` across 5/5 arms on real `v14`).
- [x] **Wave G Tier-1 Fast Screen (`G0`–`G4`, `1,500` steps × `bs=1024` on Modal `H100!`, commits `10595787` / `f0357a3f`):** All 5 arms completed Step `1,500` (`0` active Modal apps, `$72.91` total); harvested all 5 checkpoints + logs, dumped `0.53 MB` per-example `val_predictions.npz` archives, ran PDB (`n=151`) + VAL (`n=244`) register accuracy, 4,000-resample paired bootstraps, and forensics, and closed out `README.md`, `experiments/experiment_log.md`, and `tasks/lessons.md`. **`G1` (`sliding_softpocket_fixed`) hit an all-time pure `96.5%` All-14 record + `11/11` causality** (`107.3%/100.0%` `1:999 I/II`, `CD8+ +1.9 pp*`, `CD4+ +4.0 pp*`, `90.0% DRB3/4/5` registers); **`G0` set an all-time pure `77.3%` `IC50 II` record (`+4.6 pp*` vs `E6`)**; **`G3` (`pairformer_monotone_dp`, zero hard-coded 9-mer slicing) surged `+18.6 pp` (`69.4% → 88.0%`), took `#1` on `1:99 II` (`86.5%`), `Clean HL II` (`138.1%`), `Pig` (`101.1%`), `RT` (`102.1%`), `11/11` causality, and `90.2% DRB1` / `88.5%` VAL registers, proving `+42.3 pp* 1:99 II` / `+11.6 pp* IC50 II` / `+30.3 pp VAL reg` over `G4` Sinkhorn** (cleanly falsifying `G4`). Promoted **`G1` + `G3`** to Tier-2 (`4k–6k` × `bs=2048` on uncapped `v14b` `15.13M` rows + live-benchmarked `shared_bank32 + every-k=4 + torch.compile`). *(Upstream Hitlist PRs `hitlist#1723`–`#1725` remain pending in `/Users/iskander/code/hitlist`.)*
- [x] **Presto `0.1.25`, Uncapped `v14b` Staging (`15.13M` rows), Columnar Arrow Vectorization & 4 Stacked GitHub PRs (`#240`, `#238`, `#237`, `#239`):** Built and verified uncapped `v14b` (`+6.64M` new real observations, `20/20` shard accounting, `100%` 10-axis `ms_assay` on `395k` APC rows), landed `_ColumnarArrowRowStore` + `11.4×` faster non-`asdict()` serialization + `40×` faster `_s()` + $O(K^2)\to O(1)$ `bulk_proteomics` + opt-in `SourceExpressionIndex` + live-H100-benchmarked `shared_bank32 + every-k=4` (`10.3–11.9×`) & `torch.compile` (`1.414×` on `G3` + PyTorch 2.9 Dynamo `direct_bilinear.out_proj` fix), bumped `presto` to `0.1.25`, and opened 4 cleanly stacked PRs above `#220`.

**Review (Presto Waves 1–4 Verification):**
- Verified all 17 created/modified Wave 1–4 files pass `ruff format --check`, `ruff check`, and `ty check --error-on-warning` with zero errors/warnings.
- Verified `212/212` pytest passing across all 3 new Wave 1–4 suites (`test_wave1_wave2_lossless_and_diversity.py`, `test_wave3_h100_throughput_engine.py`, `test_wave4_frontier_binding_interfaces.py`) + 25 existing regression suites (`test_v50_biophysics_and_causal_negatives.py`, `test_allele_swap_and_staged_tcell.py`, `test_synthetic_negative_layering.py`, `test_packaging.py`, `test_test_quality.py`, `test_presto_v8.py`, `test_wave_a/b/d/f`, `test_v9_*`, `test_v14_*`, `test_processing_outputs_and_builders.py`, etc.).
- Confirmed `scripts/launch_wave_g_binding_screen.py` dry-run prints all 5 valid `G0`–`G4` commands with 100% CLI flag parity against `scripts/runplz_presto_v6.py` (`main` & `run_presto_v6`). Zero GPU runs launched.

---

# 2026-12-25 Wave F: `v14` 4-Winner Hero Synthesis, Uncapped Cyclic Full-Data Engine & `L_15M` Scaling (`F1`–`F4`)

Spec: [2026-12-25_wave-f-v14-hero-full-data-and-scale.md](../experiments/agents/claude/plans/2026-12-25_wave-f-v14-hero-full-data-and-scale.md)

- [x] **Step 1 — Data-Coverage Audit & Upfront Spec:** Audited exact row & unique-peptide counts across all `10.64M` Hitlist `v14` rows (`hitlist 2.205.0`), quantifying `3.07M` dropped rows under legacy `v8_max_1200k` caps and exact per-pool epoch coverage at `4k × 512` vs `6k × 1024` cyclic; wrote Wave F spec.
- [x] **Step 2 — Full-Data Engine Upgrades (`data/arrow_pool.py`, `training/class2_core_bootstrap.py`, `scripts/runplz_presto_v6.py`):** Added `CyclicDeckRegistry` + `SqrtStratifiedSampler(..., cyclic=True)`, `--pool-cap-mode uncapped`, `--cyclic-epoch-sampling`, `--scale-aux-with-batch-size`, and raised Modal `timeout=86400` / `min_memory=24`.
- [x] **Step 3 — Unit Tests, Lint & Type Check (`tests/test_wave_f_uncapped_cyclic_sampling.py`):** Verified `100%` unique coverage before repeat, wrap-around reshuffle, cyclic `SqrtStratifiedSampler`, `sample_class2_curriculum`, `resolve_pool_cap_limits("uncapped")`, and `compute_aux_batch_scale` (`13/13` pytest, `ruff`, `ty --error-on-warning` clean).
- [x] **Step 4 — Commit, Register & Launch `F1`–`F4` on Modal `H100!`:** Committed `f4ec1ff2`, launched all 4 arms detached (`F1` `ap-LbmwaeBpqdtYy6hpF1hoKh`, `F2` `ap-6ZPNJpTd4W1MaQQocpAc8P`, `F3` `ap-GRwIMMjXklj7WdYkH6cA9M`, `F4` `ap-naW2bf9jh496wUJxyTfTvo`), verified live H100 startup, and froze `reproduce/launch.json`.
- [x] **Step 5 — Intentionally Stop Wave F After Matched Step `1,000`–`2,500` & Close Out:** Cleanly terminated all 4 Modal apps (`0` active containers, cancelled cron `task-9070`, total spend `~$47` saving `~$115`), harvested final `telemetry.jsonl`/`val_trajectory.jsonl` (`F1` `2,525`, `F2` `1,700`, `F3` `1,650`, `F4` `1,175`), generated `summary_wave_f_early_stop.{json,csv}`, and closed out `README.md` + `experiments/experiment_log.md` (`F1` @2.5k `90.2%` Mean6 / `94.5%` 1:99 I / `157.7%` Jappe Tm; `F2 vs F1` `+2.7 pp` @1k / `+1.3 pp` @1.5k; `F3` @1.5k **`106.8%` IC50 I record** / `92.3%` 1:99 II / `83.6%` Exp HL I; `F4` @1k **`71.3%` IC50 II** / `90.9%` 1:99 I / `151.5%` Tm). Now pivoting directly to [#235](https://github.com/pirl-unc/presto/issues/235) Waves 1–4.

---

# 2026-12-25 `v14` Unified Corpus (Hitlist `2.205` + Builder Recoveries + Expanded Stability Val) & Wave E (`D2`/`D3`/`D5` Trait Decomposition & Synthesis)

Spec: [2026-12-25_v14-corpus-and-wave-e-d2-d3-d5.md](../experiments/agents/claude/plans/2026-12-25_v14-corpus-and-wave-e-d2-d3-d5.md)

- [x] **Step 1 — Upfront Spec:** Audited `hitlist 2.204+2.205` (`#1708` `+71k` NetMHCIIpan-4.3 BA, `#1718` `PMID 22394599` inverted-sign `t1/2_on` affecting `83.1%` of `v13` Class II stability train & `11/28` VAL, `#1709` Jappe 2020 `Tm`/`t1/2` + `±HLA-DM` pairs, `#1243` unit-QC), mapped exact flag deltas across `D2`/`D3`/`D5`, and wrote 6-arm factorial Wave E spec.
- [x] **Step 2 — `v14` Corpus Builder & Stability Quarantine (`data/corpus_builder.py`, `data/build_v12_unified_corpus.py`, `training/train_v6.py`):** Wired in-memory `hitlist>=2.205` enrichment, hard-skipped `non_pmhc_stability_target_excluded` (`#1718`/`#1223`), propagated `±HLA-DM`/`pH`/`T`/`unit_review_status` (`#1242`/`#1243`), added streaming row-group `--extra-embargo-panel` zero-leakage filtering, and extended `is_unit_suspect_stability_row` to `#1243` `half_life`/`koff` (`7a184661`, `7767dc5b`, `f84173c6`).
- [x] **Step 3 — Bounded TCR Core & Clean Stability Telemetry (`models/presto_v8.py`, `training/train_v8.py`, `scripts/runplz_presto_v6.py`):** Added `--recog-pep-surface-bound` (`0.5 * tanh` + `tcell_mod_l2` penalty on `recog_pep_proj`/`recog_pep_aa_emb`) + `half_life_class_ii_clean17` & automatic `expanded_stability_val.parquet` eval in `evaluate_v6_suites` (`7a184661`).
- [x] **Step 4 — Unit Tests, Lint, Type Check & Clean Commit (`tests/test_v14_corpus_and_recog_bound.py`):** Verified all `v14` ingestion/exclusion/embargo & bounded TCR surface invariants (`17/17` pytest, `ruff`, `ty --error-on-warning` clean).
- [x] **Step 5 — Carve Expanded Stability Val Panel, Compile `2026-12-25_presto-v14-unified` & Upload to Modal:** Carved 8-mer-disjoint `expanded_stability_val.parquet` (`1,214` clean Class I `half_life` + `400` Jappe 2020 `Tm` = `1,614` rows), compiled `2026-12-25_presto-v14-unified` (`test_accessed=False`, `0` `PMID 22394599`, `0` expanded-val leaks, `+47,936` embargo-clean NetMHCIIpan-4.3 Class II BA `63.3k→111.2k`, `+2,201` Jappe `Tm`, `842,312` yeast/`±HLA-DM`, `64,554` grounded processing, `145,014` Wave 11 / Pig SLA), and uploaded to Modal `presto-checkpoints/2026-12-25_presto-v14-unified`.
- [x] **Step 6 — Register & Launch 6-Arm Wave E (`E1`–`E6`, `3,000` steps on Modal `H100!`):** Launched `E1` (`ap-B9gp6lxtDNOuLl1OvcRCDc`), `E2` (`ap-xDZG6wTgD9b5Jkb2V3Cfuv`), `E3` (`ap-EHXV7ETw2MRbCxvA9s1ix9`), `E4` (`ap-SgwIVQpfG1BkrgLUltzau0`), `E5` (`ap-c0tiJEsSl3kNRce6T3BBLo`), `E6` (`ap-G3uDVZ0iYZIXUvlLMHlVgG`) on `NVIDIA H100 80GB HBM3` with `--auto-resume` and froze `reproduce/launch.json`.
- [x] **Step 7 — Verify Live H100 Startup & Schedule Monitor Cron:** Confirmed all 6 arms live on `H100!` (`E1` Step 225+, `E2` 100+, `E3` 125+, `E4` 50+, `E5` 1+, `E6` loading) and scheduled hourly check-in monitor.
- [x] **Step 8 — Pin External Stability SoTA, Harvest All 6 Arms, Paired Bootstraps, Forensics, Registry Closeout & Visually Verified 5-Page PDF Report:** Pinned `NetMHCstabpan 1.0` + `NetMHCpan 4.2` (`100%` coverage on `n=1,214` `Exp HL`, `n=354` OOS non-Rasmussen, `n=400` OOS `Jappe Tm`) & `NetMHCIIpan 4.3` (`n=17` `Clean HL II`) (`verified_external_sota_v14_stability_2026-12-25.json`); harvested all 6 finished `3,000`-step `H100!` arms (`0` active Modal apps, `$14.69–$21.96/arm`); dumped `val_predictions.npz` (`0.52–0.53 MB` incl. `1,614` expanded stability rows) + PDB/VAL register accuracy + `4,000`-resample paired bootstrap 95% CIs + forensics; closed out `README.md`, `experiments/experiment_log.md`, `tasks/lessons.md`, and `#223`; and compiled + visually verified all 5 pages of `experiments/reports/presto_v9_wave_e_v14_report_2026-12-25.{pdf,md}` (`E6` `94.7%` All-14 / `104.7%` IC50 I / `107.5%/100.0%` 1:999 I/II / `103.3%` OOS non-Rasmussen HL; `E1` `76.3%` IC50 II `[+5.4 pp*]`; `E3` `97.3%` CD8+ `[+5.0 pp*]` / `101.5%` CD4+; `E2` `157.0%` OOS Jappe Tm / `+94.2%` Clean HL II).

**Review:** Wave E resolved every `D2`/`D3`/`D5` design trade-off with statistically significant paired bootstraps (`p < 0.05`) and unlocked the exact unconfounded **`v14` Tier-3 Hero recipe** (`Hitlist v14` + `D3` simpler binding `tobit=0.50, rank=16` + `aff_fluor_open_bound=0.50` + `recog_supply_anchor` ONLY + Unified FAMO + Gentle WSD `3.5e-4, decay=0.35`).

---

# 2026-12-24 Builder Recovery, Structured Species/APC/Assay Context Tagging & Upgraded Processing Outputs

Spec: [2026-12-24_builder-recovery-and-processing-outputs.md](../experiments/agents/claude/plans/2026-12-24_builder-recovery-and-processing-outputs.md)

- [x] **Step 1 — Upfront Spec & Audit:** Verified exact root causes across Hitlist `v13` (`processing_assays.parquet`, `quantitative_ms.parquet`), `data/build_wave10_holistic_hitlist.py`, `data/quantitative_processing_ingestion.py`, `scripts/build_wave11_dia_dda_intensity.py`, and `models/presto_v8.py`, and wrote spec.
- [x] **Step 2 — Canonical MHC Resolution, Schema & Enzyme Aliases (`data/modular.py`, `data/ectodomain.py`, `data/biology_sequences.py`, `data/build_wave9_q1_and_species.py`):** Registered explicit `"tap_transport"` & `"tap_ic50"` endpoints, added auditable 1-field/monomorphic/H2-heterodimer `resolve_mhc` fallback, and preserved exact MEROPS endolysosomal protease identities (`CTSB/D/E/G/K/L/S`, `LGMN`).
- [x] **Step 3 — Builder Recovery & Structured Species/APC/Assay Context Tagging (`data/build_wave10_holistic_hitlist.py`, `data/quantitative_processing_ingestion.py`, `scripts/build_wave11_dia_dda_intensity.py`):** Recovered Peters 2003 continuous TAP `IC50` alongside DeepTAP, populated `species`/`components`/`processing_pathways`/`preparation`/`assay_method` & `cut_boundary` on all processing & yeast rows, restricted `#221` guard to sequence-altering MHC deletions only (recovering `~802k` continuous MHC-I/II yeast & `±HLA-DM` rows), and recovered `motz_2022_pig_sla_class1` + typed Wave 11 quantitative MS rows.
- [x] **Step 4 — Split N-/C-Term Boundary Cleavage, Quantitative `tap_ic50` & Full Processing Panel (`models/presto_v8.py`, `training/train_v6.py`, `training/train_v8.py`, `training/v6_release_gates.py`):** Added checkpoint-safe N-/C-term boundary heads (`proc_n_boundary_proj`, `proc_c_boundary_proj`), `tap_ic50` Tobit + ranking supervision, strictly MHC-free & MS-free `endogenous_processing_score`, legacy 30-head Wave C/D checkpoint backward compatibility, and full plain-English `predict_panel()["processing"]` outputs (subsuming Pepsickle, ERAMer, DeepTAP, and MHCflurry `AP`).
- [x] **Step 5 — Non-Destructive Local `v13` Recovery Verification:** Dry-ran against `/Users/iskander/.hitlist/training_corpus/v13/` into `/tmp/presto_builder_verify/` (zero mutation to live Wave D shards): recovered `wave10_q1_processing_full` `60,888 → 64,803` (`+511` Peters 2003 `tap_ic50`, `727` `tap_transport`, 9 distinct MEROPS proteases, 100% species/APC/pathway/assay tagging & `cut_boundary`), `wave10_yeast_continuous` `71,805 → 844,816` (`+773,011` rows across 33 arms incl. `±HLA-DM` & DP/DQ/DR/HLA-I, keeping `#221` `4,702`-row `mylu_b67_01_dmqqpw` guard), and `+52,802` Wave 11 / `motz_2022_pig_sla_class1` (`8/8` Pig SLA alleles) rows.
- [x] **Step 6 — Unit Tests, Lint & Type Check:** Added `tests/test_processing_outputs_and_builders.py` (covering Peters+DeepTAP preservation, species/APC/assay tagging, yeast `±HLA-DM` + `#221` guard, 1-field SLA/HLA-E/H2 resolution, split boundary gradients, strict MHC/MS-free processing invariance, and legacy 30-head Wave C/D checkpoint loading with `<1e-6` drift); passed `ruff format --check`, `ruff check`, `ty check --error-on-warning`, and `66/66` `pytest`.

---

# 2026-12-24 Broad Cleanup & Multi-Wave Fix Campaign (Tracking Issue [#223](https://github.com/pirl-unc/presto/issues/223))

Spec: [2026-12-24_v9-broad-cleanup-and-fix-waves.md](../experiments/agents/claude/plans/2026-12-24_v9-broad-cleanup-and-fix-waves.md)

- [x] **Step 1 — Tracking Issue & Upfront Spec:** Quantified flank-missingness shortcut canary on `P3`/`T3`/`T4` (`Phys +0.38` to `+1.00`, `Pres +0.21` to `+0.80` purely from removing flanks), created master GitHub tracking issue [#223](https://github.com/pirl-unc/presto/issues/223), and wrote 4-wave spec (`Wave A`–`Wave D`).
- [x] **Step 2 — Wave A (Zero-Leakage Flank Hygiene & Honest Cross-Species/Part-B Eval):** Mirrored unmapped parent flank missingness onto all uniform/same-protein/hard decoys (preserving genuine annotated protein termini per `#179`, clearing copied `candidate_junctions`), added matched symmetric parent+decoy flank dropout (`flank_dropout_p`), upgraded `evaluate_cross_species_suite` to headline matched zero-flank when `flank_rate_gap > 0.02`, added `Part B` zero-flank `1:99` diagnostic + Gate 4 `flank_missingness_shortcut` canary & causality check, verified via `tests/test_wave_a_flank_leakage_hygiene.py`.
- [x] **Step 3 — Wave B (Binding Register Free-Energy Cleanup & Plain-English API):** Replaced cryptic `boltzmann_*` booleans with explicit `register_free_energy_mode` (`"occupancy_weighted_pocket_energy"` default, deprecation warnings on retired `"frozen_steric_free_energy"` & `use_lean_aligned_encoder`), added plain-English config/CLI/summary aliases (`PrestoV8Config.from_plain_english`, `HalfLife_I`, `half_life_class_ii`, `cross_species_zero_flank_mean_auroc`), preserved 100% lossless legacy checkpoint round-trips, verified via `tests/test_wave_b_register_mode_and_clean_config.py`.
- [x] **Step 4 — Verification & Clean Commit (`Waves A & B`):** Passed `ruff check`, `ruff format --check`, `ty check --error-on-warning`, and `43/43` pytest across 10 suites (`test_wave_a`, `test_wave_b`, `test_on_the_fly_elution_decoys`, `test_v6_v4_codex_gates`, `test_sota_scoreboard`, and all V9 suites), committed as `31778485`.
- [x] **Step 4b — Streamlined Architecture Variant (`C5_streamlined`, `GrooveSurfaceTransformer`):** Replaced raw 4-layer full-length MHC encoding + `groove_cross_sa` + duplicate `Q5RimEncoder` residue embeddings + dead `enable_identity_heads` with ONE unified 2-layer contextual 100-slot `GrooveSurfaceTransformer` (`0:87` binding + `87:100` TCR/KIR rim) + compact 2L Peptide/TCR encoder + $O(L)$ `ProteinPoolCNN` aux (`11.13M` vs `12.32M`, `-1.19M` / `-9.6%` params); verified cross-chain contextual attention, `0.0` upstream detach leak, `<1e-5` panel parity, strict checkpoint round-trip, all aux losses, `ruff`, `ty`, and `16/16` pytest (`tests/test_streamlined_groove_surface.py`).
- [x] **Step 5 — Wave C (`C1`–`C5`, 5-Arm 3,000-Step Clean Pure Synthesis + Streamlined Variant on Modal `H100!`):** All 5 arms completed Step `3,000` (`0` active Modal apps, cron cancelled), verified Wave A zero-leakage flank hygiene (`flank_delta = 0.0008..0.0395`) & Wave B bounded groove closure (`A02 κ_n = 13.0–21.3` on `C1`–`C4`), pinned external SoTA references for Cross-Species & `Half-Life (II)` (`verified_external_sota_xsp_hlii_2026-12-24.json`), dumped `0.51 MB` per-example `val_predictions.npz` archives + paired bootstrap 95% CIs + PDB/VAL register accuracy (`C1` `93.3% Mean6` / `100.0% 1:999 II`, `C4` `90.6%` VAL reg / `85.6% CD8+`), pinpointed exact root causes for Stability-vs-IC50 and `CD8+` cytotoxicity delivery cliff, and closed out `README.md`, `experiments/experiment_log.md`, and `#223`.
- [x] **Step 6 — Wave D (`D1`–`D5`, 5-Arm Diversified 4,000-Step Champions Batch on Modal `H100!`):** All 5 arms completed Step `4,000` (`0` active Modal apps, cron cancelled, `~$23–$27/arm`), harvested all 5 checkpoints + logs, ran PDB+VAL register accuracy (`D3` `95.5% ±1` / `90.2%` exact pure record), dumped `0.51 MB` per-example `val_predictions.npz` archives + paired bootstrap 95% CIs + Stability/`CD8+`/Class-II forensics (`D2` `91.8%` Final / `93.1%` Med3 Mean6 / `94.6%` All-14 / `129.7%` HL I; `D5` `103.1%` IC50 I / `73.7%` IC50 II / `90.9%` Final `92.0%` Med3 CD8+ `[+5.3 pp p<0.001]` curing the cytotoxicity delivery cliff `34×`; `D4` `82.7%` 1:99 II / `112.9%` Chicken / `corr(hl,-kd)=0.773`), closed out `README.md`, `experiments/experiment_log.md`, `#223`, and generated visually verified 6-page PDF + Markdown report (`experiments/reports/presto_v9_wave_c_d_report_2026-12-24.{pdf,md}`).

---

# 2026-12-24 Tier-2 `Detailed` (`4 × 3,000` Steps, Modal `H100!`): Pure Synthesis, Class II IC50 Gradient-Flow & Open-Groove Physics (`T1`–`T4`)

Spec: [2026-12-24_v9-tier2-3k-pure-ic50ii-and-open-physics.md](../experiments/agents/claude/plans/2026-12-24_v9-tier2-3k-pure-ic50ii-and-open-physics.md)

- [x] **Step 1 — Close Out `P1`–`P4` Fast Screen:** Harvested all 4 Modal `H100!` arms (zero stray apps, cron cancelled), ran PDB + unseen VAL register accuracy, dumped `0.51 MB` per-example `val_predictions.npz` archives, ran 4,000-resample paired bootstraps (`P3 - P1` `IC50 II p=0.0045`, `P3 - R7` `p=0.0005`, `P4 - P3` `p=0.016`, `P2 - P1` `IC50 I p<0.0005`), updated `README.md`, `experiments/experiment_log.md`, and `tasks/lessons.md`.
- [x] **Step 2 — Implement Tier-2 Upgrades (`models/presto_v8.py`, `data/arrow_pool.py`, `training/train_v8.py`, `scripts/runplz_presto_v6.py`):** Added `boltzmann_detached_geom`, open-groove-only `binder_reg_entropy_open_only`, `split_affinity_by_class` + `tobit_beta_nll`, zero-RAM `ArrowQuantAlleleDiffSampler` + `SqrtStratifiedSampler.sample_blocks`, openness-gated `direct_pocket_bilinear` (`rank=32` + zero-at-overhang-0 direct PFR energy), and openness-gated `half_life_fluor` (`topology_gated_stab_offset`).
- [x] **Step 3 — Unit Tests, Parity, Lint & Type Check (`tests/test_v9_tier2_ic50ii_and_open_physics.py`):** Verified `40/40` pytest across 8 V9 test suites, `ruff check`, `ruff format --check`, and `ty check --error-on-warning` clean.
- [x] **Step 4 — Register & Launch `4 × 3,000`-Step Tier-2 Ladder (`T1`–`T4`) on Modal `H100!`:** All 4 arms launched from `1d18f2f9` (`T1`: `ap-w4gd3FDrAXqvREqS1tTlTs` `3.48 s/step` @150 / `25.6 GB`, `T2`: `ap-LxYg3WvceERGR9YPYUyniJ` `4.19 s/step` @75 / `26.7 GB`, `T3`: `ap-38t18TNkGTWnmUHDxuQCMc` `5.11 s/step` @25 / `25.2 GB`, `T4`: `ap-3gHJ4tegh4EL72tBTLrMWt` `12.32M` / `31,619` Cls II cross-allele pairs indexed), `launch.json` updated, and hourly harvest cron active.
- [x] **Step 5 — Harvest & Close Out `T1`–`T4` at Step `3,000` + Full 8-Page Campaign Visual Atlas:** Harvested all 4 Modal `H100!` checkpoints (`0` active apps, cron cancelled), ran PDB + unseen VAL register accuracy (`T1` `89.8%` pure record), dumped `0.51 MB` per-example `val_predictions.npz` archives + 4,000-resample paired bootstraps (`T4 − T3` `IC50 II +0.1502`, `p<0.0001`; `T4` `Δρ = 0.4968` beating distilled `R4`; `T4` autonomously discovered Class II `P1/P4/P9` anchors), diagnosed & retired `boltzmann_detached_geom` (`κ_n → 278–460` / `0.0` smoking gun), built & visually verified 8-page PDF [presto_v9_everything_plots_2026-12-24.pdf](../experiments/reports/presto_v9_everything_plots_2026-12-24.pdf), and closed out `README.md`, `experiments/experiment_log.md`, and `tasks/lessons.md`.

---

# 2026-12-23 Plain-English V9 Naming Hygiene & Pure-Track Register/Lean-Encoder Screen (`P1`–`P4`)

Spec: [2026-12-23_v9-clean-naming-and-pure-register-screen.md](../experiments/agents/claude/plans/2026-12-23_v9-clean-naming-and-pure-register-screen.md)

- [x] **Step 1 — Plain-English Naming Hygiene (`models/imgt_groove.py`, `inference/v9_unified.py`, `training/sota_scoreboard.py`, `models/presto_v8.py`):** Committed `2e7d5912` (zero math change, 100% backward compatible): `mhc_groove_grid_specs`/`align_mhc_groove_seqonly`, `Sample` (`n_flank`/`c_flank`/`tcr_alpha`/`tcr_beta`), `Answer.log_variance`, `V9_ENDPOINT_ALIASES` (`cleavage`/`transport`/`ms_elution`/`tcr_response`), `Half-Life (I)` + `mean_6_pct_sota`/`min_6_pct_sota`, and readable `PrestoV8`/`V8Prediction` stage & output aliases.
- [x] **Step 2 — Implement Pure-Track Upgrades (`models/presto_v8.py`, `training/train_v8.py`, `scripts/runplz_presto_v6.py`):** Committed `ded5a595`: `boltzmann_em_energy` (exact EM expected pocket energy `Σ sg(w_r) * e_pocket_r` + uncapped `open_n = sigmoid(-kappa_n_raw)` fixing both Class I `open_p`/`beta_p` hijack & Class II `-(1/β)H(w)` bias), `binder_reg_entropy_start_frac`, and `use_lean_aligned_encoder` (compact 2-layer peptide/TCR Transformer + $O(L)$ `ProteinPoolCNN`, `-1,968,864` params at `M_5.3M`).
- [x] **Step 3 — Unit Tests, Parity, Lint, Type Check & Clean Commits (`tests/test_v9_clean_naming_and_pure_fixes.py`):** Verified naming parity, uncapped openness (`<0.08` Class I vs `>0.90` Class II), exact `0.0` `beta_p` gradient leak & exact `0.0` flat-decoy entropy shift, EM pocket gradients, `-1.97M` lean-encoder savings, all 5 aux losses + `CompositeMuonAdamW` + `<1e-5` `forward_batch`/`predict_panel` parity & checkpoint round-trip (`36/36` pytest, `ruff check`/`format --check`, `ty check --error-on-warning` clean).
- [x] **Step 4 — Launch & Close Out Strict 1-Factor Pure Screen (`P1`–`P4`) on Modal `H100!`:** All 4 arms completed Step `1,500`, harvested + per-example `.npz` + 4,000-resample paired bootstraps + PDB/VAL register accuracy closed out into `experiments/2026-12-23_2000_antigravity_v9-pure-em-register-and-lean-encoder/README.md` and `experiments/experiment_log.md`.

---

# 2026-12-23 Canonical `mhcseqs` Tier Nomenclature, `binding_groove` (87aa) & Partitioned `Q5` 13-Slot TCR/KIR Rim (`R6`, `R7`)

- [x] **Step 1 — Align `mhcseqs` Nomenclature & Implement `Q5RimEncoder` (`models/imgt_groove.py`, `models/presto_v8.py`, `training/train_v8.py`, `scripts/runplz_presto_v6.py`):** Promoted canonical `mhcseqs` tier names (`pocket` 46, `groove_core` 72, `binding_groove` 87, `groove_surface` 100, `groove` 201) with full backward-compatible legacy aliases, added `tcr_kir_rim_grid_specs()` (`groove_surface \ binding_groove`, 13 slots), and implemented zero-init causal `Q5RimEncoder` routing the 13 α1/α2/β1 TCR/KIR rim slots strictly into Stage-5 recognition (`dock_unique`, `NK/KIR`, `T-cell`, `TCR`, `tcr_infonce`, `predict_panel`) with zero Q0 contamination.
- [x] **Step 2 — Unit Tests, Parity, Gradient Isolation, Lint & Type Check (`tests/test_mhcseqs_tiers_and_q5_rim.py`):** Verified all 5 canonical tiers, exact 87 ∪ 13 = 100 disjoint partition, 0-param opt-out, step-0 exact parity, `<1e-5` `forward_batch` vs `predict_panel` parity, non-zero NK/TCR rim gradients, exact `0.0` upstream Q0/encoder gradient leak when `detach_q5_upstream=True`, and checkpoint round-trip (`32/32` pytest across 5 suites, `ruff check`/`format`, and `ty check --error-on-warning` all clean).
- [x] **Step 3 — Commit & Launch Strict 1-Factor `R6_binding_groove` (87aa) + `R7_bg87_q5rim13` (87 + 13 Partitioned `groove_surface`) on Modal `H100!`:** Committed `51ff6fd9`, launched `R6` (`ap-yuagQVidiLnXuPDuAxETvD`, `/runplz/d6664207899148018cc084e132d78df4`) & `R7` (`ap-hQ7H5suUl1EAi9aSqwKWUa`, `/runplz/39da345a930641489a21583cc4172de2`) on `NVIDIA H100 80GB HBM3 (79.19 GB)`, verified all 4 live apps (`R4`–`R7`), and updated cron monitor (`task-5349`) to watch `R4`–`R7`.
- [x] **Step 4 — Harvest `R4`–`R7` & Full Closeout:** Harvested all 8 Modal `H100!` arms (`R0`–`R7`, zero stray apps), evaluated PDB + unseen VAL register accuracy (`register_accuracy_R0_R7.json`), generated `summary_R0_R7.{json,csv}`, and closed out `2026-12-23_1305/README.md` and `experiments/experiment_log.md` (`R4_distill` `96.7%` Mean % SoTA, `R5_synth_R1R2` `94.8%` Pure, `R6_bg87` `101.2%` IC50 I / `93.0%` CD8+, `R7_bg87_rim13` `120.6%` `1:999 I` / `0.9308` XSp / `0.949` zero-shot Chicken BLB; per-example `.npz` + 4,000-resample paired bootstraps completing in `task-5482`).

---

# 2026-12-23 Visible Binding Registers, Pure Register-Gradient Levers & Calibrated Teacher Assay/Register Heads

Spec: [2026-12-23_v9-register-gradients-output-and-teacher-heads.md](../experiments/agents/claude/plans/2026-12-23_v9-register-gradients-output-and-teacher-heads.md)

- [x] **Step 1 — Register Forensics & Upfront Spec:** Audited `F1`/`F5`/`F7m` on 151 PDB X-ray Class II crystals (`99.3%` orig, `94.7–99.3%` with +5 random decoy flanks) & 244 unseen VAL Class II binders vs `NetMHCIIpan-4.3` (`F5` `87.3%`, `H/Hmax=0.485`, `DRB3/4/5=77.5%`; `F7m` `H/Hmax=0.364`, `DRB3/4/5=87.5%`), discovered `74,162` monoallelic Class II nested-set clusters (`68,714` exact-substring sister pairs across `100` alleles) in Hitlist `v13`, caught `PrestoV9Unified.from_checkpoint` `ema_state_dict["shadow"]` bug, and wrote spec.
- [x] **Step 2 — First-Class Visible Binding Register Output (`models/presto_v8.py`, `inference/v9_unified.py`):** Return `reg_info` (`cand_pair_ids`, `cand_starts`, `cand_lens`, `cand_energies`, `cand_log_probs`, `cand_probs`, `reg_entropy`, `reg_norm_entropy`, `cand_counts`) from Q0 register heads, add `decode_binding_register()`, expose `binding_register` on `V8Prediction`, `predict_panel()`, and `PrestoV9Unified` (`"binding_register"` endpoint + `predict_register()` + fix EMA `shadow` loading).
- [x] **Step 3 — Pure Register-Gradient Levers & MS Physics Boost (`models/presto_v8.py`, `training/train_v8.py`, `data/arrow_pool.py`, `scripts/runplz_presto_v6.py`):** Default unbounded `boltzmann_kd_residual_bound=0.0`, upgrade `core_align` to exact candidate-register log-likelihood / span log-marginal, add zero-RAM `ArrowNestedSetSampler` + shifted-register KL inside `compute_v8_nested_consistency_loss`, add annealed binder-only register-entropy sharpening, add unthrottled `ms_physics_direct_weight`, and upgrade Modal `H100!` image to PyTorch 2.9.1 CUDA 12.8 for native `Muon`.
- [x] **Step 4 — Calibrated Teacher Assay & Register Heads + Embargoed Shard Builder (`models/presto_v8.py`, `training/train_v8.py`, `training/teacher_distill.py`, `scripts/build_teacher_distill_shard.py`, `scripts/runplz_presto_v6.py`):** Implement strictly opt-in `TeacherAssayHeads` (`Q0` `BA` + `Core`/`Of`/`Core_Rel` CE, MHC-free `Q1` `Proc`, `Q4` `EL` calibration) with zero pure-mode params, plus embargo-verified offline train-only shard builder (`NetMHCpan 4.2`, `NetMHCIIpan 4.3`, `MHCflurry 2.5`).
- [x] **Step 5 — Unit Tests, Parity, Lint & Type Check (`tests/test_register_output_and_teacher_heads.py`):** Verified register visibility, simplex & `predict_panel`/`V9Unified` parity, `shadow` EMA load, first-order gradients from all 4 register levers + teacher heads, zero pure-track overhead, and `ArrowNestedSetSampler` round-trip (`42/42` pytest passed, `ruff check`/`format --check` clean, `ty check --error-on-warning` clean).
- [x] **Step 6 — Build Train-Only Teacher Shard & Complete 8-Arm Modal `H100!` Screen (`R0`–`R7`):** Built embargoed `49,884`-row train-only `NetMHCpan 4.2 + NetMHCIIpan 4.3` shard (`test_accessed=False`), completed all 8 Modal `H100!` arms (`R0`–`R7`), and closed out into `experiments/experiment_log.md`.

---

# 2026-12-22 Exogenous-Only Diversity Sampling Fix & 3-Arm Screen (`D1`, `D2`, `D3`)

Spec: [2026-12-22_v9-exogenous-diversity-screen.md](../experiments/agents/claude/plans/2026-12-22_v9-exogenous-diversity-screen.md)

- [x] **Step 1 — Audit Hitlist v13 Prevalence Shifts & Write Spec:** Verified exact `aff_quant_ii` (`Δexact=-15.2pp`, `Δfluor=+12.5pp`), `elut_i` (`Δ9mer=-15.6 to -17.9pp`), and `aff_qual_ii` (`4.8×` positive inflation) shifts under legacy bucketing vs `EXO p=0.70` (`Δexact=-1.1pp`, `Δ9mer=+0.1pp`); wrote spec.
- [x] **Step 2 — Implement `exogenous_only=True` (`data/arrow_pool.py`, `scripts/runplz_presto_v6.py`):** Default diversity samplers to exogenous conditioning keys (`(mhc_key, endpoint)` for `aff_quant`, `mhc_key` for `aff_qual` and `elut_i`), keeping `primary_stratify_mode="legacy"` backward-compatible.
- [x] **Step 3 — Prevalence-Preservation Unit Tests, Lint & Type Check:** Expand `tests/test_diversity_and_muon_optimizer.py` to assert exact conditional prevalence preservation under `exogenous_only=True` and legacy parity; pass `ruff`, `ty --error-on-warning`, and `pytest` (`22/22`).
- [x] **Step 4 — Register `2026-12-22_2325_antigravity_v9-exogenous-diversity-screen` & Launch `D1`–`D3`:** Committed `0deb6651`, provisioned `presto-v9-d1/d2/d3` (`us-central1-c`, `mhcseqs==2.63.0`, `--auto-resume`, `--max-run-duration=7h`, `--instance-termination-action=DELETE`, `--poweroff-when-done`), verified live startup across all 3 arms, and updated 30-min cron monitor (`task-4527`) to cover `F1`, `F7`, `F7m`, and `D1`–`D3`.
- [ ] **Step 5 — Harvest, Bootstrap Forensics & Lock Path Forward:** Complete paired-bootstrap evaluation across `F0`–`F7m` + `D1`–`D3`, update `experiment_log.md` + campaign PDF, and lock the winning recipe as our Tier-2 `Detailed` default.

---

# 2026-12-22 Coupled Boltzmann Free-Energy `Kd` (`F7` vs `F0`, `F7m` vs `F6`)

- [x] **Step 1 — Implement `coupled_boltzmann_kd` (`models/presto_v8.py`, `training/train_v8.py`, `scripts/runplz_presto_v6.py`):** Computed `boltzmann_fe = -lse_neg / beta` in `_SlidingRegisterBindingHead` and `_GrooveParameterizedCoreAttention`, coupled into `log10_kd` via `_apply_boltzmann_kd` (`±0.75` bounded residual, zero extra params/FLOPs/class labels), wired `canonical_kd_from_q0` across `forward_batch`, `predict_panel`, `AlleleSwap`, and nested consistency.
- [x] **Step 2 — Verify Parity, Gradients, Lint & Types (`tests/test_boltzmann_kd.py`):** Proved `<1e-5` `forward_batch`/`predict_panel` parity, non-zero first-order gradients on `cand_energy_head.bias` & `direct_bilinear.energy_head.bias` from Class II IC50 & elution (vs exact `0.0` in baseline), zero sequence-only class leakage, and `AlleleSwap` gradient flow (`22/22` pytest passed, `ruff`/`ty --error-on-warning` clean).
- [x] **Step 3 — Register & Launch Two Strict 1-Factor Ablations (`aa863d21`):** Launched `F7_boltzmann_kd` (`F0` + `coupled_boltzmann_kd=True`) on `presto-v9-f7` and `F7m_boltzmann_diverse_muon` (`F6` + `coupled_boltzmann_kd=True`) on `presto-v9-f7m` (GCP Spot `a2-highgpu-1g`, `us-central1-c`, `mhcseqs==2.63.0`, Hitlist `v13`, `--auto-resume`, `--max-run-duration=7h`, `--instance-termination-action=DELETE`, `--poweroff-when-done`).
- [ ] **Step 4 — Harvest `F0`–`F6` (Step 1,500) + `F7`/`F7m` & Run Paired-Bootstrap Forensics:** Harvest all Step 1,500 checkpoints, verify 0 stray VMs, run per-example `.npz` forensics + 4,000-resample paired bootstrap CIs, refresh `scripts/plot_f0_f6_vs_v4_curves.py` & campaign PDF report, update `experiments/experiment_log.md`, and promote proven winners to Tier-2 `Detailed` (`L18M`, `3,500` steps).

---

# 2026-12-22 2×2 Tier-1 Fast Screen: Primary-Pool Minibatch Diversity × Muon+WSD Optimizer (`F4`–`F6` vs `F0`)

Spec: [2026-12-22_v9-diversity-optimizer-2x2.md](../experiments/agents/claude/plans/2026-12-22_v9-diversity-optimizer-2x2.md)

- [x] **Step 1 — Audit v13 Primary-Pool Skew & Write 2×2 Spec:** Audited real Hitlist v13 shard bucket distributions (`binding_cls1/2`, `elution_cls1/2`) and PyTorch 2.9 `torch.optim.Muon(adjust_lr_fn="match_rms_adamw")` API; wrote `experiments/agents/claude/plans/2026-12-22_v9-diversity-optimizer-2x2.md`.
- [x] **Step 2 — Implement `CompositeMuonAdamW` & Param-Group Upgrades (`training/train_v8.py`):** Added `CompositeMuonAdamW(torch.optim.Optimizer)` combining native `torch.optim.Muon` (`match_rms_adamw`, 2D hidden matrices `min(shape) >= 8`) + fused `AdamW(betas=(0.9, beta2))`, decoupled `direct_bilinear` (`lr_mult=2.5, wd=0.0`), fixed open-groove `scalar_keys`, and lossless `state_dict`/`load_state_dict` compatibility.
- [x] **Step 3 — Implement Zero-RAM Primary-Pool Diversity Sampling & WSD Schedule (`data/arrow_pool.py`, `scripts/runplz_presto_v6.py`):** Added single-pass zero-RAM `SqrtStratifiedSampler` + builders across all 6 primary pools (`aff_quant_i/ii`, `aff_qual_i/ii`, `elut_i` 35% mono + 65% multi × length bins, `elut_ii` preserving monoallelic warmup + short/long curriculum) and `compute_v8_lr(..., lr_schedule="wsd")` (75% flat + 25% cosine decay).
- [x] **Step 4 — Unit Tests, Parity, Lint & Type Check:** Added `tests/test_diversity_and_muon_optimizer.py`; verified `37/37` pytest passing (`test_diversity_and_muon_optimizer.py`, `test_v9_forensics_fixes.py`, `test_spot_auto_resume_and_tcell_l2.py`, `test_arrow_pool_and_v8_vectorization.py`, `test_v9_synthesis_and_mhcseqs261.py`), `ruff format --check` clean, `ruff check` clean, and `ty check --error-on-warning` clean.
- [x] **Step 5 — Register `2026-12-22_1315_antigravity_v9-diversity-optimizer-2x2` & Commit:** Created experiment bundle (`README.md`, `code/run_gcp_v9_div_opt_2x2.py`, `reproduce/launch.{sh,json}`) and committed cleanly.
- [x] **Step 6 — Launch `F4`, `F5`, `F6` on GCP Spot A100 VMs & Update Monitor:** Provisioned `presto-v9-f4..f6` (`us-east1-b`, `a2-highgpu-1g`, `mhcseqs==2.63.0`, `--auto-resume`, `--max-run-duration=7h`, `--instance-termination-action=DELETE`), verified live Step 25 training (`CompositeMuonAdamW` `11.22M` Muon / `558k` AdamW, `4,844` diversity buckets, `wait=0ms`), and updated the 30-min monitor to track all 7 arms (`F0`–`F6`) to Step 1,500 harvest.

---

# 2026-12-22 Frontier Research Discipline, V9 vs B1 Error Forensics, Automated PDF Report & Spot `--auto-resume`

- [x] **Step 1 — Encode 3-Tier Compute Budgeting (`Fast` → `Detailed` → `Hero`):** Updated `AGENTS.md` and `experiments/EXPERIMENT_WORKFLOW.md` with strict single-factor ablations, 3-tier budgets (`Fast` `$5–$8`, `Detailed` `$14–$22`, `Hero` `$30–$65`), forensics-first workflow, anti-noise bootstrap/rolling-3 statistics, and mandatory Spot `--auto-resume`.
- [x] **Step 2 — Dump Per-Example `.npz` Predictions & Deep CPU Error Forensics (`scripts/run_v9_error_forensics.py`):** Dumped canonical `val_predictions.npz` archives for `V9_C` (Step 2,750), `A6` (Step 2,500), and `A8` (Step 1,750) under `mhcseqs==2.63.0` (`strict=True`), ran 4,000-resample paired bootstraps + 15-allele Class II IC50 + 8-allele Class II `1:99` Q0/Q1/`c_delta_wt` decomposition + T-cell per-family analysis → `experiments/reports/v9_forensics_2026-12-22.json`.
- [x] **Step 3 — Automated 16-Arm Campaign Ledger & Visually Verified 4-Page PDF Report (`scripts/build_v9_campaign_report.py`):** Auto-parsed all 16 Wave 1–4 arms from `val_trajectory.jsonl` + `telemetry.jsonl` → `experiments/reports/v9_campaign_ledger.csv`, 4 vector PDF figures, and compiled `experiments/reports/presto_v9_campaign_report_2026-12-22.pdf` (all 4 pages visually inspected via `pdftoppm`).
- [x] **Step 4 — Idempotent Spot `--auto-resume` + Silent `tcell_proto_emb` L2 Fix:** Added `resolve_auto_resume_checkpoint` and `auto_resume: bool = False` to `scripts/runplz_presto_v6.py`, fixed `tcell_mod` → `tcell_proto_emb` in `training/train_v8.py` (which caused `loss_tcell_mod_l2 = 0.0` and collapsed `CD8+ Multimer` to `0.5039`), and verified with `tests/test_spot_auto_resume_and_tcell_l2.py`.
- [x] **Step 5 — Verification & Closeout:** `ruff format --check`, `ruff check`, `ty check --extra-search-path .. --error-on-warning`, and `pytest` (`70 passed`) all clean; updated `experiments/experiment_log.md` and removed temporary `/tmp/presto_forensics_ckpts`.

### Review (Four Pinpointed Smoking Guns)
1. **Fluorescence IC50 `+1.96 log10(nM)` offset saturation (`aff_assay_offset["ic50_fluor_purified"]`):** Crushed `HLA-DRB1*04:01` (`0.525 → 0.340`) and cost `2.1–2.9 pp` Class II IC50 SoTA (`V9_C` pure `q0_kd = 72.5%` vs `70.4%`, `A6` `71.3%` vs `68.4%`). Meanwhile `V9_C` already beats `B1` on both Val57 alleles (`DRB1*09:01` `+0.081`, `DRB3*01:01` `+0.088`).
2. **Inverted Class II WT `c_delta_wt` residual (`Δ = -0.346` on `HLA-DQ2.2`, `-0.443` on `HLA-DPB1*11:01`, `-0.084` on `DRB3*02:02`):** Shared Class I/II `pres_kd_slope` (`0.942`) forced `c_delta_wt` to damp Class II positives, dropping `V9_C` `-5.8 pp` (`Phys 0.317 → Pres 0.292`, crashing `HLA-DQ2.2` `0.200 → 0.000`) while `B1`'s processing/loading boosted `+15.4 pp` (`0.367 → 0.433`).
3. **Silent `tcell_mod_l2` attribute typo (`tcell_mod` vs `tcell_proto_emb`):** Left `tcell_proto_emb` unregularized (`in_vivo_exposure` norm `0.703`, `apc_context__none_multimer` `0.388`), collapsing `CD8+ Multimer` to `0.5039` vs `B1`'s `0.5998`. Now fixed & tested.
4. **Bundling tax (`boost_cls2_ba=True` + `allele_swap=0.12`):** Shrank elution/stability batch capacity, pulling `HL74` (`117.7% → 98.5%`) and `IC50 I` (`104.9% → 101.9%`).

---

# 2026-12-21 Presto V9 Unified Synthesis & 4-Arm Controlled Variant Sweep (`mhcseqs==2.61.0`)

Spec: [2026-12-21_v9-unified-synthesis-design.md](../experiments/agents/claude/plans/2026-12-21_v9-unified-synthesis-design.md)

- [x] **Step 1 — Synthesize Waves 1–3 & Write V9 Spec:** Verified `A9` live `cbbfbc23`+`99194e9e` A100 telemetry (`85.0s` startup = `16.8×` faster, `6.1 GB` RSS = `11.8×` lower, `7.17 s/step` with `wait=0ms` and `100%` SM bursts on `11.7M`/`193` slots), harvested `B1` (`97.7%` M6, `100.0%` `1:99 II`) & `B2` (`100.5%` `1:999 I`, `100.0%` `1:999 II`), verified `A8`/`A10` `+8.2` to `+13.5 pp` IMGT alignment wins over `A7`, and wrote `experiments/agents/claude/plans/2026-12-21_v9-unified-synthesis-design.md`.
- [x] **Step 2 — Add `mhcseqs 2.61.0` 5-Tier Pan-Class Groove Support (`models/imgt_groove.py`):** Support all 5 `mhcseqs 2.61.0` tiers (`imgt_pocket46`, `imgt_core61`, `imgt_groove85`, `imgt_surface98`, `imgt_full197`) with tag-informed contact priors while keeping frozen backward-compatible `2.58.1` (`imgt_binding97`, `imgt_full193`) and legacy `202`-slot V4 tables.
- [x] **Step 3 — Eliminate Remaining `train_v8.py` CUDA Sync Stalls:** Vectorize `stage_grad_norms` (`_foreach_norm` + 1 bulk `.cpu()`) and batch `_compute_v8_chunk` scalar metrics into 1 bulk D2H transfer (removing ~250 `.item()` CUDA syncs/step).
- [x] **Step 4 — Implement Open-Decision V9 Upgrades & `PrestoV9Unified` API:** Add `direct_pocket_bilinear` (`9 × G` unblurred AA×IMGT-slot contact energy) in `models/presto_v8.py`, `tcell_mod_l2_weight` + `boost_cls2_ba` in `training/train_v8.py` / `scripts/runplz_presto_v6.py`, and honest 23-endpoint `Sample/Question/Measurement/Answer` wrapper in `inference/v9_unified.py`.
- [x] **Step 5 — Tests, Parity, Lint & Type Check:** Verified `104/104` pytest passing across `test_v9_synthesis_and_mhcseqs261.py`, `test_arrow_pool_and_v8_vectorization.py`, `test_presto_v8.py`, `test_groove.py`, `test_imgt_pocket_slots_165.py`, and `test_v51_wave8a_unified_groove_geometry.py`; `ruff format --check` & `ruff check` clean on all 7 files; `ty check --error-on-warning` clean across `models/presto_v8.py`, `training/train_v8.py`, and `inference/v9_unified.py` (caught and fixed `Exposure` cytokine conversion & `mhcseqs 2.61` dynamic fallback).
- [x] **Step 6 — Register & Launch 4-Arm Controlled V9 Sweep on GCP Spot A100s:** Registered `experiments/2026-12-21_1815_antigravity_v9-unified-synthesis-bakeoff/` (`f3221998`), launched `V9_A_surface98_L18M` (`18.87M`, `presto-v9-synth-a`), `V9_B_core61_L18M` (`18.79M`, `presto-v9-synth-b`), `V9_C_surface98_L18M_direct_bilinear` (`19.17M`, `presto-v9-synth-c`), and `V9_D_surface98_L18M_dense_scan` (`23.78M`, `presto-v9-synth-d`) on GCP Spot A100-40GB VMs (`mhcseqs==2.61.0`, `3,500 × 512`, `lr=3.5e-4`, high-occupancy engine, `test_accessed=False`), and verified live training across all 4 VMs.

### Review (V9 Unified Synthesis Launch Telemetry)
- **Live A100 Telemetry Across All 4 VMs:**
  - Startup (`Loaded pools`, full Hitlist v13): **`85.9s – 90.8s`** (vs `1,430s` before — **`16.6×` faster**).
  - Host RAM: **`7.3 – 7.6 GiB` used / `74–75 GiB` free** out of `83 GiB` (vs `66–72 GiB` used before — **`~10×` lower**).
  - Step time & occupancy: `V9_D` (`23.78M`, dense scan + direct bilinear) hit **`4.99 s/step`**, **`wait=0ms`**, `micro_cap=1856`, `30.0 GB VRAM`; `V9_C` (`19.17M`) hitting **`100%` SM / `100%` mem** bursts; `V9_A` hitting **`96%` SM** bursts. All 4 arms verified `mhcseqs==2.61.0`, `orjson==3.13.0`, `blosum+entropy+geom_ridge` structural priors applied cleanly with zero sidecars.

---

# 2026-12-21 MHCflurry-Inspired Vectorized Materialization & High-Occupancy `PrestoV8` Engine

- [x] **Step 1 — Profile & Audit Bottlenecks:** Verified live `nvidia-smi dmon` + host CPU/RAM (`72/83 GB` RAM, `24 min` startup, `27–45%` SM util, `100%` single-core CPU) and traced root causes to eager 6M Python `Observation` inflation in `runplz_presto_v6.py`, per-row `for r_i` readout / `bs=1` TCR loops + `1,000+` `.item()` GPU syncs + 30-bucket `_encode_all` in `models/presto_v8.py`, and synchronous CPU batch/decoy prep.
- [x] **Step 2 — Lazy Arrow + ZSTD Block Vectorized Loader (`data/arrow_pool.py`):** Built `ArrowObservationPool`, `ArrowPoolView`, `ConcatPoolView`, and `StepPrefetcher`: streams Parquet row-group by row-group (`0` full uncompressed `row_json` allocation, preventing `23.1 GB` blowups on `elution_ms_positives_cls1`), packs retained rows into 32-row ZSTD blocks (`168.9 MB` for `1.2M` Class I MS rows!), shares pre-built 4-domain `MHCInput` objects once per shard, and extracts `CausalCrossEndpointNegativeGenerator` I/L positive exclusion keys bit-for-bit without inflating `Observation`s.
- [x] **Step 3 — Vectorize `PrestoV8.forward_batch` & Fixed-Bucket Encoding (`models/presto_v8.py`):** Replaced 30+ exact-length buckets in `_encode_all` / `_encode_ms_peptides` with 6 fixed padded buckets, eliminated `.item()` GPU sync stalls via single bulk argmin/argmax, batched `OutputTypeEmbedder` / `ContinuousAssayModulator`, replaced the per-row primary readout loop with 6 endpoint-grouped vectorized GPU batches, and fixed a real C-terminal padding leak in `_PolyGridBlock` (`e_low * pv` before `reg_conv_d1`/`reg_conv_d2`).
- [x] **Step 4 — Wire `ArrowObservationPool` + Async Prefetch + `AdamW(fused=True)` (`scripts/runplz_presto_v6.py`):** Switched `runplz_presto_v6.py` to lazy `ArrowObservationPool`, added deterministic `StepPrefetcher` overlapping sampling/OTF/causal/synthetic augmentation with GPU backward (saving step-exact `ckpt_rng` and logging `prefetch_wait_ms`), added `_counts_lock` guard in `OnTheFlyElutionDecoySampler.select_hard_decoys`, and enabled `torch.set_float32_matmul_precision("high")` + `AdamW(fused=True)` on CUDA.
- [x] **Step 5 — Parity Tests, Lint/Type Check & Before/After Benchmark:** Added `tests/test_arrow_pool_and_v8_vectorization.py` proving `<1e-5` (FP32 1-ULP) batched-vs-single parity across all 30 endpoint branches + lossless `ArrowObservationPool` round-trip + bit-for-bit `CausalCrossEndpointNegativeGenerator` parity + `StepPrefetcher` determinism. Verified `57/57` pytest pass, `ruff format`/`check` clean, `ty check --error-on-warning` clean.

### Review
- **Real Hitlist v13 shard benchmarks (`artifacts/2026-12-20_presto-v13-unified`):**
  - `binding_and_stability_cls1.parquet` (`283,701` rows, `491.6 MB` uncompressed `row_json`): `ArrowObservationPool` loaded in **`3.97s`** (`24.55 MB` ZSTD store, `994 MB` RSS incl. one-time `mhcseqs` import, `29.6 ms` per 512-row random batch) vs eager `read_observations_parquet` **`10.55s`** / `3,187 MB` RSS (**`2.7×` faster, `3.2×` lower RSS**).
  - `elution_ms_positives_cls1.parquet` (`1.2M / 3.85M` rows, `23.1 GB` uncompressed `row_json`): streamed in **`11.23s`** with **`168.9 MB`** ZSTD row store (`1.23 GB` RSS delta, `46.5 ms` per 256-row sample) vs prior ~8 min / ~25 GB eager Python inflation (**`~40×` faster, `~20×` lower RAM**).
- **Vectorized `PrestoV8.forward_batch()` apples-to-apples CPU benchmark (510 rows across all 30 endpoints):** `240.0 ms` (`2,125 rows/s`) -> **`108.8 ms`** (`4,686 rows/s`, **`2.20×` faster** even on CPU; larger GPU speedup from eliminating ~3,500 per-row CUDA launches & `.item()` sync stalls).
- **Bonus bug caught & fixed by parity test:** `_PolyGridBlock` passed non-zero `F.gelu(reg_bottleneck.bias)` at padded positions into `reg_conv_d1`/`reg_conv_d2`, leaking batch max peptide length into C-terminal Class I residues (`P6–P9`, `diff = 0.004–0.016`). Multiplying `e_low * pv` eliminated the leak completely (`diff <= 1e-5` across all 30 endpoints).

---

# 2026-12-20 Follow-Up: V9 Anchor-Pinned Bulge + Physical `m/z` IM (`A5`, `A6`) & `A1+` (`B1`, `B2`)

Spec: [2026-12-20_v9-anchor-bulge-physim-and-a1plus.md](../experiments/agents/claude/plans/2026-12-20_v9-anchor-bulge-physim-and-a1plus.md)

- [x] **Step 1 — Root-Cause Forensics & Spec:** Audited Wave-1/2 trajectories (`A1` `97.4%` @2500 / `96.6%` @3000; `A4` `77.7%` vs `A2` `75.0%` at Step 1,000; `A2` `79.5%` / `95.0%` 1:99 I at Step 1,250) and identified (a) Gaussian blur of non-9-mer Class I anchors in `_SlidingRegisterBindingHead`, (b) starved `~0.3%` IM sampling + missing Mason–Schamp `m/z`/charge-FiLM scaling in Q4 IM, and (c) `-4.2 pp` T-cell track-bias bleed + `k_hard=0` / Class II BA under-weighting in `A1`. Registered `experiments/2026-12-20_1905_antigravity_v9-anchor-bulge-physim-and-a1plus/`.
- [x] **Step 2 — Implement Upgrades:** Added backward-compatible `anchor_pinned_bulge` and `physical_mz_im` in `models/presto_v8.py` (with `predict_panel` parity), `balanced_wave11_phys` in `scripts/runplz_presto_v6.py`, sharper `1/K0` Smooth-L1 in `training/train_v8.py`, and `B1`/`B2` presets in `runplz_modal_v4_adapted_v13.py` + `run_gcp_followup.py`.
- [x] **Step 3 — Tests & Lint:** Added `test_v9_anchor_pinned_bulge_and_physical_mz_im_invariants` in `tests/test_presto_v8.py`; focused `pytest`, `ruff check`, `ruff format --check`, and `ty check --error-on-warning` all passed cleanly (`A5 = 11.42M`, `A6 = 18.74M` params).
- [ ] **Step 4 — Launch Track-2 (`A5`, `A6`) on GCP A100:** Provision `presto-v9-a5` and `presto-v9-a6` (`a2-highgpu-1g`, A100-40GB, `us-central1`) and verify active GPU training.
- [ ] **Step 5 — Harvest `A1` Step 3,500 & Launch Track-1 (`B1`, `B2`):** Harvest `A1` final `last.pt` + `1:999` + `.npz` validation dump (`~01:35Z`) and launch `B1` and `B2` on GCP A100 (`presto-v9-b1`, `presto-v9-b2`).
- [ ] **Step 6 — Full Evaluation & Closeout:** Close out both `2026-12-20_0900` and `2026-12-20_1905` experiments with `% SoTA` tables, per-example validation prediction dumps, plots, `experiment_log.md` entries, and confirm zero stray GCP VMs.

---

# 2026-12-20 V9 Generalizing Full-Model Bakeoff (Hitlist v13 — Adapted V4 vs Causal DAG & Register Priors)

Spec: [2026-12-20_v9-generalizing-v4-causal-register-bakeoff.md](../experiments/agents/claude/plans/2026-12-20_v9-generalizing-v4-causal-register-bakeoff.md)

- [x] **Step 1 — Separate Dirty Branch State:** Split mixed uncommitted V8.7 (`feat/presto-v87-dense-scan-io` @ `eec42e02`) and Codex Dec 18–19 (`archive/codex-v9-ms-and-hybrid-20261219` @ `7e02dcb6`) cleanly off `af46c0a1`, and branch clean active `feat/v9-generalizing-v13` (`f1092b16`) with synced registry/lessons.
- [x] **Step 2a — Exhaustive Generalization-Killer Audit:** Audited V4, V6, V8.7, V9, corpus builders, and trainers for `run_id`/study-ID lookups, closed vocabs, unseen-entity abstention, target-normalization traps, and dead OOD perturbations.
- [x] **Step 2b — Fix Generalization Traps in Code & Ingestion:**
  - `scripts/build_wave11_dia_dda_intensity.py` + `data/build_v12_unified_corpus.py`: upgraded to Hitlist `v13` (`2.172.0`), enforced `split_partition != "test"` (`2,547,438` TEST rows dropped), held out `sarkizova_2020_monoallelic_hla1` strictly in VAL (`19,442` unseen-study RT rows), preserved physical `precursor_charge` (`21,731` IM rows), raised whole-run RT/IM caps (`121,611` MS physics rows).
  - `data/build_wave10_holistic_hitlist.py`: preserved physical `log10(copies/cell)` on `wu_2019_lc_mrm` (`cellular_quantity:copies_per_cell`) and z-scored NK assays per dataset (not per receptor).
  - `data/ectodomain.py`: stopped forcing unknown-class MHCs to Class I `HLA-A*02:01 + human B2M` with `grooves_on_same_chain=True`.
  - `models/presto_v8.py` + `training/train_v8.py` + `training/modular.py`: physical `precursor_charge` Q4 MS conditioning (iRT standardized RT + physical `1/K0` IM with 25% missing-charge dropout), fixed `PhysiologicalContextEncoder` (all 14 corpus cell types case-insensitively, no double-`log1p` on `log1p_tpm`, exact `0.0` at WT), zero-init `ContinuousAssayModulator`, gated `e_ms_mod` continuous context to MS/digest rows, gated exogenous processing `c_zproc` + unified `predict_panel()` delivery, anchored `kon` physically, constrained `aff_assay_offset` peptide rank distortion + kept `mechanism`, fixed `ms_backbone` `max_len=512`, aligned `species_vocab`, added `groove_topology_dropout_p=0.15`, and enabled clean V4 `tcell_thymic_tolerance=True -> False` warm-start migration.
- [x] **Step 3 — Compile & Stage Latest Hitlist v13 Unified Corpus:** Compiled `artifacts/2026-12-20_presto-v13-unified` from `hitlist==2.172.0` (`2026-12-17T21-04-53Z` + `training_corpus/v13`) under strict `ClassSeparatedProtectedIndex` embargo (`test_accessed = False`) and uploaded to `presto-checkpoints:/2026-12-20_presto-v13-unified/`.
- [x] **Step 4 — Implement Dual-Proc + 3 Binding-Register Priors & Adapted V4 Launcher:**
  - Added V6 `v4` dual-path processing (`z_cyto`/`z_endo` + learned MHC+ctx gate) and clean `q0_arch` options (`poly_grid_geom_attn`, `sliding_xattn`, `sliding_softpocket`) to `models/presto_v8.py` & `scripts/runplz_presto_v6.py`.
  - Added reproducible `A1_v4_adapted_v13` launcher adapting V4.9 B2 on Hitlist v13 with generalization killers stripped (`tcell_thymic_tolerance=False`, `allow_runtime_provenance_enrichment=False`, `tcell_unknown_track_fallback=True`, causal `bio_prior_anchor_weight=0.10`, matched Dec 18 6-metric scoreboard).
- [x] **Step 5 — Verification (`ruff`, `ty`, `pytest`):** 71/71 focused tests pass (`test_presto_v8.py`, `test_corpus_builder_v12.py`, `test_v6_audit_regressions.py`, `test_sota_scoreboard.py`, `test_isolated_metric_units.py`); `ruff check` & `ruff format` clean on all 10 edited Python files + `A1` launcher; `ty check --error-on-warning` clean across `data/ectodomain.py`, `data/build_v12_unified_corpus.py`, `data/build_wave10_holistic_hitlist.py`, `models/presto_v8.py`, `training/train_v8.py`; CPU dry-run verified A2 (7.84M), A3 (6.68M), A4 (6.14M) and V4 `tcell_thymic_tolerance=True->False` warm-start migration.
- [ ] **Step 6 — Launch & Close Out 4-Arm Full-Model `H100!` Bakeoff:** Launch `A1_v4_adapted_v13`, `A2_v9_dense_scan_dualproc`, `A3_v9_sliding_xattn_dualproc`, `A4_v9_sliding_softpocket_dualproc` on Modal `H100!` with frozen reproducibility bundles and full unseen-lab/unseen-species/6-metric validation evaluation (`test_accessed = False`).

---

# 2026-12-19 V9 and V4 observation I/O

Follow the [compatibility specification](../experiments/agents/codex/plans/2026-12-19_v9-observation-io.md).

- [x] Read the V4.9 inventory, modular row definitions, measured protocol records and standalone API.
- [x] Accept existing observations and concise requests through one ordered prediction method. Keep one scoring implementation.
- [x] Test all 12 B2 names, row-level diagnostics, label independence, portable use and exact validation replay.
- [x] Refresh the V9 plan and examples. Record checks, limitations and the next decision.

### Review

[Observation replay](../experiments/2026-12-19_1914_codex_v9-observation-io/README.md) matched 10,640/10,640 V9 values, units and statuses. All 12 V4.9 B2 request names are recognized and explicitly unavailable. The interface shares one scoring path. No V4 weights or predictions were imported. The [updated plan](../experiments/agents/codex/plans/2026-12-18_presto-v9.md) retains independent mobility confirmation as the next model decision.

All 43 focused tests, three package and standalone examples, scoped Ruff and ty checks passed. The full suite returned 1,068 passes and the same seven failures. Repository lint matched the 833 baseline findings. TEST and release defaults were unchanged.

# 2026-12-19 Simplify V9

Follow the [shared instrument study](../experiments/agents/codex/plans/2026-12-19_v9-simplicity.md). Preserve the three instrument methods, prior evidence, test seal and release defaults.

- [x] Test a single shared network on the exact previous public instrument training records with one epoch choice.
- [x] Compare the locked predictions with the calibrated network on the same rows, including missing-charge behavior, physical error, parameter counts and artifact bytes.
- [x] Simplify the instrument interface and verify parity with the previous standalone implementation. Keep unsupported questions unavailable.
- [x] Consolidate the current plan, usage and next decision. Preserve the historical proposal. Run focused and repository checks and close the study in the registry.

### Review

The [current V9 plan](../experiments/agents/codex/plans/2026-12-18_presto-v9.md) keeps the calibrated checkpoint and one `measure()` call. [Colab comparison](../experiments/2026-12-19_1747_codex_v9-shared-instruments/README.md) reduced parameters by 39.1% but increased recorded-charge mobility RMSE by 10.15%. That exceeded the 5% tolerance. Confirm mobility on an independent source next. No release or test-set changes.

All 10,640 expanded answers matched, including 637 unavailable. Both documentation examples passed in package and isolated modes. All 27 focused tests and scoped Ruff and ty checks passed. Full suite had 1,052 passes and the same seven failures as before. The 833 repository lint findings matched the recorded baseline exactly. [Verification](../experiments/2026-12-19_1747_codex_v9-shared-instruments/results/checks.json)

# 2026-12-19 V9 instrument challenge and follow-up plan

Follow the [instrument challenge specification](../experiments/agents/codex/plans/2026-12-19_v9-instrument-challenge.md). Target all three supported instrument results. Keep prior results and test partitions frozen.

- [x] Audit eligible expanded instrument observations and exclusions. Pin the comparison and training inputs.
- [x] Fit the candidate and freeze the three-output checkpoint. Verify the standalone inference path.
- [x] Evaluate the original matched validation IDs, compare each named baseline and report paired uncertainty and limitations.
- [x] Run focused and repository checks, record artifacts in the experiment registry and leave a prioritized continuation plan.

### Review

The [instrument study](../experiments/2026-12-19_1331_codex_v9-instrument-challenge/README.md) leads all three named validation comparisons. The primary Colab model increased retention error in minutes. The separately saved exploratory calibration improved it to 6.41 minutes while preserving ranks. The [follow-up plan](../experiments/agents/codex/plans/2026-12-19_v9-follow-up.md) prioritizes independent confirmation. All 24 focused tests, five examples and standalone checks passed. The full run passed 1,049 tests and reproduced the same seven failures and 833 lint findings. Both checkpoints remain opt-in. Colab termination was confirmed on retry.

# 2026-12-19 V9 without CD4/CD8 response

Follow the [MS1 experiment plan](../experiments/agents/codex/plans/2026-12-19_v9-ms1-recovery.md). Preserve the two corrected Colab outputs. Exclude both response tasks. Limit new training to the remaining independent instrument question.

- [x] Review source curation, assay meaning, upstream splits and the distinction between unseen and measured absence.
- [x] Implement a versioned, pool-specific recovery proxy with backwards-compatible checkpoint loading and focused tests. The 22 focused checks passed.
- [x] Verify all public source files and eligible rows, isolate cross-output overlaps, then solve the aggregated training system on Colab.
- [x] Check against independent local calculations, verify predictions on all previous validation IDs, evaluate the new held-out proxy, run lint and tests and close the experiment.

### Review

The [three-output checkpoint and report](../experiments/2026-12-19_1317_codex_v9-ms1-recovery/README.md) preserve both previous outputs, add one protocol-specific recovery proxy and omit immune training. The Colab retry completed and both sessions stopped. Validation AUROC was 0.8185 and Brier loss was 0.12135 on 4,575 rows. Independent recomputation, isolated loading, four documentation examples, source parity and focused static checks passed. The full suite had 1,047 passes and the same seven failures. Lint repeated the same 833 findings. No change to release defaults.

# 2026-12-19 V9 percentages across the result catalog

Use the [comparison protocol](../experiments/agents/codex/plans/2026-12-19_v9-ms-reference.md) and the corrected Colab measurement checkpoint. Keep existing checkpoints, the six-task scoreboard and TEST unchanged.

- [x] Check for matched external references and actual fitted outputs. Neither instrument output has a denominator in the six-task scoreboard.
- [x] Set up the public instrument comparator locally in an isolated environment and verify inputs. All hashes and 4,840 replayed values and statuses match.
- [x] Check the low mobility reference score with recorded charge as a separate diagnostic, without using the target to disambiguate records.
- [x] Compare covered validation measurements on identical rows, save metrics and a catalog-wide table, and verify the reported ratios.
- [x] Record the results, missing comparisons and interpretation limits in the registry.

### Review

[Results and reproducible comparison](../experiments/2026-12-19_1251_codex_v9-ms-reference/README.md). V9 reached 99.5% of AlphaPeptDeep's retention rank score. Mobility reached 438.5% when the reference predicted charge and 68.4% when given recorded charge. The first mobility ratio is unstable. Neither is a global SoTA denominator. Only two of 23 entries had fitted predictions. Repeated predictions and tables were identical and SciPy verified the ratios and intervals. The two scripts pass focused checks. Full checks repeated the same 833 lint findings and seven test failures, with 1,039 tests passing. TEST and the existing scoreboard were left unchanged.

# 2026-12-19 Presto V9 implementation

### Hitlist provenance follow-up

- [x] Trace the two instrument outputs to their exact Hitlist study entries, count eligible training records and retain the accession and registry evidence.
- [x] Check the scope of the proposed external job against these findings. Keep the checkout, individual measurements, validation data, sequence fields, run identifiers and calibration tables local. Record any remaining restriction.
- [x] If permitted, fit the measurement coefficients on an auto-stopped Colab CPU, verify against the locked local artifact, and update the family report, experiment registry and checks. Keep all historical scores and the sealed test split unchanged.

Use the [proposal](../experiments/agents/codex/plans/2026-12-18_presto-v9.md) and [implementation protocol](../experiments/agents/codex/plans/2026-12-19_presto-v9-measurements.md). Keep previous work intact and separate historical evidence from new predictions. The standalone training scope is the two instrument measurements. No immune recognition model or test split access.

- [x] Review plan, lessons, experiment requirements, issue reports and available validation and measurement sources.
- [x] Reproduce B2 from its original arrays with an eligibility ledger, missingness, censoring and evidence report. All nine raw metrics match within 1e-6. Alignment remains historical.
- [x] Implement the public catalog and request / answer API. Test partial, conflicting, individual and batched requests.
- [x] Audit Wave 11 and freeze the training and evaluation bundle before fitting. Colab was blocked before launch. Use the registered local CPU fallback with unchanged objective and scope.
- [x] Fit the instrument model on Google Colab using only verified training observations from public Hitlist sources. The CPU runtime terminated.
- [x] Verify the artifact in isolation, validate against the run mean, run project checks and document the decision and limitations.

### Review

The [V9 preview](../docs/presto_v9.md) includes the public API, B2 row accounting and the [Colab measurement checkpoint](../experiments/2026-12-19_1053_codex_presto-v9/results/colab/remote/presto-v9-ms.json). Automatic review initially treated the source data as private. The user's correction prompted a check of 224 public asset hashes and all 21,777 Wave 11 records. Restricting the follow-up to both Hitlist and Wave 11 training rows removed 2,140 fitted retention observations from an upstream validation study. The original local condition is preserved. No immune model was trained and TEST remained sealed.

The [report](../experiments/2026-12-19_1053_codex_presto-v9/README.md) records 2,975 / 3,616 retention and 1,221 / 1,224 mobility readings scored. The Colab and corrected local fits agreed on status for all 4,840 records with maximum absolute error below 2.42e-13. The Colab CPU session terminated. All three API examples, isolation, focused checks and the 26 original focused tests passed. The post-Colab suite had 1,039 passes and the same seven known failures. The full lint log matched the baseline's 833 findings. See [verification](../experiments/2026-12-19_1053_codex_presto-v9/results/colab/verification.json).

# 2026-12-18 Plan for the next standalone Presto

Write a Presto-only design and evaluation plan. Use the corrected December comparison, the archive retrospective, the V4 input inventory and the V8 interface audit. Set a single-checkpoint baseline and distinguish it from the two ensemble comparisons. Describe the public questions, inputs and measurement settings, the limits of the evidence and the decisions required before a release. Keep predictions, predictors, registry entries and the sealed test set unchanged.

- [x] Check repository ownership, previous decisions and the relevant archived artifacts.
- [x] Write the plan and link it from the Codex experiment backlog and shared lessons.
- [x] Cross-check numeric claims and links and record the scope of verification.

### Review

Saved the [Presto V9 proposal](../experiments/agents/codex/plans/2026-12-18_presto-v9.md) for review. Cross-checked 33 eligible archive rows, six task comparisons, the arithmetic mean of task maxima and the Class I paired interval. Verified the local links and matched the issue references to the saved GitHub snapshot. This was a documentation change. No predictor, archived result or test split changed.

# 2026-12-18 Lessons across the experiment archive

Save a cross-version retrospective in the repository and link it from the shared lessons file. Use the canonical experiment log and dated reports as evidence. Preserve the original reports and distinguish observations, corrections, uncertain explanations and open questions. Check Presto #205 directly and record its relevance separately from experimental evidence. No new experiments or changes to predictors.

- [x] Check #205 and its status. Cross-check the log against all dated experiment reports.
- [x] Follow up on #205. The existing constant-stub loss test passes, but isolated reports still use raw values. Reproduce with fixed numbers, verify that reporting agrees across equivalent units, and keep inclusive bounds separate from exact results.
- [x] Extract recurring lessons about measurement, evaluation, attribution, reproducibility and evidence quality. Include concrete supporting cases from early and recent work.
- [x] Verify citations, dates, numerical examples and relative links. Record coverage and any gaps.
- [x] List open Presto issues and identify related commits for the two V6 audits and recent data issues.

### Reporting correction scope

Use the existing canonical observation transform for the isolated concentration and half-life reports and the corresponding IC50 reporting check. Only quantitative concentration endpoints belong in the concentration summaries. At a less-than-or-equal cutoff an inclusive lower bound at the cutoff is ambiguous, while a strict lower bound is decisive. Test both directions, mixed units, exact subset membership and invalid units using fixed numerical arrays. Check the existing #205 test, reporting tests and repository checks. Do not change training, model code, archived results or issue state.

### Review

- Saved the [retrospective](../experiments/lessons.md) and linked it from the [shared lessons](lessons.md) and the experiments index. Checked all 202 dated READMEs against the canonical log, with 200 literal directory matches. Verified the table against the archived CSV and JSON, including 24 reported values and six reference scores. The review used existing evidence without rerunning old experiments.
- The [GitHub snapshot](presto-open-issues-2026-12-18.md) includes 55 open issues, 54 besides #205. Verified the listed commit ancestry. No issues were edited.
- For #205, four fixed-value regressions failed before the reporting correction. All nine focused tests then passed, including five new tests, the existing V6 regression and related report checks. Focused Ruff, formatting and type checks passed. This changes isolated reports only. Historical scores were left intact and their potential exposure remains unquantified.
- Serial `./test.sh -q` had 1,025 passes and the same seven [failure names as the clean baseline](../experiments/2026-12-18_0710_codex_presto-recovery-controls/results/verification.json). The 833 errors from `./lint.sh` matched the [baseline log](../experiments/2026-12-18_0710_codex_presto-recovery-controls/launch_logs/reference-lint.log) byte for byte. Local logs are under `/private/tmp/presto-archive-review-Zz55W8`.

# 2026-12-18 Hybrid panel v2

Build an opt-in, versioned result interface around the existing public predictors. Keep the original adapter, model parameters, package version and benchmark sources unchanged. This is an interface release. There is no new fitting, prediction experiment or change to the biological models.

### Design and checks

- [x] Inspect the existing observation schema, output names, public prediction APIs and version conventions.
- [x] Implement a typed output catalog for molecular, processing, presentation, MS, population and individual results. Expose the applicable sample inputs, assay family and result kind independently of the native score. Reject unclassified names. Keep auxiliary identities outside the panel.
- [x] Add a v2 report for existing panels and a drop-in wrapper for public calls. Preserve native values, uncertainty, source and status. Include only the relevant measurement fields in each description. Keep reported endpoints, native method selection, and unknown or conflicting methods distinct. Do not infer a selected candidate from an unlabelled multi-candidate result.
- [x] Keep inferred surface display, detection, and intensity separate. Mark the existing quantity alias even after serialization. Prevent partial or missing receptor data, fallback tracks, mislabelled transport and diagnostic values from silently passing strict retrieval. Expect a stable JSON metadata view with no raw sequences, labels or score tensors.
- [x] Test with typed request fixtures, fake public calls and a small existing native MS-only panel. Verify that filtering the returned readings leaves the original outputs unchanged. Check the input catalog, missing values, protocol scope, aliases, uncertain methods, source attribution and alignment errors.
- [x] Document usage and limitations. Run focused static checks, repository lint and the serial test suite. Compare existing failures with the local base logs.

### Review

The [v2 interface](../inference/hybrid_v2.py) adds typed per-result descriptions, strict retrieval, selection and JSON metadata. Both [guide examples](../docs/hybrid_panel.md#hybrid-panel-v2) ran successfully with a stub backend. The original adapter still matches its archived source hash. No model parameters or training logic changed.

All 24 panel tests passed on the final files, including 17 [v2 tests](../tests/test_hybrid_v2.py). Targeted Ruff, formatting and ty checks passed. The serial repository run collected before the final two tests had 1,018 passes and seven failures. The failure names match the [clean-commit list](../experiments/2026-12-18_0710_codex_presto-recovery-controls/results/verification.json). The final lint log matched the previous 833 findings byte for byte. Local verification logs are in `/private/tmp/presto-hybrid-v2-0ZOTxo/`.

# 2026-12-18 Presentation and observation inputs

Explain the three presentation-related scores and document inputs by sample type. Separate the dependencies of a fully specified result from the arguments accepted by the current software. Check the optional identity outputs, receptor fallbacks and assay settings. Documentation only.

- [x] Inspect the panel, the identity outputs and the validated observation schema.
- [x] Cross-reference each input group with the available readings and measurement context.
- [x] Verify the table and source links and record the limits of the review.

### Review

The [input matrix](../docs/hybrid_panel.md#inputs-by-sample-type) covers the simultaneous V8 panel and distinguishes optional identity outputs, docking, population fallback and single-endpoint exceptions. Checked the named outputs and fallback conditions in source, all table widths and 35 local links. All seven adapter tests passed. No changes to the predictors or new performance claims.

# 2026-12-18 Affinity measurement definitions

Clarify how the proposed panel names binding results and records their method. Use the existing B2 and V8.6 code and assay definitions to distinguish recorded information from model defaults. Limit changes to documentation.

- [x] Compare the assay schema, registered B2 tracks and V8.6 selection rules with measurement definitions.
- [x] Distinguish concentration endpoints, source approximations, qualitative outcomes and protocol fields in the output table.
- [x] Verify track examples, field names, links and the current adapter tests.

### Review

The [affinity definitions](../docs/hybrid_panel.md#which-affinity-measurement) separate endpoint, method and actual readout. Checked all 14 B2 assay descriptors against the V8 selector. Five different Kd tracks, purified EC50 and Kd via EC50 select the same readout. The source label alone cannot establish how the value was obtained. Verified 27 local links and table structure. All seven adapter tests passed. This is a documentation change only.

# 2026-12-18 Hybrid output and input contract

Describe the proposed interface from the perspective of each output. Separate the meaning of the target from its measurement method, list the relevant inputs and say which values are optional, diagnostic, derived or missing. Use the current code to check names and exceptions. Keep the proposal separate from current behavior and from any claim about training performance. This is a design review without model or benchmark changes.

- [x] Check the modular and V8 panel outputs, input consumers and exceptions.
- [x] Document the proposed outputs, input roles, measurement settings and availability.
- [x] Verify the mapping against the current interfaces and identify untested assumptions.

### Review

The [proposed output contract](../docs/hybrid_panel.md#proposed-output-contract) maps 12 groups to sample fields and measurement settings. The review identified different delivery handling between primary and panel responses, an aliased presentation result, a row-dependent processing label and missing per-output candidate identities. All 15 document links and seven adapter tests passed. This was a documentation and source review. No model parameters changed and training performance remains untested.

# 2026-12-18 Hybrid prediction panel

Deliver the first hybrid described in the discussion. Use the existing modular predictions behind a typed panel shared with V8. Document and exercise the split between sequences, categorical context, measurement selectors, measurement modifiers, labels and metadata. The [plan](../experiments/agents/codex/plans/2026-12-18_hybrid-panel-parity.md) defines the benchmark and its limits.

- [x] Inspect V4.9 B2 manifests, archived evaluation, V8 input paths and modular inference outputs.
- [x] Implement and test a typed interface with explicit routes, units, availability, provenance and unmodified score values.
- [x] Verify exact parity, task coverage, alternate-column controls and input separation on frozen validation archives. Keep TEST sealed.
- [x] Distinguish all 7,437 scored response rows from the subset in the family macros, and check fallback counts for each.
- [x] Run repository checks, document the API and limitations, archive results and update the registry.

### Review

The [adapter and routing guide](../docs/hybrid_panel.md) cover 68 fields. The [validation replay](../experiments/2026-12-18_1237_codex_hybrid-panel-parity/README.md) preserved all 897,883 compared entries and caught both deliberate column swaps. Of 7,437 B2 response rows, 7,359 enter the family macros. The corresponding fallback counts are 79 and 30. This verifies reporting compatibility only. No training or TEST access took place.

All seven new tests and the focused static checks passed. The [verification record](../experiments/2026-12-18_1237_codex_hybrid-panel-parity/results/verification.json) lists the seven baseline failures, four additional parallel failures that passed serially, and unchanged repository lint findings.

# 2026-12-18 Presto validation results summary

Use the corrected December 18 validation tables. This is a report on existing results only. No new inference, model selection or TEST access.

- [x] Reconcile selected references, available alternate predictors, scored row counts and the two archived MHCflurry presentation versions. Keep proxy outputs separate.
- [x] Prepare two pages of results plus a V4 architecture page and a compact summary in the experiment directory. Use fixed V4 and V5 averages, the strongest single checkpoint on the six-reference mean, and historical V8.6 L4. Report raw values, percentages against the selected references and matched alternatives, and separate secondary 1:999 PPV.
- [x] Document which historical V4 models contributed scores. Trace one concrete model (V4.9 B2) from the archived input schema and manifest through the observation-specific outputs, compare the other members and verify which fields were scored.
- [x] Check calculations against the source rows. Inspect all rendered pages, extracted text and final links.

### Review of the validation summary

Verified all 67 populated ratios in the [predictor table](../experiments/2026-12-18_0710_codex_presto-recovery-controls/results/presto_predictor_comparison.csv), all five six-task means and the 93.4% V4 comparison using the highest matched external scores. Inspected the three [PDF pages](../output/pdf/presto-validation-summary.pdf), checked extracted values and local links. Matched the [V4 description](../experiments/2026-12-18_0710_codex_presto-recovery-controls/v4-architecture.md) to all eight prediction archives, the 12 B2 endpoints and its T-cell training support. The 7,437 validation rows split into 7,358 with direct track support and 79 fallback rows. Reporting only, with no changes to model code or predictions.

# 2026-12-18 Correct reference selection on the live scoreboard

- [x] Verify the output types against tool documentation, cache producer and canonical validation tables.
- [x] Use NetMHCpan 4.2 BA for Class I IC50 and NetMHCstabpan 1.0 for HL74. Retain MHCflurry as a named alternate. Show CD4 AUROC without a dedicated reference and keep EL comparisons separate.
- [x] Display a distinct complete six-reference mean, leave the seven-output mean unavailable and test missing rows and both rendering paths.
- [x] Add a corrected table for the frozen Presto-only scores, retain the historical calculation as such, annotate the registry and run focused and repository checks.

### Review of the reference correction

Verified NetMHCpan 4.2 BA (0.7584) and NetMHCstabpan 1.0 (0.2903) on the cached validation rows. CD4 stays raw and the six-reference summary is labeled separately. [Revised table](../experiments/2026-12-18_0710_codex_presto-recovery-controls/results/selected_references.csv) covers 55 rows. CLI rendering and four focused tests passed. The full suite passed 996 tests with the same seven baseline failures. All 833 repository lint findings were identical to the prior log. Focused Ruff, formatting and production type checks passed.

# 2026-12-18 Presto historical wins and small migration checks

### Resumed work on matched validation results

- [x] Recover the original scorer output and verify both benchmark file hashes.
- [x] Check the frozen model state, scorer and run metadata against the original trajectory. Require all six scores to match for a reproduction claim. Separate discrepant runs.
- [x] Evaluate fixed, equally weighted combinations of cached Presto validation predictions. Compare against full-coverage specialists with paired intervals, the seven headline metrics and two separately reported long-tail panels.
- [x] Verify with independent artifact checks, focused tests, lint and full suite. Complete the experiment README, plots, manifest and canonical log.

The [experiment plan](../experiments/agents/codex/plans/2026-12-18_presto-recovery-controls.md) freezes the comparisons before running them. Preserve existing V8.7 work and the sequence, processing, receptor and terminal assay interfaces. No push or full run.

- [x] Read the registry, prior decisions and validation code. Identify candidate historical controls and changing references.
- [x] Recompute historical wins on consistent metrics, separating outputs, training budgets, checkpoint selection and ensembles.
- [x] Correct the live scoreboard's mismatched comparisons. Report pooled and macro T-cell metrics separately, compare weighted within-detector HL74 to the best matched reference, keep optional 1:999 results outside the seven-output average, and test missing input behavior.
- [x] Run generated sampling and readout controls on Colab after automatic approval blocked transferring the checkpoint and data.
- [x] Check the original validation metrics locally and measure uncertainty on paired frozen predictions.
- [x] Verify code, archive results, explain limits and give a migration decision.

### Review of the recovery checks

[Report and plots](../experiments/2026-12-18_0710_codex_presto-recovery-controls/README.md). A missing optional resolver reproduces all 24 published L4 scores. Its remote cause was not recorded. Live validation now checks all four domains and fingerprints the resolved input. The strongest new Presto-only combination reached 89.38% on the seven headline metrics. Including the specialist itself reached 95.85%. Only Class I IC50 cleared the headline reference, with inconclusive single-study results. No promotion or TEST access. All 63 combination comparisons regenerated. Focused tests passed 90/90. The full suite had 995 passes and the seven known failures on the unchanged commit. Lint matched the prior 833 findings. Changed production files pass focused lint, formatting and Python 3.12 type checks.

# 2026-12-17 Presto V8.6 General I/O Audit & V8.7 Class II + Wiring Fix Spec

Full audit & spec: [docs/v86_general_io_audit.md](docs/v86_general_io_audit.md)

- [x] **Level-2 Corpus Coverage Audit** (`artifacts/2026-12-17_presto-v12-unified/`, `8.39M` rows across 17 shards): Audited every sequence input, biological modulator, terminal assay modulator, and output endpoint. Caught `grooves_on_same_chain = None` on `100%` of MHC rows, `848k` prefixed `ctx.interventions` silently dropped (`transfection:HLA-DM`, `transduction:CIITA`, `inhibitor:proteasome`), `0%` T-cell protocol / TPM / `tm`, sparse `pH/T/koff/kon`, and `43k` NK rows with `coreceptor="unknown"`.
- [x] **Level-4 Live Checkpoint Counterfactual Audit** (`V86_unified_v12_s42` Step 1,000 EMA): Verified exact `0.0` causal wall isolation across Q0/Q1/Q3/Q4/Q5, strong Class I binding (`IC50 I = 75.1%`) & `CD8↔CD4` separation (`-9.76` / `-7.39`), strong 10-axis MS (`RT=0.934`, `IM=0.702`), AND caught: (a) `delta_load` inverting Class II `c_pres_phys` (`DR01_ha` `-4.43` < `DR01_rnd` `-3.27`!), (b) `pmhc_tcr_*` blind to CDR3 mutation (`Δ=0.002`), (c) `predict_panel()` missing `coreceptor_docking`, (d) `delivery="peptide"` `-4.37` bias, (e) `trypsin_K < trypsin_L` inverted Q1 specificity.
- [x] **Tier 1 Silent Bugfixes**: Hydrated `grooves_on_same_chain` unconditionally in `ensure_4domain_mhc` & `resolve_mhc`; added `parse_intervention_name_and_sign()` + 6 Ensembl 110 proteins (`IFI30`, `IL2`, `PSME1`, `PSME2`, `TLR2`, `TLR3`) in `data/biology_sequences.{py,json}`; split `c_delta_load = c_delta_wt + c_delta_ctx` with `pres_wt_delta_bound` + `pres_residual_l2_weight` (WT-only, never penalizing KOs) and removed OOD `delivery="peptide"` wipe in `_encode_processing_junctions`; fixed `compute_v8_tcr_infonce_loss` to include `endpoint="tcell_response"` + raised `--tcr-paired-batch-size 48`; wired `enrich_tcell_observation_context()`, aligned `_TCELL_PROTOCOL_VOCAB`, hydrated explicit `coreceptor` on `pmhc_quantity:nk_*`, and anchored `tm -> td50 (°C)` & `koff -> ln(2)/(60*half_life)`.
- [x] **Tier 2 Class II Q0, Stability & Training Fixes**: Added dense 1-aa contiguous shift scan (`use_dense_shift_scan`, `w0 ∈ [6, 10]`), groove-conditioned localized pocket routing (`groove_conditioned_contact`), balanced 50/50 Class I/II slot entropy, same-locus Class II `AlleleSwapPool` (`min(id1, id2) < 0.94`), `k_hard_cls2_max`, `class2_parent_length_fraction=1.0`, `monoallelic_cls2_warmup_frac`, pure-Q1 `compute_v8_enzyme_contrast_loss`, temperature-smoothed `sqrt(n)` stability sampling (`_sample_sqrt_stratified` fixing the 2-row Class II radio bucket takeover caught in `V8.6` closeout), and live `paired_tcr_probe` / `q1_enzyme_probe` / `general_io_probe` in validation.
- [x] **Tier 3 Upstream Hitlist Issues & Verification**: Filed `pirl-unc/hitlist#1615` (physical covariates + `Tm`/`koff`/`kon`), `#1616` (NK/KIR `coreceptor` + T-cell protocol covariates), and `#1617` (subcellular localization + TPM linkage). Closed out completed `V8.6` Step-1,500 baseline (`78.2%` IC50 I, `10/10` Causality) in `experiments/experiment_log.md` and froze reproducible `V8.7` launch bundle (`experiments/2026-12-17_2230_antigravity_presto-v87-class2-dense-scan-and-io-fixes/`).

### Review (V8.7 Verification)
- **Tests:** `80 passed in 24.49s` across `tests/test_presto_v8.py` (44/44 incl. 3 new V8.7 Tier 1/2/InfoNCE/enzyme-contrast suites), `tests/test_corpus_builder_v12.py`, and all `tests/test_v6_*.py`.
- **Lint & Typecheck:** `ruff check`, `ruff format --check`, and `ty check --error-on-warning` all pass with `0` diagnostics across all 8 modified Python files (`data/biology_sequences.py`, `data/ectodomain.py`, `models/presto_v8.py`, `training/allele_swap.py`, `training/on_the_fly_decoys.py`, `training/train_v8.py`, `scripts/runplz_presto_v6.py`, `tests/test_presto_v8.py`).
- **Bugs Caught During Verification & Closeout:** (1) `ep == "tm"` anchor initially missed `td50`'s `* 25 + 50` °C scaling (fixed by delegating to `_predict_binding_or_stability("td50", ...)`), (2) `_auroc` undefined in new `paired_tcr_probe` (fixed to `roc_auc_score`), (3) `compute_v8_enzyme_contrast_loss` called `_encode_processing` instead of `_encode_processing_junctions` (fixed), (4) `V8.6` Step-1,500 closeout revealed uniform `_sample_stratified(stab_buckets, 20)` over-sampling a 2-row Class II radio bucket 1,500× while starving 23,960 Class I radio rows to ~2/step (fixed via `_sample_sqrt_stratified`).

# 2026-12-12 Presto v6 follow-up audit

Review the published v6 head, with separate evidence for completed v3, v4 and in-progress v4b runs. Audit the prior issue resolutions, what the four release checks actually test, checkpoint compatibility and reported comparisons. Preserve concurrent changes. Use only aggregate run artifacts and isolated software tests, with no training, new evaluations on data or TEST access.

- [x] Pin the PR revision and reconcile the issue history, plans, registry and latest logs.
- [x] Trace the changes from source to plotted evidence. Check claims against measurables, test coverage and counterexamples.
- [x] Run focused regression checks and lint, verify the findings and record high-priority gaps on the PR without duplicating existing reports.

## Review

Reviewed [PR #202 at 78156a87](https://github.com/pirl-unc/presto/pull/202#issuecomment-7661543589). Verified the posted review and the four new issues on GitHub. Retain v5.2 as a reference. The v6 architecture now supports distinct functional rankings and route inputs. The current release report cannot establish parity, generalization or the proposed causal interpretations.

- [#214](https://github.com/pirl-unc/presto/issues/214) covers incompatible offline checkpoint loads and mixed figures. At v3 step 6,000 the offline report had 47 missing and 3 unexpected keys. Original Class I 1:999 Pres and MS_Obs were 0.2302 and 0.2407.
- [#215](https://github.com/pirl-unc/presto/issues/215) covers missing evidence reported as a pass. Using the original v3 history changes both Gate 2 booleans to false. HL74 declined 0.0350 from peak and the Class II 1:99 MS_Obs versus Pres gap was 0.0584.
- [#216](https://github.com/pirl-unc/presto/issues/216) covers overstated holdouts. Aggregate catalog checks found shared MHC groove pairs in 718 rows of the reconstructed local seed-42 Class I elution pool and 110 T-cell training rows. This does not establish validation peptide reuse.
- [#217](https://github.com/pirl-unc/presto/issues/217) covers inconsistent host selection in v4b. Valid synthetic rows with differing immune and MHC species exposed divergent routing. Prevalence in the runs is unknown.
- Read the saved v4 and v4b M validation trajectories from the existing volume. At step 1,000 v4b improved Class I 1:99 Pres (0.3690 to 0.3970), while Class II Pres fell (0.2083 to 0.1583), Class II IC50 Spearman fell (0.4066 to 0.3082) and clean HL74 fell (0.2162 to 0.2054). The L run had no saved validation at review time. Its CLI used a different LR and GPU.
- On an isolated source snapshot, `./test.sh` passed 42 focused tests. Synthetic checks additionally exposed the #203 tie and post-filter ratio edge cases. Ruff passed, while `./lint.sh` stopped at 604 ty diagnostics. No model changes, remote runs or sealed TEST access.

# 2026-12-12 PrestoV6 v4 — Codex-Aligned Mechanistic & Predictive Upgrade

Spec: [2026-12-12_presto-v6-v4-codex-mechanistic-upgrade.md](experiments/agents/claude/plans/2026-12-12_presto-v6-v4-codex-mechanistic-upgrade.md)

- [x] **P0 (In Flight on Colab A100):** `V6_v3_audited` (`M_5.3M`, step 1,200/6,000, ~4.1–4.5 s/step, 8.1 GB VRAM; step-1k jumped `1:99 I 0.254->0.389`, `II 0.042->0.158 (MS=0.225)`, `IC50 I 0.553->0.615`). Diagnosed hidden `1,941` `1014192`/`1014194` rows disguised as `bd:stability_half_life` (`assay_id 1621688..1630645`, median `0.80 min`) + unscaled °C `td50` spikes (`stab=2.11`) + unregularized Q4 `ms_response` absorbing `+6.7pp` Class II signal.
- [x] **P1–P4 Architecture (`models/imgt_groove.py`, `models/presto_v6.py`):** Pure sequence-only IMGT profile alignment (zero `mhc_class` hint), 5-route parallel-flux Q1→Q2 `logsumexp`, pure-physics `log_n_surface_physics` readout, detached Q4 IP-recovery `log10_hl`, distinct per-family T-cell heads (`pmhc_multimer`, `soluble_factor_release`, `activation_or_proliferation`, `cytotoxicity`).
- [x] **P1–P2 Training (`training/train_v6.py`, `training/on_the_fly_decoys.py`):** Quarantine `1014192`/`1014194` from absolute regression & cross-study ranking, normalize °C `td50`/`tm` loss scale (`0.1×`), add `pres_residual_l2_weight` & `ms_response_elution_l2_weight` with microbatch parity, native `PrestoV6` GPU hard-negative mining (`select_hard_decoys`), and batched `apc_quantitative_contrast` loss (Shapiro 2025 KOs, HLA-DM/DO, ERAP, TAPBPR, MAPP).
- [x] **P2+P4 Runner & 4 Release Gates (`scripts/runplz_presto_v6.py`, `training/v6_release_gates.py`):** Wire `quantitative_apc_contrasts_v2.parquet` + `mechanistic_processing_v1.parquet`, `unified_parent_length_fraction=0.70`, gentle HNM (`k_hard=0->2`), and Codex's 4 Release Gates (pure-physics PPV, Cys double-dissociation + IC50 independence, seq-only class-label invariance, KO counterfactual probes).
- [x] **Verification:** `40 passed in 12.84s` across all 7 V6/Wave8/decoy/IMGT test suites (`tests/test_v6_v4_codex_gates.py` + `test_v6_audit_regressions.py` + `test_v6_unified_causal_presto.py` + Wave 8/IMGT/OTF), `ruff check` & `ruff format --check` 100% clean across all 8 modified files, `ty check` 0 diagnostics across all 5 V6 modules/scripts/tests.

# 2026-12-12 Presto architecture assessment

Assess whether the current v6 design can support Presto's intended predictions and biological interpretations. Use the published revision as the baseline, distinguish pending local edits, and avoid changing code or accessing protected examples.

- [x] Establish the project goals from the README, technical report and pan-species plan. Check PR #202 against the supplied run update.
- [x] Map each goal to model inputs, computation, training signals, evaluation and available aggregate results. Check which previous findings still apply to v2.
- [x] Distinguish predictive performance from causal interpretation, verify source references and record the assessment here.

## Review

Reviewed PR #202 at `53ec0cd8` against `docs/pan_mhc_pan_species_strategy.md` and local aggregate validation logs. The step-4,000 v2 checkpoint improved IC50 and 1:99 presentation relative to step 1,000, while clean half-life correlation declined. Class II presentation still trails the warm-started W8B2 reference. Different training histories prevent an architecture-only comparison.

Keep the shared predictor. The five route weights enter loading through one scalar, several functional readouts differ only by offsets, and elution alone cannot calibrate surface abundance. Require independent checks of these claims and held-out groups before interpreting mechanisms or species transfer. Verify #204 before comparing model sizes. Local edits to the training and model paths postdate the reviewed snapshot and have no bearing on the reported validation.

An isolated snapshot passed 25 targeted cases via `./test.sh`. Ruff passed, while `./lint.sh` failed at ty with 603 diagnostics. No training, TEST access or implementation edits for this assessment.

# 2026-12-11 Presto v6 GitHub review

Scope is a review of the published PR stack and plans. Preserve local edits, leave implementation unchanged and avoid remote jobs, training and held-out data access.

- [x] Identify the active v6 PR, its base branches, design documents, existing discussion and related open issues.
- [x] Check the published code against the promised inputs, outputs and evaluation protocol. Trace launcher, adapter, loss, validation and artifact paths. Distinguish deferred milestones from silent failure.
- [x] Check concrete counterexamples using source inspection, focused tests and small synthetic fixtures on a clean snapshot. Record what the repository lint and test scripts cover.
- [x] Recheck the head and existing reports. Publish distinct, reproducible findings on GitHub with impact, pinned evidence and acceptance criteria. Verify links and summarize priorities here.

## Review

Reviewed #202 through `90e908ac`, with #201 at `e2e609db` and #200 at `2fbfa252`. Verified the text and links of 11 open issues (#203–#213) and comments on [#200](https://github.com/pirl-unc/presto/pull/200#issuecomment-7644823447), [#201](https://github.com/pirl-unc/presto/pull/201#issuecomment-7644815042) and [#202](https://github.com/pirl-unc/presto/pull/202#issuecomment-7644884569).

- Resolve empty PPV evaluation (#203), hardware-dependent loss (#204), resume identity and state (#211), and run collisions (#212) before comparing sizes. The remaining issues cover labels, ranking groups, candidate and batch dependence, assay and host routing, and Wave 9 source and split coverage.
- On an isolated snapshot, `./test.sh` passed 25 focused cases across v6, Wave 8A/B, Wave 7 assay and T-cell tests and Wave 6. Synthetic fixtures reproduced the review findings. No training runs or held-out data access.
- `./lint.sh` passed Ruff and failed ty. Compared with the base, 602 diagnostics were unchanged and one was added for `tomllib` under the configured Python 3.9 target. [CI](https://github.com/pirl-unc/presto/actions/runs/48932912486) failed before tests because ty was missing and the docs job stopped at 40 warnings. Both also occurred on the base.

# 2026-12-10 Presto v5.1 (Wave 7) — Hitlist 2.109.0 Full Quant MS + Mechanistic Processing, All-Parquet Val & Biologically Factored T-Cell Context

- [x] **Spec**: Write unified biological DAG & stacked PR spec to [2026-12-10_wave7-hitlist2109-unified-biology-spec.md](experiments/agents/claude/plans/2026-12-10_wave7-hitlist2109-unified-biology-spec.md).
- [x] **Wave 7 PR 1 (`#196`) — Full `hitlist 2.109.0` Quant MS (20 paired/MAPP datasets, `302,390` leak-free rows) + Mechanistic Processing (`20` Morozov TAPBPR + Marijt TEIPP rows)**: Generalized `data/quantitative_processing_ingestion.py`, wired `control_pathways` + `mapp_proteasome_relative` in `training/apc_contrasts.py`, staged `quantitative_apc_contrasts_v2.parquet` & `mechanistic_processing_v1.parquet` (`test_accessed=False`) on Modal Volume, verified `18/18` tests + `ruff` clean.
- [x] **Wave 7 PR 2 (`#197`) — Retire Legacy `.jsonl` Val Suites → ZSTD Parquet + Isolated Per-Assay-Type Eval**: Converted all 7 held-out val suites to ZSTD Parquet (`74.16 MB → 2.77 MB`, exact row-by-row round-trip parity, staged on Modal Volume), wired `training/isolated_assay_eval.py` (9 binding, 4 stability, 7 T-cell families) into `evaluate_model()`.
- [x] **Wave 7 PR 3 (`#198`) — Streamlined T-Cell Biological Context & Delivery Gating (Immunogenicity, TCRs Deferred)**: Added optional `in_vivo_exposure`, `culture_protocol`, `apc_context` on `Context`, canonical Hitlist/IEDB/CEDAR context mapper (`data/tcell_context_mapping.py`) with automatic provenance enrichment in `Presto.forward()`, delivery-gated processing supply (`preformed_pmhc`/`peptide`/`T2` → `0.0`), distinct `tcell_multimer_binding` vs `tcell_functional_response` outputs, `W7A_w6c_hitlist2109_v2_mech` + `W7S_scale_d384_L6_4k` presets, and `live_dashboard.py` tracking.
- [ ] **Wave 7B (`#199`) — Deconfounded `MS_Obs = Pres + MS_Bias` & Biological Priors Across All 7 Hitlist Modalities** ([spec](experiments/agents/claude/plans/2026-12-10_wave7b-multimodal-ms-bias-and-biopriors-spec.md)): Ingest 4-protease Bekker-Jensen `bulk_proteomics_4enzyme_v1.parquet` (`~160k` same-protein matched rows, embargo-clean), enable `bulk_observation` + `untyped_mhc_ms_observation`, add `elution_listwise_target="ms_observation"`, `class2_register_temp`, `compute_ms_bias_audit`, and run controlled 3-arm biological-priors experiment (`W7B1` pure structural/data vs `W7B2` hybrid vs `W7B3` strong decorr + sharp Class II core) on Google Colab GPUs.
- [ ] **Wave 7 Colab Launch**: `W7A` (`task-4230`, live on Colab L4 #2) → `W7S` (`31.36M`, `4k` steps) → `W7B1..W7B3` strictly on Google Colab GPUs (`0` Modal GPU spend).

# 2026-12-07 Presto v5.0 Unified Physics & Shared-Representation Roadmap + `v4.10` Live Campaign

- [x] **Active `Presto v4.10` (`presto-v410`, 4 `H100!` `_r2` arms + full eval & closeout)**: All 4 arms evaluated (`C1` @3500, `C2` @3000, `C3` @2500, `C4` @3000), fixed 1-line `feature_inputs(model)` bug on `bio_prior_anchor_loss` (+ regression test), closed out in `README.md` + `experiments/experiment_log.md` + plots. Headline: **7/7 KO/OE `bio_priors` PASS 4/4 (`B2M_KO` fixed `-0.52..-0.87`)**, **NEW ALL-TIME Cls I `1:999` (`C4` `0.2166`, 8/9 `bio_priors`)**, **NEW single-seed `IC50 I` (`C2` `0.8111`) & `half_life` (`C2` `0.5796`, peak `0.5851`)**, diagnosed PU false-negative mining on blind top-k HNM (`C1 > C2 > C3` on nonlinear `1:999`).
- [x] **Write comprehensive `Presto v5.0` unification spec** ([2026-12-07_presto-v50-unified-architecture-roadmap.md](experiments/agents/claude/plans/2026-12-07_presto-v50-unified-architecture-roadmap.md)) covering all 6 pillars, exact `hitlist 2.81.0` corpus counts, controlled `H100!` phase-by-phase ablations, and failure-diagnosis followups.
- [ ] **Pre-Phase Data Audit**: Audit `koff` (`42`), `kon` (`26`), `td50` (`528`) for unit outliers; audit `tcell_response` `delivery` metadata coverage; audit `hitlist 2.81.0` `bulk_proteomics.parquet`, `other_assays.parquet` degradomics/proteasome, `specimen_lineage`, and paired `vdjdb`/`mcpas` TCR rows.
- [ ] **Phase 1 (`P1`) — `UnifiedPocketBilinearBasis` (`-420k` params, `+same_chain`)**: Replace 3 separate pocket bilinears (`direct`, `stability`, `elution`) with 1 shared `pep_u`/`mhc_v` basis + task heads (`elution_basis_grad_scale` ablation `0.25` vs `1.0 + private R=8`), unit-test, run 3-arm `H100!` ablation + rare-allele zero-shot check + failure followup.
- [ ] **Phase 2 (`P2`) — `ThermodynamicKineticCore`**: Couple bounded `log10_kon` + `log10_koff` → `log10_kd` (`AssayMeasurementLayer`), `half_life` (`-1.9373 - log10_koff` + temp/method offset), and `td50` (`T_m0(allele) + ΔG/t1/2`), ablate hard vs soft-residual (`δ_coop`), validate + failure followup.
- [ ] **Phase 3 (`P3`) — Context-Preserving, Delivery-Gated T-Cell Supply**: Fix `Context()` wipe in `models/presto.py:4792`, pass orthogonal `(pooled_aff, pooled_stab, pooled_proc_and_edit)` gated by `delivery` (`preformed_pmhc=0`, `peptide`, `endogenous/protein`), validate on endogenous vs pulsed T-cell + T-cell `bio_priors`.
- [ ] **Phase 4 (`P4`) — `SharedTCRBulgeSurface`**: Unify TCR-facing bulge surface (`bulge tokens + MHC helix top + phys8 + thymic index`) across repertoire-marginalized `tcell_response` and paired-TCR `tcr_binding`/`tcr_response` (`29.7k` VDJdb/McPAS rows), validate + epitope-skew followup.
- [ ] **Phase 5 (`P5`) — `UnifiedAntigenProcessing` (`-1.37M` params) + Degradomics**: Consolidate 5 processing modules (`2.32M → ~0.95M`) into 1 APC-FiLM Conv1d backbone with explicit `N-cleave / C-cleave / internal-survive / transport-load` heads + non-MS proteasome/MAPP supervision, validate + failure followup.
- [ ] **Phase 6 (`P6`) — `bulk_proteomics` (`digest` vs `ms_response`) + `specimen_lineage` + Causal Cross-Endpoint Negatives**: Supervise `ms_response` via `bulk_observation` (routing tryptic `K/R` to `digest`!), relax `ms_response_elution_l2`, apply `specimen_lineage` reanalysis weighting, ablate causal `non-binder → Pres=0 / T-cell=0` negatives, validate + failure followup.
- [ ] **Phase 7 (`P7`) — Integrated `Presto v5.0` Scale-Up & Multi-Seed Ensemble**: Combine all validated winners, verify `~11.5M` unified model across full `hitlist 2.81.0` corpus on `H100!`, close out canonically.

# 2026-12-06 Presto v4.8 & Next Backlog (`v4.9` + Hitlist `v2.78.1` + GitHub Issues)

- [x] Write prospective spec [2026-12-06_presto_v48_tail_ppv_sota_spec.md](experiments/agents/claude/plans/2026-12-06_presto_v48_tail_ppv_sota_spec.md).
- [x] Add `--only-binding` flag to `data/corpus_builder.py`, rebuild `binding_and_stability_cls{1,2}.parquet` + `censoring_audit.json` on latest `hitlist 2.78.1` (`2026-12-06T04-13-19Z`) with `CensorScreenPolicy.lab_assay_default()`, and upload updated shards to Modal Volume `presto-checkpoints`.
- [x] Create canonical `2026-12-06_0945_antigravity_presto-v48-deep-tail-polish-censoring` bundle and launch 3 parallel detached `H100!` arms (`A1_k8_f125_msl2`, `A2_k8_f150_proc065`, replacement `A3_k8_f150_proc065_untyped2`; `3k × bs=256`, warm-started from `v4.7` `last.pt`).
- [x] Monitor live VAL curves, compute 3-seed `v4.8-Ens3` from saved `.npz` dumps, generate plots, and close out in `README.md` + `experiments/experiment_log.md`.
- [x] Verify `#165` (`mhcseqs.IMGT_PAN_CLASS_POCKET_SLOTS` live parity with `mhcseqs==2.45.0`, `3/3` tests passing), implement Hitlist `v2.78.1` full ingestion + biological-prior/connectivity & chunked SDPA fixes (`ruff` + `34/34` tests passing), rebuild full `v2.78.1` corpus (`6.16M` rows, `+261k` `HLA-DM`, `+41k` `CIITA`, `host_protein_sequences.parquet`, `human_thymic_index_v1.npz`), and stage on `presto-checkpoints:/2026-12-06_full-hitlist278-v2-parquet/`.
- [ ] **`pirl-unc/presto#165` git merge**: Merge verified branch `presto-omni-imgt-pocket-slots-165` (`a0e615c2`, PR `#166`) into `main` to close `#165` on GitHub.
- [x] **Launch, complete & close out `Presto v4.9`** (`2026-12-06_1435_antigravity_presto-v49-maxdata-bio-priors-topology`) on max-data `hitlist 2.81.0` + `mhcseqs 2.49.0` + `netmhcstabpan` (`6.22M` rows, `2.83×` `half_life`, `+47%` Class II T-cell) with all 6 biological-prior fixes, `1:12` OTF + 50/50 Class II `13–19`-mer core decoys, `grooves_on_same_chain` topology ablation (`B1` vs `B2`), and `#186` `monotone_calibrated` ablation (`B2` vs `B3`).
- [ ] **Plan & launch `Presto v4.10`**:
  - Make `groove_topology_embedding=True` default (`B2` beat `B1` across Class II `1:999` `+0.0250`, 7/7 Class I `1:99` checkpoints, `half_life`, and RM Proc I).
  - Consume `hitlist 2.80.0` Wave 3 `specimen_lineage` (`81.52%` human MS coverage) for cross-study pooled reanalysis deduplication & cohort sharing, plus optional `bulk_proteomics.parquet` (`2.05M` HeLa peptides) for MHC-free `digest + ms_response`.
  - Close the Class I `1:999` gap (`0.1938`/`0.2046` vs `0.2288–0.2321` SoTA) via hard-negative mining / deeper OTF or `bs=256` grad-accum (`2 × 128`).
  - Harden `APCState` residual bypass so `dPres_I_B2M_KO < 0` strictly (4/4 arms) and separate `cytokines:IFNG` yield shift from immunoproteasome selectivity.

## Review (`2026-12-06` — `Presto v4.9` Closeout)
- **All 4 `H100!` `_r4` arms (`B1`, `B2`, `B3`, `B4`; `3,500 × bs=192`, `1:12` OTF, `peak_vram 62.8–67.5 GB`) + `v4.9-Ens3_nonlin`, `v4.9-Ens2_topo`, `v4.9-Ens4_all` completed & closed out (`test_accessed = False`):**
  - **FIRST TIME BEATING NetMHCIIpan 4.3 ON CLASS II `1:999` PPV (`0.2417`):** `B2` **`0.2583`**, `B3` **`0.2667`**, `B4` **`0.2417`** (tie), `v4.9-Ens3_nonlin` **`0.2500`**, `v4.9-Ens2_topo` **`0.2583`**, `v4.9-Ens4_all` **`0.2667` (`+0.0250` over SoTA!)**.
  - **NEW ALL-TIME PRESTO RECORDS:** Class I `1:99` **`0.5367`** (`v4.9-Ens3_nonlin`, `+0.0205` over NetMHCpan 4.2, `+0.0316` over MHCflurry 2.3), Exact `IC50 I` **`0.8116`** (`+0.0322` over MHCflurry 2.3), Class II `1:99` **`0.4083`** (`B4`) / **`0.4000`** (`Ens3/4`, `+0.0250` over `v4.8`), and purified Class I `half_life` **`0.5654`** (`B2`) / **`0.5622`** (`Ens3`, `+0.074` over `v4.7` `0.491`).
  - **Clean `grooves_on_same_chain` win (`B2` vs `B1`):** `topo=True` lifted Class II `1:999` `+0.0250` (`0.2333 → 0.2583`), swept 7/7 checkpoints on Class I `1:99`, won `half_life` (`+0.0075`), and won APC/Expanded/RM I Proc (`+0.0125`).
  - **Clean `#186` `monotone_calibrated` finding (`B3` vs `B2`):** trades `-0.031 / -0.026` exact `IC50` Spearman when fresh-trained for 3.5k steps, but wins BOTH `1:999` tails (`0.2046` Cls I, `0.2667` Cls II), best Class II `<=500 nM` RMSE (`0.7374`) & Acc (`0.7385`), and top `CD8+` T-cell (`0.6612`).
  - **Bio-prior probes:** 4/4 pass exact zero `B2M_KO → Cls II`, negative `TAP1_KO` & `CIITA_KO`, positive `HLA-DOA_KO` & `HLA-DM` transduction; flagged residual `B2M_KO` bypass (`3/4` arms slightly positive) and negative `IFNG` baseline yield for `v4.10`.

## Review (`2026-12-06` — `Presto v4.8` Closeout)
- **All 3 `H100!` arms (`A1`, `A2`, `A3`) + `Presto v4.8-Ens3` completed & closed out (`test_accessed = False`):**
  - **Macro Class I `1:99` (`Pres == MS_Obs`):** **`0.5314` (`v4.8-Ens3`)** / **`0.5300` (`A2`)** / **`0.5264` (`A3`)** — clearing BOTH NetMHCpan 4.2 (`0.5162`, `+0.0152`) and MHCflurry 2.3 (`0.5051`, `+0.0263`), `+0.0727` over `v4.7` `Pres` (`0.4587`) with exact `0.0000` `Pres`–`MS_Obs` gap.
  - **Macro Class I `1:999` (`Pres == MS_Obs`):** **`0.2116` (`A3`)** / `0.1946` (`Ens3`), cutting the gap to NetMHCpan (`0.2288`) by 74% (`-0.0650 → -0.0172`).
  - **Macro Class II `1:99` / `1:999` (`Pres == MS_Obs`):** **`0.3833` (`A2`)** / **`0.2250` (`Ens3`)** (`+0.0416` on `1:99`, cutting the `1:999` gap to NetMHCIIpan `0.2417` in half to `-0.0167`; `1:99` still `-0.0500` behind `0.4333`).
  - **Exact `IC50 I` (`n=169`) / `IC50 II` (`n=1,170`):** **`0.8053`** (`Acc 92.3%`, `AUROC 0.955`) / **`0.6229`** (`Ens3`); **Rank-Matched Proc AUROC:** **`0.7545 I / 0.6663 II`** (`+0.0744` on Class I vs `v4.7`).

# 2026-12-05 Per-Lab & Length-Aware IC50/KD Censorship Inference

- [x] Reverse-engineer non-round Sette/Sidney ceiling spikes (`78.1k` 9-mer, `69.8k` 10-mer, `46.7k` 15-mer = `~700,000 / L nM` mass-concentration top dose × per-allele Cheng-Prusoff factor; `22.6k` `H2-K*b` molar Cheng-Prusoff ceiling; Buus `1.0 nM` / `0.1 nM` tight-binding floors).
- [x] Extend `data/measurement_curation.py` with `infer_lab_key(raw)` and opt-in `CensorScreenPolicy.lab_assay_default()` (`scope="lab_and_study"`, `stratify_by_peptide_length=True`, near-extreme tail tolerance `max_beyond_fraction=0.02`, clamped-spike detection `min_heap_spike_ratio=5.0`), preserving 100% backward compatibility with default `CensorScreenPolicy()`.
- [x] Wire `screen_censoring(..., policy=CensorScreenPolicy.lab_assay_default())` + `curated_measurement()` into `data/corpus_builder.py` and emit `censoring_audit.json` alongside `corpus_receipt.json`.
- [x] Add unit tests in `tests/test_measurement_curation.py`, verify `ruff` + `pytest`, and run live audit on Dec-4 `hitlist 2.77.1` `binding.parquet`.

# 2026-12-04 H100 Occupancy, CPU-GPU Overlap, Centralized Corpus & Non-Human Allele Fixes

- [x] Diagnose `50,081` `pooled_or_over_diploid` MS rows (multi-donor primary tissues vs multi-patient collapsed cell-line pools) and inventory focal processing-mechanism datasets (MAPP, digestion timecourses, Shapiro CRISPR KO, cytokines, drugs, HLA-DM/DO).
- [x] File upstream issue `pirl-unc/mhcseqs#238` (`Gaga-BLA` / `Gaga-BLB1*02:01` / `Gaga-BLB2*02:01` + avian `resolve_pair` + mouse `H2-Ea*p`) and add verified local fallback in `FastGrooveResolver` (`data/hitlist_binding_expansion.py`) recovering `14,470` chicken `PMID 33901176` rows.
- [x] Rename `elution_ms_processing_only.parquet` -> `elution_ms_untyped_mhc.parquet` in `data/corpus_builder.py`.
- [x] Centralize corpus shard discovery & stratum weights in `data/modular_sources.py` (re-exported by `data/corpus_builder.py`, eliminating duplicated `SHARDS`) and route untyped MHC elution MS cleanly to MS-bias-only supervision (`untyped_mhc_ms_observation`) with a dedicated nuisance head (`exact 0.0` gradient into `processing`, `binding`, `stability`, or `encoder`).
- [x] Eliminate per-row GPU kernel launch & H2D `cudaMemcpyAsync` storms in `models/presto.py`, `models/imgt_groove.py`, `models/apc_state.py`, `models/junction_processing.py`, `models/shared_processing.py`, `models/ms_assay.py`, `models/flank_cleavage_cnn.py`, and `training/modular.py` (Waves 1–4: flat `_SpanTensorIndex` & `_FlatValueRef`, vectorized segmented elution bag pooling, single merged post-interaction GEMM pass across all `(q_len, mhc_class)` buckets, shared `pad_sequence` grooves across both cross-attention layers, vectorized 8-anchor `DirectPocketBilinearHead` gather with non-persistent index buffers, batched `assay_layer` track scoring, zero-H2D Class I T-cell bulge slicing, and collapsed `_foreach_norm` syncs).
- [x] CPU-side optimization + true CPU-GPU overlap (`mhcflurry` + `parakeet` patterns): NumPy SIMD byte-table sequence tokenization (`_AA_ASCII_LUT`) with pinned memory, `@lru_cache(maxsize=65536)` on biophysical/flank/IMGT/register helpers, shallow-clone OTF decoy sampler, `CudaBatchPrefetcher` (`training/cuda_prefetch.py`: multi-worker CPU prep + pinned host packing + two-stream CUDA `copy_stream`/`Event` overlap), plus `cudnn.benchmark=True` and `float32_matmul_precision("high")` in `training/modular_run.py`.
- [x] Verify exact `<1e-5` forward & `<1e-4` backward gradient parity (`fp32` + `bf16` autocast: `80 passed` + `ruff` clean) and benchmark live on Modal `H100!` (`NVIDIA H100 80GB HBM3`, `79.19 GB`).

## Review (`2026-12-04`)
- **Live Modal `H100!` (`NVIDIA H100 80GB HBM3`, `79.19 GB`, `torch 2.5.1+cu124`)**:
  - `bs=128`: `1.646 -> 1.040 s/step` (`202.7 -> 322.2 rows/s`, `+59%`), `cudaLaunchKernel` `51,355 -> 27,506` (`-46.4%`), `cudaMemcpyAsync` `4,878 -> 3,080` (`-36.9%`), `gpu_busy` `16.1% -> 32.6%`.
  - `bs=256`: `3.061 -> 1.790 s/step` (`222.3 -> 379.6 rows/s`, `+71%`), `cudaLaunchKernel` `86,812 -> 38,199` (`-56.0%`), `cudaMemcpyAsync` `9,218 -> 4,537` (`-50.8%`), `gpu_busy` `18.3% -> 36.5%`.
  - `bs=512` live E2E (`Parquet + OTF decoys + two-stream H2D overlap`, `wave4_e2e_overlap_bs512`): **`2.791 s/step` (`488.2 rows/s`, `2.41×` vs `bs=128` baseline / `2.20×` vs `bs=256` baseline)**, `37.15 GB / 79.19 GB` VRAM, **`~48.7%` effective GPU busy** (`1,359.3 ms` GPU compute / `2,791 ms` live E2E step; `44.4%` under profiler overhead).
  - Remaining headroom for `>60%` GPU busy: add `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (kills `90–145 ms` `cudaMalloc` stalls), scale to `bs=768` (42 GB free VRAM), and batch remaining non-elution `_pmhc` rows.
- **Verification**: `80 passed` across parity (`test_v40_vectorization_parity.py` incl. `bf16` autocast), zero-confounding untyped MS (`test_elution_processing_and_bag_pooling.py`), chicken Class II recovery (`test_corpus_builder_v2_screening.py`), and core model/assay/T-cell suites; `ruff check` 100% clean.
- **v4.7 Full `H100!` Frontier Run (`2026-12-04_1400_antigravity_presto-v47-full-hitlist276-v2-joint`) — COMPLETED & CLOSED OUT (`2026-12-05`):** Rebuilt v2 corpus against latest `hitlist 2.77.1` Dec-4 bundle (`2026-12-04T19-07-33Z`, `6,156,893` rows across 7 shards, `+560,815` vs Dec 3, `alkylation_state`/`instrument_family` wired into `MSAssayLayer`, `test_accessed=False`), permanently fixed `training/modular_evaluation.py` zero-ordinal `KeyError` (+ regression test), added 25-step JSONL telemetry + periodic `on_checkpoint` volume commits in `training/modular_run.py`, and completed full `10k × bs=256` from-scratch training on Modal `H100!` (`ap-1LBkwaqf4sfSafyF146KiH`, `NVIDIA H100 80GB HBM3`, `30.05 GB` peak VRAM, `1.957 s/step`, `5.65h` E2E, `6.94M` label exposures, loss `0.8808 → 0.1833`). **Headline held-out VAL (`test_accessed=False`):** NEW ALL-TIME SOTA on **`IC50 I exact = 0.8089`** (`+0.030` over MHCflurry 2.3, `+0.051` over NetMHCpan 4.2), **`IC50 I all-344 = 0.9157`** (`RMSE = 0.6542`, `AUROC@500 = 0.9942`), **`ALL Class I = 0.7905`**, and Presto-record **`IC50 II exact = 0.6220`** (peaked `0.6276`); single-seed Class I `1:99 PPV = 0.4762 MS_Obs / 0.4587 Pres` (peaked `0.4798 / 0.4767` @ 7k, beating 3-seed `v4.5b-Ens3` and doubling `HLA-B*13:01` to `0.556`, tying MHCflurry); `RM II Proc = 0.6558` (`+0.073` over NetMHCIIpan 4.3). Diagnosed remaining `1:999` (`0.1727` I / `0.2167` II) + `Class II 1:99` (`0.3417 Pres` vs `0.3833 Aff`) + `RM I Proc` (`0.680`) gap to shallow `1:3` decoys (`focal=0.0`) & `ms_response` absorption -> direct blueprint for `v4.8`. Closed out with 4 verified PNGs, `.npz` score dumps, `README.md`, and `experiments/experiment_log.md`.

# 2026-12-03 Full-Scale ZSTD Parquet Corpus (`hitlist 2.73.1` + All Sources) & `I_only` vs `II_only` vs `Joint` Ablation

- [ ] Spec: [2026-12-03_full_hitlist273_parquet_and_class_ablation_spec.md](experiments/agents/claude/plans/2026-12-03_full_hitlist273_parquet_and_class_ablation_spec.md) — confirm scope with user before coding.
- [ ] Add native ZSTD `.parquet` support to `ObservationIndex` (`data/modular_sources.py`) + unit tests (`ruff` clean).
- [ ] Implement on-the-fly uniform-length (`8–15` I / `11–30` II) + same-protein elution decoy sampler (`training/modular_run.py` + `data/multi_prior_negatives.py`) inheriting full parent `context`/`ms_assay`/`TPM`, strictly `il_key`- & embargo-disjoint + unit tests.
- [ ] Build zero-cap Full-Scale ZSTD `.parquet` corpus from `hitlist 2.73.1` (`2026-12-03T03-46-16Z`: `6.17M` MS, `821.5k` binding incl. `468k` Class II HT, `5.33M` RNA expression, `26.7k` other assays, `20.5M` bulk proteomics) + full IEDB/CEDAR/VDJdb/McPAS/10x T-cell + Rasmussen stability + degradomics; verify `0` VAL/sealed-TEST collisions (`test_accessed=False`) and upload to `presto-checkpoints`.
- [ ] Launch detached 3-arm equal-exposure `H100!` ablation (`A1_class_I_only` `4k` steps, `A2_class_II_only` `4k` steps, `A3_joint_I_II` `8k` steps), evaluate on locked `1:99` PPV + `IC50 I/II` + `Rank-Matched I/II` + cross-class zero-shot transfer, and close out in `experiments/` & `experiments/experiment_log.md`.

# 2026-12-01 Leave No Mass-Spec Entry Behind + Multi-Prior Negatives

- [x] Audit Codex's `2026-11-30` elution expansion and multi-allele summary against code, receipts, and `artifacts/2026-11-30_v41-audited-elution/elution-human-self-expanded.jsonl.gz`.
- [x] Fix identified bugs: strict positive disjointness in `data/hitlist_elution_refresh_v41.py` (`_sample_same_protein_negatives`) and `expand_self_backgrounds.py` (`whole_protein` + `local_disjoint`), multi-mapping (`candidate_junctions`) symmetric expansion + multi-proteome FASTA loading + `--require-uniform-k` in `expand_self_backgrounds.py` / `verify_self_backgrounds.py`, and permanent permutation-invariance + non-overlap + uniform-`k` tests (`ruff` clean, `44/44` tests passing).
- [x] Inventory all `6,110,210` raw rows of `hitlist 2.17.0` (`2026-11-30T14-32-14Z`) and write detailed master plan [2026-12-01_leave-no-ms-entry-behind-and-multi-prior-negatives.md](experiments/agents/claude/plans/2026-12-01_leave-no-ms-entry-behind-and-multi-prior-negatives.md).
- [x] Phase 1a: Implement 5-tier allele recovery (`data/allele_recovery.py` + `data/cell_line_hla_registry.json`, `max_alleles=32`, `host_mhc_types`, `serotypes`, `HAP1` incl. `CALR/CANX KO` contrasts, clonal cell-line & within-PMID propagation, Class Ib, honest `:mono:` tagging) + unit tests (`tests/test_allele_recovery.py`).
- [x] Phase 1b: Implement 10-family multi-prior negative generator (`data/multi_prior_negatives.py` + `data/hitlist_elution_v42_full.py`, `N1–N10`, upfront 15-panel + sealed-test embargo, `bulk_proteomics` `N8`, expression-matched `N3`, length-prior `N6`, detached cleavage-shift `N4`, uniform `K_bce=6` across mapped & unmapped masked-flank groups) + unit tests (`tests/test_multi_prior_negatives.py`) + full 6.11M-row build & independent verification (`1,705,779` elution positives + `163,490` allele-less positives = `12,757,903` rows, 100% verified in `experiments/2026-12-01_1200_antigravity_v42-leave-no-ms-entry-behind/`).
- [x] Phase 1c: Generalize `models/presto.py` `route="proteasome"` to class-aware (`I`/`II`) detached `elution_processing_observation` for truly allele-less MS rows (`N10`) + configurable `elution_bag_norm_power` ($\gamma$) / `noisy_or` bag pooling + unit tests (`tests/test_elution_processing_and_bag_pooling.py`).
- [x] Phase 1d: Implement NetMHCpan/NetMHCIIpan within-2× `PairPool` miner (`data/netmhc_pair_miner.py` + `training/processing_pairs.py` `same_expression_decile` support, `same_protein_affinity_2x` + `cleavage_shift_affinity_2x` + `expr_matched_affinity_2x`, live local `netMHCpan`/`netMHCIIpan` verified) and non-MS MHC binding negative generators (`data/binding_negatives.py`: proteome random, uniform/AA-dist random, IMGT pocket-only scrambled MHC preserving conserved framework & alignment, and distant real-MHC mismatch; right-censored `>` `20–50k nM`) + unit tests (`tests/test_netmhc_pair_miner.py`, `tests/test_binding_negatives.py`), plus filed `pirl-unc/hitlist#1034` for unified canonical species across bundle Parquets.
- [x] Phase 1e: Audited real Hitlist 2.17.0 KO/OE data (Shapiro 2025 HAP1 12-line CRISPR KO panel `PMID 40113210`: `B2M KO` 97.9% WT collapse + 520 non-canonical background survivors, `TAP2 KO` 85.3% loss with `pos<25` signal-peptide doubling `10.4%→19.7%`, `ERAP1 KO` ≥11-mer length shift, `CALR/CANX KO` 84–88% WT survival, `USP7 KO` +132.1% WT gain), fixed inhibitory APM polarity (`HLA-DO`, `USP7`) in `models/apc_state.py` & `training/apc_contrasts.py`, and implemented `data/biological_prior_negatives.py` (bidirectional cross-class MHC swaps `Class I/CD8+ ↔ Class II/CD4+` + Tier 1–3 biological KO/OE counterfactuals & invariance controls with TEIPP/HLA-F/CLIP/delivery/IFNG exception guards + checkpoint vocab gating) + unit/Presto integration tests (`tests/test_biological_prior_negatives.py`, `ruff` clean, `43/43` tests passing).
- [x] Phase 1f: Author comprehensive documentation page (`docs/synthetic_negative_controls.md`, linked from `docs/index.md`) covering all synthetic negative controls across assay types + run controlled 8-arm multi-assay synthetic-negative fraction & schedule layering ablation (`2026-12-01_1420_antigravity_synthetic-negative-layering-ablation` on Modal `H100!`, `ap-ceQPH2LIwAhCAsuuWiqWzT`, `test_accessed = False`, winner `S6_frac15_cosine_decay`), close out in `README.md` + `experiments/experiment_log.md`, and incorporate verified empirical findings into Section 7 of `docs/synthetic_negative_controls.md`.
- [ ] Phase 2: Execute controlled factorial ablation matrix (`A0–A6`) on Modal `H100!` (`test_accessed = False`), close out in `experiments/experiment_log.md`.

# 2026-11-30 Neon handoff and T-cell assay context

- [x] Reconcile the H100 roofline, five fit directories and six expected v4.1 inputs against the experiment records. Record observed progress and any missing artifacts.
- [x] Add an opt-in, zero-initialized MHC-class by coreceptor assay offset. Preserve the shared context projection, historical checkpoint format and track-free recognition. Use the same offset in aligned and register-level scoring.
- [x] Add train-only counterfactual supervision for explicitly typed, concordant positive assays. Keep observed votes intact, scale synthetic supervision by the number of measured rows and restrict synthetic gradients to the new assay offsets. Expose sampling through training controls and the v4.1 entry point.
- [x] Verify both directions of the learned interaction, legacy loading, eligibility exclusions and synthetic gradient isolation. Record results and launch prerequisites.
- [x] Audit the six additional validation files used by the v4.1 evaluator. Verify each digest against the parent preparation manifest and quantify overlaps before treating any staged input as eligible.

- [x] Compare shared, measured-interaction and 10% swap assay offsets on the frozen Omni T-cell validation records. Use the prespecified [calibration plan](../experiments/agents/codex/plans/2026-11-30_coreceptor-assay-calibration.md) and retain row-level validation predictions.

- [x] Score the two saved batch-128 step-500 checkpoints on the frozen affinity validation file. Compare exact IC50 by class at the same training draw count and retain censored observations for the full validation loss.

## Review

Measured-only class-by-coreceptor offsets won the CPU calibration comparison. The full source audit identified six missing validation populations. Corrected staging rejects whole overlapping pairs. 77 focused tests passed. The five v4.0 checkpoints contain zero historical validation events. A posthoc step-500 evaluation found M ahead on exact Class II IC50 Spearman (0.421 vs 0.383), with S ahead on overall affinity loss (0.589 vs 0.645). The sixth prepared Class II file and an exact v4.0 code snapshot remain outstanding.

# Presto-Omni v3.5–v4.0 All-Outputs SoTA & Scaling Campaign (`2026-11-28` – `2026-11-30`)

- [x] Closed out **`Presto-Omni v3.5` All 3 Seeds (`s42-cont500`, `s43-n1000`, `s44-n1000`) + `v3.5-Ens3`** on Google Colab `A100` (`test_accessed = False`) in `README.md`, `experiments/experiment_log.md`, `v35_ens3_summary.json`, `results_ledger.json`, and `https://pirl.unc.edu/presto/` (with verified apples-to-apples external SoTA `verified_external_sota_2026-11-28.json` and `presto_autoresearch_report.pdf`).
- [x] Implemented, unit-tested (`tests/test_monotonic_tpm_gate.py`), ran, and closed out **`Presto-Omni v3.6` Seed 42** on Google Colab `A100` (`Half-Life I 0.6632` all-time record, `APC II 0.8417 / no_ms 0.8490` all-time record beating `CapHLA_EL 0.8388`, `DP±DM II 0.9707`, `T-Cell II within 0.6154` all-time record, `Stopfer palbo 73.3%`, `6/6` strictly positive continuous RNA `TPM` slopes, exact `0.0` bleed; published to `gh-pages` `3a51553`).
- [x] Root-cause audited `IC50 II` (`0.590` vs `NetMHCIIpan 4.3 BA 0.771`) & Class I elution (`APC I 0.932` vs `CapHLA 0.964`): proved `slice1_ht_class2` (`67,382` 1:3 yeast-display `qualitative_binding` rows) + blurred `elution_mhc_abundance_mlp` drove `+0.31..+0.40` log10 weak bias on yeast-display DR alleles (`DRB1*04:01 / *15:01 / *13:02`) vs `-0.56..-0.72` strong bias on absent alleles (`DRB1*01:01 / *09:01`).
- [x] Designed ([2026-11-29_presto_omni_v37_spec.md](experiments/agents/claude/plans/2026-11-29_presto_omni_v37_spec.md)), implemented (`IMGTPocketScalarOffset` + `elution_pocket_bilinear`), unit-tested (`tests/test_v37_pocket_decoupling.py` + `tests/test_monotonic_tpm_gate.py`, `2 passed in 1.95s`), and launched **`Presto-Omni v3.7` Seed 42** (`task-10841`) on Google Colab `A100`.
- [x] **Complete & Close Out `Presto-Omni v3.7` Seed 42 (`task-10841`):** Verified `IC50 II` lift (`0.5897 -> 0.5973`, inter-allele bias SD `0.3256 -> 0.3140`), `IC50 I` (`0.7366 -> 0.7493`, all-344 `0.8869` beating NetMHCpan 4.1/4.2 & MHCflurry), new records on `Bulk MS` (`0.8369`), `T-Cell II` (`0.7432 / within 0.6293`), `Stopfer IFNG` (`97.05% / 0.4623`), `Stopfer palbo` (`0.4298 Sp`), `6/6` positive TPM slopes, and live sequence-level KO motif probes (`evaluation/ko_motif_probes.py`). Closed out in `README.md` & `experiments/experiment_log.md`.
- [x] **Fix Nine CLI/Data Bugs on `main` (`#167`–`#175`):** Squashed & merged [PR #176](https://github.com/pirl-unc/presto/pull/176) on 4/4 green CI (`CI/docs` + `CI/lint-test` push/PR); all 9 issues `#167`–`#175` closed and remote/local branch cleaned up.
- [x] **Design, Unit-Test, Run, & Close Out `Presto-Omni v3.8` Seed 42 (Colab `A100`, `2,000` steps):** Spec [2026-11-29_presto_omni_v38_spec.md](experiments/agents/claude/plans/2026-11-29_presto_omni_v38_spec.md); `1.6×` faster (`26.46 → 16.6 s/step`), new records on **16/18** held-out metrics (`Half-Life I 0.7013 [+0.0488] / RMSE 0.5005`, `Purified Half-Life 0.5522`, `Td50 0.7744`, `IC50 I all-344 0.8909 / exact 0.7554 / AUC@500 0.9833`, `IC50 II 0.6008 / bias SD 0.2969`, `Qual Bind 0.9042`, `Bulk MS 0.8413`, `APC I 0.9349`, `APC II 0.8445 [no_ms 0.8517]`, `Expanded II 0.8898`, `DP±DM II 0.9748`, `Rank-Matched I 0.6995 [proc 0.7580]`, `MS-Perturb I/II 0.9397/0.9356`, `T-Cell II 0.7512 / within 0.6442`, `Stopfer IFNG 97.42%`, `6/6` positive TPM slopes, `0.0` bleed). Closed out in `README.md`, `experiments/experiment_log.md`, and `results_ledger.json` (`117` runs / `20` experiments).
- [x] **Phase 1 of `Presto-Omni v4.0` — Prospective Spec + `_pmhc` Inner-Loop Vectorization (`3.62×` faster on Modal `H100!`):** Wrote [2026-11-30_presto_omni_v40_scaling_spec.md](experiments/agents/claude/plans/2026-11-30_presto_omni_v40_scaling_spec.md); vectorized `FlankCleavageCNN`, `pmhc_fusion`/`pmhc_pfr_mlp`/`pmhc_refine`/`assay_layer`/`elution_pmhc_mlp`/`elution_mhc_abundance_mlp`/`half_life`, and allele-invariant staged processing with exact `<1e-5` parity (`41 passed`, `ruff` clean); live Modal `H100!` roofline verified `18.17 → 5.02 s/step` (`3.62×`) at `bs=128` and `49.51 samples/sec` (`7.03×`) at `bs=512`, with `2.4×` larger `M_384_L6 (28.34M)` taking only `+9%` (`5.48 s/step`).
- [ ] **Phase 2 of `Presto-Omni v4.0` — Model-Size Scaling Law & Batch-Size Tradeoff Grid on Modal `H100!` (`test_accessed = False`):** Finish Stage 0 roofline (`task-12676`) and run controlled matched-sample `S/M/L` × `bs` grid with `/tmp` NVMe staging.
- [ ] **Presto-Omni `v4.1` — Corpus Refresh, Modular `PTMOverlayEncoder`, Degradomics (`MAPP` + `ERAP1/2`), 3D Crystal Registers & Hard Class II Negatives:** Spec [2026-11-30_presto_omni_v41_corpus_ptm_degradomics_spec.md](experiments/agents/claude/plans/2026-11-30_presto_omni_v41_corpus_ptm_degradomics_spec.md):
  - [ ] Implement & unit-test `PTMOverlayEncoder` (zero-perturbation residual over base 20-AA embeddings + biophysical delta features + causal split: biological PTMs `PHOS`/`CITR`/`DEAM`/`CYSTL`/`METH`/`ACET`/`PYRE` → binding/processing/TCR vs MS artifacts `OX:M`/`SCM:C` → `ms_response` only + `DirectPocketBilinearHead` propagation).
  - [ ] Build & verify Builder 1: Full `2026-11-30` `observations.parquet` elution refresh (`3.04M` unique human / `3.21M` all-species / `3.71M` with PTMs) with automatic `DQA1×DQB1` & `DPA1×DPB1` heterodimer pairing (`>500k` dropped Class II mentions recovered) + serotype bags + `ProtectedIdentityIndex` (`test_accessed = False`).
  - [ ] Build & verify Builder 2: Direct intracellular processing & trimming (`pxd052314-goldberg-mapp` MAPP + `sanz-bravo-2018b-erap2-oe` + `maben-2021-erap1`) with strict `binding` detachment.
  - [ ] Build & verify Builder 3: 3D pMHC crystal P1–P9 core register supervision (`other_assays.parquet` `1,662` structures, `246` Class II + `1,184` Class I) supervising Presto’s register posterior.
  - [ ] Build & verify Builder 4: Hard-mined Class II HT direct binding negatives (`~400k` unused experimental negatives from `pmid=32903714`/`35486722`) + refreshed `binding.parquet` (`1,262` `Td50`, `11,383` `half_life`, `96,305` `qualitative_binding`, `2,946` PTM binding).

# Presto-Omni v3.4 & v3.5 All-Outputs SoTA Campaign (`2026-11-28`)

- [x] Merge-ready PR `#166` (`Closes #165`, `mhcseqs>=2.26.0`, 46-slot 3D-verified `IMGT_PAN_CLASS_POCKET_SLOTS`, `resolve_pair()`, `H2-Eb1*g7`, inline construct mutants) turned 100% GREEN (`3,233/3,233` CI tests passing).
- [x] Complete `Presto-Omni v3.3` (`+3,899` multi-allele `pmhc` bags) & `Presto-Omni v3.4` Seed 42 (`Bulk MS = 0.8208`, `Rank-Matched I proc = 0.7558`, `Matched I proc = 0.7120`, `Matched II = 0.6400 / proc 0.6762`, `Rank-Matched II = 0.6315 / proc 0.6696`, `IC50 I = 0.7536`, `IC50 II = 0.6040`, `T-Cell I Cys+ = 0.6317`, `TESLA = 0.6007`, `Strønen = 0.8741`, `ERAP1 = +0.5439`, exact `0.0` invariance/bleed) and publish live to `https://pirl.unc.edu/presto/`.
- [x] Launch `Presto-Omni v3.4` Seed 43 (`task-9299`) on Colab `A100`.
- [x] Execute full 4-gap mechanistic audit vs all external SoTA predictors (`CapHLA`, `BigMHC`, `MHCflurry`, `NetMHCpan`, `NetMHCIIpan`, `DeepImmuno`, `Calis`, `Pepsickle`) and write prospective `v3.5` spec [2026-11-28_presto_omni_v35_sota_sweep_spec.md](experiments/agents/claude/plans/2026-11-28_presto_omni_v35_sota_sweep_spec.md).
- [x] Implement & verify (`ruff` clean, `17/17` tests passing) `Presto-Omni v3.5`: `tcell_class_bias=True` (exact `0.0` step-0 shift), `tcr_raw_l2_weight=0.025` (660× un-saturation force on Class II `tcr_mlp_ii`), `tcell_tcr_drop_prob=0.25` (unlocks `half_life` + SwissProt `thymic_theta_raw`), decoupled `AdamW` `wd / lr_scale` fix + boosted LR for `elution_flank_cnn` (`35×`), `elution_mhc_abundance_mlp` (`25×`), `tcell` supply scalars (`40×`), and `thymic_theta_raw` (`150×`).
- [x] **Parallel Colab `A100` Runs (`v3.5` `s42`, `s43`, `s44` → `Presto-Omni v3.5-Ens3`)**: Completed, verified zero leaked Colab sessions, evaluated vs all verified external SoTA baselines, and refreshed `https://pirl.unc.edu/presto/`.

# Presto-Omni v2.5 All-in-One SoTA Campaign (`NetMHCpan` + `NetMHCIIpan` + `MHCflurry` + `PRIME` + `Pepsickle`, `2026-11-25`)

- [x] Quantify exact head-to-head gap matrix vs all 5 named tools (`NetMHCpan`, `NetMHCIIpan`, `MHCflurry`, `PRIME`, `Pepsickle`) + `CapHLA`/`BigMHC`; run external T-cell immunogenicity baselines on held-out `tcell-val.jsonl` (`BigMHC_IM 0.7139`, `MHCflurry_Pres 0.6689`, `DeepImmuno 0.6588` vs old `v2.3` `0.4706` -> diagnosed bypassed pMHC supply + cross-track Simpson's Paradox) and `expanded` binding-vs-processing decomposition (diagnosed Class II binding `0.645` vs processing `0.809`, `ref 1019527` taking 50% of Class II `IC50`).
- [x] Write prospective spec [2026-11-25_presto_omni_v25_all_in_one_sota_spec.md](experiments/agents/claude/plans/2026-11-25_presto_omni_v25_all_in_one_sota_spec.md).
- [x] Implement & verify (`ruff` clean, `21/21` mechanism/new + `125/126` modular suite passing):
  - `training/allele_swap.py` (`AlleleSwapPool` + shift-invariant InfoNCE `allele_swap_loss`, exact `0.0` processing/MS gradient, Class I + II balanced)
  - `models/tcell_assay.py` + `models/presto.py` (`TCellStagedHead`: detached `ic50` + `half_life` supply + TCR-facing bulge `P4..PΩ-2` / `P2,P3,P5,P8` + 8-dim physicochemical priors + factorized additive track biases + `tcell_ranking_loss` + `allow_tcell_staging_expansion`)
  - `data/hitlist_binding_expansion.py` (Slice 4 leak-free human Class I/II quantitative binding expansion + `sqrt`-balanced human affinity strata)
- [x] Audit local `mhcseqs` (`v2.7.0 → v2.12.2`) & `mhcgnomes` (`v3.78.1`) upgrades and create living tracker [mhcseqs_mhcgnomes_upgrades.md](tasks/mhcseqs_mhcgnomes_upgrades.md) — identified **`mhcseqs v2.11.0+` 202-slot pan-class IMGT structural groove alignment (`pan_class_fixed_seq`)** as our next high-leverage **`Presto-Omni v2.6`** architectural breakthrough!
- [x] Implement & test **`Presto-Omni v2.6` (`imgt_groove_embedding=True`, `models/imgt_groove.py`)** adopting **`mhcseqs==2.12.2` + `mhcgnomes==3.79.0`** pan-class 202-slot IMGT structural groove coordinates (`0.0` exact step-0 perturbation, fixes `DQA1*05:01` `55->61` helix deletion, `FastGrooveResolver` `find_csv` compat, `ruff` clean, `15/15` tests passed) and launch **`presto-omni-v26-imgt202-s42-n2000`** on 2nd Colab `A100` (`task-5914`).
- [ ] **Colab `A100` Parallel SOTA Runs (`v2.5` `task-5796` at `val=0.4536` @ step 1k + `v2.6` `task-5914` IMGT 202-slot launched)**: Complete `v2.5` & `v2.6`, evaluate both head-to-head against all 5 target tools (`NetMHCpan`, `NetMHCIIpan`, `MHCflurry`, `PRIME`/`BigMHC_IM`, `Pepsickle`), refresh ledger/figures/PDF/site, then scale the winning architecture to 3-seed **`Ens3`**!

# Presto-Omni v2.4 Integrated Google Colab A100 Campaign (`2026-11-24`)

- [x] Verify Google Colab `A100` pool is back online (`2,936.50` CU ≈ `225–280` A100-80GB hours; probe cleanly stopped).
- [x] Write integrated Colab campaign spec [2026-11-24_presto_omni_v24_colab_campaign_spec.md](experiments/agents/claude/plans/2026-11-24_presto_omni_v24_colab_campaign_spec.md).
- [x] Finish `Presto-Omni v2.3` (`ap-KW43dTPs9MLxvIxB36n9JF`) on Modal `H100!`, verify `0` surviving Modal containers, pull all 14-cohort metrics + per-allele Class II diagnostics, regenerate `results_ledger` & 6 publication figures + 6-page PDF report, and close out `v2.3` in `README.md` + `experiments/experiment_log.md`.
- [x] Build & stage leak-free `HLA Ligand Atlas` `1:4` Class I negatives (`384,886` rows, `0` embargo hits, `test_accessed=False`) + Ensembl 112 `Homo_sapiens.GRCh38.pep.all.fa.gz` on Modal Volume `presto-checkpoints`; freeze `2026-11-24_1700_antigravity_presto-omni-v24-colab-cls1-dq` reproducibility bundle (`launch.sh`, `launch.json`, `runplz_colab_omni_v24.py`, `README.md`) and launch **`presto-omni-v24-colab-s43-n4000`** on Google Colab `A100` (`task-5490`).
- [ ] **Direction A + B Seed 1 (`presto-omni-v24-colab-s43-n4000`, Colab A100, running)**: Complete 4,000 steps warm-started from `v2.3` `selected.pt` with monoallelic human Class I `K=4` GPU hard-pair mining (`8,000` 1-allele positives × `24` cands, `pairs_per_class=16`, `logit_weight=0.0`), `1:4` Class I `HLA Ligand Atlas` negatives, and HLA-DQ Class II recovery (`kd_via_ec50 II 0.040→0.065`, `bergseng_dq 0.025→0.008`); close out & refresh ledger/figures/PDF/website.
- [ ] **Direction C (Colab A100)**: 3-seed ensemble **`Presto-Omni v2.4-Ens3`** (`s42`, `s43`, `s44`) + full reproducible ledger & figures.
- [ ] **Direction D (Optional Side-Quest, Colab)**: Paired RNA→protein abundance translator (`ccle_nusinow_2020` + `depmap_rna` + `hpa_rna`/`hpa_protein`) for expression-weighted `candidate_junctions` paralog priors.

# Reproducible Cross-Experiment Ledger & Presto-Omni v2.3 (`hitlist 2.17.0` Multi-Output + Multi-Negative Hard-Pair Mining) (`2026-11-24`)

- [x] Audit `hitlist 2.17.0` catalog (`275` evidence tables, `77` datasets), local parquets (`4.44M` obs, `893k` binding, `2.27M` bulk, `967k` HLA Ligand Atlas), and gaps/flaws (`iedb_tcell_full_v3.zip` stale checksum, un-discriminated IEDB drug pools, `2.6%` Bekker-Jensen subsample).
- [x] Write prospective spec [2026-11-24_presto_omni_v23_hitlist217_multioutput_spec.md](experiments/agents/claude/plans/2026-11-24_presto_omni_v23_hitlist217_multioutput_spec.md).
- [x] Build `scripts/build_experiment_ledger.py` + `scripts/plot_experiment_ledger.py` to auto-generate `experiments/results_ledger.{json,csv}` and reproducible cross-experiment figures from per-experiment `results/` JSONs.
- [x] Backfill `2026-11-22_0750_antigravity_presto-omni-v2-anchorv3-decomp` (`v2.1`) `README.md` + `experiments/experiment_log.md` entry.
- [x] Complete `presto-omni-v22-hitlist-s43-n4000` (`task-4237`) on Modal `H100!`, pull full 14-cohort evaluation, verify zero leaked Modal apps, render & visually inspect PNG figures, and close out `v2.2` in `README.md` + `experiments/experiment_log.md` + `results_ledger`.
- [x] Implement & unit-test leak-free `hitlist 2.17.0` multi-output builders (`HLA Ligand Atlas` benign tissue Class I/II, non-classical peptide-binding `HLA-E/G/F`, `dodm-ratio-35085787`, `bergseng-2015-dq`, expanded 4-protease `Bekker-Jensen` bulk proteomics) with `ProtectedIdentityIndex` (`test_accessed = False`, `+593,689` verified rows staged on Modal Volume).
- [x] Run `Presto-Omni v2.3` on Modal `H100!` (completed with 14+ new single-model records: `IC50 II 0.5457`, `half_life 0.6650`, `td50 0.7883`, `qual_bind 0.9004`, `apc II 0.8080`, `dp-dm 0.9370`, `ms-perturb-extra II 0.9233`, `ERAP1 +0.4904`, `0.0` exact invariance/bleed; zero surviving Modal containers).

# Candidate Junction Modes (`masked` | `sample` | `mil`) (`2026-11-23`)

- [x] Add frozen `SourceJunction` + backward-compatible `Context.candidate_junctions` in `data/modular.py` (omitted from `to_dict()` when empty; stripped in `training/processing_pairs.py`).
- [x] Add `candidate_junction_mode` (`"masked" | "sample" | "mil"`) and `candidate_junction_temp` to `PrestoConfig` & `Presto.forward` in `models/presto.py` (normalized `logmeanexp` MIL with zero `log(M)` bias, deterministic eval for `"sample"`, zero new parameters, exact `0.0` affinity invariance).
- [x] Attach symmetric `candidate_junctions` (`2 <= M <= max_candidate_junctions`) on ambiguous positive+negative pairs in `data/hitlist_nonhuman_ms_expansion.py`.
- [x] Add comprehensive unit & integration tests in `tests/test_candidate_junction_modes.py` and verify `ruff` + `pytest`.

## Review (`2026-11-23` Candidate Junction Modes)
- Shared `SourceJunction` + `Context.candidate_junctions` data contract preserves byte-for-byte legacy `Observation.to_dict()` and `PrestoConfig.to_dict()` digests when unused (`candidate_junctions=()` / `candidate_junction_mode="masked"`), with zero new model parameters.
- All 3 modes (`"masked"`, `"sample"`, `"mil"`) run cleanly off the exact same serialized JSONL and existing checkpoints:
  - `"mil"` uses normalized `logmeanexp` (`tau * logsumexp(log(prior_w) + proc / tau)`) with optional RNA-seq `weight` priors — verified exact `<1e-5` parity for `M=1` vs `M=2` vs `M=5` identical flanks (zero `log(M)` bag-size bias).
  - `"sample"` draws 1 candidate junction during `model.train()` and switches to deterministic normalized `logmeanexp` during `model.eval()`.
  - Verified exact `0.0` affinity context invariance across all 3 modes.

# Multi-Negative Affinity-Matched Hard-Pair Miner (`2026-11-23`)

- [x] Audit existing `data/affinity_matching.py`, `training/processing_pairs.py` (`PairPool`, `validate_pair`, `pair_loss`), and legacy `2026-11-20` hard-negative miner.
- [x] Write prospective spec [2026-11-23_multi_neg_affinity_matched_miner_spec.md](experiments/agents/claude/plans/2026-11-23_multi_neg_affinity_matched_miner_spec.md).
- [x] Implement `data/hard_negative_mining.py` (`MiningConfig`, `PrestoAffinityScorer`, `mine_affinity_matched_backgrounds`) emitting `PairPool`-validated `presto.affinity_match.v1` multi-negative auxiliary backgrounds.
- [x] Add comprehensive unit & integration tests in `tests/test_hard_negative_mining.py` (incl. `PairPool`, `train_step`, and zero-binding-gradient check) and verify `ruff` + `pytest`.

## Review (`2026-11-23` Multi-Negative Affinity-Matched Hard-Pair Miner)
- Found and fixed a critical flaw in the legacy `2026-11-20` miner (`modal_presto_general_pipeline.py`): it emitted ordinary `elution_observation` `(pos=1, neg=0)` rows without `processing_pair_positive_id`, pushing affinity-matched binders labeled `y=0` into joint elution BCE (`elution_detach_affinity=False`) and fighting the affinity head.
- New reusable `data/hard_negative_mining.py` emits pure `PairPool`-validated `presto.affinity_match.v1` auxiliary backgrounds referencing the original `positive.observation_id` via `PAIR_KEY = "processing_pair_positive_id"`, supporting:
  - Up to `K` (`neg_per_pos`, default `3`) diverse hard negatives per positive with sequence-position separation + minimum Hamming distance (preventing shifted overlapping duplicates).
  - Both monoallelic and multiallelic positives (`profile="all"` same winning allele + `|Δ log10 IC50| <= max_log10_nm_gap` across all typed candidates).
  - Deduplicated batched `PrestoAffinityScorer`, exact flank/terminus knownness parity, `ProtectedIdentityIndex` embargo (`test_accessed=False`), and global MS-observed exclusion.
- Verified with `ruff check` + `ruff format --check` (0 issues) and `pytest` (exact `0.0` gradient into binding affinity weights and non-zero gradient into `elution_shared` via `PairPool` + `pair_loss`).

# Leak-Free Non-Human MS Elution Expansion (`2026-11-23`)

- [x] Audit local `hitlist` `observations.parquet`, `peptide_mappings.parquet`, species proteomes (`Mus_musculus.GRCm39.pep.all.fa.gz`, `canis_lupus.fasta`, `macaca_mulatta.fasta`, `equus_caballus.fasta`, `gallus_gallus.fasta`, `sus_scrofa.fasta`, `bos_taurus.fasta`), and `mhc-full-seqs.csv` groove coverage.
- [x] Write prospective spec [2026-11-23_nonhuman_ms_elution_spec.md](experiments/agents/claude/plans/2026-11-23_nonhuman_ms_elution_spec.md).
- [x] Upgrade `FastGrooveResolver` (`CanisLupus -> CanisSp`, synonymous 3rd-field fallback) and `ProtectedIdentityIndex.reason()` in `data/hitlist_binding_expansion.py` (preserving 100% compatibility).
- [x] Implement `data/hitlist_nonhuman_ms_expansion.py` with species-matched proteomes, same-protein negatives, symmetric missing-junction masking, strict `ProtectedIdentityIndex` embargo on positives & negatives, and `nh_ms:<species>:<allele>` stratum tags.
- [x] Add comprehensive unit tests in `tests/test_hitlist_nonhuman_ms_expansion.py` and run `ruff` + `pytest` (`20/20` passed, `ruff check` & `ruff format --check` clean).
- [x] Run live local dry-run against `/Users/iskander/.hitlist/observations.parquet` + species proteomes + real embargo index (`156,258` rows / `78,129` 1:1 pairs in `28.5s`, `14.32 MB` gz, `0` embargo hits, `0` human APC/TPM context leaks).

## Review (`2026-11-23` Non-Human MS Elution Expansion)
- Verified end-to-end on `/Users/iskander/.hitlist/observations.parquet` (`232,576` raw non-human rows -> `78,129` unique non-embargoed 1:1 positive + same-protein negative pairs = `156,258` rows across 5 species / 18 distinct MHC-I & MHC-II alleles/haplotypes: `66,319` mouse I, `10,722` mouse II, `729` dog I, `291` macaque I, `36` horse I, `32` chicken I).
- `ProtectedIdentityIndex` caught and removed `35,783` conserved vertebrate orthologs colliding with human VAL / sealed TEST (`10,300` exact, `24,002` shared 8-mer, `1,481` Hamming-1; `test_accessed=False`).
- Unanimous 15-AA flanks preserved on `67,619` (`86.5%`) pairs; ambiguous junctions symmetrically masked on both positive & negative for `10,510` (`13.5%`) pairs; `Saha class I` (`28,065` `class_only`), `H2 class I/II`, `H2-d class II` (missing `H2-Eb1*d`), predicted restrictions (`1,479`), PTMs (`20,505`), and unmapped viral/exogenous peptides (`2,049`) strictly excluded.
- Ready to plug into Presto-Omni (`v2.3+`) via `allocate_nonhuman_ms_strata(...)` (zero drift on affinity, bulk MS, stability, T-cell, or APC strata).

# Presto-Omni (`8,000 → 16,000` Steps + Full Multi-Assay, APC/Tumor `cell_types`, Continuous APM `log1p(TPM)`, 4-Protease MS Detectability & Human T-Cell Immunogenicity) (`2026-11-21`)

- [x] **Iteration 4 (`hitlist==2.1.21` factorial retraining)**: Closed out [2026-11-19_1620_antigravity_hitlist-2121-apc-stability-retraining](experiments/2026-11-19_1620_antigravity_hitlist-2121-apc-stability-retraining/README.md).
- [x] **Iteration 5 (`Presto-M` v8 `6.55M` from-scratch 8k 4-arm campaign & 3-seed ensemble)**: Closed out [2026-11-20_0900_antigravity_presto-general-mhctools-campaign](experiments/2026-11-20_0900_antigravity_presto-general-mhctools-campaign/README.md) (`Presto-M-v8-Ens3-terminal`: `#1` over all 25 `mhctools` predictors on `expanded II` `0.8707`, supply `#1` on `matched/rank-matched II` `0.6786/0.6671` & `#2` on `matched I` `0.7235`, Meurer DP/DM `0.9048`, novel `half_life` Spearman `0.5409` / full `0.6051`, Stopfer `IFNG` `0.517`, `18/18` monotonic, `17/17` isolation, `5×` sharper `ERAP1` shift `+0.291–0.403`, 3 visually verified PNG figures, logged in `experiments/experiment_log.md`).
- [x] **Pre-registered Iteration 6 (`Presto-Omni`) Spec, Code & Wheel**: Spec [2026-11-21_presto-omni-multiassay-campaign.md](experiments/agents/codex/plans/2026-11-21_presto-omni-multiassay-campaign.md); added continuous APM expression contrast admission (`training/modular_run.py`) and non-MHC `bulk_observation` stratum support (`training/modular_sampling.py`); verified `468` modular tests + `ruff`; built frozen wheel `presto-0.1.23-py3-none-any.whl` (`f4dcd4d6...`).
- [x] **Iteration 6 Stage 0 (CPU Data Prep, `test_accessed = False`, `186,956` protected peptides)**: Prepared `34,791` extra purified pMHC rows (`qualitative_binding`, `td50`, IEDB/CEDAR Class-I/II `half_life`), `412`-PMID / `483`-sample APC-vs-tumor + APM `log1p(TPM)` lookup, `184,092` expanded KO/drug/cytokine perturbation MS rows, `61,464` train / `7,437` val human T-cell immunogenicity rows across 15 clean cellular `TCellTrack`s (incl. `4,433` CEDAR cancer-epitope val rows), and `54,218` train / `9,504` val 4-protease Bekker-Jensen 2017 `bulk_observation` MS detectability pairs (`chymotrypsin`, `gluc`, `lysc`, `trypsin_p`).
- [x] **Iteration 6 Stage 1 (16-step `H100!` Smoke Check)**: `smoke-presto-omni-v2-s42-n16` passed end-to-end across all 11 endpoints, 14 held-out validation populations, Stopfer contrasts, `0.0` exact affinity invariance, `0.0` cross-class TPM bleed, and `17/17` pathway isolation.
- [x] **Iteration 6 Stage 2 (3-Seed Parallel `H100!` `8,000 → 14–16k` Campaign)**: Completed `presto-omni-v1-{s42,s43,s44}` (`coverage=passed`, zero surviving Modal tasks).
- [x] **Iteration 6 Closure**: Pulled all 3 seeds, built `Presto-Omni-Ens3` (`expanded II 0.8854`, `dp-dm 0.9311`, `ms-perturb-extra 0.9481 I / 0.9010 II`, `broad I 0.9449`, `apc I/II 0.9350/0.7853`, isolated `proc` `#1` on `matched I/II` `0.7306/0.6793` & `rank-matched II` `0.6765`, `td50 0.7743 Sp`, `half_life 0.6025 Sp`, `qualitative_binding 0.8859`, 4-protease `bulk_observation 0.7970`, T-cell Class II `0.7597`), rendered & visually verified 4 PNG figures, wrote `README.md` + appended canonical entry to `experiments/experiment_log.md`.

# Presto-Omni v2: `anchor_v3` (Class I+II 9-Slot Pockets), `groove_segment_embedding`, 3-Way Identifiability Regularizers & Batched GPU Engine (`2026-11-22`)

- [x] **Upstream & Tooling**: Filed 5 evidence-backed `hitlist` issues (`#943`–`#947`); shipped `runplz v4.6.0` (PR `#181`, Google Colab backend + live A100 parity vs Modal) & `runplz v4.6.1` (PR `#182`, `--high-mem` 503 fallback + backoff) to PyPI.
- [x] **Architecture & Engine**: Implemented `interaction_mode="anchor_v3"`, `groove_segment_embedding`, `allow_interaction_expansion` zero-forgetting migration, `elution_pmhc_residual_l2_weight` / `ms_response_elution_l2_weight`, and batched cross-attention + single-sync identity precomputation (`441` modular tests pass in `48.22s`, `2.5×` faster on CPU, `5.48e-6` parity, `ruff` clean).
- [ ] **Colab A100 Full Training (`2026-11-22_0750_antigravity_presto-omni-v2-anchorv3-decomp`)**: Running `presto-omni-v2-anchorv3-decomp-s43-n6000` via `runplz==4.6.1` on Google Colab `A100`; verify GPU speedup, Class I & Class II gains vs `mhctools`, and 3-way Affinity/Processing/MS decomposition, then scale to 3-seed ensemble & close out registry.

# Shared Class-I/II Processing, `mhctools` Benchmarking, and Calibrated APC Perturbation Retraining (`2026-11-18`)

- [x] Benchmark `Presto_parent`, `Presto_paired_junction_s42`, and all 25 runnable `mhctools` predictors on identical held-out `VALIDATION` cohorts (`rank-matched`, `matched`, `expanded`, `apc`).
- [x] Design, implement, and verify `SharedProcessingModule` across Iterations 1–3 (pan-APM vs sequence-routed `HLA-A/B/C` locus orthogonality, bounded `supply_core`/`reg_scores`, rank-preserving per-class `logit_temp`, differential LR `new_module_lr_scale`, detached-binding margin-hinged `processing_pair_training`, `knockout -> knockdown` entailment for knockdown-only discrete slots, and full `KO < KD < WT < OE` per-gene ladder contrasts).
- [x] Run 3 `H100!` smoke checks and 10 full `H100!` fits + 6-cohort evaluations + 5-mode APC/flank controls + 18-gene biological semantic audits (`test_accessed = false` enforced throughout; zero surviving Modal containers).
- [x] Run software regression gate on frozen code (`ruff check`, `ruff format --check`, and 26-file local modular/APC/shared-processing test suite: `446 passed in 121.89s`).
- [x] Pull all raw artifacts locally, generate unified 10-run summary CSVs/JSONs and visually verified PNG figures, write experiment `README.md`, and update `experiments/experiment_log.md`.

## Review (`2026-11-18_1350_antigravity_mhctools-apc-shared-retraining`)

Iteration 3 resolved both Iteration 2 bottlenecks (premature step-400 selection via bounded supply + per-class `logit_temp` + margin-hinged `pair_loss`; `TAX1BP1` `17/18` via knockdown-only slot entailment + full per-gene ladder contrasts). All three Iteration 3 selected checkpoints (`selected_steps = 1600 / 1200 / 1600`) pass `13/13` retention guards, beat `Presto_parent` on every presentation cohort (`expanded` Class II `#1/#2` over all 25 `mhctools` predictors at `0.8526 / 0.8523`, `expanded` Class I `0.8799 / 0.8792`, `apc` I/II `0.9271 / 0.7882`, `rank-matched` I/II `0.6574 / 0.5692`, `matched` I/II `0.6395 / 0.5951`), restore peptide-specific flank ordering (`original > flank-shuffle > flank-unknown`) and `8/8` positive APC double-difference contrasts on both classes, and pass `18/18` strict `KO < KD < WT < OE` (`iter3-v3-calpair-s42-n1600`, `iter3-v4-calpair-s42-n1600`), `17/17` exact pathway isolation, `2/2` cytokine monotonicity, and `0.0` exact affinity invariance. Canonical `TEST` outcomes remain strictly sealed. Next opportunity: a separate `hitlist==2.1.21` integration family incorporating newly curated APC interventions (`v2.1.15`), Meurer 2021 `HLA-DP +/- HLA-DM` (`v2.1.16`), Stopfer 2020 quantitative perturbation contrasts (`v2.1.17`), `hitlist.model_training` (`v2.1.18`), and NetMHCstabpan 1.0 half-lives (`v2.1.21`).

# Native presenting-cell processing context — #115

- [x] Review role evidence, current row/MIL routing and specify the bounded change.
- [x] Implement one role-aware processing resolver and generated-parent provenance.
- [x] Bind prospective policy/fingerprints and verify row/MIL/export regressions.
- [x] Register/freeze/run/publish/independently verify actual source-context audit.
- [ ] Format/lint/full CI, review, merge and distribute 0.1.21 after 0.1.20.

## Native-presenter review

All 225 focused regressions, formatting, lint and strict docs pass. The successful
clean audit at 060fbfed9d2f99f2937e637624a9e88d1df786c3 preserves all 9,053
source rows/partitions and 2,614 IC50 raw/effective values/operators. Native context
is 109 human / 15 rat / 8,929 unknown; 8,936 processing buckets change. All IC50
presenters remain unknown. All 18 public assets and all original/native source
joins independently verify. The initial failed packaging recipe/log are preserved
and corrected as #125; no historical artifact is replaced. Full final-head CI,
merge and exact clean-main distribution remain gates. #115/#123 remain open.

The first full local run found one stale schema-3 assertion and was interrupted
after 58 passing tests; it is not counted as a pass. The isolated affinity-policy
run reproduced that assertion (one failed, four passed). Update its explicit
expectation to schema 4, preserve every value/censoring check, and rerun the full
suite on the new clean commit before merging. The executed data-audit code and
all public evidence remain unchanged.

# Protected release CI and superseded feature runs — #120

Pinned actionlint 1.7.7, repository formatting/lint and strict docs pass. The
reviewed event matrix preserves unique groups for both pending and active main/tag
runs; PR/feature cancellations are confined to their workflow and event. Merged
#122 as d9df79c and distributed 0.1.20. Clean-main CI passed 2,310 tests (three
qualification skips); all four public assets and 168 public-wheel regressions verify.

- [x] Specify event/ref groups, pending-run protection and release gates.
- [x] Implement and validate concurrency and document the event matrix.
- [x] Format/lint/full CI, review, merge and distribute 0.1.20 after 0.1.19.

# Molecular MHC species and source-role provenance — #115

- [x] Review native evidence and specify a bounded molecular-label/provenance correction.
- [x] Carry independent native species axes through typed records, samples and exports.
- [x] Derive masked molecular MHC supervision and coverage from allele identity.
- [x] Verify row/MIL/lineage/fingerprint paths and publish the actual source-linked audit.
- [x] Format/lint/full checks, review, merge and distribute 0.1.19.

## Molecular-species review

The clean recipe verifies all 9,053 canonical auxiliary labels and preserves all
2,614 IC50 raw/effective targets, operators and partitions. Eight rat-host/HLA
elution labels change (seven train, one validation). All 14 public assets and every
original membership/species/native column independently verify through datacache.
Focused row/MIL/export/lineage/fingerprint/policy regressions, formatting, lint and
strict docs pass. Merged #121 and distributed 0.1.19: exact-main CI passed 2,310
tests with three qualification skips, and all four public assets plus 168 public-wheel
regressions independently verified. #115 remains open for
processing conditioning and antigen attribution; context gaps stay explicit.

# Physical affinity metric reporting — #116

- [x] Specify observed numerical defects, compatibility and immutable-run boundaries.
- [x] Implement constant-vector handling and physical target threshold reporting.
- [x] Verify numerical/canonical regressions and publish the actual additive audit.
- [x] Format/lint/full checks, review, merge and distribute 0.1.18.

## Physical-metric review

All 116 focused numerical, policy, extraction-parity and coverage regressions pass.
Formatting, lint and strict docs pass. The clean recipe audits all 2,614 IC50 rows
and 90 original archive files. All 14 public audit assets independently download
and verify through datacache; a separate NumPy/scikit-learn replay verifies all 20
comparisons, four source-context boundary joins and six undefined correlations.
No held-out classes or failed quality decision change. Merged #119 and distributed
as 0.1.18; exact clean-main CI passed 2,297 tests (three qualification skips). All
four public release assets and 116 focused public-wheel regressions verify.

# Prospective effective-target fit — #110/#53

- [x] Specify the new declared target space, raw-space diagnostics, baselines and limits.
- [x] Prepare and test a new isolated recipe with verified released producer pins.
- [x] Publish and freeze the new prospective manifest without changing historical contracts.
- [x] Run canonical full-input qualification and bounded fitting; preserve all outcomes.
- [x] Audit/publish complete artifacts and comparisons, then review/merge/release 0.1.17.

## Effective-fit review

Canonical gate passed; 200 finite steps improve exact training error but the
validation screen fails against the mean/ridge baselines. All 90 archive members,
9,053 source joins and 2,614 IC50 rows independently verify. Species attribution,
numerical errata and narrow predictions are tracked in #115/#116/#117. Exact
clean-main CI passed 2,282 tests (three qualification skips); #113 merged and
0.1.17 is distributed. All 30 public downloads verify and all five derived
outputs reproduce byte-for-byte from the public run. Cache-only replay isolation
is fixed as #118; the original generation remains unchanged.

# Explicit affinity target policy — #110

- [x] Specify compatibility, prospective policy binding and complete clipped-row audit.
- [x] Share one executable policy across affinity objectives and declare it in contracts.
- [x] Count and export traceable changed targets during canonical preflight.
- [x] Verify focused regressions and audit the frozen public IC50 observations without a model.
- [x] Publish evidence, format/lint/full checks, review, merge and distribute 0.1.16.

# Corrected human IC50 fitting attempt and target-policy audit

- [x] Specify fixed producers, exact candidate manifest, optimization and baseline criteria.
- [x] Freeze and verify launcher, original-model diagnostic and baseline implementation.
- [x] Preserve/stop the incompatible raw-target attempt before optimization; file #110.
- [x] Audit all 2,614 source-linked IC50 rows and guard against relaunching the mismatch.
- [x] Publish/independently verify all 19 public assets, 25 archived files, 2,614 source/context/partition joins and every effective target.
- [x] Close registry, review, merge and release 0.1.15 after final checks.

## Target-policy review

No checkpoint or prediction exists. The original producer clips affinity targets
at 50,000 nM, changing 211 IC50 values/bounds (54 exact, 157 right censored).
The raw-target plan cannot be executed honestly without a new explicit contract;
no manifest or criterion was relaxed. Seven focused safeguards and the full local
suite (2,276 passed, four skips) pass. #110 owns canonical policy disclosure,
per-objective changed-target audits and prospective binding before a future fit.
All 19 public downloads verify. The raw-target relaunch guard also rejects the
full frozen cohort with exactly 211 changed measurements/bounds.

# Corrected human consumer qualification

- [x] Register released producers, frozen corrected inputs and prospective IC50 evidence thresholds.
- [x] Freeze and run canonical preflight with explicit reservoir/v2 policies.
- [x] Publish and independently verify new membership, source/label support and leakage limits.
- [x] Close experiment registry; format/lint/full checks, review, merge and distribute 0.1.14.

## Corrected preflight review

The clean recipe ran with released Presto 0.1.13 / Hitlist 1.78.0 in 985.768s,
runner peak RSS 11,749,728,256 bytes. All 48 archive members and all 9,053 selected
observation/source-context joins verify. Explicit reservoir/v2 membership is
7,241/906/906. Direct IC50 meets the fixed 50-observation/peptide/exact minima in
every split; no model or prediction exists and the future manifest gate has not
run. Full local tests pass 2,276 with four skips; actual-recipe CI passes 2,277
with three skips, docs and distribution checks. All 23 public assets, 48 archive members, 9,053 observation/context/partition joins
and the fixed candidate counts independently verify. Merged #108 and distributed as 0.1.14; clean-main CI passed 2,277 tests
(three skips), all four public release assets verify, and 28 public-wheel frozen-data
regressions pass. See the registered family for sparse outputs,
shared studies and unknown biological identities.

# Frozen component allocation — #105

- [x] Record observed size/support bias and prospective compatibility contract.
- [x] Implement explicit label-blind relative-deficit allocation and legacy preservation.
- [x] Verify regressions and audit the exact public 9,000-root cohort.
- [x] Publish/verify assignments and support/lineage reports; close experiment registry.
- [x] Format/lint/full checks, review, merge and distribute 0.1.13.

## Allocation review

Format/lint, 72 focused regressions and the full local suite pass (2,276 tests,
four explicit skips; 525.13 seconds). All 12 public assets were independently
downloaded through datacache and hash-verified. Analysis verifies all 17 archive
members, exact original V1 membership, unchanged observation/component identities
and zero split components. V2 improves direct-KD support to 406/71/33 while
kinetics remains sparse and biological independence remains unresolved. Merged in #106 and distributed as 0.1.13; clean-main CI passed 2,277 tests with
three explicit skips, and all four public release assets plus 49 public-wheel
regressions independently verify.

# Frozen Hitlist cap policy — #103

- [x] Specify compatibility, actual policy metadata and bounded retention.
- [x] Honor canonical head/reservoir flags with full source/drop counts.
- [x] Verify selection, lineage and bounded record-object retention (138 focused tests).
- [x] Format/lint/full tests, review, merge and publish 0.1.12.

## Cap-policy review

Format/lint and 138 focused tests pass. Legacy Python API selections are exact;
canonical head/reservoir modes are explicit and retain at most the cap plus the
record being inspected. Source dataframe memory is unchanged. The complete local suite passes 2,269 tests with four explicit skips (520.37s).
Merged in #104 and distributed as 0.1.12. Clean-main CI passed 2,270 tests with
three explicit skips; all four public assets and 138 public-wheel regressions verify.

# Scoped sampling investigation — #94

- [x] Register the two-condition contract and exploratory repeated-test limitation.
- [x] Fix shared-volume SQLite scratch (#102), preserve the first attempt, then run canonical preflight and both bounded fits with frozen membership.
- [x] Publish and verify all predictions, exposure, baseline and uncertainty artifacts (14 independent downloads).
- [x] Close registry; format/lint/full checks, review, merge and release 0.1.11.

## Sampling review

Both bounded conditions completed with identical frozen membership; all 122
archive files and probability metrics from saved predictions verify. Shuffled
batches improve over balanced sampling and prevalence, but logistic remains
preferred on validation. Full local software gates pass (2,262 passed, four
skips). Merged #101; clean-main CI passed 2,263 tests with three explicit skips.
Version 0.1.11 is published and all four assets independently verified; the public
wheel passes 43 scoped-input/partition regressions. #94 is closed as an investigation;
logistic remains the preferred probability baseline.

# Actual human-corpus preflight

- [x] Register baseline limits, source pins, caps and CPU-only resource contract.
- [x] Execute canonical frozen admission and preserve actual partitions/audits.
- [x] Publish complete artifacts, hashes, support/coverage and independence limits (ten independent downloads).
- [x] Close experiment registry; format/lint/full gates, review, merge/release 0.1.10.

## Human-preflight review

Actual canonical preflight passed with 9,000 frozen samples; all 46 archive
members independently match the original inventory. Full endpoint counts and
lineage limitations are recorded with the historical sampling deviation (#103).
No output is declared ready and no model was constructed. Source implementation
CI passed; final result-publication checks and clean-main release remain pending.

# Explicit effective regularization — #95

- [x] Diagnose the actual fit deviation and record the prospective fix contract.
- [x] Expose and validate all effective regularization values before data loading.
- [x] Verify parser/config/loss/preflight receipts (116 focused tests).
- [x] Complete local full suite (2,261 passed, four skips), format/lint/strict docs.
- [ ] Complete final-head CI and release gates.
- [ ] Review, merge and publish 0.1.9; preserve the original experiment.

## Review

The original numeric defaults are preserved. Every inherited regularization key
is declared, all weights are validated before dependency/data work, and canonical
preflight writes base and per-epoch effective settings. Explicit CLI values now
survive config merging even when equal to defaults (#96), including nested
unified/synthetic CLI routes. Format/lint, 116 focused regressions and strict docs
pass. The complete local suite passes 2,261 tests with four skips.
Final-head CI and release remain pending.

# Canonical scoped training — Presto #70

- [x] Inspect canonical trainer/coverage contracts and specify the bounded source.
- [x] Freeze legible scoped membership and leakage/support artifacts through datacache.
- [x] Integrate the existing canonical trainer/CLI without unrelated live inputs.
- [x] Verify synthetic regressions and register actual preflight/fitting evidence.
- [ ] Run full gates, review, merge and publish version 0.1.8.

## Review

138 focused source, membership, CLI, canonical trainer and frozen MHC partition
tests pass. The actual canonical preflight is exercised with a synthetic schema
fixture and cannot read unrelated sources or construct a model. Scope guards,
projection hashes and exact membership/junction conversion are enforced.
The direct script parser gap is tracked and fixed as #91. Full local gates pass
(2,250 passed, four skips), final implementation CI passes, and strict docs pass.
The actual clean preflight and 200-step fit have complete frozen membership and
held-out predictions. Nine public assets were independently re-downloaded and
hash-verified through datacache. Probability quality failed both baselines (#94),
and a hidden active orthogonality prior deviated from the experiment plan (#95).
The original run is preserved with those limitations; no readiness claim.
Final results documentation CI, merge and version 0.1.8 distribution remain.

# Internal excision scoring contract — Presto #88

- [x] File the observed rule inconsistency and specify compatibility explicitly.
- [x] Implement versioned internal-site masking and checkpoint/resume semantics.
- [x] Verify known boundaries and checkpoint round trips (98 tests passed; two corpus skips).
- [ ] Format, lint, full tests, review, PR, merge and verified distribution.

## Review

The focused scoring/checkpoint/excision suite passes 98 tests with two explicit
missing-corpus skips. A checkpoint created by unchanged 0.1.6 (f30442e) with
internal K-P/R-P sites loads with vocabulary 2/scoring 1 and produces exactly
identical excision, missed-cleavage and detectability outputs. No weights or
scoring semantics are migrated. Format/lint and strict docs pass; complete
regression and deployment gates remain pending. The first CI/full local run found
two gradient-coverage fixture failures: its only interior Trypsin site was R-P,
correctly excluded by scoring version 2 (#92). The fixture now supplies an allowed
R-A site and a compatible terminal K; thresholds and allowlists are unchanged.
The expanded focused suite passes 119 tests with two explicit missing-corpus skips.
The interrupted local run had 1,457 passes and those two failures; the final full
suite is rerun after the fix.

# Trypsin/P search contract — Presto #82

- [x] Read primary enzyme documentation and frozen search settings.
- [x] Specify indexed vocabulary and legacy checkpoint behavior.
- [x] Reproduce rule/category mismatch and implement explicit versioning.
- [ ] Verify legacy/new predictions, run gates, PR, merge and release.

## Review

115 focused enzyme, checkpoint, scoped/bulk and excision tests pass. A checkpoint
created by the unchanged 0.1.5 implementation is also checked against the new
loader, without parameter migration. Internal missed-cleavage scoring remains a
separate explicit defect (#88). Complete gates and release remain pending.

# Scope-aware contrast groups — Presto #81

- [x] Record failure, design and verification boundary.
- [x] Reproduce capped one-class groups and actual batch over-allocation (#86).
- [x] Retain valid contrast categories, isolate scopes and debit seeded task quotas.
- [x] 116 targeted loader/contrast/bulk tests passed before adding explicit legacy-source cases.
- [ ] Format, lint, full tests, review, PR, merge and release.

- [x] Fix scoped metadata constructor regression (#84); 197 targeted tests pass.
- [ ] Repeat complete suite and actual audit after content-addressing repeated run receipts (#85).
# Verified scoped proteomics adapter — 2026-10-15

Specification: [scoped-proteomics-consumer-spec.md](scoped-proteomics-consumer-spec.md).

- [x] Recover and publicly verify Hitlist's PXD013455 source archive.
- [x] Read source schemas, trainer/host metadata and scientific limitations.
- [x] Define delivery boundary, label policy, one-vote handling and resource plan.
- [x] Implement verified datacache admission and collapsed record projection.
- [x] Preserve scoped identity through dataset, host batches and prediction exports.
- [x] Classify support; test integrity, null labels, mappings and legacy behavior.
- [ ] Review, version, format/lint/full tests, merge and verify release downloads.
- [ ] Next PR: canonical trainer, frozen partitions and registered real preflight.

## Review

Hitlist 1.75.0 and the public PXD013455 archive are deployed and hash-verified.
Presto #76/#79 shipped as 0.1.2/0.1.3; #71 is closed with verified release evidence.
The current adapter PR does not yet close #70 or establish training readiness.
The initial focused adapter/legacy/coverage/frozen-lineage suite passes 147 tests,
including real prediction exports. Format/lint and strict docs pass. Review added
explicit known-terminus preservation and a TSV inspection preview. Reproduced
older sampler truncation and Trypsin/P vocabulary defects are tracked in #81/#82;
this adapter generates no excision labels or controls. Lock regeneration remains
blocked by the pre-existing Python-floor conflict in #69. Full final-head gates
and public release remain required. The first local full run was deliberately
stopped after 39 passing tests to correct a missing source-reference URI found by
the canonical support audit. The new regression failed with three lineage issues
before the fix and passes afterward. A registered real-data admission audit will
exercise the public archive before canonical trainer integration. That registered
audit now passes: 1,451,158 globally collapsed peptides, 10,000 admitted records,
960 MS/MS + 154 matching + 8,886 scoped absences, zero lineage issues/duplicate
IDs, no excision/depth labels; all reusable outputs are in datacache. Details and
hashes are recorded in the canonical experiment registry.

# Frozen partitions and generated parents — 2026-10-15

Specification: [frozen-partitions-spec.md](frozen-partitions-spec.md).

- [x] Inspect trainer augmentation/split order and write the integration contract.
- [x] Assign/freeze measured observation partitions with reviewed lineage.
- [x] Generate controls within partitions and preserve all parent identities.
- [x] Implement datacache publication of final membership, hashes and audits.
- [ ] Verify regression and prediction-export coverage, then full release gates.
- [ ] Rebase after part 1, version, merge and publish verified release artifacts.

## Review

Presto #76 merged as 2e6d923 and its clean-main 0.1.2 GitHub release was downloaded
and hash-verified. This branch is rebased on that merge and bumps to 0.1.3.
The real frozen fixture now exercises the canonical trainer through source
selection, partition assignment, dataset conversion, collation and output census.
Known generated-label collisions are tracked in #78. Focused generator/lineage
checks and integration gates pass: 130 focused cases, format/lint and strict docs.
Full final-head validation remains required.
The artifacts implemented here do not qualify the actual corpus (#678/#680).

# Frozen Hitlist consumer — 2026-10-15

Specification: [frozen-hitlist-spec.md](frozen-hitlist-spec.md).

- [x] Read repository rules, existing adapter, lineage, partition and evaluation contracts.
- [x] Create an isolated branch from current main; preserve the dirty user checkout.
- [x] Write scope and acceptance before implementation.
- [x] Finish Hitlist #645 / PR #686 review, merge and release first.
- [x] Add verified datacache-managed frozen bundle admission and trainer configuration.
- [x] Preserve measured-observation linkage and original assay policy through records, batches and predictions.
- [ ] Preserve every generated-control parent in the next dependent PR.
- [ ] Freeze actual membership and audit selected partitions with the frozen registry.
- [ ] Test corruption, mapping alternatives, reused experiments, generated parents and unknowns.
- [ ] Review, bump version, format/lint, full CI, merge and verify GitHub release artifacts.

## Review

Hitlist #686 merged as e087b07 and 1.74.0 is published on PyPI with verified hashes.
First full Presto CI: 2,102 passed and seven integration failures, tracked in #77.
The review adjustment in the specification separates frozen/legacy version floors
and explicitly pinned corpus qualification from ordinary software CI.
The corrected integration files pass 164 tests; three real-corpus checks report
unavailable without an explicit qualification bundle. Format, lint and strict
docs pass. Full final-head CI is required before merge.
Frozen admission verifies real Hitlist bundles, installs shared datacache copies,
and rejects damage, stale-at-creation opt-outs and missing schema. Tests use the
real scanner, generation publisher and bundle verifier. Mapping alternatives
retain one vote even with flanks disabled; conflicting non-mapping context fails.
Measured records preserve manifest identity, contributors and original labels
through host batches and prediction exports. Review reproduced five label
admission defects (#75); finite/domain/unit/censoring checks fix them and record
a versioned label policy. Formatting, lint, strict docs and focused tests pass;
full CI and the clean-main package release remain required.

This first consumer PR does not close #71. Generated parents and actual partition
membership/audits are the next dependent change. Peptide grouping alone does not
establish biological independence. The verified scoped bulk-MS consumer remains
#70; frozen Hitlist training explicitly rejects adding mutable bulk inputs.

# Review and ship Presto training-readiness PR — 2026-10-14

- [x] Review the full diff, caller contracts, failure paths and regression coverage.
- [x] File discovered defects; fix them with meaningful before/after evidence.
- [ ] Finish formatting, lint, full tests and exact-head CI.
- [ ] Merge the reviewed PR and validate/build from clean main.
- [ ] Publish verified release artifacts and confirm their public bytes/version.
- [ ] Record the release receipt and next dependency in the readiness tracker.

## Review/release scope

Review index admission and archival/offline compatibility in Hitlist #682, and
missing detectability masks/provenance in Presto #72. Preserve existing user
worktrees and caches; use isolated checkouts and CI for memory-heavy checks.
Do not treat software release as certification of the training corpus.
Hitlist uses its existing clean-main release workflow and PyPI upload. Presto
has no release workflow and its distribution name collides with an unrelated
PyPI project; prepare verified GitHub wheel/source artifacts while resolving
the requested publication destination. Never upload to the unrelated project.
A release must identify the merged SHA, test results and artifact hashes.

Review found #73 (PyPI namespace collision) and #74 (wheel/source missing the
B2M resource required during data imports). The initial artifacts lack the CSV;
corrected wheel and source archives contain its exact bytes and pass twine
checks. CI now installs and exercises the wheel outside the checkout after the
full suite. The prior implementation head passed the full suite; rerun on this
reviewed head before merge. The overlap helper documentation now states that
sequence overlap itself neither qualifies labels nor establishes a holdout.

# Bulk supervision validity — #70, first PR

Specification: [bulk-supervision-validity-spec.md](bulk-supervision-validity-spec.md).

- [x] Audit committed bulk loader and write the scientific label contract.
- [x] Isolate the work from the dirty coverage-report checkout.
- [x] Prove unsupported depth-label regression and remove its production path.
- [x] Add missing-label mask/provenance coverage and update current documentation.
- [x] Bump version, format and lint.
- [ ] Full tests and final-head CI.
- [x] Open the next PR in the training-readiness series and record its limits.

## Review

A dependency-light probe loaded the exact before/after raw loader modules and
their actual vocabulary, without Torch or the pytest harness. All 21 combinations
of known/missing fraction and replicate counts generated unsupported targets
before the change; all 21 now retain missing detectability, nullable replicate
metadata and the original excision/control labels. This is not a model test or
the full suite. Formatting/lint pass; full CI (including collation and coverage
preflight) remains required. The first full CI run passed 2,087 tests with three
skips and exposed one old coverage expectation for a manually supplied label.
That regression now requires unknown evidence rather than a supported proxy;
the complete suite is being rerun. PR #72 references #70, which stays open for
verified scoped-data consumption; #71, #48 and #53 track remaining acceptance
work.

# Source-junction ambiguity implementation (2026-09-02)

## Specification

### Scope and decisions

- Repair the active editable hitlist install and rebuild only
  `~/.hitlist/peptide_mappings.parquet`; do not intentionally rebuild the other
  hitlist indexes.
- Make Presto's production hitlist projection carry the identifiers required
  for real deterministic selection and mapping classification: `gene_name`,
  `protein_id`, and `transcript_id`.
- Classify every exploded evidence-row mapping group before collapse:
  - `single`: one mapping candidate;
  - `flanks_agree`: multiple candidates with one flank pair;
  - `within_gene_canonical`: disagreeing flanks, one gene, and exactly one
    canonical source whose own occurrences agree on a flank pair;
  - `cross_gene_unresolved`: disagreeing flanks across multiple genes;
  - `within_gene_unresolved`: disagreeing flanks within one gene without one
    usable canonical source.
- Preserve the selected flank pair for the first three categories. For both
  unresolved categories, emit explicit unknown flank context (`?` on both
  sides) and clear terminus/position evidence; never train on one arbitrary
  junction as if observed.
- Carry row-level mapping metadata through hitlist records, `PrestoSample`, and
  `PrestoBatch` for diagnostics: category, candidate count, gene count, distinct
  flank-pair count, and a binary `flank_context_resolved` flag.
- Do not reduce the whole observation's target weight: binding, presentation,
  and other peptide/MHC supervision remain valid when the source junction is
  unresolved.
- Defer the RNA-expression join. The current usable artifact is GM12878-only
  and gene-level; this change must not claim transcript-aware resolution.
- Defer candidate-junction MIL/marginalization until the held-out comparison
  below shows that flank context helps and ambiguity policy materially matters.

### Implementation plan

- [x] Refresh the hitlist editable install in the active shared virtualenv and
      verify runtime and distribution metadata both report 1.55.8.
- [x] Rebuild only `peptide_mappings.parquet`, then verify the artifact contract,
      `gene_biotype` schema, row count, and a projected hitlist read.
- [x] Add the production projection columns and implement the classification /
      collapse policy in `data/hitlist_source.py` using the public selection
      semantics in `data/flank_selection.py` where applicable.
- [x] Thread row-level mapping metadata through record, sample, collator, device
      transfer, and held-out prediction/diagnostic surfaces without making it a
      model feature.
- [x] Add focused tests for every category, frame-order invariance, missing
      identifiers, repeated canonical occurrences, unknown-flank/terminus
      behavior, metadata propagation, and unchanged valid target masks.
- [x] Run focused tests, lint/format checks for touched files, and the full test
      suite.
- [x] Run a capped real hitlist ingest and prove unresolved rows carry `?/?`
      while resolved rows retain their selected flanks and all assay labels.

### Experiment gate

- [x] Before launching, read `experiments/EXPERIMENT_WORKFLOW.md` and write a
      detailed experiment spec under `experiments/agents/codex/plans/`.
- [x] Register one experiment directory comparing the legacy selection policy
      against ambiguity masking on the same rebuilt data, split, seeds, model,
      and hardware contract.
- [x] Report held-out validation and test metrics overall and stratified by
      `single`, `flanks_agree`, `within_gene_canonical`, cross-gene unresolved,
      and within-gene unresolved categories; preserve per-example predictions.
- [x] Use the result to decide whether candidate-junction marginalization is
      warranted, and close the experiment in `experiments/experiment_log.md`.

## Review

> **2026-09-04 correction:** The completed 2026-09-02/03 experiments below are
> historical artifacts, not valid policy-selection evidence. Their legacy arm
> converted nullable unmapped flanks to `NAN` while masking cleared them, so the
> comparison was not restricted to genuinely ambiguous junctions. See the
> data-trust audit and remediation plan later in this file.

- Refreshed the active shared-virtualenv editable install so both runtime and
  distribution metadata report hitlist 1.55.8. Rebuilt only the mappings
  artifact: 5,880,924 rows, `gene_biotype` present, artifact contract v2.
- Added frame-order-invariant mapping classification and production collapse.
  Unique canonical selection is now restricted to within-gene ambiguity;
  unresolved cross-gene/residual within-gene junctions carry `?/?` and no
  position/terminus claim. Mapping diagnostics propagate through held-out
  predictions without becoming model input or reducing valid assay weights.
- Verified a capped real ingest, exact supervision parity across both policies
  for all four loaded modalities and all three experiment seeds, focused tests,
  full tests (`1660 passed, 4 skipped`), and lint/format checks.
- Completed the registered six-arm H100 comparison. Masking had no material
  overall test regression (exact Spearman +0.0030; RMSE -0.0059), but on the
  small unresolved exact test union it was inconsistent across seeds and
  averaged -0.0138 Spearman / +0.0129 RMSE. Keep explicit unknown masking and
  defer candidate marginalization; the predeclared investment gate did not
  pass. GM12878 expression remains deliberately unwired.

# Mapping ambiguity path-forward assessment (2026-09-02)

- [x] Verify the current `hitlist` dependency/version, cache schema, and exact ingest failure.
- [x] Trace how Presto selects source mappings and propagates flank context, including whether bulk and single-row paths differ.
- [x] Validate the proposed interventions (cache rebuild, expression join, ambiguity weighting/marginalization) against the present code and tests.
- [x] Recommend a sequenced path with immediate unblock, measurement gates, and separately scoped follow-up work.

## Review

Recommendation: repair the cache first, then implement ambiguity handling, and defer
the expression join until its data coverage expands.

- Runtime hitlist source is 1.55.8; the active shared virtualenv's editable
  `.dist-info` is stale at 1.55.0. The old mappings artifact was built at
  2026-09-02 03:34 UTC, consistent with hitlist 1.55.2, but neither the parquet
  nor its sidecar stamps a producer version, so 1.55.2 is an inference rather
  than authoritative metadata.
- Reproduced the blocker: projecting `gene_biotype` from the 5,862,627-row
  mappings parquet raises `pyarrow.lib.ArrowInvalid`. The sidecar has no
  artifact contract and its schema lacks `gene_biotype`.
- A targeted `build_peptide_mappings()` is the minimal repair. The documented
  `hitlist build observations` would rebuild more than the sidecar here because
  `observations_meta.json` is also legacy and lacks its current artifact version.
- Presto's bulk collapse requests neither `protein_id` nor `gene_name`, so its
  advertised deterministic protein-id fallback and expression hook are not
  active in that path. It records only aggregate ambiguity stats, not per-row
  confidence.
- The usable expression artifact has one line key (GM12878), 23,716 gene rows,
  and no transcript rows. Other resolver keys currently return empty expression
  frames, so wiring expression now has narrow and gene-only benefit.
- Cheap ambiguity policy: preserve agreed flanks; use the unique canonical
  transcript only for within-gene ambiguity; represent unresolved cross-gene
  and residual within-gene disagreement as unknown flank context rather than
  teaching one arbitrary junction as fact. Keep the assay label usable for
  peptide/MHC paths. Treat candidate-junction marginalization as a later,
  registered ablation gated on flanks showing held-out value.

# Gap Closure: provenance/state factorization (2026-08-27)

Addresses the gaps recorded in `docs/model_io_contract.md` S8.

| gap | state |
|---|---|
| 1 - validation not peptide-disjoint | closed: `peptide_grouped_split_indices`, disjointness asserted after the split |
| 2 - in-vivo path gets no gradient | **still open** — factorization made it expressible, but every excision-supervised row is protein-sourced so the in-vivo terms are multiplied by zero. Found in review; see contract S8. |
| 3 - flat `machinery` axis | closed: split into source / digest / stimulus / apm_perturbation |
| 4 - `s_len` conflates two mechanisms | closed: length and missed-cleavage gated to the protein branch |
| 5 - `processing` and `excision` parallel | **open**: merging changes an existing task's semantics; wants Stage 4 arm C first |
| 6 - detectability validated out of domain | set builder landed (`dual_corpus_transfer_set`); measuring it is an experiment |
| 7 - T-cell context conditioning legacy | **open**: removal materially changes T-cell predictions; needs its own before/after |

Review of this branch (`/code-review 5 high`) found 15 issues, four of them
verified empirically. The most important overturned a claim in this table: gap 2 is
**not** closed. A test I wrote asserted the in-vivo path receives gradient, but it
hand-built an `mhc`-source row carrying an excision target, which the data pipeline
never produces. It proved the wiring can carry gradient, not that data does.

Fixed from that review:
- `"on rate"` matched the substring inside `"dissociati*on rate*"`, typing off-rate
  measurements as KON
- `Presto._init_weights` re-randomized every `nn.Embedding`, silently destroying the
  excision head's deliberate zero-init of the length table (and one test passed
  *because* of the clobber)
- `collate_dict_batch` never built `t_half`/`tm` qualifiers, so switching those to
  censored losses made them vanish silently rather than fall back to MSE

Gaps 5 and 7 are deliberately not bundled here. Both change the behavior of an
existing supervised path, and folding either into a refactor whose whole point is to
make measurement trustworthy would make the refactor unmeasurable.

# Protease-Conditioned Excision + MS Detectability Reorg (2026-08-26)

Design spec: `tasks/protease_detectability_spec.md`. This section is the execution plan.

## Decisions taken

- Data layer: **migrate to hitlist-backed loading** (user, 2026-08-26).
- Scope: **restructure the DAG** back to the `docs/design.md` latent set, in addition to
  the additive excision/detectability work (user, 2026-08-26).
- `M` (machinery) and acquisition metadata are **output-side only** — no contract
  amendment needed. See spec S2.3.

## Findings that motivate the ordering

- **Flanks have never been used.** `data/merged_deduped.tsv` has 31 columns and no
  flank columns; the merged-TSV reader builds `ProcessingRecord(...)` without
  `flank_n`/`flank_c` (`scripts/train_iedb.py:3898-3908`); `PrestoCollator` only
  tokenizes flanks `if any(flank_n_values)` (`data/collate.py:1274`), so
  `flank_n_tok = flank_c_tok = None` and the model substitutes one `<MISSING>` token
  (`models/presto.py:985-1009`). Every result in `experiments/` — including the L2
  baseline in `model_to_beat.md`, whose recorded inputs list `nflank`/`cflank` — was
  trained on empty flank segments. Junction context is the substrate for excision,
  so the data migration must come first.
- **Docs describe 10-12 latents; the code has 5** (`processing`, `ms_detectability`,
  `species_of_origin`, `pmhc_interaction`, `recognition`, `models/presto.py:166-196`),
  with class splits as linear projections. `docs/design.md` S7.1 and `TODO.md` are stale.
- **Baseline comparability is already broken** by the data migration, which makes this
  the right moment to absorb the DAG restructure — the alternative is breaking
  comparability twice.
- **Three trainers exist.** `scripts/train_iedb.py` is canonical and multi-task but
  emits only `metrics.csv`/`metrics.jsonl` (`training/run_logger.py`). Every Mar-2026
  experiment actually ran `scripts/focused_binding_probe.py`, which is the only path
  with AUROC/AUPRC and `val_predictions.csv`/`test_predictions.csv` — and it is
  hardcoded to binding. Phase-1's question is an *elution* metric, so neither path can
  answer it today.
- `curriculum_param_groups` (`models/presto.py:2123-2214`) and
  `core_supervision_loss` (`:2055-2107`) have **no callers**. `docs/training_spec.md:10-11`
  forbids hard stage boundaries. Do not build on them.

## Stage 0 — hitlist-backed data layer

- [ ] Add `hitlist` to `pyproject.toml` dependencies
- [ ] `data/hitlist_source.py`: MHC corpus from `generate_training_table(map_source_proteins=True)`
      (ships `n_flank`/`c_flank` at 100% across 2.77M mappings) → `PrestoSample` lists
- [ ] Thread `flank_n`/`flank_c` through every `PrestoDataset` modality loop
      (`data/loaders.py:1677-1948`), not just the processing loop
- [ ] Keep `--merged-tsv` path behind a flag for one release so existing experiment
      bundles still reproduce (`experiments/EXPERIMENT_WORKFLOW.md` requires it)
- [ ] **Experiment 0a**: L2 recipe, hitlist source, flanks OFF vs merged-TSV — parity check
- [ ] **Experiment 0b**: L2 recipe, hitlist source, flanks ON vs OFF — first honest
      measurement of what junction context buys. Publishable on its own.

### Stability assay structure (found while building the adapter, 2026-08-26)

`half life` is not one assay. Corpus-wide it is 10,013 rows across six methods —
purified MHC/direct/radioactivity 6,629, purified MHC/direct/fluorescence 3,188,
cellular MHC/direct/fluorescence 155, `binding assay` 32, cellular/direct/radioactivity 5,
lysate MHC/direct/radioactivity 4. A radioactive dissociation half-life and a
fluorescence-polarization half-life differ by a method offset, exactly like IC50 vs KD.

- [x] `StabilityRecord` / `KineticsRecord` now carry `assay_method`; the mix is recorded
      in run stats (`_method_counts`) instead of being discarded at ingest
- [ ] Give `t_half` output-side per-method structure, mirroring what
      `_categorize_binding_assay_type` (`data/collate.py:657-700`) already does for
      binding. Today `t_half` is a single MSE task that pools all six methods.
- [x] `t_half` and `tm` are censor-aware. `PrestoSample` now carries `t_half_qual` /
      `tm_qual`, the collator emits them into `target_quals`, and both specs use
      `loss_type="censor"`. The transforms are monotone increasing (unlike the
      inverting affinity encoding), so the censor codes carry through unchanged.
- [ ] **Coverage regression to resolve before any hard swap**: hitlist has Tm 178 vs the
      merged funnel's 1,250, and half-life 10,013 vs 11,375. Union the two sources rather
      than replacing — hitlist also has no tcell / tcr_evidence / processing.
- [x] `PrestoSample` carries `stability_assay_*` / `kinetics_assay_*`; the shared
      prep/geometry/readout factorization (`_factorize_binding_assay_method`) now applies
      to stability and kinetics rows instead of typing them `unknown`
- [x] `T_HALF` / `TM` / `KOFF` / `KON` appended to `BINDING_ASSAY_TYPES`. Stability and
      kinetics rows no longer type as `OTHER`, indistinguishable from an unrecognized
      binding assay. `_categorize_binding_assay_type` checks them *before* the bare
      `"kd"` test, because "50% dissociation temperature" contains "dissociation" and
      would otherwise read as a KD. Checkpoint compatibility handled by
      `Presto._grow_appended_embeddings`, which extends any embedding whose vocabulary
      grew, preserving learned rows and leaving appended rows at their fresh init.
      The frozen v6 parameter-count contract moved 27,186 -> 27,218 (4 rows x 8 dims);
      updated with the rationale in the test docstring rather than silently.
- [x] Full assay inventory written up: `docs/assay_learning_scheme.md`

### Fixed during Stage 3 (2026-08-26)

- [x] **`train unified` silently dropped every MHC row by default.** MHC sequence
      resolution was gated on `if args.index_csv:`, which defaults to `None`
      (`IEDB_DEFAULTS`), but the resolver is mhcseqs-first with the CSV index only as a
      *fallback* and resolves fine with `index_csv=None`. With the guard in place a
      default invocation resolved 0 alleles, then `filter_unresolved_mhc` (also default
      true) dropped 100% of binding/elution/tcell/stability rows. The coverage report
      printed `resolved=0/N`, which reads as a data problem rather than a skipped code
      path. Guard removed; resolution now always runs.

### Import footgun (found 2026-08-26)

Launching Presto with `~/code` on `sys.path` silently disables all MHC sequence
resolution: `~/code/mhcseqs/` has no `__init__.py`, so Python treats it as an empty
namespace package that shadows the installed `mhcseqs`. The trainer then reports
`resolved=0/N` and drops every MHC row, which reads as a data problem. Worth a guard —
`presto train` could assert `mhcseqs.__file__ is not None` at startup and fail loudly.

- [x] `_assert_mhcseqs_importable()` runs at the top of `run()` and exits with the cause
      and the fix. Verified it passes in a healthy environment and fires on a simulated
      shadowed import.
- [ ] **The test suite itself runs shadowed.** Adding the guard immediately failed
      `test_run_fails_fast_when_strict_mhc_resolution_finds_unresolved`, because pytest
      puts the repo's parent (`~/code`, which holds a `mhcseqs/` directory) on
      `sys.path`. That test now opts out, but the implication is broader: any test that
      believes it is exercising real allele resolution is silently getting an empty
      namespace package. Worth auditing which tests those are, and whether
      `pytest.ini`/`conftest.py` should prepend the installed package path instead.

### Flaky tests under xdist — now a pattern, not a one-off

Two different tests have failed intermittently under `./test.sh` (pytest-xdist) on
2026-08-26, each passing in isolation and on a clean re-run:

- `tests/test_groove_baseline.py::TestGrooveBaselineDifferentGrooves::test_different_grooves_differ`
- `tests/test_distributional_ba.py::test_quantile_head_loss_backward[affine]`
- `tests/test_trainer.py::TestTrainerSmoke::test_trainer_multiple_steps`

Neither is touched by this change set. Two independent tests flaking the same way points
at shared state across xdist workers — most likely global torch RNG seeding, since both
assert on numerically-derived differences. This gates experiment promotion, so it is
worth chasing rather than re-running until green.

- [x] Root-caused and fixed: both tests were unseeded. The groove test compares two
      forward passes of a randomly-initialized model at `atol=1e-6` while changing one
      token out of 91 pooled positions, so an unlucky init puts the delta under
      tolerance. The quantile test asserts `(h.grad != 0).any()` on random inputs
      through a random head. Both now seed `torch.manual_seed(0)` (and the groove test
      draws tokens from a seeded generator). The trainer smoke test is the same story:
      unseeded init with a deliberately high `lr=1e-2`, asserting the loss does not grow
      10x in five steps. Three instances of one pattern — unseeded randomness behind a
      numeric assertion. Worth a repo-wide sweep for the rest.
- [x] Fixed as a class rather than instance-by-instance: `tests/conftest.py` seeds
      torch before every test via an autouse fixture. A fourth instance
      (`test_loss_backward[hlgauss-d1_affine]`) surfaced while patching the third,
      which is what prompted the systematic fix. Suite verified green over four
      consecutive full runs.
- [ ] The underlying assertions are still weak — several only hold for a given draw.
      Seeding makes them reproducible, not correct. Worth revisiting the ones that
      compare a random model against itself at `atol=1e-6`.

## Stage 1 — DAG restructure (isolated, own regression)

- [ ] Split `LATENT_ORDER` / `LATENT_SEGMENTS` / `LATENT_DEPS` (`models/presto.py:166-196`)
      to the `docs/design.md` S7.1 latent set
- [ ] Update `_classify_parameter` (`:2222-2288`) — substring routing will misfile new names
- [ ] Checkpoint compat shim in `_load_from_state_dict` (`:823-966`)
- [ ] Update `docs/design.md`, `TODO.md`, `model_to_beat.md` to match the code
- [ ] **Experiment 1**: regression vs Stage 0b, same data, 3 seeds. Gate: no loss.

## Stage 2 — Excision heads (machinery-parameterized readout)

- [ ] `s_N` / `s_C` two-site factorization replacing the single processing scalar
      (`ClassProcessingPredictor`, `models/presto_modules.py:50-62`)
- [ ] Machinery indexes the readout, pinned to `sources.yaml` profiles; proteasome =
      learned convex mixture. Trunk stays sequence-only.
- [ ] Test: `M` is unreachable from binding/presentation/recognition outputs
- [ ] **Positive controls (run before believing anything else)**: `M=trypsin` recovers
      K/R; `M=chymotrypsin` recovers F/W/Y/L/M

## Stage 3 — One trainer: detectability + excision inside `train unified`

The new supervision must land in the canonical unified path, not in a fourth
trainer. That forces the trainer consolidation, so it belongs here rather than after.

### 3a. Consolidate the trainers

- [x] `training/holdout_eval.py` — generic per-task held-out metrics, no sklearn
      dependency (exact AUROC/AUPRC/Spearman/Pearson + binary and regression blocks),
      with `TaskPredictionAccumulator` for masked per-example collection. 19 tests.
- [x] Per-task metric family derived from `TaskLossSpec.loss_type`, so a task added to
      the registry gets held-out metrics with no second table to maintain
- [x] Wired into `scripts/train_iedb.py`: a held-out pass after training builds one
      accumulator per `LOSS_TASK_SPECS` entry and writes `summary.json` and
      `val_predictions.csv` into the run dir, plus a `holdout` split in `metrics.csv`.
      Callables are injected so `holdout_eval` stays free of a training-script import.
      Wrapped so a diagnostics failure cannot fail a training run.
- [ ] Extend to a separate test split (currently val only) and per-epoch curves
- [ ] `scripts/train_iedb.py` emits `summary.json`, `epoch_metrics.csv`,
      `val_predictions.csv`, `test_predictions.csv` alongside the existing
      `RunLogger` output, matching the experiment-dir contract in `AGENTS.md`
- [ ] `scripts/focused_binding_probe.py` becomes a thin wrapper over the unified path
      (or is deprecated with its recipe preserved) — it must keep reproducing the L2
      baseline bit-for-bit until Stage 5 says otherwise
- [ ] Decide the fate of `training/trainer.py` (no callers) and
      `curriculum_param_groups` / `core_supervision_loss` (no callers)

### 3b. Corpus + supervision

- [ ] Prototype hitlist **R1** (`build_detectability_training_set`) locally; upstream after
- [ ] Bulk corpus → `PrestoSample` with empty `mhc_a`/`mhc_b` (existing `<MISSING>` path,
      `data/collate.py:531-538`); junction context from `start_position`/`end_position`
- [ ] `TargetSpec` (`data/collate.py:56-127`) + `TaskLossSpec`
      (`scripts/train_synthetic.py:173-461`) for detectability (ordinal over the
      fraction-depth ladder) and for machinery-conditioned excision
- [ ] Add fields to `PrestoBatch` **and** to `PrestoBatch.to()` (`:300-386`) — silently
      dropped on device transfer otherwise
- [ ] Per-protein abundance offset term (shared by both branches)
- [ ] Output-side platform readouts on `ms_detectability_vec` (`docs/design.md:897-903`,
      specified and never implemented)
- [ ] `IEDB_DEFAULTS` (`scripts/train_iedb.py:134-221`) entry for every new arg, or
      `_resolve_run_args` won't backfill it

## Stage 3c — Sampler rewrite

The current `BalancedMiniBatchSampler` (`data/loaders.py:2477+`) cannot serve this DAG:
it materializes `dataset[idx]` for all indices at construction (`:2524`),
`_build_binding_family_index` is O(n²) per peptide (`:2695`), its 7 strata are
hardcoded, and it has no notion of the contrasts the identification argument depends on.

- [ ] **Columnar metadata table.** Build strata from the record lists / a numpy
      column table, never by instantiating `PrestoSample`. Corpus is heading for ~6M
      rows (2.8M elution + 2.05M bulk observed + ~0.7M in-silico negatives + the rest).
- [ ] **Declarative strata.** Replace the 7 hardcoded keys with a `StratumSpec` list.
      Existing: task, source, label, allele, mhc_class, species, synthetic.
      New: `machinery` (proteasome / trypsin / chymotrypsin / LysC / GluC),
      `branch` (mhc | shotgun), `acquisition_arm` (instrument x fractionation depth x
      enrichment), `condition_category` (APM / KO axis, Stage 6), `source_protein`.
- [ ] **Declarative contrast groups**, generalizing the existing same-peptide/
      different-allele binding pairing (`_build_binding_family_index`) into
      `ContrastSpec(name, group_by, vary, min_members, batch_quota)`. Each batch is
      filled to a quota with complete groups, then topped up by weighted sampling:

      | contrast | group_by | vary | what it identifies |
      |---|---|---|---|
      | `detectability` | source protein, enzyme, depth arm | observed vs in-silico-negative | `detect`, with excision ~1 and abundance fixed |
      | `protease` | source protein | enzyme | `s_N`/`s_C` cleavage chemistry |
      | `depth` | peptide | fraction-depth arm | the graded detectability ladder |
      | `binding_family` | peptide | allele | existing affinity ranking losses |
      | `apm_arm` (Stage 6) | line, allele | KO vs WT | `s_N` / ERAP trimming |

      Note `apm_arm` cannot come from allele stratification — a KO arm shares its
      genotype with its WT control by construction, so it needs explicit pairing.
- [ ] O(n²) fix: groupby on `peptide_id` with sorted-interval comparison instead of the
      pairwise scan
- [ ] Register `bulk_ms` in `_sample_task_group` (`:2576-2595`) or it lands in `"other"`
- [ ] Benchmark construction time + peak RSS at full corpus scale; assert in tests

Honest scope note: for plain BCE the contrasts are variance reduction rather than a
mathematical requirement. They become load-bearing once the per-protein abundance
offset exists (it is only identifiable per step if both arms are in the batch) and for
any ranking/ordinal term. Do not oversell them as strictly necessary.

### Open design question surfaced by the implementation

`processing_logit` (`ClassProcessingPredictor`) and `excision_logit`
(`ExcisionHead`) now coexist as parallel scores of the same biology: both ask whether
this peptide was cut out of its source protein. Excision is the factorized,
machinery-conditioned version (`s_N + s_C + s_len`); processing is the legacy single
scalar supervised by IEDB processing rows.

They should probably become one head, with `processing_logit` defined as
`excision_logit` evaluated at the in-vivo machinery. That is a change to the
processing task's semantics, so it wants evidence rather than a unilateral edit — Stage
4 arm C measures whether excision supervision helps at all, which is the right gate
for it.

- [ ] Decide whether `processing_logit` becomes a machinery-conditioned view of
      `excision_logit`, after Stage 4 arm C

### Naming and scope, resolved 2026-08-26

- [x] `liberation` renamed to **`excision`** throughout (210 occurrences, 20 files).
      Chosen for being disjoint from adjacent biology: "cleavage" already names a
      *per-site* score in this field (NetChop), and "processing" is taken inside Presto.
      Excision says the thing — the peptide is cut out of a larger protein — and covers
      both the in-vitro proteases and the in-vivo pathways.
- [x] **Missed-cleavage term added** (`s_internal`). Matching both termini is not
      sufficient: 59.4% of observed tryptic peptides carry zero internal K/R, 29.7% one,
      8.6% two, so internal sites are a strong constraint the two junction scores could
      not see. Applied only to machinery with a hard rule; the proteasome is processive
      and is exempt.
- [ ] **`s_len` conflates two different things.** For an in-vitro digest, length follows
      from cleavage-site spacing. For class I, the 8-11mer distribution is set mostly by
      the MHC groove and TAP — so the in-vivo length term attributes MHC selection to the
      protease, and the model can exploit that. Consider dropping `s_len` for in-vivo
      machinery once presentation carries the length preference.

## Stage 4 — The decision gate

"With vs without" is not a well-posed comparison: adding the bulk corpus adds data, a
loss, and junction-context supervision at once. The gate is a factorial, all arms on
identical MHC splits, 3 seeds, primary metric held-out **elution AUPRC on the MHC
branch**:

| arm | bulk corpus | supervises `detect` | supervises `s_N`/`s_C` | isolates |
|---|---|---|---|---|
| A (control) | no | no | no | Stage 0b baseline; `detect` stays a free bottleneck |
| B | yes | yes | no | does an *identified* detectability term help elution? |
| C | yes | no | yes | does cleavage-chemistry transfer help? |
| D | yes | yes | yes | full model |
| E (negative control) | yes | yes, **labels shuffled** | no | if E ≈ B the gain is extra gradient signal, not detectability |

- [ ] **Transfer check — the detectability term is validated out of domain.**
      `ms_detectability` is trained *and* scored only on shotgun rows, but it is *used*
      on MHC rows inside the elution sum. Nothing currently measures whether it means
      anything for an MHC ligand. **24,125 peptides appear in both corpora** (9-mers
      4,559, 10-mers 3,016, 11-mers 2,628, 8-mers 1,627), which is a real in-domain
      test set: does the detectability logit predict shotgun detection for peptides
      that are also MHC ligands? Run this alongside the mechanism check.
- [ ] **Watch `w_ms_detectability` in the elution head.** `presentation` and `elution`
      share one target (`target_key="elution"` for both specs,
      `scripts/train_synthetic.py:231,240`), so the sum and one of its components are
      trained on the same label. The optimizer can satisfy both by driving
      `softplus(w_ms_detectability) * detect` toward zero — detectability would stay
      identifiable as a latent while contributing nothing to elution. In the 1-epoch
      validation runs both weights sat at init (1.3085 / 1.3095, init 1.313), which is
      uninformative rather than reassuring. Log both weights per epoch in arms B and D.
- [ ] **Mechanism check, separate from the outcome check**: correlation between
      `ms_detectability_logit` and held-out shotgun detection, on peptides unseen in
      training. Expected ~0 in arm A (the latent is absorbing presentation residual),
      high in B/D. This is what "identifiable" means operationally.
- [ ] **Experiment 4**: arms A-E, 3 seeds. Promote to `model_to_beat.md` only if D or B
      beats A on elution AUPRC *and* E does not.

## Stage 5 — Closure (AGENTS.md)

- [ ] Experiment dirs + `reproduce/` bundles for every experiment above
- [ ] Update `experiments/experiment_log.md` and `experiments/model_to_beat.md`
- [ ] Note in `model_to_beat.md` that pre-2026-08 baselines trained without flanks

## Deferred — knockout axis

Blocked on hitlist R3 (per-observation sample anchor + APM columns; not yet filed).
Supervises `s_N` via the ERAP1/ERAP2 KO panels. See spec S5.

# Repo Hygiene and History Tracking (2026-03-20)

## Spec

- Goal: reduce repo noise by tracking durable source, small useful data artifacts, and experiment history, while excluding disposable generated outputs.
- Motivation:
  - the worktree still contains a large amount of useful untracked source and experiment history mixed with regenerable raw outputs
  - the user wants Python source, sub-100MB data artifacts, and experiment history checked in
  - the user does not want disposable outputs like ad hoc raw artifacts and Modal pull directories polluting status
- Required changes:
  - classify remaining untracked content into:
    - durable source/code
    - small useful data artifacts
    - experiment history to preserve
    - disposable/generated outputs to ignore or remove
  - update ignore rules so obvious disposable paths stop reappearing
  - remove trivial junk files and disposable untracked roots where safe
  - stage the durable slice for a future commit
- Success criterion:
  - `git status` no longer shows raw `artifacts/`, `modal_runs/`, `.DS_Store`, or one-off modal result dumps
  - durable Python files, selected data artifacts, and experiment directories are staged or otherwise ready for a clean commit
  - the remaining dirty state is explainable as intentional tracked code changes rather than raw output noise

## Execution

- [x] Update ignore rules for disposable generated outputs
- [x] Remove trivial disposable junk and backup files
- [x] Stage durable Python/source files
- [x] Stage useful small data artifacts under 100MB
- [x] Stage experiment history and coordination docs
- [x] Review the resulting worktree and summarize what remains

## Review Notes (2026-03-20)

- Added ignore rules for disposable or regenerable roots and outputs:
  - `artifacts/`
  - `modal_runs/`
  - `modal_train_result*.json`
  - `.DS_Store`
  - large or backup derived dataset files under `data/`
- Removed obvious disposable files:
  - `experiments/.DS_Store`
  - `data/merged_deduped.pre_20260317_bagrefresh.tsv`
  - `data/merged_deduped_funnel.pre_20260317_bagrefresh.*`
  - root-level `modal_train_result*.json`
- Staged the durable slice:
  - modified and untracked Python source
  - updated tests
  - small useful data artifacts under `data/`
  - top-level experiment history under `experiments/`
  - experiment coordination docs and per-agent plans
- Left raw bulky roots on disk but ignored for safety:
  - `artifacts/` is about `1.31 GB`
  - `modal_runs/` is about `0.50 GB`
- Resulting state:
  - no unstaged code/data/history noise remains
  - the worktree is effectively reduced to one large staged commit candidate plus intentionally ignored local bulk

## Follow-up: Split Commit Stack (2026-03-20)

- Goal: break the large staged durability/history snapshot into a few coherent commits instead of one oversized mixed commit.
- Planned commit groups:
  - commit 1: repo hygiene and ignore policy
  - commit 2: MHC resolver / dataset-unification / `mhcseqs` plumbing + supporting tests/scripts
  - commit 3: small durable data/reference artifacts needed for the new pipeline
  - commit 4: experiment workflow docs, per-agent planning area, and experiment history backfill
- Success criterion:
  - each commit has a clear theme
  - no unstaged work is left behind accidentally
  - the final stack is easy to review and continue from on another machine

## Follow-up: Repo Inventory and Retention Guide (2026-03-20)

- Goal: make the current repository contents legible so future cleanup decisions are based on an explicit inventory instead of guesswork.
- Required changes:
  - add a repo inventory / retention document under `docs/`
  - explain clearly what is committed vs local-only ignored
  - summarize the same split briefly in the root `README.md`
  - add an experiment-specific note in `experiments/README.md` about what experiment artifacts are preserved vs intentionally left local
- Success criterion:
  - a new contributor can answer “what is in this repo right now?” from the docs
  - the keep / regenerate / ignore boundaries are explicit

## Review Notes (2026-03-20)

- Added `docs/repo_inventory.md` as the repo-wide retention and inventory guide.
- Updated `README.md` with a short “Repo At A Glance” section that states:
  - what is intentionally committed
  - what is intentionally local-only and ignored
  - where to find the full retention guide
- Linked the new guide from `docs/index.md`.
- Updated `experiments/README.md` with:
  - a link back to the repo-wide inventory guide
  - an experiment-specific retention policy covering what stays in git vs what remains local-only
- Added an operational checklist to `docs/repo_inventory.md` covering:
  - safe to delete locally now
  - keep locally until regenerated elsewhere
  - keep committed / not disposable
  - the most useful inspection commands

# Global Manual-Dropout Default (2026-03-20)

## Spec

- Goal: remove backend-specific dropout behavior from the focused PF07 path by making seeded `manual_dropout` the default on all devices, not just on `mps`.
- Motivation:
  - the user does not want subtle behavior differences between CPU, CUDA, and MPS to come from different dropout implementations
  - the current state still has a split:
    - CPU/CUDA default to native `nn.Dropout`
    - MPS `auto` uses `manual_dropout`
  - that split is exactly the kind of silent hardware-dependent contract drift the user wants to avoid
- Required changes:
  - redefine the default runtime mode so `auto` applies `manual_dropout` on all devices
  - keep explicit `off` for native backend dropout if someone wants to benchmark it intentionally
  - keep explicit `zero_dropout` as a fallback/debug mode
  - update docs/tests/local-resume guidance to treat manual dropout as the default cross-hardware contract
- Success criterion:
  - default-path focused runs on CPU and MPS report `mps_safe_mode_applied = manual_dropout`
  - tests cover the new default semantics
  - a small registered confirmation run closes under the new default path

## Execution

- [x] Update lessons with the new user correction about avoiding backend-divergent dropout defaults
- [x] Change the focused runtime so `auto` means seeded `manual_dropout` on all devices
- [x] Update tests and docs to reflect the new default contract
- [x] Run a small confirmation under the default path and close the result

## Review Notes (2026-03-20)

- The focused runtime now uses seeded manual dropout by default on all devices:
  - `--mps-safe-mode auto` now maps to `manual_dropout` on CPU, CUDA, and MPS
  - `off` is now the explicit native-dropout opt-out
  - `zero_dropout` remains only as explicit MPS fallback/debug mode
- Updated tests in `tests/test_focused_probe.py` to lock the new semantics:
  - `auto` uses manual dropout on both CPU and MPS
  - `off` is the no-op native-dropout path
- Registered and closed `experiments/2026-03-20_0920_codex_cpu-vs-mps-allclass1-auto-default-confirmation`.
- The default-path confirmation matched the explicit-manual behavior:
  - launch used `--mps-safe-mode auto`
  - runtime summaries showed `mps_safe_mode_applied = manual_dropout` on both backends
  - metrics were effectively the same as the prior explicit-manual run
- Practical contract:
  - `auto` is now the right default for local CPU/MPS/CUDA focused runs
  - use `off` only if you intentionally want native backend dropout for comparison

# Realistic All-Class-I CPU vs MPS Validation (2026-03-19)

## Spec

- Goal: validate the post-fix manual-dropout contract on a more realistic all-class-I PF07 run, not just the tiny 200-row smoke comparisons.
- Motivation:
  - the dropout implementation itself is now hardware-independent when `manual_dropout` is forced on both backends
  - the remaining question is whether local Apple Silicon `mps` is usable on a materially larger honest PF07 class-I training slice
  - the active all-class-I local rerun launcher currently lacks the small-run controls needed for an efficient CPU-vs-MPS validation
- Required changes:
  - extend the active all-class-I local launcher with:
    - condition filtering
    - optional `max_records` passthrough
  - keep the same honest input/output contract:
    - inputs only `nflank`, `peptide`, `cflank`, `mhc_a`, `mhc_b`
    - supervised outputs `IC50`, `KD`, `KD(~IC50)`, `KD(~EC50)`, `EC50`
  - compare matched CPU vs MPS on:
    - one current-best PF07 downstream condition
    - all-class-I numeric binding data
    - forced `manual_dropout` on both backends
- Success criterion:
  - both local runs complete with full artifacts
  - dropout implementation is identical across hardware
  - experiment README and canonical log state clearly whether observed drift is now acceptably small for local MPS training use

## Execution

- [x] Write the detailed all-class-I CPU-vs-MPS validation plan under `experiments/agents/codex/plans/`
- [x] Add condition-filter and optional `max_records` controls to the active all-class-I local launcher
- [x] Register and run a matched all-class-I CPU-vs-MPS validation experiment with forced manual dropout
- [x] Close the experiment README and update `experiments/experiment_log.md` with the conclusion

## Review Notes (2026-03-19)

- Added `--condition-keys` and `--max-records` to the active all-class-I local rerun launcher so reduced validation runs do not require relaunching the full 9-condition family.
- Registered and closed `experiments/2026-03-19_1505_codex_cpu-vs-mps-allclass1-manualdropout-validation`.
- Fixed hardware-parity contract for the validation family:
  - same model
  - same data slice
  - same seed/split seed
  - same seeded `manual_dropout` implementation on both CPU and MPS
- Reduced all-class-I validation result on `max_records=5000`, `epochs=3`:
  - `cpu`: Spearman `0.20249`, AUROC `0.59125`, AUPRC `0.43531`, RMSE log10 `1.38687`
  - `mps`: Spearman `0.30026`, AUROC `0.65745`, AUPRC `0.48325`, RMSE log10 `1.36865`
- Interpretation:
  - exact backend parity still is not guaranteed
  - but after controlling dropout implementation, Apple Silicon `mps` is now credible for local focused PF07 training
- Practical follow-up:
  - the checked-in local resume helper for the unfinished all-class-I rerun now defaults to `PRESTO_LOCAL_MPS_SAFE_MODE=manual_dropout` so local CPU and MPS use the same dropout implementation unless explicitly overridden

# MPS Training Stabilization (2026-03-19)

## Follow-up Spec: Hardware-Consistent Dropout

- Goal: replace the temporary MPS `zero_dropout` safeguard with real dropout that behaves consistently across CPU and MPS.
- New evidence from targeted debugging:
  - zeroing only `nn.Dropout` modules makes the first MPS train batch finite
  - zeroing only `nn.MultiheadAttention.dropout` does not fix the NaNs
  - replacing `nn.Dropout` modules with a manual Bernoulli-mask implementation keeps MPS finite with gradients still finite
- Implication:
  - the bad op is ordinary `nn.Dropout` on this path, not attention-weight dropout
  - we can preserve the intended dropout rate if we swap `nn.Dropout` for a backend-neutral manual implementation instead of turning dropout off
- Requirements:
  - keep attention dropout unchanged
  - preserve dropout probability `p`
  - keep CPU/CUDA usable
  - keep a `zero_dropout` fallback in case the manual path regresses later
- Success criterion:
  - matched local CPU-vs-MPS validation with manual dropout completes on both backends
  - MPS no longer needs `zero_dropout` in `auto`
  - docs and experiment logs describe the new contract honestly

## Follow-up Execution

- [x] Write the detailed hardware-consistent-dropout plan under `experiments/agents/codex/plans/`
- [x] Implement a backend-neutral manual dropout module and runtime replacement helper
- [x] Update the MPS runtime mode so `auto` prefers manual dropout over zero dropout
- [x] Add targeted tests for the new manual-dropout mode
- [x] Run registered CPU-vs-MPS validation families with manual dropout on both backends

## Follow-up Review Notes (2026-03-19)

- Implemented `ManualDropout` in `scripts/focused_binding_probe.py`:
  - explicit Bernoulli mask
  - preserved dropout probability `p`
  - `manual_dropout` can be forced on any device
  - `auto` now maps to `manual_dropout` on `mps`
- The root-cause split was confirmed directly:
  - zeroing only `nn.Dropout` fixes the first-batch MPS NaN
  - zeroing only `nn.MultiheadAttention.dropout` does not
  - so attention dropout stays untouched in the manual path
- Added tests covering:
  - `auto` on `mps` now applies `manual_dropout`
  - `manual_dropout` can be forced on CPU
  - seeded manual dropout is reproducible
- Registered validation families:
  - `experiments/2026-03-19_1338_codex_cpu-vs-mps-manual-dropout-parity`
    - both backends completed with nonzero manual dropout
    - still showed noticeable CPU/MPS drift because masks were using device-local RNG
  - `experiments/2026-03-19_1412_codex_cpu-vs-mps-seeded-manual-dropout-parity`
    - both backends completed with the same seeded CPU-generated manual dropout masks
    - AUROC/AUPRC were very close, but Spearman still drifted
- Practical conclusion:
  - the dropout implementation can now be made genuinely hardware-independent
  - the remaining CPU/MPS metric gap is not caused by a dropout-contract mismatch
  - exact backend parity would require further investigation beyond dropout

## Spec

- Goal: make Apple Silicon `mps` usable for local focused PF07 training instead of diverging immediately with `non_finite_train_loss`.
- Motivation:
  - the registered CPU-vs-MPS smoke experiment showed that the matched `cpu` run completes while the matched `mps` run diverges at epoch `1`
  - local continuation on another machine is much more useful if Apple Silicon can run training directly instead of falling back to `cpu`
- Debugging requirements:
  - reproduce the tiny smoke failure deterministically
  - isolate whether the first non-finite value appears in:
    - model forward outputs
    - loss construction
    - gradients
    - optimizer step / parameter update
  - compare the same initial batch on `cpu` vs `mps`
- Implementation constraints:
  - do not weaken the core modeling contract
  - prefer explicit MPS-safe runtime behavior over hidden silent fallbacks
  - preserve `cpu` and `cuda` behavior
- Candidate stabilization levers to test:
  - MPS-specific matmul / precision controls
  - MPS-safe optimizer behavior if AdamW update math is the source of non-finites
  - selective CPU fallback for numerically unstable loss construction only if needed
  - MPS-specific guards around known unstable ops or parameter updates
- Success criterion:
  - a registered matched smoke rerun on `mps` completes under the same tiny PF07 contract
  - held-out metrics are finite and reasonably close to `cpu` on that same tiny run
  - docs and launcher guidance are updated so local Apple Silicon use is honest about remaining limitations

## Execution

- [x] Write the detailed MPS stabilization plan under `experiments/agents/codex/plans/`
- [x] Reproduce and localize the first non-finite on the matched smoke contract
- [x] Implement the smallest MPS-safe runtime fix that preserves CPU/CUDA behavior
- [x] Add targeted regression coverage for the new MPS behavior where feasible
- [x] Re-run registered CPU-vs-MPS validation and document the usable MPS contract

## Review Notes (2026-03-19)

- The first bad values on Apple Silicon `mps` appeared in the train-mode shared transformer path, not during the AdamW step. The same initial batch remained finite in `eval()` mode.
- The first working fix was an explicit MPS-only safeguard in `scripts/focused_binding_probe.py`:
  - new runtime knob: `--mps-safe-mode {auto,off,manual_dropout,zero_dropout}`
  - historical `auto` behavior on `mps`: zero dropout to stop the NaNs
  - current `auto` behavior on `mps`: replace `nn.Dropout` with manual Bernoulli dropout while leaving attention dropout unchanged
  - CPU/CUDA behavior is unchanged unless `manual_dropout` is explicitly requested
- Added regression coverage in `tests/test_focused_probe.py` for both MPS auto behavior and explicit manual-dropout forcing.
- Post-fix validation experiments:
  - `experiments/2026-03-19_1201_codex_cpu-vs-mps-focused-pf07-smoke-mpssafe`
    - matched `1`-epoch CPU vs MPS smoke both completed
    - MPS test metric deltas vs CPU:
      - Spearman `-0.0033`
      - AUROC `-0.0079`
      - AUPRC `-0.0084`
  - `experiments/2026-03-19_1236_codex_cpu-vs-mps-focused-pf07-minitrain-mpssafe`
    - matched `3`-epoch CPU vs MPS mini-train both completed
    - MPS test metric deltas vs CPU:
      - Spearman `+0.0130`
      - AUROC `-0.0040`
      - AUPRC `-0.0012`
- The new MPS-safe runs no longer emitted `non_finite_train_loss`, and no backend fallback warnings were present in the launch logs.
- Practical contract:
  - Apple Silicon `mps` is now usable for local focused PF07 training if `--mps-safe-mode auto` is left on
  - `auto` now uses manual Bernoulli dropout on `mps`, not zero dropout
  - if you want the same dropout implementation on CPU and MPS, force `--mps-safe-mode manual_dropout` on both
  - local-resume helpers should keep `cpu` as the conservative default for larger unfinished sweeps until a broader long-run validation is done

# CPU vs MPS Focused PF07 Smoke Compare (2026-03-19)

## Spec

- Goal: run a matched tiny local smoke comparison between CPU and Apple Silicon MPS on the same focused PF07 training path to determine whether MPS is stable enough to use for local continuation work.
- Motivation:
  - the local resume path now exists, but MPS only had mixed evidence:
    - command path worked
    - one tiny MPS smoke reached real summary writing
    - that same tiny MPS smoke diverged with `non_finite_train_loss`
  - before recommending MPS for actual experiment continuation, we need a registered apples-to-apples comparison against CPU on the same tiny contract
- Fixed smoke contract:
  - main `Presto` focused affinity path
  - `dag_prep_readout_leaf`
  - same sequence-only input contract
  - local warm start from the checked-in `1`-epoch MHC pretrain checkpoint
  - same seed and split seed for both runs
  - tiny local subset only:
    - `max_records=200`
    - `epochs=1`
    - `batch_size=8`
  - compare:
    - `device=cpu`
    - `device=mps`
- Success criterion:
  - both runs complete under a registered experiment directory
  - compare divergence behavior, summary artifacts, and any available held-out metrics
  - answer clearly whether MPS is usable as-is, CPU-only for now, or needs further numeric stabilization work

## Execution

- [x] Write the detailed CPU-vs-MPS smoke plan under `experiments/agents/codex/plans/`
- [x] Create the registered local smoke-comparison experiment family
- [x] Run matched CPU and MPS smoke runs and collect local artifacts
- [x] Compare summaries and document the conclusion in the experiment README

## Review Notes (2026-03-19)

- Registered experiment family: `experiments/2026-03-19_1007_codex_cpu-vs-mps-focused-pf07-smoke`
- Fixed smoke contract:
  - main focused PF07 path
  - `dag_prep_readout_leaf`
  - strict sequence-only inputs
  - checked-in `1`-epoch MHC pretrain warm start
  - `max_records=200`, `epochs=1`, `batch_size=8`
  - matched `cpu` vs `mps`
- Outcome:
  - `cpu` completed and produced full summaries
  - `mps` diverged at epoch `1` with `non_finite_train_loss`
  - so Apple Silicon `mps` is not yet safe for real local continuation of this training path
- Follow-up:
  - keep local resume helpers defaulting to `cpu`
  - treat `mps` as experimental until the numeric instability is understood

# PF07 Local Resume + Apple Silicon Support (2026-03-19)

## Spec

- Goal: make the active PF07 all-class-I cleanup-validation rerun portable enough to continue on another machine without Modal, and add a first-class local Apple Silicon launch path for the same experiment contract.
- Motivation:
  - Modal credits are exhausted, so the active rerun cannot be completed remotely right now
  - the current experiment dir already has the canonical launcher/manifest/repro bundle, but it still assumes a Modal backend and a remote warm-start checkpoint path
  - the focused affinity trainer auto-selects only `cuda` vs `cpu`, which is not enough for local Apple Silicon (`mps`)
- Required deliverables:
  - explicit runtime device selection in the focused affinity trainer: `auto`, `cpu`, `cuda`, `mps`
  - safe non-CUDA runtime defaults for local execution where relevant
  - a local backend in the active experiment launcher that writes runs directly into `results/runs/<run_id>`
  - explicit use of the local 1-epoch MHC pretrain checkpoint already stored in the repo for local resume
  - experiment README / reproducibility notes explaining how another machine can resume the family locally
- Non-goals:
  - do not redesign the experiment contract
  - do not change the compared PF07 variants, seeds, probes, or epoch budgets
  - do not claim the rerun is closed; this pass is for portability and local execution readiness
- Success criterion:
  - another machine can run the same experiment family locally from the checked-in experiment dir without Modal
  - Apple Silicon can be targeted intentionally via `--device mps`
  - the launcher can still preserve the same experiment-local artifact layout and aggregation flow

## Execution

- [x] Write the detailed portability plan under `experiments/agents/codex/plans/`
- [x] Add explicit runtime device selection to `scripts/focused_binding_probe.py`
- [x] Add a local backend to the active experiment launcher with repo-local warm-start checkpoint resolution
- [x] Add experiment README / reproducibility instructions for local resume and Apple Silicon usage
- [x] Run targeted tests and dry-run the new local launcher path

## Review Notes (2026-03-19)

- `scripts/focused_binding_probe.py` now accepts `--device {auto,cpu,cuda,mps}` and records both requested/effective device in the run summary.
- Non-CUDA runs now automatically disable pinned-memory dataloader behavior while preserving the same training/eval artifact contract.
- `experiments/2026-03-18_1828_codex_pf07-all-classI-cleanup-validation-rerun/code/launch.py` now supports:
  - `--backend modal`
  - `--backend local`
  - `--device auto|cpu|cuda|mps`
  - repo-local warm-start checkpoint resolution for non-Modal resume
- Existing experiment directories are reused in place instead of being reinitialized, so local continuation does not clobber the experiment README or repro bundle.
- Added portable resume docs and helper script:
  - `experiments/2026-03-18_1828_codex_pf07-all-classI-cleanup-validation-rerun/reproduce/local_resume.sh`
- Verification:
  - `python -m py_compile scripts/focused_binding_probe.py experiments/2026-03-18_1828_codex_pf07-all-classI-cleanup-validation-rerun/code/launch.py tests/test_focused_probe.py`
  - `pytest tests/test_focused_probe.py -q`
  - local and modal launcher dry-runs both succeeded
- Local runtime check:
  - this machine reports `mps=True`
  - the pre-fix tiny MPS smoke diverged with `non_finite_train_loss`
  - the post-fix MPS-safe matched `1`-epoch and `3`-epoch validations both completed with metrics close to CPU
  - the checked-in local resume helper still defaults to `cpu` conservatively, but `mps` is now a real opt-in training path via `PRESTO_LOCAL_DEVICE=mps`

# PF07 All-Class-I Cleanup Validation Rerun (2026-03-18)

## Spec

- Goal: rerun the latest all-class-I PF07 sweep on the cleaned `mhcseqs`-owned exact-MHC input path and verify that results are the same or better under the unchanged modeling/data contract.
- Motivation:
  - the previous family [2026-03-17_1404_codex_pf07-all-classI-1ep-pretrain-epoch-sweep](/Users/iskander/code/presto/experiments/2026-03-17_1404_codex_pf07-all-classI-1ep-pretrain-epoch-sweep/README.md) was the most recent experiment affected by the MHC input cleanup
  - that family never fully closed; only the three `10`-epoch runs were fetched locally
  - a clean rerun on the post-cleanup code is the simplest apples-to-apples validation
- Fixed contract:
  - identical dataset contract to the 2026-03-17_1404 sweep
  - identical 1-epoch MHC pretrain warm start
  - identical 9-condition matrix:
    - `pf07_control_constant`
    - `pf07_dag_method_leaf_constant`
    - `pf07_dag_prep_readout_leaf_constant`
    - each at `10 / 25 / 50` epochs
  - identical seeds, probes, batch size, and `H100!` Modal request
- Success criterion:
  - complete and collect the full rerun family
  - compare against the prior partial family where overlapping conditions exist
  - confirm no post-cleanup regression on the exact-input path; if metrics move, explain why and update the canonical writeup

## Execution

- [ ] Write the detailed rerun plan under `experiments/agents/codex/plans/`
- [ ] Create the new timestamped experiment family with canonical `code/launch.py`
- [ ] Launch the full 9-condition rerun on `H100!`
- [ ] Fetch all run artifacts locally and aggregate results
- [ ] Compare rerun metrics to the prior 2026-03-17_1404 family
- [ ] Close the new experiment README and update `experiments/experiment_log.md`

# Remaining MHCSeqs Cleanup (2026-03-18)

## Spec

- Goal: finish the `mhcseqs` ownership cleanup in the shared current codepaths by removing the remaining script-level duplication for exact class-I groove resolution.
- Scope for this pass:
  - move shared exact class-I probe/eval lookup into `data/mhc_sequence_resolver.py`
  - stop shared scripts from importing private MHC lookup helpers from other scripts
  - thread `mhc_exact_inputs` into the main shared dataset-construction call sites that already materialize allele lookup tables
- Explicit boundary after this pass:
  - `mhcseqs` owns exact-allele sequence + `groove1` / `groove2`
  - Presto shared scripts consume those exports through one shared helper
  - local `prepare_mhc_input()` remains only as fallback for sequence-only / unresolved / synthetic cases
- Non-goals:
  - do not rewrite frozen experiment-local copies under `experiments/**`
  - do not redesign the class-II runtime contract
  - do not change model inputs, loss contracts, or experiment semantics
- Required code changes:
  - add a shared class-I groove-resolution helper to `data/mhc_sequence_resolver.py`
  - refactor shared probe/eval scripts to use that helper instead of ad hoc exact-allele parsing
  - update shared training scripts to pass `mhc_exact_inputs` into `PrestoDataset` where exact inputs are already available
  - invalidate any affected focused-dataset cache schema cleanly if needed
- Verification requirements:
  - targeted resolver tests for the new shared helper
  - targeted shared-script tests still passing
  - no remaining shared script imports of private MHC lookup helpers from other scripts

## Execution

- [x] Add shared exact class-I sequence/groove helper(s) in `data/mhc_sequence_resolver.py`
- [x] Refactor shared probe/eval scripts to use the data-layer helper instead of local duplicate logic
- [x] Pass `mhc_exact_inputs` into shared `PrestoDataset` construction sites where lookup tables are already resolved
- [x] Update focused-binding cache schema if the prepared-state payload changes
- [x] Run targeted verification and summarize what remains intentionally historical

## Review Notes (2026-03-18)

- Added shared data-layer helpers in `data/mhc_sequence_resolver.py`:
  - `find_matching_allele_sequence(...)`
  - `resolve_class_i_groove_halves(...)`
- Exact class-I probe/eval code now uses one shared `mhcseqs`-first path instead of duplicating:
  - `scripts/focused_binding_probe.py`
  - `scripts/groove_baseline_probe.py`
  - `scripts/assay_ablation_probe.py`
  - `scripts/distributional_ba/evaluate.py`
  - `scripts/probe_training.py`
- `inference/predictor.py` now also uses the shared class-I runtime helper for the exact-allele class-I branch; class-II DR default-pair logic remains explicit there.
- Shared training runners now pass pre-resolved `mhc_exact_inputs` into `PrestoDataset` where exact lookup tables are already available:
  - `scripts/focused_binding_probe.py`
  - `scripts/groove_baseline_probe.py`
  - `scripts/assay_ablation_probe.py`
  - `scripts/distributional_ba/train.py`
  - `scripts/probe_training.py`
  - `scripts/train_iedb.py`
- Focused-binding cache payloads now include `mhc_exact_inputs`, and the cache schema version was bumped to `3`.
- Shared script drift reduced:
  - `scripts/distributional_ba/evaluate.py` no longer imports a private `_find_allele_sequence` helper from another script
  - no remaining shared-script `_find_allele_sequence` references remain under `scripts/`
- Intentionally not changed in this pass:
  - frozen experiment-local code under `experiments/**`
  - the low-level local groove parser in `data/groove.py`, which remains the fallback path for raw-sequence / synthetic / unresolved runtime cases
  - the class-II runtime fallback logic beyond consuming exact `mhcseqs` grooves when already available
- Verification:
  - `python -m py_compile data/mhc_sequence_resolver.py scripts/focused_binding_probe.py scripts/groove_baseline_probe.py scripts/assay_ablation_probe.py scripts/distributional_ba/evaluate.py scripts/distributional_ba/train.py scripts/probe_training.py scripts/train_iedb.py inference/predictor.py tests/test_mhc_sequence_resolver.py`
  - `pytest tests/test_mhc_sequence_resolver.py -q`
  - `pytest tests/test_groove_baseline.py -q`
  - `pytest tests/test_assay_ablation.py -q`
  - `pytest tests/test_focused_probe.py -q`
  - `pytest tests/test_predictor.py -q`
  - `pytest tests/test_distributional_ba.py -q`
  - `pytest tests/test_train_iedb.py -q`

# MHCSeqs Groove Ownership Cleanup (2026-03-18)

## Spec

- Goal: remove duplicated exact-allele groove parsing from Presto and make `mhcseqs` the canonical source of truth for exact MHC sequence + groove inputs.
- Canonical ownership after this refactor:
  - `mhcgnomes` / upstream resolver layer:
    - parse and normalize allele names / ambiguity
  - `mhcseqs`:
    - canonical exact-allele sequence inventory
    - canonical exact-allele `groove1` / `groove2` exports
  - Presto:
    - consume exact allele groove halves from `mhcseqs`
    - keep only runtime-policy handling for cases `mhcseqs` does not own directly:
      - explicit raw sequence rows
      - explicit paired class-II chains
      - synthetic missing-chain rows
      - default DRA pairing for DR beta-only class-II rows
      - unresolved / non-catalog fallback behavior
- Required code changes:
  - extend the MHC resolver boundary so exact allele lookup can return groove-aware records, not just full sequences
  - update `PrestoDataset` exact-allele path to use precomputed `groove1` / `groove2` from `mhcseqs`
  - keep local `prepare_mhc_input()` only for:
    - direct sequence inputs
    - explicit chain-pair assembly / fallback
    - non-catalog runtime cases
  - avoid changing the canonical model input contract:
    - inputs remain `nflank`, `peptide`, `cflank`, `mhc_a`, `mhc_b`
- Verification requirements:
  - tests proving exact allele rows prefer `mhcseqs` groove exports over local reparsing
  - tests proving fallback to old index / local parsing still works when groove exports are unavailable
  - tests for representative class-I and class-II exact-allele cases
- Non-goals for this pass:
  - no MIL training change
  - no experiment contract change
  - no broad predictor / inference API redesign beyond consuming the cleaned resolver boundary

## Execution

- [x] Add a groove-aware exact-allele record type / resolver API in `data/mhc_sequence_resolver.py`
- [x] Preserve the existing sequence-only compatibility API for callers that still need full sequences
- [x] Refactor `PrestoDataset` exact-allele loading to use `mhcseqs` `groove1` / `groove2` directly
- [x] Keep direct-sequence / explicit chain-pair / synthetic fallback paths on local `prepare_mhc_input()`
- [x] Update targeted resolver / loader tests
- [x] Run targeted verification and summarize the new ownership boundary

## Review Notes (2026-03-18)

- Added `ExactMHCInput` plus groove-aware resolver helpers in `data/mhc_sequence_resolver.py`:
  - `resolve_exact_mhc_inputs(...)`
  - `lookup_exact_mhc_input(...)`
  - existing `resolve_exact_mhc_sequences(...)` now remains as a compatibility wrapper over the richer exact-input path
- `mhcseqs` is now the preferred source of:
  - full exact-allele sequence
  - `groove1`
  - `groove2`
  - groove/status metadata
- `PrestoDataset` now consumes precomputed exact-allele groove halves when available:
  - class I exact allele rows use `mhcseqs` `groove1/groove2` directly
  - class II DR beta-only rows use default DRA pairing with `mhcseqs` alpha/beta groove halves when available
  - direct raw sequences, explicit paired chains, synthetic missing-chain rows, and unresolved/fallback cases still use local `prepare_mhc_input()`
- Prediction and probe code now follow the same exact-allele ownership boundary:
  - `inference/predictor.py`
  - `scripts/focused_binding_probe.py`
  - `scripts/distributional_ba/evaluate.py`
  - `scripts/probe_training.py`
- Added targeted tests proving:
  - exact `mhcseqs` groove records are preferred over reparsing
  - class-I exact allele rows can succeed from `mhcseqs` grooves even when the fallback full-sequence path would fail
  - class-II DR default alpha/beta pairing can also consume exact `mhcseqs` groove halves directly
- Graceful fallback behavior is preserved:
  - if `mhcseqs` is unavailable, incomplete, or does not expose the built CSV helpers in the current environment, the loader/predictor falls back to the previous local behavior instead of failing globally
- Verification:
  - `python -m py_compile data/mhc_sequence_resolver.py data/loaders.py scripts/focused_binding_probe.py inference/predictor.py scripts/distributional_ba/evaluate.py scripts/probe_training.py scripts/train_iedb.py tests/test_mhc_sequence_resolver.py tests/test_loaders.py`
  - `pytest tests/test_mhc_sequence_resolver.py -q`
  - `pytest tests/test_loaders.py -q`
  - `pytest tests/test_focused_probe.py -q`
  - `pytest tests/test_predictor.py -q`

# PF07 Output-Tying Weight Sweep (2026-03-16)

## Spec

- Goal: run a focused weight sweep for weak output-side consistency regularization on the PF07 main Presto binding path.
- Fixed base contract:
  - use the PF07 control training setting as the base condition
  - keep the corrected sequence-only affinity path
  - keep the same 2-allele broad numeric contract and four-probe panel
  - do not mix optimizer changes into this sweep
- Regularizers to add:
  - KD family tie:
    - weakly tie `KD_nM`, `KD_proxy_ic50_nM`, and `KD_proxy_ec50_nM`
  - cross-family proxy tie:
    - more weakly tie `IC50_nM <-> KD_proxy_ic50_nM`
    - more weakly tie `EC50_nM <-> KD_proxy_ec50_nM`
- Implementation constraints:
  - output-side only
  - log10-space smooth-L1 / Huber-style penalties
  - weights default to `0`
  - agreement weights must stay materially below the supervised assay loss scale
- Proposed initial grid:
  - KD family weight: `0.0`, `0.0025`, `0.01`, `0.04`
  - cross-family proxy weight: `0.0`, `0.001`, `0.004`
  - total runs: `12`
- Required outcome:
  - new experiment family with all `12` runs
  - held-out metric comparison vs the no-regularization PF07 control
  - probe-head comparison to see whether supported peptides become more stable without collapsing biologically meaningful differences

## Execution

- [x] Add KD-family and cross-family proxy consistency losses to the focused affinity loss path
- [x] Add CLI/config plumbing and summary logging for the two new weights
- [x] Add targeted tests proving the new losses are no-op at zero weight and active at positive weight
- [x] Write the detailed experiment plan under `experiments/agents/codex/plans/`
- [x] Create a dedicated experiment-local launcher for the 12-run weight grid
- [x] Dry-run the launcher and run targeted tests
- [x] Launch the sweep on `H100!`
- [x] Collect artifacts and compare against the PF07 control

## Review Notes (2026-03-16)

- Added output-side consistency regularizers to `scripts/focused_binding_probe.py`:
  - KD-family tie among `KD_nM`, `KD_proxy_ic50_nM`, and `KD_proxy_ec50_nM`
  - weaker proxy-cross tie for `IC50_nM <-> KD_proxy_ic50_nM` and `EC50_nM <-> KD_proxy_ec50_nM`
- Both regularizers operate in `log10(nM)` space with smooth-L1 penalties and are off by default.
- Added CLI/config plumbing and summary metrics for:
  - `binding_kd_family_consistency_weight`
  - `binding_proxy_cross_consistency_weight`
  - `binding_output_consistency_beta`
- Added regression coverage proving the losses are no-op at zero weight and active at positive weight.
- Wrote the detailed sweep plan in `experiments/agents/codex/plans/2026-03-16_pf07-output-tying-weight-sweep.md`.
- Created and launched the 12-run experiment family under `experiments/2026-03-16_1621_codex_pf07-output-tying-weight-sweep`.
- Fixed contract for the sweep:
  - main `Presto` path
  - PF07 control architecture/training setting
  - sequence-only inputs
  - same 2-allele broad numeric affinity contract as the recent PF07 runs
  - `50` epochs, `seed=43`, `split_seed=42`, requested GPU `H100!`
- Weight grid:
  - KD-family: `0.0`, `0.0025`, `0.01`, `0.04`
  - proxy-cross: `0.0`, `0.001`, `0.004`
  - total runs: `12`
- Verification before launch:
  - `python -m py_compile experiments/2026-03-16_1621_codex_pf07-output-tying-weight-sweep/code/launch.py`
  - `pytest tests/test_focused_probe.py -q`
  - `pytest tests/test_presto.py -q`
  - `python experiments/2026-03-16_1621_codex_pf07-output-tying-weight-sweep/code/launch.py --dry-run`
- Closure notes:
  - the first detached-launch pass hit a Modal image-build race for `11 / 12` runs; these failed before training started and were relaunched without changing the experimental contract
  - all `12 / 12` runs are now collected under `experiments/2026-03-16_1621_codex_pf07-output-tying-weight-sweep/results/runs/`
  - the no-regularization control won:
    - `kd=0.0`, `cross=0.0`
    - test Spearman `0.8196399`, AUROC `0.9288369`, AUPRC `0.8851608`, RMSE log10 `0.9208454`
  - the best regularized condition was `kd=0.01`, `cross=0.001`, but it did not beat the control:
    - test Spearman `0.8192348`, AUROC `0.9287891`, AUPRC `0.8849943`, RMSE log10 `0.9318614`
  - stronger tying clearly hurt, especially `cross=0.004` and the `kd=0.04` settings
  - conclusion: weak output-tying did not improve this corrected sequence-only PF07 contract

# Outputs-Only Assay Invariant (2026-03-16)

## Spec

- Goal: make it explicit and enforceable that canonical Presto never consumes assay-selector metadata as model input for any assay family.
- Canonical input contract for assay modeling:
  - required sequence inputs: `nflank`, `peptide`, `cflank`, `mhc_a`, `mhc_b`
  - optional override inputs: MHC class/species priors derived from the MHC sequences, only if surfaced as constrained metadata overrides rather than assay-selector features
  - forbidden inputs: assay type, assay method, assay prep, assay geometry, assay readout, or any other assay-selection/context tensor used to condition affinity predictions
- Canonical output contract:
  - Presto should predict all assay outputs in parallel from shared latent representations
  - assay-specific heads are allowed and expected
  - assay identity may select the supervised output target during loss computation or parameterize output-side head structure, but must never be provided as a predictive input feature
- Required repo-wide changes:
  - default and validate the main Presto codepath to sequence-only assay inputs
  - remove or reject assay-selector input modes from public entrypoints
  - update README/docs/docstrings/help text to state the invariant in one place and reference it elsewhere
  - add tests that fail if assay-selector inputs start affecting canonical predictions again
  - leave historical experiment records intact, but label older assay-conditioned paths as historical and non-canonical
  - mark the current T-cell assay-context path as legacy relative to the outputs-only assay policy, with a future refactor note rather than silently treating it as canonical
  - state explicitly that the same rule applies to affinity, T-cell assays, elution/MS, and future assay families
- Design note to capture:
  - if MHC species/class overrides remain useful, prefer treating them as optional priors or auxiliary supervision on MHC-derived latents instead of arbitrary user-provided categorical side inputs
  - if assay structure is needed, represent it on the output side via learned task/assay descriptors and latent dependencies, not per-example assay-selector inputs

## Execution

- [x] Write the canonical invariant into root docs and architecture docs
- [x] Enforce sequence-only affinity input validation in the main Presto model/API
- [x] Restrict public training/benchmark entrypoints so non-seq assay input modes are not exposed as active options
- [x] Update docstrings/help text/TODO notes to describe assay labels as outputs-only supervision
- [x] Add regression tests proving assay selector inputs cannot influence affinity predictions
- [x] Run targeted tests and summarize the permanent policy
- [x] Generalize the written contract from affinity-only wording to all assay families
- [x] Mark remaining T-cell/context-conditioned implementations as policy violations pending refactor

## Review Notes (2026-03-16)

- Added `docs/assay_modeling_contract.md` as the normative statement of the sequence-only assay policy and linked it from the top-level docs.
- Broadened that contract from affinity-only wording to a repo-wide assay policy covering affinity, T-cell assays, and elution/MS-style outputs.
- Removed the public `affinity_assay_mode` knob from the main `Presto` constructor and from the focused affinity runner CLI.
- Main Presto affinity prediction now accepts only the sequence-side inputs and optional MHC class/species overrides already derived from the MHC sequences.
- Binding assay metadata remains in `PrestoBatch` only as supervision bookkeeping for loss/metric routing; it is explicitly documented as non-input metadata.
- Updated the active benchmark launchers so they no longer advertise `--affinity-assay-mode`.
- Marked the separate distributional / assay-ablation harnesses and the context-conditioned T-cell head as non-canonical or legacy relative to this rule.
- Remaining code follow-up:
  - `TCellAssayHead` and `tcell_context` still need a real architectural refactor to comply with the same outputs-only assay rule.
  - If elution/MS platform metadata is ever introduced, it must be modeled as output-side structure rather than per-example selector input.
- Verification:
  - `python -m py_compile models/presto.py models/presto_modules.py models/heads.py scripts/focused_binding_probe.py data/collate.py`
  - `pytest tests/test_presto.py -q`
  - `pytest tests/test_focused_probe.py -q`

# PF07 Assay-Structured DAG Sweep (2026-03-16)

## Spec

- Goal: test whether an output-side assay-structured DAG can improve the honest seq-only PF07 affinity path on the same 2-allele broad-numeric contract.
- Fixed base contract:
  - keep canonical sequence-only inputs: `nflank`, `peptide`, `cflank`, `mhc_a`, `mhc_b`
  - keep the same dataset slice used by the honest PF07 baseline:
    - `data/merged_deduped.tsv`
    - alleles `HLA-A*02:01`, `HLA-A*24:02`
    - `measurement_profile=numeric_no_qualitative`
    - `qualifier_filter=all`
    - split seed `42`, train seed `43`
  - keep the same optimizer/training contract initially:
    - `50` epochs
    - batch size `256`
    - `AdamW`, `lr=1e-3`, weight decay `0.01`
    - requested GPU `H100!`
- Architectural question:
  - current PF07 is a shared `KD` base plus flat residual heads for `IC50`, `EC50`, `KD_proxy_ic50`, and `KD_proxy_ec50`
  - test whether a more explicit output-side DAG works better:
    - family anchors between `KD` and the assay leaves
    - optionally method/condition-structured leaves selected on the output side only
- Variant grid:
  - baseline PF07 control:
    - `shared_base_factorized_context_plus_segment_residual`
  - DAG variant A:
    - family-anchor DAG
    - `KD -> IC50_family -> {IC50, KD_proxy_ic50}`
    - `KD -> EC50_family -> {EC50, KD_proxy_ec50}`
  - DAG variant B:
    - family-anchor DAG with output-side method leaves
    - `IC50` and `EC50` get method-specific leaves chosen for eval/supervision by assay labels only
  - DAG variant C:
    - factorized output-side prep/readout DAG
    - family anchors plus prep/readout-specific leaf deltas, still without assay-selector inputs
- Constraints:
  - do not feed assay metadata into the trunk or predictive input path
  - if assay labels are used, use them only to choose which output leaf is supervised/evaluated
  - preserve the ability to emit all affinity outputs in parallel
- Required outcome:
  - new experiment family with baseline plus the DAG variants
  - held-out val/test metrics on the same contract
  - explicit comparison against the honest PF07 untied control
  - if the DAG variants lose, document why and do not promote them

## Execution

- [x] Write the detailed DAG experiment plan under `experiments/agents/codex/plans/`
- [x] Implement the new output-side DAG head variants in the main Presto affinity path
- [x] Add matched output routing for method/condition-specific leaves in the focused affinity runner
- [x] Add targeted tests for DAG output construction and matched-eval routing
- [x] Create an experiment-local launcher for the baseline + DAG variant sweep
- [x] Dry-run the launcher and run targeted tests
- [x] Launch the sweep on `H100!`
- [x] Collect artifacts, summarize results, and update experiment docs/logs

## Review

- Outcome:
  - all `4 / 4` DAG-sweep runs finished and were collected under `experiments/2026-03-16_2355_codex_pf07-assay-structured-dag-sweep/results/runs/`
  - both leaf-structured variants beat the flat honest PF07 control
  - the winning condition was `dag_prep_readout_leaf`
- Final held-out test metrics:
  - control: Spearman `0.8130993`, AUROC `0.9242548`, AUPRC `0.8781925`, RMSE log10 `0.9376745`
  - `dag_family`: Spearman `0.8207888`, AUROC `0.9263466`, AUPRC `0.8738952`, RMSE log10 `0.9088196`
  - `dag_method_leaf`: Spearman `0.8359941`, AUROC `0.9357420`, AUPRC `0.8852642`, RMSE log10 `0.8722534`
  - `dag_prep_readout_leaf`: Spearman `0.8381589`, AUROC `0.9358775`, AUPRC `0.8780973`, RMSE log10 `0.8703900`
- Interpretation:
  - output-side assay structure helps under the strict no-assay-input contract
  - the gain is mostly from structured leaves, not from the coarse family-anchor DAG alone
  - `dag_method_leaf` had the best final validation loss and AUPRC, but `dag_prep_readout_leaf` won on the primary ranking/regression metrics
- Baseline impact:
  - the new winner improves on the previous honest PF07 baseline from the output-tying sweep by `+0.01852` test Spearman and `-0.05046` RMSE log10
  - promoted `dag_prep_readout_leaf` in `experiments/model_to_beat.md`

# PF07 DAG Epoch-Curve Rerun (2026-03-17)

## Spec

- Goal: rerun the leading honest PF07 DAG conditions with richer per-epoch metric logging and locally reproducible plots.
- Required new artifacts:
  - per-epoch validation metric tables for at least:
    - Spearman
    - AUROC
    - AUPRC
    - RMSE log10
    - loss
  - per-epoch probe-affinity tables and plots for all affinity outputs:
    - `KD_nM`
    - `IC50_nM`
    - `EC50_nM`
    - `KD_proxy_ic50_nM`
    - `KD_proxy_ec50_nM`
    - `binding_affinity_probe_kd`
  - experiment-level combined epoch-curve plots comparing conditions
  - local CSV/JSON data sufficient to recreate every plot without refetching Modal artifacts
- Fixed data/input contract:
  - `data/merged_deduped.tsv`
  - alleles `HLA-A*02:01`, `HLA-A*24:02`
  - `measurement_profile=numeric_no_qualitative`
  - `qualifier_filter=all`
  - peptide-group split seed `42`
  - train seed `43`
  - inputs only: `nflank`, `peptide`, `cflank`, `mhc_a`, `mhc_b`
  - assay-selector inputs remain forbidden
- Base training contract:
  - main `Presto` path
  - `50` epochs
  - batch size `256`
  - `AdamW`
  - weight decay `0.01`
  - requested GPU `H100!`
- Rerun grid:
  - `pf07_control_constant`
  - `pf07_dag_family_constant`
  - `pf07_dag_method_leaf_constant`
  - `pf07_dag_prep_readout_leaf_constant`
  - `pf07_dag_method_leaf_warmup_cosine`
  - `pf07_dag_prep_readout_leaf_warmup_cosine`
- Reason for the two extra conditions:
  - rerun the four directly comparable conditions from the winning DAG sweep
  - add only schedule variants for the two leaf models, since those are the only conditions with a realistic chance of changing the curve shape materially
- Closure requirements:
  - experiment README explains the rerun grid and why it was chosen
  - `results/` contains combined epoch metric CSV/JSON plus plots
  - per-run raw artifacts stay under `results/runs/`
  - canonical log updated after collection

## Execution

- [x] Write the detailed Codex plan file for the rerun family
- [x] Add optional per-epoch validation metric evaluation to `focused_binding_probe.py`
- [x] Write local per-run epoch metric CSV/JSON and multi-head probe trajectory plots
- [x] Add experiment-level aggregation/plotting for metric curves across conditions
- [x] Add regression tests for the new epoch-metric and plot artifacts
- [x] Create the experiment-local launcher and reproducibility bundle
- [x] Launch the rerun grid on `H100!`
- [x] Collect artifacts, regenerate plots locally, and close the experiment docs/logs

## Review

- The rerun closed cleanly with `6 / 6` runs collected under `experiments/2026-03-17_1205_codex_pf07-dag-epoch-curve-rerun/results/runs/`.
- The best condition remained `pf07_dag_prep_readout_leaf_constant` with test Spearman `0.8379`, AUROC `0.9367`, AUPRC `0.8907`, and RMSE log10 `0.8778`.
- New local combined artifacts now include per-epoch validation metric curves and aggregated all-head probe tables:
  - `results/epoch_metrics_by_condition.csv`
  - `results/probe_affinity_by_condition_long.csv`
  - `results/final_probe_predictions.csv`
- The scientific conclusion did not change: the prep/readout-leaf DAG remains the best honest no-assay-input PF07 variant on the 2-allele broad-numeric affinity contract.

# EXP-21 Seed + Epoch Confirmation Sweep (2026-03-15)

## Spec

- Goal: confirm whether the new EXP-20 groove winner is actually robust enough to replace the historical EXP-16 winner as the canonical shared-code baseline, while also checking whether a longer schedule changes the ranking.
- Fixed contract:
  - source: `data/merged_deduped.tsv`
  - alleles: `HLA-A*02:01`, `HLA-A*24:02`
  - measurement profile: `numeric_no_qualitative`
  - assay families: `IC50`, direct `KD`, `KD (~IC50)`, `KD (~EC50)`, `EC50`
  - qualifier filter: `all`
  - split: `peptide_group_80_10_10_seed42`
  - batch size: `256`
  - optimizer: `AdamW`
  - lr: `1e-3`
  - weight decay: `0.01`
  - warm start: none
  - Modal GPU: `H100!`
- Conditions to compare:
  - `groove`, `cond_id=1`, `cc0` (`c01_mhcflurry_additive_max50k_d32`) — current best single run
  - `groove`, `cond_id=2`, `cc0` (`c02_mhcflurry_additive_max100k_d32`) — nearest groove alternative
  - `historical_ablation`, `cond_id=2`, `cc0` (`c02_mhcflurry_additive_max100k_d32`) — exact EXP-16 positive control
- New sweep axes:
  - seed: `42`, `43`, `44`, `45`
  - epochs: `50`, `100`, `200`
  - no reuse of prior runs; every point must be rerun under a fresh run id
- Required outcome:
  - a new experiment family with `36` fresh runs
  - locally collected raw artifacts, summary tables, and plots
  - a decision about whether the groove `c01` winner holds up across seeds / schedules strongly enough to remain the canonical baseline

## Execution

- [x] Write the detailed experiment plan under `experiments/agents/codex/plans/`
- [x] Add a dedicated launcher for the 36-run seed/epoch confirmation sweep
- [x] Create the new experiment directory and reproducibility bundle
- [x] Launch all 36 fresh Modal runs on `H100!`
- [x] Harvest all raw outputs locally and regenerate summaries/plots
- [x] Update the experiment README and `experiments/experiment_log.md`
- [x] Report the confirmed baseline and any schedule/seed caveats

## Review Notes (2026-03-15)

- The initial detached-launch bookkeeping path was invalid:
  - it treated early Modal app ids as a safe success signal
  - most of those runs never actually reached the checkpoint volume
- Fixed the launcher in `scripts/benchmark_distributional_ba_v6_seed_epoch_confirmation.py` to use background `modal run --detach` processes that remain alive locally while the remote jobs fully establish.
- Added `scripts/fetch_experiment_modal_runs.py` so manifest-backed experiments can be harvested into `results/runs/` directly from Modal.
- Closed the full `36 / 36` sweep under `experiments/2026-03-15_1226_codex_exp21-seed-epoch-confirmation`.
- Final decision:
  - promote `groove c02` at `50` epochs as the new seed-robust shared-code baseline on this 2-allele broad-numeric contract
  - mean test Spearman at `50` epochs: `0.847549`
  - best single run: `dist-ba-v6-confirm-groove_c02-c02-cc0-e050-s43`, test Spearman `0.854139`
- Seed/schedule conclusion:
  - `50 > 100 > 200` on mean test Spearman across the full sweep
  - the EXP-20 `groove c01` winner remains strong but no longer wins the expanded robustness check
  - the historical-ablation positive control still reproduces correctly and stays useful as a regression anchor

# EXP-16 Main-Path Baseline Rebuild (2026-03-15)

## Spec

- Goal: rebuild EXP-16 as a trustworthy shared-code baseline by restoring the historical winning implementation as an explicit main-path option, fixing the documented/executable contract drift, and rerunning the v6 factorial with both the historical implementation and a modern shared-path candidate.
- Problems to fix first:
  - EXP-16 markdown summaries currently describe a 7-allele exact-IC50 warm-start contract, but the raw winning artifact shows a 2-allele no-warm-start shared-path run.
  - the shared main path drifted on commit `62e3e53`, replacing the historical `AblationEncoder` backbone with `GrooveTransformerModel.encode()`.
  - the shared path is runnable today, but it is no longer the same model family as the historical winner.
- Required outcome:
  - shared code supports both:
    - historical EXP-16 backbone (`AblationEncoder`) as a first-class backend
    - current groove-backed shared path as a second backend
  - the historical backend is frozen by tests and a smoke run
  - a new experiment family reruns the full v6 matrix with an implementation axis:
    - historical ablation backend as positive control
    - groove backend as candidate baseline
  - the experiment directory and canonical log must report the actual executable contract and the new best condition

## Execution

- [x] Write the detailed experiment plan under `experiments/agents/codex/plans/`
- [x] Restore the historical EXP-16 ablation encoder as an explicit shared-code backend
- [x] Add shared-code tests that freeze the historical positive-control contract
- [x] Add a launcher / Modal path for v6 implementation comparison runs
- [x] Run local smoke checks for both historical-ablation and groove backends
- [x] Launch the comparison sweep on Modal and collect artifacts locally
- [x] Update experiment README(s) and `experiments/experiment_log.md` with the corrected EXP-16 contract and new baseline result

## Review Notes (2026-03-15)

- Restored the historical EXP-16 backbone as `encoder_backbone=historical_ablation` in the shared path while keeping the current shared implementation as `encoder_backbone=groove`.
- Added shared regression coverage that freezes the historical positive-control contract:
  - `v6 cond_id=2 historical_ablation` builds with `n_params=27186`
  - `v6 cond_id=2 groove` still builds and runs a forward pass
- Verified the historical positive control exactly reproduces the original raw EXP-16 winner artifact:
  - config parity: same `cond_id`, alleles, split sizes, epochs, lr, and `n_params`
  - metric parity: identical held-out test Spearman `0.8435156345`, AUROC `0.9412032366`, RMSE_log10 `0.8303825259`, and related metrics
- Completed the full 64-condition backbone comparison sweep in `experiments/2026-03-15_1011_codex_exp16-mainpath-baseline-rebuild`.
- One run (`dist-ba-v6-mainpath-groove-c08-cc0`) failed once due Modal GPU unavailability (`CUDA-capable device(s) is/are busy or unavailable`) and was relaunched successfully; final local artifact count is `64 / 64`.
- New best shared-code baseline:
  - `dist-ba-v6-mainpath-groove-c01-cc0`
  - `groove` backend, `cond_id=1`, `mhcflurry`, `d=32`, `max_nM=50k`, no content conditioning
  - test Spearman `0.8463010192`, AUROC `0.9491695762`, AUPRC `0.9174090624`
- Family-level result is effectively a tie:
  - groove mean test Spearman `0.822106`
  - historical ablation mean test Spearman `0.821951`

# EXP-16 Shared-Path Repro Check (2026-03-15)

## Spec

- Goal: verify whether the EXP-16 winner can still be executed through the shared main Presto codepath rather than relying on the historical experiment-local context, and determine whether that path still works today.
- Questions to answer:
  - does the shared trainer still expose the EXP-16 condition matrix and winner configuration?
  - does the shared Modal wrapper still route EXP-16 through the shared trainer?
  - can the EXP-16 winning condition complete a real shared-code smoke/dry run without crashing?
- Verification standard:
  - identify the exact shared config and entrypoint used for EXP-16
  - compare the EXP-16 winner contract against the current shared code
  - run the current shared code on the EXP-16 winning condition using the lightest meaningful real execution path
  - report any drift between “can launch” and “matches the exact historical training contract”

## Execution

- [x] Confirm the EXP-16 winner config exists in the shared `scripts/distributional_ba` code
- [x] Confirm the shared Modal entrypoint still invokes the shared trainer for v6
- [x] Run a local shared-code smoke or dry-run for the EXP-16 winning condition
- [x] Summarize whether the shared path still works and any contract drift vs the original EXP-16 run

## Review Notes (2026-03-15)

- The shared code still exposes the EXP-16 winning architecture directly:
  - `scripts/distributional_ba/config_v6.py` cond `2` is `c02_mhcflurry_additive_max100k_d32`
  - the shared Modal wrapper `scripts/train_modal.py::distributional_ba_v6_run` still calls `python -m presto.scripts.distributional_ba.train --config-version v6 --cond-id <id>`
- A real local shared-code dry-run succeeded for the winner path:
  - command: `python -m presto.scripts.distributional_ba.train --config-version v6 --cond-id 2 --data-dir data --out-dir /tmp/exp16_shared_v6_c02_dryrun_exact --epochs 50 --batch-size 256 --lr 1e-3 --weight-decay 0.01 --seed 42 --dry-run`
  - result: dry-run completed with `event="dry_run"` and no crash
- The raw EXP-16 winner artifact shows the executable contract was not the same as the current README/log description:
  - winning run summary: `experiments/2026-03-13_1600_claude_v6-factorial-32/data/distributional_ba_v6_c02_cc0_20260313T202238Z/summary.json`
  - actual config in that artifact:
    - `probe_alleles = ["HLA-A*02:01", "HLA-A*24:02"]`
    - `train_rows = 15530`, `val_rows = 1919`, `test_rows = 1915`
    - `init_checkpoint = null`
    - `lr = 1e-3`
    - `n_params = 27186`
    - `content_conditioned = false`
- Current shared code still runs that path, but it is not architecture-frozen relative to the historical artifact:
  - current dry-run reports `n_params = 54803`
  - so the shared path is operational, but not guaranteed to be parameter-identical to the March 13, 2026 winner
- So the answer is:
  - yes, the best EXP-16 condition can still be run through the main shared Presto codepath
  - yes, that shared path still works today
  - but the actual executable winner contract was a 2-allele, no-warm-start shared-path run, not the 7-allele warm-start exact-IC50 contract currently described in the markdown summaries
  - and the current shared implementation has drifted enough that it should be treated as “same path, still runnable” rather than “exactly the same model binary”

# Experiment Closure Sweep + Best-Architecture Decision (2026-03-14)

## Spec

- Goal: close all recent experiment families that still appear uncollected or insufficiently summarized, then identify the current best architecture from the now-complete local record.
- Priority experiment families:
  - `experiments/2026-03-14_1047_codex_mhcflurry-logmse-warmstart-20ep`
  - `experiments/2026-03-13_1500_claude_content-conditioned-assay`
  - `experiments/2026-03-13_1131_claude_distributional-ba-heads-v2`
  - any other recent stub/launch-only family that actually has finished Modal artifacts still available for collection
- Closure standard:
  - pull all available raw outputs from Modal into the experiment directory
  - preserve `summary.json`, `metrics.jsonl`, `probes.jsonl`, `step_log.jsonl`, and held-out prediction dumps when they exist
  - generate local summary tables / plots from local artifacts
  - update experiment `README.md`
  - update `experiments/experiment_log.md`
- Best-architecture decision should be based on the strongest completed apples-to-apples held-out benchmark available after closure, with any caveats about backbone family or data contract stated explicitly.

## Execution

- [x] Inspect recent launch-only experiment families for run ids, app ids, and expected artifact prefixes
- [x] Query Modal artifacts / logs to determine which families actually have collectable outputs
- [x] Pull missing raw artifacts into each qualifying experiment directory
- [x] Generate or backfill summary tables / plots from local artifacts
- [x] Update each completed experiment README and `experiments/experiment_log.md`
- [x] Summarize the current best architecture with evidence and caveats

## Review Notes (2026-03-14)

- Closed and locally harvested the remaining collectable experiment families:
  - `experiments/2026-03-14_1047_codex_mhcflurry-logmse-warmstart-20ep`
  - `experiments/2026-03-13_1500_claude_content-conditioned-assay`
  - `experiments/2026-03-13_1131_claude_distributional-ba-heads-v2`
  - `experiments/2026-03-14_1800_claude_v6-winner-extended-training`
- Pulled raw Modal outputs into each experiment's `results/runs/` tree and regenerated local `condition_summary.csv/json`, plots, probe dumps, and `summary_bundle.json` artifacts.
- Added `scripts/aggregate_summary_runs.py` to backfill summary tables/plots for experiment families that had raw run outputs but no local closure artifacts.
- Updated the corresponding experiment `README.md` files plus `experiments/experiment_log.md` so the canonical registry now records the recovered results.
- Current best exact-IC50 architecture is still the EXP-16 winner:
  - `AblationEncoder d=32` + `mhcflurry` additive + `max_nM=100k` + no content-conditioning
  - held-out test Spearman `0.8435`
- Current best broad numeric/censored fixed-backbone architecture is now the EXP-19 winner:
  - `FixedBackbone(embed=128,layers=2,heads=4,ff=128)` + `mhcflurry` additive + `max_nM=200k` + cold start + `20` epochs
  - held-out test Spearman `0.6865`

# Agent Coordination Spec (2026-03-16)

## Spec

- Goal: write a shared operating policy for Codex and Claude that keeps one canonical experiment history while making planning, handoff, and future stable-baseline tracking easier.
- Decisions to encode:
  - keep one canonical completed-experiment log
  - keep per-agent idea/todo/plan areas separate
  - add a separate stable-model summary document instead of turning experiment READMEs into a rolling leaderboard
  - define lightweight handoff and conflict-avoidance rules for multi-agent work
- Required output:
  - one shared markdown policy under `experiments/`
  - references from existing experiment workflow docs so later agents see it

## Execution

- [x] Add the shared agent-coordination policy document under `experiments/`
- [x] Link that policy from `experiments/README.md` and `experiments/EXPERIMENT_WORKFLOW.md`
- [x] Verify the new policy is internally consistent with the existing experiment registry rules

## Review Notes (2026-03-16)

- Added [experiments/AGENT_COORDINATION.md](./experiments/AGENT_COORDINATION.md) as the shared operating spec for Codex/Claude collaboration.
- The policy keeps one canonical completed-experiment history in `experiments/experiment_log.md` while isolating agent-specific brainstorming and planning under `experiments/agents/<agent>/`.
- It also formalizes the separation between experiment READMEs and a future `experiments/model_to_beat.md` stable-baseline summary so per-experiment docs do not turn into a rolling leaderboard.

# Agent Coordination Follow-Up (2026-03-16)

## Spec

- Goal: incorporate the remaining practical improvements to the shared Codex/Claude coordination policy so both agents can use it immediately without ad hoc conventions.
- Scope:
  - create `experiments/model_to_beat.md` as a stable-baseline skeleton
  - document how to handle concurrent edits to `experiments/experiment_log.md`
  - make the commit-hash requirement explicit in the cross-agent reproducibility contract
  - note that retrospective artifact collection belongs to closure work, not a new experimental contract
- Required outcome:
  - shared docs point to a real stable-baseline file rather than a hypothetical one
  - the coordination spec covers the main operational edge cases Claude identified

## Execution

- [x] Add `experiments/model_to_beat.md` with a documented template and usage rules
- [x] Update `experiments/AGENT_COORDINATION.md` with `experiment_log.md` merge-conflict guidance
- [x] Make the git-commit requirement explicit in the cross-agent reproducibility section
- [x] Clarify that retrospective artifact harvesting/summary backfill is closure work when it does not change the experimental contract

## Review Notes (2026-03-16)

- Added [experiments/model_to_beat.md](./experiments/model_to_beat.md) as the stable-baseline skeleton so future updates do not invent format ad hoc.
- Tightened [experiments/AGENT_COORDINATION.md](./experiments/AGENT_COORDINATION.md) with explicit guidance for concurrent `experiment_log.md` edits, commit-hash expectations in `reproduce/launch.json`, and closure-work treatment for retrospective artifact collection.
- Linked the new stable-baseline file from [experiments/README.md](./experiments/README.md) and [experiments/EXPERIMENT_WORKFLOW.md](./experiments/EXPERIMENT_WORKFLOW.md).

# Presto Main-Path Affinity Replication (2026-03-16)

## Spec

- Goal: reproduce the current best broad-numeric binding result on top of the main Presto model codebase, while enforcing the user's input contract:
  - allowed inputs: `peptide`, `nflank`, `cflank`, `mhc_a`, `mhc_b`
  - forbidden model inputs for this path: assay identity / assay method / assay readout / assay prep / assay geometry
- Baseline target to replicate:
  - winner to beat: EXP-21 `groove c02`, 50 epochs
  - key contract: `d=32`, `n_layers=2`, `n_heads=4`, `mhcflurry` target encoding, `max_nM=100k`, `batch_size=256`, `lr=1e-3`, `weight_decay=0.01`
  - dataset/eval contract: 2-allele broad numeric binding contract (`HLA-A*02:01`, `HLA-A*24:02`; `numeric_no_qualitative`; assay families `IC50`, direct `KD`, `KD (~IC50)`, `KD (~EC50)`, `EC50`)
- Implementation constraints:
  - use the main `Presto` model and its normal 5-segment input path
  - do not create a parallel experiment-only encoder model
  - make assay-conditioning an explicit configurable option in Presto; this experiment must run with assay inputs disabled rather than silently defaulting them to constant ids
  - preserve the normal output surface: Presto binding/assay outputs should remain outputs, not promoted to inputs
- Preferred execution path:
  - add an assay-free affinity mode to `Presto` / `AffinityPredictor`
  - add a dedicated main-path affinity trainer that uses `PrestoDataset` / `PrestoCollator` and `Presto.forward_affinity_only`
  - train/evaluate on the same binding contract as EXP-21
- Required outcome:
  - local smoke tests proving the new assay-free path works
  - at least one real rerun of the main-path Presto configuration on the EXP-21 contract
  - experiment directory with reproducibility bundle, local artifacts, summary tables, README, and log entry
  - clear comparison vs the current best benchmark result

## Execution

- [x] Write the detailed experiment/implementation plan under `experiments/agents/codex/plans/`
- [x] Inspect current Presto affinity losses and determine the minimal code changes needed for an explicit no-assay-input mode
- [x] Implement the main-path affinity replication trainer on top of `Presto`
- [x] Add regression tests for the new assay-free Presto affinity mode
- [x] Run local smoke validation for data loading, model forward, and one training/eval pass
- [x] Launch or run the real replication experiment and collect artifacts locally
- [x] Update the experiment directory and `experiments/experiment_log.md`; do not update `experiments/model_to_beat.md` because the baseline did not change

## Review Notes

- Added explicit `affinity_assay_mode="none"` support in the main Presto affinity path so binding assay metadata can be supervised without being consumed as model input.
- Extended `scripts/focused_binding_probe.py` into a proper main-path replication runner:
  - explicit `train/val/test` peptide-group split support
  - held-out `val_metrics` and `test_metrics`
  - `val_predictions.csv` and `test_predictions.csv`
  - strict ability to disable `binding_context` end-to-end
- Added regression coverage for:
  - the new assay-free Presto mode
  - three-way split behavior
  - prepared-state cache roundtrip with test split artifacts
- Fixed `scripts/fetch_experiment_modal_runs.py` so collectors can require final artifacts such as `val_predictions.csv` and `test_predictions.csv` instead of treating the first incremental `summary.json` as completion.
- Local verification passed:
  - `pytest tests/test_focused_probe.py -q`
  - `pytest tests/test_presto.py -q`
  - local seq-only smoke run produced `summary.json`, `val_predictions.csv`, and `test_predictions.csv`
- Real Modal run completed under `experiments/2026-03-16_1010_codex_presto-mainpath-affinity-seqonly-replication`
- Final result:
  - main-path seq-only replication failed to reproduce the benchmark baseline
  - final test Spearman `0.0210`, AUROC `0.5188`, AUPRC `0.4324`, RMSE log10 `1.5459`
  - predictions collapsed into a narrow `~1094-1733 nM` band, so the current model to beat remains EXP-21 `groove c02`

# Experiment Reproducibility Bundle (2026-03-12)

## Spec

- Goal: make every experiment family self-reproducible even when launcher defaults change later.
- Required for every new experiment directory:
  - `reproduce/launch.sh`
  - `reproduce/launch.json`
  - snapshot copy of the launcher source script
  - explicit environment overrides used at launch (for example `PRESTO_MODAL_GPU`)
- The bundle must be created automatically by the experiment registry helpers, not manually per launcher.
- Guidelines in `AGENTS.md`, `experiments/README.md`, and `experiments/EXPERIMENT_WORKFLOW.md` must describe:
  - the required reproducibility files
  - that a finished experiment is not fully documented without them
  - that future agents should preserve them when extending prior experiments

## Execution

- [x] Add reproducibility-bundle generation to `scripts/experiment_registry.py`
- [x] Update experiment docs/guidelines with the required reproducibility steps
- [x] Backfill the active LR/schedule experiment with a reproduce bundle
- [x] Verify the helper writes the expected files without breaking launcher behavior

# MHCflurry / LogMSE Cold vs Warm Start (2026-03-14)

## Spec

- Goal: run a compact canonical follow-up on the clean self-contained BA benchmark to test whether warm-starting the fixed backbone from `mhc-pretrain-20260308b` materially improves the two viable regression heads.
- Fixed contract:
  - source: `data/merged_deduped.tsv`
  - 7 class-I alleles:
    - `HLA-A*02:01`
    - `HLA-A*24:02`
    - `HLA-A*03:01`
    - `HLA-A*11:01`
    - `HLA-A*01:01`
    - `HLA-B*07:02`
    - `HLA-B*44:02`
  - assay families:
    - `IC50`
    - direct `KD`
    - `KD (~IC50)`
    - `KD (~EC50)`
    - `EC50`
  - qualifiers: `all`
  - deterministic peptide-group train/val/test split
  - fixed self-contained `FixedBackbone(embed=128,layers=2,heads=4,ff=128)`
  - batch size `256`
  - epochs `20`
  - Modal GPU `H100!`
  - optimizer `AdamW(weight_decay=0.01)`
  - lr `1e-4`
  - schedule `warmup_cosine`
- Conditions:
  - `mhcflurry_additive_max200k` cold-start
  - `mhcflurry_additive_max200k` warm-start from `mhc-pretrain-20260308b`
  - `log_mse_additive_max200k` cold-start
  - `log_mse_additive_max200k` warm-start from `mhc-pretrain-20260308b`
- Warm-start contract:
  - load only shape-compatible encoder weights from `/checkpoints/mhc-pretrain-20260308b/mhc_pretrain.pt`
  - expected to include AA embedding + compatible attention/norm blocks
  - incompatible feed-forward / head weights remain randomly initialized
- Required outputs:
  - same artifact set as the clean 12-condition benchmark
  - explicit warm-start load stats in `summary.json`

## Execution

- [x] Write the detailed experiment plan under `experiments/agents/codex/plans/`
- [x] Create a new self-contained experiment directory for the 4-condition warm-start follow-up
- [x] Add partial warm-start loading and logging to the experiment-local trainer
- [x] Freeze the 4-condition matrix and new self-contained Modal launcher
- [x] Add the new experiment-local code path to the Modal image / wrapper
- [x] Run one local smoke condition using the warm-start checkpoint
- [x] Run one Modal smoke condition
- [x] Launch the 4-run Modal sweep on `H100!`
- [x] Harvest metrics, plots, tables, and conclusions into the experiment directory and `experiments/`
- [x] Update `experiments/experiment_log.md`

## Review Notes (2026-03-14)

- New experiment family:
  - `experiments/2026-03-14_1047_codex_mhcflurry-logmse-warmstart-20ep`
- Warm-start behavior implemented as a partial encoder load from `/checkpoints/mhc-pretrain-20260308b/mhc_pretrain.pt`
  - verified compatible load count: `19`
  - loaded subset includes `aa_embedding.weight` plus compatible attention/norm weights
  - FF layers remain random due shape mismatch vs pretrain checkpoint
- Local warm-start smoke succeeded:
  - command used `cond_id=2`, `epochs=1`, `max_records=512`, `batch_size=64`, `init_checkpoint=/tmp/mhc_pretrain_20260308b.pt`
  - artifacts written under `/tmp/dist_ba_regwarm_smoke`
- Modal warm-start smoke succeeded:
  - app `ap-JGyIJKhgGP2CLrLMibTXtP`
  - run id `dist-ba-regwarm-sync-c02`
  - outputs present on `presto-checkpoints/dist-ba-regwarm-sync-c02`
- Detached full sweep launched:
  - `dist-ba-regwarm-20ep-c01` app `ap-9oChdh9XLRnM3qxCpSEb8i`
  - `dist-ba-regwarm-20ep-c02` app `ap-m7xVb5nKKwBQghvj6i7JFk`
  - `dist-ba-regwarm-20ep-c03` app `ap-o5oaFZ2WFeytaueGRngX2L`
  - `dist-ba-regwarm-20ep-c04` app `ap-NbTp8a0h09xZkIJy8vfK2c`
- Verified detached warm-start run `c02` entered training and logged `setup`, `warm_start`, and early epochs on GPU.

# Distributional vs Regression BA Heads (2026-03-12)

## Spec

- Goal: run a fixed-contract 32-condition comparison of regression and distributional output heads for censored broad binding-affinity prediction.
- Fixed contract:
  - source: `data/merged_deduped.tsv`
  - 7 class-I alleles:
    - `HLA-A*02:01`
    - `HLA-A*24:02`
    - `HLA-A*03:01`
    - `HLA-A*11:01`
    - `HLA-A*01:01`
    - `HLA-B*07:02`
    - `HLA-B*44:02`
  - assay families:
    - `IC50`
    - direct `KD`
    - `KD (~IC50)`
    - `KD (~EC50)`
    - `EC50`
  - qualifiers: `all`
  - deterministic peptide-group split with train/val/test
  - batch size `256`
  - epochs `10`
  - Modal GPU `H100!`
  - fixed optimizer / LR / schedule taken from the current best broad-contract setup
- Invariant:
  - encoder/backbone is fixed across all 32 runs
  - only output-head / target-space configuration changes
- Required outputs:
  - `metrics.jsonl`
  - `probes.jsonl`
  - `step_log.jsonl`
  - per-example val/test prediction dumps
  - `summary.csv`
  - required plots from the user spec

## Execution

- [x] Write the detailed experiment plan under `experiments/agents/codex/plans/`
- [x] Freeze the experiment contract so only the output head varies:
  - self-contained fixed 3-segment groove-transformer backbone
  - broad 7-allele numeric class-I contract from `data/merged_deduped.tsv`
  - assay families:
    - `IC50`
    - direct `KD`
    - `KD (~IC50)`
    - `KD (~EC50)`
    - `EC50`
  - qualifiers `all`
  - deterministic peptide-group split `0.8 / 0.1 / 0.1` with seed `42`
  - batch size `256`
  - epochs `10`
  - GPU `H100!`
  - optimizer `AdamW(weight_decay=0.01)`
  - LR/schedule fixed across all conditions: `1e-4`, `warmup_cosine`
- [x] Convert `experiments/2026-03-13_1445_codex_clean-distributional-ba-heads/code/` into the only runtime path for this benchmark:
  - local backbone implementation
  - local 12-condition matrix
  - local train/eval/metrics code
  - local launcher
- [x] Add a thin Modal wrapper in `scripts/train_modal.py` that runs the experiment-local package by prepending the experiment `code/` directory to `PYTHONPATH`
- [x] Save deterministic split manifests plus per-example validation/test predictions from the local runner
- [x] Compute held-out val/test metrics inside the local runner:
  - loss
  - Spearman / Pearson
  - RMSE in `log10(nM)` or target space
  - `<=500 nM` accuracy, balanced accuracy, precision, recall, F1, AUROC, AUPRC
  - distributional calibration metrics where applicable
- [x] Run one local smoke condition through the self-contained experiment package
- [x] Refresh the experiment README/reproduce bundle to the actual self-contained contract
- [x] Launch one Modal smoke condition from the self-contained launcher
- [x] Launch the full 12-run Modal sweep with the frozen self-contained launcher
- [x] Harvest metrics, plots, tables, and conclusions into the experiment directory and `experiments/`
- [x] Update `experiments/experiment_log.md`

## Review Notes (2026-03-13)

- First detached 12-run launch failed immediately in Modal because the image excluded `experiments/**`, so the self-contained experiment package was missing from `/opt/presto/.../code`.
- Fixed by explicitly adding `experiments/2026-03-13_1445_codex_clean-distributional-ba-heads/code` into the Modal image in `scripts/train_modal.py`.
- Verified the fix with a real non-detached Modal smoke run:
  - app `ap-TnGf4TzMudHtEWHNiTcJLA`
  - run id `dist-ba-clean-fix-sync-c01`
  - outputs present on `presto-checkpoints/dist-ba-clean-fix-sync-c01`
- Relaunched the detached full 12-run sweep under the new prefix:
  - `dist-ba-clean-fix-c01` .. `dist-ba-clean-fix-c12`
- I stopped once the corrected runs had finished on Modal instead of closing the experiment. That was the wrong stopping point; closure requires pulling the artifacts locally and finishing the experiment writeup in the same pass.
- Closure is now complete:
  - pulled all 12 corrected run directories from `presto-checkpoints` into `experiments/2026-03-13_1445_codex_clean-distributional-ba-heads/results/runs/`
  - flattened the downloaded run layout so each run lives at `results/runs/<run_id>/`
  - added `analysis/aggregate_results.py` to regenerate the summary tables and plots from local artifacts
  - generated `condition_summary.csv/json`, `family_summary.csv`, `cap_summary.csv`, `per_allele_metrics.csv`, `final_probe_predictions.csv`, `epoch_summary.csv`, plots, and `summary_bundle.json`
  - verified held-out metrics by recomputing them from `val_predictions.csv` and `test_predictions.csv`; max absolute discrepancy vs saved summaries was `3.4388e-04`
  - updated the experiment README and `experiments/experiment_log.md` with the completed 12-condition results and decision

## Implementation Notes (2026-03-13)

- Do not use `scripts/distributional_ba/` as the runtime path for this rerun.
- Use `experiments/2026-03-13_1445_codex_clean-distributional-ba-heads/code/` as the source of truth for backbone, condition matrix, train/eval code, and launcher behavior.
- Modal should invoke the experiment-local package directly by adjusting `PYTHONPATH`, not by routing through the shared distributional benchmark package.
- Fixed benchmark for the clean rerun:
  - broad 7-allele numeric class-I contract
  - peptide-group `80/10/10` split
  - `batch_size=256`
  - `epochs=10`
  - `gpu=H100!`
  - `AdamW(weight_decay=0.01)`
  - `lr=1e-4`
  - `schedule=warmup_cosine`
  - no synthetics
  - no ranking
- Clean condition matrix:
  - `mhcflurry_{50k,200k}`
  - `log_mse_{50k,200k}`
  - `twohot_d2_logit_{50k,200k}_K{64,128}`
  - `hlgauss_d2_logit_{50k,200k}_K{64,128}`
- Required outputs per run:
  - `step_log.jsonl`
  - `metrics.jsonl`
  - `probes.jsonl`
  - `val_predictions.csv`
  - `test_predictions.csv`
  - `summary.json`

# Broad Target-Space Rerun With Held-Out Metrics (2026-03-12)

## Spec

- Goal: rerun the broad target-space comparison with a fixed train/val/test split and full held-out metrics, replacing the earlier aggregate-only sweep.
- Fixed contract:
  - 7 class-I alleles:
    - `HLA-A*02:01`
    - `HLA-A*24:02`
    - `HLA-A*03:01`
    - `HLA-A*11:01`
    - `HLA-A*01:01`
    - `HLA-B*07:02`
    - `HLA-B*44:02`
  - measurement profile: `numeric_no_qualitative`
  - included assay families:
    - `IC50`
    - direct `KD`
    - `KD (~IC50)`
    - `KD (~EC50)`
    - `EC50`
  - qualifiers: `all`
  - warm start from `mhc-pretrain-20260308b`
  - no synthetics
  - no ranking
  - batch size `256`
  - GPU `H100!`
  - epochs `5`
- Train/val/test split:
  - peptide-group split
  - deterministic seed
  - default fractions: `0.8 / 0.1 / 0.1`
- Conditions:
  - `A03`
  - `A07`
  - target spaces:
    - `log10_50k`
    - `log10_10k`
    - `mhcflurry_50k`
    - `mhcflurry_10k`
- Required outputs:
  - per-example validation predictions
  - per-example test predictions
  - broad censor-aware val/test loss
  - exact-IC50 metrics on val/test:
    - `n`
    - Spearman
    - Pearson
    - RMSE in `log10(nM)`
    - `<=500 nM` accuracy
    - balanced accuracy
    - precision
    - recall
    - F1
    - AUROC
    - AUPRC
  - probe metrics and trajectories

## Execution

- [x] Update experiment docs/guidelines to require val/test prediction dumps and held-out metrics
- [ ] Implement deterministic train/val/test peptide split in `scripts/focused_binding_probe.py`
- [ ] Implement per-example val/test prediction dumps and held-out exact-IC50 metrics
- [ ] Add tests for split behavior and metrics extraction
- [ ] Create canonical experiment dir and reproducibility bundle
- [ ] Launch the 8-run `A03/A07 x {log10,mhcflurry} x {50k,10k}` sweep on `H100!`
- [ ] Collect tables, plots, and update `experiments/experiment_log.md`

# Broad Target-Space Bakeoff (2026-03-12)

## Spec

- Goal: compare the two leading canonical broad-contract Presto hypotheses (`A03`, `A07`) across four target spaces on a fixed broad numeric class-I contract.
- Fixed contract:
  - 7 class-I alleles:
    - `HLA-A*02:01`
    - `HLA-A*24:02`
    - `HLA-A*03:01`
    - `HLA-A*11:01`
    - `HLA-A*01:01`
    - `HLA-B*07:02`
    - `HLA-B*44:02`
  - measurement profile: `numeric_no_qualitative`
  - included assay families:
    - `IC50`
    - direct `KD`
    - `KD (~IC50)`
    - `KD (~EC50)`
    - `EC50`
  - qualifiers: `all`
  - warm start from `mhc-pretrain-20260308b`
  - no synthetics
  - no ranking
  - batch size `256`
  - GPU `H100!`
  - epochs `5`
- Target-space conditions:
  - `log10_50k`
  - `log10_100k`
  - `mhcflurry_50k`
  - `mhcflurry_100k`
- Structural conditions:
  - `A03`
  - `A07`
- Important modeling requirement:
  - for `mhcflurry`, assay residuals must be applied in encoded target/logit space, not added to a clamped `[0,1]` output

## Execution

- [x] Write/update the detailed experiment spec under `experiments/agents/codex/plans/`
- [x] Implement target-space-aware residualization in assay heads
- [x] Verify locally with targeted tests and one smoke run
- [x] Launch the 8-run `A03/A07 x 4 target-space` sweep on `H100!`
- [x] Collect metrics, plots, and conclusions into `experiments/`
- [x] Update `experiments/experiment_log.md`

# Broad LR / Schedule Bakeoff (2026-03-12)

## Spec

- Goal: compare a small set of initial learning rates and scheduler shapes for the two leading broad-contract canonical Presto hypotheses on a fixed 20-epoch budget.
- Leading architecture hypotheses:
  - `A03` with the strongest broad target-space variant:
    - `shared_base_segment_residual`
    - `split_kd_proxy`
    - `affinity_target_encoding=log10`
    - `max_affinity_nM=100000`
  - `A07` with the strongest broad target-space variant:
    - `shared_base_factorized_context_plus_segment_residual`
    - `split_kd_proxy`
    - `affinity_target_encoding=mhcflurry`
    - `max_affinity_nM=100000`
- Fixed contract:
  - 7 class-I alleles
  - broad numeric binding contract:
    - `IC50`
    - direct `KD`
    - `KD (~IC50)`
    - `KD (~EC50)`
    - `EC50`
  - qualifiers `all`
  - warm start from `mhc-pretrain-20260308b`
  - no synthetics
  - no ranking
  - fixed batch size `256`
  - fixed epochs `20`
  - GPU `H100!`
- LR candidates:
  - `1e-4`
  - `2.8e-4`
  - `8e-4`
- Schedule candidates:
  - `constant`
  - `warmup_cosine`
  - `onecycle`
- Deliverables:
  - per-epoch metrics for all runs
  - divergence/instability flags
  - per-run plots and comparison plots
  - canonical experiment family under `experiments/`

## Execution

- [x] Write the detailed experiment spec in `experiments/agents/codex/plans/`
- [x] Add scheduler support and divergence capture to `scripts/focused_binding_probe.py`
- [x] Verify locally with targeted tests and one smoke run
- [x] Launch the `2 x 3 x 3 = 18` run H100 bakeoff
- [x] Harvest metrics, plots, and conclusions into `experiments/`
- [x] Update `experiments/experiment_log.md`

# Hardware Generalization Bakeoff (2026-03-12)

## Spec

- Goal: test whether the observed `H100!` optimization advantage over `A100` generalizes to the actual broad-contract winners once memory pressure is equalized with batch size `128`.
- Winning configs from the completed LR/schedule sweep:
  - `A03_log10_100k`
    - LR `1e-4`
    - schedule `warmup_cosine`
  - `A07_mhcflurry_100k`
    - LR `2.8e-4`
    - schedule `warmup_cosine`
- Fixed contract:
  - 7 class-I alleles
  - broad numeric binding contract:
    - `IC50`
    - direct `KD`
    - `KD (~IC50)`
    - `KD (~EC50)`
    - `EC50`
  - qualifiers `all`
  - warm start from `mhc-pretrain-20260308b`
  - no synthetics
  - no ranking
  - batch size `128`
  - epochs `20`
- Hardware matrix:
  - `A100`
  - `H100!`
  - `H200`
- Deliverables:
  - run success / failure
  - setup time
  - per-epoch wallclock
  - GPU memory / utilization
  - terminal and best val loss
  - full probe metrics
  - experiment dir with reproducibility bundle and canonical log entry

## Execution

- [ ] Write/update the detailed experiment spec in `experiments/agents/codex/plans/`
- [ ] Add a dedicated launcher script for the 6-run hardware-generalization matrix
- [ ] Verify launcher syntax locally
- [ ] Launch the 6 runs on Modal
- [ ] Harvest metrics and write `options_vs_perf.*`
- [ ] Update `experiments/experiment_log.md`

# H100 Batch-Size Bakeoff (2026-03-12)

## Spec

- Goal: summarize the completed H100 batch-size sweep on the broad 7-allele numeric class-I contract and tighten experiment-registry completion rules so finished evals always produce extracted metrics, local copies/links to artifacts, and a canonical writeup.
- Sweep contract:
  - designs: `A03`, `A05`, `A06`, `A07`
  - batch sizes: `64`, `128`, `192`, `256`
  - GPU: `H100!`
  - epochs: `5`
  - broad numeric binding contract with qualifiers `all`
- Deliverables:
  - parsed metrics tables/json/csv in the experiment directory
  - summary README with within-sweep winner and contextual comparison
  - canonical `experiments/experiment_log.md` entry update
  - stricter completion rules in `AGENTS.md` / `experiments/README.md` / `experiments/EXPERIMENT_WORKFLOW.md`

## Execution

- [x] Confirm all 16 Modal runs finished
- [x] Parse final-epoch metrics from launch logs
- [x] Write `options_vs_perf.*` and analysis plots in the experiment directory
- [x] Update experiment family `README.md`
- [x] Update `experiments/experiment_log.md`
- [x] Tighten experiment completion instructions in AGENTS/experiments docs

# Broad Frontier Bakeoff (2026-03-12)

## Spec

- Goal: rerun the current broad-contract frontier candidates for 5 epochs on Modal under one explicit experiment family so the broad IEDB frontier is interpretable beyond 3-epoch snapshots.
- Fixed contract:
  - 7 class-I alleles: HLA-A*02:01, HLA-A*24:02, HLA-A*03:01, HLA-A*11:01, HLA-A*01:01, HLA-B*07:02, HLA-B*44:02
  - measurement profile: `numeric_no_qualitative`
  - included assay families: `IC50`, direct `KD`, `KD (~IC50)`, `KD (~EC50)`, `EC50`
  - qualifiers: `all` with censor-aware loss
  - no synthetics
  - no ranking / contrastive
  - 5 epochs
- Conditions to include: every broad-contract 3-epoch condition previously ranked from the experiment log:
  - Directness round-2 canonical/groove conditions that were recorded in the log ranking (`DP00`, `DP01`, `DP05`, `DG1`)
  - Positional composition `P00..P07` and `G00..G07`
  - Assay-head `A00..A07`
- Preserve family-specific architecture defaults where required:
  - canonical Presto conditions use warm start
  - groove-transformer controls keep the groove baseline path and batch size
- Deliverables:
  - experiment dir under `experiments/`
  - manifest and variants table
  - later: `options_vs_perf.*` and canonical log entry

## Execution

- [x] Add spec to tasks/todo.md
- [x] Add detailed plan to experiments/agents/codex/plans/
- [x] Implement unified launcher for 28 frontier conditions
- [x] Verify launcher syntax locally
- [x] Launch detached Modal sweep and record app ids incrementally
- [x] Inspect canonical `2026-03-12_1034_codex_broad-frontier-5ep-round1` app states and classify completion vs. failure
- [x] Harvest per-app logs/metrics for all 28 conditions from the safe manifest
- [x] Write `options_vs_perf.*` and plots into the experiment directory
- [x] Update `experiments/experiment_log.md` with the 5-epoch frontier conclusions

# Runtime Sweep Plan (2026-03-09)

# Positional Composition Bakeoff (2026-03-11)

## Spec

- Goal: test explicit position-composition hypotheses rather than additive duplicate start-index tables.
- Compare on the same broad 7-allele class-I contract:
  - canonical Presto (`P03`-style)
  - groove-transformer control (`G1`-style)
- Position-composition conditions:
  - `start_only`
  - `end_only`
  - `start_plus_end`
  - `concat_start_end`
  - `concat_start_end_frac`
  - `mlp_start_end`
  - `mlp_start_end_frac`
  - `triple_baseline`
- Keep fixed:
  - assay families
  - qualifier policy
  - warm start
  - no synthetics
  - no ranking
  - same outputs and censor-aware loss mapping

## Execution order

- [x] Phase 1: implement the composition modes with fixed output width
- [x] Phase 2: add bakeoff launcher for canonical Presto and groove-transformer controls
- [x] Phase 3: launch broad-contract Modal sweep
- [x] Phase 4: write comparison table and takeaway in `experiments/`

# Assay Head / Target-Space / KD-Family Bakeoff (2026-03-11)

## Spec

- Goal: determine the best broad-contract binding-output structure for as much numeric IEDB binding data as possible.
- Fixed contract:
  - source: `data/merged_deduped.tsv`
  - 7-allele class-I panel
  - `numeric_no_qualitative`
  - `qualifier_filter=all`
  - warm start from `mhc-pretrain-20260308b`
- Assay families in scope:
  - `IC50`
  - direct `KD`
  - `KD (~IC50)`
  - `KD (~EC50)`
  - `EC50`
- Explicit questions:
  - pooled numeric output vs shared base + residual
  - flat assay context vs factorized context:
    - family
    - prep
    - geometry
    - readout
  - merged KD family vs split direct/proxy-KD families
  - `log10` vs `mhcflurry` target spaces
  - `50k` vs `100k` cap

## Execution order

- [ ] Phase 1: implement factorized assay-context representation and split-KD options
  - add factorized binding context fields:
    - assay family
    - prep
    - geometry
    - readout
  - add canonical head-structure modes:
    - `pooled_single_output`
    - `shared_base_segment_residual`
    - `shared_base_factorized_context_residual`
    - `shared_base_factorized_context_plus_segment_residual`
  - add KD grouping modes:
    - `merged_kd`
    - `split_kd_proxy`
- [ ] Phase 2: run clean structure-only bakeoff
  - fixed canonical Presto base:
    - `P04` positional configuration
    - broad 7-allele numeric contract
    - warm start
    - no synthetics
    - no ranking
    - `log10_50k`
  - 8 conditions:
    - 4 head structures x 2 KD grouping choices
  - write into `experiments/YYYY-MM-DD_HHMM_codex_assay-head-round1/`
- [ ] Phase 3: carry best structure(s) into target-space sweep
  - `log10_100k`
  - `mhcflurry_50k`
  - `mhcflurry_100k`
- [ ] Phase 4: add back training-contract extras only on the winning structure
  - peptide ranking
  - then safe synthetic mode(s), one at a time
- [ ] Phase 5: write experiment summary in `experiments/` with explicit assay-family -> output mapping and per-family results

# Network Regression Check (2026-03-10)

## Spec

- Goal: determine whether the current cleaned network regressed relative to the recorded strong `legacy_m1` class-I affinity baseline.
- Comparison target:
  - old benchmark row in `modal_runs/strong_base_ablate/options_vs_perf.md`
  - `legacy_m1`
  - run id: `class1-panel-ic50-exact-legacy-m1-e006match-20260309c`
  - best checkpoint:
    - `SLLQHLIGL`: `37.3 / 29588.2`
    - `FLRYLLFGI`: `32.8 / 24346.2`
    - `NFLIKFLLI`: `5749.3 / 6.10`
- Matched contract for the rerun:
  - 7-allele class-I panel:
    - `HLA-A*02:01`
    - `HLA-A*24:02`
    - `HLA-A*03:01`
    - `HLA-A*11:01`
    - `HLA-A*01:01`
    - `HLA-B*07:02`
    - `HLA-B*44:02`
  - `measurement_profile=direct_affinity_only`
  - `measurement_type_filter=ic50`
  - `qualifier_filter=exact`
  - warm start from `mhc-pretrain-20260308b`
  - `affinity_assay_mode=legacy`
  - `groove_pos_mode=triple`
  - `binding_core_lengths=8,9,10,11`
  - `binding_core_refinement=shared`
  - no synthetics
  - no peptide ranking
  - no allele ranking

## Execution order

- [ ] Phase 1: local smoke on the exact old benchmark contract
  - verify the cleaned network still trains and logs the same contract without runtime errors
- [ ] Phase 2: launch matched Modal rerun on the current code
  - 12 epochs
  - collect best checkpoint / probe values
- [ ] Phase 3: compare against the recorded old baseline
  - judge whether the cleaned network preserved, improved, or regressed key probe behavior
  - update `modal_runs/strong_base_ablate/options_vs_perf.md` and `tasks/experiment_log.md`

## Review

- pending

## Spec

- Goal: benchmark 12 runtime-only variants of the current `legacy_m1` class-I affinity baseline on a fixed 10-epoch contract, improving wall-clock without changing training semantics or losing probe accuracy.
- Fixed semantic baseline:
  - explicit 7-allele class-I panel:
    - `HLA-A*02:01`
    - `HLA-A*24:02`
    - `HLA-A*03:01`
    - `HLA-A*11:01`
    - `HLA-A*01:01`
    - `HLA-B*07:02`
    - `HLA-B*44:02`
  - `measurement_profile=direct_affinity_only`
  - `measurement_type_filter=ic50`
  - `qualifier_filter=exact`
  - warm start from the MHC class/species checkpoint
  - `affinity_assay_mode=legacy`
  - `groove_pos_mode=triple`
  - `binding_core_lengths=8,9,10,11`
  - `binding_core_refinement=shared`
  - no synthetics
  - no peptide ranking
  - no allele ranking
- Runtime constraints:
  - keep model/data semantics fixed
  - compare only runtime-oriented knobs:
    - dataloader workers
    - pin-memory
    - persistent workers
    - prefetch factor
    - TF32 / matmul precision
    - `torch.compile`
  - run all variants for the same fixed epoch count (`10`)
  - record enough timing breakdown to explain wins/losses

## Variant Set

- `V00`: baseline `num_workers=0`, `pin_memory=false`
- `V01`: `num_workers=2`, `pin_memory=true`, `persistent_workers=true`, `prefetch_factor=2`
- `V02`: `num_workers=4`, `pin_memory=true`, `persistent_workers=true`, `prefetch_factor=2`
- `V03`: `num_workers=8`, `pin_memory=true`, `persistent_workers=true`, `prefetch_factor=2`
- `V04`: `num_workers=4`, `pin_memory=true`, `persistent_workers=true`, `prefetch_factor=4`
- `V05`: `num_workers=8`, `pin_memory=true`, `persistent_workers=true`, `prefetch_factor=4`
- `V06`: `V02 + allow_tf32=true + matmul_precision=high`
- `V07`: `V03 + allow_tf32=true + matmul_precision=high`
- `V08`: `V04 + allow_tf32=true + matmul_precision=high`
- `V09`: `V05 + allow_tf32=true + matmul_precision=high`
- `V10`: `V02 + allow_tf32=true + matmul_precision=high + persistent_workers=false`
- `V11`: `V03 + allow_tf32=true + matmul_precision=high + persistent_workers=false`

## Execution order

- [x] Phase 1: expose runtime-only knobs in the focused runner
  - add CLI flags for:
    - `num_workers`
    - `pin_memory`
    - `persistent_workers`
    - `prefetch_factor`
    - `allow_tf32`
    - `matmul_precision`
    - `torch_compile`
  - plumb those flags through train and validation loaders
  - compile the model only after warm-start loading, if enabled
- [x] Phase 2: add timing instrumentation
  - record:
    - setup wall-clock
    - per-epoch wall-clock
    - per-epoch data wait
    - per-epoch forward/loss time
    - per-epoch backward time
    - per-epoch optimizer time
    - per-epoch validation time
    - per-epoch probe evaluation time
    - per-epoch artifact write time
  - surface those in structured logs and `summary.json`
- [x] Phase 3: add a benchmark launcher
  - create a local script that launches all 12 variants on Modal against the fixed `legacy_m1` contract
  - write a manifest with variant id, run id, app id, and exact args
- [x] Phase 4: verify locally before launch
  - targeted tests for parser/runtime knob wiring
  - one local focused smoke on the baseline and one runtime-tuned variant
- [x] Phase 5: launch all 12 Modal runs
  - use fixed `10` epochs
  - write results into a single benchmark ledger / table
- [ ] Phase 6: summarize winners
  - rank by:
    - total wall-clock
    - epoch wall-clock
    - probe correctness / margins
    - validation loss
  - recommend the fastest variant that preserves `legacy_m1` biology
- [ ] Phase 7: inspect obvious forward/loss bottlenecks in code
  - review the focused affinity training loop and `_affinity_only_loss(...)`
  - check whether focused affinity still computes unnecessary full-model outputs or repeated expensive diagnostics inside the measured forward/loss region
  - inspect pair-mining / contrastive bookkeeping for Python-heavy per-batch work even when weights are zero
  - inspect core-window / register code for batch loops or repeated tensor materialization
  - document the most likely structural bottlenecks before running another benchmark

## Review

- Known bottlenecks already observed:
  - focused runner hardcodes `num_workers=0`, `pin_memory=false`
  - collator tokenization is still on the data path
  - older GPU perf logs show `~38%` data wait
  - repeated Modal app startup exists, but this sweep keeps app shape fixed and focuses first on within-run training/runtime savings
- Current semantic base to preserve:
  - `legacy_m1`
  - best checkpoint on matched 7-allele exact-`IC50` benchmark:
    - `SLLQHLIGL`: `37.3` vs `29588.2 nM`
    - `FLRYLLFGI`: `32.8` vs `24346.2 nM`
    - `NFLIKFLLI`: `5749.3` vs `6.10 nM`
- Implementation/verification:
  - `scripts/focused_binding_probe.py` now exposes:
    - `--num-workers`
    - `--pin-memory`
    - `--persistent-workers`
    - `--prefetch-factor`
    - `--allow-tf32`
    - `--matmul-precision`
    - `--torch-compile`
  - per-epoch summaries now record:
    - `epoch_wall_s`
    - `train_data_wait_s`
    - `train_forward_loss_s`
    - `train_backward_s`
    - `train_optimizer_s`
    - `val_wall_s`
    - `probe_eval_wall_s`
    - `summary_write_wall_s`
  - benchmark launcher added:
    - `scripts/benchmark_runtime_variants.py`
  - verification:
    - `python -m py_compile scripts/focused_binding_probe.py scripts/benchmark_runtime_variants.py`
    - `pytest -q tests/test_focused_probe.py tests/test_presto.py tests/test_train_iedb.py`
    - result: `130 passed`
- Launch status:
  - 12 fixed-epoch (`10`) runtime variants launched on Modal under:
    - [runtime_m1_bench/variants.md](/Users/iskander/code/presto/modal_runs/runtime_m1_bench/variants.md)
    - [runtime_m1_bench/manifest.json](/Users/iskander/code/presto/modal_runs/runtime_m1_bench/manifest.json)
- Failure / relaunch status:
  - first launch failed before epoch 1:
    - `V00`-`V09`: `_build_epoch_train_state(...)` signature mismatch for the new loader args
    - `V10`-`V11`: `torch.compile` / Inductor failure on Modal
  - fix applied on `2026-03-10`:
    - `_build_epoch_train_state(...)` now accepts and forwards runtime loader args
    - compile variants replaced with non-compile `persistent_workers=false` variants
    - re-verified:
      - `python -m py_compile scripts/focused_binding_probe.py scripts/benchmark_runtime_variants.py`
      - `pytest -q tests/test_focused_probe.py tests/test_presto.py tests/test_train_iedb.py`
      - result: `130 passed in 3.35s`
- Scope correction from user feedback:
  - this runtime sweep is only a lower-bound benchmark for a static contract
  - it is **not** the canonical production runtime benchmark because it disables dynamic augmentation / pair mining
  - the production-relevant runtime benchmark must include the augmentation regime we expect to keep:
    - at minimum, per-epoch pair mining for ranking / contrastive objectives
    - optionally per-epoch synthetic refresh if that remains in the chosen training contract
  - follow-up benchmark plan:
    - rerun runtime profiling on the strongest accuracy-oriented contract we actually plan to keep
    - include per-epoch dynamic train-state rebuild costs in the measured workload instead of optimizing them away

# Multi-Allele Runtime/Training Sweep (2026-03-10)

## Spec

- Goal: run a fixed-epoch (`3`) 16-variant Modal benchmark on the canonical shared model path using the ~44k multi-allele class-I binding dataset, with pairwise pMHC ranking active in every run and censor-aware assay losses on `KD/IC50/EC50`.
- Fixed semantic contract for all 16 variants:
  - explicit 7-allele class-I panel:
    - `HLA-A*02:01`
    - `HLA-A*24:02`
    - `HLA-A*03:01`
    - `HLA-A*11:01`
    - `HLA-A*01:01`
    - `HLA-B*07:02`
    - `HLA-B*44:02`
  - `measurement_profile=all_binding_rows`
  - `measurement_type_filter=""`
  - `qualifier_filter=all`
  - dataset size after filtering expected to be `44,417` rows
  - warm start from the MHC class/species checkpoint
  - `affinity_assay_mode=legacy`
  - `groove_pos_mode=triple`
  - `binding_core_lengths=8,9,10,11`
  - `binding_core_refinement=shared`
  - no synthetic negatives in this sweep
    - keep dynamic per-epoch pair mining active
  - pairwise ranking always on:
    - `binding_contrastive_weight > 0`
    - `binding_peptide_contrastive_weight > 0`
  - assay losses supervised headwise with censor-aware loss:
    - `KD_nM` only from `binding_kd`
    - `IC50_nM` only from `binding_ic50`
    - `EC50_nM` only from `binding_ec50`
    - no generic all-binding loss on `KD_nM`
  - qualitative / structure rows may remain in the dataset but should only influence pairwise ranking if no assay-head target exists
- Required outputs per run:
  - startup/setup wall-clock
  - per-epoch wall-clock
  - train data wait / forward-loss / backward / optimizer timings
  - validation wall-clock
  - probe-eval wall-clock
  - GPU peak memory
  - GPU utilization / occupancy proxy sampled during training
  - loss metrics
  - probe affinities including at least:
    - `SLLQHLIGL`
    - `FLRYLLFGI`
    - `NFLIKFLLI`
- Deliverables:
  - one manifest of the 16 variants
  - one result table with runtime + accuracy
  - one recommendation for fastest variant that still trains effectively

## Variant Set

- `R00`: baseline `num_workers=0`, `pin_memory=false`, TF32 off
- `R01`: `num_workers=0`, `pin_memory=true`, TF32 off
- `R02`: `num_workers=0`, `pin_memory=false`, `allow_tf32=true`, `matmul_precision=high`
- `R03`: `num_workers=0`, `pin_memory=true`, `allow_tf32=true`, `matmul_precision=high`
- `R04`: `num_workers=2`, `pin_memory=true`, `persistent_workers=false`, `prefetch_factor=2`, TF32 off
- `R05`: `num_workers=4`, `pin_memory=true`, `persistent_workers=false`, `prefetch_factor=2`, TF32 off
- `R06`: `num_workers=8`, `pin_memory=true`, `persistent_workers=false`, `prefetch_factor=2`, TF32 off
- `R07`: `num_workers=2`, `pin_memory=true`, `persistent_workers=true`, `prefetch_factor=2`, TF32 off
- `R08`: `num_workers=4`, `pin_memory=true`, `persistent_workers=true`, `prefetch_factor=2`, TF32 off
- `R09`: `num_workers=8`, `pin_memory=true`, `persistent_workers=true`, `prefetch_factor=2`, TF32 off
- `R10`: `num_workers=2`, `pin_memory=true`, `persistent_workers=false`, `prefetch_factor=2`, `allow_tf32=true`, `matmul_precision=high`
- `R11`: `num_workers=4`, `pin_memory=true`, `persistent_workers=false`, `prefetch_factor=2`, `allow_tf32=true`, `matmul_precision=high`
- `R12`: `num_workers=8`, `pin_memory=true`, `persistent_workers=false`, `prefetch_factor=2`, `allow_tf32=true`, `matmul_precision=high`
- `R13`: `num_workers=2`, `pin_memory=true`, `persistent_workers=true`, `prefetch_factor=2`, `allow_tf32=true`, `matmul_precision=high`
- `R14`: `num_workers=4`, `pin_memory=true`, `persistent_workers=true`, `prefetch_factor=2`, `allow_tf32=true`, `matmul_precision=high`
- `R15`: `num_workers=8`, `pin_memory=true`, `persistent_workers=true`, `prefetch_factor=2`, `allow_tf32=true`, `matmul_precision=high`

## Execution order

- [ ] Phase 1: add an assay-head-only censored affinity loss mode
  - keep the shared model path unchanged
  - add a focused-run loss mode that supervises:
    - `binding_kd`
    - `binding_ic50`
    - `binding_ec50`
  - keep pairwise ranking active independently of assay-head supervision
  - ensure qualitative rows are not forced onto numeric heads if they lack assay-head targets
- [ ] Phase 2: add GPU telemetry
  - per-epoch peak allocated / reserved memory
  - sampled GPU utilization / memory-utilization proxy
  - clear labeling that utilization is a proxy, not Nsight SM occupancy
- [ ] Phase 3: add a 16-variant launcher on the fixed ~44k contract
  - write manifest rows with exact args
  - launch all 16 variants on Modal in parallel
- [ ] Phase 4: collect results
  - pull/parse `summary.json` for all completed runs
  - write a single table with:
    - setup wall-clock
    - epoch wall-clock
    - forward/backward/data-wait split
    - GPU telemetry
    - validation loss
    - probe affinities / ratios
- [ ] Phase 5: rank and recommend
  - choose the fastest variant that preserves effective training behavior
  - explain which knobs actually matter and which do not

## Review

- Local contract check:
  - 7-allele panel with `measurement_profile=all_binding_rows` and `qualifier_filter=all` yields `44,417` rows
  - measurement mix:
    - `KD (~IC50)`: `16,275`
    - `IC50`: `11,211`
    - `KD (~EC50)`: `10,641`
    - `qualitative binding`: `2,932`
    - `KD`: `2,562`
    - `3D structure`: `436`
    - `EC50`: `360`
  - qualifier mix:
    - exact (`0`): `33,474`
    - right-censored (`1`): `10,943`
- The existing focused runner already exposes:
  - runtime knobs (`num_workers`, `pin_memory`, `persistent_workers`, `prefetch_factor`, `allow_tf32`, `matmul_precision`, `torch_compile`)
  - timing fields (`setup_wall_s`, `epoch_wall_s`, `train_data_wait_s`, `train_forward_loss_s`, `train_backward_s`, `train_optimizer_s`, `val_wall_s`, `probe_eval_wall_s`)
- The current gap before launch:
  - add GPU telemetry
  - add the headwise mixed-assay loss mode
  - create the 16-variant launcher and result collector
- Implementation / verification:
  - added `assay_heads_only` loss mode in `scripts/focused_binding_probe.py`
  - added GPU telemetry sampling via `nvidia-smi` in `scripts/focused_binding_probe.py`
  - added 16-variant launcher / collector:
    - [benchmark_runtime_multiallele.py](/Users/iskander/code/presto/scripts/benchmark_runtime_multiallele.py)
  - verification:
    - `python -m py_compile scripts/focused_binding_probe.py scripts/benchmark_runtime_multiallele.py`
    - `pytest -q tests/test_focused_probe.py tests/test_tasks.py tests/test_training_e2e.py tests/test_presto.py`
    - result: `112 passed`
- Modal sweep result source:
  - the checkpoint-volume collector did not find `summary.json` artifacts for these detached runs
  - fallback collector parsed structured `focused_binding_setup` / `focused_binding_epoch` JSON directly from `modal app logs`
  - summarized outputs:
    - [runtime table](/Users/iskander/code/presto/modal_runs/runtime_multiallele_44k/options_vs_perf_from_logs.md)
    - [runtime summary json](/Users/iskander/code/presto/modal_runs/runtime_multiallele_44k/collected_from_app_logs.json)
- 16-run runtime sweep result:
  - all `16/16` variants produced usable setup + epoch metrics in app logs
  - slowest cost centers were not data wait:
    - `train_forward_loss_s_mean`: roughly `35s` to `113s`
    - `train_backward_s_mean`: roughly `12s` to `30s`
    - `train_data_wait_s_mean`: roughly `2s` to `7s`
  - fastest raw epoch wall-clock:
    - `R02` = `82.3s/epoch`
    - config:
      - `num_workers=0`
      - `pin_memory=false`
      - `allow_tf32=true`
      - `matmul_precision=high`
    - downside:
      - weakest biology of the fast variants
      - `SLLQHLIGL` only `31.1 / 195.7 nM`
  - best speed / effectiveness tradeoff:
    - `R03` = `108.2s/epoch`
    - config:
      - `num_workers=0`
      - `pin_memory=true`
      - `allow_tf32=true`
      - `matmul_precision=high`
    - results:
      - `best_val_loss = 2.5061`
      - `SLLQHLIGL = 57.9 / 2283.2 nM`
      - `FLRYLLFGI = 25.2 / 1100.3 nM`
      - `NFLIKFLLI = 2107.2 / 3655.9 nM`
  - best validation loss:
    - `R11` = `131.1s/epoch`
    - config:
      - `num_workers=4`
      - `pin_memory=true`
      - `persistent_workers=false`
      - `prefetch_factor=2`
      - `allow_tf32=true`
      - `matmul_precision=high`
    - `best_val_loss = 2.3625`
    - but probe behavior is mixed and slower than `R03`
- Runtime conclusion:
  - on the ~44k mixed-assay contract with pairwise ranking active, the main wall-clock cost is model compute, not dataloader wait
  - `allow_tf32=true` + `matmul_precision=high` is the clearest wall-clock win
  - higher `num_workers` / `persistent_workers` do not pay off on the current code path
  - the next runtime wins should come from reducing forward/loss work, not from adding more loader workers
  - promote `R03` as the focused-runner runtime baseline:
    - `num_workers=0`
    - `pin_memory=true`
    - `persistent_workers=false`
    - `allow_tf32=true`
    - `matmul_precision=high`
  - hardware follow-up to test once software/runtime path is stabilized:
    - compare `A100` vs `H100!` on the exact same 44k contract
    - use `H100!` rather than `H100` for apples-to-apples benchmarking because Modal may auto-upgrade plain `H100` requests to `H200`

## Startup / Loading Diagnosis (2026-03-10)

### Spec

- Goal: explain the slow pre-epoch setup/startup path before changing architecture again.
- Scope:
  - focused runner / current `legacy_m1` benchmarking path
  - one-run startup cost before epoch 1
  - loading/setup only, not forward/backward kernel profiling

### Findings

- The startup path makes multiple whole-file passes over `data/merged_deduped.tsv`:
  - `_load_binding_records_from_merged_tsv(...)` scans the full TSV once to build binding rows.
  - `_audit_probe_support(...)` scans the full TSV again once per probe peptide.
  - This is avoidable repeated I/O and CSV parsing before training even begins.
- `PrestoDataset(...)` eagerly materializes every sample into a `PrestoSample`.
  - For each record it resolves MHC class/allele handling and calls `prepare_mhc_input(...)`.
  - That means groove extraction/validation is repeated per sample, not per unique allele or unique pMHC.
  - On multi-allele binding runs this is expensive and redundant because the same allele appears thousands of times.
- The focused runner constructs both:
  - `real_train_dataset`
  - `val_dataset`
  - and then immediately builds a fresh epoch train state in `_build_epoch_train_state(...)`
  - so there is significant object construction before epoch 1.
- `_build_epoch_train_state(...)` also performs groove audits:
  - `_audit_record_groove_preparation(...)`
  - `_audit_dataset_groove_inputs(...)`
  - These are useful for correctness, but they add more pre-epoch CPU work.
- The startup path also resolves probe-support summaries up front:
  - this is helpful diagnostically, but it is not required for actual training.
- Runtime sweeps already showed that loader wait is modest relative to model compute.
  - So startup slowness is more likely dominated by Python-side preprocessing and repeated scans than by GPU starvation.

### Likely highest-value startup fixes

- Cache filtered/split row subsets by dataset-contract hash.
- Cache probe-support summaries instead of rescanning the merged TSV per probe.
- Cache groove-prepared MHC segments per unique allele / sequence, not per record.
- Separate optional diagnostics (probe audits / groove audits) from the critical training path so they can be skipped or deferred.
- Detailed implementation plan:
  - [runtime_speedup_plan.md](/Users/iskander/code/presto/tasks/runtime_speedup_plan.md)

# Architecture / Curriculum Experiments (2026-03-10)

## Spec

- Goal: test architectural and pretraining changes that could improve binding quality and convergence without fragmenting the model into separate specialized architectures.
- Constraints:
  - preserve one canonical Presto model
  - all experiments must be benchmarked against the current `legacy_m1` class-I base
  - new curricula must be explicitly specifiable / reproducible in config

## Candidate experiments

- [ ] `d_model` sweep on the current `legacy_m1` base
  - compare at least:
    - `128`
    - `192`
    - `256` (current)
  - hold:
    - 7-allele exact-`IC50` contract
    - warm start
    - no allele ranking
  - measure:
    - probe panel
    - val loss
    - wall-clock
    - params
- [ ] `pmhc_interaction` field-of-view audit
  - explicitly log how much attention mass each interaction layer/query places on:
    - peptide tokens
    - groove half 1
    - groove half 2
  - use the probe panel and a few fit-supported peptide families
  - confirm whether groove information is actually being used where expected
- [ ] MS detectability simplification
  - current `ms_detectability` latent is peptide-only, but still derived from token-level latent attention
  - test a stricter head that uses only a mean-pooled peptide representation
  - compare against current design on elution/presentation-linked settings later
- [ ] Peptide physicochemical pretraining head
  - add simple peptide-only auxiliaries for warm start / curriculum:
    - GRAVY
    - net charge / basic-acidic balance
    - aromatic fraction
    - aliphatic fraction
    - simple helix / sheet propensity scores from a fixed rubric
  - keep these cheap and deterministic from sequence
- [ ] Configurable pretraining curriculum
  - support an explicit stage schedule such as:
    - epoch 0:
      - MHC groove sequences -> class / species
      - peptides -> physicochemical properties
    - epoch 1+:
      - continue MHC class / species
      - switch peptides -> species of origin
  - curriculum should be declarative in config / CLI, not hard-coded

## Review

- Current relevant architectural facts from code:
  - `d_model` default is `256` in [presto.py](/Users/iskander/code/presto/models/presto.py)
  - `pmhc_interaction` attention is bidirectional peptide<->MHC and the MHC view is the concatenation of groove half 1 and groove half 2
  - candidate core binding queries also attend over:
    - core tokens
    - concatenated groove halves
    - latent dependency tokens
  - `ms_detectability` is peptide-only in the latent DAG, but currently not constrained to a simple mean-pooled peptide vector

# MHCflurry-Style Modular Refactor (2026-03-07)

## Spec

- Goal: refactor `Presto` into a shared pMHC trunk plus explicit MHCflurry-like submodules that can be trained and sanity-checked on task-appropriate subsets while still supporting end-to-end gradients in the full model.
- Required modules:
  - `AffinityPredictor`
  - `Class1ProcessingPredictor`
  - `Class2ProcessingPredictor`
  - `Class1PresentationPredictor`
  - `Class2PresentationPredictor`
- Architectural constraints:
  - keep a shared peptide + groove-half MHC trunk
  - keep current biologic latent flow: `recognition -> immunogenicity` stays canonical
  - submodules must consume explicit trunk tensors, not reach back into raw tokens
  - full `Presto.forward()` must still produce the current output contract
  - add standalone forward paths for at least affinity-only and presentation-only use
  - standalone affinity training must use quantitative affinity rows only
  - treat `SLLQHLIGL` as a generalization probe unless direct quantitative supervision is present

## Execution order

- [x] Phase 0: specify tensor contracts for the modular trunk
  - define the shared trunk state the submodules consume:
    - `processing_vec`
    - `interaction_vec`
    - `binding_affinity_vec`
    - `binding_stability_vec`
    - `presentation_vec`
    - `recognition_vec`
    - `immunogenicity_vec`
    - `pmhc_vec`
    - `class_probs`
    - `groove_vec`
  - decide which outputs belong to each submodule vs. the trunk
- [x] Phase 1: implement submodule classes
  - add explicit module classes for affinity, class-I processing, class-II processing, class-I presentation, class-II presentation
  - move the current output logic into those classes without changing numerical behavior
- [x] Phase 1 verification
  - `Presto.forward()` still returns the current binding / processing / presentation outputs
  - broad model tests still pass
- [x] Phase 2: expose standalone submodule execution paths
  - add a shared trunk method that returns a typed/dict feature bundle
  - add `forward_affinity_only(...)`
  - add `forward_presentation_only(...)`
  - keep those paths weight-sharing with the full model
- [x] Phase 2 verification
  - affinity-only forward returns the same affinity outputs as full forward on the same input
  - presentation-only forward returns the same presentation outputs as full forward on the same input
- [x] Phase 3: refactor focused diagnostics to use the standalone affinity path
  - update `scripts/focused_binding_probe.py` to train affinity-only on binding rows
  - optimize only the affinity-relevant parameters plus shared trunk
  - log probe-support metadata so fit-supported vs generalization-only peptides stay explicit
- [x] Phase 3 verification
  - focused affinity-only diagnostic runs end to end
  - `SLLQHLIGL` is reported as a generalization probe
  - at least one quantitatively supervised A0201/A2402 peptide family is reported alongside it
- [ ] Phase 4: sanity check affinity behavior
  - run a short affinity-only sanity check on the focused A0201/A2402 subset
  - inspect whether the supervised peptide probes separate cleanly and whether `SLLQHLIGL` generalizes in the correct direction

## Review

- Rationale:
  - the current model already has the right ingredients, but the task boundaries are implicit and hard to test
  - modular heads make it possible to separate “architecture failure” from “wrong supervision mixture”
  - the key debugging requirement is a true affinity-only path, because `SLLQHLIGL` has no direct quantitative binding supervision for `A*02:01` vs `A*24:02`
- Progress:
  - added explicit `AffinityPredictor`, `ClassProcessingPredictor`, and `ClassPresentationPredictor` modules in `models/presto_modules.py`
  - kept `Presto.forward()` numerically aligned by routing processing, affinity, and presentation outputs through those modules
  - added compatibility aliases plus checkpoint key remapping so old attribute names and saved checkpoints still load
  - added `forward_affinity_only(...)` and `forward_presentation_only(...)`
  - updated `scripts/focused_binding_probe.py` to use an affinity-only censor-aware loss instead of the full multitask trainer
- Verification:
  - `pytest -q tests/test_presto.py tests/test_checkpointing.py tests/test_train_synthetic.py tests/test_train_iedb.py` -> `115 passed`
  - local smoke:
    - `python -m presto.scripts.focused_binding_probe --data-dir data --out-dir artifacts/focused_binding_probe_smoke --alleles 'HLA-A*02:01,HLA-A*24:02' --measurement-profile direct_affinity_only --epochs 1 --batch-size 128 --max-records 512 --synthetic-negatives --negative-ratio 0.5`
    - completed end to end
    - `SLLQHLIGL` probe stayed correct-sign but nearly tied:
      - `A*02:01 ≈ 189.17 nM`
      - `A*24:02 ≈ 189.20 nM`
  - Modal focused runs launched:
    - `ap-lEYlh8Sf0MOr0lEMZmacmH` direct-affinity, no synthetic negatives
    - `ap-aPSBVsmXZX1yN1RTXjbfh4` numeric affinity profile with synthetic negatives
  - Modal affinity sanity findings:
    - direct-only focused run (`direct_affinity_only`, no synthetic negatives, `10005` rows, 10 epochs on Modal GPU):
      - `SLLQHLIGL` finished correct-sign but with a negligible gap:
        - epoch 10: `A*02:01 ≈ 168.94 nM`
        - epoch 10: `A*24:02 ≈ 169.51 nM`
      - this run did not learn strong peptide-specific allele discrimination reliably:
        - `FLRYLLFGI` is strongly A0201-favored in the real rows (`~2.49 nM` vs `~8249 nM`) but the model ended nearly tied / slightly wrong-sign
        - `NFLIKFLLI` is A2402-favored in the real rows (`~62.4 nM` vs `~307011.9 nM`) but the model ended wrong-sign
    - numeric+synth focused run (`numeric_no_qualitative`, synthetic negatives on, `38728` rows):
      - early trajectory is materially better on the key probe:
        - epoch 1: `SLLQHLIGL` `A0201 ≈ 5233 nM`, `A2402 ≈ 7052 nM`
        - epoch 2: `SLLQHLIGL` `A0201 ≈ 39.94 nM`, `A2402 ≈ 41.90 nM`
        - epoch 3: `SLLQHLIGL` `A0201 ≈ 20.74 nM`, `A2402 ≈ 25.06 nM`
      - `FLRYLLFGI` also stays correct-sign by epoch 3
      - caveat: synthetic negatives can distort under-supported probe families, so this is not a free lunch
- Current judgment:
  - the modular affinity refactor is successful as a debugging tool and training contract
  - the standalone affinity path is numerically healthy
  - direct quantitative-only A0201/A2402 training is still too weak to learn robust allele-specific anchor preferences
  - adding synthetic weak negatives helps `SLLQHLIGL` generalization quickly, but needs tighter control to avoid over-imposing incorrect pair structure on sparsely supported peptides

# Focused Binding Experiment Corrections (2026-03-08)

## Spec

- Goal: make the focused `HLA-A*02:01` vs `HLA-A*24:02` binding experiment measure peptide-specific binding learning cleanly before touching the full architecture again.
- Problems to fix:
  - current `--max-per-allele` balancing is raw-row downsampling and can discard the paired peptide families that actually teach allele discrimination
  - current focused train/val split is row-random after augmentation, which leaks peptide families across splits
  - current class-I anchor-opposite synthetic negatives are wired into the global augmentation helper instead of being an explicit focused-experiment choice
- Constraints:
  - preserve shared peptide families across the target alleles when balancing
  - split real records by peptide before synthetic augmentation
  - keep anchor-aware synthetic negatives opt-in for the focused experiment, not silently global

## Execution order

- [x] Phase 1: fix focused allele balancing
  - replace raw row capping with peptide-family-aware balancing
  - preserve at least one representative row per shared peptide family for each target allele
  - fill remaining capacity with stratified sampling over assay/affinity bins
  - emit richer `balance_stats` including shared-peptide retention
- [x] Phase 2: fix focused train/val split
  - split real records by peptide before synthetic augmentation
  - keep validation real-only so synthetic negatives do not contaminate the diagnostic split
  - log split stats in the summary artifact
- [x] Phase 3: scope anchor-aware negatives correctly
  - make class-I anchor-aware scrambling an explicit augmentation strategy parameter
  - default the global training helper to no anchor-opposite forcing
  - expose the strategy only in the focused probe script for now
- [x] Phase 4: verify locally
  - add/adjust unit tests for peptide-family-aware balancing, peptide-group split, and explicit anchor strategy
  - run targeted pytest for focused probe + binding augmentation + train scripts
- [ ] Phase 5: rerun focused Modal diagnostics
  - run balanced direct-only A0201/A2402 affinity-only training
  - run balanced numeric+synth affinity-only training with explicit anchor-aware negatives
  - evaluate at least:
    - `SLLQHLIGL` as generalization probe
    - `FLRYLLFGI` as A0201-supported probe
    - `NFLIKFLLI` as A2402-supported probe

## Review

- Intended decision rule:
  - if balanced direct-only still fails on the fit-supported probes, the next fix should be in the binding objective or representation
  - if balanced direct-only improves materially, then the previous experiment was mostly data-contract noise rather than model failure
- Implemented corrections:
  - `scripts/focused_binding_probe.py` now does peptide-family-aware allele balancing instead of raw row capping.
  - real records are split by peptide before any augmentation.
  - synthetic negatives are train-only; validation stays real-only by design.
  - the focused script now fails fast if either target allele disappears after source/measurement filtering.
  - focused summaries now include split and balance diagnostics plus post-filter allele counts.
- Verification:
  - `pytest -q tests/test_focused_probe.py tests/test_train_iedb.py` -> `61 passed`
  - local smoke:
    - `python -m presto.scripts.focused_binding_probe --data-dir data --out-dir artifacts/focused_binding_probe_smoke3 --alleles 'HLA-A*02:01,HLA-A*24:02' --measurement-profile direct_affinity_only --epochs 1 --batch-size 128 --max-records 512 --max-per-allele 0 --synthetic-negatives --class-i-anchor-strategy property_opposite --negative-ratio 0.5`
    - setup emitted balanced real rows after filtering: `22` A0201 / `22` A2402
    - split emitted real-only validation: `train_rows=54`, `val_rows=8`, summary `synthetic_stats.val = {"added": 0, "reason": "validation_real_only"}`

# Focused Affinity Objective Parity (2026-03-08)

## Spec

- Goal: make the focused affinity-only diagnostic use the same allele-discrimination pressure as the main binding trainer, so A0201/A2402 subset runs are not underconstrained by construction.
- Evidence:
  - balanced direct-only Modal run (`a0201-a2402-direct-balanced-20260308a`) still ends wrong-sign on fit-supported probes (`FLRYLLFGI`, `NFLIKFLLI`) and on the generalization probe (`SLLQHLIGL`)
  - the focused script currently trains only absolute censor-aware affinity losses and omits the same-peptide/different-allele ranking loss already present in the main trainer
- Constraints:
  - keep the focused path lightweight and affinity-only
  - do not add new speculative objectives before restoring parity with the existing main binding contract

## Execution order

- [ ] Phase 1: add binding contrastive parity to the focused affinity loss
  - reuse the same-peptide/different-allele ranking logic and defaults as the main training path
  - surface the ranking hyperparameters in `scripts/focused_binding_probe.py`
- [ ] Phase 2: verify locally
  - add/update targeted tests for the focused loss config path
  - run focused smoke after the loss change
- [ ] Phase 3: rerun focused Modal diagnostics
  - balanced direct-only with contrastive ranking enabled
  - balanced numeric+synth with contrastive ranking enabled
  - compare against `a0201-a2402-direct-balanced-20260308a` and `a0201-a2402-numeric-synth-balanced-20260308a`

## Review

- Current verdict before this fix:
  - the balanced data contract is better, but the focused trainer is still weaker than the main binding path
  - direct-only training is therefore not yet a fair architectural test
- Verification:
  - `pytest -q tests/test_focused_probe.py tests/test_train_iedb.py` -> `62 passed`
  - corrected focused Modal runs:
    - direct-only + allele-ranking parity: `a0201-a2402-direct-balanced-contrastive-20260308b`
    - numeric+synth + allele-ranking parity: `a0201-a2402-numeric-synth-balanced-contrastive-20260308b`
- Result:
  - restoring same-peptide / different-allele ranking into the focused trainer did not help
  - on the direct-only run it made the wrong-sign gaps materially worse:
    - `FLRYLLFGI`: `A24 - A02 ≈ -312 nM`
    - `NFLIKFLLI`: `A24 - A02 ≈ -309 nM`
    - `SLLQHLIGL`: `A24 - A02 ≈ -224 nM`
  - interpretation: cross-allele ranking alone amplifies the corpus-level allele prior instead of peptide specificity

# Focused Peptide-Specific Ranking (2026-03-08)

## Spec

- Goal: force the focused affinity predictor to learn peptide specificity within each allele, instead of converging on a mostly global A24-over-A02 prior.
- Evidence:
  - balanced direct-only + same-peptide allele contrastive still ends wrong-sign on all tracked probes
  - adding only same-peptide/different-allele ranking makes the wrong-sign gap larger, which means the loss is amplifying the shared-peptide corpus prior instead of anchor-specific peptide effects
- Constraints:
  - implement this in the focused affinity path first, not the full trainer
  - keep the existing same-peptide/different-allele loss, but complement it with a within-allele / different-peptide ranking loss
  - if this works on the focused A0201/A2402 runs, then port the objective to the full architecture

## Execution order

# Minimal Affinity Baseline + Direct Affinity Input Repair (2026-03-08)

## Spec

- Goal: determine whether the A0201/A2402 exact-IC50 slice is learnable with a minimal model and, if so, repair the main Presto affinity path to expose the same information.
- Evidence collected:
  - exact paired IC50 signal is sparse but real (`366` paired peptides, `151` with `>=1.0` log10 gap)
  - motif frequencies match expected anchor preferences for both alleles
  - direct Presto affinity runs still predict near ties
  - a tiny peptide+allele baseline learns the expected direction on real IC50 data, while an allele-only baseline does not
- Likely misspecification:
  - the direct affinity probe is fed from `binding_affinity_readout_proj(interaction_vec)` only
  - this omits the explicit peptide and raw groove/MHC summaries that the simple baseline relies on

## Execution order

- [ ] Phase 1: record the minimal baseline result
  - capture the allele-only vs peptide+allele baseline finding in the review log
  - state clearly that the data are learnable and the current affinity path is under-specified
- [ ] Phase 2: repair the direct affinity input path
  - build `binding_affinity_vec` from `interaction_vec + pep_vec + mhc_a_vec + mhc_b_vec + groove_vec`
  - keep output names/contracts stable
  - keep binding stability on the old interaction-only path unless evidence says otherwise
- [ ] Phase 3: verify numerics
  - run focused unit tests
  - run a local forward/backward smoke on the IC50-focused subset
- [ ] Phase 4: rerun minimal focused diagnostics
  - rerun A0201/A2402 IC50-only `probe_only` runs on Modal
  - compare against the near-tie prior runs
- [ ] Phase 5: switch the focused experiment to the real IC50 contract
  - add strict per-batch allele balancing for the two-allele focused trainer
  - use all exact A0201/A2402 IC50 rows, not row-capped subsets
  - add an `IC50_nM`-only focused loss mode so the real assay output is the primary target
  - rerun the focused Modal experiment on the full exact IC50 slice

## Review

- Minimal baseline result:
  - `allele_only` cannot learn peptide-specific ordering and predicts the same value for every peptide per allele
  - `pep_plus_allele` does learn the expected directions on real IC50 data:
    - unclipped:
      - `SLLQHLIGL`: `A0201 ~177.7 nM`, `A2402 ~2767.7 nM`
      - `FLRYLLFGI`: `A0201 ~43.3 nM`, `A2402 ~644.4 nM`
      - `NFLIKFLLI`: `A0201 ~2312.5 nM`, `A2402 ~284.3 nM`
  - conclusion: the dataset and target scaling are not fundamentally broken
  - implication: the current Presto direct affinity path is hiding or smoothing away useful peptide+allele information
- Implementation:
  - patched `models/presto.py` so the direct affinity probe now consumes
    `interaction_vec + pep_vec + mhc_a_vec + mhc_b_vec + groove_vec`
    instead of `interaction_vec` alone
  - added `--qualifier-filter` to `scripts/focused_binding_probe.py` so the
    focused Presto run can match the exact-only baseline contract
- Verification:
  - `pytest -q tests/test_focused_probe.py tests/test_presto.py tests/test_train_iedb.py` -> `114 passed`
  - target-path audit:
    - raw exact `IC50` values arrive in `bind_target` unchanged
    - qualifiers arrive in `bind_qual` unchanged
    - normalization is correct log10(nM) with the current 50k ceiling
  - local exact-only focused run after the affinity-input repair:
    - rows after filter/balance: `141` A0201, `141` A2402
    - epoch 5 `probe_kd_nM`:
      - `SLLQHLIGL`: `A0201 ~2789.3`, `A2402 ~2827.7`
      - `TNFLIKFLL`: `A0201 ~2760.3`, `A2402 ~2798.0`
    - this is still a small gap, but it is a real move away from the previous near-tie/wrong-sign behavior
  - Modal runs launched:
    - `a0201-a2402-ic50-exact-probe-only-20260308g`
    - `a0201-a2402-ic50-exact-probe-peptide-rank-20260308g`

# Focused IC50 Improvement Plan (2026-03-08)

## Spec

- Goal: move the focused binding model from "correct sign, weak separation" toward realistic quantitative allele discrimination, then scale outward without losing interpretability.
- Current state:
  - best focused run trains on all exact A0201/A2402 `IC50` rows with strict per-batch allele balance and no synthetics
  - it now gets the right directions for `SLLQHLIGL`, `FLRYLLFGI`, and `NFLIKFLLI`
  - however, the quantitative gap is still too small for some probes, especially the A2402-weak generalization case
- Key architectural fact:
  - the model consumes groove segments, not learned allele-ID embeddings
  - `primary_allele` is currently used for sampling / diagnostics, not as a learned embedding input

## Hypotheses to test in order

- [ ] H1: the model is now optimization-limited, not data-contract-limited
  - evidence needed: stable focused `IC50_nM` training over multiple seeds with the new exact-only, all-rows, strict-balance contract
- [ ] H2: two-allele training is too narrow to force general groove/anchor learning
  - evidence needed: a small multi-allele class-I panel improves held-out peptide discrimination
- [ ] H3: synthetic negatives and cross-allele ranking help only after the exact-assay baseline is already strong
  - evidence needed: one-at-a-time ablations improve quantitative fit without collapsing fit-supported probes
- [ ] H4: remaining under-separation is due to an overly smooth affinity trunk/readout, not parsing or labels
  - evidence needed: the exact-assay baseline plateaus despite clean data and balanced batching

## Execution order

- [ ] Phase 1: lock the clean baseline
  - patch focused probe artifacts to log `IC50_nM` directly, not only `KD_nM`
  - rerun the exact all-rows A0201/A2402 `IC50_nM` experiment once more for confirmation
  - evaluate:
    - `SLLQHLIGL`
    - `FLRYLLFGI`
    - `NFLIKFLLI`
  - success criterion:
    - correct direction on all three under the real `IC50_nM` output

- [ ] Phase 2: seed stability and calibration
  - rerun the same focused exact-IC50 experiment with 3 seeds
  - report median and spread for probe predictions and validation loss
  - inspect whether the 50k clip is hiding useful gradient on weak binders
  - ablate:
    - `max_affinity_nM = 50k`
    - `max_affinity_nM = 500k`
    - unclipped exact values in the focused path

- [ ] Phase 3: expand to a small multi-allele panel
  - keep exact `IC50` only, no synthetics, no ranking losses initially
  - candidate panel: abundant, motif-distinct class-I alleles with usable exact IC50 support
  - require strict per-batch balancing across alleles
  - primary purpose:
    - test whether groove-based learning generalizes beyond the two-allele pair
    - reduce the chance the model is just learning a narrow A02-vs-A24 separator

- [ ] Phase 4: add one extra pressure at a time
  - only after Phase 3 baseline is stable
  - ablation order:
    1. same-allele / different-peptide ranking
    2. carefully scoped synthetic negatives
    3. same-peptide / different-allele ranking, only if the prior two help
  - never combine new pressures before testing them individually

- [ ] Phase 5: synthetic negatives, but only conservative ones
  - keep validation real-only
  - introduce only after exact-assay baseline is clearly working
  - start with:
    - anchor-broken decoys from strong exact binders
  - avoid broad random-scramble synthetics until exact-fit behavior is strong

- [ ] Phase 6: architecture escalation only if the cleaner training path still plateaus
  - make the affinity head consume more explicit peptide-to-groove interaction structure
  - possible options:
    - pocket-aware peptide/groove readout
    - explicit anchor-position interaction features
    - less smooth pooling inside the affinity trunk

- [ ] Phase 7: scale back toward unified Presto
  - once focused affinity is stable:
    - add more alleles
    - add stability
    - add processing
    - add presentation
    - add immunogenicity last
  - introduce one component at a time and verify it does not damage affinity

## Review

- Current recommendation:
  - yes, add more alleles, but only after the exact-assay A0201/A2402 baseline is stable
  - yes, test synthetic negatives and contrastive terms one at a time
  - no, do not jump back to full unified training yet
- detailed staged plan:
  - see [tasks/focused_affinity_improvement_plan.md](/Users/iskander/code/presto/tasks/focused_affinity_improvement_plan.md)
- Why more alleles help:
  - with only two alleles, the model can still solve the task with a narrow separator
  - a small motif-diverse panel is a better test of whether groove-segment learning is actually working
- Why one-at-a-time additions matter:
  - same-peptide cross-allele ranking was previously harmful
  - synthetic negatives previously improved some probes but distorted others
  - the only way to attribute improvement cleanly is single-factor ablation

- [ ] Phase 1: add within-allele peptide ranking to the focused affinity loss
  - collect same-allele / different-peptide pairs with sufficient target gap
  - cap pair counts and log support metrics separately from the allele-ranking loss
- [ ] Phase 2: verify locally
  - add focused tests for the new pair collector
  - run a short focused smoke
- [ ] Phase 3: rerun focused Modal diagnostics
  - direct-only + allele ranking + peptide ranking
  - numeric+synth + allele ranking + peptide ranking
  - compare against the previous `20260308a` and `20260308b` runs

## Review

- Current verdict before this fix:
  - balanced direct-only without ranking was weak and wrong-sign
  - balanced direct-only with same-peptide allele ranking became more wrong-sign
  - that pattern strongly suggests missing peptide-specific pressure, not a dead encoder
- Verification:
  - `pytest -q tests/test_focused_probe.py tests/test_train_iedb.py` -> `63 passed`
  - local focused smoke (`artifacts/focused_binding_probe_smoke5`) showed the new loss is active on realistic batches:
    - `out_binding_same_allele_rankable_pairs = 9558`
    - `out_binding_same_allele_pairs_used = 128`
    - same-peptide cross-allele pairs remained sparse (`5` used)
- Modal result:
  - direct-only + allele-ranking + peptide-ranking: `a0201-a2402-direct-balanced-peptide-rank-20260308c`
  - numeric+synth + allele-ranking + peptide-ranking: `a0201-a2402-numeric-synth-balanced-peptide-rank-20260308c`
  - within-allele peptide ranking helped relative to allele-ranking alone, but not enough:
    - `FLRYLLFGI`: wrong-sign gap improved from `-312 nM` to `-46 nM`
    - `NFLIKFLLI`: wrong-sign gap improved from `-309 nM` to `-52 nM`
    - `SLLQHLIGL`: still wrong-sign at `-59 nM`
  - interpretation: peptide-specific pressure is the right direction, but the same-peptide allele-ranking loss is still fighting it

# Minimal Binding Affinity Debug (2026-03-08)

## Spec

- Goal: make the smallest real binding-affinity-only A0201/A2402 experiment work before scaling back up.
- Principle:
  - minimize assumptions
  - keep only real binding-affinity data first
  - keep the dataset balanced between alleles
  - trace gradients and losses explicitly
  - add complexity back stepwise only after the simpler stage works
- Questions to answer:
  - is the failure caused by mixed assay supervision (`KD` / `IC50` / `EC50`)?
  - is the failure caused by using the full kinetic output path instead of the direct affinity head?
  - is the failure caused by the pairwise objectives overpowering the regression objective?
  - what is the smallest dataset slice on which the affinity predictor actually learns peptide-specific allele preferences?

## Execution order

- [ ] Phase 1: inspect the real A0201/A2402 binding corpus in the exact focused path
  - quantify counts by assay type, qualifier, shared-peptide family size, and replicate support
  - identify same-assay paired subsets (`IC50`-only, `KD`-only, `EC50`-only, pooled direct)
  - identify high-support fit peptides instead of relying only on sparse probes
- [ ] Phase 2: simplify the focused trainer
  - add explicit modes for:
    - direct affinity probe head only
    - full binding path only
    - combined
  - allow assay-type filtering in the focused script
  - log per-loss magnitudes and gradient norms for trunk vs affinity head
- [ ] Phase 3: run minimal ablations on Modal
  - balanced `IC50`-only, real data, direct affinity head only
  - balanced pooled direct (`KD/IC50/EC50`), real data, direct affinity head only
  - balanced pooled direct, real data, direct affinity head only + peptide ranking
  - only if needed: full binding path on the same slices
- [ ] Phase 4: decide the winning minimal contract
  - if the direct affinity head works on a minimal real slice, port that contract upward
  - if it does not, inspect gradient flow / representation path before adding more data or tasks
- [ ] Phase 5: scale back up stepwise
  - add more alleles
  - then stability
  - then processing/presentation
  - stop and diagnose at the first regression

## Review

- Current working hypothesis:
  - the model is not learning `A*24:02` preferences cleanly because the current focused objective still mixes too much:
    - mixed assay semantics
    - full kinetic path plus direct affinity path
    - ranking objectives that can reinforce allele priors
  - the next clean test is a real-data-only, balanced, direct-affinity-head-only experiment on the smallest same-assay slice with enough paired peptides
- Next loop:
  - audit exact paired `IC50` gap distribution on the shared-peptide slice
  - inspect whether trained A0201 vs A2402 representations are nearly identical at the binding-head input
  - run a tiny overfit experiment on the strongest paired peptides to determine whether the direct affinity path can learn peptide-specific allele separation at all

# Binding Training Dynamics Recovery (2026-03-07)

## Spec

- Goal: make the post-refactor pMHC stack learn binding and presentation quickly enough to show clear allele discrimination on short diagnostics, then validate on a 1-epoch Modal run before any longer training.
- Primary probe: `SLLQHLIGL` should separate in the correct direction for `HLA-A*02:01` vs `HLA-A*24:02`, with the gap widening rather than collapsing during early training.
- Constraints:
  - keep the groove-native MHC representation and receptor-free canonical path
  - run training and focused diagnostics on Modal rather than on the local laptop unless the task is a sub-minute CPU check
  - prefer fixes that improve the real end-to-end objective before adding new pretraining subsystems
  - do not trust head-capped corpus slices for probe diagnostics; use reservoir sampling or explicitly constructed probe-supporting subsets
  - do not claim training dynamics from Modal until the bf16 indexed-write bug is fixed or AMP is disabled
  - preserve allele, MHC class, and host-species diversity within each batch even when using a curriculum or task-biased batch construction
  - distinguish fitting probes from generalization probes: verify whether the probe peptide has direct quantitative binding supervision before using it to judge the binding head

## Current evidence

- Corrected local reservoir diagnostics show the model is not dead:
  - 30-batch run: `A0201 KD≈762.7 nM`, `A2402 KD≈795.7 nM`
  - 100-batch run: `A0201 KD≈689.7 nM`, `A2402 KD≈755.3 nM`
  - the sign is correct and the gap widens with more updates, but separation remains weak
- Earlier wrong-sign probe results were invalid because `head` capping removed `A*24:02` binding/elution support entirely from the diagnostic slice.
- The detached Modal reservoir diagnostic (`ap-6tjbpNx2OTXldvGAfOvcXZ`) did not complete an epoch:
  - it died at batch `0` on CUDA bf16 with an indexed-write dtype mismatch
  - there is no usable remote loss curve or probe trajectory yet
- Current code-level bottlenecks worth acting on:
  - `interaction_vec -> BindingModule -> {log_koff, log_kon_intrinsic, log_kon_chaperone}` is a narrow kinetic bottleneck
  - the direct `binding_affinity_probe_kd` bypass exists but has `base_weight=0.3`
  - `sample_weighted` supervised aggregation amplifies large-support tasks even with balanced batching
  - `BindingModule` still uses hard clamps while assay heads already use smooth bounds
  - there is no within-batch allele-discrimination/ranking loss for binding
- Current code-level hypotheses that are not primary blockers:
  - input MHC resolution/tokenization for `A*02:01` vs `A*24:02` is working
  - the multi-query interaction architecture can overfit a two-sample allele-discrimination toy
  - blindly reducing `tcr_evidence` and MHC augmentation did not improve the short local diagnostic
  - a strong MHC-attention sparsity prior made the small discrimination toy worse, not better

## Execution order

- [ ] Phase A: instrumentation and numeric unblock
  - add explicit diagnostics for per-batch supervised support by task, effective supervised task weights after aggregation, and binding clamp saturation rates
  - add a small same-peptide/different-allele pair counter so we know whether the batch actually supports allele-ranking losses
  - audit activation functions and saturation points in the binding/presentation path, especially `tanh` and hard clamp usage
  - fix the remaining CUDA bf16 indexed-write path or run the next Modal diagnostic with AMP disabled to get a real trajectory immediately
- [ ] Phase A verification
  - one local diagnostic run emits batch-composition metrics and clamp-saturation metrics
  - one Modal 1-epoch diagnostic completes far enough to produce epoch/probe outputs
- [ ] Phase B: low-risk binding optimization fixes
  - raise `binding_affinity_probe` weight from `0.3` to `1.0`
  - switch diagnostic/binding-focused training from `sample_weighted` to `task_mean`
  - replace hard clamps in `BindingModule` with the existing smooth bound functions used by assay heads
  - add a direct logging path for agreement/divergence between `binding_affinity_probe_kd` and kinetic-derived KD
- [ ] Phase B verification
  - short local reservoir runs improve the `A0201` vs `A2402` gap faster than the current baseline
  - no exploding or NaN kinetics under CPU fp32 and CUDA bf16/fp32
- [ ] Phase C: explicit allele-discrimination objective
  - add a same-peptide/different-allele ranking loss for binding within a batch
  - restrict it to pairs with usable binding supervision so unlabeled comparisons do not dominate
  - log pair counts and loss contribution separately from the main binding losses
- [ ] Phase C.1: pair-aware binding batch construction
  - extend the balanced sampler so each binding-heavy batch reserves a small subquota for quantitative peptide families with multi-allele support
  - prefer drawing rankable partner examples from already-seeded peptide families before falling back to generic binding draws
  - keep allele, MHC class, and species diversity scoring active for those family draws instead of turning them into a monoculture
- [ ] Phase C verification
  - the ranking loss is active on real batches
  - the probe gap widens earlier than the Phase B-only baseline
- [ ] Phase D: curriculum and batch-composition tuning
  - bias early training more strongly toward binding, kinetics, stability, and elution while keeping auxiliary tasks present but not dominant
  - maintain within-batch diversity across allele, MHC class, and species as a hard sampler goal, not just a corpus-level weighting preference
  - if needed, add a short warmup schedule for existing MHC-only auxiliary heads (species/class/chain/domain) rather than a separate pretrain-and-merge pipeline
  - if needed, add a peptide-origin warmup only after binding-focused fixes are measured
- [ ] Phase D verification
  - early-epoch probe separation and binding validation improve without harming presentation/elution trends
- [ ] Phase E: full 1-epoch Modal diagnosis and critique
  - run one full-epoch Modal diagnostic on the best Phase D config
  - analyze trajectory, gradients, latent statistics, task balance, probe outputs, and MHC-specific separation
  - decide whether the model is strong enough for a long run or whether another training-dynamics revision is needed
- [ ] Phase F: Modal-only focused binding diagnostics
  - add a dedicated Modal entrypoint for allele-panel binding-only diagnostics using `load_binding_records_for_alleles_from_merged_tsv(...)`
  - support strict quantitative-only A0201/A2402 runs with configurable synthetic-negative enablement
  - emit compact per-epoch probe summaries plus artifact files in the checkpoints volume
  - keep `SLLQHLIGL` in the report, but also track at least one peptide family with direct quantitative A0201/A2402 supervision
- [ ] Phase F verification
  - one strict A0201/A2402 binding-only run completes on Modal
  - one synthetic-augmented variant completes on Modal
  - result summary explicitly separates `fit-supported` probes from `generalization-only` probes

## Review

- External diagnosis synthesis:
  - correct and worth acting on:
    - binding bottleneck through three scalar kinetics latents
    - loss dilution from `sample_weighted`
    - missing allele-discrimination objective
    - hard clamps in `BindingModule`
    - raw corpus imbalance against binding
  - real but not first-order for the `SLLQHLIGL` probe:
    - unresolved-MHC filtering
    - groove fallback degradation
  - not supported as primary explanations by the current evidence:
    - tokenization/resolution bug for the probe alleles
    - architecture being incapable of allele discrimination
    - auxiliary-task removal as the first fix
- Pretraining assessment:
  - full standalone pretraining on MHC species/class or peptide species-of-origin is not the first move
  - the model already reads enough MHC signal to get the sign right once sampling is corrected
  - if end-to-end binding still learns too slowly after Phases A-C, a short warmup curriculum using existing auxiliary heads is a cleaner next step than building separate subnetworks and merging weights
- Activation-path assessment:
  - re-audit on 2026-03-07 shows no remaining `tanh` on the active canonical model path
  - current bounded nonlinearities on the pMHC path are:
    - smooth lower/upper/range bounds in binding/assay heads
    - `softsign` on the assay-bias residual in `models/presto.py`
    - probability/denominator safety clamps around softmax-like normalizations and `logit`
  - the main remaining gradient-flow risk is now missing pair structure in batches, not a hidden `tanh`
  - latest diagnostic update:
    - pair-aware binding batching is now active on real canary batches
    - trusted canary with probe-family bootstrap reached:
      - `batch_support_binding ≈ 49`
      - `out_binding_same_peptide_rankable_pairs ≈ 12.6`
      - `out_binding_contrastive_pred_gap_mean ≈ 0.23`
      - `out_binding_contrastive_required_gap_mean ≈ 1.57`
      - `out_binding_probe_core_kd_l1_mean ≈ 1.30`
    - despite that, `SLLQHLIGL` still goes the wrong way for `A*02:01` vs `A*24:02`
    - 3-epoch trusted canary showed stable optimization but continued wrong-sign probe drift
    - strongest remaining hypothesis: the model is still too MHC-prior-dominant and needs stronger peptide-specific discrimination pressure, not more generic allele-pair supervision
- Probe semantics update:
  - the focused A0201/A2402 binding subset already recovered the correct `SLLQHLIGL` sign once the task was concentrated
  - however, `SLLQHLIGL` may not have direct quantitative binding supervision in the merged corpus
  - if confirmed, it must be treated as a generalization probe for peptide-anchor learning, not as a memorization target

# Integrated MHC Processing + Receptor Removal (2026-03-06)

## Spec

- Goal: implement the new groove-centric MHC representation and remove receptor sequences from canonical Presto without causing backwards progress across the recently refactored learning architecture.
- Canonical planning inputs:
  - `tasks/mhc_processing_plan.md`
  - `tasks/receptor_removal_plan.md`
  - `tasks/tcr_evidence_spec.md`
- Design constraints from user clarifications:
  - keep `recognition` as the canonical repertoire-level latent upstream of `immunogenicity`
  - remove TCR/BCR sequences as model inputs and canonical training features
  - keep a pMHC-only `tcr_evidence` output family derived from curated receptor databases
  - do not couple `tcr_evidence` to inference-time assay/context embeddings
  - stage interface changes so the same loader/collate/model surfaces are not churned twice

## Integrated execution order

- [x] Phase 0: baseline current pMHC-only training path with a short no-AMP run and record output keys, task composition, and minibatch behavior.
- [x] Phase 1: implement the groove extractor and augmented MHC index additively without changing the runtime sample/batch contract yet.
- [x] Phase 1 verification: add parser/index tests and prove groove extraction stats on representative reference alleles and failure modes.
- [x] Phase 2: add pMHC-only TCR-evidence record parsing and metadata preservation in VDJdb/McPAS/cross-source code, still without changing the model API yet.
- [x] Phase 2 verification: audit counts for `tcr_evidence` and selected method bins from live loaders, and prove canonical source summaries can expose those records without receptor sequences.
- [ ] Phase 3: finish the unified sample/batch contract rewrite in `data/loaders.py` and `data/collate.py`:
  - groove-half MHC inputs are already live
  - add `tcr_evidence` targets/masks
  - remove receptor sequences and chain auxiliary labels/tensors from canonical `PrestoSample` / `PrestoBatch`
- [ ] Phase 3 verification: `PrestoSample` / `PrestoBatch` contain only pMHC inputs, assay context, and pMHC-level targets; no `tcr_*` or receptor-chain tensors remain.
- [ ] Phase 4: finish the canonical `models/presto.py` surgery for the receptor-free forward path:
  - groove-half segment semantics are already live
  - remove TCR tower / matcher / chain-head branches entirely
  - add pMHC-only `tcr_evidence` head(s)
- [ ] Phase 4 verification: forward/backward finite on mixed real batches; output contract updated; no `enable_tcr`, `tcr_vec`, `match_logit`, `classify_chain`, or chain outputs remain in canonical `Presto`.
- [ ] Phase 5: update training, predictor, CLI, evaluation, and task registries to consume the new batch/model contract and drop receptor-conditioned entrypoints.
- [ ] Phase 5 verification: canonical training no longer loads or advertises VDJdb/10x receptor sequences, TCR retrieval, or chain classification, but does train/evaluate `tcr_evidence`.
- [ ] Phase 6: run local sanity training on the refactored stack, then run a 1-epoch Modal diagnostic without AMP if needed to bypass the remaining bf16 blocker.
- [ ] Phase 6 review: inspect loss curves, gradients, probe peptides including `SLLQHLIGL`, allele separation (`A*02:01` vs `A*24:02`), batch composition, and latent/output behavior before deciding on a full run.

## Focused fix: groove dispatch + species semantics (2026-03-06)

- [x] Fix `extract_groove()` so class-II dispatch does not silently default to alpha when `chain` is omitted.
- [x] Add explicit class-II chain inference from sequence and return an explicit failure/ambiguity status when inference is not defensible.
- [x] Add regression tests covering omitted-chain class-II alpha, omitted-chain class-II beta, and ambiguous/failed inference paths.
- [x] Audit whether class-II allele-only default pairing is implemented anywhere in the user-facing resolution path and document the exact current gap.
- [x] Separate fine-grained MHC species identity used by parsing/indexing from the coarse species buckets used by network classification.
- [x] Make `mhcgnomes` the required allele parser everywhere relevant and remove remaining heuristic parser fallbacks for class/species normalization.
- [x] Fix the local editable/namespace-package import case so `mhcgnomes` resolution works identically under `python` and `pytest`.
- [x] Verify targeted groove/parser/index tests and summarize the exact behavior change for the user.

## Focused audit: mhcgnomes failing cases (2026-03-06)

- [ ] Enumerate every allele-bearing source in the workspace that should be parseable by `mhcgnomes`.
- [ ] Run a full parse audit over normalized and raw allele strings, keeping source, field, count, and example rows.
- [ ] Cluster failures by pattern so library fixes can be implemented at the parser rule level rather than as one-off aliases.
- [ ] Distinguish true parser gaps from bad/non-allelic data tokens.
- [ ] Summarize exact failure classes and the highest-value fixes for the `mhcgnomes` repo.

## Focused fix: DR alpha defaults (2026-03-06)

- [x] Audit DRB/DRA coverage in the local MHC index and merged data to determine which species actually need beta-only DR default pairing.
- [x] Select native default DRA alleles from the local index for every species where both DRB and DRA are present locally.
- [x] Expose a canonical species-to-default-DRA dictionary in the resolver layer.
- [x] Update loader and predictor chain assembly so class-II DR beta-only inputs become `(DRA, DRB)` instead of `(DRB, empty)`.
- [x] Make loader-side `mhc_b` resolution accept allele names, not only literal amino-acid sequences.
- [x] Verify that the selected default DRA alleles exist in `data/mhc_index.csv` and that class-II DR beta-only samples assemble correctly.

## Focused fix: protein-resolution allele normalization (2026-03-06)

- [x] Make `mhcgnomes`-based protein-resolution normalization the shared contract for user-facing allele names.
- [x] Refactor parsing so compact/raw user inputs can still be parsed without `normalize_allele_name()` recursing back into itself.
- [x] Normalize default DR alpha mappings to compact protein-level names where sequence-unique, while preserving higher resolution for prefixes whose local index entries remain protein-ambiguous at two fields.
- [x] Re-key the canonical DR alpha default map by MHC prefix (`HLA`, `SLA`, `Mamu`, etc.) and keep species-name aliases as a compatibility layer only.
- [x] Add tests covering two-field normalization, suffix preservation, prefix-keyed DR defaults, and index-backed existence checks.
- [x] Verify resolver/index/loader/predictor tests against the new contract and summarize the corpus-level collision findings.

## Review

- `normalize_allele_name()` is now the shared user-facing protein-resolution normalizer:
  - `HLA-DRA*01:01:01:01 -> HLA-DRA*01:01`
  - `HLA-DRA*01:01:01:01N -> HLA-DRA*01:01N`
  - `H2-Kb -> H2-K*b`
  - `A2 -> HLA-A*02`
- Parsing no longer recurses through `normalize_allele_name()`. `parse_allele_name()` now tries a lightly coerced allele token first, then the raw token, which preserves compact input support without circular normalization.
- Canonical DR defaults are now keyed by stable MHC prefixes instead of free-text species names.
- Important corpus finding:
  - blindly collapsing the local index to two-field names is wrong for this corpus
  - audit over `data/mhc_index.csv` found `1,217` cases where two-field collapse merged distinct protein sequences
  - so the index and internal resolver storage keep full distinguishing allele names, while user-facing/default aliases stay compact where that is biologically safe
- Default DR alpha map outcome:
  - most prefixes now use compact two-field names (`HLA-DRA*01:01`, `SLA-DRA*01:01`, `Mamu-DRA*01:01`, etc.)
  - two prefixes retain higher resolution because two-field collapse is protein-ambiguous in the local index:
    - `Chsa -> Chsa-DRA*01:01:01`
    - `Mafa -> Mafa-DRA*01:01:01:01`
- Loader and predictor custom allele-sequence maps now normalize lookup keys, so two-field caller inputs and higher-resolution stored alleles resolve against each other correctly.
- Verification:
  - `python -m py_compile data/allele_resolver.py data/mhc_index.py data/loaders.py inference/predictor.py tests/test_allele_resolver.py tests/test_loaders.py tests/test_predictor.py tests/test_mhc_index.py`
  - `pytest -q tests/test_allele_resolver.py tests/test_loaders.py tests/test_predictor.py tests/test_mhc_index.py tests/test_tasks.py` -> `188 passed`

## Focused fix: two-field alias representative selection (2026-03-06)

- [x] Audit all two-field alias collisions into:
  - nested fragment/full cases where the longest sequence safely dominates
  - ambiguous cases where sequences differ beyond pure subsequence nesting
- [x] Update MHC index alias selection so two-field aliases resolve to the longest representative only in the safe nested case.
- [x] Make ambiguous two-field aliases explicit in the index resolution layer instead of silently picking one record.
- [x] Keep full-resolution index records unchanged; only adjust alias collapse behavior.
- [x] Verify that augmented groove fields for safe two-field aliases come from the chosen longest representative sequence.
- [x] Produce an enumeration of the ambiguous non-subsequence collisions and diagnose whether they reflect null/questionable modifiers, mixed fragments, or true amino-acid differences.

## Review

- Two-field collision audit over `data/mhc_index.csv`:
  - `1,217` total collided two-field groups
  - `1,155` safe nested groups where every shorter sequence is contained in one unique longest sequence
  - `62` ambiguous groups where two-field collapse should not silently choose a representative
- Ambiguous-group breakdown:
  - `52` `non_nested_seq_conflict`
  - `10` `same_length_diff_content`
- Suffix/modifier diagnosis:
  - only `2` ambiguous groups involve any suffix at all, both `N`
  - `60/62` ambiguous groups have no suffix modifiers
  - so these are not mainly `N/Q/PS` annotation issues
- Main causes in the local corpus:
  - mixed completeness records that are not clean subsequences of one longest sequence
  - a small non-human IPD-MHC subset with true same-length amino-acid disagreements inside one two-field family
  - HLA ambiguous cases in this corpus are still mixed-completeness conflicts, not same-length full-protein disagreements
- Runtime behavior now:
  - safe two-field aliases resolve to the longest representative record
  - ambiguous two-field aliases return an explicit unresolved/ambiguous result with candidate metadata
  - full-resolution record keys are unchanged
- Shared lookup behavior:
  - predictor, CLI prediction, and probe-training index sequence lookups now use the same collision-aware alias logic as `resolve_alleles`
- Artifacts:
  - full ambiguous enumeration written to `artifacts/two_field_ambiguous_collisions.tsv`
- Verification:
  - `python -m py_compile data/mhc_index.py inference/predictor.py cli/predict.py scripts/probe_training.py tests/test_mhc_index.py`
  - `pytest -q tests/test_mhc_index.py tests/test_predictor.py tests/test_allele_resolver.py tests/test_loaders.py` -> `145 passed`
  - `pytest -q tests/test_tasks.py tests/test_data_cli.py tests/test_predict_cli.py` -> `70 passed`

## Focused refactor: groove-native MHC runtime path (2026-03-06)

- [x] Replace the current two-field alias policy with a runtime representative policy:
  - nested fragments -> longest representative
  - exact/consistent overlap assemblies with >=100aa overlap -> assembled representative
  - multiple full records with identical extracted groove halves -> deterministic exemplar
  - groove-disagreeing families -> keep two-field alias ambiguous
- [x] Materialize representative metadata for alias resolution so `resolve_alleles()`, predictor lookup, and training all use the same sequence/groove decision.
- [x] Ensure any assembled representative is re-parsed through groove extraction and only accepted when the resulting chain looks structurally valid for its class.
- [x] Switch loader-side MHC preparation from full-chain `(mhc_a, mhc_b)` semantics to groove-half semantics while keeping the existing two-segment tensor interface stable.
- [x] Replace class-I `(alpha, B2M)` runtime inputs with `(alpha1, alpha2)` groove halves and class-II `(alpha, beta)` full-chain inputs with `(alpha1, beta1)` groove halves.
- [x] Update runtime fallback behavior for direct sequences and unknown alleles to use `prepare_mhc_input()` / live groove extraction rather than raw full-chain truncation.
- [x] Reduce collator MHC max length to groove-scale lengths and keep MIL bag collation aligned with the new groove halves.
- [x] Update `Presto` segment embeddings/position embeddings to explicit groove-half semantics and delete the learned groove-bias path that previously downweighted non-groove residues.
- [x] Keep the public forward signature stable (`mhc_a_tok`, `mhc_b_tok`) for now, but make those tensors unambiguously mean `groove_half_1` and `groove_half_2`.
- [x] Update inference and probe-training utilities to resolve and tokenize groove halves from the same runtime representative/index logic.
- [x] Add tests for:
  - overlap assembly rescue on ambiguous two-field families
  - groove-equivalent same-two-field families
  - ambiguous groove-disagreeing families remaining unresolved
  - loader/predictor class-I and class-II groove-half assembly
  - collate/model forward with groove-scale segment lengths
- [x] Run targeted sanity checks:
  - parser/index/predictor/loaders tests
  - model/collate tests
  - a short mini-batch training loop on real data with groove-half inputs

## Staging rationale

- Groove extraction and index augmentation are additive and can be validated in isolation. Doing them first reduces risk and avoids mixing biologic parsing failures with model-contract regressions.
- TCR-evidence schema work is also additive. Parsing/preserving method metadata before the batch/model rewrite prevents a second pass through the data sources.
- The largest API churn is in loader/collate/model contracts. MHC groove migration and receptor-input removal both hit those same interfaces, so they should land together in one coordinated patch, not as two sequential rewrites.
- Predictor/CLI/training cleanup should come only after the data and model contracts are stable; otherwise the same public commands/tests will fail for moving reasons.
- Training diagnostics belong at the end. Running them before the canonical contract is coherent would not answer the user's question about whether the new design works.

## Review targets

- Canonical model after this sequence should be:
  - pMHC and assay-context inputs only
  - groove-half MHC representation
  - `recognition -> immunogenicity` latent path intact
  - no receptor-sequence-conditioned branches
  - optional pMHC-only `tcr_evidence` auxiliary outputs
- Canonical training should use receptor databases only as pMHC evidence supervision, not as receptor-token sources.
- Modal analysis should be interpreted only after the no-AMP/local sanity path is proven and the batch/model contract has stopped changing.

## Review

- Phase 0 baseline completed on a real pMHC-only slice built from raw IEDB head subsets plus index-resolved MHC sequences:
  - loaded records: binding `128`, kinetics `30`, stability `32`, elution `64`, tcell `57`, processing `0`
  - dataset size after resolved-only filtering: `311`
  - MHC resolution on that slice: `28/33` alleles resolved from index, `0` invalid sequences dropped, unresolved filter dropped `2` kinetics rows and `7` tcell rows
  - balanced batch composition on the first three batches was stable and mixed:
    - binding_ic50 `6`
    - binding_kinetics `2`
    - binding_stability `2`
    - elution_ms `3`
    - tcell_response `3`
- Five repeated CPU training steps on one collated balanced batch were finite and improved rapidly:
  - loss trace: `23.81 -> 3.96 -> 3.29 -> 3.20 -> 2.49`
- Current forward path still carries substantial non-canonical baggage:
  - receptor/chain outputs remain in the canonical output dictionary (`mhc_*_type_logits`, `mhc_*_species_logits`, `tcell_context_logits`, compatibility scaffolding, etc.)
  - pMHC-only training works, but the output contract is much broader than the desired post-refactor design
- Interpretation:
  - the current stack is trainable enough to support a before/after comparison
  - the next work should focus on contract cleanup and MHC representation, not emergency numerical stabilization
- Phase 1 groove extraction/index layer completed.
- New additive surfaces:
  - [data/groove.py](/Users/iskander/code/presto/data/groove.py)
  - augmented index support in [data/mhc_index.py](/Users/iskander/code/presto/data/mhc_index.py)
  - CLI wiring in [cli/data.py](/Users/iskander/code/presto/cli/data.py) and [cli/main.py](/Users/iskander/code/presto/cli/main.py)
- Verification:
  - `python -m py_compile data/groove.py data/mhc_index.py cli/data.py cli/main.py tests/test_groove.py tests/test_mhc_index.py tests/test_data_cli.py`
  - `pytest -q tests/test_groove.py tests/test_mhc_index.py tests/test_data_cli.py` -> `49 passed`
- Species-specific audit results from the live index:
  - `Gallus gallus` class I: `27 ok`
  - `Oncorhynchus mykiss`: class I `48 ok`; class II alpha `3 ok`; class II beta `20 ok`, `2 beta1_only_fallback`
  - `Salmo salar`: class I `47 ok`, `1 alpha3_fallback`; class II alpha `18 ok`, `4 fragment_fallback`; class II beta `26 ok`, `16 fragment_fallback`
- Important biological/index observation:
  - `fragment_fallback` is not just a fish edge case. The local index contains many class-II beta groove-domain fragments directly, including large human `DRB1/DQB1/DPB1` slices at ~`79-89 aa`.
  - Accepting those directly is consistent with the project’s groove-fragment policy and avoids misclassifying valid groove-only records as failures.
- Bug caught during verification:
  - a class-II fragment fallback path briefly leaked into the class-I parser on `no_cys_pairs`; fixed before landing the phase.
- Additional non-model validation:
  - added explicit live-index regression tests for `Gaga-BF2*002:01:01` (chicken class I) and `Onmy-DAB*16:01` (trout class-II beta `beta1_only_fallback`) in `tests/test_groove.py`.
  - verified the species-specific counts with the class-II chain chosen from gene semantics rather than the generic `extract_groove()` default:
    - `Gallus gallus`: `BF1 12 ok`, `BF2 15 ok`
    - `Oncorhynchus mykiss`: `UBA 48 ok`, `DAA 3 ok`, `DAB 20 ok + 2 beta1_only_fallback`
    - `Salmo salar`: `UBA 47 ok + 1 alpha3_fallback`, `DAA 18 ok + 4 fragment_fallback`, `DAB 26 ok + 16 fragment_fallback`
  - one earlier ad hoc audit briefly under-counted fish class-II beta because `extract_groove()` defaults class-II dispatch to alpha when no chain is passed; the parser/index pipeline itself is unaffected because it already routes by gene.
- Phase 2 TCR-evidence schema layer completed.
- New additive surfaces:
  - `TcrEvidenceRecord`, `load_vdjdb_tcr_evidence()`, `load_mcpas_tcr_evidence()` in [data/loaders.py](/Users/iskander/code/presto/data/loaders.py)
  - preserved receptor-evidence metadata in [data/cross_source_dedup.py](/Users/iskander/code/presto/data/cross_source_dedup.py)
- Verification:
  - `python -m py_compile data/groove.py data/mhc_index.py data/loaders.py data/cross_source_dedup.py tests/test_groove.py tests/test_mhc_index.py tests/test_data_cli.py tests/test_loaders.py tests/test_cross_source_dedup.py`
  - `pytest -q tests/test_groove.py tests/test_mhc_index.py tests/test_data_cli.py tests/test_loaders.py tests/test_cross_source_dedup.py` -> `94 passed`
- Phase 2 notes:
  - VDJdb method bins are now derived from both `method.identification` and `method.verification`, which is necessary to recover `target_cell_functional` labels from rows where the identification method is only multimer-based.
  - per-assay cross-source CSVs now preserve the new receptor-evidence metadata columns instead of silently dropping them during serialization.
- Groove-native runtime path completed across index resolution, loader/collate, model embeddings, predictor, and training utilities.
- Alias-resolution behavior now distinguishes:
  - `nested_longest_unique`
  - `assembled_overlap`
  - `groove_equivalent_exemplar`
  - explicit unresolved ambiguous families
- `resolve_alleles()` now reports the concrete representative full allele in `resolved`, while preserving alias-level metadata in `representative_allele` / `representative_policy`.
- Runtime MHC contract is now:
  - class I -> `(alpha1_groove, alpha2_groove)`
  - class II -> `(alpha1_groove, beta1_groove)`
  - public tensor names remain `mhc_a_tok` / `mhc_b_tok`
- Collation and model input scale changed from full-chain MHC lengths to groove-scale lengths:
  - collator default `max_mhc_len=120`
  - `Presto` positional embeddings are now groove-half specific
  - legacy groove-bias masking over non-groove residues was removed
- Verification:
  - `python -m py_compile data/mhc_index.py data/loaders.py inference/predictor.py data/collate.py models/presto.py scripts/train_synthetic.py scripts/train_iedb.py tests/test_loaders.py tests/test_predictor.py tests/test_presto.py`
  - `pytest -q tests/test_mhc_index.py tests/test_loaders.py tests/test_predictor.py tests/test_presto.py tests/test_train_iedb.py tests/test_training_e2e.py` -> `194 passed`
- Mini-batch runtime sanity on real class-I and class-II sequences:
  - class I emitted groove halves of lengths `91` and `93`
  - class II emitted groove halves of lengths `84` and `94`
  - collated batch tensors were `(4, 120)` for both groove segments
  - five CPU optimizer steps on a real class-I batch were finite and improved monotonically:
    - `10.5980 -> 10.5574 -> 10.4994 -> 10.4153 -> 10.3170`
- Focused fix review:
  - `extract_groove()` no longer defaults missing class-II chain identity to alpha. It now uses allele/gene inference first, sequence-only inference second, and otherwise returns explicit `ambiguous_chain` / `chain_inference_failed` statuses.
  - fine-grained species identity is now preserved separately through `infer_species_identity()` while coarse network buckets remain in `normalize_processing_species_label()`.
  - `mhcgnomes` is now the required parser for allele normalization/class/species inference across resolver, index, dedup, and training-task helpers.
  - the local editable namespace-package case is fixed by resolving `mhcgnomes.function_api.parse` when the top-level `mhcgnomes` import does not expose `parse`.
  - targeted verification after the parser hardening: `pytest -q tests/test_allele_resolver.py tests/test_mhc_index.py tests/test_groove.py tests/test_loaders.py tests/test_cross_source_dedup.py tests/test_tasks.py tests/test_predictor.py` -> `208 passed`
- DR alpha default review:
  - native default DRA mapping is now explicit in `data/allele_resolver.py` as `DEFAULT_DR_ALPHA_BY_SPECIES`.
  - scope is intentionally native-only: no cross-species DRA proxy sequences were invented for species missing local DRA entries.
  - merged training data species that actually present DRB-only records are covered natively:
    - `Homo sapiens -> HLA-DRA*01:01:01:01`
    - `Bos sp. -> BoLA-DRA*001:01`
    - `Macaca mulatta -> Mamu-DRA*01:01`
    - `Macaca fascicularis -> Mafa-DRA*01:01:01:01`
    - `Pan troglodytes -> Patr-DRA*01:01:01`
    - `Sus sp. -> SLA-DRA*01:01:01`
  - loader/predictor behavior is corrected for class-II DR beta-only inputs:
    - before: `mhc_a=DRB`, `mhc_b=""`
    - now: `mhc_a=DRA_default`, `mhc_b=DRB`
  - loader `mhc_b` inputs now resolve allele names as sequences, which also fixes VDJdb-style explicit class-II partner alleles.
  - verification:
    - `pytest -q tests/test_allele_resolver.py tests/test_loaders.py tests/test_predictor.py` -> `122 passed`
    - `pytest -q tests/test_mhc_index.py tests/test_tasks.py tests/test_allele_resolver.py tests/test_loaders.py tests/test_predictor.py` -> `184 passed`

# Receptor Removal Planning (2026-03-06)

## Spec

- Goal: define a surgical plan to remove receptor sequences (TCR/BCR) from canonical Presto inputs, training data, and training/inference infrastructure while preserving the pMHC and immune-response model.
- Refined boundary from user clarification:
  - remove receptor sequences as inputs and training infra
  - keep pMHC-only outputs capturing whether a cognate TCR has been observed in receptor databases such as VDJdb
  - where metadata exists, optionally segment that output by assay/evidence method instead of collapsing everything to one scalar
- Canonical references reviewed:
  - `docs/design.md`
  - `docs/tcr_spec.md`
  - `data/loaders.py`
  - `data/collate.py`
  - `models/presto.py`
  - `models/tcr.py`
  - `scripts/train_iedb.py`
  - `scripts/train_synthetic.py`
  - `training/tasks.py`
  - `training/trainer.py`
  - `inference/predictor.py`
  - `cli/main.py`
  - `cli/evaluate.py`
  - `data/cross_source_dedup.py`

## Plan

- [x] Audit the live receptor-specific surface area in dataset ingestion, collate/batch schema, model forward path, predictor/CLI APIs, and legacy training tasks.
- [x] Decide the canonical boundary: keep pMHC + immune-response supervision, remove receptor-sequence-conditioned inputs and objectives.
- [x] Refine that boundary so receptor databases become pMHC-only evidence outputs rather than sequence-conditioned tasks.
- [x] Write the detailed execution plan in `tasks/receptor_removal_plan.md`.
- [x] Audit local VDJdb and McPAS source schemas to determine which TCR-evidence metadata fields actually survive in raw files and current loaders.
- [x] Quantify counts per candidate evidence bin and reject any taxonomy bins that are too sparse or unsupported by the data.
- [x] Write an exact `tcr_evidence` / `tcr_evidence_method` spec with field mappings, normalization rules, target semantics, and recommended loss family.
- [ ] Phase 0: baseline the current pMHC-only path with a no-AMP mini-run so receptor removal can be measured against a stable canonical reference.
- [ ] Phase 1: replace receptor-sequence source ingestion with pMHC-only `tcr_evidence` / `tcr_evidence_method` supervision while keeping raw archival parsers optional.
- [ ] Phase 2: remove receptor fields from `PrestoSample` / `PrestoBatch` and delete receptor-chain auxiliary collation.
- [ ] Phase 3: remove the TCR tower and receptor classifier/matcher outputs from `models/presto.py`, `models/tcr.py`, predictor APIs, and CLI commands.
- [ ] Phase 4: remove legacy TCR/BCR training-task infrastructure (`tcr_pmhc`, receptor-chain typing, TCR pairing, retrieval evaluation) and replace it with pMHC-only TCR-evidence outputs, while preserving pMHC-only MIL contrastive regularization.
- [ ] Phase 5: update docs/tests to reflect that canonical Presto is a pMHC and immune-response model, not a receptor-conditioned model.
- [ ] Verification: prove canonical training no longer ingests `vdjdb`, `10x`, `tcr_pmhc`, or receptor tokens; then run a short pMHC training sanity check and compare against the Phase 0 baseline.

## Review

- Architectural conclusion:
  - receptor sequences do not fit cleanly into the current canonical Presto factorization.
  - the core model is now a pMHC plus immune-response model: peptide processing, MHC binding, presentation, and assay-context-dependent T-cell response.
  - receptor-specific matching is a different problem class: instance-level recognition conditioned on a particular clonotype, not a latent upstream cause of processing/presentation.
- Refined output policy:
  - removing receptor sequences does not require dropping receptor-derived supervision.
  - VDJdb/McPAS-like data can be converted into a pMHC-only output family such as `tcr_evidence_prob` plus optional method-segmented logits.
  - this keeps the fact that a pMHC has attested cognate-TCR evidence, without forcing canonical Presto to ingest clonotype sequences.
- Exact spec completed in `tasks/tcr_evidence_spec.md`.
  - required outputs:
    - `tcr_evidence_logit/prob`
    - `tcr_evidence_method_logits/probs`
  - selected VDJdb assay-family bins:
    - `multimer_binding`: `1,217` exact unique pMHC
    - `target_cell_functional`: `409`
    - `functional_readout`: `291`
  - rejected bins:
    - `culture_stimulation`: `74`
    - `display_selection`: `1` exact unique pMHC despite `59,376` raw rows
    - `other` / `unknown`
  - overall receptor-evidence support:
    - VDJdb: `226,494` rows, `1,962` coarse unique pMHC
    - McPAS: `20,227` rows, `427` coarse unique pMHC
    - coarse union across sources: `2,329` unique pMHC with `60` source overlap
  - method panel must be multi-label:
    - `1,529` exact pMHC with one selected family
    - `188` with two
    - `4` with three
  - McPAS supports the overall `tcr_evidence` label but not trustworthy method segmentation from local metadata.
- Current-code audit:
  - docs already say TCR is future-only (`docs/tcr_spec.md`), but canonical code still carries receptor scaffolding.
  - `models/presto.py` still exposes `enable_tcr`, `tcr_a_tok`, `tcr_b_tok`, `encode_tcr()`, `predict_chain_attributes()`, `TCRpMHCMatcher`, and chain/cell auxiliary heads.
  - `data/loaders.py` and `data/collate.py` still inject receptor sequences and receptor-chain labels into canonical batches via `vdjdb_records`, `sc10x_records`, `tcr_a`, `tcr_b`, and `chain_*` labels.
  - `scripts/train_iedb.py` still loads VDJdb and 10x inputs into the canonical unified trainer even though the design docs say TCR-conditioned training is not canonical.
  - `training/tasks.py`, `training/trainer.py`, `models/tcr.py`, `cli/evaluate.py`, and `inference/predictor.py` still carry legacy receptor matching / chain-classification infrastructure.
  - `VDJdbRecord` and the cross-source VDJdb parser currently discard most assay/method metadata, so method-segmented TCR-evidence outputs require a small schema expansion first.
- Important boundary for implementation:
  - keep pMHC-only contrastive MIL regularization from the learning refactor; it is not the TCR tower and should not be removed.
  - keep T-cell response labels and T-cell assay context features; they remain valid population-level supervision even after receptor sequences are removed.
  - add a new pMHC-only receptor-evidence output family instead of deleting receptor databases outright.
  - B-cell receptor sequence handling is already mostly non-canonical. The live receptor baggage on the training path is primarily TCR plus the generic `chain_aux` route that also covers IGH/IGK/IGL.

# Learning Refactor Execution (2026-03-06)

## Spec

- Canonical analysis: `tasks/training_analysis.md`
- Canonical checklist: `tasks/learning_refactor.md`
- Canonical implementation order: `tasks/learning_refactor_plan.md`
- Execution rule for this pass:
  - implement by dependency phase, not by scattered TODO item
  - prove each phase locally before moving on
  - keep Phase 0 independent so training-dynamics fixes are isolated from the latent-DAG rewrite

## Plan

- [x] Phase 0: implement `E3` weight initialization, `E4` LR scheduler, and `D1` `mhc_class` default/inference cleanup.
- [x] Phase 0 verification: targeted tests for loader/class handling, model initialization sanity, and trainer scheduler behavior.
- [x] Phase 1: implement `A1`-`A4` together as one coupled latent-DAG refactor.
- [x] Phase 1 verification: forward/output contract checks, dependency-flow checks, and regression coverage for the new latent structure.
- [x] Phase 2: implement `B1` coupled core enumeration with explicit PFR representation on top of the new interaction latent.
- [x] Phase 2 verification: core-candidate enumeration sanity, shape/compute checks, and targeted biological edge cases (`8mer`, `9mer`, long class II peptides).
- [x] Phase 3: implement `C1`-`C3` context-token cleanup, `groove_vec`, and `pmhc_vec` signal repair.
- [x] Phase 3 verification: confirm processing isolation, binding/presentation access to groove context, and direct allele signal in `pmhc_vec`.
- [x] Phase 4: implement `D2` class-split MIL bags and `D3` pathway-MIL handling for ambiguous T-cell assays.
- [x] Phase 4 verification: dataset/batch audits showing correct bag construction and class/pathway separation.
- [x] Phase 5: implement `E1` contrastive MIL and `E2` bag sparsity regularization.
- [x] Phase 5 verification: loss wiring tests plus small-run diagnostics that show allele-discrimination pressure is present.
- [ ] End-to-end verification: close the unresolved-MHC default/config gap, rerun targeted parser/trainer regression checks, and prove the full profile enters resolved-only training mode by default.
- [ ] End-to-end verification: run a fresh 1-epoch full unified Modal training job, pull artifacts, and analyze losses, probes, gradients/latents, and allele separation (`SLLQHLIGL`, `HLA-A*02:01` vs `HLA-A*24:02`).
- [ ] End-to-end verification: if the epoch looks healthy, launch a longer full training run; otherwise, document the failure mode, implement the next training-dynamics fix, and re-verify locally before relaunch.

## Review

- Phase 0 completed.
- `D1`:
  - `data/loaders.py` record dataclasses no longer default `mhc_class="I"`; they now preserve `None` for genuinely missing class labels.
  - loader class resolution now normalizes explicit class labels first, then prefers mhcgnomes-backed inference via `data/allele_resolver.py`, with the old heuristic retained only as fallback.
  - `load_iedb_processing()` no longer silently injects class I when both source class and allele are absent.
- `E3`:
  - `models/presto.py` now applies explicit transformer-scale initialization.
  - latent queries use `std=1/sqrt(d_model)`.
  - embeddings use the same scale, while preserving both the padding row and the fixed-zero `X` row semantics.
  - multi-head attention projection weights are explicitly Xavier-initialized with zero biases.
- `E4`:
  - `scripts/train_synthetic.py` now provides `build_warmup_cosine_scheduler()` and steps the scheduler once per successful optimizer step inside `train_epoch()`.
  - `scripts/train_iedb.py` now constructs the same warmup+cosine schedule using the effective per-epoch step count and forwards it through the compatibility wrapper.
  - both training scripts now log current LR per epoch.
- Verification:
  - `python -m py_compile data/allele_resolver.py data/loaders.py models/presto.py scripts/train_synthetic.py scripts/train_iedb.py tests/test_loaders.py tests/test_presto.py tests/test_train_synthetic.py tests/test_train_iedb.py`
  - `pytest -q tests/test_loaders.py tests/test_presto.py tests/test_train_synthetic.py tests/test_train_iedb.py` -> `121 passed`
  - `pytest -q tests/test_allele_resolver.py tests/test_predictor.py` -> `83 passed`
  - scheduler tests emit PyTorch's known `lr_scheduler` deprecation warning from inside `SequentialLR`; behavior is correct and the warning is non-blocking for now.
- Phase 1 completed.
- `A1` + `A2`:
  - `models/presto.py` now uses a single MHC-aware cross-attention latent, `pmhc_interaction`, instead of separate `binding_affinity`/`binding_stability` latents.
  - default interaction query count is now `8`, and the interaction path preserves multi-query detail by flattening projected query outputs instead of mean-pooling them back to one vector.
  - attention-stat diagnostics were updated to average over both heads and query slots so multi-query attention remains measurable.
- `A3`:
  - the scalar bottleneck between binding and presentation was removed from the main information path.
  - binding kinetics remain physics-aware readouts through `BindingModule`, but presentation and immunogenicity now consume the full normalized interaction vector.
  - `pmhc_vec` is now projected from `pmhc_interaction + presentation`, not from the old scalar-bottlenecked latent tuple.
  - added vector normalization on the flattened interaction path plus presentation/immunogenicity vectors to keep optimization stable at the higher-dimensional Phase 1 interface.
- `A4`:
  - the cross-attention DAG now has five canonical latents: `processing`, `ms_detectability`, `species_of_origin`, `pmhc_interaction`, and `recognition`.
  - presentation and immunogenicity are now derived MLP stages, not duplicated latent queries.
  - class-specific output heads are retained only as a compatibility/readout layer (`*_class1`, `*_class2`, `*_cd8`, `*_cd4`) so existing training and inference code continues to run while the internal architecture is unified.
- Phase 1 verification:
  - `pytest -q tests/test_presto.py tests/test_train_synthetic.py tests/test_train_iedb.py` -> `93 passed`
  - `pytest -q tests/test_presto.py tests/test_training_e2e.py` -> `45 passed`
  - `pytest -q tests/test_loaders.py tests/test_presto.py tests/test_train_synthetic.py tests/test_train_iedb.py tests/test_allele_resolver.py tests/test_predictor.py tests/test_training_e2e.py tests/test_pmhc.py tests/test_heads.py` -> `260 passed`
- Phase 2 completed.
- `B1`:
  - `models/presto.py` no longer predicts a global soft core start/width from pooled MHC vectors and no longer injects a shared core-relative position field back into the peptide stream.
  - the `pmhc_interaction` latent now enumerates candidate peptide core windows directly from encoder states, with per-candidate core tokens cross-attending to MHC tokens and explicit N-/C-terminal PFR summaries folded into the candidate interaction vector.
  - 8-mers are handled as a one-candidate special case with width `8`; all longer peptides use the canonical 9-residue binding window, so `11mer -> 3` candidates and `15mer -> 7` candidates without any peptide tiling step.
  - candidate scores are normalized into a posterior over core placements; the downstream interaction vector is the posterior-weighted mixture, so binding and core placement are now coupled in one differentiable path.
  - compatibility outputs remain available: `core_start_logit`, `core_start_prob`, `core_membership_prob`, plus new candidate-level diagnostics (`core_window_mask`, `core_window_start`, `core_window_length`, `core_window_prior_logit`, `core_window_logit`, `core_window_posterior_prob`).
- Phase 2 verification:
  - `python -m py_compile models/presto.py tests/test_presto.py`
  - direct runtime sanity:
    - mixed-length batch forward pass emits finite `core_window_*`, `binding_logit`, and attention-support stats.
    - mixed-length train-mode backward pass stays finite with `core_counts=[1, 3, 7, 7]` and `core_lengths=[8, 9, 9, 9]`.
  - `pytest -q tests/test_presto.py tests/test_training_e2e.py` -> `46 passed`
  - `pytest -q tests/test_presto.py tests/test_train_synthetic.py tests/test_train_iedb.py tests/test_training_e2e.py tests/test_pmhc.py` -> `128 passed`
- Phase 3 completed.
- `C1`:
  - the APC/cell-type conditioning path is now named and surfaced as `apc_cell_type_context`, with the projection accessible via `apc_cell_type_context_proj`.
  - semantics are unchanged: it still carries class/species/chain-compatibility context, not allele identity.
- `C2`:
  - added a learned `groove_vec` summary in `models/presto.py` using a dedicated groove attention query over class-conditional MHC groove masks.
  - Class I groove summary uses early chain-A positions only; Class II groove summary uses early chain-A plus early chain-B positions; uncertain cases mix the two by `class_probs`.
  - `groove_vec` is injected into the `pmhc_interaction` latent as an extra KV token and into the presentation MLP as an explicit input, while processing remains isolated from this allele-specific signal.
- `C3`:
  - `pmhc_vec` now includes `interaction_vec + presentation_vec + pep_vec + mhc_a_vec + mhc_b_vec`.
  - this removes the dead `pep_vec` path and gives downstream TCR matching a direct allele/peptide skip connection instead of relying purely on latent bottlenecks.
- Phase 3 verification:
  - `python -m py_compile models/presto.py tests/test_presto.py`
  - mini-batch trainer sanity:
    - 5 repeated trainer steps on one collated batch stayed finite.
    - losses moved `25.95 -> 10.76 -> 38.46 -> 8.05 -> 10.92`; non-monotone but clearly trainable and numerically stable.
  - `pytest -q tests/test_presto.py tests/test_training_e2e.py` -> `49 passed`
  - `pytest -q tests/test_presto.py tests/test_train_synthetic.py tests/test_train_iedb.py tests/test_training_e2e.py tests/test_pmhc.py` -> `131 passed`
- Phase 4 completed.
- `D2`:
  - `data/collate.py` now splits mixed-class elution MIL bags into separate class-I and class-II bags instead of a single biologically invalid shared Noisy-OR bag.
  - split bags keep explicit `:<class>` suffixes in `mil_bag_sample_ids` so audits can still trace them back to the source sample.
- `D3`:
  - `data/loaders.py` now preserves all parsed restriction alleles on T-cell records and only builds pathway MIL for genuinely ambiguous mixed-class assays.
  - `data/collate.py` suppresses direct T-cell supervision for those ambiguous samples and emits `tcell_mil_*` tensors plus replicated `tcell_mil_context`, so the pathway bags still reach the T-cell assay head with assay metadata.
- Phase 4 verification:
  - `python -m py_compile data/collate.py data/loaders.py tests/test_collate.py tests/test_loaders.py`
  - `pytest -q tests/test_collate.py tests/test_loaders.py` -> `64 passed`
- Phase 5 completed.
- `E1`:
  - `scripts/train_synthetic.py` now applies genotype-substitution contrastive MIL regularization on positive presentation bags by swapping in a sufficiently dissimilar same-class genotype from another bag in the batch.
  - contrastive pairing uses token-level MHC-alpha sequence identity `<0.90` as the in-batch dissimilarity gate.
- `E2`:
  - MIL bag sparsity regularization now penalizes `softplus(sum(p_i) - target_sum)` for elution/presentation/MS bags and pathway-T-cell MIL bags.
  - the trainer now also consumes `tcell_mil_*` bags directly via noisy-OR supervision on `tcell_logit` and `immunogenicity_logit`; before this patch, the new pathway bags would have been ignored.
- Phase 5 verification:
  - `python -m py_compile scripts/train_synthetic.py scripts/train_iedb.py tests/test_train_synthetic.py`
  - `pytest -q tests/test_collate.py tests/test_loaders.py tests/test_train_synthetic.py tests/test_train_iedb.py tests/test_training_e2e.py` -> `120 passed`
  - real-model minibatch sanity after Phase 5:
    - loss trace over 5 optimizer steps on a mixed supervision batch: `2.2402 -> 2.6259 -> 2.0863 -> 1.7115 -> 1.7107`
    - gradient norms stayed finite: `11.84, 7.97, 5.90, 2.52, 6.51`
    - active loss terms included `elution_mil_sparsity`, `presentation_mil_contrastive`, and `immunogenicity_mil`, confirming the new MIL path is live.
  - synthetic CLI smoke run:
    - `python -m presto.scripts.train_synthetic --epochs 1 --batch_size 8 --n_binding 16 --n_elution 16 --n_tcr 8 --d_model 64 --n_layers 1 --n_heads 4 --run-dir /tmp/presto_sanity_refactor`
    - completed successfully with `train_loss=2.3767`, `val_loss=1.0607`
- End-to-end verification in progress:
  - fixed the full-profile config contract so `filter_unresolved_mhc` defaults to `True` consistently in `IEDB_DEFAULTS`, the script parser, the public CLI parser, and `run()`'s programmatic fallback.
  - targeted regression coverage:
    - `python -m py_compile cli/main.py scripts/train_iedb.py tests/test_train_cli.py tests/test_train_iedb.py`
    - `pytest -q tests/test_train_cli.py tests/test_train_iedb.py` -> `60 passed`
    - `pytest -q tests/test_collate.py tests/test_loaders.py tests/test_train_synthetic.py tests/test_train_iedb.py tests/test_training_e2e.py tests/test_train_cli.py` -> `142 passed`
  - local full-pipeline canary on real merged/index data reached live optimization without loader/config errors:
    - scanned `3,163,395` merged rows under canary caps
    - resolved-only filtering dropped the expected unresolved rows and reached `resolved=2117/2117`
    - optimizer entered `train` on 24 batches with probe tracking enabled before the CPU run was stopped for throughput reasons
  - first full Modal epoch retry (`refactor-e1-57725c3a`, app `ap-vH91pB9Ocqs9k7pS04GcNY`) got past the unresolved-MHC gate but failed during dataset construction on `Likely nucleotide sequence loaded for MHC chain: allele=Mamu-A1*001:01, chain=mhc_a, len=1098`.
  - follow-up repair:
    - `scripts/train_iedb.py` now treats nucleotide-like sequences as invalid in three places:
      - resolved-index sequence audit / invalid-allele pruning
      - resolved-row filtering for direct MHC sequences
      - MHC-only augmentation sampling from the index
    - MHC-only augmentation now uses the canonical `70 aa` floor instead of a stale `50 aa` threshold.
  - regression coverage for the nucleotide-like failure mode:
    - `python -m py_compile scripts/train_iedb.py tests/test_train_iedb.py`
    - `pytest -q tests/test_train_iedb.py tests/test_train_cli.py` -> `62 passed`
    - `pytest -q tests/test_collate.py tests/test_loaders.py tests/test_train_synthetic.py tests/test_train_iedb.py tests/test_training_e2e.py tests/test_train_cli.py` -> `144 passed`
  - second full Modal retry (`refactor-e1-dabcd3da`, app `ap-mr0QF2doBlrtj7GPH8bNp4`) reached the first training batch on CUDA/bf16 and then failed with a mixed-dtype indexed write: `Index put requires the source and destination dtypes match, got Float for the destination and BFloat16 for the source.`
  - bf16 follow-up repair:
    - `models/presto.py` now keeps `core_window_posterior` and related mask/scatter tensors dtype-consistent through the `core_start_prob[...] = ...` write and `core_membership.scatter_add_` path inside `_binding_latent_query`.
    - added a CPU bf16-autocast regression in `tests/test_presto.py` that reproduces the exact forward path without requiring a GPU.
  - regression coverage for the bf16 fix:
    - local repro script under `torch.autocast('cpu', dtype=torch.bfloat16)` now completes
    - `pytest -q tests/test_presto.py tests/test_training_e2e.py tests/test_train_synthetic.py tests/test_train_iedb.py` -> `106 passed`
  - third full Modal retry (`refactor-e1-bfa88c7a`, app `ap-aPyOEBVofEDqTmXnvASvsA`) got further but still failed on the first CUDA bf16 batch with the inverse mixed-dtype indexed-write shape (`destination Float`, `source BFloat16`).
  - final bf16 repair in this pass:
    - `models/presto.py` no longer preallocates a float positional buffer and fills slices; `_build_single_stream()` now builds segment positional embeddings independently and concatenates them, eliminating another autocast-sensitive indexed-write pattern.
    - added a focused regression in `tests/test_presto.py` that forces one positional subpath (`pep_frac_mlp`) to emit bf16 while the rest of the stream stays default dtype.
  - regression coverage for the positional bf16 fix:
    - focused local repro with a bf16-wrapped positional submodule now completes
    - `python -m py_compile models/presto.py tests/test_presto.py`
    - `pytest -q tests/test_presto.py tests/test_training_e2e.py tests/test_train_synthetic.py tests/test_train_iedb.py` -> `107 passed`

# Unified Training Failure Audit + Repair (2026-03-06)

## Plan

- [x] Read the canonical docs and inspect the concrete source paths for unified data generation, collation, model forward/loss wiring, and Modal training orchestration.
- [x] Reproduce the "doesn't learn" behavior with targeted local diagnostics: dataset sanity probes, batch/label audits, forward/loss checks, and a short train/probe run.
- [x] Identify the highest-impact bugs or design/implementation mismatches causing failed learning, with file-level evidence.
- [x] Implement the smallest defensible fixes for the most egregious issues in data generation, model architecture, or training wiring.
- [x] Add or update targeted tests and run focused verification plus at least one end-to-end local training sanity check.
- [x] Regenerate unified merged data and confirm the generated output matches the intended semantics.
- [x] Run a fresh 1-epoch unified Modal training job on the regenerated data, collect artifacts/logs, and analyze training dynamics.
- [ ] Commit the full resulting change set and push it to the current branch.

## Review

- Root-cause data bug fixed: `scripts/train_iedb.py` had a stale hard-coded `MIN_MHC_SEQUENCE_LEN = 101` while `data/mhc_index.py` and `data/loaders.py` had already been corrected to accept groove-bearing fragments at `>=70 aa`. This caused the training path to silently drop valid short class II chains even when the index and loader accepted them.
- Canonicalized MHC fragment handling:
  - `data/mhc_index.py`: reject `<70 aa` fragments and nucleotide-like entries during index build/validation.
  - `data/loaders.py`: fail fast on nucleotide-like chains and `<70 aa` sequences.
  - `scripts/train_iedb.py`: import the canonical MHC AA alphabet and minimum chain length from `presto.data.loaders` instead of duplicating its own threshold.
- Sampler/loss repair already in this audit remains in place and validated:
  - synthetic binding negatives no longer form their own top-level task group;
  - MHC-only augmentation samples are explicitly isolated as `mhc_aux`;
  - MHC augmentation sample count is capped by dataset fraction;
  - auxiliary MHC losses and affinity-probe loss use explicit base weights before support aggregation.
- Focused verification:
  - `pytest -q tests/test_mhc_index.py tests/test_loaders.py tests/test_train_synthetic.py tests/test_train_iedb.py` -> `85 passed`.
  - additional regression after the train-path threshold fix:
    - `python -m py_compile scripts/train_iedb.py tests/test_train_iedb.py`
    - `pytest -q tests/test_train_iedb.py tests/test_mhc_index.py tests/test_loaders.py` -> `75 passed`.
- Regenerated index outcome:
  - `data/mhc_index.csv` rebuilt with `lt70=0`, `lt80=421`, `lt100=5883`, `nucleotide_like=0`.
  - `70-99 aa` bucket is dominated by class II, especially human class II, so the old `>100 aa` filter was biologically and statistically incorrect.
- Diagnostic Modal comparison:
  - Pre-fix run `diag-repair-20260306a`:
    - `train_loss=1.1332`, `val_loss=0.7220`
    - `SLLQHLIGL` probe:
      - `HLA-A*02:01`: `KD≈1486 nM`, `bind≈0.2056`, `present≈0.8972`
      - `HLA-A*24:02`: `KD≈1596 nM`, `bind≈0.1916`, `present≈0.8844`
      - delta: binding `+0.0141`, presentation `+0.0128`
    - pMHC flow: binding-logit norms `mhc=1.0817`, `peptide=0.1026`, `interaction=0.1021`
  - Post-fix run `diag-repair-20260306c`:
    - no more `short_len=81/89` invalid-sequence drops in the live training path
    - resolved MHC coverage improved from `44960` to `44974` rows in the diagnostic cap
    - `train_loss=1.1285`, `val_loss=0.8165`
    - `SLLQHLIGL` probe:
      - `HLA-A*02:01`: `KD≈840.8 nM`, `bind≈0.3441`, `present≈0.9376`
      - `HLA-A*24:02`: `KD≈856.1 nM`, `bind≈0.3391`, `present≈0.9360`
      - delta: binding `+0.0050`, presentation `+0.0016`
    - pMHC flow: binding-logit norms `mhc=1.1418`, `peptide=0.3769`, `interaction=0.2672`
- Interpretation:
  - The model is no longer in a "learns nothing" regime. One epoch produces stable monotone loss reduction, correct `A*02:01 > A*24:02` ordering on the probe, and nontrivial joint peptide-MHC interaction.
  - The corrected path increases peptide/interactions entering the binding head substantially, which is a positive mechanistic sign.
  - The one-epoch validation-loss comparison is not apples-to-apples because adding accepted short-fragment rows changes dataset cardinality and thus the random train/val split.
  - Probe discrimination is still weak after one epoch, especially on presentation; this remains the main open modeling concern.
- Long run launched:
  - Detached full-profile Modal run: `full-repair-20260306a`
  - app id: `ap-EWy6JjrqiOA3i3xKzEk5Nk`
  - uses corrected `70 aa` index and strict resolved-only MHC filtering.

# Improve pMHC Binding Latent Architecture

# Unified Merge Rerun + Sanity Debug (2026-03-05)

## Plan

- [x] Confirm rerun completion and capture merge stats JSON/logs.
- [x] Sanity-check regenerated `data/merged_deduped.tsv` for strict allele-set semantics (`cell_hla_allele_set` only allele-like tokens).
- [x] Verify strict retention policy: cellular rows are kept only when allele set is known.
- [x] Identify and patch merge bottlenecks before rerun.
- [x] Re-run targeted tests and re-run merge sanity probes; record results below.

## Review

- Performance fixes applied in `data/cross_source_dedup.py`:
  - `UnifiedRecord` now uses `@dataclass(slots=True)` and `raw_data=None` default (removes per-record empty dict allocation).
  - IEDB/CEDAR parsers now compute `reference_text` only when PMID/DOI is unavailable (preserves fuzzy fallback semantics while removing unnecessary per-row string/regex work).
  - TSV write path switched from `csv.DictWriter` per-row dict materialization to `csv.writer` list rows.
  - tqdm overhead reduced by batching updates and coarser refresh intervals.
- Full merge rerun command:
  - `env TQDM_DISABLE=1 python -m presto data merge --datadir ./data`
- Full merge timings (from run log):
  - `load: 302.52s`
  - `dedup: 66.29s`
  - `cell_hla_lookup: 10.25s`
  - `cell_hla_annotate_filter: 9.37s`
  - `write_tsv: 12.08s`
  - `write_funnel: 3.47s`
  - `total: 405.11s` (~6.75 min)
- Throughput/scale:
  - loaded `12,459,631` records at `41,186.7/s`.
  - final output `3,317,673` rows.
- Sanity results on regenerated `data/merged_deduped.tsv`:
  - `invalid_token_count_total=0` for `cell_hla_allele_set` (only allele-like tokens remain).
  - `missing_cell_hla_by_assay={}` for cellular assays present in final output.
  - final assay composition:
    - `elution_ms: 2,727,347`
    - `binding_affinity: 251,418`
    - `tcell_response: 159,847`
    - `tcr_pmhc: 166,321`
    - kinetic assays: `12,740` total

## Plan

- [x] Add constructor flags to `Presto.__init__` for 4 architecture variants (A-D)
- [x] Implement `_binding_latent_query()` method (Variants A, B, D)
- [x] Implement `_run_pmhc_interaction()` method (Variant C)
- [x] Route binding latents through new methods in `forward()`
- [x] Write benchmark script (`scripts/benchmark_binding_latents.py`)
- [x] Run benchmark across 8 configurations
- [x] Verify: all 36 existing tests pass, processing isolation confirmed, all 8 configs work
- [x] Apply winner as new default: **Variant D** (groove prior) — `use_groove_prior=True`
- [ ] Full training on Modal (running: `groove-prior-v1`, 10 epochs)

## Benchmark Results (500 steps, lr=1e-3, d_model=64, n_layers=1)

### Round 2 (with Class I/II-aware groove bias)

| Config | Params | Train Loss | Val Loss | Pearson r | Efficiency |
|--------|--------|-----------|----------|-----------|------------|
| **D** | 1,346,306 | 0.2264 | 0.5506 | **0.2462** | 0.18 r/M |
| baseline | 1,345,506 | 0.1501 | 0.6829 | 0.1930 | 0.14 r/M |
| A+B4+C | 1,879,906 | 0.0699 | 0.5443 | 0.1879 | 0.10 r/M |
| C | 1,545,442 | 0.0577 | 0.5476 | 0.1064 | 0.07 r/M |
| B4+C | 1,612,898 | 0.0654 | 0.7691 | 0.0375 | 0.02 r/M |
| A | 1,745,378 | 1.6003 | 1.3143 | -0.0000 | - |
| A+C | 1,945,314 | 1.6147 | 1.3140 | -0.0000 | - |
| A+D | 1,746,178 | 1.6003 | 1.3143 | 0.0000 | - |
| A+C+D | 1,946,114 | 1.6147 | 1.3140 | 0.0000 | - |

## Winner Selection: Variant D (groove prior)

- **Best correlation** (r=0.2462) with near-lowest val loss (0.5506)
- **Minimal parameter overhead** (+800 params, 0.06% increase)
- **Biologically principled**: learnable position bias initialized to favor α1+α2 domains (Class I) and β1 domain (Class II)
- **No architectural complexity**: no new modules, just a learnable bias on existing attention

## Biological Audit

- **Processing isolation verified**: Variant C (and all others) do NOT change processing latent outputs
- **Groove prior Class I/II fix**: split into `groove_bias_a` (α chain, favor 0-180) and `groove_bias_b` (β chain, favor 0-90)
- **Bidirectional pMHC interaction (C)**: biologically correct — mutual induced fit
- **Benchmark scoring**: uses real HLA pocket positions (B/F/D pockets) and anchor positions (P2/PΩ)
- **LATENT_DEPS DAG**: all dependencies preserved across all variants

## Verification

- All 36 existing tests pass with groove prior as default
- All 12 configs produce identical output dict structure and tensor shapes
- All configs have finite gradients, no NaN/Inf
- Processing latent isolation confirmed with weight-copying test

---

# Implementation-vs-Design Audit + Latent Flow Critique (2026-03-04)

## Plan

- [x] Extract canonical architecture and latent-flow requirements from docs.
- [x] Inspect implementation paths (`models/presto.py`, encoders/heads, training loss wiring) against those requirements.
- [x] Identify concrete design/implementation mismatches with file-level evidence.
- [x] Evaluate information flow and gradient flow through latent DAG (including activations, residual pathways, bottlenecks).
- [x] Propose targeted architecture improvements ranked by expected impact and implementation risk.
- [x] Record findings in this review section with explicit verdicts.

## Review

- Overall: core latent-DAG wiring is mostly faithful, but there are high-impact mismatches in override routing, processing/MS isolation, and multi-allele architecture implementation depth.
- Design/implementation mismatches found:
  - `mhc_species` override is computed and surfaced in outputs but not used in `context_token` construction; downstream latent path still uses inferred per-chain species probs.
  - core-relative peptide embedding is injected into all non-recognition latents, which leaks MHC-informed core signals into `processing_*` and `ms_detectability` despite the documented isolation contract.
  - `design.md` token layout specifies explicit segment boundary tokens (`[NFLANK]`, `[CLEAVE_N]`, `[MHC_A]`, etc.), but runtime vocabulary/stream builder uses plain AA tokens + segment IDs without those markers.
  - `design.md` section 7.1 still states 11 latents, while code includes 12 (`species_of_origin` added).
  - `design.md` MIL section specifies competition-transformer + attention pooling over allele vectors, while current inference/training uses per-allele forward + external Noisy-OR aggregation.
  - `training_spec.md` lists core-start CE and binding-orthogonality regularization, but canonical loss wiring currently does not include explicit core-start or orthogonality losses.
- Information/gradient-flow assessment:
  - Strong: pre-norm residual latent cross-attention blocks are stable; strict segment-blocked base attention plus peptide-only recognition path prevents obvious shortcut leakage into recognition.
  - Risk: presentation output is dominated by additive logit path from processing/binding logits, so presentation-latent branch gets comparatively weak supervision signal.
  - Risk: MIL instance capping subsamples globally and can drop all instances for some bags, introducing noisy bag losses with no instance-level corrective gradient.
  - Risk: hard clamping of kinetic latents/logits improves numeric safety but can flatten gradients on extreme examples.
- Recommended improvement priorities:
  - P1: route `mhc_species` override into `context_token` and downstream species-conditioned paths.
  - P1: restrict core-relative injection to latents that are allowed to use MHC-informed core context (binding/presentation), excluding processing/MS latents.
  - P1: make MIL cap bag-aware (preserve at least one instance per bag) and consider soft attention MIL to reduce noisy-or saturation.
  - P2: add explicit core-start supervision when labels exist; add binding affinity/stability orthogonality penalty as documented.
  - P2: increase presentation-latent contribution via scheduled/gated residual scaling so presentation supervision meaningfully trains presentation latents.

# Align Presto Code to Design Specification

# Unresolved Alleles Taxonomy + Mouse MHC Coverage

## Spec

User request:

- distinguish unresolved-allele cases explicitly (serotypes, non-classical molecules, murine haplotypes/pairs, etc.), not as one opaque unresolved bucket;
- confirm/strengthen `mhcgnomes` usage for normalization/parsing;
- augment sequence coverage with mouse MHC alleles broadly (not only currently failing examples).

## Plan

- [x] Verify current unresolved-report path and define a deterministic unresolved-case taxonomy.
- [x] Implement unresolved-case classification in strict audit outputs (`unresolved_mhc_alleles.csv` and detail report) with category counts.
- [x] Expand index refresh/download path to include mouse IPD-MHC sequence source by default alongside existing IMGT/IPD inputs.
- [x] Add tests for new unresolved taxonomy fields and mouse-source resolution wiring.
- [x] Run focused tests for `mhc_index`, data CLI refresh, and strict unresolved training audit paths.
- [x] Document review outcomes in this section with concrete before/after behavior.

## Review

- Added `mhcgnomes`-backed unresolved taxonomy via `classify_unresolved_allele` in `data/mhc_index.py`.
  - Categories now distinguish cases like `murine_pair_shorthand`, `murine_haplotype`, `human_serotype`, `human_locus`, `human_nonclassical_gene`, and allele-level missing-sequence buckets.
- Strict unresolved reports now include classification metadata.
  - `unresolved_mhc_alleles.csv` columns now include category/type/normalized/species/class/gene/parse_error.
  - `unresolved_mhc_detail.csv` now includes per-row `category` with `(modality, source, allele, category, count)`.
  - Training logs now print unresolved counts by category.
- MHC index refresh path now prefers the `data/ipd_mhc/` directory when it contains FASTA payloads, so additional overlays (including mouse FASTA files) are included automatically during index build instead of being ignored due to single-file path selection.
- Focused verification:
  - `pytest -q tests/test_mhc_index.py tests/test_data_cli.py tests/test_train_iedb.py` -> `51 passed`.
  - `python -m py_compile data/mhc_index.py scripts/train_iedb.py cli/data.py tests/test_mhc_index.py tests/test_data_cli.py tests/test_train_iedb.py` passed.

---

# Mouse MHC Overlay From IMGT + UniProt (Provenance First)

## Spec

User requirement:

- If a dedicated mouse allele source is unavailable, use curated mouse MHC gene/allele nomenclature from specialized sources (IMGT/MGI-like) and fetch protein sequences from UniProt.
- Keep explicit per-protein provenance so wrong mappings can be traced and fixed later.

Design choices:

- Use IMGT mouse MHC nomenclature as machine-readable gene list source.
- Query UniProt REST for Mus musculus (`organism_id:10090`) per IMGT gene symbol.
- Keep reviewed/unreviewed candidates in a catalog; build FASTA overlay from reviewed entries with deterministic allele-token derivation.
- Emit explicit provenance columns per row (source URL/query/accession/derivation rule).

## Plan

- [x] Add a mouse MHC overlay builder module in `data/`:
  - [x] fetch and parse IMGT mouse MHC nomenclature page into canonical gene symbols/classes;
  - [x] query UniProt for each gene and collect candidate proteins;
  - [x] derive resolvable mouse allele tokens (e.g., `H2-K*b`, `H2-D*b`, `H2-AA*b`) from UniProt protein naming patterns;
  - [x] write provenance catalog CSV + FASTA overlay.
- [x] Add CLI entrypoint under `presto data mhc-index` to build/update the overlay into `data/ipd_mhc/`.
- [x] Add tests for parser/derivation/provenance schema and CLI wiring.
- [x] Update docs with "mouse overlay source provenance" guidance.
- [x] Run focused tests and basic command smoke run.

## Review

- Added `data/mouse_mhc_overlay.py` with a full provenance-first pipeline:
  - IMGT mouse nomenclature extraction (`Mu_MHCnom.html`) -> canonical H2 gene list.
  - per-gene UniProt REST queries (`organism_id:10090`, reviewed by default).
  - deterministic allele-token derivation from UniProt protein naming haplotype suffixes (e.g., `K-B` -> `H2-K*b`).
  - output catalog with explicit source columns and selected-allele FASTA overlay.
- Added CLI command:
  - `python -m presto data mhc-index mouse-overlay --datadir ./data`
  - implemented in `cli/data.py` + wired in `cli/main.py`.
- Added docs:
  - `README.md` section "Mouse MHC Overlay (IMGT + UniProt, Provenance Tracked)".
  - `docs/notes/mouse_mhc_overlay_sources.md` with source URLs + provenance schema.
  - `docs/index.md` and `docs/cli.md` links/usage updates.
- Added tests:
  - new `tests/test_mouse_mhc_overlay.py`.
  - extended `tests/test_data_cli.py` for parser + command success/error paths.
- Verification:
  - `pytest -q tests/test_data_cli.py tests/test_mouse_mhc_overlay.py tests/test_train_cli.py tests/test_mhc_index.py tests/test_train_iedb.py` -> `74 passed`.
  - `python -m py_compile data/mouse_mhc_overlay.py cli/data.py cli/main.py tests/test_data_cli.py tests/test_mouse_mhc_overlay.py` passed.
- Live smoke runs:
  - limited run (`--max-genes 8`): `catalog_rows=17`, `selected_alleles=17`.
  - full IMGT-derived run (`77` genes): `catalog_rows=29`, `selected_alleles=27`.
  - selected alleles include key unresolved targets: `H2-K*b`, `H2-K*k`, `H2-D*b`, `H2-AA*b`, `H2-AB*k`, etc.
  - refreshing index against overlay-only directory yields `mouse_h2: 27`.

## Status: COMPLETE

### 2026-03-12 follow-up

- [x] Close out `2026-03-12_1352_codex_h100-batchsize-bakeoff`
  - extracted metrics into the experiment directory
  - wrote summary tables/plots
  - updated `experiments/experiment_log.md`
  - tightened experiment-closure requirements in docs

## Review

- Added explicit post-run closure requirements to:
  - `AGENTS.md`
  - `experiments/README.md`
  - `experiments/EXPERIMENT_WORKFLOW.md`
- Closed out `experiments/2026-03-12_1352_codex_h100-batchsize-bakeoff` as a fully documented completed experiment, not just a launched run.
- Preserved:
  - dataset/curation contract
  - training/pretraining details
  - synthetic-data contract
  - loss/output mapping
  - explicit condition table
  - contextual takeaway relative to the broader `A03/A07` frontier

### Implementation Summary

All 9 phases completed successfully. 483/483 tests pass.

### Phases

- [x] Phase 1: Fix LATENT_SEGMENTS, LATENT_DEPS, extra-token injection (A, B, L, M)
- [x] Phase 2: Add ms_detectability latent (C)
- [x] Phase 3: Convert immunogenicity to MLP (E)
- [x] Phase 4: 2-layer cross-attention per latent (D)
- [x] Phase 5: Fix pmhc_vec computation (F)
- [x] Phase 6: Per-chain MHC inference (G, H, I)
- [x] Phase 7: Segment-specific positional encoding (K)
- [x] Phase 8: Global conditioning embedding (J)
- [x] Phase 9: Update tests and verify

### Files Modified

| File | Changes |
|------|---------|
| `models/presto.py` | All 8 architecture phases |
| `tests/test_presto.py` | 15 new design alignment tests, updated existing tests |

### Deferred

- T-cell assay head compositional upgrade (N): proc_gate, ambiguity_gate, pepfmt, duration
- Vocab minor expansions (O): species naming, T-cell context entries

### Verification

- All 483 tests pass
- 15 new design alignment tests verify each discrepancy fix
- Model forward pass produces all expected output keys

---

# Audit Docs Design Consistency

## Plan

- [x] Inventory design-related docs and extract explicit requirements/assumptions
- [x] Cross-compare requirements across docs to find contradictions or ambiguities
- [x] Assess whether the combined design is coherent as a system
- [x] Record findings and recommended reconciliations in a review section

## Review

Overall design is coherent at a high level (latent DAG, MIL, compositional assay heads), but there are several specification conflicts that should be resolved before strict code-vs-spec validation:

1. TCR:pMHC matching representation is inconsistent across docs (recognition latent vs presentation latent vs `pmhc_vec` anchor).
2. Recognition path is described as peptide-only, but rationale and MIL text also claim allele-specific recognition/context influence.
3. MHC beta chain type categories conflict (`class_II_beta` in inference section vs `class_II_alpha` implied by “same categories” in auxiliary heads table).
4. TCR implementation status is inconsistent (`TODO/not fully wired` vs multiple components marked implemented; contrastive loss listed as canonical in training spec but partial in TCR spec).
5. Missing/sentinel token vocabulary is underspecified/inconsistent (special-token inventory omits `[MISSING_*]` tokens used later).
6. `MINIMAL_EPITOPE` range conflicts (8-11 vs <=14 vs 8-14) within design doc.

---

# Canonicalize Design + Align Code/Tests + Verify Training

## Spec

User decisions to canonicalize:

1. TCR match head representation: use `pmhc_vec` as the pMHC anchor (single canonical path).
2. Recognition stays peptide-only for now (do not add solvent-accessibility modeling yet).
3. Chain-type naming: use class-specific beta naming (`class_I_beta` / `class_II_beta`) consistently.
4. TCR is a future feature: keep design details, but clearly state it is not yet working in canonical training/inference.
5. Missingness: use NLP/LLM-style explicit dedicated missing token (`<MISSING>`) rather than overloading `<UNK>`.
6. `MINIMAL_EPITOPE` length canonicalized to 8-15mer.

## Plan

- [x] Update `tasks/lessons.md` for this correction pattern
- [x] Canonicalize docs (`design.md`, `tcr_spec.md`, `training_spec.md`, `index.md`, `cli.md`) to match the six decisions
- [x] Align model/data code to docs:
  - [x] Add explicit `<MISSING>` token handling and route optional missing segments/chains through it
  - [x] Make TCR path explicitly non-canonical/future (disable active match path in model and training)
  - [x] Normalize chain-type naming in outputs/tests/docs references
  - [x] Apply peptide-format 8-15 minimal-epitope boundary
- [x] Update/repair tests to match canonical behavior and run focused tests first
- [x] Run full relevant tests for touched areas
- [x] Run local small training run and verify successful completion + metrics artifact generation
- [ ] Launch Modal larger run, collect metrics artifacts (`metrics.csv/jsonl`), and analyze:
  - [x] Per-output loss curves (from latest completed large Modal run artifacts)
  - [x] Per-output and per-latent variance trends over time (from latest completed large Modal run artifacts)
  - [x] Convergence assessment (from latest completed large Modal run artifacts)
- [x] Run sanity-check predictions with trained checkpoint:
  - [x] `SLLQHLIGL` + `HLA-A*02:01` (positive control)
  - [x] `SLLQHLIGL` + `HLA-A*24:02` (negative control)
- [x] Record results/review findings in this file

## Review

- Docs were canonicalized for the six user decisions and code/tests were aligned:
  - dedicated `<MISSING>` token now exists and is used for missing optional segments,
  - TCR path is explicitly future/inactive in canonical model/predict APIs,
  - chain-type compositional labels use `class_I_beta` / `class_II_beta`,
  - peptide minimal-epitope boundary is 8-15.
- Verification:
  - `pytest -q tests/test_presto.py tests/test_training_e2e.py tests/test_predictor.py tests/test_tokenizer.py` passed (`96 passed`).
  - `pytest -q tests/test_checkpointing.py` passed (`2 passed`).
- Local training smoke run succeeded:
  - command: unified training on `artifacts/local_runs/merged_small_multimodal_20260224.tsv` with explicit small caps and `1` epoch.
  - artifacts: `artifacts/local_runs/unified_small_20260224/{metrics.csv,metrics.jsonl,config.json,presto_small.pt}`.
  - headline: train loss `98.1489`, val loss `3.9776`, checkpoint saved.
- Modal larger-run status:
  - attempted multiple launches from current workspace code; blocked by repeated cold image rebuild/dependency install cycles in this environment before reaching reliable training completion.
  - therefore convergence analysis used the latest completed large Modal run artifacts already present:
    - `modal_runs/iedb-2k-10ep-20260216i/metrics.csv` and corresponding plots.
- Convergence assessment from completed large Modal run (`iedb-2k-10ep-20260216i`):
  - global loss decreased strongly and smoothly: train `35.0227 -> 4.3950`, val `6.3021 -> 0.7847` across epochs `1..10`.
  - per-task losses improved on train/val (`binding`, `elution`, `t_half`, `tm`); `tcell` improved modestly (`~0.70 -> ~0.64`), suggesting harder/noisier signal.
  - uncertainty log-variances stayed bounded (no divergence/explosion), indicating stable multi-task balancing.
  - overall: this completed run appears convergent without obvious instability.
- Sanity controls (`SLLQHLIGL`) using the newly trained canonical local checkpoint:
  - `HLA-A*02:01`: `presentation_prob=0.9489`, `binding_prob=0.0100`, `processing_prob=0.4867`.
  - `HLA-A*24:02`: `presentation_prob=0.9489`, `binding_prob=0.0100`, `processing_prob=0.4867`.
  - interpretation: no practical separation between the positive/negative control alleles in this small local model; expected control ordering is not yet learned in this smoke checkpoint.

---

# Debug Binding/Presentation Consistency + Allele Conditioning

## Spec

User reported:
- high `presentation_prob` with low `binding_prob` and `processing_prob`,
- identical `binding_prob` across `HLA-A*02:01` and `HLA-A*24:02`,
- suspicion that inference ignores MHC.

## Plan

- [x] Reproduce and isolate the two failure modes from current codepath
  - [x] unresolved allele fallback tokenization path (`HLA-A*02:01` -> AA tokenizer)
  - [x] weak-affinity KD saturation path that collapses `binding_prob`
- [x] Patch model/inference behavior
  - [x] Prevent silent raw-allele token fallback in predictor for unresolved allele names
  - [x] Fix KD upper-cap handling so weak binders do not collapse to one constant log10(KD)
  - [x] Add explicit messaging/guardrails for unresolved allele lookup
- [x] Add/adjust regression tests covering:
  - [x] unresolved allele behavior
  - [x] KD saturation regression
  - [x] A*02:01 vs A*24:02 path using resolved MHC sequences
- [x] Run focused tests and a quick inference sanity check
- [x] Record final findings and remaining model-training limitations in review

## Review

- Root causes confirmed:
  - unresolved allele fallback: `Predictor._get_mhc_sequence` previously tokenized raw allele strings as AA text when lookup was missing.
  - KD saturation: `Presto.forward` hard-clamped KD at max before smooth capping, collapsing weak binders to one constant (`~4.30685` log10 nM).
- Code changes:
  - `inference/predictor.py`: added strict allele-resolution guardrails, optional index-backed lookup (`index_csv`), default index autoload support, and unresolved-allele error path.
  - `models/presto.py`: removed hard KD upper clamp before `derive_affinity_observables`; retained smooth upper bound behavior.
- Regression tests added:
  - `tests/test_predictor.py`: strict unresolved-allele raises, non-strict fallback path.
  - `tests/test_presto.py`: KD soft-cap regression verifies weak-affinity values are no longer collapsed by hard pre-clamp.
- Verification:
  - `pytest -q tests/test_predictor.py tests/test_presto.py` -> `77 passed`.
- Sanity check on local checkpoint (`artifacts/local_runs/unified_small_20260224/presto_small.pt`) after fixes:
  - `SLLQHLIGL + HLA-A*02:01`: `binding_prob=0.001615809`, `processing_prob=0.486672997`, `presentation_prob=0.625911176`.
  - `SLLQHLIGL + HLA-A*24:02`: `binding_prob=0.001615828`, `processing_prob=0.486671925`, `presentation_prob=0.625781000`.
  - unresolved allele in strict mode now errors with actionable message.
- Remaining limitation:
  - A*02:01 vs A*24:02 separation is now non-identical but still tiny in this small local checkpoint, indicating limited allele discrimination from the smoke-trained model rather than pure inference-path collapse.

---

# Class Conditioning Refactor (Default Sequence-Inferred pI/pII)

## Spec

User requirement:
- do not persist an implicit `"unknown"` MHC-class embedding through the network by default;
- default behavior should infer class from MHC chain sequences and use inferred `pI/pII` to mix class-specific presentation terms;
- keep user override simple (`mhc_class` = `I`/`II`) and keep soft `pI/pII` internal only.

## Plan

- [x] Refactor model class-conditioning path
  - [x] Remove implicit `"unknown"` class embedding injection when class is absent
  - [x] Keep explicit class embedding only when class is explicitly provided
- [x] Refactor predictor default behavior
  - [x] Stop forcing string class override into model when user does not explicitly provide class
  - [x] Keep class inference for class-I beta2m assembly only
  - [x] Keep user-facing override as hard class only (`I`/`II`)
- [x] Keep soft class probabilities internal
  - [x] remove user-facing soft `pI/pII` inputs from predictor/CLI
  - [x] keep internal inferred `mhc_class_probs` for class mixing/reporting
- [x] Add regression tests
  - [x] predictor default path uses inferred class probs (no hard class override)
  - [x] predictor hard class override remains supported
  - [x] model path no longer injects unknown class embedding by default
- [x] Run focused tests and record review notes

## Review

- Implemented behavior now matches the simplified requirement:
  - default inference does **not** force class labels from caller/allele names;
  - soft class uncertainty is inferred internally from chain sequences and used in class mixing;
  - user override remains simple and disjoint (`mhc_class="I"` or `"II"`).
- Code changes:
- `models/presto.py`: `_build_single_stream` no longer injects `"unknown"` class embedding when class is absent; it uses zero class-conditioning unless explicit class is provided.
  - `inference/predictor.py`: default path passes `mhc_class=None` to model (class inferred internally), while still using inferred class only for beta2m assembly fallback.
  - `cli/main.py` + `cli/predict.py`: removed user-facing soft class-probability options.
- Regression tests:
  - `tests/test_predictor.py`: validates default model-class inference path and hard class override path.
  - `tests/test_presto.py`: validates no implicit unknown-class embedding when class isn’t provided.
- Verification:
  - `pytest -q tests/test_predictor.py tests/test_presto.py tests/test_predict_cli.py` -> `84 passed`.
- Sanity check on local checkpoint (`SLLQHLIGL`, `HLA-A*02:01`):
  - default inferred class path: `binding_prob=0.001619254`, `processing_prob=0.320803523`, `presentation_prob=0.000294732`.
  - forced class-I path: `binding_prob=0.001615809`, `processing_prob=0.486672997`, `presentation_prob=0.625911176`.
  - this confirms the previous high presentation issue was dominated by hard class forcing, not by inferred-class default.
- Note: this intermediate state was later simplified further by fully removing token-level class embedding in the next section.

---

# Remove Token-Level Class Embedding (Use pI/pII Only)

## Spec

User preference:
- remove global/token-level MHC class embedding entirely;
- infer class uncertainty (`pI/pII`) from chain sequences internally;
- keep optional user class override simple/hard (`I` or `II`);
- class influence should come via class-probability mixing/gating only.

## Plan

- [x] Remove `mhc_class_cond_embed` usage from model stream construction
- [x] Remove `mhc_class_id` plumbing used only for token-level class conditioning
- [x] Update tests/docs that assume presence of class embedding
- [x] Run focused tests (`test_presto`, `test_predictor`, `test_predict_cli`)

## Review

- `models/presto.py`:
  - removed `mhc_class_cond_embed` and all `mhc_class_id` stream-plumbing;
  - global token conditioning now uses species + chain-completeness only;
  - `mhc_class` continues to affect only downstream class-probability override/mixing;
  - added `_load_from_state_dict` shim to drop legacy `mhc_class_cond_embed.weight` for old checkpoint compatibility.
- `tests/test_presto.py`:
  - updated global-conditioning expectations (no class embedding table);
  - replaced unknown-class embedding test with signature-level guard (`_build_single_stream` has no `mhc_class_id`).
- `docs/design.md`:
  - removed class from global conditioning embedding description/code block;
  - clarified `mhc_class` is optional hard override for downstream class-specific mixing, while default class is inferred from chains.
- Verification:
  - `pytest -q tests/test_presto.py tests/test_predictor.py tests/test_predict_cli.py` -> `84 passed`.

---

# Retrain + Re-eval SLLQHLIGL Controls

## Spec

User request:
- retrain after latest class-conditioning simplification;
- re-run sanity checks for `SLLQHLIGL` on:
  - `HLA-A*02:01` (positive control),
  - `HLA-A*24:02` (negative control).

## Plan

- [x] Launch a fresh local unified training run using the same small bounded dataset/config used previously
- [x] Run presentation predictions for both control alleles from the new checkpoint
- [x] Record metrics and control outputs in review

## Review

- Local retrain command (5 epochs, bounded dataset) completed:
  - checkpoint: `artifacts/local_runs/unified_small_20260226_retrain/presto_small.pt`
  - run dir: `artifacts/local_runs/unified_small_20260226_retrain`
  - best validation loss: `3.6451817750930786`
  - epoch losses:
    - epoch 1: train `107.0320`, val `4.0675`
    - epoch 2: train `90.1276`, val `5.2392`
    - epoch 3: train `70.2243`, val `5.6483`
    - epoch 4: train `54.0141`, val `4.7413`
    - epoch 5: train `60.8371`, val `3.6452`
- Re-eval on `SLLQHLIGL` (default class inference, index-backed allele resolution):
  - `HLA-A*02:01`:
    - `processing_prob=0.0394527465`
    - `binding_prob=0.0079197282`
    - `presentation_prob=0.0043406878`
  - `HLA-A*24:02`:
    - `processing_prob=0.0390903875`
    - `binding_prob=0.0079237005`
    - `presentation_prob=0.0042436179`
- Outcome:
  - both controls now have low presentation probability (no longer the earlier high-presentation inconsistency),
  - allele separation remains very small in this bounded local run.

---

# Track A0201/SLLQHLIGL Affinity During Training

## Spec

User question:
- is low predicted affinity due to MHC sequence not being used well?
- does `HLA-A*02:01` + `SLLQHLIGL` affinity improve over training?
- track this over mini-batches/epochs.

## Plan

- [x] Run an instrumented local training trace that logs probe predictions after each mini-batch
- [x] Capture per-epoch train/val loss alongside probe affinity trajectory
- [x] Compare probe trajectory and identify whether affinity improves over time

## Review

- Generated probe artifacts:
  - `artifacts/local_runs/unified_small_20260226_probe/a0201_sllqhligl_trace.csv`
  - `artifacts/local_runs/unified_small_20260226_probe/epoch_losses.csv`
- Setup matched bounded local unified config (same caps; includes 10x records when present).
- Probe trajectory (`SLLQHLIGL` + `HLA-A*02:01`):
  - init: `KD_log10=4.9551` (`~90.2 uM`), `binding_prob=0.001584`
  - epoch 1 end: `4.9465` (`~88.4 uM`), `0.001624`
  - epoch 2 end: `4.8619` (`~72.8 uM`), `0.002066`
  - epoch 3 end: `4.5336` (`~34.2 uM`), `0.005262`
  - epoch 4 end: `4.1123` (`~13.0 uM`), `0.017325` (best in trace)
  - epoch 5 end: `4.3851` (`~24.3 uM`), `0.008023`
- Conclusion from trace:
  - affinity prediction does improve substantially through epoch 4, then regresses by epoch 5;
  - so this probe is train-sensitive, but optimization on the small mixed-task setup is not monotonic for this specific pair.
- Data coverage note:
  - bounded small merged training file used in local runs contains no `SLLQHLIGL` rows,
  - full merged corpus does contain multiple positive `SLLQHLIGL + HLA-A*02:01` elution entries.

---

# Built-In Probe Tracking + 10-Epoch Large Run

## Spec

User request:
- make training track `SLLQHLIGL` against `HLA-A*02:01` and `HLA-A*24:02`;
- produce affinity-over-epoch plot;
- run a larger 10-epoch training run with current architecture (no class embedding) and show behavior.

## Plan

- [x] Add probe tracking to unified training loop with per-epoch metrics logging
- [x] Emit probe artifacts (`probe_affinity_over_epochs.csv/.json/.png`) in run-dir
- [x] Wire CLI flags/defaults for probe tracking and controls
- [x] Run parser/unit checks for touched CLI/training config paths
- [x] Launch 10-epoch larger run and collect probe trajectories
- [ ] Summarize A*02:01 vs A*24:02 affinity behavior over epochs

## Review

- Code changes:
  - `scripts/train_iedb.py` now computes fixed probe metrics each epoch and logs them under split `probe`.
  - default probe config is `SLLQHLIGL` vs `HLA-A*02:01,HLA-A*24:02`.
  - per-run artifacts now include:
    - `probe_affinity_over_epochs.csv`
    - `probe_affinity_over_epochs.json`
    - `probe_affinity_over_epochs.png` (when matplotlib is available)
  - `cli/main.py` + `scripts/train_iedb.py` expose probe flags:
    - `--track-probe-affinity` / `--no-track-probe-affinity`
    - `--probe-peptide`
    - `--probe-alleles`
    - `--probe-plot-file`
  - packaging fix: `pyproject.toml` now includes `tqdm` runtime dependency for Modal/clean installs.
- Validation:
  - `pytest -q tests/test_train_cli.py` -> `12 passed`
  - `pytest -q` targeted `test_train_iedb` arg-resolution tests -> `4 passed`
  - local probe-smoke run produced expected artifacts in `artifacts/local_runs/probe_smoke_20260226/`.
- Larger-run execution status:
  - Modal large canonical dataset (`/data/merged_canonical_large_20260224a.tsv`, ~146k rows) starts correctly with probe tracking.
  - full 10-epoch default settings are multi-hour in this environment (thousands of batches/epoch with synthetic augmentation), so final 10-epoch trajectory capture is still pending.

### 2026-02-26 Active 10-Epoch Full Run (No Class Embedding)

- Active run details:
  - Modal app: `ap-JrMONfejUNu35iff9AeRja`
  - run-id: `unified-full10ep-probe-fast64-20260226d`
  - checkpoint: `presto_unified_full10ep_probe_fast64.pt`
  - dataset: `/data/merged_canonical_large_20260224a.tsv` (146,110 merged rows scanned)
  - index: `/data/mhc_index.csv`
  - probe tracking: `SLLQHLIGL` vs `HLA-A*02:01,HLA-A*24:02`
  - synthetic augmentation: disabled (all synthetic ratios set to 0)
  - model/runtime profile: `d_model=64, n_layers=1, n_heads=4, batch_size=1024`
- Observed runtime from startup logs:
  - `Total samples: 156819`
  - `Train batches: 123`, `Val batches: 31`
  - early throughput ~`145` samples/sec, implying roughly multi-hour wall-clock for full 10 epochs.

---

# Modal 20M Sweep + Live Monitoring

## Spec

User request:
- run the 20M sweep on Modal;
- provide richer real-time monitoring, ideally visible on modal.com / app logs;
- clarify whether Modal has a W&B-like equivalent.

## Plan

- [x] Extend Modal training launcher with a native 20M sweep function
- [x] Add structured per-epoch metric logs emitted during remote training
- [x] Launch a live Modal sweep smoke run and verify structured logging appears
- [x] Launch a second sweep run with safer memory settings to compute real drop metrics
- [x] Record run IDs/artifact paths and monitoring workflow

## Review

- Implemented in `scripts/train_modal.py`:
  - Added `sweep_20m_runs(...)` Modal function to run near-20M candidate sweeps directly on Modal.
  - Added structured epoch log emitter in `_run_command(...)` that parses `metrics.csv` and prints:
    - `MODAL_METRIC {...}` with `epoch`, `train_loss`, `val_loss`, and selected probe metrics.
  - Added sweep summary artifact writers:
    - `/checkpoints/<sweep_id>/summary.json`
    - `/checkpoints/<sweep_id>/summary.csv`
- Validation:
  - `python -m py_compile scripts/train_modal.py scripts/sweep_20m_models.py`
  - `pytest -q tests/test_sweep_20m_models.py` -> `3 passed`
- Modal sweep runs:
  - Run 1 app: `ap-U8lo52okmEITSa9LysAXFt`
    - sweep id: `sweep20m-live-20260226-20260226T171152Z`
    - candidate `d224_l4_h8_p20388418` failed OOM at `batch_size=256`
    - candidate `d256_l2_h8_p21826466` completed (1 epoch), and emitted `MODAL_METRIC {...}`.
    - downloaded summary artifacts to:
      - `modal_runs/sweep20m-live-20260226-20260226T171152Z/summary.json`
      - `modal_runs/sweep20m-live-20260226-20260226T171152Z/summary.csv`
  - Run 2 app: `ap-zrOed9A4fuloeoxEsdDK1J`
    - sweep id: `sweep20m-live2-20260226-20260226T171416Z`
    - rerun with `batch_size=128`, `epochs=2` to avoid OOM and enable non-NaN drop-rate ranking.
    - confirmed live `MODAL_METRIC {...}` lines appear after epoch boundaries.

---

# 20M Hyperparameter Sweep Script (Loss-Drop Speed)

## Spec

User request:
- write a script that creates ~20M-parameter model configurations across different hyperparameters;
- train each configuration for short runs;
- visualize which configurations show the fastest loss decrease.

## Plan

- [x] Add `scripts/sweep_20m_models.py` with:
  - parameter-count based candidate generation around a target param budget;
  - subprocess training launcher for `presto train unified`;
  - metrics aggregation from `metrics.csv` per run;
  - ranking by loss-drop speed and plot generation.
- [x] Add outputs:
  - per-run raw metadata (`runs.json`);
  - summarized ranking table (`summary.csv`);
  - plots (`val_loss_curves.png`, `loss_drop_speed.png`, `params_vs_speed.png`).
- [x] Add a focused unit test for:
  - candidate selection near target params;
  - loss-speed summarization behavior.
- [x] Run targeted tests and record results.

## Review

- Added `scripts/sweep_20m_models.py`:
  - discovers candidate architectures in a parameter band around `--target-params` (default 20M);
  - computes trainable parameter counts directly from `Presto`;
  - launches per-candidate `presto train unified` runs with configurable shared training args;
  - parses `metrics.csv` and computes per-run speed summaries (`drop_per_epoch`, linear `slope`, `speed`);
  - ranks runs by selected metric (`--ranking-metric`, default `val_drop_per_epoch`);
  - writes sweep artifacts:
    - `summary.csv`
    - `runs.json`
    - `val_loss_curves.png`, `loss_drop_speed.png`, `params_vs_speed.png` (when matplotlib + successful runs).
- Added tests in `tests/test_sweep_20m_models.py`:
  - candidate generation respects param band and target-distance ordering;
  - loss-series summarization reports expected drop/slope/speed;
  - empty-series summary returns NaN metrics safely.
- Verification:
  - `pytest -q tests/test_sweep_20m_models.py` -> `3 passed`
  - dry-run smoke:
    - `python -m presto.scripts.sweep_20m_models --dry-run --max-candidates 3 --layer-min 3 --layer-max 4 --d-models 192,224,256 --heads 4,8,16 --sweep-dir artifacts/local_sweeps/sweep20m_dryrun_test`
    - script produced expected planning outputs and artifact files (`summary.csv`, `runs.json`).

---

# 10x Naming Canonicalization (User Correction)

## Spec

User request:
- always refer to this modality as `10x` and never `tenx` in user-facing surfaces.

Scope:
- CLI args/help text and config keys used by active training paths;
- dataset sample IDs / source tags that can appear in logs and metrics;
- tests that assert old naming;
- remove legacy `tenx` terminology from active source paths.

## Plan

- [x] Update argument/config resolution to canonical `10x` names.
- [x] Update loader sample metadata IDs/tags from `tenx_*` to `10x_*` where user-visible.
- [x] Update tests to assert canonical `10x` naming.
- [x] Run targeted tests for CLI, loader, and training arg resolution.
- [x] Add review notes and caveats.

## Review

- Canonicalized unified training flags and config keys to:
  - `--10x-file` / `sc10x_file`
  - `--max-10x` / `max_10x`
- Updated both parser entry points:
  - `scripts/train_iedb.py`
  - `cli/main.py`
- Updated loader-facing naming:
  - record type renamed to `Sc10xVDJRecord`
  - dataset argument renamed to `sc10x_records`
  - sample IDs now use `10x_*` prefixes
- Updated config + tests:
  - `conf/train/default.yaml` now uses `max_10x`
  - tests in `test_train_cli.py`, `test_train_iedb.py`, `test_loaders.py`, `test_downloaders.py` updated to canonical names
- Validation:
  - `pytest -q tests/test_train_cli.py tests/test_train_iedb.py tests/test_loaders.py tests/test_downloaders.py` -> `88 passed`

---

# Sampler Reweight + Synthetic Negative Audit

## Spec

User request:
- verify whether binding KD entries are truly scarce in source/merged data;
- avoid overweighting rare assay tasks in balanced batches;
- prefer proportional per-task batch composition with a minimum of one sample per task;
- confirm synthetic negatives are always on and enumerate all negative types currently generated.

## Plan

- [x] Measure KD counts in merged source data (full + capped training settings).
- [x] Update `BalancedMiniBatchSampler` task quota policy to proportional-with-min-one.
- [x] Add/adjust tests to lock in new quota behavior.
- [x] Run targeted loader/training parser tests.
- [x] Summarize synthetic-negative generation modes and sources.

## Review

- KD scarcity confirmed from merged corpus (`modal_runs/merged_canonical_large_20260224a.tsv`):
  - full load (`max_* = 0`): `binding=60,000`, with strict `"dissociation constant kd"` only `34` records.
  - capped run profile (`max_binding=4000,...`): strict `"dissociation constant kd"` only `3` records.
  - after train/val split under this capped run, train observed `binding_kd=2` (consistent with prior logs).
- Updated `BalancedMiniBatchSampler` to use proportional task quotas with minimum 1 per task per batch:
  - old behavior: near-equal quotas by task when `n_tasks <= batch_size`;
  - new behavior: `min 1` per task + remaining slots allocated by task prevalence.
- Added a new loader test to lock quota behavior:
  - rare task gets one slot while dominant task gets remaining slots in a batch.
- Synthetic negatives are now left enabled by default for 20M Modal sweeps:
  - `scripts/train_modal.py::sweep_20m_runs(... synthetic_negatives=True)`.
- Renamed sweep synthetic toggle to positive form:
  - `synthetic_negatives` (default true) replaces `disable_synthetic_negatives`.
  - compatibility bridge kept for existing callers in Modal/sweep scripts.
- Binding synthetic mode labels now use explicit names:
  - `peptide_scramble`
  - `peptide_random`
  - `mhc_scramble`
  - `mhc_random`
  - `no_mhc_alpha`
  - `no_mhc_beta`
- Processing synthetic negatives now use context-corruption modes (instead of pure random-only):
  - `flank_shuffle`
  - `peptide_scramble`
- Validation:
  - `pytest -q tests/test_loaders.py tests/test_train_iedb.py tests/test_train_cli.py tests/test_downloaders.py` -> `88 passed`.
  - `pytest -q tests/test_sweep_20m_models.py tests/test_train_iedb.py tests/test_loaders.py tests/test_train_cli.py tests/test_downloaders.py` -> `92 passed`.

---

# Synthetic Negative Naming/Mode Clarity Cleanup

## Spec

User request:
- avoid negative-form control naming like `disable_synthetic_negatives`;
- use clear, explicit synthetic-negative mode labels and semantics;
- avoid cryptic abbreviations (`rp_mr`) and clarify `random` vs `scramble`;
- keep processing negatives biologically aligned with processing (not just blanket no-binding constructs).

## Plan

- [x] Replace remaining public `no_b2m` synthetic-negative option naming with canonical `no_mhc_beta` terminology while preserving hidden backward-compatible aliases.
- [x] Keep `synthetic_negatives` as the public positive-form sweep toggle; remove public parser exposure of legacy disable/enable aliases.
- [x] Update docs to enumerate explicit binding/elution/processing synthetic modes and random-vs-scramble semantics.
- [x] Update tests for renamed function parameters/options where needed.
- [x] Run focused tests for synthetic augmentation and CLI parser wiring.

## Review

- Updated canonical public option naming:
  - `--synthetic-class-i-no-mhc-beta-negative-ratio` is now the primary CLI/config key.
  - legacy `--synthetic-class-i-no-b2m-negative-ratio` remains as hidden alias for compatibility.
- Updated sweep controls:
  - public toggle remains positive form (`--synthetic-negatives` / `--no-synthetic-negatives`);
  - removed public exposure of old disable/enable alias flags from sweep CLI;
  - Modal sweep internals still accept legacy `disable_synthetic_negatives` only as compatibility keyword.
- Updated docs (`docs/training_spec.md`) to explicit mode names and semantics:
  - binding: `peptide_scramble`, `peptide_random`, `mhc_scramble`, `mhc_random`, `no_mhc_alpha`, `no_mhc_beta`;
  - elution: `peptide_random_mhc_real`, `peptide_real_mhc_random`, `peptide_random_mhc_random`;
  - processing: `flank_shuffle`, `peptide_scramble`;
  - clarified `random` (de novo generation/sampling) vs `scramble` (permutation).
- Validation:
  - `pytest -q tests/test_train_iedb.py tests/test_loaders.py tests/test_train_cli.py tests/test_sweep_20m_models.py` -> `60 passed`.

---

# Remove Legacy Synthetic-Negative Compatibility Paths

## Spec

User correction:
- remove legacy compatibility code instead of keeping hidden aliases/keyword bridges;
- canonical names should be the only supported path for synthetic-negative controls.

## Plan

- [x] Remove legacy keyword bridge `disable_synthetic_negatives` from Modal sweep entrypoint.
- [x] Remove legacy CLI/config aliases for class-I no-beta synthetic ratio (`*_no_b2m_*`) and keep only `*_no_mhc_beta_*`.
- [x] Remove backward-compatible synthetic augmentation stats alias key `no_b2m`; keep only `no_mhc_beta`.
- [x] Update/replace tests that currently assert legacy alias behavior.
- [x] Run focused tests for train CLI + synthetic augmentation + loaders/sweep.

## Review

- Removed compatibility-only sweep keyword handling:
  - deleted `disable_synthetic_negatives` bridge code in `scripts/train_modal.py::sweep_20m_runs`.
- Removed synthetic no-beta legacy aliases:
  - deleted hidden CLI alias `--synthetic-class-i-no-b2m-negative-ratio` from `scripts/train_iedb.py` and `cli/main.py`;
  - deleted config-key migration from `synthetic_class_i_no_b2m_negative_ratio` to `synthetic_class_i_no_mhc_beta_negative_ratio` in `scripts/train_iedb.py`.
- Removed backward-compatible binding augmentation stats alias:
  - `augment_binding_records_with_synthetic_negatives` now emits only `no_mhc_beta` (no `no_b2m` key).
- Tests updated:
  - removed assertions depending on `stats[\"no_b2m\"]` in `tests/test_train_iedb.py`;
  - removed legacy alias parser test in `tests/test_train_cli.py`.
- Verification:
  - `pytest -q tests/test_train_iedb.py tests/test_loaders.py tests/test_train_cli.py tests/test_sweep_20m_models.py` -> `59 passed`.
  - `python -m py_compile scripts/train_modal.py scripts/train_iedb.py cli/main.py tests/test_train_iedb.py tests/test_train_cli.py` passed.

---

# Synthetic-Negative Visibility + 20M Modal Sweep Refresh

## Spec

User request:
- confirm all synthetic-negative categories are enabled;
- add an easy-to-find table enumerating all synthetic-negative categories/modes;
- rerun Modal 20M parameter sweep to compare convergence speed;
- provide A*02:01 vs A*24:02 (`SLLQHLIGL`) affinity-trajectory plots for best and worst hyperparameter runs.

## Plan

- [x] Add visible synthetic-negative table to `README.md` (with category, modes, controls/defaults, supervision target).
- [x] Add parser-default test that synthetic-negative category ratios are all enabled (>0) in unified training defaults.
- [x] Run focused tests for touched docs/tests and training parser.
- [x] Launch fresh Modal sweep (`sweep_20m_runs`) with explicit synthetic-negative ratios and probe tracking enabled.
- [x] Fetch sweep artifacts from Modal volume, identify best/worst by ranking metric, and collect paths to `probe_affinity_over_epochs` plots.
- [x] Summarize convergence ranking and report best/worst A*02:01 vs A*24:02 probe behavior vs expected KD ranges.

## Review

- Added an easy-to-find synthetic-negative table to `README.md` with:
  - all categories (`binding`, `elution`, `processing`, `cascade`),
  - explicit mode names,
  - default unified flags/ratios,
  - and random-vs-scramble semantics.
- Added parser default guard in `tests/test_train_cli.py`:
  - verifies all synthetic-negative category ratios are enabled (`> 0`) by default.
- Focused verification:
  - `pytest -q tests/test_train_cli.py tests/test_train_iedb.py tests/test_loaders.py tests/test_sweep_20m_models.py` -> `59 passed`.
- Modal sweep rerun:
  - app: `ap-O0EDRf4QPUGaMD80T1Aws6`
  - sweep dir: `sweep20m-snfull-bs64-20260226-20260226T193011Z`
  - explicit synthetic-negative args passed for all categories:
    - binding/no-mhc-beta/elution/processing/cascade-elution/cascade-tcell all non-zero.
  - initial attempt with `batch_size=256` failed OOM; rerun at `batch_size=64` completed.
- Convergence ranking (`val_drop_per_epoch`, successful runs):
  - best: `d224_l5_h4_p21598466` (`0.04573`)
  - 2nd: `d224_l4_h8_p20388418` (`0.03116`)
  - 3rd: `d224_l5_h8_p21598466` (`0.00881`)
  - worst successful: `d224_l4_h4_p20388418` (`0.00288`)
  - failed: `d224_l4_h16_p20388418`, `d224_l5_h16_p21598466` (CUDA OOM).
- Best/worst probe affinity artifacts (local):
  - sweep summary:
    - `modal_runs/sweep20m-snfull-bs64-20260226-20260226T193011Z/summary.csv`
    - `modal_runs/sweep20m-snfull-bs64-20260226-20260226T193011Z/summary.json`
  - raw probe trajectories:
    - best: `04_d224_l5_h4_p21598466_probe_affinity_over_epochs.csv`
    - worst: `01_d224_l4_h4_p20388418_probe_affinity_over_epochs.csv`
  - generated plots:
    - `analysis/convergence_ranking_val_drop_per_epoch.png`
    - `analysis/best_d224_l5_h4_probe_affinity.png`
    - `analysis/worst_d224_l4_h4_probe_affinity.png`
- Observed probe KD behavior vs expectation:
  - expected: A*02:01 ~8-10 nM; A*24:02 >10 uM (10-25 uM acceptable).
  - observed (best/worst runs): both alleles remain ~6.5-19 uM and very close to each other (small/no separation).
  - interpretation: current 20M sweep settings improve loss speed differences, but do not yet achieve the desired allele-discriminative affinity calibration for this control pair.

---

# Synthetic-Negative Simplification + GPU Memory Sizing

## Spec

User request:
- simplify synthetic-negative configuration so users do not need to reason about separate binding/elution/processing/cascade knobs for non-binding consequences;
- keep processing negatives explicit (processing can be independent of pMHC binding);
- quantify practical GPU capacity in terms of maximum batch rows and approximate memory per row for the 20M architecture sweep context;
- clarify how `max-*` dataset caps relate to GPU memory and epoch size.

Design decisions for this implementation:
- expose one primary synthetic-negative rate knob for non-binding pMHC negatives and downstream propagation;
- keep one explicit processing-negative knob;
- preserve existing synthetic negative mode generation, but derive downstream negative synthesis rates from the primary pMHC knob so users do not set multiple downstream ratios;
- update docs/CLI help/examples to reflect simplified controls and remove redundant user-facing flags.

## Plan

- [x] Introduce simplified synthetic-negative CLI/API surface in `scripts/train_iedb.py` and `cli/main.py`:
  - [x] add canonical `--synthetic-pmhc-negative-ratio` (primary);
  - [x] keep explicit `--synthetic-processing-negative-ratio`;
  - [x] remove user-facing independent `--synthetic-elution-negative-ratio`, `--synthetic-cascade-elution-negative-ratio`, `--synthetic-cascade-tcell-negative-ratio` knobs and compute them from the primary ratio.
- [x] Update internal augmentation wiring to derive downstream negative generation from `synthetic_pmhc_negative_ratio` and document mapping in logs.
- [x] Update tests (`tests/test_train_cli.py`, `tests/test_train_iedb.py`, `tests/test_sweep_20m_models.py`) to the simplified knobs and default expectations.
- [x] Update documentation (`README.md`, `docs/training_spec.md`) with the simplified synthetic-negative specification and explicit category table.
- [x] Run targeted unit tests for modified parser/augmentation/sweep code.
- [x] Run a GPU memory probe on Modal (20M model) sweeping batch size until OOM and record:
  - [x] largest stable batch size;
  - [x] OOM threshold;
  - [x] peak allocated/reserved memory and approximate bytes-per-row.
- [x] Summarize results:
  - [x] explain why full dataset size does not need to fit in GPU memory;
  - [x] provide concrete guidance for `max-*` caps and full-corpus epoch training.

## Review

- Simplified synthetic-negative interface implemented:
  - new primary flag `--synthetic-pmhc-negative-ratio` replaces separate user-facing binding/elution/cascade ratio flags;
  - `--synthetic-processing-negative-ratio` remains explicit;
  - downstream elution/cascade synthetic rates are derived internally (`0.5x` each) from pMHC ratio;
  - class-I no-beta negatives remain explicit via `--synthetic-class-i-no-mhc-beta-negative-ratio`.
- Updated callsites and defaults:
  - parsers: `scripts/train_iedb.py`, `cli/main.py`;
  - sweep launchers: `scripts/train_modal.py`, `scripts/sweep_20m_models.py`;
  - config: `conf/train/default.yaml`;
  - docs: `README.md`, `docs/training_spec.md`.
- Added runtime GPU memory instrumentation in `scripts/train_iedb.py`:
  - per-epoch logs now report `gpu_peak_allocated_gib`, `gpu_peak_reserved_gib`, and `gpu_peak_allocated_bytes_per_batch_row`.
- Modal memory probe results (`d_model=224, n_layers=5, n_heads=4`, canary profile, `/data/merged_canonical_large_20260224a.tsv`):
  - successful: batch sizes `64, 96, 112, 128, 160, 176`;
  - OOM: batch sizes `180, 192`;
  - largest stable observed batch size: `176`;
  - average allocated memory per batch row across successful runs: `~221.86 MiB/row`;
  - GPU capacity inferred from OOM traces: `~39.49 GiB` total.
- Data-size context:
  - local canonical merged corpus file: `data/merged_deduped.tsv` has `5,593,162` lines (~`5,593,161` data rows);
  - probe subset file used in Modal memory sweep: `modal_runs/merged_canonical_large_20260224a.tsv` has `146,111` lines.
- Verification:
  - `pytest -q tests/test_train_cli.py tests/test_train_iedb.py tests/test_sweep_20m_models.py` -> `41 passed`.
  - `python -m py_compile scripts/train_iedb.py cli/main.py scripts/train_modal.py scripts/sweep_20m_models.py` passed.

---

# Full-Data Throughput Bottleneck Profiling + Training Speedup

## Spec

User request:
- add performance logging that identifies where full-data training time is spent;
- use that information to speed up training.

Observed issue:
- full-data Modal run (`ap-c1W5Ig8zeYUfeE0b81fthN`) is using CUDA but progresses at ~394 sec/batch.

## Plan

- [x] Add epoch-level performance instrumentation in training loop:
  - [x] dataloader wait time per batch;
  - [x] compute-loss/forward time breakdown (main forward, MIL forward/loss, regularization);
  - [x] backward + optimizer time;
  - [x] derived percentages and per-batch averages.
- [x] Optimize large-dataset balanced sampling path:
  - [x] avoid scanning million-scale candidate pools per draw;
  - [x] sample bounded candidate subsets for weighted/batch-balanced selection.
- [x] Expose/enable DataLoader throughput controls for unified training:
  - [x] `--num-workers`;
  - [x] `--pin-memory` / `--no-pin-memory`.
- [x] Update parser/default wiring in both CLI entrypoints.
- [x] Add/adjust focused tests for parser + sampler behavior.
- [x] Run focused tests and static checks.
- [x] Relaunch full-data run with probe tracking enabled and collect first performance metrics snapshot.
- [x] Add real-time in-epoch perf logging (rolling window) so bottleneck can be monitored without waiting for epoch end.
- [x] Add non-blocking batch transfer path (`pin_memory` + `tensor.to(..., non_blocking=True)`) and benchmark impact.
- [x] Re-run short Modal GPU probe and record throughput + bottleneck readout.
- [x] Record review summary and recommended run settings.

## Review

- Code changes completed:
  - `scripts/train_synthetic.py`: added rolling perf window logs (`perf_log_interval_batches`), non-blocking batch transfer plumbing, and per-window inner compute breakdown (forward/MIL/regularization).
  - `data/collate.py`: `PrestoBatch.to(device, non_blocking=...)` support.
  - `scripts/train_iedb.py` + `cli/main.py` + `conf/train/default.yaml`: new `--perf-log-interval-batches` flag/default and train-loop wiring for non-blocking transfers.
  - `tests/test_train_cli.py`: updated defaults/flags assertions.
- Verification:
  - `python -m py_compile data/collate.py scripts/train_synthetic.py scripts/train_iedb.py cli/main.py tests/test_train_cli.py` passed.
  - `pytest -q tests/test_train_cli.py tests/test_train_iedb.py tests/test_loaders.py` passed (`57 passed`).
- Throughput improvement evidence:
  - baseline old full-data run (`ap-c1W5Ig8zeYUfeE0b81fthN`): ~`394 sec/batch`, `sps~0.3`.
  - optimized full-data run (`ap-Ul5YAGkcwXaZqpOUmwvWqI`) early progress snapshot: ~`1.0 sec/batch`, `sps~121` by batch ~400.
  - implied speedup: roughly `390x` faster batches versus the prior run.
- Bottleneck attribution from new live perf logs (Modal canary run `ap-ZuG991bMw1MX1IpHB7xA1C`, GPU, batch 128, workers 8):
  - epoch averages: `wait=0.045s`, `compute=0.214s`, `backward=0.107s`, `optim=0.010s` per batch.
  - epoch percentages: wait `9.6%`, compute `45.3%`, backward `22.5%`, optim `2.1%`.
  - rolling windows stabilized around compute-forward dominating (`compute ~49%`, backward ~27%, wait low single digits after warm-up).
  - conclusion: after sampler/loader fixes, training is compute-bound rather than data-loader-bound.
- GPU/memory snapshot from same canary:
  - `train_samples_per_sec=270.5` (epoch average).
  - `gpu_peak_allocated_gib=10.40`, `gpu_peak_reserved_gib=10.53`.
  - `gpu_peak_allocated_bytes_per_batch_row=87,271,848` (~`83.23 MiB/row`).
- Operational note:
  - full-profile detached run with the new logging (`ap-RWDgkjm5qQuZ3DSQHjx4DN`) was interrupted by Modal preemption before a stable long-window snapshot; stopped after confirming restart behavior.

---

# Retrain + Epoch Curves (Loss + SLLQHLIGL Affinity)

## Spec

User request:
- retrain with the current optimized pipeline;
- check whether additional bottlenecks remain;
- if not, provide epoch-vs-loss and epoch-vs-affinity curves for `SLLQHLIGL` (`HLA-A*02:01` and `HLA-A*24:02`).

## Plan

- [x] Launch a fresh Modal retraining run with:
  - [x] probe tracking enabled for `SLLQHLIGL` on `HLA-A*02:01,HLA-A*24:02`;
  - [x] perf profiling enabled (`profile_performance=true`, rolling perf windows).
- [x] Download run artifacts (`metrics.csv`, `probe_affinity_over_epochs.csv/json`) from checkpoint volume.
- [x] Quantify bottlenecks from per-epoch perf metrics:
  - [x] data wait vs compute vs backward vs optimizer.
- [x] Generate local plots:
  - [x] epoch vs train/val loss;
  - [x] epoch vs probe KD nM for `A*02:01` and `A*24:02`.
- [x] Summarize whether any new bottleneck is exposed and provide curve file paths/results.

## Review

- Retrain run:
  - Modal app: `ap-5iEbPRF7DOV7VJlaSoFl3y`
  - run id: `retrain-canary10-20260228`
  - profile: `canary`, epochs: `10`, batch size: `128`, `num_workers=8`, `pin_memory=true`, rolling perf windows every `5` batches.
- Artifacts downloaded:
  - `/tmp/retrain_canary10_20260228_metrics.csv`
  - `/tmp/retrain_canary10_20260228_probe.csv`
  - `/tmp/retrain_canary10_20260228_config.json`
- Curve outputs generated locally:
  - `artifacts/analysis/retrain_canary10_20260228/epoch_vs_loss.png`
  - `artifacts/analysis/retrain_canary10_20260228/epoch_vs_sllqhligl_affinity_kd_nM.png`
  - (supporting) `artifacts/analysis/retrain_canary10_20260228/epoch_vs_perf_breakdown_pct.png`
  - summary table: `artifacts/analysis/retrain_canary10_20260228/epoch_summary.csv`
- Bottleneck check (10-epoch averages):
  - wait `14.12%`, compute `45.69%`, backward `23.75%`, optimizer `1.77%`.
  - no new bottleneck detected; training remains compute-dominant.
- Loss trend:
  - train loss: `80.02 -> 22.54`
  - val loss: `3.043 -> 2.486`
- SLLQHLIGL probe KD trend:
  - `HLA-A*02:01`: `66.6 uM -> 44.1 uM`
  - `HLA-A*24:02`: `66.6 uM -> 44.2 uM`
  - both improved similarly; allele separation remained small throughout this run.

---

# pMHC Information-Flow Diagnostics During Training

## Spec

User request:
- track information flow during training to determine whether peptide-MHC interactions are being learned;
- if not, identify why not.

## Plan

- [x] Add per-epoch pMHC shuffle diagnostics on validation batches:
  - [x] baseline real-pair score statistics;
  - [x] MHC-shuffled metrics (same peptides, permuted MHC);
  - [x] peptide-shuffled metrics (same MHC, permuted peptides);
  - [x] both-shuffled metrics;
  - [x] interaction signal metric from differential decomposition.
- [x] Log diagnostics into epoch metrics (`metrics.csv/jsonl`) and console.
- [x] Add CLI controls:
  - [x] `--track-pmhc-flow` / `--no-track-pmhc-flow`
  - [x] `--pmhc-flow-batches`
  - [x] `--pmhc-flow-max-samples`
- [x] Add parser tests for the new flags/defaults.
- [x] Run focused tests.
- [x] Run a short training pass with real merged data and interpret diagnostics:
  - [x] whether MHC shuffle materially degrades binding metrics;
  - [x] whether peptide+MHC interaction term is positive and growing across epochs.

## Review

- Implemented `scripts/train_iedb.py::_evaluate_pmhc_information_flow`:
  - per-epoch counterfactual diagnostics over validation batches for:
    - real pairs,
    - MHC-shuffled pairs,
    - peptide-shuffled pairs,
    - both shuffled;
  - reports per-head metrics (`binding_logit/prob`, `presentation_logit/prob`, `processing_logit`, `KD_nM(log10)`):
    - absolute deltas for MHC/peptide/both perturbations,
    - interaction term magnitude (`real - mhc - pep + both`),
    - normalized variants and simple diagnostic status code.
- Integrated diagnostics into training epoch loop:
  - console summary each epoch with interpreted status,
  - persisted under `split=pmhc_flow` in `metrics.csv/jsonl`.
- Added CLI/config wiring:
  - `--track-pmhc-flow` / `--no-track-pmhc-flow`,
  - `--pmhc-flow-batches`,
  - `--pmhc-flow-max-samples`,
  - defaults added in `IEDB_DEFAULTS`, `cli/main.py`, and `conf/train/default.yaml`.
- Added tests:
  - parser defaults/overrides in `tests/test_train_cli.py`,
  - flow-diagnostic behavior tests in `tests/test_train_iedb.py` (peptide-dominant vs joint interaction dummy models).
- Verification:
  - `python -m py_compile scripts/train_iedb.py cli/main.py tests/test_train_cli.py tests/test_train_iedb.py`
  - `pytest -q tests/test_train_cli.py tests/test_train_iedb.py` -> `42 passed`.
- Short real-data diagnostic run:
  - command used real merged subset (`artifacts/local_runs/merged_small_multimodal_20260224.tsv`) with bounded per-assay caps and `3` epochs;
  - run dir: `artifacts/analysis/pmhc_flow_short_20260228e/run`;
  - extracted analysis:
    - summary table: `artifacts/analysis/pmhc_flow_short_20260228e/epoch_pmhc_flow_summary.csv`
    - loss curve: `artifacts/analysis/pmhc_flow_short_20260228e/epoch_vs_loss.png`
    - flow curve: `artifacts/analysis/pmhc_flow_short_20260228e/epoch_vs_pmhc_flow_binding_norms.png`
    - probe KD curve: `artifacts/analysis/pmhc_flow_short_20260228e/epoch_vs_probe_kd.png`
  - observed (binding-logit flow norms):
    - epoch 1: `mhc=1.0396`, `peptide=0.1080`, `interaction=0.0716`, `status=3`
    - epoch 2: `mhc=0.6554`, `peptide=0.1079`, `interaction=0.0960`, `status=3`
    - epoch 3: `mhc=0.6890`, `peptide=0.1089`, `interaction=0.0938`, `status=3`
  - interpretation:
    - MHC shuffle impact is consistently much larger than peptide shuffle impact in this run, indicating the model is sensitive to MHC context (not ignoring MHC);
    - interaction term remains positive/non-trivial across epochs, indicating learned joint peptide-MHC effects;
    - despite this, probe allele separation for `SLLQHLIGL` remains minimal over 3 epochs (A0201 and A2402 KD stay nearly equal in the weak-binding regime), so allele-specific discrimination for this control is still not learned to target levels.

---

# Strict MHC Sequence Resolution (No Allele-String Fallback)

## Spec

User request:
- unresolved MHC alleles in training must be a hard error;
- never use allele names as sequence inputs;
- enumerate unresolved edge cases explicitly instead of silently falling back;
- clarify numeric/allele-token behavior and continue with the broader training plan.

## Plan

- [x] Remove dataset fallback that returns raw allele names as `mhc_a` sequence.
- [x] Add strict unresolved-MHC validation before dataset construction:
  - [x] compute unresolved allele counts by modality/source;
  - [x] write unresolved report artifact when `run_dir` is set;
  - [x] raise with actionable summary by default.
- [x] Improve MHC index resolution aliases for common shorthand forms (e.g., low-field HLA, murine case variants) to reduce false unresolveds.
- [ ] Add optional explicit unresolved allowlist plumbing (empty by default) for future enumerated edge cases, while preserving strict default behavior.
- [x] Update CLI/config parser defaults and tests for strict behavior.
- [x] Re-run focused tests and verify strict mode errors on unresolved data.
- [x] Re-run a short training pass under strict mode and continue plan steps from that baseline.

## Review

- Fallback removal:
  - `PrestoDataset._get_mhc_sequence` now raises on unresolved allele when strict mode is enabled and never returns raw allele strings as sequence content.
  - Predictor non-strict path also no longer tokenizes unresolved raw allele strings; unresolved now maps to empty MHC sequence unless strict mode raises.
- Strict unresolved audit is now enforced in unified training:
  - `scripts/train_iedb.run` audits unresolved alleles before dataset construction and raises `RuntimeError` in strict mode.
  - unresolved reports are written to run dir: `unresolved_mhc_alleles.csv`, `unresolved_mhc_detail.csv`.
- CLI/config wiring:
  - Added `--strict-mhc-resolution` (default true) and `--allow-unresolved-mhc` in both `cli/main.py` and `scripts/train_iedb.py`.
  - Added `strict_mhc_resolution: true` in `conf/train/default.yaml`.
- Verification:
  - `pytest -q tests/test_train_cli.py tests/test_loaders.py tests/test_train_iedb.py tests/test_mhc_index.py tests/test_predictor.py` -> `119 passed`.
  - Strict smoke run on merged corpus with low caps:
    - command used `data/merged_deduped.tsv` + `data/mhc_index.csv` + strict defaults.
    - failed before training as intended with: `163 unresolved rows` and report artifacts under `artifacts/analysis/strict_mhc_smoke_20260228/`.
    - unresolved alleles in this smoke subset were concentrated in coarse/non-specific labels (e.g., `H2-AA*b/AB*b`, `H2-K*b`, `H2-D*b`, `H2-b class I`, `HLA-DR`, `HLA-A68`).
  - Added triage note with explicit unresolved buckets: `docs/notes/mhc_unresolved_edge_cases.md`.

---

# Strict Tokenization + X Zero Vector

## Spec

User preference:
- avoid silently mapping unfamiliar sequence characters to `<UNK>`;
- prefer hard errors on unfamiliar tokens in canonical paths;
- if ambiguity is present, use explicit `X` amino acid handling and keep it simple.

## Plan

- [x] Update tokenizer API to support explicit unknown-token policy, defaulting to strict error.
- [x] Keep compatibility mode for `<UNK>` mapping only when explicitly requested.
- [x] Set `X` amino-acid embedding row to fixed zero vector in canonical Presto model.
- [x] Add/adjust tests for strict tokenizer behavior, legacy compatibility, and zero-`X` embedding behavior.
- [x] Run focused tests for tokenizer/model/collate/inference codepaths.

## Review

- Tokenization behavior:
  - `Tokenizer` now defaults to `unknown_policy=\"error\"`; unfamiliar characters raise `ValueError`.
  - Legacy fallback remains available with `Tokenizer(unknown_policy=\"unk\")`.
- X-token representation:
  - `Presto` keeps `X` embedding fixed to zero (`AA_TO_IDX[\"X\"]`) at init and after checkpoint load.
  - Gradient hook zeros the `X` row gradient to keep the row fixed.
- Test updates:
  - tokenizer tests now assert strict-error default and legacy-UNK mode explicitly.
  - collate/predictor fixtures that used non-AA placeholders (`B2M`, `B2MSEQ`, protein with `J`) were updated to valid amino-acid strings.
  - added Presto regression test for fixed-zero `X` embedding row and zero gradient row.
- Verification:
  - `pytest -q tests/test_train_cli.py tests/test_loaders.py tests/test_train_iedb.py tests/test_mhc_index.py tests/test_tokenizer.py tests/test_collate.py tests/test_predictor.py tests/test_presto.py` -> `204 passed`.

# MHC Coverage Audit + Diagnostic Training Mode + Convergence/Flow Analysis

## Spec

User request:

- quantify training-data MHC sequence coverage after mouse-allele augmentation;
- report resolved vs missing MHC fractions and species distributions using the project's coarsened species categories;
- run training/analysis to verify epoch-wise learning, peptide-MHC information mixing, and SLLQHLIGL probe movement toward expected A0201 vs A2402 behavior;
- use a distinct diagnostic training mode to isolate data/architecture breakage;
- if diagnostic run reveals issues, fix root cause, then proceed to fuller training and report output-head + latent diagnostics.

## Plan

- [x] Add reusable MHC coverage reporting utilities in training pipeline:
  - [x] compute per-row resolved vs missing MHC across all relevant modalities;
  - [x] compute resolved/missing species distributions with coarse buckets (`human`, `murine`, `nhp`, `other`);
  - [x] emit machine-readable artifacts (`mhc_sequence_coverage.json`, `mhc_sequence_coverage.csv`) in run dir and concise console summary.
- [x] Add a distinct `diagnostic` unified training profile:
  - [x] wire parser/profile resolution (`--profile diagnostic`);
  - [x] enable stricter observability defaults (probe affinity + pmhc flow + perf profiling);
  - [x] keep strict MHC resolution defaulted on and document expected use.
- [x] Add/adjust tests:
  - [x] profile resolution tests for diagnostic profile;
  - [x] coverage report unit tests (fractions + coarse species buckets + artifact writing).
- [x] Run verification:
  - [x] focused tests for modified modules;
  - [x] local diagnostic training run with probe/pmhc flow tracking enabled and capture metrics artifacts.
- [x] Run extended training analysis:
  - [x] run a longer training job on Modal (`10` epochs, diagnostic profile, capped corpus) with probe + pmhc flow + output/latent stats;
  - [x] summarize epoch-vs-loss, epoch-vs-SLLQHLIGL probe affinities, pmhc_flow metrics over time;
  - [x] summarize per-output/latent trend indicators from logged metrics.
- [x] If a clear failure mode is detected, implement fix + re-run diagnostics; otherwise continue to fuller run and report final findings.

## Review

- Implemented coverage reporting + diagnostic mode in training code and CLI:
  - `scripts/train_iedb.py`: coverage audit/report writers, resolved-only filtering, diagnostic profile defaults, output/latent diagnostics.
  - `cli/main.py`: diagnostic profile + new filter/stats flags.
- Added tests and verified:
  - `pytest -q tests/test_train_iedb.py tests/test_train_cli.py` -> `52 passed`.
- Full-corpus coverage audit (local, merged corpus):
  - run dir: `artifacts/local_runs/coverage_diag_20260228b`.
  - pre-filter coverage:
    - rows considered: `5,000,531`
    - resolved: `2,942,582` (`58.85%`)
    - missing: `2,057,949` (`41.15%`)
  - pre-filter species by state:
    - resolved: human `2,647,570`, murine `266,724`, nhp `9,027`, other `19,261`
    - missing: human `1,887,267`, murine `125,932`, nhp `2,702`, other `42,048`
  - post-filter (`--filter-unresolved-mhc`) coverage: `100%` resolved over `2,942,582` rows.
- 10-epoch diagnostic Modal run completed:
  - run id: `diaggpu-small-20260228`
  - profile/config highlights: `diagnostic`, strict resolution on, unresolved filtering on, batch size `256`, probe + pmhc flow + output/latent stats enabled.
  - artifact copy: `modal_runs/diaggpu-small-20260228`.
- Analysis artifacts generated:
  - `artifacts/reports/diagnostic_20260228/diaggpu_small_epoch_trajectory.csv`
  - `artifacts/reports/diagnostic_20260228/diaggpu_small_summary.json`
  - plots:
    - `loss_vs_epoch.png`
    - `probe_kd_vs_epoch.png`
    - `probe_deltas_vs_epoch.png`
    - `pmhc_flow_binding_norms.png`
    - `pmhc_flow_presentation_norms.png`
    - `output_logit_variances.png`
    - `pmhc_latent_stats.png`
- Key findings from diagnostic run:
  - Loss decreases overall (`train 39.88 -> 17.02`, `val 1.30 -> 1.23`).
  - Probe affinity target not met:
    - `SLLQHLIGL + HLA-A*02:01`: `~4.15 uM -> ~4.34 uM` by epoch 10.
    - `SLLQHLIGL + HLA-A*24:02`: `~4.15 uM -> ~4.36 uM` by epoch 10.
    - allele separation remains tiny (`delta log10 KD ~ -0.0014` at epoch 10).
  - pMHC flow indicates interaction signal exists but binding head is dominated by MHC-side perturbation:
    - mean binding interaction ratio: `~0.017`
    - mean presentation interaction ratio: `~0.176`
  - Output/latent variances stay bounded (no catastrophic divergence), but the probe-control behavior indicates insufficient allele-specific discrimination in this training regime.

---

# Binding Learning Failure Analysis + MHC Quality Guards

## Spec

User request:

- show top missing alleles (top 20);
- analyze why binding (especially A0201 vs A2402) is not being learned from trajectories/latents/probe/input mix/gradients;
- add MHC quality guards:
  - enforce MHC chain length assertions (`>100 aa`, with class-I B2M exception for shorter beta chains),
  - check/report non-canonical residues and `X` usage in loaded MHC sequences;
- add a regularization option encouraging sparse MHC-residue usage for binding (targeting ~30-60 effective residues);
- evaluate whether allele-motif auxiliary supervision (positionwise motif distributions) is useful or overkill.

## Plan

- [x] Produce analysis artifacts for current diagnostic run:
  - [x] top-20 unresolved allele table from full-corpus unresolved report;
  - [x] capped-vs-full binding data composition (A0201/A2402 counts, motif coverage, probe peptide presence);
  - [x] binding probe dynamics + pMHC flow interpretation summary.
- [x] Implement MHC sequence quality checks:
  - [x] validate loaded MHC characters (`ACDEFGHIKLMNPQRSTVWY` + `X`) and fail fast on non-canonical residues;
  - [x] log/report counts of sequences containing `X`;
  - [x] enforce min-length assertions for MHC chains (`>100 aa`) with explicit class-I beta/B2M exception.
- [x] Implement optional binding MHC-attention sparsity regularization:
  - [x] expose binding latent attention weights when requested;
  - [x] compute effective attended MHC support (inverse-simpson style) and penalize outside [30, 60];
  - [x] wire regularization weight/config in train loop and CLI defaults (off by default).
- [x] Add/adjust tests for:
  - [x] MHC sequence validation behavior;
  - [x] attention-regularization plumbing and no-op behavior when disabled.
- [x] Run focused tests + short diagnostic smoke to verify no regressions.
- [x] Document findings and concrete root-cause diagnosis in review.

## Review

- Top-20 unresolved alleles from full-corpus strict audit (`artifacts/local_runs/coverage_diag_20260228/unresolved_mhc_alleles.csv`) were extracted; largest unresolved buckets are coarse class/locus labels (`human class I`, `human class II`, `HLA-DR`) plus murine shorthand/haplotype forms.
- Added and validated MHC sequence quality guards:
  - `data/loaders.py`: fail-fast on non-canonical residues, strict chain length floor (`>100 aa`) with explicit class-I beta/B2M short-chain exception, plus runtime `X` ambiguity warnings with allele examples.
  - `scripts/train_iedb.py`: `audit_loaded_mhc_sequence_quality` now blocks training if index-loaded MHC sequences contain non-canonical residues or short chains and logs aggregate `X` usage.
- Added optional binding-attention sparsity regularization:
  - `models/presto.py`: optional `return_binding_attention` path + binding MHC attention support stats.
  - `scripts/train_synthetic.py`/`scripts/train_iedb.py`/`cli/main.py`: config + CLI flags for `--mhc-attention-sparsity-*`.
  - Fixed an implementation bug where latent dependency tokens extended attention `K`; attention support now trims to base stream tokens before MHC masking.
- Added tests:
  - `tests/test_loaders.py`: non-canonical residue rejection, short-chain rejection, `X` warning behavior, and updated biologically valid mock MHC sequences.
  - `tests/test_train_iedb.py`: quality-audit regression for non-canonical/`X`/short-sequence detection.
  - `tests/test_train_synthetic.py`: sparsity-penalty active/in-range no-op coverage + valid AA mock sequences.
  - `tests/test_train_cli.py` + `tests/test_presto.py`: parser coverage for new flags and attention-stat emission coverage.
- Verification:
  - `pytest -q tests/test_loaders.py tests/test_train_iedb.py tests/test_train_synthetic.py tests/test_train_cli.py tests/test_presto.py` -> `119 passed`.
  - `python -m py_compile models/presto.py data/loaders.py scripts/train_iedb.py scripts/train_synthetic.py tests/test_loaders.py tests/test_train_iedb.py tests/test_train_synthetic.py tests/test_train_cli.py tests/test_presto.py` passed.
- Root-cause diagnostic bundle generated at `artifacts/reports/binding_failure_20260301/diagnosis_summary.json`:
  - training loss falls but allele probe remains nearly identical (`SLLQHLIGL`: A0201 `4341.9 nM` vs A2402 `4355.9 nM`, `Δlog10=-0.0014`);
  - pMHC flow shows strong MHC sensitivity but weak binding interaction term (`binding_interaction_ratio~0.016`);
  - capped+augmented train composition remains highly skewed (e.g., `binding_affinity_A2402=0` and only `24` sampled `binding_ic50` draws for A2402 vs `511` for A0201 in one epoch), which is sufficient to explain weak allele discrimination.

---

# Full Merge Data-Quality Report + 40k Binding Retrain

## Spec

User request:

- generate a report for full-data merge/filter/MHC sequence quality across assay sources;
- sanity check species/allele diversity and quantify filtering/drop impact;
- clarify the effective size of the prior capped dataset that produced `A0201=760`;
- run a new training attempt with `--max-binding 40000` and check whether behavior improves.

## Plan

- [x] Build a reproducible data-quality report artifact from merged full corpus:
  - [x] source-level record composition and assay-type composition;
  - [x] MHC resolution coverage before/after strict filtering;
  - [x] drop counts by modality and unresolved-category summaries;
  - [x] species distribution and allele diversity among resolved rows.
- [x] Write report outputs under `artifacts/reports/` (`.json` + concise `.md` summary).
- [x] Sanity-check report and flag whether filtering appears acceptable or excessive.
- [x] Restate effective size of prior `--max-binding 4000` slice (before/after filtering/augmentation).
- [x] Launch a new run with `--max-binding 40000` (keeping probe tracking on) and gather:
  - [x] epoch losses,
  - [x] `SLLQHLIGL` A0201/A2402 probe curves,
  - [x] A0201 vs A2402 binding separation deltas.
- [x] Compare `40000` run against prior `4000` diagnostic and summarize whether it is better (epoch-1/2 readout; epoch-3 still running).

## Review

- Full-merge report generated:
  - `artifacts/reports/data_quality_merge_20260301/report.json`
  - `artifacts/reports/data_quality_merge_20260301/report.md`
- Full merged corpus composition:
  - total rows: `5,593,161`;
  - record types: binding `4,131,910`, bcell `816,468`, tcell `478,464`, tcr `166,319`;
  - top sources: IEDB `5,336,154`, VDJdb `152,583`, CEDAR `90,688`, McPAS `13,736`.
- Full-corpus MHC resolution sanity check:
  - unique alleles seen: `1,108`;
  - resolved via index: `766/1,108` (`69.13%`);
  - resolved sequence quality: noncanonical `0`, with `X` `0`, short `<101aa` `3`.
- Full training coverage impact (strict audit artifacts):
  - considered rows: `5,000,531`;
  - resolved rows: `2,942,582` (`58.85%`);
  - missing rows: `2,057,949` (`41.15%`);
  - missing is dominated by coarse labels (`human class I/II`, `HLA-DR`), not by many canonical high-resolution alleles.
- Species diversity in resolved full-data rows:
  - human `2,647,570`, murine `266,724`, nhp `9,027`, other `19,261`.
- Exact provenance of prior `760/49` slice (`--max-binding 4000` config) reproduced by loader path:
  - pre-filter loaded: binding `4000`, kinetics `106`, stability `1000`, elution `4000`, tcell `3000`, vdjdb `1000`;
  - post-resolved-only filter: binding `3279`, kinetics `101`, stability `965`, elution `3645`, tcell `2489`, vdjdb `515`;
  - post-filter binding allele counts: `HLA-A*02:01=760`, `HLA-A*24:02=49`.
- New `--max-binding 40000` Modal run:
  - run id: `diag-max40k-20260301` (Modal app `ap-YURXHcVaiKO3XCXJvTkIBq`);
  - data composition: binding `40000`, kinetics `106`, stability `1000`, elution `4000`, tcell `3000`, vdjdb `1000`;
  - post-filter coverage: `46,518` resolved rows (`100%`), species buckets: human `38,110`, murine `4,073`, nhp `4,294`, other `41`.
- `max-binding 40000` training metrics so far:
  - epoch 1: train `34.9598`, val `1.1783`; probe KD `~74,968 nM` for both A0201/A2402 (no separation);
  - epoch 2: train `17.8746`, val `1.2605`; probe KD `74,650 nM` (A0201) vs `74,586 nM` (A2402), bind probs `0.002002` vs `0.002004` (still no practical separation).
- Comparison vs prior `max-binding 4000` diagnostic:
  - prior run had KD in low-µM regime (`~4,152 nM` at epoch 1) but still near-zero A0201/A2402 delta;
  - new `40000` run (through epoch 2) improves train loss faster but has not improved allele separation and currently predicts weaker absolute binding on the probe.

---

# 40k Binding-Motif Recovery + Full Modal Dynamics Analysis

## Spec

User request:

- keep iterating on the 40k-binding setup until the model learns at least binding motifs;
- after motif learning appears, run a full-data Modal training run;
- analyze dynamics comprehensively (loss curves, assay outputs, latents, gradients/flow, probe behavior) and determine whether learning is real.

## Plan

- [ ] Diagnose the current 40k failure mode from artifacts and data composition.
  - [x] quantify per-allele/per-assay composition in the 40k capped slice;
  - [x] verify whether first-N cap loading is creating order bias;
  - [x] verify quantitative-affinity supervision density in the slice.
- [ ] Implement targeted fixes to improve motif learnability.
  - [x] make capped merged loading representative (reservoir/randomized sampling for capped modalities);
  - [x] change supervised multi-task loss aggregation to reduce overweighting of sparse assays;
  - [x] expose/train with configurable supervised loss weighting mode (default to sample-support weighted);
  - [ ] add optional binding-focused sampling controls without dropping other assays;
  - [x] add motif diagnostics (anchor mutational scan + per-epoch motif/probe summaries).
- [ ] Run iterative 40k diagnostic Modal runs and stop only when motif signal is detectable.
  - [ ] track A0201 vs A2402 probe deltas over epochs;
  - [ ] track motif-directionality from anchor scans (A0201 expected anchors favored).
- [ ] Launch a full-data Modal run with the validated setup.
- [ ] Deliver deep analysis artifacts/report for training dynamics and learning verdict.

---

# Make Binding Work — Learn Contact Residues from Full MHC Sequences

## Completed Steps

- [x] **Step 1**: Enable MHC attention sparsity loss (weight=0.1, band=25-45 residues)
- [x] **Step 2**: Expand probe diagnostics (10 alleles, 9 positions) + discrimination/motif metrics
- [x] **Step 3**: Binding latent auxiliary probe (shortcut gradient path, 0.3 weight)
- [x] **Step 4**: MHC sequence augmentation (mixed training with MHC-only samples)
- [x] **Step 5**: Expand MHC chain type granularity (3→6 fine types with backward compat)

## Files Modified

| File | Changes |
|------|---------|
| `scripts/train_iedb.py` | Sparsity defaults, expanded probes, discrimination/motif metrics, MHC augmentation |
| `scripts/train_synthetic.py` | Sparsity defaults, binding probe loss spec, fine type loss specs + target generation |
| `models/presto.py` | Binding affinity probe head, 6-class chain type heads, updated compositional formula |
| `conf/train/default.yaml` | Sparsity weight and band defaults |
| `cli/main.py` | `--mhc-augmentation-samples` CLI arg |
| `data/vocab.py` | `MHC_CHAIN_FINE_TYPES` (6-class label set) |
| `data/mhc_index.py` | `infer_fine_chain_type()` function |
| `data/collate.py` | `primary_alleles` field on PrestoBatch |
| `training/checkpointing.py` | 3→6 class checkpoint migration |
| `tests/test_presto.py` | Updated type logit shape assertion |

## Verification

- All 536 tests pass (0 failures)
- binding_affinity_probe_kd output: shape (B, 1), clamped [-3.0, 8.0]
- Fine chain type inference: all gene patterns correctly classified
- Discrimination/motif metric functions produce correct outputs

---

# A100 Training Performance Plan (Correctness/Design Preserving)

## Spec

User request:

- training on Modal A100 is slow per epoch with low observed GPU occupancy;
- provide a performance plan that preserves model correctness and current design intent (no objective/architecture changes unless explicitly opted in).

Non-goals for this plan:

- no silent target/loss definition changes;
- no removal of biologic constraints or diagnostics by default.

## Findings (Current Evidence)

- Recent diagnostic runs show **data wait dominates epoch time**:
  - `diaggpu-small-20260228`: `perf_data_wait_pct_epoch` mean `38.55%` (compute `26.79%`, backward `14.88%`).
  - `diag-max40k-resv-motif-20260301b`: data wait mean `61.56%` (compute `17.51%`, backward `9.12%`).
  - `diag-max40k-resv-motif-sw-20260301e`: data wait mean `48.30%` (compute `20.53%`, backward `13.12%`).
- Data pipeline is Python-heavy by design:
  - per-batch tokenization and MIL expansion inside `PrestoCollator.__call__` (`data/collate.py`).
  - fully dynamic per-batch balancing logic in `BalancedMiniBatchSampler.__iter__` (`data/loaders.py`).
  - `PrestoBatch.to()` reconstructs a new dataclass and walks all tensors/dicts each step (`data/collate.py`).
- Training loop currently uses full precision path (no AMP/autocast path in `compute_loss` / `train_epoch` in `scripts/train_synthetic.py`).
- Diagnostic profile defaults add substantial extra epoch work (`probe`, `probe_motif`, `pmhc_flow`, `output_latent`) in `scripts/train_iedb.py`.

## Plan

- [ ] **Phase 1: Reproducible perf baseline and guards**
  - add a stable perf benchmark command pair (`diagnostic` and `full`) with fixed seed/run caps;
  - report mean/std for: wait/compute/backward sec-per-batch, train samples/sec, eval sec, epoch wall time.
- [ ] **Phase 2: Data path acceleration (highest priority, semantics-preserving)**
  - add optional pretokenized dataset path to eliminate per-batch string tokenization while preserving identical token IDs;
  - optimize collator hot path to skip repeated Python list/dict work when fields are absent;
  - add in-place device transfer method for `PrestoBatch` to avoid full dataclass reconstruction each step;
  - keep existing path as fallback and verify tensor equality between paths.
- [ ] **Phase 3: Balanced sampler cost reduction (preserve balance policy intent)**
  - precompute epoch index plans in larger chunks rather than per-sample nested Python loops;
  - add a lower-overhead balancing mode (`task+label`) as an explicit option while retaining existing full mode as default for strict parity;
  - benchmark `balanced=true/false/mode=task_label` on same data slice.
- [ ] **Phase 4: GPU kernel efficiency (opt-in, correctness-preserving numerics)**
  - add optional `--amp bf16` autocast for A100;
  - enable TF32 matmul path for FP32 fallback;
  - switch `optimizer.zero_grad(set_to_none=True)` in non-PCGrad path;
  - gate optional `torch.compile` behind explicit flag and warmup guard.
- [ ] **Phase 5: Diagnostic scheduling without signal loss**
  - keep diagnostics enabled but add per-diagnostic cadence controls (e.g., every N epochs);
  - default diagnostic cadence: lightweight every epoch, heavy scans every 3-5 epochs in long runs;
  - preserve existing outputs/columns when diagnostics run.
- [ ] **Phase 6: Verification and acceptance**
  - correctness: fixed-seed parity checks for losses/metrics over short run (within tolerance for AMP mode);
  - design: verify all output keys/artifacts remain present for enabled diagnostics;
  - performance target: reduce data-wait share to `<25%` and improve train samples/sec by `>=1.6x` on A100 diagnostic profile.

## Review (Planning Stage Complete)

- [x] Collected bottleneck evidence from existing Modal artifacts/metrics.
- [x] Mapped bottlenecks to concrete code hotspots and rank-ordered interventions.
- [x] Produced a staged implementation and verification plan focused on correctness/design preservation.

---

# Stage And Commit Model/Test Code + Config

## Plan

- [x] Define commit scope: include only model/test code and configuration paths; exclude datasets, artifacts, and docs-only files.
- [x] Stage scoped files and review staged diff for correctness.
- [x] Run focused verification tests against staged model/test code.
- [x] Commit with a clear message and push to GitHub.

## Review

- [x] Scoped file set documented and validated.
- [x] Verification command and outcome recorded.
  - `pytest -q tests/test_presto.py tests/test_predictor.py tests/test_trainer.py tests/test_training_e2e.py tests/test_train_iedb.py tests/test_data_cli.py tests/test_train_cli.py tests/test_predict_cli.py tests/test_evaluate_cli.py tests/test_weights_cli.py tests/test_mhc_index.py tests/test_mouse_mhc_overlay.py`
  - Result: `189 passed in 14.20s`
- [x] Commit SHA and push target recorded.
  - Commit: `5e26e2f` (`Add model and test code/configuration updates`)
  - Push: `origin/main` (`fb2ecaf..5e26e2f`)

---

# Stage And Commit Documentation Updates

## Plan

- [x] Define docs scope and stage only documentation-related files.
- [x] Validate staged diff is docs-only and coherent.
- [x] Commit and push docs changes to GitHub.

## Review

- [x] Staged docs file list recorded.
  - `README.md`
  - `mkdocs.yml`
  - `docs/architecture.md` (deleted)
  - `docs/cli.md`
  - `docs/curriculum.md` (deleted)
  - `docs/design.md`
  - `docs/index.md`
  - `docs/notes/ablation_backlog.md`
  - `docs/notes/mhc_unresolved_edge_cases.md`
  - `docs/notes/mouse_mhc_overlay_sources.md`
  - `docs/tcr_spec.md`
  - `docs/training_spec.md`
- [x] Commit SHA and push target recorded.
  - Verification: `python -m mkdocs build --strict -q` (passed)
  - Commit: `324e613` (`Add documentation updates and specs`)
  - Push: `origin/main` (`5e26e2f..324e613`)

---

# Audit Implementation vs Design (2026-03-04)

## Plan

- [x] Extract canonical requirements from `docs/design.md` and `docs/training_spec.md` that impact architecture, information flow, and trainability.
- [x] Trace requirement-to-code mapping across `models/`, `training/`, and data collation paths.
- [x] Identify defects/risk points for gradient flow, masking, detached paths, loss wiring, and target leakage/shape mismatches.
- [x] Run focused tests covering model forward, losses, trainer loop, and representative e2e training smoke.
- [x] Document findings with severity, file/line evidence, and concrete fixes in a review section.

## Review

- Focused verification completed:
  - `pytest -q tests/test_presto.py tests/test_losses.py tests/test_trainer.py tests/test_train_iedb.py tests/test_training_e2e.py tests/test_training_logging.py tests/test_collate.py` -> `131 passed`.
  - `python -m py_compile models/presto.py models/heads.py training/losses.py training/trainer.py scripts/train_synthetic.py scripts/train_iedb.py data/collate.py data/loaders.py` passed.
- Key findings from design-vs-code audit:
  - **High**: global conditioning has cross-sample leakage and loses per-sample missingness flags.
    - `models/presto.py` computes chain completeness bits with batch-level `.any(...).any()` and applies one bitfield to all rows.
    - This causes one sample's optional inputs to alter other samples' embeddings in the same batch.
  - **High**: per-sample species conditioning is ignored for list inputs in canonical training path.
    - `scripts/train_synthetic.py`/`scripts/train_iedb.py` pass `species=batch.processing_species` (list), but `models/presto.py` only maps `species_id` when `species` is a single `str`.
    - Result: global species embedding defaults to index 0 for all samples unless a scalar string is passed.
  - **High**: species probability dimensionality is inconsistent (12-class inferred vs 6-class override path).
    - Per-chain heads use `N_ORGANISM_CATEGORIES` (12) in `models/presto.py`, while `_species_probs_from_input` in `models/pmhc.py` returns `len(PROCESSING_SPECIES_BUCKETS)` (6).
    - This yields inconsistent `outputs["species_probs"]` shape depending on whether `species` is provided.
  - **Medium**: presentation latent branch starts with zero gradient to latent query/head parameters.
    - `models/presto.py` initializes `w_presentation_class{1,2}_latent` to `0.0`; first-step gradients only update these scalars, not the latent head/query parameters.
    - This delays learning in the presentation latent pathway and can weaken early DAG supervision.
  - **Medium**: core-context implementation is simplified relative to spec and drops width-aware soft membership.
    - `core_context_vec` is computed from `core_start_prob` only; the design describes a soft window using both start distribution and width plus core-relative positional injection.
    - Expected core/PFR information flow into `presentation_class2`/`recognition_cd4` is therefore reduced.
  - **Medium**: latent DAG differs from spec for recognition path.
    - Implementation adds `species_of_origin` latent and `foreignness` dependency into recognition latents.
    - Design describes recognition as token-only (plus optional core context for CD4) with no upstream latent dependency.
  - **Medium**: T-cell context implementation omits peptide-format and culture-duration channels described in spec.
    - `models/heads.py` and `data/collate.py` currently use method/readout/APC/culture/stim only.
  - **Medium**: uncertainty-weighting task cardinality is inconsistent between training entrypoints and loss task registry.
    - `scripts/train_iedb.py` allocates log-variance params for `IEDB_LOSS_TASK_NAMES` (18 tasks), while `scripts/train_synthetic.py` computes supervised losses over a larger `LOSS_TASK_SPECS` set.
    - Extra tasks fall back to fixed weighting silently.

---

# Correctness + Flow Fix Pass (2026-03-04)

## Plan

- [x] Fix per-sample global conditioning in `Presto`:
  - [x] compute chain-completeness bitfield per sample (not batch-global),
  - [x] support per-sample species lists/tuples/tensors for `species_id` conditioning.
- [x] Align MHC species dimensionality:
  - [x] make per-chain species heads and conditioning paths use `N_MHC_SPECIES` (6),
  - [x] keep output shapes consistent regardless of whether user overrides species.
- [x] Restore early gradient flow for presentation latent residual path:
  - [x] change latent gate initialization to small positive values,
  - [x] add a focused gradient-flow unit test.
- [x] Improve core-context information flow:
  - [x] compute width-aware soft core membership from start-prob + width,
  - [x] use this soft membership for `core_context_vec`.
- [x] Align recognition latent DAG to design:
  - [x] remove `foreignness` dependency from recognition latents.
- [x] Align uncertainty weighting task cardinality:
  - [x] remove hard-coded IEDB task list for UW sizing/metrics,
  - [x] reuse canonical task registry from `train_synthetic`.
- [x] Revisit assay-presentation regularizer:
  - [x] ensure it does not penalize intended `presentation + ms_detectability` decomposition.
- [x] Add missing T-cell context channels from design:
  - [x] add peptide-format channel (`peptide_format_idx`) through collator -> model head,
  - [x] add culture-duration channel (`culture_duration_hours`) with learned defaults.
- [x] Verification after each code change:
  - [x] run focused tests and a synthetic probe for the changed behavior,
  - [x] run an end-to-end focused test set at the end.

## Review

- Implemented fixes:
  - `models/presto.py`: per-sample chain completeness bits, per-sample species-id mapping (incl list/tuple/tensor), MHC species heads switched to `N_MHC_SPECIES`, non-zero presentation latent gates, width-aware `core_membership_prob`, core-relative positional injection into peptide states, recognition latent deps cleared, and new T-cell context channels threaded through `forward`.
  - `scripts/train_iedb.py`: uncertainty-weighting task registry now mirrors canonical `LOSS_TASK_NAMES`.
  - `scripts/train_synthetic.py`: assay-presentation consistency term now enforces additive decomposition (`elution ~= presentation + ms_detectability`) with compatibility fallback.
  - `models/heads.py`, `data/collate.py`, `data/vocab.py`, `data/__init__.py`: added peptide-format and culture-duration context features for T-cell assay conditioning.
  - `tests/test_presto.py`: updated presentation additive-path expectation, recognition-dependency expectation, and added explicit first-step gradient-flow test.
- Verification:
  - focused checks run after each patch with synthetic probes (batch-isolation, species-list conditioning, latent-gradient flow, recognition-foreignness decoupling, decomposition regularizer behavior, T-cell context channel effect, core-relative ablation sensitivity);
  - final suite: `pytest -q tests/test_presto.py tests/test_losses.py tests/test_trainer.py tests/test_train_iedb.py tests/test_training_e2e.py tests/test_training_logging.py tests/test_collate.py tests/test_heads.py tests/test_train_synthetic.py` -> `161 passed`;
  - compile check: `python -m py_compile ...` (touched model/data/training files) passed.

---

# Foreignness-Recognition Contract + T-Cell Panel Refactor (2026-03-04)

## Plan

- [x] Reinstate recognition latent dependency on `foreignness` while preserving strict information-flow boundaries.
  - [x] `recognition_cd8` / `recognition_cd4` depend on `foreignness`.
  - [x] recognition receives no MHC/flank/core/TCR extra tokens.
  - [x] recognition uses peptide states without core-relative injection.
- [x] Add explicit override APIs for latent-fixing side information.
  - [x] add `mhc_species`, `immune_species`, `species_of_origin` forward overrides.
  - [x] keep compatibility alias behavior for `species` and `peptide_species`.
- [x] Refactor T-cell output to panel-style shared embedding prediction.
  - [x] keep `tcell_logit` for observed context.
  - [x] emit `tcell_panel_logits` / `tcell_context_logits` over categorized assay axes.
- [x] Update design docs to be enumerative about inputs, latent variables (with overrideability), and outputs.
  - [x] update recognition/foreignness DAG prose.
  - [x] add explicit canonical IO/latent/output contract table(s).
- [x] Run focused and end-to-end regressions after changes.

## Review

- Code:
  - `models/presto.py`:
    - recognition deps reset to `["foreignness"]`;
    - strict routing enforced (no context/core/TCR token injection into recognition);
    - side-info overrides added: `mhc_species`, `immune_species`, `species_of_origin` (plus existing compatibility aliases);
    - `species_of_origin` override now cleanly controls downstream `foreignness`;
    - peptide-token conditioning stripped of side-info/completeness injection to prevent leakage into peptide-only paths.
  - `models/heads.py`:
    - `TCellAssayHead` refactored to shared context-embedding composition;
    - added `predict_panel(...)` that returns per-axis assay-outcome panels:
      `assay_method`, `assay_readout`, `apc_type`, `culture_context`,
      `stim_context`, `peptide_format`.
  - `tests/test_presto.py`:
    - recognition dependency assertion updated;
    - added tests for recognition isolation and species-of-origin override effects;
    - added T-cell panel output shape checks.
- Docs:
  - `docs/design.md`:
    - enumerated input/latent/output contract section added;
    - explicit override contract added (`mhc_class`, `mhc_species`, `immune_species`, `species_of_origin`, `species` alias);
    - recognition sections/DAG/table updated to peptide+foreignness-only contract.
  - `docs/tcr_spec.md` and `docs/training_spec.md` updated for peptide+foreignness canonical recognition wording.
- Verification:
  - `pytest -q tests/test_heads.py tests/test_presto.py` -> `62 passed`;
  - `pytest -q tests/test_train_synthetic.py tests/test_training_e2e.py tests/test_collate.py tests/test_train_iedb.py` -> `74 passed`;
  - final focused regression:
    - `pytest -q tests/test_presto.py tests/test_heads.py tests/test_losses.py tests/test_trainer.py tests/test_train_iedb.py tests/test_training_e2e.py tests/test_training_logging.py tests/test_collate.py tests/test_train_synthetic.py`
    - result: `164 passed`;
  - `python -m py_compile models/presto.py models/heads.py scripts/train_synthetic.py scripts/train_iedb.py data/collate.py data/vocab.py` passed.

---

# Mixed Split Outputs + Predictor/CLI Overrides (2026-03-04)

## Plan

- [x] Add mixed outputs for all class-split / CD4-CD8 split branches.
  - [x] expose mixed latent vectors (class-prob weighted),
  - [x] expose mixed logits/prob aliases for split output heads.
- [x] Add predictor-level named overrides for latent-fixing side information.
  - [x] `mhc_species`, `immune_species`, `species_of_origin` on predictor APIs.
  - [x] ensure pass-through into model forward.
- [x] Add CLI flags for the same overrides.
  - [x] `predict presentation`
  - [x] `predict tile`
  - [x] parser support for `predict recognition` placeholder command.
- [x] Update/extend tests for new parser and predictor wiring.
- [x] Run focused regression and compile checks.

## Review

- Code updates:
  - `models/presto.py`:
    - added mixed latent vectors in `outputs["latent_vecs"]`:
      `processing_mixed`, `presentation_mixed`, `recognition_mixed`, `immunogenicity_mixed`;
    - added mixed output aliases:
      `processing_mixed_*`, `binding_mixed_*`, `presentation_mixed_*`,
      `recognition_mixed_*`, `immunogenicity_mixed_*`;
    - retained existing canonical outputs for backward compatibility.
  - `inference/predictor.py`:
    - added named override args on predictor APIs:
      `mhc_species`, `immune_species`, `species_of_origin`;
    - pass-through wiring to model forward for `predict_presentation`,
      `predict_tiled_presentation`, `predict_presentation_multi_allele`,
      and `embed_pmhc`.
  - `cli/main.py` + `cli/predict.py`:
    - added/forwarded CLI flags:
      `--mhc-species`, `--immune-species`, `--species-of-origin`
      for `predict presentation` and `predict tile` (and parser support on `predict recognition`).
  - `scripts/train_synthetic.py`:
    - added CE task specs for T-cell panel axes (`tcell_assay_method`,
      `tcell_assay_readout`, `tcell_apc_type`, `tcell_culture_context`,
      `tcell_stim_context`, `tcell_peptide_format`) using panel logits.
- Tests/docs:
  - `tests/test_presto.py`: mixed-output presence + mixture correctness tests.
  - `tests/test_predictor.py`: predictor override pass-through test.
  - `tests/test_predict_cli.py`: parser + CLI forwarding assertions for new flags.
  - `tests/test_collate.py`: new T-cell context keys/targets assertions.
  - `docs/design.md`: output contract includes split-mixture convenience outputs.
- Verification:
  - focused regression:
    - `pytest -q tests/test_presto.py tests/test_heads.py tests/test_predictor.py tests/test_predict_cli.py tests/test_train_synthetic.py tests/test_collate.py`
    - result: `152 passed`;
  - full relevant regression:
    - `pytest -q tests/test_presto.py tests/test_heads.py tests/test_losses.py tests/test_trainer.py tests/test_train_iedb.py tests/test_training_e2e.py tests/test_training_logging.py tests/test_collate.py tests/test_train_synthetic.py tests/test_predictor.py tests/test_predict_cli.py`
    - result: `217 passed`;
  - compile checks passed for touched inference/cli/model/training files.

---

# Close Remaining Design/Flow Gaps (2026-03-05)

## Spec

Goal: resolve all remaining mismatches identified in the latest implementation-vs-design audit, including latent conditioning, information/gradient-flow issues, and docs drift.

## Plan

- [x] Wire `mhc_species` override into downstream latent conditioning (`context_token`) instead of inferred per-chain species when override is present.
- [x] Prevent core-relative peptide injection from leaking into processing/MS latents; keep it only on intended pathways.
- [x] Make MIL capping bag-aware so instance subsampling preserves at least one instance per bag.
- [x] Add canonical core-start CE supervision path (optional when labels exist) in collation + training loss wiring.
- [x] Add binding affinity/stability orthogonality regularization and expose a training knob for it.
- [x] Improve presentation latent gradient utilization by strengthening latent residual contribution with stable initialization.
- [x] Replace remaining hard clamp points in assay heads with smooth bounds where feasible to preserve extreme-example gradients.
- [x] Align predictor AA validation with the new 26-token AA vocabulary (remove B/Z/O/U acceptance).
- [x] Update design/training docs to match implemented token layout and training objective details.
- [x] Add/update focused tests for each fix and run verification suite.

## Review

- `models/presto.py`
  - `mhc_species` override now conditions `context_token` directly (replicated into both chain-species slots when override is active).
  - Core-relative peptide embedding no longer leaks into processing/MS latents; only binding/presentation pathways use core-aware states.
  - Presentation latent residual branch now uses positive `softplus`-gated scale with stronger initialization (`softplus(-1.5) ~= 0.20`).
- `scripts/train_synthetic.py`
  - Added `core_start` CE task wiring (`core_start_logit` vs `targets["core_start"]`).
  - Added bag-aware MIL cap helper preserving at least one instance per bag even when capped.
  - Added binding orthogonality regularization (`consistency_binding_orthogonality`) with configurable `binding_orthogonality_weight` (default `0.01`).
- `data/collate.py`
  - Added optional `PrestoSample.core_start` and collation into `targets["core_start"]` + mask.
- `models/heads.py`
  - Replaced several hard clamps with smooth lower/range bounds to preserve extreme-gradient flow.
- `inference/predictor.py`
  - AA sequence validator updated to match 26-token vocabulary (removed B/Z/O/U acceptance).
- Docs updated
  - `docs/design.md`: token-stream layout now reflects residue-only runtime layout with segment IDs (no explicit boundary tokens).
  - `docs/training_spec.md`: explicit notes for optional core-start CE activation and orthogonality knob/default.
- Verification
  - `python -m py_compile models/presto.py models/heads.py data/collate.py scripts/train_synthetic.py inference/predictor.py tests/test_presto.py tests/test_train_synthetic.py tests/test_collate.py tests/test_predictor.py`
  - `pytest -q tests/test_presto.py tests/test_train_synthetic.py tests/test_collate.py tests/test_predictor.py tests/test_heads.py`
  - Result: `155 passed`.

---

# Modal Small-Run Trajectory Analysis (2026-03-05)

## Spec

Goal: run a short Modal unified-training job and analyze trajectory signals across epochs for:
- losses,
- latent/output diagnostics,
- gradient/backprop magnitude proxies from logged train metrics,
- SLLQHLIGL probe predictions (A*02:01 vs A*24:02 discrimination).

## Plan

- [x] Launch a small capped Modal unified run with probe + latent diagnostics enabled.
- [x] Pull run artifacts (`metrics.csv`, probe artifacts) from Modal volume.
- [x] Parse epoch trajectories for train/val loss and key per-task losses.
- [x] Parse latent/output diagnostics trajectory (`output_latent` split metrics).
- [x] Parse gradient-magnitude proxies from training logs (backward/optimizer timing and any grad-like metrics if present).
- [x] Parse SLLQHLIGL probe trajectory and discrimination deltas across epochs.
- [x] Summarize findings with concrete trend calls and caveats.

## Review

- First attempt (`traj-small-20260305T090347`) failed before epoch 1 due strict unresolved-MHC enforcement (`176` unresolved rows). This was a data-resolution strictness gate, not a model runtime bug.
- Successful run: `traj-small-20260305T090854-filt` (`--filter-unresolved-mhc`, `6` epochs, `--max-batches 80`, `--max-val-batches 20`, probe + pMHC flow + output-latent diagnostics enabled).
- Artifacts downloaded to:
  - `modal_runs/traj-small-20260305T090854-filt/traj-small-20260305T090854-filt/metrics.csv`
  - `modal_runs/traj-small-20260305T090854-filt/traj-small-20260305T090854-filt/probe_affinity_over_epochs.csv`
- Loss trajectory:
  - train loss dropped `0.6374 -> 0.1984` (`-68.9%`) by epoch 6;
  - validation loss was best at epoch 1 (`0.19865`) and rose afterward (`0.31338` at epoch 6), indicating early overfitting/shift under this tiny capped run.
- Latent/output trajectory (selected diagnostics):
  - `diag_pmhc_vec_feature_var_mean`: `0.146 -> 0.976` (monotonic growth);
  - `diag_binding_logit_var`: `0.078 -> 12.048` (strong spread increase);
  - `diag_presentation_logit_var`: `4.365 -> 23.003` (peaked at `37.802` on epoch 5);
  - `diag_latent_presentation_mixed_norm_mean`: `12.455 -> 42.576`;
  - `diag_latent_binding_affinity_norm_mean`: `18.819 -> 20.533`.
- Gradient-magnitude signals:
  - no direct gradient-norm metric is logged in this pipeline;
  - used timing proxies: `perf_backward_sec_per_batch` remained stable (`~0.094–0.100s`), optimizer step stable (`~0.0048–0.0059s`), and throughput improved (`train_samples_per_sec 134.4 -> 145.7`).
- SLLQHLIGL probe trajectory:
  - `HLA-A*02:01` KD: `51960 nM -> 167.5 nM` (about `310x` tighter);
  - `HLA-A*24:02` KD: `52028 nM -> 167.7 nM` (about `310x` tighter);
  - inter-allele separation remained near zero across all epochs (`delta_log10` around `0`, final `-0.000408`; final KD delta `-0.158 nM`).
- pMHC flow signal:
  - MHC-shuffle effect remained dominant (`~0.95–1.01` normalized),
  - peptide and interaction terms increased by epoch 6 (`peptide_norm 0.0097`, `interaction_norm 0.0088`, `interaction_ratio 0.0090`), but are still much smaller than the MHC term.

---

# Modal 1-Epoch Trajectory Re-Run (2026-03-05)

## Spec

Goal: run a fresh 1-epoch Modal unified training pass and repeat the same analysis slices (losses, latent/output diagnostics, gradient proxies, SLLQHLIGL probe metrics) on this 1-epoch run.

## Plan

- [x] Launch 1-epoch Modal unified run with the same diagnostics enabled.
- [x] Pull run artifacts (`metrics.csv`, `probe_affinity_over_epochs.csv`) from Modal volume.
- [x] Recompute loss/latent/perf/probe tables from this new run only.
- [x] Summarize findings and compare against prior 6-epoch behavior.

## Review

- Successful run: `traj-1ep-20260305T115512-filt` (`--epochs 1`, `--max-batches 80`, `--max-val-batches 20`, `--filter-unresolved-mhc`).
- Artifacts downloaded to:
  - `modal_runs/traj-1ep-20260305T115512-filt/traj-1ep-20260305T115512-filt/metrics.csv`
  - `modal_runs/traj-1ep-20260305T115512-filt/traj-1ep-20260305T115512-filt/probe_affinity_over_epochs.csv`
  - `modal_runs/traj-1ep-20260305T115512-filt/traj-1ep-20260305T115512-filt/probe_affinity_over_epochs.png`
- 1-epoch metrics snapshot:
  - loss: `train=0.7989`, `val=0.3451`; binding-loss `train=3.6782`, `val=1.4399`; presentation-loss `train=0.4006`, `val=0.5989`.
  - perf proxies: wait `0.262s/batch` (34.1%), compute `0.297s/batch`, backward `0.168s/batch` (21.8%), optimizer `0.010s/batch` (1.3%), throughput `83.17 samples/s`.
  - latent/output diagnostics: `diag_pmhc_vec_feature_var_mean=0.0877`, `diag_binding_logit_var=0.00191`, `diag_presentation_logit_var=7.3963`, `diag_latent_presentation_mixed_norm_mean=11.0755`.
  - pMHC flow: `mhc_norm=0.9125`, `peptide_norm=0.00460`, `interaction_norm=0.00553`, `interaction_ratio=0.00642`.
  - probe: `SLLQHLIGL + A*02:01 KD=85597.3 nM`, `SLLQHLIGL + A*24:02 KD=85590.9 nM`; separation remains effectively zero (`delta_log10=3.24e-05`, `delta_binding_prob=-1.56e-07`).
- Comparison to prior 6-epoch run:
  - this 1-epoch run is early-training only and remains in weak-binding regime for both probe alleles;
  - like the 6-epoch run, allele discrimination is still absent at this stage.

---

# Full-Data 1-Epoch Preflight (2026-03-05)

## Spec

Goal: before launching a true full-data 1-epoch Modal run, estimate:
- expected mini-batch count,
- whether epoch sampling uses all real + synthetic rows,
- per-mini-batch sample-type balance under the run configuration.

## Plan

- [ ] Compute full-profile post-augmentation sample counts (real + synthetic + augmentation) with the exact train_iedb logic.
- [ ] Evaluate epoch coverage semantics for balanced vs non-balanced loaders and pick the setting that guarantees full data usage.
- [ ] Produce per-mini-batch sample-type balance summary (expected and empirical) for the chosen setting.
- [ ] Confirm final launch command for the full-data 1-epoch Modal run and proceed.

## Review

- Probe input path is correct:
  - `HLA-A*02:01` and `HLA-A*24:02` resolve to distinct 365 aa representatives and distinct groove-half token streams.
  - class-I groove halves differ at `11` positions in half 1 and `9` positions in half 2 for the control probe path.
- Minimal architecture sanity:
  - a 2-sample binding-only fit (`SLLQHLIGL` against A0201 vs A2402 with opposite KD targets) does overfit cleanly on the current multi-query binding architecture.
  - it does **not** overfit with `binding_n_queries=1`, so the multi-query binding path is carrying real signal.
  - `use_pmhc_interaction_block=True` is not the key determinant on this toy; query multiplicity matters more.
- Binding-attention diagnosis:
  - at initialization, binding attention mass is mostly on MHC (`~0.93`) but spread nearly uniformly over all `184` groove tokens (`effective residues ~183`), so the model begins with almost no pocket focus.
  - a strong explicit MHC-attention sparsity prior can force attention to sharpen, but in toy fits it also collapsed allele separation if applied too aggressively.
- Training-control bugs found:
  - `canary` profile was using `cap_sampling='head'`; in the resulting probe slice, `HLA-A*24:02` had `0` binding samples and `0` elution samples, so the earlier A0201/A2402 comparison was not meaningful.
  - profile presets could overwrite explicit CLI flags if the user-provided value matched the full-profile default.
  - helper gene inference for auxiliary labels crashed on coarse shorthands like `HLA-DR*03`.
- Fixes implemented:
  - `infer_gene(...)` now degrades to heuristic gene extraction when `mhcgnomes` cannot parse a coarse shorthand, instead of crashing training.
  - `canary` profile now defaults to `reservoir` sampling.
  - explicit CLI options are now preserved when profile presets are applied.
  - `scripts/sanity_check_modal.py` now uses `reservoir` sampling.
  - `scripts/probe_training.py` no longer applies the overly strong MHC-attention sparsity prior.
- Verification:
  - `pytest -q tests/test_allele_resolver.py tests/test_train_iedb.py` -> `86 passed`
  - `python -m py_compile scripts/train_iedb.py scripts/sanity_check_modal.py scripts/probe_training.py data/allele_resolver.py tests/test_train_iedb.py tests/test_allele_resolver.py`
  - `python scripts/probe_training.py --batches 1 --batch-size 64` completed successfully after the fallback fix.
- Short local reservoir diagnostic (30 train batches, 8 val batches, explicit merged/index inputs):
  - without uncertainty weighting:
    - `train_loss=1.4216`
    - `val_loss=0.3761`
    - probe:
      - `A0201 KD≈762.7 nM`, `bind≈0.3719`
      - `A2402 KD≈795.7 nM`, `bind≈0.3597`
  - with uncertainty weighting:
    - `train_loss=1.4197`
    - `val_loss=0.3761`
    - probe:
      - `A0201 KD≈766.8 nM`, `bind≈0.3704`
      - `A2402 KD≈800.1 nM`, `bind≈0.3582`
- Interpretation:
  - representative sampling was the main reason the earlier canary pointed the probe in the wrong direction.
  - uncertainty weighting is not the primary bottleneck on this short run.
  - the corrected setup now gives the right sign (`A0201 > A2402`) but the separation is still too small, so the model is improving but not yet where it needs to be.

---

# Merge Enrichment + Funnel Artifacts (2026-03-05)

## Spec

Goal: extend `presto data merge` so merged output includes cell-level HLA context for cellular assays, requires MS rows to have resolvable allele-set context, and emits funnel artifacts that show per-assay filtering stages into the unified dataset.

## Plan

- [x] Add cell-context fields to unified records/TSV schema and parse ligand-cell metadata from IEDB/CEDAR ligand streams.
- [x] Build `cell_context -> allele_set` map from detected elution-like ligand rows and annotate merged records with `cell_hla_allele_set`.
- [x] Filter out MS/elution rows lacking resolvable allele-set context and report retained/dropped counts and fractions.
- [x] Emit merge funnel artifacts (TSV + PNG) summarizing per-assay raw→loaded→deduped→post-filter counts.
- [x] Add/update tests for schema fields, annotation/filter behavior, and funnel artifact generation.
- [x] Run focused test suite for merge/dedup path.

## Review

- Implemented in `data/cross_source_dedup.py` with new unified fields (`cell_hla_allele_set`, `cell_hla_n_alleles`), ligand APC parsing, lookup/annotation/filter stats, and funnel artifact emission (`*_funnel.tsv`, `*_funnel.png` when matplotlib exists).
- Added/updated tests in `tests/test_cross_source_dedup.py`; focused suites passed (`tests/test_cross_source_dedup.py`, `tests/test_data_cli.py`, `tests/test_train_iedb.py`).

---

# Merge Streamlining + Dedup/Allele-Set Optimization (2026-03-05)

## Spec

Goal: streamline `presto data merge` runtime by optimizing the expensive dedup and elution cell-HLA allele-set stages, while adding high-visibility progress instrumentation (tqdm + detailed stage logging) directly in the unification path.

## Plan

- [x] Profile/trim hot loops in cross-source dedup logic while preserving dedup semantics.
- [x] Optimize cell-HLA allele-set generation with caching and a single-pass annotate+filter path.
- [x] Add generous per-stage logging (counts, rates, elapsed time) and tqdm progress bars for long-running merge stages.
- [x] Keep funnel artifact generation in the streamlined path and surface outputs clearly in logs/stats.
- [x] Add/adjust tests for optimized helpers and instrumentation-compatible behavior.
- [x] Run focused merge-related tests and a local merge smoke benchmark to validate speed and correctness.

## Review

- Core optimizations:
  - dedup now partitions by sample-signature buckets and uses indexed candidate matching per bucket (`pmid`, `doi`, no-ref payload), avoiding worst-case pairwise scans;
  - assay bucket classification now caches per record (`_assay_bucket_cache`) to reduce repeated string parsing;
  - allele-set generation now uses cached cell-context normalization and cached informative-allele tokenization;
  - replaced two passes (`annotate` + `filter`) with a single pass helper (`_annotate_and_filter_cell_hla`) in `deduplicate_all`.
- Instrumentation added:
  - tqdm bars for grouping, dedup groups, cell-HLA lookup, annotate+filter;
  - detailed stage timing/rate logging and `stats["timing_sec"]` output.
- Validation:
  - `pytest -q tests/test_cross_source_dedup.py tests/test_data_cli.py tests/test_train_iedb.py` -> `59 passed`.
  - full local merge smoke benchmark completed on full local data set and emitted stage timings:
    - `load=886.73s`, `dedup=727.28s`, `cell_hla_lookup=76.06s`, `cell_hla_annotate_filter=65.17s`, `write_tsv=142.47s`, `write_assay_csvs=137.42s`, `total=2059.64s`.
    - final elution retention with resolvable cell-HLA set: `3441254 / 4091824` (`84.10%`).

---

# Merge CLI Output Defaults + Artifact Cleanup (2026-03-05)

## Spec

Goal: switch `presto data merge` so per-assay CSV materialization is opt-in (`--per-assay-csv`) instead of opt-out, remove stale generated assay artifacts, and audit why `cell_hla_allele_set` dominates merged text volume with concrete value examples.

## Plan

- [x] Replace `--no-assay-csv` with `--per-assay-csv` and make no-assay output the default in CLI wiring.
- [x] Update merge command implementation to respect the new flag semantics.
- [x] Update parser/CLI/docs tests and user docs for the new default/flag.
- [x] Remove stale generated per-assay artifacts from recent local runs.
- [x] Extract example values for `cell_hla_allele_set` and `reference_text` (including longest rows) and summarize root cause of size skew.
- [x] Run focused CLI + merge tests.

## Review

- CLI changes:
  - `cli/main.py`: removed `--no-assay-csv`; added opt-in `--per-assay-csv`.
  - `cli/data.py`: default now writes only merged TSV; per-assay CSVs only when `args.per_assay_csv` is true.
- Tests/docs:
  - `tests/test_data_cli.py` updated for new flag semantics and added default-no-assay regression.
  - `docs/cli.md` and `docs/training_spec.md` updated to state per-assay CSV output is optional/opt-in.
- Artifact cleanup completed:
  - removed stale `data/merged_assays` and local scratch outputs from `/tmp` (`merged_assays_opt`, `merged_deduped_opt*.{tsv,png}`, CSV microbench outputs).
- Field-value audit summary:
  - `cell_hla_allele_set` can become very long because it stores the **union** of alleles for broad cell-context labels (e.g., `B cell`, `PBMC`, `splenocyte`) across many studies; one mapping example reached `len=2699` (`n=240` alleles).
  - `reference_text` is long but less dominant (longest seen around `len=2368` in this corpus).
  - sample `cell_hla_allele_set` values from artifacts include short singletons (e.g., `HLA-DR`) and very large semicolon-delimited unions for generic contexts.
- Follow-up fix:
  - tightened allele-set token filtering so `cell_hla_allele_set` only keeps allele-like identifiers (canonical `*` alleles and murine `H2-*` shorthand), excluding generic tokens like `HLA class I`, `H2 class II`, `MHC class I`, serotype/mutant-style labels.
  - switched lookup from broad `cell_context` unions to strict `(pmid, cell_context)` keys to avoid cross-study allele inflation.
  - single-pass cellular handling now keeps cellular rows only when an allele set is truly known (direct informative `mhc_allele` or strict lookup hit).
  - added tests in `tests/test_cross_source_dedup.py` for the stricter token contract and mixed-token lookup behavior.
- Verification:
  - `pytest -q tests/test_cross_source_dedup.py tests/test_data_cli.py tests/test_train_cli.py` -> `49 passed`.

---

# Receptor-Free Canonical Path + Training Sanity (2026-03-06)

## Spec

Goal: finish the receptor-sequence removal on the canonical runtime path, keep pMHC-only `tcr_evidence` supervision, verify the resulting stack still trains, and surface the next real bottlenecks before a longer Modal run.

## Plan

- [x] Remove receptor tensors from canonical `PrestoSample` / `PrestoBatch`, predictor APIs, trainer entrypoints, and default task registry.
- [x] Keep pMHC-only `tcr_evidence` targets and method-panel supervision wired through loader, collator, model outputs, and loss computation.
- [x] Remove 10x receptor supervision from canonical train/CLI paths and convert merged `tcr` rows to `tcr_evidence`.
- [x] Rewrite stale tests around the receptor-free contract and verify the focused suite.
- [x] Run a real local `train_iedb` no-AMP canary and fix the first runtime regressions it exposes.
- [ ] Finish the remote Modal diagnostic and inspect probe separation / epoch trajectory before deciding on a longer run.

## Review

- Canonical runtime is now receptor-free:
  - `data/collate.py`, `data/loaders.py`, `models/presto.py`, `training/trainer.py`, `inference/predictor.py`, `cli/main.py`, `cli/predict.py`, `cli/evaluate.py`, `scripts/train_synthetic.py`, `scripts/train_iedb.py`
  - `tcr_a_tok` / `tcr_b_tok`, chain aux labels, TCR matcher outputs, and `predict_chain` / `embed_tcr` entrypoints are gone from the active path.
- `tcr_evidence` remains as pMHC-only supervision:
  - VDJdb rows now feed `tcr_evidence_label` + 3-bin method panel targets.
  - merged `record_type="tcr"` now classifies as `tcr_evidence` rather than `tcr_pmhc`.
- Canonical training/CLI no longer advertises or loads 10x receptor-sequence supervision.
- Focused verification passed:
  - `pytest -q tests/test_loaders.py tests/test_tasks.py tests/test_trainer.py tests/test_train_iedb.py tests/test_train_cli.py tests/test_cross_source_dedup.py tests/test_collate.py tests/test_predictor.py tests/test_presto.py tests/test_training_e2e.py`
  - result: `271 passed`
- Two real runtime bugs were found and fixed by an actual local training run:
  - merged TSV loading was using strict `infer_mhc_class(...)` on coarse aliases like `HLA-DR1`; now it uses the optional path.
  - DR beta-only rows correctly defaulted to `DRA` at dataset assembly, but the index preload did not include that synthetic/default alpha chain; `_collect_unique_alleles(...)` now adds default `DRA` alleles for DRB inputs.
- Local no-AMP canary on the canonical `train_iedb` path completed successfully:
  - config: `profile=canary`, `batch_size=32`, `mhc_augmentation=0`, modest caps on each modality
  - dataset after filtering/augmentation: `652` samples, `17` train batches, `5` val batches
  - epoch result: `train_loss=1.7780`, `val_loss=1.3381`
  - probe after 1 epoch:
    - `SLLQHLIGL + HLA-A*02:01`: `KD≈3496 nM`, `bind≈0.0822`
    - `SLLQHLIGL + HLA-A*24:02`: `KD≈3306 nM`, `bind≈0.0876`
  - interpretation:
    - training is numerically healthy and the refactored stack is genuinely learning
    - allele discrimination for this probe is still not correct after a tiny local canary
- Modal findings so far:
  - a true full-data 1-epoch run starts cleanly now, but preprocessing is dominated by full-data synthetic-negative expansion and resolved-only filtering (`1.71M` elution rows dropped, `217k` T-cell rows dropped, `1.07M` synthetic elution negatives added), which makes it a poor interactive diagnostic loop.
  - switched to the smaller dedicated Modal sanity diagnostic to get a faster answer on `SLLQHLIGL` allele separation.

---

# Rapid Probe Triage + Throughput Audit (2026-03-07)

## Spec

Goal: get `SLLQHLIGL` to separate correctly between `HLA-A*02:01` and `HLA-A*24:02` as quickly as possible, while also finding the largest training-throughput bugs and determining the safest numeric mode for GPU training.

## Plan

- [ ] Verify the raw biological inputs end-to-end for the probe pair:
  - resolved allele representative chosen for `HLA-A*02:01` and `HLA-A*24:02`
  - extracted groove halves and tokenization
  - number/location of amino-acid differences reaching the model
- [ ] Run micro-overfit checks that isolate architecture vs. optimizer/data issues:
  - 2-allele probe-only overfit
  - tiny real-binding subset overfit
  - compare no-MHC / swapped-MHC / probe-paired logits and gradients
- [ ] Inspect internal signal flow for the probe and for real batches:
  - MHC encoder similarity for A0201 vs A2402
  - `pmhc_vec`, binding latents, and gradient norms by module/head
  - confirm MHC changes measurably perturb binding outputs early in training
- [ ] Audit real training composition and supervision pressure:
  - per-batch task counts and positive/negative balance
  - per-task loss magnitudes and gradient contributions
  - binding-label distribution by allele and class
- [ ] Enumerate numeric-mode and performance hypotheses:
  - bf16 vs fp32 safety on current code paths
  - whether fp16 is plausible at all
  - data-loader / preprocessing hotspots
  - synthetic-negative materialization cost
- [ ] Implement the highest-leverage fixes for:
  - faster diagnosis/training iteration
  - stronger early binding/MHC discrimination
  - numeric stability when using AMP
- [ ] Re-run short local and Modal diagnostics after each fix cluster until the probe is clearly moving in the right direction.

## Review

- In progress.
# Binding Specificity Recovery: Peptide Negatives + 50k Ceiling + A0201/A2402 Subset (2026-03-07)

## Spec

- Goal: strengthen peptide-specific binding learning quickly enough that short diagnostics stop collapsing into broad MHC priors, while keeping allele/class/species diversity intact in every batch.
- Primary questions:
  - does adding same-allele / different-peptide pressure improve `SLLQHLIGL` separation for `HLA-A*02:01` vs `HLA-A*24:02`?
  - does shifting the weak-binding ceiling from `100k nM` to `50k nM` make synthetic and censored weak binders better aligned with common baselines like MHCflurry?
  - can a larger binding-only A0201/A2402 subset show the architecture learning the right direction when trained on enough directly relevant data?
- Constraints:
  - keep the recently added diversity-aware batch sampler guarantees across allele, class, and species
  - prefer minimally coupled changes that can be verified independently
  - do not trust tiny or head-capped slices for this diagnostic

## Execution order

- [x] Phase 1: weak-binding target calibration + protected peptide scrambles
  - change the shared maximum affinity ceiling from `100k nM` to `50k nM`
  - make synthetic binding negatives default to fixed `50k nM` targets instead of sampling over a wide weak range
  - make peptide-scramble negatives force changes at peptide positions 1, 2, and the last residue
  - update any tests and target normalization assumptions that depend on the old ceiling
- [x] Phase 1 verification
  - affinity conversion tests and synthetic-negative tests pass
  - local diagnostics remain finite and numerically stable
- [x] Phase 2: focused A0201/A2402 binding diagnostic subset
  - add a helper that builds a larger binding-only subset centered on `HLA-A*02:01` and `HLA-A*24:02`
  - include quantitative binding rows for those alleles plus the existing synthetic negatives path
  - run a focused training sanity check and track the `SLLQHLIGL` probe trajectory
- [x] Phase 2 verification
  - subset summary reports sample counts, peptides, allele support, and same-peptide overlap
  - short training run completes and is analyzed against the probe
- [ ] Phase 3: decide whether scale-first is sufficient before adding another peptide-specific ranking loss
  - if the focused larger subset still fails to learn the probe direction, add a same-allele / different-peptide objective
  - otherwise prefer scale and cleanup over another new loss term

## Review

- Implemented:
  - shared affinity ceiling reduced to `50k nM`
  - synthetic binding negatives now default to fixed `50k nM`
  - protected peptide scramble for synthetic negatives now forces anchor changes at `P1`, `P2`, and `PΩ`
  - added `load_binding_records_for_alleles_from_merged_tsv(...)` for focused binding diagnostics
  - removed dead canonical-model modules from `Presto` and added checkpoint-time dropping of their legacy keys
- Verification:
  - `pytest -q tests/test_loaders.py tests/test_affinity.py tests/test_checkpointing.py tests/test_train_iedb.py tests/test_presto.py tests/test_train_synthetic.py tests/test_train_cli.py tests/test_data_cli.py`
  - result: `192 passed`
- Focused A0201/A2402 IEDB-only binding run:
  - real quantitative rows: `19,597`
  - selected panel rows before source filter helper: `21,568`
  - unique peptides:
    - `A*02:01`: `11,657`
    - `A*24:02`: `2,615`
  - shared peptides: `734`
  - with synthetic binding negatives the dataset reached `48,528` samples
  - 3-epoch CPU run on the focused subset produced the correct `SLLQHLIGL` sign:
    - epoch 1: `A0201 ≈ 192.98 nM`, `A2402 ≈ 194.38 nM`
    - epoch 2: `A0201 ≈ 280.17 nM`, `A2402 ≈ 280.31 nM`
    - epoch 3: `A0201 ≈ 260.19 nM`, `A2402 ≈ 260.62 nM`
  - interpretation:
    - the larger relevant dataset is enough to recover the correct direction
    - the gap is still tiny, so scale helps but peptide-specific discrimination is still weak
    - this argues for `scale-first` before adding another new binding objective

# MHC Warm-Start + Exact-IC50 Focused Binding (2026-03-08)

## Spec

- Goal: execute the new staged plan end to end:
  - one epoch of MHC-only warm-start pretraining on indexed groove sequences
  - warm-start the focused `HLA-A*02:01` vs `HLA-A*24:02` exact-IC50 affinity run from that checkpoint
  - measure whether the warm start improves real `IC50_nM` learning and probe separation without adding synthetic assumptions yet
- Constraints:
  - use all exact `IC50` rows for `HLA-A*02:01` and `HLA-A*24:02`
  - keep strict per-batch allele balance in the focused run
  - use `IC50_nM` as the primary supervised target
  - log `IC50_nM` directly in probe artifacts so training target and diagnostics match
  - keep this step synthetic-free and ranking-free unless a verification failure requires a correction

## Execution order

- [ ] Phase 1: verify and harden the new warm-start code path
  - confirm `forward_mhc_only(...)` works on the shared encoder path
  - confirm `scripts/pretrain_mhc_encoder.py` builds valid group-balanced datasets and saves a compatible checkpoint
  - confirm `scripts/focused_binding_probe.py` can warm-start from a checkpoint and logs `IC50_nM` in probe artifacts
- [ ] Phase 2: add/adjust targeted tests
  - add a `forward_mhc_only(...)` smoke test
  - add focused probe regression coverage for exact-only filtering / warm-start load path / IC50 artifact logging where practical
- [ ] Phase 3: local verification
  - run `py_compile` on the touched scripts/model files
  - run targeted `pytest`
  - run a small local MHC pretrain smoke
  - run a small local warm-started focused exact-IC50 smoke
- [ ] Phase 4: Modal execution
  - run one-epoch full MHC pretrain on Modal
  - run the full exact-IC50 focused A0201/A2402 experiment with that checkpoint as initialization
- [ ] Phase 5: analysis
  - compare against the prior non-warm-start exact-IC50 baseline
  - inspect whether `SLLQHLIGL`, `FLRYLLFGI`, and `NFLIKFLLI` move in the right direction
  - decide whether the next step is multi-allele expansion or more binding-specific objective changes

## Review

- Verification completed:
  - `python -m py_compile models/presto.py scripts/focused_binding_probe.py scripts/pretrain_mhc_encoder.py scripts/train_modal.py tests/test_presto.py tests/test_focused_probe.py tests/test_pretrain_mhc_encoder.py`
  - `pytest -q tests/test_pretrain_mhc_encoder.py tests/test_presto.py tests/test_focused_probe.py tests/test_train_iedb.py` -> `118 passed`
  - local MHC pretrain smoke ran clean and emitted a compatible checkpoint
  - local warm-started focused exact-IC50 smoke ran clean and emitted `ic50_nM` probe artifacts
- Modal MHC warm-start run:
  - run id: `mhc-pretrain-20260308b`
  - one epoch on the full indexed groove corpus
  - final metrics:
    - `train_loss=0.1094`
    - `val_loss=0.0716`
    - `train_class_acc=0.9987`
    - `val_class_acc=1.0000`
    - `train_species_acc=0.9273`
    - `val_species_acc=0.9706`
- Modal focused exact-IC50 warm-start run:
  - run id: `a0201-a2402-ic50-exact-allrows-ic50only-warmstart-20260308i`
  - contract:
    - all exact `IC50` rows for `HLA-A*02:01` and `HLA-A*24:02`
    - no synthetic negatives
    - no ranking losses
    - strict per-batch allele balance
    - trained on `IC50_nM`
    - initialized from `/checkpoints/mhc-pretrain-20260308b/mhc_pretrain.pt`
  - result vs prior non-warm-start baseline `a0201-a2402-ic50-exact-allrows-ic50only-20260308h`:
    - best val loss improved `0.9378 -> 0.9097`
    - final val loss improved `1.0156 -> 0.9420`
    - final train loss improved `0.5703 -> 0.5271`
  - final epoch 12 `IC50_nM` probes:
    - `SLLQHLIGL`: `A*02:01 ≈ 17.0 nM`, `A*24:02 ≈ 2333.9 nM`
    - `FLRYLLFGI`: `A*02:01 ≈ 53.3 nM`, `A*24:02 ≈ 588.3 nM`
    - `NFLIKFLLI`: `A*02:01 ≈ 3820.0 nM`, `A*24:02 ≈ 21.4 nM`
  - interpretation:
    - the MHC warm start materially improved the focused affinity run
    - the focused binding predictor now learns the expected direction for the key A0201-vs-A2402 probes on the real `IC50` output
    - `SLLQHLIGL` remains too optimistic for `A*24:02` versus the desired `>10,000 nM`, but it is now in the correct qualitative regime and far better separated than before
- Bug found and fixed during execution:
  - the MHC warm-start builder was admitting groove halves with invalid `?` tokens and crashing tokenization on Modal
  - fixed by validating extracted groove segments against the same allowed-AA contract before sample construction

# Warm-Start Trajectory + Multi-Allele + Incremental Mix-In (2026-03-08)

## Spec

- Goal: extend the successful warm-started exact-IC50 A0201/A2402 run in a controlled sequence:
  - first, make the per-epoch `SLLQHLIGL` `IC50_nM` trajectory explicit and plot it
  - second, test whether the improvement survives expansion to a small motif-diverse class-I panel
  - third, add one extra element from the older fuller training design at a time and measure whether it helps or hurts
- Constraints:
  - keep the clean warm-start exact-IC50 A0201/A2402 run as the reference baseline
  - do not add more than one extra training element per ablation
  - judge comparisons on the real `IC50_nM` output, not only KD/probe internals
  - keep reporting at least `SLLQHLIGL`, `FLRYLLFGI`, and `NFLIKFLLI`

## Execution order

- [ ] Phase 1: trajectory extraction and visualization
  - extract per-epoch `IC50_nM` for `SLLQHLIGL` on `HLA-A*02:01` and `HLA-A*24:02`
  - generate a compact plot and save it with the experiment artifacts
- [ ] Phase 2: multi-allele exact-IC50 panel
  - run a warm-started exact-IC50 experiment on a small class-I panel with solid data support
  - compare validation loss and tracked probe behavior against the A0201/A2402 baseline
- [ ] Phase 3: one-at-a-time old-design mix-ins
  - start from the clean warm-start exact-IC50 baseline
  - add one extra element per run, likely in this order:
    - same-allele peptide ranking
    - same-peptide allele ranking
    - synthetic negatives
    - broader direct-affinity assay mix beyond exact IC50 if still needed
  - compare each run directly against the clean baseline and the multi-allele baseline

## Review

- Phase 1 completed:
  - extracted per-epoch `IC50_nM` probe values for `SLLQHLIGL` from `a0201-a2402-ic50-exact-allrows-ic50only-warmstart-20260308i`
  - generated plot: `modal_runs/a0201-a2402-ic50-exact-allrows-ic50only-warmstart-20260308i/sllqhligl_ic50_over_epochs.png`
- Phase 2 completed:
  - warm-started multi-allele exact-IC50 panel run `class1-panel-ic50-exact-warmstart-20260308a`
  - adding motif-diverse class-I alleles improved biologic separation on tracked probes, especially `SLLQHLIGL` and `FLRYLLFGI`, though aggregate validation loss was worse than the 2-allele baseline
- Phase 3 completed for three one-factor mix-ins:
  - peptide-ranking only: improved tracked-probe biologic separation but worsened aggregate validation loss
  - allele-ranking only: harmful; degraded `NFLIKFLLI` and gave the worst validation loss
  - synthetic-negatives only: strongest overall one-factor addition so far, improving both tracked-probe separation and best validation loss
- Current best ingredients on exact `IC50_nM` binding are:
  - MHC warm start
  - strict per-batch allele balance
  - no allele-ranking term
  - synthetic negatives as the first extra mix-in to keep
- Recommended next run sequence:
  - combine multi-allele panel + warm start + synthetic negatives, still with allele-ranking off
  - if that holds, compare with adding peptide-ranking on top as the next single additional factor

# Class-I Quantitative Affinity Expansion (2026-03-08)

## Spec

- Goal: extend the successful warm-started A0201/A2402 exact-IC50 binding setup into a binding-only class-I quantitative affinity trainer over the full merged class-I corpus.
- Required data contract:
  - include all class-I quantitative affinity rows from `merged_deduped.tsv`
  - keep distinct supervised outputs for `KD_nM`, `IC50_nM`, and `EC50_nM`
  - drop same-peptide allele-ranking entirely
  - allow censored quantitative rows through the censor-aware loss
  - preserve allele diversity at batch time instead of row-capping the dataset
- Required model contract:
  - affinity outputs must be conditionable on binding assay metadata, not just pMHC features
  - carry binding assay metadata through `BindingRecord -> PrestoSample -> PrestoBatch -> forward_affinity_only`
  - use assay/context embeddings on the affinity path so residual assay heads can adapt by assay type / method / conditions
- Current corpus sizing:
  - class-I quantitative binding rows in merged TSV: `150,743`
  - source: all `IEDB`
  - qualifiers: `103,644 exact`, `47,099 greater-than`
  - measurement mix:
    - `KD (~IC50)`: `64,696`
    - `KD (~EC50)`: `38,072`
    - `IC50`: `27,616`
    - `KD`: `18,962`
    - `EC50`: `1,397`
- Success criteria:
  - training runs cleanly on Modal with no row cap
  - tracked probe biology stays correct on `SLLQHLIGL`, `FLRYLLFGI`, `NFLIKFLLI`
  - aggregate validation on the broader class-I quantitative task is stable
  - if it fails, produce a concrete recovery plan tied to observed diagnostics

## Execution order

- [ ] Phase 1: add binding assay-context plumbing
  - extend `BindingRecord` to retain assay metadata needed for affinity context
  - extend `PrestoSample` / `PrestoBatch` and collate binding assay context tensors
  - keep the context contract parallel to the full model style: assay type / method / culture-like conditions
- [ ] Phase 2: add affinity assay-context embeddings
  - add a small affinity-context encoder in the affinity path
  - use it in KD bias and IC50/EC50 residual heads without changing the public output names
  - keep the path optional so old checkpoints can still load or remap cleanly
- [ ] Phase 3: generalize the focused binding trainer to class-I quantitative panels
  - load all class-I quantitative rows from the merged TSV
  - support batch-balanced training across many alleles without dropping most of the dataset
  - keep `binding_contrastive_weight=0`
  - keep distinct `KD/IC50/EC50` supervision active
- [ ] Phase 4: local verification
  - add targeted tests for new binding context collation and affinity-context forward path
  - run focused/unit tests covering the new binding-only class-I mode
- [ ] Phase 5: Modal experiment
  - run MHC warm start if needed
  - run the class-I quantitative affinity trainer on Modal with no row cap and no allele-ranking
  - save summaries and probe plots
- [ ] Phase 6: analysis / recovery
  - compare against the two-allele baseline and the multi-allele exact-IC50 panel
  - if broad class-I quantitative training hurts probe behavior, write a recovery plan before further architectural changes
- [ ] Phase 7: class-II compatibility check
  - once the class-I quantitative path is stable, add class-II quantitative affinity rows with the same assay-context contract
  - evaluate whether joint class-I/class-II affinity training degrades the class-I probe panel
  - if class-II hurts class-I, decide between:
    - class-specific affinity heads over a shared groove trunk
    - staged pretraining / finetuning by class
    - separate batch balancing / curriculum by MHC class

## Review

- Phase 1 completed:
  - binding assay metadata now flows through `BindingRecord -> PrestoSample -> PrestoBatch -> Presto.forward_affinity_only`
- Phase 2 completed:
  - affinity path now consumes assay-context embeddings for assay-specific calibration
- Phase 3 completed locally:
  - focused trainer now supports `--train-all-alleles` with class filtering and global balanced batching
- Phase 4 completed:
  - targeted suites passed: `161 passed`
- Phase 5 in progress:
  - launched broad Modal run `class1-quant-affinity-warmstart-20260308b`
  - contract:
    - all class-I quantitative binding rows
    - warm-start init from `mhc-pretrain-20260308b`
    - assay-context affinity path enabled
    - `affinity_loss_mode=full`
    - no synthetic negatives
    - no allele-ranking
  - current artifact snapshot:
    - dataset size `150,395`
    - train size `150,380`
    - val size `15`
    - epoch 1 probe `IC50_nM`:
      - `SLLQHLIGL`: `A*02:01 992.96`, `A*24:02 859.54`
      - `NFLIKFLLI`: `A*02:01 2213.02`, `A*24:02 1993.73`
  - note:
    - this run is invalid for model judgement because `train_all_alleles` hit a peptide-split bug and collapsed validation to `15` rows
    - bug fixed by treating an empty allele panel as “use all observed alleles” inside `_split_records_by_peptide(...)`
    - local verification after the fix:
      - targeted tests: `18 passed`
      - broad smoke split on a `1971`-row sample: `1577 train / 394 val`, instead of `1970 / 1`
    - relaunched corrected Modal run: `class1-quant-affinity-warmstart-20260308c`
- Phase 7 early technical check completed:
  - class-II quantitative corpus size: `91,408`
  - local all-alleles class-II smoke with `max_records=2048` completed cleanly
  - post-fix split stats: `1604 train / 404 val`
  - one class-II affinity epoch ran end-to-end with no resolution, collation, or forward-path failure
  - remaining question is behavioral: whether joint class-I + class-II affinity training degrades the class-I probe panel

# Class-II Core/PFR Design Options (2026-03-08)

## Current state

- The active binding latent already uses a single uniform core enumerator for both classes:
  - fixed `core_window_size = 9`
  - contiguous window start enumeration
  - N- and C-terminal PFR summaries
  - class-conditioned prior features
- This is biologically closer to class II than class I:
  - class II: contiguous 9-mer core plus terminal PFRs is a good first-order model
  - class I: 8-11mer binders often occupy the full groove, and longer binders are better described by bulges / register changes than by terminal PFRs

## Options

- [ ] Option 1: keep separate class-specific binding modules
  - class I:
    - full-peptide / 8-11mer binding module
    - no explicit PFR model
  - class II:
    - contiguous 9-mer core + PFR enumerator
  - combination:
    - shared encoder trunk
    - class-specific affinity heads mixed by explicit `mhc_class` or inferred `class_probs`
  - pros:
    - lowest risk to class-I performance
    - easiest to debug
  - cons:
    - not a uniform mechanism
    - duplicates logic

- [ ] Option 2: uniform contiguous window enumerator with class-conditioned priors
  - enumerate `(start, core_len)` for both classes
  - class I:
    - allow `core_len in {8,9,10,11}`
    - strong prior toward covering the full peptide for 8-11mers
    - strong penalty on long terminal PFRs / partial cores
  - class II:
    - strong prior toward `core_len = 9`
    - variable terminal PFRs allowed
  - combination:
    - one shared candidate lattice and one shared posterior
    - separate class-I / class-II calibration heads downstream
  - pros:
    - simplest uniform extension from the current code
    - matches the user's desire to do core enumeration for class I too
  - cons:
    - still mis-specifies class-I bulged ligands as terminal-overhang cases

- [ ] Option 3: uniform groove-contact register model
  - represent binding as assignment of peptide positions to a fixed set of groove-contact slots
  - allow monotonic alignments with:
    - terminal flanks as PFRs
    - optional skipped peptide positions / insertions for bulges
  - class I:
    - priors favor near-full occupancy of groove slots with very short flanks
    - insertions/bulges allowed in central positions
  - class II:
    - priors favor contiguous 9-mer register with longer terminal flanks
  - combination:
    - one shared register lattice
    - class-specific priors and readout calibration
  - pros:
    - best biological unification
    - handles both class-II PFRs and class-I bulges in one formalism
  - cons:
    - biggest implementation jump
    - harder optimization

- [ ] Option 4: soft slot-attention / monotonic alignment
  - learn 9 groove slots that attend to peptide positions
  - add regularization for:
    - monotonic order
    - compactness
    - class-I full-occupancy vs class-II flank tolerance
  - combination:
    - one shared differentiable alignment mechanism
    - class-specific priors / penalties only
  - pros:
    - flexible and uniform
    - avoids discrete search
  - cons:
    - harder to interpret
    - easier for the model to learn degenerate soft alignments

- [ ] Option 5: hybrid proposal-refinement model
  - coarse uniform enumerator proposes registers/windows
  - class-specific refinement heads rescore candidates
  - combination:
    - shared proposal lattice
    - separate class-I / class-II refinement and calibration
  - pros:
    - pragmatic compromise
    - easier migration path from the current model
  - cons:
    - still partially duplicates class-specific logic

## Recommended direction

- Recommend `Option 5` as the near-term path:
  - keep a single shared candidate-generation mechanism
  - extend it from fixed `9`-mer windows to a richer class-aware register lattice
  - use separate class-I and class-II refinement/calibration heads
- If we need the fastest low-risk integration first, use `Option 2` temporarily:
  - variable `core_len`
  - strong class-I penalties on partial cores / long terminal PFRs
  - then upgrade to a true register model if class-I long-peptide behavior remains wrong

## Acceptance criteria for adding class II

- The class-I probe panel must not materially regress after joint training:
  - `SLLQHLIGL`
  - `FLRYLLFGI`
  - `NFLIKFLLI`
- Class-II diagnostics should include:
  - DR-focused exact-IC50 probes with known distinct registers
  - posterior over core start / register, not just scalar affinity
- If joint class-I + class-II training harms class-I:
  - do not force one scalar affinity head
  - split calibration/refinement by class while keeping the groove trunk shared

## Benchmark handoff

- Detailed benchmark/spec file:
  - `tasks/class2_register_design_benchmark.md`
- Active benchmark matrix is now:
  - `M0 = G0 + R0 + C1`
  - `M1 = G1 + R1 + C1`
  - `M2 = G1 + R2 + C2`
  - `M3 = G3 + R3 + C2`
  - `M4 = G3 + R4 + C2`
  - `M5 = G2 + G4 + R4 + C2`
- Evaluation is staged:
  - Stage A: class-I preservation on the small motif-diverse class-I panel
  - Stage B: joint class-I + class-II quantitative affinity on Stage-A survivors only

## Immediate execution plan

- [ ] Phase 8: implement executable Stage-A variants
  - `M0 = G0 + R0 + C1`
  - `M1 = G1 + R1 + C1`
  - `M2 = G1 + R2 + C2`
  - defer `M3+` until the explicit slot/register mechanism exists
- [ ] Phase 9: add a benchmark harness
  - one script to launch and summarize Stage-A runs
  - one Modal sweep entrypoint
  - one local summarizer that updates the current best model as artifacts arrive
- [ ] Phase 10: run Stage-A Modal sweep
  - class-I exact-IC50 panel first
  - warm-start on
  - peptide-ranking on
  - allele-ranking off
  - no synthetic negatives initially
- [ ] Phase 11: summarize Stage-A results and pick survivors
  - rank by class-I preservation metrics and probe behavior
  - only then expand to Stage B with class-II quantitative affinity

## Stage-A sweep contract

- executable designs:
  - `M0 = groove_pos_mode=sequential, core_lengths=9, core_refinement=shared`
  - `M1 = groove_pos_mode=triple, core_lengths=8,9,10,11, core_refinement=shared`
  - `M2 = groove_pos_mode=triple, core_lengths=8,9,10,11, core_refinement=class_specific`
- seeds:
  - `41`
  - `42`
  - `43`
- class-I exact-IC50 panel:
  - `HLA-A*02:01`
  - `HLA-A*24:02`
  - `HLA-A*03:01`
  - `HLA-A*11:01`
  - `HLA-A*01:01`
  - `HLA-B*07:02`
  - `HLA-B*44:02`
- warm start:
  - `/checkpoints/mhc-pretrain-20260308b/mhc_pretrain.pt`
- probes:
  - `SLLQHLIGL`
  - `FLRYLLFGI`
  - `NFLIKFLLI`
- fixed recipe:
  - `measurement_profile=direct_affinity_only`
  - `measurement_type_filter=ic50`
  - `qualifier_filter=exact`
  - `affinity_loss_mode=full`
  - `binding_peptide_contrastive_weight=0.5`
  - `binding_contrastive_weight=0.0`
  - `synthetic_negatives=false`
  - `batch_size=128`
  - `epochs=12`

## Stage-A review criteria

- best checkpoint is the epoch with minimum validation loss
- primary ranking metric:
  - probe ordering count with `>=1.5x` separation
- secondary:
  - average log-ratio margin across the three probes
- tertiary:
  - best validation loss

## Stage-A review

- `M1` and `M2` both completed all `3` seeds on Modal and both achieved `3/3`
  correct probe orderings with `>=1.5x` separation at their best checkpoints.
- Current completed ranking:
  - `M1`:
    - mean best val loss `1.2977`
    - mean probe log10 margin `1.799`
    - best run `register-stagea-20260308b-m1-seed42`
  - `M2`:
    - mean best val loss `1.2591`
    - mean probe log10 margin `1.684`
    - best run `register-stagea-20260308b-m2-seed43`
- Interpretation:
  - `M1` is the current winner for class-I preservation because it produces
    stronger biologic probe separation while staying close on validation loss.
  - `M2` remains a viable alternate because its validation loss is slightly
    better on average.
- `M0` baseline is still incomplete:
  - a direct debug run (`register-m0-debug-20260308`) produced valid 1-epoch
    artifacts and reached `2/3` correct probe orderings
  - the detached 12-epoch baseline launches did not publish checkpoint
    artifacts, so the baseline row is still provisional
- Published summary table:
  - `modal_runs/register_design_stage_a/options_vs_perf.md`
- Durable experiment ledger:
  - `tasks/experiment_log.md`
- Follow-up affinity experiment plan:
  - `tasks/affinity_followup_plan.md`

## Stage-B immediate contract

- entrants:
  - `M1`
  - `M2`
- objective:
  - test whether adding class-II quantitative affinity breaks class-I probe
    behavior
- recipe:
  - `train_all_alleles=true`
  - `train_mhc_class_filter=all`
  - `measurement_profile=direct_affinity_only`
  - `measurement_type_filter=ic50`
  - `qualifier_filter=exact`
  - same warm start, peptide ranking, and no synthetic negatives
- evaluation:
  - keep the class-I probe panel fixed:
    - `SLLQHLIGL`
    - `FLRYLLFGI`
    - `NFLIKFLLI`
  - compare against the Stage-A best checkpoints for class-I regression
  - if class-I probe ordering degrades materially, class-II joint training is
    not safe under that design

## Combined affinity ablation

- [ ] Phase 12: run the combined focused-affinity experiment the user asked for
  - 1 epoch MHC class/species warm start
  - synthetic negatives on
  - peptide ranking on
  - allele ranking off
  - quantitative affinity only for the main experiment
- [ ] Phase 13: make the run contract explicit in the review
  - specify whether this is the 2-allele or broader class-I panel
  - log the exact synthetic modes used
  - log whether the anchor-aware strategy is `none` or `property_opposite`
  - log the exact measurement profile / type filter / qualifier filter
- [ ] Phase 14: audit qualitative binding labels
  - count the qualitative label vocabulary in the merged corpus
  - determine whether labels are only binary or include ordinal levels like
    `Strong Positive > Positive > Weak Positive > Negative`
  - decide whether the current label space is suitable for pairwise ranking
- [ ] Phase 15: summarize whether qualitative binding should enter the focused
  affinity trainer
  - if the label vocabulary is mostly ordinal and consistent, propose a clean
    pairwise/ordinal contract
  - if the label space is noisy or mostly binary/free text, keep it out of the
    focused quantitative runs

## Combined affinity ablation review contract

- main experiment:
  - broader class-I panel if possible, otherwise explicit 2-allele fallback
  - warm start on
  - peptide ranking on
  - allele ranking off
  - synthetic negatives on
  - quantitative affinity supervision only
- report:
  - exact dataset slice
  - synthetic negative modes and counts
  - whether anchor-aware synthetic negatives were enabled
  - best checkpoint probe values for:
    - `SLLQHLIGL`
    - `FLRYLLFGI`
    - `NFLIKFLLI`
  - comparison against:
    - `E004` warm start + synth
    - `E006` broader class-I panel
    - `M1` Stage-A winner

## Combined affinity ablation review

- active run:
  - `class1-panel-ic50-exact-warmstart-synth-peprank-20260309a`
- launch contract:
  - 1 epoch MHC class/species warm start via
    `/checkpoints/mhc-pretrain-20260308b/mhc_pretrain.pt`
  - explicit class-I panel:
    - `HLA-A*02:01`
    - `HLA-A*24:02`
    - `HLA-A*03:01`
    - `HLA-A*11:01`
    - `HLA-A*01:01`
    - `HLA-B*07:02`
    - `HLA-B*44:02`
  - `measurement_profile=direct_affinity_only`
  - `measurement_type_filter=ic50`
  - `qualifier_filter=exact`
  - `affinity_loss_mode=full`
  - `synthetic_negatives=true`
  - `negative_ratio=1.0`
  - `class_i_anchor_strategy=property_opposite`
  - `binding_peptide_contrastive_weight=0.5`
  - `binding_contrastive_weight=0.0`

## Immediate model cleanup

- [ ] Phase 16: thread scalar affinity/stability scores into assay outputs
  - expose `binding_affinity_score` and `binding_stability_score` as explicit outputs
  - feed `binding_affinity_score` into the quantitative affinity assay path
  - feed `binding_stability_score` into the stability assay path
  - keep compatibility aliases for existing probe outputs
- [ ] Phase 17: verify direct-only score wiring
  - update focused/full forward tests for the new score outputs
  - confirm `forward_affinity_only()` and full `forward()` agree on the score tensors

## Score-to-assay review

- wiring verification:
  - `pytest -q tests/test_presto.py tests/test_checkpointing.py tests/test_focused_probe.py`
  - result: `73 passed`
- first implementation was too aggressive:
  - adding affinity score redundantly into multiple assay residual/bias paths regressed the old synthetic benchmark contract
- narrowed implementation:
  - keeps affinity score on the canonical mixed-KD route
  - keeps stability-score conditioning on stability assays
  - removes the extra duplicate score injection into KD-bias / assay-residual paths
- benchmark result:
  - `E012` (`E004`-like warm start + synth): failed, `IC50` outputs collapsed toward the weak tail
  - `E013` (`E006`-like warm start + broader class-I panel): passed, all three class-I probes remained correct-sign
- current launch point:
  - use the broader real-data class-I panel as the next ablation base
  - do not trust the current synthetic-negative recipe as a default path until it is redesigned
# Epoch-Refreshed Synthetic Negatives For Focused Affinity (2026-03-09)

## Spec

- Goal: fix the focused affinity synthetic-negative contract so synthetic rows do not become a static, over-reused calibration artifact.
- Root cause confirmed from artifact-backed runs:
  - `E004` and `E012` used the same real split and the same synthetic counts.
  - The failure was not a data split change; it was the interaction between:
    - one fixed synthetic pool generated before training
    - exact per-batch allele balancing
    - heavy reuse of the minority-allele synthetic rows across every epoch
- Required contract changes:
  - regenerate synthetic negatives at every epoch from the fixed real-train split
  - make the real:synthetic ratio explicit at batch construction time, not only via dataset-level `negative_ratio`
  - support synthetic-mode isolation (`peptide_scramble` only, `mhc_scramble` only, etc.) for ablations
  - audit groove preparation separately for real rows and each synthetic mode
- Constraints:
  - validation stays real-only
  - same peptide-family real train/val split as the current focused pipeline
  - preserve strict per-batch allele balance
  - do not silently change the broad trainer yet; fix and benchmark the focused path first

## Execution order

- [x] Phase 1: implement epoch-refreshed synthetic generation
  - add focused-run controls for:
    - `synthetic_refresh_each_epoch`
    - synthetic mode selection / subsets
    - explicit batch synthetic fraction
  - rebuild the train dataset and loader at each epoch from:
    - fixed real-train rows
    - freshly generated synthetic negatives using an epoch-dependent seed
- [x] Phase 2: implement explicit real:synth batch balancing
  - replace the focused allele-only sampler with a sampler that balances by:
    - target allele
    - real vs synthetic
  - keep exact target-allele slot balance per batch
  - make synthetic fraction deterministic per batch when synthetic rows are enabled
- [x] Phase 3: add synthetic-mode isolation support
  - allow running the focused trainer with:
    - all current synthetic modes
    - any single mode in isolation
    - selected subsets of modes
  - log the exact mode set and per-epoch synthetic counts into `summary.json`
- [x] Phase 4: add groove audits for real and synthetic rows
  - audit record-level `prepare_mhc_input(...)` status / fallback usage by source bucket
  - audit dataset-level resulting groove-half lengths / missing-chain behavior by source bucket
  - explicitly report whether any synthetic mode produces pathological MHC inputs
- [x] Phase 5: verification
  - targeted pytest for focused sampler / epoch refresh / synthetic mode parsing / groove audit helpers
  - local smoke proving:
    - epoch 1 and epoch 2 synthetic rows differ
    - train batches hit the configured real:synth ratio
    - validation remains real-only
    - groove audits pass on both real and synthetic rows
- [ ] Phase 6: Modal ablations
  - rerun the focused warm-start exact-`IC50` two-allele experiment with:
    - no synthetics
    - refreshed all-mode synthetics at low ratio
    - refreshed single-mode ablations
  - compare at minimum:
    - `SLLQHLIGL`
    - `FLRYLLFGI`
    - `NFLIKFLLI`
  - identify which synthetic modes preserve or destroy known-good probe behavior

## Review

- Confirmed from existing artifacts:
  - `E004` and `E012` both used:
    - `6234` real train rows
    - `6234` synthetic train rows
    - `1559` real validation rows
    - the same six synthetic modes, `1039` rows each
  - train batches were only allele-balanced, not real:synth balanced
  - expected batch composition was roughly `50%` synthetic, but not guaranteed
  - per epoch, the minority allele pool was reused about `8.46x`
  - synthetic rows were generated once before training and then reused for all epochs
- Early groove audit on the existing generator:
  - `peptide_*`, `no_mhc_*`, and sampled `mhc_random` rows produced valid groove inputs in the focused audit
  - `mhc_scramble` showed meaningful fallback usage and needs explicit isolation benchmarking
- Decision:
  - fix the focused synthetic contract first
  - then benchmark synthetic modes one by one before reintroducing them into broader affinity training
- Implementation completed:
  - `scripts/focused_binding_probe.py` now supports:
    - epoch-refreshed synthetic generation
    - explicit `batch_synthetic_fraction`
    - isolated synthetic mode subsets
    - per-epoch groove audits for real and synthetic sources
  - `StrictAlleleBalancedBatchSampler` now balances:
    - allele
    - real vs synthetic slots
  - validation stays real-only
  - `pytest -q tests/test_focused_probe.py tests/test_train_iedb.py` -> `76 passed`
- Local smoke verified:
  - epoch 1 and epoch 2 synthetic seeds differ
  - real rows stay groove-clean
  - `peptide_scramble` stays groove-clean
  - `mhc_scramble` shows fallback-heavy pathological groove generation
- Modal synthetic-mode ablations completed so far:
  - `none`:
    - run: `synth-ablate-none-20260309a`
    - best epoch `9`, val loss `0.6882`
    - `SLLQHLIGL`: `110.0` vs `2382.4 nM`
    - `FLRYLLFGI`: `104.8` vs `1342.7 nM`
    - `NFLIKFLLI`: `8.2` vs `69.2 nM`
  - `all`:
    - run: `synth-ablate-all-20260309a`
    - best epoch `9`, val loss `0.6768`
    - `SLLQHLIGL`: `20867.7` vs `43182.3 nM`
    - `FLRYLLFGI`: `21534.9` vs `23838.5 nM`
    - `NFLIKFLLI`: `4857.2` vs `33225.5 nM`
    - interpretation: better val loss, much worse biologic calibration
  - `peptide_scramble` only:
    - run: `synth-ablate-peptide_scramble-20260309a`
    - best epoch `9`, val loss `0.6599`
    - `SLLQHLIGL`: `26647.3` vs `27514.0 nM`
    - `FLRYLLFGI`: wrong-sign (`20751.0` vs `16238.1 nM`)
    - `NFLIKFLLI`: `8975.4` vs `41394.1 nM`
    - interpretation: lower val loss, destroys A0201-specific ranking
  - `peptide_random` only:
    - run: `synth-ablate-peptide_random-20260309b`
    - best epoch `8`, val loss `0.6961`
    - `SLLQHLIGL`: `32915.2` vs `46817.0 nM`
    - `FLRYLLFGI`: `37859.7` vs `40158.8 nM`
    - `NFLIKFLLI`: wrong-sign (`40345.3` vs `44217.2 nM`)
    - interpretation: preserves groove structure but still collapses useful probe ranking
  - `mhc_scramble` only:
    - run: `synth-ablate-mhc_scramble-20260309b`
    - best epoch `5`, val loss `0.7136`
    - `SLLQHLIGL`: `619.1` vs `1103.7 nM`
    - `FLRYLLFGI`: `208.8` vs `272.4 nM`
    - `NFLIKFLLI`: wrong-sign (`269.1` vs `209.5 nM`)
    - groove audit:
      - sampled synthetic rows used fallback `54/128`
      - statuses: `no_cys_pairs`, `alpha3_fallback`, `no_alpha2_pair`
      - noncanonical groove lengths were common
    - interpretation: structurally invalid enough that it should not be a default negative mode
- Current best conclusion:
  - refreshed synthetics plus explicit real:synth balancing fixed the experimental contract
  - but on the current score-fed `IC50` path, the no-synthetic baseline is still the best biologic behavior
  - `peptide_scramble` and `peptide_random` are not automatically safe
  - `mhc_scramble` is actively suspect because it degrades groove construction on synthetic rows


# Re-Baselining Synthetic Ablations On The Strongest Affinity Path (2026-03-09)

## Spec

- Goal: stop evaluating synthetic and auxiliary changes on the already-regressed score-fed assay path, and instead re-run them on the strongest known class-I baseline contract.
- Problem confirmed from experiment log:
  - old broader class-I baseline `E006` gave much stronger biologic separation than the current score-fed analog `E013`
  - current synthetic ablations (`synth-ablate-*`) therefore answer only which modes harm the weaker path, not which modes improve the strongest path
- Required work:
  - identify the exact architectural difference between old `E006` and current `E013`
  - make that stronger path selectable again without reverting unrelated code
  - verify local parity against `E006`-like behavior as closely as possible
  - then rerun synthetic / auxiliary experiments on top of that strongest baseline
- Constraints:
  - do not silently change the default model path until the benchmark table is complete
  - keep probe panel fixed: `SLLQHLIGL`, `FLRYLLFGI`, `NFLIKFLLI`
  - keep warm start and broader class-I panel in the baseline

## Execution order

- [ ] Phase 1: identify and isolate the regression source
  - diff the current score-fed assay path against the older stronger affinity path
  - decide whether the right fix is:
    - a config switch restoring the old path
    - or a code change making the old path canonical again
- [ ] Phase 2: restore a selectable strongest baseline
  - implement the minimal change needed so the old stronger affinity path can be benchmarked in the current tree
  - keep outputs/checkpoints compatible where practical
- [ ] Phase 3: verify baseline parity
  - local smoke on the broader class-I exact `IC50` panel
  - Modal rerun of an `E006`-like baseline
  - record whether `SLLQHLIGL` returns to the old stronger regime
- [ ] Phase 4: rerun experiments on top of the strongest baseline
  - no synthetics
  - peptide ranking only
  - single-mode synthetic ablations, starting with the structurally safest modes
  - explicitly exclude `mhc_scramble` unless a later design justifies it
- [ ] Phase 5: update tables and conclusions
  - separate:
    - results on the weaker score-fed path
    - results on the restored strongest baseline
  - recommend next default training contract based on the stronger-path table

## Review

- Trigger for this re-baselining:
  - current synthetic-ablation table is valid but not decision-grade for the main model because it is built on a regressed base (`E013`-like behavior)
  - next comparisons must be run on the strongest known broader class-I baseline instead
- Progress:
  - regression source isolated:
    - stronger older path = legacy assay wiring
    - weaker newer path = `score_context` assay wiring
  - implementation:
    - `models/presto_modules.py` now supports `affinity_assay_mode = legacy|score_context`
    - `models/presto.py` and `scripts/focused_binding_probe.py` pass the mode through explicitly
    - focused benchmark CLI defaults to `legacy` so benchmark work now starts from the stronger path
  - verification:
    - `python -m py_compile models/presto.py models/presto_modules.py scripts/focused_binding_probe.py tests/test_presto.py`
    - `pytest -q tests/test_presto.py tests/test_focused_probe.py tests/test_train_iedb.py`
    - result: `128 passed`
  - launched parity rerun on the restored strong base:
    - Modal app: `ap-liwR5X7Dztff4gasmao1KB`
    - run id: `class1-panel-ic50-exact-warmstart-legacy-20260309b`
    - contract:
      - broader class-I panel
      - exact `IC50`
      - warm-start checkpoint `mhc-pretrain-20260308b`
      - no synthetics
      - no peptide ranking
      - no allele ranking
      - `affinity_assay_mode=legacy`
  - next ablation order after parity is confirmed:
    - `none`
    - peptide ranking only
    - `peptide_random` only
    - `no_mhc_alpha` only
    - `no_mhc_beta` only
    - keep `mhc_scramble` excluded unless later evidence justifies it
  - launched on the restored strong base:
    - `class1-panel-ic50-exact-warmstart-legacy-peprank-20260309b`
    - `class1-panel-ic50-exact-warmstart-legacy-synth-peptide-random-20260309b`
    - `class1-panel-ic50-exact-warmstart-legacy-synth-no-mhc-alpha-20260309b`
    - `class1-panel-ic50-exact-warmstart-legacy-synth-no-mhc-beta-20260309b`
  - correction:
    - these launches were not true `E006` parity runs because they incorrectly included `--train-all-alleles --train-mhc-class-filter I`
    - live setup showed `rows=24515`, proving the run had broadened beyond the original 7-allele panel
    - exact `E006` contract should have only the explicit 7 probe/train alleles and about `10193` exact `IC50` rows after filtering
  - immediate fix:
    - stop the misconfigured all-class-I runs
    - relaunch exact 7-allele `E006`-parity baseline on `affinity_assay_mode=legacy`
    - only then launch ablations on top of that exact baseline
  - parallel experiments to run while corrected parity completes:
    - exact same 7-allele contract on `affinity_assay_mode=score_context`
    - exact same 7-allele contract on `legacy + peptide ranking`
    - exact same 7-allele contract on `M1` (`groove_pos_mode=triple`, `binding_core_lengths=8,9,10,11`, shared refinement) with `legacy`
    - exact same 7-allele contract on `M1 + peptide ranking` with `legacy`
  - rationale:
    - `score_context` run measures whether the restored regression diagnosis is correct on a truly matched dataset
    - `legacy + peptide ranking` tests whether ranking helps once the base is correct
    - `M1` tests whether the stronger class-I design still helps under the exact `E006` data contract
  - completed matched-run result:
    - `legacy_m1` is the current best class-I affinity design on the exact 7-allele `E006` contract
    - probe best-checkpoint values:
      - `SLLQHLIGL`: `37.3` vs `29588.2 nM`
      - `FLRYLLFGI`: `32.8` vs `24346.2 nM`
      - `NFLIKFLLI`: `5749.3` vs `6.10 nM`
    - `score_context` remains materially weaker on the same data slice
    - peptide ranking is mixed and should not be the default on top of `legacy_m1`
  - next sequence approved:
    - promote `legacy_m1` as the class-I benchmark base
    - safe synthetic ablations on top of `legacy_m1`:
      - `none`
      - `peptide_random`
      - `no_mhc_alpha`
      - `no_mhc_beta`
    - then add censored quantitative rows with `qualifier_filter=all`
    - only after that test MHC-II entry against `legacy_m1`
- [ ] Inspect current TCR-evidence path and confirm whether it consumes receptor input or only pMHC features
- [ ] Audit obvious dead-code / wasted-compute paths in Presto forward DAG and focused binding trainer
- [ ] Review current pair-mining implementation and identify concrete ways to speed it up without changing future semantics

## Review
- Claude cleanup review:
  - `models/presto.py` / `models/presto_modules.py` simplification is coherent.
  - It removes redundant downstream vectors and dead parameters, but it does not materially change the startup path in `scripts/focused_binding_probe.py`.
  - The runtime speedup plan still applies almost unchanged for startup/setup work.
- Validation after cleanup:
  - `pytest -q tests/test_presto.py tests/test_checkpointing.py tests/test_predictor.py`
  - result: `99 passed`
- Focused runner correction:
  - fixed a real bug where epoch summaries and artifact writes had drifted outside the epoch loop in `scripts/focused_binding_probe.py`.
  - verification:
    - `python -m py_compile scripts/focused_binding_probe.py`
    - `pytest -q tests/test_focused_probe.py tests/test_presto.py tests/test_checkpointing.py tests/test_predictor.py`
    - result: `127 passed`
- Phase 1 startup-cache execution:
  - implemented contract-hash caching in `scripts/focused_binding_probe.py` using:
    - `DatasetContract`
    - `PreparedBindingState`
    - `_prepare_real_binding_state(...)`
  - cache stores:
    - filtered real binding rows
    - train/val split
    - MHC sequence resolution map
    - probe-support summaries for explicit probe peptides
  - local miss/hit smoke on the same contract:
    - run 1 setup: `35.43s`, `cache_hit=false`
    - run 2 setup: `5.53s`, `cache_hit=true`
  - so the prepared-state cache is real and cuts setup by about `6.4x` locally on the same focused contract
- New bottleneck surfaced by the smoke:
  - summary artifact writing still imports Matplotlib on the critical path
  - first local run spent about `4.15s` in `summary_write_wall_s`
  - even the cache-hit run still spent about `3.39s`
  - logs show temporary Matplotlib/font-cache initialization, so plotting/import overhead is now one of the next obvious startup/runtime targets
- Follow-up runtime fix:
  - `scripts/focused_binding_probe.py` now supports `--probe-plot-frequency {epoch,final,off}`
  - default is now `final`
  - local cached 2-epoch smoke with `probe_plot_frequency=final`:
    - epoch 1 `summary_write_wall_s`: `0.0017s`
    - epoch 2 `summary_write_wall_s`: `3.86s`
  - so the Matplotlib/font-cache hit moved off the per-epoch hot path and only lands on the final epoch artifact write
- Setup-stage timing instrumentation:
  - focused setup logs now include:
    - `prepare_real_binding_state_s`
    - `dataset_build_s`
    - `val_loader_build_s`
    - `model_init_and_warm_start_s`
    - `probe_setup_s`
  - cached 1-epoch smoke with plotting off:
    - `prepare_real_binding_state_s`: `0.0033s`
    - `dataset_build_s`: `0.5881s`
    - `val_loader_build_s`: `0.0001s`
    - `model_init_and_warm_start_s`: `0.0298s`
    - `probe_setup_s`: `4.3340s`
    - total `setup_wall_s`: `5.8957s`
  - current startup bottleneck on a cache hit is now clearly `probe_setup_s`, not row filtering/splitting
- Probe-setup fix:
  - probe evaluation now reuses `prepared_state.mhc_sequences` and only falls back to loading the full MHC index if a requested probe allele is missing
  - cached 1-epoch smoke with plotting off after this change:
    - `prepare_real_binding_state_s`: `0.0013s`
    - `dataset_build_s`: `0.4658s`
    - `val_loader_build_s`: `0.0001s`
    - `model_init_and_warm_start_s`: `0.0294s`
    - `probe_setup_s`: `0.0006s`
    - total `setup_wall_s`: `1.2663s`
  - so the cache-hit setup path improved again from `5.90s` to `1.27s`
  - remaining startup cost on the cached path is now mostly `PrestoDataset` construction
  - larger 7-allele exact-`IC50` cold-start smoke on the same code path:
    - `cache_hit=false`
    - `prepare_real_binding_state_s`: `29.7984s`
    - `probe_setup_s`: `23.0579s`
    - `total setup_wall_s`: `53.8008s`
  - implication:
    - repeated-run startup is now cheap on a cache hit
    - cold starts on the real multi-allele contracts are still dominated by contract preparation and probe setup
- `PrestoDataset` MHC-pair memoization:
  - added an internal `_resolved_mhc_pair_cache` in `data/loaders.py` keyed by `(mhc_class, species, allele, direct_seq, mhc_b, allow_default_class_i_beta)`
  - goal: avoid repeated `prepare_mhc_input(...)` / groove-half preparation for repeated alleles within one dataset build
  - verification:
    - `pytest -q tests/test_focused_probe.py tests/test_presto.py tests/test_checkpointing.py tests/test_predictor.py tests/test_loaders.py`
    - result: `163 passed`
  - measured impact on the tiny cached focused smoke was neutral (`dataset_build_s ~0.47s -> ~0.51s`), so this needs a larger repeated-allele benchmark before calling it a real win

- [x] Inspect current TCR-evidence path and confirm whether it consumes receptor input or only pMHC features
- [x] Audit obvious dead-code / wasted-compute paths in Presto forward DAG and focused binding trainer
- [x] Review current pair-mining implementation and identify concrete ways to speed it up without changing future semantics

## Review
- TCR evidence is currently a pMHC-only auxiliary output from `pmhc_vec`; no receptor tokens are consumed in the active model path.
- Biggest runtime wastes identified from code inspection: `forward_affinity_only()` still executes full `forward()`, unconditional Python-heavy pair mining runs even when weights are zero, and strict allele balancing inflates an 8k-row train split into ~39k sampled examples per epoch.
- There is still legacy receptor-related code outside the active affinity path (`training/tasks.py` TCR pairing/pMHC tasks, predictor compatibility APIs), plus full forward computes T-cell and TCR-evidence heads even for affinity-only benchmarks.
- Pair mining can keep current semantics but should move to precomputed batch metadata / index tensors and avoid per-batch GPU->CPU `.tolist()` conversions and nested Python loops.


# Runtime/Dataflow Refactor (2026-03-10)

## Spec

- Goal: remove stale receptor-sequence training task code and prepare the focused affinity trainer for a fixed-dataset, index-driven augmentation/ranking pipeline.
- Constraints:
  - keep the active pMHC-only `tcr_evidence` head and data path
  - remove only unreachable receptor-sequence task code (`tcr_pairing`, `tcr_pmhc`) and their private helpers/exports
  - do not change current training semantics for active affinity benchmarks in the same patch unless verified
- Follow-on runtime design to preserve semantics:
  - keep the real base dataset fixed for a run
  - represent ranking/contrastive pairs as index tensors over that fixed dataset
  - generate epoch-specific synthetic samples as an append-only synthetic index space beyond the fixed dataset size
  - move pair selection / synthetic scheduling off the hot forward path and into epoch-state preparation

## Execution order
- [x] Phase 1: remove stale receptor-sequence training tasks
  - delete `TCRPairingTask` and `TCRpMHCMatchingTask`
  - delete private helpers used only by those tasks
  - remove stale exports from `training/__init__.py`
  - keep `TcrEvidenceTask` intact
- [x] Phase 1 verification
  - `pytest -q tests/test_tasks.py tests/test_training_e2e.py`
  - targeted import smoke for `training`
- [ ] Phase 2: write the fixed-dataset/index-pair refactor plan into `tasks/todo.md`
  - specify dataset IDs / peptide IDs / allele IDs carried in batch metadata
  - specify epoch-state object for synthetic append space + pair-index tensors
  - specify async producer boundary for next-epoch state generation

- Phase 1 verification: `pytest -q tests/test_tasks.py tests/test_training_e2e.py` -> `33 passed`


# Indexed Pair Mining Refactor (2026-03-10)

## Spec

- Goal: keep the shared canonical model path, but refactor focused training dataflow so ranking/contrastive and synthetic augmentation operate on fixed dataset metadata and epoch-state indices instead of per-batch token tuple mining.
- Requirements:
  - add fixed metadata fields to samples/batches/dataset for:
    - `dataset_index`
    - `peptide_id`
    - `allele_id`
    - `bind_target_log10`
    - `bind_qual`
  - preserve current training semantics for active losses
  - generate epoch-specific synthetic append rows and pair/ranking indices from the fixed dataset
  - pair/ranking loss code should no longer call `pep_tok.detach().cpu().tolist()` or rebuild peptide groups from token tuples
  - this work must stay on the canonical shared model, not a separate affinity-only architecture fork

## Execution order
- [x] Phase 1: inspect focused dataset / sample / batch construction path
  - identify where to assign stable dataset indices and peptide/allele IDs
  - identify how current synthetic refresh hooks into epoch loop
- [x] Phase 2: extend sample/batch metadata
  - add fields to `PrestoSample` / `PrestoBatch` / collator outputs
  - ensure dataset construction populates stable `dataset_index`, `peptide_id`, `allele_id`, `bind_target_log10`, `bind_qual`
- [x] Phase 3: add epoch-state object
  - represent current epoch training population as fixed real rows + append-only synthetic rows
  - store pair/ranking candidate indices against that epoch population
- [x] Phase 4: rewrite pair mining/loss input path
  - replace token-tuple grouping with index-based tensors/metadata
  - preserve current loss semantics and metrics
- [x] Phase 5: verification
  - targeted tests for metadata fields, pair-index generation, and synthetic append indexing
  - focused training smoke / existing tests

## Review
- pending


# Binding Regression Ablation (2026-03-10)

## Spec

- Goal: diagnose whether the cleaned architecture regressed class-I affinity because the kinetic branch now consumes `binding_affinity_vec` (256-d) instead of the older `interaction_vec` (512-d), while keeping one canonical model.
- Fixed benchmark contract:
  - 7-allele class-I panel
  - exact `IC50`
  - warm start from the MHC pretrain checkpoint
  - `affinity_assay_mode=legacy`
  - `groove_pos_mode=triple`
  - `binding_core_lengths=8,9,10,11`
  - no synthetics
  - no peptide ranking
  - no allele ranking
- Target old reference:
  - old `legacy_m1` best checkpoint from `class1-panel-ic50-exact-legacy-m1-e006match-20260309c`
  - epoch-3 and epoch-10 probe values are the comparison anchors
- Scope:
  - only change the affinity/kinetic input plumbing
  - do not fork a specialized model
  - do not change dataset, sampler, or training contract

## Variants

- `A0 current_cleaned`
  - current cleaned model
  - `binding_kinetic_input_mode=affinity_vec`
- `A1 old_kinetic_input`
  - restore old kinetic branch input
  - `binding_kinetic_input_mode=interaction_vec`
- `A2 fused_kinetic_input`
  - diagnostic compromise
  - fuse `interaction_vec` and `binding_affinity_vec` through a small projection, then feed BindingModule
- `A3 old_kinetic_input_plus_current_rest`
  - same as `A1`; keep as the expected recovery candidate for extension to 12 epochs if it wins

## Success criteria

- Primary:
  - match or beat old epoch-3 probe behavior on:
    - `SLLQHLIGL`
    - `FLRYLLFGI`
    - `NFLIKFLLI`
- Secondary:
  - if a 3-epoch winner is clear, extend it to 12 epochs and compare to old epoch-10 / epoch-12 checkpoints
- Rejection:
  - any variant that worsens `FLRYLLFGI` and `SLLQHLIGL` together vs `A0`
  - any variant that destabilizes `NFLIKFLLI` further than the current cleaned baseline

## Execution order
- [ ] Phase 1: implement toggles
  - restore `interaction_dim` awareness in `AffinityPredictor`
  - add `binding_kinetic_input_mode={affinity_vec,interaction_vec,fused}`
  - pass `interaction_vec` through `predict_affinity_from_trunk`
- [ ] Phase 2: verify locally
  - shape/forward tests for all modes
  - focused local smoke for the matched contract
- [ ] Phase 3: launch Modal 3-epoch ablations
  - `A0`, `A1`, `A2`
- [ ] Phase 4: compare against old epoch-3 references
  - if `A1` or `A2` wins, extend that mode to 12 epochs

## Review
- pending


# Directness Bake-Off (2026-03-10)

## Spec

- Goal: test whether stronger direct segment-to-affinity information flow recovers or exceeds the old class-I behavior, using the groove transformer as an explicit control and preserving one canonical Presto model.
- User-provided external control:
  - groove-transformer control on the 7-allele panel reportedly reached very high `SLLQHLIGL` separation on a broader numeric contract
  - this must be benchmarked on the same contracts we use for Presto, otherwise it is only suggestive
- Contracts to test:
  - `C0 exact_ic50_peptide_split`
    - 7-allele panel
    - exact `IC50`
    - peptide-family split
    - warm start for Presto variants
  - `C1 broad_numeric_random_split`
    - 7-allele panel
    - `numeric_no_qualitative` binding rows
    - qualifier-aware / censored quantitative supervision
    - random split to match the groove baseline claim

## Hypotheses

- `H1`: the cleaned Presto affinity path is too indirect; direct pooled segment summaries will help.
- `H2`: the current shared-stream model can be rescued by a small direct segment residual branch without reverting the rest of the refactor.
- `H3`: the strong groove-transformer result is largely due to contract/directness, not just “transformers beat Presto”.
- `H4`: lower model width may help optimization / signal preservation on this focused task.

## Design matrix

- Controls
  - `G0`: GrooveBaselineModel (mean-pool MLP)
  - `G1`: GrooveTransformerModel (`embed=128`, `n_layers=2`, `nhead=4`) — direct control
- Canonical Presto variants
  - `P0`: current cleaned `legacy_m1`
  - `P1`: `P0` + direct pooled segment residual into `binding_affinity_vec`
  - `P2`: `P0` + direct pooled segment residual into both `binding_affinity_vec` and `binding_stability_vec`
  - `P3`: `P0` + segment-residual gate (learned mixing between interaction and direct segment branch)
  - `P4`: `P1` with `d_model=128`
  - `P5`: `P0` with `d_model=128`
- Optional second batch if first 8 are stable
  - `P6`: `P3` with `d_model=128`
  - `P7`: `P0` on broad contract with dynamic ranking/synthetic knobs matching current canonical training defaults

## Initial run budget

- Stage 1: 8 runs in parallel
  - `G0`, `G1`, `P0`, `P1`, `P2`, `P3`, `P4`, `P5`
- Epoch budget
  - `3` epochs first for matched early comparison
- Metrics
  - per-epoch:
    - train/val loss
    - `SLLQHLIGL`, `FLRYLLFGI`, `NFLIKFLLI`
  - derived:
    - allele ratio on probes
    - best epoch by val loss
    - best epoch by probe composite score

## Acceptance criteria

- On `C0`, beat current cleaned `P0` by epoch 3 on:
  - `SLLQHLIGL`
  - `FLRYLLFGI`
  - without worsening `NFLIKFLLI`
- If any design clearly wins on `C0`, extend it to `12` epochs
- Only then compare `C1` broad-contract behavior

## Important comparability notes

- `C0` peptide split vs `C1` random split must never be conflated in summaries.
- The groove-transformer control is allowed to be non-canonical; it is a control, not the production architecture.
- Canonical Presto experiments must stay on the shared model path.

## Execution order
- [ ] Phase 1: implement direct segment residual variants in canonical Presto
- [ ] Phase 2: add matched benchmark harness entries for `G0/G1/P0..P5`
- [ ] Phase 3: local smoke on `C0`
- [ ] Phase 4: launch 8-run Modal bake-off on `C0`
- [ ] Phase 5: compare early results and extend winners

## Review
- pending

- Indexed pair-mining refactor landed on the canonical shared model path: fixed sample metadata (`dataset_index`, `peptide_id`, `allele_id`, `bind_target_log10`) now flows through `PrestoBatch`, pair candidates are collated as index tensors, and focused ranking losses no longer rebuild peptide groups from `pep_tok.detach().cpu().tolist()`.
- Epoch train state now preserves a fixed real dataset and appends per-epoch synthetic rows with dataset-index offsets via `CombinedSampleDataset`; synthetic IDs begin after the real dataset size.
- Stale receptor-sequence task code (`TCRPairingTask`, `TCRpMHCMatchingTask`) was removed; pMHC-only `tcr_evidence` remains.
- Verification: `pytest -q tests/test_focused_probe.py tests/test_tasks.py tests/test_training_e2e.py tests/test_presto.py` -> `111 passed`


# Multi-Allele Runtime/Training Sweep (2026-03-10)

## Spec

- Goal: benchmark 16 runtime/performance variants on the ~44k multi-allele binding dataset on Modal, using the canonical shared model path.
- Fixed semantic contract:
  - multi-allele class-I binding dataset around the known ~44k-row contract
  - ranking terms enabled in every run
  - censor-aware quantitative losses on KD/IC50/EC50 assay heads
  - 3 epochs per run
  - collect startup time, per-epoch wall-clock, GPU timing breakdown, and accuracy/probe metrics
- Deliverables:
  - manifest of all runs
  - one results table with runtime + accuracy metrics
  - recommendation for fastest effective configuration

## Execution order
- [ ] Phase 1: confirm exact dataset contract and runner support for the 44k binding benchmark
- [ ] Phase 2: define 16 runtime variants and launcher
- [ ] Phase 3: launch all Modal runs in parallel
- [ ] Phase 4: collect summaries / logs / timing metrics
- [ ] Phase 5: rank variants by wall-clock and training effectiveness

## Review
- pending

# Directness Bake-Off Round 2 (2026-03-10)

## Spec

- Goal: test whether the next accuracy gains come from better positional encoding and assay-head coupling on top of the strongest current canonical variant from round 1, while keeping one shared Presto model and using the broader quantitative binding contract where assay representation actually matters.
- Round-1 winner to branch from:
  - `P5`
  - `d_model=128`
  - `groove_pos_mode=triple`
  - `binding_core_lengths=8,9,10,11`
  - `binding_core_refinement=shared`
  - `affinity_assay_mode=legacy`
  - `binding_kinetic_input_mode=affinity_vec`
  - `binding_direct_segment_mode=off`
- Fixed contract for round 2:
  - 7-allele class-I panel
  - probe peptides: `SLLQHLIGL`, `FLRYLLFGI`, `NFLIKFLLI`
  - warm start from `mhc-pretrain-20260308b`
  - broad quantitative contract:
    - `measurement_profile=numeric_no_qualitative`
    - `measurement_type_filter=""`
    - `qualifier_filter=all`
  - no synthetic negatives in the first factorial
  - no ranking losses in the first factorial
  - 3 epochs
- Hypotheses to test:
  1. current peptide position encoding may be leaving signal on the table
  2. current groove position encoding may be leaving signal on the table
  3. assay heads may benefit from a shared base affinity logit plus assay-specific residuals driven by pooled peptide/MHC summaries
- Small-factorial design to keep interactions interpretable for canonical Presto:
  - peptide pos mode: `triple` vs `triple_plus_abs`
  - groove pos mode: `triple` vs `triple_plus_abs`
  - assay residual mode: `legacy` vs `shared_base_segment_residual`
- That yields an 8-run matrix on the same canonical model.
- Controls on the same broad contract:
  - `G0`: groove MLP, pure regression
  - `G1`: groove transformer, pure regression
  - `G0R`: groove MLP + ranking
  - `G1R`: groove transformer + ranking
- Total batch size for the sweep: 12 runs.

## Execution order

- [ ] Phase 1: record round-1 directness bake-off results in a compact local table
- [ ] Phase 2: add model toggles
  - `peptide_pos_mode={triple,triple_plus_abs}`
  - extend `groove_pos_mode={sequential,triple,triple_plus_abs}`
  - `affinity_assay_residual_mode={legacy,shared_base_segment_residual}`
- [ ] Phase 3: verify locally
  - unit tests for parser/config plumbing
  - one local smoke on the new `triple_plus_abs` and assay-residual mode
- [x] Phase 4: launch the 8-run factorial plus 4 groove controls on Modal
- [ ] Phase 5: compare against:
  - old `legacy_m1` epoch-3 reference
  - round-1 `P5`
  - groove-transformer controls on the same broad contract
- [ ] Phase 6: choose the next 8-run batch
  - likely augmentation / ranking interactions on the winning round-2 design

## Review

- Round-1 directional read:
  - `G0` is not competitive
  - `G1` is a useful control but its reported wins elsewhere were on a broader data contract, so it should now be compared on that broader contract rather than the exact-IC50 peptide-split contract
  - `P5` (`d_model=128`, no direct segment residual) is the strongest finished canonical variant so far
  - the direct segment residual is not obviously helping once `d_model` is reduced
- Round-2 launch:
  - launcher:
    - `scripts/benchmark_design_round2.py`
  - manifest:
    - `modal_runs/directness_bakeoff_round2/manifest.json`
  - variants:
    - `modal_runs/directness_bakeoff_round2/variants.md`

## Follow-up (2026-03-11)

- [ ] Phase 4a: fix groove-control launch contract and rerun `G0/G1/G0R/G1R`
  - current failure is CLI-only (`--design-id` unsupported by `groove_baseline_probe.py`)
  - rerun them on the same broad contract as `P00..P07`
- [ ] Phase 4b: materialize `P00..P07` broad-contract results into a proper table
  - write `modal_runs/directness_bakeoff_round2c/options_vs_perf.md`
  - include:
    - design definition
    - setup time
    - epoch count
    - train/val loss
    - probe values and ratios
    - quick read / recommendation
- [ ] Phase 5: run the next broad-contract positional sweep
  - add `abs_only` positional modes for peptide and groove
  - compare:
    - `triple`
    - `abs_only`
    - `triple_plus_abs`
  - start with a minimal factorial on the same broad quantitative contract
- [ ] Phase 6: run assay-output parameterization sweep
  - keep the canonical shared model fixed
  - compare target/output encodings for `KD/IC50/EC50`:
    - current `log10(nM)` with `50k` cap
    - `log10(nM)` with `100k` cap
    - bounded MHCflurry-like transform with `50k`
    - bounded MHCflurry-like transform with `100k`
  - keep censor-aware loss active on inequality rows
- [ ] Phase 7: update the broad-contract benchmark docs
  - explicitly record which assay families are used in `numeric_no_qualitative`
  - record qualifier mix and target transform semantics

## Follow-up Review

- `P00..P07` on the broad quantitative contract completed under `directness-r2c`.
- Current leading broad-contract Presto variants:
  - `P01` best validation loss
  - `P03` best overall compromise
  - `P05` strong `FLRYLLFGI`
- The first `directness-r2` launcher was invalid because it killed `modal run --detach` too early.
- `directness-r2c` is the trustworthy round-2 sweep.


# Experiments Registry (2026-03-11)

## Spec

- Goal: create a canonical `experiments/` registry so Codex/Claude runs do not interfere and can learn from each other.
- Requirements:
  - one unified experiment log under `experiments/`
  - each entry records:
    - agent/model responsible
    - exact dataset/curation contract
    - training/pretraining parameters
    - tested conditions
    - runtime + evaluation metrics
    - takeaway
    - artifact paths
  - each experiment gets its own dated subdirectory with plots/data/links
  - backfill key completed runs that already have trustworthy artifacts

## Execution order

- [x] Phase 1: inspect round-3 run status and collect current manifests/results
- [x] Phase 2: create `experiments/` directory structure and canonical log format
- [x] Phase 3: backfill key completed experiment families from `modal_runs/` into `experiments/`
- [x] Phase 4: ensure current/future sweeps write summaries into `experiments/` paths
- [x] Phase 5: summarize round-3 status and registry status for the user

## Review

- Canonical registry created under:
  - [experiments/](/Users/iskander/code/presto/experiments/README.md)
- Unified logs created:
  - [experiment_log.md](/Users/iskander/code/presto/experiments/experiment_log.md)
- Backfilled experiment directories:
  - [strong-base-ablate](/Users/iskander/code/presto/experiments/2026-03-09_1200_codex_strong-base-ablate)
  - [runtime-multiallele-44k](/Users/iskander/code/presto/experiments/2026-03-10_1200_codex_runtime-multiallele-44k)
  - [directness-round2](/Users/iskander/code/presto/experiments/2026-03-11_0900_codex_directness-round2)
  - [directness-round3](/Users/iskander/code/presto/experiments/2026-03-11_1300_codex_directness-round3)
- Round-3 results parsed into:
  - [options_vs_perf.md](/Users/iskander/code/presto/modal_runs/directness_bakeoff_round3/options_vs_perf.md)
  - [options_vs_perf.json](/Users/iskander/code/presto/modal_runs/directness_bakeoff_round3/options_vs_perf.json)
- Registry protocol added to:
  - [AGENTS.md](/Users/iskander/code/presto/AGENTS.md)

## Launcher Integration (2026-03-11)

### Spec

- Goal: make future benchmark/sweep launchers write into `experiments/...` by default instead of only `modal_runs/...`.
- Constraints:
  - preserve explicit `--out-dir` override
  - work for Codex, Claude, or any other agent via an explicit/ENV `agent_label`
  - create a usable per-experiment directory even before results are parsed
  - update the canonical markdown registry automatically

### Execution order

- [ ] Phase 1: add shared experiment-registry helper for launcher scripts
- [ ] Phase 2: patch active benchmark launchers to default to `experiments/...`
- [ ] Phase 3: write launcher-side stub README + markdown registry stub automatically
- [ ] Phase 4: verify the patched launchers still write manifests/variants correctly

## Broad-Contract Sweep Expansion (2026-03-11)

### Spec

- Goal: continue on the broad quantitative class-I contract after the `P00..P07` round-2 sweep by (1) restoring the groove-only controls, (2) making the round-2 results easy to compare, and (3) expanding the design space in ways the user explicitly asked for:
  - absolute-only positional encodings for peptide and groove halves
  - multiple affinity target/output parameterizations for `KD/IC50/EC50`
- Fixed contract for the next sweeps:
  - 7-allele panel:
    - `HLA-A*02:01`
    - `HLA-A*24:02`
    - `HLA-A*03:01`
    - `HLA-A*11:01`
    - `HLA-A*01:01`
    - `HLA-B*07:02`
    - `HLA-B*44:02`
  - `measurement_profile=numeric_no_qualitative`
  - `qualifier_filter=all`
  - warm start from `mhc-pretrain-20260308b`
  - no synthetics
  - no ranking losses for the canonical Presto round-2 position/output sweep unless explicitly specified in a control
- New experimental factors:
  - positional modes:
    - peptide: `triple`, `abs_only`, `triple_plus_abs`
    - groove: `sequential`, `triple`, `abs_only`, `triple_plus_abs`
  - affinity target/output encoding:
    - current `log10(nM)` with `50k` cap
    - `log10(nM)` with `100k` cap
    - bounded MHCflurry-like target with `50k` cap
    - bounded MHCflurry-like target with `100k` cap
- Deliverables:
  - fixed groove-control reruns on the same broad contract
  - `modal_runs/directness_bakeoff_round2c/options_vs_perf.md`
  - next sweep manifest and leaderboard on the broad contract

### Execution order

- [x] Phase 1: fix `groove_baseline_probe.py` CLI contract and rerun `G0/G1/G0R/G1R`
- [x] Phase 2: write `modal_runs/directness_bakeoff_round2c/options_vs_perf.md` with P/G results and assay/qualifier contract summary
- [x] Phase 3: add `abs_only` positional modes to canonical Presto and launch a broad-contract positional sweep
- [x] Phase 4: add affinity target/output encoding variants and launch a broad-contract encoding sweep
- [ ] Phase 5: summarize which position/output choices preserve or improve probe behavior under the broad contract

### Review

- `G0/G1/G0R/G1R` reran cleanly under `directness-r2g`.
  - `G1` (groove transformer, pure regression) is the strongest groove-only control:
    - `SLLQHLIGL`: `10.7 / 18265.6 nM`
    - `FLRYLLFGI`: `11.3 / 13867.8 nM`
    - `NFLIKFLLI`: `904.1 / 4004.3 nM`
  - `G1R` is weaker than `G1` on the broad contract and still misses `NFLIKFLLI` sign by epoch 3.
  - `G0/G0R` are not competitive.
- `modal_runs/directness_bakeoff_round2c/options_vs_perf.md` now includes both canonical Presto variants and groove controls on the exact same broad contract.
- Round-3 broad-contract sweep launched under `directness-r3`:
  - positional sweep `Q00..Q08` includes `abs_only` peptide/groove modes
  - encoding sweep `E00..E03` compares:
    - `log10` + `50k`
    - `log10` + `100k`
    - `mhcflurry` + `50k`
    - `mhcflurry` + `100k`

## Experiment Registry Simplification (2026-03-11)

### Spec

- Goal: make the markdown experiment log the single canonical registry and align launcher/helper instructions with Claude's richer human-readable format.
- Requirements:
  - remove `experiments/experiment_log.jsonl` as a maintained source of truth
  - update `AGENTS.md` so future agents use the markdown registry format by default
  - expand `experiments/README.md` with a concrete experiment entry template and technical guidance for describing dataset curation, training params, runtime, metrics, and takeaways
  - update launcher helper code so experiment initialization writes markdown/README only, not JSONL
  - clean references in task docs to avoid telling future agents to maintain both formats

### Execution order

- [x] Phase 1: remove JSONL references from policy/docs and replace with markdown-only registry instructions
- [x] Phase 2: update `experiments/README.md` with a richer markdown template and technical experiment-writing guide
- [x] Phase 3: simplify `scripts/experiment_registry.py` to stop maintaining JSONL
- [x] Phase 4: remove the obsolete `experiments/experiment_log.jsonl` file and stale task references
- [ ] Phase 5: verify the registry helper and summarize agreement/disagreement with Claude's markdown rewrite

## Experiments Directory Operating Model (2026-03-11)

### Spec

- Goal: define everything that belongs under `experiments/` so multiple agents can work in parallel without interfering, while sharing ideas, TODOs, plans, and completed results.
- Requirements:
  - completed experiment families stay in timestamped experiment directories
  - there is one canonical markdown experiment log
  - each agent has a place for rough ideas / brainstorms
  - each agent has a coarse-grained experiment TODO list
  - detailed plans can be promoted from those TODOs into explicit planning docs
  - structure must make handoff between Codex and Claude straightforward
  - instructions must live both in `AGENTS.md` and inside `experiments/`

### Execution order

- [x] Phase 1: define the directory layout and rules in `experiments/README.md`
- [x] Phase 2: add agent-specific idea/TODO/plan placeholders under `experiments/agents/`
- [x] Phase 3: update `AGENTS.md` so future agents follow the same structure
- [x] Phase 4: remove the obsolete JSONL references/file as part of the same cleanup
- [ ] Phase 5: summarize the operating model clearly for Claude/user handoff

### Review

- `experiments/experiment_log.md` is now the single canonical experiment registry.
- Removed the parallel `experiments/experiment_log.jsonl` file and stopped launcher/helper code from maintaining it.
- Added detailed operating-model docs:
  - `experiments/README.md`
  - `experiments/EXPERIMENT_WORKFLOW.md`
- Added per-agent working areas:
  - `experiments/agents/codex/{ideas.md,todo.md,plans/}`
  - `experiments/agents/claude/{ideas.md,todo.md,plans/}`
- Updated `AGENTS.md` to require the markdown experiment format and the per-agent idea/todo/plan structure.
- Patched active launcher scripts to default into timestamped `experiments/...` directories via `scripts/experiment_registry.py`:
  - `benchmark_design_round2.py`
  - `benchmark_design_round3.py`
  - `benchmark_assay_ablation.py`
  - `benchmark_runtime_multiallele.py`
  - `benchmark_runtime_variants.py`
  - `benchmark_register_designs.py`
  - `benchmark_directness_designs.py`
- Verification:
  - `python -m py_compile scripts/experiment_registry.py scripts/benchmark_design_round2.py scripts/benchmark_design_round3.py scripts/benchmark_assay_ablation.py scripts/benchmark_runtime_multiallele.py scripts/benchmark_runtime_variants.py scripts/benchmark_register_designs.py scripts/benchmark_directness_designs.py`

## Experiments Workflow Rename + Template Tightening (2026-03-11)

### Spec

- Goal: rename `experiments/OPERATING_MODEL.md` to a clearer name (`experiments/EXPERIMENT_WORKFLOW.md`) and tighten the experiment-log/template requirements so normalization preserves the scientific/training details the user cares about.
- Requirements:
  - choose a clearer filename for the experiments workflow guide
  - update all references in `AGENTS.md` and `experiments/README.md`
  - explicitly tell future agents/Claude what the workflow guide is for
  - expand the experiment template requirements to preserve:
    - dataset and curation details
    - training and pretraining details
    - synthetic-data contract
    - loss terms
    - assay-label -> output mapping
    - comparison tables with condition descriptions
    - conclusions / takeaways

### Execution order

- [ ] Phase 1: rename the workflow guide and update references
- [ ] Phase 2: tighten `experiments/README.md` requirements/template
- [ ] Phase 3: update `AGENTS.md` so Claude/future agents are explicitly pointed at the guide
- [ ] Phase 4: summarize the new name and the normalization requirements

## Positional Composition Bakeoff Queue Launch (2026-03-11)

### Spec

- Goal: launch the full 16-condition positional-composition bakeoff as independently queued detached Modal apps instead of one monolithic launcher process that blocks on the first submission.
- Requirements:
  - keep one shared experiment family under `experiments/`
  - preserve a single `manifest.json` and `variants.md`
  - submit each design independently so Modal can queue them
  - keep the broad 7-allele numeric/censored contract fixed
  - include both canonical Presto (`P00..P07`) and groove-transformer (`G00..G07`) controls

### Execution order

- [ ] Phase 1: add per-design selection/append support to `benchmark_positional_composition.py`
- [ ] Phase 2: create the shared experiment family directory
- [ ] Phase 3: launch all 16 designs as independent detached submissions into that family
- [ ] Phase 4: verify app IDs are recorded in the family manifest and report the live queue/running set
## 2026-03-12 Assay-head round1 summary
- [x] Parse manifest/logs into structured metrics
- [x] Write options_vs_perf.md/json/csv under experiment dir
- [x] Generate plots for key metrics/probes
- [x] Update experiment family README with conclusions
- [x] Update experiments/experiment_log.md canonical entry

## 2026-03-12 DP00/DP01 OOM debug
- [ ] Confirm default GPU and actual VRAM from logs
- [ ] Compare DP00/DP01 vs surviving nearby variant(s)
- [ ] Summarize likely root cause and next experiments

## 2026-03-12 Modal hardware comparison
- [ ] Define matched hardware matrix (A100, H100!, H200) on one heavy and one stable broad-contract design
- [ ] Add experiment plan under experiments/agents/codex/plans
- [ ] Launch hardware comparison on Modal with fixed batch size and collect metrics
- [ ] Write experiment family README/options table and update experiment_log.md

## 2026-03-12 Hardware Generalization Closure
- [x] Parse all six raw app logs into per-epoch and terminal structured metrics
- [x] Generate per-condition and combined plots under the experiment analysis dir
- [x] Write options_vs_perf.md/json and finish the experiment README
- [x] Update experiments/experiment_log.md with the completed summary and takeaway

# User asks to compare 50k vs 100k across encodings and summarize target-space performance
- [ ] Inspect broad target-space experiment artifacts and determine available prediction/eval outputs
- [ ] Compute or regenerate per-condition metrics: probe peptides, exact-IC50 rank correlation, <=500nM classification metrics
- [ ] Create summary plots/tables comparing 50k vs 100k across log10 and mhcflurry encodings
- [ ] Write results into the target-space experiment dir and update experiment_log.md if new metrics are added

## 2026-03-12 Experiment Metrics Policy Update
- [ ] Add explicit future-experiment metric policy to experiment guidance
- [ ] Require val and test metrics in experiment registry entries
- [ ] Require per-example prediction dumps sufficient to recompute exact-IC50 rank and threshold metrics
- [ ] Document exceptions for legacy-comparison experiments that intentionally omit a test split

## 2026-03-12 Broad Target-Space Rerun With Held-Out Metrics
- [ ] Define fixed train/val/test split policy for the broad 7-allele numeric contract
- [ ] Save per-example val/test predictions and labels for exact-IC50 metric recomputation
- [ ] Compute held-out metrics: loss, exact-IC50 rank correlation, <=500 nM classification metrics, probe metrics
- [ ] Rerun A03/A07 x {log10, mhcflurry} x {50k, 10k} on Modal with H100!
- [ ] Write full results into a new experiment directory and canonical log

# Distributional vs Regression BA Heads Implementation (2026-03-12, codex)

## Execution plan
- [ ] Freeze the comparison contract: use a self-contained GrooveTransformer backbone with the best broad-contract positional family (`mlp(concat(start,end,nterm_frac,cterm_frac))`), factorized assay metadata available to the heads, broad 7-allele numeric class-I contract, deterministic peptide-group split seed `42`, batch size `256`, `H100!`, AdamW, LR `1e-4`, `warmup_cosine`, 10 epochs, and the standard probe panel (`SLLQHLIGL`, `FLRYLLFGI`, `NFLIKFLLI`)
- [ ] Reuse/extend existing broad-contract data preparation to produce deterministic peptide-group train/val/test splits
- [ ] Implement shared assay-factor embeddings and the four assay integration modes in a dedicated `scripts/distributional_ba/assay_integration.py`
- [ ] Implement head families: MHCflurry regression, log-MSE regression, Two-Hot, HL-Gauss
- [ ] Implement censor-aware uncensored/censored losses for all heads, including D1-adjusted-edge censoring and D2 fixed-edge censoring
- [ ] Implement per-example val/test prediction dumps and the requested metric bundle
- [ ] Implement plotting/analysis script for the 32-run bakeoff
- [ ] Add targeted tests for target transforms, censored losses, distributional targets, and assay integration behavior
- [ ] Run local smoke on 1 regression + 1 distributional condition
- [ ] Launch the full 32-run Modal sweep on `H100!` with a frozen reproduce bundle
- [ ] Harvest metrics, plots, and canonical experiment-log entry

## 2026-03-13 Distributional BA Head Experiment
- [x] Audit current distributional benchmark code and define a fixed broad-contract backbone/training spec where only output-head/encoding/integration varies
- [x] Update tasks/lessons.md for the target-encoding-variable correction
- [x] Write a clean fixed-contract benchmark plan in `experiments/agents/codex/plans/2026-03-13_clean-distributional-ba-heads.md`
- [ ] Freeze the exact contract in code and launcher metadata:
  - broad 7-allele numeric class-I contract from `data/merged_deduped.tsv`
  - assay families: `IC50`, direct `KD`, `KD (~IC50)`, `KD (~EC50)`, `EC50`
  - qualifiers: `all`
  - deterministic peptide-group split seed `42`, `80/10/10`
  - batch size `256`
  - epochs `10`
  - GPU `H100!`
  - optimizer `AdamW(weight_decay=0.01)`
  - fixed LR/schedule for all 12 runs: `lr=1e-4`, `warmup_cosine`
  - standard probes: `SLLQHLIGL`, `FLRYLLFGI`, `NFLIKFLLI`
- [ ] Replace the mutable `AblationEncoder` dependency with a self-contained fixed groove-transformer backbone under `scripts/distributional_ba/`
  - use the best broad-contract positional family from prior sweeps: `mlp(concat(start,end,nterm_frac,cterm_frac))`
  - keep the backbone identical across all 12 conditions
- [ ] Narrow the condition matrix to the clean 12-condition head-only rerun:
  - `mhcflurry_{50k,200k}`
  - `log_mse_{50k,200k}`
  - `twohot_d2_logit_{50k,200k}_K{64,128}`
  - `hlgauss_d2_logit_{50k,200k}_K{64,128}`
- [ ] Keep only the output layer varying across the 12 conditions:
  - regression: `mhcflurry`, `log_mse`
  - distributional: `twohot_d2_logit`, `hlgauss_d2_logit`
  - caps/targets exactly as specified by the 12-condition matrix
- [ ] Remove `D1-affine` from the clean rerun and document why:
  - the prior 32-condition sweep showed repeated collapse / mis-specification signs
  - only `D2-logit` should be treated as a viable distributional family in the clean benchmark
- [ ] Save full held-out artifacts per run:
  - `metrics.jsonl`
  - `step_log.jsonl`
  - `probes.jsonl`
  - per-example `val_predictions.*`
  - per-example `test_predictions.*`
  - `summary.csv` or equivalent family-level table
- [ ] Compute the full held-out metric bundle on both val and test where applicable:
  - loss
  - Spearman / Pearson
  - RMSE in target space and `log10(nM)` where appropriate
  - `<=500 nM` accuracy, balanced accuracy, precision, recall, F1, AUROC, AUPRC
  - distributional calibration: PIT KS, 90% coverage, entropy-error Spearman
- [ ] Log probe distributions for distributional methods:
  - full bin probabilities
  - entropy
  - 5th / 95th percentile IC50
  - one row per epoch per probe
- [ ] Verify with targeted tests and at least one local dry run / smoke run
- [ ] Launch the full 12-run Modal sweep and register it under experiments/ with a frozen reproducibility bundle
- [ ] Harvest metrics, plots, tables, and the canonical experiment-log entry
---
## 2026-03-13 Clean Distributional BA Heads
- [x] Review current distributional BA scripts and identify minimal self-contained backbone/data-path changes
- [x] Update tasks/todo.md with fixed-contract benchmark plan and success criteria
- [ ] Create a self-contained experiment-local implementation under `experiments/.../code/` with frozen copies of the backbone, heads, losses, metrics, and launcher
- [ ] Implement fixed self-contained backbone for distributional BA heads (no AblationEncoder dependency)
- [ ] Implement fixed 12-condition config (mhcflurry/log_mse/twohot_d2/hlgauss_d2 x caps/bins)
- [ ] Add deterministic peptide-group train/val/test split and per-example val/test prediction dumps
- [ ] Route supervision through assay-family-specific broad-contract buckets with censor-aware losses
- [ ] Add/adjust tests for config, backbone, split logic, and prediction dump outputs
- [ ] Run local smoke for one regression and one D2-logit distributional condition
- [ ] Launch clean 12-condition Modal benchmark with reproducible experiment dir bundle
- [ ] Harvest metrics, plots, and experiment-log writeup

# Clean Distributional BA Heads (2026-03-13)

## Spec

- Goal: implement and launch a clean 12-condition distributional-vs-regression benchmark on the broad 7-allele numeric class-I binding contract.
- Fixed contract:
  - source: `data/merged_deduped.tsv`
  - alleles:
    - `HLA-A*02:01`
    - `HLA-A*24:02`
    - `HLA-A*03:01`
    - `HLA-A*11:01`
    - `HLA-A*01:01`
    - `HLA-B*07:02`
    - `HLA-B*44:02`
  - assay families:
    - `IC50`
    - direct `KD`
    - `KD (~IC50)`
    - `KD (~EC50)`
    - `EC50`
  - qualifiers: `all`
  - deterministic peptide-group split: train/val/test = `0.8/0.1/0.1`, seed `42`
  - batch size `256`
  - epochs `10`
  - GPU `H100!`
  - optimizer `AdamW(weight_decay=0.01)`
  - LR / schedule fixed across all conditions: `1e-4`, `warmup_cosine`
  - no synthetics
  - no ranking
- Fixed backbone:
  - self-contained 3-segment groove transformer under `scripts/distributional_ba/`
  - positional mode fixed to `mlp(concat(start,end,nterm_frac,cterm_frac))`
- Conditions (12):
  - regression:
    - `mhcflurry_50k`
    - `mhcflurry_200k`
    - `log_mse_50k`
    - `log_mse_200k`
  - distributional:
    - `twohot_d2_logit_50k_K64`
    - `twohot_d2_logit_50k_K128`
    - `twohot_d2_logit_200k_K64`
    - `twohot_d2_logit_200k_K128`
    - `hlgauss_d2_logit_50k_K64`
    - `hlgauss_d2_logit_50k_K128`
    - `hlgauss_d2_logit_200k_K64`
    - `hlgauss_d2_logit_200k_K128`
- Required outputs per run:
  - `step_log.jsonl`
  - `metrics.jsonl`
  - `probes.jsonl`
  - `val_predictions.csv`
  - `test_predictions.csv`
  - `summary.json`
- Required family outputs:
  - `options_vs_perf.md`
  - `options_vs_perf.json`
  - plots for val/test loss, held-out metrics, probe trajectories, calibration where applicable

## Execution

- [ ] Add a new self-contained backbone module under `experiments/2026-03-13_1445_codex_clean-distributional-ba-heads/code/` (do not mutate old v1/v2 backbone contract)
- [ ] Add a new clean experiment-local config with only the 12 requested conditions
- [ ] Add deterministic peptide-group train/val/test split manifests to the clean runner
- [ ] Save per-example validation and test predictions for all runs
- [ ] Compute held-out val/test metrics required by experiment guidelines
- [ ] Add or update targeted tests for the clean config / prediction dump path
- [ ] Create a reproducibility bundle in the experiment dir
- [ ] Launch the 12-run clean sweep on Modal (`H100!`) from the experiment-local scripts
- [ ] Harvest results, plots, and update `experiments/experiment_log.md`

## In Progress
- [ ] Create a new self-contained clean distributional BA experiment family under experiments/ with frozen code and reproduce bundle
- [ ] Replace old AblationEncoder dependency with a fixed self-contained backbone and fixed broad-contract config
- [ ] Add deterministic train/val/test split, held-out metrics, per-example val/test prediction dumps, and probe logging
- [ ] Verify locally, launch all Modal conditions on H100!, and then collect/write up results

## Clean Distributional BA Heads (2026-03-13)
- [in_progress] Create a fresh canonical experiment dir under experiments/ with a self-contained code bundle and reproduce launcher
- [ ] Freeze exact broad numeric class-I contract (7 alleles, numeric assays incl. inequalities, deterministic peptide-group train/val/test split)
- [ ] Implement a fixed self-contained three-segment transformer backbone in experiment code (no AblationEncoder dependency)
- [ ] Implement the 12-condition output-head sweep: mhcflurry/log_mse/twohot_d2/hlgauss_d2 x caps {50k,200k} x bins {64,128} for distributional
- [ ] Save per-step, per-epoch, per-probe, per-example val/test predictions and full held-out metrics
- [ ] Verify locally with a short smoke run and targeted tests
- [ ] Launch the Modal sweep on H100! with the experiment-local launcher
- [ ] Harvest metrics, make plots/tables, update experiments/experiment_log.md and experiment README

# Clean Distributional BA Heads (2026-03-13 execution)

- [ ] Replace experiment-local `distributional_ba/config.py` with the fixed 12-condition benchmark matrix (`mhcflurry`, `log_mse`, `twohot_d2_logit`, `hlgauss_d2_logit`; caps `50k/200k`; bins `64/128`)
- [ ] Add an experiment-local frozen backbone module so the benchmark no longer imports mutable repo benchmark encoders
- [ ] Update experiment-local trainer to fixed contract (`epochs=10`, `batch_size=256`, `lr=1e-4`, `warmup_cosine`, `H100!`) and deterministic peptide-group `train/val/test`
- [ ] Save per-example `val_predictions.csv` and `test_predictions.csv` plus split manifests and full held-out metrics
- [ ] Add a self-contained launch script in the experiment dir and smoke one condition locally
- [ ] Launch the 12-run Modal sweep and then harvest tables/plots into the experiment dir and canonical experiment log

## 2026-03-13 Clean Distributional Benchmark
- [ ] Replace mutable distributional benchmark config with fixed 12-condition self-contained setup under experiments/2026-03-13_1445_codex_clean-distributional-ba-heads/code/distributional_ba
- [ ] Add fixed local backbone, deterministic train/val/test split, per-example val/test prediction dumps, and warmup-cosine schedule
- [ ] Smoke-test one condition locally
- [ ] Launch 12-condition Modal sweep on H100! with reproducibility bundle and manifest
- [ ] Update experiment README and canonical experiment log with launch details

- [ ] Implement clean self-contained distributional BA benchmark in experiments/2026-03-13_1445_codex_clean-distributional-ba-heads (fixed backbone, fixed contract, 12 conditions)
- [ ] Add deterministic train/val/test outputs with per-example val/test prediction dumps and held-out metrics
- [ ] Smoke test one condition locally and launch the 12-condition H100! sweep
- [ ] Harvest results into experiment dir and experiments/experiment_log.md
# Experiment Log Summary + Modal Collection Audit (2026-03-14)

## Spec

- Goal: summarize the current canonical experiment log and identify any experiment families whose Modal outputs appear not to have been fully collected into their experiment directories.
- Sources of truth:
  - `experiments/experiment_log.md`
  - timestamped directories under `experiments/`
  - local harvested artifacts under each experiment directory
  - any run/artifact references recorded in READMEs or reproduction bundles
- Audit criteria:
  - whether the canonical log has an entry for the experiment family
  - whether the experiment directory contains local result artifacts rather than only remote Modal references
  - whether required closure artifacts appear present for completed eval runs
  - whether there is evidence that runs finished on Modal but were not pulled locally
- Deliverables:
  - concise summary of the experiment log
  - explicit list of experiment families that look fully collected
  - explicit list of experiment families that look incomplete or likely uncollected from Modal
  - note any uncertainty where the local filesystem does not prove collection state

## Execution

- [x] Inspect `experiments/experiment_log.md` and enumerate logged experiment families
- [x] Cross-check each logged family against its local experiment directory contents
- [x] Identify missing local artifacts or signs of uncollected Modal outputs
- [x] Summarize findings for the user with concrete file references

## Review

- The canonical log currently mixes three states:
  - older summary-only experiment families
  - completed newer families with locally harvested raw artifacts
  - launch-only or stub families that never received local result harvest
- High-confidence fully harvested raw Modal families:
  - `experiments/2026-03-13_1445_codex_clean-distributional-ba-heads`
  - `experiments/2026-03-13_1600_claude_v6-factorial-32`
- High-confidence not yet collected from Modal or still launch-only:
  - `experiments/2026-03-14_1047_codex_mhcflurry-logmse-warmstart-20ep`
  - `experiments/2026-03-13_1500_claude_content-conditioned-assay`
  - `experiments/2026-03-13_1131_claude_distributional-ba-heads-v2`
  - `experiments/2026-03-13_1305_codex_clean-distributional-ba-heads-round1`
  - `experiments/2026-03-13_1343_codex_clean-distributional-ba-heads-round2`
- Additional directories are historical stubs or failed launches with no meaningful artifacts to collect, for example:
  - `experiments/2026-03-13_0717_codex_distributional-ba-heads`
  - `experiments/2026-03-13_0719_claude_distributional-ba-heads`
  - `experiments/2026-03-13_1013_codex_distributional-ba-heads-v2`
  - `experiments/2026-03-13_1218_codex_mhcflurry-max-dim-sweep`
  - `experiments/2026-03-14_1800_claude_v6-winner-extended-training`

# Experiment-Local Launcher Cleanup (2026-03-16)

## Spec

- Goal: reduce drift in `scripts/` by moving clearly one-off experiment launchers and analyzers into their owning experiment directories.
- Keep shared infrastructure in `scripts/`:
  - experiment registry helpers
  - Modal collection/aggregation utilities used across multiple experiments
  - reusable training/evaluation backends
- Move only scripts that are tightly bound to one experiment contract:
  - fixed condition matrices for one experiment family
  - one-off posthoc analysis for one experiment family
  - no other callers outside the owning experiment dir and its README/reproduce bundle
- Preserve reproducibility by updating the owning experiment README and `reproduce/` metadata to point at the experiment-local copies.

## Execution

- [x] Audit current untracked top-level experiment scripts and classify shared vs experiment-local
- [x] Move the obvious one-off scripts into the corresponding experiment directories
- [x] Update experiment READMEs and reproducibility bundle metadata to reference the moved scripts
- [x] Verify the moved scripts still import and execute in place

## Review

- Moved one-off launchers out of `scripts/` into experiment-local canonical paths:
  - `experiments/2026-03-15_1011_codex_exp16-mainpath-baseline-rebuild/code/launch.py`
  - `experiments/2026-03-15_1226_codex_exp21-seed-epoch-confirmation/code/launch.py`
  - `experiments/2026-03-16_1010_codex_presto-mainpath-affinity-seqonly-replication/code/launch.py`
- Moved the one-off EXP-21 analyzer to:
  - `experiments/2026-03-15_1226_codex_exp21-seed-epoch-confirmation/analysis/aggregate_results.py`
- Updated each experiment README and `reproduce/launch.*` bundle so reruns use the experiment-local launcher instead of a drifting top-level wrapper.
- Kept shared registry and collection tooling in `scripts/`.
- Added an explicit launcher-placement rule to `experiments/EXPERIMENT_WORKFLOW.md`.

# Experiment Launcher Naming Cleanup (2026-03-16)

## Spec

- Goal: standardize experiment-local launcher naming on `code/launch.py`.
- Scope:
  - rename all existing `experiments/*/code/launch_modal.py` files to `code/launch.py`
  - update README, reproduce bundle metadata, and canonical log references
  - keep shared multi-experiment tooling in `scripts/`

## Execution

- [x] Audit all experiment-local `launch_modal.py` files
- [x] Rename them to `code/launch.py`
- [x] Update experiment docs and reproduce bundle references
- [x] Verify renamed launchers still parse and dry-run correctly

## Review

- Standardized all current experiment-local launchers on `code/launch.py`:
  - `2026-03-13_1445_codex_clean-distributional-ba-heads`
  - `2026-03-14_1047_codex_mhcflurry-logmse-warmstart-20ep`
  - `2026-03-15_1011_codex_exp16-mainpath-baseline-rebuild`
  - `2026-03-15_1226_codex_exp21-seed-epoch-confirmation`
  - `2026-03-16_1010_codex_presto-mainpath-affinity-seqonly-replication`
- Updated the matching README and `reproduce/launch.*` references so the experiment-local canonical path is `code/launch.py`.
- Verified with `py_compile`, `--dry-run` on the four dry-runnable launchers, and `--help` on the seq-only launcher.

# EXP-21 Winner Rerun + Cross-Agent Structure Doc (2026-03-16)

## Spec

- Goal 1: rerun the current stable baseline through the experiment-local `code/launch.py` pattern in a fresh top-level experiment directory.
- Winner contract to rerun:
  - source baseline: `experiments/2026-03-15_1226_codex_exp21-seed-epoch-confirmation`
  - model: `groove`
  - `cond_id=2`
  - no content conditioning
  - `50` epochs
  - batch size `256`
  - broad numeric `2`-allele contract
  - use one exact rerun seed matching the strongest prior run (`43`) unless local evidence requires a different replay target
- Goal 2: make the canonical experiment/data layout explicit for both Codex and Claude.
- Documentation targets:
  - `experiments/README.md`
  - `experiments/EXPERIMENT_WORKFLOW.md`
  - `experiments/AGENT_COORDINATION.md`
- The documentation update should explain:
  - what belongs in top-level `experiments/`
  - what belongs in each experiment dir
  - what remains in shared repo `data/`
  - what generated outputs belong under `results/`
  - when a launcher/analyzer stays in `scripts/` vs moves into `code/` or `analysis/`
  - what Claude should read and mirror

## Execution

- [x] Create a fresh experiment directory for the EXP-21 winner rerun with canonical `code/launch.py`
- [x] Launch the rerun on Modal and fetch local artifacts into `results/runs/`
- [x] Aggregate summaries/plots and update the new experiment README plus canonical log/model-to-beat docs if warranted
- [x] Document the canonical experiment/data structure in the experiments markdown for both agents
- [x] Summarize for the user what Claude should read and follow

## Review

- Created `experiments/2026-03-16_1333_codex_exp21-winner-rerun` as a single-run replay of the EXP-21 `groove c02`, `50`-epoch winner using the canonical `code/launch.py` layout.
- The rerun matched the original best-seed metrics exactly:
  - test Spearman `0.85413903`
  - test AUROC `0.94411862`
  - test AUPRC `0.91761374`
  - test RMSE log10 `0.81867343`
- Updated `experiments/README.md`, `experiments/EXPERIMENT_WORKFLOW.md`, and `experiments/AGENT_COORDINATION.md` to make the shared experiment/data layout explicit for both Codex and Claude.
- Updated `experiments/model_to_beat.md` to record the active baseline and note that the canonical-layout rerun validated the workflow without changing the promoted baseline.

# Presto Full-Output EXP-21-Contract Retry (2026-03-16)

## Spec

- Goal: rerun a careful "full Presto" comparison on the exact EXP-21 data contract, using Presto's richer multi-output affinity head configuration rather than the earlier collapsed `pooled_single_output` retry.
- Problems to fix first:
  - the earlier `presto-mainpath-affinity-seqonly` run used `pooled_single_output + assay_heads_only`, which is narrower than the stronger multi-output head families already present in canonical Presto
  - the focused binding runner currently conflates split seed and training seed, while EXP-21 fixed the peptide-group split at `42` and varied only the training seed
  - the earlier retry also used a different positional/core-window contract than the stronger historical Presto A03/A07 families
- Fixed comparison contract:
  - source: `data/merged_deduped.tsv`
  - alleles: `HLA-A*02:01`, `HLA-A*24:02`
  - measurement profile: `numeric_no_qualitative`
  - qualifier filter: `all`
  - split policy: `peptide_group_80_10_10_seed42`
  - training seed: `43`
  - epochs: `50`
  - batch size: `256`
  - optimizer: `AdamW`
  - lr: `1e-3`
  - weight decay: `0.01`
  - synthetic negatives: off
  - ranking losses: off
  - requested Modal GPU: `H100!`
- Conditions to compare:
  - `PF03_log10_100k_full`
    - `shared_base_segment_residual`
    - `split_kd_proxy`
    - `affinity_loss_mode=full`
    - `affinity_target_encoding=log10`
    - `max_nM=100k`
  - `PF07_mhcflurry_100k_full`
    - `shared_base_factorized_context_plus_segment_residual`
    - `split_kd_proxy`
    - `affinity_loss_mode=full`
    - `affinity_target_encoding=mhcflurry`
    - `max_nM=100k`
- Shared Presto architecture settings:
  - inputs remain sequence-only: `nflank`, `peptide`, `cflank`, `mhc_a`, `mhc_b`
  - `d_model=32`, `n_layers=2`, `n_heads=4`
  - `peptide_pos_mode=concat_start_end_frac`
  - `groove_pos_mode=concat_start_end_frac`
  - `binding_core_lengths=8,9,10,11`
  - `binding_core_refinement=shared`
  - `binding_kinetic_input_mode=affinity_vec`
  - `binding_direct_segment_mode=off`
  - no warm start on the first retry
- Required outcome:
  - focused runner supports separate `split_seed` and `train_seed`
  - a new experiment family with fresh Modal runs and locally gathered artifacts
  - a clean answer to whether careful full-Presto multi-output heads can approach the EXP-21 broad-numeric baseline on the same dataset contract

## Execution

- [x] Add a detailed Codex plan file for the retry experiment
- [x] Patch `scripts/focused_binding_probe.py` to separate split seed from training seed without breaking existing callers
- [x] Create a new experiment-local launcher under a fresh experiment directory
- [x] Launch the selected full-Presto conditions on Modal and harvest all raw outputs locally
- [x] Aggregate summaries, compare against EXP-21, and document the outcome in the experiment README plus `experiments/experiment_log.md`

## Review

- Created `experiments/2026-03-16_1415_codex_presto-full-output-exp21-retry` to retry full-output Presto on the exact EXP-21 contract with sequence-only inputs and full assay-family supervision.
- Fixed a real contract bug first: `scripts/focused_binding_probe.py` now separates `split_seed` from `train_seed`, so this retry uses the exact EXP-21 peptide-group split (`42`) while keeping training seed `43`.
- Both fresh Modal runs completed and were harvested locally under `results/runs/`.
- Best result was `PF07_mhcflurry_100k_full`:
  - test Spearman `0.84410185`
  - test AUROC `0.93680900`
  - test AUPRC `0.89547038`
  - test RMSE log10 `0.86136419`
- `PF03_log10_100k_full` was clearly weaker:
  - test Spearman `0.82043570`
  - test AUROC `0.92695010`
  - test AUPRC `0.88114345`
  - test RMSE log10 `0.92678767`
- Compared with the EXP-21 winner `dist-ba-v6-confirm-groove_c02-c02-cc0-e050-s43`, the best full-Presto retry still trails on the primary regression/ranking metrics:
  - Spearman `-0.0100`
  - AUROC `-0.0073`
  - AUPRC `-0.0221`
  - RMSE log10 `+0.0427`
- Important interpretation:
  - full-output Presto is now working on this benchmark
  - the earlier seq-only collapse was mostly a poor output/head contract
  - `PF07` is the only branch worth extending, but EXP-21 `groove c02` remains the current baseline to beat
- Also corrected the experiment-local fetch contract so the manifest now matches the files the focused binding runner actually emits (`summary.json`, probe-over-epochs JSON/CSV, val/test prediction CSVs).

# PF07 Main-Path Optimization Extension (2026-03-16)

## Spec

- Goal: extend the best current full-Presto condition `PF07_mhcflurry_100k_full` on the same exact main Presto codepath and EXP-21 data contract.
- Verification question first:
  - confirm this is already main-path Presto, not a separate benchmark model
  - expected path: `scripts/train_modal.py::focused_binding_run` -> `presto.scripts.focused_binding_probe` -> `Presto.forward_affinity_only()` -> `Presto.forward()`
- Fixed contracts to keep unchanged:
  - source: `data/merged_deduped.tsv`
  - alleles: `HLA-A*02:01`, `HLA-A*24:02`
  - measurement profile: `numeric_no_qualitative`
  - qualifier filter: `all`
  - split seed: `42`
  - train seed: `43`
  - epochs: `50`
  - batch size: `256`
  - inputs only: `nflank`, `peptide`, `cflank`, `mhc_a`, `mhc_b`
  - affinity contract: `full`, `mhcflurry`, `max_nM=100k`, `shared_base_factorized_context_plus_segment_residual`, `split_kd_proxy`
  - architecture: `d_model=32`, `n_layers=2`, `n_heads=4`, `concat_start_end_frac`, shared binding-core refinement
- Extension axis:
  - vary only optimizer schedule / LR around historically strong `A07` settings
  - include the current `1e-3 + constant` PF07 as a positive control
- Candidate conditions:
  - `1e-3 + constant` (current PF07 positive control)
  - `2.8e-4 + warmup_cosine`
  - `2.8e-4 + onecycle`
  - `1e-4 + warmup_cosine`
  - `1e-4 + constant`
- Required outcome:
  - a fresh experiment family on the exact same codepath
  - direct answer whether schedule/LR alone can close the remaining PF07 -> EXP-21 gap

## Execution

- [x] Add a detailed Codex plan file for the PF07 optimization extension
- [x] Create a fresh experiment-local launcher for the PF07 schedule/LR sweep
- [x] Launch the PF07 extension runs on Modal from the same main Presto codepath
- [ ] Collect the raw artifacts locally and aggregate held-out metrics
- [ ] Update the experiment README and canonical log with the result
# PF07 All-Head Probe Re-Evaluation + SLLQHLIGL Diagnosis (2026-03-16)

## Spec

- Goal: extend the PF07 probe artifacts so every affinity-family output head is captured for every tracked probe peptide / allele pair, then use that richer dump to explain suspicious cases such as `SLLQHLIGL / HLA-A*24:02` under the IC50 head.
- Fixed scope:
  - do not change the trained PF07 contract
  - do not relaunch a new training sweep just to inspect probe outputs
  - reuse the completed PF07 optimizer-sweep checkpoints under `experiments/2026-03-16_1441_codex_pf07-mainpath-optimization-extension`
- Required diagnostics:
  - extend probe export to include all affinity heads:
    - `KD_nM`
    - `IC50_nM`
    - `EC50_nM`
    - `KD_proxy_ic50_nM`
    - `KD_proxy_ec50_nM`
    - existing direct `binding_affinity_probe_kd`
  - regenerate probe artifacts for the completed PF07 runs from saved checkpoints
  - inspect the real data support for `SLLQHLIGL / HLA-A*24:02`, including measurement family and assay-method / condition metadata
  - determine whether head disagreement suggests a reasonable light regularization opportunity across related outputs, without overriding real assay-family differences
- Required outcome:
  - local per-run all-head probe dump artifacts
  - a concise explanation of what the heads are doing on the tracked probe panel
  - an evidence-based recommendation on whether cross-head regularization is worth testing next

## Execution

- [x] Add all affinity-family heads to the saved probe export path
- [x] Decide on rerun strategy after checking whether completed PF07 checkpoints were actually available
- [x] Launch a fresh PF07 rerun under the corrected sequence-only affinity path
- [x] Inspect support rows and assay-method metadata for `SLLQHLIGL / HLA-A*24:02`
- [ ] Summarize head behavior on the probe panel and recommend whether to test output regularization

## Review Notes (in progress, 2026-03-16)

- Fixed a real contract bug before rerunning:
  - `focused_binding_probe.py` had still been passing `binding_context` into `Presto.forward_affinity_only()`
  - `Presto.forward_affinity_only()` now ignores `binding_context`, so the affinity-only path is actually sequence-only in execution
- Extended probe export so the saved probe artifact now includes:
  - `KD_nM`
  - `IC50_nM`
  - `EC50_nM`
  - `KD_proxy_ic50_nM`
  - `KD_proxy_ec50_nM`
  - direct `binding_affinity_probe_kd`
- Added regression coverage:
  - `tests/test_presto.py` now checks that `forward_affinity_only()` is invariant to `binding_context`
  - `tests/test_focused_probe.py` now checks that probe rows export all affinity heads
- Verified:
  - `pytest tests/test_presto.py -q`
  - `pytest tests/test_focused_probe.py -q`
  - `python -m py_compile models/presto.py scripts/focused_binding_probe.py tests/test_presto.py tests/test_focused_probe.py`
- Launched fresh reruns in:
  - `experiments/2026-03-16_1549_codex_pf07-sequence-only-all-head-probe-rerun`
- Immediate data diagnosis:
  - `SLLQHLIGL` has no numeric affinity supervision in `data/merged_deduped.tsv` for either `HLA-A*02:01` or `HLA-A*24:02`
  - the old `SLLQHLIGL / HLA-A*24:02` `IC50 ~= 1389 nM` probe value was therefore not attached to any explicit purified/cellular/radio/fluorescence binding row
  - the old PF07 run was also querying the probe panel without assay context against a model that had still been trained with assay-context tensors, so that value should not be over-interpreted

# Future Experiment: Affinity Output Consistency Regularization (2026-03-16)

## Spec

- Goal: test whether weak output-side consistency regularization improves stability across related affinity outputs without violating the no-assay-selector-input rule and without swamping real assay-family supervision.
- Non-negotiable modeling rule:
  - no assay type / assay method / assay prep / assay readout tensors may enter as predictive inputs
  - any assay-structure refinement must remain output-side only, fed by shared sequence-derived latents
- Proposed consistency families:
  - IC50 context family:
    - if or when IC50 is expanded into output-side assay-context variants, `IC50` from cellular / purified / lysate and radioactivity / fluorescence contexts should stay similar
    - regularize each context-specific IC50 output toward a shared IC50 family anchor, or use a low-weight variance penalty around the family mean
  - proxy / non-proxy KD family:
    - lightly tie `KD_nM`, `KD_proxy_ic50_nM`, and `KD_proxy_ec50_nM`
    - also consider a weaker tie between `IC50_nM <-> KD_proxy_ic50_nM` and `EC50_nM <-> KD_proxy_ec50_nM`
- Weighting rule:
  - all agreement losses must be much smaller than the supervised assay losses
  - start with very small weights in log10 space and tune upward only if they improve supported-head stability without collapsing genuine family differences
- Preferred formulation:
  - use a shared family anchor plus small residuals, not a full all-to-all pairwise penalty
  - prefer Huber / smooth-L1 style agreement in `log10(nM)` space
  - keep the regularizer off by default and expose it explicitly as an experiment knob
- Gating:
  - do not launch until the corrected PF07 sequence-only all-head rerun is closed and the head disagreement pattern is measured on supported probe peptides and held-out rows

## Execution

- [ ] Finalize the corrected PF07 all-head rerun and quantify supported head disagreement
- [ ] Design output-side IC50 context variants or shared-anchor wiring without adding assay-selector inputs
- [ ] Add weak consistency losses for:
  - [ ] IC50 context variants
  - [ ] direct KD vs proxy-KD heads
  - [ ] optional weaker IC50<->KD_proxy_ic50 and EC50<->KD_proxy_ec50 ties
- [ ] Run a small sweep over agreement-loss weights relative to the supervised loss
- [ ] Accept only if held-out metrics improve and supported assay-family behavior stays biologically plausible
# Honest EXP-21 Repeat (2026-03-16)

## Spec

- Goal: rerun the old EXP-21 benchmark family under an honest sequence-only contract to test whether the apparent groove advantage survives once assay-selector inputs are removed.
- Fixed contract:
  - source: `data/merged_deduped.tsv`
  - alleles: `HLA-A*02:01`, `HLA-A*24:02`
  - measurement profile: `numeric_no_qualitative`
  - assay families: `IC50`, direct `KD`, `KD (~IC50)`, `KD (~EC50)`, `EC50`
  - qualifier filter: `all`
  - split: `peptide_group_80_10_10_seed42`
  - batch size: `256`
  - optimizer: `AdamW`
  - lr: `1e-3`
  - weight decay: `0.01`
  - epochs: `50`
  - requested Modal GPU: `H100!`
- Required model/input contract:
  - use the EXP-21 distributional/groove benchmark path
  - disable assay-selector inputs completely
  - preserve the benchmark head family otherwise so the comparison isolates the assay-input leak
- Conditions to compare:
  - `groove c02`, seed `43`
  - `groove c01`, seed `43`
  - `historical c02`, seed `43`
- Required outcome:
  - new experiment directory with reproducibility bundle, raw fetched artifacts, and summary tables
  - explicit comparison to the old cheating EXP-21 result and the current honest PF07 Presto result
  - clear statement of whether the old groove winner survives under the honest input contract

## Execution

- [x] Add an explicit no-assay-input mode to the distributional BA path
- [x] Add targeted tests proving that the no-assay-input mode zeroes assay embeddings end-to-end
- [x] Write the detailed experiment plan under `experiments/agents/codex/plans/`
- [x] Create the experiment-local launcher for the honest-repeat sweep
- [x] Run local verification and dry-run the launcher
- [x] Launch the comparison runs on `H100!`
- [x] Collect artifacts, update the experiment README, and update `experiments/experiment_log.md`
- [x] Summarize whether the honest groove/historical runs still beat the current honest PF07 baseline

## Review Notes (2026-03-16)

- Added `assay_input_mode` to the legacy distributional BA benchmark path with a new `none` mode that forces the assay embedding to zero end-to-end.
- Added distributional BA tests proving:
  - `assay_input_mode="none"` yields an all-zero assay embedding
  - `content_conditioned=True` is rejected when assay inputs are disabled
- Verification before launch:
  - `python -m pytest tests/test_distributional_ba.py -q`
  - `python -m py_compile scripts/distributional_ba/config.py scripts/distributional_ba/train.py tests/test_distributional_ba.py`
  - launcher dry-run
  - local real dry-run:
    - `python -m presto.scripts.distributional_ba.train ... --assay-input-mode none --dry-run`
- Closed experiment:
  - `experiments/2026-03-16_2142_codex_exp21-honest-no-assay-repeat`
- Final ranking:
  - `groove c02`: test Spearman `0.7995139`
  - `groove c01`: test Spearman `0.7936514`
  - `historical c02`: test Spearman `0.7932025`
- Main conclusion:
  - the old EXP-21 `groove c02` result was materially benefiting from assay-selector inputs
  - the honest repeat drops by `0.0546` test Spearman relative to the old `0.8541` result
  - the honest legacy groove benchmark is also worse than the current honest PF07 untied control at `0.8196`
- Documentation follow-through:
  - updated the new experiment README and canonical log entry
  - marked the old EXP-21 benchmark as assay-conditioned historical context rather than the active honest baseline
  - updated `experiments/model_to_beat.md` so the active strict seq-only baseline is PF07 instead of EXP-21 `groove c02`

# Epoch Plot Readability Follow-Up (2026-03-17)

## Spec

- Goal: make the PF07 epoch-curve plots easier to compare by removing per-epoch point markers from the line charts.
- Scope:
  - experiment-level aggregated epoch plots for the active PF07 DAG rerun
  - per-run validation/probe epoch plots emitted by `focused_binding_probe.py`
- Constraints:
  - do not change the metric values or the artifact filenames
  - regenerate the current experiment plots in place after the style change

## Execution

- [x] Remove per-epoch markers from the shared epoch-plotting helpers
- [x] Remove per-epoch markers from the active experiment-local aggregate plotter
- [x] Regenerate the current PF07 DAG rerun PNGs
- [x] Verify the updated image artifacts exist

## Review

- Updated both the shared per-run plot writer and the experiment-local aggregate plotter to render clean line charts without dots at every epoch.
- Regenerated the current experiment PNGs in `experiments/2026-03-17_1205_codex_pf07-dag-epoch-curve-rerun/results/` and each run directory under `results/runs/`.

# PF07 MHC Pretrain Impact Sweep (2026-03-17)

## Spec

- Goal: measure whether short MHC class/species pretraining improves the current honest PF07 affinity models, using fresh `d32` checkpoints that actually match the downstream architecture.
- Core constraint:
  - do not reuse the older `d128` warm-start checkpoint for this study
  - compare `0`, `1`, and `2` epochs of MHC-only pretraining at the same downstream model width/depth
- Fixed downstream contract:
  - main `Presto` path
  - sequence-only inputs: `nflank`, `peptide`, `cflank`, `mhc_a`, `mhc_b`
  - dataset: `data/merged_deduped.tsv`
  - alleles: `HLA-A*02:01`, `HLA-A*24:02`
  - `measurement_profile=numeric_no_qualitative`
  - `qualifier_filter=all`
  - split policy: peptide-group `80/10/10`
  - split seed `42`
  - train seed `43`
  - `d_model=32`, `n_layers=2`, `n_heads=4`
  - `mhcflurry`
  - `split_kd_proxy`
  - `50` epochs
  - batch size `256`
  - `AdamW`, `lr=1e-3`, `weight_decay=0.01`
  - requested GPU `H100!`
- Downstream variants to include:
  - `pf07_control_constant`
  - `pf07_dag_method_leaf_constant`
  - `pf07_dag_prep_readout_leaf_constant`
- Pretraining variants:
  - `pretrain_0ep`: no warm start
  - `pretrain_1ep`: fresh `d32` MHC pretrain for 1 epoch
  - `pretrain_2ep`: fresh `d32` MHC pretrain for 2 epochs
- Total intended downstream grid:
  - `3` model variants x `3` pretrain durations = `9` runs
- Experiment structure:
  - one experiment family directory under `experiments/`
  - `results/pretrains/` stores fetched MHC-pretrain artifacts
  - `results/runs/` stores fetched downstream PF07 runs
  - launcher supports staged execution so pretrains can finish before dependent finetunes launch
- Required outcome:
  - explicit comparison of pretraining effect by downstream architecture
  - clear statement of whether `1` or `2` epochs help, hurt, or are neutral
  - local artifacts sufficient to inspect both the pretrain summaries and the downstream eval metrics

## Execution

- [x] Write the detailed Codex plan for the staged pretrain-impact sweep
- [x] Create a staged experiment-local launcher that can launch fresh `d32` MHC pretrains and then the dependent PF07 runs
- [x] Record pretrain and downstream manifests separately inside the experiment directory
- [x] Dry-run the launcher and verify the generated commands/manifests
- [x] Launch the `1`-epoch and `2`-epoch MHC pretrains on `H100!`
- [x] Fetch the pretrain artifacts locally and capture checkpoint paths
- [x] Launch the `9` downstream PF07 runs using `0/1/2`-epoch pretrain settings
- [x] Fetch downstream artifacts, aggregate summaries, and close the experiment README/log

## Review

- Created the staged experiment family under `experiments/2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep`.
- Added `code/launch.py` with `pretrain` / `finetune` / `all` phases so fresh `d32` MHC pretrains can be generated before the dependent PF07 runs launch.
- Chosen downstream grid:
  - `pf07_control_constant`
  - `pf07_dag_method_leaf_constant`
  - `pf07_dag_prep_readout_leaf_constant`
  - each crossed with `pretrain_0ep`, `pretrain_1ep`, `pretrain_2ep`
- Ran launcher dry-run successfully, then launched `all --wait-for-pretrains`.
- Both fresh `d32` pretrains completed and were fetched locally:
  - `results/pretrains/mhc-pretrain-d32-20260317a-e01/`
  - `results/pretrains/mhc-pretrain-d32-20260317a-e02/`
- Their remote checkpoints are:
  - `/checkpoints/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt`
  - `/checkpoints/mhc-pretrain-d32-20260317a-e02/mhc_pretrain.pt`
- All `9` downstream PF07 runs completed and were fetched under `results/runs/`.
- Best within-sweep result was `pf07_dag_prep_readout_leaf_constant` with `1` epoch of pretraining at test Spearman `0.8377`.
- That did not beat the current honest baseline (`0.8382`), so there is no `model_to_beat` change.
- Pretraining itself worked on the MHC-only task, but transfer was mostly negative:
  - mean test Spearman by pretrain duration was `0ep=0.8296`, `1ep=0.8202`, `2ep=0.8241`
  - the flat PF07 control and `dag_method_leaf` both got worse with pretraining
  - only `dag_prep_readout_leaf` saw a tiny Spearman bump at `1` epoch, with worse RMSE

# PF07 All-Class-I 1ep-Pretrain Epoch Sweep (2026-03-17)

## Spec

- Goal: take the current honest PF07 winner structure, keep the `1`-epoch `d32` MHC class/species pretrain warm start fixed, widen training/eval to all available MHC-I numeric pMHC binding data, and measure how performance evolves across a small epoch-budget sweep up to `50` epochs.
- Launch intent for the rebuilt-canonical rerun:
  - use the rebuilt canonical `data/merged_deduped.tsv`
  - use the `mhcseqs`-first exact sequence resolver path on Modal, not index-only fallback
  - rerun the recent honest PF07 comparison family, not just a single condition
- Fixed model contract:
  - main `Presto` path
  - sequence-only inputs: `nflank`, `peptide`, `cflank`, `mhc_a`, `mhc_b`
  - assay-selector inputs forbidden
  - `affinity_loss_mode=full`
  - `affinity_target_encoding=mhcflurry`
  - `kd_grouping_mode=split_kd_proxy`
  - `d_model=32`, `n_layers=2`, `n_heads=4`
  - `AdamW`, `lr=1e-3`, `weight_decay=0.01`, constant schedule
  - no synthetic negatives
  - fixed warm start: `/checkpoints/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt`
- Fixed data contract:
  - source: `data/merged_deduped.tsv`
  - train on all class-I alleles: `train_all_alleles=true`, `train_mhc_class_filter=I`
  - keep the same sentry probe panel:
    - probe alleles: `HLA-A*02:01`, `HLA-A*24:02`
    - probe peptides: `SLLQHLIGL`, `FLRYLLFGI`, `NFLIKFLLI`, `IMLEGETKL`
  - measurement profile: `numeric_no_qualitative`
  - qualifier filter: `all`
  - peptide-group `80/10/10` split seed `42`
  - train seed `43`
- Variation grid:
  - residual / architecture variants:
    - `pf07_control_constant`
    - `pf07_dag_method_leaf_constant`
    - `pf07_dag_prep_readout_leaf_constant`
  - epoch budgets:
    - `10`
    - `25`
    - `50`
  - fixed warm start:
    - `/checkpoints/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt`
  - no optimizer changes beyond the larger all-class-I data contract
- Required artifacts:
  - final validation/test metrics and prediction dumps
  - per-epoch validation curves
  - per-epoch probe affinity traces for all output heads
  - local aggregate plots/tables sufficient to recreate the experiment writeup without refetching Modal artifacts
- Required outcome:
  - identify whether the same model benefits from the larger all-class-I training set
  - show whether later epochs still help on this broader contract
  - preserve direct comparison across `10/25/50` with identical model/pretrain settings
  - preserve direct comparison across the three leading honest PF07 residual variants on the rebuilt dataset

## Execution

- [x] Write the detailed Codex plan for the all-class-I PF07 epoch sweep
- [x] Confirm the all-class-I class filter / train-all-alleles contract locally
- [x] Confirm the Modal path will use the rebuilt canonical dataset and `mhcseqs`-first sequence resolution
- [x] Create the new experiment directory and experiment-local launcher / analyzer
- [x] Dry-run the launcher and verify the manifests / commands
- [x] Refresh the Modal `presto-data` volume with the rebuilt canonical merged TSV
- [x] Launch the epoch-budget sweep on `H100!`
- [ ] Fetch the run artifacts locally
- [ ] Aggregate summaries and epoch/probe plots
- [ ] Close the experiment README / canonical log with the results
# Dataset Unification Refresh: mhcgnomes + mhcseqs + Bagged Restrictions (2026-03-17)

## Spec

- Goal: modernize dataset unification so Presto stops silently flattening structured MHC restrictions and prefers `mhcseqs` for sequence inventory.
- Main contract changes:
  - keep exact single-allele rows working as they do today
  - preserve serotype / haplotype / pair restrictions as explicit allele bags instead of coercing them into one guessed allele
  - prefer `mhcseqs` for exact allele -> sequence lookup, with the legacy local MHC index as a fallback path rather than the primary source of truth
- Required merge-schema additions:
  - add explicit merged-TSV fields for the normalized bag and its provenance
  - provenance must distinguish at least:
    - `exact`
    - `serotype_expanded`
    - `haplotype_expanded`
    - `pair_expanded`
    - `unresolved`
  - do not overwrite `mhc_allele` with a guessed exact allele for ambiguous cases
- Required loader changes:
  - preserve the bag columns when reading `merged_deduped.tsv`
  - keep exact rows scalar-compatible
  - carry bag labels forward on modalities that can use them now or soon (`elution`, `tcell`, and future MIL-ready affinity paths)
  - do not silently convert ambiguous bag rows into fake exact rows
- Required sequence-resolution changes:
  - add a thin `mhcseqs` adapter boundary
  - resolve exact candidate alleles through `mhcseqs` first
  - use `data/mhc_index.py` only as fallback / compatibility when needed
  - report provider-specific resolution counts
- Constraints:
  - no behavior regression for exact scalar rows
  - no silent loss of ambiguity provenance
  - no fake MIL by duplicating bag rows into multiple exact rows
  - keep the initial patch focused on unification + loader/resolution plumbing, not full downstream MIL training

## Execution

- [x] Add a reusable MHC restriction expansion helper backed by `mhcgnomes`
- [x] Widen `UnifiedRecord` and merged TSV serialization with allele-bag + provenance fields
- [x] Populate the new fields in the cross-source parsers without breaking exact rows
- [x] Teach merged-TSV loaders to parse the new fields and preserve bag labels
- [x] Add an `mhcseqs`-first exact sequence resolver with legacy-index fallback
- [x] Update sequence-collection code to include candidate alleles from bagged rows
- [x] Add targeted tests for exact / serotype / haplotype behavior and resolver fallback
- [x] Run focused verification and summarize what still remains before a full dataset rebuild

## Review Notes (2026-03-17)

- Added `expand_mhc_restriction()` in `data/allele_resolver.py`.
  - exact alleles stay singleton bags with provenance `exact`
  - serotypes / haplotypes / pairs now preserve their coarse normalized token and expose exact candidate alleles separately
- Widened `UnifiedRecord` and merged TSV output with:
  - `mhc_allele_set`
  - `mhc_allele_provenance`
  - `mhc_allele_bag_size`
- Cross-source parsers now populate the new fields directly instead of flattening everything to a guessed scalar allele.
- `write_assay_csvs()` and merged TSV output now carry the same bag/provenance fields, so local artifacts retain the ambiguity contract.
- Added `data/mhc_sequence_resolver.py` as the new sequence-resolution boundary.
  - exact allele sequence lookup is now `mhcseqs`-first
  - the legacy `mhc_index` path remains as compatibility fallback
  - resolver stats now report `resolved_mhcseqs` vs `resolved_index`
- `scripts/train_iedb.py` now:
  - preserves bagged restrictions when reading `merged_deduped.tsv`
  - carries bag labels on `BindingRecord`, `KineticsRecord`, `StabilityRecord`, and `TCellRecord`
  - uses bag candidates when collecting exact alleles for sequence lookup
- Verification:
  - `python -m py_compile data/allele_resolver.py data/cross_source_dedup.py data/loaders.py data/mhc_sequence_resolver.py scripts/train_iedb.py`
  - `pytest tests/test_allele_resolver.py -q`
  - `pytest tests/test_cross_source_dedup.py -q`
  - `pytest tests/test_train_iedb.py -q`
  - `pytest tests/test_mhc_sequence_resolver.py -q`
- Important remaining gap:
  - this patch preserves bagged serotype/haplotype restrictions end-to-end in unification and loader plumbing, but it does not yet add full downstream MIL training/evaluation for affinity or T-cell bags
  - the next concrete step is a dataset rebuild + audit comparing old vs new retained rows and bag-size distributions, then a dedicated MIL-ready training path for ambiguous restrictions
# Canonical Merged Dataset Rebuild (2026-03-17)

## Spec

- Goal: rebuild the canonical `data/merged_deduped.tsv` using the new MHC restriction expansion + `mhcseqs`-first unification path, then treat that rebuilt file as the default future training input.
- Required outcome:
  - regenerate `data/merged_deduped.tsv` end-to-end through `data.cross_source_dedup.deduplicate_all`
  - preserve the new fields:
    - `mhc_allele_set`
    - `mhc_allele_provenance`
    - `mhc_allele_bag_size`
  - verify the rebuilt file still loads through `scripts/train_iedb.py`
  - produce a compact audit summary for overall rows plus species x MHC-resolution counts
- Constraints:
  - do not break existing exact-allele training behavior
  - use the canonical in-repo merged TSV path, not a sidecar experimental file
  - keep the rebuild reproducible from local source data already in `data/`

## Execution

- [x] Rebuild `data/merged_deduped.tsv` with the current unification code
- [x] Run a compact audit on the rebuilt file, including MHC-I affinity subset counts
- [x] Verify merged-TSV loading against the rebuilt file
- [x] Record results and confirm this file is the default for future training runs

## Review

- Rebuilt the canonical merged dataset through `data.cross_source_dedup.deduplicate_all` and promoted it into place at `data/merged_deduped.tsv`.
- Preserved the old canonical files as dated backups:
  - `data/merged_deduped.pre_20260317_bagrefresh.tsv`
  - `data/merged_deduped_funnel.pre_20260317_bagrefresh.tsv`
  - `data/merged_deduped_funnel.pre_20260317_bagrefresh.png`
- New canonical size:
  - `3,423,737` data rows (`3,423,738` including header)
  - old canonical size: `3,317,673` data rows
  - net increase: `106,064` rows
- Rebuild funnel summary:
  - input records: `12,459,631`
  - output after dedup: `5,765,062`
  - output after elution cell-HLA filter / final TSV: `3,423,737`
- Full rebuilt species x MHC-resolution counts:
  - `human`: exact `2,054,227`, serotype-expanded `59,758`, pair-expanded `240,233`, unresolved `543,847`
  - `mouse`: exact `232,356`, serotype-expanded `8,769`, haplotype-expanded `46,035`, pair-expanded `39,052`, unresolved `12,139`
  - `other`: exact `27,564`, serotype-expanded `101`, haplotype-expanded `1,401`, pair-expanded `27`, unresolved `39`
  - `unknown`: exact `156,543`, serotype-expanded `43`, haplotype-expanded `5`, pair-expanded `34`, unresolved `1,564`
- Compact MHC-I affinity audit on the rebuilt canonical data:
  - total rows: `214,754`
  - label mix: qualitative `60,084`, quantitative inequality `154,670`
  - source mix: `IEDB` only
  - resolution mix:
    - `human`: exact `169,314`, serotype-expanded `3,785`, unresolved `27`
    - `mouse`: exact `12,267`, haplotype-expanded `20`, unresolved `84`
    - `other`: exact `23,498`, serotype-expanded `40`, haplotype-expanded `41`
    - `unknown`: exact `5,678`
- Verification:
  - rebuilt TSV contains `mhc_allele_set`, `mhc_allele_provenance`, and `mhc_allele_bag_size`
  - `scripts.train_iedb.load_records_from_merged_tsv(...)` successfully loaded sampled records from the rebuilt TSV before promotion
  - the canonical path now points at the rebuilt artifact and should be treated as the default training input for future runs
# Hitlist Training Data Migration Assessment (2026-04-23)

## Spec

- Goal: determine whether `hitlist` can replace or augment Presto's current canonical training data source, identify any missing contract pieces, open actionable `hitlist` issues for those gaps, and, only if the contract is sufficient, wire Presto to train from `hitlist` data.
- Motivation:
  - the user has been curating substantial data in `hitlist` and wants to know whether that curation can become the primary training source
  - Presto currently trains against a canonical merged TSV with specific fields, supervision families, and MHC-resolution expectations
  - switching data sources without an explicit contract audit would risk silent regressions in sequence resolution, label semantics, or supported assay families
- Required investigation:
  - document Presto's effective training-data contract from loader code and docs, not just high-level README language
  - inspect `hitlist`'s current schema, exports, and curation focus to see which parts of that contract are already covered
  - identify any missing information needed for canonical Presto training, especially:
    - peptide/context/MHC sequence inputs
    - assay-family and label semantics
    - quantitative vs qualitative target handling
    - restriction ambiguity / bag semantics
    - train/validation/test split or grouping affordances
    - provenance fields needed for audits and deduplication
  - if gaps exist, propose them as concrete GitHub issues on `hitlist`
  - if the contract is sufficient or can be made sufficient with a contained adapter, implement the minimal Presto changes needed to start consuming `hitlist` data
- Constraints:
  - do not silently weaken the current sequence-only model-input contract
  - do not discard MHC quality or provenance requirements just to make a migration easy
  - prefer a minimal adapter layer over invasive trainer rewrites if `hitlist` is structurally close
  - if `hitlist` is not yet sufficient, stop after the audit + issue proposals rather than forcing a partial migration
- Success criterion:
  - explicit answer on whether Presto can switch today, and why
  - concrete missing-field / missing-contract list if it cannot
  - actionable `hitlist` issues opened or drafted for the missing pieces
  - if feasible, verified Presto support for `hitlist` as a training-data source

## Execution

- [x] Audit Presto's canonical training-data contract and entrypoints
- [x] Audit `hitlist` schema, exports, and curation scope relevant to Presto
- [x] Compare contracts and decide switch readiness
- [x] Open or draft actionable `hitlist` issues for any missing pieces
- [ ] If feasible, implement Presto support for `hitlist`-sourced training data
- [x] Verify the resulting path and document the outcome here

## Review Notes (2026-04-23)

- Decision:
  - `hitlist` is not yet a drop-in replacement for canonical Presto training.
  - It is already strong enough to serve as a curated source for MS/elution-focused pMHC work, but not for Presto's current full unified training contract.
- Presto-side contract confirmed from `docs/training_spec.md`, `docs/assay_modeling_contract.md`, `scripts/train_iedb.py`, and `data/merged_deduped.tsv` header:
  - canonical training expects one merged typed table spanning at least binding affinity / kinetics / stability, elution/MS, T-cell response, and optional TCR evidence
  - canonical rows preserve `value`, `value_type`, and `qualifier` for censor-aware numeric supervision
  - canonical rows also preserve expanded MHC bag fields:
    - `mhc_allele_set`
    - `mhc_allele_provenance`
    - `mhc_allele_bag_size`
  - strict MHC sequence resolution is a default invariant
- `hitlist`-side audit confirmed from local repo code plus the built `~/.hitlist/*.parquet` schemas:
  - strong coverage for MS/elution observations and a separate binding index
  - useful sample-level MHC curation on the observations export via:
    - `sample_mhc`
    - `sample_match_type`
    - `matched_sample_count`
  - flanking context exists, but only in the separate `peptide_mappings.parquet` sidecar
  - missing blocker for Presto:
    - `binding.parquet` does not currently preserve quantitative measurement fields or qualifiers
    - there is no first-class exact-allele bag/provenance export for coarse binding restrictions
    - there is no unified pMHC training export combining evidence rows, MHC bags, and optional flanking context
    - `hitlist` does not currently cover Presto's T-cell or TCR training families
- Concrete evidence from the current `binding.parquet` snapshot:
  - schema lacks any numeric `value` / `value_type` / `qualifier`-style fields
  - allele-resolution counts are:
    - `four_digit=871,388`
    - `two_digit=15,986`
    - `serological=6,608`
    - `unresolved=1,714`
    - `class_only=89`
  - so there are many non-exact binding rows that need bag expansion or explicit provenance before strict-resolution consumers can use them safely
- Result:
  - did not rewrite Presto to consume `hitlist` directly because the blocker is upstream data-contract incompleteness, not missing adapter code
  - opened the following `hitlist` issues:
    - [#135](https://github.com/pirl-unc/hitlist/issues/135) `Preserve quantitative binding measurements and qualifiers in binding.parquet`
    - [#136](https://github.com/pirl-unc/hitlist/issues/136) `Add a first-class pMHC training export with optional flanking-context rows`
    - [#137](https://github.com/pirl-unc/hitlist/issues/137) `Add exact-allele bag expansion and provenance for coarse MHC restrictions`
# Hitlist Sample-Aware Flank Selection Scope Audit (2026-04-23)

## Spec

- Goal: scope an expression-aware mapping-selection pipeline for `hitlist` MS samples and audit how many samples could plausibly be paired with some form of RNA expression signal.
- Motivation:
  - the user wants per-sample peptide sets with all candidate flanking mappings preserved initially
  - downstream training should prefer the most plausible source gene / source transcript / flanking context using RNA evidence when available
  - when exact sample RNA is unavailable, the fallback should use a biologically similar surrogate expression profile such as matched cancer type, matched cell line, or matched normal tissue
  - the user explicitly wants the expression-source landscape grounded in `pirlygenes`, not just generic GTEx / Xena hand-waving
- Questions to answer:
  - what should the decision pipeline be for choosing among multiple peptide-to-protein mappings?
  - what evidence tiers should be used for source ranking: exact sample RNA, matched cell-line RNA/protein, matched tumor cohort expression, matched normal-tissue expression, transcript-level evidence, fallback heuristics?
  - where should this logic live conceptually: canonical `hitlist` truth-preserving exports vs a derived ranking/export layer for Presto?
  - how many `hitlist` MS samples appear plausibly matchable to some expression source using current sample metadata and current `pirlygenes` source coverage?
- Constraints:
  - preserve canonical `hitlist` evidence and mapping truth; do not assume one best source in the base export
  - distinguish exact sample-level matches from surrogate cohort/tissue matches
  - be explicit about ambiguity that remains after gene- or transcript-level ranking
- Deliverables:
  - a scoped ranking policy with explicit precedence and unresolved-ambiguity behavior
  - an audit of `hitlist` sample metadata fields relevant to expression matching
  - an audit of currently available expression sources in `pirlygenes`
  - a quantitative estimate of how many `hitlist` MS samples could plausibly receive:
    - exact or near-exact sample/cell-line expression
    - tumor-surrogate expression
    - normal-tissue-surrogate expression
    - no plausible expression match
  - concrete recommendations for future `hitlist` / Presto export interfaces

## Execution

- [x] Inspect `hitlist` sample/evidence metadata and define the sample-anchoring constraints for an expression-aware export
- [x] Inspect `pirlygenes` expression sources and matching keys relevant to `hitlist` samples
- [x] Design a ranked mapping-selection policy from peptide mappings to gene/transcript/flank candidates
- [x] Audit `hitlist` sample matchability against available expression sources and summarize counts by evidence tier
- [x] Write review notes with recommended API/export shape and remaining blockers

## Review Notes (2026-04-23)

- `hitlist` currently has `621` curated `ms_samples` rows across `145` PMIDs.
- Species mix from `generate_ms_samples_table()`:
  - `579` `Homo sapiens`
  - `42` non-human rows across macaque, mouse, chicken, dog, pig, cattle, Tasmanian devil, carp, chimpanzee
- A sample-aware export can only be as strong as the sample anchor:
  - joining the MS evidence back onto curated `(pmid, sample_label)` gives context for `353 / 621` samples
  - of those, `317` are direct `allele_match`
  - `32` are `single_sample_fallback`
  - `4` are mixed allele/fallback cases
  - `268 / 621` curated sample rows have no joined MS context beyond the `ms_samples` metadata itself
- Current `pirlygenes` expression substrate is useful but not sufficient by itself:
  - bundled normal-tissue reference: HPA/GTEx-style `nTPM_*` tissue medians via `pan_cancer_expression()`
  - bundled tumor reference: TCGA bulk medians plus shipped tumor-only `tcga_*` medians
  - bundled subtype/curated cohorts: PAM50 BRCA, BeatAML, TARGET, selected pediatric/sarcoma/SCLC/NET cohorts via `subtype_deconvolved_expression()`
  - bundled registry: `125` cancer-type rows with `primary_tissue`, `expression_source`, `parent_code`, and notes
  - missing today for this use case: a first-class human cell-line RNA atlas and immune-cell reference atlas keyed for direct `hitlist` sample matching
- Heuristic sample matchability audit against current metadata:
  - `434 / 621` samples look matchable to current `pirlygenes` tumor/normal/tissue references now
  - an additional `111 / 621` are mainly line-like human systems that would benefit from a dedicated line-expression backend (e.g. DepMap/CCLE-style)
  - another `10 / 621` are primarily immune/APC systems that need an immune-cell reference family rather than TCGA/GTEx surrogates
  - `20 / 621` human rows remain too ambiguous for reliable expression matching without more curation
  - `46 / 621` are non-human or effectively cross-species model rows and should be treated as out-of-scope for a first human RNA-ranking path
  - net: about `555 / 621` rows appear to have some plausible RNA-backed path under a practical human-focused integration, but only `434` are covered by current `pirlygenes` references alone
- Examples of samples that likely need a dedicated line backend rather than current `pirlygenes` tumor/normal medians:
  - EBV-LCL / C1R / 721.221 mono-allelic systems
  - `THP-1`, `HEK293`, `HAP1`, `Raji-spike`
  - Sarkizova-style sample IDs like `MEL1`, `OV1`, `GBM7`, `ccRCC Pat9` where the sample label is informative but not yet normalized to a stable external expression key
- Examples of samples that need an immune reference family:
  - `PBMC`, donor leukapheresis, activated `CD4/CD8/B` cells
  - immature / mature dendritic cells
  - BAL / monocyte / APC stimulation systems

### Recommended Ranking Policy

- Keep `hitlist` canonical exports truth-preserving:
  - one compact evidence-row export
  - one full mapping-row export
  - do not collapse mappings in the canonical index
- Add a derived selector layer for Presto, not a destructive rewrite of `hitlist` truth:
  1. Resolve sample anchor confidence:
     - `allele_match`
     - `single_sample_fallback`
     - weaker / unresolved cases
  2. Resolve expression backend by precedence:
     - exact sample RNA if explicitly curated
     - exact or parent-matched line RNA
     - subtype-aware tumor surrogate from `pirlygenes`
     - cancer-type tumor surrogate from `pirlygenes`
     - normal-tissue surrogate from `pirlygenes`
     - immune-cell reference family
     - no expression evidence
  3. Score every mapping candidate, never just the peptide:
     - gene-level expression
     - source-proteome compatibility (host vs viral/bacterial override proteome)
     - sample/tissue/cancer compatibility
     - transcript compatibility when available
  4. Select output mode:
     - `all`: keep every candidate mapping
     - `ranked`: keep all candidates plus scores/ranks
     - `best`: choose one candidate only when the evidence tier justifies it
- Important caveat:
  - RNA can often rank genes or transcripts
  - RNA alone cannot reliably choose among repeated peptide occurrences within the same protein when the same peptide sequence appears multiple times
  - repeated same-protein hits should remain tied or only be broken by an explicit low-confidence heuristic flag

### Missing Data / Contract Gaps

- `hitlist` peptide mappings are currently peptide → `protein_id/gene_id/gene_name/position/n_flank/c_flank/proteome/proteome_source` only.
- There is no transcript-aware mapping surface today:
  - no `transcript_id`
  - no exon/CDS interval compatibility
  - no isoform-to-position provenance
- `pirlygenes` can aggregate transcript quant to genes, and carries transcript→gene helper tables, but that is downstream expression handling only; it does not solve peptide→transcript compatibility on the `hitlist` side.
- To make transcript-level disambiguation real, the mapping index needs a richer export such as:
  - `transcript_id`
  - `ensembl_gene_id`
  - `protein_id`
  - peptide genomic / CDS interval or transcript-position compatibility
  - a flag for repeated same-protein occurrences where transcript evidence still cannot break the tie

### Recommended Interface Shape

- In `hitlist`, keep:
  - canonical `ms` / `binding` evidence indexes
  - canonical full `peptide_mappings` index
- Add a derived export surface instead of mutating the canonical row semantics:
  - `sample_training` or `training --sample-aware`
  - `mapping_mode=all|ranked|best`
  - `expression_backend=auto|sample|line|tumor_surrogate|normal_surrogate|immune_reference`
  - explicit columns like `expression_source`, `expression_match_tier`, `mapping_score`, `mapping_rank`, `selected_mapping`, `selection_reason`
- For Presto, consume:
  - `mapping_mode=all` during audit/debug
  - `mapping_mode=ranked` for most experiments
  - `mapping_mode=best` only after the ranking path is validated against known multi-source peptides

# Hitlist RNA / Transcript Mapping Follow-up (2026-04-23)

## Spec

- Goal: identify the concrete human line-like `hitlist` sample set that needs a dedicated expression backend, verify whether `hitlist` already attempts any RNA/expression curation, and turn the transcript-aware mapping gap into actionable upstream issue(s).
- Questions to answer:
  - which exact sample labels / line systems make up the previously-audited `111 / 621` human line-like rows?
  - how many are obvious known cell lines vs engineered derivative systems vs underspecified sample IDs?
  - does `hitlist` currently curate any RNA-seq or expression data beyond auxiliary references such as HPA?
  - what exact schema / API / CLI additions would make transcript-aware source selection possible without corrupting the canonical mapping truth?
- Deliverables:
  - concrete list / summary of the line-like human sample rows
  - repo audit of any existing RNA/expression curation in `hitlist`
  - concrete proposal for transcript-aware mapping/export additions
  - one or more upstream `hitlist` issues capturing the needed work

## Execution

- [x] Extract and summarize the exact line-like human `hitlist` sample rows from the prior audit
- [x] Inspect `hitlist` for existing RNA/expression curation or placeholder support
- [x] Draft a concrete transcript-aware mapping proposal with schema and export/API implications
- [x] File the upstream `hitlist` issue(s) with the findings and proposal

## Review Notes (2026-04-23)

- The previously-audited `111 / 621` human line-like rows break down into a fairly small set of recurring systems:
  - `49` `C1R`-derived rows
  - `21` EBV-LCL / donor-LCL rows
  - `12` `HAP1` KO-panel rows
  - `7` `721.221`-derived rows
  - `4` `HeLa`-derived rows
  - `3` `HEK293`-derived rows
  - `2` `SaOS-2` rows
  - singletons / small groups including `THP-1`, `A375`, `K562 DPB1 transfectants`, and several grouped / underspecified labels
- Representative line systems recovered from `sample_label` / `study_label`:
  - `C1R-HLA-B*27:*`, `C1R-HLA-C*..`, `C1R HLA-E*01:01 transfectant`
  - `721.221-HLA-A*11:01`, `721.221-B*51:01 ERAP1/ERAP2 KO`
  - `JY`, `HHC`, `GR`, `CD165`, `CM467`, `GD149`, `MD155`, `PD42`, `RA957`
  - `HAP1 wildtype`, `HAP1 B2M/TAP1/TAP2/TAPBP/IRF2/PDIA3/ERAP1/GANAB/SPPL3/CANX/CALR KO`
  - `HeLa.ABC-KO-HLA-B*51:01`, `HeLa-CIITA`
  - `HEK293`, `HEK293T-ACE2-TMPRSS2`
  - `THP-1`, `A375 + ERAP1 inhibitor`, `SaOS-2 + TP53 mutant`, `K562 DPB1 transfectants`
- `hitlist` does **not** currently appear to curate per-sample RNA-seq for these lines.
- What it does have today:
  - `monoallelic_lines.yaml` for host-line / HLA-null curation
  - HPA normal-tissue expression downloads (`hpa_rna`, `hpa_bulk`, `hpa_protein`) used as auxiliary references, not as sample-level RNA curation
  - `bulk_proteomics` with CCLE + Bekker-Jensen shotgun-MS abundance / detectability, again separate from `ms_samples`
- Important mapping-contract detail found during follow-up:
  - `ProteomeIndex.from_ensembl(...)` currently picks one longest protein-coding transcript per gene and indexes only that sequence
  - for Ensembl-backed proteomes, `protein_id` is currently populated from `best_t.id`, so the field is implicitly transcript-like there while FASTA-backed mappings use ordinary protein header IDs
  - this means transcript diversity is already collapsed away before `peptide_mappings.parquet` is written
- Opened upstream issues:
  - [#140](https://github.com/pirl-unc/hitlist/issues/140) `Add line-expression anchors for line-like human ms_samples`
  - [#141](https://github.com/pirl-unc/hitlist/issues/141) `Make peptide_mappings transcript-aware and stop collapsing Ensembl to one longest transcript per gene`

# Session Review — Excision + Detectability Build (2026-08-26)

## Delivered

| Stage | State |
|---|---|
| 0 — hitlist data layer | Code complete. `data/hitlist_source.py`, flanks threaded through binding/elution sample loops, `--data-source {merged_tsv,hitlist}`, 14 tests. Experiments 0a/0b need scale runs. |
| 1 — DAG restructure | Complete. `--latent-topology expanded` implements design.md S7.1/S7.2/S7.5 exactly; 17 tests assert segment access behaviorally. Docs reconciled. Regression run needs scale. |
| 2 — excision head | Complete. `ExcisionHead` (`s_N + s_C + s_len`), machinery vocabulary with exact in-vitro rules, proteasome as learned mixture over beta1/beta2/beta5 analogs, 14 tests. |
| 3a — trainer consolidation | Complete for val. `training/holdout_eval.py` + wiring in `scripts/train_iedb.py`; the unified trainer now emits `summary.json` and `val_predictions.csv`. Test-split curves and retiring `focused_binding_probe.py` remain. |
| 3b — corpus + supervision | Complete. `data/bulk_ms.py`, `ms_detectability` + `excision` target specs and loss specs, `--bulk-ms`. |
| 3c — sampler | Complete. `machinery` / `branch` / `source_protein` strata, declarative contrast groups with per-batch quota, quadratic binding-family pairing capped, 5 tests. |
| 4 — factorial | Not run. Needs GPU scale; this is a launch-and-measure activity, not a code gap. |
| 5 — closure | Docs, TODO matrices, `model_to_beat.md` caveat, lessons, experiment directory. |

Suite: 928 -> 1000 tests, green across repeated runs.

## Defects found and fixed along the way

1. `train unified` silently dropped every MHC row (resolution gated on a `None` default).
2. `float("nan")` passing a null check in the hitlist adapter — 18 NaN affinity targets
   per single-allele slice would have entered training.
3. Two unseeded tests flaking under xdist; both root-caused and seeded.

## Backlog closed after the first pass (2026-08-26)

| item | state |
|---|---|
| `liberation` -> `excision` rename | done, 210 occurrences / 20 files |
| missed-cleavage term (`s_internal`) | done, in-vitro machinery only |
| censor-aware `t_half` / `tm` | done, qualifiers now reach the batch |
| `T_HALF`/`TM`/`KOFF`/`KON` assay types | done, with checkpoint growth shim |
| held-out metrics in the unified trainer | done, `summary.json` + `val_predictions.csv` + `val_metrics.csv` |
| flaky tests | fixed as a class via `tests/conftest.py` seeding |

## Remote execution (2026-08-27)

- [x] `scripts/train_remote.py` — runplz launcher, modeled on mhcflurry's
      `launch_pan_allele_training_remote.py`. Env-driven so one file serves every
      experiment arm; `runplz brev|modal|local` are interchangeable, so the historical
      Modal path stays available without a second launcher.
- [x] **hitlist-only mode no longer requires the merged TSV.** The hitlist branch was
      nested inside `if merged_tsv.exists():`, so a remote run would have had to ship a
      gitignored 1 GB file to satisfy a precondition it never uses. Verified: a run
      against an empty data dir resolved 69/69 alleles and trained on 1,377 samples.
      T-cell / TCR / processing are absent in this mode, which is fine for Stage 4
      (its metric is elution AUPRC).
- [ ] Untested against Brev. The org's 4xA100 box was busy with the mhcflurry release
      retrain, so the launcher has only been validated by loading it and inspecting the
      generated argv.
- [ ] Decide how hitlist indexes reach a cold worker. `~/.hitlist` persists on a named
      Brev box, so only the first run pays; `PRESTO_HITLIST_BUILD=1` builds on the
      worker. Shipping the ~250 MB parquets as an artifact is the alternative.
- [ ] A 4xA100 is the wrong shape for Stage 4 — it is 15 single-GPU runs
      (5 arms x 3 seeds). One A100 or an L4 fits; a 4-GPU box would idle three.

## Still open

- Run Stages 0a/0b/1/4 at scale (Stage 4 is now unblocked).
- Add a held-out test split and per-epoch metric curves; retire or wrap
  `focused_binding_probe.py`.
- `t_half` per-method output structure (censoring is done; the six-method offset is not).
- In-silico digest negatives (hitlist#361); sample-anchor coverage (hitlist#362).
- Decide whether `processing_logit` becomes a view of `excision_logit`.

---

## Review: PR series splitting the unvalidated blob (2026-08-31)

Five PRs off `main`, each reviewed and merged in order. Result: **1298 tests
passing** (from 1178), **lint clean** (from 4 long-standing errors).

| PR | What | Outcome |
|---|---|---|
| #7 | Gradient coverage measured and pinned | merged |
| #8 | Ingest curation: honest conditions, valid sequences, harder decoys | merged |
| #9 | Many-output contract (+ provenance axes, folded in) | merged |
| #10 | Remote training: launcher, serving skew, guards | merged |
| #11 | Legacy strip: dead TCR module, checkpoint migrations, aliases | merged |

### Defects found in self-review, not by tests

- **20,220 rows scored as unstimulated.** `SPPL3_perturbation` (14,906) and
  `IRF2_perturbation` (5,314) were missing from `CONDITION_TO_STIMULUS`. The
  detector existed and its count was already in the ingest stats -- nothing
  read the key. A detector with no alarm.
- **6,159 rows asserted something known false.** `cytokine_treatment_generic`
  mapped to `none` ("not known to be stimulated") when a cytokine demonstrably
  was applied. Given its own `cytokine_unspecified` token rather than guessed at.
- **Train/serve skew.** The predictor kept 30 flank residues and right-truncated
  the N-flank; the collator keeps 25 and left-truncates. Serving scored a
  different junction residue than training. Silent by construction.
- **Three-way topology default disagreement.** `Presto.__init__` and
  `train_iedb` defaulted to `collapsed`, `train_remote` to `expanded` -- the
  same command trained a different architecture depending on where it ran.
- **Two "DesignAlignment" tests asserted the wrong topology's latent names**,
  passing only because `collapsed` was the default.
- **An empty allowlist category** (`COMPUTED_BUT_UNSUPERVISED`) still unioned
  into `ALLOWED_DEAD`, hidden because the rewrite dropped the PR-1 test that
  checks for exactly that.
- **Docs specified a vocabulary the code had dropped.** No test compared them;
  one does now.

Every new pin was verified to **fail against the defect it guards** rather than
pass vacuously -- a discipline adopted after writing three tests earlier in this
work that validated an assumption instead of the real path.

### Deliberately not done

- **The collapsed topology still exists.** Deleting it is an architecture
  change, not a cleanup, and it is the only comparison baseline for `expanded`.
  Removing it immediately before the outstanding validation run would confound
  the result with five PRs of other changes. ~20 sites; easy once validated.
- **No validation training run.** The brev baseline predates the whole series,
  so it no longer describes this code. Needs a single cheap GPU and an idle
  check on the shared org box before provisioning.

---

## Lint config: from narrow-and-dead to broad-and-enforced (2026-09-01)

Four PRs, #22 through #25. Recorded here because AGENTS.md asks for it and the
whole series skipped the step -- the reviewer of #24 noted that too.

- [x] #22 — AST guard for un-failable assertions and single-match source
      anchoring; 14 live instances fixed
- [x] #23 — widen the config that actually runs (`ruff.toml`, not the dead
      `[tool.ruff]` block in pyproject); 107 findings fixed
- [x] #24 — fix the 638 E501 rather than ignoring them; add `scripts/` to CI
- [x] #25 — review fixes: restore experiment protection, invert `lint.sh`,
      enforce the formatter

### What this cost, and what it bought

Roughly 700 lines of mechanical reflow across ~90 files, plus 83 files of
formatter adoption. It bought: `scripts/` linted for the first time (383 hidden
findings), `F821` on (which caught three undefined names I introduced during
it), un-failable assertions guarded in package code as well as tests, and a
config where nothing is suppressed except `__init__.py` re-exports.

### Mistakes worth remembering

- **Dead config is invisible.** A `[tool.ruff]` block in `pyproject.toml` never
  ran because `ruff.toml` takes precedence. Every "lint clean" in #7-#22 meant
  a much narrower rule set than it read as.
- **"CI does not lint it" is not "the config is dead."** I deleted the
  `experiments/**` stanza on that reasoning and stripped the only protection
  that reaches editors, pre-commit and `ruff check .`. Config-level rules have
  more callers than the CI script.
- **Enumerated lists rot.** `lint.sh` listed directories and silently omitted
  the largest one. Appending to the list would have fixed the instance and kept
  the mechanism; `ruff check .` plus `extend-exclude` fixes both.

### Left open, deliberately

- `__init__.py` keeps its `F401` exemption: 2,035 re-exports where the import
  *is* the feature. Removing it means generating `__all__` for eight packages,
  which changes `import *` semantics.
- The scripted splitter's continuation lines indent +4 from the statement
  rather than aligning under the opening quote. `ruff format` accepts both, so
  they are stable, but they read as scripted output.

---

# Fail-loud Hitlist integration tests (2026-09-03)

## Problem and contract

Default pytest collection inserts `/Users/iskander/code` ahead of editable
package finders. On a machine with sibling source checkouts, `import hitlist`
therefore resolves `/Users/iskander/code/hitlist` as an empty namespace package
instead of loading `hitlist/hitlist/__init__.py`. Three corpus-contract tests
catch every exception and turn this broken import into a skip, hiding loss of
the class-I/class-II flank-coverage guards and the condition-vocabulary guard.

The fix must make normal `pytest` resolve installed/editable packages
consistently and must reserve skipping for a genuinely uninstalled optional
dependency. Once Hitlist is importable, API, cache, schema, or corpus failures
are test failures. The unrelated tensor-sharing strategy check may remain
platform-skipped because macOS exposes no `file_descriptor` backend to exercise;
production multi-worker loaders still invoke the Linux workaround whenever
`num_workers > 0`.

## Plan

- [x] Reproduce and pin the import-shadowing failure independently of the local
      Hitlist corpus, including proof that the resolved module is the real
      distribution rather than a namespace package.
- [x] Configure pytest's import mode at repository scope so ordinary local and
      CI invocations use the same package resolution.
- [x] Narrow the three corpus tests' skip boundary to missing Hitlist only;
      allow broken API/import/cache/corpus behavior to fail with its original
      diagnostic.
- [x] Add focused regression tests for the fail-loud behavior so a future broad
      `except Exception: pytest.skip(...)` cannot silently return.
- [x] Run the three real corpus checks with default pytest, the focused unit
      suite, lint/format checks, and the full suite; confirm only the genuine
      platform skip remains.
- [x] Review the final diff for minimality, record verification here, commit on
      a clean branch from current `origin/main`, push, and open a dedicated PR.

## Review

### Verification

- The two corpus contract classes run for real rather than skipping:
  `TestTheCorpusActuallySuppliesFlanks` and `TestEveryCorpusCategoryIsMapped`
  are 40 passed against Hitlist 1.55.8, resolved from
  `~/code/hitlist/hitlist/__init__.py` -- the installed distribution, not the
  checkout root as an empty namespace package.
- `tests/test_test_quality.py` and `tests/test_packaging.py`: 27 passed,
  including the fault-injection cases for the new broad-skip detector.
- `lint.sh`: all checks passed, 219 files already formatted.
- Full suite, same worktree and same source, import mode as the only variable:
  `--import-mode=importlib` gives 14 failed / 1643 passed / 1 skipped, and
  `--import-mode=prepend` gives 15 failed / 1642 passed / 1 skipped. The
  failure sets are identical except that prepend additionally fails this
  branch's own `test_pytest_uses_importlib_mode`, which is the assertion
  working. The `pytest.ini` change therefore causes no collateral failure.
- The single remaining skip in both runs is the intended platform one,
  `tests/test_dataloader_sharing.py:31: platform offers only file_system
  sharing`. No corpus test skips any more.

### On the 14 failures seen from this worktree

They do not belong to this branch. The editable install resolves `presto` to
the absolute path `~/code/presto`, so a worktree runs its own `tests/` against
the primary checkout's source. That checkout currently carries unrelated
uncommitted source-junction-masking work, so this branch's `origin/main` tests
were pairing with newer source. Running the same four modules
(`test_flank_selection`, `test_hitlist_source`, `test_loaders`,
`test_predictor`) in the primary checkout, where tests and source match, gives
140 passed. Worth remembering: a worktree cannot independently validate source
behavior under a path-pinned editable install.

### Scope note

The new `TestSkipsAreNarrow` guard is repo-wide. A future legitimate skip must
name its unavailable prerequisite in the `except` clause rather than catching
`Exception`, which is the intent but is a constraint on all contributors.

---

# Training-data trust audit (2026-09-04)

## Question and acceptance criteria

Determine whether the exact data contract proposed for the groove-corrected
2x3 retrain is trustworthy, complete relative to its declared source scope,
balanced across supervised tasks, and independently checkable after parsing.
Do not equate a successful load, a green suite, or matching aggregate MHC
coverage with any of these four claims.

The audit must distinguish:

- source completeness from intentional curation exclusions;
- physical row counts from non-null target support and effective sampled/loss
  weight;
- source-row fields from expanded training-record fields;
- internal consistency checks from validation against independently maintained
  sequence/source artifacts.

## Plan

- [x] Freeze the exact proposed launcher, arguments, dependency pins, source
      artifacts, and preflight outputs; identify any unresolved differences
      between the two experiment arms beyond the groove representation.
- [x] Inventory each raw/derived corpus and trace source counts through parsing,
      deduplication, MHC resolution, curation, split assignment, and final
      target masks, with explicit drop reasons and provenance/version evidence.
- [x] Measure support for every supervised task and assay family after all
      filters, including qualifiers/censoring, source, MHC class/species/allele,
      peptide length, positives/negatives or value distributions, and
      train/validation/test counts.
- [x] Inspect the sampler and loss weighting, then distinguish dataset balance
      from the effective task composition seen by optimization. Use recorded or
      reproducible batch histograms where available.
- [x] Reconcile the flank-masking frame/record discrepancy with stable lineage
      and genuine nonempty-to-empty transition counts before treating flank
      context as trustworthy.
- [x] Independently validate parsed examples where possible: reconstruct
      peptide-plus-flank junctions against source proteins/positions; compare
      parsed MHC sequences/grooves against separately maintained IMGT/IPD or
      pinned `mhcseqs` references; and round-trip sampled assay values,
      qualifiers, methods, and allele names to archived raw records.
- [x] Report proven facts, known omissions, unverifiable surfaces, and blockers.
      Give an explicit launch/no-launch recommendation and the smallest durable
      checks needed to turn the audit into a repeatable gate.

## Review

### Verdict

Do not launch the 2x3 family. The exact proposed parsed dataset is neither a
complete unified corpus nor balanced across its active tasks, and a null-value
normalization defect makes the legacy-vs-masked flank contrast semantically
wrong. The frozen input hashes are useful provenance, but they do not rescue
the parsed contract.

### Exact proposed corpus (`hitlist==1.55.8`)

- Frozen Hitlist and MHC-index artifacts on disk match every SHA256 declared by
  the launcher.
- Final proposed rows: binding 16,721; elution 20,000; stability 1,000;
  kinetics 2; total 37,723. Processing, T-cell, TCR evidence, bulk MS,
  synthetic negatives, UniProt negatives, and MHC augmentation are absent.
- The caps retain 20,000 / 726,766 eligible elution rows (2.75%) and 1,000 /
  2,150 stability rows (46.5%). Sampling seed is training seed + 17, so the
  three nominal training seeds also use different capped datasets.
- Active target support is highly uneven: IC50-like 13,291, EC50-like 2,298,
  KD 1,132, half-life 989, Tm 11, koff 2, kon 0. All 20,000 elution labels are
  positive, while every synthetic-negative path is disabled.
- Kinetics has no validation rows in any seed. Seeds 42/43 put both rows in
  train; seed 44 puts one in train and one in test. `--no-balanced-batches` is
  explicit. Per-batch `task_mean` aggregation and learned uncertainty weights
  do not create absent labels or held-out support.
- Binding is publication-skewed: the pre-mapping eligible frame has 16,724
  rows but only 221 references; one PMID contributes 4,061 rows and 8,638 rows
  have no PMID. The split is peptide-disjoint, not reference- or sample-
  disjoint. The parsed dataset discards the identifiers needed to measure or
  enforce the latter.

### Root cause of the flank contradiction

`drop_unencodable_sequence(float("nan"))` returns the literal string `"NAN"`:
`str(nan).upper()` consists entirely of valid amino-acid letters. Consequently
all 6,212 parsed binding records categorized `unmapped` carry fake `NAN` on
both flanks in the legacy policy. Masking produces 6,691 genuine
nonempty-to-empty transitions: 6,212 unmapped, 431 cross-gene unresolved, and
48 within-gene unresolved. The frame-level audit saw nulls correctly; the
record conversion invented sequence content. `normalize_ingested_peptide`
has the same null-normalization defect, although no resulting fake peptide was
shown in this corpus audit.

### Independent checks and remaining lineage gap

- All 95 MHC allele names reachable from the filtered MS frame resolve in the
  2.6.10 catalog. Their full sequences exactly match entries in the separately
  stored IMGT FASTA, every groove is nonempty/contiguous, and all report
  `groove_status=ok`. HLA-A*02:01 specifically is the exact 365-aa IMGT
  HLA00005 sequence with contiguous groove intervals `[24,114)` and
  `[114,207)`.
- One ingested IEDB affinity row (assay 11074) and one CEDAR affinity row
  (assay 22939592) matched the archived raw exports exactly on peptide, allele,
  response type, unit, inequality, and value. The raw files still match the
  sizes/mtimes recorded by Hitlist, though the build metadata does not record
  raw-source hashes.
- Durable record-level validation is not currently possible. The Presto
  records and held-out dumps drop `assay_iri`, `reference_iri`, PMID,
  `evidence_row_id`, selected protein/transcript ID, position, proteome,
  peptide, and allele. Sequential IDs such as `bind_0` prove ordering only;
  they do not identify a source observation or selected junction.

### Minimum launch gate

1. Make sequence normalization null-safe before string conversion and add
   pandas/NumPy null tests for peptides and every optional sequence field.
2. Preserve stable observation and selected-mapping lineage through records,
   samples, splits, and prediction dumps; validate flank+peptide+flank against
   the selected source protein at the recorded position.
3. Emit pre-cap/post-cap/drop-reason and per-target train/val/test support
   tables. Fail on zero validation support, one-class classification targets,
   fake null tokens, or an unapproved task/source imbalance.
4. Either label this as a deliberately narrow affinity/elution experiment or
   restore the omitted canonical tasks. Do not call it complete or unified.
5. Make preflight mandatory in the launch path and compare a machine-readable
   fingerprint, not rounded log lines, with only the declared experimental
   variable allowlisted.

---

# Training-data trust fixes and launch preflight (2026-09-04)

## Scope and acceptance contract

Repair the data-integrity failures found by the training-data trust audit and
make the stopped `2026-09-04_1121_claude_groove-corrected-baseline` launcher
incapable of starting GPU work unless its exact production dataset passes a
machine-readable, paired-condition preflight. This is a deliberately narrow
HLA-A*02:01 quantitative-binding/stability plus elution/decoy study, not a
complete or balanced unified Presto corpus.

The implementation must preserve current default training behavior outside
this experiment. New gates are explicit trainer/launcher contracts, while
diagnostic support artifacts are emitted for every run with a run directory.

## Plan

- [x] Make all optional-sequence normalization null-safe before conversion to
      text. Cover `None`, floating and NumPy NaN, `pd.NA`, empty/whitespace
      strings, valid lower-case sequence, and invalid residues at the shared
      helper plus both Hitlist peptide/flank entrypoints. Confirm no null can
      become the valid-looking residue string `NAN` or create a false terminus.
- [x] Preserve direct Hitlist lineage without lossy renaming: observation
      (`evidence_row_id`), assay/reference/PMID, selected gene/protein/
      transcript, mapping position, proteome/proteome source, peptide, and MHC
      allele set. Thread it through binding/kinetics/stability/elution records,
      `PrestoSample`, `PrestoBatch`, device transfer, and held-out CSV dumps.
      Derive stable Hitlist sample IDs from observation identity rather than
      dataset order, with positional IDs retained only as a fallback for legacy
      sources.
- [x] Add a reusable split-support audit that reports every active target for
      train/validation/test, including exact/censored counts and binary class
      counts. Persist JSON and CSV with the run artifacts. Add explicit gates
      for required targets, minimum per-split support, and both-class binary
      support; errors must name every failed target/split/condition.
- [x] Separate capped-data sampling from model/split seed. Add an explicit data
      sampling seed to the trainer, preserve the historical `seed + 17`
      default when absent, and pin one shared sampling seed across every arm of
      this experiment.
- [x] Replace the experiment's optional toy preflight with a mandatory exact-
      contract preflight: load both policies with production caps and shared
      sampling seed, assert lineage uniqueness/completeness and null safety,
      assert supervision/split parity outside the declared flank-policy fields,
      evaluate support/class gates, and write a deterministic fingerprint.
      GPU launch must consume that fingerprint and abort if any invariant or
      frozen artifact hash differs. Use a fresh temporary run path so stale
      artifacts cannot satisfy the gate.
- [x] Repair the experiment description and bundle: state included/excluded
      modalities, caps, synthetic-decoy semantics, split and sampling seeds,
      losses, label-to-output mapping, and why elution metrics are decoy
      discrimination rather than biological positive-vs-negative validation.
      Ensure the timestamped directory has `README.md`, `reproduce/launch.sh`,
      `reproduce/launch.json`, and `reproduce/source/launch.py` before it is
      presented as launch-ready.
- [x] Review every current changed/new file for adjacent defects and historical
      artifact drift. Check PR/branch ancestry on GitHub and report whether an
      open or stacked PR exists; do not rewrite completed experiment results.
- [x] Verify with focused regression tests, the exact local corpus preflight for
      all three seeds and both policies, formatter/lint, and the relevant/full
      test suite. Review the final diff for minimality and record commands,
      results, remaining scientific limitations, and the launch verdict below.

## Review

### Result

- Fixed the root defect at the shared sequence boundary: non-string nulls are
  rejected before conversion, so `float("nan")`, NumPy NaN, and `pd.NA` cannot
  become the encodable amino-acid string `NAN`. Hitlist peptide, flank, allele-
  set, and inequality parsing use null-safe normalization, with real string
  sequences kept distinct from tabular missing sentinels.
- The corrected corpus changes the interpretation of issue #44. Legacy flank
  coverage is 62.8% for binding versus 60.0% when unresolved contexts are
  masked, not the old fake-sequence 96.3% versus 60.0%. Elution coverage is
  97.6% versus 87.3%. The 6,212 unmapped binding rows now carry no invented
  sequence in either arm. The 2026-09-02 and 2026-09-03 completed experiment
  records contain prominent validity errata; their bytes remain preserved but
  their masking-effect conclusions are withdrawn.
- Source lineage now survives from Hitlist rows through records, samples,
  batches, device transfer, and validation/test CSVs: evidence/assay/reference/
  PMID, peptide, complete source allele set, sample label/attribution, selected
  gene/protein/transcript, position, proteome/source, and canonical status.
  Source-derived stable IDs replace order-only IDs where source identity exists.
- Every run directory now receives hashed `data_funnel` and `split_support`
  JSON/CSV artifacts. Explicit gates reject missing active targets, one-class
  active binary targets, incomplete/duplicate lineage, fake null sequences, and
  drift from the exact preflight fingerprint.
- Data sampling is controlled by a fixed `data_seed`; model seeds change only
  the peptide-grouped split. Sparse `koff` (2 labels) and Tm (11 labels) are
  explicitly removed. Synthetic binding and downstream cascades are disabled
  for this experiment; 20,000 elution decoys are added through an independent
  ratio and retain their three generation-mode labels.
- The launcher runs all six production-size CPU preflights before any GPU spawn,
  pins and validates Hitlist/mhcseqs/mhcgnomes plus input hashes, rejects reused
  run directories, requires complete run artifacts, and makes the training run
  reproduce its own preflight hash. The aggregator revalidates the run/config/
  hardware/data contracts and emits generated-decoy metrics separately.
- The experiment is now documented as a narrow HLA-A*02:01 affinity/half-life
  plus elution-decoy study. It is not described as a complete or biologically
  balanced unified corpus. Elution has no observed real negatives, and the
  peptide-disjoint split does not establish reference- or sample-disjoint
  generalization; both limitations remain explicit in the interpretation.

### Exact preflight evidence

- All six policy/seed conditions (policies `legacy_global_canonical` and
  `mask_unresolved`; seeds 42, 43, 44) completed the full local CPU preflight.
  Each produced 57,710 samples: 16,721 observed binding, 989 retained half-life,
  20,000 observed elution, and 20,000 mode-labelled elution decoys.
- All 92 requested MHC alleles resolved. Every active target has train,
  validation, and test support; elution and foreignness have both classes in
  every split. All six report zero lineage issues, zero duplicate sample IDs,
  and zero fake-null optional sequences.
- `dataset_supervision_contract_sha256` is identical across all six conditions:
  `45237653fa56c729a90088a66ec35ea602bbde55c2e09320b99afb4dc8686707`.
  Split-supervision hashes match between policies for seeds 42, 43, and 44.
  Full input hashes differ between policies as intended because flank strings
  and terminus state are the declared intervention.
- The durable summary and representative support table are in
  `experiments/2026-09-04_1121_claude_groove-corrected-baseline/results/`.
  The local environment imports editable Hitlist 1.58.0 and mhcseqs 2.6.11
  checkouts (distribution metadata 1.55.8 and 2.5.12 respectively), so this is
  code/data validation rather than a substitute for the launcher's exact
  `hitlist==1.55.8`, `mhcseqs==2.6.10`, `mhcgnomes==3.41.0` worker check.

### Verification

- Final focused data/loader/collator/evaluation/CLI/trainer tests: 275 passed.
- Full repository suite: 1,757 passed, 1 expected platform skip, 5 upstream
  warnings in 984.25 seconds.
- Repository-pinned Ruff 0.16.0: `ruff check .` passed; `ruff format --check .`
  reported 221 files already formatted.
- `python -m py_compile` passed for the changed source, trainer, launcher, and
  aggregators; `git diff --check` passed; the reproducibility launcher snapshot
  is byte-identical to `code/launch.py`.
- No Modal/GPU training was launched.

### PR / branch state

- Before publication, `git fetch origin` confirmed local HEAD and `origin/main`
  were both `d79853d`. GitHub reported no PR associated with
  `claude/restore-unmapped-masking` and no open PRs in `pirl-unc/presto`, so
  there was no active or stacked PR to update. This change set is prepared as a
  dedicated PR from that branch rather than stacked on another change. It was
  committed as `1e01aee`, pushed, and opened as PR
  [#45](https://github.com/pirl-unc/presto/pull/45).

---

# PR #45 review: seamless lineage and MHC-resolution defaults (2026-09-04)

## Acceptance contract

Resolve all four review findings without weakening the fail-closed preflight.
The MHC path must use `mhcseqs` as the default canonical sequence resolver,
optionally supplement it with the CSV index, filter unresolved model inputs by
default, and retain the complete source allele set separately from the curated
resolved set. CLI and YAML/JSON configuration must produce the same effective
contract, and every loader must emit enough normalized funnel statistics to
reconstruct caps and ingest losses.

## Plan

- [x] Make traceable-lineage validation reject mapped source rows with no
      observation ID, while retaining aggregated diagnostics for missing
      observation source and incomplete selected mapping. Add regression tests
      proving a fully mapped but ID-less sample cannot pass the gate.
- [x] Register every data-integrity argument in `IEDB_DEFAULTS` with the exact
      parser default and verify CLI/config merge parity for scalar, repeated,
      nullable-ratio, and boolean gate options.
- [x] Normalize merged-TSV loader statistics into the same pre-cap, post-cap,
      cap-drop, and ingest-drop schema used by Hitlist. Ensure the default
      `merged_tsv` path always writes those stages/reasons to both funnel JSON
      and CSV, including zero-valued but meaningful stages.
- [x] Add immutable source allele-set provenance to multi-allele records.
      Resolution/filtering may update only the model-facing allele set; held-out
      lineage must use the original source set. Cover mixed resolved/unresolved
      elution bags and synthetic copies.
- [x] Audit and harden default MHC loading/join behavior: `mhcseqs` first,
      optional CSV supplement second, canonical alias handling, strict and
      resolved-only defaults, explicit resolution/drop diagnostics, and no
      requirement for `--index-csv` when `mhcseqs` can resolve the corpus.
      Add default-path tests for no-index resolution and source-vs-curated
      allele preservation.
- [x] Run focused config/loader/support/MHC tests, the complete changed-area
      suite, pinned Ruff checks, and the full suite if focused verification is
      clean. Review the final diff, update this section with evidence, commit,
      push PR #45, and report CI state.

## Review

### Result

- The traceability gate now treats a missing observation ID as an explicit
  lineage failure for any mapped source row. Its examples distinguish missing
  identity, missing assay/reference provenance, and incomplete selected mapping.
- Every new curation, synthetic-ratio, split-support, lineage, fake-null, and
  preflight option is registered in `IEDB_DEFAULTS`. Public CLI defaults match
  that registry, and JSON/YAML configuration can now set the complete contract.
- The default merged-TSV loader now reports valid candidates before caps,
  post-cap records, per-modality cap losses, invalid peptides, and valid rows
  skipped for missing/unroutable labels. Head sampling continues scanning after
  its cap so its audit describes the full input rather than only the prefix.
- Multi-allele elution records keep an immutable `source_alleles` tuple. MHC
  filtering changes only model-facing `alleles`; samples, batches, and held-out
  dumps expose both `source_mhc_alleles` and `resolved_mhc_alleles`.
- MHC sequence resolution performs one `mhcseqs`-first exact-input join and
  derives both full sequences and groove inputs from it, using `--index-csv`
  only as an optional supplement. Strict resolution and resolved-only filtering
  remain on by default, with before/after coverage, source, quality, and drop
  diagnostics in the data funnel.
- Default MHC-only augmentation no longer disappears when `--index-csv` is
  absent. It loads `mhcseqs`, accepts only canonical named alleles with complete
  class-correct groove inputs, rejects accessions/partial or invalid sequences
  with counted reasons, and fails loudly if the catalog is unusable. Missing
  diagnostic probe alleles likewise retry the canonical resolver without
  requiring a fallback path.

### Evidence

- The live no-index `mhcseqs` catalog smoke inspected 56,440 unique catalog
  records, rejected 23,070 accession-only/incomplete/invalid inputs, and sampled
  12 unique canonical class-I/class-II alleles with zero empty groove inputs.
- All six production-size local preflights passed again with a fixed
  `data_seed=42` and split seeds 42/43/44 under both mapping policies. Each has
  57,710 samples, 92/92 alleles resolved by `mhcseqs`, zero lineage issues,
  zero duplicate IDs, and zero fake-null sequences. Policy pairs have identical
  split supervision, and all six share dataset supervision fingerprint
  `45237653fa56c729a90088a66ec35ea602bbde55c2e09320b99afb4dc8686707`.
- Focused support/config/loader/MHC/held-out regression suite: 280 passed in
  6.24 seconds.
- Full repository suite: 1,765 passed, 1 expected platform skip, 5 upstream
  warnings in 718.92 seconds.
- Ruff 0.16.0: `ruff check .` passed and all 221 governed files were already
  formatted. `git diff --check` passed.
- The branch is based directly on current `origin/main` (`d79853d`) with no
  intervening dependency branch, so PR #45 is not stacked. No GPU/Modal work
  was launched.

---

# PR #45 final integrity closure and end-to-end smoke (2026-09-05)

## Scope and acceptance contract

Resolve the five remaining review findings through the single canonical data,
lineage, prediction, and Hitlist-loading paths. Do not introduce legacy column
aliases, schema guessing, or silent data-directory fallbacks. The completed PR
must prove that aggregation consumes the exact emitted held-out schema, every
Hitlist observation (mapped or unmapped) requires stable identity, reported and
model-facing MHC allele sets remain distinct, full-corpus fingerprints use
constant auxiliary memory, and an explicit Hitlist snapshot supplies both the
audited bytes and the loaded records.

Verification must cover unit/integration regressions, exact experiment
aggregation, real loader/preflight paths, and a registered local end-to-end
training smoke that reaches held-out prediction emission. No GPU launch is in
scope.

## Plan

- [x] Update experiment aggregation to pair on the canonical held-out columns
      (`source_mhc_alleles`, `resolved_mhc_alleles`) and add an integration
      fixture that runs the actual aggregator through policy parity and metric
      emission without any compatibility aliases.
- [x] Make lineage identity mandatory for every Hitlist-derived observation,
      including `unmapped` rows with zero candidates, while keeping selected
      protein/position/proteome requirements conditional on an actual mapping.
      Add mapped, unmapped, synthetic, and legacy-source boundary tests.
- [x] Refactor record-to-sample lineage so binding, kinetics, and stability keep
      every reported allele only in source lineage and record only the primary
      allele whose sequence/groove was actually supplied to the model as
      resolved lineage. Verify unresolved and multi-allele cases explicitly.
- [x] Replace per-sample digest-string lists with a fixed-size,
      order-independent streaming multiset fingerprint. Preserve multiplicity,
      policy-pair invariance, and deterministic hashes; add focused tests and
      regenerate the six checked-in preflight fingerprints.
- [x] Configure the Hitlist data directory before the first audit load, using
      the package's one authoritative configuration mechanism. Test that a
      non-default snapshot controls both record counts and hashes, with no
      environment/default-directory fallback.
- [x] Review all affected paths for schema or resolver duplication and remove
      redundant compatibility logic where the canonical contract is sufficient.
      Keep the implementation small and update the experiment snapshot only
      where it is the code actually executed by the frozen bundle.
- [x] Run focused tests, exact aggregation fixtures, real Hitlist and merged-TSV
      preflights, pinned Ruff/format/diff checks, and the full repository suite.
      Register and run a capped local end-to-end training/evaluation smoke with
      validation/test prediction dumps, then document artifacts, metrics,
      limitations, and the final PR/CI state.

## Review

### Result

- The frozen aggregator now pairs on the emitted canonical fields
  `source_mhc_alleles` and `resolved_mhc_alleles`. Its integration test executes
  policy parity and metric emission against real-schema fixtures, rather than
  accepting an obsolete alias.
- Traceability now requires a stable evidence-row identity for every
  Hitlist-derived observation, including explicitly unmapped rows. Selected
  mapping coordinates remain required only when a mapping actually exists.
- Binding, kinetics, and stability samples preserve every reported allele in
  immutable source lineage while resolved lineage contains only the primary
  allele actually encoded for the model. Elution likewise keeps its original
  co-expressed source set while filtering only model-facing alleles.
- Dataset fingerprints use a fixed-size, order-independent streaming multiset
  accumulator instead of retaining two Python digest strings per sample. The
  hash remains deterministic and multiplicity-sensitive without full-corpus
  auxiliary memory growth.
- `data_source=hitlist` and `data_source=merged_tsv` now choose exactly one
  loader each. The data audit configures its requested Hitlist directory before
  loading and validates that same snapshot's five artifacts. There is no
  opportunistic hybrid or default-directory retry.
- Public and config-file defaults agree, use `mhcseqs` as the canonical MHC
  source, require resolved model inputs, and do not require an index CSV.
  Checkpoints now serialize structural topology and held-out evaluation fails
  closed if the selected checkpoint cannot be reconstructed. Successful runs
  evaluate every validation/test batch and record complete held-out losses.

### Verification evidence

- A non-default symlinked Hitlist snapshot supplied both audited hashes and
  loaded records: 16,721 binding, 2 kinetics, 1,000 capped stability, and
  20,000 capped elution rows in the audit condition.
- Six production-size preflights (two mapping policies, split seeds 42/43/44,
  fixed data seed 42) each produced 57,710 samples and passed lineage,
  duplicate-ID, fake-null, and required-target gates. Policy-pair supervision
  hashes match at every seed; the common dataset supervision hash is
  `4e1086862347ffa35e15ea88de0b076da9d7747bb0d74a4c9eb2abcc70ec4629`.
- The registered local smoke at
  `experiments/2026-09-05_0957_codex_pr45-integrity-e2e/` ran from clean commit
  `c4dc1cf6c60ccca68eb3e467fffd70b3067945df`. The merged path scanned
  3,266,972 rows and emitted its complete funnel; the exact Hitlist-only path
  resolved 63/63 alleles and 717/717 MHC row inputs through `mhcseqs` with no
  index fallback, trained, reloaded its selected checkpoint, and emitted full
  43-row validation and test prediction dumps. All integrity issue counts are
  zero and no `holdout_error.json` exists.
- Final focused regression suite: 101 passed. Final full repository suite:
  1,773 passed, 1 expected platform skip, 5 upstream warnings in 715.39
  seconds. Pinned Ruff check/format and `git diff --check` passed.
- The first clean Linux CI exposed three environment-dependent tests: the
  audit stub was installed after importing optional Hitlist, and two resolved
  lineage assertions relied on the developer machine's global MHC registry.
  The fixtures now install the Hitlist stub before module execution and provide
  explicit deterministic MHC sequences whenever resolved lineage is expected;
  production semantics and paths are unchanged.
- The branch remains a direct descendant of `origin/main`; PR #45 is the only
  open PR and is not stacked. Final publication and CI state are recorded in
  the PR after the experiment-record commit is pushed.

---

# PR #45 class-II lineage and Hitlist funnel closure (2026-09-05)

## Scope and acceptance contract

Close the two remaining review findings without adding schema aliases or data
fallbacks. A class-II allele is resolved in lineage exactly when the chain
segment exported for that allele is present in the model input, including DQ
and DP beta chains whose segment occupies `mhc_b`. Hitlist flank-filter losses
must appear as one explicit normalized `drop_reasons` category in both funnel
JSON and flattened CSV, while the detailed loader statistics remain intact.

## Plan

- [x] Make primary-allele lineage use the exact resolved MHC chain metadata for
      class II, with a nonempty-segment rule only when chain metadata is absent.
      Preserve the existing DR behavior where a resolved default alpha partner
      cannot make an unresolved beta allele look resolved.
- [x] Add focused DQB1/DPB1 beta-chain tests that supply exact `groove2` inputs
      and prove the allele appears in sample/batch resolved lineage. Retain an
      unresolved-beta boundary test so partner-only inputs cannot pass.
- [x] Promote Hitlist `mapping_ambiguity.rows_dropped_unresolved_flank` into a
      canonical `drop_reasons.unresolved_flank` mapping, and test its JSON/CSV
      representation with binding and MS counts.
- [x] Run focused loader/funnel tests, a real mhcseqs DQ/DP resolution smoke,
      the changed-area suite, Ruff/format/diff checks, and the full repository
      suite. Run and register a deterministic Hitlist preflight that proves the
      real flank-filter counts are present in both artifacts.
- [x] Review the final diff for a single chain-selection path and a single
      funnel adapter, update lessons/results/PR documentation, commit, push,
      and wait for green GitHub CI.

## Review

- `PrestoDataset` now selects primary class-II lineage from the exact resolver's
  alpha/beta chain metadata, caches that decision once per allele, and retains
  the DR-specific beta rule as the strict boundary when exact metadata is not
  available. Real `mhcseqs` inputs placed DQB1 and DPB1 exclusively in `mhc_b`
  (93 and 91 residues) and both survived sample and batch lineage.
- `_record_source_loader_funnel` now promotes the one destructive nested
  Hitlist counter into `drop_reasons.unresolved_flank`. The registered real-data
  preflight emitted binding=4 and ms=235 in both JSON and CSV while preserving
  the full nested loader diagnostics.
- Registered evidence lives in
  `experiments/2026-09-05_2213_codex_pr45-lineage-funnel-closure/`. The exact
  Hitlist path resolved 63/63 alleles and 717/717 row inputs through `mhcseqs`
  with no index fallback; 216 samples split 130/43/43 with zero lineage,
  duplicate-ID, or fake-null issues.
- Focused regressions: 6 passed. Changed-area loader/training/support suite: 117
  passed. Full repository suite: 1,777 passed, 1 expected platform skip, 5
  upstream warnings in 1,965.65 seconds. Pinned Ruff check/format and
  `git diff --check` passed before publication.
- PR #45 publication and CI status are recorded after the final experiment
  commit is pushed.

---

# Sequence-only encoding with role-specific biological context (2026-09-06)

## Status and scope

User-directed target-design clarification after the docs/code consistency
audit. This section records the intended contract, not an implemented feature
or a completed experiment. This turn changes planning/correction notes only;
production-code changes and reconciliation of the canonical docs remain pending.

## Specification

### Encoding boundary

The sequence encoder consumes biological sequences and their structural
positions/masks only. Cellular state, species annotations, assay descriptors,
and repertoire context must not be injected into residue embeddings or the
sequence encoder. Downstream biological components may consume explicitly
scoped biological context alongside sequence-derived representations.

MHC molecules in either presenting or repertoire context are resolved through
the same mhcseqs preparation path and sequence-encoded; an allele name is not a
free categorical substitute for molecular sequence. Their downstream roles
remain distinct even when their sequences happen to be identical.

### Independent biological roles

The following are semantic fields; final public identifier spelling remains
to be consolidated with the shared sample/batch/prediction schema.

| Context | Meaning and downstream use |
|---|---|
| APC MHC molecules | Molecules expressed by the presenting APC; retain the molecule/set supplying the presentation and pMHC-binding context. |
| Repertoire-system MHC molecules | Reported organism/selection-system MHC context that conditions repertoire recognition; not implicitly the APC allele set. |
| APC species | Species of the presenting cell; scoped to APC biology. |
| MHC species | Molecular origin of each MHC molecule, including an introduced molecule; keep separate from the cell carrying it. |
| TCR species | Molecular origin of an individual receptor when reported; do not substitute it for the repertoire-system species. |
| Repertoire-system species | Species of the system whose T-cell repertoire is being modeled; scoped to repertoire recognition/response. |
| Antigen species | Source-organism context for the antigen; distinct from all cell, receptor and MHC species roles. |
| APC processing interventions | Record affected component and intervention kind (for example knockout, knockdown or inhibition), permitting simultaneous interventions. Route to the relevant processing/loading/assembly component. |
| APC cytokine state/exposure | Record cytokines affecting the APC, permitting simultaneous exposures and retaining reported dose/time when available. Route to APC biological components. |

Do not populate one species role from another or copy APC MHC into repertoire
MHC because a field is missing. Molecule-origin inference from its own sequence
is separate from observed metadata and must retain its derivation. Unknown,
explicitly untreated/unperturbed, and experimentally perturbed states remain
distinct. Antigen species is contextual information, not by itself a definitive
self/nonself label.

### Downstream permissions

- APC state may condition processing, loading, assembly and presentation through
  their designated dependencies. It must not alter encoded peptide/MHC content
  or become an unrestricted feature stream for intrinsic binding.
- Repertoire recognition may depend on repertoire-system MHC and species. This
  supersedes the blanket peptide-plus-foreignness-only recognition restriction
  in the previous proposed design; sequence-only encoding does not require
  context-free recognition.
- TCR-specific context is distinct from repertoire context and remains optional.
  Recording a receptor-origin field does not establish that a receptor-specific
  sequence matcher is implemented or trained.
- Measurement apparatus (assay method/readout, instrument, platform) remains
  output-track/loss-routing information, not biological predictor input.
  Classify a cytokine field by which cell/state it describes, not by a generic
  column name such as stimulation or assay context.
- Counterfactual biological-state outputs may coexist with prediction conditioned
  on a known state; they do not replace that state with an unspecified baseline.
- One shared preparation/forwarding path must preserve these roles in training,
  inference, MIL, tiling and held-out evaluation.

## Plan and acceptance checks

- [x] Record the user-directed encoding/context distinction and independent roles.
- [x] Record the correction to the previous repertoire-recognition restriction.
- [ ] Reconcile the canonical docs around this target and one role-aware schema.
- [ ] Implement context routing and a single shared model-input preparation path.
- [ ] Verify fixed sequences yield identical encoder states under changes to any
      biological metadata; verify downstream effects in the permitted branches
      with nonzero parameters so zero initialization cannot hide missing wiring.
- [ ] Test discordant APC/MHC/TCR/repertoire species and distinct presenting versus
      repertoire MHC sets, including missing-role cases with no inferred copying.
- [ ] Test multiple interventions/cytokines and unknown versus explicit control
      states; preserve original observations and per-field provenance.
- [ ] Verify training/inference/MIL parity and assay-metadata invariance of every
      fixed output track, then evaluate only the context dimensions with actual
      recorded supervision and held-out support.

## Review of this clarification

Only tasks/todo.md and tasks/lessons.md were updated. No model behavior, data,
training run, checkpoint or published PR was changed. Implementation and
scientific validation are explicitly not claimed complete.

---

# Publish unified model I/O issue and begin drift-repair PR (2026-09-07)

## Specification and scope

Publish the user's agreed sequence-only-encoding / role-specific-biological-
context design as a GitHub issue with complete input/output inventories,
commit-pinned current-behavior evidence, docs-versus-docs and docs-versus-code
gaps, and checkable acceptance criteria. Preserve the existing design notes.
Verify the open PR #45 has passing checks and is mergeable, merge its inspected
head, then branch from updated main for a separate model-I/O repair PR.

The new PR must distinguish the normative target from present capabilities,
repair directly verified information-flow/output/forwarding defects, and
include behavioral regression tests. Do not imply that documenting or exposing
a context field proves it is supervised or scientifically validated. Keep
broader corpus integration and unimplemented scientific extensions visible in
the issue rather than claiming a complete biological model.

## Plan

- [x] Inspect current branch, existing issues, input signature and actual output
      schema; identify related source-mapping issues and PR #45.
- [x] Publish and verify the complete design/drift issue (#46).
- [x] Verify PR #45 checks and merge its exact head; update main and create a
      new branch without discarding uncommitted planning notes.
- [x] Freeze the implementation scope and acceptance tests before model edits.
- [x] Align canonical docs and fix the selected model input/output defects
      through shared code paths, with targeted behavioral tests.
- [x] Run focused and full regression checks; create a new PR linked to the
      issue, report its exact scope and remaining tracked work, and verify CI.

## Review

Issue: https://github.com/pirl-unc/presto/issues/46. PR #45 merged at
2560ef51d0d69735e73bb72286f7acbe22b4488f after all checks passed on inspected
head 695d96517bd1f46abe648f1932c70a71feb6a6f2. New branch:
codex/model-io-contract, based on origin/main. Existing notes preserved.

### Initial repair PR: bounded implementation contract

- Remove species/completeness conditioning from the sequence encoder. Biological
  conditions remain downstream; test encoder and binding isolation with altered
  host metadata/flank presence. Do not add a checkpoint fallback for removed
  parameters; document the architecture change.
- Read CD4 recognition from its own latent, preserving separate CD8/CD4 paths.
- Make every fixed T-cell panel independent of supplied assay descriptors and
  supervise selected columns against response outcomes, not method/context IDs.
  Preserve metadata only for loss routing. Check actual selected-track gradients.
- Honor binding-panel censoring via the same quantitative loss semantics as its
  source measurement; do not claim complete family-specific assay restructuring.
- Carry terminus flags through ordinary training, MIL, held-out scoring, model
  convenience forwards and predictor paths; share batch-to-model input assembly
  where those paths consume the same schema.
- Make model_io_contract.md the executable-interface reference with a clear
  target/current split; reconcile top-level canonical docs and stale status
  claims. Explicitly document independent future context roles, actual groove
  representation, raw output units, assay versus biological versus diagnostic
  outputs, and pending source/context/validation support.
- Acceptance: targeted behavioral tests for all changes, checkpoint round-trip
  for new models, relevant existing tests and full regression suite/CI. This PR
  references #46 without closing its larger corpus/repertoire-schema program.

Implemented the bounded first repair, with shared row input assembly and shared
selected-response extraction. Collation/MIL/capping/contrastive construction,
convenience forwards, presentation inference and CLI now carry boundary flags;
tiling handles short nonempty boundary-reaching flanks too. Consolidated the
duplicated docs into one complete I/O contract plus descriptive guides, with
explicit implemented/target distinctions rather than competing pseudocode.

Verification so far: focused routing, prediction, checkpoint and unit training
tests pass; strict MkDocs build and pinned Ruff lint pass. Updated stale
source-probe tests to inspect the shared forward contract. Added executable
documentation checks for every forward argument and ordered panel vocabulary.
Full regression/CI closure is in progress. No scientific experiment was launched,
and no full-corpus or biological-validation claim is made. #46 remains open.

Initial full run: 1782 passed, 1 skipped, 6 failed. Four failures read a different
function through inspect.getsource because source files were edited after import;
one used an already-updated absent-output exemption, and one still expected the
old stimulus table layout. The stimulus check now reads the canonical output row
and compares ordered values. Re-plan for closure: freeze all code/tests before
restarting the full suite; do not edit/format while it runs. Focused reruns must
also confirm the original source-probe assertions pass without weakening them.

### Final verification and handoff

- PR #47: https://github.com/pirl-unc/presto/pull/47; based directly on merged
  main, not stacked on an unmerged PR. Marked ready for review.
- Frozen code revision: 0c9cba12405fee3ffe4bf6e2d2594a01076f3212.
- Full local rerun: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -q`:
  **1791 passed, 1 skipped** (2089.67 seconds). No failures.
- Full PR CI: **1789 passed, 3 skipped** (877.06 seconds); push and PR lint/test
  plus docs jobs all succeeded on the same code revision.
- Targeted closure: 132 source/routing/vocabulary/panel checks passed; final
  interface/vocabulary/routing check run passed 21 tests.
- Ruff 0.16.0 lint and repository format check pass; strict MkDocs build passes;
  `git diff --check` passes. Checkpoint round trips and end-to-end unit training
  are included in the passing suites.
- This final log update changes verification notes only. Any CI rerun triggered
  by it is separate from the successfully verified code revision above.
- #46 remains open for independent context roles, concurrent interventions,
  repertoire conditioning, remaining source/serving/assay gaps and scientific
  validation. No full-corpus experiment or model-quality claim was made.

## PR #47 independent review — 2026-09-07

Review specification: inspect head `1535b5a` against its main base, following
changed values from collation through model outputs, losses, held-out extraction,
and prediction. Check the authoritative contract against implemented behavior.
Treat the checkpoint break and explicitly deferred #46 work as accepted scope.
Report only actionable defects with affected paths and reproducible evidence;
leave production source unchanged during this review.

- [x] Verify head/base and current CI; read guidance and relevant lessons.
- [x] Trace encoder/context and CD4 routing, response selectors and censoring.
- [x] Trace row/MIL/predictor boundary flags and public entrypoint compatibility.
- [x] Run focused regression checks and reproduce any candidate defects.
- [x] Record findings, verification evidence, and review limitations.

Review results: no actionable regression identified in the bounded PR diff.
Remote main remains `2560ef51d0d69735e73bb72286f7acbe22b4488f`, and the
reviewed remote/local head remains `1535b5a208b2ab59b70b83d850b1f0a7e1959537`.
Read the changed production paths, their callers and the authoritative contract.
Verified downstream host isolation, distinct CD4/CD8 readouts, shared selected
response extraction, source qualifiers, and row/MIL/prediction flag forwarding.

Independent verification: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -q
tests/test_model_io_routing.py tests/test_many_output_contract.py
tests/test_holdout_eval.py tests/test_holdout_train_eval_parity.py
tests/test_predict_cli.py tests/test_heads.py tests/test_docs_match_code.py
tests/test_gradient_coverage.py` — **140 passed in 13.51 seconds**.
`git diff --check` passes. No production source or test changes were made.
At the last CI check, both docs jobs passed and both lint/test jobs were still
running on the notes-only head. This review did not rerun the full local suite,
launch a scientific experiment, or validate deferred #46 capabilities. Review
notes are local only; no GitHub review, comment, merge, or push was submitted.

## Output supervision and prediction-quality audit — 2026-09-07

Specification: audit PR #47 head and the canonical real-data trainer to determine
what is emitted, what is supervised, and what predictive quality has actually
been demonstrated. Produce a durable evidence report and file concrete GitHub
issues, linked to #46/#47 and existing related issues. This task audits code,
unit diagnostics and existing data/run artifacts; it does not commission a new
training experiment. Distinguish observed facts, historical measurements and
unmeasured coverage explicitly.

Output coverage scope: enumerate canonical outputs and aliases; map assay and
biological outputs to targets, source adapters, transforms/qualifiers, masks,
loss weights and row/MIL paths. Check per-column support and gradient-test
coverage, source/mode exclusions, synthetic versus real labels, and whether
current support gates can detect unsupported tracks. Use existing reproducible
corpus reports where available without presenting older counts as current.

Prediction-quality scope: audit selected-checkpoint reconstruction, train/val/test
contracts, per-example extraction, panel/MIL/diagnostic coverage, target units,
metrics and probe ground-truth provenance. Inspect recent registered real-data
runs for loss curves, known-example fits, held-out quality and compatibility
with the new encoder. Define separate fitting and generalization acceptance
criteria, avoiding ungrounded global pass thresholds across heterogeneous tasks.

- [x] Inspect existing issues, source contracts and recent registered evidence.
- [x] Build an evidence-backed output/supervision matrix and identify gaps.
- [x] Audit evaluation and known-example paths; assess existing quality evidence.
- [x] Verify concrete gaps with focused diagnostics/tests or artifact checks.
- [x] Write detailed issues with pinned evidence, scope and acceptance criteria;
      publish them and verify the resulting bodies/links.
- [x] Record final findings, issue URLs, verification and remaining uncertainty.

Review results: the detailed report and reproducible code diagnostics are in
`tasks/audits/2026-09-07_output-quality/README.md`. Inventory: 31 canonical
loss tasks, 172 tensor paths / 144 tensor objects in the inspected expanded
configuration, including aliases and diagnostics. These are implementation
counts, not an endpoint or biological-validation count.

Published and read back all six issue titles/bodies/open states:

- #48 https://github.com/pirl-unc/presto/issues/48 — complete per-column/source/split supervision census and gates.
- #49 https://github.com/pirl-unc/presto/issues/49 — merged binding adapter loses observed assay metadata.
- #50 https://github.com/pirl-unc/presto/issues/50 — T-cell MIL has no selected assay-panel response loss.
- #51 https://github.com/pirl-unc/presto/issues/51 — held-out bag/panel/vector extraction and identity gaps.
- #52 https://github.com/pirl-unc/presto/issues/52 — average precision depends on row order within tied scores.
- #53 https://github.com/pirl-unc/presto/issues/53 — fresh compatible real-data fitting and validation/test baseline, with the preceding measurement prerequisites.

Verification: 136 focused tests passed in 12.52 seconds across support,
gradients, holdout collection/parity, I/O routing, training loss/MIL and collation;
two existing scheduler deprecation warnings. Deterministic fixtures reproduced
all reported defects without an optimizer step. Pinned Ruff 0.16.0 format/lint
and `git diff --check` pass. All four PR #47 checks now succeed on `1535b5a`.
Production code/tests remain unchanged; no new GPU or predictive experiment
was launched. Historical corpus counts and old-encoder results are explicitly
distinguished from the unmeasured current full-corpus coverage and quality.

User's runplz follow-up: confirmed PR #167 merged and 4.4.4 published. Local
editable runtime reports 4.4.4 but distribution metadata reports 3.24.31.
Useful for orchestration; existing runplz #165 tracks long detached Modal runs
and later collection. Large artifacts need a Volume under the return-archive
limit. No duplicate runplz issue, package modification or provider job.

## Merge #47 and begin audit repair PR series — 2026-09-07

Specification: merge the reviewed, green #47 head, inspect existing release and
deployment configuration, and begin a reviewable series addressing #48–#53.
Preserve the uncommitted audit evidence. New follow-up PRs target merged main
unless an explicit implementation dependency requires stacking; do not merge
the new repair PRs under the authorization to merge #47.

Initial independent repairs:

1. #52: compute average precision at distinct score thresholds, preserve
   absent-class behavior, validate with tied/untied reference cases and
   permutation tests, and audit available archived prediction dumps without
   rewriting historical results silently. Include estimator provenance and
   metric deltas for affected artifacts.
2. #49: preserve observed binding assay descriptors through merged ingestion,
   verify source-to-selected-column/gradient routing, measure affected source
   rows and selector support on the available real corpus, and audit analogous
   kinetic/stability descriptor handling. Keep quantitative-family semantics
   and fixed model inputs unchanged.

Subsequent shared design: #48/#50/#51 should share effective supervision
resolution (row/bag/column identity, target, qualifier and aggregation) so
coverage, T-cell bag-panel objectives and held-out extraction cannot drift.
#53 follows the measurement repairs with a separately registered fresh real-data
training experiment. Starting this series does not imply these later issues
are already complete or a trained model is deployable.

Verification: regression tests targeted to each repair, pinned lint/format,
required CI on the published PRs, verified PR bodies/base/head and clear issue
closure scope. Read deployment configuration before any release; if none is
configured, document that finding instead of inventing a service or package
release.

- [x] Merge #47 at the verified head and verify merged main.
- [x] Inspect and perform any configured deployment applicable to #47.
- [ ] Preserve audit evidence and publish the #52 repair with validation.
- [ ] Publish the #49 repair with source/selector evidence and validation.
- [ ] Record the shared follow-up design for #48/#50/#51 and #53 prerequisites.
- [ ] Verify CI and record PR links, results and remaining work.

Review results: pending.

Merge/deployment: #47 merged as `b2e939e9d4baa6c67dfda34dd55199080d725f87`
at 2026-09-07 18:48:50 UTC. No configured deployment/release workflow, Pages,
release history or GitHub deployment exists; CI builds docs without publishing.

#52 repair: six regression assertions failed on the old implementation;
all 50 holdout/parity tests pass after threshold-group AP and artifact estimator
metadata. Local sklearn 1.5.2 cross-check: 500 arrays, max error 3.33e-16.
Registered archive correction considered 301 CSVs, selected 39 canonical files,
reproduced all 1,123 comparable archived AP values, and reissued 738 changed
metrics in 36 summaries. No other summary values changed; production code was
frozen at `93a9c7b` for that audit. Full report is in the registered experiment.
An additional 65 canonical real-data trainer tests pass (115 focused tests
total). Full pinned lint/format and strict docs build pass. The first format
check found two audit Markdown code blocks; formatting those blocks resolved
the gate without changing the published issue semantics.

## Preserve quantitative assay metadata (#49) — 2026-09-07

Specification: second independent repair PR, based directly on merged main
`b2e939e`. PR #54 separately repairs #52. Preserve `assay_type` and
`assay_method` from merged TSV binding rows, plus the existing binding culture
fields. Apply the same preservation to kinetic and stability records, retaining
their value-type fallback when observed assay type is absent.

The existing collator owns descriptor categorization and target selection.
Preserving observed type may correctly change a family selector that previously
fell back to value_type; do not invent a new categorization policy or silently
discard conflicting descriptors. Values, units, qualifiers, sampling and model
forward inputs retain their existing contracts. Kinetic/stability descriptors
are preserved without adding affinity-panel losses to those rows.

Verification:
- Tabular adapter tests cover five quantitative families, missing descriptors,
  non-default/conflicting type descriptors and cultures.
- Trace real record fields through PrestoDataset and binding_context selectors.
- Prove the selected preparation/readout embedding rows receive gradient while
  assay metadata does not enter model inputs or change fixed forward outputs.
- Register a source audit with source hash, before/after row/selector counts,
  missingness, unchanged numeric-record fingerprints and capped sample evidence.
- Run relevant ingestion, collation, loss/routing and regression suites; publish
  the PR and verify required CI. Keep current full-corpus/split support and
  predictive quality claims in #48/#53.

- [x] Implement and verify metadata preservation and gradient routing.
- [x] Complete registered real-source before/after audit.
- [x] Publish PR and verify its base/head/body; track full CI on the linked PR.
- [x] Document the shared #48/#50/#51 supervision design and #53 dependencies.

Review results: PR #55 is open and ready for review against main, independent
of PR #54. Both PR bases/heads/bodies were read back and verified. #54's full
CI is green; #55's lint/docs pass and its full suites were running at this
notes update. Final check results are recorded on the PR checks and body.

The metadata repair passes 184 focused tests (including 12 new adapter/routing
tests), pinned full lint/format and strict docs build. Seven adapter assertions
failed on the base before the fix. Registered source audit:
`experiments/2026-09-07_1908_codex_binding-metadata-preservation/README.md`.
Actual before/after loader passes preserve all non-descriptor fingerprints,
row counts and funnel stats. Method metadata is recovered for 249,292 binding,
12,259 stability and 106 kinetic records; all had been lost before. The real
473 nM EVMPVSMAK/A*03:01 example reaches its recorded output selectors.
Counts are before curation/splitting and make no adequacy or quality claim.

Shared next-group design is in `tasks/specs/2026-09-07_shared-supervision.md`:
effective observation/target/prediction resolution should serve loss, support
and export, with common T-cell bag-panel aggregation and correct CE/vector
identity. #48/#50/#51 and fresh-training #53 remain open.

Published repair PRs:

- #54 https://github.com/pirl-unc/presto/pull/54 — fixes #52, head `ace85eb`.
- #55 https://github.com/pirl-unc/presto/pull/55 — fixes #49, production `ddc0644`.

Both production changes together passed 234 focused tests in isolated checkout
`81face3`, with imports explicitly verified to originate in that checkout.
No new training or inference service was launched. #47 was merged as `b2e939e`
and its main-branch CI passed; no deployment/release/service is configured.

## Independent review against main — 2026-09-07

Scope: inspect the complete proposed diff against merge base
`b2e939e9d4baa6c67dfda34dd55199080d725f87`, without implementing fixes.
Trace quantitative assay metadata through ingestion, dataset construction,
collation and supervision; inspect the audit's reproducibility contract.
Only report introduced, actionable defects supported by concrete affected
paths, with applicable repository-rule references where they materially apply.

- [x] Inspect all changed source, tests and audit artifacts against the base.
- [x] Trace affected consumers and verify candidate regressions with focused tests.
- [x] Deduplicate and prioritize findings; record verification and final verdict.

### Review results

No actionable introduced defects found. The 191 ingestion/collation/model-I/O
checks and 65 loss/gradient/assay checks passed (256 total; one upstream PyTorch
warning). Tests used the shared Python environment after the repository-local
venv lacked tqdm; imports were verified to resolve this checkout. Full regression
and the full-source audit were not rerun.

Verified all recorded production/source hashes, before/after loader ASTs against
the supplied merge base/current source, analyzer snapshot equality, and stored
JSON count/fingerprint/delta invariants. `git diff --check` passed. Ruff could not
run: the installed shared version is 0.15.21 versus the required 0.16.0, and the
repository-local venv has no Ruff executable. No code fixes or scientific
experiments were made; only this review plan/result note was added.

## Merge #54/#55 and continue the repair series — 2026-09-07

Specification: merge both reviewed, green PRs, preserving the local independent
review note. Merge #54 first, integrate its main revision into #55 if shared
task/experiment logs conflict, preserve both append-only records and verify
production-code parity before merging #55. Recheck configured deployment and
perform only an existing applicable release/deployment step.

Then continue with the next concrete shared-supervision PR for #48/#50/#51.
Inspect MIL loss and held-out extraction before fixing the scope; use one
effective bag observation/prediction definition for loss and export, including
selected T-cell response columns. Preserve fixed predictive inputs, qualifiers,
boundary flags, source identity and current loss semantics unless a deliberate
tested repair changes them. Keep uncompleted issue criteria explicitly open.

- [x] Merge #54 and integrate main into #55 while preserving both audit records.
- [x] Verify and merge #55; check deployment configuration and merged state.
- [x] Inspect shared supervision paths and write the next implementation spec.
- [x] Implement the next PR with meaningful behavioral regression tests.
- [x] Publish against merged main; maintain verification receipts in PR #56.

Review results: #54 merged as `922efb8`; #55 as `a711121`. Integration passed
234 focused tests and Ruff 0.16.0 lint/format. Both appended audit records are
preserved. No deployment exists (CI only; no GitHub deployments).

### Next PR specification: shared MIL observations

Baseline: `a711121`, branch `codex/shared-mil-supervision`. Scope: implement
the bag portion of #50/#51 with a reusable target view for #48. The real-data
coverage census, CE/vector and binding/excision panel export remain open.

- Extract channel materialization, slicing and forwarding into `training/mil.py`,
  keeping trainer compatibility imports. Define scalar and six selected T-cell
  panel bag tasks there. Resolve labels, selectors, masks and support without a
  model; reject malformed memberships or inconsistent selectors within a bag.
- Preserve source-row positions explicitly through collation/device transfer.
  Class-split elution bags retain separate bag IDs and the original source row;
  duplicate sample strings must never cause lineage to be assigned by guessing.
- Gather a fixed observed panel column per instance, aggregate Noisy-OR in
  float32 log space, and use the same effective prediction for loss and export.
  Unknown selectors have zero support. Keep scalar proxy/alias weights and
  row masks unchanged. New bag panel objectives have explicit weight 1, separate
  from row objectives (as existing scalar T-cell MIL objectives already are).
- Preserve bag-aware training sampling and sparsity/contrastive semantics.
  Evaluate complete bags in deterministic forward chunks, accumulating bag
  sufficient statistics so full panel/attention outputs need not be retained.
  The training instance cap must not control final selected-checkpoint metrics.
- Export bag observations with source lineage, bag identity, original/evaluated
  counts, selector index/name, output path and per-observation BCE. Reconcile
  exported bag counts with target-view support. Never substitute a row prediction
  for an active elution bag or silently drop an active supported bag head.
- Verify positive/negative and unequal bags, mixed row/bag batches, unknown and
  multiple selectors, selected/unselected gradients, capping/boundaries/lineage,
  exact 0.5 + 0.5 -> 0.75 parity and full/chunked equivalence. Reconstruct bag
  task loss from exported rows. Run affected tests plus pinned lint/format and
  full CI before reporting the next PR ready.
- Consume the same bag target views in split-support audits. Add a separately
  named MIL census with zero-support columns, selected/unknown counts, response
  balance, instance totals and source counts; mark the ms alias. Preserve the
  legacy row-mask table until #48 replaces its broader endpoint/gate semantics.

### Implementation review

Shared target/prediction resolution now serves training, support and export.
Seventeen new behavioral regressions cover selected gradients on the actual
model, all six axes, unknown selectors, response balance, duplicate source IDs,
class-split bags, cap-independent final loss, complete/chunked equivalence and
per-bag loss reconstruction. The affected suite passed 252 tests; full lint and
format with Ruff 0.16.0 and strict docs build passed. Final full-suite and CI
receipts are maintained in [PR #56](https://github.com/pirl-unc/presto/pull/56).
Both merged main revisions completed CI successfully.

Before/after verification against `a711121` used the same actual d32/l2/h4 model
and two unequal class-I elution bags, with sparsity and contrastive terms enabled.
For uncapped and two-instance-capped forwards, every existing task loss and
every parameter gradient matched exactly (maximum absolute delta 0). This is
a code-parity diagnostic, not a training-quality experiment. Production change:
`31e907c`; the PR is based directly on merged main `a711121`.

The real-data bag census and remaining #48/#50/#51 acceptance criteria stay
open. No fresh training or deployment was performed. There is no configured
deployment in this repository.

## Independent review against main — 2026-09-07

Scope: review the proposed diff against `a7111210ce660f78fdc1eb87d2e768aabe138046`
without implementing fixes. Trace shared MIL target/prediction resolution through
training, support counting, collation and held-out artifacts; compare old/new
behavior and verify candidate defects with focused tests or minimal diagnostics.
Exclude pre-existing issues and intentional scope changes, and attribute any
repository-specific findings to the applicable instruction lines.

- [x] Read root/scoped guidance and relevant lessons; inventory the diff.
- [x] Inspect each changed production path and its consumers/tests.
- [x] Run focused verification and resolve potential regressions.
- [x] Record review results and return prioritized actionable findings as JSON.

### Review results

No actionable introduced defects found. The affected MIL/export/support suite
passed 116 tests; trainer, collator, invariant and end-to-end integration passed
118 tests (234 total). Tests ran with the existing shared Python environment;
the repository-local venv does not contain pytest. Direct base/current loss and
parameter-gradient parity was exact for unequal elution bags with sparsity and
contrastive regularization, both uncapped and capped at two instances. Mixed
sequence lengths, classes and boundary inputs agreed between full and one-instance
chunked forwards for both latent topologies (maximum probability delta 5.96e-8).
`git diff --check` passed. Pinned Ruff was not run: the available version is
0.15.21 rather than the required 0.16.0. No production/test source was changed;
only this review plan/results note was added. No scientific experiment or GPU
validation was performed.

## Autonomous output-quality repair series — 2026-09-07

Objective: create, review, verify and merge a sequence of PRs addressing the
remaining #48+ output-coverage and real-data quality issues. #49/#52 are merged;
#56 supplies shared MIL supervision. Preserve the independent #56 review above.
No user approval is required between reviewed, verified PRs in this series.
Broader schema #46 and historical source-mapping #34/#44 remain outside this
specific #48+ repair series unless a verified dependency requires a scoped fix.

- [x] Finish row/vector/categorical/panel observation coverage for #51 using
      shared executable supervision, review the PR against main, verify and merge.
- [ ] Complete declared endpoint/column/source/split coverage and prospective
      gates for #48; run the registered real-source census, also closing #50's
      outstanding source-observation counts. Review, verify and merge.
- [ ] Register and execute #53's fresh real-data fitting and held-out evaluation
      with complete reproducibility, metrics and prediction artifacts. Address
      diagnosed implementation defects through reviewed PRs; preserve honest
      performance findings. Merge the evidence and close satisfied criteria.
- [ ] Audit each issue's actual acceptance evidence before final closure; leave
      the goal active while any required implementation or validation is missing.

### Next implementation specification — row/panel observation coverage

Baseline `9edf237`, branch `codex/row-supervision-exports`. Extract the existing
TaskLossSpec, registry and pure target/mask/qualifier/prediction/loss resolvers to
`training/supervision.py`, retaining trainer compatibility imports and the
existing uncertainty-weight parameter ordering. Add explicit panel specs for
binding assay type/preparation/geometry/readout and excision APM/stimulus.
Preserve the existing mean-across-axes reduction, group weights, censor policy,
unknown-reference binding/excision supervision and output-side descriptors.

Resolved target views must be model-independent and carry source-row positions,
component or selector identity, raw/collated/transformed targets, masks,
qualifiers and units. Preserve original quantitative values before collation
transforms rather than reconstructing a clipped source value. Resolve CE as one
observation with a class vector, and vector BCE as named components with repeated
source identity. Reject incompatible active shapes or selectors descriptively.
Preserve #56's complete MIL observations and training sampling semantics.

Training, split-support counting and export must consume the shared definition.
The support report must enumerate zero support and distinguish aggregate loss
groups from independently selected output columns and aliases. The broader
source-kind/manifest/adequacy gates remain the following #48 PR, not a claim that
nonzero support is sufficient.

Held-out records must include categorical class identities/probabilities,
vector component names, selected panel column names, raw/transformed target and
units/qualifier, source lineage, per-observation loss and its reduction weight.
Check exported counts and reconstruct per-task loss under the canonical batch
reduction. Preserve enough batch loss/weight/regularizer information to compare
with selected-checkpoint evaluation. Missing/malformed expected artifacts must
fail closure while preserving the checkpoint and original error.

Verification: mixed row/bag batches, unequal bags, positive/negative/graded and
masked observations, every categorical auxiliary, multiple vector samples,
censored quantitative panels, explicit unknown selectors and zero support.
Compare prior and new losses/gradients for unchanged objectives, and reconstruct
losses from dumps. Run affected regression, pinned Ruff and strict docs, review
the complete diff separately, then publish/merge only with verified checks.
Track final check receipts in the PR to avoid repeated notes-only CI commits.

- [x] Inspect current main, open issues, scoped guidance and lessons.
- [x] Write the shared observation specification before code changes.
- [x] Implement shared row/panel target and prediction resolution.
- [x] Integrate complete export, support counting and loss reconciliation.
- [x] Verify behavioral parity and targeted failures; review the final diff.
- [x] Publish, verify CI, merge and proceed to the next repair.

### Row/panel implementation review — 2026-09-08

Training, support counting and held-out export share observation definitions.
Source numeric values retain their original precision on the host; half-life
records are hours and targets are log10(minutes), as the loaders and existing
collator regression establish. This is metadata clarification, not a change to
the half-life objective. CSV records preserve class vectors, named components,
selected columns and lineage; the written CSV is read back to reconstruct losses
and reconcile counts, task weights and regularizers with canonical evaluation.
Zero-support and absent optional columns remain explicit in support summaries.

Review against `9edf237` compared the same actual d32/l1/h4 model on row-only and
mixed row/bag batches under task-mean and sample-weighted aggregation. All 27
task/regularization losses, total loss and every parameter gradient matched
exactly (maximum absolute delta 0). This is a code-parity diagnostic, not a
training-quality experiment. The targeted observation suite initially passed
12 tests and the existing affected suite passed 89; subsequent precision,
device-transfer and malformed-observation checks are included in final testing.

The first full local attempt completed 969 passing tests and one skip, with
three failures in tests inspecting the removed inline panel implementation.
The run was interrupted after 30 minutes to replace those tests with direct
behavioral assertions covering all four binding axes and exact/left/right
censoring. Final affected-suite and full CI receipts belong in the PR before
merge. Pinned Ruff lint/format and the strict docs build passed before those
last test/precision refinements and are rerun on the published revision.

The source-mapping/context scope stays unchanged. #48's prospective endpoint
manifest and real-source census, #50's real bag incidence and #53's trained
validation/test baseline remain later PRs. No training experiment or deployment
was performed; the repository has CI but no configured deployment.

### Next specification — declared endpoint coverage and prospective gates (#48)

The preceding goal turn made concrete progress by publishing PR #57 at
`3221473`; its 220 affected tests and final pinned lint/format/docs pass. Full
GitHub CI is currently live. Merge it only after final revision checks pass;
then create the coverage branch directly from merged main. This specification
is prepared while CI runs and does not change the reviewed production revision.

1. Build an executable endpoint contract from the shared row/panel and MIL task
   specs. Canonicalize public aliases and probability/logit views; retain a
   separate objective list with existing multiplicity and weights. Describe
   output shape/columns/classes, units/transforms, selectors, masks/qualifiers,
   admissible source families, direct/proxy/auxiliary/diagnostic roles and
   supported model configurations. Explicitly classify published quantities
   without direct labels; tensor existence or indirect gradient is not support.
   Validate emitted outputs against that declaration for supported topologies,
   affinity residual/grouping modes and other declared output variants.
2. Count effective observations per canonical endpoint/column and split from
   the same target views, including zero-support entries. Separate source rows,
   effective observations, unique source observations, peptides and alleles.
   Retain class/species/context, exact/censored and positive/negative/graded
   counts, stratified by raw source and each generated-label family. Aliases and
   duplicated KD objectives must not inflate unique observation counts. Use
   disk-backed exact distinct counting for large corpora rather than multiplying
   in-memory Python string sets across every output. Preserve existing audit
   fingerprints and legacy tables as explicitly separate compatibility views.
3. Trace source roles through the actual loader fields, not source-name guesses
   alone. Preserve target-specific provenance where construction loses it:
   bulk-MS wrong-enzyme negatives currently share `bulk_proteomics` with observed
   rows and lose `observed=False` on conversion to PrestoSample. Depth-derived
   detectability is an ordinal proxy; it is not a measured intrinsic probability.
   Keep measured binding family, generic-KD proxy, organism-derived foreignness,
   elution/presentation proxies and T-cell/recognition claims separate. Unknown
   provenance must stay unknown and cannot satisfy direct-measurement gates.
4. Add a versioned prospective supported-endpoint manifest with explicit
   canonical columns, required splits, allowed evidence roles/source families,
   model/source contract, and minimum observations/distinct peptides/response
   balance or exact-value support. Reject unknown endpoints, aliases used as
   independent claims, missing splits and incompatible configurations. Report
   every undeclared/underpowered endpoint with its reason. Exploratory runs may
   produce a complete unsupported report; quality claims require a validated
   manifest frozen before fitting. Do not infer thresholds from a completed
   run or treat a default count of one as evidence of adequacy. Wire CLI/config
   defaults, preflight and persisted run metadata together.
5. Add per-column output-gradient and parameter-row update observations for
   real training batches. Record initialization, trainability/frozen stages,
   selected label support, gradient observations and actual optimizer changes
   separately. A shared tensor gradient or decay-only update must not establish
   a column's direct supervision. Explicitly represent fixed rule quantities,
   shared readouts and output columns without a dedicated parameter row. Keep
   the tracker optional outside audit/quality runs and preserve optimization.
6. Verify the ELISPOT-positive/ICS-negative gate counterexample, all-zero columns,
   aliases/multiple objectives, measured versus every generated family,
   row/bag/vector/CE cases, censoring, distinct counts and split determinism.
   Exercise default merged, exclusive Hitlist and opt-in bulk-MS construction
   while competing inputs exist. Test frozen/zero-init/unused/indirect parameter
   cases and both supported topologies. Review the complete diff and require
   final CI before merge.

The implementation PR supplies the complete contract, census and gating/tracking
infrastructure. A following registered evidence PR runs the real-source census
and per-column update audit on those paths, also fulfilling #50's remaining
incidence requirement. #48 stays open until that evidence is verified. #53 then
uses the frozen supported subset for a real-data fitting check and adequate
held-out baseline; no all-output quality claim is inferred from the gates.

- [x] Merge #57 after verified CI and review closure.
- [x] Implement endpoint/source declaration, exact census and prospective gates.
- [x] Integrate per-column gradient/update evidence and verify all source paths.
- [x] Review, publish and merge the coverage implementation.
- [ ] Register, execute and close the real-source coverage/gradient evidence PR.

PR #57 merged as `0e09976cfe01efedaeb8ac35c9a52990358665cb`, with its tree
identical to reviewed `3221473`. PR CI 34267130967 passed 1,852 tests (3 skipped),
including all new observation tests; branch CI 34267087345 also passed. #51 is
closed. The current implementation branch is `codex/declared-output-coverage`,
based directly on merged main. No deployment is configured (zero GitHub
deployments). Detailed real-source census planning is in
`experiments/agents/codex/plans/2026-09-08_output-coverage-census.md`.

### Coverage implementation checkpoint — foundation verified

- [x] Declare public quantities and conditional aliases against the 48 existing
  row and bag objectives, preserving their groups, base weights and reductions.
- [x] Preserve typed record provenance through sample construction, including
  bulk observed/generated labels and organism-derived foreignness. Keep these
  fields outside model inputs and existing sampler grouping.
- [x] Implement a SQLite census with exact distinct counts, source/role strata,
  selected columns, CE class incidence, censor/response counts and global zeros.
- [x] Implement explicit prospective claim evaluation, including per-column
  unique response balance, missing-split rejection and alias-claim rejection.
- [x] Integrate census/manifest persistence with canonical CLI/defaults and
  preflight, freezing the declaration before source loading.
- [x] Implement per-column gradient and dedicated parameter-row update tracking.
- [x] Exercise actual merged/Hitlist/bulk source selection paths, with competing
  merged/raw files present and full dataset/split/collation/census construction.
- [x] Complete review/full CI before merging the implementation PR.

Verification at this checkpoint: `pytest -q tests/test_output_coverage.py
tests/test_data_support.py tests/test_bulk_ms_ingest.py --tb=short` passed **76
tests in 5.14s**. The new tests cover 32 actual model configurations (both
topologies, eight affinity residual modes and both KD grouping modes), plus
alternate encoding/direct readout/multiple core lengths. Pinned Ruff 0.16.0
lint and `git diff --check` passed. No real-data experiment has run, no PR has
been opened for this branch, and #48 remains open.

Review details to preserve during integration:

- The repeated `ms` objective is on the MIL path; there is no `row:ms` loss
  specification. The first test run mistakenly referenced that nonexistent row
  objective after successfully validating each model's output declaration; the
  assertion now checks `mil:ms` against `mil:elution`.
- With multiple core-window lengths, projected `core_start_prob` is not generally
  `softmax(core_start_logit)`. It is explicitly declared as a separate derived
  quantity, with only `core_start_probs` as its identity alias.
- New evidence metadata has its own census hash. Legacy sample/input hashes
  deliberately exclude those two new metadata fields, and a regression test
  proves metadata changes do not alter the established input fingerprints.
- Counts distinguish constructed training rows from traceable original source
  rows. Missing original identities stay visible as untraceable; sample IDs are
  only fallback observation keys. The bulk adapter currently has no original
  evidence-row identifiers, so a later real census must not report its fallback
  sample identities as proven original observations.
- Keep distinct allele counting inside SQLite; do not materialize repeated
  allele-frequency dictionaries for every endpoint/source/column in JSON.
- `bulk_ms.load_bulk_ms_records(protein_sequences=...)` currently records the
  argument but does not generate in-silico detectability negatives. The existing
  availability statistic must not be used as evidence that such labels exist.
- Remaining review hardening includes exact allowed source-family declarations,
  strict malformed-manifest tests, and explicit provenance for future bulk
  unobserved candidate types beyond the currently implemented wrong-enzyme
  generator. These are not grounds for claiming the infrastructure complete.

### Coverage implementation checkpoint — integrated preflight and updates

Canonical preflight now collates once for legacy support and exact coverage,
persists both reports before enforcing the prospective manifest, and leaves
failed/invalid declarations inspectable. CLI/config defaults preserve all new
flags and output variants. Model construction uses the same declared variants.
Tracking observes actual optimizer hooks and does not add a backward pass or
replace gradients. It distinguishes fixed, frozen, zero-initialized, unused and
shared parameters; host provenance survives device transfer outside model inputs.

The source-path/manifest/bulk ingest suite passed **44 tests in 8.53s**. It uses
actual merged TSV parsing, dataset construction, splitting, collation and census;
external Hitlist records/frames and exact MHC resolution are deterministic
fixtures. All four primary-source/bulk combinations pass despite competing
files. Hitlist-only support contains no T-cell rows. Bulk loader statistics now
persist in the data funnel, and generated controls preserve explicit provenance
without changing sampler grouping. Unknown unobserved candidate origins remain
unknown. The accepted protein-sequence argument no longer falsely reports that
detectability negatives were produced.

The preceding integration run passed all eight exact loss/model-update/optimizer
state parity comparisons across both topologies, both loss aggregation modes and
ordinary training versus PCGrad. The remaining one of 117 tests failed only on
the test fixture's tuple-versus-JSON-list comparison, which is fixed and now
passes. Final verification adds uncertainty-weighted parity and actual parameter
mapping validation across all 32 declared topology/residual/grouping combinations.
Pinned lint, focused regressions, docs, complete diff review and full CI remain
required before merge. No real-data experiment has run and #48/#50/#53 remain open.

### Coverage implementation review — ready for PR CI

Reviewed the complete implementation against merged main `0e09976`, including
source conversion, canonical/alias counting, exact claim intersections, unchanged
loss ordering and optimizer hooks. New evidence fields are appended to public
data classes to preserve positional constructor compatibility. The default model
options still match the previous constructor defaults. No source mixture, label
value, loss weight, model equation or sampler grouping is changed by the audit.

Final affected regression suite: **309 tests passed in 68.79s**. All 12 exact
comparisons (two topologies × two aggregation modes × ordinary, uncertainty-
weighted and PCGrad training) preserve losses, every model/uncertainty parameter
and optimizer state. Actual output and parameter-row declarations validate for
all 32 topology/residual/grouping combinations. A subsequent **81-test suite
passed in 12.01s** after the constructor compatibility refinement and final
runner test. That test supplies a frozen manifest to the actual unified trainer,
runs one fixture batch, verifies automatic tracking/checkpoint creation, and
checks validation/test prediction and loss-ledger exports. This is integration
verification, not the registered real-data fitting/quality experiment.

Repository-wide Ruff 0.16.0 lint and format (247 Python files), strict MkDocs
build and `git diff --check` pass. The implementation is ready to publish for
full CI. Remaining real-source census/update evidence and the fresh measured
training/held-out baseline are explicitly deferred to the following PRs; #48,
#50 and #53 remain open until their evidence is verified.

### PR #58 closure and next PR specification

PR #58, **Declare output supervision coverage and gate training claims**, merged
on 2026-09-09 as `d9a666a07085289b168105089d29dd4e675add61`. Its tree is identical
to reviewed head `a6c13754491090362b2318a29257fd5e942e68b5`. Both branch CI
34295809181 and PR CI 34297818764 passed lint/tests and docs, and a review receipt
is posted on the PR. No deployment is configured. The next branch,
`codex/real-source-output-evidence`, is based directly on merged main.

The next PR follows the detailed plan in
`experiments/agents/codex/plans/2026-09-08_output-coverage-census.md` and must
include registered real-source evidence, not just launcher infrastructure:

- [ ] Freeze source files, curation/dependency versions, git state, complete
  invocation, explicit caps/seeds/augmentation/split contract and actual hardware
  in one timestamped experiment directory before running.
- [ ] Census uncapped measured and effective augmented populations on default
  merged, exclusive Hitlist and opt-in bulk paths. Preserve source identities,
  direct/proxy/generated evidence, all selected columns, zeros and #50's T-cell
  row/pathway-bag incidence.
- [ ] Freeze a deterministic real-training subset and bounded gradient/update
  conditions before optimization, including initialization/frozen/unused-column
  controls and both topologies. Keep eligibility and predictive quality separate.
- [ ] File confirmed upstream data/curation problems in `pirl-unc/hitlist`, as
  explicitly requested by the user. Search existing issues first; add new
  reproducible evidence to an existing issue for the same defect. Include source
  versions/IDs, expected versus observed behavior, impact counts and a minimal
  reproducer, then link the upstream issue from this audit/PR. Do not silently
  repair a shared cache or claim a Presto adapter bug belongs to Hitlist.
- [ ] Close out available counts, metrics, artifacts and failures in the README
  and canonical experiment log; identify the supported subset prospectively for
  #53. Review and merge the evidence PR only after its artifacts reconcile.

Upstream triage already found existing Hitlist issue #444: the curated
`exclude_from_ms` flag was reported to have no reader, allowing non-elution
studies into the MS corpus. This is an existing upstream report, not an
independently measured finding from the new census. Verify its impact on the
actual frozen input before interpreting elution supervision; do not create a
duplicate issue or silently change the corpus. Bulk candidate generation is
already tracked upstream in #361. No new real-source experiment has launched.

### Real-source inventory checkpoint and revised next-PR order

The registered inventory now completed at clean `aada2b1`, in 38.804 seconds,
with an isolated pinned release environment and immutable file/curation hashes.
It reproduces Hitlist #444's 40,355 excluded observation rows. The uncapped actual
merged loader emits 496,976 elution records from the complete MS-excluded-study
subset and loses existing PMID lineage on every emitted modality. These findings
change the dependency order: verify and fix the adapter before a full output
census or quality run. The original #48/#50/#53 evidence requirements remain.

- [x] Freeze and close the read-only source inventory, retaining the first failed
  launcher receipt and corrected successful receipt separately.
- [x] Reconcile every source-method trace bucket with the actual loader totals,
  without modifying the input corpus or repeating expensive full loads.
- [x] Publish reproducible evidence to existing Hitlist #444 and file distinct
  Presto issues for incorrect assay routing and dropped source lineage.
- [x] Write the production-fix specification after tracing explicit MS evidence,
  qualitative binding and unresolved assay cases; preserve units/censoring and
  avoid inventing numeric affinity targets for qualitative measurements.
- [ ] Implement/review the necessary adapter changes with focused semantic tests
  and registered before/after source conservation evidence before continuing the
  full census. Keep all unsupported/unknown evidence visible in audit counters.

Published upstream evidence:
https://github.com/pirl-unc/hitlist/issues/444#issuecomment-5601129610.
Presto #59 tracks assay misrouting; #60 tracks publication/observation lineage.
Next PR specification is `tasks/assay_routing_spec.md`; register a separate
full-source before/after family at `2026-09-09_1133_codex_assay-routing` and
finalize the supported descriptor vocabulary against its baseline. Correct
assay routing first, then preserve lineage, then resume the full census.

### Assay routing implementation checkpoint — Presto #59

The full-source baseline at clean `1c5d1ea` completed in 100.868 seconds and
reconciled all 3,423,737 rows before any production edit. The correction now
uses explicit controlled measurement labels, requires MS evidence on binding-
format presentation rows, and retains unsupported qualitative/structural/
equilibrium-association observations as distinct source buckets. Every skipped
training record has a mutually exclusive reason; the funnel exports that
partition without double-counting its compatibility aggregate. Canonical,
panel and focused binding selectors preserve fallback measurement identity.

The first affected regression suite passed 188 tests in 11.53 seconds. After
adding focused-selector and complete missing-label/context cases, another
198 tests passed in 5.82 seconds, including Hitlist adapter regressions and the
registered audit's pre-cap observation/restoration checks. Repository Ruff
0.16.0 lint and format passed (250 Python files). The after condition and strict
source/payload reconciliation remain required before PR review and CI.

### Assay routing review — registered before/after reconciliation passed

The after condition completed at clean `ce30bbe` in 98.096 seconds with unchanged
input/production hashes. Comparison at clean `e06cbaf` validates all 927 source
descriptor populations. All 2,702,233 accepted records in 798 unchanged groups
retain identical ordered payload hashes. The remaining 129 groups remove
564,509 incorrectly assigned targets; no new target is invented. All 564,739
unsupported/missing-label omissions reconcile, including 478 missing numeric
labels. Complete before/after counts, transition tables, source snapshots and
receipts are closed in the README and canonical experiment log.

Reviewed the production diff and its shared classifier consumers: canonical
loader, assay exports, cell-HLA joins and binding selectors. The two old elution
fixtures now explicitly declare their MS method; tests separately reject
presentation with no method. No model/loss changes, study blacklist, source
cache edits or MHC/split quality claims are part of this PR. Full CI and final
artifact verification remain the merge gate. Lineage #60 is next, with the full
#48/#50 census and #53 fresh training/held-out evidence still required afterward.

### PR #61 closure and next PR — merged publication lineage

PR #61 merged on 2026-09-09 as `8cebd17660b67c0e4908017e0de9fccf5b00c653`.
The merged tree is identical to reviewed head
`3c30d73b0d48b7dcb0a8842e6c46f5c1761f3ab2`. Both final-head CI runs (branch
34360660081 and PR 34360770090) passed lint/tests and docs. The earlier identical
production-code CI run 34360127179 passed **2,029 tests, 3 skipped**; its log is
preserved under the assay-routing raw-artifact root. Review is posted on the PR,
#59 is closed, and Presto has no deployment workflow.

Started `codex/merged-source-lineage` directly on merged main. The next PR's
specification is `tasks/merged_lineage_spec.md`: restore existing publication and
observation metadata through all seven canonical modalities and held-out
exports, without inventing original assay IDs or altering model inputs/labels.
The full-source before/after experiment must establish exact non-lineage payload
parity and metadata availability/mismatch counts. #48/#50/#53 remain open.

- [x] Merge and verify #61, then create the next branch from updated main.
- [x] Write the #60 implementation and verification specification before code.
- [x] Register the lineage experiment and capture its baseline.
- [x] Restore metadata through loader, samples, batches and held-out exports.
- [x] Verify source conservation, metadata recovery and unchanged model inputs.
- [x] Review, verify CI and merge #60's repair.
- [ ] Resume the coverage census after the additional #62 dependency.

The baseline ran at clean `15f2855` in 147.505 seconds and observed every one of
3,423,737 source rows / 2,702,233 supported typed records. Every available
publication field was dropped. The shared six-field metadata path is now
implemented; initial semantic and audit-hook checks passed 12 tests. Broader
regression checks and full-source after reconciliation remain required.

Additional triage reproduced and filed Presto #62: the panel and probe-bootstrap
binding selectors lose observed assay type/method and culture descriptors, while
canonical and focused loaders preserve them. This is a Presto adapter defect,
not an upstream Hitlist omission. Keep it separate from #60's metadata-only
repair; fix it before interpreting affected selected-column supervision.

### Merged lineage review — complete source reconciliation

After scan at clean `87ce95b` completed in 187.212 seconds. Comparison at clean
`859be29` (1.730 seconds) validates identical ordered non-lineage payloads for
all 2,702,233 accepted records, unchanged source metadata/populations, all skip
counts and cap statistics. Recovered 2,426,673 PMID values, 1,316 DOI values and
362,176 reference-text values exactly; there are zero dropped/invented/changed
values after repair. Original assay IDs remain absent in the current source.

Reviewed the shared metadata copier and all seven record/sample paths, binding
selectors, collator/device transfer, census identity gate and row/MIL exports.
New fields append to public dataclasses; publication-only rows retain legacy
sample IDs. No model/loss/target/split changes or curation bypass. Local suites
passed 434 affected regressions and 48 focused-probe/audit tests; Ruff passes.
Complete receipts, snapshots and comparison tables are closed in the experiment
README/canonical log. Full remote CI and exact-head PR review remain merge gates.

### Alternate binding selectors — Presto #62

Prepare in an isolated checkout of reviewed #63 while its CI runs. Publish the
next PR only after #63 merges and its tree is verified, with the next branch
based on main. Specification: `tasks/binding_selector_spec.md`.

- [x] Reproduce descriptor loss and file #62; write implementation/audit spec.
- [x] Register and run the exact real-source selector baseline.
- [x] Restore descriptors and verify all four loader paths and output selection.
- [x] Reconcile source populations/non-descriptor payloads and close artifacts.
- [x] Rebase onto verified merged main, review, run CI and merge.
- [ ] Resume #48/#50 census/update evidence and #53 predictive acceptance.

### PR #63 merged; selector baseline captured

Merged #63 as `48182ae`, verified identical to reviewed `2cce640`. Final branch/PR
CI passed; final PR log reports 2,039 passed and 3 skipped. #60 is closed and
Presto has no deployment workflow. The next isolated branch now bases directly
on this merged main. Baseline audit commit `e6d6b60` is preserved on remote
`codex/binding-selector-audit` before the branch rebase.

The selector baseline completed in 111.439 seconds: 23,210 panel constructions
before a one-record head cap, plus 1,000 selected bootstrap records. Every
record in both scopes loses observed assay type and method; culture fields are
absent in this real subset. Existing measurement fallbacks preserve affinity
family counts here, but all known method/preparation/geometry/readout selectors
become unknown. Culture preservation and conflicting labels require fixtures.

### Binding selector repair verified — #62

The eight-line repair passes 247 affected tests (21.46 seconds), after the new
regressions first demonstrated 10 failures / 12 passes on the old code. Actual
observed panel rows now receive gradients, with fixed predictions unchanged.
Ruff passes; four additional/overlapping audit checks pass, including negative
comparison controls.

After scan at clean `37a06cd` took 49.342 seconds. Comparison at clean `c6b0eeb`
(0.191 seconds) verifies identical selection/statistics, retained and constructed
non-descriptor payloads, source descriptors and dependency contracts. All 23,210
panel constructions and 1,000 selected bootstrap rows recover source type/method;
culture fields are absent in this real subset. After selected-column distributions
match the source exactly. This is a scoped ingestion result, not full-corpus
coverage or predictive quality. Full CI and final PR review remain required.

### Next PR — canonical real-source coverage evidence (#48/#50)

Specification: `tasks/canonical_coverage_evidence_spec.md`. The final PR #64 CI
test run passed 2,061 tests / 3 skipped; its duplicate branch run is still live.
The next branch starts at the reviewed head and will rebase onto verified merged
main before its first experiment. No new experiment or cloud compute has launched.

- [x] Inspect canonical preflight, full-corpus memory requirements and remote API.
- [x] Write the detailed source, hardware, instrumentation and verification spec.
- [x] Merge #64 after all final-head checks, verify tree/#62 closure, rebase.
- [x] Register the new census family and freeze arguments/environment/source data.
- [x] Implement and verify observational instrumentation; validate the remote SDK declaration.
- [ ] Run and reconcile the uncapped merged measured condition first.
- [ ] Complete separate source/augmentation census conditions and update diagnostics.
- [ ] Freeze prospective claims, close artifacts, review/CI/merge the evidence PR.
- [ ] Continue #53's fresh real-data fit and held-out predictive evaluation.

Image-build recovery after the approved upload:

- [x] Preserve the initial `37cbb17` build failure before data loading.
- [x] Derive source archive packages from the authoritative package manifest.
- [x] Isolate named retry receipts/outputs and reject reused or unsafe names.
- [x] Verify a wheel and canonical packaging checks in an isolated snapshot copy.
- [x] Launch `merged_measured --attempt package_manifest` and confirm its call state.
- [x] Stop and preserve its remote import failure before worker entry/data load.
- [x] Verify explicit SDK serialization in a fresh isolated interpreter.
- [x] Launch `merged_measured --attempt serialized_entry` and verify worker progress.

The live `d6a690a` worker passed frozen source/input/curation hash checks and
entered full merged-data loading. App `ap-PPrESGuLvIKrTYEYNnwTPG`, call
`fc-01M23HN1ZCVA1M5NF5Q1P0GFNJ`; startup receipts are in the experiment attempt
directory. Observed CPU torch 2.7.0+cpu and 192 GiB visible RAM. Collect/reconcile
the existing call before scheduling more conditions; do not restart it because
a local watcher expires. Training/prediction quality remains untested.

PR #64 merged as `190360a7e2596eb5f62682088f1ef63270bf5eeb` at 15:41:16 UTC;
the tree exactly matches reviewed `b1f4646` and #62 is closed. Both final-head CI
jobs passed 2,061 tests, 3 skipped (PR 663.26 seconds; branch 941.30 seconds).
Both full logs are preserved under the selector-audit raw root. No deployment
workflow exists. The next specification was committed before instrumentation,
then rebased onto merged main (`81b26be`); production code remains unchanged.

Registered `experiments/2026-09-09_1541_codex_canonical-coverage/`, freezing six
full trainer argument dictionaries and ten input files totaling 1,464,177,529
bytes. Resolved augmented pMHC/elution/cascade-elution/cascade-T-cell ratios are
1.0/0.5/0.5/0.5. The first instrumentation suite passed 74 tests in 9.88 seconds;
final candidate provenance and launcher checks remain before the first launch.

Final instrumentation verification passed 75 tests in 8.16 seconds; canonical
reports match exactly at chunk sizes 1/2/512 and generated candidates are excluded
without altering census counts. Ruff passes. Offline Modal 1.1.4 declarations
accept the CPU/RAM/timeout contract. Actual remote persistence, environment and
full-source runtime remain to be verified during the first registered launch.

The automatic approval reviewer rejected the attempted data upload before any
transfer or remote compute, requiring explicit authorization for the ten frozen
files and the `iskandr` Modal workspace / `presto-data` volume / experiment prefix.
The separately authorized git push succeeded. Do not retry or indirectly export
the blocked payload before approval. Source-archive review found historical raw
datasets under tracked `data/`; packaging now selects only required source and
the B2M resource. That first local archive was never uploaded. Final packaging /
canonical instrumentation checks pass 76 tests in 7.60 seconds; Ruff passes.
Prepare the corrected clean archive and a draft evidence PR while upload approval
is pending. #48/#50/#53 remain open; no full census or training has run.

### Draft #65 author review — execution and identity boundaries

The next review reproduced two local defects before execution: a modified live
launcher could use an older archived launcher while claiming its frozen source,
and `sample_id=None` produced a diagnostic ID starting with literal `None`.
Both are fixed. Snapshot checks now require one matching executing-launcher
entry before image construction. Missing IDs remain in canonical evidence but
are excluded from diagnostic candidates. Modal1.1.4/profile/workspace checks
bind the requested destination; both volumes and app explicitly use environment
`main`. The actual read-only workspace lookup returned `iskandr` without transfer.

Local tests passed 85 cases in 9.85 seconds, including the seven launch-boundary
checks and two null/empty-ID parity cases. Ruff passes. The previous mismatch
regression is preserved in `launcher-review-before.log`; final checks are in
`prelaunch-review-tests.log`. Freeze/publish this updated source bundle and keep
the PR draft pending the real-source phases. The upload approval request is
still unanswered; the automatic goal continuation does not authorize transfer.

### Upload approved and complete — 2026-09-09 16:32 UTC

The user explicitly said "Upload please". Uploaded all ten frozen files
(1,464,177,529 bytes) to workspace `iskandr`, environment `main`, volume
`presto-data`, prefix `2026-09-09_1541_codex_canonical-coverage/`. No overwrite.
All local hashes match before/after; read-only remote listing exactly matches
all ten names and sizes. Canonical upload receipts preserve the actual dirty
launcher snapshot and its receipt-variable correction. Nineteen focused checks
pass. `340e208` CI is complete: 2,061 passed / 3 skipped, full PR log preserved.
Freeze the corrected launcher on a clean commit and start the registered first
CPU census. Upload authorization persists; do not ask for it again.

### Review against main — 2026-09-09

Scope: inspect the proposed diff against `190360a7e2596eb5f62682088f1ef63270bf5eeb`
without fixing implementation. Review canonical census instrumentation, launcher
execution/reproduction boundaries, frozen conditions and supporting receipts.
Verify actionable defects against the canonical trainer and local focused tests;
do not launch cloud jobs, upload data, or alter historical experiment artifacts.
Report only introduced defects with precise changed locations, priorities, and
applicable repository-rule citations.

- [x] Read applicable guidance and inspect the full diff inventory.
- [x] Trace new instrumentation and launcher behavior against canonical consumers.
- [x] Run focused local checks and validate suspected defects independently.
- [x] Deduplicate findings and record review verification/results.

Review results: 29 experiment-local checks passed; the broader canonical
preflight/output-coverage/data-support/output-contract selection passed 134 tests
in 17.61 seconds (including those 29). Six launch/handle source receipts match
their recorded Git blobs and frozen arguments. A clean temporary Git fixture
reproduced one introduced integration defect: `prepare()` changes the existing
packaging-discovery assertion from passing to failing with nine undeclared
snapshot packages under `artifacts/`. Report this as P2; no production fix made.
No cloud calls, data transfers, or modifications to historical artifacts occurred.

### Resolve PR #65 packaging-discovery review

Specification: `tasks/canonical_coverage_evidence_spec.md`, review repair section.
Add only the generated top-level `artifacts/` root to the packaging check's
existing exclusions. Exercise the actual preparation command in a clean temporary
Git checkout and verify ordinary discovery remains valid afterward. Keep detection
of undeclared source packages, including a nested `data/artifacts` package.

- [x] Review the finding, preserve review notes and record the corrective lesson.
- [x] Reproduce with permanent preparation/discovery regression tests.
- [x] Apply the root artifact exclusion and verify the working checkout plus regressions.
- [x] Review the final diff and update the experiment guidance for PR #65.

Review results: both new regressions failed before the fix (2 failures in 1.41
seconds). The one-entry exclusion passes all 24 packaging/launcher checks in
3.20 seconds, including normal discovery with existing snapshots and a clean
temporary checkout before/after the actual preparation command. Undeclared source
packages and nested `data/artifacts` remain visible. Ruff 0.16.0 lint and format
checks pass. README/spec guidance now requires the working-checkout check;
historical snapshots and receipts are retained. Final diff is limited to package
discovery tests and review documentation.

### Independent review against main — 2026-09-09

Review specification: compare the current tree with merge base
`190360a7e2596eb5f62682088f1ef63270bf5eeb`. Inspect the entire diff, separating
canonical implementation from historical execution snapshots. Trace census
instrumentation and launcher inputs/outputs through their existing consumers;
check packaging regressions and reproduce concrete defects with local tests.
Do not modify implementation, run cloud jobs, or transfer data. Final comments
must identify introduced, actionable defects and cite applicable project-specific
rules where they support the finding.

- [x] Inspect changed code, conditions, and applicable guidance.
- [x] Trace affected canonical paths and validate suspected defects locally.
- [x] Deduplicate findings and record verification results.

Review results: no actionable introduced defects found. Shared-environment Python
3.12.6 passed 36 packaging/experiment checks in 4.83 seconds and 105 canonical
coverage/preflight/support/contract checks in 9.45 seconds. The checkout `.venv`
lacks pytest; no dependencies were installed or changed. All six launch/handle
receipts match their recorded Git source blobs and condition arguments; every
registered condition resolves without argument changes. All 21 JSON artifacts
parse, all 12 added Python files compile, and `git diff --check` passes.
No cloud jobs, uploads, implementation changes, or historical artifact edits were
performed; full-source cloud execution was not independently rerun.

### PR #65 merged; next #48 task: coverage report reuse

PR #65 merged as `8b5f60fd40684b8af5edfae3c3c52a42fc8b2bfa` at 20:03:02 UTC.
The merge tree exactly matches reviewed `3267ad0`. Both final CI runs passed
2,063 tests / 3 skipped (674.08 and 708.18 seconds); complete logs are retained
under the canonical-coverage raw root. No deployment workflow is configured.
The user's explicit merge request publishes the reviewed tooling/provenance;
full coverage/update/quality acceptance stays in open #48/#50/#53.

Next specification: `tasks/coverage_report_reuse_spec.md`.

- [x] Verify/merge PR #65, inspect deployment configuration, branch from main.
- [x] Inspect the repeated-count bottleneck and write the bounded repair spec.
- [x] Reproduce redundant work and implement exact categorical/single-group reuse.
- [x] Verify semantic parity, invalidation and query reduction; run required checks.
- [x] Close the original census if complete and register any real-data comparison.
- [x] Review and publish the next PR with precise validation/performance scope.

Review results: 106 coverage/preflight/support/experiment tests passed in 59.57
seconds. Ruff 0.16.0 lint and format checks pass. The new SQL-trace regressions
failed on the baseline's redundant scans and pass with reuse; duplicate/conflicting
source rows, filters, empty selections, facet options, batch invalidation and
independent returned dictionaries retain their meanings. An initial fixture
expectation was corrected: different class targets produce different observation
identities even when the source row is shared.

Software differential verification loads the unmodified merged-base implementation
alongside the candidate. Complete reports and repeated reports match exactly for
32 topology/residual/KD-grouping configurations over canonical row, bag, panel,
vector, censoring, duplicate-source and mixed-source fixtures across train/val/test
plus an empty split. All 4,608 filtered categorical count comparisons also match.
The script, hashes and results are retained at
`artifacts/2026-09-09_1541_codex_canonical-coverage/verify_report_reuse.py` and
`report-reuse-parity.json`; focused output is `report-reuse-tests.log`.
Tracked copy of that result (`artifacts/` is gitignored):
`experiments/2026-09-09_1541_codex_canonical-coverage/results/verification/report_reuse_parity_3532ae1.json`.
This is software verification, not a runtime benchmark or predictive evaluation;
no new cloud comparison was launched and no full-report speedup is claimed.

The original frozen census completed successfully in 12,652.535 seconds, peak RSS
14.31 GiB, with 2,081,922 retained samples. The client DNS error receipt is preserved
alongside the successful remote receipt. All available summaries were collected;
input/evidence/dataset hashes and all 717 output CSV rows reconcile. README and
the canonical experiment log now close this condition and explicitly report zero
processing/pathway T-cell MIL support and positive-only TCR evidence. Other source
conditions and actual training/update/quality evidence remain pending in #48/#50/#53.

Published [PR #66](https://github.com/pirl-unc/presto/pull/66), based directly on
main after #65. Implementation and census closure are separate commits for review;
GitHub code CI is running and local verification above is complete. This final
publication note changes no tested code. Leave #66 open for independent review.

### Independent review of coverage-count reuse against main — 2026-09-09

Review specification: compare the current tree with merge base
`8b5f60fd40684b8af5edfae3c3c52a42fc8b2bfa`. Inspect canonical code, new tests,
and experiment closure artifacts separately. Trace selection, categorical
response counts, cache invalidation, and single-group report reuse through
consumers; check baseline parity and report independence with focused tests.
Validate the recorded artifacts and any suspected introduced defects locally.
Do not change implementation, install dependencies, launch cloud jobs, or edit
historical artifacts. Return only discrete, actionable findings with applicable
repository-rule citations and a correctness verdict.

- [x] Inspect the diff and applicable project guidance.
- [x] Trace changed behavior and reproduce any concrete regressions locally.
- [x] Verify artifacts, deduplicate findings, and record review results.


Review results: no actionable introduced defects found. Shared-environment
Python 3.12.6 passed 135 focused coverage/preflight/support/lineage/contract tests
in 10.45 seconds and 32 census-wrapper/gradient checks in 12.68 seconds.
Differential verification against the exact supplied base matched complete and
repeated reports across 32 configurations and 4,608 filtered count selections;
its output, byte-identical to the retained result, is tracked as
`experiments/2026-09-09_1541_codex_canonical-coverage/results/verification/report_reuse_parity_3532ae1.json`.
All 18 changed JSON artifacts parse, all 24 collected artifact sizes/hashes
match, all 717 output CSV rows agree with JSON, and source/evidence/dataset
fingerprints reconcile. The raw worker log matches its collection hash.
Default `git diff --check` reports only generated CSV CRLF line endings;
`core.whitespace=cr-at-eol` passes. Installed Ruff is 0.15.21 rather than pinned
0.16.0, so pinned lint was not rerun; the full test suite was not rerun.
No implementation, historical artifact, dependency, or cloud changes were made.

### Fix verified coverage-reuse review findings — 2026-09-13

Agent/model: Claude / Opus 5. Scope: every finding confirmed across five reviews
of PR #66, plus the pre-existing non-atomic `add_batch`. Excluded with evidence:
cache memory growth (measured ceiling of a few MB), deep-copy cost (about 0.2 ms
per hit on the largest real payload), reusing facet-bearing entries for facet-free
requests (only a test disables facets), grouping every endpoint by column or
evidence group (measured slower; column grouping cannot serve classes), and a
"semantic" cache key (SQL text plus type-exact bound values already identify the
population).

Design:
1. Split `counts()` into private `_population()` (unchanged aggregate and facets)
   and `_class_balances()` (one grouped statement for every class). Class columns
   compose them without re-entering public `counts()`, so subclass overrides run
   once, `_selection()` runs once, and balance SQL is no longer duplicated.
2. Exact balances: positive = rows with the class target; negative = observations
   minus positive (target is NOT NULL); unique_positive = keys with the target;
   unique_negative = unique_observations minus keys whose only target is the class.
   Targets map by exact float equality, matching `o.target=index`.
3. Selection cache keyed by kind, WHERE text, `repr` of bound values and facet
   option, active only inside a read-only `reusing_counts()` block that `report()`
   runs in. Nothing is cached elsewhere, so writes, rollbacks, schema changes,
   restores and other connections cannot serve stale counts. (Revised after an
   adversarial review broke a `total_changes` validity token.) A cold class column
   folds its balance into the population pass, matching base statement cost.
4. `report()` decides single versus multiple evidence groups once, documents why
   the copy precedes attaching `evidence`, and keeps the base multi-group shape.
5. `add_batch()` is atomic through a savepoint: any exception undoes only the
   batch's rows and restores split counts, evidence fingerprint and objective hits.

- [x] Implement census changes 1-5.
- [x] Tests: per-class SQL oracle with conflicting keys, non-integer and
      out-of-range targets and every filter shape; formatting-independent statement
      totals for class reuse; report parity for every evidence group including class
      columns, single and multiple groups, plus dictionary independence; failed batch
      leaves the census unchanged; direct write and rollback; use after close;
      type-distinct filter values; subclass override invoked once per call.
- [x] Tracked evidence: differential parity against base `8b5f60f` plus statement
      counts under the canonical-coverage `analysis/` and `results/verification/`;
      retain the earlier `3532ae1` parity result there and repoint both task-note
      citations from `/tmp` and gitignored `artifacts/`.
- [x] Docs: disclose that report count calls are not comparable across this change
      in the family README and experiment log; revision note in the reuse spec;
      lesson on verifying cited paths exactly.
- [x] Verify: focused census suites, full suite, pinned Ruff 0.16.0 check and
      format, parity script, and a synthetic base / PR head / fix comparison of cold
      single-column claims and class-heavy reports (software check, no real-data
      speed claim).
- [x] Environment: install Ruff 0.16.0 in the shared venv; presto holds the only
      local `required-version` pin among sibling repos.

Review results — 2026-09-14 (Claude / Opus 5; uncommitted on `f54dd32`):

- Census: `counts()` composes private `_population()`, built from named
  expressions with one shared balance definition, and `_class_balances()`, one
  grouped statement for every class. A cold class column folds its balance into
  the population pass. Reuse happens only inside the read-only `reusing_counts()`
  block that `report()` runs in. `add_batch()` is atomic through a savepoint, and
  `report()` chooses the single- or multi-group branch once.
- A first design validated cache entries with the connection's `total_changes`.
  An adversarial review reproduced stale counts through a DDL table swap, a temp
  table shadowing `observations`, a backup into the connection and a second
  connection, and showed a failed batch discarding earlier uncommitted writes.
  After the redesign, all four scenarios return counts equal to raw SQL after a
  report, and a failed batch keeps an earlier uncommitted delete.
- Tests: `tests/test_output_coverage.py` has 72. The new tests fail against PR head
  `3532ae1` (10 tests), and each of 13 targeted mutants is killed: shallow or
  column-dropping single-group copies, unfiltered group columns, a leaking or
  always-on cache, population recomputed per column, non-atomic or
  whole-transaction rollback, Python-equality keys, two wrong balance formulas,
  class fields cached into the population, and a skipped fold.
- Verification: `./test.sh` passed 2,091 tests with 1 skipped in 282.70 seconds.
  Census and canonical-coverage family suites passed 194 tests. `./lint.sh` passes
  with pinned Ruff 0.16.0. Differential parity against base `8b5f60f`: identical
  complete and repeated reports for 32 configurations and 60,928 equal filtered
  class counts; on those fixtures reports issue 16.7-19.3% fewer SQL statements
  and 7.2-8.2% fewer `counts()` calls.
- Synthetic cost check (150,000 samples, 11 classes, shared machine under load):

  | Workload | Base `8b5f60f` | PR head `3532ae1` | Fix |
  |---|---|---|---|
  | Cold single-column claim | 3 statements, 0.97 s | 4, 1.06 s | 3, 1.00 s |
  | Report-style class work | 144 statements, 65.68 s | 56, 13.35 s | 16, 6.48 s |

  No real-data speedup is claimed.
- Evidence and docs: parity and cost scripts with results are tracked under the
  canonical-coverage `analysis/` and `results/verification/`, and the earlier
  `3532ae1` result is retained there. Both task-note citations now point at the
  tracked copy. The family README and experiment log disclose that report
  count calls are not comparable across this change. The reuse spec has a
  revision note, and lessons are recorded.
- Unchanged, with evidence: cache memory, deep-copy cost, facet-superset reuse,
  grouping every endpoint by column or evidence group, and a semantic cache key.
  `analysis/` scripts sit under `experiments/`, which `ruff.toml` excludes from
  lint by design.
- Environment: the shared venv now has Ruff 0.16.0 instead of 0.15.21; revert with
  `python3 -m pip install ruff==0.15.21`. Nothing is committed or pushed.

### Include the coverage-reuse verification bundle — 2026-09-14

Review remediation specification: preserve the existing README claims and make
their reproducibility links valid in any checkout. Confirm that the two scripts
and three generated JSON summaries are the exact locally produced artifacts
described by the coverage-reuse review, add only those five files to the tracked
change, and avoid modifying the experiment's historical results. Validate all
relative README links, parse every added JSON file, run non-mutating script-level
checks, and inspect the staged diff so the bundle is both auditable and complete.

- [x] Audit the five untracked verification files against README/task claims and
      check for secrets, machine-local paths, or inconsistent provenance.
- [x] Add the two `analysis/` scripts and three `results/verification/` JSON files
      to the change without staging unrelated user work.
- [x] Verify README links, JSON parsing, script syntax/help or reproduction paths,
      and the exact staged file list.
- [x] Record the verification results and final review disposition here.

Review results: the staged diff adds exactly the two linked analysis scripts and
three linked verification summaries (1,876 lines total); no unrelated working-tree
files were staged. All three JSON files parse, their recorded script hashes match
the added scripts, the candidate source hash matches `training/output_coverage.py`,
and both historical revisions resolve locally. A secret/machine-local-path scan
was clean. All 13 local links in the experiment README resolve. The documented
differential verifier completed successfully with identical full and repeated
reports across 32 configurations and all 60,928 filtered class-count comparisons.
Both the unstaged and staged diffs pass `git diff --check` with the repository's
generated-CSV CRLF allowance. The P2 reproducibility-links finding is resolved.


## Review — explicit affinity policy (#110/#111)

- Canonical transforms retain bit-identical historical clipping and original censor direction. The executable object supplies objective/source-contract metadata; omitted or different prospective policy is rejected even with no clipped values.
- 77 focused tests pass. Real canonical census matches every one of 2,614 public IC50 targets/directions and all 211 clipped source IDs, including 54 exact changes. Public audit has 14 independently downloaded/hash-verified assets, all 211 complete source-context joins and five reproduction members verified.
- Full row tables remain in datacache/public downloads; versioned source contains recipes, compact reports and pins. Original stopped experiment and manifests are immutable. Full model-input preflight and a new prospective fit remain separate work.
- #111 documentation now describes removed depth labels and the shipped scoped source. Strict docs and formatting/lint pass. Full ./test.sh passes: 2,281 tests, four skips, 812 warnings in 521.00 s. Final-head CI and verified clean-main release remain required before shipment.

## Effective-target recipe review

- Nine focused contract checks pass, including separate effective/raw measurement and censor metrics, training-only baseline fitting, identity preservation and pre-model gate refusal. Independent arithmetic recomputation agrees on a mixed-label fixture.
- Verified frozen-input arithmetic reproduces 2,614 targets, 211 clipped observations, 54 clipped exact values and 1,599 exact training-baseline rows. No held-out predictions or qualified new manifest yet.
- Formatting/lint and strict docs pass. Full ./test.sh: 2,281 passed, four skipped, 812 warnings in 508.81 seconds. The library source is unchanged from reviewed #112 except the 0.1.17 version.
- Review found producer-version provenance in the frozen membership receipt; the new declaration now names the expected metadata change and requires the unchanged partition recipe hash plus all semantic membership/label fingerprints. Historical contracts remain immutable.
- Released 0.1.16 producer pins, new public declaration, canonical qualification/fit and complete public evidence remain required.

# Assay-context applicability — 2026-10-16

Spec: [assay-context-applicability-spec.md](assay-context-applicability-spec.md).

- [x] Review #126 and define source-preparation versus missing-context semantics.
- [x] Preserve raw methods and implement conservative applicability reporting.
- [x] Verify loading, generated parents, frozen membership, predictions and coverage.
- [x] Publish an independently verified additive audit of all historical source rows.
- [ ] Format/lint/full tests/docs, review, merge and verified public release.

Review: 193 focused regressions and strict documentation pass. The independent
real-source replay passes all 9,053 rows and all 2,614 unchanged IC50 targets.
Full local tests, public download replay and exact-head release checks follow.

Public closure: all 21 evidence downloads and all 11 core artifacts pass an
independent replay using the downloaded verifier and original pinned inputs.
The next donor-aware Atlas consumer/independence gate is tracked in #127.

## Finish current PR and summarize Presto — 2026-10-20

Specification: `tasks/pr66_completion_spec.md`. Finish #66 in an isolated checkout;
preserve later local target-validity, training, and showcase work.

- [x] Inspect current remote PR/base state and isolate the coverage-only changes.
- [x] Review implementation and verify source/artifact provenance and parity.
- [x] Pass focused/full local tests, pinned lint and strict docs.
- [x] Verify final-head PR and push CI before merge.
- [x] Publish and merge #66; verify the merge and preserve original local work.
- [x] Summarize implemented purpose, data, predictions, quality, and remaining gaps.

Review results:

- Integrated current main `3418d0f` in an isolated worktree. Preserved newer
  affinity-target auditing and species/assay provenance, plus both documentation
  histories. Later original-checkout training, target-validity and figure work
  remains separate.
- Reproduced and fixed a merge-integration defect: a rejected batch restored SQL
  rows but leaked affinity-audit counters. Its regression fails before the fix
  and passes afterward; clipped-row evidence and pre-existing counts survive.
- 175 focused coverage/preflight/audit/provenance tests pass. Pinned Ruff 0.16.0
  lint/format and strict MkDocs pass. Shared dependencies were read only; pinned
  Ruff was installed separately under `/private/tmp`.
- Complete/repeated reports agree with current main across 32 configurations and
  60,928 filtered class selections. New evidence is separate from the historical
  results, whose exact verifier source is preserved.
- Verified all 24 copied collection files by size/hash, all 14 then-current
  family README links, verifier/source hashes and JSON parsing. All 286 original
  working-tree files and the original staged patch are unchanged.
- Full regression passes: 2,379 tests, four explicit skips, 905 warnings in
  292.43 seconds. Application/test source is frozen at integration `e102946`;
  subsequent edits only record evidence and require explicit baseline/output
  arguments in the software verifier. The repeated differential check also
  pins the fully resolved baseline commit.
- Both final CI runs passed (2,380 tests, three skips); #66 merged as
  `ee4ad60f9750996a4a8e0ecda73e84f583085dd1` on 2026-10-20. Original dirty
  checkout remains preserved.

# TCR specificity and IC50 investigation — 2026-10-20

Spec: `tasks/tcr_specificity_and_fit_spec.md`.

- [x] Inspect TCRvdb paper/access, Hitlist releases and executed fit provenance.
- [x] Implement separate paired-chain wrapper and strict normalized input contract.
- [x] Diagnose the IC50 path with preserved training-only evidence.
- [x] File concrete nonduplicate Hitlist data issues.
- [x] Verify code, document results and publish a reviewable PR.
- [ ] Admit actual TCRvdb data when an authorized file is available.

## Model information flow and training support — 2026-10-20

Spec: `tasks/model_training_path_audit_spec.md`.

- [x] Trace canonical inputs, latent graph, heads, and the separate TCR wrapper.
- [x] Map assay labels to effective losses and actual historical batch support.
- [x] Compare initial/selected parameters and preserve a training-only audit.
- [x] Write a code-linked report separating trainability, learning and quality.
- [x] Verify report/table consistency and publish the audit with PR #129.

Plan check-in: proceed with read-only source/checkpoint analysis and a documented
diagnostic extension. No production architecture changes or new fitting.
Final wrapper regression result: 2,396 passed, four skipped, 905 warnings in
669.59 seconds; source was frozen during that run. Draft PR #129 is published;
author dataset acquisition/adaptation and trained weights remain pending.

Audit review: source model matches v0.1.16 apart from a docstring. Checkpoint
hashes match the original replay. All 476 parameter tensors, 7,241 training
source observations, selected-epoch versus full-ledger windows and frozen
analysis hashes reconcile. Verified loss couplings include generic KD/probe
reuse and duplicate elution/MS objectives. No production model changed and no
new fitting or held-out inference occurred. Strict MkDocs and explicitly scoped
analysis-script Ruff checks pass; module evidence is in the registered family.
Nine documentation-contract tests pass. Audit commit `0492967` is pushed and
PR #129's description now records the completed report and final local suite.
Remote CI for the updated head is separate from these completed local checks.

Review so far:

- Separate wrapper and local interchange loader; canonical Presto behavior and
  checkpoint format unchanged. Full-chain tail sensitivity, pMHC sensitivity,
  padding, gradients, stale-gradient freezing, checkpoint/config round-trip and
  strict label admission are tested with artificial fixtures.
- First full suite: 2,394 passed, four skips in 340.87 seconds. Review then
  hardened re-freezing and direct construction of unknown-outcome records;
  30 focused wrapper/checkpoint/document-contract checks pass afterward. Final
  full suite: 2,396 passed, four skipped. Pinned Ruff 0.16.0 and strict docs pass.
- IC50 diagnostic is registered and closed in
  `experiments/2026-10-20_1458_codex_ic50-collapse-audit/`; training-only replay
  matches both historical checkpoints within 1.67e-6 log10(nM). No new fit.
- Hitlist #721, #722 and #723 filed; existing #678 updated with freshness
  evidence and a versioned-export refresh request. Installed 1.82.2, published
  PyPI/main 1.82.11 at check time; local observations cache fails currentness.
  Historical fit already used the newest found corrected human bundle, produced
  with 1.78.0. No shared environment or live cache was changed.
- TCRvdb search: author repository has one main branch, README-only tree and
  no releases. Analysis repositories point back to controlled access; a small
  15-record derivative is not a full cohort. See `tasks/tcrvdb_discovery.md`.
  No TCRvdb file, training run or qualified receptor predictions are claimed.


# Consolidated foundation — 2026-11-18 UTC

Spec: `tasks/cleanup-foundation-spec.md`. One PR authorized.

- [x] Inventory/preserve source branches and reconcile upstream.
- [x] Integrate shared model and ordinary package workflow.
- [x] Centralize preparation/evaluation/inference; pin corrected corpus admission.
- [x] Align defaults/docs, installed package and dependency metadata.
- [x] Run behavioral, package, regression and retained-checkpoint checks.
- [x] Review/publish one PR and document recovery/results.

Resumed after the user cleared the exhausted temporary test directory. About
12 GiB is available. Remaining implementation: separate the installed package's
source root from the caller's experiment workspace, verify the entire wheel CLI
workflow, retain regression dependencies, and close the remote data preparation.
Rerun the complete suite with temporary-directory retention disabled. The earlier
storage-exhausted run is not a passing verification result.

Foundation verification: 3,161 passed, 4 skipped; strict docs/lint, wheel+sdist and
installed both-class train/evaluate/predict pass. Both retained/candidate checkpoint
CPU outputs exactly match prior evidence. Corrected-corpus pairs pass independent
source/identity audit. Historical archives round-trip 3,096 files without overwriting
conflicting local work. The strong ancestry embargo leaves only two new validation
pairs: retained fixed validation remains mandatory. Shared environment's external
Varcode constraints are recorded; no editable work or dependency bounds were forced.
PR #158 is published; primary-checkout promotion and installed-package checks pass.
Initial PR CI passes. Final follow-up CI is attached to PR #158.
Post-promotion checks: 92 pass; the agent
metadata option is accepted and preserved in frozen launch commands.


# Codex foundation review fixes — 2026-11-18

Specification: `tasks/foundation_prs_and_mhctools_apc_retraining_spec.md` — address all 15 review
findings (4 P1, 11 P2) across two stacked PRs (items 1–4 in PR 1, items 5–7 in PR 2), then run
registered H100 retraining iterations improving shared class-I/II processing & presentation against
all runnable `mhctools` models and validating APC KO / cytokine / overexpression semantics and
conditioned vs unconditioned data fit.

## Stage A — PR 1: Review fixes 1–4
- [x] Allowlist reproducibility env vars, capture Git state pre-creation, and serialize `experiment_log.md` updates (`scripts/experiment_registry.py`, `training/modular_run.py`).
- [x] Replace POSIX-only `fcntl` import with portable file locking, keep training-only modules off unrelated CLI paths, use unique temp files in atomic writes, and restore active GPU RNG onto the resume device (`training/modular_resume.py`, `training/__init__.py`, `training/modular_run.py`, `cli/`).
- [x] Enforce declared manifest source `split` in `ObservationIndex` while keeping mixed-file manifests working, and emit both `kon` and `koff` in `affinity_observations` (`data/modular_sources.py`).
- [x] Normalize missing MHC classes in `summarize_strata`, guard partial evaluation output directories, and stream `predict observations` in bounded batches (`training/modular_evaluation.py`, `cli/observations.py`).
- [x] Add regression tests for items 1–4, verify focused suites + CLI import isolation + Ruff lint/format, and publish PR 1.

## Stage B — PR 2: Review fixes 5–7
- [x] Fix external benchmark unit conversion, canonical `target_log10` censored scoring, and empty exact-row cohort handling (`evaluation/external_benchmark.py`).
- [x] Fix paired benchmark molecular/context alignment, publication-only study provenance, strict `>` lower bounds at cutoff, and performance-report split-to-dataset validation (`evaluation/paired_benchmark.py`, `evaluation/performance_report.py`).
- [x] Add regression tests for items 5–6 (completing all 15 items), verify focused suites + CLI import isolation + Ruff lint/format, and publish PR 2.

## Stage C — Shared-mechanism retraining, `mhctools` benchmark & APC condition semantics
- [x] Inventory runnable `mhctools` class-I/II predictors and build unified evaluation harness across ordinary presentation, BA-matched processing, and APC-conditioned validation cohorts (`TEST` stays sealed).
- [x] Audit Hitlist v4 / prepared cohorts for gene KO/KD, cytokine, and overexpression/transduction/transfection contrasts and evaluate baseline Presto checkpoints (`1b601139`, `e4898af3`) vs `mhctools` and conditioned-vs-unconditioned controls.
- [ ] Design, register, and run iterative H100 retraining cycles on corrected v4 + replay + matched-pair + counterfactual APC contrast supervision via shared class-I/II mechanisms.
- [ ] Verify iterative improvements over prior checkpoints and `mhctools` across class I & II, verify conditioned > unconditioned/shuffled fit and biological KO/cytokine/OE directionality, and close all experiments in `experiments/experiment_log.md`.

## 2026-11-29 bug review and issue filing

- [x] Confirm the published default-branch revision and inventory open PRs and existing issues.
- [x] Inspect user-facing CLI and file-handling workflows for correctness defects on that revision.
- [x] Reproduce each candidate with disposable inputs and check related issues and PRs.
- [x] File distinct confirmed bugs with the affected revision, reproduction, expected result and impact. Verify the issue links and record the review below.

### Review

Verified nine defects against published main at `bd7016be` with temporary local inputs. Filed and verified open bug reports in pirl-unc/presto. Issues #167–169 cover deduplication, #170–172 cover processing, #173 covers the download manifest, #174 covers tied-score AUROC, and #175 covers FASTA record boundaries. Each report includes a reproduction and a link to the affected source.

## 2026-11-30 Hitlist continuation and PR review

- [x] Reproduce #67 against current upstream, replace the ineffective checks with behavioral assertions, run the affected suites and submit the isolated change for review.
- [x] Check declared held-out inputs before processing, add a regression for a missing file, and verify against the staged validation panel manifest.
- [x] Reconcile the dated Hitlist source and retained training counts against existing audit receipts. Verify the status of the upstream filename discussion.
- [x] Determine which measured MS replicate outcomes the larger Hitlist snapshot actually contains. Record the training endpoint, dataset splits, and held-out metrics for any authorized run.
- [x] Fit a metadata-only elution control on the materialized corpus, withholding entire publications and keeping matched rows together. Compare held-out log loss and discrimination with a training-prevalence control. Save predictions, fitted parameters, exact invocation and independent metric checks.

### Review

Presto PR #177 requires every named validation panel. PR #178 addresses #67 on main.
The affected suites passed (3 and 70 tests). Hitlist #1022 tracks the table rename.
Verified 15 panels and five prepared-file digests against the audit. Materialized
3,864,196 elution rows and verified the compressed round trip. The separate
bulk table contained 1,108,927 observations with an available denominator of two
or three MaxQuant experiments. No bulk-MS model was trained in this pass.

The [metadata control](../experiments/2026-11-30_1956_codex_elution-metadata-control/README.md)
trained on 3,357,828 elution rows and evaluated on 506,368 held-out rows. Independent
recomputation from saved predictions matched the metrics. Presto #179 tracks the
flank-availability finding. A joint v4.1 sequence-model fit remains outstanding.

A second materialization with all 16 recorded source digests enforced produced an
identical corpus and receipt. Initial PR #177 CI also exposed two failures in the
stack's obsolete Hitlist routing test fixture. Both failures reproduced locally.
The fixture already on main restored both checks; all 75 Hitlist routing and
expansion tests passed together on the updated PR branch.

GitHub completed both lint/test and both docs jobs successfully on each PR head
(`515d3a3` for #177 and `730649c` for #178). Both PRs are open for review.

## 2026-11-30 Expanded human reference-protein elution backgrounds

- [x] Preserve the v4.1 source and its 15-panel embargo. Rebuild a separate full corpus from the hash-checked pre-filter file. Keep all original passing groups. For human MHC observations mapped unambiguously within a human reference protein, retain the measured positive if clean backgrounds can replace excluded siblings. Aim for four distinct, length-matched backgrounds per eligible positive, sampling both local and whole-protein windows, with no affinity or immunogenicity labels.
- [x] Freeze exact inputs and sampling categories, mark new rows as synthetic provenance, verify that every new background is absent from the source observations, and audit grouped output, held-out exclusion, counts and distinct background sequences.
- [x] Trace the actual elution aggregation and verify native multiple-candidate and duplicate-candidate behavior. Record the resulting artifact and limitations.

### Review

Built and independently read the 5,956,491-row replacement corpus. The previous
3,864,196 rows survived intact. The comparison verified the holdout filter and
every new control's reference peptide and flanks. Ten focused tests passed.
A two-candidate forward pass emitted one training loss, with exact equality
after reversing the bag and after repeating one candidate. Build and audit
receipts are in the v4.1 experiment results directory.

## 2026-12-01 Review of PR #182

- [x] Confirm the submitted head, CI results and the linked issue requirements.
- [x] Trace the Hitlist producer through ingestion, candidate collation, loss, decoy sampling, splits and holdout reporting on the submitted commit.
- [x] Verify actionable findings with focused tests or small examples and record the merge recommendation.

### Review

Requested changes on the merits of head `32ca6c2d` in the local review.
Confirmed all four GitHub checks and reproduced all 251 focused tests. The
Hitlist projection omits the resolver output, and a two-member Arrow list
fails normalization. Direct examples also showed a low-resolution record
entering loss at full weight, an I/L-colliding hard negative, twins split across
validation and test, an unmapped holdout counted as resolved, and a contrastive
bag repeating its first peptide. The ordinary holdout writer does not call the
new summary.


---

## 2026-12-03 — Phase 4: MHCflurry-Class H100 Occupancy & Scheduling Engine

### Profiling Root Cause (Real 24-Stratum `bs=128` Batch = 338 Total Rows)
- Live `ap-ZBqQ2NuvDB2ZdMBb15d8Hl` ran at **`5.14 s/step`** (`~65 rows/s`, `<15%` H100 SM util, `5.8 / 80 GB` VRAM) because a single mixed batch dispatched **`88,931` ATen ops** (top call sites from `TorchDispatchMode` trace on 168 rows = `65,749` ops):
  1. `tcell_response` (only 8 rows!) = **`22,252` ops** (`tcell_assay.py` computes all 12–30 tracks + unused `conditional_intensity` ordinal heads + 3-level `_pool_registers` + unbatched `tcell_register_aligned_supply` staged elution per row).
  2. `_batched_cross_attention` (`2,760` ops) + `IMGTPocketCross` (`759` ops) = per-allele Python loops launching hundreds of tiny SDPA / einsum kernels instead of single batched FlashAttention / `torch.bmm`.
  3. `_precompute_interactions` `h_spans` assembly (`4,704` ops) + lingering `pooled[start_i:end_i]` slice (`672` `SliceBackward0` nodes).
  4. `ms_assay.forward` (`1,956` ops) called per-row instead of 1 batched `forward_batch`.
  5. `assay_layer(hidden, ep)` computes all 4–6 tracks per binding row even when only `selected` track is needed during training (`~5,000` ops).
  6. `_precompute_staged_elution` (`1,296` ops of per-candidate `new_zeros(())`), `shared_processing.compute_allele_invariant_batch` (`960` ops), per-row `_zero`/`_tensor` (`1,747` ops).
  7. Per-row Python `batch_loss` loop (`338` scalar loss ops) + synchronous main-thread Parquet/OTF batch prep (H100 idle between steps) + no `torch.compile` on `SequenceEncoder` / cross-attention / MLP blocks.

### Implementation Checklist
- [ ] **4A. Single-SDPA `_batched_cross_attention` & single-`bmm` `IMGTPocketCross`** (zero per-allele Python loop; chunked only if `N_q > 4096` to bound VRAM cleanly).
- [ ] **4B. Eliminate `h_spans` per-item loop & `pooled[start_i:end_i]` slice in `_precompute_interactions`**, plus vectorize `stab_all` class offset/coupling gather in `_precompute_staged_elution`.
- [ ] **4C. Batch `ms_assay.forward_batch()`** across all `ms_response` rows (1 tensor op instead of `N` per-row calls).
- [ ] **4D. Batch `tcell_response` & fast-train track pruning**:
  - Skip unused `conditional_intensity` / ordinal pooling when `tcell_ordinal_loss_weight == 0` and `_fast_train_diagnostics` is active.
  - Batch `tcell_assay_layer` + `tcell_staged_head` + `tcell_register_aligned_supply` across all T-cell rows.
  - In `_fast_train_diagnostics` mode, compute only `selected` assay track (not all 14 tracks) when `selected is not None`!
- [ ] **4E. Vectorize `batch_loss` (`elution_observation` BCE & continuous MSE/censoring)** in `training/modular.py` so 338 rows become ~3 vectorized loss ops.
- [ ] **4F. Async CPU batch prefetcher** in `training/modular_run.py` (`ThreadPoolExecutor` / bounded `Queue(maxsize=4)` overlapping Parquet materialization + OTF decoy augmentation + row preparation with H100 forward/backward).
- [ ] **4G. Vectorize `shared_processing.compute_allele_invariant_batch` & `_encode` token slicing**, plus optional `torch.compile` on `SequenceEncoder` (benchmarked live on H100! at `bs=128/256/512`).
- [ ] **4H. Verification:** Exact forward & backward grad parity vs unbatched `model([row])` on ALL endpoints (`elution_observation`, `ic50`, `kd_via_ic50`, `half_life`, `qualitative_binding`, `tcell_response`), pytest suite green, and live `H100!` benchmark proving real 24-stratum `s/step`, rows/sec, and VRAM utilization!

# Network architecture review — 2026-12-27

- [x] Trace active inputs, output heads, assay metadata, and loss routing in `PrestoV8`.
- [x] Check latent supervision and detach/gating boundaries against code or focused tests.
- [x] Record findings and review limits with precise source references.

### Review

Scope: current `PrestoV8` implementation, using the 2026-12-27 Wave I `I0` launch flags (`sliding_softpocket_fixed`, dual processing, distinct binding heads, dedicated MS encoder, `detach_q5_upstream`, and recognition supply anchor). This is a code and training-path review, not a checkpoint calibration audit.

- Inputs are mostly sensible at the sequence/biological/measurement boundary. Binding is peptide + MHC only; source junctions feed processing; MS flyability is MHC-free; assay descriptors enter terminal readouts. Exceptions: source expression/localization enter the processing context rather than only abundance/presentation; `processing_pathways` annotations are not consumed by `PrestoV8`; immune species may fall back to MHC molecular species for receptor lookup. MS acquisition scheme is encoded twice, as paradigm head selection and as one of the MS assay-axis embeddings.
- Output granularity is incomplete. `tcell_track.response` and `.method` are ignored by the V8 primary readout; only `.family` selects the canonical type. `pmhc_quantity:*` non-NK domains all share one output, `cellular_quantity:*` share presentation, and `digest_quantity:*` share the processing logit. The 34 canonical entries are output embeddings in a shared readout, not 34 independently calibrated assay heads. `tcell_ordinal_head` emits logits but the V8 trainer never uses them.
- Related outputs do not all train their source latents in the active recipe. Affinity/stability, elution, and presentation losses reach binding; direct processing and endogenous elution reach processing; MS observations reach the dedicated MS path; recognition losses reach recognition. `detach_q5_upstream=True` intentionally stops T-cell/NK gradients at binding/MHC/presentation. `recog_supply_anchor=True` also consumes detached binding/presentation scores. Exogenous delivery gates processing out of presentation. The primary V8 trainer does not consume `digest_quantity:*` or `bulk_quantity:*` rows.
- Verification: `python -m pytest -q tests/test_presto_v8.py -k 'additive_ms_factorization_and_direct_elution_to_binding_grad or v85g_causal_noninterference_ms_backbone_q5_detach_ewc_and_scoreboard'` passed (`2 passed, 48 deselected`). Static dispatch/loss inspection covered the remaining claims. A separate interactive PyTorch probe failed on import with an intermittent Xbyak aarch64 runtime error, so no additional dynamic equality claim is made.

# Hitlist observables and assay modifiers census — 2026-12-27

- [x] Reconcile current Hitlist release observables with Presto's accepted endpoints and the proposed diagram.
- [x] Count existing assay modifier axes and specify a non-redundant target schema.
- [x] Count required output definitions by explicit taxonomy and record limits.

### Review

- Read the local Hitlist v15 manifest and Parquet schemas, then scanned only categorical endpoint and assay metadata columns. The pMHC, processing, and receptor fact tables contain 15, 12, and 15 raw endpoint names respectively, or 40 distinct names after two shared capture names are deduplicated. The two MS fact tables hold detection, intensity, retention time/iRT, ion mobility/CCS and identification evidence as columns. The paired-comparison table has six comparison types and four delta units; these are contrasts of readouts, not six independent biology heads.
- The live Wave I startup reports 22 active canonical endpoint strings. The generic observation schema defines 23 fixed names plus six open-ended quantitative endpoint families. `PrestoV8` has 34 output-type embedding rows. These counts have different meanings and should not be conflated with a count of calibrated assay tracks.
- The current assay layer has 10 categorical MS axes, three binding-method axes, three T-cell protocol axes, five shared continuous axes, and precursor charge: 22 slots in total. Some are biological context or post-observation evidence, so 22 is not a target number of assay modifiers. Proposed architecture uses typed, sparse condition blocks and an explicit output definition, with enzyme/delivery and effector context routed to biological states where appropriate.
- The updated diagram must include cell-free display/capture, direct proteolysis and TAP, bulk proteomics, MS physical readouts, endogenous pMHC elution, receptor binding, functional T/NK readouts, and paired contrasts. Raw v15 fields such as iRT, CCS, PSM counts, replicate support, and `peptide_proforma` are present but not all individually trained by the current loader/model.

## 2026-12-27 Full assay panel definition

Scope is an architecture specification for the Hitlist panel. Use the Wave I v15 model as the implementation reference and compare the v16 metadata in the local release. Describe an individual peptide, its possible sources, alleles and binding registers, and the readouts that can be requested for a given experimental design. Keep the design separate from checkpoint support.

- [x] Trace current MHC-II processing, register decoding, capture, MS response and receptor paths. Verify the raw assay names and the measurement columns against the local schemas without reading prediction targets.
- [x] Define a graph and a named output inventory in the docs. Specify which input affects which latent, how a latent reaches an assay, and how missing data, censoring, context and contrasts affect supervision.
- [x] Write a comparison plan for capacity, training horizon, local convolution, negative sampling, percentile calibration, RNA integration and the cysteine audit. Distinguish changes to the network from changes to the loss, measurement conditions and downstream scoring. Use comparable external endpoints and holdouts.
- [x] Check the mapping for every raw endpoint, both MS tables and all comparison types, plus the key restrictions on inference and gradients. Record the checks and limitations.

### Review

- Wrote the [proposed architecture and measurement catalogue](../docs/assay_panel_architecture.md) and [architecture comparison plan](../experiments/agents/codex/plans/2026-12-27_assay_panel_architecture_comparison.md). This was a design review. No training, predictive evaluation or production code changes were made.
- Compared each catalogue section to the categorical metadata in v15 and v16. All 15 pMHC, 12 processing and 15 receptor names, all six comparison types and the measurement fields in both MS tables were accounted for. The 40 distinct names and 57 table–endpoint–unit combinations include unsupported records. The current runner has no evidence here of a completed 25–35M shared-encoder comparison.
- Verified five diagrams for referenced nodes, local documentation links and whitespace. Checked the interactive diagram statically and exercised 66 selections and state restoration with a simulated DOM. Visual rendering in the client was not checked.
- Ran `./test.sh` on register output, dual processing, MS factorization, gradient isolation, simultaneous panel and V9 interface tests. All 11 passed. Repository `./lint.sh` stopped at 832 existing Ruff errors in Python scripts. No Python code was edited. No unpublished result was independently reproduced.

## 2026-12-28 · Wave J shared-bank gather and sliding-register memory

Scope is the current V9 runner using PrestoV8 at f525e549, integrated on c17409da. Preserve checkpoint keys, encoder calls, dropout, every placement and class-independent scoring. No edits to run configs, training data, live jobs or checkpoint storage. Compare execution with the existing definition using software fixtures.

- [x] Attach residue buckets and row locations to their encoding. Pass the decoy layout explicitly through both bank branches, keep parent states available for MHC lookup and preserve plain mapping compatibility. Remove the mutable model-wide ID check. Prove checkpoint replay takes the packed path after another encode, with mixed lengths, repeated peptides, ordinary mapping reference, and output/parameter-gradient comparisons.
- [x] Replace the candidate-by-padded-length-by-hidden tensor. Group pairs by peptide length, share the original soft core weights across equal lengths, and compute all windows with batched matrix products. Restore pair-major candidate order before allele interactions. Preserve the direct pocket projection, terminal adjacency, plain and rim-weighted flank means, 8-mer/long bulges, exact empty-flank gates and occupancy weights. Do not prune registers.
- [x] Check old-equation vs grouped outputs, ordering, gradient parity and absence of the expanded tensor, including mixed lengths to 42, alleles and chunked backward. Run ./lint.sh, targeted tests and serial ./test.sh. Document what changed and limitations. Publish the tested changes locally without disturbing unrelated work.

### Integration check

The active checkout now has concurrent shared-bank edits to gather, reuse groove surfaces and sort pairs. Keep the grouped projection in a separate commit that applies independently of the gather change. Skip reorder operations for already sorted inputs. Verify a composite checkout with the parallel edits and preserve their ownership and unstaged state.

Use Neon's checkpoint tensor arguments and precomputed groove surfaces from c17409da. Replace the transient global dictionary ID / last bucket storage with the packed residue mapping used by the independent branch. Preserve the existing gather diagnostic, negative ordering and training options. Investigate any failures on the clean baseline before deciding whether further edits are in scope.

### Baseline checks

All three failures in the first serial run also fail on an untouched c17409da checkout. Keep their repairs separate from the register implementation.

- [x] Bring the existing one-field resolution guard and regression check over from 31c0e2a1. Reconcile the outdated single-chain test with the loader contract from the earlier integration, keeping no-chain rejection.
- [x] Route the isolated peptide profiler's backward pass through the trainer's scaled/unscaled loss helper. Preserve the no-independent-trainer test and the measured phase boundary.
- [x] Verify the original failures and full suite on the combined local branch, then record the results.

### Review

- Wave J still instantiates PrestoV8 under the V9 interface. The two changes touch three model files (+221 / −115), with 123 added regression-test lines. No learned parameters, assay endpoints, scoring definitions or negative counts changed in these two commits. The packed mapping owns the buckets during checkpoint replay. Grouped matrix products preserve the original soft interpolation at all lengths, including 9-mers. The ordinary flank means are two extra projection rows. The weighted rim path uses separate weights.
- Compared four sliding variants against f525e549 with identical synthetic inputs, state dictionaries and seeds (372 candidate positions each across both classes). Maximum absolute FP32 differences were 1.08e-6 or less for outputs and 9.54e-7 or less for parameter gradients. CPU BF16 autocast returned identical sampled outputs. The largest individual gradient change was 0.0009765625, above the FP32 tolerance. Relative gradient L2 change was at most 0.013%. These checks do not establish GPU parity, convergence or speed.
- Lint passed. The serial suite passed 1,261 tests with 27 warnings at a299f3e6. After incorporating the concurrent long-peptide sampling change 48d6464d, the shared-bank, tensor-collation, register and three baseline regression checks passed (23 tests) and lint passed again. The isolated projection also passed 39 focused tests and lint in the local assay-panel checkout a2079f6b.
- The former full peptide copy would be 3.81 GiB for 200,000 candidates × 40 positions × 256 channels in BF16. This is a single avoided allocation. Grouped projections, permutations, register interactions and gradients still require memory. No H100 timing, peak-memory measurement, training run or held-out evaluation was performed for this change.

## 2026-12-28 · Register decoders and BF16 safety

[Detailed spec](../experiments/agents/codex/plans/2026-12-28_register-decoding-and-precision.md)

- [x] Freeze checkpoint and validation inputs, audit legacy overlap and compare shared-posterior decisions alongside archived architectures. Save matched predictions and uncertainty.
- [x] Audit signal and activation dtypes, logs, mixed-precision forward and backward, optimizer protection and regression cases. Preserve checkpoint and training semantics for finite inputs.
- [x] Run focused and full checks. Record results in the experiment registry and review here.

The first pass found a wide FP32 core residual, BF16 latent accumulation and unguarded optimizer steps. Follow the [verification addendum](../experiments/agents/codex/plans/2026-12-28_register-decoding-and-precision.md) for separate numerical checks and a terminal-extension stress test on the filtered Class II validation rows.

### Review

- [Validation report](../experiments/2026-12-28_0818_codex_register-decoding-and-precision/README.md) records structural overlap, five frozen models, the 12-row filtered Class II panel, decoder comparisons, terminal-extension checks and the Pairformer span limitation. Keep G1 and the full posterior. The endpoint diagnostic remains experimental.
- 2420f257 keeps the wide BF16 core residual compact, accumulates posterior-weighted features and losses in FP32, and rejects nonfinite unscaled updates before optimizer state changes. No parameter or checkpoint schema changes. CPU autocast preserved every native register call on these fixtures. No GPU or held-out TEST run.
- The isolated checkout with byte-identical model, trainer and regression tests passed ./lint.sh and all 1,265 tests (27 warnings). In the active checkout ./lint.sh also discovers 832 existing Ruff errors across 15 untracked scripts. Verified that all affected paths were untracked and left those files untouched.

## 2026-12-28 · Script maintenance and G1/G3 follow-up

- [x] Inventory the 832 findings, check tracked and local script callers, and back up originals outside the worktree before editing. Preserve generated content and the paths of command-line entry points. A missing reference alone is insufficient evidence to delete an untracked file.
- [x] Extract static report assets, format long Python expressions, fix remaining lint and type issues. Compare template rendering byte for byte and exercise the CLIs without publishing or touching datasets. Do not lower lint standards.
- [x] Follow the [register plan](../experiments/agents/codex/plans/2026-12-28_g1-g3-register-sensitivity.md). Verify exact joint endpoint recovery and matched flank sensitivity on local validation only. Preserve frozen predictions, confidence intervals and comparison tables.
- [x] Run ./lint.sh, ./test.sh serially, review edits and write up findings, limitations and decisions in the registry.

### Review

- [Script maintenance](2026-12-28_script-maintenance.md) covers the 832 original findings, caller checks, local patch and checks on five report templates. The editable Hitlist import fix is in 12164b34. The active checkout passed ./lint.sh and two serial full-suite runs of 1,265 tests with 27 warnings each. No local command was deleted or published.
- [Frozen G1/G3 study](../experiments/2026-12-28_0838_codex_g1-g3-register-sensitivity/README.md) covers 102 structures, 3,072 paired extensions per model, exact endpoint decoding and both simple baselines. The launcher replay reproduced the five CSVs, figure and decompressed per-record file byte for byte. G1 remains the default. G3's 69/70 Class I span score matches the whole-peptide rule. Review the incomplete 4GBX reference separately and collect additional distinct cores before comparing architectures again.
- No new training, external jobs, production changes or TEST access. The 18 modified local scripts and five associated templates remain untracked. Live Wave J and concurrent campaign edits stayed outside the commits.

## 2026-12-28 · Longer Modal register comparison

- [x] Review prior spend, running apps, and G1/G3 validation evidence. Isolate the frozen revision from concurrent Wave J development.
- [x] Follow the [comparison plan](../experiments/agents/codex/plans/2026-12-28_longer-register-comparison.md). Freeze the matched configurations, validate the source bundle and estimate the required compute allowance.
- [ ] If approved, run the bounded training comparison on the existing Modal workspace, verify progress and checkpoint isolation, and record the available validation evidence, costs and limitations.

### Preflight review

- [Longer training study](../experiments/2026-12-28_0907_codex_longer-register-comparison/README.md) records the CPU check and the older J0 trajectory. Both frozen heads matched all 102 expected calls under the pinned revision, including G3's endpoint-product readout. The local dry run verified the source package and the two architecture configurations. The normal ./lint.sh passed and ./test.sh passed all 1,265 tests (27 warnings).
- The new v16 training allowance is pending. No GPU or paid job has been started. Existing jobs and checkpoint trees were left alone.

### Approved Modal run

- [x] Confirm the $100 additional cap, one concurrent H100, two 3,000-step arms and isolated output prefix.
- [x] Submit and check the receipt, actual device, release integrity and optimizer progress. Track any retry against the same total.
- [x] Verify sampling phases, timing windows, source identity and the read-only collection path. Keep the pinned pair separate from Wave J.
- [ ] Checkpoint, compare the available validation outputs, and update the study record.

### Launch review

The [submitted pair](../experiments/2026-12-28_0907_codex_longer-register-comparison/results/submission.json) uses the same 7a470ee6 source for both heads and a fresh per-arm directory on the existing volume. The initial image-only attempt submitted no calls. G1 has completed optimizer steps on an H100 with 79.19 GiB and G3 waits for the single slot. Both 3,000-step runs remain subject to their time limits. Local comparison runs on matching checkpoints only. [Progress and results](../experiments/2026-12-28_0907_codex_longer-register-comparison/results/comparison.md) distinguish sampled update times from wall clock intervals. The sampler ramps from 8 to 10 scheduled negatives. This is a longer register comparison, with fewer primary draws than a full epoch.

### PDF report and recommendations

- [x] Verify G1's first checkpoint by downloading and reading the original 500-step archive. Separate the 32 Class II starts from the full-span metric.
- [x] Build and visually check a reproducible PDF with current training curves, validation outcomes, speed, earlier screens and recommendations.
- [x] Check exact IC50 predictions against the original validation measurements, then include 500 nM performance and paired uncertainty in the PDF.
- [ ] Refresh with both arms, report limitations and preserve the evidence for the final decision.

### 28 Dec · G1 learning dynamics handoff for Wave J

- [x] Scope the validation-only review in the longer register comparison spec.
- [x] Audit task curves, perturbations and gradients, replay canonical and assay ranks.
- [x] Check the frozen external targets, publish a reproducible handoff and record limitations.

#### Review

The [handoff](../experiments/2026-12-28_0907_codex_longer-register-comparison/HANDOFF.md) and [report](../output/pdf/presto-register-comparison.pdf) cover six G1 validations and the first two G3 validations. Recorded IC50 ranks matched on CPU within 0.002 at every G1 checkpoint. I checked all 1,339 rows against three archived external references on their corresponding class, all 14 eligible Class II strata, six offline catalog controls and all archived IC50 and half-life descriptor combinations. The output corrections for both half-life detectors and the IC50 fluorescence detector stayed zero. I rendered and inspected all 14 pages, checked margins and text extraction and verified lint on the checkout and the reporting files. TEST and UNC NUT remain sealed.

The initial serial test run during the concurrent Wave J edits had 1,279 passes and six failures. After ef3604bf all six passed in a focused rerun. This was not a second full suite. The archived G1 and G3 model code remains pinned to 7a470ee6.

### GCP follow-up after G3

- [x] Document [ordering, evidence and budget](../experiments/agents/codex/plans/2026-12-28_gcp-ligand-epoch.md) for the separately approved one-GPU run.
- [x] Complete the Modal G3 comparison, refresh matched analyses and inspect the bounds for the $100 GCP budget.
- [x] Verify corrected inputs, all distinct eligible Class I and II ligand rows, negative coverage and restart behavior before spending.
- [x] Run the isolated full epoch as authorized, close out validation and confirm cleanup.

### 28 Dec 20:35 · Repair and retry the full G1 ligand run

- [x] Close out G3 with CPU paired evidence and the final PDF.
- [x] Verify archived descriptor routing and a live update through the current model. Require APC catalog availability in deployed training.
- [x] Implement an opt-in deterministic ligand pass and bounded private GCP runner. Test row accounting, negative multiplicities, tails, resume and compatibility.
- [x] Check for duplicate work, run one GPU under the cumulative $100 budget, verify results and record the review.

#### Review through 21:05 EST

- Completed both 3,000-step jobs, extracted matched predictions and inspected the 14-page [final comparative report](../output/pdf/presto-register-comparison.pdf). The GCP control is a separate run.
- Branch lint passed. After the projection correction, the full serial suite completed with 1,302 passes and 27 warnings. The focused tests exercise replay, the partial batch, mismatched parents, split containment, live detector updates and Adam isolation.
- GCP received pinned 3ac6b115 before the concurrent auxiliary scheduling edits. Its [preflight](../experiments/2026-12-28_2035_codex_gcp-g1-ligand-epoch/results/preflight.json) matched the local output byte for byte. Confirmed 79.18 GiB available on one H100. Two pre-training failures used no optimizer steps and both instances were deleted. Online package installation is disabled on the successful bootstrap.

### 21:52 EST · GCP attention recovery

- [x] Attribute the stall to concrete native calls and save the first 24 completed steps to isolated storage.
- [x] Confirm the previous VM is deleted. Verify BF16 attention values, gradients and backend before running the unchanged G1 bundle.
- [x] Measure warm throughput and coverage against the remaining budget. Reconcile costs and artifacts.
- [x] Provide the same backend choice on future launches, with a cleanup regression test and default-off compatibility.
- [x] Validate available EMA snapshots on the same external-reference rows and report actual movement separately from coverage.
- [x] Prevent the memory controller from reacting to high VRAM by adjusting a dormant shared-bank budget. Test the recorded GCP case and the enabled-bank control.

#### Review through 22:16 EST

- The original memory controller failed the measured H100 case for the no-bank path. The new behavior passes it and retains the original bank-enabled response. The focused suites had 30 passes. Repository lint and all 1,308 tests passed with 27 warnings.
- Attempt five passed its byte-for-byte preflight and BF16 numerical checks. Mean trainer time improved by a factor of 6.27 over the same updates 2–24. This supports keeping the corrected worker within the one-GPU ceiling. The original one-hour performance goal is still out of reach at the measured throughput.
- [x] Publish the GCP learning curves and endpoint comparison separately from the frozen Modal comparison. Verify cleanup and preserve the private checkpoints.
- [x] Stage the missing C++ compiler offline and validate CPU code generation. Recover the verified post-validation step-500 snapshot within the original budget.

### Dec 29 · MHC-II data and register forensics

- [x] Quantify the reference archive and measure actual overlap with the frozen training pool and canonical validation rows.
- [x] Check unit and qualifier transformations, endpoint selection and alpha/beta identity end to end.
- [x] Compare register behavior and IC50 across checkpoints and interpret the matched Wave K metrics.
- [x] Reconcile raw and protected train splits, verify Hitlist issues [1814](https://github.com/pirl-unc/hitlist/issues/1814) through [1817](https://github.com/pirl-unc/hitlist/issues/1817).
- [x] Measure internal overlap after current external filtering and replay the mutually disjoint panel on CPU.
- [x] Score identical eligible validation inputs locally with NetMHCIIpan 4.3 and compare paired rank uncertainty.

**Review, steps 500–1,000.** [Audit](../experiments/2026-12-28_2035_codex_gcp-g1-ligand-epoch/class2.md) and [PDF](../output/pdf/presto-gcp-g1.pdf). The 35,728 blocked public pairs remain excluded. The original external benchmark heavily overlaps the comparator's training archive. On the 676 supported IC50 observations with no shared nine-residue substring in either BA set, the step-1,000 within-allele correlations are 0.335 (G1) and 0.333 (4.3e). Compare the separate panels at subsequent evaluations. Do not infer unseen-peptide performance from the canonical gap.

### Dec 29 · Close the GCP ligand epoch

- [x] Reconcile the private final summary with the journal and verified primary counts. Check the final exit, persisted snapshots, worker operations and boot disks.
- [x] Replay all remaining EMA snapshots against the pinned references and the separate Class II panel. Compare midpoint, final and late median performance. Check ranking against absolute errors.
- [x] Add a final report page with two held-out observations. Group the 1,170 canonical measurements by step-500 start probability, holding row IDs and groups fixed at all six steps. Plot changes in start and mean absolute error. Show the separate 676-row IC50 panel at 500 nM with counts, precision, recall, ranking and concentration error for the same rows. Verify both against archived predictions and do not use either panel for fitting.
- [x] On the same 676 paired validation rows, compare step 2,972 with 1,500, holding targets and predictors aligned by observation ID. Reuse the peptide bootstrap and omit one PMID at a time to check study dependence. Use the recorded predictions without retraining or fitting.
- [x] Inspect the rendered report, reconcile the timing and budget estimate and record what the curves support in the experiment registry.

**Review.** [Final report](../output/pdf/presto-gcp-g1.pdf) and [audit](../experiments/2026-12-28_2035_codex_gcp-g1-ligand-epoch/class2.md). The journal reconciled all 3,042,375 primary rows and 30,423,750 negative comparisons. All six checkpoints were scored. Retained training took 5.64 hours. Cost is estimated from the [worker operations](../experiments/2026-12-28_2035_codex_gcp-g1-ligand-epoch/results/worker-operations.csv) and the planning rate. Cleanup and private checkpoint persistence were confirmed. Class II IC50 continued improving after step 1,500 on the separate 676 observations (+0.063 [0.019, 0.105]). Presentation and NK scores warrant independent diagnosis.

### Dec 29 · Wave L integration verification

- [x] Share per-allele decoding across single and ensemble panels. Test member order, alignment, winning index, uncertainty and responsibilities.
- [x] Isolate state changes in collated parity comparisons, check buffers and gradients with unchanged tolerance.
- [x] Review the full test and lint results and document local cloud sign-in status.

**Review.** All five original failures pass after rebuilding per-allele summaries from combined candidate scores and comparing independently updated ERAP buffers. The focused tests passed 74/74. The complete suite passed 1,320 tests with 27 warnings, including the new three-mode checks. Repository lint and the additional experiment lint and type checks pass. Access to GCP recovered. The epoch review above supersedes the earlier step-1,500 status.

#### Follow-up on the shared IMGT coordinate cache

- [x] Reproduce the four planner failures on the current checkout with a cold cache, independently of the frozen GCP package.
- [x] Cover the first lookup under inference mode followed by reuse under autograd, including conversion to a second dtype. Require identity reuse and a correct gradient.
- [x] Create cache entries as ordinary constant tensors on misses only. Preserve device keys, cache size, values and every cache hit. Run the planner, report checks, repository lint and full suite.
- [x] Resolve the separate controller regression exposed by the shared-bank tests. Preserve the ceiling after a high-memory single microbatch or a real OOM. Allow a split batch to recover after a transient spike. Exercise both pre-existing controller contracts without changing test thresholds.

**Review.** The original run of the suite on 214b6b9f exposed five failures from caching tensors during inference and one from the permanent ceiling on transient split-batch memory spikes. The new regression reproduced the backward error before the cache fix. After both changes the entire serial suite passed, 1,323 tests with 27 warnings. Repository lint, explicit checks on both reporting scripts, six prediction cross-checks and inspection of all five PDF pages passed. The GCP training package predates both defects.

## 2026-12-29 Codex measured-sample comparison

[Plan](../experiments/agents/codex/plans/2026-12-29_measured-sample-comparison.md)

- [x] Reconcile frozen GCP G1 and Wave J/K/L measured draws, contrasts and negatives.
- [x] Compare validation snapshots at comparable exposure and verify the derived ledger.
- [x] Record findings and limitations in the experiment registry.

**Review.** [Measured-sample report](../experiments/2026-12-29_1148_codex_measured-sample-comparison/README.md) covers 29 snapshots and verifies 2,972 committed G1 primary batches. Estimated exposure differs by 0.66% for K0 at 1,000 and G1 at 2,000. The batch mix, optimizer cadence and negative policy differ. Re-extraction and all derived files reproduced identical checksums. Repository lint, explicit report checks and 18 targeted tests passed.

## 2026-12-29 Codex register and affinity learning

[Plan](../experiments/agents/codex/plans/2026-12-29_register-and-affinity-learning.md)

- [x] Check related work and overlap with scheduled Presto experiments.
- [x] Separate structural alignment, generic peptide ranking and allele specificity in saved validation outputs.
- [x] Write up findings and propose distinct controls for the next training design.

**Review.** The [six-checkpoint analysis](../experiments/2026-12-29_1237_codex_register-and-affinity-learning/README.md) found continuing gains in HLA-DR specificity even for pairs with unchanged predicted starts. The [design](../experiments/2026-12-29_1237_codex_register-and-affinity-learning/design.md) separates matched quantitative comparisons, binary array calibration and changes to the alignment model. Reproduced the diagnostic, checked the plot, and passed repository lint and five targeted tests. No new training or cloud resources.

## 2026-12-29 Codex assay evidence and loss design

[Plan](../experiments/agents/codex/plans/2026-12-29_panel-loss-campaign.md)

- [x] Trace the array, compare release identities and check related datasets for the same risks.
- [x] Verify current routing, training losses and actual comparison groups against sources.
- [x] Write the staged loss comparison, budget gates, acceptance criteria and review. Stop before launch.

**Review.** [Source verification](../experiments/2026-12-29_1343_codex_microarray-provenance/README.md) matched all six DR groups and identified a separate overlapping public intensity dataset. The [campaign design](../experiments/agents/codex/plans/2026-12-29_panel-loss-campaign.md) separates the release refresh, C0–C5 comparisons and later loss-weighting tests. Two runs reproduced identical aggregate digests. Repository lint and 15 focused tests passed. No training, cloud resources, dataset writes or external posts.

## 2026-12-29 Codex 500-step matched panel experiments

[Spec](../experiments/agents/codex/plans/2026-12-29_panel-500.md)

- [x] Pin sources, validate the train-only assay slice and select a common validation set.
- [x] Implement matched draws and losses, then verify parity, leakage guards and cost.
- [x] Run controlled training arms for 500 updates each and save paired predictions.
- [x] Compare the arms at 500 and record evidence, uncertainty, cost and next decision.

**Review.** [Twelve 500-step runs](../experiments/2026-12-29_1408_codex_panel-500/README.md) completed on one H100. No fine-tuned arm improved on the starting G1 point estimate. Keep joint training. Training draws matched by block, all final replay checks passed, and 22 focused tests passed. GPU and boot disk removal verified. TEST and blind cohorts remained sealed.

## Codex · joint-panel-500 · 2026-12-29
- [x] Freeze the G1 multitask control and two prespecified comparisons in experiments/agents/codex/plans/2026-12-29_joint-panel-500.md.
- [x] Audit support and baseline errors, verify the bounded sampler and loss changes.
- [x] Compare C0, C1 and C3 with matched exposure and verify resource cleanup.
- [x] Review transfer, calibration and uncertainty. Register results and checks.

**Review.** [Joint G1 comparison](../experiments/2026-12-29_1511_codex_joint-panel-500/README.md) completed and verified 500 updates per arm, 15 snapshots and three completion receipts. C1 raised absolute error and C3 did not reliably beat C0. Keep the original joint recipe. Worker and boot disk deletion verified.

## Codex · adaptive local test resources · 2026-12-29
- [x] Record plan and existing timing in experiments/agents/codex/plans/2026-12-29_local-test-budget.md.
- [x] Measure expensive tests and peak RSS before changing fixtures.
- [x] Implement load-aware concurrency with numerical thread limits and explicit overrides.
- [x] Reduce confirmed avoidable work, rerun checks, log results and limitations.


**Review.** [Serial profile and verification](../experiments/2026-12-29_1532_codex_local-test-budget/README.md) passed 1,352 cases with all original node IDs. Peak pytest RSS fell from 9.32 to 1.89 GiB. Wall time moved from 420 to 340 seconds on a shared machine. Stream totals matched across partitions. Tracked-tree lint passed with this patch.

## 2026-12-29 Codex · Class II Hitlist source and readout audit

[Scope and verification plan](../experiments/agents/codex/plans/2026-12-29_hitlist-affinity-audit.md)

- [x] Trace Hitlist v16/v17 curation through Presto admission and audit source/censoring evidence.
- [x] Reconcile filtered validation error with register behavior, study coverage and readouts.
- [x] Verify and document discriminating follow-ups, limitations and reproducible results.

**Review.** [Report](../experiments/2026-12-29_2220_codex_hitlist-affinity-audit/README.md) reconciles 107,108 source IDs. The repeated CPU run gave identical score and subgroup ledgers. Lint passed and 1,352 tests passed. Preserve the native control pending migration and independent replication.

## 2026-12-30 Codex · Presto consolidation and Hitlist v20 issue audit

Audit the active checkout at `507fdad2` for one supported model, one training entry point
and faithful use of the Hitlist v20 release. Deliver actionable GitHub issues. Keep frozen
experiments, existing local changes, runtime code and datasets intact. Use source inspection,
release metadata, and synthetic unit fixtures. Do not open canonical TEST or launch training.

- [x] Compare the current branch, public issues and active PRs. Locate v20 and establish its actual schema and required inputs.
- [x] Trace model construction, public configuration, CLI defaults, checkpoint loading and installed documentation. Identify redundant paths and dead options.
- [x] Trace release admission, splits, sampling, collation, label masks and loss dispatch. Check suspected failures with minimal synthetic cases and distinguish unverified risks.
- [x] Run `./lint.sh` and `./test.sh`, investigate relevant failures and review the working tree.
- [x] Deduplicate, file and read back scoped issues with evidence, priorities and acceptance tests. Record the review here.
- [x] Follow up on the concurrent schema-12 regression test. Use exact array comparisons
  for the four intensity and rank arrays if still needed. Preserve the fixture, loader
  and other ongoing edits, then recheck the loader, cache and eligibility tests.

**Review.** Filed and read back [tracker #314](https://github.com/pirl-unc/presto/issues/314)
and its 14 implementation issues (#300–313). The tracker sequences validation and
cache correctness, a single model factory and trainer, then removal of unused paths
and obsolete instructions. Findings refer to `507fdad2`. Synthetic cases and read-only
v20 TRAIN projections (Hitlist 2.248.0, schema 12) identified 39,033 candidate array
holdouts before run-specific filters and a reproducible DIA/DDA fallback overlap.
These checks do not establish effects on past runs. No job was submitted or canonical
TEST data accessed.

The initial lint run passed and the full suite passed 431 tests. Concurrent changes
arrived during the audit. With the newer code, mocked help made zero calls, seven
steps reached the stub, both XS widths were 64, and the indirect sampler admitted
two rows in the synthetic case. A case-sensitive dataset exclusion still gave 11
cached rows versus 7 fresh. Added that regression to [#301](https://github.com/pirl-unc/presto/issues/301).

Fixed ambiguous NumPy array assertions and formatted the new schema-12 test.
All 17 focused tests and the test file's Ruff checks passed. The latest repository
lint run reported four E501 lines in concurrent edits to `data/hitlist_v2_loader.py`
and `training/train_config.py`. Left runtime edits to their authors.

## 2026-12-31 · Storage triage and Hitlist test writes

- [x] Check free space, APFS, temporary data, caches, releases and worktrees.
- [x] Locate the active writer. Clean only verified, unused Hitlist scratch files.
- [x] Replace the full-corpus test cache and second export in Hitlist, preserving
  the data checks and grouping the fixture on one worker. See the detailed plan
  in Hitlist tasks/todo.md and [#1868](https://github.com/pirl-unc/hitlist/issues/1868).
- [x] Measure isolated test storage, recheck free space and record limitations.

### Review

Removed a closed pytest Arrow export (9,145,885,386 bytes), an orphaned
Hitlist contributor database (5,391,372,288 bytes) and three abandoned
pytest runs (374,014,388 bytes). Together they accounted for 13.89 GiB.
No process needed to be stopped. Kept release bundles, staging inputs and
existing worktrees. Hitlist releases v15–19 occupied about 6.9 GiB, and
26 linked worktrees accounted for about 25.2 GiB across the repositories.

The Hitlist tests now keep one export in memory, check all rows in bounded
Parquet batches and free passing test directories. The 82 focused cases
passed with a sampled peak of 17.1 MB and no files left in their scratch
directory. The 950 MB macOS/Linux guard applies per file. Sampling measures
space in use and cannot establish cumulative bytes written.

The Hitlist unit run started before the last fixture reductions and peaked
at 543 MB. It reported 5,839 passes and one metadata mismatch that passed
on rerun after refreshing package metadata. The real full-data shard was
blocked by the memory preflight (3.06 GiB available, 24 GiB needed). Disk
space recovered to about 35 GiB free, including other system activity.

### 2026-12-31 · Remove unused environments and verified extractions

- [x] Recheck the 23 listed release and test environments for live users,
  project references, tracked files and unexpected contents. Keep shared
  and current environments, logs and other outputs.
- [x] Compare the ten ignored extractions with their precise ZIP members
  in a stream. Keep all archives and skip mismatches or active files.
- [x] Delete only verified candidates. Recheck paths, Git state and free
  space, separating removed file sizes from immediate disk recovery.

#### Review

Removed 22 obsolete release and test environments (21.49 GiB) and ten
ignored extracted files (15.58 GiB). All ten matched the six retained
ZIPs byte for byte. The three CSVs under `data/iedb` matched the CEDAR
ZIPs. MHCgnomes' `evaluation/tcell.csv` matched `tcell_full_v3.csv`
inside `evaluation/tcell.zip`. No tracked files were deleted.

Retained Oncoref's `tmp/normal-atlas-venv`, which is referenced by a current
script, and the Vaxrank test environment's `environment.json` inventory.
APFS reported about 31 GiB free after cleanup. A pre-cleanup local Time
Machine snapshot was still present. Shared blocks and snapshots can defer
or reduce physical recovery. No snapshots were removed.
