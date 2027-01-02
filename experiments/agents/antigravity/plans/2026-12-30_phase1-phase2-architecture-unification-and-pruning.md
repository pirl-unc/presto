# 2026-12-30 Presto Phase-1 Unification & Phase-2 Legacy Pruning Plan

## Motivation & Baseline Audit
- Current repository size: `~235,000 LOC` (`116,900` core `models/`+`training/`+`data/`+`inference/`, `52,658` `scripts/`, `65,616` `tests/`).
- Four giant monoliths hold almost all active V8/V9 code:
  - `models/presto_v8.py` (`14,173 LOC`; `PrestoV8` alone `7,609 LOC / 58 methods`; `forward_batch` `1,963 LOC`; `PrestoV8Config` `97` fields)
  - `scripts/runplz_presto_v6.py` (`8,770 LOC`; `run_presto_v6` `5,482 LOC` in one function)
  - `training/train_v8.py` (`5,501 LOC`)
  - `data/` ingestion (`12,347 LOC` across 4 overlapping files)
- Major sources of bugs and maintenance drag:
  1. Stage 1→3 physics duplicated across `forward_batch`, `forward_shared_bank_decoys`, `_predict_panel_eval_body`, and `_predict_binding_or_stability_batch`.
  2. `22` parallel `collated is not None / else` branches inside `forward_batch` and `forward_peptide_ms_batch`.
  3. `13` historical `VALID_Q0_ARCHS` binding heads + `~50` superseded config flags (`~3,000+ LOC`).
  4. `~30,000+ LOC` of fossilized pre-V8 generations (`models/presto.py`, `models/presto_v6.py`, `training/modular*.py`, `training/train_v6.py`, `training/holdout_eval.py`, `data/build_wave9*.py`, `data/build_wave10*.py`, obsolete `scripts/closeout_wave_*.py` & `scripts/modal_*_wave_*.py`, `inference/predictor.py`).

## Phase 1 — Safe Unification & Modularization (Zero External/Codex Breakage)

### Guarantees
- **100% `state_dict` compatibility (`strict=True`)** on every existing V8/V9 checkpoint (exact `nn.Module` attribute names preserved).
- **100% backward-compatible imports**: `models/presto_v8.py` and `scripts/runplz_presto_v6.py` re-export every public and internal symbol moved into stage/runner submodules.
- **Exact `run_presto_v6(...)` signature preservation**: GCP launchers inspect `inspect.signature(runner.run_presto_v6)`.
- **Bit-for-bit / `<1e-6` numerical & gradient parity** verified by automated tests across positives, shared-bank decoys, panel eval, binding/stability eval, and auto-collated vs pre-collated calls.

### Deliverables
1. **Parity Test Suite (`tests/test_v8_stage13_unification_and_collation.py`):**
   - Verifies exact parity of `forward_batch` positives vs `forward_shared_bank_decoys` vs `predict_panel` across standard loading, P3 register-preserving loading, `bag_langmuir_logsumexp`, `bag_locus_logsumexp`, `openness_gated_pres_ctx`, `erap_kinetics`, `temp_c=65°C` Boltzmann thermal survival, and Arrhenius `4–37°C` kinetics.
   - Verifies exact parity of `forward_batch(rows)` vs `forward_collated(...)` and `forward_peptide_ms_batch(rows)` vs pre-collated across all endpoints & `D_A2`/`D_B3`/`D_C1b`/`D_C2b`/`D_D2`.
2. **Unified Stage 1→3 & MS Kernels on `PrestoV8`:**
   - `_calibrate_register_kds(binding_outputs, kd_u_mu)`
   - `_build_mhc_ectodomain_state(...)`
   - `_score_stage3_candidates(...)` (called directly by `forward_batch` and via 3-line checkpoint wrapper by `forward_shared_bank_decoys`)
   - `_aggregate_stage3_bags(...)` (called identically by `forward_batch` and `forward_shared_bank_decoys`)
   - `_score_ms_flyability(...)` (called identically by `forward_batch`, `forward_peptide_ms_batch`, and `forward_shared_bank_decoys`)
3. **Auto-Collation at Entry (Delete All 22 `collated is not None / else` Branches):**
   - `forward_batch` and `forward_peptide_ms_batch` auto-collate `rows` once via `collate_observations_to_v8_batch` when `collated is None`, removing all 22 non-collated branches while keeping external shims (`_encode_all`, `_encode_processing_junctions`, `ctx_encoder.forward_batch`) intact.
4. **Split `models/presto_v8.py` into Clean Stage Modules (with full re-exports):**
   - `models/v8_config.py` — constants, `PrestoV8Config`, `V8Prediction`, head resolvers, bag aggregation & deadzone gate helpers
   - `models/v8_binding.py` — Stage 1 binding heads, groove blocks, `GrooveSurfaceTransformer`, register decoding & slot entropy helpers
   - `models/v8_context.py` — `InteractionNode`, `ZeroAtWTContextModulator`, `ContinuousAssayModulator`, `_PhysicalIonMobilityHead`, `OutputTypeEmbedder`, `HeteroscedasticAssayReadout`, `PhysiologicalContextEncoder`, `_WideFlankConv`, `ProteinPoolCNN`, `_PackedResidues`, `_LocalizedTCRAttention`, `Q5RimEncoder`, `TeacherAssayHeads`
   - `models/v8_priors.py` — `initialize_v8_structural_priors`, `clean_v8_state_dict`, `compile_v8_submodules`, `_add_allele_panel`
   - `models/v8_panel.py` — panel prediction & fast bilinear proxy mixin (`_V8PanelMixin`)
   - `models/presto_v8.py` — core `PrestoV8` DAG + full re-exports
5. **Split `scripts/runplz_presto_v6.py` into Clean Runner Modules (with full re-exports):**
   - `training/runner_allocation.py` — `RunnerBatchAllocationConfig`, `StepStreamAllocation`, `RunnerBatchAllocator`, coverage/aux sampling & pool cap helpers
   - `training/runner_eval.py` — `evaluate_v6_suites`, `validate_part_b_suite`, `resolve_part_b_inputs`, stability supplement merging
   - `training/runner_checkpoints.py` — `save_v6_checkpoint`, `restore_v6_checkpoint`, `resolve_auto_resume_checkpoint`, `resolve_v6_model_config`, `resolve_run_identity`, `resolve_training_shard_dirs`, `_detect_backend`, `fetch_volume_file_safe`
   - `scripts/runplz_presto_v6.py` — clean training loop & CLI `main()` preserving exact `run_presto_v6` signature + re-exports

## Phase 2 — Legacy Stack & Dead-Head Pruning (After Wave M-Part 2 & Wave D Close Out)
1. **Close out Wave M-Part 2 (`M2b_bag`) & Wave D (12 arms)** so winning defaults (`rope`, P3, P4, `M3b` `exp_decay_hbond`, plus Wave D winners) are locked empirically.
2. **Retire dead `VALID_Q0_ARCHS` heads** (~10 superseded heads incl. `pocket_extractor`, `direct_xattn`, `pair_contact`, `poly_grid*`, `sliding_xattn`, `sliding_bidirectional`, `pairformer_monotone_dp`, `pairformer_sinkhorn`, `joint_transformer`, `_GrooveParameterizedCoreAttention`), keeping `sliding_softpocket` (`G1`) cleanly.
3. **Collapse superseded `PrestoV8Config` flags** (`97` → `~25–30` clean orthogonal knobs) with a backward-compatible `from_legacy_config_dict()` shim for loading historical checkpoints.
4. **Extract the ~300 LOC of V6 helpers** (`_segment_logsumexp_and_softmax`, `resolve_row_immune_species`, `AdaptiveMicrobatchController`, `_make_control_observation`, `build_v6_param_groups`, `is_unit_suspect_stability_row`, `EMA`) into shared V8/V9 utilities and decouple `PrestoV8`/`train_v8`/`runplz_presto_v6` completely from V6/modular modules.
5. **Delete/archive dead pre-V8 generations & one-off wave scripts (~30k+ LOC):**
   - `models/presto.py`, `models/presto_v6.py`, `training/train_v6.py`, `training/modular*.py`, `inference/modular.py`, `inference/predictor.py` (consolidated into `inference/v9_unified.py`)
   - `training/holdout_eval.py` (0 importers), `data/build_wave9*.py`, `data/build_wave10*.py`
   - Historical one-off `scripts/closeout_wave_*.py` / `scripts/modal_*_wave_*.py` / legacy `scripts/bench_*`
   - Prune legacy-only tests for deleted pre-V8 models and verify full `./lint.sh` + `./test.sh` green.
