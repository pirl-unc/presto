# Upfront Fix Spec — Wave G Pre-Relaunch P0/P1 Code Audit Fixes

- **Date:** 2026-12-31
- **Base Commit:** `31571274` (code commit `0b0ebfcb` + Wave F closeout / Wave G registration)
- **Scope:** Fix all 10 verified P0/P1 bugs (plus 4 targeted P1/P2/P3 fixes) uncovered by the adversarial code audit of `0b0ebfcb` across `models/`, `training/`, `data/`, and `scripts/`, add targeted regression tests, pass `./lint.sh` and `./test.sh`, commit cleanly, and relaunch all 4 full-epoch Hitlist `v20` Wave G arms (`G0`–`G3`) on fresh GCP Flex-Start `H100` VMs with a fresh GCS run prefix.

---

## P0 — Model Correctness & Scientific Signal Fixes

1. **`aux_every_k_steps=2` VDJdb all-positive BCE leak + `0.5×` `apc_contrast` + FAMO absent-logit drift + `allele_swap_pool` half-observation**
   - `training/v8_step.py`: add `tcr_infonce_configured: bool = False` and `aux_weight_mult: float = 1.0` parameters to `train_step_v8(...)`.
     - Pass `has_tcr_infonce=bool(use_tcr or tcr_infonce_configured)` to `_build_v8_plan(...)` so even steps (`tcr_infonce_weight=0.0`) still skip all-positive VDJdb `tcr_binding` BCE when symmetric InfoNCE is configured for the run.
     - Scale FAMO-weighted `apc_contrast` by `float(aux_weight_mult)` when `apc_pert` is active so odd-step `aux_every_k_steps=2` preserves `1.0×` expected APC supervision instead of `0.5×`.
   - `training/famo.py`: in `FAMOBalancer.update()`, re-center logits strictly over `present` families (`delta_mean = new_mean_present - old_mean_present` subtracted only from `f in present`) so absent families (such as `apc_contrast` on even steps) experience exact `0.0` drift while preserving exact zero-sum deviation over all families.
   - `scripts/runplz_presto_v6.py`:
     - Pass `tcr_infonce_configured=bool(float(tcr_infonce_weight) > 0.0 and stg["enable_tcr"])` and `aux_weight_mult=aux_w_mult` to `train_step_v8(...)`.
     - On even steps (`not run_aux_step`), still call `allele_swap_pool.observe_batch(raw_batch)` while keeping `as_groups = []` so the pool observes 100% of monoallelic positives.

2. **`D_D2` + `tcr_pep_attn` train/eval mismatch (638× paired-TCR collapse) & full-batch `z_tcr_pep_surf` waste**
   - `models/presto_v8.py`:
     - Include `"tcr_response"` in `need_tcr_pep_surf` (`("tcell_response", "tcr_binding", "tcr_response")`).
     - Scope `_encode_core_rel_tcr_surface(...)` strictly to the subset of unique pairs referenced by T-cell/TCR rows (unless `compute_tcell_candidates and not self.training`), scattering into a `[U_pair, d]` buffer (or full slice when all pairs needed) so training skips ~96% of non-T-cell pairs (~10 GB VRAM saved on `G3`) with exact numerical parity.
     - Include `enc_states` in `return_aux_cache=True` output when `tcr_pep_attn is not None` so Phase-A fused TCR InfoNCE can call `_apply_tcr_pep_attn` with zero redundant encoding.
   - `training/v8_contrasts.py`:
     - In `compute_v8_tcr_infonce_loss(...)`:
       - On the `else` (`mb > 1` / non-reused) branch, pass `compute_core_rel_recog=True` to `_encode_binding_pairs(...)` and add `model._encode_core_rel_tcr_surface(...)` to `zb_in` whenever `model.tcr_core_surf_proj is not None`.
       - On BOTH branches (`can_reuse_main` and fallback), apply `model._apply_tcr_pep_attn(...)` to the `M×M` paired `(zb_e, zt_e, zcr_e)` tensor before `model.recog_interact(...)`, restoring exact `< 1e-5` parity with `forward_batch` and `predict_panel`.

3. **Multi-allele (`MA-I` / `MA-II`) lagging `SA-I` / `SA-II` — 3 concrete bugs + P3 register calibration**
   - `training/shared_bank_negatives.py`: scale per-bag hard decoy quota `bag_k_hard` with bag cardinality `|A|` (`min(max(eff_k_hard, eff_k_hard * min(len(bag_al_keys), 4)), max(eff_k_hard, k_neg - max(10, k_neg // 3)))`, capped at `<= 28` for `k_neg=50`) so 6-allele diploid bags receive ~4–5 hard decoys/allele instead of 1.3/allele while preserving ≥22 fresh uniform/length-matched decoys per bag and drawing strictly from the existing step-shared `step_hard_by_allele` pools (minimal `U_pair` overhead).
   - `models/presto_v8.py`:
     - Replace `raw_b - mean_A(raw_b)` in `_compute_bag_centered_locus_bias(...)` with exact copy-number-conserving `log_softmax_A(raw_b) + log(|A|)` (`sum_{a in A} exp(bias_a) == |A|`, `0.0` on `|A| == 1` and equal-locus bags, zero Jensen inflation/shrinkage, concave EM positive-bag gradient `w_a - pi_a`).
     - In `forward_shared_bank_decoys(...)`, pass `detach_locus_prior=True` into `_aggregate_stage3_bags(...)` so 50:1 decoy bags use the exact forward `c_pres_locus_bias` without biased hard-decoy negative gradients inverting `HLA-C > HLA-A`.
     - In `_score_stage3_candidates(...)` + `_aggregate_stage3_bags(...)`: separate WT loading (`c_pres_wt = c_pres_phys + c_delta_wt`) from perturbation shift (`c_delta_ctx`). When `use_bag_langmuir` is True, apply `_apply_bag_langmuir_floor` to the WT bag `lse(c_pres_wt + bias)` and then add the unattenuated perturbation shift `lse(c_pres_wt + c_delta_ctx + bias) - lse(c_pres_wt + bias)` AFTER the floor so B2M/TAP1/CIITA/HLA-DOA KOs and IFNG are never clamped by `pi_bg`, while WT behavior (`c_delta_ctx == 0`) stays 100% exact.
   - `models/v8_binding.py`: align `reg_cand_log_kd` to `boltzmann_fe` by subtracting each pair's expected candidate steric offset `expected_cand_e - boltzmann_fe` (`e_cand - E_w[e_cand] + boltzmann_fe`), preserving exact within-pair register energy differences while eliminating the `-0.25 * e_geom` overhang bias in `_calibrate_register_kds`.

4. **343k Østerbye Class II microarray rows fed RAW 0–255 fluorescence + FAMO cap**
   - `data/integrity_gates.py`: in `resolve_target_fail_closed(...)`, transform linear fluorescence / count / peak-area `pmhc_quantity:*` endpoints (`pmhc_quantity:peptide_microarray`, or `unit_l in ("au_8bit_fluorescence", "rfu", "fluorescence_intensity", "mfi", "read_count", "peak_area")` when `value >= 0`) via `math.log10(1.0 + max(0.0, vf))` with normalized unit `"log10_1p_fluorescence"` / `"log10_1p_quantity"` (preserving `raw_value_preserved` & `raw_unit_preserved`; strictly monotone so `Spearman == +1.0` parity passes).
   - `data/arrow_pool.py`: record `quantity_contract["transform"] = "log10_1p"` for `log10_1p_*` units instead of `"identity"`.
   - `data/indirect_assay_pairs.py`: include `"peptide_microarray_fluorescence"` and `"au_8bit_fluorescence"` in `YEAST_CONTINUOUS_UNITS` / `_build_family_index(family="yeast_display")` using `math.log10(1.0 + max(0.0, vf))`.
   - `scripts/runplz_presto_v6.py`: raise `protected_core_famo` `yeast_continuous` cap from `0.045 → 0.08` (prior `0.05`, min `0.015`).

5. **Class II KO constant collapse + two broken causality scorecard checks**
   - `models/v8_context.py`: remove the gene-independent `+ self.state_mod(sf_t)` additive shortcut in both `PhysiologicalContextEncoder.forward_collated` and `forward_batch`, keeping strictly gene-sequence-grounded `contrib = p_h * torch.tanh(self.state_gate(sf_t))` (exact `0.0` at WT, distinct per gene across B2M/CIITA/HLA-DOA/TAP1, antisymmetric KO vs OE). Drop unused `self.state_mod` parameter and ignore legacy `ctx_encoder.state_mod.weight` in `PrestoV8._load_from_state_dict` for backward checkpoint compatibility.
   - `training/v6_release_gates.py` & `training/sota_scoreboard.py`:
     - Compute `max_pos_shift = max(0.0, c1_pres_d, c1_phys_d, c2_pres_d, c2_phys_d)` alongside `max_abs_shift`, and check `flank_missingness_no_shortcut` one-sided (`max_pos_shift < 0.25`) so real biological Class II cathepsin cleavage (`no_flank - with_flank < 0`) is never penalized as a shortcut.
     - Expand the T-cell assay non-collapse panel (`tc_panel`) from `n=10` to `n=30` deterministic diverse Class I + Class II peptides so `sol_vs_act_spearman` is statistically stable.

6. **`D_B3` (`shared_rope_adapter_detach_fly`) disabling `ms_physics_direct_weight=0.25`, dead `ms_adapter.` optimizer routing, and DIA-DDA stem gradient leak**
   - `models/v8_config.py`: add `@property def has_ms_adapter_or_dedicated(self) -> bool` (`encoder_mode in ("dedicated", "shared_rope_adapter", "shared_rope_adapter_detach_fly")`) and `@property def has_isolated_ms_flyability(self) -> bool` (`encoder_mode in ("dedicated", "shared_rope_adapter_detach_fly")`).
   - `training/v8_losses.py`: gate `ms_physics_direct_weight` on `bool(model.config.has_isolated_ms_flyability)` so `D_B3` receives full direct MS physics gradients onto `ms_adapter` + RT/IM without leaking flyability into the shared stem.
   - `training/v8_optimizer.py`: route `ms_ded_prefixes` (including `ms_adapter.`) to `"ms_dedicated"` whenever `bool(model.config.has_ms_adapter_or_dedicated)` is True.
   - `models/presto_v8.py`: in `predict_ms_intensity_component(...)`, pass `detach_stem=bool(self.ms_adapter is not None and self.config.ms_encoder_mode == "shared_rope_adapter_detach_fly")` to `_encode_ms_peptides(...)` so DIA-DDA gradients never leak into the shared RoPE stem.

7. **Muon routing eroding PDB structural priors & jolting 11 zero-init 2D gates**
   - `training/v8_optimizer.py`:
     - Mark structural prior tables (`core_groove_gate`, `core_groove_gate_open`, `allele_gate_v`) as `no_wd=True` in `_classify_v8_param`.
     - Exclude structural prior tables (`core_groove_gate`, `allele_gate_u`, `allele_gate_v`) and all 11 zero-init 2D residual/FiLM/log-var gates (`mhc_s1_proj`, `mhc_s2_proj`, `n_exp_hbond_fuse.3`, `c_exp_hbond_fuse.3`, `film_gamma`, `film_beta`, `q5_rim_encoder.summary_mlp.4`, `q5_rim_encoder.attn_out`, `to_w_lv`, `mod_w_lv`) deterministically by name in `_is_muon_eligible` (resume-safe, zero runtime value dependence).

8. **`--thermodynamic-thermal-anchor` root-cause fix (`models/presto_v8.py`)**
   - Detach `hl_c` inside `_apply_thermodynamic_thermal` so thermal melt does not firehose gradients back into `half_life`/`log10_kd`, and replace saturated `td_raw * 25.0` with `td_raw * 5.0` inside `bound * tanh(raw_c / bound)`. Keep `thermal_anchor=False` in Wave G.

---

## P1 — Throughput (+20–30%), `torch.compile`, Crash & Resume Fixes

9. **Stale OOM peak VRAM trapping runs in `mb=2` + dead `BindingComputePolicy.backoff_for_oom()` + Conformer `conv_mult`**
   - `scripts/runplz_presto_v6.py`:
     - Move `torch.cuda.reset_peak_memory_stats(hw_profile.device_index)` INSIDE `for _oom_try in range(6):` right before `try:` so retries never read the failed attempt's 78 GB peak.
     - Persist `oom_backoff_level` in `AdaptiveMicrobatchController` and pass `train_exec_plan.backoff_for_oom(eff_backoff)` (Stage 1: drop `sb_skip_ckpt_budget → 0`; Stage 2: bump `oom_backoff_level` 1 → 2 to shrink `sb_pair`/`sb_pres`/`binding` chunks while staying in `mb=1`!; Stage 3: halve `micro_cap` only if backoff level 2 still OOMs; do not permanently cap `max_safe_cap` during warmup `step <= 20`).
   - `models/execution_policy.py`:
     - Lower `conv_mult` from `1.15 → 1.05` so `M + Conformer k=3` starts cleanly in `mb=1` on H100 (`initial_micro_cap >= 11,800`), and right-size initial `sb_skip_ckpt_budget` (`65536 → 24576` for `vpw >= 60`, `24576 → 0` for `vpw >= 30`) to prevent Step-1 OOMs across all 4 Wave G arms.
   - `models/presto_v8.py`, `models/v8_binding.py`, `models/binding_interfaces.py`:
     - Thread `binding_policy = execution_plan.binding` from `forward_batch` / `forward_collated` / `forward_shared_bank_decoys` into `_encode_binding_pairs` → `q0_sliding_head.forward(..., binding_policy=...)` → `pfr_rim_attn.forward(..., binding_policy=...)` and `direct_bilinear` so `BindingComputePolicy.backoff_for_oom()` actually shrinks binding chunk sizes on OOM.

10. **`torch.compile` 8-way Frame-1 collision + FP32 eval eager-fallback storm + unfused BF16 RMSNorm + 4 targeted P1/P2 fixes**
    - `models/execution_policy.py`: raise `configure_dynamo_for_v8(min_cache_size_limit=128)` (`cache_size_limit` and `recompile_limit` >= 128) and compile each `nn.Sequential` target via an isolated uniquely-named `forward` code object (`types.FunctionType(nn.Sequential.forward.__code__.replace(co_name=...), ...)`) so the 8 `nn.Sequential` leaves never collide on Dynamo Frame 1 (preserving 100% `state_dict` parity).
    - `training/runner_eval.py` & `scripts/runplz_presto_v6.py`: add `use_bf16: bool = False` to `evaluate_v6_suites(...)` and run in-loop Step-800/1600/2400 eval + post-eval probes under `torch.autocast("cuda", dtype=torch.bfloat16)` when `can_bf16` is True, eliminating the FP32 eval recompile storm while preserving FP32 default for standalone callers/tests.
    - `models/binding_interfaces.py`: add `FastRMSNorm` (identical `weight` parameter name for `strict=True` parity with `nn.RMSNorm`, casting `weight` to `x.dtype` before `F.rms_norm`) and use it in `make_norm_layer` and QK-Norm so PyTorch 2.9 BF16 autocast dispatches cleanly to the fused CUDA/Triton RMSNorm kernel with zero warnings.
    - `models/presto_v8.py:3246`: guard `cached_temps` in `forward_shared_bank_decoys` on `cache_indexed_by_pos_slot` (`cached_temps` directly when `True`, else `cached_temps.index_select(0, sb_d.pos_row_indices)`).
    - `scripts/runplz_presto_v6.py:2867`: strip volatile `run` keys (`resume_from`, `auto_resume`, `warm_start_from`, `local_data_dir`, `steps`, `eval_every_steps`, `sync_volume`) from `continuation_fingerprint["train_config"]["run"]` so `--resume-from` works cleanly.
    - `data/tensor_batch.py:725`: accept optional `rng: random.Random | None = None` in `collate_observations_to_v8_batch` (falling back to a local `random.Random`) and replace global `torch.rand((), device="cpu")` for `charge_dropout_p` with `rng.random()`, eliminating background-thread RNG mutation.
    - `data/hitlist_v2_loader.py:3071-3090`: apply destination-stream-first I/L holdout (`use_il_yeast` + `_apply_v2_il_holdout_filter(..., modality="yeast_display_binding")`) to `nonms_cap_idxs` routed into `"yeast_display_binding"`.
    - `training/v8_optimizer.py:15-60`: add `"ms_adapter."`, `"ms_biophys_layer."` to `grad_ms_obs` and `"reg_pres_"`, `"allele_locus_expr_prior."`, `"presentation_"` to `grad_presentation` in `v8_stage_grad_norms`.

---

## Verification & Clean Wave G Relaunch

1. Add focused unit/regression tests in `tests/test_wave_g_p0_p1_fixes.py` covering EVERY single fix (1 through 10 + P2/P3 items) including exact train/eval parity on `D_D2` + `tcr_pep_attn`, zero VDJdb BCE leak on even steps, FAMO absent-family invariance, `bag_locus_logsumexp` copy-number conservation + KO non-clamping + detached decoy locus prior, microarray `log10(1+x)` transform, gene-distinct Class II KOs, `D_B3` `ms_physics_direct_weight` + DIA-DDA detach, Muon zero-init & structural prior exclusion, 3-stage OOM controller + `BindingComputePolicy` threading, isolated `Sequential` Dynamo compile, `FastRMSNorm` parity, Phase-B thermal OOB safety, continuation fingerprint resume safety, and thread-safe `charge_dropout_p`.
2. Run `./lint.sh` (`ruff check`, `ruff format --check`, `ty check --error-on-warning`) and full `./test.sh` — 100% green.
3. Commit all fixes cleanly, mark aborted `2026-12-31_0800_antigravity_v9-wave-g-v20-full-epoch-gcp` as superseded at Step ~115, create clean `2026-12-31_HHMM_antigravity_v9-wave-g-clean-v20-full-epoch-gcp` with a fresh GCS prefix (`gs://pirl-presto/runs/2026-12-31_...`), package & launch all 4 full-epoch `H100` arms (`G0`–`G3`), and verify live boot + Step-1/25 steady-state telemetry (`mb`, VRAM, `s/step`, zero `RMSNorm`/recompile warnings).
