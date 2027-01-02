# Hardware-Aware Runtime Planner & Correctness Hardening (Training + Inference)

- **Date:** 2026-12-28
- **Agent:** Antigravity
- **Branch:** `feat/tensor-collation-and-lab-digestion`
- **Base Commit:** `792b1611`

## 1. Problem Statement & Concrete Audit Findings

Recent throughput optimizations (`9a4d8de2` fused auxiliary passes, `792b1611` Hopper `grouped_mm`, bucketed widths, selective outer checkpointing, and `V8CompileRegistry`) delivered a `3.1×–3.5×` speedup on `H100!` (`J1` `3.74 s`, `J2` `4.21 s`, `J5` `4.47 s`), but a full cross-hardware correctness & generalizability audit uncovered nine concrete bugs and hardcoded assumptions across training and inference:

1. **CPU Crash in `build_v8_optimizer` (`training/train_v8.py:4984`):**
   `use_fused = bool(torch.cuda.is_available())` ignores the model's actual device. Instantiating a CPU model on a GPU host crashes `AdamW(..., fused=True)`.
2. **Hardcoded `device 0` Queries (`training/train_v8.py:4057`, `scripts/runplz_presto_v6.py:3077,6633,6752`):**
   Uses `torch.cuda.get_device_properties(0)` and `torch.cuda.max_memory_allocated()` without passing the model's actual CUDA device index (`next(model.parameters()).device.index`), breaking multi-GPU / `cuda:1` runs.
3. **Hardcoded `pin_memory=True` (`scripts/runplz_presto_v6.py:6424,6451,6629`):**
   Calls `.pin_memory()` unconditionally even when running on CPU or Apple MPS.
4. **Incomplete `grouped_mm` Self-Test Probe (`models/presto_v8.py:657`):**
   Tests only leading empty group `[0, 7, 19]` and forward output parity; does not test middle/trailing empty groups (`[0, 7, 7, 13, 19, 19]`) or backward gradient numerical parity (`a.grad`, `b.grad`), and lives outside `models/execution_policy.py`.
5. **Coarse 3-Bucket `BindingComputePolicy` Ignoring `d_model`, `SM`, and `H200/B200` (`models/execution_policy.py:132-193`):**
   Buckets only `>=70 / >=35 / <35 GB` without scaling by model width/depth (`d_model`, `n_layers`), architecture (`pairformer` vs `sliding_bidirectional` vs `sliding_softpocket_fixed`), or SM capability (`T4 SM7.5` vs `L4 SM8.9` vs `A100 SM8.0` vs `H100 SM9.0` vs `H200 141GB`). Also `sliding_xattn` (`models/presto_v8.py:2284`) still hardcodes `c_chunk = 512 / 2048`.
6. **Scattered Magic Numbers for Shared-Bank Chunking & Phase-A Fusion (`training/train_v8.py:4054-4076`, `models/presto_v8.py:9339-9360`):**
   `forward_shared_bank_decoys` infers VRAM indirectly from `eff_pair_chunk >= 8192 and d_model < 384`, and `train_step_v8` hardcodes `_dev_vram_gb >= 70.0` + `d_model < 384` + `len(rows) <= 8192`, preventing `L_15M` from unlocking Phase-A fusion on 141 GB H200 while lacking OOM backoff on tight 16–24 GB GPUs.
7. **Slow Multi-Retry OOM Recovery (`training/train_v6.py:1597`, `scripts/runplz_presto_v6.py:6739`):**
   When `micro_cap = 10240` and `len(batch) = 2048`, `on_oom()` halves `10240 -> 5120 -> 2560` (all still `>= 2048`, wasting 2–3 repeated OOMs!), and `shared_bank` chunking + Phase-A fusion never back off on OOM retry.
8. **Non-Portable `torch.autocast` When Disabled (`training/train_v8.py:3970`):**
   Instantiates `torch.autocast(device_type=dev_type, ..., enabled=False)` directly instead of `contextlib.nullcontext()` when AMP is disabled.
9. **Unchunked, Uncollated, FP32-Only Inference (`inference/v9_unified.py:689`, `models/presto_v8.py:10479`):**
   `PrestoV9Unified.batch()` runs the entire request list in one uncollated `forward_batch(..., compute_receptors=True)` call under `@torch.no_grad()` with zero chunking, zero OOM backoff, zero GPU AMP autocast, and always computes receptors even for pure binding/presentation/MS queries. `PrestoV8.predict_panel()` likewise runs unchunked on arbitrarily large row lists.

## 2. Proposed Architecture (`models/execution_policy.py`)

Consolidate all hardware probing and runtime planning into one pure, testable, device-agnostic module (`models/execution_policy.py`):

### 2.1 `HardwareProfile` (frozen dataclass)
Captured once per target `torch.device` via `HardwareRuntimePlanner.probe_hardware(device)` (and constructible directly for synthetic multi-hardware testing & offline planning):
- `device_type: Literal["cuda", "mps", "cpu"]`
- `device_index: int | None`
- `device_name: str`
- `sm_major: int`, `sm_minor: int`
- `total_vram_gb: float`
- `cpu_count: int`
- `supports_bf16: bool` (CUDA with native HW BF16: `sm_major >= 8` and `is_bf16_supported(including_emulation=False)`)
- `supports_fp16: bool` (CUDA with `sm_major >= 7`)
- `supports_tf32: bool` (CUDA with `sm_major >= 8`)
- `supports_grouped_mm: bool` (CUDA `sm_major >= 8` + verified forward & backward autograd probe with empty leading, middle, and trailing groups)
- `supports_fused_adamw: bool` (`device_type == "cuda"`)
- `supports_pin_memory: bool` (`device_type == "cuda"`)
- `supports_torch_compile: bool` (`device_type == "cuda"` and `sm_major >= 7` and `callable(torch.compile)`)
- `sdpa_align_multiple: int = 8`

### 2.2 `ModelWorkloadSpec` (frozen dataclass)
- `d_model: int = 256`, `n_layers: int = 4`, `d_ff: int = 1024`, `binding_arch: str = "sliding_softpocket_fixed"`, `uses_direct_bilinear: bool = True`, `uses_shared_bank: bool = False`.
- `ModelWorkloadSpec.from_model(model)` extracts exact architecture & width from any `PrestoV8` / `PrestoV6` / module.
- `width_memory_scale = (max(64, d_model) / 256.0) ** 1.5 * (max(1, n_layers) / 4.0) ** 0.35`, plus architecture overhead multiplier (`1.25×` for `pairformer_*`, `1.20×` for `sliding_bidirectional`).
- Dimensionless effective memory headroom:
  - On CUDA: `vram_per_width = max(2.0, total_vram_gb - 4.0) / effective_memory_scale`.
  - On MPS / CPU: `0.0` (uses dedicated low-memory safe defaults).

### 2.3 Continuous, Monotonic `BindingComputePolicy`
Derived cleanly from `(HardwareProfile, ModelWorkloadSpec)` via `vram_per_width`:
- Smooth monotonic scaling across `>= 60` (H100-M, H200-M/L, B200), `>= 30` (H100-L, A100-40GB-M), `>= 16` (L4/A10G-M, H100-XL), `>= 8` (T4-M, L4-L), `< 8` (T4-L/XL, CPU, MPS).
- Preserves exact benchmarked H100! `v7` sweet spot for `M_5.3M` (`16384 / 32768 / ckpt=65536`) and `L_15M` (`8192 / 16384 / ckpt=32768`), unlocks wider chunks for `L_15M` on `H200 141GB`, and safely protects `16–24 GB` GPUs & `XL_32M`.
- Supports `resolve_binding_compute_policy(device, *, d_model=256, n_layers=4, binding_arch="")` (100% backward compatible with 1-arg callers) and `.backoff_for_oom(factor=0.5)`.

### 2.4 `TrainingExecutionPlan` & `InferenceExecutionPlan`
- **`TrainingExecutionPlan`**:
  - Precision: `amp_mode` (`"bf16" | "fp16" | "fp32"`), `use_bf16`, `use_fp16`, `use_grad_scaler`, `autocast_context()`.
  - Runtime knobs: `use_fused_adamw`, `pin_memory`, `prefetch_workers`, `allow_torch_compile`.
  - Microbatching: `initial_micro_cap`, `aimd_target_low`, `aimd_target_high`.
  - Shared-bank: `sb_pair_chunk_size`, `sb_pres_chunk_size`, `sb_cand_budget`, `sb_skip_ckpt_budget`, `fuse_shared_bank_phase_a_max_rows`, `should_fuse_shared_bank_phase_a(n_rows, n_chunks)`.
  - `backoff_for_oom(attempt)` disables Phase-A shared-bank fusion + skip-ckpt and scales down chunk budgets geometrically so OOM recovery succeeds on the very first retry.
  - `summary()` returns a single clean telemetry line logged at training startup.
- **`InferenceExecutionPlan`**:
  - Precision: `amp_mode`, `use_autocast` (`True` on CUDA BF16/FP16, `False` on CPU/MPS), `autocast_context(enabled=None)`.
  - Execution: `use_collated=True`, `row_batch_size`, `panel_batch_size`, `pin_memory`, `allow_torch_compile`, `binding: BindingComputePolicy`.
  - `backoff_for_oom(attempt)` halves `row_batch_size`, `panel_batch_size`, and `binding` chunk sizes cleanly.

## 3. Runtime Wiring Scope

1. **`models/execution_policy.py`**: Implement `HardwareProfile`, `ModelWorkloadSpec`, `TrainingExecutionPlan`, `InferenceExecutionPlan`, `HardwareRuntimePlanner`, centralized `probe_cuda_grouped_mm_autograd` (leading+middle+trailing empty groups + backward gradient parity check), and width-aware `resolve_binding_compute_policy`.
2. **`models/presto_v8.py` & `models/binding_interfaces.py`**:
   - Delegate `grouped_mm` probe to `models/execution_policy.py`.
   - Pass `d_model=self.d_model` into `resolve_binding_compute_policy` across `_DirectPocketBilinearModule`, `_SlidingRegisterBindingHead` (including `mode="xattn"`!), `PFRGrooveRimAttention`, and `PairformerMonotoneDPBindingHead`.
   - In `forward_shared_bank_decoys`, accept optional `cand_budget` and `skip_ckpt_budget` (defaulting from `HardwareRuntimePlanner.plan_training(self)` instead of guessing VRAM from `eff_pair_chunk >= 8192`).
   - In `PrestoV8.predict_panel`, add optional `batch_size: int | None = None` & `use_autocast: bool = False` (FP32 default preserves bit-for-bit test parity) with planner-driven chunking + automatic OOM backoff when `len(rows) > eff_batch_size`.
3. **`training/train_v8.py` & `training/train_v6.py`**:
   - Replace hardcoded `device 0` + `vram >= 70.0` + `d_model < 384` in `train_step_v8` with `HardwareRuntimePlanner.plan_training(model)` (accepting optional `execution_plan: TrainingExecutionPlan | None = None` so callers can pass an OOM-backed-off plan on retry!).
   - Use `contextlib.nullcontext()` when `not amp_enabled`.
   - Fix `build_v8_optimizer` to query `HardwareRuntimePlanner.supports_fused_adamw_for_model(model)` (checking actual parameter devices, never global `torch.cuda.is_available()`!).
   - Upgrade `AdaptiveMicrobatchController.on_oom(batch_rows=None)` so an OOM when `micro_cap >= batch_rows` immediately drops below `batch_rows` in one retry instead of wasting 2–3 redundant OOMs.
4. **`scripts/runplz_presto_v6.py`**:
   - Resolve `device`, `HardwareProfile`, and `TrainingExecutionPlan` once via `HardwareRuntimePlanner` (with startup telemetry print), drive `pin_memory`, `use_bf16`, `use_fp16`, `grad_scaler`, `allow_torch_compile`, `initial_micro_cap`, `aimd_target_high`, and device-indexed CUDA peak memory tracking, and pass `execution_plan.backoff_for_oom(_oom_try)` on OOM retry!
5. **`inference/v9_unified.py`**:
   - Add `HardwareRuntimePlanner.plan_inference(self.model)` to `PrestoV9Unified` (supporting `device="auto"` in `from_checkpoint`, `execution_plan` property, and `enable_compile()` honoring `plan.allow_torch_compile`).
   - Upgrade `PrestoV9Unified.batch()` to use `@torch.inference_mode()`, chunk by `plan.row_batch_size` (overridable via `batch_size`), gate `compute_receptors` strictly on whether any requested endpoint needs receptors (`multimer`, `tcell_response`, `tcr_binding`, `individual_response`), execute via `collate_observations_to_v8_batch` + `self.model.forward_collated(...)` under `plan.autocast_context(use_autocast)`, and automatically halve chunk size on `torch.OutOfMemoryError`!

## 4. Verification Plan

1. **New unit test suite `tests/test_hardware_runtime_planner.py`**:
   - Synthetic matrix across **7 hardware profiles** (`CPU-8core`, `MPS-16GB`, `T4-16GB-SM75`, `L4-24GB-SM89`, `A100-40GB-SM80`, `H100-80GB-SM90`, `H200-141GB-SM90`) × **4 model presets** (`S_2.6M`, `M_5.3M`, `L_15M`, `XL_32M`): verify AMP precision, `GradScaler`, `fused_adamw`, `pin_memory`, `grouped_mm`, `torch.compile`, monotonic scaling with VRAM & inverse scaling with `d_model`, and OOM backoff monotonicity.
   - Regression test for `build_v8_optimizer(cpu_model)` with `torch.cuda.is_available` monkeypatched to `True` (verifying `fused=False` and zero crash!).
   - Regression test for `AdaptiveMicrobatchController.on_oom(batch_rows=2048)` starting from `initial_cap=10240` (drops `< 2048` in 1 call!).
   - Exact forward & register parity test for `PrestoV9Unified.batch()` (chunked + collated + receptor-gated vs single-pass uncollated `forward_batch`, `<1e-5` parity) plus simulated `torch.OutOfMemoryError` automatic chunk backoff test!
   - Exact parity test for `PrestoV8.predict_panel()` chunked vs unchunked (`<1e-5` parity).
   - Edge-case verification of `max_p` bucketing across `sliding_xattn`, `sliding_softpocket`, `sliding_softpocket_fixed`, and `sliding_bidirectional`.
2. **Existing regression suites**: `tests/test_shared_bank_50x_negatives.py`, `tests/test_register_output_and_teacher_heads.py`, `tests/test_v9_synthesis_and_mhcseqs261.py`, `tests/test_v9_clean_naming_and_pure_fixes.py`, `tests/test_tensor_collation_and_lab_digestion.py`, `tests/test_binding_interfaces.py`.
3. **Static checks**: `ruff format --check`, `ruff check`, and `ty check --error-on-warning` across all touched files.
