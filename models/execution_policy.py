"""Unified hardware-aware runtime planner, shape bucketing, and compile registry for Presto.

Consolidates hardware capability probing, training & inference execution planning,
TensorCore-aligned bucketing, GPU-aware chunking/checkpointing, and TorchDynamo compilation
into one canonical, device-agnostic module:

  1. ``HardwareProfile`` & ``ModelWorkloadSpec``: Capture actual system/GPU characteristics
     (device type, SM architecture, VRAM, CPU cores, native BF16/FP16/TF32, verified
     CUDA ``grouped_mm`` autograd support, fused AdamW, pinned memory, ``torch.compile``)
     and model memory geometry (``d_model``, ``n_layers``, binding architecture).
  2. ``HardwareRuntimePlanner``: Computes ``TrainingExecutionPlan``, ``InferenceExecutionPlan``,
     and ``BindingComputePolicy`` monotonically from ``(HardwareProfile, ModelWorkloadSpec)``
     with built-in geometric OOM backoff (``backoff_for_oom``), replacing scattered VRAM
     magic numbers across training, shared-bank negative scoring, and inference.
  3. ``FixedBucketPadder``: Pads sequences and binding chunks to a small fixed set of
     multiple-of-8 widths (``PEPTIDE_BUCKETS = (16, 24, 32, 40)``), eliminating mid-run
     TorchDynamo dynamic-shape recompiles and unlocking TensorCore/Flash SDPA alignment.
  4. ``V8CompileRegistry``: Declaratively compiles all pure-tensor hot paths while preserving
     strict ``state_dict`` key compatibility and PyTorch 2.9/SymPy 1.14 safeguards.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from functools import lru_cache
import os
import types
from typing import Any, Literal, TypeVar

import torch
from torch import nn
from torch.nn import functional as F

PEPTIDE_BUCKETS: tuple[int, ...] = (16, 24, 32, 40)
AUX_SEQ_BUCKETS: tuple[int, ...] = (16, 32, 64, 96, 128, 256, 512)
# PyTorch's CUTLASS grouped_mm kernel checks `num_groups < 1024` (strictly less than 1024,
# so 1024 groups throws RuntimeError!). Cap at 512 and self-verify the boundary in our probe.
CUDA_GROUPED_MM_MAX_GROUPS: int = 512


_Chunk = TypeVar("_Chunk")


def is_out_of_memory(exc: RuntimeError) -> bool:
    """Backends may use either the PyTorch exception or a plain runtime error."""
    return isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower()


def iter_inference_chunks(
    total: int, limit: int, evaluate: Callable[[int, int], _Chunk]
) -> Iterator[tuple[int, int, _Chunk]]:
    """Yield successful slices in order. Retry only failed evaluations at a smaller width."""
    start = 0
    width = max(1, limit)
    while start < total:
        end = min(start + width, total)
        try:
            result = evaluate(start, end)
        except RuntimeError as exc:
            if end - start == 1 or not is_out_of_memory(exc):
                raise
            width = (end - start) // 2
        else:
            yield start, end, result
            del result
            start = end
            continue
        # Release the failed frame and its tensor references before recycling memory.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _align_int(value: float, multiple: int, *, minimum: int, maximum: int) -> int:
    m = max(1, int(multiple))
    rounded = int(round(float(value) / float(m))) * m
    return max(int(minimum), min(int(maximum), rounded))


def _piecewise_linear(x: float, knots: Sequence[tuple[float, float]]) -> float:
    if x <= knots[0][0]:
        return float(knots[0][1])
    for (x0, y0), (x1, y1) in zip(knots[:-1], knots[1:], strict=True):
        if x <= x1:
            t = (x - x0) / max(1e-9, x1 - x0)
            return float(y0 + t * (y1 - y0))
    return float(knots[-1][1])


class FixedBucketPadder:
    """Canonical multiple-of-8 length bucketing and SDPA alignment utilities."""

    PEPTIDE_BUCKETS: tuple[int, ...] = PEPTIDE_BUCKETS
    AUX_SEQ_BUCKETS: tuple[int, ...] = AUX_SEQ_BUCKETS

    @staticmethod
    def bucket_width(
        length: int,
        buckets: tuple[int, ...] = PEPTIDE_BUCKETS,
        *,
        overflow_multiple: int = 8,
    ) -> int:
        """Return the fixed padded width for ``length`` (guaranteed multiple of 8)."""
        ln = max(1, int(length))
        for b in buckets:
            if ln <= b:
                return int(b)
        mult = max(1, int(overflow_multiple))
        return ((ln + mult - 1) // mult) * mult

    @staticmethod
    def group_indices_by_bucket(
        lengths: Sequence[int],
        buckets: tuple[int, ...] = PEPTIDE_BUCKETS,
        *,
        overflow_multiple: int = 8,
    ) -> list[tuple[int, list[int]]]:
        """Group item indices by fixed padded width in ascending width order."""
        by_w: dict[int, list[int]] = {}
        for idx, ln in enumerate(lengths):
            w = FixedBucketPadder.bucket_width(
                int(ln), buckets=buckets, overflow_multiple=overflow_multiple
            )
            by_w.setdefault(w, []).append(idx)
        return sorted(by_w.items(), key=lambda kv: kv[0])

    @staticmethod
    def pad_right(
        tensor: torch.Tensor,
        *,
        dim: int,
        target_len: int,
        value: float = 0.0,
    ) -> torch.Tensor:
        """Right-pad ``tensor`` along ``dim`` to ``target_len`` (zero-copy when equal)."""
        cur = int(tensor.size(dim))
        if cur == int(target_len):
            return tensor
        if cur > int(target_len):
            return tensor.narrow(dim, 0, int(target_len))
        pad_r = int(target_len) - cur
        ndim = tensor.ndim
        norm_dim = dim if dim >= 0 else ndim + dim
        # F.pad takes (left, right) pairs starting from the LAST dimension
        pad_spec = [0] * (2 * ndim)
        pad_spec[2 * (ndim - 1 - norm_dim) + 1] = pad_r
        return F.pad(tensor, tuple(pad_spec), value=value)

    @staticmethod
    def pad_to_multiple(
        tensor: torch.Tensor,
        *,
        dim: int,
        multiple: int = 8,
        value: float = 0.0,
    ) -> tuple[torch.Tensor, int]:
        """Right-pad ``tensor`` along ``dim`` to a multiple of ``multiple``."""
        mult = max(1, int(multiple))
        cur = int(tensor.size(dim))
        rem = cur % mult
        if rem == 0:
            return tensor, 0
        pad_r = mult - rem
        return (
            FixedBucketPadder.pad_right(tensor, dim=dim, target_len=cur + pad_r, value=value),
            pad_r,
        )


@lru_cache(maxsize=16)
def probe_cuda_grouped_mm_autograd(device_index: int, dtype: torch.dtype) -> bool:
    """One-time self-test confirming CUDA ``grouped_mm`` forward+backward parity on this GPU.

    Verifies leading, middle, and trailing empty groups (``offs = [0, 7, 7, 13, 19, 19]``)
    with non-uniform upstream gradients against an FP32 eager reference so silent hardware or
    PyTorch kernel bugs fall back cleanly to eager einsum.
    """
    gmm = getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)
    if gmm is None or not torch.cuda.is_available():
        return False
    if dtype not in (torch.bfloat16, torch.float16):
        return False
    try:
        cap = torch.cuda.get_device_capability(device_index)
        if cap[0] < 8:
            return False
        dev = torch.device("cuda", device_index)
        tol = 1e-1 if dtype == torch.float16 else 5e-2
        with torch.enable_grad():
            a_base = torch.randn((19, 16), device=dev, dtype=dtype) * 0.5
            b_base = torch.randn((6, 16, 32), device=dev, dtype=dtype) * 0.5
            w_out = torch.randn((19, 32), device=dev, dtype=dtype) * 0.5
            a = a_base.detach().clone().requires_grad_(True)
            b = b_base.detach().clone().requires_grad_(True)
            # Group 0 empty (leading), 1 active [0:7], 2 empty (middle),
            # 3 active [7:13], 4 active [13:19], 5 empty (trailing).
            offs = torch.tensor([0, 7, 7, 13, 19, 19], device=dev, dtype=torch.int32)
            out = gmm(a, b, offs=offs)
            (out * w_out).sum().backward()

            a_ref = a_base.detach().float().clone().requires_grad_(True)
            b_ref = b_base.detach().float().clone().requires_grad_(True)
            ref = torch.cat(
                [
                    a_ref[:7] @ b_ref[1],
                    a_ref[7:13] @ b_ref[3],
                    a_ref[13:] @ b_ref[4],
                ],
                dim=0,
            )
            (ref * w_out.float()).sum().backward()

            if (
                not torch.isfinite(out).all()
                or a.grad is None
                or b.grad is None
                or a_ref.grad is None
                or b_ref.grad is None
                or not torch.isfinite(a.grad).all()
                or not torch.isfinite(b.grad).all()
            ):
                return False
            if float((out.detach().float() - ref.detach()).abs().max().item()) > tol:
                return False
            if float((a.grad.detach().float() - a_ref.grad.detach()).abs().max().item()) > tol:
                return False
            if float((b.grad.detach().float() - b_ref.grad.detach()).abs().max().item()) > tol:
                return False
            # Also verify the exact CUDA_GROUPED_MM_MAX_GROUPS boundary on this PyTorch/CUDA build
            a_lim = torch.randn((CUDA_GROUPED_MM_MAX_GROUPS, 16), device=dev, dtype=dtype) * 0.25
            b_lim = (
                torch.randn((CUDA_GROUPED_MM_MAX_GROUPS, 16, 16), device=dev, dtype=dtype) * 0.25
            )
            offs_lim = torch.arange(
                1, CUDA_GROUPED_MM_MAX_GROUPS + 1, device=dev, dtype=torch.int32
            )
            out_lim = gmm(a_lim, b_lim, offs=offs_lim)
            if not torch.isfinite(out_lim).all():
                return False
        return True
    except Exception:
        return False


@dataclass(frozen=True)
class HardwareProfile:
    """Captured capabilities of a target compute device (CUDA GPU, Apple MPS, or CPU)."""

    device_type: Literal["cuda", "mps", "cpu"]
    device_index: int | None
    device_name: str
    sm_major: int
    sm_minor: int
    total_vram_gb: float
    cpu_count: int
    supports_bf16: bool
    supports_fp16: bool
    supports_tf32: bool
    supports_grouped_mm: bool
    supports_fused_adamw: bool
    supports_pin_memory: bool
    supports_torch_compile: bool
    sdpa_align_multiple: int = 8

    @property
    def torch_device(self) -> torch.device:
        if self.device_type == "cuda" and self.device_index is not None:
            return torch.device("cuda", int(self.device_index))
        return torch.device(self.device_type)

    @property
    def usable_vram_gb(self) -> float:
        """Usable VRAM after reserving fixed CUDA driver, allocator, and optimizer headroom."""
        if self.device_type == "cuda":
            return max(2.0, float(self.total_vram_gb) - 4.0)
        if self.device_type == "mps":
            return max(2.0, float(self.total_vram_gb) * 0.65)
        return 0.0

    def summary(self) -> str:
        if self.device_type == "cuda":
            return (
                f"{self.device_name} (cuda:{self.device_index}, sm{self.sm_major}{self.sm_minor}, "
                f"{self.total_vram_gb:.1f}GB, bf16={self.supports_bf16}, "
                f"gmm={self.supports_grouped_mm}, compile={self.supports_torch_compile}, "
                f"cpus={self.cpu_count})"
            )
        if self.device_type == "mps":
            return (
                f"{self.device_name} "
                f"(mps, ~{self.total_vram_gb:.1f}GB unified, cpus={self.cpu_count})"
            )
        return f"{self.device_name} (cpu, cpus={self.cpu_count})"


@dataclass(frozen=True)
class ModelWorkloadSpec:
    """Architecture and width descriptors governing activation memory and compute chunking."""

    d_model: int = 256
    n_layers: int = 4
    d_ff: int = 1024
    binding_arch: str = "sliding_softpocket_fixed"
    uses_direct_bilinear: bool = True
    uses_shared_bank: bool = False
    conformer_kernel_size: int = 0

    @property
    def is_pairformer(self) -> bool:
        return "pairformer" in str(self.binding_arch)

    @property
    def is_bidirectional_sliding(self) -> bool:
        return str(self.binding_arch) == "sliding_bidirectional"

    @property
    def width_memory_scale(self) -> float:
        """Super-linear activation footprint scale relative to ``M_5.3M`` (``d=256, L=4``)."""
        w_scale = (max(64, int(self.d_model)) / 256.0) ** 1.5
        d_scale = (max(1, int(self.n_layers)) / 4.0) ** 0.35
        return max(0.5, float(w_scale * d_scale))

    @property
    def effective_memory_scale(self) -> float:
        arch_mult = 1.25 if self.is_pairformer else (1.20 if self.is_bidirectional_sliding else 1.0)
        conv_mult = 1.15 if int(self.conformer_kernel_size) > 0 else 1.0
        return float(self.width_memory_scale * arch_mult * conv_mult)

    @classmethod
    def from_model(
        cls,
        model: Any,
        *,
        uses_shared_bank: bool = False,
    ) -> ModelWorkloadSpec:
        cfg = getattr(model, "config", None)
        if cfg is None:
            return cls(uses_shared_bank=bool(uses_shared_bank))
        d_model = int(getattr(cfg, "d_model", 256) or 256)
        n_layers = int(getattr(cfg, "n_layers", 4) or 4)
        d_ff = int(getattr(cfg, "d_ff", d_model * 4) or (d_model * 4))
        conv_k = int(getattr(cfg, "conformer_kernel_size", 0) or 0)
        return cls(
            d_model=d_model,
            n_layers=n_layers,
            d_ff=d_ff,
            binding_arch="sliding_softpocket_fixed",
            uses_direct_bilinear=True,
            uses_shared_bank=bool(uses_shared_bank),
            conformer_kernel_size=conv_k,
        )


@dataclass(frozen=True)
class BindingComputePolicy:
    """Device- and width-aware chunking, checkpointing, and SDPA alignment policy for binding."""

    pair_chunk_train: int = 1024
    pair_chunk_eval: int = 2048
    pairformer_checkpoint_scope: Literal["none", "layers", "full_chunk"] = "full_chunk"
    pairformer_ckpt_pair_threshold: int = 512
    sliding_pocket_chunk_train: int = 2048
    sliding_pocket_chunk_eval: int = 4096
    sliding_xattn_chunk_train: int = 2048
    sliding_xattn_chunk_eval: int = 4096
    sliding_ffn_chunk_train: int = 8192
    sliding_ffn_chunk_eval: int = 16384
    sliding_ckpt_candidate_threshold: int = 16384
    sdpa_align_multiple: int = 8

    def backoff_for_oom(self, factor: float = 0.5) -> BindingComputePolicy:
        """Return a strictly tighter policy after an out-of-memory error."""
        f = max(0.125, min(0.9, float(factor)))
        return BindingComputePolicy(
            pair_chunk_train=max(
                128,
                _align_int(
                    self.pair_chunk_train * f, 64, minimum=128, maximum=self.pair_chunk_train
                ),
            ),
            pair_chunk_eval=max(
                256,
                _align_int(self.pair_chunk_eval * f, 64, minimum=256, maximum=self.pair_chunk_eval),
            ),
            pairformer_checkpoint_scope="full_chunk",
            pairformer_ckpt_pair_threshold=max(64, int(self.pairformer_ckpt_pair_threshold * f)),
            sliding_pocket_chunk_train=max(
                512,
                _align_int(
                    self.sliding_pocket_chunk_train * f,
                    256,
                    minimum=512,
                    maximum=self.sliding_pocket_chunk_train,
                ),
            ),
            sliding_pocket_chunk_eval=max(
                1024,
                _align_int(
                    self.sliding_pocket_chunk_eval * f,
                    256,
                    minimum=1024,
                    maximum=self.sliding_pocket_chunk_eval,
                ),
            ),
            sliding_xattn_chunk_train=max(
                512,
                _align_int(
                    self.sliding_xattn_chunk_train * f,
                    256,
                    minimum=512,
                    maximum=self.sliding_xattn_chunk_train,
                ),
            ),
            sliding_xattn_chunk_eval=max(
                1024,
                _align_int(
                    self.sliding_xattn_chunk_eval * f,
                    256,
                    minimum=1024,
                    maximum=self.sliding_xattn_chunk_eval,
                ),
            ),
            sliding_ffn_chunk_train=max(
                1024,
                _align_int(
                    self.sliding_ffn_chunk_train * f,
                    512,
                    minimum=1024,
                    maximum=self.sliding_ffn_chunk_train,
                ),
            ),
            sliding_ffn_chunk_eval=max(
                2048,
                _align_int(
                    self.sliding_ffn_chunk_eval * f,
                    512,
                    minimum=2048,
                    maximum=self.sliding_ffn_chunk_eval,
                ),
            ),
            sliding_ckpt_candidate_threshold=max(
                2048,
                _align_int(
                    self.sliding_ckpt_candidate_threshold * f,
                    1024,
                    minimum=2048,
                    maximum=self.sliding_ckpt_candidate_threshold,
                ),
            ),
            sdpa_align_multiple=self.sdpa_align_multiple,
        )


@dataclass(frozen=True)
class TrainingExecutionPlan:
    """Complete hardware- and workload-aware runtime contract for training steps."""

    hardware: HardwareProfile
    workload: ModelWorkloadSpec
    amp_mode: Literal["bf16", "fp16", "fp32"]
    use_bf16: bool
    use_fp16: bool
    use_grad_scaler: bool
    use_fused_adamw: bool
    pin_memory: bool
    prefetch_workers: int
    allow_torch_compile: bool
    initial_micro_cap: int
    aimd_target_low: float
    aimd_target_high: float
    sb_pair_chunk_size: int
    sb_pres_chunk_size: int
    sb_cand_budget: int
    sb_skip_ckpt_budget: int
    fuse_shared_bank_phase_a_max_rows: int
    binding: BindingComputePolicy

    def should_fuse_shared_bank_phase_a(self, n_rows: int, n_chunks: int) -> bool:
        """Whether Shared-Bank decoys can safely fuse into Phase A's single backward pass."""
        return (
            int(n_chunks) == 1
            and int(self.fuse_shared_bank_phase_a_max_rows) > 0
            and int(n_rows) <= int(self.fuse_shared_bank_phase_a_max_rows)
        )

    def autocast_context(self) -> AbstractContextManager[Any]:
        """Return a portable autocast context (``nullcontext`` when running FP32 / non-CUDA)."""
        if self.hardware.device_type == "cuda" and (self.use_bf16 or self.use_fp16):
            dtype = torch.bfloat16 if self.use_bf16 else torch.float16
            return torch.autocast(device_type="cuda", dtype=dtype, enabled=True)
        return nullcontext()

    def backoff_for_oom(self, attempt: int = 1) -> TrainingExecutionPlan:
        """Return a strictly tighter training plan after ``attempt`` OOM errors."""
        k = max(0, int(attempt))
        if k == 0:
            return self
        scale = 0.5**k
        return TrainingExecutionPlan(
            hardware=self.hardware,
            workload=self.workload,
            amp_mode=self.amp_mode,
            use_bf16=self.use_bf16,
            use_fp16=self.use_fp16,
            use_grad_scaler=self.use_grad_scaler,
            use_fused_adamw=self.use_fused_adamw,
            pin_memory=self.pin_memory,
            prefetch_workers=self.prefetch_workers,
            allow_torch_compile=self.allow_torch_compile,
            initial_micro_cap=max(
                64,
                _align_int(
                    self.initial_micro_cap * scale, 32, minimum=64, maximum=self.initial_micro_cap
                ),
            ),
            aimd_target_low=max(0.60, self.aimd_target_low - 0.04 * k),
            aimd_target_high=max(0.75, self.aimd_target_high - 0.04 * k),
            sb_pair_chunk_size=max(
                512,
                _align_int(
                    self.sb_pair_chunk_size * scale,
                    256,
                    minimum=512,
                    maximum=self.sb_pair_chunk_size,
                ),
            ),
            sb_pres_chunk_size=max(
                2048,
                _align_int(
                    self.sb_pres_chunk_size * scale,
                    1024,
                    minimum=2048,
                    maximum=self.sb_pres_chunk_size,
                ),
            ),
            sb_cand_budget=max(
                2048,
                _align_int(
                    self.sb_cand_budget * scale, 1024, minimum=2048, maximum=self.sb_cand_budget
                ),
            ),
            sb_skip_ckpt_budget=0,
            fuse_shared_bank_phase_a_max_rows=(
                self.fuse_shared_bank_phase_a_max_rows if k < 2 else 0
            ),
            binding=self.binding.backoff_for_oom(scale),
        )

    def with_sb_skip_ckpt_budget(self, budget: int) -> TrainingExecutionPlan:
        """Return a copy with an AIMD-adjusted shared-bank uncheckpointed candidate budget."""
        b = max(0, int(budget))
        if b == self.sb_skip_ckpt_budget:
            return self
        return TrainingExecutionPlan(
            hardware=self.hardware,
            workload=self.workload,
            amp_mode=self.amp_mode,
            use_bf16=self.use_bf16,
            use_fp16=self.use_fp16,
            use_grad_scaler=self.use_grad_scaler,
            use_fused_adamw=self.use_fused_adamw,
            pin_memory=self.pin_memory,
            prefetch_workers=self.prefetch_workers,
            allow_torch_compile=self.allow_torch_compile,
            initial_micro_cap=self.initial_micro_cap,
            aimd_target_low=self.aimd_target_low,
            aimd_target_high=self.aimd_target_high,
            sb_pair_chunk_size=self.sb_pair_chunk_size,
            sb_pres_chunk_size=self.sb_pres_chunk_size,
            sb_cand_budget=self.sb_cand_budget,
            sb_skip_ckpt_budget=b,
            fuse_shared_bank_phase_a_max_rows=self.fuse_shared_bank_phase_a_max_rows,
            binding=self.binding,
        )

    def summary(self) -> str:
        return (
            f"hw=[{self.hardware.summary()}] "
            f"model=[d={self.workload.d_model}, L={self.workload.n_layers}, "
            f"arch={self.workload.binding_arch}, "
            f"scale={self.workload.effective_memory_scale:.2f}x] "
            f"train=[amp={self.amp_mode}, fused_adamw={self.use_fused_adamw}, "
            f"pin={self.pin_memory}, micro_cap={self.initial_micro_cap}, "
            f"aimd={self.aimd_target_low:.2f}..{self.aimd_target_high:.2f}, "
            f"sb_pair={self.sb_pair_chunk_size}, sb_cand={self.sb_cand_budget}, "
            f"sb_skip_ckpt={self.sb_skip_ckpt_budget}, "
            f"fuse_sb_max={self.fuse_shared_bank_phase_a_max_rows}, "
            f"bind_pocket={self.binding.sliding_pocket_chunk_train}]"
        )


@dataclass(frozen=True)
class InferenceExecutionPlan:
    """Complete hardware- and workload-aware runtime contract for batched inference."""

    hardware: HardwareProfile
    workload: ModelWorkloadSpec
    amp_mode: Literal["bf16", "fp16", "fp32"]
    use_autocast: bool
    use_collated: bool
    row_batch_size: int
    panel_batch_size: int
    pin_memory: bool
    allow_torch_compile: bool
    binding: BindingComputePolicy

    def autocast_context(self, enabled: bool | None = None) -> AbstractContextManager[Any]:
        """Return portable inference autocast context (respecting explicit ``enabled``)."""
        want = self.use_autocast if enabled is None else bool(enabled)
        if want and self.hardware.device_type == "cuda" and self.amp_mode in ("bf16", "fp16"):
            dtype = torch.bfloat16 if self.amp_mode == "bf16" else torch.float16
            return torch.autocast(device_type="cuda", dtype=dtype, enabled=True)
        return nullcontext()

    def backoff_for_oom(self, attempt: int = 1) -> InferenceExecutionPlan:
        """Return a strictly tighter inference plan after ``attempt`` OOM errors."""
        k = max(0, int(attempt))
        if k == 0:
            return self
        scale = 0.5**k
        new_row = max(
            16,
            _align_int(self.row_batch_size * scale, 16, minimum=16, maximum=self.row_batch_size),
        )
        new_panel = max(
            8,
            _align_int(self.panel_batch_size * scale, 8, minimum=8, maximum=self.panel_batch_size),
        )
        return InferenceExecutionPlan(
            hardware=self.hardware,
            workload=self.workload,
            amp_mode=self.amp_mode,
            use_autocast=self.use_autocast,
            use_collated=self.use_collated,
            row_batch_size=new_row,
            panel_batch_size=new_panel,
            pin_memory=self.pin_memory,
            allow_torch_compile=self.allow_torch_compile,
            binding=self.binding.backoff_for_oom(scale),
        )

    def summary(self) -> str:
        return (
            f"hw=[{self.hardware.summary()}] "
            f"model=[d={self.workload.d_model}, L={self.workload.n_layers}, "
            f"arch={self.workload.binding_arch}] "
            f"infer=[amp={self.amp_mode}, autocast={self.use_autocast}, "
            f"collated={self.use_collated}, row_bs={self.row_batch_size}, "
            f"panel_bs={self.panel_batch_size}, pin={self.pin_memory}, "
            f"bind_pocket={self.binding.sliding_pocket_chunk_eval}]"
        )


def _compute_binding_policy(
    hw: HardwareProfile, workload: ModelWorkloadSpec
) -> BindingComputePolicy:
    """Compute a monotonic, width-aware ``BindingComputePolicy`` from hardware + workload."""
    if hw.device_type == "cuda":
        vpw = hw.usable_vram_gb / workload.effective_memory_scale
    elif hw.device_type == "mps":
        # Conservative unified-memory budget on Apple Silicon
        vpw = min(14.0, hw.usable_vram_gb / workload.effective_memory_scale)
    else:
        vpw = 0.0

    if hw.device_type == "cuda" and vpw >= 60.0:
        # H100-M, H200-M/L, B200: saturate wide SMs with large chunks & high ckpt threshold
        return BindingComputePolicy(
            pair_chunk_train=2048,
            pair_chunk_eval=4096,
            pairformer_checkpoint_scope="full_chunk",
            pairformer_ckpt_pair_threshold=512,
            sliding_pocket_chunk_train=16384,
            sliding_pocket_chunk_eval=16384,
            sliding_xattn_chunk_train=16384,
            sliding_xattn_chunk_eval=16384,
            sliding_ffn_chunk_train=32768,
            sliding_ffn_chunk_eval=32768,
            sliding_ckpt_candidate_threshold=65536,
            sdpa_align_multiple=hw.sdpa_align_multiple,
        )
    if hw.device_type == "cuda" and vpw >= 30.0:
        # H100-L (d=384), H200-XL (d=512), A100-40GB-M
        return BindingComputePolicy(
            pair_chunk_train=1536,
            pair_chunk_eval=3072,
            pairformer_checkpoint_scope="full_chunk",
            pairformer_ckpt_pair_threshold=384,
            sliding_pocket_chunk_train=8192,
            sliding_pocket_chunk_eval=12288,
            sliding_xattn_chunk_train=8192,
            sliding_xattn_chunk_eval=12288,
            sliding_ffn_chunk_train=16384,
            sliding_ffn_chunk_eval=24576,
            sliding_ckpt_candidate_threshold=32768,
            sdpa_align_multiple=hw.sdpa_align_multiple,
        )
    if hw.device_type == "cuda" and vpw >= 16.0:
        # L4/A10G/RTX4090-24GB-M, H100-XL (d=512), A100-40GB-L
        return BindingComputePolicy(
            pair_chunk_train=1024,
            pair_chunk_eval=2048,
            pairformer_checkpoint_scope="full_chunk",
            pairformer_ckpt_pair_threshold=256,
            sliding_pocket_chunk_train=4096,
            sliding_pocket_chunk_eval=8192,
            sliding_xattn_chunk_train=4096,
            sliding_xattn_chunk_eval=8192,
            sliding_ffn_chunk_train=8192,
            sliding_ffn_chunk_eval=16384,
            sliding_ckpt_candidate_threshold=16384,
            sdpa_align_multiple=hw.sdpa_align_multiple,
        )
    if vpw >= 8.0:
        # T4-16GB-M, L4-24GB-L, A100-40GB-XL, Apple Silicon MPS
        return BindingComputePolicy(
            pair_chunk_train=512,
            pair_chunk_eval=1024,
            pairformer_checkpoint_scope="full_chunk",
            pairformer_ckpt_pair_threshold=192,
            sliding_pocket_chunk_train=2048,
            sliding_pocket_chunk_eval=4096,
            sliding_xattn_chunk_train=2048,
            sliding_xattn_chunk_eval=4096,
            sliding_ffn_chunk_train=4096,
            sliding_ffn_chunk_eval=8192,
            sliding_ckpt_candidate_threshold=8192,
            sdpa_align_multiple=hw.sdpa_align_multiple,
        )
    # T4-16GB-L/XL, constrained MPS, and CPU
    return BindingComputePolicy(
        pair_chunk_train=256,
        pair_chunk_eval=1024,
        pairformer_checkpoint_scope="full_chunk",
        pairformer_ckpt_pair_threshold=128,
        sliding_pocket_chunk_train=1024,
        sliding_pocket_chunk_eval=2048,
        sliding_xattn_chunk_train=1024,
        sliding_xattn_chunk_eval=2048,
        sliding_ffn_chunk_train=2048,
        sliding_ffn_chunk_eval=4096,
        sliding_ckpt_candidate_threshold=4096,
        sdpa_align_multiple=hw.sdpa_align_multiple,
    )


class HardwareRuntimePlanner:
    """Canonical hardware prober & runtime planner for Presto training and inference."""

    @staticmethod
    def resolve_device(device: torch.device | str | None = "auto") -> torch.device:
        """Resolve ``"auto"`` / ``None`` to the best available device (CUDA -> MPS -> CPU)."""
        if device is None or (isinstance(device, str) and device.strip().lower() == "auto"):
            if torch.cuda.is_available():
                return torch.device("cuda", int(torch.cuda.current_device()))
            mps_mod = getattr(torch.backends, "mps", None)
            if mps_mod is not None and bool(mps_mod.is_available()):
                return torch.device("mps")
            return torch.device("cpu")
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
            return torch.device("cuda", int(torch.cuda.current_device()))
        return dev

    @staticmethod
    def model_device(model: Any) -> torch.device:
        """Return the actual device holding ``model`` parameters/buffers (never assumes cuda:0)."""
        if isinstance(model, nn.Module):
            for p in model.parameters():
                return p.device
            for b in model.buffers():
                return b.device
        return torch.device("cpu")

    @staticmethod
    def supports_fused_adamw_for_model(model: Any) -> bool:
        """True iff all trainable parameters are CUDA floating-point tensors."""
        if not isinstance(model, nn.Module) or not torch.cuda.is_available():
            return False
        seen_any = False
        for p in model.parameters():
            if not p.requires_grad:
                continue
            seen_any = True
            if p.device.type != "cuda" or not p.is_floating_point():
                return False
        return seen_any

    @staticmethod
    def configure_persistent_compile_cache(
        hardware: HardwareProfile,
        *,
        volume_root: Any | None = None,
    ) -> Any | None:
        """Configure persistent Inductor/Triton compile cache isolated by PyTorch & GPU SM."""
        if hardware.device_type != "cuda" or not hardware.supports_torch_compile:
            return None
        from pathlib import Path

        if str(os.environ.get("PRESTO_DISABLE_COMPILE_CACHE", "")).strip().lower() in (
            "1",
            "true",
            "yes",
        ):
            return None
        env_root = str(os.environ.get("PRESTO_INDUCTOR_CACHE_DIR", "")).strip()
        if env_root:
            base = Path(env_root)
        elif (
            volume_root is not None
            and Path(volume_root).is_dir()
            and os.access(Path(volume_root), os.W_OK)
        ):
            base = Path(volume_root) / ".cache" / "presto_compile"
        else:
            base = Path.home() / ".cache" / "presto" / "compile"
        pt_slug = str(torch.__version__).replace("+", "_").replace("/", "_")
        sub = base / f"pt{pt_slug}_sm{hardware.sm_major}{hardware.sm_minor}"
        ind_dir = sub / "inductor"
        tri_dir = sub / "triton"
        try:
            ind_dir.mkdir(parents=True, exist_ok=True)
            tri_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            return None
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ind_dir))
        os.environ.setdefault("TRITON_CACHE_DIR", str(tri_dir))
        os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
        return sub

    @classmethod
    def probe_hardware(cls, device: torch.device | str | None = "auto") -> HardwareProfile:
        """Capture real hardware capabilities for ``device`` (cached per concrete device)."""
        dev = cls.resolve_device(device)
        idx = int(dev.index) if (dev.type == "cuda" and dev.index is not None) else -1
        return _probe_hardware_cached(dev.type, idx)

    @classmethod
    def plan_training(
        cls,
        model: Any = None,
        *,
        device: torch.device | str | None = None,
        hardware: HardwareProfile | None = None,
        workload: ModelWorkloadSpec | None = None,
        allow_fp16: bool = True,
        uses_shared_bank: bool = False,
    ) -> TrainingExecutionPlan:
        """Build a complete, hardware- and width-aware ``TrainingExecutionPlan``."""
        if hardware is not None:
            hw = hardware
        elif device is not None:
            hw = cls.probe_hardware(device)
        elif model is not None:
            hw = cls.probe_hardware(cls.model_device(model))
        else:
            hw = cls.probe_hardware("auto")
        wl = (
            workload
            if workload is not None
            else ModelWorkloadSpec.from_model(model, uses_shared_bank=uses_shared_bank)
        )
        binding = _compute_binding_policy(hw, wl)

        if hw.device_type == "cuda" and hw.supports_bf16:
            amp_mode: Literal["bf16", "fp16", "fp32"] = "bf16"
        elif hw.device_type == "cuda" and allow_fp16 and hw.supports_fp16:
            amp_mode = "fp16"
        else:
            amp_mode = "fp32"

        use_bf16 = amp_mode == "bf16"
        use_fp16 = amp_mode == "fp16"
        use_grad_scaler = use_fp16

        if hw.device_type == "cuda":
            vpw = hw.usable_vram_gb / wl.effective_memory_scale
            # Smooth piecewise-linear micro_cap scaling across T4/L4/A100/H100/H200 & model widths.
            # With exact (peptide, allele) shared-bank deduplication, H100-M fits bs=4096 (~11.5k
            # rows) and H100-L fits bs=2048 (~5.8k rows) cleanly in 1 fused Phase-A chunk!
            raw_cap = _piecewise_linear(
                vpw,
                (
                    (3.0, 128.0),
                    (6.0, 256.0),
                    (12.0, 512.0),
                    (20.0, 1024.0),
                    (36.0, 6144.0),
                    (60.0, 11520.0),
                    (76.0, 12288.0),
                    (130.0, 16384.0),
                ),
            )
            init_cap = _align_int(raw_cap, 32, minimum=64, maximum=16384)
            if vpw >= 60.0:
                fuse_max = 16384 if vpw >= 110.0 else 12288
                sb_pair, sb_pres, sb_cand, sb_skip = 8192, 131072, 49152, 65536
            elif vpw >= 30.0:
                sb_pair, sb_pres, sb_cand, sb_skip, fuse_max = 6144, 65536, 32768, 24576, 6400
            elif vpw >= 16.0:
                sb_pair, sb_pres, sb_cand, sb_skip, fuse_max = 4096, 16384, 16384, 0, 0
            elif vpw >= 8.0:
                sb_pair, sb_pres, sb_cand, sb_skip, fuse_max = 2048, 8192, 8192, 0, 0
            else:
                sb_pair, sb_pres, sb_cand, sb_skip, fuse_max = 1024, 4096, 4096, 0, 0
            aimd_high = (
                0.92 if hw.total_vram_gb >= 70.0 else (0.88 if hw.total_vram_gb >= 24.0 else 0.85)
            )
            aimd_low = 0.78 if hw.total_vram_gb >= 35.0 else 0.72
        elif hw.device_type == "mps":
            init_cap = _align_int(512.0 / wl.effective_memory_scale, 32, minimum=64, maximum=512)
            sb_pair, sb_pres, sb_cand, sb_skip, fuse_max = 2048, 8192, 8192, 0, 0
            aimd_low, aimd_high = 0.70, 0.82
        else:
            init_cap = _align_int(256.0 / wl.effective_memory_scale, 32, minimum=64, maximum=512)
            sb_pair, sb_pres, sb_cand, sb_skip = 4096, 8192, 16384, 0
            fuse_max = 8192 if wl.d_model < 384 else 0
            aimd_low, aimd_high = 0.75, 0.85

        prefetch_workers = 2 if hw.cpu_count >= 8 else 1
        return TrainingExecutionPlan(
            hardware=hw,
            workload=wl,
            amp_mode=amp_mode,
            use_bf16=use_bf16,
            use_fp16=use_fp16,
            use_grad_scaler=use_grad_scaler,
            use_fused_adamw=bool(hw.supports_fused_adamw),
            pin_memory=bool(hw.supports_pin_memory),
            prefetch_workers=prefetch_workers,
            allow_torch_compile=bool(hw.supports_torch_compile),
            initial_micro_cap=init_cap,
            aimd_target_low=aimd_low,
            aimd_target_high=aimd_high,
            sb_pair_chunk_size=sb_pair,
            sb_pres_chunk_size=sb_pres,
            sb_cand_budget=sb_cand,
            # AIMD lowers this allowance before reducing the main microbatch.
            # Without a shared-bank backward pass that would free no memory.
            sb_skip_ckpt_budget=sb_skip if wl.uses_shared_bank or uses_shared_bank else 0,
            fuse_shared_bank_phase_a_max_rows=fuse_max,
            binding=binding,
        )

    @classmethod
    def plan_inference(
        cls,
        model: Any = None,
        *,
        device: torch.device | str | None = None,
        hardware: HardwareProfile | None = None,
        workload: ModelWorkloadSpec | None = None,
        allow_fp16: bool = True,
    ) -> InferenceExecutionPlan:
        """Build a complete, hardware- and width-aware ``InferenceExecutionPlan``."""
        if hardware is not None:
            hw = hardware
        elif device is not None:
            hw = cls.probe_hardware(device)
        elif model is not None:
            hw = cls.probe_hardware(cls.model_device(model))
        else:
            hw = cls.probe_hardware("auto")
        wl = workload if workload is not None else ModelWorkloadSpec.from_model(model)
        binding = _compute_binding_policy(hw, wl)

        if hw.device_type == "cuda" and hw.supports_bf16:
            amp_mode: Literal["bf16", "fp16", "fp32"] = "bf16"
        elif hw.device_type == "cuda" and allow_fp16 and hw.supports_fp16:
            amp_mode = "fp16"
        else:
            amp_mode = "fp32"

        if hw.device_type == "cuda":
            vpw = hw.usable_vram_gb / wl.effective_memory_scale
            raw_bs = _piecewise_linear(
                vpw,
                (
                    (4.0, 256.0),
                    (10.0, 512.0),
                    (18.0, 1024.0),
                    (32.0, 2048.0),
                    (64.0, 4096.0),
                    (120.0, 6144.0),
                ),
            )
            row_bs = _align_int(raw_bs, 64, minimum=128, maximum=8192)
        elif hw.device_type == "mps":
            row_bs = _align_int(512.0 / wl.effective_memory_scale, 64, minimum=128, maximum=512)
        else:
            row_bs = _align_int(256.0 / wl.effective_memory_scale, 64, minimum=64, maximum=256)

        panel_bs = _align_int(row_bs * 0.5, 32, minimum=64, maximum=max(64, row_bs))
        return InferenceExecutionPlan(
            hardware=hw,
            workload=wl,
            amp_mode=amp_mode,
            use_autocast=(hw.device_type == "cuda" and amp_mode in ("bf16", "fp16")),
            use_collated=True,
            row_batch_size=row_bs,
            panel_batch_size=panel_bs,
            pin_memory=bool(hw.supports_pin_memory),
            allow_torch_compile=bool(hw.supports_torch_compile),
            binding=binding,
        )


@lru_cache(maxsize=16)
def _probe_hardware_cached(device_type: str, device_index: int) -> HardwareProfile:
    cpu_cnt = max(1, int(os.cpu_count() or 1))
    if device_type == "cuda" and torch.cuda.is_available():
        idx = device_index if device_index >= 0 else int(torch.cuda.current_device())
        props = torch.cuda.get_device_properties(idx)
        sm_major, sm_minor = torch.cuda.get_device_capability(idx)
        total_gb = float(props.total_memory) / (1024.0**3)
        can_bf16 = bool(sm_major >= 8 and torch.cuda.is_bf16_supported(including_emulation=False))
        can_fp16 = bool(sm_major >= 7)
        can_tf32 = bool(sm_major >= 8)
        gmm_dt = torch.bfloat16 if can_bf16 else torch.float16
        can_gmm = bool(sm_major >= 8 and probe_cuda_grouped_mm_autograd(idx, gmm_dt))
        can_compile = bool(sm_major >= 7 and callable(getattr(torch, "compile", None)))
        return HardwareProfile(
            device_type="cuda",
            device_index=idx,
            device_name=str(props.name),
            sm_major=int(sm_major),
            sm_minor=int(sm_minor),
            total_vram_gb=total_gb,
            cpu_count=cpu_cnt,
            supports_bf16=can_bf16,
            supports_fp16=can_fp16,
            supports_tf32=can_tf32,
            supports_grouped_mm=can_gmm,
            supports_fused_adamw=True,
            supports_pin_memory=True,
            supports_torch_compile=can_compile,
            sdpa_align_multiple=8,
        )
    if device_type == "mps":
        mps_gb = 16.0
        mps_ns = getattr(torch, "mps", None)
        rec_fn = getattr(mps_ns, "recommended_max_memory", None) if mps_ns is not None else None
        if callable(rec_fn):
            try:
                val = float(rec_fn())
                if val > 0.0:
                    mps_gb = val / (1024.0**3)
            except Exception:
                pass
        return HardwareProfile(
            device_type="mps",
            device_index=None,
            device_name="Apple Silicon MPS",
            sm_major=0,
            sm_minor=0,
            total_vram_gb=mps_gb,
            cpu_count=cpu_cnt,
            supports_bf16=False,
            supports_fp16=False,
            supports_tf32=False,
            supports_grouped_mm=False,
            supports_fused_adamw=False,
            supports_pin_memory=False,
            supports_torch_compile=False,
            sdpa_align_multiple=8,
        )
    return HardwareProfile(
        device_type="cpu",
        device_index=None,
        device_name="CPU",
        sm_major=0,
        sm_minor=0,
        total_vram_gb=0.0,
        cpu_count=cpu_cnt,
        supports_bf16=False,
        supports_fp16=False,
        supports_tf32=False,
        supports_grouped_mm=False,
        supports_fused_adamw=False,
        supports_pin_memory=False,
        supports_torch_compile=False,
        sdpa_align_multiple=8,
    )


@lru_cache(maxsize=64)
def _resolve_binding_policy_cached(
    device_type: str,
    device_index: int,
    d_model: int,
    n_layers: int,
    binding_arch: str,
) -> BindingComputePolicy:
    hw = _probe_hardware_cached(device_type, device_index)
    wl = ModelWorkloadSpec(d_model=d_model, n_layers=n_layers, binding_arch=binding_arch)
    return _compute_binding_policy(hw, wl)


def resolve_binding_compute_policy(
    device: torch.device | str,
    *,
    d_model: int = 256,
    n_layers: int = 4,
    binding_arch: str = "sliding_softpocket_fixed",
) -> BindingComputePolicy:
    """Resolve the ``BindingComputePolicy`` for ``device`` & model scale with zero per-step cost."""
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        idx = int(dev.index) if dev.index is not None else int(torch.cuda.current_device())
        return _resolve_binding_policy_cached(
            "cuda", idx, int(d_model), int(n_layers), str(binding_arch)
        )
    if dev.type == "mps":
        return _resolve_binding_policy_cached(
            "mps", -1, int(d_model), int(n_layers), str(binding_arch)
        )
    return _resolve_binding_policy_cached("cpu", -1, int(d_model), int(n_layers), str(binding_arch))


def configure_dynamo_for_v8(*, min_cache_size_limit: int = 128) -> None:
    """Apply PyTorch 2.9+ / SymPy 1.14 Dynamo & Inductor safeguards once before compiling."""
    ind_cfg = getattr(getattr(torch, "_inductor", None), "config", None)
    triton_cfg = getattr(ind_cfg, "triton", None)
    if triton_cfg is not None and hasattr(triton_cfg, "coalesce_tiling_analysis"):
        # Work around PyTorch 2.9.x + SymPy 1.14 Inductor bug where
        # tiling_utils.analyze_memory_coalescing evaluates PowByNatural on negative test floats.
        triton_cfg.coalesce_tiling_analysis = False
    dyn_cfg = getattr(getattr(torch, "_dynamo", None), "config", None)
    if dyn_cfg is not None:
        cur_lim = int(getattr(dyn_cfg, "cache_size_limit", 8) or 8)
        if cur_lim < int(min_cache_size_limit):
            dyn_cfg.cache_size_limit = int(min_cache_size_limit)
        cur_rec = int(getattr(dyn_cfg, "recompile_limit", 8) or 8)
        if cur_rec < int(min_cache_size_limit):
            dyn_cfg.recompile_limit = int(min_cache_size_limit)


def _compile_sequential_isolated(
    mod: nn.Sequential,
    tag: str,
    *,
    compile_fn: Any,
    mode: str,
    dynamic: bool,
) -> nn.Sequential:
    """Compile an ``nn.Sequential`` with its own unique code object to prevent Frame-1 collisions.

    Compiling 8 distinct ``nn.Sequential`` leaves directly via ``torch.compile(sub)`` shares a
    single ``torch.nn.Sequential.forward`` Dynamo cache bucket and exhausts ``recompile_limit``
    across BF16/FP32/train/eval transitions. Creating a uniquely named ``CodeType`` per leaf
    isolates each module's Dynamo cache while preserving 100% ``state_dict`` key parity.
    """

    def _seq_fwd(x: torch.Tensor) -> torch.Tensor:
        for layer in mod:
            x = layer(x)
        return x

    safe_tag = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in tag)
    unique_code = _seq_fwd.__code__.replace(co_name=f"_compiled_seq_{safe_tag}")
    unique_fn = types.FunctionType(
        unique_code,
        _seq_fwd.__globals__,
        name=f"_compiled_seq_{safe_tag}",
        argdefs=_seq_fwd.__defaults__,
        closure=_seq_fwd.__closure__,
    )
    mod.forward = compile_fn(unique_fn, mode=mode, dynamic=dynamic)  # type: ignore[method-assign]
    return mod


class V8CompileRegistry:
    """Declarative compiler for all pure-tensor compute kernels in ``PrestoV8``."""

    CORE_MODULE_TARGETS: tuple[str, ...] = (
        "encoder",
        "ms_backbone",
        "ms_adapter",
        "pres_interact",
        "pres_ctx_mod",
        "pres_ctx_mod_open",
        "reg_pres_base",
        "reg_pres_ctx_mod",
        "reg_pres_out",
        "dual_proc_gate",
        "proc_ctx_mod",
        "proc_proj",
        "proc_proj_endo",
        "recog_interact",
    )
    SLIDING_SUBMODULE_TARGETS: tuple[str, ...] = (
        "dual_term_enc",
        "pep_global_adaln",
        "mhc_global_adaln",
        "pep_rope_sa",
        "cand_fuse",
        "pocket_energy_proj",
        "core_ordered_proj",
        "reg_pres_feat_proj",
    )

    @classmethod
    def compile_model(
        cls,
        model: Any,
        *,
        mode: str = "default",
        dynamic: bool = True,
        respect_hardware_policy: bool = False,
    ) -> list[str]:
        """Selectively compile pure-tensor hot paths while preserving checkpoint key parity."""
        compile_fn = getattr(torch, "compile", None)
        if not callable(compile_fn):
            return []
        if respect_hardware_policy:
            hw = HardwareRuntimePlanner.probe_hardware(HardwareRuntimePlanner.model_device(model))
            if not hw.supports_torch_compile:
                return []
        configure_dynamo_for_v8()
        compiled: list[str] = []

        for attr in cls.CORE_MODULE_TARGETS:
            sub = getattr(model, attr, None)
            if isinstance(sub, nn.Sequential):
                _compile_sequential_isolated(
                    sub, attr, compile_fn=compile_fn, mode=mode, dynamic=dynamic
                )
                compiled.append(attr)
            elif isinstance(sub, nn.Module):
                setattr(model, attr, compile_fn(sub, mode=mode, dynamic=dynamic))
                compiled.append(attr)

        # Invariant-signature readout core (eliminates None-vs-Tensor & dtype recompile_limit=8!)
        readout = getattr(model, "readout", None)
        if readout is not None and hasattr(readout, "enable_compiled_core"):
            readout.enable_compiled_core(compile_fn=compile_fn, mode=mode, dynamic=dynamic)
            compiled.append("readout._core")
        elif isinstance(readout, nn.Module):
            model.readout = compile_fn(readout, mode=mode, dynamic=dynamic)
            compiled.append("readout")

        # Sliding-register hot blocks (including softpocket, PFR rim attn & direct bilinear!)
        sl_head = getattr(model, "q0_sliding_head", None)
        if sl_head is not None:
            if hasattr(sl_head, "enable_compiled_kernels"):
                sl_head.enable_compiled_kernels(compile_fn=compile_fn, mode=mode, dynamic=dynamic)
                compiled.append("q0_sliding_head._softpocket_core")
            pfr_rim = getattr(sl_head, "pfr_rim_attn", None)
            if pfr_rim is not None and hasattr(pfr_rim, "enable_compiled_kernels"):
                pfr_rim.enable_compiled_kernels(compile_fn=compile_fn, mode=mode, dynamic=dynamic)
                compiled.append("q0_sliding_head.pfr_rim_attn")
            xblks = getattr(sl_head, "xattn_blocks", None)
            if isinstance(xblks, nn.ModuleList) and len(xblks) > 0:
                n_xc = 0
                for blk in xblks:
                    if hasattr(blk, "enable_compiled_kernels"):
                        blk.enable_compiled_kernels(
                            compile_fn=compile_fn, mode=mode, dynamic=dynamic
                        )
                        n_xc += 1
                if n_xc > 0:
                    compiled.append(f"q0_sliding_head.xattn_blocks[0..{n_xc - 1}]")
            for sub_attr in cls.SLIDING_SUBMODULE_TARGETS:
                sub_m = getattr(sl_head, sub_attr, None)
                if isinstance(sub_m, nn.Sequential):
                    _compile_sequential_isolated(
                        sub_m,
                        f"q0_sliding_head_{sub_attr}",
                        compile_fn=compile_fn,
                        mode=mode,
                        dynamic=dynamic,
                    )
                    compiled.append(f"q0_sliding_head.{sub_attr}")
                elif isinstance(sub_m, nn.Module):
                    setattr(sl_head, sub_attr, compile_fn(sub_m, mode=mode, dynamic=dynamic))
                    compiled.append(f"q0_sliding_head.{sub_attr}")
            db = getattr(sl_head, "direct_bilinear", None)
            if db is not None:
                if hasattr(db, "enable_compiled_kernels"):
                    db.enable_compiled_kernels(compile_fn=compile_fn, mode=mode, dynamic=dynamic)
                    compiled.append("q0_sliding_head.direct_bilinear._chunk")
                elif isinstance(getattr(db, "out_proj", None), nn.Module):
                    db.out_proj = compile_fn(db.out_proj, mode=mode, dynamic=dynamic)
                    compiled.append("q0_sliding_head.direct_bilinear.out_proj")

        return compiled


__all__ = [
    "AUX_SEQ_BUCKETS",
    "CUDA_GROUPED_MM_MAX_GROUPS",
    "PEPTIDE_BUCKETS",
    "BindingComputePolicy",
    "FixedBucketPadder",
    "HardwareProfile",
    "HardwareRuntimePlanner",
    "InferenceExecutionPlan",
    "ModelWorkloadSpec",
    "TrainingExecutionPlan",
    "V8CompileRegistry",
    "configure_dynamo_for_v8",
    "probe_cuda_grouped_mm_autograd",
    "resolve_binding_compute_policy",
]
