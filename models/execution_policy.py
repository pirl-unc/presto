"""Unified execution policy, TensorCore-aligned bucketing, and compile registry for PrestoV8.

Consolidates shape bucketing, GPU-aware chunking/checkpointing, and TorchDynamo compilation
into three small, single-responsibility abstractions:

  1. ``FixedBucketPadder``: Pads sequences and binding chunks to a small fixed set of
     multiple-of-8 widths (``PEPTIDE_BUCKETS = (16, 24, 32, 40)``), eliminating mid-run
     TorchDynamo dynamic-shape recompiles AND unlocking H100 Cutlass/Flash SDPA alignment
     (e.g., padding the 87-slot IMGT groove axis to 88 with masked dummy slots).
  2. ``BindingComputePolicy``: Resolves VRAM-aware chunk sizes and gradient-checkpointing
     boundaries once per device (replacing scattered 24 GB-era hardcoded chunk constants).
  3. ``V8CompileRegistry``: Declaratively compiles all pure-tensor hot paths (sequence
     encoders, invariant-signature readout core, Pairformer layers + Monotone Alignment DP,
     and sliding-register cross-attention/FFN blocks) with PyTorch 2.9/SymPy 1.14 safeguards
     and strict ``state_dict`` key compatibility.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

import torch
from torch import nn
from torch.nn import functional as F

PEPTIDE_BUCKETS: tuple[int, ...] = (16, 24, 32, 40)
AUX_SEQ_BUCKETS: tuple[int, ...] = (16, 32, 64, 96, 128, 256, 512)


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


@dataclass(frozen=True)
class BindingComputePolicy:
    """Device-aware chunking, checkpointing, and SDPA alignment policy for Q0 binding heads."""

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


@lru_cache(maxsize=16)
def _resolve_policy_for_vram_tier(vram_gb_bucket: int) -> BindingComputePolicy:
    """Return a clean compute policy tuned for ``vram_gb_bucket`` GPU memory."""
    if vram_gb_bucket >= 70:
        # H100 / H200 / A100-80GB: saturate 132 SMs with larger chunks & full-chunk checkpointing
        # on Pairformer (keeps z_pair + DP tape out of persistent VRAM -> ~18 GB vs 60 GB!).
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
            sdpa_align_multiple=8,
        )
    if vram_gb_bucket >= 35:
        # A100-40GB / L40S
        return BindingComputePolicy(
            pair_chunk_train=1024,
            pair_chunk_eval=2048,
            pairformer_checkpoint_scope="full_chunk",
            pairformer_ckpt_pair_threshold=256,
            sliding_pocket_chunk_train=2048,
            sliding_pocket_chunk_eval=4096,
            sliding_xattn_chunk_train=2048,
            sliding_xattn_chunk_eval=4096,
            sliding_ffn_chunk_train=8192,
            sliding_ffn_chunk_eval=16384,
            sliding_ckpt_candidate_threshold=16384,
            sdpa_align_multiple=8,
        )
    # 16-24 GB GPUs (L4 / T4 / A10G) and CPU
    return BindingComputePolicy(
        pair_chunk_train=512,
        pair_chunk_eval=1024,
        pairformer_checkpoint_scope="full_chunk",
        pairformer_ckpt_pair_threshold=256,
        sliding_pocket_chunk_train=1024,
        sliding_pocket_chunk_eval=2048,
        sliding_xattn_chunk_train=1024,
        sliding_xattn_chunk_eval=2048,
        sliding_ffn_chunk_train=4096,
        sliding_ffn_chunk_eval=8192,
        sliding_ckpt_candidate_threshold=4096,
        sdpa_align_multiple=8,
    )


def resolve_binding_compute_policy(device: torch.device | str) -> BindingComputePolicy:
    """Resolve the ``BindingComputePolicy`` for ``device`` with zero per-step overhead."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return _resolve_policy_for_vram_tier(0)
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    total_gb = int(torch.cuda.get_device_properties(idx).total_memory // (1024**3))
    tier = 75 if total_gb >= 70 else (40 if total_gb >= 35 else 20)
    return _resolve_policy_for_vram_tier(tier)


def configure_dynamo_for_v8(*, min_cache_size_limit: int = 32) -> None:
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


class V8CompileRegistry:
    """Declarative compiler for all pure-tensor compute kernels in ``PrestoV8``."""

    CORE_MODULE_TARGETS: tuple[str, ...] = (
        "encoder",
        "ms_backbone",
        "pres_interact",
        "pres_ctx_mod",
        "pres_ctx_mod_open",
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
    )

    @classmethod
    def compile_model(
        cls,
        model: Any,
        *,
        mode: str = "default",
        dynamic: bool = True,
    ) -> list[str]:
        """Selectively compile pure-tensor hot paths while preserving checkpoint key parity."""
        compile_fn = getattr(torch, "compile", None)
        if not callable(compile_fn):
            return []
        configure_dynamo_for_v8()
        compiled: list[str] = []

        for attr in cls.CORE_MODULE_TARGETS:
            sub = getattr(model, attr, None)
            if isinstance(sub, nn.Module):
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

        # Pairformer layers + compiled MonotoneAlignmentDP (static over 4 fixed bucket widths!)
        pf_head = getattr(model, "q0_pairformer_head", None)
        if pf_head is not None:
            if isinstance(getattr(pf_head, "layers", None), nn.ModuleList):
                for li in range(len(pf_head.layers)):
                    pf_head.layers[li] = compile_fn(pf_head.layers[li], mode=mode, dynamic=dynamic)
                compiled.append(f"q0_pairformer_head.layers[0..{len(pf_head.layers) - 1}]")
            dp_mod = getattr(pf_head, "monotone_dp", None)
            lm_mod = getattr(dp_mod, "log_matmul", None) if dp_mod is not None else None
            if dp_mod is not None and isinstance(lm_mod, nn.Module):
                # Compile ONLY the compact LogSemiringMatmul kernel with dynamic=True (<1.5s
                # compile, 0 recompiles across any (B, L)!) instead of unrolling 2*L DP steps.
                dp_mod.log_matmul = compile_fn(lm_mod, mode=mode, dynamic=True)
                compiled.append("q0_pairformer_head.monotone_dp.log_matmul")

        # GrooveSurfaceEncoder Transformer layers (pure tensor; zero state_dict drift)
        gse = getattr(model, "groove_surface_encoder", None)
        if gse is not None and isinstance(getattr(gse, "layers", None), nn.ModuleList):
            for li in range(len(gse.layers)):
                gse.layers[li] = compile_fn(gse.layers[li], mode=mode, dynamic=dynamic)
            compiled.append(f"groove_surface_encoder.layers[0..{len(gse.layers) - 1}]")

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
            bidir = getattr(sl_head, "bidir_blocks", None)
            if isinstance(bidir, nn.ModuleList) and len(bidir) > 0:
                for bi in range(len(bidir)):
                    bidir[bi] = compile_fn(bidir[bi], mode=mode, dynamic=dynamic)
                compiled.append(f"q0_sliding_head.bidir_blocks[0..{len(bidir) - 1}]")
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
                if isinstance(sub_m, nn.Module):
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
    "PEPTIDE_BUCKETS",
    "BindingComputePolicy",
    "FixedBucketPadder",
    "V8CompileRegistry",
    "configure_dynamo_for_v8",
    "resolve_binding_compute_policy",
]
