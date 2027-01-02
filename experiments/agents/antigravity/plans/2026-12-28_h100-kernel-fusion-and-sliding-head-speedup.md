# H100 Saturation, Kernel Fusion & Sliding-Register Speedup Spec

**Date:** 2026-12-28  
**Branch:** `feat/tensor-collation-and-lab-digestion`  
**Base Commit:** `9a4d8de2`

## 1. Root-Cause Diagnosis (Verified via Live `H100!` `torch.profiler`)

In [h100_diag_v16_v5.json](../../2026-12-28_0520_antigravity_v9-wave-j-v16-tier1-screen/h100_diag_v16_v5.json) and [h100_diag_v16_v6_fused.json](../../2026-12-28_0520_antigravity_v9-wave-j-v16-tier1-screen/h100_diag_v16_v6_fused.json), a single `J1` (`50:1`, `bs=2048`) step ran at `6.28–9.40 s/step` (`SM = 26–45%`, `Power = 212–280 W / 700 W TDP`) with **`5.57 s` of CPU dispatch overhead** caused by **~80,000 eager kernel launches per step**:

- `23,473` `aten::copy_` | `17,552` `aten::add_` | `10,505` `aten::mul`
- `7,236` `aten::addmm` | `7,102` `aten::mm` | `4,473` `aten::bmm`
- `4,958` `aten::gather` | `2,469` `aten::scatter_add_` | `250` FlashAttention fwd (`141` bwd)

Code audit traced these directly to seven concrete bottlenecks:

1. **Double-nested checkpointing + `chunk_size=1024` inside `_DirectPocketBilinearModule` (`models/presto_v8.py:725-805`, called at line `2327`)**:
   - `_SlidingRegisterBindingHead.forward` never forwarded `chunk_size` or `disable_inner_ckpt` to `self.direct_bilinear(...)`.
   - Inside every outer Shared-Bank `_ckpt` chunk (`n_c = 16k–32k`), `direct_bilinear` sliced into `16–32` `1,024`-candidate inner chunks, each wrapped in a **second `_grad_checkpoint`** (`4×` forward recompute, ~`800` tiny `_direct_bilinear_chunk` calls/step, ~`226 MB` per-chunk `m_slot_t.index_select` copies + `scatter_add_` backward).
2. **Hardcoded `p_chunk = 1024` & uncompiled kernels in `PFRGrooveRimAttention` (`models/binding_interfaces.py:336-380`)**:
   - Ignored `BindingComputePolicy`, chopping `8,192–16,384`-pair chunks into `8–16` tiny `1,024`-pair FlashAttention launches (`~120` fwd + `~60` bwd calls/step) completely uncompiled.
3. **Uncompiled soft-pocket interaction + `402 MB` `v_al_t.index_select` + `M=9` tiny `bmm`s (`models/presto_v8.py:2169-2190`)**:
   - `_softpocket_chunk` was completely uncompiled, copied `(16384, 4, 64, 48)` (`402 MB`) per chunk, and ran `65,536` `M=9` `bmm`s instead of allele-grouped Hopper MoE `grouped_mm` (`M ~ 3,600` per allele, zero copy, zero `scatter_add_`).
4. **Unbucketed `max_p` in `_encode_binding_pairs` (`models/presto_v8.py:6484`) + masked SDPA fallback in `RoPESelfAttentionBlock` (`models/binding_interfaces.py:258`)**:
   - Passing exact `max_p` (`5..40`) caused post-warmup TorchDynamo recompiles (`dynamo_delta=4`) and unaligned lengths; passing boolean `attn_mask` when all peptides are unpadded disabled native FlashAttention-2.
5. **Additional uncompiled hot modules (`models/execution_policy.py`)**:
   - `groove_surface_encoder`, `dual_term_enc`, `pep_global_adaln`, `mhc_global_adaln`, `pfr_rim_attn`, `direct_bilinear`, `_softpocket_core`, `lab_digestion_head`, and `flank_conv`/`proc_proj` were uncompiled.
6. **Conservative outer Shared-Bank chunking & universal `_ckpt` (`models/presto_v8.py:9030-9130`)**:
   - `cand_budget = 32,768` split 53k pairs into `~10` outer chunks, all wrapped in `_ckpt` even on tiny `<= 16,384`-candidate chunks while leaving `~27–44 GB` of H100 VRAM idle.
7. **Live Wave J `J5` (`L_15M`) NaN + AIMD oscillation (`scripts/launch_wave_j_v16_tier1_screen.py`, `scripts/runplz_presto_v6.py`)**:
   - `J5` (`33.5M`) diverged at `lr=5.6e-4` (`bilinear_lr_mult=2.5` = `1.4e-3`) and ping-ponged `micro_cap 5748 ↔ 4896` at `70.5/79.2 GB` (`88%` threshold).

## 2. Exact-Parity Engineering Changes (Zero `state_dict` Drift, `<1e-5` Parity)

1. **`models/presto_v8.py` — `_DirectPocketBilinearModule`**:
   - Accept `disable_inner_ckpt: bool = False`, honor `BindingComputePolicy` (`16,384` on H100, no inner `_ckpt` when `disable_inner_ckpt=True` or `n_c <= 65,536`).
   - Add `enable_compiled_kernels(...)` for `_direct_bilinear_chunk_impl` (zero `state_dict` key drift).
   - Add Hopper CUDA BF16 allele-grouped `grouped_mm` path (via shared `perm`/`offs` when `n_al <= 128` and `cnt >= 4 * n_al`, padded to multiple of 8/16 on `G` if needed, automatic fallback to compiled `einsum`).
2. **`models/binding_interfaces.py` — `PFRGrooveRimAttention` & `RoPESelfAttentionBlock`**:
   - Use `resolve_binding_compute_policy(dev)` (`p_chunk = 8,192` on 80 GB H100 for `n_al <= 512`, `2,048` for `n_al > 512`).
   - Add `enable_compiled_kernels(...)` compiling `_attend_precomputed_kv_impl` and `_finalize_pfr_impl`.
   - In `RoPESelfAttentionBlock.forward`, accept `all_unpadded: bool = False` so unpadded batches call `F.scaled_dot_product_attention(..., attn_mask=None)` (native FlashAttention-2).
3. **`models/presto_v8.py` — `_SlidingRegisterBindingHead` & `_encode_binding_pairs` & `forward_shared_bank_decoys`**:
   - Extract `_softpocket_core_impl` with `enable_compiled_kernels(...)` + Hopper CUDA BF16 allele-grouped `grouped_mm` fast-path (sharing GPU `perm`/`offs` with `direct_bilinear`, zero `402 MB` `v_al_t` copy, zero `scatter_add_` backward!).
   - Bucket `p_bank` / `p_raw_ids` width (`max_p`) in `_encode_binding_pairs` to `FixedBucketPadder.PEPTIDE_BUCKETS = (16, 24, 32, 40)` for sliding/pairformer heads (100% masked, zero Dynamo shape guards, 8-aligned SDPA).
   - Pass `chunk_size=p_chunk` and `disable_inner_ckpt=disable_inner_ckpt` to `self.direct_bilinear(...)`.
   - On 80 GB H100 (`d_model < 384`), widen outer Shared-Bank `cand_budget` to `49,152` and skip outer `_ckpt` on small chunks (`n_c <= 16,384`).
4. **`models/register_layout.py`**:
   - Replace broadcast `torch.bmm(matrix.expand(count, -1, -1), tokens)` with 2D `F.linear(tokens.transpose(1, 2), matrix).transpose(1, 2)` when `count >= 4` (single dense cuBLASLt GEMM, zero broadcast backward).
5. **`models/execution_policy.py` — `V8CompileRegistry`**:
   - Compile `groove_surface_encoder`, `lab_digestion_head`, `q0_sliding_head` (`_softpocket_core`, `pfr_rim_attn`, `direct_bilinear`, `dual_term_enc`, `pep_global_adaln`, `mhc_global_adaln`), and `proc_proj` / `proc_proj_endo`.
6. **`scripts/launch_wave_j_v16_tier1_screen.py` & `scripts/runplz_presto_v6.py`**:
   - Cool `J5` (`L_15M`) to `--lr 3.5e-4 --warmup-steps 200`.
   - Raise `AdaptiveMicrobatchController` `target_high` on `>= 70 GB` GPUs from `0.88` to `0.92`.
   - Measure `MuonAdamW.step()` timing inside [modal_diag_wave_j_h100.py](../../../scripts/modal_diag_wave_j_h100.py) so we verify whether optimizer step is a secondary bottleneck.

## 3. Verification Gates

1. Exact forward & backward gradient parity tests (`<1e-5` / `rtol=1e-5`, zero `state_dict` key drift) covering:
   - `RegisterLayout.project` 2D GEMM vs. reference `bmm`
   - Bucketed `max_p` `(16, 24, 32, 40)` vs. unbucketed exact `max_p`
   - `RoPESelfAttentionBlock(all_unpadded=True)` vs. masked
   - `_DirectPocketBilinearModule` chunked/unchunked & `disable_inner_ckpt`
   - `PFRGrooveRimAttention` widened `p_chunk`
   - Allele-grouped `grouped_mm` helper vs. reference `einsum` (on CPU/CUDA)
2. Full targeted pytest suites + `ruff format --check` + `ruff check` + `ty check --error-on-warning` clean.
3. Live Modal `H100!` before/after diagnostic (`--deep-profile`) verifying:
   - `s/step` speedup, SM utilization %, HBM utilization %, Power W
   - `torch.profiler` kernel launch counts (`copy_`, `addmm`, `bmm`, `scatter_add_`, `flash_attention`)
   - Exact `opt.step()` (`MuonAdamW`) latency and `dynamo_post_warmup_delta == 0`
   - Peak VRAM safety across `J1` (`50:1`), `J2` (`64:1`), and `J5` (`L_15M`).
