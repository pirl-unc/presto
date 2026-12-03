# Spec: Batched Unique-Allele pMHC & Register Forward Pass

**Date:** 2026-12-03  
**Motivation:** Profiling a realistic 24-row Class II mono+polyallelic MS batch (`132` alleles across rows, `~1,580` `(peptide, allele, register)` triples) revealed that **`Presto._precompute_interactions()` accounts for 82% of forward time (`3.12s / 3.80s`), ~90% of backward time (`8.53s`), and caused `70.5 GB` VRAM usage + `~20%` H100 GPU utilization** during `A2_class_II_only`.

## Root Cause (Measured via `cProfile`)

In any MS elution batch (especially Class II `11–30`-mers with up to 22 registers × polyallelic bags + on-the-fly decoys inheriting the same allele bag), there are only **`U ≈ 15–40` unique MHC alleles** across the entire batch, yet **`N_reg_total ≈ 1,000–12,000` `(peptide, allele, register)` triples** (`50×–300×` allele duplication).

Currently:
1. `residue_interaction` & `residue_interaction_2` (`48%` of forward, `~55%` VRAM): stack `grooves` to `(N_reg_total, max_g, D)`, running K/V projections on `180 × N_reg_total` duplicated groove tokens, and pass `key_padding_mask` into `nn.MultiheadAttention` (which disables FlashAttention2 on H100).
2. `IMGTGroovePocketCrossAttention` (`22%` of forward, `~20%` VRAM): runs `groove_aa_emb + groove_norm + k_proj + v_proj + direct_pocket_emb` on `(N_reg_total, 202)` duplicated allele tensors and runs `direct_mlp[0]` on the full concatenated `(N_reg_total, d_pep + d_mhc + 2)` matrix.
3. `_groove_states` & `_groove_pocket_vector`: run `groove_self_attn` and `groove_pocket_attn` **1 allele at a time** (`2U` unbatched MHA calls).
4. `DirectPocketBilinearHead` (`direct_dg`, `elution_pb`, `stability_pb`): gathers `mhc_v` `(N_reg_total, 46, 24)` and `mhc_bias` on all `N_reg_total` duplicated rows.

## Exact, Zero-Checkpoint-Change Optimizations

Every optimization uses the **exact existing module parameters** (zero weight/state_dict/checkpoint changes) and is **mathematically identical** (`atol < 1e-5` in `eval()` mode; identical gradient expectations in `train()` mode):

### 1. Unique-Allele K/V Sharing + Per-Allele Unpadded FlashAttention2 SDPA (`models/presto.py`)
- Add helper `_batched_cross_attention(mha, queries, unique_grooves, allele_indices, *, training)`:
  - Project `Q` once via `F.linear(queries, W_q, b_q)` on `(N_reg_total, Q, D)`.
  - Project `K_u, V_u` **once** for the `U` unique alleles via `F.linear(padded_unique_grooves, W_kv, b_kv)` on `(U, max_g, D)`.
  - Partition registers by `allele_idx`:
    - For high-reuse alleles (`count >= 4`): slice unpadded `K_a = K_u[u, :, :L_u]`, `V_a = V_u[u, :, :L_u]`, reshape `Q_a` from `(M_u, H, Q, D_h)` to `(1, H, M_u * Q, D_h)`, and invoke `F.scaled_dot_product_attention(Q_a, K_a, V_a, dropout_p=...)` with **zero `key_padding_mask` and zero K/V duplication** (enables FlashAttention2 on H100!).
    - For low-reuse alleles (`count < 4`): batch all remaining items into **one** small SDPA call with an explicit mask so we avoid launching many tiny kernels on sparse affinity batches.
  - Apply `mha.out_proj(...)` once on the reassembled `(N_reg_total, Q, D)` tensor.

### 2. Unique-Allele Groove Precomputation & Factorized Direct MLP in `IMGTGroovePocketCrossAttention` (`models/imgt_groove.py`)
- Extend `forward(..., unique_pan_groove_ids=None, allele_indices=None)` (100% backward compatible):
  - Compute `groove_raw_u`, `k_u` `(U, H, 202, D_h)`, `v_u` `(U, H, 202, D_h)`, and `pocket_direct_u` `(U, 46*d_direct)` **once** on `U` unique alleles.
  - Group `q` by `allele_idx`: for each `u`, compute `logits = matmul(q_u, k_u[u].transpose(-2, -1)) * scale + bias` and `ctx = matmul(attn, v_u[u])` using stride-0 broadcasting (`k_u[u]` shape `(1, H, 202, D_h)` — zero K/V expansion!).
  - Factorize `self.direct_mlp[0]` (`Linear(d_pep + d_mhc + 2, d_hidden)`):
    - `h_pep = F.linear(pep_9_direct, W[:, :d_pep], b)` on `(N_reg_total, d_pep)`
    - `h_mhc_u = F.linear(pocket_direct_u, W[:, d_pep : d_pep + d_mhc])` **once** on `(U, d_mhc)`
    - `h = h_pep + h_mhc_u[allele_indices] + W[:, d_pep + d_mhc + cls_idx]` → feed to `self.direct_mlp[1:]`.

### 3. Batched Unique-Allele `_batch_groove_states` & `_batch_groove_pocket_vectors` (`models/presto.py`)
- Compute `groove_self_attn` and `groove_pocket_attn` across all `U` unique alleles in **one batched call** per class bucket instead of `2U` unbatched calls.

### 4. Unique-Allele MHC Factor Gather in `DirectPocketBilinearHead` (`models/imgt_groove.py`)
- Extend `forward(..., unique_pan_groove_ids=None, allele_indices=None)`:
  - Gather `v_u` `(U, S, R)` and `mb_u` `(U,)` **once** for `U` unique alleles instead of `N_reg_total` copies.
  - Compute `e_mat` per allele group via `torch.einsum("mpr,sr->mps", u_m, v_u[u])` (zero `(N_reg_total, S, R)` expansion of `v`).

## Verification Plan
1. **Bit-for-bit / Numerical Equivalence Test (`tests/test_batched_pmhc_speedup.py`):**
   - Compare unbatched reference vs new batched path on Class I + Class II monoallelic + polyallelic + mixed-length batches in `eval()` mode (`max_abs_diff < 1e-4` on every output: `value`, `elution_presentation`, `binding`, `processing`, `stability`, `assay_values`, `tcell_values`) AND verify exact backward gradient parity (`max_abs_diff < 1e-4` on all parameter grads with `dropout=0`).
2. **Full Existing Test Suite:** All 830+ existing `pytest` tests + `ruff check` must pass with 0 regressions.
3. **CPU + H100! Speed & VRAM Benchmark:** Measure before/after wall time (`s/step`) and peak VRAM (`GB`) on the exact 24-row Class II polyallelic batch (CPU) and a 50-step `H100!` Modal benchmark comparing `bs=32` and `bs=64`!
