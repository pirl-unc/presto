# Wave J Five-Bottleneck Speedup Plan (`2026-12-28`)

## Context & Verified Bottlenecks (from Live Wave J `H100!` Step 25–100 Logs)

Live Wave J telemetry (`J0`–`J7`, commit `6c62cb16`, standalone Hitlist v16 `SCHEMA_VERSION=8`) verified zero crashes/OOMs/NaNs across all 8 arms, and exposed five high-leverage bottlenecks:

| # | Bottleneck | Live Evidence | Target Fix | Expected Gain |
|---|---|---|---|---|
| 1 | Shared-Bank redundant `(peptide, allele)` binding pairs | `Up = 50.8k–76.1k` because `pair_to_idx` keyed on `(di, ai)` where `di` includes N/C flank-dropout & localization (`2×–4×` dupes per peptide) | Key `pair_to_idx` on `(dec_e.peptide, ai)` + store unmasked canonical entry for hard-decoy replay | **~2×–3× fewer binding pairs**, 100% bit-identical math |
| 2 | Multiplicative `n_sub_banks=2 × exact_len` bank explosion + unbinned `expr` | `Upr = 110k–195k` presentation triples/step | Default `n_sub_banks=1`, coarse Class II length buckets (exact `8–12` for Class I), `0.25` `log1p(TPM)` expr binning | **~1.5×–2.0× additional cut** to `Up` and `Upr` |
| 3 | Idle `32–34 GB` H100 VRAM on `J5` (`47 GB`) & `J7` (`45.6 GB`, `22.5 s/step`) | `L_15M` & `bs=4096` drop out of Phase A and checkpoint ~95% of shared-bank chunks | Raise H100/H200 `fuse_sb_max` & initial `sb_skip_ckpt_budget` in `HardwareRuntimePlanner` + add dynamic AIMD `sb_skip_ckpt_budget` ramp/OOM-backoff in `AdaptiveMicrobatchController` | **~2×–3× faster `J5` & `J7`**, portable across all GPUs |
| 4 | Uncollated `fast_peptide_ms_rows` + GPU-thread aux collation + `Eq(s, 1)` compile guards | `1,024–2,048` raw Python `Observation`s/step; aux steps add `+1.5–4.5 s`; `symbolic_shapes` `Eq(s36, 1)` warnings | Add pinned `CollatedFastPeptideMSBatch` + `forward_peptide_ms_collated`, pre-collate `apc+cswap` & `dia_dda` in `StepPrefetcher`, merge tiny `sb` trailing slices & bucket `max_p_sl` | **~0.8–2.0 s/step saved**, zero late shape recompiles |
| 5 | Cold-start wall-clock tax: `487 s` pool load + `180–255 s` `torch.compile` | `~11–12 min` before Step 2 on every Modal/GCP run | Persistent `TORCHINDUCTOR_CACHE_DIR` / `TRITON_CACHE_DIR` + atomic fail-closed LZ4 Arrow IPC cache for normalized Hitlist v2 streams & sampler indexes | **`~12 min → <1–2 min`** warm startup across Modal & GCP |

## Verification Criteria

1. **Exact numerical parity (`<1e-5`):**
   - `SharedBankNegativeEngine` with `(peptide, ai)` deduplication matches independent `forward_batch` on every `(pos, neg)` slot to `<1e-5`.
   - `forward_peptide_ms_collated` matches `forward_peptide_ms_batch` to `<1e-5` (forward + backward gradients across `bulk_observation`, `ms_response`, `ms_quantity:retention_time`, `ms_quantity:ion_mobility`).
   - Pre-collated aux contrasts (`apc+cswap`, `dia_dda`) match uncollated paths to `<1e-5`.
   - Hitlist v2 disk cache produces exact identical row counts, stream contents, and `test_accessed=False` enforcement on cold-build vs warm-hit and invalidates cleanly on any policy/manifest change.
2. **Hardware generalizability:**
   - All `HardwareRuntimePlanner` profiles (`CPU`, `MPS`, `T4`, `L4`, `A100-40`, `H100-80`, `H200-141`) maintain strict monotonicity and lossless AIMD `sb_skip_ckpt_budget` OOM backoff.
3. **Full checks:**
   - `ruff format --check`, `ruff check`, `ty check --error-on-warning`, and full focused pytest suites (including `test_gradient_flow_all_outputs_to_inputs.py`, `test_hardware_runtime_planner.py`, `test_shared_bank_negatives.py`, `test_tensor_batch_collation.py`, and new cache/fast-MS parity tests).
