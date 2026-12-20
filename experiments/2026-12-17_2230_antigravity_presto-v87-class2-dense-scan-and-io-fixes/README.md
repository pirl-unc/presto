# Presto V8.7 — Class II Dense Shift-Scan, Stability Sqrt-Sampling, & Full General I/O Wiring Fixes

- **Experiment ID:** `2026-12-17_2230_antigravity_presto-v87-class2-dense-scan-and-io-fixes`
- **Date:** 2026-12-17
- **Agent / Model:** Antigravity (Gemini)
- **Git Branch:** `feat/unified-hitlist-v12-corpus`
- **Status:** Implemented, unit-tested (44/44 `tests/test_presto_v8.py`, 80/80 across V8/V12/V6 suites, `ruff check` / `ruff format --check` / `ty check --error-on-warning` all 0 errors), ready to launch.
- **Reproducibility Bundle:** `experiments/2026-12-17_2230_antigravity_presto-v87-class2-dense-scan-and-io-fixes/reproduce/{launch.sh,launch.json,source/runplz_presto_v6.py}`
- **Design Audit Spec:** [docs/v86_general_io_audit.md](../../docs/v86_general_io_audit.md)

## Motivation (Direct Diff from Frozen V8.6 Baseline)

The completed Step-1,500 `V8.6` Colab L4 baseline (`2026-12-17_1140_antigravity_presto-v86-unified-v12-colab`) validated **`IC50 I = 78.2%` SoTA** (`I__ic50__fluor AUROC500 = 0.975`, `I__kd_via_ic50__radio AUROC500 = 0.971`), **`1:99 I = 49.2%` (`MS = 54.7%`)**, **`RT = 0.934` / `IM = 0.689` / `DIA-DDA = 0.373`**, and **`10/10` Biological Causality**, while isolating **three exact root causes** fixed here in `V8.7`:

1. **Class II Presentation Bottleneck (`V8.6` `1:99 II = 5.8%`, `Phys = 0.0083`, `DR01 span = 7.41`):**
   - Replace `K=4` soft-NMS averaging with exhaustive **dense 1-residue contiguous window scan** (`--use-dense-shift-scan`, `w0 ∈ [6, 10]` centered at `8.0` = 9-mer core, zero dead soft-NMS parameters).
   - Add **groove-conditioned localized pocket routing** (`--groove-conditioned-contact`) + **50/50 single-chain vs two-chain groove slot entropy** in `initialize_v8_structural_priors`.
   - Fix **WT `delta_load` inversion**: bound WT residual (`--pres-wt-delta-bound 2.0`, `--pres-residual-l2-weight 0.02`) while keeping `c_delta_ctx` (`KO`/cytokine perturbations) exact `0.0` at WT and unconstrained.
   - Fix **Class II `AlleleSwapPool`** (`min(id_g1, id_g2) < 0.94` + 50% reserved for same-locus `DRB1`/`DQB1`/`DPB1` contrasts previously rejected by invariant `HLA-DRA`).
   - Add **class-aware Class II elution supervision**: `--k-hard-cls2-max 2`, `--class2-parent-length-fraction 1.0`, and `--monoallelic-cls2-warmup-frac 0.35`.
2. **Stability `I__radioactivity__clean` Collapse (`V8.6` `-0.2208` vs `V8.5c` `+0.5286`):**
   - Root cause found in `V8.6` closeout: uniform `_sample_stratified(stab_buckets, 20)` across 13 strata sampled the 2-row `('II', 'half_life', 'radioactivity')` bucket every step alongside only ~2 rows/step of the 23,960-row Class I dataset (50% of every `half_life_radio` batch = 2 overfitted Class II rows!).
   - Fixed via **temperature-smoothed `sqrt(n)` stratified sampling** (`_sample_sqrt_stratified`), raising Class I `half_life` radioactivity throughput by `~7×` while keeping rare strata smoothly supervised.
3. **Six Silent General I/O Wiring Fixes (from `8.39M`-row v12 + Step-1,000 checkpoint audit):**
   - Hydrate `grooves_on_same_chain` (`100% None` in v12 shards) unconditionally in `ensure_4domain_mhc()` & `resolve_mhc()`.
   - Parse prefixed `ctx.interventions` (`transfection:` / `transduction:` `+1.0`, `knockout:` / `inhibitor:` / `drug:` `-1.0`) + add 6 Ensembl 110 human proteins (`IFI30`, `IL2`, `PSME1`, `PSME2`, `TLR2`, `TLR3`).
   - Remove OOD zero-wipe on `delivery="peptide"` in `_encode_processing_junctions()` (exogenous gating stays purely at `c_endog=0` in Stage 3).
   - Fix `compute_v8_tcr_infonce_loss` to include `endpoint="tcell_response"` (previously `0` paired TCRs!) + raise `--tcr-paired-batch-size 48`.
   - Hydrate T-cell protocol fields via `enrich_tcell_observation_context()`, align `_TCELL_PROTOCOL_VOCAB`, and hydrate explicit `coreceptor` on `pmhc_quantity:nk_*`.
   - Add pure-Q1 `--enzyme-contrast-weight 0.15` (0.0 MS gradient) + anchor sparse `tm` → `td50 (°C)` and `koff` → `ln(2)/(60 * half_life)`.
   - Added held-out `paired_tcr_probe`, `q1_enzyme_probe`, and `general_io_probe` to every validation step.

## Launch Command

```bash
# Default: Colab L4 (bs=256, lr=3.5e-4, eval every 250 steps, 3,000 steps)
PRESTO_GPU=L4 bash experiments/2026-12-17_2230_antigravity_presto-v87-class2-dense-scan-and-io-fixes/reproduce/launch.sh 42 3000

# Modal H100! (bs=512, lr=4.5e-4)
PRESTO_BACKEND=modal PRESTO_GPU=H100! bash experiments/2026-12-17_2230_antigravity_presto-v87-class2-dense-scan-and-io-fixes/reproduce/launch.sh 42 3000
```
