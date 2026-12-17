# Presto V8.5e — 5-Stage Progressive Curriculum + Wave 11 DIA/DDA Quantitative MS on Colab GPU (`T4 fp16+GradScaler`)

- **Experiment ID:** `2026-12-16_1120_antigravity_presto-v85e-progressive-wave11-colab`
- **Date:** `2026-12-16`
- **Agent / Model:** Antigravity (Gemini)
- **Master Planning Issue:** [`pirl-unc/presto#218`](https://github.com/pirl-unc/presto/issues/218)
- **Upstream Hitlist Intensity Issue:** [`pirl-unc/hitlist#1183`](https://github.com/pirl-unc/hitlist/issues/1183)
- **Plan Spec:** [2026-12-16_v85d_progressive_curriculum_plan.md](../agents/claude/plans/2026-12-16_v85d_progressive_curriculum_plan.md)
- **Reproducibility Bundle:** `reproduce/launch.sh`, `reproduce/launch.json`, `reproduce/source/runplz_presto_v6.py`
- **Status:** **CLOSED / SUPERSEDED by `V8.5g` (`2026-12-16_1625_antigravity_presto-v85g-causal-noninterference-ablation`) & `V8.5h` (`2026-12-16_2215_antigravity_presto-v85h-causal-guarded-3k-colab`)** — `V8.5f` validated streaming `_load_pool()`, 10-axis low-rank MS covariates, Wave 11 RT/IM/DIA-DDA (`Step 500: RT=0.883, IM=0.707, MS1=0.592, DIA-DDA=0.341`), and native `fp16+GradScaler` (`2.2×` Stage-2 speedup) before being superseded by causal-guarded `V8.5g/h`.
- **Branch:** `feat/v6-unified-causal-presto`
- **Test Split Policy:** `test_accessed = False` (sealed TEST remains untouched; all validation metrics are strictly held-out VAL).

## Hardware & Precision Contract
- **Backend:** Google Colab (`runplz colab`, `ColabConfig(auth="oauth2", high_mem=True, on_finish="stop")`)
- **Requested GPU:** `T4` High-RAM (`14.56 GB` VRAM, `51.0 GB` host RAM; Colab `L4`/`A100`/`G4` returned HTTP 503 capacity unavailable at launch time, while `T4` High-RAM provisioned reliably).
- **AMP Precision:** **`fp16 + torch.amp.GradScaler("cuda")`** (`--use-fp16-amp`, with fp32-exact `heteroscedastic_tobit_loss`), unlocking T4 Turing fp16 Tensor Cores (`65 TFLOPS` vs `8 TFLOPS` fp32 in V8.5c). Automatically uses native `bf16` when run on `L4`/`A100`/`H100`.

## Dataset & Curation Contract
- **Base Corpus:** `hitlist281_plus_bulk4enz_plus_quantapc2109_plus_wave9b_q1` + `use_wave10_shards=True` (continuous yeast, ProteomeTools MS1, HLA-E × NKG2A/C, quantitative abundance) + `151` PDB crystal registers (`core_align_weight=0.12`).
- **Wave 11 DIA/DDA Quantitative MS Shards (`presto-checkpoints:/2026-12-16_wave11-dia-dda-intensity`):**
  - `wave11_dia_dda_observations.parquet`: leak-free (`ClassSeparatedProtectedIndex`-screened, `Gallus`/`Canis` holdout species excluded) run-grouped `elution_quantity:*` observations with canonical `MS_ASSAY_VOCAB` covariates (`acquisition_mode`, `pulldown_antibody`, `prep_protocol`, `search_mode`, `quantification_level`, `ms1_resolution_tier`, `labeling_chemistry`) and both observed (`qualifier="="`) and below-LoD (`qualifier="<"`) rows.
  - `wave11_paired_dia_vs_dda.parquet`: peptide-disjoint split of `pxd051490_slp_dia_dda` (`log10(DIA) - log10(DDA)` on identical biological donor+stimulus samples, supervising `ms_detectability(DIA) - ms_detectability(DDA)` with biological presentation cancelled).
- **Stability Quarantine:** `1014192`/`1014194` rank-only; clean `half_life`/`koff`/`kon`/`tm`/`td50` absolute heteroscedastic Tobit.
- **OTF Decoys & Synthetic Negatives:** `85%` parent-length-matched proteome decoys, `hard_pool_size=64`, `k_hard: 0 -> 8`, causal cross-endpoint negatives, `allele_swap_weight=0.12`, counterfactual `coreceptor_swap_weight=0.08` (CD8 ↔ CD4 on known-coreceptor real positives only), symmetric paired-TCR `tcr_infonce_weight=0.15` (real paired TCRs only). Missing inputs (MHC/coreceptor/TCR) are never turned into synthetic negatives.

## Tested Conditions (Apples-to-Apples on Colab T4 `fp16+GradScaler`, `M_5.3M`, `bs=256`, `lr=3.0e-4`, `seed=42`)
1. **`progressive` (`V85e_progressive_wave11_s42`):** 5-stage progressive curriculum (`resolve_v8_progressive_stage`, `stage_fracs=(0.05, 0.17, 0.54, 0.12, 0.12)`, `stage1b_mhc_weight=0.0` per Exp 1 negative finding on coarse MHC class/species polymorphism collapse):
   - Stage 1 (steps `1..150`): MHC-free `Q1` cleavage/TAP + `Q4_ms` MS1 + bulk + paired `DIA-vs-DDA` pre-anchoring.
   - Stage 2 (steps `151..660`): Unlock `Q0` `poly_grid_geom_attn` (Class I/II binding, clean stability, yeast, 151 PDB crystals, pure-Q0 `allele_swap`) + Stage 1 replay.
   - Stage 3 (steps `661..2280`): Unlock `Q3` presentation + MS elution + APC KO contrasts + Wave 11 run-grouped DIA/DDA intensities, dampening `q14_anchor` (`Q1`/`Q4_ms`) LR to `0.2×` in-place (zero AdamW reset!) under 2-tier Protected-Core FAMO (`>=82%` core floor).
   - Stage 4 (steps `2281..2640`): Unlock 4-way `Q5a` coreceptor + population CD8+/CD4+ T-cell (4 assay families) + NK receptors + `coreceptor_swap` + Stages 1–3 replay.
   - Stage 5 (steps `2641..3000`): Unlock `Q5b` localized CDR-preserving `_LocalizedTCRAttention` + symmetric `tcr_infonce` + full 11-family joint cosine-decay polish.
2. **`joint` (`V85d_joint_wave11_s42`):** Exact matched control with identical model, Wave 10 + Wave 11 data, `fp16+GradScaler`, Protected-Core FAMO, `coreceptor_swap`, `tcr_infonce`, and hyperparameters, without `--progressive-curriculum`.

## Live Status & Telemetry
- **Arm A (`V85e_progressive_wave11_s42__M_5.3M__s42__47628ac6`, `12,485,296` params, zero sidecars):** **TRAINING on Colab Tesla T4 High-RAM** (`14.56 GB` VRAM, `51.0 GB` host RAM, session `runplz-presto-v6-unified-causal-dag-run-presto-v6-0394fe`, commit `590a11c3`).
  - Staged all shards + Wave 10 + embargo-clean Wave 11 in `77.5s`; loaded all pools cleanly in `426.4s` (zero OOM).
  - Stage 1 (`stage1_identifiability`): Step 1 `loss=1.3001`, `dd=0.286`, `3.44 s/step`, `0.9 GB` VRAM → Step 25 `loss=0.9847`, `dd=0.305`, `0.88 s/step`, `1.0 GB` VRAM.
  - Step 500 VAL probes (synced to `presto-checkpoints:/2026-12-12_presto-v6-unified-causal-dag/V85e_progressive_wave11_s42__M_5.3M__s42__47628ac6`): `ms1_val_intensity_spearman=0.6253`, `paired_dia_vs_dda_val_spearman=0.3172`, `IC50 II=+0.2643`, `HL74=+0.1439`; Stage 2 ran at `6.13 s/step` (`3.2 GB` VRAM).
  - Stage 3 (`stage3_q3_elution_ms`, `q14_lr_scale=0.2` from Step 661): Step 700 `loss=1.4206`, `elut=0.7635`, `aff=1.6888`, `stab=0.6306`, `dd=0.277` → Step 800 `loss=1.3868`, `elut=0.6376`, `dd=0.248` (`42.52 s/step` on emulated `bf16`, `11.0 GB` VRAM).
  - Raw log: `modal_runs/2026-12-16_v85e_progressive_wave11_M_5.3M_s42_colab_T4/runplz-presto-v6-unified-causal-dag-20261216-112644.log`.
- **Arm V8.5f (`V85f_progressive_diadda10lr_fp16_s42`):** Upgraded DIA/DDA + native-`fp16` Tensor Core arm launched on a second Colab GPU with:
  - Distinct paradigm heads (`elution_quantity_{dda,dia,targeted}` with learned positive $\alpha_m$, `ms_detectability_{dda,dia,targeted}`),
  - **10 orthogonal low-rank (`d_ms=32 -> d_model`, zero-init, AdamW WD) MS covariate axes** (`MS_ASSAY_VOCAB` + legacy `canonicalize_ms_assay_context()`): `alkylation_state`, `labeling_chemistry`, `fragmentation_mode`, `prep_protocol`, `acquisition_scheme`, `analyzer_family`, `ion_mobility`, `search_mode`, `rescoring_method`, `id_evidence` (backfilled from Hitlist `v12/samples.parquet` by PMID: `alkylation_state` 0→64.6k, `fragmentation_mode` 0→90.4k, `rescoring_method` 51.7k; upstream curation bugs filed in `pirl-unc/hitlist#1272`),
  - Strictly MHC-free **`ms_quantity:retention_time` (16.1k)** & **`ms_quantity:ion_mobility` (5.6k)** physics supervision on `z_ms`,
  - True native **`fp16 + GradScaler` Tensor Cores** (`is_bf16_supported(including_emulation=False)`) + **row-group streaming `_load_pool()`** with `pa.default_memory_pool().release_unused()` (fits cleanly on 12.7 GB Standard-RAM Colab T4 without Arrow RSS OOM).
