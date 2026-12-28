# Dedicated Lab Digestion Head, 3-Way Bulk MS Split, Dynamo Zero-Recompile Fix & Tensor-Native Collation (`v15`)

- **Experiment ID:** `2026-12-28_0410_antigravity_v15-tensor-collation-and-lab-digestion`
- **Date:** `2026-12-28`
- **Agent / Model:** Antigravity
- **Branch / Parent Commit:** `feat/tensor-collation-and-lab-digestion` (cut from `e1346ffb`, clean parallel track alongside Codex Draft PR `#283` `codex/register-presentation`)
- **Design Spec:** [`experiments/agents/claude/plans/2026-12-27_lab-digestion-and-tensor-collation.md`](../agents/claude/plans/2026-12-27_lab-digestion-and-tensor-collation.md)
- **Reproducibility Bundle:** [`reproduce/launch.sh`](reproduce/launch.sh) · [`reproduce/launch.json`](reproduce/launch.json) · [`reproduce/source/`](reproduce/source/)
- **Raw Benchmark Output:** [`local_mps_benchmark.json`](local_mps_benchmark.json)

---

## 1. Scope, Dataset Contract & Test-Split Policy

- **Experiment Type:** Architecture/routing isolation, TorchDynamo compiler fix, numerical/gradient parity verification, and runtime throughput benchmark. **No predictive model training or held-out test evaluation was performed** — canonical Hitlist `TEST` remained strictly sealed (**`test_accessed = False`**) and unpublished UNC NUT carcinoma remained untouched. Because this study measures exact output/gradient parity (`<1e-5`), strict gradient isolation (`0.0` off-target grad), Dynamo recompile counts, live `v15` ingestion split counts, and step throughput rather than training a new checkpoint, no validation/test prediction `.npz` dumps were produced.
- **Dataset Contract:** Standalone `SCHEMA_VERSION = 6` Hitlist `v15` (`~/.hitlist/releases/v15`, `bulk_ms_peptides.parquet` `3,621,907` rows, 100% `train`, `verify_integrity = True`, `test_accessed = False`), plus realistic Wave I-matched augmented step batches for local MPS/CPU timing (`bs=128/256` end-to-end MPS forward; `bs=1024/2048/4096` CPU pre-collation; `1,024`-row fast peptide-only MS).
- **Hardware Contract:**
  - **Requested Modal GPU:** `PRESTO_MODAL_GPU=H100!` (`MODAL_IMAGE_BUILDER_VERSION=2025.06`) via [`scripts/modal_profile_v15_step.py`](../../scripts/modal_profile_v15_step.py).
  - **Modal Status:** Blocked at submission by `Error: Workspace ac-jIp1WeMGmxkiXzdiWB5ltd has exceeded its spend limit`. The profiler is frozen in [`reproduce/source/modal_profile_v15_step.py`](reproduce/source/modal_profile_v15_step.py) and ready to run once workspace spend budget is raised.
  - **Observed Local Hardware:** Apple Silicon MPS (`device="mps"`, macOS, `torch==2.16.0`, 8 CPU threads) using the full `d_model=256`, 4-layer `G1` (`sliding_softpocket` + `GrooveSurfaceTransformer` + dedicated MS encoder + `MechanisticERAPModule` + `LabDigestionHead`, `11,080,853` params).

---

## 2. Live Hitlist `v15` 3-Way `bulk_ms_peptides.parquet` Biological Split (`verify_integrity = True`, `test_accessed = False`)

Previously `data/hitlist_v2_loader.py` routed all `detected & is_primary_precursor` rows in `bulk_ms_peptides.parquet` as `bulk_observation` into `bulk_proteomics_digests`, dropping all `detected=False` synthetic MS1 negatives and forcing laboratory tryptic digests into endogenous cellular `cytosolic_processing`.

| Protocol Bucket (`samples.ms_prep_protocol`) | Emitted Stream | Canonical Endpoint | Model Path (`--separate-lab-digestion`) | Observed `v15` Rows | Gradient Isolation Verified |
|---|---|---|---|---:|---|
| `enzymatic_digest` / `unknown` / `""` (`Bekker-Jensen_2017` 4-protease + whole-cell lysates) | `bulk_proteomics_digests` | `bulk_observation` | `LabDigestionHead` (`32,350` params) `+ ms_flyability_logit` | **`2,048,019`** | `grad_lab_digestion > 0`, `grad_ms > 0`; **`grad_processing == 0.0`**, **`grad_binding == 0.0`** |
| `mapp` (`goldberg_2025_mapp`, `wolf_levy_2018_mapp*`) | `mapp_proteasome_ms` | `elution_processing_observation` (`enzyme="proteasome"`) | `cytosolic_processing_logit(proteasome) + ms_flyability_logit` | **`209,132`** | `grad_processing > 0`, `grad_ms > 0`; **`grad_lab_digestion == 0.0`**, **`grad_binding == 0.0`** |
| `synthetic_library` (`proteometools_ms1`, `stopfer_2021_surequant_isomhc`) | `ms1_detectability` | `ms_response` (preserves `detected=True` & `False`) | `ms_flyability_logit` only | **`78,963`** (`72,852` pos / `6,111` neg) | `grad_ms > 0`; **`grad_lab_digestion == 0.0`**, **`grad_processing == 0.0`**, **`grad_binding == 0.0`** |

- `compute_v8_enzyme_contrast_loss` also strictly separates laboratory proteases (`trypsin`, `chymotrypsin`, `lysc`, `gluc` → `LabDigestionHead`) from endogenous cellular proteases (`proteasome`, `ERAP`, `cathepsins`, `legumain` → `cytosolic/endolysosomal` processing).

---

## 3. TorchDynamo Zero-Recompile Fix, Fast Peptide-Only MS & Tensor-Native Collation Results

### A. `HeteroscedasticAssayReadout` Dynamo Recompile Fix (`models/presto_v8.py`)
- **Root cause in Wave I `H100!` logs:** `torch._dynamo hit config.recompile_limit (32)` on `_forward_tensor_core` due to `prior_bias_t` alternating between `nn.Parameter` (`requires_grad=True`) and constant `0.0` (`requires_grad=False`), plus `e_mod=None` vs. `Tensor` and 1D/2D/3D ranks.
- **Fix:** Flattened inputs to 2D `(-1, d)`, split `_compiled_core_nomod` vs. `_compiled_core_mod` (also skipping 4 dead `e_mod` matmuls on >75% of readout calls), and applied `+ prior_bias` outside compiled graphs.
- **Verified Result:** Across mixed 1D/2D/3D shapes, `Parameter` vs. `0.0` `prior_bias`, and `None` vs. `Tensor` `e_mod`, compiled frame count stays **`<= 4`** with **`0` post-warmup recompiles** and `<1e-5` parity vs. eager.

### B. Local Apple Silicon MPS & Host-CPU Throughput + Parity (`local_mps_benchmark.json`)

| Benchmark Condition (`d=256`, `G1` `11.08M` params) | Total Rows | Unique Pairs / Alleles | Background CPU Pre-Collate (`ms`) | Baseline `forward_batch` (`ms`) | Optimized Path (`ms`) | GPU-Thread Saved (`ms`) | Speedup | Max Abs Parity Error |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `full_forward_bs128` (`forward_collated` vs. `forward_batch`) | `739` | `1,041 / 45` | `23.2` | `937.2` | **`803.6`** | `-133.6` | **`1.17×`** | **`9.54e-7`** |
| `full_forward_bs256` (`forward_collated` vs. `forward_batch`) | `1,343` | `2,068 / 45` | `58.2` | `1,421.5` | **`1,040.6`** | `-380.8` | **`1.37×`** | **`9.54e-7`** |
| `fast_peptide_ms_1024` (`forward_peptide_ms_batch` vs. `forward_batch`) | `1,024` | `0 / 0` (MHC-free) | `—` | `508.7` | **`176.1`** | `-332.6` | **`2.89×`** | **`0.0`** |
| `cpu_prefetch_collate_bs1024` (async `StepPrefetcher`) | `4,953` | `8,194 / 45` | **`278.6`** | `—` | *overlapped* | `—` | `—` | `<1e-5` (unit) |
| `cpu_prefetch_collate_bs2048` (async `StepPrefetcher`) | `9,804` | `16,340 / 45` | **`436.8`** | `—` | *overlapped* | `—` | `—` | `<1e-5` (unit) |
| `cpu_prefetch_collate_bs4096` (async `StepPrefetcher`) | `19,510` | `32,655 / 45` | **`1,013.8`** | `—` | *overlapped* | `—` | `—` | `<1e-5` (unit) |

- **Strict End-to-End Parity (`tests/test_tensor_collation_parity.py`):** Verified **`max |forward_collated - forward_batch| < 1e-5`** across all 22 active endpoints (`primary_mu`, `primary_log_var`, `row_pres_mu`, `row_obs_mu`, `surface_only`), EVERY parameter gradient, AND every updated model parameter after a full `train_step_v8` + `AdamW.step()`.
- **Full Regression Suite:** `85/85` tests passing across 7 suites; `15/15` touched files pass `ruff format --check`, `ruff check`, and `ty check --extra-search-path /Users/iskander/code --error-on-warning` (`0` warnings).

---

## 4. Takeaway & Next Action

1. All new behavior is cleanly modularized (`models/lab_digestion.py`, `data/tensor_batch.py`) behind opt-in CLI flags defaulting to legacy behavior (`--separate-lab-digestion`, `--aux-every-k-steps`, `--fast-peptide-ms-batch-size`, `--use-tensor-collation`) for 100% checkpoint compatibility and clean rebase alongside Codex PR `#283`.
2. Once the Modal workspace spend limit is increased, run:
   ```bash
   MODAL_IMAGE_BUILDER_VERSION=2025.06 PRESTO_MODAL_GPU=H100! \
     modal run scripts/modal_profile_v15_step.py --include-collated
   ```
   to capture live `H100!` `s/step`, VRAM, and full-epoch wall-clock/cost numbers across `bs=1024/2048/4096`.
