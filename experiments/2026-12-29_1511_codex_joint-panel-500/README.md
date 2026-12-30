# Grouping and interaction losses in joint G1 training

29 December 2026 · Codex (GPT-6) · [Design](../agents/codex/plans/2026-12-29_joint-panel-500.md) · [Configuration](reproduce/launch.json)

The first 500 optimizer updates of the frozen G1 multitask recipe, with validation every 100 steps. C0 keeps the ordinary measured allele pairs. C1 rearranges those pairs within 100-step blocks at fixed per-step class, endpoint, method and close/general counts. C3 uses the exact C1 ordering and changes the loss only on complete panels. The frozen 2,972-step schedule keeps its warmup and decay positions. No new training inputs, no binary threshold and no C2. All arms start from scratch. Canonical TEST and blind cohorts stay sealed during model selection.

[CPU error slices](results/control-forensics.json) · [Exposure contract](results/decks.json) · [Launcher](reproduce/launch.sh). Pinned Hitlist v16, 2.223.0 schema 8 from the original [G1 campaign](../2026-12-28_2035_codex_gcp-g1-ligand-epoch/README.md), including its original embargo. Preflight used only train and the prior validation predictions. Frozen [IC50 validation targets and groups](../2026-12-29_1408_codex_panel-500/results/validation.npz).

## Decision

**Keep G1 and the C0 multitask recipe.** No grouping or loss change met the predeclared promotion rule. C1 led Class II ranking at the final update, but its three-checkpoint median trailed C0 and it had worse absolute prediction error. C3 partially recovered that error without showing a reliable ranking advantage. Leave C2 and the strict Kd threshold deferred. [Three-page report](../../output/pdf/presto-joint-panel-500.pdf) · [All checkpoints](results/trajectory.csv) · [Paired contrasts](results/contrasts.csv) · [Per-allele estimates](results/alleles.csv)

| Arm | Single change | Filtered II macro rank at 500 | Median at 300 / 400 / 500 | % of external | RMSE | Bias | Residual SD |
|---|---|---:|---:|---:|---:|---:|---:|
| C0 | Frozen joint recipe | 0.2320 | 0.2037 | 60.8% | 1.279 | +0.652 | 1.101 |
| C1 | Regroup existing pairs | 0.2534 | 0.1742 | 66.4% | 1.345 | +0.800 | 1.081 |
| C3 | Replace eligible terms on C1 batches | 0.2131 | 0.1789 | 55.8% | 1.295 | +0.700 | 1.089 |

The primary metric is unweighted mean within-allele Spearman on a frozen filtered Class II exact IC50 validation panel. Its 676 rows represent 28 alleles and 98 peptide families. Collapse repeated I/L-equivalent peptide and allele cells by median. Include the 13 alleles with at least ten distinct clusters and nonconstant target. All errors use log10 nM. Positive bias means the model predicts higher concentrations. The Dec 28-29 [external predictions](results/references.csv) give 0.3817 for NetMHCIIpan 4.3e BA. Ratios are descriptive, without a ceiling at 100%. The earlier G1 at update 500 scored 0.2636. Numerical paths, hardware scheduling and training order can move this metric. Treat C0 in this study as the control.

| Step 500 | Historical IC50 I / II | Interaction | 1:99 PPV I / II | 1:999 PPV I / II | Half-life I | CD8 / CD4 AUROC |
|---|---|---:|---|---|---:|---|
| C0 | .666 / .454 | .293 | .385 / .200 | .147 / .058 | .190 | .613 / .521 |
| C1 | .624 / .443 | .267 | .392 / .258 | .142 / .033 | .234 | .615 / .531 |
| C3 | .688 / .454 | .264 | .401 / .192 | .141 / .075 | .238 | .618 / .535 |

The historical panels contain 169 and 1,170 rows. Pooled reference Spearman is 0.779 for MHCflurry 2.5 and 0.778 for NetMHCIIpan 4.3e. Substantial public training overlap limits the second comparison. Half-life uses 74 examples. The historical interaction diagnostic is the signed correlation over 164,298 overlapping four-cell contrasts from a single study (PMID 15749848) with only 120 participating peptides. Its paired uncertainty resamples peptides, weighting each rectangle by the multiplicity of both peptides. These are secondary checks. [Exact regression, binary metrics at 500 nM and IC50-specific validation loss](results/metrics.csv) · [Detector and exposure slices](results/slices.csv) · [End-of-run summary](results/last.csv)

### What transferred

1. **Measure the offset as well as ranking.** C1 minus C0 at 500 was +0.0214 for ranking (paired 95% family interval -0.0616 to +0.0793) and -0.0295 on the late median (-0.1341 to +0.0736). C1 improved 7 of 13 eligible alleles. RMSE rose 0.0657 (+0.0274 to +0.1024). Decomposing mean squared error into squared bias and residual variance shows the main problem. Bias increased 0.148 (+0.096 to +0.202), while residual SD changed -0.020 (-0.055 to +0.014). This descriptive decomposition fits no calibration to validation labels.
2. **Preserve the shared level when learning differences.** C3 minus C1 reduced bias by 0.100 and RMSE by 0.050 (-0.094 to -0.008), yet ranking moved -0.040 (-0.100 to +0.043). Versus C0 the C3 rank difference was -0.019 (-0.108 to +0.069) and the RMSE difference +0.015 (-0.031 to +0.063). The six contrasts from four aligned gaps have three independent directions. Subtracting the common gap removes 39.1% of the sum of squared target gaps in the treated Class II panels. That fraction describes the measured targets. Loss weights and gradients depend on model errors. The other terms still supervise absolute affinity. A future single-factor comparison could retain the common-gap term. There is little reason to expand the loss until there is broader verified support.
3. **Audit the source behind a panel key.** A naive sample key mixed IEDB references in 123 of 150 Class I and 142 of 254 Class II preliminary panels with otherwise known assay metadata. The initial reservation was canceled before allocation. [Original grouping](results/rejected/provenance.json) · [Recomputed grouping](results/provenance.json). The final training-only grouping uses original reference, method, assay comments and response metadata in addition to sample, endpoint, preparation, mechanism, detector, units and resolved groove pair. All eight cells must agree. Rebuilding groups can rescue measurements, so the new count differs from the old count minus rejected panels. Study identity never enters inference. Matching metadata cannot establish a shared plate.
4. **Check the actual dose.** Of 6,000 Class I and 12,000 Class II cross-allele pairs, C3 changed just 276 and 584 (4.60% and 4.87%). There were no complete panels inside C0 updates. C1 and C3 each contained 69 and 146. The latter covered 432 distinct peptides, all radiometric. Two source references supplied 144 of the 146. Of 676 filtered validation rows, 495 used optical measurements. This experiment tests sparse grouping within a fixed mixture. It does not establish the effect of oversampling, different assay coverage or a longer schedule. [Support](results/treatment.json)
5. **Separate learning speed from transfer.** The step-100 Class II macro scores of 0.204, 0.224 and 0.269 dropped to 0.117, 0.068 and 0.137 at 200 while joint losses continued downward. C3's early lead reversed by 500. Across all steps, 72.4%, 75.6% and 76.8% of updates hit gradient clipping. C1 also improved Class II PPV at 1:99 while dropping at 1:999. A screen selected on a single early checkpoint, overall loss or one negative ratio would answer a different question.

Family intervals use 4,000 draws paired across arms and checkpoints. The late median is recalculated in each resample. Degenerate draws are discarded for that comparison without changing the allele set. The retained counts and 99% intervals are in the contrast file. These intervals condition on one seed. Multiple secondary endpoints are exploratory. No inference is made about the distribution across training seeds.

## Reproduction and accounting

The archived G1 runner comes from 3ac6b115d9116dae508560484732425bb8de23eb, assembled on a dirty checkout at 1fd75acb23950042921b09c75b6cbd3d390bf4bb. The [source bundle receipt](reproduce/gpu-package.json) identifies the private bundle. The exact [input manifest](../2026-12-28_2035_codex_gcp-g1-ligand-epoch/results/input-sha256.json), release, curation and checkpoint conventions follow the linked G1 epoch. Hitlist v16 2.223.0, schema 8, train only, original protection sidecar, no validation or TEST rows in training, no new source of labels. The training-only source linkage uses the frozen binding.parquet fingerprint in provenance.json. Reported limits retain their censoring direction. Explicit negatives remain eligible and empirical DDA missingness is excluded. Canonical TEST and blind cohorts were withheld during selection (test_accessed = False). No test metrics or test prediction dumps were produced.

All three fresh processes used 13,887,049 parameters, seed 42, base batch 2,048, learning rate 0.0004, 100 warmup steps, Muon/AdamW, BF16, compiled kernels, EMA evaluation every 100 steps with 1:999 added at 500. The original configuration and defaults are pinned by launch.json and the archived source. The original log reports a denominator of 2,972 to preserve the schedule. The input iterator ends after 500. No pretraining. Exact IC50 labels use the assay readout, with canonical Kd logged separately. Other affinity and kinetic labels route to their original readouts. Elution labels train MS observation, while PPV uses presentation. Intensity, MS physics, processing, receptor and functional readouts retain their original routes. Each checkpoint has per-row assay predictions, log variance and Kd for the 2,015 IC50 observations. The inherited runner only emits aggregate metrics for several secondary tasks, so full multitask validation loss and paired secondary predictions are unavailable. The joint training curve is distinct from the exact IC50 validation loss.

C0 and C1 retain the pairwise SmoothL1 (beta 0.5) and ranking term (weight 0.30, margin 0.25). C1 only redistributes entire pairs within 100-update blocks, stratifying by class, assay and close/general deck. C3 changes eligible groups on the identical C1 draws. Align signs by groove pair, take all six differences of the four gaps divided by sqrt(2), apply the same regression and ranking terms, then assign the mean to each of the four original positions. The auxiliary weight is 0.20 with the original four-step cadence multiplier. Active updates are 1, 5, ..., 497. The other auxiliary weights, including nested consistency 0.15, register alignment 0.10, enzyme contrast 0.10, allele swaps 0.08, TCR InfoNCE 0.15 and fast MS 0.35, are unchanged.

[Verification](results/verification.json) matched every primary and fast-MS hash, the candidate banks, per-update counts, APC, paired MS and nested-set hashes. Every arm used 363,056 Class I and 148,944 Class II distinct typed ligand rows, 6,309,064 main rows before hard mining and 511,500 fast-MS rows. These totals include synthetic examples. Each 1,024-row ligand batch had eight ordinary and two hard decoys per ligand. Ordinary draws target six uniform and two same-protein, with 47,728 same-protein fallbacks over 500 steps. Hard mining used a shared bank of 128 and top 24 candidates. The total is 5,120,000 generated ligand negatives per arm. The selected hard-negative hashes differed on 499 steps for each arm pair. This preserves the mining policy and counts while allowing model feedback. C1 and C3 had identical measured pair order throughout. C0 differed on the 125 active updates and conserved the pair multiset over every block.

| Arm | Process minutes to final evaluation | Median update seconds | Peak GiB |
|---|---:|---:|---:|
| C0 | 79.8 | 6.38 | 77.83 |
| C1 | 71.4 | 6.42 | 77.68 |
| C3 | 71.6 | 6.46 | 77.83 |

Requested and observed one NVIDIA H100 80 GB HBM3 (79.18 GiB), GCP Flex Start, PyTorch 2.9.1+cu129. No Modal job. C0 paid cold startup costs. Time to deletion was 3.794 hours, about USD 30.35 at the USD 8/hour planning rate, or USD 31.51 including the earlier estimate. This is a budget estimate. Actual billing and storage charges are unavailable. The worker exited successfully. All 15 snapshots, summaries and completion markers were listed. No matching VM or disk remained. [Cleanup](results/cleanup.json) · [Cloud objects](results/cloud-artifacts.txt) · [Preflight](results/preflight.json)

### Replay

Run from the checkout root. The offline commands below validate the stored receipts, rebuild the tables and plot the PDF from the saved per-example IC50 predictions and linked frozen references. The experiment directories for the earlier registered campaigns must be available.

```bash
d=experiments/2026-12-29_1511_codex_joint-panel-500
OPENBLAS_NUM_THREADS=1 python "$d/reproduce/analyze.py"
python "$d/reproduce/report.py"
```

The private artifacts live at gs://pirl-presto/runs/2026-12-29_1511_codex_joint-panel-500/r2. To refresh them with credentials, use python "$d/reproduce/collect.py" C0 C1 C3 --attempt r2 before analysis. The training invocation was bash "$d/reproduce/launch.sh" r2 with JOINT_WORK=/private/tmp/presto-joint-panel-20261229. The launcher guards used IDs and refuses to overwrite a previous experiment. For a newly authorized run, allocate a fresh prefix, worker name and reservation files. Use the frozen private study.tgz and verify its SHA-256 against gpu-package.json. The startup script includes the offline environment, toolchain and package checks. It publishes a snapshot after each validation. Retries start incomplete arms from scratch to preserve the exact sample schedule.

To rebuild the bundle from source in a fresh working copy, use the earlier G1 extracted inputs and its archived package first on PYTHONPATH. The previous [binding screen](../2026-12-29_1408_codex_panel-500/README.md) describes creation of the validation pickle. The host steps below use private paths supplied through environment variables. The exact deployed bundle remains the byte-level reference.

```bash
export JOINT_WORK=/private/tmp/presto-joint-panel-20261229
export PYTHONPATH="$G1/package:$PYTHONPATH" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$JOINT_WORK"
r="$d/reproduce"
python "$r/support.py" "$G1"/inputs/*open* "$JOINT_WORK"
python "$r/link.py" "$JOINT_WORK" "$BINDING_PARQUET"
python "$r/preview.py" "$JOINT_WORK"
python "$r/provenance.py" "$JOINT_WORK" "$BINDING_PARQUET"
python "$r/treatment.py" "$JOINT_WORK"
python "$r/forensics.py"
python "$r/package.py" "$JOINT_WORK" "$PANEL_INPUTS_PICKLE"
PYTHONPATH="$JOINT_WORK/package:$PYTHONPATH" python "$r/check.py" "$JOINT_WORK" experiments/2026-12-29_1408_codex_panel-500
bash "$r/launch.sh" preflight
```
