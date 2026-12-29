# Longer G1 and G3 training on Modal

**[Read the Wave J handoff before interpreting the results](HANDOFF.md).** The source archive for both heads omitted the APC sequence catalog. The pinned loader loses detector metadata. Exclude APC perturbation efficacy and method-specific calibration from claims about this comparison. Retain the observations as evidence about the deployed recipe. The controls below document the failure modes without modifying the run.

28 December 2026 · Codex (GPT-6) · [Study plan](../agents/codex/plans/2026-12-28_longer-register-comparison.md) · [Pinned configuration](reproduce/launch.json)

**Submitted on 28 December at 10:16 EST.** [Modal app](https://modal.com/apps/iskandr/main/ap-OgHMYnwV10zaRbDzwIV0IO) · [Call IDs and storage prefix](results/submission.json) · [Local comparison](results/comparison.md) · [Committed checkpoints](results/progress.json)

The approved comparison ran G1 and G3 on one H100 at a time under a $100 total allowance. Both calls were submitted with the same managed worker. G1 acquired an NVIDIA H100 80GB HBM3 (79.19 GiB available) at 10:20 EST. It selected the standalone v16 volume and PyTorch 2.9.1+cu128. The historical J0 and CPU results below are separate from this new experiment.

The [initial registration](results/image-only.json) built an image but submitted no GPU calls. Modal requires a compatible Python version for a serialized function. The [file-based worker](reproduce/longer_register_worker.py) uses the image's interpreter instead. It is the only automatic source mount. Presto is supplied from the 109-file Git archive at the pinned revision. The launcher uses the existing workspace, detached execution, and an experiment-specific directory whose identifier is in the receipt.

A rebuild of the local v16 alias after preflight changed nine file digests. The remote manifest and structural hash were checked against the earlier archive. CPU scoring verifies the content hash, retrieves the originally submitted structural table when needed and projects just the validation split into a temporary directory. The live local release remains unchanged.

## Training and validation report

### Completed comparison, 28 December 2026

Both serial calls finished 3,000 steps on an NVIDIA H100 80GB HBM3. [Report with plots](../../output/pdf/presto-register-comparison.pdf) · [Matched trajectories](results/trajectory.csv) · [Paired structural results](results/comparison.md) · [Exact IC50 replay](results/affinity-03000.json)

| Seed 42, EMA at 3,000 | G1 | G3 |
|---|---:|---:|
| Trainer hours | 4.22 | 5.24 |
| 1:99 presentation PPV, I / II | 48.6% / 38.3% | 47.0% / 32.5% |
| 1:999 presentation PPV, I / II | 21.3% / 19.2% | 19.6% / 18.3% |
| Spearman for exact IC50, I / II | 0.560 / 0.550 | 0.606 / 0.570 |
| Last three median IC50, I / II | 0.567 / 0.547 | 0.606 / 0.545 |
| Class II starts / complete spans | 32 / 32 | 32 / 31 |
| Class II retained spans with five extra residues, out of 2,048 | 1,931 | 1,806 (joint) |

**Keep G1 as the control.** G3 caught up on native starts and led on final IC50. G1 trained faster and retained the span more often when we extended the peptide. The equal-core difference was +8.2 percentage points, with a paired 95% interval of +3.3 to +14.2 across 17 cores. The paired intervals for both classes on IC50 and 1:99 PPV included zero. These describe sampling uncertainty at one seed. The two systems still trail the external IC50 references. The [handoff](HANDOFF.md) explains which inputs failed in the packaged model and what was verified before the [corrected G1 run](../2026-12-28_2035_codex_gcp-g1-ligand-epoch/README.md).

Canonical TEST and blind UNC NUT remain sealed. Validation sampling and dumps are documented below. Both original packages are frozen.

Reproduction uses the original recipe and checkpoints in this experiment's Modal namespace. With `results/runs/G1/step-{00500,01000,01500,02000,02500,03000}.pt`, the corresponding G3 checkpoints, the collector JSON/JSONL outputs and canonical validation inputs present, run from this directory

```sh
OMP_NUM_THREADS=1 python reproduce/learning_audit.py
OMP_NUM_THREADS=1 python reproduce/assay_inputs.py --offline
python reproduce/report.py --refresh
```

The [CPU replay](reproduce/learning_audit.py) verifies the deployed source and IC50 panel digests, uses the training revision's allele key function and matches the 14 December archived prediction caches under `experiments/2026-12-14_1630_antigravity_comprehensive-external-sota-matrix/predictions`. It validates complete coverage and each external correlation, compares canonical Kd with the selected IC50 readout, and bootstraps 4,000 paired draws over I/L-collapsed peptide clusters. [JSON](results/learning-audit.json) includes raw context weight changes and per-allele correlations for groups of at least ten rows. [NPZ](results/learning-audit.npz) contains row indices, measured log10 nM and point predictions. The external arrays contain the corresponding class subset in row order. The controls restore the catalog in a temporary copy only for offline lookup. They leave the original package unchanged.

The [descriptor check](reproduce/assay_inputs.py) with `--offline` runs the original Arrow materializer with placeholder measurements and each archived IC50 and half-life descriptor combination. Add `--refresh-weights` to recheck the saved detector-specific weights offline. Without that flag it regenerates [aggregate counts and weight summaries](results/assay-inputs.json) from the approved Modal release, verifying both input hashes against the original manifest, filtering samples to training and selecting only IDs and endpoint from pMHC facts. Source counts precede training filters. Minibatch draws, gradient updates and unique exposure are different quantities. The [report snapshot](results/report-data.json) stores the G1 stream receipt, timing, probes, audit results and source digests. The analysis used local CPU on a dirty checkout at 6c62cb16 with archived 7a470ee6 model code. No extra training or GPU.

[PDF with training, validation, register and runtime plots](../../output/pdf/presto-register-comparison.pdf) · [Data and source hashes](results/report-data.json) · [Latest trajectory](results/trajectory.csv)

Rebuild the PDF offline with `python reproduce/report.py` from this directory using Python with ReportLab installed. To rebuild the input snapshot from the local collector output, add `--refresh`. Historical Wave G, Wave I and Wave J evidence is read from Git at 792b1611. This is a source snapshot for reporting. The live workers still train the 7a470ee6 revision. The report retains separate panels and denominators for the historical data. The 2026-12-28 Wave J partial archive ends before the later arms have a comparable validation at 500. It cannot rank those arms on held-out performance.

The training plots show trailing medians of five logged updates. The structural monitor reports exact Class I span and exact Class II start. CPU readout also checks Class II width. IC50 uses exact-value Spearman correlation and detector-specific strata. The cysteine hit-rate ratio is the fraction of 97 cysteine-containing binders scoring at or above the pooled 75th percentile divided by the corresponding fraction of 917 other binders. A deficit can reflect composition as well as measurement bias. The aggregate runner does not emit a global validation objective, individual affinity predictions or complete threshold confusion matrices. Do not reconstruct them from correlations or AUROC.

The [CPU affinity replay](reproduce/affinity_audit.py) fills the threshold gap directly from saved EMA weights. The local `artifacts/2026-12-10_canonical-val-parquet/parquet/affinity-validation.parquet` matched the training input byte-for-byte. Use `OMP_NUM_THREADS=1 python reproduce/affinity_audit.py 3000` from this directory after collecting matching weights. A single available arm yields a preliminary readout. Each arm must reproduce the recorded GPU Spearman within 0.002 on 169 Class I and 1,170 Class II exact IC50 observations. Keep the measured and predicted concentrations in log10(nM) and classify both using the same 500 nM cutoff. [CPU results](results/affinity-03000.json) and [individual predictions](results/affinity-03000.npz) store cluster labels and source row offsets without sequences. Only paired models produce the resampled intervals. These reflect validation panel sampling and cannot measure training variance.

## How to interpret the run

G1 reached step 100 at 10:40:17 EST. Its [first 100 steps](results/first100.json) include a 207.47 s compilation and training step. The coverage receipt counted 6,292 rows across 24 endpoints, including 64 APC contrasts. The optimizer logged 6,228 main rows on step 1. The sampled training loss went from 10.7841 to 3.0664. Peak allocation across the five telemetry samples was 34.45 GiB. The less frequent console logs include only steps 1, 25 and 100, with a maximum of 34.2 GiB. All four post-startup telemetry samples reported 0.1 ms of prefetch wait.

The interval from step 25 to 100 took 349 seconds for 75 updates, or **4.653 seconds per update**, including the auxiliary cadence. Step 100 alone took 7.93 seconds. Starting from the observed allocation time of 10:20:28 EST leaves approximately 8.9 seconds per remaining update for G1 under its limit, including future validations and hard mining. This is a feasibility check. Only validation on matched checkpoints informs architecture selection.

The v16 loader reported schema 8, no supplemental corpus, 463 training structures and 323,668 nested pairs from 78 alleles. It excluded 1,824,045 DDA empirical missing values from presence supervision, kept 170 measurements censored at a reported quantification limit, and removed 3,610,221 duplicate MS presence rows. Both arms use the same training pool and holdouts. TEST and blind cohorts stay sealed during architecture selection.

| Ligand pool | Eligible rows | Planned draws per step | Draws over 3,000 steps | Fraction by count |
|---|---:|---:|---:|---:|
| Class I | 2,157,332 | 287 | 861,000 | 39.9% |
| Class II | 885,043 | 215 | 645,000 | 72.9% |

These counts describe the sampler allocation. Repetition and stratification can reduce distinct coverage. At this batch mix, even without repeats, Class I alone requires at least 7,517 updates for a full pass. The hour target would require at most 0.479 seconds per update before reserving any time for setup or validation. Holding the early measured rate constant gives 9.72 hours for that draw count. This is an extrapolation from the initial phase with eight scheduled decoys. This experiment measures longer training and cannot certify a full epoch.

### Timing and the Wave J comparison

The same source revision includes the Wave J improvements. The 50:1 shared-bank path is disabled. The [other agent's diagnostic](../2026-12-28_0520_antigravity_v9-wave-j-v16-tier1-screen/h100_diag_v16_v5.json) measured 5.52 s on J0 fast and 6.28 s on J1 at batch 2,048. Its J0 fast condition uses two hard negatives from the start. These are different workloads from the current 1,024-row experiments.

The [archived sampler](reproduce/schedule.py) gives the following [requested counts](results/curriculum.json) per eligible positive. A failed same-protein draw falls back to the proteome. Once active, hard selection runs every fourth update using the 128-candidate bank and top-24 prefilter, with cache reuse between mining steps. Availability and filtering can reduce realized counts. Loss weights change over training.

| Steps | Proteome | Same protein | Hard | Total requested |
|---|---:|---:|---:|---:|
| 1–1,200 | 6 | 2 | 0 | 8 |
| 1,201–2,399 | 6 | 2 | 1 | 9 |
| 2,400–3,000 | 6 | 2 | 2 | 10 |

The [diagnostic](../../scripts/modal_diag_wave_j_h100.py) already enables allele swap, APC, TCR, coreceptor and enzyme losses on scheduled steps. It omits some paired terms including nested consistency and quantitative allele differences. In the [full runner](../../scripts/runplz_presto_v6.py) the four-step cadence scales active weights by four. The sampled auxiliary pair counts are not quadrupled. The [training step](../../training/train_v8.py) already shares an encoder pass and backward across several of those losses.

As a check, the [earlier J0 telemetry](results/prior_j0_cadence.json) after step 25 gives median 9.87 s on 19 sampled auxiliary steps and 7.38 s on 60 ordinary steps. Both had median 0 ms prefetch wait. Mining coincides with auxiliary steps when active. This comparison cannot isolate the contribution of any one loss or establish the potential saving from fusion. Use `cadence(path)` from [the collector](reproduce/follow.py) on the indicated telemetry to reproduce those medians. For the new runs, [wall clock intervals](results/timing.json) start after step 25 and exclude intervals spanning an evaluation. The runner prints updates 1 and 25, then every 100th update. Those later single-step samples systematically skip the phase where `(step - 1) % 4 == 0`.

## What longer training might resolve

In the [existing Wave J control](../2026-12-28_0520_antigravity_v9-wave-j-v16-tier1-screen/README.md), native Class II starts saturated early. Affinity and presentation metrics moved differently later. Track both at matched checkpoints before recommending a deployment change.

| Prior J0 step | I span /70 | II start /32 | IC50 I ρ | IC50 II ρ | Presentation PPV I 1:99 | Presentation PPV II 1:99 |
|---|---:|---:|---:|---:|---:|---:|
| 500 | 70 | 31 | 0.5534 | 0.4748 | 41.90% | 23.33% |
| 1,000 | 70 | 32 | 0.6174 | 0.5259 | 47.73% | 35.00% |
| 1,500 | 70 | 32 | 0.6073 | 0.5719 | 49.87% | 36.67% |
| 2,000 | 69 | 32 | 0.6410 | 0.5821 | 48.09% | 32.50% |
| Last three median | 70 | 32 | 0.6174 | 0.5719 | 48.09% | 35.00% |

J0 used G1, v16, seed 42 and batch 2,048 on an H100 80GB HBM3 with 79.19 GiB observed. Elapsed training time was 18,024 seconds. Its last three mean-six scoreboard median was 85.3% of the Wave J references. [Extracted trajectory with source digest](results/J0_ctrl_10x_G1_v16_2k_bs2048_s42_trajectory.json) includes radio and fluorescence strata. The baseline comparisons below are from different frozen checkpoints. J0 serves as design context only.

## Local compatibility check

At revision `7a470ee60ab0d685b10a426d303391ebba7acc71`, the new G3 public formatter multiplies P1 and P9 marginals and normalizes over legal widths. This approximation can be checked against the [earlier exact joint analysis](../2026-12-28_0838_codex_g1-g3-register-sensitivity/README.md). Replaying the same 102 structures with the pinned new code reproduced all 102 prior G1 decisions and all 102 prior G3 marginal-product decisions. Both loaded the original [Wave G](../2026-12-25_1415_antigravity_v9-wave-g-binding-interfaces/README.md) V14 final checkpoints, 1,500 training steps, seed 42, batch 1,024, EMA when available.

| Frozen head | I exact span | II exact start | II exact span | CPU scoring |
|---|---:|---:|---:|---:|
| G1 | 69/70 | 32/32 | 32/32 | 1.45 s |
| G3 product | 69/70 | 32/32 | 31/32 | 1.13 s |

One CPU thread, FP32 inference. G3 timing includes a separate FP64 joint calculation. Neither timing is a throughput benchmark. Twenty Class II records overlap the historical structural supervision. Report agreement here solely to detect regressions. The [4GBX partial-occupancy caveat](https://pmc.ncbi.nlm.nih.gov/articles/PMC3530167/) and the whole-peptide Class I baseline still apply. The [paired replay](results/cpu_replay.json) includes row IDs and predictions. The [prior per-allele and length results](results/prior_strata.json) cover the original non-overlap screen and the five-residue synthetic extensions from the earlier experiment. No new synthetic data were generated for this check.

Hitlist v16 structural validation only. Score zero-based start and full span. No pretraining, parameter updates, loss weighting, censored assay scoring, or affinity threshold metrics in this replay. TEST and blind cohorts remain sealed for selection (`test_accessed=false`). The comparison uses the [same inputs and weight hashes](../2026-12-28_0838_codex_g1-g3-register-sensitivity/reproduce/launch.json) as the prior diagnostic. The local replay incurred no Modal charge.

## Paired run contract

Run the 256-wide M model for 3,000 steps per head, batch 1,024, seed 42, learning rate 0.0004, 100 warmup steps, WSD decay and 500-step evaluation intervals. Vary the binding head only. The [manifest](reproduce/launch.json) records 90 shared arguments and pins the source-tree hash. These runs have more optimizer steps but fewer total primary draws than J0. Cross-check snapshots within the new pair, where the schedule and exposure match.

The source recipe uses the Wave J0 v16 multitask sampling and objective weights. Use the dedicated analytical encoder, lab digestion, tensor collation, scheduled proteome, same-protein and hard sampling, internal validation controls, and protected FAMO families. Core alignment has weight 0.10, nested consistency 0.15, allele differences 0.20, enzyme contrast 0.10 and TCR InfoNCE 0.15. Use the existing internal validation suites and only the v16 training split for direct structural supervision. Preserve censoring and assay routing as in the pinned runner. Monitor IC50, PPV, stability and other endpoints alongside structure metrics. Do not use external or TEST outcomes for model selection.

**Boundaries.** One Modal function with a single concurrent container and single-use workers. Request `H100!`, cap CPU at 8 and memory at 96 GiB, with zero application retries. Allow 27,000 seconds of function runtime plus 900 seconds of startup per arm. At [Modal list rates](https://modal.com/pricing), charging all eight as physical cores gives an estimated $84.25 for both at their time limits. This is a resource estimate. The invoice may include builds, storage and other costs. The $100 ceiling includes the image build and any recovery. A run that averages over nine seconds per step including evaluation and data loading may time out short of 3,000.

Use the existing `presto-checkpoints` volume, a fresh random experiment namespace, and separate output trees per arm. Direct volume commits preserve the current resumable checkpoint and a copy every evaluation. No private workspace files beyond the allowlisted pinned Python sources and worker are required. The local workspace is dirty with unrelated reports and work in progress. Neither the working directory nor local datasets are bundled. Keep the final evaluation and interval analyses pending until real checkpoints exist.

## Reproduction

From the repository root in the shared environment, run these local checks.

```sh
d=experiments/2026-12-28_0907_codex_longer-register-comparison
python "$d/reproduce/trajectory.py"
python "$d/reproduce/schedule.py"
OMP_NUM_THREADS=1 python "$d/reproduce/check_heads.py"
"$d/reproduce/launch.sh"
```

The default launcher is a dry run. The separate `--launch-pair` flag submits paid work and records the app ID, call IDs and output prefix in `results/submission.json`. A second invocation refuses to overwrite an existing receipt. The trajectory extractor needs the local J0 summary file identified in the saved output. The frozen replay needs the two local Wave G checkpoints and validation data.

## Collection

The dry run verifies the immutable arguments and Git archive. Do not resubmit either call to check status. Run the following commands from the repository root in the shared environment.

```sh
python "$d/reproduce/follow.py" --once
```

The local collector reads only the submitted calls. With no arguments it checks every five minutes for up to 20 hours, stops once both calls are terminal and generates the comparison. The timer depends on the local Mac session and connectivity. The detached workers commit to Modal independently. Before the first successful evaluation the worker receipt can still say `loading` while optimizer logs show updates. Raw trajectories and downloaded weights stay under the ignored `results/runs/{G1,G3}/` tree. Only the matching checkpoints at 1,500, 3,000 or the last common step of a partial run trigger automatic paired analysis.

At a common saved step, these commands can reproduce the CPU analysis separately. Replace the step value with the last common step for a partial run.

```sh
step=3000
python "$d/reproduce/collect.py" --checkpoint "$step"
OMP_NUM_THREADS=1 MPLBACKEND=Agg python "$d/reproduce/paired.py" "$step"
```

The paired endpoint diagnostic checks run identity and step before scoring all 102 native structures and 2,048 matched five-residue extensions. Both models start fresh with v16 structural supervision. Preserve all 32 Class II validation rows and also show the subset without 4GBX. The earlier historical-overlap exclusion applies only to the older models. On the frozen Wave G control, applying the same historical filter reproduced the original five-residue retention counts exactly (632/768 G1, 561/768 G3 joint).
