# Synthetic throughput and the one-H100 epoch budget

Codex / GPT-6, 2026-12-27. Scope is runtime only. The two pinned revisions and seed are in [launch.json](reproduce/launch.json). Run [launch.sh](reproduce/launch.sh) with `--smoke` for CPU correctness or with `--modal` for a single bounded GPU request. The GPU option sends committed Python files under `models`, `data`, `training` and the package initializer from each pinned revision plus the synthetic profiler to the configured Modal workspace. All other modes stay local. No checkpoints, volumes, pretraining, parameter updates or data access. No validation, TEST or per-example evaluation artifacts apply because every input and label is synthetic. Canonical TEST and blind studies stay sealed.

## Protocol

Compare a fixed G1-style configuration at the original and optimized revisions with register presentation disabled and enabled. Compare the optimized default encoder to J5 with MS held constant. Check full output scores and gradients against identical weights in FP32 before timing. Use BF16 autocast for eager forward and backward, synchronize at both ends of every interval, record raw times and peak allocated memory. Time surface scoring separately under inference mode and the dedicated MS sequence encoder separately. Include model-internal Python collation but exclude input generation, optimizer, contrast passes, bank construction, evaluation, checkpointing and compilation. Row counts denote observations entering the model after expansion. They differ from the runner batch argument.

The launch is capped at one H100 for 480 seconds with retries disabled and an earlier deadline for starting new cells. Skip oversized batches. Compare like-for-like conditions before estimating the implications for epoch time.

The independent local CPU check uses `reproduce/launch.sh --cpu`, FP32 with one thread, 128 synthetic observations and 512 MS sequences. Its purpose is to detect regressions and verify end-to-end numerical parity on a small bounded workload. It does not predict GPU throughput. Rebuild the epoch planning table from the aggregate Wave I counts with `python reproduce/epoch_budget.py`.

## H100 results

**The optimized base model ran 1.45× faster on 5,868 register-aware elution rows and 1.45× faster on 11,736.** The dedicated MS encoder alone ran 10.36× faster on 4,096 rows. That isolated gain is already included in the elution result. Surface scoring improved less. Keep the optimized base as the GPU comparison point and J5 as an independent capacity experiment.

The [Modal run](https://modal.com/apps/iskandr/main/ap-04NlBAI6QhvYm0b3HQXJrA) finished all 38 conditions on one NVIDIA H100 80GB HBM3 with 79.19 GiB visible, PyTorch 2.9.1+cu128 and CUDA 12.8. [Raw samples and configuration](results/summary.json) include two warmups excluded from each median of five synchronized measurements. Elution and MS include backward. Surface uses inference mode. Memory is peak allocated by PyTorch, including the model. Peak reserved over the study was 47.01 GiB. Results measure eager execution with the original observation API. No tensor collator, auxiliary training losses, optimizer updates, real-data transfers, or lab-digestion changes from `5887fb14` ran on the H100.

<!-- H100 timings -->
| Workload | Rows | Registers | Old ms | New ms | Gain | J5 ms | New / J5 GiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| MS encoder | 4,096 | — | 159.1 | 15.4 | 10.36× | — | 1.54 |
| Elution | 1,024 | pooled | 171.9 | 150.5 | 1.14× | 144.4 | 4.50 / 5.86 |
| Elution | 1,024 | per register | 183.1 | 139.8 | 1.31× | 146.8 | 4.50 / 5.86 |
| Elution | 5,868 | pooled | 703.5 | 462.6 | 1.52× | 494.2 | 25.05 / 32.17 |
| Elution | 5,868 | per register | 702.0 | 482.9 | 1.45× | 502.7 | 25.05 / 32.17 |
| Elution | 11,736 | pooled | 1,448.4 | 1,001.6 | 1.45× | 1,013.8 | 27.73 / 41.80 |
| Elution | 11,736 | per register | 1,455.1 | 1,001.3 | 1.45× | 1,074.5 | 27.73 / 41.80 |
| Surface | 1,024 | pooled | 61.0 | 56.2 | 1.08× | 60.8 | 1.59 / 1.69 |
| Surface | 1,024 | per register | 59.5 | 58.0 | 1.03× | 69.1 | 1.59 / 1.69 |
| Surface | 5,868 | pooled | 183.9 | 168.7 | 1.09× | 176.3 | 7.04 / 7.13 |
| Surface | 5,868 | per register | 194.6 | 177.3 | 1.10× | 180.6 | 7.04 / 7.13 |
| Surface | 11,736 | pooled | 351.0 | 348.0 | 1.01× | 402.1 | 10.99 / 11.08 |
| Surface | 11,736 | per register | 350.9 | 345.4 | 1.02× | 355.8 | 10.99 / 11.08 |
<!-- end H100 timings -->

With the same weights and 16 FP32 rows the maximum absolute differences were 5.37e-7 in the checked scores and 9.49e-6 in the 340 gradient tensors, across both register settings. Timed BF16 runs were checked for finite results. They do not establish gradient equivalence in BF16. The synthetic inputs have four possible groove pairs, no context features, no dropout and no receptors. No validation or accuracy claim follows. Only the modules that the toy loss reaches are active. Measure the real mix before changing the microbatch cap.

### Interpreting the one-hour goal

At 5,868 synthetic rows, the revised register-aware mean was 495 ms. Even before mining and optimizer work, that exceeds the 384 ms training budget for an aggregate Class I draw equivalent at a base batch of 1,024, assuming this expansion. At 11,736 rows, the mean was 1,030 ms against 767 ms at 2,048. These are workload comparisons, not predicted epoch lengths. The target needs additional gains in the full pipeline. At the larger size J5 adds about 7% to median register-aware elution time and 14.07 GiB of peak allocated memory. Its predictive benefit remains untested.

The separate step profiler in `5887fb14` uses 25% Class I sampling with replacement. At a base batch of 4,096 that means 1,024 Class I draws, 2,363 steps per draw equivalent and a **1.371 s** training-step budget with six minutes reserved. A single draw equivalent under uniform sampling with replacement is expected to cover only about 63% of unique rows. Count distinct examples, collated chunks actually consumed, and time across complete four-step cadence windows. The trainer in that revision drops the pre-collated batch when it splits the input into multiple chunks. Do not multiply the Apple and H100 speedups. Both optimizations gather dedicated MS embeddings in bulk.

### Launch and cost

Run `reproduce/launch.sh --modal` and regenerate this table with `python reproduce/summarize.py`. The model archives use only the two clean snapshots. The launcher was based on `e7fc0185` with the builder override and source-based function packaging recorded here. After the [initial quota rejection](results/modal_attempt.json), two setup attempts stopped before GPU execution. The first needed image builder 2025.06. The second required importing the profiler from source across Python 3.12 and 3.11. The final app completed and all attempts were verified stopped with zero tasks. The worker measured 136.085 s, with a 148 s app lifetime. The H100 portion for 148 s at [Modal list pricing](https://modal.com/pricing) of $0.001192/s is about $0.18. This is a runtime estimate. The invoice can differ due to actual allocation duration, CPU, memory and image preparation.

## Can one H100 finish in an hour?

**The current recipe misses the target.** The Wave I I0 summary records 5,131.8 seconds for 1,000 steps on a 79.19 GiB H100. In the 40 telemetry samples after step one, median step time was 4.12 s, median batch size was 5,393 expanded observations, the microbatch cap was 6,144 and reported VRAM ranged from 33.87 to 47.20 GiB. This is a historical workload reference. The two synthetic models here have different input mixtures, no compiled kernels, no training loop and no optimizer.

The Wave I evidence is in the I0 `summary.json` and `telemetry.jsonl` under `experiments/2026-12-27_1845_antigravity_v9-wave-i-v15-tier1-screen/results/I0_anchor_G1_v15_1k_bs1024_s42/`, plus the stream receipt in `logs/I0_modal.log` at Wave I commit `e1346ffb`. Only aggregate training counts and timing were used.

### Define the finish line before tuning

At 28% Class I draws and 35% monoallelic within Class I, the current 1,024 base batch draws 100 monoallelic and 187 multiallelic positives. I0 logged exactly 100,000 and 187,000 draws over its 1,000 steps. A Class I draw equivalent means 2,419,076 draws including repeats. A pass over both pools requires at least 953,666 monoallelic and 1,465,410 multiallelic draws. Replaying small strata can still leave rows unseen.

| Base batch | I draws per step | Steps per I draw equivalent | Minimum steps for both I pools | Time per training step for both pools, reserving 6 min |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 287 | 8,429 | 9,537 | 340 ms |
| 2,048 | 573 | 4,222 | 4,745 | 683 ms |
| 4,096 | 1,147 | 2,110 | 2,379 | 1,362 ms |

All budgets include mining and auxiliary work. The six minutes are an illustrative reserve for setup, compilation, evaluation and finalization. Measure these separately. A strict one-hour pass requires **more than 672 new Class I positives/s** end to end, or **747/s** during training with the reserve. At 4.12 s/step I0 produced about 70 draws/s. Doubling the batch twice without improving throughput will still take roughly the same wall time.

For a coverage benchmark, allocate by remaining unseen rows across strata and emit counts of distinct row IDs. Around 39.4% of Class I rows are monoallelic. Drawing 452 monoallelic and 695 multiallelic positives per step with no repeats lets both pools finish in 2,110 steps. That changes the sampling distribution, so keep a matched-recipe control. In 2,110 steps the training-time ceiling with the same reserve is 1.536 s/step.

**Coverage of all streams is a harder goal.** At 2,110 steps the minimum constant quotas include 420 Class II elution, 244 untyped elution, 217 Class II qualitative, 1,319 RT, 626 IM and 998 bulk positives per step, before decoy generation. The last three alone need 2,943 draws/step with separate rounding. The quantitative abundance stream samples runs of varying size. Count actual measured rows and deduplicate across runs. The 3,792,080-row pool needs an average of about 1,797 rows/step. Some streams overlap. Track coverage separately and avoid summing all pool sizes. See [all per-stream lower bounds](results/budget.json).

### C — remove repeated work on the critical path

The PR packs length buckets once, gathers the MS rows with one inverse index and performs the register-invariant projections once per candidate. Surface scoring skips pooled states and diagnostics after obtaining the total score. All model-internal changes retain the existing observation interface. Sequence lists, per-row metadata, context normalization and candidate maps still use Python. The new path is only part of tensor collation.

The separate collator can supply stable unique sequences by bucket, row-to-sequence indices, candidate-to-row indices and offsets, plus missing-value masks. Preserve the first-seen order so repeated peptides, dropout and bag labels stay aligned. Cross-check old and new outputs, loss denominators, masks and gradients on the same batches. Keep dependent sampling after mining. Measure producer time, queue wait, H2D copy, GPU kernels and host gaps independently. Zero prefetch wait only says the next batch was ready.

### B — measure cost per useful observation

The I0 log shows a Dynamo recompile limit on `_forward_tensor_core` with a `prior_bias_t` gradient guard. It does not establish global compiler fallback. One way to isolate the guard is to return the reference score, protocol shift and variance from a stable compiled core, then add the prior and shift in the existing order outside. Keep prior gradients. Count recompiles in a steady-state window and compare peak allocated and reserved memory. The parallel runner work owns that change.

The trainer already shares a biological encoding and one backward for quantitative allele differences, nested pairs, allele swaps and TCR contrasts. APC and coreceptor rows share a forward. The second auxiliary backward also combines enzyme and DIA/DDA losses. With the main batch this is three backward phases when no extra distillation pass runs. Count actual calls with microbatching. At the observed expansion ratio a 4,096 base batch could exceed 21,000 rows, well above the existing cap. Increase batch size only if measured new positives/s rises.

Compare a fixed workload before changing mining frequency. A larger batch every fourth step can preserve draw counts and still change gradients, optimizer moments, peak memory and the difficulty of negatives. Time full cadence windows, report first-step overhead separately and require the same objective, denominators and row counts for a speed claim. Keep the laboratory digestion and MAPP routing changes independent of the speed comparison.

### D — distributed execution

Four GPUs fall outside the one-H100 target. The training path calls custom batch and loss methods, so routing through DDP's forward and reduction hooks needs explicit work. Partition by complete bags and contrast groups, give ranks disjoint sample decks and account for global valid counts per loss. A rank mean of local means biases unequal groups. Synchronize adaptive task weights, gradients from intermittently active modules and optimizer steps. Ensure the final synchronized backward covers gradients accumulated in earlier phases. Check a fixed global batch against the one-device update before measuring scaling, with a single checkpoint writer. Compare aggregate GPU-seconds as well as elapsed time.

### Prespecified follow-up to the first CPU measurements

The first 128-row elution comparisons showed longer times after the changes and high dispersion. Recheck with `reproduce/launch.sh --paired` using one CPU thread. Use 32 observations to limit memory, two warm-up pairs and eight timed pairs per register setting. Reverse the execution order in every second pair and record both process and wall time. Compare the median paired ratios. These are separate workloads. Keep all original measurements.

## Local measurements

The comparison used Apple arm64, PyTorch 2.16.0, one CPU thread, FP32, random initialization, dropout disabled, G1 with resampled grooves, empty context and no receptor outputs. Each model sees the same deterministic 9- and 15-residue random strings and four random groove pairs. One pair in four uses two candidates. Mean binary cross-entropy on the selected elution score is the sole backward loss. The isolated MS test uses the mean squared embedding. Surface scoring runs without gradients. There are no censored labels. Absolute outputs have no experimental meaning.

The staged code comes from clean model snapshots at `a98b730f` and `14d02bf3`. The launch scripts and task notes were new local changes outside those snapshots. The full synthetic model has 13,321,203 parameters at base size and 29,338,611 at J5. The MS backbone has 1,060,096 in either case. The same-state FP32 comparison used 16 rows and covered both register settings. Maximum absolute error was 4.77e-7 over primary and surface scores and 9.54e-7 over 340 active gradient tensors. These comparisons exclude the intentional width change.

### Sequential CPU measurements

Median milliseconds after two warm-ups and five repetitions. The 128-row elution times include forward and backward. Surface timings include only the scoring operation used during mining. [Raw samples and configuration](results/cpu.json) cover 137.1 seconds including setup.

| Measurement | Reference | Revised | Revised with J5 |
| --- | ---: | ---: | ---: |
| MS encoder, 512 rows | 477 | 466 | Same backbone |
| Elution, pooled registers | 1,637 | 2,179 | 3,389 |
| Elution, register-aware | 1,725 | 2,595 | 3,311 |
| Surface, pooled registers | 389 | 363 | 812 |
| Surface, register-aware | 512 | 437 | 699 |

Surface scoring medians improved in this sample. Full elution medians regressed **33% and 50%**. Retain the older condition in any throughput comparison. Individual times vary considerably, and the MS encoder change is small relative to the spread.

### Alternate order by pair

The 32-row [paired comparison](results/paired.json) ran for 49.3 seconds. The median ratio of revised to reference wall time was 0.736 with pooling and 1.010 with register loading. The median paired **process** time ratios were 0.960 and 1.088. Wall time on the shared machine fluctuated substantially. To avoid attributing the 128-row result to load or batch size without a matched check, repeat at 128 rows, alternating order for six timed pairs and two warm-up pairs per register setting with `reproduce/launch.sh --paired128`.

The [128-row matched check](results/paired128.json) ran for 118.7 seconds. Ratios below are the median of revised time divided by reference time within each pair. A ratio above 1 is slower.

| Rows | Registers | Pairs | Wall ratio | Process ratio |
| ---: | --- | ---: | ---: | ---: |
| 32 | pooled | 8 | 0.736 | 0.960 |
| 32 | register-aware | 8 | 1.010 | 1.088 |
| 128 | pooled | 6 | 1.023 | 1.021 |
| 128 | register-aware | 6 | 1.300 | 1.017 |

**Decision.** The 128-row CPU comparison shows no full-pass speedup. Register-aware wall time remains a regression risk. The first sequential result overstates the process-time penalty observed in the paired check. Keep the old reference for profiling. Keep J5 opt-in as a separate capacity experiment. Treat these local timings separately from the H100 study.
