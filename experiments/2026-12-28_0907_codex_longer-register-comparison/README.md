# Longer G1 and G3 training on Modal

28 December 2026 · Codex (GPT-6) · [Study plan](../agents/codex/plans/2026-12-28_longer-register-comparison.md) · [Pinned configuration](reproduce/launch.json)

**Status — CPU checks complete. No paid training submitted.** The earlier allowance covered v15 profiling. This separate v16 comparison requires its own compute budget. The only new predictions below are a local replay of frozen models.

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

Hitlist v16 structural validation only. Score zero-based start and full span. No pretraining, parameter updates, loss weighting, censored assay scoring, or affinity threshold metrics in this replay. TEST and blind cohorts remain sealed for selection (`test_accessed=false`). The comparison uses the [same inputs and weight hashes](../2026-12-28_0838_codex_g1-g3-register-sensitivity/reproduce/launch.json) as the prior diagnostic. No new Modal application or cost.

## Proposed paired run

Run the 256-wide M model for 3,000 steps per head, batch 1,024, seed 42, learning rate 0.0004, 100 warmup steps, WSD decay and 500-step evaluation intervals. Vary the binding head only. The [manifest](reproduce/launch.json) records 90 shared arguments and pins the source-tree hash. These runs have more optimizer steps but fewer total primary draws than J0. Cross-check snapshots within the new pair, where the schedule and exposure match.

The source recipe uses the Wave J0 v16 multitask sampling and objective weights. Use the dedicated analytical encoder, lab digestion, tensor collation, scheduled proteome, same-protein and hard sampling, internal validation controls, and protected FAMO families. Core alignment has weight 0.10, nested consistency 0.15, allele differences 0.20, enzyme contrast 0.10 and TCR InfoNCE 0.15. Use the existing internal validation suites and only the v16 training split for direct structural supervision. Preserve censoring and assay routing as in the pinned runner. Monitor IC50, PPV, stability and other endpoints alongside structure metrics. Do not use external or TEST outcomes for model selection.

**Boundaries.** One Modal function with a single concurrent container and single-use workers. Request `H100!`, cap CPU at 8 and memory at 96 GiB, with zero application retries. Allow 27,000 seconds of function runtime plus 900 seconds of startup per arm. At [Modal list rates](https://modal.com/pricing), charging all eight as physical cores gives an estimated $84.25 for both at their time limits. This is a resource estimate. The invoice may include builds, storage and other costs. A $100 total budget would leave headroom. A run that averages over nine seconds per step including evaluation and data loading may time out short of 3,000.

Use the existing `presto-checkpoints` volume, a fresh random experiment namespace, and separate output trees per arm. Direct volume commits preserve the current resumable checkpoint and a copy every evaluation. No private workspace files beyond the allowlisted pinned Python sources and worker are required. The local workspace is dirty with unrelated reports and work in progress. Neither the working directory nor local datasets are bundled. Keep the final evaluation and interval analyses pending until real checkpoints exist.

## Reproduction

From the repository root in the shared environment, run these local checks.

```sh
d=experiments/2026-12-28_0907_codex_longer-register-comparison
python "$d/reproduce/prepare.py"
python "$d/reproduce/trajectory.py"
OMP_NUM_THREADS=1 python "$d/reproduce/check_heads.py"
"$d/reproduce/launch.sh"
```

The default launcher is a dry run. The separate `--launch-pair` flag submits paid work and records the app ID, call IDs and output prefix in `results/submission.json`. A second invocation refuses to overwrite an existing receipt. The trajectory extractor needs the local J0 summary file identified in the saved output. The frozen replay needs the two local Wave G checkpoints and validation data.
