# What the Presto experiments taught us

**Archive review · 18 December 2026** · [Canonical experiment log](experiment_log.md) · [Shared lessons](../tasks/lessons.md)

The most useful finding from the archive is how often the answer changed while the predictions stayed fixed. March's apparent winner depended on what it knew at prediction time. September's scores moved when the evaluator changed. December's percentage moved when the reference changed. These are three different reasons to revise a claim.

## What survived the comparisons

**V4 is still the strongest family mean in the December comparison, with important exceptions.** V4.9 B2 alone came within 0.1 percentage point of the V4 ensemble on the reported average. B2 is also a member of that ensemble. The difference is descriptive and provides little evidence for an ensemble advantage. The average hides where V5 was ahead.

| Held-out validation measure | V4 mean | V4.9 B2 alone | V5 mean | Selected reference |
|---|---:|---:|---:|---|
| Class I IC50 Spearman | 0.8115 | 0.7991 | 0.7735 | NetMHCpan 4.2 BA · 0.7584 |
| Class II IC50 Spearman | 0.6238 | 0.6167 | 0.5585 | NetMHCIIpan 4.3 BA · 0.7779 |
| Class I presentation PPV at 1:99 | 0.5437 | 0.5203 | 0.5098 | BigMHC EL · 0.5550 |
| Class II presentation PPV at 1:99 | 0.3917 | 0.3917 | 0.3750 | NetMHCIIpan 4.3 EL · 0.4333 |
| Class I stability, within-detector Spearman | 0.2809 | 0.2995 | 0.2972 | NetMHCstabpan 1.0 · 0.2903 |
| CD8 response macro AUROC | 0.6136 | 0.6124 | 0.6209 | BigMHC IM · 0.6735 |
| **Mean of six ratios** | **93.9%** | **93.8%** | **91.1%** | **100%** |
| CD4 response macro AUROC, excluded from mean | 0.6030 | 0.5963 | 0.6074 | No matched comparator in the archive |

The [December comparison](2026-12-18_0710_codex_presto-recovery-controls/README.md) gives each of the first six tasks equal weight. It divides each unrounded score by the selected reference, multiplies by 100 and averages the one-decimal percentages. V4 averaged eight sets of predictions for binding and presentation, five for stability and response. V5 averaged three. These were validation comparisons. The test split stayed sealed.

- **The largest relative gap for the V4 mean was Class II binding** at 80.2% of the selected reference. V5 led V4 on stability and both response measures. Thus “V4 was better” loses information that matters to anyone using one of those outputs.
- **The Class I lead remains uncertain.** On 169 exact IC50 rows, V4 reached 107.0% of NetMHCpan BA. The [paired difference](2026-12-18_0710_codex_presto-recovery-controls/results/class_i_vs_netmhcpan_ba.csv) was +0.0531 with a 95% interval of [−0.0035, +0.1162]. Using MHCflurry 2.5 BA at 0.7794 instead puts the same predictions at 104.1% and the six-task mean at 93.4%.
- **A proxy can score well on a different question.** BigMHC EL's 0.4100 on stability and NetMHCIIpan EL's 0.6454 on CD4 are presentation scores evaluated against other outcomes. Keep both as diagnostics. The older seven-task percentages used different references, and the externally assisted result used other predictors directly. Neither comparison establishes the performance of a new standalone Presto model.

### How to read the later versions

The [V6 comparison](2026-12-13_0105_antigravity_presto-v6-5version-causal-latent-spectrum/README.md) reported a CD8 score of 0.655 as 100.6% against its then-current 0.6508 reference. The December 18 comparison uses 0.6735. Carrying the old percentage forward would obscure a change in comparator. Check the underlying rows and aggregation before computing a new ratio.

The [V7 report](2026-12-13_2050_antigravity_presto-v7-zero-sidecar-holistic-wave10/README.md) stops at launch and the registry marks it superseded. An absent score gives no evidence of a loss. The [V8.5g study](2026-12-16_1625_antigravity_presto-v85g-causal-noninterference-ablation/README.md) has actual 300-step results. The highest historical seven-task average passed six of ten behavioral checks, while two lower-scoring variants passed seven. A higher average and a more consistent interface are separate claims. The [V8.6 report](2026-12-17_1140_antigravity_presto-v86-unified-v12-colab/README.md) also illustrates why later version numbers alone say little about comparative quality. Its input-resolution problem is discussed below.

## Six lessons worth carrying forward

### 1. Record what information was available when the prediction was made

The [March EXP-21 report](2026-03-15_1226_codex_exp21-seed-epoch-confirmation/README.md) was amended after the assay selector was found in the prediction path. The [repeat without that information](2026-03-16_2142_codex_exp21-honest-no-assay-repeat/README.md) changed the winner. The first result still describes the assay-conditioned question. It cannot settle the question a user asks with only sequence inputs.

The same problem can occur without explicit assay labels. A [November control using source and annotation availability alone](2026-11-30_1956_codex_elution-metadata-control/README.md) reached AUROC 0.5143 on validation and 0.5248 on the internal test, with publications held out. This is a modest signal. It shows that the way rows were assembled carries information and leaves open how much any particular predictor used it.

### 2. Count independent measurements behind each claim

The [October split audit](2026-10-16_0635_codex_component-allocation/README.md) compared two partitions with identical totals of 7,200 training, 900 validation and 900 test roots. Direct Kd observations went from **506 / 0 / 4** to **406 / 71 / 33**. The original validation set could not answer a direct Kd question. The [species audit](2026-10-16_1440_codex_molecular-species-lineage/README.md) likewise corrected eight host-versus-presenter assignments while all 2,614 IC50 targets stayed the same. A data correction can matter to one conclusion and leave another intact.

The [September output inventory](2026-09-09_1106_codex_output-coverage/README.md) explicitly left parts of its coverage audit unfinished. In a later [audit of a frozen October fit](2026-10-20_1458_codex_ic50-collapse-audit/README.md), 7,241 training observations included no T-cell or measured processing labels. Two named elution and MS objectives used identical predictions. A field in an interface, a distinct numeric prediction and a directly measured target each require separate evidence.

### 3. Preserve the meaning of the observation

The [matched-background study](2026-11-15_1500_claude_matched-decoy-auroc/README.md) described sampled alternatives as unobserved. Their experimental status was unknown. In a separate [metadata-only control](2026-11-30_1930_codex_coreceptor-assay-calibration/README.md), 43 of 55 selected discordant validation records were positive. Mean predicted positivity was 72.8% under measured-only estimates and 7.6% with synthetic negative assumptions. These selected records do not estimate population prevalence. They show the cost of confusing an assumption with an observation.

The [December output audit](2026-12-18_1237_codex_hybrid-panel-parity/README.md) found that exchanging surface presentation and MS observation changed all 293,000 saved values. Exchanging recognition and measured response changed all 7,437 values. This establishes a numerical distinction, leaving biological validity and rank changes as separate questions. Of the 7,437 saved responses, 7,359 contributed to macro AUROC and 30 of those used an unknown-assay fallback. Report which rows actually counted. Keep MS identification separate from quantitative intensity and flag any aliases.

### 4. Audit the evaluator before explaining a change

The [September tie correction](2026-09-07_1851_codex_average-precision-correction/README.md) changed **738 of 1,123** comparable average precision values with every prediction held fixed. In contrast, the [October threshold audit](2026-10-16_1405_codex_physical-affinity-metrics/README.md) corrected four training classifications at exactly 500 nM and six undefined correlations while the held-out decision stayed the same. Preserve per-row predictions so both the magnitude and the decision can be checked.

[Issue #205](https://github.com/pirl-unc/presto/issues/205) adds a practical check. Equivalent units should yield identical numbers in every report. At a positive cutoff of ≤500 nM, an exact 500 is positive, >500 is negative and ≥500 is ambiguous. Neither bound is an exact observation. The [reporting regression tests](../tests/test_isolated_metric_units.py) check these distinctions with fixed values. The number of historical rows affected remains unknown.

### 5. Look for conclusions that reverse under aggregation

In the [November paired study](2026-11-08_1800_codex_unified-parity-retrain/README.md), pooled Class II IC50 Spearman rose by 0.00636, below the prespecified 0.05 threshold. Giving each study equal weight produced a change of −0.03648, with a 95% interval of [−0.08256, +0.00961]. The evidence supported retaining the reference. Neither estimate establishes consistent improvement across studies.

The December stability reference is another example. NetMHCstabpan's correlations were 0.5677 for 39 fluorescence observations and −0.0189 for 35 radioactivity observations. Their count-weighted mean of 0.2903 conceals the disagreement. A pooled rank across detectors answers a different question. Likewise, keep the [1:99 and 1:999 presentation panels](2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark/README.md) separate.

### 6. Distinguish a reproducible discrepancy from an explanation

In March, the MPS-minus-CPU Spearman difference was −0.06615 in a [small comparison](2026-03-19_1412_codex_cpu-vs-mps-seeded-manual-dropout-parity/README.md) and +0.09772 in a [larger comparison](2026-03-20_0920_codex_cpu-vs-mps-allclass1-auto-default-confirmation/README.md). The sign did not generalize. In December the [V4.9 B2 and B3 comparison](2026-12-06_1435_antigravity_presto-v49-maxdata-bio-priors-topology/README.md) changed seeds as well as the model variant. Their difference cannot be assigned to a single design choice.

The [V8.6 replay](2026-12-18_0710_codex_presto-recovery-controls/README.md) is the clearest example. The same checkpoint on CPU gave Class I / II presentation PPV of 0.2335 / 0.0667 with resolved inputs. With a lookup fallback it reproduced the historical L4 scores of 0.2732 / 0.0250 and all 18 per-allele scores. That demonstrates a sufficient explanation. The original environment did not preserve the resolved fields or exception, so the actual cause is still unknown.

## What counts as evidence in this archive

The [February capped run](2026-02-16_0817_claude_iedb-2k-baseline/README.md) established an early baseline under a 2,000-row cap per assay family. The [memory probe](2026-02-26_0817_claude_memory-probe/README.md) measured capacity. The [August smoke test](2026-08-26_1200_claude_excision-detectability-e2e/README.md) checked wiring. The [October synthetic comparison](2026-10-21_1700_codex_discrete-distribution-comparison/README.md) established behavior on its constructed task. The [V8.7 note](2026-12-17_2230_antigravity_presto-v87-class2-dense-scan-and-io-fixes/README.md) records readiness to launch. These are useful outcomes with different limits. A [failed background construction](2026-10-26_2030_codex_mhc2-ms-prediction/README.md) and its [replacement with different assumptions](2026-10-26_2036_codex_mhc2-ms-length-background/README.md) deserve separate records too.

This review inventoried all **202 dated directories** through December 18 and checked their READMEs against the canonical log. It examined selected reports and result tables in detail without rerunning the experiments. The folders include repeated runs, audits and plans. Of the 202, 157 contain both standard launch files and 29 READMEs contain a launcher stub marker. Those counts describe documentation coverage. The log contains 200 exact folder names. The two missing literal names are [V4.6](2026-12-03_2200_antigravity_presto-v46-full-hitlist276-joint/README.md) and [V6 v5](2026-12-12_1815_antigravity_presto-v6-v5-smartneg-contrasts-ema/README.md). Related results can appear in grouped reports such as the [V6 retrospective](2026-12-13_0105_antigravity_presto-v6-5version-causal-latent-spectrum/README.md).

**When quoting an old result**, include the endpoint and units, inputs available at inference, evaluated rows and exclusions, split and grouping, metric and reference version, and whether the number came from one checkpoint, an ensemble or an assisted comparison. State what changed, what stayed fixed and whether the uncertainty permits the conclusion.
