# What G1 learns after it can locate the core

29 December 2026 · Codex (GPT-6) · [Plan](../agents/codex/plans/2026-12-29_register-and-affinity-learning.md) · [Next runs](design.md) · [Data and reproduction](reproduce/launch.json)

**The strongest late improvement is in predicting how changing the peptide changes the relative preference of two alleles.** On the main HLA-DR validation panel G1 already ranks mean peptide strengths well at step 500. Agreement on allele-specific changes improves from 0.287 to 0.595. Importantly, even when all four predicted starts stay fixed across the six evaluations, that second score rises from 0.267 to 0.612.

![G1 specificity and affinity diagnostics across six checkpoints](results/learning.png)

## What was measured

The dominant study in the historical Class II IC50 validation panel contains 1,129 exact measurements, 124 peptides and 14 HLA-DR alleles (PMID 15749848). There are 1,117 distinct peptide–allele cells after taking medians of replicate log10 nM measurements and corresponding predictions. For two peptides p and q measured against both alleles A and B, compute

    D(y) = [y(p,A) − y(p,B)] − [y(q,A) − y(q,B)]

Any additive term depending on peptide alone or allele alone cancels, as does a shared assay shift. Sequence interactions, differing assay slopes, censoring artifacts and noise can remain. This is a diagnostic of nonadditive **IC50** effects. It does not measure a physical contact energy.

We correlate measured and predicted D across all fully observed combinations, giving both signs equal weight to remove any ordering convention. This is the cosine between the two contrast vectors, equivalent to Pearson correlation with both orientations included. Each measured cell can participate many times. The 164,298 combinations come from 120 participating peptides and 91 allele pairs. We used 4,000 paired peptide bootstrap draws with seed 42, weighting each contrast by the product of its two peptide multiplicities. Intervals are conditional on this study, allele panel and training seed. Similar peptides can still be correlated. A family-blocked study would be stronger.

| G1 checkpoint | Mean peptide ρ | Mean within-allele ρ | Interaction r | 95% interval |
|---|---:|---:|---:|---:|
| 500 | .758 | .409 | .287 | .219–.353 |
| 1,000 | .748 | .470 | .422 | .365–.480 |
| 1,500 | .741 | .498 | .513 | .461–.563 |
| 2,000 | .761 | .531 | .535 | .478–.590 |
| 2,500 | .768 | .536 | .558 | .499–.615 |
| 2,972 | .758 | .555 | .595 | .540–.646 |
| NetMHCIIpan 4.3 BA, historical | .915 | .734 | .790 | .756–.820 |

Peptide means average each peptide over its observed alleles. Different peptides have different observed alleles. This statistic can include effects of missing cells. Within-allele ρ averages Spearman coefficients for alleles with at least ten distinct measured peptides. The paired change in interaction r from 500 to 2,972 is +.308 (95% interval +.246 to +.370). The final difference from the historical reference is −.195 (−.234 to −.160). The [previous overlap audit](../2026-12-28_2035_codex_gcp-g1-ligand-epoch/class2.md) shows why that reference cannot establish generalization to novel peptides. On the separate 676-row mutually filtered IC50 set, G1 actually leads on pooled Spearman (.499 vs .327). This smaller set addresses a different question and has no register annotations.

The largest Class I study has only 590 eligible comparisons across 39 participating peptides. Interaction r moves from .457 [.234, .628] to .595 [.417, .748]. The other two studies have 0 and 15 comparisons. We excluded them from this diagnostic at a descriptive cutoff of 20 combinations. Differences in panel design and support make a cross-class learning speed claim premature.

## What register stability tells us

Of the 1,170 Class II IC50 rows, 503 have different marginal start predictions at step 500 and the final checkpoint. Some of the remaining 667 move and then move back. Only 474 are unchanged at all six snapshots. On that group, IC50 Spearman improves from .443 to .611 and mean absolute error drops from 1.30 to 0.67 log10 nM. The subset of 6,481 complete contrasts with four unchanged starts includes 93 peptides. Its increase in interaction r is descriptive because we selected on model behavior. The posterior, core extent, confidence and context can all change when the most probable start stays fixed. There are no structural labels for these affinity rows. The 32 structural Class II validation starts are a different sample.

[Panels and references](results/panels.csv) · [Support and paired intervals](results/support.json) · [Start agreement](results/starts.csv) · [Strata by stability](results/strata.csv)

## What training supervision is actually available

The [frozen v16 training audit](results/training.json) confirms 107,108 Class II quantitative rows and 457,821 qualitative rows. All exported qualitative values are binary. Only 28,396 are positive. Of the 457,821, 446,896 carry unknown preparation, mechanism and detector. Among single-restriction calls, 455,074 have HLA-DRA, 1,012 HLA-DQA1 and 549 HLA-DPA1. Counts reflect pool membership before stratified sampling.

One [peptide microarray study](https://www.frontiersin.org/journals/immunology/articles/10.3389/fimmu.2020.01705/full) accounts for 418,308 calls, including 8,162 positives. The paper describes quantitative array fluorescence and a separate comparison of top signals. A positive call in this export has no established mapping to an nM threshold. The training pool contains a complete 69,718-peptide by six-allele matrix from that study. Exactly 5,623 peptides have both positive and negative calls across alleles. Every one of the 15 allele pairs has examples in both directions. The 20,007,771 possible pairings of opposite preferences reuse the same measured labels. Do not enumerate them or treat them as independent observations.

For quantitative training, 23,395 Class II and 12,825 Class I distinct cells within their respective panels participate in a complete two-by-two comparison. This is a feasibility count only. We grouped exact-as-exported IC50 rows by study, dataset, unit, preparation, mechanism, detector and available conditions, requiring single restrictions. There were 88 and 36 qualifying groups. Temperature, pH and incubation were absent on the quantitative tables. Before training, screen for incomparable subprotocols, conflicting replicates and repeated assay limits. Exclude ambiguous source pools, inferred thresholds, mixed KD/IC50 and unresolved modifications from the first clean arm.

## Provenance and verification

This is a CPU analysis of the [GCP G1 run and archived predictions](../2026-12-28_2035_codex_gcp-g1-ligand-epoch/README.md), [pinned external outputs](../2026-12-28_0907_codex_longer-register-comparison/results/learning-audit.npz) and training-only loader. No model fitting or new inference. No additional GPU hours. Original GCP training used one NVIDIA H100 80GB HBM3, 79.18 GiB available, seed 42, G1 with a dedicated MS encoder, joint training, 2,972 updates and ten negative comparisons per typed ligand. The original launch preserves the full training and loss contract. This diagnostic uses only exact purified competitive IC50 validation measurements, log10 nM assay predictions, and corresponding Class II start marginals. The training audit uses train-only inputs and the original Presto embargo. Canonical TEST and the blind cohort stayed sealed.

From this directory run `sh reproduce/launch.sh` in the shared environment. It uses [coded study and peptide groups](reproduce/study.npz) plus the existing per-row validation dumps, verifies all row IDs and targets, and reproduces the stored CPU replay correlations to 1e-9. CPU and trainer correlations differ by at most .00041. Pass the original validation-only affinity parquet as the first argument to recreate the coded groups. To refresh the training counts, run `python reproduce/labels.py /path/to/2026-12-28_hitlist-v16-open-release` with the frozen GCP package on PYTHONPATH. The script checks the manifest, restricts measurement reads to train IDs and projects away unrelated modalities. The latest rebuilt release may have different counts. The five offline tests check missingness, repeated measurements, sign symmetry, resampling, binary likelihood and training counts.
