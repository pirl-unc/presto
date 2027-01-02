# Which Class II affinities does Presto learn from?

29 December 2026 · Codex · [Run contract](README.md) · [Report](../../output/pdf/presto-gcp-g1.pdf) · [Coverage receipt](results/class2-coverage.json) · [Source counts](results/class2-archive.json)

The five affinity folds in the [DTU NetMHCIIpan 4.3 training archive](https://services.healthtech.dtu.dk/suppl/immunology/NetMHCIIpan-4.3/NetMHCIIpan_train.tar.gz) contain 129,110 rows, 128,333 distinct peptide and restriction pairs, 16,315 peptide strings and 80 restriction identifiers. The G1 run's Class II quantitative pool contains 107,108 rows from four sources. It covers 91,135 distinct public pairs (71.0%). Those pairs account for 91,856 archive rows. A pair match need not have the same measured value or source. Eligibility does not guarantee that a particular quantitative measurement was sampled. The full-epoch guarantee applies to typed ligand rows only.

## Training and validation are separate decisions

| Disposition of the public affinity pairs | Distinct pairs |
|---|---:|
| Present in the frozen training pool | 91,135 |
| In Hitlist train, removed by Presto's benchmark protections | 35,728 |
| In Hitlist validation only among the two splits examined | 1,193 |
| Unresolved by this train and validation join | 277 |
| Total | 128,333 |

The first two groups account for 126,863 of the 128,333 public pairs, or 98.9%. All 129,110 public line IDs appear in the pre-split binding contributor links, including those on the 277 unresolved pairs. We did not query TEST to explain that remainder.

Only **35** of the 35,728 blocked pairs also occur independently in Hitlist validation. The separate canonical IC50 benchmark includes 1,148 distinct blocked pairs. These are overlapping counts. Training exclusions never create validation examples. A protected identity can originate in another benchmark or assay. Automatically assigning every rejected row to validation would count related examples as independent evidence and could expose protected inputs.

| Mutually exclusive reason, giving exact and distance-one similarities priority | Pairs |
|---|---:|
| Identical peptide to a protected Class II peptide | 10,934 |
| One substitution, also shares an eight-residue substring | 155 |
| One substitution without such a substring | 35 |
| Shares at least nine contiguous residues, after the exclusions above | 20,144 |
| Shares eight contiguous residues only | 4,460 |

The production index checks shared eight-residue substrings before one-substitution matches. Its first-match counts are 10,934 exact, 24,759 sharing eight, and 35 at distance one. The 4,460 are candidates for a future controlled test of a narrower rule. Changing that rule invalidates comparisons that rely on the stricter separation. Retain the original protections in this run. For a future production refit, choose a new independent holdout first, freeze it, and recompute eligibility. Keep the historical scorecard for the old model only.

## Source and chain checks

- The frozen schema 8 quantitative pool contains 59,070 IEDB rows, 47,936 credited directly to the DTU BA supplement, 95 Rappazzo rows and 7 Kim rows. All 107,108 materialized training targets match log10 of the nM value. Source reconciliation means many DTU pairs have primary IEDB attribution.
- For every direct DTU row, the archive fold and line recover the same peptide, restriction, transformed value and clamp direction. The model sees 43,685 point targets, 3,961 lower bounds at 50,000 nM and 290 upper bounds at 1 nM. The archive omits the original operator for interior values.
- An independent streaming join to the IEDB CSV by assay IRI verified the numeric concentration within one part per million, unit, base peptide, MHC class and measurement inequality on 59,070 training rows and 1,170 canonical validation rows. Blank operators were treated as exact. All 910 IEDB training rows with modification suffixes retain modified ProForma in the current release. The frozen sequence input uses the base peptide.
- Both actual groove sequences occur in corresponding two-field HLA protein references for all 103,754 single wild-type human training rows and all 1,170 canonical validation rows. DRB-only names use DRA*01:01. We excluded 323 labeled mutants, 3,028 nonhuman rows and three ambiguous two-restriction rows from that protein check. This tests the encoded assignment, without independently establishing the source authors' experimental typing.
- The release labels 71,164 direct supplementary training records as `kd_ic50`, despite their mixed source. Of these, 47,936 reach this training pool as `kd_via_ic50` with unknown detector. Preserve a separate mixed-assay fallback and source uncertainty in both the export and consumer. Changing only the export to `affinity_mixed` would currently bypass Presto's quantitative endpoint list.
- Separately, DTU EL has 678,845 positives and 6,916,071 labeled zeros. The Hitlist binding scanner reads the BA folds. Hitlist has its own MS sources, and Presto generates its own negatives. An intentionally broad peptide-only search across the pre-split binding and MS bundles and train/validation MS tables leaves 51,747 of 283,091 distinct positive sequences unmatched after I/L collapse. This is a reconciliation queue. A peptide match alone does not establish the same measurement.

Upstream issues are [mixed affinity metadata](https://github.com/pirl-unc/hitlist/issues/1814), [EL source reconciliation](https://github.com/pirl-unc/hitlist/issues/1815), [BA contributor accounting](https://github.com/pirl-unc/hitlist/issues/1816) and [internal training overlap](https://github.com/pirl-unc/hitlist/issues/1817).

## What the old benchmark measures

The 1,170 canonical exact IC50 measurements cover 159 peptides, 1,158 distinct pairs, 14 DR restrictions and one DQ pair from two studies. 1,129 observations used a radioactivity detector. **1,160 rows match a public DTU training pair**, and 1,100 also match the back-transformed nM value to within 0.01%. No canonical peptide occurs in the active Class II quantitative pool. The [local 4.3e control](results/class2-control.json) reproduced the archived 0.7779 Spearman correlation. This comparison has asymmetric exposure. It cannot estimate the generalization gap for new peptides. Overlap alone cannot tell us how much of the observed difference was caused by memorization.

## A more informative comparison

Use the current schema 9 release only as a separate validation source. Its external tag removes the public DTU affinity pairs checked here. The resulting 1,219 rows include 993 exact measurements and 226 censored rows. Among the 993, 43 have the same base peptide and both groove sequences in the actual G1 Class II quantitative training pool. In total, 68 have a familiar peptide regardless of restriction. This leaves 925 exact rows, or 872 if every contiguous nine-residue match to the pool is also excluded. These filters apply to quantitative affinity. Other supervision, including elution, can still overlap.

NetMHCIIpan 4.3e in BA mode and G1 were scored on exactly the same supported inputs. The reference filter excludes 48 restrictions, three lengths outside 9–30 and four modified rows. We report the original 993 for G1 in the placement files and intersections for paired comparisons. The additional symmetric IC50 filter removes any row sharing a contiguous nine-residue substring with *either* affinity collection. This yields 676 measurements, 28 restrictions, 12 studies and 120 I/L-collapsed peptide clusters. It is exploratory. The paired intervals resample peptide clusters 4,000 times, without adjusting for multiple filters, studies or seed uncertainty.

| Panel | n | G1 step 500 | G1 step 1,000 | NetMHCIIpan BA | Step 1,000 gap, paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Canonical IC50 | 1,170 | 0.461 | 0.523 | 0.778 | −0.255 [−0.297, −0.215] |
| Supported exact, mixed measurements | 938 | 0.440 | 0.473 | 0.378 | +0.095 [0.029, 0.161] |
| Exclude G1 peptide matches | 878 | 0.423 | 0.452 | 0.362 | +0.090 [0.021, 0.161] |
| Exclude G1 nine-residue matches | 828 | 0.413 | 0.446 | 0.379 | +0.067 [−0.002, 0.140] |
| Same filter, IC50 only | 807 | 0.415 | 0.449 | 0.386 | +0.062 [−0.007, 0.136] |
| Symmetric nine-residue filter, IC50 only | 676 | 0.345 | 0.407 | 0.327 | +0.079 [0.002, 0.157] |

Within-allele ranking on the 676 rows at step 1,000 is similar (0.335 versus 0.333). The calculation pools centered fractional ranks within groups of at least three observations with variable targets. Examine pooled, within-allele and within-peptide metrics together. A pooled advantage can come from calibration across alleles or studies. There is no basis for claiming broad superiority from one seed and a small number of independent peptide clusters.

The [checkpoint trajectory](results/class2-trajectory.csv) shows 32/32 Class II structural starts at step 500 and 31/32 at both 1,000 and 1,500. On the canonical affinity panel its most probable start, marginalizing across span lengths, changes on 30.9% of rows between checkpoints. No ground-truth placement exists in that panel. At step 1,000 the median posterior mass at the strongest start is 0.507. The least confident quartile has mean absolute error 1.36 log10 nM versus 0.80 in the most confident quartile. Those strata can differ in measured strength, sequence, allele and study. Register errors are possible, but the evidence does not isolate them as the cause.

At step 1,500, the [symmetric comparison](results/novel-01500.json) reached 0.436 versus 0.327, with a paired difference of +0.109 [0.039, 0.175]. Within-allele rank reached 0.371 versus 0.333. At that checkpoint 61.3% of starts still agreed with step 500. This moving posterior warrants checking predictions within related peptide groups. It provides no independent register labels.

## What changed by the end of the epoch?

The [six checkpoints](results/class2-trajectory.csv) tell different stories depending on the question. The old IC50 score continued climbing, while the stricter panel was similar at steps 2,500 and 2,972. All comparisons below use the final checkpoint selected by the end of the permutation.

| Exact IC50 after excluding nine-residue matches to both affinity sets | G1 at 500 | G1 at 1,500 | G1 at 2,972 | NetMHCIIpan 4.3e BA |
|---|---:|---:|---:|---:|
| Spearman | 0.345 | 0.436 | 0.499 | 0.327 |
| Rank within alleles | 0.274 | 0.371 | 0.436 | 0.333 |
| Rank within peptides | 0.413 | 0.504 | 0.529 | 0.453 |
| RMSE in log10 nM | 1.220 | 1.108 | 1.053 | 1.333 |
| Mean signed error in log10 nM | +0.572 | +0.261 | +0.015 | −0.792 |
| AUPRC at 500 nM | 0.399 | 0.491 | 0.548 | 0.420 |
| Precision at 500 nM | 65.0% | 57.5% | 50.7% | 34.0% |
| Recall at 500 nM | 9.4% | 36.2% | 50.7% | 71.0% |

The [paired analysis](results/class2-sensitivity.json) gives a final Spearman difference of +0.063 [0.019, 0.105] versus the midpoint and +0.172 [0.097, 0.241] versus NetMHCIIpan. One study contributed 338/676 rows. Recomputing the pooled correlation after dropping each PMID in turn kept both differences positive (+0.050 to +0.087 and +0.142 to +0.277, respectively). These ranges describe sensitivity to study composition. Only the bracketed peptide-bootstrap intervals quantify sampling uncertainty, conditional on this seed and study mix.

The [final predictions](results/novel-02972.json) recover 70 of 138 binders with 68 false calls. NetMHCIIpan recovers 98 with 190 false calls. A small mean bias still leaves substantial individual errors. Calibrate on independent data before using the scores to select candidates at a fixed concentration threshold.

**Registers.** At steps 500 and 2,972 the model located all 32 structural Class II starts. On the 1,170 canonical IC50 observations, 503 top starts differed between those checkpoints. Holding the step-500 confidence quartiles fixed, the lowest quartile changed starts on 63.5% of observations and the highest on 19.9%. Mean absolute error dropped from 1.59 to 0.70 and from 1.04 to 0.66 log10 nM in these two groups. Those rows have no register labels. Start uncertainty identifies predictions likely to move. The data cannot tell us if individual shifts corrected an error. See page 5 of the [report](../../output/pdf/presto-gcp-g1.pdf).

**Next comparison.** Retain G1 and the full start distribution. Fix the mixed-assay metadata in one controlled comparison, holding training membership, schedule and negatives fixed. Track the 676-row score, rank within alleles, absolute error and presentation together. Measure structural changes independently. The [expanded validation proposal](https://github.com/pirl-unc/presto/issues/289) would retain eligible excluded families on a separate development panel while preserving the canonical benchmarks.

## Reproduction

Use the frozen run's source package with only `data/hitlist_v2_loader.py` from revision `10813860`, which adds the external validation selector. The four audit programs here run on CPU. The schema 8 and schema 9 manifests are pinned separately. Keep the validated training and validation data, installed HLA FASTA, local IEDB CSV and licensed executable outside git. The BA and EL scans use SHA-256 verification. The coverage script projects away unrelated tables, then reuses the original affinity loader, hydration, integrity checks and training embargo. The external script requires the actual schema 9 overlap column. No canonical TEST or blind cohort was opened. No additional training or GPU allocation was used.

Run the following from this directory with the pinned package parent on PYTHONPATH. The first two arguments supplied through the environment are the private staging directory and the original frozen v16 release. The default current release is the schema 9 directory. The raw IEDB source is large and streams once.

```sh
python3 reproduce/class2_coverage.py --frozen "$FROZEN_V16"
python3 reproduce/class2_archive.py
python3 reproduce/compare_external.py "$WORK"/step-*.tar
python3 reproduce/class2_replay.py "$WORK"/step-*.tar
python3 reproduce/class2_external.py 500 1000
python3 reproduce/class2_external.py --cached 1500 2000 2500 2972
python3 reproduce/class2_sensitivity.py
python3 reproduce/gcp_report.py "$WORK/step-02972.tar"
```

Generate the existing external replay for each step before the placement replay. Pass later steps to the external program with `--cached` once the reference scores have been verified. The [reference array](results/class2-reference.npz) and [exposure flags](results/class2-flags.json) follow the filtered validation order, with numeric release observation IDs for alignment. Files named `placement-*.npz` include predictions, posterior summaries and masks. Files named `novel-*.json` contain exact-value regression, threshold metrics, group ranks and paired intervals. Reproduction does not require user or sample identifiers as model features.
