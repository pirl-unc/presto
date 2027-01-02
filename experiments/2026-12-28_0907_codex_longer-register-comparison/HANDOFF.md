# Presto training handoff for Wave J

28 December 2026 · Codex · [Training report, especially pages 3, 12 and 13](../../output/pdf/presto-register-comparison.pdf) · [Checkpoint scores](results/trajectory.csv) · [Run configuration](reproduce/launch.json)

**Keep G1 as the control. Fix the input paths before buying more training.** The 32-structure Class II register panel saturates early. Quantitative binding is still well behind external models on the same rows. Two inputs had no opportunity to teach their intended outputs. Only the assay vocabulary issue is known to be in the common loader. Check the actual Wave J bundle separately.

Both 256-wide runs finished 3,000 steps on the original v16 snapshot, seed 42, revision 7a470ee6, batch size 1,024. G1 took 4.22 trainer hours and G3 took 5.24. **The early affinity ordering reversed.** Class II IC50 rank was .500 vs .448 at step 1,000 and .550 vs .570 at step 3,000. Last-three medians were .547 vs .545. Final Class II presentation PPV was 38.3% vs 32.5% at 1:99. The paired intervals for both differences include zero. The clearest G1 advantage was robustness to extra flanks, particularly at the N terminus. [Paired evidence](results/comparison.md)

The [GCP retry](../2026-12-28_2035_codex_gcp-g1-ligand-epoch/README.md) uses branch fixes for the two input failures below. Its standalone preflight resolves all six APC controls and replays all 42 training descriptor groups. Confirm that weights move and compare new validation observations before claiming a predictive gain. The rerun also changes coverage, batch size and hard mining, so it cannot isolate the effect of an individual fix.

## Two checks to run first

1. **Verify assay routing in the actual batch.** The sample join preserves the original v16 strings. The vocabulary check in `data/arrow_pool.py:885–903` discards `fluorescence_or_luminescence`, `radiometric` and `competitive_binding`. None of the 69,718 IC50 source rows has a recognized detector after normalization. The 12,737 purified optical and 49,619 purified radiometric rows select the same radioactivity reference path. Cellular IC50 still has a distinct route. These are counts before eligibility filters and sampling. I confirmed the routes by replaying every distinct IC50 descriptor combination through the archived Arrow materializer.

   At all six G1 checkpoints, final weights and biases of the three fluorescence correction networks were exactly zero. The cellular correction did move. At 3,000 the assay and canonical scores were identical on all 1,339 exact IC50 validation rows. This is a readout failure. It does not establish that Kd and IC50 are experimentally interchangeable. Map unambiguous aliases at ingestion, preserve combined optical detection as its own category unless there is finer evidence, and keep genuinely unknown methods separate. Log raw and normalized descriptors, selected output, task gradient and parameter change after a real update. Include half-life, qualitative binding and Kd proxies in that check. [Source counts and output weights](results/assay-inputs.json)

   **Half-life has the same problem.** All 33,196 source records resolve to the generic half-life output, including 4,157 combined optical and 28,943 radiometric records. Both detector embeddings and both detector biases were exactly zero at every G1 checkpoint. The shared prediction improved anyway. A passing test constructed directly from a normalized observation can miss this entirely.

2. **Verify runtime assets inside the worker.** My `reproduce/prepare.py` selected only Python files, omitting `data/biology_sequences.json`. The offline catalog had 0 entries instead of 57. Zero of six named controls resolved. All six resolved with the pinned JSON restored in an isolated copy. All eight APC probes returned 0.0000 at every G1 validation and at both G3 checks through step 1,000. From 500 to 3,000 the G1 context protein projection, state modulation and state gate weights were bitwise unchanged. Cell-type and source-location embeddings moved (max absolute changes 0.217 and 0.155). RNA input was off by design. These results invalidate conclusions about learned KO, cytokine and named enzyme effects. They leave open how much cell identity and location help. Adding the file at inference cannot recover the missing training.

   Record the catalog hash and resolved counts from the packaged environment before training. Require distinct encoded inputs for the intended contrasts. Check per-loss gradients and post-update parameter changes. The separate runplz launcher may have included the file. Verify it directly before assigning this failure to Wave J. [Catalog control and weight changes](results/learning-audit.json)

## What learned over time

All numbers use validation EMA weights. The median covers steps 2,000, 2,500 and 3,000. Rank metrics are Spearman correlations. The two PPV panels have 173 Class I and 120 Class II positives.

| Readout | 500 | 1,500 | Last 3 median | 3,000 | Interpretation |
|---|---:|---:|---:|---:|---|
| Class II starts / 32 | 31 | 32 | 32 | 32 | Early saturation on this panel |
| Class I IC50 | .526 | .567 | .567 | .560 | Plateaus, peak .591 at 2k |
| Class II IC50 | .464 | .526 | .547 | .550 | Slower late gains |
| Class I presentation PPV 1:99 | .375 | .467 | .486 | .486 | Peak .501 at 2.5k |
| Class II presentation PPV 1:99 | .217 | .300 | .367 | .383 | Still improving |
| Class II MS observation PPV 1:99 | .208 | .267 | .292 | .283 | Lags biological score on this panel |
| Clean Class I half-life, 74 | .270 | .288 | .328 | .328 | Modest and noisy |
| Class II yeast display | .290 | .335 | .370 | .370 | Moderate progress |
| TAP classification AUROC | .815 | .880 | .875 | .888 | Direct labels useful |
| Digestion AUROC | .839 | .912 | .931 | .939 | Strong within this assay |
| Retention time | .909 | .927 | .931 | .931 | Near plateau by 1k |
| Ion mobility with charge | .907 | .978 | .988 | .988 | Strong |
| Ion mobility without charge | .659 | .672 | .666 | .665 | Little change |
| Median within-sample MS intensity | .163 | .239 | .254 | .256 | Some ranking signal |
| MS perturbation differences | −.007 | −.040 | −.012 | .073 | Unstable |
| CD4 macro AUROC | .520 | .562 | .569 | .594 | Improves late |
| CD8 macro AUROC | .628 | .613 | .604 | .592 | Worsens |
| CD8 multimer AUROC | .657 | .568 | .585 | .560 | Largest CD8 loss |
| CD8 activation AUROC | .700 | .748 | .717 | .714 | Stronger, distinct behavior |
| NK NKG2A / NKG2C | .012 / −.054 | −.028 / −.056 | −.012 / −.074 | −.017 / −.077 | No useful rank signal |

### Interpreting inputs and latents

The stage norms in `training/train_v8.py:v8_stage_grad_norms` aggregate selected parameter prefixes. In the frozen runner the readout group counts `output_types.` and `readout.`. It excludes the detector correction modules. The processing group combines context with cleavage. These summaries cannot establish which input trained which latent. The checks below use assay outcomes, actual parameter changes and matched input controls where available.

- **Binding geometry and score quality diverge.** The 463 structural examples were drawn 48,000 times, about 104 passes by count. Register supervision included crystal and nested pairs. This does not measure spontaneous register discovery. The 69/70 Class I spans match a whole-peptide baseline. Neither panel establishes calibrated posterior weights. Compare complete spans and flank robustness before declaring success.
- **Affinity is learning something, with a substantial remaining gap.** Median logged affinity loss fell from 1.87 to 1.04 between the first and last 500 steps. Binding gradient norms were 0.895 and 0.914. G1 still underperformed NetMHCIIpan in all 14 Class II allele groups with at least ten rows. Even within the 1,129 radioactivity rows, G1 scored .548 versus .772. A global monotone calibration cannot repair those rankings. Test supervision and scoring separately after correcting routing. The latent vector may contain information the canonical scalar discards.
- **Presentation and flanks.** Removing source flanks at 3,000 changed Class I PPV from .486 to .483 and Class II from .383 to .350. The latter difference was zero at 2,500. This does not isolate peptide flanking residues inside the ligand. At 1:999, Class I rose from .184 at 2k to .213 at 3k, while Class II went from .208 to .192. The rare-event trend is unresolved.
- **Processing and analytical chemistry.** The simple digestion panel improved, while the indirect same-substrate correlation finished at .013. Some cleavage panels contain positives only. The enzyme probe in `scripts/runplz_presto_v6.py:970–1001` reads generic cleavage instead of the separate lab-digestion output. Lab parameters do receive gradients. Their specificity remains unverified. Good RT and charge-conditioned IM do not imply unbiased detection. Cysteine binders entered the top quartile at 0.387 times the rate of others (97 vs 917 binders). Check composition and independent assays before assigning causality.
- **Quantitation.** The intensity panel covers 20 samples and 496 perturbation pairs, with zero absolute calibration observations. The dedicated DIA/DDA pair pool had zero rows. This run says nothing conclusive about absolute amounts or a paired DIA versus DDA effect. Neither does it imply the absence of DIA intensities from ordinary training.
- **Recognition.** Median logged docking loss fell .326 to .005, T-cell loss .602 to .292 and recognition gradient norm .350 to .083. Yet the single CDR3-change probe shrank .062 to .006, while the unrelated-receptor change grew .026 to .099. These are sensitivities, not specificity estimates. Pooled CD8 AUROC fell to .442 despite macro .592. Check calibration across families as well as multimer ranking within family. NK loss barely moved (1.396 to 1.395) despite 3.10 draws per pool row. Distinguish NK and T-cell losses in the gradient audit. Recognition detaches the direct upstream state in this configuration.
- **Unmeasured outputs.** No separate validated trajectory here establishes Tm, Td50, kon, koff, qualitative calibration or true equilibrium Kd accuracy. A training row count, a nonzero aggregate gradient, and a good score on a related endpoint cannot substitute for those checks.

## External validation and next decision

Archived 14 December external predictions were matched by allele and peptide. Each interval below comes from 4,000 paired draws over peptide clusters after I/L collapse. These describe validation-panel uncertainty with one seed.

| Exact IC50 | G1 at 3k | Comparator | G1 minus comparator, 95% interval |
|---|---:|---:|---:|
| I, 169 rows / 75 clusters | .560 | MHCflurry 2.5 BA .779 | −.219 [−.325, −.119] |
| I | .560 | NetMHCpan 4.2 BA .758 | −.198 [−.285, −.116] |
| II, 1,170 rows / 159 clusters | .550 | NetMHCIIpan 4.3 BA .778 | −.228 [−.267, −.190] |
| I | .560 | G1 at 2k .591 | −.031 [−.075, +.011] |
| II | .550 | G1 at 2k .516 | +.034 [+.010, +.058] |

The external gap is clear on these panels. The late Class I dip is uncertain. The Class II improvement is smaller than the remaining gap. At 1:99 the archived references were .555 for BigMHC EL on Class I and .433 for NetMHCIIpan 4.3 EL on Class II. Those PPVs are descriptive references. No claim of global state of the art follows from the six-metric index.

**Recommended sequence.** Verify package and vocabulary coverage. Establish a corrected G1 control. Compare one change at a time, first on exact within-assay affinity, then on CD8 and NK discrimination. Keep both 1:99 and 1:999, both classes and independent controls visible. Reserve claims about architecture until the two input failures are excluded. Keep TEST and UNC NUT sealed.

**Timing and coverage.** G1 wall time after warmup and outside validation was about 4.63 s/update including the four-step cadence. Check optimizer timestamps over whole intervals. A logged auxiliary step alone overstates typical time and later multiples of 100 skip the auxiliary phase. This run ramped 8→9→10 requested negatives (steps 1,201 and 2,400). Wave J's 50:1 and 64:1 runs have different workloads. Quantitative affinity drew 1.54 and 3.73 times the Class I and II pool sizes. Ligand elution drew only 0.40 and 0.73 times the corresponding pools. Distinct coverage can be lower. The runner also samples some pairs before discarding them on off-cadence steps. Use consumed pairs when estimating supervision.

[Reproduction](README.md) · [Matched predictions](results/learning-audit.npz) · [Source digests, task windows and validation readouts](results/report-data.json) · [Timing](results/timing.json)
