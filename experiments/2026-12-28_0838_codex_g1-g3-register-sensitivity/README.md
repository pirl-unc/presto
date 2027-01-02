# What G1 and G3 actually learned about binding registers

28 December 2026 · Codex (GPT-6) · [Analysis plan](../agents/codex/plans/2026-12-28_g1-g3-register-sensitivity.md) · [Run manifest](reproduce/launch.json) · [Earlier five-model comparison](../2026-12-28_0818_codex_register-decoding-and-precision/README.md)

**Keep G1 fixed sliding with peptide flanks as the default. Preserve the register distribution for downstream use.** G3's monotone alignment deserves a further comparison with both endpoints decoded. On this panel its native Class I score understated what the alignment could represent. A trivial baseline also matches the corrected score. For Class II the strongest evidence in favor of G1 comes from stability under extra sequence context, with only seven distinct reference cores.

## The native structures

A register specifies which part of the peptide occupies the binding groove. “Start” scores only the first position. “Span” requires both ends to agree with Hitlist. Each entry below is a count of correct records.

| Readout | I start /70 | I span /70 | II start /12 | II span /12 | II span excluding 4GBX /11 |
|---|---:|---:|---:|---:|---:|
| Whole peptide | 69 | 69 | 1 | 0 | 0 |
| G1 most probable span | 69 | 69 | 12 | 12 | 11 |
| G3 public decoder | 69 | 50 | 12 | 12 | 11 |
| G3 product of endpoint marginals | 69 | 69 | 12 | 11 | 11 |
| G3 exact joint endpoints | 69 | 69 | 12 | 11 | 11 |
| G3 joint on G1's candidate spans | 69 | 69 | 12 | 11 | 11 |

The predeclared comparison uses the 12 filtered Class II records. The last column is a post-hoc check prompted by review of the single mismatch. [Native results by length and tether flag](results/native.csv) · [Controls and subset checks](results/controls.csv)

### Class I has one real test of an overhang

G3's public formatter reports a width of at most nine. This prevents it from returning any of the 17 annotated ten-residue spans or two eleven-residue spans. Decoding P1 and P9 jointly recovers all 19 without changing weights. G1 and the joint decoder each recover 5/6 eight-residue, 45/45 nine-residue, 17/17 ten-residue and 2/2 eleven-residue spans.

**The whole peptide is the reference span in 69 of 70 records.** Both models miss the same exception, [6P2C](https://www.rcsb.org/structure/6P2C), a nine-residue input with an eight-residue annotated span beginning at index 1. Both include the annotation in their top three. The full-span score tests the ability to represent long widths but provides almost no information about how often either model recognizes a genuine Class I flanking residue. Report overhangs separately from long spans in future comparisons.

### One Class II label needs review

All 32 Class II starts agree with both native decoders. Twenty records overlap legacy structural supervision. Among the other twelve, G3's joint decoder returns width eight for [4GBX](https://www.rcsb.org/structure/4GBX), where Hitlist records start zero and width nine. G1 selects the recorded width. Neither retains the annotated span on any of the 64 five-residue extensions of this example.

The [original structural study](https://pmc.ncbi.nlm.nih.gov/articles/PMC3530167/) describes a linked peptide spanning P2–P11 in a DM–DR1 complex. P1 is absent. The v16 row has `is_tethered=False`, so filtering on that field alone retains the case. Check the field's definition and distinguish a partially occupied groove from an ordinary complete P1–P9 label. The eight-residue prediction alone does not establish that G3 understands partial occupancy. No label was changed.

Excluding 4GBX leaves 11 rows and six unique cores. Both models recover all eleven spans. G3 joint assigns the reference span 96.7% mean probability versus 90.6% for G1 with equal core weights. These are model probabilities on a very small sample. Calibration and generalization remain open.

## What happens when extra sequence competes for the register?

The [earlier probe](../2026-12-28_0818_codex_register-decoding-and-precision/README.md) tried one five-residue draw at each end. Here each of the 12 filtered records receives 32 matched draws at each end at four lengths, giving 3,072 extensions. Retention means that the most probable span stays on the original residues after adjusting coordinates. The extensions have no experimental labels. A real register change could be appropriate.

![G1 and G3 retention by extension length, end and individual core](results/retention.png)

The table averages within each core first, then gives each of the seven cores the same weight. Each extension changes only one end. The top-three columns count the original span anywhere in the three highest-probability spans.

| Added at either end | G1 | G3 joint | G1 − G3, pp | Paired 95% bootstrap, pp | G1 top three | G3 top three |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 90.1% | 85.3% | +4.8 | −5.8 to +19.4 | 100.0% | 88.2% |
| 3 | 82.6% | 78.9% | +3.7 | −0.4 to +9.6 | 99.6% | 86.2% |
| 5 | 80.2% | 70.0% | +10.2 | +2.2 to +19.3 | 87.4% | 85.6% |
| 10 | 70.6% | 49.9% | +20.7 | +4.9 to +41.9 | 83.3% | 79.8% |

**At five added residues, most of the gap comes from the N terminus.** G1 retained 83.0% versus 65.5% there, a 17.6 point difference before rounding. At the C terminus it retained 77.4% versus 74.6%, a 2.8 point difference. Weighting each row equally instead gives 632/768 (82.3%) for G1, 561/768 (73.0%) for G3 joint and 562/768 (73.2%) for G3 public.

**The advantage is in the first choice.** After setting aside 4GBX, the original span appears in the top three 99.9% of the time for both models at five added residues. G1's most probable span and the start with greatest summed posterior mass both retain the original start on 80.2% of the full seven-core panel. The posterior median retains it on 72.7%. A centered nine-residue span retains the original span on 9.5%. Keep the highest-probability span for a single call and expose uncertainty alongside it.

| Five-residue check | Native rows | Cores | G1 | G3 joint | Gap, pp | Paired 95% bootstrap, pp |
|---|---:|---:|---:|---:|---:|---:|
| All filtered | 12 | 7 | 80.2% | 70.0% | +10.2 | +2.2 to +19.3 |
| Excluding 4GBX | 11 | 6 | 93.6% | 81.7% | +11.9 | +3.3 to +21.9 |
| Untethered flag | 7 | 6 | 82.6% | 74.5% | +8.1 | −1.0 to +19.5 |
| Untethered flag, excluding 4GBX | 6 | 5 | 99.1% | 89.4% | +9.7 | −1.3 to +22.8 |

At five residues G1 leads on four cores and ties on three. Leaving out any one core gives a gap between +6.4 and +11.9 points. A paired percentile bootstrap resamples the seven observed cores together across methods 4,000 times, seed 42. It cannot generate losses when no sampled core favors G3. The two-sided exact sign test on the four non-ties gives p = 0.125. The intervals are descriptive, with no correction for the multiple lengths or subset checks. Repeated draws reduce the noise from a single flank choice. They leave the number of independent reference cores unchanged.

[All extension readouts](results/extensions.csv) · [Per-core results](results/core_sensitivity.csv) · [Intervals and sign tests](results/paired_intervals.csv) · [Subset analyses](results/controls.csv)

## What the joint decoder adds

G1 scores candidate spans explicitly. G3 assigns weights to monotone paths through residue roles. Its public output uses the distribution of P1 position and a fixed width. A product of P1 and P9 marginals treats endpoints as independent. The new diagnostic sums the weights of complete paths that share each pair of endpoints, preserving their dependence. It selects the maximum posterior span after summing over internal alignments.

- The offline calculation uses the frozen emissions, transition scores, start and stop terms, with a log-space FP64 recurrence. All 1,177 legal paths of a short fixture were independently enumerated. The normalized matrix and partition agree to 1e−10 on that fixture.
- Over the full evaluation the maximum absolute differences from G3 were 3.95e−6 in log partition, 8.99e−7 for P1 probability and 9.39e−7 for P9. Both native decoders reproduced the [archived native calls](../2026-12-28_0818_codex_register-decoding-and-precision/results/predictions.json).
- The joint and product decoders chose identical spans on all 102 native structures. Across the 3,072 extensions they differed 14 times. Restricting both to the same G1 span set leaves only five disagreements. At five residues they are identical on common support. The exact decoder is useful for inspecting probability mass, with little evidence of improved top-one decisions here.
- Product scores and restricted joint scores are renormalized on the G1 span set. The full joint uses every legal path. Reported negative log probabilities use a 1e−30 floor. The public decoder assigns zero mass to impossible widths. Comparing its span log loss directly with other supports conflates representation and confidence.

## Scope and reproduction

- **Models.** Use [Wave G](../2026-12-25_1415_antigravity_v9-wave-g-binding-interfaces/README.md) G1 and G3 final checkpoints, strict model load followed by EMA when available. V14 training used 1,500 steps, batch 1,024 and seed 42. The linked experiment records the original losses, weights and data. These are distinct frozen checkpoints. Only the readout comparisons within a checkpoint isolate a single change. There was no additional pretraining, fitting, teacher input or model selection on TEST.
- **Data.** Hitlist v16 structural validation only, 70 Class I and 32 Class II rows. Exclude Class II overlaps with the 151 historical training structures by PDB ID (17), I/L-collapsed peptide (20) or I/L-collapsed core (20). The union is 20. This screen cannot rule out other training overlap. The filtered rows cover ten PDB IDs. No Class I row matched the legacy file. TEST and blind cohorts remain sealed during search (`test_accessed=false`).
- **Targets.** Input peptide and grooves use the existing structural loader in peptide-delivery context. The dummy Kd is ignored. Core start and binding span score the register posterior. There are no quantitative affinity targets, censoring, trained losses, decoy negatives, or thresholded binding metrics in this diagnostic. Core clusters use the I/L-collapsed reference sequence. Hitlist's supplied tether flag defines the subgroup.
- **Synthetic context.** Uniform draws from 20 canonical residues, keyed by seed 42, core hash, side and replicate. Additions of 1, 3, 5 and 10 are nested outward from the same terminus. Models and repeated records of a core share each draw. Each of the 3,174 examples per model has a [paired result](results/paired.jsonl.gz) with zero-based starts, widths, reference probabilities, alternative decisions and top-three indicators.
- **Reproduce.** Use revision `49e49c4ba09a58706bf6fc08497d7aae32c6981c` with this directory. The working tree included script and report edits, with no tracked model or training changes. Use the shared Python environment and place G1 and G3 under `/tmp/presto_wave_g_raw/{G1,G3}/last.pt`. The [manifest](reproduce/launch.json) records hashes and data paths. The [launcher](reproduce/launch.sh) sets one OpenMP thread, a noninteractive plotting backend and the repository parent on the import path. Run it from the repository root. Alternatively run `python code/report.py` from this directory to rebuild the tables and plot solely from the saved predictions. [Frozen scoring source](reproduce/source/score.py) · [Report source](reproduce/source/report.py)
- **Compute.** One arm64 CPU thread, FP32 inference, batches of up to 16 grouped by input length. The [first pass](reproduce/first-pass.json) took 14.56 s for G1 and 23.79 s for G3. The launcher replay took 17.91 s and 34.56 s while the test suite ran. Each G3 time includes extra endpoint analysis. Replayed prediction records, five CSV tables and the figure matched byte for byte after decompressing the predictions. No Modal GPU, checkpoint writes or throughput claim.

The next useful comparison needs independent structures with genuine Class I overhangs, multiple candidate Class II registers and explicit partial-occupancy annotations. Keep the current production decoder and training behavior unchanged until those cases can distinguish the alternatives.
