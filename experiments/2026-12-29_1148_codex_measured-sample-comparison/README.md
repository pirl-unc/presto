# How much measured data did each model see?

29 December 2026 · Codex (GPT-6) · [Plan](../agents/codex/plans/2026-12-29_measured-sample-comparison.md) · [All 29 observed checkpoints](results/checkpoints.md) · [Metric CSV](results/checkpoints.csv) · [Stream counts](results/exposure.csv) · [Interpolations](results/aligned.csv)

**The two anchors are close at the largest common budget.** K0 at step 1,000 used an estimated 7.871M measured draws. GCP G1 at step 2,000 used 7.923M, a 0.66% difference. The two runs use the same committed network and training loss implementation. They differ in how they select and weight examples, how often they update parameters, and the learning rate. Keep the G1 coverage audit and one common training implementation.

| Validation metric | K0 at 1,000 | G1 at equal exposure, estimated | G1 at 2,000, observed | G1 at 2,972, observed |
|---|---:|---:|---:|---:|
| Measured draws including contrast draws | 7.871M | 7.871M | 7.923M | 11.773M |
| Direct draws excluding contrast batches | 7.567M | ~7.57M | 7.619M | 11.321M |
| Matched six, % of pinned references | 87.1 | 86.9 | 87.0 | 88.1 |
| Same comparison omitting half-life | 83.8 | 86.8 | 86.8 | 86.1 |
| Presentation PPV I / II, 1-to-99 | 48.1% / 36.7% | 51.6% / 40.0% | 51.6% / 40.0% | 51.0% / 37.5% |
| Exact IC50 Spearman I / II | .6561 / .5602 | .6535 / .5590 | .6525 / .5592 | .6655 / .5813 |
| Within-detector half-life I, 74 rows | .3002 | .2550 | .2568 | .2857 |
| CD8 / CD4 macro AUROC | .6003 / .5362 | .6104 / .5661 | .6099 / .5663 | .6030 / .5826 |
| Exact structural registers | 102/102 | — | 102/102 | 102/102 |

The estimate uses linear interpolation between G1 at 1,500 and 2,000, corresponding to step 1,986.9. Excluding contrasts moves that estimate to 1,986.4. There is no K0 validation at G1's final budget, which is 49.6% larger. No score is extrapolated. The six-metric score averages percentages of pinned external scores on PPV I and II, IC50 I and II, half-life I and CD8. CD4 and registers are reported separately. The five-metric column checks sensitivity to one small stratum. It is a post hoc diagnostic.

At roughly 3.9M draws K0 at 500 leads G1 at 1,000 on both PPVs, 49.8% vs 46.8% and 31.7% vs 30.0%. That ordering reverses by the later comparison. K4 at 500 has the strongest Class I IC50 among these early runs (.7508). L0 at 500 achieves 87.6% on six and 80.6% on five, with half-life .3568. It doubles the contrast frequency. The smaller budgets and the older J training horizon are shown separately in the [full table](results/checkpoints.md). Single-seed checkpoint differences do not establish superiority. No common per-example predictions are available for paired uncertainty across all these snapshots.

## Where the exposures differ

| Measured observations | One K0 update | Two G1 updates, full batches |
|---|---:|---:|
| Typed ligand I / II | 1,147 / 860 | ~1,452 / 596 |
| Untyped ligand | 164 | 164 |
| Quantitative affinity I / II | 451 / 532 | 450 / 532 |
| Qualitative binding I / II | 82 / 205 | 82 / 204 |
| Stability and kinetics | 164 | 164 |
| T-cell I / II and paired TCR | 143 / 102 / 128 | 144 / 102 / 128 |
| Processing, MAPP and bulk | 123 / 61 / 123 | 122 / 60 / 122 |
| Yeast, NK and structures | 576 / 192 / 16 | 576 / 192 / 32 |
| RT, IM and observed MS1 calls | 256 / 256 / 256 | 256 / 256 / 256 |
| Run-grouped MS intensities | ~255 | ~255 |
| Additional measured peptide-only MS | 1,475 | 1,474 |
| Additional contrast draws averaged over cadence | 304 | 304 |
| **Total** | **~7,871** | **~7,923** |

G1 is a permutation of 2,157,332 Class I and 885,043 Class II primary indices. The journal confirms 1,452,225 and 595,775 through step 2,000. K0 stratifies its ligand draws, including a Class II curriculum that initially emphasizes monoallelic and short (up to 14 residue) peptides. Its 860,000 Class II draws at 1,000 exceed G1's by 44%. Repeated draws can cover fewer distinct rows. Both request 532,000 Class II quantitative affinity draws, in blocks of four per sampled stratum. Neither count guarantees the same alleles, endpoints, within-assay comparisons or independent measurements. Both expose affinity, stability, MS, processing and receptor losses to the same optimizer with adaptive family weighting. K0 uses 4,096 nominal batch slots at peak learning rate 0.0008 and G1 uses 2,048 at 0.0004. The shared fixed count of 16 structures per optimizer step doubles G1 structural draws at this comparison.

- **G1** adds six proteome backgrounds, two same-protein requests and two freshly mined comparisons per typed parent. The journal verifies all ten. Proteome fallbacks replace unsuccessful same-protein draws. In-batch ranking requires matching parent and MHC bag and can be limited by microbatch boundaries.
- **K0** keeps two same-protein requests in the main batch. Its separate bank assigns 50 slots, generally 42 fresh and 8 replayed after the initial fill. The first sampled step assigns all 50 fresh. Bank candidates can be reused across parents. Bank ranking contrasts each positive with valid bank slots. Both runs use a 0.25 listwise coefficient. Bank binary loss weights include an 8/50 factor before loss normalization. More candidates change the ranking problem without a proportional increase in binary loss weight.
- Both have other generated or cross-assay labels and auxiliary comparisons. The ten and 52 figures count requested typed-parent comparisons only. At the two observed checkpoints those represent 20.48M and 104.364M comparisons. Deduplicated work, distinct peptides and effective loss weights differ.
- In Wave J the small control J0 ramps mined negatives from zero toward two. J1 and J2 use 50 and 64 bank slots on top of the two same-protein requests. At 250 steps the six-metric scores are 65.6%, 62.0%, 64.4%. At 500 they are 73.0%, 79.1%, 75.9%. The ranking changes with training time. Wave J predates the detector routing fix. It is evidence about candidate policies within that wave.

**Next comparison.** Fix the release, update size, class counts per update, sequence of measured rows, auxiliary cadence, optimizer and validation checkpoints. Change only the typed-negative policy. Then hold the negative policy fixed and vary only ligand sampling. Log per-stream train-row indices or aggregate distinct counts and successful draws after each update, including effective bag sizes and loss weights. This separates a selection effect from a difference in exposure. Do not choose a winner on the 74-row panel alone.

## Counting and reproduction

[Launch metadata](reproduce/launch.json) records the source revisions and scope. [GCP G1](../2026-12-28_2035_codex_gcp-g1-ligand-epoch/README.md), [Wave J 500](../2026-12-28_1430_antigravity_v9-wave-j-v16-500step-screen/README.md), [Wave K](../2026-12-29_0115_antigravity_v9-wave-k-v16-tier2-synthesis/README.md) and [Wave L first attempt](../2026-12-29_0145_antigravity_v9-wave-l-v16-unified-register-affinity/README.md) provide launch arguments, hardware and original evidence. The source runs used v16 schema 8, seed 42, joint training on H100s. The three Modal waves requested H100! and GCP recorded 79.18 GiB available. The historical Modal G1/G3 experiment used a different archive and omitted an APC catalog. It is outside the comparison. No additional training, cloud usage or inference. No new per-example files were created. Canonical TEST and blind UNC NUT stayed sealed for model selection.

- Count repeated training-row draws, including observed negatives, censored measurements, crystal rows and physically assayed synthetic-library peptides. Removing both measured MS1 streams subtracts the same 460,000 draws from each later anchor. Generated negatives, projected labels, artificial swaps, reused in-batch anchors, speculative prefetch and abandoned updates contribute zero.
- Count both measured members for nested and cross-allele pairs, including the detached target. Count one measured fold change per APC contrast. The generated control contributes zero. Every fourth step starting at one adds 96 nested pairs, 144 affinity pairs and 128 contrasts in G1. K0 doubles these counts. L0 doubles the cadence. No standalone DIA/DDA pair loss appears in the receipts and the G1 train pool reports zero. The direct total removes the auxiliary contrast draws. J6 and K4 suppress raw NK and request up to 88 measured NK members per auxiliary update. Their totals use that upper limit.
- Scheduled totals use the frozen allocator and successful step counts. G1 also has a complete primary journal. The K runs have sparse telemetry. A train-only reconstruction found 2,168 of 2,184 MS run groups fill 16 slots, with a mean of 15.947 rows. Use the mean for both runs because the telemetry lacks the actual per-step list. The G1 resume point is 500 and its final step uses 71 typed ligands. The G1 and K0 committed files for the model and training losses have identical Git blobs. The run metadata records dirty trees, so source hashes alone cannot certify identical deployed packages.
- Use `sh reproduce/launch.sh` from this directory to reproduce the tables from [aggregate receipts](reproduce/receipts.json). To refresh those receipts with the original local archives available, run `python reproduce/extract.py /path/to/step-02972.tar`. The other inputs are the original Modal results directories. The script reads validation metrics, telemetry and coverage JSONL without loading weights. To recheck the MS histogram, use the frozen G1 package on PYTHONPATH and run `python reproduce/intensity.py /path/to/2026-12-28_hitlist-v16-open-release`. The loader filters to training sample IDs. The intensity calculation checks the logged totals of 3,467,424 measurements and 2,184 eligible groups.
