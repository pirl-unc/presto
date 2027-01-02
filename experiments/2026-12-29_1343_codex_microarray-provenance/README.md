# Which experiments produced the Class II microarray calls?

29 December 2026 · Codex (GPT-6) · [Loss campaign and decision gates](../agents/codex/plans/2026-12-29_panel-loss-campaign.md) · [Verified counts](source_counts.json) · [Input versions](reproduce/launch.json)

**Keep the six DR groups. Correct the DP annotation.** I reconciled the original binding bundle with the training samples and row-level allele catalog in two release snapshots. The stale study note is wrong. I found no DP substitution in the exported array measurements. This is a source check, with no new model evaluation.

## Trace from publication to training pool

- [Wendorff et al.](https://www.frontiersin.org/journals/immunology/articles/10.3389/fimmu.2020.01705/full) measured 69,815 13-mers in triplicate, quantified antibody fluorescence with a scanner, and used a median signal. It describes four DRB1 molecules. The paper's analysis of a top fraction does **not** establish the rule for the IEDB binary calls. Reagent concentration is not an affinity cutoff.
- [IEDB reference 1039679](https://www.iedb.org/reference/1039679) as captured in the local Hitlist binding bundle contains six groups. All 418,890 records have unique assay identifiers, are marked author-provided, and have no numeric intensity. Two more alleles appear here. Preserve their evidence scope separately. There is no basis for mapping them to DP or imputing their scanner settings from the paper.
- The [curation override](https://github.com/pirl-unc/hitlist/blob/ed66508/hitlist/data/pmid_overrides.yaml#L6680-L6691) lists DPB1 alleles. [Open #1190](https://github.com/pirl-unc/hitlist/issues/1190) already describes the problem. Preserve the non-MS exclusion. The bundle explicitly identifies the platform in assay comments. Use the source method and row restrictions, never the override list as replacements.
- In the local schema 9 train sample, sample-level mhc_ids is empty. Each row of pmhc_assays.parquet carries exactly one ID, joined to mhc.parquet. All six catalog pairs use DRA*01:01. The original allele field provides DRB1, so record the resolved alpha chain as catalog-derived. The six maps of (peptide, DRB1) to call match exactly between source, G1 schema 8 and current schema 9, with no conflicting duplicates. This checks exported identities and labels. It cannot verify which protein was on the slide.
- Both snapshots contain all 418,890 training rows and 8,167 positives. G1's label-free Class II exclusion list matched zero complete peptides but 97 by a shared 8-mer. These account for 582 calls including five positives. The remaining **418,308 binary calls, 8,162 positives and 69,718 distinct peptides** match the [actual frozen loader](../2026-12-29_1237_codex_register-and-affinity-learning/results/training.json). These are eligible pool counts, not evidence that every row was drawn.
- The [current routing](../../data/hitlist_v2_loader.py#L2030) selects class2_qualitative_binding. The [binary readout](../../models/presto_v8.py#L11267) shares the binding representation but can bypass the canonical affinity scalar. The current sample's preparation, mechanism and detector are all unknown. The underlying observable is on-array pMHC binding signal. Represent its binary call, and eventually its continuous signal, with one platform-specific observation model over shared binding. No dedicated DP, DR, PMID or microarray affinity latent.

| HLA-DRB1 | Evidence | Exported measurements | Positive |
|---|---|---:|---:|
| *01:03 | Paper and deposit | 69,815 | 1,390 |
| *03:01 | Paper and deposit | 69,815 | 1,384 |
| *13:01 | Deposit only | 69,815 | 1,387 |
| *13:02 | Deposit only | 69,815 | 1,242 |
| *15:01 | Paper and deposit | 69,815 | 1,375 |
| *15:02 | Paper and deposit | 69,815 | 1,389 |

## Other evidence

The source screen searched method and comment text from the binding bundle for array terms across 2,062 PMIDs represented among IEDB training samples. It also inspected every training pMHC sample with the generic multiplexed method. This is a narrow platform screen. It cannot rule out misclassification elsewhere or validate unreported allele pairings.

| Source | Training rows before Presto exclusions | Interpretation |
|---|---:|---|
| [PMID 19864486](https://pubmed.ncbi.nlm.nih.gov/19864486/) | 459, 70 positive | 153 peptides × three DR molecules. The direct fluorescence label hides the array format. |
| [PMID 36979478](https://pubmed.ncbi.nlm.nih.gov/36979478/) | 345, 198 positive | A*02:01 custom array in the bundle. One allele cannot support cross-allele comparisons on its own. |
| [MEDi, PMID 35486722](https://pmc.ncbi.nlm.nih.gov/articles/PMC9054008/) | 37,159, 5,703 positive | Nine MHC-II restrictions, mammalian display. Keep its 73 separate competitive fluorescence source rows distinct. |
| [PMID 33705522](https://pmc.ncbi.nlm.nih.gov/articles/PMC8504626/) | 12,154, all positive | Yeast display selection with two DR groups. No observed negative class in this export. Audit overlap with other display sources before use. |

The last two share Wendorff's generic method string. Never map every multiplexed assay, or every direct fluorescence study, to an array. Nor does a zero label imply definitive nonbinding in solution.

### Additional quantitative source

[Østerbye et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7313418/) deposited [two spot files](https://zenodo.org/records/3978922) also listed on [Dryad](https://datadryad.org/dataset/doi:10.5061/dryad.tqjq2bvvv). Count this deposit once. I found no PMID 32482711 in the local source binding table. That does not exclude republication under other identifiers.

Both DRB1*01:01 and *03:01 files have 191,406 spots. Each has 63,798 distinct 13-mers, with 63,794 occurring three times and four occurring six times. The 63,802 designs reported in the paper are consistent with these counts. Preserve spot coordinates and replicate provenance. There are 22 and six negative-one signals, respectively, and three zeros in the *03:01 file. Resolve flag meanings before transformation. Do not automatically replace negative-one with zero.

**Overlap is substantial.** The two files share a sequence set. Of those unique sequences, 9,010 match Wendorff exactly, 9,011 match after treating I and L as identical, and 10,553 share an I/L-collapsed 8-mer. Only DRB1*03:01 is also a shared allele. The matched subset can check agreement between laboratories. Exclude matched families from novel-sequence evaluation. Apply the full protected index and audit other studies before assigning any fresh split.

I could not verify a public download of Wendorff intensities. The [paper's original download page](https://www.ikmb.uni-kiel.de/resources/download-tools/publicly-available-data) returned HTTP 404 and the [current directory](https://www.ikmb.uni-kiel.de/ressources/tools-and-download/) did not list the files. Østerbye intensities belong to a different experiment. Never substitute them for Wendorff intensities.

## Proposed Hitlist work

1. Extend [#1190](https://github.com/pirl-unc/hitlist/issues/1190) and [#1216](https://github.com/pirl-unc/hitlist/issues/1216) with checks in curation, v2 collation and schema validation. Preserve original method, preparation, detection, platform, reported resolution, evidence scope and selection rule (unknown allowed). Disambiguate phases by source record and method, then split heterogeneous samples. Use existing fields for method and detector. If a platform and call derivation cannot round-trip, add versioned fields with explicit unknowns. Preserve raw grade before binary collapse. Enforce exact six-group DR and source-bit parity, the separate MEDi competition sample and no display-to-array leakage. Keep the two deposit-only groups distinguishable.
2. A separate ingestion issue is justified for PMID 32482711. Pin the two files and checksums. Add a source parser and spot-level provenance, a relative array signal endpoint, unit, aggregation rule, detection flags, replicate count and uncertainty where supported. Test dimensions, duplicates, sentinel handling, source deduplication and class-specific split collisions. Provide a unique physical-measurement group ID to link calls to intensities. A derived call and its measured parent contribute only once. No Wendorff signal ingestion without the correct archive.
3. Consumers should receive explicit platform and observation fields. No inference-time study lookup or experiment ID embedding. Add Presto tests for both classes, availability masks, loss routing, unknown protocol fallback, and exact isolation from processing and MS.

## Reproduction

On Presto 6caf316e with unrelated edits and Hitlist checkout ed66508, run `sh reproduce/launch.sh` here. The [source verification script](reproduce/verify_sources.py) is CPU-only. Adjust input paths in [launch.json](reproduce/launch.json) if needed, preserving all hashes. The current manifest locates the original binding bundle. Download the two public files separately from the manifest URLs. The saved G1 open package and its label-free exclusion file are required. The script fails on changed snapshots and writes only aggregate counts. No scoring, GPU, synthetic data, prediction dump, held-out outcomes or training changes. TEST and blind cohorts stayed sealed because this checks ingestion before model selection. The launch file is solely for reproducing source counts.
