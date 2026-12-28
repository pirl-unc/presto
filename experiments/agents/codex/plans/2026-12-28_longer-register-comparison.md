# Longer training on Modal for G1 and G3

28 December 2026 · Codex (GPT-6)

## Purpose and controls

The [frozen Wave G comparison](../../2026-12-28_0838_codex_g1-g3-register-sensitivity/README.md) found that G3 joint lagged G1 by 17.6 points on five-residue N extensions and by 2.8 points on C extensions. Native accuracy was close to saturated. Most native Class I examples can be solved by returning the whole sequence. The earlier 1,500-step G3 checkpoint and G1 were trained on older data with historical overlap. Ask whether longer training narrows the Class II robustness gap and whether the native results persist under a clean v16 structural split. Track Class I width and overhang failures separately. No architecture promotion on a single seed.

Use CPU forensics from archived per-row calls and the existing J0 trajectory before launch. Freeze the training code at 8c5de1e3. Use the same 256-wide M preset, biological and analytical encoder settings, seed 42, optimizer, sampling and evaluation schedule across arms. The sole experimental factor is the binding head. Use fresh initialization. Keep G3 public start metrics separate from exact joint endpoint analysis. Compare at matched steps and report wall-clock cost. Intermediate checkpoints on a longer schedule measure the same run's learning curve. They are not independent shorter runs with matched learning-rate decay.

## Input and output boundaries

Use the same workspace and its existing v16 release only. Use internal training and validation, never TEST or blind cohorts. Exclude older structural supplements and do not warm start from historical models. Do not transfer datasets from the workstation. Package only tracked training dependencies from the pinned revision plus the reviewed experiment functions. Isolate the output namespace from all live experiments. Do not submit through a runner that bundles the dirty working tree. Save receipts and training status. Preserve checkpoints, per-example validation predictions and a manifest for off-device analysis.

## Resource control and evaluation

A separate authorization is pending because the prior cap covered v15 throughput profiling. The proposed full comparison is 3,000 updates per arm on the same v16 multitask recipe. A binding-only run, if selected, must be labeled as such. Record the user's choice, validated budget and stop conditions before any paid launch. Enforce at most one H100 at a time, bounded runtime including setup, no speculative retries and isolated checkpoint paths. Exit on wrong device, incompatible data or non-finite training. Use the standard trainer and preserve its precision policy. No training jobs if there is no applicable allowance.

For the full recipe report the v16 structure set (70 Class I, 32 Class II) and a secondary 4GBX-excluded summary, binding and presentation metrics from the same validation schedule, plus at least one reference-preserving extension analysis from matched checkpoints. Record median of the last three evaluations and paired uncertainty by reference core. Distinguish diagnostic synthetic retention from held-out structural accuracy. Full length and centered nine-mer serve as controls. No claim of generalization to blind cohorts. Record any censoring, dropped tasks or incomplete horizons.

## Revision update before preflight

Commit 7a470ee60ab0d685b10a426d303391ebba7acc71 landed in the shared branch during review. Pin this revision instead of 8c5de1e3 for both arms. It supports reporting variable widths from G3, along with the same training execution policy in both arms. Its G3 decoder normalizes a product of marginals on a constrained set. Measure that separately from an exact path-sum calculation on saved checkpoints. Exclude any later edits. The anchor recipe for the proposed full comparison is Wave J0 with the Wave I batch size (1,024), learning rate (0.0004) and 100-step warmup to fit the longer paired run. Samples and learning rate differ from J0, so compare only the new matched runs to each other for architecture conclusions. Retain J0's sampling, training losses, BF16, 500-step evaluations and other controls.

### CPU check of 7a470ee6

Before any upload, check whether both frozen Wave G checkpoints still load and whether G3's new public product-of-marginals readout reproduces the aggregate full-span counts from the offline decoder. Use the same 102 internal validation examples, report per-example predictions, and compare the two equations on the same weights. Include only original structures to verify execution and the known width limitation. Do not train on these rows or generalize the result to the proposed longer runs.

## Approved launch

28 December 2026, 10:15 EST. The user approved the proposed 3,000-step G1/G3 full comparison, using existing Modal v16 data and an additional $100 total. Keep one H100 at a time and charge all launch attempts against that limit. Use the launcher at 799d9764 and model at 7a470ee6. Limit each arm to 27,000 seconds plus 900 seconds startup. Both at those limits estimate $84.25 in compute. Monitor the unique receipt, task states, first live measurements, 500-step checkpoints and exceptions. Stay out of Wave J and all sealed cohorts.

### Launch recovery

The first app stopped after image build before any worker calls. Local Python 3.12 cannot submit a serialized function to the pinned Python 3.11 image. Preserve that receipt, split the standalone worker into an importable source file and use Modal's file-based function registration. Keep all data, model, training options, timeouts and concurrency identical. Reserve the full 31 seconds at the compute estimate for the failed registration.

### Collection and paired readout

Use only the submitted FunctionCall IDs and their fresh output namespace for status and collection. Download committed metrics, validation trajectories and checkpoints in that namespace. Validate run ID, arm, step and seed on receipt. Deduplicate by step when summarizing. Preserve raw trajectories locally. Do not count time queued as GPU time. Use the pinned inference helper to score the same 102 original structures and 32 paired five-residue draws per end on the 32 Class II validation rows for fresh v16-only runs. Compare start, entire span, top three, joint and endpoint-product results, with 4GBX distinguished. Report paired 4,000-resample uncertainty at core level. Avoid substituting teacher or training examples. Summarize incomplete arms separately and report the highest common checkpoint.

### Validation release identity

The local Hitlist v16 release was rebuilt at 09:29 between preflight and approval. Nine file receipts differ. The Modal v16 structural file still matches the original SHA-256. Use that exact snapshot for CPU post-processing. Verify both manifest and content digests. Select only validation records into an isolated scratch file before scoring. Never overwrite the live release or follow a newer local alias.

### Bounded observation

Keep the two original calls as the sole source of measurements. Collect JSON status and telemetry and derive one matched-step table per update. An optional local single-use collection loop may read these two calls until both end, with no training submissions. Re-evaluate matched snapshots at 1,500 and 3,000 updates if available or at the last common checkpoint after an early stop. Persist the primary readouts and endpoint summaries without committing checkpoint binaries. Only a complete pair supports the planned 3,000-step comparison.

For the comparison to the other agent's timing, use elapsed log timestamps across successive optimizer reports per call. Exclude the first 25 updates from the steady estimate and mark any interval crossing an evaluation. A single logged step can coincide with the four-step auxiliary cadence. Keep sampled device occupancy and end-to-end timing separate. The other agent's 50:1 and 64:1 conditions are contextual only. Generate a local Markdown status and results table from these timing records, committed trajectories and paired structural outputs. Freeze the launch manifest once a receipt exists.

The full runner gradually increases hard negatives, unlike the fixed diagnostic. Evaluate the pinned sampler's count method for each optimizer step of the 3,000-step horizon. Break down the sampled telemetry by requested hard-negative count and fourth-step auxiliary cadence. Count scheduled negatives separately from realized observations. For the earlier 2,000-step J0 trajectory, use the observed presence of allele contrast pairs to confirm the two cadence groups.

### Training and validation report requested during G1

Generate a vector PDF at output/pdf/presto-register-comparison.pdf from a frozen, small JSON export of historical and current results. Include a decision page, training losses and validation curves with both classes, rare-event PPV, method-specific exact IC50 and threshold discrimination, stability, immune response and analytical readouts. Separate 1,500/3,000 step structural start, full span and flank robustness, and include matched core-level intervals. Include runtime, realized sample cadence and the gap to one hour. Show prior G0-G4, v15 Wave I and earlier v16 Wave J evidence in separate sections. Label reference-normalized numbers, unobserved values, retired runs, split differences and seed limits. Never combine individual training losses with accuracy or interpolate missing 1:999 evaluations. Only use observed, matching trajectory data for head comparisons. Do not mix Wave J runner revisions with the pinned training pair. Track sources and digests, keep a static rebuild path, use an explicit partial report while pending, and rerender on final collection. Inspect every page via Poppler and validate extraction, dates, counts and scales. Keep experiment registration and the task review current.

### Final CPU readout for the requested report

The serialized validation trajectories retain detector-level IC50 correlations but no confusion matrices. The local 10 December affinity-validation.parquet is byte-identical to the approved runner input (SHA-256 00de6ca8c87eed3e0643bcac6afb46479121adeb967d51329fd55aa45a33bf54). For the final common step use the pinned model and EMA weights to score only exact IC50 validation rows on CPU. Keep the primary measurement in log10 nM and threshold both sides at 500 nM. Check agreement with recorded Spearman to within 0.002 and preserve individual deidentified predictions and full metrics. Report paired uncertainty for the IC50 correlation difference with peptide clusters (I/L-collapsed) and 1:99 PPV difference over alleles at 4,000 resamples. Explicitly label these as conditional on one seed. Keep partial trajectories separate from the final common analysis. Show estimated dollars to each validation from timestamped records if available.

### Handoff to the Wave J team

Freeze the six G1 validations and the common early G3 observations from our existing experiment. Preserve the previous receipt and collect no new training or test data. Summarize trajectory, final three medians, relevant probe denominators, and median logged gradient norms by 500-step window. Compare flank availability and MS versus presentation on paired panels. Check how kinetics, quantitative abundance, T-cell response, APC, processing, lab digestion and receptor probes track independent validation. Treat input sensitivity, gradient flow, generalization and latent identifiability as separate questions. Identify unobserved measures explicitly. Check saved EMAs against the hash-verified exact IC50 data. Compare canonical log Kd and assay-specific scores on the same candidates pooled, within detector and within allele, use paired peptide-cluster bootstrap intervals for gaps. Link frozen external references and caveats, provide a short handoff in the study directory and record the review. No extra GPU or deployment.

#### Packaging finding and verification

The frozen training archive selected only Python source. Keep that archive and its hash intact. Audit offline catalog resolution with and without the pinned biology_sequences.json in isolated copies, measure raw context-weight changes across checkpoints, and identify any unavailable inputs before interpreting probes. Check the lab-specific assay endpoint the probe actually read. Use the 14 December validation caches for row-matched IC50, checking file digests, coverage and the archived full-cohort Spearman. Reject mismatched inputs. Compare model and reference differences with the same cluster draws on the same examples.

The identical IC50 and Kd ranks warrant checking the assay metadata join. On the original release, verify samples and pMHC file hashes in memory, filter to training sample IDs, project only sample metadata, ID and endpoint (no labels or sequences), aggregate method counts and check against the pinned loader vocabularies and output routing. Check assay offset final-layer norms separately from hidden weights. Distinguish source records from actual minibatch exposure. No training changes to either agent's running job.
