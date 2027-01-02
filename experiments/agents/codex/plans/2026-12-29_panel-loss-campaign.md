# Combining measured panels, censored observations and retrieval in Presto

29 December 2026 · Codex (GPT-6) · Design review only

## Scope and verification plan

- Trace the microarray from primary paper through author-deposited IEDB records, Hitlist sample and row restrictions, and Presto routing. Separate source counts, export eligibility and frozen model counts. Look for other comparable assays and overrides with the same kind of evidence mismatch. Check open issues before suggesting curation. Restrict measurement verification to training records and source metadata. Keep canonical TEST and blind cohorts sealed.
- Reconcile the immutable G1 manifest against installed releases and the export source. Verify changes in endpoint semantics and pinning requirements. Do not overwrite snapshots or mix revisions inside comparisons.
- Map current losses to observed quantities, comparable groups and missingness mechanisms. Design preflight tests and matched controls for C0–C5, then specify independent tests of heterogeneous losses and their weighting. Include metrics, failure conditions and checks against double use of evidence.
- No launch, deployment, model changes or spend. Leave the choice of launch until after review.

## Decision requested after review

Keep one training implementation on the consolidated branch. Start with the data checks and C0–C2. Release C3 only if at least some panels offer a real alternative to C2. C4 and C5 require explicit platform and ascertainment evidence. The remaining screens are a queue, each with a diagnostic trigger. None has been scheduled.

**Hypothesis.** At matched measured exposure, supervision on allele preferences will accelerate MHC-II affinity learning while preserving absolute calibration and MHC-I results. [Six saved G1 checkpoints](../../../2026-12-29_1237_codex_register-and-affinity-learning/README.md) show substantial late improvement in HLA-DR interaction agreement even among examples with stable predicted starts. This does not establish a cause or a speed gap on DP/DQ. Test one scoring model, preserving all supported placements, geometry-dependent terminal costs and flanking residues for both classes. No class-specific predictor or extra inference inputs for the comparisons.

## Gate 0 — freeze the evidence

See the [array source audit](../../../2026-12-29_1343_codex_microarray-provenance/README.md). The release directory name has been reused. Record exact file digests, package revisions, preprocessing code, exclusion index, reference predictions, eligibility and consumed row IDs in every arm.

| Snapshot | Role |
|---|---|
| G1 v16, Hitlist 2.223.0, schema 8, manifest b26248bc… | Reproduce the historical comparison only. |
| Local v16, Hitlist 2.230.0, schema 9, manifest 89553a1b… | Cross-check source continuity and map old to new rows. |
| Local exporter branch ed66508, Hitlist 2.234.0, schema 10 | Candidate for a separate immutable build after upstream review. A package installation does not rebuild data. No schema 10 release observed in the local release directory. |

1. Pin a reviewed producer commit. Build once into a fresh directory, verify the manifest, keys, units, class, genotype pairing, train/validation isolation and family embargo. Cold-start the reader against all three snapshots. Diff matched source IDs and fall back to audited compound keys where IDs changed. Report every move, drop, retained ambiguity, duplicate, censoring change and exclusion by method and allele. Compare before and after the Presto eligibility filters, then at actual minibatch entry. Keep TEST sealed. Historical data movement is reported separately from C-arm effects.
2. [The new producer](https://github.com/pirl-unc/hitlist/blob/ed66508/hitlist/v2/collate.py#L4697) emits `affinity_mixed`. [Presto's quantitative endpoint set](../../../../data/hitlist_v2_loader.py#L121) omits it and the reader needs to preserve `qualifier_provenance`. Until supported, explicitly account for mixed values in quarantine across every arm. Preserve direct Kd, IC50, EC50 and derived estimates with separate assay mappings. Unknown detector alone does not imply mixed measurements. Keep mixed endpoints out of exact IC50 panels, with an independent later test of a weak mixed-assay likelihood. Never turn a clamped log50k boundary or an omitted operator into a reported exact value.
3. Preserve true preparation, mechanism, detector, platform, concentration when documented, and the difference between an assayed negative, a nonselected item and a synthetic alternative. For Wendorff, keep all six DR groups labeled by evidence scope. Report the paper's four and the two extra deposited groups separately. Do not infer a universal threshold from prevalence. Inspect selection protocol before C5. Keep Østerbye outside C0–C5. Audit train-family overlap with all sources before proposing an independent array evaluation.
4. Reproduce the winning shared G1 configuration and baseline validation routing with no new objective. Verify every expected row resolves to exactly one measurement family or a named quarantine. Freeze the common snapshot after these gates. Run CPU per-allele, study, length, assay, censoring and register-uncertainty residual checks on the common validation panel before proposing compute.

## What the model is being asked to predict

One physical representation can support multiple observed quantities. The likelihood should specify what experiment was performed, what could be observed and how it was reported. Every comparison must state what is held fixed.

```mermaid
flowchart TD
  Seq["Peptide and MHC sequences"] --> B["Register scores and shared binding strength"]
  B --> Aff["Assay-conditioned affinity"]
  B --> Array["Array binding signal"]
  B --> Pres["Biological presentation"]
  Context["Processing and APC state"] --> Pres
  Pres --> Obs["MS detection and signal"]
  MS["Peptide response and MS protocol"] --> Obs
  Cond["Assay conditions"] --> Aff
  Cond --> Array
  Aff --> Y["Observation model for each endpoint"]
  Obs --> Y
  Array --> Y
  Y --> Direct["Measured values, calls and bounds"]
  Y --> Pair["Within-panel comparisons"]
  Y --> Retrieval["Observed versus sampled candidates"]
  Direct --> Joint["Normalize within family and combine"]
  Pair --> Joint
  Retrieval --> Joint
```

The loss consumes predictions on the correct assay scale. Pair, panel and bag membership are training metadata. Do not feed a study ID, run ID or learned table of cohort offsets to the biological encoder or require them at inference.

| Evidence available | Proposed observation model | Guardrail |
|---|---|---|
| Exact quantitative value | Heteroscedastic log-scale Gaussian for positive concentration or time. Test robust tails independently. Use physical units for temperature. | Preserve units, technical repeats and calibration. A reported Kd estimate derived from the same IC50 is one measurement. |
| Lower, upper or interval bound | Probability above, below or between limits under the same response distribution. Use stable FP32 log-CDF and log-survival arithmetic. | Test both inequality directions after every sign transform. Unknown limits do not yield exact targets. |
| Measured positive and negative | Bernoulli on the matching assay output. Use an ordinal interval only for verified grades. | Sampling enrichment requires weighting or recalibration on a representative panel before reporting probabilities. A coarsened parent cannot supervise twice. |
| Binding array | One readout for the platform over shared binding. For measured calls, use a monotone link with a protocol threshold and positive noise scale when supported. For continuous spots, use within-slide signal and replicate uncertainty. | No independent microarray affinity latent, no universal nM cutoff. Anchor one location and scale. If the rule is top-k, condition on the selection count. |
| Relative DIA or DDA intensity | Model detection and conditional log signal separately. For an unknown run gain, center residuals within comparable runs or fit a training-only nuisance intercept. If only order survives, use within-group ranking. | A study may contain multiple incomparable runs. Detection plus signal given detection is a factorization. A value hidden by the same censoring event contributes one integrated probability. Missing without a known opportunity is unlabeled. |
| Calibrated MS amount | Separate response observation for copies per cell or fmol with standards and measurement uncertainty. | No within-run centering of absolute quantities. No conversion of relative intensity to copies without a calibration standard. |
| Paired intervention | Jointly score treatment and matched control. Compare the observed signed log change with propagated uncertainty. Use one-sided terms for identifiable bounds. | No enforced direction from a biological expectation. Verify orientation, assay comparability, vehicle, shared controls and null perturbations. |
| Selection-only positives | Conditional retrieval in a declared candidate pool. Use separate provenance for observed negatives and artificial alternatives. | No dataset-wide prevalence claim. No imputed biological negative for an untested pair, an unobserved peptide or a missing chain. |

An unknown run intercept cancels in a same-run difference. If runs differ in scale or peptide response, subtraction alone is insufficient. A centered panel cannot identify absolute abundance. Detection depends on the instrument as well as supply. Verify protocol invariance of the biological presentation output separately from MS calibration. See [selection effects in label-free proteomics](https://pmc.ncbi.nlm.nih.gov/articles/PMC6249692/).

## Combining objectives

Start with one observation likelihood for each independent measurement. Add a deliberately weighted comparison term only where it solves a measured problem. This is a [composite objective](https://www3.stat.sinica.edu.tw/statistica/oldpdf/A21n11.pdf) once overlapping comparisons are reused. The comparisons change which errors get emphasized. They cannot increase the number of independent measurements.

For family f, reduce direct losses by eligible experimental unit and contrasts by independent parent panel, then combine with the declared family weight. A schematic version is

    loss = sum_f w_f (direct_f + lambda_f comparison_f + gamma_f retrieval_f)
           + beta * consistency_regularization

- Assign every term to one family and one denominator. Track raw and weighted terms separately. Normalize over the full optimizer step including all chunks. If a group is absent, skip it and its weight update. Distinguish a missing loss from a true zero. Log realized weighting under intermittent auxiliary cadence.
- Average dependent pairs inside each sampled panel. Control reuse by peptide family, allele pair and study. A complete panel of m × n cells has at most (m−1)(n−1) independent interaction directions. No combinatorial increase in loss weight. Absolute observations still anchor common and allele-specific offsets.
- Keep current task weighting frozen as a policy for the first contrasts. Check for adaptive feedback by replaying fixed family coefficients in an independent weighting experiment. Estimate gradient norms and pairwise alignment periodically on shared layers, and measure per-family change after each update. Track whether any extra weight is applied outside the normal family reduction.
- Compare a fixed normalized weighting against the current [FAMO](https://proceedings.neurips.cc/paper_files/paper/2023/hash/b2fe1ee8d936ac08dd26f2ff58986c8f-Abstract.html) policy after choosing an observation model. Apply adaptation only to well-defined family losses, with the same protected tasks. The [current balancer](../../../../training/famo.py#L151) skips nonpositive family losses. A valid continuous negative log density can fall below zero as noise shrinks. Count skipped updates explicitly. Feed adaptation a fixed-reference, positive progress statistic or keep that family on fixed weights until this behavior is validated. Do not clamp or shift the training likelihood simply to make the balancing code work. Try [gradient projection](https://proceedings.neurips.cc/paper_files/paper/2020/file/3fe78a8acf5fda99de95303940a2420c-Paper.pdf) on shared layers only if repeatable conflicts predict validation regressions. Measure its extra backward time and memory. Do not adapt away a broken assay.

## C0–C5 — first comparison series

Run in dependency order, with named controls. The binary and quantitative branches can each be evaluated without a winner from the other. Freeze the backbone, optimizer, schedule, batch slots, direct labels, reference distributions, all negative sources and current weighting policy. Leave existing MS, APC, receptor and auxiliary terms unchanged. Keep the same measured row multiset and per-epoch exposure wherever possible. Record exceptions before interpreting a comparison.

| Arm | Compare to | Sole change | Question |
|---|---|---|---|
| C0 | Frozen runner | Re-establish the current pointwise, pairwise and retrieval objectives on the common release | Can we reproduce data intake and metric trajectories? |
| C1 | C0 | Only regroup training draws to keep eligible measured panels together | Does batching alone change learning or overhead? |
| C2 | C1 | Replace the eligible two cross-allele terms with a four-cell interaction loss | Can specificity improve beyond the sampling effect? |
| C3 | C1 | Replace that same subset with a whole-panel residual loss | Does using more observed cells at once improve stability or efficiency? |
| C4 | C1 | Route verified binary assay calls through shared strength and an assay threshold | Does coarse supervision improve quantitative binding? |
| C5 | C4 | Change the treatment of a prespecified fraction of binary array evidence to conditional preference | Does removing peptide and allele baselines improve transfer? |

### C0 and C1 — make the comparison fair

Keep the current measured cross-allele differences and loss targets in both controls. Before drawing batches, construct a training-only index by assay, study, panel, comparable conditions, peptide and resolved allele. Require common units, endpoint, method, reagent conditions and compatible constructs. Missing identifiers are not a shared assay. Confirm missing metadata at the source or leave rows in the ordinary schedule. Exclude unresolved modifications, transformed clamps, censored values and contradictory duplicate cells from exact comparisons. Never exclude them from appropriate direct supervision merely because they cannot form panels.

Generate a deterministic schedule of parent measurements, ordinary pairs, decoy candidate IDs and auxiliary groups. C0 uses the ordinary order. C1 groups the same eligible pairs into complete panels and preserves all nonpanel rows. Match cumulative draws per comparison window, record joint coverage and avoid filling panels with unobserved cells. If the existing sampler cannot produce enough panels without changing what is drawn, insert a panel-enriched control with unchanged losses before C2. Cache a differentiable prediction once per distinct input and measurement condition in the step. Preserve complete panel membership through microbatching. Use gather and segmented reductions. Verify gradients against the unfused implementation before benchmarking.

### C2 — measured four-cell contrasts

Take peptides p, q each tested on A and B. For an exact panel define

    D(y) = [y(p,A) − y(p,B)] − [y(q,A) − y(q,B)].

Compare predicted and measured D in log10 units. Include same-direction, near-zero and preference-reversing examples, with representation proportional to the declared training sampler. Prefer reliable measurements and propagate replicate uncertainty when available. Keep direct losses and all ordinary comparisons outside the prespecified panel subset.

The current [quantitative difference code](../../../../training/train_v8.py#L2381) uses canonical log Kd, Smooth L1 and a sign term. For the first clean ablation keep the same predicted quantity and comparison loss form, sign handling, margin and nominal group budget. Switch only the contrast operator. Normalize both the two-measurement and four-measurement coefficients to equal Euclidean norm for comparison, scaling target and prediction together, or equivalently divide D by √2 when keeping the legacy pair scale. Verify the normalized control reproduces C1. A comparison of IC50 differences with canonical log Kd assumes a unit-slope assay relationship after additive effects cancel. Report IC50-specific results. Test switching both arms to the assay-conditioned scalar separately if that assumption fails. No claim of a thermodynamic cycle.

Two comparisons from the same four measurements contain both an average allele shift and an interaction. C2 emphasizes the interaction and can lose useful information about allele means. Monitor that loss explicitly. Test gradients on a peptide-only plus allele-only toy model, perturb one cell, swap both axes and verify the signed target and loss symmetries.

### C3 — full panels, with an equivalence check

Let E be predicted minus measured log affinity. Remove row and column means, restoring the grand mean, to get R. With complete equally weighted m × n panels,

    average over all unordered rectangles of D(E)^2 = 4 * sum(R^2) / ((m−1)(n−1)).

For a 2 × 2 panel C3 has no extra information. Verify identity and gradient parity in float64 and production precision. Full enumeration with squared loss and direct centering are equivalent in this setting. Do not launch duplicate arms. First use a separate matched squared-error pair control and sampled-rectangle control if comparing this implementation to C2's robust loss. Hold the loss shape fixed for the sampling comparison. Report any performance gain from reducing estimator variance or overhead separately from changes in the task.

For incomplete panels, fit peptide and allele additive effects to observed residuals by weighted least squares in each connected component. Never use zero to fill a missing cell. The interaction degrees of freedom equal observed edges minus observed row and column nodes plus connected components. Skip acyclic components. Compare the masked projection to a matched observed-cell control separately. Verify on disconnected and irregular panels. Fit nuisance terms within training groups only. Never fit them on a held-out panel to report absolute accuracy.

### C4 — coarse calls on shared binding

Freeze eligibility before training. Use source-confirmed solution measurements for the first contrast. For binding strength b (larger means stronger), use

    P(call = positive | b, conditions) = sigmoid((b − threshold)/noise), noise > 0.

Use regularized protocol offsets with a common reference scale. Retain the legacy path for unverified rows in both control and treatment. Then expand eligibility to verified array calls as a separate C4-array comparison with its own threshold. Keep a prespecified fallback if the original selection rule is unresolved. Measure binary performance at the natural sample prevalence. The current G1 export supplies no four-level strength labels. An actual ordinal label can eventually use ordered cutpoints, with ungraded positives marginalized.

A positive-only yeast selection cannot identify an absolute detection threshold from that cohort. MEDi stays a separate display measurement. Treat capture, array signal and fluorescence competition as distinct mechanisms even when all three emit a binary call. Verify gradients into shared binding and zero direct gradients into processing, MS and recognition. Preserve assay-independent predictions under protocol changes.

### C5 — conditional binary preference

Build training-only indices of peptides with opposite calls on the same allele pair. For the two diagonal patterns with one positive per row and column, under independent logistic calls with logits s,

    P(diagonal | row and column margins) = sigmoid(D(s)).

Conditioning cancels peptide and allele intercepts. It gives no absolute prevalence. A quota or unknown selection rule needs a conditional selection model or an explicitly labeled ranking surrogate. Test on a known fixed-count toy panel first. Do not manufacture opposite calls by assuming all unmeasured cells are negative.

Replay the same binary panel draws in C4-array and C5. If reordering or enriching C4-array draws is needed, add a C4 matched-sampler control. Within each prespecified eligible panel budget, replace a fixed fraction of the binary loss weight with conditional log loss. Keep natural-prevalence direct supervision outside that allocation. Normalize within panel, balance orientation, limit reuse and track independent evidence. A reasonable first allocation is 25% of eligible panel weight, chosen before seeing validation results. Record a rank-only result if the observation mechanism remains unknown. Check both directions for each allele pair. The [conditional comparison analogy](https://www.nber.org/papers/w20341) does not establish the experimental selection mechanism.

## Independent extensions after C0–C5

Each row is a separate one-change test against the chosen common control. Prioritize using failures observed in preflight. Keep task weighting fixed as a policy until these factors are resolved.

| Existing term | First independent comparison | Falsification or stop condition |
|---|---|---|
| Quantitative cross-allele differences | C2 and C3 above | Worse absolute calibration or improvement limited to recycled peptide families |
| Allele swaps | Retain bag and scorer, mask known positives and unresolved restrictions before treating a swap as an alternative | Unmeasured swaps cannot establish binary specificity |
| Nested MHC-II consistency | Test the shifted posterior term separately from equal-affinity pressure, allowing alternate placements and PFR effects | Repeated substrings lack unique offsets. Check register log score and measured affinity shifts |
| APC perturbation | Keep current centered censored contrasts. Test a shared-control covariance model on replicated matched panels | Stop if treatment orientation, plex, vehicle or opportunity cannot be established. Null controls should center near zero |
| Enzyme comparisons | Use measured same-substrate contrasts with explicit enzyme support. Separate lab digestion from cellular processing | No untested enzyme becomes a measured failure. Check exact isolation of lab and cellular gradients |
| TCR specificity | Replace one-positive matching with a mask for known cross-reactivity and multiple verified positives, preserving chain completeness strata | No claim that off-diagonal pairs are confirmed negatives. Evaluate held-out receptors and peptides |
| MS intensity | First test within-run residuals against existing intensity supervision. Next test a detection-plus-conditional-signal likelihood when sampling opportunities are known | No normalization across unrelated runs. Score DIA and DDA separately. Verify measured zeros, missing values and bounds |
| Matched DIA versus DDA | Compare [current centered response contrast](../../../../training/train_v8.py#L3521) with precision-weighted pairs from the same aliquot and scale | Confounded biological changes cannot identify protocol bias. Check MS-only gradient routing |
| Processing, yeast and NK double differences | Audit four real cells, compatible conditions and shared-control dependence per modality. Test one family at a time | Do not enable a bundled collection of effects by default. Do not combine receptor binding and downstream function |
| Elution shared bank | On identical candidates, compare current focal BCE plus InfoNCE with retaining listwise ranking and removing only binary penalties on synthetic alternatives | Guard real measured negatives. Monitor rare-event retrieval and calibration separately. Never count additional decoys as additional measured rows |

For positive-only tasks, [InfoNCE](https://arxiv.org/abs/1807.03748) remains a useful retrieval baseline. Explicitly define which population the alternatives represent. A logit trained against a chosen decoy distribution need not estimate natural prevalence. Log true draw probabilities, exclusions and in-bag multiplicity. Test [sampling correction](https://arxiv.org/abs/2507.09331) separately on draws with a tractable proposal and verify it against a small exhaustive candidate set. Deterministic top-k mining and replay require special handling. If their inclusion probabilities are unknown, retain a separate ranking objective. Consider [positive-unlabeled risk](https://arxiv.org/abs/1808.08755) only with credible class priors and selection propensity data, with sensitivity bounds. Do not label every missing intensity below detection.

## Evaluation, stop rules and budget

- **Primary comparison.** Prespecify the area under the MHC-II exact IC50 within-allele Spearman curve versus cumulative real binding observations over the same common range. Use equal allele weighting with at least ten distinct measured peptides per allele, a fixed inclusion list and repeated technical measurements collapsed. Confirm the metric has adequate independent families before starting. Report historical pooled IC50, the mutually filtered 676 panel and the separate #289 family-panel results with exact eligibility checked on the new snapshot. Use the mutually filtered panel as primary if eligible after the new audit. If support is inadequate, pause for a new prespecified panel before training. Never pool overlapping panels as independent evidence.
- **Specificity and speed.** Reuse the [interaction diagnostic](../../../2026-12-29_1237_codex_register-and-affinity-learning/README.md), sign accuracy, calibration slope, per-allele errors, register start, full span and true-placement log probability where structurally annotated. Track both classes at matched real rows, unique families, optimizer updates, elapsed time and dollars. Report time and observations to 90% of each class's improvement from initialization to its pinned converged anchor, sustained at two validations. Keep raw results alongside any percentage of a dated external reference. A perfect small PDB panel cannot certify binding quality.
- **Guardrails.** Report overall direct loss, Pearson, Spearman, log10 RMSE, accuracy, balanced accuracy, precision, recall, F1, AUROC and AUPRC at the fixed 500 nM cutoff on exact comparable affinity. Include Brier score and reliability plots for measured calls, per-run signal rank and missingness, detection performance, signed and censored change performance, and PPV at 1:99 and 1:999 by class. Also track stability, CD4/CD8, receptor contrasts, processing, RT/IM, memory, throughput and nonfinite gradients. Check study, family, allele, locus, peptide length, uncertainty and Cys strata.
- **Decision rule.** Use paired bootstrap intervals over independent peptide families with panel dependence preserved. Recompute all contrasts in the resampled panels. For cohort metrics, resample studies then independent experimental units where supported. Report results conditional on one study as such. Use 4,000 resamples, last-three medians and multiplicity adjustment across primary planned contrasts. Proposed noninferiority margins before review are 0.01 absolute Class I IC50 Spearman, 1 percentage point PPV by class, and 0.05 log10 nM RMSE. If intervals are too wide, mark inconclusive. A candidate needs a replicated primary improvement and guardrail noninferiority before adoption. A cheaper equivalent implementation may advance separately on verified speed and parity.
- **Sequence and costs.** Preflight first. If later authorized, use one common 256-wide G1 configuration on a single matched GPU, same optimizer and negative policy across arms. Screen C0–C2 for 1,000–1,500 updates with evaluations every 250. Expand only eligible arms. Confirm promising results at 2,500–3,500 updates, then two to three seeds for finalists. Price each arm from measured end-to-end throughput including evaluation, checkpointing and retries. Predeclare a hard cap and stop behavior before any compute. Never infer a renewed budget from previous runs. Store data, artifacts and checkpoints under isolated prefixes in the shared project location. Freeze launch configuration and validation prediction dumps, generate curves and the registry entry. Canonical TEST and blind cohorts remain sealed.
- **Handoff.** The source audit and this plan are the only deliverables so far. No campaign arm, dataset rebuild, model update, cloud job or external issue was launched as part of this review.
