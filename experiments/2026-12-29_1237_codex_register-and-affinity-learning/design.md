# Proposed experiments for a single sequence-based model

29 December 2026 · [Evidence from six G1 checkpoints](README.md)

**First question.** Can a change in supervision teach the existing model which MHC molecule prefers which peptide earlier? The evidence supports trying this before adding another alignment architecture. None of the arms below have been trained.

## One input contract

```mermaid
flowchart TD
    P["Peptide sequence"] --> C["Residue and pocket compatibility"]
    M["MHC groove sequences"] --> C
    M --> G["Groove geometry and terminal constraints"]
    C --> R["Candidate core, bulge and flanking contacts"]
    G --> R
    R --> E["Score each placement"]
    E --> W["Distribution over placements"]
    E --> B["Shared binding strength"]
    B --> A["Assay-conditioned measurement"]
    H["Assay conditions"] --> A
    A --> Q["Quantitative binding readout"]
    A --> Y["Detection call or reported grade"]
    W --> S["Loading and recognition with retained placement information"]
    B --> S
    A -. training only .-> D["Matched preference comparisons"]
```

Both classes use the same peptide and groove sequences and the same scoring code. Use geometry to express a preference for terminal anchoring or overhangs. Keep flanking residues available to both classes. Peptide flanking residues are part of the measured peptide. Source-protein context outside the peptide belongs on the processing path. No class token, allele ID, study ID, inferred core or external model prediction becomes a required molecular input. A particular assay readout can take its recorded protocol separately. The panel comparison is a training objective and evaluation diagnostic.

## First two experiments

### 1. Quantitative comparisons with all four measurements present

A peptide can appear strong against every allele. An allele can produce lower IC50 measurements for many different peptides. Use a measured panel to isolate the interaction, inspired by [double-mutant cycles](https://www.mdpi.com/1422-0067/22/2/828). The analogy is the cancellation of additive effects. A cross-allele IC50 contrast has no automatic thermodynamic interpretation.

For peptides p and q and alleles A and B, use four exact, same-method log10 IC50 measurements. Keep the ordinary per-row objective for absolute calibration. Apply a robust loss to the error in

    D = [y(p,A) − y(p,B)] − [y(q,A) − y(q,B)].

The existing cross-allele objective considers one peptide and two alleles. It can reward a correct allele-wide offset. D removes that offset as well as generic peptide effects. A peptide's register distribution may differ between A and B. Let each pair marginalize its own placements and backpropagate through that scalar prediction. Do not assign an isolated core the measured affinity of the full peptide.

1. Freeze the common post-Wave-L baseline. For the sampling control, group eligible measured rows into complete panels while keeping the present pair loss. Reconcile draws by class, endpoint, study and censor status. Leave unmatched rows in the ordinary schedule. Log how much of each original stream the grouping moves.
2. Replay the same panels and seeds with the same parent predictions. Replace only the eligible two-pair auxiliary term with the four-cell Huber term. Match the nominal auxiliary contribution by averaging per comparison and log actual gradient norms. Keep all other auxiliary objectives, physical units, direct row weights and negative policy fixed. Confirm that gradients reach the contact scorer, and that a peptide-only or allele-only additive shortcut has zero contrast gradient. Comparisons that span microbatches must retain all four differentiable outputs.
3. Check both classes and the held-out assay errors early. If the benefit is specific to a few frequent alleles, rebalance the panel draws in a separate arm. Report distinct exposures, with a cap per source and per allele pair for any rebalanced run. Never expand all combinations into a new dataset.

### 2. Use the microarray as an assay, with separate calibration

In [the published experiment](https://www.frontiersin.org/journals/immunology/articles/10.3389/fimmu.2020.01705/full), the readout was array intensity. Verify whether the upstream continuous measurements can be recovered and linked to individual training records. The paper points to raw data but this review could not verify a working archive. Until then, use the exported binary calls. Persist microarray platform and readout resolution upstream. Avoid a run-ID lookup at inference.

Reuse the ordered-logistic BindingCalls implementation from the [PR #283 branch](https://github.com/pirl-unc/presto/blob/a2079f6b2b92ae9aec5f26979fe427dc5806691a/models/physical_readouts.py) as a starting point. Apply a positive-slope threshold model to shared binding strength with protocol-level threshold and noise, using a regularized unknown-method fallback. Anchor the location and scale using quantitative measurements. An unconstrained protocol shift in both affinity and threshold is redundant. A negative or positive observation contributes its binary probability. A verified grade contributes an interval probability. An ungraded positive sums the positive intervals and receives no second loss. The frozen export has zero graded rows. Use a separate measurement family for the array, retaining a common underlying binding latent. Check platform-specific calibration and loss balance before scaling its influence. A context-free assay call alone cannot identify nM affinity.

A second use of that array comes from [conditional estimation in network econometrics](https://www.nber.org/papers/w20341). Select two peptides with opposite measured preferences for the same two alleles. With one positive per row and per column, only the diagonal or off-diagonal assignment is possible. Under independent Bernoulli observations with logits s,

    P(diagonal | one positive in each row and column) = sigmoid(D(s)).

This follows by dividing the probabilities of the two patterns. Shared, peptide-only and allele-only logit offsets cancel. This identity uses logistic errors and does not generally hold for probit. If labels were assigned using fixed array-wide quotas, the independence assumption needs checking. Use the comparison as a ranking diagnostic in that case. Balance the presentation order of the two patterns, sample from measured discordance lists, cap reuse, and keep natural-prevalence calibration separate. Compare the conditional objective against identical draws with the ordinary binary objective. An observation reused in a contrast contributes dependence, not a second independent label. Check for duplicate evidence in quantitative streams before combining them.

## What to borrow from other domains

| Evidence | Implication for Presto |
|---|---|
| [DeepMHCII](https://doi.org/10.1093/bioinformatics/btac225) generates convolution filters from the MHC and scans several core-plus-flank widths. It uses max pooling. [MHCMIR](https://pubmed.ncbi.nlm.nih.gov/20855923/) treats unknown cores as multiple-instance regression. | Share local recognition across shifts. Preserve a score for every valid placement. Pooling is an empirical choice. A coordinate-wise maximum is unsuitable as a literal register posterior. |
| [PyProBound](https://pyprobound.readthedocs.io/en/latest/UserGuide.html) combines sliding affinity windows, pair terms and distinct binding modes. | Compare score aggregation under explicit assumptions about placement priors. For K identical unweighted candidate scores, log-sum-exp adds log K. A duplicated numerical template should not create additional physical binding. Test duplicate and length controls first. |
| [RAFT optical flow](https://arxiv.org/abs/2003.12039) computes all-pairs correspondence evidence once and then uses local structure to resolve ambiguity. | As a later speed and inductive-bias ablation, compute a compact peptide-position by groove-pocket similarity matrix once. Gather diagonals or existing interpolated paths for each register plus rim contacts. Compare with G1's direct bilinear pathway. Match parameters and profile memory on allele bags. An unconstrained image motion solver would add unnecessary freedom. |
| [PDZ specificity from sequence](https://www.nature.com/articles/nbt.1489) and [PDZ regression combining quantitative and negative observations](https://academic.oup.com/bioinformatics/article/27/3/383/319852) exploit comparisons across homologous receptors. | Test contact discrimination across measured receptor panels. Give binary evidence its own observation process. PDZ terminal anchoring alone does not capture open grooves. |
| [NetMHCIIpan 4.3](https://doi.org/10.1126/sciadv.adj6367) found useful inverted binding for a subset of DP molecules. [MHCflurry's frozen Class I transfer study](https://www.openvax.org/mhcflurry/experiment_25x_pan_class_ii.html) found little allele specificity from scanning with frozen Class I weights. | Jointly learn both classes. Evaluate orientation on a supported DP panel only. The main historical 14-allele DR panel cannot identify DP orientation. A future orientation prior could depend on groove sequence with a common candidate scorer. |

## What the current code already does

G1 already enumerates placements, includes a direct peptide–pocket term, weights candidates and pools embeddings. The occupancy-weighted energy uses detached weights, yet its direct gradient with respect to a pocket energy is still that candidate's weight. At fixed priors and temperature, a negative log partition has that same first derivative. The pooled representation also uses live weights. Changing to a partition may change forward scores, upstream gradient magnitude, geometric terms and normalization. A win would need a controlled explanation. The other agent's positional, PFR and register-preserving arms should run as their own factors. Relative positional encoding removes an absolute position signal but added residues can still change attention and real contacts.

A peptide–MHC pair can have a stable predicted start and an improving affinity prediction. Test consistency of the predicted distribution on true nested ligands, but do not assume containment proves identical registers. Measure top-start accuracy, full span, log probability of the observed placement, uncertainty and stability of allele preferences separately. For structural validation, report difficult noncentral and flanked cases and exposure to old PDB supervision. No optimum based on 32 examples alone.

## Fair speed and promotion criteria

- Freeze splits and external tools. Include the historical readout, the 676 mutually filtered IC50 rows, the separate #289 family panel with family-weighted intervals, and held-out allele and study slices. Report DP, DQ and DR separately where supported. The diagnostic above is primarily DR. Keep TEST and blind cohorts sealed.
- Compare class-specific learning curves against cumulative measured **binding** rows, distinct peptide families, matched optimizer updates and elapsed GPU time. Log the number of genuinely informative comparisons per allele pair and report synthetic comparisons separately. For each class, predefine the target as a fixed fraction of the improvement from the untrained baseline to that class's frozen fully trained anchor on the same split. Report time to reach the target for two consecutive evaluations, plus raw endpoints and the external gap. A weak anchor can make the fraction easy to reach.
- Check gradients into canonical affinity, contact energies, occupancy, processing, MS and receptor modules separately. Monitor absolute nM calibration, affinity rank, 1-to-99 and 1-to-999 presentation, stability and receptor tasks. Use matched seeds, paired peptide-family bootstrap intervals, last-three medians, and multi-seed confirmation before promotion.
- Keep mixed supplementary affinity, kinetics and MS deconvolution separate from these tests. Retain a true mixed-assay fallback. For a simple two-state system use consistent units for Kd, kon and koff and a first-order dissociation half-life only where applicable. Tm needs thermal supervision. Keep independently fitted presentation and MS percentiles downstream of raw scores.
