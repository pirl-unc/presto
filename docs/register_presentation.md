# Register-aware presentation and the parallel assay panel

![Presto inputs, shared states, assay outputs and conditions](figures/register-presentation.svg)

Green cells are separate measurements or reported scores. Dashed arrows show which experimental conditions can change each readout. The violet cells are fitted reference transforms. Availability depends on the checkpoint and supplied inputs.

## Design principle — shared physical latents and parallel measurement readouts

**Give each underlying physical quantity a shared state. Give each assay a readout of that state under its experimental conditions.** Biology downstream of the measurement target should consume the reference state directly. Keep detector effects, thresholds, noise and reporting units in the measurement layer. This way a change to a detector can change a reported half-life while leaving presentation fixed.

Three decisions apply when adding an observable.

1. **What varies in the underlying system?** A new physical state needs supporting measurements or contrasts. Several assays may jointly constrain a single state.
2. **What did the experiment measure?** Different observables can have separate units, calibration and noise. Measurements of the same quantity under different protocols share a readout with condition inputs.
3. **How precisely was it reported?** Choose the likelihood for an exact value, a bound, an ordered grade or a binary call. Score each observation once. Derive reference ranks after inference.

### Binding at different resolutions

```mermaid
flowchart TD
    B[Reference affinity] --> A[Assay-conditioned log10 nM]
    M[Preparation, mechanism, detector] -.-> A
    A --> Q[Value or censoring bound]
    A --> D[Detection threshold and noise]
    M -.-> D
    D --> Y[Binary call]
    D --> G[Ordered grade]
```

With `coarse_binding=True`, a call uses the same predicted mean as its quantitative counterpart. Competitive measurements use the IC50 scale. Direct cellular measurements use EC50 and other direct measurements use Kd. These are modeling choices for interpreting the calls. They do not turn a qualitative result into a measured concentration. Missing or unsupported mechanisms and conflicting protocol annotations use the reference affinity. Known method attributes can still adjust detection.

For predicted log10 concentration `a`, the positive logit is `(threshold - a) / width`. At fixed conditions, smaller concentrations always raise the probability of a positive call. A learned threshold starts at log10(500 nM) and the width stays positive. The unknown protocol has a shared baseline. Only quantitative observations anchor the absolute scale. Binary labels alone cannot separate a change in the threshold from a shift in affinity.

The `qualitative_binding` answer retains its logit and reports `binding_scale` and `positive_probability` in metadata. With `ordinal_binding=True`, two additional ordered cutoffs partition positive probability into low, intermediate and high. The loader accepts explicit `binding_strength` grades or labels such as `qualitative_measurement="Positive-High"`. A graded observation gets one categorical loss. An ungraded positive uses the sum across all positive grades, so it supplies no evidence about their relative frequencies. Leave ordinal binding disabled on binary-only exports.

### Kinetics in presentation

```mermaid
flowchart LR
    B[Binding state] --> A[Reference affinity]
    B --> K[Kinetic residual]
    B --> T[Thermal reference]
    A --> R[Reference dissociation rate]
    K --> R
    A --> P[Presentation]
    K --> P
    R --> H[Half-life]
    R --> O[koff]
    R --> I[kon]
    A --> I
    T --> M[Tm]
    T --> D[Td50]
```

With `shared_stability=True`, the binding state supplies one effective kinetic state and one thermal reference per peptide–groove pair. Each of the five assay readouts has its own protocol correction and noise. At reference conditions the single-component model uses `koff = ln(2) / (60 × half_life_minutes)` and `kon = koff / (Kd_nM × 10⁻⁹)`. These identities apply before assay corrections. Tm and Td50 both read the thermal reference in degrees Celsius. Td50 has its own offset. A measurement of one does not verify the other.

The recommended configuration anchors log half-life to affinity and bounds the learned residual to ±0.45 log10 minutes. With `kinetic_presentation=True`, presentation reads that residual directly with a positive learned coefficient. This adds one kinetic contribution per peptide and allele, including during fast candidate scoring. It leaves the affinity term in place and the relative register weights unchanged. Presentation gradients reach the kinetics parameters without going through a half-life assay or the thermal readouts.

```python
from presto.models.presto_v8 import PrestoV8Config

config = PrestoV8Config(
    q0_arch="sliding_softpocket_fixed",
    register_presentation=True,
    distinct_binding_assay_heads=True,
    coarse_binding=True,
    shared_stability=True,
    thermodynamic_half_life_anchor=True,
    half_life_kinetic_residual_bound=0.45,
    kinetic_presentation=True,
)
```

The new switches default to off for compatibility. The runner accepts `--coarse-binding`, `--ordinal-binding`, `--shared-stability` and `--kinetic-presentation` separately. The ordinal option requires coarse binding. The kinetic contribution requires shared stability and a positive residual bound. Compare each change against its own control before adopting a combined configuration.

For shared stability checkpoints, list each supported thermal endpoint in the checkpoint's top-level `verified_endpoints` after confirming training coverage and validating the readout. For example, `["tm"]` enables Tm alone. For a verified ordinal model, include `"binding_strength"` to return `strength_probabilities` in the binding call metadata. The unified panel withholds unverified values. Low-level tensors remain available during training. Legacy checkpoints retain their previous Td50 behavior and withhold Tm.

## Scaling the biological encoder independently

Use `--bio-encoder-size large --dedicated-ms-encoder` on a V8 run for J5. The biological Transformer uses six layers, 512 channels, eight attention heads and 2,048 feed-forward units. Linear projections preserve the original residue lookup and downstream width. The dedicated MS encoder, groove encoder and assay heads retain the base preset dimensions. Keep the global preset and the other options fixed for a matched comparison. The default leaves historical parameter shapes and run identifiers unchanged.

J5 can be tested without register-aware loading, shared stability or any new loss. It increases work per sequence. Measure throughput and peak memory separately from validation quality.

## One model for both MHC classes

Set `register_presentation=True` on a sliding `PrestoV8Config` to move pooling past cellular loading. The default remains early pooling. The option adds no parameters. It works with `sliding_softpocket_fixed`, `sliding_softpocket`, `sliding_xattn` and `sliding_bidirectional`. Encoders without corresponding per-register states reject this option.

Both MHC classes use the same candidate enumeration and share parameters. A register is a candidate interval within the ligand. Its peptide flanking residues (PFRs) are the parts of the ligand on either side of that interval. The source flanks are outside the ligand in its parent protein. Only the latter describe the cleavage junctions. A groove may favor the full ligand or a shorter interval with PFRs. Nothing here imposes a class-specific fraction of overhangs. The current span policy gives peptides of eight residues or fewer only their full span.

The binding encoder scores each placement once per unique peptide–groove pair. The pooled binding state feeds the reference affinity, kinetics and thermal readouts. For presentation, the new path evaluates the shared nonlinear loading layers on each placement, using that observation's APC context, processing state, MHC and delivery. The existing processing gate and bypass for supplied peptides are preserved.

For intrinsic weights `w` and per-register loading adjustments `d`, each allele receives

```text
loading contribution = log(sum(w * exp(d))) - log(sum(w))
presentation logit   = physical score including optional kinetics + loading contribution
presentation weights = softmax(log(w) + d)
```

The calculation uses segmented log-sum-exp. A constant adjustment shifts total presentation by that amount while preserving register proportions. Zero adjustment gives zero change for any number of placements. The physical affinity and processing terms enter once. Normalized contributions pool the presentation state and summarize the existing log-variance estimates. These weights describe each register’s contribution to the model score. Occupancies would require independent experimental validation.

Allele pooling follows register pooling. A repeated pair can have different presentation weights in two cellular contexts. The recognition path still consumes pooled states, honors `detach_q5_upstream`, and uses supply for endogenous responses. DM-specific parameters and per-register TCR docking remain outside this model. The register gradients can come from ordinary presentation losses without structural labels. This alone cannot establish structural accuracy, learning speed or parity across classes.

## One forward pass, several experimental questions

```python
from presto.inference.v9_unified import Measurement, PrestoV9Unified, Question

predictor = PrestoV9Unified.from_checkpoint(checkpoint_path)
answers = predictor.panel(sample, measurement=Measurement(acquisition_scheme="dia"))
placements = answers["binding_register_distribution"].metadata.get("by_allele")
```

The default panel requests 23 results. Supplying both TCR chains adds two more. Each answer includes its status and unit. For explicit registers, `by_allele` is in input MHC order. Each placement includes zero-based half-open coordinates, core, N/C PFRs and intrinsic binding weight. Register-aware models also report the presentation weight. The scalar value records the best binding core's start for compatibility. A model with only a best-window heuristic reports no distribution.

| Output | Meaning and scale |
|---|---|
| `kd` | Equilibrium dissociation constant, log10 nM |
| `ic50` | Half-maximal inhibition, log10 nM |
| `ec50` | Half-maximal effective concentration, log10 nM |
| `qualitative_binding` | Binding call logit, optionally with ordered strength probabilities |
| `kon` | Association rate, log10 inverse molar seconds |
| `koff` | Dissociation rate, log10 inverse seconds |
| `half_life` | Complex stability, log10 minutes |
| `td50` | Thermal dissociation readout, degrees Celsius |
| `tm` | Melting temperature, degrees Celsius when verified |
| `binding_register_distribution` | Placement weights and PFRs for each allele |
| `presentation_logit` | Biological presentation score without MS protocol inputs |
| `presentation_percentile` | Upper-tail percent of a matched background |
| `ms_observation_logit` | Detection score under the specified protocol |
| `ms_observation_percentile` | Upper-tail percent of the matching MS background |
| `elution_intensity` | Conditional relative signal, comparable within a measurement group |
| `elution_amount` | Calibrated log10 copies per cell or log10 fmol, if supported |
| `detectability` | Peptide-only MS detection logit |
| `retention_time` | Retention index or calibrated minutes |
| `ion_mobility` | Inverse reduced mobility |
| `processing_cleavage` | Cleavage logit |
| `processing_transport` | TAP transport logit |
| `multimer` | Multimer assay logit |
| `tcell_response` | Population response logit under the requested protocol |
| `tcr_binding` | Paired receptor binding logit |
| `individual_response` | Paired receptor functional response logit |

Use different endpoints for different observables. To request the same observable twice, give each question a distinct result name. The ordered `batch` method also preserves repeated queries.

```python
questions = [
    Question("ic50", Measurement("purified", "competitive", "radioactivity"), name="radio"),
    Question("ic50", Measurement("purified", "competitive", "fluorescence"), name="fluor"),
    Question("kd", Measurement("purified", "direct"), name="direct_kd"),
    Question("elution_amount", Measurement(amount_unit="fmol"), name="recovered"),
    Question("elution_amount", Measurement(amount_unit="copies_per_cell"), name="copies"),
]
selected = predictor.panel(sample, questions)
```

Binding methods use preparation, mechanism and detector. Detector values include radioactivity, fluorescence, ELISA and luminescence. They can share parameters. A method being expressible does not imply independent validation of that combination. Use `CellState.source_expression_tpm` for nonnegative raw TPM and leave missing expression unset.

## Three MS measurements

| Observed label | Readout | Supervision |
|---|---|---|
| Detected or absent | Presentation logit plus peptide and protocol detection effect | Existing binary loss and eligible listwise comparisons |
| Relative signal | Positive acquisition-specific slope times presentation plus a separate intensity response | Correlation and ranking on compatible signals, with an ordering loss for censored values |
| Calibrated amount | Positive unit-specific scale times presentation plus a unit intercept and protocol offset | Absolute log10 likelihood with numeric censoring limits and separate noise |

Detection and relative intensity have separate effects. Neither is added to an already calibrated amount. Absolute readouts assume the upstream measurement corrected peptide-specific response. Copies per cell and recovered fmol have independent parameters and no automatic conversion. Recovered fmol depends on sample loading and recovery. Use it only under comparable measurement conditions. Use reported limits as bounds. Numerical values of relative signals do not represent absolute concentrations.

For binary data, supply a measured 0 or 1 with unit `binary`. A record in a presence-only table denotes detection. The Hitlist v2 loader filters out missing DDA calls from that stream and retains reported positive limits for censored quantitative training.

The loader retains the original signal unit for comparison groups. With no absolute head selected, the existing relative objective still applies within matching groups. A checkpoint without the requested amount head returns `unavailable`. Enabling a head creates trainable parameters and does not establish that sufficient supervision reached them. Verify coverage and calibration before using a checkpoint for absolute quantities.

The runner also records these options in its run identity. Test each against a matched control.

| Option | Effect |
|---|---|
| `--register-presentation` | Enable register-specific loading with a sliding binding encoder |
| `--calibrated-ms-units log10_copies_per_cell,log10_fmol` | Train the listed unit-specific readouts. Each unit can be enabled separately. |
| `--learn-mixed-alkylation` | Learn a separate mixed-preparation embedding. Unknown contributes exactly zero protocol adjustment. |

The ten MS protocol axes and precursor charge affect instrument readouts. The panel reports unsupported mixed chemistry explicitly on older checkpoints. A reduction reagent is not inferred from alkylation. The architecture prevents changing the specified MS protocol from directly changing presentation. That constraint cannot exclude statistical biases learned from elution data.

## Percent ranks

Fit one transform for each checkpoint, allele or ordered allele bag, cellular context and score. For MS, match the protocol and charge as well. Use an independent, recorded background with a defined peptide length mixture and source-context policy. Supply its **raw logits** for the matching endpoint. The example assumes the same background peptides were scored for both endpoints.

```python
protocol = Measurement(acquisition_scheme="dia")
for endpoint, scores in [
    ("presentation_percentile", biological_logits),
    ("ms_observation_percentile", observation_logits),
]:
    predictor.fit_percentile_reference(
        sample, Question(endpoint, protocol), scores, background=background_id
    )
panel = predictor.panel(sample, measurement=protocol)
curves = predictor.export_percentile_references()
```

The compact curve interpolates log-odds of midrank survival against the original logits. Smaller percentages rank higher. Tail estimates include an extrapolation flag, natural log percentage and reference size. A fitted percent rank is a relative standing. It supplies no calibrated detection probability and creates no additional experimental evidence in a sparse tail.

Only one background per matching context is active at a time. Loading a replacement supersedes the previous curve. Save the JSON-compatible curves with the model release and restore with `load_percentile_references(curves)`. In-memory predictors require a unique checkpoint identifier for export. Missing or mismatched references yield `unavailable`.
