# Register-aware presentation and the parallel assay panel

![Presto inputs, shared states, assay outputs and conditions](figures/register-presentation.svg)

Green cells are separate measurements or reported scores. Dashed arrows show which experimental conditions can change each readout. The violet cells are fitted reference transforms. Availability depends on the checkpoint and supplied inputs.

## One model for both MHC classes

Set `register_presentation=True` on a sliding `PrestoV8Config` to move pooling past cellular loading. The default remains early pooling. The option adds no parameters. It works with `sliding_softpocket_fixed`, `sliding_softpocket`, `sliding_xattn` and `sliding_bidirectional`. Encoders without corresponding per-register states reject this option.

Both MHC classes use the same candidate enumeration and share parameters. A register is a candidate interval within the ligand. Its peptide flanking residues (PFRs) are the parts of the ligand on either side of that interval. The source flanks are outside the ligand in its parent protein. Only the latter describe the cleavage junctions. A groove may favor the full ligand or a shorter interval with PFRs. Nothing here imposes a class-specific fraction of overhangs. The current span policy gives peptides of eight residues or fewer only their full span.

The binding encoder scores each placement once per unique peptide–groove pair. The intrinsic distribution and pooled binding state feed affinity and stability readouts as before. For presentation, the new path evaluates the shared nonlinear loading layers on each placement, using that observation's APC context, processing state, MHC and delivery. The existing processing gate and bypass for supplied peptides are preserved.

For intrinsic weights `w` and per-register loading adjustments `d`, each allele receives

```text
loading contribution = log(sum(w * exp(d))) - log(sum(w))
presentation logit   = existing physical score + loading contribution
presentation weights = softmax(log(w) + d)
```

The calculation uses segmented log-sum-exp. A constant adjustment shifts total presentation by that amount while preserving register proportions. Zero adjustment gives zero change for any number of placements. The physical affinity and processing terms enter once. Normalized contributions pool the presentation state and summarize the existing log-variance estimates. These weights describe each register’s contribution to the model score. Occupancies would require independent experimental validation.

Allele pooling follows register pooling. A repeated pair can have different presentation weights in two cellular contexts. The recognition path still consumes pooled states, honors `detach_q5_upstream`, and uses supply for endogenous responses. There is no new DM-specific parameter, per-register TCR docking or explicit half-life input into presentation. The register gradients can come from ordinary presentation losses without structural labels. This alone cannot establish structural accuracy, learning speed or parity across classes.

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
| `qualitative_binding` | Binding class logit |
| `kon` | Association rate, log10 inverse molar seconds |
| `koff` | Dissociation rate, log10 inverse seconds |
| `half_life` | Complex stability, log10 minutes |
| `td50` | Thermal dissociation readout, degrees Celsius |
| `tm` | Melting temperature, unavailable pending verified supervision |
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

The runner records three independent options in its run identity. Test each against a matched control.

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
