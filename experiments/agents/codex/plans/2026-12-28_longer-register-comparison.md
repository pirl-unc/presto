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
