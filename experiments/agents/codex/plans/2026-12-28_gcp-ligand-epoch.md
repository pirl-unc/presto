# G1 full ligand epoch after the G3 comparison

28 December 2026 · Codex · [Learning and packaging findings](../../2026-12-28_0907_codex_longer-register-comparison/HANDOFF.md)

## Ordering and scope

Finish the ongoing 3,000-step G3 comparison on Modal first. The only approved Modal work is the existing serial pair. No resubmission. Existing local collection runs every five minutes while the Mac is available. Check the actual function state and final result, not a timestamp or a stale progress row. Finish matched structural and IC50 scoring and regenerate the report before switching providers. Respect later user changes.

For the separate requested one-epoch training run use GCP project lccc-rubinsteyn-vincent-labs, at most one GPU, with a hard cumulative $100 ceiling for all GCP attempts and associated costs. Use a new dedicated experiment directory, persistent checkpoints and a single launch receipt. Verify spending, active jobs and storage before a retry. No parallel replicas or duplicate launch. Do not change the other agent's Wave J runs, working files, branches or checkpoint paths. Keep TEST and blind cohorts sealed. No GCP expense before the agreed condition.

## Controls and preparation

The 3,000-step comparison exposed two missing training signals. Retain the full 256-wide four-layer G1 control and separate MS path. Include the versioned protein catalog as a runtime dependency. Normalize unambiguous detector and mechanism synonyms upstream and preserve ambiguous combined optical observations explicitly. Verify source-to-minibatch-to-head coverage on a small representative batch and inspect actual optimizer changes. Label this a corrected training baseline. Do not attribute improvements against the flawed bundle to one architecture change. Preserve the unmodified source and launch receipt of the old comparison.

Before implementation, consult the study workflow and lessons. Pin the current clean training source, allowlist the package and verify the v16 release manifest (original SHA-256 b26248bc6db889bd5838160f109083b7fe5eeb89b689ce06423a936ee63414ca). Verify release identity before staging. Use the previous CPU affinity replay, checkpoint audit, structural and flank diagnostics to inform the choice of control. Preserve all assay coverages, uncertainty and controls in the record.

## Exact coverage and budget

An epoch means each eligible training row of both MHC ligand pools once as a primary observation, including the last partial batch. The original snapshot has 2,157,332 Class I and 885,043 Class II rows. Use seeded without-replacement traversal with a deterministic order and a persistent cursor. Account for exclusions before setting the final denominator. No class warmup or stratification may remove eligible rows. The rest of the multitask streams can cycle. Count all requested and realized uniform, same-protein and hard comparisons separately, using the agreed full 10:1 G1 control (6 + 2 + 2), and account for the other eligible negative types. Keep measured negatives distinct from synthetic ones. Document collisions, fallback sources, protected exclusions, incomplete bags and actual auxiliary cadence. Require row conservation after restart or backoff. Validate counts first on a toy pool without using any held-out labels. Review c2a2dbe4 for the earlier coverage checker.

Enforce an independent server lifetime and cost cap based on live regional prices, plus storage and safety margin. Use private isolated staging, no credentials in the bundle, durable sync and automatic termination. Require persistent checkpoint and sampler state, automatic resume and automatic VM deletion on preemption for Spot. Test idempotence and skip duplicate attempts. If GCP cannot safely fit the cost ceiling, report the blocker and measurements. The one-hour target remains unproven. Prefer measured throughput, time to exact coverage and cost over estimates. Do not change dimensions or reduce negative counts to satisfy the target.

## Report

Save the launch receipt, effective configuration, per-stream coverage, negative counts, wall and device timings, observed GPU memory, billing evidence, EMA validation curves, validation predictions, external comparisons and tests under the canonical experiment registry. Regenerate the PDF with final matched-step and full-epoch measurements. State validation uncertainty and the single-seed limitations. Confirm teardown and preserve only intended checkpoints.

## Implementation and verification at 20:35 EST

The pair finished at 3,000. Keep G1. Its paired IC50 differences against G3 are inconclusive and it held up better under synthetic flank extensions. Start from b15c0aa0 including the other agent's 5ea89333 optical and radiometric alias fix. Keep Wave K untouched. Replay all archived descriptor combinations through the shipped Arrow path, test live detector and context updates, stage a verified source archive with the runtime catalogs and reject their absence. Guard old checkpoint loading. Run a deterministic full G1 control on v16, a fresh private output prefix, with explicit uniform, same-source and mined negatives on each eligible typed positive and normal controls for the remaining streams. Preserve row identity and restore the exact cursor. Commit only after successful optimization. Run the authorized epoch in the approved project using a bounded, automatically deleted VM. Check routing, artifacts, independent dose of each training task, costs and storage after execution. Store only metrics and receipts in Git.

## First GCP attempt and recovery

The 20:52 EST worker identified PyTorch 2.9.1+cu129 but failed before step 1 because Ubuntu marked its system Python as externally managed. Keep the original model, optimizer, validation files and source package. Switch dependency installation to a disposable virtual environment inheriting system PyTorch. Confirm the prior worker and boot disk are gone. Reserve 15 minutes for attempt 1 and overhead, bound attempt 2 to 11 h 45 min and retain the same one-GPU restriction. Require a fresh atomic retry receipt. Check the shutdown outcome in GCE after any exit.

## Integration check after deac8ac0

The concurrent monitoring patch reports coverage using auxiliary stratified samplers. Exact mode bypasses these, which would leave two misleading zero totals. Report the two exact cursors in the new summary when enabled. Confirm zero, partial, resumed and full counts in the existing deterministic traversal test. The frozen 3ac6b115 package already emits its own coverage file and has no second summary to correct.

## Offline dependency recovery

The second attempt loaded CUDA PyTorch in the virtual environment but could not resolve PyPI on the private training subnet. Preserve private networking and the current application bundle. Cache CPython 3.12 Linux wheels using pip download, verify the public mhcseqs catalog against its published release manifest and stage a hashed dependency tar. Require an offline dependency-resolution check before allocation. Use no external VM package downloads. Retry only after confirming cleanup and allocate at most 11 h 30 min with a cumulative half-hour reserve for previous setup.

## Startup projection consistency

The live startup table still prints the historical 574/431 allocation before the exact override. Compute both the allocation and the coverage summary from the shared integer cursor in the branch. Prove the 2,972-step totals and the 71-row partial batch agree. Keep the ongoing training job on its pinned weights and plan. Its per-step log and journal supersede the generic projection.

## Compile check before reloading pools

Attempt three verified the release counts, coverage permutation and 1,024 typed positives, but Triton failed to compile its CUDA helper because the DLVM omits Python.h. Confirm the failed instance and disk were removed. Extract Ubuntu Noble libpython3.12-dev 3.12.3-1 locally on the next VM, with SHA-256 verified against the official repository. Check a compiled BF16 CUDA forward/backward before loading pools. Keep the same training package and GPU. Charge the approximately 11-minute setup to the existing allowance and reserve at least 45 minutes of the initial 12-hour budget for prior attempts and overhead.

## 21:52 EST · Replace the attention backend after measuring stalls

Attempt four cannot fit in the allowance. All 192 native NVRTC samples (of 220 active samples) are cuDNN attention plan builds, 84 forward and 108 backward. Test the same dynamic shapes with cuDNN SDPA disabled and all other backends left available. Keep the application archive, dataset, precision, steps, class quotas, negatives and optimizer unchanged. Preserve attempt four's diagnostics and discard its incomplete traversal since no durable checkpoint exists. Confirm the old VM and disk are gone before reserving 10.5 hours maximum for attempt five. Use an explicit cache directory on the private VM. Check forward and backward against a math reference, verify actual flash dispatch for an eligible shape, and emit periodic progress from the durable row journal. Require a measured post-warmup rate that fits the remaining allowance. Record timing with the first compilation separated and compare equivalent step ranges.

## Portable runner change

Expose the preflighted backend adjustment as an opt-in --disable-cudnn-sdpa on both runner entry points. Leave all original backends untouched by default. Read and restore only the cuDNN attention switch, including on training errors, around the training/validation loop. Preserve old run identities, adding a distinct field only for opt-in runs. Exercise both initial states and cleanup after an exception. Use the unchanged frozen application bundle for GCP with the equivalent process-level switch applied at startup.

## Checkpoint readout

Use the archived validation-only IC50 records and the pinned reference predictions from the matched G1/G3 campaign. Verify the panel digest, row order, class, detector, target and external Spearman values before accepting any comparison. At each available post-eval snapshot, confirm EMA predictions reproduce the trainer to within 0.002 Spearman and save aligned raw predictions, absolute metrics, detector and allele strata and paired I/L-cluster bootstrap intervals (4,000 draws). Check raw context and detector parameter movement across checkpoints. Distinguish nonzero weights from improvement in held-out predictions. Preserve TEST and UNC NUT embargo.

## 22:11 EST · Memory pressure handling

Attempts four and five reported identical behavior at step 6. At 73.6 of 79.2 GiB, the controller lowered the shared-bank checkpoint bypass allowance from 65,536 to 49,152. This workload has no shared-bank backward pass. The subsequent main batch exhausted memory. Give workloads without that pass a zero initial checkpoint bypass allowance. Keep explicit bank mode at the same tuned values. Reproduce the 14,848-row ceiling and measured pressure with a synthetic H100 hardware profile, and verify that the next update lowers the active row ceiling only for the non-bank workload. Do not restart or modify the live job.

## Reporting the GCP run

Record training losses and recorded update durations separately from validation. Compare assay and canonical predictions on the exact matched panel, with bootstrap uncertainty for external differences and per-detector strata. Show how the operational readouts and perturbation metrics change. Keep the closed G1/G3 Modal report intact. Generate a separate GCP PDF from the saved receipts, with the cumulative exposure audit and caveats. Confirm GPU and disk cleanup. Preserve all private model snapshots at their isolated storage location.

## 23:21 EST · Restore step 500 with CPU code generation available

Attempt five reached 557 optimizer updates. At the next new shape Inductor required C++ codegen. The interpreter header and GPU compile test passed but the image lacks a usable g++. Keep the same package, first 500 updates, checkpoint and primary cursor. Fetch Ubuntu Noble amd64 g++-13 and libstdc++ development packages by their official archive paths and validate against the same main index used for the Python headers. Extract in a private directory. Check both a real C++17 link/run and Inductor CPU + GPU forward/backward before loading pools. Require the exact post-validation step-500 tar by digest and refuse an empty restart. Exclude the uncheckpointed 57 updates from final coverage. The failed worker has been deleted. Limit the next VM to 9 hours including startup, reserving 3 hours cumulatively for all earlier attempts. No new hyperparameters.

## 23:29 EST · Capacity retry

GCE reported a stockout in us-central1-a. No VM started and no disk remained. Request one H100 in us-central1-b after checking both lists, with a 15-minute queue window. Keep the same 9-hour maximum, snapshot and code. The successful allocation will have its own start receipt. Do not label failed requests as instances.

The second zone returned the same capacity error with no GPU. Use a serial request in us-central1-c, then return to the previously successful us-central1-a if needed. Confirm no resources exist between attempts. Keep the nine-hour limit. Time in the queue has no active GPU. Record allocation and stockout receipts separately.

## 23:56 EST · Restore the OpenMP dynamic library

The new smoke test caught a toolchain packaging problem before loading the data. The C++ executable links but Inductor builds a shared object. The GCC development package symlink libgomp.so targets ../../../x86_64-linux-gnu/libgomp.so.1, absent under the private toolchain root. The linker fell back to the static archive and rejected a thread-local relocation. Include the matching Ubuntu libgomp1 package and check that the shared object resolves before launching. Keep the original model, checkpoint, and runtime choices. The next request is restricted to 8 h 45 min, reserving another 15 minutes for this setup attempt.

## Dec 29 01:07 EST · Class II provenance and alignment audit

Compare the frozen GCP release, not today's mutable v16 directory, to the pinned public NetMHCIIpan 4.3 training archive. Count affinity partitions separately from EL positives and negatives. Filter Presto by train sample IDs before reading assay rows. Report distinct peptide/allele and same-label overlap separately from dataset provenance or peptide-only overlap. Audit nM inversion, qualifiers and detector grouping. On the 1,170 canonical validation observations independently compare their raw fields, MHC class and paired groove sequences to the catalog and reference proteins. Estimate overlap with the external model's public training partition and partition apparent performance by exposure and assay. Examine affinity prediction, placement confidence and placement stability across frozen checkpoints with allele and peptide controls. Compare Wave K fairly, distinguishing steps, training volume and benchmark denominators. This is read-only CPU forensics. No new GPU trials or access to sealed TEST or NUT.

### Dec 29 01:26 EST · Verify split accounting

Use the frozen v16 release (schema 8) for the actual training replay and Hitlist 2.230.0 (schema 9) separately to audit current coverage. Use only the label-free protection index, pre-split source provenance and positive public archive counts, and training and validation inputs. Count first-match and exclusive exclusion reasons. Match the active Class II training inputs on peptide plus both groove sequences. On schema 9 verify exact and censored denominators and absence of the external public pairs. Report both the complete external-filtered set and the subset excluding training peptides. Treat wider exposure as exploratory and retain all training protections in this run. Report distinct public EL identities conservatively across all classes and compare after I/L collapse. File confirmed ingestion or provenance gaps upstream with aggregate data only. Preserve per-example CPU replays without peptide strings. No new compute allocation.

### Dec 29 01:31 EST · Local NetMHCIIpan comparison on schema 9

Use the installed 4.3 executable in BA mode on exact externally filtered validation rows. Apply the same sequence-length, single-pair, supported-allele and chemical-identity eligibility filters to both predictors. Verify row alignment, explicitly count exclusions and separately report IC50 only and all quantitative measurements. Compare rank with 4,000 paired peptide-cluster bootstrap draws. Report within-allele and within-peptide rank, external overlap and the nested subset with no nine-residue substring in the active Class II quantitative affinity pool. Do not infer structural truth from either predictor or complete independence from other assay types. No external transfers.

### Dec 29 01:34 EST · Symmetry check

In addition to the predeclared subsets, require absence of all exact contiguous nine-residue substrings from *both* quantitative BA catalogs for an IC50-only sensitivity analysis. Re-score the canonical benchmark with the same local binary as a positive control and compare ranks to the frozen external matrix. Keep counts and intervals for both filters. Report the number of independent studies and within-allele rank separately from pooled rank.

### Dec 29 03:31 EST · Shared branch integration tests

The run is frozen and independent of this change. The shared branch after Wave L added a per-allele panel and a running ERAP baseline. Four tests fail because the generic ensemble reducer receives a structured list. Compute allele predictions from aligned ensemble tensors, reuse the same decoding logic for single and ensemble panels, recompute the two winning indices, entropy and combined affinity, and preserve total variance. Guard allele order and aggregation mode compatibility. Exercise single and multiple restrictions, reversed member order and both nonlinear aggregation modes. A fifth test compares two training passes on one mutable model. Verify whether changing ERAP moving averages explains the discrepancy by running the two paths on identical initial state and comparing buffers, outputs and gradients. Preserve existing tolerances and actual training updates. Check affected tests, whole test suite and lint before committing. No checkpoint changes on GCP.
