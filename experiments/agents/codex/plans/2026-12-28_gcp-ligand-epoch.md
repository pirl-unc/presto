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
