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
