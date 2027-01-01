# Working on Presto

Use a feature branch and bump `__version__` in `__init__.py` in every PR, including
documentation changes. Before merging, verify the version, run `./lint.sh` and
`./test.sh`, verify the wheel and wait for both PR and push CI on the final
head. Follow [the release instructions](README.md#installation) after merge.
Publish the wheel and source archive from successful CI on the exact merged
commit to GitHub Releases with SHA-256 hashes and the commit ID. The PyPI
name `presto` belongs to a different project.

File a reproducible defect with the repository that owns it. Link the issue from
the downstream PR and prioritize the shared fix that unblocks other projects.

## Planning and lesson history

Use the [experiment workflow](experiments/EXPERIMENT_WORKFLOW.md) for research plans.
For software work, keep a routine fix, its reproducer and verification in the issue or PR. Before changing
a public contract, migrating data, coordinating dependent PRs or handing work off,
add an issue-titled section to `tasks/todo.md`. Record the owner, goal, dependencies,
approach, acceptance tests and next step. Update the last verified step as work proceeds.
Link the final PR and evidence. Revise the plan if an assumption fails.

Search `tasks/lessons.md` by component and symptom before starting. Create the file
on the first durable correction or recurring failure. Append a dated entry headed
`YYYY-MM-DD · component · symptom` with the cause, scope, new practice and a link
to the test, issue or run that supports it. Keep one-off choices in their PR.
Link a reversal both ways with “supersedes” and “superseded by” and preserve the
old reasoning. Use `git log -p -- tasks/lessons.md` to trace changes. Promote an
explicit standing preference or repeated lesson into this guide or a regression test.

## Writing for scientists

Write public names, help and examples for computational biologists and immunologists.
Use established terms and spell out unfamiliar abbreviations on first use. Prefer
`binding_affinity_nm` to `score` for an affinity in nanomolar units. Name the quantity,
unit and denominator. Avoid terse local abbreviations and analogies borrowed from physics.
Check scientific claims against the original paper, specification or curated record.
Cite the exact table, accession or version and explain any conflicting evidence.

Keep reusable behavior in small public Python functions with NumPy-style docstrings.
Let the CLI parse arguments and call the same API with the same defaults. Reuse
existing library functions. Use module loggers, give actionable errors for invalid
inputs and test observable behavior with plain pytest functions, small realistic
fixtures and a regression case for each bug.

## Local checks

On a laptop, run one heavy suite at a time. Check available memory and existing
workers first. Use `TEST_SH_MAX=1 ./test.sh` under load. Keep the wrapper's memory
and load checks enabled and avoid unbounded `pytest -n auto`.

## Experimental Design & Scientific Rigor

Follow frontier ML research discipline for every model/training campaign (full guide in `experiments/EXPERIMENT_WORKFLOW.md`):

1. **Forensics First**: Before launching a GPU sweep, run CPU per-allele / per-length / per-assay error forensics on the current best checkpoint so every new arm targets a verified failure mode.
2. **Strict Single-Factor Ablations**: Freeze an anchor arm and vary **exactly one factor per arm**; never bundle multiple untested flags into one run (positive and negative effects cancel and obscure attribution). Synthesize only proven single-factor winners.
3. **Three-Tier Compute Budgeting (`Fast` → `Detailed` → `Hero`)**:
   - **Tier 1 — Fast Screen:** Screen single-factor ideas at compact scale (`M` ~`8–11M`, `1,000–1,500` steps, `~2–3h`, `~$5–$8/arm`) and kill clear losers early.
   - **Tier 2 — Detailed Validation:** Validate Tier-1 winners, late-stage convergence crossovers (e.g. post-1,500 interference/annealing), and synthesis interactions at mid-scale (`M`/`L18M`, `2,500–3,500` steps, `~6–9h`, `~$14–$22/arm`) with full `1:999` + per-example `.npz` dumps and paired bootstrap 95% CIs.
   - **Tier 3 — Hero Candidate:** Reserve full-scale release-candidate training (`L18M–30M+`, `5,000–10,000` steps, `~$30–$65/run`, `2–3` seeds) strictly for proven Tier-2 winners.
4. **Anti-Noise Statistical Rigor**: Never select winners from a single noisy checkpoint on small strata. Report last-3-eval rolling median/EMA, save per-example validation prediction dumps (`.npz`/`.parquet`) for paired bootstrap 95% CIs, confirm final hero candidates across `2–3` seeds, and report `% SoTA` alongside pinned dated references.
5. **Spot Auto-Resume & Zero Stray VMs**: Any Spot GPU sweep must sync checkpoints every eval interval, support idempotent `--auto-resume` from persistent storage, and enforce `--instance-termination-action=DELETE` + max-run-duration caps.
6. **Automated Ledgers & Reports**: Generate campaign CSV/Parquet ledgers, matched-step/matched-dollar learning curves, and PDF/Markdown summaries directly from `val_trajectory.jsonl` / prediction dumps rather than manual chat transcription.
7. **Generalization Hygiene**: Keep canonical `TEST` strictly sealed (`test_accessed = False`) during model search; hold out unseen studies/labs/species; forbid `run_id` tables, runtime provenance enrichment, and inference sidecars in standalone generalizing models.

## Experiment Registry

When running any experiment, benchmark, sweep, ablation, training comparison, or runtime study:

1. **Use the canonical registry**
   - Every experiment must be registered under `experiments/`
   - Do not rely on thread context, `modal_runs/`, or ad hoc notes as the primary record
   - `experiments/experiment_log.md` is the single canonical registry for completed or materially informative experiment families
   - Before running or extending experiments, read `experiments/EXPERIMENT_WORKFLOW.md`

2. **Create one experiment directory**
   - Directory format:
     - `experiments/YYYY-MM-DD_HHMM_agent_slug`
   - `agent` must identify who ran it in a tool-agnostic way, e.g.:
     - `codex`
     - `claude`
     - `neon` (Antigravity)
     - `codex_claude`
   - `slug` should describe the experiment family briefly

3. **Required contents**
   - Each experiment directory must contain at least:
     - `README.md`
     - `reproduce/launch.sh`
     - `reproduce/launch.json`
     - copied or generated summary tables/JSON for the experiment
     - per-example validation/test prediction dumps for eval experiments, unless the README explicitly justifies why a test split was not used
     - links or paths to raw artifacts in `modal_runs/`, `artifacts/`, or elsewhere
   - Large raw outputs may remain outside `experiments/`, but the experiment directory must point to them explicitly
   - Prefer also keeping `reproduce/source/` with a snapshot of the launcher script used for the experiment

4. **Required metadata**
   - Every experiment entry must record:
     - agent/model responsible
     - reproducibility bundle location and non-default environment overrides
     - git commit hash and dirty status
     - exact dataset and curation contract
     - pretraining and training parameters
     - tested conditions / variants
     - runtime metrics
     - evaluation metrics
     - takeaway / decision
     - artifact paths
   - For predictive eval experiments, use validation for selection. Evaluate a sealed test split once after freezing the decision and report it separately. At minimum, preserve enough information to recompute:
     - overall validation/test loss
     - exact-value regression metrics for the relevant primary assay family, including:
       - Spearman
       - Pearson
       - RMSE in the target space and/or `log10(nM)` where relevant
     - thresholded binding metrics for a biologically meaningful cutoff such as `<=500 nM`, including:
       - accuracy
       - balanced accuracy
       - precision
       - recall
       - F1
       - AUROC
       - AUPRC
   - If a test split is intentionally not used, the experiment README and canonical log entry must say so explicitly and explain why.

5. **Required post-run closure**
   - A launched experiment is not complete just because the Modal apps stopped
   - Every finished eval/benchmark/sweep must be closed out by:
     - extracting all available metrics from logs, summaries, and artifacts
     - copying or generating all available summary tables/JSON into the experiment directory
     - adding plots when they materially help interpret the results
     - updating the experiment directory `README.md`
     - updating `experiments/experiment_log.md`
   - The writeup must preserve:
     - reproducibility bundle and the exact launch command/env used
     - dataset/curation details
     - pretraining/training details
     - synthetic-data contract
     - loss terms and weights
     - assay-label -> output mapping
     - per-example validation/test prediction dumps or an explicit reason they were not produced
     - held-out validation/test metrics, not just probe summaries or aggregate loss
     - tested conditions with explicit condition descriptions
     - within-experiment comparisons
     - contextual conclusions relative to earlier experiments when relevant

6. **Update the unified logs**
   - Add or update entries in:
     - `experiments/experiment_log.md`
   - The markdown log is the canonical registry
   - If machine-readable summaries are needed later, generate them from experiment directories; do not hand-maintain a parallel registry

7. **Future-first behavior**
   - New launchers, sweep scripts, and experiment runners should write their summaries into the corresponding `experiments/` directory by default
   - New launchers should also freeze their invocation in the experiment directory by default so that later agents can rerun the exact same family without relying on current defaults
   - Backfilling existing experiments is acceptable, but new experiments should not require backfill to appear in the canonical registry

8. **Cross-agent compatibility**
   - These rules apply equally to Codex, Claude, Neon, or any other agent/model working in this repo
   - If multiple agents contribute to one experiment family, record that explicitly in the experiment metadata

9. **Required markdown format**
   - The experiment log should follow the richer narrative/table style already used in `experiments/experiment_log.md`
   - Each experiment entry must include:
     - title / experiment id
     - date
     - agent/model
     - experiment directory link
     - exact dataset and curation contract
      - training/pretraining contract
      - assay families used/excluded and qualifier/censor policy
      - synthetic-data contract, if any
      - loss terms and weights
      - assay-label -> output mapping
      - requested Modal GPU and actual observed GPU/memory when run on Modal
      - held-out validation metrics and, at final evaluation, test metrics
      - a table or bullet list of tested conditions with metrics
      - winner / preferred condition
      - takeaway
   - Each experiment directory `README.md` should contain enough technical detail that another agent can rerun or extend the experiment without thread context

10. **Modal GPU guidance**
   - Do not leave Modal GPU selection implicit when an experiment is performance- or memory-sensitive
   - Default to `PRESTO_MODAL_GPU=H100!` for Modal experiments unless the experiment explicitly requires a different hardware baseline
   - Treat `A100` as a historical-comparison exception, not the default
   - Use `H200` only intentionally and treat it as a different hardware contract from `H100!`
   - Every Modal experiment entry must record:
     - requested GPU string
     - actual observed GPU memory / hardware evidence from logs if available
   - Do not compare A100, H100!, and H200 runs as if they were the same contract without saying so explicitly

11. **Per-agent working area**
   - Neon (Antigravity) always files its plans under `experiments/agents/neon/plans/`,
     even when it reads `CLAUDE.md` or continues Claude's work. Link the earlier plan.
     See [agent coordination](experiments/AGENT_COORDINATION.md) before a handoff.
   - Use:
     - `experiments/agents/codex/ideas.md`
     - `experiments/agents/codex/todo.md`
     - `experiments/agents/codex/plans/`
     - `experiments/agents/claude/ideas.md`
     - `experiments/agents/claude/todo.md`
     - `experiments/agents/claude/plans/`
     - `experiments/agents/neon/ideas.md`
     - `experiments/agents/neon/todo.md`
     - `experiments/agents/neon/plans/`
   - `ideas.md` is for rough brainstorms
   - `todo.md` is for coarse-grained experimental backlog
   - `plans/` is for detailed experiment specs before launch
   - Completed results still belong in timestamped top-level experiment directories and `experiment_log.md`
