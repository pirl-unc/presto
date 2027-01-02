# Local script cleanup

28 December 2026 · Codex (GPT-6)

The active Presto checkout had 832 Ruff findings in 15 untracked scripts. Running the same Ruff configuration over the saved originals reproduced 828 overlong lines, three unused loop variables and one unused local variable. No scripts were deleted. The local `scripts/refresh_reporting.sh` still calls the experiment ledger, historical catalog, plotting, publication report and site builders. Several other tools are invoked directly for individual analyses. Repository references alone cannot establish which private commands have been retired.

## What changed

| Area | Original Ruff findings | Maintenance |
|---|---:|---|
| Site and four LaTeX builders | 465 | Moved literal HTML and LaTeX to `scripts/report_templates/`. Kept argument handling, substitutions and output paths in the existing scripts. |
| Six plotters | 283 | Wrapped long labels and expressions, fixed unused variables and narrowed optional values. |
| Historical catalog and experiment ledger | 71 | Wrapped long literals and expressions. |
| Full-panel evaluation and KO probes | 13 | Reformatted code and narrowed optional values. |

The benchmark manifest and baseline comparison also needed type annotations or more precise container types. The local Wave J diagnostic now uses the trainer's existing `backward_v8_loss` for its five backward calls. Without a scaler this calls the same loss method. No profiling job was launched. The tracked `lint.sh` exposes an editable Hitlist package to ty via the temporary import root when the Python interpreter finds it through an import hook. The lint rules and checked paths are unchanged.

## Verification and handoff

- The ordinary `./lint.sh` passed Ruff, format verification across 2,076 files and ty with warnings treated as errors. The first serial `./test.sh -q --tb=short` run passed 1,265 tests with 27 warnings. All 21 inventoried local Python scripts compiled.
- Compared the old and new site template and the rendered LaTeX from each of four builders byte for byte. The publication check used an empty synthetic ledger and no latest summary. Six read-only help invocations succeeded for the site, autoresearch, publication, ledger, historical catalog and ledger plotting commands. Publishing, full report regeneration and live profiling were outside these checks.
- Eighteen existing Python files changed locally. They and the five new template files remain untracked, preserving the status of the user's historical materials. Keep the templates with their builders. A separate local patch was checked against the original copies with `git apply --check`. The patch and originals are in the temporary directory `/private/tmp/presto-49e-script-backup/` on this machine. The repository commit omits the contents of these private files.
