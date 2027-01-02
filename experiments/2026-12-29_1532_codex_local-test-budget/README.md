# Local test resource profile

29 December 2026 · Codex (GPT-6) · [Plan](../agents/codex/plans/2026-12-29_local-test-budget.md) · [Commands and pytest receipts](reproduce/launch.json) · [Summary](results/summary.json)

The final single-worker run passed **1,352 tests in 339.92 s**. The original run passed 1,338 in 420.02 s. The final version includes every original node ID and 14 new tests. The pytest process reached 1.89 GiB peak resident memory, down from 9.32 GiB. This measures RSS in the parent process. Separate processes, native allocator reservations, compression, swap and other users of the Mac can change actual memory pressure.

| Local condition | Tests passed | Wall seconds | Peak RSS (MiB) | Median 1-minute host load |
|---|---:|---:|---:|---:|
| [Original](results/baseline.csv) | 1,338 | 420.02 | 9,546 | 30.35 |
| [Narrow inputs, smaller resume fixtures](results/after.csv) | 1,350 | 244.87 | 4,698 | 10.86 |
| [Final, also partitioned](results/partitioned.csv) | 1,352 | 339.92 | 1,935 | 26.44 |

The middle run had unusually little contention. The baseline and final runs were both heavily loaded, though the final run had somewhat lower load. With collection and session setup excluded, the 1,338 matched cases took 414.44 and 327.34 s. The two live checks took 43.33 and 24.37 s. The 85 cases across four modules that use the checkpoint fixtures took 100.33 and 62.00 s. The other 1,251 tests also sped up by 11%. Treat these as observed times on a shared laptop. They cannot isolate the causal speedup or predict parallel throughput.

## What changed

* The test launcher chooses concurrency once per invocation. Available CPUs respect process affinity. Reserve two CPUs on machines with at least four and one on smaller machines. Deduct the one-minute load rounded up, with a floor of one. Apply RAM and macOS swap limits, worker overrides and xdist availability. Positive TEST_SH_MAX is a hard cap. The default is four. Numerical libraries default to one thread per worker unless the caller pins them. The same probe applies to local auto budgets when requested. No thread pool is resized during a running test.
* Live tests still pass the full relevant v15 training and v16 validation splits through the production loader. Arrow projects only required columns and divides the fact tables into six temporary partitions. Whole bulk samples stay together for integrity checks. Whole v16 studies stay together for deduplication. Each shard sees every sample in its split for protocol normalization and MHC fallback. The chemistry assertion now checks the actual normalization receipt field. Temporary files are removed on exit.
* [One partition](results/projection-1.json) and [six partitions](results/projection-6.json) gave identical counts for every routed stream. Examples include 2,048,019 digests, 209,132 MAPP, 78,963 MS1, 779,695 RT and 558,387 IM rows. Peak RSS in these separate fresh processes was 3,045 and 1,777 MiB. They took 19.98 and 19.81 s combined across both releases.
* Repeated schedule, recovery and selection checks use 32-wide checkpoints with 64-wide feed-forward layers. The two-layer, four-head architecture, dropout, interruption schedules, exact equality checks and full-size reference trace remain. No new skips or reduced test selection.

## Reproduce

The 10-core, 32 GiB Mac used a dirty shared tree based on 1fd75acb23950042921b09c75b6cbd3d390bf4bb and the shared Python environment. Other work in progress may affect test discovery. Use the baseline revision for the original launcher and tests, and this patch for the final condition. The intermediate run is a development measurement before partitioning and two additional checks. From the repo root with the appropriate release directories installed, run the following commands, choosing new result names for replay. The launcher refuses to overwrite existing CSV files.

```bash
d=experiments/2026-12-29_1532_codex_local-test-budget
nice -n 12 bash "$d/reproduce/launch.sh" replay
nice -n 12 python "$d/reproduce/check_projection.py" 1
nice -n 12 python "$d/reproduce/check_projection.py" 6
python "$d/reproduce/summary.py"
```

The plugin records setup through teardown per test. The summary pairs node IDs in the archived files. All three runs had 27 warnings. One worker and one numerical thread were pinned in all conditions to keep the comparison serial. Simulated probes cover idle and busy hosts, missing load, affinity, explicit budgets, worker caps and native thread overrides. The shared checkout passed Ruff lint but initially failed its format gate in three concurrently edited files. The full lint script passed on the tracked Python tree with this patch applied in isolation.

This is a local test infrastructure study. There is no predictive evaluation, model selection, biological training campaign, external GPU, synthetic-data change, new loss or TEST access. The live tests require installed releases and use their existing skip policy. No validation predictions are produced.
