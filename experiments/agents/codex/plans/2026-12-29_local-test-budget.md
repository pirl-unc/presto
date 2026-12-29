# Adaptive CPU budget and cheaper tests

Codex · 2026-12-29 · [Evidence](../../2026-12-29_1532_codex_local-test-budget/README.md)

The shared 10-core, 32 GiB Mac had multiple test processes, 7.1 GiB swap, and a one-worker Presto suite measured by vmmap at 8.6 GiB peak footprint. That suite passed 1,338 tests in 400.95 seconds with one OMP/OpenBLAS/Accelerate thread. It lacks per-test timings. This experiment concerns local execution only. No scientific checkpoints, training data, TEST or GPU costs.

1. Profile the unchanged suite sequentially with one numerical thread and pytest per-test durations. Record process high-water RSS changes and the biggest time contributors using a lightweight plugin. Avoid a second concurrent suite. Distinguish RSS, which excludes swapped and compressed pages, from the earlier process footprint. Use the profile to identify fixtures to reduce.
2. Preserve test.sh and its existing controls. Compute a budget at process start from usable CPUs, 1-minute load and an OS reserve, then intersect the existing memory and swap limits. Choose one worker when overloaded. Bound numerical pools to prevent nested MKL, Accelerate, BLAS and Torch parallelism, respecting explicit values. A missing load probe must fall back to reserve-based behavior. Expose the decision to developers and test it with fake busy/idle hosts. Keep active G1 and cloud contracts fixed. Avoid changing thread counts underneath a numerical operation. Reuse the policy for local auto-configured resources where compatible with exact resume.
3. For confirmed hotspots, shrink incidental setup, isolate caches and remove duplicate work. Preserve assertions, exercised paths, coverage of large dimensions when relevant, and the deterministic seed. No new skips. Verify updated cases individually, replay the full suite serially, report timing, threads and memory with system-load caveats. Run lint, identify any concurrent checkout findings and log results in the registry.

### Follow-up on the first profile

Narrowing the Parquet projection preserved the live stream checks after restoring inherited sample mhc_ids. The first pass still reached 4.59 GiB before the v16 test. Try six deterministic partitions of the same projected input. Keep whole samples for bulk integrity checks and whole studies for v16 presence deduplication. Require exactly the same routing totals. Keep partitioning only if peak RSS improves without giving up the speed or coverage gains. Clean up temporary projections as soon as the test exits.
