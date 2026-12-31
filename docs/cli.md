# CLI

The installed `presto` CLI exposes one authoritative training command backed directly
by `presto.training.train_config.TrainConfig`.

## Supported commands

```bash
presto --version
presto --help
presto train --help
```

### Local preflight (zero compute launched)

Verify a Hitlist v20+ release (`manifest.json` checksums & declared files), split
protection, and resolved model/training configuration locally:

```bash
presto train \
  --hitlist-export-dir /path/to/hitlist/v20 \
  --size-preset M \
  --steps 1000 \
  --comparison-panels none \
  --preflight
```

### Training

```bash
presto train \
  --hitlist-export-dir /path/to/hitlist/v20 \
  --run-name my_v20_run \
  --size-preset M \
  --steps 1000 \
  --seed 42 \
  --comparison-panels none \
  --backend local
```

Key options:
- `--size-preset {XS,S,M,L,XL}`: resolves through the single `PrestoConfig.preset()` factory.
- `--comparison-panels {none,auto,historical}` (or comma-separated subset such as
  `part_b,affinity`): separates standalone Hitlist v20 inputs from optional external
  historical comparison bundles.
- `--protected-embargo-file PATH`: optional label-free class-separated embargo sidecar
  (always enforced even when `--comparison-panels none`).
- `--backend {auto,local,remote}`: chooses in-process training (`local`) vs `runplz`/Modal
  dispatch (`remote`).
- `--resume-from PATH` / `--warm-start-from PATH`: verified full continuation vs explicit
  weights-only warm start.

Retired flags (such as `--q0-arch`, `--use-wave10-shards`, `--use-wave11-shards`,
`--balanced-wave11-phys`, `--manifest`, `--run-dir`) are rejected with an error before
any backend dispatch.

## Python-only operations

Model inference (`PrestoV9Predictor.from_checkpoint`) and custom offline benchmark
scoring are Python-only APIs; there are no `presto data`, `presto evaluate`, or
`presto predict` CLI subcommands. See [the current workflow](current_workflow.md).
