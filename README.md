# Presto

One shared 6-stage causal observation model (`Presto` / `PrestoConfig`, `model_version="9.0"`) for MHC
class-I/class-II affinity, stability, processing, presentation, mass-spectrometry
physics, and TCR/NK recognition, trained directly on a verified Hitlist v2 release.

## Install and quickstart (Hitlist v20+, schema 12)

Requires Python 3.11 or newer.

```bash
python -m pip install -e '.[hitlist,dev]'
presto --help
presto train --help
python -c 'import presto; print(presto.__file__, presto.__version__)'
```

The PyPI name `presto` belongs to another project. Use this repository or its
GitHub release wheels.

Point Presto at a local Hitlist v20+ release directory (`manifest.json` + star-schema
Parquet tables, keeping canonical `TEST` sealed), run local preflight verification
first (zero compute launched), then train with one of the size presets
(`XS`, `S`, `M`, `L`, `XL`):

```bash
# 1. Verify Hitlist release checksums, split protection, and resolved config locally
presto train \
  --hitlist-export-dir /path/to/hitlist/v20 \
  --size-preset M \
  --steps 1000 \
  --comparison-panels none \
  --preflight

# 2. Train in-process (--backend local) or via Modal/runplz (--backend remote)
presto train \
  --hitlist-export-dir /path/to/hitlist/v20 \
  --run-name my_v20_run \
  --size-preset M \
  --steps 1000 \
  --seed 42 \
  --comparison-panels none \
  --backend local
```

Optional external historical comparison bundles (Part B proteome decoys, isolated
affinity/half-life/T-cell validation Parquets, cross-species panels) are separated
from the standalone Hitlist v20 contract via `--comparison-panels {none,auto,historical}`
(or a comma-separated subset). Checkpoints save the fully resolved `PrestoConfig`,
`TrainConfig`, continuation fingerprint, optimizer/EMA/scaler state, and exact
sampler cursors; resume with `--resume-from /path/to/last.pt` (verified continuation)
or `--warm-start-from /path/to/last.pt` (explicit weights-only warm start with EMA
reset).

### Python API (training config & inference)

Inference and programmatic configuration are Python-only APIs:

```python
from presto.models import Presto, PrestoConfig
from presto.training.train_config import TrainConfig
from presto.inference import PrestoPredictor

cfg = TrainConfig.preset("M", hitlist_export_dir="/path/to/hitlist/v20", steps=1000)
model = Presto(cfg.model)
predictor = PrestoPredictor.from_checkpoint("/path/to/last.pt")
```

## Architecture and documentation

- [Current workflow and interfaces](docs/current_workflow.md)
- [CLI reference](docs/cli.md)
- [Model and observation schema](docs/modular_model.md)
- [Assay modeling contract](docs/assay_modeling_contract.md)
- [Experiment workflow](experiments/EXPERIMENT_WORKFLOW.md)

Historical pre-V8 design notes and earlier corpus generations are retained under
`docs/` and `experiments/` for provenance and explicitly labeled as archival.

## Development

```bash
./lint.sh
./test.sh
python -m build
python scripts/check_wheel.py dist/*.whl
mkdocs build --strict
```

Active runtime code belongs in `models/`, `data/`, `training/`, `inference/`,
`cli/`, and `scripts/`. Keep raw datasets, checkpoints, local build outputs, and
caches out of source commits.
