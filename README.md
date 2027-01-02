# Presto

One shared 6-stage causal observation model (`Presto` / `PrestoConfig`, `model_version="9.0"`) for MHC
class-I/class-II affinity, stability, processing, presentation, mass-spectrometry
physics, and TCR/NK recognition, trained directly on a verified Hitlist v2 release.

## Installation

Presto 0.2.0 requires Python 3.11 or newer. Use the wheel and its SHA-256
checksum from [GitHub Releases](https://github.com/pirl-unc/presto/releases).
The PyPI name `presto` belongs to a different project. The wheel includes the
software and packaged resources. Training data and checkpoint weights are separate.
For checkpoint reports, supply the pinned validation reference file with
`--sota-json` to `scripts/eval_v16_disjoint_checkpoints.py`. Averages require
all reference values for the corresponding panel set.

For development with Hitlist v20+ (schema 12), install from this checkout.
The requirements file pins the public Hitlist source revision while the required
version is unavailable on PyPI.

```bash
python -m pip install -r requirements-ci.txt -e '.[hitlist,dev]'
presto --help
presto train --help
python -c 'import presto; print(presto.__file__, presto.__version__)'
```

### Upgrading from 0.1.x

Presto 0.2.0 raises the minimum Python version from 3.9 to 3.11.
The model API version remains 9.0. The legacy `presto.models.pmhc`,
`presto.models.heads` and `presto.models.affinity` modules have been removed.
Review any direct imports before upgrading. The current public interface
exposes `Presto` and `PrestoConfig` from `presto.models`.

Historical validation summaries preserve the scores originally reported.
A sealed test split alone cannot establish separation from training. Check
the underlying observation identities and sample counts before interpreting
a result as performance on unseen pairs.

### Publishing a release

Bump `__version__` in `__init__.py` on the feature branch. Verify the version,
lint, tests, and installed wheel. Wait for the pull request and feature push
checks on the final head before merging. After a successful merged-main CI run,
publish its exact wheel and source distribution to GitHub Releases. Include
both SHA-256 checksums and the full merged commit ID in the release notes.

## Quickstart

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
sampler state. Use `--resume-from /path/to/last.pt` to continue the same run
with the original `--steps` budget. The budget determines the training schedule
and run ID. To change it, use `--warm-start-from /path/to/last.pt` to start a
new schedule with the saved weights and a fresh optimizer and EMA.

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
