# Current model and workflow (Presto V9 / Hitlist v20)

## One supported runtime

| Responsibility | Canonical implementation |
| --- | --- |
| Model & 6-stage config | `presto.models.PrestoV8`, `PrestoConfig` (`models/v8_config.py`) |
| Authoritative training config | `presto.training.train_config.TrainConfig` |
| Local preflight & verification | `presto.training.preflight.preflight_hitlist_v2_run` |
| Typed observations | `presto.data.modular.Observation` |
| Hitlist v20 star-schema loader | `data/hitlist_v2_loader.py` + `data/hitlist_v2_cache.py` |
| Batch recipe & step allocator | `data/batch_recipe.py` + `training/runner_allocation.py` |
| Training step & checkpoints | `training/v8_step.py`, `training/runner_checkpoints.py`, `scripts/runplz_presto_v6.py` |
| Public prediction (Python API) | `presto.inference.PrestoV9Predictor` (`inference/v9_unified.py`) |
| Installed CLI | `presto train` (with `--help`, `--preflight`, `--backend {auto,local,remote}`) |

> **Historical note:** Earlier `presto.shared.v7`, `training/modular_run.py`,
> `training/modular_evaluation.py`, and `evaluation/presentation.py` workflows have
> been retired. Historical experiment directories under `experiments/` remain
> preserved for provenance.

## 6-stage causal information flow

```text
Peptide + MHC sequences ── Stage 0: Shift-equivariant 1D RoPE SequenceEncoder
                                  │
                    Stage 1: Sliding soft-pocket binding & stability
                    (Class I closed-groove termini / Class II open registers)
                                  │
Peptide / source flanks ── Stage 2: Processing & ERAP kinetics
APC cell / perturbations ── Zero-at-WT sequence-grounded context modulator
                                  │
                    Stage 3: Register-preserving presentation & bag aggregation
                                  │
                    Stage 4: MS physics (RT, IM, flyability, DIA/DDA, lab digestion)
                    Stage 5: Core-relative TCR & NK recognition (Q5 detached)
```

## Minimal Hitlist v20 workflow

1. **Preflight locally** (verifies declared `manifest.json` files, Parquet row counts,
   SHA-256 checksums, split protection, and optional comparison panels; never touches
   canonical `TEST` and never launches compute):

```bash
presto train \
  --hitlist-export-dir /path/to/hitlist/v20 \
  --size-preset M \
  --steps 1000 \
  --comparison-panels none \
  --preflight
```

2. **Train** (same `TrainConfig` schema across Python, CLI, local, and remote backends):

```bash
presto train \
  --hitlist-export-dir /path/to/hitlist/v20 \
  --run-name demo_v20 \
  --size-preset M \
  --steps 1000 \
  --seed 42 \
  --comparison-panels none \
  --backend local
```

3. **Checkpointing & continuation:**
   - `--resume-from /path/to/last.pt` verifies `run_id`, Hitlist `manifest.json` digest,
     effective embargo digest, `model_config`, and `train_config` BEFORE loading any
     weights or appending logs, and restores optimizer, EMA, GradScaler, RNG, and exact
     committed sampler cursors (safe under `StepPrefetcher`).
   - `--warm-start-from /path/to/last.pt` performs an explicit weights-only warm start
     under a fresh `run_id` and resets EMA shadow weights to the loaded model with
     `updates = 0`.

## Python inference and evaluation

Inference and custom held-out evaluation are Python APIs:

```python
from presto.inference import PrestoV9Predictor

predictor = PrestoV9Predictor.from_checkpoint("/path/to/last.pt")
```

Canonical `TEST` stays strictly sealed (`test_accessed = False`) across all training
and development evaluation paths.
