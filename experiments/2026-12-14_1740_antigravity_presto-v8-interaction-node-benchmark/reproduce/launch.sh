#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHONPATH=/tmp/ty_root_v6 /Users/iskander/code/shared-virtual-env/bin/python \
  "${ROOT}/scripts/bench_v8_interaction_nodes.py" \
  --steps 60 \
  --d-model 128 \
  --n-layers 2 \
  --lr 1.0e-3 \
  --seed 42 \
  --device mps \
  --out-dir "${ROOT}/experiments/2026-12-14_1740_antigravity_presto-v8-interaction-node-benchmark"
PYTHONPATH=/tmp/ty_root_v6 /Users/iskander/code/shared-virtual-env/bin/python \
  "${ROOT}/scripts/plot_v8_interaction_bench.py"
