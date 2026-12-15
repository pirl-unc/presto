#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="/tmp/ty_root_v6"
PYTHON="/Users/iskander/code/shared-virtual-env/bin/python"

"${PYTHON}" scripts/run_comprehensive_sota_benchmark.py
"${PYTHON}" experiments/2026-12-14_1630_antigravity_comprehensive-external-sota-matrix/finish_q1_and_summarize.py
"${PYTHON}" experiments/2026-12-14_1630_antigravity_comprehensive-external-sota-matrix/plot_unified_sota_matrix.py
