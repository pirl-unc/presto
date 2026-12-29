#!/bin/sh
set -eu
umask 077
cd "$(dirname "$0")"
export PATH="/Users/iskander/code/shared-virtual-env/bin:$PATH"
export PYTHONPATH="$(cd ../../../.. && pwd):$(cd ../../../.. && pwd)/hitlist"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=3
export PANEL_WORK="${PANEL_WORK:-/private/tmp/presto-panel-20261229-replay}"
export PANEL_RESULT="${PANEL_RESULT:-$PANEL_WORK/results}"
export PANEL_REPORT="${PANEL_REPORT:-$PANEL_WORK/replay.pdf}"
mkdir -p "$PANEL_WORK" "$PANEL_RESULT"
unset PANEL_EMA
if [ "${1:-}" != "--resume" ]; then
    python3 -u prepare_data.py
fi
python3 -u audit.py
python3 -u check.py
nice -n 5 python3 -u run.py --device cpu --arms C0 C1 C2 C3 C4 C5
python3 -u array_check.py
python3 -u diagnostics.py
python3 -u summarize.py
python3 -u report.py
