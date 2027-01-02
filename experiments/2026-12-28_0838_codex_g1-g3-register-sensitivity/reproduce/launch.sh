#!/bin/sh
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../../.."
export PYTHONPATH="$(dirname "$PWD"):${PYTHONPATH:-}" OMP_NUM_THREADS=1
export MPLBACKEND=Agg
python "$here/../code/score.py"
python "$here/../code/report.py"
