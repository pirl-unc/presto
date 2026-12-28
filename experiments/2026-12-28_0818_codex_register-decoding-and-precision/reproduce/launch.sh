#!/bin/sh
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../../.."
export PYTHONPATH="$(dirname "$PWD"):/Users/iskander/code/hitlist"
export OMP_NUM_THREADS=1
python "$here/../code/evaluate.py"
exec python "$here/../code/endpoints.py"
