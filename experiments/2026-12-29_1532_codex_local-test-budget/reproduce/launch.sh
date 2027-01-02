#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
stage=${1:-baseline}
export TEST_SH_MAX=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$here:${PYTHONPATH:-}"
export PRESTO_TEST_TIMING="$here/../results/$stage.csv"
test ! -e "$PRESTO_TEST_TIMING"
echo "node,seconds,max_rss_mib,high_water_change_mib,load1" > "$PRESTO_TEST_TIMING"
./test.sh -p presto_test_profile --durations=20 -q
