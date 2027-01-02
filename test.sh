#!/usr/bin/env bash
# Run the presto test suite with a memory- and CPU-aware pytest-xdist
# worker count. See ~/code/trufflepig/test.sh for the rationale: running
# several sibling repos' suites concurrently can fork-bomb the laptop,
# so size the process pool once at launch from load, RAM and swap.
# Numerical libraries default to a single thread per worker. Explicit limits win.
# xdist is optional — fall back to serial pytest when it isn't installed.
#
# Tunables (env vars):
#   PER_WORKER_GB     per-worker memory budget in GB (default: 3.0)
#   TEST_SH_MIN       floor on workers (default: 1)
#   TEST_SH_MAX       hard ceiling on workers (default: 4; set 0 for uncapped)
#   SWAP_THROTTLE_GB  macOS swap-used threshold forcing serial execution (default: 4.0)

set -eo pipefail

PER_WORKER_GB="${PER_WORKER_GB:-3.0}"
TEST_SH_MIN="${TEST_SH_MIN:-1}"
TEST_SH_MAX="${TEST_SH_MAX:-4}"
SWAP_THROTTLE_GB="${SWAP_THROTTLE_GB:-4.0}"

log() { printf '[test.sh] %s\n' "$*" >&2; }

case "$(uname -s)" in
    Darwin) OS=macos ;;
    Linux)  OS=linux ;;
    *)      OS=unknown ;;
esac

mac_swap_used_bytes() {
    sysctl -n vm.swapusage 2>/dev/null | awk '
        match($0, /used = ([0-9.]+)([KMGTP])/) {
            s = substr($0, RSTART + 7, RLENGTH - 7)
            unit = substr(s, length(s), 1)
            val = substr(s, 1, length(s) - 1) + 0
            mult = 1
            if      (unit == "K") mult = 1024
            else if (unit == "M") mult = 1024^2
            else if (unit == "G") mult = 1024^3
            else if (unit == "T") mult = 1024^4
            printf "%.0f\n", val * mult
            found = 1
            exit
        }
        END { if (!found) print 0 }
    '
}

mac_available_bytes() {
    local page_size swap_used
    page_size=$(sysctl -n hw.pagesize 2>/dev/null) || return 1
    swap_used=$(mac_swap_used_bytes 2>/dev/null || echo 0)
    # Only credit free + purgeable + speculative + 25% of inactive pages, then
    # subtract active swap so heavy file-backed/compressed caches cannot fool
    # concurrent test suites into over-committing RAM.
    vm_stat 2>/dev/null | awk -v ps="$page_size" -v sw="$swap_used" '
        /Pages free/        { gsub(/\./, "", $3); free     = $3 }
        /Pages inactive/    { gsub(/\./, "", $3); inactive = $3 }
        /Pages speculative/ { gsub(/\./, "", $3); spec     = $3 }
        /Pages purgeable/   { gsub(/\./, "", $3); purge    = $3 }
        END {
            avail = (free + spec + purge + 0.25 * inactive) * ps - sw
            if (avail < 0) avail = 0
            printf "%.0f\n", avail
        }
    '
}

linux_available_bytes() {
    [[ -r /proc/meminfo ]] || return 1
    awk '
        /^MemAvailable:/ { print $2 * 1024; found=1; exit }
        END              { if (!found) exit 1 }
    ' /proc/meminfo
}

available_bytes() {
    case "$OS" in
        macos) mac_available_bytes ;;
        linux) linux_available_bytes ;;
        *)     return 1 ;;
    esac
}

read -r CPUS CPU_CAP LOAD1 < <(python "$(dirname "$0")/training/cpu_budget.py")

avail=""
swap_note=""
if avail=$(available_bytes 2>/dev/null) && [[ -n "$avail" ]]; then
    MEM_CAP=$(awk -v b="$avail" -v g="$PER_WORKER_GB" 'BEGIN {
        n = int(b / 1024^3 / g)
        if (n < 1) n = 1
        print n
    }')
    AVAIL_GB=$(awk -v b="$avail" 'BEGIN { printf "%.1f", b / 1024^3 }')
    if [[ "$OS" == "macos" ]]; then
        swap_b=$(mac_swap_used_bytes 2>/dev/null || echo 0)
        SWAP_GB=$(awk -v b="$swap_b" 'BEGIN { printf "%.1f", b / 1024^3 }')
        swap_note=" swap_used=${SWAP_GB}GB"
        if awk -v b="$swap_b" -v t="$SWAP_THROTTLE_GB" 'BEGIN { exit !(b >= t * 1024^3) }'; then
            MEM_CAP=1
            swap_note="${swap_note}(throttled->1)"
        fi
    fi
    mem_note="ram_avail=${AVAIL_GB}GB${swap_note} mem_cap=${MEM_CAP}"
else
    MEM_CAP=$CPU_CAP
    mem_note="ram_avail=? (probe unavailable) mem_cap=cpu_cap"
fi

if (( CPU_CAP < MEM_CAP )); then WORKERS=$CPU_CAP; else WORKERS=$MEM_CAP; fi
if (( WORKERS < TEST_SH_MIN )); then WORKERS=$TEST_SH_MIN; fi
if (( TEST_SH_MAX > 0 && WORKERS > TEST_SH_MAX )); then WORKERS=$TEST_SH_MAX; fi

# Set these before pytest imports Torch, NumPy or their native runtimes.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

log "platform=$OS cpus=$CPUS load1=$LOAD1 cpu_cap=$CPU_CAP $mem_note per_worker=${PER_WORKER_GB}GB omp=$OMP_NUM_THREADS"
XDIST_FLAGS=()
if (( WORKERS > 1 )) && python -c "import xdist" 2>/dev/null; then
    XDIST_FLAGS=(-n "$WORKERS")
    log "workers=${WORKERS} → exec pytest -n ${WORKERS} $*"
else
    log "workers=1 (serial) → exec pytest $*"
fi

exec pytest "${XDIST_FLAGS[@]}" "$@"
