#!/usr/bin/env bash
# Run the presto test suite with a memory- and CPU-aware pytest-xdist
# worker count. See ~/code/trufflepig/test.sh for the rationale: running
# several sibling repos' suites concurrently can fork-bomb the laptop,
# so we cap workers at min(cpu_reserve, available_RAM / PER_WORKER_GB).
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

cpu_count() {
    local n=""
    if command -v getconf >/dev/null 2>&1; then
        n=$(getconf _NPROCESSORS_ONLN 2>/dev/null || true)
    fi
    if [[ -z "$n" && "$OS" == "macos" ]]; then
        n=$(sysctl -n hw.logicalcpu 2>/dev/null || true)
    fi
    if [[ -z "$n" && -r /proc/cpuinfo ]]; then
        n=$(grep -c '^processor' /proc/cpuinfo 2>/dev/null || true)
    fi
    if [[ -z "$n" || "$n" -lt 1 ]]; then n=1; fi
    echo "$n"
}

cpu_cap() {
    local c="$1"
    if   (( c <= 1 )); then echo 1
    elif (( c <= 3 )); then echo $(( c - 1 ))
    else                    echo $(( c - 2 ))
    fi
}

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

CPUS=$(cpu_count)
CPU_CAP=$(cpu_cap "$CPUS")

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
if (( TEST_SH_MAX > 0 && WORKERS > TEST_SH_MAX )); then WORKERS=$TEST_SH_MAX; fi
if (( WORKERS < TEST_SH_MIN )); then WORKERS=$TEST_SH_MIN; fi

XDIST_FLAGS=()
if (( WORKERS > 1 )) && python -c "import xdist" 2>/dev/null; then
    XDIST_FLAGS=(-n "$WORKERS")
    log "platform=${OS} cpus=${CPUS} cpu_cap=${CPU_CAP} ${mem_note} per_worker=${PER_WORKER_GB}GB"
    log "workers=${WORKERS} → exec pytest -n ${WORKERS} $*"
else
    log "platform=${OS} cpus=${CPUS} cpu_cap=${CPU_CAP} ${mem_note} per_worker=${PER_WORKER_GB}GB"
    log "workers=1 (serial) → exec pytest $*"
fi

exec pytest "${XDIST_FLAGS[@]}" "$@"
