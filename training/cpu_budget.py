"""Small, dependency-free CPU probe shared by test.sh and local training."""

from __future__ import annotations

import math
import os


def available_cpus() -> int:
    """Respect the calling process's CPU affinity on hosts with a restricted CPU set."""
    count = os.cpu_count() or 1
    affinity = getattr(os, "sched_getaffinity", None)
    if affinity is not None:
        try:
            count = min(count, len(affinity(0)))
        except OSError:
            pass
    return max(1, count)


def recent_load() -> float | None:
    try:
        load = os.getloadavg()[0]
    except (AttributeError, OSError):
        return None
    return load if math.isfinite(load) and load >= 0 else None


def cpu_slots(cpus: int, load: float | None) -> int:
    """Keep room for the OS and subtract recent runnable work, with a serial floor."""
    reserve = 2 if cpus >= 4 else 1
    return max(1, cpus - reserve - math.ceil(load or 0))


if __name__ == "__main__":
    count = available_cpus()
    load = recent_load()
    print(count, cpu_slots(count, load), "unknown" if load is None else f"{load:.2f}")
