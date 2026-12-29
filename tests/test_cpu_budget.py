"""Deterministic checks for busy hosts and native thread pools without running nested pytest."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest

from presto.training import cpu_budget, resource_budget


@pytest.mark.parametrize(
    ("cpus", "load", "expected"),
    [(1, 0, 1), (2, 0, 1), (3, 0, 2), (10, None, 8), (10, 0, 8), (10, 5.4, 2), (10, 43, 1)],
)
def test_cpu_slots(cpus, load, expected):
    assert cpu_budget.cpu_slots(cpus, load) == expected


def test_unavailable_probe_and_affinity(monkeypatch):
    def unavailable():
        raise OSError

    monkeypatch.setattr(os, "getloadavg", unavailable, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {3, 4}, raising=False)
    assert cpu_budget.available_cpus() == 2
    assert cpu_budget.recent_load() is None


def test_local_auto_budget_tracks_load_and_preserves_pins(monkeypatch):
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(f"PRESTO_{name}_AUTO", raising=False)
    monkeypatch.setattr(resource_budget, "available_cpus", lambda: 10)
    for load, expected in [(5.1, 2), (12, 1), (0, 8)]:
        monkeypatch.setattr(resource_budget, "recent_load", lambda current=load: current)
        target, owned = resource_budget.configure_cpu_thread_budget(
            is_cuda=False, prefetch_workers=0, apply_torch_threads=False
        )
        assert (target, owned) == (expected, True)
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    _, owned = resource_budget.configure_cpu_thread_budget(
        is_cuda=False, prefetch_workers=0, apply_torch_threads=False
    )
    assert not owned
    assert os.environ["OMP_NUM_THREADS"] == "3"


def test_prefetch_adapts_locally_and_keeps_explicit_budgets(monkeypatch):
    for name in ("PRESTO_PREFETCH_WORKERS", "PRESTO_PREFETCH_DEPTH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(resource_budget, "available_cpus", lambda: 12)
    monkeypatch.setattr(resource_budget, "recent_load", lambda: 12)
    budget = resource_budget.auto_prefetch_budget
    assert budget(is_cuda=False, available_ram_gb=16) == (1, 2)
    assert budget(is_cuda=False, available_ram_gb=16, cpu_count=12) == (2, 2)
    fixed = budget(is_cuda=True, available_ram_gb=16)
    monkeypatch.setattr(resource_budget, "recent_load", lambda: 0)
    assert budget(is_cuda=False, available_ram_gb=16) == (2, 2)
    assert budget(is_cuda=True, available_ram_gb=16) == fixed


@pytest.mark.parametrize(
    ("slots", "extra", "workers"),
    [
        (1, {}, ""),
        (2, {}, "-n 2 "),
        (8, {}, "-n 4 "),
        (8, {"TEST_SH_MIN": "3", "TEST_SH_MAX": "1"}, ""),
    ],
)
def test_test_launcher_limits_nested_threads(tmp_path, slots, extra, workers):
    # Mock external probes and the two executables so the host and installed
    # optional dependencies cannot influence this subprocess.
    for name, body in {
        "uname": "echo unknown",
        "python": f'if [ "$1" != "-c" ]; then echo "10 {slots} 2.0"; fi',
        "pytest": (
            'echo "$*|$OMP_NUM_THREADS|$MKL_NUM_THREADS|'
            '$OPENBLAS_NUM_THREADS|$VECLIB_MAXIMUM_THREADS|$NUMEXPR_NUM_THREADS"'
        ),
    }.items():
        exe = tmp_path / name
        exe.write_text("#!/bin/sh\n" + body + "\n")
        exe.chmod(0o755)
    path = Path(__file__).resolve().parents[1] / "test.sh"
    result = subprocess.run(
        ["bash", str(path), "-q"],
        env={"PATH": f"{tmp_path}:{os.defpath}", "OPENBLAS_NUM_THREADS": "2", **extra},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == f"{workers}-q|1|1|2|1|1"
