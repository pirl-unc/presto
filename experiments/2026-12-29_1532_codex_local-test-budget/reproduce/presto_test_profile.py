"""Low-overhead, serial pytest duration and parent process high-water marks."""

import csv
import os
from pathlib import Path
import resource
import sys
import time

import pytest


def mib():
    units = 1024**2 if sys.platform == "darwin" else 1024
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / units, 2)


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_protocol(item):
    path = Path(os.environ["PRESTO_TEST_TIMING"])
    start = time.monotonic()
    old = mib()
    yield
    elapsed = time.monotonic() - start
    new = mib()
    with path.open("a", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerow(
            [item.nodeid, round(elapsed, 4), new, round(new - old, 2), round(os.getloadavg()[0], 2)]
        )
