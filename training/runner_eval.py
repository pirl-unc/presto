"""Backward-compatibility alias for ``presto.training.eval_suites``."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from . import eval_suites as _canonical

if TYPE_CHECKING:
    from .eval_suites import *  # noqa: F403
else:
    sys.modules[__name__] = _canonical
