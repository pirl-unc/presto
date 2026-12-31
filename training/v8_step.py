"""Backward-compatibility alias for ``presto.training.step``."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from . import step as _canonical

if TYPE_CHECKING:
    from .step import *  # noqa: F403
else:
    sys.modules[__name__] = _canonical
