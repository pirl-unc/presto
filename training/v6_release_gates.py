"""Backward-compatibility alias for ``presto.training.release_gates``."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from . import release_gates as _canonical

if TYPE_CHECKING:
    from .release_gates import *  # noqa: F403
else:
    sys.modules[__name__] = _canonical
