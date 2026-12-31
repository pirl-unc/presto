"""Backward-compatibility alias for ``presto.models.presto``."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from . import presto as _canonical

if TYPE_CHECKING:
    from .presto import *  # noqa: F403
else:
    sys.modules[__name__] = _canonical
