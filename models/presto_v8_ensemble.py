"""Backward-compatibility alias for ``presto.models.ensemble``."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from . import ensemble as _canonical

if TYPE_CHECKING:
    from .ensemble import *  # noqa: F403
else:
    sys.modules[__name__] = _canonical
