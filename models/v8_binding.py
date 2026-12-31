"""Backward-compatibility alias for ``presto.models.binding``."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from . import binding as _canonical

if TYPE_CHECKING:
    from .binding import *  # noqa: F403
else:
    sys.modules[__name__] = _canonical
