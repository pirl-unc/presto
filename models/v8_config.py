"""Backward-compatibility alias for ``presto.models.config``."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from . import config as _canonical

if TYPE_CHECKING:
    from .config import *  # noqa: F403
else:
    sys.modules[__name__] = _canonical
