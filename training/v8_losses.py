"""Backward-compatibility alias for ``presto.training.losses``."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from . import losses as _canonical

if TYPE_CHECKING:
    from .losses import *  # noqa: F403
else:
    sys.modules[__name__] = _canonical
