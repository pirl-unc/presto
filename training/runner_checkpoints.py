"""Backward-compatibility alias for ``presto.training.checkpoints``."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from . import checkpoints as _canonical

if TYPE_CHECKING:
    from .checkpoints import *  # noqa: F403
else:
    sys.modules[__name__] = _canonical
