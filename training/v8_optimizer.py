"""Backward-compatibility alias for ``presto.training.optimizer``."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from . import optimizer as _canonical

if TYPE_CHECKING:
    from .optimizer import *  # noqa: F403
else:
    sys.modules[__name__] = _canonical
