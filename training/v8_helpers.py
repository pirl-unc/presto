"""Backward-compatibility alias for ``presto.training.helpers``."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from . import helpers as _canonical

if TYPE_CHECKING:
    from .helpers import *  # noqa: F403
else:
    sys.modules[__name__] = _canonical
