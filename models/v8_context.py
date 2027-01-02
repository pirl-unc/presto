"""Backward-compatibility alias for ``presto.models.context``."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from . import context as _canonical

if TYPE_CHECKING:
    from .context import *  # noqa: F403
else:
    sys.modules[__name__] = _canonical
