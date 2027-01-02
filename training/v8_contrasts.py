"""Backward-compatibility alias for ``presto.training.contrasts``."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from . import contrasts as _canonical

if TYPE_CHECKING:
    from .contrasts import *  # noqa: F403
else:
    sys.modules[__name__] = _canonical
