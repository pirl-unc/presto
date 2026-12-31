"""Backward-compatibility alias for ``presto.models.priors``."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from . import priors as _canonical

if TYPE_CHECKING:
    from .priors import *  # noqa: F403
else:
    sys.modules[__name__] = _canonical
