"""Backward-compatibility alias for ``presto.inference.predictor``."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from . import predictor as _canonical

if TYPE_CHECKING:
    from .predictor import *  # noqa: F403
else:
    sys.modules[__name__] = _canonical
