"""Backward-compatibility alias for ``presto.scripts.train_presto``."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from presto.scripts import train_presto as _canonical

if TYPE_CHECKING:
    from presto.scripts.train_presto import *  # noqa: F403
else:
    _self_name = __name__
    if _self_name == "presto.scripts.runplz_presto_v6":
        sys.modules[_self_name] = _canonical
    else:
        # Support importlib.util.spec_from_file_location() callers cleanly.
        globals().update({k: v for k, v in _canonical.__dict__.items() if k != "__name__"})
