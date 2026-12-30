"""Presto V8/V9 training engine and helpers."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "AdaptiveMicrobatchController",
    "EMA",
    "UNIFIED_FAMO_FAMILIES",
    "build_v8_optimizer",
    "build_v8_param_groups",
    "train_step_v8",
]

_EXPORTS = {
    "AdaptiveMicrobatchController": (".v8_helpers", "AdaptiveMicrobatchController"),
    "EMA": (".v8_helpers", "EMA"),
    "UNIFIED_FAMO_FAMILIES": (".v8_helpers", "UNIFIED_FAMO_FAMILIES"),
    "build_v8_optimizer": (".train_v8", "build_v8_optimizer"),
    "build_v8_param_groups": (".train_v8", "build_v8_param_groups"),
    "train_step_v8": (".train_v8", "train_step_v8"),
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(module_name, __name__)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
