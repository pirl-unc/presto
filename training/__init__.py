"""Presto training engine, optimizer, checkpointing, and evaluation helpers."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "AdaptiveMicrobatchController",
    "EMA",
    "UNIFIED_FAMO_FAMILIES",
    "build_optimizer",
    "build_param_groups",
    "build_v8_optimizer",
    "build_v8_param_groups",
    "train_step",
    "train_step_v8",
]

_EXPORTS = {
    "AdaptiveMicrobatchController": (".helpers", "AdaptiveMicrobatchController"),
    "EMA": (".helpers", "EMA"),
    "UNIFIED_FAMO_FAMILIES": (".helpers", "UNIFIED_FAMO_FAMILIES"),
    "build_optimizer": (".optimizer", "build_optimizer"),
    "build_param_groups": (".optimizer", "build_param_groups"),
    "build_v8_optimizer": (".optimizer", "build_optimizer"),
    "build_v8_param_groups": (".optimizer", "build_param_groups"),
    "train_step": (".step", "train_step"),
    "train_step_v8": (".step", "train_step"),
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
