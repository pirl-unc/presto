"""Compatibility boundary for historical runner overrides and snapshot callbacks."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TypeVar

_Operation = TypeVar("_Operation")


def resolve_operation(
    original: _Operation,
    current: _Operation,
    legacy: _Operation,
    *,
    explicit: _Operation | None = None,
) -> _Operation:
    """Explicit operations win. Preserve legacy overrides ahead of canonical replacements.

    Frozen workers replace historical module attributes before entering the runner.
    A normal, untouched alias must never hide a replacement of the canonical name.
    """
    if explicit is not None:
        return explicit
    return legacy if legacy is not original else current


_CheckpointListener = Callable[[Path, int], None]
_listener: ContextVar[_CheckpointListener | None] = ContextVar("checkpoint_listener", default=None)


@contextmanager
def on_checkpoint_saved(listener: _CheckpointListener) -> Generator[None, None, None]:
    """Observe completed saves in this worker context. Register inside the training process."""
    token = _listener.set(listener)
    try:
        yield
    finally:
        _listener.reset(token)


def notify_checkpoint_saved(path: Path, step: int) -> None:
    listener = _listener.get()
    if listener is not None:
        listener(path, step)
