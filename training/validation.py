"""Shared model state and scalar batch scoring for validation."""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import Any, Literal

import numpy as np


@contextmanager
def evaluation_mode(model: Any) -> Generator[None, None, None]:
    """Restore mixed train/eval flags on every exit, even if a probe raises."""
    import torch

    modules = model.modules() if hasattr(model, "modules") else (model,)
    modes = [(module, module.training) for module in modules if hasattr(module, "training")]
    try:
        model.eval()
        # Inference tensors can leak into the surrounding autocast weight cache.
        with torch.no_grad():
            yield
    finally:
        # train(flag) would recursively overwrite deliberately frozen children.
        for module, training in modes:
            module.training = training


def score_rows(
    model: Any,
    rows: Sequence[Any],
    *,
    batch_size: int = 256,
    output: Literal["primary_values", "primary_mu"] = "primary_values",
) -> np.ndarray:
    """Return one scalar per input in order. Reject output/target misalignment."""
    if batch_size < 1:
        raise ValueError("validation batch_size must be positive")
    values = np.empty(len(rows), dtype=np.float32)
    with evaluation_mode(model):
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            out = model.forward_batch(batch, compute_receptors=False)
            scores = out[output].detach().float().cpu().numpy()
            if scores.shape != (len(batch),):
                raise ValueError(
                    f"Expected {len(batch)} scalar {output} scores, got {scores.shape}"
                )
            values[start : start + len(batch)] = scores
    return values
