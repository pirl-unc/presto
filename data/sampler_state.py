"""Validation shared by resumable row, stratum and bucket samplers."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


def count(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"Invalid sampler count {value!r}")
    return int(value)


def vector(state: Mapping[str, Any], name: str, n: int) -> list[Any]:
    values = state.get(name)
    if not isinstance(values, (list, tuple)) or len(values) != n:
        raise ValueError(f"Expected {n} sampler entries for {name}")
    return list(values)


def generator(state: Mapping[str, Any]) -> np.random.Generator:
    rng = np.random.default_rng()
    try:
        rng.bit_generator.state = state["np_rng_state"]
    except (TypeError, KeyError, ValueError, OverflowError) as exc:
        raise ValueError("Invalid or missing sampler RNG state") from exc
    return rng


def permutation(value: Any, n: int, pos: int, draws: int) -> np.ndarray:
    p = np.asarray(value)
    if (
        n <= 0
        or draws <= 0
        or pos != 1 + (draws - 1) % n
        or p.shape != (n,)
        or p.dtype.kind not in "iu"
        or p.min() < 0
        or p.max() >= n
    ):
        raise ValueError("Invalid sampler permutation or cursor")
    seen = np.zeros(n, dtype=np.bool_)
    seen[p] = True
    if not seen.all():
        raise ValueError("Duplicate sampler permutation indices")
    return p.astype(np.int32, copy=True)


def mask(value: Any, n: int) -> np.ndarray:
    m = np.asarray(value)
    if m.shape != (n,) or m.dtype != np.bool_:
        raise ValueError("Invalid sampler mask shape or type")
    return m.copy()


def coverage(
    state: Mapping[str, Any], sizes: Sequence[int], cyclic: bool, draws_key: str
) -> tuple[list[int], list[int], list[np.ndarray | None]]:
    draws = [count(v) for v in vector(state, draws_key, len(sizes))]
    unique = [count(v) for v in vector(state, "seen_unique_counts", len(sizes))]
    masks = vector(state, "seen_masks", len(sizes))
    for i, n in enumerate(sizes):
        # Cyclic coverage is derived from draws. Random samplers release complete masks.
        u = unique[i]
        if u > min(draws[i], n) or (cyclic and u) or (not cyclic and bool(u) != bool(draws[i])):
            raise ValueError("Inconsistent sampler coverage counts")
        if 0 < u < n:
            masks[i] = mask(masks[i], n)
            if int(masks[i].sum()) != u:
                raise ValueError("Inconsistent sampler coverage mask")
        elif masks[i] is not None:
            raise ValueError("Unexpected sampler coverage mask")
    return draws, unique, masks
