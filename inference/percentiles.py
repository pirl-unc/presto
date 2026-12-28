"""Compact upper-tail percent ranks fit to unsaturated model logits."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class PercentileReference:
    """A piecewise linear logit-survival curve. Smaller percentages rank higher."""

    background: str
    size: int
    logits: tuple[float, ...]
    log_odds: tuple[float, ...]
    tail_slopes: tuple[float, float]

    def __post_init__(self) -> None:
        if (
            not self.background.strip()
            or not 2 <= len(self.logits) == len(self.log_odds) <= self.size
            or len(self.tail_slopes) != 2
            or not np.isfinite([*self.logits, *self.log_odds, *self.tail_slopes]).all()
            or not (np.diff(self.logits) > 0).all()
            or not (np.diff(self.log_odds) < 0).all()
            or max(self.tail_slopes) >= 0
        ):
            raise ValueError("Invalid percentile reference")

    @classmethod
    def fit(
        cls, logits: Sequence[float], *, background: str, max_knots: int = 128
    ) -> PercentileReference:
        """Use survival midranks, keeping the largest interpolation errors first."""
        values = np.asarray(logits, dtype=np.float64)
        if values.ndim != 1 or not np.isfinite(values).all() or max_knots < 2:
            raise ValueError("Expected a finite vector of reference logits and at least two knots")
        scores, counts = np.unique(values, return_counts=True)
        if len(scores) < 2:
            raise ValueError("Need at least two distinct reference logits")
        upper = len(values) - counts.cumsum() + counts / 2
        log_odds = np.log(upper) - np.log(len(values) - upper)
        keep = [0, len(scores) - 1]
        while len(keep) < min(max_knots, len(scores)):
            estimate = np.interp(scores, scores[keep], log_odds[keep])
            errors = np.abs(log_odds - estimate)
            worst = int(errors.argmax())
            if errors[worst] < 1e-12:
                break
            keep.append(worst)
            keep.sort()

        def slope(region: slice) -> float:
            x = scores[region] - scores[region].mean()
            y = log_odds[region] - log_odds[region].mean()
            return float((x @ y) / (x @ x))

        return cls(
            background,
            len(values),
            tuple(scores[keep].tolist()),
            tuple(log_odds[keep].tolist()),
            (slope(slice(None, 32)), slope(slice(-32, None))),
        )

    def evaluate(self, logit: float) -> tuple[float, float, bool]:
        """Return percentage, natural log percentage, and extrapolation flag."""
        if not math.isfinite(logit):
            raise ValueError("Expected a finite prediction logit")
        if logit < self.logits[0]:
            odds = self.log_odds[0] + self.tail_slopes[0] * (logit - self.logits[0])
        elif logit > self.logits[-1]:
            odds = self.log_odds[-1] + self.tail_slopes[-1] * (logit - self.logits[-1])
        else:
            odds = float(np.interp(logit, self.logits, self.log_odds))
        log_percent = math.log(100) - float(np.logaddexp(0.0, -odds))
        outside = not self.logits[0] <= logit <= self.logits[-1]
        return min(100.0, math.exp(log_percent)), log_percent, outside
