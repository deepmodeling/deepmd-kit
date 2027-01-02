# SPDX-License-Identifier: LGPL-3.0-or-later
"""Statistics shared by model components."""

from dataclasses import (
    dataclass,
)
from typing import (
    Any,
)

import numpy as np

DEFAULT_STAT_PROTECT = 1e-2


@dataclass
class StatItem:
    """Observation weight, weighted sum and weighted sum of squares."""

    number: float = 0
    sum: float = 0
    squared_sum: float = 0

    def __add__(self, other: "StatItem") -> "StatItem":
        return StatItem(
            number=self.number + other.number,
            sum=self.sum + other.sum,
            squared_sum=self.squared_sum + other.squared_sum,
        )

    def __mul__(self, scalar: float) -> "StatItem":
        return StatItem(
            number=self.number * scalar,
            sum=self.sum * scalar,
            squared_sum=self.squared_sum * scalar,
        )

    def compute_avg(self, default: float = 0) -> float:
        """Return the weighted mean, or the default for an unobserved type."""
        return self.sum / self.number if self.number else default

    def compute_rms(
        self, default: float = 1e-1, protection: float = DEFAULT_STAT_PROTECT
    ) -> float:
        """Return a protected root mean square for a zero-offset component."""
        if self.number == 0:
            return default
        return max(np.sqrt(self.squared_sum / self.number), protection)

    def compute_std(
        self, default: float = 1e-1, protection: float = DEFAULT_STAT_PROTECT
    ) -> float:
        """Return the population standard deviation with a lower bound.

        Unobserved types receive the default. For observed types, rounding
        can make the difference between the second moment and squared mean
        slightly negative.
        """
        if self.number == 0:
            return default
        mean = self.sum / self.number
        variance = self.squared_sum / self.number - np.multiply(mean, mean)
        return max(np.sqrt(max(variance, 0.0)), protection)


def merge_statistic(base: Any, local: Any, ratio: float | None) -> Any:
    """Accumulate a task's contribution relative to the first sampled task.

    When the parameter owner has zero probability, the first positive
    contribution starts the accumulator. Its relative weight is undefined
    (``None``), since no sampled task has established a scale yet.
    """
    return local if ratio is None else base + local * ratio


def valid_moments(values: np.ndarray, shape: tuple[int, ...]) -> bool:
    """Check cached count, first moment and square sum for each component.

    Both raw and centered statistics represent a component with no
    observations by an all-zero row.
    """
    if values.shape != (*shape, 3) or values.dtype.kind not in "fiu":
        return False
    count, _, squared = np.moveaxis(values, -1, 0)
    return bool(
        np.isfinite(values).all()
        and (squared >= 0).all()
        and ((count > 0) | ~values.any(axis=-1)).all()
    )
