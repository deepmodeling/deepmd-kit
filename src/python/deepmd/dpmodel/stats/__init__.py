# SPDX-License-Identifier: LGPL-3.0-or-later
"""Statistics shared by model components."""

import json
from dataclasses import (
    dataclass,
)
from hashlib import (
    sha1,
)
from typing import (
    Any,
)

import numpy as np

DEFAULT_STAT_PROTECT = 1e-2


def get_hash(settings: dict[str, Any]) -> str:
    """Return the persistent statistics directory key for the given settings."""
    return sha1(json.dumps(settings).encode("utf-8")).hexdigest()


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
