# SPDX-License-Identifier: LGPL-3.0-or-later
"""Weights of additive potential terms."""

import math
from numbers import (
    Real,
)


def resolve_linear_weights(weights: str | list[float], count: int) -> list[float]:
    """Resolve additive coefficients from the selected reduction or explicit weights."""
    if not count:
        raise ValueError("A linear energy model requires at least one component.")
    if isinstance(weights, str):
        if weights == "sum":
            return [1.0] * count
        if weights == "mean":
            return [1.0 / count] * count
    elif isinstance(weights, list) and len(weights) == count:
        for index, value in enumerate(weights):
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
            ):
                raise ValueError(
                    f"Expected a finite numeric weight at index {index}, got {value!r}."
                )
        return [float(value) for value in weights]
    raise ValueError(
        "Expected weights='sum', 'mean' or one numeric weight per "
        f"component ({count} total), got {weights!r}."
    )
