# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared choices and input validation for model components."""

from collections.abc import (
    Iterable,
)

from deepmd.dpmodel.nn.activation import (
    ACTIVATION_PARAMETERS,
    VALID_ACTIVATION,
)
from deepmd.dpmodel.precision import (
    VALID_PRECISION,
)


def _choices(names: Iterable[str]) -> str:
    return ", ".join(f'"{name}"' for name in names) + "."


ACTIVATION_CHOICES = f"{_choices(VALID_ACTIVATION)} {ACTIVATION_PARAMETERS}"
PRECISION_CHOICES = _choices(sorted(VALID_PRECISION))


def valid_pairs(pairs: list[list[int]]) -> bool:
    """Require the two type indices of each excluded pair."""
    return all(len(pair) == 2 and all(type(i) is int for i in pair) for pair in pairs)
