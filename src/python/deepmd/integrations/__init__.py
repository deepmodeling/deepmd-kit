# SPDX-License-Identifier: LGPL-3.0-or-later
"""Interfaces to external simulation and data analysis packages."""

from numbers import (
    Integral,
)


def check_type_index(index: object, ntypes: int) -> int:
    """Validate the model row assigned to a real atom by a simulation client."""
    if (
        isinstance(index, Integral)
        and not isinstance(index, bool)
        and 0 <= index < ntypes
    ):
        return int(index)
    raise ValueError(f"Expected a type index in [0, {ntypes - 1}], got {index!r}.")
