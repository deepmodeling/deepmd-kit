# SPDX-License-Identifier: LGPL-3.0-or-later
"""Interfaces to external simulation and data analysis packages."""

from collections.abc import (
    Iterable,
)
from numbers import (
    Integral,
)

from deepmd.quantities import (
    ENERGY,
    FORCE,
    MAGNETIC_FORCE,
    VIRIAL,
    ModelOutputs,
)

POTENTIAL_OUTPUTS = {
    "energy": ENERGY,
    "force": FORCE,
    "force_mag": MAGNETIC_FORCE,
    "virial": VIRIAL,
}


def check_potential_outputs(result: ModelOutputs, names: Iterable[str]) -> None:
    """Require the requested units, axes and valid rows in a host prediction.

    Magnetic forces can have a restricted domain. The host receives their
    applicability mask alongside the values.
    """
    for name in names:
        expected = POTENTIAL_OUTPUTS[name]
        actual = result.specs.get(name)
        if actual != expected:
            raise ValueError(f"Expected {name} with {expected}, got {actual}.")
        if name != "force_mag" and not result.valid(name).all():
            raise ValueError(f"The model does not define {name} for all input rows.")


def check_type_index(index: object, ntypes: int) -> int:
    """Validate the model row assigned to a real atom by a simulation client."""
    if (
        isinstance(index, Integral)
        and not isinstance(index, bool)
        and 0 <= index < ntypes
    ):
        return int(index)
    raise ValueError(f"Expected a type index in [0, {ntypes - 1}], got {index!r}.")
