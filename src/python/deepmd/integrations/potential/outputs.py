# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical output requirements for simulation and labeling."""

from collections.abc import (
    Iterable,
)

import numpy as np

from deepmd.atomistic.quantities import (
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
        valid = result.valid(name)
        if name != "force_mag" and not valid.all():
            raise ValueError(f"The model does not define {name} for all input rows.")
        values = result[name]
        if not np.isfinite(values[valid] if name == "force_mag" else values).all():
            raise ValueError(f"Nonfinite {name} on a valid input row.")
