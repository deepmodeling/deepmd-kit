# SPDX-License-Identifier: LGPL-3.0-or-later
"""Array operations on virials with the force component first."""

from deepmd.atomistic.quantities import (
    Array,
)


def symmetric_part(virial: Array) -> Array:
    """Symmetrize the last two Cartesian axes of a virial."""
    return (virial + virial.swapaxes(-1, -2)) * 0.5


def stress_from_virial(virial: Array, volume: Array | float) -> Array:
    """Return tensile-positive stress given a verified positive cell volume.

    The virial in eV ends in two Cartesian axes. The volume in cubic Å
    is shared or given per frame. The returned stress is in eV/Å³.
    """
    if hasattr(volume, "ndim") and volume.ndim:
        volume = volume.reshape((*volume.shape, *((1,) * (virial.ndim - volume.ndim))))
    return -virial / volume
