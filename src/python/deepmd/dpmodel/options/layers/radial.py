# SPDX-License-Identifier: LGPL-3.0-or-later
"""Radial basis, neighborhood and density options."""

from dargs import (
    Argument,
)

_ENV_EXP = (
    "C³ cutoff envelope exponents for the radial basis and messages, "
    "in that order. A zero first entry disables the radial-basis "
    "envelope. A single positive integer sets the message exponent "
    "and disables the radial-basis envelope. Larger exponents give "
    "weaker suppression."
)
_DENSITY_FLOOR = (
    "A positive value sets the normalization floor to this multiple of the "
    "mean neighborhood mass measured during training. For each atom, sum the "
    "squared cutoff weights of its neighbors to obtain this mass. The floor "
    "limits amplification in sparse neighborhoods. "
)

_FULL_NEIGHBORS = (
    "Use every eligible neighbor within each cutoff. You can omit ``sel``. "
    "Values such as ``auto`` and ``auto:factor`` neither trigger a neighbor "
    "survey nor affect normalization."
)


def _radial_basis() -> list[Argument]:
    return [
        Argument(
            "basis_type",
            str,
            optional=True,
            default="bessel",
            doc=(
                "Use ``bessel`` or ``gaussian`` to train the frequencies or centers. "
                "Use ``bessel/fix`` or ``gaussian/fix`` to keep them fixed."
            ),
        ),
        Argument(
            "n_radial",
            int,
            optional=True,
            default=16,
            doc="Number of radial basis functions.",
        ),
    ]
