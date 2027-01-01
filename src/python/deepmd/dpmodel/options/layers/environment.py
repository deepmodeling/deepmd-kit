# SPDX-License-Identifier: LGPL-3.0-or-later
"""Neighbor selection, smoothing and exclusion fields."""

from dargs import (
    Argument,
)

AUTO_SEL = (
    "With ``auto:factor``, multiply the training maximum by a positive finite "
    "factor, discard the fractional part, then round up to a multiple of four. "
    "``auto`` uses a factor of 1.1. On restart, automatic selection reuses "
    "the saved capacity."
)
MIXED_SEL = "Total neighbor capacity per center across all atom types. " + AUTO_SEL
RCUT_SMTH = "Distance in Å where smoothing begins. The switch reaches zero at ``rcut``."
EXCLUDE_TYPES = (
    "Exclude both directions of each pair of type indices from the descriptor. "
    "Use ``model.pair_exclude_types`` to also exclude analytical interactions such as ZBL."
)
SET_DAVG_ZERO = (
    "Keep the mean of the environment matrix at zero during normalization. "
    "Enable this for zero-descriptor subtraction with ``atom_ener``."
)


def valid_pairs(pairs: list[list[int]]) -> bool:
    """Require the two type indices of each excluded pair."""
    return all(len(pair) == 2 and all(type(i) is int for i in pair) for pair in pairs)


def environment(*, exclusion_note: str = "") -> list[Argument]:
    return [
        Argument(
            "exclude_types",
            list[list[int]],
            optional=True,
            default=[],
            extra_check=valid_pairs,
            doc=EXCLUDE_TYPES + exclusion_note,
        ),
        Argument(
            "env_protection",
            float,
            optional=True,
            default=0.0,
            doc=(
                "Finite, nonnegative distance in Å added to the radial denominator. "
                "Zero disables protection against division by zero. DeepSpin uses "
                "1e-6 Å when the field is omitted."
            ),
        ),
    ]
