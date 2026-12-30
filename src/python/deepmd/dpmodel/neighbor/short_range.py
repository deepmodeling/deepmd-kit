# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical defaults and descriptor record constraints for short-range potentials."""

DEFAULT_INNER_MODE = "zbl"
DEFAULT_SMIN_ALPHA = 0.1
"""Smoothing length in Å for switching to a tabulated pair potential."""

DEFAULT_TRUNCATION = 1.1
"""Radius at which the analytical potential ends, as a fraction of the pair's
covalent bond length."""

DEFAULT_CLAMP = 0.75
"""Fraction of a pair's data edge at and below which the learned part reads a
frozen separation."""

DEFAULT_SUPPORT = 3
"""Rank, counted from the smallest, of the distinct per-frame shortest
separation of a pair that becomes its data edge."""

#: Descriptor options of the bridging window that the contact clamp replaced,
#: in the spellings records carry: radii in Å, pair-relative fractions and the
#: scale they are read on.
_RETIRED_CLAMP_RADII = (
    "inner_clamp_r_inner",
    "inner_clamp_r_outer",
    "inner_clamp_f_inner",
    "inner_clamp_f_outer",
)


def drop_retired_descriptor_options(config: dict) -> None:
    """Drop the retired bridging window options from a descriptor record.

    A descriptor record of an earlier release spells the window in its
    constructor options, empty for an unbridged descriptor, which never read
    them. The options are removed in place so that the record loads through
    the current constructor.

    Parameters
    ----------
    config : dict
        Constructor arguments read back from a serialized descriptor.
    """
    if any(config.get(key) is not None for key in _RETIRED_CLAMP_RADII):
        raise ValueError(
            "A descriptor trained with a bridging window requires retraining."
        )
    for key in (*_RETIRED_CLAMP_RADII, "inner_clamp_scale"):
        config.pop(key, None)
