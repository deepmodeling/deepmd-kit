# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical defaults and descriptor record constraints for short-range potentials."""

import math
from numbers import (
    Integral,
    Real,
)

DEFAULT_INNER_MODE = "zbl"
DEFAULT_SMIN_ALPHA = 0.1
"""Smoothing length in Å for switching to a tabulated pair potential."""

DEFAULT_TRUNCATION = 1.1
"""Radius at which the analytical potential ends, as a fraction of the pair's
covalent bond length."""

DEFAULT_CLAMP = 0.75
"""Fraction of a pair's data edge at and below which the learned part reads a
frozen separation."""

#: Bin width for per-frame minima in Å.
CONTACT_RESOLUTION = 1e-6

DEFAULT_SUPPORT = 3
"""Number of occupied distance bins needed to set a pair data edge."""

#: Descriptor options of the bridging window that the contact clamp replaced,
#: in the spellings records carry: radii in Å, pair-relative fractions and the
#: scale they are read on.
_RETIRED_CLAMP_RADII = (
    "inner_clamp_r_inner",
    "inner_clamp_r_outer",
    "inner_clamp_f_inner",
    "inner_clamp_f_outer",
)


def contact_support(value: int) -> int:
    """Return the one-based rank of the contact bin defining the data edge."""
    if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
        raise ValueError(f"support must be a positive integer, got {value!r}.")
    return int(value)


def clamp_fraction(value: float) -> float:
    """Require a nonempty transition interval below the data edge."""
    if not isinstance(value, Real) or not 0 < value < 1:
        raise ValueError(f"clamp must lie strictly between 0 and 1, got {value!r}.")
    return float(value)


def truncation_fraction(value: float) -> float:
    """Validate the analytical cutoff in units of the covalent bond length."""
    if (
        not isinstance(value, Real)
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"truncation must be finite and positive, got {value!r}.")
    return float(value)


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
