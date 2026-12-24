# SPDX-License-Identifier: LGPL-3.0-or-later
"""Degree-wise real Cartesian geometry for DPA4C."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import numpy as np

if TYPE_CHECKING:
    from collections.abc import (
        Sequence,
    )

from deepmd.dpmodel.utils.cartesian_harmonics import (
    MAX_ANGULAR_DEGREE as MAX_ANGULAR_DEGREE,
)
from deepmd.dpmodel.utils.cartesian_harmonics import (
    build_angular_basis as build_angular_basis,
)
from deepmd.dpmodel.utils.cartesian_harmonics import (
    packed_l2_to_stf as packed_l2_to_stf,
)

SUPPORTED_CHANNELS = (8, 16, 32, 64, 128)
SUPPORTED_LMAX = (2, 3, 4)
#: Minimum covalent sum diameter in Å to prevent singular division on H-H pairs.
MIN_COVALENT_DIAMETER = 1.2


def padded_covalent_radii(type_map: Sequence[str], precision: str) -> np.ndarray:
    """Return covalent radii ``(ntypes + 1,)`` in Å with a safe padding entry."""
    from deepmd.dpmodel import (
        PRECISION_DICT,
    )
    from deepmd.utils.element_radii import (
        covalent_radii_from_type_map,
    )

    radii = np.ones(len(type_map) + 1, dtype=np.float64)
    radii[: len(type_map)] = covalent_radii_from_type_map(list(type_map))
    return radii.astype(PRECISION_DICT[precision.lower()])


def derive_degree_channels(channels: object, lmax: object) -> list[int]:
    """Derive the fixed degree-wise channel profile.

    The non-scalar widths follow the scalar width sublinearly: each
    non-scalar degree costs ``2 * l + 1`` moment accumulators per channel and
    a Gram quadratic in its width, so a linear profile would let the angular
    blocks dominate both the reduction payload and the output width. Degree
    one takes the geometric mean of the scalar width and the floor, degree two
    takes half of that, and degrees three and above keep a single channel.

    Parameters
    ----------
    channels
        Scalar degree-zero channel width.
    lmax
        Maximum angular degree.

    Returns
    -------
    list[int]
        Channel widths for degrees zero through ``lmax``.

    Raises
    ------
    TypeError
        If either argument is not an integer.
    ValueError
        If ``channels`` or ``lmax`` is outside the compiled profile set.
    """
    if not isinstance(channels, int) or isinstance(channels, bool):
        raise TypeError(f"`channels` must be an integer, got {type(channels).__name__}")
    if channels not in SUPPORTED_CHANNELS:
        raise ValueError(
            f"`channels` must be one of {SUPPORTED_CHANNELS}, got {channels}"
        )
    if not isinstance(lmax, int) or isinstance(lmax, bool):
        raise TypeError(f"`lmax` must be an integer, got {type(lmax).__name__}")
    if lmax not in SUPPORTED_LMAX:
        raise ValueError(f"`lmax` must be one of {SUPPORTED_LMAX}, got {lmax}")

    # `channels` is a power of two, so the geometric mean is an exact shift.
    exponent = channels.bit_length() - 1
    degree_one = max(4, 1 << ((exponent + 1) // 2))
    degree_two = max(4, degree_one >> 1)
    return [channels, degree_one, degree_two] + [1] * (lmax - 2)


def validate_degree_channels(degree_channels: Sequence[int]) -> list[int]:
    """Validate an explicit degree-wise channel profile ``[C_0, C_1, ..., C_lmax]``."""
    profile = list(degree_channels)
    if len(profile) < 3 or len(profile) - 1 not in SUPPORTED_LMAX:
        raise ValueError(
            f"`degree_channels` length must imply lmax in {SUPPORTED_LMAX}, got {profile}"
        )
    out: list[int] = []
    for idx, width in enumerate(profile):
        if not isinstance(width, int) or isinstance(width, bool) or width < 1:
            raise ValueError(
                f"`degree_channels[{idx}]` must be a positive integer, got {width!r}"
            )
        out.append(int(width))
    if out[0] < 8 or out[0] % 8 != 0:
        raise ValueError(
            f"`degree_channels[0]` (C_0) must be >= 8 and divisible by 8, got {out[0]}"
        )
    for idx, width in enumerate(out[1:], start=1):
        if width > out[0]:
            raise ValueError(
                f"`degree_channels[{idx}]` ({width}) must not exceed "
                f"`degree_channels[0]` ({out[0]})"
            )
    return out


def degree_offsets(degree_channels: Sequence[int]) -> tuple[int, ...]:
    """Return offsets for the flat degree-wise moment representation.

    Parameters
    ----------
    degree_channels
        Channel widths for degrees zero through ``lmax``.

    Returns
    -------
    tuple[int, ...]
        Cumulative offsets with length ``len(degree_channels) + 1``.
    """
    offsets = [0]
    for degree, width in enumerate(degree_channels):
        offsets.append(offsets[-1] + (2 * degree + 1) * int(width))
    return tuple(offsets)
