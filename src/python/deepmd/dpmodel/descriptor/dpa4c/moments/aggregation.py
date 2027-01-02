# SPDX-License-Identifier: LGPL-3.0-or-later
"""Degree-wise real Cartesian geometry for DPA4C."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

from deepmd.dpmodel.options.descriptor.dpa4c import (
    SUPPORTED_CHANNELS,
    SUPPORTED_LMAX,
)

if TYPE_CHECKING:
    from collections.abc import (
        Sequence,
    )


def derive_degree_channels(channels: object, lmax: object) -> list[int]:
    """Derive the fixed degree-wise channel profile.

    The non-scalar widths follow the scalar width sublinearly: each
    non-scalar degree costs ``2 * l + 1`` moment accumulators per channel and
    a Gram quadratic in its width, so a linear profile would let the angular
    blocks dominate both the reduction payload and the output width. Round the
    square root of the scalar width up to a power of two for degree one.
    Halve that width for degree two. Both widths have a minimum of four.
    Degrees three and above keep a single channel.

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
