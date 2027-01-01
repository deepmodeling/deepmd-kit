# SPDX-License-Identifier: LGPL-3.0-or-later
"""Real solid harmonics and orthonormal Cartesian tensor coordinates."""

from __future__ import (
    annotations,
)

import math
from typing import (
    TYPE_CHECKING,
)

import array_api_compat

if TYPE_CHECKING:
    from deepmd.tensors.array_api import (
        Array,
    )

MAX_ANGULAR_DEGREE = 4


def build_angular_basis(direction: Array, lmax: int) -> Array:
    r"""Build normalized real Cartesian harmonics through degree four.

    For vectors :math:`u` and :math:`v`, each degree block obeys

    .. math::

       B_\ell(u)\cdot B_\ell(v)
       =(\lVert u\rVert\lVert v\rVert)^\ell
        P_\ell\left(
        \frac{u\cdot v}{\lVert u\rVert\lVert v\rVert}\right).

    Parameters
    ----------
    direction
        Regularized edge directions with shape ``(E, 3)``.
    lmax
        Maximum angular degree. Supported values are zero through four.

    Returns
    -------
    Array
        Concatenated degree blocks with shape ``(E, (lmax + 1) ** 2)``.

    Raises
    ------
    ValueError
        If ``lmax`` is outside the supported range.
    """
    xp = array_api_compat.array_namespace(direction)
    return xp.concat(harmonic_blocks(direction, lmin=0, lmax=lmax), axis=-1)


def harmonic_blocks(direction: Array, *, lmin: int, lmax: int) -> list[Array]:
    """Evaluate real solid harmonics over a contiguous range of degrees.

    Parameters
    ----------
    direction
        Cartesian vectors with shape ``(..., 3)``. The squared norm in the
        polynomials preserves homogeneity for non-unit vectors.
    lmin, lmax
        First and last degrees, inclusive, between zero and four.

    Returns
    -------
    list[Array]
        One block per degree in ascending order, each with shape
        ``(..., 2 * degree + 1)``.
    """
    if lmax < 0 or lmax > MAX_ANGULAR_DEGREE:
        raise ValueError(
            f"`lmax` must be between 0 and {MAX_ANGULAR_DEGREE}, got {lmax}"
        )
    if not 0 <= lmin <= lmax:
        raise ValueError(f"`lmin` must be between 0 and {lmax}, got {lmin}")
    xp = array_api_compat.array_namespace(direction)
    x, y, z = direction[..., 0], direction[..., 1], direction[..., 2]
    squared_norm = x * x + y * y + z * z
    blocks = []
    if lmin == 0:
        blocks.append(xp.ones_like(x)[..., None])
    if lmin <= 1 <= lmax:
        blocks.append(xp.stack([x, y, z], axis=-1))
    if lmin <= 2 <= lmax:
        sqrt_three = math.sqrt(3.0)
        blocks.append(
            xp.stack(
                [
                    sqrt_three * x * y,
                    sqrt_three * y * z,
                    0.5 * (3.0 * z * z - squared_norm),
                    sqrt_three * x * z,
                    0.5 * sqrt_three * (x * x - y * y),
                ],
                axis=-1,
            )
        )
    if lmin <= 3 <= lmax:
        blocks.append(
            xp.stack(
                [
                    math.sqrt(5.0 / 8.0) * y * (3.0 * x * x - y * y),
                    math.sqrt(15.0) * x * y * z,
                    math.sqrt(3.0 / 8.0) * y * (5.0 * z * z - squared_norm),
                    0.5 * z * (5.0 * z * z - 3.0 * squared_norm),
                    math.sqrt(3.0 / 8.0) * x * (5.0 * z * z - squared_norm),
                    0.5 * math.sqrt(15.0) * z * (x * x - y * y),
                    math.sqrt(5.0 / 8.0) * x * (x * x - 3.0 * y * y),
                ],
                axis=-1,
            )
        )
    if lmin <= 4 <= lmax:
        z_squared = z * z
        x2_minus_y2 = x * x - y * y
        blocks.append(
            xp.stack(
                [
                    0.5 * math.sqrt(35.0) * x * y * x2_minus_y2,
                    0.25 * math.sqrt(70.0) * y * z * (3.0 * x * x - y * y),
                    0.5 * math.sqrt(5.0) * x * y * (7.0 * z_squared - squared_norm),
                    0.25
                    * math.sqrt(10.0)
                    * y
                    * z
                    * (7.0 * z_squared - 3.0 * squared_norm),
                    0.125
                    * (
                        35.0 * z_squared * z_squared
                        - 30.0 * z_squared * squared_norm
                        + 3.0 * squared_norm * squared_norm
                    ),
                    0.25
                    * math.sqrt(10.0)
                    * x
                    * z
                    * (7.0 * z_squared - 3.0 * squared_norm),
                    0.25
                    * math.sqrt(5.0)
                    * x2_minus_y2
                    * (7.0 * z_squared - squared_norm),
                    0.25 * math.sqrt(70.0) * x * z * (x * x - 3.0 * y * y),
                    0.125 * math.sqrt(35.0) * (x**4 - 6.0 * x * x * y * y + y**4),
                ],
                axis=-1,
            )
        )
    return blocks


def packed_l2_to_stf(packed: Array) -> Array:
    r"""Convert normalized degree-two coefficients to STF matrices.

    The conversion preserves

    .. math::

       p\cdot q = \operatorname{STF}(p):\operatorname{STF}(q).

    Parameters
    ----------
    packed
        Degree-two coefficients with shape ``(..., 5)``.

    Returns
    -------
    Array
        Symmetric-traceless matrices with shape ``(..., 3, 3)``.
    """
    xp = array_api_compat.array_namespace(packed)
    inv_sqrt_two = 1.0 / math.sqrt(2.0)
    inv_sqrt_six = 1.0 / math.sqrt(6.0)
    q0, q1, q2, q3, q4 = (packed[..., index] for index in range(5))
    qxy = q0 * inv_sqrt_two
    qyz = q1 * inv_sqrt_two
    qxz = q3 * inv_sqrt_two
    qxx = -q2 * inv_sqrt_six + q4 * inv_sqrt_two
    qyy = -q2 * inv_sqrt_six - q4 * inv_sqrt_two
    qzz = 2.0 * q2 * inv_sqrt_six
    return xp.stack(
        [
            xp.stack([qxx, qxy, qxz], axis=-1),
            xp.stack([qxy, qyy, qyz], axis=-1),
            xp.stack([qxz, qyz, qzz], axis=-1),
        ],
        axis=-2,
    )
