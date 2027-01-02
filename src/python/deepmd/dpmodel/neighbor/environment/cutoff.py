# SPDX-License-Identifier: LGPL-3.0-or-later
"""Cutoff radii and smooth polynomial envelopes for message passing."""

from __future__ import (
    annotations,
)

import math
from typing import (
    TYPE_CHECKING,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.nn.state.module import (
    Module,
)

if TYPE_CHECKING:
    from collections.abc import (
        Sequence,
    )

    from deepmd.tensors.array_api import (
        Array,
    )


def resolve_block_cutoffs(rcut: float | Sequence[float], n_blocks: int) -> list[float]:
    """Return the cutoff radius of every message-passing block.

    A descriptor that stacks ``n_blocks`` message-passing blocks accepts one
    cutoff for all of them or one cutoff per block. The neighbor graph is built
    at the largest entry; whether the entries must be ordered is a property of
    the descriptor that consumes them.

    Parameters
    ----------
    rcut : float or Sequence[float]
        A cutoff radius in Å shared by every block, or one radius per block.
    n_blocks : int
        Number of message-passing blocks.

    Returns
    -------
    list[float]
        Cutoff radius of every block in Å, with length ``n_blocks``.

    Raises
    ------
    ValueError
        If ``n_blocks`` is not a positive integer, if a sequence does not hold
        exactly ``n_blocks`` entries, or if a cutoff is not finite and positive.
    """
    if isinstance(n_blocks, bool) or int(n_blocks) != n_blocks or n_blocks < 1:
        raise ValueError(f"`n_blocks` must be a positive integer, got {n_blocks!r}")
    n_blocks = int(n_blocks)
    if np.isscalar(rcut):
        cutoffs = [float(rcut)] * n_blocks
    else:
        cutoffs = [float(radius) for radius in rcut]
        if len(cutoffs) != n_blocks:
            raise ValueError(
                f"Expected a scalar rcut or a sequence of {n_blocks} cutoffs. "
                f"Got a sequence of length {len(cutoffs)}."
            )
    if any(not math.isfinite(radius) or radius <= 0.0 for radius in cutoffs):
        raise ValueError(
            f"Every cutoff in `rcut` must be finite and positive, got {rcut!r}"
        )
    return cutoffs


def series_coefficients(exponent: int) -> tuple[float, ...]:
    """Return the positive binomial coefficients of the C³ envelope series."""
    return tuple(float(math.comb(k + 3, 3)) for k in range(exponent))


_DEFAULT_COEFFICIENTS = series_coefficients(5)


def c3_envelope(
    distance: Array,
    rcut: float | Array,
    coefficients: tuple[float, ...] = _DEFAULT_COEFFICIENTS,
) -> Array:
    """Evaluate the C³ cutoff envelope in the input distance dtype.

    Distances and the cutoff are in Å. Coefficients are ordered by ascending
    power of the scaled distance and default to the exponent-five envelope.
    """
    xp = array_api_compat.array_namespace(distance)
    u = xp.clip((rcut - distance) / rcut, min=0.0, max=1.0)
    x = 1.0 - u
    # Start Horner evaluation with a scalar to avoid allocating a
    # constant array of the full edge count.
    series = coefficients[-1]
    for coefficient in reversed(coefficients[:-1]):
        series = coefficient + x * series
    return u**4 * series


class C3CutoffEnvelope(Module):
    """
    C^3-continuous polynomial cutoff envelope function.

    This envelope provides a smooth transition to zero at the cutoff radius,
    ensuring continuity of the function value and the first three derivatives.

    Notes
    -----
    For scaled distance ``x = r / rcut`` and ``u = 1 - x``, the envelope is
    evaluated in the cancellation-free form::

        E_p(x) = u^4 * sum(comb(k + 3, 3) * x^k, k=0..p-1),  for x < 1
        E_p(x) = 0,                                             for x >= 1

    This positive-coefficient factorization satisfies::

        E(0) = 1,    E(1) = 0
        E'(1) = 0,   E''(1) = 0,   E'''(1) = 0

    For the default exponent ``p=5``::

        E_5(x) = u^4 * (1 + 4*x + 10*x^2 + 20*x^3 + 35*x^4)

    Parameters
    ----------
    rcut : float
        Cutoff radius in Å.
    exponent : int, optional
        Polynomial exponent (p), must be positive. Default is 5.

    Attributes
    ----------
    rcut : float
        Cutoff radius in Å.
    p : int
        Polynomial exponent.
    """

    def __init__(
        self,
        rcut: float,
        exponent: int = 5,
    ) -> None:
        super().__init__()
        if rcut <= 0.0:
            raise ValueError("`rcut` must be positive")
        if exponent <= 0:
            raise ValueError("`exponent` must be positive")
        self.rcut = float(rcut)
        self.p = int(exponent)
        self._coefficients = series_coefficients(self.p)

    @property
    def coefficients(self) -> tuple[float, ...]:
        """Return the polynomial coefficients in ascending order of degree."""
        return self._coefficients

    def call(self, dst: Array, rcut: float | None = None) -> Array:
        """Evaluate the envelope in the input distance dtype."""
        radius = self.rcut if rcut is None else rcut
        return c3_envelope(dst, radius, self._coefficients)
