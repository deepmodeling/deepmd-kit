# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for the DPA4 SO(3) grid resolver."""

import pytest

from deepmd.dpmodel.descriptor.dpa4_nn.projection import (
    resolve_so3_grid,
)
from deepmd.dpmodel.utils.lebedev import (
    LEBEDEV_PRECISION_TO_NPOINTS,
)


@pytest.mark.parametrize(
    "lmax,kmax",  # max angular momentum, frame-index half-width
    [(1, 1), (2, 1), (2, 2), (3, 1), (3, 2)],
)
def test_resolve_so3_grid(lmax: int, kmax: int) -> None:
    precision, n_s2, n_gamma = resolve_so3_grid(lmax, kmax=kmax)
    assert precision in LEBEDEV_PRECISION_TO_NPOINTS
    assert precision >= 3 * lmax
    assert n_s2 == LEBEDEV_PRECISION_TO_NPOINTS[precision]
    assert n_gamma == 3 * kmax + 1


def test_resolve_so3_grid_kmax_zero() -> None:
    """kmax=0 collapses the gamma grid to a single sample (n_gamma=1)."""
    precision, n_s2, n_gamma = resolve_so3_grid(2, kmax=0)
    assert precision >= 6
    assert n_s2 == LEBEDEV_PRECISION_TO_NPOINTS[precision]
    assert n_gamma == 1


def test_resolve_so3_grid_explicit_precision() -> None:
    """An explicitly supplied (packaged) Lebedev precision is honored."""
    precision = sorted(LEBEDEV_PRECISION_TO_NPOINTS)[3]
    resolved_prec, n_s2, n_gamma = resolve_so3_grid(
        2, kmax=1, lebedev_precision=precision
    )
    assert resolved_prec == precision
    assert n_s2 == LEBEDEV_PRECISION_TO_NPOINTS[precision]
    assert n_gamma == 4


def test_resolve_so3_grid_unpackaged_precision_raises() -> None:
    """An unpackaged explicit precision raises ValueError."""
    with pytest.raises(ValueError, match="not packaged"):
        resolve_so3_grid(2, kmax=1, lebedev_precision=999999)


@pytest.mark.parametrize("kmax", [-1, -2])  # negative half-width is invalid
def test_negative_kmax_raises(kmax: int) -> None:
    """The resolver rejects negative kmax."""
    with pytest.raises(ValueError, match="non-negative"):
        resolve_so3_grid(2, kmax=kmax)
