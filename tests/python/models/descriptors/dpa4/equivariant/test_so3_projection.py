# SPDX-License-Identifier: LGPL-3.0-or-later
"""Quadrature, angular orders and frame support of the SO(3) projector."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4.equivariant.wigner import (
    WignerDCalculator,
    build_edge_quaternion,
)
from deepmd.dpmodel.descriptor.dpa4.grid.projection import (
    SO3GridProjector,
    resolve_so3_grid,
)
from deepmd.dpmodel.math.lebedev import (
    load_lebedev_rule,
)


@pytest.mark.parametrize(
    ("lmax", "kmax", "precision", "expected"),
    [
        (1, 1, None, (3, 6, 4)),
        (2, 0, None, (7, 26, 1)),
        (2, 2, None, (7, 26, 7)),
        (3, 1, None, (9, 38, 4)),
        (2, 1, 9, (9, 38, 4)),
    ],
)
def test_quadrature(
    lmax: int, kmax: int, precision: int | None, expected: tuple[int, int, int]
) -> None:
    """Quadratic products require degree 3*lmax and 3*kmax+1 azimuthal points."""
    assert resolve_so3_grid(lmax, kmax=kmax, lebedev_precision=precision) == expected


def test_invalid_grid() -> None:
    with pytest.raises(ValueError, match="not packaged"):
        resolve_so3_grid(2, kmax=1, lebedev_precision=999999)
    with pytest.raises(ValueError, match="non-negative"):
        resolve_so3_grid(2, kmax=-1)


@pytest.mark.parametrize(
    ("lmax", "mmax", "kmax"),
    [(1, 1, 1), (2, 2, 2), (3, 1, 1), (6, 6, 1), (6, 6, 0)],
)
def test_frame_projection(lmax: int, mmax: int, kmax: int) -> None:
    """The grid recovers supported coefficients and annihilates |k| > l."""
    projector = SO3GridProjector(lmax=lmax, mmax=mmax, kmax=kmax, precision="float64")
    # Packed rows enumerate m inside each degree and k inside each (l, m).
    degrees = np.arange(lmax + 1)
    rows = np.repeat(degrees, 2 * np.minimum(degrees, mmax) + 1)
    frames = [0, -1, 1, -2, 2][: 2 * kmax + 1]
    assert projector.frame_set == frames
    legal = (np.abs(frames) <= rows[:, None]).ravel()
    rng = np.random.default_rng(8100 + lmax)
    x = rng.standard_normal((2, legal.size, 2))
    y = projector.from_grid(projector.to_grid(x))
    # Accumulated float64 error in the Wigner-D products reaches 1e-12 at l=6.
    np.testing.assert_allclose(y[:, legal], x[:, legal], atol=1e-11, rtol=1e-11)
    np.testing.assert_array_equal(y[:, ~legal], 0.0)
    np.testing.assert_array_equal(projector.to_grid_mat.cpu().numpy()[:, ~legal], 0.0)


def test_zonal_column() -> None:
    """With kmax=0 the single frame equals the zonal Wigner-D column."""
    projector = SO3GridProjector(lmax=6, kmax=0, precision="float64")
    assert projector.n_frames == 1
    points, _ = load_lebedev_rule(projector.lebedev_precision)
    edge_quaternion = build_edge_quaternion(points, eps=1e-14)
    zonal = WignerDCalculator(6, precision="float64").forward_zonal(
        edge_quaternion, lmin=1
    )
    matrix = projector.to_grid_mat.cpu().numpy()
    np.testing.assert_allclose(matrix[:, 0], 1.0, atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(matrix[:, 1:], zonal, atol=1e-14, rtol=1e-14)


def test_zonal_projection_starts_with_even_degree() -> None:
    """Skipping the preceding odd degree preserves the rows of the degree pair."""
    rotation = WignerDCalculator(4, precision="float64")
    directions = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 2.0, 3.0]])
    quaternion = build_edge_quaternion(directions, eps=1e-14)
    matrix, _ = rotation(quaternion)
    np.testing.assert_allclose(
        rotation.forward_zonal(quaternion, lmin=4),
        matrix[:, 20, 16:25],
        atol=1e-14,
        rtol=1e-14,
    )


def test_projection_record() -> None:
    """The stored quadrature and layout reproduce both matrices without saving them."""
    config = {
        "lmax": 3,
        "mmax": 1,
        "kmax": 2,
        "precision": "float64",
        "lebedev_precision": 11,
        "coefficient_layout": "m_major",
    }
    projector = SO3GridProjector(**config)
    data = projector.serialize()
    assert data["@class"] == "SO3GridProjector"
    assert data["@version"] == 1
    assert data["config"] == config
    assert not data["@variables"]
    restored = SO3GridProjector.deserialize(data)
    torch.testing.assert_close(
        restored.to_grid_mat, projector.to_grid_mat, rtol=0, atol=0
    )
    torch.testing.assert_close(
        restored.from_grid_mat, projector.from_grid_mat, rtol=0, atol=0
    )
    assert restored.frame_set == projector.frame_set
