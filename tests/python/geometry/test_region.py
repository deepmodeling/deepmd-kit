# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import pytest

from deepmd.dpmodel.neighbor.region import (
    image_bounds,
    inter2phys,
    normalize_coord,
    to_face_distance,
)


def test_batched_lattices() -> None:
    cells = np.array(
        [
            [[1, 0, 0], [0.4, 0.8, 0], [0.1, 0.3, 2.1]],
            [[0, 2, 0], [-3, 0, 0], [0, 0, 4]],
        ]
    )[None]
    fractional = np.array([[[[0.5, 0.0, 0.25]], [[0.0, -0.5, 0.5]]]])
    expected = np.array([[[[0.525, 0.075, 0.525]], [[1.5, 0.0, 2.0]]]])
    np.testing.assert_allclose(
        inter2phys(fractional, cells), expected, rtol=1e-8, atol=1e-8
    )
    np.testing.assert_array_equal(image_bounds(4 * np.eye(3), 4.0), [1, 1, 1])
    heights = 1 / np.linalg.norm(np.linalg.inv(cells), axis=-2)
    np.testing.assert_allclose(to_face_distance(cells), heights, rtol=1e-8, atol=1e-8)


def test_parallel_shift_preserves_skew_face() -> None:
    """The lattice vector 4a + c lies on the second cell face."""
    torch = pytest.importorskip("torch")
    cell = np.array([[26.0, 2, -3], [1, 23, 0], [1, -8, 12]])
    points = np.array([[2.0, 23 - 2**-44, 0], [2.0, 0, 0]])
    shifts = np.arange(-4, 5)[:, None, None] * (4 * cell[0] + cell[2])
    for scale in (1.0, 1.1):
        coords = (points + shifts) * scale
        box = cell * scale
        for xp in (np, torch):
            result = normalize_coord(xp.asarray(coords), xp.asarray(box))
            np.testing.assert_allclose(
                np.asarray(result),
                np.broadcast_to(points * scale, coords.shape),
                rtol=0,
                atol=1e-13,
            )


def test_point_just_inside_a_cell_face() -> None:
    """The last representable interior coordinate remains in the primary cell."""
    cell = np.diag([2.0, 8.0, 8.0])
    point = np.array([[np.nextafter(2.0, 0.0), 0.0, 0.0]])
    np.testing.assert_array_equal(normalize_coord(point, cell), point)


def test_image_derivative_ignores_unread_positions() -> None:
    torch = pytest.importorskip("torch")
    coord = torch.tensor([[4.0, 0.0, 0.0], [torch.nan, 0.0, 0.0]])
    cell = (3 * torch.eye(3)).requires_grad_()
    wrapped = normalize_coord(coord, cell)
    assert torch.isnan(wrapped[1, 0])
    (gradient,) = torch.autograd.grad(wrapped[0].square().sum(), cell)
    torch.testing.assert_close(gradient, torch.diag(torch.tensor([-2.0, 0.0, 0.0])))
