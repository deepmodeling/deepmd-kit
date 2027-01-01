# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import pytest
import torch

from deepmd.atomistic.cell import (
    cell_volume,
    inter2phys,
    normalize_coord,
    phys2inter,
    to_face_distance,
    validate_cells,
)
from deepmd.dpmodel.neighbor.local.dense import (
    image_shifts,
)
from deepmd.dpmodel.neighbor.local.images import (
    image_bounds,
)
from deepmd.tensors.device import (
    default_device,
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


def test_periodic_cell_conditioning() -> None:
    """Binary row scaling separates cell orientation from conditioning."""
    cell = np.diag([2.0**500, 2.0**-500, -1.0])
    thin = np.array([[1, 0, 0], [1, 1e-7, 0], [0, 0, 1]])
    singular = np.array([[2.6, 3.2, 4.3], [2.6, 3.2, 4.3], [2.3, 4.5, 1.4]])
    # The determinant is resolvable in extended precision, but the inverse
    # denominator cancels in the first lattice and overflows in the second.
    near = np.array([[8, 7, 15], [8, 7.000000000000001, 15], [3, 10, 8]])
    extreme = np.diag([1e-200, 1e160, 1e160])
    # Cancellation must be resolved at the precision of the actual inverse.
    close = np.array([[1, 1, 0], [1, 1 + 2**-23, 0], [0, 0, 1]])
    for array in (np.asarray, lambda x: torch.as_tensor(x, device=default_device())):
        validate_cells(array(close))
        with pytest.raises(ValueError, match="periodic cell"):
            validate_cells(array(close.astype(np.float32)))
        validate_cells(array(cell), reciprocal=True)
        validate_cells(array(thin))
        with pytest.raises(ValueError, match="nearly singular"):
            validate_cells(array(thin), reciprocal=True)
        for bad in (singular, near, extreme, cell * 0, np.full_like(cell, np.nan)):
            with pytest.raises(ValueError, match="frame 1"):
                validate_cells(array(np.stack([cell, bad])))


@pytest.mark.cuda_ci
def test_cell_on_another_device() -> None:
    """Lattice normalization runs on the input GPU and restores the caller."""
    if torch.cuda.device_count() < 2:
        pytest.skip("Requires two CUDA devices")
    current = torch.cuda.current_device()
    device = torch.device("cuda", 1 if current == 0 else 0)
    cell = torch.eye(3, dtype=torch.float64, device=device)
    validate_cells(cell, reciprocal=True)
    assert torch.cuda.current_device() == current
    with pytest.raises(ValueError, match="periodic cell"):
        validate_cells(cell * 0)
    assert torch.cuda.current_device() == current


def test_image_table_extent() -> None:
    """A valid reach along each lattice vector can overflow the sort axis."""
    for xp in (np, torch):
        # A reach exceeding int64 in one frame must survive batch reduction.
        mixed = np.stack((np.diag([1e-20, 1.0, 1.0]), np.eye(3)))
        for cell in (np.eye(3) / 2048, mixed):
            with pytest.raises((ValueError, RuntimeError), match="32-bit sort range"):
                image_shifts(image_bounds(xp.asarray(cell), 1.0))
        flat = xp.asarray([2048, 0, 0])
        assert image_shifts(flat).shape == (4097, 3)


def test_parallel_shift_preserves_skew_face() -> None:
    """The lattice vector 4a + c lies on the second cell face."""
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
    coord = torch.tensor([[4.0, 0.0, 0.0], [torch.nan, 0.0, 0.0]])
    cell = (3 * torch.eye(3)).requires_grad_()
    wrapped = normalize_coord(coord, cell)
    assert torch.isnan(wrapped[1, 0])
    (gradient,) = torch.autograd.grad(wrapped[0].square().sum(), cell)
    torch.testing.assert_close(gradient, torch.diag(torch.tensor([-2.0, 0.0, 0.0])))


def test_skew_image_coordinates() -> None:
    """Both lattice orientations preserve the owner of a distant image."""
    box = torch.tensor(
        [[3, 0.25, 0.5], [0.5, 4, 1], [0, 1, 5]],
        dtype=torch.float64,
        device=default_device(),
    )
    cells = torch.stack((box, box.flip(0)))
    fractional = box.new_tensor([[0.25, 0.5, 0.125], [0.5, 0.75, 0.25]])
    shifts = box.new_tensor([[10, -11, 12], [-10, 11, -12]])
    images = (fractional + shifts) @ cells
    primary = normalize_coord(images, cells)
    torch.testing.assert_close(cell_volume(cells), box.new_full((2,), 56.625))
    torch.testing.assert_close(primary, fractional @ cells, rtol=0, atol=1e-12)
    torch.testing.assert_close(phys2inter(primary, cells), fractional.expand(2, -1, -1))
