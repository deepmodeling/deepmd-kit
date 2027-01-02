# SPDX-License-Identifier: LGPL-3.0-or-later
"""Environment values on real, vacant and virtual sites."""

from types import (
    ModuleType,
)

import array_api_compat
import array_api_strict
import numpy as np
import pytest

from deepmd.dpmodel.neighbor.environment.matrix import (
    EnvMat,
    compute_smooth_weight,
)


@pytest.mark.parametrize(("xp", "width"), [(np, 1), (np, 4), (array_api_strict, 4)])
def test_environment_rows(xp: ModuleType, width: int) -> None:
    """The cutoff midpoint has weight 1/2 and the protected distance is 2."""
    coord = xp.asarray([[0, 0, 0, 1.5, 0, 0, 0, 0, 0]], dtype=xp.float64)
    types = xp.asarray([[0, 1, -1]], dtype=xp.int64)
    slots = xp.asarray([[[1, -1], [0, -1], [-1, -1]]], dtype=xp.int64)
    mean = np.arange(1, 17, dtype=np.float64).reshape(2, 2, 4)[:, :, :width]
    std = np.full_like(mean, 2.0)
    raw = np.zeros((2, 2, 4))
    raw[:, 0] = [[0.25, 0.1875, 0, 0], [0.25, -0.1875, 0, 0]]
    expected = (raw[:, :, :width] - mean) / std

    env = EnvMat.deserialize(EnvMat(2.0, 1.0, protection=0.5).serialize())
    matrix, vectors, switch = env(
        coord, types, slots, xp.asarray(mean), xp.asarray(std), radial_only=width == 1
    )
    for value in (matrix, vectors, switch):
        assert array_api_compat.array_namespace(
            value
        ) is array_api_compat.array_namespace(coord)
        assert array_api_compat.device(value) == array_api_compat.device(coord)
        assert value.dtype == coord.dtype
        np.testing.assert_array_equal(np.asarray(value)[0, 2], 0)
    np.testing.assert_array_equal(np.asarray(matrix)[0, :2], expected)
    np.testing.assert_array_equal(np.asarray(vectors)[0, :2, 0, 0], [1.5, -1.5])
    np.testing.assert_array_equal(np.asarray(vectors)[:, :, 1], 0)
    np.testing.assert_array_equal(np.asarray(switch)[0, :2, :, 0], [[0.5, 0], [0.5, 0]])


def test_short_half_precision_displacement() -> None:
    """The distance is representable even though its square rounds to zero."""
    coord = np.array([[[0, 0, 0], [1e-4, 0, 0]]], dtype=np.float16)
    row, _, _ = EnvMat(6, 5)(coord, np.array([[0, 0]]), np.array([[[1]]]))
    expected = np.array([1, 1, 0, 0]) / float(coord[0, 1, 0])
    np.testing.assert_array_equal(row[0, 0, 0], expected.astype(np.float16))


def test_virtual_center_with_zero_placeholder_scale() -> None:
    """Masking before division avoids hidden NaN values on empty centers."""
    xp = array_api_strict
    coord = xp.zeros((1, 3), dtype=xp.float64)
    types = xp.asarray([[-1]], dtype=xp.int64)
    slots = xp.asarray([[[-1]]], dtype=xp.int64)
    mean = xp.ones((1, 1, 4), dtype=coord.dtype)
    for field in EnvMat(2.0, 0.5)(coord, types, slots, mean, xp.zeros_like(mean)):
        np.testing.assert_array_equal(np.asarray(field), 0)
        assert field.dtype == coord.dtype and field.device == coord.device
        assert array_api_compat.array_namespace(field) is xp


def test_smooth_weight_endpoints() -> None:
    xp = array_api_strict
    distance = xp.arange(8, dtype=xp.float64)
    weight = compute_smooth_weight(distance, 4.0, 6.0)
    assert array_api_compat.array_namespace(weight) is xp
    assert weight.dtype == distance.dtype and weight.device == distance.device
    np.testing.assert_array_equal(np.asarray(weight), [1, 1, 1, 1, 1, 0.5, 0, 0])
    near = np.array([5.988715], dtype=np.float32)
    u = (near.astype(np.float64) - 0.5) / 5.5
    expected = 1 - 10 * u**3 + 15 * u**4 - 6 * u**5
    np.testing.assert_allclose(
        compute_smooth_weight(near, 0.5, 6.0), expected, rtol=5e-7
    )
    outside = np.array([0.1, 0.2, 4.9, 5.0], dtype=np.float32)
    np.testing.assert_array_equal(
        compute_smooth_weight(outside, 0.2, 4.9), [1, 1, 0, 0]
    )
