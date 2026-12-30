# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np

from deepmd.dpmodel.neighbor.region import (
    inter2phys,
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
    heights = 1 / np.linalg.norm(np.linalg.inv(cells), axis=-2)
    np.testing.assert_allclose(to_face_distance(cells), heights, rtol=1e-8, atol=1e-8)
