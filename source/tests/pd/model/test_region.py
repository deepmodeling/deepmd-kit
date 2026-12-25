# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np
import paddle

from deepmd.pd.utils.region import (
    inter2phys,
    to_face_distance,
)

from ...seed import (
    GLOBAL_SEED,
)

dtype = paddle.float64


class TestRegion(unittest.TestCase):
    def setUp(self):
        self.cell = paddle.to_tensor(
            [[1, 0, 0], [0.4, 0.8, 0], [0.1, 0.3, 2.1]], dtype=dtype, place="cpu"
        )
        self.cell = self.cell.unsqueeze(0).unsqueeze(0)
        self.cell = paddle.tile(self.cell, [4, 5, 1, 1])
        self.prec = 9e-8

    def test_inter_to_phys(self):
        generator = paddle.seed(GLOBAL_SEED)
        inter = paddle.rand([4, 5, 3, 3], dtype=dtype).to(device="cpu")
        phys = inter2phys(inter, self.cell)
        for ii in range(4):
            for jj in range(5):
                expected_phys = paddle.matmul(inter[ii, jj], self.cell[ii, jj])
                np.testing.assert_allclose(
                    phys[ii, jj].numpy(),
                    expected_phys.numpy(),
                    rtol=self.prec,
                    atol=self.prec,
                )

    def test_to_face_dist(self):
        cell0 = self.cell[0][0].numpy()
        vol = np.linalg.det(cell0)
        # area of surfaces xy, xz, yz
        sxy = np.linalg.norm(np.cross(cell0[0], cell0[1]))
        sxz = np.linalg.norm(np.cross(cell0[0], cell0[2]))
        syz = np.linalg.norm(np.cross(cell0[1], cell0[2]))
        # vol / area gives distance
        dz = vol / sxy
        dy = vol / sxz
        dx = vol / syz
        expected = paddle.to_tensor([dx, dy, dz], place="cpu")
        dists = to_face_distance(self.cell)
        for ii in range(4):
            for jj in range(5):
                np.testing.assert_allclose(
                    dists[ii][jj].numpy(),
                    expected.numpy(),
                    rtol=self.prec,
                    atol=self.prec,
                )

    def test_to_face_dist_left_handed(self):
        # swapping two lattice vectors describes the same lattice with a
        # negative determinant; the face distances must stay positive
        perm = paddle.to_tensor([1, 0, 2], place="cpu")
        expected = to_face_distance(self.cell)
        left_handed = paddle.index_select(self.cell, perm, axis=2)
        self.assertLess(np.linalg.det(left_handed[0][0].numpy()), 0.0)
        dists = to_face_distance(left_handed)
        np.testing.assert_allclose(
            dists.numpy(),
            paddle.index_select(expected, perm, axis=2).numpy(),
            rtol=self.prec,
            atol=self.prec,
        )
