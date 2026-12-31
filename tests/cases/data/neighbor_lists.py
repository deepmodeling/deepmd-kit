# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np


def _permuted_frames(
    coord: np.ndarray, atype: np.ndarray, nlist: np.ndarray, perm: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Permute local atoms in the second frame and preserve padded neighbor slots."""
    rows = nlist[perm[: len(nlist)]]
    inverse = np.argsort(perm)
    return (
        np.stack((coord, coord[perm])).reshape(2, -1),
        np.stack((atype, atype[perm])),
        np.stack((nlist, np.where(rows == -1, -1, inverse[rows]))),
    )


class TestCaseSingleFrameWithNlist:
    def setUp(self, permutation: tuple[int, ...] = (2, 0, 1, 3)) -> None:
        self.nloc = 3
        self.nall = 4
        self.nf, self.nt = 2, 2
        coord = np.array(
            [[0, 0, 0], [0, 1, 0], [0, 0, 1], [0, -2, 0]], dtype=np.float64
        )
        atype = np.array([0, 0, 1, 0])
        self.coord = coord[None, : self.nloc]
        self.atype = atype[None, : self.nloc]
        self.sel = [5, 2]
        self.sel_mix = [7]
        self.natoms = [3, 3, 2, 1]
        nlist = np.array(
            [
                [1, 3, -1, -1, -1, 2, -1],
                [0, -1, -1, -1, -1, 2, -1],
                [0, 1, -1, -1, -1, -1, -1],
            ]
        )
        self.rcut = 2.2
        self.rcut_smth = 0.4
        self.perm = np.array(permutation, dtype=np.int32)
        self.coord_ext, self.atype_ext, self.nlist = _permuted_frames(
            coord, atype, nlist, self.perm
        )
        mapping = np.array([0, 1, 2, 0])
        self.mapping = np.stack((mapping, np.argsort(self.perm)[mapping[self.perm]]))
        self.atol = 1e-12


class TestCaseSingleFrameWithNlistWithVirtual:
    def setUp(self) -> None:
        coord = np.array(
            [[0, 0, 0], [0, 0, 0], [0, 1, 0], [0, 0, 1], [0, -2, 0]],
            dtype=np.float64,
        )
        atype = np.array([0, -1, 0, 1, 0])
        nlist = np.array(
            [
                [2, 4, -1, -1, -1, 3, -1],
                [-1, -1, -1, -1, -1, -1, -1],
                [0, -1, -1, -1, -1, 3, -1],
                [0, 2, -1, -1, -1, -1, -1],
            ]
        )
        perm = np.array([3, 0, 1, 2, 4], dtype=np.int32)
        self.coord_ext, self.atype_ext, self.nlist = _permuted_frames(
            coord, atype, nlist, perm
        )
        self.get_real_mapping = np.array([[0, 2, 3], [0, 1, 3]], dtype=np.int32)


class TestCaseSingleFrameWithoutNlist:
    def setUp(self) -> None:
        self.nloc = 3
        self.nf, self.nt = 1, 2
        self.coord = np.array(
            [
                [0, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
            ],
            dtype=np.float64,
        ).reshape([1, self.nloc * 3])
        self.atype = np.array([0, 0, 1], dtype=int).reshape([1, self.nloc])
        self.cell = 2.0 * np.eye(3).reshape([1, 9])
        self.sel = [16, 8]
        self.sel_mix = [24]
        self.natoms = [3, 3, 2, 1]
        self.rcut = 2.2
        self.rcut_smth = 0.4
        self.atol = 1e-12
