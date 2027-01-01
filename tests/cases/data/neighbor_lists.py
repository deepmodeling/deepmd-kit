# SPDX-License-Identifier: LGPL-3.0-or-later

import numpy as np
import torch

from deepmd.tensors.device import (
    default_device,
)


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


class DPA4Frame(TestCaseSingleFrameWithNlist):
    """Two permutations of local atoms and a periodic image with its owner."""

    def setup_method(self) -> None:
        super().setUp()
        self.device = default_device()

    def inputs(
        self, dtype: torch.dtype = torch.float64
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.coord_ext, dtype=dtype, device=self.device),
            torch.tensor(self.atype_ext, dtype=torch.int64, device=self.device),
            torch.tensor(self.nlist, dtype=torch.int64, device=self.device),
            torch.tensor(self.mapping, dtype=torch.int64, device=self.device),
        )
