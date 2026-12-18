# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np

from deepmd.dpmodel.descriptor import (
    DescrptSeA,
)
from deepmd.dpmodel.utils.nlist import (
    extend_input_and_build_neighbor_list,
)

from ...seed import (
    GLOBAL_SEED,
)
from .case_single_frame_with_nlist import (
    TestCaseSingleFrameWithNlist,
)


class TestDescrptSeA(unittest.TestCase, TestCaseSingleFrameWithNlist):
    def setUp(self) -> None:
        TestCaseSingleFrameWithNlist.setUp(self)

    def test_self_consistency(
        self,
    ) -> None:
        rng = np.random.default_rng(GLOBAL_SEED)
        nf, nloc, nnei = self.nlist.shape
        davg = rng.normal(size=(self.nt, nnei, 4))
        dstd = rng.normal(size=(self.nt, nnei, 4))
        dstd = 0.1 + np.abs(dstd)

        em0 = DescrptSeA(self.rcut, self.rcut_smth, self.sel)
        em0.davg = davg
        em0.dstd = dstd
        em1 = DescrptSeA.deserialize(em0.serialize())
        mm0 = em0.call(self.coord_ext, self.atype_ext, self.nlist)
        mm1 = em1.call(self.coord_ext, self.atype_ext, self.nlist)
        for ii in [0, 1, 4]:
            np.testing.assert_allclose(mm0[ii], mm1[ii])

    def test_two_side_atom_order(self) -> None:
        rng = np.random.default_rng(GLOBAL_SEED)
        nloc = 24
        box = 6.0 * np.eye(3).reshape(1, 9)
        coord = rng.uniform(0.0, 6.0, size=(1, nloc * 3))
        atype = np.tile([1, 0], nloc // 2).reshape(1, nloc)
        sel = [30, 30]
        coord_ext, atype_ext, _, nlist = extend_input_and_build_neighbor_list(
            coord, atype, self.rcut, sel, box=box
        )
        em0 = DescrptSeA(self.rcut, self.rcut_smth, sel, seed=GLOBAL_SEED)
        em1 = DescrptSeA(self.rcut, self.rcut_smth, sel, type_one_side=False)
        for ti in range(2):
            for tt in range(2):
                em1.embeddings[(ti, tt)] = em0.embeddings[(tt,)]
        for compress in [False, True]:
            if compress:
                em0.enable_compression(0.5)
                em1.enable_compression(0.5)
            mm0 = em0.call(coord_ext, atype_ext, nlist)
            mm1 = em1.call(coord_ext, atype_ext, nlist)
            np.testing.assert_allclose(mm0[0], mm1[0])
