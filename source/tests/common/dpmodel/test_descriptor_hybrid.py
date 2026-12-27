# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np

from deepmd.dpmodel.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.dpmodel.descriptor.hybrid import (
    DescrptHybrid,
)
from deepmd.dpmodel.descriptor.se_e2_a import (
    DescrptSeA,
)
from deepmd.dpmodel.descriptor.se_r import (
    DescrptSeR,
)

from ...seed import (
    GLOBAL_SEED,
)
from .case_single_frame_with_nlist import (
    TestCaseSingleFrameWithNlist,
)


class TestDescrptHybrid(unittest.TestCase, TestCaseSingleFrameWithNlist):
    def setUp(self) -> None:
        TestCaseSingleFrameWithNlist.setUp(self)

    def test_hybrid_statistics_and_cutoffs(self) -> None:
        sea = DescrptSeA(self.rcut, self.rcut_smth, self.sel, seed=GLOBAL_SEED)
        attention = DescrptDPA1(
            self.rcut,
            self.rcut_smth,
            sum(self.sel) - 1,
            ntypes=self.nt,
            seed=GLOBAL_SEED,
        )
        radial = DescrptSeR(self.rcut / 2, self.rcut_smth / 2, [3, 1], seed=GLOBAL_SEED)
        hybrid = DescrptHybrid(list=[sea, attention, radial])
        self.assertAlmostEqual(hybrid.get_env_protection(), 0.0)
        self.assertAlmostEqual(hybrid.get_rcut_smth(), self.rcut_smth / 2)

        rng = np.random.default_rng(GLOBAL_SEED)
        mean, std = hybrid.get_stat_mean_and_stddev()
        hybrid.set_stat_mean_and_stddev(
            [rng.normal(size=value.shape) for value in mean],
            [0.1 + np.abs(rng.normal(size=value.shape)) for value in std],
        )
        restored = DescrptHybrid.deserialize(hybrid.serialize())
        expected = hybrid.call(self.coord_ext, self.atype_ext, self.nlist)
        actual = restored.call(self.coord_ext, self.atype_ext, self.nlist)
        for index in (0, 1):
            np.testing.assert_allclose(actual[index], expected[index])

    def test_inconsistent_protection(self) -> None:
        sea = DescrptSeA(self.rcut, self.rcut_smth, self.sel)
        radial = DescrptSeR(
            self.rcut / 2, self.rcut_smth / 2, [3, 1], env_protection=0.1
        )
        with self.assertRaisesRegex(ValueError, "protection"):
            DescrptHybrid(list=[sea, radial]).get_env_protection()
