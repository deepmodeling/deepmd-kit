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
from deepmd.dpmodel.descriptor.se_t import (
    DescrptSeT,
)

from ....cases.data.neighbor_lists import (
    TestCaseSingleFrameWithNlist,
)
from ....cases.seed import (
    GLOBAL_SEED,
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
        expected = hybrid.call(self.coord_ext, self.atype_ext, self.nlist)
        self.assertEqual(hybrid.get_rotation_dim(), expected[1].shape[-2])
        restored = DescrptHybrid.deserialize(hybrid.serialize())
        actual = restored.call(self.coord_ext, self.atype_ext, self.nlist)
        for index in (0, 1):
            np.testing.assert_allclose(actual[index], expected[index])

    def test_serialization_preserves_vacant_slots(self) -> None:
        """Excluding a real neighbor leaves the networks for vacant slots intact."""
        args = (self.rcut, self.rcut_smth, self.sel)
        hybrid = DescrptHybrid(
            list=[
                DescrptSeA(
                    *args, type_one_side=False, exclude_types=[[0, 1]], seed=GLOBAL_SEED
                ),
                DescrptSeT(*args, exclude_types=[(0, 1)], seed=GLOBAL_SEED),
            ]
        )
        mean, std = hybrid.get_stat_mean_and_stddev()
        hybrid.set_stat_mean_and_stddev([np.full_like(m, 0.3) for m in mean], std)
        inputs = (self.coord_ext, self.atype_ext, self.nlist)
        expected = hybrid.call(*inputs)[0]
        restored = DescrptHybrid.deserialize(hybrid.serialize())
        for descriptor in (hybrid, restored):
            np.testing.assert_allclose(descriptor.call(*inputs)[0], expected)

    def test_zero_neighbor_capacity(self) -> None:
        """A zero-width species contributes no rows to either type of sum."""
        width = self.sel[0]
        children = (DescrptSeR, DescrptSeT)
        hybrid = DescrptHybrid(
            list=[
                cls(self.rcut, self.rcut_smth, [width, 0], seed=GLOBAL_SEED)
                for cls in children
            ]
        )
        nlist = self.nlist[..., :width]
        result, rotation, *_ = hybrid.call(self.coord_ext, self.atype_ext, nlist)
        # All surviving slots use the first species network. With default
        # statistics the center's type has no effect on its input.
        expected = [
            cls(self.rcut, self.rcut_smth, [width], seed=GLOBAL_SEED).call(
                self.coord_ext, np.zeros_like(self.atype_ext), nlist
            )[0]
            for cls in children
        ]
        np.testing.assert_allclose(result, np.concatenate(expected, axis=-1))
        self.assertIsNone(rotation)
        self.assertEqual(hybrid.get_rotation_dim(), 0)

    def test_inconsistent_protection(self) -> None:
        sea = DescrptSeA(self.rcut, self.rcut_smth, self.sel)
        radial = DescrptSeR(
            self.rcut / 2, self.rcut_smth / 2, [3, 1], env_protection=0.1
        )
        with self.assertRaisesRegex(ValueError, "protection"):
            DescrptHybrid(list=[sea, radial]).get_env_protection()
