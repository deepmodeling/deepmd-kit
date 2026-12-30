# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np

from deepmd.dpmodel import (
    descriptor,
)
from deepmd.dpmodel.descriptor import (
    DescrptDPA3,
    DescrptHybrid,
)

from ....consistent.common import (
    parameterized,
)
from ....utils import (
    CI,
    TEST_DEVICE,
)
from ...common.cases.cases import (
    TestCaseSingleFrameWithNlist,
)
from ...common.cases.descriptor.descriptor import (
    DescriptorParamDPA3,
    DescriptorTest,
    descriptor_cases,
)
from ...common.module import (
    ModuleTest,
)


@parameterized(descriptor_cases(descriptor))
@unittest.skipIf(TEST_DEVICE != "cpu" and CI, "Only test on CPU.")
class TestDescriptorDP(DescriptorTest, ModuleTest, unittest.TestCase):
    pass


class TestDPA3Layout(unittest.TestCase, TestCaseSingleFrameWithNlist):
    """Compare the compact edge list with valid entries of the dense list."""

    def setUp(self) -> None:
        TestCaseSingleFrameWithNlist.setUp(self)

    def _evaluate(
        self, *, use_dynamic_sel: bool, use_loc_mapping: bool
    ) -> tuple[np.ndarray, ...]:
        descriptor = DescrptDPA3(
            **DescriptorParamDPA3(
                self.nt,
                self.rcut,
                self.rcut_smth,
                self.sel,
                ["O", "H"],
                smooth_edge_update=True,
                use_dynamic_sel=use_dynamic_sel,
                use_loc_mapping=use_loc_mapping,
            )
        )
        return descriptor(
            self.coord_ext, self.atype_ext, self.nlist, mapping=self.mapping
        )

    def test_compact_matches_dense(self) -> None:
        valid = self.nlist != -1
        for use_loc_mapping in (True, False):
            dense = self._evaluate(
                use_dynamic_sel=False, use_loc_mapping=use_loc_mapping
            )
            packed = self._evaluate(
                use_dynamic_sel=True, use_loc_mapping=use_loc_mapping
            )
            for index, (expected, actual) in enumerate(zip(dense, packed, strict=True)):
                # The descriptor and rotation matrix retain their node axes.
                if index >= 2:
                    self.assertEqual(expected.shape[:3], self.nlist.shape)
                    expected = expected[valid]
                self.assertEqual(actual.shape, expected.shape)
                np.testing.assert_allclose(actual, expected, atol=self.atol)


class TestHybridChgSpinDefaultDP(unittest.TestCase):
    def _make_dpa3(self, default_chg_spin: list[float] | None) -> DescrptDPA3:
        return DescrptDPA3(
            **DescriptorParamDPA3(
                2,
                4.0,
                0.5,
                [6, 6],
                ["O", "H"],
                add_chg_spin_ebd=True,
                default_chg_spin=default_chg_spin,
            )
        )

    def test_shared_default_required_for_hybrid_default(self) -> None:
        shared_default = DescrptHybrid(
            list=[self._make_dpa3([5.0, 1.0]), self._make_dpa3([5.0, 1.0])]
        )
        self.assertIsNotNone(shared_default.get_default_chg_spin())
        self.assertEqual(shared_default.get_default_chg_spin(), [5.0, 1.0])

        missing_default = DescrptHybrid(
            list=[self._make_dpa3([5.0, 1.0]), self._make_dpa3(None)]
        )
        self.assertIsNone(missing_default.get_default_chg_spin())

        mismatched_default = DescrptHybrid(
            list=[self._make_dpa3([5.0, 1.0]), self._make_dpa3([6.0, 1.0])]
        )
        self.assertIsNone(mismatched_default.get_default_chg_spin())
