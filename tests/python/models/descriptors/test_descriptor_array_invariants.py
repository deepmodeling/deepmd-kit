# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np
import pytest

from deepmd.dpmodel import (
    descriptor,
)
from deepmd.dpmodel.descriptor import (
    DescrptDPA3,
)

from ....cases.data.neighbor_lists import (
    TestCaseSingleFrameWithNlist,
)
from ...support.descriptor_cases import (
    descriptor_cases,
    dpa3,
)
from ...support.descriptor_checks import (
    DescriptorTestCase,
)
from ...support.module import (
    ModuleTest,
)
from ...support.parameterized import (
    parameterized_cases,
)


@parameterized_cases(*descriptor_cases(descriptor))
@pytest.mark.cpu_ci
class TestDescriptorDP(DescriptorTestCase, ModuleTest, unittest.TestCase):
    pass


class TestDPA3Layout(unittest.TestCase, TestCaseSingleFrameWithNlist):
    """Compare the compact edge list with valid entries of the dense list."""

    def setUp(self) -> None:
        TestCaseSingleFrameWithNlist.setUp(self)

    def _evaluate(
        self, *, use_dynamic_sel: bool, use_loc_mapping: bool
    ) -> tuple[np.ndarray, ...]:
        descriptor = DescrptDPA3(
            **dpa3(
                self.rcut,
                self.rcut_smth,
                self.sel,
                ["O", "H"],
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
