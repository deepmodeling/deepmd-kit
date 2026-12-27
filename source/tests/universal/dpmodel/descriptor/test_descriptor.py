# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np

from deepmd.dpmodel.descriptor import (
    DescrptDPA1,
    DescrptDPA2,
    DescrptDPA3,
    DescrptHybrid,
    DescrptSeA,
    DescrptSeR,
    DescrptSeT,
    DescrptSeTTebd,
)
from deepmd.dpmodel.descriptor.repflows import (
    DescrptBlockRepflows,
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
    DescriptorParamDPA1,
    DescriptorParamDPA2,
    DescriptorParamDPA3,
    DescriptorParamHybrid,
    DescriptorParamHybridMixed,
    DescriptorParamHybridMixedTTebd,
    DescriptorParamSeA,
    DescriptorParamSeR,
    DescriptorParamSeT,
    DescriptorParamSeTTebd,
    DescriptorTest,
)
from ..backend import (
    DPTestCase,
)


@parameterized(
    (
        (DescriptorParamSeA, DescrptSeA),
        (DescriptorParamSeR, DescrptSeR),
        (DescriptorParamSeT, DescrptSeT),
        (DescriptorParamSeTTebd, DescrptSeTTebd),
        (DescriptorParamDPA1, DescrptDPA1),
        (DescriptorParamDPA2, DescrptDPA2),
        (DescriptorParamDPA3, DescrptDPA3),
        (DescriptorParamHybrid, DescrptHybrid),
        (DescriptorParamHybridMixed, DescrptHybrid),
        (DescriptorParamHybridMixedTTebd, DescrptHybrid),
    )  # class_param & class
)
@unittest.skipIf(TEST_DEVICE != "cpu" and CI, "Only test on CPU.")
class TestDescriptorDP(DescriptorTest, DPTestCase, unittest.TestCase):
    pass


class TestDPA3StaticDynamicSelDP(unittest.TestCase, TestCaseSingleFrameWithNlist):
    """Check that the internal static dynamic layout is value-equivalent."""

    def setUp(self) -> None:
        TestCaseSingleFrameWithNlist.setUp(self)

    def _make_dpa3(
        self,
        use_static_dynamic_sel: bool,
        *,
        use_loc_mapping: bool,
    ) -> DescrptDPA3:
        # The switch is intentionally class-level and internal, so tests toggle
        # it only around construction and then restore the previous backend mode.
        old_use_static_dynamic_sel = DescrptBlockRepflows._use_static_dynamic_sel
        DescrptBlockRepflows._use_static_dynamic_sel = use_static_dynamic_sel
        try:
            return DescrptDPA3(
                **DescriptorParamDPA3(
                    self.nt,
                    self.rcut,
                    self.rcut_smth,
                    self.sel,
                    ["O", "H"],
                    smooth_edge_update=True,
                    use_dynamic_sel=True,
                    use_loc_mapping=use_loc_mapping,
                )
            )
        finally:
            DescrptBlockRepflows._use_static_dynamic_sel = old_use_static_dynamic_sel

    def test_static_dynamic_sel_matches_packed_dynamic_sel(self) -> None:
        for use_loc_mapping in (True, False):
            packed = self._make_dpa3(
                False,
                use_loc_mapping=use_loc_mapping,
            )
            static = self._make_dpa3(
                True,
                use_loc_mapping=use_loc_mapping,
            )

            packed_out = packed(
                self.coord_ext,
                self.atype_ext,
                self.nlist,
                mapping=self.mapping,
            )
            static_out = static(
                self.coord_ext,
                self.atype_ext,
                self.nlist,
                mapping=self.mapping,
            )

            np.testing.assert_allclose(packed_out[0], static_out[0], atol=self.atol)
            np.testing.assert_allclose(packed_out[1], static_out[1], atol=self.atol)

            # Static dynamic selection keeps all edge slots.  Masking out padding
            # should recover the compact dynamic edge/h2/sw tensors exactly:
            #   compact_edges == static_edges[nlist != -1].
            valid_edge_mask = np.reshape(self.nlist != -1, (-1,))
            assert static_out[2].shape[0] == self.nf * self.nloc * sum(self.sel)
            np.testing.assert_allclose(
                packed_out[2], static_out[2][valid_edge_mask], atol=self.atol
            )
            np.testing.assert_allclose(
                packed_out[3], static_out[3][valid_edge_mask], atol=self.atol
            )
            np.testing.assert_allclose(
                packed_out[4], static_out[4][valid_edge_mask], atol=self.atol
            )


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
