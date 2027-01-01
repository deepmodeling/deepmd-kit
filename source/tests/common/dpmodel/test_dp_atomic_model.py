# SPDX-License-Identifier: LGPL-3.0-or-later
import itertools
import unittest

import numpy as np

from deepmd.dpmodel.atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.descriptor import (
    DescrptSeA,
)
from deepmd.dpmodel.fitting import (
    InvarFitting,
)
from deepmd.dpmodel.neighbor.nlist import (
    apply_pair_exclusion_nlist,
)

from .case_single_frame_with_nlist import (
    TestCaseSingleFrameWithNlist,
    TestCaseSingleFrameWithNlistWithVirtual,
)


class TestDPAtomicModel(unittest.TestCase, TestCaseSingleFrameWithNlist):
    def setUp(self) -> None:
        TestCaseSingleFrameWithNlist.setUp(self)

        descriptor = DescrptSeA(self.rcut, self.rcut_smth, self.sel, seed=1)
        fitting = InvarFitting(
            "energy",
            self.nt,
            descriptor.get_dim_out(),
            1,
            mixed_types=descriptor.mixed_types(),
            seed=2,
        )
        self.model = DPAtomicModel(descriptor, fitting, type_map=["foo", "bar"])

    def test_output_and_capabilities(self) -> None:
        outputs = self.model.atomic_output_def().get_data()
        self.assertEqual(list(outputs), ["energy", "mask"])
        mask = outputs["mask"]
        self.assertEqual(mask.shape, [1])
        self.assertFalse(mask.reducible)
        self.assertFalse(mask.r_differentiable)
        self.assertFalse(mask.c_differentiable)
        self.assertFalse(self.model.supports_native_spin())
        self.assertFalse(self.model.supports_charge_spin)

    def test_exclusions_and_serialization(self) -> None:
        # Model-level pair exclusions apply when building the neighbor list.
        # A descriptor with the same exclusions consumes the original list.
        reference = DPAtomicModel.deserialize(self.model.serialize())
        for atom_excl, pair_excl in itertools.product([[], [1]], [[], [[0, 1]]]):
            reference.descriptor.reinit_exclude(pair_excl)
            reference.fitting_net.reinit_exclude(atom_excl)
            expected = reference.forward_common_atomic(
                self.coord_ext, self.atype_ext, self.nlist
            )
            self.model.reinit_atom_exclude(atom_excl)
            self.model.reinit_pair_exclude(pair_excl)
            restored = DPAtomicModel.deserialize(self.model.serialize())
            mask = ~np.isin(self.atype_ext[:, : self.nloc], atom_excl)
            for model in (self.model, restored):
                nlist = apply_pair_exclusion_nlist(
                    self.nlist, self.atype_ext, model.pair_excl
                )
                actual = model.forward_common_atomic(
                    self.coord_ext, self.atype_ext, nlist
                )
                np.testing.assert_allclose(actual["energy"], expected["energy"])
                np.testing.assert_array_equal(actual["mask"], mask)


class TestDPAtomicModelVirtualConsistency(unittest.TestCase):
    def setUp(self) -> None:
        self.case0 = TestCaseSingleFrameWithNlist()
        self.case1 = TestCaseSingleFrameWithNlistWithVirtual()
        self.case0.setUp()
        self.case1.setUp()

    def test_virtual_consistency(self) -> None:
        nf, _, _ = self.case0.nlist.shape
        ds = DescrptSeA(
            self.case0.rcut,
            self.case0.rcut_smth,
            self.case0.sel,
        )
        ft = InvarFitting(
            "energy",
            self.case0.nt,
            ds.get_dim_out(),
            1,
            mixed_types=ds.mixed_types(),
        )
        type_map = ["foo", "bar"]
        md1 = DPAtomicModel(ds, ft, type_map=type_map)

        args0 = [self.case0.coord_ext, self.case0.atype_ext, self.case0.nlist]
        args1 = [self.case1.coord_ext, self.case1.atype_ext, self.case1.nlist]

        ret0 = md1.forward_common_atomic(*args0)
        ret1 = md1.forward_common_atomic(*args1)

        for dd in range(self.case0.nf):
            np.testing.assert_allclose(
                ret0["energy"][dd],
                ret1["energy"][dd, self.case1.get_real_mapping[dd], :],
            )
        expected_mask = np.array(
            [
                [1, 0, 1, 1],
                [1, 1, 0, 1],
            ]
        )
        np.testing.assert_equal(ret1["mask"], expected_mask)
