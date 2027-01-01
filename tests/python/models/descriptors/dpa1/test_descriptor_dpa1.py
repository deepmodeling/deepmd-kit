# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np
import torch

from deepmd.execution.descriptors import (
    DescrptDPA1,
    DescrptSeAttenV2,
)

from .....cases.seed import (
    GLOBAL_SEED,
)
from ..descriptor_cases import (
    DescriptorFrame,
)


class TestDescrptDPA1(DescriptorFrame, unittest.TestCase):
    def test_roundtrip_with_statistics(self) -> None:
        rng = np.random.default_rng(GLOBAL_SEED)
        shape = (self.nt, self.nlist.shape[-1], 4)
        descriptor = DescrptDPA1(
            self.rcut,
            self.rcut_smth,
            self.sel,
            ntypes=self.nt,
            attn_layer=2,
            seed=GLOBAL_SEED,
        )
        descriptor.set_stat_mean_and_stddev(
            self.coord_ext.new_tensor(rng.normal(size=shape)),
            self.coord_ext.new_tensor(0.1 + np.abs(rng.normal(size=shape))),
        )
        restored = DescrptDPA1.deserialize(descriptor.serialize())
        self.assertEqual(restored.get_numb_attn_layer(), 2)
        inputs = self.coord_ext, self.atype_ext, self.nlist
        expected = descriptor(*inputs)
        actual = restored(*inputs)
        single = restored(*(value[:1] for value in inputs))
        for index in (0, 1, 4):
            torch.testing.assert_close(
                actual[index], expected[index], rtol=1e-7, atol=0
            )
            torch.testing.assert_close(
                actual[index][:1], single[index], rtol=1e-7, atol=0
            )

    def test_graph_lower_roundtrip(self) -> None:
        """Explicit neighbor-list execution survives a descriptor round trip."""
        for cls in (DescrptDPA1, DescrptSeAttenV2):
            with self.subTest(descriptor=cls.__name__):
                descriptor = cls(
                    self.rcut,
                    self.rcut_smth,
                    self.sel,
                    ntypes=self.nt,
                    seed=GLOBAL_SEED,
                )
                data = descriptor.serialize()
                self.assertNotIn("graph_lower_disabled", data["@variables"])
                self.assertTrue(cls.deserialize(data).uses_full_neighbors())
                descriptor.select_ranked_neighbors()
                restored = cls.deserialize(descriptor.serialize())
                self.assertFalse(restored.uses_full_neighbors())

    def test_lmax_two_serialization(self) -> None:
        descriptor = DescrptDPA1(
            self.rcut,
            self.rcut_smth,
            self.sel,
            ntypes=self.nt,
            attn_layer=0,
            lmax=2,
            seed=GLOBAL_SEED,
        )
        serialized = descriptor.serialize()
        self.assertEqual(serialized["@version"], 4)
        self.assertEqual(descriptor.se_atten.serialize()["@version"], 2)
        restored = DescrptDPA1.deserialize(serialized)

        actual = descriptor(self.coord_ext, self.atype_ext, self.nlist)
        expected = restored(self.coord_ext, self.atype_ext, self.nlist)

        self.assertEqual(restored.se_atten.lmax, 2)
        self.assertEqual(restored.get_numb_attn_layer(), 0)
        for index in (0, 1, 4):
            torch.testing.assert_close(
                actual[index], expected[index], rtol=1e-7, atol=0
            )
