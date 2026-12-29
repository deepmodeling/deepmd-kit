# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np

from deepmd.dpmodel.descriptor import (
    DescrptDPA1,
    DescrptSeA,
    DescrptSeAttenV2,
)

from ...seed import (
    GLOBAL_SEED,
)
from .case_single_frame_with_nlist import (
    TestCaseSingleFrameWithNlist,
)


class TestDescrptDPA1(unittest.TestCase, TestCaseSingleFrameWithNlist):
    def setUp(self) -> None:
        TestCaseSingleFrameWithNlist.setUp(self)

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
            rng.normal(size=shape), 0.1 + np.abs(rng.normal(size=shape))
        )
        restored = DescrptDPA1.deserialize(descriptor.serialize())
        self.assertEqual(restored.get_numb_attn_layer(), 2)
        inputs = self.coord_ext, self.atype_ext, self.nlist
        expected = descriptor.call(*inputs)
        actual = restored.call(*inputs)
        single = restored.call(*(value[:1] for value in inputs))
        for index in (0, 1, 4):
            np.testing.assert_allclose(actual[index], expected[index])
            np.testing.assert_allclose(actual[index][:1], single[index])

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
                self.assertTrue(cls.deserialize(data).uses_graph_lower())
                descriptor.disable_graph_lower()
                restored = cls.deserialize(descriptor.serialize())
                self.assertFalse(restored.uses_graph_lower())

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

        actual = descriptor.call(self.coord_ext, self.atype_ext, self.nlist)
        expected = restored.call(self.coord_ext, self.atype_ext, self.nlist)

        self.assertEqual(restored.se_atten.lmax, 2)
        self.assertEqual(restored.get_numb_attn_layer(), 0)
        for index in (0, 1, 4):
            np.testing.assert_allclose(actual[index], expected[index])

    def test_tebd_compression_slots_declared(self) -> None:
        """Tebd-compression slots are class properties, not runtime accidents.

        ``type_embd_data``/``tebd_compress`` must be declared (defaulted)
        in ``__init__`` of tebd-family descriptors so their presence does
        not depend on whether compression was ever enabled. The jax
        restore walker (``deepmd/jax/utils/serialization.py``) relies on
        ``hasattr(obj, "tebd_compress")`` as a family-membership test, so
        a non-tebd descriptor (e.g. ``DescrptSeA``) must never carry
        either attribute (see issue #5897).
        """
        em0 = DescrptDPA1(self.rcut, self.rcut_smth, self.sel, ntypes=2)
        self.assertIsNone(em0.type_embd_data)
        self.assertFalse(em0.tebd_compress)
        self.assertIsNone(em0.se_atten.type_embd_data)
        self.assertFalse(em0.se_atten.tebd_compress)

        se_a = DescrptSeA(self.rcut, self.rcut_smth, self.sel)
        self.assertFalse(hasattr(se_a, "type_embd_data"))
        self.assertFalse(hasattr(se_a, "tebd_compress"))
