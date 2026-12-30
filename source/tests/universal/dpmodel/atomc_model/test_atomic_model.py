# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

from deepmd.dpmodel import (
    atomic_model,
    descriptor,
    fitting,
)

from ....consistent.common import (
    parameterized_cases,
)
from ....utils import (
    CI,
    TEST_DEVICE,
)
from ...common.cases.atomic_model.atomic_model import (
    AtomicModelTest,
    ZBLAtomicModelTest,
    atomic_cases,
)
from ...common.cases.descriptor.descriptor import (
    DescriptorParamDPA1,
    DescriptorParamDPA2,
)
from ...common.module import (
    ModuleTest,
)


@parameterized_cases(*atomic_cases(descriptor, fitting))
@unittest.skipIf(TEST_DEVICE != "cpu" and CI, "Only test on CPU.")
class TestAtomicModelDP(AtomicModelTest, ModuleTest, unittest.TestCase):
    model_class = atomic_model.DPAtomicModel


@parameterized_cases(
    (descriptor.DescrptDPA1, DescriptorParamDPA1, 0),
    (descriptor.DescrptDPA2, DescriptorParamDPA2, 2),
)
@unittest.skipIf(TEST_DEVICE != "cpu" and CI, "Only test on CPU.")
class TestZBLAtomicModelDP(ZBLAtomicModelTest, ModuleTest, unittest.TestCase):
    model_class = atomic_model.DPAtomicModel
    pair_class = atomic_model.PairTabAtomicModel
    zbl_class = atomic_model.DPZBLLinearEnergyAtomicModel
    fitting_class = fitting.EnergyFittingNet
