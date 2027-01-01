# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

from deepmd.pt.model import (
    atomic_model,
    descriptor,
    task,
)

from ....consistent.common import (
    parameterized_cases,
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
from ..backend import (
    PTTestCase,
)


@parameterized_cases(
    *atomic_cases(descriptor, task, task.DipoleFittingNet, task.PolarFittingNet)
)
class TestAtomicModelPT(AtomicModelTest, PTTestCase, unittest.TestCase):
    model_class = atomic_model.DPAtomicModel


@parameterized_cases(
    (descriptor.DescrptDPA1, DescriptorParamDPA1, 0),
    (descriptor.DescrptDPA2, DescriptorParamDPA2, 2),
)
class TestZBLAtomicModelPT(ZBLAtomicModelTest, PTTestCase, unittest.TestCase):
    atomic_model = atomic_model
    fitting_class = task.EnergyFittingNet
