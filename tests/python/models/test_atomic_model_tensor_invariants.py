# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

from deepmd.execution import descriptors as descriptor
from deepmd.execution import heads as fitting
from deepmd.execution.bindings import (
    atomic_model,
)

from ..support.atomic_model_cases import (
    AtomicModelTest,
    ZBLAtomicModelTest,
    atomic_cases,
)
from ..support.descriptor_cases import (
    dpa2,
)
from ..support.parameterized import (
    parameterized_cases,
)
from ..support.torch_module import (
    TorchModuleTest,
)


@parameterized_cases(*atomic_cases(descriptor, fitting))
class TestAtomicModelTorch(AtomicModelTest, TorchModuleTest, unittest.TestCase):
    model_class = atomic_model.DPAtomicModel


class TestZBLAtomicModelTorch(ZBLAtomicModelTest, TorchModuleTest, unittest.TestCase):
    param = (descriptor.DescrptDPA2, dpa2, 2)
    model_class = atomic_model.DPAtomicModel
    pair_class = atomic_model.PairTabAtomicModel
    zbl_class = atomic_model.DPZBLLinearEnergyAtomicModel
    fitting_class = fitting.EnergyFittingNet
