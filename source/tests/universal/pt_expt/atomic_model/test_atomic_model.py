# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

from deepmd.dpmodel.atomic_model import (
    PairTabAtomicModel,
)
from deepmd.pt_expt import (
    descriptor,
    fitting,
)
from deepmd.pt_expt.common import (
    auto_wrapped_class,
)
from deepmd.pt_expt.model import (
    DPZBLModel,
    EnergyModel,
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
from ..module import (
    TorchModuleTest,
)


@parameterized_cases(*atomic_cases(descriptor, fitting))
class TestAtomicModelTorch(AtomicModelTest, TorchModuleTest, unittest.TestCase):
    model_class = EnergyModel.atomic_model_cls


@parameterized_cases(
    (descriptor.DescrptDPA1, DescriptorParamDPA1, 0),
    (descriptor.DescrptDPA2, DescriptorParamDPA2, 2),
)
class TestZBLAtomicModelTorch(ZBLAtomicModelTest, TorchModuleTest, unittest.TestCase):
    model_class = EnergyModel.atomic_model_cls
    pair_class = auto_wrapped_class(PairTabAtomicModel)
    zbl_class = DPZBLModel.atomic_model_cls
    fitting_class = fitting.EnergyFittingNet
