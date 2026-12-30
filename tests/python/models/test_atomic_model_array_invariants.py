# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import pytest

from deepmd.dpmodel import (
    atomic_model,
    descriptor,
    fitting,
)

from ..support.atomic_model_cases import (
    AtomicModelTest,
    ZBLAtomicModelTest,
    atomic_cases,
)
from ..support.descriptor_cases import (
    dpa2,
)
from ..support.module import (
    ModuleTest,
)
from ..support.serialization import (
    parameterized_cases,
)


@parameterized_cases(*atomic_cases(descriptor, fitting))
@pytest.mark.cpu_ci
class TestAtomicModelDP(AtomicModelTest, ModuleTest, unittest.TestCase):
    model_class = atomic_model.DPAtomicModel


@pytest.mark.cpu_ci
class TestZBLAtomicModelDP(ZBLAtomicModelTest, ModuleTest, unittest.TestCase):
    param = (descriptor.DescrptDPA2, dpa2, 2)
    model_class = atomic_model.DPAtomicModel
    pair_class = atomic_model.PairTabAtomicModel
    zbl_class = atomic_model.DPZBLLinearEnergyAtomicModel
    fitting_class = fitting.EnergyFittingNet
