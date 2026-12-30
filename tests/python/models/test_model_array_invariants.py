# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import pytest

from deepmd.dpmodel import (
    descriptor,
)
from deepmd.dpmodel.fitting import (
    EnergyFittingNet,
)
from deepmd.dpmodel.model import (
    EnergyModel,
    SpinModel,
)

from ..support.descriptor_cases import (
    dpa3,
)
from ..support.model_cases import (
    ModelTest,
    SpinEnerModelTest,
    energy_cases,
    spin_cases,
)
from ..support.module import (
    ModuleTest,
)
from ..support.serialization import (
    parameterized_cases,
)


@parameterized_cases(*energy_cases(descriptor))
@pytest.mark.cpu_ci
class TestEnergyModelDP(ModelTest, ModuleTest, unittest.TestCase):
    fitting_class = EnergyFittingNet
    model_class = EnergyModel

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        if cls.param[0] is descriptor.DescrptDPA2:
            cls.epsilon_dict["test_smooth"] = 1e-8
            cls.rprec_dict["test_smooth"] = 5e-5
            cls.aprec_dict["test_smooth"] = 5e-5
        if cls.param[0] is descriptor.DescrptDPA1:
            cls.epsilon_dict["test_smooth"] = 1e-6


@parameterized_cases(
    *spin_cases(descriptor),
    (descriptor.DescrptDPA3, dpa3, {}, {}),
)
@pytest.mark.cpu_ci
class TestSpinEnergyModelDP(SpinEnerModelTest, ModuleTest, unittest.TestCase):
    fitting_class = EnergyFittingNet
    model_class = EnergyModel
    spin_class = SpinModel

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.rprec_dict["test_smooth"] = 5e-5
