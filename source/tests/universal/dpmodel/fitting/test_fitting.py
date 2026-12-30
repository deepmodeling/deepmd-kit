# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

from deepmd.dpmodel.fitting import (
    DipoleFitting,
    DOSFittingNet,
    EnergyFittingNet,
    PolarFitting,
    PropertyFittingNet,
)

from ....consistent.common import (
    parameterized,
)
from ....utils import (
    CI,
    TEST_DEVICE,
)
from ...common.cases.fitting.fitting import (
    FittingParamDipole,
    FittingParamDos,
    FittingParamEnergy,
    FittingParamPolar,
    FittingParamProperty,
    FittingTest,
)
from ..backend import (
    DPTestCase,
)


@parameterized(
    (
        (FittingParamEnergy, EnergyFittingNet),
        (FittingParamDos, DOSFittingNet),
        (FittingParamDipole, DipoleFitting),
        (FittingParamPolar, PolarFitting),
        (FittingParamProperty, PropertyFittingNet),
    ),  # class_param & class
    (True, False),  # mixed_types
)
@unittest.skipIf(TEST_DEVICE != "cpu" and CI, "Only test on CPU.")
class TestFittingDP(FittingTest, DPTestCase, unittest.TestCase):
    pass
