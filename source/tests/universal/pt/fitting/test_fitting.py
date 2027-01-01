# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

from deepmd.pt.model.task import (
    DipoleFittingNet,
    DOSFittingNet,
    EnergyFittingNet,
    PolarFittingNet,
    PropertyFittingNet,
)

from ....consistent.common import (
    parameterized,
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
    PTTestCase,
)


@parameterized(
    (
        (FittingParamEnergy, EnergyFittingNet),
        (FittingParamDos, DOSFittingNet),
        (FittingParamDipole, DipoleFittingNet),
        (FittingParamPolar, PolarFittingNet),
        (FittingParamProperty, PropertyFittingNet),
    ),  # class_param & class
    (True, False),  # mixed_types
)
class TestFittingPT(FittingTest, PTTestCase, unittest.TestCase):
    pass
