# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

from deepmd.pt_expt import (
    fitting,
)

from ....consistent.common import (
    parameterized,
)
from ...common.cases.fitting.fitting import (
    FittingTest,
    fitting_cases,
)
from ..module import (
    TorchModuleTest,
)


@parameterized(fitting_cases(fitting), (True, False))
class TestFittingTorch(FittingTest, TorchModuleTest, unittest.TestCase):
    pass
