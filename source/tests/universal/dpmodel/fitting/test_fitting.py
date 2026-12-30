# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

from deepmd.dpmodel import (
    fitting,
)

from ....consistent.common import (
    parameterized,
)
from ....utils import (
    CI,
    TEST_DEVICE,
)
from ...common.cases.fitting.fitting import (
    FittingTest,
    fitting_cases,
)
from ...common.module import (
    ModuleTest,
)


@parameterized(fitting_cases(fitting), (True, False))
@unittest.skipIf(TEST_DEVICE != "cpu" and CI, "Only test on CPU.")
class TestFittingDP(FittingTest, ModuleTest, unittest.TestCase):
    pass
