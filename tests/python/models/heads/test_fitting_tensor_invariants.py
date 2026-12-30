# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

from deepmd.execution import heads as fitting

from ...support.fitting_cases import (
    FittingTest,
    fitting_cases,
)
from ...support.serialization import (
    parameterized,
)
from ...support.torch_module import (
    TorchModuleTest,
)


@parameterized(fitting_cases(fitting), (True, False))
class TestFittingTorch(FittingTest, TorchModuleTest, unittest.TestCase):
    pass
