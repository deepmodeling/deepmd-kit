# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import pytest

from deepmd.dpmodel import (
    fitting,
)

from ...support.fitting_cases import (
    FittingTest,
    fitting_cases,
)
from ...support.module import (
    ModuleTest,
)
from ...support.serialization import (
    parameterized,
)


@parameterized(fitting_cases(fitting), (True, False))
@pytest.mark.cpu_ci
class TestFittingDP(FittingTest, ModuleTest, unittest.TestCase):
    pass
