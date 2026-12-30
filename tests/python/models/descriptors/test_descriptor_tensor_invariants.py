# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

from deepmd.execution import descriptors as descriptor

from ...support.descriptor_cases import (
    descriptor_cases,
)
from ...support.descriptor_checks import (
    DescriptorTestCase,
)
from ...support.parameterized import (
    parameterized_cases,
)
from ...support.torch_module import (
    TorchModuleTest,
)


@parameterized_cases(*descriptor_cases(descriptor))
class TestDescriptorTorch(DescriptorTestCase, TorchModuleTest, unittest.TestCase):
    pass
