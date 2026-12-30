# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

from deepmd.execution import descriptors as descriptor

from ...support.descriptor_cases import (
    DescriptorTest,
    descriptor_cases,
)
from ...support.serialization import (
    parameterized,
)
from ...support.torch_module import (
    TorchModuleTest,
)


@parameterized(descriptor_cases(descriptor))
class TestDescriptorTorch(DescriptorTest, TorchModuleTest, unittest.TestCase):
    pass
