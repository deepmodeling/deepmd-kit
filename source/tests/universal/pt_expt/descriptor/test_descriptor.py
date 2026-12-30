# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

from deepmd.pt_expt import (
    descriptor,
)

from ....consistent.common import (
    parameterized,
)
from ...common.cases.descriptor.descriptor import (
    DescriptorTest,
    descriptor_cases,
)
from ..module import (
    TorchModuleTest,
)


@parameterized(descriptor_cases(descriptor))
class TestDescriptorTorch(DescriptorTest, TorchModuleTest, unittest.TestCase):
    pass
