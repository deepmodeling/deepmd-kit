# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

from deepmd.pt_expt.nn.type_embed import (
    TypeEmbedNet,
)

from ...common.cases.utils.type_embed import (
    TypeEmbdTest,
)
from ..module import (
    TorchModuleTest,
)


class TestTypeEmbd(unittest.TestCase, TypeEmbdTest, TorchModuleTest):
    def setUp(self) -> None:
        TypeEmbdTest.setUp(self)
        self.module_class = TypeEmbedNet
        self.module = TypeEmbedNet(**self.input_dict)
