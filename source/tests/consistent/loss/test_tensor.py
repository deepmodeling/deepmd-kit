# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np

from deepmd.dpmodel.loss.tensor import TensorLoss as TensorLossDP
from deepmd.utils.argcheck import (
    loss_tensor,
)

from ..common import (
    parameterized_cases,
)
from .common import (
    LossTest,
)

TENSOR_LOSS_CURATED_CASES = (
    (1.0, 1.0),
    (1.0, 0.0),
    (0.0, 1.0),
)


@parameterized_cases(*TENSOR_LOSS_CURATED_CASES)
class TestTensor(LossTest, unittest.TestCase):
    @property
    def data(self) -> dict:
        (pref, pref_atomic) = self.param
        return {
            "pref": pref,
            "pref_atomic": pref_atomic,
        }

    dp_class = TensorLossDP
    args = loss_tensor()

    def setUp(self) -> None:
        self.learning_rate = 1e-3
        rng = np.random.default_rng(20250326)
        self.nframes = 2
        self.natoms = 6
        self.tensor_name = "test_tensor"
        self.label_name = "test_tensor"
        self.tensor_size = 3
        self.predict = {
            self.tensor_name: rng.random((self.nframes, self.natoms, self.tensor_size)),
            "global_" + self.tensor_name: rng.random((self.nframes, self.tensor_size)),
        }
        self.label = {
            "atom_" + self.label_name: rng.random(
                (self.nframes, self.natoms, self.tensor_size)
            ),
            self.label_name: rng.random((self.nframes, self.tensor_size)),
            "find_atom_" + self.label_name: 1.0,
            "find_" + self.label_name: 1.0,
        }

    @property
    def additional_data(self) -> dict:
        return {
            "tensor_name": self.tensor_name,
            "tensor_size": self.tensor_size,
            "label_name": self.label_name,
        }
