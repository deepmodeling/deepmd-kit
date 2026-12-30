# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np

from deepmd.dpmodel.loss.property import PropertyLoss as PropertyLossDP
from deepmd.utils.argcheck import (
    loss_property,
)

from ..common import (
    parameterized_cases,
)
from .common import (
    LossTest,
)

PROPERTY_LOSS_CURATED_CASES = (
    ("smooth_mae",),
    ("mae",),
    ("mse",),
    ("rmse",),
    ("mape",),
)


@parameterized_cases(*PROPERTY_LOSS_CURATED_CASES)
class TestProperty(LossTest, unittest.TestCase):
    @property
    def data(self) -> dict:
        (loss_func,) = self.param
        return {
            "loss_func": loss_func,
        }

    dp_class = PropertyLossDP
    args = loss_property()

    def setUp(self) -> None:
        self.learning_rate = 1e-3
        rng = np.random.default_rng(20250326)
        self.nframes = 2
        self.natoms = 6
        self.task_dim = 5
        self.var_name = "foo"
        self.predict = {
            self.var_name: rng.random((self.nframes, self.task_dim)),
        }
        self.label = {
            self.var_name: rng.random((self.nframes, self.task_dim)),
        }

    @property
    def additional_data(self) -> dict:
        return {
            "task_dim": self.task_dim,
            "var_name": self.var_name,
            "out_bias": [0.1, 0.5, 1.2, -0.1, -10.0],
            "out_std": [8.0, 10.0, 0.001, -0.2, -10.0],
        }
