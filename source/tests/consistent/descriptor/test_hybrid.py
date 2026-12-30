# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from typing import (
    Any,
)

import numpy as np

from deepmd.dpmodel.descriptor.hybrid import DescrptHybrid as DescrptHybridDP
from deepmd.utils.argcheck import (
    descrpt_hybrid_args,
)

from ..common import (
    INSTALLED_TORCH,
)
from .common import (
    DescriptorAPITest,
    DescriptorTest,
)

if INSTALLED_TORCH:
    from deepmd.model.descriptor.hybrid import DescrptHybrid as DescrptHybridTorch
else:
    DescrptHybridTorch = None


class TestHybrid(DescriptorAPITest, DescriptorTest, unittest.TestCase):
    dp_class = DescrptHybridDP
    torch_class = DescrptHybridTorch
    args = descrpt_hybrid_args()

    @property
    def data(self) -> dict:
        return {
            "list": [
                {
                    "type": "se_e2_r",
                    # test the case that sel are different!
                    "sel": [10, 10],
                    "rcut_smth": 5.80,
                    "rcut": 6.00,
                    "neuron": [6, 12, 24],
                    "resnet_dt": False,
                    "type_one_side": True,
                    "precision": "float64",
                    "seed": 20240229,
                    "activation_function": "relu",
                },
                {
                    "type": "se_e2_a",
                    "sel": [9, 11],
                    "rcut_smth": 2.80,
                    "rcut": 3.00,
                    "neuron": [6, 12, 24],
                    "axis_neuron": 3,
                    "resnet_dt": True,
                    "type_one_side": True,
                    "precision": "float64",
                    "seed": 20240229,
                    "activation_function": "relu",
                },
            ]
        }

    def extract_ret(self, ret: Any) -> tuple[np.ndarray, ...]:
        return (ret[0], ret[1])
