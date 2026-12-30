# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

from deepmd.config.arguments.descriptor import (
    descrpt_hybrid_args,
)
from deepmd.dpmodel.descriptor.hybrid import DescrptHybrid as DescrptHybridDP

from ...support.descriptor_parity import (
    DescriptorTest,
)
from ...support.serialization import (
    INSTALLED_TORCH,
)

if INSTALLED_TORCH:
    from deepmd.execution.descriptors.hybrid import DescrptHybrid as DescrptHybridTorch
else:
    DescrptHybridTorch = None


class TestHybrid(DescriptorTest, unittest.TestCase):
    dp_class = DescrptHybridDP
    torch_class = DescrptHybridTorch
    args = descrpt_hybrid_args()

    @property
    def data(self) -> dict:
        return {
            "list": [
                {
                    "type": "se_e2_r",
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
