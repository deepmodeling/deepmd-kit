# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

from deepmd.config.arguments.model import (
    model_args,
)
from deepmd.dpmodel.model.ener_model import EnergyModel as EnergyModelDP

from ..support.model_parity import (
    ModelTest,
)
from ..support.parameterized import (
    parameterized_cases,
)
from ..support.serialization import (
    INSTALLED_TORCH,
)

if INSTALLED_TORCH:
    from deepmd.execution.bindings.models import EnergyModel as EnergyModelTorch
else:
    EnergyModelTorch = None


DPA1_ENER_CURATED_CASES = (
    ("strip", False),
    ("concat", False),
    ("strip", True),
)


@parameterized_cases(*DPA1_ENER_CURATED_CASES)
class TestDPA1Ener(ModelTest, unittest.TestCase):
    @property
    def data(self) -> dict:
        (
            tebd_input_mode,
            smooth_type_embedding,
        ) = self.param
        return {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "se_atten",
                "sel": 40,
                "rcut_smth": 0.50,
                "rcut": 6.00,
                "neuron": [
                    3,
                    6,
                ],
                "resnet_dt": False,
                "axis_neuron": 2,
                "seed": 1,
                "attn": 128,
                "attn_layer": 0,
                "precision": "float64",
                "tebd_input_mode": tebd_input_mode,
                "smooth_type_embedding": smooth_type_embedding,
            },
            "fitting_net": {
                "neuron": [
                    5,
                    5,
                ],
                "resnet_dt": True,
                "precision": "float64",
                "seed": 1,
            },
        }

    dp_class = EnergyModelDP
    torch_class = EnergyModelTorch
    args = model_args()
