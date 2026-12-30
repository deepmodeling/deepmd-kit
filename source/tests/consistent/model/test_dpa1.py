# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

from deepmd.dpmodel.model.ener_model import EnergyModel as EnergyModelDP
from deepmd.dpmodel.model.model import get_model as get_model_dp
from deepmd.utils.argcheck import (
    model_args,
)

from ..common import (
    INSTALLED_PT_EXPT,
    parameterized_cases,
)
from .common import (
    ModelTest,
)

if INSTALLED_PT_EXPT:
    from deepmd.pt_expt.model import EnergyModel as EnergyModelPTExpt
else:
    EnergyModelPTExpt = None


DPA1_ENER_CURATED_CASES = (
    ("strip", False),
    ("concat", False),
    ("concat", True),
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
    pt_expt_class = EnergyModelPTExpt
    args = model_args()


@unittest.skipUnless(INSTALLED_PT_EXPT, "PyTorch is not installed")
class TestDPA1EnerModelAPIs(unittest.TestCase):
    """Test translated_output_def consistency across NumPy and Torch."""

    def setUp(self) -> None:
        data = model_args().normalize_value(
            {
                "type_map": ["O", "H"],
                "descriptor": {
                    "type": "se_atten",
                    "sel": 40,
                    "rcut_smth": 0.50,
                    "rcut": 6.00,
                    "neuron": [3, 6],
                    "resnet_dt": False,
                    "axis_neuron": 2,
                    "seed": 1,
                    "attn": 128,
                    "attn_layer": 0,
                    "precision": "float64",
                },
                "fitting_net": {
                    "neuron": [5, 5],
                    "resnet_dt": True,
                    "precision": "float64",
                    "seed": 1,
                },
            },
            trim_pattern="_*",
        )
        self.dp_model = get_model_dp(data)
        serialized = self.dp_model.serialize()
        self.pt_expt_model = EnergyModelPTExpt.deserialize(serialized)

    def test_translated_output_def(self) -> None:
        """translated_output_def should return the same keys on NumPy and Torch."""
        dp_def = self.dp_model.translated_output_def()
        pt_expt_def = self.pt_expt_model.translated_output_def()
        self.assertEqual(set(dp_def.keys()), set(pt_expt_def.keys()))
        for key in dp_def:
            self.assertEqual(dp_def[key].shape, pt_expt_def[key].shape)
