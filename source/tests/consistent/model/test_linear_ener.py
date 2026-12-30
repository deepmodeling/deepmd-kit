# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

from deepmd.dpmodel.model.dp_linear_model import (
    LinearEnergyModel as LinearEnergyModelDP,
)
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
    from deepmd.pt_expt.model.dp_linear_model import (
        LinearEnergyModel as LinearEnergyModelPTExpt,
    )
else:
    LinearEnergyModelPTExpt = None

LINEAR_ENER_MODEL_EXCLUSION_CURATED_CASES = (
    ([], []),
    ([], [1]),
    ([[0, 1]], []),
    ([[0, 1]], [1]),
)


@parameterized_cases(*LINEAR_ENER_MODEL_EXCLUSION_CURATED_CASES)
class TestLinearEner(ModelTest, unittest.TestCase):
    @property
    def data(self) -> dict:
        pair_exclude_types, atom_exclude_types = self.param
        return {
            "type": "linear_ener",
            "type_map": ["O", "H", "B"],
            "models": [
                {
                    "descriptor": {
                        "type": "se_atten",
                        "sel": 40,
                        "rcut_smth": 0.5,
                        "rcut": 4.0,
                        "neuron": [3, 6],
                        "axis_neuron": 2,
                        "attn": 8,
                        "attn_layer": 2,
                        "attn_dotr": True,
                        "attn_mask": False,
                        "activation_function": "tanh",
                        "scaling_factor": 1.0,
                        "normalize": False,
                        "temperature": 1.0,
                        "set_davg_zero": True,
                        "type_one_side": True,
                        "seed": 1,
                    },
                    "fitting_net": {
                        "neuron": [5, 5],
                        "resnet_dt": True,
                        "seed": 1,
                    },
                },
                {
                    "descriptor": {
                        "type": "se_atten",
                        "sel": 40,
                        "rcut_smth": 0.5,
                        "rcut": 4.0,
                        "neuron": [3, 6],
                        "axis_neuron": 2,
                        "attn": 8,
                        "attn_layer": 2,
                        "attn_dotr": True,
                        "attn_mask": False,
                        "activation_function": "tanh",
                        "scaling_factor": 1.0,
                        "normalize": False,
                        "temperature": 1.0,
                        "set_davg_zero": True,
                        "type_one_side": True,
                        "seed": 2,
                    },
                    "fitting_net": {
                        "neuron": [5, 5],
                        "resnet_dt": True,
                        "seed": 2,
                    },
                },
            ],
            "weights": "mean",
            "pair_exclude_types": pair_exclude_types,
            "atom_exclude_types": atom_exclude_types,
        }

    dp_class = LinearEnergyModelDP
    pt_expt_class = LinearEnergyModelPTExpt
    args = model_args()
