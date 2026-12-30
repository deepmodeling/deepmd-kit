# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

from deepmd.config.arguments.model import (
    model_args,
)
from deepmd.dpmodel.model.dp_linear_model import (
    LinearEnergyModel as LinearEnergyModelDP,
)

from ...support.model_parity import (
    ModelTest,
    attention_energy_config,
)
from ...support.parameterized import (
    parameterized_cases,
)
from ...support.serialization import (
    INSTALLED_TORCH,
)

if INSTALLED_TORCH:
    from deepmd.execution.bindings.models import (
        LinearEnergyModel as LinearEnergyModelTorch,
    )
else:
    LinearEnergyModelTorch = None


@parameterized_cases(([], []), ([[0, 1]], [1]))
class TestLinearEner(ModelTest, unittest.TestCase):
    @property
    def data(self) -> dict:
        pair_exclude_types, atom_exclude_types = self.param
        return {
            "type": "linear_ener",
            "type_map": ["O", "H", "B"],
            "models": [attention_energy_config(seed) for seed in (1, 2)],
            "weights": "mean",
            "pair_exclude_types": pair_exclude_types,
            "atom_exclude_types": atom_exclude_types,
        }

    dp_class = LinearEnergyModelDP
    torch_class = LinearEnergyModelTorch
    args = model_args()
