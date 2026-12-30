# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np

from deepmd.dpmodel.fitting.dpa4_ener import SeZMEnergyFittingNet as SeZMEnerFittingDP
from deepmd.env import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.utils.argcheck import (
    fitting_sezm_ener,
)

from ..common import (
    INSTALLED_TORCH,
    ArrayAPITest,
    parameterized_cases,
)
from .common import (
    FittingCase,
)

if INSTALLED_TORCH:
    from deepmd.model.fitting.dpa4_ener import (
        SeZMEnergyFittingNet as SeZMEnerFittingTorch,
    )
else:
    SeZMEnerFittingTorch = None

DPA4_ENER_FITTING_CURATED_CASES = (
    ("float64", [0]),
    ("float64", [16, 16]),
    ("float32", [0]),
    ("float32", [16, 16]),
)


@parameterized_cases(*DPA4_ENER_FITTING_CURATED_CASES)
class TestDPA4Ener(FittingCase, ArrayAPITest, unittest.TestCase):
    output_name = "energy"

    @property
    def data(self) -> dict:
        (
            precision,
            neuron,
        ) = self.param
        return {
            "neuron": neuron,
            "precision": precision,
            "seed": 20251208,
            "activation_function": "silu",
        }

    dp_class = SeZMEnerFittingDP
    torch_class = SeZMEnerFittingTorch
    args = fitting_sezm_ener()

    def setUp(self) -> None:
        super().setUp()
        rng = np.random.default_rng(20251208)
        self.inputs = rng.normal(size=(1, 6, 20)).astype(GLOBAL_NP_FLOAT_PRECISION)

    @property
    def additional_data(self) -> dict:
        return {
            "ntypes": self.ntypes,
            "dim_descrpt": self.inputs.shape[-1],
            "mixed_types": True,
        }
