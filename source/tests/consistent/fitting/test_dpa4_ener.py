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
    INSTALLED_ARRAY_API_STRICT,
    INSTALLED_PT_EXPT,
    ArrayAPITest,
    parameterized_cases,
)
from .common import (
    FittingCase,
)

if INSTALLED_PT_EXPT:
    from deepmd.pt_expt.fitting.dpa4_ener import (
        SeZMEnergyFittingNet as SeZMEnerFittingPTExpt,
    )
else:
    SeZMEnerFittingPTExpt = None
if INSTALLED_ARRAY_API_STRICT:
    from ...array_api_strict.fitting.dpa4_ener import (
        SeZMEnergyFittingNet as SeZMEnerFittingStrict,
    )
else:
    SeZMEnerFittingStrict = None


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
    pt_expt_class = SeZMEnerFittingPTExpt
    array_api_strict_class = SeZMEnerFittingStrict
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
