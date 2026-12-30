# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from typing import (
    Any,
)

from deepmd.dpmodel.fitting.polarizability_fitting import PolarFitting as PolarFittingDP
from deepmd.utils.argcheck import (
    fitting_polar,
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
    from deepmd.pt_expt.fitting.polarizability_fitting import (
        PolarFitting as PolarFittingPTExpt,
    )
else:
    PolarFittingPTExpt = None
if INSTALLED_ARRAY_API_STRICT:
    from ...array_api_strict.fitting.fitting import (
        PolarFittingNet as PolarFittingArrayAPIStrict,
    )
else:
    PolarFittingArrayAPIStrict = None

POLAR_FITTING_CASE_FIELDS = (
    "resnet_dt",
    "precision",
    "mixed_types",
)

POLAR_FITTING_BASELINE_CASE = {
    "resnet_dt": True,
    "precision": "float64",
    "mixed_types": True,
}


def polar_fitting_case(**overrides: Any) -> tuple:
    case = POLAR_FITTING_BASELINE_CASE | overrides
    return tuple(case[field] for field in POLAR_FITTING_CASE_FIELDS)


POLAR_FITTING_CURATED_CASES = (
    polar_fitting_case(),
    polar_fitting_case(resnet_dt=False),
    polar_fitting_case(precision="float32"),
    polar_fitting_case(mixed_types=False),
    polar_fitting_case(resnet_dt=False, precision="float32", mixed_types=False),
)


@parameterized_cases(*POLAR_FITTING_CURATED_CASES)
class TestPolar(FittingCase, ArrayAPITest, unittest.TestCase):
    output_name = "polarizability"
    float32_tolerance = 1e-3

    @property
    def data(self) -> dict:
        (
            resnet_dt,
            precision,
            mixed_types,
        ) = self.param
        return {
            "neuron": [5, 5, 5],
            "resnet_dt": resnet_dt,
            "precision": precision,
            "seed": 20240217,
            "activation_function": "relu",
        }

    dp_class = PolarFittingDP
    pt_expt_class = PolarFittingPTExpt
    array_api_strict_class = PolarFittingArrayAPIStrict
    args = fitting_polar()

    @property
    def additional_data(self) -> dict:
        (
            resnet_dt,
            precision,
            mixed_types,
        ) = self.param
        return {
            "ntypes": self.ntypes,
            "dim_descrpt": self.inputs.shape[-1],
            "mixed_types": mixed_types,
            "embedding_width": 30,
        }
