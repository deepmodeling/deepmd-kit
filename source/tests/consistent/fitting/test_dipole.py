# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from typing import (
    Any,
)

from deepmd.dpmodel.fitting.dipole_fitting import DipoleFitting as DipoleFittingDP
from deepmd.utils.argcheck import (
    fitting_dipole,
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
    from deepmd.pt_expt.fitting.dipole_fitting import (
        DipoleFitting as DipoleFittingPTExpt,
    )
else:
    DipoleFittingPTExpt = None
if INSTALLED_ARRAY_API_STRICT:
    from ...array_api_strict.fitting.fitting import (
        DipoleFittingNet as DipoleFittingArrayAPIStrict,
    )
else:
    DipoleFittingArrayAPIStrict = None

DIPOLE_FITTING_CASE_FIELDS = (
    "resnet_dt",
    "precision",
    "mixed_types",
    "exclude_types",
)

DIPOLE_FITTING_BASELINE_CASE = {
    "resnet_dt": True,
    "precision": "float64",
    "mixed_types": True,
    "exclude_types": [],
}


def dipole_fitting_case(**overrides: Any) -> tuple:
    case = DIPOLE_FITTING_BASELINE_CASE | overrides
    return tuple(case[field] for field in DIPOLE_FITTING_CASE_FIELDS)


DIPOLE_FITTING_CURATED_CASES = (
    dipole_fitting_case(),
    dipole_fitting_case(resnet_dt=False),
    dipole_fitting_case(precision="float32"),
    dipole_fitting_case(mixed_types=False),
    dipole_fitting_case(exclude_types=[1]),
    dipole_fitting_case(
        resnet_dt=False,
        precision="float32",
        mixed_types=False,
        exclude_types=[1],
    ),
)


@parameterized_cases(*DIPOLE_FITTING_CURATED_CASES)
class TestDipole(FittingCase, ArrayAPITest, unittest.TestCase):
    output_name = "dipole"

    @property
    def data(self) -> dict:
        (
            resnet_dt,
            precision,
            mixed_types,
            exclude_types,
        ) = self.param
        return {
            "neuron": [5, 5, 5],
            "resnet_dt": resnet_dt,
            "precision": precision,
            "seed": 20240217,
            "activation_function": "relu",
        }

    dp_class = DipoleFittingDP
    pt_expt_class = DipoleFittingPTExpt
    array_api_strict_class = DipoleFittingArrayAPIStrict
    args = fitting_dipole()

    @property
    def additional_data(self) -> dict:
        (
            resnet_dt,
            precision,
            mixed_types,
            exclude_types,
        ) = self.param
        return {
            "ntypes": self.ntypes,
            "dim_descrpt": self.inputs.shape[-1],
            "mixed_types": mixed_types,
            "embedding_width": 30,
            "exclude_types": exclude_types,
        }
