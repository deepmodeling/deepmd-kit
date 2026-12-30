# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from typing import (
    Any,
)

from deepmd.dpmodel.fitting.dos_fitting import DOSFittingNet as DOSFittingDP
from deepmd.utils.argcheck import (
    fitting_dos,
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
    from deepmd.pt_expt.fitting.dos_fitting import DOSFittingNet as DOSFittingPTExpt
else:
    DOSFittingPTExpt = None

if INSTALLED_ARRAY_API_STRICT:
    from ...array_api_strict.fitting.fitting import DOSFittingNet as DOSFittingStrict
else:
    DOSFittingStrict = None


DOS_FITTING_CASE_FIELDS = (
    "resnet_dt",
    "precision",
    "mixed_types",
    "numb_fparam",
    "numb_aparam",
    "numb_dos",
)

DOS_FITTING_BASELINE_CASE = {
    "resnet_dt": True,
    "precision": "float64",
    "mixed_types": True,
    "numb_fparam": 0,
    "numb_aparam": 0,
    "numb_dos": 10,
}


def dos_fitting_case(**overrides: Any) -> tuple:
    case = DOS_FITTING_BASELINE_CASE | overrides
    return tuple(case[field] for field in DOS_FITTING_CASE_FIELDS)


DOS_FITTING_CURATED_CASES = (
    dos_fitting_case(),
    dos_fitting_case(resnet_dt=False),
    dos_fitting_case(precision="float32"),
    dos_fitting_case(mixed_types=False),
    dos_fitting_case(numb_fparam=1),
    dos_fitting_case(numb_aparam=1),
    dos_fitting_case(numb_dos=20),
    dos_fitting_case(
        resnet_dt=False,
        precision="float32",
        mixed_types=False,
        numb_fparam=1,
        numb_aparam=1,
        numb_dos=20,
    ),
)


@parameterized_cases(*DOS_FITTING_CURATED_CASES)
class TestDOS(FittingCase, ArrayAPITest, unittest.TestCase):
    output_name = "dos"

    @property
    def data(self) -> dict:
        (
            resnet_dt,
            precision,
            mixed_types,
            numb_fparam,
            numb_aparam,
            numb_dos,
        ) = self.param
        return {
            "neuron": [5, 5, 5],
            "resnet_dt": resnet_dt,
            "precision": precision,
            "numb_fparam": numb_fparam,
            "numb_aparam": numb_aparam,
            "seed": 20240217,
            "numb_dos": numb_dos,
            "activation_function": "relu",
        }

    dp_class = DOSFittingDP
    pt_expt_class = DOSFittingPTExpt
    array_api_strict_class = DOSFittingStrict
    args = fitting_dos()

    @property
    def additional_data(self) -> dict:
        (
            resnet_dt,
            precision,
            mixed_types,
            numb_fparam,
            numb_aparam,
            numb_dos,
        ) = self.param
        return {
            "ntypes": self.ntypes,
            "dim_descrpt": self.inputs.shape[-1],
            "mixed_types": mixed_types,
        }
